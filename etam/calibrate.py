"""Improve one-pass ETAM bitmap correlation with fit-only calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from hw1.data import load_mnist

from .data import load_split
from .recall import classification, reconstruction


RIDGE_VALUES = (0.001, 0.01, 0.1)
PIXELS = 784


def fit_positive_gains(
    fields: torch.Tensor, templates: torch.Tensor, labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Learn one positive gain and one offset per original ETAM field."""
    mean = fields.mean(0)
    deviation = fields.std(0).clamp_min(1e-6)
    normalized = (fields - mean) / deviation
    gains = fields.new_zeros(fields.shape[1], requires_grad=True)
    offsets = fields.new_zeros(fields.shape[1], requires_grad=True)
    optimizer = torch.optim.LBFGS(
        (gains, offsets), max_iter=250, history_size=20, line_search_fn="strong_wolfe",
        tolerance_grad=1e-6,
    )

    def objective() -> torch.Tensor:
        optimizer.zero_grad()
        calibrated = normalized * F.softplus(gains) + offsets
        loss = F.cross_entropy(calibrated @ templates.T, labels)
        loss = loss + 0.001 * (gains.square().mean() + offsets.square().mean())
        loss.backward()
        return loss

    optimizer.step(objective)
    scale = F.softplus(gains.detach()) / deviation
    return scale, offsets.detach() - mean * scale


def fit_bitmap_ridge(
    fields: torch.Tensor, target_bits: torch.Tensor, candidates: tuple[float, ...],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Fit affine field calibrators by regression against the bipolar template bits."""
    field_mean = fields.mean(0)
    target_mean = target_bits.mean(0)
    centered = fields - field_mean
    covariance = centered.T @ centered / len(fields)
    cross_covariance = centered.T @ (target_bits - target_mean) / len(fields)
    scaled_identity = covariance.diag().mean() * torch.eye(
        fields.shape[1], device=fields.device, dtype=fields.dtype,
    )
    fits = []
    for regularization in candidates:
        weights = torch.linalg.solve(covariance + regularization * scaled_identity, cross_covariance)
        fits.append((weights, target_mean - field_mean @ weights))
    return fits


def choose_ridge(
    fields: torch.Tensor, codes: torch.Tensor, labels: torch.Tensor, seed: int,
) -> tuple[float, list[int]]:
    # Reserve 200 fit images per digit for choosing the ridge. The ETAM feature
    # map is frozen. Neither the assignment holdout nor the official test is used.
    rng = np.random.default_rng(seed)
    labels_np = labels.cpu().numpy()
    validation_ids = np.concatenate([
        rng.choice(np.flatnonzero(labels_np == digit), 200, replace=False) for digit in range(len(codes))
    ])
    validation = torch.zeros(len(fields), device=fields.device, dtype=torch.bool)
    validation[torch.as_tensor(validation_ids, device=fields.device)] = True
    fits = fit_bitmap_ridge(fields[~validation], codes[labels[~validation]], RIDGE_VALUES)
    scores = [
        int(((fields[validation] @ weights + bias) @ codes.T).argmax(1).eq(labels[validation]).sum().item())
        for weights, bias in fits
    ]
    index = max(range(len(scores)), key=scores.__getitem__)
    return RIDGE_VALUES[index], scores


def evaluate_fields(
    fields: torch.Tensor, labels: torch.Tensor, templates: torch.Tensor, offsets: dict,
    scale: torch.Tensor, gain_bias: torch.Tensor, ridge: torch.Tensor, ridge_bias: torch.Tensor,
) -> dict:
    expected = templates[labels]
    calibrated_fields = {
        "original_threshold": fields - offsets["original_threshold"],
        "extreme_midpoint": fields - offsets["extreme_midpoint"],
        "median_midpoint": fields - offsets["median_midpoint"],
        "positive_gains": fields * scale + gain_bias,
        "bitmap_ridge": fields @ ridge + ridge_bias,
    }
    return {
        name: {
            "classification": classification(raw, templates, labels),
            "sign_diagnostic": reconstruction(torch.where(raw >= 0, 1, -1), expected),
        }
        for name, raw in calibrated_fields.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", choices=(2026, 2027), type=int, default=2026)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output-dir", type=Path, default=Path("etam_results"))
    parser.add_argument("--official-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device,
    )
    pool = args.output_dir if args.seed == 2026 else args.output_dir / "replication"
    fit, fit_labels, heldout, labels, fit_ids, test_ids = load_split(args.data_dir, seed=args.seed)
    with np.load(pool / "part2_model.npz") as bank:
        if not (np.array_equal(fit_ids, bank["fit_indices"]) and np.array_equal(test_ids, bank["test_indices"])):
            raise ValueError("The saved ETAM model uses a different split.")
        templates = torch.as_tensor(bank["templates"], device=device, dtype=torch.float64)
        image_weights = torch.as_tensor(bank["etam_weights"][PIXELS:, :PIXELS], device=device, dtype=torch.float64)
        threshold = torch.as_tensor(bank["etam_thresholds"][PIXELS:], device=device, dtype=torch.float64)

    fit_fields = torch.as_tensor(fit, device=device, dtype=templates.dtype) @ image_weights.T
    y = torch.as_tensor(fit_labels, device=device)
    target_bits = templates[y]
    positive = target_bits > 0
    mixed = positive.any(0) & (~positive).any(0)
    lo = fit_fields.masked_fill(~positive, torch.inf).amin(0)
    hi = fit_fields.masked_fill(positive, -torch.inf).amax(0)
    positive_medians = fit_fields.masked_fill(~positive, torch.nan).nanmedian(dim=0).values
    negative_medians = fit_fields.masked_fill(positive, torch.nan).nanmedian(dim=0).values
    offsets = {
        "original_threshold": threshold,
        "extreme_midpoint": torch.where(mixed, (lo + hi) / 2, threshold),
        "median_midpoint": torch.where(mixed, (positive_medians + negative_medians) / 2, threshold),
    }
    scale, gain_bias = fit_positive_gains(fit_fields, templates, y)
    regularization, tuning_scores = choose_ridge(fit_fields, templates, y, args.seed)
    ((ridge, ridge_bias),) = fit_bitmap_ridge(fit_fields, target_bits, (regularization,))

    def assess(source: np.ndarray, targets: np.ndarray) -> dict:
        return evaluate_fields(
            torch.as_tensor(source, device=device, dtype=templates.dtype) @ image_weights.T,
            torch.as_tensor(targets, device=device), templates, offsets,
            scale, gain_bias, ridge, ridge_bias,
        )

    results = {
        "split_seed": args.seed, "fit_count": len(fit_ids), "holdout_count": len(test_ids),
        "ridge": regularization, "ridge_candidates": RIDGE_VALUES,
        "tuning_samples": 2000, "tuning_correct": tuning_scores,
        "holdout": assess(heldout, labels),
    }
    if args.official_test:
        _, _, test_x, test_y = load_mnist(args.data_dir, cutoff=127)
        results["official_test"] = assess(test_x.astype(np.int8) * 2 - 1, test_y)
    with TemporaryDirectory(dir=pool) as tmp:
        directory = Path(tmp)
        (directory / "raw_correlation.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        np.savez_compressed(
            directory / "raw_correlation_model.npz",
            **{key: value.cpu().numpy() for key, value in offsets.items()},
            gain_scale=scale.cpu().numpy(), gain_bias=gain_bias.cpu().numpy(),
            ridge=ridge.cpu().numpy(), ridge_bias=ridge_bias.cpu().numpy(),
        )
        for file in directory.iterdir():
            file.replace(pool / file.name)
    for split in ("holdout", "official_test"):
        if split in results:
            for name, record in results[split].items():
                print(f"{split} {name}: {record['classification']['accuracy']:.2%}")


if __name__ == "__main__":
    main()
