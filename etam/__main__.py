"""Fit and evaluate the two masked ETAM networks on a fixed MNIST split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from .data import digit_templates, load_split
from .model import build_mask, fit
from .recall import classification, recall, reconstruction


PIXELS = 784
TEMPLATE_BITS = 96
CORRUPTION_LEVELS = (0, 5, 10, 20)
METHODS = ("hebb", "etam")


def bipolar_sign(scores: torch.Tensor) -> torch.Tensor:
    return torch.where(scores >= 0, 1, -1).to(scores.dtype)


def image_retrieval(
    train: torch.Tensor, train_labels: torch.Tensor, images: torch.Tensor, labels: torch.Tensor,
    weights: torch.Tensor, thresholds: torch.Tensor, max_steps: int, noise_seed: int,
) -> tuple[dict, dict]:
    # A class readout is supplementary. Prototype pixels come entirely from the fit split.
    prototypes = bipolar_sign(torch.stack([train[train_labels == digit].mean(0) for digit in range(10)]))
    rng = np.random.default_rng(noise_seed)
    pixel_order = rng.random(images.shape, dtype=np.float32).argsort(axis=1)
    results, examples = {}, {}
    for percent in CORRUPTION_LEVELS:
        flips = round(PIXELS * percent / 100)
        corrupted = images.clone()
        if flips:
            idx = torch.as_tensor(pixel_order[:, :flips].copy(), device=images.device)
            corrupted.scatter_(1, idx, -corrupted.gather(1, idx))
        restored, status = recall(corrupted, weights, thresholds, max_steps=max_steps)
        results[str(percent)] = {
            "flips_per_image": flips,
            "input": reconstruction(corrupted, images),
            "recall": reconstruction(restored, images),
            "dynamics": status,
        }
        if percent == 0:
            recalled_classes = classification(restored, prototypes, labels)
        if percent == 10:
            examples = {"corrupted": corrupted, "restored": restored}
    results["prototype_readout"] = {
        "input": classification(images, prototypes, labels),
        "one_pass_field": classification(images @ weights.T - thresholds, prototypes, labels),
        "recalled": recalled_classes,
    }
    return results, examples


def image_only_thresholds(
    projections: torch.Tensor, positive: torch.Tensor, original: torch.Tensor,
) -> torch.Tensor:
    """Recenter each nonconstant template row for inputs with the code missing."""
    low = projections.masked_fill(~positive, torch.inf).amin(dim=0)
    high = projections.masked_fill(positive, -torch.inf).amax(dim=0)
    return torch.where(low.isfinite() & high.isfinite(), (low + high) / 2, original)


def balanced_feedback(
    weights: torch.Tensor, thresholds: torch.Tensor, projections: torch.Tensor, positive: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize the image-only cue scale before adding damped recurrent feedback."""
    code_rows = slice(PIXELS, None)
    mean_positive = (projections * positive).sum(dim=0) / positive.sum(dim=0).clamp_min(1)
    mean_negative = (projections * ~positive).sum(dim=0) / (~positive).sum(dim=0).clamp_min(1)
    center = (mean_positive + mean_negative) / 2
    half_difference = (mean_positive - mean_negative) / 2
    scale = (half_difference.square() + 0.1**2).sqrt()
    mixed = positive.any(dim=0) & (~positive).any(dim=0)
    balanced_weights = weights.clone()
    balanced_weights[code_rows, :PIXELS] /= scale[:, None]
    balanced_weights[code_rows, :PIXELS].masked_fill_(~mixed[:, None], 0)
    balanced_weights[code_rows, code_rows] *= 0.25
    balanced_thresholds = thresholds.clone()
    # Keep constant bits fixed even for incomplete states and the smaller feedback block.
    constant_bound = balanced_weights[code_rows].abs().sum(dim=1) + 1
    constant_thresholds = torch.where(positive.any(dim=0), -constant_bound, constant_bound)
    balanced_thresholds[code_rows] = torch.where(mixed, center / scale, constant_thresholds)
    return balanced_weights, balanced_thresholds


def template_retrieval(
    train: torch.Tensor, train_labels: torch.Tensor, train_codes: torch.Tensor, images: torch.Tensor,
    labels: torch.Tensor, templates: torch.Tensor, weights: torch.Tensor,
    thresholds: torch.Tensor, max_steps: int,
) -> tuple[dict, dict]:
    unknown = images.new_zeros((len(images), TEMPLATE_BITS))
    initial = torch.cat((images, unknown), dim=1)
    expected = templates[labels]
    code_rows = slice(PIXELS, None)
    image_to_code = weights[code_rows, :PIXELS]
    fit_fields = train @ image_to_code.T
    test_fields = images @ image_to_code.T
    positive = train_codes > 0
    calibrated = thresholds.clone()
    calibrated[code_rows] = image_only_thresholds(fit_fields, positive, thresholds[code_rows])
    attenuated = weights.clone()
    attenuated[code_rows, code_rows] *= 0.25
    balanced_weights, balanced_thresholds = balanced_feedback(weights, thresholds, fit_fields, positive)

    def measure(state: torch.Tensor, status: dict) -> dict:
        code = state[:, code_rows]
        return {
            "classification": classification(code, templates, labels),
            "template_recall": reconstruction(code, expected),
            "image_recall": reconstruction(state[:, :PIXELS], images),
            "dynamics": status,
        }

    results, examples = {}, {}
    for name, w, theta, clamp in (
        ("whole_state", weights, thresholds, False),
        ("image_clamped", weights, thresholds, True),
        ("calibrated_clamped", weights, calibrated, True),
        ("calibrated_clamped_quarter_feedback", attenuated, calibrated, True),
        ("balanced_clamped_quarter_feedback", balanced_weights, balanced_thresholds, True),
    ):
        state, status = recall(initial, w, theta, max_steps=max_steps, clamp_image=clamp)
        results[name] = measure(state, status)
        examples[name] = state[:, code_rows]

    positive_median = fit_fields.masked_fill(~positive, torch.nan).nanmedian(dim=0).values
    negative_median = fit_fields.masked_fill(positive, torch.nan).nanmedian(dim=0).values
    median_thresholds = torch.where(
        positive_median.isfinite() & negative_median.isfinite(),
        (positive_median + negative_median) / 2,
        thresholds[code_rows],
    )
    first_codes = bipolar_sign(test_fields - median_thresholds)
    first_image = bipolar_sign(images @ weights[:PIXELS, :PIXELS].T - thresholds[:PIXELS])
    for name, pixels, clamp in (
        ("median_initial", first_image, False),
        ("median_initial_clamped", images, True),
    ):
        first_state = torch.cat((pixels, first_codes), dim=1)
        state, status = recall(first_state, weights, thresholds, max_steps=max_steps - 1, clamp_image=clamp)
        status["mean_steps"] += 1
        status["max_steps_used"] += 1
        status["steps_histogram"] = {str(int(step) + 1): count for step, count in status["steps_histogram"].items()}
        results[name] = measure(state, status)

    for name, theta in (("one_pass", thresholds), ("calibrated_one_pass", calibrated)):
        fields = test_fields - theta[code_rows]
        signs = bipolar_sign(fields)
        results[f"{name}_hamming"] = {
            "classification": classification(signs, templates, labels),
            "template_recall": reconstruction(signs, expected),
        }
        results[f"{name}_correlation"] = {"classification": classification(fields, templates, labels)}

    class_fields = torch.stack([fit_fields[train_labels == digit].mean(0) for digit in range(10)])
    centered_fields = test_fields - class_fields.mean(dim=0)
    centered_codes = templates - templates.mean(dim=0)
    results["centered_correlation"] = {
        "classification": classification(centered_fields, centered_codes, labels),
    }
    # Maximizing the following discriminant is nearest centroid in analog field space.
    profile_scores = 2 * test_fields @ class_fields.T - class_fields.square().sum(dim=1)
    class_identity = torch.eye(10, device=images.device)
    results["field_centroid"] = {"classification": classification(profile_scores, class_identity, labels)}

    # A separate supervised readout measures how much class information the fields retain.
    residuals = fit_fields - class_fields[train_labels]
    covariance = residuals.T @ residuals / (len(fit_fields) - len(class_fields))
    ridge = 0.1 * covariance.diag().mean()
    identity = torch.eye(TEMPLATE_BITS, dtype=images.dtype, device=images.device)
    discriminants = torch.linalg.solve(covariance + ridge * identity, class_fields.T).T
    linear_scores = test_fields @ discriminants.T - (class_fields * discriminants).sum(dim=1) / 2
    results["field_lda"] = {"classification": classification(linear_scores, class_identity, labels)}
    return results, examples


def save_archive(path: Path, **arrays: np.ndarray) -> None:
    """Write model weights or report examples atomically."""
    with TemporaryDirectory(dir=path.parent) as temporary:
        target = Path(temporary) / path.name
        np.savez_compressed(target, **arrays)
        target.replace(path)


def tensor_to_numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output-dir", type=Path, default=Path("etam_results"))
    parser.add_argument("--part", type=int, choices=(1, 2))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cutoff", type=int, default=127)
    parser.add_argument("--alpha", type=float, default=0.005)
    parser.add_argument("--train-steps", type=int, default=1000)
    parser.add_argument("--recall-steps", type=int, default=30)
    parser.add_argument("--workers", type=int, default=8, help="CPU thread count.")
    args = parser.parse_args()
    if min(args.workers, args.train_steps) < 1 or args.recall_steps < 2:
        parser.error("Workers and training steps must be positive. Recall needs at least two steps.")
    if not np.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("--alpha must be finite and positive.")
    return args


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    torch.set_num_threads(args.workers)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_x, train_y, test_x, test_y, fit_ids, test_ids = load_split(args.data_dir, args.cutoff, args.seed)
    assert len(fit_ids) == 55_000 and len(test_ids) == 5_000
    train = torch.as_tensor(train_x, dtype=torch.float32, device=device)
    images = torch.as_tensor(test_x, dtype=train.dtype, device=device)
    train_labels = torch.as_tensor(train_y, device=device)
    test_labels = torch.as_tensor(test_y, device=device)
    templates = torch.as_tensor(digit_templates(), dtype=train.dtype, device=device)
    train_codes = templates[train_labels]
    example_rows = np.asarray([np.flatnonzero(test_y == digit)[0] for digit in range(10)])
    example_index = torch.as_tensor(example_rows, device=device)
    distances = (templates.unsqueeze(0) != templates.unsqueeze(1)).sum(dim=2)
    protocol = {
        "seed": args.seed,
        "cutoff": args.cutoff,
        "noise_seed": args.seed + 1,
        "alpha": args.alpha,
        "train_step_limit": args.train_steps,
        "recall_step_limit": args.recall_steps,
        "train_count": len(fit_ids),
        "test_count": len(test_ids),
        "fit_indices_sha256": hashlib.sha256(fit_ids.astype("<i8").tobytes()).hexdigest(),
        "test_indices_sha256": hashlib.sha256(test_ids.astype("<i8").tobytes()).hexdigest(),
        "fit_counts": np.bincount(train_y, minlength=10).tolist(),
        "test_counts": np.bincount(test_y, minlength=10).tolist(),
        "template_distances": tensor_to_numpy(distances).tolist(),
        "constant_template_bits": int((templates == templates[0]).all(dim=0).sum().item()),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": str(torch.__version__),
    }

    for part in (args.part,) if args.part else (1, 2):
        mask = build_mask(part)
        patterns = train if part == 1 else torch.cat((train, train_codes), dim=1)
        experiment, saved = {}, {}
        render = {
            "image": test_x[example_rows],
            "label": test_y[example_rows],
            "index": test_ids[example_rows],
        }
        for method in METHODS:
            started = perf_counter()
            weights, thresholds, stats = fit(patterns, mask, method=method, alpha=args.alpha, max_steps=args.train_steps)
            fit_time = perf_counter() - started
            w = tensor_to_numpy(weights)
            theta = tensor_to_numpy(thresholds)
            active = tensor_to_numpy(mask.to("cpu"))
            assert np.count_nonzero(w[~active]) == 0 and np.all(w.diagonal() != 0)
            diag = w.diagonal()
            stats["nonzero_self_connections"] = int(np.count_nonzero(diag))
            stats["max_pair_asymmetry"] = float(np.max(np.abs(w - w.T)))
            stats["min_self_weight"] = float(diag.min())
            stats["training_reconstruction"] = reconstruction(
                bipolar_sign(patterns @ weights.T - thresholds), patterns,
            )
            print(f"Part {part} {method}: fitted in {fit_time:.2f}s", flush=True)
            if part == 1:
                test, examples = image_retrieval(train, train_labels, images, test_labels, weights, thresholds,
                                                 args.recall_steps, args.seed + 1)
            else:
                test, examples = template_retrieval(train, train_labels, train_codes, images, test_labels, templates,
                                                    weights, thresholds, args.recall_steps)
            experiment[method] = {"training": stats, "test": test, "fit_seconds": fit_time}
            saved[f"{method}_weights"] = w
            saved[f"{method}_thresholds"] = theta
            render.update({f"{method}_{key}": tensor_to_numpy(value[example_index]).astype(np.int8)
                           for key, value in examples.items()})
            print(f"Part {part} {method}: evaluated in {perf_counter() - started - fit_time:.2f}s", flush=True)
        save_archive(args.output_dir / f"part{part}_model.npz", mask=tensor_to_numpy(mask),
                     fit_indices=fit_ids, test_indices=test_ids, templates=tensor_to_numpy(templates), **saved)
        save_archive(args.output_dir / f"part{part}_examples.npz", **render)
        output = {"protocol": protocol, "part": part, "models": experiment}
        with TemporaryDirectory(dir=args.output_dir) as tmp:
            path = Path(tmp) / f"part{part}.json"
            path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
            path.replace(args.output_dir / path.name)


if __name__ == "__main__":
    main()
