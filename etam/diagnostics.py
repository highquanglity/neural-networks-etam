"""Measure how the saved ETAM networks behave under controlled recall changes."""

from __future__ import annotations

import argparse
import json
from math import cos, radians, sin
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .data import load_split
from .improve import CueEncoder, driven_recall, encoder_fields, image_tensor, sign, warp
from .recall import classification, recall, reconstruction


PIXELS = 784
CODE_BITS = 96
STEPS = (1, 2, 3, 4, 5, 8, 12, 20, 30)
REVEALED = (0, 4, 8, 12, 16, 24, 32, 48, 64, 96)
ROTATIONS = (0, 5, 10, 15, 20, 25)
SCALES = (0.75, 0.85, 0.925, 1.0, 1.075, 1.15, 1.25)


def tensor_bank(path: Path, fit_ids: np.ndarray, test_ids: np.ndarray, device: torch.device) -> dict:
    with np.load(path) as archive:
        if not (np.array_equal(fit_ids, archive["fit_indices"])
                and np.array_equal(test_ids, archive["test_indices"])):
            raise ValueError(f"The saved model uses a different split: {path}")
        return {key: torch.as_tensor(archive[key], device=device)
                for key in ("templates", "hebb_weights", "hebb_thresholds", "etam_weights", "etam_thresholds")}


def training_margins(part1: dict, part2: dict, images: torch.Tensor, labels: torch.Tensor) -> dict:
    """Worst signed fit margin for each varying image or template neuron."""
    result = {}
    for name, bank, x, first in (
        ("image", part1, images, 0),
        ("template", part2, torch.cat((images, part2["templates"][labels]), dim=1), PIXELS),
    ):
        states = x[:, first:]
        varying = (states > 0).any(0) & (states < 0).any(0)
        row = {"varying_rows": int(varying.sum().item()), "constant_rows": int((~varying).sum().item())}
        for method in ("hebb", "etam"):
            field = x @ bank[f"{method}_weights"][first:].T - bank[f"{method}_thresholds"][first:]
            worst = (field * states).amin(dim=0)[varying]
            row[method] = worst.cpu().tolist()
        result[name] = row
    return result


def image_dynamics(bank: dict, images: torch.Tensor, seed: int) -> dict:
    order = np.random.default_rng(seed + 1).random(images.shape, dtype=np.float32).argsort(axis=1)
    result = {}
    for percent in (5, 10, 20):
        flips = round(PIXELS * percent / 100)
        ids = torch.as_tensor(order[:, :flips].copy(), device=images.device)
        noisy = images.clone()
        noisy.scatter_(1, ids, -images.gather(1, ids))
        original_error = noisy != images
        row = {"flips_per_image": flips}
        for method in ("hebb", "etam"):
            entries = []
            for step in STEPS:
                restored, status = recall(noisy, bank[f"{method}_weights"], bank[f"{method}_thresholds"],
                                          max_steps=step)
                remaining_error = restored != images
                entries.append({
                    "step": step, "error_rate": remaining_error.float().mean().item(),
                    "corrected_pixels": int((original_error & ~remaining_error).sum().item()),
                    "introduced_pixels": int((~original_error & remaining_error).sum().item()),
                    "fixed_points": status["fixed_points"],
                })
            row[method] = entries
        result[str(percent)] = row
    return result


def bitmap_metrics(bits: torch.Tensor, glyphs: torch.Tensor, labels: torch.Tensor) -> dict:
    metrics = classification(bits, glyphs, labels)
    target = reconstruction(bits, glyphs[labels])
    return {"correct": metrics["correct"], "accuracy": metrics["accuracy"], "ties": metrics["ties"],
            "exact_accuracy": target["exact_accuracy"], "bit_accuracy": target["bit_accuracy"]}


def template_dynamics(bank: dict, train: torch.Tensor, train_labels: torch.Tensor,
                      images: torch.Tensor, labels: torch.Tensor) -> dict:
    glyphs = bank["templates"]
    w, theta = bank["etam_weights"], bank["etam_thresholds"]
    positive = glyphs[train_labels] > 0
    field = train @ w[PIXELS:, :PIXELS].T
    p = field.masked_fill(~positive, torch.nan).nanmedian(dim=0).values
    n = field.masked_fill(positive, torch.nan).nanmedian(dim=0).values
    median = torch.where(p.isfinite() & n.isfinite(), (p + n) / 2, theta[PIXELS:])
    zero = torch.cat((images, images.new_zeros((len(images), CODE_BITS))), dim=1)
    warm = sign(zero @ w.T - torch.cat((theta[:PIXELS], median)))
    result = {}
    for name, start, clamp, delay in (
        ("strict", zero, False, 0), ("clamped", zero, True, 0), ("median_first", warm, False, 1),
    ):
        evaluations = []
        for step in STEPS:
            if step == delay:
                bits, fixed, cycles = start[:, PIXELS:], 0, 0
            else:
                state, status = recall(start, w, theta, max_steps=step - delay, clamp_image=clamp)
                bits = state[:, PIXELS:]
                fixed, cycles = status["fixed_points"], status["cycles"]
            evaluations.append({"step": step, "fixed_points": fixed, "cycles": cycles,
                                **bitmap_metrics(bits, glyphs, labels)})
        result[name] = evaluations
    return result


def partial_cues(bank: dict, images: torch.Tensor, labels: torch.Tensor, seed: int) -> list[dict]:
    """Reveal a nested random subset of the true glyph only for this diagnostic."""
    glyphs = bank["templates"]
    expected = glyphs[labels]
    rng = np.random.default_rng(seed + 8)
    order = rng.random(expected.shape, dtype=np.float32).argsort(axis=1)
    result = []
    for count in REVEALED:
        positions = torch.as_tensor(order[:, :count].copy(), device=images.device)
        cue = torch.zeros_like(expected)
        cue.scatter_(1, positions, expected.gather(1, positions))
        initial = torch.cat((images, cue), dim=1)
        state, status = recall(initial, bank["etam_weights"], bank["etam_thresholds"])
        matching = classification(cue, glyphs, labels)
        result.append({"revealed": count, "cue_only_accuracy": matching["accuracy"],
                       "cue_only_ties": matching["ties"], "fixed_points": status["fixed_points"],
                       "cycles": status["cycles"], **bitmap_metrics(state[:, PIXELS:], glyphs, labels)})
    return result


def compare_digits(bank: dict, calibration: dict, images: torch.Tensor, labels: torch.Tensor) -> dict:
    glyphs = bank["templates"].double()
    f = images.double() @ bank["etam_weights"][PIXELS:, :PIXELS].double().T
    variants = {
        "extreme": f - calibration["extreme_midpoint"],
        "median": f - calibration["median_midpoint"],
        "ridge": f @ calibration["ridge"] + calibration["ridge_bias"],
    }
    results = {key: classification(value, glyphs, labels) for key, value in variants.items()}
    before = (variants["extreme"] @ glyphs.T).argmax(1) == labels
    after = (variants["ridge"] @ glyphs.T).argmax(1) == labels
    results["paired"] = [
        {"digit": digit, "fixed": int((~before & after & (labels == digit)).sum().item()),
         "introduced": int((before & ~after & (labels == digit)).sum().item())}
        for digit in range(len(glyphs))
    ]
    return results


def geometry_metrics(bank: dict, calibration: dict, models: list[CueEncoder],
                     images: torch.Tensor, labels: torch.Tensor) -> dict:
    glyphs, weights, thresholds = bank["templates"], bank["etam_weights"], bank["etam_thresholds"]

    def scores(x: torch.Tensor) -> dict:
        initial = torch.cat((x, x.new_zeros((len(x), CODE_BITS))), dim=1)
        state, _ = recall(initial, weights, thresholds)
        fields = x.double() @ weights[PIXELS:, :PIXELS].double().T
        mapped = fields @ calibration["ridge"] + calibration["ridge_bias"]
        _, analog = encoder_fields(models, x)
        driven, _ = driven_recall(x, analog, weights, thresholds)
        return {
            "strict": classification(state[:, PIXELS:], glyphs, labels)["correct"],
            "ridge": classification(mapped, glyphs, labels)["correct"],
            "cnn_cue": classification(driven, glyphs, labels)["correct"],
        }

    def geometric_view(angle: float, zoom: float) -> torch.Tensor:
        t = radians(angle)
        # Sampling uses the inverse geometric transform and fixed zero-ink padding.
        transform = images.new_tensor([[cos(t) / zoom, sin(t) / zoom, 0],
                                       [-sin(t) / zoom, cos(t) / zoom, 0]])
        transformed = warp(image_tensor(images), transform.expand(len(images), -1, -1))
        return sign(transformed.flatten(1))

    clean = scores(images)
    rotations = [{"angle": 0, "samples": len(images), "correct": clean}]
    for angle in ROTATIONS[1:]:
        positive, negative = (scores(geometric_view(a, 1)) for a in (angle, -angle))
        rotations.append({"angle": angle, "samples": 2 * len(images),
                          "correct": {key: count + negative[key] for key, count in positive.items()}})
    scales = [{"scale": scale, "samples": len(images),
               "correct": clean if scale == 1 else scores(geometric_view(0, scale))} for scale in SCALES]
    return {"rotations": rotations, "scales": scales}


@torch.no_grad()
def diagnose(pool: Path, data_dir: Path, device: torch.device) -> dict:
    seed = 2026
    x, y, z, q, fit_ids, test_ids = load_split(data_dir, seed=seed)
    train, images = (torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x, z))
    train_labels, labels = (torch.as_tensor(a, device=device) for a in (y, q))
    one = tensor_bank(pool / "part1_model.npz", fit_ids, test_ids, device)
    two = tensor_bank(pool / "part2_model.npz", fit_ids, test_ids, device)
    with np.load(pool / "raw_correlation_model.npz") as archive:
        calibration = {key: torch.as_tensor(archive[key], device=device) for key in
                       ("extreme_midpoint", "median_midpoint", "ridge", "ridge_bias")}
    models = []
    for weights in torch.load(pool / "cue_models.pt", map_location="cpu", weights_only=True):
        encoder = CueEncoder().to(device=device, memory_format=torch.channels_last).eval()
        encoder.load_state_dict(weights)
        models.append(encoder)
    report = {"split_seed": seed, "fit_samples": len(train), "holdout_samples": len(images)}
    for name, experiment, inputs in (
        ("training_margins", training_margins, (one, two, train, train_labels)),
        ("image_dynamics", image_dynamics, (one, images, seed)),
        ("template_dynamics", template_dynamics, (two, train, train_labels, images, labels)),
        ("partial_cues", partial_cues, (two, images, labels, seed)),
        ("per_digit", compare_digits, (two, calibration, images, labels)),
        ("geometry", geometry_metrics, (two, calibration, models, images, labels)),
    ):
        report[name] = experiment(*inputs)
        print(f"Finished {name.replace('_', ' ')}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output-dir", type=Path, default=Path("etam_results"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device,
    )
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
    result = diagnose(args.output_dir, args.data_dir, device)
    with NamedTemporaryFile(mode="w", dir=args.output_dir, delete=False) as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    Path(file.name).replace(args.output_dir / "diagnostics.json")


if __name__ == "__main__":
    main()
