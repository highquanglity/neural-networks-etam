"""Ablate image updates and template feedback in saved zero-cue ETAM fits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .data import load_split
from .model import IMAGE_NEURONS, TEMPLATE_NEURONS
from .recall import classification, recall, reconstruction


def compare(data: Path, results: Path, device: torch.device) -> dict:
    repeated = {}
    for seed in (2026, 2027):
        pool = results if seed == 2026 else results / "replication"
        _, _, images, labels, fit_ids, test_ids = load_split(data, seed=seed)
        with np.load(pool / "part2_model.npz") as model:
            if not (np.array_equal(model["fit_indices"], fit_ids)
                    and np.array_equal(model["test_indices"], test_ids)):
                raise ValueError(f"Saved model indices do not match split {seed}.")
            weights = torch.as_tensor(model["etam_weights"], device=device)
            thresholds = torch.as_tensor(model["etam_thresholds"], device=device)
            templates = torch.as_tensor(model["templates"], dtype=weights.dtype, device=device)

        target = torch.as_tensor(labels, device=device)
        image = torch.as_tensor(images, dtype=weights.dtype, device=device)
        initial = torch.cat((image, image.new_zeros(len(image), TEMPLATE_NEURONS)), dim=1)
        first, _ = recall(initial, weights, thresholds, max_steps=1)
        first_bits = first[:, IMAGE_NEURONS:]
        no_feedback = weights.clone()
        no_feedback[IMAGE_NEURONS:, IMAGE_NEURONS:] = 0

        metrics = {}
        for image_mode, clamp in (("updates_image", False), ("clamp_image", True)):
            for feedback, matrix in (("feedback_on", weights), ("feedback_off", no_feedback)):
                state, dynamics = recall(initial, matrix, thresholds, clamp_image=clamp)
                bits = state[:, IMAGE_NEURONS:]
                digits = classification(bits, templates, target)
                bitmap = reconstruction(bits, templates[target])
                metrics[f"{image_mode}_{feedback}"] = {
                    "correct_digits": digits["correct"],
                    "exact_templates": bitmap["exact_correct"],
                    "fixed_points": dynamics["fixed_points"],
                    "cycles": dynamics["cycles"],
                    "timeouts": dynamics["timeouts"],
                }
                if clamp and feedback == "feedback_off":
                    torch.testing.assert_close(bits, first_bits, atol=0, rtol=0)
                if feedback == "feedback_on":
                    baseline_key = "image_clamped" if clamp else "whole_state"
                    baseline = json.loads((pool / "part2.json").read_text())["models"]["etam"]["test"][baseline_key]
                    if digits["confusion"] != baseline["classification"]["confusion"]:
                        raise ValueError(f"Saved confusion matrix does not match {seed} {baseline_key}.")
                    if bitmap["exact_correct"] != baseline["template_recall"]["exact_correct"]:
                        raise ValueError(f"Saved template count does not match {seed} {baseline_key}.")
        repeated[str(seed)] = {"samples": len(image), "conditions": metrics}
    return repeated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--results-dir", type=Path, default=Path("etam_results"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(8)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    output = compare(args.data_dir, args.results_dir, torch.device(device))
    with TemporaryDirectory(dir=args.results_dir) as directory:
        path = Path(directory) / "feedback_comparison.json"
        path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
        path.replace(args.results_dir / path.name)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
