"""Compare bitmap-ridge readouts on pixels, Hebbian fields, and ETAM fields."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from hw1.data import load_mnist

from .calibrate import PIXELS, choose_ridge, fit_bitmap_ridge
from .data import load_split


def paired_counts(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    """Count corrected and newly introduced label errors on identical inputs."""
    return {
        "corrected": int((~reference & candidate).sum().item()),
        "introduced": int((reference & ~candidate).sum().item()),
    }


def compare(data: Path, results: Path, device: torch.device) -> dict:
    *_, official_pixels, official_labels = load_mnist(data, cutoff=127)
    experiments = {}
    for seed in (2026, 2027):
        model_dir = results if seed == 2026 else results / "replication"
        fit, fit_labels, heldout, heldout_labels, fit_ids, heldout_ids = load_split(data, seed=seed)
        with np.load(model_dir / "part2_model.npz") as bank:
            if not (
                np.array_equal(fit_ids, bank["fit_indices"])
                and np.array_equal(heldout_ids, bank["test_indices"])
            ):
                raise ValueError(f"The saved weights do not match split {seed}.")
            codes = torch.as_tensor(bank["templates"], device=device, dtype=torch.float64)
            image_weights = {
                name: torch.as_tensor(
                    bank[f"{name}_weights"][PIXELS:, :PIXELS], device=device, dtype=codes.dtype,
                )
                for name in ("hebb", "etam")
            }
        y = torch.as_tensor(fit_labels, device=device)
        fit_pixels = torch.as_tensor(fit, device=device, dtype=codes.dtype)
        tests = {
            "holdout": (heldout, heldout_labels),
            "official": (official_pixels.astype(np.int8) * 2 - 1, official_labels),
        }
        test_tensors = {
            name: (
                torch.as_tensor(pixels, device=device, dtype=codes.dtype),
                torch.as_tensor(labels, device=device),
            )
            for name, (pixels, labels) in tests.items()
        }

        fits = {}
        correct = {name: {} for name in tests}
        for name, projection in (("pixels", None), *image_weights.items()):
            fields = fit_pixels if projection is None else fit_pixels @ projection.T
            ridge, tuning_counts = choose_ridge(fields, codes, y, seed)
            ((weights, bias),) = fit_bitmap_ridge(fields, codes[y], (ridge,))
            fits[name] = {"ridge": ridge, "tuning_correct": tuning_counts}
            for test_name, (pixels, labels) in test_tensors.items():
                test_fields = pixels if projection is None else pixels @ projection.T
                prediction = ((test_fields @ weights + bias) @ codes.T).argmax(1)
                correct[test_name][name] = prediction.eq(labels)

        summaries = {}
        for test_name, outcomes in correct.items():
            sample_count = outcomes["etam"].numel()
            counts = {name: int(mask.sum().item()) for name, mask in outcomes.items()}
            summaries[test_name] = {
                "samples": sample_count,
                "correct": counts,
                "accuracy": {name: count / sample_count for name, count in counts.items()},
                "etam_vs_hebb": paired_counts(outcomes["hebb"], outcomes["etam"]),
                "etam_vs_pixels": paired_counts(outcomes["pixels"], outcomes["etam"]),
            }

        # The independent control reruns the existing ETAM ridge protocol.
        reference = json.loads((model_dir / "raw_correlation.json").read_text())
        reference_keys = {"holdout": "holdout", "official": "official_test"}
        for test_name, key in reference_keys.items():
            if key in reference:
                previous = reference[key]["bitmap_ridge"]["classification"]["correct"]
                if previous != summaries[test_name]["correct"]["etam"]:
                    raise ValueError(f"ETAM ridge count differs from the saved result for {seed} {test_name}.")

        experiments[str(seed)] = {"fits": fits, "tests": summaries}
    return experiments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--results-dir", type=Path, default=Path("etam_results"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(8)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device,
    )
    results = compare(args.data_dir, args.results_dir, device)
    output = args.results_dir / "field_comparison.json"
    with NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(json.dumps(results, indent=2, allow_nan=False) + "\n")
            handle.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    print(output)


if __name__ == "__main__":
    main()
