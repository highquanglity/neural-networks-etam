"""Plot t-SNE of the saved ETAM template fields before and after calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tsne_plot import SEED, run

from .data import load_split


ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def etam_features(data: Path, results: Path) -> tuple:
    _, _, pixels, labels, fit_ids, test_ids = load_split(data, seed=SEED)
    with np.load(results / "part2_model.npz") as bank:
        if not (np.array_equal(fit_ids, bank["fit_indices"]) and np.array_equal(test_ids, bank["test_indices"])):
            raise ValueError("Saved ETAM weights belong to a different split.")
        glyphs = bank["templates"].astype(np.float64)
        projections = pixels.astype(np.float64) @ bank["etam_weights"][784:, :784].astype(np.float64).T
    with np.load(results / "raw_correlation_model.npz") as calibration:
        midpoint = projections - calibration["extreme_midpoint"]
        ridge = projections @ calibration["ridge"] + calibration["ridge_bias"]
    references = read(results / "raw_correlation.json")["holdout"]
    baseline = (midpoint @ glyphs.T).argmax(1)
    calibrated = (ridge @ glyphs.T).argmax(1)
    assert np.count_nonzero(baseline == labels) == references["extreme_midpoint"]["classification"]["correct"]
    assert np.count_nonzero(calibrated == labels) == references["bitmap_ridge"]["classification"]["correct"]
    return labels, test_ids, (
        ("Extreme-midpoint fields", midpoint, baseline, "Extreme-midpoint correlation"),
        ("Bitmap-ridge fields", ridge, calibrated, "Bitmap-ridge correlation"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/mnist")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "etam_results")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "etam_report/figures")
    args = parser.parse_args()
    run("etam", etam_features(args.data_dir, args.results_dir), args.results_dir, args.figure_dir)


if __name__ == "__main__":
    main()
