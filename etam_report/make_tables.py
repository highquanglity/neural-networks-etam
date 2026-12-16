"""Generate report tables from the saved ETAM experiments."""

import json
from pathlib import Path

import numpy as np


REPORT = Path(__file__).resolve().parent
RESULTS = REPORT.parent / "etam_results"
METHODS = ("hebb", "etam")
RECURRENT = (
    ("whole_state", "Whole-state ETAM protocol"),
    ("image_clamped", "Image clamped"),
    ("median_initial", "First-step median"),
    ("median_initial_clamped", "First-step median, clamped"),
    ("calibrated_clamped", "Clamped, midpoint calibrated"),
    ("calibrated_clamped_quarter_feedback", r"Midpoint, $\frac14$ feedback"),
    ("balanced_clamped_quarter_feedback", r"Balanced cue, $\frac14$ feedback"),
)
ONE_PASS = (
    ("one_pass_hamming", "Hamming"),
    ("one_pass_correlation", "Raw code correlation"),
    ("calibrated_one_pass_hamming", "Midpoint-calibrated Hamming"),
    ("calibrated_one_pass_correlation", "Midpoint-calibrated correlation"),
    ("centered_correlation", "Centered code correlation"),
    ("field_centroid", "Nearest field centroid"),
    ("field_lda", "Regularized linear discriminant"),
)


def load(path: str) -> dict:
    return json.loads((RESULTS / path).read_text())


def percent(value: float) -> str:
    return f"{100 * value:.2f}"


def table_row(*cells: object) -> str:
    return " & ".join(map(str, cells)) + r" \\"


def macro(name: str, content: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{content}}}"


def write_tables() -> None:
    one = load("part1.json")
    two = load("part2.json")
    replica = load("replication/part2.json")
    chapter = load("chapter_verification.json")["chapter"]
    assert one["protocol"]["test_indices_sha256"] == two["protocol"]["test_indices_sha256"]
    assert all(run["protocol"]["train_count"] == 55_000 and run["protocol"]["test_count"] == 5000
               for run in (one, two, replica))
    p1, p2, p2_repeat = (run["models"] for run in (one, two, replica))
    strict_accuracy = percent(p2["etam"]["test"]["whole_state"]["classification"]["accuracy"])
    balanced_accuracy = percent(p2["etam"]["test"]["balanced_clamped_quarter_feedback"]["classification"]["accuracy"])
    median_accuracy = percent(p2["etam"]["test"]["median_initial"]["classification"]["accuracy"])
    profile_accuracy = percent(p2["etam"]["test"]["field_lda"]["classification"]["accuracy"])
    clean_pixels = percent(p1["etam"]["test"]["0"]["recall"]["bit_accuracy"])

    # Table percentages are unitless numerals. Prose macros include the percent sign.
    macros = [
        macro("StrictAccuracy", strict_accuracy + r"\%"),
        macro("BalancedAccuracy", balanced_accuracy + r"\%"),
        macro("MedianAccuracy", median_accuracy + r"\%"),
        macro("ProfileAccuracy", profile_accuracy + r"\%"),
        macro("CleanPixels", clean_pixels + r"\%"),
    ]
    noise_rows = []
    for level in ("0", "5", "10", "20"):
        hebb, etam = (p1[m]["test"][level] for m in METHODS)
        noise_rows.append(table_row(
            hebb["flips_per_image"], percent(hebb["input"]["bit_accuracy"]),
            percent(hebb["recall"]["bit_accuracy"]), percent(etam["recall"]["bit_accuracy"]),
            percent(etam["recall"]["exact_accuracy"]), f'{etam["dynamics"]["timeouts"]:,}',
        ))
    macros.append(macro("NoiseRows", "\n".join(noise_rows)))

    training_rows = []
    for part, runs in ((1, p1), (2, p2)):
        for method in METHODS:
            current = runs[method]["training"]
            training_rows.append(table_row(
                f"{part} {method.upper()}",
                f'{current["final_half_gap"]["mean"]:.3f}',
                current["nonpositive_margin_rows"],
                f'{current["accepted_steps"]:,}',
                percent(current["training_reconstruction"]["bit_accuracy"]),
            ))
    macros.append(macro("TrainingRows", "\n".join(training_rows)))

    recall_rows = []
    for key, label in RECURRENT:
        first, second = (p2[m]["test"][key] for m in METHODS)
        recall_rows.append(table_row(
            label, percent(first["classification"]["accuracy"]), percent(second["classification"]["accuracy"]),
            percent(second["template_recall"]["bit_accuracy"]),
            f'{second["template_recall"]["exact_correct"]:,}',
            f'{second["dynamics"]["mean_steps"]:.2f}',
        ))
    macros.append(macro("RecallRows", "\n".join(recall_rows)))

    one_pass_rows = []
    for key, label in ONE_PASS:
        first, second = (p2[m]["test"][key]["classification"]["accuracy"] for m in METHODS)
        one_pass_rows.append(table_row(label, percent(first), percent(second)))
    macros.append(macro("OnePassRows", "\n".join(one_pass_rows)))

    repeat_rows = []
    for key, label in (RECURRENT[0], RECURRENT[2], RECURRENT[-1], ONE_PASS[-1]):
        first, second = (run["etam"]["test"][key]["classification"]["accuracy"] for run in (p2, p2_repeat))
        repeat_rows.append(table_row(label, percent(first), percent(second)))
    macros.append(macro("RepeatRows", "\n".join(repeat_rows)))

    with np.load(RESULTS / "part2_model.npz") as a, np.load(RESULTS / "replication/part2_model.npz") as b:
        overlap = np.intersect1d(a["test_indices"], b["test_indices"]).size
    macros.append(macro("RepeatOverlap", str(overlap)))
    macros.append(macro("ChapterClean", str(chapter["clean_exact_patterns"])))
    for flips, name in (("10", "ChapterTenFlips"), ("20", "ChapterTwentyFlips")):
        count = chapter["corruptions"][flips]["reconstruction"]["exact_correct"]
        macros.append(macro(name, str(count)))

    calibration = load("raw_correlation.json")
    calibration_repeat = load("replication/raw_correlation.json")
    assert calibration["holdout_count"] == calibration_repeat["holdout_count"] == 5000
    for data, source in ((calibration, p2), (calibration_repeat, p2_repeat)):
        assert data["holdout"]["extreme_midpoint"]["classification"]["correct"] == (
            source["etam"]["test"]["calibrated_one_pass_correlation"]["classification"]["correct"]
        )
    calibration_rows = []
    for key, label in (
        ("original_threshold", "Original thresholds"),
        ("extreme_midpoint", "Extreme midpoints"),
        ("median_midpoint", "Median midpoints"),
        ("positive_gains", "Positive gains and offsets"),
        ("bitmap_ridge", "Bitmap ridge calibration"),
    ):
        variants = (calibration["holdout"], calibration_repeat["holdout"], calibration["official_test"])
        calibration_rows.append(table_row(
            label, *(percent(run[key]["classification"]["accuracy"]) for run in variants),
        ))
    macros.append(macro("CalibrationRows", "\n".join(calibration_rows)))
    ridge_accuracy = calibration["holdout"]["bitmap_ridge"]["classification"]["accuracy"]
    macros.append(macro("RidgeBitmapAccuracy", percent(ridge_accuracy) + r"\%"))

    improvements = load("improvements.json")
    repeat_cues = load("replication/improvements.json")
    assert improvements["holdout_count"] == repeat_cues["holdout_count"] == 5000
    assert improvements["fit_count"] == repeat_cues["fit_count"] == 55_000
    holdout = improvements["digit_holdout"]
    official = improvements["digit_official_test"]
    repeat = repeat_cues["digit_holdout"]
    cue_rows = []
    for key, label in (
        ("single_encoder_soft", "Single encoder, analog score"),
        ("ensemble_soft", "Cue ensemble, analog score"),
        ("ensemble_hard", "Cue ensemble, bipolar Hamming"),
        ("warm_start", "Cue at initialization only"),
        ("continuous_cue", "Continuous cue with ETAM"),
        ("protected_cue", "Protect strong cue bits with ETAM"),
    ):
        values = [split[key] for split in (holdout, repeat, official)]
        scores = [percent(r.get("classification", r)["accuracy"]) for r in values]
        if "reconstruction" in values[0]:
            exact = percent(values[0]["reconstruction"]["exact_accuracy"])
        elif key == "ensemble_hard":
            exact = percent(holdout["encoder_hard_reconstruction"]["exact_accuracy"])
        else:
            exact = "--"
        cue_rows.append(table_row(label, *scores, exact))
    macros.append(macro("CueRows", "\n".join(cue_rows)))
    macros.append(macro("CueAccuracy", percent(holdout["continuous_cue"]["classification"]["accuracy"]) + r"\%"))
    macros.append(macro("CueOfficial", percent(official["continuous_cue"]["classification"]["accuracy"]) + r"\%"))
    macros.append(macro("CueFitParameters", f'{improvements["parameters_per_encoder"]:,}'))
    noise_improvements = []
    for level in ("5", "10", "20"):
        record = improvements["local_noise"][level]
        errors = [percent(1 - record[key]["bit_accuracy"])
                  for key in ("input", "strict_etam", "noise_aware_local")]
        noise_improvements.append(table_row(record["flips"], *errors))
    macros.append(macro("NoiseImprovementRows", "\n".join(noise_improvements)))
    (REPORT / "tables.tex").write_text("% Generated from etam_results by make_tables.py.\n" + "\n\n".join(macros) + "\n")


if __name__ == "__main__":
    write_tables()
