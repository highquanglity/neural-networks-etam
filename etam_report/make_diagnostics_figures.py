"""Render paper figures for the controlled ETAM diagnostic experiments."""

import json

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

from make_figures import AMBER, CREAM, FIGURES, MUTED, PURPLE, RESULTS, TEAL, configure_style, grid, save


CORAL = "#b92c59"


def percent_axis(ax, top: float = 105) -> None:
    ax.set_ylim(0, top)
    ax.yaxis.set_major_locator(MultipleLocator(20 if top > 60 else 10))
    grid(ax, "y")


def shared_key(fig, ax, *, columns: int) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=columns, frameon=False,
               handlelength=1.8, columnspacing=1.4, handletextpad=0.6)


def margins(result: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.68, 2.45), sharex=True, sharey=True, layout="constrained")
    for ax, key, title in zip(axes, ("image", "template"), ("(a) Part I image rows", "(b) Part II template rows")):
        values = result[key]
        ax.axvspan(-30, 0, color=CREAM, alpha=0.7, zorder=0)
        ax.axvline(0, color=AMBER, linewidth=0.9, linestyle=":")
        for method, label, hue, dash in (("hebb", "Hebbian", TEAL, "--"), ("etam", "ETAM", PURPLE, "-")):
            sorted_margins = np.sort(values[method])
            x = np.r_[-30, sorted_margins, 3.2]
            y = 100 * np.r_[0, np.arange(1, len(sorted_margins) + 1), len(sorted_margins)] / len(sorted_margins)
            ax.step(x, y, where="post", color=hue, linewidth=1.65, linestyle=dash, label=label)
        ax.set_xscale("symlog", linthresh=1)
        ticks = (-25, -10, -4, -1, 0, 1, 2)
        ax.set_xticks(ticks, labels=[str(tick) for tick in ticks])
        ax.set(xlim=(-30, 3.2), xlabel="Worst signed training margin", title=title)
        ax.minorticks_off()
        percent_axis(ax)
    axes[0].set_ylabel("Varying-target neurons (%)")
    shared_key(fig, axes[0], columns=2)
    save(fig, "margin_distribution")


def step_axis(ax, start: int = 1) -> None:
    if start == 0:
        ax.set_xscale("symlog", linthresh=1)
        ticks = (0, 1, 2, 5, 12, 30)
    else:
        ax.set_xscale("log", base=2)
        ticks = (1, 2, 4, 8, 20, 30)
    ax.set_xticks(ticks, labels=[str(tick) for tick in ticks])
    ax.set_xlim(-0.075 if start == 0 else 0.91, 32)
    ax.minorticks_off()
    ax.set_xlabel("Updates")


def image_dynamics(result: dict, improvement: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.69, 2.47), sharey=True, layout="constrained")
    for ax, (position, key) in zip(axes, enumerate(("5", "10", "20"))):
        record = result[key]
        original = 100 * record["flips_per_image"] / 784
        for method, label, hue, marker, dash in (
            ("hebb", "Hebbian", TEAL, "s", "--"), ("etam", "Strict ETAM", PURPLE, "o", "-"),
        ):
            times = [0] + [row["step"] for row in record[method]]
            rates = [original] + [100 * row["error_rate"] for row in record[method]]
            ax.plot(times, rates, color=hue, marker=marker, markersize=3.2, linestyle=dash, label=label)
        local = 100 * (1 - improvement[key]["noise_aware_local"]["bit_accuracy"])
        ax.scatter(1, local, color=AMBER, marker="D", s=24, edgecolor="white", linewidth=0.5,
                   zorder=4, label="Noise-aware local")
        ax.axhline(original, color=MUTED, alpha=0.75, linewidth=0.75, linestyle=":")
        ax.set_title(f"({chr(97 + position)}) {record['flips_per_image']} pixel flips")
        step_axis(ax, start=0)
        ax.set_ylim(0, 38)
        ax.yaxis.set_major_locator(MultipleLocator(10))
        grid(ax, "y")
    axes[0].set_ylabel("Pixel error (%)")
    shared_key(fig, axes[0], columns=3)
    save(fig, "image_dynamics")


def template_dynamics(result: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.55), sharex=True, layout="constrained")
    variants = (
        ("strict", "Strict whole state", PURPLE, "o", "-"),
        ("clamped", "Image clamped", TEAL, "s", "--"),
        ("median_first", "First-step median", CORAL, "D", "-."),
    )
    for ax, title, measure, ylabel, ymax in zip(
        axes, ("(a) Classification", "(b) Exact bitmap"),
        ("accuracy", "exact_accuracy"), ("Digit accuracy (%)", "Exact templates (%)"), (60, 16),
    ):
        for key, label, hue, marker, dash in variants:
            rows = result[key]
            ax.plot([r["step"] for r in rows], [100 * r[measure] for r in rows],
                    color=hue, linestyle=dash, marker=marker, markersize=4, label=label)
        step_axis(ax)
        ax.set(title=title, ylabel=ylabel, ylim=(0, ymax))
        ax.yaxis.set_major_locator(MultipleLocator(10 if ymax >= 30 else 5))
        grid(ax, "y")
    shared_key(fig, axes[0], columns=3)
    save(fig, "template_dynamics")


def partial_cues(result: list[dict]) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.66, 2.55), sharex=True, sharey=True, layout="constrained")
    revealed = [row["revealed"] for row in result]
    for ax, measures, title in (
        (left, (("accuracy", "Recalled class", PURPLE, "o", "-"),
                ("cue_only_accuracy", "Revealed bits only", AMBER, "^", "--")), "(a) Classification"),
        (right, (("bit_accuracy", "Bitmap bits", TEAL, "s", "--"),
                 ("exact_accuracy", "Exact bitmap", PURPLE, "o", "-")), "(b) Template recovery"),
    ):
        for field, label, hue, marker, dash in measures:
            ax.plot(revealed, [100 * row[field] for row in result], label=label, color=hue,
                    marker=marker, linestyle=dash, markersize=4)
        ax.set(title=title, xlabel="True bits revealed at initialization", xlim=(-1.5, 99.5),
               xticks=(0, 16, 32, 48, 64, 80, 96))
        percent_axis(ax)
        ax.legend(loc="lower right", frameon=False, handlelength=1.5)
    left.set_ylabel("Accuracy (%)")
    save(fig, "partial_cues")


def geometry(result: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.66, 2.44), sharey=True, layout="constrained")
    for ax, key, field, title, label, ticks in (
        (axes[0], "rotations", "angle", "(a) Rotation", "Absolute rotation (degrees)", (0, 5, 10, 15, 20, 25)),
        (axes[1], "scales", "scale", "(b) Isotropic scaling", "Size factor", (0.75, 0.85, 1.0, 1.15, 1.25)),
    ):
        records = result[key]
        for method, name, hue, marker, dash in (
            ("strict", "Strict ETAM", PURPLE, "o", "-"),
            ("ridge", "Bitmap ridge", TEAL, "s", "--"),
            ("cnn_cue", "CNN-cued ETAM", CORAL, "D", "-."),
        ):
            ax.plot([r[field] for r in records], [100 * r["correct"][method] / r["samples"] for r in records],
                    color=hue, label=name, marker=marker, markersize=4, linestyle=dash)
        ax.set(title=title, xlabel=label, xticks=ticks)
        percent_axis(ax)
    axes[0].set_ylabel("Digit accuracy (%)")
    shared_key(fig, axes[0], columns=3)
    save(fig, "geometric_robustness")


def per_digit(result: dict) -> None:
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(6.66, 2.95), sharey=True, layout="constrained", gridspec_kw={"width_ratios": (1.04, 1)},
    )
    digits = np.arange(10)
    for index, (key, title, hue, marker) in enumerate((
        ("extreme", "Extreme midpoint", AMBER, "^"),
        ("median", "Median midpoint", CORAL, "s"),
        ("ridge", "Bitmap ridge", TEAL, "o"),
    )):
        rates = [100 * row["accuracy"] for row in result[key]["per_digit"]]
        left.scatter(rates, digits + (index - 1) * 0.19, label=title, color=hue, marker=marker,
                     s=19, edgecolor="white", linewidth=0.4, zorder=3)
    left.set(title="(a) Accuracy by true digit", xlabel="Accuracy (%)", ylabel="True digit",
             xticks=(0, 20, 40, 60, 80, 100), xlim=(-2, 102), yticks=digits, ylim=(9.58, -0.58))
    left.tick_params(axis="y", length=0)
    fixed = [row["fixed"] for row in result["paired"]]
    introduced = [-row["introduced"] for row in result["paired"]]
    right.barh(digits, introduced, height=0.59, color=CORAL, label="New error")
    right.barh(digits, fixed, height=0.59, color=TEAL, label="Corrected error")
    right.axvline(0, color=MUTED, linewidth=0.75)
    right.set(title="(b) Ridge vs. extreme midpoint", xlabel="Images changing correctness")
    right.tick_params(axis="y", length=0)
    right.xaxis.set_major_locator(MultipleLocator(100))
    for ax in (left, right):
        grid(ax, "x")
    first, labels = left.get_legend_handles_labels()
    more, other = right.get_legend_handles_labels()
    fig.legend(first + more, labels + other, loc="outside upper center", ncol=3,
               frameon=False, handlelength=1.2, columnspacing=1.2, handletextpad=0.5)
    save(fig, "calibration_by_digit")


def main() -> None:
    configure_style()
    FIGURES.mkdir(exist_ok=True)
    diagnostics = json.loads((RESULTS / "diagnostics.json").read_text())
    improvements = json.loads((RESULTS / "improvements.json").read_text())
    assert diagnostics["split_seed"] == improvements["split_seed"] == 2026
    margins(diagnostics["training_margins"])
    image_dynamics(diagnostics["image_dynamics"], improvements["local_noise"])
    template_dynamics(diagnostics["template_dynamics"])
    partial_cues(diagnostics["partial_cues"])
    geometry(diagnostics["geometry"])
    per_digit(diagnostics["per_digit"])


if __name__ == "__main__":
    main()
