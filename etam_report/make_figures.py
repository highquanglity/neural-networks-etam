"""Build the ETAM paper figures from the saved experiments and source."""

from io import BytesIO
import json
from pathlib import Path
from textwrap import dedent

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import MultipleLocator
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pygments import highlight
from pygments.formatters import ImageFormatter
from pygments.lexers import PythonLexer


REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
RESULTS = ROOT / "etam_results"
FIGURES = REPORT / "figures"
INK, MUTED, GRID = "#211838", "#575069", "#ddd8e7"
PURPLE, LILAC = "#6428c8", "#f0e8fe"
TEAL, MINT = "#007467", "#e3f4ef"
AMBER, CREAM = "#a25211", "#faefdc"


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 10.5,
        "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#8e859f", "axes.linewidth": 0.65, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    })


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)


def grid(ax, direction):
    ax.grid(axis=direction, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def box(ax, x, y, width, height, label, edge, fill):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0.13,rounding_size=0.12",
        edgecolor=edge, facecolor=fill, linewidth=1.05,
    ))
    ax.text(x + width / 2, y + height / 2, label, ha="center", va="center",
            color=edge, fontweight="semibold", fontsize=9.1)


def arrow(ax, start, end, color, curvature=0):
    ax.add_patch(FancyArrowPatch(
        start, end, connectionstyle=f"arc3,rad={curvature}",
        arrowstyle="-|>", mutation_scale=11, shrinkA=0, shrinkB=0,
        linewidth=1.2, color=color,
    ))


def architecture():
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(6.7, 2.67), layout="constrained", gridspec_kw={"width_ratios": (1, 1.16)},
    )
    for ax, title in zip((left, right), ("(a) Part I  |  Local image memory", "(b) Part II  |  Joint image–template memory")):
        ax.set(xlim=(0, 10), ylim=(0, 7.75))
        ax.set_title(title, loc="left", fontweight="semibold", pad=4)
        ax.set_axis_off()

    x0, y0, cell = 0.35, 0.88, 0.75
    for row in range(8):
        for col in range(8):
            fill = "#fcfaff"
            if col >= 3 and 2 <= row <= 6:
                fill = LILAC
            if col <= 2 and row <= 2:
                fill = MINT
            if (col, row) == (5, 4):
                fill = PURPLE
            if (col, row) == (0, 0):
                fill = TEAL
            left.add_patch(Rectangle(
                (x0 + col * cell, y0 + row * cell), cell, cell,
                facecolor=fill, edgecolor="#c0b5ce", linewidth=0.55,
            ))
    left.add_patch(Rectangle((x0 + 3 * cell, y0 + 2 * cell), 5 * cell, 5 * cell,
                             facecolor="none", edgecolor=PURPLE, linewidth=1.15))
    left.add_patch(Rectangle((x0, y0), 3 * cell, 3 * cell,
                             facecolor="none", edgecolor=TEAL, linewidth=1.15))
    left.text(6.66, 5.56, "Interior", color=PURPLE, fontweight="semibold", fontsize=9.2)
    left.text(6.66, 4.92, "25 inputs", color=INK, fontsize=9)
    left.text(6.66, 2.27, "Corner", color=TEAL, fontweight="semibold", fontsize=9.2)
    left.text(6.66, 1.63, "9 inputs", color=INK, fontsize=9)
    arrow(left, (6.57, 5.19), (6.35, 5.19), PURPLE)
    arrow(left, (6.55, 1.97), (2.68, 1.97), TEAL)
    left.text(x0, 0.27, "Detail of the 28 × 28 image grid", fontsize=8.8, color=MUTED)

    box(right, 0.25, 4.05, 3.45, 1.27, "Image state\n784 pixels", PURPLE, LILAC)
    box(right, 6.30, 4.05, 3.42, 1.27, "Template state\n96 pixels", TEAL, MINT)
    arrow(right, (1.28, 5.47), (2.68, 5.47), PURPLE, -0.75)
    arrow(right, (7.31, 5.47), (8.71, 5.47), TEAL, -0.75)
    right.text(2, 6.7, "Local feedback", ha="center", color=PURPLE, fontsize=9.0)
    right.text(8, 6.7, "Dense feedback", ha="center", color=TEAL, fontsize=9.0)
    arrow(right, (3.86, 4.68), (6.12, 4.68), INK)
    right.text(4.99, 4.95, "One way", ha="center", va="bottom", fontsize=8.3)
    right.text(4.99, 3.76, "75,264 weights", ha="center", va="top", fontsize=8.1, color=MUTED)

    right.plot([0.22, 9.78], [3.24, 3.24], color=GRID, linewidth=0.85)
    right.text(0.22, 2.72, "Training state", va="center", fontweight="semibold", fontsize=9)
    right.text(4.2, 2.72, "784 bipolar pixels + 96 class bits", va="center", fontsize=9)
    right.text(0.22, 1.93, "Test initialization", va="center", fontweight="semibold", fontsize=9)
    right.text(4.2, 1.93, "784 bipolar pixels + 96 zeros", va="center", fontsize=9)
    right.text(0.22, 0.91, r"Synchronous update    $v_{t+1}=\mathrm{sign}(Wv_t-\theta)$",
               va="center", fontsize=9.3, color=TEAL)
    save(fig, "architecture")


def noise(part1):
    fig, ax = plt.subplots(figsize=(3.37, 2.35), layout="constrained")
    models = {name: record["test"] for name, record in part1["models"].items()}
    levels = [0, 5, 10, 20]
    before = [100 * (1 - models["etam"][str(x)]["input"]["bit_accuracy"]) for x in levels]
    ax.plot(levels, before, color=MUTED, linestyle="--", marker="x", markersize=4, label="Corrupted input")
    for key, label, color, marker in (("hebb", "Hebbian recall", TEAL, "s"), ("etam", "ETAM recall", PURPLE, "o")):
        values = [100 * (1 - models[key][str(x)]["recall"]["bit_accuracy"]) for x in levels]
        ax.plot(levels, values, color=color, marker=marker, markersize=4, linewidth=1.65, label=label)
        if key == "etam":
            ax.annotate(f"{values[1]:.2f}%", (5, values[1]), xytext=(7, -7), textcoords="offset points",
                        color=PURPLE, fontsize=8, va="center")
            ax.annotate(f"{values[3]:.2f}%", (20, values[3]), xytext=(-8, 0), textcoords="offset points",
                        color=PURPLE, fontsize=8, ha="right", va="center")
    ax.set(xlim=(-0.7, 21), ylim=(-0.8, 38), xticks=levels,
           xlabel="Input corruption (% pixels flipped)", ylabel="Error vs. clean image (%)")
    ax.yaxis.set_major_locator(MultipleLocator(10))
    grid(ax, "y")
    ax.legend(loc="upper left", frameon=False, handlelength=1.75)
    save(fig, "noise")


READOUTS = (
    ("(a) Iterative binary recall", (
        ("whole_state", "Whole state"),
        ("image_clamped", "Image clamped"),
        ("median_initial", "First-step median"),
        ("median_initial_clamped", "First-step median + clamp"),
        ("calibrated_clamped", "Clamped + recentered"),
        ("calibrated_clamped_quarter_feedback", "Recentered + ¼ feedback"),
        ("balanced_clamped_quarter_feedback", "Balanced + ¼ feedback"),
    )),
    ("(b) Nonrecurrent readouts", (
        ("one_pass_hamming", "Hamming"),
        ("one_pass_correlation", "Correlation"),
        ("calibrated_one_pass_hamming", "Recentered Hamming"),
        ("calibrated_one_pass_correlation", "Recentered correlation"),
        ("centered_correlation", "Centered correlation"),
        ("field_centroid", "Field centroid"),
        ("field_lda", "Field LDA"),
    )),
)


def readouts(part2):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.03), sharex=True, layout="constrained")
    for ax, (title, modes) in zip(axes, READOUTS):
        ax.axvline(10, color=MUTED, linestyle=":", linewidth=0.85)
        for j, (method, label, color) in enumerate((("hebb", "Hebbian", TEAL), ("etam", "ETAM", PURPLE))):
            y = np.arange(len(modes)) + (j - 0.5) * 0.32
            values = [100 * part2["models"][method]["test"][mode]["classification"]["accuracy"] for mode, _ in modes]
            bars = ax.barh(y, values, height=0.30, color=color, label=label)
            ax.bar_label(bars, fmt="%.2f", fontsize=7.5, color=color, padding=3)
        ax.set(title=title, xlabel="Test digit accuracy (%)", xlim=(0, 100),
               ylim=(len(modes) - 0.52, -0.48),
               yticks=np.arange(len(modes)), yticklabels=[label for _, label in modes])
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(MultipleLocator(20))
        grid(ax, "x")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    save(fig, "readouts")


def annotate_cells(ax, values, fraction, light_cutoff, font_size=7.1, *, zero=False):
    for row, col in np.ndindex(values.shape):
        if values[row, col] or zero:
            color = "white" if fraction[row, col] > light_cutoff else INK
            ax.text(col, row, f"{int(values[row, col])}", color=color, fontsize=font_size,
                    ha="center", va="center")


def confusion(part2):
    test = part2["models"]["etam"]["test"]
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.9), sharey=True, layout="constrained")
    cmap = LinearSegmentedColormap.from_list("template_confusion", ["#fcf9ff", "#d4b9f8", "#9254d8", "#4a1d92"])
    images = []
    for ax, key, title in zip(
        axes, ("whole_state", "balanced_clamped_quarter_feedback"),
        ("(a) Whole-state ETAM", "(b) Balanced + ¼ feedback"),
    ):
        counts = np.asarray(test[key]["classification"]["confusion"])
        rates = 100 * counts / counts.sum(axis=1, keepdims=True)
        images.append(ax.imshow(rates, cmap=cmap, vmin=0, vmax=100))
        annotate_cells(ax, counts, rates, 62)
        ax.set(title=title, xlabel="Predicted digit", xticks=range(10), yticks=range(10))
        ax.tick_params(length=0)
    axes[0].set_ylabel("True digit")
    bar = fig.colorbar(images[0], ax=axes, fraction=0.053, pad=0.035, ticks=[0, 25, 50, 75, 100])
    bar.set_label("Samples of true digit (%)")
    save(fig, "confusion")


def decorate_tile(ax, image, color):
    ax.imshow(image, cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(color)
        spine.set_linewidth(0.72)


def templates(part2, codes):
    distances = np.asarray(part2["protocol"]["template_distances"])
    assert np.array_equal(distances, (codes[:, None] != codes[None, :]).sum(axis=2))
    fig = plt.figure(figsize=(6.6, 2.72), layout="constrained")
    columns = fig.add_gridspec(1, 2, width_ratios=(1.12, 1))
    left = columns[0].subgridspec(2, 5, wspace=0.13, hspace=0.23)
    for i, code in enumerate(codes):
        ax = fig.add_subplot(left[i // 5, i % 5])
        decorate_tile(ax, code.reshape(12, 8), PURPLE)
        ax.set_anchor("S" if i < 5 else "N")
        ax.set_title(str(i), fontsize=8.8, pad=2.5)
    right = fig.add_subplot(columns[1])
    cmap = LinearSegmentedColormap.from_list("hamming_distance", ["#fbf9fe", "#d6bafe", "#7a43ce", "#3e117f"])
    vmax = int(distances.max())
    im = right.imshow(distances, cmap=cmap, vmin=0, vmax=vmax)
    annotate_cells(right, distances, distances / vmax, 0.63, font_size=7, zero=True)
    minimum = distances[distances > 0].min()
    for row, col in np.argwhere(distances == minimum):
        right.add_patch(Rectangle((col - 0.49, row - 0.49), 0.98, 0.98, fill=False, edgecolor=AMBER, linewidth=1.3))
    right.set(xticks=range(10), yticks=range(10), xlabel="Digit", ylabel="Digit", title="Pairwise distance")
    right.tick_params(length=0)
    bar = fig.colorbar(im, ax=right, fraction=0.06, pad=0.09, ticks=[0, 15, 30, 45, vmax])
    bar.set_label("Hamming distance (bits)")
    save(fig, "templates")


def examples(part1_examples, part2_examples, codes):
    samples = np.arange(0, 10, 2)
    true_digits = part2_examples["label"]
    assert np.array_equal(part1_examples["index"], part2_examples["index"])
    assert np.array_equal(part1_examples["label"], true_digits)
    clean = part1_examples["image"]
    corrupted = part1_examples["etam_corrupted"]
    restored = part1_examples["etam_restored"]
    input_errors = np.count_nonzero(corrupted != clean, axis=1)
    pixel_errors = np.count_nonzero(restored != clean, axis=1)
    assert np.all(input_errors == input_errors[0])

    target = codes[true_digits]
    whole = part2_examples["etam_whole_state"]
    balanced = part2_examples["etam_balanced_clamped_quarter_feedback"]
    image_rows = (("Clean", clean), (f"{input_errors[0]} flips", corrupted), ("ETAM recall", restored))
    template_rows = (("Target", target), ("Whole state", whole), ("Balanced\n¼ feedback", balanced))
    fig = plt.figure(figsize=(6.7, 2.66))
    glyph_cmap = LinearSegmentedColormap.from_list("example_glyph", ["#fcfbfe", INK])
    fig.add_artist(plt.Line2D((0.505, 0.505), (0.06, 0.96), color=GRID, linewidth=0.8,
                             transform=fig.transFigure))

    relative_centers = 0.148 + 0.071 * np.arange(samples.size)
    panels = (
        (0.012, "(a) Part I  |  Image recall", image_rows, (28, 28)),
        (0.527, "(b) Part II  |  Template recall", template_rows, (12, 8)),
    )
    for offset, title, rows, shape in panels:
        columns = offset + relative_centers
        fig.text(offset, 0.963, title, fontsize=10.1, fontweight="semibold", va="top")
        fig.text(offset, 0.836, "True digit", fontsize=8.4, color=MUTED, va="center")
        for col, digit in zip(columns, samples):
            fig.text(col, 0.836, str(true_digits[digit]), ha="center", va="center", fontsize=8.7)
        for (label, values), y in zip(rows, (0.717, 0.492, 0.24)):
            fig.text(offset, y, label, fontsize=8.35, fontweight="semibold", va="center")
            for col, digit in zip(columns, samples):
                ax = fig.add_axes((col - 0.0315, y - 0.080, 0.063, 0.160))
                ax.imshow(values[digit].reshape(shape), cmap=glyph_cmap, vmin=-1, vmax=1,
                          interpolation="nearest")
                ax.set(xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color(GRID)
                    spine.set_linewidth(0.65)

    # The displayed digit uses the same nearest Hamming code and tie order as recall.py.
    for values, y in ((whole, 0.381), (balanced, 0.129)):
        distances = np.count_nonzero(values[:, None, :] != codes[None, :, :], axis=2)
        predicted = distances.argmin(axis=1)
        bit_errors = distances[np.arange(true_digits.size), true_digits]
        for col, digit in zip(panels[1][0] + relative_centers, samples):
            label_color = TEAL if predicted[digit] == true_digits[digit] else AMBER
            fig.text(col, y, f"{predicted[digit]} / {bit_errors[digit]}",
                     color=label_color, fontsize=8.2, fontweight="semibold", ha="center", va="center")

    for col, digit in zip(panels[0][0] + relative_centers, samples):
        change = int(np.sign(pixel_errors[digit] - input_errors[digit]))
        color = {-1: TEAL, 0: MUTED, 1: AMBER}[change]
        fig.text(col, 0.129, str(pixel_errors[digit]), color=color,
                 fontsize=8.2, fontweight="semibold", ha="center", va="center")
    fig.text(panels[0][0], 0.035, "Final pixel errors / 784", fontsize=8.2, color=MUTED)
    fig.text(panels[1][0], 0.035, "Predicted digit / wrong bits out of 96", fontsize=8.2, color=MUTED)
    save(fig, "examples")


def snippets():
    specs = (
        ("model.py", "    positions = torch.arange", "    return mask", "code_mask"),
        ("model.py", "            rotation = patterns", "            accepted[active] += 1", "code_train"),
        ("recall.py", "            previous = states[active]", "                history[step, active] =", "code_recall"),
    )
    for filename, first, last, output in specs:
        source = (ROOT / "etam" / filename).read_text().splitlines()
        start = next(i for i, line in enumerate(source) if line.startswith(first))
        stop = next(i for i, line in enumerate(source[start:], start) if line.startswith(last)) + 1
        snippet = dedent("\n".join(source[start:stop])) + "\n"
        raw = highlight(snippet, PythonLexer(), ImageFormatter(
            style="friendly", font_name="DejaVu Sans Mono", font_size=19, line_pad=3, image_pad=12,
            line_number_start=start + 1, line_number_chars=3, line_number_bg="#ece6f8", line_number_fg=MUTED,
        ))
        with Image.open(BytesIO(raw)) as clip:
            panel = Image.new("RGB", (clip.width, clip.height + 36), "#f7f4fa")
            panel.paste(clip, (0, 36))
        draw = ImageDraw.Draw(panel)
        draw.rectangle((0, 0, panel.width, 35), fill="#e7dcf7")
        draw.text((12, 8), f"etam/{filename}  |  lines {start + 1}–{stop}", fill=INK,
                  font=ImageFont.truetype("DejaVuSansMono.ttf", 16))
        panel.save(FIGURES / f"{output}.png", optimize=True)


def main():
    FIGURES.mkdir(exist_ok=True)
    configure_style()
    part1, part2 = [json.loads((RESULTS / f"part{i}.json").read_text()) for i in (1, 2)]
    with np.load(RESULTS / "part2_model.npz", allow_pickle=False) as model:
        codes = model["templates"]
    architecture()
    noise(part1)
    readouts(part2)
    confusion(part2)
    templates(part2, codes)
    with np.load(RESULTS / "part1_examples.npz") as left, np.load(RESULTS / "part2_examples.npz") as right:
        examples(left, right, codes)
    snippets()


if __name__ == "__main__":
    main()
