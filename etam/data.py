"""Load the fixed ETAM holdout and its 8-column by 12-row digit codebook."""

from pathlib import Path

import numpy as np

from hw1.data import _load_split as _load_mnist_archive


# Original hand-drawn decimal bitmaps made for this experiment. Chapter 6
# Fig. 7 supplies letters A–J, so these decimal glyphs have separate provenance.
_DIGITS = (
    """
    ..####..
    .######.
    ##....##
    ##....##
    ##...###
    ##..#.##
    ##.#..##
    ###...##
    ##....##
    ##....##
    .######.
    ..####..
    """,
    """
    ...##...
    ..###...
    .####...
    ...##...
    ...##...
    ...##...
    ...##...
    ...##...
    ...##...
    ...##...
    .######.
    .######.
    """,
    """
    ..####..
    .######.
    ##....##
    ......##
    .....##.
    ....##..
    ...##...
    ..##....
    .##.....
    ##......
    ########
    ########
    """,
    """
    .#####..
    .######.
    .....###
    ......##
    .....##.
    ..####..
    ..#####.
    .....###
    ......##
    ##...###
    .######.
    ..####..
    """,
    """
    ....##..
    ...###..
    ..##.#..
    .##..#..
    ##...#..
    ##...#..
    ########
    ########
    .....#..
    .....#..
    .....#..
    .....#..
    """,
    """
    ########
    ########
    ##......
    ##......
    #####...
    #######.
    .....###
    ......##
    ......##
    ##...###
    .######.
    ..####..
    """,
    """
    ...####.
    ..#####.
    .###....
    ##......
    ##......
    ######..
    #######.
    ##....##
    ##....##
    ##....##
    .######.
    ..####..
    """,
    """
    ########
    ########
    ......##
    .....##.
    .....##.
    ....##..
    ...####.
    ...##...
    ..##....
    ..##....
    .##.....
    .##.....
    """,
    """
    ..####..
    .######.
    ##....##
    ##....##
    .######.
    ..####..
    .######.
    ##....##
    ##....##
    ##....##
    .######.
    ..####..
    """,
    """
    ..####..
    .######.
    ##....##
    ##....##
    ##....##
    .#######
    ..######
    ......##
    ......##
    ....###.
    .#####..
    .####...
    """,
)


# Reference fixture from Chapter 6, Fig. 7 (printed page 96).
# The course PDF image was sampled at each grid-cell center. All 45
# pairwise Hamming distances match the published Table 2.
_CHAPTER_LETTERS = (
    """
    ..####..
    .######.
    ########
    ###..###
    ##....##
    ##....##
    ##....##
    ########
    ########
    ########
    ##....##
    ##....##
    """,
    """
    ######..
    #######.
    .##..###
    .##...##
    .##..###
    .######.
    .######.
    .##..###
    .##...##
    .##..###
    #######.
    ######..
    """,
    """
    ..####..
    .######.
    ###..###
    ##....##
    ##......
    ##......
    ##......
    ##......
    ##....##
    ###..###
    .######.
    ..####..
    """,
    """
    ######..
    #######.
    .##..###
    .##...##
    .##...##
    .##...##
    .##...##
    .##...##
    .##...##
    .##..###
    #######.
    ######..
    """,
    """
    ########
    ########
    .##....#
    .##.....
    .##.....
    .######.
    .######.
    .##.....
    .##.....
    .##....#
    ########
    ########
    """,
    """
    ########
    ########
    .##....#
    .##.....
    .##.....
    .######.
    .######.
    .##.....
    .##.....
    .##.....
    .##.....
    .##.....
    """,
    """
    ..####..
    .######.
    ########
    ###..###
    ##....##
    ##......
    ##..####
    ##..####
    ##....##
    ###..###
    .#######
    ..####.#
    """,
    """
    ###..###
    ###..###
    .##..##.
    .##..##.
    .##..##.
    .######.
    .######.
    .######.
    .##..##.
    .##..##.
    ###..###
    ###..###
    """,
    """
    ..####..
    ..####..
    ...##...
    ...##...
    ...##...
    ...##...
    ...##...
    ...##...
    ...##...
    ...##...
    ..####..
    ..####..
    """,
    """
    .######.
    .######.
    ....##..
    ....##..
    ....##..
    ....##..
    ....##..
    ....##..
    #...##..
    ##.###..
    #####...
    .###....
    """,
)


def _bipolar_bitmaps(glyphs: tuple[str, ...]) -> np.ndarray:
    bits = [[1 if pixel == "#" else -1 for pixel in "".join(glyph.split())] for glyph in glyphs]
    return np.asarray(bits, dtype=np.int8)


def digit_templates() -> np.ndarray:
    """Return ten bipolar 96-bit templates, in digit order."""
    return _bipolar_bitmaps(_DIGITS)


def chapter_templates() -> np.ndarray:
    """Return the Chapter 6 example patterns A–J for verification experiments."""
    return _bipolar_bitmaps(_CHAPTER_LETTERS)


def load_split(
    data_dir: Path, cutoff: int = 127, seed: int = 2026, test_per_class: int = 500
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return bipolar train/test images, labels and source indices.

    The same number of records per digit are drawn without replacement from
    the official 60,000-image training archive. The rest are used for fitting.
    Both partitions retain their order within that archive.
    """
    if not 0 <= cutoff <= 255:
        raise ValueError("The MNIST cutoff must be between 0 and 255.")
    if test_per_class <= 0:
        raise ValueError("The number of test records per digit must be positive.")
    data_dir.mkdir(parents=True, exist_ok=True)
    binary, labels = _load_mnist_archive(data_dir, "train", 60_000, cutoff)

    rng = np.random.default_rng(seed)
    held_out = np.zeros(len(labels), dtype=bool)
    for digit in range(10):
        indices = np.flatnonzero(labels == digit)
        if test_per_class >= len(indices):
            raise ValueError(f"The holdout must leave at least one fitting record for digit {digit}.")
        held_out[rng.choice(indices, size=test_per_class, replace=False)] = True

    fit_ids = np.flatnonzero(~held_out)
    test_ids = np.flatnonzero(held_out)
    bipolar = binary.astype(np.int8)
    bipolar *= 2
    bipolar -= 1
    return bipolar[fit_ids], labels[fit_ids], bipolar[test_ids], labels[test_ids], fit_ids, test_ids
