"""Check ETAM against a small analytic case and the Chapter 6 letter patterns."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import chapter_templates
from .model import build_mask, fit
from .recall import recall, reconstruction


# Chapter 6 Table 2 has these Hamming distances for the Fig. 7 patterns A–J.
CHAPTER_DISTANCES = (
    (0, 44, 36, 36, 56, 57, 24, 46, 68, 56),
    (44, 0, 34, 10, 20, 27, 32, 24, 58, 50),
    (36, 34, 0, 28, 42, 45, 16, 54, 48, 46),
    (36, 10, 28, 0, 26, 33, 30, 34, 60, 56),
    (56, 20, 42, 26, 0, 13, 46, 24, 50, 48),
    (57, 27, 45, 33, 13, 0, 53, 27, 49, 43),
    (24, 32, 16, 30, 46, 53, 0, 48, 56, 50),
    (46, 24, 54, 34, 24, 27, 48, 0, 66, 52),
    (68, 58, 48, 60, 50, 49, 56, 66, 0, 28),
    (56, 50, 46, 56, 48, 43, 50, 52, 28, 0),
)


def verify_core() -> dict:
    local = build_mask(1)
    augmented = build_mask(2)
    assert local[0].sum().item() == 9
    assert local[2 * 28 + 2].sum().item() == 25
    assert local.sum().item() == 17_956
    assert augmented.sum().item() == 102_436
    assert augmented.diag().all()
    assert torch.equal(augmented[:784, :784], local)
    assert not augmented[:784, 784:].any()
    assert augmented[784:, :].all()

    samples = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    mask = torch.ones((2, 2), dtype=torch.bool)
    initial, zero, _ = fit(samples, mask, method="hebb")
    reference = torch.tensor([[3.0, 1.0], [1.0, 3.0]], dtype=samples.dtype) / 10**0.5
    torch.testing.assert_close(initial, reference)
    assert not zero.any()
    expected_shift = torch.tensor([1.0, -1.0], dtype=samples.dtype) / 10**0.5

    # The first critical pair differs only in the row's target coordinate.
    expected = reference + 0.4 * torch.eye(2, dtype=samples.dtype)
    expected /= torch.linalg.vector_norm(expected, dim=1, keepdim=True)
    updated, shifted, stats = fit(samples, mask, alpha=0.2, max_steps=1)
    torch.testing.assert_close(updated, expected)
    torch.testing.assert_close(shifted, torch.stack((expected[0, 1], -expected[1, 0])))
    assert stats["accepted_steps"] == 2

    # Reject a rotation but retain the midpoint of the accepted direction.
    unchanged, midpoint, stats = fit(samples, mask, alpha=0.2, tolerance=1.0)
    torch.testing.assert_close(unchanged, reference)
    torch.testing.assert_close(midpoint, expected_shift)
    assert stats["accepted_steps"] == 0 and stats["attempted_steps"] == 2
    assert stats["capped_rows"] == 0

    constant = torch.tensor([[1., -1.], [1., -1.]], dtype=samples.dtype)
    weights, thresholds, stats = fit(constant, mask)
    assert stats["constant_rows"] == 2
    assert (thresholds.abs() > weights.abs().sum(dim=1)).all()
    fixed, cycle_stats = recall(constant, weights, thresholds)
    assert torch.equal(fixed, constant) and cycle_stats["fixed_points"] == 2

    # With one negative self-connection, even an unknown zero falls into a 2-cycle.
    _, cycle_stats = recall(
        torch.tensor([[0.0], [1.0], [-1.0]]), torch.tensor([[-1.0]]), torch.zeros(1),
    )
    assert cycle_stats["cycle_lengths"] == {"2": 3}
    return {"mask_and_counts": "pass", "hebb_rotation_and_rollback": "pass",
            "constant_threshold_and_cycle": "pass"}


def verify_chapter(
    samples_per_letter: int,
    seed: int,
    flip_counts: tuple[int, ...] = (10, 20),
) -> dict:
    patterns = torch.from_numpy(chapter_templates()).to(torch.float64)
    distance = (patterns[:, None, :] != patterns[None, :, :]).sum(dim=2)
    torch.testing.assert_close(distance, torch.tensor(CHAPTER_DISTANCES))
    mask = torch.ones((96, 96), dtype=torch.bool)
    weights, thresholds, training = fit(patterns, mask, max_steps=1000, tolerance=1e-9)
    clean, dynamics = recall(patterns, weights, thresholds, max_steps=50)
    torch.testing.assert_close(clean, patterns)
    assert dynamics["fixed_points"] == len(patterns)

    # An adversary flips bits whose terms most reduce the signed field (Eq. 25).
    margin = patterns * (patterns @ weights.T - thresholds)
    damaging = 2 * (patterns[:, :, None] * weights * patterns[:, None, :])
    prefix = damaging.sort(dim=-1, descending=True).values.cumsum(dim=-1)
    prefix = torch.cat((torch.zeros_like(prefix[..., :1]), prefix), dim=-1)
    certified = (prefix.cummax(dim=-1).values < margin.unsqueeze(-1)).sum(dim=-1) - 1
    by_letter = certified.min(dim=1).values.tolist()

    rng = np.random.default_rng(seed)
    targets = patterns.repeat_interleave(samples_per_letter, dim=0)
    order = np.stack([rng.permutation(96) for _ in targets])
    rows = torch.arange(len(targets))[:, None]
    corruptions = {}
    for count in flip_counts:
        corrupted = targets.clone()
        corrupted[rows, order[:, :count]] *= -1
        output, dynamics = recall(corrupted, weights, thresholds, max_steps=50)
        recovered = (output == targets).all(dim=1).reshape(10, samples_per_letter)
        corruptions[str(count)] = {
            "reconstruction": reconstruction(output, targets),
            "dynamics": dynamics,
            "exact_per_letter": recovered.sum(dim=1).tolist(),
        }
    return {
        "letters": "ABCDEFGHIJ",
        "pairwise_hamming_distance": distance.tolist(),
        "minimum_pairwise_hamming_distance": distance[~torch.eye(10, dtype=torch.bool)].min().item(),
        "clean_exact_patterns": int((clean == patterns).all(dim=1).sum().item()),
        "certified_one_step_radius": by_letter,
        "training": training,
        "seed": seed,
        "samples_per_letter": samples_per_letter,
        "corruptions": corruptions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-per-letter", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--flip-counts", type=int, nargs="+", default=(10, 20),
        metavar="BITS", help="Numbers of distinct bits to flip in the 96-bit letters (default: 10 20).",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples_per_letter < 1:
        parser.error("Choose at least one corrupted sample per letter.")
    if args.seed < 0:
        parser.error("Seed must be nonnegative.")
    if len(set(args.flip_counts)) != len(args.flip_counts) or any(
        not 1 <= count <= 96 for count in args.flip_counts
    ):
        parser.error("Choose distinct flip counts between 1 and 96.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    result = {
        "core": verify_core(),
        "chapter": verify_chapter(args.samples_per_letter, args.seed, tuple(args.flip_counts)),
    }
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n")
    print(encoded)


if __name__ == "__main__":
    main()
