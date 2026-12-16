"""Synchronous ETAM recall and held-out reconstruction and classification metrics."""

import torch
from torch.nn.functional import pad


def _pack_states(states: torch.Tensor) -> torch.Tensor:
    """Store four ternary states per byte, including literal unknown zeros."""
    codes = (states >= 0).to(torch.uint8) + (states > 0).to(torch.uint8)
    extra = (-codes.shape[1]) % 4
    if extra:
        codes = pad(codes, (0, extra))
    return (
        codes[:, 0::4] | (codes[:, 1::4] << 2)
        | (codes[:, 2::4] << 4) | (codes[:, 3::4] << 6)
    )


@torch.no_grad()
def recall(
    initial: torch.Tensor,
    weights: torch.Tensor,
    thresholds: torch.Tensor,
    *,
    max_steps: int = 30,
    clamp_image: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Iterate Eq. (2) and freeze each example at its first repeated state.

    A repeat of the previous state is a fixed point. An earlier repeat is a
    cycle, and an example still changing after max_steps keeps its last state.
    Clamping is the optional experiment that keeps the first 784 pixels fixed.
    """
    if initial.ndim != 2 or len(initial) == 0 or initial.shape[1] == 0:
        raise ValueError("Initial states must be a nonempty examples-by-neurons matrix.")
    samples, width = initial.shape
    if weights.shape != (width, width) or thresholds.shape != (width,):
        raise ValueError("Weights and thresholds must match the state width.")
    if max_steps < 1:
        raise ValueError("Recall needs at least one update step.")
    if clamp_image and width < 784:
        raise ValueError("Clamped recall requires the 784 MNIST image neurons.")

    device = weights.device
    final = initial.to(device=device, dtype=weights.dtype).clone()
    if not ((final == -1) | (final == 0) | (final == 1)).all():
        raise ValueError("Initial states must contain only -1, 0, and +1.")
    thresholds = thresholds.to(device=device, dtype=weights.dtype)
    steps_used = torch.full((samples,), max_steps, dtype=torch.int64, device=device)
    periods = torch.zeros_like(steps_used)
    history_times = torch.arange(max_steps, device=device)
    packed_width = (width + 3) // 4
    batch_size = min(1024, max(1, 8_388_608 // (max_steps * packed_width)))

    for start in range(0, samples, batch_size):
        stop = min(start + batch_size, samples)
        states = final[start:stop]
        active = torch.arange(len(states), device=device)
        history = torch.empty((max_steps, len(states), packed_width), dtype=torch.uint8, device=device)
        history[0] = _pack_states(states)

        for step in range(1, max_steps + 1):
            previous = states[active]
            scores = previous @ weights.T
            next_states = (scores >= thresholds).to(dtype=weights.dtype).mul_(2).sub_(1)
            if clamp_image:
                next_states[:, :784] = previous[:, :784]
            states[active] = next_states

            packets = _pack_states(next_states)
            matches = (history[:step, active] == packets).all(dim=2)
            matched_step = torch.where(matches, history_times[:step, None], -1).amax(dim=0)
            repeated = matched_step >= 0
            completed = active[repeated] + start
            periods[completed] = step - matched_step[repeated]
            steps_used[completed] = step

            if step < max_steps:
                continuing = ~repeated
                active = active[continuing]
                if active.numel() == 0:
                    break
                history[step, active] = packets[continuing]

    period_count = torch.bincount(periods, minlength=2).tolist()
    step_count = torch.bincount(steps_used, minlength=max_steps + 1).tolist()
    stats = {
        "samples": samples,
        "fixed_points": period_count[1],
        "cycles": sum(period_count[2:]),
        "timeouts": period_count[0],
        "cycle_lengths": {str(i): count for i, count in enumerate(period_count) if i >= 2 and count},
        "mean_steps": steps_used.double().mean().item(),
        "max_steps_used": steps_used.max().item(),
        "steps_histogram": {str(i): count for i, count in enumerate(step_count) if count},
    }
    return final, stats


@torch.no_grad()
def classification(scores: torch.Tensor, targets: torch.Tensor, labels: torch.Tensor) -> dict:
    """Evaluate maximum template correlation, using the first class on a tie.

    For bipolar states and templates, this is nearest Hamming distance.
    """
    if scores.ndim != 2 or len(scores) == 0 or scores.shape[1] == 0:
        raise ValueError("Scores must be a nonempty examples-by-features matrix.")
    if targets.ndim != 2 or len(targets) == 0 or scores.shape[1] != targets.shape[1]:
        raise ValueError("Class templates must have the same feature width as scores.")
    if labels.shape != (len(scores),):
        raise ValueError("Each example must have one class label.")

    classes = len(targets)
    labels = labels.to(device=scores.device, dtype=torch.int64)
    if ((labels < 0) | (labels >= classes)).any():
        raise ValueError("Labels must index the supplied class templates.")
    if not scores.is_floating_point():
        scores = scores.float()
    targets = targets.to(device=scores.device, dtype=scores.dtype)
    similarity = scores @ targets.T
    best, predicted = similarity.max(dim=1)
    ties = int(((similarity == best[:, None]).sum(dim=1) > 1).sum().item())
    confusion = torch.bincount(labels * classes + predicted, minlength=classes**2).reshape(classes, classes).tolist()
    by_digit = []
    for digit, row in enumerate(confusion):
        total, correct = sum(row), row[digit]
        by_digit.append({
            "digit": digit,
            "total": total,
            "correct": correct,
            "accuracy": correct / total if total else None,
        })
    correct = sum(entry["correct"] for entry in by_digit)
    return {
        "samples": len(scores),
        "correct": correct,
        "accuracy": correct / len(scores),
        "confusion": confusion,
        "ties": ties,
        "per_digit": by_digit,
    }


@torch.no_grad()
def reconstruction(recalled: torch.Tensor, expected: torch.Tensor) -> dict:
    """Report exact-pattern and per-coordinate accuracy against clean targets."""
    if recalled.ndim != 2 or recalled.shape != expected.shape or recalled.numel() == 0:
        raise ValueError("Recalled and expected states must be equally sized nonempty matrices.")
    differences = recalled != expected.to(device=recalled.device)
    errors = differences.sum(dim=1)
    exact = int((errors == 0).sum().item())
    total_errors = int(errors.sum().item())
    return {
        "samples": len(recalled),
        "exact_correct": exact,
        "exact_accuracy": exact / len(recalled),
        "bit_accuracy": 1 - total_errors / recalled.numel(),
        "bit_errors": total_errors,
        "total_bits": recalled.numel(),
        "mean_bit_errors": total_errors / len(recalled),
    }
