"""Masked error-tolerant associative memory from Chapter 6, Eqs. (7)–(12)."""

from math import isfinite

import torch


IMAGE_SIDE = 28
IMAGE_NEURONS = IMAGE_SIDE**2
TEMPLATE_NEURONS = 8 * 12


def build_mask(part: int) -> torch.Tensor:
    """Return the connection mask with rows receiving from columns."""
    positions = torch.arange(IMAGE_NEURONS)
    rows = positions // IMAGE_SIDE
    columns = positions % IMAGE_SIDE
    row_distance = (rows[:, None] - rows[None, :]).abs()
    column_distance = (columns[:, None] - columns[None, :]).abs()
    local = (row_distance <= 2) & (column_distance <= 2)
    if part == 1:
        return local
    if part != 2:
        raise ValueError("Part must be 1 or 2.")

    neurons = IMAGE_NEURONS + TEMPLATE_NEURONS
    mask = torch.zeros((neurons, neurons), dtype=torch.bool)
    mask[:IMAGE_NEURONS, :IMAGE_NEURONS] = local
    mask[IMAGE_NEURONS:, :] = True
    return mask


def _summarize(values: torch.Tensor) -> dict:
    if not values.numel():
        return {"min": None, "mean": None, "max": None}
    return {
        "min": float(values.min().item()),
        "mean": float(values.to(torch.float64).mean().item()),
        "max": float(values.max().item()),
    }


def _extrema(
    weights: torch.Tensor,
    samples: torch.Tensor,
    positive: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Raw projections make the half-gap independent of the current threshold.
    scores = weights @ samples.T
    positive_min, positive_index = scores.masked_fill(~positive, torch.inf).min(dim=1)
    negative_max, negative_index = scores.masked_fill(positive, -torch.inf).max(dim=1)
    return positive_min, negative_max, positive_index, negative_index


@torch.no_grad()
def fit(
    patterns: torch.Tensor,
    mask: torch.Tensor,
    *,
    method: str = "etam",
    alpha: float = 0.005,
    max_steps: int = 200,
    tolerance: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Fit independent incoming rows on a samples-by-neurons bipolar tensor.

    Hebbian training performs Eq. (7) with zero thresholds. ETAM continues
    through Eq. (12), keeping the current row and midpoint if a rotation fails.
    """
    if patterns.ndim != 2 or min(patterns.shape) == 0:
        raise ValueError("Patterns must be a nonempty samples-by-neurons tensor.")
    if patterns.dtype not in (torch.float32, torch.float64):
        raise ValueError("Patterns must be float32 or float64.")
    if not ((patterns == 1) | (patterns == -1)).all():
        raise ValueError("Training patterns must contain only -1 and +1.")
    neurons = patterns.shape[1]
    if mask.shape != (neurons, neurons) or mask.dtype != torch.bool:
        raise ValueError("The mask must be boolean and square with one row per neuron.")
    if method not in ("etam", "hebb"):
        raise ValueError("Method must be 'etam' or 'hebb'.")
    if not isfinite(alpha) or alpha <= 0 or not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Alpha must be finite and positive, and tolerance finite and nonnegative.")
    if max_steps < 0:
        raise ValueError("Maximum rotation attempts must be nonnegative.")

    mask = mask.to(patterns.device)
    patterns = patterns.contiguous()
    positive = (patterns.T == 1).contiguous()
    has_positive = positive.any(dim=1)
    has_negative = (~positive).any(dim=1)
    mixed = has_positive & has_negative
    rows = mixed.nonzero(as_tuple=True)[0]

    # Eq. (7). A mask is applied before normalization, including at boundaries.
    weights = (patterns.T @ patterns).masked_fill_(~mask, 0)
    norms = torch.linalg.vector_norm(weights, dim=1, keepdim=True)
    if not (torch.isfinite(norms) & (norms > 0)).all():
        raise ValueError("Each masked Hebbian row must have a finite nonzero norm.")
    weights /= norms
    thresholds = weights.new_zeros(neurons)

    positive_min, negative_max, positive_index, negative_index = _extrema(
        weights, patterns, positive,
    )
    initial_half_gap = (positive_min[rows] - negative_max[rows]) / 2
    accepted = torch.zeros(neurons, dtype=torch.int64, device=patterns.device)
    attempted = torch.zeros_like(accepted)
    capped_rows = 0
    if method == "etam":
        active = rows
        for _ in range(max_steps):
            if not active.numel():
                break
            attempted[active] += 1
            rotation = patterns[positive_index[active]] - patterns[negative_index[active]]
            proposal = (weights[active] + alpha * rotation).masked_fill_(~mask[active], 0)
            proposal_norms = torch.linalg.vector_norm(proposal, dim=1, keepdim=True)
            usable = (torch.isfinite(proposal_norms) & (proposal_norms > 0)).flatten()
            proposal = torch.where(usable[:, None], proposal / proposal_norms, weights[active])
            next_min, next_max, next_p_index, next_n_index = _extrema(
                proposal, patterns, positive[active],
            )
            previous_gap = (positive_min[active] - negative_max[active]) / 2
            next_gap = (next_min - next_max) / 2
            improve = usable & (next_gap > previous_gap + tolerance)
            active = active[improve]
            weights[active] = proposal[improve]
            positive_min[active] = next_min[improve]
            negative_max[active] = next_max[improve]
            positive_index[active] = next_p_index[improve]
            negative_index[active] = next_n_index[improve]
            accepted[active] += 1
        capped_rows = active.numel()

        # A mixed row keeps the midpoint for its last accepted direction.
        thresholds[mixed] = (positive_min[mixed] + negative_max[mixed]) / 2
        # A constant target needs a threshold outside the supported hypercube.
        const = ~mixed
        outer = weights[const].abs().sum(dim=1) + 1
        thresholds[const] = torch.where(has_positive[const], -outer, outer)

    half_gap = (positive_min[rows] - negative_max[rows]) / 2
    margin = torch.minimum(positive_min - thresholds, thresholds - negative_max)
    stats = {
        "active_weights": int(mask.sum().item()),
        "thresholds": neurons,
        "nonzero_diagonals": int(torch.count_nonzero(weights.diag()).item()),
        "asymmetric_pairs": int(torch.triu((weights - weights.T).abs() > tolerance, diagonal=1).sum().item()),
        "constant_rows": neurons - rows.numel(),
        "initial_half_gap": _summarize(initial_half_gap),
        "final_half_gap": _summarize(half_gap),
        "training_signed_margin": _summarize(margin),
        "nonpositive_margin_rows": int((margin <= 0).sum().item()),
        "accepted_steps": int(accepted.sum().item()),
        "max_accepted_steps_per_row": int(accepted.max().item()),
        "attempted_steps": int(attempted.sum().item()),
        "capped_rows": capped_rows,
    }
    return weights, thresholds, stats
