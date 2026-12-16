"""Fit supplementary local denoising and supervised-cue ETAM experiments."""

from __future__ import annotations

import argparse
import json
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hw1.data import load_mnist

from .data import load_split
from .recall import classification, recall, reconstruction


PIXELS = 784
CODE_BITS = 96


class CueEncoder(nn.Module):
    """Predict 96 analog bitmap fields from the observed binary image."""

    def __init__(self) -> None:
        super().__init__()
        layers = []
        source = 1
        for width in (32, 64, 96):
            for _ in range(2):
                layers.extend((nn.Conv2d(source, width, 3, padding=1, bias=False),
                               nn.BatchNorm2d(width), nn.SiLU()))
                source = width
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(96 * 3 * 3, 128),
                                  nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.12),
                                  nn.Linear(128, CODE_BITS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def sign(x: torch.Tensor) -> torch.Tensor:
    return (x >= 0).to(x.dtype).mul_(2).sub_(1)


def image_tensor(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1, 1, 28, 28).contiguous(memory_format=torch.channels_last)


def warp(x: torch.Tensor, transforms: torch.Tensor) -> torch.Tensor:
    grid = F.affine_grid(transforms, x.size(), align_corners=False)
    return F.grid_sample(x + 1, grid, align_corners=False).sub_(1)


def augment(x: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    p = torch.rand((6, len(x)), generator=rng, device=x.device) * 2 - 1
    angle, scale, shear = p[0] * 0.27, 1 + p[1] * 0.15, p[2] * 0.12
    cosine, sine = angle.cos() * scale, angle.sin() * scale
    transform = torch.stack((cosine, -sine + shear, p[3] * 0.16,
                             sine, cosine * (1 + p[4] * 0.10), p[5] * 0.16), dim=1)
    return warp(x, transform.reshape(-1, 2, 3))


def fit_encoder(x: torch.Tensor, y: torch.Tensor, codes: torch.Tensor, *,
                seed: int, epochs: int, batch_size: int) -> CueEncoder:
    torch.manual_seed(seed)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    model = CueEncoder().to(device=x.device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001,
                                  fused=x.is_cuda)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00008)
    targets = (codes[y] + 1) / 2
    use_bfloat16 = x.is_cuda and torch.cuda.is_bf16_supported()
    model.train()
    for epoch in range(epochs):
        total_loss = x.new_zeros(())
        for index in torch.randperm(len(x), generator=rng, device=x.device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            images = augment(image_tensor(x[index]), rng)
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
                logits = model(images)
            logits = logits.float()
            # The second term gives weight to bit errors that change the nearest codeword.
            template_scores = logits @ codes.T / 12
            loss = F.binary_cross_entropy_with_logits(logits, targets[index])
            loss = loss + 0.5 * F.cross_entropy(template_scores, y[index], label_smoothing=0.02)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(index)
        schedule.step()
        if (epoch + 1) % 4 == 0 or epoch + 1 == epochs:
            print(f"Cue seed {seed}, epoch {epoch + 1}/{epochs}, loss {total_loss.item() / len(x):.4f}",
                  flush=True)
    return model.eval()


@torch.no_grad()
def encoder_fields(models: list[CueEncoder], images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return first-member fields and the averaged multiview ensemble fields."""
    # Fixed 1-pixel shifts and small rotations complement a clean view.
    transforms = images.new_tensor([
        [[1, 0, 0], [0, 1, 0]],
        [[1, 0, 1 / 14], [0, 1, 0]], [[1, 0, -1 / 14], [0, 1, 0]],
        [[1, 0, 0], [0, 1, 1 / 14]], [[1, 0, 0], [0, 1, -1 / 14]],
        [[0.996, -0.087, 0], [0.087, 0.996, 0]],
        [[0.996, 0.087, 0], [-0.087, 0.996, 0]],
    ])
    initial, average = [], []
    for rows in images.split(500):
        batch = image_tensor(rows)
        clean = models[0](batch)
        views = [batch if i == 0 else warp(batch, matrix.expand(len(rows), -1, -1))
                 for i, matrix in enumerate(transforms)]
        fields = torch.stack([model(view) for model in models for view in views]).mean(0)
        initial.append(clean)
        average.append(fields)
    return torch.cat(initial), torch.cat(average)


@torch.no_grad()
def driven_recall(
    images: torch.Tensor, cue: torch.Tensor, weights: torch.Tensor, thresholds: torch.Tensor,
    feedback: float = 0.25, steps: int = 30, protect_strong_bits: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Clamp the image and drive the ETAM template rows with an analog cue at every step."""
    if cue.shape != (len(images), CODE_BITS):
        raise ValueError("Expected 96 cue fields per image.")
    if steps < 1:
        raise ValueError("Recall needs at least one update.")
    # The clamped image and cue contribute a fixed field during recall.
    base = images @ weights[PIXELS:, :PIXELS].T - thresholds[PIXELS:] + cue
    recurrent = feedback * weights[PIXELS:, PIXELS:]
    cue_bits = sign(cue)
    protected = cue.abs() >= log(9) if protect_strong_bits else torch.zeros_like(cue, dtype=torch.bool)
    z = torch.zeros_like(cue)
    history = [z]
    active = torch.ones(len(z), device=z.device, dtype=torch.bool)
    fixed = cycles = 0
    for step in range(1, steps + 1):
        proposed = torch.where(protected, cue_bits, sign(base + z @ recurrent.T))
        stable = active & (proposed == z).all(1)
        repeated = torch.zeros_like(active)
        for old in history[:-1]:
            repeated |= (proposed == old).all(1)
        repeated &= active & ~stable
        z = torch.where(active[:, None], proposed, z)
        history.append(z)
        fixed += int(stable.sum().item())
        cycles += int(repeated.sum().item())
        active &= ~(stable | repeated)
        if not active.any():
            break
    return z, {"fixed_points": fixed, "cycles": cycles,
               "timeouts": int(active.sum().item()), "last_step": step,
               "protected_bits": int(protected.sum().item())}


@torch.no_grad()
def assess_cues(
    models: list[CueEncoder], images: torch.Tensor, labels: torch.Tensor, codes: torch.Tensor,
    weights: torch.Tensor, thresholds: torch.Tensor,
) -> dict:
    single, fields = encoder_fields(models, images)
    expected = codes[labels]
    identity = torch.eye(len(codes), device=images.device)
    prefix = {
        "single_encoder_soft": classification(single @ codes.T, identity, labels),
        "ensemble_soft": classification(fields @ codes.T, identity, labels),
        "ensemble_hard": classification(sign(fields), codes, labels),
    }
    predicted_bits = sign(fields)
    warm_state = torch.cat((images, predicted_bits), dim=1)
    warm, warm_stats = recall(warm_state, weights, thresholds, max_steps=29, clamp_image=True)
    driven, driven_stats = driven_recall(images, fields, weights, thresholds)
    guarded, guarded_stats = driven_recall(images, fields, weights, thresholds, protect_strong_bits=True)
    initial_labels = (predicted_bits @ codes.T).argmax(dim=1)
    for key, bits, status in (("warm_start", warm[:, PIXELS:], warm_stats),
                              ("continuous_cue", driven, driven_stats),
                              ("protected_cue", guarded, guarded_stats)):
        correct = (bits @ codes.T).argmax(dim=1) == labels
        initially_correct = initial_labels == labels
        prefix[key] = {"classification": classification(bits, codes, labels),
                       "reconstruction": reconstruction(bits, expected),
                       "dynamics": status,
                       "corrected_labels": int((correct & ~initially_correct).sum().item()),
                       "new_label_errors": int((~correct & initially_correct).sum().item()),
                       "bits_changed_from_encoder": int((bits != predicted_bits).sum().item())}
    prefix["encoder_hard_reconstruction"] = reconstruction(predicted_bits, expected)
    return prefix


def assess_noise(train: torch.Tensor, images: torch.Tensor,
                 weights: torch.Tensor, thresholds: torch.Tensor, mask: torch.Tensor, seed: int) -> dict:
    """Fit a separate noise-aware local linear denoiser using clean fit-set moments."""
    mean = train.mean(0)
    centered = train - mean
    covariance = centered.T @ centered / len(train)
    # The padded neighbor index is accompanied by a validity mask at the borders.
    mask = mask.to(train.device)
    neighbors = torch.argsort(~mask, dim=1, stable=True)[:, :25]
    valid = mask.gather(1, neighbors)
    assert valid.sum() == mask.sum()
    local_covariance = covariance[neighbors[:, :, None], neighbors[:, None, :]]
    cross_covariance = covariance[torch.arange(PIXELS, device=train.device)[:, None], neighbors]
    masks = valid[:, :, None] & valid[:, None, :]
    eye = torch.eye(neighbors.shape[1], device=train.device)
    rng = np.random.default_rng(seed + 1)
    pixel_order = rng.random(images.shape, dtype=np.float32).argsort(axis=1)
    results = {}
    for percent in (5, 10, 20):
        flips = round(PIXELS * percent / 100)
        retained = 1 - 2 * flips / PIXELS
        system = retained**2 * local_covariance * masks + (1 - retained**2 + 0.01) * eye
        coefficients = torch.linalg.solve(system, (retained * cross_covariance * valid).unsqueeze(2)).squeeze(2)
        denoising_weights = torch.zeros_like(weights).scatter_(1, neighbors, coefficients)
        assert not denoising_weights.masked_select(~mask).any()
        bias = mean - retained * denoising_weights @ mean
        indices = torch.as_tensor(pixel_order[:, :flips].copy(), device=images.device)
        corrupted = images.clone()
        corrupted.scatter_(1, indices, -corrupted.gather(1, indices))
        strict, _ = recall(corrupted, weights, thresholds)
        fitted = sign(corrupted @ denoising_weights.T + bias)
        results[str(percent)] = {"flips": flips, "input": reconstruction(corrupted, images),
                                 "strict_etam": reconstruction(strict, images),
                                 "noise_aware_local": reconstruction(fitted, images)}
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=2026, help="Saved MNIST split seed.")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--members", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=384)
    parser.add_argument("--data-dir", default=Path("data/mnist"), type=Path)
    parser.add_argument("--output-dir", default=Path("etam_results"), type=Path)
    parser.add_argument("--skip-official-test", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.members, args.batch_size) < 1:
        parser.error("Epochs, members, and batch size must be positive.")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device,
    )
    torch.set_num_threads(8)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
    pool = args.output_dir if args.seed == 2026 else args.output_dir / "replication"
    start = perf_counter()
    fit_x, fit_y, test_x, test_y, fit_ids, test_ids = load_split(args.data_dir, seed=args.seed)
    x = torch.as_tensor(fit_x, dtype=torch.float32, device=device)
    y = torch.as_tensor(fit_y, device=device)
    z = torch.as_tensor(test_x, dtype=torch.float32, device=device)
    labels = torch.as_tensor(test_y, device=device)
    with np.load(pool / "part2_model.npz") as archive:
        if not (np.array_equal(fit_ids, archive["fit_indices"]) and np.array_equal(test_ids, archive["test_indices"])):
            raise ValueError("The saved Part II model has a different split.")
        codes = torch.as_tensor(archive["templates"], device=device)
        weights = torch.as_tensor(archive["etam_weights"], device=device)
        thresholds = torch.as_tensor(archive["etam_thresholds"], device=device)

    seeds = [4206 + i for i in range(args.members)]
    models = [fit_encoder(x, y, codes, seed=seed, epochs=args.epochs, batch_size=args.batch_size) for seed in seeds]
    result = {
        "split_seed": args.seed, "fit_count": len(x), "holdout_count": len(z),
        "encoder_seeds": seeds, "epochs": args.epochs, "batch_size": args.batch_size,
        "parameters_per_encoder": sum(t.numel() for t in models[0].parameters()),
        "digit_holdout": assess_cues(models, z, labels, codes, weights, thresholds),
    }
    if not args.skip_official_test:
        _, _, official_x, official_y = load_mnist(args.data_dir, cutoff=127)
        official = torch.as_tensor(official_x, device=device, dtype=x.dtype).mul_(2).sub_(1)
        result["digit_official_test"] = assess_cues(
            models, official, torch.as_tensor(official_y, device=device), codes, weights, thresholds,
        )
    if (pool / "part1_model.npz").exists():
        with np.load(pool / "part1_model.npz") as archive:
            if np.array_equal(test_ids, archive["test_indices"]):
                result["local_noise"] = assess_noise(
                    x, z, torch.as_tensor(archive["etam_weights"], device=device),
                    torch.as_tensor(archive["etam_thresholds"], device=device),
                    torch.as_tensor(archive["mask"], device=device), args.seed,
                )
    result["seconds"] = perf_counter() - start
    with TemporaryDirectory(dir=pool) as temporary:
        folder = Path(temporary)
        (folder / "improvements.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        torch.save([model.cpu().state_dict() for model in models], folder / "cue_models.pt")
        for name in ("cue_models.pt", "improvements.json"):
            (folder / name).replace(pool / name)
    print(f"Finished in {result['seconds']:.1f}s. Metrics saved to {pool / 'improvements.json'}.")


if __name__ == "__main__":
    main()
