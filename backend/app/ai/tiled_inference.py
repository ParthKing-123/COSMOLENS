"""Overlapping tiled PyTorch inference preserving full resolution and seamless boundaries."""

from __future__ import annotations

import numpy as np
import torch


def _hann_window_2d(tile_size: int, overlap: int) -> np.ndarray:
    """Create smooth 2D cosine feather weight window so tile seams blend invisibly."""
    if overlap <= 0:
        return np.ones((tile_size, tile_size), dtype=np.float32)
    ramp = np.ones(tile_size, dtype=np.float32)
    taper = 0.5 * (1.0 - np.cos(np.pi * (np.arange(overlap, dtype=np.float32) + 0.5) / overlap))
    ramp[:overlap] = taper
    ramp[-overlap:] = taper[::-1]
    w2d = np.outer(ramp, ramp)
    return np.maximum(w2d, 1e-4)


def run_tiled_residual_inference(
    model: torch.nn.Module,
    image_chw: np.ndarray,
    *,
    tile_size: int = 512,
    overlap: int = 64,
    batch_size: int = 2,
    device: str = "cpu",
    alpha: float = 1.0,
) -> np.ndarray:
    """
    Run overlapping tiled inference on (C, H, W) float32 image using torch.inference_mode().
    Normalizes linearly relative to input robust statistics and restores original scale.
    """
    arr = np.asarray(image_chw, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected (C, H, W) input for tiled inference, got {arr.shape}")

    c, h, w = arr.shape
    # Linear affine normalization derived solely from the input image (reversible)
    sample = arr[:, ::4, ::4]
    finite = sample[np.isfinite(sample)]
    offset = float(np.median(finite)) if finite.size else 0.0
    mad = float(np.median(np.abs(finite - offset))) * 1.4826 if finite.size else 1.0
    p995 = float(np.percentile(finite, 99.5)) if finite.size else 1.0
    scale = max(p995 - offset, mad * 10.0, 1e-5)

    clean = np.where(np.isfinite(arr), arr, offset)
    norm = (clean - offset) / scale

    step = max(32, tile_size - overlap)
    pad_h = max(0, tile_size - h) + ((step - (max(h, tile_size) - tile_size) % step) % step)
    pad_w = max(0, tile_size - w) + ((step - (max(w, tile_size) - tile_size) % step) % step)
    pad_h = max(pad_h, overlap)
    pad_w = max(pad_w, overlap)

    padded = np.pad(norm, ((0, 0), (overlap, pad_h), (overlap, pad_w)), mode="reflect")
    _, ph, pw = padded.shape

    ys = list(range(0, ph - tile_size + 1, step))
    xs = list(range(0, pw - tile_size + 1, step))
    coords = [(y, x) for y in ys for x in xs]

    accum = np.zeros_like(padded, dtype=np.float32)
    weights = np.zeros((ph, pw), dtype=np.float32)
    win = _hann_window_2d(tile_size, overlap)

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = model.to(dev)
    model.eval()

    bs = max(1, batch_size)
    idx = 0
    with torch.inference_mode():
        while idx < len(coords):
            batch_coords = coords[idx : idx + bs]
            batch_np = np.stack([padded[:, y : y + tile_size, x : x + tile_size] for y, x in batch_coords], axis=0)
            try:
                inp = torch.from_numpy(batch_np).to(dev)
                pred_res = model(inp)
                denoised = (inp - pred_res).detach().cpu().numpy()
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    if bs > 1:
                        bs = max(1, bs // 2)
                        continue
                    if dev.type != "cpu":
                        dev = torch.device("cpu")
                        model = model.to(dev)
                        continue
                raise

            for b_i, (y, x) in enumerate(batch_coords):
                accum[:, y : y + tile_size, x : x + tile_size] += denoised[b_i] * win[np.newaxis, :, :]
                weights[y : y + tile_size, x : x + tile_size] += win
            idx += len(batch_coords)

    merged_norm = accum / np.maximum(weights[np.newaxis, :, :], 1e-6)
    cropped_norm = merged_norm[:, overlap : overlap + h, overlap : overlap + w]
    denoised_full = cropped_norm * scale + offset

    a = float(np.clip(alpha, 0.0, 1.0))
    return (1.0 - a) * clean + a * denoised_full
