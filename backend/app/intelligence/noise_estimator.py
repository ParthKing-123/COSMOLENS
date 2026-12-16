"""Robust background noise estimation using masked MAD statistics."""

from __future__ import annotations

from typing import Optional

import numpy as np


def estimate_robust_noise_mad(
    image_2d: np.ndarray,
    exclude_mask: Optional[np.ndarray] = None,
    *,
    high_freq_residual: bool = False,
) -> tuple[float, float]:
    """
    Estimate background median and robust sigma (1.4826 * MAD) over valid sky pixels.
    If high_freq_residual=True, estimates noise from second-difference high-pass filter
    normalized by sqrt(6) to isolate pixel-level noise from smooth gradients.
    """
    arr = np.asarray(image_2d, dtype=np.float64)
    mask = ~np.isfinite(arr)
    if exclude_mask is not None:
        mask = mask | np.asarray(exclude_mask, dtype=bool)

    valid = arr[~mask]
    if valid.size < 16:
        valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return 0.0, 0.0

    bg_median = float(np.median(valid))

    if high_freq_residual and arr.shape[0] >= 8 and arr.shape[1] >= 8:
        # 2D discrete Laplacian (kernel [0,1,0;1,-4,1;0,1,0]) has variance 20 * sigma^2 for white noise
        center = arr[1:-1, 1:-1]
        lap = (
            arr[:-2, 1:-1]
            + arr[2:, 1:-1]
            + arr[1:-1, :-2]
            + arr[1:-1, 2:]
            - 4.0 * center
        )
        inner_mask = mask[1:-1, 1:-1] | mask[:-2, 1:-1] | mask[2:, 1:-1] | mask[1:-1, :-2] | mask[1:-1, 2:]
        lap_valid = lap[~inner_mask]
        if lap_valid.size >= 16:
            med_lap = float(np.median(lap_valid))
            mad_lap = float(np.median(np.abs(lap_valid - med_lap)))
            sigma = (1.4826 * mad_lap) / np.sqrt(20.0)
            return bg_median, float(sigma)

    mad = float(np.median(np.abs(valid - bg_median)))
    return bg_median, float(1.4826 * mad)
