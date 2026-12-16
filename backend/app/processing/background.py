"""Conservative classical background extraction fallback using masked 2D estimation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class ClassicalBackgroundResult:
    corrected: np.ndarray
    background_model: np.ndarray
    method: str
    warnings: list[str] = field(default_factory=list)


def extract_background_classical(
    image: np.ndarray,
    protect_mask: Optional[np.ndarray] = None,
    *,
    box_size: int = 128,
    strength: float = 0.85,
) -> ClassicalBackgroundResult:
    """
    Estimate and subtract low-frequency additive sky gradients using Photutils Background2D
    on masked sky pixels. Expects shape (C, H, W) or (H, W) in float32.
    """
    from astropy.stats import SigmaClip
    from photutils.background import Background2D, MedianBackground

    warnings: list[str] = []
    arr = np.asarray(image, dtype=np.float32)
    is_2d = arr.ndim == 2
    if is_2d:
        arr = arr[np.newaxis, ...]

    c, h, w = arr.shape
    mask = np.zeros((h, w), dtype=bool)
    if protect_mask is not None:
        mask = np.asarray(protect_mask, dtype=bool)
        valid_sky_frac = float(np.mean(~mask))
        if valid_sky_frac < 0.08:
            warnings.append(
                f"Available sky coverage is very low ({valid_sky_frac:.1%}); classical background subtraction skipped to protect object signal."
            )
            out = arr[0] if is_2d else arr
            return ClassicalBackgroundResult(
                corrected=out.copy(),
                background_model=np.zeros_like(out),
                method="skipped_insufficient_sky",
                warnings=warnings,
            )

    bx = max(32, min(box_size, h // 4, w // 4))
    by = max(32, min(box_size, h // 4, w // 4))
    sigma_clip = SigmaClip(sigma=3.0, maxiters=5)
    bkg_estimator = MedianBackground()

    bg_stack = np.zeros_like(arr, dtype=np.float32)
    corrected_stack = np.zeros_like(arr, dtype=np.float32)

    for ch in range(c):
        plane = arr[ch]
        nan_mask = ~np.isfinite(plane)
        ch_mask = mask | nan_mask
        try:
            bkg = Background2D(
                np.where(nan_mask, np.nanmedian(plane), plane),
                box_size=(by, bx),
                filter_size=(3, 3),
                sigma_clip=sigma_clip,
                bkg_estimator=bkg_estimator,
                mask=ch_mask,
                exclude_percentile=50.0,
            )
            model = np.asarray(bkg.background, dtype=np.float32)
        except Exception as exc:
            warnings.append(f"Background2D fallback to global median on channel {ch}: {exc}")
            valid_vals = plane[~ch_mask]
            med = float(np.median(valid_vals)) if valid_vals.size else 0.0
            model = np.full((h, w), med, dtype=np.float32)

        # Subtract only the spatially varying gradient component while preserving natural sky pedestal
        model_zero_mean = model - float(np.median(model))
        bg_stack[ch] = model_zero_mean * float(strength)
        corrected_stack[ch] = plane - bg_stack[ch]

    if is_2d:
        return ClassicalBackgroundResult(
            corrected=corrected_stack[0],
            background_model=bg_stack[0],
            method="classical_photutils_background2d",
            warnings=warnings,
        )
    return ClassicalBackgroundResult(
        corrected=corrected_stack,
        background_model=bg_stack,
        method="classical_photutils_background2d",
        warnings=warnings,
    )
