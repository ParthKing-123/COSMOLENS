"""Linear and rendered scientific quality metrics and residual structure checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import cv2
import numpy as np

from app.intelligence.noise_estimator import estimate_robust_noise_mad
from app.validation.photometry import PhotometryComparison, compare_stellar_photometry


@dataclass
class RestorationQualityMetrics:
    domain: str  # linear | rendered
    background_rms_before: float
    background_rms_after: float
    background_rms_change_pct: Optional[float]
    snr_before: Optional[float]
    snr_after: Optional[float]
    additional_clipping_pct: float
    residual_mean: float
    residual_std: float
    residual_structure_correlation: float
    photometry: PhotometryComparison
    ssim_display: Optional[float] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def _to_lum(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        return a
    if a.ndim == 3 and a.shape[0] in (1, 3):
        return a[0] if a.shape[0] == 1 else (0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2])
    if a.ndim == 3 and a.shape[2] in (1, 3):
        return a[..., 0] if a.shape[2] == 1 else (0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2])
    raise ValueError(f"Unsupported array shape for quality metrics: {a.shape}")


def evaluate_restoration_metrics(
    original: np.ndarray,
    restored: np.ndarray,
    *,
    protect_mask: Optional[np.ndarray] = None,
    sky_mask: Optional[np.ndarray] = None,
    is_linear: bool = True,
) -> RestorationQualityMetrics:
    """Compute pre/post-restoration scientific quality and residual coherence metrics."""
    orig_lum = _to_lum(original)
    rest_lum = _to_lum(restored)
    if orig_lum.shape != rest_lum.shape:
        raise ValueError(f"Original {orig_lum.shape} and restored {rest_lum.shape} dimensions differ.")

    exclude = protect_mask
    if exclude is None and sky_mask is not None:
        exclude = ~sky_mask

    med_before, rms_before = estimate_robust_noise_mad(orig_lum, exclude_mask=exclude, high_freq_residual=True)
    med_after, rms_after = estimate_robust_noise_mad(rest_lum, exclude_mask=exclude, high_freq_residual=True)

    rms_change_pct = None
    if rms_before > 0:
        rms_change_pct = round(((rms_before - rms_after) / rms_before) * 100.0, 2)

    # Approximate SNR of protected astronomical signal (or bright p99.5 peak) over sky RMS
    if protect_mask is not None and np.any(protect_mask):
        sig_before = float(np.nanpercentile(orig_lum[protect_mask], 90) - med_before)
        sig_after = float(np.nanpercentile(rest_lum[protect_mask], 90) - med_after)
    else:
        sig_before = float(np.nanpercentile(orig_lum, 99.5) - med_before)
        sig_after = float(np.nanpercentile(rest_lum, 99.5) - med_after)

    snr_before = round(sig_before / rms_before, 2) if rms_before > 0 else None
    snr_after = round(sig_after / rms_after, 2) if rms_after > 0 else None

    # Additional saturation / hard black clipping check
    if is_linear:
        orig_max = float(np.nanmax(orig_lum))
        sat_orig = float(np.mean(orig_lum >= 0.999 * orig_max)) * 100.0 if orig_max > 0 else 0.0
        sat_rest = float(np.mean(rest_lum >= 0.999 * orig_max)) * 100.0 if orig_max > 0 else 0.0
        add_clip = max(0.0, round(sat_rest - sat_orig, 4))
    else:
        clip_orig = float(np.mean((orig_lum <= 0.5) | (orig_lum >= 254.5))) * 100.0
        clip_rest = float(np.mean((rest_lum <= 0.5) | (rest_lum >= 254.5))) * 100.0
        add_clip = max(0.0, round(clip_rest - clip_orig, 4))

    # Residual structure coherence: high correlation between (Original - Restored) high-pass and protected structures
    residual = orig_lum - rest_lum
    finite_res = residual[np.isfinite(residual)]
    res_mean = float(np.mean(finite_res)) if finite_res.size else 0.0
    res_std = float(np.std(finite_res)) if finite_res.size else 0.0

    # Check if coherent astronomical detail (low-pass of residual) correlates strongly with original object structures
    stride = max(1, max(orig_lum.shape) // 800)
    r_sub = cv2.GaussianBlur(residual[::stride, ::stride], (0, 0), sigmaX=2.0)
    o_sub = orig_lum[::stride, ::stride] - med_before
    if protect_mask is not None:
        m_sub = protect_mask[::stride, ::stride]
        if np.sum(m_sub) >= 32:
            rv = r_sub[m_sub]
            ov = o_sub[m_sub]
        else:
            rv = r_sub.ravel()
            ov = o_sub.ravel()
    else:
        rv = r_sub.ravel()
        ov = o_sub.ravel()

    corr = 0.0
    if rv.size > 10 and np.std(rv) > max(1e-8, 0.01 * float(np.std(ov))) and np.std(ov) > 1e-8:
        corr = float(abs(np.corrcoef(rv, ov)[0, 1]))
        if not np.isfinite(corr):
            corr = 0.0

    phot = compare_stellar_photometry(orig_lum, rest_lum)

    ssim_val = None
    if not is_linear:
        from skimage.metrics import structural_similarity as ssim

        s_orig = np.clip(orig_lum[::stride, ::stride], 0.0, 255.0)
        s_rest = np.clip(rest_lum[::stride, ::stride], 0.0, 255.0)
        ssim_val = round(float(ssim(s_orig, s_rest, data_range=255.0)), 4)

    return RestorationQualityMetrics(
        domain="linear" if is_linear else "rendered",
        background_rms_before=round(rms_before, 6),
        background_rms_after=round(rms_after, 6),
        background_rms_change_pct=rms_change_pct,
        snr_before=snr_before,
        snr_after=snr_after,
        additional_clipping_pct=add_clip,
        residual_mean=round(res_mean, 6),
        residual_std=round(res_std, 6),
        residual_structure_correlation=round(corr, 4),
        photometry=phot,
        ssim_display=ssim_val,
    )
