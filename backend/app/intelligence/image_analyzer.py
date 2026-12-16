"""Independent astronomical image characterization using Photutils, SciPy, and OpenCV."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from app.intelligence.noise_estimator import estimate_robust_noise_mad
from app.intelligence.structure_masks import StructureMasks, build_structure_masks


@dataclass
class ImageCharacteristics:
    width: int
    height: int
    channels: int
    image_state: str  # linear_rgb | linear_mono | rendered_rgb
    dynamic_range: float
    background_median: float
    background_rms: float
    robust_noise_sigma: float
    star_count: int
    median_fwhm_px: Optional[float]
    median_eccentricity: Optional[float]
    saturated_percent: float
    object_coverage: float
    background_coverage: float
    background_availability: str  # low | medium | high
    noise_level: str  # low | medium | high
    gradient_strength: str  # low | medium | high
    gradient_delta_sigma: float
    structure_mask_confidence: float
    plate_solving_confidence: float

    def to_dict(self) -> dict:
        return asdict(self)


def _to_luminance(image: np.ndarray) -> tuple[np.ndarray, int]:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        return arr, 1
    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        if arr.shape[0] == 1:
            return arr[0], 1
        return 0.2126 * arr[0] + 0.7152 * arr[1] + 0.0722 * arr[2], 3
    if arr.ndim == 3 and arr.shape[2] in (1, 3):
        if arr.shape[2] == 1:
            return arr[..., 0], 1
        return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2], 3
    raise ValueError(f"Unsupported image shape for characterization: {arr.shape}")


def analyze_image(
    image: np.ndarray,
    *,
    is_linear: bool = True,
    plate_solving_confidence: float = 0.0,
    max_analysis_dim: int = 1600,
) -> tuple[ImageCharacteristics, StructureMasks]:
    """
    Characterize astronomical image properties using Photutils Background2D + DAOStarFinder
    and multi-scale structure masks. Scales down gracefully for star detection on huge frames
    while keeping geometric metrics accurately scaled to original pixels.
    """
    lum, channels = _to_luminance(image)
    orig_h, orig_w = lum.shape

    # Downsample only for fast star/background characterization if huge, tracking scale factor
    scale = 1.0
    if max(orig_h, orig_w) > max_analysis_dim:
        import cv2

        scale = max_analysis_dim / float(max(orig_h, orig_w))
        new_w = max(64, int(round(orig_w * scale)))
        new_h = max(64, int(round(orig_h * scale)))
        work_lum = cv2.resize(lum, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        work_lum = lum

    finite = np.isfinite(work_lum)
    vals = work_lum[finite]
    if vals.size == 0:
        raise ValueError("Image contains no finite pixel values.")

    p01, p999 = np.percentile(vals, [0.1, 99.9])
    dyn_range = float(max(0.0, p999 - p01))

    # Background2D estimation
    from astropy.stats import SigmaClip, sigma_clipped_stats
    from photutils.background import Background2D, MedianBackground
    from photutils.detection import DAOStarFinder

    wh, ww = work_lum.shape
    box = max(32, min(128, wh // 6, ww // 6))
    clean_work = np.where(finite, work_lum, float(np.median(vals)))

    try:
        bkg = Background2D(
            clean_work,
            box_size=(box, box),
            filter_size=(3, 3),
            sigma_clip=SigmaClip(sigma=3.0),
            bkg_estimator=MedianBackground(),
        )
        bkg_2d = np.asarray(bkg.background, dtype=np.float32)
        bkg_rms_2d = float(bkg.background_rms_median)
        bkg_med = float(bkg.background_median)
    except Exception:
        mean, med, std = sigma_clipped_stats(clean_work, sigma=3.0)
        bkg_med = float(med)
        bkg_rms_2d = float(max(std, 1e-6))
        bkg_2d = np.full_like(clean_work, bkg_med, dtype=np.float32)

    # Star detection on background-subtracted luminance
    sub = clean_work - bkg_2d
    _, _, sub_std = sigma_clipped_stats(sub, sigma=3.0)
    det_sigma = max(float(sub_std), 1e-6)
    fwhm_guess = max(2.2, 3.2 * scale)
    star_positions: list[tuple[float, float]] = []
    median_fwhm: Optional[float] = None
    median_ecc: Optional[float] = None

    try:
        daofind = DAOStarFinder(fwhm=fwhm_guess, threshold=5.0 * det_sigma)
        sources = daofind(sub)
        if sources is not None and len(sources) > 0:
            x_col = "x_centroid" if "x_centroid" in sources.colnames else "xcentroid"
            y_col = "y_centroid" if "y_centroid" in sources.colnames else "ycentroid"
            xs = np.asarray(sources[x_col], dtype=np.float64)
            ys = np.asarray(sources[y_col], dtype=np.float64)
            star_positions = [(float(x), float(y)) for x, y in zip(xs, ys)]

            # Estimate FWHM and eccentricity from local second moments around top 80 stars
            order = np.argsort(np.asarray(sources["flux"]))[::-1][:80]
            fwhms: list[float] = []
            eccs: list[float] = []
            r_box = 6
            for idx in order:
                cx, cy = int(round(xs[idx])), int(round(ys[idx]))
                if cx < r_box or cy < r_box or cx + r_box >= ww or cy + r_box >= wh:
                    continue
                patch = np.maximum(0.0, sub[cy - r_box : cy + r_box + 1, cx - r_box : cx + r_box + 1])
                total = float(np.sum(patch))
                if total <= 0:
                    continue
                yy, xx = np.mgrid[: patch.shape[0], : patch.shape[1]]
                mx = float(np.sum(xx * patch) / total)
                my = float(np.sum(yy * patch) / total)
                mxx = float(np.sum(((xx - mx) ** 2) * patch) / total)
                myy = float(np.sum(((yy - my) ** 2) * patch) / total)
                mxy = float(np.sum((xx - mx) * (yy - my) * patch) / total)
                tr = mxx + myy
                det = max(0.0, (mxx - myy) ** 2 + 4.0 * mxy**2)
                lam1 = 0.5 * (tr + np.sqrt(det))
                lam2 = max(1e-6, 0.5 * (tr - np.sqrt(det)))
                if lam1 > 0:
                    sigma_eq = np.sqrt(0.5 * (lam1 + lam2))
                    fwhm_px = 2.3548 * sigma_eq / max(scale, 1e-4)
                    if 1.0 <= fwhm_px <= 25.0:
                        fwhms.append(float(fwhm_px))
                        eccs.append(float(np.sqrt(max(0.0, 1.0 - lam2 / lam1))))
            if fwhms:
                median_fwhm = round(float(np.median(fwhms)), 2)
                median_ecc = round(float(np.median(eccs)), 3)
    except Exception:
        pass

    masks = build_structure_masks(
        work_lum,
        star_positions=star_positions,
        is_linear=is_linear,
    )

    bg_med_masked, robust_sigma = estimate_robust_noise_mad(
        work_lum,
        exclude_mask=masks.combined_protect_mask,
        high_freq_residual=True,
    )

    # Gradient strength measured across sky background model relative to pixel noise
    sky_bg_vals = bkg_2d[masks.background_sky_mask] if np.any(masks.background_sky_mask) else bkg_2d.ravel()
    grad_span = float(np.percentile(sky_bg_vals, 95) - np.percentile(sky_bg_vals, 5))
    grad_delta_sigma = grad_span / max(robust_sigma, 1e-6)

    sat_pct = round(100.0 * float(np.mean(masks.saturated_mask)), 4)

    # Upsample masks back to original full resolution if analysis was downscaled
    if (wh, ww) != (orig_h, orig_w):
        import cv2
        from app.intelligence.structure_masks import StructureMasks

        def _up(m: np.ndarray) -> np.ndarray:
            return cv2.resize(m.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0

        masks = StructureMasks(
            star_mask=_up(masks.star_mask),
            extended_object_mask=_up(masks.extended_object_mask),
            background_sky_mask=_up(masks.background_sky_mask),
            saturated_mask=_up(masks.saturated_mask),
            combined_protect_mask=_up(masks.combined_protect_mask),
            object_coverage=masks.object_coverage,
            background_coverage=masks.background_coverage,
            structure_confidence=masks.structure_confidence,
        )

    if grad_delta_sigma < 2.0:
        gradient_strength = "low"
    elif grad_delta_sigma < 7.0:
        gradient_strength = "medium"
    else:
        gradient_strength = "high"

    # Relative SNR noise categorization
    signal_span = max(dyn_range, 1e-6)
    noise_ratio = robust_sigma / signal_span
    if noise_ratio < 0.015:
        noise_level = "low"
    elif noise_ratio < 0.05:
        noise_level = "medium"
    else:
        noise_level = "high"

    if masks.background_coverage >= 0.55:
        bg_avail = "high"
    elif masks.background_coverage >= 0.25:
        bg_avail = "medium"
    else:
        bg_avail = "low"

    if not is_linear:
        state = "rendered_rgb"
    elif channels == 3:
        state = "linear_rgb"
    else:
        state = "linear_mono"

    chars = ImageCharacteristics(
        width=orig_w,
        height=orig_h,
        channels=channels,
        image_state=state,
        dynamic_range=round(dyn_range, 6),
        background_median=round(bg_med_masked if bg_med_masked else bkg_med, 6),
        background_rms=round(bkg_rms_2d, 6),
        robust_noise_sigma=round(robust_sigma, 6),
        star_count=len(star_positions),
        median_fwhm_px=median_fwhm,
        median_eccentricity=median_ecc,
        saturated_percent=sat_pct,
        object_coverage=masks.object_coverage,
        background_coverage=masks.background_coverage,
        background_availability=bg_avail,
        noise_level=noise_level,
        gradient_strength=gradient_strength,
        gradient_delta_sigma=round(grad_delta_sigma, 2),
        structure_mask_confidence=masks.structure_confidence,
        plate_solving_confidence=round(plate_solving_confidence, 2),
    )
    return chars, masks
