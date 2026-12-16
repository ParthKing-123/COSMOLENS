"""Multi-scale astronomical structure, star, saturation, and sky masks."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class StructureMasks:
    star_mask: np.ndarray
    extended_object_mask: np.ndarray
    background_sky_mask: np.ndarray
    saturated_mask: np.ndarray
    combined_protect_mask: np.ndarray
    object_coverage: float
    background_coverage: float
    structure_confidence: float


def build_structure_masks(
    luminance: np.ndarray,
    *,
    star_positions: list[tuple[float, float]] | None = None,
    saturation_threshold: float | None = None,
    is_linear: bool = True,
) -> StructureMasks:
    """
    Generate star, extended-object, saturated, and background-sky masks using
    multi-scale smoothing, connected components, and conservative dilation.
    """
    img = np.asarray(luminance, dtype=np.float32)
    h, w = img.shape
    finite = np.isfinite(img)
    fill_val = float(np.nanmedian(img[finite])) if np.any(finite) else 0.0
    clean = np.where(finite, img, fill_val)

    # 1. Saturated pixel mask
    if saturation_threshold is not None:
        sat_mask = clean >= saturation_threshold
    elif not is_linear:
        sat_mask = clean >= 253.0
    else:
        p9995 = float(np.percentile(clean, 99.95))
        p50 = float(np.median(clean))
        sat_mask = (clean >= max(p9995, p50 + 1e-6)) & (clean >= 0.98 * float(np.max(clean)))
    sat_mask = sat_mask & finite

    # 2. Star mask (from detected centroids or local Laplacian peaks)
    star_mask = np.zeros((h, w), dtype=bool)
    if star_positions:
        radius = max(4, int(round(min(h, w) * 0.004)))
        star_u8 = np.zeros((h, w), dtype=np.uint8)
        for x, y in star_positions:
            ix, iy = int(round(x)), int(round(y))
            if 0 <= ix < w and 0 <= iy < h:
                cv2.circle(star_u8, (ix, iy), radius, 1, thickness=-1)
        star_mask = star_u8 > 0
    else:
        med = float(np.median(clean))
        mad = max(float(np.median(np.abs(clean - med))) * 1.4826, 1e-6)
        small_blur = cv2.GaussianBlur(clean, (0, 0), sigmaX=1.2)
        large_blur = cv2.GaussianBlur(clean, (0, 0), sigmaX=6.0)
        hp = small_blur - large_blur
        star_mask = hp > (5.0 * mad)
        star_mask = cv2.dilate(star_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    # 3. Extended astronomical object mask via multi-scale smoothing on star-suppressed image
    # Replace star cores with local median background estimate before large-scale segmentation
    bg_estimate = cv2.medianBlur(clean.astype(np.float32), 5) if min(h, w) >= 5 else clean
    star_suppressed = np.where(star_mask, bg_estimate, clean)

    sigma_mid = max(6.0, min(h, w) * 0.012)
    sigma_bg = max(40.0, min(h, w) * 0.12)
    smooth_obj = cv2.GaussianBlur(star_suppressed, (0, 0), sigmaX=sigma_mid)
    smooth_bg = cv2.GaussianBlur(star_suppressed, (0, 0), sigmaX=sigma_bg)
    residual_obj = smooth_obj - np.minimum(smooth_bg, float(np.percentile(smooth_bg, 35)))

    # Robust noise of smoothed residual
    r_med = float(np.median(residual_obj))
    r_mad = max(float(np.median(np.abs(residual_obj - r_med))) * 1.4826, 1e-6)

    # Connected components above 2.5 sigma smoothed threshold, keeping coherent extended regions
    raw_ext = residual_obj > (r_med + 2.5 * r_mad)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_ext.astype(np.uint8))
    min_area = max(64, int((h * w) * 0.00025))
    ext_mask = np.zeros((h, w), dtype=bool)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            ext_mask |= labels == lbl

    dilate_k = max(9, int(round(min(h, w) * 0.01)) | 1)
    ext_mask = cv2.dilate(ext_mask.astype(np.uint8), np.ones((dilate_k, dilate_k), np.uint8)) > 0

    protect_mask = star_mask | ext_mask | sat_mask
    sky_mask = (~protect_mask) & finite

    valid_pixels = max(1, int(np.sum(finite)))
    obj_cov = float(np.sum(ext_mask & finite)) / valid_pixels
    bg_cov = float(np.sum(sky_mask)) / valid_pixels

    # Confidence drops when object mask swallows almost the entire frame (>80%) or sky is tiny
    if bg_cov < 0.10:
        conf = 0.35
    elif obj_cov > 0.65:
        conf = 0.55
    else:
        conf = 0.85

    return StructureMasks(
        star_mask=star_mask,
        extended_object_mask=ext_mask,
        background_sky_mask=sky_mask,
        saturated_mask=sat_mask,
        combined_protect_mask=protect_mask,
        object_coverage=round(obj_cov, 4),
        background_coverage=round(bg_cov, 4),
        structure_confidence=round(conf, 2),
    )
