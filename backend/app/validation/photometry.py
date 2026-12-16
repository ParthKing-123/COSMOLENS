"""Consistent aperture photometry and star-matching for pre/post-restoration validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class PhotometryComparison:
    stars_original: int
    stars_restored: int
    matched_stars: int
    unexpected_new_sources: int
    median_flux_deviation_pct: Optional[float]
    median_centroid_shift_px: Optional[float]
    median_fwhm_before_px: Optional[float]
    median_fwhm_after_px: Optional[float]
    fwhm_change_pct: Optional[float]


def _extract_stars_and_photometry(
    lum: np.ndarray,
    *,
    max_stars: int = 120,
    aperture_r: float = 4.5,
    threshold: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detect stars and measure background-subtracted circular aperture flux and local FWHM."""
    from astropy.stats import sigma_clipped_stats
    from photutils.aperture import ApertureStats, CircularAnnulus, CircularAperture
    from photutils.detection import DAOStarFinder

    arr = np.asarray(lum, dtype=np.float64)
    h, w = arr.shape
    _, med, std = sigma_clipped_stats(arr[::2, ::2], sigma=3.0)
    thresh = threshold if threshold is not None else max(1e-6, 6.0 * std)

    daofind = DAOStarFinder(fwhm=3.0, threshold=thresh)
    tbl = daofind(arr - med)
    if tbl is None or len(tbl) == 0:
        return np.empty((0, 2)), np.empty((0,)), np.empty((0,))

    margin = int(aperture_r + 7)
    x_col = "x_centroid" if "x_centroid" in tbl.colnames else "xcentroid"
    y_col = "y_centroid" if "y_centroid" in tbl.colnames else "ycentroid"
    valid = (
        (tbl[x_col] > margin)
        & (tbl[x_col] < w - margin)
        & (tbl[y_col] > margin)
        & (tbl[y_col] < h - margin)
    )
    tbl = tbl[valid]
    if len(tbl) == 0:
        return np.empty((0, 2)), np.empty((0,)), np.empty((0,))

    tbl.sort("flux")
    tbl.reverse()
    tbl = tbl[:max_stars]

    positions = np.column_stack([np.asarray(tbl[x_col]), np.asarray(tbl[y_col])])
    ap = CircularAperture(positions, r=aperture_r)
    ann = CircularAnnulus(positions, r_in=aperture_r + 2.0, r_out=aperture_r + 5.0)
    ap_stats = ApertureStats(arr, ap)
    ann_stats = ApertureStats(arr, ann)

    bg_local = np.nan_to_num(ann_stats.median, nan=med)
    net_flux = np.asarray(ap_stats.sum, dtype=np.float64) - bg_local * ap.area

    # Estimate FWHM from ApertureStats fwhm if finite, fallback to 2nd moments
    fwhms = np.asarray(ap_stats.fwhm.value if hasattr(ap_stats.fwhm, "value") else ap_stats.fwhm, dtype=np.float64)
    return positions, net_flux, fwhms


def compare_stellar_photometry(
    original_lum: np.ndarray,
    restored_lum: np.ndarray,
    *,
    match_radius_px: float = 2.5,
    max_dim: int = 1600,
) -> PhotometryComparison:
    """Compare stellar counts, positions, fluxes, and FWHMs on identical spatial grids."""
    import cv2
    from scipy.spatial import cKDTree

    orig = np.asarray(original_lum, dtype=np.float32)
    rest = np.asarray(restored_lum, dtype=np.float32)
    if orig.shape != rest.shape:
        raise ValueError(f"Shape mismatch in photometry comparison: {orig.shape} vs {rest.shape}")

    scale = 1.0
    if max(orig.shape) > max_dim:
        scale = max_dim / float(max(orig.shape))
        nw = max(64, int(round(orig.shape[1] * scale)))
        nh = max(64, int(round(orig.shape[0] * scale)))
        orig = cv2.resize(orig, (nw, nh), interpolation=cv2.INTER_AREA)
        rest = cv2.resize(rest, (nw, nh), interpolation=cv2.INTER_AREA)

    from astropy.stats import sigma_clipped_stats

    _, orig_med, orig_std = sigma_clipped_stats(orig[::2, ::2], sigma=3.0)
    shared_thresh = max(1e-6, 6.0 * orig_std)

    pos_a, flux_a, fwhm_a = _extract_stars_and_photometry(orig, threshold=shared_thresh)
    pos_b, flux_b, fwhm_b = _extract_stars_and_photometry(rest, threshold=shared_thresh)

    if len(pos_a) == 0 or len(pos_b) == 0:
        return PhotometryComparison(
            stars_original=len(pos_a),
            stars_restored=len(pos_b),
            matched_stars=0,
            unexpected_new_sources=len(pos_b) if len(pos_a) == 0 else 0,
            median_flux_deviation_pct=None,
            median_centroid_shift_px=None,
            median_fwhm_before_px=round(float(np.nanmedian(fwhm_a)) / scale, 2) if fwhm_a.size else None,
            median_fwhm_after_px=round(float(np.nanmedian(fwhm_b)) / scale, 2) if fwhm_b.size else None,
            fwhm_change_pct=None,
        )

    tree_b = cKDTree(pos_b)
    dists, idxs = tree_b.query(pos_a, distance_upper_bound=match_radius_px)
    matched_mask = np.isfinite(dists)

    matched_count = int(np.sum(matched_mask))
    matched_b_indices = set(int(i) for i in idxs[matched_mask])

    # Count only truly invented new sources (bright in restored where original lacked a local peak)
    tree_a = cKDTree(pos_a)
    inv_dists, _ = tree_a.query(pos_b, distance_upper_bound=match_radius_px)
    unexpected_new = 0
    for bi, d in enumerate(inv_dists):
        if bi in matched_b_indices or np.isfinite(d):
            continue
        bx, by = int(round(pos_b[bi, 0])), int(round(pos_b[bi, 1]))
        orig_val = float(orig[min(orig.shape[0] - 1, max(0, by)), min(orig.shape[1] - 1, max(0, bx))])
        rest_val = float(rest[min(rest.shape[0] - 1, max(0, by)), min(rest.shape[1] - 1, max(0, bx))])
        # If restored created a bright peak > 3*orig_std higher than original at that location, flag as unexpected
        if (rest_val - orig_val) > (3.0 * orig_std):
            unexpected_new += 1

    if matched_count == 0:
        return PhotometryComparison(
            stars_original=len(pos_a),
            stars_restored=len(pos_b),
            matched_stars=0,
            unexpected_new_sources=unexpected_new,
            median_flux_deviation_pct=None,
            median_centroid_shift_px=None,
            median_fwhm_before_px=round(float(np.nanmedian(fwhm_a)) / scale, 2) if np.any(np.isfinite(fwhm_a)) else None,
            median_fwhm_after_px=round(float(np.nanmedian(fwhm_b)) / scale, 2) if np.any(np.isfinite(fwhm_b)) else None,
            fwhm_change_pct=None,
        )

    shifts_px = dists[matched_mask] / max(scale, 1e-4)
    fa = flux_a[matched_mask]
    fb = flux_b[idxs[matched_mask]]
    valid_flux = (fa > 0) & np.isfinite(fa) & np.isfinite(fb)
    flux_dev_pct = None
    if np.any(valid_flux):
        rel = np.abs(fb[valid_flux] - fa[valid_flux]) / fa[valid_flux] * 100.0
        flux_dev_pct = round(float(np.median(rel)), 3)

    fwhm_before_arr = fwhm_a[matched_mask]
    fwhm_after_arr = fwhm_b[idxs[matched_mask]]
    valid_fw = np.isfinite(fwhm_before_arr) & np.isfinite(fwhm_after_arr) & (fwhm_before_arr > 0)
    med_fw_before = round(float(np.median(fwhm_before_arr[valid_fw])) / scale, 2) if np.any(valid_fw) else None
    med_fw_after = round(float(np.median(fwhm_after_arr[valid_fw])) / scale, 2) if np.any(valid_fw) else None
    fw_change_pct = None
    if med_fw_before and med_fw_after and med_fw_before > 0:
        fw_change_pct = round(abs(med_fw_after - med_fw_before) / med_fw_before * 100.0, 2)

    return PhotometryComparison(
        stars_original=len(pos_a),
        stars_restored=len(pos_b),
        matched_stars=matched_count,
        unexpected_new_sources=unexpected_new,
        median_flux_deviation_pct=flux_dev_pct,
        median_centroid_shift_px=round(float(np.median(shifts_px)), 3),
        median_fwhm_before_px=med_fw_before,
        median_fwhm_after_px=med_fw_after,
        fwhm_change_pct=fw_change_pct,
    )
