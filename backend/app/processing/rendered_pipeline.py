"""Dedicated rendered-image (JPEG/PNG) astrophotography restoration pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass
class RenderedPipelineResult:
    restored_rgb: np.ndarray
    original_rgb: np.ndarray
    sky_mask: np.ndarray
    foreground_mask: np.ndarray
    noise_sigma_before: float
    noise_sigma_after: float
    warnings: list[str] = field(default_factory=list)
    operations: list[str] = field(default_factory=list)


def load_rendered_rgb(path: Path, max_dim: int = 0) -> np.ndarray:
    """Load JPEG/PNG with consistent EXIF orientation transpose in RGB uint8."""
    with Image.open(path) as img:
        oriented = ImageOps.exif_transpose(img)
        if max_dim > 0 and max(oriented.size) > max_dim:
            oriented.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        if oriented.mode == "RGBA":
            bg = Image.new("RGB", oriented.size, (0, 0, 0))
            bg.paste(oriented, mask=oriented.split()[3])
            return np.asarray(bg, dtype=np.uint8)
        return np.asarray(oriented.convert("RGB"), dtype=np.uint8)


def estimate_sky_and_foreground_masks(rgb_uint8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Conservatively separate dark sky from potential bright terrestrial foregrounds
    (e.g., horizons, trees, buildings in wide-field smartphone shots).
    """
    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape

    # Identify dense dark/textured bottom-anchored regions or very smooth bright foreground silhouettes
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(5.0, min(h, w) * 0.015))
    edge_mag = cv2.Sobel(blur, cv2.CV_32F, 1, 1, ksize=3)
    edge_abs = np.abs(edge_mag)

    # Bottom-band horizon heuristic: pixels in lower 35% that are near-black silhouette (< p20)
    p25 = float(np.percentile(gray, 25))
    p85 = float(np.percentile(gray, 85))
    lower_region = np.zeros_like(gray, dtype=bool)
    lower_region[int(h * 0.6) :, :] = True

    silhouette = lower_region & (blur <= max(12.0, p25 * 0.7)) & (edge_abs < np.percentile(edge_abs, 70))
    # Also protect ultra-bright saturated foreground lights
    foreground_mask = silhouette | (gray > 250)
    foreground_mask = cv2.dilate(foreground_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    sky_mask = ~foreground_mask & (gray <= p85)
    return sky_mask, foreground_mask


def _estimate_rendered_sky_rms(rgb_float: np.ndarray, sky_mask: np.ndarray) -> float:
    lum = 0.299 * rgb_float[..., 0] + 0.587 * rgb_float[..., 1] + 0.114 * rgb_float[..., 2]
    lap = cv2.Laplacian(lum.astype(np.float32), cv2.CV_32F)
    vals = lap[sky_mask] if np.any(sky_mask) else lap.ravel()
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    return round(mad / np.sqrt(20.0), 4)


def prepare_rendered_base(input_paths: list[Path], max_dim: int = 0) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Decode and optionally align multiple rendered JPEG/PNG frames once before quality-gated restoration."""
    warnings: list[str] = [
        "Input is a rendered display image (JPEG/PNG); sensor dark/flat/bias calibration is not applicable."
    ]
    operations: list[str] = ["EXIF orientation normalization"]
    images = [load_rendered_rgb(p, max_dim=max_dim) for p in input_paths]
    base_rgb = images[0]

    if len(images) <= 1:
        return base_rgb, base_rgb, warnings, operations

    aligned = [base_rgb.astype(np.float32)]
    base_gray = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(1500)
    kp1, des1 = orb.detectAndCompute(base_gray, None)
    for idx, img in enumerate(images[1:], start=1):
        if img.shape != base_rgb.shape:
            warnings.append(f"Skipped rendered frame {idx + 1}: dimension mismatch {img.shape} vs {base_rgb.shape}.")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        kp2, des2 = orb.detectAndCompute(gray, None)
        if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
            warnings.append(f"Skipped rendered frame {idx + 1}: insufficient star/feature keypoints for alignment.")
            continue
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(matcher.match(des1, des2), key=lambda m: m.distance)[:200]
        if len(matches) < 10:
            warnings.append(f"Skipped rendered frame {idx + 1}: too few matched keypoints ({len(matches)}).")
            continue
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        mat, inliers = cv2.estimateAffinePartial2D(pts2, pts1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if mat is None or inliers is None or int(np.sum(inliers)) < 8:
            warnings.append(f"Skipped rendered frame {idx + 1}: geometric alignment failed.")
            continue
        warped = cv2.warpAffine(img, mat, (base_rgb.shape[1], base_rgb.shape[0]), flags=cv2.INTER_LINEAR)
        aligned.append(warped.astype(np.float32))

    if len(aligned) > 1:
        combined = np.median(np.stack(aligned, axis=0), axis=0)
        work_rgb = np.clip(np.round(combined), 0, 255).astype(np.uint8)
        operations.append(f"Conservative rendered-domain median combine ({len(aligned)}/{len(images)} frames)")
        warnings.append("Rendered-image stacking reduces display noise only; it does not recover raw sensor photometry.")
        return work_rgb, base_rgb, warnings, operations

    return base_rgb, base_rgb, warnings, operations


def enhance_rendered_image(
    work_rgb: np.ndarray,
    base_rgb: Optional[np.ndarray] = None,
    *,
    denoise_strength: float = 0.4,
    background_strength: float = 0.75,
    sky_mask: Optional[np.ndarray] = None,
    foreground_mask: Optional[np.ndarray] = None,
    base_warnings: Optional[list[str]] = None,
    base_operations: Optional[list[str]] = None,
) -> RenderedPipelineResult:
    """
    Fast, star-preserving rendered-domain restoration for smartphone JPEG/PNG night-sky images.
    Removes low-frequency sky haze, reduces sky chroma/luma noise without blurring stars,
    and balances dark-sky contrast while leaving foreground objects untouched.
    """
    warnings = list(base_warnings or [])
    operations = list(base_operations or [])
    if sky_mask is None or foreground_mask is None:
        sky_mask, foreground_mask = estimate_sky_and_foreground_masks(work_rgb)

    work_f = work_rgb.astype(np.float32)
    noise_before = _estimate_rendered_sky_rms(work_f, sky_mask)
    h, w, _ = work_f.shape

    # Protect stars from denoising/smoothing using high-pass peak mask
    gray = 0.299 * work_f[..., 0] + 0.587 * work_f[..., 1] + 0.114 * work_f[..., 2]
    g_med = float(np.median(gray[sky_mask])) if np.any(sky_mask) else float(np.median(gray))
    g_mad = max(float(np.median(np.abs(gray[sky_mask] - g_med))) * 1.4826, 1.0) if np.any(sky_mask) else 2.0
    hp = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0) - cv2.GaussianBlur(gray, (0, 0), sigmaX=5.0)
    star_protect = cv2.dilate((hp > 3.5 * g_mad).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    sky_only_float = (sky_mask & ~star_protect).astype(np.float32)
    sky_blend = cv2.GaussianBlur(sky_mask.astype(np.float32), (0, 0), sigmaX=5.0)[..., np.newaxis]
    denoise_blend = cv2.GaussianBlur(sky_only_float, (0, 0), sigmaX=2.0)[..., np.newaxis]

    # 1. Low-frequency sky gradient & haze removal (downscaled Gaussian for speed on large images)
    ds = max(1, max(h, w) // 800)
    sh, sw = max(32, h // ds), max(32, w // ds)
    work_small = cv2.resize(work_f, (sw, sh), interpolation=cv2.INTER_AREA)
    sky_small = cv2.resize(sky_only_float, (sw, sh), interpolation=cv2.INTER_NEAREST)
    sigma_bg = max(18.0, min(sh, sw) * 0.14)

    bg_est = np.zeros_like(work_f)
    bg_strength = float(np.clip(background_strength, 0.0, 0.90))
    for ch in range(3):
        num = cv2.GaussianBlur(work_small[..., ch] * sky_small, (0, 0), sigmaX=sigma_bg)
        den = cv2.GaussianBlur(sky_small, (0, 0), sigmaX=sigma_bg) + 1e-5
        surf_small = num / den
        surf_full = cv2.resize(surf_small, (w, h), interpolation=cv2.INTER_LINEAR)
        sky_vals = surf_full[sky_mask] if np.any(sky_mask) else surf_full.ravel()
        # Preserve a natural dark sky floor (~16-20/255) rather than clipping sky to 0
        target_floor = min(float(np.percentile(sky_vals, 10)), 18.0)
        excess = np.maximum(0.0, surf_full - target_floor)
        bg_est[..., ch] = excess * bg_strength

    # Subtract smooth additive sky glow uniformly across sky + embedded stars so stellar photometry stays intact
    bg_corrected_f = np.clip(work_f - bg_est * sky_blend, 0.0, 255.0)
    bg_corrected_u8 = np.clip(np.round(bg_corrected_f), 0, 255).astype(np.uint8)
    operations.append("Masked sky-glow & gradient removal")

    # 2. Fast star-protected denoising (YCrCb chroma cleanup + bilateral/NLM luma cleanup)
    ycrcb = cv2.cvtColor(bg_corrected_u8, cv2.COLOR_RGB2YCrCb)
    y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
    chroma_sigma = max(1.0, 1.5 + 3.0 * float(denoise_strength))
    cr_smooth = cv2.GaussianBlur(cr_ch, (0, 0), sigmaX=chroma_sigma)
    cb_smooth = cv2.GaussianBlur(cb_ch, (0, 0), sigmaX=chroma_sigma)

    if max(h, w) <= 1600:
        h_lum = max(1.5, min(8.0, 2.0 + 6.0 * float(denoise_strength)))
        y_den = cv2.fastNlMeansDenoising(y_ch, None, h=h_lum, templateWindowSize=7, searchWindowSize=15)
        operations.append(f"Masked sky Non-Local Means & chroma denoising (h={h_lum:.1f})")
    else:
        sig_col = max(6.0, 10.0 + 22.0 * float(denoise_strength))
        y_den = cv2.bilateralFilter(y_ch, d=7, sigmaColor=sig_col, sigmaSpace=3.5)
        operations.append(f"Fast star-protected bilateral & chroma denoising (sigma={sig_col:.1f})")

    denoised_rgb = cv2.cvtColor(cv2.merge([y_den, cr_smooth, cb_smooth]), cv2.COLOR_YCrCb2RGB).astype(np.float32)
    restored_f = bg_corrected_f * (1.0 - denoise_blend) + denoised_rgb * denoise_blend

    # 3. Neutralize sky colour cast & apply subtle star-preserving sky polish
    sky_pixels = restored_f[sky_mask & ~star_protect] if np.any(sky_mask & ~star_protect) else restored_f.reshape(-1, 3)
    if sky_pixels.size > 0:
        ch_med = np.median(sky_pixels, axis=0)
        target_med = min(float(np.median(ch_med)), 22.0)
        # Neutralize colour cast (e.g. blue/orange light pollution) uniformly across sky & stars
        shift = (ch_med - target_med) * 0.70 * sky_blend
        restored_f = np.clip(restored_f - shift, 0.0, 255.0)
        operations.append("Sky colour-cast neutralization")

    restored_rgb = np.clip(np.round(restored_f), 0, 255).astype(np.uint8)
    noise_after = _estimate_rendered_sky_rms(restored_rgb.astype(np.float32), sky_mask)

    return RenderedPipelineResult(
        restored_rgb=restored_rgb,
        original_rgb=base_rgb if base_rgb is not None else work_rgb,
        sky_mask=sky_mask,
        foreground_mask=foreground_mask,
        noise_sigma_before=noise_before,
        noise_sigma_after=noise_after,
        warnings=warnings,
        operations=operations,
    )


def run_rendered_pipeline(
    input_paths: list[Path],
    *,
    denoise_strength: float = 0.4,
    background_strength: float = 0.75,
    max_dim: int = 0,
) -> RenderedPipelineResult:
    """
    Conservative rendered-domain restoration for JPEG/PNG inputs.
    Never invents sensor calibration or converts JPEG to scientific FITS.
    """
    work_rgb, base_rgb, warnings, operations = prepare_rendered_base(input_paths, max_dim=max_dim)
    return enhance_rendered_image(
        work_rgb,
        base_rgb=base_rgb,
        denoise_strength=denoise_strength,
        background_strength=background_strength,
        base_warnings=warnings,
        base_operations=operations,
    )
