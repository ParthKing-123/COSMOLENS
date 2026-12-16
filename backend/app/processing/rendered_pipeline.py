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


def run_rendered_pipeline(
    input_paths: list[Path],
    *,
    denoise_strength: float = 0.4,
    background_strength: float = 0.5,
    max_dim: int = 0,
) -> RenderedPipelineResult:
    """
    Conservative rendered-domain restoration for JPEG/PNG inputs.
    Never invents sensor calibration or converts JPEG to scientific FITS.
    """
    warnings: list[str] = [
        "Input is a rendered display image (JPEG/PNG); sensor dark/flat/bias calibration is not applicable."
    ]
    operations: list[str] = ["EXIF orientation normalization"]

    images = [load_rendered_rgb(p, max_dim=max_dim) for p in input_paths]
    base_rgb = images[0]

    # Route F: conservative ECC/ORB alignment if multiple JPEGs of matching size are provided
    if len(images) > 1:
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
        else:
            work_rgb = base_rgb
    else:
        work_rgb = base_rgb

    sky_mask, foreground_mask = estimate_sky_and_foreground_masks(work_rgb)
    work_f = work_rgb.astype(np.float32)
    noise_before = _estimate_rendered_sky_rms(work_f, sky_mask)

    # Low-frequency sky gradient estimation using large Gaussian blur over sky-weighted image
    h, w, _ = work_f.shape
    sigma_bg = max(35.0, min(h, w) * 0.12)
    sky_float = sky_mask.astype(np.float32)
    bg_est = np.zeros_like(work_f)
    for ch in range(3):
        num = cv2.GaussianBlur(work_f[..., ch] * sky_float, (0, 0), sigmaX=sigma_bg)
        den = cv2.GaussianBlur(sky_float, (0, 0), sigmaX=sigma_bg) + 1e-5
        surface = num / den
        # Remove only excess gradient relative to sky median so sky doesn't become pitch black
        sky_vals = surface[sky_mask] if np.any(sky_mask) else surface.ravel()
        ref = float(np.percentile(sky_vals, 25))
        gradient = np.maximum(0.0, surface - ref)
        bg_est[..., ch] = gradient * float(np.clip(background_strength, 0.0, 0.85))

    # Apply gradient subtraction ONLY on sky pixels, preserving foreground completely
    sky_blend = cv2.GaussianBlur(sky_float, (0, 0), sigmaX=5.0)[..., np.newaxis]
    bg_corrected = np.clip(work_f - bg_est * sky_blend, 0.0, 255.0).astype(np.uint8)
    operations.append("Masked low-frequency sky gradient correction")

    # OpenCV Non-Local Means baseline denoising (conservative strength, bounded search window for large phone photos)
    h_lum = max(1.5, min(9.0, 2.0 + 6.5 * float(denoise_strength)))
    h_col = max(1.5, min(9.0, 2.0 + 5.5 * float(denoise_strength)))
    search_win = 15 if max(h, w) > 2000 else 21
    denoised = cv2.fastNlMeansDenoisingColored(
        bg_corrected,
        None,
        h=h_lum,
        hColor=h_col,
        templateWindowSize=7,
        searchWindowSize=search_win,
    )
    operations.append(f"OpenCV Non-Local Means denoising (h={h_lum:.1f})")

    # Protect bright stars and foreground objects from over-smoothing
    restored_f = work_f * (1.0 - sky_blend) + denoised.astype(np.float32) * sky_blend

    # Gentle colour-neutralized contrast lift (without aggressive histogram equalization)
    sky_pixels = restored_f[sky_mask] if np.any(sky_mask) else restored_f.reshape(-1, 3)
    if sky_pixels.size > 0:
        ch_med = np.median(sky_pixels, axis=0)
        target_med = float(np.median(ch_med))
        # Subtle 50% neutral shift to preserve natural colour cast while reducing strong green/magenta cast
        shift = (ch_med - target_med) * 0.5 * sky_blend
        restored_f = np.clip(restored_f - shift, 0.0, 255.0)
        operations.append("Conservative sky colour-balance refinement")

    restored_rgb = np.clip(np.round(restored_f), 0, 255).astype(np.uint8)
    noise_after = _estimate_rendered_sky_rms(restored_rgb.astype(np.float32), sky_mask)

    return RenderedPipelineResult(
        restored_rgb=restored_rgb,
        original_rgb=base_rgb,
        sky_mask=sky_mask,
        foreground_mask=foreground_mask,
        noise_sigma_before=noise_before,
        noise_sigma_after=noise_after,
        warnings=warnings,
        operations=operations,
    )
