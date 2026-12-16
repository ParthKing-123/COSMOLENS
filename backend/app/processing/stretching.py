"""Controlled astronomical display stretching and scientific/display export utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image


def linear_to_display_rgb(
    linear_data: np.ndarray,
    *,
    asinh_a: float = 0.08,
    low_percentile: float = 0.5,
    high_percentile: float = 99.85,
    black_pedestal: float = 0.02,
) -> np.ndarray:
    """
    Apply a controlled Asinh stretch to linear floating-point astronomical data.
    Returns uint8 HxWx3 RGB array without modifying the input linear array.
    """
    arr = np.asarray(linear_data, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=0)
    elif arr.ndim == 3 and arr.shape[2] in (1, 3) and arr.shape[0] not in (1, 3):
        arr = np.transpose(arr, (2, 0, 1))

    if arr.shape[0] == 1:
        arr = np.repeat(arr, 3, axis=0)

    # Channel-balanced robust background alignment + shared stretch scale
    stretched = np.zeros_like(arr, dtype=np.float32)
    medians = []
    mads = []
    for ch in range(3):
        plane = arr[ch]
        finite = plane[np.isfinite(plane)]
        if finite.size == 0:
            medians.append(0.0)
            mads.append(1.0)
        else:
            med = float(np.median(finite))
            mad = float(np.median(np.abs(finite - med))) * 1.4826
            medians.append(med)
            mads.append(max(mad, 1e-6))

    ref_bg = float(np.median(medians))
    aligned = np.empty_like(arr, dtype=np.float32)
    for ch in range(3):
        aligned[ch] = arr[ch] - (medians[ch] - ref_bg)

    sample = aligned[:, ::4, ::4]
    finite_sample = sample[np.isfinite(sample)]
    if finite_sample.size == 0:
        return np.zeros((arr.shape[1], arr.shape[2], 3), dtype=np.uint8)

    # Estimate conservative black point below background noise and highlight ceiling
    med_all = float(np.median(finite_sample))
    mad_all = max(float(np.median(np.abs(finite_sample - med_all))) * 1.4826, 1e-6)
    vmin = min(float(np.percentile(finite_sample, low_percentile)), med_all - 2.5 * mad_all)
    vmax = float(np.percentile(finite_sample, high_percentile))
    if vmax <= vmin:
        vmax = vmin + 1.0

    norm = np.clip((aligned - vmin) / (vmax - vmin), 0.0, 1.0)
    a = max(1e-3, float(asinh_a))
    denom = float(np.arcsinh(1.0 / a))
    stretched = np.arcsinh(norm / a) / denom
    # Keep subtle dark-sky floor instead of hard zero black-clipping
    stretched = np.clip(black_pedestal + (1.0 - black_pedestal) * stretched, 0.0, 1.0)

    rgb = np.transpose(stretched, (1, 2, 0))
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def save_display_exports(
    rgb_uint8: np.ndarray,
    output_dir: Path,
    stem: str,
    *,
    save_png: bool = True,
    save_jpeg: bool = True,
    save_tiff_16: bool = False,
    linear_source_for_tiff: Optional[np.ndarray] = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}
    img = Image.fromarray(rgb_uint8, mode="RGB")

    if save_png:
        png_path = output_dir / f"{stem}.png"
        img.save(png_path, format="PNG", optimize=True)
        exported["png"] = png_path

    if save_jpeg:
        jpg_path = output_dir / f"{stem}.jpg"
        img.save(jpg_path, format="JPEG", quality=94, subsampling=0)
        exported["jpeg"] = jpg_path

    if save_tiff_16:
        import tifffile

        tiff_path = output_dir / f"{stem}.tiff"
        if linear_source_for_tiff is not None:
            # Save 16-bit stretched or linear-scaled TIFF cleanly
            disp = linear_to_display_rgb(linear_source_for_tiff).astype(np.float32) / 255.0
            u16 = np.clip(np.round(disp * 65535.0), 0, 65535).astype(np.uint16)
        else:
            u16 = (rgb_uint8.astype(np.uint16) * 257)
        tifffile.imwrite(tiff_path, u16, photometric="rgb")
        exported["tiff"] = tiff_path

    return exported


def save_linear_fits_with_provenance(
    data: np.ndarray,
    output_path: Path,
    *,
    reference_header=None,
    history_entries: Optional[list[str]] = None,
) -> Path:
    """Save 32-bit float linear FITS preserving valid WCS/acquisition headers and provenance."""
    from astropy.io import fits

    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(data, dtype=np.float32)
    hdu = fits.PrimaryHDU(data=arr)
    if reference_header is not None:
        skip = {"SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "NAXIS3", "BZERO", "BSCALE", "EXTEND"}
        for key in reference_header.keys():
            if key in skip or not key:
                continue
            try:
                hdu.header[key] = reference_header[key]
            except Exception:
                pass
    for entry in history_entries or []:
        hdu.header.add_history(entry[:70])
    hdu.writeto(output_path, overwrite=True)
    return output_path
