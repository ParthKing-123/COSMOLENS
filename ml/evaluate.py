"""Offline 3-way benchmark (Classical vs GraXpert vs Residual U-Net) and synthetic star injection-recovery."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from safetensors.torch import load_file
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for p in (REPO_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.ai.tiled_inference import run_tiled_residual_inference
from app.config import get_settings
from app.integrations.graxpert_adapter import GraXpertAdapter
from app.processing.pipeline import _classical_linear_denoise
from app.validation.metrics import evaluate_restoration_metrics
from ml.models.residual_unet import ResidualUNet


def run_synthetic_injection_recovery(
    base_linear_chw: np.ndarray,
    restore_fn,
    *,
    n_injected: int = 12,
    seed: int = 101,
) -> dict:
    """Inject synthetic Gaussian stars of known flux and verify photometric/centroid recovery."""
    rng = np.random.default_rng(seed)
    c, h, w = base_linear_chw.shape
    injected_img = base_linear_chw.copy()

    med = float(np.nanmedian(base_linear_chw))
    mad = max(float(np.nanmedian(np.abs(base_linear_chw - med))) * 1.4826, 1e-5)
    yy, xx = np.mgrid[:h, :w]

    injected_coords: list[tuple[float, float, float]] = []
    for _ in range(n_injected):
        sx = rng.uniform(24, w - 24)
        sy = rng.uniform(24, h - 24)
        amp = rng.uniform(15.0 * mad, 50.0 * mad)
        psf = amp * np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.5**2)))
        injected_img += psf[np.newaxis, :, :]
        true_flux = float(np.sum(psf))
        injected_coords.append((sx, sy, true_flux))

    restored = restore_fn(injected_img)
    diff = restored - restore_fn(base_linear_chw)
    recovered = 0
    flux_errors: list[float] = []
    for sx, sy, true_flux in injected_coords:
        ix, iy = int(round(sx)), int(round(sy))
        patch = diff[:, max(0, iy - 5) : iy + 6, max(0, ix - 5) : ix + 6]
        meas_flux = float(np.mean(np.sum(patch, axis=(1, 2))))
        if meas_flux > 0.3 * true_flux:
            recovered += 1
            flux_errors.append(abs(meas_flux - true_flux) / max(true_flux, 1e-6) * 100.0)

    return {
        "injected_count": n_injected,
        "recovered_count": recovered,
        "recovery_rate": round(recovered / float(n_injected), 3),
        "median_flux_error_pct": round(float(np.median(flux_errors)), 2) if flux_errors else None,
    }


def evaluate_models_on_test_pairs(
    pairs_root: Path,
    split_manifest_path: Path,
    checkpoint_path: Path,
    output_report_path: Path,
) -> dict:
    settings = get_settings()
    manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    test_dirs = [
        pairs_root / folder
        for folder_list in manifest["splits"]["test"].values()
        for folder in folder_list
        if (pairs_root / folder).exists()
    ]

    model = ResidualUNet(in_channels=3, out_channels=3, base_channels=32)
    model.load_state_dict(load_file(str(checkpoint_path), device="cpu"), strict=True)
    model.eval()

    gx = GraXpertAdapter(settings)
    gx_avail = gx.detect_installation() is not None

    results: list[dict] = []
    for tdir in test_dirs:
        low_p = tdir / "low_snr_input.fits"
        high_p = tdir / "higher_snr_reference.fits"
        if not low_p.exists() or not high_p.exists():
            continue

        with fits.open(low_p, memmap=False) as h1, fits.open(high_p, memmap=False) as h2:
            noisy = np.asarray(h1[0].data, dtype=np.float32)
            ref = np.asarray(h2[0].data, dtype=np.float32)

        classical_out = _classical_linear_denoise(noisy, strength=0.35, protect_mask=None)
        unet_out = run_tiled_residual_inference(model, noisy, tile_size=512, overlap=64, device="cpu", alpha=0.5)

        dr = float(max(np.percentile(ref, 99.9) - np.percentile(ref, 0.1), 1e-5))
        entry = {
            "target": tdir.name,
            "classical_nlm": {
                **evaluate_restoration_metrics(noisy, classical_out, is_linear=True).to_dict(),
                "psnr_vs_higher_snr_ref": round(float(psnr(ref, classical_out, data_range=dr)), 3),
                "ssim_vs_higher_snr_ref": round(float(ssim(ref[0], classical_out[0], data_range=dr)), 4),
            },
            "cosmolens_residual_unet": {
                **evaluate_restoration_metrics(noisy, unet_out, is_linear=True).to_dict(),
                "psnr_vs_higher_snr_ref": round(float(psnr(ref, unet_out, data_range=dr)), 3),
                "ssim_vs_higher_snr_ref": round(float(ssim(ref[0], unet_out[0], data_range=dr)), 4),
            },
            "graxpert": {"available": gx_avail},
        }
        if gx_avail:
            gx_res = gx.denoise(low_p, tdir / "_eval_gx_denoise", strength=0.35)
            if gx_res.success and gx_res.output_fits:
                with fits.open(gx_res.output_fits, memmap=False) as hg:
                    gx_arr = np.asarray(hg[0].data, dtype=np.float32)
                entry["graxpert"] = {
                    "available": True,
                    **evaluate_restoration_metrics(noisy, gx_arr, is_linear=True).to_dict(),
                    "psnr_vs_higher_snr_ref": round(float(psnr(ref, gx_arr, data_range=dr)), 3),
                    "ssim_vs_higher_snr_ref": round(float(ssim(ref[0], gx_arr[0], data_range=dr)), 4),
                }
        results.append(entry)

    report = {"evaluated_targets": len(results), "results": results}
    output_report_path.parent.mkdir(parents=True, exist_ok=True)
    output_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
