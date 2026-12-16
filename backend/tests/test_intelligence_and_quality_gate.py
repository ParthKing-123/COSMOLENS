"""Tests for image characterization, adaptive decision engine, quality gate, Astrometry, and SIMBAD."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.integrations.astrometry_adapter import AstrometryAdapter
from app.integrations.graxpert_adapter import GraXpertAdapter
from app.integrations.simbad_adapter import SimbadAdapter
from app.intelligence.decision_engine import build_adaptive_plan
from app.intelligence.image_analyzer import analyze_image
from app.validation.quality_gate import run_quality_gated_restoration


def _make_synthetic_star_field(size: int = 256, n_stars: int = 35, noise_sigma: float = 12.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((3, size, size), 100.0, dtype=np.float32)
    yy, xx = np.mgrid[:size, :size]
    # Add faint diffuse nebula patch in center
    neb = 65.0 * np.exp(-(((xx - size * 0.5) ** 2 + (yy - size * 0.5) ** 2) / (2.0 * (size * 0.14) ** 2)))
    img += neb[np.newaxis, :, :]
    # Add Gaussian stars
    for _ in range(n_stars):
        sx = rng.uniform(18, size - 18)
        sy = rng.uniform(18, size - 18)
        amp = rng.uniform(300.0, 1800.0)
        star = amp * np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.4**2)))
        img += star[np.newaxis, :, :]
    img += rng.normal(0.0, noise_sigma, size=img.shape).astype(np.float32)
    return img


def test_image_characterization_and_adaptive_plan() -> None:
    img = _make_synthetic_star_field(256, n_stars=30, noise_sigma=14.0)
    chars, masks = analyze_image(img, is_linear=True)
    assert chars.width == 256 and chars.height == 256
    assert chars.image_state == "linear_rgb"
    assert chars.star_count >= 15
    assert chars.robust_noise_sigma > 0
    assert 0.0 <= chars.object_coverage <= 1.0
    assert masks.background_sky_mask.shape == (256, 256)

    plan_gal = build_adaptive_plan(
        chars,
        graxpert_available=False,
        object_type="G",
        target_name="M33",
    )
    assert plan_gal.profile in ("extended_galaxy", "compact_galaxy")
    assert plan_gal.denoising_model == "classical_nlm"
    assert plan_gal.protect_stars is True


def test_quality_gate_pass_and_destructive_rollback() -> None:
    baseline = _make_synthetic_star_field(256, n_stars=30, noise_sigma=15.0)
    _, masks = analyze_image(baseline, is_linear=True)

    # 1. Conservative denoising (mild bilateral/NLM in sky only) should pass
    def gentle_restore(strength: float) -> tuple[np.ndarray, str]:
        import cv2

        out = baseline.copy()
        for c in range(3):
            smooth = cv2.GaussianBlur(baseline[c], (3, 3), sigmaX=0.6)
            alpha = np.where(masks.combined_protect_mask, 0.0, min(0.6, strength))
            out[c] = (1.0 - alpha) * baseline[c] + alpha * smooth
        return out, "gentle_sky_smooth"

    res_pass = run_quality_gated_restoration(
        baseline,
        gentle_restore,
        initial_strength=0.4,
        protect_mask=masks.combined_protect_mask,
        sky_mask=masks.background_sky_mask,
        is_linear=True,
        max_retries=2,
    )
    assert res_pass.accepted is True
    assert res_pass.rolled_back is False
    assert res_pass.final_metrics.photometry.matched_stars >= 15

    # 2. Destructive model that erases all stars (returns flat constant image) MUST be rejected and rolled back!
    def destructive_restore(_strength: float) -> tuple[np.ndarray, str]:
        return np.full_like(baseline, 100.0), "destructive_star_eraser"

    res_fail = run_quality_gated_restoration(
        baseline,
        destructive_restore,
        initial_strength=0.5,
        protect_mask=masks.combined_protect_mask,
        sky_mask=masks.background_sky_mask,
        is_linear=True,
        max_retries=2,
    )
    assert res_fail.accepted is False
    assert res_fail.rolled_back is True
    assert res_fail.selected_method == "reverted_to_pre_restoration"
    assert np.allclose(res_fail.output_array, baseline)


def test_astrometry_existing_wcs_and_consent_gate(tmp_path: Path) -> None:
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [128.0, 128.0]
    wcs.wcs.cdelt = [-0.000255, 0.000255]
    wcs.wcs.crval = [341.93, 58.10]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    hdr = wcs.to_header()
    fits_p = tmp_path / "wcs_test.fits"
    fits.PrimaryHDU(data=np.zeros((256, 256), dtype=np.float32), header=hdr).writeto(fits_p, overwrite=True)

    adapter = AstrometryAdapter(get_settings())
    solved = adapter.solve(fits_path=fits_p, width=256, height=256, user_consent=False)
    assert solved.solved is True
    assert solved.source == "existing_wcs"
    assert abs((solved.ra_deg or 0) - 341.93) < 0.05

    # Without WCS and without consent -> skipped gracefully
    no_wcs = tmp_path / "no_wcs.fits"
    fits.PrimaryHDU(data=np.zeros((256, 256), dtype=np.float32)).writeto(no_wcs, overwrite=True)
    skipped = adapter.solve(fits_path=no_wcs, width=256, height=256, user_consent=False)
    assert skipped.solved is False
    assert skipped.source == "skipped"


def test_graxpert_missing_and_simbad_fallback() -> None:
    gx = GraXpertAdapter(get_settings())
    caps = gx.check_model_availability()
    if not caps["available"]:
        res = gx.denoise(Path("nonexistent.fits"), Path("out_stem"))
        assert res.success is False
        assert "not installed" in (res.error or "").lower()

    simbad = SimbadAdapter(get_settings())
    with patch("astroquery.simbad.Simbad.query_region", side_effect=RuntimeError("Offline test")):
        out = simbad.identify_field(341.93, 58.10, 0.5)
        assert out.identified is False
        assert out.error is not None
