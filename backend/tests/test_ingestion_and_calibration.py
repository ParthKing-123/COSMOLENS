"""Unit and dataset-verified tests for file validation, metadata, classification, calibration, and routing."""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.calibration.calibration_plan import apply_scientific_calibration_array
from app.calibration.matcher import match_calibration_frames
from app.config import get_settings
from app.ingestion.file_validator import validate_and_extract_zip, validate_file
from app.ingestion.frame_classifier import AnalyzedFrame, classify_frame, group_compatible_exposures
from app.ingestion.input_router import route_project_inputs
from app.ingestion.metadata_extractor import extract_metadata


def _write_test_fits(path: Path, data: np.ndarray, header_cards: dict, history: list[str] | None = None) -> Path:
    hdu = fits.PrimaryHDU(data=data)
    for k, v in header_cards.items():
        hdu.header[k] = v
    for h in history or []:
        hdu.header.add_history(h)
    hdu.writeto(path, overwrite=True)
    return path


def _analyze_path(path: Path, file_id: str, rel: str | None = None, user_role: str = "auto") -> AnalyzedFrame:
    val = validate_file(path)
    meta = extract_metadata(path, val.detected_format)
    cls = classify_frame(path, rel or path.name, val, meta, user_role=user_role)
    return AnalyzedFrame(
        file_id=file_id,
        path=path,
        relative_path=rel or path.name,
        validation=val,
        metadata=meta,
        classification=cls,
    )


def test_corrupt_fits_and_unsupported_4d_cube(tmp_path: Path) -> None:
    corrupt = tmp_path / "broken.fits"
    corrupt.write_bytes(b"NOT_A_FITS_FILE_AT_ALL")
    res_bad = validate_file(corrupt)
    assert not res_bad.valid
    assert res_bad.error is not None

    cube_path = tmp_path / "cube4d.fits"
    _write_test_fits(cube_path, np.zeros((2, 3, 32, 32), dtype=np.float32), {"OBJECT": "Cube"})
    res_cube = validate_file(cube_path)
    assert not res_cube.valid
    assert "Unsupported FITS data cube" in (res_cube.error or "")


def test_rendered_jpeg_and_zip_traversal_rejected(tmp_path: Path) -> None:
    jpg = tmp_path / "night_sky.jpg"
    Image.new("RGB", (64, 48), color=(10, 20, 40)).save(jpg, format="JPEG")
    res_jpg = validate_file(jpg)
    assert res_jpg.valid
    assert res_jpg.detected_format == "jpeg"
    assert (res_jpg.width, res_jpg.height) == (64, 48)

    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../escape.txt", "boom")
    try:
        validate_and_extract_zip(bad_zip, tmp_path / "extract")
        assert False, "Expected path traversal rejection"
    except ValueError as exc:
        assert "Path traversal" in str(exc)


def test_misleading_imagetyp_master_classification(tmp_path: Path) -> None:
    bias_p = _write_test_fits(
        tmp_path / "Master_Bias.fit",
        np.full((64, 64), 100.0, dtype=np.float32),
        {"IMAGETYP": "LIGHT", "OBJECT": "Snapshot", "EXPTIME": 0.000032, "STACKCNT": 22},
        history=["mean stacking with winsorized sigma clipping rejection"],
    )
    dark_p = _write_test_fits(
        tmp_path / "Master_Dark.fit",
        np.full((64, 64), 105.0, dtype=np.float32),
        {"IMAGETYP": "LIGHT", "OBJECT": "Snapshot", "EXPTIME": 60.0, "STACKCNT": 20},
        history=["mean stacking with winsorized sigma clipping rejection"],
    )
    flat_p = _write_test_fits(
        tmp_path / "Master_Flat.fit",
        np.full((64, 64), 0.85, dtype=np.float32),
        {"IMAGETYP": "LIGHT", "OBJECT": "Snapshot", "EXPTIME": 0.05, "STACKCNT": 12},
        history=["mean stacking with winsorized sigma clipping rejection, multiplicative normalized input"],
    )
    assert _analyze_path(bias_p, "b1").classification.role == "master_bias"
    assert _analyze_path(dark_p, "d1").classification.role == "master_dark"
    assert _analyze_path(flat_p, "f1").classification.role == "master_flat"


def test_calibration_matching_and_double_bias_prevention(tmp_path: Path) -> None:
    base_hdr = {
        "IMAGETYP": "LIGHT",
        "INSTRUME": "ZWO ASI533MC Pro",
        "TELESCOP": "GSO 6 F-5",
        "GAIN": 200,
        "OFFSET": 70,
        "XBINNING": 1,
        "YBINNING": 1,
        "BAYERPAT": "RGGB",
    }
    light_p = _write_test_fits(
        tmp_path / "light_001.fits",
        np.full((64, 64), 500, dtype=np.uint16),
        {**base_hdr, "OBJECT": "Wizard", "EXPTIME": 60.0, "CCD-TEMP": -10.0, "RA": 341.9, "DEC": 58.1},
    )
    dark_ok = _write_test_fits(
        tmp_path / "Master_Dark.fit",
        np.full((64, 64), 50.0, dtype=np.float32),
        {**base_hdr, "EXPTIME": 60.0, "CCD-TEMP": -10.2, "STACKCNT": 20},
        history=["mean stacking"],
    )
    bias_ok = _write_test_fits(
        tmp_path / "Master_Bias.fit",
        np.full((64, 64), 45.0, dtype=np.float32),
        {**base_hdr, "EXPTIME": 0.000032, "CCD-TEMP": 23.0, "STACKCNT": 22},
        history=["mean stacking"],
    )
    flat_ok = _write_test_fits(
        tmp_path / "Master_Flat.fit",
        np.full((64, 64), 0.9, dtype=np.float32),
        {**base_hdr, "EXPTIME": 0.05, "CCD-TEMP": -9.8, "STACKCNT": 12},
        history=["mean stacking, multiplicative normalized input"],
    )

    frames = [
        _analyze_path(light_p, "l1"),
        _analyze_path(dark_ok, "d1"),
        _analyze_path(bias_ok, "b1"),
        _analyze_path(flat_ok, "f1"),
    ]
    compat = match_calibration_frames(frames[0], frames)
    assert compat.apply_dark is True
    assert compat.apply_flat is True
    assert compat.apply_bias_to_lights is False  # Dark already includes bias
    assert compat.readiness == "ready_for_full_calibration"

    # Verify calibration math omits bias when dark includes bias and preserves negative fluctuations
    raw = np.array([[40.0, 500.0]], dtype=np.float32)
    dark = np.array([[50.0, 50.0]], dtype=np.float32)
    bias = np.array([[45.0, 45.0]], dtype=np.float32)
    flat = np.array([[0.5, 1.0]], dtype=np.float32)
    cal, cal_warns = apply_scientific_calibration_array(raw, dark, flat, bias, dark_includes_bias=True)
    assert any("double bias" in w.lower() for w in cal_warns)
    assert cal[0, 0] < 0  # Negative value preserved, not clipped to 0

    # Test exposure & gain mismatch rejection
    dark_mismatch = _write_test_fits(
        tmp_path / "Master_Dark_30s.fit",
        np.full((64, 64), 50.0, dtype=np.float32),
        {**base_hdr, "EXPTIME": 30.0, "GAIN": 100, "CCD-TEMP": 5.0, "STACKCNT": 20},
    )
    compat_bad = match_calibration_frames(frames[0], [frames[0], _analyze_path(dark_mismatch, "d_bad")])
    assert not compat_bad.apply_dark
    assert any("Exposure mismatch" in r for r in compat_bad.dark_match.reasons)


def test_mixed_target_and_route_selection(tmp_path: Path) -> None:
    hdr_a = {"INSTRUME": "ASI533", "EXPTIME": 60.0, "RA": 10.0, "DEC": 20.0, "BAYERPAT": "RGGB"}
    hdr_b = {"INSTRUME": "ASI533", "EXPTIME": 60.0, "RA": 180.0, "DEC": -20.0, "BAYERPAT": "RGGB"}
    f1 = _analyze_path(_write_test_fits(tmp_path / "t1_a.fits", np.ones((32, 32), dtype=np.uint16), hdr_a), "1")
    f2 = _analyze_path(_write_test_fits(tmp_path / "t1_b.fits", np.ones((32, 32), dtype=np.uint16) * 2, hdr_a), "2")
    f3 = _analyze_path(_write_test_fits(tmp_path / "t2_a.fits", np.ones((32, 32), dtype=np.uint16) * 3, hdr_b), "3")
    jpg = _analyze_path(
        Path(
            str(
                (lambda p: (Image.new("RGB", (32, 32)).save(p), p)[1])(tmp_path / "preview.jpg")
            )
        ),
        "4",
    )

    groups = group_compatible_exposures([f1, f2, f3])
    assert len(groups) == 2

    decision = route_project_inputs([f1, f2, f3, jpg])
    assert decision.route == "route_g_mixed_prefer_linear"
    assert decision.selected_group is not None
    assert len(decision.selected_group.frame_ids) == 2
    assert "4" in decision.ignored_rendered_ids


def test_real_wizard_nebula_and_masters_if_present() -> None:
    settings = get_settings()
    ds = settings.resolved_dataset_root()
    wizard_file = ds / "Wizard_Nebula" / "2026-06-24_03-32-54__-10.30_60.00s_0000.fits"
    cal_dir = ds / "Calibration_frames"
    if not wizard_file.exists():
        return

    light = _analyze_path(wizard_file, "wiz_0", "Wizard_Nebula/0000.fits")
    assert light.validation.valid
    assert (light.metadata.width, light.metadata.height) == (3008, 3008)
    assert light.metadata.bayer_pattern == "RGGB"
    assert light.classification.role == "raw_light"
    assert light.metadata.ra_deg is not None and light.metadata.ra_deg > 340.0

    masters = [
        _analyze_path(cal_dir / "Master_Bias.fit", "mb", "Calibration_frames/Master_Bias.fit"),
        _analyze_path(cal_dir / "Master_Dark.fit", "md", "Calibration_frames/Master_Dark.fit"),
        _analyze_path(cal_dir / "Master_Flat.fit", "mf", "Calibration_frames/Master_Flat.fit"),
    ]
    assert [m.classification.role for m in masters] == ["master_bias", "master_dark", "master_flat"]

    compat = match_calibration_frames(light, [light, *masters])
    assert compat.apply_dark is True
    assert compat.apply_flat is True
    assert compat.apply_bias_to_lights is False
    assert any("Bias" in w or "double" in w.lower() for w in compat.warnings)


def test_raw_cfa_lights_not_mixed_with_drizztmp_registered_3d_frames(tmp_path: Path) -> None:
    """Intermediate drizztmp/ RGB frames with copied BAYERPAT must never mix with raw 2D CFA lights."""
    raw_frames = []
    for i in range(3):
        p = tmp_path / f"2026-07-02_light_{i:04d}.fits"
        hdr = fits.Header(
            {
                "INSTRUME": "ZWO ASI533MC Pro",
                "EXPTIME": 60.0,
                "BAYERPAT": "RGGB",
                "RA": 23.47,
                "DEC": 30.65,
                "OBJECT": "M33",
            }
        )
        fits.PrimaryHDU(np.zeros((128, 128), dtype=np.uint16), header=hdr).writeto(p)
        raw_frames.append(_analyze_path(p, f"raw_{i}", f"M33/{p.name}"))

    drizzle_frames = []
    for i in range(4):
        p = tmp_path / f"hashed_r_M33_{i:05d}.fit"
        hdr = fits.Header(
            {
                "INSTRUME": "ZWO ASI533MC Pro",
                "EXPTIME": 60.0,
                "BAYERPAT": "RGGB",
                "RA": 23.47,
                "DEC": 30.65,
                "OBJECT": "M33",
            }
        )
        fits.PrimaryHDU(np.zeros((3, 128, 128), dtype=np.uint8), header=hdr).writeto(p)
        drizzle_frames.append(_analyze_path(p, f"driz_{i}", f"drizztmp/r_M33_{i:05d}.fit"))

    decision = route_project_inputs([*raw_frames, *drizzle_frames])
    assert decision.selected_group is not None
    assert decision.selected_group.stage_bucket == "raw"
    assert decision.selected_group.channels == 1
    assert len(decision.selected_group.frame_ids) == 3
