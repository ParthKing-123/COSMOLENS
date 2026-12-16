"""Calibration frame compatibility matcher with double-bias-subtraction guards."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from app.ingestion.frame_classifier import AnalyzedFrame


@dataclass
class CalibrationMatch:
    compatible: bool
    frame_id: Optional[str] = None
    path: Optional[str] = None
    role: Optional[str] = None
    is_master: bool = False
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class CalibrationCompatibilityResult:
    dark_match: CalibrationMatch
    flat_match: CalibrationMatch
    bias_match: CalibrationMatch
    raw_dark_ids: list[str] = field(default_factory=list)
    raw_flat_ids: list[str] = field(default_factory=list)
    raw_bias_ids: list[str] = field(default_factory=list)
    apply_dark: bool = False
    apply_flat: bool = False
    apply_bias_to_lights: bool = False
    apply_bias_to_flat: bool = False
    readiness: str = "image_restoration_only"
    warnings: list[str] = field(default_factory=list)
    methodology: str = ""


def _check_common_sensor(
    light: AnalyzedFrame,
    calib: AnalyzedFrame,
    *,
    require_bayer: bool = True,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    lm, cm = light.metadata, calib.metadata

    if (lm.width, lm.height) != (cm.width, cm.height):
        reasons.append(f"Resolution mismatch: light {lm.width}x{lm.height} vs calib {cm.width}x{cm.height}")
    if lm.instrument and cm.instrument and lm.instrument.strip().lower() != cm.instrument.strip().lower():
        reasons.append(f"Camera mismatch: light '{lm.instrument}' vs calib '{cm.instrument}'")
    if (lm.x_binning or 1) != (cm.x_binning or 1) or (lm.y_binning or 1) != (cm.y_binning or 1):
        reasons.append("Binning mismatch")
    if lm.gain is not None and cm.gain is not None and abs(lm.gain - cm.gain) > 0.5:
        reasons.append(f"Gain mismatch: light {lm.gain} vs calib {cm.gain}")
    if lm.offset is not None and cm.offset is not None and abs(lm.offset - cm.offset) > 0.5:
        reasons.append(f"Offset mismatch: light {lm.offset} vs calib {cm.offset}")
    if require_bayer and lm.bayer_pattern and cm.bayer_pattern:
        if lm.bayer_pattern.upper() != cm.bayer_pattern.upper():
            reasons.append(f"Bayer pattern mismatch: {lm.bayer_pattern} vs {cm.bayer_pattern}")

    return len(reasons) == 0, reasons


def _history_has_bias_subtraction(frame: AnalyzedFrame) -> bool:
    hist = " ".join(frame.metadata.history).lower()
    return any(tok in hist for tok in ("bias", "offset", "dark subtraction", "calibrated", "master-bias"))


def match_calibration_frames(
    reference_light: AnalyzedFrame,
    all_frames: list[AnalyzedFrame],
    *,
    exposure_tolerance_ratio: float = 0.05,
    dark_temp_tolerance_c: float = 5.0,
    bias_temp_tolerance_c: float = 15.0,
) -> CalibrationCompatibilityResult:
    """Match compatible master or raw calibration frames to a target light group."""
    warnings: list[str] = []
    lm = reference_light.metadata

    master_darks = [f for f in all_frames if f.classification.role == "master_dark"]
    master_flats = [f for f in all_frames if f.classification.role == "master_flat"]
    master_biases = [f for f in all_frames if f.classification.role == "master_bias"]
    raw_darks = [f for f in all_frames if f.classification.role == "raw_dark"]
    raw_flats = [f for f in all_frames if f.classification.role == "raw_flat"]
    raw_biases = [f for f in all_frames if f.classification.role == "raw_bias"]

    # 1. Dark match (prefer master, else compatible raw darks)
    dark_match = CalibrationMatch(compatible=False, reasons=["No dark frames provided"])
    for cand in master_darks + raw_darks:
        ok, reasons = _check_common_sensor(reference_light, cand)
        cm = cand.metadata
        cand_warnings: list[str] = []

        if lm.exposure_seconds is not None and cm.exposure_seconds is not None:
            tol = max(0.5, lm.exposure_seconds * exposure_tolerance_ratio)
            if abs(lm.exposure_seconds - cm.exposure_seconds) > tol:
                ok = False
                reasons.append(
                    f"Exposure mismatch: light {lm.exposure_seconds}s vs dark {cm.exposure_seconds}s"
                )
        if lm.sensor_temp_c is not None and cm.sensor_temp_c is not None:
            temp_diff = abs(lm.sensor_temp_c - cm.sensor_temp_c)
            if temp_diff > dark_temp_tolerance_c:
                ok = False
                reasons.append(
                    f"Temperature mismatch: light {lm.sensor_temp_c}°C vs dark {cm.sensor_temp_c}°C (tol ±{dark_temp_tolerance_c}°C)"
                )

        if lm.telescope and cm.telescope and lm.telescope.strip().lower() != cm.telescope.strip().lower():
            cand_warnings.append(
                f"Dark telescope header '{cm.telescope}' differs from light '{lm.telescope}' (dark current depends primarily on sensor, not optics)."
            )
        if lm.date_obs and cm.date_obs and lm.date_obs[:10] != cm.date_obs[:10]:
            cand_warnings.append(
                f"Dark captured on {cm.date_obs[:10]} vs light on {lm.date_obs[:10]}; verify hot-pixel drift."
            )

        if ok:
            dark_match = CalibrationMatch(
                compatible=True,
                frame_id=cand.file_id,
                path=str(cand.path),
                role=cand.classification.role,
                is_master=cand.classification.role == "master_dark",
                reasons=["Compatible sensor, gain, offset, exposure, and temperature"],
                warnings=cand_warnings,
            )
            break
        dark_match = CalibrationMatch(compatible=False, reasons=reasons)

    # 2. Flat match
    flat_match = CalibrationMatch(compatible=False, reasons=["No flat frames provided"])
    for cand in master_flats + raw_flats:
        ok, reasons = _check_common_sensor(reference_light, cand)
        cm = cand.metadata
        cand_warnings = []

        if lm.filter_name and cm.filter_name and lm.filter_name.strip().lower() != cm.filter_name.strip().lower():
            ok = False
            reasons.append(f"Filter mismatch: light '{lm.filter_name}' vs flat '{cm.filter_name}'")
        if lm.telescope and cm.telescope:
            # Normalize quotes like GSO 6'''' F-5 vs GSO 6 F-5
            lt = lm.telescope.replace("'", "").replace('"', "").strip().lower()
            ct = cm.telescope.replace("'", "").replace('"', "").strip().lower()
            if lt != ct:
                ok = False
                reasons.append(f"Optical train mismatch: light '{lm.telescope}' vs flat '{cm.telescope}'")

        if cand.classification.role == "master_flat" and not _history_has_bias_subtraction(cand):
            cand_warnings.append(
                "Master flat HISTORY does not confirm whether bias/flat-dark was already subtracted; "
                "flat calibration uncertainty noted (not silently subtracting bias again)."
            )

        if ok:
            flat_match = CalibrationMatch(
                compatible=True,
                frame_id=cand.file_id,
                path=str(cand.path),
                role=cand.classification.role,
                is_master=cand.classification.role == "master_flat",
                reasons=["Compatible sensor, resolution, binning, and optical train"],
                warnings=cand_warnings,
            )
            break
        flat_match = CalibrationMatch(compatible=False, reasons=reasons)

    # 3. Bias match
    bias_match = CalibrationMatch(compatible=False, reasons=["No bias frames provided"])
    for cand in master_biases + raw_biases:
        ok, reasons = _check_common_sensor(reference_light, cand)
        cm = cand.metadata
        cand_warnings = []

        if lm.sensor_temp_c is not None and cm.sensor_temp_c is not None:
            temp_diff = abs(lm.sensor_temp_c - cm.sensor_temp_c)
            if temp_diff > bias_temp_tolerance_c:
                cand_warnings.append(
                    f"Bias sensor temperature ({cm.sensor_temp_c}°C) differs significantly from light ({lm.sensor_temp_c}°C)."
                )

        if ok:
            bias_match = CalibrationMatch(
                compatible=True,
                frame_id=cand.file_id,
                path=str(cand.path),
                role=cand.classification.role,
                is_master=cand.classification.role == "master_bias",
                reasons=["Compatible sensor, gain, offset, and binning"],
                warnings=cand_warnings,
            )
            break
        bias_match = CalibrationMatch(compatible=False, reasons=reasons)

    # 4. Double-bias-subtraction prevention
    apply_dark = dark_match.compatible
    apply_flat = flat_match.compatible
    apply_bias_to_lights = False
    apply_bias_to_flat = False

    if apply_dark:
        dark_frame = next((f for f in all_frames if f.file_id == dark_match.frame_id), None)
        dark_already_bias_corrected = bool(dark_frame and _history_has_bias_subtraction(dark_frame))
        if dark_already_bias_corrected and bias_match.compatible:
            apply_bias_to_lights = True
            methodology = "(Raw Light - Bias - BiasSubtractedMasterDark) / Flat"
        else:
            apply_bias_to_lights = False
            if bias_match.compatible:
                warnings.append(
                    "Bias subtraction on lights skipped because compatible Dark already contains bias offset (preventing double bias subtraction)."
                )
            methodology = "(Raw Light - MasterDark) / NormalizedFlat" if apply_flat else "(Raw Light - MasterDark)"
    elif bias_match.compatible:
        apply_bias_to_lights = True
        methodology = "(Raw Light - MasterBias) / NormalizedFlat" if apply_flat else "(Raw Light - MasterBias)"
    else:
        methodology = "Raw Light / NormalizedFlat" if apply_flat else "Uncalibrated raw light (no dark/flat/bias applied)"

    if not apply_flat and raw_flats:
        # Check compatible raw flats
        compat_raw_flats = [
            f.file_id for f in raw_flats if _check_common_sensor(reference_light, f)[0]
        ]
    else:
        compat_raw_flats = []

    compat_raw_darks = [f.file_id for f in raw_darks if _check_common_sensor(reference_light, f)[0]]
    compat_raw_biases = [f.file_id for f in raw_biases if _check_common_sensor(reference_light, f)[0]]

    if not flat_match.is_master and apply_flat and bias_match.compatible:
        apply_bias_to_flat = True

    warnings.extend(dark_match.warnings)
    warnings.extend(flat_match.warnings)
    warnings.extend(bias_match.warnings)

    if apply_dark and apply_flat:
        readiness = "ready_for_full_calibration"
    elif apply_dark or apply_flat or apply_bias_to_lights:
        readiness = "partial_calibration_available"
    else:
        readiness = "no_calibration_available"

    return CalibrationCompatibilityResult(
        dark_match=dark_match,
        flat_match=flat_match,
        bias_match=bias_match,
        raw_dark_ids=compat_raw_darks,
        raw_flat_ids=compat_raw_flats,
        raw_bias_ids=compat_raw_biases,
        apply_dark=apply_dark,
        apply_flat=apply_flat,
        apply_bias_to_lights=apply_bias_to_lights,
        apply_bias_to_flat=apply_bias_to_flat,
        readiness=readiness,
        warnings=warnings,
        methodology=methodology,
    )
