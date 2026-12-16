"""Multi-signal frame classification and compatible exposure grouping."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

import numpy as np

from app.ingestion.file_validator import ValidationResult
from app.ingestion.metadata_extractor import ExtractedMetadata

FrameRole = Literal[
    "raw_light",
    "calibrated_light",
    "registered_light",
    "stacked_linear",
    "rendered_image",
    "raw_dark",
    "raw_flat",
    "raw_bias",
    "master_dark",
    "master_flat",
    "master_bias",
    "unknown",
]

USER_ROLE_OVERRIDES: dict[str, FrameRole] = {
    "light": "raw_light",
    "raw_light": "raw_light",
    "calibrated_light": "calibrated_light",
    "registered_light": "registered_light",
    "stacked_linear": "stacked_linear",
    "dark": "raw_dark",
    "raw_dark": "raw_dark",
    "master_dark": "master_dark",
    "flat": "raw_flat",
    "raw_flat": "raw_flat",
    "master_flat": "master_flat",
    "bias": "raw_bias",
    "raw_bias": "raw_bias",
    "master_bias": "master_bias",
}


@dataclass
class FrameClassification:
    role: FrameRole
    confidence: float
    evidence: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class AnalyzedFrame:
    file_id: str
    path: Path
    relative_path: str
    validation: ValidationResult
    metadata: ExtractedMetadata
    classification: FrameClassification
    is_duplicate: bool = False
    duplicate_of: Optional[str] = None
    group_id: Optional[str] = None


@dataclass
class ExposureGroup:
    group_id: str
    source_format: str
    instrument: Optional[str]
    width: Optional[int]
    height: Optional[int]
    bayer_pattern: Optional[str]
    filter_name: Optional[str]
    x_binning: Optional[int]
    y_binning: Optional[int]
    mean_ra_deg: Optional[float]
    mean_dec_deg: Optional[float]
    channels: int = 1
    stage_bucket: str = "raw"
    frame_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _sample_fits_stats(path: Path) -> Optional[dict[str, float]]:
    """Compute lightweight strided statistics without loading full-resolution copies."""
    try:
        from astropy.io import fits

        with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdul:
            for hdu in hdul:
                if hdu.data is not None and hdu.data.ndim >= 2:
                    arr = hdu.data
                    sl = arr[..., ::16, ::16] if arr.ndim == 3 else arr[::16, ::16]
                    vals = np.asarray(sl, dtype=np.float64)
                    finite = vals[np.isfinite(vals)]
                    if finite.size == 0:
                        return None
                    return {
                        "median": float(np.median(finite)),
                        "std": float(np.std(finite)),
                        "p99": float(np.percentile(finite, 99)),
                        "p01": float(np.percentile(finite, 1)),
                    }
    except Exception:
        return None
    return None


def classify_frame(
    path: Path,
    relative_path: str,
    validation: ValidationResult,
    meta: ExtractedMetadata,
    user_role: str = "auto",
    compute_pixel_stats: bool = True,
) -> FrameClassification:
    """Classify a validated image using multiple signals rather than IMAGETYP alone."""
    evidence: list[str] = []
    warnings: list[str] = []

    norm_user_role = (user_role or "auto").strip().lower()
    if norm_user_role != "auto" and norm_user_role in USER_ROLE_OVERRIDES:
        forced = USER_ROLE_OVERRIDES[norm_user_role]
        evidence.append(f"Explicit user-assigned role: {forced}")
        return FrameClassification(role=forced, confidence=0.98, evidence=evidence)

    if validation.detected_format in ("jpeg", "png"):
        evidence.append(f"Decoded rendered {validation.detected_format.upper()} image")
        return FrameClassification(role="rendered_image", confidence=0.99, evidence=evidence)

    if validation.detected_format == "raw":
        evidence.append("Camera RAW sensor file (linear CFA)")
        return FrameClassification(role="raw_light", confidence=0.9, evidence=evidence)

    if validation.detected_format != "fits":
        return FrameClassification(
            role="unknown",
            confidence=0.1,
            evidence=["Unsupported format for astronomical frame classification"],
        )

    rel_lower = relative_path.replace("\\", "/").lower()
    name_lower = Path(rel_lower).name if rel_lower else path.name.lower()
    history_text = " | ".join(meta.history).lower()
    img_type_hdr = (meta.image_type_header or "").strip().lower()
    obj_hdr = (meta.object_name or "").strip().lower()
    exp = meta.exposure_seconds
    stack_cnt = meta.stack_count or 0
    is_master_hint = "master" in name_lower or stack_cnt > 1 or "mean stacking" in history_text

    # 1. Detect calibration frames using folder, filename, exposure, STACKCNT, HISTORY
    calib_scores: dict[str, float] = {"bias": 0.0, "dark": 0.0, "flat": 0.0, "light": 0.0}

    if "bias" in name_lower or "offset" in name_lower:
        calib_scores["bias"] += 0.55
        evidence.append("Filename contains 'bias'/'offset'")
    if "dark" in name_lower:
        calib_scores["dark"] += 0.55
        evidence.append("Filename contains 'dark'")
    if "flat" in name_lower:
        calib_scores["flat"] += 0.55
        evidence.append("Filename contains 'flat'")

    if any(tok in rel_lower for tok in ("/bias", "biases/", "master_bias")):
        calib_scores["bias"] += 0.25
    if any(tok in rel_lower for tok in ("/dark", "darks/", "master_dark")):
        calib_scores["dark"] += 0.25
    if any(tok in rel_lower for tok in ("/flat", "flats/", "master_flat")):
        calib_scores["flat"] += 0.25

    if "bias" in img_type_hdr or "offset" in img_type_hdr:
        calib_scores["bias"] += 0.3
        evidence.append(f"IMAGETYP={meta.image_type_header}")
    elif "dark" in img_type_hdr:
        calib_scores["dark"] += 0.3
        evidence.append(f"IMAGETYP={meta.image_type_header}")
    elif "flat" in img_type_hdr:
        calib_scores["flat"] += 0.3
        evidence.append(f"IMAGETYP={meta.image_type_header}")
    elif "light" in img_type_hdr:
        # Low weight because real datasets (e.g. Cosmothon Calibration_frames) mislabel masters as LIGHT
        calib_scores["light"] += 0.15

    if exp is not None:
        if exp <= 0.002:
            calib_scores["bias"] += 0.35
            evidence.append(f"Ultra-short exposure ({exp}s) consistent with bias")
        elif exp <= 3.0 and ("flat" in name_lower or "multiplicative normalized" in history_text):
            calib_scores["flat"] += 0.3
            evidence.append(f"Short exposure ({exp}s) consistent with flat")
        elif exp >= 5.0 and meta.ra_deg is None and ("dark" in name_lower or obj_hdr in ("snapshot", "")):
            calib_scores["dark"] += 0.25
            evidence.append(f"Longer exposure ({exp}s) without target RA/DEC")

    if "multiplicative normalized" in history_text:
        calib_scores["flat"] += 0.35
        evidence.append("HISTORY indicates multiplicative normalization (typical of master flat)")

    if meta.ra_deg is not None and meta.dec_deg is not None and "flat" not in name_lower:
        # Note: some flats record telescope park coordinates (e.g. DEC ~ 89.85°), so check non-flat
        calib_scores["light"] += 0.45
        evidence.append(f"Sky pointing coordinates present (RA={meta.ra_deg:.3f}, DEC={meta.dec_deg:.3f})")

    if obj_hdr and obj_hdr not in ("snapshot", "bias", "dark", "flat", "test"):
        calib_scores["light"] += 0.3
        evidence.append(f"OBJECT keyword='{meta.object_name}'")

    stats = _sample_fits_stats(path) if compute_pixel_stats else None
    if stats:
        spread = stats["p99"] - stats["p01"]
        if stats["median"] > 0.1 and spread / max(abs(stats["median"]), 1e-6) < 0.8 and calib_scores["flat"] > 0.3:
            calib_scores["flat"] += 0.1
        if stats["std"] < 50 and calib_scores["bias"] > 0.3:
            calib_scores["bias"] += 0.1

    best_kind = max(calib_scores, key=lambda k: calib_scores[k])
    best_score = calib_scores[best_kind]

    if best_kind in ("bias", "dark", "flat") and best_score >= 0.5:
        if "light" in img_type_hdr:
            warnings.append(
                f"FITS IMAGETYP header states '{meta.image_type_header}', overridden by multi-signal {best_kind} evidence."
            )
        if stack_cnt > 1:
            evidence.append(f"STACKCNT={stack_cnt} (combined master frame)")
        elif "mean stacking" in history_text or "master" in name_lower:
            evidence.append("Filename/HISTORY indicates master frame")

        role_map: dict[tuple[str, bool], FrameRole] = {
            ("bias", True): "master_bias",
            ("bias", False): "raw_bias",
            ("dark", True): "master_dark",
            ("dark", False): "raw_dark",
            ("flat", True): "master_flat",
            ("flat", False): "raw_flat",
        }
        role = role_map[(best_kind, is_master_hint)]
        return FrameClassification(
            role=role,
            confidence=round(min(0.99, best_score), 2),
            evidence=evidence,
            warnings=warnings,
        )

    # 2. Distinguish light frame stages (stacked_linear vs registered vs calibrated vs raw)
    if stack_cnt > 1 or "stacked" in name_lower or (
        (meta.naxis == 3 and (meta.channels or 1) == 3) and "stacking" in history_text
    ):
        evidence.append(f"Stacked linear FITS detected (STACKCNT={stack_cnt or 'unknown'}, NAXIS={meta.naxis})")
        return FrameClassification(
            role="stacked_linear",
            confidence=0.92,
            evidence=evidence,
            warnings=warnings,
        )

    if any(tok in rel_lower for tok in ("/drizztmp/", "drizztmp/", "/process/", "process/")):
        evidence.append("Intermediate drizzle/process working directory file detected")
        return FrameClassification(role="registered_light", confidence=0.88, evidence=evidence, warnings=warnings)

    if name_lower.startswith("r_pp_") or name_lower.startswith("r_") or "register" in history_text:
        evidence.append("Registered light frame prefix/history detected")
        return FrameClassification(role="registered_light", confidence=0.85, evidence=evidence, warnings=warnings)

    if name_lower.startswith("pp_") or (
        "dark subtraction" in history_text or "flat-field" in history_text
    ):
        evidence.append("Preprocessed/calibrated light frame prefix/history detected")
        return FrameClassification(role="calibrated_light", confidence=0.85, evidence=evidence, warnings=warnings)

    if validation.naxis == 2 and (validation.bitpix in (16, 32) or validation.is_color_cfa):
        evidence.append(
            f"2D linear sensor image (BITPIX={validation.bitpix}, CFA={validation.is_color_cfa})"
        )
        return FrameClassification(role="raw_light", confidence=0.9, evidence=evidence, warnings=warnings)

    if validation.naxis == 3 and validation.channels == 3:
        evidence.append("3-channel linear FITS image without stacking metadata; treating conservatively as calibrated/linear")
        return FrameClassification(role="calibrated_light", confidence=0.7, evidence=evidence, warnings=warnings)

    return FrameClassification(
        role="unknown",
        confidence=0.3,
        evidence=evidence or ["Insufficient metadata to classify frame safely"],
        warnings=warnings,
    )


def angular_separation_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Great-circle angular distance in degrees."""
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    cos_sep = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(r1 - r2)
    cos_sep = max(-1.0, min(1.0, cos_sep))
    return math.degrees(math.acos(cos_sep))


def _stage_bucket(role: FrameRole) -> str:
    if role == "raw_light":
        return "raw"
    if role in ("calibrated_light", "registered_light"):
        return "preprocessed"
    if role == "stacked_linear":
        return "stacked"
    return "rendered"


def group_compatible_exposures(frames: list[AnalyzedFrame]) -> list[ExposureGroup]:
    """Group compatible science light frames by sensor config, channel count, processing stage, and sky pointing."""
    light_roles = {"raw_light", "calibrated_light", "registered_light", "stacked_linear", "rendered_image"}
    candidates = [f for f in frames if f.classification.role in light_roles and not f.is_duplicate]

    groups: list[ExposureGroup] = []
    for frame in candidates:
        m = frame.metadata
        fmt = frame.validation.detected_format
        ch = int(frame.validation.channels or 1)
        bucket = _stage_bucket(frame.classification.role)
        matched_group: Optional[ExposureGroup] = None

        # Dynamic pointing threshold: half the FOV if known, else 1.0 deg
        fov_deg = None
        if m.estimated_pixel_scale_arcsec and m.width and m.height:
            fov_deg = (m.estimated_pixel_scale_arcsec * max(m.width, m.height)) / 3600.0
        max_sep_deg = max(0.35, (fov_deg * 0.65) if fov_deg else 1.0)

        for grp in groups:
            if grp.source_format != fmt:
                continue
            if grp.channels != ch:
                continue
            if grp.stage_bucket != bucket:
                continue
            if (grp.instrument or "") != (m.instrument or ""):
                continue
            if (grp.width, grp.height) != (m.width, m.height):
                continue
            if (grp.bayer_pattern or "") != (m.bayer_pattern or ""):
                continue
            if (grp.filter_name or "") != (m.filter_name or ""):
                continue
            if (grp.x_binning, grp.y_binning) != (m.x_binning, m.y_binning):
                continue

            if (
                grp.mean_ra_deg is not None
                and grp.mean_dec_deg is not None
                and m.ra_deg is not None
                and m.dec_deg is not None
            ):
                sep = angular_separation_deg(grp.mean_ra_deg, grp.mean_dec_deg, m.ra_deg, m.dec_deg)
                if sep > max_sep_deg:
                    continue

            matched_group = grp
            break

        if matched_group is None:
            grp_id = f"group_{len(groups) + 1:02d}"
            grp = ExposureGroup(
                group_id=grp_id,
                source_format=fmt,
                instrument=m.instrument,
                width=m.width,
                height=m.height,
                bayer_pattern=m.bayer_pattern,
                filter_name=m.filter_name,
                x_binning=m.x_binning,
                y_binning=m.y_binning,
                mean_ra_deg=m.ra_deg,
                mean_dec_deg=m.dec_deg,
                channels=ch,
                stage_bucket=bucket,
                frame_ids=[frame.file_id],
            )
            groups.append(grp)
            frame.group_id = grp_id
        else:
            n = len(matched_group.frame_ids)
            if (
                matched_group.mean_ra_deg is not None
                and matched_group.mean_dec_deg is not None
                and m.ra_deg is not None
                and m.dec_deg is not None
            ):
                matched_group.mean_ra_deg = (matched_group.mean_ra_deg * n + m.ra_deg) / (n + 1)
                matched_group.mean_dec_deg = (matched_group.mean_dec_deg * n + m.dec_deg) / (n + 1)
            matched_group.frame_ids.append(frame.file_id)
            frame.group_id = matched_group.group_id

    return groups
