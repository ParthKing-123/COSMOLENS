"""Project analysis service linking database files to ingestion, calibration, and routing."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from PIL import Image
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.ingestion.file_validator import ValidationResult
from app.ingestion.frame_classifier import AnalyzedFrame, FrameClassification
from app.ingestion.input_router import route_project_inputs
from app.ingestion.metadata_extractor import ExtractedMetadata
from app.models.entities import Artifact, Project, ProjectFile
from app.processing.rendered_pipeline import load_rendered_rgb
from app.processing.stretching import linear_to_display_rgb


def db_files_to_analyzed_frames(files: list[ProjectFile]) -> list[AnalyzedFrame]:
    analyzed: list[AnalyzedFrame] = []
    for pf in files:
        meta_d = json.loads(pf.metadata_json) if pf.metadata_json else {}
        warns = json.loads(pf.warnings_json) if pf.warnings_json else []
        val = ValidationResult(
            valid=pf.valid,
            detected_format=pf.detected_format,  # type: ignore[arg-type]
            sha256=pf.sha256,
            file_size_bytes=pf.file_size_bytes,
            width=pf.width,
            height=pf.height,
            channels=pf.channels,
            naxis=pf.naxis,
            bitpix=pf.bitpix,
            is_color_cfa=pf.is_color_cfa,
            is_linear=pf.detected_format in ("fits", "raw"),
            warnings=warns,
            error=pf.error,
        )
        meta = ExtractedMetadata(
            source_format=pf.detected_format,
            object_name=meta_d.get("object_name"),
            instrument=meta_d.get("instrument"),
            telescope=meta_d.get("telescope"),
            exposure_seconds=meta_d.get("exposure_seconds"),
            sensor_temp_c=meta_d.get("sensor_temp_c"),
            gain=meta_d.get("gain"),
            offset=meta_d.get("offset"),
            x_binning=meta_d.get("x_binning"),
            y_binning=meta_d.get("y_binning"),
            pixel_size_um=meta_d.get("pixel_size_um"),
            focal_length_mm=meta_d.get("focal_length_mm"),
            bayer_pattern=meta_d.get("bayer_pattern"),
            filter_name=meta_d.get("filter_name"),
            naxis=pf.naxis,
            width=pf.width,
            height=pf.height,
            channels=pf.channels,
            bitpix=pf.bitpix,
            date_obs=meta_d.get("date_obs"),
            ra_deg=meta_d.get("ra_deg"),
            dec_deg=meta_d.get("dec_deg"),
            stack_count=meta_d.get("stack_count"),
            has_wcs=bool(meta_d.get("has_wcs", False)),
            iso=meta_d.get("iso"),
            f_number=meta_d.get("f_number"),
            history=meta_d.get("history", []),
        )
        cls = FrameClassification(
            role=pf.classified_role,  # type: ignore[arg-type]
            confidence=pf.confidence,
            evidence=meta_d.get("classification_evidence", []),
            warnings=[],
        )
        analyzed.append(
            AnalyzedFrame(
                file_id=pf.id,
                path=Path(pf.stored_path),
                relative_path=pf.relative_path,
                validation=val,
                metadata=meta,
                classification=cls,
                is_duplicate=pf.is_duplicate,
                group_id=pf.group_id,
            )
        )
    return analyzed


def _ensure_preview_artifact(
    db: Session,
    project: Project,
    ref_frame: AnalyzedFrame,
    settings: Settings,
) -> Optional[str]:
    existing = (
        db.query(Artifact)
        .filter(Artifact.project_id == project.id, Artifact.kind == "analysis_preview")
        .first()
    )
    if existing and Path(existing.file_path).exists():
        return existing.id

    out_dir = settings.outputs_dir / project.id / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_path = out_dir / "preview.png"

    try:
        if ref_frame.validation.detected_format == "fits":
            from astropy.io import fits

            with fits.open(ref_frame.path, memmap=False) as hdul:
                for hdu in hdul:
                    if hdu.data is not None and hdu.data.ndim >= 2:
                        arr = hdu.data
                        # Downsample huge frames cleanly for analysis preview
                        sl = arr[..., ::2, ::2] if arr.ndim == 3 else arr[::2, ::2]
                        rgb = linear_to_display_rgb(sl)
                        Image.fromarray(rgb, mode="RGB").save(preview_path, format="PNG")
                        break
        elif ref_frame.validation.detected_format in ("jpeg", "png"):
            rgb = load_rendered_rgb(ref_frame.path)
            img = Image.fromarray(rgb, mode="RGB")
            img.thumbnail((1024, 1024))
            img.save(preview_path, format="PNG")
        else:
            return None

        if not preview_path.exists():
            return None

        art = Artifact(
            project_id=project.id,
            kind="analysis_preview",
            filename=preview_path.name,
            file_path=str(preview_path.resolve()),
            mime_type="image/png",
            size_bytes=preview_path.stat().st_size,
        )
        db.add(art)
        db.commit()
        db.refresh(art)
        return art.id
    except Exception:
        return None


def analyze_project(
    db: Session,
    project: Project,
    *,
    selected_group_id: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    cfg = settings or get_settings()
    files = db.query(ProjectFile).filter(ProjectFile.project_id == project.id).all()
    analyzed = db_files_to_analyzed_frames(files)
    routing = route_project_inputs(analyzed, selected_group_id=selected_group_id)

    # Persist group assignments
    group_by_file = {f.file_id: f.group_id for f in analyzed}
    for pf in files:
        if pf.id in group_by_file:
            pf.group_id = group_by_file[pf.id]

    light_roles = {"raw_light", "calibrated_light", "registered_light", "stacked_linear", "rendered_image"}
    calib_roles = {"raw_dark", "raw_flat", "raw_bias", "master_dark", "master_flat", "master_bias"}

    valid_lights = [f for f in analyzed if f.validation.valid and f.classification.role in light_roles and not f.is_duplicate]
    valid_calibs = [f for f in analyzed if f.validation.valid and f.classification.role in calib_roles]

    preview_ids: list[str] = []
    if routing.selected_group and routing.selected_group.frame_ids:
        ref = next((f for f in analyzed if f.file_id == routing.selected_group.frame_ids[0]), None)
        if ref is not None:
            pid = _ensure_preview_artifact(db, project, ref, cfg)
            if pid:
                preview_ids.append(pid)

    ref_meta = valid_lights[0].metadata if valid_lights else None
    total_input_bytes = sum(f.file_size_bytes for f in files)
    # 32-bit RGB Siril intermediates expand 16-bit mono CFA ~6x-12x temporarily
    est_storage_mb = round((total_input_bytes / (1024 * 1024)) * (10.0 if len(valid_lights) > 1 else 2.5), 1)

    cal_summary = None
    if routing.calibration is not None:
        c = routing.calibration
        cal_summary = {
            "readiness": c.readiness,
            "methodology": c.methodology,
            "dark": asdict(c.dark_match),
            "flat": asdict(c.flat_match),
            "bias": asdict(c.bias_match),
            "apply_dark": c.apply_dark,
            "apply_flat": c.apply_flat,
            "apply_bias_to_lights": c.apply_bias_to_lights,
            "warnings": c.warnings,
        }

    estimated_target = (
        project.target_hint
        or (ref_meta.object_name if ref_meta and ref_meta.object_name not in ("Snapshot", "") else None)
        or "Unknown"
    )

    result = {
        "project_id": project.id,
        "detected_input_format": ref_meta.source_format if ref_meta else "unknown",
        "file_inventory": {
            "total_uploaded": len(files),
            "valid_files": len([f for f in files if f.valid]),
            "invalid_files": len([f for f in files if not f.valid]),
            "duplicate_files": len([f for f in files if f.is_duplicate]),
            "light_frame_count": len(valid_lights),
            "calibration_frame_count": len(valid_calibs),
            "total_size_mb": round(total_input_bytes / (1024 * 1024), 2),
        },
        "file_classification": [
            {
                "file_id": f.file_id,
                "relative_path": f.relative_path,
                "role": f.classification.role,
                "confidence": f.classification.confidence,
                "evidence": f.classification.evidence,
                "group_id": f.group_id,
                "is_duplicate": f.is_duplicate,
                "valid": f.validation.valid,
                "error": f.validation.error,
            }
            for f in analyzed
        ],
        "camera_and_acquisition_groups": [asdict(g) for g in routing.all_groups],
        "selected_group_id": routing.selected_group.group_id if routing.selected_group else None,
        "calibration_matches": cal_summary,
        "readiness": routing.readiness,
        "selected_processing_route": routing.route,
        "route_reasoning": routing.reasoning,
        "estimated_target_name": estimated_target,
        "detected_camera": ref_meta.instrument if ref_meta else None,
        "image_resolution": (
            f"{ref_meta.width} x {ref_meta.height}" if (ref_meta and ref_meta.width and ref_meta.height) else None
        ),
        "compatibility_warnings": list(dict.fromkeys(routing.warnings)),
        "estimated_intermediate_storage_mb": est_storage_mb,
        "requires_user_selection": routing.requires_user_selection,
        "preview_artifact_ids": preview_ids,
    }

    project.analysis_json = json.dumps(result)
    project.status = "analyzed"
    db.commit()
    return result
