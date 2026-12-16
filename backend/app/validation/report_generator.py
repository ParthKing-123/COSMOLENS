"""Processing and scientific validation report generator."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def generate_processing_report(
    *,
    project_name: str,
    project_id: str,
    job_id: str,
    input_format: str,
    uploaded_exposures: int,
    accepted_exposures: int,
    rejected_exposures: int,
    rejection_reasons: list[str],
    camera_metadata: dict[str, Any],
    calibration_frames_used: dict[str, Any],
    calibration_warnings: list[str],
    processing_route: str,
    plate_solving: dict[str, Any],
    identified_objects: dict[str, Any],
    image_characterization: dict[str, Any],
    adaptive_plan: dict[str, Any],
    algorithms_used: list[str],
    model_used: dict[str, Any],
    restoration_strength: Optional[float],
    before_after_metrics: Optional[dict[str, Any]],
    validation_outcome: dict[str, Any],
    skipped_operations: list[str],
    rollback_events: list[str],
    final_output_dimensions: list[int],
    warnings: list[str],
    output_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Assemble an honest, beginner-friendly + expandable technical JSON processing report."""
    limitations = [
        "Metric-based quality validation assesses and reduces hallucination risk, but does not prove complete absence of subtle artifacts.",
        "Thresholds in the adaptive decision engine and quality gate are provisional experimental defaults.",
    ]
    if input_format in ("jpeg", "png"):
        limitations.append(
            "Input is a rendered display image (JPEG/PNG); raw sensor calibration and calibrated astronomical photometry are not available."
        )
    if not plate_solving.get("solved"):
        limitations.append(
            "No verified WCS astrometric solution was obtained; celestial object identity remains unverified by plate solving."
        )

    # Honest beginner summary built strictly from measured facts (never fabricated percentages)
    summary_parts = [
        f"Processed {accepted_exposures} of {uploaded_exposures} uploaded exposure(s) via {processing_route}."
    ]
    if identified_objects.get("primary_target"):
        summary_parts.append(
            f"Identified field target: {identified_objects['primary_target']} ({identified_objects.get('primary_type') or 'celestial object'})."
        )
    if validation_outcome.get("rolled_back"):
        summary_parts.append("AI/classical restoration was rolled back to preserve original structures.")
    elif before_after_metrics and before_after_metrics.get("background_rms_change_pct") is not None:
        summary_parts.append(
            f"Measured sky background RMS change: {before_after_metrics['background_rms_change_pct']}%."
        )

    report = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_id": project_id,
        "project_name": project_name,
        "job_id": job_id,
        "beginner_summary": " ".join(summary_parts),
        "input_format": input_format,
        "exposure_counts": {
            "uploaded": uploaded_exposures,
            "accepted": accepted_exposures,
            "rejected": rejected_exposures,
            "rejection_reasons": rejection_reasons,
        },
        "camera_and_acquisition": camera_metadata,
        "calibration": {
            "frames_used": calibration_frames_used,
            "warnings": calibration_warnings,
        },
        "processing_route": processing_route,
        "plate_solving": plate_solving,
        "identified_objects": identified_objects,
        "image_characterization": image_characterization,
        "adaptive_plan": adaptive_plan,
        "algorithms_used": algorithms_used,
        "model_used": model_used,
        "restoration_strength": restoration_strength,
        "before_after_metrics": before_after_metrics if before_after_metrics is not None else "unavailable",
        "validation_outcome": validation_outcome,
        "skipped_operations": skipped_operations,
        "rollback_events": rollback_events,
        "final_output_dimensions": final_output_dimensions,
        "warnings": list(dict.fromkeys(warnings)),
        "scientific_limitations": limitations,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
