"""Unified 9-stage scientific & AI astrophotography processing pipeline."""

from __future__ import annotations

import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from astropy.io import fits
from PIL import Image

from app.ai.inference import CustomUNetInferenceEngine
from app.ai.model_registry import ModelRegistry
from app.calibration.calibration_plan import build_calibration_plan
from app.config import Settings, get_settings
from app.ingestion.frame_classifier import AnalyzedFrame
from app.ingestion.input_router import RoutingDecision, route_project_inputs
from app.integrations.astrometry_adapter import AstrometryAdapter, PlateSolveResult
from app.integrations.graxpert_adapter import GraXpertAdapter
from app.integrations.simbad_adapter import SimbadAdapter, SimbadIdentificationResult
from app.integrations.siril_adapter import SirilAdapter
from app.intelligence.decision_engine import AdaptiveProcessingPlan, build_adaptive_plan
from app.intelligence.image_analyzer import analyze_image
from app.processing.background import extract_background_classical
from app.processing.rendered_pipeline import (
    enhance_rendered_image,
    estimate_sky_and_foreground_masks,
    prepare_rendered_base,
)
from app.processing.stretching import (
    linear_to_display_rgb,
    save_display_exports,
    save_linear_fits_with_provenance,
)
from app.validation.quality_gate import run_quality_gated_restoration
from app.validation.report_generator import generate_processing_report


class JobCancelledError(Exception):
    """Raised when a user cancels an active processing job."""


@dataclass
class PipelineOutput:
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    identified_target: Optional[str] = None
    warnings: list[str] = field(default_factory=list)


def _archive_processed_outputs(
    cfg: Settings,
    project_name: str,
    job_id: str,
    artifacts: list[dict[str, Any]],
    warnings: list[str],
) -> Optional[Path]:
    """Copy final processed images (PNG, JPEG, TIFF, FITS) and report to Dataset/processed images."""
    try:
        dest_root = cfg.resolved_processed_images_dir()
        dest_root.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", (project_name or "project").strip()).strip("._-")
        if not safe_name:
            safe_name = "project"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir = dest_root / f"{stamp}_{safe_name[:40]}_{job_id[:8]}"
        run_dir.mkdir(parents=True, exist_ok=True)
        for art in artifacts:
            src = Path(art["file_path"])
            if src.exists() and src.is_file():
                shutil.copy2(src, run_dir / src.name)
        return run_dir
    except Exception as exc:
        warnings.append(f"Could not archive outputs to processed images folder: {exc}")
        return None


def _classical_linear_denoise(image_chw: np.ndarray, strength: float, protect_mask: Optional[np.ndarray]) -> np.ndarray:
    """
    Conservative 32-bit float masked denoising on linear data.
    Never quantizes to 8-bit or clips bright stars/nebula cores; preserves protected structures untouched.
    """
    arr = np.asarray(image_chw, dtype=np.float32)
    is_2d = arr.ndim == 2
    if is_2d:
        arr = arr[np.newaxis, ...]

    c, h, w = arr.shape
    sample = arr[:, ::4, ::4]
    finite = sample[np.isfinite(sample)]
    offset = float(np.median(finite)) if finite.size else 0.0
    mad = max(float(np.median(np.abs(finite - offset))) * 1.4826, 1e-6) if finite.size else 1e-6

    clean = np.where(np.isfinite(arr), arr, offset)

    # Scale relative to sky noise MAD so bilateral sigmaColor targets background noise without clipping peaks
    sigma_color = max(2.0 * mad * (0.5 + float(strength)), 1e-5)
    sigma_space = 2.5

    # Feather protection mask so stars & bright object structures stay completely untouched (alpha=0)
    if protect_mask is not None:
        base_alpha = np.where(protect_mask, 0.0, float(np.clip(strength, 0.0, 0.85))).astype(np.float32)
        alpha_map = cv2.GaussianBlur(base_alpha, (0, 0), sigmaX=2.0)
        # Guarantee zero alteration on strict protected pixels
        alpha_map = np.where(protect_mask, 0.0, alpha_map)
    else:
        alpha_map = np.full((h, w), float(np.clip(strength, 0.0, 0.85)), dtype=np.float32)

    denoised_planes = []
    for ch in range(c):
        plane = clean[ch]
        # Suppress bright peaks above background + 15*MAD before bilateral filtering to avoid halo bleed
        bg_cap = offset + 15.0 * mad
        clamped_for_bg = np.minimum(plane, bg_cap).astype(np.float32)
        den_bg = cv2.bilateralFilter(
            clamped_for_bg,
            d=7,
            sigmaColor=float(sigma_color),
            sigmaSpace=sigma_space,
        )
        # Protect bright features strictly by dropping alpha smoothly where signal exceeds sky + 6*MAD
        sky_weight = np.clip(1.0 - (plane - (offset + 4.0 * mad)) / (4.0 * mad), 0.0, 1.0).astype(np.float32)
        eff_alpha = alpha_map * sky_weight
        denoised_planes.append((1.0 - eff_alpha) * plane + eff_alpha * den_bg)

    out = np.stack(denoised_planes, axis=0)
    return out[0] if is_2d else out


def _read_fits_array(path: Path) -> tuple[np.ndarray, Any]:
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim >= 2:
                arr = np.asarray(hdu.data, dtype=np.float32)
                return arr, hdu.header.copy()
    raise ValueError(f"No image HDU found in {path}")


def _fits_to_preview_png(fits_path: Path, out_png: Path) -> Path:
    arr, _ = _read_fits_array(fits_path)
    if arr.ndim == 2:
        # Quick 2x2 Bayer or mono preview without modifying raw FITS
        rgb = linear_to_display_rgb(arr)
    else:
        rgb = linear_to_display_rgb(arr)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(out_png, format="PNG")
    return out_png


def execute_processing_pipeline(
    *,
    project_id: str,
    project_name: str,
    job_id: str,
    frames: list[AnalyzedFrame],
    target_hint: Optional[str],
    job_config: dict[str, Any],
    settings: Optional[Settings] = None,
    stage_cb: Optional[Callable[[str, str, Optional[int], Optional[int], Optional[float]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> PipelineOutput:
    """
    Execute the complete adaptive astrophotography pipeline for a project.
    stage_cb(stage_name, message, completed_frames, total_frames, progress)
    """
    cfg = settings or get_settings()
    siril = SirilAdapter(cfg)
    graxpert = GraXpertAdapter(cfg)
    astrometry = AstrometryAdapter(cfg)
    simbad = SimbadAdapter(cfg)
    custom_engine = CustomUNetInferenceEngine(cfg)
    registry = ModelRegistry(cfg)

    workspace = cfg.workspaces_dir / project_id / job_id
    output_dir = cfg.outputs_dir / project_id / job_id
    report_path = cfg.reports_dir / f"{project_id}_{job_id}_report.json"
    workspace.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    job_deadline = time.monotonic() + max(60, int(cfg.job_timeout_seconds))

    def check_cancel() -> None:
        if cancel_check and cancel_check():
            siril.cancel_process(job_id)
            graxpert.cancel_process(job_id)
            raise JobCancelledError("Job cancelled by user.")
        if time.monotonic() > job_deadline:
            siril.cancel_process(job_id)
            graxpert.cancel_process(job_id)
            raise TimeoutError(
                f"Processing exceeded the {cfg.job_timeout_seconds}s maximum job timeout."
            )

    def remaining_seconds(reserve_seconds: int = 30) -> int:
        return int(job_deadline - time.monotonic() - reserve_seconds)

    def report_stage(
        stage: str,
        msg: str,
        completed: Optional[int] = None,
        total: Optional[int] = None,
        progress: Optional[float] = None,
    ) -> None:
        check_cancel()
        if stage_cb:
            stage_cb(stage, msg, completed, total, progress)

    decisions: list[dict[str, Any]] = []
    skipped_operations: list[str] = []
    rollback_events: list[str] = []
    algorithms_used: list[str] = []
    artifacts: list[dict[str, Any]] = []

    def add_artifact(kind: str, path: Path, mime: str, meta: Optional[dict] = None) -> None:
        if path.exists():
            artifacts.append(
                {
                    "kind": kind,
                    "filename": path.name,
                    "file_path": str(path.resolve()),
                    "mime_type": mime,
                    "size_bytes": path.stat().st_size,
                    "metadata": meta or {},
                }
            )

    # Stage 1: Analysing files & routing
    report_stage("analysing_files", "Inspecting file formats, metadata, and exposure compatibility")
    selected_group_id = job_config.get("selected_group_id")
    routing: RoutingDecision = route_project_inputs(frames, selected_group_id=selected_group_id)
    all_warnings = list(routing.warnings)

    if routing.selected_group is None:
        raise ValueError("No compatible science exposures or images available to process.")

    group_frames = [f for f in frames if f.file_id in routing.selected_group.frame_ids]
    rejected_count = len([f for f in frames if not f.validation.valid or f.is_duplicate])
    rejection_reasons = [
        f"{f.relative_path}: {f.validation.error or 'exact duplicate exposure'}"
        for f in frames
        if not f.validation.valid or f.is_duplicate
    ]
    total_group_frames = len(group_frames)
    ref_frame = group_frames[0]

    decisions.append(
        {
            "stage": "routing",
            "route": routing.route,
            "reasoning": routing.reasoning,
            "selected_group": routing.selected_group.group_id,
            "frame_count": total_group_frames,
        }
    )

    pref_mode = str(job_config.get("processing_preference", "auto"))
    requested_denoise = str(job_config.get("denoising_model", "auto"))
    plate_solving_enabled = str(job_config.get("plate_solving", "enabled")).lower() != "disabled"
    plate_solving_consent = bool(job_config.get("plate_solving_consent", False))
    preserve_linear_fits = bool(job_config.get("preserve_linear_fits", True))
    export_tiff = bool(job_config.get("export_tiff", False))

    # Branch 1: Rendered JPEG / PNG pipeline (Routes E & F)
    if routing.route in ("route_e_single_rendered", "route_f_multi_rendered"):
        skipped_operations.extend(["sensor_calibration", "fits_star_stacking"])
        report_stage("matching_calibration", "Skipped sensor calibration for rendered display image")
        report_stage("calibrating", "Skipped calibration (rendered JPEG/PNG)")
        if total_group_frames == 1:
            report_stage("aligning_and_stacking", "Skipped stacking (single image)")
        else:
            report_stage(
                "aligning_and_stacking",
                f"Conservatively aligning {total_group_frames} rendered images",
                0,
                total_group_frames,
            )

        work_rgb, base_rgb, base_warns, base_ops = prepare_rendered_base(
            [f.path for f in group_frames],
            max_dim=cfg.max_rendered_dim,
        )
        all_warnings.extend(base_warns)
        if cfg.max_rendered_dim > 0 and max(ref_frame.metadata.width or 0, ref_frame.metadata.height or 0) > cfg.max_rendered_dim:
            all_warnings.append(
                f"Working resolution capped at {cfg.max_rendered_dim}px (MAX_RENDERED_DIM) to fit server RAM limits."
            )
        orig_preview_path = output_dir / "original_preview.png"
        Image.fromarray(base_rgb, mode="RGB").save(orig_preview_path, format="PNG")
        add_artifact("original_preview", orig_preview_path, "image/png")

        # Optional plate solving on rendered image only when stars exist & consented
        report_stage("identifying_objects", "Checking stellar field and plate-solving eligibility")
        chars_init, masks_init = analyze_image(work_rgb, is_linear=False)
        sky_mask_r, fg_mask_r = estimate_sky_and_foreground_masks(work_rgb)
        ps_result = PlateSolveResult(solved=False, source="skipped")
        simbad_result = SimbadIdentificationResult(identified=False)
        if chars_init.star_count >= 12 and plate_solving_enabled:
            ps_result = astrometry.solve(
                image_array=np.transpose(work_rgb, (2, 0, 1)).astype(np.float32),
                meta=ref_frame.metadata,
                width=chars_init.width,
                height=chars_init.height,
                user_consent=plate_solving_consent,
                enable_online=plate_solving_enabled,
            )
            all_warnings.extend(ps_result.warnings)
            if ps_result.solved and ps_result.ra_deg is not None and ps_result.dec_deg is not None:
                simbad_result = simbad.identify_field(
                    ps_result.ra_deg,
                    ps_result.dec_deg,
                    ps_result.field_radius_deg or 1.0,
                    target_hint=target_hint,
                )
        else:
            skipped_operations.append("plate_solving_insufficient_stars_or_disabled")

        report_stage("characterising_image", "Analysing noise, gradients, sky and foreground masks")
        plan: AdaptiveProcessingPlan = build_adaptive_plan(
            chars_init,
            processing_preference=pref_mode,
            graxpert_available=False,
            custom_model_validated=False,
            requested_denoising_model=requested_denoise,
            object_type=simbad_result.primary_type,
            target_name=simbad_result.primary_target or target_hint,
            advanced_denoise_strength=job_config.get("denoising_strength"),
            advanced_bg_strength=job_config.get("background_strength"),
        )
        decisions.append({"stage": "adaptive_plan", **plan.to_dict()})

        report_stage("applying_restoration", "Applying masked rendered-domain restoration")
        baseline_rgb_f = work_rgb.astype(np.float32)
        last_ops: list[str] = []

        def _rendered_restore(strength: float) -> tuple[np.ndarray, str]:
            nonlocal last_ops
            ratio = min(1.0, strength / max(plan.denoising_strength, 0.01)) if plan.denoising_strength > 0 else 1.0
            r_res = enhance_rendered_image(
                work_rgb,
                base_rgb=base_rgb,
                denoise_strength=strength,
                background_strength=plan.background_strength * ratio,
                sky_mask=sky_mask_r,
                foreground_mask=fg_mask_r,
                base_warnings=base_warns,
                base_operations=base_ops,
            )
            last_ops = r_res.operations
            return r_res.restored_rgb.astype(np.float32), "rendered_sky_glow_and_protected_denoise"

        report_stage("validating_details", "Evaluating star retention and foreground integrity")
        gate = run_quality_gated_restoration(
            baseline_rgb_f,
            _rendered_restore,
            initial_strength=plan.denoising_strength,
            protect_mask=masks_init.combined_protect_mask,
            sky_mask=sky_mask_r,
            is_linear=False,
            max_retries=cfg.quality_gate_max_retries,
            deadline_monotonic=job_deadline,
        )
        all_warnings.extend(gate.warnings)
        if gate.rolled_back:
            rollback_events.append("Rolled back rendered restoration to original image after quality gate rejection.")
        algorithms_used.extend(last_ops or ["EXIF normalization", "Masked sky/foreground segmentation", gate.selected_method])

        report_stage("preparing_final_image", "Saving rendered PNG/JPEG outputs and report")
        final_u8 = np.clip(np.round(gate.output_array), 0, 255).astype(np.uint8)
        exports = save_display_exports(final_u8, output_dir, "cosmolens_final", save_tiff_16=export_tiff)
        if "png" in exports:
            add_artifact("final_png", exports["png"], "image/png")
        if "jpeg" in exports:
            add_artifact("final_jpeg", exports["jpeg"], "image/jpeg")
        if "tiff" in exports:
            add_artifact("final_tiff", exports["tiff"], "image/tiff")

        report = generate_processing_report(
            project_name=project_name,
            project_id=project_id,
            job_id=job_id,
            input_format=ref_frame.validation.detected_format,
            uploaded_exposures=len(frames),
            accepted_exposures=total_group_frames,
            rejected_exposures=rejected_count,
            rejection_reasons=rejection_reasons,
            camera_metadata={
                "instrument": ref_frame.metadata.instrument,
                "exposure_seconds": ref_frame.metadata.exposure_seconds,
                "iso": ref_frame.metadata.iso,
                "focal_length_mm": ref_frame.metadata.focal_length_mm,
            },
            calibration_frames_used={"applied": False, "reason": "Rendered JPEG/PNG input"},
            calibration_warnings=[],
            processing_route=routing.route,
            plate_solving={
                "solved": ps_result.solved,
                "source": ps_result.source,
                "ra_deg": ps_result.ra_deg,
                "dec_deg": ps_result.dec_deg,
                "pixel_scale_arcsec": ps_result.pixel_scale_arcsec,
            },
            identified_objects=simbad_result.to_dict(),
            image_characterization=chars_init.to_dict(),
            adaptive_plan=plan.to_dict(),
            algorithms_used=algorithms_used,
            model_used={"name": "opencv-sky-restoration", "version": cv2.__version__, "type": "classical"},
            restoration_strength=gate.selected_strength,
            before_after_metrics=gate.final_metrics.to_dict(),
            validation_outcome={
                "accepted": gate.accepted,
                "rolled_back": gate.rolled_back,
                "attempts": gate.attempts,
                "verdict_history": gate.verdict_history,
            },
            skipped_operations=skipped_operations,
            rollback_events=rollback_events,
            final_output_dimensions=[final_u8.shape[1], final_u8.shape[0], final_u8.shape[2]],
            warnings=all_warnings,
            output_path=report_path,
        )
        add_artifact("report_json", report_path, "application/json")
        _archive_processed_outputs(cfg, project_name, job_id, artifacts, all_warnings)
        return PipelineOutput(
            artifacts=artifacts,
            report=report,
            decisions=decisions,
            identified_target=simbad_result.primary_target or target_hint,
            warnings=all_warnings,
        )

    # Branch 2: Scientific Linear FITS / RAW Pipeline (Routes A, B, C, D, G)
    # Generate representative original exposure preview cleanly
    orig_preview_path = output_dir / "original_preview.png"
    if ref_frame.validation.detected_format == "fits":
        _fits_to_preview_png(ref_frame.path, orig_preview_path)
        add_artifact("original_preview", orig_preview_path, "image/png")

    report_stage("matching_calibration", "Evaluating dark, flat, and bias compatibility")
    calib_used_summary: dict[str, Any] = {"applied": False}
    calib_warnings: list[str] = []

    if routing.route == "route_d_precalibrated_or_stacked_linear":
        skipped_operations.extend(["sensor_calibration", "star_registration", "exposure_stacking"])
        report_stage("calibrating", "Skipped sensor calibration (already calibrated/stacked)")
        report_stage("aligning_and_stacking", "Skipped stacking (already stacked linear image)")
        pre_ai_fits = workspace / "pre_ai_linear.fit"
        shutil.copy2(ref_frame.path, pre_ai_fits)
        algorithms_used.append("Direct linear FITS ingestion")
    else:
        if not siril.detect_installation():
            raise RuntimeError("Siril CLI is required for scientific FITS calibration/stacking but is not installed.")
        assert routing.calibration is not None
        frame_paths = {f.file_id: f.path for f in frames}
        cal_plan = build_calibration_plan(routing.calibration, frame_paths)
        calib_warnings.extend(cal_plan.warnings)
        calib_used_summary = {
            "applied": cal_plan.use_dark or cal_plan.use_flat or cal_plan.use_bias_on_lights,
            "methodology": cal_plan.methodology,
            "master_dark": cal_plan.master_dark_path.name if cal_plan.master_dark_path else None,
            "master_flat": cal_plan.master_flat_path.name if cal_plan.master_flat_path else None,
            "master_bias": cal_plan.master_bias_path.name if cal_plan.master_bias_path else None,
            "raw_dark_count": len(cal_plan.raw_dark_paths),
            "raw_flat_count": len(cal_plan.raw_flat_paths),
            "raw_bias_count": len(cal_plan.raw_bias_paths),
        }

        is_cfa = bool(ref_frame.validation.is_color_cfa or ref_frame.metadata.bayer_pattern)
        already_debayered = (ref_frame.validation.channels or 1) == 3

        if total_group_frames == 1:
            report_stage("calibrating", "Calibrating single linear exposure via Siril", 0, 1)
            s_res = siril.calibrate_single(
                workspace,
                ref_frame.path,
                cal_plan,
                is_cfa=is_cfa,
                job_id=job_id,
                timeout_seconds=max(30, min(cfg.siril_timeout_seconds, remaining_seconds(45))),
            )
            if not s_res.success or not s_res.output_fits:
                raise RuntimeError(f"Siril single-frame calibration failed: {s_res.error}")
            pre_ai_fits = s_res.output_fits
            skipped_operations.append("multi_frame_registration_and_stacking")
            report_stage("aligning_and_stacking", "Skipped multi-frame stacking (single exposure)")
            algorithms_used.append("Siril single-frame calibration")
        else:
            report_stage(
                "calibrating",
                f"Calibrating {total_group_frames} exposures via Siril",
                0,
                total_group_frames,
            )
            report_stage(
                "aligning_and_stacking",
                f"Registering and stacking {total_group_frames} exposures via Siril",
                0,
                total_group_frames,
            )
            s_res = siril.run_full_stack_pipeline(
                workspace,
                [f.path for f in group_frames],
                cal_plan,
                is_cfa=is_cfa,
                already_debayered=already_debayered,
                job_id=job_id,
                timeout_seconds=max(30, min(cfg.siril_timeout_seconds, remaining_seconds(45))),
            )
            all_warnings.extend(s_res.warnings)
            if not s_res.success or not s_res.output_fits:
                raise RuntimeError(f"Siril stacking pipeline failed: {s_res.error}")
            pre_ai_fits = s_res.output_fits
            algorithms_used.append(
                f"Siril 1.4+ calibration, star registration, and stacking ({total_group_frames} frames)"
            )
            for rej_map in s_res.rejection_map_paths:
                add_artifact("rejection_map", rej_map, "application/fits")

    # Preserve pre-AI stacked linear FITS & preview
    pre_ai_saved_fits = output_dir / "cosmolens_pre_ai_linear.fits"
    shutil.copy2(pre_ai_fits, pre_ai_saved_fits)
    add_artifact("pre_ai_stack_fits", pre_ai_saved_fits, "application/fits")

    pre_ai_preview = output_dir / "pre_ai_stack_preview.png"
    _fits_to_preview_png(pre_ai_saved_fits, pre_ai_preview)
    add_artifact("pre_ai_stack_preview", pre_ai_preview, "image/png")

    pre_ai_arr, ref_hdr = _read_fits_array(pre_ai_saved_fits)

    # Stage 5: Plate solving & SIMBAD identification
    report_stage("identifying_objects", "Checking WCS and identifying field objects")
    h_img, w_img = pre_ai_arr.shape[-2], pre_ai_arr.shape[-1]
    ps_result = astrometry.solve(
        fits_path=pre_ai_saved_fits,
        image_array=pre_ai_arr,
        meta=ref_frame.metadata,
        width=w_img,
        height=h_img,
        user_consent=plate_solving_consent,
        enable_online=plate_solving_enabled,
    )
    all_warnings.extend(ps_result.warnings)
    if ps_result.error:
        all_warnings.append(ps_result.error)

    simbad_result = SimbadIdentificationResult(identified=False)
    if ps_result.solved and ps_result.ra_deg is not None and ps_result.dec_deg is not None:
        simbad_result = simbad.identify_field(
            ps_result.ra_deg,
            ps_result.dec_deg,
            ps_result.field_radius_deg or 0.75,
            target_hint=target_hint,
        )
        all_warnings.extend(simbad_result.warnings)
    elif ref_frame.metadata.ra_deg is not None and ref_frame.metadata.dec_deg is not None:
        # Unverified pointing-hint lookup only; explicitly flagged as unverified by WCS
        simbad_result = simbad.identify_field(
            ref_frame.metadata.ra_deg,
            ref_frame.metadata.dec_deg,
            0.75,
            target_hint=target_hint,
        )
        if simbad_result.identified:
            simbad_result.warnings.append(
                "SIMBAD candidate lookup used telescope header pointing hint rather than a solved WCS."
            )
        all_warnings.extend(simbad_result.warnings)

    # Stage 6: Image characterization & Adaptive Decision Engine
    report_stage("characterising_image", "Characterising background, noise, stars, and extended structures")
    chars, masks = analyze_image(
        pre_ai_arr,
        is_linear=True,
        plate_solving_confidence=ps_result.confidence,
    )
    gx_caps = graxpert.check_model_availability()
    custom_ready, _ = registry.is_ready_for_inference()

    plan = build_adaptive_plan(
        chars,
        processing_preference=pref_mode,
        graxpert_available=gx_caps["available"],
        custom_model_validated=custom_ready,
        requested_denoising_model=requested_denoise,
        object_type=simbad_result.primary_type,
        target_name=simbad_result.primary_target or target_hint,
        advanced_denoise_strength=job_config.get("denoising_strength"),
        advanced_bg_strength=job_config.get("background_strength"),
    )
    all_warnings.extend(plan.warnings)
    decisions.append({"stage": "adaptive_plan", **plan.to_dict()})

    # Stage 7: Background extraction + AI / classical denoising
    report_stage("applying_restoration", f"Running {plan.background_method} & {plan.denoising_model}")
    working_arr = pre_ai_arr.copy()
    working_fits_for_gx = pre_ai_saved_fits

    if plan.background_method == "graxpert":
        bg_budget = min(cfg.graxpert_timeout_seconds, remaining_seconds(90), 120)
        if bg_budget >= 30:
            gx_bg = graxpert.extract_background(
                working_fits_for_gx,
                workspace / "gx_bg_corrected",
                smoothing=plan.background_smoothing,
                job_id=job_id,
                timeout_seconds=bg_budget,
            )
            if gx_bg.success and gx_bg.output_fits:
                working_arr, _ = _read_fits_array(gx_bg.output_fits)
                working_fits_for_gx = gx_bg.output_fits
                algorithms_used.append("GraXpert AI background extraction")
            else:
                all_warnings.append(f"GraXpert background extraction failed ({gx_bg.error}); using classical fallback.")
                cl_bg = extract_background_classical(working_arr, protect_mask=masks.combined_protect_mask)
                working_arr = cl_bg.corrected
                all_warnings.extend(cl_bg.warnings)
                algorithms_used.append(cl_bg.method)
        else:
            all_warnings.append("Skipped GraXpert background extraction to keep job within the 600s time budget; using fast classical fallback.")
            cl_bg = extract_background_classical(working_arr, protect_mask=masks.combined_protect_mask)
            working_arr = cl_bg.corrected
            all_warnings.extend(cl_bg.warnings)
            algorithms_used.append(cl_bg.method)
    elif plan.background_method == "classical_masked_bg":
        cl_bg = extract_background_classical(
            working_arr,
            protect_mask=masks.combined_protect_mask,
            strength=plan.background_strength,
        )
        working_arr = cl_bg.corrected
        all_warnings.extend(cl_bg.warnings)
        algorithms_used.append(cl_bg.method)
    else:
        skipped_operations.append("background_extraction")

    bg_extracted_fits = workspace / "after_bg.fits"
    save_linear_fits_with_provenance(working_arr, bg_extracted_fits, reference_header=ref_hdr)

    model_used_info: dict[str, Any] = {"name": "none", "version": None, "type": "none"}
    cached_ai_denoised: Optional[np.ndarray] = None
    cached_ai_meta: Optional[tuple[dict[str, Any], str]] = None
    ai_timed_out_or_failed = False

    def _linear_restore(strength: float) -> tuple[np.ndarray, str]:
        nonlocal model_used_info, cached_ai_denoised, cached_ai_meta, ai_timed_out_or_failed
        if plan.denoising_model == "skip" or strength <= 0.02:
            model_used_info = {"name": "none", "version": None, "type": "skipped"}
            return working_arr.copy(), "skipped"

        # Fast adaptive blending on quality-gate retries when first AI inference already completed
        if cached_ai_denoised is not None and cached_ai_meta is not None:
            alpha = min(1.0, max(0.05, strength / max(plan.denoising_strength, 0.01)))
            blended = (1.0 - alpha) * working_arr + alpha * cached_ai_denoised
            model_used_info, method_tag = cached_ai_meta
            return blended.astype(np.float32), method_tag

        if plan.denoising_model == "graxpert" and not ai_timed_out_or_failed:
            den_budget = min(cfg.graxpert_timeout_seconds, remaining_seconds(45), 150)
            if den_budget >= 35:
                gx_den = graxpert.denoise(
                    bg_extracted_fits,
                    workspace / f"gx_den_{int(strength * 100)}",
                    strength=strength,
                    job_id=job_id,
                    timeout_seconds=den_budget,
                )
                if gx_den.success and gx_den.output_fits:
                    arr_out, _ = _read_fits_array(gx_den.output_fits)
                    cached_ai_denoised = arr_out
                    model_used_info = {"name": "GraXpert-AI-Denoise", "version": cfg.graxpert_denoise_model_version or "installed", "type": "pretrained_ai"}
                    cached_ai_meta = (model_used_info, "graxpert_ai_denoise")
                    return arr_out, "graxpert_ai_denoise"
                ai_timed_out_or_failed = True
                all_warnings.append(f"GraXpert denoising unavailable/timed out ({gx_den.error}); falling back to fast classical masked denoising.")
            else:
                ai_timed_out_or_failed = True
                all_warnings.append("Skipped slow GraXpert AI denoise to finish within the 600s job limit; using fast classical masked denoising.")

        if plan.denoising_model == "custom_unet" and not ai_timed_out_or_failed:
            try:
                out_unet, meta_u = custom_engine.denoise(working_arr, strength=strength)
                cached_ai_denoised = out_unet
                model_used_info = {**meta_u, "type": "custom_residual_unet"}
                cached_ai_meta = (model_used_info, "cosmolens_residual_unet")
                return out_unet, "cosmolens_residual_unet"
            except Exception as exc:
                ai_timed_out_or_failed = True
                all_warnings.append(f"Custom U-Net inference failed ({exc}); falling back to classical masked denoising.")

        out_cl = _classical_linear_denoise(working_arr, strength=strength, protect_mask=masks.combined_protect_mask)
        model_used_info = {"name": "classical-masked-NLM", "version": cv2.__version__, "type": "classical_fallback"}
        return out_cl, "classical_masked_nlm"

    # Stage 8: Scientific Quality Gate
    report_stage("validating_details", "Validating star fluxes, centroids, FWHM, and residuals")
    gate = run_quality_gated_restoration(
        working_arr,
        _linear_restore,
        initial_strength=plan.denoising_strength,
        protect_mask=masks.combined_protect_mask,
        sky_mask=masks.background_sky_mask,
        is_linear=True,
        max_retries=cfg.quality_gate_max_retries,
        deadline_monotonic=job_deadline,
    )
    all_warnings.extend(gate.warnings)
    if gate.rolled_back:
        rollback_events.append("Rolled back denoising to pre-denoising linear stack after quality gate rejection.")
    algorithms_used.append(gate.selected_method)

    # Stage 9: Final export & provenance
    report_stage("preparing_final_image", "Stretching display previews, preserving linear FITS, and writing report")
    restored_linear = gate.output_array

    if preserve_linear_fits:
        restored_fits_path = output_dir / "cosmolens_restored_linear.fits"
        history_notes = [
            f"CosmoLens route={routing.route}",
            f"Algorithms={','.join(algorithms_used)}",
            f"QualityGate accepted={gate.accepted} rolled_back={gate.rolled_back}",
        ]
        save_linear_fits_with_provenance(
            restored_linear,
            restored_fits_path,
            reference_header=ref_hdr,
            history_entries=history_notes,
        )
        add_artifact("restored_linear_fits", restored_fits_path, "application/fits")

    final_rgb_u8 = linear_to_display_rgb(restored_linear)
    exports = save_display_exports(
        final_rgb_u8,
        output_dir,
        "cosmolens_final",
        save_tiff_16=export_tiff,
        linear_source_for_tiff=restored_linear if export_tiff else None,
    )
    if "png" in exports:
        add_artifact("final_png", exports["png"], "image/png")
    if "jpeg" in exports:
        add_artifact("final_jpeg", exports["jpeg"], "image/jpeg")
    if "tiff" in exports:
        add_artifact("final_tiff", exports["tiff"], "image/tiff")

    # Clean up bulky intermediate Siril working sequences to conserve disk space
    process_dir = workspace / "process"
    if process_dir.exists():
        shutil.rmtree(process_dir, ignore_errors=True)

    report = generate_processing_report(
        project_name=project_name,
        project_id=project_id,
        job_id=job_id,
        input_format=ref_frame.validation.detected_format,
        uploaded_exposures=len(frames),
        accepted_exposures=total_group_frames,
        rejected_exposures=rejected_count,
        rejection_reasons=rejection_reasons,
        camera_metadata={
            "instrument": ref_frame.metadata.instrument,
            "telescope": ref_frame.metadata.telescope,
            "exposure_seconds": ref_frame.metadata.exposure_seconds,
            "gain": ref_frame.metadata.gain,
            "offset": ref_frame.metadata.offset,
            "sensor_temp_c": ref_frame.metadata.sensor_temp_c,
            "bayer_pattern": ref_frame.metadata.bayer_pattern,
            "pixel_scale_arcsec_est": ref_frame.metadata.estimated_pixel_scale_arcsec,
        },
        calibration_frames_used=calib_used_summary,
        calibration_warnings=calib_warnings,
        processing_route=routing.route,
        plate_solving={
            "solved": ps_result.solved,
            "source": ps_result.source,
            "ra_deg": ps_result.ra_deg,
            "dec_deg": ps_result.dec_deg,
            "pixel_scale_arcsec": ps_result.pixel_scale_arcsec,
            "field_radius_deg": ps_result.field_radius_deg,
        },
        identified_objects=simbad_result.to_dict(),
        image_characterization=chars.to_dict(),
        adaptive_plan=plan.to_dict(),
        algorithms_used=algorithms_used,
        model_used=model_used_info,
        restoration_strength=gate.selected_strength,
        before_after_metrics=gate.final_metrics.to_dict(),
        validation_outcome={
            "accepted": gate.accepted,
            "rolled_back": gate.rolled_back,
            "attempts": gate.attempts,
            "verdict_history": gate.verdict_history,
        },
        skipped_operations=skipped_operations,
        rollback_events=rollback_events,
        final_output_dimensions=[final_rgb_u8.shape[1], final_rgb_u8.shape[0], final_rgb_u8.shape[2]],
        warnings=all_warnings,
        output_path=report_path,
    )
    add_artifact("report_json", report_path, "application/json")
    _archive_processed_outputs(cfg, project_name, job_id, artifacts, all_warnings)

    return PipelineOutput(
        artifacts=artifacts,
        report=report,
        decisions=decisions,
        identified_target=simbad_result.primary_target or target_hint,
        warnings=all_warnings,
    )
