"""Deterministic input router implementing CosmoLens Routes A through G."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from app.calibration.matcher import CalibrationCompatibilityResult, match_calibration_frames
from app.ingestion.frame_classifier import AnalyzedFrame, ExposureGroup, group_compatible_exposures

RouteCode = Literal[
    "route_a_single_raw_calibrated",
    "route_b_multi_raw_calibrated",
    "route_c_raw_partial_or_uncalibrated",
    "route_d_precalibrated_or_stacked_linear",
    "route_e_single_rendered",
    "route_f_multi_rendered",
    "route_g_mixed_prefer_linear",
]


@dataclass
class RoutingDecision:
    route: RouteCode
    reasoning: str
    selected_group: Optional[ExposureGroup]
    all_groups: list[ExposureGroup]
    calibration: Optional[CalibrationCompatibilityResult]
    readiness: str
    warnings: list[str] = field(default_factory=list)
    ignored_rendered_ids: list[str] = field(default_factory=list)
    requires_user_selection: bool = False


def route_project_inputs(
    frames: list[AnalyzedFrame],
    selected_group_id: Optional[str] = None,
) -> RoutingDecision:
    """Select deterministic scientific or rendered pipeline route from analyzed frames."""
    warnings: list[str] = []
    valid_frames = [f for f in frames if f.validation.valid and not f.is_duplicate]
    groups = group_compatible_exposures(valid_frames)

    if not groups:
        return RoutingDecision(
            route="route_e_single_rendered",
            reasoning="No valid science light frames or rendered images found.",
            selected_group=None,
            all_groups=[],
            calibration=None,
            readiness="additional_information_required",
            warnings=["No compatible light frames found in upload."],
            requires_user_selection=True,
        )

    linear_groups = [g for g in groups if g.source_format in ("fits", "raw")]
    rendered_groups = [g for g in groups if g.source_format in ("jpeg", "png")]
    ignored_rendered_ids: list[str] = []
    route_override_reason: Optional[str] = None

    if linear_groups and rendered_groups:
        # Route G: Prefer linear astronomical data; never mix JPEG with raw FITS in one stack
        for rg in rendered_groups:
            ignored_rendered_ids.extend(rg.frame_ids)
        warnings.append(
            "Mixed linear FITS/RAW and rendered JPEG/PNG files detected. "
            "Linear data selected for scientific stacking; rendered images excluded from stack."
        )
        candidate_groups = linear_groups
        route_override_reason = "route_g_mixed_prefer_linear"
    else:
        candidate_groups = groups

    # Pick explicit group or prefer largest raw-exposure group over intermediate/drizzle caches
    stage_priority = {"raw": 3, "rendered": 2, "stacked": 1, "preprocessed": 0}
    chosen: ExposureGroup
    if selected_group_id:
        matches = [g for g in candidate_groups if g.group_id == selected_group_id]
        chosen = (
            matches[0]
            if matches
            else max(candidate_groups, key=lambda g: (stage_priority.get(g.stage_bucket, 0), len(g.frame_ids)))
        )
    else:
        chosen = max(candidate_groups, key=lambda g: (stage_priority.get(g.stage_bucket, 0), len(g.frame_ids)))

    requires_selection = len(candidate_groups) > 1 and not selected_group_id
    if len(candidate_groups) > 1:
        warnings.append(
            f"Detected {len(candidate_groups)} distinct camera/pointing exposure groups; "
            f"selected largest group '{chosen.group_id}' ({len(chosen.frame_ids)} frames). "
            "Unrelated groups will not be stacked together."
        )

    group_frames = [f for f in valid_frames if f.file_id in chosen.frame_ids]
    roles = {f.classification.role for f in group_frames}

    # Rendered routes (E / F)
    if chosen.source_format in ("jpeg", "png"):
        if len(group_frames) == 1:
            return RoutingDecision(
                route="route_e_single_rendered",
                reasoning="Single rendered JPEG/PNG image routed to conservative display-domain restoration.",
                selected_group=chosen,
                all_groups=groups,
                calibration=None,
                readiness="image_restoration_only",
                warnings=warnings,
                ignored_rendered_ids=ignored_rendered_ids,
                requires_user_selection=requires_selection,
            )
        return RoutingDecision(
            route="route_f_multi_rendered",
            reasoning="Multiple compatible rendered JPEG/PNG images routed to conservative alignment and display-domain restoration.",
            selected_group=chosen,
            all_groups=groups,
            calibration=None,
            readiness="image_restoration_only",
            warnings=warnings,
            ignored_rendered_ids=ignored_rendered_ids,
            requires_user_selection=requires_selection,
        )

    # Pre-stacked or already calibrated single linear FITS (Route D)
    if len(group_frames) == 1 and roles.issubset({"stacked_linear", "calibrated_light", "registered_light"}):
        return RoutingDecision(
            route="route_d_precalibrated_or_stacked_linear",
            reasoning="Already calibrated or stacked linear FITS detected; skipping sensor calibration and stacking.",
            selected_group=chosen,
            all_groups=groups,
            calibration=None,
            readiness="image_restoration_only",
            warnings=warnings,
            ignored_rendered_ids=ignored_rendered_ids,
            requires_user_selection=requires_selection,
        )

    # Match calibration frames against the reference light of this group
    compat = match_calibration_frames(group_frames[0], valid_frames)
    warnings.extend(compat.warnings)

    if len(group_frames) == 1:
        if compat.readiness in ("ready_for_full_calibration", "partial_calibration_available"):
            route: RouteCode = (
                "route_a_single_raw_calibrated"
                if compat.readiness == "ready_for_full_calibration"
                else "route_c_raw_partial_or_uncalibrated"
            )
            reason = (
                "Single raw exposure with compatible calibration data (stacking skipped)."
                if route == "route_a_single_raw_calibrated"
                else "Single raw exposure with partial or missing calibration data."
            )
        else:
            route = "route_c_raw_partial_or_uncalibrated"
            reason = "Single raw exposure without compatible calibration frames; debayer/characterization/restoration only."
            warnings.append("No compatible calibration frames provided; full scientific calibration not claimed.")
        return RoutingDecision(
            route=route_override_reason or route,  # type: ignore[arg-type]
            reasoning=reason,
            selected_group=chosen,
            all_groups=groups,
            calibration=compat,
            readiness=compat.readiness,
            warnings=warnings,
            ignored_rendered_ids=ignored_rendered_ids,
            requires_user_selection=requires_selection,
        )

    # Multi-frame raw FITS/RAW (Routes B / C)
    if compat.readiness == "ready_for_full_calibration":
        route = "route_b_multi_raw_calibrated"
        reason = f"Multiple compatible raw exposures ({len(group_frames)}) with compatible Dark & Flat calibration."
    else:
        route = "route_c_raw_partial_or_uncalibrated"
        reason = (
            f"Multiple compatible raw exposures ({len(group_frames)}) without complete calibration "
            f"(status: {compat.readiness}); will align, stack, and report missing corrections."
        )
        if compat.readiness == "no_calibration_available":
            warnings.append("No compatible calibration frames applied; cannot claim full scientific calibration.")

    return RoutingDecision(
        route=route_override_reason or route,  # type: ignore[arg-type]
        reasoning=reason,
        selected_group=chosen,
        all_groups=groups,
        calibration=compat,
        readiness=compat.readiness,
        warnings=warnings,
        ignored_rendered_ids=ignored_rendered_ids,
        requires_user_selection=requires_selection,
    )
