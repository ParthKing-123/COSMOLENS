"""Scientific quality gate with configurable provisional thresholds, retries, and rollback."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import numpy as np

from app.validation.metrics import RestorationQualityMetrics, evaluate_restoration_metrics


@dataclass
class QualityGateThresholds:
    """Provisional development acceptance limits (configurable; not universal astronomy constants)."""

    max_centroid_shift_px: float = 0.85
    max_relative_flux_deviation_pct: float = 15.0
    max_fwhm_variation_pct: float = 25.0
    max_additional_clipping_pct: float = 0.5
    max_residual_structure_correlation: float = 0.45
    min_star_retention_ratio: float = 0.80
    max_unexpected_new_sources_ratio: float = 0.20
    min_background_improvement_pct: float = 0.0
    check_flux_deviation: bool = True


@dataclass
class QualityGateVerdict:
    passed: bool
    failure_reasons: list[str] = field(default_factory=list)
    metrics: Optional[RestorationQualityMetrics] = None


@dataclass
class QualityGateLoopResult:
    accepted: bool
    rolled_back: bool
    attempts: int
    selected_strength: float
    selected_method: str
    output_array: np.ndarray
    final_metrics: RestorationQualityMetrics
    verdict_history: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    limitation_note: str = (
        "Metric-based quality validation assesses and reduces hallucination/erosion risk; "
        "it cannot mathematically guarantee complete absence of subtle artifacts."
    )


def evaluate_quality_gate(
    metrics: RestorationQualityMetrics,
    thresholds: Optional[QualityGateThresholds] = None,
) -> QualityGateVerdict:
    th = thresholds or QualityGateThresholds()
    reasons: list[str] = []
    phot = metrics.photometry

    if (
        metrics.background_rms_change_pct is not None
        and metrics.background_rms_change_pct < th.min_background_improvement_pct
    ):
        reasons.append(
            f"Background RMS worsened ({metrics.background_rms_change_pct:.2f}% improvement < {th.min_background_improvement_pct:.2f}%)."
        )

    if phot.stars_original >= 5:
        retention = phot.matched_stars / float(phot.stars_original)
        if retention < th.min_star_retention_ratio:
            reasons.append(
                f"Star retention dropped to {retention:.1%} ({phot.matched_stars}/{phot.stars_original} matched; minimum {th.min_star_retention_ratio:.0%})."
            )
        new_ratio = phot.unexpected_new_sources / float(phot.stars_original)
        if new_ratio > th.max_unexpected_new_sources_ratio:
            reasons.append(
                f"Detected {phot.unexpected_new_sources} unexpected new star-like sources ({new_ratio:.1%} > {th.max_unexpected_new_sources_ratio:.0%})."
            )

    if (
        phot.median_centroid_shift_px is not None
        and phot.median_centroid_shift_px > th.max_centroid_shift_px
    ):
        reasons.append(
            f"Median stellar centroid shift {phot.median_centroid_shift_px:.3f}px exceeds {th.max_centroid_shift_px:.3f}px."
        )

    if (
        th.check_flux_deviation
        and phot.median_flux_deviation_pct is not None
        and phot.median_flux_deviation_pct > th.max_relative_flux_deviation_pct
    ):
        reasons.append(
            f"Median stellar flux deviation {phot.median_flux_deviation_pct:.2f}% exceeds {th.max_relative_flux_deviation_pct:.1f}%."
        )

    if phot.fwhm_change_pct is not None and phot.fwhm_change_pct > th.max_fwhm_variation_pct:
        reasons.append(
            f"Stellar FWHM variation {phot.fwhm_change_pct:.2f}% exceeds {th.max_fwhm_variation_pct:.1f}%."
        )

    if metrics.additional_clipping_pct > th.max_additional_clipping_pct:
        reasons.append(
            f"Additional clipping {metrics.additional_clipping_pct:.3f}% exceeds {th.max_additional_clipping_pct:.2f}%."
        )

    if metrics.residual_structure_correlation > th.max_residual_structure_correlation:
        reasons.append(
            f"Removed residual correlates with astronomical structures (r={metrics.residual_structure_correlation:.3f} > {th.max_residual_structure_correlation:.2f})."
        )

    return QualityGateVerdict(passed=len(reasons) == 0, failure_reasons=reasons, metrics=metrics)


def run_quality_gated_restoration(
    baseline_image: np.ndarray,
    restore_fn: Callable[[float], tuple[np.ndarray, str]],
    *,
    initial_strength: float,
    protect_mask: Optional[np.ndarray] = None,
    sky_mask: Optional[np.ndarray] = None,
    is_linear: bool = True,
    max_retries: int = 3,
    thresholds: Optional[QualityGateThresholds] = None,
    deadline_monotonic: Optional[float] = None,
) -> QualityGateLoopResult:
    """
    Execute candidate restoration with progressive conservative strength reduction on gate failure,
    rolling back to the pre-restoration baseline if no candidate passes.
    """
    effective_thresholds = thresholds or (
        QualityGateThresholds() if is_linear else QualityGateThresholds(check_flux_deviation=False)
    )
    verdict_history: list[dict] = []
    warnings: list[str] = []
    strength = float(initial_strength)
    attempts = 0

    for attempt in range(max_retries + 1):
        if deadline_monotonic is not None and attempt > 0 and time.monotonic() >= deadline_monotonic:
            warnings.append("Stopped quality gate retries to stay within the configured max job timeout.")
            break
        attempts += 1
        candidate, method_name = restore_fn(strength)
        metrics = evaluate_restoration_metrics(
            baseline_image,
            candidate,
            protect_mask=protect_mask,
            sky_mask=sky_mask,
            is_linear=is_linear,
        )
        verdict = evaluate_quality_gate(metrics, thresholds=effective_thresholds)
        verdict_history.append(
            {
                "attempt": attempts,
                "method": method_name,
                "strength": round(strength, 3),
                "passed": verdict.passed,
                "failure_reasons": verdict.failure_reasons,
                "metrics": metrics.to_dict(),
            }
        )

        if verdict.passed:
            if attempt > 0:
                warnings.append(
                    f"Initial restoration failed quality gate; succeeded on retry {attempts} with conservative strength {strength:.2f}."
                )
            return QualityGateLoopResult(
                accepted=True,
                rolled_back=False,
                attempts=attempts,
                selected_strength=round(strength, 3),
                selected_method=method_name,
                output_array=candidate,
                final_metrics=metrics,
                verdict_history=verdict_history,
                warnings=warnings,
            )

        warnings.append(
            f"Quality gate rejected attempt {attempts} ({method_name}, strength={strength:.2f}): "
            + "; ".join(verdict.failure_reasons)
        )
        strength *= 0.5
        if strength < 0.05:
            break

    # Roll back cleanly to pre-restoration image
    baseline_metrics = evaluate_restoration_metrics(
        baseline_image,
        baseline_image,
        protect_mask=protect_mask,
        sky_mask=sky_mask,
        is_linear=is_linear,
    )
    warnings.append(
        "All restoration candidates failed scientific quality validation; reverted safely to pre-restoration image."
    )
    return QualityGateLoopResult(
        accepted=False,
        rolled_back=True,
        attempts=attempts,
        selected_strength=0.0,
        selected_method="reverted_to_pre_restoration",
        output_array=baseline_image.copy(),
        final_metrics=baseline_metrics,
        verdict_history=verdict_history,
        warnings=warnings,
    )
