"""Deterministic rule-based adaptive processing decision engine (not an ML model)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

from app.intelligence.image_analyzer import ImageCharacteristics


@dataclass
class DecisionThresholds:
    """Experimental thresholds (configurable; refined via validation experiments)."""

    extended_object_coverage_threshold: float = 0.22
    diffuse_nebula_coverage_threshold: float = 0.35
    dense_cluster_star_threshold: int = 350
    min_background_coverage_for_extraction: float = 0.12


@dataclass
class AdaptiveProcessingPlan:
    profile: str
    background_method: str  # graxpert | classical_masked_bg | rendered_masked_bg | skip
    background_smoothing: float
    background_strength: float
    denoising_model: str  # graxpert | custom_unet | classical_nlm | skip
    denoising_strength: float
    protect_extended_structures: bool
    protect_stars: bool
    quality_gate_required: bool
    warnings: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    experimental_thresholds_note: str = (
        "Thresholds are deterministic rule-based heuristics (experimental, non-ML)."
    )

    def to_dict(self) -> dict:
        return asdict(self)


def _infer_profile(
    chars: ImageCharacteristics,
    object_type: Optional[str],
    target_name: Optional[str],
    thresholds: DecisionThresholds,
) -> str:
    if chars.image_state == "rendered_rgb":
        return "wide_field_smartphone"

    otype = (object_type or "").lower()
    tname = (target_name or "").lower()

    if any(k in otype for k in ("glc", "opc", "cluster", "globular", "open")):
        return "dense_star_cluster"
    if any(k in otype for k in ("hii", "neb", "pn", "snr", "emg", "rfl")):
        return "diffuse_nebula"
    if any(k in otype for k in ("g", "gal", "agn", "syg")) or any(
        k in tname for k in ("m31", "m33", "m51", "m82", "m101", "m63", "triangulum", "sunflower")
    ):
        if chars.object_coverage >= thresholds.extended_object_coverage_threshold:
            return "extended_galaxy"
        return "compact_galaxy"

    if chars.star_count >= thresholds.dense_cluster_star_threshold and chars.object_coverage < 0.20:
        return "dense_star_cluster"
    if chars.object_coverage >= thresholds.diffuse_nebula_coverage_threshold:
        return "diffuse_nebula"
    if chars.object_coverage >= thresholds.extended_object_coverage_threshold:
        return "extended_galaxy"
    return "unknown_target"


def build_adaptive_plan(
    chars: ImageCharacteristics,
    *,
    processing_preference: str = "auto",
    graxpert_available: bool = False,
    custom_model_validated: bool = False,
    requested_denoising_model: str = "auto",
    object_type: Optional[str] = None,
    target_name: Optional[str] = None,
    advanced_denoise_strength: Optional[float] = None,
    advanced_bg_strength: Optional[float] = None,
    thresholds: Optional[DecisionThresholds] = None,
) -> AdaptiveProcessingPlan:
    """Determine optimal conservative restoration plan from measured image characteristics."""
    th = thresholds or DecisionThresholds()
    warnings: list[str] = []
    reasoning: list[str] = []

    profile = _infer_profile(chars, object_type, target_name, th)
    reasoning.append(
        f"Selected profile '{profile}' (state={chars.image_state}, object_coverage={chars.object_coverage:.2f}, "
        f"bg_coverage={chars.background_coverage:.2f}, stars={chars.star_count}, noise={chars.noise_level}, gradient={chars.gradient_strength})."
    )

    # 1. Background extraction strategy
    if chars.image_state == "rendered_rgb":
        bg_method = "rendered_masked_bg" if chars.gradient_strength != "low" else "skip"
        bg_smoothing = 0.25
        bg_strength = 0.45
    elif chars.background_coverage < th.min_background_coverage_for_extraction or (
        profile == "diffuse_nebula" and chars.structure_mask_confidence < 0.5
    ):
        bg_method = "skip"
        bg_smoothing = 0.5
        bg_strength = 0.0
        warnings.append(
            "Background extraction skipped because sky coverage is too low or diffuse emission could be confused with sky gradient."
        )
    elif chars.gradient_strength == "low" and profile in ("diffuse_nebula", "dense_star_cluster"):
        bg_method = "skip"
        bg_smoothing = 0.3
        bg_strength = 0.0
        reasoning.append("Background gradient is already low; skipping extraction to avoid removing faint emission.")
    else:
        bg_method = "graxpert" if graxpert_available else "classical_masked_bg"
        if not graxpert_available:
            warnings.append("GraXpert not installed; using conservative classical Photutils Background2D fallback.")
        if profile == "extended_galaxy":
            bg_smoothing = 0.25
            bg_strength = 0.65
        elif profile == "diffuse_nebula":
            bg_smoothing = 0.35
            bg_strength = 0.55
        else:
            bg_smoothing = 0.15
            bg_strength = 0.85

    # 2. Denoising model & strength
    if chars.image_state == "rendered_rgb":
        denoise_model = "classical_nlm"
        base_strength = {"low": 0.20, "medium": 0.35, "high": 0.48}[chars.noise_level]
    else:
        base_strength = {"low": 0.20, "medium": 0.35, "high": 0.50}[chars.noise_level]
        if profile == "dense_star_cluster":
            base_strength = min(base_strength, 0.28)
        elif profile == "extended_galaxy":
            base_strength = min(base_strength, 0.40)

        pref = (requested_denoising_model or "auto").lower()
        if pref == "none" or pref == "skip":
            denoise_model = "skip"
        elif pref == "custom_unet":
            if custom_model_validated:
                denoise_model = "custom_unet"
            else:
                denoise_model = "graxpert" if graxpert_available else "classical_nlm"
                warnings.append("Custom Residual U-Net is not validated/enabled; falling back safely.")
        elif pref == "classical":
            denoise_model = "classical_nlm"
        else:
            if graxpert_available:
                denoise_model = "graxpert"
            elif custom_model_validated:
                denoise_model = "custom_unet"
            else:
                denoise_model = "classical_nlm"
                warnings.append("GraXpert denoising unavailable; using conservative classical NLM fallback.")

    # Apply user preference mode
    pref_mode = (processing_preference or "auto").lower()
    if pref_mode == "conservative":
        base_strength *= 0.65
        bg_strength *= 0.7
        reasoning.append("Conservative preference applied: reduced restoration strengths by ~30-35%.")
    elif pref_mode == "advanced":
        if advanced_denoise_strength is not None:
            base_strength = float(max(0.0, min(0.85, advanced_denoise_strength)))
        if advanced_bg_strength is not None:
            bg_strength = float(max(0.0, min(1.0, advanced_bg_strength)))

    if base_strength <= 0.02:
        denoise_model = "skip"

    return AdaptiveProcessingPlan(
        profile=profile,
        background_method=bg_method,
        background_smoothing=round(bg_smoothing, 2),
        background_strength=round(bg_strength, 2),
        denoising_model=denoise_model,
        denoising_strength=round(base_strength, 2),
        protect_extended_structures=profile in ("extended_galaxy", "compact_galaxy", "diffuse_nebula", "unknown_target"),
        protect_stars=True,
        quality_gate_required=True,
        warnings=warnings,
        reasoning=reasoning,
    )
