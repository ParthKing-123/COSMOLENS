"""Calibration plan builder and NumPy fallback scientific calibrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from app.calibration.matcher import CalibrationCompatibilityResult


@dataclass
class CalibrationPlan:
    use_dark: bool
    use_flat: bool
    use_bias_on_lights: bool
    use_bias_on_flat: bool
    master_dark_path: Optional[Path] = None
    master_flat_path: Optional[Path] = None
    master_bias_path: Optional[Path] = None
    raw_dark_paths: list[Path] = field(default_factory=list)
    raw_flat_paths: list[Path] = field(default_factory=list)
    raw_bias_paths: list[Path] = field(default_factory=list)
    methodology: str = ""
    warnings: list[str] = field(default_factory=list)


def build_calibration_plan(
    compat: CalibrationCompatibilityResult,
    frame_paths_by_id: dict[str, Path],
) -> CalibrationPlan:
    return CalibrationPlan(
        use_dark=compat.apply_dark,
        use_flat=compat.apply_flat,
        use_bias_on_lights=compat.apply_bias_to_lights,
        use_bias_on_flat=compat.apply_bias_to_flat,
        master_dark_path=(
            Path(compat.dark_match.path)
            if compat.apply_dark and compat.dark_match.is_master and compat.dark_match.path
            else None
        ),
        master_flat_path=(
            Path(compat.flat_match.path)
            if compat.apply_flat and compat.flat_match.is_master and compat.flat_match.path
            else None
        ),
        master_bias_path=(
            Path(compat.bias_match.path)
            if compat.apply_bias_to_lights and compat.bias_match.is_master and compat.bias_match.path
            else None
        ),
        raw_dark_paths=[frame_paths_by_id[fid] for fid in compat.raw_dark_ids if fid in frame_paths_by_id],
        raw_flat_paths=[frame_paths_by_id[fid] for fid in compat.raw_flat_ids if fid in frame_paths_by_id],
        raw_bias_paths=[frame_paths_by_id[fid] for fid in compat.raw_bias_ids if fid in frame_paths_by_id],
        methodology=compat.methodology,
        warnings=list(compat.warnings),
    )


def apply_scientific_calibration_array(
    raw_light: np.ndarray,
    master_dark: Optional[np.ndarray] = None,
    master_flat: Optional[np.ndarray] = None,
    master_bias: Optional[np.ndarray] = None,
    *,
    dark_includes_bias: bool = True,
    flat_epsilon: float = 1e-4,
) -> tuple[np.ndarray, list[str]]:
    """
    Apply float64/float32 scientific calibration without blind zero-clipping or double bias subtraction.
    """
    warnings: list[str] = []
    img = np.asarray(raw_light, dtype=np.float32)

    if master_bias is not None and not (master_dark is not None and dark_includes_bias):
        img = img - np.asarray(master_bias, dtype=np.float32)
    elif master_bias is not None and master_dark is not None and dark_includes_bias:
        warnings.append("Prevented double bias subtraction: bias omitted because master dark includes bias.")

    if master_dark is not None:
        img = img - np.asarray(master_dark, dtype=np.float32)

    if master_flat is not None:
        flat = np.asarray(master_flat, dtype=np.float32)
        finite_flat = flat[np.isfinite(flat) & (flat > 0)]
        if finite_flat.size == 0:
            warnings.append("Master flat has no positive finite pixels; flat correction skipped.")
        else:
            norm_factor = float(np.median(finite_flat))
            if norm_factor <= flat_epsilon:
                warnings.append("Master flat median too close to zero; flat correction skipped.")
            else:
                norm_flat = flat / norm_factor
                safe_flat = np.where(norm_flat > flat_epsilon, norm_flat, 1.0)
                bad_pixels = int(np.sum(norm_flat <= flat_epsilon))
                if bad_pixels > 0:
                    warnings.append(f"Protected {bad_pixels} near-zero flat pixels from division blowup.")
                img = img / safe_flat

    # Preserve negative calibrated fluctuations cleanly without hard clipping
    return img, warnings
