"""Offline Noise2Noise linear pair generator (disjoint low-SNR vs higher-SNR stacks)."""

from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.calibration.calibration_plan import build_calibration_plan
from app.calibration.matcher import match_calibration_frames
from app.config import get_settings
from app.ingestion.file_validator import SUPPORTED_FITS_EXTS, validate_file
from app.ingestion.frame_classifier import AnalyzedFrame, classify_frame, group_compatible_exposures
from app.ingestion.metadata_extractor import extract_metadata
from app.integrations.siril_adapter import SirilAdapter


def split_disjoint_exposures(
    paths: list[Path],
    *,
    low_snr_count: int = 5,
    seed: int = 42,
) -> tuple[list[Path], list[Path]]:
    """
    Partition aligned exposures into disjoint low-SNR input and higher-SNR reference groups.
    Adapts proportionally if fewer than 40 exposures are present.
    """
    if len(paths) < 4:
        raise ValueError(f"Need at least 4 exposures for Noise2Noise split, got {len(paths)}.")
    shuffled = list(paths)
    random.Random(seed).shuffle(shuffled)
    n_low = min(low_snr_count, max(1, len(shuffled) // 4))
    low_group = shuffled[:n_low]
    high_group = shuffled[n_low:]
    assert set(low_group).isdisjoint(set(high_group))
    return low_group, high_group


def generate_pairs_for_target(
    folder_path: Path,
    calibration_dir: Path | None,
    output_dir: Path,
    *,
    low_snr_count: int = 5,
    seed: int = 42,
) -> dict:
    """
    Calibrate, debayer, and register raw lights for one target, then stack two
    disjoint subsets via Siril without GraXpert denoising or nonlinear stretching.
    """
    settings = get_settings()
    siril = SirilAdapter(settings)
    if not siril.detect_installation():
        raise RuntimeError("Siril CLI is required for scientific Noise2Noise pair preparation.")

    analyzed: list[AnalyzedFrame] = []
    for p in sorted(folder_path.glob("*")):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_FITS_EXTS:
            continue
        val = validate_file(p)
        if not val.valid:
            continue
        meta = extract_metadata(p, "fits")
        cls = classify_frame(p, p.name, val, meta, compute_pixel_stats=False)
        if cls.role == "raw_light":
            analyzed.append(
                AnalyzedFrame(
                    file_id=p.stem,
                    path=p,
                    relative_path=p.name,
                    validation=val,
                    metadata=meta,
                    classification=cls,
                )
            )

    groups = group_compatible_exposures(analyzed)
    if not groups:
        raise ValueError(f"No compatible raw light groups found in {folder_path}")

    chosen_group = max(groups, key=lambda g: len(g.frame_ids))
    light_frames = [f for f in analyzed if f.file_id in chosen_group.frame_ids]
    light_paths = [f.path for f in light_frames]

    # Collect optional calibration frames
    calib_frames: list[AnalyzedFrame] = []
    if calibration_dir and calibration_dir.exists():
        for cp in sorted(calibration_dir.glob("*")):
            if not cp.is_file() or cp.suffix.lower() not in SUPPORTED_FITS_EXTS:
                continue
            cval = validate_file(cp)
            if not cval.valid:
                continue
            cmeta = extract_metadata(cp, "fits")
            ccls = classify_frame(cp, f"Calibration_frames/{cp.name}", cval, cmeta)
            calib_frames.append(
                AnalyzedFrame(
                    file_id=cp.stem,
                    path=cp,
                    relative_path=f"Calibration_frames/{cp.name}",
                    validation=cval,
                    metadata=cmeta,
                    classification=ccls,
                )
            )

    compat = match_calibration_frames(light_frames[0], [light_frames[0], *calib_frames])
    frame_map = {f.file_id: f.path for f in [*light_frames, *calib_frames]}
    cal_plan = build_calibration_plan(compat, frame_map)

    low_paths, high_paths = split_disjoint_exposures(light_paths, low_snr_count=low_snr_count, seed=seed)

    target_out = output_dir / folder_path.name
    target_out.mkdir(parents=True, exist_ok=True)
    ws_low = target_out / "_ws_low"
    ws_high = target_out / "_ws_high"

    is_cfa = bool(light_frames[0].validation.is_color_cfa or light_frames[0].metadata.bayer_pattern)
    res_low = siril.run_full_stack_pipeline(ws_low, low_paths, cal_plan, is_cfa=is_cfa)
    if not res_low.success or not res_low.output_fits:
        raise RuntimeError(f"Low-SNR stack failed for {folder_path.name}: {res_low.error}")

    res_high = siril.run_full_stack_pipeline(ws_high, high_paths, cal_plan, is_cfa=is_cfa)
    if not res_high.success or not res_high.output_fits:
        raise RuntimeError(f"Higher-SNR stack failed for {folder_path.name}: {res_high.error}")

    low_dest = target_out / "low_snr_input.fits"
    high_dest = target_out / "higher_snr_reference.fits"
    shutil.copy2(res_low.output_fits, low_dest)
    shutil.copy2(res_high.output_fits, high_dest)

    # Clean intermediate Siril sequence folders immediately to save disk space
    shutil.rmtree(ws_low, ignore_errors=True)
    shutil.rmtree(ws_high, ignore_errors=True)

    meta_out = {
        "target_folder": folder_path.name,
        "low_snr_frames": [p.name for p in low_paths],
        "higher_snr_frames": [p.name for p in high_paths],
        "calibration_methodology": compat.methodology,
        "calibration_warnings": compat.warnings,
        "reference_note": (
            "higher_snr_reference.fits is a higher-SNR empirical observation stack, not noise-free ground truth; "
            "shared calibration masters and interpolation may introduce correlated residual systematics."
        ),
    }
    (target_out / "pair_metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    return meta_out
