"""Model registry exporter gating deployment behind verified evaluation metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for p in (REPO_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.ai.model_registry import ModelRegistry, ModelRegistryEntry


def export_and_register(
    checkpoint_path: Path,
    eval_report_path: Path,
    *,
    version: str = "0.1.0",
) -> ModelRegistryEntry:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    metrics = None
    validated = False
    if eval_report_path.exists():
        rep = json.loads(eval_report_path.read_text(encoding="utf-8"))
        rows = rep.get("results", [])
        if rows:
            avg_psnr_unet = sum(r["cosmolens_residual_unet"]["psnr_vs_higher_snr_ref"] for r in rows) / len(rows)
            avg_psnr_cl = sum(r["classical_nlm"]["psnr_vs_higher_snr_ref"] for r in rows) / len(rows)
            avg_shift = sum(
                (r["cosmolens_residual_unet"]["photometry"]["median_centroid_shift_px"] or 0.0)
                for r in rows
            ) / len(rows)
            validated = (avg_psnr_unet >= avg_psnr_cl) and (avg_shift <= 0.85)
            metrics = {
                "evaluated_targets": len(rows),
                "mean_psnr_unet": round(avg_psnr_unet, 3),
                "mean_psnr_classical": round(avg_psnr_cl, 3),
                "mean_centroid_shift_px": round(avg_shift, 3),
            }

    sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    entry = ModelRegistryEntry(
        name="cosmolens-residual-unet",
        version=version,
        architecture="residual_unet",
        domain="linear_rgb",
        checkpoint=str(checkpoint_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        validated=validated,
        normalization="input_percentile_linear_scale",
        metrics=metrics,
        sha256=sha,
    )
    registry = ModelRegistry()
    registry.save_entry(entry)
    return entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export and register CosmoLens Residual U-Net.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-report", type=Path, required=True)
    parser.add_argument("--version", type=str, default="0.1.0")
    args = parser.parse_args()
    res = export_and_register(args.checkpoint, args.eval_report, version=args.version)
    print(res)
