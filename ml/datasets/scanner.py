"""Dataset scanner for Cosmothon_2026_Dataset producing JSON and CSV inventory reports."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.ingestion.file_validator import SUPPORTED_FITS_EXTS, validate_file
from app.ingestion.frame_classifier import angular_separation_deg, classify_frame
from app.ingestion.metadata_extractor import extract_metadata

IGNORED_SUBDIRS = {"cache", "drizztmp", "__macosx", ".git"}

KNOWN_OBJECT_ALIASES: dict[str, str] = {
    "m33": "M33_Triangulum",
    "traingulum": "M33_Triangulum",
    "triangulum": "M33_Triangulum",
    "dumbbell": "M27_Dumbbell",
    "m27_dumbbell": "M27_Dumbbell",
    "m27": "M27_Dumbbell",
    "wizard_nebula": "NGC7380_Wizard",
    "wizard": "NGC7380_Wizard",
    "cresent_nebula": "NGC6888_Crescent",
    "crescent_nebula": "NGC6888_Crescent",
    "m63_sunflower": "M63_Sunflower",
}


@dataclass
class TargetFolderInventory:
    folder_name: str
    canonical_target: str
    aliases_detected: list[str] = field(default_factory=list)
    total_files: int = 0
    raw_light_count: int = 0
    stacked_or_intermediate_count: int = 0
    calibration_frame_count: int = 0
    ignored_cache_files: int = 0
    duplicate_count: int = 0
    total_size_mb: float = 0.0
    dimensions: list[str] = field(default_factory=list)
    cameras: list[str] = field(default_factory=list)
    exposures_sec: list[float] = field(default_factory=list)
    sessions: list[str] = field(default_factory=list)
    mean_ra_deg: Optional[float] = None
    mean_dec_deg: Optional[float] = None
    warnings: list[str] = field(default_factory=list)
    role_breakdown: dict[str, int] = field(default_factory=dict)


def scan_dataset(dataset_root: Path, quick_pixel_stats: bool = False) -> dict:
    """Scan dataset folders without modifying any original files."""
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    folders = sorted([p for p in dataset_root.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    inventories: list[TargetFolderInventory] = []

    for folder in folders:
        inv = TargetFolderInventory(
            folder_name=folder.name,
            canonical_target=KNOWN_OBJECT_ALIASES.get(folder.name.lower(), folder.name),
        )
        seen_hashes: dict[str, str] = {}
        dims_set: set[str] = set()
        cams_set: set[str] = set()
        exps_set: set[float] = set()
        sessions_set: set[str] = set()
        ra_vals: list[float] = []
        dec_vals: list[float] = []
        roles = Counter()

        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(folder).parts
            if any(part.lower() in IGNORED_SUBDIRS for part in rel_parts[:-1]):
                inv.ignored_cache_files += 1
                continue

            if path.suffix.lower() not in SUPPORTED_FITS_EXTS:
                continue

            inv.total_files += 1
            inv.total_size_mb += path.stat().st_size / (1024 * 1024)

            val = validate_file(path)
            if not val.valid:
                inv.warnings.append(f"Invalid file {path.name}: {val.error}")
                continue

            if val.sha256 in seen_hashes:
                inv.duplicate_count += 1
                inv.warnings.append(f"Duplicate SHA256: {path.name} == {seen_hashes[val.sha256]}")
            else:
                seen_hashes[val.sha256] = path.name

            meta = extract_metadata(path, val.detected_format)
            cls = classify_frame(
                path,
                str(path.relative_to(dataset_root)),
                val,
                meta,
                compute_pixel_stats=quick_pixel_stats,
            )
            roles[cls.role] += 1

            if cls.role == "raw_light":
                inv.raw_light_count += 1
            elif cls.role in ("stacked_linear", "calibrated_light", "registered_light"):
                inv.stacked_or_intermediate_count += 1
            elif cls.role in (
                "raw_dark",
                "raw_flat",
                "raw_bias",
                "master_dark",
                "master_flat",
                "master_bias",
            ):
                inv.calibration_frame_count += 1

            if meta.width and meta.height:
                dims_set.add(f"{meta.width}x{meta.height}")
            if meta.instrument:
                cams_set.add(meta.instrument)
            if meta.exposure_seconds is not None:
                exps_set.add(round(meta.exposure_seconds, 6))
            if meta.date_obs:
                sessions_set.add(meta.date_obs[:10])
            if meta.ra_deg is not None and meta.dec_deg is not None and cls.role == "raw_light":
                ra_vals.append(meta.ra_deg)
                dec_vals.append(meta.dec_deg)

            for w in cls.warnings:
                if w not in inv.warnings:
                    inv.warnings.append(w)

        inv.total_size_mb = round(inv.total_size_mb, 2)
        inv.dimensions = sorted(dims_set)
        inv.cameras = sorted(cams_set)
        inv.exposures_sec = sorted(exps_set)
        inv.sessions = sorted(sessions_set)
        inv.role_breakdown = dict(roles)
        if ra_vals and dec_vals:
            inv.mean_ra_deg = round(sum(ra_vals) / len(ra_vals), 5)
            inv.mean_dec_deg = round(sum(dec_vals) / len(dec_vals), 5)
            # Check internal pointing drift across lights
            max_drift = max(
                angular_separation_deg(inv.mean_ra_deg, inv.mean_dec_deg, r, d)
                for r, d in zip(ra_vals, dec_vals)
            )
            if max_drift > 0.35:
                inv.warnings.append(
                    f"Pointing drift detected within folder: max {max_drift:.2f}° from folder mean."
                )

        inventories.append(inv)

    # Coordinate-based alias clustering across science target folders
    science_invs = [i for i in inventories if i.raw_light_count > 0 and i.mean_ra_deg is not None]
    for i, a in enumerate(science_invs):
        for b in science_invs[i + 1 :]:
            sep = angular_separation_deg(a.mean_ra_deg, a.mean_dec_deg, b.mean_ra_deg, b.mean_dec_deg)  # type: ignore[arg-type]
            if sep <= 1.0:
                if b.folder_name not in a.aliases_detected:
                    a.aliases_detected.append(b.folder_name)
                if a.folder_name not in b.aliases_detected:
                    b.aliases_detected.append(a.folder_name)
                # Unify canonical target if one matches a known alias
                if a.canonical_target != b.canonical_target:
                    unified = sorted([a.canonical_target, b.canonical_target])[0]
                    a.canonical_target = unified
                    b.canonical_target = unified

    return {
        "dataset_root": str(dataset_root),
        "total_folders": len(inventories),
        "total_files": sum(i.total_files for i in inventories),
        "total_size_gb": round(sum(i.total_size_mb for i in inventories) / 1024.0, 2),
        "folders": [asdict(i) for i in inventories],
    }


def write_inventory_reports(report: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "dataset_inventory.json"
    csv_path = output_dir / "dataset_inventory.csv"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    fieldnames = [
        "folder_name",
        "canonical_target",
        "aliases_detected",
        "total_files",
        "raw_light_count",
        "stacked_or_intermediate_count",
        "calibration_frame_count",
        "ignored_cache_files",
        "duplicate_count",
        "total_size_mb",
        "dimensions",
        "cameras",
        "exposures_sec",
        "sessions",
        "mean_ra_deg",
        "mean_dec_deg",
        "warnings",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in report["folders"]:
            writer.writerow(
                {
                    k: ("; ".join(map(str, row[k])) if isinstance(row[k], list) else row[k])
                    for k in fieldnames
                }
            )

    return json_path, csv_path


if __name__ == "__main__":
    settings = get_settings()
    inv = scan_dataset(settings.resolved_dataset_root())
    out_dir = REPO_ROOT / "storage" / "reports"
    jp, cp = write_inventory_reports(inv, out_dir)
    print(f"Scanned {inv['total_folders']} folders ({inv['total_files']} FITS files, {inv['total_size_gb']} GB)")
    print(f"JSON: {jp}")
    print(f"CSV:  {cp}")
