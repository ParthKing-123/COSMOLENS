"""Safe streamed upload handling, relative path sanitization, and chunked upload assembly."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Optional

from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.ingestion.file_validator import (
    compute_sha256,
    validate_and_extract_zip,
    validate_file,
)
from app.ingestion.frame_classifier import classify_frame
from app.ingestion.metadata_extractor import extract_metadata
from app.models.entities import ProjectFile, UploadSession

UNSAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._\-/]")


def sanitize_relative_path(raw_rel: Optional[str], fallback_name: str) -> str:
    candidate = (raw_rel or fallback_name or "upload.bin").replace("\\", "/").lstrip("/")
    parts = [p for p in candidate.split("/") if p and p not in (".", "..")]
    if not parts:
        parts = [Path(fallback_name).name or "upload.bin"]
    cleaned = [UNSAFE_SEGMENT_RE.sub("_", seg) for seg in parts]
    return "/".join(cleaned)


def ingest_stored_file(
    db: Session,
    *,
    project_id: str,
    stored_path: Path,
    original_filename: str,
    relative_path: str,
    user_role: str = "auto",
) -> ProjectFile:
    val = validate_file(stored_path)
    meta = extract_metadata(stored_path, val.detected_format) if val.valid else None

    if meta is not None:
        cls = classify_frame(
            stored_path,
            relative_path,
            val,
            meta,
            user_role=user_role,
            compute_pixel_stats=True,
        )
        role = cls.role
        conf = cls.confidence
        warnings = list(val.warnings) + list(meta.warnings) + list(cls.warnings)
        meta_dict = {
            "object_name": meta.object_name,
            "instrument": meta.instrument,
            "telescope": meta.telescope,
            "exposure_seconds": meta.exposure_seconds,
            "sensor_temp_c": meta.sensor_temp_c,
            "gain": meta.gain,
            "offset": meta.offset,
            "x_binning": meta.x_binning,
            "y_binning": meta.y_binning,
            "pixel_size_um": meta.pixel_size_um,
            "focal_length_mm": meta.focal_length_mm,
            "bayer_pattern": meta.bayer_pattern,
            "filter_name": meta.filter_name,
            "date_obs": meta.date_obs,
            "ra_deg": meta.ra_deg,
            "dec_deg": meta.dec_deg,
            "stack_count": meta.stack_count,
            "has_wcs": meta.has_wcs,
            "iso": meta.iso,
            "f_number": meta.f_number,
            "history": meta.history[:10],
            "classification_evidence": cls.evidence,
        }
    else:
        role = "unknown"
        conf = 0.0
        warnings = list(val.warnings)
        meta_dict = {}

    existing_dup = (
        db.query(ProjectFile)
        .filter(
            ProjectFile.project_id == project_id,
            ProjectFile.sha256 == val.sha256,
            ProjectFile.valid.is_(True),
        )
        .first()
    )
    is_dup = bool(val.valid and val.sha256 and existing_dup is not None)
    if is_dup:
        warnings.append(f"Exact duplicate of previously uploaded file '{existing_dup.relative_path}'.")

    pf = ProjectFile(
        project_id=project_id,
        original_filename=original_filename,
        relative_path=relative_path,
        stored_path=str(stored_path.resolve()),
        sha256=val.sha256,
        file_size_bytes=val.file_size_bytes,
        user_role=user_role,
        detected_format=val.detected_format,
        classified_role=role,
        confidence=conf,
        width=val.width,
        height=val.height,
        channels=val.channels,
        naxis=val.naxis,
        bitpix=val.bitpix,
        is_color_cfa=val.is_color_cfa,
        is_duplicate=is_dup,
        metadata_json=json.dumps(meta_dict),
        warnings_json=json.dumps(warnings),
        valid=val.valid,
        error=val.error,
    )
    db.add(pf)
    db.commit()
    db.refresh(pf)
    return pf


async def save_upload_file_stream(
    db: Session,
    *,
    project_id: str,
    upload: UploadFile,
    relative_path: Optional[str],
    user_role: str = "auto",
    expected_sha256: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> list[ProjectFile]:
    cfg = settings or get_settings()
    orig_name = Path(upload.filename or "upload.bin").name
    clean_rel = sanitize_relative_path(relative_path, orig_name)
    upload_dir = cfg.uploads_dir / project_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    internal_name = f"{uuid.uuid4().hex[:10]}_{Path(clean_rel).name}"
    dest = (upload_dir / internal_name).resolve()
    if not dest.is_relative_to(upload_dir.resolve()):
        raise ValueError("Invalid destination upload path.")

    max_bytes = cfg.max_file_size_mb * 1024 * 1024
    written = 0
    with dest.open("wb") as out:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                out.close()
                dest.unlink(missing_ok=True)
                raise ValueError(f"Uploaded file exceeds MAX_FILE_SIZE_MB ({cfg.max_file_size_mb} MiB).")
            out.write(chunk)

    if expected_sha256:
        actual = compute_sha256(dest)
        if actual.lower() != expected_sha256.strip().lower():
            dest.unlink(missing_ok=True)
            raise ValueError("SHA-256 checksum verification failed for uploaded file.")

    val = validate_file(dest)
    if val.valid and val.detected_format == "zip":
        extract_root = upload_dir / f"zip_{uuid.uuid4().hex[:8]}"
        try:
            extracted_paths = validate_and_extract_zip(dest, extract_root)
        finally:
            dest.unlink(missing_ok=True)
        created: list[ProjectFile] = []
        for ep in extracted_paths:
            rel_inside = ep.relative_to(extract_root).as_posix()
            created.append(
                ingest_stored_file(
                    db,
                    project_id=project_id,
                    stored_path=ep,
                    original_filename=ep.name,
                    relative_path=sanitize_relative_path(rel_inside, ep.name),
                    user_role=user_role,
                )
            )
        return created

    return [
        ingest_stored_file(
            db,
            project_id=project_id,
            stored_path=dest,
            original_filename=orig_name,
            relative_path=clean_rel,
            user_role=user_role,
        )
    ]


def assemble_chunked_upload(
    db: Session,
    session_obj: UploadSession,
    settings: Optional[Settings] = None,
) -> ProjectFile:
    cfg = settings or get_settings()
    chunk_dir = cfg.uploads_dir / "chunks" / session_obj.id
    received = sorted(set(json.loads(session_obj.received_chunks_json)))
    expected_indices = list(range(session_obj.total_chunks))
    if received != expected_indices:
        missing = [i for i in expected_indices if i not in received]
        raise ValueError(f"Missing chunks before assembly: {missing[:10]}")

    upload_dir = cfg.uploads_dir / session_obj.project_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    clean_rel = sanitize_relative_path(session_obj.relative_path, session_obj.filename)
    dest = upload_dir / f"{uuid.uuid4().hex[:10]}_{Path(clean_rel).name}"

    total_written = 0
    with dest.open("wb") as out:
        for idx in expected_indices:
            part = chunk_dir / f"chunk_{idx:06d}.part"
            data = part.read_bytes()
            total_written += len(data)
            out.write(data)

    if total_written != session_obj.total_size_bytes:
        dest.unlink(missing_ok=True)
        raise ValueError(
            f"Assembled size mismatch: got {total_written} bytes, expected {session_obj.total_size_bytes}."
        )

    if session_obj.expected_sha256:
        actual = compute_sha256(dest)
        if actual.lower() != session_obj.expected_sha256.strip().lower():
            dest.unlink(missing_ok=True)
            raise ValueError("Assembled file SHA-256 checksum mismatch.")

    # Clean chunk temp directory
    for p in chunk_dir.glob("*"):
        p.unlink(missing_ok=True)
    chunk_dir.rmdir()

    pf = ingest_stored_file(
        db,
        project_id=session_obj.project_id,
        stored_path=dest,
        original_filename=session_obj.filename,
        relative_path=clean_rel,
        user_role=session_obj.user_role,
    )
    session_obj.status = "completed"
    session_obj.assembled_file_id = pf.id
    db.commit()
    return pf
