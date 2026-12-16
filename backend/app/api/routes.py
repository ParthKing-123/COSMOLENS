"""Versioned REST API endpoints (/api/v1) for CosmoLens."""

from __future__ import annotations

import asyncio
import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from app.ai.model_registry import ModelRegistry
from app.config import Settings, get_settings
from app.database import get_db
from app.ingestion.frame_classifier import classify_frame
from app.ingestion.file_validator import validate_file
from app.ingestion.metadata_extractor import extract_metadata
from app.integrations.graxpert_adapter import GraXpertAdapter
from app.integrations.siril_adapter import SirilAdapter
from app.models.entities import Artifact, ProcessingJob, Project, ProjectFile, UploadSession
from app.schemas.api_schemas import (
    ArtifactResponse,
    FileRoleUpdateRequest,
    JobResponse,
    ProcessRequest,
    ProjectCreate,
    ProjectFileResponse,
    ProjectResponse,
    UploadSessionCreate,
    UploadSessionResponse,
)
from app.services.analysis_service import analyze_project
from app.services.upload_service import assemble_chunked_upload, save_upload_file_stream

router = APIRouter(prefix="/api/v1")


def _worker_alive(settings: Settings) -> bool:
    hb_path = settings.resolved_storage_root() / "worker_heartbeat.json"
    if not hb_path.exists():
        return False
    try:
        data = json.loads(hb_path.read_text(encoding="utf-8"))
        ts = float(data.get("timestamp", 0.0))
        return (time.time() - ts) < 15.0
    except Exception:
        return False


def _job_to_response(job: ProcessingJob) -> JobResponse:
    elapsed = None
    if job.started_at:
        end = job.finished_at or datetime.now(timezone.utc)
        start_dt = job.started_at if job.started_at.tzinfo else job.started_at.replace(tzinfo=timezone.utc)
        end_dt = end if end.tzinfo else end.replace(tzinfo=timezone.utc)
        elapsed = round(max(0.0, (end_dt - start_dt).total_seconds()), 1)

    return JobResponse(
        job_id=job.id,
        project_id=job.project_id,
        status=job.status,
        stage=job.stage,
        progress=job.progress,
        completed_frames=job.completed_frames,
        total_frames=job.total_frames,
        message=job.message,
        warnings=json.loads(job.warnings_json or "[]"),
        completed_stages=json.loads(job.completed_stages_json or "[]"),
        error=job.error,
        elapsed_seconds=elapsed,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


def _file_to_response(pf: ProjectFile) -> ProjectFileResponse:
    return ProjectFileResponse(
        file_id=pf.id,
        project_id=pf.project_id,
        original_filename=pf.original_filename,
        relative_path=pf.relative_path,
        sha256=pf.sha256,
        file_size_bytes=pf.file_size_bytes,
        user_role=pf.user_role,
        detected_format=pf.detected_format,
        classified_role=pf.classified_role,
        confidence=pf.confidence,
        width=pf.width,
        height=pf.height,
        channels=pf.channels,
        is_color_cfa=pf.is_color_cfa,
        is_duplicate=pf.is_duplicate,
        group_id=pf.group_id,
        valid=pf.valid,
        error=pf.error,
        metadata=json.loads(pf.metadata_json or "{}"),
        warnings=json.loads(pf.warnings_json or "[]"),
    )


def _project_to_response(db: Session, proj: Project) -> ProjectResponse:
    file_cnt = db.query(ProjectFile).filter(ProjectFile.project_id == proj.id).count()
    latest_job = (
        db.query(ProcessingJob)
        .filter(ProcessingJob.project_id == proj.id)
        .order_by(ProcessingJob.created_at.desc())
        .first()
    )
    thumb = (
        db.query(Artifact)
        .filter(
            Artifact.project_id == proj.id,
            Artifact.kind.in_(["final_jpeg", "final_png", "analysis_preview"]),
        )
        .order_by(Artifact.created_at.desc())
        .first()
    )
    return ProjectResponse(
        project_id=proj.id,
        name=proj.name,
        input_mode=proj.input_mode,
        target_hint=proj.target_hint,
        processing_preference=proj.processing_preference,
        status=proj.status,
        identified_target=proj.identified_target,
        file_count=file_cnt,
        latest_job_id=latest_job.id if latest_job else None,
        thumbnail_artifact_id=thumb.id if thumb else None,
        created_at=proj.created_at,
        updated_at=proj.updated_at,
    )


@router.get("/health")
def get_health(settings: Settings = Depends(get_settings)) -> dict:
    return {
        "status": "ok",
        "api": "running",
        "worker": "running" if _worker_alive(settings) else "stopped",
        "app": settings.app_name,
    }


@router.get("/capabilities")
def get_capabilities(settings: Settings = Depends(get_settings)) -> dict:
    siril_caps = SirilAdapter(settings).check_capabilities()
    gx_caps = GraXpertAdapter(settings).check_model_availability()
    registry = ModelRegistry(settings)
    custom_ready, _ = registry.is_ready_for_inference()
    entry = registry.get_entry()

    device = "cpu"
    if settings.custom_model_enabled:
        try:
            import torch

            if torch.cuda.is_available():
                device = "cuda"
        except Exception:
            pass

    return {
        "siril": {
            "available": siril_caps["available"],
            "version": siril_caps["version"],
        },
        "graxpert": {
            "available": gx_caps["available"],
            "background_extraction": gx_caps["background_extraction"],
            "denoising": gx_caps["denoising"],
            "models_cached": gx_caps["models_cached"],
        },
        "astrometry": {
            "configured": settings.astrometry_configured(),
        },
        "custom_model": {
            "available": custom_ready,
            "validated": entry.validated,
            "version": entry.version,
        },
        "device": device,
        "worker_running": _worker_alive(settings),
    }


@router.post("/projects", response_model=ProjectResponse, status_code=status.HTTP_201_CREATED)
def create_project(payload: ProjectCreate, db: Session = Depends(get_db)) -> ProjectResponse:
    proj = Project(
        name=payload.name.strip(),
        input_mode=payload.input_mode,
        target_hint=payload.target_hint.strip() if payload.target_hint else None,
        processing_preference=payload.processing_preference,
        status="created",
    )
    db.add(proj)
    db.commit()
    db.refresh(proj)
    return _project_to_response(db, proj)


@router.get("/projects", response_model=list[ProjectResponse])
def list_projects(db: Session = Depends(get_db)) -> list[ProjectResponse]:
    projects = db.query(Project).order_by(Project.created_at.desc()).all()
    return [_project_to_response(db, p) for p in projects]


@router.get("/projects/{project_id}", response_model=ProjectResponse)
def get_project(project_id: str, db: Session = Depends(get_db)) -> ProjectResponse:
    proj = db.get(Project, project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    return _project_to_response(db, proj)


@router.delete("/projects/{project_id}", status_code=status.HTTP_200_OK)
def delete_project(
    project_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    proj = db.get(Project, project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")

    active_jobs = (
        db.query(ProcessingJob)
        .filter(
            ProcessingJob.project_id == project_id,
            ProcessingJob.status.in_(["queued", "running"]),
        )
        .all()
    )
    siril = SirilAdapter(settings)
    gx = GraXpertAdapter(settings)
    for job in active_jobs:
        job.cancel_requested = True
        job.status = "cancelled"
        job.message = "Cancelled due to project deletion"
        siril.cancel_process(job.id)
        gx.cancel_process(job.id)
    db.commit()

    for root_dir in (settings.uploads_dir, settings.workspaces_dir, settings.outputs_dir):
        target = (root_dir / project_id).resolve()
        if target.exists() and target.is_relative_to(root_dir.resolve()):
            shutil.rmtree(target, ignore_errors=True)

    for rep in settings.reports_dir.glob(f"{project_id}_*_report.json"):
        rep.unlink(missing_ok=True)

    db.delete(proj)
    db.commit()
    return {"deleted": True, "project_id": project_id}


@router.post("/projects/{project_id}/files", response_model=list[ProjectFileResponse])
async def upload_project_file(
    project_id: str,
    file: UploadFile = File(...),
    relative_path: Optional[str] = Form(default=None),
    role: str = Form(default="auto"),
    checksum: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> list[ProjectFileResponse]:
    proj = db.get(Project, project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")

    try:
        created = await save_upload_file_stream(
            db,
            project_id=project_id,
            upload=file,
            relative_path=relative_path,
            user_role=role,
            expected_sha256=checksum,
            settings=settings,
        )
        proj.status = "uploading"
        db.commit()
        return [_file_to_response(pf) for pf in created]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/projects/{project_id}/files", response_model=list[ProjectFileResponse])
def list_project_files(project_id: str, db: Session = Depends(get_db)) -> list[ProjectFileResponse]:
    proj = db.get(Project, project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    files = (
        db.query(ProjectFile)
        .filter(ProjectFile.project_id == project_id)
        .order_by(ProjectFile.created_at.asc())
        .all()
    )
    return [_file_to_response(f) for f in files]


@router.patch("/projects/{project_id}/files/{file_id}", response_model=ProjectFileResponse)
def update_project_file_role(
    project_id: str,
    file_id: str,
    payload: FileRoleUpdateRequest,
    db: Session = Depends(get_db),
) -> ProjectFileResponse:
    pf = db.get(ProjectFile, file_id)
    if not pf or pf.project_id != project_id:
        raise HTTPException(status_code=404, detail="Project file not found.")

    pf.user_role = payload.user_role
    stored = Path(pf.stored_path)
    if stored.exists():
        val = validate_file(stored)
        meta = extract_metadata(stored, val.detected_format) if val.valid else None
        if meta is not None:
            cls = classify_frame(stored, pf.relative_path, val, meta, user_role=payload.user_role)
            pf.classified_role = cls.role
            pf.confidence = cls.confidence
    db.commit()
    db.refresh(pf)
    return _file_to_response(pf)


@router.delete("/projects/{project_id}/files/{file_id}")
def delete_project_file(project_id: str, file_id: str, db: Session = Depends(get_db)) -> dict:
    pf = db.get(ProjectFile, file_id)
    if not pf or pf.project_id != project_id:
        raise HTTPException(status_code=404, detail="Project file not found.")
    Path(pf.stored_path).unlink(missing_ok=True)
    db.delete(pf)
    db.commit()
    return {"deleted": True, "file_id": file_id}


# Resumable Chunked Upload Endpoints
@router.post("/uploads", response_model=UploadSessionResponse, status_code=status.HTTP_201_CREATED)
def create_upload_session(
    payload: UploadSessionCreate,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> UploadSessionResponse:
    proj = db.get(Project, payload.project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")

    max_bytes = settings.max_file_size_mb * 1024 * 1024
    if payload.total_size_bytes > max_bytes:
        raise HTTPException(
            status_code=400,
            detail=f"File size exceeds MAX_FILE_SIZE_MB ({settings.max_file_size_mb} MiB).",
        )

    chunk_size = payload.chunk_size_bytes or (settings.upload_chunk_size_mb * 1024 * 1024)
    chunk_size = max(64 * 1024, min(chunk_size, 32 * 1024 * 1024))
    total_chunks = int(math.ceil(payload.total_size_bytes / float(chunk_size)))

    sess = UploadSession(
        project_id=payload.project_id,
        filename=Path(payload.filename).name,
        relative_path=payload.relative_path or Path(payload.filename).name,
        user_role=payload.user_role,
        total_size_bytes=payload.total_size_bytes,
        chunk_size_bytes=chunk_size,
        total_chunks=total_chunks,
        expected_sha256=payload.expected_sha256,
    )
    db.add(sess)
    db.commit()
    db.refresh(sess)
    return UploadSessionResponse(
        upload_id=sess.id,
        project_id=sess.project_id,
        filename=sess.filename,
        relative_path=sess.relative_path,
        total_size_bytes=sess.total_size_bytes,
        chunk_size_bytes=sess.chunk_size_bytes,
        total_chunks=sess.total_chunks,
        received_chunks=[],
        status=sess.status,
    )


@router.put("/uploads/{upload_id}/chunks/{index}")
async def upload_chunk(
    upload_id: str,
    index: int,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    sess = db.get(UploadSession, upload_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Upload session not found.")
    if index < 0 or index >= sess.total_chunks:
        raise HTTPException(status_code=400, detail=f"Chunk index {index} out of range [0, {sess.total_chunks}).")

    chunk_dir = settings.uploads_dir / "chunks" / sess.id
    chunk_dir.mkdir(parents=True, exist_ok=True)
    part_path = chunk_dir / f"chunk_{index:06d}.part"

    body = await request.body()
    if len(body) > sess.chunk_size_bytes:
        raise HTTPException(status_code=400, detail="Chunk exceeds declared chunk_size_bytes.")
    part_path.write_bytes(body)

    received = set(json.loads(sess.received_chunks_json))
    received.add(index)
    sess.received_chunks_json = json.dumps(sorted(received))
    db.commit()
    return {"upload_id": sess.id, "index": index, "received_count": len(received), "total_chunks": sess.total_chunks}


@router.get("/uploads/{upload_id}", response_model=UploadSessionResponse)
def get_upload_session(upload_id: str, db: Session = Depends(get_db)) -> UploadSessionResponse:
    sess = db.get(UploadSession, upload_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Upload session not found.")
    return UploadSessionResponse(
        upload_id=sess.id,
        project_id=sess.project_id,
        filename=sess.filename,
        relative_path=sess.relative_path,
        total_size_bytes=sess.total_size_bytes,
        chunk_size_bytes=sess.chunk_size_bytes,
        total_chunks=sess.total_chunks,
        received_chunks=json.loads(sess.received_chunks_json),
        status=sess.status,
        assembled_file_id=sess.assembled_file_id,
    )


@router.post("/uploads/{upload_id}/complete", response_model=ProjectFileResponse)
def complete_upload_session(
    upload_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ProjectFileResponse:
    sess = db.get(UploadSession, upload_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Upload session not found.")
    if sess.status == "completed" and sess.assembled_file_id:
        existing = db.get(ProjectFile, sess.assembled_file_id)
        if existing:
            return _file_to_response(existing)

    try:
        pf = assemble_chunked_upload(db, sess, settings=settings)
        return _file_to_response(pf)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# Analysis Endpoints
@router.post("/projects/{project_id}/analyze")
def run_project_analysis(
    project_id: str,
    selected_group_id: Optional[str] = None,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    proj = db.get(Project, project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    return analyze_project(db, proj, selected_group_id=selected_group_id, settings=settings)


@router.get("/projects/{project_id}/analysis")
def get_project_analysis(
    project_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    proj = db.get(Project, project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    if proj.analysis_json:
        return json.loads(proj.analysis_json)
    return analyze_project(db, proj, settings=settings)


# Processing & Job Endpoints
@router.post("/projects/{project_id}/process", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
def start_processing(
    project_id: str,
    payload: ProcessRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> JobResponse:
    proj = db.get(Project, project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")

    files = db.query(ProjectFile).filter(ProjectFile.project_id == project_id, ProjectFile.valid.is_(True)).all()
    if not files:
        raise HTTPException(status_code=400, detail="Project has no valid uploaded files to process.")

    # Verify disk headroom before queuing heavy processing
    disk = shutil.disk_usage(settings.resolved_storage_root())
    if disk.free < 1.0 * (1024**3):
        raise HTTPException(status_code=507, detail="Insufficient free storage (< 1 GiB) to start processing job.")

    job = ProcessingJob(
        project_id=project_id,
        status="queued",
        stage="queued",
        message="Job queued for persistent processing worker",
        config_json=json.dumps(payload.model_dump()),
    )
    proj.status = "queued"
    db.add(job)
    db.commit()
    db.refresh(job)
    return _job_to_response(job)


@router.get("/jobs/{job_id}", response_model=JobResponse)
def get_job_status(job_id: str, db: Session = Depends(get_db)) -> JobResponse:
    job = db.get(ProcessingJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return _job_to_response(job)


@router.post("/jobs/{job_id}/cancel", response_model=JobResponse)
def cancel_job(
    job_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> JobResponse:
    job = db.get(ProcessingJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.status in ("completed", "failed", "cancelled"):
        return _job_to_response(job)

    job.cancel_requested = True
    if job.status == "queued":
        job.status = "cancelled"
        job.message = "Cancelled before execution"
        job.finished_at = datetime.now(timezone.utc)
    else:
        job.message = "Cancellation requested; terminating active processes"
        SirilAdapter(settings).cancel_process(job_id)
        GraXpertAdapter(settings).cancel_process(job_id)
    db.commit()
    db.refresh(job)
    return _job_to_response(job)


@router.post("/jobs/{job_id}/retry", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
def retry_job(job_id: str, db: Session = Depends(get_db)) -> JobResponse:
    old = db.get(ProcessingJob, job_id)
    if not old:
        raise HTTPException(status_code=404, detail="Job not found.")
    if old.status not in ("failed", "cancelled"):
        raise HTTPException(status_code=400, detail=f"Cannot retry job in status '{old.status}'.")

    new_job = ProcessingJob(
        project_id=old.project_id,
        status="queued",
        stage="queued",
        message=f"Retrying from previous job {old.id}",
        config_json=old.config_json,
    )
    db.add(new_job)
    db.commit()
    db.refresh(new_job)
    return _job_to_response(new_job)


@router.get("/jobs/{job_id}/events")
async def stream_job_events(job_id: str, db: Session = Depends(get_db)) -> StreamingResponse:
    job = db.get(ProcessingJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    async def event_stream():
        from app.database import get_session_factory

        factory = get_session_factory()
        while True:
            with factory() as session:
                current = session.get(ProcessingJob, job_id)
                if not current:
                    break
                payload = _job_to_response(current).model_dump(mode="json")
                yield f"data: {json.dumps(payload)}\n\n"
                if current.status in ("completed", "failed", "cancelled"):
                    break
            await asyncio.sleep(1.5)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# Results, Reports & Authorized Artifact Streaming
@router.get("/projects/{project_id}/results")
def get_project_results(project_id: str, db: Session = Depends(get_db)) -> dict:
    proj = db.get(Project, project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")

    latest_job = (
        db.query(ProcessingJob)
        .filter(ProcessingJob.project_id == project_id)
        .order_by(ProcessingJob.created_at.desc())
        .first()
    )
    arts_query = db.query(Artifact).filter(Artifact.project_id == project_id)
    if latest_job:
        arts_query = arts_query.filter(
            (Artifact.job_id == latest_job.id) | (Artifact.job_id.is_(None))
        )
    arts = arts_query.order_by(Artifact.created_at.asc()).all()

    artifacts_out = [
        ArtifactResponse(
            artifact_id=a.id,
            kind=a.kind,
            filename=a.filename,
            mime_type=a.mime_type,
            size_bytes=a.size_bytes,
            url=f"/api/v1/artifacts/{a.id}",
            metadata=json.loads(a.metadata_json or "{}"),
        ).model_dump()
        for a in arts
    ]
    by_kind = {a["kind"]: a for a in artifacts_out}

    return {
        "project_id": project_id,
        "project_name": proj.name,
        "status": proj.status,
        "identified_target": proj.identified_target,
        "latest_job": _job_to_response(latest_job).model_dump(mode="json") if latest_job else None,
        "artifacts": artifacts_out,
        "comparisons": {
            "original_preview": by_kind.get("original_preview"),
            "pre_ai_stack_preview": by_kind.get("pre_ai_stack_preview"),
            "final_preview": by_kind.get("final_png") or by_kind.get("final_jpeg"),
        },
    }


@router.get("/projects/{project_id}/report")
def get_project_report(project_id: str, db: Session = Depends(get_db)) -> dict:
    proj = db.get(Project, project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")

    rep_art = (
        db.query(Artifact)
        .filter(Artifact.project_id == project_id, Artifact.kind == "report_json")
        .order_by(Artifact.created_at.desc())
        .first()
    )
    if not rep_art or not Path(rep_art.file_path).exists():
        raise HTTPException(status_code=404, detail="Processing report not yet available.")
    return json.loads(Path(rep_art.file_path).read_text(encoding="utf-8"))


@router.get("/artifacts/{artifact_id}")
def download_artifact(
    artifact_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> FileResponse:
    art = db.get(Artifact, artifact_id)
    if not art:
        raise HTTPException(status_code=404, detail="Artifact not found.")

    file_path = Path(art.file_path).resolve()
    storage_root = settings.resolved_storage_root().resolve()
    if not file_path.is_relative_to(storage_root) or not file_path.exists():
        raise HTTPException(status_code=404, detail="Artifact file unavailable.")

    return FileResponse(
        path=str(file_path),
        media_type=art.mime_type,
        filename=art.filename,
    )
