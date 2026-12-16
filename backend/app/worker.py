"""Persistent background processing worker executing queued CosmoLens jobs."""

from __future__ import annotations

import json
import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# Ensure `backend/` is importable when executed directly
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings, get_settings
from app.database import get_session_factory, init_db
from app.models.entities import Artifact, ProcessingDecision, ProcessingJob, Project, ProjectFile
from app.processing.pipeline import JobCancelledError, execute_processing_pipeline
from app.services.analysis_service import db_files_to_analyzed_frames

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("cosmolens.worker")


def _write_heartbeat(settings: Settings, status_str: str = "idle", active_job: Optional[str] = None) -> None:
    hb_path = settings.resolved_storage_root() / "worker_heartbeat.json"
    hb_path.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "timestamp": time.time(),
                "status": status_str,
                "active_job_id": active_job,
            }
        ),
        encoding="utf-8",
    )


def process_single_job(job_id: str, settings: Optional[Settings] = None) -> str:
    """Execute one queued ProcessingJob synchronously (used by both worker loop and tests)."""
    cfg = settings or get_settings()
    init_db()
    factory = get_session_factory()

    with factory() as db:
        job = db.get(ProcessingJob, job_id)
        if not job:
            return "missing"
        if job.cancel_requested:
            job.status = "cancelled"
            job.finished_at = datetime.now(timezone.utc)
            db.commit()
            return "cancelled"

        proj = db.get(Project, job.project_id)
        if not proj:
            job.status = "failed"
            job.error = "Parent project not found."
            job.finished_at = datetime.now(timezone.utc)
            db.commit()
            return "failed"

        job.status = "running"
        job.started_at = datetime.now(timezone.utc)
        job.stage = "analysing_files"
        job.message = "Starting CosmoLens processing pipeline"
        proj.status = "processing"
        db.commit()

        files = db.query(ProjectFile).filter(ProjectFile.project_id == proj.id).all()
        analyzed_frames = db_files_to_analyzed_frames(files)
        job_config = json.loads(job.config_json or "{}")
        target_hint = proj.target_hint
        project_name = proj.name
        project_id = proj.id

    completed_stages: list[str] = []
    last_stage: Optional[str] = None

    def stage_cb(
        stage_name: str,
        msg: str,
        completed_frames: Optional[int],
        total_frames: Optional[int],
        progress: Optional[float],
    ) -> None:
        nonlocal last_stage
        if last_stage and last_stage != stage_name and last_stage not in completed_stages:
            completed_stages.append(last_stage)
        last_stage = stage_name

        with factory() as sdb:
            j = sdb.get(ProcessingJob, job_id)
            if j:
                j.stage = stage_name
                j.message = msg
                j.completed_frames = completed_frames
                j.total_frames = total_frames
                j.progress = progress
                j.completed_stages_json = json.dumps(completed_stages)
                sdb.commit()
        _write_heartbeat(cfg, "busy", job_id)

    def cancel_check() -> bool:
        with factory() as cdb:
            j = cdb.get(ProcessingJob, job_id)
            return bool(j and j.cancel_requested)

    try:
        out = execute_processing_pipeline(
            project_id=project_id,
            project_name=project_name,
            job_id=job_id,
            frames=analyzed_frames,
            target_hint=target_hint,
            job_config=job_config,
            settings=cfg,
            stage_cb=stage_cb,
            cancel_check=cancel_check,
        )

        if last_stage and last_stage not in completed_stages:
            completed_stages.append(last_stage)

        with factory() as fdb:
            j = fdb.get(ProcessingJob, job_id)
            p = fdb.get(Project, project_id)
            if j:
                j.status = "completed"
                j.stage = "completed"
                j.progress = 1.0
                j.message = "Processing completed and validated"
                j.warnings_json = json.dumps(out.warnings)
                j.completed_stages_json = json.dumps(completed_stages)
                j.finished_at = datetime.now(timezone.utc)
            if p:
                p.status = "completed"
                if out.identified_target:
                    p.identified_target = out.identified_target

            for art in out.artifacts:
                fdb.add(
                    Artifact(
                        project_id=project_id,
                        job_id=job_id,
                        kind=art["kind"],
                        filename=art["filename"],
                        file_path=art["file_path"],
                        mime_type=art["mime_type"],
                        size_bytes=art["size_bytes"],
                        metadata_json=json.dumps(art.get("metadata", {})),
                    )
                )
            for dec in out.decisions:
                fdb.add(
                    ProcessingDecision(
                        project_id=project_id,
                        job_id=job_id,
                        stage=str(dec.get("stage", "pipeline")),
                        decision_json=json.dumps(dec),
                    )
                )
            fdb.commit()
        return "completed"

    except JobCancelledError:
        with factory() as cdb:
            j = cdb.get(ProcessingJob, job_id)
            p = cdb.get(Project, project_id)
            if j:
                j.status = "cancelled"
                j.message = "Job cancelled"
                j.finished_at = datetime.now(timezone.utc)
            if p:
                p.status = "cancelled"
            cdb.commit()
        return "cancelled"

    except Exception as exc:
        logger.exception("Job %s failed: %s", job_id, exc)
        with factory() as edb:
            j = edb.get(ProcessingJob, job_id)
            p = edb.get(Project, project_id)
            if j:
                j.status = "failed"
                j.error = str(exc)
                j.message = f"Processing failed: {exc}"
                j.finished_at = datetime.now(timezone.utc)
            if p:
                p.status = "failed"
            edb.commit()
        return "failed"


def run_worker_loop(poll_interval_sec: float = 2.0) -> None:
    settings = get_settings()
    settings.ensure_storage_dirs()
    init_db()
    factory = get_session_factory()
    running = True

    def _stop_handler(_signum, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop_handler)
    signal.signal(signal.SIGTERM, _stop_handler)

    logger.info("CosmoLens persistent worker started (max_concurrent_jobs=%s)", settings.max_concurrent_jobs)
    while running:
        _write_heartbeat(settings, "idle", None)
        next_job_id: Optional[str] = None
        with factory() as db:
            queued = (
                db.query(ProcessingJob)
                .filter(ProcessingJob.status == "queued", ProcessingJob.cancel_requested.is_(False))
                .order_by(ProcessingJob.created_at.asc())
                .first()
            )
            if queued:
                next_job_id = queued.id

        if next_job_id:
            logger.info("Picked up job %s", next_job_id)
            _write_heartbeat(settings, "busy", next_job_id)
            result = process_single_job(next_job_id, settings=settings)
            logger.info("Finished job %s with status=%s", next_job_id, result)
        else:
            time.sleep(poll_interval_sec)

    logger.info("CosmoLens persistent worker stopped cleanly.")


if __name__ == "__main__":
    run_worker_loop()
