"""End-to-end API, chunked upload, worker execution, and report generation tests."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.main import app
from app.worker import process_single_job


def test_api_health_capabilities_and_chunked_upload_and_rendered_pipeline(tmp_path: Path) -> None:
    settings = get_settings()
    with TestClient(app) as client:
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["api"] == "running"

        c = client.get("/api/v1/capabilities")
        assert c.status_code == 200
        assert "siril" in c.json()
        assert c.json()["custom_model"]["validated"] is False

        # Create project
        p_resp = client.post(
            "/api/v1/projects",
            json={
                "name": "Night Sky Test",
                "input_mode": "single",
                "target_hint": "Milky Way",
                "processing_preference": "auto",
            },
        )
        assert p_resp.status_code == 201
        project_id = p_resp.json()["project_id"]

        # Create synthetic night-sky JPEG with stars + subtle horizon + sky gradient
        rng = np.random.default_rng(12)
        yy, xx = np.mgrid[:256, :256]
        sky = np.stack(
            [
                20.0 + 0.08 * yy + rng.normal(0, 4, (256, 256)),
                22.0 + 0.06 * yy + rng.normal(0, 4, (256, 256)),
                35.0 + 0.05 * yy + rng.normal(0, 4, (256, 256)),
            ],
            axis=-1,
        )
        for _ in range(25):
            sx, sy = rng.uniform(20, 236), rng.uniform(20, 160)
            star = 200.0 * np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.4**2)))
            sky += star[..., np.newaxis]
        sky[200:, :, :] = 8.0  # dark foreground horizon
        jpg_path = tmp_path / "night.jpg"
        Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8), mode="RGB").save(jpg_path, format="JPEG")
        raw_bytes = jpg_path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()

        # Upload via resumable chunked session
        sess_resp = client.post(
            "/api/v1/uploads",
            json={
                "project_id": project_id,
                "filename": "night.jpg",
                "relative_path": "night.jpg",
                "total_size_bytes": len(raw_bytes),
                "chunk_size_bytes": 65536,
                "expected_sha256": sha,
            },
        )
        assert sess_resp.status_code == 201
        upload_id = sess_resp.json()["upload_id"]
        total_chunks = sess_resp.json()["total_chunks"]
        assert total_chunks >= 1

        chunk_sz = sess_resp.json()["chunk_size_bytes"]
        for idx in range(total_chunks):
            chunk_data = raw_bytes[idx * chunk_sz : (idx + 1) * chunk_sz]
            put_r = client.put(f"/api/v1/uploads/{upload_id}/chunks/{idx}", content=chunk_data)
            assert put_r.status_code == 200

        comp_r = client.post(f"/api/v1/uploads/{upload_id}/complete")
        assert comp_r.status_code == 200
        assert comp_r.json()["classified_role"] == "rendered_image"

        # Analyze
        an_r = client.post(f"/api/v1/projects/{project_id}/analyze")
        assert an_r.status_code == 200
        an_data = an_r.json()
        assert an_data["selected_processing_route"] == "route_e_single_rendered"
        assert an_data["readiness"] == "image_restoration_only"

        # Queue job
        proc_r = client.post(
            f"/api/v1/projects/{project_id}/process",
            json={"processing_preference": "auto", "plate_solving": "disabled"},
        )
        assert proc_r.status_code == 202
        job_id = proc_r.json()["job_id"]

        # Execute job via worker helper
        final_status = process_single_job(job_id, settings=settings)
        assert final_status == "completed"

        job_r = client.get(f"/api/v1/jobs/{job_id}")
        assert job_r.status_code == 200
        assert job_r.json()["status"] == "completed"

        res_r = client.get(f"/api/v1/projects/{project_id}/results")
        assert res_r.status_code == 200
        kinds = {a["kind"] for a in res_r.json()["artifacts"]}
        assert "final_png" in kinds
        assert "final_jpeg" in kinds
        assert "restored_linear_fits" not in kinds  # Never invent FITS from JPEG

        rep_r = client.get(f"/api/v1/projects/{project_id}/report")
        assert rep_r.status_code == 200
        assert rep_r.json()["processing_route"] == "route_e_single_rendered"

        final_art_id = res_r.json()["comparisons"]["final_preview"]["artifact_id"]
        dl_r = client.get(f"/api/v1/artifacts/{final_art_id}")
        assert dl_r.status_code == 200
        assert len(dl_r.content) > 100

        # Cleanup project
        del_r = client.delete(f"/api/v1/projects/{project_id}")
        assert del_r.status_code == 200
