"""End-to-end API, chunked upload, worker execution, and report generation tests."""

from __future__ import annotations

import hashlib
import sys
import time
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


def test_png_single_and_multi_jpeg_route_f_pipeline(tmp_path: Path) -> None:
    """Verify Route E (single PNG) and Route F (multiple aligned JPEGs) end-to-end."""
    settings = get_settings()
    rng = np.random.default_rng(99)
    yy, xx = np.mgrid[:256, :256]
    base_stars = np.zeros((256, 256, 3), dtype=np.float32)
    for _ in range(30):
        sx, sy = rng.uniform(24, 232), rng.uniform(24, 170)
        star = 190.0 * np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.4**2)))
        base_stars += star[..., np.newaxis]

    # 1. Single PNG (Route E)
    png_arr = np.clip(22.0 + base_stars + rng.normal(0, 5, (256, 256, 3)), 0, 255).astype(np.uint8)
    png_path = tmp_path / "astro_capture.png"
    Image.fromarray(png_arr, mode="RGB").save(png_path, format="PNG")

    with TestClient(app) as client:
        p1 = client.post(
            "/api/v1/projects",
            json={"name": "PNG Single Test", "input_mode": "single", "processing_preference": "auto"},
        )
        assert p1.status_code == 201
        pid1 = p1.json()["project_id"]
        try:
            with png_path.open("rb") as fh:
                up = client.post(
                    f"/api/v1/projects/{pid1}/files",
                    data={"relative_path": "astro_capture.png", "role": "auto"},
                    files={"file": ("astro_capture.png", fh, "image/png")},
                )
                assert up.status_code == 200
                assert up.json()[0]["detected_format"] == "png"
                assert up.json()[0]["classified_role"] == "rendered_image"

            an1 = client.post(f"/api/v1/projects/{pid1}/analyze").json()
            assert an1["selected_processing_route"] == "route_e_single_rendered"

            job1 = client.post(
                f"/api/v1/projects/{pid1}/process",
                json={"processing_preference": "auto", "plate_solving": "disabled"},
            ).json()["job_id"]
            assert process_single_job(job1, settings=settings) == "completed"
            rep1 = client.get(f"/api/v1/projects/{pid1}/report").json()
            assert rep1["input_format"] == "png"
            assert rep1["processing_route"] == "route_e_single_rendered"
            assert rep1["validation_outcome"]["accepted"] is True
            assert rep1["validation_outcome"]["rolled_back"] is False
        finally:
            client.delete(f"/api/v1/projects/{pid1}")

        # 2. Multiple JPEGs (Route F)
        p2 = client.post(
            "/api/v1/projects",
            json={"name": "Multi JPEG Folder Test", "input_mode": "folder", "processing_preference": "auto"},
        )
        assert p2.status_code == 201
        pid2 = p2.json()["project_id"]
        try:
            for idx in range(3):
                frame_arr = np.clip(
                    24.0 + np.roll(base_stars, shift=idx * 2, axis=1) + rng.normal(0, 6, (256, 256, 3)),
                    0,
                    255,
                ).astype(np.uint8)
                jp = tmp_path / f"burst_{idx}.jpg"
                Image.fromarray(frame_arr, mode="RGB").save(jp, format="JPEG")
                with jp.open("rb") as fh:
                    up = client.post(
                        f"/api/v1/projects/{pid2}/files",
                        data={"relative_path": f"burst/{jp.name}", "role": "auto"},
                        files={"file": (jp.name, fh, "image/jpeg")},
                    )
                    assert up.status_code == 200

            an2 = client.post(f"/api/v1/projects/{pid2}/analyze").json()
            assert an2["selected_processing_route"] == "route_f_multi_rendered"
            assert an2["file_inventory"]["light_frame_count"] == 3

            job2 = client.post(
                f"/api/v1/projects/{pid2}/process",
                json={"processing_preference": "auto", "plate_solving": "disabled"},
            ).json()["job_id"]
            assert process_single_job(job2, settings=settings) == "completed"
            rep2 = client.get(f"/api/v1/projects/{pid2}/report").json()
            assert rep2["processing_route"] == "route_f_multi_rendered"
            assert rep2["exposure_counts"]["accepted"] == 3
            assert rep2["validation_outcome"]["accepted"] is True
            assert rep2["validation_outcome"]["rolled_back"] is False
        finally:
            client.delete(f"/api/v1/projects/{pid2}")


def test_large_hazy_smartphone_jpeg_fast_and_archived(tmp_path: Path) -> None:
    """Verify high-res hazy JPEG sky enhancement runs quickly, passes quality gate, and archives outputs."""
    archive_dir = tmp_path / "processed images"
    settings = get_settings().model_copy(update={"processed_images_dir": archive_dir})

    rng = np.random.default_rng(123)
    h, w = 1536, 2048
    yy, xx = np.mgrid[:h, :w]
    # Simulate blue/orange light-polluted night sky gradient + noise + crisp stars
    sky = np.zeros((h, w, 3), dtype=np.float32)
    sky[..., 0] = 36.0 + 30.0 * (yy / h)
    sky[..., 1] = 48.0 + 22.0 * (yy / h)
    sky[..., 2] = 74.0 + 16.0 * (1.0 - xx / w)
    for _ in range(80):
        sx = float(rng.uniform(40, w - 40))
        sy = float(rng.uniform(40, h - 40))
        amp = float(rng.uniform(110.0, 200.0))
        star = amp * np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.8**2)))
        sky += star[..., np.newaxis]

    arr = np.clip(sky + rng.normal(0.0, 6.5, (h, w, 3)), 0, 255).astype(np.uint8)
    jpg_path = tmp_path / "hazy_pleiades.jpg"
    Image.fromarray(arr, mode="RGB").save(jpg_path, format="JPEG", quality=92)

    with TestClient(app) as client:
        p = client.post(
            "/api/v1/projects",
            json={"name": "Hazy Night Sky", "input_mode": "single", "processing_preference": "auto"},
        )
        assert p.status_code == 201
        pid = p.json()["project_id"]
        try:
            with jpg_path.open("rb") as fh:
                up = client.post(
                    f"/api/v1/projects/{pid}/files",
                    data={"relative_path": "hazy_pleiades.jpg", "role": "auto"},
                    files={"file": ("hazy_pleiades.jpg", fh, "image/jpeg")},
                )
                assert up.status_code == 200

            an = client.post(f"/api/v1/projects/{pid}/analyze").json()
            assert an["selected_processing_route"] == "route_e_single_rendered"

            job_id = client.post(
                f"/api/v1/projects/{pid}/process",
                json={"processing_preference": "auto", "plate_solving": "disabled"},
            ).json()["job_id"]

            t0 = time.monotonic()
            status = process_single_job(job_id, settings=settings)
            elapsed = time.monotonic() - t0
            assert status == "completed"
            assert elapsed < 30.0

            rep = client.get(f"/api/v1/projects/{pid}/report").json()
            assert rep["validation_outcome"]["accepted"] is True
            assert rep["validation_outcome"]["rolled_back"] is False
            assert rep["before_after_metrics"]["background_rms_change_pct"] > 5.0

            archived_runs = [d for d in archive_dir.iterdir() if d.is_dir()]
            assert len(archived_runs) == 1
            saved_names = {f.name for f in archived_runs[0].iterdir()}
            assert "cosmolens_final.png" in saved_names
            assert "cosmolens_final.jpg" in saved_names
        finally:
            client.delete(f"/api/v1/projects/{pid}")

