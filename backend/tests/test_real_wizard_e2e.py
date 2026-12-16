"""End-to-end 9-stage FITS processing test using real Wizard_Nebula exposures and calibration masters."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.main import app
from app.worker import process_single_job


def test_real_wizard_nebula_e2e_pipeline() -> None:
    settings = get_settings()
    ds = settings.resolved_dataset_root()
    wizard_dir = ds / "Wizard_Nebula"
    cal_dir = ds / "Calibration_frames"
    if not wizard_dir.exists():
        return

    lights = sorted(wizard_dir.glob("*.fits"))[:5]
    assert len(lights) == 5

    with TestClient(app) as client:
        proj_resp = client.post(
            "/api/v1/projects",
            json={
                "name": "Wizard Nebula E2E Test",
                "input_mode": "folder",
                "target_hint": "Wizard Nebula",
                "processing_preference": "auto",
            },
        )
        assert proj_resp.status_code == 201
        project_id = proj_resp.json()["project_id"]

        try:
            # Upload 5 real Wizard_Nebula lights + all 3 masters (each with misleading IMAGETYP=LIGHT)
            for idx, lf in enumerate(lights):
                with lf.open("rb") as fh:
                    up = client.post(
                        f"/api/v1/projects/{project_id}/files",
                        data={"relative_path": f"Wizard_Nebula/{lf.name}", "role": "auto"},
                        files={"file": (lf.name, fh, "application/fits")},
                    )
                    assert up.status_code == 200, up.text
                    assert up.json()[0]["classified_role"] == "raw_light"

            for mf_name, expected_role in [
                ("Master_Bias.fit", "master_bias"),
                ("Master_Dark.fit", "master_dark"),
                ("Master_Flat.fit", "master_flat"),
            ]:
                mp = cal_dir / mf_name
                with mp.open("rb") as fh:
                    up = client.post(
                        f"/api/v1/projects/{project_id}/files",
                        data={"relative_path": f"Calibration_frames/{mf_name}", "role": "auto"},
                        files={"file": (mf_name, fh, "application/fits")},
                    )
                    assert up.status_code == 200, up.text
                    assert up.json()[0]["classified_role"] == expected_role

            # Analyze project
            an_resp = client.post(f"/api/v1/projects/{project_id}/analyze")
            assert an_resp.status_code == 200
            an = an_resp.json()
            assert an["selected_processing_route"] == "route_b_multi_raw_calibrated"
            assert an["readiness"] == "ready_for_full_calibration"
            assert an["calibration_matches"]["apply_dark"] is True
            assert an["calibration_matches"]["apply_flat"] is True
            assert an["calibration_matches"]["apply_bias_to_lights"] is False

            # Process via persistent worker pipeline
            proc_resp = client.post(
                f"/api/v1/projects/{project_id}/process",
                json={
                    "processing_preference": "auto",
                    "denoising_model": "auto",
                    "plate_solving": "disabled",
                    "preserve_linear_fits": True,
                },
            )
            assert proc_resp.status_code == 202
            job_id = proc_resp.json()["job_id"]

            final_status = process_single_job(job_id, settings=settings)
            assert final_status == "completed"

            res_resp = client.get(f"/api/v1/projects/{project_id}/results")
            assert res_resp.status_code == 200
            res_data = res_resp.json()
            kinds = {a["kind"] for a in res_data["artifacts"]}
            assert "original_preview" in kinds
            assert "pre_ai_stack_preview" in kinds
            assert "pre_ai_stack_fits" in kinds
            assert "restored_linear_fits" in kinds
            assert "final_png" in kinds
            assert "final_jpeg" in kinds
            assert "report_json" in kinds

            rep_resp = client.get(f"/api/v1/projects/{project_id}/report")
            assert rep_resp.status_code == 200
            rep = rep_resp.json()
            assert rep["exposure_counts"]["accepted"] == 5
            assert rep["image_characterization"]["star_count"] >= 20
            assert rep["final_output_dimensions"] == [3008, 3008, 3]
            assert isinstance(rep["before_after_metrics"], dict)
            assert rep["validation_outcome"]["accepted"] is True
            assert rep["validation_outcome"]["rolled_back"] is False
            assert rep["before_after_metrics"]["background_rms_change_pct"] > 0.0
        finally:
            client.delete(f"/api/v1/projects/{project_id}")
