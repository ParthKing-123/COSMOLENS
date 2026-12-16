"""Integration tests for Siril 1.4+ detection, script execution, and real stacking."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.calibration.calibration_plan import CalibrationPlan
from app.config import get_settings
from app.integrations.siril_adapter import SirilAdapter


def test_siril_detection_and_capabilities() -> None:
    adapter = SirilAdapter(get_settings())
    caps = adapter.check_capabilities()
    assert caps["available"] is True
    assert "siril" in (caps["version"] or "").lower()


def test_siril_wizard_nebula_subset_stack(tmp_path: Path) -> None:
    settings = get_settings()
    ds = settings.resolved_dataset_root()
    wizard_dir = ds / "Wizard_Nebula"
    cal_dir = ds / "Calibration_frames"
    if not wizard_dir.exists():
        return

    lights = sorted(wizard_dir.glob("*.fits"))[:3]
    assert len(lights) == 3

    plan = CalibrationPlan(
        use_dark=True,
        use_flat=True,
        use_bias_on_lights=False,
        use_bias_on_flat=False,
        master_dark_path=cal_dir / "Master_Dark.fit",
        master_flat_path=cal_dir / "Master_Flat.fit",
        methodology="(Raw Light - MasterDark) / NormalizedFlat",
    )

    adapter = SirilAdapter(settings)
    res = adapter.run_full_stack_pipeline(
        workspace=tmp_path / "siril_ws",
        light_files=lights,
        plan=plan,
        is_cfa=True,
    )
    assert res.success, f"Siril stack failed: {res.error}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert res.output_fits is not None and res.output_fits.exists()
    assert res.verified_shape == (3, 3008, 3008)
