"""Startup diagnostic command for CosmoLens backend environment and dependencies."""

from __future__ import annotations

import importlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

# Allow running directly as `python backend/scripts/diagnose.py`
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings


def _check_python_packages() -> dict[str, str | None]:
    packages = [
        "fastapi",
        "uvicorn",
        "pydantic",
        "sqlalchemy",
        "httpx",
        "numpy",
        "scipy",
        "astropy",
        "photutils",
        "ccdproc",
        "astroquery",
        "rawpy",
        "PIL",
        "cv2",
        "skimage",
        "torch",
        "safetensors",
    ]
    versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            mod = importlib.import_module(pkg)
            versions[pkg] = getattr(mod, "__version__", "installed")
        except Exception:
            versions[pkg] = None
    return versions


def _check_siril(executable: Path | None) -> dict:
    if not executable:
        return {"available": False, "executable": None, "version": None}
    try:
        proc = subprocess.run(
            [str(executable), "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            shell=False,
        )
        output = (proc.stdout or proc.stderr or "").strip()
        return {
            "available": proc.returncode == 0,
            "executable": str(executable),
            "version": output or None,
        }
    except Exception as exc:
        return {
            "available": False,
            "executable": str(executable),
            "version": None,
            "error": str(exc),
        }


def _check_graxpert(executable: Path | None) -> dict:
    if not executable:
        return {
            "available": False,
            "executable": None,
            "models_ready": False,
            "note": "GraXpert binary not found; classical fallback active.",
        }
    model_dirs = [
        Path.home() / "AppData" / "Local" / "GraXpert",
        Path.home() / ".local" / "share" / "GraXpert",
        Path.home() / ".cache" / "GraXpert",
    ]
    found_models = []
    for d in model_dirs:
        if d.exists():
            found_models.extend(str(p.name) for p in d.rglob("*") if p.is_file())
    return {
        "available": True,
        "executable": str(executable),
        "models_ready": len(found_models) > 0,
        "model_files_detected": len(found_models),
    }


def _check_torch_device() -> dict:
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
        return {
            "torch_version": torch.__version__,
            "cuda_available": cuda,
            "device": "cuda" if cuda else "cpu",
            "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
        }
    except Exception as exc:
        return {"torch_version": None, "cuda_available": False, "device": "cpu", "error": str(exc)}


def run_diagnostics() -> dict:
    settings = get_settings()
    storage_root = settings.resolved_storage_root()
    dataset_root = settings.resolved_dataset_root()
    disk = shutil.disk_usage(storage_root)

    ram_info: dict[str, float | None] = {"total_gb": None, "available_gb": None}
    try:
        import psutil

        vm = psutil.virtual_memory()
        ram_info = {
            "total_gb": round(vm.total / (1024**3), 2),
            "available_gb": round(vm.available / (1024**3), 2),
        }
    except Exception:
        pass

    custom_model_path = Path(settings.custom_model_path) if settings.custom_model_path else None
    custom_ready = bool(
        settings.custom_model_enabled and custom_model_path and custom_model_path.exists()
    )

    dataset_folders = (
        sorted([p.name for p in dataset_root.iterdir() if p.is_dir()])
        if dataset_root.exists()
        else []
    )

    return {
        "app": settings.app_name,
        "env": settings.app_env,
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "packages": _check_python_packages(),
        },
        "siril": _check_siril(settings.resolve_siril_executable()),
        "graxpert": _check_graxpert(settings.resolve_graxpert_executable()),
        "astrometry": {
            "configured": settings.astrometry_configured(),
            "base_url": settings.astrometry_base_url,
        },
        "dataset": {
            "root": str(dataset_root),
            "accessible": dataset_root.exists(),
            "folder_count": len(dataset_folders),
        },
        "system": {
            "ram": ram_info,
            "storage_free_gb": round(disk.free / (1024**3), 2),
            "storage_total_gb": round(disk.total / (1024**3), 2),
        },
        "pytorch": _check_torch_device(),
        "custom_model": {
            "enabled": settings.custom_model_enabled,
            "ready": custom_ready,
            "device": settings.custom_model_device,
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_diagnostics(), indent=2))
