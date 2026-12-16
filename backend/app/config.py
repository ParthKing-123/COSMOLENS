"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import re
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = REPO_ROOT / ".env"


class Settings(BaseSettings):
    """Centralized settings for CosmoLens API, worker, and scientific adapters."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE) if ENV_FILE.exists() else None,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(default="CosmoLens", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")

    database_url: str = Field(default="sqlite:///./storage/cosmolens.db", alias="DATABASE_URL")
    dataset_root: Path = Field(
        default=REPO_ROOT / "Dataset" / "Cosmothon_2026_Dataset",
        alias="DATASET_ROOT",
    )
    processed_images_dir: Path = Field(
        default=REPO_ROOT / "Dataset" / "processed images",
        alias="PROCESSED_IMAGES_DIR",
    )
    storage_root: Path = Field(default=REPO_ROOT / "storage", alias="STORAGE_ROOT")

    siril_executable: str = Field(default="", alias="SIRIL_EXECUTABLE")
    siril_timeout_seconds: int = Field(default=600, alias="SIRIL_TIMEOUT_SECONDS")
    siril_max_concurrent_jobs: int = Field(default=1, alias="SIRIL_MAX_CONCURRENT_JOBS")

    graxpert_executable: str = Field(default="", alias="GRAXPERT_EXECUTABLE")
    graxpert_gpu: bool = Field(default=False, alias="GRAXPERT_GPU")
    graxpert_background_model_version: str = Field(
        default="", alias="GRAXPERT_BACKGROUND_MODEL_VERSION"
    )
    graxpert_denoise_model_version: str = Field(
        default="", alias="GRAXPERT_DENOISE_MODEL_VERSION"
    )
    graxpert_batch_size: int = Field(default=2, alias="GRAXPERT_BATCH_SIZE")
    graxpert_timeout_seconds: int = Field(default=600, alias="GRAXPERT_TIMEOUT_SECONDS")

    astrometry_api_key: str = Field(default="", alias="ASTROMETRY_API_KEY")
    astrometry_base_url: str = Field(
        default="https://nova.astrometry.net", alias="ASTROMETRY_BASE_URL"
    )
    astrometry_timeout_seconds: int = Field(default=180, alias="ASTROMETRY_TIMEOUT_SECONDS")

    custom_model_enabled: bool = Field(default=False, alias="CUSTOM_MODEL_ENABLED")
    custom_model_path: str = Field(default="", alias="CUSTOM_MODEL_PATH")
    custom_model_device: str = Field(default="auto", alias="CUSTOM_MODEL_DEVICE")

    max_file_size_mb: int = Field(default=256, alias="MAX_FILE_SIZE_MB")
    max_project_size_gb: float = Field(default=4.0, alias="MAX_PROJECT_SIZE_GB")
    max_concurrent_jobs: int = Field(default=1, alias="MAX_CONCURRENT_JOBS")
    upload_chunk_size_mb: int = Field(default=8, alias="UPLOAD_CHUNK_SIZE_MB")
    max_rendered_dim: int = Field(default=0, alias="MAX_RENDERED_DIM")
    job_timeout_seconds: int = Field(default=600, alias="JOB_TIMEOUT_SECONDS")

    quality_gate_max_retries: int = Field(default=3, alias="QUALITY_GATE_MAX_RETRIES")

    def resolved_storage_root(self) -> Path:
        p = Path(self.storage_root)
        return p if p.is_absolute() else (REPO_ROOT / p).resolve()

    def resolved_dataset_root(self) -> Path:
        p = Path(self.dataset_root)
        return p if p.is_absolute() else (REPO_ROOT / p).resolve()

    def resolved_processed_images_dir(self) -> Path:
        p = Path(self.processed_images_dir)
        return p if p.is_absolute() else (REPO_ROOT / p).resolve()

    def resolved_database_url(self) -> str:
        url = self.database_url
        if url.startswith("sqlite:///./"):
            rel = url[len("sqlite:///./") :]
            abs_path = (REPO_ROOT / rel).resolve()
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{abs_path.as_posix()}"
        return url

    @property
    def uploads_dir(self) -> Path:
        return self.resolved_storage_root() / "uploads"

    @property
    def workspaces_dir(self) -> Path:
        return self.resolved_storage_root() / "workspaces"

    @property
    def outputs_dir(self) -> Path:
        return self.resolved_storage_root() / "outputs"

    @property
    def reports_dir(self) -> Path:
        return self.resolved_storage_root() / "reports"

    def ensure_storage_dirs(self) -> None:
        for d in (
            self.resolved_storage_root(),
            self.uploads_dir,
            self.workspaces_dir,
            self.outputs_dir,
            self.reports_dir,
            self.resolved_processed_images_dir(),
        ):
            d.mkdir(parents=True, exist_ok=True)

    def resolve_siril_executable(self) -> Optional[Path]:
        candidates = []
        if self.siril_executable:
            candidates.append(Path(self.siril_executable))
        for name in ("siril-cli", "siril-cli.exe"):
            found = shutil.which(name)
            if found:
                candidates.append(Path(found))
        candidates.extend(
            [
                Path(r"C:\Program Files\SiriL\bin\siril-cli.exe"),
                Path(r"C:\Program Files\Siril\bin\siril-cli.exe"),
                Path("/usr/bin/siril-cli"),
                Path("/usr/local/bin/siril-cli"),
            ]
        )
        for cand in candidates:
            if cand.exists() and cand.is_file():
                return cand
        return None

    def resolve_graxpert_executable(self) -> Optional[Path]:
        candidates = []
        if self.graxpert_executable:
            candidates.append(Path(self.graxpert_executable))
        for name in ("graxpert", "GraXpert", "GraXpert.exe", "graxpert.exe"):
            found = shutil.which(name)
            if found:
                candidates.append(Path(found))
        candidates.extend(
            [
                Path(r"C:\Program Files\GraXpert\GraXpert.exe"),
                Path.home() / "AppData" / "Local" / "Programs" / "GraXpert" / "GraXpert.exe",
                Path("/usr/bin/graxpert"),
                Path("/usr/local/bin/graxpert"),
            ]
        )
        for cand in candidates:
            if cand.exists() and cand.is_file():
                return cand
        return None

    def astrometry_configured(self) -> bool:
        key = (self.astrometry_api_key or "").strip()
        return bool(key) and key.lower() not in {"your_api_key_here", "changeme", "placeholder"}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_storage_dirs()
    return settings
