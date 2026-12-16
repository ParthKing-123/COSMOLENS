"""Pydantic schemas for CosmoLens REST API v1."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    input_mode: str = Field(default="single", pattern="^(single|folder|zip)$")
    target_hint: Optional[str] = Field(default=None, max_length=200)
    processing_preference: str = Field(default="auto", pattern="^(auto|conservative|advanced)$")


class ProjectResponse(BaseModel):
    project_id: str
    name: str
    input_mode: str
    target_hint: Optional[str] = None
    processing_preference: str
    status: str
    identified_target: Optional[str] = None
    file_count: int = 0
    latest_job_id: Optional[str] = None
    thumbnail_artifact_id: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class ProjectFileResponse(BaseModel):
    file_id: str
    project_id: str
    original_filename: str
    relative_path: str
    sha256: str
    file_size_bytes: int
    user_role: str
    detected_format: str
    classified_role: str
    confidence: float
    width: Optional[int] = None
    height: Optional[int] = None
    channels: Optional[int] = None
    is_color_cfa: bool = False
    is_duplicate: bool = False
    group_id: Optional[str] = None
    valid: bool
    error: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class FileRoleUpdateRequest(BaseModel):
    user_role: str = Field(
        pattern="^(auto|light|raw_light|calibrated_light|registered_light|stacked_linear|dark|raw_dark|master_dark|flat|raw_flat|master_flat|bias|raw_bias|master_bias)$"
    )


class UploadSessionCreate(BaseModel):
    project_id: str
    filename: str
    relative_path: Optional[str] = None
    user_role: str = "auto"
    total_size_bytes: int = Field(gt=0)
    chunk_size_bytes: Optional[int] = None
    expected_sha256: Optional[str] = None


class UploadSessionResponse(BaseModel):
    upload_id: str
    project_id: str
    filename: str
    relative_path: str
    total_size_bytes: int
    chunk_size_bytes: int
    total_chunks: int
    received_chunks: list[int]
    status: str
    assembled_file_id: Optional[str] = None


class ProcessRequest(BaseModel):
    processing_preference: str = Field(default="auto", pattern="^(auto|conservative|advanced)$")
    denoising_model: str = Field(default="auto", pattern="^(auto|graxpert|custom_unet|classical|none|skip)$")
    plate_solving: str = Field(default="enabled", pattern="^(enabled|disabled)$")
    plate_solving_consent: bool = False
    preserve_linear_fits: bool = True
    export_tiff: bool = False
    selected_group_id: Optional[str] = None
    denoising_strength: Optional[float] = Field(default=None, ge=0.0, le=0.85)
    background_strength: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class JobResponse(BaseModel):
    job_id: str
    project_id: str
    status: str
    stage: str
    progress: Optional[float] = None
    completed_frames: Optional[int] = None
    total_frames: Optional[int] = None
    message: str
    warnings: list[str] = Field(default_factory=list)
    completed_stages: list[str] = Field(default_factory=list)
    error: Optional[str] = None
    elapsed_seconds: Optional[float] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None


class ArtifactResponse(BaseModel):
    artifact_id: str
    kind: str
    filename: str
    mime_type: str
    size_bytes: int
    url: str
    metadata: dict[str, Any] = Field(default_factory=dict)
