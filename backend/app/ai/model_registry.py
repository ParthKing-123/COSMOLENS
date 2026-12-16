"""Model registry gating unvalidated custom models from production user pipelines."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from app.config import Settings, get_settings


@dataclass
class ModelRegistryEntry:
    name: str
    version: str
    architecture: str
    domain: str
    checkpoint: str
    validated: bool
    normalization: str
    metrics: Optional[dict[str, Any]] = None
    sha256: Optional[str] = None


class ModelRegistry:
    """Manages custom Residual U-Net model metadata and validation status."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.registry_path = (
            Path(__file__).resolve().parents[3] / "ml" / "checkpoints" / "model_registry.json"
        )

    def get_entry(self) -> ModelRegistryEntry:
        if self.registry_path.exists():
            try:
                data = json.loads(self.registry_path.read_text(encoding="utf-8"))
                return ModelRegistryEntry(**data)
            except Exception:
                pass
        return ModelRegistryEntry(
            name="cosmolens-residual-unet",
            version="0.1.0",
            architecture="residual_unet",
            domain="linear_rgb",
            checkpoint=self.settings.custom_model_path or "ml/checkpoints/residual_unet_best.safetensors",
            validated=False,
            normalization="input_percentile_linear_scale",
            metrics=None,
        )

    def save_entry(self, entry: ModelRegistryEntry) -> Path:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(asdict(entry), indent=2), encoding="utf-8")
        return self.registry_path

    def is_ready_for_inference(self) -> tuple[bool, str]:
        if not self.settings.custom_model_enabled:
            return False, "CUSTOM_MODEL_ENABLED is false."
        entry = self.get_entry()
        if not entry.validated:
            return False, "Custom Residual U-Net has not passed benchmark validation yet."
        ckpt = Path(self.settings.custom_model_path or entry.checkpoint)
        if not ckpt.is_absolute():
            ckpt = (Path(__file__).resolve().parents[3] / ckpt).resolve()
        if not ckpt.exists():
            return False, f"Checkpoint file missing: {ckpt}"
        if entry.sha256:
            h = hashlib.sha256(ckpt.read_bytes()).hexdigest()
            if h != entry.sha256:
                return False, "Checkpoint SHA-256 mismatch against model registry."
        return True, str(ckpt)
