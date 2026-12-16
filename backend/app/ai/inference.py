"""Safe model loading and inference entry point for CosmoLens Residual U-Net."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from app.ai.model_registry import ModelRegistry
from app.config import Settings, get_settings

if TYPE_CHECKING:
    import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class CustomUNetInferenceEngine:
    """Loads validated Residual U-Net weights lazily so PyTorch stays unloaded when disabled."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.registry = ModelRegistry(self.settings)
        self._cached_model: Any = None
        self._cached_ckpt: Optional[str] = None

    def _load_model(self, ckpt_path: Path) -> "torch.nn.Module":
        if self._cached_model is not None and self._cached_ckpt == str(ckpt_path):
            return self._cached_model

        import torch
        from ml.models.residual_unet import ResidualUNet

        entry = self.registry.get_entry()
        in_ch = 1 if entry.domain == "linear_mono" else 3
        model = ResidualUNet(in_channels=in_ch, out_channels=in_ch, base_channels=32)

        if ckpt_path.suffix.lower() == ".safetensors":
            from safetensors.torch import load_file

            state_dict = load_file(str(ckpt_path), device="cpu")
        else:
            payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            state_dict = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload

        model.load_state_dict(state_dict, strict=True)
        model.eval()
        self._cached_model = model
        self._cached_ckpt = str(ckpt_path)
        return model

    def denoise(
        self,
        image_chw: np.ndarray,
        *,
        strength: float = 0.5,
        tile_size: int = 512,
        overlap: int = 64,
    ) -> tuple[np.ndarray, dict]:
        ready, detail = self.registry.is_ready_for_inference()
        if not ready:
            raise RuntimeError(f"Custom Residual U-Net unavailable: {detail}")

        import torch
        from app.ai.tiled_inference import run_tiled_residual_inference

        ckpt_path = Path(detail)
        model = self._load_model(ckpt_path)
        dev = self.settings.custom_model_device
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"

        out = run_tiled_residual_inference(
            model,
            image_chw,
            tile_size=tile_size,
            overlap=overlap,
            device=dev,
            alpha=strength,
        )
        entry = self.registry.get_entry()
        return out, {"name": entry.name, "version": entry.version, "device": dev}
