"""Tests for Residual U-Net, target-wise split isolation, paired patch alignment, smoke train, and tiled inference."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
for p in (REPO_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.ai.model_registry import ModelRegistry
from app.ai.tiled_inference import run_tiled_residual_inference
from ml.datasets.patch_dataset import PairedAstronomicalPatchDataset
from ml.datasets.split_targets import create_target_splits
from ml.models.residual_unet import ResidualUNet
from ml.train import train_residual_unet


def test_residual_unet_shapes_and_monochrome_support() -> None:
    net3 = ResidualUNet(in_channels=3, out_channels=3, base_channels=32)
    x3 = torch.randn(2, 3, 256, 256)
    res3 = net3(x3)
    assert res3.shape == x3.shape
    den3 = net3.denoise(x3)
    assert den3.shape == x3.shape

    net1 = ResidualUNet(in_channels=1, out_channels=1, base_channels=32)
    x1 = torch.randn(2, 1, 256, 256)
    assert net1.denoise(x1).shape == x1.shape


def test_target_wise_split_isolation() -> None:
    mock_inventory = {
        "folders": [
            {"folder_name": "M33", "canonical_target": "M33_Triangulum", "raw_light_count": 40},
            {"folder_name": "Traingulum", "canonical_target": "M33_Triangulum", "raw_light_count": 40},
            {"folder_name": "Dumbbell", "canonical_target": "M27_Dumbbell", "raw_light_count": 40},
            {"folder_name": "M27_Dumbbell", "canonical_target": "M27_Dumbbell", "raw_light_count": 40},
            {"folder_name": "Wizard_Nebula", "canonical_target": "NGC7380_Wizard", "raw_light_count": 40},
            {"folder_name": "M51", "canonical_target": "M51", "raw_light_count": 40},
            {"folder_name": "M101", "canonical_target": "M101", "raw_light_count": 40},
        ]
    }
    manifest = create_target_splits(mock_inventory, seed=42)
    splits = manifest["splits"]
    train_keys = set(splits["train"].keys())
    val_keys = set(splits["val"].keys())
    test_keys = set(splits["test"].keys())
    assert train_keys.isdisjoint(val_keys)
    assert train_keys.isdisjoint(test_keys)
    assert val_keys.isdisjoint(test_keys)
    # Verify M33 and Traingulum stay together in exactly one split
    all_assigned = [
        k for k in ("train", "val", "test") if "M33_Triangulum" in splits[k]
    ]
    assert len(all_assigned) == 1
    assert set(splits[all_assigned[0]]["M33_Triangulum"]) == {"M33", "Traingulum"}


def test_paired_patches_cpu_smoke_train_and_tiled_inference(tmp_path: Path) -> None:
    pairs_root = tmp_path / "pairs"
    for name in ("TargetA", "TargetB"):
        tdir = pairs_root / name
        tdir.mkdir(parents=True)
        rng = np.random.default_rng(1 if name == "TargetA" else 2)
        clean = np.full((3, 320, 320), 200.0, dtype=np.float32)
        clean[:, 120:200, 120:200] += 80.0
        noisy = clean + rng.normal(0, 15.0, size=clean.shape).astype(np.float32)
        ref = clean + rng.normal(0, 5.0, size=clean.shape).astype(np.float32)
        fits.PrimaryHDU(data=noisy).writeto(tdir / "low_snr_input.fits", overwrite=True)
        fits.PrimaryHDU(data=ref).writeto(tdir / "higher_snr_reference.fits", overwrite=True)

    ds = PairedAstronomicalPatchDataset([pairs_root / "TargetA"], patch_size=256, patches_per_target=4, augment=False)
    assert len(ds) == 4
    inp, tgt = ds[0]
    assert inp.shape == (3, 256, 256)
    assert tgt.shape == (3, 256, 256)

    manifest_p = tmp_path / "splits.json"
    manifest_p.write_text(
        json.dumps(
            {
                "splits": {
                    "train": {"TargetA": ["TargetA"]},
                    "val": {"TargetB": ["TargetB"]},
                    "test": {},
                }
            }
        ),
        encoding="utf-8",
    )

    ckpt_dir = tmp_path / "checkpoints"
    summary = train_residual_unet(
        pairs_root,
        manifest_p,
        REPO_ROOT / "ml" / "configs" / "train_residual_unet.yaml",
        ckpt_dir,
        max_epochs_override=1,
    )
    assert summary["epochs_trained"] == 1
    assert (ckpt_dir / "residual_unet_best.safetensors").exists()

    # Verify tiled inference on non-multiple high-res image (e.g. 600x710) preserves exact dims & finite values
    model = ResidualUNet(in_channels=3, out_channels=3, base_channels=32)
    highres = np.random.default_rng(5).normal(100.0, 10.0, size=(3, 600, 710)).astype(np.float32)
    out = run_tiled_residual_inference(model, highres, tile_size=256, overlap=32, device="cpu", alpha=0.5)
    assert out.shape == highres.shape
    assert np.all(np.isfinite(out))

    # Verify model registry blocks unvalidated custom model by default
    reg = ModelRegistry()
    ready, _reason = reg.is_ready_for_inference()
    assert ready is False
