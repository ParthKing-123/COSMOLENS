"""Offline training script for CosmoLens Residual U-Net using Noise2Noise MSE objective."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from safetensors.torch import save_file
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.datasets.patch_dataset import PairedAstronomicalPatchDataset
from ml.models.residual_unet import ResidualUNet


def train_residual_unet(
    pairs_root: Path,
    split_manifest_path: Path,
    config_path: Path,
    checkpoint_dir: Path,
    *,
    max_epochs_override: int | None = None,
) -> dict:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))

    torch.manual_seed(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dirs = [
        pairs_root / folder
        for folder_list in manifest["splits"]["train"].values()
        for folder in folder_list
        if (pairs_root / folder).exists()
    ]
    val_dirs = [
        pairs_root / folder
        for folder_list in manifest["splits"]["val"].values()
        for folder in folder_list
        if (pairs_root / folder).exists()
    ]

    patch_sz = int(cfg.get("patch_size", 256))
    train_ds = PairedAstronomicalPatchDataset(train_dirs, patch_size=patch_sz, augment=True)
    val_ds = PairedAstronomicalPatchDataset(val_dirs, patch_size=patch_sz, augment=False)
    if len(train_ds) == 0:
        raise RuntimeError(f"No training patches found under {pairs_root}.")

    bs = int(cfg.get("batch_size", 4))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False) if len(val_ds) > 0 else None

    in_ch = int(cfg.get("input_channels", 3))
    base_ch = int(cfg.get("base_channels", 32))
    model = ResidualUNet(in_channels=in_ch, out_channels=in_ch, base_channels=base_ch).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.get("learning_rate", 1e-4)))
    criterion = nn.MSELoss()

    max_epochs = max_epochs_override or int(cfg.get("max_epochs", 50))
    patience = int(cfg.get("early_stopping_patience", 8))

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    epochs_no_improve = 0
    history: list[dict] = []

    best_weights_path = checkpoint_dir / "residual_unet_best.safetensors"

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss = 0.0
        for noisy, ref in train_loader:
            noisy, ref = noisy.to(device), ref.to(device)
            optimizer.zero_grad()
            pred_res = model(noisy)
            denoised = noisy - pred_res
            loss = criterion(denoised, ref)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * noisy.size(0)
        train_loss /= len(train_ds)

        val_loss = train_loss
        if val_loader is not None:
            model.eval()
            val_sum = 0.0
            with torch.inference_mode():
                for noisy, ref in val_loader:
                    noisy, ref = noisy.to(device), ref.to(device)
                    denoised = noisy - model(noisy)
                    val_sum += float(criterion(denoised, ref).item()) * noisy.size(0)
            val_loss = val_sum / len(val_ds)

        history.append({"epoch": epoch, "train_mse": round(train_loss, 6), "val_mse": round(val_loss, 6)})

        if val_loss < best_val:
            best_val = val_loss
            epochs_no_improve = 0
            save_file(model.state_dict(), str(best_weights_path))
            torch.save(
                {
                    "epoch": epoch,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": cfg,
                    "best_val_mse": best_val,
                },
                checkpoint_dir / "train_resume_state.pt",
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    summary = {
        "best_val_mse": round(best_val, 6),
        "epochs_trained": len(history),
        "device": str(device),
        "history": history,
        "checkpoint": str(best_weights_path),
    }
    (checkpoint_dir / "training_history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CosmoLens Residual U-Net offline.")
    parser.add_argument("--pairs-root", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "ml" / "configs" / "train_residual_unet.yaml")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "ml" / "checkpoints")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    res = train_residual_unet(
        args.pairs_root, args.splits, args.config, args.out_dir, max_epochs_override=args.epochs
    )
    print(json.dumps(res, indent=2))
