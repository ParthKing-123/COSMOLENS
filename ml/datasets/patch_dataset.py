"""Paired 256x256 linear astronomical patch dataset with shared input-derived normalization."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from astropy.io import fits
from torch.utils.data import Dataset


def compute_shared_normalization(noisy_chw: np.ndarray) -> tuple[float, float]:
    """Derive reversible affine offset & scale exclusively from the noisy input."""
    sample = noisy_chw[:, ::4, ::4]
    finite = sample[np.isfinite(sample)]
    if finite.size == 0:
        return 0.0, 1.0
    offset = float(np.median(finite))
    mad = float(np.median(np.abs(finite - offset))) * 1.4826
    p995 = float(np.percentile(finite, 99.5))
    scale = max(p995 - offset, mad * 10.0, 1e-5)
    return offset, scale


def _load_fits_chw(path: Path) -> np.ndarray:
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim >= 2:
                arr = np.asarray(hdu.data, dtype=np.float32)
                if arr.ndim == 2:
                    return arr[np.newaxis, :, :]
                if arr.ndim == 3 and arr.shape[0] in (1, 3):
                    return arr
                if arr.ndim == 3 and arr.shape[2] in (1, 3):
                    return np.transpose(arr, (2, 0, 1))
    raise ValueError(f"Unsupported FITS layout in {path}")


class PairedAstronomicalPatchDataset(Dataset):
    """
    Loads paired (low-SNR, higher-SNR) linear FITS images, extracts valid 256x256 patches
    at identical coordinates, applies shared normalization, and augments training splits
    via paired flips and 90-degree rotations.
    """

    def __init__(
        self,
        pair_dirs: list[Path],
        *,
        patch_size: int = 256,
        patches_per_target: int = 64,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.patch_size = patch_size
        self.augment = augment
        self.rng = random.Random(seed)
        self.samples: list[tuple[np.ndarray, np.ndarray, float, float]] = []

        for pdir in pair_dirs:
            low_p = pdir / "low_snr_input.fits"
            high_p = pdir / "higher_snr_reference.fits"
            if not low_p.exists() or not high_p.exists():
                continue

            noisy = _load_fits_chw(low_p)
            ref = _load_fits_chw(high_p)
            if noisy.shape != ref.shape:
                continue

            c, h, w = noisy.shape
            if h < patch_size or w < patch_size:
                continue

            offset, scale = compute_shared_normalization(noisy)
            noisy_norm = (noisy - offset) / scale
            ref_norm = (ref - offset) / scale

            # Pre-sample diverse valid coordinates (mix of structured regions + background)
            margin = min(32, max(0, (min(h, w) - patch_size) // 4))
            candidates: list[tuple[int, int, float]] = []
            attempts = patches_per_target * 4
            for _ in range(attempts):
                y = self.rng.randint(margin, h - patch_size - margin)
                x = self.rng.randint(margin, w - patch_size - margin)
                np_patch = noisy_norm[:, y : y + patch_size, x : x + patch_size]
                rp_patch = ref_norm[:, y : y + patch_size, x : x + patch_size]
                if not (np.all(np.isfinite(np_patch)) and np.all(np.isfinite(rp_patch))):
                    continue
                if float(np.std(np_patch)) < 1e-6:
                    continue
                # Score patch structural energy so we don't train purely on blank sky
                energy = float(np.percentile(np_patch, 99) - np.median(np_patch))
                candidates.append((y, x, energy))

            candidates.sort(key=lambda t: t[2], reverse=True)
            # Keep 70% higher-structure patches + 30% random background patches
            n_struct = int(patches_per_target * 0.7)
            chosen = candidates[:n_struct]
            remaining = candidates[n_struct:]
            if remaining:
                chosen.extend(self.rng.sample(remaining, min(len(remaining), patches_per_target - len(chosen))))

            for y, x, _ in chosen[:patches_per_target]:
                self.samples.append(
                    (
                        noisy_norm[:, y : y + patch_size, x : x + patch_size].copy(),
                        ref_norm[:, y : y + patch_size, x : x + patch_size].copy(),
                        offset,
                        scale,
                    )
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        inp, tgt, _off, _sc = self.samples[idx]
        if self.augment:
            if self.rng.random() < 0.5:
                inp = inp[:, :, ::-1].copy()
                tgt = tgt[:, :, ::-1].copy()
            if self.rng.random() < 0.5:
                inp = inp[:, ::-1, :].copy()
                tgt = tgt[:, ::-1, :].copy()
            k = self.rng.randint(0, 3)
            if k:
                inp = np.rot90(inp, k=k, axes=(1, 2)).copy()
                tgt = np.rot90(tgt, k=k, axes=(1, 2)).copy()

        return torch.from_numpy(inp), torch.from_numpy(tgt)
