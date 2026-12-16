"""Target-wise dataset splitting ensuring aliases and same-sky observations never cross splits."""

from __future__ import annotations

import json
import random
from pathlib import Path


def create_target_splits(
    inventory: dict,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    output_path: Path | None = None,
) -> dict:
    """
    Group all science folders by canonical_target (including coordinate aliases like M33 + Traingulum,
    Dumbbell + M27_Dumbbell) before assigning splits so zero physical targets leak across splits.
    """
    folders = inventory.get("folders", [])
    canonical_groups: dict[str, list[str]] = {}
    for f in folders:
        if int(f.get("raw_light_count", 0)) < 6:
            continue
        canon = str(f.get("canonical_target") or f["folder_name"])
        canonical_groups.setdefault(canon, []).append(f["folder_name"])

    targets = sorted(canonical_groups.keys())
    rng = random.Random(seed)
    rng.shuffle(targets)

    n = len(targets)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
    if n_train + n_val >= n and n >= 3:
        n_train = n - 2
        n_val = 1

    train_targets = targets[:n_train]
    val_targets = targets[n_train : n_train + n_val]
    test_targets = targets[n_train + n_val :]

    manifest = {
        "seed": seed,
        "total_canonical_targets": n,
        "splits": {
            "train": {t: sorted(canonical_groups[t]) for t in train_targets},
            "val": {t: sorted(canonical_groups[t]) for t in val_targets},
            "test": {t: sorted(canonical_groups[t]) for t in test_targets},
        },
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
