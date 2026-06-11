from __future__ import annotations

import itertools
import random
from typing import Any, Dict, List, Optional


def is_valid_cfg(cfg: Dict[str, Any]) -> bool:
    """
    Hook for excluding invalid hyperparameter combinations.
    """
    return True


def build_grid(
    n: int = 300,
    seed: int = 44,
    model_names: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Randomly sample grid-search configurations.

    input_dim is fixed at 1024 because it must match saved image embeddings.
    Change it only when the .pt embeddings use another feature dimension.
    """
    search_space = {
        "model_name": model_names or ["abmil", "transmil", "clam", "dsmil"],
        "input_dim": [1024],
        "embed_dim": [128, 256, 512],
        "attn_dim": [32, 64, 128],
        "hidden_dim": [32, 64, 128],
        "dropout": [0.1, 0.25, 0.5],
        "max_patches": [500, 1000, 2000, 5000],
        "batch_size": [32, 64, 128],
        "num_epochs": [50, 100],
        "val_fraction": [0.2],
        "lr": [1e-4, 3e-5, 1e-5],
        "weight_decay": [0.0, 1e-4, 1e-3],
        "lambda_risk": [0.0, 1e-3, 1e-4, 1e-5, 1e-2],
        "num_workers": [4],
    }

    keys = list(search_space.keys())
    all_cfgs = [
        dict(zip(keys, values))
        for values in itertools.product(*(search_space[k] for k in keys))
    ]

    valid_cfgs = [cfg for cfg in all_cfgs if is_valid_cfg(cfg)]

    if n >= len(valid_cfgs):
        sampled_cfgs = valid_cfgs
    else:
        rng = random.Random(seed)
        sampled_cfgs = rng.sample(valid_cfgs, n)

    for idx, cfg in enumerate(sampled_cfgs):
        cfg["grid_id"] = idx
    return sampled_cfgs


def cfg_to_str(cfg: Dict[str, Any]) -> str:
    preferred_order = [
        "model_name",
        "input_dim",
        "embed_dim",
        "attn_dim",
        "hidden_dim",
        "dropout",
        "max_patches",
        "batch_size",
        "num_epochs",
        "val_fraction",
        "lr",
        "weight_decay",
        "lambda_risk",
        "num_workers",
    ]
    keys = [key for key in preferred_order if key in cfg]
    keys.extend(key for key in cfg if key not in keys and key != "grid_id")
    return ";".join(f"{key}={cfg[key]}" for key in keys)
