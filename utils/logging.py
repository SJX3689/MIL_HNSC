from __future__ import annotations

from dataclasses import asdict, is_dataclass


def log_config(name: str, cfg) -> None:
    payload = asdict(cfg) if is_dataclass(cfg) else cfg
    print(f"\n[{name}]")
    for key, value in payload.items():
        print(f"{key}: {value}")


def log_split_info(name: str, n_samples: int, n_events: int) -> None:
    print(f"[Info] {name}: n={n_samples}, events={n_events}/{n_samples}")
