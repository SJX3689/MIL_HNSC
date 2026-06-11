from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class ExperimentConfig:
    cv_split_dir: str
    image_embedding_dir: str
    output_dir: str
    num_folds: int = 5
    seeds: Optional[List[int]] = None
    patient_id_col: str = "case_id"
    time_col: str = "recurrence_days"
    event_col: str = "recurrence_event"
    image_feature_key: str = "embeddings"
    freeze_embedding: bool = False


@dataclass(frozen=True)
class ModelConfig:
    model_name: str = "abmil"
    input_dim: int = 1024
    embed_dim: int = 512
    attn_dim: int = 128
    hidden_dim: int = 256
    dropout: float = 0.25
    freeze_embedding: bool = False
    num_attention_layers: int = 2
    num_heads: int = 4


@dataclass(frozen=True)
class TrainConfig:
    max_patches: Optional[int] = None
    batch_size: int = 32
    num_epochs: int = 50
    val_fraction: float = 0.2
    lr: float = 1e-4
    weight_decay: float = 0.0
    lambda_risk: float = 0.0
    num_workers: int = 4


@dataclass(frozen=True)
class RunConfig:
    experiment: ExperimentConfig
    grid_n: int = 200
    grid_seed: int = 44
