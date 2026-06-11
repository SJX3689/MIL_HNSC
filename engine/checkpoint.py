from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch


@dataclass
class BestCheckpointTracker:
    name: str
    mode: str
    val_prediction_filename: str
    best_metric: float = field(init=False)
    best_epoch: Optional[int] = None
    best_val_loss: Optional[float] = None
    best_val_cindex: Optional[float] = None
    best_state_dict: Optional[dict] = None

    def __post_init__(self) -> None:
        if self.mode not in {"min", "max"}:
            raise ValueError(f"mode must be 'min' or 'max', got {self.mode!r}")
        self.best_metric = np.inf if self.mode == "min" else -np.inf

    def _is_better(self, value: float) -> bool:
        if self.mode == "min":
            return value < self.best_metric
        return value > self.best_metric

    def update(
        self,
        metric_value: float,
        epoch: int,
        val_loss: float,
        val_cindex: float,
        model,
        val_pred_df,
        fold_dir: Union[str, Path],
    ) -> bool:
        if not self._is_better(metric_value):
            return False

        self.best_metric = metric_value
        self.best_epoch = epoch
        self.best_val_loss = float(val_loss)
        self.best_val_cindex = float(val_cindex)
        self.best_state_dict = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

        if val_pred_df is not None:
            fold_dir = Path(fold_dir)
            fold_dir.mkdir(parents=True, exist_ok=True)
            val_pred_df.to_csv(fold_dir / self.val_prediction_filename, index=False)

        return True

    def restore_best_weights(self, model) -> None:
        if self.best_state_dict is None:
            raise RuntimeError(
                f"No best_state_dict was saved for tracker {self.name!r}. "
                "Check the training loop."
            )
        model.load_state_dict(self.best_state_dict)

    def save_model(self, model, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)
        return path
