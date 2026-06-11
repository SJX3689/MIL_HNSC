from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Union

import pandas as pd
import torch
from pycox.models.loss import CoxPHLoss

from config import ModelConfig, TrainConfig
from data.batch import move_batch_to_device
from data.datamodule import MILDataModule
from models.factory import build_model

from .checkpoint import BestCheckpointTracker
from .evaluator import evaluate_c_index, evaluate_loss, forward_batch


class FoldTrainer:
    def __init__(
        self,
        model_cfg: ModelConfig,
        train_cfg: TrainConfig,
        datamodule: MILDataModule,
        device: torch.device,
        fold_dir: Union[str, Path],
        grid_id: int,
        seed: int,
        fold: int,
    ):
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.datamodule = datamodule
        self.device = device
        self.fold_dir = Path(fold_dir)
        self.grid_id = grid_id
        self.seed = seed
        self.fold = fold

        self.model = build_model(model_cfg).to(device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay,
        )
        self.loss_fn = CoxPHLoss()

    def _forward_batch(self, batch):
        return forward_batch(self.model, batch)

    def train_one_epoch(self) -> float:
        self.model.train()

        total_loss = 0.0
        num_batches = 0

        for batch in self.datamodule.train_loader:
            batch = move_batch_to_device(batch, self.device)
            risk, _, _ = self._forward_batch(batch)

            if not torch.isfinite(risk).all():
                print("[ERROR] NaN/Inf detected in risk during training")
                print("patient_id:", batch["patient_id"])
                print("risk:", risk)
                print("time:", batch["time"])
                print("event:", batch["event"])
                print("x finite:", torch.isfinite(batch["features"]).all().item())
                print("x min/max:", batch["features"].nanmin().item(), batch["features"].nanmax().item())
                print("attn_mask dtype:", batch["attn_mask"].dtype)
                print("attn_mask shape:", batch["attn_mask"].shape)
                print("attn_mask sum per sample:", batch["attn_mask"].sum(dim=1))
                raise ValueError("NaN/Inf risk during training")

            time = batch["time"]
            event = batch["event"].float()
            cox_loss = self.loss_fn(risk, time, event)
            risk_l2 = risk.pow(2).mean()
            loss = cox_loss + self.train_cfg.lambda_risk * risk_l2

            if not torch.isfinite(loss):
                print("[ERROR] NaN/Inf detected in loss")
                print("patient_id:", batch["patient_id"])
                print("risk:", risk)
                print("time:", time)
                print("event:", event)
                print("x finite:", torch.isfinite(batch["features"]).all().item())
                print("attn_mask sum per sample:", batch["attn_mask"].sum(dim=1))
                raise ValueError("NaN/Inf loss during training")

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += float(loss.item())
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def fit(self) -> dict:
        self.fold_dir.mkdir(parents=True, exist_ok=True)
        history = []

        loss_tracker = BestCheckpointTracker(
            name="val_loss",
            mode="min",
            val_prediction_filename="val_predictions_best_by_val_loss.csv",
        )
        cindex_tracker = BestCheckpointTracker(
            name="val_cindex",
            mode="max",
            val_prediction_filename="val_predictions_best_by_val_cindex.csv",
        )

        for epoch in range(1, self.train_cfg.num_epochs + 1):
            train_loss = self.train_one_epoch()

            train_cindex, _ = evaluate_c_index(
                model=self.model,
                loader=self.datamodule.train_eval_loader,
                device=self.device,
            )

            val_loss = evaluate_loss(
                model=self.model,
                loader=self.datamodule.val_loader,
                loss_fn=self.loss_fn,
                device=self.device,
                lambda_risk=self.train_cfg.lambda_risk,
            )

            val_cindex, val_pred_df = evaluate_c_index(
                model=self.model,
                loader=self.datamodule.val_loader,
                device=self.device,
            )

            history_row = self._history_row(
                epoch=epoch,
                train_loss=train_loss,
                train_cindex=train_cindex,
                val_loss=val_loss,
                val_cindex=val_cindex,
            )
            history.append(history_row)

            print(
                f"Grid {self.grid_id:03d} | Seed {self.seed} | Fold {self.fold} | "
                f"Epoch {epoch:03d}/{self.train_cfg.num_epochs} | "
                f"train_loss={train_loss:.4f} | "
                f"train_cindex={train_cindex:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"val_cindex={val_cindex:.4f}"
            )

            loss_tracker.update(
                metric_value=val_loss,
                epoch=epoch,
                val_loss=val_loss,
                val_cindex=val_cindex,
                model=self.model,
                val_pred_df=val_pred_df,
                fold_dir=self.fold_dir,
            )
            cindex_tracker.update(
                metric_value=val_cindex,
                epoch=epoch,
                val_loss=val_loss,
                val_cindex=val_cindex,
                model=self.model,
                val_pred_df=val_pred_df,
                fold_dir=self.fold_dir,
            )

        pd.DataFrame(history).to_csv(self.fold_dir / "train_history.csv", index=False)

        best_loss_result = self._evaluate_best_checkpoint(
            tracker=loss_tracker,
            checkpoint_suffix="val_loss",
        )
        best_cindex_result = self._evaluate_best_checkpoint(
            tracker=cindex_tracker,
            checkpoint_suffix="val_cindex",
        )

        self._print_best_summary(
            title="Best by val loss",
            tracker=loss_tracker,
            test_loss=best_loss_result["test_loss"],
            test_cindex=best_loss_result["test_cindex"],
        )
        self._print_best_summary(
            title="Best by val C-index",
            tracker=cindex_tracker,
            test_loss=best_cindex_result["test_loss"],
            test_cindex=best_cindex_result["test_cindex"],
        )

        return self._fold_result(
            loss_tracker=loss_tracker,
            cindex_tracker=cindex_tracker,
            best_loss_result=best_loss_result,
            best_cindex_result=best_cindex_result,
        )

    def _evaluate_best_checkpoint(
        self,
        tracker: BestCheckpointTracker,
        checkpoint_suffix: str,
    ) -> dict:
        tracker.restore_best_weights(self.model)

        test_loss = evaluate_loss(
            model=self.model,
            loader=self.datamodule.test_loader,
            loss_fn=self.loss_fn,
            device=self.device,
            lambda_risk=self.train_cfg.lambda_risk,
        )
        test_cindex, test_pred_df = evaluate_c_index(
            model=self.model,
            loader=self.datamodule.test_loader,
            device=self.device,
        )

        model_path = tracker.save_model(
            self.model,
            self.fold_dir / f"best_model_by_{checkpoint_suffix}.pt",
        )
        pred_path = self.fold_dir / f"test_predictions_by_best_{checkpoint_suffix}.csv"
        test_pred_df.to_csv(pred_path, index=False)

        return {
            "test_loss": float(test_loss),
            "test_cindex": float(test_cindex),
            "model_path": str(model_path),
            "prediction_path": str(pred_path),
        }

    def _history_row(
        self,
        epoch: int,
        train_loss: float,
        train_cindex: float,
        val_loss: float,
        val_cindex: float,
    ) -> dict:
        row = self._config_row()
        row.update(
            {
                "grid_id": self.grid_id,
                "seed": self.seed,
                "fold": self.fold,
                "epoch": epoch,
                "train_loss": train_loss,
                "train_cindex": train_cindex,
                "val_loss": val_loss,
                "val_cindex": val_cindex,
            }
        )
        return row

    def _config_row(self) -> dict:
        model_row = asdict(self.model_cfg)
        train_row = asdict(self.train_cfg)
        return {
            "model_name": model_row["model_name"],
            "input_dim": model_row["input_dim"],
            "embed_dim": model_row["embed_dim"],
            "attn_dim": model_row["attn_dim"],
            "hidden_dim": model_row["hidden_dim"],
            "dropout": model_row["dropout"],
            "max_patches": train_row["max_patches"],
            "batch_size": train_row["batch_size"],
            "num_epochs": train_row["num_epochs"],
            "val_fraction": train_row["val_fraction"],
            "lr": train_row["lr"],
            "weight_decay": train_row["weight_decay"],
            "lambda_risk": train_row["lambda_risk"],
            "num_workers": train_row["num_workers"],
        }

    def _fold_result(
        self,
        loss_tracker: BestCheckpointTracker,
        cindex_tracker: BestCheckpointTracker,
        best_loss_result: dict,
        best_cindex_result: dict,
    ) -> dict:
        result = {
            "grid_id": self.grid_id,
            "seed": self.seed,
            "fold": self.fold,
            "num_inner_train": len(self.datamodule.train_dataset),
            "num_val": len(self.datamodule.val_dataset),
            "num_test": len(self.datamodule.test_dataset),
        }
        result.update(self._config_row())
        result.update(
            {
                "best_loss_epoch": int(loss_tracker.best_epoch),
                "best_loss_val_loss": float(loss_tracker.best_val_loss),
                "best_loss_val_cindex": float(loss_tracker.best_val_cindex),
                "test_loss_by_best_val_loss": best_loss_result["test_loss"],
                "test_cindex_by_best_val_loss": best_loss_result["test_cindex"],
                "model_path_by_best_val_loss": best_loss_result["model_path"],
                "prediction_path_by_best_val_loss": best_loss_result["prediction_path"],
                "best_cindex_epoch": int(cindex_tracker.best_epoch),
                "best_cindex_val_loss": float(cindex_tracker.best_val_loss),
                "best_cindex_val_cindex": float(cindex_tracker.best_val_cindex),
                "test_loss_by_best_val_cindex": best_cindex_result["test_loss"],
                "test_cindex_by_best_val_cindex": best_cindex_result["test_cindex"],
                "model_path_by_best_val_cindex": best_cindex_result["model_path"],
                "prediction_path_by_best_val_cindex": best_cindex_result["prediction_path"],
            }
        )
        return result

    def _print_best_summary(
        self,
        title: str,
        tracker: BestCheckpointTracker,
        test_loss: float,
        test_cindex: float,
    ) -> None:
        print(
            f"Grid {self.grid_id:03d} | Seed {self.seed} | Fold {self.fold} | "
            f"[{title}] "
            f"epoch={tracker.best_epoch} | "
            f"val_loss={tracker.best_val_loss:.4f} | "
            f"val_cindex={tracker.best_val_cindex:.4f} | "
            f"test_loss={test_loss:.4f} | "
            f"test_cindex={test_cindex:.4f}"
        )
