from __future__ import annotations

import copy
import os
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from config import ModelConfig, RunConfig, TrainConfig
from data.datamodule import MILDataModule
from experiments.grid import cfg_to_str
from experiments.summary import (
    save_global_summaries,
    save_run_summary,
    write_error,
    write_result,
)
from utils.seed import set_seed

from .trainer import FoldTrainer


class GridRunner:
    """
    Outer scheduler for grid config x seed x fold training.
    """

    def __init__(
        self,
        run_cfg: RunConfig,
        grid: List[Dict[str, Any]],
        device: torch.device,
    ):
        self.run_cfg = run_cfg
        self.experiment_cfg = run_cfg.experiment
        self.grid = grid
        self.device = device

    def run(self) -> None:
        Path(self.experiment_cfg.output_dir).mkdir(parents=True, exist_ok=True)
        out_dir = Path(self.experiment_cfg.output_dir) / "grid_results"
        out_dir.mkdir(parents=True, exist_ok=True)

        grid_idx_env = os.getenv("GRID_INDEX", os.getenv("SLURM_ARRAY_TASK_ID"))
        self._print_run_plan(grid_idx_env)

        if grid_idx_env is not None:
            grid_idx = int(grid_idx_env)
            if grid_idx < 0 or grid_idx >= len(self.grid):
                raise ValueError(
                    f"GRID_INDEX out of range: {grid_idx}. "
                    f"Valid range: 0 to {len(self.grid) - 1}"
                )

            hp = self.grid[grid_idx]
            print(f"[Grid] Running index {grid_idx}/{len(self.grid) - 1}: {cfg_to_str(hp)}")

            job_id = os.getenv("SLURM_JOB_ID", "local")
            out_csv = out_dir / f"grid_result_{job_id}_idx{grid_idx}.csv"
            err_csv = out_dir / f"grid_errors_{job_id}.csv"

            try:
                all_results = self.run_one_grid(grid_idx, hp)
                write_result(out_csv, grid_idx, hp, all_results)
                print(f"[Grid] Wrote summary: {out_csv}")
            except Exception:
                tb = traceback.format_exc()
                print(f"[Grid] FAILED index {grid_idx}")
                print(tb)
                write_error(err_csv, grid_idx, hp, tb)
                print(f"[Grid] Logged error and skipped index {grid_idx}: {err_csv}")
            return

        self.run_all_grids(out_dir)

    def run_all_grids(self, out_dir: Optional[Union[str, Path]] = None) -> None:
        out_dir = Path(out_dir or Path(self.experiment_cfg.output_dir) / "grid_results")
        out_csv = out_dir / "grid_results_all.csv"
        err_csv = out_dir / "grid_errors_all.csv"
        all_results = []

        for idx, hp in enumerate(self.grid):
            print(f"\n[Grid] Running index {idx}/{len(self.grid) - 1}: {cfg_to_str(hp)}")

            try:
                cfg_results = self.run_one_grid(idx, hp)
                all_results.extend(cfg_results)
                write_result(out_csv, idx, hp, cfg_results)
                print(f"[Grid] Finished index {idx}")
            except Exception:
                tb = traceback.format_exc()
                print(f"[Grid] FAILED index {idx}")
                print(tb)
                write_error(err_csv, idx, hp, tb)
                print(f"[Grid] Skipped index {idx}, logged error to: {err_csv}")

        save_global_summaries(
            all_results=all_results,
            output_dir=self.experiment_cfg.output_dir,
        )
        print(f"[Grid] Finished all configs. Results: {out_csv}")
        print(f"[Grid] Error log: {err_csv}")

    def run_one_grid(self, grid_idx: int, hp: Dict[str, Any]) -> List[Dict[str, Any]]:
        all_results = []
        model_cfg, train_cfg = self._build_configs(hp)

        for seed in self.experiment_cfg.seeds:
            run_results = []

            for fold in range(self.experiment_cfg.num_folds):
                print(f"\n========== Seed {seed} | Grid {grid_idx} | Fold {fold} ==========")
                run_seed = seed + fold
                set_seed(run_seed)

                datamodule = MILDataModule(
                    experiment_cfg=self.experiment_cfg,
                    model_cfg=model_cfg,
                    train_cfg=train_cfg,
                    fold=fold,
                    seed=run_seed,
                )
                datamodule.setup()

                fold_dir = (
                    Path(self.experiment_cfg.output_dir)
                    / f"grid_{grid_idx:03d}"
                    / f"seed_{seed}"
                    / f"fold_{fold}"
                )

                trainer = FoldTrainer(
                    model_cfg=model_cfg,
                    train_cfg=train_cfg,
                    datamodule=datamodule,
                    device=self.device,
                    fold_dir=fold_dir,
                    grid_id=grid_idx,
                    seed=seed,
                    fold=fold,
                )

                result = trainer.fit()
                run_results.append(result)
                all_results.append(result)

                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

            save_run_summary(
                results=run_results,
                output_dir=self.experiment_cfg.output_dir,
                grid_id=grid_idx,
                seed=seed,
            )

        return all_results

    def _build_configs(self, hp: Dict[str, Any]) -> Tuple[ModelConfig, TrainConfig]:
        hp = copy.deepcopy(hp)
        model_cfg = ModelConfig(
            model_name=hp.get("model_name", "abmil"),
            input_dim=hp.get("input_dim", 1024),
            embed_dim=hp.get("embed_dim", 512),
            attn_dim=hp.get("attn_dim", 128),
            hidden_dim=hp.get("hidden_dim", 256),
            dropout=hp.get("dropout", 0.25),
            freeze_embedding=self.experiment_cfg.freeze_embedding,
            num_attention_layers=hp.get("num_attention_layers", 2),
            num_heads=hp.get("num_heads", 4),
        )
        train_cfg = TrainConfig(
            max_patches=hp.get("max_patches"),
            batch_size=hp.get("batch_size", 32),
            num_epochs=hp.get("num_epochs", 50),
            val_fraction=hp.get("val_fraction", 0.2),
            lr=hp.get("lr", 1e-4),
            weight_decay=hp.get("weight_decay", 0.0),
            lambda_risk=hp.get("lambda_risk", 0.0),
            num_workers=hp.get("num_workers", 4),
        )
        return model_cfg, train_cfg

    def _print_run_plan(self, grid_idx_env: Optional[str]) -> None:
        print("\n========== Run Plan ==========")
        print(f"Seeds: {self.experiment_cfg.seeds}")
        print(f"Num folds: {self.experiment_cfg.num_folds}")
        print(f"Grid configs sampled: {len(self.grid)}")
        print(f"Grid sample seed: {self.run_cfg.grid_seed}")
        print(
            "Total possible trainings: "
            f"{len(self.grid) * len(self.experiment_cfg.seeds) * self.experiment_cfg.num_folds}"
        )
        print(f"GRID_INDEX / SLURM_ARRAY_TASK_ID: {grid_idx_env}")
        print("================================\n")
