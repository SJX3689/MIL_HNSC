from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Union

import pandas as pd


def _summarize_results(results: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Summarize one grid config over all seeds and folds.

    harrell_seedmean_* first averages folds within each seed, then summarizes
    seed-level means. harrell_pooled_* summarizes all seed-fold runs directly.
    """
    if len(results) == 0:
        return {}

    df = pd.DataFrame(results)
    metric = "test_cindex_by_best_val_cindex"
    if metric not in df.columns:
        raise KeyError(f"Missing required metric column: {metric}")

    seed_means = df.groupby("seed", dropna=False)[metric].mean()
    pooled = df[metric]

    return {
        "n_runs": int(len(df)),
        "n_seeds": int(df["seed"].nunique()),
        "n_folds": int(df["fold"].nunique()),
        "harrell_seedmean_mean": float(seed_means.mean()),
        "harrell_seedmean_std": float(seed_means.std(ddof=1))
        if len(seed_means) > 1
        else 0.0,
        "harrell_pooled_mean": float(pooled.mean()),
        "harrell_pooled_std": float(pooled.std(ddof=1)) if len(pooled) > 1 else 0.0,
    }


def _append_csv_row(csv_path: Union[str, Path], row: Dict[str, Any]) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    pd.DataFrame([row]).to_csv(
        csv_path,
        mode="a",
        header=write_header,
        index=False,
    )


def write_result(
    csv_path: Union[str, Path],
    idx: int,
    cfg: Dict[str, Any],
    results: List[Dict[str, Any]],
) -> None:
    summary = _summarize_results(results)
    row = {"grid_idx": idx}
    row.update({key: value for key, value in cfg.items() if key != "grid_id"})
    row.update(summary)
    _append_csv_row(csv_path, row)

    print("\n==================== Grid Result Summary ====================")
    print(f"grid_idx: {idx}")
    print(f"runs: {summary['n_runs']} ({summary['n_seeds']} seeds x {summary['n_folds']} folds)")
    print(
        "Harrell C-index | seed-mean: "
        f"{summary['harrell_seedmean_mean']:.4f} +/- {summary['harrell_seedmean_std']:.4f}"
    )
    print(
        "Harrell C-index | pooled:    "
        f"{summary['harrell_pooled_mean']:.4f} +/- {summary['harrell_pooled_std']:.4f}"
    )
    print("=============================================================\n")


def write_error(
    csv_path: Union[str, Path],
    idx: int,
    cfg: Dict[str, Any],
    error_msg: str,
) -> None:
    row = {"grid_idx": idx}
    row.update({key: value for key, value in cfg.items() if key != "grid_id"})
    row["error_msg"] = str(error_msg).replace("\n", " ").replace("\r", " ")
    _append_csv_row(csv_path, row)


def save_run_summary(
    results: List[Dict[str, Any]],
    output_dir: Union[str, Path],
    grid_id: int,
    seed: int,
) -> None:
    if len(results) == 0:
        return

    run_summary_path = (
        Path(output_dir) / f"grid_{grid_id:03d}" / f"seed_{seed}" / "cv_summary.csv"
    )
    run_summary_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(run_summary_path, index=False)
    print(f"\nSaved run summary to: {run_summary_path}")


def save_global_summaries(
    all_results: List[Dict[str, Any]],
    output_dir: Union[str, Path],
) -> None:
    if len(all_results) == 0:
        print("[Warning] No results to summarize.")
        return

    summary_df = pd.DataFrame(all_results)
    summary_path = Path(output_dir) / "cv_summary_all_runs.csv"
    summary_df.to_csv(summary_path, index=False)

    group_cols = [
        "grid_id",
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
    group_cols = [col for col in group_cols if col in summary_df.columns]

    grid_summary = (
        summary_df.groupby(group_cols, dropna=False)
        .agg(
            n_runs=("test_cindex_by_best_val_cindex", "count"),
            harrell_pooled_mean=("test_cindex_by_best_val_cindex", "mean"),
            harrell_pooled_std=("test_cindex_by_best_val_cindex", "std"),
            mean_best_val_cindex=("best_cindex_val_cindex", "mean"),
            mean_best_val_loss=("best_loss_val_loss", "mean"),
        )
        .reset_index()
        .sort_values("harrell_pooled_mean", ascending=False)
    )

    grid_summary_path = Path(output_dir) / "grid_summary.csv"
    grid_summary.to_csv(grid_summary_path, index=False)

    print("\n========== Grid Search Summary ==========")
    print(grid_summary)
    print(f"\nSaved all-run summary to: {summary_path}")
    print(f"Saved grid summary to: {grid_summary_path}")
