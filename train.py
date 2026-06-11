from __future__ import annotations

import argparse

from config import ExperimentConfig, RunConfig
from engine.runner import GridRunner
from experiments.grid import build_grid
from utils.argparse_utils import parse_int_list, parse_str_list
from utils.device import get_device


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cv_split_dir",
        type=str,
        required=True,
        help="Directory containing train_fold_0.csv ... test_fold_4.csv",
    )
    parser.add_argument(
        "--image_embedding_dir",
        type=str,
        required=True,
        help="Directory containing patient image embedding folders",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for multi-seed multi-fold grid-search results",
    )

    parser.add_argument("--num_folds", type=int, default=5)
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,43,44,45,46",
        help="Comma-separated seeds, e.g. 42,43,44,45,46",
    )

    parser.add_argument("--patient_id_col", type=str, default="case_id")
    parser.add_argument("--time_col", type=str, default="recurrence_days")
    parser.add_argument("--event_col", type=str, default="recurrence_event")
    parser.add_argument("--image_feature_key", type=str, default="embeddings")
    parser.add_argument(
        "--freeze_embedding",
        action="store_true",
        help="Detach input embeddings in model.forward().",
    )

    parser.add_argument(
        "--model_names",
        type=str,
        default="abmil,transmil,clam,dsmil",
        help="Comma-separated model names to include in grid, e.g. abmil,transmil,clam,dsmil",
    )
    parser.add_argument("--grid_n", type=int, default=200)
    parser.add_argument("--grid_seed", type=int, default=44)

    return parser.parse_args()


def build_experiment_config(args) -> ExperimentConfig:
    seeds = parse_int_list(args.seeds)
    if not seeds:
        raise ValueError("--seeds must contain at least one seed, e.g. 42,43,44,45,46")

    return ExperimentConfig(
        cv_split_dir=args.cv_split_dir,
        image_embedding_dir=args.image_embedding_dir,
        output_dir=args.output_dir,
        num_folds=args.num_folds,
        seeds=seeds,
        patient_id_col=args.patient_id_col,
        time_col=args.time_col,
        event_col=args.event_col,
        image_feature_key=args.image_feature_key,
        freeze_embedding=args.freeze_embedding,
    )


def main() -> None:
    args = parse_args()

    experiment_cfg = build_experiment_config(args)
    run_cfg = RunConfig(
        experiment=experiment_cfg,
        grid_n=args.grid_n,
        grid_seed=args.grid_seed,
    )

    model_names = parse_str_list(args.model_names) or ["abmil", "transmil", "clam", "dsmil"]
    grid = build_grid(
        n=run_cfg.grid_n,
        seed=run_cfg.grid_seed,
        model_names=model_names,
    )
    if not grid:
        raise ValueError("No grid configuration was created.")

    device = get_device()
    print(f"Using device: {device}")

    runner = GridRunner(
        run_cfg=run_cfg,
        grid=grid,
        device=device,
    )
    runner.run()


if __name__ == "__main__":
    main()
