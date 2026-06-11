from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sksurv.util import Surv

from config import ExperimentConfig, ModelConfig


class MILCVPreparer:
    """
    Prepare one fold of MIL survival data using pre-defined CV split CSV files.

    Expected files:
        cv_split_dir/train_fold_{fold}.csv
        cv_split_dir/test_fold_{fold}.csv

    Each patient should have one image embedding file:
        image_embedding_dir/{patient_id}.pt

    Each .pt file should contain:
        obj["embeddings"]: shape = (num_patches, 1024)
    """

    def __init__(
        self,
        experiment_cfg: ExperimentConfig,
        model_cfg: ModelConfig,
        fold: int,
    ):
        self.experiment_cfg = experiment_cfg
        self.model_cfg = model_cfg
        self.fold = fold

        self.image_cache = {}
        self.image_dim: Optional[int] = None

        self.X_train: Optional[List[np.ndarray]] = None
        self.y_train = None
        self.train_ids: Optional[List[str]] = None

        self.X_test: Optional[List[np.ndarray]] = None
        self.y_test = None
        self.test_ids: Optional[List[str]] = None

    def _train_csv_path(self) -> str:
        return os.path.join(
            self.experiment_cfg.cv_split_dir,
            f"train_fold_{self.fold}.csv",
        )

    def _test_csv_path(self) -> str:
        return os.path.join(
            self.experiment_cfg.cv_split_dir,
            f"test_fold_{self.fold}.csv",
        )

    def _image_embedding_path(self, patient_id: str) -> str:
        pid = int(float(patient_id))
        pid_3digit = f"{pid:03d}"

        path = os.path.join(
            self.experiment_cfg.image_embedding_dir,
            pid_3digit,
            "uni_embeddings.pt",
        )

        if os.path.exists(path):
            return path

        raise FileNotFoundError(
            f"Cannot find image embedding pt for patient_id={patient_id}. "
            f"Expected path: {path}"
        )

    def load_image_embedding(self, patient_id: str) -> np.ndarray:
        pid = str(patient_id)

        # Normalize cache key, so "180" and "180.0" do not duplicate too much
        try:
            cache_key = str(int(float(pid)))
        except ValueError:
            cache_key = pid

        if cache_key in self.image_cache:
            return self.image_cache[cache_key]

        path = self._image_embedding_path(pid)

        obj = torch.load(path, map_location="cpu")

        if not isinstance(obj, dict):
            raise TypeError(
                f"Expected .pt file to contain a dict, but got {type(obj)} "
                f"for patient_id={patient_id}, path={path}"
            )

        if self.experiment_cfg.image_feature_key not in obj:
            raise KeyError(
                f"pt file {path} missing key '{self.experiment_cfg.image_feature_key}'. "
                f"Available keys: {list(obj.keys())}"
            )

        feat = obj[self.experiment_cfg.image_feature_key]

        if isinstance(feat, torch.Tensor):
            feat = feat.detach().cpu().numpy()
        else:
            feat = np.asarray(feat)

        feat = np.asarray(feat, dtype=np.float32)

        if feat.ndim != 2:
            raise ValueError(
                f"Expected embeddings with shape (num_patches, feature_dim), "
                f"but got {feat.shape} for patient_id={patient_id}"
            )

        num_patches, feature_dim = feat.shape

        if feature_dim != self.model_cfg.input_dim:
            raise ValueError(
                f"Expected feature dim = {self.model_cfg.input_dim}, "
                f"but got {feature_dim} for patient_id={patient_id}. "
                f"Feature shape: {feat.shape}"
            )

        if num_patches <= 0:
            raise ValueError(
                f"No patches found for patient_id={patient_id}. "
                f"Feature shape: {feat.shape}"
            )

        if self.image_dim is None:
            self.image_dim = int(feature_dim)
            print(f"[Info] Image feature dim: {self.image_dim}")
        elif feature_dim != self.image_dim:
            raise ValueError(
                f"Image feature dim mismatch for patient_id={patient_id}: "
                f"got {feature_dim}, expected {self.image_dim}"
            )

        self.image_cache[cache_key] = feat
        return feat

    def _load_split_dataframe(self, csv_path: str, split_name: str) -> pd.DataFrame:
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"{split_name} CSV not found: {csv_path}")

        df = pd.read_csv(csv_path)

        required_cols = {
            self.experiment_cfg.patient_id_col,
            self.experiment_cfg.time_col,
            self.experiment_cfg.event_col,
        }

        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(
                f"{csv_path} missing required columns: {missing}. "
                f"Available columns: {list(df.columns)}"
            )

        df = df.rename(
            columns={
                self.experiment_cfg.patient_id_col: "patient_id",
                self.experiment_cfg.time_col: "time",
                self.experiment_cfg.event_col: "event",
            }
        )

        df["patient_id"] = df["patient_id"].astype(str)
        df["time"] = pd.to_numeric(df["time"], errors="coerce")
        df["event"] = pd.to_numeric(df["event"], errors="coerce")

        before = len(df)
        df = df.dropna(subset=["patient_id", "time", "event"]).copy()
        after = len(df)

        if after < before:
            print(
                f"[Warning] {split_name}: dropped {before - after} rows with "
                f"missing patient_id/time/event."
            )

        df["time"] = df["time"].astype(float)
        df["event"] = df["event"].astype(int)

        if not set(df["event"].unique()).issubset({0, 1}):
            raise ValueError(
                f"{split_name}: event column must be 0/1. "
                f"Found values: {sorted(df['event'].unique())}"
            )

        if (df["time"] <= 0).any():
            bad = df[df["time"] <= 0][["patient_id", "time", "event"]].head(20)
            raise ValueError(
                f"{split_name}: survival time must be > 0. Bad examples:\n{bad}"
            )

        if df["patient_id"].duplicated().any():
            duplicated = df["patient_id"].value_counts()
            duplicated = duplicated[duplicated > 1]
            raise ValueError(
                f"{split_name}: duplicate patient_id rows found. "
                f"Examples: {duplicated.head(20).to_dict()}"
            )

        return df

    def _df_to_bags(
        self,
        df: pd.DataFrame,
        split_name: str,
    ) -> Tuple[List[np.ndarray], np.ndarray, List[str]]:
        X_list = []
        times = []
        events = []
        ids = []

        missing_image_ids = []

        for _, row in df.iterrows():
            pid = str(row["patient_id"])

            try:
                img_bag = self.load_image_embedding(pid)
            except FileNotFoundError:
                missing_image_ids.append(pid)
                continue

            X_list.append(img_bag)
            times.append(float(row["time"]))
            events.append(int(row["event"]))
            ids.append(pid)

        if missing_image_ids:
            unique_missing = sorted(set(missing_image_ids))
            raise KeyError(
                f"{split_name}: {len(unique_missing)} patient_ids are missing image pt files. "
                f"First 30 missing IDs: {unique_missing[:30]}"
            )

        if not X_list:
            raise ValueError(f"{split_name}: no matched samples after patient_id matching.")

        y = Surv.from_arrays(
            event=np.asarray(events, dtype=bool),
            time=np.asarray(times, dtype=float),
        )

        return X_list, y, ids

    def prepare_data(self) -> None:
        train_csv = self._train_csv_path()
        test_csv = self._test_csv_path()

        train_df = self._load_split_dataframe(train_csv, "train")
        test_df = self._load_split_dataframe(test_csv, "test")

        # Check leakage
        train_ids_set = set(train_df["patient_id"].astype(str))
        test_ids_set = set(test_df["patient_id"].astype(str))
        overlap = train_ids_set.intersection(test_ids_set)

        if overlap:
            raise ValueError(
                f"Data leakage detected: {len(overlap)} patient_ids appear in both "
                f"train and test for fold {self.fold}. "
                f"Examples: {list(sorted(overlap))[:30]}"
            )

        self.X_train, self.y_train, self.train_ids = self._df_to_bags(
            train_df,
            split_name="train",
        )

        self.X_test, self.y_test, self.test_ids = self._df_to_bags(
            test_df,
            split_name="test",
        )

        train_patch_counts = np.asarray([x.shape[0] for x in self.X_train])
        test_patch_counts = np.asarray([x.shape[0] for x in self.X_test])

        print(f"\n[Info] Fold {self.fold} prepared")
        print(f"Train CSV: {train_csv}")
        print(f"Test  CSV: {test_csv}")
        print(f"Image embedding dir: {self.experiment_cfg.image_embedding_dir}")
        print(f"Train patients: {len(self.X_train)}")
        print(f"Test  patients: {len(self.X_test)}")
        print(f"Feature dim: {self.image_dim}")

        print(
            f"Train patch counts: "
            f"min={train_patch_counts.min()}, "
            f"median={np.median(train_patch_counts):.0f}, "
            f"max={train_patch_counts.max()}"
        )
        print(
            f"Test patch counts:  "
            f"min={test_patch_counts.min()}, "
            f"median={np.median(test_patch_counts):.0f}, "
            f"max={test_patch_counts.max()}"
        )

        print(f"Train events: {int(self.y_train['event'].sum())}/{len(self.y_train)}")
        print(f"Test  events: {int(self.y_test['event'].sum())}/{len(self.y_test)}")
