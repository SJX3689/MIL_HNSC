from __future__ import annotations

from dataclasses import dataclass

from torch.utils.data import DataLoader

from config import ExperimentConfig, ModelConfig, TrainConfig
from data_processor.data_set import MILSurvivalDataset, abmil_padding_collate_fn
from data_processor.prepare_data import MILCVPreparer

from .split import describe_surv_split, split_train_val_indices, subset_mil_data


@dataclass
class MILDataModule:
    experiment_cfg: ExperimentConfig
    model_cfg: ModelConfig
    train_cfg: TrainConfig
    fold: int
    seed: int

    def __post_init__(self):
        self.preparer = None
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.train_loader = None
        self.train_eval_loader = None
        self.val_loader = None
        self.test_loader = None

    def prepare_data(self) -> MILCVPreparer:
        preparer = MILCVPreparer(
            experiment_cfg=self.experiment_cfg,
            model_cfg=self.model_cfg,
            fold=self.fold,
        )
        preparer.prepare_data()
        self.preparer = preparer
        return preparer

    def setup(self) -> None:
        preparer = self.prepare_data()

        inner_train_idx, val_idx = split_train_val_indices(
            y=preparer.y_train,
            val_fraction=self.train_cfg.val_fraction,
            seed=self.seed,
        )

        X_inner_train, y_inner_train, inner_train_ids = subset_mil_data(
            preparer.X_train,
            preparer.y_train,
            preparer.train_ids,
            inner_train_idx,
        )

        X_val, y_val, val_ids = subset_mil_data(
            preparer.X_train,
            preparer.y_train,
            preparer.train_ids,
            val_idx,
        )

        describe_surv_split("inner_train", y_inner_train)
        describe_surv_split("val", y_val)
        describe_surv_split("test", preparer.y_test)

        self.train_dataset = MILSurvivalDataset(
            X_list=X_inner_train,
            y=y_inner_train,
            patient_ids=inner_train_ids,
            max_patches=self.train_cfg.max_patches,
        )
        self.val_dataset = MILSurvivalDataset(
            X_list=X_val,
            y=y_val,
            patient_ids=val_ids,
            max_patches=self.train_cfg.max_patches,
        )
        self.test_dataset = MILSurvivalDataset(
            X_list=preparer.X_test,
            y=preparer.y_test,
            patient_ids=preparer.test_ids,
            max_patches=self.train_cfg.max_patches,
        )

        print(
            f"[Info] Inner split: "
            f"train={len(self.train_dataset)}, "
            f"val={len(self.val_dataset)}, "
            f"test={len(self.test_dataset)}"
        )
        print(
            f"[Info] Inner train events: "
            f"{int(y_inner_train['event'].sum())}/{len(y_inner_train)}"
        )
        print(f"[Info] Val events: {int(y_val['event'].sum())}/{len(y_val)}")

        self.train_loader = self._build_loader(
            self.train_dataset,
            shuffle=True,
            drop_last=True,
        )
        self.train_eval_loader = self._build_loader(
            self.train_dataset,
            shuffle=False,
            drop_last=False,
        )
        self.val_loader = self._build_loader(
            self.val_dataset,
            shuffle=False,
            drop_last=False,
        )
        self.test_loader = self._build_loader(
            self.test_dataset,
            shuffle=False,
            drop_last=False,
        )

    def _build_loader(self, dataset, shuffle: bool, drop_last: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.train_cfg.batch_size,
            shuffle=shuffle,
            collate_fn=abmil_padding_collate_fn,
            num_workers=self.train_cfg.num_workers,
            drop_last=drop_last,
        )
