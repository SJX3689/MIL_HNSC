
import torch
from torch.utils.data import Dataset
import numpy as np


class MILSurvivalDataset(Dataset):
    def __init__(self, X_list, y, patient_ids, max_patches=None):
        self.X_list = X_list
        self.y = y
        self.patient_ids = patient_ids
        self.max_patches = max_patches

    def __len__(self):
        return len(self.X_list)

    def __getitem__(self, idx):
        x = self.X_list[idx]  # numpy array, shape: (n_i, 1024)

        if self.max_patches is not None and x.shape[0] > self.max_patches:
            selected = np.random.choice(
                x.shape[0],
                size=self.max_patches,
                replace=False,
            )
            x = x[selected]

        x = torch.tensor(x, dtype=torch.float32)

        event = bool(self.y[idx]["event"])
        time = float(self.y[idx]["time"])

        return {
            "patient_id": self.patient_ids[idx],
            "features": x,  # (n_i, 1024)
            "event": torch.tensor(event, dtype=torch.bool),
            "time": torch.tensor(time, dtype=torch.float32),
        }


def abmil_padding_collate_fn(batch):
    """
    Collate function for ABMIL with variable-length bags.

    Input:
        batch: list of samples from MILSurvivalDataset

    Output:
        features:  (B, max_num_patches, feature_dim)
        attn_mask: (B, max_num_patches)
                   True  = real patch
                   False = padded patch
        event:     (B,)
        time:      (B,)
    """

    batch_size = len(batch)

    patch_counts = [item["features"].shape[0] for item in batch]
    max_num_patches = max(patch_counts)
    feature_dim = batch[0]["features"].shape[1]

    features = torch.zeros(
        batch_size,
        max_num_patches,
        feature_dim,
        dtype=torch.float32,
    )

    attn_mask = torch.zeros(
        batch_size,
        max_num_patches,
        dtype=torch.bool,
    )

    events = torch.zeros(batch_size, dtype=torch.bool)
    times = torch.zeros(batch_size, dtype=torch.float32)
    patient_ids = []

    for i, item in enumerate(batch):
        x = item["features"]  # (n_i, 1024)
        n_i = x.shape[0]

        features[i, :n_i, :] = x
        attn_mask[i, :n_i] = True

        events[i] = item["event"]
        times[i] = item["time"]
        patient_ids.append(item["patient_id"])

    return {
        "patient_id": patient_ids,
        "features": features,
        "attn_mask": attn_mask,
        "event": events,
        "time": times,
    }