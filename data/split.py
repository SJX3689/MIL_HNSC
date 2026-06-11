from __future__ import annotations

import numpy as np


def split_train_val_indices(y, val_fraction: float = 0.2, seed: int = 123):
    """
    Stratified split by event status from the outer train set.

    y is a scikit-survival structured array with fields ["event", "time"].
    """
    events = np.asarray(y["event"], dtype=bool)

    event_idx = np.where(events)[0]
    censored_idx = np.where(~events)[0]

    rng = np.random.default_rng(seed)
    rng.shuffle(event_idx)
    rng.shuffle(censored_idx)

    n_val_event = int(round(len(event_idx) * val_fraction))
    n_val_censored = int(round(len(censored_idx) * val_fraction))

    if len(event_idx) > 0:
        n_val_event = max(1, n_val_event)

    if len(censored_idx) > 0:
        n_val_censored = max(1, n_val_censored)

    val_idx = np.concatenate(
        [
            event_idx[:n_val_event],
            censored_idx[:n_val_censored],
        ]
    )

    train_idx = np.concatenate(
        [
            event_idx[n_val_event:],
            censored_idx[n_val_censored:],
        ]
    )

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError(
            f"Bad train/val split: train={len(train_idx)}, val={len(val_idx)}"
        )

    if np.asarray(y[train_idx]["event"], dtype=bool).sum() == 0:
        raise ValueError("No events in inner train set after train/val split.")

    if np.asarray(y[val_idx]["event"], dtype=bool).sum() == 0:
        raise ValueError("No events in validation set after train/val split.")

    return train_idx.tolist(), val_idx.tolist()


def subset_mil_data(X_list, y, patient_ids, indices):
    X_sub = [X_list[i] for i in indices]
    y_sub = y[indices]
    ids_sub = [patient_ids[i] for i in indices]
    return X_sub, y_sub, ids_sub


def describe_surv_split(name: str, y) -> None:
    event = np.asarray(y["event"], dtype=bool)
    time = np.asarray(y["time"], dtype=float)

    print(f"\n[{name}]")
    print(f"n = {len(y)}")
    print(f"events = {event.sum()}/{len(y)} = {event.mean():.3f}")
    print("time all:", np.percentile(time, [0, 25, 50, 75, 100]))

    if event.sum() > 0:
        print("time event:", np.percentile(time[event], [0, 25, 50, 75, 100]))

    if (~event).sum() > 0:
        print("time censored:", np.percentile(time[~event], [0, 25, 50, 75, 100]))
