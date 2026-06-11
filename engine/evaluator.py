from __future__ import annotations

import pandas as pd
import torch
from sksurv.metrics import concordance_index_censored

from data.batch import move_batch_to_device


def forward_batch(model, batch, return_attention: bool = False, return_slide_feats: bool = False):
    output = model(
        batch,
        return_attention=return_attention,
        return_slide_feats=return_slide_feats,
    )

    log_dict = {}
    if isinstance(output, tuple):
        results_dict = output[0]
        if len(output) > 1 and isinstance(output[1], dict):
            log_dict = output[1]
    else:
        results_dict = output

    if not isinstance(results_dict, dict) or "risk" not in results_dict:
        raise KeyError("Model forward output must contain results_dict['risk'].")

    risk = results_dict["risk"].view(-1)
    return risk, results_dict, log_dict


def _assert_finite_risk(risk, batch, context: str) -> None:
    if torch.isfinite(risk).all():
        return

    print(f"[ERROR] NaN/Inf detected in risk during {context}")
    print("patient_id:", batch["patient_id"])
    print("risk:", risk)
    print("time:", batch["time"])
    print("event:", batch["event"])
    if "features" in batch:
        x = batch["features"]
        print("x finite:", torch.isfinite(x).all().item())
        print("x min/max:", x.nanmin().item(), x.nanmax().item())
    if "attn_mask" in batch:
        attn_mask = batch["attn_mask"]
        print("attn_mask dtype:", attn_mask.dtype)
        print("attn_mask shape:", attn_mask.shape)
        print("attn_mask sum per sample:", attn_mask.sum(dim=1))
    raise ValueError(f"NaN/Inf risk during {context}")


def evaluate_loss(model, loader, loss_fn, device, lambda_risk: float = 0.0) -> float:
    """
    Compute CoxPH loss on the whole loader at once.

    Cox partial likelihood depends on risk ranking within a risk set, so this is
    preferable to averaging per-batch validation losses.
    """
    model.eval()

    all_risks = []
    all_times = []
    all_events = []

    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            risk, _, _ = forward_batch(model, batch)
            _assert_finite_risk(risk, batch, context="loss evaluation")

            all_risks.append(risk)
            all_times.append(batch["time"])
            all_events.append(batch["event"].float())

    all_risks = torch.cat(all_risks, dim=0)
    all_times = torch.cat(all_times, dim=0)
    all_events = torch.cat(all_events, dim=0)

    cox_loss = loss_fn(all_risks, all_times, all_events)
    risk_l2 = all_risks.pow(2).mean()
    loss = cox_loss + lambda_risk * risk_l2

    if not torch.isfinite(loss):
        print("[ERROR] NaN/Inf detected in evaluation loss")
        print("risk:", all_risks)
        print("time:", all_times)
        print("event:", all_events)
        raise ValueError("NaN/Inf evaluation loss")

    return float(loss.item())


def evaluate_c_index(model, loader, device):
    model.eval()

    all_patient_ids = []
    all_risks = []
    all_times = []
    all_events = []

    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            risk, _, _ = forward_batch(model, batch)
            _assert_finite_risk(risk, batch, context="evaluation")

            all_patient_ids.extend(batch["patient_id"])
            all_risks.append(risk.detach().cpu())
            all_times.append(batch["time"].detach().cpu())
            all_events.append(batch["event"].detach().cpu())

    all_risks = torch.cat(all_risks).numpy()
    all_times = torch.cat(all_times).numpy()
    all_events = torch.cat(all_events).numpy().astype(bool)

    if all_events.sum() == 0:
        raise ValueError("No events in evaluation set. C-index is not meaningful.")

    c_index = concordance_index_censored(
        event_indicator=all_events,
        event_time=all_times,
        estimate=all_risks,
    )[0]

    pred_df = pd.DataFrame(
        {
            "patient_id": all_patient_ids,
            "risk": all_risks,
            "time": all_times,
            "event": all_events.astype(int),
        }
    )

    return float(c_index), pred_df
