from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from models.abmil import ABMILGatedBaseConfig, ABMILModel


def _build_risk_head(in_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.BatchNorm1d(hidden_dim),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, 1),
    )


def _unpack_batch_input(batch_or_x, attn_mask=None):
    if isinstance(batch_or_x, dict):
        batch = batch_or_x
        x = batch["features"]
        attn_mask = batch.get("attn_mask", attn_mask)
    else:
        x = batch_or_x

    if x.dim() == 2:
        x = x.unsqueeze(0)

    if x.dim() != 3:
        raise ValueError(
            f"Expected features shape (K, D), (1, K, D), or (B, K, D), got {tuple(x.shape)}"
        )

    if attn_mask is not None and attn_mask.dim() == 1:
        attn_mask = attn_mask.unsqueeze(0)

    return x, attn_mask


class MILSurvivalRiskModel(nn.Module):
    """
    Wrap a MIL_Lab model encoder and replace its classification output with
    a DeepSurv risk head.
    """

    def __init__(
        self,
        encoder: nn.Module,
        feature_dim: int,
        hidden_dim: int,
        dropout: float,
        freeze_embedding: bool = True,
        pass_attn_mask: bool = True,
        sample_wise: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self.freeze_embedding = freeze_embedding
        self.pass_attn_mask = pass_attn_mask
        self.sample_wise = sample_wise
        self.risk_head = _build_risk_head(feature_dim, hidden_dim, dropout)

    def forward(
        self,
        batch_or_x,
        attn_mask=None,
        return_attention: bool = False,
        return_slide_feats: bool = False,
    ):
        x, attn_mask = _unpack_batch_input(batch_or_x, attn_mask=attn_mask)

        if self.freeze_embedding:
            x = x.detach()

        wsi_feats, log_dict = self.forward_features(
            x,
            attn_mask=attn_mask,
            return_attention=return_attention,
        )
        risk = self.risk_head(wsi_feats)

        results_dict = {"risk": risk}
        if return_slide_feats:
            log_dict["slide_feats"] = wsi_feats

        return results_dict, log_dict

    def forward_features(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        if self.sample_wise:
            return self._forward_features_sample_wise(
                x,
                attn_mask=attn_mask,
                return_attention=return_attention,
            )

        kwargs = {"return_attention": return_attention}
        if self.pass_attn_mask:
            kwargs["attn_mask"] = attn_mask.float() if attn_mask is not None else None

        feats, log_dict = self.encoder.forward_features(x, **kwargs)
        return self._normalize_slide_feats(feats), log_dict

    def _forward_features_sample_wise(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        feats_list = []
        attention_list = []

        for i in range(x.shape[0]):
            x_i = x[i]
            if attn_mask is not None:
                x_i = x_i[attn_mask[i].bool()]

            kwargs = {"return_attention": return_attention}
            if self.pass_attn_mask:
                kwargs["attn_mask"] = None

            feats_i, log_i = self.encoder.forward_features(x_i.unsqueeze(0), **kwargs)
            feats_list.append(self._normalize_slide_feats(feats_i))

            if return_attention and isinstance(log_i, dict) and "attention" in log_i:
                attention_list.append(log_i["attention"])

        log_dict = {}
        if return_attention and attention_list:
            log_dict["attention"] = attention_list

        return torch.cat(feats_list, dim=0), log_dict

    @staticmethod
    def _normalize_slide_feats(feats: torch.Tensor) -> torch.Tensor:
        if feats.dim() == 1:
            feats = feats.unsqueeze(0)
        elif feats.dim() == 3:
            if feats.shape[1] == 1:
                feats = feats.squeeze(1)
            else:
                feats = feats.mean(dim=1)
        return feats


class ABMILDeepSurv(MILSurvivalRiskModel):
    """
    MIL_Lab ABMILModel encoder + DeepSurv risk head.
    """

    def __init__(
        self,
        input_dim: int = 1024,
        M: int = 500,
        L: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.25,
        freeze_embedding: bool = True,
    ):
        config = ABMILGatedBaseConfig(
            in_dim=input_dim,
            embed_dim=M,
            attn_dim=L,
            num_fc_layers=1,
            dropout=dropout,
            gate=True,
            num_classes=1,
        )
        encoder = ABMILModel(config)
        super().__init__(
            encoder=encoder,
            feature_dim=M,
            hidden_dim=hidden_dim,
            dropout=dropout,
            freeze_embedding=freeze_embedding,
            pass_attn_mask=True,
            sample_wise=False,
        )


UniAttnMILDeepSurv = ABMILDeepSurv
