from __future__ import annotations

from config import ModelConfig

from .abmil_deepsurv import ABMILDeepSurv, MILSurvivalRiskModel
from models.clam import CLAMConfig, CLAMModel
from models.dsmil import DSMILConfig, DSMILModel
from models.transmil import TransMILConfig, TransMILModel


def build_model(model_cfg: ModelConfig):
    model_name = model_cfg.model_name.lower()

    if model_name in {"abmil", "uniattn", "uni_attn"}:
        return ABMILDeepSurv(
            input_dim=model_cfg.input_dim,
            M=model_cfg.embed_dim,
            L=model_cfg.attn_dim,
            hidden_dim=model_cfg.hidden_dim,
            dropout=model_cfg.dropout,
            freeze_embedding=model_cfg.freeze_embedding,
        )

    if model_name == "clam":
        encoder = CLAMModel(
            CLAMConfig(
                in_dim=model_cfg.input_dim,
                embed_dim=model_cfg.embed_dim,
                attention_dim=model_cfg.attn_dim,
                n_fc_layers=1,
                dropout=model_cfg.dropout,
                num_classes=1,
                instance_loss_fn="ce",
            )
        )
        return MILSurvivalRiskModel(
            encoder=encoder,
            feature_dim=model_cfg.embed_dim,
            hidden_dim=model_cfg.hidden_dim,
            dropout=model_cfg.dropout,
            freeze_embedding=model_cfg.freeze_embedding,
            pass_attn_mask=False,
            sample_wise=True,
        )

    if model_name == "transmil":
        encoder = TransMILModel(
            TransMILConfig(
                in_dim=model_cfg.input_dim,
                embed_dim=model_cfg.embed_dim,
                num_fc_layers=1,
                dropout=model_cfg.dropout,
                num_classes=1,
                num_attention_layers=model_cfg.num_attention_layers,
                num_heads=model_cfg.num_heads,
            )
        )
        return MILSurvivalRiskModel(
            encoder=encoder,
            feature_dim=model_cfg.embed_dim,
            hidden_dim=model_cfg.hidden_dim,
            dropout=model_cfg.dropout,
            freeze_embedding=model_cfg.freeze_embedding,
            pass_attn_mask=False,
            sample_wise=True,
        )

    if model_name == "dsmil":
        encoder = DSMILModel(
            DSMILConfig(
                in_dim=model_cfg.input_dim,
                embed_dim=model_cfg.embed_dim,
                num_fc_layers=1,
                dropout=model_cfg.dropout,
                attn_dim=model_cfg.attn_dim,
                num_classes=1,
            )
        )
        return MILSurvivalRiskModel(
            encoder=encoder,
            feature_dim=model_cfg.embed_dim,
            hidden_dim=model_cfg.hidden_dim,
            dropout=model_cfg.dropout,
            freeze_embedding=model_cfg.freeze_embedding,
            pass_attn_mask=True,
            sample_wise=False,
        )

    raise ValueError(
        f"Unknown model_name={model_cfg.model_name!r}. "
        "Expected one of: abmil, clam, transmil, dsmil."
    )
