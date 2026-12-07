"""Adapter for exact upstream OPED (https://github.com/xuhao-1/OPED).

Loads ``pegRNA_PredictingCodes`` from untouched ``vendor/models/oped`` and
applies two PyTorch 2.x / checkpoint-compatibility adaptations in Python:

1. ``_pool_with_pad_mask`` — NaN-safe attention pooling when short PBS/RT
   sequences produce all-padding k-mer channels.
2. ``build_oped_fully_connected_layers`` — generic MLP builder supporting
   arbitrary depth (the vendored ``order3_decoder`` checkpoint has 6 hidden
   layers, whereas upstream's hard-coded ``elif`` ladder stops at 5).
"""
from __future__ import annotations

import importlib
import math
import sys
import types
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from pe_ensemble.models.vendor_path import resolve_vendor_models_path


def oped_vendor_root() -> Path:
    return resolve_vendor_models_path("oped").resolve()


def _pool_with_pad_mask(
    values: torch.Tensor,
    scores: torch.Tensor,
    pad_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention-pool encoder outputs, NaN-safe for all-pad sequences."""
    scores = scores.masked_fill(pad_mask.T, float("-inf"))
    weights = F.softmax(scores, dim=0)
    weights = torch.nan_to_num(weights, nan=0.0)
    pooled = (
        weights.unsqueeze(-1)
        .permute(1, 2, 0)
        .bmm(values.permute(1, 0, 2))
        .squeeze(-2)
    )
    all_pad = pad_mask.all(dim=1)
    if bool(all_pad.any()):
        pooled = pooled.clone()
        pooled[all_pad] = 0
    return pooled, weights.T


def build_oped_fully_connected_layers(
    *,
    in_features: int,
    hidden_size_fully: Any,
    output_size: int,
    dropout: float,
) -> nn.Module:
    """Build OPED's final MLP for an arbitrary number of hidden sizes."""
    if hidden_size_fully is None:
        return nn.Linear(in_features, output_size)
    if not isinstance(hidden_size_fully, (list, tuple)) or not hidden_size_fully:
        raise ValueError(
            "hidden_size_fully must be None or a non-empty list of layer widths"
        )
    layers: list[nn.Module] = []
    prev = int(in_features)
    for width in hidden_size_fully:
        w = int(width)
        layers.extend(
            [
                nn.Linear(prev, w),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
        )
        prev = w
    layers.append(nn.Linear(prev, int(output_size)))
    return nn.Sequential(*layers)


def _patch_oped_models(train_model_mod: types.ModuleType) -> None:
    if getattr(train_model_mod, "_pehub_adapted", False):
        return

    enc_cls = train_model_mod.TransformerEncoderModelOrder3
    enc_dec_cls = train_model_mod.TransformerEncoderDecoderModelOrder3

    def _encoder_order3_forward(self, input):
        memories = []
        att_weight = []
        for j in range(0, len(self.ntokens)):
            for i in range(0, self.n):
                seq = self.embedding[j](input[j * len(self.ntokens) + i].T) * math.sqrt(
                    self.embedding_size
                )
                seq = self.pos_encoder(seq)
                mask = self.padding_mask(input[j * len(self.ntokens) + i], pad_idx=0)
                values = self.encoder[j * len(self.ntokens) + i](
                    src=seq, mask=None, src_key_padding_mask=mask
                )
                scores = self.linear_att[j * len(self.ntokens) + i](values).squeeze(-1)
                memory, scores_t = _pool_with_pad_mask(values, scores, mask)
                att_weight.append(scores_t)
                memories.append(memory)

        combined = torch.cat([memories[i] for i in range(0, len(memories))], 1)
        output = self.fully_connected_layers(combined)
        if self.softmax_bool:
            output = F.softmax(output, dim=-1)
        return output, att_weight

    orig_enc_dec_init = enc_dec_cls.__init__

    def _enc_dec_order3_init(
        self,
        ntokens=[4, 16, 64],
        embedding_size=512,
        hidden_size=[2048, 2048, 2048],
        hidden_size_fully=None,
        output_size=1,
        nhead=8,
        num_encoder_layers=[6, 6, 6],
        dropout=0.1,
        softmax_bool=False,
        other_size=0,
    ):
        orig_enc_dec_init(
            self,
            ntokens=ntokens,
            embedding_size=embedding_size,
            hidden_size=hidden_size,
            hidden_size_fully=None,
            output_size=output_size,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            dropout=dropout,
            softmax_bool=softmax_bool,
            other_size=other_size,
        )
        in_features = self.n * len(self.ntokens) * embedding_size + self.other_size
        self.fully_connected_layers = build_oped_fully_connected_layers(
            in_features=in_features,
            hidden_size_fully=hidden_size_fully,
            output_size=output_size,
            dropout=dropout,
        )
        self._reset_parameters()

    def _enc_dec_order3_forward(self, input):
        memories = []
        att_weight = []
        encoder_memories = []
        encoder_masks = []
        for j in range(0, len(self.ntokens)):
            for i in range(0, self.n):
                seq = self.embedding[j](input[j * len(self.ntokens) + i].T) * math.sqrt(
                    self.embedding_size
                )
                seq = self.pos_encoder(seq)
                mask = self.padding_mask(input[j * len(self.ntokens) + i], pad_idx=0)
                if i == 0:
                    values = self.encoder_decoder[j * len(self.ntokens) + i](
                        src=seq, mask=None, src_key_padding_mask=mask
                    )
                    encoder_memories.append(values)
                    encoder_masks.append(mask)
                else:
                    values = self.encoder_decoder[j * len(self.ntokens) + i](
                        tgt=seq,
                        memory=encoder_memories[-1],
                        tgt_key_padding_mask=mask,
                        memory_key_padding_mask=encoder_masks[-1],
                    )
                scores = self.linear_att[j * len(self.ntokens) + i](values).squeeze(-1)
                memory, scores_t = _pool_with_pad_mask(values, scores, mask)
                att_weight.append(scores_t)
                memories.append(memory)

        combined = torch.cat([memories[i] for i in range(0, len(memories))], 1)
        output = self.fully_connected_layers(combined)
        if self.softmax_bool:
            output = F.softmax(output, dim=-1)
        return output, att_weight

    enc_cls.forward = _encoder_order3_forward
    enc_dec_cls.__init__ = _enc_dec_order3_init
    enc_dec_cls.forward = _enc_dec_order3_forward
    train_model_mod.build_oped_fully_connected_layers = build_oped_fully_connected_layers
    train_model_mod._pool_with_pad_mask = _pool_with_pad_mask
    train_model_mod._pehub_adapted = True


@lru_cache(maxsize=1)
def load_upstream_oped() -> tuple[types.ModuleType, types.ModuleType]:
    """Return adapted ``(train_model, evaluate_model)`` from upstream OPED."""
    root = oped_vendor_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    train_model_mod = importlib.import_module("pegRNA_PredictingCodes.train_model")
    evaluate_model_mod = importlib.import_module("pegRNA_PredictingCodes.evaluate_model")
    _patch_oped_models(train_model_mod)
    return train_model_mod, evaluate_model_mod


def get_oped_model_classes():
    train_model_mod, _ = load_upstream_oped()
    return (
        train_model_mod.TransformerEncoderModelOrder3,
        train_model_mod.TransformerEncoderDecoderModelOrder3,
    )


def get_oped_evaluators():
    _, evaluate_model_mod = load_upstream_oped()
    return (
        evaluate_model_mod.transformer_predictor_order3,
        evaluate_model_mod.evaluate_transformer_order3,
    )
