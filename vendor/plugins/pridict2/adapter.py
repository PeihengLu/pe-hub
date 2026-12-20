"""Adapter for exact upstream PRIDICT2 (https://github.com/Schwank-Lab/PRIDICT2).

Imports ``pridict`` directly from untouched ``vendor/models/pridict2`` (via PEP
420 namespace packages, requiring no ``__init__.py`` edits in upstream) and
applies runtime compatibility adaptations for PyTorch 2.x and pandas >= 2.2:

1. ``model.py`` — ``torch.cat(..., dim=-1)`` in ``AnnotEmbeder_InitSeq`` /
   ``AnnotEmbeder_MutSeq`` (replaces legacy ``axis=-1``).
2. ``data_preprocess.py`` — pandas >= 2.2 ``groupby.apply(..., include_groups=False)``,
   ``sdf.iloc[0]`` instead of ``squeeze()``, robust ``get_startend_pos``,
   ``fillna(5).astype(np.int64)`` in ``process_perbase_df``, and sizing
   annotation matrices from both WT and Mut aligned strands.
3. ``dataset.py`` — clamping ``upper_init_thr`` / ``upper_mut_thr`` in
   ``create_datatensor`` to available indexed columns across both strands.
4. ``predict_outcomedistrib.py`` — normalizing collated ``seq_id`` batches
   (``_batch_seq_ids_to_list``) for PyTorch 2.x DataLoaders.
"""
from __future__ import annotations

import importlib
import sys
import types
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from pe_ensemble.models.vendor_path import resolve_vendor_models_path


def pridict2_vendor_root() -> Path:
    return resolve_vendor_models_path("pridict2").resolve()


def _batch_seq_ids_to_list(b_seqs_id: Any) -> list[Any]:
    """Normalize collated seq_id batch (tensor, tuple, list, or scalar) to a list."""
    if isinstance(b_seqs_id, torch.Tensor):
        return b_seqs_id.tolist()
    if isinstance(b_seqs_id, (tuple, list)):
        return list(b_seqs_id)
    return [b_seqs_id]


def _max_indexed_col(df: pd.DataFrame, prefix: str) -> int:
    """Largest ``{prefix}{i}`` column index, or -1 if none exist."""
    best = -1
    width = len(prefix)
    for col in df.columns:
        if not isinstance(col, str) or not col.startswith(prefix):
            continue
        rest = col[width:]
        if rest.isdigit():
            best = max(best, int(rest))
    return best


def _patch_model(model_mod: types.ModuleType) -> None:
    if getattr(model_mod, "_pehub_adapted", False):
        return

    def _init_forward(self, X_nucl, X_proto, X_pbs, X_rt):
        if self.assemb_opt == "add":
            return (
                self.We(X_nucl)
                + self.Wproto(X_proto)
                + self.Wpbs(X_pbs)
                + self.Wrt(X_rt)
            )
        elif self.assemb_opt == "stack":
            return torch.cat(
                [self.We(X_nucl), self.Wproto(X_proto), self.Wpbs(X_pbs), self.Wrt(X_rt)],
                dim=-1,
            )

    def _mut_forward(self, X_nucl, X_pbs, X_rt):
        if self.assemb_opt == "add":
            return self.We(X_nucl) + self.Wpbs(X_pbs) + self.Wrt(X_rt)
        elif self.assemb_opt == "stack":
            return torch.cat(
                [self.We(X_nucl), self.Wpbs(X_pbs), self.Wrt(X_rt)],
                dim=-1,
            )

    model_mod.AnnotEmbeder_InitSeq.forward = _init_forward
    model_mod.AnnotEmbeder_MutSeq.forward = _mut_forward
    model_mod._pehub_adapted = True


def _patch_data_preprocess(dp_mod: types.ModuleType) -> None:
    if getattr(dp_mod, "_pehub_adapted", False):
        return

    orig_align = dp_mod.align_wt_mut_seqs_manual

    def _safe_align_wt_mut_seqs_manual(sdf):
        if isinstance(sdf, pd.DataFrame):
            sdf = sdf.iloc[0]
        return orig_align(sdf.copy())

    def _safe_get_startend_pos(str_rpr):
        if hasattr(str_rpr, "iloc"):
            str_rpr = str_rpr.iloc[0]
        str_rpr = str(str_rpr)
        lst = []
        for elm in str_rpr.strip("[]").split(","):
            elm = elm.strip()
            if not elm:
                continue
            lst.append(int(elm))
        return lst

    def _safe_align_seqs(self, df, init_seq_colname, mut_seq_colname):
        for colname in (init_seq_colname, mut_seq_colname):
            df[colname] = df[colname].str.upper()
        tqdm.pandas(desc="aligning sequences")
        try:
            a_df = df.groupby(by=["seq_id"]).progress_apply(
                _safe_align_wt_mut_seqs_manual, include_groups=False
            )
        except TypeError:
            a_df = df.groupby(by=["seq_id"]).progress_apply(
                _safe_align_wt_mut_seqs_manual
            )
        if "seq_id" in getattr(a_df, "columns", []):
            a_df = a_df.reset_index(drop=True)
        else:
            a_df = a_df.reset_index()
        r_df = pd.merge(
            left=df,
            right=a_df[
                [
                    "seq_id",
                    "wide_initial_target_align",
                    "wide_mutated_target_align",
                    "Correction_Length_effective",
                ]
            ],
            how="left",
            on="seq_id",
        )
        return r_df

    def _safe_process_seqs(self, df, init_seq_colname, mut_seq_colname, align_symbol=2):
        tdf = df[self.target_cols].copy()
        tdf = self.align_seqs(tdf, init_seq_colname, mut_seq_colname)
        tdf = self.mark_annotations(tdf)
        max_num_cols = int(
            max(
                tdf[f"{init_seq_colname}_align"].str.len().max(),
                tdf[f"{mut_seq_colname}_align"].str.len().max(),
            )
        )
        tdf = self.add_seq_annotations(tdf, max_num_cols, align_symbol)
        return tdf

    def _safe_process_init_mut_seqs(
        self, df, init_seq_colname, mut_seq_colname, align_symbol=2
    ):
        seqid_colname = "seq_id"
        tdf = df[self.target_cols].copy()
        tdf = self.align_seqs(tdf, init_seq_colname, mut_seq_colname)
        tdf = self.mark_annotations(tdf)
        max_num_cols = int(
            max(
                tdf[f"{init_seq_colname}_align"].str.len().max(),
                tdf[f"{mut_seq_colname}_align"].str.len().max(),
            )
        )
        tdf = self.add_seq_annotations(tdf, max_num_cols, align_symbol)
        proc_init_df, proc_mut_df = self.split_matrices(tdf, max_num_cols)

        tqdm._instances.clear()
        pbar = tqdm(total=4)
        init_df, num_init_cols = self.process_perbase_df(
            tdf, seqid_colname, f"{init_seq_colname}_align"
        )
        pbar.update(1)
        mut_df, num_mut_cols = self.process_perbase_df(
            tdf, seqid_colname, f"{mut_seq_colname}_align"
        )
        pbar.update(2)
        proc_seq_init_df = pd.concat([proc_init_df, init_df], axis=1)
        pbar.update(3)
        proc_seq_mut_df = pd.concat([proc_mut_df, mut_df], axis=1)
        pbar.update(4)
        pbar.close()
        self.validate_df(proc_seq_init_df)
        self.validate_df(proc_seq_mut_df)
        return tdf, proc_seq_init_df, num_init_cols, proc_seq_mut_df, num_mut_cols

    get_char = dp_mod.get_char

    def _safe_process_perbase_df(self, df, seqid_colname, seq_colname):
        pbar = tqdm(total=4)
        baseseq_df = df[seq_colname].apply(get_char)
        num_cols = baseseq_df.shape[1]
        baseseq_df.columns = [f"B{i}" for i in range(0, num_cols)]
        pbar.update(2)

        baseseq_letters_df = baseseq_df.copy()
        baseseq_letters_df.columns = [f"L{i}" for i in range(0, num_cols)]
        baseseq_df.replace(["A", "C", "T", "G", "-", "N"], [0, 1, 2, 3, 4, 5], inplace=True)
        baseseq_df = baseseq_df.fillna(5).astype(np.int64)
        baseseq_letters_df = baseseq_letters_df.fillna("N")
        pbar.update(3)

        base_df = pd.concat(
            [df[[seqid_colname, seq_colname]], baseseq_letters_df, baseseq_df],
            axis=1,
        )
        base_df.reset_index(inplace=True, drop=True)
        pbar.update(4)
        pbar.close()
        return base_df, num_cols

    dp_mod.align_wt_mut_seqs_manual = _safe_align_wt_mut_seqs_manual
    dp_mod.get_startend_pos = _safe_get_startend_pos
    dp_mod.PESeqProcessor.align_seqs = _safe_align_seqs
    dp_mod.PESeqProcessor.process_seqs = _safe_process_seqs
    dp_mod.PESeqProcessor.process_init_mut_seqs = _safe_process_init_mut_seqs
    dp_mod.PESeqProcessor.process_perbase_df = _safe_process_perbase_df
    dp_mod._pehub_adapted = True


def _patch_dataset(dataset_mod: types.ModuleType) -> None:
    if getattr(dataset_mod, "_pehub_adapted", False):
        return

    orig_create_datatensor = dataset_mod.create_datatensor

    def _safe_create_datatensor(
        data_df,
        proc_seq_init_df,
        num_init_cols,
        proc_seq_mut_df,
        num_mut_cols,
        cont_cols,
        window=10,
        y_ref=[],
    ):
        avail_init = min(
            num_init_cols - 1,
            _max_indexed_col(proc_seq_init_df, "B"),
            _max_indexed_col(proc_seq_init_df, "PBS"),
            _max_indexed_col(proc_seq_init_df, "Protos"),
            _max_indexed_col(proc_seq_init_df, "RT_init"),
        )
        eff_init_cols = (avail_init + 1) if avail_init >= 0 else num_init_cols

        avail_mut = min(
            num_mut_cols - 1,
            _max_indexed_col(proc_seq_mut_df, "B"),
            _max_indexed_col(proc_seq_mut_df, "PBS"),
            _max_indexed_col(proc_seq_mut_df, "RT_mut"),
        )
        eff_mut_cols = (avail_mut + 1) if avail_mut >= 0 else num_mut_cols

        return orig_create_datatensor(
            data_df,
            proc_seq_init_df,
            eff_init_cols,
            proc_seq_mut_df,
            eff_mut_cols,
            cont_cols,
            window=window,
            y_ref=y_ref,
        )

    dataset_mod._max_indexed_col = _max_indexed_col
    dataset_mod.create_datatensor = _safe_create_datatensor
    dataset_mod._pehub_adapted = True


def _patch_predict_outcomedistrib(
    pred_mod: types.ModuleType,
    dataset_mod: types.ModuleType,
) -> None:
    if getattr(pred_mod, "_pehub_adapted", False):
        return

    pred_mod.create_datatensor = dataset_mod.create_datatensor
    pred_mod._batch_seq_ids_to_list = _batch_seq_ids_to_list

    MaskGenerator = pred_mod.MaskGenerator
    MLPDecoder = pred_mod.MLPDecoder
    build_predictions_df = pred_mod.build_predictions_df

    def _safe_run_prediction(self, models, dloader, y_ref=[]):
        device = self.device
        fdtype = self.fdtype
        mask_gen = MaskGenerator()
        requires_grad = False
        pred_score = []
        num_loaders = len(dloader.dataloaders)

        if dloader.dataloaders[0].dataset.y_score is not None:
            ref_score = []
        else:
            ref_score = None

        assert (
            len(y_ref) > 0 and len(y_ref) <= 3
        ), "# of target outcomes should be > 0 and not exceed 3!"

        seqs_ids_lst = []
        init_annot_embed = models[0][0]
        mut_annot_embed = models[1][0]
        init_encoder = models[2][0]
        mut_encoder = models[3][0]
        datasets_name_lst = dloader.datasetnames
        offset_indx = 4

        if len(models) < 4 + len(datasets_name_lst) * 4 + len(datasets_name_lst) + len(
            datasets_name_lst
        ):
            one_seqlevelembedder_flag = True
        else:
            one_seqlevelembedder_flag = False

        dataset_ids_lst = []
        for _i_batch, samples_batch_lst in tqdm(enumerate(dloader)):
            for i_data, samples_batch in enumerate(samples_batch_lst):
                (
                    X_init_nucl,
                    X_init_proto,
                    X_init_pbs,
                    X_init_rt,
                    X_mut_nucl,
                    X_mut_pbs,
                    X_mut_rt,
                    x_init_len,
                    x_mut_len,
                    seqlevel_feat,
                    y_val,
                    _b_seqs_indx,
                    b_seqs_id,
                ) = samples_batch

                X_init_nucl = X_init_nucl.to(device)
                X_init_proto = X_init_proto.to(device)
                X_init_pbs = X_init_pbs.to(device)
                X_init_rt = X_init_rt.to(device)
                X_mut_nucl = X_mut_nucl.to(device)
                X_mut_pbs = X_mut_pbs.to(device)
                X_mut_rt = X_mut_rt.to(device)
                seqlevel_feat = seqlevel_feat.type(fdtype).to(device)

                with torch.set_grad_enabled(False):
                    X_init_batch = init_annot_embed(
                        X_init_nucl, X_init_proto, X_init_pbs, X_init_rt
                    )
                    X_mut_batch = mut_annot_embed(X_mut_nucl, X_mut_pbs, X_mut_rt)
                    x_init_m = mask_gen.create_content_mask(
                        (X_init_batch.shape[0], X_init_batch.shape[1]), x_init_len
                    )
                    x_mut_m = mask_gen.create_content_mask(
                        (X_mut_batch.shape[0], X_mut_batch.shape[1]), x_mut_len
                    )
                    __, z_init = init_encoder.forward_complete(
                        X_init_batch, x_init_len, requires_grad=requires_grad
                    )
                    __, z_mut = mut_encoder.forward_complete(
                        X_mut_batch, x_mut_len, requires_grad=requires_grad
                    )

                    max_seg_len = z_init.shape[1]
                    init_mask = x_init_m[:, :max_seg_len].to(device)
                    local_featemb_init_attn, __ = models[
                        offset_indx + (i_data * offset_indx) + 0
                    ]
                    global_featemb_init_attn, __ = models[
                        offset_indx + (i_data * offset_indx) + 1
                    ]
                    local_featemb_mut_attn, __ = models[
                        offset_indx + (i_data * offset_indx) + 2
                    ]
                    global_featemb_mut_attn, __ = models[
                        offset_indx + (i_data * offset_indx) + 3
                    ]

                    s_init_global, __ = global_featemb_init_attn(z_init, mask=init_mask)
                    s_init_local, __ = local_featemb_init_attn(
                        z_init, mask=X_init_rt[:, :max_seg_len]
                    )

                    max_seg_len = z_mut.shape[1]
                    mut_mask = x_mut_m[:, :max_seg_len].to(device)
                    s_mut_global, __ = global_featemb_mut_attn(z_mut, mask=mut_mask)
                    s_mut_local, __ = local_featemb_mut_attn(
                        z_mut, mask=X_mut_rt[:, :max_seg_len]
                    )

                    if one_seqlevelembedder_flag:
                        seqlevel_model_indx = 0
                        decoder_offset = 1
                    else:
                        seqlevel_model_indx = i_data
                        decoder_offset = num_loaders
                    seqlevel_featembeder, __ = models[
                        offset_indx + (num_loaders * 4) + seqlevel_model_indx
                    ]
                    seqfeat = seqlevel_featembeder(seqlevel_feat)

                    decoder, __ = models[
                        offset_indx + (num_loaders * 4) + decoder_offset + i_data
                    ]
                    mlp_dec_flag = isinstance(decoder, MLPDecoder)
                    y_hat_logit = decoder(
                        torch.cat(
                            [s_init_global, s_init_local, s_mut_global, s_mut_local, seqfeat],
                            dim=-1,
                        )
                    )

                    num_outcomes = decoder.W_mu.out_features
                    if mlp_dec_flag:
                        if ref_score is not None:
                            y_batch = y_val.type(fdtype) * 100.0
                            ref_score.extend(y_batch[:, :num_outcomes].tolist())
                        pred_score.extend((torch.exp(y_hat_logit) - 1).tolist())
                    else:
                        if ref_score is not None:
                            y_batch = y_val.type(fdtype)
                            ref_score.extend(y_batch[:, :num_outcomes].tolist())
                        pred_score.extend(torch.exp(y_hat_logit).tolist())

                    batch_seq_ids = _batch_seq_ids_to_list(b_seqs_id)
                    seqs_ids_lst.extend(batch_seq_ids)
                    dataset_ids_lst.extend(
                        [datasets_name_lst[i_data]] * len(batch_seq_ids)
                    )

        return build_predictions_df(
            seqs_ids_lst,
            ref_score,
            pred_score,
            y_ref,
            dset_names=dataset_ids_lst,
        )

    pred_mod.PRIEML_Model._run_prediction = _safe_run_prediction
    pred_mod._pehub_adapted = True


@lru_cache(maxsize=1)
def load_upstream_pridict2() -> dict[str, types.ModuleType]:
    """Load and adapt upstream PRIDICT2 modules from ``vendor/models/pridict2``."""
    root = pridict2_vendor_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    model_mod = importlib.import_module("pridict.pridictv2.model")
    data_preprocess_mod = importlib.import_module("pridict.pridictv2.data_preprocess")
    dataset_mod = importlib.import_module("pridict.pridictv2.dataset")
    loss_mod = importlib.import_module("pridict.pridictv2.loss")
    utilities_mod = importlib.import_module("pridict.pridictv2.utilities")
    rnn_mod = importlib.import_module("pridict.rnn.rnn")
    pred_mod = importlib.import_module("pridict.pridictv2.predict_outcomedistrib")
    workflow_mod = importlib.import_module("pridict.pridictv2.run_workflow")

    _patch_model(model_mod)
    _patch_data_preprocess(data_preprocess_mod)
    _patch_dataset(dataset_mod)
    _patch_predict_outcomedistrib(pred_mod, dataset_mod)

    return {
        "model": model_mod,
        "data_preprocess": data_preprocess_mod,
        "dataset": dataset_mod,
        "loss": loss_mod,
        "utilities": utilities_mod,
        "rnn": rnn_mod,
        "predict_outcomedistrib": pred_mod,
        "run_workflow": workflow_mod,
    }
