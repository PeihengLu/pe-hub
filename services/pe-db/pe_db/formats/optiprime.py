"""Standardized → OptiPrime converters."""
from __future__ import annotations

import logging
import sys
from typing import Any, Mapping, Optional

import pandas as pd

from pe_common.plugins import load_module_from_file, vendor_plugins_root
from pe_common.sequence_utils import normalize_target_dna, remove_padding, sanitize_dna_sequence

from ..catalog.studies import resolve_assay_context
from .common import (
    ProgressCallback,
    _col_as_series,
    _label_series,
    _report_progress_milestone,
    _safe_int_series,
)

# OptiPrime's coordinate frame: full_unedited/edited start 4 bp upstream of the
# 20 bp protospacer (Hsu DESIGN_PE / README).
PS20_OFFSET = 4
POST_HOM_END = 4
logger = logging.getLogger(__name__)

_TRANSLATIONS_MODULE = "pe_db_plugin_optiprime_translations"

# PE-Hub canonical per-row override columns honored if present on input df.
_ROW_CONTEXT_FIELDS = (
    "study",
    "dataset",
    "cell_line",
    "pe_system",
    "scaffold_name",
    "cas9_variant",
    "pam_variant",
    "peg_motif",
    "harvest_time_hours",
    "linker",
)


def _load_optiprime_translations():
    mod = sys.modules.get(_TRANSLATIONS_MODULE)
    if mod is not None:
        return mod
    return load_module_from_file(
        _TRANSLATIONS_MODULE,
        vendor_plugins_root() / "optiprime" / "translations.py",
    )


def _norm_key(value: Optional[str]) -> str:
    return str(value or "").strip().lower().replace("-", "_")


def _resolve_optiprime_assay(
    *,
    study: Optional[str],
    dataset: Optional[str],
    cell_line: Optional[str],
    pe_system: Optional[str],
    assay_context: Optional[Mapping[str, Any]] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build PE-Hub canonical context and translate to OptiPrime vendor fields."""
    translations = _load_optiprime_translations()
    ctx_in = dict(assay_context) if assay_context else {}

    eff_study = ctx_in.get("study") if ctx_in.get("study") is not None else study
    eff_dataset = ctx_in.get("dataset") if ctx_in.get("dataset") is not None else dataset
    eff_cell = ctx_in.get("cell_line") if ctx_in.get("cell_line") is not None else cell_line
    eff_pe = ctx_in.get("pe_system") if ctx_in.get("pe_system") is not None else pe_system

    canonical = resolve_assay_context(
        eff_study,
        eff_dataset,
        eff_cell,
        eff_pe,
        scaffold_name=ctx_in.get("scaffold_name"),
    )
    for key, value in ctx_in.items():
        if value is not None:
            canonical[key] = value

    return canonical, translations.translate_assay_context(canonical)


def _ps20_aligned_targets(
    wt: str, mut: str, protospacer_l: int, rtt_r: int,
) -> tuple[str, str]:
    """Crop/pad so index 0 is 4 bp upstream of the protospacer.

    When the standardized window lacks upstream bases (Lib-MMR ``ps-pam-edit``
    starts at the spacer), left-pad with ``A`` — not ``N``, because
    ``remove_padding`` strips ``N`` and OptiPrime's alphabet is ACGT only.
    """
    # Standardized WT/mut share aligned coordinates. Slice at the RTT end
    # before removing indel pads, then retain four real downstream bases.
    # DESIGN_PE uses edited_seq[:25 + rtt_len] and the corresponding WT
    # endpoint. Whole standardized windows change HomLen and HomEndOneHot.
    wt = remove_padding(wt[:rtt_r]) + remove_padding(wt[rtt_r:])[:POST_HOM_END]
    mut = remove_padding(mut[:rtt_r]) + remove_padding(mut[rtt_r:])[:POST_HOM_END]
    pl = int(protospacer_l)
    missing = PS20_OFFSET - pl
    if missing > 0:
        pad = "A" * missing
        return pad + remove_padding(wt), pad + remove_padding(mut)
    start = pl - PS20_OFFSET
    return remove_padding(wt[start:]), remove_padding(mut[start:])


def _make_optiprime_spacer(
    full_unedited: str,
    protospacer: str,
    *,
    design: bool = False,
) -> str:
    """Build spacer DNA using Hsu G21 / GN19 rules (lowercase g = mismatch).

    Library eval keeps deposited 21-nt 5G (``g`` + 20) when the target has no
    genomic G. DESIGN_PE ``make_spacer`` uses GN19 (``g`` + 19) in that case.
    """
    if not protospacer:
        return ""
    if protospacer[0] == "G":
        return protospacer
    if len(full_unedited) >= PS20_OFFSET and full_unedited[PS20_OFFSET - 1] == "G":
        return full_unedited[PS20_OFFSET - 1 : PS20_OFFSET + 20]
    if design and len(protospacer) >= 2:
        return "g" + protospacer[1:]
    return "g" + protospacer


def standardized_to_optiprime_dataframe(
    df: pd.DataFrame,
    *,
    progress_callback: Optional[ProgressCallback] = None,
    study: Optional[str] = None,
    dataset: Optional[str] = None,
    cell_line: Optional[str] = None,
    pe_system: Optional[str] = None,
    assay_context: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    """Convert standardized schema into OptiPrime-compatible dataframe.

    OptiPrime (Hsu et al. 2026) requires columns: spacer, rtt, pbs,
    full_unedited, full_edited, scaffold_name, motif, cas9_type, pe_type,
    cas9_pam, time, edited_frac, indel_frac, weight, group.

    ``assay_context`` (and optional per-row columns on ``df``) use PE-Hub
    canonical naming (``scaffold_name``, ``cas9_variant``, ``pam_variant``,
    ``peg_motif``, ``pe_system``, ``cell_line``, ``harvest_time_hours``,
    ``linker``) and are translated at this boundary via
    ``vendor/plugins/optiprime/translations.py``.
    """
    from Bio.Seq import Seq as _Seq

    wt_series = _col_as_series(df, "wt_sequence", "").astype(str).map(normalize_target_dna)
    mut_series = _col_as_series(df, "mut_sequence", "").astype(str).map(normalize_target_dna)
    prot_l = _safe_int_series(_col_as_series(df, "protospacer_location_l", 0))
    prot_r = _safe_int_series(_col_as_series(df, "protospacer_location_r", 0))
    pbs_l = _safe_int_series(_col_as_series(df, "pbs_location_l", 0))
    pbs_r = _safe_int_series(_col_as_series(df, "pbs_location_r", 0))
    rtt_l = _safe_int_series(_col_as_series(df, "rtt_location_l", 0))
    rtt_r = _safe_int_series(_col_as_series(df, "rtt_location_r", 0))

    efficiency = _label_series(_col_as_series(df, "editing_efficiency", 0.0)).to_numpy()
    effective_study = (
        assay_context.get("study")
        if assay_context and assay_context.get("study") is not None
        else study
    )
    # Hsu's Lib-MMR/Lib-CV labels and ODE outputs are fractions. These source
    # studies store percentage points in the standardized catalog. Use source
    # provenance rather than max(label), which fails on low-efficiency subsets.
    if _norm_key(effective_study) in {
        "deeppe",
        "deepprime",
        "pridict1",
        "pridict2",
        "anzalone",
        "minsepie",
        "fei",
    }:
        efficiency = efficiency / 100.0
    base_canonical, base_assay = _resolve_optiprime_assay(
        study=study,
        dataset=dataset,
        cell_line=cell_line,
        pe_system=pe_system,
        assay_context=assay_context,
    )
    row_override_cols = [col for col in _ROW_CONTEXT_FIELDS if col in df.columns]
    translations = _load_optiprime_translations() if row_override_cols else None

    records: list[dict[str, Any]] = []
    incomplete_context = 0
    total = len(df)
    last_milestone = [-1]
    for i in range(total):
        wt = str(wt_series.iloc[i])
        mut = str(mut_series.iloc[i])
        pl = int(prot_l.iloc[i])
        pr = int(prot_r.iloc[i])
        bl = int(pbs_l.iloc[i])
        br = int(pbs_r.iloc[i])
        rl = int(rtt_l.iloc[i])
        rr = int(rtt_r.iloc[i])

        protospacer = sanitize_dna_sequence(wt[pl:pr], drop=True)
        # PRIDICT can report a 19-nt spacer (or a genomic 21-nt G spacer).
        # The PAM-proximal end, not the reported spacer start, anchors PS20.
        ps20_l = len(remove_padding(wt[:pr])) - 20
        if ps20_l < PS20_OFFSET or any(
            len(remove_padding(seq[rr:])) < POST_HOM_END for seq in (wt, mut)
        ):
            incomplete_context += 1
        full_u, full_e = _ps20_aligned_targets(wt, mut, ps20_l, rr)
        # Large deletions/short RTTs can make the modeled WT shorter than 30.
        # Rule Set 3 still needs the original genomic 30-mer around the PAM.
        context_u, _ = _ps20_aligned_targets(wt, mut, ps20_l, len(wt))
        spacer_dna = _make_optiprime_spacer(
            full_u, protospacer, design=not _norm_key(effective_study)
        )

        pbs_dna = str(_Seq(sanitize_dna_sequence(wt[bl:br], drop=True)).reverse_complement())
        rtt_dna = str(_Seq(sanitize_dna_sequence(mut[rl:rr], drop=True)).reverse_complement())

        # Keep lowercase 'g' (Plus1GMisMatch); format_pe_df also maps T→U.
        if spacer_dna:
            head, tail = spacer_dna[0], spacer_dna[1:].upper().replace("T", "U")
            spacer_rna = ("g" if head == "g" else head.upper().replace("T", "U")) + tail
        else:
            spacer_rna = ""
        pbs_rna = pbs_dna.replace("T", "U")
        rtt_rna = rtt_dna.replace("T", "U")

        if row_override_cols and translations is not None:
            row_canonical = dict(base_canonical)
            has_override = False
            for col in row_override_cols:
                val = df[col].iloc[i]
                if pd.notna(val) and val != "":
                    row_canonical[col] = val
                    has_override = True
            assay = (
                translations.translate_assay_context(row_canonical)
                if has_override
                else base_assay
            )
        else:
            assay = base_assay

        record: dict[str, Any] = {
            "spacer": spacer_rna,
            "rtt": rtt_rna,
            "pbs": pbs_rna,
            "full_unedited": full_u,
            "full_edited": full_e,
            "proto30": context_u[:30],
            "scaffold_name": assay["scaffold_name"],
            "motif": assay["motif"],
            "cas9_type": assay["cas9_type"],
            "cas9_pam": assay["cas9_pam"],
            "pe_type": assay["pe_type"],
            "time": float(assay["time"]),
            "group": assay["group"],
            "edited_frac": float(efficiency[i]),
            "indel_frac": 0.0,
            "weight": 1.0,
            "Efficiency": float(efficiency[i]),
        }
        if "linker" in assay:
            record["linker"] = assay["linker"]
        records.append(record)
        _report_progress_milestone(
            progress_callback,
            phase="Converting OptiPrime features",
            done=i + 1,
            total=total,
            last_milestone=last_milestone,
        )

    if incomplete_context:
        logger.warning(
            "OptiPrime: %d/%d rows lack the full four-base upstream/downstream "
            "context. Missing upstream bases use A-padding; downstream context "
            "uses available bases only. These inputs are approximations.",
            incomplete_context, total,
        )
    return pd.DataFrame(records, index=df.index)
