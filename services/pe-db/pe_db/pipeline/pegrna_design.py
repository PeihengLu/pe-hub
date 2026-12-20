"""PE-core schema projections: target window, genomic coordinates, pegRNA design.

``std`` is the target window and edit geometry only. The pegRNA spacer is the
protospacer slice. ``genomic`` adds the endogenous locus columns. ``pegrna``
adds the pegRNA as designed (spacer, scaffold, RTT, PBS). A stored ``spacer_rna``
is kept even when it differs from that slice.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from pe_common.sequence_utils import reverse_complement

from ..formats.common import is_standardized_dataframe
from .schema import (
    endo_standard_columns,
    pegrna_design_columns,
    standard_pe_data_columns,
    _attach_endo_coordinate_columns,
)

SCHEMA_FORMATS = frozenset({"std", "genomic", "pegrna"})

_SCHEMA_COLUMNS: dict[str, tuple[str, ...]] = {
    "std": tuple(standard_pe_data_columns),
    "genomic": tuple(standard_pe_data_columns) + tuple(endo_standard_columns),
    "pegrna": tuple(standard_pe_data_columns) + tuple(pegrna_design_columns),
}


def is_schema_format(name: str) -> bool:
    return name.strip().lower() in SCHEMA_FORMATS


def _as_dna(value: object) -> str:
    """DNA alphabet, or ``""`` when the cell is missing."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if not text or text.lower() in {"nan", "<na>", "none"}:
        return ""
    return text.upper().replace("U", "T")


def _as_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if text.lower() in {"nan", "<na>", "none"}:
        return ""
    return text


def _slice_dna(seq: object, left: object, right: object) -> str:
    """Half-open slice with alignment pads removed."""
    chunk = _as_dna(seq)[int(left) : int(right)].replace("N", "")
    return chunk


def materialize_pegrna_design_columns(
    df: pd.DataFrame,
    *,
    scaffold_sequence: Optional[str] = None,
) -> pd.DataFrame:
    """Fill pegRNA design columns. A non-empty stored value is kept.

    Spacer, RTT, and PBS are DNA alphabet. RTT is the reverse complement of
    ``mut_sequence[rtt_location_l:rtt_location_r]``. PBS is the reverse
    complement of ``wt_sequence[pbs_location_l:pbs_location_r]``. When
    ``spacer_rna`` is empty, it is the protospacer slice.
    """
    if not is_standardized_dataframe(df):
        raise ValueError("pegrna format requires a standardized PE-core frame")

    out = df.copy()
    genomic = [
        _slice_dna(seq, left, right)
        for seq, left, right in zip(
            out["wt_sequence"].tolist(),
            out["protospacer_location_l"].tolist(),
            out["protospacer_location_r"].tolist(),
        )
    ]
    if "spacer_rna" in out.columns:
        explicit = [_as_dna(value) for value in out["spacer_rna"].tolist()]
        spacer = [stored or sliced for stored, sliced in zip(explicit, genomic)]
    else:
        spacer = genomic

    if "rtt" in out.columns:
        stored_rtt = [_as_dna(value) for value in out["rtt"].tolist()]
    else:
        stored_rtt = [""] * len(out)
    derived_rtt = [
        reverse_complement(_slice_dna(seq, left, right), mode="dna_to_dna")
        for seq, left, right in zip(
            out["mut_sequence"].tolist(),
            out["rtt_location_l"].tolist(),
            out["rtt_location_r"].tolist(),
        )
    ]
    rtt = [stored or sliced for stored, sliced in zip(stored_rtt, derived_rtt)]

    if "pbs" in out.columns:
        stored_pbs = [_as_dna(value) for value in out["pbs"].tolist()]
    else:
        stored_pbs = [""] * len(out)
    derived_pbs = [
        reverse_complement(_slice_dna(seq, left, right), mode="dna_to_dna")
        for seq, left, right in zip(
            out["wt_sequence"].tolist(),
            out["pbs_location_l"].tolist(),
            out["pbs_location_r"].tolist(),
        )
    ]
    pbs = [stored or sliced for stored, sliced in zip(stored_pbs, derived_pbs)]

    fallback_scaffold = _as_dna(scaffold_sequence) if scaffold_sequence else ""
    if "scaffold" in out.columns:
        stored_scaffold = [_as_dna(value) for value in out["scaffold"].tolist()]
        scaffold = [stored or fallback_scaffold for stored in stored_scaffold]
    else:
        scaffold = [fallback_scaffold] * len(out)

    out["spacer_rna"] = pd.Series(spacer, index=out.index, dtype="string")
    out["scaffold"] = pd.Series(scaffold, index=out.index, dtype="string")
    out["rtt"] = pd.Series(rtt, index=out.index, dtype="string")
    out["pbs"] = pd.Series(pbs, index=out.index, dtype="string")
    for column in ("mismatch", "design_id", "locus_id"):
        if column in out.columns:
            values = [_as_text(value) for value in out[column].tolist()]
        else:
            values = [""] * len(out)
        out[column] = pd.Series(values, index=out.index, dtype="string")
    return out


def project_pe_core_format(
    df: pd.DataFrame,
    format_name: str,
    *,
    scaffold_sequence: Optional[str] = None,
    study: Optional[str] = None,
    dataset: Optional[str] = None,
    cell_line: Optional[str] = None,
    pe_system: Optional[str] = None,
) -> pd.DataFrame:
    """Return one of the three PE-core schemas. Other columns are dropped."""
    key = format_name.strip().lower()
    if key not in _SCHEMA_COLUMNS:
        raise ValueError(
            f"Unsupported PE-core schema: {format_name}. "
            f"Supported: {sorted(_SCHEMA_COLUMNS)}"
        )
    frame = df
    if key == "genomic":
        frame = _attach_endo_coordinate_columns(df)
    elif key == "pegrna":
        if not scaffold_sequence and study and dataset and cell_line and pe_system:
            if study.strip().lower() != "merged":
                from ..catalog.datasheets import scaffold_sequence_for_datasheet

                scaffold_sequence = scaffold_sequence_for_datasheet(
                    study, dataset, cell_line, pe_system
                )
        frame = materialize_pegrna_design_columns(
            df, scaffold_sequence=scaffold_sequence
        )
    columns = [column for column in _SCHEMA_COLUMNS[key] if column in frame.columns]
    return frame.loc[:, columns].copy()
