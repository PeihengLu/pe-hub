"""PE-core schema projections: ``std`` and ``std-genomic-enhanced``.

``std`` is the edit and pegRNA table. ``std-genomic-enhanced`` adds genomic
coordinates. A stored ``spacer`` is kept even when it differs from the
protospacer slice. A known mismatch is not filled by slicing the target.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from pe_common.sequence_utils import reverse_complement

from ..formats.common import is_standardized_dataframe
from .schema import (
    _attach_endo_coordinate_columns,
    endo_standard_columns,
    pegrna_design_columns,
    standard_pe_data_columns,
)

SCHEMA_FORMATS = frozenset({"std", "std-genomic-enhanced"})

_SCHEMA_COLUMNS: dict[str, tuple[str, ...]] = {
    "std": tuple(standard_pe_data_columns) + tuple(pegrna_design_columns),
    "std-genomic-enhanced": (
        tuple(standard_pe_data_columns)
        + tuple(pegrna_design_columns)
        + tuple(endo_standard_columns)
    ),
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
    return _as_dna(seq)[int(left) : int(right)].replace("N", "")


def spacer_may_copy_protospacer(
    study: Optional[str] = None,
    dataset: Optional[str] = None,
) -> bool:
    """False when a missing spacer must stay empty rather than copy the target."""
    if not study or not dataset:
        return True
    from ..catalog.studies import get_dataset_record

    record = get_dataset_record(study, dataset)
    if record is not None and record.edit_scope == "off_target":
        return False
    return True


def _stored_spacer_series(df: pd.DataFrame) -> list[str]:
    if "spacer" in df.columns:
        return [_as_dna(value) for value in df["spacer"].tolist()]
    if "spacer_rna" in df.columns:
        return [_as_dna(value) for value in df["spacer_rna"].tolist()]
    return [""] * len(df)


def materialize_pegrna_design_columns(
    df: pd.DataFrame,
    *,
    scaffold_sequence: Optional[str] = None,
    study: Optional[str] = None,
    dataset: Optional[str] = None,
    cell_line: Optional[str] = None,
    pe_system: Optional[str] = None,
    fill_spacer_from_target: Optional[bool] = None,
) -> pd.DataFrame:
    """Fill pegRNA design columns. A non-empty stored value is kept.

    Spacer, RTT, and PBS are DNA alphabet, 5' to 3' as the pegRNA is written.
    RTT is the reverse complement of
    ``mut_sequence[rtt_location_l:rtt_location_r]`` unless a stored RTT exists.
    PBS is the reverse complement of
    ``wt_sequence[pbs_location_l:pbs_location_r]`` unless a stored PBS exists.
    When ``spacer`` is empty, it is the protospacer slice only if
    ``fill_spacer_from_target`` is true.
    """
    if not is_standardized_dataframe(df):
        raise ValueError("pegRNA columns require a standardized PE-core frame")

    if fill_spacer_from_target is None:
        fill_spacer_from_target = spacer_may_copy_protospacer(study, dataset)
    scaffold_sequence = _resolve_scaffold_sequence(
        scaffold_sequence=scaffold_sequence,
        study=study,
        dataset=dataset,
        cell_line=cell_line,
        pe_system=pe_system,
    )

    out = df.copy()
    genomic = [
        _slice_dna(seq, left, right)
        for seq, left, right in zip(
            out["wt_sequence"].tolist(),
            out["protospacer_location_l"].tolist(),
            out["protospacer_location_r"].tolist(),
        )
    ]
    stored_spacer = _stored_spacer_series(out)
    spacer_already_stored = "spacer" in df.columns or "spacer_rna" in df.columns
    if spacer_already_stored:
        # A stored empty spacer is a known unrecovered mismatch, not a cue to
        # copy the target. Merged exports re-project after the per-sheet fill.
        spacer = stored_spacer
    elif fill_spacer_from_target:
        spacer = genomic
    else:
        spacer = [""] * len(out)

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

    out["spacer"] = pd.Series(spacer, index=out.index, dtype="string")
    out["scaffold"] = pd.Series(scaffold, index=out.index, dtype="string")
    out["rtt"] = pd.Series(rtt, index=out.index, dtype="string")
    out["pbs"] = pd.Series(pbs, index=out.index, dtype="string")
    for column in ("mismatch", "design_id", "locus_id"):
        if column in out.columns:
            values = [_as_text(value) for value in out[column].tolist()]
        else:
            values = [""] * len(out)
        out[column] = pd.Series(values, index=out.index, dtype="string")
    if "spacer_rna" in out.columns:
        out = out.drop(columns=["spacer_rna"])
    return out


def _resolve_scaffold_sequence(
    *,
    scaffold_sequence: Optional[str],
    study: Optional[str],
    dataset: Optional[str],
    cell_line: Optional[str],
    pe_system: Optional[str],
) -> Optional[str]:
    if scaffold_sequence:
        return scaffold_sequence
    if not (study and dataset and cell_line and pe_system):
        return None
    if study.strip().lower() == "merged":
        return None
    from ..catalog.datasheets import scaffold_sequence_for_datasheet

    return scaffold_sequence_for_datasheet(study, dataset, cell_line, pe_system)


def _project_partial_frame(df: pd.DataFrame, format_name: str) -> pd.DataFrame:
    """Keep filter-only columns. ``std`` drops genomic coordinates."""
    out = df.copy()
    if format_name == "std":
        drop = [column for column in out.columns if str(column).startswith("endo_")]
        if drop:
            out = out.drop(columns=drop)
        return out
    return _attach_endo_coordinate_columns(out)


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
    """Return one of the two PE-core schemas. Other columns are dropped."""
    key = format_name.strip().lower()
    if key not in _SCHEMA_COLUMNS:
        raise ValueError(
            f"Unsupported PE-core schema: {format_name}. "
            f"Supported: {sorted(_SCHEMA_COLUMNS)}"
        )
    if not is_standardized_dataframe(df):
        return _project_partial_frame(df, key)

    frame = df
    if key == "std-genomic-enhanced":
        frame = _attach_endo_coordinate_columns(df)
    scaffold_sequence = _resolve_scaffold_sequence(
        scaffold_sequence=scaffold_sequence,
        study=study,
        dataset=dataset,
        cell_line=cell_line,
        pe_system=pe_system,
    )
    frame = materialize_pegrna_design_columns(
        frame,
        scaffold_sequence=scaffold_sequence,
        study=study,
        dataset=dataset,
        cell_line=cell_line,
        pe_system=pe_system,
    )
    columns = [column for column in _SCHEMA_COLUMNS[key] if column in frame.columns]
    return frame.loc[:, columns].copy()
