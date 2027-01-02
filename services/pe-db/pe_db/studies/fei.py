"""Fei et al. 2025 Fig. 2b PE2 mpegRNA endogenous verification."""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from pe_common.constants import DATA_ROOT

from ..catalog.records import DatasheetScaffoldAssignment
from ..catalog.scaffolds import SCAFFOLD_CONVENTIONAL, SCAFFOLD_ID_CONVENTIONAL
from ..pipeline.endo import expand_endogenous_frame, load_loci_json
from ..pipeline.names import _normalize_name
from ..pipeline.pegrna_design import _as_dna, materialize_pegrna_design_columns
from ..pipeline.registry import StudyPipeline, register_study
from ..pipeline.schema import _attach_endo_coordinate_columns
from .deeppe import _prepare_deeppe_export_df
from .deepprime import _standardize_deepprime_ontarget

logger = logging.getLogger(__name__)

_TIDY_TABLE = DATA_ROOT / "raw" / "fei" / "fei_pe2_fig2b.csv"
_GENOMIC_LOCI = DATA_ROOT / "raw" / "fei" / "fei_genomic_loci.json"

_WIDE_COL = (
    "Wide target sequence (Total 74 bps = 4 bp neighboring sequence + 20 bp "
    "protospacer + 3 bp NGG PAM+ 47 bp neighboring sequence)"
)
_GUIDE_COL = "Guide sequence ((G/g)N19)"
_EXT_COL = "3' extension sequence of pegRNA"
_PBS_COL = "PBS length (nt)"
_RTT_COL = "RT template length (nt)"

_ENDO_CONTEXT_BP = 200
_ENDO_SPACER_OFFSET = 90


def _to_deepprime_wide_row(row: pd.Series) -> dict[str, object]:
    """Build a DeepPrime 74 bp export row from the curated Fei tidy table.

    The wide target is genomic DNA. The Guide column is the deposited RNA spacer
    (mismatched for mpegRNA) so the export preserves the experimental guide.
    """
    return {
        _WIDE_COL: str(row["wide_target_74"]).upper(),
        _GUIDE_COL: str(row["spacer_rna"]).upper().replace("U", "T"),
        _EXT_COL: str(row["extension"]).upper().replace("U", "T"),
        _PBS_COL: int(row["PBS_length"]),
        _RTT_COL: int(row["RTS_length"]),
        "editing_efficiency": float(row["editing_efficiency"]),
        "indel_rate": float(row["indel_rate"]) if pd.notna(row.get("indel_rate")) else pd.NA,
        "design_id": str(row["design_id"]),
        "locus_id": str(row["locus_id"]),
        "edit_label": str(row["edit_label"]),
        "mismatch": str(row["mismatch"]),
        "spacer_rna": str(row["spacer_rna"]).upper().replace("U", "T"),
        "spacer_genomic": str(row["spacer_genomic"]).upper().replace("U", "T"),
        "PBS_seq": str(row["PBS_seq"]).upper().replace("U", "T") if pd.notna(row.get("PBS_seq")) else pd.NA,
        "RTS_seq": str(row["RTS_seq"]).upper().replace("U", "T") if pd.notna(row.get("RTS_seq")) else pd.NA,
        "chrom": row.get("chrom"),
        "strand": row.get("strand"),
        "spacer_start_0": row.get("spacer_start_0"),
    }


def _export_fei_pe2_endogenous_datasheets() -> None:
    """Export Fei Fig. 2b PE2 sheet in DeepPrime 74 bp wide-target columns."""
    if not _TIDY_TABLE.exists():
        raise FileNotFoundError(
            f"Fei tidy table missing: {_TIDY_TABLE} "
            "(run datasets/dataprep/build_fei_pe2_fig2b.py)"
        )
    designs = pd.read_csv(_TIDY_TABLE)
    rows = [_to_deepprime_wide_row(row) for _, row in designs.iterrows()]
    export_df = pd.DataFrame(rows)
    cell_line = _normalize_name("HEK293T")
    pe_system = _normalize_name("PE2")
    output_path = (
        DATA_ROOT
        / "exported"
        / "fei"
        / "fei-pe2-endo"
        / f"{cell_line}-{pe_system}.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_df.to_csv(output_path, index=False)
    logger.info("Saved Fei datasheet: %s (%s rows)", output_path, len(export_df))


def _fei_design_metadata(data: pd.DataFrame) -> pd.DataFrame:
    """Design columns that survive DeepPE prepare, in the rows prepare keeps.

    ``_prepare_deeppe_export_df`` drops unlabeled efficiency rows and rebuilds
    a frame without the experimental spacer. This table is aligned to the rows
    that remain, in the same order. Datasheet ``spacer_rna`` is mapped onto
    ``spacer``.
    """
    required = ("spacer_rna", "mismatch", "design_id", "locus_id", "editing_efficiency")
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Fei export missing design columns: {missing}")
    efficiency = pd.to_numeric(data["editing_efficiency"], errors="coerce")
    kept = data.loc[efficiency.notna()]
    spacer = [_as_dna(value) for value in kept["spacer_rna"].tolist()]
    if any(not value for value in spacer):
        raise ValueError("Fei export has an empty spacer_rna")
    rtt = (
        [_as_dna(value) for value in kept["RTS_seq"].tolist()]
        if "RTS_seq" in kept.columns
        else [""] * len(kept)
    )
    pbs = (
        [_as_dna(value) for value in kept["PBS_seq"].tolist()]
        if "PBS_seq" in kept.columns
        else [""] * len(kept)
    )
    return pd.DataFrame(
        {
            "spacer": spacer,
            "rtt": rtt,
            "pbs": pbs,
            "mismatch": [str(value).strip() for value in kept["mismatch"].tolist()],
            "design_id": [str(value).strip() for value in kept["design_id"].tolist()],
            "locus_id": [str(value).strip() for value in kept["locus_id"].tolist()],
        }
    )


def _bind_fei_design_columns(output_df: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Write the experimental spacer beside the genomic protospacer."""
    if len(output_df) != len(meta):
        raise ValueError(
            "Fei design columns do not align with standardized rows "
            f"({len(meta)} design rows, {len(output_df)} standardized rows)"
        )
    out = output_df.reset_index(drop=True).copy()
    for column in ("spacer", "rtt", "pbs", "mismatch", "design_id", "locus_id"):
        out[column] = meta[column].to_numpy()
    return out


def _load_fei_genomic_loci() -> dict:
    if not _GENOMIC_LOCI.exists():
        raise FileNotFoundError(
            f"Missing Fei genomic loci for endogenous expand: {_GENOMIC_LOCI}"
        )
    return load_loci_json(str(_GENOMIC_LOCI))


def _standardize_fei_pe2_endo(
    data: Optional[pd.DataFrame],
    cell_line: str,
    pe_system: str,
    dataset: str,
) -> None:
    """Standardize Fei PE2 via DeepPE prepare → DeepPrime layout, then 200 bp expand.

    ``group_id`` comes from genomic ``wt_sequence[4:24]``, so ST and mpegRNA rows
    that share a locus stay together for splits and leakage checks. The
    experimental spacer is stored in ``spacer`` and is not written into
    ``wt_sequence``.
    """
    dataset = _normalize_name(dataset)
    cell_line = _normalize_name(cell_line)
    pe_system = _normalize_name(pe_system)
    input_name = f"{cell_line}-{pe_system}.csv"
    if data is None:
        export_dir = DATA_ROOT / "exported" / "fei"
        candidates = [
            export_dir / dataset / input_name,
            export_dir / dataset.replace("_", "-") / input_name,
        ]
        for path in candidates:
            if path.exists():
                data = pd.read_csv(path)
                break
        else:
            raise FileNotFoundError(
                f"Fei export not found for {dataset}/{input_name} "
                f"(tried {[str(p) for p in candidates]})"
            )

    meta = _fei_design_metadata(data)
    prepared = _prepare_deeppe_export_df(data)
    _standardize_deepprime_ontarget(
        prepared,
        cell_line,
        pe_system,
        dataset,
        study_key="fei",
    )
    output_path = (
        DATA_ROOT
        / "standardized"
        / "fei"
        / dataset
        / f"{cell_line}-{pe_system}.parquet"
    )
    output_df = pd.read_parquet(output_path).reset_index(drop=True)
    output_df = _bind_fei_design_columns(output_df, meta)
    locus_ids = meta["locus_id"].tolist()
    design_ids = meta["design_id"].tolist()

    loci_payload = _load_fei_genomic_loci()
    loci = loci_payload.get("loci", {})
    windows: list[object] = []
    coord_rows: list[dict] = []
    for locus_id, design_id in zip(locus_ids, design_ids):
        entry = loci.get(str(locus_id))
        if not entry:
            windows.append(pd.NA)
            coord_rows.append({})
            continue
        windows.append(str(entry["reference_window"]).upper())
        strand = str(entry.get("strand") or "").strip()
        spacer_start = entry.get("spacer_start_0")
        chrom = entry.get("chrom")
        if spacer_start is None or chrom is None:
            coord_rows.append({})
            continue
        start = int(spacer_start) - _ENDO_SPACER_OFFSET
        end = start + _ENDO_CONTEXT_BP
        strand_val = 1 if strand == "+" else (-1 if strand == "-" else pd.NA)
        coord_rows.append(
            {
                "endo_genome_build": str(entry.get("genome_build") or "hg38"),
                "endo_chr": str(chrom),
                "endo_start": int(start),
                "endo_end": int(end),
                "endo_strand": strand_val,
                "endo_coord_ref": str(design_id),
                "endo_coord_source": "fei_genomic_loci",
                "endo_locus_id": str(locus_id),
            }
        )
    output_df = _attach_endo_coordinate_columns(
        output_df, pd.DataFrame(coord_rows, index=output_df.index)
    )
    output_df = expand_endogenous_frame(
        output_df,
        pd.Series(windows, index=output_df.index, dtype="string"),
        spacer_offset=_ENDO_SPACER_OFFSET,
        context_bp=_ENDO_CONTEXT_BP,
    )
    output_df = _bind_fei_design_columns(output_df, meta)
    output_df = materialize_pegrna_design_columns(
        output_df,
        scaffold_sequence=SCAFFOLD_CONVENTIONAL,
        study="fei",
        dataset=dataset,
    )
    output_df.to_parquet(output_path, index=False)
    logger.info(
        "Expanded Fei rows onto %s bp endogenous windows: %s",
        _ENDO_CONTEXT_BP,
        output_path,
    )


def _fei_scaffold_assignments(
    data_root=None,  # noqa: ARG001
) -> list[DatasheetScaffoldAssignment]:
    """Fei Fig. 2b used conventional SpCas9 pegRNA scaffolds (no epeg motif)."""
    return [
        DatasheetScaffoldAssignment(
            study="fei",
            dataset="fei-pe2-endo",
            cell_line="hek293t",
            pe_system="pe2",
            scaffold_id=SCAFFOLD_ID_CONVENTIONAL,
            scaffold_source="fei_2025_conventional",
        )
    ]


register_study(
    StudyPipeline(
        key="fei",
        exporters=(_export_fei_pe2_endogenous_datasheets,),
        standardizers={
            "fei_pe2_endo": _standardize_fei_pe2_endo,
            "fei-pe2-endo": _standardize_fei_pe2_endo,
        },
        scaffold_assignments=_fei_scaffold_assignments,
    )
)
