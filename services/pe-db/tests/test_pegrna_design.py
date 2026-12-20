"""PE-core schema projections and the Fei mismatched spacer."""

from __future__ import annotations

import pandas as pd

from pe_db.formats.optiprime import standardized_to_optiprime_dataframe
from pe_db.pipeline.pegrna_design import project_pe_core_format
from pe_db.pipeline.schema import endo_standard_columns, pegrna_design_columns, standard_pe_data_columns


def _core_row(*, spacer_rna: str, mismatch: str) -> dict:
    genomic = "GGCCCAGACTGAGCACGTGA"
    # 4 bp flank + protospacer + PAM + downstream, long enough for PBS/RTT slices.
    tail = "TGG" + ("C" * 40)
    wt = "TTGG" + genomic + tail
    mut = wt[:30] + "A" + wt[31:]
    return {
        "group_id": 0,
        "type_sub": True,
        "type_ins": False,
        "type_del": False,
        "edit_len": 1,
        "wt_sequence": wt,
        "mut_sequence": mut,
        "protospacer_location_l": 4,
        "protospacer_location_r": 24,
        "pbs_location_l": 24,
        "pbs_location_r": 34,
        "rtt_location_l": 34,
        "rtt_location_r": 44,
        "lha_location_l": 34,
        "lha_location_r": 35,
        "rha_location_l": 35,
        "rha_location_r": 44,
        "spcas9_score": float("nan"),
        "editing_efficiency": 13.4,
        "original_fold": float("nan"),
        "spacer_rna": spacer_rna,
        "mismatch": mismatch,
        "design_id": "HEK3_1_T_to_A_N6",
        "locus_id": "HEK3_1_T_to_A",
        "endo_chr": "chr9",
        "scaffold": "GTTTTAGAGCTAGAAATAGCAAGTTAAAATAAGGCTAGTCCGTTATCAACTTGAAAAAGTGGCACCGAGTCGGTGC",
    }


def test_std_drops_spacer_and_genomic_columns():
    frame = pd.DataFrame([_core_row(spacer_rna="GGCCCCGACTGAGCACGTGA", mismatch="N6")])
    out = project_pe_core_format(frame, "std")
    assert list(out.columns) == list(standard_pe_data_columns)
    assert "spacer_rna" not in out.columns
    assert "endo_chr" not in out.columns


def test_genomic_keeps_locus_and_drops_designed_spacer():
    frame = pd.DataFrame([_core_row(spacer_rna="GGCCCCGACTGAGCACGTGA", mismatch="N6")])
    out = project_pe_core_format(frame, "genomic")
    assert "endo_chr" in out.columns
    assert out["endo_chr"].iloc[0] == "chr9"
    assert "spacer_rna" not in out.columns
    for column in endo_standard_columns:
        assert column in out.columns


def test_pegrna_keeps_mismatched_spacer_beside_genomic_protospacer():
    genomic = "GGCCCAGACTGAGCACGTGA"
    designed = "GGCCCCGACTGAGCACGTGA"
    frame = pd.DataFrame([_core_row(spacer_rna=designed, mismatch="N6")])
    out = project_pe_core_format(frame, "pegrna")
    assert list(out.columns) == list(standard_pe_data_columns) + list(pegrna_design_columns)
    row = out.iloc[0]
    assert row["wt_sequence"][4:24] == genomic
    assert row["spacer_rna"] == designed
    assert row["spacer_rna"] != row["wt_sequence"][int(row["protospacer_location_l"]): int(row["protospacer_location_r"])]
    assert row["mismatch"] == "N6"
    assert row["design_id"] == "HEK3_1_T_to_A_N6"
    assert row["locus_id"] == "HEK3_1_T_to_A"
    assert row["scaffold"].startswith("GTTTTAGAGC")
    # wt[24:34] is TGGCCCCCCC; its reverse complement is the PBS.
    assert row["pbs"] == "GGGGGGGCCA"
    assert row["rtt"] == "G" * 10
    assert "endo_chr" not in out.columns


def test_pegrna_without_stored_spacer_copies_the_protospacer():
    genomic = "GGCCCAGACTGAGCACGTGA"
    row = _core_row(spacer_rna=genomic, mismatch="ST")
    del row["spacer_rna"]
    del row["scaffold"]
    out = project_pe_core_format(pd.DataFrame([row]), "pegrna", scaffold_sequence="ACGT" * 20)
    assert out["spacer_rna"].iloc[0] == genomic
    assert out["scaffold"].iloc[0] == "ACGT" * 20
    assert out["mismatch"].iloc[0] == "ST"


def test_optiprime_keeps_genomic_spacer_when_spacer_rna_differs():
    genomic = "GGCCCAGACTGAGCACGTGA"
    designed = "GGCCCCGACTGAGCACGTGA"
    # OptiPrime crops at the RTT end and needs a few bases downstream of it.
    row = _core_row(spacer_rna=designed, mismatch="N6")
    row["wt_sequence"] = row["wt_sequence"] + ("A" * 20)
    row["mut_sequence"] = row["mut_sequence"] + ("A" * 20)
    out = standardized_to_optiprime_dataframe(pd.DataFrame([row]), study="fei").iloc[0]
    assert out["spacer"] == genomic.replace("T", "U")
    assert designed.replace("T", "U") not in out["spacer"]
    assert out["full_unedited"][4:24] == genomic
