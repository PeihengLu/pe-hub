"""PE-core ``std`` / ``std-genomic-enhanced`` projections and mismatched spacers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pe_db.format_registry import convert_standardized, validate_output_format
from pe_db.formats.optiprime import standardized_to_optiprime_dataframe
from pe_db.pipeline.pegrna_design import project_pe_core_format
from pe_db.pipeline.schema import (
    endo_standard_columns,
    pegrna_design_columns,
    standard_pe_data_columns,
)


def _core_row(*, spacer: str, mismatch: str) -> dict:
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
        "spacer": spacer,
        "mismatch": mismatch,
        "design_id": "HEK3_1_T_to_A_N6",
        "locus_id": "HEK3_1_T_to_A",
        "endo_chr": "chr9",
        "scaffold": "GTTTTAGAGCTAGAAATAGCAAGTTAAAATAAGGCTAGTCCGTTATCAACTTGAAAAAGTGGCACCGAGTCGGTGC",
    }


def test_std_keeps_designed_spacer_and_drops_genomic_columns():
    genomic = "GGCCCAGACTGAGCACGTGA"
    designed = "GGCCCCGACTGAGCACGTGA"
    frame = pd.DataFrame([_core_row(spacer=designed, mismatch="N6")])
    out = project_pe_core_format(frame, "std")
    assert list(out.columns) == list(standard_pe_data_columns) + list(pegrna_design_columns)
    row = out.iloc[0]
    assert row["wt_sequence"][4:24] == genomic
    assert row["spacer"] == designed
    assert row["spacer"] != row["wt_sequence"][
        int(row["protospacer_location_l"]) : int(row["protospacer_location_r"])
    ]
    assert row["mismatch"] == "N6"
    assert row["design_id"] == "HEK3_1_T_to_A_N6"
    assert row["locus_id"] == "HEK3_1_T_to_A"
    assert row["scaffold"].startswith("GTTTTAGAGC")
    # wt[24:34] is TGGCCCCCCC; its reverse complement is the PBS.
    assert row["pbs"] == "GGGGGGGCCA"
    assert row["rtt"] == "G" * 10
    assert "endo_chr" not in out.columns
    for column in endo_standard_columns:
        assert column not in out.columns


def test_std_genomic_enhanced_adds_locus_columns():
    frame = pd.DataFrame([_core_row(spacer="GGCCCCGACTGAGCACGTGA", mismatch="N6")])
    out = project_pe_core_format(frame, "std-genomic-enhanced")
    assert "endo_chr" in out.columns
    assert out["endo_chr"].iloc[0] == "chr9"
    assert out["spacer"].iloc[0] == "GGCCCCGACTGAGCACGTGA"
    for column in endo_standard_columns:
        assert column in out.columns
    assert list(out.columns) == (
        list(standard_pe_data_columns)
        + list(pegrna_design_columns)
        + list(endo_standard_columns)
    )


def test_matched_library_without_stored_spacer_copies_the_protospacer():
    genomic = "GGCCCAGACTGAGCACGTGA"
    row = _core_row(spacer=genomic, mismatch="ST")
    del row["spacer"]
    del row["scaffold"]
    out = project_pe_core_format(
        pd.DataFrame([row]),
        "std",
        scaffold_sequence="ACGT" * 20,
        study="deepprime",
        dataset="deepprime-clinvar",
    )
    assert out["spacer"].iloc[0] == genomic
    assert out["scaffold"].iloc[0] == "ACGT" * 20
    assert out["mismatch"].iloc[0] == "ST"


def test_library_off_does_not_fill_spacer_from_the_target_slice():
    genomic = "GGCCCAGACTGAGCACGTGA"
    row = _core_row(spacer=genomic, mismatch="")
    del row["spacer"]
    out = project_pe_core_format(
        pd.DataFrame([row]),
        "std",
        study="deepprime",
        dataset="deepprime-off",
    )
    assert out["spacer"].iloc[0] == ""
    assert out["wt_sequence"].iloc[0][4:24] == genomic


def test_stored_empty_spacer_is_kept_on_a_merged_reprojection():
    row = _core_row(spacer="", mismatch="")
    out = project_pe_core_format(
        pd.DataFrame([row]),
        "std",
        study="merged",
        dataset="merged",
    )
    assert out["spacer"].iloc[0] == ""


def test_stale_spacer_rna_maps_onto_spacer():
    designed = "GGCCCCGACTGAGCACGTGA"
    row = _core_row(spacer=designed, mismatch="N6")
    row["spacer_rna"] = designed
    del row["spacer"]
    out = project_pe_core_format(pd.DataFrame([row]), "std")
    assert out["spacer"].iloc[0] == designed
    assert "spacer_rna" not in out.columns


def test_deposited_rtt_and_pbs_are_kept():
    row = _core_row(spacer="GATTCCTGGCGCCAGAAACA", mismatch="N10")
    row["rtt"] = "CCCGTCACCCCAGT"
    row["pbs"] = "TTCTGGCACCAGG"
    out = project_pe_core_format(pd.DataFrame([row]), "std")
    assert out["rtt"].iloc[0] == "CCCGTCACCCCAGT"
    assert out["pbs"].iloc[0] == "TTCTGGCACCAGG"


def test_pegrna_and_genomic_are_rejected():
    with pytest.raises(ValueError, match="Unsupported format"):
        validate_output_format("pegrna")
    with pytest.raises(ValueError, match="Unsupported format"):
        validate_output_format("genomic")


def test_convert_standardized_std_has_spacer_without_endo():
    frame = pd.DataFrame([_core_row(spacer="GGCCCCGACTGAGCACGTGA", mismatch="N6")])
    out = convert_standardized(frame, "std")
    assert "spacer" in out.columns
    assert "endo_chr" not in out.columns


def test_optiprime_keeps_genomic_spacer_when_designed_spacer_differs(
    monkeypatch: pytest.MonkeyPatch,
):
    genomic = "GGCCCAGACTGAGCACGTGA"
    designed = "GGCCCCGACTGAGCACGTGA"
    # OptiPrime crops at the RTT end and needs a few bases downstream of it.
    row = _core_row(spacer=designed, mismatch="N6")
    row["wt_sequence"] = row["wt_sequence"] + ("A" * 20)
    row["mut_sequence"] = row["mut_sequence"] + ("A" * 20)
    plugins = Path(__file__).resolve().parents[3] / "vendor" / "plugins"
    monkeypatch.setenv("VENDOR_PLUGINS_ROOT", str(plugins))
    out = standardized_to_optiprime_dataframe(pd.DataFrame([row]), study="fei").iloc[0]
    assert out["spacer"] == genomic.replace("T", "U")
    assert designed.replace("T", "U") not in out["spacer"]
    assert out["full_unedited"][4:24] == genomic
