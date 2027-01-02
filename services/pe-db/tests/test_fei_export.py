"""Tests for Fei 2025 Fig. 2b PE2 export helpers."""

from __future__ import annotations

import pandas as pd

from pe_db.studies.fei import _fei_design_metadata, _to_deepprime_wide_row


def test_to_deepprime_wide_row_keeps_genomic_target_and_rna_guide():
    spacer_g = "GGCCCAGACTGAGCACGTGA"
    spacer_rna = "GGCCCCGACTGAGCACGTGA"  # N6 mismatch
    wide = "TTGG" + spacer_g + "TGG" + ("C" * 47)
    assert len(wide) == 74
    row = pd.Series(
        {
            "wide_target_74": wide,
            "spacer_rna": spacer_rna,
            "extension": "TCCTCTGCCATCTCGTGCTCAGTCTG",
            "PBS_length": 13,
            "RTS_length": 13,
            "editing_efficiency": 13.4,
            "indel_rate": 11.76,
            "design_id": "HEK3_1_T_to_A_N6",
            "locus_id": "HEK3_1_T_to_A",
            "edit_label": "HEK3 +1 T to A",
            "mismatch": "N6",
            "spacer_genomic": spacer_g,
            "chrom": "chr9",
            "strand": "+",
            "spacer_start_0": 107422338,
            "PBS_seq": "GAGCACGATG",
            "RTS_seq": "TCCTCTGCCATCT",
        }
    )
    out = _to_deepprime_wide_row(row)
    wide_col = (
        "Wide target sequence (Total 74 bps = 4 bp neighboring sequence + 20 bp "
        "protospacer + 3 bp NGG PAM+ 47 bp neighboring sequence)"
    )
    assert out[wide_col] == wide
    assert out[wide_col][4:24] == spacer_g
    assert out["Guide sequence ((G/g)N19)"] == spacer_rna
    assert out["spacer_rna"] == spacer_rna
    assert out["spacer_genomic"] == spacer_g
    assert out["3' extension sequence of pegRNA"] == "TCCTCTGCCATCTCGTGCTCAGTCTG"
    assert out["PBS length (nt)"] == 13
    assert out["RT template length (nt)"] == 13
    assert out["editing_efficiency"] == 13.4
    assert out["mismatch"] == "N6"
    assert out["PBS_seq"] == "GAGCACGATG"
    assert out["RTS_seq"] == "TCCTCTGCCATCT"


def test_to_deepprime_wide_row_st_guide_matches_genomic():
    spacer = "GATGTCTGCAGGCCAGATGA"
    wide = "CTTT" + spacer + "GGG" + ("A" * 47)
    row = pd.Series(
        {
            "wide_target_74": wide,
            "spacer_rna": spacer,
            "extension": "AATGTGCCATCTGGAGCCCTCTTCTGGCCTGCAGA",
            "PBS_length": 13,
            "RTS_length": 22,
            "editing_efficiency": 21.83,
            "indel_rate": 6.38,
            "design_id": "VEGFA_1_T_to_A_ST",
            "locus_id": "VEGFA_1_T_to_A",
            "edit_label": "VEGFA +1 T to A",
            "mismatch": "ST",
            "spacer_genomic": spacer,
            "chrom": "chr6",
            "strand": "+",
            "spacer_start_0": 1,
        }
    )
    out = _to_deepprime_wide_row(row)
    assert out["Guide sequence ((G/g)N19)"] == spacer
    assert out["spacer_rna"] == out["spacer_genomic"]
    assert out["mismatch"] == "ST"


def test_fei_design_metadata_maps_spacer_rna_onto_spacer():
    genomic = "GGCCCAGACTGAGCACGTGA"
    designed = "GGCCCCGACTGAGCACGTGA"
    rows = pd.DataFrame(
        [
            {
                "spacer_rna": designed,
                "mismatch": "N6",
                "design_id": "HEK3_1_T_to_A_N6",
                "locus_id": "HEK3_1_T_to_A",
                "editing_efficiency": 13.4,
                "RTS_seq": "TCCTCTGCCATCT",
                "PBS_seq": "GAGCACGATGCUG",
            },
            {
                "spacer_rna": genomic,
                "mismatch": "ST",
                "design_id": "HEK3_1_T_to_A_ST",
                "locus_id": "HEK3_1_T_to_A",
                "editing_efficiency": 8.0,
                "RTS_seq": "TCCTCTGCCATCT",
                "PBS_seq": "GAGCACGATGCUG",
            },
            {
                "spacer_rna": designed,
                "mismatch": "N7",
                "design_id": "HEK3_1_T_to_A_N7",
                "locus_id": "HEK3_1_T_to_A",
                "editing_efficiency": float("nan"),
                "RTS_seq": "TCCTCTGCCATCT",
                "PBS_seq": "GAGCACGATGCUG",
            },
        ]
    )
    meta = _fei_design_metadata(rows)
    assert meta["spacer"].tolist() == [designed, genomic]
    assert "spacer_rna" not in meta.columns
    assert meta["mismatch"].tolist() == ["N6", "ST"]
    assert meta["design_id"].tolist() == ["HEK3_1_T_to_A_N6", "HEK3_1_T_to_A_ST"]
    assert meta["rtt"].tolist() == ["TCCTCTGCCATCT", "TCCTCTGCCATCT"]
    assert meta["pbs"].tolist() == ["GAGCACGATGCTG", "GAGCACGATGCTG"]
