"""Tests for PE-Hub canonical assay context -> OptiPrime boundary translation."""
from __future__ import annotations

import pandas as pd
import pytest

from pe_common.plugins import load_manifest, load_module_from_file, vendor_plugins_root
from pe_db.catalog.scaffolds import PEGRNA_SCAFFOLDS
from pe_db.catalog.studies import resolve_assay_context
from pe_db.format_registry import convert_standardized
from pe_db.formats.optiprime import standardized_to_optiprime_dataframe
from pe_db.library import convert_standardized_records


def _load_translations():
    return load_module_from_file(
        "test_optiprime_translations_mod",
        vendor_plugins_root() / "optiprime" / "translations.py",
    )


def _sample_std_df() -> pd.DataFrame:
    spacer = "GTCATCTTAGTCATTACCTG"
    wt = "ACGT" + spacer + "AGGTGTTCGTTG"
    mut = "ACGT" + spacer[:10] + "G" + spacer[11:] + "AGGTGTTCGTTG"
    return pd.DataFrame(
        {
            "wt_sequence": [wt],
            "mut_sequence": [mut],
            "edit_len": [1],
            "type_sub": [True],
            "type_ins": [False],
            "type_del": [False],
            "protospacer_location_l": [4],
            "protospacer_location_r": [24],
            "pbs_location_l": [11],
            "pbs_location_r": [21],
            "rtt_location_l": [21],
            "rtt_location_r": [34],
            "lha_location_r": [24],
            "rha_location_l": [25],
            "rha_location_r": [34],
            "editing_efficiency": [0.25],
        }
    )


def test_catalog_scaffolds_use_community_standard_names():
    names = {s.scaffold_id: s.name for s in PEGRNA_SCAFFOLDS}
    assert names == {
        1: "SpCas9 (WT)",
        2: "F+E (GC)",
        3: "F+E",
        4: "F+E (BlpI, SL2-var)",
        5: "F+E (BlpI)",
    }


def test_all_catalog_scaffolds_are_mapped_in_optiprime_translations():
    tr = _load_translations()
    for scaffold in PEGRNA_SCAFFOLDS:
        assert scaffold.name in tr.SCAFFOLD_MAP
        assert tr.translate_scaffold(scaffold.name) in {
            "SpCas9_OG",
            "OG_F+E",
            "GC_F+E",
            "BlpI_F+E",
        }


def test_translation_tables_reject_unknown_keys_and_short_harvest_time():
    tr = _load_translations()
    with pytest.raises(ValueError, match="scaffold_name"):
        tr.translate_scaffold("unknown_scaffold")
    with pytest.raises(ValueError, match="cas9_variant"):
        tr.translate_cas9_variant("PEmax-Cas9")  # OptiPrime string rejected as PE-Hub input
    with pytest.raises(ValueError, match="pam_variant"):
        tr.translate_pam_variant("SpNGG")
    with pytest.raises(ValueError, match="peg_motif"):
        tr.translate_peg_motif("mpknot_unknown")
    with pytest.raises(ValueError, match="harvest_time_hours > 24.0"):
        tr.translate_harvest_time_hours(24.0)
    with pytest.raises(ValueError, match="harvest_time_hours > 24.0"):
        tr.translate_harvest_time_hours(12.0)


def test_assay_context_translates_pe_hub_names_to_optiprime_fields():
    df = _sample_std_df()
    out = convert_standardized(
        df,
        "optiprime",
        assay_context={
            "cell_line": "k562",
            "pe_system": "pe4max",
            "scaffold_name": "F+E (GC)",
            "cas9_variant": "pe6e_cas9",
            "pam_variant": "sp_ry",
            "peg_motif": "none",
            "harvest_time_hours": 168.0,
            "linker": "ACGTAACC",
        },
    ).iloc[0]
    assert out["group"] == "Schwank_K562"
    assert out["pe_type"] == "PE4"
    assert out["scaffold_name"] == "GC_F+E"
    assert out["cas9_type"] == "PE6e-Cas9"
    assert out["cas9_pam"] == "SpRY"
    assert out["motif"] == "none"
    assert out["time"] == pytest.approx(7.0)
    assert out["linker"] == "ACGTAACC"


def test_convert_standardized_records_forwards_assay_context():
    df = _sample_std_df()
    payload = convert_standardized_records(
        df.to_dict(orient="records"),
        format_="optiprime",
        assay_context={
            "cell_line": "hek293t",
            "pe_system": "pe4",
            "scaffold_name": "F+E (BlpI)",
            "cas9_variant": "pemax_cas9",
            "pam_variant": "sp_nrch",
            "peg_motif": "tevopreq1",
            "harvest_time_hours": 72.0,
        },
    )
    row = payload["records"][0]
    assert row["group"] == "Liu_HEK293T"
    assert row["pe_type"] == "PE4"
    assert row["scaffold_name"] == "BlpI_F+E"
    assert row["cas9_type"] == "PEmax-Cas9"
    assert row["cas9_pam"] == "SpNRCH"
    assert row["motif"] == "tevoPreQ1"
    assert row["time"] == pytest.approx(3.0)


def test_row_level_pe_hub_context_overrides_take_precedence():
    df = _sample_std_df()
    df["scaffold_name"] = ["SpCas9 (WT)"]
    df["harvest_time_hours"] = [96.0]
    out = standardized_to_optiprime_dataframe(
        df,
        assay_context={"scaffold_name": "F+E", "harvest_time_hours": 120.0},
    ).iloc[0]
    assert out["scaffold_name"] == "SpCas9_OG"
    assert out["time"] == pytest.approx(4.0)


def test_resolve_assay_context_returns_pe_hub_canonical_names():
    ctx = resolve_assay_context("optiprime", "lib-mmr", "hela", "pe4")
    assert ctx["scaffold_name"] == "F+E (BlpI)"
    assert ctx["cas9_variant"] == "pemax_cas9"
    assert ctx["pam_variant"] == "sp_ngg"
    assert ctx["peg_motif"] == "tevopreq1"
    assert ctx["harvest_time_hours"] == 120.0


def test_optiprime_manifest_declares_pe_hub_context_fields():
    manifest = load_manifest(vendor_plugins_root() / "optiprime")
    assert manifest.format is not None
    field_names = {f.name for f in manifest.format.context_fields}
    assert {
        "cell_line",
        "pe_system",
        "scaffold_name",
        "cas9_variant",
        "pam_variant",
        "peg_motif",
        "harvest_time_hours",
        "linker",
    }.issubset(field_names)
    # Must NOT leak OptiPrime-specific field names into manifest.
    assert not ({"cas9_type", "cas9_pam", "group", "time"} & field_names)
