"""Tests for standardized -> model-format conversions.

Guards the canonical ``edit_len`` column handling (a prior bug read the
non-existent ``edit_length`` column and silently produced edit length 0) and the
output schemas required by each vendor model.

Author-export tests convert PE-Core parquet and compare native columns to the
study's raw export. Self-consistency against the converter's own helpers is not
enough — that missed DeepPrime deletion RT / GN19 MFE4 vs Yu ClinVar Excel.
"""
import random
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "packages" / "pe-common"))

from pe_common.sequence_utils import reverse_complement  # noqa: E402
from pe_db.utils.convert_data import (  # noqa: E402
    PRIDICT2_NORMALIZER_COLUMNS,
    _compute_deepprime_thermo_features,
    is_standardized_dataframe,
    standardized_to_deepprime_dataframe,
    standardized_to_oped_dataframe,
    standardized_to_optiprime_dataframe,
    standardized_to_pridict_dataframe,
)
from pe_db.utils.standardize_data import (  # noqa: E402
    _build_standardized_output_df,
    _coerce_original_fold,
    _drop_unmeasured_efficiency_rows,
    _locate_optiprime_protospacer,
    _optiprime_homology_end,
)

DEEPPRIME_REQUIRED = {
    "WT74_On", "Edited74_On", "PBSlen", "RTlen", "RT-PBSlen", "Edit_pos",
    "Edit_len", "RHA_len", "type_sub", "type_ins", "type_del", "DeepSpCas9_score",
    "Tm1", "Tm2", "Tm2new", "Tm3", "Tm4", "TmD",
    "nGCcnt1", "nGCcnt2", "nGCcnt3", "fGCcont1", "fGCcont2", "fGCcont3",
    "MFE3", "MFE4",
}
PRIDICT_REQUIRED = {
    "seq_id", "wide_initial_target", "wide_mutated_target", "deepeditposition",
    "Correction_Type", "Correction_Length", "protospacerlocation_only_initial",
    "PBSlocation", "RT_initial_location", "RT_mutated_location",
}
OPED_REQUIRED = {"Target(47bp)", "PBS", "RT"}

REPO_ROOT = Path(__file__).resolve().parents[3]
PRIDICT2_EXPORT = REPO_ROOT / "datasets" / "exported" / "pridict2" / "library-diverse" / "hek-pe2.csv"
PRIDICT2_PARQUET = REPO_ROOT / "datasets" / "standardized" / "pridict2" / "library_diverse" / "hek-pe2.parquet"
DEEPPRIME_EXPORT = (
    REPO_ROOT / "datasets" / "exported" / "deepprime" / "deepprime-clinvar" / "hek293t-pe2.csv"
)
DEEPPRIME_PARQUET = (
    REPO_ROOT / "datasets" / "standardized" / "deepprime" / "deepprime_clinvar" / "hek293t-pe2.parquet"
)
OPED_EXPORT = REPO_ROOT / "datasets" / "exported" / "deeppe" / "deeppe-ht" / "hek293t-pe2.csv"
OPED_PARQUET = REPO_ROOT / "datasets" / "standardized" / "deeppe" / "deeppe_ht" / "hek293t-pe2.parquet"
OPTIPRIME_EXPORT = (
    REPO_ROOT / "datasets" / "exported" / "optiprime" / "lib-mmr" / "hek293t-pe2.csv"
)
OPTIPRIME_PARQUET = (
    REPO_ROOT / "datasets" / "standardized" / "optiprime" / "lib_mmr" / "hek293t-pe2.parquet"
)

PRIDICT2_AUTHOR_FEATURE_MAP = {
    "RToverhangmatches": "RToverhangmatches",
    "PBSlength": "PBSlength",
    "RTlength": "RTTlength",
    "RToverhanglength": "RTToverhanglength",
    "MFE_protospacer": "MFE_protospacer",
    "MFE_protospacer_scaffold": "MFE_protospacer_scaffold",
    "MFE_extension": "MFE_extension",
    "MFE_extension_scaffold": "MFE_extension_scaffold",
    "MFE_protospacer_extension_scaffold": "MFE_protospacer_extension_scaffold",
    "MFE_rt": "MFE_rt",
    "MFE_pbs": "MFE_pbs",
    "protospacermt": "protospacermt",
    "extensionmt": "extensionmt",
    "RTmt": "RTmt",
    "RToverhangmt": "RToverhangmt",
    "PBSmt": "PBSmt",
    "original_base_mt": "original_base_mt",
    "edited_base_mt": "edited_base_mt",
    "nGCcnt1": "PBS_GC_count",
    "nGCcnt2": "RT_GC_count",
    "nGCcnt3": "Extension_GC_count",
    "fGCcont1": "PBS_GC_content",
    "fGCcont2": "RT_GC_content",
    "fGCcont3": "Extension_GC_content",
}

# Native columns that Yu ClinVar Excel stores and that PE-hub can reproduce
# from standardized geometry.
DEEPPRIME_AUTHOR_INT_MAP = {
    "PBSlen": "pbslen",
    "RTlen": "rtlen",
    "RT-PBSlen": "rt-pbslen",
    "Edit_pos": "edit_pos",
    "Edit_len": "edit_len",
    "RHA_len": "rha_len",
    "type_sub": "type_sub",
    "type_ins": "type_ins",
    "type_del": "type_del",
}
DEEPPRIME_AUTHOR_FLOAT_MAP = {
    "DeepSpCas9_score": "deepspcas9_score",
    "Tm1": "tm1",
    "Tm2": "tm2",
    "Tm2new": "tm2new",
    "Tm3": "tm3",
    "Tm4": "tm4",
    "TmD": "tmd",
    "nGCcnt1": "ngccnt1",
    "nGCcnt2": "ngccnt2",
    "nGCcnt3": "ngccnt3",
    "fGCcont1": "fgccont1",
    "fGCcont2": "fgccont2",
    "fGCcont3": "fgccont3",
    "MFE3": "mfe3",
    "MFE4": "mfe4",
    "Efficiency": "measured_pe_efficiency",
}


def _stratified_positional_sample(
    df: pd.DataFrame, n_per_type: int = 8, seed: int = 0
) -> list[int]:
    """Positional indices so parquet rows stay aligned with the matching export."""
    rng = random.Random(seed)
    chosen: list[int] = []
    for col in ("type_sub", "type_ins", "type_del"):
        hits = df[col].astype(bool).to_numpy().nonzero()[0].tolist()
        if not hits:
            continue
        if len(hits) <= n_per_type:
            chosen.extend(int(i) for i in hits)
        else:
            chosen.extend(int(i) for i in rng.sample(hits, n_per_type))
    return sorted(set(chosen))


def _as_rna(seq: str) -> str:
    return str(seq).upper().replace("T", "U")


def _standardized_df(edit_length_col: str = "edit_len") -> pd.DataFrame:
    base = {
        "wt_sequence": ["ACGT" * 30, "TGCA" * 30],
        "mut_sequence": ["ACGT" * 30, "TGCA" * 30 + "AAA"],
        edit_length_col: [1, 3],
        "type_sub": [True, False],
        "type_ins": [False, True],
        "type_del": [False, False],
        "protospacer_location_l": [10, 12],
        "protospacer_location_r": [30, 32],
        "pbs_location_l": [20, 22],
        "pbs_location_r": [33, 35],
        "rtt_location_l": [33, 35],
        "rtt_location_r": [50, 52],
        "lha_location_r": [40, 42],
        "rha_location_l": [41, 43],
        "rha_location_r": [48, 50],
        "editing_efficiency": [0.3, 0.7],
        "spcas9_score": [0.5, 0.6],
    }
    return pd.DataFrame(base)


def _parse_bounds(value: str) -> tuple[int, int]:
    left = int(value.split("[")[1].split(",")[0])
    right = int(value.split(",")[1].strip(" ]"))
    return left, right


def _export_row_to_standardized(row: pd.Series) -> pd.DataFrame:
    prot_l, prot_r = _parse_bounds(row["protospacerlocation_only_initial"])
    pbs_l, pbs_r = _parse_bounds(row["PBSlocation"])
    rtt_wt_l, rtt_wt_r = _parse_bounds(row["RT_initial_location"])
    _, rtt_mut_r = _parse_bounds(row["RT_mutated_location"])
    return pd.DataFrame(
        {
            "wt_sequence": [str(row["wide_initial_target"]).upper()],
            "mut_sequence": [str(row["wide_mutated_target"]).upper()],
            "edit_len": [int(row["Correction_Length"])],
            "type_sub": [row["Correction_Type"] == "Replacement"],
            "type_ins": [row["Correction_Type"] == "Insertion"],
            "type_del": [row["Correction_Type"] == "Deletion"],
            "protospacer_location_l": [prot_l],
            "protospacer_location_r": [prot_r],
            "pbs_location_l": [pbs_l],
            "pbs_location_r": [pbs_r],
            "rtt_location_l": [rtt_wt_l],
            "rtt_location_r": [rtt_mut_r],
            "lha_location_r": [int(row["deepeditposition"])],
            "rha_location_l": [rtt_wt_r - int(row["RTToverhanglength"])],
            "rha_location_r": [rtt_wt_r],
            "spcas9_score": [float(row["deepcas9"])],
        }
    )


def test_is_standardized_uses_edit_len():
    df = _standardized_df("edit_len")
    assert is_standardized_dataframe(df) is True


def test_deepprime_edit_len_is_not_zeroed():
    df = _standardized_df("edit_len")
    out = standardized_to_deepprime_dataframe(df)
    assert DEEPPRIME_REQUIRED.issubset(out.columns)
    assert out["Edit_len"].tolist() == [1, 3]
    assert out["WT74_On"].str.len().eq(74).all()
    assert out["Edited74_On"].str.len().eq(74).all()
    assert (out["Tm1"] != 0).any()
    assert out["MFE3"].notna().all()
    assert out["MFE4"].notna().all()


def test_pridict_correction_length_matches_edit_len():
    df = _standardized_df("edit_len")
    out = standardized_to_pridict_dataframe(df)
    assert PRIDICT_REQUIRED.issubset(out.columns)
    assert out["Correction_Length"].tolist() == [1, 3]
    assert out["Correction_Length"].dtype in (int, "int64", "int32")


def test_pridict_includes_vendor_normalizer_columns():
    df = _standardized_df("edit_len")
    out = standardized_to_pridict_dataframe(df)
    for colname in PRIDICT2_NORMALIZER_COLUMNS:
        assert colname in out.columns
    assert "Correction_Length_effective" not in out.columns


def test_pridict_conversion_reports_progress():
    df = _standardized_df("edit_len")
    messages: list[str] = []
    standardized_to_pridict_dataframe(df, progress_callback=messages.append)
    assert messages
    assert any("thermodynamic" in message.lower() for message in messages)
    assert messages[-1].endswith("(100%)")


@pytest.mark.skipif(not PRIDICT2_EXPORT.is_file(), reason="PRIDICT2 export fixture unavailable")
def test_pridict_features_match_author_export_from_minimal_standardized():
    export = pd.read_csv(PRIDICT2_EXPORT, nrows=100, low_memory=False)
    for _, row in export.iterrows():
        std = _export_row_to_standardized(row)
        out = standardized_to_pridict_dataframe(std).iloc[0]
        for out_col, author_col in PRIDICT2_AUTHOR_FEATURE_MAP.items():
            assert out[out_col] == pytest.approx(float(row[author_col]), rel=0.0, abs=0.05), out_col


@pytest.mark.skipif(
    not (PRIDICT2_PARQUET.is_file() and PRIDICT2_EXPORT.is_file()),
    reason="standardized PRIDICT2 parquet or author export unavailable",
)
def test_pridict_features_match_author_export_from_standardized_parquet():
    parquet = pd.read_parquet(PRIDICT2_PARQUET)
    export = pd.read_csv(PRIDICT2_EXPORT, low_memory=False)
    assert len(parquet) == len(export)
    idx = _stratified_positional_sample(parquet, n_per_type=8, seed=0)
    out = standardized_to_pridict_dataframe(parquet.iloc[idx].reset_index(drop=True))
    author = export.iloc[idx].reset_index(drop=True)
    for i in range(len(idx)):
        native = out.iloc[i]
        row = author.iloc[i]
        for out_col, author_col in PRIDICT2_AUTHOR_FEATURE_MAP.items():
            assert native[out_col] == pytest.approx(float(row[author_col]), rel=0.0, abs=0.05), (
                f"{out_col} row {idx[i]}"
            )


@pytest.mark.skipif(not PRIDICT2_EXPORT.is_file(), reason="PRIDICT2 export fixture unavailable")
def test_deepprime_thermo_features_computed_from_standardized_schema():
    """Self-consistency only: converter vs its own thermo helper on the same slices.

    This cannot catch vendor-protocol bugs (GN19, deletion RT). Author gold is
    ``test_deepprime_native_matches_clinvar_export_from_standardized_parquet``.
    """
    export = pd.read_csv(PRIDICT2_EXPORT, nrows=50, low_memory=False)
    for _, row in export.iterrows():
        std = _export_row_to_standardized(row).iloc[0]
        out = standardized_to_deepprime_dataframe(pd.DataFrame([std])).iloc[0]
        wt = std["wt_sequence"]
        mut = std["mut_sequence"]
        pbs = mut[std["pbs_location_l"]:std["pbs_location_r"]]
        rt = mut[std["rtt_location_l"]:std["rtt_location_r"]]
        ref = _compute_deepprime_thermo_features(
            wt,
            pbs,
            rt,
            protospacer_l=int(std["protospacer_location_l"]),
            protospacer_r=int(std["protospacer_location_r"]),
            edit_len=int(std["edit_len"]),
            type_sub=bool(std["type_sub"]),
            type_ins=bool(std["type_ins"]),
            type_del=bool(std["type_del"]),
        )
        for col in ref:
            assert out[col] == pytest.approx(ref[col], abs=0.05), col


def test_deepprime_deletion_rt_uses_mut_end_not_wt_end():
    """ClinVar-shaped 1-nt deletion: WT-side rtt_r must not leak into Mut RT."""
    wt = "AAGAAAAGGAAGCAGCAAAATATGTGGAGGCCCAACAAAAGAGACTAGAAGCCTTATTCACTAAAATTCAGGAG"
    mut = "AAGAAAAGGAAGCAGCAAAATATGTGGAGGNCCAACAAAAGAGACTAGAAGCCTTATTCACTAAAATTCAGGAG"
    df = pd.DataFrame(
        {
            "wt_sequence": [wt],
            "mut_sequence": [mut],
            "edit_len": [1],
            "type_sub": [False],
            "type_ins": [False],
            "type_del": [True],
            "protospacer_location_l": [4],
            "protospacer_location_r": [24],
            "pbs_location_l": [8],
            "pbs_location_r": [21],
            "rtt_location_l": [21],
            "rtt_location_r": [41],
            "lha_location_r": [30],
            "rha_location_l": [31],
            "rha_location_r": [41],
            "spcas9_score": [58.74992371],
            "editing_efficiency": [0.0],
        }
    )
    out = standardized_to_deepprime_dataframe(df).iloc[0]
    assert int(out["PBSlen"]) == 13
    assert int(out["RTlen"]) == 18
    assert int(out["RHA_len"]) == 9
    assert int(out["Edit_pos"]) == 10
    unmasked = str(out["Edited74_On"]).upper().replace("X", "")
    assert unmasked == "GAAGCAGCAAAATATGTGGAGGCCAACAAAA"


def test_oped_insertion_target_drops_wt_pads_instead_of_filling_mut():
    """Kim Wide target is unedited DNA; Mut-fill would splice the insert in."""
    wt = "GGAAGAAAGATCTCTTCGGTTNNNNNGATCGGATCCTCACTGCTTTGGAGCT"
    mut = "GGAAGAAAGATCTCTTCGGTTGATCCGATCCGATCCTCACTGCTTTGGAGCT"
    wide = "GGAAGAAAGATCTCTTCGGTTGATCGGATCCTCACTGCTTTGGAGCT"
    df = pd.DataFrame(
        {
            "wt_sequence": [wt],
            "mut_sequence": [mut],
            "edit_len": [5],
            "type_sub": [False],
            "type_ins": [True],
            "type_del": [False],
            "protospacer_location_l": [4],
            "protospacer_location_r": [29],
            "pbs_location_l": [10],
            "pbs_location_r": [21],
            "rtt_location_l": [21],
            "rtt_location_r": [40],
            "lha_location_r": [26],
            "rha_location_l": [26],
            "rha_location_r": [40],
            "editing_efficiency": [0.5],
        }
    )
    out = standardized_to_oped_dataframe(df).iloc[0]
    assert out["Target(47bp)"] == wide
    assert "GATCCGATCC" not in out["Target(47bp)"]


@pytest.mark.skipif(
    not (DEEPPRIME_PARQUET.is_file() and DEEPPRIME_EXPORT.is_file()),
    reason="DeepPrime ClinVar parquet or author export unavailable",
)
def test_deepprime_native_matches_clinvar_export_from_standardized_parquet():
    parquet = pd.read_parquet(DEEPPRIME_PARQUET)
    export = pd.read_csv(DEEPPRIME_EXPORT, low_memory=False)
    assert len(parquet) == len(export)
    idx = _stratified_positional_sample(parquet, n_per_type=8, seed=0)
    out = standardized_to_deepprime_dataframe(parquet.iloc[idx].reset_index(drop=True))
    author = export.iloc[idx].reset_index(drop=True)
    for i in range(len(idx)):
        native = out.iloc[i]
        row = author.iloc[i]
        pos = idx[i]
        assert str(native["WT74_On"]).upper() == str(row["wt_sequence"]).upper(), pos
        assert str(native["Edited74_On"]).upper() == str(row["mut_sequence"]).upper(), pos
        for out_col, author_col in DEEPPRIME_AUTHOR_INT_MAP.items():
            assert int(native[out_col]) == int(row[author_col]), f"{out_col} row {pos}"
        for out_col, author_col in DEEPPRIME_AUTHOR_FLOAT_MAP.items():
            assert native[out_col] == pytest.approx(
                float(row[author_col]), rel=0.0, abs=0.15
            ), f"{out_col} row {pos}"


@pytest.mark.skipif(
    not (OPED_PARQUET.is_file() and OPED_EXPORT.is_file()),
    reason="DeepPE HT parquet or author export unavailable",
)
def test_oped_native_matches_deeppe_export_from_standardized_parquet():
    parquet = pd.read_parquet(OPED_PARQUET)
    export = pd.read_csv(OPED_EXPORT)
    assert len(parquet) == len(export)
    wide_col = next(c for c in export.columns if c.startswith("Wide target"))
    ext_col = next(c for c in export.columns if "3'" in c or "3’" in c)
    idx = _stratified_positional_sample(parquet, n_per_type=8, seed=0)
    out = standardized_to_oped_dataframe(parquet.iloc[idx].reset_index(drop=True))
    author = export.iloc[idx].reset_index(drop=True)
    for i in range(len(idx)):
        native = out.iloc[i]
        row = author.iloc[i]
        pos = idx[i]
        pbs_len = int(row["PBS length"])
        ext = str(row[ext_col])
        assert str(native["Target(47bp)"]) == str(row[wide_col]), pos
        assert str(native["PBS"]) == ext[:pbs_len], pos
        assert str(native["RT"]) == ext[pbs_len:], pos
        assert native["Efficiency"] == pytest.approx(
            float(row["editing_efficiency"]), rel=0.0, abs=1e-6
        ), pos


@pytest.mark.skipif(
    not (OPTIPRIME_PARQUET.is_file() and OPTIPRIME_EXPORT.is_file()),
    reason="OptiPrime Lib-MMR parquet or author export unavailable",
)
def test_optiprime_native_matches_libmmr_export_from_standardized_parquet():
    parquet = pd.read_parquet(OPTIPRIME_PARQUET)
    export = pd.read_csv(OPTIPRIME_EXPORT)
    assert len(parquet) == len(export)
    idx = _stratified_positional_sample(parquet, n_per_type=8, seed=0)
    out = standardized_to_optiprime_dataframe(
        parquet.iloc[idx].reset_index(drop=True),
        study="optiprime",
        dataset="lib_mmr",
        cell_line="hek293t",
        pe_system="pe2",
    )
    author = export.iloc[idx].reset_index(drop=True)
    for i in range(len(idx)):
        native = out.iloc[i]
        row = author.iloc[i]
        pos = idx[i]
        assert str(native["spacer"]).upper() == _as_rna(row["spacer"]), pos
        author_pbs_rna = _as_rna(reverse_complement(str(row["pbs"])))
        assert str(native["pbs"]).upper() == author_pbs_rna, pos
        homology_rna = _as_rna(reverse_complement(str(row["homology_arm"])))
        assert str(native["rtt"]).upper().startswith(homology_rna), pos
        assert native["edited_frac"] == pytest.approx(
            float(row["measured_pe_efficiency"]), rel=0.0, abs=1e-6
        ), pos


def test_pridict_insert_overhang_matches_homology_after_insert():
    """PRIDICT-native rha_l is at the insert start; MinSePIE rha_l is after it.

    Both must yield RToverhanglength = 3' homology length, not homology minus
    insert (which zeros the 18-nt MinSePIE library).
    """
    insert = "G" * 18
    rha = "C" * 15
    prefix = "A" * 26
    wt = prefix + ("N" * 18) + rha
    mut = prefix + insert + rha
    lha_r = len(prefix)
    rha_r = len(mut)
    base = {
        "wt_sequence": [wt],
        "mut_sequence": [mut],
        "edit_len": [18],
        "type_sub": [False],
        "type_ins": [True],
        "type_del": [False],
        "protospacer_location_l": [6],
        "protospacer_location_r": [26],
        "pbs_location_l": [13],
        "pbs_location_r": [26],
        "rtt_location_l": [26],
        "rtt_location_r": [rha_r],
        "lha_location_r": [lha_r],
        "rha_location_r": [rha_r],
        "spcas9_score": [0.5],
    }
    native = pd.DataFrame({**base, "rha_location_l": [lha_r]})
    minsepie = pd.DataFrame({**base, "rha_location_l": [lha_r + 18]})
    for df in (native, minsepie):
        out = standardized_to_pridict_dataframe(df).iloc[0]
        assert float(out["RToverhanglength"]) == 15.0


def test_pridict_rt_initial_location_accounts_for_indels():
    """rtt_location_r is the mutated RT end; WT RT end must be adjusted on indels."""
    insertion = pd.DataFrame(
        {
            "wt_sequence": ["A" * 60],
            "mut_sequence": ["A" * 72],
            "edit_len": [12],
            "type_sub": [False],
            "type_ins": [True],
            "type_del": [False],
            "protospacer_location_l": [10],
            "protospacer_location_r": [30],
            "pbs_location_l": [20],
            "pbs_location_r": [26],
            "rtt_location_l": [26],
            "rtt_location_r": [50],
            "lha_location_r": [38],
            "rha_location_l": [37],
            "rha_location_r": [38],
            "spcas9_score": [0.5],
        }
    )
    deletion = insertion.copy()
    deletion["mut_sequence"] = ["A" * 48]
    deletion["edit_len"] = [12]
    deletion["type_ins"] = [False]
    deletion["type_del"] = [True]
    deletion["rtt_location_r"] = [38]
    deletion["lha_location_r"] = [26]
    deletion["rha_location_l"] = [25]
    deletion["rha_location_r"] = [26]

    ins_out = standardized_to_pridict_dataframe(insertion)
    del_out = standardized_to_pridict_dataframe(deletion)

    assert ins_out["RT_initial_location"].iloc[0] == "[26, 38]"
    assert ins_out["RT_mutated_location"].iloc[0] == "[26, 50]"
    assert del_out["RT_initial_location"].iloc[0] == "[26, 50]"
    assert del_out["RT_mutated_location"].iloc[0] == "[26, 38]"


def test_pridict_empty_rt_after_inverted_coords_does_not_crash():
    """Pad-drop can invert RTT on a deletion; Tm_NN must not IndexError."""
    df = pd.DataFrame(
        {
            "wt_sequence": ["A" * 54],
            "mut_sequence": ["A" * 44],
            "edit_len": [10],
            "type_sub": [False],
            "type_ins": [False],
            "type_del": [True],
            "protospacer_location_l": [30],
            "protospacer_location_r": [50],
            "pbs_location_l": [40],
            "pbs_location_r": [47],
            "rtt_location_l": [47],
            "rtt_location_r": [46],
            "lha_location_r": [47],
            "rha_location_l": [46],
            "rha_location_r": [46],
            "spcas9_score": [0.5],
        }
    )
    out = standardized_to_pridict_dataframe(df)
    assert len(out) == 1
    assert out["RT_mutated_location"].iloc[0] == "[47, 47]"
    assert float(out["RTlength"].iloc[0]) == 0.0
    assert out["Tm2"].iloc[0] == pytest.approx(0.0)


def test_pridict_correction_length_uses_unpadded_indel_delta():
    wt = "A" * 47
    mut = "A" * 57
    df = pd.DataFrame(
        {
            "wt_sequence": [wt],
            "mut_sequence": [mut],
            "edit_len": [99],
            "type_sub": [False],
            "type_ins": [True],
            "type_del": [False],
            "protospacer_location_l": [4],
            "protospacer_location_r": [24],
            "pbs_location_l": [14],
            "pbs_location_r": [21],
            "rtt_location_l": [21],
            "rtt_location_r": [40],
            "lha_location_r": [30],
            "rha_location_l": [29],
            "rha_location_r": [40],
            "spcas9_score": [0.5],
        }
    )
    out = standardized_to_pridict_dataframe(df)
    assert int(out["Correction_Length"].iloc[0]) == 10


def test_oped_schema_and_target_length():
    df = _standardized_df("edit_len")
    out = standardized_to_oped_dataframe(df)
    assert OPED_REQUIRED.issubset(out.columns)
    # Default: pass through full unpadded WT (no invented crop/pad).
    assert out["Target(47bp)"].str.len().tolist() == [120, 120]
    cropped = standardized_to_oped_dataframe(df, target_len=47)
    assert cropped["Target(47bp)"].str.len().eq(47).all()


def test_oped_pbs_from_wt_and_rt_from_mut():
    """PBS anneals to WT; the RT template is the edited Mut sequence."""
    wt = "A" * 20 + "GGGGGG" + "CCCCCCCC" + "A" * 46
    mut = "A" * 20 + "TTTTTT" + "AAAAAAAA" + "A" * 46
    df = pd.DataFrame(
        {
            "wt_sequence": [wt],
            "mut_sequence": [mut],
            "edit_len": [1],
            "type_sub": [True],
            "type_ins": [False],
            "type_del": [False],
            "protospacer_location_l": [4],
            "protospacer_location_r": [24],
            "pbs_location_l": [20],
            "pbs_location_r": [26],
            "rtt_location_l": [26],
            "rtt_location_r": [34],
            "lha_location_r": [30],
            "rha_location_l": [30],
            "rha_location_r": [34],
            "editing_efficiency": [0.5],
        }
    )
    out = standardized_to_oped_dataframe(df)
    assert out["PBS"].iloc[0] == "GGGGGG"
    assert out["RT"].iloc[0] == "AAAAAAAA"


def test_oped_rt_drops_alignment_pads():
    wt = "A" * 80
    mut = "A" * 26 + "CCNNCC" + "A" * 48
    df = pd.DataFrame(
        {
            "wt_sequence": [wt],
            "mut_sequence": [mut],
            "edit_len": [1],
            "type_sub": [True],
            "type_ins": [False],
            "type_del": [False],
            "protospacer_location_l": [4],
            "protospacer_location_r": [24],
            "pbs_location_l": [20],
            "pbs_location_r": [26],
            "rtt_location_l": [26],
            "rtt_location_r": [32],
            "lha_location_r": [30],
            "rha_location_l": [30],
            "rha_location_r": [32],
            "editing_efficiency": [0.5],
        }
    )
    out = standardized_to_oped_dataframe(df)
    assert out["RT"].iloc[0] == "CCCC"


def test_original_fold_unknown_is_nan():
    assert _coerce_original_fold(None, length=3).isna().all()
    partial = pd.Series([0.0, None, 2.0])
    coerced = _coerce_original_fold(partial, length=3)
    assert coerced.iloc[0] == 0.0
    assert pd.isna(coerced.iloc[1])
    assert coerced.iloc[2] == 2.0


def test_build_standardized_output_df_omits_fold_when_unknown():
    base = _standardized_df("edit_len")
    out = _build_standardized_output_df(
        group_id=base.index,
        type_sub=base["type_sub"],
        type_ins=base["type_ins"],
        type_del=base["type_del"],
        edit_len=base["edit_len"],
        wt_sequence=base["wt_sequence"],
        mut_sequence=base["mut_sequence"],
        protospacer_location_l=base["protospacer_location_l"],
        protospacer_location_r=base["protospacer_location_r"],
        pbs_location_l=base["pbs_location_l"],
        pbs_location_r=base["pbs_location_r"],
        rtt_location_l=base["rtt_location_l"],
        rtt_location_r=base["rtt_location_r"],
        lha_location_l=base["protospacer_location_l"],
        lha_location_r=base["lha_location_r"],
        rha_location_l=base["rha_location_l"],
        rha_location_r=base["rha_location_r"],
        spcas9_score=base["spcas9_score"],
        editing_efficiency=base["editing_efficiency"],
    )
    assert out["original_fold"].isna().all()


def test_pridict_conversion_drops_n_pads_instead_of_replacing_with_a():
    wt_aligned = "AAAANNCCCC"
    mut_aligned = "AAAAGGCCCC"
    df = pd.DataFrame(
        {
            "wt_sequence": [wt_aligned],
            "mut_sequence": [mut_aligned],
            "edit_len": [2],
            "type_sub": [False],
            "type_ins": [True],
            "type_del": [False],
            "protospacer_location_l": [0],
            "protospacer_location_r": [4],
            "pbs_location_l": [0],
            "pbs_location_r": [4],
            "rtt_location_l": [4],
            "rtt_location_r": [10],
            "lha_location_r": [4],
            "rha_location_l": [6],
            "rha_location_r": [10],
            "spcas9_score": [0.5],
        }
    )
    out = standardized_to_pridict_dataframe(df).iloc[0]
    assert out["wide_initial_target"] == "AAAACCCC"
    assert out["wide_mutated_target"] == "AAAAGGCCCC"
    assert out["wide_initial_target"] != "AAAAAACCCC"


def test_deepprime_wt74_crop_skips_indel_pads():
    spacer = "ATCGATCGATCGATCGATCG"
    wt = "ACGT" + spacer[:10] + ("N" * 3) + spacer[10:] + "AGG" + ("T" * 47)
    mut = "ACGT" + spacer[:10] + "GGG" + spacer[10:] + "AGG" + ("T" * 47)
    df = pd.DataFrame(
        {
            "wt_sequence": [wt],
            "mut_sequence": [mut],
            "edit_len": [3],
            "type_sub": [False],
            "type_ins": [True],
            "type_del": [False],
            "protospacer_location_l": [4],
            "protospacer_location_r": [27],
            "pbs_location_l": [8],
            "pbs_location_r": [21],
            "rtt_location_l": [21],
            "rtt_location_r": [40],
            "lha_location_r": [14],
            "rha_location_l": [17],
            "rha_location_r": [25],
            "spcas9_score": [1.0],
        }
    )
    out = standardized_to_deepprime_dataframe(df).iloc[0]
    assert len(out["WT74_On"]) == 74
    assert "N" not in out["WT74_On"][:30]
    assert out["Edited74_On"].count("X") >= 1


def test_optiprime_spacer_starts_at_zero_on_ps_pam_edit():
    spacer = "GTCATCTTAGTCATTACCTG"
    wt = spacer + "AGGTGTTCGTTGTAACTCATATAAACTGA"
    assert _locate_optiprime_protospacer(wt, spacer) == (0, 20)
    assert _locate_optiprime_protospacer(wt, "G" + spacer) == (0, 20)


def test_optiprime_conversion_drops_pads_from_pbs_rtt():
    spacer = "GTCATCTTAGTCATTACCTG"
    wt = spacer + "NNN" + "AGGTGTTC"
    mut = spacer + "GGG" + "AGGTGTTC"
    df = pd.DataFrame(
        {
            "wt_sequence": [wt],
            "mut_sequence": [mut],
            "edit_len": [3],
            "type_sub": [False],
            "type_ins": [True],
            "type_del": [False],
            "protospacer_location_l": [0],
            "protospacer_location_r": [20],
            "pbs_location_l": [10],
            "pbs_location_r": [17],
            "rtt_location_l": [17],
            "rtt_location_r": [28],
            "lha_location_r": [20],
            "rha_location_l": [23],
            "rha_location_r": [28],
            "editing_efficiency": [0.4],
        }
    )
    out = standardized_to_optiprime_dataframe(df).iloc[0]
    assert "N" not in out["pbs"]
    assert "N" not in out["rtt"]
    # Lib-MMR-style pl=0 windows get a 4 bp A-pad so OptiPrime's PS20 frame holds.
    assert out["full_unedited"].startswith("AAAA")
    assert out["full_unedited"][4:24] == spacer
    assert "N" not in out["full_unedited"][4:]
    assert out["scaffold_name"] == "OG_F+E"
    assert out["motif"] == "tevoPreQ1"
    assert out["cas9_type"] == "PEmax-Cas9"
    assert out["pe_type"] == "PE2"
    assert out["time"] == 5.0
    assert out["group"] == "Liu_HeLa"


def test_optiprime_assay_defaults_follow_study_context():
    spacer = "GTCATCTTAGTCATTACCTG"
    wt = "ACGT" + spacer + "AGGTGTTCGTTG"
    mut = "ACGT" + spacer[:10] + "G" + spacer[11:] + "AGGTGTTCGTTG"
    df = pd.DataFrame(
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
            "editing_efficiency": [0.2],
        }
    )
    deeppe = standardized_to_optiprime_dataframe(
        df, study="deeppe", dataset="deeppe_ht", cell_line="hek293t", pe_system="pe2"
    ).iloc[0]
    assert deeppe["group"] == "Liu_HEK293T"
    assert deeppe["cas9_type"] == "PE2-Cas9"
    assert deeppe["motif"] == "none"
    assert deeppe["scaffold_name"] == "SpCas9_OG"
    assert deeppe["full_unedited"].startswith("ACGT")

    hsu = standardized_to_optiprime_dataframe(
        df, study="optiprime", dataset="lib_mmr", cell_line="hela", pe_system="pe4"
    ).iloc[0]
    assert hsu["group"] == "Liu_HeLa"
    assert hsu["cas9_type"] == "PEmax-Cas9"
    assert hsu["motif"] == "tevoPreQ1"
    assert hsu["scaffold_name"] == "BlpI_F+E"
    assert hsu["pe_type"] == "PE4"
    assert hsu["time"] == 5.0

    mda = standardized_to_optiprime_dataframe(
        df, study="deeppe", dataset="deeppe_endo", cell_line="mda_mb_231", pe_system="pe2"
    ).iloc[0]
    assert mda["group"] == "Kim_MDA-MB-231"

    kim = standardized_to_optiprime_dataframe(
        df, study="deepprime", dataset="deepprime_ht", cell_line="hek293t", pe_system="pe2"
    ).iloc[0]
    assert kim["group"] == "Kim_HEK293T"
    assert kim["time"] == 7.0
    assert kim["scaffold_name"] == "SpCas9_OG"

    schwank = standardized_to_optiprime_dataframe(
        df, study="pridict1", dataset="library-1", cell_line="hek293t", pe_system="pe2"
    ).iloc[0]
    assert schwank["group"] == "Schwank_HEK293T"
    assert schwank["scaffold_name"] == "SpCas9_OG"
    assert schwank["motif"] == "tevoPreQ1"
    assert schwank["pe_type"] == "PE2"
    assert schwank["time"] == 7.0

    mlh1 = standardized_to_optiprime_dataframe(
        df, study="pridict1", dataset="library-2", cell_line="k562mlh1dn", pe_system="pe2"
    ).iloc[0]
    assert mlh1["group"] == "Schwank_K562"
    assert mlh1["pe_type"] == "PE4"
    assert mlh1["cas9_type"] == "PE2-Cas9"


def test_optiprime_time_uses_catalog_harvest_time_hours():
    spacer = "GTCATCTTAGTCATTACCTG"
    wt = "ACGT" + spacer + "AGGTGTTCGTTG"
    mut = "ACGT" + spacer[:10] + "G" + spacer[11:] + "AGGTGTTCGTTG"
    df = pd.DataFrame(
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
            "editing_efficiency": [0.2],
        }
    )
    cases = [
        ("anzalone", "anzalone-endo", "hek293t", "pe2", 72.0 / 24.0),
        ("fei", "fei-pe2-endo", "hek293t", "pe2", 120.0 / 24.0),
        ("minsepie", "library-insert-set12", "hek293t", "pe2", 120.0 / 24.0),
        ("minsepie", "library-insert-piggybac", "hap1", "pe2", 168.0 / 24.0),
        ("deeppe", "deeppe-ht", "hek293t", "pe2", 115.2 / 24.0),
        ("deeppe", "deeppe-endo", "hek293t", "pe2", 108.0 / 24.0),
        ("deeppe", "deeppe-endo", "hct116", "pe2", 115.2 / 24.0),
        ("deepprime", "deepprime-clinvar", "hek293t", "pe2", 192.0 / 24.0),
        ("deepprime", "deepprime-small", "hek293t", "pe2", 168.0 / 24.0),
        ("deepprime", "deepprime-off", "hek293t", "pe2", 240.0 / 24.0),
        ("pridict1", "library2-invivo", "liver_gfpplus", "pe2", 1176.0 / 24.0),
        ("pridict2", "library-diverse-invivo", "adv", "pe2", 1008.0 / 24.0),
        ("optiprime", "lib-mmr", "hek293t", "pe2", 72.0 / 24.0),
        ("optiprime", "lib-mmr", "hela", "pe2", 120.0 / 24.0),
    ]
    for study, dataset, cell_line, pe_system, expected_days in cases:
        out = standardized_to_optiprime_dataframe(
            df, study=study, dataset=dataset, cell_line=cell_line, pe_system=pe_system
        ).iloc[0]
        assert out["time"] == pytest.approx(expected_days), (study, dataset, cell_line)


def test_optiprime_synthetic_g21_is_lowercase():
    genomic = "ATCCCTTCTGCAGCACCAGG"  # starts with A, not G
    wt = "TTTT" + genomic + "ATCG"
    mut = wt
    df = pd.DataFrame(
        {
            "wt_sequence": [wt],
            "mut_sequence": [mut],
            "edit_len": [1],
            "type_sub": [True],
            "type_ins": [False],
            "type_del": [False],
            "protospacer_location_l": [4],
            "protospacer_location_r": [24],
            "pbs_location_l": [10],
            "pbs_location_r": [21],
            "rtt_location_l": [21],
            "rtt_location_r": [28],
            "editing_efficiency": [0.1],
        }
    )
    out = standardized_to_optiprime_dataframe(df, study="deeppe").iloc[0]
    assert out["spacer"].startswith("g")
    assert len(out["spacer"]) == 21


def test_optiprime_design_path_uses_gn19_spacer():
    genomic = "ATCCCTTCTGCAGCACCAGG"  # starts with A, not G
    wt = "TTTT" + genomic + "ATCG"
    mut = wt
    df = pd.DataFrame(
        {
            "wt_sequence": [wt],
            "mut_sequence": [mut],
            "edit_len": [1],
            "type_sub": [True],
            "type_ins": [False],
            "type_del": [False],
            "protospacer_location_l": [4],
            "protospacer_location_r": [24],
            "pbs_location_l": [10],
            "pbs_location_r": [21],
            "rtt_location_l": [21],
            "rtt_location_r": [28],
            "editing_efficiency": [0.1],
        }
    )
    out = standardized_to_optiprime_dataframe(df).iloc[0]
    assert out["spacer"] == "g" + genomic[1:].replace("T", "U")
    assert len(out["spacer"]) == 20
    assert out["group"] == "Liu_HeLa"
    assert out["scaffold_name"] == "OG_F+E"


def test_optiprime_5g_spacer_uses_genomic_20mer_with_upstream():
    genomic = "CAGGCACCCCGACTATGATG"
    wt = "ACGT" + genomic + "AGGTGTTC"
    assert _locate_optiprime_protospacer(wt, "G" + genomic) == (4, 24)
    assert wt[4:24] == genomic


def test_optiprime_homology_arm_bounds_rtt():
    mut = "G" * 17 + "ACGT" + "ACGTACGTACGTAC" + "TTTTTTTT"
    end = _optiprime_homology_end(
        mut,
        nick=17,
        edit_pos=17,
        edit_len=4,
        type_del=False,
        homology_arm="ACGTACGTACGTAC",
    )
    assert end == 17 + 4 + 14
    assert end < len(mut)


def test_optiprime_rha_bounds_match_author_arm_for_silent_subs():
    from pe_db.studies.optiprime import _optiprime_rha_bounds

    # Pathogenic + silent SNP: mismatches at 17 and 20 → PE-core span edit_len=4.
    # Layout: nick@17, mismatches@17 and@20, author HA starts@25.
    wt = "G" * 17 + "AAAA" + "ACGT" + "TTTTAAAA" + "CCCC"
    mut_list = list(wt)
    mut_list[17] = "T"
    mut_list[20] = "G"
    ha = "TTTTAAAA"
    mut = "".join(mut_list)
    assert mut[25:33] == ha

    left, right = _optiprime_rha_bounds(
        mut,
        nick=17,
        edit_pos=17,
        edit_len=4,
        type_del=False,
        homology_arm=ha,
        wt_sequence=wt,
        type_sub=True,
    )
    assert (left, right) == (25, 33)
    assert right - left == len(ha)


def test_deepprime_left_pads_when_spacer_starts_at_zero():
    spacer = "GTCATCTTAGTCATTACCTG"
    wt = spacer + "AGG" + ("T" * 40)
    mut = spacer + "AGG" + ("C" * 40)
    df = pd.DataFrame(
        {
            "wt_sequence": [wt],
            "mut_sequence": [mut],
            "edit_len": [1],
            "type_sub": [True],
            "type_ins": [False],
            "type_del": [False],
            "protospacer_location_l": [0],
            "protospacer_location_r": [20],
            "pbs_location_l": [7],
            "pbs_location_r": [17],
            "rtt_location_l": [17],
            "rtt_location_r": [31],
            "lha_location_r": [20],
            "rha_location_l": [21],
            "rha_location_r": [31],
            "spcas9_score": [1.0],
        }
    )
    out = standardized_to_deepprime_dataframe(df).iloc[0]
    assert out["WT74_On"][:4] == "NNNN"
    assert out["WT74_On"][4:24] == spacer


def test_oped_uses_full_wt_without_inventing_flanks():
    spacer = "GTCATCTTAGTCATTACCTG"
    wt = spacer + "AGG" + ("T" * 16)
    mut = spacer + "AGG" + ("C" * 16)
    df = pd.DataFrame(
        {
            "wt_sequence": [wt],
            "mut_sequence": [mut],
            "edit_len": [1],
            "type_sub": [True],
            "type_ins": [False],
            "type_del": [False],
            "protospacer_location_l": [0],
            "protospacer_location_r": [20],
            "pbs_location_l": [7],
            "pbs_location_r": [17],
            "rtt_location_l": [17],
            "rtt_location_r": [27],
            "lha_location_r": [20],
            "rha_location_l": [21],
            "rha_location_r": [27],
            "editing_efficiency": [0.4],
        }
    )
    out = standardized_to_oped_dataframe(df)
    assert out["Target(47bp)"].iloc[0] == wt
    assert not out["Target(47bp)"].str.startswith("AAAA").any()


# --- Unmeasured efficiency labels -------------------------------------------
# An edit that was never measured in a cell line is not an edit with efficiency
# zero. Standardization drops those rows; converters must not resurrect them by
# substituting 0.0, or a model would be trained to predict zero for them.


def test_standardization_drops_rows_without_efficiency_measurement():
    df = _standardized_df()
    df.loc[0, "editing_efficiency"] = None

    kept, n_dropped = _drop_unmeasured_efficiency_rows(df, label="unit/test")

    assert n_dropped == 1
    assert len(kept) == 1
    assert kept["editing_efficiency"].tolist() == [0.7]
    # Index is reset so positional column attachment downstream stays valid.
    assert kept.index.tolist() == [0]


def test_standardization_keeps_genuine_zero_efficiency():
    df = _standardized_df()
    df["editing_efficiency"] = [0.0, 0.7]

    kept, n_dropped = _drop_unmeasured_efficiency_rows(df, label="unit/test")

    assert n_dropped == 0
    assert kept["editing_efficiency"].tolist() == [0.0, 0.7]


def test_standardization_efficiency_drop_is_noop_without_the_column():
    df = _standardized_df().drop(columns=["editing_efficiency"])

    kept, n_dropped = _drop_unmeasured_efficiency_rows(df, label="unit/test")

    assert n_dropped == 0
    assert len(kept) == 2


@pytest.mark.parametrize(
    "converter, label_column",
    [
        (standardized_to_deepprime_dataframe, "Efficiency"),
        (standardized_to_oped_dataframe, "Efficiency"),
        (standardized_to_pridict_dataframe, "averageedited"),
        (standardized_to_optiprime_dataframe, "edited_frac"),
    ],
)
def test_converters_do_not_impute_missing_efficiency_as_zero(converter, label_column):
    df = _standardized_df()
    df.loc[0, "editing_efficiency"] = None

    out = converter(df)

    assert label_column in out.columns
    assert out[label_column].isna().sum() == 1, (
        f"{label_column} must stay NaN so model wrappers can reject the row"
    )
    assert not (out[label_column] == 0.0).any()
