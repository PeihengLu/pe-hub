"""Explicit PE-Hub -> OptiPrime translation tables.

All OptiPrime-specific strings (scaffold keys, Cas9/PAM identifiers, motif
names, trained ``{lab}_{cell}`` group keys, and calendar-day ``time``) are
isolated in this module at the OptiPrime plugin boundary.  Core PE-Hub schemas,
catalogs, APIs, and manifests use PE-Hub's own canonical naming.
"""
from __future__ import annotations

import logging
from typing import Any, Mapping, Optional

from pe_common.cell_lines import canonical_cell_line

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PE-Hub canonical values -> OptiPrime vendor strings
# ---------------------------------------------------------------------------

# PE-Hub catalog scaffold_name (services/pe-db/pe_db/catalog/scaffolds.py)
# -> OptiPrime SCAFFOLDS key (vendor/models/optiprime/scripts/pe/pe_constants.py).
SCAFFOLD_MAP: dict[str, str] = {
    "SpCas9 (WT)": "SpCas9_OG",
    "F+E": "OG_F+E",
    "F+E (GC)": "GC_F+E",
    "F+E (BlpI)": "BlpI_F+E",
    # Koeppel et al. 2023 ST6 custom variant (BlpI F+E + SL2 substitution):
    # OptiPrime has no dedicated constraint for the SL2 mutation; BlpI_F+E is
    # the closest sequence match (shares the T13A BlpI site).
    "F+E (BlpI, SL2-var)": "BlpI_F+E",
}

# Case-insensitive lookup for PE-Hub scaffold names (including legacy catalog
# labels so older saved configs remain readable without silent mis-mapping).
_SCAFFOLD_LOOKUP: dict[str, str] = {
    **{k.strip().lower(): v for k, v in SCAFFOLD_MAP.items()},
    "conventional": "SpCas9_OG",
    "optimized": "GC_F+E",
    "minsepie 18nt insertion": "OG_F+E",
    "minsepie codon variant": "BlpI_F+E",
    "optiprime blpi f+e": "BlpI_F+E",
}

# PE-Hub cas9_variant -> OptiPrime cas9_type.
CAS9_VARIANT_MAP: dict[str, str] = {
    "pe2_cas9": "PE2-Cas9",
    "pemax_cas9": "PEmax-Cas9",
    "pe6e_cas9": "PE6e-Cas9",
    "pe6f_cas9": "PE6f-Cas9",
    "pe6g_cas9": "PE6g-Cas9",
}

# PE-Hub pam_variant -> OptiPrime cas9_pam (HT-PAMDA.csv columns).
PAM_VARIANT_MAP: dict[str, str] = {
    "sp_ngg": "SpNGG",
    "sp_ng": "SpNG",
    "sp_nrch": "SpNRCH",
    "sp_nrth": "SpNRTH",
    "sp_nrrh": "SpNRRH",
    "sp_g": "SpG",
    "sp_ry": "SpRY",
    "sp_vrqr": "SpVRQR",
    "sp_vqr": "SpVQR",
    "sp_vrer": "SpVRER",
}

# PE-Hub peg_motif -> OptiPrime motif.
MOTIF_MAP: dict[str, str] = {
    "none": "none",
    "tevopreq1": "tevoPreQ1",
}

# PE-Hub pe_system -> OptiPrime pe_type (binary MMR switch: PE2 vs PE4).
PE_SYSTEM_TO_MMR_MODE: dict[str, str] = {
    "pe2": "PE2",
    "pe2max": "PE2",
    "pe2max_e": "PE2",
    "pe2_nrch": "PE2",
    "pe4": "PE4",
    "pe4max": "PE4",
    "pe4max_e": "PE4",
}

# MLH1-deficient cell lines suppress MMR even when catalogued under PE2.
MMR_DEFICIENT_CELL_LINES: frozenset[str] = frozenset({
    "k562mlh1dn",
    "hek293tmlh1dn",
    "u2osmlh1dn",
})

# Exact (PE-Hub study, canonical cell_line) -> trained OptiPrime group_factor key.
# Every ODE rate is scaled by exp(group_factor[group]); unknown keys silently
# receive factor 0 in OptiPrime, so every mapping here must be one of the 12
# trained checkpoint keys.
GROUP_MAP: dict[tuple[str, str], str] = {
    ("optiprime", "hek293t"): "Liu_HEK293T",
    ("optiprime", "hela"): "Liu_HeLa",
    ("deepprime", "hek293t"): "Kim_HEK293T",
    ("deepprime", "hela"): "Kim_HeLa",
    ("deepprime", "a549"): "Kim_A549",
    ("deepprime", "dld1"): "Kim_DLD1",
    ("deepprime", "hct116"): "Kim_HCT116",
    ("deepprime", "mda_mb_231"): "Kim_MDA-MB-231",
    ("deepprime", "nih3t3"): "Kim_NIH3T3",
    ("pridict1", "hek293t"): "Schwank_HEK293T",
    ("pridict1", "hek293tmlh1dn"): "Schwank_HEK293T",
    ("pridict1", "k562"): "Schwank_K562",
    ("pridict1", "k562mlh1dn"): "Schwank_K562",
    ("pridict1", "u2os"): "Schwank_U2OS",
    ("pridict1", "u2osmlh1dn"): "Schwank_U2OS",
    ("pridict2", "hek293t"): "Schwank_HEK293T",
    ("pridict2", "k562"): "Schwank_K562",
    ("pridict2", "k562mlh1dn"): "Schwank_K562",
    ("pridict2", "u2os"): "Schwank_U2OS",
}

# Explicit fallback when study is None (interactive design / ad-hoc convert) or
# not in GROUP_MAP.  Matches Hsu's trained keys per cell line.
CELL_LINE_DEFAULT_GROUP: dict[str, str] = {
    "hek293t": "Liu_HEK293T",
    "hek293tmlh1dn": "Liu_HEK293T",
    "hela": "Liu_HeLa",
    "a549": "Kim_A549",
    "dld1": "Kim_DLD1",
    "hct116": "Kim_HCT116",
    "mda_mb_231": "Kim_MDA-MB-231",
    "nih3t3": "Kim_NIH3T3",
    "k562": "Schwank_K562",
    "k562mlh1dn": "Schwank_K562",
    "u2os": "Schwank_U2OS",
    "u2osmlh1dn": "Schwank_U2OS",
}

DEFAULT_FALLBACK_GROUP = "Liu_HEK293T"

# Default PE-Hub canonical context for interactive design / ad-hoc conversion
# (mirrors Hsu DESIGN_PE defaults: HeLa, PE2, PEmax-Cas9, SpNGG, F+E,
# tevopreQ1, 120 h = 5.0 calendar days -> 4.0 d active ODE exposure).
DESIGN_DEFAULTS: dict[str, Any] = {
    "cell_line": "hela",
    "pe_system": "pe2",
    "scaffold_name": "F+E",
    "cas9_variant": "pemax_cas9",
    "pam_variant": "sp_ngg",
    "peg_motif": "tevopreq1",
    "harvest_time_hours": 120.0,
    "linker": "",
}


def _norm_key(value: Optional[str]) -> str:
    return str(value or "").strip().lower().replace("-", "_")


def translate_scaffold(scaffold_name: str) -> str:
    key = str(scaffold_name).strip().lower()
    translated = _SCAFFOLD_LOOKUP.get(key)
    if translated is None:
        raise ValueError(
            f"Unknown PE-Hub scaffold_name for OptiPrime: {scaffold_name!r}. "
            f"Supported: {sorted(SCAFFOLD_MAP.keys())}"
        )
    return translated


def translate_cas9_variant(cas9_variant: str) -> str:
    key = str(cas9_variant or "").strip().lower()
    translated = CAS9_VARIANT_MAP.get(key)
    if translated is None:
        raise ValueError(
            f"Unknown PE-Hub cas9_variant for OptiPrime: {cas9_variant!r}. "
            f"Supported: {sorted(CAS9_VARIANT_MAP.keys())}"
        )
    return translated


def translate_pam_variant(pam_variant: str) -> str:
    key = str(pam_variant or "").strip().lower()
    translated = PAM_VARIANT_MAP.get(key)
    if translated is None:
        raise ValueError(
            f"Unknown PE-Hub pam_variant for OptiPrime: {pam_variant!r}. "
            f"Supported: {sorted(PAM_VARIANT_MAP.keys())}"
        )
    return translated


def translate_peg_motif(peg_motif: str) -> str:
    key = _norm_key(peg_motif)
    translated = MOTIF_MAP.get(key)
    if translated is None:
        raise ValueError(
            f"Unknown PE-Hub peg_motif for OptiPrime: {peg_motif!r}. "
            f"Supported: {sorted(MOTIF_MAP.keys())}"
        )
    return translated


def translate_pe_type(
    pe_system: Optional[str],
    cell_line: Optional[str] = None,
) -> str:
    cell_key = canonical_cell_line(cell_line or "")
    if cell_key in MMR_DEFICIENT_CELL_LINES or "mlh1" in cell_key:
        return "PE4"
    pe_key = _norm_key(pe_system)
    if pe_key in PE_SYSTEM_TO_MMR_MODE:
        return PE_SYSTEM_TO_MMR_MODE[pe_key]
    if "pe4" in pe_key or "mlh1" in pe_key:
        return "PE4"
    return "PE2"


def translate_group(
    study: Optional[str],
    cell_line: Optional[str],
) -> str:
    study_key = _norm_key(study)
    cell_key = canonical_cell_line(cell_line or "")
    if study_key and cell_key:
        exact = GROUP_MAP.get((study_key, cell_key))
        if exact is not None:
            return exact
    if cell_key in CELL_LINE_DEFAULT_GROUP:
        group = CELL_LINE_DEFAULT_GROUP[cell_key]
        if study_key:
            logger.debug(
                "OptiPrime group fallback for (%s, %s) -> %s",
                study_key,
                cell_key,
                group,
            )
        return group
    if cell_key:
        logger.warning(
            "OptiPrime has no trained group_factor for cell_line=%r (study=%r); "
            "falling back to %s",
            cell_line,
            study,
            DEFAULT_FALLBACK_GROUP,
        )
    return DEFAULT_FALLBACK_GROUP


def translate_harvest_time_hours(harvest_time_hours: float) -> float:
    hours = float(harvest_time_hours)
    if hours <= 24.0:
        raise ValueError(
            f"OptiPrime requires harvest_time_hours > 24.0 (got {hours}); "
            "the ODE subtracts 1 day (24 h) for expression lag."
        )
    return hours / 24.0


def translate_assay_context(assay_context: Mapping[str, Any]) -> dict[str, Any]:
    """Translate a PE-Hub canonical assay_context dict to OptiPrime fields."""
    merged = {**DESIGN_DEFAULTS, **{k: v for k, v in assay_context.items() if v is not None}}
    study = merged.get("study")
    cell_line = merged.get("cell_line")
    pe_system = merged.get("pe_system")

    result: dict[str, Any] = {
        "scaffold_name": translate_scaffold(str(merged["scaffold_name"])),
        "motif": translate_peg_motif(str(merged["peg_motif"])),
        "cas9_type": translate_cas9_variant(str(merged["cas9_variant"])),
        "cas9_pam": translate_pam_variant(str(merged["pam_variant"])),
        "pe_type": translate_pe_type(pe_system, cell_line),
        "time": translate_harvest_time_hours(float(merged["harvest_time_hours"])),
        "group": translate_group(study, cell_line),
    }
    linker = merged.get("linker")
    if linker is not None and str(linker) != "":
        result["linker"] = str(linker)
    return result
