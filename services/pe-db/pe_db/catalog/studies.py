"""Static study and dataset metadata for the PE Database catalog.

Should be refactored to be more extensible if the study count grows.
"""

from __future__ import annotations

from datetime import date
from typing import Optional

from .records import DatasetRecord, StudyRecord, canonical_dataset_name as _canonical_dataset_name


STUDY_REGISTRY: tuple[StudyRecord, ...] = (
    StudyRecord(
        key="deepprime",
        display_name="DeepPrime",
        publication_date=date(2023, 4, 20),
        authors="Yu et al.",
    ),
    StudyRecord(
        key="pridict1",
        display_name="PRIDICT1",
        publication_date=date(2023, 8, 1),
        authors="Mathis et al.",
    ),
    StudyRecord(
        key="pridict2",
        display_name="PRIDICT2",
        publication_date=date(2024, 6, 1),
        authors="Mathis et al.",
    ),
    StudyRecord(
        key="minsepie",
        display_name="MinsePIE",
        publication_date=date(2023, 2, 16),
        authors="Koeppel et al.",
    ),
    StudyRecord(
        key="deeppe",
        display_name="DeepPE",
        publication_date=date(2021, 2, 1),
        authors="Kim et al.",
    ),
    StudyRecord(
        key="optiprime",
        display_name="OptiPrime",
        publication_date=date(2026, 8, 12),
        authors="Hsu et al.",
    ),
    StudyRecord(
        key="anzalone",
        display_name="Anzalone 2019",
        publication_date=date(2019, 10, 21),
        authors="Anzalone et al.",
    ),
    StudyRecord(
        key="fei",
        display_name="Fei 2025",
        publication_date=date(2025, 1, 2),
        authors="Fei et al.",
    ),
)

_DEEPPE_HT_DESCRIPTION = (
    "High-throughput PE2 library 1 (G→C at RTT position +5); lentiviral pegRNA/target "
    "reporters in HEK293T (~43k pegRNAs; HT-training and HT-test splits)."
)

DATASET_REGISTRY: tuple[DatasetRecord, ...] = (
    DatasetRecord(
        study_key="deepprime",
        name="deepprime-clinvar",
        description=(
            "ClinVar-variant pegRNA–target library (~259k pairs). Lentiviral cassette "
            "at unmapped genomic sites; editing is read from the cassette amplicon."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="lentiviral",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="integrated_unmapped",
        harvest_time_hours=192.0,  # Yu et al. 2023 Cell: 8 d post-transduction
        standardizable=True,
    ),
    DatasetRecord(
        study_key="deepprime",
        name="deepprime-small",
        description=(
            "Multi cell line / PE-system fine-tuning subsets (DeepPrime-FT). "
            "Same lentiviral pegRNA–target cassette as the ClinVar library; landing sites unmapped."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="lentiviral",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="integrated_unmapped",
        harvest_time_hours=168.0,  # Yu et al. 2023 Cell: 7 d post-transduction
        standardizable=True,
    ),
    DatasetRecord(
        study_key="deepprime",
        name="deepprime-off",
        description=(
            "Off-target mismatch library (DeepPrime-Off); lentiviral mismatch cassettes, landing sites unmapped. "
            "HEK293T PE2 sheet is fully sequence-standardized; PE4max-LM mismatch-only "
            "sheet is not yet sequence-complete."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="lentiviral",
        edit_scope="off_target",
        experimental_method="in_vitro",
        target_context="integrated_unmapped",
        harvest_time_hours=240.0,  # Yu et al. 2023 Cell: 10 d post-transduction
        standardizable=True,
    ),
    DatasetRecord(
        study_key="deepprime",
        name="deepprime-off-subpool",
        description=(
            "Off-target library sub-pools; lentiviral mismatch cassettes, landing sites unmapped."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="lentiviral",
        edit_scope="off_target",
        experimental_method="in_vitro",
        target_context="integrated_unmapped",
        harvest_time_hours=240.0,  # Yu et al. 2023 Cell: 10 d post-transduction
        standardizable=False,
        partial=True,
    ),
    DatasetRecord(
        study_key="pridict1",
        name="library1",
        description=(
            "PRIDICT1 self-targeting lentiviral HTS (~92k pegRNAs): each construct "
            "pairs a pegRNA with its target cassette. The cassette is integrated; the amplicon does not record where."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="integrated_unmapped",
        harvest_time_hours=168.0,  # Mathis et al. 2023: 7 d post-transfection
        standardizable=True,
    ),
    DatasetRecord(
        study_key="pridict1",
        name="library2",
        description=(
            "PRIDICT1 disease-block subscreen (~1.9k pegRNAs): pathogenic-variant "
            "pegRNAs in lentiviral self-targeting reporters across HEK293T, U2OS, "
            "and K562 (PE2 / PEmax; MMR-proficient and K562/U2OS/HEK MLH1−/− lines)."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="integrated_unmapped",
        harvest_time_hours=168.0,  # Mathis et al. 2023: 7 d post-transfection
        standardizable=True,
    ),
    DatasetRecord(
        study_key="pridict1",
        name="library2-invivo",
        description=(
            "Library 2 cassettes injected as lentivirus into neonatal mouse liver with "
            "adenoviral PE2. GFP+ hepatocytes were sequenced from the cassette; landing sites were not mapped."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="adenovirus",
        edit_scope="on_target",
        experimental_method="in_vivo",
        target_context="integrated_unmapped",
        harvest_time_hours=1176.0,  # Mathis et al. 2023: 7 weeks (49 d) post-injection
        standardizable=True,
    ),
    DatasetRecord(
        study_key="pridict1",
        name="endogenous",
        description=(
            "Arrayed pegRNA validation at ~45 native genomic loci in HEK293T and K562 "
            "(supplementary endogenous table; PE2 plasmid transfection)."
        ),
        pegRNA_delivery_method="plasmid_transfection",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="native_locus",
        harvest_time_hours=168.0,  # Mathis et al. 2023: 7 d post-transfection
        standardizable=False,
        partial=True,
    ),
    DatasetRecord(
        study_key="pridict2",
        name="library-diverse",
        description=(
            "PRIDICT2 diverse edit-type library (HEK293T, K562, K562 MLH1−/−); "
            "same self-targeting lentiviral reporter format as PRIDICT1."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="integrated_unmapped",
        harvest_time_hours=168.0,  # Mathis et al. 2024: 7 d post-transfection
        standardizable=True,
    ),
    DatasetRecord(
        study_key="pridict2",
        name="library-diverse-invivo",
        description=(
            "Library-Diverse cassettes delivered to mouse liver by integrating AAV/Sleeping Beauty, "
            "with adenoviral PE. Editing was read from the cassette; landing sites were not mapped."
        ),
        pegRNA_delivery_method="aav_sleeping_beauty",
        pe_delivery_method="adenovirus",
        edit_scope="on_target",
        experimental_method="in_vivo",
        target_context="integrated_unmapped",
        harvest_time_hours=1008.0,  # Mathis et al. 2024: 6 weeks (42 d) post-injection
        standardizable=True,
    ),
    DatasetRecord(
        study_key="pridict2",
        name="trip-analysis",
        description=(
            "TRIP survey in K562: one pegRNA edits the same piggyBac reporter at mapped "
            "insertions (supplementary table 12; Fig. 3 / Ext. Fig. 4–5; PE2). "
            "Chromatin values are ENCODE tracks assigned to those coordinates."
        ),
        pegRNA_delivery_method="plasmid_transfection",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="integrated_mapped",
        harvest_time_hours=168.0,  # Mathis et al. 2024: 7 d post-electroporation
        standardizable=False,
        partial=True,
    ),
    DatasetRecord(
        study_key="minsepie",
        name="library-insert-set12",
        description=(
            "Set 1 and Set 2 pooled insertion screens (Koeppel et al. 2023): "
            "lentiviral pegRNA with conventional scaffold, 13-nt PBS and 34-nt HA; "
            "PE2/PE3 or epegRNA by plasmid transfection in HEK293T (and rc)."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="native_locus",
        harvest_time_hours=120.0,  # Koeppel et al. 2023: 5 d post-transfection
        standardizable=True,
    ),
    DatasetRecord(
        study_key="minsepie",
        name="library-insert-18nt",
        description=(
            "18-nt insertion libraries at HEK3 and five nearby sites (HEK3-S2–S6); "
            "custom MinSePIE improved scaffold, 13-nt PBS and 15-nt HA."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="native_locus",
        harvest_time_hours=120.0,  # Koeppel et al. 2023: 5 d post-transfection
        standardizable=True,
    ),
    DatasetRecord(
        study_key="minsepie",
        name="library-insert-codon-variant",
        description=(
            "Codon-variant (barnacle) library tagging ACTB, LMNB1, NOLC1, RNF2 and TP53; "
            "custom MinSePIE codon-optimization scaffold with in-frame +6 insertions."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="native_locus",
        harvest_time_hours=120.0,  # Koeppel et al. 2023: 5 d post-transfection
        standardizable=True,
    ),
    DatasetRecord(
        study_key="minsepie",
        name="library-insert-codon-hek3",
        description=(
            "Codon-variant library inserts at the HEK3 validation locus (barnacle screen); "
            "same codon-optimization scaffold as other codon-variant oligos, HEK3 spacer/PBS/HA."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="native_locus",
        harvest_time_hours=120.0,  # Koeppel et al. 2023: 5 d post-transfection
        standardizable=True,
    ),
    DatasetRecord(
        study_key="deeppe",
        name="deeppe-ht",
        description=_DEEPPE_HT_DESCRIPTION,
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="integrated_unmapped",
        harvest_time_hours=115.2,  # Kim et al. 2021: 4.8 d post-transfection
        standardizable=True,
    ),
    DatasetRecord(
        study_key="deeppe",
        name="deeppe-type",
        description=(
            "DeepPE library 2 edit-type subset (lentiviral reporters in HEK293T; "
            "type-training and type-test splits)."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="integrated_unmapped",
        harvest_time_hours=115.2,  # Kim et al. 2021: 4.8 d post-transfection
        standardizable=True,
    ),
    DatasetRecord(
        study_key="deeppe",
        name="deeppe-position",
        description=(
            "DeepPE library 2 edit-position subset (lentiviral reporters in HEK293T; "
            "position-training and position-test splits)."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="integrated_unmapped",
        harvest_time_hours=115.2,  # Kim et al. 2021: 4.8 d post-transfection
        standardizable=True,
    ),
    DatasetRecord(
        study_key="deeppe",
        name="deeppe-endo",
        description=(
            "Arrayed pegRNA validation at endogenous genomic loci (PE2 plasmid "
            "transfection); editing_efficiency averaged over BR1–BR2 and TR1–TR2."
        ),
        pegRNA_delivery_method="plasmid_transfection",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="native_locus",
        harvest_time_hours=108.0,  # Kim et al. 2021: 4.5 d (Endo-BR1/BR2)
        standardizable=True,
    ),
    DatasetRecord(
        study_key="optiprime",
        name="lib-mmr",
        description=(
            "Lib-MMR primary library (~9,964 pegRNAs) targeting 200 exonic sites with "
            "diverse edit types (substitutions, insertions, deletions, PAM edits); "
            "excludes 36 endogenous-site positive controls. Lentiviral pegRNA–target "
            "reporter library (MOI < 0.3) with PE2/PE4 plasmid transfection in HEK293T "
            "and HeLa (PEmax-Cas9, tevoPreQ1 epegRNA)."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="integrated_unmapped",
        harvest_time_hours=72.0,  # Hsu et al. 2026: 3 d HEK293T (5 d HeLa override)
        standardizable=True,
    ),
    DatasetRecord(
        study_key="optiprime",
        name="lib-mmr-controls",
        description=(
            "Lib-MMR endogenous-site positive controls (36 pegRNAs previously used to "
            "edit RNF2, FANCF, HEK3, APOE, HBB, CDKL5, PRNP, HEXA). Assayed in the same "
            "lentiviral pegRNA–target reporter screen as Lib-MMR (not arrayed endogenous "
            "locus editing); PE2/PE4 plasmid transfection in HEK293T and HeLa."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="integrated_unmapped",
        harvest_time_hours=72.0,  # Hsu et al. 2026: 3 d HEK293T (5 d HeLa override)
        standardizable=True,
    ),
    DatasetRecord(
        study_key="optiprime",
        name="lib-cv",
        description=(
            "Lib-CV: 10,406 pegRNAs correcting 944 ClinVar pathogenic variants with "
            "up to 9 silent edit combinations; lentiviral pegRNA–target reporter library "
            "(MOI < 0.3) with PE2/PE4 plasmid transfection in HEK293T and HeLa "
            "(PEmax-Cas9, tevoPreQ1 epegRNA)."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="integrated_unmapped",
        harvest_time_hours=72.0,  # Hsu et al. 2026: 3 d HEK293T (5 d HeLa override)
        standardizable=True,
    ),
    DatasetRecord(
        study_key="minsepie",
        name="library-insert-piggybac",
        description=(
            "Set 1 pooled insertion screen in HAP1 and HAP1 ΔMLH1 with dox-inducible "
            "PE2 integrated via PiggyBac (Koeppel et al. 2023)."
        ),
        pegRNA_delivery_method="lentiviral",
        pe_delivery_method="piggybac",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="native_locus",
        harvest_time_hours=168.0,  # Koeppel et al. 2023: 7 d post dox induction
        standardizable=True,
    ),
    DatasetRecord(
        study_key="anzalone",
        name="anzalone-endo",
        description=(
            "Arrayed endogenous pegRNA validation from Anzalone et al. 2019, reformatted "
            "by Li et al. (Easy-Prime): PE2 (n=199) and PE3 (n=278) in HEK293T. "
            "Exported as DeepPrime 74 bp wide targets from Easy-Prime amplicons."
            "Frequently used as an external validation set for published predictors."
        ),
        pegRNA_delivery_method="plasmid_transfection",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="native_locus",
        harvest_time_hours=72.0,  # Anzalone et al. 2019 Nature: 3 d post-transfection
        standardizable=True,
    ),
    DatasetRecord(
        study_key="fei",
        name="fei-pe2-endo",
        description=(
            "Arrayed endogenous PE2 verification from Fei et al. 2025 Fig. 2b: ten "
            "genomic edits in HEK293T with paired standard pegRNA (ST) and N3–N11 "
            "mpegRNA variants (n=97). Retained as an external validation set for "
            "protospacer–PBS secondary-structure effects; not a training library."
        ),
        pegRNA_delivery_method="plasmid_transfection",
        pe_delivery_method="plasmid_transfection",
        edit_scope="on_target",
        experimental_method="in_vitro",
        target_context="native_locus",
        harvest_time_hours=120.0,  # Fei et al. 2025: 24 h + 4 d puromycin = 5 d
        standardizable=True,
    ),
)

# Per-(study, dataset, cell_line) harvest-time overrides in hours when cell lines
# within the same dataset were harvested on different schedules.
_DATASHEET_HARVEST_TIME_OVERRIDES_HOURS: dict[tuple[str, str, str], float] = {
    ("optiprime", "lib-mmr", "hela"): 120.0,           # Hsu et al. 2026: 5 d HeLa
    ("optiprime", "lib-mmr-controls", "hela"): 120.0,  # Hsu et al. 2026: 5 d HeLa
    ("optiprime", "lib-cv", "hela"): 120.0,            # Hsu et al. 2026: 5 d HeLa
    # DeepPE HCT116 and MDA-MB-231 sheets use the integrated-target HT protocol (4.8 d).
    ("deeppe", "deeppe-endo", "hct116"): 115.2,
    ("deeppe", "deeppe-endo", "mda_mb_231"): 115.2,
    # Legacy export path if PRIDICT2 AdV in vivo rows live under library-diverse.
    ("pridict2", "library-diverse", "adv"): 1008.0,
}

_STUDY_BY_KEY = {study.key: study for study in STUDY_REGISTRY}
_DATASET_BY_KEY = {
    (d.study_key, _canonical_dataset_name(d.name)): d for d in DATASET_REGISTRY
}


def get_study_record(study_key: str) -> Optional[StudyRecord]:
    return _STUDY_BY_KEY.get(study_key.strip().lower())


def get_dataset_record(study_key: str, dataset_name: str) -> Optional[DatasetRecord]:
    return _DATASET_BY_KEY.get(
        (study_key.strip().lower(), _canonical_dataset_name(dataset_name))
    )


def resolve_harvest_time_hours(
    study_key: Optional[str],
    dataset_name: Optional[str] = None,
    cell_line: Optional[str] = None,
    pe_system: Optional[str] = None,
) -> Optional[float]:
    """Return published harvest/incubation time in hours for a datasheet or dataset."""
    del pe_system  # reserved for future PE-system-specific schedules
    if not study_key:
        return None
    study = str(study_key).strip().lower()
    cell = str(cell_line or "").strip().lower().replace("-", "_")
    if dataset_name:
        dataset = _canonical_dataset_name(dataset_name)
        override = _DATASHEET_HARVEST_TIME_OVERRIDES_HOURS.get((study, dataset, cell))
        if override is not None:
            return override
        record = get_dataset_record(study, dataset)
        if record is not None and record.harvest_time_hours is not None:
            return record.harvest_time_hours
    # Study-level fallback when dataset is omitted or non-canonical (e.g. ad-hoc calls).
    if study == "optiprime":
        return 120.0 if cell == "hela" else 72.0
    study_hours = [
        d.harvest_time_hours
        for d in DATASET_REGISTRY
        if d.study_key == study and d.harvest_time_hours is not None
    ]
    if study_hours and len(set(study_hours)) == 1:
        return study_hours[0]
    return None


def resolve_assay_context(
    study_key: Optional[str],
    dataset_name: Optional[str] = None,
    cell_line: Optional[str] = None,
    pe_system: Optional[str] = None,
    *,
    scaffold_id: Optional[int] = None,
    scaffold_name: Optional[str] = None,
) -> dict[str, object]:
    """Return PE-Hub canonical assay metadata for a catalog datasheet/study.

    Uses PE-Hub's own vocabulary (``scaffold_name`` from ``scaffolds.py``,
    ``cas9_variant``, ``pam_variant``, ``peg_motif``, ``harvest_time_hours``)
    so model-specific format converters can translate at their own boundary.
    """
    from .scaffolds import (
        SCAFFOLD_ID_CONVENTIONAL,
        SCAFFOLD_ID_MINSEPIE_18NT,
        SCAFFOLD_ID_MINSEPIE_CODON_VARIANT,
        SCAFFOLD_ID_OPTIPRIME_BLPI_FE,
        get_scaffold,
    )

    study = str(study_key or "").strip().lower()
    dataset = _canonical_dataset_name(dataset_name) if dataset_name else ""
    cell = str(cell_line or "").strip().lower().replace("-", "_")
    pe_key = str(pe_system or "").strip().lower().replace("-", "_")

    resolved_scaffold: Optional[str] = scaffold_name
    if resolved_scaffold is None and scaffold_id is not None:
        resolved_scaffold = get_scaffold(scaffold_id).name

    harvest_hours = resolve_harvest_time_hours(study_key, dataset_name, cell_line, pe_system)

    if not study:
        return {
            "study": None,
            "dataset": None,
            "cell_line": cell or "hela",
            "pe_system": pe_key or "pe2",
            "scaffold_name": resolved_scaffold or get_scaffold(SCAFFOLD_ID_MINSEPIE_18NT).name,
            "cas9_variant": "pemax_cas9",
            "pam_variant": "sp_ngg",
            "peg_motif": "tevopreq1",
            "harvest_time_hours": harvest_hours if harvest_hours is not None else 120.0,
        }

    if study == "optiprime":
        return {
            "study": study,
            "dataset": dataset or None,
            "cell_line": cell or "hek293t",
            "pe_system": pe_key or "pe2",
            "scaffold_name": resolved_scaffold or get_scaffold(SCAFFOLD_ID_OPTIPRIME_BLPI_FE).name,
            "cas9_variant": "pemax_cas9",
            "pam_variant": "sp_ngg",
            "peg_motif": "tevopreq1",
            "harvest_time_hours": harvest_hours if harvest_hours is not None else (
                72.0 if cell == "hek293t" else 120.0
            ),
        }

    if study == "deeppe":
        return {
            "study": study,
            "dataset": dataset or None,
            "cell_line": cell or "hek293t",
            "pe_system": pe_key or "pe2",
            "scaffold_name": resolved_scaffold or get_scaffold(SCAFFOLD_ID_CONVENTIONAL).name,
            "cas9_variant": "pe2_cas9",
            "pam_variant": "sp_ngg",
            "peg_motif": "none",
            "harvest_time_hours": harvest_hours if harvest_hours is not None else 115.2,
        }

    if study == "deepprime":
        is_max = "max" in pe_key
        is_epeg = "epeg" in pe_key or "epegrna" in pe_key
        is_nrch = "nrch" in pe_key
        return {
            "study": study,
            "dataset": dataset or None,
            "cell_line": cell or "hek293t",
            "pe_system": pe_key or "pe2",
            "scaffold_name": resolved_scaffold or get_scaffold(SCAFFOLD_ID_CONVENTIONAL).name,
            "cas9_variant": "pemax_cas9" if is_max else "pe2_cas9",
            "pam_variant": "sp_nrch" if is_nrch else "sp_ngg",
            "peg_motif": "tevopreq1" if is_epeg else "none",
            "harvest_time_hours": harvest_hours if harvest_hours is not None else (
                192.0 if "clinvar" in dataset else 168.0
            ),
        }

    if study in {"pridict1", "pridict2"}:
        is_max = "max" in pe_key
        return {
            "study": study,
            "dataset": dataset or None,
            "cell_line": cell or "hek293t",
            "pe_system": pe_key or "pe2",
            "scaffold_name": resolved_scaffold or get_scaffold(SCAFFOLD_ID_CONVENTIONAL).name,
            "cas9_variant": "pemax_cas9" if is_max else "pe2_cas9",
            "pam_variant": "sp_ngg",
            "peg_motif": "tevopreq1",
            "harvest_time_hours": harvest_hours if harvest_hours is not None else 168.0,
        }

    if study == "anzalone":
        return {
            "study": study,
            "dataset": dataset or None,
            "cell_line": cell or "hek293t",
            "pe_system": pe_key or "pe2",
            "scaffold_name": resolved_scaffold or get_scaffold(SCAFFOLD_ID_CONVENTIONAL).name,
            "cas9_variant": "pe2_cas9",
            "pam_variant": "sp_ngg",
            "peg_motif": "none",
            "harvest_time_hours": harvest_hours if harvest_hours is not None else 72.0,
        }

    if study == "fei":
        return {
            "study": study,
            "dataset": dataset or None,
            "cell_line": cell or "hek293t",
            "pe_system": pe_key or "pe2",
            "scaffold_name": resolved_scaffold or get_scaffold(SCAFFOLD_ID_CONVENTIONAL).name,
            "cas9_variant": "pe2_cas9",
            "pam_variant": "sp_ngg",
            "peg_motif": "none",
            "harvest_time_hours": harvest_hours if harvest_hours is not None else 120.0,
        }

    if study == "minsepie":
        is_epeg = "epeg" in pe_key or "epegrna" in pe_key
        if resolved_scaffold is None:
            if "codon" in dataset:
                resolved_scaffold = get_scaffold(SCAFFOLD_ID_MINSEPIE_CODON_VARIANT).name
            elif "18nt" in dataset:
                resolved_scaffold = get_scaffold(SCAFFOLD_ID_MINSEPIE_18NT).name
            else:
                resolved_scaffold = get_scaffold(SCAFFOLD_ID_CONVENTIONAL).name
        return {
            "study": study,
            "dataset": dataset or None,
            "cell_line": cell or "hek293t",
            "pe_system": pe_key or "pe2",
            "scaffold_name": resolved_scaffold,
            "cas9_variant": "pe2_cas9",
            "pam_variant": "sp_ngg",
            "peg_motif": "tevopreq1" if is_epeg else "none",
            "harvest_time_hours": harvest_hours if harvest_hours is not None else 120.0,
        }

    return {
        "study": study,
        "dataset": dataset or None,
        "cell_line": cell or "hek293t",
        "pe_system": pe_key or "pe2",
        "scaffold_name": resolved_scaffold or get_scaffold(SCAFFOLD_ID_MINSEPIE_18NT).name,
        "cas9_variant": "pemax_cas9",
        "pam_variant": "sp_ngg",
        "peg_motif": "tevopreq1",
        "harvest_time_hours": harvest_hours if harvest_hours is not None else 120.0,
    }
