"""Catalog indexing must accept hyphen or underscore export directory names."""
from __future__ import annotations

from pathlib import Path

from pe_db.catalog.datasheets import _normalize_dataset_name, index_exported_datasheets
from pe_db.library import list_datasheets


def test_normalize_dataset_name_canonicalizes_underscores() -> None:
    assert _normalize_dataset_name("trip_analysis") == "trip-analysis"
    assert _normalize_dataset_name("trip-analysis") == "trip-analysis"


def test_underscore_export_dir_indexes_hyphen_catalog_name(
    seeded_catalog: Path,
) -> None:
    csv_dir = seeded_catalog / "exported" / "pridict2" / "trip_analysis"
    csv_dir.mkdir(parents=True)
    (csv_dir / "k562-pe2.csv").write_text("barcode,PE_editing_efficiency\nx,1.0\n")

    index_exported_datasheets(data_root=seeded_catalog)
    rows = list_datasheets(study="pridict2", dataset="trip-analysis")
    assert len(rows) == 1
    assert rows[0]["dataset_name"] == "trip-analysis"
    assert rows[0]["cell_line"] == "k562"
    assert rows[0]["pe_system"] == "pe2"
    assert rows[0]["harvest_time_hours"] == 168.0


def test_datasheet_index_records_cell_line_harvest_time_hours(
    seeded_catalog: Path,
) -> None:
    csv_dir = seeded_catalog / "exported" / "optiprime" / "lib-mmr"
    csv_dir.mkdir(parents=True)
    (csv_dir / "hek293t-pe2.csv").write_text("wt_sequence,measured_pe_efficiency\nACGT,0.1\n")
    (csv_dir / "hela-pe2.csv").write_text("wt_sequence,measured_pe_efficiency\nACGT,0.2\n")

    index_exported_datasheets(data_root=seeded_catalog)
    rows = {r["cell_line"]: r for r in list_datasheets(study="optiprime", dataset="lib-mmr")}
    assert rows["hek293t"]["harvest_time_hours"] == 72.0
    assert rows["hela"]["harvest_time_hours"] == 120.0
