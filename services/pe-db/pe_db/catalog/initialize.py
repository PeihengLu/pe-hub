"""Full PE Database catalog initialization pipeline."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def initialize_database(
    *,
    force_export: bool = False,
    force_standardize: bool = False,
) -> None:
    """
    Run the full catalog + data preparation pipeline.

    1. **Seed** — create tables and load hand-maintained Study, Dataset, Scaffold rows
    2. **Export** — write ``datasets/exported/`` CSVs from raw sources; index Datasheet rows
    3. **Standardize** — write ``datasets/standardized/`` parquet files from exported CSVs
    """
    from pe_common.constants import DATA_ROOT
    from ..pipeline.run import export_original_data, standardize_exported_data
    from .seed import init_catalog

    logger.info("PE Database initialization: seeding catalog")
    init_catalog()

    raw_dir = DATA_ROOT / "raw"
    if force_export or (raw_dir.is_dir() and any(raw_dir.iterdir())):
        logger.info(
            "PE Database initialization: exporting raw data (force_export=%s)",
            force_export,
        )
        export_original_data(force_reexport=force_export)
    else:
        logger.info(
            "PE Database initialization: no raw data under %s; skipping raw export",
            raw_dir,
        )

    exported_dir = DATA_ROOT / "exported"
    if force_standardize or (exported_dir.is_dir() and any(exported_dir.iterdir())):
        logger.info(
            "PE Database initialization: standardizing exported data (force_standardize=%s)",
            force_standardize,
        )
        standardize_exported_data(force=force_standardize)
    else:
        logger.info(
            "PE Database initialization: no exported data under %s; skipping standardization",
            exported_dir,
        )

    logger.info("PE Database initialization complete")
