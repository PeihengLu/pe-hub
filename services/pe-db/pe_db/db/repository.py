"""Read/query helpers for the PE Database catalog."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session, joinedload

from ..config import get_settings
from ..loaders import PEDataLoader
from ..utils.json_utils import dataframe_to_json_records
from pe_common.data_utils import (
    TARGET_UID_COLUMN,
    propagate_original_fold_by_target_uid,
    reassign_group_ids_by_target_location,
    target_uid_series,
)
from pe_common.design_rules import apply_design_ruleset_mask
from pe_common.splits import SplitConfig, assign_splits
from .models import Dataset, Datasheet, Scaffold, Study
from .schemas import (
    DatasetRead,
    DatasheetRead,
    DeliveryMethodStatRow,
    EditLengthStatRow,
    EditScopeStatRow,
    EditTypeStatRow,
    ExperimentalMethodStatRow,
    ScaffoldRead,
    StatisticsRead,
    StudyRead,
    TargetContextStatRow,
)

_EDIT_TYPE_CODES: dict[str, int] = {"sub": 0, "ins": 1, "del": 2}
def _attach_split_metadata(converted: pd.DataFrame, standardized: pd.DataFrame) -> pd.DataFrame:
    output = converted.copy()
    for column in ("split", "split_source"):
        if column in standardized.columns:
            output[column] = standardized[column].to_numpy()
    if "original_fold" in standardized.columns:
        output["original_fold"] = standardized["original_fold"].to_numpy()
    # Universal, dataset-independent target-locus ID. Computed in standardized
    # space (the model-format columns may not retain the protospacer) so that
    # training/evaluation consumers can record provenance and detect data leaks.
    output[TARGET_UID_COLUMN] = target_uid_series(standardized).to_numpy()
    return output


def _convert_pending_sheets_via_formatted_cache(
    converter: Any,
    pending: list[tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]],
    *,
    target_format: str,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> pd.DataFrame:
    """Convert each pending datasheet through the disk cache and concat filtered rows.

    ``pending`` entries are ``(descriptor, full_standardized, filtered_standardized)``
    in merge order. Returned frame is row-aligned with
    ``pd.concat([filtered for ...], ignore_index=True)``.

    Per-sheet formatted caches reuse ``seq_0..n`` IDs; after concat those collide and
    break PRIDICT2 (``groupby(seq_id)`` expects one row per id). Remap to unique IDs.

    This is a real multi-sheet ID collision, not the pandas ``align_seqs`` /
    ``reset_index`` issue (that happens even with already-unique IDs).
    """
    converted_parts: list[pd.DataFrame] = []
    for descriptor, data, filtered in pending:
        if progress_callback is not None:
            progress_callback(
                f"Loading/converting {len(data)} rows to {target_format} "
                f"for merge ({descriptor['study']}/{descriptor['dataset']} · "
                f"{descriptor['cell_line']} · {descriptor['pe_system']})"
            )
        converted_full = converter.load_or_convert_formatted(
            data,
            study=descriptor["study"],
            dataset=descriptor["dataset"],
            cell_line=descriptor["cell_line"],
            pe_system=descriptor["pe_system"],
            target_format=target_format,
            progress_callback=progress_callback,
        )
        converted_parts.append(
            converted_full.loc[filtered.index].reset_index(drop=True)
        )
    if not converted_parts:
        return pd.DataFrame()
    merged = pd.concat(converted_parts, ignore_index=True)
    if "seq_id" in merged.columns:
        merged = merged.copy()
        merged["seq_id"] = [f"seq_{i}" for i in range(len(merged))]
    if "deepeditposition_lst" in merged.columns:
        merged = merged.copy()
        merged["deepeditposition_lst"] = merged["deepeditposition_lst"].map(
            lambda x: x if isinstance(x, str) else str(x)
        )
    return merged

def _apply_export_split(
    standardized: pd.DataFrame,
    split_config: SplitConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if split_config.strategy == "none":
        return standardized, {"strategy": "none"}
    return assign_splits(standardized, split_config)


def _normalize_filter_values(values: Optional[str | list[str]]) -> Optional[list[str]]:
    """Collapse absent, scalar, or repeated filter params into a deduped list."""
    if values is None:
        return None
    if isinstance(values, str):
        raw = [values]
    else:
        raw = list(values)
    normalized: list[str] = []
    seen: set[str] = set()
    for value in raw:
        token = value.strip()
        if not token:
            continue
        key = token.lower()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(token)
    return normalized or None


class CatalogRepository:
    def __init__(self, session: Session):
        self._session = session

    def list_studies(self) -> list[StudyRead]:
        rows = self._session.scalars(select(Study).order_by(Study.name)).all()
        return [StudyRead.model_validate(row) for row in rows]

    def get_study_by_name(self, name: str) -> Optional[Study]:
        normalized = name.strip().lower()
        return self._session.scalar(
            select(Study).where(Study.name == normalized)
        )

    def list_scaffolds(self) -> list[ScaffoldRead]:
        rows = self._session.scalars(select(Scaffold).order_by(Scaffold.id)).all()
        return [ScaffoldRead.model_validate(row) for row in rows]

    def get_scaffold(self, scaffold_id: int) -> Optional[ScaffoldRead]:
        row = self._session.get(Scaffold, scaffold_id)
        return ScaffoldRead.model_validate(row) if row else None

    def list_datasets(self, *, study_name: Optional[str] = None) -> list[DatasetRead]:
        stmt = select(Dataset).join(Study).order_by(Study.name, Dataset.name)
        if study_name:
            stmt = stmt.where(Study.name == study_name.strip().lower())
        rows = self._session.scalars(stmt).all()
        return [
            DatasetRead(
                id=row.id,
                name=row.name,
                description=row.description,
                pegRNA_delivery_method=row.pegRNA_delivery_method,
                pe_delivery_method=row.pe_delivery_method,
                edit_scope=row.edit_scope,
                experimental_method=row.experimental_method,
                target_context=row.target_context,
                standardizable=row.standardizable,
                study_id=row.study_id,
                study_name=row.study.name if row.study else None,
            )
            for row in rows
        ]

    def list_datasheets(
        self,
        *,
        study_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
    ) -> list[DatasheetRead]:
        stmt = (
            select(Datasheet)
            .join(Dataset)
            .join(Study)
            .options(joinedload(Datasheet.scaffold), joinedload(Datasheet.dataset).joinedload(Dataset.study))
            .order_by(Study.name, Dataset.name, Datasheet.cell_line, Datasheet.pe_system)
        )
        if study_name:
            stmt = stmt.where(Study.name == study_name.strip().lower())
        if dataset_name:
            stmt = stmt.where(Dataset.name == dataset_name.strip().lower())
        rows = self._session.scalars(stmt).unique().all()
        return [self._datasheet_to_read(row) for row in rows]

    def find_datasheet(
        self,
        *,
        study_name: str,
        dataset_name: str,
        cell_line: str,
        pe_system: str,
    ) -> Optional[DatasheetRead]:
        stmt = (
            select(Datasheet)
            .join(Dataset)
            .join(Study)
            .options(joinedload(Datasheet.scaffold), joinedload(Datasheet.dataset).joinedload(Dataset.study))
            .where(
                Study.name == study_name.strip().lower(),
                Dataset.name == dataset_name.strip().lower(),
                Datasheet.cell_line == cell_line.strip().lower().replace("-", "_"),
                Datasheet.pe_system == pe_system.strip().lower().replace("-", "_"),
            )
        )
        row = self._session.scalar(stmt)
        return self._datasheet_to_read(row) if row else None

    def filter_datasheets(
        self,
        *,
        edit_scope: Optional[str] = None,
        experimental_method: Optional[str] = None,
        target_context: Optional[str] = None,
        scaffold_name: Optional[str] = None,
    ) -> list[DatasheetRead]:
        """Return datasheets whose parent dataset matches catalog metadata filters."""
        rows = self._session.scalars(
            self._apply_catalog_filters(
                self._datasheet_base_stmt(),
                edit_scope=edit_scope,
                experimental_method=experimental_method,
                target_context=target_context,
                scaffold_name=scaffold_name,
            )
        ).unique().all()
        return [self._datasheet_to_read(row) for row in rows]

    def filter_entries(
        self,
        *,
        edit_type: Optional[str] = None,
        edit_length: Optional[int] = None,
        edit_efficiency_min: Optional[float] = None,
        edit_efficiency_max: Optional[float] = None,
        design_ruleset: Optional[str | list[str]] = None,
    ) -> list[DatasheetRead]:
        """Return datasheets that contain at least one matching edit row on disk."""
        rows = self._session.scalars(self._datasheet_base_stmt()).unique().all()
        return self._filter_rows_by_entries(
            rows,
            edit_type=edit_type,
            edit_length=edit_length,
            edit_efficiency_min=edit_efficiency_min,
            edit_efficiency_max=edit_efficiency_max,
            design_ruleset=design_ruleset,
        )

    def filter_all(
        self,
        *,
        study_name: Optional[str | list[str]] = None,
        dataset_name: Optional[str | list[str]] = None,
        cell_line: Optional[str | list[str]] = None,
        pe_system: Optional[str | list[str]] = None,
        edit_type: Optional[str | list[str]] = None,
        edit_length: Optional[int | list[int]] = None,
        edit_efficiency_min: Optional[float] = None,
        edit_efficiency_max: Optional[float] = None,
        edit_scope: Optional[str | list[str]] = None,
        experimental_method: Optional[str | list[str]] = None,
        target_context: Optional[str | list[str]] = None,
        scaffold_name: Optional[str | list[str]] = None,
        design_ruleset: Optional[str | list[str]] = None,
        target_format: Optional[str] = None,
        split_config: Optional[SplitConfig] = None,
        merge_groups: bool = False,
        summary_only: bool = False,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> list[DatasheetRead] | dict[str, Any]:
        """Apply catalog metadata filters, then per-edit filters on standardized data.

        Args:
            study_name / dataset_name: Narrow to a study and/or dataset.
            cell_line / pe_system: Narrow to specific datasheets (e.g. to target a
                single datasheet for conversion, like the point-lookup data API).
            edit_* / *_method / *_scope / *_context / scaffold_name: Catalog and
                per-edit filters (unchanged behavior).
            target_format: When ``None``, return the matching datasheets as usual.
                When set (``std`` or a model format such as ``deepprime``,
                ``pridict``, ``pridict2``, ``oped``), return the matching rows
                converted from standardized data into the requested format,
                including only datasets flagged ``standardizable`` in the catalog.
                This is the single entry point for standardized -> model-format
                conversion (single or bulk).

        Returns:
            ``list[DatasheetRead]`` when ``target_format`` is ``None``; otherwise a
            dict with converted ``groups`` (one per datasheet), ``skipped`` entries
            (non-standardizable or unavailable), and ``total_records``.
        """
        rows = self._session.scalars(
            self._apply_catalog_filters(
                self._datasheet_base_stmt(),
                study_name=study_name,
                dataset_name=dataset_name,
                cell_line=cell_line,
                pe_system=pe_system,
                edit_scope=edit_scope,
                experimental_method=experimental_method,
                target_context=target_context,
                scaffold_name=scaffold_name,
            )
        ).unique().all()

        if target_format is None:
            return self._filter_rows_by_entries(
                rows,
                edit_type=edit_type,
                edit_length=edit_length,
                edit_efficiency_min=edit_efficiency_min,
                edit_efficiency_max=edit_efficiency_max,
                design_ruleset=design_ruleset,
            )

        return self._convert_filtered_rows_to_format(
            rows,
            target_format=target_format,
            edit_type=edit_type,
            edit_length=edit_length,
            edit_efficiency_min=edit_efficiency_min,
            edit_efficiency_max=edit_efficiency_max,
            design_ruleset=design_ruleset,
            split_config=split_config,
            merge_groups=merge_groups,
            summary_only=summary_only,
            progress_callback=progress_callback,
        )

    @staticmethod
    def _build_export_group(
        descriptor: dict[str, Any],
        num_records: int,
        converted: Optional[pd.DataFrame],
        *,
        summary_only: bool,
    ) -> dict[str, Any]:
        group = {**descriptor, "num_records": int(num_records)}
        if summary_only or converted is None:
            group["columns"] = []
            group["records"] = []
        else:
            group["columns"] = list(converted.columns)
            group["records"] = dataframe_to_json_records(converted)
        return group

    def _convert_filtered_rows_to_format(
        self,
        rows: list[Datasheet],
        *,
        target_format: str,
        edit_type: Optional[str | list[str]] = None,
        edit_length: Optional[int | list[int]] = None,
        edit_efficiency_min: Optional[float] = None,
        edit_efficiency_max: Optional[float] = None,
        design_ruleset: Optional[str | list[str]] = None,
        split_config: Optional[SplitConfig] = None,
        merge_groups: bool = False,
        summary_only: bool = False,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> dict[str, Any]:
        """Convert standardizable datasheets' standardized data into ``target_format``.

        When ``summary_only`` is true, rows are filtered and split on standardized data
        only; counts and split summaries are returned without model-format conversion
        or per-row record payloads.
        """
        data_root = get_settings().data_root
        loader = PEDataLoader(data_root)
        converter = None
        if not summary_only:
            from ..converter import DataConverter

            converter = DataConverter(data_root)
        edit_type_codes = self._parse_edit_types(edit_type)

        split_config = split_config or SplitConfig(strategy="none")
        groups: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        pending: list[tuple[dict[str, Any], pd.DataFrame]] = []
        split_summaries: list[dict[str, Any]] = []

        for row in rows:
            if row.dataset is None or row.dataset.study is None:
                continue
            dataset = row.dataset
            descriptor = {
                "study": dataset.study.name,
                "dataset": dataset.name,
                "cell_line": row.cell_line,
                "pe_system": row.pe_system,
            }

            if not dataset.standardizable:
                skipped.append({**descriptor, "reason": "dataset not standardizable"})
                continue

            data = self._load_standardized_for_datasheet(row, loader)
            if data is None or data.empty:
                skipped.append({**descriptor, "reason": "no standardized data on disk"})
                continue

            filtered = self._filter_dataframe_entries(
                data,
                edit_type_codes=edit_type_codes,
                edit_lengths=self._normalize_edit_lengths(edit_length),
                edit_efficiency_min=edit_efficiency_min,
                edit_efficiency_max=edit_efficiency_max,
                design_ruleset=design_ruleset,
            )
            if filtered.empty:
                continue

            pending.append((descriptor, data, filtered))

        from ..format_registry import convert_standardized
        from ..pipeline.pegrna_design import is_schema_format

        if pending and not summary_only and is_schema_format(target_format):
            # Fill spacer / scaffold / RTT / PBS per datasheet before a merge.
            # The merged descriptor has no scaffold of its own.
            filled_pending: list[tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]] = []
            for descriptor, data, filtered in pending:
                filled = convert_standardized(
                    filtered,
                    target_format,
                    study=descriptor["study"],
                    dataset=descriptor["dataset"],
                    cell_line=descriptor["cell_line"],
                    pe_system=descriptor["pe_system"],
                )
                filled_pending.append((descriptor, data, filled))
            pending = filled_pending

        if merge_groups and pending:
            # Convert each datasheet via the per-sheet formatted cache, then concat
            # in the same order as the standardized merge. Avoids re-running
            # expensive model-format conversion on every merged export.
            converted_merged: Optional[pd.DataFrame] = None
            if not summary_only and not is_schema_format(target_format):
                assert converter is not None
                converted_merged = _convert_pending_sheets_via_formatted_cache(
                    converter,
                    pending,
                    target_format=target_format,
                    progress_callback=progress_callback,
                )

            merged_frames = [filtered.copy() for _, _, filtered in pending]
            merged_std = pd.concat(merged_frames, ignore_index=True)
            # Inherit author folds across datasheets that share a target locus
            # (e.g. DeepPrime ClinVar folds → overlapping PRIDICT library1 rows).
            merged_std = propagate_original_fold_by_target_uid(merged_std)
            merged_std = reassign_group_ids_by_target_location(merged_std)
            merged_descriptor = {
                "study": "merged",
                "dataset": "merged",
                "cell_line": "merged",
                "pe_system": "merged",
            }
            try:
                split_std, split_summary = _apply_export_split(
                    merged_std,
                    split_config,
                )
                if summary_only:
                    num_records = int(len(split_std))
                    converted = None
                elif is_schema_format(target_format):
                    converted = convert_standardized(
                        split_std,
                        target_format,
                        study=merged_descriptor["study"],
                        dataset=merged_descriptor["dataset"],
                        cell_line=merged_descriptor["cell_line"],
                        pe_system=merged_descriptor["pe_system"],
                    )
                    converted = _attach_split_metadata(converted, split_std)
                    num_records = int(len(converted))
                else:
                    assert converted_merged is not None
                    if len(converted_merged) != len(merged_std):
                        raise ValueError(
                            "Merged formatted rows do not align with standardized "
                            f"merge ({len(converted_merged)} != {len(merged_std)})"
                        )
                    # split_std keeps merged row order/index; subset if a future
                    # split strategy drops rows, otherwise this is identity.
                    converted = converted_merged.loc[split_std.index].reset_index(
                        drop=True
                    )
                    split_std = split_std.reset_index(drop=True)
                    converted = _attach_split_metadata(converted, split_std)
                    num_records = int(len(converted))
            except (ValueError, KeyError) as exc:
                skipped.append({**merged_descriptor, "reason": f"split assignment failed: {exc}"})
            else:
                groups.append(
                    self._build_export_group(
                        merged_descriptor,
                        num_records,
                        converted if not summary_only else None,
                        summary_only=summary_only,
                    )
                )
                split_summaries.append(split_summary)
        else:
            for descriptor, data, filtered in pending:
                try:
                    split_std, split_summary = _apply_export_split(
                        filtered,
                        split_config,
                    )
                    if summary_only:
                        num_records = int(len(split_std))
                        converted = None
                    elif is_schema_format(target_format):
                        converted = convert_standardized(
                            split_std,
                            target_format,
                            study=descriptor["study"],
                            dataset=descriptor["dataset"],
                            cell_line=descriptor["cell_line"],
                            pe_system=descriptor["pe_system"],
                        )
                        converted = _attach_split_metadata(converted, split_std)
                        num_records = int(len(converted))
                    else:
                        converted_full = converter.load_or_convert_formatted(
                            data,
                            study=descriptor["study"],
                            dataset=descriptor["dataset"],
                            cell_line=descriptor["cell_line"],
                            pe_system=descriptor["pe_system"],
                            target_format=target_format,
                            progress_callback=progress_callback,
                        )
                        converted = converted_full.loc[split_std.index].reset_index(drop=True)
                        split_std = split_std.reset_index(drop=True)
                        converted = _attach_split_metadata(converted, split_std)
                        num_records = int(len(converted))
                except (ValueError, KeyError) as exc:
                    skipped.append({**descriptor, "reason": str(exc)})
                    continue

                groups.append(
                    self._build_export_group(
                        descriptor,
                        num_records,
                        converted,
                        summary_only=summary_only,
                    )
                )
                if split_config.strategy != "none":
                    split_summaries.append({**descriptor, **split_summary})

        payload: dict[str, Any] = {
            "target_format": "std" if summary_only else target_format,
            "groups": groups,
            "skipped": skipped,
            "total_records": int(sum(group["num_records"] for group in groups)),
            "merged": merge_groups,
            "summary_only": summary_only,
        }
        if split_config.strategy != "none":
            payload["split"] = {
                "strategy": split_config.strategy,
                "use_original_fold": split_config.use_original_fold,
                "original_fold_test_value": split_config.original_fold_test_value,
                "random_state": split_config.random_state,
                "summaries": split_summaries,
            }
        return payload

    def compute_statistics(
        self,
        *,
        edit_type: Optional[str] = None,
        edit_length: Optional[int] = None,
        edit_efficiency_min: Optional[float] = None,
        edit_efficiency_max: Optional[float] = None,
        edit_scope: Optional[str] = None,
        experimental_method: Optional[str] = None,
        target_context: Optional[str] = None,
        scaffold_name: Optional[str] = None,
        design_ruleset: Optional[str | list[str]] = None,
    ) -> StatisticsRead:
        """Descriptive statistics over edit rows, optionally narrowed by catalog/entry filters."""
        rows = self._session.scalars(
            self._apply_catalog_filters(
                self._datasheet_base_stmt(),
                edit_scope=edit_scope,
                experimental_method=experimental_method,
                target_context=target_context,
                scaffold_name=scaffold_name,
            )
        ).unique().all()

        loader = PEDataLoader(get_settings().data_root)
        edit_type_codes = self._parse_edit_types(edit_type)
        edit_lengths = self._normalize_edit_lengths(edit_length)

        entry_records: list[dict[str, Any]] = []
        for row in rows:
            if row.dataset is None or row.dataset.study is None:
                continue
            data = self._load_standardized_for_datasheet(row, loader)
            if data is None or data.empty:
                continue
            filtered = self._filter_dataframe_entries(
                data,
                edit_type_codes=edit_type_codes,
                edit_lengths=edit_lengths,
                edit_efficiency_min=edit_efficiency_min,
                edit_efficiency_max=edit_efficiency_max,
                design_ruleset=design_ruleset,
            )
            if filtered.empty:
                continue

            study_name = row.dataset.study.name
            dataset = row.dataset
            edit_types = self._extract_edit_type_series(filtered)
            entry_edit_lengths = self._extract_edit_length_series(filtered)
            for idx in filtered.index:
                entry_records.append(
                    {
                        "study": study_name,
                        "edit_type": edit_types.loc[idx],
                        "edit_length": entry_edit_lengths.loc[idx],
                        "pegRNA_delivery_method": dataset.pegRNA_delivery_method,
                        "pe_delivery_method": dataset.pe_delivery_method,
                        "edit_scope": dataset.edit_scope,
                        "experimental_method": dataset.experimental_method,
                        "target_context": dataset.target_context,
                    }
                )

        all_studies = {record["study"] for record in entry_records}
        return StatisticsRead(
            edit_type=self._build_stat_rows(
                entry_records, "edit_type", EditTypeStatRow, "edit_type"
            ),
            edit_length=self._build_stat_rows(
                entry_records, "edit_length", EditLengthStatRow, "edit_length"
            ),
            pegRNA_delivery_method=self._build_stat_rows(
                entry_records,
                "pegRNA_delivery_method",
                DeliveryMethodStatRow,
                "delivery_method",
            ),
            pe_delivery_method=self._build_stat_rows(
                entry_records,
                "pe_delivery_method",
                DeliveryMethodStatRow,
                "delivery_method",
            ),
            edit_scope=self._build_stat_rows(
                entry_records, "edit_scope", EditScopeStatRow, "edit_scope"
            ),
            experimental_method=self._build_stat_rows(
                entry_records,
                "experimental_method",
                ExperimentalMethodStatRow,
                "experimental_method",
            ),
            target_context=self._build_stat_rows(
                entry_records, "target_context", TargetContextStatRow, "target_context"
            ),
            total_entries=len(entry_records),
            total_studies=len(all_studies),
        )

    def _datasheet_base_stmt(self) -> Select[tuple[Datasheet]]:
        return (
            select(Datasheet)
            .join(Dataset)
            .join(Study)
            .options(
                joinedload(Datasheet.scaffold),
                joinedload(Datasheet.dataset).joinedload(Dataset.study),
            )
            .order_by(Study.name, Dataset.name, Datasheet.cell_line, Datasheet.pe_system)
        )

    def _apply_catalog_filters(
        self,
        stmt: Select[tuple[Datasheet]],
        *,
        study_name: Optional[str | list[str]] = None,
        dataset_name: Optional[str | list[str]] = None,
        cell_line: Optional[str | list[str]] = None,
        pe_system: Optional[str | list[str]] = None,
        edit_scope: Optional[str | list[str]] = None,
        experimental_method: Optional[str | list[str]] = None,
        target_context: Optional[str | list[str]] = None,
        scaffold_name: Optional[str | list[str]] = None,
    ) -> Select[tuple[Datasheet]]:
        studies = _normalize_filter_values(study_name)
        if studies is not None:
            stmt = stmt.where(Study.name.in_([value.lower() for value in studies]))
        datasets = _normalize_filter_values(dataset_name)
        if datasets is not None:
            stmt = stmt.where(Dataset.name.in_([value.lower() for value in datasets]))
        cell_lines = _normalize_filter_values(cell_line)
        if cell_lines is not None:
            from pe_common.cell_lines import expand_cell_line_filter_values

            stmt = stmt.where(
                Datasheet.cell_line.in_(
                    expand_cell_line_filter_values(
                        value.lower().replace("-", "_") for value in cell_lines
                    )
                )
            )
        pe_systems = _normalize_filter_values(pe_system)
        if pe_systems is not None:
            stmt = stmt.where(
                Datasheet.pe_system.in_(
                    [value.lower().replace("-", "_") for value in pe_systems]
                )
            )
        scopes = _normalize_filter_values(edit_scope)
        if scopes is not None:
            stmt = stmt.where(Dataset.edit_scope.in_([value.lower() for value in scopes]))
        methods = _normalize_filter_values(experimental_method)
        if methods is not None:
            stmt = stmt.where(
                Dataset.experimental_method.in_([value.lower() for value in methods])
            )
        contexts = _normalize_filter_values(target_context)
        if contexts is not None:
            stmt = stmt.where(
                Dataset.target_context.in_([value.lower() for value in contexts])
            )
        scaffolds = _normalize_filter_values(scaffold_name)
        if scaffolds is not None:
            allowed = self._allowed_scaffold_names()
            normalized = [value.lower() for value in scaffolds]
            unknown = sorted({value for value in normalized if value not in allowed})
            if unknown:
                raise ValueError(
                    "Unknown scaffold_name "
                    f"{unknown!r}; expected one of: {', '.join(sorted(allowed))}"
                )
            stmt = stmt.join(Scaffold).where(func.lower(Scaffold.name).in_(normalized))
        return stmt

    def _filter_rows_by_entries(
        self,
        rows: list[Datasheet],
        *,
        edit_type: Optional[str | list[str]] = None,
        edit_length: Optional[int | list[int]] = None,
        edit_efficiency_min: Optional[float] = None,
        edit_efficiency_max: Optional[float] = None,
        design_ruleset: Optional[str | list[str]] = None,
    ) -> list[DatasheetRead]:
        if not self._entry_filters_active(
            edit_type=edit_type,
            edit_length=edit_length,
            edit_efficiency_min=edit_efficiency_min,
            edit_efficiency_max=edit_efficiency_max,
            design_ruleset=design_ruleset,
        ):
            return [self._datasheet_to_read(row) for row in rows]

        loader = PEDataLoader(get_settings().data_root)
        edit_type_codes = self._parse_edit_types(edit_type)
        edit_lengths = self._normalize_edit_lengths(edit_length)
        matched: list[DatasheetRead] = []
        for row in rows:
            if row.dataset is None or row.dataset.study is None:
                continue
            data = self._load_standardized_for_datasheet(row, loader)
            if data is None:
                continue
            filtered = self._filter_dataframe_entries(
                data,
                edit_type_codes=edit_type_codes,
                edit_lengths=edit_lengths,
                edit_efficiency_min=edit_efficiency_min,
                edit_efficiency_max=edit_efficiency_max,
                design_ruleset=design_ruleset,
            )
            if not filtered.empty:
                matched.append(self._datasheet_to_read(row))
        return matched

    @staticmethod
    def _entry_filters_active(
        *,
        edit_type: Optional[str | list[str]] = None,
        edit_length: Optional[int | list[int]] = None,
        edit_efficiency_min: Optional[float] = None,
        edit_efficiency_max: Optional[float] = None,
        design_ruleset: Optional[str | list[str]] = None,
    ) -> bool:
        return any(
            value is not None
            for value in (
                edit_type,
                edit_length,
                edit_efficiency_min,
                edit_efficiency_max,
                design_ruleset,
            )
        )

    @staticmethod
    def _parse_edit_type(edit_type: str) -> int:
        key = edit_type.strip().lower()
        if key not in _EDIT_TYPE_CODES:
            raise ValueError(
                f"Unknown edit_type {edit_type!r}; expected one of: sub, ins, del"
            )
        return _EDIT_TYPE_CODES[key]

    @classmethod
    def _parse_edit_types(cls, edit_type: Optional[str | list[str]]) -> Optional[list[int]]:
        values = _normalize_filter_values(edit_type)
        if values is None:
            return None
        return [cls._parse_edit_type(value) for value in values]

    @staticmethod
    def _normalize_edit_lengths(
        edit_length: Optional[int | list[int]],
    ) -> Optional[list[int]]:
        if edit_length is None:
            return None
        if isinstance(edit_length, int):
            return [edit_length]
        normalized: list[int] = []
        seen: set[int] = set()
        for value in edit_length:
            if value in seen:
                continue
            seen.add(value)
            normalized.append(value)
        return normalized or None

    def _allowed_scaffold_names(self) -> set[str]:
        names = self._session.scalars(select(func.lower(Scaffold.name))).all()
        return {name for name in names if name}

    @staticmethod
    def _load_standardized_for_datasheet(
        row: Datasheet, loader: PEDataLoader
    ) -> Optional[pd.DataFrame]:
        study = row.dataset.study.name
        dataset = row.dataset.name
        path = loader._find_standardized_file(
            study=study,
            dataset=dataset,
            cell_line=row.cell_line,
            pe_system=row.pe_system,
        )
        if not path.exists():
            return None
        return loader._read_dataframe(path)

    @staticmethod
    def _filter_dataframe_entries(
        df: pd.DataFrame,
        *,
        edit_type_codes: Optional[list[int]] = None,
        edit_lengths: Optional[list[int]] = None,
        edit_efficiency_min: Optional[float] = None,
        edit_efficiency_max: Optional[float] = None,
        design_ruleset: Optional[str | list[str]] = None,
    ) -> pd.DataFrame:
        if df.empty:
            return df

        mask = pd.Series(True, index=df.index)
        if edit_lengths is not None:
            if "edit_len" not in df.columns:
                return df.iloc[0:0]
            mask &= pd.to_numeric(df["edit_len"], errors="coerce").isin(edit_lengths)

        if edit_type_codes is not None:
            type_columns = ("type_sub", "type_ins", "type_del")
            if not set(type_columns).issubset(df.columns):
                return df.iloc[0:0]
            type_masks = {
                0: df["type_sub"].astype(bool),
                1: df["type_ins"].astype(bool),
                2: df["type_del"].astype(bool),
            }
            type_mask = pd.Series(False, index=df.index)
            for code in edit_type_codes:
                type_mask |= type_masks[code]
            mask &= type_mask

        if edit_efficiency_min is not None or edit_efficiency_max is not None:
            if "editing_efficiency" not in df.columns:
                return df.iloc[0:0]
            efficiency = pd.to_numeric(df["editing_efficiency"], errors="coerce")
            if edit_efficiency_min is not None:
                mask &= efficiency >= edit_efficiency_min
            if edit_efficiency_max is not None:
                mask &= efficiency <= edit_efficiency_max

        if design_ruleset is not None:
            mask &= apply_design_ruleset_mask(df, design_ruleset)

        return df.loc[mask]

    @staticmethod
    def _extract_edit_type_series(df: pd.DataFrame) -> pd.Series:
        type_columns = ("type_sub", "type_ins", "type_del")
        if not set(type_columns).issubset(df.columns):
            return pd.Series([None] * len(df), index=df.index, dtype=object)
        return pd.Series(
            np.select(
                [
                    df["type_sub"].astype(bool),
                    df["type_ins"].astype(bool),
                    df["type_del"].astype(bool),
                ],
                ["sub", "ins", "del"],
                default=None,
            ),
            index=df.index,
            dtype=object,
        )

    @staticmethod
    def _extract_edit_length_series(df: pd.DataFrame) -> pd.Series:
        if "edit_len" not in df.columns:
            return pd.Series([None] * len(df), index=df.index, dtype=object)
        return pd.to_numeric(df["edit_len"], errors="coerce")

    @staticmethod
    def _build_stat_rows(
        records: list[dict[str, Any]],
        field: str,
        row_model: type,
        label_field: str,
    ) -> list:
        buckets: dict[tuple[Any, str], int] = defaultdict(int)
        for record in records:
            value = record.get(field)
            if value is None or (isinstance(value, float) and np.isnan(value)):
                continue
            buckets[(value, record["study"])] += 1

        rows = []
        for (value, study) in sorted(
            buckets,
            key=lambda item: (str(type(item[0])), item[0], item[1]),
        ):
            normalized_value = int(value) if label_field == "edit_length" else value
            rows.append(
                row_model(
                    **{
                        label_field: normalized_value,
                        "study": study,
                        "count": buckets[(value, study)],
                    }
                )
            )
        return rows

    @staticmethod
    def _datasheet_to_read(row: Datasheet) -> DatasheetRead:
        return DatasheetRead(
            id=row.id,
            file_path=row.file_path,
            dataset_id=row.dataset_id,
            cell_line=row.cell_line,
            pe_system=row.pe_system,
            scaffold_id=row.scaffold_id,
            num_samples=row.num_samples,
            harvest_time_hours=row.harvest_time_hours,
            updated_at=row.updated_at,
            study_name=row.dataset.study.name if row.dataset and row.dataset.study else None,
            dataset_name=row.dataset.name if row.dataset else None,
            scaffold=ScaffoldRead.model_validate(row.scaffold) if row.scaffold else None,
        )
