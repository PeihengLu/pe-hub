"""Registry for standardized -> model-format conversion functions."""
from __future__ import annotations

from typing import Callable, Optional

import pandas as pd

from .formats.common import is_standardized_dataframe
from .formats.deepprime import standardized_to_deepprime_dataframe
from .formats.oped import standardized_to_oped_dataframe
from .formats.optiprime import standardized_to_optiprime_dataframe
from .formats.pridict import standardized_to_pridict_dataframe
from .pipeline.pegrna_design import SCHEMA_FORMATS, is_schema_format, project_pe_core_format

ProgressCallback = Callable[[str], None]
FormatConverter = Callable[..., pd.DataFrame]

_FORMAT_CONVERTERS: dict[str, FormatConverter] = {}


def register_format(name: str, converter: FormatConverter) -> None:
    """Register a converter for ``name`` (case-insensitive)."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Format name must not be empty.")
    _FORMAT_CONVERTERS[key] = converter


def unregister_format(name: str) -> None:
    key = name.strip().lower()
    _FORMAT_CONVERTERS.pop(key, None)


def is_format_registered(name: str) -> bool:
    return name.strip().lower() in _FORMAT_CONVERTERS


def get_format_converter(name: str) -> FormatConverter:
    key = name.strip().lower()
    if key not in _FORMAT_CONVERTERS:
        supported = sorted(_FORMAT_CONVERTERS.keys())
        raise ValueError(
            f"Unsupported target format: {name}. Supported: {supported}"
        )
    return _FORMAT_CONVERTERS[key]


def known_model_formats() -> frozenset[str]:
    """Format names that have a registered converter (excludes ``std``)."""
    return frozenset(_FORMAT_CONVERTERS.keys())


def known_output_formats() -> frozenset[str]:
    """All valid ``format`` values for export APIs.

    Schema formats (``std``, ``genomic``, ``pegrna``) are projections of the
    standardized frame. The other names are model converters.
    """
    return frozenset({*SCHEMA_FORMATS, *_FORMAT_CONVERTERS.keys()})


def validate_output_format(name: str) -> str:
    """Normalize and validate an output format name."""
    key = name.strip().lower()
    if key not in known_output_formats():
        supported = sorted(known_output_formats())
        raise ValueError(f"Unsupported format: {name}. Supported: {supported}")
    return key


def convert_standardized(
    df: pd.DataFrame,
    target_format: str,
    *,
    progress_callback: Optional[ProgressCallback] = None,
    study: Optional[str] = None,
    dataset: Optional[str] = None,
    cell_line: Optional[str] = None,
    pe_system: Optional[str] = None,
) -> pd.DataFrame:
    """Convert a standardized dataframe to a registered model format."""
    key = validate_output_format(target_format)
    if is_schema_format(key):
        if key != "std" and not is_standardized_dataframe(df):
            raise ValueError("Input dataframe is not in standardized schema.")
        if key == "std" and not is_standardized_dataframe(df):
            # Filter-only partial sheets are not a PE-core geometry frame.
            # Keep the original-schema columns they do have.
            from .pipeline.schema import standard_pe_data_columns

            columns = [column for column in standard_pe_data_columns if column in df.columns]
            if columns:
                return df.loc[:, columns].copy()
            return df.copy()
        return project_pe_core_format(
            df,
            key,
            study=study,
            dataset=dataset,
            cell_line=cell_line,
            pe_system=pe_system,
        )
    converter = get_format_converter(key)
    # OptiPrime (and future context-aware formats) take study/assay kwargs;
    # other converters ignore unexpected keywords via **kwargs or signature.
    try:
        return converter(
            df,
            progress_callback=progress_callback,
            study=study,
            dataset=dataset,
            cell_line=cell_line,
            pe_system=pe_system,
        )
    except TypeError as exc:
        if "unexpected keyword" not in str(exc):
            raise
        return converter(df, progress_callback=progress_callback)


def _register_builtin_formats() -> None:
    register_format("deepprime", standardized_to_deepprime_dataframe)
    register_format("pridict", standardized_to_pridict_dataframe)
    register_format("pridict2", standardized_to_pridict_dataframe)
    register_format("oped", standardized_to_oped_dataframe)
    register_format("optiprime", standardized_to_optiprime_dataframe)


_register_builtin_formats()
