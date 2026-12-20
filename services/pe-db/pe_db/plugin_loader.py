"""Load active model plugins into the PE Database format registry."""
from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Callable, List, Optional, Set

import pandas as pd

from pe_common.plugins import (
    BUILTIN_FORMAT_NAMES,
    PluginError,
    PluginManifest,
    list_active_plugin_dirs,
    load_manifest,
    load_module_from_file,
)

from .format_registry import is_format_registered, register_format, unregister_format

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str], None]

_loaded_plugins: Set[str] = set()
_quarantined_plugins: Set[str] = set()
_plugin_format_names: Set[str] = set()
_plugin_to_formats: dict[str, tuple[str, ...]] = {}


def loaded_plugin_names() -> tuple[str, ...]:
    return tuple(sorted(_loaded_plugins))


def quarantined_plugin_names() -> tuple[str, ...]:
    return tuple(sorted(_quarantined_plugins))


def _call_converter(
    fn: Callable[..., pd.DataFrame],
    df: pd.DataFrame,
    progress_callback: Optional[ProgressCallback] = None,
    **context: object,
) -> pd.DataFrame:
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_varkw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    kwargs: dict[str, object] = {}
    if progress_callback is not None and (accepts_varkw or "progress_callback" in params):
        kwargs["progress_callback"] = progress_callback
    for key, val in context.items():
        if accepts_varkw or key in params:
            kwargs[key] = val
    return fn(df, **kwargs)


def _wrap_plugin_converter(
    manifest: PluginManifest,
    convert_fn: Callable[..., pd.DataFrame],
) -> Callable[..., pd.DataFrame]:
    format_spec = manifest.format
    if format_spec is None:
        raise PluginError(f"Plugin '{manifest.name}' has no format spec")

    def wrapped(
        df: pd.DataFrame,
        progress_callback: Optional[ProgressCallback] = None,
        **context: object,
    ) -> pd.DataFrame:
        if format_spec.required_std_columns:
            missing = [
                col
                for col in format_spec.required_std_columns
                if col not in df.columns
            ]
            if missing:
                raise ValueError(
                    f"Plugin '{manifest.name}' converter missing standardized columns: "
                    f"{missing}"
                )
        converted = _call_converter(convert_fn, df, progress_callback, **context)
        if len(converted) != len(df):
            raise ValueError(
                f"Plugin '{manifest.name}' converter changed row count "
                f"({len(df)} -> {len(converted)})"
            )
        if not converted.index.equals(df.index):
            converted = converted.copy()
            converted.index = df.index
        if format_spec.output_columns:
            missing_out = [
                col for col in format_spec.output_columns if col not in converted.columns
            ]
            if missing_out:
                raise ValueError(
                    f"Plugin '{manifest.name}' converter missing output columns: "
                    f"{missing_out}"
                )
        return converted

    return wrapped


def _register_plugin_format(plugin_dir: Path, manifest: PluginManifest) -> None:
    if manifest.format is None:
        logger.info(
            "Plugin '%s' uses built-in PE-DB format '%s'; skipping converter registration",
            manifest.name,
            manifest.model.pe_db_format,
        )
        return

    format_name = manifest.name
    all_names = (format_name, *manifest.format.aliases)
    if manifest.distribution != "vendor":
        for name in all_names:
            if name in BUILTIN_FORMAT_NAMES:
                raise PluginError(
                    f"Plugin format name '{name}' conflicts with a shipped vendor format"
                )
    if is_format_registered(format_name):
        logger.info(
            "Format '%s' already registered; skipping plugin converter",
            format_name,
        )
        return

    module_path = plugin_dir / manifest.format.module
    module = load_module_from_file(
        f"pe_db_plugin_{manifest.name}_convert",
        module_path,
    )
    entrypoint = getattr(module, manifest.format.entrypoint, None)
    if entrypoint is None or not callable(entrypoint):
        raise PluginError(
            f"Plugin '{manifest.name}' entrypoint "
            f"'{manifest.format.entrypoint}' not found in {manifest.format.module}"
        )

    wrapped = _wrap_plugin_converter(manifest, entrypoint)
    registered: list[str] = []
    for name in all_names:
        register_format(name, wrapped)
        _plugin_format_names.add(name)
        registered.append(name)
    _plugin_to_formats[manifest.name] = tuple(registered)
    logger.info(
        "Registered plugin format(s) %s from %s",
        ", ".join(registered),
        plugin_dir,
    )


def load_active_plugins(root: Optional[Path] = None) -> List[str]:
    """Register active plugin converters.

    Pass ``root`` to scan one directory. The default scan includes the local
    workspace and ``vendor/plugins/``.
    """
    global _loaded_plugins, _quarantined_plugins
    loaded: List[str] = []

    for plugin_dir in list_active_plugin_dirs(root):
        name = plugin_dir.name
        if name in _loaded_plugins:
            loaded.append(name)
            continue
        try:
            manifest = load_manifest(plugin_dir)
            _register_plugin_format(plugin_dir, manifest)
            _loaded_plugins.add(manifest.name)
            _quarantined_plugins.discard(manifest.name)
            loaded.append(manifest.name)
        except Exception as exc:
            _quarantined_plugins.add(name)
            logger.error(
                "Failed to load PE-DB plugin '%s' from %s: %s",
                name,
                plugin_dir,
                exc,
                exc_info=True,
            )

    return loaded


def unregister_plugin(name: str) -> None:
    """Remove a plugin format (and any aliases) from the registry."""
    global _loaded_plugins, _quarantined_plugins
    key = name.strip().lower()
    format_names = _plugin_to_formats.pop(key, (key,))
    for fmt_name in format_names:
        if fmt_name in _plugin_format_names and is_format_registered(fmt_name):
            unregister_format(fmt_name)
        _plugin_format_names.discard(fmt_name)
    _loaded_plugins.discard(key)
    _quarantined_plugins.discard(key)


def reload_active_plugins(root: Optional[Path] = None) -> List[str]:
    """Unregister plugin formats then reload all active plugins."""
    for name in list(_loaded_plugins):
        unregister_plugin(name)
    return load_active_plugins(root)
