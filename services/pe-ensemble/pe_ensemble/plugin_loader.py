"""Load active model plugins into the PE Ensemble model registry."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Set

from pe_common.model_interface import BasePEModel
from pe_common.plugins import (
    PluginError,
    PluginManifest,
    list_active_plugin_dirs,
    load_manifest,
    load_module_from_file,
)

from .models.registry import ModelSpec, model_registry
from .models import weights_registry

logger = logging.getLogger(__name__)

_loaded_plugins: Set[str] = set()
_quarantined_plugins: Set[str] = set()


def loaded_plugin_names() -> tuple[str, ...]:
    return tuple(sorted(_loaded_plugins))


def quarantined_plugin_names() -> tuple[str, ...]:
    return tuple(sorted(_quarantined_plugins))


def _hyperparameter_architecture_builder(
    hyperparameters: tuple[Dict[str, Any], ...],
) -> Callable[[Mapping[str, Any]], Dict[str, Any]]:
    keys = [str(item.get("name", "")).strip() for item in hyperparameters]
    keys = [key for key in keys if key]

    def builder(values: Mapping[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for key in keys:
            if key in values and values[key] is not None:
                out[key] = values[key]
        return out

    return builder


def _import_wrapper_class(plugin_dir: Path, manifest: PluginManifest) -> type:
    if manifest.model is None:
        raise PluginError(f"Plugin '{manifest.name}' is missing manifest.model")
    module_path = plugin_dir / manifest.model.module
    module = load_module_from_file(
        f"pe_ensemble_plugin_{manifest.name}_wrapper",
        module_path,
    )
    wrapper_class = getattr(module, manifest.model.class_name, None)
    if wrapper_class is None:
        raise PluginError(
            f"Plugin '{manifest.name}' class '{manifest.model.class_name}' "
            f"not found in {manifest.model.module}"
        )
    if not isinstance(wrapper_class, type) or not issubclass(wrapper_class, BasePEModel):
        raise PluginError(
            f"Plugin '{manifest.name}' class '{manifest.model.class_name}' "
            "must subclass BasePEModel"
        )
    return wrapper_class


def _register_plugin_weights(plugin_dir: Path, manifest: PluginManifest) -> None:
    if manifest.model is None:
        return
    model_name = manifest.name
    weight_format = manifest.model.weight_format

    for weight_spec in manifest.weights:
        existing = set(weights_registry.list_weight_ids(model_name))
        if weight_spec.id in existing:
            logger.info(
                "Plugin weight '%s' for model '%s' already registered; skipping",
                weight_spec.id,
                model_name,
            )
            continue

        if weight_spec.files:
            # Copy listed files into a temp staging dir under plugin weights/
            src_dir = plugin_dir / "weights" / weight_spec.id
        else:
            src_dir = plugin_dir / "weights" / weight_spec.id

        if not src_dir.is_dir():
            raise FileNotFoundError(
                f"Plugin weight directory not found: {src_dir}"
            )

        weights_registry.register_from_directory(
            model_name,
            src_dir,
            weight_id=weight_spec.id,
            label=weight_spec.id,
            source="plugin",
            format_name=weight_format,
            metadata={
                "provenance": {"plugin": manifest.name, "version": manifest.version},
                "notes": weight_spec.notes,
            },
            rebuild=False,
        )

    if manifest.weights:
        weights_registry.rebuild_index()


def _register_plugin_model(plugin_dir: Path, manifest: PluginManifest) -> None:
    if manifest.model is None:
        raise PluginError(f"Plugin '{manifest.name}' is missing manifest.model")

    if model_registry.is_registered(manifest.name):
        existing = model_registry.get(manifest.name)
        if existing.source == "builtin":
            raise PluginError(
                f"Plugin name '{manifest.name}' conflicts with a built-in model"
            )
        logger.info("Plugin model '%s' already registered; refreshing", manifest.name)
        model_registry.unregister(
            manifest.name,
            force=existing.source == "vendor",
        )

    wrapper_class = _import_wrapper_class(plugin_dir, manifest)
    hyperparameters = manifest.model.hyperparameters
    custom_arch_builder = getattr(wrapper_class, "build_architecture", None)
    architecture_builder = (
        custom_arch_builder
        if callable(custom_arch_builder)
        else _hyperparameter_architecture_builder(hyperparameters)
    )
    custom_arch_cli = getattr(wrapper_class, "architecture_from_cli", None)
    architecture_from_cli = (
        custom_arch_cli if callable(custom_arch_cli) else (lambda _args: {})
    )
    custom_list_weights = getattr(wrapper_class, "list_available_weight_entries", None)
    list_weight_entries = custom_list_weights if callable(custom_list_weights) else None
    custom_validate_weight = getattr(wrapper_class, "validate_weight_selection", None)
    validate_weight = custom_validate_weight if callable(custom_validate_weight) else None

    model_type = manifest.model.model_type or (
        "vendor" if manifest.distribution == "vendor" else "plugin"
    )

    model_registry.register(
        ModelSpec(
            name=manifest.name,
            wrapper_class=wrapper_class,
            display_name=manifest.display_name,
            description=manifest.description,
            model_type=model_type,
            pe_db_format=manifest.model.pe_db_format,
            weight_format=manifest.model.weight_format,
            architecture_builder=architecture_builder,
            architecture_from_cli=architecture_from_cli,
            list_weight_entries=list_weight_entries,
            validate_weight=validate_weight,
            source=manifest.distribution,
        )
    )
    _register_plugin_weights(plugin_dir, manifest)
    logger.info("Registered plugin model '%s' from %s", manifest.name, plugin_dir)


def load_active_plugins(root: Optional[Path] = None) -> List[str]:
    """Register active plugin models and weights.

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
            _register_plugin_model(plugin_dir, manifest)
            _loaded_plugins.add(manifest.name)
            _quarantined_plugins.discard(manifest.name)
            loaded.append(manifest.name)
        except Exception as exc:
            _quarantined_plugins.add(name)
            logger.error(
                "Failed to load PE Ensemble plugin '%s' from %s: %s",
                name,
                plugin_dir,
                exc,
                exc_info=True,
            )

    return loaded


def unregister_plugin(name: str) -> None:
    """Remove a plugin model from the registry if it was loaded from plugins.

    Vendor models are removed only so a reload can import them again. The
    delete API refuses them before calling this.
    """
    global _loaded_plugins, _quarantined_plugins
    key = name.strip().lower()
    if model_registry.is_registered(key):
        spec = model_registry.get(key)
        if spec.source == "plugin":
            model_registry.unregister(key)
        elif spec.source == "vendor":
            model_registry.unregister(key, force=True)
    _loaded_plugins.discard(key)
    _quarantined_plugins.discard(key)


def reload_active_plugins(root: Optional[Path] = None) -> List[str]:
    """Unregister plugin models then reload all active plugins."""
    for name in list(_loaded_plugins):
        unregister_plugin(name)
    return load_active_plugins(root)
