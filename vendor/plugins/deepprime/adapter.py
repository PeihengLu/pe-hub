"""Adapter for exact upstream DeepPrime (https://github.com/hkimlab/DeepPrime).

Loads upstream modules from ``vendor/models/deepprime`` without requiring any
modifications or ``__init__.py`` markers inside the upstream repository, while
avoiding ``src`` / ``models`` module name collisions in ``sys.modules``.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

from pe_ensemble.models.vendor_path import resolve_vendor_models_path


def deepprime_vendor_root() -> Path:
    return resolve_vendor_models_path("deepprime").resolve()


@contextmanager
def _isolated_upstream_imports(
    root: Path,
    extra_modules: dict[str, Any] | None = None,
) -> Iterator[None]:
    """Temporarily expose ``root`` on sys.path and bind top-level aliases."""
    root_str = str(root)
    added_path = root_str not in sys.path
    if added_path:
        sys.path.insert(0, root_str)

    saved: dict[str, Any] = {}
    sentinel = object()
    keys_to_guard = {"src", "src.utils", "models", "models.DeepPrime", "models.DeepSpCas9"}
    if extra_modules:
        keys_to_guard.update(extra_modules.keys())

    for key in keys_to_guard:
        saved[key] = sys.modules.get(key, sentinel)
        if extra_modules and key in extra_modules:
            sys.modules[key] = extra_modules[key]
        else:
            sys.modules.pop(key, None)

    try:
        yield
    finally:
        for key, prev in saved.items():
            if prev is sentinel:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev
        if added_path:
            try:
                sys.path.remove(root_str)
            except ValueError:
                pass


def _exec_module(module_name: str, file_path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load upstream DeepPrime module: {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def _load_upstream_modules() -> tuple[types.ModuleType, types.ModuleType, types.ModuleType]:
    root = deepprime_vendor_root()
    utils_path = root / "src" / "utils.py"
    dprime_path = root / "src" / "dprime.py"
    load_model_path = root / "models" / "load_model.py"

    utils_mod = _exec_module("_pehub_upstream_deepprime_utils", utils_path)

    src_pkg = types.ModuleType("src")
    src_pkg.__path__ = [str(root / "src")]
    src_pkg.utils = utils_mod  # type: ignore[attr-defined]

    with _isolated_upstream_imports(
        root,
        extra_modules={"src": src_pkg, "src.utils": utils_mod},
    ):
        dprime_mod = _exec_module("_pehub_upstream_deepprime_dprime", dprime_path)

    with _isolated_upstream_imports(root):
        load_model_mod = _exec_module(
            "_pehub_upstream_deepprime_load_model", load_model_path
        )

    return utils_mod, dprime_mod, load_model_mod


def get_gene_interaction_model_class() -> type:
    _, dprime_mod, _ = _load_upstream_modules()
    return dprime_mod.GeneInteractionModel


def get_seq_concat_and_select_cols():
    utils_mod, _, _ = _load_upstream_modules()
    return utils_mod.seq_concat, utils_mod.select_cols


def load_deepprime(
    model_id: str = "PE2",
    cell_type: str = "HEK293T",
    silent: bool = True,
):
    _, _, load_model_mod = _load_upstream_modules()
    return load_model_mod.load_deepprime(
        model_id=model_id,
        cell_type=cell_type,
        silent=silent,
    )
