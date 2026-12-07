"""Tests for shared plugin manifest helpers."""
from __future__ import annotations

from pathlib import Path

import pytest

from pe_common.plugins import (
    PluginError,
    activate_plugin,
    load_manifest,
    parse_manifest,
    parse_manifest_data,
    plugin_status,
    validate_plugin_name,
)


def test_validate_plugin_name_rejects_builtin_collision():
    with pytest.raises(ValueError, match="built-in"):
        validate_plugin_name("deepprime")


def test_parse_dummy_manifest():
    manifest_path = (
        Path(__file__).resolve().parents[3]
        / "testdata"
        / "plugins"
        / "dummy_model"
        / "manifest.yaml"
    )
    manifest = parse_manifest(manifest_path)
    assert manifest.name == "dummy_model"
    assert manifest.model is not None
    assert manifest.model.pe_db_format == "dummy_model"
    assert manifest.format is not None
    assert manifest.format.output_columns == ("feature", "Efficiency")


def test_load_manifest_requires_matching_directory_name(tmp_path: Path):
    plugin_dir = tmp_path / "dummy_model"
    plugin_dir.mkdir()
    src = (
        Path(__file__).resolve().parents[3]
        / "testdata"
        / "plugins"
        / "dummy_model"
        / "manifest.yaml"
    )
    (plugin_dir / "manifest.yaml").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    load_manifest(plugin_dir)


def test_activate_plugin_writes_state(tmp_path: Path):
    plugin_dir = tmp_path / "dummy_model"
    plugin_dir.mkdir()
    src = (
        Path(__file__).resolve().parents[3]
        / "testdata"
        / "plugins"
        / "dummy_model"
        / "manifest.yaml"
    )
    (plugin_dir / "manifest.yaml").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    (plugin_dir / "convert.py").write_text("def convert(df):\n    return df\n", encoding="utf-8")
    state = activate_plugin(plugin_dir)
    assert state["status"] == "active"
    assert plugin_status(plugin_dir) == "active"


def test_distribution_defaults_to_plugin():
    manifest = parse_manifest_data(
        {
            "name": "my_model",
            "version": "0.1.0",
            "display_name": "My",
            "description": "desc",
            "format": {
                "module": "convert.py",
                "entrypoint": "convert",
            },
            "model": {
                "module": "wrapper.py",
                "class": "MyModelWrapper",
                "pe_db_format": "my_model",
                "weight_format": "my_model_weights",
            },
        }
    )
    assert manifest.distribution == "plugin"


def test_distribution_vendor_and_reject_unknown():
    payload = {
        "name": "my_model",
        "version": "0.1.0",
        "display_name": "My",
        "description": "desc",
        "distribution": "vendor",
        "format": {
            "module": "convert.py",
            "entrypoint": "convert",
        },
        "model": {
            "module": "wrapper.py",
            "class": "MyModelWrapper",
            "pe_db_format": "my_model",
            "weight_format": "my_model_weights",
        },
    }
    assert parse_manifest_data(payload).distribution == "vendor"
    with pytest.raises(PluginError, match="distribution"):
        parse_manifest_data({**payload, "distribution": "builtin"})


def test_parse_format_context_fields():
    manifest = parse_manifest_data(
        {
            "name": "ctx_model",
            "version": "0.1.0",
            "display_name": "Ctx",
            "description": "desc",
            "format": {
                "module": "convert.py",
                "entrypoint": "convert",
                "context_fields": [
                    {
                        "name": "harvest_time_hours",
                        "type": "float",
                        "default": 120.0,
                        "min_value": 24.0,
                    },
                    {
                        "name": "scaffold_name",
                        "type": "string",
                        "choices": ["SpCas9 (WT)", "F+E"],
                    },
                ],
            },
            "model": {
                "module": "wrapper.py",
                "class": "CtxWrapper",
                "pe_db_format": "ctx_model",
                "weight_format": "ctx_weights",
            },
        }
    )
    assert manifest.format is not None
    assert len(manifest.format.context_fields) == 2
    assert manifest.format.context_fields[0].name == "harvest_time_hours"
    assert manifest.format.context_fields[0].min_value == 24.0
    assert manifest.format.context_fields[1].choices == ("SpCas9 (WT)", "F+E")
