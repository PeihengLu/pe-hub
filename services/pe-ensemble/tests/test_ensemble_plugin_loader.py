"""Tests for PE Ensemble plugin loader."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture()
def plugins_and_weights(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    from pe_ensemble.plugin_loader import _loaded_plugins, _quarantined_plugins, load_active_plugins

    plugins = Path(__file__).resolve().parents[3] / "testdata" / "plugins"
    weights = tmp_path_factory.mktemp("ensemble_weights")
    monkeypatch.setenv("PLUGINS_ROOT", str(plugins))
    monkeypatch.setenv("WEIGHTS_ROOT", str(weights))
    _loaded_plugins.clear()
    _quarantined_plugins.clear()
    load_active_plugins(plugins)
    return plugins


def test_load_dummy_plugin_registers_model_and_weights(plugins_and_weights: Path):
    from pe_ensemble.models import weights_registry
    from pe_ensemble.models.registry import model_registry
    from pe_ensemble.plugin_loader import load_active_plugins

    assert "dummy_model" in load_active_plugins(plugins_and_weights)
    assert model_registry.is_registered("dummy_model")

    spec = model_registry.get("dummy_model")
    assert spec.source == "plugin"
    assert spec.pe_db_format == "dummy_model"
    assert spec.weight_format == "dummy_state_dict"

    weight_ids = weights_registry.list_weight_ids("dummy_model")
    assert "dummy_base" in weight_ids


def test_dummy_wrapper_evaluate_round_trip(plugins_and_weights: Path):
    from pe_ensemble.models.registry import model_registry

    spec = model_registry.get("dummy_model")
    wrapper = spec.wrapper_class()
    test_df = pd.DataFrame({"feature": [1.0, 3.0], "Efficiency": [0.1, 0.3]})
    metrics = wrapper.evaluate(test_df, weights="dummy_base")
    assert "pearson" in metrics
    assert metrics["n_samples"] == 2


def test_vendor_distribution_registers_as_vendor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from pe_ensemble.models.registry import model_registry
    from pe_ensemble.plugin_loader import (
        _loaded_plugins,
        _quarantined_plugins,
        load_active_plugins,
    )

    plugin_dir = tmp_path / "shipped"
    plugin_dir.mkdir()
    (plugin_dir / "manifest.yaml").write_text(
        "\n".join(
            [
                "name: shipped",
                "version: 0.1.0",
                "display_name: Shipped",
                "description: vendor bundle",
                "distribution: vendor",
                "format:",
                "  module: convert.py",
                "  entrypoint: convert",
                "model:",
                "  module: wrapper.py",
                "  class: ShippedWrapper",
                "  pe_db_format: shipped",
                "  weight_format: shipped_weights",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (plugin_dir / "convert.py").write_text("def convert(df):\n    return df\n", encoding="utf-8")
    (plugin_dir / "wrapper.py").write_text(
        "\n".join(
            [
                "from pe_common.model_interface import BasePEModel",
                "class ShippedWrapper(BasePEModel):",
                "    def __init__(self, device=None, **kwargs):",
                "        super().__init__(model_name='shipped', device=device)",
                "    def load_model(self, model_path):",
                "        self.is_trained = True",
                "    def prepare_data(self, df, **kwargs):",
                "        return df",
                "    def predict(self, data, batch_size=32):",
                "        return [0.0] * len(data)",
                "    def train(self, train_data, val_data=None, hyperparameters=None):",
                "        return {}",
                "    def evaluate(self, test_data, weights):",
                "        return {'pearson': 1.0, 'spearman': 1.0}",
                "    def save_model(self, model_path):",
                "        return None",
                "    def save_to_registry(self, dest_dir):",
                "        return 'shipped_weights'",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (plugin_dir / ".state.json").write_text('{"status": "active"}\n', encoding="utf-8")

    monkeypatch.setenv("PLUGINS_ROOT", str(tmp_path))
    monkeypatch.setenv("WEIGHTS_ROOT", str(tmp_path / "weights"))
    _loaded_plugins.discard("shipped")
    _quarantined_plugins.discard("shipped")
    try:
        assert "shipped" in load_active_plugins(tmp_path)
        spec = model_registry.get("shipped")
        assert spec.source == "vendor"
        assert spec.model_type == "vendor"
        with pytest.raises(ValueError, match="vendor"):
            model_registry.unregister("shipped")
    finally:
        if model_registry.is_registered("shipped"):
            model_registry.unregister("shipped", force=True)
        _loaded_plugins.discard("shipped")
