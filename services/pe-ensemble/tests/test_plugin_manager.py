"""Tests for plugin upload, validation, and activation."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

_DUMMY_ROOT = Path(__file__).resolve().parents[3] / "testdata" / "plugins" / "dummy_model"


@pytest.fixture()
def plugins_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from pe_ensemble.plugin_loader import _loaded_plugins, _quarantined_plugins

    root = tmp_path / "plugins"
    root.mkdir()
    monkeypatch.setenv("PLUGINS_ROOT", str(root))
    monkeypatch.setenv("WEIGHTS_ROOT", str(tmp_path / "weights"))
    _loaded_plugins.clear()
    _quarantined_plugins.clear()
    return root


def _dummy_bytes() -> tuple[bytes, bytes]:
    convert = (_DUMMY_ROOT / "convert.py").read_bytes()
    wrapper = (_DUMMY_ROOT / "wrapper.py").read_bytes()
    return convert, wrapper


def test_upload_validate_activate_flow(plugins_root: Path, monkeypatch: pytest.MonkeyPatch):
    from pe_ensemble.plugin_loader import load_active_plugins
    from pe_ensemble.plugins.manager import (
        activate_plugin_bundle,
        get_plugin,
        list_plugins,
        queue_validation,
        upload_plugin_bundle,
    )

    convert_bytes, wrapper_bytes = _dummy_bytes()
    weight_bytes = (_DUMMY_ROOT / "weights" / "dummy_base" / "weights.txt").read_bytes()

    uploaded = upload_plugin_bundle(
        name="upload_dummy",
        version="0.1.0",
        display_name="Upload Dummy",
        description="upload test",
        wrapper_class="DummyModelWrapper",
        weight_format="dummy_state_dict",
        output_columns="feature,Efficiency",
        required_std_columns="edit_len,editing_efficiency",
        label_column="Efficiency",
        hyperparameters_json=json.dumps([{"name": "epochs", "type": "int", "default": 1}]),
        weights_json=json.dumps([{"id": "dummy_base", "notes": "test"}]),
        convert_bytes=convert_bytes,
        wrapper_bytes=wrapper_bytes,
        weight_uploads=[("dummy_base", weight_bytes)],
    )
    assert uploaded["name"] == "upload_dummy"
    assert uploaded["status"] == "pending"

    plugins = list_plugins()
    assert any(entry["name"] == "upload_dummy" for entry in plugins)

    validation = queue_validation("upload_dummy")
    from pe_ensemble.plugins.validation_jobs import wait_for_job

    manifest = wait_for_job(validation["job_id"], timeout=120)
    assert manifest["status"] == "succeeded"
    assert manifest["result"]["validation_report"]["passed"]
    assert manifest["result"]["status"] == "pending"

    from pe_ensemble.plugins import manager as plugin_manager

    monkeypatch.setattr(
        plugin_manager,
        "notify_pe_db_plugin_reload",
        lambda: {"loaded": [], "count": 0},
    )
    activated = activate_plugin_bundle("upload_dummy")
    assert activated["status"] == "active"
    assert "upload_dummy" in activated["ensemble_loaded"]

    detail = get_plugin("upload_dummy")
    assert detail["status"] == "active"
    assert detail["validation_report"]["passed"]

    loaded = load_active_plugins(plugins_root)
    assert "upload_dummy" in loaded


def test_upload_with_manifest_file(plugins_root: Path):
    from pe_ensemble.plugins.manager import get_plugin, upload_plugin_bundle

    convert_bytes, wrapper_bytes = _dummy_bytes()
    manifest_bytes = (_DUMMY_ROOT / "manifest.yaml").read_bytes()

    uploaded = upload_plugin_bundle(
        manifest_bytes=manifest_bytes,
        convert_bytes=convert_bytes,
        wrapper_bytes=wrapper_bytes,
    )
    assert uploaded["name"] == "dummy_model"

    detail = get_plugin("dummy_model")
    manifest = detail["manifest"]
    assert manifest["model"]["class"] == "DummyModelWrapper"
    assert manifest["model"]["hyperparameters"]
    assert manifest["weights"]


def _dummy_zip_bytes() -> bytes:
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for path in _DUMMY_ROOT.rglob("*"):
            if not path.is_file() or path.name.startswith("."):
                continue
            archive.writestr(path.relative_to(_DUMMY_ROOT).as_posix(), path.read_bytes())
    return buf.getvalue()


def test_upload_zip_bundle_only(plugins_root: Path):
    from pe_ensemble.plugins.manager import get_plugin, upload_plugin_bundle

    uploaded = upload_plugin_bundle(bundle_zip_bytes=_dummy_zip_bytes())
    assert uploaded["name"] == "dummy_model"

    detail = get_plugin("dummy_model")
    assert detail["manifest"]["name"] == "dummy_model"
    assert (plugins_root / "dummy_model" / "convert.py").is_file()
    assert (plugins_root / "dummy_model" / "wrapper.py").is_file()


def test_upload_manifest_name_mismatch(plugins_root: Path):
    from pe_ensemble.plugins.manager import upload_plugin_bundle

    convert_bytes, wrapper_bytes = _dummy_bytes()
    manifest_bytes = (_DUMMY_ROOT / "manifest.yaml").read_bytes()

    with pytest.raises(Exception, match="must match"):
        upload_plugin_bundle(
            name="other_name",
            manifest_bytes=manifest_bytes,
            convert_bytes=convert_bytes,
            wrapper_bytes=wrapper_bytes,
        )


def test_activate_requires_validation(plugins_root: Path):
    from pe_ensemble.plugins.manager import activate_plugin_bundle, upload_plugin_bundle

    convert_bytes, wrapper_bytes = _dummy_bytes()
    upload_plugin_bundle(
        name="no_validate",
        version="0.1.0",
        display_name="No Validate",
        description="test",
        wrapper_class="DummyModelWrapper",
        weight_format="dummy_state_dict",
        output_columns="feature,Efficiency",
        convert_bytes=convert_bytes,
        wrapper_bytes=wrapper_bytes,
    )
    with pytest.raises(Exception, match="validation"):
        activate_plugin_bundle("no_validate")


def test_delete_plugin_removes_directory(plugins_root: Path, monkeypatch: pytest.MonkeyPatch):
    from pe_ensemble.plugins.manager import (
        activate_plugin_bundle,
        delete_plugin_bundle,
        queue_validation,
        upload_plugin_bundle,
    )
    from pe_ensemble.plugins.validation_jobs import wait_for_job

    convert_bytes, wrapper_bytes = _dummy_bytes()
    upload_plugin_bundle(
        name="to_delete",
        version="0.1.0",
        display_name="Delete Me",
        description="test",
        wrapper_class="DummyModelWrapper",
        weight_format="dummy_state_dict",
        output_columns="feature,Efficiency",
        convert_bytes=convert_bytes,
        wrapper_bytes=wrapper_bytes,
    )
    manifest = wait_for_job(queue_validation("to_delete")["job_id"], timeout=120)
    assert manifest["status"] == "succeeded"
    from pe_ensemble.plugins import manager as plugin_manager

    monkeypatch.setattr(
        plugin_manager,
        "notify_pe_db_plugin_reload",
        lambda: {"loaded": [], "count": 0},
    )
    activate_plugin_bundle("to_delete")
    result = delete_plugin_bundle("to_delete")
    assert result["deleted"]
    assert not (plugins_root / "to_delete").exists()


def test_vendor_plugin_cannot_be_deleted_or_replaced(plugins_root: Path):
    from pe_common.plugins import PluginError
    from pe_ensemble.plugins.manager import delete_plugin_bundle, upload_plugin_bundle

    plugin_dir = plugins_root / "shipped"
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
        ),
        encoding="utf-8",
    )
    (plugin_dir / "convert.py").write_text("def convert(df):\n    return df\n", encoding="utf-8")
    (plugin_dir / "wrapper.py").write_text("class ShippedWrapper:\n    pass\n", encoding="utf-8")
    (plugin_dir / ".state.json").write_text('{"status": "active"}\n', encoding="utf-8")

    with pytest.raises(PluginError, match="vendor model"):
        delete_plugin_bundle("shipped")
    assert plugin_dir.is_dir()

    convert_bytes, wrapper_bytes = _dummy_bytes()
    with pytest.raises(PluginError, match="vendor model"):
        upload_plugin_bundle(
            name="shipped",
            version="0.2.0",
            display_name="Overwrite",
            description="should fail",
            wrapper_class="DummyModelWrapper",
            weight_format="dummy_state_dict",
            output_columns="feature,Efficiency",
            convert_bytes=convert_bytes,
            wrapper_bytes=wrapper_bytes,
            replace_existing=True,
        )
    assert (plugin_dir / "manifest.yaml").read_text(encoding="utf-8").find("vendor") >= 0


def _write_local_plugin(plugin_dir: Path, *, status: str) -> None:
    plugin_dir.mkdir()
    plugin_dir.joinpath("manifest.yaml").write_text(
        "\n".join(
            [
                "name: local_model",
                "version: 0.1.0",
                "display_name: Local",
                "description: uploaded plugin",
                "format:",
                "  module: convert.py",
                "  entrypoint: convert",
                "model:",
                "  module: wrapper.py",
                "  class: LocalWrapper",
                "  pe_db_format: local_model",
                "  weight_format: local_weights",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    plugin_dir.joinpath("convert.py").write_text("def convert(df):\n    return df\n", encoding="utf-8")
    plugin_dir.joinpath("wrapper.py").write_text("class LocalWrapper:\n    pass\n", encoding="utf-8")
    plugin_dir.joinpath(".state.json").write_text(
        json.dumps({"status": status}) + "\n",
        encoding="utf-8",
    )


def test_promote_requires_an_active_plugin(plugins_root: Path):
    from pe_common.plugins import PluginError
    from pe_ensemble.plugins.manager import promote_plugin_bundle

    _write_local_plugin(plugins_root / "local_model", status="pending")
    with pytest.raises(PluginError, match="Activate"):
        promote_plugin_bundle("local_model")
    assert (plugins_root / "local_model").is_dir()


def test_promote_moves_active_plugin_to_vendor_plugins(
    plugins_root: Path, monkeypatch: pytest.MonkeyPatch
):
    from pe_common.plugins import PluginError, load_manifest, vendor_plugins_root
    from pe_ensemble.plugins import manager as plugin_manager
    from pe_ensemble.plugins.manager import delete_plugin_bundle, promote_plugin_bundle

    plugin_dir = plugins_root / "local_model"
    _write_local_plugin(plugin_dir, status="active")
    monkeypatch.setattr(plugin_manager, "reload_active_plugins", lambda: ["local_model"])
    monkeypatch.setattr(
        plugin_manager,
        "notify_pe_db_plugin_reload",
        lambda: {"loaded": [], "count": 0},
    )

    result = promote_plugin_bundle("local_model")
    shipped = vendor_plugins_root() / "local_model"
    assert result["distribution"] == "vendor"
    assert result["directory"] == str(shipped)
    assert result["already_vendor"] is False
    assert result["package_filename"] == "local_model-vendor-plugin.zip"
    assert result["submission_url"].startswith(
        "https://github.com/PeihengLu/pe-hub/issues/new?"
    )
    package = shipped.parent / "_packages" / "local_model-vendor-plugin.zip"
    assert Path(result["package_path"]) == package
    assert package.is_file()
    with zipfile.ZipFile(package) as archive:
        assert "vendor/plugins/local_model/manifest.yaml" in archive.namelist()
    assert not plugin_dir.exists()
    assert shipped.is_dir()
    assert load_manifest(shipped).distribution == "vendor"
    manifest_text = (shipped / "manifest.yaml").read_text(encoding="utf-8")
    assert "name: local_model" in manifest_text
    assert "distribution: vendor" in manifest_text

    again = promote_plugin_bundle("local_model")
    assert again["already_vendor"] is True

    with pytest.raises(PluginError, match="vendor model"):
        delete_plugin_bundle("local_model")
    assert shipped.is_dir()


def test_promote_outside_a_git_checkout_packages_a_zip(
    plugins_root: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from pe_ensemble.plugins import manager as plugin_manager
    from pe_ensemble.plugins.manager import promote_plugin_bundle

    _write_local_plugin(plugins_root / "local_model", status="active")
    monkeypatch.setattr(plugin_manager, "PROJECT_ROOT", tmp_path / "app-data")
    monkeypatch.setattr(plugin_manager, "reload_active_plugins", lambda: ["local_model"])
    monkeypatch.setattr(
        plugin_manager,
        "notify_pe_db_plugin_reload",
        lambda: {"loaded": [], "count": 0},
    )

    result = promote_plugin_bundle("local_model")
    assert result["git_checkout"] is False
    assert "gh command is not required" in result["message"]
    assert "github.com/PeihengLu/pe-hub/issues/new" in result["submission_url"]


def test_notify_pe_db_plugin_reload_handles_error(monkeypatch: pytest.MonkeyPatch):
    from pe_ensemble.plugins.manager import notify_pe_db_plugin_reload
    from pe_ensemble.training import pe_db_access

    class FakeResponse:
        status_code = 500
        text = "boom"

        def json(self):
            return {}

    monkeypatch.setattr(pe_db_access, "use_pe_db_library", lambda: False)
    monkeypatch.setattr(
        pe_db_access.requests,
        "post",
        lambda *args, **kwargs: FakeResponse(),
    )
    with pytest.raises(Exception, match="reload failed"):
        notify_pe_db_plugin_reload()
