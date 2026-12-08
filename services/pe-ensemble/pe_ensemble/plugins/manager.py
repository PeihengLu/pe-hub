"""Plugin upload, validation, activation, and removal."""
from __future__ import annotations

import json
import logging
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlencode

from pe_common.constants import PROJECT_ROOT
from pe_common.plugin_validation import validate_plugin_directory
from pe_common.plugins import (
    BUILTIN_FORMAT_NAMES,
    PluginError,
    PluginManifest,
    activate_plugin,
    build_manifest_yaml,
    find_manifest_path,
    list_plugin_dirs,
    load_manifest,
    parse_manifest,
    parse_manifest_bytes,
    plugin_status,
    plugins_root,
    read_plugin_state,
    set_manifest_distribution,
    set_plugin_pending,
    validate_plugin_name,
    vendor_plugins_root,
    write_validation_report,
)

from ..plugin_loader import reload_active_plugins, unregister_plugin
from ..training.pe_db_access import PeDbAccessError, reload_pe_db_plugins

logger = logging.getLogger(__name__)

VALIDATION_LOG_FILENAME = "validation.log"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
VENDOR_PACKAGE_DIRNAME = "_packages"
VENDOR_SUBMISSION_REPO = "PeihengLu/pe-hub"


def _plugin_dir(name: str) -> Path:
    """Resolve a plugin. A shipped bundle wins over a local copy of the same name."""
    key = validate_plugin_name(name)
    shipped = vendor_plugins_root() / key
    if shipped.is_dir() and find_manifest_path(shipped) is not None:
        return shipped
    return plugins_root() / key


def _relative_plugin_dir(plugin_dir: Path) -> str:
    try:
        return plugin_dir.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(plugin_dir)


def _parse_csv_list(value: Optional[str]) -> List[str]:
    if not value or not value.strip():
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _parse_authors(value: Optional[str]) -> List[str]:
    if not value or not value.strip():
        return []
    stripped = value.strip()
    if stripped.startswith("["):
        parsed = json.loads(stripped)
        if not isinstance(parsed, list):
            raise PluginError("authors must be a JSON array of strings")
        return [str(item).strip() for item in parsed if str(item).strip()]
    return _parse_csv_list(value)


def _parse_json_list(value: Optional[str], field_name: str) -> List[Dict[str, Any]]:
    if not value or not value.strip():
        return []
    parsed = json.loads(value)
    if not isinstance(parsed, list):
        raise PluginError(f"{field_name} must be a JSON array")
    return [dict(item) for item in parsed if isinstance(item, dict)]


def _summary_from_dir(plugin_dir: Path) -> Dict[str, Any]:
    state = read_plugin_state(plugin_dir)
    report = state.get("validation_report") or {}
    manifest_path = find_manifest_path(plugin_dir)
    version = ""
    display_name = plugin_dir.name
    distribution = "plugin"
    if manifest_path is not None:
        try:
            manifest = load_manifest(plugin_dir)
            version = manifest.version
            display_name = manifest.display_name
            distribution = manifest.distribution
        except PluginError:
            pass
    checks = report.get("checks") or []
    return {
        "name": plugin_dir.name,
        "status": state.get("status", "pending"),
        "version": version,
        "display_name": display_name,
        "distribution": distribution,
        "updated_at": state.get("updated_at"),
        "validation_passed": report.get("passed"),
        "validated_at": report.get("validated_at"),
        "check_count": len(checks),
        "failed_checks": [
            check.get("id")
            for check in checks
            if isinstance(check, dict) and not check.get("passed")
        ],
    }


def list_plugins() -> List[Dict[str, Any]]:
    return [_summary_from_dir(plugin_dir) for plugin_dir in list_plugin_dirs()]


def get_plugin(name: str) -> Dict[str, Any]:
    plugin_dir = _plugin_dir(name)
    if not plugin_dir.is_dir():
        raise FileNotFoundError(f"Plugin not found: {name}")
    state = read_plugin_state(plugin_dir)
    manifest_path = find_manifest_path(plugin_dir)
    manifest_raw: Dict[str, Any] = {}
    distribution = "plugin"
    if manifest_path is not None:
        manifest = load_manifest(plugin_dir)
        manifest_raw = dict(manifest.raw)
        distribution = manifest.distribution
    log_path = plugin_dir / VALIDATION_LOG_FILENAME
    return {
        "name": plugin_dir.name,
        "status": state.get("status", "pending"),
        "distribution": distribution,
        "updated_at": state.get("updated_at"),
        "file_hashes": state.get("file_hashes"),
        "manifest": manifest_raw,
        "validation_report": state.get("validation_report"),
        "validation_log_exists": log_path.is_file(),
    }


def _vendor_plugin_or_none(plugin_dir: Path):
    """Return the manifest when this directory is a shipped vendor model."""
    if find_manifest_path(plugin_dir) is None:
        return None
    try:
        manifest = load_manifest(plugin_dir)
    except PluginError:
        return None
    if manifest.distribution == "vendor":
        return manifest
    return None


def _assert_upload_size(data: bytes, label: str) -> None:
    if len(data) > MAX_UPLOAD_BYTES:
        raise PluginError(f"{label} exceeds upload size limit ({MAX_UPLOAD_BYTES} bytes)")


def _write_bytes(path: Path, data: bytes) -> None:
    _assert_upload_size(data, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _safe_zip_extract(zip_path: Path, dest_dir: Path) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            member_path = Path(member)
            if member.startswith("/") or ".." in member_path.parts:
                raise PluginError(f"Unsafe path in plugin zip: {member}")
        archive.extractall(dest_dir)


def _plugin_content_root(staging: Path) -> Path:
    """If the zip contains a single top-level plugin directory, use it as the root."""
    entries = [
        path
        for path in staging.iterdir()
        if path.name not in {".", ".."} and not path.name.startswith(".")
    ]
    if len(entries) == 1 and entries[0].is_dir():
        nested = entries[0]
        if find_manifest_path(nested) is not None or (nested / "wrapper.py").is_file():
            return nested
    return staging


def _extract_bundle_zip(bundle_zip_bytes: bytes) -> tuple[Path, Path]:
    """Extract a plugin zip to a temp directory; return (content_root, staging_dir)."""
    _assert_upload_size(bundle_zip_bytes, "bundle.zip")
    staging = Path(tempfile.mkdtemp(prefix="pe-plugin-upload-"))
    zip_path = staging / "bundle.zip"
    zip_path.write_bytes(bundle_zip_bytes)
    _safe_zip_extract(zip_path, staging)
    zip_path.unlink(missing_ok=True)
    return _plugin_content_root(staging), staging


def _copy_plugin_contents(src: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name.startswith(".") and item.name not in {".state.json"}:
            continue
        target = dest / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def _assert_plugin_artifacts(plugin_dir: Path, manifest: PluginManifest) -> None:
    if manifest.model is None:
        raise PluginError("manifest.model section is required")
    wrapper_path = plugin_dir / manifest.model.module
    if not wrapper_path.is_file():
        raise PluginError(f"Missing model module file: {manifest.model.module}")
    if manifest.format is not None:
        convert_path = plugin_dir / manifest.format.module
        if not convert_path.is_file():
            raise PluginError(f"Missing format module file: {manifest.format.module}")


def _resolve_plugin_key(name: Optional[str], manifest: PluginManifest) -> str:
    key = manifest.name
    if name and name.strip():
        requested = validate_plugin_name(name)
        if requested != key:
            raise PluginError(
                f"manifest name '{key}' must match upload name '{requested}'"
            )
    return key


def _read_manifest_from_dir(content_root: Path) -> Optional[PluginManifest]:
    manifest_path = find_manifest_path(content_root)
    if manifest_path is None:
        return None
    return parse_manifest(manifest_path)


def _build_manifest_dict(
    *,
    name: str,
    version: str,
    display_name: str,
    description: str,
    authors: Sequence[str],
    wrapper_class: str,
    convert_entrypoint: str,
    pe_db_format: str,
    weight_format: str,
    output_columns: Sequence[str],
    required_std_columns: Sequence[str],
    label_column: Optional[str],
    hyperparameters: Sequence[Dict[str, Any]],
    weights: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {
        "name": name,
        "version": version,
        "display_name": display_name,
        "description": description,
        "authors": list(authors),
        "model": {
            "module": "wrapper.py",
            "class": wrapper_class,
            "pe_db_format": pe_db_format,
            "weight_format": weight_format,
        },
    }
    if hyperparameters:
        manifest["model"]["hyperparameters"] = list(hyperparameters)
    if weights:
        manifest["weights"] = weights
    if pe_db_format not in BUILTIN_FORMAT_NAMES:
        format_block: Dict[str, Any] = {
            "module": "convert.py",
            "entrypoint": convert_entrypoint,
        }
        if required_std_columns:
            format_block["required_std_columns"] = list(required_std_columns)
        if output_columns:
            format_block["output_columns"] = list(output_columns)
        if label_column:
            format_block["label_column"] = label_column
        manifest["format"] = format_block
    return manifest


def upload_plugin_bundle(
    *,
    name: Optional[str] = None,
    version: str = "0.1.0",
    display_name: str = "",
    description: str = "",
    authors: Optional[str] = None,
    wrapper_class: str = "",
    convert_entrypoint: str = "convert",
    pe_db_format: Optional[str] = None,
    weight_format: str = "",
    output_columns: Optional[str] = None,
    required_std_columns: Optional[str] = None,
    label_column: Optional[str] = None,
    hyperparameters_json: Optional[str] = None,
    weights_json: Optional[str] = None,
    convert_bytes: Optional[bytes] = None,
    wrapper_bytes: Optional[bytes] = None,
    bundle_zip_bytes: Optional[bytes] = None,
    manifest_bytes: Optional[bytes] = None,
    weight_uploads: Optional[Sequence[Tuple[str, bytes]]] = None,
    replace_existing: bool = False,
) -> Dict[str, Any]:
    """Write a new plugin directory in ``pending`` state.

    Bundle-first upload: provide ``bundle_zip`` and/or ``manifest_bytes`` with code
    files. Plugin name and metadata come from ``manifest.yaml``. Form fields are
    only used when no manifest is supplied.
    """
    staging_dir: Optional[Path] = None
    content_root: Optional[Path] = None
    plugin_dir: Optional[Path] = None
    created_here = False

    try:
        if bundle_zip_bytes is not None:
            content_root, staging_dir = _extract_bundle_zip(bundle_zip_bytes)

        manifest: Optional[PluginManifest] = None
        manifest_write_bytes: Optional[bytes] = None

        if manifest_bytes is not None:
            manifest = parse_manifest_bytes(manifest_bytes)
            manifest_write_bytes = manifest_bytes
        elif content_root is not None:
            manifest = _read_manifest_from_dir(content_root)
            if manifest is None:
                raise PluginError(
                    "bundle zip must include manifest.yaml or manifest.json "
                    "(or upload manifest_file separately)"
                )

        using_form_manifest = manifest is None
        if using_form_manifest:
            if not name or not name.strip():
                raise PluginError(
                    "Plugin name is required when manifest.yaml is not provided"
                )
            if not wrapper_class.strip():
                raise PluginError("wrapper_class is required when manifest.yaml is not provided")
            if not weight_format.strip():
                raise PluginError("weight_format is required when manifest.yaml is not provided")
            key = validate_plugin_name(name)
        else:
            assert manifest is not None
            key = _resolve_plugin_key(name, manifest)

        plugin_dir = plugins_root() / key
        root = plugins_root()
        root.mkdir(parents=True, exist_ok=True)
        shipped = vendor_plugins_root() / key
        if shipped.is_dir() and find_manifest_path(shipped) is not None:
            raise PluginError(
                f"Plugin '{key}' is a vendor model shipped with the repository. "
                "Update it by pull request instead of uploading over it."
            )

        if plugin_dir.is_dir():
            existing = _vendor_plugin_or_none(plugin_dir)
            if existing is not None:
                raise PluginError(
                    f"Plugin '{key}' is a vendor model shipped with the repository. "
                    "Update it by pull request instead of uploading over it."
                )
            status = plugin_status(plugin_dir)
            if status == "active" and not replace_existing:
                raise PluginError(
                    f"Plugin '{key}' is active. Deactivate/delete it before uploading again."
                )
            if status == "pending" and not replace_existing:
                raise PluginError(
                    f"Plugin '{key}' already exists. Delete it or pass replace_existing."
                )
            shutil.rmtree(plugin_dir)

        plugin_dir.mkdir(parents=True, exist_ok=False)
        created_here = True

        if content_root is not None:
            _copy_plugin_contents(content_root, plugin_dir)
        else:
            if convert_bytes is None or wrapper_bytes is None:
                raise PluginError("convert.py and wrapper.py are required when no zip is provided")
            _write_bytes(plugin_dir / "convert.py", convert_bytes)
            _write_bytes(plugin_dir / "wrapper.py", wrapper_bytes)

        if using_form_manifest:
            resolved_pe_db_format = (pe_db_format or key).strip().lower()
            manifest_dict = _build_manifest_dict(
                name=key,
                version=version.strip(),
                display_name=display_name.strip() or key,
                description=description.strip() or "Plugin model",
                authors=_parse_authors(authors),
                wrapper_class=wrapper_class.strip(),
                convert_entrypoint=convert_entrypoint.strip() or "convert",
                pe_db_format=resolved_pe_db_format,
                weight_format=weight_format.strip(),
                output_columns=_parse_csv_list(output_columns),
                required_std_columns=_parse_csv_list(required_std_columns),
                label_column=label_column.strip() if label_column else None,
                hyperparameters=_parse_json_list(hyperparameters_json, "hyperparameters"),
                weights=_parse_json_list(weights_json, "weights"),
            )
            manifest_yaml = build_manifest_yaml(manifest_dict)
            (plugin_dir / "manifest.yaml").write_text(manifest_yaml, encoding="utf-8")
        elif manifest_write_bytes is not None:
            (plugin_dir / "manifest.yaml").write_bytes(manifest_write_bytes)

        if weight_uploads:
            for weight_id, payload in weight_uploads:
                weight_key = weight_id.strip()
                if not weight_key:
                    continue
                weight_dir = plugin_dir / "weights" / weight_key
                weight_dir.mkdir(parents=True, exist_ok=True)
                _write_bytes(weight_dir / "weights.txt", payload)

        final_manifest = load_manifest(plugin_dir)
        _assert_plugin_artifacts(plugin_dir, final_manifest)

        set_plugin_pending(plugin_dir)
        state = read_plugin_state(plugin_dir)
        return {
            "name": key,
            "status": state.get("status"),
            "message": "Plugin uploaded as pending",
        }
    except Exception:
        if created_here and plugin_dir is not None and plugin_dir.is_dir():
            shutil.rmtree(plugin_dir, ignore_errors=True)
        raise
    finally:
        if staging_dir is not None:
            shutil.rmtree(staging_dir, ignore_errors=True)


def _append_validation_log(plugin_dir: Path, message: str) -> None:
    log_path = plugin_dir / VALIDATION_LOG_FILENAME
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(message.rstrip() + "\n")


def _log_validation(
    plugin_dir: Path,
    message: str,
    log_line: Optional[Callable[[str], None]] = None,
) -> None:
    _append_validation_log(plugin_dir, message)
    if log_line is not None:
        log_line(message)


def execute_validation(
    name: str,
    *,
    log_line: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run the validation harness and persist results (blocking worker entrypoint)."""
    plugin_dir = _plugin_dir(name)
    if not plugin_dir.is_dir():
        raise FileNotFoundError(f"Plugin not found: {name}")

    log_path = plugin_dir / VALIDATION_LOG_FILENAME
    log_path.write_text("", encoding="utf-8")
    _log_validation(plugin_dir, f"Validation started for {plugin_dir.name}", log_line)

    try:
        report = validate_plugin_directory(plugin_dir)
        _log_validation(
            plugin_dir,
            f"Validation finished: passed={report.passed} ({len(report.checks)} checks)",
            log_line,
        )
        for check in report.checks:
            _log_validation(
                plugin_dir,
                f"[{'PASS' if check.passed else 'FAIL'}] {check.id}: {check.detail}",
                log_line,
            )
    except Exception as exc:
        _log_validation(plugin_dir, f"Validation crashed: {exc}", log_line)
        report_dict = {
            "plugin_name": plugin_dir.name,
            "passed": False,
            "validated_at": None,
            "checks": [
                {
                    "id": "validation_runner",
                    "passed": False,
                    "detail": str(exc),
                    "duration_ms": 0.0,
                }
            ],
        }
        state = write_validation_report(plugin_dir, report_dict)
        return {
            "plugin_name": plugin_dir.name,
            "validation_report": report_dict,
            "status": state.get("status"),
        }

    report_dict = report.to_dict()
    state = write_validation_report(plugin_dir, report_dict)
    return {
        "plugin_name": plugin_dir.name,
        "validation_report": report_dict,
        "status": state.get("status"),
    }


def run_validation(name: str) -> Dict[str, Any]:
    """Synchronous validation (tests and direct calls)."""
    result = execute_validation(name)
    return {
        "validation_report": result["validation_report"],
        "status": result["status"],
    }


def queue_validation(name: str) -> Dict[str, Any]:
    """Queue an asynchronous validation job for a plugin."""
    plugin_dir = _plugin_dir(name)
    if not plugin_dir.is_dir():
        raise FileNotFoundError(f"Plugin not found: {name}")

    from .scheduler import get_validation_scheduler
    from .validation_jobs import get_job

    job_id = get_validation_scheduler().submit(name)
    manifest = get_job(job_id)
    return {
        "job_id": job_id,
        "plugin_name": manifest["plugin_name"],
        "status": manifest["status"],
        "message": "Validation job queued",
    }


def read_validation_log(name: str, offset: int = 0) -> Tuple[str, int]:
    plugin_dir = _plugin_dir(name)
    if not plugin_dir.is_dir():
        raise FileNotFoundError(f"Plugin not found: {name}")
    log_path = plugin_dir / VALIDATION_LOG_FILENAME
    if not log_path.is_file():
        return "", offset
    data = log_path.read_bytes()
    if offset > len(data):
        offset = len(data)
    chunk = data[offset:].decode("utf-8", errors="replace")
    return chunk, len(data)


def notify_pe_db_plugin_reload() -> Dict[str, Any]:
    try:
        return reload_pe_db_plugins()
    except PeDbAccessError as exc:
        raise PluginError(str(exc)) from exc


def activate_plugin_bundle(name: str) -> Dict[str, Any]:
    plugin_dir = _plugin_dir(name)
    if not plugin_dir.is_dir():
        raise FileNotFoundError(f"Plugin not found: {name}")

    state = read_plugin_state(plugin_dir)
    report = state.get("validation_report") or {}
    if not report.get("passed"):
        raise PluginError(
            "Plugin validation has not passed. Run validate before activate."
        )

    activate_plugin(plugin_dir)
    loaded = reload_active_plugins()
    pe_db_result: Dict[str, Any] = {}
    try:
        pe_db_result = notify_pe_db_plugin_reload()
    except PluginError as exc:
        logger.warning("PE-DB plugin reload failed after activation: %s", exc)
        pe_db_result = {"error": str(exc)}

    final_state = read_plugin_state(plugin_dir)
    return {
        "name": plugin_dir.name,
        "status": final_state.get("status"),
        "ensemble_loaded": loaded,
        "pe_db_reload": pe_db_result,
    }


def _git_checkout() -> bool:
    return (PROJECT_ROOT / ".git").exists()


def vendor_package_path(name: str) -> Path:
    key = validate_plugin_name(name)
    return vendor_plugins_root() / VENDOR_PACKAGE_DIRNAME / f"{key}-vendor-plugin.zip"


def write_vendor_package(plugin_dir: Path) -> Path:
    """Zip a shipped plugin as ``vendor/plugins/<name>/...`` for a repository drop-in."""
    if not plugin_dir.is_dir() or find_manifest_path(plugin_dir) is None:
        raise FileNotFoundError(f"Plugin not found: {plugin_dir.name}")
    dest = vendor_package_path(plugin_dir.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    prefix = Path("vendor") / "plugins" / plugin_dir.name
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(plugin_dir.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            archive.write(path, (prefix / path.relative_to(plugin_dir)).as_posix())
    return dest


def vendor_submission_url(name: str) -> str:
    key = validate_plugin_name(name)
    filename = f"{key}-vendor-plugin.zip"
    title = f"Vendor plugin: {key}"
    body = (
        f"Please add `vendor/plugins/{key}/` from the attached `{filename}`.\n\n"
        "Unzip the archive at the repository root. It already uses that path.\n"
        "PE Hub packaged this bundle. Attach the zip on this page; the gh command is not required."
    )
    return f"https://github.com/{VENDOR_SUBMISSION_REPO}/issues/new?{urlencode({'title': title, 'body': body})}"


def _promote_payload(
    *,
    key: str,
    shipped: Path,
    already_vendor: bool,
    loaded: Optional[List[str]] = None,
    pe_db_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    package = write_vendor_package(shipped)
    relative = _relative_plugin_dir(shipped)
    git_checkout = _git_checkout()
    if git_checkout:
        lead = (
            f"{relative} is already a vendor model."
            if already_vendor
            else (
                f"Moved the model to {relative}. plugins/ stays the local workspace."
            )
        )
        message = (
            f"{lead} Commit that directory in a pull request to ship it. "
            f"A copy is also packaged as {package.name}."
        )
    else:
        message = (
            f"Saved the vendor model at {relative} and packaged {package.name}. "
            "Download the zip and attach it on the GitHub submission page. "
            "The website accepts the file, so the gh command is not required."
        )
    payload: Dict[str, Any] = {
        "name": key,
        "distribution": "vendor",
        "directory": relative,
        "already_vendor": already_vendor,
        "package_path": str(package),
        "package_filename": package.name,
        "submission_url": vendor_submission_url(key),
        "git_checkout": git_checkout,
        "message": message,
    }
    if loaded is not None:
        payload["ensemble_loaded"] = loaded
    if pe_db_result is not None:
        payload["pe_db_reload"] = pe_db_result
    return payload


def promote_plugin_bundle(name: str) -> Dict[str, Any]:
    """Move an active local plugin into ``vendor/plugins/``.

    ``plugins/`` stays the upload workspace. ``vendor/models/`` stays the
    upstream checkout for the built-in models. Shipped plugins are a third
    directory so they can be committed without mixing with local uploads.
    """
    key = validate_plugin_name(name)
    local = plugins_root() / key
    shipped_root = vendor_plugins_root()
    shipped = shipped_root / key
    local_bundle = local.is_dir() and find_manifest_path(local) is not None
    shipped_bundle = shipped.is_dir() and find_manifest_path(shipped) is not None

    if shipped_bundle and not local_bundle:
        return _promote_payload(key=key, shipped=shipped, already_vendor=True)
    if not local_bundle:
        raise FileNotFoundError(f"Plugin not found: {name}")
    if plugin_status(local) != "active":
        raise PluginError("Activate the plugin before making it a vendor model.")
    if shipped.exists():
        raise PluginError(
            f"vendor/plugins/{key} already exists. "
            "Update that shipped model by pull request."
        )

    shipped_root.mkdir(parents=True, exist_ok=True)
    shutil.move(str(local), str(shipped))
    set_manifest_distribution(shipped, "vendor")
    activate_plugin(shipped)
    loaded = reload_active_plugins()
    pe_db_result: Dict[str, Any] = {}
    try:
        pe_db_result = notify_pe_db_plugin_reload()
    except PluginError as exc:
        logger.warning("PE-DB plugin reload failed after promote: %s", exc)
        pe_db_result = {"error": str(exc)}

    return _promote_payload(
        key=key,
        shipped=shipped,
        already_vendor=False,
        loaded=loaded,
        pe_db_result=pe_db_result,
    )


def delete_plugin_bundle(name: str) -> Dict[str, Any]:
    plugin_dir = _plugin_dir(name)
    if not plugin_dir.is_dir():
        raise FileNotFoundError(f"Plugin not found: {name}")
    if _vendor_plugin_or_none(plugin_dir) is not None:
        raise PluginError(
            f"Plugin '{plugin_dir.name}' is a vendor model shipped with the repository. "
            "Remove it by pull request instead of deleting it here."
        )

    status = plugin_status(plugin_dir)
    if status == "active":
        unregister_plugin(plugin_dir.name)
        try:
            notify_pe_db_plugin_reload()
        except PluginError as exc:
            logger.warning("PE-DB plugin reload failed after delete: %s", exc)

    shutil.rmtree(plugin_dir)
    return {"name": plugin_dir.name, "deleted": True}
