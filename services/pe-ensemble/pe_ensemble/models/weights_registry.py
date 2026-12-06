"""Central registry for pe-ensemble model weight sets.

All pretrained and service-trained weights live under ``WEIGHTS_ROOT`` (default:
``services/pe-ensemble/weights``). Each weight set is a directory with a
``manifest.json``.

Git-tracked sources (``vendor``, ``plugin``) are indexed in ``registry.json``.
Local / user-trained weights are indexed in ``local_registry.json``, which is
gitignored along with the weight directories themselves.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from .registry import model_registry

REGISTRY_FILENAME = "registry.json"
LOCAL_REGISTRY_FILENAME = "local_registry.json"
MANIFEST_FILENAME = "manifest.json"
TRAIN_LOCI_FILENAME = "train_target_loci.json"

# Sources whose weight files and registry entries are committed to git.
GIT_TRACKED_SOURCES = frozenset({"vendor", "plugin"})


def is_git_tracked_source(source: Optional[str]) -> bool:
    """Return True when ``source`` should be indexed in the committed registry."""
    return (source or "trained") in GIT_TRACKED_SOURCES


def loci_fingerprint(loci: Iterable[str]) -> str:
    """Return a deterministic fingerprint over a set of target-locus IDs."""
    unique = sorted({str(value) for value in loci if value})
    digest = hashlib.sha1("\n".join(unique).encode("utf-8")).hexdigest()
    return f"sha1:{digest}"


def _known_models() -> tuple[str, ...]:
    return model_registry.names()


def _assert_known_model(model: str) -> None:
    known = _known_models()
    if known and model not in known:
        raise ValueError(f"Unknown model '{model}'. Supported: {known}")


def weights_root() -> Path:
    """Resolve the persistent weights directory."""
    env = os.getenv("WEIGHTS_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return (Path(__file__).resolve().parents[2] / "weights").resolve()


def _entry_dir(model: str, weight_id: str) -> Path:
    return weights_root() / model / weight_id


def _registry_path() -> Path:
    return weights_root() / REGISTRY_FILENAME


def _local_registry_path() -> Path:
    return weights_root() / LOCAL_REGISTRY_FILENAME


@contextmanager
def _registry_lock():
    """Serialize registry index rebuilds across processes.

    ``rebuild_index`` scans the weights tree and then rewrites both index files.
    Without a lock, a concurrent ``register`` finishing mid-scan is dropped from
    the index until something triggers another rebuild. The CLI, the API server
    and SLURM jobs can all share one ``WEIGHTS_ROOT``, so an in-process mutex is
    not enough.
    """
    root = weights_root()
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".registry.lock"
    handle = open(lock_path, "a+")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except OSError:
            # Locking is unsupported on some network filesystems; a serialized
            # rebuild is preferable to failing the whole registration.
            pass
        yield
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        handle.close()


def _write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON via a temp file + rename so readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp_path.replace(path)


def _write_registry_payload(path: Path, entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    payload = {
        "version": 1,
        "updated_at": _utc_now_iso(),
        "count": len(entries),
        "entries": entries,
    }
    _write_json_atomic(path, payload)
    return payload


def _load_registry_entries(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return []
    entries = payload.get("entries")
    return list(entries) if isinstance(entries, list) else []


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower())
    return slug.strip("-") or "custom"


def _scope_from_metadata(metadata: Dict[str, Any]) -> str:
    """Build a scope slug from training filters / model kwargs."""
    parts: List[str] = []
    model_kwargs = metadata.get("model_kwargs") or {}
    training = metadata.get("training") or {}
    filters = training.get("filters") or {}

    for key in ("cell_line", "cell_type", "pe_system"):
        raw = model_kwargs.get(key) or filters.get(key)
        if raw is None:
            continue
        if isinstance(raw, list):
            parts.extend(str(v) for v in raw if v)
        else:
            parts.append(str(raw))

    if not parts:
        return "custom"
    return _slugify("-".join(parts))


def generate_id(model: str, metadata: Optional[Dict[str, Any]] = None, when: Optional[datetime] = None) -> str:
    """Generate a structured weight-set ID for a trained run."""
    metadata = metadata or {}
    when = when or datetime.now(timezone.utc)
    scope = _scope_from_metadata(metadata)
    date_part = when.strftime("%Y%m%d")
    shortid = uuid.uuid4().hex[:6]
    return f"{model}__{scope}__{date_part}__{shortid}"


def _read_manifest(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _write_manifest(entry_dir: Path, manifest: Dict[str, Any]) -> None:
    entry_dir.mkdir(parents=True, exist_ok=True)
    # The manifest is what makes an entry resolvable, so a truncated write would
    # strand the weight files beside it.
    _write_json_atomic(entry_dir / MANIFEST_FILENAME, manifest)


def _normalized_loci_list(train_target_loci: Optional[Iterable[str]]) -> Optional[list[str]]:
    if train_target_loci is None:
        return None
    return sorted({str(value) for value in train_target_loci if value})


def _write_training_loci(entry_dir: Path, loci: Optional[list[str]]) -> None:
    if loci is None:
        return
    _write_json_atomic(entry_dir / TRAIN_LOCI_FILENAME, {"target_uids": loci})


def _manifest_summary(manifest: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": manifest["id"],
        "model": manifest["model"],
        "label": manifest.get("label", manifest["id"]),
        "source": manifest.get("source", "trained"),
        "format": manifest.get("format"),
        "created_at": manifest.get("created_at"),
        "metrics": manifest.get("metrics"),
        "notes": manifest.get("notes"),
    }


def rebuild_index() -> Dict[str, Any]:
    """Rebuild git-tracked and local registry indexes from per-entry manifests.

    Returns the merged payload (tracked + local) for callers that want a full
    snapshot; only ``registry.json`` is meant to be committed.
    """
    root = weights_root()
    root.mkdir(parents=True, exist_ok=True)
    tracked: List[Dict[str, Any]] = []
    local: List[Dict[str, Any]] = []
    # Hold the lock across scan *and* write: an entry registered between the two
    # would otherwise be missing from the index it just triggered.
    with _registry_lock():
        model_dirs = sorted(p for p in root.iterdir() if p.is_dir())
        for model_dir in model_dirs:
            if not model_dir.is_dir():
                continue
            for entry_dir in sorted(model_dir.iterdir()):
                manifest_path = entry_dir / MANIFEST_FILENAME
                if not entry_dir.is_dir() or not manifest_path.is_file():
                    continue
                manifest = _read_manifest(manifest_path)
                summary = _manifest_summary(manifest)
                if is_git_tracked_source(summary.get("source")):
                    tracked.append(summary)
                else:
                    local.append(summary)

        tracked_payload = _write_registry_payload(_registry_path(), tracked)
        local_payload = _write_registry_payload(_local_registry_path(), local)

    return {
        "version": 1,
        "updated_at": tracked_payload["updated_at"],
        "count": tracked_payload["count"] + local_payload["count"],
        "entries": tracked + local,
        "tracked_count": tracked_payload["count"],
        "local_count": local_payload["count"],
    }


def _merged_registry_entries(*, force_rebuild: bool = False) -> List[Dict[str, Any]]:
    registry_file = _registry_path()
    local_file = _local_registry_path()
    if force_rebuild or not registry_file.is_file():
        return rebuild_index()["entries"]

    tracked = _load_registry_entries(registry_file)
    local = _load_registry_entries(local_file)
    if not tracked and not local:
        return rebuild_index()["entries"]

    # Older checkouts mixed trained entries into registry.json; split on read.
    if any(not is_git_tracked_source(entry.get("source")) for entry in tracked):
        return rebuild_index()["entries"]

    return tracked + local


def _entry_is_present(model: str, weight_id: str) -> bool:
    """True when the indexed weight set has a directory and manifest on disk.

    The index can list ids whose checkpoint folders were never copied (a
    registry pulled from ARC without the weight directories). Those ids are
    not selectable.
    """
    if not weight_id:
        return False
    entry_dir = _entry_dir(model, weight_id)
    return entry_dir.is_dir() and (entry_dir / MANIFEST_FILENAME).is_file()


def list_entries(model: str) -> List[Dict[str, Any]]:
    """List on-disk weight sets for a model (rebuilds the index if missing)."""
    _assert_known_model(model)
    entries = [
        entry
        for entry in _merged_registry_entries()
        if entry.get("model") == model
        and _entry_is_present(model, str(entry.get("id") or ""))
    ]
    return sorted(entries, key=lambda entry: str(entry.get("id") or ""))



def list_weight_ids(model: str) -> List[str]:
    """Return weight IDs for backward-compatible callers."""
    return [entry["id"] for entry in list_entries(model)]


def resolve_dir(model: str, weight_id: str) -> Path:
    """Resolve a weight ID to its on-disk directory."""
    entry = _entry_dir(model, weight_id)
    if not entry.is_dir():
        available = list_weight_ids(model)
        raise ValueError(
            f"Unknown {model} weights '{weight_id}'. Available: {available}"
        )
    manifest_path = entry / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise ValueError(f"Weight entry '{weight_id}' is missing {MANIFEST_FILENAME}.")
    return entry


def get_manifest(model: str, weight_id: str) -> Dict[str, Any]:
    return _read_manifest(resolve_dir(model, weight_id) / MANIFEST_FILENAME)


def _remove_trained_dir(model: str, weight_id: str) -> None:
    """Delete one trained weight directory. Does not rebuild the index."""
    _assert_known_model(model)
    manifest = get_manifest(model, weight_id)
    source = str(manifest.get("source") or "trained")
    if is_git_tracked_source(source):
        raise PermissionError(
            f"Weight '{weight_id}' is a {source} weight shipped with the repository. "
            "Remove it by pull request instead of deleting it here."
        )
    shutil.rmtree(resolve_dir(model, weight_id))


def delete_entry(model: str, weight_id: str) -> Dict[str, Any]:
    """Remove a trained weight set from disk and the local index.

    Vendor and plugin weights are shipped with the repository. Deleting them
    here would only last until the next checkout or plugin load.
    """
    _remove_trained_dir(model, weight_id)
    rebuild_index()
    return {"model": model, "id": weight_id, "deleted": True}


def delete_entries(items: List[tuple[str, str]]) -> Dict[str, Any]:
    """Delete trained weight sets and rebuild the index once.

    Shipped vendor and plugin weights, and unknown ids, are reported in
    ``refused`` and left on disk. Trained sets in the same request are removed.
    """
    if not items:
        raise ValueError("No weights to delete")

    seen: set[tuple[str, str]] = set()
    deleted: List[Dict[str, Any]] = []
    refused: List[Dict[str, str]] = []
    for model, weight_id in items:
        key = (model, weight_id)
        if key in seen:
            continue
        seen.add(key)
        try:
            _remove_trained_dir(model, weight_id)
        except PermissionError as exc:
            refused.append({"model": model, "id": weight_id, "error": str(exc)})
        except (ValueError, FileNotFoundError) as exc:
            refused.append({"model": model, "id": weight_id, "error": str(exc)})
        else:
            deleted.append({"model": model, "id": weight_id, "deleted": True})

    if deleted:
        rebuild_index()
    return {
        "deleted": deleted,
        "refused": refused,
        "deleted_count": len(deleted),
    }


def register(
    model: str,
    *,
    weight_id: Optional[str] = None,
    label: Optional[str] = None,
    source: str = "trained",
    format_name: str,
    metadata: Optional[Dict[str, Any]] = None,
    populate: Callable[[Path], None],
    files: Optional[Iterable[str]] = None,
    rebuild: bool = True,
) -> str:
    """Create a new weight entry directory and register it.

    ``populate(dest_dir)`` must write weight files into the new entry directory.
    """
    _assert_known_model(model)

    metadata = dict(metadata or {})
    weight_id = weight_id or generate_id(model, metadata)
    entry_dir = _entry_dir(model, weight_id)
    if entry_dir.exists():
        raise FileExistsError(f"Weight entry already exists: {entry_dir}")

    entry_dir.mkdir(parents=True, exist_ok=False)
    try:
        populate(entry_dir)
        if files is None:
            files = sorted(
                p.name
                for p in entry_dir.iterdir()
                if p.is_file() and p.name != MANIFEST_FILENAME
            )
        manifest: Dict[str, Any] = {
            "id": weight_id,
            "model": model,
            "label": label or weight_id,
            "source": source,
            "format": format_name,
            "created_at": _utc_now_iso(),
            "files": list(files),
            "provenance": metadata.get("provenance") or {"vendor_origin": None},
            "training": metadata.get("training"),
            "metrics": metadata.get("metrics"),
            "notes": metadata.get("notes"),
        }
        _write_manifest(entry_dir, manifest)
    except Exception:
        shutil.rmtree(entry_dir, ignore_errors=True)
        raise

    if rebuild:
        # rebuild_index() takes the registry lock itself.
        rebuild_index()
    return weight_id


def register_from_directory(
    model: str,
    src_dir: Path,
    *,
    weight_id: str,
    label: str,
    source: str,
    format_name: str,
    metadata: Optional[Dict[str, Any]] = None,
    move: bool = False,
    rebuild: bool = True,
) -> str:
    """Register an existing directory of weight files."""
    src_dir = src_dir.resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")

    def populate(dest: Path) -> None:
        for item in src_dir.iterdir():
            if item.name == MANIFEST_FILENAME:
                continue
            target = dest / item.name
            if move:
                shutil.move(str(item), str(target))
            else:
                if item.is_dir():
                    shutil.copytree(item, target)
                else:
                    shutil.copy2(item, target)

    return register(
        model,
        weight_id=weight_id,
        label=label,
        source=source,
        format_name=format_name,
        metadata=metadata,
        populate=populate,
        rebuild=rebuild,
    )


def register_trained_model(
    model: str,
    wrapper: Any,
    *,
    metadata: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    notes: Optional[str] = None,
    weight_id: Optional[str] = None,
    label: Optional[str] = None,
    train_target_loci: Optional[Iterable[str]] = None,
) -> str:
    """Persist a trained in-memory model wrapper into the registry.

    When ``train_target_loci`` is provided, the universal target-locus IDs the
    model was trained on are written to a ``train_target_loci.json`` sidecar so
    that evaluation can detect data leakage between train and test data.
    """
    from .registry import model_registry

    metadata = dict(metadata or {})
    if metrics is not None:
        metadata["metrics"] = metrics
    if notes:
        metadata["notes"] = notes

    loci = _normalized_loci_list(train_target_loci)

    spec = model_registry.get(model)
    format_name = spec.weight_format

    def populate(dest: Path) -> None:
        wrapper.save_to_registry(dest)
        _write_training_loci(dest, loci)

    auto_label = label
    if auto_label is None:
        scope = _scope_from_metadata(metadata)
        auto_label = f"{model.title()} - {scope.replace('-', ' ')} ({datetime.now(timezone.utc):%Y-%m-%d})"

    return register(
        model,
        weight_id=weight_id,
        label=auto_label,
        source="trained",
        format_name=format_name,
        metadata=metadata,
        populate=populate,
    )


def write_training_provenance(
    model: str,
    weight_id: str,
    *,
    training: Dict[str, Any],
    train_target_loci: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Backfill or update manifest training metadata and loci sidecar."""
    entry_dir = resolve_dir(model, weight_id)
    manifest = get_manifest(model, weight_id)
    manifest["training"] = dict(training)
    _write_manifest(entry_dir, manifest)
    _write_training_loci(entry_dir, _normalized_loci_list(train_target_loci))
    return manifest


def _resolve_provenance_dir(model: str, weight_id: str) -> Optional[Path]:
    """Resolve a weight directory, stripping a PRIDICT2 ``__HEK`` / ``__K562`` suffix."""
    try:
        return resolve_dir(model, weight_id)
    except ValueError:
        pass
    # PRIDICT2 vendor runs are multi-head (e.g. decoder_HEK.pkl), and the UI
    # selects weights using a `{base_run_id}__{cell_type}` suffix. Training
    # provenance lives under the base run directory.
    if model == "pridict2" and "__" in weight_id:
        base_id = weight_id.rsplit("__", 1)[0]
        if base_id and base_id != weight_id:
            try:
                return resolve_dir(model, base_id)
            except ValueError:
                return None
    return None


def load_training_loci(model: str, weight_id: str) -> Optional[set[str]]:
    """Return the universal target-locus IDs a weight set was trained on.

    Returns ``None`` when provenance is unavailable (e.g. vendor pretrained
    weights), which callers should treat as "training data unknown".
    """
    entry_dir = _resolve_provenance_dir(model, weight_id)
    if entry_dir is None:
        return None
    loci_path = entry_dir / TRAIN_LOCI_FILENAME
    if not loci_path.is_file():
        return None
    try:
        with open(loci_path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    uids = payload.get("target_uids")
    if not isinstance(uids, list):
        return None
    return {str(value) for value in uids if value}


def load_training_provenance(model: str, weight_id: str) -> Optional[Dict[str, Any]]:
    """Return the recorded training ``data_provenance`` block, if any."""
    training = load_training_metadata(model, weight_id)
    if training is None:
        return None
    provenance = training.get("data_provenance")
    return provenance if isinstance(provenance, dict) else None


def load_training_metadata(model: str, weight_id: str) -> Optional[Dict[str, Any]]:
    """Return the full ``training`` block from a weight manifest, if recorded."""
    entry_dir = _resolve_provenance_dir(model, weight_id)
    if entry_dir is None:
        return None
    try:
        manifest = _read_manifest(entry_dir / MANIFEST_FILENAME)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    training = manifest.get("training")
    return training if isinstance(training, dict) else None
