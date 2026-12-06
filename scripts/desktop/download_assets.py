#!/usr/bin/env python3
"""Download and install PE-Hub desktop data & model weight bundles.

Streams progress to stdout so the Tauri desktop app can display live download
and extraction status inside the First-Run Setup Wizard and Desktop Settings.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_REPO = os.getenv("PE_HUB_ASSETS_REPO", "PeihengLu/pe-hub")

ASSET_CATALOG: dict[str, dict[str, str]] = {
    "starter-datasets": {
        "label": "Starter Catalog & Standardized Datasets",
        "release": "desktop-assets-v1",
        "filename": "pe-hub-datasets-starter.zip",
        "target": "datasets",
    },
    "base-weights": {
        "label": "Pretrained Base Model Weights",
        "release": "desktop-assets-v1",
        "filename": "pe-hub-base-weights.zip",
        "target": "weights",
    },
    "scratch-weights": {
        "label": "Scratch Benchmark Weights (135 seeds)",
        "release": "experiment-weights-v1",
        "filename": "scratch-benchmark-weights.zip",
        "target": "weights",
    },
}


def _log(msg: str) -> None:
    print(msg, flush=True)


def _asset_url(asset_id: str, repo: str) -> str:
    spec = ASSET_CATALOG[asset_id]
    return (
        f"https://github.com/{repo}/releases/download/"
        f"{spec['release']}/{spec['filename']}"
    )


def _download_file(url: str, dest: Path, label: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "pe-hub-desktop/0.2.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        last_pct = -5
        chunk_size = 1024 * 256
        with dest.open("wb") as fh:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int(downloaded * 100 / total)
                    if pct >= last_pct + 5 or pct == 100:
                        last_pct = pct
                        mb_done = downloaded / (1024 * 1024)
                        mb_total = total / (1024 * 1024)
                        _log(f"[download] {label}: {pct}% ({mb_done:.1f} / {mb_total:.1f} MB)")
                elif downloaded % (5 * 1024 * 1024) < chunk_size:
                    _log(f"[download] {label}: {downloaded / (1024 * 1024):.1f} MB")


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (dest_resolved / member.filename).resolve()
            if not str(member_path).startswith(str(dest_resolved)):
                raise RuntimeError(f"Unsafe zip entry path: {member.filename}")
        zf.extractall(dest_resolved)


def _merge_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            _merge_tree(item, target)
        else:
            shutil.copy2(item, target)


def _install_extracted(
    asset_id: str,
    extracted_dir: Path,
    datasets_dst: Path,
    weights_dst: Path,
) -> None:
    spec = ASSET_CATALOG[asset_id]
    target_kind = spec["target"]

    if target_kind == "datasets":
        # Accept either zip root containing datasets/{catalog,standardized} or catalog/standardized directly.
        if (extracted_dir / "datasets").is_dir():
            _merge_tree(extracted_dir / "datasets", datasets_dst)
        else:
            _merge_tree(extracted_dir, datasets_dst)
        return

    if (extracted_dir / "scratch-benchmark-weights" / "weights").is_dir():
        weights_src = extracted_dir / "scratch-benchmark-weights" / "weights"
    elif (extracted_dir / "weights").is_dir():
        weights_src = extracted_dir / "weights"
    else:
        weights_src = extracted_dir

    _merge_tree(weights_src, weights_dst)


def _load_manifest(path: Path) -> dict:
    if not path.is_file():
        return {"installed": [], "updated_at": None}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"installed": [], "updated_at": None}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download PE-Hub desktop data & weight bundles")
    parser.add_argument("--app-data-dir", required=True, type=Path)
    parser.add_argument("--datasets-dir", type=Path, default=None)
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument(
        "--assets",
        nargs="+",
        required=True,
        choices=sorted(ASSET_CATALOG.keys()),
        help="Asset bundle IDs to download and install",
    )
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/repo hosting releases")
    parser.add_argument(
        "--best-effort",
        action="store_true",
        help="Warn instead of failing if an asset release is not published yet (HTTP 404)",
    )
    args = parser.parse_args(argv)

    app_data_dir = args.app_data_dir.resolve()
    app_data_dir.mkdir(parents=True, exist_ok=True)
    datasets_dst = (args.datasets_dir or (app_data_dir / "datasets")).resolve()
    weights_dst = (args.weights_dir or (app_data_dir / "weights")).resolve()
    manifest_path = app_data_dir / ".pe_hub_assets.json"
    manifest = _load_manifest(manifest_path)
    installed: list[str] = list(manifest.get("installed", []))
    warnings: list[str] = []

    for asset_id in args.assets:
        spec = ASSET_CATALOG[asset_id]
        url = _asset_url(asset_id, args.repo)
        _log(f"==> Downloading {spec['label']} ({url})")

        with tempfile.TemporaryDirectory(prefix="pe-hub-asset-") as tmp:
            tmp_dir = Path(tmp)
            zip_path = tmp_dir / spec["filename"]
            extract_dir = tmp_dir / "extracted"
            extract_dir.mkdir(parents=True, exist_ok=True)

            try:
                _download_file(url, zip_path, spec["label"])
            except urllib.error.HTTPError as exc:
                if exc.code == 404 and args.best_effort:
                    msg = (
                        f"Release asset '{spec['filename']}' is not published yet at "
                        f"{args.repo} ({spec['release']}). Skipping for now."
                    )
                    _log(f"Warning: {msg}")
                    warnings.append(msg)
                    continue
                raise RuntimeError(f"Failed to download {url}: HTTP {exc.code}") from exc

            _log(f"Extracting {spec['filename']} ...")
            _safe_extract_zip(zip_path, extract_dir)
            _install_extracted(asset_id, extract_dir, datasets_dst, weights_dst)
            _log(f"Installed {spec['label']}.")

            if asset_id not in installed:
                installed.append(asset_id)

    manifest_path.write_text(
        json.dumps(
            {
                "installed": installed,
                "warnings": warnings,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _log("Data & weights update complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
