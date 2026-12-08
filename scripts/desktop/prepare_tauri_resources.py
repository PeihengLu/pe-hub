#!/usr/bin/env python3
"""Stage Python resources and the platform micromamba binary for Tauri builds.

Run from the repository root (locally or in GitHub Actions) before
``tauri build``.

Outputs:
  pe-hub/src-tauri/binaries/micromamba-<target-triple>[.exe]
  pe-hub/src-tauri/resources/python-bundle/
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import stat
import tarfile
import tempfile
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TAURI_DIR = REPO_ROOT / "pe-hub" / "src-tauri"
BINARIES_DIR = TAURI_DIR / "binaries"
BUNDLE_DIR = TAURI_DIR / "resources" / "python-bundle"

MICROMAMBA_URL_BY_TRIPLE = {
    "aarch64-apple-darwin": "https://micro.mamba.pm/api/micromamba/osx-arm64/latest",
    "x86_64-apple-darwin": "https://micro.mamba.pm/api/micromamba/osx-64/latest",
    "x86_64-pc-windows-msvc": "https://micro.mamba.pm/api/micromamba/win-64/latest",
    "x86_64-unknown-linux-gnu": "https://micro.mamba.pm/api/micromamba/linux-64/latest",
}

EXCLUDE_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".git",
    "tests",
    "build",
    "dist",
    "node_modules",
    "frontend",
    "jobs",
    "weights",
    "*.egg-info",
}


def _detect_host_triple() -> str:
    sys_name = platform.system()
    arch = platform.machine().lower()
    if sys_name == "Darwin":
        return "aarch64-apple-darwin" if arch in {"arm64", "aarch64"} else "x86_64-apple-darwin"
    if sys_name == "Windows":
        return "x86_64-pc-windows-msvc"
    return "x86_64-unknown-linux-gnu"


def _ignore_filter(_src: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        if name in EXCLUDE_DIR_NAMES or name.endswith(".egg-info") or name.endswith(".pyc"):
            ignored.add(name)
    return ignored


def stage_python_bundle() -> None:
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    # Copy Python packages (lightweight source trees only; no weights/jobs/tests).
    for rel in (
        "packages/pe-common",
        "services/pe-db",
        "services/pe-ensemble",
    ):
        src = REPO_ROOT / rel
        dst = BUNDLE_DIR / rel
        print(f"Staging {rel} -> {dst}")
        shutil.copytree(src, dst, ignore=_ignore_filter)

    # Copy vendor/models (source code submodules) excluding large weight checkpoints if any.
    vendor_src = REPO_ROOT / "vendor" / "models"
    if vendor_src.is_dir():
        vendor_dst = BUNDLE_DIR / "vendor" / "models"
        print(f"Staging vendor/models -> {vendor_dst}")
        shutil.copytree(vendor_src, vendor_dst, ignore=_ignore_filter)

    # Copy requirements/constraints.txt and bootstrap_env.py.
    req_dst = BUNDLE_DIR / "requirements"
    req_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "requirements" / "constraints.txt", req_dst / "constraints.txt")

    scripts_dst = BUNDLE_DIR / "scripts"
    scripts_dst.mkdir(parents=True, exist_ok=True)
    for script_name in ("bootstrap_env.py", "download_assets.py"):
        shutil.copy2(
            REPO_ROOT / "scripts" / "desktop" / script_name,
            scripts_dst / script_name,
        )

    # Benchmark runners invoked by the desktop app. Layout matches the repo so
    # the shell helpers can resolve python-env.sh and datasheet-benchmark.
    for rel in (
        "scripts/python-env.sh",
        "scripts/hyperparameter/_common.sh",
        "scripts/experiments/scratch-benchmark/01_tune_matrix.sh",
        "scripts/experiments/scratch-benchmark/03_evaluate_matrix.sh",
        "scripts/experiments/scratch-benchmark/_common.sh",
        "scripts/experiments/datasheet-benchmark/run_benchmark.py",
        "scripts/experiments/datasheet-benchmark/protocol.py",
    ):
        src = REPO_ROOT / rel
        dst = BUNDLE_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"Staging {rel} -> {dst}")
        shutil.copy2(src, dst)


def fetch_micromamba(target_triple: str) -> Path:
    if target_triple not in MICROMAMBA_URL_BY_TRIPLE:
        raise ValueError(f"Unsupported target triple: {target_triple}")

    BINARIES_DIR.mkdir(parents=True, exist_ok=True)
    is_win = "windows" in target_triple
    dest = BINARIES_DIR / f"micromamba-{target_triple}{'.exe' if is_win else ''}"
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"Using cached micromamba binary: {dest}")
        return dest

    url = MICROMAMBA_URL_BY_TRIPLE[target_triple]
    print(f"Downloading micromamba for {target_triple} from {url} ...")

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "micromamba.tar.bz2"
        urllib.request.urlretrieve(url, archive)

        with tarfile.open(archive, "r:bz2") as tf:
            member_name = "Library/bin/micromamba.exe" if is_win else "bin/micromamba"
            member = next((m for m in tf.getmembers() if m.name.endswith(member_name)), None)
            if member is None:
                raise RuntimeError(f"Could not find {member_name} inside {url}")
            extracted = tf.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"Failed to read {member.name} from archive")
            dest.write_bytes(extracted.read())

    if not is_win:
        dest.chmod(dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    print(f"Staged micromamba sidecar: {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage Tauri desktop resources and micromamba sidecar")
    parser.add_argument(
        "--target",
        default=_detect_host_triple(),
        help="Rust target triple (e.g. aarch64-apple-darwin, x86_64-pc-windows-msvc)",
    )
    parser.add_argument(
        "--skip-micromamba",
        action="store_true",
        help="Stage python-bundle only without downloading micromamba",
    )
    args = parser.parse_args()

    stage_python_bundle()
    if not args.skip_micromamba:
        fetch_micromamba(args.target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
