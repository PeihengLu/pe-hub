#!/usr/bin/env python3
"""Pack starter datasets and pretrained base weights for the desktop-assets-v1 GitHub Release.

Outputs:
  dist/desktop-assets/pe-hub-datasets-starter.zip
  dist/desktop-assets/pe-hub-base-weights.zip
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _add_dir(zf: zipfile.ZipFile, src_dir: Path, arc_prefix: str) -> int:
    count = 0
    for path in sorted(src_dir.rglob("*")):
        if not path.is_file() or path.name == ".DS_Store":
            continue
        rel = path.relative_to(src_dir)
        zf.write(path, f"{arc_prefix}/{rel.as_posix()}")
        count += 1
    return count


def pack_starter_datasets(out_dir: Path) -> Path:
    dest = out_dir / "pe-hub-datasets-starter.zip"
    datasets_root = REPO_ROOT / "datasets"
    total = 0
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for sub in ("catalog", "standardized"):
            sub_dir = datasets_root / sub
            if sub_dir.is_dir():
                total += _add_dir(zf, sub_dir, f"datasets/{sub}")
    print(f"Wrote {dest} ({total} files, {dest.stat().st_size / (1024 * 1024):.1f} MB)")
    return dest


def pack_base_weights(out_dir: Path) -> Path:
    dest = out_dir / "pe-hub-base-weights.zip"
    weights_root = REPO_ROOT / "services" / "pe-ensemble" / "weights"
    registry_path = weights_root / "registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))

    total = 0
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(registry_path, "weights/registry.json")
        total += 1
        for entry in registry.get("entries", []):
            model = entry.get("model")
            weight_id = entry.get("id")
            if not model or not weight_id:
                continue
            entry_dir = weights_root / model / weight_id
            if entry_dir.is_dir():
                total += _add_dir(zf, entry_dir, f"weights/{model}/{weight_id}")
    print(f"Wrote {dest} ({total} files, {dest.stat().st_size / (1024 * 1024):.1f} MB)")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack PE-Hub desktop starter datasets and base weights")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "dist" / "desktop-assets",
        help="Output directory for release zip files",
    )
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_zip = pack_starter_datasets(out_dir)
    wt_zip = pack_base_weights(out_dir)

    print("\nPublish to GitHub Releases with:")
    print(
        f"  gh release create desktop-assets-v1 \\\n"
        f"    {ds_zip} \\\n"
        f"    {wt_zip} \\\n"
        f'    --title "Desktop starter datasets & base weights" \\\n'
        f'    --notes "Starter catalog/standardized datasets and vendor pretrained weights for PE Hub Desktop."'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
