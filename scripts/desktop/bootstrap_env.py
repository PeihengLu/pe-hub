#!/usr/bin/env python3
"""Bootstrap the PE-Hub desktop managed Python 3.11 environment.

Invoked by the Tauri desktop app during first-run setup (or repair) after
``micromamba`` has created the base Python 3.11 environment at ``--env-dir``.
Works on macOS (arm64 / x86_64) and Windows (x86_64) with graceful handling
of platform-optional dependencies (ViennaRNA and OptiPrime/JAX on Windows).
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _log(msg: str) -> None:
    print(msg, flush=True)


def _run(cmd: list[str], *, env: dict[str, str] | None = None, check: bool = True) -> int:
    _log(f"$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=env)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command exited with status {proc.returncode}: {' '.join(cmd)}")
    return proc.returncode


def _env_python(env_dir: Path) -> Path:
    if platform.system() == "Windows":
        return env_dir / "python.exe"
    return env_dir / "bin" / "python"


def _patch_rs3_lightgbm(python_exe: Path) -> None:
    """Patch rs3/seq.py for LightGBM 4.x compatibility (matches scripts/install-optiprime-deps.sh)."""
    patch_code = r"""
from pathlib import Path
import inspect
import rs3

seq_py = Path(inspect.getfile(rs3)).parent / "seq.py"
text = seq_py.read_text(encoding="utf-8")
needle = (
    "    model = joblib.load(os.path.join(os.path.dirname(__file__), 'RuleSet3.pkl'))\n"
    "    return model"
)
patch = (
    "    model = joblib.load(os.path.join(os.path.dirname(__file__), 'RuleSet3.pkl'))\n"
    "    # RuleSet3.pkl targets LightGBM 3.x; 4.x predict() requires _n_classes.\n"
    "    if getattr(model, '_n_classes', None) is None:\n"
    "        model._n_classes = 1\n"
    "    return model"
)
if "model._n_classes = 1" in text:
    print("rs3 LightGBM patch already applied")
elif needle in text:
    seq_py.write_text(text.replace(needle, patch, 1), encoding="utf-8")
    print(f"Patched {seq_py} for LightGBM 4.x compatibility")
else:
    print("Warning: could not auto-patch rs3/seq.py; OptiPrime RS3 scoring may fail")
"""
    _run([str(python_exe), "-c", patch_code], check=False)


def _probe_module(python_exe: Path, module_name: str) -> bool:
    rc = subprocess.run(
        [str(python_exe), "-c", f"import importlib; importlib.import_module({module_name!r})"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode
    return rc == 0


def _ensure_app_data_dirs(app_data_dir: Path, bundle_dir: Path) -> None:
    """Create mutable workspace directories in app-data and seed vendor/models if needed."""
    for rel in ("datasets", "weights", "jobs", "plugins", "bin", "vendor/plugins"):
        (app_data_dir / rel).mkdir(parents=True, exist_ok=True)

    # Seed vendor/models into app-data if bundled and not already present.
    bundled_vendor = bundle_dir / "vendor" / "models"
    target_vendor = app_data_dir / "vendor" / "models"
    if bundled_vendor.is_dir() and not target_vendor.exists():
        _log(f"Copying bundled vendor models to {target_vendor} ...")
        shutil.copytree(bundled_vendor, target_vendor)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bootstrap PE-Hub desktop Python environment")
    parser.add_argument("--micromamba", required=True, type=Path, help="Path to micromamba binary")
    parser.add_argument("--env-dir", required=True, type=Path, help="Target conda/micromamba prefix")
    parser.add_argument("--bundle-dir", required=True, type=Path, help="Bundled python-bundle resource dir")
    parser.add_argument("--app-data-dir", required=True, type=Path, help="Writable PE-Hub app data dir")
    parser.add_argument("--install-optiprime", action="store_true", help="Install OptiPrime (JAX/Flax/rs3)")
    parser.add_argument(
        "--skip-conda-create",
        action="store_true",
        help="Skip micromamba create (already executed by Tauri Rust bootstrapper)",
    )
    parser.add_argument("--app-version", default="0.2.0", help="Desktop app version string")
    args = parser.parse_args(argv)

    is_windows = platform.system() == "Windows"
    micromamba = args.micromamba.resolve()
    env_dir = args.env_dir.resolve()
    bundle_dir = args.bundle_dir.resolve()
    app_data_dir = args.app_data_dir.resolve()
    mamba_root = app_data_dir / "micromamba"
    mamba_root.mkdir(parents=True, exist_ok=True)

    _ensure_app_data_dirs(app_data_dir, bundle_dir)

    base_env = os.environ.copy()
    base_env["MAMBA_ROOT_PREFIX"] = str(mamba_root)

    # 1. Create Python 3.11 environment via micromamba (when invoked standalone).
    if not args.skip_conda_create:
        conda_specs = [
            "python=3.11.*",
            "pip>=24",
            "lightgbm>=3.0.0,<=3.3.5",
        ]
        channels = ["-c", "conda-forge"]
        if not is_windows:
            conda_specs.append("viennarna>=2.5")
            channels.extend(["-c", "bioconda"])

        _log("Creating/updating Python 3.11 environment with micromamba ...")
        _run(
            [
                str(micromamba),
                "create",
                "-y",
                "-p",
                str(env_dir),
                *channels,
                *conda_specs,
            ],
            env=base_env,
        )

    # On Windows, attempt ViennaRNA via pip best-effort (graceful optional).
    python_exe = _env_python(env_dir)
    if not python_exe.exists():
        raise RuntimeError(f"Expected Python interpreter at {python_exe} after micromamba create")

    pip_env = base_env.copy()
    pip_env.pop("PIP_CONSTRAINT", None)
    constraints = bundle_dir / "requirements" / "constraints.txt"
    # Pass constraints via `-c` rather than PIP_CONSTRAINT because pip splits
    # PIP_CONSTRAINT on whitespace (breaking paths like `/Applications/PE Hub.app/...`).
    constraint_args = ["-c", str(constraints)] if constraints.is_file() else []

    if is_windows:
        _log("Checking optional ViennaRNA availability on Windows (best-effort) ...")
        rc = _run(
            [str(python_exe), "-m", "pip", "install", *constraint_args, "ViennaRNA"],
            env=pip_env,
            check=False,
        )
        if rc != 0:
            _log(
                "Note: ViennaRNA is not available as a prebuilt Windows wheel. "
                "DeepPrime, OPED, and PRIDICT2 core workflows remain available; "
                "RNA MFE thermodynamic conversion requires macOS/Linux or a custom ViennaRNA build."
            )

    # 2. Install PE-Hub Python packages from bundled source tree.
    pe_common = bundle_dir / "packages" / "pe-common"
    pe_db = bundle_dir / "services" / "pe-db"
    pe_ensemble = bundle_dir / "services" / "pe-ensemble"

    _log("Installing pe-common, pe-db, and pe-ensemble ...")
    # Upgrade scipy to 1.17.x explicitly: conda-forge lightgbm<=3.3.5 can pull in
    # scipy 1.15.x, whose macOS PROPACK wheel fails dyld on Darwin 27+.
    _run([str(python_exe), "-m", "pip", "install", "--upgrade", *constraint_args, "scipy>=1.17,<1.18"], env=pip_env)
    _run([str(python_exe), "-m", "pip", "install", *constraint_args, str(pe_common)], env=pip_env)
    _run([str(python_exe), "-m", "pip", "install", *constraint_args, str(pe_db)], env=pip_env)
    _run(
        [str(python_exe), "-m", "pip", "install", *constraint_args, f"{pe_ensemble}[library]"],
        env=pip_env,
    )

    # 3. Optional OptiPrime / JAX stack (graceful on Windows).
    warnings: list[str] = []
    if args.install_optiprime:
        _log("Installing optional OptiPrime dependencies (JAX/Flax/rs3) ...")
        rc_opt = _run(
            [str(python_exe), "-m", "pip", "install", *constraint_args, f"{pe_ensemble}[optiprime]"],
            env=pip_env,
            check=False,
        )
        rc_rs3 = _run(
            [str(python_exe), "-m", "pip", "install", "rs3", "--no-deps"],
            env=pip_env,
            check=False,
        )
        if rc_opt == 0 and rc_rs3 == 0:
            _patch_rs3_lightgbm(python_exe)
        else:
            msg = (
                "OptiPrime optional dependencies did not fully install on this platform. "
                "DeepPrime, OPED, and PRIDICT2 remain available."
            )
            _log(f"Warning: {msg}")
            warnings.append(msg)

    has_viennarna = _probe_module(python_exe, "RNA")
    has_optiprime = _probe_module(python_exe, "jax") and _probe_module(python_exe, "rs3")

    marker = env_dir / ".pe_hub_bootstrap.json"
    marker.write_text(
        json.dumps(
            {
                "app_version": args.app_version,
                "platform": platform.system(),
                "arch": platform.machine(),
                "python": str(python_exe),
                "has_viennarna": has_viennarna,
                "has_optiprime": has_optiprime,
                "warnings": warnings,
                "bootstrapped_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _log("PE-Hub Python environment bootstrap complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
