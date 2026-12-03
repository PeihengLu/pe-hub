# PE Hub Desktop Application (Tauri v2)

PE Hub can be packaged as a native desktop application for **macOS** (Apple Silicon & Intel `.dmg`), **Windows** (x64 NSIS `.exe`), and **Linux** (x64 `.AppImage`, `.deb`, `.rpm`) using Tauri v2 and GitHub Actions CI.

## Architecture (Option A: Managed Python Environment)

Instead of bundling a multi-gigabyte offline ML runtime inside the installer, the desktop installer stays lightweight (~25–35 MB) and bundles:

- The built `pe-hub` Vite/React frontend (`pe-hub/dist`)
- The `micromamba` binary sidecar for the target OS/architecture
- Lightweight Python package sources (`packages/pe-common`, `services/pe-db`, `services/pe-ensemble`, `vendor/models`, `requirements/constraints.txt`, and `scripts/desktop/bootstrap_env.py`)

All mutable state lives in the user's OS app-data folder:

| Platform | App Data Directory |
| :--- | :--- |
| macOS | `~/Library/Application Support/pe-hub` |
| Windows | `%LOCALAPPDATA%\pe-hub` |
| Linux | `~/.local/share/pe-hub` |

Inside that directory:

- `env/` — isolated Python 3.11 environment created by `micromamba` on first launch
- `datasets/` — SQLite catalog and downloaded/exported datasets
- `weights/` — pretrained and user-trained checkpoints
- `jobs/` & `plugins/` — training logs/state and user plugins
- `vendor/models/` — seeded vendor model code
- `bin/` — Windows CLI shims (`pedb.cmd`, `peen.cmd`)

On launch, the Tauri Rust backend allocates two free localhost ports, starts `pe-db` and `pe-ensemble` from `env/`, waits for `/health`, injects the runtime URLs into the webview, and cleanly shuts down both processes on exit.

## Optional CLI Installation (`pedb` & `peen`)

Users do not need Conda or manual environment activation:

- **Windows installer (NSIS)**: prompts during installation to install `pedb.cmd` and `peen.cmd` into `%LOCALAPPDATA%\pe-hub\bin` and add that folder to the current user's `PATH` (no admin privileges required). Uninstalling removes the shims and PATH entry while preserving datasets/weights.
- **macOS & Windows in-app**: the First-Run Setup Wizard and the **Desktop** settings button (bottom-right) allow installing or uninstalling `pedb` and `peen` at any time. On macOS, executable shims are written to `~/.local/bin` and `~/.zshrc`/`~/.bashrc` are updated if needed.

## Data & Model Weights Downloader

During first-run setup (or anytime later via the bottom-right **Desktop** settings modal), users can download:

- **Starter Catalog & Standardized Datasets** (`pe-hub-datasets-starter.zip`, ~40 MB) from `desktop-assets-v1`
- **Pretrained Base Model Weights** (`pe-hub-base-weights.zip`) from `desktop-assets-v1`
- **Scratch Benchmark Weights** (`scratch-benchmark-weights.zip`, ~1.6 GB) from `experiment-weights-v1`

Maintainers can build the `desktop-assets-v1` archives with:

```bash
python3 scripts/desktop/pack_desktop_assets.py
```

and publish them with the printed `gh release create desktop-assets-v1 ...` command.

## Platform Notes (Windows Graceful Optional Deps)

- **DeepPrime, OPED, and PRIDICT2** are always installed on both macOS and Windows.
- **ViennaRNA** (`import RNA`) is installed from `bioconda` on macOS. On Windows, `bootstrap_env.py` attempts a best-effort `pip install ViennaRNA` and continues gracefully if unavailable.
- **OptiPrime (JAX/Flax/RS3)** is selectable in the First-Run Setup Wizard (enabled by default on macOS, optional best-effort on Windows).

## Building with GitHub Actions CI

No local Rust toolchain is required — builds run on GitHub Actions:

1. **Test build (artifacts only)**:
   Open GitHub → **Actions** → **Release Desktop App (Tauri)** → **Run workflow** (leave `create_release` unchecked to download `.dmg` / `.exe` artifacts from the workflow run).
2. **Publish a draft GitHub Release**:
   Push a tag matching `desktop-v*`:
   ```bash
   git tag desktop-v0.2.0
   git push origin desktop-v0.2.0
   ```
   Or trigger **Run workflow** with `create_release: true`.

### Optional Secrets

- **`SUBMODULE_TOKEN`**: only needed if any `vendor/models/*` submodule repository is private (otherwise `github.token` is used for HTTPS checkout).
- **macOS signing/notarization** (optional, avoids Gatekeeper warnings): `APPLE_CERTIFICATE`, `APPLE_CERTIFICATE_PASSWORD`, `APPLE_SIGNING_IDENTITY`, `APPLE_ID`, `APPLE_PASSWORD`, `APPLE_TEAM_ID`.
