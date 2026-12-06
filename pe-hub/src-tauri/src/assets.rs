use crate::bootstrap::run_streaming;
use crate::paths::AppPaths;
use serde::Deserialize;
use std::process::Command;
use tauri::AppHandle;

#[derive(Debug, Default, Deserialize)]
struct AssetsManifest {
    #[serde(default)]
    installed: Vec<String>,
}

pub fn read_installed_assets(paths: &AppPaths) -> Vec<String> {
    let manifest_path = paths.app_data_dir.join(".pe_hub_assets.json");
    let raw = match std::fs::read_to_string(manifest_path) {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    serde_json::from_str::<AssetsManifest>(&raw)
        .map(|m| m.installed)
        .unwrap_or_default()
}

pub fn download_assets_blocking(
    app: &AppHandle,
    paths: &AppPaths,
    asset_ids: &[String],
    best_effort: bool,
) -> Result<(), String> {
    if asset_ids.is_empty() {
        return Ok(());
    }

    let python_exe = paths.env_python();
    if !python_exe.is_file() {
        return Err(
            "Python environment is not initialized yet. Run setup before downloading data."
                .to_string(),
        );
    }

    let script = paths
        .python_bundle_dir
        .join("scripts")
        .join("download_assets.py");
    if !script.is_file() {
        return Err(format!(
            "Bundled download_assets.py not found at {}",
            script.display()
        ));
    }

    let mut cmd = Command::new(&python_exe);
    cmd.arg(&script);
    cmd.arg("--app-data-dir").arg(&paths.app_data_dir);
    cmd.arg("--datasets-dir").arg(&paths.datasets_dir);
    cmd.arg("--weights-dir").arg(&paths.weights_dir);
    cmd.arg("--assets");
    for id in asset_ids {
        cmd.arg(id);
    }
    if best_effort {
        cmd.arg("--best-effort");
    }

    run_streaming(app, cmd, "Downloading datasets & model weights")
}
