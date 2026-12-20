use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use tauri::{AppHandle, Manager};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StoragePathsConfig {
    #[serde(default)]
    pub data_dir: Option<String>,
    #[serde(default)]
    pub weights_dir: Option<String>,
    #[serde(default)]
    pub experiments_dir: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AppPaths {
    pub app_data_dir: PathBuf,
    pub env_dir: PathBuf,
    pub mamba_root_dir: PathBuf,
    pub datasets_dir: PathBuf,
    pub weights_dir: PathBuf,
    pub experiments_dir: PathBuf,
    pub vendor_models_dir: PathBuf,
    pub bin_dir: PathBuf,
    pub python_bundle_dir: PathBuf,
    pub micromamba_bin: PathBuf,
}

fn non_empty_path(value: &Option<String>, fallback: PathBuf) -> PathBuf {
    match value {
        Some(raw) if !raw.trim().is_empty() => PathBuf::from(raw.trim()),
        _ => fallback,
    }
}

pub fn settings_path(app_data_dir: &Path) -> PathBuf {
    app_data_dir.join("desktop_settings.json")
}

pub fn read_storage_config(app_data_dir: &Path) -> StoragePathsConfig {
    let path = settings_path(app_data_dir);
    let raw = match std::fs::read_to_string(path) {
        Ok(contents) => contents,
        Err(_) => return StoragePathsConfig::default(),
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

pub fn write_storage_config(
    app_data_dir: &Path,
    config: &StoragePathsConfig,
) -> Result<(), String> {
    std::fs::create_dir_all(app_data_dir)
        .map_err(|e| format!("Failed to create app data directory: {e}"))?;
    let serialized = serde_json::to_string_pretty(config)
        .map_err(|e| format!("Failed to serialize desktop settings: {e}"))?;
    std::fs::write(settings_path(app_data_dir), serialized)
        .map_err(|e| format!("Failed to write desktop settings: {e}"))
}

pub fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    if !src.is_dir() {
        return Ok(());
    }
    std::fs::create_dir_all(dst)
        .map_err(|e| format!("Failed to create destination {}: {e}", dst.display()))?;

    let src_canon = std::fs::canonicalize(src).unwrap_or_else(|_| src.to_path_buf());
    let dst_canon = std::fs::canonicalize(dst).unwrap_or_else(|_| dst.to_path_buf());
    if src_canon == dst_canon {
        return Ok(());
    }
    if dst_canon.starts_with(&src_canon) {
        return Err(format!(
            "Cannot copy {} into its own subdirectory {}",
            src.display(),
            dst.display()
        ));
    }

    let entries = std::fs::read_dir(src)
        .map_err(|e| format!("Failed to read directory {}: {e}", src.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("Failed to read directory entry: {e}"))?;
        let file_type = entry
            .file_type()
            .map_err(|e| format!("Failed to inspect {}: {e}", entry.path().display()))?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if file_type.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else if file_type.is_file() {
            std::fs::copy(&src_path, &dst_path).map_err(|e| {
                format!(
                    "Failed to copy {} to {}: {e}",
                    src_path.display(),
                    dst_path.display()
                )
            })?;
        }
    }
    Ok(())
}

impl AppPaths {
    pub fn resolve(app: &AppHandle) -> Result<Self, String> {
        let app_data_dir = resolve_app_data_dir()?;
        let stored = read_storage_config(&app_data_dir);
        let env_dir = app_data_dir.join("env");
        let mamba_root_dir = app_data_dir.join("micromamba");
        let datasets_dir = non_empty_path(&stored.data_dir, app_data_dir.join("datasets"));
        let weights_dir = non_empty_path(&stored.weights_dir, app_data_dir.join("weights"));
        let experiments_dir =
            non_empty_path(&stored.experiments_dir, app_data_dir.join("experiments"));
        let vendor_models_dir = app_data_dir.join("vendor").join("models");
        let bin_dir = app_data_dir.join("bin");

        let resource_dir = app
            .path()
            .resource_dir()
            .map_err(|e| format!("Failed to resolve Tauri resource_dir: {e}"))?;
        let python_bundle_dir = resource_dir.join("resources").join("python-bundle");
        let python_bundle_dir = if python_bundle_dir.is_dir() {
            python_bundle_dir
        } else {
            resource_dir.join("python-bundle")
        };

        let micromamba_bin = resolve_micromamba_path()?;

        Ok(Self {
            app_data_dir,
            env_dir,
            mamba_root_dir,
            datasets_dir,
            weights_dir,
            experiments_dir,
            vendor_models_dir,
            bin_dir,
            python_bundle_dir,
            micromamba_bin,
        })
    }

    pub fn env_python(&self) -> PathBuf {
        #[cfg(target_os = "windows")]
        {
            self.env_dir.join("python.exe")
        }
        #[cfg(not(target_os = "windows"))]
        {
            self.env_dir.join("bin").join("python")
        }
    }

    pub fn env_cli_exe(&self, name: &str) -> PathBuf {
        #[cfg(target_os = "windows")]
        {
            self.env_dir.join("Scripts").join(format!("{name}.exe"))
        }
        #[cfg(not(target_os = "windows"))]
        {
            self.env_dir.join("bin").join(name)
        }
    }

    /// Checkout or bundled root that contains `scripts/experiments`.
    pub fn experiment_scripts_root(&self) -> Option<PathBuf> {
        let marker = std::path::Path::new("scripts/experiments/scratch-benchmark/01_tune_matrix.sh");
        let mut starts = vec![self.python_bundle_dir.clone()];
        if let Ok(cwd) = std::env::current_dir() {
            starts.push(cwd);
        }
        for start in starts {
            let mut dir = start;
            for _ in 0..8 {
                if dir.join(marker).is_file() {
                    return Some(dir);
                }
                if !dir.pop() {
                    break;
                }
            }
        }
        None
    }

    pub fn plugins_dir(&self) -> PathBuf {
        self.app_data_dir.join("plugins")
    }

    pub fn vendor_plugins_dir(&self) -> PathBuf {
        self.app_data_dir.join("vendor").join("plugins")
    }

    pub fn env_bin_dir(&self) -> PathBuf {
        #[cfg(target_os = "windows")]
        {
            self.env_dir.join("Scripts")
        }
        #[cfg(not(target_os = "windows"))]
        {
            self.env_dir.join("bin")
        }
    }

    pub fn bootstrap_marker(&self) -> PathBuf {
        self.env_dir.join(".pe_hub_bootstrap.json")
    }
}

fn resolve_app_data_dir() -> Result<PathBuf, String> {
    if let Ok(override_dir) = std::env::var("PE_HUB_APP_DATA_DIR") {
        if !override_dir.trim().is_empty() {
            return Ok(PathBuf::from(override_dir));
        }
    }

    #[cfg(target_os = "macos")]
    {
        let home = std::env::var("HOME")
            .map_err(|_| "HOME environment variable is not set".to_string())?;
        Ok(PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("pe-hub"))
    }

    #[cfg(target_os = "windows")]
    {
        let local_app_data = std::env::var("LOCALAPPDATA")
            .map_err(|_| "LOCALAPPDATA environment variable is not set".to_string())?;
        Ok(PathBuf::from(local_app_data).join("pe-hub"))
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let home = std::env::var("HOME")
            .map_err(|_| "HOME environment variable is not set".to_string())?;
        Ok(PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("pe-hub"))
    }
}

fn resolve_micromamba_path() -> Result<PathBuf, String> {
    let exe_dir = std::env::current_exe()
        .map_err(|e| format!("Failed to locate current executable: {e}"))?
        .parent()
        .ok_or_else(|| "Current executable has no parent directory".to_string())?
        .to_path_buf();

    #[cfg(target_os = "windows")]
    let candidates = [
        exe_dir.join("micromamba.exe"),
        exe_dir.join("micromamba-x86_64-pc-windows-msvc.exe"),
    ];

    #[cfg(target_os = "macos")]
    let candidates = [
        exe_dir.join("micromamba"),
        exe_dir.join("micromamba-aarch64-apple-darwin"),
        exe_dir.join("micromamba-x86_64-apple-darwin"),
    ];

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let candidates = [
        exe_dir.join("micromamba"),
        exe_dir.join("micromamba-x86_64-unknown-linux-gnu"),
    ];

    for candidate in candidates {
        if candidate.is_file() {
            return Ok(candidate);
        }
    }

    // Fallback to PATH for developer workflows.
    #[cfg(target_os = "windows")]
    {
        Ok(PathBuf::from("micromamba.exe"))
    }
    #[cfg(not(target_os = "windows"))]
    {
        Ok(PathBuf::from("micromamba"))
    }
}
