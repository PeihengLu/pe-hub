use std::path::PathBuf;
use tauri::{AppHandle, Manager};

#[derive(Debug, Clone)]
pub struct AppPaths {
    pub app_data_dir: PathBuf,
    pub env_dir: PathBuf,
    pub mamba_root_dir: PathBuf,
    pub datasets_dir: PathBuf,
    pub weights_dir: PathBuf,
    pub vendor_models_dir: PathBuf,
    pub bin_dir: PathBuf,
    pub python_bundle_dir: PathBuf,
    pub micromamba_bin: PathBuf,
}

impl AppPaths {
    pub fn resolve(app: &AppHandle) -> Result<Self, String> {
        let app_data_dir = resolve_app_data_dir()?;
        let env_dir = app_data_dir.join("env");
        let mamba_root_dir = app_data_dir.join("micromamba");
        let datasets_dir = app_data_dir.join("datasets");
        let weights_dir = app_data_dir.join("weights");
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
