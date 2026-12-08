use crate::paths::AppPaths;
use serde::Serialize;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CliStatus {
    pub installed: bool,
    pub bin_dir: String,
    pub commands: Vec<String>,
    pub note: Option<String>,
}

const CLI_NAMES: [&str; 2] = ["pedb", "peen"];

#[cfg(not(target_os = "windows"))]
fn target_bin_dir(paths: &AppPaths) -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".local").join("bin");
    }
    paths.bin_dir.clone()
}

#[cfg(target_os = "windows")]
fn target_bin_dir(paths: &AppPaths) -> PathBuf {
    paths.bin_dir.clone()
}

pub fn get_cli_status(paths: &AppPaths) -> CliStatus {
    let bin_dir = target_bin_dir(paths);
    let installed = CLI_NAMES.iter().all(|name| {
        #[cfg(target_os = "windows")]
        let shim = bin_dir.join(format!("{name}.cmd"));
        #[cfg(not(target_os = "windows"))]
        let shim = bin_dir.join(name);
        shim.is_file()
    });

    let note = if installed {
        #[cfg(target_os = "windows")]
        {
            Some("Open a new terminal to run `pedb` and `peen`.".to_string())
        }
        #[cfg(not(target_os = "windows"))]
        {
            Some(format!(
                "Shims installed in {}. Open a new terminal to run `pedb` and `peen`.",
                bin_dir.display()
            ))
        }
    } else {
        None
    };

    CliStatus {
        installed,
        bin_dir: bin_dir.to_string_lossy().to_string(),
        commands: CLI_NAMES.iter().map(|s| (*s).to_string()).collect(),
        note,
    }
}

#[cfg(not(target_os = "windows"))]
pub fn install_cli_tools(paths: &AppPaths) -> Result<CliStatus, String> {
    use std::os::unix::fs::PermissionsExt;

    let bin_dir = target_bin_dir(paths);
    std::fs::create_dir_all(&bin_dir)
        .map_err(|e| format!("Failed to create {}: {e}", bin_dir.display()))?;

    for name in CLI_NAMES {
        let exe = paths.env_cli_exe(name);
        let shim_path = bin_dir.join(name);
        let script = format!(
            "#!/usr/bin/env bash\n\
             set -euo pipefail\n\
             export PE_PROJECT_ROOT=\"{project_root}\"\n\
             export DATA_ROOT=\"{data_root}\"\n\
             export MODEL_ROOT=\"{model_root}\"\n\
             export WEIGHTS_ROOT=\"{weights_root}\"\n\
             export EXPERIMENTS_ROOT=\"{experiments_root}\"\n\
             export PLUGINS_ROOT=\"{plugins_root}\"\n\
             export VENDOR_PLUGINS_ROOT=\"{vendor_plugins_root}\"\n\
             if [[ ! -x \"{exe}\" ]]; then\n\
               echo \"PE Hub Python environment is not set up yet. Launch the PE Hub desktop app first.\" >&2\n\
               exit 1\n\
             fi\n\
             exec \"{exe}\" \"$@\"\n",
            project_root = paths.app_data_dir.display(),
            data_root = paths.datasets_dir.display(),
            model_root = paths.vendor_models_dir.display(),
            weights_root = paths.weights_dir.display(),
            experiments_root = paths.experiments_dir.display(),
            plugins_root = paths.plugins_dir().display(),
            vendor_plugins_root = paths.vendor_plugins_dir().display(),
            exe = exe.display(),
        );
        std::fs::write(&shim_path, script)
            .map_err(|e| format!("Failed to write {}: {e}", shim_path.display()))?;
        std::fs::set_permissions(&shim_path, std::fs::Permissions::from_mode(0o755))
            .map_err(|e| format!("Failed to chmod {}: {e}", shim_path.display()))?;
    }

    ensure_unix_shell_path(&bin_dir);
    Ok(get_cli_status(paths))
}

#[cfg(not(target_os = "windows"))]
pub fn uninstall_cli_tools(paths: &AppPaths) -> Result<CliStatus, String> {
    let bin_dir = target_bin_dir(paths);
    for name in CLI_NAMES {
        let shim = bin_dir.join(name);
        if shim.exists() {
            let _ = std::fs::remove_file(shim);
        }
    }
    Ok(get_cli_status(paths))
}

#[cfg(not(target_os = "windows"))]
fn ensure_unix_shell_path(bin_dir: &std::path::Path) {
    let Ok(home) = std::env::var("HOME") else {
        return;
    };
    let marker = "# PE Hub desktop CLI (pedb / peen)";
    let line = format!(
        "\n{marker}\nexport PATH=\"{}:$PATH\"\n",
        bin_dir.display()
    );
    for rc_name in [".zshrc", ".bashrc"] {
        let rc = PathBuf::from(&home).join(rc_name);
        let existing = std::fs::read_to_string(&rc).unwrap_or_default();
        if existing.contains(marker) {
            continue;
        }
        if rc.exists() || rc_name == ".zshrc" {
            let mut updated = existing;
            updated.push_str(&line);
            let _ = std::fs::write(&rc, updated);
        }
    }
}

#[cfg(target_os = "windows")]
pub fn install_cli_tools(paths: &AppPaths) -> Result<CliStatus, String> {
    let bin_dir = target_bin_dir(paths);
    std::fs::create_dir_all(&bin_dir)
        .map_err(|e| format!("Failed to create {}: {e}", bin_dir.display()))?;

    for name in CLI_NAMES {
        let exe = paths.env_cli_exe(name);
        let shim_path = bin_dir.join(format!("{name}.cmd"));
        let script = format!(
            "@echo off\r\n\
             setlocal\r\n\
             set \"PE_PROJECT_ROOT={project_root}\"\r\n\
             set \"DATA_ROOT={data_root}\"\r\n\
             set \"MODEL_ROOT={model_root}\"\r\n\
             set \"WEIGHTS_ROOT={weights_root}\"\r\n\
             set \"EXPERIMENTS_ROOT={experiments_root}\"\r\n\
             set \"PLUGINS_ROOT={plugins_root}\"\r\n\
             set \"VENDOR_PLUGINS_ROOT={vendor_plugins_root}\"\r\n\
             if not exist \"{exe}\" (\r\n\
               echo PE Hub Python environment is not set up yet. Launch the PE Hub desktop app first.\r\n\
               exit /b 1\r\n\
             )\r\n\
             \"{exe}\" %*\r\n",
            project_root = paths.app_data_dir.display(),
            data_root = paths.datasets_dir.display(),
            model_root = paths.vendor_models_dir.display(),
            weights_root = paths.weights_dir.display(),
            experiments_root = paths.experiments_dir.display(),
            plugins_root = paths.plugins_dir().display(),
            vendor_plugins_root = paths.vendor_plugins_dir().display(),
            exe = exe.display(),
        );
        std::fs::write(&shim_path, script)
            .map_err(|e| format!("Failed to write {}: {e}", shim_path.display()))?;
    }

    update_windows_user_path(&bin_dir, true)?;
    Ok(get_cli_status(paths))
}

#[cfg(target_os = "windows")]
pub fn uninstall_cli_tools(paths: &AppPaths) -> Result<CliStatus, String> {
    let bin_dir = target_bin_dir(paths);
    for name in CLI_NAMES {
        let shim = bin_dir.join(format!("{name}.cmd"));
        if shim.exists() {
            let _ = std::fs::remove_file(shim);
        }
    }
    update_windows_user_path(&bin_dir, false)?;
    Ok(get_cli_status(paths))
}

#[cfg(target_os = "windows")]
fn update_windows_user_path(bin_dir: &std::path::Path, add: bool) -> Result<(), String> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let escaped = bin_dir.to_string_lossy().replace('\'', "''");
    let script = if add {
        format!(
            "$bin = '{escaped}'; \
             $cur = [Environment]::GetEnvironmentVariable('Path', 'User'); \
             $parts = @(); if ($cur) {{ $parts = $cur -split ';' | Where-Object {{ $_ -ne '' }} }}; \
             if ($parts -notcontains $bin) {{ \
               [Environment]::SetEnvironmentVariable('Path', (($parts + $bin) -join ';'), 'User') \
             }}"
        )
    } else {
        format!(
            "$bin = '{escaped}'; \
             $cur = [Environment]::GetEnvironmentVariable('Path', 'User'); \
             if ($cur) {{ \
               $parts = ($cur -split ';') | Where-Object {{ $_ -ne '' -and $_ -ne $bin }}; \
               [Environment]::SetEnvironmentVariable('Path', ($parts -join ';'), 'User') \
             }}"
        )
    };

    let status = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", &script])
        .creation_flags(CREATE_NO_WINDOW)
        .status()
        .map_err(|e| format!("Failed to update Windows user PATH: {e}"))?;

    if !status.success() {
        return Err(format!("PowerShell PATH update exited with status {status}"));
    }
    Ok(())
}
