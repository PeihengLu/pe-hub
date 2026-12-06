use crate::paths::AppPaths;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use tauri::{AppHandle, Emitter};

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BootstrapOptions {
    #[serde(default)]
    pub install_optiprime: bool,
    #[serde(default = "default_true")]
    pub install_cli: bool,
    #[serde(default)]
    pub download_assets: Vec<String>,
    #[serde(default)]
    pub data_dir: Option<String>,
    #[serde(default)]
    pub weights_dir: Option<String>,
    #[serde(default)]
    pub experiments_dir: Option<String>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootstrapMarker {
    pub app_version: String,
    pub platform: String,
    pub arch: String,
    pub python: String,
    #[serde(default)]
    pub has_viennarna: bool,
    #[serde(default)]
    pub has_optiprime: bool,
    #[serde(default)]
    pub warnings: Vec<String>,
    pub bootstrapped_at: String,
}

pub fn read_bootstrap_marker(paths: &AppPaths) -> Option<BootstrapMarker> {
    let raw = std::fs::read_to_string(paths.bootstrap_marker()).ok()?;
    serde_json::from_str(&raw).ok()
}

fn emit_log(app: &AppHandle, line: impl Into<String>) {
    let _ = app.emit("desktop://bootstrap-log", line.into());
}

pub(crate) fn run_streaming(app: &AppHandle, mut cmd: Command, label: &str) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    emit_log(app, format!("==> {label}"));

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start {label}: {e}"))?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let app_out = app.clone();
    let out_handle = std::thread::spawn(move || {
        if let Some(stream) = stdout {
            for line in BufReader::new(stream).lines().map_while(Result::ok) {
                emit_log(&app_out, line);
            }
        }
    });

    let app_err = app.clone();
    let err_handle = std::thread::spawn(move || {
        if let Some(stream) = stderr {
            for line in BufReader::new(stream).lines().map_while(Result::ok) {
                emit_log(&app_err, line);
            }
        }
    });

    let status = child
        .wait()
        .map_err(|e| format!("Failed waiting for {label}: {e}"))?;
    let _ = out_handle.join();
    let _ = err_handle.join();

    if !status.success() {
        return Err(format!("{label} failed with exit status {status}"));
    }
    Ok(())
}

pub fn run_bootstrap_blocking(
    app: &AppHandle,
    paths: &AppPaths,
    options: &BootstrapOptions,
) -> Result<(), String> {
    std::fs::create_dir_all(&paths.app_data_dir)
        .map_err(|e| format!("Failed to create app data dir: {e}"))?;
    std::fs::create_dir_all(&paths.mamba_root_dir)
        .map_err(|e| format!("Failed to create micromamba root dir: {e}"))?;

    // Step 1: Create/update Python 3.11 base environment via bundled micromamba.
    // This requires no system Python on the user's machine.
    let mut mamba_cmd = Command::new(&paths.micromamba_bin);
    mamba_cmd.env("MAMBA_ROOT_PREFIX", &paths.mamba_root_dir);
    mamba_cmd.args(["create", "-y", "-p"]);
    mamba_cmd.arg(&paths.env_dir);
    mamba_cmd.args(["-c", "conda-forge"]);

    #[cfg(not(target_os = "windows"))]
    {
        mamba_cmd.args(["-c", "bioconda"]);
        mamba_cmd.args([
            "python=3.11.*",
            "pip>=24",
            "viennarna>=2.5",
            "lightgbm>=3.0.0,<=3.3.5",
        ]);
    }

    #[cfg(target_os = "windows")]
    {
        mamba_cmd.args([
            "python=3.11.*",
            "pip>=24",
            "lightgbm>=3.0.0,<=3.3.5",
        ]);
    }

    run_streaming(
        app,
        mamba_cmd,
        "Creating Python 3.11 environment (micromamba)",
    )?;

    // Step 2: Run bundled bootstrap_env.py using the freshly created Python 3.11 interpreter.
    let python_exe = paths.env_python();
    if !python_exe.is_file() {
        return Err(format!(
            "Python interpreter not found at {} after micromamba setup",
            python_exe.display()
        ));
    }

    let bootstrap_script = paths
        .python_bundle_dir
        .join("scripts")
        .join("bootstrap_env.py");
    if !bootstrap_script.is_file() {
        return Err(format!(
            "Bundled bootstrap script not found at {}",
            bootstrap_script.display()
        ));
    }

    let mut py_cmd = Command::new(&python_exe);
    py_cmd.arg(&bootstrap_script);
    py_cmd.arg("--skip-conda-create");
    py_cmd.arg("--micromamba").arg(&paths.micromamba_bin);
    py_cmd.arg("--env-dir").arg(&paths.env_dir);
    py_cmd.arg("--bundle-dir").arg(&paths.python_bundle_dir);
    py_cmd.arg("--app-data-dir").arg(&paths.app_data_dir);
    py_cmd
        .arg("--app-version")
        .arg(app.package_info().version.to_string());
    if options.install_optiprime {
        py_cmd.arg("--install-optiprime");
    }

    run_streaming(app, py_cmd, "Installing PE-Hub Python packages")?;
    emit_log(app, "Setup complete.");
    Ok(())
}
