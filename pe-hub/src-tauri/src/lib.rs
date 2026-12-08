pub mod assets;
pub mod backend;
pub mod bootstrap;
pub mod cli;
pub mod paths;
pub mod runs;

use backend::{BackendState, BackendUrls};
use runs::RunManager;
use bootstrap::BootstrapOptions;
use cli::CliStatus;
use paths::{
    copy_dir_recursive, read_storage_config, write_storage_config, AppPaths, StoragePathsConfig,
};
use serde::{Deserialize, Serialize};
use std::path::Path;
use tauri::{Manager, RunEvent};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DesktopStatus {
    pub app_version: String,
    pub platform: String,
    pub app_data_dir: String,
    pub data_dir: String,
    pub weights_dir: String,
    pub experiments_dir: String,
    pub env_ready: bool,
    pub has_viennarna: bool,
    pub has_optiprime: bool,
    pub bootstrap_warnings: Vec<String>,
    pub installed_assets: Vec<String>,
    pub backend_urls: Option<BackendUrls>,
    pub cli: CliStatus,
    pub scripts_root: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateStoragePathsOptions {
    pub data_dir: String,
    pub weights_dir: String,
    pub experiments_dir: String,
    #[serde(default = "default_copy_existing")]
    pub copy_existing: bool,
}

fn default_copy_existing() -> bool {
    true
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SyncedBenchmarkFile {
    pub id: String,
    pub name: String,
    pub path: String,
    pub kind: String,
    pub content: String,
}

#[tauri::command]
fn get_desktop_status(
    app: tauri::AppHandle,
    state: tauri::State<'_, BackendState>,
) -> Result<DesktopStatus, String> {
    let paths = AppPaths::resolve(&app)?;
    let marker = bootstrap::read_bootstrap_marker(&paths);
    let env_ready = paths.env_python().is_file() && marker.is_some();
    let cli_status = cli::get_cli_status(&paths);
    let installed_assets = assets::read_installed_assets(&paths);

    Ok(DesktopStatus {
        app_version: app.package_info().version.to_string(),
        platform: std::env::consts::OS.to_string(),
        app_data_dir: paths.app_data_dir.to_string_lossy().to_string(),
        data_dir: paths.datasets_dir.to_string_lossy().to_string(),
        weights_dir: paths.weights_dir.to_string_lossy().to_string(),
        experiments_dir: paths.experiments_dir.to_string_lossy().to_string(),
        env_ready,
        has_viennarna: marker.as_ref().map(|m| m.has_viennarna).unwrap_or(false),
        has_optiprime: marker.as_ref().map(|m| m.has_optiprime).unwrap_or(false),
        bootstrap_warnings: marker
            .as_ref()
            .map(|m| m.warnings.clone())
            .unwrap_or_default(),
        installed_assets,
        backend_urls: state.current_urls(),
        cli: cli_status,
        scripts_root: paths
            .experiment_scripts_root()
            .map(|path| path.to_string_lossy().to_string()),
    })
}

fn apply_bootstrap_storage_paths(
    app: &tauri::AppHandle,
    options: &BootstrapOptions,
) -> Result<(), String> {
    if options.data_dir.is_none()
        && options.weights_dir.is_none()
        && options.experiments_dir.is_none()
    {
        return Ok(());
    }
    let initial = AppPaths::resolve(app)?;
    let mut cfg = read_storage_config(&initial.app_data_dir);
    if let Some(dir) = &options.data_dir {
        if !dir.trim().is_empty() {
            cfg.data_dir = Some(dir.trim().to_string());
        }
    }
    if let Some(dir) = &options.weights_dir {
        if !dir.trim().is_empty() {
            cfg.weights_dir = Some(dir.trim().to_string());
        }
    }
    if let Some(dir) = &options.experiments_dir {
        if !dir.trim().is_empty() {
            cfg.experiments_dir = Some(dir.trim().to_string());
        }
    }
    write_storage_config(&initial.app_data_dir, &cfg)
}

#[tauri::command]
async fn run_bootstrap(
    app: tauri::AppHandle,
    options: BootstrapOptions,
) -> Result<DesktopStatus, String> {
    apply_bootstrap_storage_paths(&app, &options)?;
    let paths = AppPaths::resolve(&app)?;
    let app_for_task = app.clone();
    let paths_for_task = paths.clone();
    let install_cli = options.install_cli;
    let selected_assets = options.download_assets.clone();

    tauri::async_runtime::spawn_blocking(move || {
        std::fs::create_dir_all(&paths_for_task.datasets_dir)
            .map_err(|e| format!("Failed to create datasets dir: {e}"))?;
        std::fs::create_dir_all(&paths_for_task.weights_dir)
            .map_err(|e| format!("Failed to create weights dir: {e}"))?;
        std::fs::create_dir_all(&paths_for_task.experiments_dir)
            .map_err(|e| format!("Failed to create experiments dir: {e}"))?;
        bootstrap::run_bootstrap_blocking(&app_for_task, &paths_for_task, &options)?;
        if install_cli {
            cli::install_cli_tools(&paths_for_task)?;
        }
        if !selected_assets.is_empty() {
            assets::download_assets_blocking(&app_for_task, &paths_for_task, &selected_assets, true)?;
        }
        Ok::<(), String>(())
    })
    .await
    .map_err(|e| format!("Bootstrap task failed: {e}"))??;

    let state = app.state::<BackendState>();
    get_desktop_status(app.clone(), state)
}

#[tauri::command]
async fn update_storage_paths(
    app: tauri::AppHandle,
    options: UpdateStoragePathsOptions,
) -> Result<DesktopStatus, String> {
    let data_dir = options.data_dir.trim().to_string();
    let weights_dir = options.weights_dir.trim().to_string();
    let experiments_dir = options.experiments_dir.trim().to_string();
    if data_dir.is_empty() || weights_dir.is_empty() || experiments_dir.is_empty() {
        return Err("Data, weights, and experiments directories cannot be empty.".to_string());
    }

    let old_paths = AppPaths::resolve(&app)?;
    let cli_was_installed = cli::get_cli_status(&old_paths).installed;
    let copy_existing = options.copy_existing;
    let app_for_task = app.clone();

    tauri::async_runtime::spawn_blocking(move || {
        let cfg = StoragePathsConfig {
            data_dir: Some(data_dir),
            weights_dir: Some(weights_dir),
            experiments_dir: Some(experiments_dir),
        };
        write_storage_config(&old_paths.app_data_dir, &cfg)?;
        let new_paths = AppPaths::resolve(&app_for_task)?;

        std::fs::create_dir_all(&new_paths.datasets_dir)
            .map_err(|e| format!("Failed to create data directory: {e}"))?;
        std::fs::create_dir_all(&new_paths.weights_dir)
            .map_err(|e| format!("Failed to create weights directory: {e}"))?;
        std::fs::create_dir_all(&new_paths.experiments_dir)
            .map_err(|e| format!("Failed to create experiments directory: {e}"))?;

        if copy_existing {
            copy_dir_recursive(&old_paths.datasets_dir, &new_paths.datasets_dir)?;
            copy_dir_recursive(&old_paths.weights_dir, &new_paths.weights_dir)?;
            copy_dir_recursive(&old_paths.experiments_dir, &new_paths.experiments_dir)?;
        }

        if cli_was_installed {
            cli::install_cli_tools(&new_paths)?;
        }

        let state = app_for_task.state::<BackendState>();
        if state.is_running() {
            state.restart(&new_paths)?;
        }

        Ok::<(), String>(())
    })
    .await
    .map_err(|e| format!("Failed to update storage paths: {e}"))??;

    let state = app.state::<BackendState>();
    get_desktop_status(app.clone(), state)
}

#[tauri::command]
async fn download_assets(
    app: tauri::AppHandle,
    asset_ids: Vec<String>,
) -> Result<DesktopStatus, String> {
    let paths = AppPaths::resolve(&app)?;
    let app_for_task = app.clone();
    let paths_for_task = paths.clone();

    tauri::async_runtime::spawn_blocking(move || {
        assets::download_assets_blocking(&app_for_task, &paths_for_task, &asset_ids, false)
    })
    .await
    .map_err(|e| format!("Download task failed: {e}"))??;

    let state = app.state::<BackendState>();
    get_desktop_status(app.clone(), state)
}

#[tauri::command]
async fn start_backends(app: tauri::AppHandle) -> Result<BackendUrls, String> {
    let paths = AppPaths::resolve(&app)?;
    let app_for_task = app.clone();

    tauri::async_runtime::spawn_blocking(move || {
        let state = app_for_task.state::<BackendState>();
        state.start(&paths)
    })
    .await
    .map_err(|e| format!("Failed to start backends: {e}"))?
}

#[tauri::command]
fn stop_backends(state: tauri::State<'_, BackendState>) -> Result<(), String> {
    state.stop();
    Ok(())
}

#[tauri::command]
fn install_cli_tools(app: tauri::AppHandle) -> Result<CliStatus, String> {
    let paths = AppPaths::resolve(&app)?;
    cli::install_cli_tools(&paths)
}

#[tauri::command]
fn uninstall_cli_tools(app: tauri::AppHandle) -> Result<CliStatus, String> {
    let paths = AppPaths::resolve(&app)?;
    cli::uninstall_cli_tools(&paths)
}

fn open_directory(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("Failed to create directory {}: {e}", dir.display()))?;

    #[cfg(target_os = "macos")]
    let status = std::process::Command::new("open").arg(dir).status();

    #[cfg(target_os = "windows")]
    let status = std::process::Command::new("explorer").arg(dir).status();

    #[cfg(target_os = "linux")]
    let status = std::process::Command::new("xdg-open").arg(dir).status();

    status
        .map_err(|e| format!("Failed to open folder: {e}"))
        .and_then(|s| {
            if s.success() {
                Ok(())
            } else {
                Err(format!("Folder open command exited with {s}"))
            }
        })
}

#[tauri::command]
fn open_app_data_dir(app: tauri::AppHandle) -> Result<(), String> {
    let paths = AppPaths::resolve(&app)?;
    open_directory(&paths.app_data_dir)
}

#[tauri::command]
fn open_experiments_dir(app: tauri::AppHandle) -> Result<(), String> {
    let paths = AppPaths::resolve(&app)?;
    open_directory(&paths.experiments_dir)
}

fn collect_benchmark_files(
    dir: &Path,
    depth: usize,
    out: &mut Vec<SyncedBenchmarkFile>,
) -> Result<(), String> {
    if !dir.is_dir() || depth > 2 {
        return Ok(());
    }
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("Failed to read {}: {e}", dir.display()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_benchmark_files(&path, depth + 1, out)?;
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let kind = if file_name.ends_with(".json") {
            "json"
        } else if file_name == "summary.csv" || file_name.ends_with(".csv") {
            "csv"
        } else {
            continue;
        };
        if let Ok(content) = std::fs::read_to_string(&path) {
            let parent_name = path
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str());
            let stem = path
                .file_stem()
                .and_then(|n| n.to_str())
                .unwrap_or(file_name);
            let name = match parent_name {
                Some(parent) if depth > 0 => format!("{parent}/{stem}"),
                _ => stem.to_string(),
            };
            let path_str = path.to_string_lossy().to_string();
            out.push(SyncedBenchmarkFile {
                id: format!("synced-{path_str}"),
                name,
                path: path_str,
                kind: kind.to_string(),
                content,
            });
        }
    }
    Ok(())
}

#[tauri::command]
fn list_synced_benchmarks(app: tauri::AppHandle) -> Result<Vec<SyncedBenchmarkFile>, String> {
    let paths = AppPaths::resolve(&app)?;
    if !paths.experiments_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut files = Vec::new();
    collect_benchmark_files(&paths.experiments_dir, 0, &mut files)?;
    files.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(files)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .manage(BackendState::default())
        .manage(RunManager::default())
        .invoke_handler(tauri::generate_handler![
            get_desktop_status,
            run_bootstrap,
            update_storage_paths,
            download_assets,
            start_backends,
            stop_backends,
            install_cli_tools,
            uninstall_cli_tools,
            open_app_data_dir,
            open_experiments_dir,
            list_synced_benchmarks,
            runs::start_local_run,
            runs::stop_local_run,
        ])
        .build(tauri::generate_context!())
        .expect("error while building PE Hub desktop application");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit | RunEvent::ExitRequested { .. }) {
            let state = app_handle.state::<BackendState>();
            state.stop();
            let runs = app_handle.state::<RunManager>();
            runs.stop_all();
        }
    });
}
