pub mod assets;
pub mod backend;
pub mod bootstrap;
pub mod cli;
pub mod paths;

use backend::{BackendState, BackendUrls};
use bootstrap::BootstrapOptions;
use cli::CliStatus;
use paths::AppPaths;
use serde::Serialize;
use tauri::{Manager, RunEvent};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DesktopStatus {
    pub app_version: String,
    pub platform: String,
    pub app_data_dir: String,
    pub env_ready: bool,
    pub has_viennarna: bool,
    pub has_optiprime: bool,
    pub bootstrap_warnings: Vec<String>,
    pub installed_assets: Vec<String>,
    pub backend_urls: Option<BackendUrls>,
    pub cli: CliStatus,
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
    })
}

#[tauri::command]
async fn run_bootstrap(
    app: tauri::AppHandle,
    options: BootstrapOptions,
) -> Result<DesktopStatus, String> {
    let paths = AppPaths::resolve(&app)?;
    let app_for_task = app.clone();
    let paths_for_task = paths.clone();
    let install_cli = options.install_cli;
    let selected_assets = options.download_assets.clone();

    tauri::async_runtime::spawn_blocking(move || {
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

#[tauri::command]
fn open_app_data_dir(app: tauri::AppHandle) -> Result<(), String> {
    let paths = AppPaths::resolve(&app)?;
    std::fs::create_dir_all(&paths.app_data_dir)
        .map_err(|e| format!("Failed to create app data directory: {e}"))?;

    #[cfg(target_os = "macos")]
    let status = std::process::Command::new("open")
        .arg(&paths.app_data_dir)
        .status();

    #[cfg(target_os = "windows")]
    let status = std::process::Command::new("explorer")
        .arg(&paths.app_data_dir)
        .status();

    #[cfg(target_os = "linux")]
    let status = std::process::Command::new("xdg-open")
        .arg(&paths.app_data_dir)
        .status();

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

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .manage(BackendState::default())
        .invoke_handler(tauri::generate_handler![
            get_desktop_status,
            run_bootstrap,
            download_assets,
            start_backends,
            stop_backends,
            install_cli_tools,
            uninstall_cli_tools,
            open_app_data_dir,
        ])
        .build(tauri::generate_context!())
        .expect("error while building PE Hub desktop application");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit | RunEvent::ExitRequested { .. }) {
            let state = app_handle.state::<BackendState>();
            state.stop();
        }
    });
}
