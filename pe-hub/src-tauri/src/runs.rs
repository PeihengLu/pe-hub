use crate::paths::AppPaths;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::thread;
use std::time::Duration;
use tauri::{AppHandle, Emitter};

#[derive(Default)]
pub struct RunManager {
    jobs: Mutex<HashMap<String, Child>>,
}

impl RunManager {
    pub fn stop_all(&self) {
        let ids: Vec<String> = self
            .jobs
            .lock()
            .map(|jobs| jobs.keys().cloned().collect())
            .unwrap_or_default();
        for id in ids {
            let _ = self.stop(&id);
        }
    }

    fn stop(&self, id: &str) -> Result<(), String> {
        let mut jobs = self.jobs.lock().map_err(|_| "Run lock poisoned".to_string())?;
        let Some(child) = jobs.get_mut(id) else {
            return Err(format!("No local run with id {id}"))
        };
        terminate_child(child);
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StartLocalRunRequest {
    pub slug: String,
    pub script: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalRunStarted {
    pub id: String,
    pub output_dir: String,
    pub script_path: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct LocalRunEvent {
    id: String,
    kind: &'static str,
    line: Option<String>,
    code: Option<i32>,
}

fn valid_slug(slug: &str) -> bool {
    !slug.is_empty()
        && slug.len() <= 80
        && slug
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '.' || ch == '_' || ch == '-')
        && !slug.starts_with('.')
}

fn find_bash() -> Result<PathBuf, String> {
    if let Ok(path) = which_on_path("bash") {
        return Ok(path);
    }
    let fallback = PathBuf::from("/bin/bash");
    if fallback.is_file() {
        return Ok(fallback);
    }
    Err(
        "bash was not found. Copy the script and run it from a shell that has bash. Results belong in the experiments folder shown above."
            .to_string(),
    )
}

fn which_on_path(name: &str) -> Result<PathBuf, ()> {
    let path_var = std::env::var_os("PATH").ok_or(())?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(())
}

fn prepend_path(env_bin: &std::path::Path) -> String {
    let current = std::env::var("PATH").unwrap_or_default();
    let mut parts = vec![env_bin.to_string_lossy().to_string()];
    if !current.is_empty() {
        parts.push(current);
    }
    std::env::join_paths(parts.iter().map(PathBuf::from))
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|_| env_bin.to_string_lossy().to_string())
}

fn terminate_child(child: &mut Child) {
    #[cfg(unix)]
    {
        let pid = child.id();
        let _ = Command::new("kill")
            .args(["-TERM", &format!("-{pid}")])
            .status();
    }
    let _ = child.kill();
}

fn emit_event(app: &AppHandle, event: LocalRunEvent) {
    let _ = app.emit("desktop://local-run", event);
}

fn spawn_reader(app: AppHandle, id: String, stream: impl std::io::Read + Send + 'static) {
    thread::spawn(move || {
        let reader = BufReader::new(stream);
        for line in reader.lines() {
            match line {
                Ok(text) => emit_event(
                    &app,
                    LocalRunEvent {
                        id: id.clone(),
                        kind: "log",
                        line: Some(text),
                        code: None,
                    },
                ),
                Err(_) => break,
            }
        }
    });
}

#[tauri::command]
pub fn start_local_run(
    app: AppHandle,
    state: tauri::State<'_, RunManager>,
    request: StartLocalRunRequest,
) -> Result<LocalRunStarted, String> {
    if !valid_slug(&request.slug) {
        return Err("Run name must be a short slug made of letters, numbers, dots, underscores, or hyphens.".to_string());
    }
    if request.script.trim().is_empty() {
        return Err("The run script is empty.".to_string());
    }

    let paths = AppPaths::resolve(&app)?;
    let python = paths.env_python();
    if !python.is_file() {
        return Err(
            "The desktop Python environment is not ready. Finish setup, then start the run from this app."
                .to_string(),
        );
    }
    let bash = find_bash()?;

    let output_dir = paths.experiments_dir.join(&request.slug);
    std::fs::create_dir_all(&output_dir)
        .map_err(|e| format!("Failed to create {}: {e}", output_dir.display()))?;
    let script_path = output_dir.join("run.sh");
    std::fs::write(&script_path, request.script.replace("\r\n", "\n"))
        .map_err(|e| format!("Failed to write {}: {e}", script_path.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755));
    }

    let mut cmd = Command::new(&bash);
    cmd.arg(&script_path);
    cmd.current_dir(&output_dir);
    cmd.env("PE_PROJECT_ROOT", &paths.app_data_dir);
    cmd.env("DATA_ROOT", &paths.datasets_dir);
    cmd.env("MODEL_ROOT", &paths.vendor_models_dir);
    cmd.env("WEIGHTS_ROOT", &paths.weights_dir);
    cmd.env("EXPERIMENTS_ROOT", &paths.experiments_dir);
    cmd.env("PLUGINS_ROOT", paths.plugins_dir());
    cmd.env("VENDOR_PLUGINS_ROOT", paths.vendor_plugins_dir());
    cmd.env("PYTHON", &python);
    cmd.env("PATH", prepend_path(&paths.env_bin_dir()));
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd.spawn().map_err(|e| format!("Failed to start the run: {e}"))?;
    let id = format!("{}-{}", request.slug, child.id());
    if let Some(stdout) = child.stdout.take() {
        spawn_reader(app.clone(), id.clone(), stdout);
    }
    if let Some(stderr) = child.stderr.take() {
        spawn_reader(app.clone(), id.clone(), stderr);
    }

    let id_for_wait = id.clone();
    {
        let mut jobs = state
            .jobs
            .lock()
            .map_err(|_| "Run lock poisoned".to_string())?;
        jobs.insert(id.clone(), child);
    }

    let app_for_thread = app.clone();
    thread::spawn(move || {
        loop {
            thread::sleep(Duration::from_millis(200));
            let state = app_for_thread.state::<RunManager>();
            let status = {
                let mut jobs = match state.jobs.lock() {
                    Ok(guard) => guard,
                    Err(_) => break,
                };
                let Some(child) = jobs.get_mut(&id_for_wait) else {
                    break;
                };
                match child.try_wait() {
                    Ok(Some(status)) => {
                        jobs.remove(&id_for_wait);
                        Some(status.code().unwrap_or(1))
                    }
                    Ok(None) => None,
                    Err(_) => {
                        jobs.remove(&id_for_wait);
                        Some(1)
                    }
                }
            };
            if let Some(code) = status {
                emit_event(
                    &app_for_thread,
                    LocalRunEvent {
                        id: id_for_wait,
                        kind: "exit",
                        line: None,
                        code: Some(code),
                    },
                );
                break;
            }
        }
    });

    Ok(LocalRunStarted {
        id,
        output_dir: output_dir.to_string_lossy().to_string(),
        script_path: script_path.to_string_lossy().to_string(),
    })
}

#[tauri::command]
pub fn stop_local_run(state: tauri::State<'_, RunManager>, id: String) -> Result<(), String> {
    state.stop(&id)
}
