use crate::paths::AppPaths;
use serde::Serialize;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendUrls {
    pub pe_db_url: String,
    pub ensemble_api_url: String,
}

struct RunningBackends {
    pe_db: Child,
    pe_ensemble: Child,
    urls: BackendUrls,
}

#[derive(Default)]
pub struct BackendState {
    inner: Mutex<Option<RunningBackends>>,
}

impl BackendState {
    pub fn current_urls(&self) -> Option<BackendUrls> {
        let guard = self.inner.lock().ok()?;
        guard.as_ref().map(|r| r.urls.clone())
    }

    pub fn is_running(&self) -> bool {
        self.inner
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    }

    pub fn restart(&self, paths: &AppPaths) -> Result<BackendUrls, String> {
        self.stop();
        self.start(paths)
    }

    pub fn start(&self, paths: &AppPaths) -> Result<BackendUrls, String> {
        {
            let guard = self.inner.lock().map_err(|_| "Backend lock poisoned")?;
            if let Some(running) = guard.as_ref() {
                return Ok(running.urls.clone());
            }
        }

        let python_exe = paths.env_python();
        if !python_exe.is_file() {
            return Err("PE-Hub Python environment is not initialized yet.".to_string());
        }

        std::fs::create_dir_all(&paths.datasets_dir)
            .map_err(|e| format!("Failed to create datasets dir: {e}"))?;
        std::fs::create_dir_all(&paths.weights_dir)
            .map_err(|e| format!("Failed to create weights dir: {e}"))?;
        std::fs::create_dir_all(&paths.experiments_dir)
            .map_err(|e| format!("Failed to create experiments dir: {e}"))?;
        std::fs::create_dir_all(paths.plugins_dir())
            .map_err(|e| format!("Failed to create plugins dir: {e}"))?;
        std::fs::create_dir_all(paths.vendor_plugins_dir())
            .map_err(|e| format!("Failed to create vendor plugins dir: {e}"))?;

        let pe_db_port = allocate_free_port()?;
        let pe_ensemble_port = allocate_free_port()?;
        let pe_db_url = format!("http://127.0.0.1:{pe_db_port}");
        let ensemble_api_url = format!("http://127.0.0.1:{pe_ensemble_port}");

        let mut pe_db = spawn_uvicorn(
            &python_exe,
            paths,
            "pe_db.main:app",
            pe_db_port,
            None,
        )?;

        if let Err(err) = wait_for_health(pe_db_port, Duration::from_secs(90), &mut pe_db, "PE Database") {
            let _ = pe_db.kill();
            let _ = pe_db.wait();
            return Err(err);
        }

        let mut pe_ensemble = match spawn_uvicorn(
            &python_exe,
            paths,
            "pe_ensemble.main:app",
            pe_ensemble_port,
            Some(&pe_db_url),
        ) {
            Ok(child) => child,
            Err(err) => {
                let _ = pe_db.kill();
                let _ = pe_db.wait();
                return Err(err);
            }
        };

        if let Err(err) = wait_for_health(
            pe_ensemble_port,
            Duration::from_secs(90),
            &mut pe_ensemble,
            "PE Ensemble",
        ) {
            let _ = pe_db.kill();
            let _ = pe_db.wait();
            let _ = pe_ensemble.kill();
            let _ = pe_ensemble.wait();
            return Err(err);
        }

        let urls = BackendUrls {
            pe_db_url,
            ensemble_api_url,
        };

        let mut guard = self.inner.lock().map_err(|_| "Backend lock poisoned")?;
        *guard = Some(RunningBackends {
            pe_db,
            pe_ensemble,
            urls: urls.clone(),
        });
        Ok(urls)
    }

    pub fn stop(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(mut running) = guard.take() {
                let _ = running.pe_ensemble.kill();
                let _ = running.pe_ensemble.wait();
                let _ = running.pe_db.kill();
                let _ = running.pe_db.wait();
            }
        }
    }
}

fn allocate_free_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("Failed to allocate local port: {e}"))?;
    listener
        .local_addr()
        .map(|addr| addr.port())
        .map_err(|e| format!("Failed to inspect allocated port: {e}"))
}

fn spawn_uvicorn(
    python_exe: &std::path::Path,
    paths: &AppPaths,
    asgi_app: &str,
    port: u16,
    pe_db_url: Option<&str>,
) -> Result<Child, String> {
    let mut cmd = Command::new(python_exe);
    cmd.args([
        "-m",
        "uvicorn",
        asgi_app,
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "--timeout-graceful-shutdown",
        "5",
    ]);
    cmd.current_dir(&paths.app_data_dir);
    cmd.env("PE_PROJECT_ROOT", &paths.app_data_dir);
    cmd.env("DATA_ROOT", &paths.datasets_dir);
    cmd.env("MODEL_ROOT", &paths.vendor_models_dir);
    cmd.env("WEIGHTS_ROOT", &paths.weights_dir);
    cmd.env("EXPERIMENTS_ROOT", &paths.experiments_dir);
    cmd.env("PLUGINS_ROOT", paths.plugins_dir());
    cmd.env("VENDOR_PLUGINS_ROOT", paths.vendor_plugins_dir());
    if let Some(url) = pe_db_url {
        cmd.env("PE_DB_URL", url);
    }

    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    cmd.spawn()
        .map_err(|e| format!("Failed to spawn {asgi_app} on port {port}: {e}"))
}

fn wait_for_health(
    port: u16,
    timeout: Duration,
    child: &mut Child,
    label: &str,
) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(Some(status)) = child.try_wait() {
            return Err(format!("{label} exited unexpectedly with status {status}"));
        }
        if http_health_ok(port) {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(300));
    }
    Err(format!("Timed out waiting for {label} on 127.0.0.1:{port}/health"))
}

fn http_health_ok(port: u16) -> bool {
    let Ok(mut stream) = TcpStream::connect_timeout(
        &format!("127.0.0.1:{port}").parse().unwrap(),
        Duration::from_millis(400),
    ) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    let req = format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 64];
    let Ok(n) = stream.read(&mut buf) else {
        return false;
    };
    let head = String::from_utf8_lossy(&buf[..n]);
    head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200")
}
