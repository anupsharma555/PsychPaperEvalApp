#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::hash_map::DefaultHasher;
use std::fs::{self, OpenOptions};
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tauri::{Manager, State};

#[cfg(target_family = "unix")]
use std::os::unix::process::CommandExt;

const BACKEND_PORT: u16 = 8000;
const STARTUP_TIMEOUT_SEC: u64 = 180;

type SharedState = Mutex<DesktopState>;

#[derive(Debug, Serialize, Deserialize, Clone)]
struct RuntimeInfo {
    api_base: String,
    desktop_pid: u32,
    backend_pid: Option<u32>,
    startup_state: String,
    last_start_error: Option<String>,
    ui_python_path: String,
    backend_python_path: String,
    backend_command_fingerprint: String,
    logs_dir: String,
    run_dir: String,
    backend_started_at: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct SidecarMarker {
    pid: u32,
    cmd_fingerprint: String,
    started_at: String,
}

#[derive(Debug)]
struct DesktopState {
    root: PathBuf,
    logs_dir: PathBuf,
    run_dir: PathBuf,
    api_base: String,
    startup_state: String,
    last_start_error: Option<String>,
    ui_python_path: String,
    backend_python_path: String,
    backend_command_fingerprint: String,
    backend_started_at: Option<String>,
    backend_child: Option<Child>,
}

impl DesktopState {
    fn new(root: PathBuf) -> Result<Self, String> {
        let logs_dir = dirs::home_dir()
            .ok_or_else(|| "Unable to resolve user home directory".to_string())?
            .join("Library")
            .join("Logs")
            .join("PaperEval");
        let run_dir = root.join(".run");
        fs::create_dir_all(&logs_dir).map_err(|err| format!("Failed to create logs dir: {err}"))?;
        fs::create_dir_all(&run_dir).map_err(|err| format!("Failed to create run dir: {err}"))?;

        let backend_python_path = resolve_backend_python(&root).display().to_string();
        let backend_command_fingerprint = fingerprint(&format!(
            "{} scripts/run_app.py --api-only --backend-port {} --llm-provider auto",
            backend_python_path, BACKEND_PORT
        ));

        Ok(Self {
            root,
            logs_dir,
            run_dir,
            api_base: format!("http://127.0.0.1:{BACKEND_PORT}/api"),
            startup_state: "booting".to_string(),
            last_start_error: None,
            ui_python_path: std::env::var("PYTHON").unwrap_or_else(|_| "n/a".to_string()),
            backend_python_path,
            backend_command_fingerprint,
            backend_started_at: None,
            backend_child: None,
        })
    }

    fn marker_path(&self) -> PathBuf {
        self.run_dir.join("desktop_sidecar.json")
    }

    fn desktop_log_path(&self) -> PathBuf {
        self.logs_dir.join("desktop_shell.log")
    }

    fn backend_log_path(&self) -> PathBuf {
        self.logs_dir.join("backend_desktop.log")
    }

    fn runtime_snapshot_path(&self) -> PathBuf {
        self.logs_dir.join("desktop_runtime.json")
    }

    fn lifecycle_path(&self) -> PathBuf {
        self.run_dir.join("lifecycle_events.jsonl")
    }

    fn runtime_info(&self) -> RuntimeInfo {
        RuntimeInfo {
            api_base: self.api_base.clone(),
            desktop_pid: std::process::id(),
            backend_pid: self.backend_child.as_ref().map(|child| child.id()),
            startup_state: self.startup_state.clone(),
            last_start_error: self.last_start_error.clone(),
            ui_python_path: self.ui_python_path.clone(),
            backend_python_path: self.backend_python_path.clone(),
            backend_command_fingerprint: self.backend_command_fingerprint.clone(),
            logs_dir: self.logs_dir.display().to_string(),
            run_dir: self.run_dir.display().to_string(),
            backend_started_at: self.backend_started_at.clone(),
        }
    }

    fn append_log(&self, message: &str) {
        let ts = unix_ts();
        if let Ok(mut handle) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.desktop_log_path())
        {
            let _ = writeln!(handle, "[{ts}] {message}");
        }
    }

    fn log_lifecycle(&self, event: &str, details: serde_json::Value) {
        let payload = json!({
            "event": event,
            "timestamp": unix_ts(),
            "details": details,
        });
        if let Ok(mut handle) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.lifecycle_path())
        {
            let _ = writeln!(handle, "{}", payload);
        }
    }

    fn write_runtime_snapshot(&self) {
        let payload =
            serde_json::to_vec_pretty(&self.runtime_info()).unwrap_or_else(|_| b"{}".to_vec());
        let _ = fs::write(self.runtime_snapshot_path(), payload);
    }

    fn write_marker(&self, pid: u32) {
        let payload = SidecarMarker {
            pid,
            cmd_fingerprint: self.backend_command_fingerprint.clone(),
            started_at: unix_ts(),
        };
        let serialized = serde_json::to_vec_pretty(&payload).unwrap_or_default();
        let _ = fs::write(self.marker_path(), serialized);
    }

    fn spawn_backend(&mut self) -> Result<u32, String> {
        let backend_log_path = self.backend_log_path();
        let mut backend_log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&backend_log_path)
            .map_err(|err| format!("Failed to open backend log: {err}"))?;
        let _ = writeln!(backend_log, "\n---- {} backend start ----", unix_ts());

        let backend_python = PathBuf::from(&self.backend_python_path);
        let mut cmd = Command::new(backend_python);
        cmd.current_dir(&self.root)
            .arg("scripts/run_app.py")
            .arg("--api-only")
            .arg("--backend-port")
            .arg(BACKEND_PORT.to_string())
            .arg("--llm-provider")
            .arg("auto")
            .env("PAPER_EVAL_ROOT", &self.root)
            .env_remove("OPENAI_API_KEY")
            .env_remove("PSYCHPAPER_OPENAI_API_KEY")
            .env("PAPER_EVAL_MANAGE_GROBID", "true")
            .env("PAPER_EVAL_STOP_GROBID_ON_EXIT", "true")
            .stdout(Stdio::from(backend_log.try_clone().map_err(|err| {
                format!("Failed to clone backend log handle: {err}")
            })?))
            .stderr(Stdio::from(backend_log));

        #[cfg(target_family = "unix")]
        unsafe {
            cmd.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }

        let child = cmd
            .spawn()
            .map_err(|err| format!("Failed to spawn backend process: {err}"))?;
        let pid = child.id();
        self.backend_child = Some(child);
        self.backend_started_at = Some(unix_ts());
        self.write_marker(pid);
        self.log_lifecycle(
            "desktop_backend_spawned",
            json!({"pid": pid, "api_base": self.api_base.clone()}),
        );

        Ok(pid)
    }

    fn stop_backend(&mut self) {
        self.startup_state = "stopping".to_string();
        self.write_runtime_snapshot();

        // A Web or API launcher may be serving this window. Only signal our own child.
        if let Some(mut child) = self.backend_child.take() {
            let pid = child.id();
            if matches!(child.try_wait(), Ok(None)) {
                terminate_launcher(&mut child);
            }
            let _ = fs::remove_file(self.marker_path());
            self.log_lifecycle("desktop_backend_stopped", json!({"pid": pid}));
        }
        self.backend_started_at = None;
        self.startup_state = "stopped".to_string();
        self.write_runtime_snapshot();
    }
}

#[tauri::command]
fn runtime_info(state: State<'_, SharedState>) -> Result<RuntimeInfo, String> {
    let guard = state
        .lock()
        .map_err(|_| "Failed to lock desktop state".to_string())?;
    Ok(guard.runtime_info())
}

#[tauri::command]
async fn restart_backend(app: tauri::AppHandle) -> Result<RuntimeInfo, String> {
    tauri::async_runtime::spawn_blocking(move || start_backend(&app.state::<SharedState>(), true))
        .await
        .map_err(|err| err.to_string())?
}

#[tauri::command]
fn open_logs_folder(state: State<'_, SharedState>) -> Result<String, String> {
    let guard = state
        .lock()
        .map_err(|_| "Failed to lock desktop state".to_string())?;
    Command::new("open")
        .arg(&guard.logs_dir)
        .spawn()
        .map_err(|err| format!("Failed to open logs folder: {err}"))?;
    Ok(guard.logs_dir.display().to_string())
}

#[tauri::command]
fn export_diagnostics(state: State<'_, SharedState>) -> Result<String, String> {
    let guard = state
        .lock()
        .map_err(|_| "Failed to lock desktop state".to_string())?;

    let archive_path = guard.logs_dir.join(format!(
        "papereval-diagnostics-{}.zip",
        unix_ts().replace(':', "-")
    ));

    let candidates = [
        guard.desktop_log_path(),
        guard.backend_log_path(),
        guard.runtime_snapshot_path(),
        guard.lifecycle_path(),
        guard.run_dir.join("runtime_events.jsonl"),
    ];

    let existing: Vec<PathBuf> = candidates
        .iter()
        .filter(|path| path.exists())
        .cloned()
        .collect();

    if existing.is_empty() {
        return Err("No diagnostic files were found.".to_string());
    }

    let mut cmd = Command::new("zip");
    cmd.arg("-j").arg(&archive_path);
    for item in &existing {
        cmd.arg(item);
    }
    let output = cmd
        .output()
        .map_err(|err| format!("Failed to run zip command: {err}"))?;

    if !output.status.success() {
        return Err(format!(
            "zip command failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    Ok(archive_path.display().to_string())
}

fn resolve_root() -> Result<PathBuf, String> {
    if let Ok(root) = std::env::var("PAPER_EVAL_ROOT") {
        let root_path = PathBuf::from(root);
        if is_project_root(&root_path) {
            return Ok(root_path);
        }
    }

    let cwd = std::env::current_dir().map_err(|err| format!("Failed to get cwd: {err}"))?;
    for candidate in cwd.ancestors() {
        if is_project_root(candidate) {
            return Ok(candidate.to_path_buf());
        }
    }

    let exe =
        std::env::current_exe().map_err(|err| format!("Failed to resolve current exe: {err}"))?;
    for candidate in exe.ancestors() {
        if is_project_root(candidate) {
            return Ok(candidate.to_path_buf());
        }
    }

    Err("Could not resolve PaperEval project root".to_string())
}

fn is_project_root(path: &Path) -> bool {
    path.join("backend").exists()
        && path.join("scripts").exists()
        && path.join("desktop_ui").exists()
}

fn resolve_backend_python(root: &Path) -> PathBuf {
    let preferred = root.join(".venv").join("bin").join("python");
    if preferred.exists() {
        return preferred;
    }
    PathBuf::from("/usr/bin/python3")
}

fn is_papereval(status: &serde_json::Value, root: &Path) -> bool {
    status["backend_ready"] == true
        && status["processing"].is_object()
        && matches!(status["provider"].as_str(), Some("local" | "openai"))
        && status["runtime_build"]["source_root"]
            .as_str()
            .map(Path::new)
            == Some(root)
}

fn existing_backend(api_base: &str, root: &Path) -> Result<bool, String> {
    let client = Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(4))
        .build()
        .map_err(|err| err.to_string())?;
    match client.get(format!("{api_base}/status")).send() {
        Err(err) if err.is_connect() => Ok(false),
        Ok(resp) if resp.status().is_success() => {
            let status = resp.json::<serde_json::Value>().unwrap_or_default();
            if is_papereval(&status, root) {
                Ok(true)
            } else {
                Err(
                    "Port 8000 belongs to another service or checkout. Free the port and retry."
                        .into(),
                )
            }
        }
        _ => Err("Port 8000 is busy. Check the existing server and retry.".into()),
    }
}

fn start_backend(state: &SharedState, restart: bool) -> Result<RuntimeInfo, String> {
    let lock = || {
        state
            .lock()
            .map_err(|_| "Desktop state unavailable".to_string())
    };
    let (api_base, root) = {
        let mut guard = lock()?;
        if guard.startup_state == "stopped" || guard.startup_state == "backend_starting" {
            return Err("Desktop is closing or already connecting.".into());
        }
        if restart {
            guard.stop_backend();
        }
        guard.startup_state = "backend_starting".into();
        guard.last_start_error = None;
        guard.write_runtime_snapshot();
        (guard.api_base.clone(), guard.root.clone())
    };

    // Neither the main event loop nor the runtime_info lock waits for Docker or Python.
    let started = Instant::now();
    let result = connect_backend(state, || existing_backend(&api_base, &root));
    let mut guard = lock()?;
    if guard.startup_state == "stopped" {
        return Err("Desktop closed.".into());
    }
    match result {
        Ok(owned) => {
            guard.startup_state = if owned {
                "backend_ready"
            } else {
                "backend_attached"
            }
            .into();
            guard.log_lifecycle(
                "desktop_backend_ready",
                json!({
                    "owned": owned,
                    "pid": guard.backend_child.as_ref().map(Child::id),
                    "elapsed_ms": started.elapsed().as_millis()
                }),
            );
            guard.write_runtime_snapshot();
            // JobRunner already recovers stale jobs before accepting work. Repeating
            // recovery here can interrupt jobs claimed while the window was loading.
            Ok(guard.runtime_info())
        }
        Err(err) => {
            guard.stop_backend();
            guard.last_start_error = Some(err.clone());
            guard.startup_state = "degraded".into();
            guard.append_log(&format!("Backend startup failed: {err}"));
            guard.write_runtime_snapshot();
            Err(err)
        }
    }
}

fn connect_backend(
    state: &SharedState,
    mut probe: impl FnMut() -> Result<bool, String>,
) -> Result<bool, String> {
    if probe()? {
        return Ok(false);
    }
    let lock = || {
        state
            .lock()
            .map_err(|_| "Desktop state unavailable".to_string())
    };
    let (pid, ready_file) = {
        let mut guard = lock()?;
        if guard.startup_state == "stopped" {
            return Err("Desktop closed.".into());
        }
        let path = guard.run_dir.join(format!("pids.{BACKEND_PORT}.json"));
        (guard.spawn_backend()?, path)
    };
    // run_app.py atomically writes this receipt only after its own HTTP readiness check.
    let deadline = Instant::now() + Duration::from_secs(STARTUP_TIMEOUT_SEC);
    while Instant::now() < deadline {
        let exit = lock()?
            .backend_child
            .as_mut()
            .ok_or("Desktop closed.")?
            .try_wait()
            .map_err(|err| err.to_string())?;
        if let Some(status) = exit {
            if !status.success() {
                return Err(format!(
                    "Launcher exited ({status}). Check Open Logs and retry."
                ));
            }
            // run_app.py exits successfully if another launcher holds the port
            // lock. Its server may still be starting. Never claim its receipt.
            {
                let mut guard = lock()?;
                guard.backend_child = None;
                guard.backend_started_at = None;
                let _ = fs::remove_file(guard.marker_path());
            }
            while Instant::now() < deadline {
                if lock()?.startup_state == "stopped" {
                    return Err("Desktop closed.".into());
                }
                if probe()? {
                    return Ok(false);
                }
                std::thread::sleep(Duration::from_millis(250));
            }
            break;
        }
        if let Ok(bytes) = fs::read(&ready_file) {
            let record = serde_json::from_slice::<serde_json::Value>(&bytes).unwrap_or_default();
            if record["launcher_pid"] == pid && record["backend_port"] == BACKEND_PORT {
                return Ok(true);
            }
        }
        std::thread::sleep(Duration::from_millis(120));
    }
    Err("Backend readiness timed out. Check Open Logs and retry.".into())
}

fn terminate_launcher(child: &mut Child) {
    #[cfg(target_family = "unix")]
    unsafe {
        libc::kill(child.id() as i32, libc::SIGTERM);
    }
    // Give the launcher time to release its backend and managed GROBID container.
    let deadline = Instant::now() + Duration::from_secs(8);
    while Instant::now() < deadline {
        if !matches!(child.try_wait(), Ok(None)) {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn fingerprint(value: &str) -> String {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    format!("{:x}", hasher.finish())
}

fn unix_ts() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    now.to_string()
}

fn main() {
    let root = match resolve_root() {
        Ok(root) => root,
        Err(err) => {
            eprintln!("{err}");
            return;
        }
    };

    if let Err(err) = enforce_bundle_guard(&root) {
        eprintln!("{err}");
        return;
    }

    let state = match DesktopState::new(root) {
        Ok(state) => state,
        Err(err) => {
            eprintln!("{err}");
            return;
        }
    };

    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.unminimize();
                let _ = window.show();
                let _ = window.set_focus();
            }
        }))
        .manage(Mutex::new(state))
        .invoke_handler(tauri::generate_handler![
            runtime_info,
            restart_backend,
            open_logs_folder,
            export_diagnostics
        ])
        .setup(|app| {
            let handle = app.handle().clone();
            std::thread::spawn(move || {
                let state = handle.state::<SharedState>();
                if let Ok(guard) = state.lock() {
                    guard.log_lifecycle(
                        "desktop_shell_startup",
                        json!({"api_base": guard.api_base}),
                    );
                }
                let _ = start_backend(&state, false);
            });
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let state = window.state::<SharedState>();
                let mut guard = match state.lock() {
                    Ok(guard) => guard,
                    Err(_) => return,
                };
                guard.append_log("Window close requested, stopping backend.");
                guard.stop_backend();
                window.app_handle().exit(0);
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running PaperEval desktop shell");
}

fn enforce_bundle_guard(root: &Path) -> Result<(), String> {
    let exe = std::env::current_exe()
        .map_err(|err| format!("Failed to resolve executable path: {err}"))?;
    let exe_str = exe.display().to_string();
    if exe_str.contains("/dist/") || exe_str.contains("/build/") {
        let canonical = root.join("PaperEval.app");
        show_alert(
            "PaperEval Desktop",
            &format!(
                "This launcher location is deprecated.\\n\\nUse only:\\n{}",
                canonical.display()
            ),
        );
        return Err(format!("Deprecated launcher path: {}", exe.display()));
    }
    Ok(())
}

fn show_alert(title: &str, message: &str) {
    let script = format!(
        "display alert \"{}\" message \"{}\"",
        title.replace('"', "'"),
        message.replace('"', "'")
    );
    let _ = Command::new("osascript").arg("-e").arg(script).status();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::TcpListener;

    fn test_state(root: &Path, api_base: String) -> SharedState {
        Mutex::new(DesktopState {
            root: root.to_path_buf(),
            logs_dir: root.to_path_buf(),
            run_dir: root.to_path_buf(),
            api_base,
            startup_state: "booting".into(),
            last_start_error: None,
            ui_python_path: String::new(),
            backend_python_path: "/bin/sh".into(),
            backend_command_fingerprint: String::new(),
            backend_started_at: None,
            backend_child: None,
        })
    }

    #[test]
    fn startup_ignores_stale_readiness_and_close_signals_the_owned_launcher() {
        let root = std::env::temp_dir().join(format!("papereval-start-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("scripts")).unwrap();
        // A simulated launcher writes the same port-scoped receipt as run_app.py.
        fs::write(
            root.join("scripts/run_app.py"),
            r#"
trap 'touch closed; exit 0' TERM
sleep 0.25
printf '{"launcher_pid":%s,"backend_port":8000}' "$$" > pids.8000.json
while true; do sleep 0.05; done
"#,
        )
        .unwrap();
        fs::write(
            root.join("pids.8000.json"),
            r#"{"launcher_pid":0,"backend_port":8000}"#,
        )
        .unwrap();
        let state = test_state(&root, "http://127.0.0.1:0/api".into());
        let started = Instant::now();
        let info = start_backend(&state, false).unwrap();
        eprintln!("Managed launcher readiness took {:?}", started.elapsed());
        assert_eq!(info.startup_state, "backend_ready");
        assert!(started.elapsed() >= Duration::from_millis(250));
        assert!(info.backend_pid.is_some());
        state.lock().unwrap().stop_backend();
        assert!(root.join("closed").exists());
        assert!(!root.join("desktop_sidecar.json").exists());
        for file in [
            "closed",
            "scripts/run_app.py",
            "pids.8000.json",
            "backend_desktop.log",
            "lifecycle_events.jsonl",
            "desktop_runtime.json",
        ] {
            fs::remove_file(root.join(file)).unwrap();
        }
        fs::remove_dir(root.join("scripts")).unwrap();
        fs::remove_dir(root).unwrap();
    }

    #[test]
    fn contended_start_waits_for_verified_attachment_but_launcher_errors_fail_fast() {
        let root = std::env::temp_dir().join(format!("papereval-contended-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("scripts")).unwrap();
        let script = root.join("scripts/run_app.py");
        // test_state uses /bin/sh, and the injected probe never touches a port.
        fs::write(&script, "exit 0\n").unwrap();
        let state = test_state(&root, String::new());
        let mut checks = [false, false, true].into_iter();
        let owned = connect_backend(&state, || Ok(checks.next().unwrap())).unwrap();
        assert!(!owned);
        assert!(checks.next().is_none());
        assert!(state.lock().unwrap().backend_child.is_none());
        assert!(!root.join("desktop_sidecar.json").exists());

        fs::write(&script, "exit 1\n").unwrap();
        let mut initial_check = Some(false);
        let err = connect_backend(&state, || Ok(initial_check.take().unwrap())).unwrap_err();
        assert!(err.contains("Launcher exited"));
        state.lock().unwrap().stop_backend();
        for file in [
            "scripts/run_app.py",
            "backend_desktop.log",
            "lifecycle_events.jsonl",
            "desktop_runtime.json",
        ] {
            fs::remove_file(root.join(file)).unwrap();
        }
        fs::remove_dir(root.join("scripts")).unwrap();
        fs::remove_dir(root).unwrap();
    }

    #[test]
    fn attachment_requires_this_checkout_and_recognized_provider() {
        let root = Path::new("/example");
        let mut status = json!({
            "runtime_build": {"source_root": "/example"},
            "backend_ready": true, "processing": {}, "provider": "local"
        });
        assert!(is_papereval(&status, root));
        assert!(!is_papereval(&status, Path::new("/elsewhere")));
        status["provider"] = json!("openai");
        assert!(is_papereval(&status, root));
        status["provider"] = json!("unknown");
        assert!(!is_papereval(&status, root));
        assert!(!is_papereval(&json!({"backend_ready": true}), root));
    }

    #[test]
    fn attaching_and_closing_never_stops_an_existing_server() {
        let root = std::env::temp_dir().join(format!("papereval-attach-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let api_base = format!("http://{}/api", listener.local_addr().unwrap());
        let status = json!({
            "runtime_build": {"source_root": root},
            "backend_ready": true, "processing": {"running": true}, "provider": "local"
        })
        .to_string();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0; 4096];
            stream.read(&mut buf).unwrap();
            assert!(buf.starts_with(b"GET /api/status "));
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                status.len(),
                status
            )
            .unwrap();
            listener
        });
        let state = test_state(&root, api_base);
        let started = Instant::now();
        let info = start_backend(&state, false).unwrap();
        eprintln!("Loopback attachment took {:?}", started.elapsed());
        assert_eq!(info.startup_state, "backend_attached");
        assert_eq!(info.backend_pid, None);
        state.lock().unwrap().stop_backend();
        let listener = server.join().unwrap();
        listener.set_nonblocking(true).unwrap();
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
        for file in ["lifecycle_events.jsonl", "desktop_runtime.json"] {
            fs::remove_file(root.join(file)).unwrap();
        }
        fs::remove_dir(root).unwrap();
    }
}
