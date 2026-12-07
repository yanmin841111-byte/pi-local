use crate::config::{BackendKind, ModelEntry, Registry, log_path, pid_path, state_dir};
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::fs::{self, OpenOptions};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

pub fn find_uv() -> Option<String> {
    if let Ok(out) = Command::new("which").arg("uv").output() {
        if out.status.success() {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !p.is_empty() {
                return Some(p);
            }
        }
    }
    let fallback = crate::config::home_dir().join(".local/bin/uv");
    if fallback.exists() {
        return Some(fallback.to_string_lossy().to_string());
    }
    None
}

pub fn ensure_venv(reg: &Registry) -> Result<()> {
    let py = reg.python_bin();
    if py.exists() {
        return Ok(());
    }
    let uv = find_uv().context("`uv` not found. Install uv first (https://docs.astral.sh/uv/).")?;
    fs::create_dir_all(state_dir())?;

    println!(
        "Creating managed Python environment at {}...",
        reg.server.python_venv.display()
    );
    let status = Command::new(&uv)
        .args(["venv", "--python", "3.13"])
        .arg(&reg.server.python_venv)
        .status()
        .context("Failed to run `uv venv`")?;
    if !status.success() {
        bail!("`uv venv` failed with status {status}");
    }

    upgrade_runtime(reg)
}

pub fn upgrade_runtime(reg: &Registry) -> Result<()> {
    let uv = find_uv().context("`uv` not found. Install uv first (https://docs.astral.sh/uv/).")?;
    let py = reg.python_bin();
    if !py.exists() {
        return ensure_venv(reg);
    }

    println!("Installing / upgrading mlx-vlm in {}...", py.display());
    let status = Command::new(&uv)
        .args(["pip", "install", "--python"])
        .arg(&py)
        .args(["-U", "mlx-vlm"])
        .status()
        .context("Failed to run `uv pip install -U mlx-vlm`")?;
    if !status.success() {
        bail!("`uv pip install -U mlx-vlm` failed with status {status}");
    }
    Ok(())
}

pub fn health_check(reg: &Registry) -> Option<Value> {
    let resp = ureq::get(&reg.health_url())
        .set("Authorization", &format!("Bearer {}", reg.server.api_key))
        .timeout(Duration::from_secs(3))
        .call()
        .ok()?;
    resp.into_json::<Value>().ok()
}

pub fn read_running_pid(reg: &Registry) -> Option<u32> {
    let raw = fs::read_to_string(pid_path()).ok()?;
    let pid: u32 = raw.trim().parse().ok()?;
    let out = Command::new("/bin/ps")
        .args(["-p", &pid.to_string(), "-o", "command="])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let cmd = String::from_utf8_lossy(&out.stdout);
    let port_flag = format!("--port {}", reg.server.port);
    if cmd.contains("mlx_vlm.server") && cmd.contains(&port_flag) {
        Some(pid)
    } else {
        None
    }
}

pub fn stop_server(reg: &Registry) -> Result<bool> {
    let Some(pid) = read_running_pid(reg) else {
        let _ = fs::remove_file(pid_path());
        return Ok(false);
    };

    let status = Command::new("/bin/kill")
        .args(["-TERM", &pid.to_string()])
        .status()
        .context("Failed to send SIGTERM to local model server")?;
    if !status.success() {
        bail!("Failed to terminate server PID {pid}");
    }

    for _ in 0..30 {
        if read_running_pid(reg).is_none() {
            break;
        }
        thread::sleep(Duration::from_millis(200));
    }
    let _ = fs::remove_file(pid_path());
    Ok(true)
}

pub fn start_model(reg: &mut Registry, model: &ModelEntry) -> Result<()> {
    if model.backend != BackendKind::MlxVlm {
        bail!(
            "Backend `{}` is not yet implemented in v0.1 (currently supports `mlx-vlm`).",
            model.backend
        );
    }

    let model_id = model.local_path.to_string_lossy().to_string();
    if let Some(info) = health_check(reg) {
        let ready = info.get("model_ready").and_then(Value::as_bool).unwrap_or(false);
        let loaded = info.get("loaded_model").and_then(Value::as_str).unwrap_or("");
        if ready && loaded == model_id {
            reg.server.active_alias = Some(model.alias.clone());
            reg.save()?;
            return Ok(());
        }
    }

    // Single active model policy to protect unified memory on Apple Silicon
    if read_running_pid(reg).is_some() {
        println!("Stopping previous model server to free memory...");
        stop_server(reg)?;
    }

    let py = reg.python_bin();
    if !py.exists() {
        bail!(
            "Managed Python runtime not found at {}. Run `pi-local init` first.",
            py.display()
        );
    }

    fs::create_dir_all(state_dir())?;
    let log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path())
        .with_context(|| format!("Failed to open {}", log_path().display()))?;
    let log_err = log_file.try_clone()?;

    let mut cmd = Command::new(&py);
    cmd.args([
        "-m",
        "mlx_vlm.server",
        "--host",
        &reg.server.host,
        "--port",
        &reg.server.port.to_string(),
        "--model",
        &model_id,
        "--api-key",
        &reg.server.api_key,
        "--max-num-seqs",
        "1",
        "--max-kv-size",
        &model.context_window.to_string(),
        "--max-tokens",
        &model.max_tokens.to_string(),
    ]);
    for arg in &model.extra_args {
        cmd.arg(arg);
    }
    cmd.env("HF_HUB_OFFLINE", "1")
        .env("TOKENIZERS_PARALLELISM", "false")
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err));

    let child = cmd
        .spawn()
        .with_context(|| format!("Failed to spawn mlx_vlm.server via {}", py.display()))?;
    fs::write(pid_path(), child.id().to_string())?;

    println!("Loading `{}` ({})...", model.alias, model.repo);
    for _ in 0..300 {
        if let Some(info) = health_check(reg) {
            let ready = info.get("model_ready").and_then(Value::as_bool).unwrap_or(false);
            let loaded = info.get("loaded_model").and_then(Value::as_str).unwrap_or("");
            if ready && loaded == model_id {
                reg.server.active_alias = Some(model.alias.clone());
                reg.save()?;
                return Ok(());
            }
            if let Some(failures) = info.get("preload_failures").and_then(Value::as_object) {
                if !failures.is_empty() {
                    bail!(
                        "Model preload failed: {}. See {}",
                        serde_json::to_string(failures).unwrap_or_default(),
                        log_path().display()
                    );
                }
            }
        } else if read_running_pid(reg).is_none() {
            bail!(
                "Server process exited before becoming ready. See {}",
                log_path().display()
            );
        }
        thread::sleep(Duration::from_secs(1));
    }

    bail!(
        "Timed out waiting for model `{}` to load. See {}",
        model.alias,
        log_path().display()
    )
}
