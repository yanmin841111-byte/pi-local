use crate::config::{BackendKind, ModelEntry, Registry, log_path, pid_path, state_dir};
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

pub fn find_uv() -> Option<String> {
    if let Ok(out) = Command::new("which").arg("uv").output()
        && out.status.success()
    {
        let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !p.is_empty() {
            return Some(p);
        }
    }
    let fallback = crate::config::home_dir().join(".local/bin/uv");
    if fallback.exists() {
        return Some(fallback.to_string_lossy().to_string());
    }
    None
}

pub fn find_pi() -> Option<PathBuf> {
    let default = crate::config::home_dir().join(".pi/agent/bin/pi");
    if default.is_file() {
        return Some(default);
    }
    if let Ok(out) = Command::new("which").arg("pi").output()
        && out.status.success()
    {
        let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !p.is_empty() {
            return Some(PathBuf::from(p));
        }
    }
    None
}

/// Fast, subprocess-free check that both the managed Python binary and `mlx_vlm`
/// package directory exist inside the configured virtual environment.
pub fn is_runtime_ready(reg: &Registry) -> bool {
    if !reg.python_bin().is_file() {
        return false;
    }
    if reg.server.python_venv.join("bin/mlx_vlm.server").is_file() {
        return true;
    }
    let Ok(entries) = fs::read_dir(reg.server.python_venv.join("lib")) else {
        return false;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if name.to_string_lossy().starts_with("python")
            && entry.path().join("site-packages/mlx_vlm").is_dir()
        {
            return true;
        }
    }
    false
}

pub fn ensure_venv(reg: &Registry) -> Result<()> {
    let py = reg.python_bin();
    if py.exists() {
        let ready = Command::new(&py)
            .args([
                "-c",
                "from importlib.metadata import version; version('mlx-vlm')",
            ])
            .stderr(Stdio::null())
            .status()?;
        return if ready.success() {
            Ok(())
        } else {
            upgrade_runtime(reg)
        };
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
        .args(["-ww", "-p", &pid.to_string(), "-o", "command="])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let cmd = String::from_utf8_lossy(&out.stdout);
    let port_flag = format!("--port {}", reg.server.port);
    let expected = format!("{} -m mlx_vlm.server ", reg.python_bin().display());
    if cmd.starts_with(&expected) && cmd.contains(&format!("{port_flag} ")) {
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

    wait_for_exit(Duration::from_secs(6), || read_running_pid(reg).is_some())
        .with_context(|| format!("Server PID {pid} did not stop; keeping its PID file"))?;
    fs::remove_file(pid_path())?;
    Ok(true)
}

fn wait_for_exit(timeout: Duration, mut running: impl FnMut() -> bool) -> Result<()> {
    let deadline = std::time::Instant::now() + timeout;
    while running() {
        if std::time::Instant::now() >= deadline {
            bail!("Timed out waiting for process exit");
        }
        thread::sleep(Duration::from_millis(100));
    }
    Ok(())
}

pub fn start_model(reg: &mut Registry, model: &ModelEntry) -> Result<()> {
    if model.backend != BackendKind::MlxVlm {
        bail!(
            "Backend `{}` is not yet implemented in v0.1 (currently supports `mlx-vlm`).",
            model.backend
        );
    }

    anyhow::ensure!(
        reg.server.host == "127.0.0.1",
        "Only loopback (127.0.0.1) is supported"
    );
    anyhow::ensure!(
        model.local_path.join("config.json").is_file(),
        "Model config is missing from {}",
        model.local_path.display()
    );
    anyhow::ensure!(
        model.extra_args.iter().all(|arg| ![
            "--host",
            "--port",
            "--api-key",
            "--model",
            "--reload",
            "--trust-remote-code"
        ]
        .contains(&arg.split('=').next().unwrap_or_default())),
        "Backend arguments cannot override managed service settings"
    );
    anyhow::ensure!(
        valid_alias(&model.alias),
        "Alias must contain only letters, digits, hyphens, or underscores"
    );
    let target = model.local_path.canonicalize()?;
    let model_id = &model.alias;
    let aliases = state_dir().join("models");
    let link = aliases.join(model_id);
    if let Some(info) = health_check(reg) {
        let ready = info
            .get("model_ready")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let loaded = info
            .get("loaded_model")
            .and_then(Value::as_str)
            .unwrap_or("");
        if ready
            && loaded == model_id
            && read_running_pid(reg).is_some()
            && link.canonicalize().is_ok_and(|path| path == target)
        {
            reg.server.active_alias = Some(model.alias.clone());
            return Ok(());
        }
    }

    // Single active model policy to protect unified memory on Apple Silicon
    if read_running_pid(reg).is_some() {
        println!("Stopping previous model server to free memory...");
        stop_server(reg)?;
    }

    std::net::TcpListener::bind((reg.server.host.as_str(), reg.server.port))
        .context("Cannot start: the configured port is already in use")?;
    let py = reg.python_bin();
    if !py.exists() {
        bail!(
            "Managed Python runtime not found at {}. Run `pi-local init` first.",
            py.display()
        );
    }

    fs::create_dir_all(&aliases)?;
    for entry in fs::read_dir(&aliases)? {
        let entry = entry?;
        if entry.path() != link && entry.file_type()?.is_symlink() {
            fs::remove_file(entry.path())?;
        }
    }
    let staging = tempfile::tempdir_in(&aliases)?;
    let staged_link = staging.path().join("alias");
    std::os::unix::fs::symlink(target, &staged_link)?;
    fs::rename(staged_link, link)?;

    let log_file_path = log_path();
    rotate_log_if_needed(&log_file_path, 2 * 1024 * 1024);
    let log_offset = fs::metadata(&log_file_path).map(|m| m.len()).unwrap_or(0);
    let log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_file_path)
        .with_context(|| format!("Failed to open {}", log_file_path.display()))?;
    let log_err = log_file.try_clone()?;

    let mut cmd = Command::new(&py);
    cmd.process_group(0).current_dir(&aliases).args([
        "-m",
        "mlx_vlm.server",
        "--host",
        &reg.server.host,
        "--port",
        &reg.server.port.to_string(),
        "--model",
        model_id,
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

    let mut child = cmd
        .spawn()
        .with_context(|| format!("Failed to spawn mlx_vlm.server via {}", py.display()))?;
    let startup = (|| -> Result<()> {
        crate::config::atomic_write(&pid_path(), child.id().to_string().as_bytes())?;

        println!("Loading `{}` ({})...", model.alias, model.repo);
        let mut last_stage = String::new();
        let deadline = std::time::Instant::now() + Duration::from_secs(300);
        while std::time::Instant::now() < deadline {
            if let Some(status) = child.try_wait()? {
                bail!(
                    "Server process exited ({status}). See {}{}",
                    log_file_path.display(),
                    format_log_tail(&log_file_path, log_offset, 20)
                );
            }
            if let Some(info) = health_check(reg) {
                let ready = info
                    .get("model_ready")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let loaded = info
                    .get("loaded_model")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if ready && loaded == model_id {
                    reg.server.active_alias = Some(model.alias.clone());
                    return Ok(());
                }
                if let Some(stage) = info
                    .pointer("/model_load_progress/stage")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty() && *s != "ready")
                {
                    let pct = info
                        .pointer("/model_load_progress/stage_percent")
                        .and_then(Value::as_f64)
                        .map(|p| format!(" ({:.0}%)", p))
                        .unwrap_or_default();
                    let label = format!("Loading stage: {stage}{pct}");
                    if label != last_stage {
                        println!("{label}");
                        last_stage = label;
                    }
                }
                if let Some(failures) = info.get("preload_failures").and_then(Value::as_object)
                    && !failures.is_empty()
                {
                    bail!(
                        "Model preload failed: {}. See {}{}",
                        serde_json::to_string(failures).unwrap_or_default(),
                        log_file_path.display(),
                        format_log_tail(&log_file_path, log_offset, 20)
                    );
                }
            }
            thread::sleep(Duration::from_secs(1));
        }

        bail!(
            "Timed out waiting for model `{}` to load. See {}{}",
            model.alias,
            log_file_path.display(),
            format_log_tail(&log_file_path, log_offset, 20)
        )
    })();
    if startup.is_err() {
        let _ = child.kill();
        child
            .wait()
            .context("Failed to reap unsuccessful server startup")?;
        let _ = fs::remove_file(pid_path());
    }
    startup
}

fn rotate_log_if_needed(path: &Path, max_bytes: u64) {
    if let Ok(meta) = fs::metadata(path)
        && meta.len() > max_bytes
    {
        let backup = path.with_extension("log.old");
        let _ = fs::rename(path, backup);
    }
}

fn format_log_tail(path: &Path, offset: u64, max_lines: usize) -> String {
    let tail = read_log_tail(path, offset, max_lines);
    if tail.is_empty() {
        String::new()
    } else {
        format!("\n\nRecent server log output:\n{tail}")
    }
}

fn read_log_tail(path: &Path, offset: u64, max_lines: usize) -> String {
    let Ok(mut file) = fs::File::open(path) else {
        return String::new();
    };
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let start = offset.min(len).max(len.saturating_sub(64 * 1024));
    if file.seek(SeekFrom::Start(start)).is_err() {
        return String::new();
    }
    let mut buf = Vec::new();
    if file.read_to_end(&mut buf).is_err() {
        return String::new();
    }
    let text = String::from_utf8_lossy(&buf);
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim_end)
        .filter(|line| !line.trim().is_empty())
        .collect();
    let from = lines.len().saturating_sub(max_lines);
    lines[from..].join("\n")
}

pub fn valid_alias(alias: &str) -> bool {
    alias
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphanumeric)
        && alias
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
}

pub fn smoke_test(reg: &Registry, model: &ModelEntry) -> Result<()> {
    use std::io::BufReader;
    println!("Testing streaming reply from `{}`...", model.alias);
    let response = ureq::post(&format!("{}/chat/completions", reg.base_url()))
        .timeout(Duration::from_secs(60))
        .set("Authorization", &format!("Bearer {}", reg.server.api_key))
        .send_json(serde_json::json!({
            "model": model.alias,
            "reasoning_effort": "none",
            "messages": [{"role":"user", "content":"Reply with OK."}],
            "stream": true,
            "max_tokens": 512
        }))
        .context("Streaming smoke test request failed")?;
    check_stream(BufReader::new(response.into_reader()))
}

fn check_stream(reader: impl std::io::BufRead) -> Result<()> {
    let mut text = false;
    for line in reader.lines() {
        let line = line?;
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            continue;
        };
        if data == "[DONE]" {
            anyhow::ensure!(text, "Stream ended without a text reply");
            return Ok(());
        }
        let chunk: Value = serde_json::from_str(data)?;
        anyhow::ensure!(
            chunk.get("error").is_none(),
            "Server returned a streaming error"
        );
        text |= chunk["choices"][0]["delta"]["content"]
            .as_str()
            .is_some_and(|s| !s.is_empty());
    }
    bail!("Stream ended without a completion marker")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_check_requires_reply_and_completion() {
        let reply = "data: {\"choices\":[{\"delta\":{\"content\":\"OK\"}}]}\n";
        assert!(check_stream(format!("{reply}data: [DONE]\n").as_bytes()).is_ok());
        assert!(check_stream(reply.as_bytes()).is_err());
        assert!(check_stream(b"data: [DONE]\n".as_slice()).is_err());
    }

    #[test]
    fn exit_timeout_is_not_success() {
        assert!(wait_for_exit(Duration::ZERO, || true).is_err());
        assert!(wait_for_exit(Duration::ZERO, || false).is_ok());
    }
}
