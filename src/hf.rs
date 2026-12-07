use crate::download_control::WorkerControl;
use crate::download_progress::{DownloadTracker, Event};
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::Duration;

#[derive(Debug, Deserialize, Default)]
pub struct HfSibling {
    pub rfilename: String,
}

#[derive(Debug, Deserialize)]
pub struct HfModelInfo {
    pub sha: String,
    #[serde(rename = "usedStorage", default)]
    pub used_storage: u64,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(rename = "library_name")]
    pub library_name: Option<String>,
    #[serde(default)]
    pub siblings: Vec<HfSibling>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DetectedCapabilities {
    pub context_window: u32,
    pub vision: bool,
    pub reasoning: bool,
}

pub fn valid_repo(repo: &str) -> bool {
    (1..=2).contains(&repo.split('/').count())
        && !repo.contains("--")
        && !repo.contains("..")
        && repo.split('/').all(|part| {
            !part.is_empty()
                && part != "."
                && part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        })
}

/// Normalize either `org/model` or a Hugging Face model URL (including `/tree/<rev>`)
/// into a validated repository ID.
pub fn normalize_repo(input: &str) -> Result<String> {
    let trimmed = input.trim();
    anyhow::ensure!(!trimmed.is_empty(), "Model repository cannot be empty");

    let lower = trimmed.to_ascii_lowercase();
    let repo = if let Some(rest) = lower
        .strip_prefix("https://")
        .or_else(|| lower.strip_prefix("http://"))
        .map(|_| {
            trimmed
                .split_once("://")
                .map(|(_, after)| after)
                .unwrap_or(trimmed)
        }) {
        let without_frag = rest.split('#').next().unwrap_or(rest);
        let without_query = without_frag.split('?').next().unwrap_or(without_frag);
        let (host, path) = without_query.split_once('/').context(
            "Paste a Hugging Face model repository URL (`https://huggingface.co/org/model`)",
        )?;
        let host_lower = host.to_ascii_lowercase();
        anyhow::ensure!(
            host_lower == "huggingface.co" || host_lower == "www.huggingface.co",
            "Only `huggingface.co` URLs are supported"
        );
        let parts: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
        if let Some(first) = parts.first().copied() {
            let first_lower = first.to_ascii_lowercase();
            if matches!(first_lower.as_str(), "datasets" | "spaces") {
                bail!("Dataset and Space URLs are not model repositories");
            }
            if matches!(
                first_lower.as_str(),
                "models"
                    | "docs"
                    | "tasks"
                    | "settings"
                    | "organizations"
                    | "posts"
                    | "papers"
                    | "collections"
            ) {
                bail!("Paste a specific Hugging Face model repository (`org/model`)");
            }
        }
        match parts.as_slice() {
            [org, model] => format!("{org}/{model}"),
            [org, model, kind, _rev] if kind.eq_ignore_ascii_case("tree") => {
                format!("{org}/{model}")
            }
            [_, _, kind, ..]
                if kind.eq_ignore_ascii_case("blob")
                    || kind.eq_ignore_ascii_case("resolve")
                    || kind.eq_ignore_ascii_case("raw") =>
            {
                bail!("Paste the model repository (`org/model`), not an individual file URL")
            }
            _ => bail!("Paste a Hugging Face model repository (`org/model`) or its main page URL"),
        }
    } else {
        trimmed.trim_matches('/').to_string()
    };

    anyhow::ensure!(
        valid_repo(&repo),
        "Invalid Hugging Face model repo ID `{repo}`"
    );
    Ok(repo)
}

pub fn resolve_hf_token() -> Option<String> {
    for var in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(token) = std::env::var(var) {
            let trimmed = token.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    let token_path = if let Some(p) = std::env::var_os("HF_TOKEN_PATH") {
        PathBuf::from(p)
    } else if let Some(home) = std::env::var_os("HF_HOME") {
        PathBuf::from(home).join("token")
    } else {
        crate::config::home_dir().join(".cache/huggingface/token")
    };
    let raw = fs::read_to_string(token_path).ok()?;
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

impl HfModelInfo {
    /// Verify that the repository looks compatible with `mlx-vlm` before downloading
    /// multi-gigabyte weights. Returns an optional advisory warning when valid.
    pub fn validate_mlx_repo(&self, repo: &str) -> Result<Option<String>> {
        if !self.siblings.is_empty() {
            let has_config = self.siblings.iter().any(|s| s.rfilename == "config.json");
            let has_gguf = self
                .siblings
                .iter()
                .any(|s| s.rfilename.to_ascii_lowercase().ends_with(".gguf"));
            let has_mlx_weights = self.siblings.iter().any(|s| {
                let f = s.rfilename.to_ascii_lowercase();
                f.ends_with(".safetensors") || f.ends_with(".npz")
            });

            if has_gguf && !has_mlx_weights {
                bail!(
                    "`{repo}` contains GGUF weights (for llama.cpp), which cannot run on the MLX runtime. Choose an MLX model (for example `mlx-community/...`)."
                );
            }
            if !has_config {
                bail!("`{repo}` is missing `config.json` and cannot be loaded by the MLX runtime.");
            }
            if !has_mlx_weights {
                bail!(
                    "`{repo}` does not contain `.safetensors` or `.npz` weights supported by MLX."
                );
            }
        }

        let is_mlx = self.library_name.as_deref() == Some("mlx")
            || self.tags.iter().any(|t| t.eq_ignore_ascii_case("mlx"))
            || repo.to_ascii_lowercase().contains("mlx");
        if !is_mlx && !self.siblings.is_empty() {
            return Ok(Some(format!(
                "Note: `{repo}` is not tagged as MLX; unquantized weights may require extra memory or fail if unsupported."
            )));
        }
        Ok(None)
    }
}

pub fn fetch_model_info(repo: &str) -> Result<HfModelInfo> {
    anyhow::ensure!(valid_repo(repo), "Invalid Hugging Face model repo ID");
    let url = format!("https://huggingface.co/api/models/{repo}");
    let mut req = ureq::get(&url)
        .set("User-Agent", "pi-local/0.1")
        .timeout(std::time::Duration::from_secs(30));
    if let Some(token) = resolve_hf_token() {
        req = req.set("Authorization", &format!("Bearer {token}"));
    }
    let resp = match req.call() {
        Ok(resp) => resp,
        Err(ureq::Error::Status(401, _)) => {
            bail!(
                "Authentication required for `{repo}` (HTTP 401). Run `hf auth login` or set HF_TOKEN."
            )
        }
        Err(ureq::Error::Status(403, _)) => {
            bail!(
                "Access denied for gated repository `{repo}` (HTTP 403). Accept its terms on Hugging Face and run `hf auth login` or set HF_TOKEN."
            )
        }
        Err(ureq::Error::Status(404, _)) => {
            bail!(
                "Repository `{repo}` was not found on Hugging Face (HTTP 404). Check the `org/model` name, or run `hf auth login` if it is private."
            )
        }
        Err(err) => {
            return Err(err)
                .with_context(|| format!("Failed to query Hugging Face API for {repo}"));
        }
    };
    let info: HfModelInfo = resp
        .into_json()
        .with_context(|| format!("Invalid JSON response from Hugging Face for {repo}"))?;
    Ok(info)
}

pub fn snapshot_download(
    python_bin: &Path,
    repo: &str,
    revision: &str,
    expected_bytes: u64,
    mut progress: Option<&mut DownloadTracker>,
) -> Result<PathBuf> {
    if !python_bin.exists() {
        bail!(
            "Managed Python runtime not found at {}. Run `pi-local init` first.",
            python_bin.display()
        );
    }

    let receipt =
        tempfile::NamedTempFile::new().context("Could not create download cache receipt")?;
    let mut cmd = Command::new(python_bin);
    cmd.arg("-c")
        .arg(concat!(
            include_str!("hf_cache_cleanup.py"),
            "\n",
            include_str!("hf_snapshot.py")
        ))
        .arg(repo)
        .arg(revision)
        .arg(expected_bytes.to_string())
        .arg(receipt.path())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    if std::env::var_os("HF_TOKEN").is_none()
        && let Some(token) = resolve_hf_token()
    {
        cmd.env("HF_TOKEN", token);
    }

    let mut controls = WorkerControl::new(progress.as_deref_mut())?;
    let mut child = cmd
        .spawn()
        .with_context(|| format!("Failed to execute {}", python_bin.display()))?;
    let stdout = child.stdout.take().expect("downloader stdout is piped");
    let (send, lines) = mpsc::sync_channel(32);
    let reader = thread::spawn(move || {
        for line in BufReader::new(stdout).split(b'\n') {
            if send.send(line).is_err() {
                break;
            }
        }
    });
    let stream_to_app = std::env::var("PI_LOCAL_DESKTOP_PROGRESS").as_deref() == Ok("1");
    let worker_pid = child.id();
    let mut xet_logs = None;
    let tick = Duration::from_millis(100);
    let result = (|| -> Result<PathBuf> {
        let mut path = None;
        let mut status = None;
        let mut eof = false;
        while status.is_none() || !eof {
            if status.is_none() {
                status = child.try_wait()?;
                if status.is_none() {
                    controls.tick(&mut child, progress.as_deref_mut());
                }
            }
            if eof {
                if status.is_none() {
                    thread::sleep(tick);
                }
                continue;
            }
            let line = match lines.recv_timeout(tick) {
                Ok(line) => line.context("Failed to read model download progress")?,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => {
                    eof = true;
                    continue;
                }
            };
            let line = String::from_utf8_lossy(&line);
            if let Some(json) = line.strip_prefix("PI_LOCAL_PROGRESS=")
                && let Ok(event) = serde_json::from_str::<Event>(json)
            {
                if let Some(tracker) = progress.as_deref_mut() {
                    tracker.report(event);
                }
                if stream_to_app {
                    eprintln!("{line}");
                }
            } else if let Some(dir) = line.strip_prefix("PI_LOCAL_XET_LOGS=") {
                xet_logs = Some(PathBuf::from(dir.trim_end_matches('\r')));
            } else if let Some(snapshot) = line.strip_prefix("PI_LOCAL_SNAPSHOT=") {
                path = Some(PathBuf::from(snapshot.trim_end_matches('\r')));
            }
        }
        let status = status.expect("downloader has exited");
        controls.finish(progress.as_deref_mut());
        anyhow::ensure!(!controls.cancelled(), "Download cancelled");
        anyhow::ensure!(
            status.success(),
            "Model download failed with exit status {status}"
        );
        path.context("Download completed but snapshot path was not returned")
    })();
    drop(lines);
    if result.is_err() {
        let _ = child.kill();
        let _ = child.wait();
    }
    let _ = reader.join();
    if let Some(dir) = xet_logs {
        remove_worker_logs(&dir, worker_pid);
    }
    if controls.cancelled() && receipt.as_file().metadata()?.len() > 0 {
        clean_cancelled_cache(python_bin, repo, revision, receipt.path())
            .context("Download cancelled, but cache cleanup failed")?;
    }
    result
}

/// hf_xet writes one `xet_<timestamp>_<pid>.log` per downloader process.
fn remove_worker_logs(dir: &Path, pid: u32) {
    if !dir.is_absolute() {
        return;
    }
    let suffix = format!("_{pid}.log");
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("xet_")
            && name.ends_with(&suffix)
            && entry.file_type().is_ok_and(|kind| kind.is_file())
        {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

fn clean_cancelled_cache(python: &Path, repo: &str, revision: &str, receipt: &Path) -> Result<()> {
    let status = Command::new(python)
        .arg("-c")
        .arg(concat!(
            include_str!("hf_cache_cleanup.py"),
            "\nimport sys\nclean_cache(*sys.argv[1:])\n"
        ))
        .arg(repo)
        .arg(revision)
        .arg(receipt)
        .status()
        .context("Could not start the cache cleanup")?;
    anyhow::ensure!(
        status.success(),
        "Cache cleanup failed with exit status {status}"
    );
    Ok(())
}

/// Inspect downloaded model config files to infer sensible defaults for
/// context window, vision support, and reasoning support.
pub fn inspect_snapshot(local_path: &Path, repo: &str) -> DetectedCapabilities {
    let cfg: Value = fs::read_to_string(local_path.join("config.json"))
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or(Value::Null);

    let detected_ctx = [
        cfg.get("max_position_embeddings"),
        cfg.pointer("/text_config/max_position_embeddings"),
        cfg.pointer("/language_config/max_position_embeddings"),
        cfg.pointer("/llm_config/max_position_embeddings"),
        cfg.get("n_ctx"),
        cfg.get("seq_length"),
        cfg.get("max_sequence_length"),
    ]
    .into_iter()
    .flatten()
    .find_map(Value::as_u64)
    .filter(|&n| n > 0);

    let context_window = detected_ctx
        .map(|n| n.clamp(1024, 32768) as u32)
        .unwrap_or(16384);

    let has_vision_key = [
        "vision_config",
        "visual",
        "vision_tower",
        "mm_vision_tower",
        "image_token_index",
        "image_token_id",
    ]
    .iter()
    .any(|k| cfg.get(*k).is_some_and(|v| !v.is_null()));

    let has_vision_arch = cfg
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter().filter_map(Value::as_str).any(|arch| {
                let a = arch.to_ascii_lowercase();
                [
                    "vl",
                    "vision",
                    "llava",
                    "pixtral",
                    "paligemma",
                    "idefics",
                    "internvl",
                    "molmo",
                    "qwen3_5",
                    "gemma3forconditionalgeneration",
                    "mllama",
                    "florence",
                    "minicpmv",
                    "smolvlm",
                ]
                .iter()
                .any(|needle| a.contains(needle))
            })
        });

    let has_image_processor = ["preprocessor_config.json", "processor_config.json"]
        .iter()
        .filter_map(|name| fs::read_to_string(local_path.join(name)).ok())
        .filter_map(|raw| serde_json::from_str::<Value>(&raw).ok())
        .any(|v| {
            v.get("image_processor_type").is_some_and(|x| !x.is_null())
                || v.get("image_mean").is_some_and(|x| !x.is_null())
        });

    let vision = has_vision_key || has_vision_arch || has_image_processor;

    let template_supports_thinking = ["chat_template.jinja", "tokenizer_config.json"]
        .iter()
        .map(|name| local_path.join(name))
        .filter(|p| fs::metadata(p).is_ok_and(|m| m.len() <= 2 * 1024 * 1024))
        .filter_map(|p| fs::read_to_string(p).ok())
        .any(|raw| {
            raw.contains("enable_thinking")
                || raw.contains("reasoning_effort")
                || raw.contains("<think>")
                || raw.contains("<|thought|>")
        });

    let name_lower = format!(
        "{} {}",
        repo.to_ascii_lowercase(),
        cfg.get("model_type").and_then(Value::as_str).unwrap_or("")
    );
    let name_hints_reasoning = [
        "r1",
        "qwq",
        "thinking",
        "reasoning",
        "inkling",
        "gpt-oss",
        "qwen3",
    ]
    .iter()
    .any(|kw| name_lower.contains(kw));

    let reasoning = template_supports_thinking || name_hints_reasoning;

    DetectedCapabilities {
        context_window,
        vision,
        reasoning,
    }
}

/// Compute the logical size of a model snapshot by walking its directory tree
/// and following symlinks (covering both classic `blobs/` and Xet caches),
/// deduplicating hardlinks/symlinks by `(dev, ino)`.
pub fn model_disk_bytes(model: &crate::config::ModelEntry) -> Option<u64> {
    if !model.local_path.is_dir() {
        return None;
    }
    let mut seen = HashSet::new();
    let mut total = 0u64;
    accumulate_dir_bytes(&model.local_path, 0, &mut seen, &mut total);
    Some(total)
}

fn accumulate_dir_bytes(dir: &Path, depth: u8, seen: &mut HashSet<(u64, u64)>, total: &mut u64) {
    if depth > 4 {
        return;
    }
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.is_file() {
            #[cfg(unix)]
            if !seen.insert((meta.dev(), meta.ino())) {
                continue;
            }
            *total = total.saturating_add(meta.len());
        } else if meta.is_dir() && entry.file_type().is_ok_and(|ft| !ft.is_symlink()) {
            accumulate_dir_bytes(&path, depth + 1, seen, total);
        }
    }
}

pub fn purge_revision(python: &Path, model: &crate::config::ModelEntry) -> Result<()> {
    let script = r#"
import sys
from pathlib import Path
from huggingface_hub import scan_cache_dir
repo_id, sha, snapshot = sys.argv[1:]
snapshot = Path(snapshot).resolve()
cache = scan_cache_dir(snapshot.parent.parent.parent)
for repo in cache.repos:
    if repo.repo_type != 'model' or repo.repo_id != repo_id:
        continue
    for revision in repo.revisions:
        if revision.commit_hash == sha and revision.snapshot_path.resolve() == snapshot:
            plan = cache.delete_revisions(sha)
            if plan.snapshots - {revision.snapshot_path} or plan.repos - {repo.repo_path}:
                sys.exit('Refusing to purge: revision matches more than one snapshot')
            print(f'Purge {repo_id}@{sha} ({plan.expected_freed_size_str} will be freed)? This cache may be shared. Type yes to confirm: ', end='', flush=True)
            if sys.stdin.readline().strip() == 'yes':
                plan.execute()
            else:
                print('Cache retained.')
            sys.exit(0)
sys.exit('Snapshot is not present in this Hugging Face cache')
"#;
    let status = Command::new(python)
        .arg("-c")
        .arg(script)
        .arg(&model.repo)
        .arg(&model.revision)
        .arg(&model.local_path)
        .status()?;
    anyhow::ensure!(
        status.success(),
        "Hugging Face cache cleanup failed ({status})"
    );
    Ok(())
}

/// Remove the exact repo cache directories, including blobs, revisions,
/// incomplete files, lock files, and shared-store blobs no other repo uses.
pub fn purge_model_cache<'a>(
    python: &Path,
    repo: &str,
    entries: impl IntoIterator<Item = &'a crate::config::ModelEntry>,
) -> Result<()> {
    anyhow::ensure!(valid_repo(repo), "Invalid Hugging Face model repo ID");
    let dirname = format!("models--{}", repo.replace('/', "--"));
    let mut targets = BTreeSet::new();
    for entry in entries {
        let snapshot = &entry.local_path;
        let snapshots = snapshot.parent().context("Missing snapshot directory")?;
        let target = snapshots.parent().context("Missing repo cache directory")?;
        anyhow::ensure!(
            snapshot.is_absolute()
                && snapshot
                    .file_name()
                    .is_some_and(|n| n == entry.revision.as_str())
                && snapshots.ends_with("snapshots")
                && target.file_name().is_some_and(|n| n == dirname.as_str()),
            "Unexpected Hugging Face snapshot path: {}",
            snapshot.display()
        );
        targets.insert(target.to_owned());
    }
    // A cancelled pull may not have registered a snapshot, and the current cache
    // can differ from the one used when a model was first registered.
    if python.is_file() || targets.is_empty() {
        let output = Command::new(python)
            .args(["-c", "import os, sys; from huggingface_hub.constants import HF_HUB_CACHE; sys.stdout.buffer.write(os.fsencode(os.path.abspath(HF_HUB_CACHE)))"])
            .stderr(Stdio::inherit())
            .output()
            .context("Could not locate the Hugging Face cache")?;
        anyhow::ensure!(
            output.status.success(),
            "Could not locate the Hugging Face cache"
        );
        use std::os::unix::ffi::OsStringExt;
        let root = PathBuf::from(std::ffi::OsString::from_vec(output.stdout));
        anyhow::ensure!(root.is_absolute(), "Invalid Hugging Face cache root");
        targets.insert(root.join(dirname));
    }

    // Validate all targets before deleting any. remove_dir_all does not follow
    // symlinks inside the repo cache (HF snapshots normally contain symlinks).
    let mut existing = Vec::new();
    for target in targets {
        match std::fs::symlink_metadata(&target) {
            Ok(metadata) => {
                anyhow::ensure!(
                    metadata.is_dir(),
                    "Cache is not a directory: {}",
                    target.display()
                );
                existing.push(target);
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => existing.push(target),
            Err(err) => {
                return Err(err).with_context(|| format!("Cannot read {}", target.display()));
            }
        }
    }
    for target in existing {
        // The same cache may be reached via two paths (e.g. /tmp and /private/tmp).
        let present = target.symlink_metadata().is_ok();
        if python.is_file() {
            // Also removes lock files and the shared-store blobs (huggingface_hub >= 2)
            // that only this repo referenced; a plain directory delete would orphan them.
            let cache = target.parent().context("Missing Hugging Face cache root")?;
            let status = Command::new(python)
                .arg("-c")
                .arg(concat!(
                    include_str!("hf_cache_cleanup.py"),
                    "\nimport sys\npurge_repo(*sys.argv[1:])\n"
                ))
                .arg(cache)
                .arg(repo)
                .status()
                .context("Could not start the cache cleanup")?;
            anyhow::ensure!(
                status.success(),
                "Cache cleanup failed for {} ({status})",
                target.display()
            );
        } else if present {
            match std::fs::remove_dir_all(&target) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue, // Same cache reached via another path.
                Err(err) => {
                    return Err(err).with_context(|| format!("Cannot remove {}", target.display()));
                }
            }
        }
        if present {
            println!("Cleared model cache: {}", target.display());
        }
    }
    Ok(())
}

pub fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if bytes as f64 >= GIB {
        format!("{:.2} GiB", bytes as f64 / GIB)
    } else if bytes as f64 >= MIB {
        format!("{:.1} MiB", bytes as f64 / MIB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{BackendKind, ModelEntry};

    #[test]
    fn removes_only_the_finished_workers_xet_log() -> Result<()> {
        let logs = tempfile::tempdir()?;
        let mine = logs.path().join("xet_20261207T172129836+0800_4242.log");
        let other = logs.path().join("xet_20261207T172129836+0800_14242.log");
        std::fs::write(&mine, "log")?;
        std::fs::write(&other, "log")?;
        remove_worker_logs(logs.path(), 4242);
        assert!(!mine.exists());
        assert!(other.exists());
        Ok(())
    }

    #[test]
    fn full_cleanup_removes_only_the_selected_repo() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        let repo = root.join("models--test--model");
        let other = root.join("models--test--other");
        std::fs::create_dir_all(&other)?;
        std::fs::write(other.join("keep"), "keep")?;
        std::fs::create_dir_all(repo.join("blobs"))?;
        std::fs::write(repo.join("blobs/weights.incomplete"), "partial")?;
        std::fs::create_dir_all(repo.join("snapshots/old"))?;
        std::fs::create_dir_all(repo.join("snapshots/new"))?;
        std::os::unix::fs::symlink(&other, repo.join("snapshots/new/link"))?;
        let model = ModelEntry {
            alias: "demo".into(),
            repo: "test/model".into(),
            revision: "new".into(),
            local_path: repo.join("snapshots/new"),
            backend: BackendKind::MlxVlm,
            context_window: 1024,
            max_tokens: 512,
            reasoning: false,
            vision: false,
            extra_args: Vec::new(),
        };
        let missing_python = root.join("missing-python");
        assert!(purge_model_cache(&missing_python, "test/other", [&model]).is_err());
        assert!(repo.is_dir());
        purge_model_cache(&missing_python, "test/model", [&model])?;
        assert!(!repo.exists());
        assert!(other.join("keep").is_file());
        Ok(())
    }

    #[test]
    fn normalizes_hf_urls_and_rejects_file_or_dataset_links() {
        assert_eq!(
            normalize_repo("mlx-community/Qwen2.5-Coder-7B-4bit").unwrap(),
            "mlx-community/Qwen2.5-Coder-7B-4bit"
        );
        assert_eq!(
            normalize_repo(
                "https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-4bit/tree/main?tab=files#top"
            )
            .unwrap(),
            "mlx-community/Qwen2.5-Coder-7B-4bit"
        );
        assert!(
            normalize_repo("https://huggingface.co/org/model/blob/main/model.safetensors").is_err()
        );
        assert!(normalize_repo("https://huggingface.co/datasets/org/data").is_err());
        assert!(normalize_repo("org/bad--name").is_err());
    }

    #[test]
    fn prechecks_gguf_and_detects_snapshot_capabilities() -> Result<()> {
        let gguf = HfModelInfo {
            sha: "abc".into(),
            used_storage: 100,
            tags: vec!["gguf".into()],
            library_name: Some("gguf".into()),
            siblings: vec![HfSibling {
                rfilename: "model-q4_k_m.gguf".into(),
            }],
        };
        assert!(gguf.validate_mlx_repo("org/model-gguf").is_err());

        let mlx = HfModelInfo {
            sha: "abc".into(),
            used_storage: 100,
            tags: vec!["mlx".into()],
            library_name: Some("mlx".into()),
            siblings: vec![
                HfSibling {
                    rfilename: "config.json".into(),
                },
                HfSibling {
                    rfilename: "model.safetensors".into(),
                },
            ],
        };
        assert_eq!(mlx.validate_mlx_repo("mlx-community/demo")?, None);

        let temp = tempfile::tempdir()?;
        std::fs::write(
            temp.path().join("config.json"),
            r#"{"max_position_embeddings": 131072, "architectures": ["Qwen2ForCausalLM"]}"#,
        )?;
        let text_caps = inspect_snapshot(temp.path(), "mlx-community/Qwen2.5-Coder-7B-4bit");
        assert_eq!(text_caps.context_window, 32768);
        assert!(!text_caps.vision);
        assert!(!text_caps.reasoning);

        std::fs::write(
            temp.path().join("config.json"),
            r#"{"text_config": {"max_position_embeddings": 8192}, "vision_config": {"hidden_size": 1024}}"#,
        )?;
        std::fs::write(
            temp.path().join("chat_template.jinja"),
            "{% if enable_thinking %}<think>{% endif %}",
        )?;
        let vlm_caps = inspect_snapshot(temp.path(), "mlx-community/Custom-Model");
        assert_eq!(vlm_caps.context_window, 8192);
        assert!(vlm_caps.vision);
        assert!(vlm_caps.reasoning);
        Ok(())
    }
}
