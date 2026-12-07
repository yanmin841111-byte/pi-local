use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Debug, Deserialize)]
pub struct HfModelInfo {
    pub sha: String,
    #[serde(rename = "usedStorage", default)]
    pub used_storage: u64,
}

pub fn fetch_model_info(repo: &str) -> Result<HfModelInfo> {
    let url = format!("https://huggingface.co/api/models/{repo}");
    let mut req = ureq::get(&url).set("User-Agent", "pi-local/0.1");
    if let Ok(token) = std::env::var("HF_TOKEN") {
        if !token.trim().is_empty() {
            req = req.set("Authorization", &format!("Bearer {}", token.trim()));
        }
    }
    let resp = req
        .call()
        .with_context(|| format!("Failed to query Hugging Face API for {repo}"))?;
    let info: HfModelInfo = resp
        .into_json()
        .with_context(|| format!("Invalid JSON response from Hugging Face for {repo}"))?;
    Ok(info)
}

pub fn snapshot_download(python_bin: &Path, repo: &str, revision: &str) -> Result<PathBuf> {
    if !python_bin.exists() {
        bail!(
            "Managed Python runtime not found at {}. Run `pi-local init` first.",
            python_bin.display()
        );
    }

    let script = r#"
import sys
from huggingface_hub import snapshot_download
repo, rev = sys.argv[1], sys.argv[2]
path = snapshot_download(repo, revision=rev, max_workers=4)
print("PI_LOCAL_SNAPSHOT=" + path, flush=True)
"#;

    let output = Command::new(python_bin)
        .arg("-c")
        .arg(script)
        .arg(repo)
        .arg(revision)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .output()
        .with_context(|| format!("Failed to execute {}", python_bin.display()))?;

    if !output.status.success() {
        bail!("Model download failed with exit status {}", output.status);
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines().rev() {
        if let Some(path) = line.strip_prefix("PI_LOCAL_SNAPSHOT=") {
            return Ok(PathBuf::from(path.trim()));
        }
    }
    bail!("Download completed but snapshot path was not returned")
}

pub fn hf_cache_repo_dir(repo: &str) -> PathBuf {
    let encoded = format!("models--{}", repo.replace('/', "--"));
    crate::config::home_dir()
        .join(".cache/huggingface/hub")
        .join(encoded)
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
