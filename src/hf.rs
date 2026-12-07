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
    if !(1..=2).contains(&repo.split('/').count())
        || !repo.split('/').all(|part| {
            !part.is_empty()
                && part != "."
                && part != ".."
                && part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        })
    {
        bail!("Invalid Hugging Face model repo ID");
    }
    let url = format!("https://huggingface.co/api/models/{repo}");
    let mut req = ureq::get(&url)
        .set("User-Agent", "pi-local/0.1")
        .timeout(std::time::Duration::from_secs(30));
    if let Ok(token) = std::env::var("HF_TOKEN")
        && !token.trim().is_empty()
    {
        req = req.set("Authorization", &format!("Bearer {}", token.trim()));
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
