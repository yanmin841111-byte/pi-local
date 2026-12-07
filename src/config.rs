use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum BackendKind {
    MlxVlm,
    MlxLm,
    LlamaCpp,
}

impl std::fmt::Display for BackendKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BackendKind::MlxVlm => write!(f, "mlx-vlm"),
            BackendKind::MlxLm => write!(f, "mlx-lm"),
            BackendKind::LlamaCpp => write!(f, "llama-cpp"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    pub alias: String,
    pub repo: String,
    pub revision: String,
    pub local_path: PathBuf,
    pub backend: BackendKind,
    pub context_window: u32,
    pub max_tokens: u32,
    pub reasoning: bool,
    pub vision: bool,
    #[serde(default)]
    pub extra_args: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub api_key: String,
    pub provider_id: String,
    pub active_alias: Option<String>,
    pub python_venv: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Registry {
    pub server: ServerConfig,
    #[serde(default)]
    pub models: Vec<ModelEntry>,
    #[serde(default)]
    pub pending: std::collections::BTreeMap<String, ModelEntry>,
    #[serde(default)]
    pub previous: std::collections::BTreeMap<String, ModelEntry>,
}

impl Default for Registry {
    fn default() -> Self {
        let default_venv = state_dir().join("venv");
        Self {
            server: ServerConfig {
                host: "127.0.0.1".to_string(),
                port: 8765,
                api_key: "pi-local-key".to_string(),
                provider_id: "pi-local".to_string(),
                active_alias: None,
                python_venv: default_venv,
            },
            models: Vec::new(),
            pending: Default::default(),
            previous: Default::default(),
        }
    }
}

pub fn home_dir() -> PathBuf {
    dirs::home_dir().unwrap_or_else(|| PathBuf::from("."))
}

pub fn state_dir() -> PathBuf {
    home_dir().join(".local/share/pi-local")
}

pub fn registry_path() -> PathBuf {
    state_dir().join("registry.toml")
}

pub fn pid_path() -> PathBuf {
    state_dir().join("server.pid")
}

pub fn log_path() -> PathBuf {
    state_dir().join("server.log")
}

pub fn pi_models_json_path() -> PathBuf {
    home_dir().join(".pi/agent/models.json")
}

pub fn pi_binary_path() -> PathBuf {
    let default = home_dir().join(".pi/agent/bin/pi");
    if default.exists() {
        default
    } else {
        PathBuf::from("pi")
    }
}

impl Registry {
    pub fn load() -> Result<Self> {
        let path = registry_path();
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        let reg: Self =
            toml::from_str(&raw).with_context(|| format!("Failed to parse {}", path.display()))?;
        Ok(reg)
    }

    pub fn save(&self) -> Result<()> {
        let dir = state_dir();
        fs::create_dir_all(&dir).with_context(|| format!("Failed to create {}", dir.display()))?;
        let path = registry_path();
        let raw = toml::to_string_pretty(self).context("Failed to serialize registry")?;
        atomic_write(&path, raw.as_bytes())?;
        Ok(())
    }

    pub fn find_model(&self, alias: &str) -> Option<&ModelEntry> {
        self.models.iter().find(|m| m.alias == alias)
    }

    pub fn upsert_model(&mut self, entry: ModelEntry) {
        if let Some(existing) = self.models.iter_mut().find(|m| m.alias == entry.alias) {
            *existing = entry;
        } else {
            self.models.push(entry);
        }
    }

    pub fn remove_model(&mut self, alias: &str) -> Option<ModelEntry> {
        let idx = self.models.iter().position(|m| m.alias == alias)?;
        if self.server.active_alias.as_deref() == Some(alias) {
            self.server.active_alias = None;
        }
        Some(self.models.remove(idx))
    }

    pub fn python_bin(&self) -> PathBuf {
        self.server.python_venv.join("bin/python")
    }

    pub fn base_url(&self) -> String {
        format!("http://{}:{}/v1", self.server.host, self.server.port)
    }

    pub fn health_url(&self) -> String {
        format!("http://{}:{}/health", self.server.host, self.server.port)
    }
}

pub fn default_alias_from_repo(repo: &str) -> String {
    repo.rsplit('/')
        .next()
        .unwrap_or(repo)
        .to_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect()
}

fn open_lock(name: &str) -> Result<fs::File> {
    let root = state_dir();
    fs::create_dir_all(&root)?;
    Ok(fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(root.join(name))?)
}

pub fn lock_state() -> Result<fs::File> {
    let lock = open_lock("operation.lock")?;
    lock.try_lock()
        .context("Another pi-local operation is in progress")?;
    Ok(lock)
}

/// Wait to register a completed download if a server command is still running.
pub fn wait_for_state() -> Result<fs::File> {
    let lock = open_lock("operation.lock")?;
    lock.lock().context("Could not lock the model registry")?;
    Ok(lock)
}

/// Serialize model/config/cache changes without blocking server controls while
/// a download is transferring files outside of the registry lock.
pub fn lock_model_changes() -> Result<fs::File> {
    let lock = open_lock("model-changes.lock")?;
    lock.try_lock()
        .context("Another pi-local operation is in progress (model or runtime change)")?;
    Ok(lock)
}

/// Hold across network I/O or cache deletion for a single repository. Ignore
/// case because differently capitalized names can share a cache on macOS.
pub fn lock_repo(repo: &str) -> Result<fs::File> {
    anyhow::ensure!(
        crate::hf::valid_repo(repo),
        "Invalid Hugging Face model repository"
    );
    let key = repo.to_ascii_lowercase().replace('/', "--");
    let lock = open_lock(&format!("repo-{key}.lock"))?;
    lock.try_lock()
        .with_context(|| format!("Model repository `{repo}` is busy with another operation"))?;
    Ok(lock)
}

pub fn atomic_write(path: &Path, data: &[u8]) -> Result<()> {
    use std::io::Write;
    let parent = path.parent().context("Missing parent directory")?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    temp.write_all(data)?;
    temp.as_file().sync_all()?;
    temp.persist(path)
        .with_context(|| format!("Failed to replace {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alias_derivation_works() {
        assert_eq!(
            default_alias_from_repo("lmstudio-community/Inkling-2-Mini-MLX-4bit"),
            "inkling-2-mini-mlx-4bit"
        );
        assert_eq!(
            default_alias_from_repo("mlx-community/Qwen2.5-Coder-7B.4bit"),
            "qwen2-5-coder-7b-4bit"
        );
    }
}
