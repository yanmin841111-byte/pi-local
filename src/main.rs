mod config;
mod hf;
mod pi_sync;
mod runtime;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use config::{
    BackendKind, ModelEntry, Registry, default_alias_from_repo, dir_size_bytes, pi_binary_path,
    pi_models_json_path, registry_path,
};
use std::fs;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::Command;

#[derive(Parser)]
#[command(
    name = "pi-local",
    version,
    about = "Lightweight Rust control plane for local open-source models (MLX / llama.cpp) with the Pi coding agent"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Initialize registry and managed Python/MLX runtime
    Init {
        /// Loopback port for the local model server
        #[arg(long, default_value_t = 8765)]
        port: u16,
        /// Use an existing Python venv instead of creating a new one
        #[arg(long)]
        venv: Option<PathBuf>,
    },
    /// Download and register an open-source model from Hugging Face
    Pull {
        /// Hugging Face repo ID (e.g. lmstudio-community/Inkling-2-Mini-MLX-4bit)
        repo: String,
        /// Short alias used in pi-local commands
        #[arg(long)]
        alias: Option<String>,
        /// Context window size (max KV cache tokens)
        #[arg(long, default_value_t = 16384)]
        context: u32,
        /// Maximum output tokens per reply
        #[arg(long, default_value_t = 4096)]
        max_tokens: u32,
        /// Mark model as non-reasoning
        #[arg(long)]
        no_reasoning: bool,
        /// Mark model as text-only (no image input)
        #[arg(long)]
        no_vision: bool,
        /// Extra arguments passed to the backend server (repeatable)
        #[arg(long = "extra-arg", allow_hyphen_values = true)]
        extra_args: Vec<String>,
    },
    /// List registered local models
    Ls,
    /// Check Hugging Face for newer model revisions and update
    Update {
        /// Specific model alias to update (omit to check all)
        alias: Option<String>,
        /// Also upgrade the managed mlx-vlm Python runtime
        #[arg(long)]
        runtime: bool,
    },
    /// Remove a registered model (and optionally delete its HF cache)
    Rm {
        /// Model alias to remove
        alias: String,
        /// Delete downloaded model files from ~/.cache/huggingface/hub
        #[arg(long)]
        purge_cache: bool,
    },
    /// Start the local server with a specific model (stops any previous model first)
    Start {
        /// Model alias to load
        alias: String,
    },
    /// Stop the local model server and release memory
    Stop,
    /// Show local server health and active model status
    Status,
    /// Sync registered models into ~/.pi/agent/models.json
    Sync,
    /// Ensure a model is loaded and launch Pi connected to it
    Run {
        /// Model alias to use
        alias: String,
        /// Extra arguments forwarded to `pi`
        #[arg(last = true)]
        pi_args: Vec<String>,
    },
    /// Verify uv, managed MLX runtime, Pi config, and server health
    Doctor,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Init { port, venv } => cmd_init(port, venv),
        Commands::Pull {
            repo,
            alias,
            context,
            max_tokens,
            no_reasoning,
            no_vision,
            extra_args,
        } => cmd_pull(
            &repo,
            alias,
            context,
            max_tokens,
            !no_reasoning,
            !no_vision,
            extra_args,
        ),
        Commands::Ls => cmd_ls(),
        Commands::Update { alias, runtime } => cmd_update(alias, runtime),
        Commands::Rm { alias, purge_cache } => cmd_rm(&alias, purge_cache),
        Commands::Start { alias } => cmd_start(&alias),
        Commands::Stop => cmd_stop(),
        Commands::Status => cmd_status(),
        Commands::Sync => cmd_sync(),
        Commands::Run { alias, pi_args } => cmd_run(&alias, pi_args),
        Commands::Doctor => cmd_doctor(),
    }
}

fn cmd_init(port: u16, venv: Option<PathBuf>) -> Result<()> {
    let mut reg = Registry::load()?;
    reg.server.port = port;
    if let Some(v) = venv {
        reg.server.python_venv = v;
    }
    reg.save()?;
    runtime::ensure_venv(&reg)?;
    println!("Initialized pi-local registry at {}", registry_path().display());
    println!("Managed Python: {}", reg.python_bin().display());
    Ok(())
}

fn cmd_pull(
    repo: &str,
    alias: Option<String>,
    context: u32,
    max_tokens: u32,
    reasoning: bool,
    vision: bool,
    extra_args: Vec<String>,
) -> Result<()> {
    let mut reg = Registry::load()?;
    runtime::ensure_venv(&reg)?;

    println!("Querying Hugging Face for `{repo}`...");
    let info = hf::fetch_model_info(repo)?;
    let short_sha = &info.sha[..info.sha.len().min(8)];
    println!(
        "Found revision {short_sha} (storage: {})",
        hf::format_bytes(info.used_storage)
    );

    let local_path = hf::snapshot_download(&reg.python_bin(), repo, &info.sha)?;
    let model_alias = alias.unwrap_or_else(|| default_alias_from_repo(repo));

    let entry = ModelEntry {
        alias: model_alias.clone(),
        repo: repo.to_string(),
        revision: info.sha,
        local_path,
        backend: BackendKind::MlxVlm,
        context_window: context,
        max_tokens,
        reasoning,
        vision,
        extra_args,
    };

    reg.upsert_model(entry);
    reg.save()?;
    let synced = pi_sync::sync_models_json(&reg)?;
    println!("Registered `{model_alias}` and synced {}", synced.display());
    Ok(())
}

fn cmd_ls() -> Result<()> {
    let reg = Registry::load()?;
    if reg.models.is_empty() {
        println!("No models registered. Run `pi-local pull <hf-repo>` to add one.");
        return Ok(());
    }

    let active = reg.server.active_alias.as_deref();
    println!(
        "{:<24} {:<10} {:<9} {:<8} {:<8} {}",
        "ALIAS", "BACKEND", "SHA", "CTX", "STATE", "REPO"
    );
    for m in &reg.models {
        let short_sha = &m.revision[..m.revision.len().min(7)];
        let state = if active == Some(m.alias.as_str()) && runtime::read_running_pid(&reg).is_some()
        {
            "active"
        } else {
            "idle"
        };
        println!(
            "{:<24} {:<10} {:<9} {:<8} {:<8} {}",
            m.alias, m.backend, short_sha, m.context_window, state, m.repo
        );
    }
    Ok(())
}

fn cmd_update(alias: Option<String>, upgrade_rt: bool) -> Result<()> {
    let mut reg = Registry::load()?;
    if upgrade_rt {
        runtime::upgrade_runtime(&reg)?;
    }

    let targets: Vec<String> = match alias {
        Some(a) => vec![a],
        None => reg.models.iter().map(|m| m.alias.clone()).collect(),
    };

    if targets.is_empty() {
        if !upgrade_rt {
            println!("No models registered to update.");
        }
        return Ok(());
    }

    let mut updated_any = false;
    for target in targets {
        let Some(existing) = reg.find_model(&target).cloned() else {
            bail!("Unknown model alias `{target}`");
        };
        println!("Checking `{}` ({})...", existing.alias, existing.repo);
        let info = hf::fetch_model_info(&existing.repo)?;
        if info.sha == existing.revision {
            println!(
                "  Up to date ({})",
                &existing.revision[..existing.revision.len().min(8)]
            );
            continue;
        }
        println!(
            "  New revision {} -> {}, downloading...",
            &existing.revision[..existing.revision.len().min(8)],
            &info.sha[..info.sha.len().min(8)]
        );
        let new_path = hf::snapshot_download(&reg.python_bin(), &existing.repo, &info.sha)?;
        let mut updated = existing;
        updated.revision = info.sha;
        updated.local_path = new_path;
        reg.upsert_model(updated);
        updated_any = true;
    }

    if updated_any {
        reg.save()?;
        let synced = pi_sync::sync_models_json(&reg)?;
        println!("Updated registry and synced {}", synced.display());
    }
    Ok(())
}

fn cmd_rm(alias: &str, purge_cache: bool) -> Result<()> {
    let mut reg = Registry::load()?;
    let is_active = reg.server.active_alias.as_deref() == Some(alias);
    let Some(removed) = reg.remove_model(alias) else {
        bail!("Unknown model alias `{alias}`");
    };

    if is_active {
        let _ = runtime::stop_server(&reg);
    }
    reg.save()?;
    let synced = pi_sync::sync_models_json(&reg)?;
    println!("Removed `{alias}` and synced {}", synced.display());

    if purge_cache {
        let cache_dir = hf::hf_cache_repo_dir(&removed.repo);
        if cache_dir.exists() {
            let size = dir_size_bytes(&cache_dir);
            fs::remove_dir_all(&cache_dir)
                .with_context(|| format!("Failed to delete {}", cache_dir.display()))?;
            println!(
                "Purged cache {} ({})",
                cache_dir.display(),
                hf::format_bytes(size)
            );
        }
    }
    Ok(())
}

fn cmd_start(alias: &str) -> Result<()> {
    let mut reg = Registry::load()?;
    let model = reg
        .find_model(alias)
        .cloned()
        .with_context(|| format!("Unknown model alias `{alias}`. Run `pi-local ls` to list."))?;
    runtime::start_model(&mut reg, &model)?;
    println!("`{}` is ready at {}", model.alias, reg.base_url());
    Ok(())
}

fn cmd_stop() -> Result<()> {
    let mut reg = Registry::load()?;
    if runtime::stop_server(&reg)? {
        reg.server.active_alias = None;
        reg.save()?;
        println!("Stopped local model server; memory released.");
    } else {
        println!("Local model server is not running.");
    }
    Ok(())
}

fn cmd_status() -> Result<()> {
    let reg = Registry::load()?;
    let pid = runtime::read_running_pid(&reg);
    println!("Endpoint: {}", reg.base_url());
    println!(
        "PID:      {}",
        pid.map(|p| p.to_string()).unwrap_or_else(|| "stopped".to_string())
    );
    println!(
        "Active:   {}",
        reg.server.active_alias.as_deref().unwrap_or("none")
    );
    if let Some(health) = runtime::health_check(&reg) {
        println!("Health:\n{}", serde_json::to_string_pretty(&health)?);
    } else {
        println!("Health:   unreachable");
    }
    Ok(())
}

fn cmd_sync() -> Result<()> {
    let reg = Registry::load()?;
    let path = pi_sync::sync_models_json(&reg)?;
    println!("Synced {} model(s) to {}", reg.models.len(), path.display());
    Ok(())
}

fn cmd_run(alias: &str, pi_args: Vec<String>) -> Result<()> {
    let mut reg = Registry::load()?;
    let model = reg
        .find_model(alias)
        .cloned()
        .with_context(|| format!("Unknown model alias `{alias}`. Run `pi-local ls` to list."))?;

    runtime::start_model(&mut reg, &model)?;
    pi_sync::sync_models_json(&reg)?;

    let pi_bin = pi_binary_path();
    let err = Command::new(&pi_bin)
        .args([
            "--provider",
            &reg.server.provider_id,
            "--model",
            &model.local_path.to_string_lossy(),
        ])
        .args(pi_args)
        .exec();
    Err(err).with_context(|| format!("Failed to exec {}", pi_bin.display()))
}

fn cmd_doctor() -> Result<()> {
    let reg = Registry::load()?;
    println!("Registry:   {}", registry_path().display());
    println!(
        "uv:         {}",
        runtime::find_uv().unwrap_or_else(|| "MISSING".to_string())
    );
    let py = reg.python_bin();
    println!(
        "Python:     {} ({})",
        py.display(),
        if py.exists() { "ok" } else { "MISSING - run `pi-local init`" }
    );
    let pi_bin = pi_binary_path();
    println!("Pi binary:  {}", pi_bin.display());
    let models_json = pi_models_json_path();
    println!(
        "Pi models:  {} ({})",
        models_json.display(),
        if models_json.exists() { "ok" } else { "not created yet" }
    );
    println!("Models:     {} registered", reg.models.len());
    println!(
        "Server:     {}",
        if runtime::health_check(&reg).is_some() {
            format!("healthy at {}", reg.base_url())
        } else {
            "stopped".to_string()
        }
    );
    Ok(())
}
