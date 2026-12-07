mod config;
mod hf;
mod pi_sync;
mod runtime;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use config::{
    BackendKind, ModelEntry, Registry, default_alias_from_repo, pi_binary_path,
    pi_models_json_path, registry_path,
};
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
    /// Download new revisions without changing the active version
    Update {
        /// Specific model alias to update (omit to check all)
        alias: Option<String>,
        /// Also upgrade the managed mlx-vlm Python runtime
        #[arg(long)]
        runtime: bool,
    },
    /// Test and activate a staged revision
    Activate { alias: String },
    /// Test and restore the previous revision
    Rollback { alias: String },
    /// Remove a registered model (and optionally purge its cached revision)
    Rm {
        /// Model alias to remove
        alias: String,
        /// Preview and confirm removal of this cached revision only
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
    let lock = if matches!(
        cli.command,
        Commands::Ls | Commands::Status | Commands::Doctor
    ) {
        None
    } else {
        Some(config::lock_state()?)
    };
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
        Commands::Activate { alias } => cmd_activate(&alias, false),
        Commands::Rollback { alias } => cmd_activate(&alias, true),
        Commands::Rm { alias, purge_cache } => cmd_rm(&alias, purge_cache),
        Commands::Start { alias } => cmd_start(&alias),
        Commands::Stop => cmd_stop(),
        Commands::Status => cmd_status(),
        Commands::Sync => cmd_sync(),
        Commands::Run { alias, pi_args } => cmd_run(&alias, pi_args, lock),
        Commands::Doctor => cmd_doctor(),
    }
}

fn cmd_init(port: u16, venv: Option<PathBuf>) -> Result<()> {
    let mut reg = Registry::load()?;
    anyhow::ensure!(
        runtime::read_running_pid(&reg).is_none(),
        "Stop the running server before reconfiguring it"
    );
    anyhow::ensure!(port != 0, "Port must not be zero");
    reg.server.port = port;
    if let Some(v) = venv {
        reg.server.python_venv = v;
    }
    reg.save()?;
    runtime::ensure_venv(&reg)?;
    println!(
        "Initialized pi-local registry at {}",
        registry_path().display()
    );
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
    let model_alias = alias.unwrap_or_else(|| default_alias_from_repo(repo));
    anyhow::ensure!(
        runtime::valid_alias(&model_alias),
        "Alias must contain only letters, digits, hyphens, or underscores"
    );
    anyhow::ensure!(
        reg.find_model(&model_alias).is_none(),
        "Alias `{model_alias}` is registered; use `update` or choose another alias"
    );
    runtime::ensure_venv(&reg)?;

    println!("Querying Hugging Face for `{repo}`...");
    let info = hf::fetch_model_info(repo)?;
    let short_sha = &info.sha[..info.sha.len().min(8)];
    println!(
        "Found revision {short_sha} (storage: {})",
        hf::format_bytes(info.used_storage)
    );

    let local_path = hf::snapshot_download(&reg.python_bin(), repo, &info.sha)?;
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
        "{:<24} {:<10} {:<9} {:<8} {:<8} REPO",
        "ALIAS", "BACKEND", "SHA", "CTX", "STATE"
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
        if let Some(pending) = reg.pending.get(&m.alias) {
            println!(
                "  Staged {} — pi-local activate {}",
                pending.revision, m.alias
            );
        }
    }
    Ok(())
}

fn cmd_update(alias: Option<String>, upgrade_rt: bool) -> Result<()> {
    let mut reg = Registry::load()?;
    if upgrade_rt {
        anyhow::ensure!(
            runtime::read_running_pid(&reg).is_none(),
            "Stop the running server before upgrading its runtime"
        );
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
        reg.pending.insert(target.clone(), updated);
        reg.save()?;
        println!("Staged `{target}`. Run `pi-local activate {target}` to test and switch.");
    }
    Ok(())
}

fn cmd_activate(alias: &str, rollback: bool) -> Result<()> {
    let mut reg = Registry::load()?;
    let original = reg.clone();
    let current = reg
        .find_model(alias)
        .cloned()
        .context("Unknown model alias")?;
    let candidates = if rollback {
        &reg.previous
    } else {
        &reg.pending
    };
    let candidate = candidates
        .get(alias)
        .cloned()
        .context("No revision available for this operation")?;
    let was_running = runtime::read_running_pid(&reg).is_some();
    let prior_active = reg
        .server
        .active_alias
        .as_deref()
        .and_then(|a| reg.find_model(a))
        .cloned();
    let result = (|| -> Result<()> {
        runtime::start_model(&mut reg, &candidate)?;
        runtime::smoke_test(&reg, &candidate)?;
        reg.upsert_model(candidate.clone());
        reg.previous.insert(alias.to_owned(), current);
        if !rollback {
            reg.pending.remove(alias);
        }
        reg.save()?;
        pi_sync::sync_models_json(&reg)?;
        Ok(())
    })();
    if let Err(err) = result {
        let mut restored = original;
        let recovery = (|| -> Result<()> {
            if was_running {
                let model = prior_active.context("Previous running model is unknown")?;
                runtime::start_model(&mut restored, &model)?;
            } else {
                runtime::stop_server(&restored)?;
                restored.server.active_alias = None;
            }
            restored.save()?;
            Ok(())
        })();
        if let Err(recovery_err) = recovery {
            bail!("Revision switch failed: {err:#}; recovery failed: {recovery_err:#}");
        }
        return Err(err).context("Revision switch failed; previous configuration restored");
    }
    println!("Active revision for `{alias}`: {}", candidate.revision);
    Ok(())
}

fn cmd_rm(alias: &str, purge_cache: bool) -> Result<()> {
    let mut reg = Registry::load()?;
    let is_active = reg.server.active_alias.as_deref() == Some(alias);
    let removed = reg
        .find_model(alias)
        .cloned()
        .with_context(|| format!("Unknown model alias `{alias}`"))?;
    if purge_cache {
        anyhow::ensure!(
            !reg.models
                .iter()
                .chain(reg.pending.values())
                .chain(reg.previous.values())
                .any(|m| m.alias != alias
                    && m.repo == removed.repo
                    && m.revision == removed.revision),
            "This revision is referenced by another alias; remove without --purge-cache"
        );
    }
    if is_active {
        runtime::stop_server(&reg)?;
    }
    reg.remove_model(alias);
    reg.pending.remove(alias);
    reg.previous.remove(alias);
    reg.save()?;
    let synced = pi_sync::sync_models_json(&reg)?;
    println!("Removed `{alias}` and synced {}", synced.display());
    if purge_cache {
        hf::purge_revision(&reg.python_bin(), &removed)?;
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
    reg.save()?;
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
        pid.map(|p| p.to_string())
            .unwrap_or_else(|| "stopped".to_string())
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

fn cmd_run(alias: &str, pi_args: Vec<String>, lock: Option<std::fs::File>) -> Result<()> {
    let mut reg = Registry::load()?;
    let model = reg
        .find_model(alias)
        .cloned()
        .with_context(|| format!("Unknown model alias `{alias}`. Run `pi-local ls` to list."))?;

    runtime::start_model(&mut reg, &model)?;
    reg.save()?;
    pi_sync::sync_models_json(&reg)?;
    drop(lock);

    let pi_bin = pi_binary_path();
    let err = Command::new(&pi_bin)
        .args([
            "--provider",
            &reg.server.provider_id,
            "--model",
            &model.alias,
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
        if py.exists() {
            "ok"
        } else {
            "MISSING - run `pi-local init`"
        }
    );
    let pi_bin = pi_binary_path();
    println!("Pi binary:  {}", pi_bin.display());
    let models_json = pi_models_json_path();
    println!(
        "Pi models:  {} ({})",
        models_json.display(),
        if models_json.exists() {
            "ok"
        } else {
            "not created yet"
        }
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
