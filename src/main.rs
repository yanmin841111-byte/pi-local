mod config;
mod desktop;
mod download_control;
mod download_progress;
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
        /// Loopback port (defaults to the existing port, or 8765 for a new registry)
        #[arg(long)]
        port: Option<u16>,
        /// Use an existing Python venv instead of creating a new one
        #[arg(long)]
        venv: Option<PathBuf>,
    },
    /// Download and register an open-source model from Hugging Face
    Pull {
        /// Hugging Face repo ID or URL (e.g. lmstudio-community/Inkling-2-Mini-MLX-4bit)
        repo: String,
        /// Short alias used in pi-local commands
        #[arg(long)]
        alias: Option<String>,
        /// Context window size (auto-detected from config.json up to 32768 when omitted)
        #[arg(long)]
        context: Option<u32>,
        /// Maximum output tokens per reply (defaults to 4096, capped to context)
        #[arg(long)]
        max_tokens: Option<u32>,
        /// Force-enable reasoning effort support
        #[arg(long, conflicts_with = "no_reasoning")]
        reasoning: bool,
        /// Mark model as non-reasoning
        #[arg(long)]
        no_reasoning: bool,
        /// Force-enable image input support
        #[arg(long, conflicts_with = "no_vision")]
        vision: bool,
        /// Mark model as text-only (no image input)
        #[arg(long)]
        no_vision: bool,
        /// Bypass MLX repository prechecks
        #[arg(long)]
        allow_non_mlx: bool,
        /// Extra arguments passed to the backend server (repeatable)
        #[arg(long = "extra-arg", allow_hyphen_values = true)]
        extra_args: Vec<String>,
    },
    /// View or update context size, max tokens, vision, or reasoning for a model
    Config {
        /// Model alias to inspect or modify
        alias: String,
        /// Context window size (max KV cache tokens)
        #[arg(long)]
        context: Option<u32>,
        /// Maximum output tokens per reply
        #[arg(long)]
        max_tokens: Option<u32>,
        /// Enable or disable reasoning effort support (true/false)
        #[arg(long)]
        reasoning: Option<bool>,
        /// Enable or disable image input support (true/false)
        #[arg(long)]
        vision: Option<bool>,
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
        /// Upgrade only the managed runtime without checking model revisions
        #[arg(long, requires = "runtime", conflicts_with = "alias")]
        no_models: bool,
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
        /// Delete all cached revisions and partial downloads for this model repo
        #[arg(long, conflicts_with = "purge_cache")]
        purge_model_cache: bool,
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
    /// Machine-readable snapshot for the native macOS app
    #[command(hide = true)]
    DesktopState,
    /// Control the active download without taking the registry lock
    #[command(hide = true)]
    DesktopDownloadControl {
        #[arg(value_enum)]
        action: download_control::Action,
        socket: PathBuf,
    },
    /// Delete files left by a cancelled download for an unregistered model
    #[command(hide = true)]
    DesktopClearDownload { repo: String },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let read_only = match &cli.command {
        Commands::Ls
        | Commands::Status
        | Commands::Doctor
        | Commands::DesktopState
        | Commands::DesktopDownloadControl { .. } => true,
        Commands::Config {
            context,
            max_tokens,
            reasoning,
            vision,
            ..
        } => context.is_none() && max_tokens.is_none() && reasoning.is_none() && vision.is_none(),
        _ => false,
    };
    let can_overlap_download = matches!(
        &cli.command,
        Commands::Start { .. }
            | Commands::Stop
            | Commands::Run { .. }
            | Commands::Rm { .. }
            | Commands::DesktopClearDownload { .. }
    );
    let _model_lock = (!read_only && !can_overlap_download)
        .then(config::lock_model_changes)
        .transpose()?;
    // Pull/update hold the model lock across the transfer, but acquire the
    // registry lock only for setup and commits so server commands can run.
    let manages_state_lock = matches!(
        &cli.command,
        Commands::Pull { .. } | Commands::Update { .. }
    );
    let lock = (!read_only && !manages_state_lock)
        .then(config::lock_state)
        .transpose()?;
    match cli.command {
        Commands::Init { port, venv } => cmd_init(port, venv),
        Commands::Pull {
            repo,
            alias,
            context,
            max_tokens,
            reasoning,
            no_reasoning,
            vision,
            no_vision,
            allow_non_mlx,
            extra_args,
        } => {
            let reasoning_opt = if reasoning {
                Some(true)
            } else if no_reasoning {
                Some(false)
            } else {
                None
            };
            let vision_opt = if vision {
                Some(true)
            } else if no_vision {
                Some(false)
            } else {
                None
            };
            cmd_pull(
                &repo,
                alias,
                context,
                max_tokens,
                reasoning_opt,
                vision_opt,
                allow_non_mlx,
                extra_args,
            )
        }
        Commands::Config {
            alias,
            context,
            max_tokens,
            reasoning,
            vision,
        } => cmd_config(&alias, context, max_tokens, reasoning, vision),
        Commands::Ls => cmd_ls(),
        Commands::Update {
            alias,
            runtime,
            no_models,
        } => cmd_update(alias, runtime, no_models),
        Commands::Activate { alias } => cmd_activate(&alias, false),
        Commands::Rollback { alias } => cmd_activate(&alias, true),
        Commands::Rm {
            alias,
            purge_cache,
            purge_model_cache,
        } => cmd_rm(&alias, purge_cache, purge_model_cache),
        Commands::Start { alias } => cmd_start(&alias),
        Commands::Stop => cmd_stop(),
        Commands::Status => cmd_status(),
        Commands::Sync => cmd_sync(),
        Commands::Run { alias, pi_args } => cmd_run(&alias, pi_args, lock),
        Commands::Doctor => cmd_doctor(),
        Commands::DesktopState => desktop::print_state(),
        Commands::DesktopDownloadControl { action, socket } => {
            download_control::send(action, &socket)
        }
        Commands::DesktopClearDownload { repo } => cmd_clear_download(&repo),
    }
}

fn cmd_init(port: Option<u16>, venv: Option<PathBuf>) -> Result<()> {
    let mut reg = Registry::load()?;
    anyhow::ensure!(
        runtime::read_running_pid(&reg).is_none(),
        "Stop the running server before reconfiguring it"
    );
    if let Some(port) = port {
        anyhow::ensure!(port != 0, "Port must not be zero");
        reg.server.port = port;
    }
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

#[allow(clippy::too_many_arguments)]
fn cmd_pull(
    repo_input: &str,
    alias: Option<String>,
    context: Option<u32>,
    max_tokens: Option<u32>,
    reasoning: Option<bool>,
    vision: Option<bool>,
    allow_non_mlx: bool,
    extra_args: Vec<String>,
) -> Result<()> {
    let repo = hf::normalize_repo(repo_input)?;
    let state_lock = config::lock_state()?;
    let _repo_lock = config::lock_repo(&repo)?;
    let reg = Registry::load()?;
    let model_alias = alias.unwrap_or_else(|| default_alias_from_repo(&repo));
    anyhow::ensure!(
        runtime::valid_alias(&model_alias),
        "Alias must start with a letter or digit and contain only letters, digits, hyphens, or underscores"
    );
    anyhow::ensure!(
        reg.find_model(&model_alias).is_none(),
        "Alias `{model_alias}` is already registered; use `pi-local update {model_alias}` or choose `--alias <name>`"
    );
    if let Some(ctx) = context {
        anyhow::ensure!(ctx >= 512, "Context window must be at least 512 tokens");
    }
    if let Some(mt) = max_tokens {
        anyhow::ensure!(mt >= 1, "Max output tokens must be at least 1");
    }
    let mut progress = download_progress::DownloadTracker::start(&repo);
    runtime::ensure_venv(&reg)?;
    drop(state_lock);
    if let Some(progress) = &mut progress {
        progress.allow_server_actions();
    }

    println!("Querying Hugging Face for `{repo}`...");
    let info = hf::fetch_model_info(&repo)?;
    if !allow_non_mlx && let Some(warning) = info.validate_mlx_repo(&repo)? {
        eprintln!("{warning}");
    }
    let short_sha = &info.sha[..info.sha.len().min(8)];
    println!(
        "Found revision {short_sha} (storage: {})",
        hf::format_bytes(info.used_storage)
    );

    let local_path = hf::snapshot_download(
        &reg.python_bin(),
        &repo,
        &info.sha,
        info.used_storage,
        progress.as_mut(),
    )?;
    let detected = hf::inspect_snapshot(&local_path, &repo);
    let context_window = context.unwrap_or(detected.context_window);
    let resolved_max_tokens = match max_tokens {
        Some(mt) => {
            anyhow::ensure!(
                mt <= context_window,
                "Max output tokens ({mt}) cannot exceed context window ({context_window})"
            );
            mt
        }
        None => 4096.min(context_window),
    };
    let resolved_vision = vision.unwrap_or(detected.vision);
    let resolved_reasoning = reasoning.unwrap_or(detected.reasoning);

    let entry = ModelEntry {
        alias: model_alias.clone(),
        repo: repo.clone(),
        revision: info.sha,
        local_path,
        backend: BackendKind::MlxVlm,
        context_window,
        max_tokens: resolved_max_tokens,
        reasoning: resolved_reasoning,
        vision: resolved_vision,
        extra_args,
    };

    let _state_lock = config::wait_for_state()?;
    let mut reg = Registry::load()?;
    anyhow::ensure!(
        reg.find_model(&model_alias).is_none(),
        "Alias `{model_alias}` was registered while the model was downloading"
    );
    reg.upsert_model(entry);
    reg.save()?;
    let synced = pi_sync::sync_models_json(&reg)?;
    println!(
        "Registered `{model_alias}` (context={context_window}, max_tokens={resolved_max_tokens}, vision={resolved_vision}, reasoning={resolved_reasoning}) and synced {}",
        synced.display()
    );
    Ok(())
}

fn cmd_config(
    alias: &str,
    context: Option<u32>,
    max_tokens: Option<u32>,
    reasoning: Option<bool>,
    vision: Option<bool>,
) -> Result<()> {
    let mut reg = Registry::load()?;
    let existing = reg
        .find_model(alias)
        .cloned()
        .with_context(|| format!("Unknown model alias `{alias}`. Run `pi-local ls` to list."))?;

    if context.is_none() && max_tokens.is_none() && reasoning.is_none() && vision.is_none() {
        println!("Alias:      {}", existing.alias);
        println!("Repository: {}", existing.repo);
        println!("Revision:   {}", existing.revision);
        println!("Context:    {}", existing.context_window);
        println!("Max tokens: {}", existing.max_tokens);
        println!("Vision:     {}", existing.vision);
        println!("Reasoning:  {}", existing.reasoning);
        return Ok(());
    }

    let new_ctx = context.unwrap_or(existing.context_window);
    let new_max = max_tokens.unwrap_or_else(|| existing.max_tokens.min(new_ctx));
    anyhow::ensure!(new_ctx >= 512, "Context window must be at least 512 tokens");
    anyhow::ensure!(
        (1..=new_ctx).contains(&new_max),
        "Max output tokens ({new_max}) must be between 1 and context window ({new_ctx})"
    );

    let server_params_changed =
        new_ctx != existing.context_window || new_max != existing.max_tokens;
    let mut updated = existing;
    updated.context_window = new_ctx;
    updated.max_tokens = new_max;
    if let Some(r) = reasoning {
        updated.reasoning = r;
    }
    if let Some(v) = vision {
        updated.vision = v;
    }

    reg.upsert_model(updated.clone());
    if let Some(pending) = reg.pending.get_mut(alias) {
        pending.context_window = updated.context_window;
        pending.max_tokens = updated.max_tokens;
        pending.reasoning = updated.reasoning;
        pending.vision = updated.vision;
    }
    reg.save()?;
    let synced = pi_sync::sync_models_json(&reg)?;
    println!("Updated `{alias}` and synced {}", synced.display());
    if server_params_changed
        && reg.server.active_alias.as_deref() == Some(alias)
        && runtime::read_running_pid(&reg).is_some()
    {
        println!(
            "Run `pi-local stop` and then `pi-local start {alias}` to apply new server token limits."
        );
    }
    Ok(())
}

fn cmd_ls() -> Result<()> {
    let reg = Registry::load()?;
    if reg.models.is_empty() {
        println!("No models registered. Run `pi-local pull <hf-repo>` to add one.");
        return Ok(());
    }

    let is_running = runtime::read_running_pid(&reg).is_some();
    let active = reg.server.active_alias.as_deref();
    println!(
        "{:<24} {:<9} {:<8} {:<10} {:<8} {:<8} REPO",
        "ALIAS", "SHA", "CTX", "SIZE", "CAPS", "STATE"
    );
    for m in &reg.models {
        let short_sha = &m.revision[..m.revision.len().min(7)];
        let state = if is_running && active == Some(m.alias.as_str()) {
            "active"
        } else {
            "idle"
        };
        let size = hf::model_disk_bytes(m)
            .map(hf::format_bytes)
            .unwrap_or_else(|| "-".to_string());
        let caps = match (m.vision, m.reasoning) {
            (true, true) => "vis+rsn",
            (true, false) => "vision",
            (false, true) => "reason",
            (false, false) => "text",
        };
        println!(
            "{:<24} {:<9} {:<8} {:<10} {:<8} {:<8} {}",
            m.alias, short_sha, m.context_window, size, caps, state, m.repo
        );
        if let Some(pending) = reg.pending.get(&m.alias) {
            println!(
                "  Staged {} — pi-local activate {}",
                &pending.revision[..pending.revision.len().min(8)],
                m.alias
            );
        }
    }
    Ok(())
}

fn cmd_update(alias: Option<String>, upgrade_rt: bool, no_models: bool) -> Result<()> {
    let state_lock = config::lock_state()?;
    let reg = Registry::load()?;
    if upgrade_rt {
        anyhow::ensure!(
            runtime::read_running_pid(&reg).is_none(),
            "Stop the running server before upgrading its runtime"
        );
        runtime::upgrade_runtime(&reg)?;
        if no_models {
            println!("Managed MLX runtime is up to date.");
            return Ok(());
        }
    }

    drop(state_lock);
    let single_target = alias.is_some();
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

    let mut staged_count = 0usize;
    for target in &targets {
        let state_lock = config::wait_for_state()?;
        let current = Registry::load()?;
        let Some(existing) = current.find_model(target).cloned() else {
            if single_target {
                bail!("Unknown model alias `{target}`");
            }
            println!("Skipping removed model `{target}`.");
            continue;
        };
        let _repo_lock = config::lock_repo(&existing.repo)?;
        drop(state_lock);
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
            "  New revision {} -> {} ({}), downloading...",
            &existing.revision[..existing.revision.len().min(8)],
            &info.sha[..info.sha.len().min(8)],
            hf::format_bytes(info.used_storage)
        );
        let mut progress = download_progress::DownloadTracker::start(&existing.repo);
        if let Some(progress) = &mut progress {
            progress.allow_server_actions();
        }
        let new_path = hf::snapshot_download(
            &reg.python_bin(),
            &existing.repo,
            &info.sha,
            info.used_storage,
            progress.as_mut(),
        )?;
        let _state_lock = config::wait_for_state()?;
        let mut current = Registry::load()?;
        let mut updated = current
            .find_model(target)
            .filter(|entry| entry.repo == existing.repo && entry.revision == existing.revision)
            .cloned()
            .with_context(|| {
                format!("Model `{target}` changed while its update was downloading")
            })?;
        updated.revision = info.sha;
        updated.local_path = new_path;
        current.pending.insert(target.clone(), updated);
        current.save()?;
        staged_count += 1;
        println!("Staged `{target}`. Run `pi-local activate {target}` to test and switch.");
    }
    if staged_count == 0 {
        println!("All checked models are up to date.");
    }
    Ok(())
}

fn apply_revision_transition(
    reg: &mut Registry,
    alias: &str,
    current: ModelEntry,
    candidate: ModelEntry,
    rollback: bool,
) {
    reg.upsert_model(candidate);
    if rollback {
        reg.previous.remove(alias);
        reg.pending.entry(alias.to_owned()).or_insert(current);
    } else {
        reg.previous.insert(alias.to_owned(), current);
        reg.pending.remove(alias);
    }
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
        apply_revision_transition(&mut reg, alias, current, candidate.clone(), rollback);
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

fn cmd_clear_download(repo_input: &str) -> Result<()> {
    let repo = hf::normalize_repo(repo_input)?;
    let _repo_lock = config::lock_repo(&repo)?;
    let reg = Registry::load()?;
    anyhow::ensure!(
        !reg.models
            .iter()
            .chain(reg.pending.values())
            .chain(reg.previous.values())
            .any(|entry| entry.repo.eq_ignore_ascii_case(&repo)),
        "This repository is used by a registered model. Remove it from the model list to clear its cache."
    );
    hf::purge_model_cache(&reg.python_bin(), &repo, [])
}

fn cmd_rm(alias: &str, purge_cache: bool, full_cleanup: bool) -> Result<()> {
    let mut reg = Registry::load()?;
    let is_active = reg.server.active_alias.as_deref() == Some(alias);
    let removed = reg
        .find_model(alias)
        .cloned()
        .with_context(|| format!("Unknown model alias `{alias}`"))?;
    let _repo_lock = config::lock_repo(&removed.repo)?;
    if purge_cache {
        anyhow::ensure!(
            !reg.models
                .iter()
                .chain(reg.pending.values())
                .chain(reg.previous.values())
                .any(|m| m.alias != alias
                    && m.repo.eq_ignore_ascii_case(&removed.repo)
                    && m.revision.eq_ignore_ascii_case(&removed.revision)),
            "This revision is referenced by another alias; remove without --purge-cache"
        );
    }
    if full_cleanup {
        anyhow::ensure!(runtime::valid_alias(alias), "Invalid model alias");
        anyhow::ensure!(
            !reg.models
                .iter()
                .chain(reg.pending.values())
                .chain(reg.previous.values())
                .any(|entry| entry.alias != alias && entry.repo.eq_ignore_ascii_case(&removed.repo)),
            "Another alias uses this model repository. Unregister the other alias before clearing the cache."
        );
    }
    if is_active {
        runtime::stop_server(&reg)?;
    }
    if full_cleanup {
        hf::purge_model_cache(
            &reg.python_bin(),
            &removed.repo,
            std::iter::once(&removed)
                .chain(reg.pending.get(alias))
                .chain(reg.previous.get(alias))
                .filter(|entry| entry.repo == removed.repo),
        )?;
        let link = config::state_dir().join("models").join(alias);
        match std::fs::symlink_metadata(&link) {
            Ok(meta) if meta.file_type().is_symlink() => std::fs::remove_file(link)?,
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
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
    let active = pid.and(reg.server.active_alias.as_deref());
    println!("Endpoint: {}", reg.base_url());
    println!(
        "PID:      {}",
        pid.map(|p| p.to_string())
            .unwrap_or_else(|| "stopped".to_string())
    );
    println!("Active:   {}", active.unwrap_or("none"));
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

    let pi_bin = runtime::find_pi().unwrap_or_else(pi_binary_path);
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
    let py_status = if runtime::is_runtime_ready(&reg) {
        "ok (mlx-vlm installed)"
    } else if py.exists() {
        "INCOMPLETE (mlx-vlm missing) - run `pi-local init`"
    } else {
        "MISSING - run `pi-local init`"
    };
    println!("Python:     {} ({py_status})", py.display());
    match runtime::find_pi() {
        Some(pi_bin) => println!("Pi binary:  {} (ok)", pi_bin.display()),
        None => println!("Pi binary:  MISSING (install Pi from https://pi.dev)"),
    }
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
        if runtime::read_running_pid(&reg).is_some() && runtime::health_check(&reg).is_some() {
            format!("healthy at {}", reg.base_url())
        } else {
            "stopped".to_string()
        }
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_model(alias: &str, rev: &str) -> ModelEntry {
        ModelEntry {
            alias: alias.into(),
            repo: "mlx-community/demo".into(),
            revision: rev.into(),
            local_path: PathBuf::from(format!("/tmp/{rev}")),
            backend: BackendKind::MlxVlm,
            context_window: 16384,
            max_tokens: 4096,
            reasoning: false,
            vision: false,
            extra_args: Vec::new(),
        }
    }

    #[test]
    fn activate_and_rollback_do_not_ping_pong_previous() {
        let mut reg = Registry::default();
        let v1 = dummy_model("demo", "v1");
        let v2 = dummy_model("demo", "v2");
        reg.upsert_model(v1.clone());
        reg.pending.insert("demo".into(), v2.clone());

        apply_revision_transition(&mut reg, "demo", v1.clone(), v2.clone(), false);
        assert_eq!(reg.find_model("demo").unwrap().revision, "v2");
        assert_eq!(reg.previous.get("demo").unwrap().revision, "v1");
        assert!(!reg.pending.contains_key("demo"));

        apply_revision_transition(&mut reg, "demo", v2, v1, true);
        assert_eq!(reg.find_model("demo").unwrap().revision, "v1");
        assert!(!reg.previous.contains_key("demo"));
        assert_eq!(reg.pending.get("demo").unwrap().revision, "v2");
    }
}
