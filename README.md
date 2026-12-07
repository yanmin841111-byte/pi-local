# pi-local

A lightweight Rust control plane for managing local open-source models (MLX / llama.cpp) for the [Pi](https://pi.dev) coding agent.

Instead of running a heavyweight model manager GUI or rebuilding an inference engine, `pi-local` sits cleanly between **Pi** and local inference servers (`mlx-vlm`, and soon `mlx-lm` / `llama.cpp`):

- **Pull & update models** directly from Hugging Face Hub with pinned commit SHAs
- **Single-active-model lifecycle** — switching models stops the previous server to protect unified memory on Apple Silicon
- **Automatic Pi sync** — keeps `~/.pi/agent/models.json` up to date without touching your other providers
- **Runtime maintenance** — upgrade `mlx-vlm` and check health with a single command

## Requirements

- macOS on Apple Silicon (for MLX backends)
- [Rust](https://rustup.rs/) (`cargo`)
- [uv](https://docs.astral.sh/uv/) (manages the isolated Python/MLX runtime)
- [Pi coding agent](https://pi.dev)

## Install

```bash
cargo install --path .
```

## Quick Start

```bash
# 1. Initialize registry and managed MLX runtime
pi-local init

# 2. Download and register a Hugging Face MLX model (also syncs ~/.pi/agent/models.json)
pi-local pull lmstudio-community/Inkling-2-Mini-MLX-4bit --alias inkling

# 3. Start the model and launch Pi directly
pi-local run inkling
```

## Commands

| Command | Description |
|---|---|
| `pi-local init [--port 8765] [--venv <path>]` | Initialize `~/.local/share/pi-local/registry.toml` and managed `uv` venv |
| `pi-local pull <hf-repo> [--alias <name>]` | Download a model from Hugging Face, register it, and sync Pi's `models.json` |
| `pi-local ls` | List registered models, pinned SHAs, context sizes, and active state |
| `pi-local update [alias] [--runtime]` | Download and stage newer revisions without switching; `--runtime` requires the server to be stopped |
| `pi-local activate <alias>` | Load and test the staged revision with a streaming reply before updating Pi |
| `pi-local rollback <alias>` | Load and test the previous revision, then restore it in Pi |
| `pi-local rm <alias> [--purge-cache]` | Unregister a model; with `--purge-cache`, preview and confirm deleting the registered revision from the shared Hugging Face cache |
| `pi-local start <alias>` | Load a model on `127.0.0.1` (stops any previously loaded model first) |
| `pi-local stop` | Stop the local server and release memory |
| `pi-local status` | Print endpoint, PID, active model, and `/health` response |
| `pi-local sync` | Sync registered models into `~/.pi/agent/models.json` |
| `pi-local run <alias> [-- <pi-args>...]` | Ensure the model is loaded and exec `pi` pointed at it |
| `pi-local doctor` | Check `uv`, Python runtime, Pi binary, config, and server health |

Pi uses your short alias as the model ID (e.g. `inkling`). The local backend resolves the alias to a pinned snapshot, so changing revisions doesn't change the ID. After upgrading from a path-based configuration, run `pi-local run <alias>` and reopen `/model`.

## Roadmap

- [ ] Built-in HTTP reverse proxy (`axum`) for lazy-loading, auto-switching, and idle unload timeout
- [ ] `mlx-lm` and `llama.cpp` backend drivers
- [ ] Automated smoke test (`pi-local test <alias>`) verifying streaming + tool calling

## License

MIT
