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

## macOS App（本機管理介面）

**Pi Local.app** is a native SwiftUI app for Apple Silicon Macs running macOS 13 or later. Use the globe menu in the toolbar to switch between **English** and **繁體中文** instantly. The app remembers your choice; diagnostic logs remain in their original language.

在 Finder 雙擊 **Pi Local.app** 即可使用。可從工具列的地球圖示切換**繁體中文／英文**，不需重新開啟 App；下次啟動會保留選擇。診斷紀錄維持原文。

- 首次使用：若尚未安裝 `uv`，App 會顯示官方安裝說明；回到 App 後可按「準備環境」。
- 按「下載模型…」，貼上 Hugging Face 模型網址（含 `/tree/main`）或輸入 MLX 模型名稱（`組織/模型`）。系統會預先檢查模型格式、自動從模型設定檔偵測 Context 長度與圖片／推理能力，並以寫入容量與總大小顯示下載進度。
- 下載進度固定在視窗頂端。App 或新版終端機發起的下載，皆可在進度條旁「暫停／繼續」或「取消」。暫停會保留目前的下載工作，不需重新發起；舊版終端機發起的下載只顯示進度。
- 下載期間可以瀏覽模型、複製指令、查看設定或執行診斷，也能控制伺服器並移除其他儲存庫的模型。不能移除正在下載或更新的儲存庫；新的下載和儲存設定仍須等目前下載完成。
- 「暫停」保留進度，可繼續同一筆下載。「取消」會清理本次未完成的檔案與空資料夾，保留原有模型和其他版本共用的快取。App 發起的下載可按 `Cmd+Q` 中斷並結束；結束 App 不會中斷獨立的終端機下載。
- 按「載入」切換模型，或一鍵複製 `pi-local run <alias>` 指令串接 Pi；亦可在「操作」選單調整模型設定、檢查更新、啟用新版、回復上一版本或移除模型（可選擇「移除並刪除快取檔案」或「只移除註冊、保留共用快取」），並在伺服器「更多」選單單獨更新 `mlx-vlm` 執行環境。
- 關閉 App 視窗不等於停止模型；要釋放記憶體，請按「停止伺服器」。

### 從原始碼打包

需要 Rust 與提供 macOS SDK 的 Xcode 或 Command Line Tools。建置一次後即可從 `dist/` 開啟 App；也可以把 App 拖到「應用程式」。App 內已包含 Rust 執行檔，使用者不需要安裝 Rust。

```bash
./macos/build-app.sh
open 'dist/Pi Local.app'
```

此建置採本機簽章（ad hoc）。若要提供其他 Mac 下載安裝，應另外做 Developer ID 簽章及 Apple 公證。

Run the desktop smoke tests with `bash macos/test-app.sh`.

## Commands

| Command | Description |
|---|---|
| `pi-local init [--port <port>] [--venv <path>]` | Initialize the registry and managed `uv` venv; keeps the configured port (8765 on first use) unless overridden |
| `pi-local pull <hf-repo-or-url> [--alias <name>]` | Precheck and download an MLX model from Hugging Face, auto-detect capabilities (`context`, `vision`, `reasoning`), and sync Pi's `models.json` |
| `pi-local config <alias> [--context <n>] [--max-tokens <n>] [--vision <bool>] [--reasoning <bool>]` | Inspect or update token limits and capabilities for a registered model without re-downloading |
| `pi-local ls` | List registered models, pinned SHAs, context sizes, disk usage, capabilities, and active state |
| `pi-local update [alias] [--runtime [--no-models]]` | Download and stage newer revisions without switching; `--runtime` upgrades `mlx-vlm` (requires server stopped) |
| `pi-local activate <alias>` | Load and test the staged revision with a streaming reply before updating Pi |
| `pi-local rollback <alias>` | Load and test the previous revision, then restore it in Pi |
| `pi-local rm <alias> [--purge-cache \| --purge-model-cache]` | Unregister a model; `--purge-cache` previews and confirms deletion of the registered revision; `--purge-model-cache` deletes the repo's cached revisions, partial downloads, lock files, and shared blobs no other cached model uses, unless another alias references the repo |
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
