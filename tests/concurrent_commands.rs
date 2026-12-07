use std::fs::{self, OpenOptions};
use std::process::{Command, Output};

#[test]
fn server_commands_are_not_blocked_by_model_changes_lock() -> anyhow::Result<()> {
    let home = tempfile::tempdir()?;
    let state_dir = home.path().join(".local/share/pi-local");
    fs::create_dir_all(&state_dir)?;
    let model_lock = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(state_dir.join("model-changes.lock"))?;
    model_lock.lock()?;
    let repo_lock = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(state_dir.join("repo-org--busy.lock"))?;
    repo_lock.lock()?;
    fs::write(
        state_dir.join("registry.toml"),
        r#"
[server]
host = "127.0.0.1"
port = 8765
api_key = "test"
provider_id = "test"
python_venv = "/nonexistent"

[[models]]
alias = "busy"
repo = "Org/Busy"
revision = "aaaaaaa"
local_path = "/nonexistent"
backend = "mlx-vlm"
context_window = 1024
max_tokens = 128
reasoning = false
vision = false

[[models]]
alias = "independent"
repo = "Org/Independent"
revision = "bbbbbbb"
local_path = "/nonexistent"
backend = "mlx-vlm"
context_window = 1024
max_tokens = 128
reasoning = false
vision = false
"#,
    )?;

    let run = |args: &[&str]| -> std::io::Result<Output> {
        Command::new(env!("CARGO_BIN_EXE_pi-local"))
            .env("HOME", home.path())
            .args(args)
            .output()
    };

    assert!(run(&["ls"])?.status.success());
    assert!(run(&["stop"])?.status.success());
    let missing = run(&["start", "not-registered"])?;
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("Unknown model alias"));
    let blocked = run(&["sync"])?;
    assert!(!blocked.status.success());
    assert!(String::from_utf8_lossy(&blocked.stderr).contains("operation is in progress"));
    let same_repo = run(&["rm", "busy"])?;
    assert!(!same_repo.status.success());
    assert!(String::from_utf8_lossy(&same_repo.stderr).contains("is busy"));
    let unrelated = run(&["rm", "independent"])?;
    assert!(unrelated.status.success(), "{:?}", unrelated);

    drop(repo_lock);
    assert!(run(&["rm", "busy"])?.status.success());
    drop(model_lock);
    Ok(())
}
