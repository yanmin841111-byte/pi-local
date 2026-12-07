use crate::{config::Registry, download_progress, hf, runtime};
use anyhow::Result;
use serde_json::json;

pub fn print_state() -> Result<()> {
    let reg = Registry::load()?;
    let pid = runtime::read_running_pid(&reg);
    let mut state = state_json(
        &reg,
        pid,
        runtime::is_runtime_ready(&reg),
        runtime::find_uv().is_some(),
        runtime::find_pi().is_some(),
    );
    state["download"] = json!(download_progress::active_download());
    println!("{state}");
    Ok(())
}

fn state_json(
    reg: &Registry,
    pid: Option<u32>,
    has_python: bool,
    has_uv: bool,
    has_pi: bool,
) -> serde_json::Value {
    let models: Vec<_> = reg
        .models
        .iter()
        .map(|model| {
            json!({
                "alias": model.alias,
                "repo": model.repo,
                "revision": model.revision.chars().take(8).collect::<String>(),
                "has_update": reg.pending.contains_key(&model.alias),
                "can_rollback": reg.previous.contains_key(&model.alias),
                "context_window": model.context_window,
                "max_tokens": model.max_tokens,
                "vision": model.vision,
                "reasoning": model.reasoning,
                "size_bytes": hf::model_disk_bytes(model),
            })
        })
        .collect();
    json!({
        "pid": pid,
        "active_alias": pid.and(reg.server.active_alias.as_deref()),
        "port": reg.server.port,
        "endpoint": reg.base_url(),
        "has_python": has_python,
        "has_uv": has_uv,
        "has_pi": has_pi,
        "models": models,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desktop_state_omits_credentials_and_stale_active_model() {
        let mut reg = Registry::default();
        reg.server.active_alias = Some("stale-model".into());
        reg.server.api_key = "test-secret".into();
        let state = state_json(&reg, None, false, true, false);
        assert!(state["pid"].is_null());
        assert!(state["active_alias"].is_null());
        assert_eq!(state["has_uv"], true);
        assert_eq!(state["port"], 8765);
        assert!(!state.to_string().contains("test-secret"));
    }
}
