use crate::config::{ModelEntry, Registry, pi_models_json_path};
use anyhow::{Context, Result};
use serde_json::{Map, Value, json};
use std::fs;
use std::path::Path;

pub fn sync_models_json(reg: &Registry) -> Result<std::path::PathBuf> {
    let path = pi_models_json_path();
    sync_models_json_at(reg, &path)?;
    Ok(path)
}

pub fn sync_models_json_at(reg: &Registry, path: &Path) -> Result<()> {
    let mut root: Value = if path.exists() {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse {}", path.display()))?
    } else {
        json!({})
    };

    let obj = root
        .as_object_mut()
        .context("models.json root must be a JSON object")?;
    let providers = obj
        .entry("providers")
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()
        .context("models.json `providers` must be a JSON object")?;

    let models_json: Vec<Value> = reg.models.iter().map(model_to_pi_json).collect();

    if models_json.is_empty() {
        providers.remove(&reg.server.provider_id);
    } else {
        providers.insert(
            reg.server.provider_id.clone(),
            json!({
                "name": "Pi Local",
                "api": "openai-completions",
                "apiKey": reg.server.api_key,
                "baseUrl": reg.base_url(),
                "models": models_json
            }),
        );
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let formatted = serde_json::to_string_pretty(&root)?;
    fs::write(path, format!("{formatted}\n"))
        .with_context(|| format!("Failed to write {}", path.display()))?;
    Ok(())
}

fn model_to_pi_json(m: &ModelEntry) -> Value {
    let input = if m.vision {
        json!(["text", "image"])
    } else {
        json!(["text"])
    };

    let mut entry = json!({
        "id": m.local_path.to_string_lossy(),
        "name": format!("{} (pi-local)", m.alias),
        "contextWindow": m.context_window,
        "maxTokens": m.max_tokens,
        "input": input,
        "reasoning": m.reasoning,
        "cost": {
            "input": 0,
            "output": 0,
            "cacheRead": 0,
            "cacheWrite": 0
        },
        "compat": {
            "supportsReasoningEffort": m.reasoning,
            "maxTokensField": "max_tokens"
        }
    });

    if m.reasoning {
        entry["thinkingLevelMap"] = json!({
            "off": "none",
            "xhigh": "xhigh",
            "max": "max"
        });
    }

    entry
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::BackendKind;
    use std::path::PathBuf;

    #[test]
    fn preserves_other_providers_on_sync() {
        let tmp = std::env::temp_dir().join("pi-local-test-models.json");
        fs::write(
            &tmp,
            r#"{"providers":{"custom":{"baseUrl":"http://localhost:9999/v1","api":"openai-completions","apiKey":"x","models":[]}}}"#,
        )
        .unwrap();

        let mut reg = Registry::default();
        reg.upsert_model(ModelEntry {
            alias: "demo".to_string(),
            repo: "org/demo".to_string(),
            revision: "abc1234".to_string(),
            local_path: PathBuf::from("/tmp/demo"),
            backend: BackendKind::MlxVlm,
            context_window: 16384,
            max_tokens: 4096,
            reasoning: true,
            vision: true,
            extra_args: vec![],
        });

        sync_models_json_at(&reg, &tmp).unwrap();
        let parsed: Value = serde_json::from_str(&fs::read_to_string(&tmp).unwrap()).unwrap();
        assert!(parsed["providers"]["custom"].is_object());
        assert_eq!(parsed["providers"]["pi-local"]["models"][0]["id"], "/tmp/demo");
        let _ = fs::remove_file(&tmp);
    }
}
