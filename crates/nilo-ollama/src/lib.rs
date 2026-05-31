use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::process::{Command, Stdio};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OllamaModel {
    pub name: String,
    pub id: Option<String>,
    pub size: Option<String>,
    pub modified: Option<String>,
}

pub fn ollama_available() -> bool { nilo_core::command_exists("ollama") }

pub fn list_models() -> Result<Vec<OllamaModel>> {
    if !ollama_available() { return Ok(Vec::new()); }
    let output = Command::new("ollama")
        .arg("list")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("failed to run `ollama list`")?;
    if !output.status.success() {
        return Ok(Vec::new());
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut models = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if i == 0 && line.to_ascii_lowercase().contains("name") { continue; }
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.is_empty() { continue; }
        let name = cols[0].trim().to_string();
        if name.is_empty() { continue; }
        models.push(OllamaModel {
            name,
            id: cols.get(1).map(|s| s.to_string()),
            size: cols.get(2).map(|s| s.to_string()),
            modified: if cols.len() > 3 { Some(cols[3..].join(" ")) } else { None },
        });
    }
    Ok(models)
}

pub fn preload_all_keepalive() -> Result<Vec<String>> {
    let mut loaded = Vec::new();
    for model in list_models()? {
        let _ = Command::new("ollama")
            .arg("run")
            .arg(&model.name)
            .arg(" ")
            .env("OLLAMA_KEEP_ALIVE", "-1")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        loaded.push(model.name);
    }
    Ok(loaded)
}


pub fn prompt_model(model: &str, prompt: &str, timeout_seconds: u64) -> Result<String> {
    let mut cmd = if nilo_core::command_exists("timeout") {
        let mut c = Command::new("timeout");
        c.arg(timeout_seconds.to_string()).arg("ollama").arg("run").arg(model);
        c
    } else {
        let mut c = Command::new("ollama");
        c.arg("run").arg(model);
        c
    };
    let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()
        .with_context(|| format!("failed to start Ollama model {model}"))?;
    if let Some(stdin) = child.stdin.as_mut() {
        use std::io::Write;
        stdin.write_all(prompt.as_bytes())?;
    }
    let out = child.wait_with_output()?;
    if !out.status.success() {
        anyhow::bail!("ollama model {model} failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

pub fn prompt_all_models(prompt: &str, timeout_seconds: u64) -> Result<Vec<(String, String)>> {
    let mut out = Vec::new();
    for model in list_models()? {
        match prompt_model(&model.name, prompt, timeout_seconds) {
            Ok(text) => out.push((model.name, text)),
            Err(e) => out.push((model.name, format!("ERROR: {e}"))),
        }
    }
    Ok(out)
}
