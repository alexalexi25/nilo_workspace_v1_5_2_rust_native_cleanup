use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DashboardSnapshot {
    pub version: String,
    pub uptime_seconds: u64,
    pub memory_records: usize,
    pub ollama_models: usize,
    pub status: String,
}

impl Default for DashboardSnapshot {
    fn default() -> Self {
        Self { version: env!("CARGO_PKG_VERSION").to_string(), uptime_seconds: 0, memory_records: 0, ollama_models: 0, status: "starting".to_string() }
    }
}

pub fn responsive_css() -> &'static str {
    r#"body{margin:0;font-family:system-ui,sans-serif;background:#0b1020;color:#eef}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;padding:12px}.card{border:1px solid #24304f;border-radius:18px;padding:14px;background:#121a33}@media(max-width:640px){.grid{grid-template-columns:1fr;padding:8px}.card{border-radius:14px}}"#
}

pub fn status() -> &'static str { "dashboard boundary active" }


pub fn build_snapshot(memory_records: usize, ollama_models: usize, status: impl Into<String>) -> DashboardSnapshot {
    DashboardSnapshot {
        version: env!("CARGO_PKG_VERSION").to_string(),
        uptime_seconds: 0,
        memory_records,
        ollama_models,
        status: status.into(),
    }
}
