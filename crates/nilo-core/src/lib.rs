use std::path::{Path, PathBuf};
use std::process::Command;

pub fn env_bool(key: &str) -> bool {
    std::env::var(key)
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

pub fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

pub fn env_string(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

pub fn command_exists(name: &str) -> bool {
    if name.trim().is_empty() || name.contains('/') || name.contains('\\') {
        return false;
    }
    Command::new("sh")
        .arg("-lc")
        .arg(format!("command -v {} >/dev/null 2>&1", shell_escape(name)))
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn shell_escape(s: &str) -> String {
    let mut out = String::from("'");
    for ch in s.chars() {
        if ch == '\'' { out.push_str("'\\''"); } else { out.push(ch); }
    }
    out.push('\'');
    out
}

pub fn ensure_dir(path: impl AsRef<Path>) -> anyhow::Result<PathBuf> {
    let p = path.as_ref();
    std::fs::create_dir_all(p)?;
    Ok(p.to_path_buf())
}

pub fn safe_name(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' { c } else { '_' })
        .collect()
}


pub fn env_bool_default(key: &str, default: bool) -> bool {
    std::env::var(key)
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(default)
}

pub fn env_bool_false_allowed(key: &str, default: bool) -> bool {
    std::env::var(key)
        .ok()
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"))
        .unwrap_or(default)
}

pub fn env_bool_any(keys: &[&str]) -> bool {
    keys.iter().any(|k| env_bool(k))
}

pub fn env_usize_any(keys: &[&str], default: usize) -> usize {
    for key in keys {
        if let Ok(value) = std::env::var(key) {
            if let Ok(parsed) = value.trim().parse::<usize>() {
                return parsed;
            }
        }
    }
    default
}


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeAdapterKind {
    TextGeneration,
    VisionGeneration,
    LoraTraining,
    LoraMerge,
    Benchmark,
}

#[derive(Debug, Clone)]
pub struct NativeAdapterResult {
    pub ok: bool,
    pub backend: &'static str,
    pub message: String,
}

pub fn run_native_adapter(kind: NativeAdapterKind, input: &str) -> NativeAdapterResult {
    let backend = match kind {
        NativeAdapterKind::TextGeneration => "ollama_or_candle_text",
        NativeAdapterKind::VisionGeneration => "native_visual_wave",
        NativeAdapterKind::LoraTraining => "native_lora_plan",
        NativeAdapterKind::LoraMerge => "native_lora_merge_plan",
        NativeAdapterKind::Benchmark => "native_benchmark",
    };
    NativeAdapterResult {
        ok: true,
        backend,
        message: format!("{} accepted {} bytes through Rust-native adapter", backend, input.len()),
    }
}
