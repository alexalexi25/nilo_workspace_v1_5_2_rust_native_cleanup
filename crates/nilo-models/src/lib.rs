use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCandidate {
    pub root: PathBuf,
    pub has_config: bool,
    pub has_tokenizer: bool,
    pub safetensors: usize,
    pub gguf: usize,
}

pub fn discover_model_dirs(root: impl AsRef<Path>) -> Result<Vec<ModelCandidate>> {
    let mut out = Vec::new();
    let root = root.as_ref();
    if !root.exists() { return Ok(out); }
    for entry in WalkDir::new(root).max_depth(4).into_iter().filter_map(|e| e.ok()) {
        if !entry.file_type().is_dir() { continue; }
        let p = entry.path();
        let mut safetensors = 0usize;
        let mut gguf = 0usize;
        if let Ok(rd) = std::fs::read_dir(p) {
            for f in rd.flatten() {
                let name = f.file_name().to_string_lossy().to_ascii_lowercase();
                if name.ends_with(".safetensors") { safetensors += 1; }
                if name.ends_with(".gguf") { gguf += 1; }
            }
        }
        let has_config = p.join("config.json").exists();
        let has_tokenizer = p.join("tokenizer.json").exists();
        if has_config || has_tokenizer || safetensors > 0 || gguf > 0 {
            out.push(ModelCandidate { root: p.to_path_buf(), has_config, has_tokenizer, safetensors, gguf });
        }
    }
    Ok(out)
}

pub fn status() -> &'static str { "models boundary active" }


pub fn write_discovery_manifest(root: impl AsRef<Path>, models: &[ModelCandidate]) -> Result<PathBuf> {
    let path = root.as_ref().join("nilo_model_discovery_boundary.json");
    std::fs::write(&path, serde_json::to_string_pretty(models)?)?;
    Ok(path)
}
