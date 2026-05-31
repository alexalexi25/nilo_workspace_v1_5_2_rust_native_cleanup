use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearningReport {
    pub accepted: usize,
    pub rejected: usize,
    pub notes: Vec<String>,
}

pub fn learn_texts_into_memory(root: impl AsRef<Path>, texts: &[String]) -> Result<LearningReport> {
    let db = nilo_memory::ResonanceDb::open(root)?;
    let mut accepted = 0usize;
    let mut rejected = 0usize;
    for text in texts {
        let quality = source_quality(text);
        if quality < 0.25 || text.trim().len() < 8 { rejected += 1; continue; }
        let pattern = db.encode_text(text, "learning", "manual", quality, serde_json::json!({"mode":"batch"}));
        db.insert(&pattern)?;
        accepted += 1;
    }
    db.compact()?;
    Ok(LearningReport { accepted, rejected, notes: vec!["quality_gate".into(), "dedupe_compact".into()] })
}

pub fn source_quality(text: &str) -> f32 {
    let mut q: f32 = 0.50;
    if text.len() > 120 { q += 0.15; }
    if text.contains("http://") || text.contains("https://") { q += 0.05; }
    if text.matches('.').count() >= 2 { q += 0.10; }
    if text.to_ascii_lowercase().contains("maybe") { q -= 0.05; }
    q.clamp(0.05, 1.0)
}

pub fn status() -> &'static str { "learning boundary active" }


pub fn replay_and_prune(root: impl AsRef<Path>) -> Result<LearningReport> {
    let db = nilo_memory::ResonanceDb::open(root)?;
    let before = db.iter()?.len();
    let after = db.compact()?;
    Ok(LearningReport {
        accepted: after,
        rejected: before.saturating_sub(after),
        notes: vec!["replay_compact".into(), "duplicate_prune".into()],
    })
}
