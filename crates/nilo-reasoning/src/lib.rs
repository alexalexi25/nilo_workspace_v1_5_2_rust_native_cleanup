use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReasoningTrace {
    pub question: String,
    pub hypotheses: Vec<String>,
    pub evidence: Vec<String>,
    pub confidence: f32,
    pub answer: String,
}

pub fn reason_with_memory(root: impl AsRef<Path>, question: &str) -> Result<ReasoningTrace> {
    let db = nilo_memory::ResonanceDb::open(root)?;
    let hits = db.query_text(Some("learning"), question, 5)?;
    let evidence: Vec<String> = hits.iter().map(|h| h.text.clone()).collect();
    let confidence = hits.first().map(|h| h.score * h.quality).unwrap_or(0.0).clamp(0.0, 1.0);
    let hypotheses = vec![
        "retrieve_wave_neighbors".to_string(),
        "rank_by_resonance_and_quality".to_string(),
        "compose_conservative_answer".to_string(),
    ];
    let answer = if evidence.is_empty() {
        "حافظه شواهد کافی برای پاسخ مستقل ندارد.".to_string()
    } else {
        format!("بر اساس {} رکورد حافظه، پاسخ با اطمینان {:.2} ساخته شد.", evidence.len(), confidence)
    };
    Ok(ReasoningTrace { question: question.to_string(), hypotheses, evidence, confidence, answer })
}

pub fn status() -> &'static str { "reasoning boundary active" }
