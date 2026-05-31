pub mod nilo_v1_wave_cognitive_core {
    use super::*;
    use serde::{Deserialize, Serialize};
    use rand::Rng;
    use std::cmp::Ordering;
    use std::fs::{self, OpenOptions};
    use std::io::{BufRead, BufReader, Write};
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct WaveSignal { pub dims: usize, pub samples: Vec<WaveFloat>, pub energy: WaveFloat, pub stability: WaveFloat }
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct StableWaveRecord { pub id: u64, pub source: String, pub topic: String, pub text: String, pub wave: WaveSignal, pub created_unix: u64 }
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct ResonanceHit { pub score: WaveFloat, pub source: String, pub topic: String, pub text: String, pub stability: WaveFloat, pub energy: WaveFloat }
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct WaveAnswer { pub answer: String, pub source: String, pub hits: Vec<ResonanceHit>, pub independence_hint: String }

    fn now_unix() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
    pub fn brain_root(model_root: &Path) -> PathBuf { std::env::var("NILO_V1_BRAIN_ROOT").or_else(|_| std::env::var("NILO_BRAIN_ROOT")).map(PathBuf::from).unwrap_or_else(|_| model_root.join("nilo_wave_brain/autonomous_brain_v1")) }
    pub fn stable_wave_path(model_root: &Path) -> PathBuf { brain_root(model_root).join("stable_wave_memory.jsonl") }

    pub fn bootstrap(model_root: &Path) -> anyhow::Result<PathBuf> {
        let root = brain_root(model_root);
        fs::create_dir_all(&root)?;
        let stable = root.join("stable_wave_memory.jsonl");
        let index = root.join("wave_cognitive_index.json");
        if !stable.exists() { fs::File::create(&stable)?; }
        fs::write(&index, serde_json::to_string_pretty(&serde_json::json!({
            "version": "v1_wave_cognitive_core",
            "mode": "encoder_memory_resonance_decoder",
            "stable_wave_memory": stable.display().to_string(),
            "note": "Answers can be built from stable wave memory. If resonance is low, fallback to teacher/LLM and absorb its answer as a stable wave."
        }))?)?;
        Ok(index)
    }

    pub fn encode_text_to_wave(text: &str, dims: usize) -> WaveSignal {
        let dims = dims.max(32);
        let mut samples = vec![0.0f32; dims];
        for (i, b) in text.as_bytes().iter().enumerate() {
            let idx = i % dims;
            let phase = ((i as f32 + 1.0) * 0.017453292_f32).sin();
            let v = ((*b as f32 / 255.0) * 2.0 - 1.0) * phase;
            samples[idx] += v;
        }
        stabilize_samples(samples)
    }

    pub fn stabilize_samples(mut samples: Vec<WaveFloat>) -> WaveSignal {
        if samples.is_empty() { samples.push(0.0); }
        let mean = samples.iter().copied().sum::<f32>() / samples.len() as f32;
        for v in &mut samples { *v -= mean; }
        let original = samples.clone();
        for i in 0..samples.len() {
            let a = original[(i + samples.len() - 1) % samples.len()];
            let b = original[i];
            let c = original[(i + 1) % samples.len()];
            samples[i] = (a + 2.0*b + c) / 4.0;
        }
        let norm = samples.iter().map(|v| v*v).sum::<f32>().sqrt().max(1e-6);
        for v in &mut samples { *v /= norm; }
        let energy = samples.iter().map(|v| v*v).sum::<f32>();
        let variance = samples.iter().map(|v| (v.abs() - (1.0 / samples.len() as f32)).abs()).sum::<f32>() / samples.len() as f32;
        let stability = (1.0 / (1.0 + variance * 16.0)).clamp(0.0, 1.0);
        WaveSignal { dims: samples.len(), samples, energy, stability }
    }

    pub fn absorb_stable_text(model_root: &Path, source: &str, topic: &str, text: &str) -> anyhow::Result<StableWaveRecord> {
        let path = stable_wave_path(model_root);
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        let wave = encode_text_to_wave(text, env_usize_local("NILO_V1_WAVE_DIMS", 512));
        let rec = StableWaveRecord { id: now_unix().saturating_mul(1_000_000).saturating_add(rand::thread_rng().gen_range(0..999_999)), source: source.to_string(), topic: topic.to_string(), text: text.to_string(), wave, created_unix: now_unix() };
        let mut f = OpenOptions::new().create(true).append(true).open(path)?;
        writeln!(f, "{}", serde_json::to_string(&rec)?)?;
        Ok(rec)
    }

    pub fn answer_from_waves(model_root: &Path, question: &str) -> anyhow::Result<WaveAnswer> {
        let q_wave = encode_text_to_wave(question, env_usize_local("NILO_V1_WAVE_DIMS", 512));
        let hits = search_resonance(model_root, &q_wave, env_usize_local("NILO_V1_TOP_K", 5))?;
        if hits.is_empty() || hits[0].score < env_f32_local("NILO_V1_MIN_RESONANCE", 0.18) {
            return Ok(WaveAnswer {
                answer: format!("حافظه موجی هنوز برای این سؤال رزونانس کافی ندارد. سؤال باید به مدل/Teacher Brain ارسال شود و پاسخ برگشتی دوباره به stable_wave_memory اضافه شود.\n\nسؤال: {}", question),
                source: "wave-memory:no-hit".into(),
                hits,
                independence_hint: "low؛ نیازمند fallback به مدل".into(),
            });
        }
        let mut answer = String::new();
        answer.push_str("پاسخ از حافظه موجی پایدار ساخته شد.\n\nنزدیک‌ترین موج‌ها:\n");
        for (i, h) in hits.iter().enumerate() {
            answer.push_str(&format!("{}. [{} | score={:.3} | stability={:.3}] {}\n", i + 1, h.source, h.score, h.stability, h.topic));
        }
        answer.push_str("\nخلاصه حافظه مرتبط:\n");
        for h in hits.iter().take(3) {
            answer.push_str("- ");
            answer.push_str(&truncate(&h.text.replace('\n', " "), 700));
            answer.push('\n');
        }
        Ok(WaveAnswer {
            answer,
            source: "stable-wave-memory+resonance-decoder".into(),
            hits,
            independence_hint: "medium؛ جواب از موج‌هاست ولی برای تولید خلاقانه هنوز fallback مدل بهتر است".into(),
        })
    }

    pub fn search_resonance(model_root: &Path, q_wave: &WaveSignal, top_k: usize) -> anyhow::Result<Vec<ResonanceHit>> {
        let path = stable_wave_path(model_root);
        if !path.exists() { return Ok(Vec::new()); }
        let file = fs::File::open(path)?;
        let reader = BufReader::new(file);
        let mut hits = Vec::new();
        for line in reader.lines().flatten() {
            if line.trim().is_empty() { continue; }
            let rec: StableWaveRecord = match serde_json::from_str(&line) { Ok(v) => v, Err(_) => continue };
            let score = cosine(&q_wave.samples, &rec.wave.samples) * rec.wave.stability.max(0.05);
            hits.push(ResonanceHit { score, source: rec.source, topic: rec.topic, text: rec.text, stability: rec.wave.stability, energy: rec.wave.energy });
        }
        hits.sort_by(|a,b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
        hits.truncate(top_k.max(1));
        Ok(hits)
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 { let n = a.len().min(b.len()); if n == 0 { return 0.0; } let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0); for i in 0..n { dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; } if na <= 1e-12 || nb <= 1e-12 { 0.0 } else { dot / (na.sqrt()*nb.sqrt()) } }
    fn truncate(s: &str, n: usize) -> String { if s.chars().count() <= n { s.to_string() } else { s.chars().take(n).collect::<String>() + "…" } }
    fn env_usize_local(k: &str, default: usize) -> usize { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(default) }
    fn env_f32_local(k: &str, default: f32) -> f32 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(default) }
}
