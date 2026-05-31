pub mod nilo_frequency_wave_brain_core {
    use anyhow::Result;
    use rustfft::{FftPlanner, num_complex::Complex};
    use serde::{Deserialize, Serialize};
    use serde_json::json;
    use std::cmp::Ordering;
    use std::fs::{self, OpenOptions};
    use std::io::{BufRead, BufReader, Write};
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct FrequencyBrainConfig {
        pub dims: usize,
        pub min_resonance: f32,
        pub top_k: usize,
        pub phase_smoothing: f32,
        pub brain_root: PathBuf,
        pub dna_path: PathBuf,
        pub index_path: PathBuf,
        pub evidence_path: PathBuf,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct FrequencyWaveRecord {
        pub id: u64,
        pub source: String,
        pub topic: String,
        pub text: String,
        pub dims: usize,
        pub offset_bytes: u64,
        pub bytes: usize,
        pub energy: f32,
        pub stability: f32,
        pub dominant_bins: Vec<usize>,
        pub created_unix: u64,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct FrequencyResonanceHit {
        pub score: f32,
        pub phase_score: f32,
        pub source: String,
        pub topic: String,
        pub text: String,
        pub energy: f32,
        pub stability: f32,
        pub dominant_bins: Vec<usize>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct FrequencyWaveAnswer {
        pub answer: String,
        pub source: String,
        pub evidence_dump: Option<serde_json::Value>,
        pub hits: Vec<FrequencyResonanceHit>,
    }

    pub fn run_if_enabled(model_root: &Path) -> Result<Option<PathBuf>> {
        if !env_bool_any(&[
            "NILO_V1_FREQUENCY_BRAIN",
            "NILO_FREQUENCY_BRAIN",
            "NILO_WAVE_FIRST_BRAIN",
            "NILO_HOOSH19_WAVE_CORE",
        ]) {
            return Ok(None);
        }
        let cfg = FrequencyBrainConfig::from_env(model_root);
        fs::create_dir_all(&cfg.brain_root)?;
        if !cfg.dna_path.exists() { fs::File::create(&cfg.dna_path)?; }
        if !cfg.index_path.exists() { fs::File::create(&cfg.index_path)?; }
        if !cfg.evidence_path.exists() { fs::File::create(&cfg.evidence_path)?; }
        write_manifest(&cfg)?;
        seed_from_existing_wave_text(model_root, &cfg)?;
        Ok(Some(cfg.brain_root.join("frequency_wave_brain_manifest_core.json")))
    }

    impl FrequencyBrainConfig {
        pub fn from_env(model_root: &Path) -> Self {
            let brain_root = env_path_any(&["NILO_V1_FREQUENCY_BRAIN_ROOT", "NILO_FREQUENCY_BRAIN_ROOT"])
                .unwrap_or_else(|| model_root.join("nilo_wave_brain/frequency_wave_brain_core"));
            let dims = env_usize_any(&["NILO_V1_FREQUENCY_DIMS", "NILO_WAVE_DIMS"], 1024).max(64);
            let min_resonance = env_f32_any(&["NILO_V1_MIN_RESONANCE", "NILO_MIN_RESONANCE"], 0.20);
            let top_k = env_usize_any(&["NILO_V1_TOP_K", "NILO_WAVE_TOP_K"], 6).max(1);
            let phase_smoothing = env_f32_any(&["NILO_V1_PHASE_SMOOTHING"], 0.25).clamp(0.0, 0.95);
            Self {
                dims,
                min_resonance,
                top_k,
                phase_smoothing,
                dna_path: brain_root.join("frequency_core.complex_f32"),
                index_path: brain_root.join("frequency_wave_index.jsonl"),
                evidence_path: brain_root.join("frequency_evidence_dump.jsonl"),
                brain_root,
            }
        }
    }

    pub fn absorb_text(cfg: &FrequencyBrainConfig, source: &str, topic: &str, text: &str) -> Result<FrequencyWaveRecord> {
        fs::create_dir_all(&cfg.brain_root)?;
        let mut wave = text_to_true_frequency_wave(text, cfg.dims);
        stabilize_phase(&mut wave, cfg.phase_smoothing);
        let (energy, stability, dominant_bins) = wave_metrics(&wave);

        let mut bytes = Vec::with_capacity(wave.len() * 8);
        for c in &wave {
            bytes.extend_from_slice(&c.re.to_le_bytes());
            bytes.extend_from_slice(&c.im.to_le_bytes());
        }

        let offset = fs::metadata(&cfg.dna_path).map(|m| m.len()).unwrap_or(0);
        let mut dna = OpenOptions::new().create(true).append(true).open(&cfg.dna_path)?;
        dna.write_all(&bytes)?;

        let rec = FrequencyWaveRecord {
            id: now_unix().saturating_mul(1_000_000).saturating_add(offset),
            source: source.to_string(),
            topic: topic.to_string(),
            text: text.to_string(),
            dims: cfg.dims,
            offset_bytes: offset,
            bytes: bytes.len(),
            energy,
            stability,
            dominant_bins,
            created_unix: now_unix(),
        };
        append_jsonl(&cfg.index_path, &rec)?;
        Ok(rec)
    }

    pub fn answer_from_frequency_brain(model_root: &Path, question: &str, evidence: bool) -> Result<FrequencyWaveAnswer> {
        let cfg = FrequencyBrainConfig::from_env(model_root);
        let q = text_to_true_frequency_wave(question, cfg.dims);
        let hits = search_resonance(&cfg, &q, cfg.top_k)?;
        if hits.is_empty() || hits[0].score < cfg.min_resonance {
            let dump = json!({
                "query": question,
                "mode": "frequency_wave_no_hit",
                "min_resonance": cfg.min_resonance,
                "hits": hits,
                "recommendation": "fallback_to_teacher_then_absorb_answer_as_frequency_wave"
            });
            if evidence { append_jsonl(&cfg.evidence_path, &dump)?; }
            return Ok(FrequencyWaveAnswer {
                answer: "حافظه فرکانسی هنوز برای این سؤال رزونانس کافی ندارد؛ باید پاسخ از teacher گرفته و دوباره به مغز موجی جذب شود.".to_string(),
                source: "frequency_core-frequency-wave-brain:no-hit".to_string(),
                evidence_dump: evidence.then_some(dump),
                hits,
            });
        }

        let mut answer = String::new();
        answer.push_str("پاسخ از مغز فرکانسی/موجی frequency_core ساخته شد.\n\n");
        answer.push_str("موج‌های هم‌رزونانس:\n");
        for (i, h) in hits.iter().enumerate() {
            answer.push_str(&format!("{}. [{} | score={:.3} | phase={:.3} | stability={:.3}] {}\n", i + 1, h.source, h.score, h.phase_score, h.stability, h.topic));
        }
        answer.push_str("\nخلاصه حافظه فرکانسی مرتبط:\n");
        for h in hits.iter().take(3) {
            answer.push_str("- ");
            answer.push_str(&truncate(&h.text.replace('\n', " "), 900));
            answer.push('\n');
        }
        let dump = json!({"query": question, "mode": "frequency_wave_answer", "hits": hits, "created_unix": now_unix()});
        if evidence { append_jsonl(&cfg.evidence_path, &dump)?; }
        Ok(FrequencyWaveAnswer { answer, source: "frequency_core-frequency-wave-brain".to_string(), evidence_dump: evidence.then_some(dump), hits })
    }

    pub fn search_resonance(cfg: &FrequencyBrainConfig, q_wave: &[Complex<f32>], top_k: usize) -> Result<Vec<FrequencyResonanceHit>> {
        if !cfg.index_path.exists() || !cfg.dna_path.exists() { return Ok(Vec::new()); }
        let file = fs::File::open(&cfg.index_path)?;
        let reader = BufReader::new(file);
        let mut hits = Vec::new();
        for line in reader.lines().flatten() {
            if line.trim().is_empty() { continue; }
            let rec: FrequencyWaveRecord = match serde_json::from_str(&line) { Ok(v) => v, Err(_) => continue };
            let wave = match read_wave_at(&cfg.dna_path, rec.offset_bytes, rec.dims) { Ok(v) => v, Err(_) => continue };
            let amp_score = amplitude_cosine(q_wave, &wave);
            let phase_score = phase_coherence(q_wave, &wave);
            let score = (amp_score * 0.65 + phase_score * 0.35) * rec.stability.max(0.05);
            hits.push(FrequencyResonanceHit {
                score,
                phase_score,
                source: rec.source,
                topic: rec.topic,
                text: rec.text,
                energy: rec.energy,
                stability: rec.stability,
                dominant_bins: rec.dominant_bins,
            });
        }
        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
        hits.truncate(top_k.max(1));
        Ok(hits)
    }

    pub fn text_to_true_frequency_wave(text: &str, dims: usize) -> Vec<Complex<f32>> {
        let dims = dims.max(64);
        let mut time = vec![Complex::new(0.0f32, 0.0f32); dims];
        for (i, b) in text.as_bytes().iter().enumerate() {
            let idx = i % dims;
            let byte = (*b as f32 / 255.0) * 2.0 - 1.0;
            let phase = ((i as f32 + 1.0) * 0.017453292).sin();
            time[idx].re += byte * phase;
        }
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(dims);
        fft.process(&mut time);
        normalize_complex(&mut time);
        time
    }

    pub fn stabilize_phase(wave: &mut [Complex<f32>], smoothing: f32) {
        if wave.len() < 3 { return; }
        let original = wave.to_vec();
        for i in 0..wave.len() {
            let prev = original[(i + wave.len() - 1) % wave.len()];
            let cur = original[i];
            let next = original[(i + 1) % wave.len()];
            let smooth = Complex::new((prev.re + cur.re * 2.0 + next.re) / 4.0, (prev.im + cur.im * 2.0 + next.im) / 4.0);
            wave[i] = Complex::new(cur.re * (1.0 - smoothing) + smooth.re * smoothing, cur.im * (1.0 - smoothing) + smooth.im * smoothing);
        }
        normalize_complex(wave);
    }

    fn seed_from_existing_wave_text(model_root: &Path, cfg: &FrequencyBrainConfig) -> Result<()> {
        if !env_bool_any(&["NILO_V1_SEED_FROM_EXISTING", "NILO_FREQUENCY_SEED_FROM_EXISTING"]) { return Ok(()); }
        let mut imported = 0usize;
        let max = env_usize_any(&["NILO_V1_SEED_MAX_RECORDS"], 5000);
        for p in candidate_jsonl_files(model_root) {
            if imported >= max { break; }
            let f = match fs::File::open(&p) { Ok(f) => f, Err(_) => continue };
            for line in BufReader::new(f).lines().flatten() {
                if imported >= max { break; }
                if line.trim().is_empty() { continue; }
                let v: serde_json::Value = serde_json::from_str(&line).unwrap_or_else(|_| json!({"text": line}));
                let text = first_text(&v).unwrap_or_else(|| line.clone());
                if text.trim().len() < 8 { continue; }
                let topic = v.get("topic").and_then(|x| x.as_str()).unwrap_or("seeded-frequency-wave");
                let source = v.get("source").and_then(|x| x.as_str()).unwrap_or("existing-wave-memory");
                let _ = absorb_text(cfg, source, topic, &text);
                imported += 1;
            }
        }
        append_jsonl(&cfg.brain_root.join("frequency_seed_report.jsonl"), &json!({"created_unix": now_unix(), "imported": imported, "max": max}))?;
        Ok(())
    }

    fn candidate_jsonl_files(root: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
            let rd = match fs::read_dir(dir) { Ok(r) => r, Err(_) => return };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() { walk(&p, out); }
                else if p.extension().and_then(|s| s.to_str()) == Some("jsonl") {
                    let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if name.contains("wave") || name.contains("knowledge") || name.contains("dialogue") || name.contains("stable") { out.push(p); }
                }
            }
        }
        walk(root, &mut out);
        out.sort();
        out
    }

    fn read_wave_at(path: &Path, offset: u64, dims: usize) -> Result<Vec<Complex<f32>>> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = fs::File::open(path)?;
        f.seek(SeekFrom::Start(offset))?;
        let mut bytes = vec![0u8; dims * 8];
        f.read_exact(&mut bytes)?;
        let mut out = Vec::with_capacity(dims);
        for ch in bytes.chunks_exact(8) {
            let re = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            let im = f32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
            out.push(Complex::new(re, im));
        }
        Ok(out)
    }

    fn amplitude_cosine(a: &[Complex<f32>], b: &[Complex<f32>]) -> f32 {
        let n = a.len().min(b.len());
        if n == 0 { return 0.0; }
        let mut dot = 0.0; let mut na = 0.0; let mut nb = 0.0;
        for i in 0..n {
            let aa = a[i].norm(); let bb = b[i].norm();
            dot += aa * bb; na += aa * aa; nb += bb * bb;
        }
        dot / ((na.sqrt() * nb.sqrt()) + 1e-8)
    }

    fn phase_coherence(a: &[Complex<f32>], b: &[Complex<f32>]) -> f32 {
        let n = a.len().min(b.len());
        if n == 0 { return 0.0; }
        let mut sum = 0.0;
        for i in 0..n {
            let pa = a[i].arg(); let pb = b[i].arg();
            sum += (pa - pb).cos();
        }
        ((sum / n as f32) + 1.0) * 0.5
    }

    fn wave_metrics(wave: &[Complex<f32>]) -> (f32, f32, Vec<usize>) {
        if wave.is_empty() { return (0.0, 0.0, Vec::new()); }
        let energy = wave.iter().map(|c| c.norm_sqr()).sum::<f32>() / wave.len() as f32;
        let mean_amp = wave.iter().map(|c| c.norm()).sum::<f32>() / wave.len() as f32;
        let var = wave.iter().map(|c| (c.norm() - mean_amp).powi(2)).sum::<f32>() / wave.len() as f32;
        let stability = (1.0 / (1.0 + var.sqrt())).clamp(0.0, 1.0);
        let mut bins: Vec<(usize, f32)> = wave.iter().enumerate().map(|(i, c)| (i, c.norm())).collect();
        bins.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        (energy, stability, bins.into_iter().take(12).map(|(i, _)| i).collect())
    }

    fn normalize_complex(wave: &mut [Complex<f32>]) {
        let norm = wave.iter().map(|c| c.norm_sqr()).sum::<f32>().sqrt().max(1e-8);
        for c in wave { c.re /= norm; c.im /= norm; }
    }

    fn first_text(v: &serde_json::Value) -> Option<String> {
        for k in ["text", "response", "answer", "raw_summary", "summary", "prompt"] {
            if let Some(s) = v.get(k).and_then(|x| x.as_str()) { return Some(s.to_string()); }
        }
        None
    }

    fn write_manifest(cfg: &FrequencyBrainConfig) -> Result<()> {
        fs::write(cfg.brain_root.join("frequency_wave_brain_manifest_core.json"), serde_json::to_string_pretty(&json!({
            "version": "frequency_wave_brain_core",
            "mode": "frequency_wave_first_not_tensor_first",
            "dims": cfg.dims,
            "dna_path": cfg.dna_path,
            "index_path": cfg.index_path,
            "evidence_path": cfg.evidence_path,
            "notes": [
                "ported Hoosh 19 wave/DNA idea into v1",
                "uses real rustfft FFT with stored real/imaginary frequency components",
                "stores complex f32 frequency waves in binary DNA",
                "keeps v1 tensor tools as optional support, not the primary brain"
            ]
        }))?)?;
        Ok(())
    }

    fn append_jsonl<P: AsRef<Path>, T: Serialize>(path: P, item: &T) -> Result<()> {
        if let Some(parent) = path.as_ref().parent() { fs::create_dir_all(parent)?; }
        let mut f = OpenOptions::new().create(true).append(true).open(path)?;
        writeln!(f, "{}", serde_json::to_string(item)?)?;
        Ok(())
    }

    fn truncate(s: &str, n: usize) -> String { if s.chars().count() <= n { s.to_string() } else { s.chars().take(n).collect() } }
    fn now_unix() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
    fn env_path_any(keys: &[&str]) -> Option<PathBuf> { for k in keys { if let Ok(v)=std::env::var(k) { if !v.trim().is_empty() { return Some(PathBuf::from(v)); } } } None }
    fn env_usize_any(keys: &[&str], default: usize) -> usize { for k in keys { if let Ok(v)=std::env::var(k) { if let Ok(n)=v.parse::<usize>() { return n; } } } default }
    fn env_f32_any(keys: &[&str], default: f32) -> f32 { for k in keys { if let Ok(v)=std::env::var(k) { if let Ok(n)=v.parse::<f32>() { return n; } } } default }
    fn env_bool_any(keys: &[&str]) -> bool { nilo_core::env_bool_any(keys) }
}
