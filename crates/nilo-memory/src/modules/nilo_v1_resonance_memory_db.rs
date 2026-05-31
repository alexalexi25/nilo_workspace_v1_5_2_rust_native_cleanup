pub mod nilo_v1_resonance_memory_db {
    use anyhow::Result;
    use serde::{Deserialize, Serialize};
    use std::cmp::Ordering;
    use std::collections::{HashMap, HashSet};
    use std::fs::{self, File, OpenOptions};
    use std::io::{BufRead, BufReader, Write};
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};
    use walkdir::WalkDir;

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct WavePatternRecord {
        pub id: String,
        pub source: String,
        pub text: String,
        pub amplitude: Vec<f32>,
        pub phase: Vec<f32>,
        pub energy: f32,
        pub quality: f32,
        pub created_at: u64,
        pub metadata: HashMap<String, String>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct ResonanceHit {
        pub id: String,
        pub source: String,
        pub text: String,
        pub score: f32,
        pub phase_alignment: f32,
        pub amplitude_similarity: f32,
        pub quality: f32,
    }

    #[derive(Debug, Clone)]
    pub struct ResonanceMemoryDb {
        root: PathBuf,
        segment_dir: PathBuf,
        index_file: PathBuf,
        pattern_dim: usize,
    }

    impl ResonanceMemoryDb {
        pub fn open(root: impl AsRef<Path>) -> Result<Self> {
            let root = root.as_ref().to_path_buf();
            let segment_dir = root.join("segments");
            fs::create_dir_all(&segment_dir)?;
            let index_file = root.join("patterns.jsonl");
            if !index_file.exists() { File::create(&index_file)?; }
            let db = Self { root, segment_dir, index_file, pattern_dim: env_usize("NILO_RESONANCE_DB_DIM", 256) };
            db.write_manifest()?;
            Ok(db)
        }

        pub fn insert_text(&self, source: &str, text: &str, mut metadata: HashMap<String, String>) -> Result<Option<String>> {
            let clean = normalize_text(text);
            if clean.len() < 8 { return Ok(None); }
            let id = stable_id(source, &clean);
            if self.contains_id(&id)? { return Ok(Some(id)); }
            let (amplitude, phase, energy) = text_to_wave(&clean, self.pattern_dim);
            let quality = source_quality(source, &clean);
            metadata.insert("dim".into(), self.pattern_dim.to_string());
            metadata.insert("content_hash".into(), id.clone());
            let rec = WavePatternRecord {
                id: id.clone(),
                source: source.to_string(),
                text: clean,
                amplitude,
                phase,
                energy,
                quality,
                created_at: now(),
                metadata,
            };
            let mut f = OpenOptions::new().create(true).append(true).open(&self.index_file)?;
            writeln!(f, "{}", serde_json::to_string(&rec)?)?;
            Ok(Some(id))
        }

        pub fn query_text(&self, query: &str, limit: usize) -> Result<Vec<ResonanceHit>> {
            let clean = normalize_text(query);
            let (qa, qp, _) = text_to_wave(&clean, self.pattern_dim);
            let mut hits = Vec::new();
            for rec in self.scan_records()? {
                let amp = cosine(&qa, &rec.amplitude);
                let phase = phase_alignment(&qp, &rec.phase);
                let energy_gate = 1.0 / (1.0 + (wave_energy(&qa) - rec.energy).abs());
                let score = (0.52 * amp + 0.34 * phase + 0.14 * energy_gate) * rec.quality.max(0.05);
                if score.is_finite() && score > 0.05 {
                    hits.push(ResonanceHit { id: rec.id, source: rec.source, text: rec.text, score, phase_alignment: phase, amplitude_similarity: amp, quality: rec.quality });
                }
            }
            hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
            hits.truncate(limit.max(1));
            Ok(hits)
        }

        pub fn consolidate_from_nilo_wave_files(&self, model_root: &Path) -> Result<usize> {
            let mut inserted = 0usize;
            let mut seen_sources = HashSet::new();
            for entry in WalkDir::new(model_root).follow_links(false).into_iter().filter_map(|e| e.ok()) {
                let path = entry.path();
                if !path.is_file() { continue; }
                let name = path.file_name().and_then(|x| x.to_str()).unwrap_or("");
                if !(name.ends_with(".jsonl") || name.ends_with(".json")) { continue; }
                let pstr = path.display().to_string();
                if !(pstr.contains("wave") || pstr.contains("memory") || pstr.contains("tensor_absorption") || pstr.contains("events")) { continue; }
                if !seen_sources.insert(pstr.clone()) { continue; }
                let file = match File::open(path) { Ok(f) => f, Err(_) => continue };
                let mut count_here = 0usize;
                for line in BufReader::new(file).lines().filter_map(|l| l.ok()).take(env_usize("NILO_RESONANCE_IMPORT_LINES_PER_FILE", 5000)) {
                    let text = extract_text_candidate(&line);
                    if text.len() < 16 { continue; }
                    let mut meta = HashMap::new();
                    meta.insert("import_file".into(), pstr.clone());
                    meta.insert("engine".into(), "nilo_v1_resonance_memory_db".into());
                    if self.insert_text(&pstr, &text, meta)?.is_some() {
                        inserted += 1;
                        count_here += 1;
                    }
                    if count_here >= env_usize("NILO_RESONANCE_IMPORT_MAX_PER_FILE", 512) { break; }
                }
            }
            self.compact()?;
            self.write_manifest()?;
            Ok(inserted)
        }

        pub fn compact(&self) -> Result<()> {
            let records = self.scan_records()?;
            let mut best: HashMap<String, WavePatternRecord> = HashMap::new();
            for rec in records {
                best.entry(rec.id.clone())
                    .and_modify(|old| { if rec.quality > old.quality { *old = rec.clone(); } })
                    .or_insert(rec);
            }
            let tmp = self.index_file.with_extension("jsonl.tmp");
            let mut f = File::create(&tmp)?;
            let mut vals: Vec<_> = best.into_values().collect();
            vals.sort_by(|a, b| b.quality.partial_cmp(&a.quality).unwrap_or(Ordering::Equal));
            for rec in vals { writeln!(f, "{}", serde_json::to_string(&rec)?)?; }
            fs::rename(tmp, &self.index_file)?;
            Ok(())
        }

        pub fn scan_records(&self) -> Result<Vec<WavePatternRecord>> {
            let f = File::open(&self.index_file)?;
            let mut out = Vec::new();
            for line in BufReader::new(f).lines().filter_map(|l| l.ok()) {
                if let Ok(rec) = serde_json::from_str::<WavePatternRecord>(&line) { out.push(rec); }
            }
            Ok(out)
        }

        fn contains_id(&self, id: &str) -> Result<bool> {
            let f = File::open(&self.index_file)?;
            for line in BufReader::new(f).lines().filter_map(|l| l.ok()) {
                if line.contains(id) { return Ok(true); }
            }
            Ok(false)
        }

        fn write_manifest(&self) -> Result<()> {
            let records = self.scan_records().unwrap_or_default();
            let bytes = fs::metadata(&self.index_file).map(|m| m.len()).unwrap_or(0);
            let manifest = serde_json::json!({
                "engine": "nilo_v1_resonance_memory_db",
                "version": "1.0",
                "pattern_dim": self.pattern_dim,
                "records": records.len(),
                "bytes": bytes,
                "index_file": self.index_file.display().to_string(),
                "segment_dir": self.segment_dir.display().to_string(),
                "created_or_updated_at": now(),
                "capabilities": ["wave_pattern_store", "amplitude_phase_query", "dedupe", "compact", "nilo_wave_import"]
            });
            fs::write(self.root.join("manifest.json"), serde_json::to_string_pretty(&manifest)?)?;
            Ok(())
        }
    }

    pub fn bootstrap(model_root: &Path) -> Result<PathBuf> {
        let db_root = model_root.join("nilo_wave_brain").join("resonance_memory_db");
        let db = ResonanceMemoryDb::open(&db_root)?;
        let imported = if env_bool("NILO_RESONANCE_DB_IMPORT", true) { db.consolidate_from_nilo_wave_files(model_root)? } else { 0 };
        let report = db_root.join("RESONANCE_MEMORY_DB_STATUS.md");
        fs::write(&report, format!("# NILO v1 Resonance Memory DB\n\nstatus: active\nimported_or_seen: {}\nroot: {}\nquery: amplitude + phase resonance\n", imported, db_root.display()))?;
        Ok(report)
    }

    fn extract_text_candidate(line: &str) -> String {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
            for key in ["text", "content", "answer", "question", "prompt", "message", "claim", "name", "event"] {
                if let Some(s) = v.get(key).and_then(|x| x.as_str()) { if s.len() > 8 { return s.to_string(); } }
            }
            return v.to_string();
        }
        line.to_string()
    }

    fn text_to_wave(text: &str, dim: usize) -> (Vec<f32>, Vec<f32>, f32) {
        let dim = dim.max(32);
        let mut amp = vec![0.0f32; dim];
        let mut phase_x = vec![0.0f32; dim];
        let mut phase_y = vec![0.0f32; dim];
        let bytes = text.as_bytes();
        for (i, window) in bytes.windows(3).enumerate() {
            let h = fnv_hash(window) as usize;
            let idx = h % dim;
            let val = 1.0 + ((window[0] as f32 + window[1] as f32 + window[2] as f32) % 17.0) / 17.0;
            let theta = ((h as f32 % 6283.0) / 1000.0) + (i as f32 * 0.017);
            amp[idx] += val;
            phase_x[idx] += theta.cos();
            phase_y[idx] += theta.sin();
        }
        normalize(&mut amp);
        let mut phase = vec![0.0f32; dim];
        for i in 0..dim { phase[i] = phase_y[i].atan2(phase_x[i]); }
        let energy = wave_energy(&amp);
        (amp, phase, energy)
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        if n == 0 { return 0.0; }
        let mut dot = 0.0; let mut aa = 0.0; let mut bb = 0.0;
        for i in 0..n { dot += a[i]*b[i]; aa += a[i]*a[i]; bb += b[i]*b[i]; }
        if aa <= 0.0 || bb <= 0.0 { 0.0 } else { (dot / (aa.sqrt()*bb.sqrt())).clamp(-1.0, 1.0).max(0.0) }
    }

    fn phase_alignment(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        if n == 0 { return 0.0; }
        let mut sum = 0.0;
        for i in 0..n { sum += (a[i] - b[i]).cos(); }
        ((sum / n as f32) + 1.0) * 0.5
    }

    fn wave_energy(v: &[f32]) -> f32 { v.iter().map(|x| x*x).sum::<f32>().sqrt() }
    fn normalize(v: &mut [f32]) { let e = wave_energy(v); if e > 0.0 { for x in v { *x /= e; } } }
    fn normalize_text(s: &str) -> String { s.split_whitespace().collect::<Vec<_>>().join(" ").trim().chars().take(4096).collect() }
    fn source_quality(source: &str, text: &str) -> f32 {
        let mut q: f32 = 0.55;
        if source.contains("tensor_absorption") { q += 0.12; }
        if source.contains("validated") || source.contains("manifest") { q += 0.16; }
        if text.len() > 80 { q += 0.10; }
        if text.contains("error") || text.contains("failed") { q -= 0.12; }
        q.clamp(0.05, 1.0)
    }
    fn stable_id(source: &str, text: &str) -> String { format!("rx{:016x}", fnv_hash(format!("{}\n{}", source, text).as_bytes())) }
    fn fnv_hash(bytes: &[u8]) -> u64 { let mut h = 0xcbf29ce484222325u64; for b in bytes { h ^= *b as u64; h = h.wrapping_mul(0x100000001b3); } h }
    fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
    fn env_usize(key: &str, default: usize) -> usize { nilo_core::env_usize(key, default) }
    fn env_bool(key: &str, default: bool) -> bool { nilo_core::env_bool_default(key, default) }
}
