
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WavePattern {
    pub id: String,
    pub namespace: String,
    pub source: String,
    pub text: String,
    pub amplitude: Vec<f32>,
    pub phase: Vec<f32>,
    pub frequency: f32,
    pub energy: f32,
    pub quality: f32,
    pub created_unix: u64,
    pub metadata: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResonanceHit {
    pub id: String,
    pub score: f32,
    pub phase_score: f32,
    pub amplitude_score: f32,
    pub quality: f32,
    pub text: String,
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DbManifest {
    pub version: String,
    pub records: usize,
    pub namespaces: Vec<String>,
    pub last_compacted_unix: u64,
}

#[derive(Debug, Clone)]
pub struct ResonanceDb {
    root: PathBuf,
    data_file: PathBuf,
    manifest_file: PathBuf,
    dim: usize,
}

impl ResonanceDb {
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        let data_file = root.join("segments").join("wave_patterns.jsonl");
        let manifest_file = root.join("manifest.json");
        if let Some(p) = data_file.parent() { fs::create_dir_all(p)?; }
        if !data_file.exists() { File::create(&data_file)?; }
        let db = Self { root, data_file, manifest_file, dim: 256 };
        db.write_manifest(false)?;
        Ok(db)
    }

    pub fn path(&self) -> &Path { &self.root }

    pub fn encode_text(&self, text: &str, namespace: &str, source: &str, quality: f32, metadata: serde_json::Value) -> WavePattern {
        let tokens = tokenize(text);
        let mut amp = vec![0.0f32; self.dim];
        let mut phase = vec![0.0f32; self.dim];
        for (i, tok) in tokens.iter().enumerate() {
            let h = hash64(tok);
            let idx = (h as usize) % self.dim;
            let sign = if (h >> 8) & 1 == 0 { 1.0 } else { -1.0 };
            let local_phase = (((h >> 16) % 6283) as f32) / 1000.0;
            let weight = 1.0 + ((i % 13) as f32) * 0.015;
            amp[idx] += sign * weight;
            phase[idx] += local_phase.sin() * weight;
        }
        normalize(&mut amp);
        normalize(&mut phase);
        let energy = amp.iter().map(|v| v * v).sum::<f32>().sqrt();
        let id = content_id(namespace, source, text);
        WavePattern {
            id,
            namespace: namespace.to_string(),
            source: source.to_string(),
            text: text.to_string(),
            amplitude: amp,
            phase,
            frequency: estimate_frequency(text),
            energy,
            quality: quality.clamp(0.0, 1.0),
            created_unix: now_unix(),
            metadata,
        }
    }

    pub fn insert_text(&self, namespace: &str, source: &str, text: &str, quality: f32, metadata: serde_json::Value) -> Result<bool> {
        let pattern = self.encode_text(text, namespace, source, quality, metadata);
        self.insert(pattern)
    }

    pub fn insert(&self, pattern: WavePattern) -> Result<bool> {
        let existing = self.id_set()?;
        if existing.contains(&pattern.id) { return Ok(false); }
        let mut f = OpenOptions::new().create(true).append(true).open(&self.data_file)?;
        writeln!(f, "{}", serde_json::to_string(&pattern)?)?;
        self.write_manifest(false)?;
        Ok(true)
    }

    pub fn query_text(&self, namespace: Option<&str>, text: &str, limit: usize) -> Result<Vec<ResonanceHit>> {
        let q = self.encode_text(text, namespace.unwrap_or("*"), "query", 1.0, serde_json::json!({}));
        self.query(namespace, &q, limit)
    }

    pub fn query(&self, namespace: Option<&str>, query: &WavePattern, limit: usize) -> Result<Vec<ResonanceHit>> {
        let mut hits = Vec::new();
        for rec in self.iter()? {
            if let Some(ns) = namespace {
                if rec.namespace != ns { continue; }
            }
            let amplitude_score = cosine(&query.amplitude, &rec.amplitude);
            let phase_score = cosine(&query.phase, &rec.phase);
            let freq_score = 1.0 - ((query.frequency - rec.frequency).abs() / 10.0).min(1.0);
            let score = (amplitude_score * 0.55 + phase_score * 0.30 + freq_score * 0.10 + rec.quality * 0.05).clamp(-1.0, 1.0);
            hits.push(ResonanceHit {
                id: rec.id,
                score,
                phase_score,
                amplitude_score,
                quality: rec.quality,
                text: rec.text,
                source: rec.source,
            });
        }
        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(limit);
        Ok(hits)
    }

    pub fn compact(&self) -> Result<usize> {
        let mut best: HashMap<String, WavePattern> = HashMap::new();
        for rec in self.iter()? {
            match best.get(&rec.id) {
                Some(prev) if prev.quality >= rec.quality => {}
                _ => { best.insert(rec.id.clone(), rec); }
            }
        }
        let tmp = self.data_file.with_extension("jsonl.tmp");
        let mut f = File::create(&tmp)?;
        let mut values: Vec<_> = best.into_values().collect();
        values.sort_by(|a, b| a.namespace.cmp(&b.namespace).then(a.source.cmp(&b.source)));
        for rec in &values {
            writeln!(f, "{}", serde_json::to_string(rec)?)?;
        }
        fs::rename(tmp, &self.data_file)?;
        self.write_manifest(true)?;
        Ok(values.len())
    }

    pub fn iter(&self) -> Result<Vec<WavePattern>> {
        let f = File::open(&self.data_file)?;
        let reader = BufReader::new(f);
        let mut out = Vec::new();
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() { continue; }
            if let Ok(rec) = serde_json::from_str::<WavePattern>(&line) {
                out.push(rec);
            }
        }
        Ok(out)
    }

    fn id_set(&self) -> Result<HashSet<String>> {
        Ok(self.iter()?.into_iter().map(|r| r.id).collect())
    }

    fn write_manifest(&self, compacted: bool) -> Result<()> {
        let records = self.iter().unwrap_or_default();
        let mut ns: Vec<String> = records.iter().map(|r| r.namespace.clone()).collect();
        ns.sort();
        ns.dedup();
        let manifest = DbManifest {
            version: "nilo-resonance-db-rust-v1".to_string(),
            records: records.len(),
            namespaces: ns,
            last_compacted_unix: if compacted { now_unix() } else { 0 },
        };
        fs::write(&self.manifest_file, serde_json::to_string_pretty(&manifest)?)?;
        Ok(())
    }
}

pub fn bootstrap_default_resonance_db(model_root: impl AsRef<Path>) -> Result<PathBuf> {
    let db_root = model_root.as_ref().join("nilo_wave_brain").join("resonance_memory_db");
    let db = ResonanceDb::open(&db_root)?;
    let _ = db.insert_text(
        "system",
        "bootstrap",
        "NILO resonance memory database is active. It stores amplitude and phase wave patterns with quality, dedupe, compact and resonance query.",
        0.95,
        serde_json::json!({"kind":"bootstrap"})
    )?;
    Ok(db_root)
}

fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_lowercase())
        .collect()
}

fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for x in v { *x /= norm; }
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 { return 0.0; }
    let mut dot = 0.0;
    let mut aa = 0.0;
    let mut bb = 0.0;
    for i in 0..n {
        dot += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
    }
    if aa <= 1e-6 || bb <= 1e-6 { 0.0 } else { dot / (aa.sqrt() * bb.sqrt()) }
}

fn estimate_frequency(text: &str) -> f32 {
    let len = text.chars().count().max(1) as f32;
    let unique = text.chars().collect::<std::collections::HashSet<_>>().len() as f32;
    (unique / len * 10.0).clamp(0.1, 10.0)
}

fn content_id(namespace: &str, source: &str, text: &str) -> String {
    format!("{:016x}", hash64(&format!("{namespace}\n{source}\n{text}")))
}

fn hash64<T: Hash + ?Sized>(v: &T) -> u64 {
    let mut h = fxhash::FxHasher64::default();
    v.hash(&mut h);
    h.finish()
}

fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}
