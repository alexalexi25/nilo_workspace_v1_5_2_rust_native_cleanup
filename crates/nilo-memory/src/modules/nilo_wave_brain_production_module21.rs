pub mod nilo_wave_brain_production_module21 {
    use anyhow::{anyhow, Result};
    use memmap2::MmapMut;
    use walkdir::WalkDir;
    use serde::{Deserialize, Serialize};
    use std::collections::{HashMap, VecDeque};
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct HardwareBudget {
        pub cpu_threads: usize,
        pub ram_total_mb: u64,
        pub ram_budget_mb: u64,
        pub chunk_mb: usize,
        pub gpu_available: bool,
        pub gpu_name: Option<String>,
    }

    impl HardwareBudget {
        pub fn detect() -> Self {
            let cpu_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            let ram_total_mb = detect_ram_mb().unwrap_or(64 * 1024);
            let ram_budget_mb = ((ram_total_mb as f32) * 0.62).max(1024.0) as u64;
            let chunk_mb = std::env::var("NILO_CHUNK_MB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or_else(|| {
                    if ram_total_mb >= 128 * 1024 { 1024 }
                    else if ram_total_mb >= 64 * 1024 { 512 }
                    else if ram_total_mb >= 32 * 1024 { 256 }
                    else { 128 }
                });
            let gpu_name = detect_gpu_name();
            Self { cpu_threads, ram_total_mb, ram_budget_mb, chunk_mb, gpu_available: gpu_name.is_some(), gpu_name }
        }

        pub fn report(&self) -> String {
            format!(
                "CPU threads={} RAM total={}MB RAM budget={}MB chunk={}MB GPU={}",
                self.cpu_threads,
                self.ram_total_mb,
                self.ram_budget_mb,
                self.chunk_mb,
                self.gpu_name.clone().unwrap_or_else(|| "none".into())
            )
        }
    }

    fn detect_ram_mb() -> Option<u64> {
        let content = fs::read_to_string("/proc/meminfo").ok()?;
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                return Some(kb / 1024);
            }
        }
        None
    }

    fn detect_gpu_name() -> Option<String> {
        let out = Command::new("sh")
            .arg("-lc")
            .arg("command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader | head -n1")
            .output()
            .ok()?;
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() { return Some(s); }
        }
        None
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum TeacherKind {
        Safetensors,
        FluxDiffusers,
        VisionComponent,
        Gguf,
        Ollama,
        LlamaCpp,
        ExternalCommand,
        Unknown,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TeacherBrain {
        pub name: String,
        pub root: PathBuf,
        pub kind: TeacherKind,
        pub config_path: Option<PathBuf>,
        pub tokenizer_path: Option<PathBuf>,
        pub weight_files: Vec<PathBuf>,
        pub backend_command: Option<String>,
    }

    impl TeacherBrain {
        pub fn can_answer(&self) -> bool {
            self.backend_command.is_some()
                || matches!(self.kind, TeacherKind::Ollama | TeacherKind::LlamaCpp | TeacherKind::Gguf)
        }

        pub fn ask(&self, prompt: &str, timeout_secs: u64) -> Result<String> {
            if let Some(cmd) = &self.backend_command {
                return run_command_with_prompt(cmd, prompt, timeout_secs);
            }
            match self.kind {
                TeacherKind::Ollama => {
                    let model = self.name.clone();
                    run_command_with_prompt(&format!("ollama run {}", shell_escape(&model)), prompt, timeout_secs)
                }
                TeacherKind::LlamaCpp | TeacherKind::Gguf => {
                    let gguf = self.weight_files.iter().find(|p| ext_eq(p, "gguf"))
                        .ok_or_else(|| anyhow!("No GGUF file for llama.cpp backend"))?;
                    let cmd = format!("llama-cli -m {} -p - -n 256 --no-display-prompt", shell_escape_path(gguf));
                    run_command_with_prompt(&cmd, prompt, timeout_secs)
                }
                _ => Err(anyhow!("Teacher brain '{}' has no executable backend", self.name)),
            }
        }
    }

    pub struct BrainDiscovery;
    impl BrainDiscovery {
        pub fn discover(model_dir: &Path) -> Result<Vec<TeacherBrain>> {
            let scan_root = resolve_brain_scan_root(model_dir);
            let mut brains = Vec::<TeacherBrain>::new();
            if !scan_root.exists() { return Err(anyhow!("model_dir not found: {:?}", scan_root)); }

            let mut candidates = Vec::<PathBuf>::new();
            for entry in WalkDir::new(&scan_root).max_depth(5).into_iter().filter_map(|e| e.ok()) {
                if !entry.file_type().is_dir() { continue; }
                let dir = entry.path();
                if is_internal_nilo_dir(dir) { continue; }
                if is_brain_candidate_dir(dir) {
                    candidates.push(dir.to_path_buf());
                }
            }
            candidates.sort();
            candidates.dedup();

            for root in candidates {
                let config_path = first_existing(&root, &["config.json", "model_index.json", "scheduler_config.json"]);
                let tokenizer_path = first_existing(&root, &["tokenizer.json", "tokenizer_config.json", "vocab.json"]);
                let mut weight_files = collect_teacher_weight_files(&root);
                weight_files.sort();
                weight_files.dedup();
                if weight_files.is_empty() && config_path.is_none() && tokenizer_path.is_none() { continue; }

                let lname = root.to_string_lossy().to_ascii_lowercase();
                let kind = if lname.contains("flux") || root.join("model_index.json").exists() { TeacherKind::FluxDiffusers }
                    else if lname.contains("vae") || lname.contains("text_encoder") || lname.contains("transformer") || lname.contains("scheduler") { TeacherKind::VisionComponent }
                    else if weight_files.iter().any(|p| ext_eq(p, "gguf")) { TeacherKind::Gguf }
                    else if weight_files.iter().any(|p| ext_eq(p, "safetensors")) { TeacherKind::Safetensors }
                    else { TeacherKind::Unknown };

                let name = friendly_brain_name(&scan_root, &root);
                brains.push(TeacherBrain { name, root, kind, config_path, tokenizer_path, weight_files, backend_command: None });
            }

            if brains.is_empty() {
                let mut weight_files = Vec::new();
                collect_weights(&scan_root, &mut weight_files)?;
                if !weight_files.is_empty() {
                    brains.push(TeacherBrain {
                        name: scan_root.file_name().and_then(|s| s.to_str()).unwrap_or("model_dir").to_string(),
                        root: scan_root.clone(),
                        kind: TeacherKind::Safetensors,
                        config_path: scan_root.join("config.json").exists().then(|| scan_root.join("config.json")),
                        tokenizer_path: scan_root.join("tokenizer.json").exists().then(|| scan_root.join("tokenizer.json")),
                        weight_files,
                        backend_command: None,
                    });
                }
            }
            Ok(brains)
        }
    }

    fn resolve_brain_scan_root(input: &Path) -> PathBuf {
        if let Ok(force) = std::env::var("NILO_MODEL_ROOT") {
            let p = PathBuf::from(force);
            if p.exists() { return p; }
        }
        if input.file_name().and_then(|s| s.to_str()) == Some("model_dir") { return input.to_path_buf(); }
        if let Some(parent) = input.parent() {
            let sibling_signals = ["gptoss", "phi4", "archive.ito.gov.ir", "flux4b", "deepseek", "qwen", "gemma", "llama4"];
            let hits = sibling_signals.iter().filter(|name| parent.join(name).exists()).count();
            if hits >= 2 { return parent.to_path_buf(); }
        }
        input.to_path_buf()
    }

    fn is_internal_nilo_dir(dir: &Path) -> bool {
        let s = dir.to_string_lossy().to_ascii_lowercase();
        s.contains("nilo_wave_brain") || s.contains("nilo_extracted_weights") || s.contains("nilo_runtime_reports") || s.contains("target/") || s.ends_with("/target")
    }

    fn is_brain_candidate_dir(dir: &Path) -> bool {
        dir.join("config.json").exists()
            || dir.join("model_index.json").exists()
            || dir.join("model.safetensors.index.json").exists()
            || dir.join("scheduler_config.json").exists()
            || has_direct_weight_file(dir)
            || has_direct_tokenizer_file(dir)
    }

    fn has_direct_weight_file(dir: &Path) -> bool {
        fs::read_dir(dir).ok().into_iter().flat_map(|it| it.filter_map(|e| e.ok())).any(|e| {
            let p = e.path();
            p.is_file() && (ext_eq(&p, "safetensors") || ext_eq(&p, "gguf"))
        })
    }

    fn has_direct_tokenizer_file(dir: &Path) -> bool {
        ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"].iter().any(|n| dir.join(n).exists())
    }

    fn first_existing(root: &Path, names: &[&str]) -> Option<PathBuf> {
        names.iter().map(|n| root.join(n)).find(|p| p.exists())
    }

    fn collect_teacher_weight_files(root: &Path) -> Vec<PathBuf> {
        let recursive = root.join("model_index.json").exists() || root.to_string_lossy().to_ascii_lowercase().contains("flux4b");
        let max_depth = if recursive { 4 } else { 1 };
        WalkDir::new(root).max_depth(max_depth).into_iter().filter_map(|e| e.ok()).filter(|e| e.file_type().is_file()).map(|e| e.path().to_path_buf()).filter(|p| ext_eq(p, "safetensors") || ext_eq(p, "gguf")).collect()
    }

    fn friendly_brain_name(scan_root: &Path, root: &Path) -> String {
        let rel = root.strip_prefix(scan_root).unwrap_or(root);
        let mut name = rel.components().filter_map(|c| c.as_os_str().to_str()).filter(|s| !s.is_empty()).collect::<Vec<_>>().join("/");
        if name.is_empty() { name = root.file_name().and_then(|s| s.to_str()).unwrap_or("brain").to_string(); }
        name
    }

    fn collect_weights(root: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
        if !root.exists() { return Ok(()); }
        for entry in fs::read_dir(root)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_dir() { collect_weights(&path, out)?; }
            else if ext_eq(&path, "safetensors") || ext_eq(&path, "gguf") { out.push(path); }
        }
        Ok(())
    }

    fn ext_eq(path: &Path, ext: &str) -> bool {
        path.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case(ext)).unwrap_or(false)
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct WaveRecord {
        pub id: u64,
        pub source: String,
        pub topic: String,
        pub dims: usize,
        pub energy: f32,
        pub stability: f32,
        pub samples: Vec<f32>,
        pub created_unix: u64,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct StabilizationResult {
        pub topic: String,
        pub cycles: usize,
        pub final_stability: f32,
        pub teacher_consultations: usize,
        pub accepted: bool,
    }

    pub struct WaveBrainStore {
        path: PathBuf,
        index_path: PathBuf,
        mmap: MmapMut,
        record_bytes: usize,
        capacity: u64,
        next_id: u64,
    }

    impl WaveBrainStore {
        pub fn open(base_dir: &Path, capacity: u64, record_dims: usize) -> Result<Self> {
            fs::create_dir_all(base_dir)?;
            let path = base_dir.join("nilo_wave_brain.mmap");
            let index_path = base_dir.join("nilo_wave_brain.index.jsonl");
            let record_bytes = 8 + 4 + 4 + record_dims * 4;
            let total_len = capacity.saturating_mul(record_bytes as u64).max(record_bytes as u64);
            let file = OpenOptions::new().read(true).write(true).create(true).open(&path)?;
            file.set_len(total_len)?;
            let mmap = unsafe { MmapMut::map_mut(&file)? };
            let next_id = count_lines(&index_path).unwrap_or(0);
            Ok(Self { path, index_path, mmap, record_bytes, capacity, next_id })
        }

        pub fn append(&mut self, mut record: WaveRecord) -> Result<u64> {
            let id = self.next_id % self.capacity;
            record.id = self.next_id;
            let offset = (id as usize) * self.record_bytes;
            if offset + self.record_bytes > self.mmap.len() { return Err(anyhow!("wave mmap full")); }
            write_u64_le(&mut self.mmap[offset..offset+8], record.id);
            write_f32_le(&mut self.mmap[offset+8..offset+12], record.energy);
            write_f32_le(&mut self.mmap[offset+12..offset+16], record.stability);
            let mut pos = offset + 16;
            for i in 0..((self.record_bytes - 16) / 4) {
                let v = record.samples.get(i).copied().unwrap_or(0.0);
                write_f32_le(&mut self.mmap[pos..pos+4], v);
                pos += 4;
            }
            self.mmap.flush_async()?;
            let mut idx = OpenOptions::new().create(true).append(true).open(&self.index_path)?;
            writeln!(idx, "{}", serde_json::to_string(&record)?)?;
            self.next_id += 1;
            Ok(record.id)
        }

        pub fn search_by_topic(&self, topic: &str, top_k: usize) -> Result<Vec<WaveRecord>> {
            let text = fs::read_to_string(&self.index_path).unwrap_or_default();
            let mut scored = Vec::new();
            for line in text.lines() {
                if let Ok(rec) = serde_json::from_str::<WaveRecord>(line) {
                    let score = topic_score(topic, &rec.topic) * (rec.stability as f32 + 0.01);
                    if score > 0.0 { scored.push((score, rec)); }
                }
            }
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            Ok(scored.into_iter().take(top_k).map(|(_, r)| r).collect())
        }
    }

    fn count_lines(path: &Path) -> Option<u64> {
        let content = fs::read_to_string(path).ok()?;
        Some(content.lines().count() as u64)
    }

    fn write_u64_le(dst: &mut [u8], value: u64) { dst.copy_from_slice(&value.to_le_bytes()); }
    fn write_f32_le(dst: &mut [u8], value: f32) { dst.copy_from_slice(&value.to_le_bytes()); }

    pub struct TensorWaveExtractor {
        pub budget: HardwareBudget,
        pub sample_dims: usize,
    }

    impl TensorWaveExtractor {
        pub fn new(budget: HardwareBudget) -> Self { Self { budget, sample_dims: 512 } }

        pub fn ingest_teacher_weights(&self, teacher: &TeacherBrain, store: &mut WaveBrainStore) -> Result<usize> {
            let mut written = 0usize;
            for file in &teacher.weight_files {
                if ext_eq(file, "safetensors") || ext_eq(file, "gguf") {
                    written += self.file_to_wave_records(teacher, file, store)?;
                }
            }
            Ok(written)
        }

        fn file_to_wave_records(&self, teacher: &TeacherBrain, path: &Path, store: &mut WaveBrainStore) -> Result<usize> {
            let mut f = File::open(path)?;
            let file_len = f.metadata()?.len();
            let chunk = (self.budget.chunk_mb as u64 * 1024 * 1024).max(1024 * 1024);
            let mut offset = 0u64;
            let mut n = 0usize;
            while offset < file_len {
                let take = std::cmp::min(chunk, file_len - offset) as usize;
                f.seek(SeekFrom::Start(offset))?;
                let mut buf = vec![0u8; take];
                f.read_exact(&mut buf)?;
                let samples = bytes_to_wave_samples(&buf, self.sample_dims);
                let energy = wave_energy(&samples);
                let stability = estimate_stability(&samples);
                let topic = format!("{}:{}:{}", teacher.name, path.file_name().and_then(|s| s.to_str()).unwrap_or("weights"), offset / chunk);
                let record = WaveRecord {
                    id: 0,
                    source: path.to_string_lossy().to_string(),
                    topic,
                    dims: samples.len(),
                    energy,
                    stability,
                    samples,
                    created_unix: now_unix(),
                };
                store.append(record)?;
                n += 1;
                offset += take as u64;
            }
            Ok(n)
        }
    }

    fn bytes_to_wave_samples(bytes: &[u8], dims: usize) -> Vec<f32> {
        if bytes.is_empty() { return vec![0.0; dims]; }
        let stride = (bytes.len() / dims.max(1)).max(1);
        let mut raw = Vec::with_capacity(dims);
        for i in 0..dims {
            let start = i * stride;
            if start >= bytes.len() { raw.push(0.0); continue; }
            let end = std::cmp::min(start + stride, bytes.len());
            let sum: u64 = bytes[start..end].iter().map(|b| *b as u64).sum();
            let mean = sum as f32 / (end - start).max(1) as f32;
            raw.push((mean - 127.5) / 127.5);
        }
        haar_like_wave(&raw)
    }

    fn haar_like_wave(input: &[f32]) -> Vec<f32> {
        let mut out = input.to_vec();
        let mut n = out.len();
        let inv_sqrt2 = 0.70710677f32;
        let mut tmp = vec![0.0f32; out.len()];
        while n >= 2 {
            for i in 0..(n / 2) {
                let a = out[2 * i];
                let b = out[2 * i + 1];
                tmp[i] = (a + b) * inv_sqrt2;
                tmp[n / 2 + i] = (a - b) * inv_sqrt2;
            }
            out[..n].copy_from_slice(&tmp[..n]);
            n /= 2;
        }
        out
    }

    fn wave_energy(samples: &[f32]) -> f32 {
        samples.iter().map(|v| v * v).sum::<f32>() / samples.len().max(1) as f32
    }

    fn estimate_stability(samples: &[f32]) -> f32 {
        if samples.is_empty() { return 0.0; }
        let mean = samples.iter().sum::<f32>() / samples.len() as f32;
        let var = samples.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / samples.len() as f32;
        (1.0 / (1.0 + var.sqrt())).clamp(0.0, 1.0)
    }

    fn topic_score(a: &str, b: &str) -> f32 {
        let aa: std::collections::HashSet<_> = a.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|s| !s.is_empty()).map(|s| s.to_string()).collect();
        let bb: std::collections::HashSet<_> = b.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|s| !s.is_empty()).map(|s| s.to_string()).collect();
        if aa.is_empty() || bb.is_empty() { return 0.0; }
        let inter = aa.intersection(&bb).count() as f32;
        inter / ((aa.len() + bb.len()) as f32 - inter).max(1.0)
    }

    fn now_unix() -> u64 {
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct KnowledgeClaim {
        pub topic: String,
        pub claim: String,
        pub evidence: Vec<String>,
        pub confidence: f32,
        pub status: ClaimStatus,
        pub created_unix: u64,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum ClaimStatus { Draft, TeacherChecked, Stabilized, Rejected }

    pub struct TeacherConsultationEngine {
        pub teachers: Vec<TeacherBrain>,
        pub timeout_secs: u64,
    }

    impl TeacherConsultationEngine {
        pub fn answer_or_learn(&self, question: &str, store: &mut WaveBrainStore) -> Result<String> {
            let hits = store.search_by_topic(question, 5)?;
            if !hits.is_empty() && hits[0].stability > 0.72 {
                return Ok(format!("[WAVE-BRAIN] پاسخ از حافظه موجی پایدار: {} | stability={:.3}", hits[0].topic, hits[0].stability));
            }
            let mut evidence = Vec::new();
            for teacher in &self.teachers {
                if !teacher.can_answer() { continue; }
                match teacher.ask(question, self.timeout_secs) {
                    Ok(ans) if !ans.trim().is_empty() => evidence.push(format!("{}: {}", teacher.name, ans.trim())),
                    Ok(_) => {}
                    Err(e) => evidence.push(format!("{}: ERROR {}", teacher.name, e)),
                }
                if evidence.len() >= 3 { break; }
            }
            if evidence.is_empty() { return Ok("نمی‌دانم؛ هیچ teacher backend فعالی جواب نداد.".to_string()); }
            let merged = evidence.join("\n---\n");
            let samples = text_to_wave(&merged, 512);
            let rec = WaveRecord {
                id: 0,
                source: "teacher_consultation".into(),
                topic: question.to_string(),
                dims: samples.len(),
                energy: wave_energy(&samples),
                stability: estimate_stability(&samples),
                samples,
                created_unix: now_unix(),
            };
            store.append(rec)?;
            Ok(format!("[TEACHER→WAVE] پاسخ از مغزهای معلم گرفته و در حافظه موجی ذخیره شد:\n{}", merged))
        }
    }

    fn text_to_wave(text: &str, dims: usize) -> Vec<f32> { bytes_to_wave_samples(text.as_bytes(), dims) }

    pub struct WaveStabilizationEngine {
        pub max_cycles: usize,
        pub target_stability: f32,
    }

    impl Default for WaveStabilizationEngine {
        fn default() -> Self { Self { max_cycles: 12, target_stability: 0.86 } }
    }

    impl WaveStabilizationEngine {
        pub fn stabilize_topic(&self, topic: &str, teachers: &[TeacherBrain], store: &mut WaveBrainStore) -> Result<StabilizationResult> {
            let mut teacher_consultations = 0usize;
            let mut current_samples = text_to_wave(topic, 512);
            let mut final_stability = estimate_stability(&current_samples);
            for cycle in 0..self.max_cycles {
                if final_stability >= self.target_stability { return Ok(StabilizationResult { topic: topic.into(), cycles: cycle, final_stability, teacher_consultations, accepted: true }); }
                for teacher in teachers.iter().filter(|t| t.can_answer()).take(2) {
                    let prompt = format!("برای تثبیت علمی و دقیق این موضوع، خلاصه معتبر بده: {}", topic);
                    if let Ok(ans) = teacher.ask(&prompt, 45) {
                        teacher_consultations += 1;
                        let teacher_wave = text_to_wave(&ans, 512);
                        blend_in_place(&mut current_samples, &teacher_wave, 0.35);
                    }
                }
                smooth_wave(&mut current_samples);
                final_stability = estimate_stability(&current_samples);
            }
            let rec = WaveRecord { id: 0, source: "stabilization_loop".into(), topic: topic.into(), dims: current_samples.len(), energy: wave_energy(&current_samples), stability: final_stability, samples: current_samples, created_unix: now_unix() };
            store.append(rec)?;
            Ok(StabilizationResult { topic: topic.into(), cycles: self.max_cycles, final_stability, teacher_consultations, accepted: final_stability >= self.target_stability })
        }
    }

    fn blend_in_place(a: &mut [f32], b: &[f32], weight_b: f32) {
        let wa = 1.0 - weight_b;
        for (i, av) in a.iter_mut().enumerate() {
            let bv = b.get(i).copied().unwrap_or(0.0);
            *av = *av * wa + bv * weight_b;
        }
    }

    fn smooth_wave(w: &mut [f32]) {
        if w.len() < 3 { return; }
        let prev = w.to_vec();
        for i in 1..w.len()-1 { w[i] = prev[i-1] * 0.25 + prev[i] * 0.5 + prev[i+1] * 0.25; }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct LabExperiment {
        pub id: u64,
        pub hypothesis: String,
        pub evidence: Vec<String>,
        pub status: String,
        pub confidence: f32,
    }

    pub struct DreamMeditationResearchLab {
        pub lab_path: PathBuf,
        pub max_hypotheses_per_cycle: usize,
    }

    impl DreamMeditationResearchLab {
        pub fn new(base_dir: &Path) -> Result<Self> {
            fs::create_dir_all(base_dir)?;
            Ok(Self { lab_path: base_dir.join("nilo_research_lab.jsonl"), max_hypotheses_per_cycle: 8 })
        }

        pub fn dream_cycle(&self, store: &WaveBrainStore, teachers: &[TeacherBrain]) -> Result<Vec<LabExperiment>> {
            let seeds = store.search_by_topic("model tensor wave knowledge memory", self.max_hypotheses_per_cycle)?;
            let mut experiments = Vec::new();
            for (i, seed) in seeds.iter().enumerate() {
                let hypothesis = format!("اگر الگوی موجی '{}' با موضوعات هم‌انرژی ترکیب شود، مفهوم تازه‌ای قابل آزمون ایجاد می‌شود.", seed.topic);
                let mut evidence = Vec::new();
                for teacher in teachers.iter().filter(|t| t.can_answer()).take(2) {
                    let prompt = format!("این فرضیه را علمی نقد کن و فقط شواهد/اشکالات را بگو: {}", hypothesis);
                    if let Ok(ans) = teacher.ask(&prompt, 45) { evidence.push(format!("{}: {}", teacher.name, ans)); }
                }
                let confidence = if evidence.is_empty() { 0.15 } else { 0.45 + 0.15 * evidence.len() as f32 };
                experiments.push(LabExperiment { id: now_unix() + i as u64, hypothesis, evidence, status: if confidence > 0.7 { "candidate".into() } else { "draft".into() }, confidence: confidence.min(0.95) });
            }
            self.persist(&experiments)?;
            Ok(experiments)
        }

        fn persist(&self, experiments: &[LabExperiment]) -> Result<()> {
            let mut f = OpenOptions::new().create(true).append(true).open(&self.lab_path)?;
            for e in experiments { writeln!(f, "{}", serde_json::to_string(e)?)?; }
            Ok(())
        }
    }

    pub struct SelfCodeAuditor {
        pub project_root: PathBuf,
        pub patch_dir: PathBuf,
    }

    impl SelfCodeAuditor {
        pub fn new(project_root: &Path) -> Result<Self> {
            let patch_dir = project_root.join("nilo_pending_patches");
            fs::create_dir_all(&patch_dir)?;
            Ok(Self { project_root: project_root.into(), patch_dir })
        }

        pub fn audit(&self) -> Result<String> {
            let src = self.project_root.join("src/main.rs");
            let code = fs::read_to_string(&src)?;
            let mut findings = Vec::new();
            if code.contains("TASK") { findings.push("TASK markers remain".to_string()); }
            if code.contains("unwrap()") { findings.push("unwrap() found; replace with Result handling where possible".to_string()); }
            if code.contains("Command::new(\"sh\")") { findings.push("shell command usage found; keep sandbox allowlist strict".to_string()); }
            if code.len() > 900_000 { findings.push("main.rs is very large; split into modules before production deployment".to_string()); }
            if findings.is_empty() { findings.push("No obvious static issue found by lightweight auditor".to_string()); }
            let report = findings.iter().map(|f| format!("- {}", f)).collect::<Vec<_>>().join("\n");
            let path = self.patch_dir.join(format!("audit_{}.md", now_unix()));
            fs::write(&path, &report)?;
            Ok(format!("Self-audit saved to {:?}\n{}", path, report))
        }

        pub fn propose_patch_file(&self, filename: &str, content: &str) -> Result<PathBuf> {
            let safe_name = filename.replace('/', "_").replace('\\', "_");
            let path = self.patch_dir.join(format!("{}_{}.patch.txt", now_unix(), safe_name));
            fs::write(&path, content)?;
            Ok(path)
        }

        pub fn apply_approved_patch(&self, patch_path: &Path, target_relative: &str) -> Result<String> {
            let target = self.project_root.join(target_relative);
            if !target.starts_with(&self.project_root) { return Err(anyhow!("target outside project root")); }
            let backup = target.with_extension(format!("bak.{}", now_unix()));
            if target.exists() { fs::copy(&target, &backup)?; }
            let content = fs::read_to_string(patch_path)?;
            fs::write(&target, content)?;
            let check = Command::new("cargo").arg("check").current_dir(&self.project_root).output();
            match check {
                Ok(out) if out.status.success() => Ok(format!("Patch applied and cargo check passed. backup={:?}", backup)),
                Ok(out) => {
                    if backup.exists() { fs::copy(&backup, &target)?; }
                    Err(anyhow!("cargo check failed; rollback applied:\n{}", String::from_utf8_lossy(&out.stderr)))
                }
                Err(e) => {
                    if backup.exists() { fs::copy(&backup, &target)?; }
                    Err(anyhow!("failed to run cargo check; rollback applied: {}", e))
                }
            }
        }
    }

    pub struct ProductionBrainCycle {
        pub budget: HardwareBudget,
        pub teachers: Vec<TeacherBrain>,
        pub store: WaveBrainStore,
        pub extractor: TensorWaveExtractor,
        pub stabilizer: WaveStabilizationEngine,
        pub lab: DreamMeditationResearchLab,
    }

    impl ProductionBrainCycle {
        pub fn boot(model_dir: &Path, data_dir: &Path) -> Result<Self> {
            let budget = HardwareBudget::detect();
            let mut teachers = BrainDiscovery::discover(model_dir)?;
            attach_environment_backends(&mut teachers);
            let store = WaveBrainStore::open(data_dir, 1_000_000, 512)?;
            let extractor = TensorWaveExtractor::new(budget.clone());
            let stabilizer = WaveStabilizationEngine::default();
            let lab = DreamMeditationResearchLab::new(data_dir)?;
            Ok(Self { budget, teachers, store, extractor, stabilizer, lab })
        }

        pub fn absorb_all_teacher_brains(&mut self) -> Result<String> {
            let mut total_records = 0usize;
            for teacher in &self.teachers {
                total_records += self.extractor.ingest_teacher_weights(teacher, &mut self.store)?;
            }
            Ok(format!("Absorbed {} wave records from {} teacher brain(s). {}", total_records, self.teachers.len(), self.budget.report()))
        }

        pub fn ask(&mut self, question: &str) -> Result<String> {
            let engine = TeacherConsultationEngine { teachers: self.teachers.clone(), timeout_secs: 60 };
            engine.answer_or_learn(question, &mut self.store)
        }

        pub fn stabilize(&mut self, topic: &str) -> Result<StabilizationResult> {
            self.stabilizer.stabilize_topic(topic, &self.teachers, &mut self.store)
        }

        pub fn dream_and_research(&self) -> Result<Vec<LabExperiment>> {
            self.lab.dream_cycle(&self.store, &self.teachers)
        }
    }

    fn attach_environment_backends(teachers: &mut [TeacherBrain]) {
        let external = std::env::var("NILO_INFER_CMD").ok();
        let vision_external = std::env::var("NILO_VISION_INFER_CMD").ok();
        for t in teachers.iter_mut() {
            if t.backend_command.is_none() {
                if matches!(t.kind, TeacherKind::FluxDiffusers | TeacherKind::VisionComponent) {
                    t.backend_command = vision_external.clone().or_else(|| external.clone());
                } else {
                    t.backend_command = external.clone();
                }
            }
            if matches!(t.kind, TeacherKind::Gguf) && command_exists("llama-cli") { t.kind = TeacherKind::LlamaCpp; }
        }
        if command_exists("ollama") {
        }
    }

    fn command_exists(cmd: &str) -> bool {
        Command::new("sh").arg("-lc").arg(format!("command -v {} >/dev/null 2>&1", shell_escape(cmd))).status().map(|s| s.success()).unwrap_or(false)
    }

    fn run_command_with_prompt(command_line: &str, prompt: &str, timeout_secs: u64) -> Result<String> {
        let mut child = Command::new("sh")
            .arg("-lc")
            .arg(command_line)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        if let Some(stdin) = child.stdin.as_mut() { stdin.write_all(prompt.as_bytes())?; }
        let start = std::time::Instant::now();
        loop {
            if start.elapsed() > Duration::from_secs(timeout_secs) {
                let _ = child.kill();
                return Err(anyhow!("command timed out after {}s", timeout_secs));
            }
            if let Some(status) = child.try_wait()? {
                let output = child.wait_with_output()?;
                if !status.success() {
                    return Err(anyhow!("backend failed: {}", String::from_utf8_lossy(&output.stderr)));
                }
                return Ok(String::from_utf8_lossy(&output.stdout).to_string());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn shell_escape(s: &str) -> String { format!("'{}'", s.replace('\'', "'\\''")) }
    fn shell_escape_path(p: &Path) -> String { shell_escape(&p.to_string_lossy()) }

    pub fn production_status(model_dir: &Path, data_dir: &Path) -> Result<String> {
        let cycle = ProductionBrainCycle::boot(model_dir, data_dir)?;
        let mut out = String::new();
        out.push_str("NILO NiloModule21 PRODUCTION WAVE BRAIN STATUS\n");
        out.push_str(&format!("Hardware: {}\n", cycle.budget.report()));
        out.push_str(&format!("Teacher brains: {}\n", cycle.teachers.len()));
        for t in &cycle.teachers {
            out.push_str(&format!("- {} kind={:?} weights={} executable={}\n", t.name, t.kind, t.weight_files.len(), t.can_answer()));
        }
        out.push_str("Capabilities: resource-control, teacher-query, chunked-weight-to-wave, stabilization-loop, dream-lab, self-audit hooks\n");
        Ok(out)
    }
}
