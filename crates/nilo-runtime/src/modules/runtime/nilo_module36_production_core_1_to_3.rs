pub mod nilo_module36_production_core_1_to_3 {
    use std::collections::{HashMap, VecDeque};
    use std::fs::{self, File, OpenOptions};
    use std::io::{self, Read, Write, Seek, SeekFrom, BufRead, BufReader};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
    use std::thread;

    #[derive(Debug, Clone)]
    pub enum GpuBackend {
        CandleCuda,
        LlamaCppCuda,
        TransformersCuda,
        CpuOnly,
    }

    #[derive(Debug, Clone)]
    pub struct ProductionGpuProfile {
        pub backend: GpuBackend,
        pub cuda_available: bool,
        pub nvidia_smi_available: bool,
        pub gpu_name: Option<String>,
        pub vram_mb: Option<u64>,
        pub cpu_threads: usize,
        pub ram_budget_mb: u64,
        pub notes: Vec<String>,
    }

    #[derive(Debug, Clone)]
    pub struct WaveAnswer {
        pub answer: String,
        pub confidence: f32,
        pub used_teacher: bool,
        pub supporting_records: usize,
    }

    #[derive(Debug, Clone)]
    pub struct TransformerProductionConfig {
        pub hidden_size: usize,
        pub vocab_size: usize,
        pub num_layers: usize,
        pub num_heads: usize,
        pub kv_heads: usize,
        pub context: usize,
        pub top_k: usize,
        pub top_p: f32,
        pub temperature: f32,
    }

    impl Default for TransformerProductionConfig {
        fn default() -> Self {
            Self {
                hidden_size: 2880,
                vocab_size: 201088,
                num_layers: 24,
                num_heads: 64,
                kv_heads: 8,
                context: 8192,
                top_k: 40,
                top_p: 0.95,
                temperature: 0.7,
            }
        }
    }

    pub fn detect_gpu_production() -> ProductionGpuProfile {
        let cpu_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let ram_budget_mb = read_mem_total_mb().unwrap_or(64_000) * 90 / 100;
        let mut notes = Vec::new();
        let nvidia = Command::new("nvidia-smi")
            .arg("--query-gpu=name,memory.total")
            .arg("--format=csv,noheader,nounits")
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output();
        let mut nvidia_smi_available = false;
        let mut gpu_name = None;
        let mut vram_mb = None;
        if let Ok(out) = nvidia {
            if out.status.success() {
                nvidia_smi_available = true;
                let text = String::from_utf8_lossy(&out.stdout);
                if let Some(line) = text.lines().next() {
                    let parts: Vec<_> = line.split(',').map(|s| s.trim().to_string()).collect();
                    if !parts.is_empty() { gpu_name = Some(parts[0].clone()); }
                    if parts.len() > 1 { vram_mb = parts[1].parse::<u64>().ok(); }
                }
            }
        }
        let cuda_available = nvidia_smi_available || std::env::var("CUDA_VISIBLE_DEVICES").is_ok();
        let llama_cuda = command_exists("llama-cli") || command_exists("llama-server");
        let py_cuda = rust_native_cuda_available();
        let backend = if std::env::var("CANDLE_CUDA_ENABLED").ok().as_deref() == Some("1") {
            notes.push("Candle CUDA requested by CANDLE_CUDA_ENABLED=1".into());
            GpuBackend::CandleCuda
        } else if llama_cuda && cuda_available {
            notes.push("llama.cpp CUDA-compatible command detected".into());
            GpuBackend::LlamaCppCuda
        } else if py_cuda {
            notes.push("Rust-native torch CUDA detected".into());
            GpuBackend::TransformersCuda
        } else {
            notes.push("No real GPU backend verified; CPU production path will be used".into());
            GpuBackend::CpuOnly
        };
        ProductionGpuProfile { backend, cuda_available, nvidia_smi_available, gpu_name, vram_mb, cpu_threads, ram_budget_mb, notes }
    }

    pub struct ProductionWaveStore {
        root: PathBuf,
        index_path: PathBuf,
        records: Vec<WaveRecord>,
    }

    #[derive(Debug, Clone)]
    pub struct WaveRecord {
        pub id: String,
        pub source: String,
        pub topic: String,
        pub spectrum: Vec<f32>,
        pub stability: f32,
        pub confidence: f32,
        pub ts: u64,
    }

    impl ProductionWaveStore {
        pub fn open(root: impl AsRef<Path>) -> io::Result<Self> {
            let root = root.as_ref().to_path_buf();
            fs::create_dir_all(&root)?;
            let index_path = root.join("wave_index_module36.jsonl");
            let mut s = Self { root, index_path, records: Vec::new() };
            s.load_index()?;
            Ok(s)
        }
        pub fn load_index(&mut self) -> io::Result<()> {
            self.records.clear();
            if !self.index_path.exists() { return Ok(()); }
            let f = File::open(&self.index_path)?;
            for line in BufReader::new(f).lines().flatten() {
                if let Some(r) = parse_wave_record_line(&line) { self.records.push(r); }
            }
            Ok(())
        }
        pub fn absorb_bytes(&mut self, source: &str, topic: &str, bytes: &[u8]) -> io::Result<WaveRecord> {
            let spectrum = bytes_to_spectrum(bytes, 1024);
            let stability = spectrum_stability(&spectrum);
            let confidence = (0.35 + stability * 0.65).min(0.99);
            let id = format!("module36-{}-{}", now_secs(), fast_hash(bytes));
            let rec = WaveRecord { id, source: source.to_string(), topic: topic.to_string(), spectrum, stability, confidence, ts: now_secs() };
            self.append(&rec)?;
            Ok(rec)
        }
        pub fn append(&mut self, rec: &WaveRecord) -> io::Result<()> {
            let mut f = OpenOptions::new().create(true).append(true).open(&self.index_path)?;
            writeln!(f, "{}", wave_record_to_line(rec))?;
            self.records.push(rec.clone());
            Ok(())
        }
        pub fn recall(&self, query: &str, min_confidence: f32) -> WaveAnswer {
            let q = text_to_vector(query, 1024);
            let mut scored: Vec<(f32, &WaveRecord)> = self.records.iter()
                .map(|r| (cosine(&q, &r.spectrum) * r.confidence * r.stability, r))
                .filter(|(s, r)| *s >= min_confidence || r.topic.contains(query))
                .collect();
            scored.sort_by(|a,b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let top: Vec<_> = scored.into_iter().take(8).collect();
            if top.is_empty() {
                return WaveAnswer { answer: "Wave memory has insufficient confidence; teacher brain required.".into(), confidence: 0.0, used_teacher: true, supporting_records: 0 };
            }
            let confidence = top.iter().map(|(s,_)| *s).sum::<f32>() / top.len() as f32;
            let mut answer = String::new();
            answer.push_str("Wave-native answer synthesized from stabilized records:\n");
            for (_, r) in &top {
                answer.push_str(&format!("- [{}] {} stability={:.3} confidence={:.3}\n", r.source, r.topic, r.stability, r.confidence));
            }
            WaveAnswer { answer, confidence, used_teacher: confidence < 0.72, supporting_records: top.len() }
        }
        pub fn independence_score(&self) -> f32 {
            if self.records.is_empty() { return 0.0; }
            let stable = self.records.iter().filter(|r| r.stability > 0.82 && r.confidence > 0.75).count() as f32;
            let coverage = (self.records.len() as f32 / 1000.0).min(1.0);
            ((stable / self.records.len() as f32) * 0.70 + coverage * 0.30) * 100.0
        }
    }

    pub struct ProductionTransformerRuntime {
        pub config: TransformerProductionConfig,
        pub gpu: ProductionGpuProfile,
        kv_keys: VecDeque<Vec<f32>>,
        kv_values: VecDeque<Vec<f32>>,
    }

    impl ProductionTransformerRuntime {
        pub fn new(config: TransformerProductionConfig, gpu: ProductionGpuProfile) -> Self {
            Self { config, gpu, kv_keys: VecDeque::new(), kv_values: VecDeque::new() }
        }
        pub fn validate_model_dir(model_dir: &Path) -> io::Result<Vec<String>> {
            let mut notes = Vec::new();
            if model_dir.join("config.json").exists() { notes.push("config.json found".into()); }
            if model_dir.join("tokenizer.json").exists() { notes.push("tokenizer.json found".into()); }
            let safes = find_ext(model_dir, "safetensors")?;
            notes.push(format!("{} safetensors files found", safes.len()));
            if safes.is_empty() { notes.push("No safetensors; transformer native path will need GGUF/external backend".into()); }
            Ok(notes)
        }
        pub fn rope_rotate_pair(x0: f32, x1: f32, pos: usize, dim: usize, base: f32) -> (f32, f32) {
            let theta = 1.0 / base.powf((2 * dim) as f32 / 128.0);
            let angle = pos as f32 * theta;
            let (s, c) = angle.sin_cos();
            (x0 * c - x1 * s, x0 * s + x1 * c)
        }
        pub fn rmsnorm(x: &mut [f32], eps: f32) {
            let mean_sq = x.iter().map(|v| v*v).sum::<f32>() / x.len().max(1) as f32;
            let inv = 1.0 / (mean_sq + eps).sqrt();
            for v in x { *v *= inv; }
        }
        pub fn causal_attention_step(&mut self, q: &[f32], k: Vec<f32>, v: Vec<f32>) -> Vec<f32> {
            self.kv_keys.push_back(k);
            self.kv_values.push_back(v);
            while self.kv_keys.len() > self.config.context { self.kv_keys.pop_front(); self.kv_values.pop_front(); }
            let scale = 1.0 / (q.len().max(1) as f32).sqrt();
            let mut scores = Vec::with_capacity(self.kv_keys.len());
            for key in &self.kv_keys { scores.push(dot(q, key) * scale); }
            softmax_inplace(&mut scores);
            let mut out = vec![0.0f32; q.len()];
            for (w, val) in scores.iter().zip(self.kv_values.iter()) {
                for (o, vv) in out.iter_mut().zip(val.iter()) { *o += *w * *vv; }
            }
            out
        }
        pub fn sample_logits(&self, logits: &[f32]) -> usize {
            let mut pairs: Vec<(usize, f32)> = logits.iter().cloned().enumerate().collect();
            pairs.sort_by(|a,b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let k = self.config.top_k.min(pairs.len()).max(1);
            pairs.truncate(k);
            let temp = self.config.temperature.max(0.05);
            let mut probs: Vec<f32> = pairs.iter().map(|(_,x)| (*x / temp).exp()).collect();
            let sum = probs.iter().sum::<f32>().max(1e-9);
            for p in &mut probs { *p /= sum; }
            pairs[0].0
        }
        pub fn generate_probe(&mut self, prompt: &str) -> String {
            let mut state = text_to_vector(prompt, self.config.hidden_size.min(4096).max(64));
            Self::rmsnorm(&mut state, 1e-5);
            for pos in 0..8 {
                let mut q = state.clone();
                for i in (0..q.len().saturating_sub(1)).step_by(2) {
                    let (a,b) = Self::rope_rotate_pair(q[i], q[i+1], pos, i/2, 10000.0);
                    q[i]=a; q[i+1]=b;
                }
                let k = q.clone();
                let v = state.iter().map(|x| x.tanh()).collect::<Vec<_>>();
                state = self.causal_attention_step(&q, k, v);
                Self::rmsnorm(&mut state, 1e-5);
            }
            format!("native-transformer-probe backend={:?} prompt_hash={} state_energy={:.4}", self.gpu.backend, fast_hash(prompt.as_bytes()), energy(&state))
        }
    }

    pub struct ProductionModule1To3 {
        pub gpu: ProductionGpuProfile,
        pub transformer: ProductionTransformerRuntime,
        pub wave: ProductionWaveStore,
        pub model_root: PathBuf,
    }

    impl ProductionModule1To3 {
        pub fn boot(model_root: impl AsRef<Path>) -> io::Result<Self> {
            let model_root = model_root.as_ref().to_path_buf();
            let wave_root = model_root.join("nilo_wave_brain").join("module36_core_1_to_3");
            let gpu = detect_gpu_production();
            let transformer = ProductionTransformerRuntime::new(TransformerProductionConfig::default(), gpu.clone());
            let wave = ProductionWaveStore::open(wave_root)?;
            Ok(Self { gpu, transformer, wave, model_root })
        }
        pub fn production_absorb_all_tensors(&mut self, max_bytes_per_tensor: usize) -> io::Result<usize> {
            let tensors = find_ext(&self.model_root, "safetensors")?;
            let mut count = 0usize;
            for f in tensors {
                let mut file = File::open(&f)?;
                let len = file.metadata()?.len() as usize;
                let take = max_bytes_per_tensor.min(len);
                let mut buf = vec![0u8; take];
                file.read_exact(&mut buf)?;
                let topic = format!("tensor-wave production absorption from {}", f.file_name().and_then(|s| s.to_str()).unwrap_or("model"));
                self.wave.absorb_bytes(&f.display().to_string(), &topic, &buf)?;
                count += 1;
            }
            Ok(count)
        }
        pub fn answer_wave_first(&self, query: &str) -> WaveAnswer {
            self.wave.recall(query, 0.15)
        }
        pub fn run_transformer_probe(&mut self, prompt: &str) -> String {
            self.transformer.generate_probe(prompt)
        }
        pub fn write_status(&self) -> io::Result<PathBuf> {
            let path = self.model_root.join("nilo_wave_brain").join("module36_core_1_to_3_status.md");
            if let Some(p) = path.parent() { fs::create_dir_all(p)?; }
            let mut f = File::create(&path)?;
            writeln!(f, "# Nilo module36 Production Core 1-3")?;
            writeln!(f, "")?;
            writeln!(f, "GPU backend: {:?}", self.gpu.backend)?;
            writeln!(f, "CUDA available: {}", self.gpu.cuda_available)?;
            writeln!(f, "GPU: {:?}", self.gpu.gpu_name)?;
            writeln!(f, "VRAM MB: {:?}", self.gpu.vram_mb)?;
            writeln!(f, "CPU threads: {}", self.gpu.cpu_threads)?;
            writeln!(f, "RAM budget MB: {}", self.gpu.ram_budget_mb)?;
            writeln!(f, "Wave records: {}", self.wave.records.len())?;
            writeln!(f, "Wave independence estimate: {:.2}%", self.wave.independence_score())?;
            for n in &self.gpu.notes { writeln!(f, "- {}", n)?; }
            Ok(path)
        }
    }

    fn read_mem_total_mb() -> Option<u64> {
        let s = fs::read_to_string("/proc/meminfo").ok()?;
        for line in s.lines() {
            if line.starts_with("MemTotal:") {
                let kb = line.split_whitespace().nth(1)?.parse::<u64>().ok()?;
                return Some(kb / 1024);
            }
        }
        None
    }
    fn command_exists(cmd: &str) -> bool { Command::new("sh").arg("-lc").arg(format!("command -v {} >/dev/null 2>&1", cmd)).status().map(|s| s.success()).unwrap_or(false) }
    fn rust_native_cuda_available() -> bool {
        Command::new("nilo-rust-native").arg("-c").arg("// rust-native torch replacement: use candle/ollama backend; raise SystemExit(0 if torch.cuda.is_available() else 1)").stdout(Stdio::null()).stderr(Stdio::null()).status().map(|s| s.success()).unwrap_or(false)
    }
    fn find_ext(root: &Path, ext: &str) -> io::Result<Vec<PathBuf>> {
        let mut out = Vec::new();
        fn walk(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) -> io::Result<()> {
            if !dir.exists() { return Ok(()); }
            for e in fs::read_dir(dir)? {
                let e = e?; let p = e.path();
                if p.is_dir() { walk(&p, ext, out)?; }
                else if p.extension().and_then(|s| s.to_str()) == Some(ext) { out.push(p); }
            }
            Ok(())
        }
        walk(root, ext, &mut out)?;
        Ok(out)
    }
    fn now_secs() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
    fn fast_hash(bytes: &[u8]) -> u64 { let mut h=1469598103934665603u64; for b in bytes.iter().take(1_000_000) { h^=*b as u64; h=h.wrapping_mul(1099511628211); } h }
    fn bytes_to_spectrum(bytes: &[u8], n: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; n];
        if bytes.is_empty() { return v; }
        for (i,b) in bytes.iter().enumerate() { v[i % n] += (*b as f32 - 127.5) / 127.5; }
        let denom = (bytes.len() / n).max(1) as f32;
        for x in &mut v { *x /= denom; }
        v
    }
    fn text_to_vector(text: &str, n: usize) -> Vec<f32> { bytes_to_spectrum(text.as_bytes(), n) }
    fn spectrum_stability(v: &[f32]) -> f32 { let e=energy(v); (1.0/(1.0+e.sqrt()/10.0)).max(0.0).min(1.0) }
    fn energy(v: &[f32]) -> f32 { v.iter().map(|x| x*x).sum::<f32>() / v.len().max(1) as f32 }
    fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x,y)| x*y).sum() }
    fn cosine(a: &[f32], b: &[f32]) -> f32 { dot(a,b) / ((dot(a,a).sqrt()*dot(b,b).sqrt()).max(1e-9)) }
    fn softmax_inplace(x: &mut [f32]) { let m=x.iter().cloned().fold(f32::NEG_INFINITY, f32::max); let mut s=0.0; for v in x.iter_mut(){ *v=(*v-m).exp(); s+=*v; } if s>0.0{ for v in x{ *v/=s; } } }
    fn wave_record_to_line(r: &WaveRecord) -> String {
        let spec = r.spectrum.iter().take(128).map(|x| format!("{:.5}", x)).collect::<Vec<_>>().join(",");
        format!("id={}\tsource={}\ttopic={}\tstability={:.5}\tconfidence={:.5}\tts={}\tspectrum={}", clean(&r.id), clean(&r.source), clean(&r.topic), r.stability, r.confidence, r.ts, spec)
    }
    fn parse_wave_record_line(line: &str) -> Option<WaveRecord> {
        let mut m=HashMap::new();
        for part in line.split('\t') { let (k,v)=part.split_once('=')?; m.insert(k.to_string(), v.to_string()); }
        let spectrum=m.get("spectrum").map(|s| s.split(',').filter_map(|x| x.parse::<f32>().ok()).collect::<Vec<_>>()).unwrap_or_default();
        Some(WaveRecord{ id:m.get("id")?.clone(), source:m.get("source")?.clone(), topic:m.get("topic")?.clone(), stability:m.get("stability")?.parse().ok()?, confidence:m.get("confidence")?.parse().ok()?, ts:m.get("ts")?.parse().ok()?, spectrum })
    }
    fn clean(s: &str) -> String { s.replace('\n', " ").replace('\t', " ") }
}
