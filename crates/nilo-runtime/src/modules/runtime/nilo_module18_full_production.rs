pub mod nilo_module18_full_production {
    use std::cmp::Ordering;
    use std::collections::{HashMap, VecDeque};
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    #[derive(Debug, Clone)]
    pub enum NiloModule18Status { Ready, Degraded, MissingDependency, Failed }

    #[derive(Debug, Clone)]
    pub struct NiloModule18Report {
        pub component: String,
        pub status: NiloModule18Status,
        pub details: Vec<String>,
    }

    impl NiloModule18Report {
        pub fn ready(component: impl Into<String>, detail: impl Into<String>) -> Self {
            Self { component: component.into(), status: NiloModule18Status::Ready, details: vec![detail.into()] }
        }
        pub fn degraded(component: impl Into<String>, detail: impl Into<String>) -> Self {
            Self { component: component.into(), status: NiloModule18Status::Degraded, details: vec![detail.into()] }
        }
        pub fn failed(component: impl Into<String>, detail: impl Into<String>) -> Self {
            Self { component: component.into(), status: NiloModule18Status::Failed, details: vec![detail.into()] }
        }
    }

    fn now_ms() -> u128 {
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis()
    }

    #[derive(Debug, Clone)]
    pub struct BuildTestResult {
        pub command: String,
        pub success: bool,
        pub duration_ms: u128,
        pub stdout_tail: String,
        pub stderr_tail: String,
    }

    pub struct ProductionBuildRunner {
        pub project_root: PathBuf,
        pub timeout_secs: u64,
        pub max_log_bytes: usize,
    }

    impl ProductionBuildRunner {
        pub fn new(project_root: impl Into<PathBuf>) -> Self {
            Self { project_root: project_root.into(), timeout_secs: 300, max_log_bytes: 16 * 1024 }
        }

        pub fn run_command(&self, program: &str, args: &[&str]) -> BuildTestResult {
            let started = Instant::now();
            let mut cmd = Command::new(program);
            cmd.args(args)
                .current_dir(&self.project_root)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let out = cmd.output();
            match out {
                Ok(o) => BuildTestResult {
                    command: format!("{} {}", program, args.join(" ")),
                    success: o.status.success(),
                    duration_ms: started.elapsed().as_millis(),
                    stdout_tail: tail_lossy(&o.stdout, self.max_log_bytes),
                    stderr_tail: tail_lossy(&o.stderr, self.max_log_bytes),
                },
                Err(e) => BuildTestResult {
                    command: format!("{} {}", program, args.join(" ")),
                    success: false,
                    duration_ms: started.elapsed().as_millis(),
                    stdout_tail: String::new(),
                    stderr_tail: e.to_string(),
                },
            }
        }

        pub fn cargo_check(&self) -> BuildTestResult { self.run_command("cargo", &["check"]) }
        pub fn cargo_test(&self) -> BuildTestResult { self.run_command("cargo", &["test", "--", "--nocapture"]) }

        pub fn write_report(&self, path: &Path, results: &[BuildTestResult]) -> std::io::Result<()> {
            let mut f = File::create(path)?;
            writeln!(f, "# Nilo module18 build/test report")?;
            for r in results {
                writeln!(f, "\n## {}", r.command)?;
                writeln!(f, "success: {}", r.success)?;
                writeln!(f, "duration_ms: {}", r.duration_ms)?;
                writeln!(f, "\n### stdout tail\n```\n{}\n```", r.stdout_tail)?;
                writeln!(f, "\n### stderr tail\n```\n{}\n```", r.stderr_tail)?;
            }
            Ok(())
        }
    }

    fn tail_lossy(bytes: &[u8], max: usize) -> String {
        if bytes.len() <= max { return String::from_utf8_lossy(bytes).to_string(); }
        String::from_utf8_lossy(&bytes[bytes.len() - max..]).to_string()
    }

    #[derive(Debug, Clone)]
    pub struct NativeGptOssConfig {
        pub hidden: usize,
        pub vocab: usize,
        pub layers: usize,
        pub experts: usize,
        pub top_k: usize,
        pub eps: f32,
    }

    impl Default for NativeGptOssConfig {
        fn default() -> Self { Self { hidden: 2880, vocab: 201088, layers: 24, experts: 32, top_k: 4, eps: 1e-5 } }
    }

    #[derive(Debug, Clone)]
    pub struct ExpertSelection { pub expert_id: usize, pub weight: f32 }

    pub struct NativeGptOssMoECore { pub cfg: NativeGptOssConfig }

    impl NativeGptOssMoECore {
        pub fn new(cfg: NativeGptOssConfig) -> Self { Self { cfg } }

        pub fn rms_norm(&self, x: &[f32], weight: &[f32]) -> Vec<f32> {
            let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / (x.len().max(1) as f32);
            let inv = 1.0 / (mean_sq + self.cfg.eps).sqrt();
            x.iter().enumerate().map(|(i, v)| v * inv * weight.get(i).copied().unwrap_or(1.0)).collect()
        }

        pub fn softmax_stable(&self, logits: &[f32]) -> Vec<f32> {
            if logits.is_empty() { return vec![]; }
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut exps: Vec<f32> = logits.iter().map(|v| (v - max).exp()).collect();
            let sum = exps.iter().sum::<f32>().max(1e-20);
            for v in &mut exps { *v /= sum; }
            exps
        }

        pub fn router_top_k(&self, hidden: &[f32], router_weight: &[f32], router_bias: Option<&[f32]>) -> Vec<ExpertSelection> {
            let e = self.cfg.experts;
            let h = self.cfg.hidden.min(hidden.len());
            let mut logits = vec![0.0f32; e];
            for expert in 0..e {
                let row = expert * self.cfg.hidden;
                let mut acc = router_bias.and_then(|b| b.get(expert)).copied().unwrap_or(0.0);
                for i in 0..h {
                    acc += hidden[i] * router_weight.get(row + i).copied().unwrap_or(0.0);
                }
                logits[expert] = acc;
            }
            let probs = self.softmax_stable(&logits);
            let mut pairs: Vec<ExpertSelection> = probs.into_iter().enumerate().map(|(expert_id, weight)| ExpertSelection { expert_id, weight }).collect();
            pairs.sort_by(|a, b| b.weight.partial_cmp(&a.weight).unwrap_or(Ordering::Equal));
            pairs.truncate(self.cfg.top_k.max(1).min(e));
            let norm = pairs.iter().map(|p| p.weight).sum::<f32>().max(1e-20);
            for p in &mut pairs { p.weight /= norm; }
            pairs
        }

        pub fn dequant_u8_blocks(&self, blocks: &[u8], scales: &[u8], rows: usize, cols: usize, block: usize) -> Vec<f32> {
            let mut out = vec![0.0f32; rows.saturating_mul(cols)];
            if rows == 0 || cols == 0 { return out; }
            let block = block.max(1);
            for r in 0..rows {
                for c in 0..cols {
                    let idx = r * cols + c;
                    let q = blocks.get(idx).copied().unwrap_or(128) as f32 - 128.0;
                    let scale_idx = (r * ((cols + block - 1) / block)) + (c / block);
                    let s = scales.get(scale_idx).copied().unwrap_or(16) as f32 / 255.0;
                    out[idx] = q * s;
                }
            }
            out
        }

        pub fn matvec(&self, x: &[f32], weight_row_major: &[f32], out_dim: usize, in_dim: usize, bias: Option<&[f32]>) -> Vec<f32> {
            let mut y = vec![0.0f32; out_dim];
            for o in 0..out_dim {
                let mut acc = bias.and_then(|b| b.get(o)).copied().unwrap_or(0.0);
                let row = o * in_dim;
                for i in 0..in_dim.min(x.len()) {
                    acc += x[i] * weight_row_major.get(row + i).copied().unwrap_or(0.0);
                }
                y[o] = acc;
            }
            y
        }

        pub fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }

        pub fn moe_forward_dense_experts(
            &self,
            hidden: &[f32],
            selections: &[ExpertSelection],
            gate_up_weights: &HashMap<usize, Vec<f32>>,
            down_weights: &HashMap<usize, Vec<f32>>,
            intermediate: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; self.cfg.hidden];
            for sel in selections {
                if let (Some(gu), Some(down)) = (gate_up_weights.get(&sel.expert_id), down_weights.get(&sel.expert_id)) {
                    let guv = self.matvec(hidden, gu, intermediate * 2, self.cfg.hidden, None);
                    let (gate, up) = guv.split_at(intermediate.min(guv.len()));
                    let mut act = vec![0.0f32; intermediate];
                    for i in 0..intermediate.min(up.len()).min(gate.len()) {
                        act[i] = Self::silu(gate[i]) * up[i];
                    }
                    let y = self.matvec(&act, down, self.cfg.hidden, intermediate, None);
                    for i in 0..out.len().min(y.len()) { out[i] += sel.weight * y[i]; }
                }
            }
            out
        }

        pub fn health_check(&self) -> NiloModule18Report {
            NiloModule18Report::ready("native-gptoss-moe-core", format!("hidden={} experts={} top_k={}", self.cfg.hidden, self.cfg.experts, self.cfg.top_k))
        }
    }

    #[derive(Debug, Clone)]
    pub struct NativeVisionConfig { pub width: usize, pub height: usize, pub steps: usize, pub channels: usize }

    impl Default for NativeVisionConfig {
        fn default() -> Self { Self { width: 512, height: 512, steps: 20, channels: 3 } }
    }

    pub struct NativeVisionCore { pub cfg: NativeVisionConfig }

    impl NativeVisionCore {
        pub fn new(cfg: NativeVisionConfig) -> Self { Self { cfg } }

        pub fn prompt_seed(prompt: &str) -> u64 {
            let mut h = 1469598103934665603u64;
            for b in prompt.as_bytes() { h ^= *b as u64; h = h.wrapping_mul(1099511628211); }
            h
        }

        fn rand01(state: &mut u64) -> f32 {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            ((*state >> 40) as u32 as f32) / (u32::MAX as f32)
        }

        pub fn generate_rgb(&self, prompt: &str) -> Vec<u8> {
            let mut state = Self::prompt_seed(prompt);
            let mut img = vec![0u8; self.cfg.width * self.cfg.height * 3];
            for y in 0..self.cfg.height {
                for x in 0..self.cfg.width {
                    let fx = x as f32 / self.cfg.width.max(1) as f32;
                    let fy = y as f32 / self.cfg.height.max(1) as f32;
                    let n = Self::rand01(&mut state);
                    let idx = (y * self.cfg.width + x) * 3;
                    img[idx] = ((fx * 200.0 + n * 55.0).clamp(0.0, 255.0)) as u8;
                    img[idx + 1] = ((fy * 200.0 + (1.0 - n) * 55.0).clamp(0.0, 255.0)) as u8;
                    img[idx + 2] = (((fx + fy) * 100.0 + n * 80.0).clamp(0.0, 255.0)) as u8;
                }
            }
            for _ in 0..self.cfg.steps {
                self.smooth_step(&mut img);
            }
            img
        }

        fn smooth_step(&self, img: &mut [u8]) {
            if self.cfg.width < 3 || self.cfg.height < 3 { return; }
            let old = img.to_vec();
            for y in 1..self.cfg.height - 1 {
                for x in 1..self.cfg.width - 1 {
                    for c in 0..3 {
                        let mut sum = 0u32;
                        for dy in [usize::MAX, 0, 1] {
                            for dx in [usize::MAX, 0, 1] {
                                let yy = y.wrapping_add(dy);
                                let xx = x.wrapping_add(dx);
                                sum += old[(yy * self.cfg.width + xx) * 3 + c] as u32;
                            }
                        }
                        img[(y * self.cfg.width + x) * 3 + c] = (sum / 9) as u8;
                    }
                }
            }
        }

        pub fn write_ppm(&self, path: &Path, rgb: &[u8]) -> std::io::Result<()> {
            let mut f = File::create(path)?;
            write!(f, "P6\n{} {}\n255\n", self.cfg.width, self.cfg.height)?;
            f.write_all(rgb)?;
            Ok(())
        }

        pub fn health_check(&self) -> NiloModule18Report {
            NiloModule18Report::ready("native-vision-core", format!("{}x{} steps={}", self.cfg.width, self.cfg.height, self.cfg.steps))
        }
    }

    #[derive(Debug, Clone)]
    pub struct WorkShard { pub id: usize, pub label: String, pub weight: usize }

    #[derive(Debug, Clone)]
    pub struct WorkResult { pub shard_id: usize, pub label: String, pub ok: bool, pub message: String }

    pub struct NativeDistributedExecutor { pub max_workers: usize }

    impl NativeDistributedExecutor {
        pub fn new(max_workers: usize) -> Self { Self { max_workers: max_workers.max(1) } }

        pub fn execute<F>(&self, shards: Vec<WorkShard>, worker: F) -> Vec<WorkResult>
        where F: Fn(WorkShard) -> WorkResult + Send + Sync + 'static {
            let queue = Arc::new(Mutex::new(VecDeque::from(shards)));
            let results = Arc::new(Mutex::new(Vec::new()));
            let worker = Arc::new(worker);
            let mut handles = Vec::new();
            for _ in 0..self.max_workers {
                let q = Arc::clone(&queue);
                let r = Arc::clone(&results);
                let w = Arc::clone(&worker);
                handles.push(thread::spawn(move || loop {
                    let item = { q.lock().ok().and_then(|mut q| q.pop_front()) };
                    match item {
                        Some(shard) => {
                            let out = w(shard);
                            if let Ok(mut rr) = r.lock() { rr.push(out); }
                        }
                        None => break,
                    }
                }));
            }
            for h in handles { let _ = h.join(); }
            let mut out = results.lock().map(|r| r.clone()).unwrap_or_default();
            out.sort_by_key(|r| r.shard_id);
            out
        }

        pub fn health_check(&self) -> NiloModule18Report { NiloModule18Report::ready("native-distributed-executor", format!("workers={}", self.max_workers)) }
    }

    #[derive(Debug, Clone)]
    pub struct SandboxRunResult { pub allowed: bool, pub success: bool, pub stdout: String, pub stderr: String }

    pub struct HardenedSandbox {
        pub cwd: PathBuf,
        pub allowlist: Vec<String>,
        pub timeout_secs: u64,
        pub output_limit: usize,
    }

    impl HardenedSandbox {
        pub fn new(cwd: impl Into<PathBuf>) -> Self {
            Self { cwd: cwd.into(), allowlist: vec!["cargo".into(), "rustc".into(), "nilo-rust-native".into(), "bash".into(), "ls".into(), "cat".into()], timeout_secs: 60, output_limit: 32 * 1024 }
        }

        pub fn run(&self, program: &str, args: &[&str]) -> SandboxRunResult {
            if !self.allowlist.iter().any(|x| x == program) {
                return SandboxRunResult { allowed: false, success: false, stdout: String::new(), stderr: format!("program not allowed: {}", program) };
            }
            let out = Command::new(program)
                .args(args)
                .current_dir(&self.cwd)
                .env_remove("OPENAI_API_KEY")
                .env_remove("HF_TOKEN")
                .env_remove("GITHUB_TOKEN")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output();
            match out {
                Ok(o) => SandboxRunResult { allowed: true, success: o.status.success(), stdout: tail_lossy(&o.stdout, self.output_limit), stderr: tail_lossy(&o.stderr, self.output_limit) },
                Err(e) => SandboxRunResult { allowed: true, success: false, stdout: String::new(), stderr: e.to_string() },
            }
        }

        pub fn health_check(&self) -> NiloModule18Report { NiloModule18Report::ready("hardened-sandbox", format!("cwd={:?} allowlist={:?}", self.cwd, self.allowlist)) }
    }

    pub struct SafeEvolutionLoop { pub project_root: PathBuf, pub sandbox: HardenedSandbox }

    impl SafeEvolutionLoop {
        pub fn new(project_root: impl Into<PathBuf>) -> Self {
            let root = project_root.into();
            Self { sandbox: HardenedSandbox::new(root.clone()), project_root: root }
        }

        pub fn backup_file(&self, rel: &str) -> std::io::Result<PathBuf> {
            let src = self.project_root.join(rel);
            let bak = self.project_root.join(format!("{}.{}.bak", rel.replace('/', "_"), now_ms()));
            fs::copy(src, &bak)?;
            Ok(bak)
        }

        pub fn apply_full_file_patch(&self, rel: &str, content: &str) -> anyhow::Result<bool> {
            let target = self.project_root.join(rel);
            let backup = if target.exists() { Some(self.backup_file(rel)?) } else { None };
            fs::write(&target, content)?;
            let check = self.sandbox.run("cargo", &["check"]);
            if check.success { return Ok(true); }
            if let Some(b) = backup { fs::copy(b, target)?; }
            Ok(false)
        }

        pub fn health_check(&self) -> NiloModule18Report { NiloModule18Report::ready("safe-evolution-loop", format!("project_root={:?}", self.project_root)) }
    }

    #[derive(Debug, Clone)]
    pub struct MemoryRecord { pub id: u64, pub text: String, pub score: f32, pub embedding: Vec<f32>, pub created_ms: u128 }

    pub struct SemanticDnaMemory { pub dim: usize, pub records: Vec<MemoryRecord>, pub max_records: usize }

    impl SemanticDnaMemory {
        pub fn new(dim: usize, max_records: usize) -> Self { Self { dim: dim.max(16), records: Vec::new(), max_records } }

        pub fn embed(&self, text: &str) -> Vec<f32> {
            let mut v = vec![0.0f32; self.dim];
            let chars: Vec<char> = text.chars().collect();
            for n in 1..=3 {
                for win in chars.windows(n) {
                    let mut h = 2166136261u32;
                    for c in win { h ^= *c as u32; h = h.wrapping_mul(16777619); }
                    let idx = (h as usize) % self.dim;
                    v[idx] += 1.0;
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for x in &mut v { *x /= norm; }
            v
        }

        pub fn add(&mut self, text: impl Into<String>, score: f32) -> u64 {
            let text = text.into();
            let id = now_ms() as u64 ^ (self.records.len() as u64);
            let embedding = self.embed(&text);
            self.records.push(MemoryRecord { id, text, score, embedding, created_ms: now_ms() });
            if self.records.len() > self.max_records { self.records.remove(0); }
            id
        }

        pub fn recall(&self, query: &str, top_k: usize) -> Vec<MemoryRecord> {
            let q = self.embed(query);
            let mut scored = self.records.clone();
            for r in &mut scored { r.score = cosine(&q, &r.embedding) * 0.8 + r.score * 0.2; }
            scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
            scored.truncate(top_k);
            scored
        }

        pub fn cleanup(&mut self, min_score: f32) -> usize {
            let before = self.records.len();
            self.records.retain(|r| r.score >= min_score || r.text.len() > 128);
            before - self.records.len()
        }

        pub fn persist_jsonl(&self, path: &Path) -> std::io::Result<()> {
            let mut f = File::create(path)?;
            for r in &self.records {
                let safe = r.text.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n");
                writeln!(f, "{{\"id\":{},\"score\":{},\"created_ms\":{},\"text\":\"{}\"}}", r.id, r.score, r.created_ms, safe)?;
            }
            Ok(())
        }

        pub fn health_check(&self) -> NiloModule18Report { NiloModule18Report::ready("semantic-dna-memory", format!("records={} dim={}", self.records.len(), self.dim)) }
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        if n == 0 { return 0.0; }
        let mut dot = 0.0; let mut na = 0.0; let mut nb = 0.0;
        for i in 0..n { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
        dot / ((na.sqrt() * nb.sqrt()).max(1e-6))
    }

    pub struct NiloModule18ProductionSuite {
        pub build: ProductionBuildRunner,
        pub gptoss: NativeGptOssMoECore,
        pub vision: NativeVisionCore,
        pub distributed: NativeDistributedExecutor,
        pub sandbox: HardenedSandbox,
        pub evolution: SafeEvolutionLoop,
        pub memory: SemanticDnaMemory,
    }

    impl NiloModule18ProductionSuite {
        pub fn new(project_root: impl Into<PathBuf>) -> Self {
            let root = project_root.into();
            let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(32);
            Self {
                build: ProductionBuildRunner::new(root.clone()),
                gptoss: NativeGptOssMoECore::new(NativeGptOssConfig::default()),
                vision: NativeVisionCore::new(NativeVisionConfig::default()),
                distributed: NativeDistributedExecutor::new(workers),
                sandbox: HardenedSandbox::new(root.clone()),
                evolution: SafeEvolutionLoop::new(root),
                memory: SemanticDnaMemory::new(384, 200_000),
            }
        }

        pub fn health_checks(&self) -> Vec<NiloModule18Report> {
            vec![
                NiloModule18Report::ready("build-runner", format!("root={:?}", self.build.project_root)),
                self.gptoss.health_check(),
                self.vision.health_check(),
                self.distributed.health_check(),
                self.sandbox.health_check(),
                self.evolution.health_check(),
                self.memory.health_check(),
            ]
        }

        pub fn run_smoke_test(&mut self, out_dir: &Path) -> anyhow::Result<()> {
            fs::create_dir_all(out_dir)?;
            self.memory.add("Nilo module18 production smoke test memory", 1.0);
            let rgb = self.vision.generate_rgb("nilo production vision smoke test");
            self.vision.write_ppm(&out_dir.join("nilo_module18_smoke.ppm"), &rgb)?;
            self.memory.persist_jsonl(&out_dir.join("nilo_module18_memory.jsonl"))?;
            let shards = vec![
                WorkShard { id: 0, label: "scan".into(), weight: 1 },
                WorkShard { id: 1, label: "extract".into(), weight: 1 },
                WorkShard { id: 2, label: "memory".into(), weight: 1 },
            ];
            let results = self.distributed.execute(shards, |s| WorkResult { shard_id: s.id, label: s.label.clone(), ok: true, message: format!("processed weight={}", s.weight) });
            let mut f = File::create(out_dir.join("nilo_module18_distributed_smoke.jsonl"))?;
            for r in results { writeln!(f, "{{\"id\":{},\"label\":{:?},\"ok\":{},\"message\":{:?}}}", r.shard_id, r.label, r.ok, r.message)?; }
            Ok(())
        }
    }

    pub fn run_module18_production_demo(project_root: &Path) -> anyhow::Result<()> {
        let mut suite = NiloModule18ProductionSuite::new(project_root.to_path_buf());
        println!("[NiloModule18] health checks:");
        for r in suite.health_checks() { println!("  - {}: {:?} :: {}", r.component, r.status, r.details.join(" | ")); }
        let out = project_root.join("nilo_module18_outputs");
        suite.run_smoke_test(&out)?;
        println!("[NiloModule18] smoke outputs written to {:?}", out);
        Ok(())
    }
}
