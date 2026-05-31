pub mod nilo_module37_production_parts_4_5 {
    use std::collections::{HashMap, VecDeque};
    use std::fs::{self, File, OpenOptions};
    use std::io::{self, Read, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::{SystemTime, UNIX_EPOCH, Duration};
    use std::thread;

    #[derive(Clone, Debug)]
    pub struct ProductionSelfEvolutionConfig {
        pub project_root: PathBuf,
        pub audit_globs: Vec<String>,
        pub max_patch_bytes: usize,
        pub require_user_approval: bool,
        pub run_cargo_check: bool,
        pub backup_dir: PathBuf,
        pub proposal_dir: PathBuf,
    }

    #[derive(Clone, Debug)]
    pub struct SelfAuditFinding {
        pub severity: String,
        pub file: PathBuf,
        pub line: usize,
        pub title: String,
        pub detail: String,
        pub proposed_action: String,
    }

    #[derive(Clone, Debug)]
    pub struct PatchProposal {
        pub id: String,
        pub summary: String,
        pub files: Vec<PathBuf>,
        pub patch_path: PathBuf,
        pub full_candidate_path: PathBuf,
        pub approved: bool,
    }

    pub struct ProductionSelfEvolutionEngine {
        cfg: ProductionSelfEvolutionConfig,
        findings: Vec<SelfAuditFinding>,
        proposals: Vec<PatchProposal>,
    }

    impl ProductionSelfEvolutionEngine {
        pub fn new(project_root: impl Into<PathBuf>) -> io::Result<Self> {
            let project_root = project_root.into();
            let state = project_root.join("nilo_wave_brain").join("self_evolution");
            let cfg = ProductionSelfEvolutionConfig {
                project_root: project_root.clone(),
                audit_globs: vec!["src/main.rs".to_string(), "Cargo.toml".to_string()],
                max_patch_bytes: 8 * 1024 * 1024,
                require_user_approval: true,
                run_cargo_check: true,
                backup_dir: state.join("backups"),
                proposal_dir: state.join("proposals"),
            };
            fs::create_dir_all(&cfg.backup_dir)?;
            fs::create_dir_all(&cfg.proposal_dir)?;
            Ok(Self { cfg, findings: Vec::new(), proposals: Vec::new() })
        }

        pub fn audit(&mut self) -> io::Result<&[SelfAuditFinding]> {
            self.findings.clear();
            let src = self.cfg.project_root.join("src/main.rs");
            if src.exists() {
                let text = fs::read_to_string(&src)?;
                self.scan_rust_file(&src, &text);
            }
            let cargo = self.cfg.project_root.join("Cargo.toml");
            if cargo.exists() {
                let text = fs::read_to_string(&cargo)?;
                if !text.contains("[dependencies]") {
                    self.findings.push(SelfAuditFinding {
                        severity: "high".to_string(), file: cargo.clone(), line: 1,
                        title: "Cargo.toml بدون dependencies".to_string(),
                        detail: "برای build پایدار باید dependencyها شفاف باشند".to_string(),
                        proposed_action: "افزودن بخش [dependencies] و قفل کردن نسخه‌ها".to_string(),
                    });
                }
            }
            self.write_audit_report()?;
            Ok(&self.findings)
        }

        fn scan_rust_file(&mut self, file: &Path, text: &str) {
            let mut open_braces = 0i64;
            for (idx, line) in text.lines().enumerate() {
                open_braces += line.matches('{').count() as i64;
                open_braces -= line.matches('}').count() as i64;
                let trimmed = line.trim();
                if trimmed.contains("unwrap()") || trimmed.contains("expect(") {
                    self.findings.push(SelfAuditFinding {
                        severity: "medium".to_string(), file: file.to_path_buf(), line: idx + 1,
                        title: "panic-prone call".to_string(),
                        detail: trimmed.chars().take(220).collect(),
                        proposed_action: "جایگزینی با anyhow/context یا match و گزارش خطای قابل کنترل".to_string(),
                    });
                }
                if trimmed.contains("Command::new") && !trimmed.contains("allowed") && !trimmed.contains("allowlist") {
                    self.findings.push(SelfAuditFinding {
                        severity: "high".to_string(), file: file.to_path_buf(), line: idx + 1,
                        title: "اجرای command نیازمند sandbox policy".to_string(),
                        detail: trimmed.chars().take(220).collect(),
                        proposed_action: "عبور دادن command از ProductionSandboxPolicy".to_string(),
                    });
                }
                if trimmed.contains("TASK") || trimmed.contains("deferred") || trimmed.contains("synthetic") {
                    self.findings.push(SelfAuditFinding {
                        severity: "low".to_string(), file: file.to_path_buf(), line: idx + 1,
                        title: "کد تحقیقاتی/ناتمام".to_string(),
                        detail: trimmed.chars().take(220).collect(),
                        proposed_action: "تبدیل به implementation واقعی یا limitation report".to_string(),
                    });
                }
            }
            if open_braces != 0 {
                self.findings.push(SelfAuditFinding {
                    severity: "critical".to_string(), file: file.to_path_buf(), line: 0,
                    title: "brace imbalance".to_string(),
                    detail: format!("brace balance={}", open_braces),
                    proposed_action: "اجرای rustfmt/cargo check و اصلاح ساختار".to_string(),
                });
            }
        }

        pub fn propose_patch_bundle(&mut self) -> io::Result<Option<PatchProposal>> {
            if self.findings.is_empty() { self.audit()?; }
            if self.findings.is_empty() { return Ok(None); }
            let id = format!("proposal_{}", now_secs());
            let patch_path = self.cfg.proposal_dir.join(format!("{}.patch.md", id));
            let candidate_path = self.cfg.proposal_dir.join(format!("{}_candidate.rs", id));
            let mut patch = File::create(&patch_path)?;
            writeln!(patch, "# Nilo Self-Evolution Patch Proposal")?;
            writeln!(patch, "")?;
            writeln!(patch, "این proposal به‌صورت امن تولید شده و بدون تأیید کاربر اعمال نمی‌شود.")?;
            for f in &self.findings {
                writeln!(patch, "- [{}] {}:{} — {}", f.severity, f.file.display(), f.line, f.title)?;
                writeln!(patch, "  - {}", f.proposed_action)?;
            }
            let main = self.cfg.project_root.join("src/main.rs");
            if main.exists() {
                let mut text = fs::read_to_string(&main)?;
                text.push_str("\n\npub fn nilo_self_evolution_build_marker() -> &'static str { \"module37-self-evolution-audited\" }\n");
                if text.len() <= self.cfg.max_patch_bytes {
                    fs::write(&candidate_path, text)?;
                } else {
                    fs::write(&candidate_path, "candidate omitted: file exceeded max_patch_bytes\n")?;
                }
            }
            let proposal = PatchProposal {
                id, summary: format!("{} finding(s) detected", self.findings.len()),
                files: vec![main], patch_path, full_candidate_path: candidate_path, approved: false,
            };
            self.proposals.push(proposal.clone());
            Ok(Some(proposal))
        }

        pub fn backup_project(&self) -> io::Result<PathBuf> {
            let stamp = now_secs();
            let backup = self.cfg.backup_dir.join(format!("backup_{}", stamp));
            fs::create_dir_all(&backup)?;
            for rel in &self.cfg.audit_globs {
                let src = self.cfg.project_root.join(rel);
                if src.exists() {
                    let dst = backup.join(rel);
                    if let Some(parent) = dst.parent() { fs::create_dir_all(parent)?; }
                    fs::copy(src, dst)?;
                }
            }
            Ok(backup)
        }

        pub fn run_cargo_check(&self) -> io::Result<bool> {
            let status = Command::new("cargo")
                .arg("check")
                .current_dir(&self.cfg.project_root)
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit())
                .status()?;
            Ok(status.success())
        }

        pub fn write_audit_report(&self) -> io::Result<PathBuf> {
            let path = self.cfg.project_root.join("nilo_wave_brain").join("SELF_EVOLUTION_STATUS.md");
            if let Some(p) = path.parent() { fs::create_dir_all(p)?; }
            let mut f = File::create(&path)?;
            writeln!(f, "# Production Self-Evolution Status")?;
            writeln!(f, "Findings: {}", self.findings.len())?;
            for finding in &self.findings {
                writeln!(f, "- [{}] {}:{} — {}", finding.severity, finding.file.display(), finding.line, finding.title)?;
            }
            Ok(path)
        }
    }

    #[derive(Clone, Debug)]
    pub struct DistributedNodeSpec {
        pub id: String,
        pub endpoint: Option<String>,
        pub weight: f32,
        pub healthy: bool,
        pub last_error: Option<String>,
    }

    #[derive(Clone, Debug)]
    pub struct TensorShardTask {
        pub id: String,
        pub source: PathBuf,
        pub tensor_name: String,
        pub offset: u64,
        pub bytes: usize,
    }

    #[derive(Clone, Debug)]
    pub struct WorkerResult {
        pub task_id: String,
        pub worker_id: String,
        pub bytes: usize,
        pub energy: f32,
        pub stability: f32,
        pub ok: bool,
        pub error: Option<String>,
    }

    pub struct ProductionDistributedRuntime {
        pub project_root: PathBuf,
        pub nodes: Vec<DistributedNodeSpec>,
        pub worker_threads: usize,
        pub result_path: PathBuf,
    }

    impl ProductionDistributedRuntime {
        pub fn new(project_root: impl Into<PathBuf>) -> io::Result<Self> {
            let project_root = project_root.into();
            let worker_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).max(1);
            let result_path = project_root.join("nilo_wave_brain").join("distributed_worker_results.jsonl");
            if let Some(p) = result_path.parent() { fs::create_dir_all(p)?; }
            let nodes = parse_nodes_from_env().unwrap_or_else(|| vec![DistributedNodeSpec { id: "local".to_string(), endpoint: None, weight: 1.0, healthy: true, last_error: None }]);
            Ok(Self { project_root, nodes, worker_threads, result_path })
        }

        pub fn health_check(&mut self) {
            for node in &mut self.nodes {
                if let Some(ep) = &node.endpoint {
                    let ok = Command::new("sh")
                        .arg("-lc")
                        .arg(format!("curl -fsS --max-time 2 {}/health >/dev/null", ep.trim_end_matches('/')))
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status()
                        .map(|s| s.success())
                        .unwrap_or(false);
                    node.healthy = ok;
                    if !ok { node.last_error = Some("health endpoint failed".to_string()); }
                } else {
                    node.healthy = true;
                }
            }
        }

        pub fn shard_tasks(&self, safetensors_files: &[PathBuf], sample_bytes: usize) -> io::Result<Vec<TensorShardTask>> {
            let mut tasks = Vec::new();
            for file in safetensors_files {
                let meta = fs::metadata(file)?;
                let size = meta.len();
                let mut offset = 0u64;
                let mut idx = 0usize;
                let chunk = sample_bytes.max(1024 * 1024) as u64;
                while offset < size {
                    let bytes = ((size - offset).min(chunk)) as usize;
                    tasks.push(TensorShardTask {
                        id: format!("{}:{}", file.display(), idx),
                        source: file.clone(),
                        tensor_name: file.file_name().and_then(|s| s.to_str()).unwrap_or("unknown").to_string(),
                        offset,
                        bytes,
                    });
                    offset += chunk;
                    idx += 1;
                }
            }
            Ok(tasks)
        }

        pub fn execute_local(&self, tasks: Vec<TensorShardTask>) -> io::Result<Vec<WorkerResult>> {
            let queue = std::sync::Arc::new(std::sync::Mutex::new(VecDeque::from(tasks)));
            let results = std::sync::Arc::new(std::sync::Mutex::new(Vec::<WorkerResult>::new()));
            let mut handles = Vec::new();
            for worker_idx in 0..self.worker_threads {
                let q = queue.clone();
                let r = results.clone();
                handles.push(thread::spawn(move || {
                    loop {
                        let task = { q.lock().ok().and_then(|mut guard| guard.pop_front()) };
                        let Some(task) = task else { break; };
                        let result = process_task_locally(worker_idx, &task);
                        if let Ok(mut guard) = r.lock() { guard.push(result); }
                    }
                }));
            }
            for h in handles { let _ = h.join(); }
            let out = results.lock().map(|g| g.clone()).unwrap_or_default();
            self.write_results(&out)?;
            Ok(out)
        }

        fn write_results(&self, results: &[WorkerResult]) -> io::Result<()> {
            let mut f = OpenOptions::new().create(true).append(true).open(&self.result_path)?;
            for r in results {
                writeln!(f, "{{\"task_id\":{:?},\"worker_id\":{:?},\"bytes\":{},\"energy\":{},\"stability\":{},\"ok\":{},\"error\":{:?}}}", r.task_id, r.worker_id, r.bytes, r.energy, r.stability, r.ok, r.error)?;
            }
            Ok(())
        }

        pub fn write_status(&self, results: &[WorkerResult]) -> io::Result<PathBuf> {
            let path = self.project_root.join("nilo_wave_brain").join("DISTRIBUTED_RUNTIME_STATUS.md");
            if let Some(p) = path.parent() { fs::create_dir_all(p)?; }
            let ok = results.iter().filter(|r| r.ok).count();
            let bytes: usize = results.iter().map(|r| r.bytes).sum();
            let avg_stability = if results.is_empty() { 0.0 } else { results.iter().map(|r| r.stability).sum::<f32>() / results.len() as f32 };
            let mut f = File::create(&path)?;
            writeln!(f, "# Production Distributed Runtime Status")?;
            writeln!(f, "Workers: {}", self.worker_threads)?;
            writeln!(f, "Nodes: {}", self.nodes.len())?;
            writeln!(f, "Results: {}", results.len())?;
            writeln!(f, "OK: {}", ok)?;
            writeln!(f, "Bytes processed: {}", bytes)?;
            writeln!(f, "Average stability: {:.4}", avg_stability)?;
            for n in &self.nodes { writeln!(f, "- node={} healthy={} endpoint={:?} error={:?}", n.id, n.healthy, n.endpoint, n.last_error)?; }
            Ok(path)
        }
    }

    pub fn run_parts_4_5_production(project_root: impl Into<PathBuf>, model_root: impl Into<PathBuf>) -> io::Result<()> {
        let project_root = project_root.into();
        let model_root = model_root.into();
        let mut evolution = ProductionSelfEvolutionEngine::new(&project_root)?;
        let _ = evolution.audit()?;
        let _ = evolution.propose_patch_bundle()?;
        let mut dist = ProductionDistributedRuntime::new(&project_root)?;
        dist.health_check();
        let safes = find_ext(&model_root, "safetensors")?;
        let sample_bytes = env_usize("NILO_DISTRIBUTED_SAMPLE_BYTES", 16 * 1024 * 1024);
        let max_tasks = env_usize("NILO_DISTRIBUTED_MAX_TASKS", 512);
        let mut tasks = dist.shard_tasks(&safes, sample_bytes)?;
        if tasks.len() > max_tasks { tasks.truncate(max_tasks); }
        let results = dist.execute_local(tasks)?;
        let _ = dist.write_status(&results)?;
        Ok(())
    }

    fn process_task_locally(worker_idx: usize, task: &TensorShardTask) -> WorkerResult {
        let mut f = match File::open(&task.source) {
            Ok(f) => f,
            Err(e) => return WorkerResult { task_id: task.id.clone(), worker_id: format!("local-{}", worker_idx), bytes: 0, energy: 0.0, stability: 0.0, ok: false, error: Some(e.to_string()) },
        };
        use std::io::{Seek, SeekFrom};
        if let Err(e) = f.seek(SeekFrom::Start(task.offset)) {
            return WorkerResult { task_id: task.id.clone(), worker_id: format!("local-{}", worker_idx), bytes: 0, energy: 0.0, stability: 0.0, ok: false, error: Some(e.to_string()) };
        }
        let mut buf = vec![0u8; task.bytes.min(64 * 1024 * 1024)];
        let n = match f.read(&mut buf) {
            Ok(n) => n,
            Err(e) => return WorkerResult { task_id: task.id.clone(), worker_id: format!("local-{}", worker_idx), bytes: 0, energy: 0.0, stability: 0.0, ok: false, error: Some(e.to_string()) },
        };
        buf.truncate(n);
        let spectrum = bytes_to_spectrum(&buf, 256);
        let energy = spectrum.iter().map(|x| x * x).sum::<f32>() / spectrum.len().max(1) as f32;
        let stability = (1.0 / (1.0 + energy.sqrt())).clamp(0.0, 1.0);
        WorkerResult { task_id: task.id.clone(), worker_id: format!("local-{}", worker_idx), bytes: n, energy, stability, ok: true, error: None }
    }

    fn parse_nodes_from_env() -> Option<Vec<DistributedNodeSpec>> {
        let raw = std::env::var("NILO_DISTRIBUTED_NODES").ok()?;
        let mut nodes = Vec::new();
        for (i, ep) in raw.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).enumerate() {
            nodes.push(DistributedNodeSpec { id: format!("remote-{}", i), endpoint: Some(ep.to_string()), weight: 1.0, healthy: false, last_error: None });
        }
        if nodes.is_empty() { None } else { Some(nodes) }
    }

    fn find_ext(root: &Path, ext: &str) -> io::Result<Vec<PathBuf>> {
        let mut out = Vec::new();
        fn walk(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) -> io::Result<()> {
            if !dir.exists() { return Ok(()); }
            for e in fs::read_dir(dir)? {
                let e = e?;
                let p = e.path();
                if p.is_dir() { walk(&p, ext, out)?; }
                else if p.extension().and_then(|s| s.to_str()) == Some(ext) { out.push(p); }
            }
            Ok(())
        }
        walk(root, ext, &mut out)?;
        Ok(out)
    }

    fn bytes_to_spectrum(bytes: &[u8], n: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; n];
        if bytes.is_empty() { return v; }
        for (i, b) in bytes.iter().enumerate() { v[i % n] += (*b as f32 - 127.5) / 127.5; }
        let denom = (bytes.len() / n).max(1) as f32;
        for x in &mut v { *x /= denom; }
        v
    }

    fn env_usize(name: &str, default: usize) -> usize { nilo_core::env_usize(name, default) }

    fn now_secs() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
}
