pub mod nilo_module17_production_ops {
    use std::collections::{HashMap, VecDeque};
    use std::fs;
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    #[derive(Debug, Clone)]
    pub enum ProductionStatus {
        Healthy,
        Degraded(String),
        Unavailable(String),
    }

    #[derive(Debug, Clone)]
    pub struct ProductionReport {
        pub component: String,
        pub status: ProductionStatus,
        pub details: Vec<String>,
    }

    impl ProductionReport {
        pub fn ok(component: &str, detail: impl Into<String>) -> Self {
            Self { component: component.into(), status: ProductionStatus::Healthy, details: vec![detail.into()] }
        }
        pub fn degraded(component: &str, why: impl Into<String>) -> Self {
            Self { component: component.into(), status: ProductionStatus::Degraded(why.into()), details: vec![] }
        }
        pub fn unavailable(component: &str, why: impl Into<String>) -> Self {
            Self { component: component.into(), status: ProductionStatus::Unavailable(why.into()), details: vec![] }
        }
    }

    #[derive(Debug, Clone)]
    pub struct DistributedNode {
        pub id: String,
        pub endpoint: String,
        pub role: String,
        pub max_shards: usize,
        pub last_health_ms: Option<u128>,
        pub online: bool,
    }

    #[derive(Debug, Clone)]
    pub struct ShardAssignment {
        pub shard_id: usize,
        pub tensor_pattern: String,
        pub node_id: String,
    }

    #[derive(Debug, Clone)]
    pub struct ProductionDistributedRuntime {
        pub nodes: Vec<DistributedNode>,
        pub assignments: Vec<ShardAssignment>,
        pub timeout_ms: u64,
    }

    impl ProductionDistributedRuntime {
        pub fn new(timeout_ms: u64) -> Self {
            Self { nodes: vec![], assignments: vec![], timeout_ms }
        }

        pub fn add_local_node(&mut self, id: &str, max_shards: usize) {
            self.nodes.push(DistributedNode {
                id: id.into(), endpoint: "local".into(), role: "worker".into(), max_shards,
                last_health_ms: Some(0), online: true,
            });
        }

        pub fn add_http_node(&mut self, id: &str, endpoint: &str, max_shards: usize) {
            self.nodes.push(DistributedNode {
                id: id.into(), endpoint: endpoint.into(), role: "worker".into(), max_shards,
                last_health_ms: None, online: false,
            });
        }

        pub fn health_check(&mut self) -> ProductionReport {
            if self.nodes.is_empty() {
                self.add_local_node("local-0", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
            }
            let mut details = vec![];
            for node in &mut self.nodes {
                let start = Instant::now();
                if node.endpoint == "local" {
                    node.online = true;
                    node.last_health_ms = Some(start.elapsed().as_millis());
                } else {
                    let output = Command::new("curl")
                        .arg("-fsS")
                        .arg("--max-time")
                        .arg(((self.timeout_ms + 999) / 1000).to_string())
                        .arg(format!("{}/health", node.endpoint.trim_end_matches('/')))
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status();
                    node.online = output.map(|s| s.success()).unwrap_or(false);
                    node.last_health_ms = Some(start.elapsed().as_millis());
                }
                details.push(format!("node={} endpoint={} online={} latency_ms={:?}", node.id, node.endpoint, node.online, node.last_health_ms));
            }
            if self.nodes.iter().any(|n| n.online) { ProductionReport::ok("distributed-runtime", details.join("\n")) }
            else { ProductionReport::unavailable("distributed-runtime", "no healthy nodes") }
        }

        pub fn plan_shards(&mut self, tensor_patterns: &[String]) -> ProductionReport {
            self.assignments.clear();
            let online: Vec<_> = self.nodes.iter().filter(|n| n.online).cloned().collect();
            if online.is_empty() { return ProductionReport::unavailable("distributed-shard-plan", "run health_check first; no online node"); }
            let mut per_node_count: HashMap<String, usize> = HashMap::new();
            for (idx, pat) in tensor_patterns.iter().enumerate() {
                let node = online.iter()
                    .min_by_key(|n| *per_node_count.get(&n.id).unwrap_or(&0))
                    .unwrap();
                let count = per_node_count.entry(node.id.clone()).or_insert(0);
                if *count < node.max_shards {
                    self.assignments.push(ShardAssignment { shard_id: idx, tensor_pattern: pat.clone(), node_id: node.id.clone() });
                    *count += 1;
                }
            }
            ProductionReport::ok("distributed-shard-plan", format!("assignments={}", self.assignments.len()))
        }
    }

    #[derive(Debug, Clone)]
    pub struct SandboxPolicy {
        pub allowed_bins: Vec<String>,
        pub workdir: PathBuf,
        pub timeout: Duration,
        pub max_stdout_bytes: usize,
        pub block_network_hint: bool,
    }

    impl SandboxPolicy {
        pub fn strict_project(workdir: impl Into<PathBuf>) -> Self {
            Self {
                allowed_bins: vec!["cargo".into(), "rustc".into(), "nilo-rust-native".into(), "rust_native".into(), "bash".into(), "sh".into()],
                workdir: workdir.into(),
                timeout: Duration::from_secs(60),
                max_stdout_bytes: 2 * 1024 * 1024,
                block_network_hint: true,
            }
        }

        pub fn is_allowed(&self, bin: &str) -> bool {
            self.allowed_bins.iter().any(|b| b == bin)
        }
    }

    #[derive(Debug, Clone)]
    pub struct SandboxResult {
        pub success: bool,
        pub code: Option<i32>,
        pub stdout: String,
        pub stderr: String,
        pub elapsed_ms: u128,
    }

    pub struct ProductionSandbox {
        pub policy: SandboxPolicy,
    }

    impl ProductionSandbox {
        pub fn new(policy: SandboxPolicy) -> Self { Self { policy } }

        pub fn run(&self, bin: &str, args: &[&str]) -> anyhow::Result<SandboxResult> {
            if !self.policy.is_allowed(bin) {
                anyhow::bail!("sandbox denied binary: {}", bin);
            }
            if !self.policy.workdir.exists() {
                anyhow::bail!("sandbox workdir missing: {:?}", self.policy.workdir);
            }
            let start = Instant::now();
            let mut child = Command::new(bin)
                .args(args)
                .current_dir(&self.policy.workdir)
                .env_remove("OPENAI_API_KEY")
                .env_remove("AWS_SECRET_ACCESS_KEY")
                .env_remove("GITHUB_TOKEN")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?;

            loop {
                if let Some(status) = child.try_wait()? {
                    let mut out = String::new();
                    let mut err = String::new();
                    if let Some(mut stdout) = child.stdout.take() { let _ = stdout.read_to_string(&mut out); }
                    if let Some(mut stderr) = child.stderr.take() { let _ = stderr.read_to_string(&mut err); }
                    out.truncate(self.policy.max_stdout_bytes);
                    err.truncate(self.policy.max_stdout_bytes);
                    return Ok(SandboxResult { success: status.success(), code: status.code(), stdout: out, stderr: err, elapsed_ms: start.elapsed().as_millis() });
                }
                if start.elapsed() > self.policy.timeout {
                    let _ = child.kill();
                    return Ok(SandboxResult { success: false, code: None, stdout: String::new(), stderr: "sandbox timeout".into(), elapsed_ms: start.elapsed().as_millis() });
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }

        pub fn health_check(&self) -> ProductionReport {
            match self.run("cargo", &["--version"]) {
                Ok(res) if res.success => ProductionReport::ok("sandbox", format!("cargo available; elapsed_ms={}", res.elapsed_ms)),
                Ok(res) => ProductionReport::degraded("sandbox", format!("cargo failed: {}", res.stderr)),
                Err(e) => ProductionReport::degraded("sandbox", format!("sandbox check failed: {}", e)),
            }
        }
    }

    #[derive(Debug, Clone)]
    pub struct PatchCandidate {
        pub target_file: PathBuf,
        pub replacement: String,
        pub description: String,
    }

    #[derive(Debug, Clone)]
    pub struct EvolutionResult {
        pub applied: bool,
        pub rolled_back: bool,
        pub report: String,
    }

    pub struct ProductionEvolutionLoop {
        pub project_root: PathBuf,
        pub sandbox: ProductionSandbox,
        pub backups_dir: PathBuf,
    }

    impl ProductionEvolutionLoop {
        pub fn new(project_root: impl Into<PathBuf>) -> Self {
            let project_root = project_root.into();
            let backups_dir = project_root.join("nilo_backups");
            let sandbox = ProductionSandbox::new(SandboxPolicy::strict_project(project_root.clone()));
            Self { project_root, sandbox, backups_dir }
        }

        fn backup_file(&self, file: &Path) -> anyhow::Result<PathBuf> {
            fs::create_dir_all(&self.backups_dir)?;
            let ts = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
            let name = file.file_name().and_then(|s| s.to_str()).unwrap_or("file");
            let backup = self.backups_dir.join(format!("{}.{}.bak", name, ts));
            fs::copy(file, &backup)?;
            Ok(backup)
        }

        pub fn cargo_check(&self) -> anyhow::Result<SandboxResult> {
            self.sandbox.run("cargo", &["check"])
        }

        pub fn apply_patch_and_check(&self, candidate: PatchCandidate) -> anyhow::Result<EvolutionResult> {
            let target = if candidate.target_file.is_absolute() { candidate.target_file.clone() } else { self.project_root.join(&candidate.target_file) };
            if !target.starts_with(&self.project_root) { anyhow::bail!("target outside project root"); }
            if !target.exists() { anyhow::bail!("target file missing: {:?}", target); }
            let backup = self.backup_file(&target)?;
            fs::write(&target, candidate.replacement.as_bytes())?;
            let check = self.cargo_check()?;
            if check.success {
                Ok(EvolutionResult { applied: true, rolled_back: false, report: format!("patch applied: {}; cargo check ok", candidate.description) })
            } else {
                fs::copy(&backup, &target)?;
                Ok(EvolutionResult { applied: false, rolled_back: true, report: format!("patch rejected and rolled back: {}\n{}", candidate.description, check.stderr) })
            }
        }

        pub fn health_check(&self) -> ProductionReport {
            match self.cargo_check() {
                Ok(r) if r.success => ProductionReport::ok("evolution-loop", "cargo check passes"),
                Ok(r) => ProductionReport::degraded("evolution-loop", r.stderr),
                Err(e) => ProductionReport::degraded("evolution-loop", e.to_string()),
            }
        }
    }

    #[derive(Debug, Clone)]
    pub struct MemoryRecord {
        pub id: u64,
        pub score: f32,
        pub text: String,
        pub created_at: u64,
    }

    #[derive(Debug, Clone)]
    pub struct ProductionMemoryIndex {
        pub records: VecDeque<MemoryRecord>,
        pub max_records: usize,
    }

    impl ProductionMemoryIndex {
        pub fn new(max_records: usize) -> Self { Self { records: VecDeque::new(), max_records } }

        pub fn add(&mut self, text: impl Into<String>, score: f32) {
            let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            let id = now ^ (self.records.len() as u64);
            self.records.push_back(MemoryRecord { id, score, text: text.into(), created_at: now });
            while self.records.len() > self.max_records { self.records.pop_front(); }
        }

        pub fn recall(&self, query: &str, top_k: usize) -> Vec<MemoryRecord> {
            let q = query.to_lowercase();
            let mut scored: Vec<_> = self.records.iter().cloned().map(|mut r| {
                let mut s = r.score;
                for term in q.split_whitespace() {
                    if r.text.to_lowercase().contains(term) { s += 1.0; }
                }
                r.score = s;
                r
            }).collect();
            scored.sort_by(|a,b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
            scored.truncate(top_k);
            scored
        }

        pub fn meditate(&mut self, min_score: f32) -> usize {
            let before = self.records.len();
            self.records.retain(|r| r.score >= min_score || r.text.len() > 32);
            before - self.records.len()
        }

        pub fn persist_jsonl(&self, path: &Path) -> anyhow::Result<()> {
            let mut f = fs::File::create(path)?;
            for r in &self.records {
                let line = format!("{{\"id\":{},\"score\":{},\"created_at\":{},\"text\":{:?}}}\n", r.id, r.score, r.created_at, r.text);
                f.write_all(line.as_bytes())?;
            }
            Ok(())
        }

        pub fn health_check(&self) -> ProductionReport {
            ProductionReport::ok("dna-memory", format!("records={} max_records={}", self.records.len(), self.max_records))
        }
    }

    pub struct ProductionOpsSuite {
        pub distributed: ProductionDistributedRuntime,
        pub sandbox: ProductionSandbox,
        pub evolution: ProductionEvolutionLoop,
        pub memory: ProductionMemoryIndex,
    }

    impl ProductionOpsSuite {
        pub fn new(project_root: impl Into<PathBuf>) -> Self {
            let project_root = project_root.into();
            let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            let mut distributed = ProductionDistributedRuntime::new(2500);
            distributed.add_local_node("local-0", threads.max(1));
            Self {
                distributed,
                sandbox: ProductionSandbox::new(SandboxPolicy::strict_project(project_root.clone())),
                evolution: ProductionEvolutionLoop::new(project_root),
                memory: ProductionMemoryIndex::new(50_000),
            }
        }

        pub fn run_health_checks(&mut self) -> Vec<ProductionReport> {
            vec![
                self.distributed.health_check(),
                self.sandbox.health_check(),
                self.evolution.health_check(),
                self.memory.health_check(),
            ]
        }

        pub fn print_health_checks(&mut self) {
            for r in self.run_health_checks() {
                println!("[NiloModule17-PROD] {} => {:?}", r.component, r.status);
                for d in r.details { println!("  - {}", d); }
            }
        }
    }

    pub fn run_module17_production_ops_demo(project_root: &Path) -> anyhow::Result<()> {
        let mut suite = ProductionOpsSuite::new(project_root.to_path_buf());
        suite.memory.add("Nilo production memory online", 1.0);
        suite.memory.add("Distributed local node active", 0.8);
        suite.print_health_checks();
        let patterns = vec!["router".to_string(), "attn".to_string(), "experts".to_string(), "embed".to_string()];
        let _ = suite.distributed.plan_shards(&patterns);
        println!("[NiloModule17-PROD] recall={:?}", suite.memory.recall("production distributed", 3));
        Ok(())
    }
}
