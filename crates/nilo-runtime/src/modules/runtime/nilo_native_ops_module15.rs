pub mod nilo_native_ops_module15 {
    use super::*;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
    use std::io::{Read, Write};
    use std::net::{TcpStream, SocketAddr};

    #[derive(Debug, Clone)]
    pub struct NativeNode {
        pub name: String,
        pub addr: String,
        pub role: String,
        pub weight: f32,
        pub healthy: bool,
        pub latency_ms: Option<u128>,
    }

    #[derive(Debug, Clone)]
    pub struct NativeDistributedRuntime {
        pub nodes: Vec<NativeNode>,
        pub local_threads: usize,
        pub shard_size_mb: usize,
        pub timeout_ms: u64,
    }

    impl NativeDistributedRuntime {
        pub fn auto(local_threads: usize, ram_mb: usize) -> Self {
            let shard_size_mb = if ram_mb >= 64 * 1024 { 1024 } else if ram_mb >= 32 * 1024 { 512 } else { 128 };
            Self { nodes: vec![NativeNode { name: "local".into(), addr: "127.0.0.1:0".into(), role: "coordinator+worker".into(), weight: 1.0, healthy: true, latency_ms: Some(0) }], local_threads, shard_size_mb, timeout_ms: 1500 }
        }

        pub fn from_env(local_threads: usize, ram_mb: usize) -> Self {
            let mut rt = Self::auto(local_threads, ram_mb);
            if let Ok(nodes) = std::env::var("NILO_NODES") {
                for (idx, raw) in nodes.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).enumerate() {
                    rt.nodes.push(NativeNode { name: format!("node{}", idx + 1), addr: raw.to_string(), role: "remote-worker".into(), weight: 1.0, healthy: false, latency_ms: None });
                }
            }
            rt
        }

        pub fn health_check(&mut self) {
            for node in &mut self.nodes {
                if node.addr.ends_with(":0") { node.healthy = true; node.latency_ms = Some(0); continue; }
                let start = Instant::now();
                let parsed: Result<SocketAddr, _> = node.addr.parse();
                if let Ok(addr) = parsed {
                    match TcpStream::connect_timeout(&addr, Duration::from_millis(self.timeout_ms)) {
                        Ok(_) => { node.healthy = true; node.latency_ms = Some(start.elapsed().as_millis()); }
                        Err(_) => { node.healthy = false; node.latency_ms = None; }
                    }
                } else {
                    node.healthy = false;
                    node.latency_ms = None;
                }
            }
        }

        pub fn plan_shards(&self, total_bytes: u64) -> Vec<(String, u64, u64)> {
            let healthy: Vec<_> = self.nodes.iter().filter(|n| n.healthy).collect();
            if healthy.is_empty() { return vec![("local".into(), 0, total_bytes)]; }
            let total_weight: f32 = healthy.iter().map(|n| n.weight.max(0.1)).sum();
            let mut out = Vec::new();
            let mut offset = 0u64;
            for (i, node) in healthy.iter().enumerate() {
                let mut len = if i == healthy.len() - 1 { total_bytes.saturating_sub(offset) } else { ((total_bytes as f32) * (node.weight.max(0.1) / total_weight)) as u64 };
                let shard = (self.shard_size_mb as u64) * 1024 * 1024;
                if shard > 0 && len > shard { len = ((len + shard - 1) / shard) * shard; }
                if offset + len > total_bytes { len = total_bytes.saturating_sub(offset); }
                out.push((node.name.clone(), offset, len));
                offset = offset.saturating_add(len);
                if offset >= total_bytes { break; }
            }
            out
        }

        pub fn write_report(&self, dir: &Path, total_bytes: u64) -> anyhow::Result<PathBuf> {
            let out_dir = dir.join("nilo_native_ops");
            fs::create_dir_all(&out_dir)?;
            let path = out_dir.join("distributed_runtime_module15.md");
            let mut s = String::new();
            s.push_str("# Native Distributed Runtime module15\n\n");
            s.push_str(&format!("threads={} shard_size_mb={} timeout_ms={}\n\n", self.local_threads, self.shard_size_mb, self.timeout_ms));
            s.push_str("## Nodes\n");
            for n in &self.nodes { s.push_str(&format!("- {} `{}` role={} healthy={} latency={:?}\n", n.name, n.addr, n.role, n.healthy, n.latency_ms)); }
            s.push_str("\n## Shard Plan\n");
            for (name, off, len) in self.plan_shards(total_bytes) { s.push_str(&format!("- {} offset={} len={}MB\n", name, off, len / 1024 / 1024)); }
            fs::write(&path, s)?;
            Ok(path)
        }
    }

    #[derive(Debug, Clone)]
    pub struct SandboxPolicy {
        pub workdir: PathBuf,
        pub allowed_bins: Vec<String>,
        pub timeout_secs: u64,
        pub max_output_bytes: usize,
        pub allow_write: bool,
    }

    #[derive(Debug, Clone)]
    pub struct SandboxResult {
        pub ok: bool,
        pub status: Option<i32>,
        pub stdout: String,
        pub stderr: String,
        pub elapsed_ms: u128,
    }

    pub struct NativeSandboxOS { pub policy: SandboxPolicy }

    impl NativeSandboxOS {
        pub fn new(workdir: PathBuf) -> Self {
            Self { policy: SandboxPolicy { workdir, allowed_bins: vec!["cargo".into(), "rustc".into(), "nilo-rust-native".into(), "rust_native".into(), "ollama".into(), "llama-cli".into(), "bash".into()], timeout_secs: 45, max_output_bytes: 256 * 1024, allow_write: false } }
        }

        fn is_allowed(&self, bin: &str) -> bool {
            let base = Path::new(bin).file_name().and_then(|s| s.to_str()).unwrap_or(bin);
            self.policy.allowed_bins.iter().any(|b| b == base)
        }

        pub fn run(&self, bin: &str, args: &[&str]) -> anyhow::Result<SandboxResult> {
            if !self.is_allowed(bin) { anyhow::bail!("sandbox blocked binary: {}", bin); }
            let start = Instant::now();
            let mut cmd = Command::new(bin);
            cmd.args(args)
                .current_dir(&self.policy.workdir)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .env("NILO_SANDBOX", "1");
            if !self.policy.allow_write { cmd.env("NILO_READONLY_HINT", "1"); }
            let mut child = cmd.spawn()?;
            loop {
                if let Some(status) = child.try_wait()? {
                    let mut stdout = Vec::new();
                    let mut stderr = Vec::new();
                    if let Some(mut o) = child.stdout.take() { let _ = o.read_to_end(&mut stdout); }
                    if let Some(mut e) = child.stderr.take() { let _ = e.read_to_end(&mut stderr); }
                    stdout.truncate(self.policy.max_output_bytes);
                    stderr.truncate(self.policy.max_output_bytes);
                    return Ok(SandboxResult { ok: status.success(), status: status.code(), stdout: String::from_utf8_lossy(&stdout).to_string(), stderr: String::from_utf8_lossy(&stderr).to_string(), elapsed_ms: start.elapsed().as_millis() });
                }
                if start.elapsed().as_secs() > self.policy.timeout_secs {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Ok(SandboxResult { ok: false, status: None, stdout: String::new(), stderr: format!("timeout after {}s", self.policy.timeout_secs), elapsed_ms: start.elapsed().as_millis() });
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }

        pub fn cargo_check(&self) -> anyhow::Result<SandboxResult> {
            self.run("cargo", &["check"])
        }
    }

    #[derive(Debug, Clone)]
    pub struct EvolutionPatch {
        pub target: PathBuf,
        pub before: String,
        pub after: String,
        pub label: String,
    }

    #[derive(Debug, Clone)]
    pub struct EvolutionReport {
        pub accepted: bool,
        pub backup: Option<PathBuf>,
        pub reason: String,
        pub check_log: String,
    }

    pub struct NativeEvolutionLoop { pub sandbox: NativeSandboxOS }

    impl NativeEvolutionLoop {
        pub fn new(workdir: PathBuf) -> Self { Self { sandbox: NativeSandboxOS::new(workdir) } }

        pub fn apply_patch_with_rollback(&self, patch: EvolutionPatch) -> anyhow::Result<EvolutionReport> {
            if !patch.target.starts_with(&self.sandbox.policy.workdir) && patch.target.is_absolute() {
                anyhow::bail!("target outside sandbox workdir");
            }
            let target = if patch.target.is_absolute() { patch.target.clone() } else { self.sandbox.policy.workdir.join(&patch.target) };
            let original = fs::read_to_string(&target).unwrap_or_default();
            if !patch.before.is_empty() && !original.contains(&patch.before) {
                return Ok(EvolutionReport { accepted: false, backup: None, reason: "patch context not found".into(), check_log: String::new() });
            }
            let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
            let backup = target.with_extension(format!("module15_{}.bak", ts));
            fs::write(&backup, original.as_bytes())?;
            let new_content = if patch.before.is_empty() { patch.after.clone() } else { original.replace(&patch.before, &patch.after) };
            fs::write(&target, new_content)?;
            let check = self.sandbox.cargo_check()?;
            if check.ok {
                Ok(EvolutionReport { accepted: true, backup: Some(backup), reason: format!("accepted: {}", patch.label), check_log: format!("{}\n{}", check.stdout, check.stderr) })
            } else {
                let backup_content = fs::read_to_string(&backup).unwrap_or_default();
                fs::write(&target, backup_content)?;
                Ok(EvolutionReport { accepted: false, backup: Some(backup), reason: "cargo check failed; rollback applied".into(), check_log: format!("{}\n{}", check.stdout, check.stderr) })
            }
        }

        pub fn generate_patch_plan(&self, error_log: &str) -> String {
            let mut plan = String::new();
            plan.push_str("# Native Evolution Patch Plan module15\n\n");
            if error_log.contains("unresolved import") { plan.push_str("- Add missing dependency/import or gate feature behind optional adapter.\n"); }
            if error_log.contains("mismatched types") { plan.push_str("- Add explicit conversion and map Candle errors into anyhow.\n"); }
            if error_log.contains("borrow") || error_log.contains("lifetime") { plan.push_str("- Clone owned values before chaining references from temporaries.\n"); }
            if plan.lines().count() <= 2 { plan.push_str("- Run cargo check and apply minimal context patch with rollback.\n"); }
            plan
        }
    }

    pub fn detect_ram_mb_native() -> usize {
        if let Ok(s) = fs::read_to_string("/proc/meminfo") {
            for line in s.lines() {
                if line.starts_with("MemTotal:") {
                    let kb = line.split_whitespace().nth(1).and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
                    return kb / 1024;
                }
            }
        }
        0
    }

    pub fn run_native_ops_cli(project_root: &Path) -> anyhow::Result<PathBuf> {
        let out_dir = project_root.join("nilo_native_ops");
        fs::create_dir_all(&out_dir)?;
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let ram_mb = detect_ram_mb_native();
        let mut dist = NativeDistributedRuntime::from_env(threads, ram_mb);
        dist.health_check();
        let total_bytes = WalkDir::new(project_root).into_iter().filter_map(|e| e.ok()).filter(|e| e.file_type().is_file()).filter_map(|e| e.metadata().ok().map(|m| m.len())).sum::<u64>();
        let dist_report = dist.write_report(project_root, total_bytes)?;

        let sandbox = NativeSandboxOS::new(std::env::current_dir().unwrap_or_else(|_| project_root.to_path_buf()));
        let check = sandbox.cargo_check().unwrap_or(SandboxResult { ok: false, status: None, stdout: String::new(), stderr: "cargo check could not run".into(), elapsed_ms: 0 });
        let evo = NativeEvolutionLoop::new(std::env::current_dir().unwrap_or_else(|_| project_root.to_path_buf()));
        let patch_plan = evo.generate_patch_plan(&format!("{}\n{}", check.stdout, check.stderr));

        let report = out_dir.join("native_ops_module15_report.md");
        let mut s = String::new();
        s.push_str("# Nilo Native Ops module15\n\n");
        s.push_str("## Hardware\n");
        s.push_str(&format!("threads={} ram_mb={}\n\n", threads, ram_mb));
        s.push_str("## Distributed Runtime\n");
        s.push_str(&format!("distributed_report={:?}\n\n", dist_report));
        s.push_str("## Sandbox Cargo Check\n");
        s.push_str(&format!("ok={} status={:?} elapsed_ms={}\n\n", check.ok, check.status, check.elapsed_ms));
        s.push_str("```text\n");
        s.push_str(&check.stdout);
        s.push_str(&check.stderr);
        s.push_str("\n```\n\n");
        s.push_str("## Evolution Patch Plan\n");
        s.push_str(&patch_plan);
        fs::write(&report, s)?;
        Ok(report)
    }
}
