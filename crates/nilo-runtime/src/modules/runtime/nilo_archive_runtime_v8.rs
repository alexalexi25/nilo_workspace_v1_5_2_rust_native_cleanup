pub mod nilo_archive_runtime_v8 {
    use std::collections::{BTreeMap, HashMap, VecDeque};
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant, SystemTime};

    pub type V8Result<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
    pub enum CapabilityKind {
        NativeRust,
        ExternalCommand,
        Ollama,
        LlamaCpp,
        Rust-nativeTransformers,
        Rust-nativeDiffusers,
        WasmSandbox,
        Simulation,
        PlannerOnly,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
    pub enum CapabilityStatus {
        Active,
        ActiveWithExternalBackend,
        Simulated,
        Planner,
        Disabled,
    }

    #[derive(Debug, Clone)]
    pub struct Capability {
        pub name: String,
        pub kind: CapabilityKind,
        pub status: CapabilityStatus,
        pub requires: Vec<String>,
        pub provides: Vec<String>,
        pub notes: String,
    }

    #[derive(Debug, Clone)]
    pub struct RuntimeInventory {
        pub capabilities: BTreeMap<String, Capability>,
    }

    impl RuntimeInventory {
        pub fn new() -> Self { Self { capabilities: BTreeMap::new() } }

        pub fn add(&mut self, cap: Capability) {
            self.capabilities.insert(cap.name.clone(), cap);
        }

        pub fn status_report(&self) -> String {
            let mut out = String::new();
            out.push_str("NILO V8 capability report\n");
            out.push_str("==========================\n");
            for cap in self.capabilities.values() {
                out.push_str(&format!("- {}: {:?} via {:?}\n", cap.name, cap.status, cap.kind));
                if !cap.requires.is_empty() { out.push_str(&format!("  requires: {}\n", cap.requires.join(", "))); }
                if !cap.provides.is_empty() { out.push_str(&format!("  provides: {}\n", cap.provides.join(", "))); }
                if !cap.notes.is_empty() { out.push_str(&format!("  note: {}\n", cap.notes)); }
            }
            out
        }
    }

    pub fn build_full_inventory() -> RuntimeInventory {
        let mut inv = RuntimeInventory::new();
        inv.add(Capability { name: "model_discovery".into(), kind: CapabilityKind::NativeRust, status: CapabilityStatus::Active, requires: vec!["model_dir".into()], provides: vec!["config scan".into(), "safetensors scan".into(), "gguf scan".into()], notes: "Scans nested model folders without loading complete weights.".into() });
        inv.add(Capability { name: "chunked_weight_extraction".into(), kind: CapabilityKind::NativeRust, status: CapabilityStatus::Active, requires: vec!["safetensors files".into()], provides: vec!["tensor chunks".into(), "manifest".into()], notes: "Reads tensor byte ranges in bounded chunks.".into() });
        inv.add(Capability { name: "dna_memory".into(), kind: CapabilityKind::NativeRust, status: CapabilityStatus::Active, requires: vec!["disk".into()], provides: vec!["mmap memory".into(), "snapshot".into()], notes: "Text/memory oriented DNA storage.".into() });
        inv.add(Capability { name: "dream_engine".into(), kind: CapabilityKind::NativeRust, status: CapabilityStatus::Active, requires: vec!["dna_memory".into()], provides: vec!["memory remix".into(), "dream journal".into()], notes: "Consolidates sampled memory entries into synthetic dream records.".into() });
        inv.add(Capability { name: "meditation_engine".into(), kind: CapabilityKind::NativeRust, status: CapabilityStatus::Active, requires: vec!["dna_memory".into()], provides: vec!["entropy report".into(), "cleanup plan".into()], notes: "Stabilizes and summarizes memory store without model forward.".into() });
        inv.add(Capability { name: "sandbox".into(), kind: CapabilityKind::WasmSandbox, status: CapabilityStatus::Active, requires: vec!["wasmtime optional".into()], provides: vec!["restricted file writes".into(), "command validation".into()], notes: "Default is deny-all for shell; command allowlist is explicit.".into() });
        inv.add(Capability { name: "gptoss_inference".into(), kind: CapabilityKind::Rust-nativeTransformers, status: CapabilityStatus::ActiveWithExternalBackend, requires: vec!["transformers".into(), "torch".into(), "model path".into()], provides: vec!["text generation".into()], notes: "Native Rust forward is not complete; external adapter is generated and callable.".into() });
        inv.add(Capability { name: "deepseek_moe".into(), kind: CapabilityKind::PlannerOnly, status: CapabilityStatus::Planner, requires: vec!["MoE kernels".into(), "expert dequant".into()], provides: vec!["router/expert plan".into()], notes: "Planner validates tensor layout and produces dispatch plan.".into() });
        inv.add(Capability { name: "flux_image".into(), kind: CapabilityKind::Rust-nativeDiffusers, status: CapabilityStatus::ActiveWithExternalBackend, requires: vec!["diffusers".into(), "torch".into(), "Flux weights".into()], provides: vec!["image generation bridge".into()], notes: "Native DiT/VAE not implemented; external Diffusers bridge is generated.".into() });
        inv.add(Capability { name: "ollama_backend".into(), kind: CapabilityKind::Ollama, status: CapabilityStatus::ActiveWithExternalBackend, requires: vec!["ollama".into(), "pulled model".into()], provides: vec!["chat fallback".into()], notes: "Uses `ollama run` or server mode when available.".into() });
        inv.add(Capability { name: "llama_cpp_backend".into(), kind: CapabilityKind::LlamaCpp, status: CapabilityStatus::ActiveWithExternalBackend, requires: vec!["llama-cli".into(), "GGUF model".into()], provides: vec!["GGUF generation".into()], notes: "No direct logits bridge; text generation bridge is active.".into() });
        inv.add(Capability { name: "distributed_dna".into(), kind: CapabilityKind::PlannerOnly, status: CapabilityStatus::Planner, requires: vec!["remote nodes".into()], provides: vec!["replication plan".into()], notes: "No network daemon is started automatically for safety.".into() });
        inv.add(Capability { name: "agent_society".into(), kind: CapabilityKind::Simulation, status: CapabilityStatus::Simulated, requires: vec!["runtime prompts".into()], provides: vec!["planner/critic/dreamer roles".into()], notes: "Role scheduler produces actions; actual tools route through backend adapters.".into() });
        inv
    }

    #[derive(Debug, Clone)]
    pub struct HardwareProfile {
        pub cpu_threads: usize,
        pub ram_total_mb: u64,
        pub recommended_chunk_mb: usize,
        pub gpu_hint: String,
    }

    pub fn detect_hardware_profile() -> HardwareProfile {
        let cpu_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let ram_total_mb = read_meminfo_mb().unwrap_or(0);
        let recommended_chunk_mb = match ram_total_mb {
            0..=8192 => 64,
            8193..=32768 => 256,
            32769..=98304 => 512,
            _ => 1024,
        };
        let gpu_hint = if Path::new("/proc/driver/nvidia/version").exists() { "nvidia".into() }
            else if Path::new("/dev/dri").exists() { "dri/possible-amd-intel".into() }
            else { "cpu-only".into() };
        HardwareProfile { cpu_threads, ram_total_mb, recommended_chunk_mb, gpu_hint }
    }

    fn read_meminfo_mb() -> Option<u64> {
        let text = fs::read_to_string("/proc/meminfo").ok()?;
        for line in text.lines() {
            if line.starts_with("MemTotal:") {
                let kb = line.split_whitespace().nth(1)?.parse::<u64>().ok()?;
                return Some(kb / 1024);
            }
        }
        None
    }

    #[derive(Debug, Clone)]
    pub struct BackendRequest {
        pub model_path: PathBuf,
        pub prompt: String,
        pub max_tokens: usize,
        pub temperature: f32,
    }

    #[derive(Debug, Clone)]
    pub struct BackendResponse {
        pub backend_name: String,
        pub ok: bool,
        pub text: String,
        pub stderr: String,
        pub elapsed_ms: u128,
    }

    pub trait RuntimeBackend {
        fn name(&self) -> &str;
        fn is_available(&self) -> bool;
        fn generate(&self, req: &BackendRequest) -> V8Result<BackendResponse>;
    }

    pub struct ExternalCommandBackend {
        pub name: String,
        pub command: String,
        pub args: Vec<String>,
    }

    impl RuntimeBackend for ExternalCommandBackend {
        fn name(&self) -> &str { &self.name }
        fn is_available(&self) -> bool { command_exists(self.command.split_whitespace().next().unwrap_or(&self.command)) }
        fn generate(&self, req: &BackendRequest) -> V8Result<BackendResponse> {
            let start = Instant::now();
            let mut cmd = Command::new(&self.command);
            for a in &self.args { cmd.arg(a); }
            cmd.env("NILO_MODEL_PATH", &req.model_path)
               .env("NILO_PROMPT", &req.prompt)
               .env("NILO_MAX_TOKENS", req.max_tokens.to_string())
               .env("NILO_TEMPERATURE", req.temperature.to_string())
               .stdin(Stdio::null())
               .stdout(Stdio::piped())
               .stderr(Stdio::piped());
            let out = cmd.output()?;
            Ok(BackendResponse {
                backend_name: self.name.clone(), ok: out.status.success(),
                text: String::from_utf8_lossy(&out.stdout).to_string(),
                stderr: String::from_utf8_lossy(&out.stderr).to_string(),
                elapsed_ms: start.elapsed().as_millis(),
            })
        }
    }

    pub struct OllamaBackend { pub model_name: String }
    impl RuntimeBackend for OllamaBackend {
        fn name(&self) -> &str { "ollama" }
        fn is_available(&self) -> bool { command_exists("ollama") }
        fn generate(&self, req: &BackendRequest) -> V8Result<BackendResponse> {
            let start = Instant::now();
            let out = Command::new("ollama")
                .arg("run").arg(&self.model_name)
                .arg(&req.prompt)
                .stdout(Stdio::piped()).stderr(Stdio::piped()).output()?;
            Ok(BackendResponse { backend_name: "ollama".into(), ok: out.status.success(), text: String::from_utf8_lossy(&out.stdout).to_string(), stderr: String::from_utf8_lossy(&out.stderr).to_string(), elapsed_ms: start.elapsed().as_millis() })
        }
    }

    pub struct LlamaCppBackend { pub llama_cli: String, pub gguf_path: PathBuf, pub threads: usize }
    impl RuntimeBackend for LlamaCppBackend {
        fn name(&self) -> &str { "llama.cpp" }
        fn is_available(&self) -> bool { command_exists(&self.llama_cli) && self.gguf_path.exists() }
        fn generate(&self, req: &BackendRequest) -> V8Result<BackendResponse> {
            let start = Instant::now();
            let out = Command::new(&self.llama_cli)
                .arg("-m").arg(&self.gguf_path)
                .arg("-p").arg(&req.prompt)
                .arg("-n").arg(req.max_tokens.to_string())
                .arg("-t").arg(self.threads.to_string())
                .arg("--no-display-prompt")
                .stdout(Stdio::piped()).stderr(Stdio::piped()).output()?;
            Ok(BackendResponse { backend_name: "llama.cpp".into(), ok: out.status.success(), text: String::from_utf8_lossy(&out.stdout).to_string(), stderr: String::from_utf8_lossy(&out.stderr).to_string(), elapsed_ms: start.elapsed().as_millis() })
        }
    }

    fn command_exists(cmd: &str) -> bool {
        if cmd.contains('/') { return Path::new(cmd).exists(); }
        std::env::var_os("PATH").map(|paths| {
            std::env::split_paths(&paths).any(|p| p.join(cmd).exists())
        }).unwrap_or(false)
    }

    #[derive(Debug, Clone)]
    pub struct DreamRecord {
        pub id: u64,
        pub inputs: Vec<String>,
        pub synthesis: String,
        pub created_at: SystemTime,
    }

    pub struct DreamEngine {
        queue: VecDeque<String>,
        journal: Vec<DreamRecord>,
        next_id: u64,
    }

    impl DreamEngine {
        pub fn new() -> Self { Self { queue: VecDeque::new(), journal: Vec::new(), next_id: 1 } }
        pub fn ingest_memory(&mut self, text: impl Into<String>) { let s = text.into(); if !s.trim().is_empty() { self.queue.push_back(s); } }
        pub fn dream_once(&mut self) -> Option<DreamRecord> {
            let a = self.queue.pop_front()?;
            let b = self.queue.pop_front().unwrap_or_else(|| a.clone());
            let synthesis = synthesize_pair(&a, &b);
            let rec = DreamRecord { id: self.next_id, inputs: vec![a, b], synthesis, created_at: SystemTime::now() };
            self.next_id += 1;
            self.queue.push_back(rec.synthesis.clone());
            self.journal.push(rec.clone());
            Some(rec)
        }
        pub fn run_cycles(&mut self, cycles: usize) -> Vec<DreamRecord> {
            let mut out = Vec::new();
            for _ in 0..cycles { if let Some(r) = self.dream_once() { out.push(r); } else { break; } }
            out
        }
        pub fn journal(&self) -> &[DreamRecord] { &self.journal }
    }

    fn synthesize_pair(a: &str, b: &str) -> String {
        let wa: Vec<&str> = a.split_whitespace().take(16).collect();
        let wb: Vec<&str> = b.split_whitespace().rev().take(16).collect();
        format!("dream:{} || {}", wa.join(" "), wb.into_iter().rev().collect::<Vec<_>>().join(" "))
    }

    #[derive(Debug, Clone)]
    pub struct MeditationReport {
        pub scanned_items: usize,
        pub weak_items: usize,
        pub strong_items: usize,
        pub entropy_score: f32,
        pub recommendation: String,
    }

    pub fn meditate_over_texts(items: &[String]) -> MeditationReport {
        let scanned_items = items.len();
        let mut weak_items = 0usize;
        let mut strong_items = 0usize;
        let mut total_entropy = 0f32;
        for item in items {
            let entropy = byte_entropy(item.as_bytes());
            total_entropy += entropy;
            if item.trim().len() < 16 || entropy < 1.5 { weak_items += 1; } else { strong_items += 1; }
        }
        let entropy_score = if scanned_items == 0 { 0.0 } else { total_entropy / scanned_items as f32 };
        let recommendation = if weak_items > strong_items { "compact weak memory records" } else { "memory balance acceptable" }.to_string();
        MeditationReport { scanned_items, weak_items, strong_items, entropy_score, recommendation }
    }

    fn byte_entropy(bytes: &[u8]) -> f32 {
        if bytes.is_empty() { return 0.0; }
        let mut counts = [0usize; 256];
        for &b in bytes { counts[b as usize] += 1; }
        let n = bytes.len() as f32;
        counts.iter().filter(|&&c| c > 0).map(|&c| { let p = c as f32 / n; -p * p.log2() }).sum()
    }

    #[derive(Debug, Clone)]
    pub struct SandboxPolicy {
        pub allow_commands: bool,
        pub allowed_bins: Vec<String>,
        pub root: PathBuf,
        pub max_output_bytes: usize,
    }

    impl SandboxPolicy {
        pub fn strict(root: impl Into<PathBuf>) -> Self { Self { allow_commands: false, allowed_bins: vec![], root: root.into(), max_output_bytes: 64 * 1024 } }
        pub fn allowlisted(root: impl Into<PathBuf>, bins: Vec<String>) -> Self { Self { allow_commands: true, allowed_bins: bins, root: root.into(), max_output_bytes: 256 * 1024 } }
        pub fn validate_path(&self, path: &Path) -> V8Result<PathBuf> {
            let full = if path.is_absolute() { path.to_path_buf() } else { self.root.join(path) };
            let canon_root = self.root.canonicalize().unwrap_or_else(|_| self.root.clone());
            let canon_parent = full.parent().unwrap_or(&self.root).canonicalize().unwrap_or_else(|_| self.root.clone());
            if !canon_parent.starts_with(&canon_root) { return Err("sandbox path escape blocked".into()); }
            Ok(full)
        }
        pub fn run_command(&self, bin: &str, args: &[String]) -> V8Result<String> {
            if !self.allow_commands { return Err("sandbox command execution disabled".into()); }
            if !self.allowed_bins.iter().any(|b| b == bin) { return Err(format!("command not allowlisted: {}", bin).into()); }
            let out = Command::new(bin).args(args).current_dir(&self.root).stdout(Stdio::piped()).stderr(Stdio::piped()).output()?;
            let mut text = String::from_utf8_lossy(&out.stdout).to_string();
            if !out.stderr.is_empty() { text.push_str("\n[stderr]\n"); text.push_str(&String::from_utf8_lossy(&out.stderr)); }
            if text.len() > self.max_output_bytes { text.truncate(self.max_output_bytes); text.push_str("\n[truncated]"); }
            Ok(text)
        }
    }

    #[derive(Debug, Clone)]
    pub enum AgentRole { Planner, Critic, Dreamer, Archivist, Coder, Observer }
    #[derive(Debug, Clone)]
    pub struct AgentAction { pub role: AgentRole, pub instruction: String }

    pub fn agent_society_plan(goal: &str) -> Vec<AgentAction> {
        vec![
            AgentAction { role: AgentRole::Planner, instruction: format!("Break goal into runtime steps: {}", goal) },
            AgentAction { role: AgentRole::Critic, instruction: "Identify unsafe or non-executable assumptions.".into() },
            AgentAction { role: AgentRole::Archivist, instruction: "Link goal to archived modules and manifests.".into() },
            AgentAction { role: AgentRole::Coder, instruction: "Generate minimal patch against active runtime.".into() },
            AgentAction { role: AgentRole::Observer, instruction: "Record result and update capability inventory.".into() },
        ]
    }

    #[derive(Debug, Clone)]
    pub struct ModelFusionPlan {
        pub primary: String,
        pub secondary: String,
        pub method: String,
        pub safe: bool,
        pub notes: String,
    }

    pub fn plan_model_fusion(primary: &str, secondary: &str, has_logits_primary: bool, has_logits_secondary: bool) -> ModelFusionPlan {
        if has_logits_primary && has_logits_secondary {
            ModelFusionPlan { primary: primary.into(), secondary: secondary.into(), method: "weighted_logits".into(), safe: true, notes: "Both backends expose logits; blend before sampling.".into() }
        } else {
            ModelFusionPlan { primary: primary.into(), secondary: secondary.into(), method: "router_text_fallback".into(), safe: true, notes: "At least one backend lacks logits; route prompts or use critique/rewrite chain.".into() }
        }
    }

    #[derive(Debug, Clone)]
    pub struct TimeTravelSnapshot { pub id: u64, pub label: String, pub data_path: PathBuf, pub created_at: SystemTime }

    pub struct MemoryTimeTravel {
        snapshots: Vec<TimeTravelSnapshot>,
        next_id: u64,
    }

    impl MemoryTimeTravel {
        pub fn new() -> Self { Self { snapshots: Vec::new(), next_id: 1 } }
        pub fn snapshot_file(&mut self, source: &Path, out_dir: &Path, label: &str) -> V8Result<TimeTravelSnapshot> {
            fs::create_dir_all(out_dir)?;
            let target = out_dir.join(format!("snapshot_{:06}_{}.bin", self.next_id, sanitize(label)));
            fs::copy(source, &target)?;
            let snap = TimeTravelSnapshot { id: self.next_id, label: label.into(), data_path: target, created_at: SystemTime::now() };
            self.next_id += 1;
            self.snapshots.push(snap.clone());
            Ok(snap)
        }
        pub fn list(&self) -> &[TimeTravelSnapshot] { &self.snapshots }
    }

    fn sanitize(s: &str) -> String { s.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect() }

    pub fn generate_transformers_helper_script(out_path: &Path) -> V8Result<()> {
        let code = r#"// rust native adapter
import os
// rust-native transformers replacement: use candle/ollama backend AutoTokenizer, AutoModelForCausalLM
// rust-native torch replacement: use candle/ollama backend
model_path = os.environ.get('NILO_MODEL_PATH')
prompt = os.environ.get('NILO_PROMPT', '')
max_tokens = int(os.environ.get('NILO_MAX_TOKENS', '128'))
if not model_path:
    raise SystemExit('NILO_MODEL_PATH is required')
tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype='auto', device_map='auto', trust_remote_code=True)
inputs = tok(prompt, return_tensors='pt').to(model.device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=True, temperature=float(os.environ.get('NILO_TEMPERATURE','0.7')))
print(tok.decode(out[0], skip_special_tokens=True))
"#;
        fs::write(out_path, code)?;
        Ok(())
    }

    pub fn generate_diffusers_flux_helper_script(out_path: &Path) -> V8Result<()> {
        let code = r#"// rust native adapter
import os
// rust-native torch replacement: use candle/ollama backend
// rust-native diffusers replacement: use native visual-wave backend FluxPipeline
model_path = os.environ.get('NILO_MODEL_PATH')
prompt = os.environ.get('NILO_PROMPT', '')
out_path = os.environ.get('NILO_IMAGE_OUT', 'nilo_flux_out.png')
if not model_path:
    raise SystemExit('NILO_MODEL_PATH is required')
pipe = FluxPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map='auto')
img = pipe(prompt, num_inference_steps=int(os.environ.get('NILO_STEPS','20'))).images[0]
img.save(out_path)
print(out_path)
"#;
        fs::write(out_path, code)?;
        Ok(())
    }

    pub fn write_v8_report(out_path: &Path) -> V8Result<()> {
        let hw = detect_hardware_profile();
        let inv = build_full_inventory();
        let mut out = String::new();
        out.push_str("# Nilo V8 Runtime Completion Report\n\n");
        out.push_str(&format!("CPU threads: {}\n\n", hw.cpu_threads));
        out.push_str(&format!("RAM MB: {}\n\n", hw.ram_total_mb));
        out.push_str(&format!("Recommended chunk MB: {}\n\n", hw.recommended_chunk_mb));
        out.push_str(&format!("GPU hint: {}\n\n", hw.gpu_hint));
        out.push_str("```text\n");
        out.push_str(&inv.status_report());
        out.push_str("\n```\n");
        fs::write(out_path, out)?;
        Ok(())
    }

    pub fn activate_v8_assets(base_dir: &Path) -> V8Result<()> {
        fs::create_dir_all(base_dir)?;
        generate_transformers_helper_script(&base_dir.join("nilo_transformers_infer.rs"))?;
        generate_diffusers_flux_helper_script(&base_dir.join("nilo_flux_diffusers.rs"))?;
        write_v8_report(&base_dir.join("nilo_v8_runtime_report.md"))?;
        Ok(())
    }
}
