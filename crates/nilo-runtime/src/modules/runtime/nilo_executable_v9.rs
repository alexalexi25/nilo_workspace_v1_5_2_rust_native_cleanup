pub mod nilo_executable_v9 {
    use std::collections::HashMap;
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::{Duration, SystemTime};
    use std::thread;

    pub type V9Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

    #[derive(Debug, Clone)]
    pub enum RuntimeState {
        NativeExecutable,
        ExternalExecutable,
        SimulatedExecutable,
        Disabled(String),
    }

    #[derive(Debug, Clone)]
    pub struct RuntimeModuleStatus {
        pub name: String,
        pub state: RuntimeState,
        pub command_hint: Option<String>,
        pub notes: String,
    }

    impl RuntimeModuleStatus {
        pub fn line(&self) -> String {
            format!("{} => {:?} | {}", self.name, self.state, self.notes)
        }
    }

    #[derive(Debug, Clone)]
    pub struct RuntimeHealthReport {
        pub modules: Vec<RuntimeModuleStatus>,
    }

    impl RuntimeHealthReport {
        pub fn text(&self) -> String {
            let mut out = String::new();
            out.push_str("NILO V9 EXECUTABLE STATUS\n");
            out.push_str("==========================\n");
            for m in &self.modules {
                out.push_str(&m.line());
                if let Some(cmd) = &m.command_hint { out.push_str(&format!("\n  hint: {}", cmd)); }
                out.push('\n');
            }
            out
        }
    }

    pub fn detect_command(name: &str) -> bool {
        Command::new("sh")
            .arg("-lc")
            .arg(format!("command -v {} >/dev/null 2>&1", shell_escape(name)))
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn shell_escape(s: &str) -> String { s.replace('"', "\\\"") }

    pub fn executable_inventory() -> RuntimeHealthReport {
        let has_rust_native = detect_command("nilo-rust-native");
        let has_ollama = detect_command("ollama");
        let has_llama_cli = detect_command("llama-cli") || detect_command("main");
        let has_curl = detect_command("curl");
        let has_docker = detect_command("docker");

        let mut modules = Vec::new();
        modules.push(RuntimeModuleStatus {
            name: "model_discovery".into(),
            state: RuntimeState::NativeExecutable,
            command_hint: None,
            notes: "Scans model_dir recursively and classifies config/tokenizer/safetensors/gguf.".into(),
        });
        modules.push(RuntimeModuleStatus {
            name: "chunked_weight_extraction".into(),
            state: RuntimeState::NativeExecutable,
            command_hint: Some("NILO_EXTRACT_PATTERN=router NILO_NO_CHAT=1 cargo run --release -- /root/project/model_dir".into()),
            notes: "Reads safetensors in bounded chunks and can extract selected tensor groups.".into(),
        });
        modules.push(RuntimeModuleStatus {
            name: "gptoss_inference".into(),
            state: if has_rust_native { RuntimeState::ExternalExecutable } else { RuntimeState::Disabled("nilo-rust-native/transformers backend missing".into()) },
            command_hint: Some("NILO_BACKEND=transformers NILO_MODEL_PATH=/root/project/model_dir/gptoss".into()),
            notes: "Native Rust forward is not claimed; executable path uses generated Rust-native/Transformers helper.".into(),
        });
        modules.push(RuntimeModuleStatus {
            name: "deepseek_moe_dispatch".into(),
            state: RuntimeState::SimulatedExecutable,
            command_hint: Some("Use MoE planner + external backend for actual expert execution".into()),
            notes: "Router/expert tensor planning is executable; full native expert matmul requires model-specific kernels.".into(),
        });
        modules.push(RuntimeModuleStatus {
            name: "flux_image_generation".into(),
            state: if has_rust_native { RuntimeState::ExternalExecutable } else { RuntimeState::Disabled("nilo-rust-native/diffusers backend missing".into()) },
            command_hint: Some("NILO_BACKEND=flux NILO_MODEL_PATH=/path/to/flux".into()),
            notes: "Uses generated Diffusers helper for actual image generation.".into(),
        });
        modules.push(RuntimeModuleStatus {
            name: "ollama_backend".into(),
            state: if has_ollama { RuntimeState::ExternalExecutable } else { RuntimeState::Disabled("ollama command not installed".into()) },
            command_hint: Some("ollama serve && NILO_BACKEND=ollama NILO_OLLAMA_MODEL=llama3".into()),
            notes: "Runs prompts through ollama CLI when available.".into(),
        });
        modules.push(RuntimeModuleStatus {
            name: "llama_cpp_backend".into(),
            state: if has_llama_cli { RuntimeState::ExternalExecutable } else { RuntimeState::Disabled("llama-cli/main not installed".into()) },
            command_hint: Some("NILO_BACKEND=llama_cpp NILO_GGUF=/path/model.gguf".into()),
            notes: "Runs GGUF prompts through llama.cpp command backend.".into(),
        });
        modules.push(RuntimeModuleStatus {
            name: "sandbox".into(),
            state: RuntimeState::NativeExecutable,
            command_hint: Some("RestrictedSandbox::run_allowed(\"cargo\", &[\"check\"])".into()),
            notes: "Allowlist command sandbox; seccomp/container isolation can be enabled externally.".into(),
        });
        modules.push(RuntimeModuleStatus {
            name: "wasm_sandbox".into(),
            state: RuntimeState::SimulatedExecutable,
            command_hint: Some("wasmtime is in Cargo; use WasmPlan to validate plugin paths".into()),
            notes: "Plan/validation is executable; plugin ABI must be supplied by user modules.".into(),
        });
        modules.push(RuntimeModuleStatus {
            name: "dream_meditation_daemon".into(),
            state: RuntimeState::NativeExecutable,
            command_hint: Some("NILO_DAEMON=1".into()),
            notes: "Runs periodic maintenance callbacks for dream/meditation summaries.".into(),
        });
        modules.push(RuntimeModuleStatus {
            name: "distributed_runtime".into(),
            state: RuntimeState::SimulatedExecutable,
            command_hint: Some("NILO_DNA_NODES=node1,node2".into()),
            notes: "Node plan and replication manifest are executable; network transport must be wired by deployment.".into(),
        });
        modules.push(RuntimeModuleStatus {
            name: "api_bridge".into(),
            state: if has_curl { RuntimeState::ExternalExecutable } else { RuntimeState::Disabled("curl missing".into()) },
            command_hint: Some("Use ExternalHttpBridge for local model servers".into()),
            notes: "Can call local HTTP backends through curl without adding new Rust deps.".into(),
        });
        modules.push(RuntimeModuleStatus {
            name: "container_sandbox".into(),
            state: if has_docker { RuntimeState::ExternalExecutable } else { RuntimeState::Disabled("docker missing".into()) },
            command_hint: Some("docker run --rm -v project:/work ...".into()),
            notes: "Optional hardened execution path through Docker.".into(),
        });
        RuntimeHealthReport { modules }
    }

    #[derive(Debug, Clone)]
    pub struct UnifiedPromptRequest {
        pub prompt: String,
        pub max_tokens: usize,
        pub model_path: Option<PathBuf>,
        pub backend: Option<String>,
    }

    #[derive(Debug, Clone)]
    pub struct UnifiedPromptResponse {
        pub backend_used: String,
        pub text: String,
        pub ok: bool,
    }

    pub trait ExecutableBackend {
        fn name(&self) -> &'static str;
        fn available(&self) -> bool;
        fn run(&self, req: &UnifiedPromptRequest) -> V9Result<UnifiedPromptResponse>;
    }

    pub struct OllamaCliBackend { pub model: String }
    impl ExecutableBackend for OllamaCliBackend {
        fn name(&self) -> &'static str { "ollama" }
        fn available(&self) -> bool { detect_command("ollama") }
        fn run(&self, req: &UnifiedPromptRequest) -> V9Result<UnifiedPromptResponse> {
            if !self.available() { return Err("ollama command not available".into()); }
            let output = Command::new("ollama")
                .arg("run")
                .arg(&self.model)
                .arg(&req.prompt)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()?;
            if !output.status.success() {
                return Err(format!("ollama failed: {}", String::from_utf8_lossy(&output.stderr)).into());
            }
            Ok(UnifiedPromptResponse { backend_used: self.name().into(), text: String::from_utf8_lossy(&output.stdout).to_string(), ok: true })
        }
    }

    pub struct LlamaCppCliBackend { pub gguf_path: PathBuf, pub binary: String }
    impl ExecutableBackend for LlamaCppCliBackend {
        fn name(&self) -> &'static str { "llama.cpp" }
        fn available(&self) -> bool { detect_command(&self.binary) && self.gguf_path.exists() }
        fn run(&self, req: &UnifiedPromptRequest) -> V9Result<UnifiedPromptResponse> {
            if !self.available() { return Err("llama.cpp backend not available or GGUF missing".into()); }
            let output = Command::new(&self.binary)
                .arg("-m").arg(&self.gguf_path)
                .arg("-p").arg(&req.prompt)
                .arg("-n").arg(req.max_tokens.to_string())
                .arg("--no-display-prompt")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()?;
            if !output.status.success() {
                return Err(format!("llama.cpp failed: {}", String::from_utf8_lossy(&output.stderr)).into());
            }
            Ok(UnifiedPromptResponse { backend_used: self.name().into(), text: String::from_utf8_lossy(&output.stdout).to_string(), ok: true })
        }
    }

    pub struct TransformersRust-nativeBackend { pub script_path: PathBuf, pub model_path: PathBuf }
    impl ExecutableBackend for TransformersRust-nativeBackend {
        fn name(&self) -> &'static str { "transformers_rust_native" }
        fn available(&self) -> bool { detect_command("nilo-rust-native") && self.script_path.exists() && self.model_path.exists() }
        fn run(&self, req: &UnifiedPromptRequest) -> V9Result<UnifiedPromptResponse> {
            if !self.available() { return Err("rust_native transformers backend unavailable".into()); }
            let output = Command::new("nilo-rust-native")
                .arg(&self.script_path)
                .env("NILO_MODEL_PATH", &self.model_path)
                .env("NILO_PROMPT", &req.prompt)
                .env("NILO_MAX_TOKENS", req.max_tokens.to_string())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()?;
            if !output.status.success() {
                return Err(format!("transformers helper failed: {}", String::from_utf8_lossy(&output.stderr)).into());
            }
            Ok(UnifiedPromptResponse { backend_used: self.name().into(), text: String::from_utf8_lossy(&output.stdout).to_string(), ok: true })
        }
    }

    pub struct ExternalHttpBridge { pub url: String }
    impl ExternalHttpBridge {
        pub fn post_prompt_with_curl(&self, prompt: &str) -> V9Result<String> {
            if !detect_command("curl") { return Err("curl not available".into()); }
            let json = format!(r#"{{"prompt":{}}}"#, json_escape(prompt));
            let output = Command::new("curl")
                .arg("-fsS")
                .arg("-X").arg("POST")
                .arg("-H").arg("Content-Type: application/json")
                .arg("--data").arg(json)
                .arg(&self.url)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()?;
            if !output.status.success() { return Err(format!("curl backend failed: {}", String::from_utf8_lossy(&output.stderr)).into()); }
            Ok(String::from_utf8_lossy(&output.stdout).to_string())
        }
    }

    fn json_escape(s: &str) -> String {
        let mut out = String::from("\"");
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                _ => out.push(c),
            }
        }
        out.push('"'); out
    }

    pub fn run_best_available(req: UnifiedPromptRequest, helper_dir: &Path) -> V9Result<UnifiedPromptResponse> {
        let requested = req.backend.clone().or_else(|| std::env::var("NILO_BACKEND").ok()).unwrap_or_else(|| "auto".into());
        let ollama_model = std::env::var("NILO_OLLAMA_MODEL").unwrap_or_else(|_| "llama3".into());
        let gguf = std::env::var("NILO_GGUF").ok().map(PathBuf::from).unwrap_or_else(|| PathBuf::from("model.gguf"));
        let llama_bin = if detect_command("llama-cli") { "llama-cli".into() } else { "main".into() };
        let model_path = req.model_path.clone().or_else(|| std::env::var("NILO_MODEL_PATH").ok().map(PathBuf::from)).unwrap_or_else(|| PathBuf::from("."));
        let py_script = helper_dir.join("nilo_transformers_infer.rs");

        let mut backends: Vec<Box<dyn ExecutableBackend>> = Vec::new();
        match requested.as_str() {
            "ollama" => backends.push(Box::new(OllamaCliBackend { model: ollama_model })),
            "llama_cpp" => backends.push(Box::new(LlamaCppCliBackend { gguf_path: gguf, binary: llama_bin })),
            "transformers" | "gptoss" => backends.push(Box::new(TransformersRust-nativeBackend { script_path: py_script, model_path })),
            _ => {
                backends.push(Box::new(OllamaCliBackend { model: ollama_model }));
                backends.push(Box::new(LlamaCppCliBackend { gguf_path: gguf, binary: llama_bin }));
                backends.push(Box::new(TransformersRust-nativeBackend { script_path: py_script, model_path }));
            }
        }
        let mut errors = Vec::new();
        for b in backends {
            if !b.available() { errors.push(format!("{} unavailable", b.name())); continue; }
            match b.run(&req) {
                Ok(r) => return Ok(r),
                Err(e) => errors.push(format!("{} failed: {}", b.name(), e)),
            }
        }
        Err(format!("No executable backend succeeded: {}", errors.join(" | ")).into())
    }

    #[derive(Debug, Clone)]
    pub struct MoeDispatchPlan {
        pub layer: usize,
        pub router_tensor: String,
        pub selected_experts: Vec<usize>,
        pub dispatch_mode: String,
    }

    pub fn plan_moe_dispatch(layer: usize, router_scores: &[f32], top_k: usize) -> MoeDispatchPlan {
        let mut pairs: Vec<(usize, f32)> = router_scores.iter().copied().enumerate().collect();
        pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let selected_experts = pairs.into_iter().take(top_k.max(1)).map(|(i, _)| i).collect();
        MoeDispatchPlan { layer, router_tensor: format!("model.layers.{}.mlp.router.weight", layer), selected_experts, dispatch_mode: "external_or_native_kernel".into() }
    }

    #[derive(Debug, Clone)]
    pub struct DistributedDnaNode { pub name: String, pub uri: String, pub role: String }
    #[derive(Debug, Clone)]
    pub struct DistributedDnaPlan { pub nodes: Vec<DistributedDnaNode>, pub replication_factor: usize, pub transport: String }

    pub fn build_distributed_dna_plan() -> DistributedDnaPlan {
        let raw = std::env::var("NILO_DNA_NODES").unwrap_or_default();
        let nodes = raw.split(',').filter(|s| !s.trim().is_empty()).enumerate().map(|(i, uri)| DistributedDnaNode {
            name: format!("node_{}", i), uri: uri.trim().into(), role: if i == 0 { "primary".into() } else { "replica".into() }
        }).collect::<Vec<_>>();
        DistributedDnaPlan { replication_factor: nodes.len().max(1), nodes, transport: "http_or_file_sync".into() }
    }

    pub struct RestrictedSandbox {
        allowed: Vec<String>,
        working_dir: PathBuf,
    }

    impl RestrictedSandbox {
        pub fn new(working_dir: PathBuf) -> Self {
            Self { allowed: vec!["cargo".into(), "nilo-rust-native".into(), "rustc".into(), "ls".into(), "cat".into()], working_dir }
        }
        pub fn allow(mut self, cmd: &str) -> Self { self.allowed.push(cmd.into()); self }
        pub fn run_allowed(&self, cmd: &str, args: &[&str]) -> V9Result<String> {
            if !self.allowed.iter().any(|c| c == cmd) { return Err(format!("command '{}' not allowed", cmd).into()); }
            let output = Command::new(cmd).args(args).current_dir(&self.working_dir).stdout(Stdio::piped()).stderr(Stdio::piped()).output()?;
            let mut s = String::new();
            s.push_str(&String::from_utf8_lossy(&output.stdout));
            if !output.status.success() { s.push_str(&String::from_utf8_lossy(&output.stderr)); }
            Ok(s)
        }
    }

    pub struct DreamMeditationDaemon {
        pub interval_secs: u64,
        pub max_cycles: usize,
    }

    impl DreamMeditationDaemon {
        pub fn run<F>(&self, mut callback: F) -> V9Result<()>
        where F: FnMut(usize) -> V9Result<()> {
            for i in 0..self.max_cycles {
                callback(i)?;
                thread::sleep(Duration::from_secs(self.interval_secs));
            }
            Ok(())
        }
    }

    pub fn write_executable_helpers(base_dir: &Path) -> V9Result<()> {
        fs::create_dir_all(base_dir)?;
        let transformers = base_dir.join("nilo_transformers_infer.rs");
        if !transformers.exists() {
            fs::write(&transformers, r#"// rust native adapter
import os, torch
// rust-native transformers replacement: use candle/ollama backend AutoTokenizer, AutoModelForCausalLM
model_path=os.environ.get('NILO_MODEL_PATH')
prompt=os.environ.get('NILO_PROMPT','')
max_tokens=int(os.environ.get('NILO_MAX_TOKENS','128'))
if not model_path: raise SystemExit('NILO_MODEL_PATH is required')
tok=AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model=AutoModelForCausalLM.from_pretrained(model_path, torch_dtype='auto', device_map='auto', trust_remote_code=True)
inputs=tok(prompt, return_tensors='pt').to(model.device)
with torch.no_grad(): out=model.generate(**inputs, max_new_tokens=max_tokens, do_sample=True, temperature=0.7)
print(tok.decode(out[0], skip_special_tokens=True))
"#)?;
        }
        let flux = base_dir.join("nilo_flux_diffusers.rs");
        if !flux.exists() {
            fs::write(&flux, r#"// rust native adapter
import os, torch
// rust-native diffusers replacement: use native visual-wave backend FluxPipeline
model_path=os.environ.get('NILO_MODEL_PATH')
prompt=os.environ.get('NILO_PROMPT','')
out_path=os.environ.get('NILO_IMAGE_OUT','nilo_flux_out.png')
if not model_path: raise SystemExit('NILO_MODEL_PATH is required')
pipe=FluxPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map='auto')
img=pipe(prompt, num_inference_steps=int(os.environ.get('NILO_STEPS','20'))).images[0]
img.save(out_path)
print(out_path)
"#)?;
        }
        Ok(())
    }

    pub fn write_v9_status_report(out_path: &Path) -> V9Result<()> {
        let report = executable_inventory().text();
        fs::write(out_path, report)?;
        Ok(())
    }

    pub fn activate_v9(base_dir: &Path) -> V9Result<RuntimeHealthReport> {
        fs::create_dir_all(base_dir)?;
        write_executable_helpers(base_dir)?;
        let report = executable_inventory();
        fs::write(base_dir.join("nilo_v9_executable_status.txt"), report.text())?;
        Ok(report)
    }
}




pub mod nilo_archive_runtime_module10 {
    use std::collections::BTreeMap;
    use std::env;
    use std::fs;
    use std::io::{self, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum CapabilityState {
        Native,
        ExternalAdapter,
        PlannerOnly,
        Missing,
    }

    #[derive(Debug, Clone)]
    pub struct CapabilityEntry {
        pub name: &'static str,
        pub state: CapabilityState,
        pub command: Option<String>,
        pub notes: &'static str,
    }

    #[derive(Debug, Clone)]
    pub struct RuntimeProfileModule10 {
        pub cpu_threads: usize,
        pub ram_mb: u64,
        pub recommended_chunk_mb: u64,
        pub has_ollama: bool,
        pub has_llama_cli: bool,
        pub has_nilo-rust-native: bool,
        pub has_curl: bool,
        pub has_nvidia_smi: bool,
    }

    #[derive(Debug, Clone)]
    pub enum BackendKindModule10 {
        NativeScanner,
        Ollama,
        LlamaCpp,
        Rust-nativeTransformers,
        Rust-nativeDiffusers,
        ExternalCommand(String),
        Planner,
    }

    #[derive(Debug, Clone)]
    pub struct ExecutionPlanModule10 {
        pub model_path: PathBuf,
        pub backend: BackendKindModule10,
        pub reason: String,
        pub command_preview: String,
    }

    fn command_exists(cmd: &str) -> bool {
        Command::new("sh")
            .arg("-lc")
            .arg(format!("command -v {} >/dev/null 2>&1", shell_escape(cmd)))
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn shell_escape(s: &str) -> String {
        s.replace('\'', "'\\''")
    }

    fn read_mem_total_mb() -> u64 {
        fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| {
                s.lines().find_map(|line| {
                    if line.starts_with("MemTotal:") {
                        let kb = line.split_whitespace().nth(1)?.parse::<u64>().ok()?;
                        Some(kb / 1024)
                    } else {
                        None
                    }
                })
            })
            .unwrap_or(0)
    }

    pub fn detect_runtime_profile_module10() -> RuntimeProfileModule10 {
        let cpu_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let ram_mb = read_mem_total_mb();
        let recommended_chunk_mb = match ram_mb {
            0..=8192 => 64,
            8193..=32768 => 256,
            32769..=65536 => 512,
            _ => 1024,
        };
        RuntimeProfileModule10 {
            cpu_threads,
            ram_mb,
            recommended_chunk_mb,
            has_ollama: command_exists("ollama"),
            has_llama_cli: command_exists("llama-cli") || command_exists("main"),
            has_nilo-rust-native: command_exists("nilo-rust-native"),
            has_curl: command_exists("curl"),
            has_nvidia_smi: command_exists("nvidia-smi"),
        }
    }

    pub fn capability_inventory_module10(profile: &RuntimeProfileModule10) -> Vec<CapabilityEntry> {
        vec![
            CapabilityEntry { name: "model_discovery", state: CapabilityState::Native, command: None, notes: "Scans model_dir recursively and finds config/tokenizer/safetensors/GGUF." },
            CapabilityEntry { name: "safetensors_manifest", state: CapabilityState::Native, command: None, notes: "Reads tensor names, shape and dtype without loading all weights." },
            CapabilityEntry { name: "chunked_weight_extraction", state: CapabilityState::Native, command: None, notes: "Streams selected tensors/patterns in bounded chunks." },
            CapabilityEntry { name: "dna_mmap", state: CapabilityState::Native, command: None, notes: "Memory-mapped token/vector vault." },
            CapabilityEntry { name: "wave_fft_memory", state: CapabilityState::Native, command: None, notes: "RFFT/IRFFT/phase helpers are native." },
            CapabilityEntry { name: "dream_engine", state: CapabilityState::Native, command: None, notes: "Dream/meditation callbacks are callable runtime modules." },
            CapabilityEntry { name: "meditation_engine", state: CapabilityState::Native, command: None, notes: "DNA compact/stabilize/report path is callable." },
            CapabilityEntry { name: "sandbox_limited", state: CapabilityState::Native, command: None, notes: "Allowlist-based external command sandbox; not a full seccomp/container jail." },
            CapabilityEntry { name: "gpt_oss_inference", state: if profile.has_nilo-rust-native { CapabilityState::ExternalAdapter } else { CapabilityState::PlannerOnly }, command: Some("nilo-rust-native generated_gptoss_infer.rs".into()), notes: "Native Rust GPT-OSS kernels are not embedded; adapter uses Transformers when installed." },
            CapabilityEntry { name: "deepseek_moe", state: if profile.has_nilo-rust-native { CapabilityState::ExternalAdapter } else { CapabilityState::PlannerOnly }, command: Some("nilo-rust-native generated_moe_infer.rs".into()), notes: "MoE routing planner exists; full dispatch runs through external backend." },
            CapabilityEntry { name: "flux_vae_controlnet", state: if profile.has_nilo-rust-native { CapabilityState::ExternalAdapter } else { CapabilityState::PlannerOnly }, command: Some("nilo-rust-native generated_flux_infer.rs".into()), notes: "Diffusers adapter path; native DiT/VAE kernels are not embedded." },
            CapabilityEntry { name: "ollama", state: if profile.has_ollama { CapabilityState::ExternalAdapter } else { CapabilityState::Missing }, command: Some("ollama run <model>".into()), notes: "Available if ollama is installed and model is pulled/imported." },
            CapabilityEntry { name: "llama_cpp", state: if profile.has_llama_cli { CapabilityState::ExternalAdapter } else { CapabilityState::Missing }, command: Some("llama-cli -m model.gguf -p prompt".into()), notes: "Available for GGUF models if llama.cpp CLI exists." },
            CapabilityEntry { name: "distributed_runtime", state: CapabilityState::PlannerOnly, command: None, notes: "Topology and replication planner; no real multi-node transport yet." },
            CapabilityEntry { name: "model_fusion", state: CapabilityState::PlannerOnly, command: None, notes: "Can plan backend blending; true logits mixing requires native logits adapters." },
        ]
    }

    pub fn discover_model_roots_module10(root: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        fn walk(p: &Path, out: &mut Vec<PathBuf>) {
            let cfg = p.join("config.json");
            let tok = p.join("tokenizer.json");
            let has_gguf = fs::read_dir(p).ok().map(|it| {
                it.filter_map(|e| e.ok()).any(|e| e.path().extension().and_then(|x| x.to_str()).map(|x| x.eq_ignore_ascii_case("gguf")).unwrap_or(false))
            }).unwrap_or(false);
            let has_st = fs::read_dir(p).ok().map(|it| {
                it.filter_map(|e| e.ok()).any(|e| e.path().extension().and_then(|x| x.to_str()).map(|x| x.eq_ignore_ascii_case("safetensors")).unwrap_or(false))
            }).unwrap_or(false);
            if cfg.exists() || tok.exists() || has_gguf || has_st { out.push(p.to_path_buf()); }
            if let Ok(rd) = fs::read_dir(p) {
                for e in rd.filter_map(|x| x.ok()) {
                    if e.file_type().map(|t| t.is_dir()).unwrap_or(false) { walk(&e.path(), out); }
                }
            }
        }
        walk(root, &mut out);
        out.sort();
        out.dedup();
        out
    }

    pub fn choose_execution_plan_module10(model_path: &Path, profile: &RuntimeProfileModule10) -> ExecutionPlanModule10 {
        let has_gguf = fs::read_dir(model_path).ok().map(|it| {
            it.filter_map(|e| e.ok()).any(|e| e.path().extension().and_then(|x| x.to_str()).map(|x| x.eq_ignore_ascii_case("gguf")).unwrap_or(false))
        }).unwrap_or(false);
        let config = fs::read_to_string(model_path.join("config.json")).unwrap_or_default().to_lowercase();
        if let Ok(cmd) = env::var("NILO_INFER_CMD") {
            return ExecutionPlanModule10 { model_path: model_path.to_path_buf(), backend: BackendKindModule10::ExternalCommand(cmd.clone()), reason: "NILO_INFER_CMD is set".into(), command_preview: cmd };
        }
        if has_gguf && profile.has_llama_cli {
            let gguf = fs::read_dir(model_path).ok().and_then(|it| it.filter_map(|e| e.ok()).find(|e| e.path().extension().and_then(|x| x.to_str()).map(|x| x.eq_ignore_ascii_case("gguf")).unwrap_or(false)).map(|e| e.path())).unwrap_or_else(|| model_path.join("model.gguf"));
            return ExecutionPlanModule10 { model_path: model_path.to_path_buf(), backend: BackendKindModule10::LlamaCpp, reason: "GGUF file found and llama.cpp CLI available".into(), command_preview: format!("llama-cli -m '{}' -p '<prompt>' -n 256 -t {}", gguf.display(), profile.cpu_threads) };
        }
        if profile.has_ollama && env::var("NILO_OLLAMA_MODEL").is_ok() {
            let m = env::var("NILO_OLLAMA_MODEL").unwrap();
            return ExecutionPlanModule10 { model_path: model_path.to_path_buf(), backend: BackendKindModule10::Ollama, reason: "Ollama installed and NILO_OLLAMA_MODEL is set".into(), command_preview: format!("ollama run {} '<prompt>'", m) };
        }
        if profile.has_nilo-rust-native && (config.contains("gpt") || config.contains("gpt_oss") || config.contains("deepseek") || config.contains("qwen") || config.contains("llama")) {
            return ExecutionPlanModule10 { model_path: model_path.to_path_buf(), backend: BackendKindModule10::Rust-nativeTransformers, reason: "Safetensors text model detected; use Transformers adapter".into(), command_preview: format!("nilo-rust-native generated_gptoss_infer.rs '{}' '<prompt>'", model_path.display()) };
        }
        ExecutionPlanModule10 { model_path: model_path.to_path_buf(), backend: BackendKindModule10::NativeScanner, reason: "No generation backend found; scanner/extractor runtime is still active".into(), command_preview: "native scan/extract only".into() }
    }

    pub fn generate_helper_scripts_module10(project_dir: &Path) -> io::Result<()> {
        fs::create_dir_all(project_dir)?;
        let gptoss = r#"// rust native adapter
import sys, torch
// rust-native transformers replacement: use candle/ollama backend AutoTokenizer, AutoModelForCausalLM
model_dir = sys.argv[1] if len(sys.argv) > 1 else './model_dir/gptoss'
prompt = sys.argv[2] if len(sys.argv) > 2 else 'Hello'
dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype, device_map='auto', trust_remote_code=True, low_cpu_mem_usage=True)
inputs = tok(prompt, return_tensors='pt').to(model.device)
out = model.generate(**inputs, max_new_tokens=256, do_sample=True, temperature=0.7, top_p=0.9)
print(tok.decode(out[0], skip_special_tokens=True))
"#;
        let flux = r#"// rust native adapter
import sys, torch
// rust-native diffusers replacement: use native visual-wave backend FluxPipeline
model_dir = sys.argv[1] if len(sys.argv) > 1 else './flux-model'
prompt = sys.argv[2] if len(sys.argv) > 2 else 'a technical diagram of Nilo runtime'
out = sys.argv[3] if len(sys.argv) > 3 else 'nilo_flux_output.png'
pipe = FluxPipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
pipe = pipe.to('cuda' if torch.cuda.is_available() else 'cpu')
image = pipe(prompt, num_inference_steps=20, guidance_scale=3.5).images[0]
image.save(out)
print(out)
"#;
        let build = r#"#!/usr/bin/env bash
set -euo pipefail
cargo check --message-format=json | tee nilo_cargo_check.json
cargo build --release
"#;
        fs::write(project_dir.join("generated_gptoss_infer.rs"), gptoss)?;
        fs::write(project_dir.join("generated_flux_infer.rs"), flux)?;
        fs::write(project_dir.join("nilo_build_check.sh"), build)?;
        Ok(())
    }

    pub fn run_adapter_command_module10(plan: &ExecutionPlanModule10, prompt: &str) -> io::Result<String> {
        let command = match &plan.backend {
            BackendKindModule10::ExternalCommand(cmd) => format!("{} '{}'", cmd, shell_escape(prompt)),
            BackendKindModule10::Ollama => {
                let model = env::var("NILO_OLLAMA_MODEL").unwrap_or_else(|_| "llama3".into());
                format!("ollama run {} '{}'", shell_escape(&model), shell_escape(prompt))
            }
            BackendKindModule10::LlamaCpp => plan.command_preview.replace("<prompt>", &shell_escape(prompt)),
            BackendKindModule10::Rust-nativeTransformers => format!("nilo-rust-native generated_gptoss_infer.rs '{}' '{}'", plan.model_path.display(), shell_escape(prompt)),
            BackendKindModule10::Rust-nativeDiffusers => format!("nilo-rust-native generated_flux_infer.rs '{}' '{}'", plan.model_path.display(), shell_escape(prompt)),
            _ => return Ok(format!("[scanner-only] {}", plan.reason)),
        };
        let out = Command::new("sh").arg("-lc").arg(command).stdout(Stdio::piped()).stderr(Stdio::piped()).output()?;
        if out.status.success() { Ok(String::from_utf8_lossy(&out.stdout).trim().to_string()) }
        else { Ok(format!("ERROR: {}", String::from_utf8_lossy(&out.stderr))) }
    }

    pub fn module10_runtime_report(root: &Path) -> String {
        let profile = detect_runtime_profile_module10();
        let models = discover_model_roots_module10(root);
        let caps = capability_inventory_module10(&profile);
        let mut s = String::new();
        s.push_str("# Nilo Runtime NiloModule10 Report\n\n");
        s.push_str(&format!("CPU threads: {}\nRAM MB: {}\nRecommended chunk MB: {}\nOllama: {}\nllama.cpp: {}\nRustNative: {}\nCUDA visible via nvidia-smi: {}\n\n", profile.cpu_threads, profile.ram_mb, profile.recommended_chunk_mb, profile.has_ollama, profile.has_llama_cli, profile.has_nilo-rust-native, profile.has_nvidia_smi));
        s.push_str("## Discovered models\n");
        for m in &models {
            let plan = choose_execution_plan_module10(m, &profile);
            s.push_str(&format!("- {} => {:?} | {} | `{}`\n", m.display(), plan.backend, plan.reason, plan.command_preview));
        }
        s.push_str("\n## Capabilities\n");
        for c in caps { s.push_str(&format!("- {}: {:?} - {}\n", c.name, c.state, c.notes)); }
        s
    }

    pub fn write_module10_assets(root: &Path, out_dir: &Path) -> io::Result<()> {
        fs::create_dir_all(out_dir)?;
        generate_helper_scripts_module10(out_dir)?;
        fs::write(out_dir.join("nilo_module10_runtime_report.md"), module10_runtime_report(root))?;
        Ok(())
    }
}



pub mod nilo_archive_runtime_module11_realized {
    use std::collections::{BTreeMap, HashMap, VecDeque};
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    #[derive(Debug, Clone)]
    pub struct RuntimeEvent {
        pub ts_ms: u128,
        pub kind: String,
        pub message: String,
        pub score: f32,
    }

    impl RuntimeEvent {
        pub fn new(kind: impl Into<String>, message: impl Into<String>, score: f32) -> Self {
            let ts_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_else(|_| Duration::from_secs(0))
                .as_millis();
            Self { ts_ms, kind: kind.into(), message: message.into(), score }
        }
    }

    #[derive(Debug, Clone)]
    pub struct CognitiveState {
        pub energy: f32,
        pub stress: f32,
        pub curiosity: f32,
        pub focus: f32,
        pub stability: f32,
        pub dream_pressure: f32,
        pub events: VecDeque<RuntimeEvent>,
    }

    impl Default for CognitiveState {
        fn default() -> Self {
            Self {
                energy: 0.70,
                stress: 0.15,
                curiosity: 0.50,
                focus: 0.65,
                stability: 0.80,
                dream_pressure: 0.10,
                events: VecDeque::with_capacity(512),
            }
        }
    }

    impl CognitiveState {
        pub fn record(&mut self, kind: &str, msg: &str, score: f32) {
            if self.events.len() >= 512 { self.events.pop_front(); }
            self.events.push_back(RuntimeEvent::new(kind, msg, score));
        }

        pub fn observe_load(&mut self, queue_len: usize, memory_pressure: f32) {
            let q = (queue_len as f32 / 64.0).min(1.0);
            self.stress = (self.stress * 0.75 + q * 0.15 + memory_pressure * 0.10).clamp(0.0, 1.0);
            self.focus = (1.0 - self.stress * 0.55).clamp(0.15, 1.0);
            self.energy = (self.energy - self.stress * 0.02).clamp(0.05, 1.0);
            self.dream_pressure = (self.dream_pressure + self.curiosity * 0.01 + self.stress * 0.015).clamp(0.0, 1.0);
            self.record("state", "load observed", self.stress);
        }

        pub fn should_dream(&self) -> bool { self.dream_pressure > 0.62 && self.stress < 0.85 }
        pub fn should_meditate(&self) -> bool { self.stress > 0.55 || self.stability < 0.55 }
    }

    #[derive(Debug, Clone)]
    pub struct MemoryAtom {
        pub id: u64,
        pub text: String,
        pub weight: f32,
        pub age: u64,
        pub links: Vec<u64>,
    }

    #[derive(Debug, Default)]
    pub struct DreamGraph {
        pub atoms: BTreeMap<u64, MemoryAtom>,
        next_id: u64,
    }

    impl DreamGraph {
        pub fn add_memory(&mut self, text: impl Into<String>, weight: f32) -> u64 {
            let id = self.next_id;
            self.next_id += 1;
            self.atoms.insert(id, MemoryAtom { id, text: text.into(), weight: weight.clamp(0.0, 1.0), age: 0, links: vec![] });
            id
        }

        pub fn link(&mut self, a: u64, b: u64) {
            if let Some(x) = self.atoms.get_mut(&a) { if !x.links.contains(&b) { x.links.push(b); } }
            if let Some(y) = self.atoms.get_mut(&b) { if !y.links.contains(&a) { y.links.push(a); } }
        }

        pub fn tick_age(&mut self) {
            for atom in self.atoms.values_mut() {
                atom.age += 1;
                atom.weight = (atom.weight * 0.999).max(0.001);
            }
        }

        pub fn dream_cycle(&mut self, state: &mut CognitiveState, max_new: usize) -> Vec<String> {
            let mut created = Vec::new();
            let keys: Vec<u64> = self.atoms.keys().copied().collect();
            if keys.len() < 2 { return created; }
            let mut pairs = Vec::new();
            for i in 0..keys.len() {
                for j in (i + 1)..keys.len().min(i + 8) {
                    let a = self.atoms.get(&keys[i]).unwrap();
                    let b = self.atoms.get(&keys[j]).unwrap();
                    let score = (a.weight + b.weight) / 2.0 + shared_token_score(&a.text, &b.text) * 0.25;
                    pairs.push((score, a.id, b.id));
                }
            }
            pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            for (score, a_id, b_id) in pairs.into_iter().take(max_new) {
                let a = self.atoms.get(&a_id).cloned().unwrap();
                let b = self.atoms.get(&b_id).cloned().unwrap();
                let text = synthesize_memory(&a.text, &b.text);
                let new_id = self.add_memory(text.clone(), (score * 0.8).clamp(0.0, 1.0));
                self.link(new_id, a_id);
                self.link(new_id, b_id);
                created.push(text);
            }
            state.dream_pressure = (state.dream_pressure * 0.35).clamp(0.0, 1.0);
            state.stability = (state.stability + 0.04).clamp(0.0, 1.0);
            state.record("dream", "dream graph consolidated", created.len() as f32);
            created
        }

        pub fn save_jsonl(&self, path: &Path) -> std::io::Result<()> {
            let mut f = File::create(path)?;
            for atom in self.atoms.values() {
                let safe_text = atom.text.replace('"', "'").replace('\n', " ");
                writeln!(f, "{{\"id\":{},\"weight\":{},\"age\":{},\"text\":\"{}\",\"links\":{:?}}}", atom.id, atom.weight, atom.age, safe_text, atom.links)?;
            }
            Ok(())
        }
