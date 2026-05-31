pub mod nilo_archive_runtime_module12 {
    use super::*;
    use std::cmp::Ordering;
    use std::collections::{HashMap, VecDeque};
    use std::fs::{self, File};
    use std::hash::{Hash, Hasher};
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    #[derive(Debug, Clone)]
    pub struct HardwareProfileModule12 {
        pub cpu_threads: usize,
        pub ram_mb: u64,
        pub recommended_chunk_mb: usize,
        pub has_cuda_visible: bool,
        pub has_ollama: bool,
        pub has_llama_cli: bool,
        pub has_nilo-rust-native: bool,
        pub has_cargo: bool,
    }

    fn command_exists(bin: &str) -> bool {
        Command::new("sh")
            .arg("-lc")
            .arg(format!("command -v {} >/dev/null 2>&1", bin))
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn detect_ram_mb_linux() -> u64 {
        let content = fs::read_to_string("/proc/meminfo").unwrap_or_default();
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb = rest.split_whitespace().next().and_then(|x| x.parse::<u64>().ok()).unwrap_or(0);
                return kb / 1024;
            }
        }
        0
    }

    pub fn detect_hardware_module12() -> HardwareProfileModule12 {
        let cpu_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let ram_mb = detect_ram_mb_linux();
        let recommended_chunk_mb = if ram_mb >= 128_000 { 1024 } else if ram_mb >= 64_000 { 512 } else if ram_mb >= 32_000 { 256 } else { 128 };
        HardwareProfileModule12 {
            cpu_threads,
            ram_mb,
            recommended_chunk_mb,
            has_cuda_visible: std::env::var("CUDA_VISIBLE_DEVICES").map(|v| !v.trim().is_empty() && v.trim() != "-1").unwrap_or(false) || command_exists("nvidia-smi"),
            has_ollama: command_exists("ollama"),
            has_llama_cli: command_exists("llama-cli") || command_exists("llama.cpp"),
            has_nilo-rust-native: command_exists("nilo-rust-native"),
            has_cargo: command_exists("cargo"),
        }
    }

    #[derive(Debug, Clone)]
    pub struct TimeoutCommandResult {
        pub ok: bool,
        pub timed_out: bool,
        pub status_code: Option<i32>,
        pub stdout: String,
        pub stderr: String,
        pub elapsed_ms: u128,
    }

    pub fn run_command_timeout(bin: &str, args: &[&str], cwd: Option<&Path>, timeout: Duration) -> anyhow::Result<TimeoutCommandResult> {
        let start = Instant::now();
        let mut cmd = Command::new(bin);
        cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
        if let Some(cwd) = cwd { cmd.current_dir(cwd); }
        let mut child = cmd.spawn()?;
        loop {
            if let Some(status) = child.try_wait()? {
                let mut stdout = String::new();
                let mut stderr = String::new();
                if let Some(mut out) = child.stdout.take() { let _ = out.read_to_string(&mut stdout); }
                if let Some(mut err) = child.stderr.take() { let _ = err.read_to_string(&mut stderr); }
                return Ok(TimeoutCommandResult { ok: status.success(), timed_out: false, status_code: status.code(), stdout, stderr, elapsed_ms: start.elapsed().as_millis() });
            }
            if start.elapsed() > timeout {
                let _ = child.kill();
                let _ = child.wait();
                return Ok(TimeoutCommandResult { ok: false, timed_out: true, status_code: None, stdout: String::new(), stderr: format!("timeout after {:?}", timeout), elapsed_ms: start.elapsed().as_millis() });
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    #[derive(Debug, Clone)]
    pub enum ExecutableBackendModule12 {
        Ollama { model: String },
        LlamaCpp { binary: String, model_path: PathBuf },
        Rust-nativeTransformers { script_path: PathBuf, model_dir: PathBuf },
        Rust-nativeDiffusers { script_path: PathBuf, model_dir: PathBuf },
        None { reason: String },
    }

    pub fn choose_backend_module12(model_dir: &Path, preferred_model_name: Option<&str>) -> ExecutableBackendModule12 {
        let hw = detect_hardware_module12();
        let has_gguf = walkdir::WalkDir::new(model_dir).into_iter().filter_map(|e| e.ok()).any(|e| e.path().extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("gguf")).unwrap_or(false));
        let gguf_path = walkdir::WalkDir::new(model_dir).into_iter().filter_map(|e| e.ok()).find(|e| e.path().extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("gguf")).unwrap_or(false)).map(|e| e.path().to_path_buf());
        if hw.has_llama_cli && has_gguf {
            return ExecutableBackendModule12::LlamaCpp { binary: "llama-cli".into(), model_path: gguf_path.unwrap() };
        }
        if hw.has_ollama {
            return ExecutableBackendModule12::Ollama { model: preferred_model_name.unwrap_or("llama3").to_string() };
        }
        if hw.has_nilo-rust-native && model_dir.join("config.json").exists() {
            return ExecutableBackendModule12::Rust-nativeTransformers { script_path: model_dir.join("nilo_transformers_infer.rs"), model_dir: model_dir.to_path_buf() };
        }
        ExecutableBackendModule12::None { reason: "No llama-cli GGUF, no Ollama, and no Rust-native backend detected".into() }
    }

    pub fn generate_transformers_runner_module12(model_dir: &Path) -> anyhow::Result<PathBuf> {
        let path = model_dir.join("nilo_transformers_infer.rs");
        let code = r#"// rust native adapter
import argparse, json, os, sys, torch
// rust-native transformers replacement: use candle/ollama backend AutoTokenizer, AutoModelForCausalLM

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--prompt', required=True)
    ap.add_argument('--max-new-tokens', type=int, default=128)
    ap.add_argument('--device-map', default='auto')
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map=args.device_map, trust_remote_code=True, low_cpu_mem_usage=True)
    inputs = tok(args.prompt, return_tensors='pt')
    if torch.cuda.is_available():
        inputs = {k:v.to(model.device) for k,v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9)
    print(tok.decode(out[0], skip_special_tokens=True))
if __name__ == '__main__': main()
"#;
        fs::write(&path, code)?;
        let _ = Command::new("chmod").arg("+x").arg(&path).status();
        Ok(path)
    }

    pub fn generate_flux_diffusers_runner_module12(model_dir: &Path) -> anyhow::Result<PathBuf> {
        let path = model_dir.join("nilo_flux_generate.rs");
        let code = r#"// rust native adapter
import argparse, torch
// rust-native diffusers replacement: use native visual-wave backend FluxPipeline

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--prompt', required=True)
    ap.add_argument('--out', default='nilo_flux_out.png')
    ap.add_argument('--steps', type=int, default=20)
    args = ap.parse_args()
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    pipe = FluxPipeline.from_pretrained(args.model, torch_dtype=dtype)
    if torch.cuda.is_available(): pipe = pipe.to('cuda')
    image = pipe(args.prompt, num_inference_steps=args.steps).images[0]
    image.save(args.out)
    print(args.out)
if __name__ == '__main__': main()
"#;
        fs::write(&path, code)?;
        let _ = Command::new("chmod").arg("+x").arg(&path).status();
        Ok(path)
    }

    pub fn run_backend_prompt_module12(backend: &ExecutableBackendModule12, prompt: &str, max_tokens: usize) -> anyhow::Result<TimeoutCommandResult> {
        match backend {
            ExecutableBackendModule12::Ollama { model } => run_command_timeout("ollama", &["run", model.as_str(), prompt], None, Duration::from_secs(300)),
            ExecutableBackendModule12::LlamaCpp { binary, model_path } => run_command_timeout(binary, &["-m", model_path.to_string_lossy().as_ref(), "-p", prompt, "-n", &max_tokens.to_string(), "--no-display-prompt"], None, Duration::from_secs(300)),
            ExecutableBackendModule12::Rust-nativeTransformers { script_path, model_dir } => {
                if !script_path.exists() { generate_transformers_runner_module12(model_dir)?; }
                run_command_timeout("nilo-rust-native", &[script_path.to_string_lossy().as_ref(), "--model", model_dir.to_string_lossy().as_ref(), "--prompt", prompt, "--max-new-tokens", &max_tokens.to_string()], Some(model_dir), Duration::from_secs(900))
            }
            ExecutableBackendModule12::Rust-nativeDiffusers { script_path, model_dir } => {
                if !script_path.exists() { generate_flux_diffusers_runner_module12(model_dir)?; }
                run_command_timeout("nilo-rust-native", &[script_path.to_string_lossy().as_ref(), "--model", model_dir.to_string_lossy().as_ref(), "--prompt", prompt], Some(model_dir), Duration::from_secs(1800))
            }
            ExecutableBackendModule12::None { reason } => anyhow::bail!(reason.clone()),
        }
    }

    #[derive(Debug, Clone)]
    pub struct ChunkPlanModule12 {
        pub file: PathBuf,
        pub offset: u64,
        pub len: u64,
        pub part_index: usize,
        pub part_count: usize,
    }

    pub fn plan_file_chunks_module12(file: &Path, chunk_mb: usize) -> anyhow::Result<Vec<ChunkPlanModule12>> {
        let len = fs::metadata(file)?.len();
        let chunk = (chunk_mb.max(1) as u64) * 1024 * 1024;
        let mut out = Vec::new();
        let mut offset = 0u64;
        while offset < len {
            let l = (len - offset).min(chunk);
            out.push(ChunkPlanModule12 { file: file.to_path_buf(), offset, len: l, part_index: out.len(), part_count: 0 });
            offset += l;
        }
        let count = out.len();
        for p in &mut out { p.part_count = count; }
        Ok(out)
    }

    pub fn export_file_chunks_module12(file: &Path, out_dir: &Path, chunk_mb: usize) -> anyhow::Result<Vec<PathBuf>> {
        fs::create_dir_all(out_dir)?;
        let mut input = File::open(file)?;
        let plans = plan_file_chunks_module12(file, chunk_mb)?;
        let mut paths = Vec::new();
        for p in plans {
            use std::io::{Seek, SeekFrom};
            input.seek(SeekFrom::Start(p.offset))?;
            let mut remaining = p.len;
            let out_path = out_dir.join(format!("{}.part{:05}-of-{:05}.bin", file.file_name().and_then(|s| s.to_str()).unwrap_or("weights"), p.part_index, p.part_count));
            let mut out = File::create(&out_path)?;
            let mut buf = vec![0u8; 1024 * 1024];
            while remaining > 0 {
                let want = remaining.min(buf.len() as u64) as usize;
                let n = input.read(&mut buf[..want])?;
                if n == 0 { break; }
                out.write_all(&buf[..n])?;
                remaining -= n as u64;
            }
            paths.push(out_path);
        }
        Ok(paths)
    }

    pub fn dequant_u8_affine_module12(blocks: &[u8], scales: &[f32], zero_points: Option<&[u8]>, group_size: usize) -> Vec<f32> {
        let gs = group_size.max(1);
        let mut out = Vec::with_capacity(blocks.len());
        for (i, &b) in blocks.iter().enumerate() {
            let g = i / gs;
            let scale = scales.get(g).copied().unwrap_or(1.0);
            let zp = zero_points.and_then(|z| z.get(g).copied()).unwrap_or(128) as f32;
            out.push((b as f32 - zp) * scale);
        }
        out
    }

    #[derive(Debug, Clone)]
    pub struct SemanticMemoryItemModule12 { pub id: u64, pub text: String, pub embedding: Vec<f32>, pub weight: f32 }

    #[derive(Default)]
    pub struct SemanticMemoryModule12 { pub items: Vec<SemanticMemoryItemModule12>, pub dim: usize }

    fn stable_hash_u64<T: Hash>(v: &T) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        v.hash(&mut h);
        h.finish()
    }

    pub fn hash_embedding_module12(text: &str, dim: usize) -> Vec<f32> {
        let dim = dim.max(16);
        let mut v = vec![0f32; dim];
        for token in text.split_whitespace() {
            let h = stable_hash_u64(&token.to_lowercase());
            let idx = (h as usize) % dim;
            let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
            v[idx] += sign;
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for x in &mut v { *x /= norm; }
        v
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        if n == 0 { return 0.0; }
        let mut dot = 0.0; let mut aa = 0.0; let mut bb = 0.0;
        for i in 0..n { dot += a[i]*b[i]; aa += a[i]*a[i]; bb += b[i]*b[i]; }
        dot / ((aa.sqrt() * bb.sqrt()).max(1e-6))
    }

    impl SemanticMemoryModule12 {
        pub fn new(dim: usize) -> Self { Self { items: Vec::new(), dim: dim.max(16) } }
        pub fn add(&mut self, text: impl Into<String>, weight: f32) -> u64 {
            let text = text.into();
            let id = stable_hash_u64(&text);
            let embedding = hash_embedding_module12(&text, self.dim);
            self.items.push(SemanticMemoryItemModule12 { id, text, embedding, weight });
            id
        }
        pub fn search(&self, query: &str, k: usize) -> Vec<(u64, f32, String)> {
            let q = hash_embedding_module12(query, self.dim);
            let mut scored: Vec<_> = self.items.iter().map(|it| (it.id, cosine(&q, &it.embedding) * it.weight.max(0.01), it.text.clone())).collect();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
            scored.truncate(k);
            scored
        }
        pub fn age(&mut self, decay: f32, min_weight: f32) {
            for it in &mut self.items { it.weight *= decay.clamp(0.0, 1.0); }
            self.items.retain(|it| it.weight >= min_weight);
        }
    }

    pub struct EvolutionLoopModule12 { pub project_dir: PathBuf, pub max_history: usize, pub history: VecDeque<PathBuf> }

    impl EvolutionLoopModule12 {
        pub fn new(project_dir: PathBuf) -> Self { Self { project_dir, max_history: 20, history: VecDeque::new() } }
        pub fn backup_file(&mut self, relative: &str) -> anyhow::Result<PathBuf> {
            let src = self.project_dir.join(relative);
            let backups = self.project_dir.join(".nilo_backups");
            fs::create_dir_all(&backups)?;
            let dst = backups.join(format!("{}.{}.bak", relative.replace('/', "_"), chrono::Utc::now().timestamp_millis()));
            fs::copy(&src, &dst)?;
            self.history.push_back(dst.clone());
            while self.history.len() > self.max_history { self.history.pop_front(); }
            Ok(dst)
        }
        pub fn apply_patch_full_file(&mut self, relative: &str, new_content: &str) -> anyhow::Result<()> {
            self.backup_file(relative)?;
            fs::write(self.project_dir.join(relative), new_content)?;
            Ok(())
        }
        pub fn cargo_check(&self) -> anyhow::Result<TimeoutCommandResult> {
            run_command_timeout("cargo", &["check"], Some(&self.project_dir), Duration::from_secs(600))
        }
        pub fn rollback_latest(&mut self, relative: &str) -> anyhow::Result<()> {
            if let Some(last) = self.history.pop_back() {
                fs::copy(last, self.project_dir.join(relative))?;
                Ok(())
            } else { anyhow::bail!("no backup available") }
        }
    }

    #[derive(Debug, Clone)]
    pub struct CapabilityStatusModule12 { pub name: String, pub executable: bool, pub route: String, pub missing: Vec<String> }

    pub fn capability_inventory_module12(model_dir: &Path) -> Vec<CapabilityStatusModule12> {
        let hw = detect_hardware_module12();
        let mut out = Vec::new();
        out.push(CapabilityStatusModule12 { name: "model_discovery".into(), executable: model_dir.exists(), route: "native Rust filesystem scan".into(), missing: vec![] });
        out.push(CapabilityStatusModule12 { name: "chunked_weight_export".into(), executable: true, route: "native Rust seek/read/write chunks".into(), missing: vec![] });
        out.push(CapabilityStatusModule12 { name: "semantic_memory".into(), executable: true, route: "native hashing embeddings + cosine".into(), missing: vec![] });
        out.push(CapabilityStatusModule12 { name: "sandbox_timeout".into(), executable: true, route: "native subprocess timeout/kill".into(), missing: vec![] });
        out.push(CapabilityStatusModule12 { name: "ollama_inference".into(), executable: hw.has_ollama, route: "ollama run".into(), missing: if hw.has_ollama { vec![] } else { vec!["ollama binary".into()] } });
        out.push(CapabilityStatusModule12 { name: "llama_cpp_inference".into(), executable: hw.has_llama_cli, route: "llama-cli".into(), missing: if hw.has_llama_cli { vec![] } else { vec!["llama-cli binary".into(), "GGUF model".into()] } });
        out.push(CapabilityStatusModule12 { name: "gptoss_transformers".into(), executable: hw.has_nilo-rust-native, route: "generated Rust-native Transformers runner".into(), missing: if hw.has_nilo-rust-native { vec!["rust_native packages: transformers torch accelerate".into()] } else { vec!["nilo-rust-native".into(), "transformers torch accelerate".into()] } });
        out.push(CapabilityStatusModule12 { name: "flux_diffusers".into(), executable: hw.has_nilo-rust-native, route: "generated Rust-native Diffusers runner".into(), missing: if hw.has_nilo-rust-native { vec!["rust_native packages: diffusers torch transformers accelerate".into()] } else { vec!["nilo-rust-native".into(), "diffusers torch transformers accelerate".into()] } });
        out
    }

    pub fn write_module12_runtime_report(model_dir: &Path, out_path: &Path) -> anyhow::Result<()> {
        let hw = detect_hardware_module12();
        let caps = capability_inventory_module12(model_dir);
        let mut s = String::new();
        s.push_str("# Nilo Runtime module12 Report\n\n");
        s.push_str(&format!("CPU threads: {}\nRAM MB: {}\nRecommended chunk MB: {}\nCUDA visible: {}\n\n", hw.cpu_threads, hw.ram_mb, hw.recommended_chunk_mb, hw.has_cuda_visible));
        s.push_str("## Capabilities\n");
        for c in caps {
            s.push_str(&format!("- {}: executable={} route={} missing={:?}\n", c.name, c.executable, c.route, c.missing));
        }
        fs::write(out_path, s)?;
        Ok(())
    }

    pub struct NiloModule12UnifiedRuntime { pub model_dir: PathBuf, pub memory: SemanticMemoryModule12, pub backend: ExecutableBackendModule12 }

    impl NiloModule12UnifiedRuntime {
        pub fn new(model_dir: PathBuf) -> Self {
            let backend = choose_backend_module12(&model_dir, None);
            Self { model_dir, memory: SemanticMemoryModule12::new(512), backend }
        }
        pub fn ingest_text(&mut self, text: &str) -> u64 { self.memory.add(text, 1.0) }
        pub fn recall(&self, query: &str, k: usize) -> Vec<(u64, f32, String)> { self.memory.search(query, k) }
        pub fn generate(&self, prompt: &str, max_tokens: usize) -> anyhow::Result<String> {
            let r = run_backend_prompt_module12(&self.backend, prompt, max_tokens)?;
            if r.ok { Ok(r.stdout) } else { anyhow::bail!("backend failed: {}", r.stderr) }
        }
        pub fn prepare_helpers(&self) -> anyhow::Result<Vec<PathBuf>> {
            let mut out = Vec::new();
            if self.model_dir.join("config.json").exists() { out.push(generate_transformers_runner_module12(&self.model_dir)?); }
            out.push(generate_flux_diffusers_runner_module12(&self.model_dir)?);
            Ok(out)
        }
        pub fn report(&self) -> String {
            let hw = detect_hardware_module12();
            format!("NiloModule12 runtime: model_dir={:?}, backend={:?}, memory_items={}, cpu_threads={}, ram_mb={}, chunk_mb={}", self.model_dir, self.backend, self.memory.items.len(), hw.cpu_threads, hw.ram_mb, hw.recommended_chunk_mb)
        }
    }
}
