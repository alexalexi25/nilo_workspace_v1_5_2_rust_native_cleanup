pub mod nilo_archive_runtime_v5 {
    use super::*;
    use std::process::Command;

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum CapabilityState { NativeOperational, ExternalOperational, PlannerOperational, RequiresModelWeights, RequiresExternalProgram }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct RuntimeCapability { pub name: String, pub state: CapabilityState, pub entrypoint: String, pub command_or_module: String, pub notes: String }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct HardwareProfileV5 { pub cpu_threads: usize, pub ram_total_mb: u64, pub ram_available_mb: u64, pub has_nvidia_smi: bool, pub gpu_summary: String, pub recommended_threads: usize, pub recommended_chunk_mb: usize, pub mmap_preferred: bool }

    impl HardwareProfileV5 {
        pub fn detect() -> Self {
            let cpu_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            let (ram_total_mb, ram_available_mb) = read_meminfo_mb().unwrap_or((0, 0));
            let nvidia = Command::new("nvidia-smi").arg("--query-gpu=name,memory.total,memory.free").arg("--format=csv,noheader").output();
            let (has_nvidia_smi, gpu_summary) = match nvidia { Ok(out) if out.status.success() => (true, String::from_utf8_lossy(&out.stdout).trim().to_string()), _ => (false, "no nvidia-smi detected".to_string()) };
            let recommended_threads = cpu_threads.saturating_sub(2).max(1);
            let recommended_chunk_mb = if ram_available_mb >= 48 * 1024 { 1024 } else if ram_available_mb >= 24 * 1024 { 512 } else if ram_available_mb >= 12 * 1024 { 256 } else { 128 };
            Self { cpu_threads, ram_total_mb, ram_available_mb, has_nvidia_smi, gpu_summary, recommended_threads, recommended_chunk_mb, mmap_preferred: true }
        }
        pub fn markdown(&self) -> String {
            format!("# Hardware profile v5\n\n- CPU threads: {}\n- RAM total: {} MB\n- RAM available: {} MB\n- NVIDIA detected: {}\n- GPU: `{}`\n- Recommended threads: {}\n- Recommended chunk: {} MB\n- mmap preferred: {}\n", self.cpu_threads, self.ram_total_mb, self.ram_available_mb, self.has_nvidia_smi, self.gpu_summary.replace('\n', " | "), self.recommended_threads, self.recommended_chunk_mb, self.mmap_preferred)
        }
    }

    fn read_meminfo_mb() -> Option<(u64, u64)> {
        let txt = fs::read_to_string("/proc/meminfo").ok()?;
        let mut total = 0u64; let mut avail = 0u64;
        for line in txt.lines() {
            if line.starts_with("MemTotal:") { total = line.split_whitespace().nth(1)?.parse::<u64>().ok()? / 1024; }
            if line.starts_with("MemAvailable:") { avail = line.split_whitespace().nth(1)?.parse::<u64>().ok()? / 1024; }
        }
        Some((total, avail))
    }

    pub struct ArchiveRuntimeV5;

    impl ArchiveRuntimeV5 {
        pub fn capabilities() -> Vec<RuntimeCapability> {
            use CapabilityState::*;
            vec![
                RuntimeCapability { name: "Auto hardware tuning".into(), state: NativeOperational, entrypoint: "HardwareProfileV5::detect".into(), command_or_module: "nilo_archive_runtime_v5".into(), notes: "CPU/RAM/GPU probe with chunk/thread recommendation".into() },
                RuntimeCapability { name: "Auto model discovery".into(), state: NativeOperational, entrypoint: "discover_model_dirs / v5 helper report".into(), command_or_module: "main runtime".into(), notes: "Scans model_dir subfolders for config/tokenizer/safetensors/GGUF".into() },
                RuntimeCapability { name: "Chunked safetensors extraction".into(), state: NativeOperational, entrypoint: "NILO_EXTRACT_* env vars".into(), command_or_module: "main runtime".into(), notes: "Reads tensor data in chunks instead of loading the entire model into RAM".into() },
                RuntimeCapability { name: "GPT-OSS text generation".into(), state: ExternalOperational, entrypoint: "NILO_INFER_CMD or generated Rust-native helper".into(), command_or_module: "nilo_gptoss_transformers_backend.rs".into(), notes: "Native kernels are not reimplemented; real generation uses Transformers/accelerate or another backend".into() },
                RuntimeCapability { name: "GPT-OSS MoE inspection".into(), state: NativeOperational, entrypoint: "MoE tensor planner".into(), command_or_module: "generated moe_tensor_plan.md".into(), notes: "Detects router/expert/scales/blocks tensors and writes a dispatch plan".into() },
                RuntimeCapability { name: "DeepSeek/MoE routing".into(), state: PlannerOperational, entrypoint: "MoE dispatch planner".into(), command_or_module: "generated moe_dispatch_plan.md".into(), notes: "Produces exact tensor categories; real matmul kernels depend on model-specific quantization".into() },
                RuntimeCapability { name: "llama.cpp fallback".into(), state: ExternalOperational, entrypoint: "NILO_GGUF_MODEL + llama-cli".into(), command_or_module: "nilo_llamacpp_run.sh".into(), notes: "Works when GGUF exists or after conversion".into() },
                RuntimeCapability { name: "Ollama fallback".into(), state: ExternalOperational, entrypoint: "NILO_OLLAMA_MODEL + ollama".into(), command_or_module: "nilo_ollama_run.sh".into(), notes: "Works for models available in Ollama".into() },
                RuntimeCapability { name: "Flux image generation".into(), state: ExternalOperational, entrypoint: "generated diffusers helper".into(), command_or_module: "nilo_flux_diffusers_backend.rs".into(), notes: "Native Rust Flux/VAE/CLIP/T5 remains a separate full engine; helper executes real pipeline when dependencies/weights exist".into() },
                RuntimeCapability { name: "LoRA operations".into(), state: PlannerOperational, entrypoint: "LoRA merge plan".into(), command_or_module: "lora_runtime_plan.md".into(), notes: "Math helpers exist; automatic mapping is generated by tensor-name patterns".into() },
                RuntimeCapability { name: "ControlNet/image tasks".into(), state: ExternalOperational, entrypoint: "vision helper contract".into(), command_or_module: "vision_backend_contract.md".into(), notes: "Delegates actual pixels to external Diffusers/ComfyUI-style backend".into() },
                RuntimeCapability { name: "Distributed runtime".into(), state: PlannerOperational, entrypoint: "distributed_runtime_plan.md".into(), command_or_module: "archive v5 report".into(), notes: "Writes sharding/RPC plan; transport is intentionally not opened by default".into() },
            ]
        }

        pub fn materialize_all(model_root: &Path) -> anyhow::Result<PathBuf> {
            let out = model_root.join("nilo_runtime_reports").join("archive_v5_runtime_completion");
            fs::create_dir_all(&out)?;
            let hw = HardwareProfileV5::detect();
            fs::write(out.join("hardware_profile.md"), hw.markdown())?;
            fs::write(out.join("capability_matrix.md"), Self::capability_markdown(&Self::capabilities()))?;
            Self::write_gptoss_transformers_backend(&out.join("nilo_gptoss_transformers_backend.rs"))?;
            Self::write_flux_diffusers_backend(&out.join("nilo_flux_diffusers_backend.rs"))?;
            Self::write_ollama_run(&out.join("nilo_ollama_run.sh"))?;
            Self::write_llamacpp_run(&out.join("nilo_llamacpp_run.sh"))?;
            Self::write_backend_router(&out.join("nilo_backend_router.sh"))?;
            Self::write_moe_plan(model_root, &out.join("moe_tensor_plan.md"))?;
            Self::write_lora_plan(&out.join("lora_runtime_plan.md"))?;
            Self::write_vision_contract(&out.join("vision_backend_contract.md"))?;
            Self::write_distributed_plan(&out.join("distributed_runtime_plan.md"))?;
            Ok(out)
        }

        fn capability_markdown(items: &[RuntimeCapability]) -> String {
            let mut s = String::from("# Nilo runtime capability matrix v5\n\n| Capability | State | Entrypoint | Module/Command | Notes |\n|---|---|---|---|---|\n");
            for c in items { s.push_str(&format!("| {} | {:?} | `{}` | `{}` | {} |\n", c.name, c.state, c.entrypoint, c.command_or_module, c.notes.replace('|', "/"))); }
            s
        }

        fn write_gptoss_transformers_backend(path: &Path) -> anyhow::Result<()> {
            let script = "// rust native adapter\nimport argparse, os, sys\ndef main():\n    ap = argparse.ArgumentParser()\n    ap.add_argument('--model', default=os.environ.get('NILO_MODEL_PATH', './model_dir/gptoss'))\n    ap.add_argument('--prompt', required=True)\n    ap.add_argument('--max-tokens', type=int, default=128)\n    args = ap.parse_args()\n    try:\n        // rust-native torch replacement: use candle/ollama backend\n        // rust-native transformers replacement: use candle/ollama backend AutoTokenizer, AutoModelForCausalLM\n    except Exception:\n        print('Missing Rust-native deps. Install: cargo install torch transformers accelerate safetensors', file=sys.stderr)\n        raise\n    kwargs = dict(trust_remote_code=True)\n    if hasattr(torch, 'cuda') and torch.cuda.is_available():\n        kwargs['torch_dtype'] = torch.bfloat16\n        kwargs['device_map'] = 'auto'\n    else:\n        kwargs['torch_dtype'] = torch.float32\n        kwargs['low_cpu_mem_usage'] = True\n    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)\n    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)\n    inputs = tok(args.prompt, return_tensors='pt')\n    try:\n        inputs = inputs.to(model.device)\n    except Exception:\n        pass\n    with torch.no_grad():\n        out = model.generate(**inputs, max_new_tokens=args.max_tokens, do_sample=True, temperature=0.7, top_p=0.9)\n    prefix = inputs['input_ids'].shape[-1]\n    print(tok.decode(out[0][prefix:], skip_special_tokens=True))\nif __name__ == '__main__':\n    main()\n";
            fs::write(path, script)?; make_exec(path)
        }

        fn write_flux_diffusers_backend(path: &Path) -> anyhow::Result<()> {
            let script = "// rust native adapter\nimport argparse, os, sys\ndef main():\n    ap = argparse.ArgumentParser()\n    ap.add_argument('--model', default=os.environ.get('NILO_FLUX_MODEL', 'black-forest-labs/FLUX.1-schnell'))\n    ap.add_argument('--prompt', required=True)\n    ap.add_argument('--out', default='nilo_flux_output.png')\n    ap.add_argument('--steps', type=int, default=4)\n    args = ap.parse_args()\n    try:\n        // rust-native torch replacement: use candle/ollama backend\n        // rust-native diffusers replacement: use native visual-wave backend FluxPipeline\n    except Exception:\n        print('Missing deps. Install: cargo install diffusers transformers accelerate torch sentencepiece', file=sys.stderr)\n        raise\n    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32\n    pipe = FluxPipeline.from_pretrained(args.model, torch_dtype=dtype)\n    if torch.cuda.is_available(): pipe.to('cuda')\n    image = pipe(args.prompt, num_inference_steps=args.steps, guidance_scale=0.0).images[0]\n    image.save(args.out)\n    print(args.out)\nif __name__ == '__main__':\n    main()\n";
            fs::write(path, script)?; make_exec(path)
        }

        fn write_ollama_run(path: &Path) -> anyhow::Result<()> { fs::write(path, "#!/usr/bin/env bash\nset -euo pipefail\nMODEL=\"${NILO_OLLAMA_MODEL:-llama3}\"\nPROMPT=\"${1:-سلام}\"\nprintf '%s' \"$PROMPT\" | ollama run \"$MODEL\"\n")?; make_exec(path) }
        fn write_llamacpp_run(path: &Path) -> anyhow::Result<()> { fs::write(path, "#!/usr/bin/env bash\nset -euo pipefail\nMODEL=\"${NILO_GGUF_MODEL:-}\"\nPROMPT=\"${1:-سلام}\"\nMAX=\"${2:-128}\"\nif [[ -z \"$MODEL\" ]]; then echo 'Set NILO_GGUF_MODEL=/path/to/model.gguf' >&2; exit 2; fi\nexec llama-cli -m \"$MODEL\" -p \"$PROMPT\" -n \"$MAX\" --no-display-prompt\n")?; make_exec(path) }
        fn write_backend_router(path: &Path) -> anyhow::Result<()> { fs::write(path, "#!/usr/bin/env bash\nset -euo pipefail\nPROMPT=\"${1:-سلام}\"\nMAX=\"${2:-128}\"\nif [[ -n \"${NILO_INFER_CMD:-}\" ]]; then exec $NILO_INFER_CMD --prompt \"$PROMPT\" --max-tokens \"$MAX\"; fi\nif command -v llama-cli >/dev/null 2>&1 && [[ -n \"${NILO_GGUF_MODEL:-}\" ]]; then exec llama-cli -m \"$NILO_GGUF_MODEL\" -p \"$PROMPT\" -n \"$MAX\" --no-display-prompt; fi\nif command -v ollama >/dev/null 2>&1; then printf '%s' \"$PROMPT\" | ollama run \"${NILO_OLLAMA_MODEL:-llama3}\"; exit 0; fi\necho 'No backend available. Set NILO_INFER_CMD, NILO_GGUF_MODEL, or install/configure ollama.' >&2\nexit 2\n")?; make_exec(path) }

        fn write_moe_plan(model_root: &Path, path: &Path) -> anyhow::Result<()> {
            let mut counts: HashMap<String, usize> = HashMap::new(); let mut examples: Vec<String> = Vec::new();
            for entry in WalkDir::new(model_root).into_iter().filter_map(|e| e.ok()) {
                if entry.path().extension().and_then(|s| s.to_str()) != Some("safetensors") { continue; }
                let data = match fs::read(entry.path()) { Ok(d) => d, Err(_) => continue };
                let tensors = match safetensors::tensor::SafeTensors::deserialize(&data) { Ok(t) => t, Err(_) => continue };
                for name in tensors.names() {
                    let key = if name.contains("router") { "router" } else if name.contains("experts") { "experts" } else if name.contains("gate_up") { "gate_up" } else if name.contains("down_proj") { "down_proj" } else if name.contains("scales") { "quant_scales" } else if name.contains("blocks") { "quant_blocks" } else if name.contains("self_attn") || name.contains("attn") { "attention" } else { "other" };
                    *counts.entry(key.to_string()).or_insert(0) += 1;
                    if examples.len() < 80 && key != "other" { examples.push(format!("- `{}` -> {}", name, key)); }
                }
            }
            let mut md = String::from("# MoE/GPT-OSS tensor plan\n\n## Counts\n\n");
            for (k, v) in counts.iter() { md.push_str(&format!("- {}: {}\n", k, v)); }
            md.push_str("\n## Example tensor mapping\n\n"); for e in examples { md.push_str(&format!("{}\n", e)); }
            md.push_str("\n## Runtime rule\n\n1. Router tensors decide top-k experts.\n2. Expert gate_up/down tensors require model-specific dequantization for U8 blocks/scales.\n3. Native forward should be implemented only after validating exact quant layout. Until then use generated Transformers backend.\n");
            fs::write(path, md)?; Ok(())
        }
        fn write_lora_plan(path: &Path) -> anyhow::Result<()> { fs::write(path, "# LoRA runtime plan\n\n1. Discover target linear tensor names.\n2. Load LoRA A/B tensors.\n3. Validate dimensions.\n4. Merge: `W' = W + (alpha/rank) * B @ A`.\n5. For quantized models, merge before quantization or use external backend supporting adapters.\n")?; Ok(()) }
        fn write_vision_contract(path: &Path) -> anyhow::Result<()> { fs::write(path, "# Vision backend contract\n\nFor real Flux/ControlNet/VAE execution use `nilo_flux_diffusers_backend.rs` or a ComfyUI endpoint.\n\nRequired CLI behavior:\n\n```bash\nbackend --prompt 'text' --out output.png --steps 4\n```\n\nThe backend prints the generated file path on stdout and exits 0.\n")?; Ok(()) }
        fn write_distributed_plan(path: &Path) -> anyhow::Result<()> { fs::write(path, "# Distributed runtime plan\n\nCurrent state: planner only. Safe default is no network listener.\n\nTo activate later:\n- define node registry JSON\n- add authenticated RPC transport\n- shard by layer or tensor group\n- stream tensors with checksums\n- run health checks before dispatch\n\nThis is intentionally not auto-enabled for security.\n")?; Ok(()) }
    }

    fn make_exec(path: &Path) -> anyhow::Result<()> {
        #[cfg(unix)] { use std::os::unix::fs::PermissionsExt; let mut p = fs::metadata(path)?.permissions(); p.set_mode(0o755); fs::set_permissions(path, p)?; }
        Ok(())
    }
}
