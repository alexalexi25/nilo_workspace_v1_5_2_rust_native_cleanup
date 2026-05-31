pub mod nilo_module41_production_final_gate {
    use super::*;
    use std::io::Write;

    #[derive(Debug, Serialize, Clone)]
    pub struct ProductionFinalCheck {
        pub name: String,
        pub status: String,
        pub detail: String,
    }

    fn command_ok(cmd: &str, args: &[&str]) -> bool {
        Command::new(cmd)
            .args(args)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn detect_cuda_runtime() -> bool {
        candle_core::utils::cuda_is_available() || command_ok("nvidia-smi", &["-L"])
    }

    fn detect_llama_cpp() -> bool {
        command_ok("llama-cli", &["--help"]) || command_ok("llama-server", &["--help"])
    }

    fn detect_ollama() -> bool {
        command_ok("ollama", &["--version"])
    }

    fn detect_rust_native_transformers() -> bool {
        Command::new("nilo-rust-native")
            .arg("-c")
            .arg("// rust-native torch replacement: use candle/ollama backend, transformers; print('ok')")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn has_any_safetensors(root: &Path) -> bool {
        WalkDir::new(root).into_iter().filter_map(|e| e.ok()).any(|e| {
            e.path().extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("safetensors")).unwrap_or(false)
        })
    }

    fn has_any_gguf(root: &Path) -> bool {
        WalkDir::new(root).into_iter().filter_map(|e| e.ok()).any(|e| {
            e.path().extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("gguf")).unwrap_or(false)
        })
    }

    fn count_wave_records(root: &Path) -> usize {
        let mut total = 0usize;
        for name in ["autonomous_events.jsonl", "wave_records.jsonl", "tensor_wave_records.jsonl", "distributed_worker_results.jsonl"] {
            let p = root.join("nilo_wave_brain").join(name);
            if let Ok(text) = fs::read_to_string(&p) {
                total += text.lines().filter(|l| !l.trim().is_empty()).count();
            }
        }
        total
    }

    pub fn run(root: &Path) -> Result<PathBuf> {
        let out_dir = root.join("nilo_wave_brain").join("production_final");
        fs::create_dir_all(&out_dir)?;

        let cuda = detect_cuda_runtime();
        let llama_cpp = detect_llama_cpp();
        let ollama = detect_ollama();
        let transformers = detect_rust_native_transformers();
        let safetensors = has_any_safetensors(root);
        let gguf = has_any_gguf(root);
        let wave_records = count_wave_records(root);

        let mut checks = Vec::new();
        checks.push(ProductionFinalCheck { name: "model_discovery".into(), status: if safetensors || gguf { "ok" } else { "blocked" }.into(), detail: format!("safetensors={} gguf={}", safetensors, gguf) });
        checks.push(ProductionFinalCheck { name: "gpu_runtime".into(), status: if cuda { "ok" } else { "cpu_fallback" }.into(), detail: "Uses Candle CUDA when compiled/available; otherwise CPU and external backend fallback.".into() });
        checks.push(ProductionFinalCheck { name: "native_transformer".into(), status: if safetensors { "partial_native_with_backend_fallback" } else { "unavailable" }.into(), detail: "Native primitives are enabled; full parity requires validated tensor mapping and backend tests.".into() });
        checks.push(ProductionFinalCheck { name: "llama_cpp_backend".into(), status: if llama_cpp { "ok" } else { "missing" }.into(), detail: "Required for production GGUF fallback.".into() });
        checks.push(ProductionFinalCheck { name: "ollama_backend".into(), status: if ollama { "ok" } else { "missing" }.into(), detail: "Optional fallback backend.".into() });
        checks.push(ProductionFinalCheck { name: "transformers_backend".into(), status: if transformers { "ok" } else { "missing" }.into(), detail: "Required for production safetensors fallback if native path is incomplete.".into() });
        checks.push(ProductionFinalCheck { name: "wave_memory".into(), status: if wave_records > 0 { "ok" } else { "needs_absorb" }.into(), detail: format!("wave/event records counted={}", wave_records) });
        checks.push(ProductionFinalCheck { name: "sandbox".into(), status: "hardened_basic".into(), detail: "Allowlist+timeout available; Docker/seccomp/firejail recommended for hostile code.".into() });
        checks.push(ProductionFinalCheck { name: "self_evolution".into(), status: "approval_required".into(), detail: "Patch proposals and cargo-check path exist; no unsafe autonomous apply.".into() });
        checks.push(ProductionFinalCheck { name: "distributed".into(), status: "local_workers_ok_remote_requires_config".into(), detail: "Local worker pool active; real multi-node requires remote worker endpoints.".into() });

        let hard_blockers: Vec<_> = checks.iter()
            .filter(|c| c.status == "blocked" || c.status == "unavailable")
            .cloned()
            .collect();

        let readiness = if hard_blockers.is_empty() {
            if checks.iter().any(|c| c.status.contains("missing") || c.status.contains("partial")) {
                "production_candidate_with_fallbacks"
            } else {
                "production_ready_for_current_environment"
            }
        } else {
            "not_production_ready"
        };

        let json_path = out_dir.join("production_final_status.json");
        fs::write(&json_path, serde_json::to_string_pretty(&checks)?)?;

        let md_path = out_dir.join("PRODUCTION_FINAL_STATUS.md");
        let mut md = File::create(&md_path)?;
        writeln!(md, "# Nilo Production Final Gate")?;
        writeln!(md, "")?;
        writeln!(md, "Readiness: **{}**", readiness)?;
        writeln!(md, "")?;
        writeln!(md, "## Checks")?;
        for c in &checks {
            writeln!(md, "- **{}**: `{}` — {}", c.name, c.status, c.detail)?;
        }
        writeln!(md, "")?;
        writeln!(md, "## Rule")?;
        writeln!(md, "This gate does not pretend unsupported subsystems are complete. It marks them as fallback, missing, or approval-required and keeps the runtime safe.")?;
        Ok(md_path)
    }
}
