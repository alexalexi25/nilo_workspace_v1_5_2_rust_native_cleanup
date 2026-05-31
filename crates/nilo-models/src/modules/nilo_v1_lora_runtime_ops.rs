pub mod nilo_v1_lora_runtime_ops {
    use anyhow::{Context, Result};
    use serde::{Deserialize, Serialize};
    use serde_json::{json, Value};
    use std::fs::{self, File};
    use std::io::{BufRead, BufReader, Write};
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct NiloTool92AdapterEntry {
        pub adapter_id: String,
        pub adapter_dir: PathBuf,
        pub base_model: String,
        pub created_unix: u64,
        pub manifest_path: Option<PathBuf>,
        pub train_report_path: Option<PathBuf>,
        pub benchmark_report_path: Option<PathBuf>,
        pub status: String,
        pub notes: Vec<String>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct NiloTool92OpsReport {
        pub version: String,
        pub report_path: PathBuf,
        pub registry_path: PathBuf,
        pub active_adapter_path: PathBuf,
        pub adapters_found: usize,
        pub active_adapter: Option<NiloTool92AdapterEntry>,
        pub training_report: Option<PathBuf>,
        pub benchmark_report: Option<PathBuf>,
        pub ollama_modelfile: Option<PathBuf>,
        pub ollama_create_started: bool,
        pub ollama_create_success: bool,
        pub rollback_applied: bool,
        pub messages: Vec<String>,
    }

    pub fn run_v1_lora_runtime_cycle(model_root: &Path) -> Result<NiloTool92OpsReport> {
        mirror_v1_env_to_tool91();
        let cfg = NiloTool92RuntimeConfig::load(model_root)?;
        fs::create_dir_all(&cfg.brain_root)?;
        fs::create_dir_all(&cfg.adapter_root)?;

        let mut messages = Vec::new();
        let mut training_report = None;
        if env_bool_any(&["NILO_V1_LORA_TRAIN", "NILO_V1_FINE_TUNE", "NILO_V1_GRADIENT_UPDATES", "NILO_V1_LORA_TRAIN", "NILO_V1_FINE_TUNE", "NILO_V1_GRADIENT_UPDATES"]) {
            match crate::nilo_tool91_lora_finetune_gradient_core::run_lora_training_cycle(model_root) {
                Ok(r) => { training_report = Some(r.report_path.clone()); messages.push(format!("tool91 trainer completed/created adapter dataset: {:?}", r.report_path)); }
                Err(e) => { messages.push(format!("tool91 trainer failed: {}", e)); }
            }
        }

        let mut registry = discover_adapters(&cfg)?;
        registry.sort_by_key(|e| e.created_unix);
        registry.reverse();
        write_registry(&cfg.registry_path, &registry)?;

        let mut rollback_applied = false;
        let mut active = read_active_adapter(&cfg.active_adapter_path).ok().flatten();
        if let Ok(target) = std::env::var("NILO_V1_ROLLBACK_TO_ADAPTER") {
            if let Some(entry) = registry.iter().find(|e| e.adapter_id == target || e.adapter_dir.to_string_lossy() == target).cloned() {
                write_active_adapter(&cfg.active_adapter_path, &entry, "rollback")?;
                active = Some(entry);
                rollback_applied = true;
                messages.push("rollback selected requested adapter".to_string());
            } else {
                messages.push(format!("rollback requested but adapter not found: {}", target));
            }
        } else if env_bool_any(&["NILO_V1_ROLLBACK"]) {
            if let Some(entry) = registry.get(1).cloned() {
                write_active_adapter(&cfg.active_adapter_path, &entry, "rollback_previous")?;
                active = Some(entry);
                rollback_applied = true;
                messages.push("rollback selected previous adapter".to_string());
            } else {
                messages.push("rollback requested but no previous adapter exists".to_string());
            }
        }
        if active.is_none() || env_bool_any(&["NILO_V1_ACTIVATE_LATEST_ADAPTER"]) {
            if let Some(entry) = registry.first().cloned() {
                write_active_adapter(&cfg.active_adapter_path, &entry, "latest")?;
                active = Some(entry);
                messages.push("latest adapter activated".to_string());
            }
        }

        let mut benchmark_report = None;
        if env_bool_any(&["NILO_V1_LORA_BENCHMARK", "NILO_V1_BENCHMARK_AFTER_TRAIN"]) {
            if let Some(active_entry) = active.as_ref() {
                benchmark_report = run_benchmark(&cfg, active_entry, model_root, &mut messages).ok();
            } else {
                messages.push("benchmark requested but no active adapter exists".to_string());
            }
        }

        let mut ollama_modelfile = None;
        let mut ollama_create_started = false;
        let mut ollama_create_success = false;
        if env_bool_any(&["NILO_V1_DEPLOY_TO_OLLAMA"]) {
            if let Some(active_entry) = active.as_ref() {
                let (modelfile, started, success) = deploy_to_ollama(&cfg, active_entry, &mut messages)?;
                ollama_modelfile = Some(modelfile);
                ollama_create_started = started;
                ollama_create_success = success;
            } else {
                messages.push("Ollama deploy requested but no active adapter exists".to_string());
            }
        }

        let report_path = cfg.brain_root.join("v1_lora_runtime_ops_report.json");
        let report = NiloTool92OpsReport {
            version: "v1".to_string(),
            report_path: report_path.clone(),
            registry_path: cfg.registry_path.clone(),
            active_adapter_path: cfg.active_adapter_path.clone(),
            adapters_found: registry.len(),
            active_adapter: active,
            training_report,
            benchmark_report,
            ollama_modelfile,
            ollama_create_started,
            ollama_create_success,
            rollback_applied,
            messages,
        };
        fs::write(&report_path, serde_json::to_string_pretty(&report)?)?;
        Ok(report)
    }

    #[derive(Debug, Clone)]
    struct NiloTool92RuntimeConfig {
        brain_root: PathBuf,
        adapter_root: PathBuf,
        registry_path: PathBuf,
        active_adapter_path: PathBuf,
        rust_native_bin: String,
        benchmark_cmd: PathBuf,
        ollama_bin: String,
        ollama_base_model: String,
        ollama_model_name: String,
    }

    impl NiloTool92RuntimeConfig {
        fn load(model_root: &Path) -> Result<Self> {
            let brain_root = env_path_any(&["NILO_V1_BRAIN_ROOT", "NILO_V1_BRAIN_ROOT", "NILO_V1_BRAIN_ROOT", "NILO_BRAIN_ROOT"])
                .unwrap_or_else(|| model_root.join("nilo_wave_brain").join("autonomous_brain_v1"));
            let adapter_root = env_path_any(&["NILO_V1_LORA_ADAPTER_ROOT", "NILO_V1_LORA_ADAPTER_ROOT"])
                .unwrap_or_else(|| brain_root.join("lora_adapters"));
            let registry_path = env_path_any(&["NILO_V1_ADAPTER_REGISTRY"])
                .unwrap_or_else(|| brain_root.join("adapter_registry_v1.json"));
            let active_adapter_path = env_path_any(&["NILO_V1_ACTIVE_ADAPTER"])
                .unwrap_or_else(|| brain_root.join("active_adapter_v1.json"));
            Ok(Self {
                brain_root,
                adapter_root,
                registry_path,
                active_adapter_path,
                rust_native_bin: std::env::var("NILO_V1_PYTHON").or_else(|_| std::env::var("NILO_V1_PYTHON")).unwrap_or_else(|_| "nilo-rust-native".to_string()),
                benchmark_cmd: env_path_any(&["NILO_V1_BENCHMARK_CMD"]).unwrap_or_else(|| PathBuf::from("tools/benchmark_adapter_v1.rs")),
                ollama_bin: std::env::var("NILO_V1_OLLAMA_BIN").unwrap_or_else(|_| "ollama".to_string()),
                ollama_base_model: std::env::var("NILO_V1_OLLAMA_BASE_MODEL").or_else(|_| std::env::var("NILO_V1_BASE_MODEL")).unwrap_or_else(|_| "llama3".to_string()),
                ollama_model_name: std::env::var("NILO_V1_OLLAMA_MODEL_NAME").unwrap_or_else(|_| "nilo-v1-lora".to_string()),
            })
        }
    }

    fn discover_adapters(cfg: &NiloTool92RuntimeConfig) -> Result<Vec<NiloTool92AdapterEntry>> {
        let mut entries = Vec::new();
        let roots = vec![cfg.adapter_root.clone(), cfg.brain_root.join("lora_adapters")];
        for root in roots {
            if !root.exists() { continue; }
            for item in fs::read_dir(&root).with_context(|| format!("read adapter root {:?}", root))? {
                let item = item?;
                let p = item.path();
                if !p.is_dir() { continue; }
                let manifest = first_existing(&[
                    p.join("adapter_manifest_tool91.json"),
                    p.join("adapter_manifest_v1.json"),
                    p.join("adapter_config.json"),
                ]);
                let train_report = first_existing(&[
                    p.join("tool91_lora_finetune_gradient_report.json"),
                    p.join("trainer_state.json"),
                ]);
                if manifest.is_none() && train_report.is_none() { continue; }
                let meta = read_json_opt(manifest.as_deref());
                let adapter_id = meta.as_ref().and_then(|v| v.get("adapter_name")).and_then(|v| v.as_str()).map(|s| s.to_string())
                    .unwrap_or_else(|| p.file_name().and_then(|s| s.to_str()).unwrap_or("adapter").to_string());
                let base_model = meta.as_ref().and_then(|v| v.get("base_model")).and_then(|v| v.as_str()).map(|s| s.to_string())
                    .unwrap_or_else(|| cfg.ollama_base_model.clone());
                let created_unix = p.metadata().ok().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or_else(now_unix);
                entries.push(NiloTool92AdapterEntry {
                    adapter_id,
                    adapter_dir: p,
                    base_model,
                    created_unix,
                    manifest_path: manifest,
                    train_report_path: train_report,
                    benchmark_report_path: None,
                    status: "available".to_string(),
                    notes: vec!["adapter discovered from filesystem".to_string()],
                });
            }
        }
        Ok(dedupe_entries(entries))
    }

    fn run_benchmark(cfg: &NiloTool92RuntimeConfig, adapter: &NiloTool92AdapterEntry, model_root: &Path, messages: &mut Vec<String>) -> Result<PathBuf> {
        let prompt_file = env_path_any(&["NILO_V1_BENCHMARK_PROMPTS"])
            .unwrap_or_else(|| cfg.brain_root.join("benchmark_prompts_v1.jsonl"));
        if !prompt_file.exists() { write_default_benchmark_prompts(&prompt_file)?; }
        let out = cfg.brain_root.join(format!("benchmark_{}_v1.json", safe_name(&adapter.adapter_id)));
        let status = Command::new(&cfg.rust_native_bin)
            .arg(&cfg.benchmark_cmd)
            .arg("--base-model").arg(&adapter.base_model)
            .arg("--adapter-dir").arg(&adapter.adapter_dir)
            .arg("--prompts").arg(&prompt_file)
            .arg("--output").arg(&out)
            .arg("--model-root").arg(model_root)
            .status()
            .with_context(|| format!("failed to launch benchmark {:?}", cfg.benchmark_cmd))?;
        messages.push(format!("benchmark exited with success={}", status.success()));
        Ok(out)
    }

    fn deploy_to_ollama(cfg: &NiloTool92RuntimeConfig, adapter: &NiloTool92AdapterEntry, messages: &mut Vec<String>) -> Result<(PathBuf, bool, bool)> {
        let modelfile = cfg.brain_root.join("Modelfile.v1.ollama");
        let adapter_path = adapter.adapter_dir.to_string_lossy();
        let content = format!("FROM {}\nADAPTER {}\nPARAMETER temperature 0.2\nSYSTEM You are NILO v1. Use the trained LoRA adapter and verified tensor-wave memory. Do not invent facts.\n", cfg.ollama_base_model, adapter_path);
        fs::write(&modelfile, content)?;
        if !env_bool_any(&["NILO_V1_OLLAMA_CREATE"]) {
            messages.push(format!("Ollama Modelfile written but ollama create not launched: {:?}", modelfile));
            return Ok((modelfile, false, false));
        }
        let status = Command::new(&cfg.ollama_bin)
            .arg("create").arg(&cfg.ollama_model_name)
            .arg("-f").arg(&modelfile)
            .status()
            .with_context(|| "failed to launch ollama create")?;
        messages.push(format!("ollama create {} success={}", cfg.ollama_model_name, status.success()));
        Ok((modelfile, true, status.success()))
    }

    fn write_registry(path: &Path, entries: &[NiloTool92AdapterEntry]) -> Result<()> { if let Some(p)=path.parent(){fs::create_dir_all(p)?;} fs::write(path, serde_json::to_string_pretty(entries)?)?; Ok(()) }
    fn write_active_adapter(path: &Path, entry: &NiloTool92AdapterEntry, reason: &str) -> Result<()> { if let Some(p)=path.parent(){fs::create_dir_all(p)?;} fs::write(path, serde_json::to_string_pretty(&json!({"version":"v1","selected_reason":reason,"selected_unix":now_unix(),"adapter":entry}))?)?; Ok(()) }
    fn read_active_adapter(path: &Path) -> Result<Option<NiloTool92AdapterEntry>> { if !path.exists(){return Ok(None);} let v: Value=serde_json::from_str(&fs::read_to_string(path)?)?; Ok(serde_json::from_value(v.get("adapter").cloned().unwrap_or(Value::Null)).ok()) }
    fn write_default_benchmark_prompts(path: &Path) -> Result<()> { if let Some(p)=path.parent(){fs::create_dir_all(p)?;} let mut f=File::create(path)?; for q in ["Explain what NILO tensor-wave memory is.", "Summarize the most stable verified memory you know.", "State uncertainty when evidence is weak."] { writeln!(f,"{}",serde_json::to_string(&json!({"prompt":q}))?)?; } Ok(()) }

    fn mirror_v1_env_to_tool91() {
        for (new_key, old_key) in [
            ("NILO_V1_BRAIN_ROOT", "NILO_V1_BRAIN_ROOT"), ("NILO_V1_LORA_OUTPUT_DIR", "NILO_V1_LORA_OUTPUT_DIR"),
            ("NILO_V1_LORA_DATASET", "NILO_V1_LORA_DATASET"), ("NILO_V1_LORA_TRAINER", "NILO_V1_LORA_TRAINER"),
            ("NILO_V1_BASE_MODEL", "NILO_V1_BASE_MODEL"), ("NILO_V1_ADAPTER_NAME", "NILO_V1_ADAPTER_NAME"),
            ("NILO_V1_LORA_MAX_EXAMPLES", "NILO_V1_LORA_MAX_EXAMPLES"), ("NILO_V1_LORA_MIN_STABILITY", "NILO_V1_LORA_MIN_STABILITY"),
            ("NILO_V1_LORA_MIN_CONFIDENCE", "NILO_V1_LORA_MIN_CONFIDENCE"), ("NILO_V1_LORA_EPOCHS", "NILO_V1_LORA_EPOCHS"),
            ("NILO_V1_LORA_LR", "NILO_V1_LORA_LR"), ("NILO_V1_LORA_BATCH", "NILO_V1_LORA_BATCH"),
            ("NILO_V1_LORA_GRAD_ACCUM", "NILO_V1_LORA_GRAD_ACCUM"), ("NILO_V1_LORA_R", "NILO_V1_LORA_R"),
            ("NILO_V1_LORA_ALPHA", "NILO_V1_LORA_ALPHA"), ("NILO_V1_LORA_DROPOUT", "NILO_V1_LORA_DROPOUT"),
            ("NILO_V1_LORA_TARGET_MODULES", "NILO_V1_LORA_TARGET_MODULES"), ("NILO_V1_PYTHON", "NILO_V1_PYTHON"),
        ] { if let Ok(v)=std::env::var(new_key) { std::env::set_var(old_key, v); } }
        if env_bool_any(&["NILO_V1_LORA_TRAIN", "NILO_V1_FINE_TUNE", "NILO_V1_GRADIENT_UPDATES"]) { std::env::set_var("NILO_V1_LORA_TRAIN", "1"); }
    }
    fn first_existing(paths: &[PathBuf]) -> Option<PathBuf> { paths.iter().find(|p| p.exists()).cloned() }
    fn read_json_opt(path: Option<&Path>) -> Option<Value> { path.and_then(|p| fs::read_to_string(p).ok()).and_then(|s| serde_json::from_str(&s).ok()) }
    fn env_path_any(keys: &[&str]) -> Option<PathBuf> { for k in keys { if let Ok(v)=std::env::var(k) { if !v.trim().is_empty(){return Some(PathBuf::from(v));} } } None }
    fn env_bool_any(keys: &[&str]) -> bool { nilo_core::env_bool_any(keys) }
    fn now_unix() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
    fn safe_name(s: &str) -> String { s.chars().map(|c| if c.is_ascii_alphanumeric() || c=='-' || c=='_' {c} else {'_'}).collect() }
    fn dedupe_entries(entries: Vec<NiloTool92AdapterEntry>) -> Vec<NiloTool92AdapterEntry> { let mut seen=std::collections::HashSet::new(); let mut out=Vec::new(); for e in entries { let k=e.adapter_dir.to_string_lossy().to_string(); if seen.insert(k){out.push(e);} } out }
}
