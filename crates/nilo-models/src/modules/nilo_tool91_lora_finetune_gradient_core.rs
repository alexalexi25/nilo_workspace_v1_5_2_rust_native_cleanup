pub mod nilo_tool91_lora_finetune_gradient_core {
    use anyhow::{anyhow, Context, Result};
    use serde::{Deserialize, Serialize};
    use serde_json::{json, Value};
    use std::collections::HashSet;
    use std::fs::{self, File, OpenOptions};
    use std::hash::{Hash, Hasher};
    use std::io::{BufRead, BufReader, Write};
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct NiloTool91TrainExample {
        pub instruction: String,
        pub input: String,
        pub output: String,
        pub source: String,
        pub confidence: f32,
        pub stability: f32,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct NiloTool91LoraConfig {
        pub enabled: bool,
        pub dry_run: bool,
        pub base_model: String,
        pub output_dir: PathBuf,
        pub dataset_path: PathBuf,
        pub adapter_name: String,
        pub max_examples: usize,
        pub min_stability: f32,
        pub min_confidence: f32,
        pub epochs: f32,
        pub learning_rate: f32,
        pub batch_size: usize,
        pub grad_accum: usize,
        pub lora_r: usize,
        pub lora_alpha: usize,
        pub lora_dropout: f32,
        pub target_modules: String,
        pub trainer_cmd: PathBuf,
        pub rust_native_bin: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct NiloTool91LoraReport {
        pub version: String,
        pub dataset_path: PathBuf,
        pub output_dir: PathBuf,
        pub report_path: PathBuf,
        pub examples: usize,
        pub trainer_started: bool,
        pub trainer_success: bool,
        pub adapter_manifest: PathBuf,
        pub message: String,
    }

    pub fn run_lora_training_cycle(model_root: &Path) -> Result<NiloTool91LoraReport> {
        let cfg = load_config(model_root)?;
        fs::create_dir_all(&cfg.output_dir)?;
        if let Some(parent) = cfg.dataset_path.parent() { fs::create_dir_all(parent)?; }

        let examples = build_dataset_from_verified_wave_memory(model_root, &cfg)
            .context("building LoRA SFT dataset from verified wave memory failed")?;
        write_jsonl_dataset(&cfg.dataset_path, &examples)?;
        let adapter_manifest = cfg.output_dir.join("adapter_manifest_tool91.json");
        write_adapter_manifest(&adapter_manifest, &cfg, examples.len())?;

        let mut trainer_started = false;
        let mut trainer_success = false;
        let mut message = String::new();

        if !cfg.enabled {
            message = "NILO_V1_LORA_TRAIN/NILO_V1_FINE_TUNE is disabled; dataset and manifest were created only".to_string();
        } else if cfg.dry_run {
            message = "dry-run enabled; dataset and manifest were created but trainer was not launched".to_string();
        } else if examples.is_empty() {
            message = "no stable verified examples available; trainer was not launched".to_string();
        } else {
            trainer_started = true;
            let status = Command::new(&cfg.rust_native_bin)
                .arg(&cfg.trainer_cmd)
                .arg("--base-model").arg(&cfg.base_model)
                .arg("--dataset").arg(&cfg.dataset_path)
                .arg("--output-dir").arg(&cfg.output_dir)
                .arg("--epochs").arg(cfg.epochs.to_string())
                .arg("--learning-rate").arg(cfg.learning_rate.to_string())
                .arg("--batch-size").arg(cfg.batch_size.to_string())
                .arg("--grad-accum").arg(cfg.grad_accum.to_string())
                .arg("--lora-r").arg(cfg.lora_r.to_string())
                .arg("--lora-alpha").arg(cfg.lora_alpha.to_string())
                .arg("--lora-dropout").arg(cfg.lora_dropout.to_string())
                .arg("--target-modules").arg(&cfg.target_modules)
                .status()
                .with_context(|| format!("failed to launch LoRA trainer {:?}", cfg.trainer_cmd))?;
            trainer_success = status.success();
            message = if trainer_success { "LoRA trainer completed successfully".to_string() } else { format!("LoRA trainer exited with status {:?}", status.code()) };
        }

        let report_path = cfg.output_dir.join("tool91_lora_finetune_gradient_report.json");
        let report = NiloTool91LoraReport {
            version: "tool91".to_string(),
            dataset_path: cfg.dataset_path.clone(),
            output_dir: cfg.output_dir.clone(),
            report_path: report_path.clone(),
            examples: examples.len(),
            trainer_started,
            trainer_success,
            adapter_manifest,
            message,
        };
        fs::write(&report_path, serde_json::to_string_pretty(&report)?)?;
        Ok(report)
    }

    fn load_config(model_root: &Path) -> Result<NiloTool91LoraConfig> {
        let brain_root = env_path_any(&["NILO_V1_BRAIN_ROOT", "NILO_V1_BRAIN_ROOT", "NILO_BRAIN_ROOT"])
            .unwrap_or_else(|| model_root.join("nilo_wave_brain").join("autonomous_brain_tool91"));
        let output_dir = env_path_any(&["NILO_V1_LORA_OUTPUT_DIR"])
            .unwrap_or_else(|| brain_root.join("lora_adapters").join(format!("adapter_{}", now_unix())));
        let dataset_path = env_path_any(&["NILO_V1_LORA_DATASET"])
            .unwrap_or_else(|| brain_root.join("datasets").join("verified_wave_sft_tool91.jsonl"));
        let trainer_cmd = env_path_any(&["NILO_V1_LORA_TRAINER"])
            .unwrap_or_else(|| PathBuf::from("tools/train_lora_peft_tool91.rs"));
        let base_model = std::env::var("NILO_V1_BASE_MODEL")
            .or_else(|_| std::env::var("NILO_BASE_MODEL"))
            .unwrap_or_else(|_| model_root.to_string_lossy().to_string());
        Ok(NiloTool91LoraConfig {
            enabled: env_bool_any(&["NILO_V1_LORA_TRAIN", "NILO_V1_FINE_TUNE", "NILO_V1_GRADIENT_UPDATES"]),
            dry_run: env_bool_any(&["NILO_V1_LORA_DRY_RUN"]),
            base_model,
            output_dir,
            dataset_path,
            adapter_name: std::env::var("NILO_V1_ADAPTER_NAME").unwrap_or_else(|_| "nilo-tool91-wave-verified-lora".to_string()),
            max_examples: env_usize("NILO_V1_LORA_MAX_EXAMPLES", 20_000),
            min_stability: env_f32("NILO_V1_LORA_MIN_STABILITY", 0.62),
            min_confidence: env_f32("NILO_V1_LORA_MIN_CONFIDENCE", 0.55),
            epochs: env_f32("NILO_V1_LORA_EPOCHS", 1.0),
            learning_rate: env_f32("NILO_V1_LORA_LR", 2e-4),
            batch_size: env_usize("NILO_V1_LORA_BATCH", 1),
            grad_accum: env_usize("NILO_V1_LORA_GRAD_ACCUM", 8),
            lora_r: env_usize("NILO_V1_LORA_R", 16),
            lora_alpha: env_usize("NILO_V1_LORA_ALPHA", 32),
            lora_dropout: env_f32("NILO_V1_LORA_DROPOUT", 0.05),
            target_modules: std::env::var("NILO_V1_LORA_TARGET_MODULES").unwrap_or_else(|_| "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj".to_string()),
            trainer_cmd,
            rust_native_bin: std::env::var("NILO_V1_PYTHON").unwrap_or_else(|_| "nilo-rust-native".to_string()),
        })
    }

    fn build_dataset_from_verified_wave_memory(model_root: &Path, cfg: &NiloTool91LoraConfig) -> Result<Vec<NiloTool91TrainExample>> {
        let mut paths = vec![];
        for name in [
            "unified_stable_tensor_wave_memory_tool91.jsonl",
            "unified_stable_tensor_wave_memory_v1.jsonl",
            "unified_stable_tensor_wave_memory_module89.jsonl",
            "unified_stable_tensor_wave_memory_module88.jsonl",
            "unified_stable_tensor_wave_memory_module87.jsonl",
            "unified_stable_tensor_wave_memory_module86.jsonl",
            "unified_stable_tensor_wave_memory_module85.jsonl",
            "stable_tensor_wave_memory_module81.jsonl",
        ] {
            paths.push(model_root.join("nilo_wave_brain").join("autonomous_brain_tool91").join(name));
            paths.push(model_root.join("nilo_wave_brain").join("autonomous_brain_v1").join(name));
            paths.push(model_root.join("nilo_wave_brain").join(name));
        }
        if let Ok(extra) = std::env::var("NILO_V1_EXTRA_DATASET_JSONL") { paths.push(PathBuf::from(extra)); }

        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for p in dedupe_paths(paths) {
            if !p.exists() { continue; }
            let f = File::open(&p).with_context(|| format!("open {:?}", p))?;
            for line in BufReader::new(f).lines() {
                let line = line?;
                if line.trim().is_empty() { continue; }
                let v: Value = match serde_json::from_str(&line) { Ok(x) => x, Err(_) => continue };
                if let Some(ex) = value_to_train_example(&v, &p, cfg) {
                    let key = short_hash(&(ex.instruction.clone(), ex.input.clone(), ex.output.clone()));
                    if seen.insert(key) {
                        out.push(ex);
                        if out.len() >= cfg.max_examples { return Ok(out); }
                    }
                }
            }
        }
        Ok(out)
    }

    fn value_to_train_example(v: &Value, src: &Path, cfg: &NiloTool91LoraConfig) -> Option<NiloTool91TrainExample> {
        let stability = pick_f32(v, &["stability", "stable_score", "final_stability", "confidence"]);
        let confidence = pick_f32(v, &["verified_confidence", "confidence", "consensus", "teacher_consensus"]);
        if stability < cfg.min_stability || confidence < cfg.min_confidence { return None; }
        let tensor = pick_str(v, &["tensor_name", "name", "tensor", "id"]).unwrap_or("unknown_tensor");
        let claim = pick_str(v, &["corrected_claim", "verified_claim", "claim", "summary", "text", "answer"])
            .unwrap_or("").trim().to_string();
        if claim.len() < 16 { return None; }
        let instruction = format!("Using NILO's verified tensor-wave memory, explain the stable knowledge associated with tensor `{}`.", tensor);
        let input = format!("tensor={}; stability={:.3}; confidence={:.3}", tensor, stability, confidence);
        Some(NiloTool91TrainExample {
            instruction,
            input,
            output: claim,
            source: src.display().to_string(),
            confidence,
            stability,
        })
    }

    fn write_jsonl_dataset(path: &Path, examples: &[NiloTool91TrainExample]) -> Result<()> {
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        let mut f = File::create(path)?;
        for ex in examples {
            writeln!(f, "{}", serde_json::to_string(&json!({
                "instruction": &ex.instruction,
                "input": &ex.input,
                "output": &ex.output,
                "messages": [
                    {"role":"system", "content":"You are NILO, trained only on verified tensor-wave memory. Be precise and do not invent facts."},
                    {"role":"user", "content": format!("{}\n{}", ex.instruction, ex.input)},
                    {"role":"assistant", "content": &ex.output}
                ],
                "metadata": {"source": &ex.source, "confidence": ex.confidence, "stability": ex.stability}
            }))?)?;
        }
        Ok(())
    }

    fn write_adapter_manifest(path: &Path, cfg: &NiloTool91LoraConfig, examples: usize) -> Result<()> {
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        fs::write(path, serde_json::to_string_pretty(&json!({
            "version": "tool91",
            "adapter_name": &cfg.adapter_name,
            "base_model": &cfg.base_model,
            "dataset_path": &cfg.dataset_path,
            "examples": examples,
            "lora": {
                "r": cfg.lora_r,
                "alpha": cfg.lora_alpha,
                "dropout": cfg.lora_dropout,
                "target_modules": &cfg.target_modules,
                "epochs": cfg.epochs,
                "learning_rate": cfg.learning_rate,
                "batch_size": cfg.batch_size,
                "grad_accum": cfg.grad_accum
            },
            "note": "This is a real LoRA/PEFT training bridge. The base model is unchanged; gradient updates are saved in the adapter directory."
        }))?)?;
        Ok(())
    }

    fn pick_str<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a str> {
        for k in keys {
            if let Some(s) = v.get(*k).and_then(|x| x.as_str()) { return Some(s); }
        }
        None
    }
    fn pick_f32(v: &Value, keys: &[&str]) -> f32 {
        for k in keys {
            if let Some(n) = v.get(*k).and_then(|x| x.as_f64()) { return n as f32; }
            if let Some(s) = v.get(*k).and_then(|x| x.as_str()) { if let Ok(n) = s.parse::<f32>() { return n; } }
        }
        0.0
    }
    fn dedupe_paths(paths: Vec<PathBuf>) -> Vec<PathBuf> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for p in paths {
            let key = p.to_string_lossy().to_string();
            if seen.insert(key) { out.push(p); }
        }
        out
    }
    fn env_path_any(keys: &[&str]) -> Option<PathBuf> {
        for k in keys { if let Ok(v) = std::env::var(k) { if !v.trim().is_empty() { return Some(PathBuf::from(v)); } } }
        None
    }
    fn env_bool_any(keys: &[&str]) -> bool { nilo_core::env_bool_any(keys) }
    fn env_usize(k: &str, default: usize) -> usize { nilo_core::env_usize(k, default) }
    fn env_f32(k: &str, default: f32) -> f32 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(default) }
    fn now_unix() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
    fn short_hash<T: Hash>(x: &T) -> String { let mut h = std::collections::hash_map::DefaultHasher::new(); x.hash(&mut h); format!("{:016x}", h.finish()) }
}
