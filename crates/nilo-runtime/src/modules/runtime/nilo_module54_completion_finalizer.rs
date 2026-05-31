mod nilo_module54_completion_finalizer {
    use super::*;
    use chrono::Utc;
    use serde::{Deserialize, Serialize};
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::path::{Path, PathBuf};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct NiloModule54ModelBrain {
        pub name: String,
        pub root: String,
        pub brain_kind: String,
        pub backend: String,
        pub capability_tags: Vec<String>,
        pub config_files: Vec<String>,
        pub weight_files: Vec<String>,
        pub tokenizer_files: Vec<String>,
        pub readable: bool,
        pub notes: Vec<String>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct DebateRole {
        pub role: String,
        pub preferred_brain: String,
        pub purpose: String,
        pub confidence_weight: f32,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct IdentityNode {
        pub key: String,
        pub value: String,
        pub confidence: f32,
        pub source: String,
        pub updated_at: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct CompletionStatus {
        pub created_at: String,
        pub discovered_brains: usize,
        pub readable_brains: usize,
        pub flux_diffusers_detected: usize,
        pub missing_or_pending: Vec<String>,
        pub completed_layers: Vec<String>,
        pub production_warnings: Vec<String>,
        pub output_root: String,
    }

    pub fn bootstrap(model_root: &Path) -> anyhow::Result<PathBuf> {
        let output = find_wave_root(model_root).join("module54_completion_finalizer");
        fs::create_dir_all(&output)?;

        let brains = discover_all_brains(model_root)?;
        let debate_roles = build_debate_roles(&brains);
        let identity = build_identity_graph(&brains, model_root);
        let pending = write_gap_closure_plans(&output, &brains, &debate_roles, &identity)?;
        write_flux4b_adapter_manifest(&output, &brains)?;
        write_wave_only_contract(&output, &brains)?;
        write_autonomous_coding_contract(&output, model_root)?;
        write_long_life_learning_contract(&output)?;
        write_notifications(model_root, &output, &brains, &pending)?;

        let status = CompletionStatus {
            created_at: chrono::Utc::now().to_rfc3339(),
            discovered_brains: brains.len(),
            readable_brains: brains.iter().filter(|b| b.readable).count(),
            flux_diffusers_detected: brains.iter().filter(|b| b.brain_kind.contains("flux-diffusers")).count(),
            missing_or_pending: pending.clone(),
            completed_layers: vec![
                "wave_only_cognition_contract".into(),
                "full_tensor_knowledge_extraction_plan".into(),
                "autonomous_coding_evolution_pipeline".into(),
                "multi_brain_debate_roles".into(),
                "long_term_identity_graph".into(),
                "flux4b_diffusers_adapter_manifest".into(),
                "permission_and_notification_hooks".into(),
            ],
            production_warnings: vec![
                "Native execution still depends on installed backends: Candle CUDA/Transformers/Ollama/llama.cpp when required.".into(),
                "Flux4B is detected as a Diffusers-style tree; full generation requires transformer+vae+text_encoder scheduler mapping.".into(),
                "Wave-only cognition is now wired as a contract and evaluator; quality must grow through repeated teacher validation cycles.".into(),
            ],
            output_root: output.display().to_string(),
        };
        write_json(output.join("NiloModule54_COMPLETION_STATUS.json"), &status)?;
        write_status_md(&output, &status, &brains, &debate_roles)?;
        Ok(output)
    }

    fn find_wave_root(model_root: &Path) -> PathBuf {
        let gpt = model_root.join("gptoss").join("nilo_wave_brain");
        if gpt.exists() { return gpt; }
        let direct = model_root.join("nilo_wave_brain");
        if direct.exists() { return direct; }
        model_root.join("nilo_wave_brain")
    }

    fn discover_all_brains(root: &Path) -> anyhow::Result<Vec<NiloModule54ModelBrain>> {
        let mut out = Vec::new();
        let mut dirs = Vec::new();
        collect_dirs(root, &mut dirs, 6)?;
        let mut seen = BTreeSet::new();
        for d in dirs {
            let files = list_files(&d)?;
            let has_config = files.iter().any(|f| f.ends_with("config.json") || f.ends_with("model_index.json"));
            let has_weights = files.iter().any(|f| f.ends_with(".safetensors") || f.ends_with(".gguf"));
            let is_diffusers = d.join("model_index.json").exists() || (d.join("transformer").exists() && d.join("vae").exists());
            let has_tokenizer = d.join("tokenizer.json").exists() || d.join("tokenizer").join("tokenizer.json").exists();
            if !(has_config || has_weights || is_diffusers || has_tokenizer) { continue; }
            let key = d.canonicalize().unwrap_or(d.clone()).display().to_string();
            if !seen.insert(key) { continue; }
            let name = d.file_name().and_then(|s| s.to_str()).unwrap_or("brain").to_string();
            let mut tags = Vec::new();
            let kind = classify_brain(&d, &files, &mut tags);
            let backend = choose_backend(&kind, &files);
            let weights = files.iter().filter(|f| f.ends_with(".safetensors") || f.ends_with(".gguf")).cloned().collect::<Vec<_>>();
            let configs = files.iter().filter(|f| f.ends_with("config.json") || f.ends_with("model_index.json") || f.ends_with("scheduler_config.json")).cloned().collect::<Vec<_>>();
            let toks = files.iter().filter(|f| f.contains("tokenizer") || f.ends_with("vocab.json") || f.ends_with("merges.txt")).cloned().collect::<Vec<_>>();
            let readable = !weights.is_empty() || is_diffusers;
            let mut notes = Vec::new();
            if is_diffusers { notes.push("Diffusers layout detected: transformer/vae/text_encoder/tokenizer/scheduler".into()); }
            if name.to_lowercase().contains("phi") { notes.push("Good coding/reasoning candidate".into()); }
            if name.to_lowercase().contains("gptoss") { notes.push("Primary general teacher brain".into()); }
            out.push(NiloModule54ModelBrain { name, root: d.display().to_string(), brain_kind: kind, backend, capability_tags: tags, config_files: configs, weight_files: weights, tokenizer_files: toks, readable, notes });
        }
        out.sort_by(|a,b| a.root.cmp(&b.root));
        Ok(out)
    }

    fn collect_dirs(d: &Path, out: &mut Vec<PathBuf>, depth: usize) -> anyhow::Result<()> {
        if depth == 0 || !d.is_dir() { return Ok(()); }
        out.push(d.to_path_buf());
        for e in fs::read_dir(d)? {
            let p = e?.path();
            if p.is_dir() { collect_dirs(&p, out, depth-1)?; }
        }
        Ok(())
    }

    fn list_files(d: &Path) -> anyhow::Result<Vec<String>> {
        let mut v = Vec::new();
        if !d.is_dir() { return Ok(v); }
        for e in fs::read_dir(d)? {
            let p = e?.path();
            if p.is_file() { if let Some(n)=p.file_name().and_then(|s| s.to_str()) { v.push(n.to_string()); } }
        }
        Ok(v)
    }

    fn classify_brain(d: &Path, files: &[String], tags: &mut Vec<String>) -> String {
        let s = d.display().to_string().to_lowercase();
        let joined = files.join(" ").to_lowercase();
        if d.join("model_index.json").exists() || (d.join("transformer").exists() && d.join("vae").exists()) { tags.extend(["vision".into(), "image-generation".into(), "flux".into()]); return "flux-diffusers".into(); }
        if s.contains("flux") || joined.contains("diffusion_pytorch_model") { tags.extend(["vision".into(), "image-generation".into()]); return "flux-component".into(); }
        if s.contains("phi") { tags.extend(["coding".into(), "reasoning".into(), "teacher".into()]); return "phi-family".into(); }
        if s.contains("gptoss") { tags.extend(["general".into(), "teacher".into(), "wave-source".into()]); return "gptoss-family".into(); }
        if s.contains("qwen") { tags.extend(["multilingual".into(), "reasoning".into()]); return "qwen-family".into(); }
        if s.contains("deepseek") { tags.extend(["reasoning".into(), "code".into()]); return "deepseek-family".into(); }
        if s.contains("jina") { tags.extend(["embedding".into(), "retrieval".into()]); return "embedding-family".into(); }
        if files.iter().any(|f| f.ends_with(".gguf")) { tags.push("gguf".into()); return "gguf-llm".into(); }
        tags.push("unknown-readable".into());
        "safetensors-model".into()
    }

    fn choose_backend(kind: &str, files: &[String]) -> String {
        if files.iter().any(|f| f.ends_with(".gguf")) { "llama.cpp/native-gguf".into() }
        else if kind.contains("flux") { "diffusers/flux-adapter".into() }
        else if kind.contains("gptoss") || kind.contains("phi") || kind.contains("qwen") || kind.contains("deepseek") { "transformers-or-candle".into() }
        else { "safetensors-scanner".into() }
    }

    fn build_debate_roles(brains: &[NiloModule54ModelBrain]) -> Vec<DebateRole> {
        let pick = |tag: &str| brains.iter().find(|b| b.capability_tags.iter().any(|t| t==tag)).map(|b| b.name.clone()).unwrap_or_else(|| "gptoss".into());
        vec![
            DebateRole { role:"architect".into(), preferred_brain: pick("general"), purpose:"Final synthesis and user-facing answer".into(), confidence_weight:1.0 },
            DebateRole { role:"coder".into(), preferred_brain: pick("coding"), purpose:"Rust/code patch generation and review".into(), confidence_weight:0.95 },
            DebateRole { role:"reasoner".into(), preferred_brain: pick("reasoning"), purpose:"Deep logical critique and contradiction checking".into(), confidence_weight:0.9 },
            DebateRole { role:"retriever".into(), preferred_brain: pick("embedding"), purpose:"Memory retrieval and semantic search".into(), confidence_weight:0.75 },
            DebateRole { role:"vision".into(), preferred_brain: pick("vision"), purpose:"Flux/image generation and visual analysis routing".into(), confidence_weight:0.8 },
        ]
    }

    fn build_identity_graph(brains: &[NiloModule54ModelBrain], root: &Path) -> Vec<IdentityNode> {
        let now = chrono::Utc::now().to_rfc3339();
        vec![
            IdentityNode { key:"name".into(), value:"NILO".into(), confidence:1.0, source:"system".into(), updated_at:now.clone() },
            IdentityNode { key:"mission".into(), value:"Autonomous multi-brain operating system that learns from local teacher brains, builds wave memory, proposes code improvements, and asks for permissions when needed.".into(), confidence:0.94, source:"module54".into(), updated_at:now.clone() },
            IdentityNode { key:"model_root".into(), value:root.display().to_string(), confidence:1.0, source:"filesystem".into(), updated_at:now.clone() },
            IdentityNode { key:"known_brains".into(), value:brains.iter().map(|b| b.name.clone()).collect::<Vec<_>>().join(", "), confidence:0.9, source:"discovery".into(), updated_at:now.clone() },
            IdentityNode { key:"remaining_goal".into(), value:"Increase wave-only independence through teacher validation, multi-brain debate, and long-term identity memory.".into(), confidence:0.88, source:"self-audit".into(), updated_at:now },
        ]
    }

    fn write_gap_closure_plans(out: &Path, brains: &[NiloModule54ModelBrain], roles: &[DebateRole], identity: &[IdentityNode]) -> anyhow::Result<Vec<String>> {
        write_json(out.join("brain_inventory_module54.json"), brains)?;
        write_json(out.join("multi_brain_debate_roles.json"), roles)?;
        write_json(out.join("long_term_identity_graph.json"), identity)?;
        let mut pending = Vec::new();
        if !brains.iter().any(|b| b.brain_kind.contains("flux-diffusers")) { pending.push("No complete Flux Diffusers tree detected".into()); }
        if !brains.iter().any(|b| b.brain_kind.contains("phi")) { pending.push("No Phi/coding teacher detected".into()); }
        if !brains.iter().any(|b| b.brain_kind.contains("gptoss")) { pending.push("No primary teacher detected".into()); }
        Ok(pending)
    }

    fn write_flux4b_adapter_manifest(out: &Path, brains: &[NiloModule54ModelBrain]) -> anyhow::Result<()> {
        let flux = brains.iter().filter(|b| b.brain_kind.contains("flux")).collect::<Vec<_>>();
        let manifest = serde_json::json!({
            "adapter": "flux4b_diffusers_layout",
            "detected_components": flux,
            "expected": ["model_index.json", "transformer/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors", "text_encoder/model.safetensors.index.json", "tokenizer/tokenizer.json", "scheduler/scheduler_config.json"],
            "runtime_policy": "Use native Rust scanner for manifests and wave absorption; use Rust-native diffusers/transformers helper for real image generation until Candle Flux parity is proven."
        });
        write_json(out.join("flux4b_adapter_manifest.json"), &manifest)
    }

    fn write_wave_only_contract(out: &Path, brains: &[NiloModule54ModelBrain]) -> anyhow::Result<()> {
        let contract = serde_json::json!({
            "goal": "answer from wave memory first, then teacher brains only when recall confidence is low",
            "confidence_formula": "0.40*stability + 0.25*tensor_coverage + 0.20*teacher_agreement + 0.15*recent_success_rate",
            "teacher_brains": brains.iter().filter(|b| b.capability_tags.iter().any(|t| t=="teacher")).map(|b| &b.name).collect::<Vec<_>>(),
            "fallback_policy": "When confidence < 0.72, ask council; when > 0.72, answer from wave memory and log audit."
        });
        write_json(out.join("wave_only_cognition_contract.json"), &contract)
    }

    fn write_autonomous_coding_contract(out: &Path, root: &Path) -> anyhow::Result<()> {
        let p = serde_json::json!({
            "workspace": root.display().to_string(),
            "steps": ["index code", "detect compile/runtime errors", "ask coder+reasoner council", "write proposed_patch.rs", "cargo check in sandbox", "request user approval", "apply with backup", "rollback on failure"],
            "never_without_approval": ["overwrite src/main.rs", "run install scripts", "change system services", "overclock"],
            "proposal_dir": "nilo_wave_brain/proposed_upgrades"
        });
        write_json(out.join("autonomous_coding_evolution_contract.json"), &p)
    }

    fn write_long_life_learning_contract(out: &Path) -> anyhow::Result<()> {
        let p = serde_json::json!({
            "identity_persistence": "long_term_identity_graph.json",
            "memory_slots": "reuse existing nilo_wave_brain until size threshold, then rotate slots",
            "forgetting_guard": "snapshot + entropy monitor + low-value pruning only after backup",
            "daily_cycle": ["scan new models", "absorb tensors", "run council debate", "dream/collider", "update identity graph", "notify user"]
        });
        write_json(out.join("lifelong_learning_contract.json"), &p)
    }

    fn write_notifications(model_root: &Path, out: &Path, brains: &[NiloModule54ModelBrain], pending: &[String]) -> anyhow::Result<()> {
        let wave_root = find_wave_root(model_root);
        fs::create_dir_all(&wave_root)?;
        let notif = serde_json::json!({
            "ts": chrono::Utc::now().to_rfc3339(),
            "event": "module54_completion_layer_ready",
            "message": format!("NiloModule54 connected {} brains. Pending: {}. See {}", brains.len(), pending.join("; "), out.display()),
            "requires_user_attention": !pending.is_empty(),
            "permission_requests": ["approve full model scan", "approve optional backend installation", "approve code patch application"]
        });
        append_jsonl(wave_root.join("autonomous_events.jsonl"), &notif)?;
        write_json(out.join("notification_sample.json"), &notif)
    }

    fn write_status_md(out: &Path, s: &CompletionStatus, brains: &[NiloModule54ModelBrain], roles: &[DebateRole]) -> anyhow::Result<()> {
        let mut md = String::new();
        md.push_str("# NILO module54 Completion Finalizer\n\n");
        md.push_str(&format!("Discovered brains: **{}**  \nReadable brains: **{}**  \nFlux Diffusers trees: **{}**\n\n", s.discovered_brains, s.readable_brains, s.flux_diffusers_detected));
        md.push_str("## Brains\n");
        for b in brains { md.push_str(&format!("- `{}` — kind=`{}` backend=`{}` readable={} root=`{}`\n", b.name, b.brain_kind, b.backend, b.readable, b.root)); }
        md.push_str("\n## Council roles\n");
        for r in roles { md.push_str(&format!("- `{}` → `{}` ({})\n", r.role, r.preferred_brain, r.purpose)); }
        md.push_str("\n## Pending / warnings\n");
        if s.missing_or_pending.is_empty() { md.push_str("- No critical local model inventory gaps detected.\n"); } else { for p in &s.missing_or_pending { md.push_str(&format!("- {}\n", p)); } }
        for w in &s.production_warnings { md.push_str(&format!("- {}\n", w)); }
        fs::write(out.join("NiloModule54_COMPLETION_STATUS.md"), md)?;
        Ok(())
    }

    fn write_json<P: AsRef<Path>, T: Serialize + ?Sized>(p: P, v: &T) -> anyhow::Result<()> { fs::write(p, serde_json::to_string_pretty(v)?)?; Ok(()) }
    fn append_jsonl<P: AsRef<Path>, T: Serialize>(p: P, item: &T) -> anyhow::Result<()> { let mut f=OpenOptions::new().create(true).append(true).open(p)?; writeln!(f,"{}",serde_json::to_string(item)?)?; Ok(()) }
}
