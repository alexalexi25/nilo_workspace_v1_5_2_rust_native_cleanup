mod nilo_module49_autonomous_multibrain_os {
    use super::*;

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct PermissionRequest {
        pub id: String,
        pub capability: String,
        pub reason: String,
        pub risk: String,
        pub requested_at: String,
        pub status: String,
        pub approval_env: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct NiloNotification {
        pub id: String,
        pub level: String,
        pub title: String,
        pub message: String,
        pub created_at: String,
        pub action: String,
        pub source: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct BrainCouncilMember {
        pub name: String,
        pub path: String,
        pub role: String,
        pub backend: String,
        pub priority: u8,
        pub status: String,
        pub capabilities: Vec<String>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct RoutingRule {
        pub intent: String,
        pub preferred_brains: Vec<String>,
        pub fallback: String,
        pub confidence_policy: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct PersistentGoal {
        pub id: String,
        pub goal: String,
        pub status: String,
        pub priority: u8,
        pub created_at: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct WorkspaceCapability {
        pub root: String,
        pub can_create_files: bool,
        pub can_create_dirs: bool,
        pub can_run_sandbox: bool,
        pub code_index_enabled: bool,
        pub notes: Vec<String>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct ResearchQueueItem {
        pub id: String,
        pub topic: String,
        pub suggested_by: String,
        pub status: String,
        pub evidence_file: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct NiloModule49Manifest {
        pub version: String,
        pub generated_at: String,
        pub notification_center: Vec<NiloNotification>,
        pub permission_requests: Vec<PermissionRequest>,
        pub council: Vec<BrainCouncilMember>,
        pub routing_rules: Vec<RoutingRule>,
        pub goals: Vec<PersistentGoal>,
        pub workspace: WorkspaceCapability,
        pub research_queue: Vec<ResearchQueueItem>,
        pub daemon: serde_json::Value,
    }

    pub fn bootstrap(model_root: &std::path::Path) -> anyhow::Result<std::path::PathBuf> {
        let brain_root = locate_or_create_brain_root(model_root)?;
        let os_dir = brain_root.join("v1_autonomous_os");
        std::fs::create_dir_all(&os_dir)?;
        std::fs::create_dir_all(os_dir.join("notifications"))?;
        std::fs::create_dir_all(os_dir.join("permissions"))?;
        std::fs::create_dir_all(os_dir.join("council"))?;
        std::fs::create_dir_all(os_dir.join("workspace"))?;
        std::fs::create_dir_all(os_dir.join("research_queue"))?;

        let council = build_council(model_root);
        let notifications = initial_notifications(&council);
        let permissions = required_permissions(model_root);
        let routing_rules = build_routing_rules(&council);
        let goals = default_goals();
        let research_queue = default_research_queue(&council);
        let workspace = WorkspaceCapability {
            root: std::env::var("NILO_WORKSPACE_ROOT").unwrap_or_else(|_| "./nilo_workspace".to_string()),
            can_create_files: true,
            can_create_dirs: true,
            can_run_sandbox: true,
            code_index_enabled: true,
            notes: vec![
                "Nilo may create files and folders under NILO_WORKSPACE_ROOT or ./nilo_workspace by default.".into(),
                "System-level writes still require Linux permissions.".into(),
                "Sandbox execution is policy-gated and logged.".into(),
            ],
        };

        let daemon = serde_json::json!({
            "mode": "autonomous_background_ready",
            "systemd_unit_suggested": "nilo.service",
            "resume_policy": "reuse existing nilo_wave_brain; create new slot only when active brain exceeds configured limit",
            "notification_outputs": ["dashboard", "autonomous_notifications.jsonl", "autonomous_status.md"],
            "user_attention_policy": "ask for permission when a capability is missing, risky, or requires sudo/network/GPU/package access"
        });

        let manifest = NiloModule49Manifest {
            version: "v1-autonomous-multibrain-os".into(),
            generated_at: chrono::Utc::now().to_rfc3339(),
            notification_center: notifications.clone(),
            permission_requests: permissions.clone(),
            council: council.clone(),
            routing_rules,
            goals,
            workspace,
            research_queue,
            daemon,
        };

        write_json(os_dir.join("NiloModule49_AUTONOMOUS_OS_MANIFEST.json"), &manifest)?;
        write_jsonl(os_dir.join("autonomous_notifications.jsonl"), &notifications)?;
        write_jsonl(os_dir.join("permission_requests.jsonl"), &permissions)?;
        write_json(os_dir.join("council/multibrain_council.json"), &council)?;
        write_markdown(os_dir.join("NiloModule49_AUTONOMOUS_OS_STATUS.md"), &render_status(&manifest))?;
        write_workspace_seed(&os_dir, &manifest)?;
        append_to_main_status(&brain_root, &manifest)?;
        Ok(os_dir.join("NiloModule49_AUTONOMOUS_OS_STATUS.md"))
    }

    fn build_council(model_root: &std::path::Path) -> Vec<BrainCouncilMember> {
        let mut out = Vec::new();
        if let Ok(entries) = std::fs::read_dir(model_root) {
            for e in entries.flatten() {
                let p = e.path();
                if !p.is_dir() { continue; }
                let name = p.file_name().and_then(|x| x.to_str()).unwrap_or("unknown").to_string();
                let lname = name.to_lowercase();
                let (role, caps, pri) = if lname.contains("deepseek") {
                    ("deep reasoning / code critique", vec!["reasoning", "coding", "debate"], 95)
                } else if lname.contains("phi") {
                    ("coding / math / compact reasoning", vec!["coding", "math", "debugging"], 90)
                } else if lname.contains("qwen") {
                    ("multilingual / tool use", vec!["multilingual", "translation", "analysis"], 85)
                } else if lname.contains("gemma") {
                    ("safety / concise reasoning", vec!["safety", "summarization", "verification"], 80)
                } else if lname.contains("gptoss") {
                    ("general teacher brain", vec!["general", "teacher", "wave-stabilization"], 88)
                } else if lname.contains("flux") {
                    ("vision generation / image reasoning", vec!["vision", "image-generation", "multimodal"], 75)
                } else if lname.contains("jina") {
                    ("embedding / retrieval", vec!["embedding", "semantic-search", "rerank"], 78)
                } else if lname.contains("llama") {
                    ("general fallback / GGUF candidate", vec!["general", "fallback", "chat"], 70)
                } else {
                    ("unknown model brain", vec!["pending-classification"], 40)
                };
                let backend = if has_gguf(&p) { "llama.cpp/gguf" } else if has_safetensors(&p) { "native-safetensors/transformers" } else { "pending" };
                out.push(BrainCouncilMember {
                    name,
                    path: p.display().to_string(),
                    role: role.into(),
                    backend: backend.into(),
                    priority: pri,
                    status: "discovered".into(),
                    capabilities: caps.into_iter().map(|s| s.into()).collect(),
                });
            }
        }
        if out.is_empty() {
            out.push(BrainCouncilMember { name: "gptoss".into(), path: model_root.display().to_string(), role: "primary teacher brain".into(), backend: "auto".into(), priority: 80, status: "assumed".into(), capabilities: vec!["general".into()] });
        }
        out.sort_by_key(|m| std::cmp::Reverse(m.priority));
        out
    }

    fn initial_notifications(council: &[BrainCouncilMember]) -> Vec<NiloNotification> {
        let mut notes = Vec::new();
        notes.push(note("info", "Autonomous OS enabled", "Nilo v1 can notify you without chat when it needs permission, finds code defects, or proposes a creative/research idea.", "open-dashboard", "module49"));
        notes.push(note("info", "Multi-brain council discovered", &format!("{} brain candidate(s) were classified for routing and debate.", council.len()), "view-council", "model-discovery"));
        if !council.iter().any(|m| m.name.to_lowercase().contains("deepseek")) {
            notes.push(note("warn", "DeepSeek missing", "No DeepSeek folder was found locally; reasoning council will use available fallback brains.", "add-deepseek-or-ignore", "council"));
        }
        if !command_exists("ollama") {
            notes.push(note("permission", "Ollama not available", "Install or enable Ollama if you want local teacher fallback via /api/generate.", "install-ollama", "backend"));
        }
        if !command_exists("llama-cli") && !command_exists("llama.cpp") {
            notes.push(note("permission", "llama.cpp not available", "Install llama.cpp for GGUF models and phi4-gguf/llama4 routing.", "install-llamacpp", "backend"));
        }
        notes
    }

    fn required_permissions(model_root: &std::path::Path) -> Vec<PermissionRequest> {
        let mut p = Vec::new();
        p.push(permission("install-packages", "Install missing system packages when needed", "medium", "NILO_ALLOW_INSTALL=1"));
        p.push(permission("network-download", "Download missing model/helper dependencies from approved sources", "medium", "NILO_ALLOW_NETWORK=1"));
        p.push(permission("workspace-write", "Create project files/folders and proposed patches", "low", "NILO_WORKSPACE_WRITE=1"));
        p.push(permission("gpu-control", "Query and use GPU devices through drivers visible to Linux", "medium", "NILO_ALLOW_GPU=1"));
        p.push(permission("overclock-plan-only", "Generate overclock plans but do not apply automatically", "high", "NILO_ALLOW_OVERCLOCK=1"));
        if !model_root.exists() {
            p.push(permission("model-root-missing", "Model directory does not exist; provide path or create it", "high", "NILO_MODEL_ROOT=/path"));
        }
        p
    }

    fn build_routing_rules(council: &[BrainCouncilMember]) -> Vec<RoutingRule> {
        let names: Vec<String> = council.iter().map(|m| m.name.clone()).collect();
        let by = |needle: &str| -> Vec<String> {
            let mut v: Vec<String> = names.iter().filter(|n| n.to_lowercase().contains(needle)).cloned().collect();
            if v.is_empty() { v = names.iter().take(2).cloned().collect(); }
            v
        };
        vec![
            RoutingRule { intent: "coding/debugging".into(), preferred_brains: merge(by("phi"), by("deepseek")), fallback: "gptoss".into(), confidence_policy: "ask at least two brains for risky code patches".into() },
            RoutingRule { intent: "deep reasoning".into(), preferred_brains: merge(by("deepseek"), by("gptoss")), fallback: "qwen".into(), confidence_policy: "debate then summarize disagreement".into() },
            RoutingRule { intent: "multilingual".into(), preferred_brains: by("qwen"), fallback: "gptoss".into(), confidence_policy: "use qwen first, then safety review".into() },
            RoutingRule { intent: "vision/image".into(), preferred_brains: by("flux"), fallback: "external-diffusers".into(), confidence_policy: "report missing weights/backends explicitly".into() },
            RoutingRule { intent: "semantic retrieval".into(), preferred_brains: by("jina"), fallback: "wave-index".into(), confidence_policy: "prefer embedding brain if present".into() },
        ]
    }

    fn default_goals() -> Vec<PersistentGoal> {
        vec![
            goal("g1", "Increase wave-brain independence by expanding tensor coverage and reducing repeated curriculum topics", 100),
            goal("g2", "Audit source code and propose safe patches with full files, not just feature descriptions", 95),
            goal("g3", "Notify the user when permissions, packages, or hardware access are needed", 90),
            goal("g4", "Maintain multi-brain council reports and explain disagreements", 85),
        ]
    }

    fn default_research_queue(council: &[BrainCouncilMember]) -> Vec<ResearchQueueItem> {
        let mut q = Vec::new();
        q.push(rq("r1", "Why wave independence plateaus and how to increase novel record creation", "nilo-v1", "pending"));
        q.push(rq("r2", "Compare GPTOSS and Phi4 answers on Rust self-repair strategy", "multi-brain-council", "pending"));
        if council.iter().any(|m| m.name.to_lowercase().contains("flux")) {
            q.push(rq("r3", "Use Flux brains for dashboard visual design and multimodal reporting", "vision-council", "pending"));
        }
        q
    }

    fn render_status(m: &NiloModule49Manifest) -> String {
        let mut out = String::new();
        out.push_str("# Nilo v1 Autonomous Multi-Brain OS\n\n");
        out.push_str("## What was added\n");
        out.push_str("- Autonomous notification center\n- Permission request manager\n- Multi-brain council and skill routing\n- Persistent goals and research queue\n- Workspace/IDE capability manifest\n- Daemon/autonomous mode manifest\n- Model-specific council roles for GPTOSS, Phi, DeepSeek, Qwen, Gemma, Flux, Jina, Llama/GGUF\n\n");
        out.push_str("## Notifications\n");
        for n in &m.notification_center { out.push_str(&format!("- [{}] **{}**: {}\n", n.level, n.title, n.message)); }
        out.push_str("\n## Permission requests\n");
        for p in &m.permission_requests { out.push_str(&format!("- **{}** risk={} env=`{}` — {}\n", p.capability, p.risk, p.approval_env, p.reason)); }
        out.push_str("\n## Council\n");
        for c in &m.council { out.push_str(&format!("- **{}** → {} | backend={} | caps={:?}\n", c.name, c.role, c.backend, c.capabilities)); }
        out.push_str("\n## User-visible behavior\n");
        out.push_str("Nilo can now write notification/event files without waiting for a chat message. The dashboard can read these files and show requests like: missing dependency, permission needed, code defect found, or creative/research proposal.\n");
        out
    }

    fn write_workspace_seed(os_dir: &std::path::Path, manifest: &NiloModule49Manifest) -> anyhow::Result<()> {
        let workspace = os_dir.join("workspace");
        std::fs::create_dir_all(&workspace)?;
        std::fs::write(workspace.join("README_NILO_WORKSPACE.md"), format!("# Nilo Workspace\n\nRoot: `{}`\n\nNilo may create files/folders here when workspace write permission is allowed.\n", manifest.workspace.root))?;
        std::fs::write(workspace.join("pending_user_messages.md"), "# Pending Nilo Messages\n\nNilo will place permission requests, creative ideas, and code repair proposals here when they need user attention.\n")?;
        Ok(())
    }

    fn append_to_main_status(brain_root: &std::path::Path, manifest: &NiloModule49Manifest) -> anyhow::Result<()> {
        let status = brain_root.join("autonomous_status.md");
        let mut existing = std::fs::read_to_string(&status).unwrap_or_default();
        existing.push_str("\n\n---\n\n");
        existing.push_str("# v1 Autonomous Notifications Enabled\n\n");
        existing.push_str(&format!("Council brains: {}\n\n", manifest.council.len()));
        existing.push_str("Nilo will notify you when it needs permission, finds code defects, creates research ideas, or proposes upgrades.\n");
        std::fs::write(status, existing)?;
        Ok(())
    }

    fn locate_or_create_brain_root(model_root: &std::path::Path) -> anyhow::Result<std::path::PathBuf> {
        let candidates = [
            model_root.join("gptoss/nilo_wave_brain"),
            model_root.join("nilo_wave_brain"),
            std::path::PathBuf::from("./model_dir/gptoss/nilo_wave_brain"),
            std::path::PathBuf::from("./nilo_wave_brain"),
        ];
        for c in &candidates { if c.exists() { return Ok(c.clone()); } }
        std::fs::create_dir_all(&candidates[0])?;
        Ok(candidates[0].clone())
    }

    fn has_safetensors(p: &std::path::Path) -> bool { walkdir::WalkDir::new(p).max_depth(2).into_iter().flatten().any(|e| e.path().extension().map(|x| x == "safetensors").unwrap_or(false)) }
    fn has_gguf(p: &std::path::Path) -> bool { walkdir::WalkDir::new(p).max_depth(2).into_iter().flatten().any(|e| e.path().extension().map(|x| x == "gguf").unwrap_or(false)) }
    fn command_exists(cmd: &str) -> bool { std::process::Command::new("sh").arg("-lc").arg(format!("command -v {} >/dev/null 2>&1", cmd)).status().map(|s| s.success()).unwrap_or(false) }
    fn now_id(prefix: &str) -> String { format!("{}_{}", prefix, chrono::Utc::now().timestamp_millis()) }
    fn note(level: &str, title: &str, message: &str, action: &str, source: &str) -> NiloNotification { NiloNotification { id: now_id("note"), level: level.into(), title: title.into(), message: message.into(), created_at: chrono::Utc::now().to_rfc3339(), action: action.into(), source: source.into() } }
    fn permission(cap: &str, reason: &str, risk: &str, env: &str) -> PermissionRequest { PermissionRequest { id: now_id("perm"), capability: cap.into(), reason: reason.into(), risk: risk.into(), requested_at: chrono::Utc::now().to_rfc3339(), status: "pending-user-approval".into(), approval_env: env.into() } }
    fn goal(id: &str, text: &str, priority: u8) -> PersistentGoal { PersistentGoal { id: id.into(), goal: text.into(), status: "active".into(), priority, created_at: chrono::Utc::now().to_rfc3339() } }
    fn rq(id: &str, topic: &str, by: &str, status: &str) -> ResearchQueueItem { ResearchQueueItem { id: id.into(), topic: topic.into(), suggested_by: by.into(), status: status.into(), evidence_file: format!("research_queue/{}.md", id) } }
    fn merge(mut a: Vec<String>, b: Vec<String>) -> Vec<String> { for x in b { if !a.contains(&x) { a.push(x); } } a }
    fn write_json<P: AsRef<std::path::Path>, T: serde::Serialize + ?Sized>(p: P, v: &T) -> anyhow::Result<()> { std::fs::write(p, serde_json::to_string_pretty(v)?)?; Ok(()) }
    fn write_jsonl<P: AsRef<std::path::Path>, T: serde::Serialize>(p: P, items: &[T]) -> anyhow::Result<()> { let mut s = String::new(); for it in items { s.push_str(&serde_json::to_string(it)?); s.push('\n'); } std::fs::write(p, s)?; Ok(()) }
    fn write_markdown<P: AsRef<std::path::Path>>(p: P, s: &str) -> anyhow::Result<()> { std::fs::write(p, s)?; Ok(()) }
}
