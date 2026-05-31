pub mod nilo_module56_longrun_multimodal_io {
    use super::*;
    use serde::{Serialize, Deserialize};
    use std::fs::{self, OpenOptions, File};
    use std::io::Write;
    use std::path::{Path, PathBuf};

    pub const VERSION: &str = "module56_longrun_multimodal_io";

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct LongRunPlan {
        pub version: String,
        pub created_at: String,
        pub mode: String,
        pub recommended_runtime_days: u32,
        pub phases: Vec<LongRunPhase>,
        pub multimodal_inbox: String,
        pub multimodal_outbox: String,
        pub daemon_files: Vec<String>,
        pub notes: Vec<String>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct LongRunPhase {
        pub name: String,
        pub target: String,
        pub loop_policy: String,
        pub outputs: Vec<String>,
    }

    pub fn bootstrap(model_root: &Path) -> anyhow::Result<PathBuf> {
        let wave_dir = find_wave_root(model_root);
        fs::create_dir_all(&wave_dir)?;
        let base = wave_dir.join("module56_longrun_multimodal");
        fs::create_dir_all(&base)?;
        for d in ["multimodal_inbox/text","multimodal_inbox/files","multimodal_inbox/image","multimodal_inbox/audio","multimodal_inbox/video","multimodal_outbox/text","multimodal_outbox/files","multimodal_outbox/image","multimodal_outbox/audio","multimodal_outbox/video","longrun_checkpoints","teacher_distillation","wave_only_audits"] {
            fs::create_dir_all(base.join(d))?;
        }
        let plan = LongRunPlan {
            version: VERSION.into(),
            created_at: chrono::Utc::now().to_rfc3339(),
            mode: "multi_day_autonomous_extraction_and_stabilization".into(),
            recommended_runtime_days: std::env::var("NILO_RECOMMENDED_RUNTIME_DAYS").ok().and_then(|v| v.parse().ok()).unwrap_or(7),
            phases: vec![
                phase("model_inventory", "discover every safetensors/GGUF/Diffusers/code/media artifact", "repeat every 10 minutes and detect new brains", vec!["nilo_model_discovery.json", "brain_inventory.jsonl"]),
                phase("full_tensor_absorption", "extract tensors and chunk weights from all readable models", "run forever with checkpoints; resume after restart", vec!["tensor_absorption_queue.jsonl", "coverage_status.json"]),
                phase("teacher_distillation", "ask gptoss/phi4/other teachers for synthetic curriculum and explanations", "use council answers until wave-only score rises", vec!["teacher_dialogues.jsonl", "distilled_lessons.jsonl"]),
                phase("debate_validation", "make brains answer, critique, disagree and vote", "store disagreement and confidence graph", vec!["debate_traces.jsonl", "consensus_graph.json"]),
                phase("wave_stabilization", "convert distilled concepts, tensors and media to wave memory", "continue until stability target is met", vec!["nilo_wave_brain.mmap", "autonomous_status.md"]),
                phase("wave_only_audit", "test if wave brain can answer without teachers", "periodic recall benchmark", vec!["wave_only_audits/*.json"]),
                phase("multimodal_io", "accept text/files/images/audio/video from user and produce files back", "watch inbox and write results to outbox", vec!["multimodal_inbox_manifest.jsonl", "multimodal_outbox_manifest.jsonl"]),
            ],
            multimodal_inbox: base.join("multimodal_inbox").display().to_string(),
            multimodal_outbox: base.join("multimodal_outbox").display().to_string(),
            daemon_files: vec!["nilo.service.template".into(), "tmux_run_nilo.sh".into(), "watch_status.sh".into()],
            notes: vec![
                "Run inside tmux or systemd so SSH disconnects do not stop extraction.".into(),
                "Nilo should reuse the existing wave brain and resume checkpoints instead of starting over.".into(),
                "Complete semantic extraction from arbitrary model weights is not guaranteed by any finite one-pass algorithm; this layer runs iterative distillation plus absorption for days.".into(),
            ],
        };
        write_json(base.join("NiloModule56_LONGRUN_PLAN.json"), &plan)?;
        write_daemon_files(&base)?;
        write_status_md(base.join("NiloModule56_LONGRUN_STATUS.md"), &plan)?;
        append_notification(&wave_dir, "module56_longrun_multimodal_ready", "Nilo is configured for multi-day extraction, teacher distillation, wave stabilization, and multimodal inbox/outbox.")?;
        Ok(base.join("NiloModule56_LONGRUN_STATUS.md"))
    }

    pub fn record_media_inbox(wave_dir: &Path, path: &Path, kind: &str, bytes: u64, note: &str) -> anyhow::Result<()> {
        let base = wave_dir.join("module56_longrun_multimodal");
        fs::create_dir_all(&base)?;
        let rec = serde_json::json!({"ts":chrono::Utc::now().to_rfc3339(),"kind":kind,"path":path.display().to_string(),"bytes":bytes,"note":note,"status":"queued_for_multimodal_digestion"});
        append_jsonl(base.join("multimodal_inbox_manifest.jsonl"), &rec)?;
        append_notification(wave_dir, "multimodal_input_received", &format!("{} input queued: {}", kind, path.display()))?;
        Ok(())
    }

    pub fn list_outbox(wave_dir: &Path) -> anyhow::Result<Vec<serde_json::Value>> {
        let manifest = wave_dir.join("module56_longrun_multimodal").join("multimodal_outbox_manifest.jsonl");
        if !manifest.exists() { return Ok(vec![]); }
        let text = fs::read_to_string(manifest)?;
        Ok(text.lines().rev().take(80).filter_map(|l| serde_json::from_str(l).ok()).collect())
    }

    pub fn write_outbox_text(wave_dir: &Path, filename: &str, text: &str, reason: &str) -> anyhow::Result<PathBuf> {
        let dir = wave_dir.join("module56_longrun_multimodal").join("multimodal_outbox/text");
        fs::create_dir_all(&dir)?;
        let safe = filename.chars().filter(|c| c.is_ascii_alphanumeric() || ['.','_','-'].contains(c)).collect::<String>();
        let path = dir.join(if safe.is_empty() { "nilo_message.txt".into() } else { safe });
        fs::write(&path, text)?;
        let rec = serde_json::json!({"ts":chrono::Utc::now().to_rfc3339(),"kind":"text","path":path.display().to_string(),"bytes":text.as_bytes().len(),"reason":reason});
        append_jsonl(wave_dir.join("module56_longrun_multimodal/multimodal_outbox_manifest.jsonl"), &rec)?;
        Ok(path)
    }

    fn phase(name: &str, target: &str, loop_policy: &str, outputs: Vec<&str>) -> LongRunPhase {
        LongRunPhase { name:name.into(), target:target.into(), loop_policy:loop_policy.into(), outputs:outputs.into_iter().map(|s| s.into()).collect() }
    }

    fn write_daemon_files(base: &Path) -> anyhow::Result<()> {
        fs::write(base.join("tmux_run_nilo.sh"), "#!/usr/bin/env bash\nset -e\ncd /root/project\ntmux new -s nilo 'NILO_FOREVER=1 NILO_SCAN_ALL_MODELS=1 NILO_LONGRUN=1 cargo run --release'\n")?;
        fs::write(base.join("watch_status.sh"), "#!/usr/bin/env bash\nwatch -n 5 'cat /root/project/model_dir/gptoss/nilo_wave_brain/autonomous_status.md; echo; tail -n 20 /root/project/model_dir/gptoss/nilo_wave_brain/autonomous_events.jsonl'\n")?;
        fs::write(base.join("nilo.service.template"), "[Unit]\nDescription=Nilo Autonomous Long-Run Wave Brain\nAfter=network.target\n\n[Service]\nWorkingDirectory=/root/project\nEnvironment=NILO_FOREVER=1\nEnvironment=NILO_SCAN_ALL_MODELS=1\nEnvironment=NILO_LONGRUN=1\nExecStart=/root/.cargo/bin/cargo run --release\nRestart=always\nRestartSec=10\n\n[Install]\nWantedBy=multi-user.target\n")?;
        Ok(())
    }

    fn write_status_md(path: PathBuf, plan: &LongRunPlan) -> anyhow::Result<()> {
        let mut md = String::new();
        md.push_str("# NILO module56 Long-Run Multimodal Stabilization\n\n");
        md.push_str(&format!("Mode: `{}`  \nRecommended runtime: **{} days**  \nInbox: `{}`  \nOutbox: `{}`\n\n", plan.mode, plan.recommended_runtime_days, plan.multimodal_inbox, plan.multimodal_outbox));
        md.push_str("## Phases\n");
        for p in &plan.phases { md.push_str(&format!("- **{}** — {} — `{}`\n", p.name, p.target, p.loop_policy)); }
        md.push_str("\n## How to run for days\n\n```bash\ncd /root/project\ntmux new -s nilo\nNILO_FOREVER=1 NILO_SCAN_ALL_MODELS=1 NILO_LONGRUN=1 cargo run --release\n# detach: Ctrl+B then D\n```\n");
        fs::write(path, md)?;
        Ok(())
    }

    fn append_notification(wave_dir: &Path, event: &str, message: &str) -> anyhow::Result<()> {
        append_jsonl(wave_dir.join("autonomous_events.jsonl"), &serde_json::json!({"ts":chrono::Utc::now().to_rfc3339(),"event":event,"message":message,"requires_user_attention":false}))
    }

    fn find_wave_root(root: &Path) -> PathBuf {
        for p in [root.join("gptoss/nilo_wave_brain"), root.join("nilo_wave_brain")] { if p.exists() { return p; } }
        root.join("gptoss/nilo_wave_brain")
    }

    fn write_json<P: AsRef<Path>, T: Serialize + ?Sized>(p: P, v: &T) -> anyhow::Result<()> { fs::write(p, serde_json::to_string_pretty(v)?)?; Ok(()) }
    fn append_jsonl<P: AsRef<Path>, T: Serialize>(p: P, item: &T) -> anyhow::Result<()> { if let Some(parent)=p.as_ref().parent(){fs::create_dir_all(parent)?;} let mut f=OpenOptions::new().create(true).append(true).open(p)?; writeln!(f,"{}",serde_json::to_string(item)?)?; Ok(()) }
}
