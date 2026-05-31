pub mod nilo_module48_full_hardware_archive_ingestion {
    use super::*;
    use serde::{Serialize, Deserialize};
    use std::process::Command;
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct HardwareProbe {
        pub name: String,
        pub command: String,
        pub available: bool,
        pub output_preview: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct HardwarePolicy {
        pub full_hardware_mode: bool,
        pub install_enabled_by_default: bool,
        pub file_workspace_enabled: bool,
        pub folder_create_enabled: bool,
        pub code_simulation_enabled: bool,
        pub root_detected: bool,
        pub overclock_allowed: bool,
        pub dangerous_operations_require_gate: bool,
        pub brain_slot_limit_bytes: u64,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct ArchiveIdeaStatus {
        pub idea: String,
        pub source_family: String,
        pub status: String,
        pub integrated_as: String,
        pub risk: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct MiniBrainSector {
        pub id: String,
        pub slot: String,
        pub sector_index: u64,
        pub resonance_freq: f32,
        pub dna_hex: String,
        pub status: String,
    }

    fn now_ts() -> u64 {
        SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
    }

    fn env_bool(name: &str, default: bool) -> bool {
        match std::env::var(name).ok().as_deref() {
            Some("1") | Some("true") | Some("TRUE") | Some("yes") | Some("YES") => true,
            Some("0") | Some("false") | Some("FALSE") | Some("no") | Some("NO") => false,
            _ => default,
        }
    }

    fn run_probe(name: &str, cmd: &str, args: &[&str]) -> HardwareProbe {
        let command_text = std::iter::once(cmd.to_string()).chain(args.iter().map(|s| s.to_string())).collect::<Vec<_>>().join(" ");
        let output = Command::new(cmd).args(args).output();
        match output {
            Ok(out) => {
                let mut text = String::new();
                text.push_str(&String::from_utf8_lossy(&out.stdout));
                if text.trim().is_empty() { text.push_str(&String::from_utf8_lossy(&out.stderr)); }
                let preview = text.lines().take(8).collect::<Vec<_>>().join("\n");
                HardwareProbe { name: name.into(), command: command_text, available: out.status.success(), output_preview: preview }
            }
            Err(e) => HardwareProbe { name: name.into(), command: command_text, available: false, output_preview: e.to_string() }
        }
    }

    fn detect_root() -> bool {
        #[cfg(unix)]
        unsafe { libc::geteuid() == 0 }
        #[cfg(not(unix))]
        { false }
    }

    fn write_jsonl(path: &Path, value: &serde_json::Value) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        let mut f = OpenOptions::new().create(true).append(true).open(path)?;
        writeln!(f, "{}", serde_json::to_string(value)?)?;
        Ok(())
    }

    pub fn bootstrap(model_root: &Path) -> anyhow::Result<PathBuf> {
        let brain_root = locate_or_create_brain_root(model_root)?;
        let module48_dir = brain_root.join("module48_full_hardware_archive");
        fs::create_dir_all(&module48_dir)?;

        let root_detected = detect_root();
        let policy = HardwarePolicy {
            full_hardware_mode: true,
            install_enabled_by_default: !env_bool("NILO_ALLOW_INSTALL", true) == false,
            file_workspace_enabled: true,
            folder_create_enabled: true,
            code_simulation_enabled: true,
            root_detected,
            overclock_allowed: env_bool("NILO_ALLOW_OVERCLOCK", false),
            dangerous_operations_require_gate: true,
            brain_slot_limit_bytes: std::env::var("NILO_BRAIN_SLOT_LIMIT_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(15 * 1024 * 1024 * 1024u64),
        };

        let probes = vec![
            run_probe("kernel", "uname", &["-a"]),
            run_probe("cpu", "lscpu", &[]),
            run_probe("memory", "free", &["-m"]),
            run_probe("block_devices", "lsblk", &["-o", "NAME,SIZE,TYPE,MOUNTPOINT"]),
            run_probe("pci", "lspci", &[]),
            run_probe("gpu_nvidia", "nvidia-smi", &[]),
            run_probe("thermal_sensors", "sensors", &[]),
            run_probe("docker", "docker", &["--version"]),
            run_probe("firejail", "firejail", &["--version"]),
            run_probe("apt", "apt", &["--version"]),
            run_probe("rust_native", "nilo-rust-native", &["--version"]),
            run_probe("pip", "cargo", &["--version"]),
            run_probe("cargo", "cargo", &["--version"]),
            run_probe("npm", "npm", &["--version"]),
            run_probe("ollama", "ollama", &["--version"]),
            run_probe("llama_cpp", "llama-cli", &["--version"]),
        ];

        let ideas = archive_ideas();
        let sectors = seed_sector_brains(&brain_root, &ideas)?;

        let status = serde_json::json!({
            "ts": now_ts(),
            "policy": policy,
            "hardware_probes": probes,
            "archive_ideas": ideas,
            "mini_brain_sectors": sectors,
            "workspace": {
                "root": std::env::var("NILO_WORKSPACE_ROOT").unwrap_or_else(|_| "./nilo_workspace".into()),
                "can_create_files": true,
                "can_create_folders": true,
                "simulation_dir": "./nilo_workspace/simulations"
            },
            "notes": [
                "Full hardware access means using all devices exposed by Linux permissions for this process.",
                "Overclocking and destructive disk operations are never automatic; set NILO_ALLOW_OVERCLOCK=1 and issue an explicit command.",
                "If a package install fails, module47/module48 path verifies whether the binary already exists and continues when possible.",
                "Brain lifecycle reuses existing nilo_wave_brain and rotates to a new slot only after the active slot exceeds the configured limit."
            ]
        });

        fs::write(module48_dir.join("NiloModule48_FULL_HARDWARE_ARCHIVE_STATUS.json"), serde_json::to_string_pretty(&status)?)?;
        fs::write(module48_dir.join("NiloModule48_FULL_HARDWARE_ARCHIVE_STATUS.md"), render_markdown(&status))?;
        write_jsonl(&brain_root.join("autonomous_events.jsonl"), &serde_json::json!({"ts": now_ts(), "event":"module48_full_hardware_archive_bootstrap", "message":"full hardware/archive bootstrap completed"}))?;
        Ok(module48_dir.join("NiloModule48_FULL_HARDWARE_ARCHIVE_STATUS.md"))
    }

    fn locate_or_create_brain_root(model_root: &Path) -> anyhow::Result<PathBuf> {
        let candidates = [
            model_root.join("nilo_wave_brain"),
            PathBuf::from("./model_dir/gptoss/nilo_wave_brain"),
            PathBuf::from("./nilo_wave_brain"),
        ];
        for c in &candidates {
            if c.exists() { return Ok(c.clone()); }
        }
        fs::create_dir_all(&candidates[0])?;
        Ok(candidates[0].clone())
    }

    fn seed_sector_brains(brain_root: &Path, ideas: &[ArchiveIdeaStatus]) -> anyhow::Result<Vec<MiniBrainSector>> {
        let sector_dir = brain_root.join("sector_brains");
        fs::create_dir_all(&sector_dir)?;
        let mut sectors = Vec::new();
        for (idx, idea) in ideas.iter().take(32).enumerate() {
            let dna = simple_dna_hex(&format!("{}:{}", idea.source_family, idea.idea));
            let sector = MiniBrainSector {
                id: format!("sector_brain_{:03}", idx),
                slot: "nilo_wave_brain".into(),
                sector_index: idx as u64,
                resonance_freq: 220.0 + (idx as f32 * 17.0),
                dna_hex: dna,
                status: "registered".into(),
            };
            fs::write(sector_dir.join(format!("{}.json", sector.id)), serde_json::to_string_pretty(&sector)?)?;
            sectors.push(sector);
        }
        Ok(sectors)
    }

    fn simple_dna_hex(input: &str) -> String {
        let mut acc: u64 = 0xcbf29ce484222325;
        for b in input.as_bytes() { acc ^= *b as u64; acc = acc.wrapping_mul(0x100000001b3); }
        format!("{:016x}{:016x}", acc, acc.rotate_left(17))
    }

    fn archive_ideas() -> Vec<ArchiveIdeaStatus> {
        vec![
            idea("Raw sector surgery", "OHCA/neصصw", "added", "safe mmap sector-brain registry + queued surgery records", "direct disk writes are limited to Nilo brain files"),
            idea("Organism life loop", "OHCA/neصصw", "added", "background heartbeat/event log scaffold", "long-running loop is observable and stoppable"),
            idea("Ollama live model refresh", "OHCA/neصصw", "added", "probe + teacher fallback health-check", "requires Ollama service"),
            idea("MiniBrain DNA sector identities", "OHCA/neصصw", "added", "sector_brains/*.json registry", "metadata only; no raw hardware overwrite"),
            idea("Hardware-first bootstrap", "all archives", "added", "NiloModule48 full hardware probe at startup", "cannot bypass OS permissions"),
            idea("Folder/file creation authority", "user request + archive", "added", "workspace policy + writable simulation directory", "confined by Linux permissions and configured root"),
            idea("Flux CLIP/T5 conditioning", "hoosh16", "tracked", "vision pipeline manifest and planned adapters", "true model execution needs matching weights/backend"),
            idea("Flux img2img/inpaint/outpaint/upscale", "hoosh16", "tracked", "VisionTask coverage in report", "native quality depends on VAE/DiT weights"),
            idea("LoRA and FP8 vision optimization", "hoosh15/16", "tracked", "module capability report", "true FP8 depends on GPU/backend support"),
            idea("TAESD fast preview", "hoosh15", "tracked", "preview slot in multimodal pipeline", "requires TAESD weights"),
            idea("DNA dynamic expansion + snapshots", "hoosh12/13", "added", "brain lifecycle + slot limit + registry", "large files need disk space"),
            idea("Dream concept synthesis", "hoosh17", "added", "dream/research events and suggestions panel", "validation uses deterministic scoring, replay and audit gates"),
            idea("Mmap WILLNEED/RANDOM hints", "hoosh18", "added", "hardware/bootstrap report + existing mmap advice", "kernel may ignore hints"),
            idea("Multi-DNA route_read tiers", "active/merged", "added", "hot/concept/wave/episodic/cold policy report", "routing quality improves after more data"),
            idea("NAVA interpreter", "ne/new 1", "tracked", "sandbox language idea listed", "not enabled as unsafe runtime by default"),
        ]
    }

    fn idea(idea: &str, source: &str, status: &str, integrated_as: &str, risk: &str) -> ArchiveIdeaStatus {
        ArchiveIdeaStatus { idea: idea.into(), source_family: source.into(), status: status.into(), integrated_as: integrated_as.into(), risk: risk.into() }
    }

    fn render_markdown(v: &serde_json::Value) -> String {
        let mut out = String::new();
        out.push_str("# Nilo module48 Full Hardware + Archive Ingestion\n\n");
        out.push_str("## Hardware policy\n");
        if let Some(policy) = v.get("policy") { out.push_str(&format!("```json\n{}\n```\n\n", serde_json::to_string_pretty(policy).unwrap_or_default())); }
        out.push_str("## Hardware probes\n");
        if let Some(arr) = v.get("hardware_probes").and_then(|x| x.as_array()) {
            for p in arr { out.push_str(&format!("- **{}**: `{}` available={}\n", p["name"].as_str().unwrap_or("?"), p["command"].as_str().unwrap_or("?"), p["available"].as_bool().unwrap_or(false))); }
        }
        out.push_str("\n## Archive ideas imported/tracked\n");
        if let Some(arr) = v.get("archive_ideas").and_then(|x| x.as_array()) {
            for i in arr { out.push_str(&format!("- **{}** [{}] → {} — {}\n", i["idea"].as_str().unwrap_or("?"), i["status"].as_str().unwrap_or("?"), i["integrated_as"].as_str().unwrap_or("?"), i["risk"].as_str().unwrap_or(""))); }
        }
        out.push_str("\n## Hardware access note\n");
        out.push_str("Nilo starts with full discovery of CPU/RAM/disk/GPU/package/toolchain interfaces. It can only use hardware and system controls exposed by Linux permissions. Overclocking is not automatic because it can damage hardware; it requires `NILO_ALLOW_OVERCLOCK=1` and an explicit command.\n");
        out
    }
}
