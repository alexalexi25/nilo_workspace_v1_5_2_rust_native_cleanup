pub mod nilo_hardware_brain_lifecycle_module46 {
    use super::*;
    const MAX_WAVE_BRAIN_BYTES: u64 = 15 * 1024 * 1024 * 1024;

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct WaveBrainSlot {
        pub slot_id: usize,
        pub path: PathBuf,
        pub size_bytes: u64,
        pub active: bool,
        pub reason: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct BrainLifecycleRegistry {
        pub created_at: String,
        pub max_slot_bytes: u64,
        pub active_slot: usize,
        pub slots: Vec<WaveBrainSlot>,
        pub policy: Vec<String>,
    }

    pub fn write_startup_policy(model_root: &Path) -> anyhow::Result<PathBuf> {
        let base = model_root.join("nilo_wave_brain_policy");
        fs::create_dir_all(&base)?;
        let path = base.join("STARTUP_POLICY.md");
        let text = format!(
            "# Nilo Startup Policy\n\n\
            - Nilo first searches for an existing wave brain.\n\
            - If a wave brain exists and is below 15GB, it is reused.\n\
            - A second wave brain slot is created only when the active slot exceeds 15GB.\n\
            - Hardware access is limited by OS permissions and explicit environment flags.\n\
            - Folder reading is allowed for paths visible to the process.\n\
            - Overclock/hardware write operations are plan-only unless NILO_ALLOW_HARDWARE_CONTROL=1 and the user confirms.\n\n\
            Generated: {}\n",
            chrono::Utc::now().to_rfc3339()
        );
        fs::write(&path, text)?;
        Ok(path)
    }

    pub fn select_or_create_wave_brain(model_root: &Path) -> anyhow::Result<PathBuf> {
        let registry_path = model_root.join("nilo_wave_brain_registry.json");
        let mut slots = discover_existing_slots(model_root)?;
        if slots.is_empty() {
            let p = model_root.join("nilo_wave_brain");
            fs::create_dir_all(&p)?;
            slots.push(WaveBrainSlot { slot_id: 1, path: p, size_bytes: 0, active: true, reason: "created_first_wave_brain".into() });
        }

        slots.sort_by_key(|s| s.slot_id);
        let mut active_idx = None;
        for (i, s) in slots.iter().enumerate() {
            if s.size_bytes < MAX_WAVE_BRAIN_BYTES {
                active_idx = Some(i);
                break;
            }
        }
        if active_idx.is_none() {
            let next_id = slots.iter().map(|s| s.slot_id).max().unwrap_or(0) + 1;
            let p = model_root.join(format!("nilo_wave_brain_{:03}", next_id));
            fs::create_dir_all(&p)?;
            slots.push(WaveBrainSlot { slot_id: next_id, path: p, size_bytes: 0, active: true, reason: "previous_slots_exceeded_15gb".into() });
            active_idx = Some(slots.len() - 1);
        }
        let active_i = active_idx.unwrap();
        for (i, s) in slots.iter_mut().enumerate() { s.active = i == active_i; }
        let active_slot = slots[active_i].slot_id;
        let active_path = slots[active_i].path.clone();
        let reg = BrainLifecycleRegistry {
            created_at: chrono::Utc::now().to_rfc3339(),
            max_slot_bytes: MAX_WAVE_BRAIN_BYTES,
            active_slot,
            slots,
            policy: vec![
                "reuse_existing_wave_brain_before_creating_new".into(),
                "create_new_slot_only_after_15gb".into(),
                "do_not_duplicate_wave_brain_on_restart".into(),
                "monitor_new_model_directories_each_cycle".into(),
            ],
        };
        fs::write(&registry_path, serde_json::to_string_pretty(&reg)?)?;
        let status = active_path.join("BRAIN_SLOT_STATUS.md");
        fs::write(&status, format!("# Active Nilo Wave Brain Slot\n\nActive slot: {}\nPath: {:?}\nMax slot size: 15GB\nExisting brain reused: true\nUpdated: {}\n", active_slot, active_path, chrono::Utc::now().to_rfc3339()))?;
        Ok(active_path)
    }

    fn discover_existing_slots(model_root: &Path) -> anyhow::Result<Vec<WaveBrainSlot>> {
        let mut slots = Vec::new();
        let first = model_root.join("nilo_wave_brain");
        if first.exists() {
            slots.push(WaveBrainSlot { slot_id: 1, size_bytes: dir_size(&first), path: first, active: false, reason: "existing_primary".into() });
        }
        if model_root.exists() {
            for e in fs::read_dir(model_root)? {
                let e = e?;
                let p = e.path();
                if !p.is_dir() { continue; }
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if let Some(suffix) = name.strip_prefix("nilo_wave_brain_") {
                    if let Ok(id) = suffix.parse::<usize>() {
                        slots.push(WaveBrainSlot { slot_id: id, size_bytes: dir_size(&p), path: p, active: false, reason: "existing_rotated_slot".into() });
                    }
                }
            }
        }
        Ok(slots)
    }

    fn dir_size(path: &Path) -> u64 {
        WalkDir::new(path)
            .into_iter()
            .filter_map(|e| e.ok())
            .filter_map(|e| e.metadata().ok())
            .filter(|m| m.is_file())
            .map(|m| m.len())
            .sum()
    }

    pub fn write_hardware_access_manifest(model_root: &Path, data_dir: &Path) -> anyhow::Result<PathBuf> {
        fs::create_dir_all(data_dir)?;
        let path = data_dir.join("HARDWARE_ACCESS_POLICY.md");
        let can_root = unsafe { libc::geteuid() == 0 };
        let nvidia = Command::new("sh").arg("-lc").arg("command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L || true").output().ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default();
        let text = format!(
            "# Nilo Hardware Access Policy\n\n\
            Model root: {:?}\n\
            Running as root: {}\n\
            NVIDIA devices: {}\n\n\
            ## What Nilo can do\n\
            - Read folders/files that the OS user can access.\n\
            - Use CPU/RAM according to configured budgets.\n\
            - Detect GPU tools such as nvidia-smi.\n\
            - Execute approved app-manager/sandbox commands.\n\n\
            ## What requires explicit approval\n\
            - apt/pip/npm/cargo/docker installs.\n\
            - hardware write operations.\n\
            - overclock commands.\n\n\
            ## Overclock policy\n\
            Nilo never overclocks automatically. It only writes a plan unless NILO_ALLOW_HARDWARE_CONTROL=1 and you explicitly approve.\n\n\
            Updated: {}\n",
            model_root,
            can_root,
            if nvidia.is_empty() { "none".to_string() } else { nvidia },
            chrono::Utc::now().to_rfc3339()
        );
        fs::write(&path, text)?;
        Ok(path)
    }

    pub fn index_folder_for_nilo(folder: &Path, data_dir: &Path) -> anyhow::Result<PathBuf> {
        if !folder.exists() { anyhow::bail!("folder does not exist: {:?}", folder); }
        fs::create_dir_all(data_dir)?;
        let out = data_dir.join("folder_read_indexes.jsonl");
        let mut f = OpenOptions::new().create(true).append(true).open(&out)?;
        let allowed = ["rs","toml","json","md","txt","py","sh","yaml","yml","html","css","js","ts","tsx","jsx","log"];
        let mut count = 0usize;
        let mut bytes = 0u64;
        for e in WalkDir::new(folder).max_depth(12).into_iter().filter_map(|e| e.ok()) {
            let p = e.path();
            if !p.is_file() { continue; }
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            if !allowed.contains(&ext.as_str()) { continue; }
            let meta = match p.metadata() { Ok(m) => m, Err(_) => continue };
            if meta.len() > 32 * 1024 * 1024 { continue; }
            let rec = serde_json::json!({
                "ts": chrono::Utc::now().to_rfc3339(),
                "event": "folder_file_seen",
                "path": p.display().to_string(),
                "bytes": meta.len(),
                "ext": ext,
            });
            writeln!(f, "{}", rec)?;
            count += 1;
            bytes += meta.len();
        }
        let summary = data_dir.join("FOLDER_READ_STATUS.md");
        fs::write(&summary, format!("# Folder Read Index\n\nFolder: {:?}\nFiles indexed: {}\nBytes indexed: {}\nIndex: {:?}\nUpdated: {}\n", folder, count, bytes, out, chrono::Utc::now().to_rfc3339()))?;
        Ok(summary)
    }

    pub fn hardware_control_plan(data_dir: &Path) -> anyhow::Result<PathBuf> {
        fs::create_dir_all(data_dir)?;
        let path = data_dir.join("HARDWARE_CONTROL_PLAN.md");
        let allow = super::env_flag("NILO_ALLOW_HARDWARE_CONTROL");
        let text = format!(
            "# Hardware Control / Overclock Plan\n\n\
            Status: plan-only\n\
            NILO_ALLOW_HARDWARE_CONTROL: {}\n\n\
            Nilo can detect hardware and suggest performance settings, but it does not overclock automatically.\n\n\
            Suggested safe steps:\n\
            1. Inspect CPU governor: `cpupower frequency-info`\n\
            2. Inspect GPU clocks: `nvidia-smi -q -d CLOCK`\n\
            3. Prefer performance governor before overclocking.\n\
            4. Require manual confirmation for any write command.\n\n\
            Dangerous commands are not executed by this function.\n\n\
            Updated: {}\n",
            allow,
            chrono::Utc::now().to_rfc3339()
        );
        fs::write(&path, text)?;
        Ok(path)
    }
}
