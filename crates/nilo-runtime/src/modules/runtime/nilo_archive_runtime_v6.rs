pub mod nilo_archive_runtime_v6 {
    use std::collections::{HashMap, VecDeque};
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};
    use walkdir::WalkDir;

    #[derive(Debug, Clone)]
    pub struct ArchiveRuntimeConfig {
        pub root: PathBuf,
        pub dna_dir: PathBuf,
        pub sandbox_dir: PathBuf,
        pub dream_interval_secs: u64,
        pub meditation_interval_secs: u64,
        pub max_file_bytes: u64,
        pub allow_external_commands: bool,
    }

    impl ArchiveRuntimeConfig {
        pub fn new(root: impl AsRef<Path>) -> Self {
            let root = root.as_ref().to_path_buf();
            Self {
                dna_dir: root.join("dna"),
                sandbox_dir: root.join("nilo_sandbox"),
                root,
                dream_interval_secs: 300,
                meditation_interval_secs: 180,
                max_file_bytes: 16 * 1024 * 1024,
                allow_external_commands: false,
            }
        }
    }

    #[derive(Debug, Clone)]
    pub struct ArchiveEvent {
        pub ts: u64,
        pub kind: String,
        pub message: String,
    }

    #[derive(Debug, Default)]
    pub struct ArchiveJournal {
        events: VecDeque<ArchiveEvent>,
        max_events: usize,
    }

    impl ArchiveJournal {
        pub fn new(max_events: usize) -> Self { Self { events: VecDeque::new(), max_events } }
        pub fn push(&mut self, kind: impl Into<String>, message: impl Into<String>) {
            let ts = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            self.events.push_back(ArchiveEvent { ts, kind: kind.into(), message: message.into() });
            while self.events.len() > self.max_events { self.events.pop_front(); }
        }
        pub fn export_text(&self) -> String {
            self.events.iter().map(|e| format!("{} [{}] {}", e.ts, e.kind, e.message)).collect::<Vec<_>>().join("\n")
        }
    }

    #[derive(Debug, Clone)]
    pub struct DreamResult {
        pub concepts: Vec<String>,
        pub synthetic_memory: String,
        pub score: f32,
    }

    pub struct DreamEngine {
        recent: VecDeque<String>,
        max_recent: usize,
    }

    impl DreamEngine {
        pub fn new(max_recent: usize) -> Self { Self { recent: VecDeque::new(), max_recent } }
        pub fn observe(&mut self, text: impl Into<String>) {
            let text = text.into();
            if !text.trim().is_empty() { self.recent.push_back(text); }
            while self.recent.len() > self.max_recent { self.recent.pop_front(); }
        }
        pub fn dream_once(&self) -> DreamResult {
            let mut words: HashMap<String, usize> = HashMap::new();
            for item in &self.recent {
                for raw in item.split_whitespace() {
                    let w = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-').to_lowercase();
                    if w.len() >= 3 { *words.entry(w).or_insert(0) += 1; }
                }
            }
            let mut pairs: Vec<_> = words.into_iter().collect();
            pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let concepts = pairs.into_iter().take(12).map(|(w, _)| w).collect::<Vec<_>>();
            let synthetic_memory = if concepts.is_empty() {
                "dream: no stable concepts yet".to_string()
            } else {
                format!("dream: consolidated concepts => {}", concepts.join(" | "))
            };
            let score = (concepts.len() as f32 / 12.0).min(1.0);
            DreamResult { concepts, synthetic_memory, score }
        }
    }

    #[derive(Debug, Clone)]
    pub struct MeditationReport {
        pub scanned_files: usize,
        pub compacted_files: usize,
        pub removed_temp_files: usize,
        pub entropy_score: f32,
    }

    pub struct MeditationEngine;

    impl MeditationEngine {
        pub fn meditate(config: &ArchiveRuntimeConfig) -> std::io::Result<MeditationReport> {
            fs::create_dir_all(&config.dna_dir)?;
            let mut scanned = 0usize;
            let mut compacted = 0usize;
            let mut removed = 0usize;
            let mut total_bytes = 0u64;
            for entry in fs::read_dir(&config.dna_dir)? {
                let entry = entry?;
                let p = entry.path();
                if !p.is_file() { continue; }
                scanned += 1;
                let meta = fs::metadata(&p)?;
                total_bytes = total_bytes.saturating_add(meta.len());
                if p.extension().and_then(|e| e.to_str()).map(|e| e == "tmp" || e == "lock").unwrap_or(false) {
                    let _ = fs::remove_file(&p);
                    removed += 1;
                    continue;
                }
                if meta.len() == 0 { continue; }
                if meta.len() <= config.max_file_bytes {
                    let mut data = Vec::new();
                    File::open(&p)?.read_to_end(&mut data)?;
                    let before = data.len();
                    while data.last() == Some(&0) { data.pop(); }
                    if data.len() != before {
                        fs::File::create(&p)?.write_all(&data)?;
                        compacted += 1;
                    }
                }
            }
            let entropy_score = if scanned == 0 { 0.0 } else { ((total_bytes as f32 + 1.0).ln() / (scanned as f32 + 1.0)).min(100.0) };
            Ok(MeditationReport { scanned_files: scanned, compacted_files: compacted, removed_temp_files: removed, entropy_score })
        }
    }

    #[derive(Debug, Clone)]
    pub struct SandboxResult {
        pub success: bool,
        pub status_code: Option<i32>,
        pub stdout: String,
        pub stderr: String,
    }

    pub struct ProcessSandbox {
        root: PathBuf,
        allow_external_commands: bool,
    }

    impl ProcessSandbox {
        pub fn new(config: &ArchiveRuntimeConfig) -> std::io::Result<Self> {
            fs::create_dir_all(&config.sandbox_dir)?;
            Ok(Self { root: config.sandbox_dir.clone(), allow_external_commands: config.allow_external_commands })
        }
        fn safe_path(&self, relative: &str) -> std::io::Result<PathBuf> {
            let p = self.root.join(relative);
            let canon_root = fs::canonicalize(&self.root).unwrap_or(self.root.clone());
            let parent = p.parent().unwrap_or(&self.root);
            fs::create_dir_all(parent)?;
            let canon_parent = fs::canonicalize(parent).unwrap_or(parent.to_path_buf());
            if !canon_parent.starts_with(&canon_root) {
                return Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "path escapes sandbox"));
            }
            Ok(p)
        }
        pub fn write_file(&self, relative: &str, content: &[u8]) -> std::io::Result<PathBuf> {
            let p = self.safe_path(relative)?;
            fs::File::create(&p)?.write_all(content)?;
            Ok(p)
        }
        pub fn run(&self, program: &str, args: &[String], timeout_secs: u64) -> std::io::Result<SandboxResult> {
            if !self.allow_external_commands {
                return Ok(SandboxResult { success: false, status_code: None, stdout: String::new(), stderr: "external commands disabled".into() });
            }
            let mut cmd = Command::new(program);
            cmd.args(args).current_dir(&self.root).stdout(Stdio::piped()).stderr(Stdio::piped());
            let child = cmd.spawn()?;
            let start = SystemTime::now();
            let output = loop {
                if start.elapsed().map(|d| d.as_secs() > timeout_secs).unwrap_or(false) {
                    return Ok(SandboxResult { success: false, status_code: None, stdout: String::new(), stderr: "sandbox timeout".into() });
                }
                match child.id() { _ => break child.wait_with_output()? }
            };
            Ok(SandboxResult {
                success: output.status.success(),
                status_code: output.status.code(),
                stdout: String::from_utf8_lossy(&output.stdout).to_string(),
                stderr: String::from_utf8_lossy(&output.stderr).to_string(),
            })
        }
    }

    #[derive(Debug, Clone)]
    pub struct WasmSandboxPlan {
        pub enabled: bool,
        pub module_path: PathBuf,
        pub fuel_limit: u64,
        pub memory_pages: u32,
    }

    impl WasmSandboxPlan {
        pub fn default_for(config: &ArchiveRuntimeConfig) -> Self {
            Self { enabled: true, module_path: config.sandbox_dir.join("plugin.wasm"), fuel_limit: 5_000_000, memory_pages: 16 }
        }
        pub fn describe(&self) -> String {
            format!("wasm enabled={} module={:?} fuel={} memory_pages={}", self.enabled, self.module_path, self.fuel_limit, self.memory_pages)
        }
    }

    #[derive(Debug, Clone)]
    pub struct EvolutionPatch {
        pub target: PathBuf,
        pub before_hash: u64,
        pub after_hash: u64,
        pub summary: String,
    }

    pub struct SelfEvolutionEngine;

    impl SelfEvolutionEngine {
        pub fn hash_bytes(data: &[u8]) -> u64 {
            let mut h = 1469598103934665603u64;
            for b in data { h ^= *b as u64; h = h.wrapping_mul(1099511628211); }
            h
        }
        pub fn propose_append_patch(target: impl AsRef<Path>, module_code: &str) -> std::io::Result<EvolutionPatch> {
            let target = target.as_ref().to_path_buf();
            let before = fs::read(&target).unwrap_or_default();
            let before_hash = Self::hash_bytes(&before);
            let mut new_content = before.clone();
            new_content.extend_from_slice(b"\n\n");
            new_content.extend_from_slice(module_code.as_bytes());
            let after_hash = Self::hash_bytes(&new_content);
            Ok(EvolutionPatch { target, before_hash, after_hash, summary: "append-only safe patch proposal".into() })
        }
        pub fn apply_patch_with_backup(patch: &EvolutionPatch, new_content: &[u8]) -> std::io::Result<PathBuf> {
            let backup = patch.target.with_extension(format!("bak_{}", patch.before_hash));
            if patch.target.exists() { fs::copy(&patch.target, &backup)?; }
            OpenOptions::new().create(true).truncate(true).write(true).open(&patch.target)?.write_all(new_content)?;
            Ok(backup)
        }
    }

    #[derive(Debug, Clone, Copy)]
    pub enum EmotionState { Calm, Focused, Stressed, Curious, Unknown }

    pub struct EmotionRuntime;

    impl EmotionRuntime {
        pub fn classify(text: &str) -> EmotionState {
            let t = text.to_lowercase();
            if ["error", "خطا", "خراب", "ناراحت", "عصبانی"].iter().any(|w| t.contains(w)) { EmotionState::Stressed }
            else if ["چطور", "چرا", "how", "why", "?"].iter().any(|w| t.contains(w)) { EmotionState::Curious }
            else if ["تمرکز", "focus", "build", "compile"].iter().any(|w| t.contains(w)) { EmotionState::Focused }
            else if t.trim().is_empty() { EmotionState::Unknown }
            else { EmotionState::Calm }
        }
        pub fn prompt_prefix(state: EmotionState) -> &'static str {
            match state {
                EmotionState::Calm => "[CALM]",
                EmotionState::Focused => "[FOCUS]",
                EmotionState::Stressed => "[STABILIZE]",
                EmotionState::Curious => "[EXPLORE]",
                EmotionState::Unknown => "[NEUTRAL]",
            }
        }
    }

    pub struct ArchiveDaemon {
        pub config: ArchiveRuntimeConfig,
        pub dream: Arc<Mutex<DreamEngine>>,
        pub journal: Arc<Mutex<ArchiveJournal>>,
        running: Arc<Mutex<bool>>,
    }

    impl ArchiveDaemon {
        pub fn new(config: ArchiveRuntimeConfig) -> Self {
            Self { config, dream: Arc::new(Mutex::new(DreamEngine::new(256))), journal: Arc::new(Mutex::new(ArchiveJournal::new(2048))), running: Arc::new(Mutex::new(false)) }
        }
        pub fn start(&self) {
            if let Ok(mut r) = self.running.lock() { *r = true; }
            let running_a = self.running.clone();
            let dream = self.dream.clone();
            let journal = self.journal.clone();
            let dream_interval = self.config.dream_interval_secs.max(10);
            thread::spawn(move || loop {
                thread::sleep(Duration::from_secs(dream_interval));
                if !*running_a.lock().unwrap_or_else(|e| e.into_inner()) { break; }
                let result = dream.lock().unwrap_or_else(|e| e.into_inner()).dream_once();
                journal.lock().unwrap_or_else(|e| e.into_inner()).push("dream", result.synthetic_memory);
            });
            let running_b = self.running.clone();
            let journal_b = self.journal.clone();
            let config_b = self.config.clone();
            let meditation_interval = self.config.meditation_interval_secs.max(10);
            thread::spawn(move || loop {
                thread::sleep(Duration::from_secs(meditation_interval));
                if !*running_b.lock().unwrap_or_else(|e| e.into_inner()) { break; }
                match MeditationEngine::meditate(&config_b) {
                    Ok(r) => journal_b.lock().unwrap_or_else(|e| e.into_inner()).push("meditation", format!("scanned={} compacted={} removed={} entropy={:.3}", r.scanned_files, r.compacted_files, r.removed_temp_files, r.entropy_score)),
                    Err(e) => journal_b.lock().unwrap_or_else(|e| e.into_inner()).push("meditation_error", e.to_string()),
                }
            });
        }
        pub fn stop(&self) { if let Ok(mut r) = self.running.lock() { *r = false; } }
        pub fn observe(&self, text: impl Into<String>) {
            let text = text.into();
            self.dream.lock().unwrap_or_else(|e| e.into_inner()).observe(text.clone());
            let state = EmotionRuntime::classify(&text);
            self.journal.lock().unwrap_or_else(|e| e.into_inner()).push("observe", format!("{} {}", EmotionRuntime::prompt_prefix(state), text));
        }
        pub fn status(&self) -> String {
            let journal = self.journal.lock().unwrap_or_else(|e| e.into_inner());
            format!("ArchiveDaemon root={:?}\n{}", self.config.root, journal.export_text())
        }
    }

    pub fn archive_v6_capabilities() -> Vec<&'static str> {
        vec![
            "dream_engine: executable concept consolidation",
            "meditation_engine: dna temp cleanup + zero-tail compaction",
            "process_sandbox: path-restricted file IO + optional command execution",
            "wasm_sandbox_plan: wasmtime-ready configuration contract",
            "self_evolution: safe append-only patch proposal + backup",
            "emotion_runtime: lightweight state classification",
            "archive_daemon: background dream/meditation loops",
        ]
    }
}
