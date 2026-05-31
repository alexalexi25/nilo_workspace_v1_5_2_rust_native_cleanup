pub mod nilo_module64_infinite_autonomous_teacher_transfer {
    use anyhow::{anyhow, Result};
    use serde::{Deserialize, Serialize};
    use std::collections::{BTreeSet, HashSet, VecDeque};
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum BrainBackend { Ollama, Phi4LocalScript, FluxLocalScript, ShellTemplate }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct BrainEndpoint { pub name: String, pub backend: BrainBackend, pub command: Option<String>, pub capability: String, pub enabled: bool }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TopicItem { pub id: u64, pub source_brain: String, pub topic: String, pub priority: f32, pub depth: u32, pub created_unix: u64 }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TeacherExchange { pub id: u64, pub cycle: u64, pub brain: String, pub backend: BrainBackend, pub topic: String, pub prompt_kind: String, pub prompt: String, pub response: String, pub ok: bool, pub seconds: f32, pub created_unix: u64 }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct WaveDelta { pub id: u64, pub cycle: u64, pub source: String, pub topic: String, pub dims: usize, pub energy: f32, pub stability: f32, pub samples: Vec<f32>, pub created_unix: u64 }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct NiloModule64Snapshot { pub created_unix: u64, pub cycle: u64, pub brains: Vec<BrainEndpoint>, pub queued_topics: usize, pub unique_topics_seen: usize, pub exchanges: u64, pub waves: u64, pub last_topic: Option<String>, pub mode: String }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TensorBrainBootstrapRecord {
        pub id: u64,
        pub source_file: String,
        pub source_model: String,
        pub tensor_name: String,
        pub dtype: String,
        pub shape: String,
        pub dims: usize,
        pub energy: f32,
        pub stability: f32,
        pub samples: Vec<f32>,
        pub raw_summary: String,
        pub created_unix: u64,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TensorBrainBootstrapStatus {
        pub created_unix: u64,
        pub model_root: String,
        pub brain_root: String,
        pub dna_root: String,
        pub tensor_wave_files: usize,
        pub tensor_records_imported: usize,
        pub skipped_records: usize,
        pub mode: String,
    }

    pub struct InfiniteTeacherTransfer {
        pub model_root: PathBuf,
        pub brain_root: PathBuf,
        pub brains: Vec<BrainEndpoint>,
        pub topic_queue: VecDeque<TopicItem>,
        pub seen_topics: BTreeSet<String>,
        pub cycle: u64,
        pub exchanges: u64,
        pub waves: u64,
        pub topics_per_brain: usize,
        pub max_topic_chars: usize,
        pub sleep_secs: u64,
    }

    impl InfiniteTeacherTransfer {
        pub fn from_env(model_root: &Path) -> Result<Self> {
            let brain_root = std::env::var("NILO_V1_BRAIN_ROOT").map(PathBuf::from).unwrap_or_else(|_| model_root.join("nilo_wave_brain/autonomous_brain_v1"));
            fs::create_dir_all(&brain_root)?;
            initialize_observability_files(&brain_root)?;
            bootstrap_tensor_wave_brain(model_root, &brain_root)?;
            let brains = discover_brain_endpoints(model_root);
            let mut s = Self {
                model_root: model_root.to_path_buf(), brain_root, brains,
                topic_queue: VecDeque::new(), seen_topics: BTreeSet::new(),
                cycle: 0, exchanges: 0, waves: 0,
                topics_per_brain: env_usize("NILO_V1_TOPICS_PER_BRAIN", 8).max(1),
                max_topic_chars: env_usize("NILO_V1_MAX_TOPIC_CHARS", 280).max(60),
                sleep_secs: env_u64("NILO_V1_SLEEP_SECS", 0),
            };
            s.load_previous_state().ok();
            Ok(s)
        }

        pub fn run_forever(&mut self) -> Result<()> {
            self.write_event("v1_start", &format!("brains={} brain_root={:?}", self.brains.len(), self.brain_root))?;
            if self.brains.is_empty() { self.write_event("v1_no_brains", "No teacher endpoint found. Start Ollama or provide NILO_EXTRA_TEACHER_CMD.")?; }

            if env_bool_false_allowed("NILO_V1_SEQUENTIAL_TEACHER", false) {
                return self.run_sequential_brain_drain();
            }

            self.bootstrap_self_inventory()?;
            let max_cycles = env_u64("NILO_V1_MAX_CYCLES", 0);
            loop {
                self.cycle += 1;
                self.rescan_brains_if_needed();
                if self.topic_queue.is_empty() { self.bootstrap_self_inventory()?; }
                self.run_one_cycle()?;
                self.save_snapshot()?;
                if max_cycles > 0 && self.cycle >= max_cycles { break; }
                if self.sleep_secs > 0 { std::thread::sleep(Duration::from_secs(self.sleep_secs)); }
            }
            Ok(())
        }

        fn run_sequential_brain_drain(&mut self) -> Result<()> {
            let global_max_cycles = env_u64("NILO_V1_MAX_CYCLES", 0);
            let max_rounds_per_brain = env_u64("NILO_V1_MAX_ROUNDS_PER_BRAIN", 0);
            let max_exchanges_per_brain = env_u64("NILO_V1_MAX_EXCHANGES_PER_BRAIN", 0);
            let mut brain_index = env_usize("NILO_V1_START_BRAIN", 0);

            loop {
                self.rescan_brains_if_needed();
                let enabled: Vec<BrainEndpoint> = self.brains.iter().filter(|b| b.enabled).cloned().collect();
                if enabled.is_empty() { self.write_event("v1_no_enabled_brains", "No enabled brain endpoints found.")?; break; }
                if brain_index >= enabled.len() { brain_index = 0; }
                let brain = enabled[brain_index].clone();

                self.topic_queue.clear();
                self.write_event("v1_brain_begin", &format!("index={} brain={} backend={:?}", brain_index, brain.name, brain.backend))?;
                self.bootstrap_single_brain(&brain)?;

                let starting_exchanges = self.exchanges;
                let mut local_round: u64 = 0;
                let mut closure_attempts: u64 = 0;

                loop {
                    self.cycle += 1;
                    local_round += 1;
                    if self.topic_queue.is_empty() {
                        closure_attempts += 1;
                        let complete = self.ask_brain_completion_check(&brain, closure_attempts)?;
                        if complete {
                            self.write_event("v1_brain_complete", &format!("brain={} rounds={} exchanges={}", brain.name, local_round, self.exchanges.saturating_sub(starting_exchanges)))?;
                            append_jsonl(self.brain_root.join("completed_brains.jsonl"), &serde_json::json!({"ts": now_unix(), "brain": brain.name, "backend": format!("{:?}", brain.backend), "rounds": local_round, "exchanges": self.exchanges.saturating_sub(starting_exchanges), "cycle": self.cycle}))?;
                            break;
                        }
                        if closure_attempts >= env_u64("NILO_V1_MAX_EMPTY_CLOSURE_ATTEMPTS", 3).max(1) {
                            self.write_event("v1_brain_idle_complete", &format!("brain={} exhausted local topic queue after closure attempts", brain.name))?;
                            break;
                        }
                    } else {
                        closure_attempts = 0;
                        self.run_one_cycle_for_single_brain(&brain)?;
                    }

                    self.save_snapshot()?;
                    if global_max_cycles > 0 && self.cycle >= global_max_cycles { return Ok(()); }
                    if max_rounds_per_brain > 0 && local_round >= max_rounds_per_brain { self.write_event("v1_brain_budget_rounds", &format!("brain={} rounds={}", brain.name, local_round))?; break; }
                    if max_exchanges_per_brain > 0 && self.exchanges.saturating_sub(starting_exchanges) >= max_exchanges_per_brain { self.write_event("v1_brain_budget_exchanges", &format!("brain={} exchanges={}", brain.name, self.exchanges.saturating_sub(starting_exchanges)))?; break; }
                    if self.sleep_secs > 0 { std::thread::sleep(Duration::from_secs(self.sleep_secs)); }
                }
                brain_index += 1;
                if env_bool("NILO_V1_STOP_AFTER_ONE_FULL_PASS") && brain_index >= enabled.len() { break; }
            }
            Ok(())
        }


        fn bootstrap_self_inventory(&mut self) -> Result<()> {
            let brains = self.brains.clone();
            for brain in brains.iter().filter(|b| b.enabled) { self.bootstrap_single_brain(brain)?; }
            if self.topic_queue.is_empty() {
                self.enqueue_topic("nilo-bootstrap", "از مهم‌ترین چیزی که یک مغز معلم فکر می‌کند باید به نیلو منتقل شود شروع کن؛ موضوع را خودت از پاسخ‌های قبلی بساز.", 0.5, 0)?;
            }
            Ok(())
        }

        fn bootstrap_single_brain(&mut self, brain: &BrainEndpoint) -> Result<()> {
            let prompt = self_inventory_prompt(brain);
            let response = self.ask_brain(brain, "self_inventory", "self-inventory", &prompt)?;
            self.extract_topics_from_response(&brain.name, &response.response, 0)?;
            self.save_exchange(&response)?;
            self.save_text_wave("self_inventory", &brain.name, &response.prompt, &response.response)?;
            if self.topic_queue.is_empty() {
                self.enqueue_topic(&brain.name, "خودت از عمیق‌ترین توانایی‌ها، دانش‌ها، کدها، خطاها، تحلیل‌ها و موضوعاتی که باید کامل به نیلو منتقل شوند شروع کن.", 0.9, 0)?;
            }
            Ok(())
        }


        fn run_one_cycle(&mut self) -> Result<()> {
            let topic = match self.topic_queue.pop_front() { Some(t) => t, None => return Ok(()) };
            self.write_event("module64_cycle_topic", &format!("cycle={} topic={}", self.cycle, topic.topic))?;
            let mut responses = Vec::new();
            let brains = self.brains.clone();
            for brain in brains.iter().filter(|b| b.enabled) {
                let prompt = analysis_prompt(&topic.topic, brain, self.cycle);
                let ex = self.ask_brain(brain, "analysis", &topic.topic, &prompt)?;
                self.save_exchange(&ex)?;
                self.save_text_wave("teacher_analysis", &brain.name, &topic.topic, &ex.response)?;
                self.extract_topics_from_response(&brain.name, &ex.response, topic.depth + 1)?;
                responses.push(ex);
            }
            if !responses.is_empty() {
                let consensus_prompt = build_consensus_prompt(&topic.topic, &responses);
                if let Some(judge) = self.pick_judge_brain() {
                    let ex = self.ask_brain(&judge, "consensus", &topic.topic, &consensus_prompt)?;
                    self.save_exchange(&ex)?;
                    self.save_text_wave("teacher_consensus", &judge.name, &topic.topic, &ex.response)?;
                    self.extract_topics_from_response(&judge.name, &ex.response, topic.depth + 1)?;
                } else {
                    let merged = responses.iter().map(|e| format!("{}: {}", e.brain, e.response)).collect::<Vec<_>>().join("\n---\n");
                    self.save_text_wave("local_consensus", "nilo", &topic.topic, &merged)?;
                }
            }
            self.run_visual_flux_if_available(&topic.topic)?;
            self.meditation_step(&topic.topic)?;
            Ok(())
        }



        fn run_one_cycle_for_single_brain(&mut self, brain: &BrainEndpoint) -> Result<()> {
            let topic = match self.topic_queue.pop_front() { Some(t) => t, None => return Ok(()) };
            self.write_event("v1_single_brain_topic", &format!("cycle={} brain={} topic={}", self.cycle, brain.name, topic.topic))?;
            let prompt = sequential_analysis_prompt(&topic.topic, brain, self.cycle, topic.depth);
            let ex = self.ask_brain(brain, "sequential_analysis", &topic.topic, &prompt)?;
            self.save_exchange(&ex)?;
            self.save_text_wave("sequential_teacher_analysis", &brain.name, &topic.topic, &ex.response)?;
            self.extract_topics_from_response(&brain.name, &ex.response, topic.depth + 1)?;
            if matches!(brain.backend, BrainBackend::FluxLocalScript) || self.cycle % env_u64("NILO_V1_FLUX_EVERY", 8).max(1) == 0 { self.run_visual_flux_if_available(&topic.topic)?; }
            if self.cycle % env_u64("NILO_V1_MEDITATE_EVERY", 5).max(1) == 0 { self.single_brain_meditation_step(brain, &topic.topic)?; }
            Ok(())
        }

        fn ask_brain_completion_check(&mut self, brain: &BrainEndpoint, attempt: u64) -> Result<bool> {
            let prompt = completion_check_prompt(brain, attempt);
            let ex = self.ask_brain(brain, "completion_check", "brain-completion-check", &prompt)?;
            let complete = ex.response.contains("NILO_COMPLETE") || ex.response.contains("نیلو_کامل") || ex.response.to_lowercase().contains("complete");
            self.save_exchange(&ex)?;
            self.save_text_wave("completion_check", &brain.name, "brain-completion-check", &ex.response)?;
            if !complete { self.extract_topics_from_response(&brain.name, &ex.response, 0)?; }
            Ok(complete)
        }

        fn single_brain_meditation_step(&mut self, brain: &BrainEndpoint, topic: &str) -> Result<()> {
            let prompt = format!("نیلو فعلاً فقط با همین مغز کار می‌کند و هنوز سراغ مغز بعدی نمی‌رود. از موضوع زیر فکر تازه، کد/آزمایش، خطاهای احتمالی، و سؤال‌های بعدی مخصوص همین مغز را بساز. اگر چیزی نمانده، دقیقاً NILO_COMPLETE بنویس.\nمغز: {}\nموضوع: {}", brain.name, topic);
            let ex = self.ask_brain(brain, "single_brain_meditation", topic, &prompt)?;
            self.save_exchange(&ex)?;
            self.save_text_wave("single_brain_meditation", &brain.name, topic, &ex.response)?;
            if !ex.response.contains("NILO_COMPLETE") { self.extract_topics_from_response(&brain.name, &ex.response, 1)?; }
            Ok(())
        }
        fn ask_brain(&mut self, brain: &BrainEndpoint, prompt_kind: &str, topic: &str, prompt: &str) -> Result<TeacherExchange> {
            let started = std::time::Instant::now();
            let out = match brain.backend {
                BrainBackend::Ollama => run_ollama(&brain.name, prompt),
                BrainBackend::Phi4LocalScript => run_phi4_script(brain.command.as_deref(), prompt),
                BrainBackend::FluxLocalScript => run_flux_script(brain.command.as_deref(), prompt),
                BrainBackend::ShellTemplate => run_shell_template(brain.command.as_deref().unwrap_or_default(), prompt),
            };
            let (ok, response) = match out { Ok(t) => (true, t), Err(e) => (false, format!("ERROR: {}", e)) };
            self.exchanges += 1;
            Ok(TeacherExchange { id: now_unix().saturating_mul(1_000_000).saturating_add(self.exchanges), cycle: self.cycle, brain: brain.name.clone(), backend: brain.backend.clone(), topic: topic.to_string(), prompt_kind: prompt_kind.to_string(), prompt: prompt.to_string(), response, ok, seconds: started.elapsed().as_secs_f32(), created_unix: now_unix() })
        }

        fn pick_judge_brain(&self) -> Option<BrainEndpoint> { self.brains.iter().find(|b| b.enabled && !matches!(b.backend, BrainBackend::FluxLocalScript)).cloned() }

        fn extract_topics_from_response(&mut self, source: &str, response: &str, depth: u32) -> Result<()> {
            let mut candidates = Vec::new();
            for line in response.lines() {
                let clean = clean_topic_line(line);
                if clean.len() >= 8 && clean.len() <= self.max_topic_chars { candidates.push(clean); }
            }
            if candidates.is_empty() {
                for sent in response.split(['.', '؟', '?', '!', '\n']) {
                    let clean = clean_topic_line(sent);
                    if clean.len() >= 18 && clean.len() <= self.max_topic_chars { candidates.push(clean); }
                    if candidates.len() >= self.topics_per_brain { break; }
                }
            }
            for c in candidates.into_iter().take(self.topics_per_brain) { self.enqueue_topic(source, &c, 0.7, depth)?; }
            Ok(())
        }

        fn enqueue_topic(&mut self, source: &str, topic: &str, priority: f32, depth: u32) -> Result<()> {
            let key = normalize_key(topic);
            if key.is_empty() || self.seen_topics.contains(&key) { return Ok(()); }
            self.seen_topics.insert(key);
            let item = TopicItem { id: now_unix().saturating_mul(1_000_000).saturating_add(self.seen_topics.len() as u64), source_brain: source.to_string(), topic: topic.chars().take(self.max_topic_chars).collect(), priority, depth, created_unix: now_unix() };
            append_jsonl(self.brain_root.join("topic_queue.jsonl"), &item)?;
            self.topic_queue.push_back(item);
            Ok(())
        }

        fn save_exchange(&self, ex: &TeacherExchange) -> Result<()> {
            append_jsonl(self.brain_root.join("teacher_dialogue.jsonl"), ex)?;
            append_text_log(&self.brain_root, "teacher.log", &format!("[{}] brain={} kind={} ok={} seconds={:.2} topic={} response_chars={}", ex.created_unix, ex.brain, ex.prompt_kind, ex.ok, ex.seconds, truncate(&ex.topic, 180), ex.response.chars().count()))?;
            append_text_log(&self.brain_root, "dialogue.log", &format!("\n===== {} | {} | {} =====\nPROMPT:\n{}\n\nRESPONSE:\n{}\n", ex.created_unix, ex.brain, ex.prompt_kind, truncate(&ex.prompt, 4000), truncate(&ex.response, env_usize("NILO_V1_LOG_RESPONSE_CHARS", 12000))))?;
            Ok(())
        }

        fn save_text_wave(&mut self, source: &str, brain: &str, topic: &str, text: &str) -> Result<()> {
            let merged = format!("source={} brain={} topic={}\n{}", source, brain, topic, text);
            let samples = text_to_wave(&merged, 512);
            let delta = WaveDelta { id: now_unix().saturating_mul(1_000_000).saturating_add(self.waves + 1), cycle: self.cycle, source: source.to_string(), topic: topic.to_string(), dims: samples.len(), energy: wave_energy(&samples), stability: estimate_stability(&samples), samples, created_unix: now_unix() };
            self.waves += 1;
            append_jsonl(self.brain_root.join("wave_deltas.jsonl"), &delta)?;
            append_jsonl(self.brain_root.join("knowledge_deltas.jsonl"), &serde_json::json!({"ts": now_unix(), "cycle": self.cycle, "source": source, "brain": brain, "topic": topic, "text": text}))?;
            append_text_log(&self.brain_root, "waves.log", &format!("[{}] source={} brain={} cycle={} dims={} energy={:.6} stability={:.6} topic={}", now_unix(), source, brain, self.cycle, delta.dims, delta.energy, delta.stability, truncate(topic, 220)))?;
            Ok(())
        }

        fn run_visual_flux_if_available(&mut self, topic: &str) -> Result<()> {
            if self.cycle % env_u64("NILO_V1_FLUX_EVERY", 8).max(1) != 0 { return Ok(()); }
            if let Some(flux) = self.brains.iter().find(|b| b.enabled && matches!(b.backend, BrainBackend::FluxLocalScript)).cloned() {
                let prompt = format!("visualize this idea as a symbolic wave-brain research diagram: {}", topic);
                let ex = self.ask_brain(&flux, "visual_flux", topic, &prompt)?;
                self.save_exchange(&ex)?;
                self.save_text_wave("visual_flux", &flux.name, topic, &ex.response)?;
            }
            Ok(())
        }

        fn meditation_step(&mut self, topic: &str) -> Result<()> {
            if self.cycle % env_u64("NILO_V1_MEDITATE_EVERY", 5).max(1) != 0 { return Ok(()); }
            let prompt = format!("نیلو در حالت خواب/مدیتیشن است. از موضوع زیر یک فکر تازه، یک آزمایش، یک سؤال بعدی، و یک خطر خطا بساز. خروجی را کوتاه اما عمیق بده.\nموضوع: {}", topic);
            if let Some(judge) = self.pick_judge_brain() {
                let ex = self.ask_brain(&judge, "meditation", topic, &prompt)?;
                self.save_exchange(&ex)?;
                self.save_text_wave("meditation", &judge.name, topic, &ex.response)?;
                self.extract_topics_from_response(&judge.name, &ex.response, 1)?;
            }
            Ok(())
        }

        fn rescan_brains_if_needed(&mut self) {
            let every = env_u64("NILO_V1_RESCAN_EVERY", 10).max(1);
            if self.cycle % every != 0 { return; }
            let fresh = discover_brain_endpoints(&self.model_root);
            let old: BTreeSet<_> = self.brains.iter().map(|b| b.name.clone()).collect();
            for b in &fresh { if !old.contains(&b.name) { let _ = self.write_event("module64_new_brain", &format!("{} {:?}", b.name, b.backend)); } }
            self.brains = fresh;
        }

        fn save_snapshot(&self) -> Result<()> {
            let snap = NiloModule64Snapshot { created_unix: now_unix(), cycle: self.cycle, brains: self.brains.clone(), queued_topics: self.topic_queue.len(), unique_topics_seen: self.seen_topics.len(), exchanges: self.exchanges, waves: self.waves, last_topic: self.topic_queue.front().map(|t| t.topic.clone()), mode: "infinite_dynamic_teacher_transfer".into() };
            fs::write(self.brain_root.join("snapshot.json"), serde_json::to_string_pretty(&snap)?)?;
            append_jsonl(self.brain_root.join("snapshots.jsonl"), &snap)?;
            Ok(())
        }

        fn load_previous_state(&mut self) -> Result<()> {
            let snap_path = self.brain_root.join("snapshot.json");
            if snap_path.exists() {
                let txt = fs::read_to_string(&snap_path)?;
                if let Ok(snap) = serde_json::from_str::<NiloModule64Snapshot>(&txt) { self.cycle = snap.cycle; self.exchanges = snap.exchanges; self.waves = snap.waves; }
            }
            Ok(())
        }
        fn write_event(&self, event: &str, message: &str) -> Result<()> {
            let ts = now_unix();
            append_jsonl(self.brain_root.join("autonomous_events.jsonl"), &serde_json::json!({"ts": ts, "event": event, "message": message}))?;
            append_text_log(&self.brain_root, "events.log", &format!("[{}] {}: {}", ts, event, message))?;
            Ok(())
        }
    }

    pub fn run_if_enabled(model_root: &Path) -> Result<bool> {
        if env_bool("NILO_DISABLE_AUTONOMOUS") || env_bool("NILO_DISABLE_TEACHER_LOOP") { return Ok(false); }
        let mut runner = InfiniteTeacherTransfer::from_env(model_root)?;
        let sequential = env_bool_false_allowed("NILO_V1_SEQUENTIAL_TEACHER", false);
        println!("[NILO-v1] Autonomous teacher transfer enabled. Mode: {}. Set NILO_DISABLE_AUTONOMOUS=1 to disable.", if sequential { "sequential-one-by-one" } else { "all-teachers-consensus" });
        println!("[NILO-v1] Brain root: {:?}", runner.brain_root);
        println!("[NILO-v1] Teachers: {}", runner.brains.len());
        for b in &runner.brains { println!("[NILO-v1] - {} {:?} enabled={}", b.name, b.backend, b.enabled); }
        if env_bool_false_allowed("NILO_V1_PRELOAD_OLLAMA", true) { preload_ollama_teachers(&runner.brains); }
        runner.run_forever()?;
        Ok(true)
    }

    fn preload_ollama_teachers(brains: &[BrainEndpoint]) {
        let keep_alive = std::env::var("OLLAMA_KEEP_ALIVE").unwrap_or_else(|_| "-1".to_string());
        let timeout_secs = env_u64("NILO_V1_OLLAMA_PRELOAD_TIMEOUT", 180).max(15);
        for b in brains.iter().filter(|b| b.enabled && matches!(b.backend, BrainBackend::Ollama)) {
            let prompt = "NILO_PRELOAD_HEALTHCHECK: respond with OK only.";
            let mut cmd = if command_exists("timeout") {
                let mut c = Command::new("timeout");
                c.arg(timeout_secs.to_string()).arg("ollama").arg("run").arg(&b.name).arg(prompt);
                c
            } else {
                let mut c = Command::new("ollama");
                c.arg("run").arg(&b.name).arg(prompt);
                c
            };
            cmd.env("OLLAMA_KEEP_ALIVE", &keep_alive).stdout(Stdio::null()).stderr(Stdio::piped());
            match cmd.output() {
                Ok(out) if out.status.success() => eprintln!("[NILO-v1] Ollama teacher preloaded: {}", b.name),
                Ok(out) => eprintln!("[NILO-v1] Ollama preload failed for {}: {}", b.name, String::from_utf8_lossy(&out.stderr).trim()),
                Err(e) => eprintln!("[NILO-v1] Ollama preload error for {}: {}", b.name, e),
            }
        }
    }

    fn discover_brain_endpoints(model_root: &Path) -> Vec<BrainEndpoint> {
        let mut out = Vec::new();
        if command_exists("ollama") { if let Ok(models) = ollama_models() { for m in models { out.push(BrainEndpoint { name: m, backend: BrainBackend::Ollama, command: None, capability: "text-teacher".into(), enabled: true }); } } }
        let project_root = model_root.parent().unwrap_or_else(|| Path::new("/root/project"));
        let phi4_script = project_root.join("nilo_backends/nilo_phi4_generate.rs");
        if phi4_script.exists() { out.push(BrainEndpoint { name: "phi4-transformers".into(), backend: BrainBackend::Phi4LocalScript, command: Some(format!("/opt/nilo-rust-native12/bin/nilo-rust-native.12 {}", shell_escape_path(&phi4_script))), capability: "text-teacher reasoning coding".into(), enabled: true }); }
        let flux_script = project_root.join("nilo_backends/nilo_flux_generate.rs");
        if flux_script.exists() { out.push(BrainEndpoint { name: "flux4b-visual".into(), backend: BrainBackend::FluxLocalScript, command: Some(format!("/opt/nilo-rust-native12/bin/nilo-rust-native.12 {}", shell_escape_path(&flux_script))), capability: "visual-teacher image-wave".into(), enabled: true }); }
        if let Ok(cmd) = std::env::var("NILO_EXTRA_TEACHER_CMD") { out.push(BrainEndpoint { name: "extra-shell-teacher".into(), backend: BrainBackend::ShellTemplate, command: Some(cmd), capability: "custom".into(), enabled: true }); }
        out
    }

    fn self_inventory_prompt(brain: &BrainEndpoint) -> String { format!("تو یک مغز معلم برای نیلو هستی. بدون لیست از پیش تعیین‌شده، خودت بگو چه دانش، تحلیل، کدنویسی، موضوعات، ضعف‌ها، خطرات خطا، و سؤال‌های بعدی باید از تو استخراج شود. هر خط یک موضوع یا سؤال مستقل باشد. نام مغز: {} قابلیت: {}", brain.name, brain.capability) }
    fn analysis_prompt(topic: &str, brain: &BrainEndpoint, cycle: u64) -> String { format!("چرخه {} نیلو. موضوع را عمیق تحلیل کن و دانش قابل انتقال به نیلو بده. سپس 5 تا 12 سؤال/موضوع بعدی که خودت ضروری می‌دانی پیشنهاد کن. اگر کد لازم است، کد یا شبه‌کد بده. اگر عدم‌قطعیت داری واضح بگو.\nمغز: {}\nموضوع: {}", cycle, brain.name, topic) }

    fn sequential_analysis_prompt(topic: &str, brain: &BrainEndpoint, cycle: u64, depth: u32) -> String { format!("چرخه ترتیبی {} نیلو. فعلاً فقط با مغز `{}` کار می‌کنیم و تا وقتی دانش، تحلیل، کد، موضوعات، ضعف‌ها و سؤال‌های ضروری تو کامل تخلیه نشود سراغ مغز بعدی نمی‌رویم.\n\nموضوع فعلی: {}\nعمق: {}\n\nوظیفه تو:\n1) دانش اصلی و جزئیات مهم را منتقل کن.\n2) اگر کد، الگوریتم، معماری، تست یا شبه‌کد لازم است بده.\n3) خطاها، ابهام‌ها و محدودیت‌ها را بگو.\n4) در پایان فقط موضوعات/سؤال‌های بعدی واقعاً لازم را خط‌به‌خط بده.\n5) اگر واقعاً هیچ چیز مهم دیگری از این مسیر نمانده، دقیقاً توکن NILO_COMPLETE را اضافه کن.\n", cycle, brain.name, topic, depth) }
    fn completion_check_prompt(brain: &BrainEndpoint, attempt: u64) -> String { format!("نیلو می‌خواهد بداند آیا از مغز `{}` در این مرحله همه دانش، تحلیل، کد، موضوعات، ضعف‌ها، تست‌ها، ایده‌های پژوهشی و سؤال‌های لازم را گرفته یا نه.\nاگر هنوز چیزی مانده، فقط فهرست موضوعات باقی‌مانده را خط‌به‌خط بده.\nاگر واقعاً چیزی نمانده، دقیقاً این را بنویس: NILO_COMPLETE\nتلاش بررسی: {}", brain.name, attempt) }
    fn build_consensus_prompt(topic: &str, responses: &[TeacherExchange]) -> String { let mut s = format!("نیلو باید بین جواب چند مغز اجماع بسازد. موضوع: {}\n", topic); for r in responses { s.push_str(&format!("\n--- {} ---\n{}\n", r.brain, truncate(&r.response, 6000))); } s.push_str("\nلطفاً: 1) نکات مشترک 2) اختلاف‌ها 3) نتیجه پایدار 4) چیزهایی که باید دوباره پرسیده شود 5) ایده پژوهشی بعدی را بده."); s }
    fn run_ollama(model: &str, prompt: &str) -> Result<String> {
        let keep_alive = std::env::var("OLLAMA_KEEP_ALIVE").unwrap_or_else(|_| "-1".to_string());
        let output = Command::new("ollama")
            .arg("run").arg(model).arg(prompt)
            .env("OLLAMA_KEEP_ALIVE", keep_alive)
            .stdout(Stdio::piped()).stderr(Stdio::piped()).output()?;
        if !output.status.success() { return Err(anyhow!("ollama failed: {}", String::from_utf8_lossy(&output.stderr))); }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    }
    fn run_phi4_script(command: Option<&str>, prompt: &str) -> Result<String> { let cmd = command.ok_or_else(|| anyhow!("phi4 command missing"))?; run_shell(&format!("{} {} 256", cmd, shell_escape(prompt))) }
    fn run_flux_script(command: Option<&str>, prompt: &str) -> Result<String> { let cmd = command.ok_or_else(|| anyhow!("flux command missing"))?; run_shell(&format!("{} {}", cmd, shell_escape(prompt))) }
    fn run_shell_template(command_line: &str, prompt: &str) -> Result<String> { let full = if command_line.contains("{prompt}") { command_line.replace("{prompt}", &shell_escape(prompt)) } else { format!("{} {}", command_line, shell_escape(prompt)) }; run_shell(&full) }
    fn run_shell(command_line: &str) -> Result<String> { let output = Command::new("sh").arg("-lc").arg(command_line).stdout(Stdio::piped()).stderr(Stdio::piped()).output()?; if !output.status.success() { return Err(anyhow!("shell backend failed: {}", String::from_utf8_lossy(&output.stderr))); } Ok(String::from_utf8_lossy(&output.stdout).trim().to_string()) }
    fn ollama_models() -> Result<Vec<String>> {
        let output = Command::new("ollama").arg("list").stdout(Stdio::piped()).stderr(Stdio::piped()).output()?;
        if !output.status.success() {
            return Err(anyhow!("ollama list failed: {}", String::from_utf8_lossy(&output.stderr)));
        }
        let txt = String::from_utf8_lossy(&output.stdout);
        let mut v = Vec::new();
        let mut seen = HashSet::new();
        for (i, line) in txt.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() { continue; }
            if i == 0 && line.to_ascii_lowercase().starts_with("name") { continue; }
            let name = line.split_whitespace().next().unwrap_or("").trim();
            if name.is_empty() || name.eq_ignore_ascii_case("name") { continue; }
            if seen.insert(name.to_string()) { v.push(name.to_string()); }
        }
        Ok(v)
    }
    fn clean_topic_line(line: &str) -> String { line.trim().trim_start_matches(|c: char| c == '-' || c == '*' || c == '•' || c.is_ascii_digit() || c == '.' || c == ')' || c == ':').trim().to_string() }
    fn normalize_key(s: &str) -> String { s.to_lowercase().split_whitespace().take(24).collect::<Vec<_>>().join(" ") }
    fn truncate(s: &str, n: usize) -> String { if s.chars().count() <= n { s.to_string() } else { s.chars().take(n).collect::<String>() } }
    fn now_unix() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
    fn bootstrap_tensor_wave_brain(model_root: &Path, brain_root: &Path) -> Result<()> {
        if env_bool("NILO_V1_DISABLE_TENSOR_BOOTSTRAP") { return Ok(()); }
        fs::create_dir_all(brain_root)?;
        initialize_dna_roots(model_root, brain_root)?;

        let status_path = brain_root.join("tensor_brain_bootstrap_status.json");
        let force = env_bool("NILO_V1_FORCE_REBUILD_TENSOR_BRAIN");
        if status_path.exists() && !force {
            append_text_log(brain_root, "events.log", "[v1] tensor brain bootstrap already exists; set NILO_V1_FORCE_REBUILD_TENSOR_BRAIN=1 to rebuild")?;
            return Ok(());
        }

        for name in [
            "initial_tensor_brain.jsonl",
            "tensor_wave_index.jsonl",
            "tensor_brain_waves.jsonl",
            "tensor_brain_knowledge.jsonl",
            "tensor_full_dna_index.jsonl",
            "tensor_full_dna_manifest.jsonl",
        ] {
            let p = brain_root.join(name);
            if force && p.exists() { let _ = fs::remove_file(&p); }
            if !p.exists() { fs::File::create(&p)?; }
        }

        for bin_name in ["tensor_full_dna.f32", "tensor_full_core.dna"] {
            let p = brain_root.join(bin_name);
            if force && p.exists() { let _ = fs::remove_file(&p); }
            if !p.exists() { let _ = fs::File::create(&p)?; }
        }

        let files = find_tensor_wave_record_files(model_root, env_usize("NILO_V1_MAX_TENSOR_WAVE_FILES", 10_000));
        let max_records = env_usize("NILO_V1_MAX_TENSOR_BOOTSTRAP_RECORDS", 0);
        let dims = env_usize("NILO_V1_TENSOR_WAVE_DIMS", 512).max(32);
        let mut imported = 0usize;
        let mut skipped = 0usize;

        append_text_log(brain_root, "events.log", &format!("[v1] tensor brain bootstrap starting files={} dims={} max_records={}", files.len(), dims, max_records))?;

        'outer: for file in &files {
            let txt = match fs::read_to_string(file) {
                Ok(t) => t,
                Err(e) => { skipped += 1; append_text_log(brain_root, "events.log", &format!("[v1] skip unreadable tensor wave file {:?}: {}", file, e))?; continue; }
            };
            for line in txt.lines() {
                let line = line.trim();
                if line.is_empty() { continue; }
                if max_records > 0 && imported >= max_records { break 'outer; }
                match build_tensor_bootstrap_record(model_root, file, line, imported as u64 + 1, dims) {
                    Ok(rec) => {
                        append_jsonl(brain_root.join("initial_tensor_brain.jsonl"), &rec)?;
                        append_jsonl(brain_root.join("tensor_wave_index.jsonl"), &serde_json::json!({
                            "ts": rec.created_unix,
                            "id": rec.id,
                            "source_model": rec.source_model,
                            "tensor_name": rec.tensor_name,
                            "dtype": rec.dtype,
                            "shape": rec.shape,
                            "energy": rec.energy,
                            "stability": rec.stability,
                            "source_file": rec.source_file,
                        }))?;
                        let delta = WaveDelta {
                            id: rec.id,
                            cycle: 0,
                            source: "tensor_bootstrap".into(),
                            topic: format!("{}::{}", rec.source_model, rec.tensor_name),
                            dims: rec.samples.len(),
                            energy: rec.energy,
                            stability: rec.stability,
                            samples: rec.samples.clone(),
                            created_unix: rec.created_unix,
                        };
                        append_jsonl(brain_root.join("wave_deltas.jsonl"), &delta)?;
                        append_jsonl(brain_root.join("tensor_brain_waves.jsonl"), &delta)?;
                        append_full_tensor_dna_record(model_root, brain_root, &rec)?;
                        append_jsonl(brain_root.join("knowledge_deltas.jsonl"), &serde_json::json!({
                            "ts": rec.created_unix,
                            "cycle": 0,
                            "source": "tensor_bootstrap",
                            "brain": rec.source_model,
                            "topic": rec.tensor_name,
                            "text": rec.raw_summary,
                        }))?;
                        append_jsonl(brain_root.join("tensor_brain_knowledge.jsonl"), &serde_json::json!({
                            "ts": rec.created_unix,
                            "source_model": rec.source_model,
                            "tensor_name": rec.tensor_name,
                            "dtype": rec.dtype,
                            "shape": rec.shape,
                            "summary": rec.raw_summary,
                        }))?;
                        imported += 1;
                        if imported % env_usize("NILO_V1_BOOTSTRAP_CHECKPOINT_EVERY", 250).max(1) == 0 {
                            append_text_log(brain_root, "events.log", &format!("[v1] tensor bootstrap checkpoint imported={}", imported))?;
                            write_tensor_bootstrap_status(model_root, brain_root, files.len(), imported, skipped, "RUNNING")?;
                        }
                    }
                    Err(e) => { skipped += 1; append_text_log(brain_root, "events.log", &format!("[v1] skip bad tensor wave line in {:?}: {}", file, e))?; }
                }
            }
        }

        write_tensor_bootstrap_status(model_root, brain_root, files.len(), imported, skipped, "READY")?;
        append_text_log(brain_root, "events.log", &format!("[v1] tensor brain bootstrap complete imported={} skipped={} files={}", imported, skipped, files.len()))?;
        append_jsonl(brain_root.join("autonomous_events.jsonl"), &serde_json::json!({
            "ts": now_unix(),
            "event": "module72_tensor_brain_bootstrap_complete",
            "tensor_wave_files": files.len(),
            "imported": imported,
            "skipped": skipped,
            "brain_root": brain_root.display().to_string(),
        }))?;
        Ok(())
    }

    fn write_tensor_bootstrap_status(model_root: &Path, brain_root: &Path, files: usize, imported: usize, skipped: usize, mode: &str) -> Result<()> {
        let project_root = model_root.parent().unwrap_or_else(|| Path::new("."));
        let dna_root = project_root.join("dna");
        let status = TensorBrainBootstrapStatus {
            created_unix: now_unix(),
            model_root: model_root.display().to_string(),
            brain_root: brain_root.display().to_string(),
            dna_root: dna_root.display().to_string(),
            tensor_wave_files: files,
            tensor_records_imported: imported,
            skipped_records: skipped,
            mode: mode.to_string(),
        };
        fs::write(brain_root.join("tensor_brain_bootstrap_status.json"), serde_json::to_string_pretty(&status)?)?;
        Ok(())
    }

    fn build_tensor_bootstrap_record(model_root: &Path, file: &Path, line: &str, id_offset: u64, dims: usize) -> Result<TensorBrainBootstrapRecord> {
        let value: serde_json::Value = serde_json::from_str(line).unwrap_or_else(|_| serde_json::json!({"raw": line}));
        let tensor_name = first_json_string(&value, &["tensor", "tensor_name", "name", "key", "path"]).unwrap_or_else(|| "unknown_tensor".to_string());
        let dtype = first_json_string(&value, &["dtype", "data_type", "type"]).unwrap_or_else(|| "unknown".to_string());
        let shape = value.get("shape").map(|v| v.to_string()).or_else(|| value.get("dims").map(|v| v.to_string())).unwrap_or_else(|| "unknown".to_string());
        let source_model = infer_source_model(model_root, file);
        let raw_summary = format!("model={} file={} tensor={} dtype={} shape={} raw={}", source_model, file.display(), tensor_name, dtype, shape, truncate(line, 16000));
        let samples = extract_tensor_wave_samples(&value, dims).unwrap_or_else(|| text_to_wave(&raw_summary, dims));
        Ok(TensorBrainBootstrapRecord {
            id: now_unix().saturating_mul(1_000_000).saturating_add(id_offset),
            source_file: file.display().to_string(),
            source_model,
            tensor_name,
            dtype,
            shape,
            dims: samples.len(),
            energy: wave_energy(&samples),
            stability: estimate_stability(&samples),
            samples,
            raw_summary,
            created_unix: now_unix(),
        })
    }


    fn append_full_tensor_dna_record(model_root: &Path, brain_root: &Path, rec: &TensorBrainBootstrapRecord) -> Result<()> {
        let project_root = model_root.parent().unwrap_or_else(|| Path::new("."));
        let dna_thought_dir = project_root.join("dna/thought");
        fs::create_dir_all(&dna_thought_dir)?;
        let project_dna = dna_thought_dir.join("tensor_full_core.dna");
        let local_dna = brain_root.join("tensor_full_dna.f32");

        let offset = fs::metadata(&local_dna).map(|m| m.len()).unwrap_or(0);
        let mut bytes = Vec::with_capacity(rec.samples.len() * 4);
        for v in &rec.samples { bytes.extend_from_slice(&v.to_le_bytes()); }

        {
            let mut f = OpenOptions::new().create(true).append(true).open(&local_dna)?;
            f.write_all(&bytes)?;
        }
        {
            let mut f = OpenOptions::new().create(true).append(true).open(&project_dna)?;
            f.write_all(&bytes)?;
        }

        append_jsonl(brain_root.join("tensor_full_dna_index.jsonl"), &serde_json::json!({
            "ts": rec.created_unix,
            "id": rec.id,
            "source_model": rec.source_model,
            "tensor_name": rec.tensor_name,
            "dtype": rec.dtype,
            "shape": rec.shape,
            "samples": rec.samples.len(),
            "bytes": bytes.len(),
            "offset": offset,
            "local_dna": local_dna.display().to_string(),
            "project_dna": project_dna.display().to_string(),
            "energy": rec.energy,
            "stability": rec.stability,
        }))?;
        Ok(())
    }

    fn extract_tensor_wave_samples(value: &serde_json::Value, fallback_dims: usize) -> Option<Vec<f32>> {
        for key in ["samples", "wave", "waves", "features", "spectral", "vector", "embedding", "values"] {
            if let Some(arr) = value.get(key).and_then(|v| v.as_array()) {
                let mut out = Vec::with_capacity(arr.len().max(fallback_dims));
                let max_samples = env_usize("NILO_V1_MAX_WAVE_SAMPLES_PER_RECORD", 0);
                for x in arr {
                    if max_samples > 0 && out.len() >= max_samples { break; }
                    if let Some(n) = x.as_f64() { out.push((n as f32).clamp(-1.0e6, 1.0e6)); }
                }
                if !out.is_empty() { normalize_wave_in_place(&mut out); return Some(out); }
            }
        }
        let mut stats = Vec::new();
        for key in ["mean", "std", "variance", "min", "max", "energy", "entropy", "abs_mean", "l2", "nonzero"] {
            if let Some(n) = value.get(key).and_then(|v| v.as_f64()) { stats.push(n as f32); }
        }
        if !stats.is_empty() {
            let dims = fallback_dims.max(32);
            let mut out = vec![0.0f32; dims];
            for i in 0..dims {
                let a = stats[i % stats.len()];
                let b = ((i as f32 + 1.0) * 0.013).sin();
                out[i] = a * b;
            }
            normalize_wave_in_place(&mut out);
            return Some(out);
        }
        None
    }

    fn normalize_wave_in_place(out: &mut [f32]) {
        let max = out.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-6);
        for v in out { *v = (*v / max).clamp(-1.0, 1.0); }
    }

    fn first_json_string(v: &serde_json::Value, keys: &[&str]) -> Option<String> {
        for key in keys {
            if let Some(x) = v.get(*key) {
                if let Some(s) = x.as_str() { return Some(s.to_string()); }
                return Some(x.to_string());
            }
        }
        None
    }

    fn infer_source_model(model_root: &Path, file: &Path) -> String {
        let rel = file.strip_prefix(model_root).unwrap_or(file);
        let parts: Vec<_> = rel.components().map(|c| c.as_os_str().to_string_lossy().to_string()).collect();
        if let Some(first) = parts.first() { if !first.is_empty() { return first.clone(); } }
        rel.display().to_string()
    }

    fn find_tensor_wave_record_files(root: &Path, limit: usize) -> Vec<PathBuf> {
        let mut out = Vec::new();
        fn walk(dir: &Path, out: &mut Vec<PathBuf>, limit: usize) {
            if out.len() >= limit { return; }
            let rd = match fs::read_dir(dir) { Ok(r) => r, Err(_) => return };
            for e in rd.flatten() {
                if out.len() >= limit { break; }
                let p = e.path();
                if p.is_dir() { walk(&p, out, limit); }
                else if p.file_name().and_then(|s| s.to_str()).map(|s| s.ends_with("_tensor_wave_records.jsonl") || s == "tensor_wave_records.jsonl").unwrap_or(false) { out.push(p); }
            }
        }
        walk(root, &mut out, limit.max(1));
        out.sort();
        out
    }

    fn initialize_dna_roots(model_root: &Path, brain_root: &Path) -> Result<()> {
        let project_root = model_root.parent().unwrap_or_else(|| Path::new("."));
        let dna_root = project_root.join("dna");
        let init_bytes = env_usize("NILO_V1_DNA_INIT_BYTES", 64 * 1024 * 1024).max(4096);
        for (folder, file) in [
            ("text", "text_core.dna"),
            ("vision", "optic_core.dna"),
            ("audio", "acoustic_core.dna"),
            ("nexus", "unified_core.dna"),
            ("thought", "latent_core.dna"),
        ] {
            let dir = dna_root.join(folder);
            fs::create_dir_all(&dir)?;
            let path = dir.join(file);
            if !path.exists() {
                let f = fs::File::create(&path)?;
                f.set_len(init_bytes as u64)?;
                append_text_log(brain_root, "events.log", &format!("[v1] created DNA vault {:?} bytes={}", path, init_bytes))?;
            }
        }
        fs::create_dir_all(&dna_root)?;
        fs::write(dna_root.join("README_NILO_DNA.txt"), "NILO DNA vaults are f32 wave-memory storage files. Tensor bootstrap imports go to model_dir/nilo_wave_brain/autonomous_brain_module64 and are stabilized by teacher loops.\n")?;
        Ok(())
    }

    fn text_to_wave(text: &str, dims: usize) -> Vec<f32> { let mut out = vec![0.0f32; dims]; for (i, b) in text.as_bytes().iter().enumerate() { let idx = i % dims; let phase = ((i as f32 + 1.0) * 0.017).sin(); out[idx] += ((*b as f32 / 255.0) - 0.5) * phase; } let max = out.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-6); for v in &mut out { *v /= max; } out }
    fn wave_energy(samples: &[f32]) -> f32 { samples.iter().map(|v| v * v).sum::<f32>() / samples.len().max(1) as f32 }
    fn estimate_stability(samples: &[f32]) -> f32 { if samples.is_empty() { return 0.0; } let mean = samples.iter().sum::<f32>() / samples.len() as f32; let var = samples.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / samples.len() as f32; (1.0 / (1.0 + var.sqrt())).clamp(0.0, 1.0) }
    fn initialize_observability_files(brain_root: &Path) -> Result<()> {
        fs::create_dir_all(brain_root)?;
        for name in [
            "events.log",
            "teacher.log",
            "dialogue.log",
            "waves.log",
            "research.log",
            "laboratory.log",
            "meditation.log",
            "sandbox.log",
            "consensus.log",
        ] {
            let p = brain_root.join(name);
            if !p.exists() { fs::write(&p, format!("# NILO module70 log: {}\n", name))?; }
        }
        Ok(())
    }

    fn append_text_log(brain_root: &Path, name: &str, line: &str) -> Result<()> {
        fs::create_dir_all(brain_root)?;
        let mut f = OpenOptions::new().create(true).append(true).open(brain_root.join(name))?;
        writeln!(f, "{}", line)?;
        Ok(())
    }

    fn append_jsonl<P: AsRef<Path>, T: Serialize>(p: P, item: &T) -> Result<()> { if let Some(parent)=p.as_ref().parent(){fs::create_dir_all(parent)?;} let mut f=OpenOptions::new().create(true).append(true).open(p)?; writeln!(f,"{}",serde_json::to_string(item)?)?; Ok(()) }
    fn command_exists(cmd: &str) -> bool { Command::new("sh").arg("-lc").arg(format!("command -v {} >/dev/null 2>&1", shell_escape(cmd))).status().map(|s| s.success()).unwrap_or(false) }
    fn shell_escape(s: &str) -> String { format!("'{}'", s.replace('\'', "'\\''")) }
    fn shell_escape_path(p: &Path) -> String { shell_escape(&p.to_string_lossy()) }
    fn env_bool_false_allowed(k: &str, default: bool) -> bool { nilo_core::env_bool_false_allowed(k, default) }
    fn env_bool(k: &str) -> bool { nilo_core::env_bool(k) }
    fn env_usize(k: &str, d: usize) -> usize { nilo_core::env_usize(k, d) }
    fn env_u64(k: &str, d: u64) -> u64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }
}
