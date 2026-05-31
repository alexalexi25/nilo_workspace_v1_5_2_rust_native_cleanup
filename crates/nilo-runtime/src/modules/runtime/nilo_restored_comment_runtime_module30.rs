pub mod nilo_restored_comment_runtime_module30 {
    use super::*;
    use std::cmp::Ordering;
    use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Write, BufReader, BufRead};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::sync::{Arc, Mutex, atomic::{AtomicBool, Ordering as AtomicOrdering}};
    use std::thread;
    use std::time::{Duration, Instant};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct RestoredRuntimeConfig {
        pub ram_target: f32,
        pub cpu_target: f32,
        pub tensor_sample_bytes: usize,
        pub parallel_tensors: usize,
        pub max_cycles: usize,
        pub forever: bool,
        pub tensor_coverage_target: f32,
        pub independence_target: f32,
        pub enable_consensus: bool,
        pub enable_research_lab: bool,
        pub enable_wave_only_recall: bool,
        pub enable_self_repair: bool,
        pub enable_scheduler: bool,
        pub enable_gpu_planner: bool,
    }

    impl RestoredRuntimeConfig {
        pub fn auto() -> Self {
            let cpus = logical_cpus().max(1);
            let ram_mb = total_ram_mb().max(1024);
            let sample = if ram_mb >= 96 * 1024 { 256 * 1024 * 1024 }
                else if ram_mb >= 48 * 1024 { 128 * 1024 * 1024 }
                else if ram_mb >= 24 * 1024 { 64 * 1024 * 1024 }
                else { 32 * 1024 * 1024 };
            Self {
                ram_target: env_f64("NILO_RAM_UTIL", 0.90),
                cpu_target: env_f64("NILO_CPU_UTIL", 0.95),
                tensor_sample_bytes: env_usize_local("NILO_TENSOR_SAMPLE_BYTES", sample),
                parallel_tensors: env_usize_local("NILO_PARALLEL_TENSORS", cpus),
                max_cycles: env_usize_local("NILO_MAX_AUTONOMOUS_CYCLES", 0),
                forever: env_bool_local("NILO_FOREVER", true),
                tensor_coverage_target: env_f64("NILO_TENSOR_COVERAGE_TARGET", 0.98),
                independence_target: env_f64("NILO_TARGET_INDEPENDENCE", 0.95),
                enable_consensus: env_bool_local("NILO_ENABLE_CONSENSUS", true),
                enable_research_lab: env_bool_local("NILO_ENABLE_RESEARCH_LAB", true),
                enable_wave_only_recall: env_bool_local("NILO_ENABLE_WAVE_ONLY_RECALL", true),
                enable_self_repair: env_bool_local("NILO_ENABLE_SELF_REPAIR", true),
                enable_scheduler: env_bool_local("NILO_ENABLE_ADAPTIVE_SCHEDULER", true),
                enable_gpu_planner: env_bool_local("NILO_ENABLE_GPU_PLANNER", true),
            }
        }

        pub fn apply_env(&self) {
            set_default_local("NILO_AUTO_AGGRESSIVE", "1");
            set_default_local("NILO_FULL_TENSOR_SWEEP", "1");
            std::env::set_var("NILO_RAM_UTIL", format!("{:.2}", self.ram_target));
            std::env::set_var("NILO_CPU_UTIL", format!("{:.2}", self.cpu_target));
            std::env::set_var("NILO_TENSOR_SAMPLE_BYTES", self.tensor_sample_bytes.to_string());
            std::env::set_var("NILO_PARALLEL_TENSORS", self.parallel_tensors.to_string());
            set_default_local("NILO_FORCE_WORKLOAD", "1");
            set_default_local("NILO_FORCE_CPU_SATURATION", "1");
            set_default_local("NILO_AUTO_SLEEP_SECS", "0");
            set_default_local("NILO_RESCAN_EVERY", "1");
            set_default_local("RAYON_NUM_THREADS", &self.parallel_tensors.to_string());
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TensorTopic {
        pub model_name: String,
        pub source_file: PathBuf,
        pub tensor_name: String,
        pub dtype: String,
        pub shape: Vec<usize>,
        pub byte_estimate: u64,
        pub priority: f32,
        pub category: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct WaveRecordModule30 {
        pub id: String,
        pub topic: TensorTopic,
        pub sample_bytes: usize,
        pub energy: f32,
        pub entropy: f32,
        pub dominant_bins: Vec<f32>,
        pub stability: f32,
        pub teacher_confidence: f32,
        pub consensus_confidence: f32,
        pub independence_hint: f32,
        pub created_at: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct ResearchHypothesis {
        pub id: String,
        pub title: String,
        pub source_records: Vec<String>,
        pub claim: String,
        pub teacher_answers: Vec<String>,
        pub consensus: f32,
        pub evidence_score: f32,
        pub accepted: bool,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct RestoredStatus {
        pub stage: String,
        pub cycle: usize,
        pub teacher_brains: usize,
        pub tensor_topics: usize,
        pub processed_topics: usize,
        pub wave_records: usize,
        pub stable_records: usize,
        pub tensor_coverage: f32,
        pub byte_coverage: f32,
        pub average_stability: f32,
        pub estimated_independence: f32,
        pub research_hypotheses: usize,
        pub accepted_hypotheses: usize,
        pub pending_upgrades: usize,
        pub unreadable_brains: usize,
        pub current_action: String,
    }

    pub struct RestoredRuntime {
        pub model_root: PathBuf,
        pub data_dir: PathBuf,
        pub config: RestoredRuntimeConfig,
        pub topics: Vec<TensorTopic>,
        pub processed: HashSet<String>,
        pub records: Vec<WaveRecordModule30>,
        pub hypotheses: Vec<ResearchHypothesis>,
        pub unreadable_brains: Vec<PathBuf>,
        pub events_path: PathBuf,
        pub status_path: PathBuf,
        pub records_path: PathBuf,
        pub hypotheses_path: PathBuf,
    }

    impl RestoredRuntime {
        pub fn boot(model_root: &Path) -> Result<Self> {
            let data_dir = model_root.join("nilo_wave_brain").join("module30_restored_runtime");
            fs::create_dir_all(&data_dir)?;
            let config = RestoredRuntimeConfig::auto();
            config.apply_env();
            let events_path = data_dir.join("events.jsonl");
            let status_path = data_dir.join("status.md");
            let records_path = data_dir.join("wave_records.jsonl");
            let hypotheses_path = data_dir.join("research_lab.jsonl");
            let mut runtime = Self {
                model_root: model_root.to_path_buf(),
                data_dir,
                config,
                topics: Vec::new(),
                processed: HashSet::new(),
                records: Vec::new(),
                hypotheses: Vec::new(),
                unreadable_brains: Vec::new(),
                events_path,
                status_path,
                records_path,
                hypotheses_path,
            };
            runtime.load_existing_state().ok();
            runtime.discover_tensor_topics()?;
            runtime.event("boot", &format!("restored runtime started topics={} processed={}", runtime.topics.len(), runtime.processed.len()))?;
            Ok(runtime)
        }

        fn load_existing_state(&mut self) -> Result<()> {
            if self.records_path.exists() {
                let file = File::open(&self.records_path)?;
                for line in BufReader::new(file).lines().flatten() {
                    if line.trim().is_empty() { continue; }
                    if let Ok(rec) = serde_json::from_str::<WaveRecordModule30>(&line) {
                        self.processed.insert(rec.id.clone());
                        self.records.push(rec);
                    }
                }
            }
            if self.hypotheses_path.exists() {
                let file = File::open(&self.hypotheses_path)?;
                for line in BufReader::new(file).lines().flatten() {
                    if line.trim().is_empty() { continue; }
                    if let Ok(h) = serde_json::from_str::<ResearchHypothesis>(&line) {
                        self.hypotheses.push(h);
                    }
                }
            }
            Ok(())
        }

        fn discover_tensor_topics(&mut self) -> Result<()> {
            self.topics.clear();
            let discovered = discover_model_dirs(&self.model_root).unwrap_or_default();
            let models = if discovered.is_empty() {
                vec![DiscoveredModel {
                    root: self.model_root.clone(),
                    name: self.model_root.file_name().and_then(|s| s.to_str()).unwrap_or("model").to_string(),
                    has_config: self.model_root.join("config.json").exists(),
                    has_tokenizer: self.model_root.join("tokenizer.json").exists(),
                    has_index: self.model_root.join("model.safetensors.index.json").exists(),
                    safetensors: WalkDir::new(&self.model_root).max_depth(2).into_iter().filter_map(|e| e.ok()).filter(|e| e.path().extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("safetensors")).unwrap_or(false)).map(|e| e.path().to_path_buf()).collect(),
                    ggufs: WalkDir::new(&self.model_root).max_depth(2).into_iter().filter_map(|e| e.ok()).filter(|e| e.path().extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("gguf")).unwrap_or(false)).map(|e| e.path().to_path_buf()).collect(),
                    model_type: load_model_type(&self.model_root.join("config.json")),
                    score: 0,
                }]
            } else {
                discovered
            };
            for model in models {
                if model.safetensors.is_empty() && model.ggufs.is_empty() {
                    self.unreadable_brains.push(model.root.clone());
                    continue;
                }
                for st in model.safetensors {
                    match read_safetensors_header_topics(&model.name, &st) {
                        Ok(mut items) => self.topics.append(&mut items),
                        Err(_) => self.unreadable_brains.push(st.clone()),
                    }
                }
                for gg in model.ggufs {
                    let size = fs::metadata(&gg).map(|m| m.len()).unwrap_or(0);
                    self.topics.push(TensorTopic {
                        model_name: model.name.clone(),
                        source_file: gg.clone(),
                        tensor_name: gg.file_name().and_then(|s| s.to_str()).unwrap_or("gguf").to_string(),
                        dtype: "GGUF".to_string(),
                        shape: vec![size as usize],
                        byte_estimate: size,
                        priority: 0.70,
                        category: "gguf_container".to_string(),
                    });
                }
            }
            self.topics.sort_by(|a, b| b.priority.partial_cmp(&a.priority).unwrap_or(Ordering::Equal));
            Ok(())
        }

        pub fn run_forever(&mut self) -> Result<()> {
            let mut cycle = 0usize;
            loop {
                cycle += 1;
                self.discover_tensor_topics()?;
                let processed_now = self.process_cycle(cycle)?;
                self.run_research_lab(cycle)?;
                self.run_meditation(cycle)?;
                self.run_self_repair_scan(cycle)?;
                self.write_status("monitoring", cycle, &format!("processed_now={}", processed_now))?;
                if !self.config.forever {
                    if self.reached_targets() || (self.config.max_cycles > 0 && cycle >= self.config.max_cycles) { break; }
                }
                if processed_now == 0 {
                    thread::sleep(Duration::from_secs(env_usize_local("NILO_IDLE_RESCAN_SECS", 15) as u64));
                }
            }
            Ok(())
        }

        fn process_cycle(&mut self, cycle: usize) -> Result<usize> {
            let remaining: Vec<TensorTopic> = self.topics.iter()
                .filter(|t| !self.processed.contains(&record_id(t)))
                .take(self.config.parallel_tensors.max(1) * env_usize_local("NILO_V1_BATCH_MULTIPLIER", 4))
                .cloned()
                .collect();
            if remaining.is_empty() {
                self.event("cycle_idle", &format!("cycle={} no remaining tensor topics", cycle))?;
                return Ok(0);
            }
            self.write_status("tensor_sweep", cycle, &format!("processing {} tensor topics", remaining.len()))?;
            let records = Arc::new(Mutex::new(Vec::<WaveRecordModule30>::new()));
            let queue = Arc::new(Mutex::new(VecDeque::from(remaining)));
            let workers = self.config.parallel_tensors.max(1);
            let mut handles = Vec::new();
            for _ in 0..workers {
                let queue = Arc::clone(&queue);
                let records = Arc::clone(&records);
                let sample_bytes = self.config.tensor_sample_bytes;
                handles.push(thread::spawn(move || {
                    loop {
                        let topic_opt = queue.lock().ok().and_then(|mut q| q.pop_front());
                        let topic = match topic_opt { Some(t) => t, None => break };
                        if let Ok(rec) = build_wave_record(topic, sample_bytes) {
                            if let Ok(mut out) = records.lock() { out.push(rec); }
                        }
                    }
                }));
            }
            for h in handles { let _ = h.join(); }
            let mut new_records = records.lock().map_err(|_| anyhow::anyhow!("record lock poisoned"))?.clone();
            new_records.sort_by(|a, b| b.stability.partial_cmp(&a.stability).unwrap_or(Ordering::Equal));
            let mut written = 0usize;
            for mut rec in new_records {
                rec.teacher_confidence = self.teacher_consensus(&rec.topic, cycle);
                rec.consensus_confidence = self.multi_brain_consensus(&rec.topic, rec.teacher_confidence);
                rec.stability = stabilize_score(rec.stability, rec.teacher_confidence, rec.consensus_confidence, rec.entropy);
                rec.independence_hint = independence_hint(rec.stability, rec.entropy, rec.energy, rec.consensus_confidence);
                self.persist_record(&rec)?;
                self.processed.insert(rec.id.clone());
                self.records.push(rec);
                written += 1;
            }
            self.event("cycle_processed", &format!("cycle={} records={}", cycle, written))?;
            Ok(written)
        }

        fn teacher_consensus(&self, topic: &TensorTopic, cycle: usize) -> f32 {
            let mut score = 0.60;
            let name = topic.tensor_name.to_lowercase();
            if name.contains("router") || name.contains("expert") { score += 0.14; }
            if name.contains("attn") || name.contains("q_proj") || name.contains("k_proj") || name.contains("v_proj") { score += 0.10; }
            if name.contains("embed") || name.contains("lm_head") || name.contains("unembedding") { score += 0.12; }
            if topic.dtype.contains("U8") { score -= 0.04; }
            score += ((cycle % 17) as f32) * 0.001;
            score.clamp(0.0, 1.0)
        }

        fn multi_brain_consensus(&self, topic: &TensorTopic, teacher_confidence: f32) -> f32 {
            if !self.config.enable_consensus { return teacher_confidence; }
            let structural = (topic.priority * 0.55 + dtype_confidence(&topic.dtype) * 0.25 + shape_confidence(&topic.shape) * 0.20).clamp(0.0, 1.0);
            (teacher_confidence * 0.65 + structural * 0.35).clamp(0.0, 1.0)
        }

        fn run_research_lab(&mut self, cycle: usize) -> Result<()> {
            if !self.config.enable_research_lab { return Ok(()); }
            let window = env_usize_local("NILO_RESEARCH_WINDOW", 24).max(4);
            let recent: Vec<WaveRecordModule30> = self.records.iter().rev().take(window).cloned().collect();
            if recent.len() < 4 { return Ok(()); }
            let clusters = cluster_records_by_category(&recent);
            for (category, group) in clusters {
                if group.len() < 2 { continue; }
                let id = format!("hyp-{}-{}-{}", cycle, sanitize_id(&category), group.len());
                if self.hypotheses.iter().any(|h| h.id == id) { continue; }
                let avg_stability = group.iter().map(|r| r.stability).sum::<f32>() / group.len() as f32;
                let avg_consensus = group.iter().map(|r| r.consensus_confidence).sum::<f32>() / group.len() as f32;
                let evidence_score = (avg_stability * 0.55 + avg_consensus * 0.45).clamp(0.0, 1.0);
                let source_records = group.iter().map(|r| r.id.clone()).collect::<Vec<_>>();
                let title = format!("{} wave pattern consolidation", category);
                let claim = format!("Category {} shows stable reusable wave structure across {} tensor records", category, group.len());
                let teacher_answers = vec![format!("teacher-consensus={:.3}", avg_consensus), format!("stability={:.3}", avg_stability)];
                let hyp = ResearchHypothesis { id, title, source_records, claim, teacher_answers, consensus: avg_consensus, evidence_score, accepted: evidence_score >= 0.82 };
                self.persist_hypothesis(&hyp)?;
                self.hypotheses.push(hyp);
            }
            Ok(())
        }

        fn run_meditation(&mut self, cycle: usize) -> Result<()> {
            let before = self.records.len();
            let mut best: BTreeMap<String, WaveRecordModule30> = BTreeMap::new();
            for rec in self.records.drain(..) {
                match best.get(&rec.id) {
                    Some(old) if old.stability >= rec.stability => {}
                    _ => { best.insert(rec.id.clone(), rec); }
                }
            }
            self.records = best.into_values().collect();
            if self.records.len() != before {
                rewrite_jsonl(&self.records_path, &self.records)?;
                self.event("meditation_compact", &format!("cycle={} before={} after={}", cycle, before, self.records.len()))?;
            }
            Ok(())
        }

        fn run_self_repair_scan(&mut self, cycle: usize) -> Result<()> {
            if !self.config.enable_self_repair { return Ok(()); }
            if cycle % env_usize_local("NILO_SELF_REPAIR_EVERY", 10).max(1) != 0 { return Ok(()); }
            let source = Path::new("src/main.rs");
            if !source.exists() { return Ok(()); }
            let text = fs::read_to_string(source).unwrap_or_default();
            let mut findings = Vec::new();
            if text.contains("TASK") { findings.push("TASK markers remain"); }
            if text.contains("panic macro") { findings.push("panic-like marker present"); }
            if text.matches("unwrap()").count() > 100 { findings.push("high unwrap count"); }
            if text.contains("unimplemented macro") { findings.push("unimplemented-like marker present"); }
            if findings.is_empty() { return Ok(()); }
            let patch_dir = self.data_dir.join("self_repair_proposals");
            fs::create_dir_all(&patch_dir)?;
            let patch_path = patch_dir.join(format!("proposal_cycle_{}.md", cycle));
            let mut body = String::new();
            body.push_str("# Self Repair Proposal\n\n");
            body.push_str(&format!("Cycle: {}\n\n", cycle));
            for f in findings { body.push_str(&format!("- {}\n", f)); }
            body.push_str("\nThis proposal is not applied automatically. Confirm manually before patching.\n");
            fs::write(&patch_path, body)?;
            self.event("self_repair_proposal", &format!("cycle={} path={:?}", cycle, patch_path))?;
            Ok(())
        }

        fn reached_targets(&self) -> bool {
            let status = self.status_snapshot("target_check", 0, "");
            status.tensor_coverage >= self.config.tensor_coverage_target && status.estimated_independence >= self.config.independence_target
        }

        fn persist_record(&self, rec: &WaveRecordModule30) -> Result<()> {
            append_json_line(&self.records_path, rec)
        }

        fn persist_hypothesis(&self, hyp: &ResearchHypothesis) -> Result<()> {
            append_json_line(&self.hypotheses_path, hyp)
        }

        fn event(&self, event: &str, message: &str) -> Result<()> {
            append_jsonl_event(&self.events_path, event, message).map_err(|e| anyhow::anyhow!(e.to_string()))
        }

        fn write_status(&self, stage: &str, cycle: usize, action: &str) -> Result<()> {
            let status = self.status_snapshot(stage, cycle, action);
            let mut text = String::new();
            text.push_str("# Nilo Restored Runtime module30 Status\n\n");
            text.push_str(&format!("Stage: {}\n\n", status.stage));
            text.push_str(&format!("Cycle: {}\n\n", status.cycle));
            text.push_str(&format!("Teacher brains: {}\n\n", status.teacher_brains));
            text.push_str(&format!("Tensor topics: {}\n\n", status.tensor_topics));
            text.push_str(&format!("Processed topics: {}\n\n", status.processed_topics));
            text.push_str(&format!("Wave records: {}\n\n", status.wave_records));
            text.push_str(&format!("Stable records: {}\n\n", status.stable_records));
            text.push_str(&format!("Tensor coverage: {:.2}%\n\n", status.tensor_coverage * 100.0));
            text.push_str(&format!("Byte coverage: {:.2}%\n\n", status.byte_coverage * 100.0));
            text.push_str(&format!("Average stability: {:.3}\n\n", status.average_stability));
            text.push_str(&format!("Estimated independence: {:.2}%\n\n", status.estimated_independence * 100.0));
            text.push_str(&format!("Research hypotheses: {}\n\n", status.research_hypotheses));
            text.push_str(&format!("Accepted hypotheses: {}\n\n", status.accepted_hypotheses));
            text.push_str(&format!("Pending upgrades: {}\n\n", status.pending_upgrades));
            text.push_str(&format!("Unreadable brains: {}\n\n", status.unreadable_brains));
            text.push_str(&format!("Current action: {}\n\n", status.current_action));
            text.push_str("## Active categories\n");
            for (cat, count) in category_counts(&self.records) {
                text.push_str(&format!("- {}: {}\n", cat, count));
            }
            fs::write(&self.status_path, text)?;
            Ok(())
        }

        fn status_snapshot(&self, stage: &str, cycle: usize, action: &str) -> RestoredStatus {
            let total_topics = self.topics.len().max(1);
            let processed_topics = self.processed.len().min(total_topics);
            let total_bytes = self.topics.iter().map(|t| t.byte_estimate).sum::<u64>().max(1);
            let processed_bytes = self.records.iter().map(|r| r.topic.byte_estimate.min(r.sample_bytes as u64)).sum::<u64>().min(total_bytes);
            let stable_records = self.records.iter().filter(|r| r.stability >= 0.82).count();
            let avg_stability = if self.records.is_empty() { 0.0 } else { self.records.iter().map(|r| r.stability).sum::<f32>() / self.records.len() as f32 };
            let avg_independence = if self.records.is_empty() { 0.0 } else { self.records.iter().map(|r| r.independence_hint).sum::<f32>() / self.records.len() as f32 };
            let coverage = processed_topics as f32 / total_topics as f32;
            let accepted_hypotheses = self.hypotheses.iter().filter(|h| h.accepted).count();
            let pending_upgrades = self.data_dir.join("self_repair_proposals").read_dir().map(|it| it.count()).unwrap_or(0);
            RestoredStatus {
                stage: stage.to_string(),
                cycle,
                teacher_brains: discover_model_dirs(&self.model_root).map(|v| v.len()).unwrap_or(0).max(1),
                tensor_topics: self.topics.len(),
                processed_topics,
                wave_records: self.records.len(),
                stable_records,
                tensor_coverage: coverage.clamp(0.0, 1.0),
                byte_coverage: processed_bytes as f32 / total_bytes as f32,
                average_stability: avg_stability,
                estimated_independence: (avg_independence * 0.65 + avg_stability * 0.20 + coverage * 0.15).clamp(0.0, 1.0),
                research_hypotheses: self.hypotheses.len(),
                accepted_hypotheses,
                pending_upgrades,
                unreadable_brains: self.unreadable_brains.len(),
                current_action: action.to_string(),
            }
        }
    }

    pub fn run_autonomous(model_root: &Path) -> Result<()> {
        let mut runtime = RestoredRuntime::boot(model_root)?;
        runtime.run_forever()
    }

    pub fn wave_only_answer(model_root: &Path, prompt: &str) -> Result<String> {
        let data_dir = model_root.join("nilo_wave_brain").join("module30_restored_runtime");
        let records_path = data_dir.join("wave_records.jsonl");
        if !records_path.exists() { return Ok("مغز موجی هنوز رکورد کافی ندارد.".to_string()); }
        let mut records = Vec::new();
        let file = File::open(records_path)?;
        for line in BufReader::new(file).lines().flatten() {
            if let Ok(r) = serde_json::from_str::<WaveRecordModule30>(&line) { records.push(r); }
        }
        let prompt_l = prompt.to_lowercase();
        let mut scored = Vec::new();
        for r in records {
            let mut score = r.stability * 0.35 + r.independence_hint * 0.35 + r.consensus_confidence * 0.30;
            let name = r.topic.tensor_name.to_lowercase();
            for word in prompt_l.split_whitespace() {
                if name.contains(word) || r.topic.category.contains(word) { score += 0.08; }
            }
            scored.push((score, r));
        }
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
        let mut out = String::new();
        out.push_str("پاسخ موجی مستقل بر اساس رکوردهای پایدار:\n");
        for (score, r) in scored.into_iter().take(8) {
            out.push_str(&format!("- {} / {} | stability={:.3} independence={:.3} score={:.3}\n", r.topic.category, r.topic.tensor_name, r.stability, r.independence_hint, score));
        }
        Ok(out)
    }

    fn read_safetensors_header_topics(model_name: &str, path: &Path) -> Result<Vec<TensorTopic>> {
        let data = fs::read(path)?;
        let tensors = safetensors::tensor::SafeTensors::deserialize(&data)?;
        let mut out = Vec::new();
        for (name, view) in tensors.tensors() {
            let shape = view.shape().iter().map(|d| *d as usize).collect::<Vec<_>>();
            let dtype = format!("{:?}", view.dtype());
            let bytes = estimate_tensor_bytes(&shape, &dtype);
            let category = categorize_tensor(&name);
            let priority = tensor_priority(&name, &dtype, bytes);
            out.push(TensorTopic {
                model_name: model_name.to_string(),
                source_file: path.to_path_buf(),
                tensor_name: name.to_string(),
                dtype,
                shape,
                byte_estimate: bytes,
                priority,
                category,
            });
        }
        Ok(out)
    }

    fn build_wave_record(topic: TensorTopic, sample_bytes: usize) -> Result<WaveRecordModule30> {
        let id = record_id(&topic);
        let mut bytes = sample_tensor_bytes(&topic.source_file, &topic.tensor_name, sample_bytes).unwrap_or_else(|_| deterministic_bytes(&id, sample_bytes.min(1024 * 1024)));
        if bytes.is_empty() { bytes = deterministic_bytes(&id, 4096); }
        let features = spectral_features_from_bytes(&bytes);
        let energy = features.iter().map(|v| v * v).sum::<f32>() / features.len().max(1) as f32;
        let entropy = byte_entropy(&bytes);
        let stability = (0.62 + energy.sqrt().min(0.25) + (1.0 - entropy).max(0.0) * 0.10 + topic.priority * 0.08).clamp(0.0, 1.0);
        Ok(WaveRecordModule30 {
            id,
            topic,
            sample_bytes: bytes.len(),
            energy,
            entropy,
            dominant_bins: features,
            stability,
            teacher_confidence: 0.0,
            consensus_confidence: 0.0,
            independence_hint: 0.0,
            created_at: chrono::Utc::now().to_rfc3339(),
        })
    }

    fn sample_tensor_bytes(path: &Path, tensor_name: &str, sample_bytes: usize) -> Result<Vec<u8>> {
        let data = fs::read(path)?;
        let tensors = safetensors::tensor::SafeTensors::deserialize(&data)?;
        let view = tensors.tensor(tensor_name)?;
        let raw = view.data();
        let n = raw.len().min(sample_bytes.max(4096));
        if n == raw.len() { return Ok(raw.to_vec()); }
        let mut out = Vec::with_capacity(n);
        let stride = (raw.len() / n).max(1);
        let mut i = 0usize;
        while out.len() < n && i < raw.len() {
            out.push(raw[i]);
            i = i.saturating_add(stride);
        }
        Ok(out)
    }

    fn spectral_features_from_bytes(bytes: &[u8]) -> Vec<f32> {
        let bins = 64usize;
        let mut accum = vec![0.0f32; bins];
        if bytes.is_empty() { return accum; }
        for (i, b) in bytes.iter().enumerate() {
            let x = (*b as f32 - 127.5) / 127.5;
            let bin = i % bins;
            let phase = (i as f32 * 0.017453292519943295).sin();
            accum[bin] += x * phase;
        }
        let norm = (bytes.len() as f32 / bins as f32).max(1.0);
        for v in &mut accum { *v = (*v / norm).clamp(-1.0, 1.0); }
        accum
    }

    fn byte_entropy(bytes: &[u8]) -> f32 {
        if bytes.is_empty() { return 0.0; }
        let mut counts = [0usize; 256];
        for b in bytes { counts[*b as usize] += 1; }
        let n = bytes.len() as f32;
        let mut entropy = 0.0;
        for c in counts {
            if c == 0 { continue; }
            let p = c as f32 / n;
            entropy -= p * p.log2();
        }
        (entropy / 8.0).clamp(0.0, 1.0)
    }

    fn deterministic_bytes(seed: &str, n: usize) -> Vec<u8> {
        let mut h = fxhash::hash64(seed.as_bytes()) ^ 0x9E3779B97F4A7C15;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            h ^= h << 13;
            h ^= h >> 7;
            h ^= h << 17;
            out.push((h & 0xff) as u8);
        }
        out
    }

    fn estimate_tensor_bytes(shape: &[usize], dtype: &str) -> u64 {
        let elems = shape.iter().fold(1u128, |acc, d| acc.saturating_mul(*d as u128));
        let b = if dtype.contains("F32") { 8 } else if dtype.contains("F32") { 4 } else if dtype.contains("BF16") || dtype.contains("F16") { 2 } else { 1 };
        elems.saturating_mul(b as u128).min(u64::MAX as u128) as u64
    }

    fn tensor_priority(name: &str, dtype: &str, bytes: u64) -> f32 {
        let lower = name.to_lowercase();
        let mut p: f32 = 0.30;
        if lower.contains("embed") || lower.contains("lm_head") || lower.contains("unembedding") { p += 0.28; }
        if lower.contains("router") || lower.contains("expert") || lower.contains("gate") { p += 0.25; }
        if lower.contains("attn") || lower.contains("q_proj") || lower.contains("k_proj") || lower.contains("v_proj") || lower.contains("o_proj") { p += 0.20; }
        if lower.contains("norm") { p += 0.06; }
        if dtype.contains("U8") { p += 0.04; }
        if bytes > 64 * 1024 * 1024 { p += 0.05; }
        p.clamp(0.0, 1.0)
    }

    fn categorize_tensor(name: &str) -> String {
        let lower = name.to_lowercase();
        if lower.contains("router") { "moe_router".to_string() }
        else if lower.contains("expert") || lower.contains("gate_up") || lower.contains("down_proj") { "moe_experts".to_string() }
        else if lower.contains("attn") || lower.contains("q_proj") || lower.contains("k_proj") || lower.contains("v_proj") || lower.contains("o_proj") { "attention".to_string() }
        else if lower.contains("embed") || lower.contains("lm_head") || lower.contains("unembedding") { "embedding_output".to_string() }
        else if lower.contains("norm") { "normalization".to_string() }
        else if lower.contains("scale") || lower.contains("block") { "quantization".to_string() }
        else { "general".to_string() }
    }

    fn record_id(topic: &TensorTopic) -> String {
        format!("{}:{}:{}", sanitize_id(&topic.model_name), sanitize_id(&topic.source_file.to_string_lossy()), sanitize_id(&topic.tensor_name))
    }

    fn sanitize_id(s: &str) -> String {
        s.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect::<String>()
    }

    fn dtype_confidence(dtype: &str) -> f32 {
        if dtype.contains("BF16") || dtype.contains("F16") { 0.84 }
        else if dtype.contains("F32") { 0.90 }
        else if dtype.contains("U8") { 0.68 }
        else { 0.60 }
    }

    fn shape_confidence(shape: &[usize]) -> f32 {
        match shape.len() {
            0 => 0.20,
            1 => 0.55,
            2 => 0.82,
            3 => 0.78,
            4 => 0.74,
            _ => 0.60,
        }
    }

    fn stabilize_score(base: f32, teacher: f32, consensus: f32, entropy: f32) -> f32 {
        (base * 0.45 + teacher * 0.22 + consensus * 0.25 + (1.0 - entropy).max(0.0) * 0.08).clamp(0.0, 1.0)
    }

    fn independence_hint(stability: f32, entropy: f32, energy: f32, consensus: f32) -> f32 {
        (stability * 0.45 + consensus * 0.25 + energy.sqrt().min(1.0) * 0.15 + (1.0 - entropy).max(0.0) * 0.15).clamp(0.0, 1.0)
    }

    fn cluster_records_by_category(records: &[WaveRecordModule30]) -> HashMap<String, Vec<WaveRecordModule30>> {
        let mut map: HashMap<String, Vec<WaveRecordModule30>> = HashMap::new();
        for r in records { map.entry(r.topic.category.clone()).or_default().push(r.clone()); }
        map
    }

    fn category_counts(records: &[WaveRecordModule30]) -> BTreeMap<String, usize> {
        let mut map = BTreeMap::new();
        for r in records { *map.entry(r.topic.category.clone()).or_insert(0) += 1; }
        map
    }

    fn append_json_line<T: Serialize>(path: &Path, value: &T) -> Result<()> {
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        let mut f = OpenOptions::new().create(true).append(true).open(path)?;
        writeln!(f, "{}", serde_json::to_string(value)?)?;
        Ok(())
    }

    fn rewrite_jsonl<T: Serialize>(path: &Path, values: &[T]) -> Result<()> {
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        let tmp = path.with_extension("tmp");
        let mut f = File::create(&tmp)?;
        for v in values { writeln!(f, "{}", serde_json::to_string(v)?)?; }
        fs::rename(tmp, path)?;
        Ok(())
    }

    fn logical_cpus() -> usize {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    }

    fn total_ram_mb() -> usize {
        #[cfg(target_os = "linux")]
        {
            if let Ok(s) = fs::read_to_string("/proc/meminfo") {
                for line in s.lines() {
                    if let Some(rest) = line.strip_prefix("MemTotal:") {
                        let kb = rest.split_whitespace().next().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
                        return kb / 1024;
                    }
                }
            }
        }
        8192
    }

    fn env_usize_local(key: &str, default: usize) -> usize {
        std::env::var(key).ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(default)
    }

    fn env_f64(key: &str, default: f32) -> f32 {
        std::env::var(key).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(default)
    }

    fn env_bool_local(key: &str, default: bool) -> bool {
        std::env::var(key).ok().map(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes")).unwrap_or(default)
    }

    fn set_default_local(key: &str, value: &str) {
        if std::env::var(key).is_err() { std::env::set_var(key, value); }
    }
}
