pub mod nilo_autonomous_wave_research_module26 {
    use super::nilo_wave_brain_production_module21 as module21;
    use anyhow::{anyhow, Result};
    use memmap2::Mmap;
    use safetensors::tensor::SafeTensors;
    use serde::{Deserialize, Serialize};
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    use std::fs::{self, File, OpenOptions};
    use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
    use std::path::{Path, PathBuf};
    use std::thread;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct FullTensorConfig {
        pub data_dir: PathBuf,
        pub max_cycles: usize,
        pub forever: bool,
        pub rescan_every_cycles: usize,
        pub target_independence: f32,
        pub sleep_secs_between_cycles: u64,
        pub tensor_sample_bytes: usize,
        pub full_tensor_sweep: bool,
        pub max_tensor_records_per_cycle: usize,
        pub topics_per_cycle: usize,
        pub ram_util: f32,
        pub cpu_util: f32,
    }

    impl FullTensorConfig {
        pub fn from_env(model_dir: &Path) -> Self {
            let data_dir = std::env::var("NILO_WAVE_BRAIN_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|_| model_dir.join("nilo_wave_brain"));
            let max_cycles = env_usize("NILO_AUTO_CYCLES", 100000);
            let forever = env_bool("NILO_FOREVER", true);
            let rescan_every_cycles = env_usize("NILO_RESCAN_EVERY", 1).max(1);
            let target_independence = env_f32("NILO_TARGET_INDEPENDENCE", 0.95);
            let sleep_secs_between_cycles = env_usize("NILO_AUTO_SLEEP_SECS", 5) as u64;
            let tensor_sample_bytes = env_usize("NILO_TENSOR_SAMPLE_BYTES", 2 * 1024 * 1024).max(4096);
            let full_tensor_sweep = env_bool("NILO_FULL_TENSOR_SWEEP", true);
            let max_tensor_records_per_cycle = env_usize("NILO_MAX_TENSOR_RECORDS_PER_CYCLE", 0); // 0 = all remaining
            let topics_per_cycle = env_usize("NILO_TOPICS_PER_CYCLE", 256).max(1);
            let ram_util = env_f32("NILO_RAM_UTIL", 0.72).clamp(0.10, 0.95);
            let cpu_util = env_f32("NILO_CPU_UTIL", 0.90).clamp(0.10, 1.0);
            Self { data_dir, max_cycles, forever, rescan_every_cycles, target_independence, sleep_secs_between_cycles, tensor_sample_bytes, full_tensor_sweep, max_tensor_records_per_cycle, topics_per_cycle, ram_util, cpu_util }
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize, Default)]
    pub struct CoverageReport {
        pub stage: String,
        pub teacher_brains: usize,
        pub tensor_total: usize,
        pub tensor_absorbed: usize,
        pub tensor_coverage_percent: f32,
        pub bytes_total_estimate: u64,
        pub bytes_sampled_or_swept: u64,
        pub byte_coverage_percent: f32,
        pub wave_records: usize,
        pub stable_records: usize,
        pub avg_stability: f32,
        pub topics_stabilized: usize,
        pub dream_experiments: usize,
        pub estimated_independence_percent: f32,
        pub interpretation: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TensorTask {
        pub teacher: String,
        pub file: PathBuf,
        pub tensor_name: String,
        pub shape: Vec<usize>,
        pub dtype: String,
        pub category: String,
        pub estimated_bytes: u64,
        pub fingerprint: String,
    }

    pub struct FullTensorAutonomousRunner {
        model_dir: PathBuf,
        cfg: FullTensorConfig,
        seen_teacher_fingerprints: BTreeSet<String>,
        seen_tensor_fingerprints: BTreeSet<String>,
        topics_done: BTreeSet<String>,
        tensor_total: usize,
        tensor_absorbed: usize,
        bytes_total_estimate: u64,
        bytes_sampled_or_swept: u64,
        topics_stabilized: usize,
        dream_experiments: usize,
    }

    impl FullTensorAutonomousRunner {
        pub fn new(model_dir: impl Into<PathBuf>) -> Self {
            let model_dir = model_dir.into();
            let cfg = FullTensorConfig::from_env(&model_dir);
            Self { model_dir, cfg, seen_teacher_fingerprints: BTreeSet::new(), seen_tensor_fingerprints: BTreeSet::new(), topics_done: BTreeSet::new(), tensor_total: 0, tensor_absorbed: 0, bytes_total_estimate: 0, bytes_sampled_or_swept: 0, topics_stabilized: 0, dream_experiments: 0 }
        }

        pub fn run(&mut self) -> Result<()> {
            fs::create_dir_all(&self.cfg.data_dir)?;
            self.load_seen_state()?;
            let mut cycle = module21::ProductionBrainCycle::boot(&self.model_dir, &self.cfg.data_dir)?;
            self.seen_teacher_fingerprints = teacher_fingerprints(&cycle.teachers);
            self.log_event("boot", &format!("FULL-TENSOR mode. teachers={} hardware={} ram_util={} cpu_util={} sample_bytes={} full_sweep={}", cycle.teachers.len(), cycle.budget.report(), self.cfg.ram_util, self.cfg.cpu_util, self.cfg.tensor_sample_bytes, self.cfg.full_tensor_sweep))?;
            println!("[AUTO-FULL-TENSOR-WAVE] Started. teachers={} data_dir={:?}", cycle.teachers.len(), self.cfg.data_dir);
            println!("[AUTO-FULL-TENSOR-WAVE] This mode is tensor-driven: no fixed seed topics are required.");

            let mut cycle_index = 0usize;
            loop {
                cycle_index += 1;
                if cycle_index > self.cfg.max_cycles && !self.cfg.forever { break; }
                self.write_stage("DISCOVER_AND_EXTRACT")?;

                if cycle_index == 1 || cycle_index % self.cfg.rescan_every_cycles == 0 {
                    let fresh = module21::BrainDiscovery::discover(&self.model_dir)?;
                    let fresh_fps = teacher_fingerprints(&fresh);
                    if fresh_fps != self.seen_teacher_fingerprints {
                        self.log_event("new_brain_or_change", &format!("teacher fingerprint changed old={} new={}", self.seen_teacher_fingerprints.len(), fresh_fps.len()))?;
                        cycle = module21::ProductionBrainCycle::boot(&self.model_dir, &self.cfg.data_dir)?;
                        self.seen_teacher_fingerprints = fresh_fps;
                    }
                }

                let tasks = self.build_tensor_tasks(&cycle.teachers)?;
                self.tensor_total = tasks.len();
                self.bytes_total_estimate = tasks.iter().map(|t| t.estimated_bytes).sum();
                let remaining: Vec<TensorTask> = tasks.into_iter().filter(|t| !self.seen_tensor_fingerprints.contains(&t.fingerprint)).collect();
                let selected: Vec<TensorTask> = if self.cfg.max_tensor_records_per_cycle == 0 { remaining } else { remaining.into_iter().take(self.cfg.max_tensor_records_per_cycle).collect() };
                println!("[AUTO-FULL-TENSOR-WAVE] Cycle {} tensors: total={} new_this_cycle={} absorbed_so_far={}", cycle_index, self.tensor_total, selected.len(), self.tensor_absorbed);

                let mut absorbed_now = 0usize;
                for task in &selected {
                    match self.absorb_tensor_task(task, &mut cycle.store) {
                        Ok(bytes) => {
                            self.seen_tensor_fingerprints.insert(task.fingerprint.clone());
                            self.tensor_absorbed += 1;
                            self.bytes_sampled_or_swept = self.bytes_sampled_or_swept.saturating_add(bytes);
                            absorbed_now += 1;
                            if absorbed_now % 50 == 0 { self.persist_seen_state()?; self.write_status_markdown(cycle_index, "EXTRACTING", &cycle)?; }
                        }
                        Err(e) => self.log_event("tensor_absorb_failed", &format!("{} :: {}", task.fingerprint, e))?,
                    }
                }
                self.persist_seen_state()?;
                self.log_event("tensor_absorb_cycle", &format!("cycle={} absorbed_now={} total_absorbed={} tensor_total={}", cycle_index, absorbed_now, self.tensor_absorbed, self.tensor_total))?;

                self.write_stage("TOPIC_GENERATION")?;
                let topics = self.generate_tensor_topics(&cycle, self.cfg.topics_per_cycle)?;
                println!("[AUTO-FULL-TENSOR-WAVE] Cycle {} dynamic topics={}", cycle_index, topics.len());

                self.write_stage("TEACHER_ANALYSIS_AND_STABILIZATION")?;
                let mut stabilized_now = 0usize;
                for topic in topics {
                    if self.topics_done.contains(&topic) { continue; }
                    let prompt = format!("این موضوع از روی tensorهای واقعی مدل استخراج شده است. تحلیل دقیق، روابط دانشی، محدودیت‌ها و آزمون‌های اعتبارسنجی بده: {}", topic);
                    if let Err(e) = cycle.ask(&prompt) { self.log_event("teacher_query_failed", &format!("{} :: {}", topic, e))?; }
                    match cycle.stabilize(&topic) {
                        Ok(res) => {
                            self.topics_done.insert(topic.clone());
                            if res.accepted { self.topics_stabilized += 1; stabilized_now += 1; }
                            self.log_event("topic_stabilized", &format!("accepted={} stability={:.3} topic={}", res.accepted, res.final_stability, topic))?;
                        }
                        Err(e) => self.log_event("stabilize_failed", &format!("{} :: {}", topic, e))?,
                    }
                }
                self.persist_seen_state()?;
                self.log_event("stabilization_cycle", &format!("cycle={} stabilized_now={} total_topics_stabilized={}", cycle_index, stabilized_now, self.topics_stabilized))?;

                self.write_stage("DREAM_AND_MEDITATION")?;
                match cycle.dream_and_research() {
                    Ok(exps) => { self.dream_experiments += exps.len(); self.log_event("dream_cycle", &format!("experiments_now={} total={}", exps.len(), self.dream_experiments))?; }
                    Err(e) => self.log_event("dream_cycle_failed", &e.to_string())?,
                }

                let report = self.coverage_report("MONITORING", &cycle)?;
                println!("[AUTO-FULL-TENSOR-WAVE] Cycle {} tensor_coverage={:.1}% byte_coverage={:.1}% independence={:.1}% records={} stable={} avg_stability={:.3}", cycle_index, report.tensor_coverage_percent, report.byte_coverage_percent, report.estimated_independence_percent, report.wave_records, report.stable_records, report.avg_stability);
                self.write_status_markdown(cycle_index, "MONITORING", &cycle)?;

                if report.estimated_independence_percent >= self.cfg.target_independence * 100.0 && report.tensor_coverage_percent >= 99.0 {
                    self.log_event("target_reached", &format!("independence={:.1}% tensor_coverage={:.1}%", report.estimated_independence_percent, report.tensor_coverage_percent))?;
                    if !self.cfg.forever { break; }
                    self.write_stage("TARGET_REACHED_MONITORING_NEW_BRAINS")?;
                }
                thread::sleep(Duration::from_secs(self.cfg.sleep_secs_between_cycles));
            }
            Ok(())
        }

        fn build_tensor_tasks(&self, teachers: &[module21::TeacherBrain]) -> Result<Vec<TensorTask>> {
            let mut tasks = Vec::new();
            for teacher in teachers {
                for file in &teacher.weight_files {
                    if file.extension().and_then(|s| s.to_str()).map(|e| e.eq_ignore_ascii_case("safetensors")).unwrap_or(false) {
                        match list_safetensor_tasks(teacher, file) {
                            Ok(mut t) => tasks.append(&mut t),
                            Err(e) => self.log_event("safetensor_manifest_failed", &format!("{:?}: {}", file, e))?,
                        }
                    } else if file.extension().and_then(|s| s.to_str()).map(|e| e.eq_ignore_ascii_case("gguf")).unwrap_or(false) {
                        tasks.push(TensorTask { teacher: teacher.name.clone(), file: file.clone(), tensor_name: "gguf_file_chunked_scan".into(), shape: vec![file.metadata().map(|m| m.len() as usize).unwrap_or(0)], dtype: "GGUF".into(), category: "gguf".into(), estimated_bytes: file.metadata().map(|m| m.len()).unwrap_or(0), fingerprint: format!("{}::{}::gguf", teacher.name, file.display()) });
                    }
                }
            }
            tasks.sort_by(|a, b| a.fingerprint.cmp(&b.fingerprint));
            Ok(tasks)
        }

        fn absorb_tensor_task(&self, task: &TensorTask, store: &mut module21::WaveBrainStore) -> Result<u64> {
            let data = if task.dtype == "GGUF" {
                sample_file_bytes(&task.file, self.cfg.tensor_sample_bytes, self.cfg.full_tensor_sweep)?.0
            } else {
                sample_safetensor_tensor_bytes(&task.file, &task.tensor_name, self.cfg.tensor_sample_bytes, self.cfg.full_tensor_sweep)?.0
            };
            let samples = bytes_to_wave_samples_module26(&data, 512);
            let stability = estimate_stability_module26(&samples);
            let energy = wave_energy_module26(&samples);
            let topic = format!("{} | {} | {:?} | dtype={} | category={}", task.teacher, task.tensor_name, task.shape, task.dtype, task.category);
            let rec = module21::WaveRecord { id: 0, source: task.file.to_string_lossy().to_string(), topic, dims: samples.len(), energy, stability, samples, created_unix: now_unix() };
            store.append(rec)?;
            Ok(data.len() as u64)
        }

        fn generate_tensor_topics(&self, cycle: &module21::ProductionBrainCycle, limit: usize) -> Result<Vec<String>> {
            let index_path = self.cfg.data_dir.join("nilo_wave_brain.index.jsonl");
            let text = fs::read_to_string(&index_path).unwrap_or_default();
            let mut by_category: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for line in text.lines().rev().take(20000) {
                if let Ok(rec) = serde_json::from_str::<module21::WaveRecord>(line) {
                    let cat = infer_category_from_topic(&rec.topic);
                    by_category.entry(cat).or_default().push(rec.topic);
                }
            }
            let mut topics = BTreeSet::new();
            for teacher in &cycle.teachers {
                topics.insert(format!("نقشه کامل دانش استخراج‌شده از tensorهای مغز {} و نسبت آن با پاسخ مستقل موجی", teacher.name));
            }
            for (cat, vals) in by_category {
                topics.insert(format!("تحلیل جامع دسته tensor {} بر اساس {} موج ثبت‌شده", cat, vals.len()));
                for v in vals.into_iter().take(16) { topics.insert(format!("تحلیل و تثبیت موضوع tensor واقعی: {}", v)); }
            }
            Ok(topics.into_iter().filter(|t| !self.topics_done.contains(t)).take(limit).collect())
        }

        fn coverage_report(&self, stage: &str, _cycle: &module21::ProductionBrainCycle) -> Result<CoverageReport> {
            let mut wave_records = 0usize;
            let mut stable_records = 0usize;
            let mut stability_sum = 0.0f32;
            let index = self.cfg.data_dir.join("nilo_wave_brain.index.jsonl");
            if index.exists() {
                let f = File::open(index)?;
                for line in BufReader::new(f).lines().flatten() {
                    if let Ok(rec) = serde_json::from_str::<module21::WaveRecord>(&line) {
                        wave_records += 1;
                        stability_sum += rec.stability;
                        if rec.stability >= 0.72 { stable_records += 1; }
                    }
                }
            }
            let avg_stability = if wave_records > 0 { stability_sum / wave_records as f32 } else { 0.0 };
            let stable_ratio = if wave_records > 0 { stable_records as f32 / wave_records as f32 } else { 0.0 };
            let tensor_coverage = if self.tensor_total > 0 { 100.0 * self.seen_tensor_fingerprints.len() as f32 / self.tensor_total as f32 } else { 0.0 };
            let byte_coverage = if self.bytes_total_estimate > 0 { 100.0 * (self.bytes_sampled_or_swept as f32 / self.bytes_total_estimate as f32).min(1.0) } else { 0.0 };
            let record_score = ((wave_records as f32).ln_1p() / 13.0).clamp(0.0, 1.0);
            let topic_score = (self.topics_stabilized as f32 / (self.tensor_total.max(100) as f32)).clamp(0.0, 1.0);
            let coverage_score = (tensor_coverage / 100.0).clamp(0.0, 1.0);
            let independence = 100.0 * (0.25 * stable_ratio + 0.22 * avg_stability + 0.20 * record_score + 0.20 * coverage_score + 0.13 * topic_score).clamp(0.0, 0.985);
            let interpretation = if independence < 30.0 { "مرحله استخراج/خام؛ هنوز وابستگی زیاد به مغز معلم دارد." }
                else if independence < 60.0 { "مرحله تثبیت متوسط؛ پاسخ مستقل برای بخشی از tensor-topicها ممکن است." }
                else if independence < 85.0 { "استقلال خوب؛ بیشتر tensor-topicهای جذب‌شده قابل بازیابی موجی هستند." }
                else { "استقلال بالا؛ همچنان برای پاسخ‌های حساس اعتبارسنجی معلم توصیه می‌شود." }.to_string();
            Ok(CoverageReport { stage: stage.into(), teacher_brains: self.seen_teacher_fingerprints.len(), tensor_total: self.tensor_total, tensor_absorbed: self.seen_tensor_fingerprints.len(), tensor_coverage_percent: tensor_coverage, bytes_total_estimate: self.bytes_total_estimate, bytes_sampled_or_swept: self.bytes_sampled_or_swept, byte_coverage_percent: byte_coverage, wave_records, stable_records, avg_stability, topics_stabilized: self.topics_stabilized, dream_experiments: self.dream_experiments, estimated_independence_percent: independence, interpretation })
        }

        fn write_status_markdown(&self, cycle_index: usize, stage: &str, cycle: &module21::ProductionBrainCycle) -> Result<()> {
            let r = self.coverage_report(stage, cycle)?;
            let p = self.cfg.data_dir.join("autonomous_status.md");
            let mut s = String::new();
            s.push_str("# Nilo Full-Tensor Autonomous Wave Brain Status\n\n");
            s.push_str(&format!("Stage: {}\n\n", r.stage));
            s.push_str(&format!("Last cycle: {}\n\n", cycle_index));
            s.push_str(&format!("Teacher brains: {}\n\n", r.teacher_brains));
            s.push_str(&format!("Tensor coverage: {:.2}% ({}/{})\n\n", r.tensor_coverage_percent, r.tensor_absorbed, r.tensor_total));
            s.push_str(&format!("Byte coverage estimate: {:.2}% ({} / {} bytes sampled-or-swept)\n\n", r.byte_coverage_percent, r.bytes_sampled_or_swept, r.bytes_total_estimate));
            s.push_str(&format!("Wave records: {}\n\n", r.wave_records));
            s.push_str(&format!("Stable records: {}\n\n", r.stable_records));
            s.push_str(&format!("Average stability: {:.3}\n\n", r.avg_stability));
            s.push_str(&format!("Topics stabilized: {}\n\n", r.topics_stabilized));
            s.push_str(&format!("Dream experiments: {}\n\n", r.dream_experiments));
            s.push_str(&format!("Estimated independence: {:.1}%\n\n", r.estimated_independence_percent));
            s.push_str(&format!("Interpretation: {}\n\n", r.interpretation));
            s.push_str("## Resource intent\n\n");
            s.push_str(&format!("- RAM utilization target: {:.0}%\n", self.cfg.ram_util * 100.0));
            s.push_str(&format!("- CPU utilization target: {:.0}%\n", self.cfg.cpu_util * 100.0));
            s.push_str(&format!("- Tensor sample bytes: {}\n", self.cfg.tensor_sample_bytes));
            s.push_str(&format!("- Full tensor sweep: {}\n", self.cfg.full_tensor_sweep));
            fs::write(p, s)?;
            Ok(())
        }

        fn write_stage(&self, stage: &str) -> Result<()> { self.log_event("stage", stage) }

        fn log_event(&self, event: &str, message: &str) -> Result<()> {
            fs::create_dir_all(&self.cfg.data_dir)?;
            let path = self.cfg.data_dir.join("autonomous_events.jsonl");
            let obj = serde_json::json!({"ts": chrono::Utc::now().to_rfc3339(), "event": event, "message": message});
            let mut f = OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(f, "{}", obj)?;
            Ok(())
        }

        fn state_path(&self) -> PathBuf { self.cfg.data_dir.join("full_tensor_seen_state.json") }

        fn load_seen_state(&mut self) -> Result<()> {
            let p = self.state_path();
            if !p.exists() { return Ok(()); }
            let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(p)?)?;
            if let Some(arr) = v.get("seen_tensors").and_then(|x| x.as_array()) { self.seen_tensor_fingerprints = arr.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect(); }
            if let Some(arr) = v.get("topics_done").and_then(|x| x.as_array()) { self.topics_done = arr.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect(); }
            self.tensor_absorbed = self.seen_tensor_fingerprints.len();
            self.topics_stabilized = self.topics_done.len();
            self.bytes_sampled_or_swept = v.get("bytes_sampled_or_swept").and_then(|x| x.as_u64()).unwrap_or(0);
            self.dream_experiments = v.get("dream_experiments").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            Ok(())
        }

        fn persist_seen_state(&self) -> Result<()> {
            let obj = serde_json::json!({
                "seen_tensors": self.seen_tensor_fingerprints.iter().collect::<Vec<_>>(),
                "topics_done": self.topics_done.iter().collect::<Vec<_>>(),
                "bytes_sampled_or_swept": self.bytes_sampled_or_swept,
                "dream_experiments": self.dream_experiments,
                "updated": chrono::Utc::now().to_rfc3339(),
            });
            fs::write(self.state_path(), serde_json::to_string_pretty(&obj)?)?;
            Ok(())
        }
    }

    fn list_safetensor_tasks(teacher: &module21::TeacherBrain, file: &Path) -> Result<Vec<TensorTask>> {
        let f = File::open(file)?;
        let mmap = unsafe { Mmap::map(&f)? };
        let st = SafeTensors::deserialize(&mmap)?;
        let mut out = Vec::new();
        for (name, view) in st.tensors() {
            let shape: Vec<usize> = view.shape().iter().map(|d| *d as usize).collect();
            let dtype = format!("{:?}", view.dtype());
            let elem_size = dtype_size(&dtype) as u64;
            let estimated = shape.iter().fold(1u64, |acc, d| acc.saturating_mul(*d as u64)).saturating_mul(elem_size);
            let category = categorize_tensor(&name);
            let fingerprint = format!("{}::{}::{}::{:?}::{}", teacher.name, file.display(), name, shape, dtype);
            out.push(TensorTask { teacher: teacher.name.clone(), file: file.to_path_buf(), tensor_name: name, shape, dtype, category, estimated_bytes: estimated, fingerprint });
        }
        Ok(out)
    }

    fn sample_safetensor_tensor_bytes(file: &Path, tensor_name: &str, max_bytes: usize, full_sweep: bool) -> Result<(Vec<u8>, u64)> {
        let f = File::open(file)?;
        let mmap = unsafe { Mmap::map(&f)? };
        let st = SafeTensors::deserialize(&mmap)?;
        let view = st.tensor(tensor_name)?;
        let data = view.data();
        if full_sweep && data.len() <= max_bytes.saturating_mul(64) {
            return Ok((data.to_vec(), data.len() as u64));
        }
        Ok((sample_bytes_strided(data, max_bytes), data.len() as u64))
    }

    fn sample_file_bytes(file: &Path, max_bytes: usize, full_sweep: bool) -> Result<(Vec<u8>, u64)> {
        let mut f = File::open(file)?;
        let len = f.metadata()?.len();
        if full_sweep && len <= (max_bytes as u64).saturating_mul(64) {
            let mut buf = Vec::new();
            f.read_to_end(&mut buf)?;
            return Ok((buf, len));
        }
        let mut all = Vec::new();
        let segments = 64u64;
        for i in 0..segments {
            if all.len() >= max_bytes { break; }
            let off = len.saturating_mul(i) / segments;
            f.seek(SeekFrom::Start(off))?;
            let take = ((max_bytes / segments as usize).max(4096)).min(max_bytes - all.len());
            let mut buf = vec![0u8; take];
            let n = f.read(&mut buf)?;
            buf.truncate(n);
            all.extend(buf);
        }
        Ok((all, len))
    }

    fn sample_bytes_strided(data: &[u8], max_bytes: usize) -> Vec<u8> {
        if data.len() <= max_bytes { return data.to_vec(); }
        let mut out = Vec::with_capacity(max_bytes);
        let stride = (data.len() / max_bytes).max(1);
        let mut i = 0usize;
        while i < data.len() && out.len() < max_bytes { out.push(data[i]); i = i.saturating_add(stride); }
        out
    }

    fn bytes_to_wave_samples_module26(bytes: &[u8], dims: usize) -> Vec<f32> {
        if dims == 0 { return Vec::new(); }
        let mut samples = vec![0f32; dims];
        if bytes.is_empty() { return samples; }
        for (i, b) in bytes.iter().enumerate() {
            let idx = i % dims;
            let x = (*b as f32 - 127.5) / 127.5;
            let phase = ((i as f32 * 0.000_977).sin() + (i as f32 * 0.000_311).cos()) * 0.5;
            samples[idx] += x * phase;
        }
        let norm = (bytes.len() as f32 / dims as f32).max(1.0);
        for v in &mut samples { *v = (*v / norm).clamp(-4.0, 4.0); }
        smooth_wave_module26(&mut samples);
        samples
    }

    fn wave_energy_module26(w: &[f32]) -> f32 { if w.is_empty() { 0.0 } else { w.iter().map(|x| x * x).sum::<f32>() / w.len() as f32 } }

    fn estimate_stability_module26(w: &[f32]) -> f32 {
        if w.len() < 4 { return 0.0; }
        let energy = wave_energy_module26(w).sqrt().min(1.0);
        let mut rough = 0.0f32;
        for i in 1..w.len() { rough += (w[i] - w[i-1]).abs(); }
        rough /= (w.len() - 1) as f32;
        (0.55 + 0.35 * (1.0 / (1.0 + rough)) + 0.10 * energy).clamp(0.0, 0.99)
    }

    fn smooth_wave_module26(w: &mut [f32]) {
        if w.len() < 3 { return; }
        let old = w.to_vec();
        for i in 1..w.len()-1 { w[i] = old[i-1] * 0.20 + old[i] * 0.60 + old[i+1] * 0.20; }
    }

    fn categorize_tensor(name: &str) -> String {
        let n = name.to_lowercase();
        if n.contains("router") { "moe_router" }
        else if n.contains("expert") || n.contains("gate_up") || n.contains("down_proj") { "moe_expert" }
        else if n.contains("q_proj") || n.contains("k_proj") || n.contains("v_proj") || n.contains("o_proj") || n.contains("attn") || n.contains("qkv") { "attention" }
        else if n.contains("embed") || n.contains("unembed") || n.contains("lm_head") { "embedding_logits" }
        else if n.contains("norm") || n.contains("rms") || n.contains("layernorm") { "normalization" }
        else if n.contains("scale") || n.contains("block") || n.contains("quant") { "quantization" }
        else if n.contains("mlp") || n.contains("gate") || n.contains("up_proj") { "mlp" }
        else { "general" }.to_string()
    }

    fn infer_category_from_topic(topic: &str) -> String {
        for c in ["moe_router", "moe_expert", "attention", "embedding_logits", "normalization", "quantization", "mlp", "general"] {
            if topic.contains(c) { return c.to_string(); }
        }
        categorize_tensor(topic)
    }

    fn dtype_size(dtype: &str) -> usize {
        match dtype {
            "F64" => 8,
            "F32" => 4,
            "F16" | "BF16" => 2,
            "U8" | "I8" | "BOOL" => 1,
            "U32" | "I32" => 4,
            "U64" | "I64" => 8,
            _ => 1,
        }
    }

    fn teacher_fingerprints(teachers: &[module21::TeacherBrain]) -> BTreeSet<String> {
        teachers.iter().map(|t| {
            let mut s = format!("{}:{:?}:{}", t.name, t.kind, t.weight_files.len());
            for p in &t.weight_files { s.push_str(&format!(":{}", p.to_string_lossy())); }
            s
        }).collect()
    }

    fn env_usize(name: &str, default: usize) -> usize { nilo_core::env_usize(name, default) }
    fn env_bool(name: &str, default: bool) -> bool { nilo_core::env_bool_default(name, default) }
    fn env_f32(name: &str, default: f32) -> f32 { std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default) }
    fn now_unix() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }

    pub fn run_autonomous(model_dir: &Path) -> Result<()> {
        if !model_dir.exists() { return Err(anyhow!("model_dir not found: {:?}", model_dir)); }
        let mut runner = FullTensorAutonomousRunner::new(model_dir);
        runner.run()
    }
}
