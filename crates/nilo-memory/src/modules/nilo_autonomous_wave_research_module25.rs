pub mod nilo_autonomous_wave_research_module25 {
    use super::nilo_wave_brain_production_module21 as module21;
    use anyhow::{anyhow, Result};
    use serde::{Deserialize, Serialize};
    use std::collections::{BTreeSet, HashMap};
    use std::fs::{self, OpenOptions};
    use std::io::{BufRead, BufReader, Write};
    use std::path::{Path, PathBuf};
    use std::thread;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct AutonomousConfig {
        pub data_dir: PathBuf,
        pub max_cycles: usize,
        pub forever: bool,
        pub rescan_every_cycles: usize,
        pub topics_per_cycle: usize,
        pub target_independence: f32,
        pub sleep_secs_between_cycles: u64,
    }

    impl AutonomousConfig {
        pub fn from_env(model_dir: &Path) -> Self {
            let data_dir = std::env::var("NILO_WAVE_BRAIN_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|_| model_dir.join("nilo_wave_brain"));
            let max_cycles = std::env::var("NILO_AUTO_CYCLES").ok().and_then(|v| v.parse().ok()).unwrap_or(100000);
            let forever = std::env::var("NILO_FOREVER").ok().map(|v| v == "1" || v.eq_ignore_ascii_case("true")).unwrap_or(true);
            let rescan_every_cycles = std::env::var("NILO_RESCAN_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(2).max(1);
            let topics_per_cycle = std::env::var("NILO_TOPICS_PER_CYCLE").ok().and_then(|v| v.parse().ok()).unwrap_or(64).max(1);
            let target_independence = std::env::var("NILO_TARGET_INDEPENDENCE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.95);
            let sleep_secs_between_cycles = std::env::var("NILO_AUTO_SLEEP_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
            Self { data_dir, max_cycles, forever, rescan_every_cycles, topics_per_cycle, target_independence, sleep_secs_between_cycles }
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize, Default)]
    pub struct IndependenceReport {
        pub wave_records: usize,
        pub stable_records: usize,
        pub avg_stability: f32,
        pub teacher_brains: usize,
        pub executable_teachers: usize,
        pub topics_stabilized: usize,
        pub dream_experiments: usize,
        pub estimated_independence_percent: f32,
        pub interpretation: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct CycleReport {
        pub cycle: usize,
        pub created_unix: u64,
        pub teacher_brains: usize,
        pub topics: Vec<String>,
        pub stabilized: usize,
        pub dream_experiments: usize,
        pub independence: IndependenceReport,
        pub notes: Vec<String>,
    }

    pub struct AutonomousWaveResearchRunner {
        model_dir: PathBuf,
        cfg: AutonomousConfig,
        seen_teacher_fingerprints: BTreeSet<String>,
    }

    impl AutonomousWaveResearchRunner {
        pub fn new(model_dir: impl Into<PathBuf>) -> Self {
            let model_dir = model_dir.into();
            let cfg = AutonomousConfig::from_env(&model_dir);
            Self { model_dir, cfg, seen_teacher_fingerprints: BTreeSet::new() }
        }

        pub fn run(&mut self) -> Result<()> {
            fs::create_dir_all(&self.cfg.data_dir)?;
            let mut cycle = module21::ProductionBrainCycle::boot(&self.model_dir, &self.cfg.data_dir)?;
            println!("[AUTO-FULL-TENSOR-WAVE] Hardware: {}", cycle.budget.report());
            println!("[AUTO-FULL-TENSOR-WAVE] Data dir: {:?}", self.cfg.data_dir);
            println!("[AUTO-FULL-TENSOR-WAVE] Discovered {} teacher brain(s).", cycle.teachers.len());

            let absorb_summary = cycle.absorb_all_teacher_brains()?;
            println!("[AUTO-FULL-TENSOR-WAVE] Initial absorption: {}", absorb_summary);
            self.seen_teacher_fingerprints = teacher_fingerprints(&cycle.teachers);

            let mut total_topics_stabilized = 0usize;
            let mut total_dreams = 0usize;
            let mut cycle_index = 0usize;
            loop {
                cycle_index += 1;
                if cycle_index > self.cfg.max_cycles && !self.cfg.forever { break; }

                let mut notes = Vec::new();
                if cycle_index % self.cfg.rescan_every_cycles == 0 {
                    let fresh = module21::BrainDiscovery::discover(&self.model_dir)?;
                    let fresh_fingerprints = teacher_fingerprints(&fresh);
                    if fresh_fingerprints != self.seen_teacher_fingerprints {
                        notes.push(format!("New/changed teacher brains detected: old={} new={}", self.seen_teacher_fingerprints.len(), fresh_fingerprints.len()));
                        println!("[AUTO-FULL-TENSOR-WAVE] {}", notes.last().unwrap());
                        cycle = module21::ProductionBrainCycle::boot(&self.model_dir, &self.cfg.data_dir)?;
                        let reabsorb = cycle.absorb_all_teacher_brains()?;
                        notes.push(format!("Re-absorption after model change: {}", reabsorb));
                        self.seen_teacher_fingerprints = fresh_fingerprints;
                    }
                }

                let topics = self.generate_topics(&cycle, self.cfg.topics_per_cycle, cycle_index);
                println!("[AUTO-FULL-TENSOR-WAVE] Cycle {} topics: {}", cycle_index, topics.join(" | "));
                let mut stabilized_this_cycle = 0usize;
                for topic in &topics {
                    let teacher_prompt = format!(
                        "موضوع پژوهشی زیر را تحلیل کن، نکات کلیدی، روابط علمی، و سوالات باز را بده. سپس خلاصه آموزشی کوتاه بنویس: {}",
                        topic
                    );
                    match cycle.ask(&teacher_prompt) {
                        Ok(answer) => notes.push(format!("teacher-analysis:{}:{} bytes", topic, answer.len())),
                        Err(e) => notes.push(format!("teacher-analysis-failed:{}:{}", topic, e)),
                    }
                    match cycle.stabilize(topic) {
                        Ok(result) => {
                            if result.accepted { stabilized_this_cycle += 1; }
                            notes.push(format!("stabilized:{} stability={:.3} accepted={}", topic, result.final_stability, result.accepted));
                        }
                        Err(e) => notes.push(format!("stabilize-failed:{}:{}", topic, e)),
                    }
                }
                total_topics_stabilized += stabilized_this_cycle;

                let dreams = match cycle.dream_and_research() {
                    Ok(exps) => {
                        total_dreams += exps.len();
                        notes.push(format!("dream-experiments={}", exps.len()));
                        exps.len()
                    }
                    Err(e) => {
                        notes.push(format!("dream-cycle-failed:{}", e));
                        0
                    }
                };

                let independence = self.estimate_independence(cycle.teachers.len(), cycle.teachers.iter().filter(|t| t.can_answer()).count(), total_topics_stabilized, total_dreams)?;
                println!(
                    "[AUTO-FULL-TENSOR-WAVE] Cycle {} independence={:.1}% records={} stable={} avg_stability={:.3}",
                    cycle_index,
                    independence.estimated_independence_percent,
                    independence.wave_records,
                    independence.stable_records,
                    independence.avg_stability,
                );
                let report = CycleReport {
                    cycle: cycle_index,
                    created_unix: now_unix(),
                    teacher_brains: cycle.teachers.len(),
                    topics,
                    stabilized: stabilized_this_cycle,
                    dream_experiments: dreams,
                    independence: independence.clone(),
                    notes,
                };
                self.persist_cycle_report(&report)?;
                self.write_status_markdown(&report)?;

                if independence.estimated_independence_percent >= self.cfg.target_independence * 100.0 {
                    println!("[AUTO-FULL-TENSOR-WAVE] Target independence reached: {:.1}%", independence.estimated_independence_percent);
                    if !self.cfg.forever { break; }
                }
                thread::sleep(Duration::from_secs(self.cfg.sleep_secs_between_cycles));
            }
            println!("[AUTO-FULL-TENSOR-WAVE] Finished. See {:?}", self.cfg.data_dir.join("autonomous_status.md"));
            Ok(())
        }

        fn generate_topics(&self, cycle: &module21::ProductionBrainCycle, limit: usize, cycle_index: usize) -> Vec<String> {
            let mut topics = BTreeSet::new();
            let components = [
                "embedding/unembedding", "attention q/k/v/o", "RoPE و positional encoding", "RMSNorm/layernorm",
                "MLP gate/up/down", "MoE router", "expert dispatch", "quant blocks", "scales و dequant",
                "tokenizer و vocabulary", "context window", "KV-cache", "sampling و decoding", "safety و refusal",
                "reasoning traces", "language transfer", "math reasoning", "code generation", "memory compression",
                "wave stability", "dream synthesis", "self-audit", "scientific validation",
            ];
            for teacher in &cycle.teachers {
                topics.insert(format!("ساختار کلی، قابلیت‌ها و محدودیت‌های مدل {}", teacher.name));
                topics.insert(format!("نقشه دانش مدل {} از روی config، tokenizer و tensor manifest", teacher.name));
                for c in &components { topics.insert(format!("{} در مغز {}", c, teacher.name)); }
                for wf in teacher.weight_files.iter().take(256) {
                    let fname = wf.file_name().and_then(|s| s.to_str()).unwrap_or("weights");
                    topics.insert(format!("تحلیل موجی فایل وزن {} در {}", fname, teacher.name));
                    topics.insert(format!("استخراج روابط دانشی از tensorهای {} در {}", fname, teacher.name));
                    if fname.contains("router") || fname.contains("gate") { topics.insert(format!("تحلیل عمیق router/gate و expert selection در {}", teacher.name)); }
                    if fname.contains("attn") || fname.contains("q_proj") || fname.contains("k_proj") || fname.contains("v_proj") || fname.contains("o_proj") { topics.insert(format!("تحلیل attention، heads و مسیر QKV در {}", teacher.name)); }
                    if fname.contains("embed") || fname.contains("lm_head") || fname.contains("unembedding") { topics.insert(format!("تحلیل embedding، vocabulary و خروجی logits در {}", teacher.name)); }
                    if fname.contains("blocks") || fname.contains("scales") { topics.insert(format!("تحلیل quantization blocks/scales و بازسازی تقریبی وزن در {}", teacher.name)); }
                }
            }
            let seeds = [
                "ریاضیات پایه، جبر، هندسه، احتمال و منطق استدلال",
                "فیزیک کلاسیک، موج، میدان، انرژی و تانسور",
                "زبان، معناشناسی، حافظه بلندمدت و بازیابی مفهومی",
                "برنامه‌نویسی Rust، ایمنی حافظه، async، mmap و بهینه‌سازی سیستم",
                "معماری transformer، attention، residual stream و normalization",
                "معماری MoE، router، expert routing، load balancing و top-k gating",
                "فشرده‌سازی دانش تانسوری به حافظه موجی و شاخص بازیابی",
                "اخلاق، ایمنی، اعتبارسنجی علمی و تشخیص hallucination",
                "خواب مصنوعی، مدیتیشن، consolidation و تولید فرضیه خلاقانه",
                "خودبازبینی کد، تشخیص نقص، patch generation و rollback امن",
                "طراحی آزمایش علمی برای تایید فرضیه‌های تولیدشده توسط مغز موجی",
                "مقایسه پاسخ مستقل موجی با پاسخ teacher brain و اندازه‌گیری استقلال",
                "ساخت curriculum خودکار برای پوشش همه حوزه‌های دانش مدل",
                "تشخیص موضوعات ناشناخته و درخواست مشورت از مغزهای معلم",
                "ترکیب دانش چند مغز و حل تعارض بین پاسخ‌ها",
            ];
            for s in seeds { topics.insert(s.to_string()); }
            let all: Vec<String> = topics.into_iter().collect();
            if all.is_empty() { return Vec::new(); }
            let start = ((cycle_index.saturating_sub(1)) * limit) % all.len();
            (0..limit.min(all.len())).map(|i| all[(start + i) % all.len()].clone()).collect()
        }

        fn estimate_independence(&self, teacher_brains: usize, executable_teachers: usize, topics_stabilized: usize, dream_experiments: usize) -> Result<IndependenceReport> {
            let index = self.cfg.data_dir.join("nilo_wave_brain.index.jsonl");
            let mut wave_records = 0usize;
            let mut stable_records = 0usize;
            let mut stability_sum = 0.0f32;
            if index.exists() {
                let f = fs::File::open(&index)?;
                let reader = BufReader::new(f);
                for line in reader.lines().flatten() {
                    if line.trim().is_empty() { continue; }
                    if let Ok(rec) = serde_json::from_str::<module21::WaveRecord>(&line) {
                        wave_records += 1;
                        stability_sum += rec.stability;
                        if rec.stability >= 0.72 { stable_records += 1; }
                    }
                }
            }
            let avg_stability = if wave_records > 0 { stability_sum / wave_records as f32 } else { 0.0 };
            let stable_ratio = if wave_records > 0 { stable_records as f32 / wave_records as f32 } else { 0.0 };
            let record_score = ((wave_records as f32).ln_1p() / 12.0).clamp(0.0, 1.0);
            let topic_score = (topics_stabilized as f32 / 100.0).clamp(0.0, 1.0);
            let dream_score = (dream_experiments as f32 / 100.0).clamp(0.0, 1.0);
            let teacher_penalty = if executable_teachers == 0 { 0.72 } else { 1.0 };
            let independence = 100.0 * teacher_penalty * (
                0.35 * stable_ratio +
                0.25 * avg_stability.clamp(0.0, 1.0) +
                0.20 * record_score +
                0.12 * topic_score +
                0.08 * dream_score
            ).clamp(0.0, 0.98);
            let interpretation = if independence < 25.0 {
                "وابستگی زیاد به مغزهای معلم؛ حافظه موجی هنوز بیشتر خام/اکتشافی است."
            } else if independence < 55.0 {
                "استقلال متوسط؛ مغز موجی برای بعضی موضوعات می‌تواند بازیابی اولیه انجام دهد."
            } else if independence < 80.0 {
                "استقلال خوب؛ مغز موجی بخش بزرگی از موضوعات تثبیت‌شده را می‌تواند بدون پرسش مستقیم بازیابی کند."
            } else {
                "استقلال بالا؛ با این حال برای پاسخ‌های حساس هنوز اعتبارسنجی با معلم توصیه می‌شود."
            }.to_string();
            Ok(IndependenceReport { wave_records, stable_records, avg_stability, teacher_brains, executable_teachers, topics_stabilized, dream_experiments, estimated_independence_percent: independence, interpretation })
        }

        fn persist_cycle_report(&self, report: &CycleReport) -> Result<()> {
            let path = self.cfg.data_dir.join("autonomous_cycles.jsonl");
            let mut f = OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(f, "{}", serde_json::to_string(report)?)?;
            Ok(())
        }

        fn write_status_markdown(&self, report: &CycleReport) -> Result<()> {
            let p = self.cfg.data_dir.join("autonomous_status.md");
            let mut s = String::new();
            s.push_str("# Nilo Autonomous Wave Brain Status\n\n");
            s.push_str(&format!("Last cycle: {}\n\n", report.cycle));
            s.push_str(&format!("Teacher brains: {}\n\n", report.teacher_brains));
            s.push_str(&format!("Wave records: {}\n\n", report.independence.wave_records));
            s.push_str(&format!("Stable records: {}\n\n", report.independence.stable_records));
            s.push_str(&format!("Average stability: {:.3}\n\n", report.independence.avg_stability));
            s.push_str(&format!("Estimated independence: {:.1}%\n\n", report.independence.estimated_independence_percent));
            s.push_str(&format!("Interpretation: {}\n\n", report.independence.interpretation));
            s.push_str("## Current topics\n");
            for t in &report.topics { s.push_str(&format!("- {}\n", t)); }
            s.push_str("\n## Notes\n");
            for n in &report.notes { s.push_str(&format!("- {}\n", n)); }
            fs::write(p, s)?;
            Ok(())
        }
    }

    fn teacher_fingerprints(teachers: &[module21::TeacherBrain]) -> BTreeSet<String> {
        teachers.iter().map(|t| {
            let mut s = format!("{}:{:?}:{}", t.name, t.kind, t.weight_files.len());
            for p in &t.weight_files { s.push_str(&format!(":{}", p.to_string_lossy())); }
            s
        }).collect()
    }

    fn now_unix() -> u64 {
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
    }

    pub fn run_autonomous(model_dir: &Path) -> Result<()> {
        if !model_dir.exists() { return Err(anyhow!("model_dir not found: {:?}", model_dir)); }
        let mut runner = AutonomousWaveResearchRunner::new(model_dir);
        runner.run()
    }
}
