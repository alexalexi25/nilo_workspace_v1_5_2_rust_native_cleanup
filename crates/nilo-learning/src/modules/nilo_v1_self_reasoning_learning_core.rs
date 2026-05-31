pub mod nilo_v1_self_reasoning_learning_core {
    use super::*;
    use anyhow::{anyhow, Context, Result};
    use rustfft::{num_complex::Complex, FftPlanner};
    use serde::{Deserialize, Serialize};
    use serde_json::{json, Value};
    use std::cmp::Ordering;
    use std::collections::{HashMap, HashSet, VecDeque};
    use std::fs::{self, File, OpenOptions};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::{SystemTime, UNIX_EPOCH};

    const V1_SCHEMA: &str = "v1.3-production-self-wave-brain";

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct V1Config {
        pub schema: String,
        pub brain_root: PathBuf,
        pub memory_path: PathBuf,
        pub index_path: PathBuf,
        pub rejection_path: PathBuf,
        pub contradiction_path: PathBuf,
        pub reasoning_log: PathBuf,
        pub learning_log: PathBuf,
        pub benchmark_log: PathBuf,
        pub replay_log: PathBuf,
        pub manifest_path: PathBuf,
        pub dims: usize,
        pub top_k: usize,
        pub max_memory_scan: usize,
        pub min_confidence_to_store: f32,
        pub min_answer_confidence: f32,
        pub max_record_chars: usize,
        pub allow_web: bool,
        pub allow_shell_fetch: bool,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct WaveMemoryRecord {
        pub schema: String,
        pub id: String,
        pub created_unix: u64,
        pub updated_unix: u64,
        pub source: String,
        pub topic: String,
        pub text: String,
        pub content_hash: u64,
        pub dims: usize,
        pub energy: f32,
        pub stability: f32,
        pub novelty: f32,
        pub trust: f32,
        pub dominant_bins: Vec<usize>,
        pub wave_re: Vec<f32>,
        pub wave_im: Vec<f32>,
        pub confidence: f32,
        pub tags: Vec<String>,
        pub contradictions: Vec<String>,
        pub verified: bool,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct ReasoningTrace {
        pub schema: String,
        pub created_unix: u64,
        pub question: String,
        pub detected_tags: Vec<String>,
        pub plan: Vec<String>,
        pub hypotheses: Vec<String>,
        pub evidence_ids: Vec<String>,
        pub evidence_scores: Vec<f32>,
        pub critique: String,
        pub uncertainty: String,
        pub answer: String,
        pub confidence: f32,
        pub stored_back: bool,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct BenchmarkCase {
        pub question: String,
        pub expected_keywords: Vec<String>,
        pub topic: Option<String>,
    }

    #[derive(Debug, Clone)]
    struct MemoryHit { score: f32, rec: WaveMemoryRecord }

    #[derive(Debug, Clone)]
    struct IngestDecision {
        accept: bool,
        reason: String,
        confidence: f32,
        novelty: f32,
        contradictions: Vec<String>,
    }

    pub struct SelfBrain { pub cfg: V1Config }

    impl V1Config {
        pub fn from_env(model_root: &Path) -> Self {
            let brain_root = env_path_any(&["NILO_V1_BRAIN_ROOT"])
                .unwrap_or_else(|| model_root.join("nilo_wave_brain").join("self_brain_v1"));
            let dims = env_usize_any(&["NILO_V1_DIMS", "NILO_WAVE_DIMS"], 768).max(64);
            let top_k = env_usize_any(&["NILO_V1_TOP_K"], 10).max(1);
            Self {
                schema: V1_SCHEMA.to_string(),
                memory_path: brain_root.join("self_wave_memory.jsonl"),
                index_path: brain_root.join("self_wave_index.jsonl"),
                rejection_path: brain_root.join("self_learning_rejections.jsonl"),
                contradiction_path: brain_root.join("self_contradictions.jsonl"),
                reasoning_log: brain_root.join("self_reasoning_traces.jsonl"),
                learning_log: brain_root.join("self_learning_events.jsonl"),
                benchmark_log: brain_root.join("self_benchmark.jsonl"),
                replay_log: brain_root.join("self_replay.jsonl"),
                manifest_path: brain_root.join("self_brain_manifest_v1.json"),
                max_memory_scan: env_usize_any(&["NILO_V1_MAX_MEMORY_SCAN"], 250_000),
                min_confidence_to_store: env_f32_any(&["NILO_V1_MIN_CONFIDENCE"], 0.48).clamp(0.0, 1.0),
                min_answer_confidence: env_f32_any(&["NILO_V1_MIN_ANSWER_CONFIDENCE"], 0.38).clamp(0.0, 1.0),
                max_record_chars: env_usize_any(&["NILO_V1_MAX_RECORD_CHARS"], 8000).max(512),
                allow_web: env_bool_any(&["NILO_V1_ALLOW_WEB", "NILO_ALLOW_WEB"]),
                allow_shell_fetch: env_bool_any(&["NILO_V1_ALLOW_SHELL_FETCH", "NILO_ALLOW_SHELL_FETCH"]),
                brain_root,
                dims,
                top_k,
            }
        }
    }

    impl SelfBrain {
        pub fn new(model_root: &Path) -> Result<Self> {
            let cfg = V1Config::from_env(model_root);
            fs::create_dir_all(&cfg.brain_root)?;
            Ok(Self { cfg })
        }

        pub fn bootstrap(&self) -> Result<PathBuf> {
            fs::create_dir_all(&self.cfg.brain_root)?;
            self.ensure_files()?;
            self.write_manifest()?;
            self.seed_core_principles()?;
            self.import_previous_frequency_memory_if_available()?;
            self.learn_from_env_sources()?;
            if env_bool_any(&["NILO_V1_REPLAY_ON_BOOT"]) { self.nightly_replay()?; }
            if env_bool_any(&["NILO_V1_BENCH_ON_BOOT"]) { self.run_benchmark_from_env()?; }
            Ok(self.cfg.brain_root.clone())
        }

        fn ensure_files(&self) -> Result<()> {
            for p in [&self.cfg.memory_path, &self.cfg.index_path, &self.cfg.rejection_path, &self.cfg.contradiction_path, &self.cfg.reasoning_log, &self.cfg.learning_log, &self.cfg.benchmark_log, &self.cfg.replay_log] {
                if let Some(parent) = p.parent() { fs::create_dir_all(parent)?; }
                if !p.exists() { File::create(p)?; }
            }
            Ok(())
        }

        fn write_manifest(&self) -> Result<()> {
            let manifest = json!({
                "schema": V1_SCHEMA,
                "created_unix": now_unix(),
                "purpose": "production-grade self-reasoning + self-learning wave brain layer",
                "brain_root": self.cfg.brain_root,
                "memory": self.cfg.memory_path,
                "index": self.cfg.index_path,
                "features": [
                    "wave/vector memory", "dedupe", "contradiction guard", "self critique",
                    "multi-step reasoning", "teacher/file/web ingestion", "nightly replay", "benchmark"
                ],
                "env": {
                    "enable": "NILO_V1_SELF_BRAIN=1",
                    "learn_file": "NILO_V1_LEARN_FILE=/path/file.txt",
                    "learn_dir": "NILO_V1_LEARN_DIR=/path/docs",
                    "learn_urls": "NILO_V1_ALLOW_WEB=1 NILO_V1_LEARN_URLS=https://...",
                    "test_question": "NILO_V1_TEST_QUESTION=...",
                    "replay": "NILO_V1_REPLAY_ON_BOOT=1",
                    "benchmark": "NILO_V1_BENCH_FILE=bench.jsonl NILO_V1_BENCH_ON_BOOT=1"
                },
                "limits": { "dims": self.cfg.dims, "top_k": self.cfg.top_k, "max_memory_scan": self.cfg.max_memory_scan }
            });
            fs::write(&self.cfg.manifest_path, serde_json::to_string_pretty(&manifest)?)?;
            Ok(())
        }

        fn seed_core_principles(&self) -> Result<()> {
            if self.memory_count()? > 0 && !env_bool_any(&["NILO_V1_FORCE_SEED"]) { return Ok(()); }
            let seeds = [
                ("core", "identity", "Nilo self wave brain must answer with evidence, confidence, uncertainty, and refusal to pretend certainty when memory is weak."),
                ("core", "learning_loop", "Production self-learning cycle: ingest trusted data, normalize, detect duplicate and contradiction, encode to wave memory, test recall, replay weak areas, prune low-quality memory."),
                ("core", "reasoning_loop", "Production self-reasoning cycle: understand the question, plan, retrieve memory, build hypotheses, compare evidence, critique, score confidence, answer, and optionally learn from the trace."),
                ("core", "web_safety", "Web learning must prefer trusted sources, avoid blind ingestion, store source, topic, confidence, and mark uncertain knowledge as uncertain."),
                ("core", "teacher_distillation", "Tensor teachers are used as teachers, not permanent dependency. Their answers are distilled into verified compact wave memories and tested before autonomy."),
            ];
            for (src, topic, text) in seeds { let _ = self.learn_text(src, topic, text)?; }
            Ok(())
        }

        pub fn learn_text(&self, source: &str, topic: &str, text: &str) -> Result<Option<WaveMemoryRecord>> {
            let clean = normalize_text(text);
            if clean.chars().count() < 24 { return Ok(None); }
            let hash = stable_hash(&format!("{}\n{}", topic, clean));
            if self.hash_seen(hash)? {
                append_jsonl(&self.cfg.rejection_path, &json!({"time": now_unix(), "event":"reject_duplicate", "source": source, "topic": topic, "hash": hash}))?;
                return Ok(None);
            }
            let tags = detect_tags(&format!("{}\n{}", topic, clean));
            let decision = self.ingest_decision(source, topic, &clean, &tags)?;
            if !decision.accept {
                append_jsonl(&self.cfg.rejection_path, &json!({"time": now_unix(), "event":"reject_quality", "source": source, "topic": topic, "reason": decision.reason, "confidence": decision.confidence, "novelty": decision.novelty, "hash": hash}))?;
                return Ok(None);
            }
            let distilled = distill_training_unit(topic, &clean);
            let final_text = if env_bool_any(&["NILO_V1_STORE_DISTILLED_ONLY"]) { distilled.clone() } else { clean.clone() };
            let self_test_score = self.self_test_candidate(topic, &final_text, &tags)?;
            if self_test_score < env_f32_any(&["NILO_V1_MIN_SELF_TEST"], 0.18) && source != "core" {
                append_jsonl(&self.cfg.rejection_path, &json!({"time": now_unix(), "event":"reject_self_test", "source": source, "topic": topic, "score": self_test_score, "hash": hash}))?;
                return Ok(None);
            }
            let (wave, energy, stability, dominant_bins) = text_to_frequency_wave(&final_text, self.cfg.dims);
            let confidence = (decision.confidence * 0.82 + self_test_score * 0.18).clamp(0.0, 0.99);
            let rec = WaveMemoryRecord {
                schema: V1_SCHEMA.to_string(),
                id: format!("v1-{}-{}", now_unix(), hash),
                created_unix: now_unix(),
                updated_unix: now_unix(),
                source: source.to_string(),
                topic: topic.to_string(),
                text: truncate(&final_text, self.cfg.max_record_chars),
                content_hash: hash,
                dims: self.cfg.dims,
                energy,
                stability,
                novelty: decision.novelty,
                trust: source_trust(source),
                dominant_bins,
                wave_re: wave.iter().map(|c| c.re).collect(),
                wave_im: wave.iter().map(|c| c.im).collect(),
                confidence,
                tags,
                contradictions: decision.contradictions.clone(),
                verified: decision.contradictions.is_empty() && confidence >= 0.62 && self_test_score >= 0.24,
            };
            append_jsonl(&self.cfg.memory_path, &rec)?;
            append_jsonl(&self.cfg.index_path, &json!({"hash": hash, "id": rec.id, "source": source, "topic": topic, "time": now_unix(), "self_test": self_test_score}))?;
            if !rec.contradictions.is_empty() {
                append_jsonl(&self.cfg.contradiction_path, &json!({"time": now_unix(), "id": rec.id, "source": source, "topic": topic, "contradictions": rec.contradictions}))?;
            }
            append_jsonl(&self.cfg.learning_log, &json!({
                "time": now_unix(), "event": "learn_text", "id": rec.id, "source": source,
                "topic": topic, "confidence": rec.confidence, "novelty": rec.novelty,
                "energy": energy, "stability": stability, "verified": rec.verified,
                "self_test": self_test_score, "distilled_chars": distilled.chars().count()
            }))?;
            if env_bool_any(&["NILO_V1_PRUNE_AFTER_LEARN"]) { let _ = self.prune_memory(); }
            Ok(Some(rec))
        }

        fn ingest_decision(&self, source: &str, topic: &str, text: &str, tags: &[String]) -> Result<IngestDecision> {
            let confidence = estimate_text_confidence(source, topic, text, tags);
            let novelty = self.estimate_novelty(text, tags)?;
            let contradictions = self.detect_contradictions(topic, text, tags)?;
            let mut adjusted = confidence;
            if novelty < 0.10 { adjusted -= 0.14; }
            if !contradictions.is_empty() { adjusted -= 0.10; }
            let accept = adjusted >= self.cfg.min_confidence_to_store;
            let reason = if accept { "accepted" } else if novelty < 0.10 { "too_similar_or_duplicate" } else if confidence < self.cfg.min_confidence_to_store { "low_confidence" } else { "contradiction_or_quality_penalty" }.to_string();
            Ok(IngestDecision { accept, reason, confidence: adjusted.clamp(0.0, 0.98), novelty, contradictions })
        }

        fn estimate_novelty(&self, text: &str, tags: &[String]) -> Result<f32> {
            if !self.cfg.memory_path.exists() { return Ok(1.0); }
            let words_a = words(text);
            let mut max_sim: f32 = 0.0;
            for line in read_tail_lines(&self.cfg.memory_path, self.cfg.max_memory_scan.min(5000))? {
                let rec: WaveMemoryRecord = match serde_json::from_str(&line) { Ok(r) => r, Err(_) => continue };
                if tag_overlap(tags, &rec.tags) <= 0.0 { continue; }
                let sim = set_overlap(&words_a, &words(&rec.text));
                max_sim = max_sim.max(sim);
                if max_sim > 0.92 { break; }
            }
            Ok((1.0 - max_sim).clamp(0.0, 1.0))
        }

        fn detect_contradictions(&self, topic: &str, text: &str, tags: &[String]) -> Result<Vec<String>> {
            let mut out = Vec::new();
            let low = text.to_lowercase();
            let neg_markers = ["not ", "never", "نیست", "نمی", "غلط", "false", "incorrect", "cannot", "can't", "impossible", "محال"];
            let pos_markers = [" is ", "always", "درست", "صحیح", "true", "می‌تواند", "میتواند", "can ", "possible", "ممکن"];
            let has_neg = neg_markers.iter().any(|m| low.contains(m));
            let has_pos = pos_markers.iter().any(|m| low.contains(m));
            let current_words = words(&format!("{} {}", topic, text));
            let current_hash = stable_hash(&normalize_text(text));
            for line in read_tail_lines(&self.cfg.memory_path, self.cfg.max_memory_scan.min(12000))? {
                let rec: WaveMemoryRecord = match serde_json::from_str(&line) { Ok(r) => r, Err(_) => continue };
                if rec.content_hash == current_hash { continue; }
                let topic_sim = keyword_overlap(topic, &rec.topic);
                let text_sim = set_overlap(&current_words, &words(&rec.text));
                let tag_sim = tag_overlap(tags, &rec.tags);
                if topic_sim < 0.12 && text_sim < 0.18 && tag_sim <= 0.0 { continue; }
                let rlow = rec.text.to_lowercase();
                let rneg = neg_markers.iter().any(|m| rlow.contains(m));
                let rpos = pos_markers.iter().any(|m| rlow.contains(m));
                let polarity_conflict = (has_neg && rpos) || (has_pos && rneg);
                let numeric_conflict = numeric_fact_conflict(&low, &rlow);
                if polarity_conflict || numeric_conflict {
                    let severity = if rec.verified { "high" } else { "medium" };
                    out.push(format!("{} contradiction with {} topic={} confidence={:.2} topic_sim={:.2} text_sim={:.2}", severity, rec.id, rec.topic, rec.confidence, topic_sim, text_sim));
                    if out.len() >= 12 { break; }
                }
            }
            Ok(out)
        }

        pub fn reason(&self, question: &str) -> Result<ReasoningTrace> {
            let q_clean = normalize_text(question);
            let q_tags = detect_tags(&q_clean);
            let mut plan = self.make_plan(&q_clean, &q_tags);
            let (q_wave, _, _, _) = text_to_frequency_wave(&q_clean, self.cfg.dims);
            let mut hits = self.retrieve(&q_clean, &q_tags, &q_wave)?;

            let sub_questions = decompose_question(&q_clean);
            for sq in &sub_questions {
                if sq == &q_clean { continue; }
                let sq_tags = detect_tags(sq);
                let (sq_wave, _, _, _) = text_to_frequency_wave(sq, self.cfg.dims);
                let mut extra = self.retrieve(sq, &sq_tags, &sq_wave)?;
                hits.append(&mut extra);
            }
            hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
            hits.dedup_by(|a, b| a.rec.id == b.rec.id);
            hits.truncate(self.cfg.top_k.max(12));

            plan.push(format!("تقسیم سؤال به {} زیرمسئله و ادغام شواهد بازیابی‌شده", sub_questions.len()));
            let hypotheses = self.make_hypotheses(&q_clean, &hits);
            let entailment = evidence_consistency(&hits);
            let critique = self.self_critique(&q_clean, &hypotheses, &hits);
            let uncertainty = self.uncertainty_note(&hits, &critique);
            let confidence = self.score_reasoning(&q_clean, &hits, &hypotheses, &critique);
            let answer = self.compose_answer(&q_clean, &plan, &hits, &hypotheses, &format!("{}\nسازگاری شواهد: {:.2}", critique, entailment), &uncertainty, confidence);
            let mut stored_back = false;
            if env_bool_any(&["NILO_V1_LEARN_FROM_REASONING"]) && confidence >= self.cfg.min_confidence_to_store && hits.len() >= 2 {
                stored_back = self.learn_text("self_reasoning", &q_clean, &answer)?.is_some();
            }
            let trace = ReasoningTrace {
                schema: V1_SCHEMA.to_string(),
                created_unix: now_unix(),
                question: q_clean,
                detected_tags: q_tags,
                plan,
                hypotheses,
                evidence_ids: hits.iter().take(self.cfg.top_k).map(|h| h.rec.id.clone()).collect(),
                evidence_scores: hits.iter().take(self.cfg.top_k).map(|h| h.score).collect(),
                critique: format!("{}\nsub_questions={:?}", critique, sub_questions),
                uncertainty,
                answer,
                confidence,
                stored_back,
            };
            append_jsonl(&self.cfg.reasoning_log, &trace)?;
            Ok(trace)
        }

        fn retrieve(&self, question: &str, tags: &[String], q_wave: &[Complex<f32>]) -> Result<Vec<MemoryHit>> {
            let mut hits = Vec::new();
            if !self.cfg.memory_path.exists() { return Ok(hits); }
            let lines = read_tail_lines(&self.cfg.memory_path, self.cfg.max_memory_scan)?;
            let q_words = words(question);
            for (idx, line) in lines.into_iter().rev().enumerate() {
                let rec: WaveMemoryRecord = match serde_json::from_str(&line) { Ok(r) => r, Err(_) => continue };
                let wave: Vec<Complex<f32>> = rec.wave_re.iter().zip(rec.wave_im.iter()).map(|(re, im)| Complex { re: *re, im: *im }).collect();
                let sem = set_overlap(&q_words, &words(&rec.text));
                let topic = keyword_overlap(question, &rec.topic);
                let tag = tag_overlap(tags, &rec.tags);
                let phase = phase_similarity(q_wave, &wave);
                let trust = rec.trust.max(source_trust(&rec.source));
                let verified = if rec.verified { 0.10 } else { 0.0 };
                let freshness = 1.0 / (1.0 + (idx as f32 / 25_000.0));
                let penalty = if rec.contradictions.is_empty() { 0.0 } else { 0.07 };
                let score = 0.30 * sem + 0.15 * topic + 0.18 * tag + 0.22 * phase + 0.08 * rec.confidence + 0.05 * trust + 0.02 * freshness + verified - penalty;
                if score > 0.10 { hits.push(MemoryHit { score: score.clamp(0.0, 1.0), rec }); }
            }
            hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
            hits.truncate(self.cfg.top_k.max(4));
            Ok(hits)
        }

        fn make_plan(&self, question: &str, tags: &[String]) -> Vec<String> {
            let mut plan = vec![
                "۱) فهم نیت سؤال، استخراج قیود، و شکستن مسئله به زیرمسئله‌های قابل آزمون".to_string(),
                "۲) بازیابی چندمسیره: موج/فاز، کلمات کلیدی، برچسب‌ها، تازگی و اعتماد منبع".to_string(),
                "۳) ساخت چند فرضیه رقیب و اتصال هر فرضیه به شواهد مشخص".to_string(),
                "۴) بررسی تناقض، تنوع منبع، پوشش زیرمسئله‌ها و کیفیت حافظه".to_string(),
                "۵) ترکیب پاسخ با سطح اعتماد، محدودیت‌ها و اقدام بعدی".to_string(),
            ];
            if tags.iter().any(|t| t == "web") || question.contains("وب") || question.contains("url") { plan.push("۶) برای وب: دریافت با reqwest، پاک‌سازی HTML، امتیازدهی منبع و ذخیره فقط در صورت قبولی آزمون کیفیت".to_string()); }
            if tags.iter().any(|t| t == "rust") { plan.push("۷) برای Rust: بررسی Cargo.toml، featureها، async runtime، وابستگی‌ها و سازگاری نسخه‌ها".to_string()); }
            if question.contains("آموز") || question.to_lowercase().contains("train") { plan.push("۸) برای یادگیری: ingest → contradiction gate → distill → self-test → replay → prune".to_string()); }
            plan
        }

        fn make_hypotheses(&self, question: &str, hits: &[MemoryHit]) -> Vec<String> {
            let mut out = Vec::new();
            if hits.is_empty() {
                out.push("فرضیه A: حافظه فعلی برای پاسخ مستقل کافی نیست و باید داده معتبر بیشتری ingest شود.".to_string());
                out.push("فرضیه B: می‌توان فقط یک پاسخ محدود عملی داد، اما نباید ادعای خردمندی کامل شود.".to_string());
                return out;
            }
            let mut tag_count: HashMap<String, usize> = HashMap::new();
            let mut source_count: HashMap<String, usize> = HashMap::new();
            let mut verified = 0usize;
            for h in hits {
                for t in &h.rec.tags { *tag_count.entry(t.clone()).or_default() += 1; }
                *source_count.entry(h.rec.source.clone()).or_default() += 1;
                if h.rec.verified { verified += 1; }
            }
            let mut tags: Vec<_> = tag_count.into_iter().collect();
            tags.sort_by(|a, b| b.1.cmp(&a.1));
            let avg = hits.iter().map(|h| h.score).sum::<f32>() / hits.len() as f32;
            let best = hits.first().map(|h| h.score).unwrap_or(0.0);
            out.push(format!("فرضیه A: پاسخ اصلی با {} شاهد موجی قابل ساخت است؛ best={:.2} avg={:.2} verified={}/{} tags={}", hits.len(), best, avg, verified, hits.len(), tags.iter().take(6).map(|x| x.0.clone()).collect::<Vec<_>>().join(", ")));
            out.push(format!("فرضیه B: اگر تنوع منبع کم باشد، پاسخ باید محافظه‌کارانه باشد؛ source_diversity={}", source_count.len()));
            if question.contains("چرا") || question.contains("چگونه") || question.to_lowercase().contains("how") { out.push("فرضیه C: پاسخ باید زنجیره علت→مکانیزم→محدودیت→اقدام را جدا کند.".to_string()); }
            if question.contains("آموز") || question.to_lowercase().contains("train") { out.push("فرضیه D: یادگیری production فقط ذخیره متن نیست؛ باید self-test، replay و prune داشته باشد.".to_string()); }
            if hits.iter().any(|h| !h.rec.contradictions.is_empty()) { out.push("فرضیه E: برخی شواهد متناقض‌اند؛ باید وزنشان کاهش یابد یا وارد صف بازبینی شوند.".to_string()); }
            if source_count.len() < 2 { out.push("فرضیه F: برای افزایش اعتماد باید حداقل دو منبع مستقل/معلم/فایل معتبر اضافه شود.".to_string()); }
            out
        }

        fn self_critique(&self, question: &str, hypotheses: &[String], hits: &[MemoryHit]) -> String {
            if hits.is_empty() { return "شاهد کافی در حافظه وجود ندارد؛ پاسخ نباید ادعای قطعیت کند و باید داده معتبر بیشتری دریافت شود.".to_string(); }
            let avg = hits.iter().map(|h| h.score).sum::<f32>() / hits.len().max(1) as f32;
            let verified = hits.iter().filter(|h| h.rec.verified).count();
            let contradictions = hits.iter().filter(|h| !h.rec.contradictions.is_empty()).count();
            let source_diversity = hits.iter().map(|h| h.rec.source.clone()).collect::<HashSet<_>>().len();
            let coverage = subquestion_coverage(question, hits);
            let consistency = evidence_consistency(hits);
            let mut parts = Vec::new();
            if avg < 0.22 { parts.push("میانگین شواهد ضعیف است"); }
            if verified == 0 { parts.push("هیچ شاهد کاملاً verified نیست"); }
            if hypotheses.len() < 3 { parts.push("فرضیه‌های رقیب کم هستند"); }
            if contradictions > 0 { parts.push("تناقض احتمالی در شواهد وجود دارد"); }
            if source_diversity < 2 { parts.push("تنوع منبع کم است"); }
            if coverage < 0.45 { parts.push("پوشش زیرمسئله‌ها ناقص است"); }
            if consistency < 0.45 { parts.push("سازگاری شواهد پایین است"); }
            if parts.is_empty() { format!("نقد داخلی: شواهد برای پاسخ عملی کافی است؛ avg={:.2} verified={} diversity={} coverage={:.2} consistency={:.2}.", avg, verified, source_diversity, coverage, consistency) }
            else { format!("نقد داخلی: {}. avg={:.2} verified={} diversity={} coverage={:.2} consistency={:.2}.", parts.join("، "), avg, verified, source_diversity, coverage, consistency) }
        }

        fn uncertainty_note(&self, hits: &[MemoryHit], critique: &str) -> String {
            if hits.is_empty() { return "عدم‌قطعیت بالا: حافظه مرتبط کافی ندارد.".to_string(); }
            let contradiction_count = hits.iter().filter(|h| !h.rec.contradictions.is_empty()).count();
            if contradiction_count > 0 { return format!("عدم‌قطعیت متوسط: {} شاهد تناقض احتمالی دارند.", contradiction_count); }
            if critique.contains("verified نیست") { return "عدم‌قطعیت متوسط: شاهدها مفیدند اما هنوز کاملاً تأیید نشده‌اند.".to_string(); }
            "عدم‌قطعیت کنترل‌شده: پاسخ بر اساس شواهد موجی موجود است.".to_string()
        }

        fn score_reasoning(&self, question: &str, hits: &[MemoryHit], hypotheses: &[String], critique: &str) -> f32 {
            if hits.is_empty() { return 0.10; }
            let evidence = hits.iter().take(10).map(|h| h.score).sum::<f32>() / hits.len().min(10).max(1) as f32;
            let diversity = hits.iter().flat_map(|h| h.rec.tags.clone()).collect::<HashSet<_>>().len().min(12) as f32 / 12.0;
            let source_diversity = hits.iter().map(|h| h.rec.source.clone()).collect::<HashSet<_>>().len().min(5) as f32 / 5.0;
            let verified = hits.iter().filter(|h| h.rec.verified).count().min(5) as f32 / 5.0;
            let hyp = (hypotheses.len().min(8) as f32) / 8.0;
            let consistency = evidence_consistency(hits);
            let coverage = subquestion_coverage(question, hits);
            let contradiction_penalty = (hits.iter().filter(|h| !h.rec.contradictions.is_empty()).count().min(5) as f32) * 0.045;
            let critique_penalty = if critique.contains("ضعیف") || critique.contains("کافی ندارد") { 0.16 } else if critique.contains("verified نیست") { 0.07 } else { 0.0 };
            (0.07 + 0.34 * evidence + 0.12 * diversity + 0.09 * source_diversity + 0.12 * verified + 0.08 * hyp + 0.11 * consistency + 0.07 * coverage - contradiction_penalty - critique_penalty).clamp(0.0, 0.97)
        }

        fn compose_answer(&self, question: &str, plan: &[String], hits: &[MemoryHit], hypotheses: &[String], critique: &str, uncertainty: &str, confidence: f32) -> String {
            if hits.is_empty() || confidence < self.cfg.min_answer_confidence {
                return format!("حافظه موجی فعلاً برای پاسخ قطعی به این سؤال کافی نیست.\n\nسؤال: {}\n\nاقدام production پیشنهادی: داده معتبر وارد شود، self-test روی آن اجرا شود، تناقض‌ها حذف/قرنطینه شوند، replay و pruning اجرا شود.\nاعتماد: {:.2}\n{}", question, confidence, uncertainty);
            }
            let mut s = String::new();
            s.push_str(&format!("نتیجه Self-Reasoning چندمرحله‌ای برای سؤال: {}\n\n", question));
            s.push_str("برنامه فکر:\n");
            for (i, p) in plan.iter().enumerate() { s.push_str(&format!("{}. {}\n", i + 1, p)); }
            s.push_str("\nفرضیه‌های ارزیابی‌شده:\n");
            for h in hypotheses.iter().take(8) { s.push_str(&format!("- {}\n", h)); }
            s.push_str("\nشواهد برتر:\n");
            for h in hits.iter().take(6) {
                let verified = if h.rec.verified { "verified" } else { "unverified" };
                s.push_str(&format!("- [{} | {:.2} | conf {:.2} | {}] {}\n", h.rec.topic, h.score, h.rec.confidence, verified, truncate(&h.rec.text, 320)));
            }
            s.push_str(&format!("\nنقد داخلی: {}\n{}\nاعتماد نهایی: {:.2}\n", critique, uncertainty, confidence));
            s
        }

        pub fn learn_from_env_sources(&self) -> Result<()> {
            if let Ok(text) = std::env::var("NILO_V1_LEARN_TEXT") { let _ = self.learn_text("env_text", "manual", &text)?; }
            if let Ok(path) = std::env::var("NILO_V1_LEARN_FILE") { self.learn_file(Path::new(&path), "file")?; }
            if let Ok(dir) = std::env::var("NILO_V1_LEARN_DIR") { self.learn_dir(Path::new(&dir))?; }
            if let Ok(path) = std::env::var("NILO_V1_TEACHER_JSONL") { self.learn_teacher_jsonl(Path::new(&path))?; }
            if let Ok(urls) = std::env::var("NILO_V1_LEARN_URLS") {
                if self.cfg.allow_web { self.learn_urls(&urls)?; }
                else { append_jsonl(&self.cfg.rejection_path, &json!({"time": now_unix(), "event":"web_disabled", "hint":"set NILO_V1_ALLOW_WEB=1"}))?; }
            }
            if let Ok(q) = std::env::var("NILO_V1_TEST_QUESTION") {
                let trace = self.reason(&q)?;
                println!("\n[NILO v1 SELF-BRAIN ANSWER]\n{}\n", trace.answer);
            }
            Ok(())
        }

        pub fn learn_file(&self, path: &Path, source: &str) -> Result<usize> {
            let mut txt = String::new();
            File::open(path).with_context(|| format!("cannot open learn file {:?}", path))?.read_to_string(&mut txt)?;
            let topic = path.file_name().and_then(|x| x.to_str()).unwrap_or("file");
            let mut n = 0;
            for chunk in chunk_text(&txt, self.cfg.max_record_chars.min(6000)) {
                if self.learn_text(source, topic, &chunk)?.is_some() { n += 1; }
            }
            Ok(n)
        }

        pub fn learn_dir(&self, dir: &Path) -> Result<usize> {
            let mut n = 0;
            if !dir.exists() { return Err(anyhow!("learn dir does not exist: {:?}", dir)); }
            for entry in walkdir::WalkDir::new(dir).follow_links(false).into_iter().filter_map(|e| e.ok()) {
                if !entry.file_type().is_file() { continue; }
                let p = entry.path();
                let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("").to_lowercase();
                if matches!(ext.as_str(), "txt" | "md" | "rs" | "json" | "jsonl" | "toml" | "yaml" | "yml" | "log") {
                    n += self.learn_file(p, "dir_file").unwrap_or(0);
                }
            }
            append_jsonl(&self.cfg.learning_log, &json!({"time": now_unix(), "event":"learn_dir", "dir": dir, "accepted_chunks": n}))?;
            Ok(n)
        }

        pub fn learn_teacher_jsonl(&self, path: &Path) -> Result<usize> {
            let file = File::open(path).with_context(|| format!("cannot open teacher jsonl {:?}", path))?;
            let mut n = 0;
            for line in BufReader::new(file).lines() {
                let line = line?;
                if line.trim().is_empty() { continue; }
                if let Ok(v) = serde_json::from_str::<Value>(&line) {
                    let q = v.get("question").or_else(|| v.get("prompt")).and_then(|x| x.as_str()).unwrap_or("teacher");
                    let a = v.get("answer").or_else(|| v.get("response")).or_else(|| v.get("text")).and_then(|x| x.as_str()).unwrap_or("");
                    if !a.is_empty() && self.learn_text("teacher", q, a)?.is_some() { n += 1; }
                } else if self.learn_text("teacher", "teacher_jsonl_raw", &line)?.is_some() { n += 1; }
            }
            Ok(n)
        }

        pub fn learn_urls(&self, urls: &str) -> Result<usize> {
            if !self.cfg.allow_web { return Err(anyhow!("web learning is disabled; set NILO_V1_ALLOW_WEB=1")); }
            let mut n = 0;
            let mut seen_urls = HashSet::new();
            for url in urls.split(|c| c == ',' || c == '\n' || c == ';').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                if !seen_urls.insert(url.to_string()) { continue; }
                let q = web_source_quality(url);
                match fetch_url_text(url, self.cfg.allow_shell_fetch) {
                    Ok(txt) => {
                        let plain = normalize_text(&strip_html(&txt));
                        let tq = training_unit_quality(url, &plain);
                        if tq < env_f32_any(&["NILO_V1_MIN_WEB_TEXT_QUALITY"], 0.20) {
                            append_jsonl(&self.cfg.rejection_path, &json!({"time": now_unix(), "event":"url_text_quality_rejected", "url": url, "source_quality": q, "text_quality": tq}))?;
                            continue;
                        }
                        for chunk in chunk_text(&plain, self.cfg.max_record_chars.min(6000)) {
                            if self.learn_text("web", url, &chunk)?.is_some() { n += 1; }
                        }
                        append_jsonl(&self.cfg.learning_log, &json!({"time": now_unix(), "event":"url_learned", "url": url, "source_quality": q, "text_quality": tq, "accepted_so_far": n}))?;
                    }
                    Err(e) => append_jsonl(&self.cfg.rejection_path, &json!({"time": now_unix(), "event":"url_fetch_failed", "url": url, "source_quality": q, "error": e.to_string()}))?,
                }
            }
            let _ = self.prune_memory();
            Ok(n)
        }

        fn nightly_replay(&self) -> Result<()> {
            let mut candidates: Vec<WaveMemoryRecord> = Vec::new();
            for line in read_tail_lines(&self.cfg.memory_path, self.cfg.max_memory_scan.min(5000))? {
                if let Ok(rec) = serde_json::from_str::<WaveMemoryRecord>(&line) {
                    if rec.confidence < 0.72 || !rec.verified || !rec.contradictions.is_empty() { candidates.push(rec); }
                }
            }
            candidates.sort_by(|a,b| a.confidence.partial_cmp(&b.confidence).unwrap_or(Ordering::Equal));
            let mut improved = 0;
            let mut quarantined = 0;
            for rec in candidates.into_iter().take(env_usize_any(&["NILO_V1_REPLAY_LIMIT"], 96)) {
                if !rec.contradictions.is_empty() {
                    quarantined += 1;
                    append_jsonl(&self.cfg.contradiction_path, &json!({"time": now_unix(), "event":"replay_quarantine", "id": rec.id, "topic": rec.topic, "contradictions": rec.contradictions}))?;
                    continue;
                }
                let q = format!("خلاصه، آزمون و کاربرد حافظه درباره {} چیست؟", rec.topic);
                let trace = self.reason(&q)?;
                let replay_text = format!("Replay training unit. Topic: {}\nOriginal: {}\nReasoning confidence: {:.2}\nValidated summary: {}", rec.topic, truncate(&rec.text, 1400), trace.confidence, truncate(&trace.answer, 1400));
                if trace.confidence >= 0.50 && self.learn_text("self_replay", &rec.topic, &replay_text)?.is_some() { improved += 1; }
            }
            let pruned = self.prune_memory().unwrap_or(0);
            append_jsonl(&self.cfg.replay_log, &json!({"time": now_unix(), "event":"nightly_replay", "improved": improved, "quarantined": quarantined, "pruned": pruned}))?;
            Ok(())
        }

        pub fn run_benchmark_from_env(&self) -> Result<()> {
            let Some(path) = env_path_any(&["NILO_V1_BENCH_FILE"]) else {
                append_jsonl(&self.cfg.benchmark_log, &json!({"time": now_unix(), "event":"benchmark_skipped", "reason":"NILO_V1_BENCH_FILE not set"}))?;
                return Ok(());
            };
            let file = File::open(&path)?;
            let mut total = 0usize;
            let mut passed = 0usize;
            for line in BufReader::new(file).lines() {
                let line = line?;
                if line.trim().is_empty() { continue; }
                let case: BenchmarkCase = serde_json::from_str(&line)?;
                let trace = self.reason(&case.question)?;
                let ans_low = trace.answer.to_lowercase();
                let ok = case.expected_keywords.iter().all(|k| ans_low.contains(&k.to_lowercase()));
                total += 1;
                if ok { passed += 1; }
                append_jsonl(&self.cfg.benchmark_log, &json!({"time": now_unix(), "question": case.question, "ok": ok, "confidence": trace.confidence, "expected_keywords": case.expected_keywords}))?;
            }
            append_jsonl(&self.cfg.benchmark_log, &json!({"time": now_unix(), "event":"benchmark_summary", "passed": passed, "total": total, "score": if total == 0 { 0.0 } else { passed as f32 / total as f32 }}))?;
            Ok(())
        }

        fn import_previous_frequency_memory_if_available(&self) -> Result<()> {
            if !env_bool_any(&["NILO_V1_IMPORT_PREVIOUS_MEMORY"]) { return Ok(()); }
            let Some(model_root) = self.cfg.brain_root.parent().and_then(|p| p.parent()) else { return Ok(()); };
            let frequency_core = model_root.join("frequency_wave_brain_core").join("frequency_wave_index.jsonl");
            if !frequency_core.exists() { return Ok(()); }
            let file = File::open(frequency_core)?;
            let mut n = 0;
            for line in BufReader::new(file).lines() {
                let line = line?;
                if line.trim().is_empty() { continue; }
                if let Ok(v) = serde_json::from_str::<Value>(&line) {
                    let src = v.get("source").and_then(|x| x.as_str()).unwrap_or("frequency_core");
                    let topic = v.get("topic").and_then(|x| x.as_str()).unwrap_or("previous_import");
                    let text = v.get("text").and_then(|x| x.as_str()).unwrap_or("");
                    if !text.is_empty() && self.learn_text(src, topic, text)?.is_some() { n += 1; }
                }
            }
            append_jsonl(&self.cfg.learning_log, &json!({"time": now_unix(), "event":"import_previous_memory", "accepted": n}))?;
            Ok(())
        }

        fn memory_count(&self) -> Result<usize> { Ok(read_tail_lines(&self.cfg.memory_path, usize::MAX)?.len()) }
        fn hash_seen(&self, hash: u64) -> Result<bool> {
            if !self.cfg.index_path.exists() { return Ok(false); }
            for line in read_tail_lines(&self.cfg.index_path, self.cfg.max_memory_scan.min(250_000))? {
                if line.contains(&hash.to_string()) { return Ok(true); }
            }
            Ok(false)
        }

        fn self_test_candidate(&self, topic: &str, text: &str, tags: &[String]) -> Result<f32> {
            let (wave, _, _, _) = text_to_frequency_wave(text, self.cfg.dims);
            let hits = self.retrieve(topic, tags, &wave)?;
            let overlap = hits.iter().take(8).map(|h| keyword_overlap(text, &h.rec.text)).fold(0.0f32, f32::max);
            let source_div = hits.iter().map(|h| h.rec.source.clone()).collect::<HashSet<_>>().len().min(5) as f32 / 5.0;
            let verified = hits.iter().filter(|h| h.rec.verified).count().min(5) as f32 / 5.0;
            let tag_score = tags.len().min(8) as f32 / 8.0;
            let structural = training_unit_quality(topic, text);
            let answerability = generated_probe_answerability(topic, text);
            let contradiction_penalty = if self.detect_contradictions(topic, text, tags)?.is_empty() { 0.0 } else { 0.18 };
            Ok((0.10 + 0.20 * overlap + 0.14 * source_div + 0.18 * verified + 0.10 * tag_score + 0.18 * structural + 0.10 * answerability - contradiction_penalty).clamp(0.0, 1.0))
        }

        fn prune_memory(&self) -> Result<usize> {
            if !self.cfg.memory_path.exists() { return Ok(0); }
            let lines = read_tail_lines(&self.cfg.memory_path, usize::MAX)?;
            let max_keep = env_usize_any(&["NILO_V1_MAX_MEMORY_RECORDS"], 200_000);
            let mut records = Vec::new();
            let mut seen = HashSet::new();
            let mut removed = 0usize;
            for line in lines {
                let rec: WaveMemoryRecord = match serde_json::from_str(&line) { Ok(r) => r, Err(_) => { removed += 1; continue; } };
                if !seen.insert(rec.content_hash) { removed += 1; continue; }
                if rec.confidence < 0.18 && !rec.verified { removed += 1; continue; }
                if rec.contradictions.len() >= 3 && rec.confidence < 0.72 { removed += 1; continue; }
                records.push(rec);
            }
            records.sort_by(|a,b| {
                let sa = a.confidence + if a.verified {0.18} else {0.0} + a.novelty * 0.08 + source_trust(&a.source) * 0.08;
                let sb = b.confidence + if b.verified {0.18} else {0.0} + b.novelty * 0.08 + source_trust(&b.source) * 0.08;
                sb.partial_cmp(&sa).unwrap_or(Ordering::Equal)
            });
            if records.len() > max_keep { removed += records.len() - max_keep; records.truncate(max_keep); }
            let tmp = self.cfg.memory_path.with_extension("jsonl.tmp");
            let mut f = File::create(&tmp)?;
            for rec in records { writeln!(f, "{}", serde_json::to_string(&rec)?)?; }
            fs::rename(tmp, &self.cfg.memory_path)?;
            append_jsonl(&self.cfg.learning_log, &json!({"time": now_unix(), "event":"memory_prune", "removed": removed}))?;
            Ok(removed)
        }

    }

    pub fn run_if_enabled(model_root: &Path) -> Result<Option<PathBuf>> {
        if !env_bool_any(&["NILO_V1_SELF_BRAIN", "NILO_SELF_BRAIN", "NILO_V1_SELF_REASONING", "NILO_V1_SELF_LEARNING"]) { return Ok(None); }
        let brain = SelfBrain::new(model_root)?;
        let path = brain.bootstrap()?;
        println!("[NILO v1] full-production self reasoning/learning core ready: {:?}", path);
        Ok(Some(path.join("self_brain_manifest_v1.json")))
    }


    fn decompose_question(question: &str) -> Vec<String> {
        let mut out = Vec::new();
        out.push(question.to_string());
        for sep in [" و ", "؟", "?", ";", "؛", " then ", " and "] {
            for part in question.split(sep) {
                let p = normalize_text(part);
                if p.chars().count() > 12 && !out.iter().any(|x| x == &p) { out.push(p); }
            }
        }
        if out.len() == 1 && question.chars().count() > 80 {
            let words: Vec<&str> = question.split_whitespace().collect();
            for chunk in words.chunks(18) {
                let p = chunk.join(" ");
                if p.chars().count() > 12 { out.push(p); }
            }
        }
        out.truncate(8);
        out
    }

    fn subquestion_coverage(question: &str, hits: &[MemoryHit]) -> f32 {
        let subs = decompose_question(question);
        if subs.is_empty() { return 0.0; }
        let mut covered = 0usize;
        for sq in &subs {
            let sw = words(sq);
            if hits.iter().any(|h| set_overlap(&sw, &words(&h.rec.text)) > 0.12 || keyword_overlap(sq, &h.rec.topic) > 0.20) { covered += 1; }
        }
        covered as f32 / subs.len().max(1) as f32
    }

    fn evidence_consistency(hits: &[MemoryHit]) -> f32 {
        if hits.len() < 2 { return if hits.is_empty() { 0.0 } else { 0.55 }; }
        let mut pairs = 0usize;
        let mut acc = 0.0f32;
        for i in 0..hits.len().min(8) {
            for j in (i+1)..hits.len().min(8) {
                let kw = keyword_overlap(&hits[i].rec.text, &hits[j].rec.text);
                let tag = tag_overlap(&hits[i].rec.tags, &hits[j].rec.tags);
                let penalty = if !hits[i].rec.contradictions.is_empty() || !hits[j].rec.contradictions.is_empty() { 0.18 } else { 0.0 };
                acc += (0.50 * kw + 0.50 * tag - penalty).clamp(0.0, 1.0);
                pairs += 1;
            }
        }
        if pairs == 0 { 0.0 } else { (acc / pairs as f32).clamp(0.0, 1.0) }
    }

    fn numeric_fact_conflict(a: &str, b: &str) -> bool {
        let na = extract_numbers(a);
        let nb = extract_numbers(b);
        if na.is_empty() || nb.is_empty() { return false; }
        for x in &na {
            for y in &nb {
                let denom = x.abs().max(y.abs()).max(1.0);
                if ((x - y).abs() / denom) > 0.35 { return true; }
            }
        }
        false
    }

    fn extract_numbers(s: &str) -> Vec<f32> {
        let mut out = Vec::new();
        let mut cur = String::new();
        for ch in s.chars() {
            if ch.is_ascii_digit() || ch == '.' || ch == '-' { cur.push(ch); }
            else if !cur.is_empty() { if let Ok(v)=cur.parse::<f32>() { out.push(v); } cur.clear(); }
        }
        if !cur.is_empty() { if let Ok(v)=cur.parse::<f32>() { out.push(v); } }
        out.truncate(16);
        out
    }

    fn distill_training_unit(topic: &str, text: &str) -> String {
        let clean = normalize_text(text);
        let mut sentences: Vec<String> = clean.split(|c| c == '.' || c == '؟' || c == '!' || c == '\n')
            .map(normalize_text)
            .filter(|s| s.chars().count() > 24)
            .collect();
        sentences.sort_by(|a,b| score_sentence(topic,b).partial_cmp(&score_sentence(topic,a)).unwrap_or(Ordering::Equal));
        let mut out = format!("Topic: {}\n", topic);
        for s in sentences.into_iter().take(10) { out.push_str("- "); out.push_str(&truncate(&s, 360)); out.push('\n'); }
        if out.chars().count() < 64 { out.push_str(&truncate(&clean, 1600)); }
        out
    }

    fn score_sentence(topic: &str, sentence: &str) -> f32 {
        let len = (sentence.chars().count() as f32 / 240.0).min(1.0);
        let overlap = keyword_overlap(topic, sentence);
        let has_fact = if sentence.chars().any(|c| c.is_ascii_digit()) { 0.10 } else { 0.0 };
        let structure = if sentence.contains(':') || sentence.contains('-') || sentence.contains('،') { 0.06 } else { 0.0 };
        (0.45 * overlap + 0.35 * len + has_fact + structure).clamp(0.0, 1.0)
    }

    fn text_to_frequency_wave(text: &str, dims: usize) -> (Vec<Complex<f32>>, f32, f32, Vec<usize>) {
        let mut samples = vec![Complex { re: 0.0, im: 0.0 }; dims];
        for (i, ch) in text.chars().enumerate() {
            let idx = i % dims;
            let code = ch as u32 as f32;
            let v = ((code % 997.0) / 997.0) * 2.0 - 1.0;
            samples[idx].re += ((i as f32 * 0.013).cos()) * v;
            samples[idx].im += ((i as f32 * 0.017).sin()) * v;
        }
        normalize_complex(&mut samples);
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(dims);
        fft.process(&mut samples);
        normalize_complex(&mut samples);
        let energy = samples.iter().map(|c| c.norm_sqr()).sum::<f32>() / dims as f32;
        let mean = samples.iter().map(|c| c.norm()).sum::<f32>() / dims as f32;
        let var = samples.iter().map(|c| (c.norm() - mean).powi(2)).sum::<f32>() / dims as f32;
        let stability = (1.0 / (1.0 + var.sqrt())).clamp(0.0, 1.0);
        let mut bins: Vec<(usize, f32)> = samples.iter().enumerate().map(|(i, c)| (i, c.norm())).collect();
        bins.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        let dominant_bins = bins.into_iter().take(24).map(|x| x.0).collect();
        (samples, energy, stability, dominant_bins)
    }

    fn normalize_complex(v: &mut [Complex<f32>]) { let n = v.iter().map(|c| c.norm_sqr()).sum::<f32>().sqrt().max(1e-8); for c in v { c.re /= n; c.im /= n; } }
    fn phase_similarity(a: &[Complex<f32>], b: &[Complex<f32>]) -> f32 { let n = a.len().min(b.len()); if n == 0 { return 0.0; } let mut sum = 0.0; for i in 0..n { sum += (a[i].arg() - b[i].arg()).cos(); } ((sum / n as f32) + 1.0) * 0.5 }
    fn keyword_overlap(a: &str, b: &str) -> f32 { set_overlap(&words(a), &words(b)) }
    fn set_overlap(a: &HashSet<String>, b: &HashSet<String>) -> f32 { if a.is_empty() || b.is_empty() { return 0.0; } let inter = a.intersection(b).count() as f32; let denom = a.len().min(b.len()).max(1) as f32; (inter / denom).clamp(0.0, 1.0) }
    fn tag_overlap(a: &[String], b: &[String]) -> f32 { if a.is_empty() || b.is_empty() { return 0.0; } let aa: HashSet<_> = a.iter().collect(); let bb: HashSet<_> = b.iter().collect(); aa.intersection(&bb).count() as f32 / aa.len().min(bb.len()).max(1) as f32 }

    fn detect_tags(text: &str) -> Vec<String> {
        let low = text.to_lowercase();
        let mut tags = Vec::new();
        let dict: [(&str, &[&str]); 15] = [
            ("rust", &["rust", "cargo", "tokio", "axum", "borrow", "crate", "کامپایل"]),
            ("wave_brain", &["wave", "frequency", "فرکانس", "موج", "dna", "resonance"]),
            ("self_learning", &["learn", "training", "آموز", "یادگیری", "replay", "distill"]),
            ("self_reasoning", &["reason", "استدلال", "فکر", "فرضیه", "نقد", "logic"]),
            ("tensor_teacher", &["tensor", "تانسور", "20b", "30b", "40b", "teacher", "llm"]),
            ("web", &["web", "وب", "url", "http", "crawler"]),
            ("performance", &["speed", "سرعت", "latency", "cpu", "gpu", "ram"]),
            ("safety", &["safe", "security", "امن", "risk", "خطر"]),
            ("math", &["math", "ریاضی", "algebra", "probability"]),
            ("architecture", &["architecture", "معماری", "module", "pipeline"]),
            ("benchmark", &["benchmark", "test", "eval", "آزمون"]),
            ("memory", &["memory", "حافظه", "index", "jsonl"]),
            ("production", &["production", "full", "stable", "پایدار"]),
            ("persian", &["فارسی", "ایران", "زبان"]),
            ("general", &["general"]),
        ];
        for (tag, keys) in dict { if keys.iter().any(|k| low.contains(k)) { tags.push(tag.to_string()); } }
        if tags.is_empty() { tags.push("general".to_string()); }
        tags.sort(); tags.dedup(); tags
    }

    fn estimate_text_confidence(source: &str, topic: &str, text: &str, tags: &[String]) -> f32 {
        let len_score = (text.chars().count() as f32 / 1800.0).min(1.0);
        let structure = if text.contains('.') || text.contains('؟') || text.contains('\n') { 0.06 } else { 0.0 };
        let source_score = source_trust(source);
        let topic_score = if topic.trim().chars().count() > 3 { 0.10 } else { 0.0 };
        let tag_score = (tags.len().min(6) as f32) * 0.025;
        let spam_penalty = if repeated_char_ratio(text) > 0.28 { 0.20 } else { 0.0 };
        (0.18 + 0.30 * len_score + 0.30 * source_score + topic_score + tag_score + structure - spam_penalty).clamp(0.0, 0.98)
    }

    fn training_unit_quality(topic: &str, text: &str) -> f32 {
        let chars = text.chars().count();
        let words_count = words(text).len();
        let topic_hit = keyword_overlap(topic, text);
        let has_numbers = text.chars().any(|c| c.is_ascii_digit()) as i32 as f32;
        let sentence_count = text.matches('.').count() + text.matches('؟').count() + text.matches('!').count() + text.matches('\n').count();
        let structure = (sentence_count.min(10) as f32) / 10.0;
        let length_score = ((chars as f32) / 1200.0).min(1.0);
        let vocab_score = ((words_count as f32) / 120.0).min(1.0);
        let low = text.to_lowercase();
        let weak_penalty = ["lorem", "placeholder", "todo", "synthetic", "synthetic", "نمونه آزمایشی"].iter().filter(|m| low.contains(**m)).count() as f32 * 0.12;
        (0.18 + 0.18 * length_score + 0.16 * vocab_score + 0.20 * topic_hit + 0.16 * structure + 0.12 * has_numbers - weak_penalty).clamp(0.0, 1.0)
    }

    fn generated_probe_answerability(topic: &str, text: &str) -> f32 {
        let probes = [
            format!("تعریف اصلی {} چیست؟", topic),
            format!("محدودیت یا ریسک {} چیست؟", topic),
            format!("گام عملی برای {} چیست؟", topic),
        ];
        let mut total: f32 = 0.0;
        for p in probes { total += keyword_overlap(&p, text); }
        (total / 3.0).clamp(0.0, 1.0)
    }

    fn source_trust(source: &str) -> f32 { match source { "system" => 0.92, "teacher" => 0.76, "file" | "dir_file" => 0.66, "self_replay" => 0.64, "self_reasoning" => 0.58, "web" => 0.54, "env_text" => 0.50, _ => 0.48 } }
    fn repeated_char_ratio(s: &str) -> f32 { let chars: Vec<char> = s.chars().collect(); if chars.len() < 2 { return 0.0; } let mut rep = 0usize; for w in chars.windows(2) { if w[0] == w[1] { rep += 1; } } rep as f32 / chars.len() as f32 }
    fn words(s: &str) -> HashSet<String> { s.split(|c: char| !c.is_alphanumeric() && c != '_' && c != 'آ' && c != 'ا' && c != 'ی' && c != 'ک' && c != 'گ').map(|w| w.trim().to_lowercase()).filter(|w| w.chars().count() >= 3).collect() }
    fn normalize_text(s: &str) -> String { s.replace('\u{200c}', " ").split_whitespace().collect::<Vec<_>>().join(" ") }
    fn truncate(s: &str, n: usize) -> String { if s.chars().count() <= n { s.to_string() } else { s.chars().take(n).collect() } }
    fn chunk_text(s: &str, n: usize) -> Vec<String> { let mut out=Vec::new(); let chars: Vec<char>=s.chars().collect(); for ch in chars.chunks(n) { let x: String = ch.iter().collect(); if x.trim().chars().count() > 24 { out.push(x); } } out }
    fn stable_hash(s: &str) -> u64 { let mut h: u64 = 1469598103934665603; for b in s.bytes() { h ^= b as u64; h = h.wrapping_mul(1099511628211); } h }
    fn now_unix() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
    fn append_jsonl<P: AsRef<Path>, T: Serialize>(path: P, item: &T) -> Result<()> { if let Some(p)=path.as_ref().parent(){fs::create_dir_all(p)?;} let mut f=OpenOptions::new().create(true).append(true).open(path)?; writeln!(f,"{}",serde_json::to_string(item)?)?; Ok(()) }
    fn env_path_any(keys: &[&str]) -> Option<PathBuf> { for k in keys { if let Ok(v)=std::env::var(k) { if !v.trim().is_empty(){return Some(PathBuf::from(v));} } } None }
    fn env_bool_any(keys: &[&str]) -> bool { nilo_core::env_bool_any(keys) }
    fn env_usize_any(keys: &[&str], default: usize) -> usize { for k in keys { if let Ok(v)=std::env::var(k) { if let Ok(n)=v.parse::<usize>() { return n; } } } default }
    fn env_f32_any(keys: &[&str], default: f32) -> f32 { for k in keys { if let Ok(v)=std::env::var(k) { if let Ok(n)=v.parse::<f32>() { return n; } } } default }

    fn read_tail_lines(path: &Path, max: usize) -> Result<Vec<String>> {
        if !path.exists() { return Ok(Vec::new()); }
        if max == usize::MAX { return Ok(BufReader::new(File::open(path)?).lines().filter_map(|l| l.ok()).collect()); }
        let mut q: VecDeque<String> = VecDeque::with_capacity(max.min(10000));
        for line in BufReader::new(File::open(path)?).lines() {
            let line = line?;
            if q.len() >= max { q.pop_front(); }
            q.push_back(line);
        }
        Ok(q.into_iter().collect())
    }

    fn fetch_url_text(url: &str, _allow_shell_fetch: bool) -> Result<String> {
        if !(url.starts_with("http://") || url.starts_with("https://")) { return Err(anyhow!("only http/https urls are allowed")); }
        let quality = web_source_quality(url);
        if quality < env_f32_any(&["NILO_V1_MIN_WEB_SOURCE_QUALITY"], 0.22) {
            return Err(anyhow!("web source quality below threshold: {:.2}", quality));
        }
        let max_bytes = env_usize_any(&["NILO_V1_MAX_WEB_BYTES"], 4_000_000);
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(env_usize_any(&["NILO_V1_WEB_TIMEOUT_SECS"], 30) as u64))
            .connect_timeout(std::time::Duration::from_secs(10))
            .redirect(reqwest::redirect::Policy::limited(8))
            .user_agent("NiloSelfBrain/1.3 production reqwest")
            .build()
            .context("failed to build HTTP client")?;
        let mut resp = client.get(url)
            .header(reqwest::header::ACCEPT, "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.2")
            .header(reqwest::header::ACCEPT_LANGUAGE, "fa,en;q=0.8")
            .send()
            .context("url fetch failed")?;
        let status = resp.status();
        if !status.is_success() { return Err(anyhow!("url fetch failed with status {}", status)); }
        let headers = resp.headers().clone();
        if let Some(ct) = headers.get(reqwest::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()) {
            let ok = ct.contains("text/") || ct.contains("json") || ct.contains("xml") || ct.contains("html");
            if !ok { return Err(anyhow!("unsupported content-type {}", ct)); }
        }
        if let Some(len) = headers.get(reqwest::header::CONTENT_LENGTH).and_then(|v| v.to_str().ok()).and_then(|v| v.parse::<usize>().ok()) {
            if len > max_bytes { return Err(anyhow!("url body too large: {} bytes", len)); }
        }
        let mut buf = Vec::new();
        let limit = (max_bytes as u64).saturating_add(1);
        let mut limited = resp.take(limit);
        limited.read_to_end(&mut buf).context("failed to read response body")?;
        if buf.len() > max_bytes { return Err(anyhow!("url body exceeded configured limit")); }
        let txt = String::from_utf8_lossy(&buf).to_string();
        if txt.trim().chars().count() < 80 { return Err(anyhow!("url body too small after download")); }
        Ok(txt)
    }

    fn web_source_quality(url: &str) -> f32 {
        let low = url.to_lowercase();
        let mut score: f32 = if low.starts_with("https://") { 0.42 } else { 0.28 };
        for good in [".edu", ".gov", ".org", "wikipedia.org", "github.com", "docs.", "rust-lang.org", "arxiv.org", "huggingface.co", "mozilla.org"] {
            if low.contains(good) { score += 0.18; }
        }
        for bad in ["/ads", "doubleclick", "utm_", "click?", "tracking", "bit.ly", "t.co/"] {
            if low.contains(bad) { score -= 0.16; }
        }
        score.clamp(0.0, 1.0)
    }

    fn strip_html(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        let mut in_tag = false;
        for ch in s.chars() {
            match ch { '<' => in_tag = true, '>' => { in_tag = false; out.push(' '); }, _ if !in_tag => out.push(ch), _ => {} }
        }
        out.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    }

    fn shell_escape(s: &str) -> String { format!("'{}'", s.replace('\'', "'\\''")) }
}
