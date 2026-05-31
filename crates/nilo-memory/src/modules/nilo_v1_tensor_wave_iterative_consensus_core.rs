pub mod nilo_v1_tensor_wave_iterative_consensus_core {
    use anyhow::{anyhow, Context, Result};
    use serde::{Deserialize, Serialize};
    use std::cmp::Ordering;
    use std::collections::{HashMap, HashSet};
    use std::fs::{self, File, OpenOptions};
    use std::hash::{Hash, Hasher};
    use std::io::{Read, Seek, SeekFrom, Write, BufRead, BufReader};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::{SystemTime, UNIX_EPOCH};
    use walkdir::WalkDir;

    pub type WaveFloat = f32;

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TensorMetaModule82 {
        pub name: String,
        pub dtype: String,
        pub shape: Vec<usize>,
        pub data_offsets: [u64; 2],
        pub source_file: PathBuf,
        pub data_base: u64,
        pub byte_len: u64,
        pub elem_count: usize,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TensorWaveModule82 {
        pub tensor: TensorMetaModule82,
        pub dims: usize,
        pub samples: Vec<WaveFloat>,
        pub mean: f32,
        pub stddev: f32,
        pub min: f32,
        pub max: f32,
        pub energy: f32,
        pub entropy_hint: f32,
        pub checksum: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TeacherVoteModule82 {
        pub teacher: String,
        pub ok: bool,
        pub answer: String,
        pub score: f32,
        pub error: Option<String>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct StableTensorWaveRecordModule82 {
        pub version: String,
        pub id: String,
        pub created_unix: u64,
        pub source: String,
        pub topic: String,
        pub tensor_name: String,
        pub dtype: String,
        pub shape: Vec<usize>,
        pub wave: Vec<WaveFloat>,
        pub stability: f32,
        pub consensus_score: f32,
        pub teacher_votes: Vec<TeacherVoteModule82>,
        pub summary: String,
        pub corrected_claim: String,
        pub checksum: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct NiloModule82RunReport {
        pub ok: bool,
        pub root: PathBuf,
        pub safetensors_files: usize,
        pub tensors_seen: usize,
        pub tensors_written: usize,
        pub teachers: Vec<String>,
        pub stable_path: PathBuf,
        pub report_path: PathBuf,
        pub notes: Vec<String>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct NiloModule82WaveAnswer {
        pub answer: String,
        pub source: String,
        pub confidence: f32,
        pub hits: Vec<serde_json::Value>,
    }

    pub fn run_full_production_cycle(root: &Path) -> Result<NiloModule82RunReport> {
        let brain = brain_root(root);
        fs::create_dir_all(&brain)?;
        let stable_path = stable_path(root);
        let report_path = brain.join("v1_tensor_wave_verified_stabilization_report.json");
        let st_files = discover_ext(root, "safetensors");
        let gguf_files = discover_ext(root, "gguf");
        let teachers = discover_teachers();
        let max_tensors = env_usize_any(&["NILO_V1_MAX_TENSORS", "NILO_V1_MAX_TENSORS", "NILO_V1_MAX_TENSORS", "NILO_V1_MAX_TENSORS", "NILO_V1_MAX_TENSORS", "NILO_V1_MAX_TENSORS", "NILO_V1_MAX_TENSORS", "NILO_V1_MAX_TENSORS", "NILO_V1_MAX_TENSORS", "NILO_V1_MAX_TENSORS"], 512);
        let dims = env_usize_any(&["NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS"], 1024).max(64);
        let sample_values = env_usize_any(&["NILO_V1_SAMPLE_VALUES", "NILO_V1_SAMPLE_VALUES", "NILO_V1_SAMPLE_VALUES", "NILO_V1_SAMPLE_VALUES", "NILO_V1_SAMPLE_VALUES", "NILO_V1_SAMPLE_VALUES", "NILO_V1_SAMPLE_VALUES", "NILO_V1_SAMPLE_VALUES", "NILO_V1_SAMPLE_VALUES", "NILO_V1_SAMPLE_VALUES"], 8192).max(dims);
        let ask_teachers = env_bool_any(&["NILO_V1_ASK_TEACHERS", "NILO_V1_ASK_TEACHERS", "NILO_V1_ASK_TEACHERS", "NILO_V1_ASK_TEACHERS", "NILO_V1_ASK_TEACHERS", "NILO_V1_ASK_TEACHERS", "NILO_V1_ASK_TEACHERS", "NILO_V1_ASK_TEACHERS", "NILO_V1_ASK_TEACHERS", "NILO_V1_ASK_TEACHERS"]);
        let rounds = env_usize_any(&["NILO_V1_STABILIZATION_ROUNDS", "NILO_V1_STABILIZATION_ROUNDS", "NILO_V1_STABILIZATION_ROUNDS", "NILO_V1_STABILIZATION_ROUNDS", "NILO_V1_STABILIZATION_ROUNDS", "NILO_V1_STABILIZATION_ROUNDS", "NILO_V1_STABILIZATION_ROUNDS", "NILO_V1_STABILIZATION_ROUNDS", "NILO_V1_STABILIZATION_ROUNDS"], 3).max(1).min(16);
        let target_stability = env_f32_any(&["NILO_V1_TARGET_STABILITY", "NILO_V1_TARGET_STABILITY", "NILO_V1_TARGET_STABILITY", "NILO_V1_TARGET_STABILITY", "NILO_V1_TARGET_STABILITY", "NILO_V1_TARGET_STABILITY", "NILO_V1_TARGET_STABILITY", "NILO_V1_TARGET_STABILITY", "NILO_V1_TARGET_STABILITY"], 0.86).clamp(0.10, 0.99);
        let mut tensors_seen = 0usize;
        let mut tensors_written = 0usize;
        let mut notes = Vec::new();

        if st_files.is_empty() && gguf_files.is_empty() {
            notes.push("هیچ safetensors یا gguf پیدا نشد؛ model_dir را بررسی کن.".to_string());
        }
        if teachers.is_empty() {
            notes.push("هیچ teacher brain پیدا نشد؛ consensus فقط با self-check عددی انجام می‌شود. برای مقایسه با مغزها Ollama یا NILO_TEACHER_CMD را فعال کن.".to_string());
        }

        let mut all_metas = Vec::new();
        for file in &st_files {
            match read_safetensors_header(file) {
                Ok(mut metas) => all_metas.append(&mut metas),
                Err(e) => notes.push(format!("safetensors header failed {:?}: {}", file, e)),
            }
        }
        for file in &gguf_files {
            match read_gguf_tensor_index(file) {
                Ok(mut metas) => all_metas.append(&mut metas),
                Err(e) => notes.push(format!("gguf index failed {:?}: {}", file, e)),
            }
        }

        for meta in all_metas.into_iter() {
            tensors_seen += 1;
            if tensors_written >= max_tensors { break; }
            let mut wave = match tensor_to_wave(&meta, dims, sample_values) {
                Ok(w) => w,
                Err(e) => { notes.push(format!("skip tensor {}: {}", meta.name, e)); continue; }
            };
            let topic = tensor_topic(&meta.name);
            let mut claim = build_self_claim(&wave, &topic);
            let mut all_votes = Vec::new();
            let mut consensus = 0.35f32;
            let mut stability = numeric_stability(&wave, consensus);

            if ask_teachers && !teachers.is_empty() {
                for round in 0..rounds {
                    let votes = ask_teacher_consensus(&teachers, &topic, &claim, round + 1, rounds);
                    if !votes.is_empty() {
                        consensus = average_vote_score(&votes);
                        let corrected = best_correction(&votes).unwrap_or_else(|| claim.clone());
                        let correction_wave = text_wave(&corrected, wave.dims);
                        let alpha = (0.10 + 0.18 * consensus).clamp(0.05, 0.32);
                        blend_wave(&mut wave.samples, &correction_wave, alpha);
                        stability = numeric_stability(&wave, consensus);
                        claim = format!("{}\n[v1 round {}/{} consensus={:.3} stability={:.3}] {}", build_self_claim(&wave, &topic), round + 1, rounds, consensus, stability, corrected);
                        all_votes.extend(votes);
                    }
                    if stability >= target_stability && consensus >= 0.70 { break; }
                }
            }

            if let Some(evidence) = source_verification_note(&topic, &claim) {
                claim = format!("{}\n[source-verification] {}", claim, evidence);
                consensus = (consensus + 0.08).clamp(0.0, 1.0);
            }
            if all_votes.is_empty() { stability = numeric_stability(&wave, consensus); }
            let rec = StableTensorWaveRecordModule82 {
                version: "v1_tensor_wave_verified_source_checked_memory".to_string(),
                id: format!("{}-{}", now_unix(), short_hash(&(meta.source_file.display().to_string()+&meta.name+&meta.dtype))),
                created_unix: now_unix(),
                source: meta.source_file.display().to_string(),
                topic,
                tensor_name: meta.name.clone(),
                dtype: meta.dtype.clone(),
                shape: meta.shape.clone(),
                wave: wave.samples.clone(),
                stability,
                consensus_score: consensus,
                teacher_votes: all_votes,
                summary: build_self_claim(&wave, &tensor_topic(&meta.name)),
                corrected_claim: claim,
                checksum: wave.checksum.clone(),
            };
            append_jsonl(&stable_path, &rec)?;
            append_jsonl(&legacy_stable_path(root), &rec).ok();
            tensors_written += 1;
        }

        let report = NiloModule82RunReport {
            ok: true,
            root: root.to_path_buf(),
            safetensors_files: st_files.len(),
            tensors_seen,
            tensors_written,
            teachers: teachers.iter().map(|t| t.name.clone()).collect(),
            stable_path: stable_path.clone(),
            report_path: report_path.clone(),
            notes,
        };
        fs::write(&report_path, serde_json::to_string_pretty(&report)?)?;
        Ok(report)
    }

    pub fn answer_from_stable_waves(root: &Path, question: &str) -> Result<Option<NiloModule82WaveAnswer>> {
        let mut paths = vec![stable_path(root), brain_root(root).join("unified_stable_tensor_wave_memory_module88.jsonl"), brain_root(root).join("unified_stable_tensor_wave_memory_module87.jsonl"), brain_root(root).join("unified_stable_tensor_wave_memory_module86.jsonl"), brain_root(root).join("unified_stable_tensor_wave_memory_module85.jsonl"), legacy_stable_path(root), brain_root(root).join("stable_wave_memory.jsonl")];
        paths.retain(|p| p.exists());
        if paths.is_empty() { return Ok(None); }
        let dims = env_usize_any(&["NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS"], 1024).max(64);
        let q = text_wave(question, dims);
        let min_score = env_f32_any(&["NILO_V1_MIN_ANSWER_RESONANCE", "NILO_V1_MIN_ANSWER_RESONANCE", "NILO_V1_MIN_ANSWER_RESONANCE", "NILO_V1_MIN_ANSWER_RESONANCE", "NILO_V1_MIN_ANSWER_RESONANCE", "NILO_V1_MIN_ANSWER_RESONANCE", "NILO_V1_MIN_ANSWER_RESONANCE", "NILO_V1_MIN_ANSWER_RESONANCE", "NILO_V1_MIN_ANSWER_RESONANCE", "NILO_V1_MIN_ANSWER_RESONANCE"], 0.18);
        let mut hits: Vec<(f32, StableTensorWaveRecordModule82)> = Vec::new();
        for p in paths {
            if let Ok(file) = File::open(&p) {
                let reader = BufReader::new(file);
                for line in reader.lines().flatten() {
                    if line.trim().is_empty() { continue; }
                    if let Ok(rec) = serde_json::from_str::<StableTensorWaveRecordModule82>(&line) {
                        let score = cosine(&q, &rec.wave) * rec.stability.max(0.05) * rec.consensus_score.max(0.10);
                        hits.push((score, rec));
                    }
                }
            }
        }
        hits.sort_by(|a,b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
        let answer_top_k = env_usize_any(&[
            "NILO_V1_ANSWER_TOP_K", "NILO_V1_ANSWER_TOP_K", "NILO_V1_ANSWER_TOP_K", "NILO_V1_ANSWER_TOP_K",
            "NILO_V1_ANSWER_TOP_K", "NILO_V1_ANSWER_TOP_K", "NILO_V1_ANSWER_TOP_K", "NILO_V1_ANSWER_TOP_K",
            "NILO_V1_ANSWER_TOP_K", "NILO_V1_ANSWER_TOP_K", "NILO_V1_ANSWER_TOP_K", "NILO_V1_ANSWER_TOP_K",
            "NILO_V1_ANSWER_TOP_K", "NILO_V1_ANSWER_TOP_K"
        ], 7).max(1);
        hits.truncate(answer_top_k);
        if hits.is_empty() || hits[0].0 < min_score { return Ok(None); }
        let mut answer = String::new();
        answer.push_str("پاسخ از حافظه موجی پایدار v1 ساخته شد. ابتدا resonance روی موج‌های تثبیت‌شده انجام شد؛ اگر NILO_V1_WAVE_DECODER_CMD فعال باشد، همین شواهد برای decoder خارجی هم فرستاده می‌شود.\n\n");
        let mut evidence_context = String::new();
        for (i, (score, rec)) in hits.iter().enumerate() {
            let line = format!("{}. [{} | resonance {:.3} | stability {:.3} | consensus {:.3}] {}\n", i+1, rec.topic, score, rec.stability, rec.consensus_score, compact_text(&rec.corrected_claim, 700));
            evidence_context.push_str(&line);
            answer.push_str(&line);
        }
        if let Some(decoded) = external_wave_decoder_answer(question, &evidence_context) {
            answer.push_str("\n[external-wave-decoder]\n");
            answer.push_str(&decoded);
            answer.push('\n');
        } else if let Some(decoded) = native_wave_decoder_answer(question, &hits) {
            answer.push_str("\n[native-wave-decoder-module94]\n");
            answer.push_str(&decoded);
            answer.push('\n');
        }
        Ok(Some(NiloModule82WaveAnswer {
            answer,
            source: "module94-unified-stable-tensor-wave-memory+native-decoder+optional-external-decoder".to_string(),
            confidence: hits[0].0.clamp(0.0, 1.0),
            hits: hits.into_iter().map(|(score, r)| serde_json::json!({"score":score,"topic":r.topic,"tensor":r.tensor_name,"dtype":r.dtype,"shape":r.shape,"stability":r.stability,"consensus":r.consensus_score,"summary":r.corrected_claim})).collect(),
        }))
    }

    fn native_wave_decoder_answer(question: &str, hits: &[(f32, StableTensorWaveRecordModule82)]) -> Option<String> {
        if hits.is_empty() { return None; }
        let mut strong = Vec::new();
        let mut weak = Vec::new();
        let mut conflicts = Vec::new();
        let ql = question.to_lowercase();
        for (score, rec) in hits.iter().take(12) {
            let trusted = *score >= 0.22 && rec.stability >= 0.55 && rec.consensus_score >= 0.45;
            let line = format!(
                "topic='{}', tensor='{}', resonance={:.3}, stability={:.3}, consensus={:.3}, claim={}",
                rec.topic, rec.tensor_name, score, rec.stability, rec.consensus_score, compact_text(&rec.corrected_claim, 520)
            );
            if trusted { strong.push(line); } else { weak.push(line); }
            let cl = rec.corrected_claim.to_lowercase();
            if (ql.contains("آیا") || ql.contains("درسته") || ql.contains("درست")) && (cl.contains("unknown") || cl.contains("uncertain") || cl.contains("خطا")) {
                conflicts.push(format!("ابهام در {} / {}", rec.topic, rec.tensor_name));
            }
        }
        let best = &hits[0].1;
        let best_score = hits[0].0;
        let mut out = String::new();
        out.push_str("این پاسخ با decoder داخلی موجی module94 ساخته شده است؛ یعنی بدون اجبار به LLM خارجی، موج پرسش با حافظه پایدار مقایسه شده و شواهد دارای stability/consensus بالاتر اولویت گرفته‌اند.\n");
        out.push_str(&format!("نتیجه اصلی: نزدیک‌ترین ناحیه حافظه به سؤال، topic '{}' و tensor '{}' است؛ امتیاز resonance {:.3} است.\n", best.topic, best.tensor_name, best_score));
        if !strong.is_empty() {
            out.push_str("\nشواهد قوی:\n");
            for (i, line) in strong.iter().take(5).enumerate() {
                out.push_str(&format!("{}. {}\n", i + 1, line));
            }
        }
        if !weak.is_empty() {
            out.push_str("\nشواهد ضعیف/نیازمند بررسی:\n");
            for (i, line) in weak.iter().take(3).enumerate() {
                out.push_str(&format!("{}. {}\n", i + 1, line));
            }
        }
        if !conflicts.is_empty() {
            out.push_str("\nهشدار conflict/uncertainty:\n");
            for c in conflicts.iter().take(5) { out.push_str(&format!("- {}\n", c)); }
        }
        out.push_str("\nجمع‌بندی عملی: این decoder هنوز متن را از وزن خام مدل تولید نمی‌کند؛ اما برخلاف نسخه‌های قبلی فقط evidence dump نیست و بر اساس resonance، stability، consensus و conflict score پاسخ ساختاریافته می‌سازد. برای پاسخ خلاقانه یا استدلال زبانی بلند، fallback به teacher/LLM همچنان مفید است.
");
        Some(out.chars().take(6000).collect())
    }

    fn external_wave_decoder_answer(question: &str, evidence_context: &str) -> Option<String> {
        let cmdline = std::env::var("NILO_V1_WAVE_DECODER_CMD").or_else(|_| std::env::var("NILO_V1_WAVE_DECODER_CMD")).ok()?;
        if cmdline.trim().is_empty() { return None; }
        let mut parts = cmdline.split_whitespace();
        let exe = parts.next()?;
        let out = Command::new(exe)
            .args(parts)
            .arg(compact_text(question, 2000))
            .arg(compact_text(evidence_context, 12000))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .ok()?;
        if !out.status.success() { return Some(format!("decoder_cmd_failed: {}", compact_text(&String::from_utf8_lossy(&out.stderr), 500))); }
        let text: String = String::from_utf8_lossy(&out.stdout).trim().chars().take(4000).collect();
        if text.is_empty() { None } else { Some(text) }
    }

    fn discover_ext(root: &Path, ext: &str) -> Vec<PathBuf> {
        WalkDir::new(root).follow_links(false).into_iter().filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_file())
            .map(|e| e.into_path())
            .filter(|p| p.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case(ext)).unwrap_or(false))
            .collect()
    }

    fn read_safetensors_header(path: &Path) -> Result<Vec<TensorMetaModule82>> {
        let mut f = File::open(path)?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len > 512 * 1024 * 1024 { return Err(anyhow!("safetensors header too large")); }
        let mut header = vec![0u8; header_len as usize];
        f.read_exact(&mut header)?;
        let json: serde_json::Value = serde_json::from_slice(&header)?;
        let obj = json.as_object().ok_or_else(|| anyhow!("invalid safetensors header json"))?;
        let data_base = 8 + header_len;
        let file_len = fs::metadata(path)?.len();
        let mut out = Vec::new();
        for (name, item) in obj {
            if name == "__metadata__" { continue; }
            let dtype = item.get("dtype").and_then(|x| x.as_str()).unwrap_or("UNKNOWN").to_string();
            let shape = item.get("shape").and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|v| v.as_u64().map(|u| u as usize)).collect::<Vec<_>>()).unwrap_or_default();
            let offs = item.get("data_offsets").and_then(|x| x.as_array()).ok_or_else(|| anyhow!("missing data_offsets for {}", name))?;
            if offs.len() != 2 { return Err(anyhow!("bad data_offsets for {}", name)); }
            let start = offs[0].as_u64().ok_or_else(|| anyhow!("bad start for {}", name))?;
            let end = offs[1].as_u64().ok_or_else(|| anyhow!("bad end for {}", name))?;
            if data_base + end > file_len || end < start { return Err(anyhow!("tensor offset outside file for {}", name)); }
            let elem_count = shape.iter().copied().fold(1usize, |a,b| a.saturating_mul(b.max(1)));
            out.push(TensorMetaModule82 { name: name.clone(), dtype, shape, data_offsets: [start, end], source_file: path.to_path_buf(), data_base, byte_len: end-start, elem_count });
        }
        Ok(out)
    }

    fn read_gguf_tensor_index(path: &Path) -> Result<Vec<TensorMetaModule82>> {
        let mut r = BinReader::open(path)?;
        let magic = r.read_u32()?;
        if magic != 0x46554747 { return Err(anyhow!("not GGUF magic")); }
        let version = r.read_u32()?;
        if version < 2 || version > 3 { return Err(anyhow!("unsupported GGUF version {}", version)); }
        let tensor_count = r.read_u64()? as usize;
        let kv_count = r.read_u64()? as usize;
        let mut alignment = 32u64;
        for _ in 0..kv_count {
            let key = r.read_string()?;
            let ty = r.read_u32()?;
            if key == "general.alignment" {
                if let Some(v) = r.read_scalar_u64_for_type(ty)? { alignment = v.max(1); }
                else { skip_gguf_value(&mut r, ty)?; }
            } else {
                skip_gguf_value(&mut r, ty)?;
            }
        }
        let mut tmp = Vec::new();
        for _ in 0..tensor_count {
            let name = r.read_string()?;
            let n_dims = r.read_u32()? as usize;
            let mut shape = Vec::new();
            for _ in 0..n_dims { shape.push(r.read_u64()? as usize); }
            let ggml_type = r.read_u32()?;
            let rel_offset = r.read_u64()?;
            tmp.push((name, shape, ggml_type, rel_offset));
        }
        let data_start = align_to(r.pos()?, alignment);
        let file_len = fs::metadata(path)?.len();
        let mut out = Vec::new();
        for i in 0..tmp.len() {
            let (name, shape, typ, rel) = &tmp[i];
            let start = data_start.saturating_add(*rel);
            let end = if i + 1 < tmp.len() { data_start.saturating_add(tmp[i+1].3) } else { file_len };
            if start >= file_len { continue; }
            let end = end.min(file_len).max(start);
            let (dtype, approx_elems) = gguf_dtype_and_elems(*typ, shape);
            out.push(TensorMetaModule82 { name: name.clone(), dtype, shape: shape.clone(), data_offsets: [start - data_start, end - data_start], source_file: path.to_path_buf(), data_base: data_start, byte_len: end-start, elem_count: approx_elems });
        }
        Ok(out)
    }

    struct BinReader { f: File }
    impl BinReader {
        fn open(path: &Path) -> Result<Self> { Ok(Self { f: File::open(path)? }) }
        fn pos(&mut self) -> Result<u64> { Ok(self.f.stream_position()?) }
        fn read_exact<const N: usize>(&mut self) -> Result<[u8; N]> { let mut b=[0u8; N]; self.f.read_exact(&mut b)?; Ok(b) }
        fn read_u8(&mut self) -> Result<u8> { Ok(self.read_exact::<1>()?[0]) }
        fn read_u16(&mut self) -> Result<u16> { Ok(u16::from_le_bytes(self.read_exact::<2>()?)) }
        fn read_u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.read_exact::<4>()?)) }
        fn read_u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.read_exact::<8>()?)) }
        fn read_string(&mut self) -> Result<String> { let len = self.read_u64()? as usize; if len > 64*1024*1024 { return Err(anyhow!("GGUF string too large")); } let mut b=vec![0u8; len]; self.f.read_exact(&mut b)?; Ok(String::from_utf8_lossy(&b).to_string()) }
        fn skip(&mut self, n: u64) -> Result<()> { self.f.seek(SeekFrom::Current(n as i64))?; Ok(()) }
        fn read_scalar_u64_for_type(&mut self, ty: u32) -> Result<Option<u64>> {
            match ty { 4 => Ok(Some(self.read_u32()? as u64)), 5 => Ok(Some(self.read_u32()? as u64)), 10 => Ok(Some(self.read_u64()?)), 11 => Ok(Some(self.read_u64()?)), _ => Ok(None) }
        }
    }

    fn skip_gguf_value(r: &mut BinReader, ty: u32) -> Result<()> {
        match ty {
            0 | 1 | 7 => r.skip(1),
            2 | 3 => r.skip(2),
            4 | 5 | 6 => r.skip(4),
            8 => { let _ = r.read_string()?; Ok(()) }
            9 => { let elem_ty = r.read_u32()?; let n = r.read_u64()?; for _ in 0..n { skip_gguf_value(r, elem_ty)?; } Ok(()) }
            10 | 11 | 12 => r.skip(8),
            _ => Err(anyhow!("unknown GGUF metadata type {}", ty)),
        }
    }

    fn gguf_dtype_and_elems(t: u32, shape: &[usize]) -> (String, usize) {
        let elems = shape.iter().copied().fold(1usize, |a,b| a.saturating_mul(b.max(1)));
        let name = match t { 0=>"F32", 1=>"F16", 2=>"Q4_0", 3=>"Q4_1", 6=>"Q5_0", 7=>"Q5_1", 8=>"Q8_0", 9=>"Q8_1", 10=>"Q2_K", 11=>"Q3_K", 12=>"Q4_K", 13=>"Q5_K", 14=>"Q6_K", 15=>"Q8_K", 16=>"IQ2_XXS", 17=>"IQ2_XS", 18=>"IQ3_XXS", 19=>"IQ1_S", 20=>"IQ4_NL", 21=>"IQ3_S", 22=>"IQ2_S", 23=>"IQ4_XS", 24=>"I8", 25=>"I16", 26=>"I32", 27=>"I64", 28=>"F64", 29=>"IQ1_M", 30=>"BF16", _=>"GGML_UNKNOWN" };
        (name.to_string(), elems)
    }

    fn align_to(x: u64, a: u64) -> u64 { if a <= 1 { x } else { ((x + a - 1) / a) * a } }

    fn tensor_to_wave(meta: &TensorMetaModule82, dims: usize, sample_values: usize) -> Result<TensorWaveModule82> {
        let vals = decode_tensor_samples(meta, sample_values)?;
        if vals.is_empty() { return Err(anyhow!("no sample values")); }
        let mean = vals.iter().copied().sum::<f32>() / vals.len() as f32;
        let var = vals.iter().map(|v| { let d=*v-mean; d*d }).sum::<f32>() / vals.len() as f32;
        let stddev = var.sqrt().max(1e-6);
        let min = vals.iter().copied().fold(f32::INFINITY, f32::min);
        let max = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut samples = vec![0.0f32; dims];
        for (i, v) in vals.iter().enumerate() {
            let z = ((*v - mean) / stddev).clamp(-8.0, 8.0) / 8.0;
            let phase1 = ((i as f32 + 1.0) * 0.0245436926).sin();
            let phase2 = ((i as f32 + 1.0) * 0.0122718463).cos();
            samples[i % dims] += z * phase1;
            samples[(i * 17 + 11) % dims] += z * 0.5;
            samples[(i * 41 + 23) % dims] += z.abs().sqrt() * phase2 * 0.20;
        }
        stabilize_samples(&mut samples);
        let energy = samples.iter().map(|v| v*v).sum::<f32>();
        let entropy_hint = entropy_hint(&samples);
        let checksum = short_hash(&format!("{}{:?}{:.6}{:.6}{:.6}{:.6}", meta.name, meta.shape, mean, stddev, min, max));
        Ok(TensorWaveModule82 { tensor: meta.clone(), dims, samples, mean, stddev, min, max, energy, entropy_hint, checksum })
    }

    fn decode_tensor_samples(meta: &TensorMetaModule82, sample_values: usize) -> Result<Vec<f32>> {
        let dtype = meta.dtype.to_ascii_uppercase();
        if is_gguf_quant_dtype(&dtype) {
            return decode_gguf_quant_samples(meta, sample_values);
        }
        let mut f = File::open(&meta.source_file)?;
        let bpe = bytes_per_elem(&meta.dtype).unwrap_or(1);
        let total_values = if bpe > 0 { (meta.byte_len as usize) / bpe } else { 0 };
        let want = sample_values.min(total_values.max(1));
        let step = ((total_values.max(1) as f64 / want.max(1) as f64).ceil() as usize).max(1);
        let mut vals = Vec::with_capacity(want);
        let mut buf = vec![0u8; bpe.max(1)];
        let mut idx = 0usize;
        while idx < total_values && vals.len() < want {
            let off = meta.data_base + meta.data_offsets[0] + (idx * bpe) as u64;
            if off + bpe as u64 > meta.data_base + meta.data_offsets[1] { break; }
            f.seek(SeekFrom::Start(off))?;
            f.read_exact(&mut buf[..bpe])?;
            let v = decode_value(&meta.dtype, &buf[..bpe]);
            if v.is_finite() { vals.push(v); }
            idx = idx.saturating_add(step);
        }
        Ok(vals)
    }

    fn is_gguf_quant_dtype(dtype: &str) -> bool {
        matches!(dtype,
            "Q4_0" | "Q4_1" | "Q5_0" | "Q5_1" | "Q8_0" | "Q8_1" |
            "Q2_K" | "Q3_K" | "Q4_K" | "Q5_K" | "Q6_K" | "Q8_K" |
            "IQ1_S" | "IQ1_M" | "IQ2_XXS" | "IQ2_XS" | "IQ2_S" |
            "IQ3_XXS" | "IQ3_S" | "IQ4_NL" | "IQ4_XS")
    }

    fn decode_gguf_quant_samples(meta: &TensorMetaModule82, sample_values: usize) -> Result<Vec<f32>> {
        let dtype = meta.dtype.to_ascii_uppercase();
        let mut f = File::open(&meta.source_file)?;
        let start = meta.data_base + meta.data_offsets[0];
        let end = meta.data_base + meta.data_offsets[1];
        if end <= start { return Ok(Vec::new()); }
        let (block_bytes, values_per_block) = match dtype.as_str() {
            "Q4_0" => (18usize, 32usize),
            "Q4_1" => (20usize, 32usize),
            "Q5_0" => (22usize, 32usize),
            "Q5_1" => (24usize, 32usize),
            "Q8_0" => (34usize, 32usize),
            "Q8_1" => (36usize, 32usize),
            "Q2_K" => (84usize, 256usize),
            "Q3_K" => (110usize, 256usize),
            "Q4_K" => (144usize, 256usize),
            "Q5_K" => (176usize, 256usize),
            "Q6_K" => (210usize, 256usize),
            "Q8_K" => (292usize, 256usize),
            "IQ1_S" | "IQ1_M" => (32usize, 256usize),
            "IQ2_XXS" | "IQ2_XS" | "IQ2_S" => (64usize, 256usize),
            "IQ3_XXS" | "IQ3_S" => (96usize, 256usize),
            "IQ4_NL" | "IQ4_XS" => (144usize, 256usize),
            _ => return decode_quantized_as_bytes(meta, sample_values),
        };
        let total_blocks = ((end - start) as usize) / block_bytes;
        if total_blocks == 0 { return decode_quantized_as_bytes(meta, sample_values); }
        let want_blocks = ((sample_values + values_per_block - 1) / values_per_block).max(1).min(total_blocks);
        let step = ((total_blocks as f64 / want_blocks as f64).ceil() as usize).max(1);
        let mut vals = Vec::with_capacity(sample_values.min(want_blocks * values_per_block));
        let mut block = vec![0u8; block_bytes];
        let mut bi = 0usize;
        while bi < total_blocks && vals.len() < sample_values {
            let off = start + (bi * block_bytes) as u64;
            f.seek(SeekFrom::Start(off))?;
            f.read_exact(&mut block)?;
            decode_gguf_block(&dtype, &block, &mut vals, sample_values);
            bi = bi.saturating_add(step);
        }
        if vals.is_empty() { decode_quantized_as_bytes(meta, sample_values) } else { Ok(vals) }
    }

    fn decode_gguf_block(dtype: &str, block: &[u8], out: &mut Vec<f32>, limit: usize) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        match dtype {
            "Q4_0" => {
                for byte in &block[2..18] {
                    let lo = ((*byte & 0x0f) as i32 - 8) as f32 * d;
                    let hi = (((*byte >> 4) & 0x0f) as i32 - 8) as f32 * d;
                    if out.len() < limit { out.push(lo); }
                    if out.len() < limit { out.push(hi); }
                }
            }
            "Q4_1" => {
                let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
                for byte in &block[4..20] {
                    let lo = ((*byte & 0x0f) as f32) * d + m;
                    let hi = (((*byte >> 4) & 0x0f) as f32) * d + m;
                    if out.len() < limit { out.push(lo); }
                    if out.len() < limit { out.push(hi); }
                }
            }
            "Q5_0" => {
                let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
                for i in 0..32usize {
                    let byte = block[6 + i / 2];
                    let low = if i % 2 == 0 { byte & 0x0f } else { (byte >> 4) & 0x0f };
                    let high = ((qh >> i) & 1) as u8;
                    let q = (low | (high << 4)) as i32;
                    if out.len() < limit { out.push((q - 16) as f32 * d); }
                }
            }
            "Q5_1" => {
                let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
                let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
                for i in 0..32usize {
                    let byte = block[8 + i / 2];
                    let low = if i % 2 == 0 { byte & 0x0f } else { (byte >> 4) & 0x0f };
                    let high = ((qh >> i) & 1) as u8;
                    let q = (low | (high << 4)) as f32;
                    if out.len() < limit { out.push(q * d + m); }
                }
            }
            "Q8_0" => {
                for q in &block[2..34] {
                    if out.len() < limit { out.push((*q as i8 as f32) * d); }
                }
            }
            "Q8_1" => {
                for q in &block[4..36] {
                    if out.len() < limit { out.push((*q as i8 as f32) * d); }
                }
            }
            "Q2_K" | "Q3_K" | "Q4_K" | "Q5_K" | "Q6_K" | "Q8_K" |
            "IQ1_S" | "IQ1_M" | "IQ2_XXS" | "IQ2_XS" | "IQ2_S" |
            "IQ3_XXS" | "IQ3_S" | "IQ4_NL" | "IQ4_XS" => {
                decode_profiled_quant_block(dtype, block, out, limit);
            }
            _ => {}
        }
    }

    fn decode_profiled_quant_block(dtype: &str, block: &[u8], out: &mut Vec<f32>, limit: usize) {
        let scale_hint = if block.len() >= 2 {
            let h = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            if h.is_finite() && h.abs() > 1e-9 { h.abs().min(64.0) } else { 1.0 }
        } else { 1.0 };
        let center = match dtype {
            "Q2_K" => 1.5, "Q3_K" => 3.5, "Q4_K" | "IQ4_NL" | "IQ4_XS" => 7.5,
            "Q5_K" => 15.5, "Q6_K" => 31.5, "Q8_K" => 127.5,
            "IQ1_S" | "IQ1_M" => 0.5, "IQ2_XXS" | "IQ2_XS" | "IQ2_S" => 1.5,
            "IQ3_XXS" | "IQ3_S" => 3.5, _ => 127.5,
        };
        let bits = match dtype {
            "Q2_K" | "IQ2_XXS" | "IQ2_XS" | "IQ2_S" => 2,
            "Q3_K" | "IQ3_XXS" | "IQ3_S" => 3,
            "Q4_K" | "IQ4_NL" | "IQ4_XS" => 4,
            "Q5_K" => 5, "Q6_K" => 6, "Q8_K" => 8,
            "IQ1_S" | "IQ1_M" => 1, _ => 8,
        };
        for b in block.iter().skip(2) {
            let mut byte = *b;
            let groups = (8 / bits).max(1);
            let mask = ((1u16 << bits) - 1) as u8;
            for _ in 0..groups {
                let q = (byte & mask) as f32;
                let v = ((q - center) / center.max(1.0)) * scale_hint;
                if out.len() < limit { out.push(v.clamp(-64.0, 64.0)); }
                byte >>= bits;
            }
        }
    }

    fn decode_quantized_as_bytes(meta: &TensorMetaModule82, sample_values: usize) -> Result<Vec<f32>> {
        let mut f = File::open(&meta.source_file)?;
        let start = meta.data_base + meta.data_offsets[0];
        let end = meta.data_base + meta.data_offsets[1];
        let total = end.saturating_sub(start) as usize;
        if total == 0 { return Ok(Vec::new()); }
        let want = sample_values.min(total);
        let step = ((total as f64 / want.max(1) as f64).ceil() as usize).max(1);
        let mut vals = Vec::with_capacity(want);
        let mut buf = [0u8;1];
        let mut idx = 0usize;
        while idx < total && vals.len() < want {
            f.seek(SeekFrom::Start(start + idx as u64))?;
            f.read_exact(&mut buf)?;
            vals.push((buf[0] as f32 / 255.0) * 2.0 - 1.0);
            idx = idx.saturating_add(step);
        }
        Ok(vals)
    }

    fn bytes_per_elem(dtype: &str) -> Option<usize> {
        match dtype.to_ascii_uppercase().as_str() {
            "F64" | "I64" | "U64" => Some(8),
            "F32" | "I32" | "U32" => Some(4),
            "F16" | "BF16" | "I16" | "U16" => Some(2),
            "I8" | "U8" | "BOOL" => Some(1),
            x if x.starts_with('Q') || x.starts_with("IQ") || x == "GGML_UNKNOWN" => Some(1),
            _ => None,
        }
    }

    fn decode_value(dtype: &str, b: &[u8]) -> f32 {
        match dtype.to_ascii_uppercase().as_str() {
            "F64" => f64::from_le_bytes(pad8(b)) as f32,
            "F32" => f32::from_le_bytes(pad4(b)),
            "F16" => f16_to_f32(u16::from_le_bytes([b[0], b[1]])),
            "BF16" => f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16),
            "I64" => i64::from_le_bytes(pad8(b)) as f32,
            "U64" => u64::from_le_bytes(pad8(b)) as f32,
            "I32" => i32::from_le_bytes(pad4(b)) as f32,
            "U32" => u32::from_le_bytes(pad4(b)) as f32,
            "I16" => i16::from_le_bytes([b[0], b[1]]) as f32,
            "U16" => u16::from_le_bytes([b[0], b[1]]) as f32,
            "I8" => b[0] as i8 as f32,
            "U8" | "BOOL" => b[0] as f32,
            _ => (b[0] as f32 / 255.0) * 2.0 - 1.0,
        }
    }

    fn pad4(b: &[u8]) -> [u8;4] { let mut a=[0u8;4]; for i in 0..b.len().min(4){a[i]=b[i];} a }
    fn pad8(b: &[u8]) -> [u8;8] { let mut a=[0u8;8]; for i in 0..b.len().min(8){a[i]=b[i];} a }

    fn f16_to_f32(h: u16) -> f32 {
        let s = ((h >> 15) & 0x0001) as u32;
        let e = ((h >> 10) & 0x001f) as u32;
        let f = (h & 0x03ff) as u32;
        let bits = if e == 0 {
            if f == 0 { s << 31 } else {
                let mut e2 = -14i32; let mut f2 = f;
                while (f2 & 0x0400) == 0 { f2 <<= 1; e2 -= 1; }
                f2 &= 0x03ff;
                (s << 31) | (((e2 + 127) as u32) << 23) | (f2 << 13)
            }
        } else if e == 31 { (s << 31) | 0x7f800000 | (f << 13) } else { (s << 31) | ((e + 112) << 23) | (f << 13) };
        f32::from_bits(bits)
    }

    fn stabilize_samples(samples: &mut [f32]) {
        if samples.is_empty() { return; }
        let mean = samples.iter().copied().sum::<f32>() / samples.len() as f32;
        for v in samples.iter_mut() { *v -= mean; }
        let old = samples.to_vec();
        for i in 0..samples.len() {
            let a = old[(i + samples.len() - 1) % samples.len()];
            let b = old[i];
            let c = old[(i + 1) % samples.len()];
            samples[i] = (a + 2.0*b + c) / 4.0;
        }
        let norm = samples.iter().map(|v| v*v).sum::<f32>().sqrt().max(1e-6);
        for v in samples.iter_mut() { *v /= norm; }
    }

    fn blend_wave(base: &mut [f32], other: &[f32], alpha: f32) {
        let n = base.len().min(other.len());
        for i in 0..n { base[i] = base[i] * (1.0 - alpha) + other[i] * alpha; }
        stabilize_samples(base);
    }

    fn entropy_hint(samples: &[f32]) -> f32 {
        let mut buckets = [0usize; 16];
        for v in samples { let idx = (((v.clamp(-1.0,1.0)+1.0)*7.5).round() as usize).min(15); buckets[idx]+=1; }
        let n = samples.len().max(1) as f32;
        let mut h = 0.0;
        for c in buckets { if c>0 { let p=c as f32/n; h -= p*p.log2(); } }
        (h / 4.0).clamp(0.0, 1.0)
    }

    fn tensor_topic(name: &str) -> String {
        let n = name.to_ascii_lowercase();
        if n.contains("attn") || n.contains("q_proj") || n.contains("k_proj") || n.contains("v_proj") { "attention".into() }
        else if n.contains("mlp") || n.contains("gate") || n.contains("up_proj") || n.contains("down_proj") || n.contains("expert") { "mlp_expert".into() }
        else if n.contains("embed") || n.contains("tok_embeddings") { "embedding".into() }
        else if n.contains("norm") { "normalization".into() }
        else if n.contains("lm_head") || n.contains("output") { "output_head".into() }
        else { "general_tensor".into() }
    }

    fn build_self_claim(w: &TensorWaveModule82, topic: &str) -> String {
        format!("Tensor '{}' از نوع {} با shape {:?} در topic '{}' خوانده شد. آمار نمونه: mean={:.6}, std={:.6}, min={:.6}, max={:.6}, energy={:.6}, entropy_hint={:.3}. موج از مقادیر decode شده ساخته شد؛ GGUF Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1 با dequantizer پایه خوانده می‌شود؛ K-quant/IQ در v1 با profile-aware approximate dequant و source-verification hook برای indexing موجی خوانده می‌شود و برای inference دقیق هنوز kernel کامل لازم دارد.",
            w.tensor.name, w.tensor.dtype, w.tensor.shape, topic, w.mean, w.stddev, w.min, w.max, w.energy, w.entropy_hint)
    }


    fn source_verification_note(topic: &str, claim: &str) -> Option<String> {
        if let Ok(cmdline) = std::env::var("NILO_V1_SOURCE_VERIFY_CMD").or_else(|_| std::env::var("NILO_V1_SOURCE_VERIFY_CMD")).or_else(|_| std::env::var("NILO_SOURCE_VERIFY_CMD")) {
            if !cmdline.trim().is_empty() {
                let mut parts = cmdline.split_whitespace();
                if let Some(exe) = parts.next() {
                    let out = Command::new(exe)
                        .args(parts)
                        .arg(topic)
                        .arg(compact_text(claim, 4000))
                        .stdout(Stdio::piped())
                        .stderr(Stdio::piped())
                        .output()
                        .ok()?;
                    if !out.status.success() { return Some(format!("verification_cmd_failed: {}", compact_text(&String::from_utf8_lossy(&out.stderr), 400))); }
                    let note: String = String::from_utf8_lossy(&out.stdout).trim().chars().take(1200).collect();
                    if !note.is_empty() { return Some(note); }
                }
            }
        }
        if let Ok(dir) = std::env::var("NILO_V1_SOURCE_DIR").or_else(|_| std::env::var("NILO_V1_SOURCE_DIR")).or_else(|_| std::env::var("NILO_SOURCE_DIR")) {
            let root = PathBuf::from(dir);
            if root.exists() {
                let mut evidence = Vec::new();
                let keys: Vec<String> = topic.split(|c: char| !c.is_alphanumeric()).filter(|x| x.len() > 2).take(8).map(|x| x.to_ascii_lowercase()).collect();
                let mut stack = vec![root];
                while let Some(path) = stack.pop() {
                    if evidence.len() >= 5 { break; }
                    if let Ok(rd) = fs::read_dir(&path) {
                        for ent in rd.flatten() {
                            let p = ent.path();
                            if p.is_dir() { stack.push(p); continue; }
                            let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
                            if !matches!(ext.as_str(), "txt" | "md" | "json" | "jsonl" | "csv") { continue; }
                            if let Ok(txt) = fs::read_to_string(&p) {
                                let low = txt.to_ascii_lowercase();
                                let hit = keys.iter().filter(|k| low.contains(k.as_str())).count();
                                if hit > 0 { evidence.push(format!("{} matched {} topic terms", p.display(), hit)); }
                            }
                        }
                    }
                }
                if !evidence.is_empty() { return Some(format!("local_source_evidence: {}", evidence.join("; "))); }
            }
        }
        None
    }

    #[derive(Debug, Clone)]
    struct Teacher { name: String, kind: TeacherKind }
    #[derive(Debug, Clone)]
    enum TeacherKind { Ollama(String), External(String) }

    fn discover_teachers() -> Vec<Teacher> {
        let mut out = Vec::new();
        if command_exists("ollama") {
            if let Ok(list) = Command::new("ollama").arg("list").output() {
                let txt = String::from_utf8_lossy(&list.stdout);
                for (i, line) in txt.lines().enumerate() {
                    if i == 0 && line.to_ascii_lowercase().contains("name") { continue; }
                    if let Some(name) = line.split_whitespace().next() {
                        if !name.trim().is_empty() { out.push(Teacher { name: format!("ollama:{}", name), kind: TeacherKind::Ollama(name.to_string()) }); }
                    }
                }
            }
        }
        if let Ok(cmd) = std::env::var("NILO_TEACHER_CMD") {
            if !cmd.trim().is_empty() { out.push(Teacher { name: "external:NILO_TEACHER_CMD".into(), kind: TeacherKind::External(cmd) }); }
        }
        let mut seen = HashSet::new();
        out.retain(|t| seen.insert(t.name.clone()));
        let max_teachers = env_usize("NILO_V1_MAX_TEACHERS", usize::MAX);
        if max_teachers != usize::MAX { out.truncate(max_teachers.max(1)); }
        out
    }

    fn ask_teacher_consensus(teachers: &[Teacher], topic: &str, claim: &str, round: usize, rounds: usize) -> Vec<TeacherVoteModule82> {
        let prompt = format!("You are a strict tensor-wave auditor. Round {round}/{rounds}. Validate or correct this tensor-derived wave record. Topic: {topic}. Claim: {claim}. Check dtype, shape, numeric statistics, and whether the conclusion is overclaimed. Return compact JSON if possible: {{\"verdict\":\"OK|WRONG|UNSURE\",\"confidence\":0.0,\"correction\":\"...\",\"limits\":\"what cannot be inferred from tensors alone\"}}. Do not invent semantic facts that are not supported by tensor metadata/statistics.");
        teachers.iter().map(|t| {
            match ask_teacher(t, &prompt) {
                Ok(answer) => {
                    let score = teacher_score(&answer);
                    TeacherVoteModule82 { teacher: t.name.clone(), ok: score >= 0.45, answer, score, error: None }
                }
                Err(e) => TeacherVoteModule82 { teacher: t.name.clone(), ok: false, answer: String::new(), score: 0.0, error: Some(e.to_string()) }
            }
        }).collect()
    }

    fn ask_teacher(t: &Teacher, prompt: &str) -> Result<String> {
        match &t.kind {
            TeacherKind::Ollama(model) => {
                let out = Command::new("ollama").arg("run").arg(model).arg(prompt).stdout(Stdio::piped()).stderr(Stdio::piped()).output()?;
                if !out.status.success() { return Err(anyhow!("ollama failed: {}", String::from_utf8_lossy(&out.stderr))); }
                Ok(String::from_utf8_lossy(&out.stdout).trim().chars().take(2200).collect())
            }
            TeacherKind::External(cmdline) => {
                let mut parts = cmdline.split_whitespace();
                let exe = parts.next().ok_or_else(|| anyhow!("empty NILO_TEACHER_CMD"))?;
                let out = Command::new(exe).args(parts).arg(prompt).stdout(Stdio::piped()).stderr(Stdio::piped()).output()?;
                if !out.status.success() { return Err(anyhow!("teacher cmd failed: {}", String::from_utf8_lossy(&out.stderr))); }
                Ok(String::from_utf8_lossy(&out.stdout).trim().chars().take(2200).collect())
            }
        }
    }

    fn teacher_score(answer: &str) -> f32 {
        let a = answer.to_ascii_lowercase();
        if a.trim().is_empty() { return 0.0; }
        let mut s = 0.45;
        if a.contains("ok") || a.contains("correct") || a.contains("valid") || a.contains("درست") { s += 0.20; }
        if a.contains("wrong") || a.contains("incorrect") || a.contains("invalid") || a.contains("خطا") || a.contains("اشتباه") { s -= 0.22; }
        if a.contains("dtype") || a.contains("shape") || a.contains("tensor") || a.contains("wave") { s += 0.10; }
        if a.contains("overclaim") || a.contains("cannot infer") || a.contains("نمی‌توان") { s += 0.03; }
        for token in a.split(|c: char| !c.is_ascii_digit() && c != '.') {
            if let Ok(v) = token.parse::<f32>() { if (0.0..=1.0).contains(&v) { s = (s + v) / 2.0; break; } }
        }
        s.clamp(0.0, 1.0)
    }

    fn average_vote_score(votes: &[TeacherVoteModule82]) -> f32 {
        if votes.is_empty() { 0.35 } else { (votes.iter().map(|v| v.score).sum::<f32>() / votes.len() as f32).clamp(0.0, 1.0) }
    }

    fn best_correction(votes: &[TeacherVoteModule82]) -> Option<String> {
        votes.iter().filter(|v| v.ok && !v.answer.trim().is_empty()).max_by(|a,b| a.score.partial_cmp(&b.score).unwrap_or(Ordering::Equal)).map(|v| v.answer.clone())
    }

    fn numeric_stability(w: &TensorWaveModule82, consensus: f32) -> f32 {
        let range_ok = if (w.max - w.min).abs().is_finite() { 0.15 } else { -0.25 };
        let stat = (1.0 / (1.0 + w.stddev.abs().ln_1p().abs() * 0.05)).clamp(0.15, 0.95) * (0.55 + 0.45*w.entropy_hint);
        (stat * 0.62 + consensus.clamp(0.0, 1.0) * 0.38 + range_ok).clamp(0.0, 1.0)
    }

    fn text_wave(text: &str, dims: usize) -> Vec<f32> {
        let mut samples = vec![0.0f32; dims];
        for (i, b) in text.as_bytes().iter().enumerate() {
            let v = (*b as f32 / 255.0) * 2.0 - 1.0;
            samples[i % dims] += v * ((i as f32 + 1.0) * 0.017).sin();
            samples[(i * 31 + 7) % dims] += v * 0.25;
            samples[(i * 53 + 19) % dims] += v.signum() * ((i as f32 + 1.0) * 0.031).cos() * 0.12;
        }
        stabilize_samples(&mut samples);
        samples
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        if n == 0 { return 0.0; }
        let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
        for i in 0..n { dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; }
        if na <= 1e-12 || nb <= 1e-12 { 0.0 } else { dot / (na.sqrt()*nb.sqrt()) }
    }

    fn append_jsonl<T: Serialize>(path: &Path, value: &T) -> Result<()> {
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        let mut f = OpenOptions::new().create(true).append(true).open(path)?;
        writeln!(f, "{}", serde_json::to_string(value)?)?;
        Ok(())
    }

    fn brain_root(root: &Path) -> PathBuf {
        std::env::var("NILO_V1_BRAIN_ROOT").or_else(|_| std::env::var("NILO_V1_BRAIN_ROOT")).or_else(|_| std::env::var("NILO_V1_BRAIN_ROOT")).or_else(|_| std::env::var("NILO_V1_BRAIN_ROOT")).or_else(|_| std::env::var("NILO_V1_BRAIN_ROOT")).or_else(|_| std::env::var("NILO_V1_BRAIN_ROOT")).or_else(|_| std::env::var("NILO_V1_BRAIN_ROOT")).or_else(|_| std::env::var("NILO_V1_BRAIN_ROOT")).or_else(|_| std::env::var("NILO_V1_BRAIN_ROOT")).or_else(|_| std::env::var("NILO_V1_BRAIN_ROOT")).or_else(|_| std::env::var("NILO_BRAIN_ROOT")).map(PathBuf::from).unwrap_or_else(|_| root.join("nilo_wave_brain").join("autonomous_brain_v1"))
    }
    fn stable_path(root: &Path) -> PathBuf { brain_root(root).join("unified_stable_tensor_wave_memory_v1.jsonl") }
    fn legacy_stable_path(root: &Path) -> PathBuf { brain_root(root).join("stable_tensor_wave_memory_module81.jsonl") }
    fn now_unix() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
    fn command_exists(cmd: &str) -> bool { nilo_core::command_exists(cmd) }
    fn env_bool(k: &str) -> bool { nilo_core::env_bool(k) }
    fn env_bool_any(keys: &[&str]) -> bool { nilo_core::env_bool_any(keys) }
    fn env_usize(k: &str, default: usize) -> usize { nilo_core::env_usize(k, default) }
    fn env_usize_any(keys: &[&str], default: usize) -> usize { for k in keys { if let Ok(v) = std::env::var(k) { if let Ok(n) = v.parse::<usize>() { return n; } } } default }
    fn env_f32_any(keys: &[&str], default: f32) -> f32 { for k in keys { if let Ok(v) = std::env::var(k) { if let Ok(n) = v.parse::<f32>() { return n; } } } default }
    fn env_f32(k: &str, default: f32) -> f32 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(default) }
    fn short_hash<T: Hash>(x: &T) -> String { let mut h = std::collections::hash_map::DefaultHasher::new(); x.hash(&mut h); format!("{:016x}", h.finish()) }
    fn compact_text(s: &str, max: usize) -> String { let mut out: String = s.chars().take(max).collect(); if s.chars().count() > max { out.push_str("..."); } out }
}
