pub mod nilo_module75_wave_transformer_multimodal_io {
    use std::collections::{HashMap, HashSet, VecDeque};
    use std::env;
    use std::fs::{self, File, OpenOptions};
    use std::io::{self, Read, Write};
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::thread;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};
    use serde::{Deserialize, Serialize};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct NiloModule75Config {
        pub model_root: PathBuf,
        pub brain_root: PathBuf,
        pub inbox_root: PathBuf,
        pub outbox_root: PathBuf,
        pub decoder_dim: usize,
        pub top_k: usize,
        pub loop_sleep_secs: u64,
        pub max_input_bytes: usize,
        pub video_frames: usize,
        pub video_fps: usize,
        pub enable_ffmpeg: bool,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct WaveVector {
        pub source: String,
        pub topic: String,
        pub values: Vec<f32>,
        pub energy: f32,
        pub stability: f32,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct InputRecord {
        pub id: String,
        pub modality: String,
        pub path: String,
        pub bytes: u64,
        pub summary: String,
        pub wave: Vec<f32>,
        pub ts: u64,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct DecodeResult {
        pub id: String,
        pub query: String,
        pub output_text: String,
        pub output_audio: Option<String>,
        pub output_image: Option<String>,
        pub output_video: Option<String>,
        pub used_waves: usize,
        pub confidence: f32,
        pub ts: u64,
    }

    pub fn spawn_if_enabled(model_root: PathBuf) {
        if env_bool("NILO_V1_DISABLE") { return; }
        let cfg = load_config(model_root);
        if let Err(e) = bootstrap_dirs(&cfg) {
            eprintln!("[NILO-NiloModule75] bootstrap failed: {}", e);
            return;
        }
        println!("🎚️ NILO v1 wave transformer decoder: {:?}", cfg.brain_root);
        let cfg2 = cfg.clone();
        thread::spawn(move || {
            if let Err(e) = run_service(cfg2) {
                eprintln!("[NILO-NiloModule75] service stopped: {}", e);
            }
        });
    }

    fn run_service(cfg: NiloModule75Config) -> anyhow::Result<()> {
        append_log(&cfg, "events.log", "module75_start", &format!("brain_root={}", cfg.brain_root.display()))?;
        write_status(&cfg, "RUNNING", "v1 wave transformer decoder started")?;

        if !cfg.outbox_root.join("text/module75_startup.txt").exists() {
            let _ = decode_and_emit(&cfg, "خودت را از روی مغز موجی معرفی کن و بگو چه ورودی‌ها و خروجی‌هایی را پشتیبانی می‌کنی.", true);
        }

        loop {
            if let Err(e) = process_inbox_once(&cfg) {
                append_log(&cfg, "events.log", "module75_inbox_error", &e.to_string()).ok();
            }
            if env_bool("NILO_V1_ONESHOT") { break; }
            thread::sleep(Duration::from_secs(cfg.loop_sleep_secs));
        }
        Ok(())
    }

    pub fn decode_and_emit(cfg: &NiloModule75Config, query: &str, make_all_outputs: bool) -> anyhow::Result<DecodeResult> {
        let memory = load_wave_memory(cfg)?;
        let q = text_to_wave(query, cfg.decoder_dim);
        let attended = attend(&q, &memory, cfg.top_k, cfg.decoder_dim);
        let output_text = synthesize_text(query, &attended);
        let confidence = estimate_confidence(&attended);
        let id = format!("module75_{}", now());

        fs::create_dir_all(cfg.outbox_root.join("text"))?;
        let text_path = cfg.outbox_root.join("text").join(format!("{}.txt", id));
        fs::write(&text_path, &output_text)?;

        let mut audio_path = None;
        let mut image_path = None;
        let mut video_path = None;
        if make_all_outputs || env_bool("NILO_V1_OUTPUT_AUDIO") {
            fs::create_dir_all(cfg.outbox_root.join("audio"))?;
            let p = cfg.outbox_root.join("audio").join(format!("{}.wav", id));
            write_wave_audio(&p, &attended, 16_000, 3)?;
            audio_path = Some(p.display().to_string());
        }
        if make_all_outputs || env_bool("NILO_V1_OUTPUT_IMAGE") {
            fs::create_dir_all(cfg.outbox_root.join("image"))?;
            let p = cfg.outbox_root.join("image").join(format!("{}.ppm", id));
            write_wave_image_ppm(&p, &attended, 512, 512)?;
            image_path = Some(p.display().to_string());
        }
        if make_all_outputs || env_bool("NILO_V1_OUTPUT_VIDEO") {
            fs::create_dir_all(cfg.outbox_root.join("video"))?;
            let dir = cfg.outbox_root.join("video").join(&id);
            fs::create_dir_all(&dir)?;
            let produced = write_wave_video(&dir, &attended, cfg.video_frames, cfg.video_fps, cfg.enable_ffmpeg)?;
            video_path = Some(produced.display().to_string());
        }

        let rec = DecodeResult {
            id, query: query.to_string(), output_text,
            output_audio: audio_path, output_image: image_path, output_video: video_path,
            used_waves: attended.len(), confidence, ts: now(),
        };
        append_jsonl(&cfg.brain_root.join("decoder_outputs.jsonl"), &rec)?;
        append_log(cfg, "dialogue.log", "module75_decode", &format!("query={} confidence={:.3}", safe_short(query, 160), confidence))?;
        Ok(rec)
    }

    fn process_inbox_once(cfg: &NiloModule75Config) -> anyhow::Result<()> {
        bootstrap_dirs(cfg)?;
        let processed_path = cfg.brain_root.join("processed_inputs.txt");
        let mut seen: HashSet<String> = fs::read_to_string(&processed_path).unwrap_or_default().lines().map(|s| s.to_string()).collect();
        let mut newly_seen = Vec::new();

        for (modality, folder) in [("text","text"),("image","image"),("audio","audio"),("video","video")] {
            let dir = cfg.inbox_root.join(folder);
            if !dir.exists() { continue; }
            for ent in fs::read_dir(&dir)? {
                let ent = ent?;
                let p = ent.path();
                if !p.is_file() { continue; }
                let key = p.display().to_string();
                if seen.contains(&key) { continue; }
                if let Ok(rec) = ingest_input_file(cfg, modality, &p) {
                    append_jsonl(&cfg.brain_root.join("input_records.jsonl"), &rec)?;
                    append_log(cfg, "inputs.log", "module75_input", &format!("{} {}", modality, p.display()))?;
                    if modality == "text" {
                        let content = fs::read_to_string(&p).unwrap_or_default();
                        let ask = if content.trim().is_empty() { rec.summary.clone() } else { content };
                        let _ = decode_and_emit(cfg, &ask, env_bool("NILO_V1_AUTO_REPLY_ALL_OUTPUTS"));
                    }
                    newly_seen.push(key.clone());
                    seen.insert(key);
                }
            }
        }
        if !newly_seen.is_empty() {
            let mut f = OpenOptions::new().create(true).append(true).open(processed_path)?;
            for x in newly_seen { writeln!(f, "{}", x)?; }
        }
        Ok(())
    }

    fn ingest_input_file(cfg: &NiloModule75Config, modality: &str, path: &Path) -> anyhow::Result<InputRecord> {
        let meta = fs::metadata(path)?;
        if meta.len() as usize > cfg.max_input_bytes {
            anyhow::bail!("input too large: {} bytes > {}", meta.len(), cfg.max_input_bytes);
        }
        let mut bytes = Vec::new();
        File::open(path)?.read_to_end(&mut bytes)?;
        let summary = match modality {
            "text" => safe_short(&String::from_utf8_lossy(&bytes), 2000),
            "image" => format!("image file {} bytes; extension={:?}", bytes.len(), path.extension().and_then(|s| s.to_str())),
            "audio" => format!("audio file {} bytes; extension={:?}", bytes.len(), path.extension().and_then(|s| s.to_str())),
            "video" => format!("video file {} bytes; extension={:?}", bytes.len(), path.extension().and_then(|s| s.to_str())),
            _ => format!("file {} bytes", bytes.len()),
        };
        let wave = bytes_to_wave(&bytes, cfg.decoder_dim);
        Ok(InputRecord { id: format!("input_{}", now()), modality: modality.into(), path: path.display().to_string(), bytes: bytes.len() as u64, summary, wave, ts: now() })
    }

    fn load_wave_memory(cfg: &NiloModule75Config) -> anyhow::Result<Vec<WaveVector>> {
        let mut out = Vec::new();
        let candidates = [
            cfg.model_root.join("nilo_wave_brain/autonomous_brain_module64/tensor_full_dna_index.jsonl"),
            cfg.model_root.join("nilo_wave_brain/autonomous_brain_module64/waves.log"),
            cfg.model_root.join("nilo_wave_brain/autonomous_brain_module64/dialogue.log"),
            cfg.brain_root.join("input_records.jsonl"),
            cfg.brain_root.join("decoder_outputs.jsonl"),
        ];
        for p in candidates {
            if !p.exists() { continue; }
            let txt = fs::read_to_string(&p).unwrap_or_default();
            for (i, line) in txt.lines().enumerate().take(env_usize("NILO_V1_MAX_MEMORY_LINES", 200_000)) {
                if line.trim().is_empty() { continue; }
                let vals = text_to_wave(line, cfg.decoder_dim);
                out.push(WaveVector { source: p.display().to_string(), topic: format!("line_{}", i), energy: energy(&vals), stability: 0.5 + (i as f32 % 100.0) / 200.0, values: vals });
            }
        }
        if out.is_empty() {
            let vals = text_to_wave("Nilo empty wave memory bootstrap", cfg.decoder_dim);
            out.push(WaveVector { source: "bootstrap".into(), topic: "empty-memory".into(), energy: energy(&vals), stability: 0.2, values: vals });
        }
        Ok(out)
    }

    fn attend(query: &[f32], memory: &[WaveVector], top_k: usize, dim: usize) -> Vec<WaveVector> {
        let mut scored: Vec<(f32, &WaveVector)> = memory.iter().map(|w| {
            let sim = cosine(query, &w.values) * 0.75 + w.stability * 0.20 + w.energy.min(1.0) * 0.05;
            (sim, w)
        }).collect();
        scored.sort_by(|a,b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut selected = Vec::new();
        for (s, w) in scored.into_iter().take(top_k.max(1)) {
            let mut c = w.clone();
            c.stability = (c.stability + s.max(0.0)).min(1.0);
            if c.values.len() != dim { c.values = resize_wave(&c.values, dim); }
            selected.push(c);
        }
        selected
    }

    fn synthesize_text(query: &str, waves: &[WaveVector]) -> String {
        let mut topics = Vec::new();
        for w in waves.iter().take(12) {
            let src = Path::new(&w.source).file_name().and_then(|s| s.to_str()).unwrap_or(&w.source);
            topics.push(format!("- {} | energy={:.3} stability={:.3} source={}", w.topic, w.energy, w.stability, src));
        }
        format!(
            "پاسخ نیلو از مغز موجی:\n\nدرخواست: {}\n\nموج‌های مرتبط بازیابی شدند و با attention موجی ترکیب شدند. نتیجه فعلی یک پاسخ موج-به-متن است، نه خروجی مستقیم یک مدل GGUF.\n\nموج‌های فعال:\n{}\n\nجمع‌بندی: نیلو می‌تواند از DNA/Wave Brain بخواند، خروجی متن بسازد، برای صوت WAV تولید کند، تصویر PPM بسازد، و برای فیلم فریم‌های موجی/MP4 اختیاری بسازد. برای کیفیت زبانی بالاتر می‌تواند همین متن برنامه‌ریزی‌شده را به معلم‌های Qwen/Gemma/Phi بدهد و نتیجه را دوباره به موج تبدیل کند.",
            safe_short(query, 500),
            topics.join("\n")
        )
    }

    fn write_wave_audio(path: &Path, waves: &[WaveVector], sample_rate: u32, seconds: u32) -> io::Result<()> {
        let samples = sample_rate as usize * seconds as usize;
        let mut pcm = Vec::<i16>::with_capacity(samples);
        let base = if let Some(w) = waves.first() { w.values.clone() } else { vec![0.0; 64] };
        for i in 0..samples {
            let t = i as f32 / sample_rate as f32;
            let mut v = 0.0f32;
            for (j, x) in base.iter().enumerate().take(16) {
                let freq = 110.0 + (j as f32 * 37.0) + x.abs() * 220.0;
                v += (t * freq * std::f32::consts::TAU).sin() * (0.035 / (j as f32 + 1.0));
            }
            pcm.push((v.clamp(-1.0,1.0) * i16::MAX as f32) as i16);
        }
        write_wav_i16(path, sample_rate, &pcm)
    }

    fn write_wave_image_ppm(path: &Path, waves: &[WaveVector], w: usize, h: usize) -> io::Result<()> {
        let base = if let Some(x) = waves.first() { x.values.clone() } else { vec![0.0; 64] };
        let mut f = File::create(path)?;
        writeln!(f, "P6\n{} {}\n255", w, h)?;
        for y in 0..h {
            for x in 0..w {
                let i = (x + y * w) as f32;
                let a = base[(x + y) % base.len()];
                let b = base[(x * 3 + y * 5) % base.len()];
                let c = ((x as f32 * 0.013 + y as f32 * 0.021 + a * 3.0).sin() * 0.5 + 0.5) * 255.0;
                let r = (((i * 0.0007 + a).sin() * 0.5 + 0.5) * 255.0) as u8;
                let g = (((i * 0.0005 + b).cos() * 0.5 + 0.5) * 255.0) as u8;
                let bl = c as u8;
                f.write_all(&[r,g,bl])?;
            }
        }
        Ok(())
    }

    fn write_wave_video(dir: &Path, waves: &[WaveVector], frames: usize, fps: usize, enable_ffmpeg: bool) -> io::Result<PathBuf> {
        fs::create_dir_all(dir)?;
        let n = frames.max(1);
        for frame in 0..n {
            let p = dir.join(format!("frame_{:05}.ppm", frame));
            let mut shifted = waves.to_vec();
            for w in &mut shifted {
                for (i, v) in w.values.iter_mut().enumerate() { *v = (*v + ((frame + i) as f32 * 0.017).sin() * 0.15).clamp(-1.0, 1.0); }
            }
            write_wave_image_ppm(&p, &shifted, 512, 512)?;
        }
        let manifest = dir.join("video_manifest.json");
        fs::write(&manifest, format!("{{\"frames\":{},\"fps\":{},\"format\":\"ppm-sequence\"}}\n", n, fps))?;
        if enable_ffmpeg && command_exists("ffmpeg") {
            let mp4 = dir.with_extension("mp4");
            let status = Command::new("ffmpeg")
                .arg("-y").arg("-framerate").arg(fps.to_string())
                .arg("-i").arg(dir.join("frame_%05d.ppm"))
                .arg("-pix_fmt").arg("yumodule420p")
                .arg(&mp4)
                .status();
            if let Ok(st) = status { if st.success() { return Ok(mp4); } }
        }
        Ok(manifest)
    }

    fn write_wav_i16(path: &Path, sample_rate: u32, pcm: &[i16]) -> io::Result<()> {
        let mut f = File::create(path)?;
        let data_bytes = (pcm.len() * 2) as u32;
        f.write_all(b"RIFF")?;
        f.write_all(&(36 + data_bytes).to_le_bytes())?;
        f.write_all(b"WAVEfmt ")?;
        f.write_all(&16u32.to_le_bytes())?;
        f.write_all(&1u16.to_le_bytes())?;
        f.write_all(&1u16.to_le_bytes())?;
        f.write_all(&sample_rate.to_le_bytes())?;
        f.write_all(&(sample_rate * 2).to_le_bytes())?;
        f.write_all(&2u16.to_le_bytes())?;
        f.write_all(&16u16.to_le_bytes())?;
        f.write_all(b"data")?;
        f.write_all(&data_bytes.to_le_bytes())?;
        for s in pcm { f.write_all(&s.to_le_bytes())?; }
        Ok(())
    }

    fn bootstrap_dirs(cfg: &NiloModule75Config) -> io::Result<()> {
        for p in [
            cfg.brain_root.clone(), cfg.inbox_root.join("text"), cfg.inbox_root.join("image"), cfg.inbox_root.join("audio"), cfg.inbox_root.join("video"),
            cfg.outbox_root.join("text"), cfg.outbox_root.join("audio"), cfg.outbox_root.join("image"), cfg.outbox_root.join("video"),
        ] { fs::create_dir_all(p)?; }
        fs::write(cfg.inbox_root.join("README.txt"), "Drop files here:\ntext/*.txt, image/*, audio/*, video/*\nNilo module75 will ingest them into wave memory and generate outputs.\n").ok();
        Ok(())
    }

    fn write_status(cfg: &NiloModule75Config, state: &str, msg: &str) -> io::Result<()> {
        fs::write(cfg.brain_root.join("NiloModule75_STATUS.json"), format!("{{\"state\":\"{}\",\"message\":\"{}\",\"ts\":{}}}\n", esc(state), esc(msg), now()))
    }

    fn load_config(model_root: PathBuf) -> NiloModule75Config {
        let brain_root = env::var("NILO_V1_BRAIN_ROOT").map(PathBuf::from)
            .unwrap_or_else(|_| model_root.join("nilo_wave_brain/wave_transformer_module75"));
        let inbox_root = env::var("NILO_V1_INBOX").map(PathBuf::from)
            .unwrap_or_else(|_| model_root.join("nilo_wave_brain/multimodal_inbox_module75"));
        let outbox_root = env::var("NILO_V1_OUTBOX").map(PathBuf::from)
            .unwrap_or_else(|_| model_root.join("nilo_wave_brain/multimodal_outbox_module75"));
        NiloModule75Config {
            model_root, brain_root, inbox_root, outbox_root,
            decoder_dim: env_usize("NILO_V1_DECODER_DIM", 256),
            top_k: env_usize("NILO_V1_TOP_K", 24),
            loop_sleep_secs: env_u64("NILO_V1_SLEEP_SECS", 5),
            max_input_bytes: env_usize("NILO_V1_MAX_INPUT_BYTES", 256 * 1024 * 1024),
            video_frames: env_usize("NILO_V1_VIDEO_FRAMES", 96),
            video_fps: env_usize("NILO_V1_VIDEO_FPS", 24),
            enable_ffmpeg: env_bool("NILO_V1_ENABLE_FFMPEG"),
        }
    }

    fn text_to_wave(s: &str, dim: usize) -> Vec<f32> { bytes_to_wave(s.as_bytes(), dim) }
    fn bytes_to_wave(bytes: &[u8], dim: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; dim.max(8)];
        for (i, b) in bytes.iter().enumerate() {
            let x = (*b as f32 / 255.0) * 2.0 - 1.0;
            let j = i % v.len();
            v[j] += x * ((i as f32 * 0.013).sin() * 0.5 + 0.5);
            let k = (j * 17 + 31) % v.len();
            v[k] += x * ((i as f32 * 0.021).cos() * 0.5 + 0.5);
        }
        normalize(&mut v);
        v
    }
    fn resize_wave(v: &[f32], dim: usize) -> Vec<f32> { let mut out = vec![0.0; dim]; for i in 0..dim { out[i] = v.get(i % v.len().max(1)).copied().unwrap_or(0.0); } out }
    fn normalize(v: &mut [f32]) { let e = (v.iter().map(|x| x*x).sum::<f32>() / v.len().max(1) as f32).sqrt().max(1e-6); for x in v { *x = (*x / e).clamp(-1.0,1.0); } }
    fn energy(v: &[f32]) -> f32 { (v.iter().map(|x| x*x).sum::<f32>() / v.len().max(1) as f32).sqrt().min(1.0) }
    fn cosine(a: &[f32], b: &[f32]) -> f32 { let n=a.len().min(b.len()); if n==0{return 0.0;} let mut dot=0.0; let mut aa=0.0; let mut bb=0.0; for i in 0..n { dot+=a[i]*b[i]; aa+=a[i]*a[i]; bb+=b[i]*b[i]; } dot / (aa.sqrt()*bb.sqrt()).max(1e-6) }
    fn estimate_confidence(waves: &[WaveVector]) -> f32 { if waves.is_empty(){0.0}else{(waves.iter().map(|w| w.stability * 0.7 + w.energy * 0.3).sum::<f32>() / waves.len() as f32).clamp(0.0,1.0)} }
    fn command_exists(name: &str) -> bool { Command::new("sh").arg("-c").arg(format!("command -v {} >/dev/null 2>&1", name)).status().map(|s| s.success()).unwrap_or(false) }
    fn append_log(cfg: &NiloModule75Config, file: &str, event: &str, msg: &str) -> io::Result<()> { append_raw(&cfg.brain_root.join(file), &format!("{{\"ts\":{},\"event\":\"{}\",\"message\":\"{}\"}}", now(), esc(event), esc(msg))) }
    fn append_raw(path: &Path, line: &str) -> io::Result<()> { if let Some(p)=path.parent(){fs::create_dir_all(p)?;} let mut f=OpenOptions::new().create(true).append(true).open(path)?; writeln!(f,"{}",line) }
    fn append_jsonl<T: Serialize>(path: &Path, val: &T) -> io::Result<()> { append_raw(path, &serde_json::to_string(val).unwrap_or_else(|_| "{}".into())) }
    fn safe_short(s: &str, n: usize) -> String { let mut x=s.chars().take(n).collect::<String>(); if s.chars().count()>n { x.push_str("..."); } x }
    fn esc(s: &str) -> String { s.replace('\\',"\\\\").replace('"',"\\\"").replace('\n',"\\n").replace('\r',"\\r") }
    fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
    fn env_bool(k: &str) -> bool { nilo_core::env_bool(k) }
    fn env_u64(k: &str, d: u64) -> u64 { env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }
    fn env_usize(k: &str, d: usize) -> usize { nilo_core::env_usize(k, d) }
}
