pub mod nilo_module53_hich_fusion_layer {
    use anyhow::{Context, Result};
    use chrono::Utc;
    use rustfft::{FftPlanner, num_complex::Complex};
    use serde::{Deserialize, Serialize};
    use std::collections::{BTreeMap, VecDeque};
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::net::{TcpListener, TcpStream};
    use std::path::{Path, PathBuf};
    use std::thread;
    use std::time::Duration;

    const DEFAULT_SAMPLE_RATE: u32 = 44_100;
    const DEFAULT_DURATION_SEC: u32 = 420;
    const BYTES_PER_SAMPLE: u64 = 2;
    const WAV_HEADER_SIZE: u64 = 44;

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct HarmonicLayerConfig {
        pub sample_rate: u32,
        pub duration_sec: u32,
        pub base_freq: f32,
        pub compression_ratio: f32,
        pub entropy_warning: f32,
        pub density_warning: f32,
        pub fixed_wav_bytes: u64,
        pub network_enabled: bool,
        pub network_port: u16,
        pub security_lock_enabled: bool,
        pub frequency_lock_hz: f32,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct HarmonicHealth {
        pub timestamp: String,
        pub status: String,
        pub density: f32,
        pub entropy: f32,
        pub samples_scanned: u64,
        pub core_file: String,
        pub self_healed: bool,
        pub recommendation: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TemporalSlot {
        pub id: String,
        pub start_sample: u64,
        pub end_sample: u64,
        pub start_sec: f32,
        pub end_sec: f32,
        pub energy: f32,
        pub created_at: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct CollisionProposal {
        pub id: String,
        pub topic_a: String,
        pub topic_b: String,
        pub synthesis: String,
        pub target_slot: Option<String>,
        pub created_at: String,
        pub status: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct RadarFrame {
        pub timestamp: String,
        pub density: f32,
        pub entropy: f32,
        pub dominant_bins: Vec<(usize, f32)>,
        pub active_topic: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct FusionManifest {
        pub enabled: bool,
        pub root: String,
        pub harmonic_core: String,
        pub status_file: String,
        pub radar_file: String,
        pub temporal_slots_file: String,
        pub collision_queue_file: String,
        pub network_sync_file: String,
        pub features: Vec<String>,
        pub notes: Vec<String>,
    }

    pub fn bootstrap(model_root: &Path) -> Result<PathBuf> {
        let brain_root = locate_brain_root(model_root)?;
        let fusion_dir = brain_root.join("hich_fusion");
        fs::create_dir_all(&fusion_dir)?;
        let cfg = HarmonicLayerConfig::from_env();
        let core_path = fusion_dir.join("NILO_HARMONIC_CORE.wav");
        let mut self_healed = false;
        if !core_path.exists() || fs::metadata(&core_path).map(|m| m.len()).unwrap_or(0) < WAV_HEADER_SIZE + 1024 {
            create_base_wav(&core_path, &cfg)?;
            self_healed = true;
        }
        let mut health = assess_core_health(&core_path, &cfg)?;
        if health.status == "SILENT" || health.status == "CORRUPT" {
            create_base_wav(&core_path, &cfg)?;
            health = assess_core_health(&core_path, &cfg)?;
            self_healed = true;
        }
        health.self_healed = self_healed;
        if health.density > cfg.density_warning || health.entropy > cfg.entropy_warning {
            spectral_prune(&core_path, &cfg)?;
            health = assess_core_health(&core_path, &cfg)?;
            health.recommendation = "Spectral pruning was applied because density/entropy was above threshold.".into();
        }
        let topics = collect_topics(&brain_root, model_root);
        let slots = load_or_create_temporal_slots(&fusion_dir, &core_path, &cfg, &topics)?;
        let proposals = build_collision_proposals(&topics, &slots);
        write_jsonl(fusion_dir.join("knowledge_collider_queue.jsonl"), &proposals)?;
        let radar = make_radar_frame(&core_path, &cfg, topics.get(0).cloned().unwrap_or_else(|| "nilo autonomous harmonic monitoring".into()))?;
        append_jsonl(fusion_dir.join("radar_frames.jsonl"), &radar)?;
        write_radar_html(&fusion_dir)?;
        let network_manifest = write_network_manifest(&fusion_dir, &cfg)?;
        if cfg.network_enabled {
            start_network_listener(core_path.clone(), cfg.network_port);
        }
        write_json(fusion_dir.join("harmonic_config.json"), &cfg)?;
        write_json(fusion_dir.join("harmonic_health.json"), &health)?;
        let manifest = FusionManifest {
            enabled: true,
            root: fusion_dir.display().to_string(),
            harmonic_core: core_path.display().to_string(),
            status_file: fusion_dir.join("HICH_FUSION_STATUS.md").display().to_string(),
            radar_file: fusion_dir.join("radar_frames.jsonl").display().to_string(),
            temporal_slots_file: fusion_dir.join("temporal_slots.json").display().to_string(),
            collision_queue_file: fusion_dir.join("knowledge_collider_queue.jsonl").display().to_string(),
            network_sync_file: network_manifest.display().to_string(),
            features: vec![
                "fixed-size wav harmonic memory".into(),
                "entropy and saturation monitor".into(),
                "spectral pruning".into(),
                "guardian self-healing memory reconstruction".into(),
                "temporal slot storage".into(),
                "knowledge collider proposals".into(),
                "radar UI data stream".into(),
                "optional wave network sync".into(),
                "frequency lock metadata".into(),
            ],
            notes: vec![
                "This layer is auxiliary to the main mmap tensor/wave brain; it does not replace safetensors/GGUF extraction.".into(),
                "Network sync is disabled unless NILO_WAVE_SYNC=1.".into(),
                "Frequency lock stores metadata and masking plan; it does not claim cryptographic security.".into(),
            ],
        };
        write_json(fusion_dir.join("hich_fusion_manifest.json"), &manifest)?;
        write_status_md(&fusion_dir, &health, &manifest, proposals.len(), slots.len())?;
        append_autonomous_notification(&brain_root, &health, &manifest)?;
        Ok(fusion_dir)
    }

    impl HarmonicLayerConfig {
        pub fn from_env() -> Self {
            let sample_rate = env_u32("NILO_HICH_SAMPLE_RATE", DEFAULT_SAMPLE_RATE);
            let duration_sec = env_u32("NILO_HICH_DURATION_SEC", DEFAULT_DURATION_SEC);
            let fixed_wav_bytes = WAV_HEADER_SIZE + sample_rate as u64 * duration_sec as u64 * BYTES_PER_SAMPLE;
            Self {
                sample_rate,
                duration_sec,
                base_freq: env_f64("NILO_HICH_BASE_FREQ", 432.0),
                compression_ratio: env_f64("NILO_HICH_COMPRESSION", 0.61803398875).clamp(0.01, 0.99),
                entropy_warning: env_f64("NILO_HICH_ENTROPY_WARN", 7.7),
                density_warning: env_f64("NILO_HICH_DENSITY_WARN", 0.72),
                fixed_wav_bytes,
                network_enabled: env_bool("NILO_WAVE_SYNC"),
                network_port: env_u32("NILO_WAVE_SYNC_PORT", 9999) as u16,
                security_lock_enabled: env_bool("NILO_FREQUENCY_LOCK"),
                frequency_lock_hz: env_f64("NILO_FREQUENCY_LOCK_HZ", 18_000.0),
            }
        }
    }

    fn locate_brain_root(model_root: &Path) -> Result<PathBuf> {
        let candidates = [
            model_root.join("gptoss/nilo_wave_brain"),
            model_root.join("nilo_wave_brain"),
            model_root.join("phi4/nilo_wave_brain"),
            PathBuf::from("./model_dir/gptoss/nilo_wave_brain"),
            PathBuf::from("./nilo_wave_brain"),
        ];
        for c in &candidates { if c.exists() { return Ok(c.clone()); } }
        fs::create_dir_all(&candidates[0])?;
        Ok(candidates[0].clone())
    }

    fn create_base_wav(path: &Path, cfg: &HarmonicLayerConfig) -> Result<()> {
        let mut f = File::create(path)?;
        let data_bytes = cfg.sample_rate as u32 * cfg.duration_sec as u32 * 2;
        write_wav_header(&mut f, cfg.sample_rate, data_bytes)?;
        let total_samples = cfg.sample_rate as usize * cfg.duration_sec as usize;
        let chunk = 4096usize;
        let mut written = 0usize;
        while written < total_samples {
            let n = (total_samples - written).min(chunk);
            let mut buf = Vec::with_capacity(n * 2);
            for i in 0..n {
                let t = (written + i) as f32 / cfg.sample_rate as f32;
                let base = (2.0 * std::f32::consts::PI * cfg.base_freq * t).sin();
                let phi = (2.0 * std::f32::consts::PI * cfg.base_freq * 1.61803398875 * t).sin();
                let v = ((base + phi) * 0.12 * i16::MAX as f32) as i16;
                buf.extend_from_slice(&v.to_le_bytes());
            }
            f.write_all(&buf)?;
            written += n;
        }
        Ok(())
    }

    fn write_wav_header(f: &mut File, sample_rate: u32, data_bytes: u32) -> Result<()> {
        let byte_rate = sample_rate * 2;
        let block_align = 2u16;
        f.write_all(b"RIFF")?;
        f.write_all(&(36u32 + data_bytes).to_le_bytes())?;
        f.write_all(b"WAVEfmt ")?;
        f.write_all(&16u32.to_le_bytes())?;
        f.write_all(&1u16.to_le_bytes())?;
        f.write_all(&1u16.to_le_bytes())?;
        f.write_all(&sample_rate.to_le_bytes())?;
        f.write_all(&byte_rate.to_le_bytes())?;
        f.write_all(&block_align.to_le_bytes())?;
        f.write_all(&16u16.to_le_bytes())?;
        f.write_all(b"data")?;
        f.write_all(&data_bytes.to_le_bytes())?;
        Ok(())
    }

    fn assess_core_health(path: &Path, cfg: &HarmonicLayerConfig) -> Result<HarmonicHealth> {
        let mut f = File::open(path).with_context(|| format!("open {:?}", path))?;
        let meta = f.metadata()?;
        if meta.len() < WAV_HEADER_SIZE + 2 {
            return Ok(health("CORRUPT", path, 0.0, 0.0, 0, false, "Core file is too small."));
        }
        f.seek(SeekFrom::Start(WAV_HEADER_SIZE))?;
        let mut hist = vec![0u64; 256];
        let mut total_abs = 0.0f32;
        let mut count = 0u64;
        let mut buf = vec![0u8; 1024 * 1024];
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 { break; }
            for ch in buf[..n].chunks_exact(2) {
                let v = i16::from_le_bytes([ch[0], ch[1]]) as f32 / i16::MAX as f32;
                total_abs += v.abs();
                let bin = (((v + 1.0) * 0.5 * 255.0).round() as isize).clamp(0, 255) as usize;
                hist[bin] += 1;
                count += 1;
            }
        }
        if count == 0 { return Ok(health("SILENT", path, 0.0, 0.0, 0, false, "No samples found.")); }
        let density = total_abs / count as f32;
        let entropy = shannon_entropy(&hist, count);
        let status = if density < 0.000001 { "SILENT" } else if density > cfg.density_warning || entropy > cfg.entropy_warning { "DENSE" } else { "STABLE" };
        let recommendation = match status {
            "STABLE" => "Harmonic memory is stable.".to_string(),
            "DENSE" => "Run spectral pruning or allocate a quieter temporal slot before more injections.".to_string(),
            "SILENT" => "Guardian should reconstruct base harmonics.".to_string(),
            _ => "Check file integrity.".to_string(),
        };
        Ok(health(status, path, density, entropy, count, false, &recommendation))
    }

    fn health(status: &str, path: &Path, density: f32, entropy: f32, samples: u64, healed: bool, rec: &str) -> HarmonicHealth {
        HarmonicHealth { timestamp: chrono::Utc::now().to_rfc3339(), status: status.into(), density, entropy, samples_scanned: samples, core_file: path.display().to_string(), self_healed: healed, recommendation: rec.into() }
    }

    fn shannon_entropy(hist: &[u64], total: u64) -> f32 {
        if total == 0 { return 0.0; }
        hist.iter().filter(|&&v| v > 0).map(|&v| { let p = v as f32 / total as f32; -p * p.log2() }).sum()
    }

    fn spectral_prune(path: &Path, cfg: &HarmonicLayerConfig) -> Result<()> {
        let max_samples = (cfg.sample_rate as usize * 16).max(4096);
        let mut f = OpenOptions::new().read(true).write(true).open(path)?;
        f.seek(SeekFrom::Start(WAV_HEADER_SIZE))?;
        let mut raw = vec![0u8; max_samples * 2];
        let n = f.read(&mut raw)?;
        let sample_count = n / 2;
        if sample_count < 1024 { return Ok(()); }
        let mut data: Vec<Complex<f32>> = raw[..sample_count * 2].chunks_exact(2).map(|ch| Complex { re: i16::from_le_bytes([ch[0], ch[1]]) as f32 / i16::MAX as f32, im: 0.0 }).collect();
        let mut planner = FftPlanner::<f32>::new();
        planner.plan_fft_forward(sample_count).process(&mut data);
        let mut mags: Vec<f32> = data.iter().map(|c| c.norm()).collect();
        mags.sort_by(|a,b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let threshold = mags[((mags.len() as f32 * 0.15) as usize).min(mags.len()-1)];
        for c in &mut data { if c.norm() < threshold { *c = Complex { re: 0.0, im: 0.0 }; } }
        planner.plan_fft_inverse(sample_count).process(&mut data);
        let mut out = Vec::with_capacity(sample_count * 2);
        for c in data { let v = ((c.re / sample_count as f32).clamp(-1.0, 1.0) * i16::MAX as f32) as i16; out.extend_from_slice(&v.to_le_bytes()); }
        f.seek(SeekFrom::Start(WAV_HEADER_SIZE))?;
        f.write_all(&out)?;
        Ok(())
    }

    fn collect_topics(brain_root: &Path, model_root: &Path) -> Vec<String> {
        let mut topics = Vec::new();
        let status = brain_root.join("autonomous_status.md");
        if let Ok(s) = fs::read_to_string(status) {
            for line in s.lines() {
                let trimmed = line.trim().trim_start_matches('-').trim();
                if trimmed.len() > 8 && trimmed.len() < 160 && !trimmed.starts_with('#') && !trimmed.contains("status") { topics.push(trimmed.to_string()); }
            }
        }
        for name in ["gptoss", "phi4", "deepseek", "qwen", "gemma", "flux", "jina", "llama"] {
            if model_root.join(name).exists() { topics.push(format!("{} model capability and wave alignment", name)); }
        }
        if topics.len() < 2 {
            topics.push("wave-native memory stability".into());
            topics.push("multi-brain research synthesis".into());
        }
        topics.sort(); topics.dedup(); topics.truncate(32); topics
    }

    fn load_or_create_temporal_slots(fusion_dir: &Path, core_path: &Path, cfg: &HarmonicLayerConfig, topics: &[String]) -> Result<Vec<TemporalSlot>> {
        let path = fusion_dir.join("temporal_slots.json");
        if path.exists() {
            if let Ok(slots) = serde_json::from_str::<Vec<TemporalSlot>>(&fs::read_to_string(&path)?) { return Ok(slots); }
        }
        let energies = second_energy_map(core_path, cfg)?;
        let mut used = vec![false; energies.len()];
        let mut slots = Vec::new();
        for topic in topics.iter().take(16) {
            let mut best = None;
            for (i, e) in energies.iter().enumerate() {
                if !used[i] && best.map(|(_, be): (usize, f32)| *e < be).unwrap_or(true) { best = Some((i, *e)); }
            }
            if let Some((sec, energy)) = best {
                used[sec] = true;
                slots.push(TemporalSlot { id: stable_id(topic), start_sample: sec as u64 * cfg.sample_rate as u64, end_sample: (sec as u64 + 1) * cfg.sample_rate as u64, start_sec: sec as f32, end_sec: sec as f32 + 1.0, energy, created_at: chrono::Utc::now().to_rfc3339() });
            }
        }
        write_json(&path, &slots)?;
        Ok(slots)
    }

    fn second_energy_map(path: &Path, cfg: &HarmonicLayerConfig) -> Result<Vec<f32>> {
        let mut f = File::open(path)?;
        f.seek(SeekFrom::Start(WAV_HEADER_SIZE))?;
        let mut energies = Vec::new();
        let mut buf = vec![0u8; cfg.sample_rate as usize * 2];
        loop {
            let n = f.read(&mut buf)?;
            if n < 2 { break; }
            let mut acc: f32 = 0.0; let mut c: f32 = 0.0;
            for ch in buf[..n].chunks_exact(2) { let v = i16::from_le_bytes([ch[0], ch[1]]) as f32 / i16::MAX as f32; acc += v*v; c += 1.0; }
            energies.push((acc / c.max(1.0)).sqrt());
        }
        if energies.is_empty() { energies.push(0.0); }
        Ok(energies)
    }

    fn build_collision_proposals(topics: &[String], slots: &[TemporalSlot]) -> Vec<CollisionProposal> {
        let mut q = Vec::new();
        for i in 0..topics.len().min(8) {
            let a = &topics[i];
            let b = &topics[(i + 1) % topics.len()];
            q.push(CollisionProposal { id: format!("collision_{}", i), topic_a: a.clone(), topic_b: b.clone(), synthesis: format!("Investigate the bridge between '{}' and '{}' using multi-brain council, then encode the refined result into a quiet harmonic temporal slot.", a, b), target_slot: slots.get(i % slots.len().max(1)).map(|s| s.id.clone()), created_at: chrono::Utc::now().to_rfc3339(), status: "pending-council-review".into() });
        }
        q
    }

    fn make_radar_frame(core_path: &Path, cfg: &HarmonicLayerConfig, active_topic: String) -> Result<RadarFrame> {
        let mut f = File::open(core_path)?;
        f.seek(SeekFrom::Start(WAV_HEADER_SIZE))?;
        let n_samples = 4096usize;
        let mut raw = vec![0u8; n_samples * 2];
        let n = f.read(&mut raw)?;
        let samples = (n/2).max(1);
        let mut data: Vec<Complex<f32>> = raw[..samples*2].chunks_exact(2).map(|ch| Complex { re: i16::from_le_bytes([ch[0], ch[1]]) as f32 / i16::MAX as f32, im: 0.0 }).collect();
        let density = data.iter().map(|c| c.re.abs()).sum::<f32>() / data.len() as f32;
        let hist = histogram(&data);
        let entropy = shannon_entropy(&hist, data.len() as u64);
        let mut planner = FftPlanner::<f32>::new();
        planner.plan_fft_forward(samples).process(&mut data);
        let mut bins: Vec<(usize, f32)> = data.iter().take(samples/2).enumerate().map(|(i,c)| (i,c.norm())).collect();
        bins.sort_by(|a,b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        bins.truncate(24);
        Ok(RadarFrame { timestamp: chrono::Utc::now().to_rfc3339(), density, entropy, dominant_bins: bins, active_topic })
    }

    fn histogram(data: &[Complex<f32>]) -> Vec<u64> {
        let mut h = vec![0u64; 256];
        for c in data { let bin = (((c.re.clamp(-1.0,1.0)+1.0)*0.5*255.0).round() as usize).min(255); h[bin]+=1; }
        h
    }

    fn write_radar_html(dir: &Path) -> Result<()> {
        let html = r#"<!doctype html><html><head><meta charset='utf-8'><title>NILO Harmonic Radar</title><style>body{background:#030712;color:#d1fae5;font-family:monospace;padding:24px}.card{border:1px solid #164e63;border-radius:16px;padding:16px;margin:12px 0;background:#07111f}canvas{width:100%;max-width:900px;height:360px;background:#000;border:1px solid #155e75;border-radius:14px}</style></head><body><h1>NILO Harmonic Radar</h1><p>Open <code>radar_frames.jsonl</code> for live frames. This static view can be served by the embedded dashboard or opened directly.</p><canvas id='c' width='900' height='360'></canvas><div class='card' id='info'>Waiting for radar data...</div><script>async function draw(){let r=await fetch('radar_frames.jsonl').catch(()=>null); if(!r){return} let t=await r.text(); let lines=t.trim().split('\n'); let j=JSON.parse(lines[lines.length-1]); let c=document.getElementById('c'),x=c.getContext('2d'); x.clearRect(0,0,c.width,c.height); x.strokeStyle='#22d3ee'; x.beginPath(); for(let i=0;i<j.dominant_bins.length;i++){let b=j.dominant_bins[i]; let px=i*(c.width/j.dominant_bins.length); let h=Math.min(330,b[1]*4); x.moveTo(px,350); x.lineTo(px,350-h);} x.stroke(); document.getElementById('info').innerText='topic='+j.active_topic+' density='+j.density.toFixed(4)+' entropy='+j.entropy.toFixed(4)} draw(); setInterval(draw,5000)</script></body></html>"#;
        fs::write(dir.join("radar.html"), html)?;
        Ok(())
    }

    fn write_network_manifest(dir: &Path, cfg: &HarmonicLayerConfig) -> Result<PathBuf> {
        let p = dir.join("wave_network_sync.json");
        let mut m = BTreeMap::new();
        m.insert("enabled", cfg.network_enabled.to_string());
        m.insert("port", cfg.network_port.to_string());
        m.insert("mode", if cfg.network_enabled { "listen" } else { "disabled" }.to_string());
        m.insert("note", "Set NILO_WAVE_SYNC=1 to listen for harmonic wave segments. Incoming data is stored as pending sync, not blindly merged into the main tensor brain.".to_string());
        write_json(&p, &m)?;
        Ok(p)
    }

    fn start_network_listener(core_path: PathBuf, port: u16) {
        thread::spawn(move || {
            let listener = match TcpListener::bind(("0.0.0.0", port)) { Ok(l) => l, Err(_) => return };
            for stream in listener.incoming().flatten() { let _ = handle_sync_stream(stream, &core_path); }
        });
    }

    fn handle_sync_stream(mut stream: TcpStream, core_path: &Path) -> Result<()> {
        let mut buf = Vec::new();
        stream.set_read_timeout(Some(Duration::from_secs(10))).ok();
        stream.take(10 * 1024 * 1024).read_to_end(&mut buf)?;
        let pending = core_path.with_file_name(format!("pending_wave_sync_{}.bin", Utc::now().timestamp_millis()));
        fs::write(pending, &buf)?;
        Ok(())
    }

    fn append_autonomous_notification(brain_root: &Path, health: &HarmonicHealth, manifest: &FusionManifest) -> Result<()> {
        let event = serde_json::json!({
            "ts": chrono::Utc::now().to_rfc3339(),
            "event": "hich_fusion_layer_ready",
            "message": format!("Harmonic layer status={} density={:.4} entropy={:.4}. Radar/status available under {}", health.status, health.density, health.entropy, manifest.root),
            "source": "nilo-module53-hich-fusion"
        });
        append_jsonl(brain_root.join("autonomous_events.jsonl"), &event)?;
        Ok(())
    }

    fn write_status_md(dir: &Path, h: &HarmonicHealth, m: &FusionManifest, collisions: usize, slots: usize) -> Result<()> {
        let mut s = String::new();
        s.push_str("# NILO module53 HICH Fusion Layer\n\n");
        s.push_str(&format!("Status: **{}**\n\nDensity: `{:.6}`\n\nEntropy: `{:.6}`\n\nSamples scanned: `{}`\n\nSelf-healed: `{}`\n\n", h.status, h.density, h.entropy, h.samples_scanned, h.self_healed));
        s.push_str(&format!("Temporal slots: `{}`\n\nKnowledge collision proposals: `{}`\n\n", slots, collisions));
        s.push_str("## Added from HICH archive\n");
        for f in &m.features { s.push_str(&format!("- {}\n", f)); }
        s.push_str("\n## Recommendation\n");
        s.push_str(&h.recommendation);
        s.push('\n');
        fs::write(dir.join("HICH_FUSION_STATUS.md"), s)?;
        Ok(())
    }

    fn stable_id(s: &str) -> String {
        let mut h = 1469598103934665603u64;
        for b in s.as_bytes() { h ^= *b as u64; h = h.wrapping_mul(1099511628211); }
        format!("slot_{:016x}", h)
    }

    fn env_bool(k: &str) -> bool { nilo_core::env_bool(k) }
    fn env_u32(k: &str, d: u32) -> u32 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }
    fn env_f64(k: &str, d: f32) -> f32 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }
    fn write_json<P: AsRef<Path>, T: Serialize + ?Sized>(p: P, v: &T) -> Result<()> { fs::write(p, serde_json::to_string_pretty(v)?)?; Ok(()) }
    fn write_jsonl<P: AsRef<Path>, T: Serialize>(p: P, items: &[T]) -> Result<()> { let mut s=String::new(); for it in items { s.push_str(&serde_json::to_string(it)?); s.push('\n'); } fs::write(p,s)?; Ok(()) }
    fn append_jsonl<P: AsRef<Path>, T: Serialize>(p: P, item: &T) -> Result<()> { let mut f=OpenOptions::new().create(true).append(true).open(p)?; writeln!(f,"{}",serde_json::to_string(item)?)?; Ok(()) }
}
