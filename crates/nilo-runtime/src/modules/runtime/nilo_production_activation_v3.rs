pub mod nilo_production_activation_v3 {
    use super::*;
    use std::collections::BTreeMap;
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Seek, SeekFrom, Write, BufReader};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use serde::{Deserialize, Serialize};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct HardwareProfile {
        pub cpu_threads: usize,
        pub ram_total_mb: u64,
        pub ram_available_mb: u64,
        pub has_nvidia_smi: bool,
        pub has_rocm_smi: bool,
        pub has_llama_cli: bool,
        pub has_ollama: bool,
        pub recommended_threads: usize,
        pub recommended_chunk_mb: u64,
        pub recommended_mmap_records: u64,
    }

    impl HardwareProfile {
        pub fn detect() -> Self {
            let cpu_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            let (ram_total_mb, ram_available_mb) = read_meminfo_mb().unwrap_or((0, 0));
            let has_nvidia_smi = command_exists("nvidia-smi");
            let has_rocm_smi = command_exists("rocm-smi");
            let has_llama_cli = command_exists("llama-cli") || command_exists("main");
            let has_ollama = command_exists("ollama");

            let recommended_threads = cpu_threads.saturating_sub(2).max(1);
            let recommended_chunk_mb = match ram_available_mb {
                0..=8192 => 128,
                8193..=32768 => 256,
                32769..=65536 => 512,
                _ => 1024,
            };
            let recommended_mmap_records = match ram_total_mb {
                0..=8192 => 128_000,
                8193..=32768 => 512_000,
                32769..=65536 => 1_000_000,
                _ => 2_000_000,
            };

            Self { cpu_threads, ram_total_mb, ram_available_mb, has_nvidia_smi, has_rocm_smi, has_llama_cli, has_ollama, recommended_threads, recommended_chunk_mb, recommended_mmap_records }
        }

        pub fn apply_env_defaults(&self) {
            std::env::set_var("RAYON_NUM_THREADS", self.recommended_threads.to_string());
            if std::env::var("NILO_CHUNK_MB").is_err() {
                std::env::set_var("NILO_CHUNK_MB", self.recommended_chunk_mb.to_string());
            }
        }

        pub fn report(&self) -> String {
            format!(
                "CPU threads={} | RAM total={}MB available={}MB | NVIDIA={} ROCm={} | llama.cpp={} ollama={} | threads={} chunk={}MB mmap_records={}",
                self.cpu_threads, self.ram_total_mb, self.ram_available_mb, self.has_nvidia_smi, self.has_rocm_smi,
                self.has_llama_cli, self.has_ollama, self.recommended_threads, self.recommended_chunk_mb, self.recommended_mmap_records
            )
        }
    }

    fn command_exists(name: &str) -> bool {
        Command::new("sh")
            .arg("-lc")
            .arg(format!("command -v {} >/dev/null 2>&1", shell_escape(name)))
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn shell_escape(s: &str) -> String { s.replace('\\', "\\\\").replace('"', "\\\"") }

    fn read_meminfo_mb() -> anyhow::Result<(u64, u64)> {
        let text = fs::read_to_string("/proc/meminfo")?;
        let mut total = 0u64;
        let mut avail = 0u64;
        for line in text.lines() {
            if line.starts_with("MemTotal:") { total = parse_kb_line(line) / 1024; }
            if line.starts_with("MemAvailable:") { avail = parse_kb_line(line) / 1024; }
        }
        Ok((total, avail))
    }

    fn parse_kb_line(line: &str) -> u64 {
        line.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0)
    }

    #[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
    pub enum ModelFileKind { Safetensors, Gguf, Config, Tokenizer, Other }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct DiscoveredModel {
        pub root: PathBuf,
        pub name: String,
        pub has_config: bool,
        pub has_tokenizer: bool,
        pub safetensors: Vec<PathBuf>,
        pub ggufs: Vec<PathBuf>,
        pub model_type: Option<String>,
        pub architecture: Option<String>,
        pub hidden_size: Option<u64>,
        pub vocab_size: Option<u64>,
        pub preferred_backend: BackendKind,
    }

    #[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
    pub enum BackendKind { InternalMetadata, LlamaCpp, Ollama, ExternalCommand, Unsupported }

    pub struct AutoModelDiscovery;
    impl AutoModelDiscovery {
        pub fn discover(model_dir: &Path, hw: &HardwareProfile) -> anyhow::Result<Vec<DiscoveredModel>> {
            let mut candidates = Vec::new();
            if !model_dir.exists() { anyhow::bail!("model_dir does not exist: {:?}", model_dir); }
            Self::visit_dirs(model_dir, &mut candidates)?;
            let mut out = Vec::new();
            for dir in candidates {
                if let Ok(m) = Self::inspect_dir(&dir, hw) {
                    if m.has_config || !m.safetensors.is_empty() || !m.ggufs.is_empty() { out.push(m); }
                }
            }
            out.sort_by(|a, b| a.root.cmp(&b.root));
            Ok(out)
        }

        fn visit_dirs(dir: &Path, out: &mut Vec<PathBuf>) -> anyhow::Result<()> {
            out.push(dir.to_path_buf());
            for ent in fs::read_dir(dir)? {
                let ent = ent?;
                let p = ent.path();
                if p.is_dir() { Self::visit_dirs(&p, out)?; }
            }
            Ok(())
        }

        fn inspect_dir(dir: &Path, hw: &HardwareProfile) -> anyhow::Result<DiscoveredModel> {
            let mut safetensors = Vec::new();
            let mut ggufs = Vec::new();
            let mut has_tokenizer = false;
            let config_path = dir.join("config.json");
            for ent in fs::read_dir(dir)? {
                let p = ent?.path();
                if !p.is_file() { continue; }
                match classify_file(&p) {
                    ModelFileKind::Safetensors => safetensors.push(p),
                    ModelFileKind::Gguf => ggufs.push(p),
                    ModelFileKind::Tokenizer => has_tokenizer = true,
                    _ => {}
                }
            }
            safetensors.sort();
            ggufs.sort();
            let (model_type, architecture, hidden_size, vocab_size) = if config_path.exists() {
                read_config_summary(&config_path).unwrap_or_default()
            } else { (None, None, None, None) };
            let preferred_backend = if !ggufs.is_empty() && hw.has_llama_cli { BackendKind::LlamaCpp }
                else if hw.has_ollama { BackendKind::Ollama }
                else if !safetensors.is_empty() { BackendKind::InternalMetadata }
                else { BackendKind::Unsupported };
            Ok(DiscoveredModel {
                root: dir.to_path_buf(),
                name: dir.file_name().and_then(|s| s.to_str()).unwrap_or("model").to_string(),
                has_config: config_path.exists(),
                has_tokenizer,
                safetensors,
                ggufs,
                model_type,
                architecture,
                hidden_size,
                vocab_size,
                preferred_backend,
            })
        }

        pub fn write_catalog_json(models: &[DiscoveredModel], out_path: &Path) -> anyhow::Result<()> {
            if let Some(parent) = out_path.parent() { fs::create_dir_all(parent)?; }
            fs::write(out_path, serde_json::to_string_pretty(models)?)?;
            Ok(())
        }
    }

    fn classify_file(path: &Path) -> ModelFileKind {
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
        if ext == "safetensors" { ModelFileKind::Safetensors }
        else if ext == "gguf" { ModelFileKind::Gguf }
        else if name == "config.json" { ModelFileKind::Config }
        else if name.contains("tokenizer") { ModelFileKind::Tokenizer }
        else { ModelFileKind::Other }
    }

    fn read_config_summary(path: &Path) -> anyhow::Result<(Option<String>, Option<String>, Option<u64>, Option<u64>)> {
        let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(path)?)?;
        let model_type = v.get("model_type").and_then(|x| x.as_str()).map(|s| s.to_string());
        let architecture = v.get("architectures").and_then(|x| x.as_array()).and_then(|a| a.first()).and_then(|x| x.as_str()).map(|s| s.to_string())
            .or_else(|| v.get("architecture").and_then(|x| x.as_str()).map(|s| s.to_string()));
        let hidden_size = v.get("hidden_size").or_else(|| v.get("dim")).and_then(|x| x.as_u64());
        let vocab_size = v.get("vocab_size").and_then(|x| x.as_u64());
        Ok((model_type, architecture, hidden_size, vocab_size))
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct SafeTensorEntry {
        pub dtype: String,
        pub shape: Vec<usize>,
        pub data_offsets: [u64; 2],
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TensorChunkRecord {
        pub tensor: String,
        pub source_file: PathBuf,
        pub output_file: PathBuf,
        pub chunk_index: usize,
        pub source_start: u64,
        pub source_end: u64,
        pub bytes: u64,
        pub dtype: String,
        pub shape: Vec<usize>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct ChunkExtractionManifest {
        pub source_file: PathBuf,
        pub output_dir: PathBuf,
        pub chunk_mb: u64,
        pub tensors_seen: usize,
        pub chunks_written: usize,
        pub records: Vec<TensorChunkRecord>,
    }

    pub struct SafeTensorChunkExtractor;
    impl SafeTensorChunkExtractor {
        pub fn read_header(path: &Path) -> anyhow::Result<(u64, BTreeMap<String, SafeTensorEntry>)> {
            let mut f = File::open(path)?;
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf)?;
            let header_len = u64::from_le_bytes(len_buf);
            let mut header = vec![0u8; header_len as usize];
            f.read_exact(&mut header)?;
            let json: serde_json::Value = serde_json::from_slice(&header)?;
            let mut map = BTreeMap::new();
            let obj = json.as_object().ok_or_else(|| anyhow::anyhow!("invalid safetensors header"))?;
            for (name, item) in obj {
                if name == "__metadata__" { continue; }
                let dtype = item.get("dtype").and_then(|x| x.as_str()).unwrap_or("UNKNOWN").to_string();
                let shape = item.get("shape").and_then(|x| x.as_array()).unwrap_or(&Vec::new()).iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect::<Vec<_>>();
                let offs = item.get("data_offsets").and_then(|x| x.as_array()).ok_or_else(|| anyhow::anyhow!("missing data_offsets for {}", name))?;
                if offs.len() != 2 { anyhow::bail!("bad offsets for {}", name); }
                let data_offsets = [offs[0].as_u64().unwrap_or(0), offs[1].as_u64().unwrap_or(0)];
                map.insert(name.clone(), SafeTensorEntry { dtype, shape, data_offsets });
            }
            Ok((8 + header_len, map))
        }

        pub fn extract_matching_chunked(
            path: &Path,
            output_dir: &Path,
            pattern: Option<&str>,
            chunk_mb: u64,
            max_tensors: Option<usize>,
        ) -> anyhow::Result<ChunkExtractionManifest> {
            fs::create_dir_all(output_dir)?;
            let (data_base, header) = Self::read_header(path)?;
            let chunk_size = chunk_mb.max(1) * 1024 * 1024;
            let mut src = BufReader::new(File::open(path)?);
            let mut records = Vec::new();
            let mut tensors_seen = 0usize;
            let mut chunks_written = 0usize;
            let pat = pattern.map(|p| p.to_lowercase());

            for (tensor_name, info) in &header {
                if let Some(p) = &pat {
                    if !tensor_name.to_lowercase().contains(p) { continue; }
                }
                tensors_seen += 1;
                if let Some(max) = max_tensors { if tensors_seen > max { break; } }

                let abs_start = data_base + info.data_offsets[0];
                let abs_end = data_base + info.data_offsets[1];
                let total = abs_end.saturating_sub(abs_start);
                let safe_name = sanitize_name(tensor_name);
                let tensor_dir = output_dir.join(&safe_name);
                fs::create_dir_all(&tensor_dir)?;

                let meta_path = tensor_dir.join("meta.json");
                fs::write(&meta_path, serde_json::to_string_pretty(info)?)?;

                let mut offset = 0u64;
                let mut chunk_idx = 0usize;
                while offset < total {
                    let take = (total - offset).min(chunk_size);
                    let out_file = tensor_dir.join(format!("chunk_{:06}.bin", chunk_idx));
                    src.seek(SeekFrom::Start(abs_start + offset))?;
                    copy_exact_bytes(&mut src, &out_file, take)?;
                    records.push(TensorChunkRecord {
                        tensor: tensor_name.clone(),
                        source_file: path.to_path_buf(),
                        output_file: out_file,
                        chunk_index: chunk_idx,
                        source_start: abs_start + offset,
                        source_end: abs_start + offset + take,
                        bytes: take,
                        dtype: info.dtype.clone(),
                        shape: info.shape.clone(),
                    });
                    offset += take;
                    chunk_idx += 1;
                    chunks_written += 1;
                }
            }

            let manifest = ChunkExtractionManifest { source_file: path.to_path_buf(), output_dir: output_dir.to_path_buf(), chunk_mb, tensors_seen, chunks_written, records };
            fs::write(output_dir.join("chunk_manifest.json"), serde_json::to_string_pretty(&manifest)?)?;
            Ok(manifest)
        }
    }

    fn copy_exact_bytes(reader: &mut BufReader<File>, out_file: &Path, bytes: u64) -> anyhow::Result<()> {
        let mut out = File::create(out_file)?;
        let mut remaining = bytes;
        let mut buf = vec![0u8; 8 * 1024 * 1024];
        while remaining > 0 {
            let n = remaining.min(buf.len() as u64) as usize;
            reader.read_exact(&mut buf[..n])?;
            out.write_all(&buf[..n])?;
            remaining -= n as u64;
        }
        Ok(())
    }

    fn sanitize_name(s: &str) -> String {
        s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect()
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct InferenceRequestLite { pub prompt: String, pub max_tokens: usize }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct InferenceResponseLite { pub backend: BackendKind, pub text: String }

    pub struct BackendResolver;
    impl BackendResolver {
        pub fn infer(model: &DiscoveredModel, prompt: &str, max_tokens: usize) -> anyhow::Result<InferenceResponseLite> {
            if !model.ggufs.is_empty() && command_exists("llama-cli") {
                let text = Command::new("llama-cli")
                    .arg("-m").arg(&model.ggufs[0])
                    .arg("-p").arg(prompt)
                    .arg("-n").arg(max_tokens.to_string())
                    .arg("--no-display-prompt")
                    .output()
                    .and_then(|out| Ok(String::from_utf8_lossy(&out.stdout).trim().to_string()))?;
                return Ok(InferenceResponseLite { backend: BackendKind::LlamaCpp, text });
            }

            if command_exists("ollama") {
                let mut candidates = Vec::new();
                if let Ok(m) = std::env::var("NILO_OLLAMA_MODEL") { candidates.push(m); }
                else {
                    candidates.push(model.name.clone());
                    if let Ok(list) = Command::new("ollama").arg("list").output() {
                        for (i, line) in String::from_utf8_lossy(&list.stdout).lines().enumerate() {
                            if i == 0 && line.to_ascii_lowercase().starts_with("name") { continue; }
                            let name = line.split_whitespace().next().unwrap_or("").trim();
                            if !name.is_empty() && !candidates.iter().any(|x| x == name) { candidates.push(name.to_string()); }
                        }
                    }
                }
                let keep_alive = std::env::var("OLLAMA_KEEP_ALIVE").unwrap_or_else(|_| "-1".to_string());
                let mut errors = Vec::new();
                for ollama_model in candidates {
                    let mut child = match Command::new("ollama")
                        .arg("run").arg(&ollama_model)
                        .env("OLLAMA_KEEP_ALIVE", &keep_alive)
                        .stdin(Stdio::piped())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::piped())
                        .spawn() {
                            Ok(c) => c,
                            Err(e) => { errors.push(format!("{}: {}", ollama_model, e)); continue; }
                        };
                    if let Some(stdin) = child.stdin.as_mut() { stdin.write_all(prompt.as_bytes())?; }
                    let out = child.wait_with_output()?;
                    if out.status.success() {
                        return Ok(InferenceResponseLite { backend: BackendKind::Ollama, text: String::from_utf8_lossy(&out.stdout).trim().to_string() });
                    }
                    errors.push(format!("{}: {}", ollama_model, String::from_utf8_lossy(&out.stderr).trim()));
                }
                if !errors.is_empty() { eprintln!("Ollama fallback attempts failed: {}", errors.join(" | ")); }
            }

            if let Ok(cmd) = std::env::var("NILO_INFER_CMD") {
                let mut parts = cmd.split_whitespace();
                let exe = parts.next().ok_or_else(|| anyhow::anyhow!("NILO_INFER_CMD empty"))?;
                let mut c = Command::new(exe);
                c.args(parts).arg("--prompt").arg(prompt).arg("--max-tokens").arg(max_tokens.to_string());
                let out = c.output()?;
                if out.status.success() {
                    return Ok(InferenceResponseLite { backend: BackendKind::ExternalCommand, text: String::from_utf8_lossy(&out.stdout).trim().to_string() });
                }
            }

            anyhow::bail!("No executable inference backend is available. Install llama.cpp for GGUF, run Ollama, or set NILO_INFER_CMD.")
        }
    }

    pub struct ProductionActivation;
    impl ProductionActivation {
        pub fn run_autoprobe(model_dir: &Path) -> anyhow::Result<String> {
            let hw = HardwareProfile::detect();
            hw.apply_env_defaults();
            let models = AutoModelDiscovery::discover(model_dir, &hw)?;
            let out_dir = model_dir.join("nilo_runtime_reports");
            fs::create_dir_all(&out_dir)?;
            AutoModelDiscovery::write_catalog_json(&models, &out_dir.join("model_catalog.json"))?;
            let mut report = String::new();
            report.push_str("NILO Production Activation v3\n");
            report.push_str(&format!("Hardware: {}\n", hw.report()));
            report.push_str(&format!("Models discovered: {}\n", models.len()));
            for m in &models {
                report.push_str(&format!("- {:?} backend={:?} safetensors={} gguf={} config={} tokenizer={} type={:?} arch={:?} hidden={:?} vocab={:?}\n",
                    m.root, m.preferred_backend, m.safetensors.len(), m.ggufs.len(), m.has_config, m.has_tokenizer, m.model_type, m.architecture, m.hidden_size, m.vocab_size));
            }
            fs::write(out_dir.join("activation_report.txt"), &report)?;
            Ok(report)
        }

        pub fn extract_all_models_chunked(model_dir: &Path, pattern: Option<&str>) -> anyhow::Result<Vec<ChunkExtractionManifest>> {
            let hw = HardwareProfile::detect();
            let models = AutoModelDiscovery::discover(model_dir, &hw)?;
            let chunk_mb = std::env::var("NILO_CHUNK_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(hw.recommended_chunk_mb);
            let max_tensors = std::env::var("NILO_MAX_TENSORS").ok().and_then(|v| v.parse().ok());
            let mut manifests = Vec::new();
            for model in models {
                for st in &model.safetensors {
                    let stem = st.file_stem().and_then(|s| s.to_str()).unwrap_or("safetensors");
                    let out = model.root.join("nilo_extracted_weights_chunked").join(stem);
                    let man = SafeTensorChunkExtractor::extract_matching_chunked(st, &out, pattern, chunk_mb, max_tensors)?;
                    manifests.push(man);
                }
            }
            Ok(manifests)
        }
    }
}
