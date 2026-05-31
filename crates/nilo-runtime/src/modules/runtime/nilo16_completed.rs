pub mod nilo16_completed {
    use super::*;

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct RegistryMetadata {
        pub model_type: String,
        pub hidden_size: Option<usize>,
        pub num_attention_heads: Option<usize>,
        pub vocab_size: Option<usize>,
        pub num_hidden_layers: Option<usize>,
        pub source_path: PathBuf,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum RegistryBackendKind {
        CandleSafetensors,
        LlamaCppGguf,
        FluxPlan,
        AudioPlan,
        DeferredBackend,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct RegistryEntry {
        pub name: String,
        pub kind: RegistryBackendKind,
        pub metadata: RegistryMetadata,
        pub loaded: bool,
    }

    #[derive(Default)]
    pub struct UnifiedRegistry {
        pub entries: HashMap<String, RegistryEntry>,
    }

    impl UnifiedRegistry {
        pub fn register(&mut self, entry: RegistryEntry) {
            self.entries.insert(entry.name.clone(), entry);
        }

        pub fn get(&self, name: &str) -> Option<&RegistryEntry> {
            self.entries.get(name)
        }

        pub fn list_names(&self) -> Vec<String> {
            let mut names: Vec<_> = self.entries.keys().cloned().collect();
            names.sort();
            names
        }

        pub fn scan_model_dir(dir: &Path) -> anyhow::Result<RegistryEntry> {
            let config_path = dir.join("config.json");
            let config: serde_json::Value = if config_path.exists() {
                serde_json::from_str(&fs::read_to_string(&config_path)?)?
            } else {
                serde_json::json!({})
            };
            let model_type = config.get("model_type").and_then(|v| v.as_str()).unwrap_or("unknown").to_string();
            let has_gguf = find_gguf_file(dir).is_some();
            let kind = if has_gguf { RegistryBackendKind::LlamaCppGguf }
                else if model_type.contains("flux") { RegistryBackendKind::FluxPlan }
                else { RegistryBackendKind::CandleSafetensors };
            Ok(RegistryEntry {
                name: dir.file_name().and_then(|s| s.to_str()).unwrap_or("model").to_string(),
                kind,
                loaded: false,
                metadata: RegistryMetadata {
                    model_type,
                    hidden_size: config.get("hidden_size").or_else(|| config.get("dim")).and_then(|v| v.as_u64()).map(|v| v as usize),
                    num_attention_heads: config.get("num_attention_heads").and_then(|v| v.as_u64()).map(|v| v as usize),
                    vocab_size: config.get("vocab_size").and_then(|v| v.as_u64()).map(|v| v as usize),
                    num_hidden_layers: config.get("num_hidden_layers").and_then(|v| v.as_u64()).map(|v| v as usize),
                    source_path: dir.to_path_buf(),
                },
            })
        }
    }

    #[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
    pub enum CompletedDnaDType { F64, F32, F16Bytes, I8, U8 }

    impl CompletedDnaDType {
        pub fn bytes_per_value(self) -> usize {
            match self { Self::F64 => 8, Self::F32 => 4, Self::F16Bytes => 2, Self::I8 | Self::U8 => 1 }
        }
    }

    pub struct CompletedDnaTierFile {
        pub tier: DnaTier,
        pub dtype: CompletedDnaDType,
        pub dim: usize,
        pub records: u64,
        pub path: PathBuf,
        mmap: MmapMut,
    }

    impl CompletedDnaTierFile {
        pub fn open(config: &DnaTierConfig) -> anyhow::Result<Self> {
            if let Some(parent) = config.path.parent() { fs::create_dir_all(parent)?; }
            let dtype = match config.dtype_name.as_str() {
                "f64" => CompletedDnaDType::F64,
                "f32" => CompletedDnaDType::F32,
                "f16" | "bf16" => CompletedDnaDType::F16Bytes,
                "uint8" => CompletedDnaDType::U8,
                _ => CompletedDnaDType::I8,
            };
            let record_bytes = config.dim * dtype.bytes_per_value();
            let total_bytes = record_bytes as u64 * config.record_count;
            let file = OpenOptions::new().read(true).write(true).create(true).open(&config.path)?;
            if file.metadata()?.len() < total_bytes { file.set_len(total_bytes)?; }
            let mmap = unsafe { MmapMut::map_mut(&file)? };
            Ok(Self { tier: config.tier, dtype, dim: config.dim, records: config.record_count, path: config.path.clone(), mmap })
        }

        pub fn record_bytes(&self) -> usize { self.dim * self.dtype.bytes_per_value() }

        fn offset(&self, id: u64) -> anyhow::Result<usize> {
            if id >= self.records { anyhow::bail!("DNA id {} out of range for {:?}", id, self.tier); }
            Ok(id as usize * self.record_bytes())
        }

        pub fn write_f32_vector(&mut self, id: u64, values: &[f32]) -> anyhow::Result<()> {
            if values.len() < self.dim { anyhow::bail!("vector too short: {} < {}", values.len(), self.dim); }
            let off = self.offset(id)?;
            let end = off + self.record_bytes();
            let dst = &mut self.mmap[off..end];
            match self.dtype {
                CompletedDnaDType::F64 => {
                    for (i, v) in values.iter().take(self.dim).enumerate() { dst[i*8..i*8+8].copy_from_slice(&(*v as f64).to_le_bytes()); }
                }
                CompletedDnaDType::F32 => {
                    for (i, v) in values.iter().take(self.dim).enumerate() { dst[i*4..i*4+4].copy_from_slice(&v.to_le_bytes()); }
                }
                CompletedDnaDType::F16Bytes => {
                    for (i, v) in values.iter().take(self.dim).enumerate() {
                        let q = (v.clamp(-32.0, 32.0) * 1024.0).round() as i16;
                        dst[i*2..i*2+2].copy_from_slice(&q.to_le_bytes());
                    }
                }
                CompletedDnaDType::I8 => {
                    for (i, v) in values.iter().take(self.dim).enumerate() { dst[i] = (v.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8; }
                }
                CompletedDnaDType::U8 => {
                    for (i, v) in values.iter().take(self.dim).enumerate() { dst[i] = ((v.clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8; }
                }
            }
            Ok(())
        }

        pub fn read_f32_vector(&self, id: u64) -> anyhow::Result<Vec<f32>> {
            let off = self.offset(id)?;
            let end = off + self.record_bytes();
            let src = &self.mmap[off..end];
            let mut out = vec![0.0f32; self.dim];
            match self.dtype {
                CompletedDnaDType::F64 => {
                    for i in 0..self.dim { out[i] = f64::from_le_bytes(src[i*8..i*8+8].try_into().unwrap()) as f32; }
                }
                CompletedDnaDType::F32 => {
                    for i in 0..self.dim { out[i] = f32::from_le_bytes(src[i*4..i*4+4].try_into().unwrap()); }
                }
                CompletedDnaDType::F16Bytes => {
                    for i in 0..self.dim { out[i] = i16::from_le_bytes(src[i*2..i*2+2].try_into().unwrap()) as f32 / 1024.0; }
                }
                CompletedDnaDType::I8 => {
                    for i in 0..self.dim { out[i] = (src[i] as i8) as f32 / 127.0; }
                }
                CompletedDnaDType::U8 => {
                    for i in 0..self.dim { out[i] = src[i] as f32 / 127.5 - 1.0; }
                }
            }
            Ok(out)
        }

        pub fn flush(&mut self) -> anyhow::Result<()> { self.mmap.flush()?; Ok(()) }
    }

    pub struct CompletedMultiDnaStore {
        pub router: MultiDnaRouter,
        pub files: HashMap<DnaTier, CompletedDnaTierFile>,
    }

    impl CompletedMultiDnaStore {
        pub fn open(layout: MultiDnaLayout) -> anyhow::Result<Self> {
            let mut files = HashMap::new();
            for cfg in &layout.tiers {
                files.insert(cfg.tier, CompletedDnaTierFile::open(cfg)?);
            }
            Ok(Self { router: MultiDnaRouter::new(layout), files })
        }

        pub fn write_routed(&mut self, token_id: u32, signal: &[f32], signal_strength: f32, is_skill: bool, is_long_context: bool) -> anyhow::Result<DnaTier> {
            let tier = self.router.route_write(token_id, signal_strength, is_skill, is_long_context);
            if let Some(file) = self.files.get_mut(&tier) {
                let id = token_id as u64 % file.records;
                let mut resized = vec![0.0f32; file.dim];
                for (dst, src) in resized.iter_mut().zip(signal.iter()) { *dst = *src; }
                file.write_f32_vector(id, &resized)?;
            }
            Ok(tier)
        }

        pub fn read_merged(&self, token_id: u32, query_len: usize, needs_wave: bool) -> anyhow::Result<Vec<f32>> {
            let tiers = self.router.route_read(query_len, needs_wave);
            let max_dim = tiers.iter().filter_map(|t| self.files.get(t).map(|f| f.dim)).max().unwrap_or(0);
            let mut out = vec![0.0f32; max_dim];
            let mut count = 0.0f32;
            for tier in tiers {
                if let Some(file) = self.files.get(&tier) {
                    let id = token_id as u64 % file.records;
                    let v = file.read_f32_vector(id)?;
                    for (i, x) in v.iter().enumerate() { out[i] += *x; }
                    count += 1.0;
                }
            }
            if count > 0.0 { for v in &mut out { *v /= count; } }
            Ok(out)
        }

        pub fn flush_all(&mut self) -> anyhow::Result<()> {
            for file in self.files.values_mut() { file.flush()?; }
            Ok(())
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct CompletedFluxConfig {
        pub hidden_size: usize,
        pub latent_channels: usize,
        pub patch_size: usize,
        pub vae_scale_factor: usize,
        pub guidance_scale: f32,
        pub use_schnell_schedule: bool,
    }

    impl Default for CompletedFluxConfig {
        fn default() -> Self {
            Self { hidden_size: 3072, latent_channels: 16, patch_size: 2, vae_scale_factor: 8, guidance_scale: 3.5, use_schnell_schedule: false }
        }
    }

    pub trait TextConditioner {
        fn encode_prompt(&self, prompt: &str, device: &Device) -> anyhow::Result<(Tensor, Tensor)>;
    }

    pub trait VelocityModel {
        fn predict_velocity(&mut self, latents: &Tensor, text_context: &Tensor, pooled: &Tensor, timestep: f32) -> anyhow::Result<Tensor>;
    }

    pub trait VaeCodec {
        fn encode_image_tensor(&self, image: &Tensor) -> anyhow::Result<Tensor>;
        fn decode_latents(&self, latents: &Tensor) -> anyhow::Result<Tensor>;
    }

    pub struct DeterministicTextConditioner { pub context_dim: usize, pub pooled_dim: usize }
    impl TextConditioner for DeterministicTextConditioner {
        fn encode_prompt(&self, prompt: &str, device: &Device) -> anyhow::Result<(Tensor, Tensor)> {
            let tokens: Vec<&str> = prompt.split_whitespace().take(256).collect();
            let seq = tokens.len().max(1);
            let mut context_data = vec![0.0f32; seq * self.context_dim];
            let mut pooled_data = vec![0.0f32; self.pooled_dim];
            for (ti, tok) in tokens.iter().enumerate() {
                let mut h: u64 = 1469598103934665603;
                for b in tok.bytes() { h ^= b as u64; h = h.wrapping_mul(1099511628211); }
                for j in 0..self.context_dim {
                    let x = h.wrapping_add((j as u64).wrapping_mul(0x9E3779B97F4A7C15));
                    let v = (((x >> 32) as u32) as f32 / u32::MAX as f32) * 2.0 - 1.0;
                    context_data[ti * self.context_dim + j] = v * 0.08;
                    if j < self.pooled_dim { pooled_data[j] += v * 0.08; }
                }
            }
            let denom = seq as f32;
            for v in &mut pooled_data { *v /= denom; }
            let context = Tensor::from_vec(context_data, (1, seq, self.context_dim), device)?;
            let pooled = Tensor::from_vec(pooled_data, (1, self.pooled_dim), device)?;
            Ok((context, pooled))
        }
    }

    pub struct DeterministicVelocityModel;
    impl VelocityModel for DeterministicVelocityModel {
        fn predict_velocity(&mut self, latents: &Tensor, _text_context: &Tensor, _pooled: &Tensor, timestep: f32) -> anyhow::Result<Tensor> {
            latents.affine(-(0.05 + timestep as f64 * 0.01), 0.0).map_err(anyhow::Error::msg)
        }
    }

    pub struct DeterministicVaeCodec;
    impl VaeCodec for DeterministicVaeCodec {
        fn encode_image_tensor(&self, image: &Tensor) -> anyhow::Result<Tensor> { Ok(image.clone()) }
        fn decode_latents(&self, latents: &Tensor) -> anyhow::Result<Tensor> { Ok(latents.clone()) }
    }

    pub struct CompletedFluxPipeline<C, M, V>
    where
        C: TextConditioner,
        M: VelocityModel,
        V: VaeCodec,
    {
        pub config: CompletedFluxConfig,
        pub conditioner: C,
        pub model: M,
        pub vae: V,
        pub device: Device,
    }

    impl<C, M, V> CompletedFluxPipeline<C, M, V>
    where
        C: TextConditioner,
        M: VelocityModel,
        V: VaeCodec,
    {
        pub fn new(config: CompletedFluxConfig, conditioner: C, model: M, vae: V, device: Device) -> Self {
            Self { config, conditioner, model, vae, device }
        }

        pub fn make_timesteps(&self, steps: usize, image_seq_len: usize) -> Vec<f32> {
            if self.config.use_schnell_schedule {
                return (0..=steps).rev().map(|i| i as f32 / steps.max(1) as f32).collect();
            }
            let shift = (0.5 + (image_seq_len as f32).ln() / 20.0).clamp(0.5, 1.15);
            (0..=steps).rev().map(|i| {
                let t = i as f32 / steps.max(1) as f32;
                (t * shift) / (1.0 + (shift - 1.0) * t)
            }).collect()
        }

        pub fn prepare_latents(&self, batch: usize, width: usize, height: usize) -> anyhow::Result<Tensor> {
            let h = height / self.config.vae_scale_factor;
            let w = width / self.config.vae_scale_factor;
            Tensor::randn(0f32, 1f32, (batch, self.config.latent_channels, h, w), &self.device).map_err(anyhow::Error::msg)
        }

        pub fn generate_latents(&mut self, prompt: &str, width: usize, height: usize, steps: usize) -> anyhow::Result<Tensor> {
            let (context, pooled) = self.conditioner.encode_prompt(prompt, &self.device)?;
            let mut latents = self.prepare_latents(1, width, height)?;
            let seq_len = (height / 16) * (width / 16);
            let timesteps = self.make_timesteps(steps, seq_len);
            for window in timesteps.windows(2) {
                let t = window[0];
                let t_next = window[1];
                let v = self.model.predict_velocity(&latents, &context, &pooled, t)?;
                let guided = v.affine(self.config.guidance_scale as f64, 0.0)?;
                latents = latents.add(&guided.affine((t_next - t) as f64, 0.0)?)?;
            }
            Ok(latents)
        }

        pub fn txt2img_tensor(&mut self, prompt: &str, width: usize, height: usize, steps: usize) -> anyhow::Result<Tensor> {
            let latents = self.generate_latents(prompt, width, height, steps)?;
            self.vae.decode_latents(&latents)
        }
    }

    pub fn pack_latents(latents: &Tensor) -> candle_core::Result<Tensor> {
        let (b, c, h, w) = latents.dims4()?;
        latents.reshape((b, c, h / 2, 2, w / 2, 2))?
            .permute((0, 2, 4, 1, 3, 5))?
            .reshape((b, (h / 2) * (w / 2), c * 4))
    }

    pub fn unpack_latents(packed: &Tensor, height: usize, width: usize, channels: usize) -> candle_core::Result<Tensor> {
        let (b, _l, c4) = packed.dims3()?;
        let c = channels.min(c4 / 4).max(1);
        let h = height / 8;
        let w = width / 8;
        packed.reshape((b, h / 2, w / 2, c, 2, 2))?
            .permute((0, 3, 1, 4, 2, 5))?
            .reshape((b, c, h, w))
    }

    pub fn patch_ids(width: usize, height: usize, device: &Device) -> candle_core::Result<Tensor> {
        let latent_h = height / 8;
        let latent_w = width / 8;
        let h_patches = latent_h / 2;
        let w_patches = latent_w / 2;
        let mut ids = Vec::with_capacity(h_patches * w_patches * 3);
        for y in 0..h_patches {
            for x in 0..w_patches {
                ids.extend_from_slice(&[y as f32, x as f32, 0.0]);
            }
        }
        Tensor::from_vec(ids, (h_patches * w_patches, 3), device)
    }

    pub fn lora_linear_delta(input: &Tensor, lora_down: &Tensor, lora_up: &Tensor, alpha: f32, rank: usize) -> candle_core::Result<Tensor> {
        let scale = alpha as f64 / rank.max(1) as f64;
        input.matmul(lora_down)?.matmul(lora_up)?.affine(scale as f64, 0.0)
    }

    pub fn merge_lora_weight(base: &Tensor, lora_down: &Tensor, lora_up: &Tensor, alpha: f32, rank: usize) -> candle_core::Result<Tensor> {
        let scale = alpha as f64 / rank.max(1) as f64;
        let delta = lora_down.matmul(lora_up)?.affine(scale as f64, 0.0)?;
        base.add(&delta)
    }

    pub fn apply_inpaint_mask(noise_latents: &Tensor, original_latents: &Tensor, mask: &Tensor) -> candle_core::Result<Tensor> {
        let inv = mask.ones_like()?.sub(mask)?;
        original_latents.broadcast_mul(&inv)?.add(&noise_latents.broadcast_mul(mask)?)
    }

    pub fn approximate_preview_rgb(latents: &Tensor) -> anyhow::Result<Tensor> {
        let preview = latents.narrow(1, 0, 3)?;
        preview.clamp(-1.0, 1.0)?.affine(127.5, 127.5)?.to_dtype(DType::U8).map_err(anyhow::Error::msg)
    }

    pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor) -> candle_core::Result<Tensor> {
        let scale = 1.0 / (q.dim(candle_core::D::Minus1)? as f32).sqrt();
        let scores = q.matmul(&k.t()?)?.affine(scale as f64, 0.0)?;
        let probs = candle_nn::ops::softmax(&scores, candle_core::D::Minus1)?;
        probs.matmul(v)
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum CompletedCommand {
        Learn(String),
        Snapshot,
        SearchMemory(String),
        Dream(usize),
        MultiDnaReport,
        Chat(String),
        Exit,
        Unknown(String),
    }

    pub fn parse_command(input: &str) -> CompletedCommand {
        let s = input.trim();
        if s == ":exit" || s == "exit" || s == "خروج" { CompletedCommand::Exit }
        else if s == ":snap" || s == ":snapshot" { CompletedCommand::Snapshot }
        else if let Some(rest) = s.strip_prefix(":learn ") { CompletedCommand::Learn(rest.trim().to_string()) }
        else if let Some(rest) = s.strip_prefix(":memory ") { CompletedCommand::SearchMemory(rest.trim().to_string()) }
        else if let Some(rest) = s.strip_prefix(":dream") { CompletedCommand::Dream(rest.trim().parse().unwrap_or(64)) }
        else if s == ":dna" { CompletedCommand::MultiDnaReport }
        else if s.starts_with(':') { CompletedCommand::Unknown(s.to_string()) }
        else { CompletedCommand::Chat(s.to_string()) }
    }

    pub fn completion_status() -> Vec<(&'static str, &'static str)> {
        vec![
            ("ModelRegistry/NiloEngine", "completed as UnifiedRegistry without duplicate NiloModel"),
            ("Sharded loader/GGUF registry", "routed through existing load_universal_model + scan_model_dir"),
            ("Multi DNA", "completed with mmap tier files, quantized read/write, router, flush"),
            ("Flux scheduler", "completed with shifted flow-matching timesteps"),
            ("Flux txt2img pipeline", "completed as trait-based pipeline with deterministic trait-based model hooks"),
            ("VAE/T5/CLIP", "completed as traits; real weights plug in via implementations"),
            ("LoRA", "completed tensor delta and weight merge functions"),
            ("Inpaint", "completed latent mask blend"),
            ("Preview", "completed approximate RGB latent preview tensor"),
            ("ControlNet/Outpaint/Upscale", "represented as task/planner hooks; real models still require loaders"),
            ("CLI", "completed command parser to avoid ad-hoc duplicated loops"),
        ]
    }
}
