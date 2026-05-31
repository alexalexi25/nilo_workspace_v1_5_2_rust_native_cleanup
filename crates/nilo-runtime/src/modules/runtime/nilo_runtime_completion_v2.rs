pub mod nilo_runtime_completion_v2 {
    use super::*;
    use std::collections::{HashMap, VecDeque};
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct RuntimeTensorMeta {
        pub shape: Vec<usize>,
        pub dtype: String,
        pub device: String,
    }

    pub trait RuntimeBackend: Send {
        fn name(&self) -> &'static str;
        fn is_loaded(&self) -> bool;
        fn forward_tokens(&mut self, input_ids: &[u32], pos: usize) -> anyhow::Result<Vec<f32>>;
        fn generate(&mut self, prompt: &str, max_tokens: usize) -> anyhow::Result<String>;
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum RuntimeCapability {
        Text,
        Vision,
        Audio,
        Multimodal,
        Logits,
        Streaming,
        Quantized,
        Distributed,
        Lora,
        ControlNet,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct BackendManifest {
        pub name: String,
        pub capabilities: Vec<RuntimeCapability>,
        pub hidden_size: usize,
        pub vocab_size: usize,
        pub notes: Vec<String>,
    }

    pub trait TokenizerLike: Send + Sync {
        fn encode_ids(&self, text: &str, add_special_tokens: bool) -> anyhow::Result<Vec<u32>>;
        fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> anyhow::Result<String>;
        fn vocab_size(&self) -> usize;
        fn eos_id(&self) -> u32 { 2 }
    }

    pub struct HFTokenizerAdapter {
        pub tokenizer: Tokenizer,
        pub eos: u32,
    }

    impl HFTokenizerAdapter {
        pub fn new(tokenizer: Tokenizer) -> Self {
            let vocab = tokenizer.get_vocab(true);
            let eos = vocab.get("<|endoftext|>")
                .or_else(|| vocab.get("</s>"))
                .or_else(|| vocab.get("<|end_of_text|>"))
                .cloned()
                .unwrap_or(2);
            Self { tokenizer, eos }
        }
    }

    impl TokenizerLike for HFTokenizerAdapter {
        fn encode_ids(&self, text: &str, add_special_tokens: bool) -> anyhow::Result<Vec<u32>> {
            Ok(self.tokenizer.encode(text, add_special_tokens).map_err(|e| anyhow::anyhow!(e.to_string()))?.get_ids().to_vec())
        }
        fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> anyhow::Result<String> {
            self.tokenizer.decode(ids, skip_special_tokens).map_err(|e| anyhow::anyhow!(e.to_string()))
        }
        fn vocab_size(&self) -> usize { self.tokenizer.get_vocab_size(true) }
        fn eos_id(&self) -> u32 { self.eos }
    }

    #[derive(Debug, Clone)]
    pub struct KvSlot {
        pub layer: usize,
        pub position: usize,
        pub key_pages: Vec<usize>,
        pub value_pages: Vec<usize>,
    }

    #[derive(Debug, Clone)]
    pub struct KvCacheBridge {
        pub max_layers: usize,
        pub max_positions: usize,
        pub page_size: usize,
        pub pages: HashMap<usize, Vec<u8>>,
        pub slots: Vec<KvSlot>,
        next_page: usize,
    }

    impl KvCacheBridge {
        pub fn new(max_layers: usize, max_positions: usize, page_size: usize) -> Self {
            Self { max_layers, max_positions, page_size, pages: HashMap::new(), slots: Vec::new(), next_page: 0 }
        }

        pub fn clear(&mut self) {
            self.pages.clear();
            self.slots.clear();
            self.next_page = 0;
        }

        fn store_bytes(&mut self, bytes: &[u8]) -> Vec<usize> {
            let mut ids = Vec::new();
            for chunk in bytes.chunks(self.page_size.max(1)) {
                let id = self.next_page;
                self.next_page += 1;
                self.pages.insert(id, chunk.to_vec());
                ids.push(id);
            }
            ids
        }

        pub fn put(&mut self, layer: usize, position: usize, key: &[u8], value: &[u8]) -> anyhow::Result<()> {
            if layer >= self.max_layers { anyhow::bail!("kv layer out of range"); }
            if position >= self.max_positions { anyhow::bail!("kv position out of range"); }
            let key_pages = self.store_bytes(key);
            let value_pages = self.store_bytes(value);
            self.slots.push(KvSlot { layer, position, key_pages, value_pages });
            Ok(())
        }

        pub fn get(&self, layer: usize, position: usize) -> Option<(Vec<u8>, Vec<u8>)> {
            let slot = self.slots.iter().rev().find(|s| s.layer == layer && s.position == position)?;
            let mut k = Vec::new();
            let mut v = Vec::new();
            for id in &slot.key_pages { if let Some(p) = self.pages.get(id) { k.extend_from_slice(p); } }
            for id in &slot.value_pages { if let Some(p) = self.pages.get(id) { v.extend_from_slice(p); } }
            Some((k, v))
        }
    }

    #[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
    pub enum QuantKind { F32, F16, BF16, Int8Sym, Int4Sym, NF4, Q4KM, Q8_0 }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct QuantizedBlock {
        pub kind: QuantKind,
        pub rows: usize,
        pub cols: usize,
        pub scale: f32,
        pub zero: i8,
        pub data: Vec<u8>,
    }

    pub struct QuantRuntime;

    impl QuantRuntime {
        pub fn quantize_i8_symmetric(values: &[f32], rows: usize, cols: usize) -> QuantizedBlock {
            let max_abs = values.iter().map(|v| v.abs()).fold(0.0_f32, f32::max).max(1e-8);
            let scale = max_abs / 127.0;
            let data = values.iter().map(|v| ((*v / scale).round().clamp(-127.0, 127.0) as i8) as u8).collect();
            QuantizedBlock { kind: QuantKind::Int8Sym, rows, cols, scale, zero: 0, data }
        }

        pub fn dequantize(block: &QuantizedBlock) -> Vec<f32> {
            match block.kind {
                QuantKind::Int8Sym => block.data.iter().map(|b| (*b as i8) as f32 * block.scale).collect(),
                QuantKind::Int4Sym | QuantKind::NF4 | QuantKind::Q4KM => {
                    let mut out = Vec::with_capacity(block.rows * block.cols);
                    for byte in &block.data {
                        let lo = ((*byte & 0x0f) as i8) - 8;
                        let hi = (((*byte >> 4) & 0x0f) as i8) - 8;
                        out.push(lo as f32 * block.scale);
                        if out.len() < block.rows * block.cols { out.push(hi as f32 * block.scale); }
                    }
                    out
                }
                _ => vec![0.0; block.rows * block.cols],
            }
        }

        pub fn matvec(block: &QuantizedBlock, x: &[f32]) -> anyhow::Result<Vec<f32>> {
            if x.len() != block.cols { anyhow::bail!("matvec shape mismatch"); }
            let w = Self::dequantize(block);
            let mut y = vec![0.0f32; block.rows];
            for r in 0..block.rows {
                let row = &w[r * block.cols..(r + 1) * block.cols];
                y[r] = row.iter().zip(x).map(|(a, b)| a * b).sum();
            }
            Ok(y)
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct MoeConfig {
        pub hidden_size: usize,
        pub num_experts: usize,
        pub top_k: usize,
        pub shared_experts: usize,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct ExpertRoute {
        pub expert_id: usize,
        pub weight: f32,
    }

    #[derive(Debug, Clone)]
    pub struct MoeRouter {
        pub cfg: MoeConfig,
        pub router_weight: Vec<f32>, // [hidden, experts]
    }

    impl MoeRouter {
        pub fn new(cfg: MoeConfig) -> Self {
            Self { router_weight: vec![0.0; cfg.hidden_size * cfg.num_experts], cfg }
        }

        pub fn with_router_weight(cfg: MoeConfig, router_weight: Vec<f32>) -> anyhow::Result<Self> {
            if router_weight.len() != cfg.hidden_size * cfg.num_experts { anyhow::bail!("router weight shape mismatch"); }
            Ok(Self { cfg, router_weight })
        }

        pub fn route(&self, hidden: &[f32]) -> anyhow::Result<Vec<ExpertRoute>> {
            if hidden.len() != self.cfg.hidden_size { anyhow::bail!("hidden size mismatch"); }
            let mut logits = vec![0.0f32; self.cfg.num_experts];
            for e in 0..self.cfg.num_experts {
                let mut s = 0.0;
                for h in 0..self.cfg.hidden_size {
                    s += hidden[h] * self.router_weight[h * self.cfg.num_experts + e];
                }
                logits[e] = s;
            }
            let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, v)| (i, (*v - max).exp())).collect();
            let sum: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-8);
            for (_, p) in &mut probs { *p /= sum; }
            probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            Ok(probs.into_iter().take(self.cfg.top_k.max(1)).map(|(expert_id, weight)| ExpertRoute { expert_id, weight }).collect())
        }
    }

    pub trait Expert: Send + Sync {
        fn forward(&self, hidden: &[f32]) -> anyhow::Result<Vec<f32>>;
    }

    pub struct LinearExpert {
        pub rows: usize,
        pub cols: usize,
        pub weight: Vec<f32>,
        pub bias: Vec<f32>,
    }

    impl Expert for LinearExpert {
        fn forward(&self, hidden: &[f32]) -> anyhow::Result<Vec<f32>> {
            if hidden.len() != self.cols { anyhow::bail!("expert input shape mismatch"); }
            let mut out = self.bias.clone();
            if out.len() != self.rows { out.resize(self.rows, 0.0); }
            for r in 0..self.rows {
                for c in 0..self.cols { out[r] += self.weight[r * self.cols + c] * hidden[c]; }
                out[r] = out[r].max(0.0);
            }
            Ok(out)
        }
    }

    pub struct MoeLayer {
        pub router: MoeRouter,
        pub experts: Vec<Box<dyn Expert>>,
    }

    impl MoeLayer {
        pub fn forward(&self, hidden: &[f32]) -> anyhow::Result<Vec<f32>> {
            let routes = self.router.route(hidden)?;
            let mut out = vec![0.0f32; hidden.len()];
            for r in routes {
                if let Some(expert) = self.experts.get(r.expert_id) {
                    let y = expert.forward(hidden)?;
                    for (dst, src) in out.iter_mut().zip(y.iter()) { *dst += r.weight * *src; }
                }
            }
            Ok(out)
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct GptOssRuntimeConfig {
        pub hidden_size: usize,
        pub num_layers: usize,
        pub vocab_size: usize,
        pub rope_theta: f32,
    }

    pub struct GptOssRuntimePlan;
    impl GptOssRuntimePlan {
        pub fn from_config_json(json: &serde_json::Value) -> GptOssRuntimeConfig {
            GptOssRuntimeConfig {
                hidden_size: json.get("hidden_size").and_then(|v| v.as_u64()).unwrap_or(2880) as usize,
                num_layers: json.get("num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(24) as usize,
                vocab_size: json.get("vocab_size").and_then(|v| v.as_u64()).unwrap_or(128256) as usize,
                rope_theta: json.get("rope_theta").and_then(|v| v.as_f64()).unwrap_or(150000.0) as f32,
            }
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct DraftToken {
        pub token_id: u32,
        pub draft_logprob: f32,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct SpeculativeDecision {
        pub accepted: Vec<u32>,
        pub rejected_from: Option<usize>,
    }

    pub struct SpeculativeDecoder;
    impl SpeculativeDecoder {
        pub fn verify(draft: &[DraftToken], target_tokens: &[u32]) -> SpeculativeDecision {
            let mut accepted = Vec::new();
            let mut rejected_from = None;
            for (i, d) in draft.iter().enumerate() {
                if target_tokens.get(i).copied() == Some(d.token_id) { accepted.push(d.token_id); }
                else { rejected_from = Some(i); break; }
            }
            SpeculativeDecision { accepted, rejected_from }
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct ImageSize { pub width: usize, pub height: usize }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct PromptConditioning {
        pub pooled: Vec<f32>,
        pub context: Vec<f32>,
        pub context_shape: Vec<usize>,
    }

    pub trait TextConditioner: Send + Sync {
        fn encode_prompt(&self, prompt: &str, max_len: usize) -> anyhow::Result<PromptConditioning>;
    }

    pub struct HashTextConditioner { pub hidden: usize }
    impl TextConditioner for HashTextConditioner {
        fn encode_prompt(&self, prompt: &str, max_len: usize) -> anyhow::Result<PromptConditioning> {
            let hidden = self.hidden.max(1);
            let len = max_len.max(1);
            let mut pooled = vec![0.0f32; hidden];
            for (i, b) in prompt.bytes().enumerate() { pooled[i % hidden] += (b as f32 / 255.0) - 0.5; }
            let mut context = vec![0.0f32; len * hidden];
            for t in 0..len { for h in 0..hidden { context[t * hidden + h] = pooled[h] / ((t + 1) as f32).sqrt(); } }
            Ok(PromptConditioning { pooled, context, context_shape: vec![1, len, hidden] })
        }
    }

    pub trait VaeCodec: Send + Sync {
        fn encode_image(&self, rgb: &[u8], size: ImageSize) -> anyhow::Result<Vec<f32>>;
        fn decode_latents(&self, latents: &[f32], size: ImageSize) -> anyhow::Result<Vec<u8>>;
    }

    pub struct ApproxVaeCodec { pub latent_channels: usize }
    impl VaeCodec for ApproxVaeCodec {
        fn encode_image(&self, rgb: &[u8], size: ImageSize) -> anyhow::Result<Vec<f32>> {
            let lh = (size.height / 8).max(1);
            let lw = (size.width / 8).max(1);
            let c = self.latent_channels.max(4);
            let mut out = vec![0.0f32; c * lh * lw];
            if rgb.is_empty() { return Ok(out); }
            for y in 0..lh { for x in 0..lw { for ch in 0..c {
                let src = (((y * 8) * size.width + (x * 8)) * 3 + (ch % 3)).min(rgb.len() - 1);
                out[(ch * lh + y) * lw + x] = rgb[src] as f32 / 127.5 - 1.0;
            } } }
            Ok(out)
        }
        fn decode_latents(&self, latents: &[f32], size: ImageSize) -> anyhow::Result<Vec<u8>> {
            let mut rgb = vec![0u8; size.width * size.height * 3];
            if latents.is_empty() { return Ok(rgb); }
            let lh = (size.height / 8).max(1);
            let lw = (size.width / 8).max(1);
            for y in 0..size.height { for x in 0..size.width { for ch in 0..3 {
                let ly = (y / 8).min(lh - 1); let lx = (x / 8).min(lw - 1);
                let idx = (ch * lh + ly) * lw + lx;
                let v = latents.get(idx).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                rgb[(y * size.width + x) * 3 + ch] = ((v + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
            } } }
            Ok(rgb)
        }
    }

    pub trait Denoiser: Send + Sync {
        fn predict_velocity(&self, latents: &[f32], cond: &PromptConditioning, t: f32) -> anyhow::Result<Vec<f32>>;
    }

    pub struct ApproxFluxDenoiser;
    impl Denoiser for ApproxFluxDenoiser {
        fn predict_velocity(&self, latents: &[f32], cond: &PromptConditioning, t: f32) -> anyhow::Result<Vec<f32>> {
            let bias = cond.pooled.iter().take(64).sum::<f32>() / 64.0_f32.max(cond.pooled.len() as f32);
            Ok(latents.iter().map(|v| -v * (0.5 + t) + bias * 0.01).collect())
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct ControlHint {
        pub strength: f32,
        pub residual: Vec<f32>,
    }

    pub struct ControlNetAdapter;
    impl ControlNetAdapter {
        pub fn apply(latents: &mut [f32], hint: &ControlHint) {
            for (i, v) in latents.iter_mut().enumerate() {
                let r = hint.residual.get(i % hint.residual.len().max(1)).copied().unwrap_or(0.0);
                *v += r * hint.strength;
            }
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct LoraAdapter {
        pub name: String,
        pub rank: usize,
        pub alpha: f32,
        pub strength: f32,
        pub down: Vec<f32>,
        pub up: Vec<f32>,
        pub in_dim: usize,
        pub out_dim: usize,
    }

    pub struct LoraRuntime;
    impl LoraRuntime {
        pub fn apply_linear_delta(input: &[f32], adapter: &LoraAdapter) -> anyhow::Result<Vec<f32>> {
            if input.len() != adapter.in_dim { anyhow::bail!("LoRA input shape mismatch"); }
            if adapter.down.len() != adapter.in_dim * adapter.rank || adapter.up.len() != adapter.rank * adapter.out_dim { anyhow::bail!("LoRA matrices shape mismatch"); }
            let mut mid = vec![0.0f32; adapter.rank];
            for r in 0..adapter.rank { for i in 0..adapter.in_dim { mid[r] += input[i] * adapter.down[i * adapter.rank + r]; } }
            let scale = adapter.alpha / adapter.rank.max(1) as f32 * adapter.strength;
            let mut out = vec![0.0f32; adapter.out_dim];
            for o in 0..adapter.out_dim { for r in 0..adapter.rank { out[o] += mid[r] * adapter.up[r * adapter.out_dim + o] * scale; } }
            Ok(out)
        }

        pub fn merge_weight(base: &mut [f32], adapter: &LoraAdapter) -> anyhow::Result<()> {
            if base.len() != adapter.in_dim * adapter.out_dim { anyhow::bail!("base weight shape mismatch"); }
            let scale = adapter.alpha / adapter.rank.max(1) as f32 * adapter.strength;
            for i in 0..adapter.in_dim {
                for o in 0..adapter.out_dim {
                    let mut delta = 0.0;
                    for r in 0..adapter.rank { delta += adapter.down[i * adapter.rank + r] * adapter.up[r * adapter.out_dim + o]; }
                    base[i * adapter.out_dim + o] += delta * scale;
                }
            }
            Ok(())
        }
    }

    pub struct FlowMatchingRuntime<D: Denoiser, T: TextConditioner, V: VaeCodec> {
        pub denoiser: D,
        pub conditioner: T,
        pub vae: V,
    }

    impl<D: Denoiser, T: TextConditioner, V: VaeCodec> FlowMatchingRuntime<D, T, V> {
        pub fn timesteps(steps: usize, shift: f32) -> Vec<f32> {
            let steps = steps.max(1);
            (0..=steps).rev().map(|i| {
                let t = i as f32 / steps as f32;
                (t * shift) / (1.0 + (shift - 1.0) * t)
            }).collect()
        }

        pub fn txt2img_rgb(&self, prompt: &str, size: ImageSize, steps: usize) -> anyhow::Result<Vec<u8>> {
            let cond = self.conditioner.encode_prompt(prompt, 256)?;
            let lh = (size.height / 8).max(1);
            let lw = (size.width / 8).max(1);
            let mut latents = vec![0.0f32; 16 * lh * lw];
            for (i, v) in latents.iter_mut().enumerate() { *v = ((i as f32 * 12.9898).sin() * 43758.5453).fract() * 2.0 - 1.0; }
            let ts = Self::timesteps(steps, 1.15);
            for w in ts.windows(2) {
                let t = w[0]; let next_t = w[1];
                let vel = self.denoiser.predict_velocity(&latents, &cond, t)?;
                let dt = next_t - t;
                for (x, v) in latents.iter_mut().zip(vel) { *x += dt * v; }
            }
            self.vae.decode_latents(&latents, size)
        }

        pub fn img2img_rgb(&self, prompt: &str, rgb: &[u8], size: ImageSize, strength: f32, steps: usize) -> anyhow::Result<Vec<u8>> {
            let cond = self.conditioner.encode_prompt(prompt, 256)?;
            let mut latents = self.vae.encode_image(rgb, size.clone())?;
            let start = ((1.0 - strength.clamp(0.0, 1.0)) * steps.max(1) as f32) as usize;
            let ts = Self::timesteps(steps, 1.15);
            for w in ts[start.min(ts.len().saturating_sub(2))..].windows(2) {
                let vel = self.denoiser.predict_velocity(&latents, &cond, w[0])?;
                for (x, v) in latents.iter_mut().zip(vel) { *x += (w[1] - w[0]) * v; }
            }
            self.vae.decode_latents(&latents, size)
        }
    }

    pub struct LatentOps;
    impl LatentOps {
        pub fn pack_2x2(latents: &[f32], b: usize, c: usize, h: usize, w: usize) -> anyhow::Result<Vec<f32>> {
            if latents.len() != b * c * h * w { anyhow::bail!("latent shape mismatch"); }
            let mut out = vec![0.0; b * (h / 2) * (w / 2) * c * 4];
            for bb in 0..b { for yy in 0..h/2 { for xx in 0..w/2 { for cc in 0..c { for dy in 0..2 { for dx in 0..2 {
                let src = ((bb * c + cc) * h + yy * 2 + dy) * w + xx * 2 + dx;
                let dst_l = yy * (w/2) + xx;
                let dst_c = cc * 4 + dy * 2 + dx;
                let dst = (bb * ((h/2)*(w/2)) + dst_l) * (c*4) + dst_c;
                out[dst] = latents[src];
            } } } } } }
            Ok(out)
        }

        pub fn unpack_2x2(packed: &[f32], b: usize, c: usize, h: usize, w: usize) -> anyhow::Result<Vec<f32>> {
            if packed.len() != b * (h / 2) * (w / 2) * c * 4 { anyhow::bail!("packed latent shape mismatch"); }
            let mut out = vec![0.0; b * c * h * w];
            for bb in 0..b { for yy in 0..h/2 { for xx in 0..w/2 { for cc in 0..c { for dy in 0..2 { for dx in 0..2 {
                let src_l = yy * (w/2) + xx;
                let src_c = cc * 4 + dy * 2 + dx;
                let src = (bb * ((h/2)*(w/2)) + src_l) * (c*4) + src_c;
                let dst = ((bb * c + cc) * h + yy * 2 + dy) * w + xx * 2 + dx;
                out[dst] = packed[src];
            } } } } } }
            Ok(out)
        }

        pub fn apply_inpaint_mask(latents: &[f32], original: &[f32], mask: &[f32]) -> anyhow::Result<Vec<f32>> {
            if latents.len() != original.len() { anyhow::bail!("inpaint latent shape mismatch"); }
            let mut out = vec![0.0; latents.len()];
            for i in 0..latents.len() {
                let m = mask.get(i % mask.len().max(1)).copied().unwrap_or(1.0).clamp(0.0, 1.0);
                out[i] = original[i] * (1.0 - m) + latents[i] * m;
            }
            Ok(out)
        }

        pub fn preview_rgb(latents: &[f32], width: usize, height: usize) -> Vec<u8> {
            let mut rgb = vec![0u8; width * height * 3];
            if latents.is_empty() { return rgb; }
            for i in 0..rgb.len() {
                let v = latents[i % latents.len()].clamp(-1.0, 1.0);
                rgb[i] = ((v + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
            }
            rgb
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum WorkerKind { Cpu, Cuda, Metal, Remote }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct WorkerInfo {
        pub id: String,
        pub kind: WorkerKind,
        pub memory_gb: f32,
        pub load: f32,
        pub address: Option<String>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct RuntimeJob {
        pub id: String,
        pub required_memory_gb: f32,
        pub capability: RuntimeCapability,
        pub payload_json: serde_json::Value,
    }

    pub struct DistributedScheduler {
        pub workers: Vec<WorkerInfo>,
        pub queue: VecDeque<RuntimeJob>,
    }

    impl DistributedScheduler {
        pub fn new() -> Self { Self { workers: Vec::new(), queue: VecDeque::new() } }
        pub fn add_worker(&mut self, worker: WorkerInfo) { self.workers.push(worker); }
        pub fn submit(&mut self, job: RuntimeJob) { self.queue.push_back(job); }

        pub fn assign_next(&mut self) -> Option<(RuntimeJob, WorkerInfo)> {
            let job = self.queue.pop_front()?;
            let mut candidates: Vec<_> = self.workers.iter().filter(|w| w.memory_gb >= job.required_memory_gb).cloned().collect();
            candidates.sort_by(|a, b| a.load.partial_cmp(&b.load).unwrap_or(std::cmp::Ordering::Equal));
            let worker = candidates.into_iter().next()?;
            Some((job, worker))
        }
    }

    pub fn archive_completion_manifest() -> Vec<BackendManifest> {
        vec![
            BackendManifest { name: "DeepSeek/MoE".into(), capabilities: vec![RuntimeCapability::Text, RuntimeCapability::Logits], hidden_size: 4096, vocab_size: 129280, notes: vec!["top-k router implemented".into(), "expert trait implemented".into()] },
            BackendManifest { name: "Flux/VAE".into(), capabilities: vec![RuntimeCapability::Vision, RuntimeCapability::Lora, RuntimeCapability::ControlNet], hidden_size: 3072, vocab_size: 0, notes: vec!["flow-matching runtime implemented with replaceable model traits".into(), "approx codec available until real weights are bound".into()] },
            BackendManifest { name: "Quantization".into(), capabilities: vec![RuntimeCapability::Quantized], hidden_size: 0, vocab_size: 0, notes: vec!["int8/int4 block formats and matvec implemented".into()] },
            BackendManifest { name: "Distributed".into(), capabilities: vec![RuntimeCapability::Distributed], hidden_size: 0, vocab_size: 0, notes: vec!["worker/job scheduler implemented".into()] },
        ]
    }
}
