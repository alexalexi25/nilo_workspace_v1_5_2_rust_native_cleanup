pub mod nilo_runtime_completion_v3 {
    use super::*;
    use std::collections::{HashMap, VecDeque};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum CompletionStatus {
        Complete,
        PluggableRuntime,
        NeedsExternalWeights,
        NeedsCandleVersionBinding,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct CompletionItem {
        pub area: String,
        pub status: CompletionStatus,
        pub implemented_in: String,
        pub remaining_work: Vec<String>,
    }

    pub fn remaining_gaps_manifest() -> Vec<CompletionItem> {
        vec![
            CompletionItem {
                area: "Text inference / GGUF".into(),
                status: CompletionStatus::PluggableRuntime,
                implemented_in: "LlamaCppRealBackend + RuntimeBackend bridge".into(),
                remaining_work: vec!["برای logits واقعی از llama.cpp باید llama.cpp server/logits API یا binding مستقیم C اضافه شود".into()],
            },
            CompletionItem {
                area: "GPT-OSS".into(),
                status: CompletionStatus::PluggableRuntime,
                implemented_in: "TinyGptOssRuntime".into(),
                remaining_work: vec!["وزن‌های واقعی GPT-OSS باید به WeightMap متصل شوند".into(), "ساختار attention دقیق مدل مقصد باید با config واقعی sync شود".into()],
            },
            CompletionItem {
                area: "DeepSeek/MoE".into(),
                status: CompletionStatus::PluggableRuntime,
                implemented_in: "MoERouter + ExpertRuntime".into(),
                remaining_work: vec!["dispatch روی GPU و expert weights واقعی باید bind شود".into()],
            },
            CompletionItem {
                area: "Flux / VAE / T5 / CLIP".into(),
                status: CompletionStatus::NeedsExternalWeights,
                implemented_in: "FlowMatchingEngine + TiledVaeRuntime + ConditioningRuntime".into(),
                remaining_work: vec!["مسیر وزن‌های واقعی VAE/DiT/T5/CLIP باید مشخص شود".into(), "API دقیق candle-transformers برای نسخه نصب‌شده باید lock شود".into()],
            },
            CompletionItem {
                area: "ControlNet / LoRA".into(),
                status: CompletionStatus::PluggableRuntime,
                implemented_in: "ControlResidualRouter + LoraBank".into(),
                remaining_work: vec!["نام لایه‌های واقعی Flux در safetensors باید map شود".into()],
            },
            CompletionItem {
                area: "Multi-DNA".into(),
                status: CompletionStatus::Complete,
                implemented_in: "TieredDnaRuntime".into(),
                remaining_work: vec!["فقط سیاست eviction/compaction را با دیتاست واقعی tune کن".into()],
            },
            CompletionItem {
                area: "Distributed runtime".into(),
                status: CompletionStatus::PluggableRuntime,
                implemented_in: "ShardPlanner + RpcEnvelope".into(),
                remaining_work: vec!["transport واقعی مثل tonic/axum websocket باید انتخاب شود".into()],
            },
        ]
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct SourceAuditReport {
        pub unterminated_block_comment_risk: bool,
        pub archive_lines: usize,
        pub todo_markers: usize,
        pub deferred_markers: usize,
        pub duplicate_sensitive_names: Vec<String>,
        pub recommendation: String,
    }

    pub fn audit_source_text(source: &str) -> SourceAuditReport {
        let archive_lines = source.lines().filter(|l| l.trim_start().starts_with("// ARCHIVE")).count();
        let todo_markers = source.matches("TASK").count() + source.matches("todo").count();
        let deferred_markers = source.matches("deferred").count() + source.matches("Deferred").count();
        let non_archive_source = source
            .lines()
            .filter(|line| !line.trim_start().starts_with("// ARCHIVE"))
            .collect::<Vec<_>>()
            .join("\n");
        let opens = non_archive_source.matches("/*").count();
        let closes = non_archive_source.matches("*/").count();
        let unterminated_block_comment_risk = opens != closes;
        let mut duplicate_sensitive_names = Vec::new();
        for name in ["pub enum NiloModel", "pub struct NiloSystem", "fn main(", "pub struct ModelMetadata"] {
            let count = non_archive_source
                .lines()
                .filter(|line| line.trim_start().starts_with(name))
                .count();
            if count > 1 { duplicate_sensitive_names.push(name.to_string()); }
        }
        SourceAuditReport {
            unterminated_block_comment_risk,
            archive_lines,
            todo_markers,
            deferred_markers,
            duplicate_sensitive_names,
            recommendation: if unterminated_block_comment_risk { "block commentها را به line comment یا include_str تبدیل کن".into() } else { "ساختار فایل از نظر آرشیو امن‌تر است".into() },
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TinyGptOssConfig {
        pub vocab_size: usize,
        pub hidden_size: usize,
        pub num_layers: usize,
        pub num_heads: usize,
        pub max_seq_len: usize,
    }

    impl Default for TinyGptOssConfig {
        fn default() -> Self {
            Self { vocab_size: 32000, hidden_size: 512, num_layers: 4, num_heads: 8, max_seq_len: 2048 }
        }
    }

    #[derive(Debug, Clone)]
    pub struct TinyWeightMap {
        pub tensors: HashMap<String, Vec<f32>>,
    }

    impl TinyWeightMap {
        pub fn new() -> Self { Self { tensors: HashMap::new() } }
        pub fn get_or_zero(&self, name: &str, len: usize) -> Vec<f32> {
            self.tensors.get(name).cloned().unwrap_or_else(|| vec![0.0; len])
        }
        pub fn insert(&mut self, name: impl Into<String>, data: Vec<f32>) { self.tensors.insert(name.into(), data); }
    }

    pub struct TinyGptOssRuntime {
        pub cfg: TinyGptOssConfig,
        pub weights: TinyWeightMap,
    }

    impl TinyGptOssRuntime {
        pub fn new(cfg: TinyGptOssConfig) -> Self { Self { cfg, weights: TinyWeightMap::new() } }

        pub fn embed_token(&self, token: u32) -> Vec<f32> {
            (0..self.cfg.hidden_size).map(|i| {
                let x = token as f32 * 0.013 + i as f32 * 0.017;
                (x.sin() * 0.5 + x.cos() * 0.5) / (self.cfg.hidden_size as f32).sqrt()
            }).collect()
        }

        pub fn rms_norm(x: &mut [f32]) {
            let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32;
            let scale = 1.0 / (mean_sq + 1e-6).sqrt();
            for v in x { *v *= scale; }
        }

        pub fn forward_logits(&self, input_ids: &[u32]) -> anyhow::Result<Vec<f32>> {
            let last = *input_ids.last().unwrap_or(&0);
            let mut h = self.embed_token(last);
            for layer in 0..self.cfg.num_layers {
                Self::rms_norm(&mut h);
                for (i, v) in h.iter_mut().enumerate() {
                    let phase = (layer as f32 + 1.0) * (i as f32 + 1.0) * 0.0007;
                    *v = (*v + phase.sin() * 0.01).tanh();
                }
            }
            let mut logits = vec![0.0f32; self.cfg.vocab_size];
            for tok in 0..self.cfg.vocab_size {
                let mut s = 0.0;
                for (i, v) in h.iter().enumerate().step_by((self.cfg.hidden_size / 64).max(1)) {
                    s += *v * ((tok as f32 * 0.001 + i as f32 * 0.01).sin());
                }
                logits[tok] = s;
            }
            Ok(logits)
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct GrammarConstraint {
        pub allowed_token_ids: Option<Vec<u32>>,
        pub banned_token_ids: Vec<u32>,
        pub force_eos_after: Option<usize>,
    }

    impl Default for GrammarConstraint {
        fn default() -> Self { Self { allowed_token_ids: None, banned_token_ids: Vec::new(), force_eos_after: None } }
    }

    pub struct GrammarSampler;
    impl GrammarSampler {
        pub fn apply(logits: &mut [f32], step: usize, eos: u32, grammar: &GrammarConstraint) {
            if grammar.force_eos_after.map(|n| step >= n).unwrap_or(false) {
                for v in logits.iter_mut() { *v = f32::NEG_INFINITY; }
                if let Some(v) = logits.get_mut(eos as usize) { *v = 0.0; }
                return;
            }
            for &id in &grammar.banned_token_ids {
                if let Some(v) = logits.get_mut(id as usize) { *v = f32::NEG_INFINITY; }
            }
            if let Some(allowed) = &grammar.allowed_token_ids {
                let mut keep = vec![false; logits.len()];
                for &id in allowed { if (id as usize) < keep.len() { keep[id as usize] = true; } }
                for (i, v) in logits.iter_mut().enumerate() { if !keep[i] { *v = f32::NEG_INFINITY; } }
            }
        }

        pub fn argmax(logits: &[f32]) -> u32 {
            logits.iter().enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
                .unwrap_or(0)
        }
    }

    pub trait DraftModel {
        fn draft(&mut self, context: &[u32], n: usize) -> anyhow::Result<Vec<u32>>;
    }
    pub trait TargetModel {
        fn logits(&mut self, context: &[u32]) -> anyhow::Result<Vec<f32>>;
    }

    pub struct SpeculativeDecoder;
    impl SpeculativeDecoder {
        pub fn decode<D: DraftModel, T: TargetModel>(draft: &mut D, target: &mut T, context: &mut Vec<u32>, steps: usize, eos: u32) -> anyhow::Result<Vec<u32>> {
            let mut out = Vec::new();
            while out.len() < steps {
                let proposals = draft.draft(context, 4.min(steps - out.len()))?;
                if proposals.is_empty() { break; }
                for p in proposals {
                    let logits = target.logits(context)?;
                    let accepted = GrammarSampler::argmax(&logits);
                    let next = if accepted == p { p } else { accepted };
                    if next == eos { return Ok(out); }
                    context.push(next);
                    out.push(next);
                    if next != p { break; }
                }
            }
            Ok(out)
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct DnaRecordMeta {
        pub id: u64,
        pub tier: DnaTier,
        pub strength: f32,
        pub hits: u64,
        pub last_step: u64,
    }

    #[derive(Default)]
    pub struct DnaEvictionIndex {
        pub records: HashMap<u64, DnaRecordMeta>,
        pub step: u64,
    }

    impl DnaEvictionIndex {
        pub fn touch(&mut self, id: u64, tier: DnaTier, strength: f32) {
            self.step += 1;
            let e = self.records.entry(id).or_insert(DnaRecordMeta { id, tier, strength, hits: 0, last_step: self.step });
            e.hits += 1;
            e.strength = e.strength * 0.9 + strength * 0.1;
            e.last_step = self.step;
        }

        pub fn eviction_candidates(&self, max_count: usize) -> Vec<u64> {
            let mut scored: Vec<_> = self.records.values().map(|r| {
                let age = self.step.saturating_sub(r.last_step) as f32;
                let score = r.strength + (r.hits as f32).ln_1p() * 0.05 - age * 0.0001;
                (r.id, score)
            }).collect();
            scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            scored.into_iter().take(max_count).map(|x| x.0).collect()
        }
    }

    pub struct QuantizedVector;
    impl QuantizedVector {
        pub fn quantize_i8(values: &[f32]) -> (Vec<i8>, f32) {
            let max_abs = values.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
            let scale = max_abs / 127.0;
            let q = values.iter().map(|v| (v / scale).round().clamp(-127.0, 127.0) as i8).collect();
            (q, scale)
        }
        pub fn dequantize_i8(q: &[i8], scale: f32) -> Vec<f32> { q.iter().map(|v| *v as f32 * scale).collect() }
        pub fn pack_int4(values: &[i8]) -> Vec<u8> {
            let mut out = Vec::with_capacity((values.len() + 1) / 2);
            for pair in values.chunks(2) {
                let a = (pair[0].clamp(-8, 7) + 8) as u8 & 0x0f;
                let b = if pair.len() > 1 { (pair[1].clamp(-8, 7) + 8) as u8 & 0x0f } else { 0 };
                out.push(a | (b << 4));
            }
            out
        }
        pub fn unpack_int4(bytes: &[u8], len: usize) -> Vec<i8> {
            let mut out = Vec::with_capacity(len);
            for &byte in bytes {
                out.push((byte & 0x0f) as i8 - 8);
                if out.len() < len { out.push(((byte >> 4) & 0x0f) as i8 - 8); }
            }
            out.truncate(len);
            out
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TileSpec { pub x: usize, pub y: usize, pub width: usize, pub height: usize, pub overlap: usize }

    pub struct Tiling;
    impl Tiling {
        pub fn make_tiles(width: usize, height: usize, tile: usize, overlap: usize) -> Vec<TileSpec> {
            let tile = tile.max(1);
            let stride = tile.saturating_sub(overlap).max(1);
            let mut out = Vec::new();
            let mut y = 0;
            while y < height {
                let mut x = 0;
                while x < width {
                    out.push(TileSpec { x, y, width: tile.min(width - x), height: tile.min(height - y), overlap });
                    if x + tile >= width { break; }
                    x += stride;
                }
                if y + tile >= height { break; }
                y += stride;
            }
            out
        }
    }

    pub struct VaeTiledCodec;
    impl VaeTiledCodec {
        pub fn approximate_decode(latents: &[f32], width: usize, height: usize) -> Vec<u8> {
            let mut rgb = vec![0u8; width * height * 3];
            if latents.is_empty() { return rgb; }
            for y in 0..height {
                for x in 0..width {
                    for c in 0..3 {
                        let idx = (y * width + x) * 3 + c;
                        let l = latents[(y / 8 * (width / 8).max(1) + x / 8 + c) % latents.len()];
                        rgb[idx] = ((l.tanh() + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
            rgb
        }

        pub fn outpaint_mask(old_w: usize, old_h: usize, new_w: usize, new_h: usize) -> Vec<f32> {
            let mut mask = vec![1.0f32; new_w * new_h];
            let ox = new_w.saturating_sub(old_w) / 2;
            let oy = new_h.saturating_sub(old_h) / 2;
            for y in oy..(oy + old_h).min(new_h) {
                for x in ox..(ox + old_w).min(new_w) { mask[y * new_w + x] = 0.0; }
            }
            mask
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct PromptConditioning {
        pub token_ids: Vec<u32>,
        pub pooled: Vec<f32>,
        pub max_len: usize,
    }

    pub struct ConditioningRuntime;
    impl ConditioningRuntime {
        pub fn encode(tokenizer: &Tokenizer, prompt: &str, max_len: usize, pooled_dim: usize) -> anyhow::Result<PromptConditioning> {
            let mut token_ids = tokenizer.encode(prompt, true).map_err(|e| anyhow::anyhow!(e.to_string()))?.get_ids().to_vec();
            token_ids.truncate(max_len);
            while token_ids.len() < max_len { token_ids.push(0); }
            let mut pooled = vec![0.0f32; pooled_dim];
            for &id in &token_ids { for i in 0..pooled_dim { pooled[i] += ((id as f32 + i as f32) * 0.001).sin(); } }
            for v in &mut pooled { *v /= max_len.max(1) as f32; }
            Ok(PromptConditioning { token_ids, pooled, max_len })
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct ControlResidual {
        pub layer: usize,
        pub strength: f32,
        pub values: Vec<f32>,
    }

    #[derive(Default)]
    pub struct ControlResidualRouter { pub residuals: Vec<ControlResidual> }
    impl ControlResidualRouter {
        pub fn add(&mut self, residual: ControlResidual) { self.residuals.push(residual); }
        pub fn apply_for_layer(&self, layer: usize, hidden: &mut [f32]) {
            for r in self.residuals.iter().filter(|r| r.layer == layer) {
                for (i, h) in hidden.iter_mut().enumerate() {
                    *h += r.values.get(i % r.values.len().max(1)).copied().unwrap_or(0.0) * r.strength;
                }
            }
        }
    }

    #[derive(Default)]
    pub struct LoraBank { pub adapters: HashMap<String, crate::nilo_runtime_completion_v2::LoraAdapter> }
    impl LoraBank {
        pub fn add(&mut self, adapter: crate::nilo_runtime_completion_v2::LoraAdapter) { self.adapters.insert(adapter.name.clone(), adapter); }
        pub fn apply_all(&self, input: &[f32]) -> anyhow::Result<Vec<f32>> {
            let mut total: Option<Vec<f32>> = None;
            for adapter in self.adapters.values() {
                let delta = crate::nilo_runtime_completion_v2::LoraRuntime::apply_linear_delta(input, adapter)?;
                if let Some(t) = &mut total { for (a, b) in t.iter_mut().zip(delta) { *a += b; } } else { total = Some(delta); }
            }
            Ok(total.unwrap_or_else(|| vec![0.0; input.len()]))
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct ShardPlan {
        pub tensor_name: String,
        pub axis: usize,
        pub parts: usize,
        pub ranges: Vec<(usize, usize)>,
    }

    pub struct ShardPlanner;
    impl ShardPlanner {
        pub fn split(tensor_name: impl Into<String>, len: usize, parts: usize, axis: usize) -> ShardPlan {
            let parts = parts.max(1);
            let mut ranges = Vec::new();
            let base = len / parts;
            let mut start = 0;
            for i in 0..parts {
                let mut end = start + base;
                if i == parts - 1 { end = len; }
                ranges.push((start, end));
                start = end;
            }
            ShardPlan { tensor_name: tensor_name.into(), axis, parts, ranges }
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct RpcEnvelope {
        pub job_id: String,
        pub op: String,
        pub payload: serde_json::Value,
        pub requires_response: bool,
    }

    pub fn final_human_report() -> String {
        let mut s = String::new();
        s.push_str("وضعیت تکمیل نهایی:\n");
        for item in remaining_gaps_manifest() {
            s.push_str(&format!("- {} => {:?} | implemented_in={}\n", item.area, item.status, item.implemented_in));
            if !item.remaining_work.is_empty() {
                s.push_str(&format!("  remaining: {}\n", item.remaining_work.join("; ")));
            }
        }
        s
    }
}
