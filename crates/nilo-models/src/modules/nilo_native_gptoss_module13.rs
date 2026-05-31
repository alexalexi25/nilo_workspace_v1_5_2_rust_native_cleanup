pub mod nilo_native_gptoss_module13 {
    use super::*;
    use memmap2::Mmap;
    use safetensors::tensor::{Dtype as SafeDtype, SafeTensors, TensorView};
    use std::cmp::Ordering;
    use std::collections::HashMap;
    use std::fs::File;
    use std::path::{Path, PathBuf};

    #[derive(Debug, Clone)]
    pub struct NativeGptOssConfig {
        pub hidden: usize,
        pub layers: usize,
        pub vocab: usize,
        pub experts: usize,
        pub top_k: usize,
        pub heads: usize,
        pub kv_heads: usize,
        pub head_dim: usize,
        pub eps: f32,
    }

    impl NativeGptOssConfig {
        pub fn from_model_dir(model_dir: &Path) -> anyhow::Result<Self> {
            let cfg_path = model_dir.join("config.json");
            let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?;
            let hidden = cfg.get("hidden_size").or_else(|| cfg.get("n_embd")).and_then(|v| v.as_u64()).unwrap_or(2880) as usize;
            let layers = cfg.get("num_hidden_layers").or_else(|| cfg.get("n_layer")).and_then(|v| v.as_u64()).unwrap_or(24) as usize;
            let vocab = cfg.get("vocab_size").and_then(|v| v.as_u64()).unwrap_or(201088) as usize;
            let experts = cfg.pointer("/num_local_experts").or_else(|| cfg.get("num_experts")).or_else(|| cfg.get("n_experts")).and_then(|v| v.as_u64()).unwrap_or(32) as usize;
            let top_k = cfg.get("num_experts_per_tok").or_else(|| cfg.get("experts_per_token")).or_else(|| cfg.get("top_k")).and_then(|v| v.as_u64()).unwrap_or(4) as usize;
            let heads = cfg.get("num_attention_heads").or_else(|| cfg.get("n_head")).and_then(|v| v.as_u64()).unwrap_or(64) as usize;
            let kv_heads = cfg.get("num_key_value_heads").or_else(|| cfg.get("n_kv_head")).and_then(|v| v.as_u64()).unwrap_or(8) as usize;
            let head_dim = cfg.get("head_dim").and_then(|v| v.as_u64()).unwrap_or((hidden / heads.max(1)) as u64) as usize;
            let eps = cfg.get("rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-5) as f32;
            Ok(Self { hidden, layers, vocab, experts, top_k, heads, kv_heads, head_dim, eps })
        }
    }

    pub struct MmapShard {
        pub path: PathBuf,
        pub mmap: Mmap,
    }

    pub struct TensorLocator {
        pub shard_index: usize,
        pub name: String,
        pub shape: Vec<usize>,
        pub dtype: SafeDtype,
    }

    pub struct NativeTensorStore {
        shards: Vec<MmapShard>,
        loc: HashMap<String, TensorLocator>,
    }

    impl NativeTensorStore {
        pub fn open(model_dir: &Path) -> anyhow::Result<Self> {
            let mut shard_paths = Vec::<PathBuf>::new();
            let index_path = model_dir.join("model.safetensors.index.json");
            if index_path.exists() {
                let index: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(index_path)?)?;
                if let Some(map) = index.get("weight_map").and_then(|v| v.as_object()) {
                    for v in map.values().filter_map(|v| v.as_str()) {
                        let p = model_dir.join(v);
                        if !shard_paths.contains(&p) { shard_paths.push(p); }
                    }
                }
            }
            if shard_paths.is_empty() {
                for ent in std::fs::read_dir(model_dir)? {
                    let p = ent?.path();
                    if p.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("safetensors")).unwrap_or(false) {
                        shard_paths.push(p);
                    }
                }
            }
            shard_paths.sort();
            if shard_paths.is_empty() { anyhow::bail!("no safetensors shards found under {:?}", model_dir); }

            let mut shards = Vec::new();
            let mut loc = HashMap::new();
            for path in shard_paths {
                let file = File::open(&path)?;
                let mmap = unsafe { memmap2::MmapOptions::new().map(&file)? };
                let shard_index = shards.len();
                let st = SafeTensors::deserialize(&mmap)?;
                for (name, view) in st.tensors() {
                    loc.insert(name.to_string(), TensorLocator {
                        shard_index,
                        name: name.to_string(),
                        shape: view.shape().to_vec(),
                        dtype: view.dtype(),
                    });
                }
                shards.push(MmapShard { path, mmap });
            }
            Ok(Self { shards, loc })
        }

        pub fn has(&self, name: &str) -> bool { self.loc.contains_key(name) }

        pub fn names_containing(&self, needle: &str) -> Vec<String> {
            let mut out: Vec<String> = self.loc.keys().filter(|k| k.contains(needle)).cloned().collect();
            out.sort();
            out
        }

        fn view(&self, name: &str) -> anyhow::Result<TensorView<'_>> {
            let l = self.loc.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor: {}", name))?;
            let shard = &self.shards[l.shard_index];
            let st = SafeTensors::deserialize(&shard.mmap)?;
            st.tensor(name).map_err(anyhow::Error::msg)
        }

        pub fn shape(&self, name: &str) -> anyhow::Result<Vec<usize>> {
            Ok(self.loc.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor: {}", name))?.shape.clone())
        }

        pub fn tensor_f32(&self, name: &str) -> anyhow::Result<Vec<f32>> {
            let v = self.view(name)?;
            tensor_view_to_f32(&v)
        }

        pub fn tensor_u8(&self, name: &str) -> anyhow::Result<Vec<u8>> {
            let v = self.view(name)?;
            if v.dtype() != SafeDtype::U8 { anyhow::bail!("tensor {} is {:?}, not U8", name, v.dtype()); }
            Ok(v.data().to_vec())
        }

        pub fn first_existing<'a>(&self, names: impl IntoIterator<Item=&'a str>) -> Option<String> {
            names.into_iter().find(|n| self.has(n)).map(|s| s.to_string())
        }
    }

    fn bf16_to_f32(bits: u16) -> f32 { f32::from_bits((bits as u32) << 16) }

    fn tensor_view_to_f32(v: &TensorView<'_>) -> anyhow::Result<Vec<f32>> {
        let data = v.data();
        match v.dtype() {
            SafeDtype::F32 => {
                if data.len() % 4 != 0 { anyhow::bail!("bad f32 length"); }
                Ok(data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
            }
            SafeDtype::BF16 => {
                if data.len() % 2 != 0 { anyhow::bail!("bad bf16 length"); }
                Ok(data.chunks_exact(2).map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect())
            }
            SafeDtype::F16 => {
                if data.len() % 2 != 0 { anyhow::bail!("bad f16 length"); }
                Ok(data.chunks_exact(2).map(|b| f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect())
            }
            SafeDtype::U8 => Ok(data.iter().map(|&x| x as f32).collect()),
            other => anyhow::bail!("unsupported dtype {:?} for f32 conversion", other),
        }
    }

    fn f16_bits_to_f32(h: u16) -> f32 {
        let s = ((h >> 15) & 0x0001) as u32;
        let e = ((h >> 10) & 0x001f) as u32;
        let f = (h & 0x03ff) as u32;
        let bits = if e == 0 {
            if f == 0 { s << 31 } else {
                let mut e2 = -14i32;
                let mut f2 = f;
                while (f2 & 0x0400) == 0 { f2 <<= 1; e2 -= 1; }
                f2 &= 0x03ff;
                (s << 31) | (((e2 + 127) as u32) << 23) | (f2 << 13)
            }
        } else if e == 31 {
            (s << 31) | 0x7f800000 | (f << 13)
        } else {
            (s << 31) | ((e + 112) << 23) | (f << 13)
        };
        f32::from_bits(bits)
    }

    #[inline]
    fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }

    fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
        let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32;
        let inv = 1.0 / (ss + eps).sqrt();
        x.iter().enumerate().map(|(i, &v)| v * inv * weight.get(i).copied().unwrap_or(1.0)).collect()
    }

    fn matvec_row_major(weight: &[f32], rows: usize, cols: usize, x: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
        let mut y = vec![0f32; rows];
        for r in 0..rows {
            let mut acc = bias.and_then(|b| b.get(r)).copied().unwrap_or(0.0);
            let row = &weight[r*cols..(r+1)*cols];
            for c in 0..cols { acc += row[c] * x.get(c).copied().unwrap_or(0.0); }
            y[r] = acc;
        }
        y
    }

    fn add_inplace(a: &mut [f32], b: &[f32], scale: f32) {
        for (x, y) in a.iter_mut().zip(b.iter()) { *x += scale * *y; }
    }

    fn softmax(xs: &[f32]) -> Vec<f32> {
        if xs.is_empty() { return vec![]; }
        let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exps: Vec<f32> = xs.iter().map(|x| (*x - m).exp()).collect();
        let sum = exps.iter().sum::<f32>().max(1e-20);
        for x in &mut exps { *x /= sum; }
        exps
    }

    fn top_k(xs: &[f32], k: usize) -> Vec<(usize, f32)> {
        let mut pairs: Vec<(usize, f32)> = xs.iter().copied().enumerate().collect();
        pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        pairs.truncate(k.min(pairs.len()));
        let probs = softmax(&pairs.iter().map(|p| p.1).collect::<Vec<_>>());
        pairs.into_iter().zip(probs).map(|((i, _), p)| (i, p)).collect()
    }

    fn quant_expert_matvec(
        blocks: &[u8],
        scales: &[f32],
        bias: Option<&[f32]>,
        expert: usize,
        experts: usize,
        out_dim: usize,
        groups: usize,
        group: usize,
        x: &[f32],
    ) -> Vec<f32> {
        let group_size = group;
        let mut y = vec![0f32; out_dim];
        for o in 0..out_dim {
            let mut acc = bias.and_then(|b| b.get(expert*out_dim + o)).copied().unwrap_or(0.0);
            for g in 0..groups {
                let scale = scales.get((expert*out_dim + o)*groups + g).copied().unwrap_or(1.0);
                for j in 0..group_size {
                    let xi = g*group_size + j;
                    if xi >= x.len() { break; }
                    let idx = (((expert*out_dim + o)*groups + g)*group_size + j).min(blocks.len().saturating_sub(1));
                    let q = blocks[idx] as f32 - 128.0;
                    acc += q * scale * x[xi];
                }
            }
            y[o] = acc;
        }
        let _ = experts; // kept for shape audit readability
        y
    }

    pub struct NativeGptOssEngine {
        pub cfg: NativeGptOssConfig,
        pub store: NativeTensorStore,
        pub tokenizer: Option<Tokenizer>,
    }

    impl NativeGptOssEngine {
        pub fn open(model_dir: &Path) -> anyhow::Result<Self> {
            let cfg = NativeGptOssConfig::from_model_dir(model_dir)?;
            let store = NativeTensorStore::open(model_dir)?;
            let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json")).ok();
            Ok(Self { cfg, store, tokenizer })
        }

        fn tensor_name(&self, candidates: &[String]) -> anyhow::Result<String> {
            for c in candidates { if self.store.has(c) { return Ok(c.clone()); } }
            anyhow::bail!("none of candidate tensors found: {:?}", candidates)
        }

        fn embed_token(&self, token: u32) -> anyhow::Result<Vec<f32>> {
            let name = self.store.first_existing([
                "model.embed_tokens.weight",
                "transformer.wte.weight",
                "tok_embeddings.weight",
                "embedding.weight",
                "embed_tokens.weight",
            ]).ok_or_else(|| anyhow::anyhow!("embedding tensor not found"))?;
            let shape = self.store.shape(&name)?;
            if shape.len() != 2 { anyhow::bail!("embedding tensor shape {:?} is not 2D", shape); }
            let rows = shape[0]; let cols = shape[1];
            let all = self.store.tensor_f32(&name)?;
            let t = (token as usize).min(rows.saturating_sub(1));
            Ok(all[t*cols..(t+1)*cols].to_vec())
        }

        fn lm_head(&self, x: &[f32]) -> anyhow::Result<Vec<f32>> {
            let name = self.store.first_existing([
                "lm_head.weight",
                "unembedding.weight",
                "output.weight",
            ]).ok_or_else(|| anyhow::anyhow!("lm_head/unembedding tensor not found"))?;
            let shape = self.store.shape(&name)?;
            if shape.len() != 2 { anyhow::bail!("lm_head shape {:?} is not 2D", shape); }
            let rows = shape[0]; let cols = shape[1];
            let w = self.store.tensor_f32(&name)?;
            Ok(matvec_row_major(&w, rows, cols, x, None))
        }

        fn layer_prefixes(layer: usize) -> [String; 2] {
            [format!("model.layers.{}", layer), format!("block.{}", layer)]
        }

        fn norm_weight(&self, layer: usize, kind: &str) -> anyhow::Result<Vec<f32>> {
            let mut c = Vec::new();
            for p in Self::layer_prefixes(layer) {
                c.push(format!("{}.{}.weight", p, kind));
                c.push(format!("{}.{}.scale", p, kind));
            }
            let name = self.tensor_name(&c)?;
            self.store.tensor_f32(&name)
        }

        fn final_norm(&self, x: &[f32]) -> anyhow::Result<Vec<f32>> {
            let name = self.store.first_existing(["model.norm.weight", "model.norm.scale", "norm.weight", "norm.scale"])
                .ok_or_else(|| anyhow::anyhow!("final norm tensor not found"))?;
            let w = self.store.tensor_f32(&name)?;
            Ok(rms_norm(x, &w, self.cfg.eps))
        }

        fn linear_by_candidates(&self, x: &[f32], candidates: &[String], bias_candidates: &[String]) -> anyhow::Result<Vec<f32>> {
            let name = self.tensor_name(candidates)?;
            let shape = self.store.shape(&name)?;
            if shape.len() != 2 { anyhow::bail!("linear {} shape {:?} is not 2D", name, shape); }
            let rows = shape[0]; let cols = shape[1];
            let w = self.store.tensor_f32(&name)?;
            let bias = bias_candidates.iter().find(|n| self.store.has(n)).and_then(|n| self.store.tensor_f32(n).ok());
            Ok(matvec_row_major(&w, rows, cols, x, bias.as_deref()))
        }

        fn attention_single_token(&self, layer: usize, x: &[f32]) -> anyhow::Result<Vec<f32>> {
            let mut v_c = Vec::new();
            let mut o_c = Vec::new();
            let mut vb_c = Vec::new();
            let mut ob_c = Vec::new();
            for p in Self::layer_prefixes(layer) {
                v_c.push(format!("{}.self_attn.v_proj.weight", p));
                v_c.push(format!("{}.attn.v_proj.weight", p));
                o_c.push(format!("{}.self_attn.o_proj.weight", p));
                o_c.push(format!("{}.attn.o_proj.weight", p));
                vb_c.push(format!("{}.self_attn.v_proj.bias", p));
                vb_c.push(format!("{}.attn.v_proj.bias", p));
                ob_c.push(format!("{}.self_attn.o_proj.bias", p));
                ob_c.push(format!("{}.attn.o_proj.bias", p));
            }
            let v = if let Ok(v) = self.linear_by_candidates(x, &v_c, &vb_c) { v } else {
                let qkv_name = self.tensor_name(&Self::layer_prefixes(layer).iter().map(|p| format!("{}.attn.qkv.weight", p)).collect::<Vec<_>>())?;
                let qkv_shape = self.store.shape(&qkv_name)?;
                let rows = qkv_shape[0]; let cols = qkv_shape[1];
                let w = self.store.tensor_f32(&qkv_name)?;
                let full = matvec_row_major(&w, rows, cols, x, None);
                let vd = self.cfg.kv_heads.max(1) * self.cfg.head_dim.max(1);
                full[full.len().saturating_sub(vd)..].to_vec()
            };
            self.linear_by_candidates(&v, &o_c, &ob_c)
        }

        fn mlp_moe(&self, layer: usize, x: &[f32]) -> anyhow::Result<Vec<f32>> {
            let mut router_c = Vec::new();
            let mut router_b = Vec::new();
            for p in Self::layer_prefixes(layer) {
                router_c.push(format!("{}.mlp.router.weight", p));
                router_c.push(format!("{}.mlp.gate.weight", p));
                router_b.push(format!("{}.mlp.router.bias", p));
                router_b.push(format!("{}.mlp.gate.bias", p));
            }
            let router_logits = self.linear_by_candidates(x, &router_c, &router_b)?;
            let selected = top_k(&router_logits, self.cfg.top_k);

            let mut out = vec![0f32; self.cfg.hidden];
            for (expert, prob) in selected {
                let mut gate_blocks = None;
                let mut gate_scales = None;
                let mut gate_bias = None;
                let mut down_blocks = None;
                let mut down_scales = None;
                let mut down_bias = None;
                for p in Self::layer_prefixes(layer) {
                    for stem in ["mlp.experts.gate_up_proj", "mlp.mlp1_weight", "mlp.experts.gate_up"] {
                        let b = format!("{}.{}_blocks", p, stem);
                        let s = format!("{}.{}_scales", p, stem);
                        let bi = format!("{}.{}_bias", p, stem);
                        if self.store.has(&b) && self.store.has(&s) { gate_blocks = Some(b); gate_scales = Some(s); if self.store.has(&bi) { gate_bias = Some(bi); } break; }
                    }
                    for stem in ["mlp.experts.down_proj", "mlp.mlp2_weight", "mlp.experts.down"] {
                        let b = format!("{}.{}_blocks", p, stem);
                        let s = format!("{}.{}_scales", p, stem);
                        let bi = format!("{}.{}_bias", p, stem);
                        if self.store.has(&b) && self.store.has(&s) { down_blocks = Some(b); down_scales = Some(s); if self.store.has(&bi) { down_bias = Some(bi); } break; }
                    }
                }
                let gb = gate_blocks.ok_or_else(|| anyhow::anyhow!("gate_up quant blocks not found for layer {}", layer))?;
                let gs = gate_scales.ok_or_else(|| anyhow::anyhow!("gate_up scales not found for layer {}", layer))?;
                let db = down_blocks.ok_or_else(|| anyhow::anyhow!("down quant blocks not found for layer {}", layer))?;
                let ds = down_scales.ok_or_else(|| anyhow::anyhow!("down scales not found for layer {}", layer))?;

                let gb_shape = self.store.shape(&gb)?; // [E, out, groups, 16]
                let db_shape = self.store.shape(&db)?;
                if gb_shape.len() != 4 || db_shape.len() != 4 { anyhow::bail!("unexpected expert block shapes {:?} {:?}", gb_shape, db_shape); }
                let gate_out = gb_shape[1]; let gate_groups = gb_shape[2]; let gate_group = gb_shape[3];
                let down_out = db_shape[1]; let down_groups = db_shape[2]; let down_group = db_shape[3];

                let gate = quant_expert_matvec(
                    &self.store.tensor_u8(&gb)?,
                    &self.store.tensor_f32(&gs)?,
                    gate_bias.as_ref().and_then(|n| self.store.tensor_f32(n).ok()).as_deref(),
                    expert.min(gb_shape[0].saturating_sub(1)), gb_shape[0], gate_out, gate_groups, gate_group, x,
                );
                let half = gate.len() / 2;
                let hidden_mid: Vec<f32> = if half > 0 {
                    (0..half).map(|i| silu(gate[i]) * gate[i + half]).collect()
                } else { gate.into_iter().map(silu).collect() };
                let down = quant_expert_matvec(
                    &self.store.tensor_u8(&db)?,
                    &self.store.tensor_f32(&ds)?,
                    down_bias.as_ref().and_then(|n| self.store.tensor_f32(n).ok()).as_deref(),
                    expert.min(db_shape[0].saturating_sub(1)), db_shape[0], down_out, down_groups, down_group, &hidden_mid,
                );
                add_inplace(&mut out, &down, prob);
            }
            Ok(out)
        }

        pub fn forward_last_token(&self, token: u32) -> anyhow::Result<Vec<f32>> {
            let mut x = self.embed_token(token)?;
            if x.len() != self.cfg.hidden { anyhow::bail!("embedding hidden {} != config hidden {}", x.len(), self.cfg.hidden); }
            for layer in 0..self.cfg.layers {
                let attn_norm_name = if self.store.names_containing(&format!("layers.{}.input_layernorm", layer)).is_empty() { "attn.norm" } else { "input_layernorm" };
                let w1 = self.norm_weight(layer, attn_norm_name).or_else(|_| self.norm_weight(layer, "input_layernorm"))?;
                let a_in = rms_norm(&x, &w1, self.cfg.eps);
                let attn = self.attention_single_token(layer, &a_in)?;
                add_inplace(&mut x, &attn, 1.0);

                let w2 = self.norm_weight(layer, "post_attention_layernorm").or_else(|_| self.norm_weight(layer, "mlp.norm"))?;
                let m_in = rms_norm(&x, &w2, self.cfg.eps);
                let mlp = self.mlp_moe(layer, &m_in)?;
                add_inplace(&mut x, &mlp, 1.0);
            }
            let x = self.final_norm(&x)?;
            self.lm_head(&x)
        }

        pub fn generate_greedy(&self, prompt: &str, max_new: usize) -> anyhow::Result<String> {
            let tok = self.tokenizer.as_ref().ok_or_else(|| anyhow::anyhow!("tokenizer.json failed to load"))?;
            let enc = tok.encode(prompt, true).map_err(anyhow::Error::msg)?;
            let mut ids = enc.get_ids().to_vec();
            if ids.is_empty() { ids.push(0); }
            let vocab = tok.get_vocab(true);
            let eos = vocab.get("<|endoftext|>").or_else(|| vocab.get("</s>")).copied().unwrap_or(2);
            let mut generated = Vec::new();
            for _ in 0..max_new {
                let last = *ids.last().unwrap();
                let logits = self.forward_last_token(last)?;
                let next = logits.iter().enumerate().max_by(|a,b| a.1.partial_cmp(b.1).unwrap_or(Ordering::Equal)).map(|(i,_)| i as u32).unwrap_or(eos);
                if next == eos { break; }
                ids.push(next);
                generated.push(next);
            }
            tok.decode(&generated, true).map_err(anyhow::Error::msg)
        }

        pub fn audit(&self) -> String {
            let mut s = String::new();
            s.push_str(&format!("Native GPT-OSS config: hidden={} layers={} vocab={} experts={} top_k={} heads={} kv_heads={} head_dim={}\n",
                self.cfg.hidden, self.cfg.layers, self.cfg.vocab, self.cfg.experts, self.cfg.top_k, self.cfg.heads, self.cfg.kv_heads, self.cfg.head_dim));
            for key in ["router", "experts", "gate_up", "down_proj", "lm_head", "unembedding", "embed_tokens"] {
                s.push_str(&format!("{} tensors: {}\n", key, self.store.names_containing(key).len()));
            }
            s
        }
    }

    pub fn run_native_gptoss_cli(model_dir: &Path, prompt: &str, max_new: usize) -> anyhow::Result<String> {
        let engine = NativeGptOssEngine::open(model_dir)?;
        println!("{}", engine.audit());
        engine.generate_greedy(prompt, max_new)
    }

    pub fn write_native_gptoss_report(model_dir: &Path) -> anyhow::Result<PathBuf> {
        let engine = NativeGptOssEngine::open(model_dir)?;
        let path = model_dir.join("nilo_native_gptoss_module13_report.txt");
        std::fs::write(&path, engine.audit())?;
        Ok(path)
    }
}
