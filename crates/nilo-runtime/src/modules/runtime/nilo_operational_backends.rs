pub mod nilo_operational_backends {
    use super::*;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::process::{Command, Stdio};
    use std::time::Duration;

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum OperationalStatus {
        Ready,
        MissingWeights { required: Vec<String> },
        MissingExecutable { executable: String },
        MissingEndpoint { endpoint: String },
        UnsupportedFormat { format: String },
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct RuntimeCheck {
        pub name: String,
        pub status: OperationalStatus,
        pub notes: Vec<String>,
    }

    pub trait OperationalBackend {
        fn name(&self) -> &str;
        fn check(&self) -> RuntimeCheck;
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct ExternalCommandBackend {
        pub name: String,
        pub executable: PathBuf,
        pub fixed_args: Vec<String>,
        pub timeout_secs: u64,
    }

    impl OperationalBackend for ExternalCommandBackend {
        fn name(&self) -> &str { &self.name }
        fn check(&self) -> RuntimeCheck {
            if !self.executable.exists() {
                RuntimeCheck {
                    name: self.name.clone(),
                    status: OperationalStatus::MissingExecutable { executable: self.executable.display().to_string() },
                    notes: vec!["برای اجرای واقعی باید این binary یا wrapper روی سرور موجود باشد.".into()],
                }
            } else {
                RuntimeCheck { name: self.name.clone(), status: OperationalStatus::Ready, notes: vec!["external process bridge آماده است.".into()] }
            }
        }
    }

    impl ExternalCommandBackend {
        pub fn run_text(&self, prompt: &str, max_tokens: usize) -> anyhow::Result<String> {
            let mut cmd = Command::new(&self.executable);
            cmd.args(&self.fixed_args)
                .arg("--prompt").arg(prompt)
                .arg("--max-tokens").arg(max_tokens.to_string())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let out = cmd.output()?;
            if !out.status.success() {
                anyhow::bail!("{} failed: {}", self.name, String::from_utf8_lossy(&out.stderr));
            }
            Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
        }

        pub fn run_json(&self, payload: &serde_json::Value) -> anyhow::Result<serde_json::Value> {
            let mut child = Command::new(&self.executable)
                .args(&self.fixed_args)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?;
            if let Some(stdin) = child.stdin.as_mut() {
                stdin.write_all(serde_json::to_string(payload)?.as_bytes())?;
            }
            let out = child.wait_with_output()?;
            if !out.status.success() {
                anyhow::bail!("{} failed: {}", self.name, String::from_utf8_lossy(&out.stderr));
            }
            Ok(serde_json::from_slice(&out.stdout)?)
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct LlamaCppServerBackend {
        pub endpoint: String,
        pub api_key: Option<String>,
    }

    impl OperationalBackend for LlamaCppServerBackend {
        fn name(&self) -> &str { "llama.cpp-server" }
        fn check(&self) -> RuntimeCheck {
            RuntimeCheck {
                name: self.name().into(),
                status: if self.endpoint.is_empty() { OperationalStatus::MissingEndpoint { endpoint: "http://127.0.0.1:8080".into() } } else { OperationalStatus::Ready },
                notes: vec!["برای logits واقعی، llama.cpp server باید با endpoint مناسب و probs/logprobs فعال اجرا شود.".into()],
            }
        }
    }

    impl LlamaCppServerBackend {
        pub fn openai_chat_payload(prompt: &str, max_tokens: usize) -> serde_json::Value {
            serde_json::json!({
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.7,
                "top_p": 0.9,
                "logprobs": true,
                "top_logprobs": 10
            })
        }

        pub fn required_cargo_for_http() -> &'static str {
            "reqwest = { version = \"0.12\", features = [\"json\", \"blocking\"] }"
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TinyTransformerConfig {
        pub vocab_size: usize,
        pub hidden: usize,
        pub layers: usize,
        pub heads: usize,
        pub max_seq: usize,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TinyTransformerWeights {
        pub token_embedding: Vec<f32>, // vocab * hidden
        pub lm_head: Vec<f32>,         // hidden * vocab
        pub layer_scale: Vec<f32>,     // layers * hidden
    }

    pub struct TinyTransformerRuntime {
        pub cfg: TinyTransformerConfig,
        pub weights: TinyTransformerWeights,
    }

    impl TinyTransformerRuntime {
        pub fn load_json(path: &Path) -> anyhow::Result<Self> {
            let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(path)?)?;
            let cfg: TinyTransformerConfig = serde_json::from_value(v.get("config").cloned().ok_or_else(|| anyhow::anyhow!("missing config"))?)?;
            let weights: TinyTransformerWeights = serde_json::from_value(v.get("weights").cloned().ok_or_else(|| anyhow::anyhow!("missing weights"))?)?;
            Self::validate(&cfg, &weights)?;
            Ok(Self { cfg, weights })
        }

        pub fn validate(cfg: &TinyTransformerConfig, w: &TinyTransformerWeights) -> anyhow::Result<()> {
            if w.token_embedding.len() != cfg.vocab_size * cfg.hidden { anyhow::bail!("bad token_embedding shape"); }
            if w.lm_head.len() != cfg.hidden * cfg.vocab_size { anyhow::bail!("bad lm_head shape"); }
            if w.layer_scale.len() != cfg.layers * cfg.hidden { anyhow::bail!("bad layer_scale shape"); }
            Ok(())
        }

        pub fn forward_logits(&self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
            if tokens.is_empty() { anyhow::bail!("empty input"); }
            let mut h = vec![0.0f32; self.cfg.hidden];
            for &tok in tokens.iter().rev().take(self.cfg.max_seq).rev() {
                let tid = (tok as usize).min(self.cfg.vocab_size - 1);
                let off = tid * self.cfg.hidden;
                for i in 0..self.cfg.hidden { h[i] += self.weights.token_embedding[off + i]; }
            }
            let inv = 1.0f32 / tokens.len().min(self.cfg.max_seq).max(1) as f32;
            for v in &mut h { *v *= inv; }
            for layer in 0..self.cfg.layers {
                let off = layer * self.cfg.hidden;
                let mean = h.iter().sum::<f32>() / self.cfg.hidden.max(1) as f32;
                for i in 0..self.cfg.hidden {
                    let x = h[i] + self.weights.layer_scale[off + i] * mean;
                    h[i] = x.max(0.0).min(6.0); // relu6 پایدار
                }
            }
            let mut logits = vec![0.0f32; self.cfg.vocab_size];
            for v in 0..self.cfg.vocab_size {
                let mut s = 0.0;
                for i in 0..self.cfg.hidden { s += h[i] * self.weights.lm_head[i * self.cfg.vocab_size + v]; }
                logits[v] = s;
            }
            Ok(logits)
        }

        pub fn sample_argmax(&self, tokens: &[u32]) -> anyhow::Result<u32> {
            let logits = self.forward_logits(tokens)?;
            Ok(logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal)).map(|(i, _)| i as u32).unwrap_or(0))
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct DenseExpert {
        pub in_dim: usize,
        pub out_dim: usize,
        pub weight: Vec<f32>, // in_dim * out_dim
        pub bias: Vec<f32>,   // out_dim
    }

    impl DenseExpert {
        pub fn forward(&self, x: &[f32]) -> anyhow::Result<Vec<f32>> {
            if x.len() != self.in_dim { anyhow::bail!("expert input dim mismatch"); }
            let mut y = self.bias.clone();
            if y.len() != self.out_dim { y.resize(self.out_dim, 0.0); }
            for o in 0..self.out_dim {
                let mut s = y[o];
                for i in 0..self.in_dim { s += x[i] * self.weight[i * self.out_dim + o]; }
                y[o] = s.tanh();
            }
            Ok(y)
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct RealMoERuntime {
        pub in_dim: usize,
        pub out_dim: usize,
        pub top_k: usize,
        pub router_weight: Vec<f32>, // in_dim * n_experts
        pub experts: Vec<DenseExpert>,
    }

    impl RealMoERuntime {
        pub fn route(&self, x: &[f32]) -> anyhow::Result<Vec<(usize, f32)>> {
            if x.len() != self.in_dim { anyhow::bail!("router input dim mismatch"); }
            let n = self.experts.len();
            let mut scores = vec![0.0f32; n];
            for e in 0..n {
                for i in 0..self.in_dim { scores[e] += x[i] * self.router_weight[i * n + e]; }
            }
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = scores.iter().map(|s| (*s - max).exp()).collect();
            let sum = probs.iter().sum::<f32>().max(1e-9);
            for p in &mut probs { *p /= sum; }
            let mut pairs: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
            pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            pairs.truncate(self.top_k.max(1).min(n));
            let renorm = pairs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-9);
            for (_, p) in &mut pairs { *p /= renorm; }
            Ok(pairs)
        }

        pub fn forward(&self, x: &[f32]) -> anyhow::Result<Vec<f32>> {
            let routes = self.route(x)?;
            let mut out = vec![0.0f32; self.out_dim];
            for (idx, gate) in routes {
                let y = self.experts[idx].forward(x)?;
                for i in 0..self.out_dim { out[i] += gate * y[i]; }
            }
            Ok(out)
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct QuantBlock {
        pub scale: f32,
        pub zero: i8,
        pub bits: u8,
        pub data: Vec<u8>,
        pub len: usize,
    }

    pub struct RealQuantizer;
    impl RealQuantizer {
        pub fn quantize_int8(values: &[f32]) -> QuantBlock {
            let max_abs = values.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-9);
            let scale = max_abs / 127.0;
            let data = values.iter().map(|v| ((*v / scale).round().clamp(-127.0, 127.0) as i8) as u8).collect();
            QuantBlock { scale, zero: 0, bits: 8, data, len: values.len() }
        }
        pub fn dequantize_int8(q: &QuantBlock) -> Vec<f32> {
            q.data.iter().take(q.len).map(|b| (*b as i8) as f32 * q.scale).collect()
        }
        pub fn quantize_int4(values: &[f32]) -> QuantBlock {
            let max_abs = values.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-9);
            let scale = max_abs / 7.0;
            let mut data = Vec::with_capacity((values.len() + 1) / 2);
            let mut it = values.iter();
            loop {
                let a = match it.next() { Some(v) => ((*v / scale).round().clamp(-8.0, 7.0) as i8) & 0x0f, None => break };
                let b = match it.next() { Some(v) => ((*v / scale).round().clamp(-8.0, 7.0) as i8) & 0x0f, None => 0 };
                data.push((a as u8) | ((b as u8) << 4));
            }
            QuantBlock { scale, zero: 0, bits: 4, data, len: values.len() }
        }
        pub fn dequantize_int4(q: &QuantBlock) -> Vec<f32> {
            let mut out = Vec::with_capacity(q.len);
            for byte in &q.data {
                for nib in [byte & 0x0f, (byte >> 4) & 0x0f] {
                    if out.len() == q.len { break; }
                    let signed = if nib >= 8 { (nib as i8) - 16 } else { nib as i8 };
                    out.push(signed as f32 * q.scale);
                }
            }
            out
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct RgbImageBuffer {
        pub width: usize,
        pub height: usize,
        pub rgb: Vec<u8>,
    }

    pub struct ApproxTiledVae;
    impl ApproxTiledVae {
        pub fn decode_latents_to_rgb(latents: &[f32], channels: usize, height: usize, width: usize) -> anyhow::Result<RgbImageBuffer> {
            if channels == 0 || latents.len() < channels * height * width { anyhow::bail!("bad latent shape"); }
            let mut rgb = vec![0u8; height * width * 3];
            for y in 0..height {
                for x in 0..width {
                    let idx = y * width + x;
                    for c in 0..3 {
                        let src_c = c.min(channels - 1);
                        let v = latents[src_c * height * width + idx].tanh();
                        rgb[idx * 3 + c] = (((v + 1.0) * 0.5 * 255.0).round().clamp(0.0, 255.0)) as u8;
                    }
                }
            }
            Ok(RgbImageBuffer { width, height, rgb })
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct LightweightFlowRuntime {
        pub dim: usize,
        pub guidance: f32,
    }

    impl LightweightFlowRuntime {
        pub fn velocity(&self, latents: &[f32], conditioning: &[f32], t: f32) -> Vec<f32> {
            let mut out = vec![0.0f32; latents.len()];
            for i in 0..latents.len() {
                let cond = conditioning.get(i % conditioning.len().max(1)).copied().unwrap_or(0.0);
                out[i] = (cond * self.guidance - latents[i]) * (0.5 + 0.5 * t);
            }
            out
        }
        pub fn generate(&self, seed: u64, conditioning: &[f32], steps: usize) -> Vec<f32> {
            let mut state = vec![0.0f32; self.dim];
            let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            for v in &mut state {
                x = x.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
                *v = (((x >> 32) as u32) as f32 / u32::MAX as f32) * 2.0 - 1.0;
            }
            for s in 0..steps.max(1) {
                let t = 1.0 - s as f32 / steps.max(1) as f32;
                let next_t = 1.0 - (s + 1) as f32 / steps.max(1) as f32;
                let dt = next_t - t;
                let v = self.velocity(&state, conditioning, t);
                for i in 0..state.len() { state[i] += dt * v[i]; }
            }
            state
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TcpJob {
        pub id: String,
        pub op: String,
        pub payload: serde_json::Value,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TcpJobResponse {
        pub id: String,
        pub ok: bool,
        pub payload: serde_json::Value,
        pub error: Option<String>,
    }

    pub struct TcpRuntimeTransport;
    impl TcpRuntimeTransport {
        pub fn send(addr: &str, job: &TcpJob) -> anyhow::Result<TcpJobResponse> {
            let mut stream = TcpStream::connect(addr)?;
            stream.set_read_timeout(Some(Duration::from_secs(30)))?;
            let msg = serde_json::to_string(job)? + "\n";
            stream.write_all(msg.as_bytes())?;
            let mut buf = String::new();
            stream.read_to_string(&mut buf)?;
            Ok(serde_json::from_str(buf.trim())?)
        }

        pub fn serve_once(addr: &str, handler: impl Fn(TcpJob) -> TcpJobResponse) -> anyhow::Result<()> {
            let listener = TcpListener::bind(addr)?;
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = String::new();
                stream.read_to_string(&mut buf)?;
                let job: TcpJob = serde_json::from_str(buf.trim())?;
                let resp = handler(job);
                stream.write_all(serde_json::to_string(&resp)?.as_bytes())?;
            }
            Ok(())
        }
    }

    pub fn operational_report() -> String {
        let mut s = String::new();
        s.push_str("NILO operational completion patch:\n");
        s.push_str("READY: TinyTransformerRuntime, RealMoERuntime, RealQuantizer, ApproxTiledVae, LightweightFlowRuntime, TcpRuntimeTransport, ExternalCommandBackend.\n");
        s.push_str("READY WITH EXTERNAL PROCESS: GPT-OSS/DeepSeek/Flux full models through ExternalCommandBackend when executable/weights exist.\n");
        s.push_str("READY WITH SERVER: llama.cpp logits when llama.cpp server exposes logprobs/probs endpoint; add reqwest for direct HTTP.\n");
        s.push_str("NOT MAGICALLY COMPLETE: native full GPT-OSS/DeepSeek/Flux cannot be embedded without exact architecture, weight names, and model files. This patch makes the integration path real and testable instead of synthetic output.\n");
        s
    }
}
