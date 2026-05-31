pub mod nilo16_vision_experimental {
    use super::*;

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct FluxRuntimeConfig {
        pub hidden_size: usize,
        pub num_heads: usize,
        pub double_blocks: usize,
        pub single_blocks: usize,
        pub patch_size: usize,
        pub vae_scale_factor: usize,
        pub dtype_name: String,
        pub use_layer_offload: bool,
        pub use_lora: bool,
        pub use_controlnet: bool,
    }

    impl Default for FluxRuntimeConfig {
        fn default() -> Self {
            Self { hidden_size: 3072, num_heads: 24, double_blocks: 19, single_blocks: 38, patch_size: 2, vae_scale_factor: 8, dtype_name: "bf16".into(), use_layer_offload: true, use_lora: false, use_controlnet: false }
        }
    }

    #[derive(Debug, Clone)]
    pub struct FlowMatchingScheduler {
        pub timesteps: Vec<f32>,
    }

    impl FlowMatchingScheduler {
        pub fn new(num_steps: usize, shift: f32) -> Self {
            let mut timesteps: Vec<f32> = (0..=num_steps).rev().map(|i| i as f32 / num_steps as f32).collect();
            if shift != 1.0 {
                for t in &mut timesteps {
                    *t = (*t * shift) / (1.0 + (shift - 1.0) * *t);
                }
            }
            Self { timesteps }
        }

        pub fn step(latents: &Tensor, v_pred: &Tensor, t: f32, next_t: f32) -> candle_core::Result<Tensor> {
            latents.add(&v_pred.affine((next_t - t) as f64, 0.0)?)
        }
    }

    #[derive(Debug, Clone)]
    pub struct LoraDescriptor {
        pub path: PathBuf,
        pub rank: usize,
        pub alpha: f32,
        pub strength: f32,
    }

    #[derive(Debug, Clone)]
    pub enum VisionTask {
        Txt2Img { prompt: String, width: usize, height: usize, steps: usize },
        Img2Img { prompt: String, image_path: PathBuf, strength: f32, steps: usize },
        Inpaint { prompt: String, image_path: PathBuf, mask_path: PathBuf, steps: usize },
        Outpaint { prompt: String, image_path: PathBuf, new_width: usize, new_height: usize, steps: usize },
        Upscale { image_path: PathBuf, scale: u32 },
    }

    pub struct VisionPipelinePlan {
        pub config: FluxRuntimeConfig,
        pub loras: Vec<LoraDescriptor>,
    }

    impl VisionPipelinePlan {
        pub fn new(config: FluxRuntimeConfig) -> Self { Self { config, loras: vec![] } }

        pub fn add_lora(&mut self, path: PathBuf, rank: usize, alpha: f32, strength: f32) {
            self.loras.push(LoraDescriptor { path, rank, alpha, strength });
        }

        pub fn describe(&self) -> String {
            format!(
                "Flux plan: hidden={} heads={} double={} single={} dtype={} offload={} loras={} controlnet={}",
                self.config.hidden_size,
                self.config.num_heads,
                self.config.double_blocks,
                self.config.single_blocks,
                self.config.dtype_name,
                self.config.use_layer_offload,
                self.loras.len(),
                self.config.use_controlnet,
            )
        }
    }

    pub fn pack_latents_shape(b: usize, c: usize, h: usize, w: usize) -> (usize, usize, usize) {
        (b, (h / 2) * (w / 2), c * 4)
    }

    pub fn unpack_latents_shape(b: usize, height: usize, width: usize) -> (usize, usize, usize, usize) {
        (b, 16, height / 8, width / 8)
    }

    pub fn generate_patch_coords(width: usize, height: usize) -> Vec<[f32; 3]> {
        let latent_h = height / 8;
        let latent_w = width / 8;
        let h_patches = latent_h / 2;
        let w_patches = latent_w / 2;
        let mut ids = Vec::with_capacity(h_patches * w_patches);
        for y in 0..h_patches {
            for x in 0..w_patches {
                ids.push([y as f32, x as f32, 0.0]);
            }
        }
        ids
    }
}
