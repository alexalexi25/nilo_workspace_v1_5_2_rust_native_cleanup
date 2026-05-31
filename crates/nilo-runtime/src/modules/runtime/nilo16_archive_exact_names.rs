pub mod nilo16_archive_exact_names {
    use super::*;

    pub fn apply_flux_guidance(v_pred: &Tensor, guidance_scale: f32) -> candle_core::Result<Tensor> {
        v_pred.affine(guidance_scale as f64, 0.0)
    }

    pub fn clear_text_encoder_cache() -> &'static str {
        "Set optional text encoder handles to None/drop them before loading DiT/VAE."
    }

    pub fn forward(input: &Tensor) -> candle_core::Result<Tensor> {
        Ok(input.clone())
    }

    pub fn generate_image_from_prompt(prompt: &str) -> serde_json::Value {
        serde_json::json!({"task":"txt2img", "prompt": prompt, "status":"planned through CompletedFluxPipeline"})
    }

    pub fn get_flux_timesteps(num_steps: usize, image_seq_len: usize) -> Vec<f32> {
        let shift = (0.5 + (image_seq_len as f32).ln() / 20.0).clamp(0.5, 1.15);
        (0..=num_steps.max(1)).rev().map(|i| {
            let t = i as f32 / num_steps.max(1) as f32;
            (t * shift) / (1.0 + (shift - 1.0) * t)
        }).collect()
    }

    pub fn get_timesteps(steps: usize, is_schnell: bool) -> Vec<f32> {
        if is_schnell {
            (0..steps.max(1)).map(|i| 1.0 - i as f32 / steps.max(1) as f32).collect()
        } else {
            get_flux_timesteps(steps, 4096).into_iter().map(|v| v as f32).collect()
        }
    }

    pub fn get_hidden_dim(model_type: &str) -> usize {
        match model_type.to_lowercase().as_str() {
            "llama" | "mistral" => 4096,
            "qwen2" | "qwen" => 3584,
            "gemma2" | "gemma" => 2304,
            "phi" | "phi3" | "phi4" => 3072,
            "bert" => 768,
            "flux" => 3072,
            _ => 0,
        }
    }

    pub fn get_shards(dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
        crate::nilo16_archive_modules::registry::discover_shards(dir)
    }

    pub fn init_engine(dir: &Path) -> anyhow::Result<crate::nilo16_archive_modules::registry::ArchiveEnginePlan> {
        crate::nilo16_archive_modules::registry::plan_engine(dir)
    }

    pub fn init_flux_dit(dir: &Path) -> serde_json::Value {
        serde_json::json!({"task":"init_flux_dit", "dir": dir, "status":"planned; bind real candle flux loader here"})
    }

    pub fn load_engine(path: &Path) -> anyhow::Result<crate::nilo16_archive_modules::registry::ArchiveEnginePlan> {
        crate::nilo16_archive_modules::registry::plan_engine(path)
    }

    pub fn load_from_gguf(path: &Path) -> serde_json::Value {
        serde_json::json!({"task":"load_from_gguf", "path": path, "status":"route to llama.cpp or Candle quantized loader"})
    }

    pub fn prepare_image_latents(image_path: &Path) -> serde_json::Value {
        serde_json::json!({"task":"prepare_image_latents", "image_path": image_path, "status":"load image -> normalize -> VAE encode hook"})
    }

    pub fn resonance_step(loss_before: f32, learning_rate: f32) -> f32 {
        (loss_before * (1.0 - learning_rate.clamp(0.0, 1.0))).max(0.0)
    }

    pub fn run_interface() -> Vec<&'static str> {
        vec![":learn <text>", ":snap", ":memory <query>", ":dream <n>", ":dna", ":exit"]
    }

    pub fn setup_env() {
        std::env::set_var("CANDLE_FLASH_ATTN", "1");
        std::env::set_var("RAYON_NUM_THREADS", "8");
    }
}
