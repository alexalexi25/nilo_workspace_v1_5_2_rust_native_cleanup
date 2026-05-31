pub mod nilo_module85_tensor_wave_activation_layer {
    use anyhow::Result;
    use std::path::Path;

    pub fn run(root: &Path) -> Result<crate::nilo_v1_tensor_wave_iterative_consensus_core::NiloModule82RunReport> {
        if std::env::var_os("NILO_V1_FULL_TENSOR_WAVE").is_none() {
            std::env::set_var("NILO_V1_FULL_TENSOR_WAVE", "1");
        }
        if std::env::var_os("NILO_V1_ASK_TEACHERS").is_none() {
            let ask = std::env::var("NILO_V1_ASK_TEACHERS").or_else(|_| std::env::var("NILO_V1_ASK_TEACHERS")).unwrap_or_else(|_| "1".to_string());
            std::env::set_var("NILO_V1_ASK_TEACHERS", ask);
        }
        for (new_key, old_key) in [
            ("NILO_V1_STABILIZATION_ROUNDS", "NILO_V1_STABILIZATION_ROUNDS"),
            ("NILO_V1_TARGET_STABILITY", "NILO_V1_TARGET_STABILITY"),
            ("NILO_V1_MAX_TENSORS", "NILO_V1_MAX_TENSORS"),
            ("NILO_V1_WAVE_DIMS", "NILO_V1_WAVE_DIMS"),
            ("NILO_V1_SAMPLE_VALUES", "NILO_V1_SAMPLE_VALUES"),
            ("NILO_V1_MAX_TEACHERS", "maximum Ollama teacher models; default loads all discovered models"),
        ] {
            if let Ok(v) = std::env::var(new_key) { std::env::set_var(old_key, v); }
        }
        crate::nilo_v1_tensor_wave_iterative_consensus_core::run_full_production_cycle(root)
    }
}
