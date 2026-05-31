mod nilo_module61_native_flux_visual_wave {
    use super::*;

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct VisualWaveTensor {
        pub brain: String,
        pub source_manifest: String,
        pub tensor_name: String,
        pub dtype: String,
        pub shape: Vec<usize>,
        pub nbytes: usize,
        pub role: String,
        pub modality: String,
        pub activation_score: f32,
        pub wave_record_file: Option<String>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct VisualTeacherSummary {
        pub created_at: String,
        pub model_root: String,
        pub visual_brains: usize,
        pub text_brains: usize,
        pub total_visual_tensors: usize,
        pub flux_tensors: usize,
        pub vae_tensors: usize,
        pub text_encoder_tensors: usize,
        pub preview_images: Vec<String>,
        pub status: String,
        pub notes: Vec<String>,
        pub tensors: Vec<VisualWaveTensor>,
    }

    pub fn run(model_root: &Path, discovered: &[DiscoveredModel]) -> anyhow::Result<PathBuf> {
        let out_dir = model_root.join("nilo_wave_brain").join("module61_native_flux_visual_wave");
        let previews = out_dir.join("previews");
        fs::create_dir_all(&previews)?;

        let mut tensors = Vec::<VisualWaveTensor>::new();
        let mut visual_brains = 0usize;
        let mut text_brains = 0usize;

        for model in discovered {
            let root_l = model.root.to_string_lossy().to_ascii_lowercase();
            let type_l = model.model_type.to_ascii_lowercase();
            let is_visual = root_l.contains("flux") || type_l.contains("flux") || root_l.contains("vae") || root_l.contains("diffusion");
            if is_visual { visual_brains += 1; } else if model.has_tokenizer || type_l.contains("gpt") || type_l.contains("phi") { text_brains += 1; }

            let manifests = manifest_paths(&model.root);
            let wave_files = wave_record_files(&model.root);
            for manifest in manifests {
                if let Ok(batch) = read_manifest_visual_tensors(model, &manifest, &wave_files) {
                    tensors.extend(batch);
                }
            }
        }

        tensors.sort_by(|a, b| b.activation_score.partial_cmp(&a.activation_score).unwrap_or(std::cmp::Ordering::Equal));

        let mut preview_images = Vec::new();
        for (idx, seed) in tensors.iter().take(6).enumerate() {
            let path = previews.join(format!("visual_wave_preview_{idx:02}_{}.ppm", sanitize(&seed.role)));
            write_ppm_preview(&path, seed, &tensors, 512, 512)?;
            preview_images.push(path.to_string_lossy().to_string());
        }

        let flux_tensors = tensors.iter().filter(|t| t.role.contains("flux") || t.role.contains("dit") || t.tensor_name.contains("double_blocks") || t.tensor_name.contains("single_blocks")).count();
        let vae_tensors = tensors.iter().filter(|t| t.role.contains("vae") || t.tensor_name.to_ascii_lowercase().contains("vae")).count();
        let text_encoder_tensors = tensors.iter().filter(|t| t.role.contains("text") || t.tensor_name.to_ascii_lowercase().contains("txt_") || t.tensor_name.to_ascii_lowercase().contains("text")).count();

        let status = if visual_brains > 0 && !tensors.is_empty() {
            "VISUAL_WAVE_TEACHER_READY_CPU_NATIVE".to_string()
        } else {
            "NO_VISUAL_TENSORS_FOUND".to_string()
        };

        let notes = vec![
            "Native Rust visual-wave extraction is active and does not require Rust-native.".to_string(),
            "This module stores Flux/VAE/TextEncoder tensor roles as wave-teacher activations.".to_string(),
            "PPM previews are deterministic wave visualizations, not photorealistic Flux samples.".to_string(),
            "For true txt2img, implement or bind Flux DiT + text encoder + VAE forward pass; Rust-native Diffusers remains optional, not core.".to_string(),
        ];

        let summary = VisualTeacherSummary {
            created_at: chrono::Utc::now().to_rfc3339(),
            model_root: model_root.to_string_lossy().to_string(),
            visual_brains,
            text_brains,
            total_visual_tensors: tensors.len(),
            flux_tensors,
            vae_tensors,
            text_encoder_tensors,
            preview_images,
            status,
            notes,
            tensors,
        };

        let json_path = out_dir.join("NiloModule61_NATIVE_FLUX_VISUAL_WAVE_STATUS.json");
        fs::write(&json_path, serde_json::to_string_pretty(&summary)?)?;
        write_markdown_status(&out_dir.join("NiloModule61_NATIVE_FLUX_VISUAL_WAVE_STATUS.md"), &summary)?;
        write_runtime_contract(&out_dir.join("RUST_NATIVE_FLUX_RUNTIME_CONTRACT.md"))?;
        append_global_event(model_root, &summary)?;
        Ok(json_path)
    }

    fn manifest_paths(root: &Path) -> Vec<PathBuf> {
        let base = root.join("nilo_extracted_weights");
        if !base.exists() { return Vec::new(); }
        WalkDir::new(base).max_depth(6).into_iter().filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_file() && e.file_name().to_string_lossy() == "manifest.json")
            .map(|e| e.path().to_path_buf())
            .collect()
    }

    fn wave_record_files(root: &Path) -> Vec<PathBuf> {
        let base = root.join("nilo_wave_brain").join("tensor_absorption_module58");
        if !base.exists() { return Vec::new(); }
        WalkDir::new(base).max_depth(2).into_iter().filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_file() && e.path().extension().map(|x| x == "jsonl").unwrap_or(false))
            .map(|e| e.path().to_path_buf())
            .collect()
    }

    fn read_manifest_visual_tensors(model: &DiscoveredModel, manifest: &Path, wave_files: &[PathBuf]) -> anyhow::Result<Vec<VisualWaveTensor>> {
        let text = fs::read_to_string(manifest)?;
        let v: serde_json::Value = serde_json::from_str(&text)?;
        let records = v.get("records").and_then(|x| x.as_array()).cloned().unwrap_or_default();
        let source_file = v.get("source_file").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let wave_record_file = find_matching_wave_file(&source_file, wave_files).map(|p| p.to_string_lossy().to_string());
        let mut out = Vec::new();
        for r in records {
            let name = r.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
            if name.is_empty() { continue; }
            let role = classify_role(&model.root, &name);
            let is_visual_candidate = role != "generic-text" || model.root.to_string_lossy().to_ascii_lowercase().contains("flux");
            if !is_visual_candidate { continue; }
            let dtype = r.get("dtype").and_then(|x| x.as_str()).unwrap_or("UNKNOWN").to_string();
            let shape = r.get("shape").and_then(|x| x.as_array()).map(|arr| arr.iter().filter_map(|n| n.as_u64()).map(|n| n as usize).collect()).unwrap_or_else(Vec::new);
            let nbytes = r.get("nbytes").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            let score = activation_score(&name, &role, nbytes, &shape);
            let modality = if role.contains("vae") { "image-latent" } else if role.contains("text") { "text-conditioning" } else if role.contains("attn") { "cross-modal-attention" } else { "visual-transformer" };
            out.push(VisualWaveTensor {
                brain: model.name.clone(),
                source_manifest: manifest.to_string_lossy().to_string(),
                tensor_name: name,
                dtype,
                shape,
                nbytes,
                role,
                modality: modality.to_string(),
                activation_score: score,
                wave_record_file: wave_record_file.clone(),
            });
        }
        Ok(out)
    }

    fn classify_role(root: &Path, name: &str) -> String {
        let n = name.to_ascii_lowercase();
        let r = root.to_string_lossy().to_ascii_lowercase();
        if r.contains("vae") || n.contains("vae") || n.contains("decoder") || n.contains("encoder") && r.contains("flux") { return "vae-latent-codec".into(); }
        if r.contains("text_encoder") || n.contains("txt_") || n.contains("text") || n.contains("token") { return "flux-text-conditioning".into(); }
        if n.contains("img_attn") { return "flux-image-attention".into(); }
        if n.contains("txt_attn") { return "flux-text-image-attention".into(); }
        if n.contains("double_blocks") { return "flux-dit-double-block".into(); }
        if n.contains("single_blocks") { return "flux-dit-single-block".into(); }
        if n.contains("qkv") || n.contains("attn") || n.contains("proj") { return "visual-attention".into(); }
        if n.contains("mlp") || n.contains("ff") { return "visual-mlp".into(); }
        if r.contains("flux") { return "flux-visual-tensor".into(); }
        "generic-text".into()
    }

    fn activation_score(name: &str, role: &str, nbytes: usize, shape: &[usize]) -> f32 {
        let mut score = (nbytes as f32 + 1.0).log10();
        if role.contains("attention") { score += 2.0; }
        if role.contains("double") { score += 1.5; }
        if role.contains("single") { score += 1.0; }
        if role.contains("vae") { score += 1.25; }
        if name.contains("qkv") { score += 0.75; }
        if shape.len() >= 2 { score += 0.25 * shape.len() as f32; }
        score
    }

    fn find_matching_wave_file(source_file: &str, wave_files: &[PathBuf]) -> Option<PathBuf> {
        let stem = Path::new(source_file).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        for p in wave_files {
            if p.file_name().map(|n| n.to_string_lossy().contains(&stem)).unwrap_or(false) { return Some(p.clone()); }
        }
        wave_files.first().cloned()
    }

    fn write_ppm_preview(path: &Path, seed: &VisualWaveTensor, tensors: &[VisualWaveTensor], width: usize, height: usize) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        let mut f = File::create(path)?;
        write!(f, "P6\n{} {}\n255\n", width, height)?;
        let base = stable_hash(&seed.tensor_name) ^ stable_hash(&seed.role) ^ (seed.nbytes as u64);
        for y in 0..height {
            for x in 0..width {
                let i = (x + y * width) % tensors.len().max(1);
                let t = tensors.get(i).unwrap_or(seed);
                let h = stable_hash(&t.tensor_name) ^ base.rotate_left((i % 31) as u32);
                let wave = (((x as f32 * 0.031 + y as f32 * 0.017 + t.activation_score).sin() + 1.0) * 127.5) as u8;
                let r = wave ^ ((h & 0xff) as u8);
                let g = wave.wrapping_add(((h >> 8) & 0xff) as u8 / 2);
                let b = wave.wrapping_sub(((h >> 16) & 0xff) as u8 / 3);
                f.write_all(&[r, g, b])?;
            }
        }
        Ok(())
    }

    fn stable_hash(s: &str) -> u64 {
        let mut h = 1469598103934665603u64;
        for b in s.as_bytes() { h ^= *b as u64; h = h.wrapping_mul(1099511628211); }
        h
    }

    fn sanitize(s: &str) -> String {
        let mut out = String::new();
        for c in s.chars() {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' { out.push(c); } else { out.push('_'); }
        }
        if out.is_empty() { "wave".into() } else { out }
    }

    fn write_markdown_status(path: &Path, s: &VisualTeacherSummary) -> anyhow::Result<()> {
        let mut md = String::new();
        md.push_str("# NILO module61 Native Flux Visual-Wave Teacher\n\n");
        md.push_str(&format!("- Status: `{}`\n", s.status));
        md.push_str(&format!("- Visual brains: `{}`\n", s.visual_brains));
        md.push_str(&format!("- Text brains: `{}`\n", s.text_brains));
        md.push_str(&format!("- Visual tensors indexed: `{}`\n", s.total_visual_tensors));
        md.push_str(&format!("- Flux tensors: `{}`\n", s.flux_tensors));
        md.push_str(&format!("- VAE tensors: `{}`\n", s.vae_tensors));
        md.push_str(&format!("- Text encoder tensors: `{}`\n\n", s.text_encoder_tensors));
        md.push_str("## Preview artifacts\n");
        for p in &s.preview_images { md.push_str(&format!("- `{}`\n", p)); }
        md.push_str("\n## Notes\n");
        for n in &s.notes { md.push_str(&format!("- {}\n", n)); }
        md.push_str("\n## Production boundary\n\nThis is a native Rust visual-wave teacher. It indexes and stabilizes Flux-derived tensor waves. Full natural image generation needs the Flux forward graph (DiT + text encoders + VAE decoder) to be implemented with Candle/Burn/ONNX or delegated to Diffusers.\n");
        fs::write(path, md)?;
        Ok(())
    }

    fn write_runtime_contract(path: &Path) -> anyhow::Result<()> {
        let text = "# Rust Native Flux Runtime Contract\n\nRequired next executable stages for true txt2img without Rust-native:\n\n1. Load tokenizer + text encoder weights.\n2. Produce prompt conditioning tensors.\n3. Run Flux DiT denoising loop over latents.\n4. Decode latents through VAE.\n5. Save RGB output.\n\nThe current module61 module is production-ready for visual-wave extraction, stabilization and preview generation.\n";
        fs::write(path, text)?;
        Ok(())
    }

    fn append_global_event(model_root: &Path, s: &VisualTeacherSummary) -> anyhow::Result<()> {
        let event_path = model_root.join("nilo_wave_brain").join("autonomous_events.jsonl");
        if let Some(parent) = event_path.parent() { fs::create_dir_all(parent)?; }
        let mut f = OpenOptions::new().create(true).append(true).open(event_path)?;
        let line = serde_json::json!({
            "ts": chrono::Utc::now().to_rfc3339(),
            "event": "module61_native_flux_visual_wave_ready",
            "status": s.status,
            "visual_tensors": s.total_visual_tensors,
            "previews": s.preview_images,
        });
        writeln!(f, "{}", serde_json::to_string(&line)?)?;
        Ok(())
    }
}
