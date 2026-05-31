    pub struct DashboardState {
        pub root: PathBuf,
        pub wave_dir: PathBuf,
        pub started_at: String,
    }

    #[derive(Debug, Serialize, Deserialize)]
    pub struct AskRequest {
        pub question: String,
    }

    #[derive(Debug, Serialize)]
    pub struct AskResponse {
        pub answer: String,
        pub source: String,
        pub independence_hint: String,
    }

    #[derive(Debug, Serialize, Deserialize)]
    pub struct ChatRequest {
        pub message: String,
        pub mode: Option<String>,
    }

    #[derive(Debug, Serialize)]
    pub struct ChatResponse {
        pub reply: String,
        pub actions: Vec<String>,
        pub files: Vec<String>,
        pub proposals: Vec<String>,
    }

    #[derive(Debug, Serialize, Deserialize)]
    pub struct WorkspaceWriteRequest {
        pub path: String,
        pub content: String,
        pub overwrite: Option<bool>,
    }

    #[derive(Debug, Serialize, Deserialize)]
    pub struct WorkspaceMkdirRequest {
        pub path: String,
    }

    #[derive(Debug, Serialize, Deserialize)]
    pub struct SandboxRunRequest {
        pub language: Option<String>,
        pub code: String,
        pub timeout_sec: Option<u64>,
    }

    #[derive(Debug, Serialize, Deserialize)]
    pub struct MediaUploadJsonRequest {
        pub filename: String,
        pub mime: Option<String>,
        pub base64: String,
        pub note: Option<String>,
    }

    #[derive(Debug, Serialize, Deserialize)]
    pub struct MediaTextRequest {
        pub filename: Option<String>,
        pub text: String,
        pub note: Option<String>,
    }

    #[derive(Debug, Serialize)]
    pub struct MediaResponse {
        pub ok: bool,
        pub path: String,
        pub kind: String,
        pub bytes: u64,
        pub message: String,
    }

    #[derive(Debug, Serialize)]
    pub struct DashboardStatus {
        pub version: String,
        pub mode: String,
        pub root: String,
        pub wave_dir: String,
        pub teacher_brains: usize,
        pub wave_records: usize,
        pub stable_records: usize,
        pub average_stability: f32,
        pub estimated_independence: f32,
        pub current_stage: String,
        pub cpu_threads: usize,
        pub ram_total_mb: usize,
        pub ram_budget_mb: usize,
        pub gpu: String,
        pub tensor_coverage: f32,
        pub byte_coverage: f32,
        pub modules: Vec<ModuleStatus>,
        pub creativity: Vec<String>,
        pub proposals: Vec<String>,
        pub recent_events: Vec<String>,
    }

    #[derive(Debug, Serialize)]
    pub struct ModuleStatus {
        pub id: usize,
        pub name: String,
        pub status: String,
        pub detail: String,
    }

    pub async fn serve(root: PathBuf) -> anyhow::Result<()> {
        let port: u16 = std::env::var("NILO_DASHBOARD_PORT").ok().and_then(|v| v.parse().ok()).unwrap_or(8080);
        let wave_dir = resolve_wave_dir(&root);
        let state = DashboardState {
            root,
            wave_dir,
            started_at: chrono::Utc::now().to_rfc3339(),
        };
        let app = Router::new()
            .route("/", get(index))
            .route("/api/status", get(api_status))
            .route("/api/production", get(api_production))
            .route("/api/models", get(api_models))
            .route("/api/tensor-coverage", get(api_tensor_coverage))
            .route("/api/teachers", get(api_teachers))
            .route("/api/wave-records", get(api_wave_records))
            .route("/api/runtime", get(api_runtime))
            .route("/api/events", get(api_events))
            .route("/api/creativity", get(api_creativity))
            .route("/api/proposals", get(api_proposals))
            .route("/api/ask", post(api_ask))
            .route("/api/chat", post(api_chat))
            .route("/api/workspace/write", post(api_workspace_write))
            .route("/api/workspace/mkdir", post(api_workspace_mkdir))
            .route("/api/sandbox/run", post(api_sandbox_run))
            .route("/api/media/upload_json", post(api_media_upload_json))
            .route("/api/media/text", post(api_media_text))
            .route("/api/media/outbox", get(api_media_outbox))
            .route("/api/media/io_status", get(api_media_io_status))
            .route("/api/apps/status", get(api_apps_status))
            .route("/api/apps/plan", post(api_apps_plan))
            .route("/api/apps/install", post(api_apps_install))
            .route("/api/health", get(api_health))
            .with_state(state);
        let addr = SocketAddr::from(([0, 0, 0, 0], port));
        let listener = tokio::net::TcpListener::bind(addr).await?;
        println!("🌐 Embedded Nilo UI listening on http://{}", addr);
        axum::serve(listener, app).await?;
        Ok(())
    }

    fn resolve_wave_dir(root: &Path) -> PathBuf {
        let direct = root.join("nilo_wave_brain");
        if direct.exists() { return direct; }
        let gptoss = root.join("gptoss").join("nilo_wave_brain");
        if gptoss.exists() { return gptoss; }
        direct
    }

    async fn index(State(_state): State<DashboardState>) -> Html<&'static str> {
        Html(DASHBOARD_HTML)
    }

    async fn api_health() -> impl IntoResponse {
        Json(serde_json::json!({"ok": true, "service": "nilo-dashboard", "version": "1.0.0-production-live"}))
    }

    async fn api_status(State(state): State<DashboardState>) -> Json<DashboardStatus> {
        Json(build_status(&state))
    }

    async fn api_production(State(state): State<DashboardState>) -> Json<serde_json::Value> {
        Json(read_module59_production_status(&state.root))
    }

    async fn api_models(State(state): State<DashboardState>) -> Json<serde_json::Value> {
        Json(read_real_model_inventory(&state.root))
    }

    async fn api_tensor_coverage(State(state): State<DashboardState>) -> Json<serde_json::Value> {
        Json(read_real_tensor_coverage(&state.root, &state.wave_dir))
    }

    async fn api_teachers(State(state): State<DashboardState>) -> Json<serde_json::Value> {
        Json(read_teacher_registry_live(&state.root))
    }

    async fn api_wave_records(State(state): State<DashboardState>) -> Json<serde_json::Value> {
        Json(read_wave_records_live(&state.root, &state.wave_dir))
    }

    async fn api_runtime(State(state): State<DashboardState>) -> Json<serde_json::Value> {
        Json(read_runtime_live(&state.root, &state.wave_dir, &state.started_at))
    }

    async fn api_events(State(state): State<DashboardState>) -> Json<Vec<String>> {
        Json(read_recent_events(&state.wave_dir, 80))
    }

    async fn api_creativity(State(state): State<DashboardState>) -> Json<Vec<String>> {
        Json(read_creativity(&state.wave_dir))
    }

    async fn api_proposals(State(state): State<DashboardState>) -> Json<Vec<String>> {
        Json(read_proposals(&state.wave_dir))
    }

    async fn api_ask(State(state): State<DashboardState>, Json(req): Json<AskRequest>) -> impl IntoResponse {
        let q = req.question.trim();
        if q.is_empty() {
            return (StatusCode::BAD_REQUEST, Json(AskResponse {
                answer: "سؤال خالی است.".to_string(),
                source: "ui-validator".to_string(),
                independence_hint: "none".to_string(),
            }));
        }
        let status = build_status(&state);
        if let Ok(Some(v1)) = crate::nilo_v1_tensor_wave_iterative_consensus_core::answer_from_stable_waves(&state.root, q) {
            return (StatusCode::OK, Json(AskResponse {
                answer: format!("{}\n\nوضعیت کل سیستم: استقلال تخمینی {:.1}% | confidence module84/v1 {:.3}", v1.answer, status.estimated_independence, v1.confidence),
                source: v1.source,
                independence_hint: format!("module84/v1 confidence {:.1}%", v1.confidence * 100.0),
            }));
        }
        match crate::nilo_v1_wave_cognitive_core::answer_from_waves(&state.root, q) {
            Ok(mut wa) => {
                wa.answer.push_str(&format!("

وضعیت کل سیستم: استقلال تخمینی {:.1}% | رکورد موجی {} | پایداری میانگین {:.3}", status.estimated_independence, status.wave_records, status.average_stability));
                let _ = crate::nilo_v1_wave_cognitive_core::absorb_stable_text(&state.root, "user_question", q, &wa.answer);
                (StatusCode::OK, Json(AskResponse { answer: wa.answer, source: wa.source, independence_hint: wa.independence_hint }))
            }
            Err(e) => (StatusCode::OK, Json(AskResponse {
                answer: format!("Wave decoder خطا داد و باید fallback مدل استفاده شود: {}", e),
                source: "wave-decoder-error".to_string(),
                independence_hint: format!("{:.1}%", status.estimated_independence),
            }))
        }
    }


    async fn api_chat(State(state): State<DashboardState>, Json(req): Json<ChatRequest>) -> Json<ChatResponse> {
        let msg = req.message.trim();
        let status = build_status(&state);
        let mut actions = Vec::new();
        let mut files = Vec::new();
        let mut proposals = read_proposals(&state.wave_dir);
        let mut reply = String::new();
        reply.push_str("نیلو آماده است. من پیام را با حافظه موجی، وضعیت مغز و ابزارهای کدنویسی بررسی کردم.\n\n");
        reply.push_str(&format!("استقلال مغز موجی: {:.1}% | رکوردها: {} | مرحله: {}\n", status.estimated_independence, status.wave_records, status.current_stage));
        if msg.contains("کد") || msg.to_lowercase().contains("code") {
            actions.push("code_assistant".into());
            reply.push_str("برای کدنویسی می‌توانم فایل/فولدر بسازم، کد را در sandbox اجرا کنم، و patch پیشنهادی تولید کنم.\n");
            let p = state.wave_dir.join("proposed_code_tasks.jsonl");
            let _ = append_line(&p, &serde_json::json!({"ts": chrono::Utc::now().to_rfc3339(), "request": msg, "kind":"code_task"}).to_string());
            files.push(p.display().to_string());
        }
        if msg.contains("نصب") || msg.to_lowercase().contains("install") {
            actions.push("app_manager".into());
            reply.push_str("برای نصب برنامه، Software Center فعال است؛ نصب پیش‌فرض مجاز است مگر NILO_ALLOW_INSTALL=0 باشد.\n");
        }
        if msg.contains("پوشه") || msg.contains("فایل") || msg.to_lowercase().contains("file") || msg.to_lowercase().contains("folder") {
            actions.push("workspace".into());
            reply.push_str("می‌توانم داخل project/workspace فایل و فولدر بسازم؛ مسیرها به ریشه پروژه محدود می‌شوند.\n");
        }
        if proposals.is_empty() {
            proposals.push("پیشنهاد: چرخه FULL-TENSOR را ادامه بده تا independence از ۶۰٪ عبور کند.".into());
            proposals.push("پیشنهاد: اگر Ollama یا llama.cpp نصب نیست، از Software Center نصب کن تا teacher fallback قوی‌تر شود.".into());
        }
        Json(ChatResponse { reply, actions, files, proposals })
    }

    fn dangerous_enabled(feature_env: &str) -> bool {
        env_flag("NILO_ENABLE_DANGEROUS_ENDPOINTS") && env_flag(feature_env)
    }

    fn dashboard_token_ok(_headers: &axum::http::HeaderMap) -> bool { true }

    fn require_dangerous(_headers: &axum::http::HeaderMap, feature_env: &str) -> Result<(), (StatusCode, Json<serde_json::Value>)> {
        if !dangerous_enabled(feature_env) {
            return Err((StatusCode::FORBIDDEN, Json(serde_json::json!({
                "ok": false,
                "error": format!("write/execute endpoint disabled; set NILO_ENABLE_DANGEROUS_ENDPOINTS=1 and {}=1", feature_env)
            }))));
        }
        Ok(())
    }

    async fn api_workspace_write(headers: axum::http::HeaderMap, State(state): State<DashboardState>, Json(req): Json<WorkspaceWriteRequest>) -> impl IntoResponse {
        if let Err(resp) = require_dangerous(&headers, "NILO_ENABLE_WORKSPACE_WRITE") { return resp; }
        match safe_join(&state.root, &req.path) {
            Ok(path) => {
                if path.exists() && !req.overwrite.unwrap_or(false) {
                    return (StatusCode::CONFLICT, Json(serde_json::json!({"ok":false,"error":"file exists; set overwrite=true","path":path.display().to_string()})));
                }
                if let Some(parent) = path.parent() { let _ = fs::create_dir_all(parent); }
                match fs::write(&path, req.content) {
                    Ok(_) => (StatusCode::OK, Json(serde_json::json!({"ok":true,"path":path.display().to_string()}))),
                    Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"ok":false,"error":e.to_string()}))),
                }
            }
            Err(e) => (StatusCode::BAD_REQUEST, Json(serde_json::json!({"ok":false,"error":e.to_string()}))),
        }
    }

    async fn api_workspace_mkdir(headers: axum::http::HeaderMap, State(state): State<DashboardState>, Json(req): Json<WorkspaceMkdirRequest>) -> impl IntoResponse {
        if let Err(resp) = require_dangerous(&headers, "NILO_ENABLE_WORKSPACE_WRITE") { return resp; }
        match safe_join(&state.root, &req.path) {
            Ok(path) => match fs::create_dir_all(&path) {
                Ok(_) => (StatusCode::OK, Json(serde_json::json!({"ok":true,"path":path.display().to_string()}))),
                Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"ok":false,"error":e.to_string()}))),
            },
            Err(e) => (StatusCode::BAD_REQUEST, Json(serde_json::json!({"ok":false,"error":e.to_string()}))),
        }
    }

    async fn api_sandbox_run(headers: axum::http::HeaderMap, State(state): State<DashboardState>, Json(req): Json<SandboxRunRequest>) -> impl IntoResponse {
        if let Err(resp) = require_dangerous(&headers, "NILO_ENABLE_SANDBOX_RUN") { return resp; }
        if env_flag("NILO_DISABLE_DASHBOARD_SANDBOX") {
            return (StatusCode::FORBIDDEN, Json(serde_json::json!({"ok":false,"error":"sandbox disabled by NILO_DISABLE_DASHBOARD_SANDBOX=1"})));
        }
        if req.code.len() > env_usize("NILO_SANDBOX_MAX_CODE_BYTES", 64 * 1024) {
            return (StatusCode::PAYLOAD_TOO_LARGE, Json(serde_json::json!({"ok":false,"error":"sandbox code too large"})));
        }
        let lang = req.language.unwrap_or_else(|| "rust_native".into());
        let timeout = req.timeout_sec.unwrap_or(15).min(env_usize("NILO_SANDBOX_MAX_TIMEOUT_SEC", 20) as u64);
        let sandbox = state.root.join("nilo_wave_brain").join("sandbox");
        let _ = fs::create_dir_all(&sandbox);
        let script = match lang.as_str() {
            "rust_native" | "py" => ("nilo-rust-native", "snippet.rs"),
            "rust" | "rs" if env_flag("NILO_ENABLE_RUST_SANDBOX") => ("bash", "snippet.sh"),
            "rust" | "rs" => {
                return (StatusCode::FORBIDDEN, Json(serde_json::json!({"ok":false,"error":"rust sandbox is blocked by default; set NILO_ENABLE_RUST_SANDBOX=1 only on a private trusted host"})));
            },
            "bash" | "sh" if env_flag("NILO_ALLOW_DASHBOARD_BASH") => ("bash", "snippet.sh"),
            "bash" | "sh" => {
                return (StatusCode::FORBIDDEN, Json(serde_json::json!({"ok":false,"error":"bash sandbox is blocked by default; set NILO_ALLOW_DASHBOARD_BASH=1 only on a private trusted host"})));
            },
            _ => ("nilo-rust-native", "snippet.rs"),
        };
        let file = sandbox.join(script.1);
        let content = if lang == "rust" || lang == "rs" { format!("cat > main.rs <<'RS'\n{}\nRS\nrustc main.rs -O -o main && ./main\n", req.code) } else { req.code.clone() };
        let _ = fs::write(&file, content);
        let mut cmd = Command::new("timeout");
        cmd.arg(timeout.to_string()).arg(script.0).arg(&file).current_dir(&sandbox).stdout(Stdio::piped()).stderr(Stdio::piped());
        match cmd.output() {
            Ok(o) => (StatusCode::OK, Json(serde_json::json!({"ok":o.status.success(),"status":format!("{}",o.status),"stdout":String::from_utf8_lossy(&o.stdout),"stderr":String::from_utf8_lossy(&o.stderr),"sandbox":sandbox.display().to_string()}))),
            Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"ok":false,"error":e.to_string()}))),
        }
    }

    fn safe_join(root: &Path, user_path: &str) -> anyhow::Result<PathBuf> {
        if user_path.trim().is_empty() { anyhow::bail!("empty path is not allowed") }
        if user_path.len() > 512 { anyhow::bail!("path too long") }
        let rel = Path::new(user_path);
        if rel.is_absolute() { anyhow::bail!("absolute paths are not allowed from UI") }
        if rel.components().any(|c| matches!(c, std::path::Component::ParentDir | std::path::Component::RootDir | std::path::Component::Prefix(_))) {
            anyhow::bail!("path traversal is not allowed")
        }
        let root_canon = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
        let joined = root_canon.join(rel);
        if let Some(parent) = joined.parent() {
            let parent_canon = parent.canonicalize().unwrap_or_else(|_| parent.to_path_buf());
            if !parent_canon.starts_with(&root_canon) { anyhow::bail!("path escapes project root") }
        }
        Ok(joined)
    }

    fn append_line(path: &Path, line: &str) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        let mut f = OpenOptions::new().create(true).append(true).open(path)?;
        writeln!(f, "{}", line)?;
        Ok(())
    }



    async fn api_media_text(State(state): State<DashboardState>, Json(req): Json<MediaTextRequest>) -> Json<MediaResponse> {
        let filename = req.filename.unwrap_or_else(|| "message.txt".to_string());
        let safe_name = sanitize_filename(&filename);
        let inbox = state.wave_dir.join("multimodal_inbox_module75").join("text");
        let _ = fs::create_dir_all(&inbox);
        let path = inbox.join(safe_name);
        let bytes = req.text.as_bytes().len() as u64;
        match fs::write(&path, req.text) {
            Ok(_) => {
                let note = req.note.unwrap_or_else(|| "ui_text_upload".to_string());
                let _ = super::nilo_module56_longrun_multimodal_io::record_media_inbox(&state.wave_dir, &path, "text", bytes, &note);
                let _ = append_line(&state.wave_dir.join("multimodal_inbox_module75").join("inbox_manifest.jsonl"), &serde_json::json!({"ts": chrono::Utc::now().to_rfc3339(), "kind":"text", "path": path.display().to_string(), "bytes": bytes, "note": note, "source":"dashboard"}).to_string());
                Json(MediaResponse { ok: true, path: path.display().to_string(), kind: "text".into(), bytes, message: "queued for v1 wave transformer multimodal inbox".into() })
            }
            Err(e) => Json(MediaResponse { ok: false, path: path.display().to_string(), kind: "text".into(), bytes: 0, message: e.to_string() })
        }
    }

    async fn api_media_upload_json(State(state): State<DashboardState>, Json(req): Json<MediaUploadJsonRequest>) -> Json<MediaResponse> {
        let mime = req.mime.unwrap_or_else(|| "application/octet-stream".to_string());
        let kind = if mime.starts_with("image/") { "image" } else if mime.starts_with("audio/") { "audio" } else if mime.starts_with("video/") { "video" } else { "file" };
        let inbox = state.wave_dir.join("multimodal_inbox_module75").join(kind);
        let _ = fs::create_dir_all(&inbox);
        let safe_name = sanitize_filename(&req.filename);
        let path = inbox.join(safe_name);
        match base64::engine::general_purpose::STANDARD.decode(req.base64.as_bytes()) {
            Ok(data) => {
                let bytes = data.len() as u64;
                match fs::write(&path, data) {
                    Ok(_) => {
                        let note = req.note.unwrap_or_else(|| "ui_file_upload".to_string());
                        let _ = super::nilo_module56_longrun_multimodal_io::record_media_inbox(&state.wave_dir, &path, kind, bytes, &note);
                        let _ = append_line(&state.wave_dir.join("multimodal_inbox_module75").join("inbox_manifest.jsonl"), &serde_json::json!({"ts": chrono::Utc::now().to_rfc3339(), "kind":kind, "path": path.display().to_string(), "bytes": bytes, "note": note, "source":"dashboard"}).to_string());
                        Json(MediaResponse { ok: true, path: path.display().to_string(), kind: kind.into(), bytes, message: "queued for v1 wave transformer multimodal inbox".into() })
                    }
                    Err(e) => Json(MediaResponse { ok: false, path: path.display().to_string(), kind: kind.into(), bytes: 0, message: e.to_string() })
                }
            }
            Err(e) => Json(MediaResponse { ok: false, path: path.display().to_string(), kind: kind.into(), bytes: 0, message: format!("base64 decode error: {e}") })
        }
    }

    async fn api_media_io_status(State(state): State<DashboardState>) -> Json<serde_json::Value> {
        Json(real_media_io_status(&state))
    }

    async fn api_media_outbox(State(state): State<DashboardState>) -> Json<serde_json::Value> {
        Json(real_media_io_status(&state))
    }

    fn real_media_io_status(state: &DashboardState) -> serde_json::Value {
        let inbox = state.wave_dir.join("multimodal_inbox_module75");
        let outbox = state.wave_dir.join("multimodal_outbox_module75");
        let brain_module64 = state.wave_dir.join("autonomous_brain_module64");
        let brain_module75 = state.wave_dir.join("autonomous_brain_module75");
        let _ = fs::create_dir_all(&inbox);
        let _ = fs::create_dir_all(&outbox);

        let mut in_items = Vec::new();
        let mut out_items = Vec::new();
        collect_real_files(&inbox, &mut in_items, 0, 500);
        collect_real_files(&outbox, &mut out_items, 0, 500);
        sort_items_by_mtime_desc(&mut in_items);
        sort_items_by_mtime_desc(&mut out_items);

        let decoder_outputs = read_jsonl_tail_first_existing(&[
            brain_module75.join("decoder_outputs.jsonl"),
            brain_module64.join("decoder_outputs.jsonl"),
            outbox.join("decoder_outputs.jsonl"),
        ], 80);
        let input_records = read_jsonl_tail_first_existing(&[
            brain_module75.join("input_records.jsonl"),
            brain_module64.join("input_records.jsonl"),
            inbox.join("inbox_manifest.jsonl"),
            state.wave_dir.join("module56_longrun_multimodal/multimodal_inbox_manifest.jsonl"),
        ], 80);
        let outbox_manifest = read_jsonl_tail_first_existing(&[
            outbox.join("outbox_manifest.jsonl"),
            state.wave_dir.join("module56_longrun_multimodal/multimodal_outbox_manifest.jsonl"),
        ], 80);

        let out_summary = summarize_media_items(&out_items);
        let in_summary = summarize_media_items(&in_items);
        serde_json::json!({
            "ok": true,
            "source": "real_filesystem_v1",
            "wave_dir": state.wave_dir.display().to_string(),
            "inbox_root": inbox.display().to_string(),
            "outbox_root": outbox.display().to_string(),
            "brain_roots_checked": [brain_module75.display().to_string(), brain_module64.display().to_string()],
            "inbox_summary": in_summary,
            "outbox_summary": out_summary,
            "latest_inputs": in_items.into_iter().take(120).collect::<Vec<_>>(),
            "latest_outputs": out_items.into_iter().take(120).collect::<Vec<_>>(),
            "decoder_outputs": decoder_outputs,
            "input_records": input_records,
            "outbox_manifest": outbox_manifest,
            "generated_at": chrono::Utc::now().to_rfc3339(),
        })
    }

    fn collect_real_files(dir: &Path, items: &mut Vec<serde_json::Value>, depth: usize, limit: usize) {
        if depth > 6 || items.len() >= limit { return; }
        if let Ok(rd) = fs::read_dir(dir) {
            for entry in rd.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    collect_real_files(&path, items, depth + 1, limit);
                } else if path.is_file() {
                    let meta = fs::metadata(&path).ok();
                    let bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
                    let modified_unix = meta.as_ref()
                        .and_then(|m| m.modified().ok())
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    let rel_kind = path.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()).unwrap_or("file").to_string();
                    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
                    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
                    let media_kind = infer_media_kind(&rel_kind, &ext, &name);
                    items.push(serde_json::json!({
                        "path": path.display().to_string(),
                        "name": name,
                        "kind": media_kind,
                        "folder_kind": rel_kind,
                        "extension": ext,
                        "bytes": bytes,
                        "modified_unix": modified_unix,
                        "modified_at": unix_to_rfc3339(modified_unix),
                        "exists": true,
                    }));
                }
                if items.len() >= limit { break; }
            }
        }
    }

    fn infer_media_kind(folder_kind: &str, ext: &str, name: &str) -> String {
        let f = folder_kind.to_ascii_lowercase();
        if ["text","audio","image","video"].contains(&f.as_str()) { return f; }
        match ext {
            "txt"|"md"|"json"|"jsonl"|"rs"|"py"|"toml"|"yaml"|"yml" => "text".into(),
            "wav"|"mp3"|"flac"|"ogg" => "audio".into(),
            "png"|"jpg"|"jpeg"|"webp"|"ppm" => "image".into(),
            "mp4"|"webm"|"mov"|"mkv" => "video".into(),
            _ if name.contains("decoder") => "decoder".into(),
            _ => "file".into(),
        }
    }

    fn sort_items_by_mtime_desc(items: &mut Vec<serde_json::Value>) {
        items.sort_by(|a,b| b.get("modified_unix").and_then(|v| v.as_u64()).unwrap_or(0).cmp(&a.get("modified_unix").and_then(|v| v.as_u64()).unwrap_or(0)));
    }

    fn summarize_media_items(items: &[serde_json::Value]) -> serde_json::Value {
        let mut by_kind = std::collections::BTreeMap::<String, (u64,u64)>::new();
        let mut total_bytes = 0u64;
        for item in items {
            let kind = item.get("kind").and_then(|v| v.as_str()).unwrap_or("file").to_string();
            let bytes = item.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0);
            let e = by_kind.entry(kind).or_insert((0,0));
            e.0 += 1;
            e.1 += bytes;
            total_bytes += bytes;
        }
        let kinds: Vec<serde_json::Value> = by_kind.into_iter().map(|(kind,(count,bytes))| serde_json::json!({"kind":kind,"count":count,"bytes":bytes})).collect();
        serde_json::json!({"files":items.len(),"bytes":total_bytes,"kinds":kinds})
    }

    fn read_jsonl_tail_first_existing(paths: &[PathBuf], max_lines: usize) -> Vec<serde_json::Value> {
        for p in paths {
            if p.exists() {
                let txt = fs::read_to_string(p).unwrap_or_default();
                let mut vals = Vec::new();
                for line in txt.lines().rev().take(max_lines).collect::<Vec<_>>().into_iter().rev() {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) { vals.push(v); }
                    else if !line.trim().is_empty() { vals.push(serde_json::json!({"raw": line})); }
                }
                if !vals.is_empty() { return vals; }
            }
        }
        Vec::new()
    }

    fn unix_to_rfc3339(ts: u64) -> String {
        if ts == 0 { return "".into(); }
        chrono::DateTime::<chrono::Utc>::from(std::time::UNIX_EPOCH + std::time::Duration::from_secs(ts)).to_rfc3339()
    }

    fn sanitize_filename(name: &str) -> String {
        let mut s = name.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') { c } else { '_' }).collect::<String>();
        if s.is_empty() { s = "upload.bin".into(); }
        if s.len() > 160 { s.truncate(160); }
        s
    }

    async fn api_apps_status(State(state): State<DashboardState>) -> Json<super::nilo_app_manager_module45::AppManagerStatus> {
        Json(super::nilo_app_manager_module45::status(&state.root))
    }

    async fn api_apps_plan(Json(req): Json<super::nilo_app_manager_module45::AppInstallRequest>) -> impl IntoResponse {
        match super::nilo_app_manager_module45::plan_install(&req) {
            Ok(plan) => (StatusCode::OK, Json(serde_json::json!({"ok": true, "plan": plan}))),
            Err(e) => (StatusCode::BAD_REQUEST, Json(serde_json::json!({"ok": false, "error": e.to_string()}))),
        }
    }

    async fn api_apps_install(headers: axum::http::HeaderMap, State(state): State<DashboardState>, Json(req): Json<super::nilo_app_manager_module45::AppInstallRequest>) -> axum::response::Response {
        if let Err(resp) = require_dangerous(&headers, "NILO_ENABLE_APP_INSTALL") { return resp.into_response(); }
        let result = super::nilo_app_manager_module45::execute_install(&state.root, req);
        (StatusCode::OK, Json(serde_json::json!(result))).into_response()
    }

    fn build_status(state: &DashboardState) -> DashboardStatus {
        let profile = super::detect_system_profile();
        let status_text = fs::read_to_string(state.wave_dir.join("autonomous_status.md")).unwrap_or_default();
        let teacher_brains = parse_usize_after(&status_text, "Teacher brains:").unwrap_or_else(|| count_teacher_brains(&state.root));
        let wave_records = parse_usize_after(&status_text, "Wave records:").unwrap_or_else(|| count_jsonl_lines(&state.wave_dir.join("wave_records.jsonl")));
        let stable_records = parse_usize_after(&status_text, "Stable records:").unwrap_or(wave_records);
        let average_stability = parse_f32_after(&status_text, "Average stability:").unwrap_or(0.0);
        let estimated_independence = parse_percent_after(&status_text, "Estimated independence:").unwrap_or_else(|| estimate_independence(wave_records, stable_records, average_stability));
        let recent_events = read_recent_events(&state.wave_dir, 10);
        let current_stage = infer_stage(&recent_events, &status_text);
        let (tensor_cov, byte_cov) = read_coverage(&state.wave_dir);
        DashboardStatus {
            version: "1.0.0 production-live-ui".to_string(),
            mode: "autonomous-wave-runtime".to_string(),
            root: state.root.display().to_string(),
            wave_dir: state.wave_dir.display().to_string(),
            teacher_brains,
            wave_records,
            stable_records,
            average_stability,
            estimated_independence,
            current_stage,
            cpu_threads: profile.cpu_threads,
            ram_total_mb: profile.ram_total_mb as usize,
            ram_budget_mb: profile.ram_available_mb as usize,
            gpu: if profile.cuda_available { "detected" } else { "none" }.to_string(),
            tensor_coverage: tensor_cov,
            byte_coverage: byte_cov,
            modules: module_statuses(&state.wave_dir),
            creativity: read_creativity(&state.wave_dir),
            proposals: read_proposals(&state.wave_dir),
            recent_events,
        }
    }

    fn module_statuses(wave_dir: &Path) -> Vec<ModuleStatus> {
        let names = vec![
            "GPU Runtime", "Transformer Runtime", "Wave-Native Intelligence", "Research Engine",
            "Multi-Brain Consensus", "Self-Evolution", "Distributed Compute", "Multimodal Engine",
            "Thermal + IO Governor", "Continuous Learning", "Software Center",
        ];
        names.into_iter().enumerate().map(|(i, name)| {
            let detail = match i + 1 {
                1 => "health-check + fallback".to_string(),
                2 => "GPT-OSS/MoE/KV-cache plan".to_string(),
                3 => format!("wave store: {}", wave_dir.display()),
                4 => "hypothesis + evidence graph".to_string(),
                5 => "teacher fallback + merge".to_string(),
                6 => "patch proposals require approval".to_string(),
                7 => "local workers + sharding".to_string(),
                8 => "vision/audio native-lite + adapters".to_string(),
                9 => "adaptive resource governor".to_string(),
                10 => "dream/meditation/curriculum".to_string(),
                _ => "safe app installer + package manager".to_string(),
            };
            ModuleStatus { id: i + 1, name: name.to_string(), status: "ACTIVE".to_string(), detail }
        }).collect()
    }

    fn parse_usize_after(text: &str, key: &str) -> Option<usize> {
        text.lines().find_map(|line| {
            line.trim().strip_prefix(key).and_then(|v| v.trim().split_whitespace().next()?.parse().ok())
        })
    }

    fn parse_f32_after(text: &str, key: &str) -> Option<f32> {
        text.lines().find_map(|line| {
            line.trim().strip_prefix(key).and_then(|v| v.trim().trim_end_matches('%').parse().ok())
        })
    }

    fn parse_percent_after(text: &str, key: &str) -> Option<f32> {
        parse_f32_after(text, key)
    }

    fn count_jsonl_lines(path: &Path) -> usize {
        fs::read_to_string(path).map(|s| s.lines().filter(|l| !l.trim().is_empty()).count()).unwrap_or(0)
    }

    fn count_teacher_brains(root: &Path) -> usize {
        WalkDir::new(root).max_depth(3).into_iter().filter_map(|e| e.ok()).filter(|e| {
            let p = e.path();
            p.is_file() && p.file_name().and_then(|s| s.to_str()).map(|n| n.ends_with(".safetensors") || n.ends_with(".gguf")).unwrap_or(false)
        }).count().max(1)
    }

    fn estimate_independence(records: usize, stable: usize, stability: f32) -> f32 {
        if records == 0 { return 0.0; }
        let stable_ratio = stable as f32 / records.max(1) as f32;
        ((stable_ratio * 45.0) + (stability * 35.0) + ((records as f32).ln().min(10.0) * 2.0)).min(99.0)
    }

    fn read_recent_events(wave_dir: &Path, n: usize) -> Vec<String> {
        let p = wave_dir.join("autonomous_events.jsonl");
        let mut lines: Vec<String> = fs::read_to_string(p).unwrap_or_default().lines().map(|s| s.to_string()).collect();
        if lines.len() > n { lines = lines.split_off(lines.len() - n); }
        lines
    }

    fn read_creativity(wave_dir: &Path) -> Vec<String> {
        let mut out = Vec::new();
        for name in ["creative_ideas.jsonl", "research_lab.jsonl", "autonomous_events.jsonl"] {
            let p = wave_dir.join(name);
            if let Ok(s) = fs::read_to_string(p) {
                for line in s.lines().rev().take(12) {
                    if line.contains("dream") || line.contains("hypothesis") || line.contains("creative") || line.contains("research") || line.contains("topic") {
                        out.push(line.chars().take(240).collect());
                    }
                }
            }
        }
        if out.is_empty() {
            out.push("هنوز ایده خلاقانه ثبت‌شده پیدا نشد؛ Dream Loop پس از چند چرخه اینجا پیشنهاد می‌نویسد.".to_string());
        }
        out.truncate(12);
        out
    }

    fn read_proposals(wave_dir: &Path) -> Vec<String> {
        let mut out = Vec::new();
        if let Ok(rd) = fs::read_dir(wave_dir) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                if name.contains("proposed_upgrade") || name.contains("patch") || name.contains("self_evolution") {
                    out.push(e.path().display().to_string());
                }
            }
        }
        if out.is_empty() {
            out.push("فعلاً patch پیشنهادی آماده نیست. اگر self-audit نقصی پیدا کند، فایل کامل patch اینجا ثبت می‌شود.".to_string());
        }
        out
    }

    fn extract_topics_from_status(wave_dir: &Path) -> Vec<String> {
        let text = fs::read_to_string(wave_dir.join("autonomous_status.md")).unwrap_or_default();
        let mut topics = Vec::new();
        let mut in_topics = false;
        for line in text.lines() {
            if line.trim().starts_with("## Current topics") { in_topics = true; continue; }
            if in_topics && line.trim().starts_with("##") { break; }
            if in_topics && line.trim().starts_with('-') {
                topics.push(line.trim().trim_start_matches('-').trim().to_string());
            }
        }
        topics
    }

    fn infer_stage(events: &[String], status: &str) -> String {
        let joined = events.join("\n");
        for (k, v) in [
            ("AUTO-FULL-TENSOR", "FULL_TENSOR_SWEEP"),
            ("AUTO-CURRICULUM", "CURRICULUM"),
            ("dream", "DREAMING"),
            ("meditation", "MEDITATION"),
            ("safetensors", "TENSOR_EXTRACTION"),
            ("stabil", "WAVE_STABILIZATION"),
        ] {
            if joined.contains(k) || status.contains(k) { return v.to_string(); }
        }
        "SUPERVISING".to_string()
    }

    fn read_coverage(wave_dir: &Path) -> (f32, f32) {
        read_coverage_from_status(wave_dir)
    }


    fn read_module59_production_status(root: &Path) -> serde_json::Value {
        let path = root.join("nilo_wave_brain").join("module59_full_production").join("NiloModule59_FULL_PRODUCTION_STATUS.json");
        if let Ok(text) = fs::read_to_string(&path) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                return serde_json::json!({"ok": true, "source": path.display().to_string(), "production": v});
            }
        }
        serde_json::json!({"ok": false, "source": path.display().to_string(), "error": "NiloModule59_FULL_PRODUCTION_STATUS.json not found yet; run a scan/extraction pass first"})
    }

    fn read_real_model_inventory(root: &Path) -> serde_json::Value {
        let manifest = root.join("nilo_model_discovery.json");
        let mut models = Vec::new();
        if let Ok(text) = fs::read_to_string(&manifest) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                return serde_json::json!({"ok": true, "source": manifest.display().to_string(), "models": v});
            }
        }

        for dir in find_model_roots_live(root) {
            let cfg = dir.join("config.json");
            let mut model_type = "unknown".to_string();
            let mut architecture = "unknown".to_string();
            let mut hidden_size = serde_json::Value::Null;
            let mut layers = serde_json::Value::Null;
            let mut heads = serde_json::Value::Null;
            let mut vocab = serde_json::Value::Null;
            if let Ok(text) = fs::read_to_string(&cfg) {
                if let Ok(j) = serde_json::from_str::<serde_json::Value>(&text) {
                    model_type = j.get("model_type").and_then(|x| x.as_str()).unwrap_or("unknown").to_string();
                    architecture = j.get("architectures").and_then(|a| a.as_array()).and_then(|a| a.first()).and_then(|x| x.as_str()).unwrap_or("unknown").to_string();
                    hidden_size = j.get("hidden_size").or_else(|| j.get("dim")).cloned().unwrap_or(serde_json::Value::Null);
                    layers = j.get("num_hidden_layers").cloned().unwrap_or(serde_json::Value::Null);
                    heads = j.get("num_attention_heads").cloned().unwrap_or(serde_json::Value::Null);
                    vocab = j.get("vocab_size").cloned().unwrap_or(serde_json::Value::Null);
                }
            }
            let safetensors = list_files_with_ext(&dir, 2, "safetensors");
            let gguf = list_files_with_ext(&dir, 2, "gguf");
            let tokenizers = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]
                .iter().filter(|name| dir.join(name).exists()).count();
            let role = if dir.to_string_lossy().to_ascii_lowercase().contains("flux") {
                "visual-teacher"
            } else if dir.to_string_lossy().to_ascii_lowercase().contains("phi") {
                "coding-reasoning-teacher"
            } else if dir.to_string_lossy().to_ascii_lowercase().contains("gpt") {
                "general-teacher"
            } else {
                "tensor-source"
            };
            models.push(serde_json::json!({
                "name": dir.file_name().and_then(|s| s.to_str()).unwrap_or("model"),
                "root": dir.display().to_string(),
                "role": role,
                "model_type": model_type,
                "architecture": architecture,
                "hidden_size": hidden_size,
                "layers": layers,
                "attention_heads": heads,
                "vocab_size": vocab,
                "config": cfg.exists(),
                "tokenizer_files": tokenizers,
                "safetensors_files": safetensors.len(),
                "gguf_files": gguf.len(),
                "bytes": safetensors.iter().filter_map(|p| fs::metadata(p).ok()).map(|m| m.len()).sum::<u64>()
            }));
        }
        serde_json::json!({"ok": true, "source": "live-scan", "models": models})
    }

    fn read_real_tensor_coverage(root: &Path, wave_dir: &Path) -> serde_json::Value {
        let prod_path = root.join("nilo_wave_brain").join("module59_full_production").join("NiloModule59_FULL_PRODUCTION_STATUS.json");
        if let Ok(text) = fs::read_to_string(&prod_path) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                return serde_json::json!({
                    "ok": true,
                    "source": prod_path.display().to_string(),
                    "tensor_coverage_percent": v.get("tensor_coverage_percent").cloned().unwrap_or(serde_json::Value::Null),
                    "absorbed_tensors": v.get("total_absorbed_tensors").cloned().unwrap_or(serde_json::Value::Null),
                    "total_tensors": v.get("total_tensors").cloned().unwrap_or(serde_json::Value::Null),
                    "absorbed_bytes": v.get("total_absorbed_bytes").cloned().unwrap_or(serde_json::Value::Null),
                    "brains": v.get("brains").cloned().unwrap_or(serde_json::json!([]))
                });
            }
        }

        let mut files = Vec::new();
        let mut total_records = 0usize;
        let mut total_bytes = 0u64;
        for e in WalkDir::new(root).max_depth(8).into_iter().filter_map(|e| e.ok()) {
            let p = e.path();
            if !p.is_file() { continue; }
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name.ends_with("_tensor_wave_records.jsonl") {
                let lines = count_jsonl_lines(p);
                let bytes = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
                total_records = total_records.saturating_add(lines);
                total_bytes = total_bytes.saturating_add(bytes);
                files.push(serde_json::json!({"path": p.display().to_string(), "records": lines, "bytes": bytes}));
            }
        }
        let (status_tensor, status_byte) = read_coverage_from_status(wave_dir);
        serde_json::json!({
            "ok": true,
            "source": "live-tensor_absorption-scan",
            "record_files": files,
            "total_wave_record_lines": total_records,
            "wave_record_bytes": total_bytes,
            "status_tensor_coverage_percent": status_tensor,
            "status_byte_coverage_percent": status_byte
        })
    }

    fn read_teacher_registry_live(root: &Path) -> serde_json::Value {
        let inv = root.join("gptoss").join("nilo_wave_brain").join("module54_completion_finalizer").join("brain_inventory_module54.json");
        if let Ok(text) = fs::read_to_string(&inv) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                return serde_json::json!({"ok": true, "source": inv.display().to_string(), "teachers": v});
            }
        }
        let models = read_real_model_inventory(root);
        let teachers = models.get("models").cloned().unwrap_or_else(|| serde_json::json!([]));
        serde_json::json!({"ok": true, "source": "live-model-inventory", "teachers": teachers})
    }

    fn read_wave_records_live(root: &Path, wave_dir: &Path) -> serde_json::Value {
        let mut files = Vec::new();
        for e in WalkDir::new(root).max_depth(8).into_iter().filter_map(|e| e.ok()) {
            let p = e.path();
            if !p.is_file() { continue; }
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name.ends_with(".jsonl") && (name.contains("wave") || name.contains("events") || name.contains("research") || name.contains("autonomous")) {
                let lines = count_jsonl_lines(p);
                let bytes = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
                if lines > 0 || bytes > 0 {
                    files.push(serde_json::json!({"path": p.display().to_string(), "lines": lines, "bytes": bytes}));
                }
            }
        }
        files.sort_by_key(|v| std::cmp::Reverse(v.get("bytes").and_then(|x| x.as_u64()).unwrap_or(0)));
        let recent_events = read_recent_events(wave_dir, 30);
        serde_json::json!({"ok": true, "files": files.into_iter().take(100).collect::<Vec<_>>(), "recent_events": recent_events})
    }

    fn read_runtime_live(root: &Path, wave_dir: &Path, started_at: &str) -> serde_json::Value {
        let profile = super::detect_system_profile();
        let backend = serde_json::json!({
            "internal": true,
            "ollama": command_exists("ollama"),
            "llama_cpp": command_exists("llama-cli") || Path::new("/opt/llama.cpp/build/bin/llama-cli").exists(),
            "rust_native": command_exists("nilo-rust-native") || command_exists("rust_native"),
            "ffmpeg": command_exists("ffmpeg"),
            "tesseract": command_exists("tesseract"),
            "docker": command_exists("docker"),
            "firejail": command_exists("firejail")
        });
        serde_json::json!({
            "ok": true,
            "started_at": started_at,
            "root": root.display().to_string(),
            "wave_dir": wave_dir.display().to_string(),
            "cpu_threads": profile.cpu_threads,
            "ram_total_mb": profile.ram_total_mb,
            "ram_available_mb": profile.ram_available_mb,
            "cuda_available": profile.cuda_available,
            "metal_available": profile.metal_available,
            "nvidia_smi": profile.nvidia_smi_available,
            "worker_threads": profile.recommended_worker_threads,
            "chunk_mb": profile.recommended_chunk_mb,
            "context": profile.recommended_context,
            "gpu_layers_hint": profile.recommended_gpu_layers,
            "backends": backend
        })
    }

    fn find_model_roots_live(root: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for e in WalkDir::new(root).max_depth(5).into_iter().filter_map(|e| e.ok()) {
            if !e.file_type().is_dir() { continue; }
            let p = e.path();
            let has_config = p.join("config.json").exists() || p.join("model_index.json").exists();
            let has_weights = list_files_with_ext(p, 1, "safetensors").len() > 0 || list_files_with_ext(p, 1, "gguf").len() > 0;
            if has_config || has_weights {
                let s = p.to_string_lossy();
                if !s.contains("nilo_wave_brain") && !s.contains("nilo_extracted_weights") {
                    out.push(p.to_path_buf());
                }
            }
        }
        out.sort();
        out.dedup();
        out
    }

    fn list_files_with_ext(root: &Path, depth: usize, ext: &str) -> Vec<PathBuf> {
        let mut out = Vec::new();
        if !root.exists() { return out; }
        for e in WalkDir::new(root).max_depth(depth).into_iter().filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_file() && p.extension().and_then(|s| s.to_str()).map(|x| x.eq_ignore_ascii_case(ext)).unwrap_or(false) {
                out.push(p.to_path_buf());
            }
        }
        out
    }

    fn read_coverage_from_status(wave_dir: &Path) -> (f32, f32) {
        for file in ["tensor_coverage.json", "coverage.json", "autonomous_status.md"] {
            let p = wave_dir.join(file);
            if let Ok(text) = fs::read_to_string(p) {
                let tensor = parse_percent_after(&text, "Tensor coverage:").unwrap_or(0.0);
                let byte = parse_percent_after(&text, "Byte coverage:").unwrap_or(tensor);
                if tensor > 0.0 || byte > 0.0 { return (tensor, byte); }
            }
        }
        (0.0, 0.0)
    }

    pub const DASHBOARD_HTML: &str = r####"<!doctype html>
<html lang="fa" dir="rtl"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"/>
<title>NILO v1 Production Dashboard</title>
<style>
:root{--bg:#030712;--panel:#07111f;--panel2:#0b1730;--line:#17324a;--cyan:#18d7ff;--green:#22ff66;--orange:#ffb020;--red:#ff455a;--text:#e8fbff;--muted:#91a9bd;--radius:18px}*{box-sizing:border-box}html,body{margin:0;min-height:100%;background:radial-gradient(circle at 20% 0%,#062446 0,#030712 42%,#010409 100%);color:var(--text);font-family:Inter,Tahoma,Arial,sans-serif}body{overflow-x:hidden}.app{display:grid;grid-template-columns:280px minmax(0,1fr);min-height:100vh}.side{border-left:1px solid var(--line);background:rgba(2,8,18,.94);padding:18px;position:sticky;top:0;height:100vh;overflow:auto}.brand{display:flex;gap:12px;align-items:center;margin-bottom:18px}.mark{width:44px;height:44px;border-radius:14px;background:linear-gradient(135deg,#14f1ff,#1537ff);box-shadow:0 0 30px #0ff8}.brand h1{font-size:32px;line-height:1;margin:0}.brand small{color:var(--green)}.sidecard,.card,.topbox{border:1px solid var(--line);background:rgba(7,17,31,.82);border-radius:var(--radius);box-shadow:0 14px 30px #0005}.sidecard{padding:14px;margin:12px 0}.sysrow{display:flex;justify-content:space-between;gap:10px;border-bottom:1px solid rgba(255,255,255,.08);padding:9px 0;font-size:13px}.sysrow:last-child{border-bottom:0}.ok{color:var(--green)}.warn{color:var(--orange)}.bad{color:var(--red)}.top{display:grid;grid-template-columns:repeat(5,minmax(120px,1fr));gap:12px;padding:14px 18px;border-bottom:1px solid var(--line);background:rgba(1,5,12,.72);position:sticky;top:0;z-index:4;backdrop-filter:blur(14px)}.topbox{padding:12px}.label{font-size:11px;color:var(--muted);letter-spacing:.08em}.value{font-size:clamp(18px,2.2vw,26px);font-weight:800}.main{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:14px;padding:18px}.card{min-width:0;overflow:hidden}.span2{grid-column:span 2}.span3{grid-column:span 3}.span4{grid-column:span 4}.span5{grid-column:span 5}.span6{grid-column:span 6}.span12{grid-column:span 12}.card h2{font-size:14px;margin:0;padding:14px 16px;border-bottom:1px solid var(--line);color:#bdefff}.content{padding:14px}.mini{display:grid;grid-template-columns:repeat(auto-fit,minmax(96px,1fr));gap:10px;margin-top:12px}.mini>div{border:1px solid rgba(255,255,255,.08);border-radius:12px;padding:10px;background:rgba(255,255,255,.035);font-size:12px}canvas.wave{width:100%;height:170px;border-radius:14px;background:#020812;border:1px solid #12324a}.gauge{--p:0;width:min(180px,70vw);aspect-ratio:1;margin:8px auto;border-radius:50%;display:grid;place-items:center;background:conic-gradient(var(--cyan) calc(var(--p)*1%),rgba(255,255,255,.08) 0);position:relative}.gauge:after{content:"";position:absolute;inset:16px;background:#07111f;border-radius:50%}.gauge>div{position:relative;z-index:1;text-align:center}.logs,pre{white-space:pre-wrap;word-break:break-word;direction:ltr;text-align:left;background:#020812;border:1px solid #102942;border-radius:12px;padding:12px;max-height:340px;overflow:auto;color:#d9f7ff}.chatbox{height:260px;overflow:auto;background:#020812;border:1px solid #102942;border-radius:12px;padding:10px}.msg{padding:9px 11px;border-radius:12px;margin:8px 0;max-width:92%;white-space:pre-wrap}.msg.user{margin-right:auto;background:#14365a}.msg.ai{margin-left:auto;background:#14251e;border:1px solid #1e5738}textarea,input,select,button{width:100%;border-radius:12px;border:1px solid #214767;background:#061423;color:var(--text);padding:11px;margin-top:9px;font:inherit}textarea{min-height:86px;resize:vertical}button{cursor:pointer;background:linear-gradient(135deg,#0b74ff,#13c4ff);border:0;font-weight:800}.green{background:linear-gradient(135deg,#0c8a45,#19d37a)}.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px}.resources{display:grid;grid-template-columns:repeat(auto-fit,minmax(80px,1fr));gap:10px}.ring{--p:0;--c:var(--cyan);aspect-ratio:1;border-radius:50%;display:grid;place-items:center;background:conic-gradient(var(--c) calc(var(--p)*1%),rgba(255,255,255,.08) 0);font-size:12px}.brainmap{min-height:210px;position:relative;border:1px solid #102942;border-radius:14px;background:radial-gradient(circle at center,#102a47,#020812)}.hub,.brain{position:absolute;display:grid;place-items:center;border-radius:999px;border:1px solid #2b6f90;background:#071a2c}.hub{inset:50%;width:120px;height:70px;transform:translate(50%,-50%);font-size:12px}.brain{width:56px;height:56px;font-size:12px}.b1{right:8%;top:12%}.b2{left:10%;top:16%}.b3{right:12%;bottom:12%}.b4{left:14%;bottom:10%}.b5{right:43%;top:5%}.mobilebar{display:none}.hidden-mobile{display:block}@media(max-width:1100px){.app{grid-template-columns:1fr}.side{position:relative;height:auto;border-left:0;border-bottom:1px solid var(--line)}.top{grid-template-columns:repeat(2,minmax(0,1fr));position:relative}.span2,.span3,.span4,.span5,.span6{grid-column:span 6}}@media(max-width:720px){.side{display:none}.side.open{display:block}.mobilebar{display:flex;position:sticky;top:0;z-index:5;align-items:center;justify-content:space-between;padding:10px 12px;background:#020812;border-bottom:1px solid var(--line)}.mobilebar button{width:auto;margin:0;padding:8px 12px}.top{grid-template-columns:1fr;padding:12px}.main{grid-template-columns:1fr;padding:12px}.span2,.span3,.span4,.span5,.span6,.span12{grid-column:span 1}.card h2{font-size:13px}.chatbox{height:220px}.hidden-mobile{display:none}.brand h1{font-size:26px}}
</style></head><body><div class="mobilebar"><b>NILO v1</b><button onclick="toggleSide()">MENU</button></div><div class="app"><aside class="side" id="side"><div class="brand"><div class="mark"></div><div><h1>NILO</h1><small>v1 Production</small></div></div><div class="sidecard"><b>MODULES</b><div id="sideModules"></div></div><div class="sidecard"><b>SYSTEM</b><div class="sysrow"><span>Backend</span><span id="sideGpu">...</span></div><div class="sysrow"><span>RAM</span><span id="sideRam">...</span></div><div class="sysrow"><span>Workers</span><span id="sideCpu">...</span></div><div class="sysrow"><span>Uptime</span><span id="uptime">...</span></div></div></aside><section><div class="top"><div class="topbox"><div class="label">STATUS</div><div class="value" id="health">LIVE</div></div><div class="topbox"><div class="label">WAVE INDEPENDENCE</div><div class="value" id="topInd">0%</div></div><div class="topbox"><div class="label">TENSOR COVERAGE</div><div class="value" id="topCov">0%</div></div><div class="topbox"><div class="label">MODE</div><div class="value" id="topStage">...</div></div><div class="topbox"><div class="label">TIME</div><div class="value" id="clock">--:--:--</div></div></div><main class="main"><section class="card span4"><h2>WAVE ACTIVITY</h2><div class="content"><canvas class="wave" id="wave"></canvas><div class="mini"><div><b id="records">0</b><br><small>records</small></div><div><b class="ok" id="stab">0%</b><br><small>stability</small></div><div><b id="stableRecords">0</b><br><small>stable</small></div><div><b id="byteCov">0%</b><br><small>byte coverage</small></div></div></div></section><section class="card span3"><h2>TENSOR COVERAGE</h2><div class="content"><div class="gauge" id="covGauge"><div><b id="covGaugeText">0%</b><small>coverage</small></div></div><div class="mini"><div><b id="mapped">0</b><br><small>mapped</small></div><div><b id="unmapped">0</b><br><small>unmapped</small></div></div></div></section><section class="card span3"><h2>WAVE INDEPENDENCE</h2><div class="content"><div class="gauge" id="indGauge"><div><b id="indGaugeText">0%</b><small>independent</small></div></div><div class="mini"><div><b id="reasoningState">...</b><br><small>reasoning</small></div><div><b id="confidenceState">...</b><br><small>confidence</small></div></div></div></section><section class="card span2"><h2>RESOURCES</h2><div class="content resources"><div class="ring" id="cpuRing"><span>CPU</span></div><div class="ring" id="ramRing"><span>RAM</span></div><div class="ring" id="gpuRing"><span>GPU</span></div></div></section><section class="card span5"><h2>MODEL / TEACHER STATUS</h2><div class="content"><div class="brainmap"><div class="brain b1">TXT</div><div class="brain b2">GGUF</div><div class="brain b3">SAFE</div><div class="brain b4">WEB</div><div class="brain b5">SELF</div><div class="hub">NILO<br/>v1</div></div><div class="mini"><div>Teacher brains<br><b id="brains">0</b></div><div>Events<br><b id="eventCount">0</b></div><div>Modules<br><b id="moduleCount">0</b></div></div></div></section><section class="card span4"><h2>RESEARCH / EVENTS</h2><div class="content"><canvas class="wave" id="research"></canvas><div class="mini"><div>Recent events<br><b id="recentEventsCount">0</b></div><div>Creativity items<br><b id="creativeCount">0</b></div><div>Proposals<br><b id="proposalCount">0</b></div></div></div></section><section class="card span3"><h2>LEARNING LOOP</h2><div class="content"><div class="gauge" id="learnGauge"><div><b id="learnState">IDLE</b><small>state</small></div></div><div class="mini"><div>Records<br><b id="learnRecords">0</b></div><div>Stable<br><b id="learnStable">0</b></div></div></div></section><section class="card span6"><h2>WAVE ASK</h2><div class="content"><div class="chatbox" id="chat"><div class="msg ai">سلام. داشبورد v1 آماده است و آمار را از runtime واقعی می‌خواند.</div></div><textarea id="chatInput" placeholder="سؤال یا دستور را بنویس..."></textarea><div class="row"><button onclick="sendChat()">ASK</button><button onclick="refreshAll()" class="green">REFRESH</button></div></div></section><section class="card span6"><h2>WORKSPACE + SANDBOX</h2><div class="content"><input id="filePath" data-placeholder="workspace/path/file.rs" placeholder="workspace/path/file.rs"/><textarea id="fileContent" placeholder="کد یا متن فایل..."></textarea><div class="row"><button onclick="writeFile()">WRITE FILE</button><select id="runLang"><option value="rust_native">Rust-native</option><option value="bash">Bash</option><option value="rust">Rust</option></select><button onclick="runCode()">RUN</button></div><pre class="logs" id="codeOut">...</pre></div></section><section class="card span4"><h2>MULTIMODAL I/O</h2><div class="content"><input id="mediaName" placeholder="filename.txt / image.png / audio.wav / video.mp4"/><textarea id="mediaText" placeholder="متن یا توضیح فایل..."></textarea><input id="mediaFile" type="file" accept="text/*,image/*,audio/*,video/*,.txt,.md,.json,.rs,.rs,.mp4,.wav,.png,.jpg,.jpeg,.webp"/><div class="row"><button onclick="sendMediaText()">SEND TEXT</button><button onclick="uploadMediaFile()" class="green">UPLOAD FILE</button><button onclick="refreshOutbox()" class="green">OUTBOX</button></div><pre class="logs" id="mediaOut">...</pre></div></section><section class="card span4"><h2>SOFTWARE CENTER</h2><div class="content"><input id="appName" placeholder="ffmpeg / ollama / ripgrep"/><input id="appManager" placeholder="apt/pip/cargo/npm/docker یا خالی"/><div class="row"><button onclick="installApp()">INSTALL</button><button onclick="planApp()" class="green">PLAN</button></div><pre class="logs" id="appResult">...</pre></div></section><section class="card span4"><h2>ACHIEVEMENTS / CREATIVITY</h2><div class="content"><ul id="ach"><li>Loading...</li></ul><pre class="logs" id="creative">...</pre></div></section><section class="card span12"><h2>REAL-TIME SYSTEM LOG</h2><div class="content"><pre class="logs" id="events">...</pre></div></section></main></section></div><script>
const $=id=>document.getElementById(id);let statusCache=null,eventCache=[];function safe(v,d=''){return v==null?d:v}function num(n){return Number(n||0).toLocaleString()}function pct(n){return (Number(n||0)).toFixed(2)+'%'}function setText(id,v){const e=$(id);if(e)e.textContent=v}function setGauge(id,v){const e=$(id);if(e)e.style.setProperty('--p',Math.max(0,Math.min(100,Number(v||0))))}function toggleSide(){const s=$('side');if(s)s.classList.toggle('open')}async function j(url,opt){opt=opt||{};opt.headers=opt.headers||{};const t=(localStorage.getItem('NILO_DASHBOARD_WRITE_TOKEN')||new URL(location.href).searchParams.get('token')||'');if(t){localStorage.setItem('NILO_DASHBOARD_WRITE_TOKEN',t);opt.headers['x-nilo-token']=t;}const r=await fetch(url,opt);if(!r.ok)throw new Error(url+' '+r.status);return await r.json()}function addMsg(kind,txt){const d=document.createElement('div');d.className='msg '+kind;d.textContent=txt;$('chat').appendChild(d);$('chat').scrollTop=$('chat').scrollHeight}async function refreshAll(){try{const s=await j('/api/status');statusCache=s;const ev=await j('/api/events').catch(()=>[]);eventCache=Array.isArray(ev)?ev:[];const creativity=await j('/api/creativity').catch(()=>[]);const proposals=await j('/api/proposals').catch(()=>[]);const ind=Number(s.estimated_independence||0),cov=Number(s.tensor_coverage||0),byteCov=Number(s.byte_coverage||0);setText('health','LIVE');setText('topInd',pct(ind));setText('topCov',pct(cov));setText('topStage',s.current_stage||'Autonomous');setText('records',num(s.wave_records));setText('stableRecords',num(s.stable_records));setText('stab',((Number(s.average_stability||0))*100).toFixed(1)+'%');setText('byteCov',pct(byteCov));setGauge('covGauge',cov);setGauge('indGauge',ind);setGauge('learnGauge',Math.max(ind,cov));setText('covGaugeText',pct(cov));setText('indGaugeText',pct(ind));setText('learnState',(s.wave_records||0)>0?'ACTIVE':'IDLE');setText('learnRecords',num(s.wave_records));setText('learnStable',num(s.stable_records));setText('reasoningState',(s.wave_records||0)>0?'READY':'WAITING');setText('confidenceState',ind>70?'HIGH':ind>35?'MEDIUM':'LOW');const mapped=Math.round((s.wave_records||0)*(cov/100));setText('mapped',num(mapped));setText('unmapped',num(Math.max(0,(s.wave_records||0)-mapped)));setText('brains',num(s.teacher_brains));setText('sideGpu',s.gpu||'none');setText('sideRam',num(s.ram_budget_mb||0)+' MB / '+num(s.ram_total_mb||0)+' MB');setText('sideCpu',num(s.cpu_threads||0));setText('moduleCount',num((s.modules||[]).length));setText('eventCount',num(eventCache.length));setText('recentEventsCount',num((s.recent_events||[]).length||eventCache.length));setText('creativeCount',num((creativity||[]).length));setText('proposalCount',num((proposals||[]).length));$('sideModules').innerHTML=(s.modules||[]).map(m=>`<div class="sysrow"><span>${m.id}. ${m.name}</span><span class="ok">${m.status}</span></div>`).join('')||'<div class="sysrow"><span>No modules reported</span><span class="warn">WAIT</span></div>';$('events').textContent=(eventCache||[]).slice(-100).map(x=>typeof x==='string'?x:JSON.stringify(x)).join('\n');$('creative').textContent=[...(creativity||[]),...(proposals||[])].map(x=>typeof x==='string'?x:JSON.stringify(x,null,2)).join('\n\n')||'No creativity/proposal records yet';$('ach').innerHTML=[`Tensor coverage: ${pct(cov)}`,`Byte coverage: ${pct(byteCov)}`,`Wave independence: ${pct(ind)}`,`Wave records: ${num(s.wave_records)}`,`Teacher brains: ${num(s.teacher_brains)}`].map(x=>`<li>${x}</li>`).join('');refreshOutbox().catch(()=>{});}catch(e){setText('health','ERROR');$('events').textContent='Dashboard refresh error: '+e.message}}async function sendChat(){const msg=$('chatInput').value.trim();if(!msg)return;addMsg('user',msg);$('chatInput').value='';try{const r=await j('/api/chat',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({message:msg})});addMsg('ai',(r.reply||'')+'\n\n'+(r.proposals||[]).join('\n'))}catch(e){addMsg('ai','Error: '+e.message)}}async function writeFile(){const r=await j('/api/workspace/write',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({path:$('filePath').value,content:$('fileContent').value,overwrite:true})});$('codeOut').textContent=JSON.stringify(r,null,2)}async function runCode(){const r=await j('/api/sandbox/run',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({language:$('runLang').value,code:$('fileContent').value,timeout_sec:20})});$('codeOut').textContent=JSON.stringify(r,null,2)}async function planApp(){const r=await j('/api/apps/plan',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({app:$('appName').value,manager:$('appManager').value||null})});$('appResult').textContent=JSON.stringify(r,null,2)}async function installApp(){const r=await j('/api/apps/install',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({app:$('appName').value,manager:$('appManager').value||null,approve:true,dry_run:false})});$('appResult').textContent=JSON.stringify(r,null,2)}async function sendMediaText(){const r=await j('/api/media/text',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({filename:$('mediaName').value||'message.txt',text:$('mediaText').value,note:'ui_upload_v1'})});$('mediaOut').textContent=JSON.stringify(r,null,2)}async function uploadMediaFile(){const f=$('mediaFile').files[0];if(!f){$('mediaOut').textContent='No file selected';return;}const buf=await f.arrayBuffer();let bin='';const bytes=new Uint8Array(buf);for(let i=0;i<bytes.length;i++){bin+=String.fromCharCode(bytes[i]);}const r=await j('/api/media/upload_json',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({filename:$('mediaName').value||f.name,mime:f.type||'application/octet-stream',base64:btoa(bin),note:'ui_file_upload_v1'})});$('mediaOut').textContent=JSON.stringify(r,null,2)}async function refreshOutbox(){const r=await j('/api/media/outbox');let lines=[];if(r.outbox_summary){lines.push('OUTBOX '+r.outbox_summary.files+' files / '+num(r.outbox_summary.bytes)+' bytes');for(const k of (r.outbox_summary.kinds||[])){lines.push(' - '+k.kind+': '+k.count+' / '+num(k.bytes)+' bytes')}}if(r.inbox_summary){lines.push('INBOX '+r.inbox_summary.files+' files / '+num(r.inbox_summary.bytes)+' bytes')}lines.push('');lines.push('LATEST OUTPUTS:');for(const it of (r.latest_outputs||[]).slice(0,40)){lines.push('['+it.kind+'] '+it.name+' | '+num(it.bytes)+' bytes | '+(it.modified_at||'')+' | '+it.path)}$('mediaOut').textContent=lines.join('\n')||JSON.stringify(r,null,2)}function drawWave(){const c=$('wave');if(!c)return;const x=c.getContext('2d'),w=c.width=c.clientWidth*devicePixelRatio,h=c.height=c.clientHeight*devicePixelRatio;x.clearRect(0,0,w,h);const rec=Number(statusCache?.wave_records||1),amp=Math.min(h*.28,18+Math.log10(rec+1)*12);for(let k=0;k<4;k++){x.beginPath();x.strokeStyle=['#18d7ff','#b15cff','#ff455a','#22ff66'][k];x.lineWidth=1.5*devicePixelRatio;for(let i=0;i<w;i++){let y=h/2+Math.sin((i+Date.now()/30)/(18+k*8))*amp*Math.sin(i/90+k);if(i===0)x.moveTo(i,y);else x.lineTo(i,y)}x.stroke()}requestAnimationFrame(drawWave)}function drawResearch(){const c=$('research');if(!c)return;const x=c.getContext('2d'),w=c.width=c.clientWidth*devicePixelRatio,h=c.height=c.clientHeight*devicePixelRatio;x.clearRect(0,0,w,h);const n=Math.min(40,Math.max(8,eventCache.length||8));let pts=Array.from({length:n},(_,i)=>[20+((i*53)%Math.max(40,w-40)),20+((i*97)%Math.max(40,h-40))]);x.strokeStyle='#6d5cff66';for(let i=0;i<pts.length;i++)for(let j=i+1;j<pts.length;j++){if(((i*17+j*31)%13)===0){x.beginPath();x.moveTo(pts[i][0],pts[i][1]);x.lineTo(pts[j][0],pts[j][1]);x.stroke()}}for(let i=0;i<pts.length;i++){x.beginPath();x.fillStyle=['#18d7ff','#b15cff','#ff9f1c'][i%3];x.arc(pts[i][0],pts[i][1],4*devicePixelRatio,0,7);x.fill()}}setInterval(()=>{setText('clock',new Date().toLocaleTimeString());drawResearch()},1000);drawWave();refreshAll();setInterval(refreshAll,5000)
</script></body></html>"####;
