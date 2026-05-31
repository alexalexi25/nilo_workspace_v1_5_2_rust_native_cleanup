pub mod nilo_module67_sleep_meditation_lab_sandbox {
    use std::collections::HashSet;
    use std::env;
    use std::fs::{self, OpenOptions};
    use std::io::{self, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::thread;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    #[derive(Clone, Debug)]
    struct Config {
        model_root: PathBuf,
        brain_root: PathBuf,
        forever: bool,
        sleep_secs: u64,
        confidence_threshold: f32,
        sandbox_allow_exec: bool,
        sandbox_timeout_secs: u64,
        max_ideas_per_cycle: usize,
        max_teacher_models: usize,
    }

    #[derive(Clone, Debug)]
    struct LabIdea {
        id: String,
        origin: String,
        phase: String,
        claim: String,
        scientific_basis: String,
        uncertainty: String,
    }

    pub fn spawn_if_enabled(model_root: PathBuf) {
        if !env_bool("NILO_V1_FULL_PRODUCTION") && !env_bool("NILO_V1_LAB_SANDBOX") && !env_bool("NILO_LABORATORY") && !env_bool("NILO_MEDITATION") {
            return;
        }
        let _ = thread::Builder::new()
            .name("nilo-module67-sleep-meditation-lab-sandbox".to_string())
            .spawn(move || {
                if let Err(e) = run(model_root) {
                    eprintln!("NILO_V1_ERROR: {}", e);
                }
            });
    }

    fn run(model_root: PathBuf) -> io::Result<()> {
        let cfg = load_config(model_root);
        fs::create_dir_all(&cfg.brain_root)?;
        fs::create_dir_all(cfg.brain_root.join("laboratory"))?;
        fs::create_dir_all(cfg.brain_root.join("sandbox"))?;
        fs::create_dir_all(cfg.brain_root.join("sleep"))?;
        fs::create_dir_all(cfg.brain_root.join("meditation"))?;
        write_current(&cfg, "BOOT", "module68 production laboratory/sandbox started", None)?;
        append_event(&cfg, "module68_started", "module68 Sleep/Meditation/Laboratory/Production-Sandbox loop online")?;

        loop {
            if let Err(e) = run_cycle(&cfg) {
                append_event(&cfg, "module68_cycle_error", &e.to_string())?;
                write_current(&cfg, "ERROR", &e.to_string(), None)?;
            }
            if !cfg.forever { break; }
            write_current(&cfg, "SLEEP_WAIT", &format!("waiting {} seconds", cfg.sleep_secs), None)?;
            thread::sleep(Duration::from_secs(cfg.sleep_secs));
        }
        Ok(())
    }

    fn run_cycle(cfg: &Config) -> io::Result<()> {
        let snapshot_before = checkpoint(cfg, "before")?;
        write_current(cfg, "SLEEP", "consolidating memory and extracting dream ideas", Some(&snapshot_before))?;
        let dream_ideas = sleep_engine(cfg)?;

        write_current(cfg, "MEDITATION", "refining dream ideas into research hypotheses", None)?;
        let hypotheses = meditation_engine(cfg, dream_ideas)?;

        write_current(cfg, "LABORATORY", "validating hypotheses against scientific basis and teachers", None)?;
        let validated = laboratory_engine(cfg, hypotheses)?;

        for idea in validated {
            encode_validated_idea_as_wave(cfg, &idea)?;
        }

        let snapshot_after = checkpoint(cfg, "after")?;
        write_current(cfg, "CYCLE_COMPLETE", "validated ideas encoded; snapshots updated", Some(&snapshot_after))?;
        append_event(cfg, "module68_cycle_complete", "sleep meditation laboratory cycle complete")?;
        Ok(())
    }

    fn sleep_engine(cfg: &Config) -> io::Result<Vec<LabIdea>> {
        let mut source = String::new();
        source.push_str(&tail_file(&cfg.brain_root.join("dialogue.jsonl"), 40));
        source.push_str(&tail_file(&cfg.brain_root.join("events.jsonl"), 40));
        source.push_str(&tail_file(&cfg.brain_root.join("knowledge.jsonl"), 40));
        source.push_str(&tail_file(&cfg.model_root.join("nilo_wave_brain/wave_records.jsonl"), 40));
        if source.trim().is_empty() {
            source = "No prior memory available. Generate foundational hypotheses for building stable wave memory from teacher models.".to_string();
        }
        let prompt = format!(
            "You are Nilo's SLEEP engine. Consolidate the following memory fragments. Produce ONLY JSON lines. Each line must have claim, scientific_basis, uncertainty. Find non-trivial ideas, contradictions, missing experiments, or compression opportunities.\nMEMORY:\n{}",
            truncate(&source, 12000)
        );
        let response = ask_first_available_teacher(&prompt, cfg.max_teacher_models).unwrap_or_else(|| fallback_sleep_ideas(&source));
        let mut ideas = parse_ideas(&response, "sleep", "dream");
        if ideas.is_empty() { ideas = parse_ideas(&fallback_sleep_ideas(&source), "sleep", "dream"); }
        ideas.truncate(cfg.max_ideas_per_cycle);
        for idea in &ideas { append_jsonl(&cfg.brain_root.join("sleep/dream_ideas.jsonl"), &idea_json(idea, 0.0, "pending"))?; }
        append_event(cfg, "sleep_ideas", &format!("{} dream ideas produced", ideas.len()))?;
        Ok(ideas)
    }

    fn meditation_engine(cfg: &Config, ideas: Vec<LabIdea>) -> io::Result<Vec<LabIdea>> {
        let mut refined = Vec::new();
        for idea in ideas {
            let prompt = format!(
                "You are Nilo's MEDITATION engine. Refine this dream idea into a testable hypothesis. Return ONLY JSON with claim, scientific_basis, uncertainty. Avoid fantasy. Make it falsifiable.\nIDEA: {}\nBASIS: {}\nUNCERTAINTY: {}",
                idea.claim, idea.scientific_basis, idea.uncertainty
            );
            let response = ask_first_available_teacher(&prompt, cfg.max_teacher_models).unwrap_or_default();
            let mut xs = parse_ideas(&response, "meditation", &idea.id);
            if xs.is_empty() {
                xs.push(LabIdea { id: new_id("meditation"), origin: idea.id.clone(), phase: "meditation".to_string(), claim: idea.claim.clone(), scientific_basis: idea.scientific_basis.clone(), uncertainty: idea.uncertainty.clone() });
            }
            for h in xs.into_iter().take(2) {
                append_jsonl(&cfg.brain_root.join("meditation/hypotheses.jsonl"), &idea_json(&h, 0.0, "pending_lab"))?;
                refined.push(h);
            }
        }
        refined.truncate(cfg.max_ideas_per_cycle);
        append_event(cfg, "meditation_hypotheses", &format!("{} hypotheses refined", refined.len()))?;
        Ok(refined)
    }

    fn laboratory_engine(cfg: &Config, hypotheses: Vec<LabIdea>) -> io::Result<Vec<LabIdea>> {
        let mut accepted = Vec::new();
        for h in hypotheses {
            let scientific_score = scientific_gate(&h);
            let teacher_score = teacher_consensus_score(&h, cfg.max_teacher_models);
            let combined = (scientific_score * 0.55) + (teacher_score * 0.45);
            let status = if combined >= cfg.confidence_threshold { "accepted" } else { "archived" };
            append_jsonl(&cfg.brain_root.join("laboratory/lab_ideas.jsonl"), &idea_json(&h, combined, status))?;
            append_event(cfg, "lab_review", &format!("{} score={:.3} claim={}", status, combined, truncate(&h.claim, 160)))?;
            if status == "accepted" {
                accepted.push(h.clone());
                if should_sandbox(&h) {
                    let _ = sandbox_test(cfg, &h, combined);
                }
            }
        }
        append_event(cfg, "laboratory_complete", &format!("{} accepted hypotheses", accepted.len()))?;
        Ok(accepted)
    }

    fn scientific_gate(h: &LabIdea) -> f32 {
        let claim = h.claim.to_lowercase();
        let basis = h.scientific_basis.to_lowercase();
        let uncertainty = h.uncertainty.to_lowercase();
        let mut score: f32 = 0.05;

        if claim.len() >= 60 && claim.len() <= 1200 { score += 0.08; }
        if basis.len() >= 80 { score += 0.10; }
        if uncertainty.len() >= 30 { score += 0.08; }

        let evidence_terms = ["evidence", "empirical", "observed", "measurement", "data", "experiment", "benchmark", "log", "metric", "trace"];
        let mechanism_terms = ["mechanism", "causal", "because", "therefore", "model", "predict", "relation", "gradient", "distribution", "statistical"];
        let test_terms = ["test", "falsif", "measure", "compare", "ablation", "control", "baseline", "replicate", "verify", "validation"];
        let uncertainty_terms = ["uncertain", "risk", "limitation", "unknown", "failure", "counter", "alternative", "confidence", "assumption"];
        let scientific_terms = ["scientific", "mathemat", "probabil", "information", "entropy", "complexity", "semantic", "embedding", "memory", "inference"];

        score += count_hits(&basis, &evidence_terms).min(3) as f32 * 0.055;
        score += count_hits(&basis, &mechanism_terms).min(3) as f32 * 0.045;
        score += count_hits(&basis, &test_terms).min(3) as f32 * 0.060;
        score += count_hits(&uncertainty, &uncertainty_terms).min(3) as f32 * 0.045;
        score += count_hits(&basis, &scientific_terms).min(3) as f32 * 0.030;

        if basis.contains("peer") || basis.contains("paper") || basis.contains("literature") { score += 0.07; }
        if basis.contains("repeat") || basis.contains("reproduc") || basis.contains("replicat") { score += 0.07; }
        if claim.contains("if") || claim.contains("when") || claim.contains("under") { score += 0.03; }

        let absolute_terms = ["always", "never", "100%", "guarantee", "certainly", "perfect", "complete truth", "all knowledge"];
        let unsafe_terms = ["delete", "format disk", "rm -rf", "shutdown", "reboot", "password", "private key", "exfiltrate", "bypass", "disable security"];
        let vague_terms = ["magic", "mystical", "cosmic", "infinite truth", "soul", "destiny"];

        score -= count_hits(&claim, &absolute_terms).min(2) as f32 * 0.12;
        score -= count_hits(&claim, &unsafe_terms).min(2) as f32 * 0.30;
        score -= count_hits(&claim, &vague_terms).min(2) as f32 * 0.10;
        if basis.trim().eq_ignore_ascii_case("teacher-generated hypothesis requires validation.") { score -= 0.15; }
        if !basis.contains("test") && !basis.contains("measure") && !basis.contains("evidence") && !basis.contains("mechanism") { score -= 0.18; }

        score.clamp(0.0, 1.0)
    }

    fn count_hits(haystack: &str, needles: &[&str]) -> usize {
        needles.iter().filter(|n| haystack.contains(**n)).count()
    }

    fn teacher_consensus_score(h: &LabIdea, max_models: usize) -> f32 {
        let models = ollama_models();
        if models.is_empty() { return 0.35; }
        let mut scores = Vec::new();
        for m in models.into_iter().take(max_models) {
            let prompt = format!(
                "You are a scientific validator. Score this hypothesis from 0.0 to 1.0 for plausibility, testability, and usefulness. Return only a number and one short reason.\nHypothesis: {}\nBasis: {}\nUncertainty: {}",
                h.claim, h.scientific_basis, h.uncertainty
            );
            if let Some(resp) = ask_ollama(&m, &prompt, 600) {
                scores.push(extract_score(&resp));
            }
        }
        if scores.is_empty() { 0.35 } else { scores.iter().sum::<f32>() / scores.len() as f32 }
    }

    fn encode_validated_idea_as_wave(cfg: &Config, idea: &LabIdea) -> io::Result<()> {
        let text = format!("claim:{}\nbasis:{}\nuncertainty:{}", idea.claim, idea.scientific_basis, idea.uncertainty);
        let wave = text_wave_fingerprint(&text);
        let lexical = lexical_signature(&text);
        let rec = format!(
            "{{\"ts\":{},\"kind\":\"validated_lab_wave_module68\",\"id\":\"{}\",\"origin\":\"{}\",\"phase\":\"{}\",\"claim\":\"{}\",\"scientific_basis\":\"{}\",\"uncertainty\":\"{}\",\"lexical_signature\":\"{}\",\"wave_dim\":64,\"wave\":{}}}",
            now(), esc(&idea.id), esc(&idea.origin), esc(&idea.phase), esc(&idea.claim), esc(&idea.scientific_basis), esc(&idea.uncertainty), esc(&lexical), wave
        );
        append_jsonl(&cfg.brain_root.join("waves.jsonl"), &rec)?;
        append_jsonl(&cfg.brain_root.join("laboratory/validated_waves.jsonl"), &rec)?;
        append_event(cfg, "wave_encoded", &format!("validated idea encoded with module68 wave gate: {}", idea.id))?;
        Ok(())
    }

    fn sandbox_test(cfg: &Config, idea: &LabIdea, score: f32) -> io::Result<()> {
        let started = now();
        let mut status = "dry_run".to_string();
        let mut output = "sandbox execution disabled; laboratory validation only".to_string();
        let mut program_log = "none".to_string();
        let mut args_log = "[]".to_string();
        if cfg.sandbox_allow_exec {
            match choose_sandbox_command(idea) {
                Some((program, args)) => {
                    program_log = program.clone();
                    args_log = format!("{:?}", args);
                    if is_allowed_program(&program) && args_are_safe(&args) {
                        match run_command_timeout(&program, &args, cfg.sandbox_timeout_secs) {
                            Ok((ok, out)) => {
                                status = if ok { "pass".to_string() } else { "fail".to_string() };
                                output = out;
                            }
                            Err(e) => { status = "error".to_string(); output = e.to_string(); }
                        }
                    } else {
                        status = "blocked".to_string();
                        output = "program or arguments not allowed by module68 sandbox policy".to_string();
                    }
                }
                None => {
                    status = "not_applicable".to_string();
                    output = "no safe executable sandbox test was derived from this laboratory idea".to_string();
                }
            }
        }
        let rec = format!(
            "{{\"ts\":{},\"phase\":\"SANDBOX\",\"idea_id\":\"{}\",\"score\":{:.3},\"status\":\"{}\",\"timeout_secs\":{},\"program\":\"{}\",\"args\":\"{}\",\"output\":\"{}\"}}",
            started, esc(&idea.id), score, esc(&status), cfg.sandbox_timeout_secs, esc(&program_log), esc(&args_log), esc(&truncate(&output, 3000))
        );
        append_jsonl(&cfg.brain_root.join("sandbox/sandbox_runs.jsonl"), &rec)?;
        append_event(cfg, "sandbox_run", &format!("{} for {}", status, idea.id))?;
        Ok(())
    }

    fn should_sandbox(h: &LabIdea) -> bool {
        let c = h.claim.to_lowercase();
        c.contains("code") || c.contains("algorithm") || c.contains("benchmark") || c.contains("test") || c.contains("runtime")
    }

    fn choose_sandbox_command(idea: &LabIdea) -> Option<(String, Vec<String>)> {
        let c = format!("{} {} {}", idea.claim.to_lowercase(), idea.scientific_basis.to_lowercase(), idea.uncertainty.to_lowercase());
        if contains_any(&c, &["delete", "rm -rf", "format disk", "shutdown", "reboot", "password", "private key", "exfiltrate", "network scan"]) {
            return None;
        }
        let py = if Path::new("/opt/nilo-rust-native12/bin/nilo-rust-native.12").exists() { "/opt/nilo-rust-native12/bin/nilo-rust-native.12" } else { "nilo-rust-native" };
        if contains_any(&c, &["algorithm", "benchmark", "runtime", "performance", "complexity", "test", "measure"]) {
            return Some((py.to_string(), vec!["-c".to_string(),
                "import math, statistics, time; xs=[math.sin(i/17.0) for i in range(20000)]; t=time.time(); s=sum(abs(x) for x in xs); print({'probe':'numeric_runtime','n':len(xs),'score':round(s/len(xs),6),'elapsed':round(time.time()-t,6)})".to_string()]));
        }
        if contains_any(&c, &["json", "parse", "record", "schema", "memory", "wave"] ) {
            return Some((py.to_string(), vec!["-c".to_string(),
                "import json, hashlib; obj={'claim':'sandbox schema probe','ok':True}; print(json.dumps({'probe':'json_wave_record','sha256':hashlib.sha256(json.dumps(obj).encode()).hexdigest()[:16]}))".to_string()]));
        }
        if contains_any(&c, &["rust", "cargo", "compile"] ) && env_bool("NILO_V1_SANDBOX_ALLOW_CARGO") {
            return Some(("cargo".to_string(), vec!["check".to_string(), "--quiet".to_string()]));
        }
        Some(("echo".to_string(), vec!["NILO_SANDBOX_SAFE_NOOP".to_string()]))
    }

    fn contains_any(s: &str, needles: &[&str]) -> bool { needles.iter().any(|n| s.contains(*n)) }

    fn is_allowed_program(p: &str) -> bool {
        matches!(p, "true" | "false" | "echo" | "nilo-rust-native" | "/opt/nilo-rust-native12/bin/nilo-rust-native.12") || (p == "cargo" && env_bool("NILO_V1_SANDBOX_ALLOW_CARGO"))
    }

    fn args_are_safe(args: &[String]) -> bool {
        for a in args {
            let l = a.to_lowercase();
            if l.contains("rm -rf") || l.contains("/etc/") || l.contains("/root/.ssh") || l.contains("curl ") || l.contains("wget ") || l.contains("nc ") || l.contains("mkfs") || l.contains("sudo") { return false; }
        }
        true
    }

    fn run_command_timeout(program: &str, args: &[String], timeout_secs: u64) -> io::Result<(bool, String)> {
        let mut child = Command::new(program)
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let start = SystemTime::now();
        loop {
            if let Some(status) = child.try_wait()? {
                let out = child.wait_with_output()?;
                let stdout = String::from_utf8_lossy(&out.stdout);
                let stderr = String::from_utf8_lossy(&out.stderr);
                return Ok((status.success(), format!("stdout={} stderr={}", stdout, stderr)));
            }
            let elapsed = SystemTime::now().duration_since(start).unwrap_or_default().as_secs();
            if elapsed >= timeout_secs.max(1) {
                let _ = child.kill();
                let _ = child.wait();
                return Ok((false, format!("timeout after {} seconds", timeout_secs.max(1))));
            }
            thread::sleep(Duration::from_millis(100));
        }
    }

    fn checkpoint(cfg: &Config, label: &str) -> io::Result<String> {
        let dir = cfg.brain_root.join("checkpoints");
        fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{}_{}.json", now(), label));
        let data = format!(
            "{{\"ts\":{},\"label\":\"{}\",\"brain_root\":\"{}\",\"waves\":{},\"events\":{},\"lab_ideas\":{},\"sandbox_runs\":{}}}",
            now(), esc(label), esc(&cfg.brain_root.display().to_string()),
            count_lines(&cfg.brain_root.join("waves.jsonl")),
            count_lines(&cfg.brain_root.join("events.jsonl")),
            count_lines(&cfg.brain_root.join("laboratory/lab_ideas.jsonl")),
            count_lines(&cfg.brain_root.join("sandbox/sandbox_runs.jsonl"))
        );
        fs::write(&path, data)?;
        Ok(path.display().to_string())
    }

    fn write_current(cfg: &Config, phase: &str, detail: &str, checkpoint: Option<&str>) -> io::Result<()> {
        let data = format!(
            "{{\"ts\":{},\"phase\":\"{}\",\"detail\":\"{}\",\"checkpoint\":{},\"brain_root\":\"{}\",\"lab_ideas\":{},\"validated_waves\":{},\"sandbox_runs\":{}}}",
            now(), esc(phase), esc(detail),
            checkpoint.map(|s| format!("\"{}\"", esc(s))).unwrap_or_else(|| "null".to_string()),
            esc(&cfg.brain_root.display().to_string()),
            count_lines(&cfg.brain_root.join("laboratory/lab_ideas.jsonl")),
            count_lines(&cfg.brain_root.join("laboratory/validated_waves.jsonl")),
            count_lines(&cfg.brain_root.join("sandbox/sandbox_runs.jsonl"))
        );
        fs::write(cfg.brain_root.join("current.json"), data)
    }

    fn append_event(cfg: &Config, event: &str, msg: &str) -> io::Result<()> {
        append_jsonl(&cfg.brain_root.join("events.jsonl"), &format!("{{\"ts\":{},\"event\":\"{}\",\"message\":\"{}\"}}", now(), esc(event), esc(msg)))
    }

    fn parse_ideas(text: &str, phase: &str, origin: &str) -> Vec<LabIdea> {
        let mut ideas = Vec::new();
        for line in text.lines() {
            let l = line.trim();
            if l.is_empty() { continue; }
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(l) {
                let claim = v.get("claim").and_then(|x| x.as_str()).unwrap_or("").trim();
                if claim.is_empty() { continue; }
                let basis = v.get("scientific_basis").or_else(|| v.get("basis")).and_then(|x| x.as_str()).unwrap_or("Teacher-generated hypothesis requires validation.");
                let uncertainty = v.get("uncertainty").and_then(|x| x.as_str()).unwrap_or("Unknown; needs teacher consensus and empirical tests.");
                ideas.push(LabIdea { id: new_id(phase), origin: origin.to_string(), phase: phase.to_string(), claim: claim.to_string(), scientific_basis: basis.to_string(), uncertainty: uncertainty.to_string() });
            }
        }
        if ideas.is_empty() {
            for chunk in text.split('\n').filter(|s| s.trim().len() > 30).take(3) {
                ideas.push(LabIdea { id: new_id(phase), origin: origin.to_string(), phase: phase.to_string(), claim: truncate(chunk.trim(), 600), scientific_basis: "Generated from teacher free-form response; requires laboratory validation.".to_string(), uncertainty: "Parsing was non-JSON; confidence starts low.".to_string() });
            }
        }
        ideas
    }

    fn idea_json(i: &LabIdea, score: f32, status: &str) -> String {
        format!("{{\"ts\":{},\"id\":\"{}\",\"origin\":\"{}\",\"phase\":\"{}\",\"status\":\"{}\",\"score\":{:.3},\"claim\":\"{}\",\"scientific_basis\":\"{}\",\"uncertainty\":\"{}\"}}",
            now(), esc(&i.id), esc(&i.origin), esc(&i.phase), esc(status), score, esc(&i.claim), esc(&i.scientific_basis), esc(&i.uncertainty))
    }

    fn ask_first_available_teacher(prompt: &str, max_models: usize) -> Option<String> {
        let mut replies = Vec::new();
        for m in ollama_models().into_iter().take(max_models) {
            if let Some(r) = ask_ollama(&m, prompt, 1200) {
                replies.push(format!("--- teacher:{} ---\n{}", m, r));
            }
        }
        if replies.is_empty() { None } else { Some(replies.join("\n\n")) }
    }

    fn ask_ollama(model: &str, prompt: &str, timeout_secs: u64) -> Option<String> {
        let keep_alive = env::var("OLLAMA_KEEP_ALIVE").unwrap_or_else(|_| "-1".to_string());
        let mut cmd = if crate::command_exists("timeout") {
            let mut c = Command::new("timeout");
            c.arg(timeout_secs.max(30).to_string()).arg("ollama").arg("run").arg(model).arg(prompt);
            c
        } else {
            let mut c = Command::new("ollama");
            c.arg("run").arg(model).arg(prompt);
            c
        };
        match cmd.env("OLLAMA_KEEP_ALIVE", keep_alive).stdout(Stdio::piped()).stderr(Stdio::piped()).output() {
            Ok(out) if out.status.success() => {
                let cleaned = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if cleaned.is_empty() { None } else { Some(cleaned) }
            }
            Ok(out) => { eprintln!("ollama {} failed/timeout: {}", model, truncate(&String::from_utf8_lossy(&out.stderr), 500)); None }
            Err(e) => { eprintln!("ollama {} error: {}", model, e); None }
        }
    }

    fn ollama_models() -> Vec<String> {
        let out = Command::new("ollama").arg("list").stdout(Stdio::piped()).stderr(Stdio::piped()).output();
        let Ok(out) = out else { return Vec::new(); };
        if !out.status.success() { return Vec::new(); }
        let mut seen = HashSet::new();
        let mut models = Vec::new();
        for (i, line) in String::from_utf8_lossy(&out.stdout).lines().enumerate() {
            let line = line.trim();
            if line.is_empty() { continue; }
            if i == 0 && line.to_ascii_lowercase().starts_with("name") { continue; }
            let name = line.split_whitespace().next().unwrap_or("").trim();
            if name.is_empty() || name.eq_ignore_ascii_case("name") { continue; }
            if seen.insert(name.to_string()) { models.push(name.to_string()); }
        }
        models
    }

    fn fallback_sleep_ideas(source: &str) -> String {
        format!("{{\"claim\":\"Nilo should consolidate recurring teacher outputs into stable wave records before trusting them.\",\"scientific_basis\":\"Repeated observations are more reliable than single responses; consolidation reduces noise and contradictions.\",\"uncertainty\":\"Requires teacher consensus and later empirical scoring.\"}}\n{{\"claim\":\"Nilo should separate laboratory validation from sandbox execution.\",\"scientific_basis\":\"Validation evaluates truth and plausibility, while sandbox execution evaluates runtime behavior; mixing them can corrupt memory.\",\"uncertainty\":\"Needs operational tests on future code tasks.\"}}\n{}", truncate(source, 1000))
    }

    fn extract_score(s: &str) -> f32 {
        for tok in s.split(|c: char| !(c.is_ascii_digit() || c == '.')) {
            if tok.is_empty() { continue; }
            if let Ok(v) = tok.parse::<f32>() {
                if (0.0..=1.0).contains(&v) { return v; }
                if (1.0..=10.0).contains(&v) { return v / 10.0; }
                if (10.0..=100.0).contains(&v) { return v / 100.0; }
            }
        }
        0.45
    }

    fn text_wave_fingerprint(s: &str) -> String {
        let mut bins = [0u64; 64];
        for (i, b) in s.as_bytes().iter().enumerate() {
            let j = i % 64;
            bins[j] = bins[j].wrapping_mul(131).wrapping_add(*b as u64 + 1).rotate_left((j % 17) as u32);
            bins[(j * 7 + 13) % 64] ^= ((*b as u64 + 31) * ((i as u64 % 997) + 1)).rotate_left((i % 29) as u32);
        }
        for (i, tok) in s.split_whitespace().enumerate() {
            let mut h: u64 = 1469598103934665603;
            for b in tok.as_bytes() { h ^= *b as u64; h = h.wrapping_mul(1099511628211); }
            bins[(i * 11 + tok.len()) % 64] = bins[(i * 11 + tok.len()) % 64].wrapping_add(h);
        }
        let vals: Vec<String> = bins.iter().map(|v| format!("{:.6}", ((*v % 2_000_001) as f32 / 1_000_000.0) - 1.0)).collect();
        format!("[{}]", vals.join(","))
    }

    fn lexical_signature(s: &str) -> String {
        let mut h: u64 = 1469598103934665603;
        for b in s.as_bytes() { h ^= *b as u64; h = h.wrapping_mul(1099511628211); }
        format!("fnmodule64:{:016x}:chars:{}:tokens:{}", h, s.chars().count(), s.split_whitespace().count())
    }

    fn load_config(model_root: PathBuf) -> Config {
        let brain_root = env::var("NILO_V1_BRAIN_ROOT").or_else(|_| env::var("NILO_BRAIN_ROOT")).map(PathBuf::from)
            .unwrap_or_else(|_| model_root.join("nilo_wave_brain/autonomous_brain_module68"));
        Config {
            model_root,
            brain_root,
            forever: env_bool("NILO_V1_FOREVER") || env_bool("NILO_V1_FOREVER") || env_bool("NILO_FOREVER"),
            sleep_secs: env_u64("NILO_V1_SLEEP_SECS", env_u64("NILO_V1_SLEEP_SECS", 300)),
            confidence_threshold: env_f64("NILO_V1_LAB_CONFIDENCE", env_f64("NILO_V1_LAB_CONFIDENCE", 0.72)),
            sandbox_allow_exec: env_bool("NILO_V1_SANDBOX_ALLOW_EXEC") || env_bool("NILO_V1_SANDBOX_ALLOW_EXEC"),
            sandbox_timeout_secs: env_u64("NILO_V1_SANDBOX_TIMEOUT", env_u64("NILO_V1_SANDBOX_TIMEOUT", 30)),
            max_ideas_per_cycle: env_usize("NILO_V1_MAX_IDEAS", env_usize("NILO_V1_MAX_IDEAS", 8)),
            max_teacher_models: env_usize("NILO_V1_MAX_TEACHERS", usize::MAX),
        }
    }

    fn append_jsonl(path: &Path, line: &str) -> io::Result<()> {
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        let mut f = OpenOptions::new().create(true).append(true).open(path)?;
        writeln!(f, "{}", line)
    }
    fn tail_file(path: &Path, n: usize) -> String {
        fs::read_to_string(path).unwrap_or_default().lines().rev().take(n).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n")
    }
    fn count_lines(path: &Path) -> usize { fs::read_to_string(path).map(|s| s.lines().count()).unwrap_or(0) }
    fn truncate(s: &str, n: usize) -> String { if s.len() <= n { s.to_string() } else { format!("{}...", &s[..n.min(s.len())]) } }
    fn new_id(prefix: &str) -> String { format!("{}_{}", prefix, now()) }
    fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
    fn esc(s: &str) -> String { s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n").replace('\r', "\\r") }
    fn env_bool(k: &str) -> bool { nilo_core::env_bool(k) }
    fn env_u64(k: &str, d: u64) -> u64 { env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }
    fn env_usize(k: &str, d: usize) -> usize { nilo_core::env_usize(k, d) }
    fn env_f64(k: &str, d: f32) -> f32 { env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }
}
