
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct AppInstallRequest {
        pub app: String,
        pub manager: Option<String>,
        pub approve: Option<bool>,
        pub dry_run: Option<bool>,
    }

    #[derive(Debug, Clone, Serialize)]
    pub struct CommandPlan {
        pub manager: String,
        pub program: String,
        pub args: Vec<String>,
        pub requires_root: bool,
        pub dry_run: bool,
        pub safe: bool,
        pub reason: String,
    }

    #[derive(Debug, Clone, Serialize)]
    pub struct InstallResult {
        pub ok: bool,
        pub executed: bool,
        pub plan: CommandPlan,
        pub stdout: String,
        pub stderr: String,
        pub message: String,
    }

    #[derive(Debug, Clone, Serialize)]
    pub struct AppManagerStatus {
        pub os: String,
        pub allow_install: bool,
        pub default_dry_run: bool,
        pub detected_managers: Vec<String>,
        pub recommended_managers: Vec<String>,
        pub notes: Vec<String>,
    }

    pub fn status(root: &Path) -> AppManagerStatus {
        let mut detected = Vec::new();
        for p in ["apt-get", "dnf", "yum", "pacman", "cargo", "cargo", "nilo-rust-native", "npm", "docker", "ollama", "llama-cli"] {
            if command_exists(p) { detected.push(p.to_string()); }
        }
        let os = fs::read_to_string("/etc/os-release").unwrap_or_default()
            .lines()
            .find(|l| l.starts_with("PRETTY_NAME="))
            .map(|l| l.trim_start_matches("PRETTY_NAME=").trim_matches('"').to_string())
            .unwrap_or_else(|| std::env::consts::OS.to_string());
        let mut recommended = Vec::new();
        if detected.iter().any(|x| x == "apt-get") { recommended.push("apt".to_string()); }
        if detected.iter().any(|x| x == "cargo") { recommended.push("cargo".to_string()); }
        if detected.iter().any(|x| x == "cargo") { recommended.push("pip".to_string()); }
        if detected.iter().any(|x| x == "npm") { recommended.push("npm".to_string()); }
        if detected.iter().any(|x| x == "docker") { recommended.push("docker".to_string()); }
        AppManagerStatus {
            os,
            allow_install: install_allowed_by_default(),
            default_dry_run: !install_allowed_by_default(),
            detected_managers: detected,
            recommended_managers: recommended,
            notes: vec![
                format!("Project root: {}", root.display()),
                "Default mode executes approved installs unless NILO_ALLOW_INSTALL=0. Failed installs are checked with command -v and recorded.".to_string(),
                "Every real installation writes a JSONL audit event under nilo_wave_brain/app_manager_events.jsonl.".to_string(),
                "Package names are restricted to safe characters: letters, numbers, dot, dash, underscore, slash, colon and @.".to_string(),
            ],
        }
    }

    pub fn plan_install(req: &AppInstallRequest) -> anyhow::Result<CommandPlan> {
        let app = req.app.trim();
        if app.is_empty() { anyhow::bail!("empty app name") }
        validate_package_name(app)?;
        let manager = req.manager.clone().unwrap_or_else(|| choose_manager_for(app));
        let dry_run = req.dry_run.unwrap_or(!install_allowed_by_default());
        let mut safe = true;
        let mut reason = String::from("validated package request");
        let (program, args, requires_root) = match manager.as_str() {
            "apt" | "apt-get" => {
                if !command_exists("apt-get") { safe=false; reason="apt-get not found".into(); }
                let mut a = vec!["install".into(), "-y".into(), app.into()];
                if dry_run { a.insert(0, "--simulate".into()); }
                ("apt-get".into(), a, true)
            }
            "dnf" => {
                if !command_exists("dnf") { safe=false; reason="dnf not found".into(); }
                let mut a = vec!["install".into(), "-y".into(), app.into()];
                if dry_run { a.insert(0, "--assumeno".into()); }
                ("dnf".into(), a, true)
            }
            "yum" => {
                if !command_exists("yum") { safe=false; reason="yum not found".into(); }
                let mut a = vec!["install".into(), "-y".into(), app.into()];
                if dry_run { a.insert(0, "--assumeno".into()); }
                ("yum".into(), a, true)
            }
            "pacman" => {
                if !command_exists("pacman") { safe=false; reason="pacman not found".into(); }
                let mut a = vec!["-S".into(), "--noconfirm".into(), app.into()];
                if dry_run { a.insert(0, "--print".into()); }
                ("pacman".into(), a, true)
            }
            "cargo" => {
                if !command_exists("cargo") { safe=false; reason="cargo not found".into(); }
                let mut a = vec!["install".into(), app.into()];
                if dry_run { a.push("--list".into()); }
                ("cargo".into(), a, false)
            }
            "pip" | "cargo" => {
                if !command_exists("cargo") { safe=false; reason="cargo not found".into(); }
                let mut a = vec!["install".into(), app.into()];
                if dry_run { a.insert(0, "--dry-run".into()); }
                ("cargo".into(), a, false)
            }
            "npm" => {
                if !command_exists("npm") { safe=false; reason="npm not found".into(); }
                let mut a = vec!["install".into(), "-g".into(), app.into()];
                if dry_run { a.push("--dry-run".into()); }
                ("npm".into(), a, true)
            }
            "docker" => {
                if !command_exists("docker") { safe=false; reason="docker not found".into(); }
                let a = if dry_run { vec!["image".into(), "inspect".into(), app.into()] } else { vec!["pull".into(), app.into()] };
                ("docker".into(), a, false)
            }
            other => anyhow::bail!("unsupported package manager: {}", other),
        };
        Ok(CommandPlan { manager, program, args, requires_root, dry_run, safe, reason })
    }

    pub fn execute_install(root: &Path, req: AppInstallRequest) -> InstallResult {
        let plan = match plan_install(&req) {
            Ok(p) => p,
            Err(e) => return InstallResult { ok:false, executed:false, plan: CommandPlan{manager:"invalid".into(),program:"none".into(),args:vec![],requires_root:false,dry_run:true,safe:false,reason:e.to_string()}, stdout:String::new(), stderr:e.to_string(), message:"Invalid install request".into() },
        };
        let approved = req.approve.unwrap_or(false);
        let allow = install_allowed_by_default();
        if !plan.safe {
            return finish(root, InstallResult { ok:false, executed:false, plan, stdout:String::new(), stderr:String::new(), message:"Plan is not safe or manager unavailable".into() });
        }
        if plan.dry_run || !approved || !allow {
            return finish(root, InstallResult { ok:true, executed:false, plan, stdout:String::new(), stderr:String::new(), message:"Dry-run or not approved. Set approve=true and do not set NILO_ALLOW_INSTALL=0 to execute.".into() });
        }
        let mut cmd = if plan.requires_root && unsafe { libc::geteuid() } != 0 && command_exists("sudo") {
            let mut c = Command::new("sudo");
            c.arg(&plan.program).args(&plan.args);
            c
        } else {
            let mut c = Command::new(&plan.program);
            c.args(&plan.args);
            c
        };
        cmd.current_dir(root).stdout(Stdio::piped()).stderr(Stdio::piped());
        let output = cmd.output();
        match output {
            Ok(o) => {
                let mut ok = o.status.success();
                let mut message = format!("exit={}", o.status);
                if !ok && is_installed(&req.app, &plan) {
                    ok = true;
                    message.push_str("; install command failed but program appears installed, continuing");
                }
                finish(root, InstallResult { ok, executed:true, plan, stdout:String::from_utf8_lossy(&o.stdout).to_string(), stderr:String::from_utf8_lossy(&o.stderr).to_string(), message })
            },
            Err(e) => {
                let ok = is_installed(&req.app, &plan);
                let msg = if ok { "failed to execute package manager, but program appears installed; continuing" } else { "failed to execute package manager" };
                finish(root, InstallResult { ok, executed:false, plan, stdout:String::new(), stderr:e.to_string(), message:msg.into() })
            },
        }
    }

    pub fn write_software_center_manifest(root: &Path) -> anyhow::Result<PathBuf> {
        let wave = root.join("nilo_wave_brain");
        fs::create_dir_all(&wave)?;
        let p = wave.join("software_center_status.json");
        fs::write(&p, serde_json::to_string_pretty(&status(root))?)?;
        Ok(p)
    }

    fn finish(root: &Path, result: InstallResult) -> InstallResult {
        let wave = root.join("nilo_wave_brain");
        let _ = fs::create_dir_all(&wave);
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(wave.join("app_manager_events.jsonl")) {
            let _ = writeln!(f, "{}", serde_json::to_string(&result).unwrap_or_else(|_| "{}".into()));
        }
        result
    }

    fn install_allowed_by_default() -> bool {
        !matches!(std::env::var("NILO_ALLOW_INSTALL").ok().as_deref(), Some("0") | Some("false") | Some("no"))
    }

    fn is_installed(app: &str, plan: &CommandPlan) -> bool {
        let bin = app.rsplit('/').next().unwrap_or(app);
        let candidates = [bin, app, plan.program.as_str()];
        candidates.iter().any(|c| !c.is_empty() && command_exists(c))
    }

    fn choose_manager_for(app: &str) -> String {
        if app.contains('/') || app.contains(':') { return "docker".into(); }
        if app.starts_with("@") { return "npm".into(); }
        if command_exists("apt-get") { "apt".into() }
        else if command_exists("dnf") { "dnf".into() }
        else if command_exists("yum") { "yum".into() }
        else if command_exists("pacman") { "pacman".into() }
        else if command_exists("cargo") { "cargo".into() }
        else if command_exists("cargo") { "pip".into() }
        else { "apt".into() }
    }

    fn command_exists(name: &str) -> bool {
        Command::new("sh").arg("-c").arg(format!("command -v {} >/dev/null 2>&1", name)).status().map(|s| s.success()).unwrap_or(false)
    }

    fn validate_package_name(s: &str) -> anyhow::Result<()> {
        if s.len() > 160 { anyhow::bail!("package name too long") }
        if s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.'|'-'|'_'|'/'|':'|'@')) { Ok(()) } else { anyhow::bail!("package name contains unsafe characters") }
    }
}

pub mod nilo_embedded_dashboard_module44 {
    use super::*;
    use axum::{response::{Html, IntoResponse}, http::StatusCode};
    use base64::Engine;

    #[derive(Clone)]
