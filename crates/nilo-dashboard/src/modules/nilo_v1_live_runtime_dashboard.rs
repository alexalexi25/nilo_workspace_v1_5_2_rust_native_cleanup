pub mod nilo_v1_live_runtime_dashboard {
    use std::env;
    use std::fs;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::path::{Path, PathBuf};
    use std::thread;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[derive(Clone, Debug)]
    struct LiveConfig {
        model_root: PathBuf,
        brain_root: PathBuf,
        host: String,
        port: u16,
    }

    pub fn spawn_if_enabled(model_root: PathBuf) {
        let enabled = env_bool("NILO_V1_LIVE_DASHBOARD")
            || env_bool("NILO_LIVE_DASHBOARD")
            || env_bool("NILO_TEACHER")
            || env_bool("NILO_LONGRUN");
        if !enabled { return; }

        let config = LiveConfig {
            brain_root: brain_root_from_env(&model_root),
            model_root,
            host: env::var("NILO_V1_DASHBOARD_HOST").unwrap_or_else(|_| "0.0.0.0".to_string()),
            port: env::var("NILO_V1_DASHBOARD_PORT").ok().and_then(|v| v.parse().ok()).unwrap_or(8099),
        };

        let _ = thread::Builder::new()
            .name("nilo-v1-live-dashboard".to_string())
            .spawn(move || {
                if let Err(e) = serve(config.clone()) {
                    eprintln!("⚠️ NILO v1 live telemetry dashboard failed: {}", e);
                }
            });
    }

    fn serve(config: LiveConfig) -> std::io::Result<()> {
        fs::create_dir_all(&config.brain_root).ok();
        let addr = format!("{}:{}", config.host, config.port);
        let listener = TcpListener::bind(&addr)?;
        println!("🌐 NILO v1 live telemetry dashboard: http://{}", addr);
        println!("📡 NILO v1 telemetry brain_root: {}", config.brain_root.display());
        for stream in listener.incoming() {
            match stream {
                Ok(s) => { let c = config.clone(); thread::spawn(move || { let _ = handle_client(s, c); }); }
                Err(e) => eprintln!("NILO v1 dashboard connection error: {}", e),
            }
        }
        Ok(())
    }

    fn handle_client(mut stream: TcpStream, config: LiveConfig) -> std::io::Result<()> {
        let mut buf = [0u8; 2048];
        let n = stream.read(&mut buf).unwrap_or(0);
        let req = String::from_utf8_lossy(&buf[..n]);
        let raw_path = req.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("/");
        let path = raw_path.split('?').next().unwrap_or(raw_path);
        match path {
            "/" | "/dashboard" | "/index.html" => respond(&mut stream, "text/html; charset=utf-8", dashboard_html().as_bytes()),
            "/api/status" | "/status.json" => {
                let body = live_status_json(&config);
                respond(&mut stream, "application/json; charset=utf-8", body.as_bytes())
            }
            "/api/events" => {
                let body = tail_file_json(&config.brain_root.join("autonomous_events.jsonl"), 80);
                respond(&mut stream, "application/json; charset=utf-8", body.as_bytes())
            }
            "/api/dialogue" => {
                let body = tail_file_json(&config.brain_root.join("teacher_dialogue.jsonl"), 40);
                respond(&mut stream, "application/json; charset=utf-8", body.as_bytes())
            }
            "/api/waves" => {
                let body = tail_file_json(&config.brain_root.join("wave_deltas.jsonl"), 40);
                respond(&mut stream, "application/json; charset=utf-8", body.as_bytes())
            }
            "/api/stream" => stream_status(&mut stream, &config),
            _ => respond_status(&mut stream, 404, "text/plain; charset=utf-8", b"not found"),
        }
    }

    fn stream_status(stream: &mut TcpStream, config: &LiveConfig) -> std::io::Result<()> {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-store\r\nConnection: close\r\nX-Accel-Buffering: no\r\n\r\n";
        stream.write_all(header.as_bytes())?;
        for _ in 0..120 {
            let body = live_status_json(config);
            let frame = format!("event: status\ndata: {}\n\n", body);
            if stream.write_all(frame.as_bytes()).is_err() { break; }
            let _ = stream.flush();
            std::thread::sleep(std::time::Duration::from_secs(2));
        }
        Ok(())
    }

    fn respond(stream: &mut TcpStream, content_type: &str, body: &[u8]) -> std::io::Result<()> {
        respond_status(stream, 200, content_type, body)
    }

    fn respond_status(stream: &mut TcpStream, code: u16, content_type: &str, body: &[u8]) -> std::io::Result<()> {
        let status = match code { 200 => "OK", 404 => "Not Found", _ => "OK" };
        let header = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Frame-Options: DENY\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nContent-Security-Policy: default-src 'self'; script-src 'unsafe-inline' 'self'; style-src 'unsafe-inline' 'self'; connect-src 'self'\r\nConnection: close\r\n\r\n",
            code, status, content_type, body.len()
        );
        stream.write_all(header.as_bytes())?;
        stream.write_all(body)?;
        Ok(())
    }

    fn live_status_json(config: &LiveConfig) -> String {
        let snap = read_optional(&config.brain_root.join("snapshot.json"));
        let events_tail = tail_lines(&config.brain_root.join("autonomous_events.jsonl"), 20);
        let dialogue_tail = tail_lines(&config.brain_root.join("teacher_dialogue.jsonl"), 10);
        let wave_count = count_lines(&config.brain_root.join("wave_deltas.jsonl"));
        let exchange_count = count_lines(&config.brain_root.join("teacher_dialogue.jsonl"));
        let topic_count = count_lines(&config.brain_root.join("topic_queue.jsonl"));
        let completed_count = count_lines(&config.brain_root.join("completed_brains.jsonl"));
        let self_root = self_brain_root(&config.model_root);
        let self_memory_count = count_lines(&self_root.join("self_wave_memory.jsonl"));
        let self_reasoning_count = count_lines(&self_root.join("self_reasoning_traces.jsonl"));
        let self_learning_count = count_lines(&self_root.join("self_learning_events.jsonl"));
        let self_rejection_count = count_lines(&self_root.join("self_learning_rejections.jsonl"));
        let self_manifest = read_optional(&self_root.join("self_brain_manifest_v1.json"));
        let current = infer_current_state(&events_tail, &dialogue_tail, self_memory_count, self_reasoning_count);
        let disk = dir_size_hint(&config.brain_root).saturating_add(dir_size_hint(&self_root));
        format!(
            "{{\"ok\":true,\"ts\":{},\"model_root\":\"{}\",\"brain_root\":\"{}\",\"self_brain_root\":\"{}\",\"snapshot\":{},\"self_manifest\":{},\"counts\":{{\"waves\":{},\"exchanges\":{},\"topics_seen\":{},\"completed_brains\":{},\"self_memory\":{},\"self_reasoning\":{},\"self_learning\":{},\"self_rejections\":{},\"brain_root_bytes_hint\":{}}},\"current\":{},\"events_tail\":[{}],\"dialogue_tail\":[{}]}}",
            now_unix(), esc(&config.model_root.display().to_string()), esc(&config.brain_root.display().to_string()), esc(&self_root.display().to_string()),
            snap.unwrap_or_else(|| "null".into()), self_manifest.unwrap_or_else(|| "null".into()),
            wave_count, exchange_count, topic_count, completed_count, self_memory_count, self_reasoning_count, self_learning_count, self_rejection_count, disk,
            current, events_tail.join(","), dialogue_tail.join(",")
        )
    }

    fn infer_current_state(events: &[String], dialogue: &[String], self_memory_count: usize, self_reasoning_count: usize) -> String {
        let last_event = events.last().cloned().unwrap_or_else(|| "null".to_string());
        let last_dialogue = dialogue.last().cloned().unwrap_or_else(|| "null".to_string());
        let phase = if last_event.contains("v1_brain_begin") || last_event.contains("module65_brain_begin") { "brain_begin" }
            else if last_event.contains("v1_brain_complete") || last_event.contains("module65_brain_complete") { "brain_complete" }
            else if last_event.contains("v1_single_brain_topic") || last_event.contains("module65_single_brain_topic") { "sequential_extracting" }
            else if last_dialogue.contains("completion_check") { "completion_check" }
            else if last_dialogue.contains("sequential_analysis") { "sequential_analysis" }
            else if last_dialogue.contains("visual_flux") { "visual_flux" }
            else if self_reasoning_count > 0 { "self_reasoning_ready" }
            else if self_memory_count > 0 { "self_memory_ready" }
            else { "idle_or_scanning" };
        format!("{{\"phase\":\"{}\",\"last_event\":{},\"last_dialogue\":{}}}", phase, last_event, last_dialogue)
    }

    fn dashboard_html() -> String {
        r#"<!doctype html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<title>NILO v1 Production Dashboard</title>
<style>
:root{color-scheme:dark;--bg:#08101f;--panel:#101a31;--panel2:#0d162a;--line:#263556;--text:#edf3ff;--muted:#a9b6d8;--ok:#79f2aa;--warn:#ffd166;--bad:#ff7a90}*{box-sizing:border-box}body{font-family:system-ui,Segoe UI,Tahoma,Arial,sans-serif;background:radial-gradient(circle at top,#13224a 0,#08101f 48%,#050915 100%);color:var(--text);margin:0;padding:clamp(10px,2.8vw,24px);min-height:100vh}.top{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:12px}h1{margin:0;font-size:clamp(22px,5vw,42px);line-height:1.15}.muted{color:var(--muted)}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(240px,100%),1fr));gap:clamp(10px,2vw,16px)}.card{background:linear-gradient(180deg,var(--panel),var(--panel2));border:1px solid var(--line);border-radius:20px;padding:clamp(12px,2.5vw,18px);box-shadow:0 12px 34px #0007;min-width:0;overflow:hidden}.big{font-size:clamp(24px,7vw,36px);font-weight:900;letter-spacing:.2px}.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}pre{white-space:pre-wrap;word-break:break-word;background:#050915;border:1px solid #1d2a47;border-radius:14px;padding:12px;max-height:min(45vh,420px);overflow:auto;direction:ltr;text-align:left;font-size:12px}.pill{display:inline-flex;align-items:center;gap:6px;padding:6px 11px;border-radius:999px;background:#1e2c52;border:1px solid #34446f}.ltr{direction:ltr;text-align:left}.toolbar{display:flex;gap:8px;flex-wrap:wrap}.btn{border:1px solid #3a4d7a;background:#182744;color:var(--text);border-radius:999px;padding:8px 12px;cursor:pointer}.btn:active{transform:translateY(1px)}.wide{margin-top:14px}.status-dot{width:10px;height:10px;border-radius:50%;background:var(--warn);display:inline-block}.status-dot.live{background:var(--ok)}.status-dot.err{background:var(--bad)}@media(max-width:720px){body{padding:10px}.top{display:block}.toolbar{margin-top:10px}.card{border-radius:16px}.grid{grid-template-columns:1fr}pre{max-height:34vh}.hide-mobile{display:none}}@media(min-width:1180px){.wide-grid{grid-template-columns:1.1fr .9fr}}
</style>
</head>
<body>
<div class="top">
  <div><h1>🧠 NILO v1 Production Dashboard</h1><div class="muted">Live runtime telemetry. Mobile/tablet/desktop responsive.</div></div>
  <div class="toolbar"><span class="pill"><span id="dot" class="status-dot"></span><span id="conn">connecting</span></span><button class="btn" onclick="refreshOnce()">Refresh</button></div>
</div>
<div class="grid">
  <div class="card"><div class="muted">Phase</div><div id="phase" class="big warn">loading</div></div>
  <div class="card"><div class="muted">Waves</div><div id="waves" class="big">0</div></div>
  <div class="card"><div class="muted">Teacher Exchanges</div><div id="exchanges" class="big">0</div></div>
  <div class="card"><div class="muted">Completed Brains</div><div id="completed" class="big">0</div></div>
  <div class="card"><div class="muted">Self Memory</div><div id="self_memory" class="big">0</div></div>
  <div class="card"><div class="muted">Self Reasoning</div><div id="self_reasoning" class="big">0</div></div>
  <div class="card"><div class="muted">Self Learning</div><div id="self_learning" class="big">0</div></div>
  <div class="card"><div class="muted">Rejected Records</div><div id="self_rejections" class="big">0</div></div>
</div>
<div class="grid wide wide-grid">
  <div class="card"><h2>Current</h2><pre id="current">loading...</pre></div>
  <div class="card"><h2>Snapshot</h2><pre id="snapshot">loading...</pre></div>
</div>
<div class="grid wide wide-grid">
  <div class="card"><h2>Events</h2><pre id="events">loading...</pre></div>
  <div class="card"><h2>Dialogue</h2><pre id="dialogue">loading...</pre></div>
</div>
<script>
const $=id=>document.getElementById(id);let pollTimer=null;
function setConn(state){$('conn').textContent=state; $('dot').className='status-dot '+(state==='live'?'live':state==='error'?'err':'');}
function fmt(v){return Number(v||0).toLocaleString('en-US')}
function paint(j){const c=j.counts||{};$('phase').textContent=(j.current&&j.current.phase)||'unknown';$('waves').textContent=fmt(c.waves);$('exchanges').textContent=fmt(c.exchanges);$('completed').textContent=fmt(c.completed_brains);$('self_memory').textContent=fmt(c.self_memory);$('self_reasoning').textContent=fmt(c.self_reasoning);$('self_learning').textContent=fmt(c.self_learning);$('self_rejections').textContent=fmt(c.self_rejections);$('current').textContent=JSON.stringify(j.current||{},null,2);$('snapshot').textContent=JSON.stringify(j.snapshot||{},null,2);$('events').textContent=(j.events_tail||[]).map(x=>typeof x==='string'?x:JSON.stringify(x)).join('\n');$('dialogue').textContent=(j.dialogue_tail||[]).map(x=>typeof x==='string'?x:JSON.stringify(x)).join('\n');}
async function refreshOnce(){try{const r=await fetch('/api/status',{cache:'no-store'}); if(!r.ok) throw new Error('HTTP '+r.status); paint(await r.json()); setConn('live');}catch(e){setConn('error');}}
function start(){if(window.EventSource){try{const es=new EventSource('/api/stream');es.addEventListener('status',e=>{paint(JSON.parse(e.data));setConn('live')});es.onerror=()=>{setConn('fallback'); es.close(); pollTimer=setInterval(refreshOnce,3000); refreshOnce();};return;}catch(e){}}
pollTimer=setInterval(refreshOnce,3000);refreshOnce();}
start();
</script>
</body>
</html>"#.to_string()
    }

    fn tail_file_json(path: &Path, n: usize) -> String { format!("[{}]", tail_lines(path, n).join(",")) }
    fn tail_lines(path: &Path, n: usize) -> Vec<String> {
        let txt = fs::read_to_string(path).unwrap_or_default();
        txt.lines().rev().take(n).collect::<Vec<_>>().into_iter().rev()
            .map(|l| if serde_json::from_str::<serde_json::Value>(l).is_ok() { l.to_string() } else { format!("\"{}\"", esc(l)) })
            .collect()
    }
    fn count_lines(path: &Path) -> usize { fs::read_to_string(path).map(|s| s.lines().count()).unwrap_or(0) }
    fn read_optional(path: &Path) -> Option<String> { fs::read_to_string(path).ok().filter(|s| serde_json::from_str::<serde_json::Value>(s).is_ok()) }
    fn dir_size_hint(path: &Path) -> u64 {
        let mut total = 0u64;
        if let Ok(rd)=fs::read_dir(path) { for e in rd.flatten().take(2000) { if let Ok(md)=e.metadata() { if md.is_file(){ total=total.saturating_add(md.len()); } } } }
        total
    }
    fn brain_root_from_env(model_root: &Path) -> PathBuf {
        env::var("NILO_BRAIN_ROOT").map(PathBuf::from)
            .unwrap_or_else(|_| model_root.join("nilo_wave_brain/autonomous_brain_v1"))
    }
    fn self_brain_root(model_root: &Path) -> PathBuf {
        env::var("NILO_V1_BRAIN_ROOT").or_else(|_| env::var("NILO_SELF_BRAIN_ROOT")).map(PathBuf::from)
            .unwrap_or_else(|_| model_root.join("nilo_wave_brain").join("self_brain_v1"))
    }
    fn now_unix() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
    fn esc(s: &str) -> String { s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n").replace('\r', "\\r") }
    fn env_bool(k: &str) -> bool { nilo_core::env_bool(k) }
}
