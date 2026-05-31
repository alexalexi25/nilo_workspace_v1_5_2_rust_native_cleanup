pub mod nilo_archive_runtime_v7 {
    use std::collections::{BTreeMap, BTreeSet, VecDeque};
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    fn now_millis() -> u128 {
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis()
    }

    fn stable_hash64(s: &str) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in s.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    fn clamp01(v: f32) -> f32 { v.max(0.0).min(1.0) }

    #[derive(Debug, Clone)]
    pub struct DreamNode {
        pub id: u64,
        pub text: String,
        pub weight: f32,
        pub depth: usize,
        pub parents: Vec<u64>,
    }

    #[derive(Debug, Clone)]
    pub struct RecursiveDreamReport {
        pub created_nodes: usize,
        pub final_seed_count: usize,
        pub chain_summary: String,
    }

    #[derive(Debug, Clone)]
    pub struct RecursiveDreamEngine {
        pub max_depth: usize,
        pub max_nodes: usize,
        pub nodes: BTreeMap<u64, DreamNode>,
    }

    impl RecursiveDreamEngine {
        pub fn new(max_depth: usize, max_nodes: usize) -> Self {
            Self { max_depth: max_depth.max(1), max_nodes: max_nodes.max(8), nodes: BTreeMap::new() }
        }
        pub fn seed(&mut self, text: impl Into<String>) -> u64 {
            let text = text.into();
            let id = stable_hash64(&format!("seed:{text}:{}", self.nodes.len()));
            self.nodes.insert(id, DreamNode { id, text, weight: 1.0, depth: 0, parents: vec![] });
            self.trim();
            id
        }
        pub fn dream_chain(&mut self, cycles: usize) -> RecursiveDreamReport {
            let mut created = 0;
            for _ in 0..cycles.min(self.max_nodes) {
                let seeds: Vec<DreamNode> = self.nodes.values().cloned().take(8).collect();
                if seeds.is_empty() { self.seed("empty dream seed"); continue; }
                for pair in seeds.windows(2) {
                    if let [a, b] = pair {
                        let depth = a.depth.max(b.depth) + 1;
                        if depth > self.max_depth { continue; }
                        let merged = format!("{} ⇄ {}", a.text, b.text);
                        let id = stable_hash64(&format!("dream:{merged}:{depth}"));
                        self.nodes.entry(id).or_insert(DreamNode {
                            id,
                            text: merged,
                            weight: clamp01((a.weight + b.weight) * 0.45 + 0.05),
                            depth,
                            parents: vec![a.id, b.id],
                        });
                        created += 1;
                    }
                }
                self.trim();
            }
            let chain_summary = self.nodes.values().rev().take(5).map(|n| format!("[d{}:{:.2}] {}", n.depth, n.weight, n.text)).collect::<Vec<_>>().join("\n");
            RecursiveDreamReport { created_nodes: created, final_seed_count: self.nodes.len(), chain_summary }
        }
        fn trim(&mut self) {
            while self.nodes.len() > self.max_nodes {
                if let Some((&k, _)) = self.nodes.iter().min_by(|a,b| a.1.weight.partial_cmp(&b.1.weight).unwrap_or(std::cmp::Ordering::Equal)) {
                    self.nodes.remove(&k);
                } else { break; }
            }
        }
    }

    #[derive(Debug, Clone)]
    pub struct PersonalityCore {
        pub traits: BTreeMap<String, f32>,
        pub drift_limit: f32,
        pub journal: VecDeque<String>,
    }

    impl PersonalityCore {
        pub fn new() -> Self {
            let mut traits = BTreeMap::new();
            traits.insert("curiosity".into(), 0.72);
            traits.insert("precision".into(), 0.78);
            traits.insert("patience".into(), 0.68);
            traits.insert("creativity".into(), 0.64);
            Self { traits, drift_limit: 0.05, journal: VecDeque::new() }
        }
        pub fn update_from_feedback(&mut self, feedback: &str) {
            let low = feedback.to_lowercase();
            let delta = self.drift_limit;
            if low.contains("دقیق") || or_contains(&low, "precise") { self.bump("precision", delta); }
            if low.contains("خلاق") || or_contains(&low, "creative") { self.bump("creativity", delta); }
            if low.contains("آرام") || or_contains(&low, "patient") { self.bump("patience", delta); }
            if low.contains("جستجو") || or_contains(&low, "explore") { self.bump("curiosity", delta); }
            self.journal.push_back(format!("{} | {}", now_millis(), feedback));
            while self.journal.len() > 256 { self.journal.pop_front(); }
        }
        fn bump(&mut self, key: &str, delta: f32) {
            let v = self.traits.entry(key.into()).or_insert(0.5);
            *v = clamp01(*v + delta);
        }
        pub fn style_prefix(&self) -> String {
            let p = self.traits.get("precision").copied().unwrap_or(0.5);
            let c = self.traits.get("creativity").copied().unwrap_or(0.5);
            if p > 0.75 { "[precise]".into() }
            else if c > 0.75 { "[creative]".into() }
            else { "[balanced]".into() }
        }
    }

    fn or_contains(s: &str, needle: &str) -> bool { s.contains(needle) }

    #[derive(Debug, Clone)]
    pub struct ResearchNote { pub question: String, pub hypothesis: String, pub next_action: String }

    pub struct AutonomousResearchLoop { pub notes: Vec<ResearchNote> }
    impl AutonomousResearchLoop {
        pub fn new() -> Self { Self { notes: vec![] } }
        pub fn generate(&mut self, topic: &str) -> ResearchNote {
            let note = ResearchNote {
                question: format!("What is the weakest link in {topic}?"),
                hypothesis: format!("{topic} can improve by measuring failures before adding features."),
                next_action: format!("Run audit::{:x} and compare logs.", stable_hash64(topic)),
            };
            self.notes.push(note.clone());
            note
        }
        pub fn summarize(&self) -> String {
            self.notes.iter().rev().take(10).map(|n| format!("Q: {}\nH: {}\nA: {}", n.question, n.hypothesis, n.next_action)).collect::<Vec<_>>().join("\n---\n")
        }
    }

    #[derive(Debug, Clone)]
    pub struct CompressionStats { pub input_bytes: u64, pub output_bytes: u64, pub zero_runs: usize, pub ratio: f32 }

    pub struct DnaCompressionLab;
    impl DnaCompressionLab {
        pub fn rle_zero_compress(input: &[u8]) -> (Vec<u8>, CompressionStats) {
            let mut out = Vec::with_capacity(input.len());
            let mut i = 0usize;
            let mut zero_runs = 0usize;
            while i < input.len() {
                if input[i] == 0 {
                    let mut len = 1usize;
                    while i + len < input.len() && input[i + len] == 0 && len < u16::MAX as usize { len += 1; }
                    out.push(0);
                    out.extend_from_slice(&(len as u16).to_le_bytes());
                    zero_runs += 1;
                    i += len;
                } else {
                    out.push(1);
                    out.push(input[i]);
                    i += 1;
                }
            }
            let ratio = if input.is_empty() { 1.0 } else { out.len() as f32 / input.len() as f32 };
            (out.clone(), CompressionStats { input_bytes: input.len() as u64, output_bytes: out.len() as u64, zero_runs, ratio })
        }
        pub fn entropy_score(input: &[u8]) -> f32 {
            if input.is_empty() { return 0.0; }
            let mut counts = [0usize; 256];
            for &b in input { counts[b as usize] += 1; }
            let n = input.len() as f32;
            let mut entropy = 0.0;
            for &c in &counts {
                if c > 0 {
                    let p = c as f32 / n;
                    entropy -= p * p.log2();
                }
            }
            entropy / 8.0
        }
    }

    #[derive(Debug, Clone)]
    pub struct WaveSignature { pub energy: f32, pub zero_crossings: usize, pub dominant_bucket: usize }

    pub struct AdvancedWaveMemory;
    impl AdvancedWaveMemory {
        pub fn signature(values: &[f32], buckets: usize) -> WaveSignature {
            if values.is_empty() { return WaveSignature { energy: 0.0, zero_crossings: 0, dominant_bucket: 0 }; }
            let energy = values.iter().map(|v| v * v).sum::<f32>() / values.len() as f32;
            let zero_crossings = values.windows(2).filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0)).count();
            let b = buckets.max(1);
            let chunk = (values.len() / b).max(1);
            let mut best = (0usize, f32::MIN);
            for (idx, ch) in values.chunks(chunk).enumerate() {
                let e = ch.iter().map(|v| v.abs()).sum::<f32>();
                if e > best.1 { best = (idx, e); }
            }
            WaveSignature { energy, zero_crossings, dominant_bucket: best.0 }
        }
        pub fn resonance(a: &[f32], b: &[f32]) -> f32 {
            let n = a.len().min(b.len());
            if n == 0 { return 0.0; }
            let mut dot = 0.0; let mut aa = 0.0; let mut bb = 0.0;
            for i in 0..n { dot += a[i]*b[i]; aa += a[i]*a[i]; bb += b[i]*b[i]; }
            dot / (aa.sqrt() * bb.sqrt() + 1e-6)
        }
    }

    #[derive(Debug, Clone)]
    pub struct MutationProposal { pub name: String, pub risk: f32, pub patch: String }

    pub struct NeuralMutationEngine;
    impl NeuralMutationEngine {
        pub fn propose(module_name: &str, issue: &str) -> MutationProposal {
            let risk = if issue.contains("unsafe") || issue.contains("exec") { 0.9 } else { 0.35 };
            MutationProposal { name: format!("mutate::{module_name}"), risk, patch: format!("// proposed patch for {module_name}: {issue}\n") }
        }
        pub fn accept_if_safe(p: &MutationProposal, max_risk: f32) -> bool { p.risk <= max_risk }
    }

    #[derive(Debug, Clone)]
    pub struct SelfState { pub focus: String, pub continuity_id: u64, pub observations: VecDeque<String> }

    pub struct SyntheticStateTracker { pub state: SelfState }
    impl SyntheticStateTracker {
        pub fn new() -> Self { Self { state: SelfState { focus: "idle".into(), continuity_id: stable_hash64("nilo"), observations: VecDeque::new() } } }
        pub fn observe(&mut self, text: &str) {
            self.state.focus = if text.contains("build") || text.contains("compile") { "debugging".into() } else { "dialogue".into() };
            self.state.continuity_id = stable_hash64(&format!("{}:{}", self.state.continuity_id, text));
            self.state.observations.push_back(text.to_string());
            while self.state.observations.len() > 128 { self.state.observations.pop_front(); }
        }
        pub fn status(&self) -> String { format!("focus={} continuity={:x} observations={}", self.state.focus, self.state.continuity_id, self.state.observations.len()) }
    }

    #[derive(Debug, Clone)]
    pub struct ToolCallPlan { pub tool: String, pub args: Vec<String>, pub safe: bool }

    pub struct AutonomousToolRouter;
    impl AutonomousToolRouter {
        pub fn plan(request: &str) -> ToolCallPlan {
            let r = request.to_lowercase();
            if r.contains("cargo check") || r.contains("build") {
                ToolCallPlan { tool: "cargo".into(), args: vec!["check".into()], safe: true }
            } else if r.contains("scan") || r.contains("model") {
                ToolCallPlan { tool: "nilo_scan".into(), args: vec!["model_dir".into()], safe: true }
            } else {
                ToolCallPlan { tool: "manual_review".into(), args: vec![request.into()], safe: false }
            }
        }
        pub fn execute_restricted(root: &Path, plan: &ToolCallPlan) -> std::io::Result<String> {
            if !plan.safe { return Ok("blocked: unsafe or unsupported tool plan".into()); }
            if plan.tool == "cargo" {
                let out = Command::new("cargo").args(&plan.args).current_dir(root).stdout(Stdio::piped()).stderr(Stdio::piped()).output()?;
                return Ok(format!("stdout:\n{}\nstderr:\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)));
            }
            Ok(format!("planned: {} {:?}", plan.tool, plan.args))
        }
    }

    #[derive(Debug, Clone)]
    pub struct DnaNode { pub id: String, pub endpoint: String, pub healthy: bool }
    #[derive(Debug, Clone)]
    pub struct DistributedDnaNetwork { pub nodes: Vec<DnaNode>, pub replication_factor: usize }
    impl DistributedDnaNetwork {
        pub fn new(replication_factor: usize) -> Self { Self { nodes: vec![], replication_factor: replication_factor.max(1) } }
        pub fn add_node(&mut self, id: impl Into<String>, endpoint: impl Into<String>) { self.nodes.push(DnaNode { id: id.into(), endpoint: endpoint.into(), healthy: true }); }
        pub fn route_key(&self, key: &str) -> Vec<DnaNode> {
            let mut nodes = self.nodes.clone();
            nodes.sort_by_key(|n| stable_hash64(&format!("{}:{}", key, n.id)));
            nodes.into_iter().filter(|n| n.healthy).take(self.replication_factor).collect()
        }
    }

    #[derive(Debug, Clone)]
    pub struct FluxUltraPlan { pub prompt: String, pub stages: Vec<String>, pub backend_command: Option<String> }
    pub struct FluxUltraLayer;
    impl FluxUltraLayer {
        pub fn plan(prompt: &str, width: usize, height: usize) -> FluxUltraPlan {
            FluxUltraPlan {
                prompt: prompt.into(),
                stages: vec![
                    format!("encode_prompt: t5+clip for {}x{}", width, height),
                    "prepare_latents: tiled/noise".into(),
                    "flow_matching: scheduler".into(),
                    "vae_decode: tiled".into(),
                ],
                backend_command: std::env::var("NILO_FLUX_CMD").ok(),
            }
        }
        pub fn run_external(plan: &FluxUltraPlan) -> std::io::Result<String> {
            if let Some(cmd) = &plan.backend_command {
                let out = Command::new("sh").arg("-lc").arg(cmd).env("NILO_PROMPT", &plan.prompt).output()?;
                Ok(String::from_utf8_lossy(&out.stdout).to_string())
            } else { Ok("Flux external backend not configured. Set NILO_FLUX_CMD.".into()) }
        }
    }

    #[derive(Debug, Clone)]
    pub struct AudioRuntimePlan { pub input_path: PathBuf, pub tasks: Vec<String>, pub backend_command: Option<String> }
    pub struct AudioVoiceRuntime;
    impl AudioVoiceRuntime {
        pub fn plan(input_path: impl Into<PathBuf>) -> AudioRuntimePlan {
            AudioRuntimePlan { input_path: input_path.into(), tasks: vec!["transcribe".into(), "spectral_index".into(), "emotion_estimate".into()], backend_command: std::env::var("NILO_AUDIO_CMD").ok() }
        }
        pub fn run_external(plan: &AudioRuntimePlan) -> std::io::Result<String> {
            if let Some(cmd) = &plan.backend_command {
                let out = Command::new("sh").arg("-lc").arg(cmd).env("NILO_AUDIO", &plan.input_path).output()?;
                Ok(String::from_utf8_lossy(&out.stdout).to_string())
            } else { Ok("Audio backend not configured. Set NILO_AUDIO_CMD.".into()) }
        }
    }

    #[derive(Debug, Clone)]
    pub struct AgentMessage { pub from: String, pub content: String }
    pub struct AgentSociety { pub roles: BTreeSet<String>, pub transcript: Vec<AgentMessage> }
    impl AgentSociety {
        pub fn new() -> Self {
            let roles = ["planner", "critic", "coder", "archivist", "dreamer", "observer"].iter().map(|s| s.to_string()).collect();
            Self { roles, transcript: vec![] }
        }
        pub fn deliberate(&mut self, task: &str) -> String {
            for role in self.roles.clone() {
                self.transcript.push(AgentMessage { from: role.clone(), content: format!("{role} view on {task}: check risk, build path, and rollback.") });
            }
            self.transcript.iter().rev().take(6).map(|m| format!("{}: {}", m.from, m.content)).collect::<Vec<_>>().join("\n")
        }
    }

    #[derive(Debug, Clone)]
    pub struct CognitiveCell { pub activation: f32, pub fatigue: f32 }
    pub struct BiologicalSimulator { pub cells: Vec<CognitiveCell> }
    impl BiologicalSimulator {
        pub fn new(n: usize) -> Self { Self { cells: vec![CognitiveCell { activation: 0.1, fatigue: 0.0 }; n.max(1)] } }
        pub fn step(&mut self, stimulus: f32) {
            for c in &mut self.cells {
                c.activation = clamp01(c.activation * 0.92 + stimulus * (1.0 - c.fatigue));
                c.fatigue = clamp01(c.fatigue * 0.97 + c.activation * 0.02);
            }
        }
        pub fn average_activation(&self) -> f32 { self.cells.iter().map(|c| c.activation).sum::<f32>() / self.cells.len().max(1) as f32 }
    }

    #[derive(Debug, Clone)]
    pub struct EvolutionBranch { pub id: u64, pub description: String, pub score: f32, pub parent: Option<u64> }
    pub struct EvolutionaryRuntime { pub branches: BTreeMap<u64, EvolutionBranch> }
    impl EvolutionaryRuntime {
        pub fn new() -> Self { Self { branches: BTreeMap::new() } }
        pub fn branch(&mut self, desc: &str, parent: Option<u64>, score: f32) -> u64 {
            let id = stable_hash64(&format!("branch:{desc}:{parent:?}:{}", self.branches.len()));
            self.branches.insert(id, EvolutionBranch { id, description: desc.into(), score, parent });
            id
        }
        pub fn best(&self) -> Option<&EvolutionBranch> { self.branches.values().max_by(|a,b| a.score.partial_cmp(&b.score).unwrap_or(std::cmp::Ordering::Equal)) }
    }

    #[derive(Debug, Clone)]
    pub struct SandboxOs { pub root: PathBuf, pub allow_exec: bool }
    impl SandboxOs {
        pub fn new(root: impl Into<PathBuf>) -> Self { Self { root: root.into(), allow_exec: false } }
        pub fn resolve(&self, rel: &str) -> std::io::Result<PathBuf> {
            let p = self.root.join(rel);
            let root = self.root.canonicalize().unwrap_or(self.root.clone());
            let parent = p.parent().unwrap_or(&self.root);
            fs::create_dir_all(parent)?;
            let normalized_parent = parent.canonicalize().unwrap_or(parent.to_path_buf());
            if !normalized_parent.starts_with(&root) { return Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "sandbox escape blocked")); }
            Ok(p)
        }
        pub fn write(&self, rel: &str, data: &[u8]) -> std::io::Result<()> { let p = self.resolve(rel)?; fs::write(p, data) }
        pub fn read(&self, rel: &str, max_bytes: usize) -> std::io::Result<Vec<u8>> {
            let p = self.resolve(rel)?;
            let mut f = File::open(p)?; let mut buf = Vec::new(); f.take(max_bytes as u64).read_to_end(&mut buf)?; Ok(buf)
        }
    }

    #[derive(Debug, Clone)]
    pub struct ModelRoute { pub model_id: String, pub weight: f32 }
    pub struct ModelFusionRouter { pub routes: Vec<ModelRoute> }
    impl ModelFusionRouter {
        pub fn new() -> Self { Self { routes: vec![] } }
        pub fn add(&mut self, model_id: impl Into<String>, weight: f32) { self.routes.push(ModelRoute { model_id: model_id.into(), weight: clamp01(weight) }); }
        pub fn choose(&self, prompt: &str) -> Option<ModelRoute> {
            if self.routes.is_empty() { return None; }
            let h = stable_hash64(prompt) as usize;
            let total = self.routes.iter().map(|r| r.weight.max(0.01)).sum::<f32>();
            let mut target = (h % 10_000) as f32 / 10_000.0 * total;
            for r in &self.routes { target -= r.weight.max(0.01); if target <= 0.0 { return Some(r.clone()); } }
            self.routes.last().cloned()
        }
    }

    #[derive(Debug, Clone)]
    pub struct MemorySnapshot { pub id: u64, pub label: String, pub timestamp_ms: u128, pub data: Vec<u8> }
    pub struct MemoryTimeTravel { pub snapshots: VecDeque<MemorySnapshot>, pub max: usize }
    impl MemoryTimeTravel {
        pub fn new(max: usize) -> Self { Self { snapshots: VecDeque::new(), max: max.max(1) } }
        pub fn save(&mut self, label: &str, data: Vec<u8>) -> u64 {
            let id = stable_hash64(&format!("snap:{label}:{}:{}", data.len(), now_millis()));
            self.snapshots.push_back(MemorySnapshot { id, label: label.into(), timestamp_ms: now_millis(), data });
            while self.snapshots.len() > self.max { self.snapshots.pop_front(); }
            id
        }
        pub fn restore(&self, id: u64) -> Option<Vec<u8>> { self.snapshots.iter().find(|s| s.id == id).map(|s| s.data.clone()) }
        pub fn latest(&self) -> Option<&MemorySnapshot> { self.snapshots.back() }
    }

    pub struct ArchiveV7Runtime {
        pub dream: RecursiveDreamEngine,
        pub personality: PersonalityCore,
        pub research: AutonomousResearchLoop,
        pub state: SyntheticStateTracker,
        pub society: AgentSociety,
        pub bio: BiologicalSimulator,
        pub evolution: EvolutionaryRuntime,
        pub time_travel: MemoryTimeTravel,
    }

    impl ArchiveV7Runtime {
        pub fn new() -> Self {
            Self {
                dream: RecursiveDreamEngine::new(4, 512),
                personality: PersonalityCore::new(),
                research: AutonomousResearchLoop::new(),
                state: SyntheticStateTracker::new(),
                society: AgentSociety::new(),
                bio: BiologicalSimulator::new(64),
                evolution: EvolutionaryRuntime::new(),
                time_travel: MemoryTimeTravel::new(32),
            }
        }
        pub fn activate_all_once(&mut self, task: &str) -> String {
            self.dream.seed(task);
            let dream = self.dream.dream_chain(2);
            self.personality.update_from_feedback(task);
            let research = self.research.generate(task);
            self.state.observe(task);
            let society = self.society.deliberate(task);
            self.bio.step(0.3);
            let branch = self.evolution.branch(task, None, 0.5 + self.bio.average_activation() * 0.5);
            let snap = self.time_travel.save("activate_all_once", task.as_bytes().to_vec());
            format!(
                "ArchiveV7 activated\nstate={}\npersonality={}\ndream_nodes={} created={}\nresearch_next={}\nsociety:\n{}\nevolution_branch={:x}\nsnapshot={:x}",
                self.state.status(),
                self.personality.style_prefix(),
                dream.final_seed_count,
                dream.created_nodes,
                research.next_action,
                society,
                branch,
                snap,
            )
        }
    }

    pub fn archive_v7_capabilities() -> Vec<&'static str> {
        vec![
            "recursive_dreaming_v2: active bounded dream chains",
            "personality_core: trait drift + response style prefix",
            "autonomous_research_loop: question/hypothesis/action notes",
            "dna_compression_lab: zero-run compression + entropy score",
            "advanced_wave_memory: signature + resonance scoring",
            "neural_mutation_engine: risk-scored patch proposals",
            "synthetic_state_tracker: continuity/focus tracker",
            "autonomous_tool_router: restricted tool planning/execution",
            "distributed_dna_network: deterministic replication routing",
            "flux_ultra_layer: external backend execution plan",
            "audio_voice_runtime: external audio backend plan",
            "agent_society: planner/critic/coder/archivist/dreamer/observer deliberation",
            "biological_simulator: activation/fatigue model",
            "evolutionary_runtime: branch scoring + best branch selection",
            "sandbox_os: path-restricted file jail",
            "model_fusion_router: weighted backend routing",
            "memory_time_travel: bounded snapshots + restore",
        ]
    }
}
