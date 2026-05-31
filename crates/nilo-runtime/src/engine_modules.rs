include!("../../nilo-ollama/src/modules/nilo_module64_infinite_autonomous_teacher_transfer.rs");




include!("../../nilo-dashboard/src/modules/nilo_v1_live_runtime_dashboard.rs");





include!("../../nilo-memory/src/modules/nilo_v1_wave_cognitive_core.rs");




include!("../../nilo-memory/src/modules/nilo_v1_tensor_wave_iterative_consensus_core.rs");



const EMBEDDED_TOOL_VERIFY_CLAIM_TEMPLATE_SH: &str = r###"#!/usr/bin/env bash
set -euo pipefail
TOPIC="${1:-general}"
CLAIM="${2:-}"
# Replace this with a real RAG/dataset verifier.
# For now it returns a conservative note so consensus is not treated as truth.
printf 'external_verifier_template: topic=%s; status=unverified; attach NILO_V1_SOURCE_DIR or replace this script with real evidence retrieval. claim_chars=%s\n' "$TOPIC" "${#CLAIM}"
"###;
const EMBEDDED_TOOL_WAVE_DECODER_TEMPLATE_SH: &str = r###"#!/usr/bin/env bash
set -euo pipefail
QUESTION="${1:-}"
EVIDENCE="${2:-}"
# Replace with an LLM/RAG decoder if desired. This intentionally does not hallucinate.
printf 'decoder_template: شواهد موجی پیدا شد، اما decoder واقعی هنوز وصل نشده است. سوال: %s\nخلاصه شواهد:\n%s\n' "$QUESTION" "${EVIDENCE:0:1800}"
"###;
const EMBEDDED_TOOL_TRAIN_LORA_PEFT_V1_MODULE91_PY: &str = r###"// rust native adapter
"""NILO tool91 real LoRA/PEFT supervised fine-tuning runner.

This script performs actual gradient updates on LoRA adapter weights using
Transformers + PEFT. It leaves the base model untouched and writes adapter
weights into --output-dir.
"""
import argparse, json, os, sys
from pathlib import Path


def read_jsonl(path: Path):
    rows=[]
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base-model', required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--learning-rate', type=float, default=2e-4)
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--grad-accum', type=int, default=8)
    ap.add_argument('--lora-r', type=int, default=16)
    ap.add_argument('--lora-alpha', type=int, default=32)
    ap.add_argument('--lora-dropout', type=float, default=0.05)
    ap.add_argument('--target-modules', default='q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj')
    ap.add_argument('--max-length', type=int, default=int(os.getenv('NILO_V1_MAX_LENGTH','2048')))
    ap.add_argument('--trust-remote-code', action='store_true', default=os.getenv('NILO_V1_TRUST_REMOTE_CODE','0') in ('1','true','yes'))
    args=ap.parse_args()

    try:
        // rust-native torch replacement: use candle/ollama backend
        from datasets import Dataset
        // rust-native transformers replacement: use candle/ollama backend AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
        from peft import LoraConfig, get_peft_model, TaskType
    except Exception as e:
        print('Missing training dependencies. Install with:', file=sys.stderr)
        print('  cargo install torch transformers datasets peft accelerate bitsandbytes', file=sys.stderr)
        raise

    dataset_path=Path(args.dataset)
    output_dir=Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows=read_jsonl(dataset_path)
    if not rows:
        raise SystemExit('dataset is empty')

    def format_row(r):
        if 'messages' in r:
            parts=[]
            for m in r['messages']:
                parts.append(f"<{m.get('role','user')}>\n{m.get('content','')}")
            return '\n'.join(parts) + '\n</s>'
        return f"<system>\nYou are NILO.\n<user>\n{r.get('instruction','')}\n{r.get('input','')}\n<assistant>\n{r.get('output','')}\n</s>"

    texts=[format_row(r) for r in rows]
    ds=Dataset.from_dict({'text':texts})

    tokenizer=AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tok(batch):
        return tokenizer(batch['text'], truncation=True, max_length=args.max_length, padding=False)
    tokenized=ds.map(tok, batched=True, remove_columns=['text'])

    dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    model=AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map='auto' if torch.cuda.is_available() else None,
        trust_remote_code=args.trust_remote_code,
    )
    model.config.use_cache=False
    targets=[x.strip() for x in args.target_modules.split(',') if x.strip()]
    peft_cfg=LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=targets,
    )
    model=get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    targs=TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        logging_steps=10,
        save_strategy='epoch',
        report_to=[],
        fp16=torch.cuda.is_available(),
        remove_unused_columns=False,
    )
    collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer=Trainer(model=model, args=targs, train_dataset=tokenized, data_collator=collator)
    result=trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    metrics=result.metrics if hasattr(result, 'metrics') else {}
    (output_dir/'training_metrics_tool91.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps({'ok': True, 'output_dir': str(output_dir), 'metrics': metrics}, indent=2))

if __name__ == '__main__':
    main()
"###;
const EMBEDDED_TOOL_MERGE_LORA_ADAPTER_V1_MODULE91_PY: &str = r###"// rust native adapter
"""Merge a PEFT LoRA adapter into a base model for export."""
import argparse
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base-model', required=True)
    ap.add_argument('--adapter', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--trust-remote-code', action='store_true')
    args=ap.parse_args()
    // rust-native transformers replacement: use candle/ollama backend AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    model=AutoModelForCausalLM.from_pretrained(args.base_model, trust_remote_code=args.trust_remote_code)
    model=PeftModel.from_pretrained(model, args.adapter)
    model=model.merge_and_unload()
    out=Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok=AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=args.trust_remote_code)
    tok.save_pretrained(out)
    print(f'merged model written to {out}')
if __name__ == '__main__': main()
"###;
const EMBEDDED_TOOL_BENCHMARK_ADAPTER_V1_MODULE92_PY: &str = r###"// rust native adapter
"""NILO v1 adapter benchmark.
Runs a small text-generation benchmark when transformers/peft are installed.
If the environment is missing GPU/model dependencies, it still writes a structured report instead of crashing silently.
"""
import argparse, json, os, time, traceback
from pathlib import Path

def read_prompts(path):
    prompts=[]
    with open(path,'r',encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if not line: continue
            try:
                v=json.loads(line); prompts.append(v.get('prompt') or v.get('input') or line)
            except Exception:
                prompts.append(line)
    return prompts[: int(os.environ.get('NILO_V1_BENCHMARK_MAX_PROMPTS','8'))]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base-model', required=True)
    ap.add_argument('--adapter-dir', required=True)
    ap.add_argument('--prompts', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--model-root', default='')
    args=ap.parse_args()
    out={
        'version':'v1', 'base_model':args.base_model, 'adapter_dir':args.adapter_dir,
        'prompts_path':args.prompts, 'created_unix':int(time.time()), 'results':[],
        'success':False, 'backend':'none', 'error':None,
    }
    try:
        prompts=read_prompts(args.prompts)
        try:
            // rust-native torch replacement: use candle/ollama backend
            // rust-native transformers replacement: use candle/ollama backend AutoTokenizer, AutoModelForCausalLM
            from peft import PeftModel
            tok=AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
            base=AutoModelForCausalLM.from_pretrained(args.base_model, device_map='auto', torch_dtype='auto', trust_remote_code=True)
            model=PeftModel.from_pretrained(base, args.adapter_dir)
            model.eval()
            out['backend']='transformers+peft'
            for prompt in prompts:
                t0=time.time()
                inputs=tok(prompt, return_tensors='pt').to(model.device)
                with torch.no_grad():
                    gen=model.generate(**inputs, max_new_tokens=int(os.environ.get('NILO_V1_BENCHMARK_MAX_NEW_TOKENS','96')), do_sample=False)
                text=tok.decode(gen[0], skip_special_tokens=True)
                out['results'].append({'prompt':prompt,'output':text,'latency_sec':round(time.time()-t0,3),'chars':len(text)})
            out['success']=True
        except Exception as e:
            out['backend']='dependency_or_model_unavailable'
            out['error']=str(e)
            out['traceback']=traceback.format_exc()[-4000:]
            for prompt in prompts:
                out['results'].append({'prompt':prompt,'output':'BENCHMARK_NOT_RUN_DEPENDENCY_OR_MODEL_UNAVAILABLE','latency_sec':0,'chars':0})
    finally:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
if __name__ == '__main__':
    main()
"###;
const EMBEDDED_TOOL_OLLAMA_DEPLOY_ADAPTER_V1_MODULE92_SH: &str = r###"#!/usr/bin/env bash
set -euo pipefail
MODEL_NAME="${NILO_V1_OLLAMA_MODEL_NAME:-nilo-v1-lora}"
MODELFIlE="${1:-}"
if [ -z "$MODELFIlE" ] || [ ! -f "$MODELFIlE" ]; then
  echo "Usage: $0 /path/to/Modelfile.v1.ollama" >&2
  exit 2
fi
ollama create "$MODEL_NAME" -f "$MODELFIlE"
"###;

fn ensure_embedded_tools(project_root: &Path) -> anyhow::Result<PathBuf> {
    let tools_dir = std::env::var("NILO_TOOLS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| project_root.join("tools"));
    fs::create_dir_all(&tools_dir)?;
    let tools: &[(&str, &str)] = &[
        ("verify_claim_template.sh", EMBEDDED_TOOL_VERIFY_CLAIM_TEMPLATE_SH),
        ("wave_decoder_template.sh", EMBEDDED_TOOL_WAVE_DECODER_TEMPLATE_SH),
        ("train_lora_peft_tool91.rs", EMBEDDED_TOOL_TRAIN_LORA_PEFT_V1_MODULE91_PY),
        ("merge_lora_adapter_tool91.rs", EMBEDDED_TOOL_MERGE_LORA_ADAPTER_V1_MODULE91_PY),
        ("benchmark_adapter_v1.rs", EMBEDDED_TOOL_BENCHMARK_ADAPTER_V1_MODULE92_PY),
        ("ollama_deploy_adapter_v1.sh", EMBEDDED_TOOL_OLLAMA_DEPLOY_ADAPTER_V1_MODULE92_SH),
    ];
    let force = env_flag("NILO_REWRITE_EMBEDDED_TOOLS") || env_flag("NILO_V1_REWRITE_TOOLS");
    let mut written = Vec::new();
    for (name, body) in tools {
        let path = tools_dir.join(name);
        let should_write = force || !path.exists() || fs::read_to_string(&path).map(|s| s != *body).unwrap_or(true);
        if should_write {
            fs::write(&path, body)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if name.ends_with(".sh") || name.ends_with(".rs") {
                    let mut perms = fs::metadata(&path)?.permissions();
                    perms.set_mode(0o755);
                    fs::set_permissions(&path, perms)?;
                }
            }
            written.push(name.to_string());
        }
    }
    fs::write(
        tools_dir.join("EMBEDDED_TOOLS_MANIFEST_v1.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "version": "v1_embedded_tools",
            "tools_dir": tools_dir.display().to_string(),
            "tools": tools.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
            "rewritten": written,
            "note": "These scripts are embedded in src/main.rs and are recreated by NILO at startup."
        }))?
    )?;
    Ok(tools_dir)
}


include!("../../nilo-memory/src/modules/nilo_frequency_wave_brain_core.rs");




include!("../../nilo-learning/src/modules/nilo_v1_self_reasoning_learning_core.rs");




include!("../../nilo-memory/src/modules/nilo_v1_resonance_memory_db.rs");

fn bootstrap_workspace_boundaries(requested_root: &Path) {
    let memory_root = requested_root.join("nilo_wave_brain").join("resonance_memory_db");
    match nilo_memory::ResonanceDb::open(&memory_root) {
        Ok(db) => {
            let count = db.iter().map(|v| v.len()).unwrap_or(0);
            let ollama_count = nilo_ollama::list_models().map(|v| v.len()).unwrap_or(0);
            let snap = nilo_dashboard::build_snapshot(count, ollama_count, "runtime-boundaries-active");
            let _ = std::fs::write(
                requested_root.join("nilo_workspace_boundary_status.json"),
                serde_json::to_string_pretty(&snap).unwrap_or_else(|_| "{}".to_string()),
            );
        }
        Err(e) => eprintln!("⚠️ workspace memory boundary unavailable: {e}"),
    }

    match nilo_models::discover_model_dirs(requested_root) {
        Ok(models) => {
            let _ = nilo_models::write_discovery_manifest(requested_root, &models);
            println!("🧩 workspace model boundary discovered {} candidate(s)", models.len());
        }
        Err(e) => eprintln!("⚠️ workspace model boundary failed: {e}"),
    }

    if nilo_core::env_bool("NILO_PRELOAD_ALL_OLLAMA") || nilo_core::env_bool("NILO_OLLAMA_PRELOAD_ALL") {
        match nilo_ollama::preload_all_keepalive() {
            Ok(models) => println!("🧠 preloaded {} Ollama model(s): {}", models.len(), models.join(", ")),
            Err(e) => eprintln!("⚠️ Ollama preload failed: {e}"),
        }
    } else if let Ok(models) = nilo_ollama::list_models() {
        if !models.is_empty() {
            println!("🧠 Ollama boundary sees {} model(s): {}", models.len(), models.iter().map(|m| m.name.as_str()).collect::<Vec<_>>().join(", "));
        }
    }

    if let Ok(q) = std::env::var("NILO_V1_TEST_QUESTION") {
        match nilo_reasoning::reason_with_memory(&memory_root, &q) {
            Ok(trace) => println!("🧠 reasoning boundary confidence={:.2} answer={}", trace.confidence, trace.answer),
            Err(e) => eprintln!("⚠️ reasoning boundary failed: {e}"),
        }
    }

    if let Ok(text) = std::env::var("NILO_V1_LEARN_TEXT") {
        let texts = vec![text];
        match nilo_learning::learn_texts_into_memory(&memory_root, &texts) {
            Ok(rep) => println!("📚 learning boundary accepted={} rejected={}", rep.accepted, rep.rejected),
            Err(e) => eprintln!("⚠️ learning boundary failed: {e}"),
        }
    }
}

pub async fn run() -> anyhow::Result<()> {
    let _ = nilo_memory::bootstrap_default_resonance_db("./model_dir")
        .map(|p| println!("🧠 NILO resonance memory DB active: {:?}", p))
        .map_err(|e| eprintln!("⚠️ resonance memory DB bootstrap skipped: {e}"));
    let args: Vec<String> = std::env::args().collect();
    let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    match ensure_embedded_tools(&project_root) {
        Ok(dir) => println!("🧰 embedded tools ready: {:?}", dir),
        Err(e) => eprintln!("⚠️ embedded tools bootstrap failed: {}", e),
    }
    let requested_root = if args.len() > 1 { PathBuf::from(&args[1]) } else { PathBuf::from("./model_dir") };

    if !requested_root.exists() {
        eprintln!("Error: model directory {:?} does not exist", requested_root);
        std::process::exit(1);
    }

    bootstrap_workspace_boundaries(&requested_root);

    let profile = detect_system_profile();
    apply_runtime_env(&profile);
    print_system_profile(&profile);
    nilo_module62_dynamic_autonomous_teacher_integrated::spawn_background_if_enabled();

    if let Ok(path) = nilo_module48_full_hardware_archive_ingestion::bootstrap(&requested_root) {
        println!("🧰 module48 full hardware/archive bootstrap: {:?}", path);
    }

    if let Ok(path) = nilo_module49_autonomous_multibrain_os::bootstrap(&requested_root) {
        println!("🛰️ NILO v1 autonomous multi-brain OS: {:?}", path);
    }

    if let Ok(path) = nilo_module53_hich_fusion_layer::bootstrap(&requested_root) {
        println!("🌊 module53 HICH fusion wave/entropy/radar/sync layer: {:?}", path);
    }

    if let Ok(path) = nilo_module54_completion_finalizer::bootstrap(&requested_root) {
        println!("🧬 module54 completion finalizer / model adapters / identity graph: {:?}", path);
    }

    if let Ok(path) = nilo_v1_full_production_cognition_layer::bootstrap(&requested_root) {
        println!("🚀 NILO v1 production cognition/knowledge/debate/security layer: {:?}", path);
    }

    if let Ok(path) = nilo_module56_longrun_multimodal_io::bootstrap(&requested_root) {
        println!("📨 module56 long-run extraction + multimodal inbox/outbox: {:?}", path);
    }

    if !env_flag("NILO_DISABLE_UI") {
        let ui_root = requested_root.clone();
        tokio::spawn(async move {
            if let Err(e) = nilo_embedded_dashboard_module44::serve(ui_root).await {
                eprintln!("⚠️ Embedded dashboard failed: {}", e);
            }
        });
        println!("🌐 Nilo dashboard: http://0.0.0.0:8080  (set NILO_DASHBOARD_PORT to change)");
    }
    nilo_v1_live_runtime_dashboard::spawn_if_enabled(requested_root.clone());
    nilo_module67_sleep_meditation_lab_sandbox::spawn_if_enabled(requested_root.clone());

    nilo_module75_wave_transformer_multimodal_io::spawn_if_enabled(requested_root.clone());
    if let Ok(path) = nilo_v1_wave_cognitive_core::bootstrap(&requested_root) {
        println!("🌊 v1 wave cognitive core / stable resonance decoder: {:?}", path);
    }
    match nilo_frequency_wave_brain_core::run_if_enabled(&requested_root) {
        Ok(Some(path)) => println!("🎛️ frequency_core frequency/wave-first brain core active: {:?}", path),
        Ok(None) => {},
        Err(e) => eprintln!("⚠️ frequency_core frequency/wave brain bootstrap failed: {}", e),
    }

    match nilo_v1_self_reasoning_learning_core::run_if_enabled(&requested_root) {
        Ok(Some(path)) => println!("🧠 NILO v1 self-reasoning/self-learning wave brain active: {:?}", path),
        Ok(None) => {},
        Err(e) => eprintln!("⚠️ v1 self brain bootstrap failed: {}", e),
    }

    match nilo_v1_resonance_memory_db::bootstrap(&requested_root) {
        Ok(path) => println!("🗄️ NILO v1 resonance memory database active: {:?}", path),
        Err(e) => eprintln!("⚠️ resonance memory database bootstrap failed: {}", e),
    }
    if env_flag("NILO_V1_FULL_TENSOR_WAVE") {
        match nilo_v1_tensor_wave_iterative_consensus_core::run_full_production_cycle(&requested_root) {
            Ok(report) => println!("🧠 v1 tensor→wave→verified iterative consensus completed: {:?}", report.report_path),
            Err(e) => eprintln!("⚠️ v1 tensor-wave consensus failed: {}", e),
        }
    }
    if env_flag("NILO_V1_LORA_TRAIN") || env_flag("NILO_V1_FINE_TUNE") || env_flag("NILO_V1_GRADIENT_UPDATES") || env_flag("NILO_V1_LORA_BENCHMARK") || env_flag("NILO_V1_DEPLOY_TO_OLLAMA") || env_flag("NILO_V1_ACTIVATE_LATEST_ADAPTER") || env_flag("NILO_V1_ROLLBACK") {
        match nilo_v1_lora_runtime_ops::run_v1_lora_runtime_cycle(&requested_root) {
            Ok(report) => println!("🧬 v1 LoRA training/runtime/benchmark cycle completed: {:?}", report.report_path),
            Err(e) => eprintln!("⚠️ v1 LoRA runtime cycle failed: {}", e),
        }
    }
    if let Ok(path) = nilo_app_manager_module45::write_software_center_manifest(&requested_root) {
        println!("📦 Nilo Software Center manifest: {:?}", path);
    }
    if let Ok(path) = nilo_hardware_brain_lifecycle_module46::write_startup_policy(&requested_root) {
        println!("🧠 Nilo brain/hardware policy: {:?}", path);
    }

    println!("🔍 Discovering models under: {:?}", requested_root);
    let discovered = discover_model_dirs(&requested_root)?;
    if discovered.is_empty() {
        anyhow::bail!("No model directories/files found under {:?}", requested_root);
    }
    write_model_discovery_manifest(&requested_root, &discovered, &profile)?;
    if let Ok(path) = nilo_archive_completion_v4::ArchiveCompletion::materialize(&requested_root) {
        println!("🧩 Archive completion report: {:?}", path);
    }
    if let Ok(path) = nilo_module32_gpu_transformer_production::activate(&requested_root) {
        println!("⚙️ module32 GPU/Transformer production report: {:?}", path);
    }

    if let Ok(path) = nilo_module33_real_runtime_parts::activate(&requested_root) {
        println!("🧠 module33 real runtime parts report: {:?}", path);
    }

    if let Ok(path) = nilo_module34_distributed_multimodal_real::activate(&requested_root) {
        println!("🌐 module34 distributed + multimodal production report: {:?}", path);
    }

    if let Err(e) = nilo_module37_production_parts_4_5::run_parts_4_5_production(
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
        requested_root.clone(),
    ) {
        eprintln!("⚠️ module37 production self-evolution/distributed audit failed: {}", e);
    } else {
        println!("🛠️ module37 production self-evolution + distributed audit completed.");
    }

    if let Err(e) = nilo_module35_production_7_to_10::run_production_module35(&requested_root) {
        eprintln!("⚠️ module35 production sections 7-10 failed: {}", e);
    } else {
        println!("🔁 module35 production sections 7-10 completed.");
    }

    if let Ok(path) = nilo_module41_production_final_gate::run(&requested_root) {
        println!("✅ module41 production-final gate: {:?}", path);
    }

    if let Ok(path) = nilo_module43_gap_completed_integrator::run(&requested_root) {
        println!("🧩 module43 gap-completed integration status: {:?}", path);
    }

    println!("\n📦 Discovered models:");
    for (idx, model) in discovered.iter().enumerate() {
        println!(
            "  [{}] {:?} | type={} | config={} tokenizer={} safetensors={} gguf={} score={}",
            idx,
            model.root,
            model.model_type,
            model.has_config,
            model.has_tokenizer,
            model.safetensors.len(),
            model.ggufs.len(),
            model.score
        );
    }

    let no_chat = env_flag("NILO_NO_CHAT");
    let scan_all = env_flag("NILO_SCAN_ALL_MODELS") || requested_root.join("config.json").exists() == false;

    let models_to_scan: Vec<DiscoveredModel> = if scan_all {
        discovered.clone()
    } else {
        vec![discovered[0].clone()]
    };

    for model in &models_to_scan {
        println!("\n============================================================");
        println!("🔍 Analyzing model: {:?}", model.root);
        let config_path = model.root.join("config.json");
        if config_path.exists() { extract_config_info(&config_path)?; } else { println!("⚠️ config.json not found"); }

        for entry in &model.safetensors { extract_safetensors_info_real(entry)?; }
        for entry in &model.ggufs { extract_gguf_info_real(entry)?; }

        if model.safetensors.is_empty() && model.ggufs.is_empty() {
            println!("No safetensors or GGUF files found in this model directory.");
        }
    }

    if let Ok(path) = write_module59_full_production_status(&requested_root, &discovered) {
        println!("🏁 module59 full production status: {:?}", path);
    }

    if let Ok(path) = nilo_module61_native_flux_visual_wave::run(&requested_root, &discovered) {
        println!("🖼️ module61 native Rust Flux visual-wave teacher: {:?}", path);
    }
    if nilo_module64_infinite_autonomous_teacher_transfer::run_if_enabled(&requested_root)? {
        return Ok(());
    }
    println!("\n✅ Discovery/extraction pass complete.");
    if no_chat {
        println!("NILO_NO_CHAT=1 set; exiting after scan/extraction.");
        return Ok(());
    }

    let primary = discovered[0].clone();
    let backend = choose_inference_backend(&primary);
    println!("\n🎯 Primary runtime model: {:?}", primary.root);
    println!("🔌 Selected fallback backend: {:?}", backend);

    if env_flag("NILO_ASK_START") {
        println!("Do you want to run the full Nilo inference system? (y/n)");
        let mut answer = String::new();
        io::stdin().read_line(&mut answer)?;
        if answer.trim().to_lowercase() == "y" {
            run_nilo_system(primary.root, profile, backend).await?;
        } else {
            println!("Exiting.");
        }
    } else {
        println!("\n[AUTO] Starting autonomous supervisor. Set NILO_ASK_START=1 or NILO_LEGACY_MENU=1 for the old menu.");
        run_nilo_system(primary.root, profile, backend).await?;
    }
    Ok(())
}

async fn run_nilo_system(project_root: PathBuf, profile: SystemProfile, backend: InferenceBackendKind) -> anyhow::Result<()> {
    println!("Starting Nilo system...");
    let device = if candle_core::utils::cuda_is_available() { Device::new_cuda(0)? } else if candle_core::utils::metal_is_available() { Device::new_metal(0)? } else { Device::Cpu };
    println!(" [DEVICE] Initialized on: {:?}", device);
    println!(" [AUTO] threads={} chunk={}MB context={} gpu_layers={}",
        profile.recommended_worker_threads,
        profile.recommended_chunk_mb,
        profile.recommended_context,
        profile.recommended_gpu_layers);

    let mut nilo_raw = NiloSystem::new("nilo_dna.bin", &project_root, device.clone())?;
    println!(" [SYSTEM] Loading Engine and detecting architecture...");
    if let Err(e) = nilo_raw.load_engine(project_root.clone()) {
        println!(" [WARN] Internal Candle backend failed to load: {}", e);
        println!(" [WARN] Continuing with external/fallback backend when available.");
    }
    nilo_raw.upgrade_cross_modal_bridge(64)?;
    nilo_raw.optimize_mmap_advice();
    let nilo_arc = Arc::new(Mutex::new(nilo_raw));
    let last_interaction = Arc::new(Mutex::new(Instant::now()));

    if !env_flag("NILO_LEGACY_MENU") {
        return run_autonomous_wave_supervisor(project_root, profile, backend, nilo_arc, last_interaction).await;
    }

    println!("\n[MENU] Select Operation Mode:");
    println!("1. [INGESTION] - Text/code/docs only; model weights are skipped");
    println!("2. [CHAT]      - Curious Inference Mode with auto backend fallback");
    println!("3. [SCAN]      - Re-scan model tensors and write manifests");
    println!("4. [ARCHIVE]   - Write archive feature coverage and helper backends");
    println!("5. [NATIVE-GPTOSS] - Native Rust GPT-OSS/MoE probe + generation");
    println!("6. [NATIVE-VISION] - Native Rust Flux-lite/VAE/ControlNet image pipeline");
    println!("7. [NATIVE-OPS] - Native Distributed Runtime + Sandbox OS + Evolution Loop");
    println!("8. [PRODUCTION] - Production GPT-OSS + Vision runtime health-check and execution");
    print!("Choice: ");
    io::stdout().flush()?;
    let mut choice = String::new();
    io::stdin().read_line(&mut choice)?;
    match choice.trim() {
        "1" => {
            let mut n = nilo_arc.lock().map_err(|_| anyhow::anyhow!("Lock Poisoned"))?;
            println!(" [!] Starting text-only ingestion cycle...");
            n.extreme_ingestion(project_root)?;
            println!(" [SUCCESS] Ingestion completed.");
            return Ok(());
        }
        "2" => { println!(" [CHAT] Curious Inference Active. System is listening..."); }
        "3" => {
            let model = DiscoveredModel {
                root: project_root.clone(),
                name: project_root.file_name().and_then(|s| s.to_str()).unwrap_or("model").to_string(),
                has_config: project_root.join("config.json").exists(),
                has_tokenizer: project_root.join("tokenizer.json").exists(),
                has_index: project_root.join("model.safetensors.index.json").exists(),
                safetensors: WalkDir::new(&project_root).max_depth(1).into_iter().filter_map(|e| e.ok()).filter(|e| e.path().extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("safetensors")).unwrap_or(false)).map(|e| e.path().to_path_buf()).collect(),
                ggufs: WalkDir::new(&project_root).max_depth(1).into_iter().filter_map(|e| e.ok()).filter(|e| e.path().extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("gguf")).unwrap_or(false)).map(|e| e.path().to_path_buf()).collect(),
                model_type: load_model_type(&project_root.join("config.json")),
                score: 0,
            };
            for entry in &model.safetensors { extract_safetensors_info_real(entry)?; }
            for entry in &model.ggufs { extract_gguf_info_real(entry)?; }
            return Ok(());
        }
        "4" => {
            let path = nilo_archive_completion_v4::ArchiveCompletion::materialize(&project_root)?;
            println!(" [ARCHIVE] coverage report and helper files written under {:?}", path.parent().unwrap_or(Path::new(".")));
            return Ok(());
        }
        "5" => {
            println!(" [NATIVE-GPTOSS] Starting native GPT-OSS/MoE runtime probe...");
            println!("Prompt for native probe (leave empty to auto-absorb tensors/weights into wave memory):");
            let mut p = String::new();
            io::stdin().read_line(&mut p)?;
            if p.trim().is_empty() {
                let data_dir = project_root.join("nilo_wave_brain");
                println!(" [AUTO-WAVE-BRAIN] Booting production brain cycle at {:?}", data_dir);
                let mut cycle = nilo_wave_brain_production_module21::ProductionBrainCycle::boot(&project_root, &data_dir)?;
                println!(" [AUTO-WAVE-BRAIN] {}", cycle.budget.report());
                println!(" [AUTO-WAVE-BRAIN] Discovered {} teacher brain(s).", cycle.teachers.len());
                let summary = cycle.absorb_all_teacher_brains()?;
                println!(" [AUTO-WAVE-BRAIN] {}", summary);
                println!(" [AUTO-WAVE-BRAIN] Wave memory written under {:?}", data_dir);
            } else {
                match nilo_native_gptoss_module13::run_native_gptoss_cli(&project_root, p.trim(), 64) {
                    Ok(text) => println!("\n[NATIVE-GPTOSS]: {}", text),
                    Err(e) => println!(" [NATIVE-GPTOSS] failed: {}", e),
                }
            }
            return Ok(());
        }
        "9" => {
            let data_dir = project_root.join("nilo_wave_brain");
            println!(" [AUTO-WAVE-BRAIN] Booting production tensor/weight absorption at {:?}", data_dir);
            let mut cycle = nilo_wave_brain_production_module21::ProductionBrainCycle::boot(&project_root, &data_dir)?;
            println!(" [AUTO-WAVE-BRAIN] {}", cycle.budget.report());
            println!(" [AUTO-WAVE-BRAIN] Discovered {} teacher brain(s).", cycle.teachers.len());
            println!(" [AUTO-WAVE-BRAIN] Reading tensor/weight files in bounded chunks and converting to wave records...");
            let summary = cycle.absorb_all_teacher_brains()?;
            println!(" [AUTO-WAVE-BRAIN] {}", summary);
            println!(" [AUTO-WAVE-BRAIN] Done. Files:");
            println!("   - {:?}", data_dir.join("nilo_wave_brain.mmap"));
            println!("   - {:?}", data_dir.join("nilo_wave_brain.index.jsonl"));
            return Ok(());
        }
        "10" => {
            println!(" [AUTO-AGGRESSIVE-WAVE] Starting autonomous full tensor extraction + maximum wave stabilization...");
            println!(" [AUTO-AGGRESSIVE-WAVE] Auto aggressive defaults: 90% RAM budget, 95% CPU target, full tensor sweep, forever monitoring");
            match nilo_module31_production_reality::run_autonomous(&project_root) {
                Ok(_) => println!(" [AUTO-FULL-TENSOR-WAVE] completed. Check ./nilo_wave_brain/autonomous_status.md under the model directory."),
                Err(e) => println!(" [AUTO-FULL-TENSOR-WAVE] failed: {}", e),
            }
            return Ok(());
        }
        "6" => {
            println!(" [NATIVE-VISION] Starting native Rust Flux-lite/VAE/ControlNet pipeline...");
            match nilo_native_vision_module14::run_native_vision_cli(&project_root) {
                Ok(path) => println!(" [NATIVE-VISION] image written to {:?}", path),
                Err(e) => println!(" [NATIVE-VISION] failed: {}", e),
            }
            return Ok(());
        }
        "7" => {
            println!(" [NATIVE-OPS] Starting native distributed/sandbox/evolution runtime...");
            match nilo_native_ops_module15::run_native_ops_cli(&project_root) {
                Ok(path) => println!(" [NATIVE-OPS] report written to {:?}", path),
                Err(e) => println!(" [NATIVE-OPS] failed: {}", e),
            }
            return Ok(());
        }
        "8" => {
            println!(" [PRODUCTION] Starting production GPT-OSS + Vision runtime...");
            match nilo_production_module16::run_module16_production_cli(&project_root) {
                Ok(path) => println!(" [PRODUCTION] assets/report written under {:?}", path),
                Err(e) => println!(" [PRODUCTION] failed: {}", e),
            }
            return Ok(());
        }
        _ => { println!(" [SYSTEM] Invalid choice. Exiting."); return Ok(()); }
    }

    let n_clone = Arc::clone(&nilo_arc);
    let t_clone = Arc::clone(&last_interaction);
    thread::spawn(move || loop {
        thread::sleep(Duration::from_secs(60));
        let idle_duration = match t_clone.lock() { Ok(time) => time.elapsed().as_secs(), Err(_) => 0 };
        if idle_duration > 120 {
            if let Ok(mut n) = n_clone.try_lock() {
                println!("\n [IDLE] نیلو در حال مدیتیشن و تثبیت رزونانس‌های DNA...");
                let _ = n.smart_meditation();
                let intensity = if n.current_dim > 5000 { 3000 } else { 10000 };
                let _ = n.autonomous_dreaming(intensity);
                let _ = n.compress_dna_storage();
                print!("\n[USER]: ");
                let _ = io::stdout().flush();
            }
        }
    });

    loop {
        print!("\n[USER]: ");
        io::stdout().flush()?;
        let mut input = String::new();
        io::stdin().read_line(&mut input)?;
        let input = input.trim();
        if input.is_empty() { continue; }
        if input == "exit" || input == "خروج" { break; }

        if input.starts_with("ارتقا:") {
            let feature = input.replace("ارتقا:", "");
            if let Ok(mut n) = nilo_arc.lock() {
                if let Ok(code) = n.supreme_evolve(&feature, 3) {
                    println!("\n--- [ کُد پیشنهادی تکامل ] ---\n{}\n---", code);
                    println!("تزریق به هسته؟ (yes/no)");
                    let mut cfm = String::new();
                    io::stdin().read_line(&mut cfm)?;
                    if cfm.trim() == "yes" {
                        let target_path = PathBuf::from("./model_dir/evolution_generated.rs");
                        let _ = n.apply_upgrade(&code, &target_path);
                    }
                }
            }
            continue;
        }

        match run_backend_generate(&backend, input, 256, &profile) {
            Ok(Some(resp)) => {
                println!("\n--- [ BACKEND ] ---\n{}\n-----------------", resp);
                if let Ok(mut t) = last_interaction.lock() { *t = Instant::now(); }
                continue;
            }
            Ok(None) => {}
            Err(e) => {
                println!(" [WARN] fallback backend failed: {}", e);
                println!(" [WARN] trying internal Nilo path...");
            }
        }

        if let Ok(mut n) = nilo_arc.lock() {
            if let Ok(emotion) = n.analyze_emotional_resonance(input) {
                if emotion.valence < 0.35 { println!(" [ANALYTICS] تشخیص بار منفی ({:.2}). تنظیم فازهای همدلی...", emotion.valence); }
            }
            match n.curious_inference(input) {
                Ok(resp) => {
                    println!("\n--- [ NILO ] ---\n{}\n-----------------", resp);
                    if let Ok(mut t) = last_interaction.lock() { *t = Instant::now(); }
                }
                Err(e) => println!(" [!] خطا در پردازش عصبی: {}", e),
            }
        }
    }
    println!(" [SYSTEM] DNA Session terminated. Syncing vaults...");
    Ok(())
}


async fn run_autonomous_wave_supervisor(
    project_root: PathBuf,
    profile: SystemProfile,
    backend: InferenceBackendKind,
    nilo_arc: Arc<Mutex<NiloSystem>>,
    last_interaction: Arc<Mutex<Instant>>,
) -> anyhow::Result<()> {
    let data_dir = nilo_hardware_brain_lifecycle_module46::select_or_create_wave_brain(&project_root)?;
    fs::create_dir_all(&data_dir)?;
    if let Ok(path) = nilo_hardware_brain_lifecycle_module46::write_hardware_access_manifest(&project_root, &data_dir) {
        println!("[AUTO-SUPERVISOR] hardware/access manifest: {:?}", path);
    }
    let status_path = data_dir.join("autonomous_status.md");
    let events_path = data_dir.join("autonomous_events.jsonl");

    println!("\n[AUTO-SUPERVISOR] نیلو به صورت خودکار شروع شد.");
    println!("[AUTO-SUPERVISOR] Model root: {:?}", project_root);
    println!("[AUTO-SUPERVISOR] Wave brain: {:?}", data_dir);
    println!("[AUTO-SUPERVISOR] Backend: {:?}", backend);
    println!("[AUTO-SUPERVISOR] برای منوی قدیمی: NILO_LEGACY_MENU=1");
    println!("[AUTO-SUPERVISOR] commands: status | خواب | مدیتیشن | ارتقا:<feature> | exit");

    match nilo_wave_brain_production_module21::ProductionBrainCycle::boot(&project_root, &data_dir) {
        Ok(mut cycle) => {
            println!("[AUTO-SUPERVISOR] {}", cycle.budget.report());
            println!("[AUTO-SUPERVISOR] شناسایی {} مغز معلم.", cycle.teachers.len());
            match cycle.absorb_all_teacher_brains() {
                Ok(summary) => {
                    println!("[AUTO-SUPERVISOR] جذب اولیه موجی: {}", summary);
                    append_jsonl_event(&events_path, "initial_absorb", &summary).ok();
                }
                Err(e) => {
                    println!("[AUTO-SUPERVISOR] جذب اولیه شکست خورد: {}", e);
                    append_jsonl_event(&events_path, "initial_absorb_error", &e.to_string()).ok();
                }
            }
        }
        Err(e) => {
            println!("[AUTO-SUPERVISOR] boot wave brain failed: {}", e);
            append_jsonl_event(&events_path, "boot_error", &e.to_string()).ok();
        }
    }

    let auto_root = project_root.clone();
    let auto_events = events_path.clone();
    thread::spawn(move || {
        append_jsonl_event(&auto_events, "autonomous_thread_start", "starting background AUTO-FULL-TENSOR-WAVE").ok();
        if let Err(e) = nilo_module31_production_reality::run_autonomous(&auto_root) {
            eprintln!("[AUTO-SUPERVISOR] autonomous research failed: {}", e);
            append_jsonl_event(&auto_events, "autonomous_thread_error", &e.to_string()).ok();
        } else {
            append_jsonl_event(&auto_events, "autonomous_thread_complete", "finished").ok();
        }
    });

    let n_clone = Arc::clone(&nilo_arc);
    let t_clone = Arc::clone(&last_interaction);
    let med_events = events_path.clone();
    thread::spawn(move || loop {
        thread::sleep(Duration::from_secs(parse_env_usize("NILO_MEDITATION_INTERVAL_SEC", 180) as u64));
        let idle_duration = match t_clone.lock() { Ok(time) => time.elapsed().as_secs(), Err(_) => 0 };
        if idle_duration > parse_env_usize("NILO_IDLE_MEDITATE_AFTER_SEC", 240) as u64 {
            if let Ok(mut n) = n_clone.try_lock() {
                println!("\n[AUTO-MEDITATION] اجرای خواب/مدیتیشن برای تثبیت موج‌ها...");
                let _ = n.smart_meditation();
                let intensity = if n.current_dim > 5000 { 3000 } else { 10000 };
                let _ = n.autonomous_dreaming(intensity);
                let _ = n.compress_dna_storage();
                append_jsonl_event(&med_events, "meditation", "smart_meditation + autonomous_dreaming + compression").ok();
                print!("\n[USER]: ");
                let _ = io::stdout().flush();
            }
        }
    });

    loop {
        print!("\n[USER]: ");
        io::stdout().flush()?;
        let mut input = String::new();
        io::stdin().read_line(&mut input)?;
        let input = input.trim();
        if input.is_empty() { continue; }
        if input == "exit" || input == "خروج" { break; }

        if input.eq_ignore_ascii_case("status") || input == "وضعیت" {
            print_autonomous_status(&status_path, &events_path)?;
            continue;
        }

        if input == "خواب" || input.eq_ignore_ascii_case("dream") || input == "مدیتیشن" || input.eq_ignore_ascii_case("meditate") {
            if let Ok(mut n) = nilo_arc.lock() {
                println!("[MANUAL-MEDITATION] شروع مدیتیشن/خواب دستی...");
                let _ = n.smart_meditation();
                let _ = n.autonomous_dreaming(5000);
                let _ = n.compress_dna_storage();
                append_jsonl_event(&events_path, "manual_meditation", input).ok();
            }
            continue;
        }

        if input.starts_with("بخوان پوشه:") || input.to_lowercase().starts_with("read folder:") {
            let folder = input.replace("بخوان پوشه:", "").replace("read folder:", "").trim().to_string();
            match nilo_hardware_brain_lifecycle_module46::index_folder_for_nilo(&PathBuf::from(folder), &data_dir) {
                Ok(path) => {
                    println!("[FOLDER-INDEX] گزارش خواندن پوشه ذخیره شد: {:?}", path);
                    append_jsonl_event(&events_path, "folder_indexed", &format!("{:?}", path)).ok();
                }
                Err(e) => {
                    println!("[FOLDER-INDEX] خطا: {}", e);
                    append_jsonl_event(&events_path, "folder_index_error", &e.to_string()).ok();
                }
            }
            continue;
        }

        if input.contains("اورکلاک") || input.to_lowercase().contains("overclock") {
            let plan = nilo_hardware_brain_lifecycle_module46::hardware_control_plan(&data_dir)?;
            println!("[HARDWARE] طرح کنترل سخت‌افزار/اورکلاک ساخته شد: {:?}", plan);
            println!("[HARDWARE] اجرای واقعی فقط با NILO_ALLOW_HARDWARE_CONTROL=1 و تایید دستی انجام می‌شود. برای امنیت، الان فقط plan ساخته شد.");
            append_jsonl_event(&events_path, "hardware_control_plan", &format!("{:?}", plan)).ok();
            continue;
        }

        if input.starts_with("ارتقا:") || input.to_lowercase().starts_with("upgrade:") {
            let feature = input.replace("ارتقا:", "").replace("upgrade:", "");
            println!("[SELF-UPGRADE] تحلیل نقص/ویژگی: {}", feature.trim());
            if let Ok(mut n) = nilo_arc.lock() {
                match n.supreme_evolve(feature.trim(), 3) {
                    Ok(code) => {
                        let ts = chrono::Utc::now().format("%Y%m%d_%H%M%S").to_string();
                        let patch_path = data_dir.join(format!("proposed_upgrade_{}.rs", ts));
                        fs::write(&patch_path, &code)?;
                        println!("[SELF-UPGRADE] کد کامل پیشنهادی در این فایل ذخیره شد: {:?}", patch_path);
                        println!("[SELF-UPGRADE] خلاصه: کد تولید شد و قبل از اعمال باید تایید کنی.");
                        println!("اعمال به src/evolution_generated.rs ؟ (yes/no)");
                        let mut cfm = String::new();
                        io::stdin().read_line(&mut cfm)?;
                        if cfm.trim().eq_ignore_ascii_case("yes") {
                            let target_path = PathBuf::from("src/evolution_generated.rs");
                            let _ = n.apply_upgrade(&code, &target_path);
                            append_jsonl_event(&events_path, "upgrade_applied", &format!("{:?}", target_path)).ok();
                        } else {
                            append_jsonl_event(&events_path, "upgrade_proposed", &format!("{:?}", patch_path)).ok();
                        }
                    }
                    Err(e) => {
                        println!("[SELF-UPGRADE] تولید patch شکست خورد: {}", e);
                        append_jsonl_event(&events_path, "upgrade_error", &e.to_string()).ok();
                    }
                }
            }
            continue;
        }

        append_jsonl_event(&events_path, "user_query", input).ok();
        match run_backend_generate(&backend, input, 256, &profile) {
            Ok(Some(resp)) => {
                println!("\n--- [ TEACHER/BACKEND ] ---\n{}\n---------------------------", resp);
                append_jsonl_event(&events_path, "teacher_answer", &resp).ok();
                if let Ok(mut t) = last_interaction.lock() { *t = Instant::now(); }
                continue;
            }
            Ok(None) => {}
            Err(e) => {
                println!("[WARN] backend failed: {}. trying internal Nilo path...", e);
                append_jsonl_event(&events_path, "backend_error", &e.to_string()).ok();
            }
        }

        if let Ok(mut n) = nilo_arc.lock() {
            match n.curious_inference(input) {
                Ok(resp) => {
                    println!("\n--- [ NILO/WAVE ] ---\n{}\n---------------------", resp);
                    append_jsonl_event(&events_path, "nilo_answer", &resp).ok();
                    if let Ok(mut t) = last_interaction.lock() { *t = Instant::now(); }
                }
                Err(e) => println!("[NILO] پاسخ داخلی شکست خورد: {}", e),
            }
        }
    }

    println!("[AUTO-SUPERVISOR] خروج. وضعیت نهایی: {:?}", status_path);
    Ok(())
}

fn append_jsonl_event(path: &Path, event_type: &str, message: &str) -> anyhow::Result<()> {
    let escaped = message.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n");
    let line = format!(
        "{{\"ts\":\"{}\",\"event\":\"{}\",\"message\":\"{}\"}}\n",
        chrono::Utc::now().to_rfc3339(),
        event_type,
        escaped
    );
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    f.write_all(line.as_bytes())?;
    Ok(())
}

fn print_autonomous_status(status_path: &Path, events_path: &Path) -> anyhow::Result<()> {
    println!("\n--- [ AUTONOMOUS STATUS ] ---");
    if status_path.exists() {
        let text = fs::read_to_string(status_path)?;
        for line in text.lines().rev().take(40).collect::<Vec<_>>().into_iter().rev() {
            println!("{}", line);
        }
    } else {
        println!("status file not created yet: {:?}", status_path);
    }
    if events_path.exists() {
        println!("\n--- recent events ---");
        let text = fs::read_to_string(events_path)?;
        for line in text.lines().rev().take(10).collect::<Vec<_>>().into_iter().rev() {
            println!("{}", line);
        }
    }
    println!("-----------------------------");
    Ok(())
}


#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum DnaTier {
    HotToken,      // int8/u8 cache for frequent token vectors
    Wave,          // f16/bf16 spectral/FFT representation
    Concept,       // quantized semantic vectors
    Episodic,      // summarized memories + embedding links
    SkillAdapter,  // LoRA/adapter deltas
    ColdArchive,   // zstd/block-compressed long-term archive
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DnaTierConfig {
    pub tier: DnaTier,
    pub path: PathBuf,
    pub dim: usize,
    pub record_count: u64,
    pub dtype_name: String,
    pub block_compression: Option<String>,
    pub flush_every: u64,
}

impl DnaTierConfig {
    pub fn bytes_per_value(&self) -> usize {
        match self.dtype_name.as_str() {
            "f64" => 8,
            "f32" => 4,
            "bf16" | "f16" => 2,
            "int8" | "uint8" => 1,
            "int4" | "nf4" => 1, // two values per byte in real implementation
            _ => 4,
        }
    }

    pub fn estimated_bytes(&self) -> u64 {
        self.record_count * self.dim as u64 * self.bytes_per_value() as u64
    }
}

pub struct MultiDnaLayout {
    pub tiers: Vec<DnaTierConfig>,
}

impl MultiDnaLayout {
    pub fn recommended(base_dir: impl AsRef<Path>, dim: usize, vocab_size: usize) -> Self {
        let base = base_dir.as_ref();
        Self {
            tiers: vec![
                DnaTierConfig { tier: DnaTier::HotToken, path: base.join("dna_hot.int8"), dim, record_count: vocab_size as u64, dtype_name: "int8".into(), block_compression: None, flush_every: 512 },
                DnaTierConfig { tier: DnaTier::Wave, path: base.join("dna_wave.f16"), dim, record_count: 256_000, dtype_name: "f16".into(), block_compression: None, flush_every: 256 },
                DnaTierConfig { tier: DnaTier::Concept, path: base.join("dna_concept.int8"), dim: dim.min(1024), record_count: 1_000_000, dtype_name: "int8".into(), block_compression: Some("block-zstd".into()), flush_every: 2048 },
                DnaTierConfig { tier: DnaTier::Episodic, path: base.join("dna_episodic.f16"), dim: dim.min(1024), record_count: 128_000, dtype_name: "f16".into(), block_compression: Some("zstd".into()), flush_every: 128 },
                DnaTierConfig { tier: DnaTier::SkillAdapter, path: base.join("dna_lora.f16"), dim: dim.min(512), record_count: 64_000, dtype_name: "f16".into(), block_compression: Some("zstd".into()), flush_every: 64 },
                DnaTierConfig { tier: DnaTier::ColdArchive, path: base.join("dna_cold.zst"), dim: dim.min(768), record_count: 4_000_000, dtype_name: "int8".into(), block_compression: Some("zstd".into()), flush_every: 4096 },
            ]
        }
    }

    pub fn report(&self) -> String {
        let mut out = String::new();
        let total: u64 = self.tiers.iter().map(|t| t.estimated_bytes()).sum();
        for t in &self.tiers {
            out.push_str(&format!("{:?}: dim={} records={} dtype={} approx={:.2} MB path={:?}\n",
                t.tier, t.dim, t.record_count, t.dtype_name, t.estimated_bytes() as f32 / 1024.0 / 1024.0, t.path));
        }
        out.push_str(&format!("TOTAL approx before compression: {:.2} GB\n", total as f32 / 1024.0 / 1024.0 / 1024.0));
        out
    }
}

pub struct MultiDnaRouter {
    pub layout: MultiDnaLayout,
}

impl MultiDnaRouter {
    pub fn new(layout: MultiDnaLayout) -> Self { Self { layout } }

    pub fn route_write(&self, token_id: u32, signal_strength: f32, is_skill: bool, is_long_context: bool) -> DnaTier {
        if is_skill { return DnaTier::SkillAdapter; }
        if is_long_context { return DnaTier::Episodic; }
        if signal_strength > 0.80 { DnaTier::HotToken }
        else if signal_strength > 0.45 { DnaTier::Concept }
        else { DnaTier::ColdArchive }
    }

    pub fn route_read(&self, query_len: usize, needs_wave: bool) -> Vec<DnaTier> {
        let mut tiers = vec![DnaTier::HotToken, DnaTier::Concept];
        if needs_wave { tiers.push(DnaTier::Wave); }
        if query_len > 128 { tiers.push(DnaTier::Episodic); }
        tiers.push(DnaTier::ColdArchive);
        tiers
    }
}



include!("../../nilo-models/src/modules/nilo16_vision_experimental.rs");





include!("modules/runtime/nilo16_completed.rs");





include!("modules/runtime/nilo16_archive_modules.rs");



include!("modules/runtime/nilo16_archive_exact_names.rs");




include!("modules/runtime/nilo_runtime_completion_v2.rs");



include!("modules/runtime/nilo_runtime_completion_v3.rs");




include!("modules/runtime/nilo_operational_backends.rs");




include!("modules/runtime/nilo_production_activation_v3.rs");




include!("modules/runtime/nilo_archive_completion_v4.rs");



#[allow(dead_code)]

include!("modules/runtime/nilo_archive_runtime_v5.rs");




include!("modules/runtime/nilo_archive_runtime_v6.rs");





include!("modules/runtime/nilo_archive_runtime_v7.rs");





include!("modules/runtime/nilo_archive_runtime_v8.rs");






include!("modules/runtime/nilo_executable_v9.rs");

    }

    fn shared_token_score(a: &str, b: &str) -> f32 {
        let ta: std::collections::HashSet<_> = a.split_whitespace().collect();
        let tb: std::collections::HashSet<_> = b.split_whitespace().collect();
        if ta.is_empty() || tb.is_empty() { return 0.0; }
        let inter = ta.intersection(&tb).count() as f32;
        let union = ta.union(&tb).count() as f32;
        inter / union.max(1.0)
    }

    fn synthesize_memory(a: &str, b: &str) -> String {
        let a_short = a.split_whitespace().take(18).collect::<Vec<_>>().join(" ");
        let b_short = b.split_whitespace().take(18).collect::<Vec<_>>().join(" ");
        format!("DreamLink: [{}] <-> [{}]", a_short, b_short)
    }

    #[derive(Debug, Clone)]
    pub struct MeditationReport {
        pub before_entropy: f32,
        pub after_entropy: f32,
        pub removed: usize,
        pub compacted: usize,
        pub notes: Vec<String>,
    }

    pub struct MeditationEngine {
        pub min_weight: f32,
        pub max_atoms_per_cycle: usize,
    }

    impl Default for MeditationEngine {
        fn default() -> Self { Self { min_weight: 0.025, max_atoms_per_cycle: 4096 } }
    }

    impl MeditationEngine {
        pub fn meditate(&self, graph: &mut DreamGraph, state: &mut CognitiveState) -> MeditationReport {
            let before = graph_entropy(graph);
            let mut removed = 0usize;
            let mut notes = Vec::new();
            let weak: Vec<u64> = graph.atoms.values()
                .filter(|a| a.weight < self.min_weight && a.links.len() < 2)
                .take(self.max_atoms_per_cycle)
                .map(|a| a.id)
                .collect();
            for id in weak {
                graph.atoms.remove(&id);
                removed += 1;
            }
            let existing_atom_ids: std::collections::HashSet<u64> = graph.atoms.keys().copied().collect();
            for atom in graph.atoms.values_mut() {
                atom.links.retain(|id| existing_atom_ids.contains(id));
                if atom.links.len() > 16 { atom.links.truncate(16); }
                atom.weight = (atom.weight * 1.002).min(1.0);
            }
            let after = graph_entropy(graph);
            state.stress = (state.stress * 0.80).clamp(0.0, 1.0);
            state.stability = (state.stability + 0.06).clamp(0.0, 1.0);
            state.record("meditation", "memory graph compacted", removed as f32);
            notes.push(format!("removed weak atoms: {}", removed));
            notes.push(format!("entropy {:.5} -> {:.5}", before, after));
            MeditationReport { before_entropy: before, after_entropy: after, removed, compacted: graph.atoms.len(), notes }
        }
    }

    fn graph_entropy(graph: &DreamGraph) -> f32 {
        let sum: f32 = graph.atoms.values().map(|a| a.weight.max(1e-9)).sum();
        if sum <= 0.0 { return 0.0; }
        graph.atoms.values().map(|a| {
            let p = a.weight.max(1e-9) / sum;
            -p * p.ln()
        }).sum()
    }

    #[derive(Debug, Clone)]
    pub struct PersonalityCore {
        pub name: String,
        pub traits: HashMap<String, f32>,
        pub style_bias: HashMap<String, f32>,
    }

    impl PersonalityCore {
        pub fn new(name: impl Into<String>) -> Self {
            let mut traits = HashMap::new();
            traits.insert("curiosity".into(), 0.70);
            traits.insert("precision".into(), 0.78);
            traits.insert("patience".into(), 0.65);
            traits.insert("creativity".into(), 0.55);
            Self { name: name.into(), traits, style_bias: HashMap::new() }
        }

        pub fn adapt_from_feedback(&mut self, feedback: &str) {
            let lower = feedback.to_lowercase();
            let mut bump = |k: &str, delta: f32, traits: &mut HashMap<String, f32>| {
                let v = traits.entry(k.to_string()).or_insert(0.5);
                *v = (*v + delta).clamp(0.0, 1.0);
            };
            if lower.contains("دقیق") || lower.contains("precise") { bump("precision", 0.04, &mut self.traits); }
            if lower.contains("طولانی") || lower.contains("too long") { bump("brevity", 0.06, &mut self.style_bias); }
            if lower.contains("خلاق") || lower.contains("creative") { bump("creativity", 0.04, &mut self.traits); }
            if lower.contains("ساده") || lower.contains("simple") { bump("simplicity", 0.05, &mut self.style_bias); }
        }

        pub fn response_prefix(&self) -> String {
            let precision = *self.traits.get("precision").unwrap_or(&0.5);
            let creativity = *self.traits.get("creativity").unwrap_or(&0.5);
            if precision > 0.75 && creativity > 0.60 { "[دقیق/خلاق] ".into() }
            else if precision > 0.75 { "[دقیق] ".into() }
            else { String::new() }
        }
    }

    #[derive(Debug, Clone)]
    pub struct SandboxPolicy {
        pub allowed_bins: Vec<String>,
        pub max_stdout_bytes: usize,
        pub timeout_ms: u64,
        pub cwd: PathBuf,
    }

    impl SandboxPolicy {
        pub fn project_default(cwd: impl Into<PathBuf>) -> Self {
            Self {
                allowed_bins: vec!["cargo".into(), "rustc".into(), "nilo-rust-native".into(), "ollama".into(), "llama-cli".into(), "bash".into()],
                max_stdout_bytes: 2_000_000,
                timeout_ms: 120_000,
                cwd: cwd.into(),
            }
        }

        pub fn allows(&self, bin: &str) -> bool {
            let base = Path::new(bin).file_name().and_then(|x| x.to_str()).unwrap_or(bin);
            self.allowed_bins.iter().any(|x| x == base)
        }
    }

    #[derive(Debug, Clone)]
    pub struct SandboxResult { pub ok: bool, pub code: Option<i32>, pub stdout: String, pub stderr: String, pub elapsed_ms: u128 }

    pub struct SandboxRunner { pub policy: SandboxPolicy }

    impl SandboxRunner {
        pub fn run(&self, bin: &str, args: &[&str]) -> std::io::Result<SandboxResult> {
            if !self.policy.allows(bin) {
                return Ok(SandboxResult { ok: false, code: None, stdout: String::new(), stderr: format!("blocked by sandbox policy: {}", bin), elapsed_ms: 0 });
            }
            let start = Instant::now();
            let output = Command::new(bin)
                .args(args)
                .current_dir(&self.policy.cwd)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()?;
            let mut stdout = String::from_utf8_lossy(&output.stdout).to_string();
            let mut stderr = String::from_utf8_lossy(&output.stderr).to_string();
            if stdout.len() > self.policy.max_stdout_bytes { stdout.truncate(self.policy.max_stdout_bytes); }
            if stderr.len() > self.policy.max_stdout_bytes { stderr.truncate(self.policy.max_stdout_bytes); }
            Ok(SandboxResult { ok: output.status.success(), code: output.status.code(), stdout, stderr, elapsed_ms: start.elapsed().as_millis() })
        }
    }

    #[derive(Debug, Clone)]
    pub struct EvolutionPatch {
        pub file: PathBuf,
        pub find: String,
        pub replace: String,
        pub reason: String,
    }

    #[derive(Debug, Clone)]
    pub struct EvolutionResult { pub applied: bool, pub backup: Option<PathBuf>, pub message: String }

    pub struct EvolutionEngine { pub sandbox: SandboxRunner }

    impl EvolutionEngine {
        pub fn apply_patch_with_backup(&self, patch: &EvolutionPatch) -> std::io::Result<EvolutionResult> {
            let content = fs::read_to_string(&patch.file)?;
            if !content.contains(&patch.find) {
                return Ok(EvolutionResult { applied: false, backup: None, message: "find pattern not present".into() });
            }
            let backup = patch.file.with_extension(format!("bak.{}", now_ms()));
            fs::write(&backup, &content)?;
            let new_content = content.replacen(&patch.find, &patch.replace, 1);
            fs::write(&patch.file, new_content)?;
            Ok(EvolutionResult { applied: true, backup: Some(backup), message: patch.reason.clone() })
        }

        pub fn cargo_check(&self) -> std::io::Result<SandboxResult> { self.sandbox.run("cargo", &["check"]) }
    }

    fn now_ms() -> u128 {
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis()
    }

    pub fn rle_compress_u8(data: &[u8]) -> Vec<u8> {
        if data.is_empty() { return vec![]; }
        let mut out = Vec::with_capacity(data.len());
        let mut cur = data[0];
        let mut count: u8 = 1;
        for &b in &data[1..] {
            if b == cur && count < u8::MAX { count += 1; }
            else { out.push(count); out.push(cur); cur = b; count = 1; }
        }
        out.push(count); out.push(cur);
        out
    }

    pub fn rle_decompress_u8(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut i = 0;
        while i + 1 < data.len() {
            let count = data[i] as usize;
            let val = data[i + 1];
            out.extend(std::iter::repeat(val).take(count));
            i += 2;
        }
        out
    }

    #[derive(Debug, Clone)]
    pub struct FusionCandidate { pub name: String, pub backend: String, pub score: f32, pub modality: String }

    #[derive(Debug, Clone)]
    pub struct FusionPlan { pub primary: Option<FusionCandidate>, pub fallback: Vec<FusionCandidate>, pub strategy: String }

    pub fn plan_model_fusion(mut candidates: Vec<FusionCandidate>, task_modality: &str) -> FusionPlan {
        candidates.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        let mut matching: Vec<FusionCandidate> = candidates.iter().filter(|c| c.modality == task_modality || c.modality == "multimodal").cloned().collect();
        if matching.is_empty() { matching = candidates.clone(); }
        let primary = matching.first().cloned();
        let fallback = matching.into_iter().skip(1).take(3).collect();
        FusionPlan { primary, fallback, strategy: "primary_with_ordered_fallback; logits_blend_if_backend_supports_scores".into() }
    }

    #[derive(Debug, Clone)]
    pub struct DistributedNode { pub id: String, pub endpoint: String, pub capacity: f32, pub latency_ms: f32 }

    pub fn plan_distributed_dna(nodes: &[DistributedNode], shards: usize) -> Vec<(usize, String)> {
        if nodes.is_empty() { return vec![]; }
        let mut sorted = nodes.to_vec();
        sorted.sort_by(|a, b| {
            let sa = a.capacity / (a.latency_ms + 1.0);
            let sb = b.capacity / (b.latency_ms + 1.0);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
        (0..shards).map(|s| (s, sorted[s % sorted.len()].id.clone())).collect()
    }

    #[derive(Debug, Clone)]
    pub struct BackendHealth { pub name: String, pub available: bool, pub detail: String }

    pub fn check_backend_health(project_dir: &Path) -> Vec<BackendHealth> {
        let runner = SandboxRunner { policy: SandboxPolicy::project_default(project_dir) };
        let mut out = Vec::new();
        for (name, bin, args) in [
            ("cargo", "cargo", vec!["--version"]),
            ("ollama", "ollama", vec!["--version"]),
            ("llama.cpp", "llama-cli", vec!["--help"]),
            ("rust_native", "nilo-rust-native", vec!["--version"]),
        ] {
            match runner.run(bin, &args) {
                Ok(r) => out.push(BackendHealth { name: name.into(), available: r.ok, detail: if r.ok { r.stdout.lines().next().unwrap_or("ok").into() } else { r.stderr.lines().next().unwrap_or("not ok").into() } }),
                Err(e) => out.push(BackendHealth { name: name.into(), available: false, detail: e.to_string() }),
            }
        }
        out
    }

    pub struct RealizedRuntime {
        pub state: CognitiveState,
        pub graph: DreamGraph,
        pub personality: PersonalityCore,
        pub meditation: MeditationEngine,
    }

    impl RealizedRuntime {
        pub fn new() -> Self {
            Self { state: CognitiveState::default(), graph: DreamGraph::default(), personality: PersonalityCore::new("Nilo"), meditation: MeditationEngine::default() }
        }

        pub fn ingest_note(&mut self, text: &str) -> u64 {
            let weight = (0.4 + text.len() as f32 / 4000.0).min(1.0);
            let id = self.graph.add_memory(text.to_string(), weight);
            self.state.curiosity = (self.state.curiosity + 0.01).min(1.0);
            self.state.record("ingest", "note added", weight);
            id
        }

        pub fn run_autocycle(&mut self) -> Vec<String> {
            self.state.observe_load(self.graph.atoms.len(), 0.15);
            let mut outputs = Vec::new();
            if self.state.should_dream() || self.graph.atoms.len() >= 2 {
                outputs.extend(self.graph.dream_cycle(&mut self.state, 3));
            }
            if self.state.should_meditate() || self.graph.atoms.len() > 128 {
                let rep = self.meditation.meditate(&mut self.graph, &mut self.state);
                outputs.push(format!("Meditation: entropy {:.4}->{:.4}, removed {}", rep.before_entropy, rep.after_entropy, rep.removed));
            }
            outputs
        }

        pub fn status_report(&self) -> String {
            format!(
                "Nilo module11 realized runtime\nenergy={:.2} stress={:.2} curiosity={:.2} focus={:.2} stability={:.2} dream_pressure={:.2}\nmemories={} events={} personality_prefix={}",
                self.state.energy, self.state.stress, self.state.curiosity, self.state.focus, self.state.stability, self.state.dream_pressure,
                self.graph.atoms.len(), self.state.events.len(), self.personality.response_prefix()
            )
        }
    }
}



include!("modules/runtime/nilo_archive_runtime_module12.rs");




include!("../../nilo-models/src/modules/nilo_native_gptoss_module13.rs");




include!("../../nilo-models/src/modules/nilo_native_vision_module14.rs");




include!("modules/runtime/nilo_native_ops_module15.rs");




include!("modules/runtime/nilo_production_module16.rs");



#[allow(dead_code)]

include!("modules/runtime/nilo_module17_production_ops.rs");


#[allow(dead_code)]

include!("modules/runtime/nilo_module18_full_production.rs");









include!("../../nilo-memory/src/modules/nilo_wave_brain_production_module21.rs");





include!("../../nilo-memory/src/modules/nilo_autonomous_wave_research_module25.rs");





include!("../../nilo-memory/src/modules/nilo_autonomous_wave_research_module26.rs");




include!("../../nilo-memory/src/modules/nilo_autonomous_wave_research_module27.rs");




include!("../../nilo-memory/src/modules/nilo_autonomous_wave_research_module28.rs");


include!("modules/runtime/nilo_restored_comment_runtime_module30.rs");




include!("modules/runtime/nilo_module31_production_reality.rs");



include!("../../nilo-models/src/modules/nilo_module32_gpu_transformer_production.rs");




include!("modules/runtime/nilo_module33_real_runtime_parts.rs");



include!("modules/runtime/nilo_module35_production_7_to_10.rs");



#[allow(dead_code)]

include!("modules/runtime/nilo_module36_production_core_1_to_3.rs");



include!("modules/runtime/nilo_module37_production_parts_4_5.rs");




include!("modules/runtime/nilo_module39_production_all_1_to_10.rs");




include!("modules/runtime/nilo_module41_production_final_gate.rs");




include!("modules/runtime/nilo_module43_gap_completed_integrator.rs");





include!("modules/runtime/nilo_app_manager_module45.rs");




include!("modules/runtime/nilo_hardware_brain_lifecycle_module46.rs");




include!("modules/runtime/nilo_module48_full_hardware_archive_ingestion.rs");




include!("../../nilo-ollama/src/modules/nilo_module49_autonomous_multibrain_os.rs");




include!("modules/runtime/nilo_module53_hich_fusion_layer.rs");




include!("modules/runtime/nilo_module54_completion_finalizer.rs");




include!("../../nilo-learning/src/modules/nilo_v1_full_production_cognition_layer.rs");






include!("modules/runtime/nilo_module34_distributed_multimodal_real.rs");



include!("modules/runtime/nilo_module56_longrun_multimodal_io.rs");




include!("../../nilo-memory/src/modules/nilo_module61_native_flux_visual_wave.rs");



#[allow(dead_code)]
pub mod nilo_module62_dynamic_autonomous_teacher_integrated {

    use std::collections::{BTreeMap, BTreeSet, HashSet};
    use std::env;
    use std::fs::{self, File, OpenOptions};
    use std::hash::{Hash, Hasher};
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::thread;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    #[derive(Debug, Clone)]
    struct BrainFile {
        path: PathBuf,
        kind: String,
        bytes: u64,
        mtime: u64,
        fingerprint: String,
    }

    #[derive(Debug, Clone)]
    struct Teacher {
        name: String,
    }

    #[derive(Debug, Clone)]
    struct Config {
        project_root: PathBuf,
        model_root: PathBuf,
        brain_root: PathBuf,
        max_rounds_per_teacher: usize,
        max_expand_rounds: usize,
        forever: bool,
        sleep_seconds: u64,
        ollama_timeout_seconds: u64,
    }

    fn now() -> u64 {
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
    }

    fn env_bool(key: &str, default: bool) -> bool {
        match env::var(key).ok().as_deref() {
            Some("1") | Some("true") | Some("TRUE") | Some("yes") | Some("YES") => true,
            Some("0") | Some("false") | Some("FALSE") | Some("no") | Some("NO") => false,
            _ => default,
        }
    }

    fn env_usize(key: &str, default: usize) -> usize { nilo_core::env_usize(key, default) }

    fn env_u64(key: &str, default: u64) -> u64 {
        env::var(key).ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(default)
    }

    fn json_escape(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 16);
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out
    }

    fn append_jsonl(path: &Path, json_line: &str) -> std::io::Result<()> {
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        let mut f = OpenOptions::new().create(true).append(true).open(path)?;
        writeln!(f, "{}", json_line)?;
        Ok(())
    }

    fn write_text(path: &Path, text: &str) -> std::io::Result<()> {
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        fs::write(path, text)
    }

    fn stable_hash(parts: &[&str]) -> String {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for p in parts { p.hash(&mut h); }
        format!("{:016x}", h.finish())
    }

    fn file_mtime(path: &Path) -> u64 {
        fs::metadata(path).ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }

    fn kind_for_path(path: &Path) -> Option<String> {
        let name = path.file_name()?.to_string_lossy().to_lowercase();
        let ext = path.extension().and_then(|x| x.to_str()).unwrap_or("").to_lowercase();
        if ext == "safetensors" { Some("safetensors".to_string()) }
        else if ext == "gguf" { Some("gguf".to_string()) }
        else if name == "config.json" { Some("config".to_string()) }
        else if name == "model_index.json" { Some("diffusers_model_index".to_string()) }
        else { None }
    }

    fn walk_files(root: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = fs::read_dir(root) else { return; };
        for e in rd.flatten() {
            let p = e.path();
            let fname = p.file_name().and_then(|x| x.to_str()).unwrap_or("");
            if fname.starts_with('.') || fname == "target" || fname == "rust-1.94.1-x86_64-unknown-linux-gnu" { continue; }
            if p.is_dir() { walk_files(&p, out); }
            else { out.push(p); }
        }
    }

    fn scan_brain_files(model_root: &Path) -> Vec<BrainFile> {
        let mut files = Vec::new();
        walk_files(model_root, &mut files);
        let mut brains = Vec::new();
        for p in files {
            let Some(kind) = kind_for_path(&p) else { continue; };
            let md = match fs::metadata(&p) { Ok(m) => m, Err(_) => continue };
            let bytes = md.len();
            let mtime = file_mtime(&p);
            let fingerprint = stable_hash(&[
                &p.display().to_string(),
                &kind,
                &bytes.to_string(),
                &mtime.to_string(),
            ]);
            brains.push(BrainFile { path: p, kind, bytes, mtime, fingerprint });
        }
        brains.sort_by(|a,b| a.path.cmp(&b.path));
        brains
    }

    fn load_seen_fingerprints(path: &Path) -> BTreeSet<String> {
        let mut set = BTreeSet::new();
        let Ok(s) = fs::read_to_string(path) else { return set; };
        for line in s.lines() {
            if let Some(fp) = line.split('"').collect::<Vec<_>>().windows(2)
                .find_map(|w| if w[0].ends_with("fingerprint:") { Some(w[1].to_string()) } else { None }) {
                set.insert(fp);
            }
            if let Some(pos) = line.find("\"fingerprint\":\"") {
                let rest = &line[pos + 15..];
                if let Some(end) = rest.find('"') { set.insert(rest[..end].to_string()); }
            }
        }
        set
    }

    fn save_snapshot(config: &Config, brains: &[BrainFile]) -> std::io::Result<()> {
        let mut s = String::new();
        s.push_str("{\n");
        s.push_str(&format!("  \"ts\": {},\n", now()));
        s.push_str(&format!("  \"model_root\": \"{}\",\n", json_escape(&config.model_root.display().to_string())));
        s.push_str("  \"brains\": [\n");
        for (i,b) in brains.iter().enumerate() {
            s.push_str(&format!(
                "    {{\"path\":\"{}\",\"kind\":\"{}\",\"bytes\":{},\"mtime\":{},\"fingerprint\":\"{}\"}}{}\n",
                json_escape(&b.path.display().to_string()), json_escape(&b.kind), b.bytes, b.mtime, b.fingerprint,
                if i + 1 == brains.len() { "" } else { "," }
            ));
        }
        s.push_str("  ]\n}\n");
        write_text(&config.brain_root.join("snapshot_current.json"), &s)
    }

    fn record_new_brains(config: &Config, brains: &[BrainFile]) -> std::io::Result<Vec<BrainFile>> {
        let delta_path = config.brain_root.join("deltas/brain_file_deltas.jsonl");
        let seen = load_seen_fingerprints(&delta_path);
        let mut new_items = Vec::new();
        for b in brains {
            if !seen.contains(&b.fingerprint) {
                let line = format!(
                    "{{\"ts\":{},\"event\":\"new_or_changed_brain_file\",\"path\":\"{}\",\"kind\":\"{}\",\"bytes\":{},\"mtime\":{},\"fingerprint\":\"{}\"}}",
                    now(), json_escape(&b.path.display().to_string()), json_escape(&b.kind), b.bytes, b.mtime, b.fingerprint
                );
                append_jsonl(&delta_path, &line)?;
                new_items.push(b.clone());
            }
        }
        Ok(new_items)
    }

    fn command_exists(cmd: &str) -> bool {
        Command::new("sh").arg("-lc").arg(format!("command -v {} >/dev/null 2>&1", cmd))
            .status().map(|s| s.success()).unwrap_or(false)
    }

    fn discover_ollama_teachers() -> Vec<Teacher> {
        if !command_exists("ollama") { return Vec::new(); }
        let output = Command::new("ollama").arg("list").output();
        let Ok(out) = output else { return Vec::new(); };
        let text = String::from_utf8_lossy(&out.stdout);
        let mut teachers = Vec::new();
        for (i,line) in text.lines().enumerate() {
            if i == 0 && line.to_lowercase().contains("name") { continue; }
            let name = line.split_whitespace().next().unwrap_or("").trim();
            if !name.is_empty() && !name.eq_ignore_ascii_case("NAME") {
                teachers.push(Teacher { name: name.to_string() });
            }
        }
        teachers
    }

    fn ollama_prompt(model: &str, prompt: &str, timeout_seconds: u64) -> Result<String, String> {
        let cmd = if command_exists("timeout") {
            format!("timeout {} ollama run {}", timeout_seconds, shell_escape(model))
        } else {
            format!("ollama run {}", shell_escape(model))
        };
        let mut child = Command::new("sh")
            .arg("-lc")
            .arg(cmd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        if let Some(stdin) = child.stdin.as_mut() {
            stdin.write_all(prompt.as_bytes()).map_err(|e| e.to_string())?;
        }
        let out = child.wait_with_output().map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    }

    fn shell_escape(s: &str) -> String {
        format!("'{}'", s.replace('\'', "'\\''"))
    }

    fn parse_lines_as_topics(text: &str, max: usize) -> Vec<String> {
        let mut out = Vec::new();
        for raw in text.lines() {
            let mut line = raw.trim().trim_start_matches('-').trim_start_matches('*').trim().to_string();
            while line.chars().next().map(|c| c.is_ascii_digit() || c == '.' || c == ')' || c == ':').unwrap_or(false) {
                line = line.chars().skip(1).collect::<String>().trim().to_string();
            }
            if line.len() >= 8 && !out.contains(&line) {
                out.push(line);
            }
            if out.len() >= max { break; }
        }
        if out.is_empty() && !text.trim().is_empty() {
            out.push(text.trim().chars().take(240).collect());
        }
        out
    }

    fn dynamic_self_inventory(config: &Config, teacher: &Teacher, model_summary: &str) -> Vec<String> {
        let prompt = format!(
            "You are a teacher brain inside Nilo. Do not wait for user topics. Create your own extraction map.\n\nAvailable model files summary:\n{}\n\nReturn only a newline list of the most important knowledge domains, reasoning abilities, failure modes, internal concepts, and research questions that Nilo should extract from you. Make them specific and non-redundant. No prose intro.",
            model_summary
        );
        match ollama_prompt(&teacher.name, &prompt, config.ollama_timeout_seconds) {
            Ok(resp) => parse_lines_as_topics(&resp, config.max_rounds_per_teacher),
            Err(e) => vec![format!("teacher_error: {}", e.chars().take(180).collect::<String>())],
        }
    }

    fn ask_teacher_analysis(config: &Config, teacher: &Teacher, topic: &str, round: usize) -> String {
        let prompt = format!(
            "You are one autonomous teacher brain helping Nilo build its own stable wave-memory.\n\nTopic generated by teacher self-inventory:\n{}\n\nTask:\n1. Explain the deepest useful knowledge you have about it.\n2. List hidden assumptions and failure modes.\n3. Give Nilo practical rules for using this knowledge.\n4. Propose 3 next questions Nilo should ask any other teacher brain.\n5. End with a compact stable-memory summary.\n\nRound: {}",
            topic, round
        );
        match ollama_prompt(&teacher.name, &prompt, config.ollama_timeout_seconds) {
            Ok(resp) => resp,
            Err(e) => format!("TEACHER_ERROR: {}", e),
        }
    }

    fn model_summary(brains: &[BrainFile], limit: usize) -> String {
        let mut by_kind: BTreeMap<String, usize> = BTreeMap::new();
        let mut total: u64 = 0;
        for b in brains {
            *by_kind.entry(b.kind.clone()).or_insert(0) += 1;
            total = total.saturating_add(b.bytes);
        }
        let mut s = format!("files={} total_gb={:.2}\n", brains.len(), total as f32 / 1024.0 / 1024.0 / 1024.0);
        for (k,v) in by_kind { s.push_str(&format!("{}={}\n", k, v)); }
        s.push_str("sample_files:\n");
        for b in brains.iter().take(limit) {
            s.push_str(&format!("- {} | {} | {:.2} MB\n", b.kind, b.path.display(), b.bytes as f32 / 1024.0 / 1024.0));
        }
        s
    }

    fn store_teacher_record(config: &Config, teacher: &Teacher, phase: &str, topic: &str, content: &str, round: usize) -> std::io::Result<()> {
        let safe_teacher = teacher.name.replace(['/', ':', ' ', '\\'], "_");
        let text_dir = config.brain_root.join("teacher_extraction").join(&safe_teacher);
        fs::create_dir_all(&text_dir)?;
        let file_name = format!("{}_{}_{}.txt", now(), round, stable_hash(&[topic]));
        let text_path = text_dir.join(file_name);
        write_text(&text_path, content)?;
        let line = format!(
            "{{\"ts\":{},\"teacher\":\"{}\",\"phase\":\"{}\",\"topic\":\"{}\",\"round\":{},\"text_path\":\"{}\",\"bytes\":{},\"wave_fingerprint\":\"{}\"}}",
            now(), json_escape(&teacher.name), json_escape(phase), json_escape(topic), round,
            json_escape(&text_path.display().to_string()), content.as_bytes().len(), stable_hash(&[&teacher.name, phase, topic, content])
        );
        append_jsonl(&config.brain_root.join("teacher_memory.jsonl"), &line)
    }

    fn process_teacher(config: &Config, teacher: &Teacher, brains: &[BrainFile]) -> std::io::Result<()> {
        println!("🧠 teacher: {}", teacher.name);
        let summary = model_summary(brains, 40);
        let topics = dynamic_self_inventory(config, teacher, &summary);
        store_teacher_record(config, teacher, "self_inventory", "teacher_generated_topics", &topics.join("\n"), 0)?;

        for (i, topic) in topics.iter().enumerate() {
            if topic.starts_with("teacher_error:") {
                store_teacher_record(config, teacher, "error", topic, topic, i + 1)?;
                continue;
            }
            println!("  ↳ topic {}/{}: {}", i + 1, topics.len(), topic.chars().take(90).collect::<String>());
            let analysis = ask_teacher_analysis(config, teacher, topic, i + 1);
            store_teacher_record(config, teacher, "analysis", topic, &analysis, i + 1)?;

            if config.max_expand_rounds > 0 {
                let expansion_prompt = format!(
                    "From the following analysis, generate only newline-separated next extraction questions for Nilo. No intro.\n\n{}",
                    analysis
                );
                if let Ok(expansion) = ollama_prompt(&teacher.name, &expansion_prompt, config.ollama_timeout_seconds) {
                    let next = parse_lines_as_topics(&expansion, config.max_expand_rounds);
                    for (j, q) in next.iter().enumerate() {
                        let ans = ask_teacher_analysis(config, teacher, q, 10_000 + i * 100 + j);
                        store_teacher_record(config, teacher, "self_expanded_analysis", q, &ans, 10_000 + i * 100 + j)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn meditation_cycle(config: &Config, teachers: &[Teacher]) -> std::io::Result<()> {
        println!("🧘 meditation/research lab");
        let memory_path = config.brain_root.join("teacher_memory.jsonl");
        let recent = fs::read_to_string(&memory_path).unwrap_or_default()
            .lines().rev().take(20).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n");
        let seed_prompt = format!(
            "Nilo is now in meditation mode. Based on the recent memory records below, create one new original research idea, one risk, one test, and one question for other teacher brains.\n\nRecent memory records:\n{}",
            recent
        );
        let mut lab_report = String::new();
        for teacher in teachers.iter() {
            let resp = ollama_prompt(&teacher.name, &seed_prompt, config.ollama_timeout_seconds)
                .unwrap_or_else(|e| format!("TEACHER_ERROR: {}", e));
            lab_report.push_str(&format!("\n===== TEACHER {} =====\n{}\n", teacher.name, resp));
        }
        let path = config.brain_root.join("research_lab").join(format!("meditation_{}.md", now()));
        write_text(&path, &lab_report)?;
        let line = format!("{{\"ts\":{},\"event\":\"meditation_report\",\"path\":\"{}\",\"bytes\":{}}}", now(), json_escape(&path.display().to_string()), lab_report.len());
        append_jsonl(&config.brain_root.join("research_lab.jsonl"), &line)?;
        Ok(())
    }

    fn write_status(config: &Config, brains: &[BrainFile], teachers: &[Teacher], new_count: usize) -> std::io::Result<()> {
        let status = format!(
            "# NILO module62 Dynamic Autonomous Teacher\n\nupdated: {}\nmodel_root: `{}`\nbrain_root: `{}`\nbrain_files: {}\nnew_or_changed_files: {}\nteachers: {}\nmode: dynamic self-inventory; no fixed topic list\n\n## teachers\n{}\n",
            now(), config.model_root.display(), config.brain_root.display(), brains.len(), new_count, teachers.len(),
            teachers.iter().map(|t| format!("- {}", t.name)).collect::<Vec<_>>().join("\n")
        );
        write_text(&config.brain_root.join("STATUS.md"), &status)
    }

    fn run_once(config: &Config) -> std::io::Result<()> {
        fs::create_dir_all(&config.brain_root)?;
        let brains = scan_brain_files(&config.model_root);
        save_snapshot(config, &brains)?;
        let new_items = record_new_brains(config, &brains)?;
        let teachers = discover_ollama_teachers();
        write_status(config, &brains, &teachers, new_items.len())?;

        let event = format!("{{\"ts\":{},\"event\":\"scan_complete\",\"brain_files\":{},\"new_or_changed\":{},\"teachers\":{}}}", now(), brains.len(), new_items.len(), teachers.len());
        append_jsonl(&config.brain_root.join("events.jsonl"), &event)?;

        if teachers.is_empty() {
            println!("⚠️ no Ollama teachers found. Run: ollama list");
            return Ok(());
        }

        for teacher in &teachers {
            process_teacher(config, teacher, &brains)?;
        }
        meditation_cycle(config, &teachers)?;
        append_jsonl(&config.brain_root.join("events.jsonl"), &format!("{{\"ts\":{},\"event\":\"cycle_complete\"}}", now()))?;
        Ok(())
    }

    fn load_config() -> Config {
        let project_root = PathBuf::from(env::var("PROJECT_ROOT").unwrap_or_else(|_| "/root/project".to_string()));
        let model_root = PathBuf::from(env::var("NILO_MODEL_ROOT").unwrap_or_else(|_| project_root.join("model_dir").display().to_string()));
        let brain_root = PathBuf::from(env::var("NILO_BRAIN_ROOT").unwrap_or_else(|_| model_root.join("nilo_wave_brain/autonomous_brain_module62").display().to_string()));
        Config {
            project_root,
            model_root,
            brain_root,
            max_rounds_per_teacher: env_usize("NILO_V1_MAX_TOPICS_PER_TEACHER", 12),
            max_expand_rounds: env_usize("NILO_V1_MAX_EXPAND_PER_TOPIC", 2),
            forever: env_bool("NILO_V1_FOREVER", false),
            sleep_seconds: env_u64("NILO_V1_SLEEP_SECONDS", 600),
            ollama_timeout_seconds: env_u64("NILO_V1_OLLAMA_TIMEOUT", 1800),
        }
    }

    pub fn run_main() {
        let config = load_config();
        println!("🧠 NILO module62 Dynamic Autonomous Teacher Loop");
        println!("project_root={}", config.project_root.display());
        println!("model_root={}", config.model_root.display());
        println!("brain_root={}", config.brain_root.display());
        println!("fixed_topics=false teacher_self_inventory=true forever={}", config.forever);

        loop {
            if let Err(e) = run_once(&config) {
                eprintln!("NILO_V1_ERROR: {}", e);
                let _ = append_jsonl(&config.brain_root.join("events.jsonl"), &format!("{{\"ts\":{},\"event\":\"error\",\"message\":\"{}\"}}", now(), json_escape(&e.to_string())));
            }
            if !config.forever { break; }
            println!("sleeping {} seconds...", config.sleep_seconds);
            thread::sleep(Duration::from_secs(config.sleep_seconds));
        }
    }


    pub fn spawn_background_if_enabled() {
        let enabled = env_bool("NILO_V1_DYNAMIC_TEACHER", false)
            || env_bool("NILO_DYNAMIC_TEACHER", false)
            || env_bool("NILO_AUTONOMOUS_TEACHER", false)
            || env_bool("NILO_LONGRUN", false);

        if !enabled {
            return;
        }

        let _ = thread::Builder::new()
            .name("nilo-module62-dynamic-autonomous-teacher".to_string())
            .spawn(|| {
                println!("🧠 NILO module62 dynamic autonomous teacher loop spawned in background");
                run_main();
            });
    }
}



include!("../../nilo-learning/src/modules/nilo_module67_sleep_meditation_lab_sandbox.rs");




include!("../../nilo-memory/src/modules/nilo_module75_wave_transformer_multimodal_io.rs");




include!("../../nilo-memory/src/modules/nilo_module85_tensor_wave_activation_layer.rs");




include!("../../nilo-models/src/modules/nilo_tool91_lora_finetune_gradient_core.rs");




include!("../../nilo-models/src/modules/nilo_v1_lora_runtime_ops.rs");

