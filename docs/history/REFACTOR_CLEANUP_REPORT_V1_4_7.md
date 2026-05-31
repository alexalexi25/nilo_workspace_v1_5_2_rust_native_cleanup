# NILO Workspace v1.4.7 cleanup report

## انجام شد

- نسخه workspace به `1.4.7` تغییر کرد.
- فایل legacy خراب از مسیر Rust build خارج شد: `apps/nilo-server/src/legacy/main_pre_v1_4_5.rs.disabled`
- `apps/nilo-server/src/main.rs` فقط launcher باقی ماند.
- `nilo-runtime` همچنان runtime اصلی را نگه می‌دارد و crateهای boundary (`nilo-memory`, `nilo-ollama`, `nilo-models`, `nilo-learning`, `nilo-reasoning`, `nilo-dashboard`) به آن متصل هستند.
- اسکریپت اعتبارسنجی اضافه شد: `scripts/validate_workspace.sh`

## چک‌های استاتیک

- runtime include count: 58
- missing include path: 0

```json
{
  "missing_includes": [],
  "stats": {
    "command_exists": {
      "count": 173,
      "files": [
        "crates/nilo-ollama/src/lib.rs",
        "crates/nilo-runtime/src/lib.rs",
        "crates/nilo-runtime/src/modules/models/nilo_module32_gpu_transformer_production.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_module75_wave_transformer_multimodal_io.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_wave_brain_production_module21.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_v1_tensor_wave_iterative_consensus_core.rs",
        "crates/nilo-runtime/src/modules/learning/nilo_module67_sleep_meditation_lab_sandbox.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_app_manager_module45.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module36_production_core_1_to_3.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_archive_runtime_module12.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_executable_v9.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_archive_runtime_v8.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_production_activation_v3.rs",
        "crates/nilo-runtime/src/modules/ollama/nilo_module49_autonomous_multibrain_os.rs",
        "crates/nilo-runtime/src/modules/ollama/nilo_module64_infinite_autonomous_teacher_transfer.rs",
        "crates/nilo-core/src/lib.rs",
        "legacy/full_project/src/main.rs"
      ]
    },
    "env_bool": {
      "count": 197,
      "files": [
        "crates/nilo-runtime/src/lib.rs",
        "crates/nilo-runtime/src/modules/models/nilo_v1_lora_runtime_ops.rs",
        "crates/nilo-runtime/src/modules/models/nilo_tool91_lora_finetune_gradient_core.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_module75_wave_transformer_multimodal_io.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_autonomous_wave_research_module28.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_autonomous_wave_research_module26.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_v1_resonance_memory_db.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_frequency_wave_brain_core.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_v1_tensor_wave_iterative_consensus_core.rs",
        "crates/nilo-runtime/src/modules/learning/nilo_module67_sleep_meditation_lab_sandbox.rs",
        "crates/nilo-runtime/src/modules/learning/nilo_v1_self_reasoning_learning_core.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module53_hich_fusion_layer.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module48_full_hardware_archive_ingestion.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module35_production_7_to_10.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module31_production_reality.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_restored_comment_runtime_module30.rs",
        "crates/nilo-runtime/src/modules/ollama/nilo_module64_infinite_autonomous_teacher_transfer.rs",
        "crates/nilo-runtime/src/modules/dashboard/nilo_v1_live_runtime_dashboard.rs",
        "crates/nilo-core/src/lib.rs",
        "legacy/full_project/src/main.rs"
      ]
    },
    "env_usize": {
      "count": 203,
      "files": [
        "crates/nilo-runtime/src/lib.rs",
        "crates/nilo-runtime/src/modules/models/nilo_tool91_lora_finetune_gradient_core.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_module75_wave_transformer_multimodal_io.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_autonomous_wave_research_module26.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_v1_resonance_memory_db.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_frequency_wave_brain_core.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_v1_tensor_wave_iterative_consensus_core.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_v1_wave_cognitive_core.rs",
        "crates/nilo-runtime/src/modules/learning/nilo_module67_sleep_meditation_lab_sandbox.rs",
        "crates/nilo-runtime/src/modules/learning/nilo_v1_self_reasoning_learning_core.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_app_manager_module45.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module37_production_parts_4_5.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module35_production_7_to_10.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module31_production_reality.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_restored_comment_runtime_module30.rs",
        "crates/nilo-runtime/src/modules/ollama/nilo_module64_infinite_autonomous_teacher_transfer.rs",
        "crates/nilo-core/src/lib.rs",
        "legacy/full_project/src/main.rs"
      ]
    },
    "nilo-rust-native": {
      "count": 192,
      "files": [
        "crates/nilo-runtime/src/lib.rs",
        "crates/nilo-runtime/src/modules/models/nilo_v1_lora_runtime_ops.rs",
        "crates/nilo-runtime/src/modules/models/nilo_tool91_lora_finetune_gradient_core.rs",
        "crates/nilo-runtime/src/modules/models/nilo_module32_gpu_transformer_production.rs",
        "crates/nilo-runtime/src/modules/learning/nilo_module67_sleep_meditation_lab_sandbox.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module48_full_hardware_archive_ingestion.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_app_manager_module45.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module43_gap_completed_integrator.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module41_production_final_gate.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module36_production_core_1_to_3.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module31_production_reality.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module18_full_production.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module17_production_ops.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_production_module16.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_native_ops_module15.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_archive_runtime_module12.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_executable_v9.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_archive_runtime_v8.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_archive_runtime_v5.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_archive_completion_v4.rs"
      ]
    },
    "module": {
      "count": 784,
      "files": [
        "crates/nilo-runtime/src/lib.rs",
        "crates/nilo-runtime/src/modules/models/nilo_v1_lora_runtime_ops.rs",
        "crates/nilo-runtime/src/modules/models/nilo_tool91_lora_finetune_gradient_core.rs",
        "crates/nilo-runtime/src/modules/models/nilo_module32_gpu_transformer_production.rs",
        "crates/nilo-runtime/src/modules/models/nilo_native_vision_module14.rs",
        "crates/nilo-runtime/src/modules/models/nilo_native_gptoss_module13.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_module85_tensor_wave_activation_layer.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_module75_wave_transformer_multimodal_io.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_module61_native_flux_visual_wave.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_autonomous_wave_research_module28.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_autonomous_wave_research_module27.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_autonomous_wave_research_module26.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_autonomous_wave_research_module25.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_wave_brain_production_module21.rs",
        "crates/nilo-runtime/src/modules/memory/nilo_v1_tensor_wave_iterative_consensus_core.rs",
        "crates/nilo-runtime/src/modules/learning/nilo_module67_sleep_meditation_lab_sandbox.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module56_longrun_multimodal_io.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module34_distributed_multimodal_real.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module54_completion_finalizer.rs",
        "crates/nilo-runtime/src/modules/runtime/nilo_module53_hich_fusion_layer.rs"
      ]
    },
    "Tool91": {
      "count": 28,
      "files": [
        "crates/nilo-runtime/src/modules/models/nilo_tool91_lora_finetune_gradient_core.rs",
        "legacy/full_project/src/main.rs"
      ]
    },
    "Tool92": {
      "count": 40,
      "files": [
        "crates/nilo-runtime/src/modules/models/nilo_v1_lora_runtime_ops.rs",
        "legacy/full_project/src/main.rs"
      ]
    },
    "TODO": {
      "count": 0,
      "files": []
    },
    "todo!": {
      "count": 0,
      "files": []
    },
    "unimplemented!": {
      "count": 2,
      "files": [
        "crates/nilo-runtime/src/modules/runtime/nilo_restored_comment_runtime_module30.rs",
        "legacy/full_project/src/main.rs"
      ]
    },
    "panic!": {
      "count": 2,
      "files": [
        "crates/nilo-runtime/src/modules/runtime/nilo_restored_comment_runtime_module30.rs",
        "legacy/full_project/src/main.rs"
      ]
    }
  }
}
```

## نکته مهم

در این محیط `cargo` نصب نیست، بنابراین تست قطعی کامپایل باید روی سرور انجام شود. دستور پیشنهادی:

```bash
./scripts/validate_workspace.sh
```

اگر فقط کامپایل می‌خواهی:

```bash
cargo check --workspace
```
