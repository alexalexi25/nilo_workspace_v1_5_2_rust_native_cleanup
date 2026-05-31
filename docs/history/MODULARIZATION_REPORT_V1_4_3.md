# NILO Workspace v1.4.3 real module split

- Source used: legacy/full_project/src/main.rs
- Extracted top-level `pub mod ... { ... }` blocks: 57
- Preserved original runtime `main` in `apps/nilo-server/src/main.rs`.
- Module files are placed by responsibility under `memory/`, `dashboard/`, `ollama/`, `learning/`, `models/`, `runtime/`, and `modules/`.
- The app binary remains `nilo_system`; behavior should match the full v1.3.7 source while allowing gradual crate extraction.

This is a structural split, not a deletion: the full original source is preserved under `legacy/full_project/src/main.rs`.
