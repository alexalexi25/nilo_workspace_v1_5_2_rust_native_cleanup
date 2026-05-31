# NILO v1.3.6 Resonance Memory DB + build fix

## Fixed
- Fixed `cannot find function command_exists in this scope` in the sleep/meditation Ollama path by calling the crate-level helper explicitly.

## Added
- Added `nilo_v1_resonance_memory_db`.
- Stores memory as `WavePatternRecord` with amplitude, phase, energy, quality and metadata.
- Provides text-to-wave indexing, dedupe by stable content hash, compaction, source quality scoring and amplitude/phase resonance query.
- Bootstraps automatically under:
  `model_dir/nilo_wave_brain/resonance_memory_db/`
- Imports existing NILO wave/memory/tensor json/jsonl files into the resonance database.

## Runtime knobs
- `NILO_RESONANCE_DB_IMPORT=0` disables automatic import.
- `NILO_RESONANCE_DB_DIM=256` controls wave pattern dimension.
- `NILO_RESONANCE_IMPORT_LINES_PER_FILE=5000` limits scan lines per source file.
- `NILO_RESONANCE_IMPORT_MAX_PER_FILE=512` limits inserted records per file.
