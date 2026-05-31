# NILO v1.3.5 Ollama multi-model fix

- Default teacher transfer mode changed from sequential-one-by-one to all-teachers-consensus.
- `NILO_V1_SEQUENTIAL_TEACHER=1` still enables old one-by-one draining.
- All Ollama models from `ollama list` are discovered and preloaded by default with `OLLAMA_KEEP_ALIVE=-1`.
- `NILO_V1_PRELOAD_OLLAMA=0` disables preloading.
- BackendResolver now tries all Ollama models if `NILO_OLLAMA_MODEL` is not explicitly set.
- Sleep/lab teacher calls now aggregate all available Ollama teachers instead of returning the first successful answer.
- Non-uppercase embedded tool constants renamed to remove compile warnings.

Note: Ollama itself may still keep only one model resident if RAM/VRAM policy forces eviction. This patch makes NILO call and use all models; simultaneous residency depends on Ollama and system memory.
