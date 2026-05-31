pub mod nilo_autonomous_wave_research_module27 {
    use anyhow::Result;
    use std::path::Path;

    fn set_default(key: &str, value: &str) {
        if std::env::var_os(key).is_none() {
            std::env::set_var(key, value);
        }
    }

    fn logical_cpus() -> usize {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    }

    fn total_ram_mb() -> usize {
        std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| {
                s.lines().find(|l| l.starts_with("MemTotal:")).and_then(|l| {
                    l.split_whitespace().nth(1).and_then(|kb| kb.parse::<usize>().ok()).map(|kb| kb / 1024)
                })
            })
            .unwrap_or(64 * 1024)
    }

    fn choose_sample_bytes(ram_mb: usize) -> usize {
        if ram_mb >= 128 * 1024 { 128 * 1024 * 1024 }
        else if ram_mb >= 48 * 1024 { 64 * 1024 * 1024 }
        else if ram_mb >= 24 * 1024 { 32 * 1024 * 1024 }
        else { 16 * 1024 * 1024 }
    }

    fn apply_auto_aggressive_defaults() {
        let cpus = logical_cpus();
        let ram_mb = total_ram_mb();
        let sample = choose_sample_bytes(ram_mb);
        let parallel = cpus.max(1).to_string();
        let topics = (cpus * 64).clamp(256, 4096).to_string();

        set_default("NILO_AUTO_AGGRESSIVE", "1");
        set_default("NILO_FULL_TENSOR_SWEEP", "1");
        set_default("NILO_RAM_UTIL", "0.90");
        set_default("NILO_CPU_UTIL", "0.95");
        set_default("NILO_TENSOR_SAMPLE_BYTES", &sample.to_string());
        set_default("NILO_PARALLEL_TENSORS", &parallel);
        set_default("NILO_TOPICS_PER_CYCLE", &topics);
        set_default("NILO_MAX_TENSOR_RECORDS_PER_CYCLE", "0");
        set_default("NILO_FORCE_WORKLOAD", "1");
        set_default("NILO_FOREVER", "1");
        set_default("NILO_AUTO_SLEEP_SECS", "0");
        set_default("NILO_RESCAN_EVERY", "1");
        set_default("NILO_TARGET_INDEPENDENCE", "0.95");
        set_default("RAYON_NUM_THREADS", &parallel);

        eprintln!(
            "[NiloModule27-AUTO-AGGRESSIVE] cpus={} ram={}MB sample={}MB topics/cycle={} tensor_records=ALL ram_target=90% cpu_target=95%",
            cpus,
            ram_mb,
            sample / 1024 / 1024,
            topics,
        );
    }

    pub fn run_autonomous(model_dir: &Path) -> Result<()> {
        apply_auto_aggressive_defaults();
        super::nilo_autonomous_wave_research_module26::run_autonomous(model_dir)
    }
}
