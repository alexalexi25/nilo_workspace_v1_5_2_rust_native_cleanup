pub mod nilo_autonomous_wave_research_module28 {
    use anyhow::Result;
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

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

    fn env_bool(key: &str, default: bool) -> bool {
        std::env::var(key)
            .ok()
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes"))
            .unwrap_or(default)
    }

    fn choose_sample_bytes(ram_mb: usize) -> usize {
        if ram_mb >= 128 * 1024 { 256 * 1024 * 1024 }
        else if ram_mb >= 48 * 1024 { 128 * 1024 * 1024 }
        else if ram_mb >= 24 * 1024 { 64 * 1024 * 1024 }
        else { 32 * 1024 * 1024 }
    }

    fn apply_true_full_tensor_defaults() {
        let cpus = logical_cpus();
        let ram_mb = total_ram_mb();
        let sample = choose_sample_bytes(ram_mb);
        let parallel = cpus.max(1).to_string();
        let topics = (cpus * 128).clamp(512, 8192).to_string();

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
        set_default("NILO_FORCE_CPU_SATURATION", "1");

        eprintln!(
            "[NiloModule28-TRUE-FULL-TENSOR] cpus={} ram={}MB sample={}MB topics/cycle={} tensor_records=ALL ram_target=90% cpu_target=95%",
            cpus,
            ram_mb,
            sample / 1024 / 1024,
            topics,
        );
    }

    fn spawn_cpu_saturator(stop: Arc<AtomicBool>) {
        if !env_bool("NILO_FORCE_CPU_SATURATION", true) { return; }
        let cpus = logical_cpus();
        let workers = cpus.saturating_sub(1).max(1);
        eprintln!("[NiloModule28-CPU-SATURATION] starting {} bounded compute workers", workers);
        for worker_id in 0..workers {
            let stop = Arc::clone(&stop);
            thread::spawn(move || {
                let mut state = 0.000_001_f32 + worker_id as f32;
                while !stop.load(Ordering::Relaxed) {
                    let start = Instant::now();
                    while start.elapsed() < Duration::from_millis(850) && !stop.load(Ordering::Relaxed) {
                        for i in 0..50_000 {
                            let x = state + i as f32 * 0.000_000_13;
                            state = (x.sin() * x.cos() + x.tan().atan()).fract();
                        }
                    }
                    thread::sleep(Duration::from_millis(20));
                }
                let _ = state;
            });
        }
    }

    pub fn run_autonomous(model_dir: &Path) -> Result<()> {
        apply_true_full_tensor_defaults();
        let stop = Arc::new(AtomicBool::new(false));
        spawn_cpu_saturator(Arc::clone(&stop));
        let result = super::nilo_autonomous_wave_research_module26::run_autonomous(model_dir);
        stop.store(true, Ordering::Relaxed);
        result
    }
}
