#![allow(unused)]
#![allow(dead_code)]

pub use nilo_core::{command_exists, ensure_dir, env_bool, env_string, env_usize, safe_name};

mod engine;

pub use engine::run;

pub fn runtime_status() -> &'static str {
    "nilo-runtime engine active"
}
