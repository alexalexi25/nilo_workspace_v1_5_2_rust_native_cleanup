#![allow(unused)]
#![allow(dead_code)]

pub use nilo_core::{command_exists, env_usize, env_bool, env_string};

use anyhow::Result;
use axum::{routing::{post, get}, extract::{State, Json}, Router};
use candle_core::{DType, Device, Tensor, Shape, Module, IndexOp, Var as Variable};
use safetensors::tensor::SafeTensors;
use candle_nn::{VarBuilder, VarMap, LayerNorm, Linear, init, ops};
use candle_transformers::models::llama::{Llama, Cache, Config as LlamaConfig};
use candle_transformers::models::{qwen2, gemma2, phi3, whisper, quantized_llama};
use chrono;
use fxhash;
use libc::{self, };
use memmap2::MmapMut;
use rand::Rng;
use rand::distributions::{Distribution, WeightedIndex};
use rustfft::{FftPlanner, num_complex::Complex};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json;
use std::collections::{HashMap, HashSet, VecDeque, BinaryHeap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write, Read, BufReader};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use syn::{self, visit::{self, Visit}, File as SynFile};
use tokenizers::Tokenizer;
use wasmtime::{Engine, Module as WasmModule, Store, Instance};
use std::thread;
use walkdir::WalkDir;
use tokio::sync::mpsc;


include!("engine_core.rs");
include!("engine_modules.rs");
