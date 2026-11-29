#![cfg_attr(not(all(target_arch = "wasm32", not(mires))), forbid(unsafe_code))]

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::hint::black_box;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Package {
    name: String,
    version: String,
    edition: String,
    authors: Vec<String>,
    keywords: Vec<String>,
    publish: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DepSpec {
    version: String,
    #[serde(default)]
    features: Vec<String>,
    #[serde(default)]
    default_features: Option<bool>,
    #[serde(default)]
    optional: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BinTarget {
    name: String,
    path: String,
    #[serde(default)]
    required_features: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ProfileCfg {
    opt_level: u8,
    lto: String,
    codegen_units: u16,
    debug: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Metadata {
    port: u16,
    ratio: f64,
    notes: String,
    raw_path: String,
    nested: Nested,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Nested {
    flag: bool,
    tag: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Manifest {
    package: Package,
    #[serde(default)]
    dependencies: BTreeMap<String, DepSpec>,
    #[serde(default)]
    bin: Vec<BinTarget>,
    #[serde(default)]
    profile: BTreeMap<String, ProfileCfg>,
    metadata: Metadata,
}

const SAMPLE_TOML: &str = r#"
# Representative Cargo-style TOML workspace manifest (exercises fat_str = true)
[package]
name = "mires-bench-app"
version = "0.6.1"
edition = "2024"
authors = ["Alice <alice@example.com>", "Bob <bob@example.com>", "Carol <carol@example.com>"]
keywords = ["compiler", "javascript", "mir", "rust", "optimizer"]
publish = false

[dependencies]
serde = { version = "1.0.229", features = ["derive", "alloc"] }
serde_json = { version = "1.0.154", features = ["std"] }
toml = { version = "1.2.3", optional = true }
regex = { version = "1.13.2", default_features = false, features = ["std", "perf", "unicode"] }
pulldown-cmark = { version = "0.13.6", default_features = false, features = ["html"] }
yaml-rust2 = { version = "0.10.4" }
encoding_rs = { version = "0.8.44" }
bytes = { version = "1.12.2", features = ["std"] }
memchr = { version = "2.7.6" }
indexmap = { version = "2.9.0", features = ["serde"] }

[[bin]]
name = "app-server"
path = "src/bin/server.rs"
required_features = ["std"]

[[bin]]
name = "app-cli"
path = "src/bin/cli.rs"

[[bin]]
name = "app-worker"
path = "src/bin/worker.rs"
required_features = ["std", "serde"]

[profile.release]
opt_level = 3
lto = "thin"
codegen_units = 1
debug = false

[profile.dev]
opt_level = 0
lto = "off"
codegen_units = 16
debug = true

[metadata]
port = 8_080
ratio = 0.75
notes = """
line one: café \u00e9
line two: \U0001F980 mires fat_str benchmark"""
raw_path = 'C:\Users\mires\bench\Cargo.toml'
nested.flag = true
nested.tag = "dotted-key-section"
"#;

fn fnv1a_u32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

pub fn run_once() -> u32 {
    let mut manifest: Manifest = toml::from_str(black_box(SAMPLE_TOML)).expect("valid TOML");
    manifest.metadata.port = manifest.metadata.port.wrapping_add(1);
    let dep_count = manifest.dependencies.len() as u32;
    let out = toml::to_string(&manifest).expect("serialize TOML");
    fnv1a_u32(out.as_bytes()).wrapping_add(dep_count.wrapping_mul(131))
}

pub fn run_iters(iters: u32) -> u32 {
    let mut acc: u32 = 0;
    for i in 0..iters {
        acc = acc.wrapping_add(run_once() ^ i);
    }
    black_box(acc)
}

#[cfg(mires)]
#[mires::js_export(raw)]
pub fn bench_checksum() -> u32 {
    run_once()
}

#[cfg(mires)]
#[mires::js_export(raw)]
pub fn bench_run(iters: u32) -> u32 {
    run_iters(iters)
}

#[cfg(all(target_arch = "wasm32", not(mires)))]
#[unsafe(no_mangle)]
pub extern "C" fn bench_checksum() -> u32 {
    run_once()
}

#[cfg(all(target_arch = "wasm32", not(mires)))]
#[unsafe(no_mangle)]
pub extern "C" fn bench_run(iters: u32) -> u32 {
    run_iters(iters)
}
