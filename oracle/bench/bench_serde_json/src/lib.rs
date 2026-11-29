#![cfg_attr(not(all(target_arch = "wasm32", not(mires))), forbid(unsafe_code))]

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::hint::black_box;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Service {
    id: u32,
    name: String,
    region: String,
    healthy: bool,
    latency_ms: f64,
    replicas: u16,
    tags: Vec<String>,
    limits: BTreeMap<String, u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ClusterSnapshot {
    cluster: String,
    generation: u64,
    notes: String,
    services: Vec<Service>,
}

const SAMPLE_JSON: &str = r#"{
  "cluster": "prod-eu-west-1",
  "generation": 4829104,
  "notes": "Scheduled rollout — café résumé 東京 \u2713",
  "services": [
    {"id":101,"name":"api-gateway","region":"eu-west-1a","healthy":true,"latency_ms":4.25,"replicas":6,"tags":["edge","tls","http3"],"limits":{"cpu_m":2000,"mem_mb":4096}},
    {"id":102,"name":"auth-signer","region":"eu-west-1b","healthy":true,"latency_ms":1.75,"replicas":4,"tags":["security","jwt","ed25519"],"limits":{"cpu_m":1500,"mem_mb":2048}},
    {"id":103,"name":"billing-ledger","region":"eu-west-1c","healthy":true,"latency_ms":12.5,"replicas":3,"tags":["payments","acid"],"limits":{"cpu_m":4000,"mem_mb":8192}},
    {"id":104,"name":"search-indexer","region":"eu-west-1a","healthy":false,"latency_ms":48.125,"replicas":8,"tags":["search","bm25","unicode"],"limits":{"cpu_m":8000,"mem_mb":16384}},
    {"id":105,"name":"media-transcoder","region":"eu-west-1b","healthy":true,"latency_ms":91.0,"replicas":5,"tags":["video","av1","batch"],"limits":{"cpu_m":6000,"mem_mb":12288}},
    {"id":106,"name":"session-cache","region":"eu-west-1c","healthy":true,"latency_ms":0.625,"replicas":12,"tags":["redis","hot","lru"],"limits":{"cpu_m":2000,"mem_mb":32768}},
    {"id":107,"name":"event-router","region":"eu-west-1a","healthy":true,"latency_ms":3.125,"replicas":6,"tags":["kafka","fanout","async"],"limits":{"cpu_m":3000,"mem_mb":6144}},
    {"id":108,"name":"metrics-ingestor","region":"eu-west-1b","healthy":true,"latency_ms":6.875,"replicas":4,"tags":["prom","tsdb","otlp"],"limits":{"cpu_m":4000,"mem_mb":8192}},
    {"id":109,"name":"feature-flags","region":"eu-west-1c","healthy":true,"latency_ms":0.875,"replicas":3,"tags":["config","fast"],"limits":{"cpu_m":500,"mem_mb":1024}},
    {"id":110,"name":"webhook-dispatcher","region":"eu-west-1a","healthy":true,"latency_ms":19.5,"replicas":5,"tags":["outbound","retry","hmac"],"limits":{"cpu_m":1000,"mem_mb":2048}},
    {"id":111,"name":"audit-archiver","region":"eu-west-1b","healthy":true,"latency_ms":27.25,"replicas":2,"tags":["compliance","w3c"],"limits":{"cpu_m":2000,"mem_mb":4096}},
    {"id":112,"name":"geo-resolver","region":"eu-west-1c","healthy":true,"latency_ms":2.0,"replicas":4,"tags":["geoip","edge","cache"],"limits":{"cpu_m":1000,"mem_mb":2048}}
  ]
}"#;

fn fnv1a_u32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

pub fn run_once() -> u32 {
    let mut snap: ClusterSnapshot =
        serde_json::from_str(black_box(SAMPLE_JSON)).expect("valid JSON");
    snap.generation = snap.generation.wrapping_add(1);
    let mut healthy_replicas: u32 = 0;
    for svc in &mut snap.services {
        if svc.healthy {
            healthy_replicas = healthy_replicas.wrapping_add(u32::from(svc.replicas));
            svc.replicas = svc.replicas.wrapping_add(1);
        }
    }
    let out = serde_json::to_string(&snap).expect("serialize JSON");
    fnv1a_u32(out.as_bytes()).wrapping_add(healthy_replicas.wrapping_mul(31))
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
