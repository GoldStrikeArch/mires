#![cfg_attr(not(all(target_arch = "wasm32", not(mires))), forbid(unsafe_code))]

use std::hint::black_box;
use yaml_rust2::{YamlEmitter, YamlLoader};

const SAMPLE_YAML: &str = r#"---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: mires-edge-gateway
  namespace: production
  labels:
    app: gateway
    tier: frontend
    region: eu-west-1
spec:
  replicas: 6
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxSurge: 2
      maxUnavailable: 1
  template:
    metadata:
      annotations:
        summary: "Edge gateway — café résumé 東京"
        prometheus.io/scrape: "true"
        prometheus.io/port: "9090"
    spec:
      containers:
        - name: gateway
          image: ghcr.io/mires/gateway:0.6.1
          ports:
            - containerPort: 8080
              protocol: TCP
            - containerPort: 8443
              protocol: TCP
          env:
            - name: LOG_LEVEL
              value: info
            - name: MAX_CONCURRENCY
              value: "256"
            - name: FEATURE_FLAGS
              value: "pod-chunks,fat-str,native-vec"
          resources:
            limits:
              cpu: "2000m"
              memory: "4Gi"
            requests:
              cpu: "500m"
              memory: "1Gi"
        - name: sidecar-metrics
          image: ghcr.io/mires/metrics:1.2.0
          ports:
            - containerPort: 9090
          args:
            - "--interval=15s"
            - "--retention=24h"
            - "--format=openmetrics"
---
pipeline:
  name: release-verification
  defaults: &default_env
    opt_level: 3
    witness_check: true
    timeout_sec: 120
  stages:
    - name: build
      config: *default_env
      commands:
        - "cargo build --release --locked"
        - "scripts/build_sysroot.sh"
    - name: test
      config: *default_env
      matrix:
        profiles: [dev, release-size, release-balanced, release-speed]
        engines: [node, bun, deno]
      description: |
        Multi-line block scalar verifying YAML block folding,
        indentation preservation, and UTF-8 scanning across
        real-world Kubernetes and CI pipeline descriptors.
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
    let docs = YamlLoader::load_from_str(black_box(SAMPLE_YAML)).expect("valid YAML");
    let mut out = String::with_capacity(SAMPLE_YAML.len() * 2);
    let mut replicas = 0u32;
    for doc in &docs {
        if let Some(r) = doc["spec"]["replicas"].as_i64() {
            replicas = replicas.wrapping_add(r as u32);
        }
        let mut emitter = YamlEmitter::new(&mut out);
        emitter.dump(doc).expect("emit YAML");
        out.push('\n');
    }
    fnv1a_u32(out.as_bytes())
        .wrapping_add((docs.len() as u32).wrapping_mul(97))
        .wrapping_add(replicas.wrapping_mul(13))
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
