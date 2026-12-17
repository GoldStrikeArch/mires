#![forbid(unsafe_code)]
#![deny(warnings)]

use std::collections::{BTreeSet, HashMap, HashSet};
use std::env;
use std::hint::black_box;
use std::time::Instant;

use ffi_core::{
    btreeset_i32_parity, eval_and_roundtrip_expr, hashmap_struct_parity, hashset_str_parity,
    roundtrip_tree, roundtrip_user, Address, ExprTree, Priority, TreeNode, UserRecord,
    ValidationError,
};

fn fnv1a_step(mut h: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn make_expr_tree(depth: u32) -> ExprTree {
    if depth == 0 {
        ExprTree::Add(
            Box::new(ExprTree::Var("x".to_owned())),
            Box::new(ExprTree::Lit(7)),
        )
    } else if depth.is_multiple_of(2) {
        ExprTree::Let {
            name: "x".to_owned(),
            val: Box::new(ExprTree::Add(
                Box::new(ExprTree::Lit(depth as i32)),
                Box::new(ExprTree::Var("x".to_owned())),
            )),
            body: Box::new(make_expr_tree(depth - 1)),
        }
    } else {
        ExprTree::Add(
            Box::new(ExprTree::Neg(Box::new(ExprTree::Lit((depth as i32) * 3)))),
            Box::new(make_expr_tree(depth - 1)),
        )
    }
}

fn make_tree_node(depth: u32) -> TreeNode {
    if depth == 0 {
        TreeNode {
            label: "leaf".to_owned(),
            next: None,
            children: Vec::new(),
        }
    } else {
        TreeNode {
            label: format!("n{depth}"),
            next: Some(Box::new(TreeNode {
                label: format!("s{depth}"),
                next: None,
                children: Vec::new(),
            })),
            children: vec![make_tree_node(depth - 1), make_tree_node(depth - 1)],
        }
    }
}

fn ffi_core_once() -> u32 {
    let mut h: u32 = 0x811c_9dc5;

    // 1. Nested struct + enum + Option + Vec + Result
    let user = UserRecord {
        user_id: 42,
        display_name: "Alice".to_owned(),
        account_kind: "admin".to_owned(),
        priority: Priority::High,
        home_address: Address {
            street_name: "10 Downing St".to_owned(),
            postal_code: Some("SW1A".to_owned()),
            country_iso: "gb".to_owned(),
        },
        backup_address: Some(Address {
            street_name: "221B Baker St".to_owned(),
            postal_code: None,
            country_iso: "uk".to_owned(),
        }),
        tags: vec!["core".to_owned(), "bench".to_owned()],
        score_result: Ok(90),
    };
    let out_user = roundtrip_user(black_box(user));
    h = h.wrapping_add(out_user.user_id);
    h = fnv1a_step(h, out_user.display_name.as_bytes());
    h = fnv1a_step(h, out_user.home_address.country_iso.as_bytes());
    h = h.wrapping_add(out_user.tags.len() as u32);
    if let Ok(sc) = out_user.score_result {
        h = h.wrapping_add(sc as u32);
    }

    // 2. Recursive Box<ExprTree>
    let (eval_res, expr_back) = eval_and_roundtrip_expr(black_box(make_expr_tree(6)));
    h = h.wrapping_add((eval_res as u32) ^ ((eval_res >> 32) as u32));
    if let ExprTree::Let { name, .. } = expr_back {
        h = fnv1a_step(h, name.as_bytes());
    }

    // 3. Recursive Option<Box<TreeNode>> + Vec<TreeNode>
    let (node_count, tree_back) = roundtrip_tree(black_box(make_tree_node(3)));
    h = h.wrapping_add(node_count.wrapping_mul(17));
    h = fnv1a_step(h, tree_back.label.as_bytes());

    // 4. HashMap<String, ValidationError>
    let mut map = HashMap::new();
    map.insert(
        "alpha".to_owned(),
        ValidationError {
            error_code: 400,
            detail_msg: "bad".to_owned(),
        },
    );
    map.insert(
        "beta".to_owned(),
        ValidationError {
            error_code: 404,
            detail_msg: "missing".to_owned(),
        },
    );
    let out_map = hashmap_struct_parity(
        black_box(map),
        "gamma".to_owned(),
        422,
        "invalid".to_owned(),
    );
    h = h.wrapping_add((out_map.len() as u32).wrapping_mul(29));
    if let Some(g) = out_map.get("gamma") {
        h = h.wrapping_add(g.error_code);
        h = fnv1a_step(h, g.detail_msg.as_bytes());
    }

    // 5. HashSet<String> + BTreeSet<i32>
    let mut sset = HashSet::new();
    sset.insert("rust".to_owned());
    sset.insert("js".to_owned());
    let out_sset = hashset_str_parity(black_box(sset), "mires".to_owned());
    h = h.wrapping_add(out_sset.len() as u32);

    let mut iset = BTreeSet::new();
    for v in [3, 1, 4, 1, 5, 9, 2, 6] {
        iset.insert(v);
    }
    let out_iset = btreeset_i32_parity(black_box(iset));
    for v in out_iset {
        h = h.wrapping_mul(31).wrapping_add(v as u32);
    }

    // 6. Callback pipeline equivalent (seed=10, +7, *3+1, +tag.len(), +10, *2)
    let mut acc = 10i32.wrapping_add(7);
    acc = acc.wrapping_mul(3).wrapping_add(1);
    let tag = format!("after-transform:{acc}");
    acc = acc.wrapping_add(tag.len() as i32);
    acc = acc.wrapping_add(10);
    acc = acc.wrapping_mul(2);
    h ^ (acc as u32).wrapping_mul(0x9e37_79b9)
}

fn ffi_core_iters(iters: u32) -> u32 {
    let mut acc = 0u32;
    for i in 0..iters {
        acc = acc.wrapping_add(ffi_core_once() ^ i);
    }
    black_box(acc)
}

fn run_workload_once(name: &str) -> u32 {
    match name {
        "serde_json" => bench_serde_json::run_once(),
        "pulldown-cmark" => bench_pulldown_cmark::run_once(),
        "regex" => bench_regex::run_once(),
        "toml" => bench_toml::run_once(),
        "yaml-rust2" => bench_yaml_rust2::run_once(),
        "encoding_rs" => bench_encoding_rs::run_once(),
        "bytes" => bench_bytes::run_once(),
        "flate2" => bench_flate2::run_once(),
        "url" => bench_url::run_once(),
        "sha2" => bench_sha2::run_once(),
        "rustfft" => bench_rustfft::run_once(),
        "sqlparser" => bench_sqlparser::run_once(),
        "chacha20poly1305" => bench_chacha20poly1305::run_once(),
        "dioxus" => bench_dioxus::run_once(),
        "leptos" => bench_leptos::run_once(),
        "ffi-core" => ffi_core_once(),
        other => panic!("unknown workload: {other}"),
    }
}

fn run_workload_iters(name: &str, iters: u32) -> u32 {
    match name {
        "serde_json" => bench_serde_json::run_iters(iters),
        "pulldown-cmark" => bench_pulldown_cmark::run_iters(iters),
        "regex" => bench_regex::run_iters(iters),
        "toml" => bench_toml::run_iters(iters),
        "yaml-rust2" => bench_yaml_rust2::run_iters(iters),
        "encoding_rs" => bench_encoding_rs::run_iters(iters),
        "bytes" => bench_bytes::run_iters(iters),
        "flate2" => bench_flate2::run_iters(iters),
        "url" => bench_url::run_iters(iters),
        "sha2" => bench_sha2::run_iters(iters),
        "rustfft" => bench_rustfft::run_iters(iters),
        "sqlparser" => bench_sqlparser::run_iters(iters),
        "chacha20poly1305" => bench_chacha20poly1305::run_iters(iters),
        "dioxus" => bench_dioxus::run_iters(iters),
        "leptos" => bench_leptos::run_iters(iters),
        "ffi-core" => ffi_core_iters(iters),
        other => panic!("unknown workload: {other}"),
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "usage: bench_native <workload> [warmup_samples] [measured_samples] [batch_iters]"
        );
        std::process::exit(2);
    }
    let workload = &args[1];
    let warmup: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    let samples: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(9);
    let batch: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(50);

    let checksum = run_workload_once(workload);
    for _ in 0..warmup {
        let _ = black_box(run_workload_iters(workload, batch));
    }
    let mut batch_checksum = 0u32;
    let mut per_iter_ms = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        batch_checksum = run_workload_iters(workload, batch);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        per_iter_ms.push(elapsed_ms / f64::from(batch));
    }
    let mut sorted = per_iter_ms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = percentile(&sorted, 0.5);
    let p95 = percentile(&sorted, 0.95);
    let ops_per_sec = if median > 0.0 { 1000.0 / median } else { 0.0 };

    println!(
        "{{\"workload\":\"{workload}\",\"checksum\":{checksum},\"batch_checksum\":{batch_checksum},\"batch_iters\":{batch},\"median_ms\":{median:.6},\"p95_ms\":{p95:.6},\"ops_per_sec\":{ops_per_sec:.2}}}"
    );
}
