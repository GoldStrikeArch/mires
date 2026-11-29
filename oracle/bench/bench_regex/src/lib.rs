#![cfg_attr(not(all(target_arch = "wasm32", not(mires))), forbid(unsafe_code))]

use regex::Regex;
use std::hint::black_box;
use std::sync::OnceLock;

const SAMPLE_LOG: &str = "\
2026-11-29T10:01:12Z 10.24.8.14 GET /api/v2/users/alice_99/profile 200 4.21ms ua=\"Mozilla/5.0 (Café-Client)\"
2026-11-29T10:01:13Z 192.168.4.51 POST /api/v2/orders/98412/confirm 201 18.75ms ua=\"OrderBot/2.1 東京\"
2026-11-29T10:01:14Z 172.16.0.99 DELETE /api/v2/sessions/sess_ab12cd34 204 1.08ms ua=\"MobileApp/4.0\"
2026-11-29T10:01:15Z 10.24.8.15 GET /api/v2/search?q=résumé+compiler 200 32.40ms ua=\"SearchProbe/1.3\"
2026-11-29T10:01:16Z 10.24.9.201 PUT /api/v2/webhooks/hook_7788 502 104.50ms ua=\"HookRelay/3.0\"
2026-11-29T10:01:17Z 192.168.4.52 GET /healthz/ready 200 0.35ms ua=\"kube-probe/1.31\"
2026-11-29T10:01:18Z 172.16.1.12 POST /api/v2/tokens/refresh 401 2.90ms ua=\"EdgeWorker/1.9\"
2026-11-29T10:01:19Z 10.24.8.14 GET /api/v2/users/bob_42/settings 200 5.10ms ua=\"Mozilla/5.0 (Über)\"
2026-11-29T10:01:20Z 10.24.10.77 PATCH /api/v2/flags/flag_fast_path 200 3.77ms ua=\"AdminCLI/0.9\"
2026-11-29T10:01:21Z 192.168.5.18 GET /api/v2/reports/2026-11-monthly 200 61.80ms ua=\"Analytics/5.2\"
2026-11-29T10:01:22Z 172.16.2.44 POST /api/v2/events/batch 202 9.45ms ua=\"Telemetry/2.4\"
2026-11-29T10:01:23Z 10.24.8.16 GET /api/v2/users/charlie_7/audit 403 1.95ms ua=\"AuditTool/1.0\"
2026-11-29T10:01:24Z 10.24.8.14 GET /api/v2/users/alice_99/profile 200 3.88ms ua=\"Mozilla/5.0 (Café-Client)\"
2026-11-29T10:01:25Z 192.168.4.51 POST /api/v2/orders/98413/confirm 201 16.20ms ua=\"OrderBot/2.1 東京\"
2026-11-29T10:01:26Z 172.16.0.99 DELETE /api/v2/sessions/sess_ef56gh78 204 0.99ms ua=\"MobileApp/4.0\"
2026-11-29T10:01:27Z 10.24.8.15 GET /api/v2/search?q=naïve+unicode 200 28.15ms ua=\"SearchProbe/1.3\"
2026-11-29T10:01:28Z 10.24.9.201 PUT /api/v2/webhooks/hook_7789 500 88.00ms ua=\"HookRelay/3.0\"
2026-11-29T10:01:29Z 192.168.4.52 GET /healthz/live 200 0.28ms ua=\"kube-probe/1.31\"
2026-11-29T10:01:30Z 172.16.1.12 POST /api/v2/tokens/issue 200 4.65ms ua=\"EdgeWorker/1.9\"
2026-11-29T10:01:31Z 10.24.8.14 GET /api/v2/users/diana_11/invoices 200 11.40ms ua=\"Mozilla/5.0 (Über)\"
";

struct Compiled {
    access: Regex,
    ip: Regex,
    unicode_word: Regex,
}

fn patterns() -> &'static Compiled {
    static PATS: OnceLock<Compiled> = OnceLock::new();
    PATS.get_or_init(|| Compiled {
        access: Regex::new(
            r"(?P<method>GET|POST|PUT|PATCH|DELETE) (?P<path>/[^\s]+) (?P<status>[1-5]\d{2}) (?P<lat>\d+\.\d+)ms",
        )
        .expect("valid access regex"),
        ip: Regex::new(r"\b(?:\d{1,3}\.){3}\d{1,3}\b").expect("valid ip regex"),
        unicode_word: Regex::new(r"\p{L}{4,}").expect("valid unicode regex"),
    })
}

fn fnv1a_step(mut h: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

pub fn run_once() -> u32 {
    let pats = patterns();
    let text = black_box(SAMPLE_LOG);
    let mut h: u32 = 0x811c_9dc5;

    for cap in pats.access.captures_iter(text) {
        h = fnv1a_step(h, cap.name("method").unwrap().as_str().as_bytes());
        h = fnv1a_step(h, cap.name("path").unwrap().as_str().as_bytes());
        h = fnv1a_step(h, cap.name("status").unwrap().as_str().as_bytes());
        h = fnv1a_step(h, cap.name("lat").unwrap().as_str().as_bytes());
    }
    for m in pats.ip.find_iter(text) {
        h = h.wrapping_add((m.start() as u32) ^ (m.end() as u32));
        h = fnv1a_step(h, m.as_str().as_bytes());
    }
    let mut word_count: u32 = 0;
    for m in pats.unicode_word.find_iter(text) {
        word_count = word_count.wrapping_add(1);
        h = h.wrapping_mul(31).wrapping_add(m.len() as u32);
    }
    h ^ word_count.wrapping_mul(0x9e37_79b9)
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
