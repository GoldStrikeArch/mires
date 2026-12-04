#![cfg_attr(not(all(target_arch = "wasm32", not(mires))), forbid(unsafe_code))]

use std::hint::black_box;
use url::Url;

const SAMPLE_URLS: &[&str] = &[
    "https://api.example.com:8443/v2/projects/42/items?sort=desc&filter=active&tag=rust%20js#results",
    "http://user:p%40ss@192.168.1.42:8080/a/b/../c/./d/index.html?x=1&y=2",
    "https://[2001:db8::1]:443/ipv6/path/segment?k=v&empty=#top",
    "https://bücher.example/straße/über?q=café+latte&lang=de",
    "https://sub.domain.co.uk/docs//nested/./../guide.html?page=3&limit=50",
    "wss://stream.example.org/events/live?channel=metrics&token=abc123xyz",
    "file:///usr/local/share/mires/index.mjs",
    "mailto:maintainers@example.org?subject=Benchmark%20Report",
    "https://xn--bcher-kva.example/catalog/2026?price=10..20&in_stock=true",
    "https://cdn.example.net/assets/app.bundle.js?v=8.0.0&integrity=sha256",
    "http://not a valid url://??",
    "https://example.com:99999/bad-port",
];

const RELATIVE_REFS: &[&str] = &[
    "../sibling/item.json?refresh=1",
    "/root/override?mode=fast#sec2",
    "//other.cdn.example/static/logo.svg",
    "?only_query=yes&a=b+c",
    "#just-fragment",
    "nested/deep/./../leaf.txt",
];

fn fnv1a_step(mut h: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

pub fn run_once() -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    let mut parsed_ok: Vec<Url> = Vec::with_capacity(SAMPLE_URLS.len());

    for &raw in black_box(SAMPLE_URLS) {
        match Url::parse(raw) {
            Ok(url) => {
                h = fnv1a_step(h, url.scheme().as_bytes());
                if let Some(host) = url.host_str() {
                    h = fnv1a_step(h, host.as_bytes());
                }
                if let Some(port) = url.port_or_known_default() {
                    h = h.wrapping_mul(31).wrapping_add(u32::from(port));
                }
                h = fnv1a_step(h, url.path().as_bytes());
                if let Some(segs) = url.path_segments() {
                    for seg in segs {
                        h = fnv1a_step(h, seg.as_bytes());
                    }
                }
                for (k, v) in url.query_pairs() {
                    h = fnv1a_step(h, k.as_bytes());
                    h = fnv1a_step(h, v.as_bytes());
                }
                if let Some(frag) = url.fragment() {
                    h = fnv1a_step(h, frag.as_bytes());
                }
                parsed_ok.push(url);
            }
            Err(err) => {
                h = h.wrapping_mul(17).wrapping_add(err as u32);
            }
        }
    }

    // Resolve relative references against HTTP/HTTPS base URLs and mutate query parameters.
    for base in &parsed_ok {
        if base.scheme() == "http" || base.scheme() == "https" {
            for &rel in black_box(RELATIVE_REFS) {
                if let Ok(mut joined) = base.join(rel) {
                    joined
                        .query_pairs_mut()
                        .append_pair("src", "mires")
                        .append_pair("wave", "v8");
                    h = fnv1a_step(h, joined.as_str().as_bytes());
                }
            }
        }
    }

    h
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
