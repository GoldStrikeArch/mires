#![cfg_attr(not(all(target_arch = "wasm32", not(mires))), forbid(unsafe_code))]

use reactive_graph::{computed::Memo, owner::Owner, prelude::*, signal::RwSignal};
use std::hint::black_box;

pub fn run_once() -> u32 {
    let n = black_box(32u32);
    let writes = black_box(256u32);
    let owner = Owner::new();
    let out = owner.with(|| {
        let pairs: Vec<(RwSignal<u32>, Memo<u32>)> = (0..n)
            .map(|i| {
                let s = RwSignal::new(i);
                (s, Memo::new(move |_| s.get().wrapping_mul(3)))
            })
            .collect();
        let mut acc = 0u32;
        for i in 0..writes {
            let (s, m) = &pairs[(i % n) as usize];
            s.update(|v| *v = v.wrapping_add(1));
            acc = acc.wrapping_add(m.get());
        }
        acc
    });
    owner.cleanup();
    out
}

pub fn run_iters(iters: u32) -> u32 {
    let mut acc = 0u32;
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
