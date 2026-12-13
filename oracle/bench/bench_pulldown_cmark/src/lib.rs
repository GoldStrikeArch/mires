#![cfg_attr(not(all(target_arch = "wasm32", not(mires))), forbid(unsafe_code))]

use pulldown_cmark::{html, Options, Parser};
use std::hint::black_box;

const SAMPLE_MD: &str = r#"# Mires Compiler Architecture Overview

Mires compiles **Rust MIR** directly to *modern JavaScript* (`ES2018`+) without
requiring WebAssembly linear memory. It preserves Rust's memory safety,
`Drop` unwinding semantics, and zero-cost abstractions across `serde`, `regex`,
and `pulldown-cmark`.

## Key Pipeline Stages

1. **MIR Extraction** (`rustc_codegen_mires`): serializes monomorphized MIR into
   compact `.o` JIR objects with `postcard` + `zstd`/`deflate` framing.
2. **Whole-Program JIR Optimizer** (`mires-link`):
   - [x] Selective `&str` provenance analysis (`fat_str`)
   - [x] Zero-copy POD `slice::as_chunks` & TypedArray views
   - [x] Escape-analyzed `Box<T>` / `Vec<T>` / `String` native carriers
   - [ ] Streaming incremental multi-chunk code splitting
3. **Proof-Witness Replay**: every optimizer pass emits a machine-checked witness
   verified under `MIRES_WITNESS_CHECK=1`.

> **Note:** Synthetic pointer addresses stay aligned to at least 16 bytes so
> `align_offset(4)` and `is_aligned()` resolve in $O(1)$ without minting.

### Benchmark Matrix

| Workload | Architecture Path | `fat_str` | Status |
| :--- | :--- | :---: | ---: |
| `serde_json` | Native `String` + `Vec` + `BTreeMap` | `false` | Pass |
| `pulldown-cmark` | Byte scanner + HTML emitter | `false` | Pass |
| `regex` | Unicode NFA/DFA + captures | `false` | Pass |
| `toml` | `winnow` subslice pointer provenance | `true` | Pass |
| `yaml-rust2` | POD `as_chunks` + YAML emitter | `false` | Pass |
| `encoding_rs` | POD `as_chunks` UTF-8/Shift-JIS/UTF-16 | `false` | Pass |
| `bytes` | Bit-tagged `Bytes::from(Vec<u8>)` | `false` | Pass |

### Code Example

```rust
pub fn render(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    let parser = Parser::new_ext(input, Options::ENABLE_TABLES);
    html::push_html(&mut out, parser);
    out
}
```

### Unicode & Escapes

- French: *L'été à Montréal — déjà vu, façade, naïve*
- Japanese: 日本語のマークダウン変換テスト (`UTF-8`)
- Strikethrough & links: ~~legacy shim~~ → [Mires Repository](https://example.com/mires "Mires Docs")
- Escaped punctuation: \*not italic\*, \`not code\`, &amp; entities `<script>alert(1)</script>`.

---

Repeated paragraph for steady-state HTML escaping and inline scanning:
When parsing **long** technical specifications with `inline_code()`, *emphasis*,
[reference links][ref], and nested lists:
* Item alpha with `foo::bar::<u32>(42)` and **bold text**
  * Nested child 1 with ~~deprecated~~ API notice
  * Nested child 2 with `Option<Result<Vec<u8>, Error>>`
* Item beta verifying block quotes and horizontal rules.

[ref]: https://example.com/spec "Specification"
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
    let opts = Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    let parser = Parser::new_ext(black_box(SAMPLE_MD), opts);
    let mut out = String::with_capacity(SAMPLE_MD.len() * 2);
    html::push_html(&mut out, parser);
    fnv1a_u32(out.as_bytes()).wrapping_add((out.len() as u32).wrapping_mul(17))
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
