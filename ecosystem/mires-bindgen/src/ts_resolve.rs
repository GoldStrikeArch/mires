//! Optional TypeScript Compiler API (`tsc`) resolver via Node.js.
//!
//! Invokes a self-contained embedded Node helper script using the target project's installed
//! `typescript` package to expand complex utility types (`Omit`, `Pick`, `Partial`, `Required`,
//! `infer`, `import("...").Type`, deep `node_modules` re-exports, Radix `PrimitiveProps`, MUI
//! `OverridableComponent`, TanStack generic hooks, `HTMLAttributes`) into a flattened,
//! self-contained `.d.ts` fed into the existing Rust parser and emitter.
//!
//! Automatically and gracefully falls back to the pure-Rust `.d.ts` parser/resolver (`None`)
//! whenever `node` or `typescript` is unavailable, or when the helper declines (e.g. ambient
//! script declarations or unresolved external imports).

use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Stdio};

const TS_RESOLVE_SCRIPT: &str = include_str!("ts_resolve.cjs");

/// Attempts to resolve and flatten `entry_path` using Node.js + the TypeScript Compiler API.
///
/// Returns `Some(flattened_dts)` on success, or `None` to trigger automatic fallback to the
/// pure-Rust `.d.ts` loader.
#[must_use]
pub(crate) fn resolve_with_tsc(entry_path: &Path, use_mires_react: bool) -> Option<String> {
    let mut child = Command::new("node")
        .arg("--no-warnings")
        .arg("-")
        .arg(entry_path)
        .arg(if use_mires_react { "1" } else { "0" })
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    if let Some(mut stdin) = child.stdin.take() {
        if stdin.write_all(TS_RESOLVE_SCRIPT.as_bytes()).is_err() {
            drop(child.kill());
            drop(child.wait());
            return None;
        }
    }

    let output = child.wait_with_output().ok()?;
    if !output.status.success() {
        return None;
    }

    let flattened = String::from_utf8(output.stdout).ok()?;
    if flattened.trim().is_empty() {
        return None;
    }
    Some(flattened)
}
