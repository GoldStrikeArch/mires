//! Optional TypeScript Compiler API (`tsc`) resolver via Node.js.
//!
//! Invokes a self-contained embedded Node helper script using the target project's installed
//! `typescript` package to expand complex utility types (`Omit`, `Pick`, `Partial`, `Required`,
//! `infer`, `import("...").Type`, deep `node_modules` re-exports, Radix `PrimitiveProps`, MUI
//! `OverridableComponent`, TanStack generic hooks, `HTMLAttributes`) into a flattened,
//! self-contained `.d.ts` fed into the existing Rust parser and emitter.

use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Stdio};

const TS_RESOLVE_SCRIPT: &str = include_str!("ts_resolve.cjs");

pub(crate) fn resolve_with_tsc(
    entry_path: &Path,
    use_mires_react: bool,
    include: &[String],
) -> Result<String, String> {
    let mut child = Command::new("node")
        .arg("--no-warnings")
        .arg("-")
        .arg(entry_path)
        .arg(if use_mires_react { "1" } else { "0" })
        .args(include)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| format!("could not start Node.js: {err}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        if let Err(err) = stdin.write_all(TS_RESOLVE_SCRIPT.as_bytes()) {
            drop(child.kill());
            drop(child.wait());
            return Err(format!(
                "failed to send TypeScript resolver to Node.js: {err}"
            ));
        }
    }

    let output = child.wait_with_output().map_err(|err| err.to_string())?;
    if !output.status.success() || output.stdout.is_empty() {
        let reason = String::from_utf8_lossy(&output.stderr);
        return Err(if reason.trim().is_empty() {
            format!(
                "TypeScript could not flatten `{}` ({})",
                entry_path.display(),
                output.status
            )
        } else {
            reason.trim().to_owned()
        });
    }
    String::from_utf8(output.stdout).map_err(|err| err.to_string())
}
