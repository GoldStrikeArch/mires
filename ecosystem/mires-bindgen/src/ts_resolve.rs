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
const TSC_WARN_PREFIX: &str = "MIRES_TSC_WARN:";

pub(crate) struct TscResolveOutput {
    pub(crate) dts: String,
    pub(crate) decl_warnings: Vec<(Option<String>, String)>,
}

#[cfg(test)]
pub(crate) fn resolve_with_tsc(
    entry_path: &Path,
    use_mires_react: bool,
    include: &[String],
) -> Result<String, String> {
    resolve_with_tsc_in(entry_path, use_mires_react, false, include, None).map(|out| out.dts)
}

#[cfg(test)]
pub(crate) fn resolve_with_tsc_web(
    entry_path: &Path,
    use_mires_react: bool,
    use_mires_web: bool,
    include: &[String],
) -> Result<String, String> {
    resolve_with_tsc_in(entry_path, use_mires_react, use_mires_web, include, None)
        .map(|out| out.dts)
}

pub(crate) fn resolve_with_tsc_in(
    entry_path: &Path,
    use_mires_react: bool,
    use_mires_web: bool,
    include: &[String],
    js_root: Option<&Path>,
) -> Result<TscResolveOutput, String> {
    let mut cmd = Command::new("node");
    cmd.arg("--no-warnings")
        .arg("-")
        .arg(entry_path)
        .arg(if use_mires_react { "1" } else { "0" });
    if use_mires_web {
        cmd.arg("--use-mires-web");
    }
    cmd.args(include)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    match js_root {
        Some(root) => {
            cmd.env("MIRES_BINDGEN_JS_ROOT", root);
        }
        None => {
            cmd.env_remove("MIRES_BINDGEN_JS_ROOT");
        }
    }
    let mut child = cmd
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
    let dts = String::from_utf8(output.stdout).map_err(|err| err.to_string())?;
    let stderr_text = String::from_utf8_lossy(&output.stderr);
    let mut decl_warnings = Vec::new();
    for line in stderr_text.lines() {
        let Some(rest) = line.strip_prefix(TSC_WARN_PREFIX) else {
            continue;
        };
        if let Some((owner, msg)) = rest.split_once('\t') {
            let msg = msg.trim();
            if !msg.is_empty() {
                let owner_opt = (!owner.trim().is_empty()).then(|| owner.trim().to_owned());
                decl_warnings.push((owner_opt, msg.to_owned()));
            }
        }
    }
    Ok(TscResolveOutput { dts, decl_warnings })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::resolve_with_tsc_in;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "mires-bindgen-ts-resolve-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn resolve_with_tsc_in_loads_tsconfig_from_sibling_js_root() {
        let repo = temp_dir("sibling-tsconfig");
        let rust_dir = repo.join("rust");
        let web_dir = repo.join("web");
        let web_src = web_dir.join("src");
        fs::create_dir_all(&rust_dir).unwrap();
        fs::create_dir_all(&web_src).unwrap();

        fs::write(
            web_dir.join("tsconfig.json"),
            r#"{
                "compilerOptions": {
                    "baseUrl": ".",
                    "paths": { "@/*": ["./src/*"] }
                }
            }"#,
        )
        .unwrap();
        fs::write(
            web_src.join("theme.ts"),
            "export interface Theme { readonly mode: 'light' | 'dark'; }\n",
        )
        .unwrap();
        let entry = rust_dir.join("bridge.d.ts");
        fs::write(
            &entry,
            "import type { Theme } from \"@/theme\";\nexport declare function applyTheme(theme: Theme): void;\n",
        )
        .unwrap();

        let baseline = resolve_with_tsc_in(&entry, false, false, &[], None);
        // Only run the sibling assertion when a TypeScript compiler API is available in this environment.
        let ts_unavailable = baseline
            .as_ref()
            .err()
            .is_some_and(|e| e.contains("TypeScript compiler API unavailable"));
        if !ts_unavailable {
            assert!(
                baseline.is_err(),
                "without js_root, sibling @/theme alias should not resolve"
            );
            let flattened = resolve_with_tsc_in(
                &entry,
                false,
                false,
                &[],
                Some(Path::new(&web_dir)),
            )
            .expect(
                "with js_root, ts_resolve.cjs should find web/tsconfig.json and resolve @/theme",
            )
            .dts;
            assert!(flattened.contains("function applyTheme("), "{flattened}");
            assert!(flattened.contains("mode"), "{flattened}");
        }

        let _ = fs::remove_dir_all(&repo);
    }
}
