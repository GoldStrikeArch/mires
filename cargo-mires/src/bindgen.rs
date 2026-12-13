//! `cargo mires bindgen` — generate idiomatic `mires` `js_bindings!` / `#[js_interface]`
//! declarations from a TypeScript `.d.ts` file, package directory, or bare npm package specifier.

use std::fs;

use mires_bindgen::{generate_from_file, resolve_entry_point, BindgenOptions};

use crate::cli::{BindgenCliOptions, BindgenTarget};
use crate::error::{io_err, MiresError, Result};

/// Execute `cargo mires bindgen <INPUT> [OPTIONS]`.
pub fn run_bindgen(opts: &BindgenCliOptions) -> Result<()> {
    let entry = resolve_entry_point(&opts.input)
        .map_err(|err| MiresError::Cli(format!("bindgen failed: {err}")))?;

    let module = match &opts.target {
        BindgenTarget::Global => None,
        BindgenTarget::Module(spec) => Some(spec.clone()),
        BindgenTarget::Auto => entry.inferred_module.clone(),
    };

    let source_name = entry
        .dts_path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_owned);

    let output = generate_from_file(
        &entry.dts_path,
        &BindgenOptions {
            module: module.clone(),
            include: opts.include.clone(),
            use_mires_web: opts.use_mires_web,
            use_mires_react: opts.use_mires_react,
            emit_header: !opts.no_header,
            source_name,
            follow_imports: !opts.no_follow,
        },
    )
    .map_err(|err| MiresError::Cli(format!("bindgen failed: {err}")))?;

    for warning in &output.warnings {
        eprintln!("warning: {warning}");
    }

    let total_emitted = output.stats.components
        + output.stats.classes
        + output.stats.interfaces
        + output.stats.functions
        + output.stats.constants
        + output.stats.type_aliases
        + output.stats.enums;

    if opts.strict {
        let mut reasons = Vec::new();
        if total_emitted == 0 {
            reasons.push("generated 0 declarations".to_owned());
        }
        if !output.warnings.is_empty() {
            reasons.push(format!("{} warning(s) emitted", output.warnings.len()));
        }
        if output.stats.degraded_types > 0 {
            reasons.push(format!(
                "{} type(s) degraded to `JsValue`",
                output.stats.degraded_types
            ));
        }
        if !reasons.is_empty() {
            return Err(MiresError::Cli(format!(
                "bindgen --strict failed for `{}`: {}",
                opts.input,
                reasons.join(", ")
            )));
        }
    }

    if opts.check {
        let Some(out_path) = &opts.output else {
            return Err(MiresError::Cli(
                "`cargo mires bindgen --check` requires `-o <PATH>` to compare against".to_owned(),
            ));
        };
        let existing = fs::read_to_string(out_path).map_err(|e| {
            MiresError::Cli(format!(
                "bindgen --check failed: `{}` is missing or unreadable ({e}); re-run without `--check` to generate it",
                out_path.display()
            ))
        })?;
        if normalize_lf(&existing) != normalize_lf(&output.code) {
            return Err(MiresError::Cli(format!(
                "bindgen --check failed: `{}` is out of date; re-run `cargo mires bindgen` without `--check` to update it",
                out_path.display()
            )));
        }
        eprintln!("bindgen --check: `{}` is up to date", out_path.display());
        return Ok(());
    }

    if let Some(out_path) = &opts.output {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    io_err(
                        format!("failed to create directory `{}`", parent.display()),
                        e,
                    )
                })?;
            }
        }
        fs::write(out_path, &output.code)
            .map_err(|e| io_err(format!("failed to write `{}`", out_path.display()), e))?;
        let target_desc = module.as_deref().unwrap_or("global");
        let s = &output.stats;
        if opts.use_mires_react || s.components > 0 {
            eprintln!(
                "Generated `{}` (module={target_desc}: {} component(s), {} class(es), {} interface(s), {} fn(s), {} const(s), {} type(s), {} enum(s))",
                out_path.display(),
                s.components,
                s.classes,
                s.interfaces,
                s.functions,
                s.constants,
                s.type_aliases,
                s.enums,
            );
        } else {
            eprintln!(
                "Generated `{}` (module={target_desc}: {} class(es), {} interface(s), {} fn(s), {} const(s), {} type(s), {} enum(s))",
                out_path.display(),
                s.classes,
                s.interfaces,
                s.functions,
                s.constants,
                s.type_aliases,
                s.enums,
            );
        }
    } else {
        print!("{}", output.code);
    }

    Ok(())
}

fn normalize_lf(s: &str) -> String {
    s.replace("\r\n", "\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_dir(name: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("cargo-mires-bindgen-{name}-{unique}"));
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn bindgen_strict_and_check_verify_output_and_catch_drift() {
        let dir = temp_dir("strict-check");
        let dts = dir.join("demo.d.ts");
        let out_rs = dir.join("demo.rs");
        fs::write(
            &dts,
            "export declare function greet(name: string): string;\n",
        )
        .expect("write dts");

        let opts = BindgenCliOptions {
            input: dts.to_string_lossy().into_owned(),
            output: Some(out_rs.clone()),
            target: BindgenTarget::Module("demo".to_owned()),
            strict: true,
            ..BindgenCliOptions::default()
        };
        run_bindgen(&opts).expect("strict bindgen succeeds on clean dts");

        // --check passes when file matches.
        let check_opts = BindgenCliOptions {
            check: true,
            ..opts.clone()
        };
        run_bindgen(&check_opts).expect("check passes on fresh file");

        // --check fails on drift.
        fs::write(&out_rs, "// stale\n").expect("corrupt output");
        let err = run_bindgen(&check_opts)
            .expect_err("check fails on drift")
            .to_string();
        assert!(err.contains("out of date"), "{err}");

        // --strict fails when --include matches nothing.
        let strict_miss = BindgenCliOptions {
            include: vec!["DoesNotExist".to_owned()],
            check: false,
            ..opts
        };
        let err = run_bindgen(&strict_miss)
            .expect_err("strict fails on missing include")
            .to_string();
        assert!(err.contains("--strict failed"), "{err}");

        let _ = fs::remove_dir_all(&dir);
    }
}
