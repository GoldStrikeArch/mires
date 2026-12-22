//! `cargo mires bindgen` — generate idiomatic `mires` `js_bindings!` / `#[js_interface]`
//! declarations from a TypeScript `.d.ts` file, package directory, or bare npm package specifier.

use std::fs;
use std::path::{Path, PathBuf};

use mires_bindgen::{
    generate_from_file, resolve_entry_point, resolve_entry_point_from, BindgenOptions,
};

use crate::cli::{BindgenCliOptions, BindgenTarget};
use crate::error::{io_err, MiresError, Result};
use crate::metadata;

/// Execute `cargo mires bindgen <INPUT> [OPTIONS]` or `cargo mires bindgen --sync`.
pub fn run_bindgen(opts: &BindgenCliOptions) -> Result<()> {
    if opts.sync {
        return run_bindgen_sync(opts);
    }
    run_bindgen_single(opts, None)
}

fn run_bindgen_sync(opts: &BindgenCliOptions) -> Result<()> {
    let (manifest_dir, entries) =
        metadata::load_bindgen_metadata(opts.manifest_path.as_deref(), opts.package.as_deref())?;
    if entries.is_empty() {
        return Err(MiresError::Config(
            "no `[package.metadata.mires.bindgen]` entries found in `Cargo.toml`; declare entries such as:\n\n[package.metadata.mires.bindgen.\"src/bindings/chart.rs\"]\npackage = \"chart.js\""
                .to_owned(),
        ));
    }

    let mut count = 0usize;
    for (rel_out, entry) in entries {
        let out_path = join_manifest_relative(&manifest_dir, &rel_out);
        let target = if entry.global {
            BindgenTarget::Global
        } else if let Some(module) = entry.module {
            BindgenTarget::Module(module)
        } else {
            BindgenTarget::Auto
        };
        let entry_opts = BindgenCliOptions {
            input: entry.package,
            output: Some(out_path),
            target,
            include: if !entry.include.is_empty() {
                entry.include
            } else {
                opts.include.clone()
            },
            use_mires_web: entry.use_mires_web || opts.use_mires_web,
            use_mires_react: entry.react || opts.use_mires_react,
            no_header: entry.no_header || opts.no_header,
            no_follow: entry.no_follow || opts.no_follow,
            strict: entry.strict || opts.strict,
            check: opts.check,
            sync: false,
            manifest_path: opts.manifest_path.clone(),
            package: opts.package.clone(),
            ts_resolve: opts.ts_resolve.or(entry.ts_resolve),
        };
        run_bindgen_single(&entry_opts, Some(&manifest_dir))?;
        count += 1;
    }

    if opts.check {
        eprintln!("bindgen --sync --check: all {count} declared binding file(s) are up to date");
    } else {
        eprintln!("bindgen --sync: regenerated {count} declared binding file(s)");
    }
    Ok(())
}

fn join_manifest_relative(manifest_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    let mut out = manifest_dir.to_path_buf();
    for segment in raw.split(['/', '\\']) {
        if !segment.is_empty() && segment != "." {
            out.push(segment);
        }
    }
    out
}

fn run_bindgen_single(opts: &BindgenCliOptions, resolve_cwd: Option<&Path>) -> Result<()> {
    let entry = match resolve_cwd {
        Some(dir) => resolve_entry_point_from(&opts.input, dir),
        None => resolve_entry_point(&opts.input),
    }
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

    if opts.ts_resolve == Some(true) && opts.no_follow {
        return Err(MiresError::Cli(
            "`--ts-resolve` requires following imports, remove `--no-follow`".to_owned(),
        ));
    }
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
            ts_resolve: opts.ts_resolve.unwrap_or(true),
        },
    )
    .map_err(|err| MiresError::Cli(format!("bindgen failed: {err}")))?;

    if let Some(ref reason) = output.ts_fallback {
        if opts.ts_resolve == Some(true) {
            return Err(MiresError::Cli(format!(
                "bindgen --ts-resolve failed for `{}`: {reason}",
                opts.input
            )));
        }
        eprintln!(
            "note: using the Rust resolver for `{}`: {reason}",
            opts.input
        );
    }
    for warning in &output.warnings {
        eprintln!("warning: {warning}");
    }

    validate_bindgen_output(opts, &entry.dts_path, &output)?;

    if opts.strict {
        validate_strict_bindgen(&opts.input, &output)?;
    }

    if opts.check {
        return check_bindgen_output(opts.output.as_deref(), &output.code);
    }

    emit_bindgen_output(opts, module.as_deref(), &output)
}

fn format_resolver_note(opts: &BindgenCliOptions, output: &mires_bindgen::BindgenOutput) -> String {
    if let Some(ref reason) = output.ts_fallback {
        format!("used Rust resolver after TypeScript fallback: {reason}")
    } else if opts.no_follow {
        "used single-file Rust resolver (`--no-follow`)".to_owned()
    } else if opts.ts_resolve == Some(false) {
        "used Rust resolver (`--no-ts-resolve`)".to_owned()
    } else {
        "used TypeScript resolver".to_owned()
    }
}

fn validate_bindgen_output(
    opts: &BindgenCliOptions,
    entry_path: &Path,
    output: &mires_bindgen::BindgenOutput,
) -> Result<()> {
    let total_emitted = output.stats.total_emitted();
    let resolver_note = format_resolver_note(opts, output);

    if !output.unmatched_includes.is_empty() {
        let missing = output
            .unmatched_includes
            .iter()
            .map(|name| format!("`{name}`"))
            .collect::<Vec<_>>()
            .join(", ");
        if total_emitted == 0 {
            return Err(MiresError::Cli(format!(
                "bindgen failed for `{}`: requested `--include` target(s) {missing} were not found \
                 in `{}` (generated 0 declarations; {resolver_note})",
                opts.input,
                entry_path.display(),
            )));
        }
        return Err(MiresError::Cli(format!(
            "bindgen failed for `{}`: requested `--include` target(s) {missing} were not found \
             in `{}` ({resolver_note})",
            opts.input,
            entry_path.display(),
        )));
    }

    if total_emitted == 0 {
        if !opts.include.is_empty() {
            let requested = opts
                .include
                .iter()
                .map(|name| format!("`{name}`"))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(MiresError::Cli(format!(
                "bindgen failed for `{}`: generated 0 declarations for `--include` {requested} \
                 from `{}` ({resolver_note})",
                opts.input,
                entry_path.display(),
            )));
        }
        return Err(MiresError::Cli(format!(
            "bindgen failed for `{}`: no exportable declarations found in `{}` ({resolver_note})",
            opts.input,
            entry_path.display(),
        )));
    }

    Ok(())
}

fn validate_strict_bindgen(input: &str, output: &mires_bindgen::BindgenOutput) -> Result<()> {
    let total_emitted = output.stats.total_emitted();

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
            "bindgen --strict failed for `{input}`: {}",
            reasons.join(", ")
        )));
    }
    Ok(())
}

fn check_bindgen_output(out_path: Option<&Path>, generated_code: &str) -> Result<()> {
    let Some(out_path) = out_path else {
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
    if normalize_lf(&existing) != normalize_lf(generated_code) {
        return Err(MiresError::Cli(format!(
            "bindgen --check failed: `{}` is out of date; re-run `cargo mires bindgen` without `--check` to update it",
            out_path.display()
        )));
    }
    eprintln!("bindgen --check: `{}` is up to date", out_path.display());
    Ok(())
}

fn emit_bindgen_output(
    opts: &BindgenCliOptions,
    module: Option<&str>,
    output: &mires_bindgen::BindgenOutput,
) -> Result<()> {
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
        let target_desc = module.unwrap_or("global");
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

        // Missing --include fails by default (even without --strict) with an actionable message.
        let strict_miss = BindgenCliOptions {
            include: vec!["DoesNotExist".to_owned()],
            check: false,
            ..opts
        };
        let err = run_bindgen(&strict_miss)
            .expect_err("missing include fails")
            .to_string();
        assert!(err.contains("DoesNotExist"), "{err}");
        assert!(err.contains("0 declarations"), "{err}");

        // --strict catches degraded types / warnings that default mode allows.
        let degraded_dts = dir.join("degraded.d.ts");
        let degraded_rs = dir.join("degraded.rs");
        fs::write(
            &degraded_dts,
            "export declare function f(x: string | number): void;\n",
        )
        .expect("write degraded dts");
        let degraded_opts = BindgenCliOptions {
            input: degraded_dts.to_string_lossy().into_owned(),
            output: Some(degraded_rs),
            target: BindgenTarget::Module("degraded".to_owned()),
            strict: true,
            ..BindgenCliOptions::default()
        };
        let err = run_bindgen(&degraded_opts)
            .expect_err("strict fails on degraded type")
            .to_string();
        assert!(err.contains("--strict failed"), "{err}");
        assert!(err.contains("degraded to `JsValue`"), "{err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bindgen_fails_by_default_on_zero_declarations_unmatched_include_and_broken_tsx() {
        let dir = temp_dir("default-fail");

        // 1. Empty `.d.ts` (0 declarations) fails by default without writing an empty file.
        let empty_dts = dir.join("empty.d.ts");
        let empty_out = dir.join("empty.rs");
        fs::write(&empty_dts, "// no declarations here\n").expect("write empty dts");
        let err = run_bindgen(&BindgenCliOptions {
            input: empty_dts.to_string_lossy().into_owned(),
            output: Some(empty_out.clone()),
            target: BindgenTarget::Module("empty".to_owned()),
            strict: false,
            ..BindgenCliOptions::default()
        })
        .expect_err("empty .d.ts must fail by default")
        .to_string();
        assert!(err.contains("no exportable declarations"), "{err}");
        assert!(
            !empty_out.exists(),
            "failed bindgen must not write an empty header file"
        );

        // 2. Unmatched `--include` fails by default (both total miss and partial miss).
        let api_dts = dir.join("api.d.ts");
        let miss_out = dir.join("miss.rs");
        fs::write(
            &api_dts,
            "export declare function greet(name: string): string;\n",
        )
        .expect("write api dts");
        let err_total = run_bindgen(&BindgenCliOptions {
            input: api_dts.to_string_lossy().into_owned(),
            output: Some(miss_out.clone()),
            target: BindgenTarget::Module("api".to_owned()),
            include: vec!["NoSuchFn".to_owned()],
            strict: false,
            ..BindgenCliOptions::default()
        })
        .expect_err("total --include miss must fail by default")
        .to_string();
        assert!(err_total.contains("NoSuchFn"), "{err_total}");
        assert!(err_total.contains("0 declarations"), "{err_total}");
        assert!(!miss_out.exists());

        let err_partial = run_bindgen(&BindgenCliOptions {
            input: api_dts.to_string_lossy().into_owned(),
            output: Some(miss_out.clone()),
            target: BindgenTarget::Module("api".to_owned()),
            include: vec!["greet".to_owned(), "MissingAlso".to_owned()],
            strict: false,
            ..BindgenCliOptions::default()
        })
        .expect_err("partial --include miss must fail by default")
        .to_string();
        assert!(err_partial.contains("MissingAlso"), "{err_partial}");
        assert!(!err_partial.contains("0 declarations"), "{err_partial}");
        assert!(!miss_out.exists());

        // 3. Broken `.tsx` file fails cleanly instead of silently emitting 0 declarations.
        let broken_tsx = dir.join("Broken.tsx");
        let tsx_out = dir.join("broken.rs");
        fs::write(
            &broken_tsx,
            "import { missing } from \"@/no/such/util\";\nexport function Broken() { return missing(); }\n",
        )
        .expect("write broken tsx");
        let err_tsx = run_bindgen(&BindgenCliOptions {
            input: broken_tsx.to_string_lossy().into_owned(),
            output: Some(tsx_out.clone()),
            target: BindgenTarget::Module("broken".to_owned()),
            use_mires_react: true,
            strict: false,
            ..BindgenCliOptions::default()
        })
        .expect_err("broken .tsx must fail cleanly")
        .to_string();
        assert!(
            err_tsx.contains("TypeScript source file") || err_tsx.contains("@/no/such/util"),
            "{err_tsx}"
        );
        assert!(!tsx_out.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bindgen_sync_generates_and_checks_declared_entries() {
        let dir = temp_dir("sync");
        let src_dir = dir.join("src");
        let types_dir = dir.join("types");
        fs::create_dir_all(&src_dir).expect("mkdir src");
        fs::create_dir_all(&types_dir).expect("mkdir types");
        fs::write(src_dir.join("lib.rs"), "").expect("write lib.rs");
        fs::write(
            types_dir.join("demo.d.ts"),
            "export declare function greet(name: string): string;\n",
        )
        .expect("write dts");
        let manifest = dir.join("Cargo.toml");
        fs::write(
            &manifest,
            r#"[package]
name = "sync-demo"
version = "0.1.0"
edition = "2021"

[package.metadata.mires.bindgen."src/bindings/demo.rs"]
package = "types/demo.d.ts"
module = "demo"
strict = true
"#,
        )
        .expect("write Cargo.toml");

        let sync_opts = BindgenCliOptions {
            sync: true,
            manifest_path: Some(manifest),
            ..BindgenCliOptions::default()
        };
        run_bindgen(&sync_opts).expect("bindgen --sync succeeds");

        let generated = src_dir.join("bindings").join("demo.rs");
        assert!(generated.is_file(), "expected {}", generated.display());
        let text = fs::read_to_string(&generated).expect("read generated");
        assert!(text.contains("module = \"demo\";"), "{text}");
        assert!(text.contains("pub fn greet("), "{text}");

        // `--sync --check` succeeds when fresh.
        let check_opts = BindgenCliOptions {
            check: true,
            ..sync_opts
        };
        run_bindgen(&check_opts).expect("bindgen --sync --check succeeds when up to date");

        // `--sync --check` fails on drift.
        fs::write(&generated, "// drifted\n").expect("drift");
        let err = run_bindgen(&check_opts)
            .expect_err("sync --check should catch drift")
            .to_string();
        assert!(err.contains("out of date"), "{err}");

        let _ = fs::remove_dir_all(&dir);
    }
}
