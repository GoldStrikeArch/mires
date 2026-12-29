//! The `mires-link` binary.
//!
//! Supported modes:
//! - `mires-link --daemon --socket <path>` runs a persistent Unix-socket linker daemon with
//!   stamp-validated in-RAM object and partition caches;
//! - `mires-link --manifest <path> [--test-main <crate>]` runs one link step from a compiler
//!   manifest (optionally discovering, rooting, and exporting the crate's test `main`),
//!   transparently forwarding to `MIRES_DAEMON_SOCK` when set and reachable;
//! - `mires-link --link --out <path> [--obj <path>]... [--rlib <path>]... [options]` relinks
//!   cached `.o` / `.rlib` artifacts directly with link-time options;
//! - `mires-link --print-manifest <path>` dumps a manifest for inspection;
//! - `mires-link --verify-artifacts <path>` checks an emitted artifact manifest;
//! - `mires-link --emit-runtime [--module] [--full] [--minify] --manifest <manifest.json> <out.js>`
//!   extracts a minimal (or full) canonical runtime shim from an artifact manifest;
//! - `mires-link --emit-runtime [--module] [--minify] [--source <shim.js>] [--json] (--full | --members <csv>) <out.js|->`
//!   emits a standalone full or minimal runtime shim directly (use `-` for stdout).

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use mires_object::manifest::{Manifest, MANIFEST_VERSION};

const ONESHOT_EXIT_ENV: &str = "MIRES_LINK_ONESHOT_EXIT";

fn flush_stdio() {
    drop(std::io::stdout().flush());
    drop(std::io::stderr().flush());
}

const USAGE: &str = "\
usage:
  mires-link --daemon --socket <path> [--watch-parent-stdin] [--idle-timeout <secs>]
  mires-link --manifest <path> [--test-main <crate>] [--rsc-split] [--assert-zero-witness-failures]
  mires-link --link --out <path> [--obj <path>]... [--rlib <path>]... [--root <name>]... \
[--chunk <name:entry>]... [--chunk-ext js|mjs] [--rsc-split] [--profile dev|release|release-fast|release-speed|release-size] \
[--opt on|off] [--minify on|locals|off] [--ecma-target 2018|2020|latest] [--modules esm] \
[--runtime inline|external|none] [--shim-module <spec>] [--dts] [--source-map] \
[--test-main <crate>] [--assert-zero-witness-failures]
  mires-link --print-manifest <path>
  mires-link --verify-artifacts <path>
  mires-link --emit-runtime [--module] [--full] [--minify] --manifest <manifest.json> <out.js>
  mires-link --emit-runtime [--module] [--minify] [--source <shim.js>] [--json] (--full | --members <csv>) <out.js|->";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
        Some("-h" | "--help") => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Some("--daemon") => run_daemon_mode(&args[1..]),
        Some("--emit-runtime") => run_emit_runtime(&args[1..]),
        Some("--link") => run_direct_link(&args[1..]),
        Some("--verify-artifacts") => match args.as_slice() {
            [_, path] => run_verify_artifacts(Path::new(path)),
            _ => {
                eprintln!("{USAGE}");
                ExitCode::from(2)
            }
        },
        Some("--print-manifest") => match args.as_slice() {
            [_, path] => run_print_manifest(Path::new(path)),
            _ => {
                eprintln!("{USAGE}");
                ExitCode::from(2)
            }
        },
        _ => run_manifest_mode(&args),
    }
}

fn read_manifest(path: &Path) -> Result<Manifest, ExitCode> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!("error: reading `{}`: {err}", path.display());
            return Err(ExitCode::FAILURE);
        }
    };
    let manifest: Manifest = match postcard::from_bytes(&bytes) {
        Ok(manifest) => manifest,
        Err(err) => {
            eprintln!(
                "error: `{}` is not a mires-link manifest: {err}",
                path.display()
            );
            return Err(ExitCode::FAILURE);
        }
    };
    if manifest.version != MANIFEST_VERSION {
        eprintln!(
            "error: `{}` is a version {} manifest; this mires-link reads version {}",
            path.display(),
            manifest.version,
            MANIFEST_VERSION
        );
        return Err(ExitCode::FAILURE);
    }
    Ok(manifest)
}

fn run_print_manifest(path: &Path) -> ExitCode {
    match read_manifest(path) {
        Ok(manifest) => {
            println!("{manifest:#?}");
            ExitCode::SUCCESS
        }
        Err(code) => code,
    }
}

fn run_verify_artifacts(path: &Path) -> ExitCode {
    let directory = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    match mires_jsast::artifact::VerifiedManifest::read_and_verify(path, directory) {
        Ok(_verified) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!(
                "error: artifact verification of `{}` failed: {error}",
                path.display()
            );
            ExitCode::FAILURE
        }
    }
}

fn run_daemon_mode(args: &[String]) -> ExitCode {
    if args
        .iter()
        .any(|arg| matches!(arg.as_str(), "-h" | "--help"))
    {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let config = match mires_link::daemon::parse_daemon_config(args) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("error: {err}");
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    // Daemon processes stay resident across many links and must always free whole-program state.
    std::env::remove_var(ONESHOT_EXIT_ENV);
    mires_link::daemon::run_daemon_server_with_config(&config)
}

fn run_manifest_mode(args: &[String]) -> ExitCode {
    let parsed = match mires_link::plan_api::parse_manifest_args(args) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("error: {err}");
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    if !mires_link::daemon::is_disabled_in_env() {
        if let Some(sock_path) = mires_link::daemon::socket_path_from_env() {
            match mires_link::daemon::try_run_manifest_via_daemon(&sock_path, &parsed) {
                mires_link::daemon::DaemonAttempt::Handled {
                    exit_code,
                    stderr,
                    stdout,
                } => {
                    if !stderr.is_empty() {
                        eprint!("{stderr}");
                    }
                    if !stdout.is_empty() {
                        print!("{stdout}");
                    }
                    return ExitCode::from(exit_code);
                }
                mires_link::daemon::DaemonAttempt::Fallback => {}
            }
        }
    }
    let manifest = match read_manifest(&parsed.manifest) {
        Ok(manifest) => manifest,
        Err(code) => return code,
    };

    // One-shot CLI invocation (no worker threads spawned yet): let the OS reclaim whole-program
    // linker arenas on clean exit after all outputs, diagnostics, and cost profiles are written.
    std::env::set_var(ONESHOT_EXIT_ENV, "1");

    if let Some(crate_name) = parsed.test_main {
        let mut plan = mires_link::LinkPlan::from_manifest(manifest).test_main_crate(crate_name);
        plan.assert_zero_witness_failures = parsed.assert_zero_witness_failures;
        plan.rsc_split = parsed.rsc_split.unwrap_or(false);
        plan.rsc_client_specifiers = parsed.rsc_client_specifiers;
        let result = mires_link::link_plan(&plan);
        flush_stdio();
        return if result.is_ok() {
            std::mem::forget(plan);
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    let _strict_guard =
        mires_link::StrictZeroFailuresGuard::scoped(parsed.assert_zero_witness_failures);
    let errors =
        mires_link::run_with_rsc_config(&manifest, parsed.rsc_split, &parsed.rsc_client_specifiers);
    flush_stdio();
    if errors == 0 {
        std::mem::forget(manifest);
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_direct_link(args: &[String]) -> ExitCode {
    if args
        .iter()
        .any(|arg| matches!(arg.as_str(), "-h" | "--help"))
    {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let plan = match mires_link::plan_api::parse_link_args(args) {
        Ok(plan) => plan,
        Err(err) => {
            eprintln!("error: {err}");
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    std::env::set_var(ONESHOT_EXIT_ENV, "1");
    let result = mires_link::link_plan(&plan);
    flush_stdio();
    if result.is_ok() {
        std::mem::forget(plan);
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_emit_runtime(args: &[String]) -> ExitCode {
    let mut module = false;
    let mut full = false;
    let mut minify = false;
    let mut json_out = false;
    let mut manifest_path: Option<PathBuf> = None;
    let mut source_path: Option<PathBuf> = None;
    let mut members_arg: Option<String> = None;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--module" => module = true,
            "--full" => full = true,
            "--minify" => minify = true,
            "--json" => json_out = true,
            "--manifest" => {
                i += 1;
                let Some(path) = args.get(i) else {
                    eprintln!("error: `--manifest` requires a path");
                    return ExitCode::from(2);
                };
                if manifest_path.is_some() {
                    eprintln!("error: `--manifest` was given more than once");
                    return ExitCode::from(2);
                }
                manifest_path = Some(PathBuf::from(path));
            }
            "--source" => {
                i += 1;
                let Some(path) = args.get(i) else {
                    eprintln!("error: `--source` requires a path");
                    return ExitCode::from(2);
                };
                if source_path.is_some() {
                    eprintln!("error: `--source` was given more than once");
                    return ExitCode::from(2);
                }
                source_path = Some(PathBuf::from(path));
            }
            "--members" => {
                i += 1;
                let Some(csv) = args.get(i) else {
                    eprintln!("error: `--members` requires a comma-separated member list");
                    return ExitCode::from(2);
                };
                if members_arg.is_some() {
                    eprintln!("error: `--members` was given more than once");
                    return ExitCode::from(2);
                }
                members_arg = Some(csv.clone());
            }
            "-" => {
                if out_path.is_some() {
                    eprintln!("error: unexpected positional argument `-`");
                    return ExitCode::from(2);
                }
                out_path = Some(PathBuf::from("-"));
            }
            opt if opt.starts_with("--") => {
                eprintln!("error: unknown option `{opt}`");
                return ExitCode::from(2);
            }
            pos => {
                if out_path.is_some() {
                    eprintln!("error: unexpected positional argument `{pos}`");
                    return ExitCode::from(2);
                }
                out_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let Some(out_path) = out_path else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };

    if let Some(manifest_path) = manifest_path {
        if members_arg.is_some() || source_path.is_some() || json_out {
            eprintln!(
                "error: `--members`, `--source`, and `--json` cannot be combined with `--manifest`"
            );
            return ExitCode::from(2);
        }
        return match mires_link::runtime_emit::emit_runtime_from_manifest_with_options(
            &manifest_path,
            &out_path,
            mires_link::runtime_emit::EmitRuntimeOptions {
                module,
                full,
                minify,
            },
        ) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("error: emit-runtime failed: {error}");
                ExitCode::FAILURE
            }
        };
    }

    if !full && members_arg.is_none() {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    if full && members_arg.is_some() {
        eprintln!("error: `--full` and `--members` are mutually exclusive");
        return ExitCode::from(2);
    }

    let source_override = match source_path {
        Some(path) => match std::fs::read_to_string(&path) {
            Ok(text) => Some(text),
            Err(err) => {
                eprintln!("error: reading `--source` `{}`: {err}", path.display());
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };

    let direct: Option<std::collections::BTreeSet<String>> = members_arg.map(|csv| {
        csv.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    });
    let format = if module {
        mires_link::runtime_emit::RuntimeFormat::EsmModule
    } else {
        mires_link::runtime_emit::RuntimeFormat::Script
    };
    let emitted = match mires_link::runtime_emit::emit_standalone_shim(
        source_override.as_deref(),
        direct.as_ref(),
        format,
        mires_link::runtime_emit::RuntimeBundleOptions {
            minify,
            ..Default::default()
        },
    ) {
        Ok(emitted) => emitted,
        Err(error) => {
            eprintln!("error: emit-runtime failed: {error}");
            return ExitCode::FAILURE;
        }
    };

    let payload = if json_out {
        format_standalone_shim_json(&emitted.names, &emitted.source)
    } else {
        emitted.source
    };

    if out_path.as_os_str() == "-" {
        if let Err(err) = std::io::stdout().write_all(payload.as_bytes()) {
            eprintln!("error: writing runtime to stdout: {err}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        if let Err(err) = std::fs::create_dir_all(parent) {
            eprintln!("error: creating `{}`: {err}", parent.display());
            return ExitCode::FAILURE;
        }
    }
    match std::fs::write(&out_path, payload.as_bytes()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: writing `{}`: {err}", out_path.display());
            ExitCode::FAILURE
        }
    }
}

fn push_json_str(out: &mut String, s: &str) {
    use std::fmt::Write as _;
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn format_standalone_shim_json(names: &[String], source: &str) -> String {
    let mut out = String::with_capacity(source.len() + names.len() * 16 + 32);
    out.push_str("{\"names\":[");
    for (idx, name) in names.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_str(&mut out, name);
    }
    out.push_str("],\"source\":");
    push_json_str(&mut out, source);
    out.push('}');
    out
}
