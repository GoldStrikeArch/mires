//! `rustc` invocation classification, flag filtering, cfg injection, and output path prediction.

use std::env;
use std::path::{Path, PathBuf};

use crate::cli::CfgSpec;

use super::{
    CodegenConfig, InvocationKind, LinkMode, ProgramOutputPaths, RewrittenAction, WrapperConfig,
    WrapperMode, ENV_RUSTC_THREADS,
};

/// Placeholder `js-root` resolved natively by `mires-link --manifest <path> --test-main <crate>`
/// to the test binary's `main` JS symbol.
pub(super) const TEST_MAIN_ROOT_SENTINEL: &str = "__MIRES_TEST_MAIN__";

/// Conflicting `-C <opt>` keys stripped from Cargo's arguments before injecting Mires flags.
const CONFLICTING_CODEGEN_KEYS: [&str; 6] = [
    "codegen-units",
    "debuginfo",
    "panic",
    "overflow-checks",
    "debug-assertions",
    "lto",
];

/// Classify a `rustc` invocation as a Cargo probe, host crate build, or target crate build.
pub fn classify_invocation(args: &[String], cfg: &WrapperConfig) -> InvocationKind {
    let target_matches =
        extract_target(args).is_some_and(|target| cfg.target.matches_target_arg(target));

    let (is_probe, prints_cfg) = inspect_probe_flags(args);
    if is_probe {
        return InvocationKind::Probe {
            target_matches,
            prints_cfg,
        };
    }

    if !target_matches {
        return InvocationKind::Host;
    }

    let is_program = is_program_crate(args);
    InvocationKind::Target { is_program }
}

/// Rewrite Cargo's `rustc` argument list according to the wrapper rules.
pub fn rewrite_args(args: &[String], cfg: &WrapperConfig) -> RewrittenAction {
    let threads_env = env::var(ENV_RUSTC_THREADS).ok();
    let available_cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    rewrite_args_with_threads(args, cfg, threads_env.as_deref(), available_cpus)
}

pub(super) fn rewrite_args_with_threads(
    args: &[String],
    cfg: &WrapperConfig,
    threads_env: Option<&str>,
    available_cpus: usize,
) -> RewrittenAction {
    let kind = classify_invocation(args, cfg);
    match kind {
        InvocationKind::Host => RewrittenAction::Passthrough {
            kind,
            args: args.to_vec(),
        },
        InvocationKind::Probe {
            target_matches,
            prints_cfg,
        } => {
            let mut out = args.to_vec();
            if target_matches {
                if cfg.target.is_json() && !has_unstable_options(&out) {
                    out.push("-Zunstable-options".to_owned());
                }
                if prints_cfg {
                    if !has_cfg(&out, "mires") {
                        out.push("--cfg".to_owned());
                        out.push("mires".to_owned());
                    }
                    for spec in &cfg.cfgs {
                        let rendered = spec.to_string();
                        if !has_cfg(&out, &rendered) {
                            out.push("--cfg".to_owned());
                            out.push(rendered);
                        }
                    }
                }
            }
            RewrittenAction::Passthrough { kind, args: out }
        }
        InvocationKind::Target { is_program } => {
            let z_threads = resolve_rustc_threads(args, threads_env, available_cpus);
            match &cfg.mode {
                WrapperMode::Check => rewrite_check_target(args, cfg, kind, z_threads),
                WrapperMode::Build { codegen, .. } => {
                    rewrite_build_target(args, cfg, codegen, kind, is_program, false, z_threads)
                }
                WrapperMode::Test { codegen } => {
                    rewrite_build_target(args, cfg, codegen, kind, is_program, true, z_threads)
                }
            }
        }
    }
}

fn rewrite_check_target(
    args: &[String],
    cfg: &WrapperConfig,
    kind: InvocationKind,
    z_threads: Option<usize>,
) -> RewrittenAction {
    let mut out = filter_args(args, &["panic"]);
    if cfg.target.is_json() && !has_unstable_options(&out) {
        out.push("-Zunstable-options".to_owned());
    }
    if let Some(threads) = z_threads {
        out.push(format!("-Zthreads={threads}"));
    }
    out.push(format!("--sysroot={}", cfg.sysroot.display()));
    out.push(format!("-Cpanic={}", cfg.panic.as_str()));
    inject_cfgs(&mut out, &cfg.cfgs);
    sanitize_getrandom_wasm_js_feature(&mut out);
    RewrittenAction::Passthrough { kind, args: out }
}

fn rewrite_build_target(
    args: &[String],
    cfg: &WrapperConfig,
    codegen: &CodegenConfig,
    kind: InvocationKind,
    is_program: bool,
    is_test_mode: bool,
    z_threads: Option<usize>,
) -> RewrittenAction {
    let program_output = if is_program {
        predict_program_output(args)
    } else {
        None
    };

    let mut out = filter_args(args, &CONFLICTING_CODEGEN_KEYS);
    if cfg.target.is_json() && !has_unstable_options(&out) {
        out.push("-Zunstable-options".to_owned());
    }
    if let Some(threads) = z_threads {
        out.push(format!("-Zthreads={threads}"));
    }
    out.push(format!("-Zcodegen-backend={}", codegen.backend.display()));
    out.push(format!("--sysroot={}", cfg.sysroot.display()));
    out.push(format!("-Ccodegen-units={}", codegen.codegen_units.max(1)));
    out.push(format!("-Cpanic={}", cfg.panic.as_str()));
    out.push(format!(
        "-Coverflow-checks={}",
        if codegen.overflow_checks { "on" } else { "off" }
    ));
    out.push(format!(
        "-Cdebug-assertions={}",
        if codegen.debug_assertions {
            "on"
        } else {
            "off"
        }
    ));
    out.push("-Cdebuginfo=0".to_owned());

    inject_cfgs(&mut out, &cfg.cfgs);
    sanitize_getrandom_wasm_js_feature(&mut out);

    out.push(format!("-Cllvm-args=js-producer={}", codegen.producer));
    for emit_arg in &codegen.emit_args {
        out.push(format!("-Cllvm-args={emit_arg}"));
    }
    let is_test_harness = is_test_mode && has_test_flag(args);
    if is_program {
        for link_arg in &codegen.link_args {
            out.push(format!("-Cllvm-args={link_arg}"));
        }
        if is_test_harness {
            out.push(format!("-Cllvm-args=js-root={TEST_MAIN_ROOT_SENTINEL}"));
        }
    }

    let link = if is_test_harness {
        LinkMode::TestWrapper {
            real_mires_link: codegen.mires_link.clone(),
            crate_name: extract_crate_name(args).map(str::to_owned),
        }
    } else {
        LinkMode::Direct {
            mires_link: codegen.mires_link.clone(),
        }
    };

    RewrittenAction::Codegen {
        kind,
        args: out,
        link,
        program_output,
    }
}

fn extract_target(args: &[String]) -> Option<&str> {
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if let Some(value) = arg.strip_prefix("--target=") {
            return Some(value);
        }
        if arg == "--target" {
            return args.get(index + 1).map(String::as_str);
        }
        index += 1;
    }
    None
}

fn inspect_probe_flags(args: &[String]) -> (bool, bool) {
    let mut is_probe = false;
    let mut prints_cfg = false;
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if matches!(arg, "-vV" | "--version") {
            is_probe = true;
        } else if let Some(what) = arg.strip_prefix("--print=") {
            is_probe = true;
            if what == "cfg" {
                prints_cfg = true;
            }
        } else if arg == "--print" {
            is_probe = true;
            if args.get(index + 1).map(String::as_str) == Some("cfg") {
                prints_cfg = true;
            }
            index += 1;
        }
        index += 1;
    }
    (is_probe, prints_cfg)
}

fn has_test_flag(args: &[String]) -> bool {
    args.iter().any(|arg| arg == "--test")
}

fn is_program_crate(args: &[String]) -> bool {
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "--test" {
            return true;
        }
        let kind = if let Some(value) = arg.strip_prefix("--crate-type=") {
            Some(value)
        } else if arg == "--crate-type" {
            index += 1;
            args.get(index).map(String::as_str)
        } else {
            None
        };
        if let Some(kinds) = kind {
            for item in kinds.split(',') {
                if matches!(item, "cdylib" | "bin" | "dylib") {
                    return true;
                }
            }
        }
        index += 1;
    }
    false
}

fn extract_crate_name(args: &[String]) -> Option<&str> {
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if let Some(name) = arg.strip_prefix("--crate-name=") {
            return Some(name);
        }
        if arg == "--crate-name" {
            return args.get(index + 1).map(String::as_str);
        }
        index += 1;
    }
    None
}

/// Remove conflicting `-C` flags (both `-Ckey=val` and `-C key=val`) and synthetic
/// Cargo fingerprint cfgs (`mires_build_fp=...`, `mires_link_fp=...`).
fn filter_args(args: &[String], blocked_cg_keys: &[&str]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "-C" {
            if let Some(next) = args.get(index + 1) {
                if is_blocked_cg_value(next, blocked_cg_keys) {
                    index += 2;
                    continue;
                }
            }
        } else if let Some(rest) = arg.strip_prefix("-C") {
            if !rest.is_empty() && is_blocked_cg_value(rest, blocked_cg_keys) {
                index += 1;
                continue;
            }
        } else if arg == "--cfg" {
            if let Some(next) = args.get(index + 1) {
                if is_synthetic_fingerprint_cfg(next) {
                    index += 2;
                    continue;
                }
            }
        } else if let Some(rest) = arg.strip_prefix("--cfg=") {
            if is_synthetic_fingerprint_cfg(rest) {
                index += 1;
                continue;
            }
        }

        out.push(args[index].clone());
        index += 1;
    }
    out
}

fn is_blocked_cg_value(value: &str, blocked_cg_keys: &[&str]) -> bool {
    let key = value.split_once('=').map_or(value, |(k, _)| k);
    blocked_cg_keys.contains(&key)
}

fn is_synthetic_fingerprint_cfg(value: &str) -> bool {
    value.starts_with("mires_build_fp=") || value.starts_with("mires_link_fp=")
}

fn has_unstable_options(args: &[String]) -> bool {
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "-Zunstable-options" {
            return true;
        }
        if arg == "-Z" && args.get(index + 1).map(String::as_str) == Some("unstable-options") {
            return true;
        }
        index += 1;
    }
    false
}

fn has_z_threads(args: &[String]) -> bool {
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "-Zthreads" || arg.starts_with("-Zthreads=") {
            return true;
        }
        if arg == "-Z" {
            if let Some(next) = args.get(index + 1) {
                if next == "threads" || next.starts_with("threads=") {
                    return true;
                }
            }
        }
        index += 1;
    }
    false
}

fn is_dependency_crate(args: &[String]) -> bool {
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "--cap-lints=allow" {
            return true;
        }
        if arg == "--cap-lints" && args.get(index + 1).map(String::as_str) == Some("allow") {
            return true;
        }
        index += 1;
    }
    false
}

/// Resolve the adaptive `-Zthreads=N` count for a target or check `rustc` invocation.
///
/// Returns `None` when the invocation already specifies `-Zthreads`, when disabled via
/// `MIRES_RUSTC_THREADS` (`0`, `1`, or falsy), or on single-core hosts.
pub(super) fn resolve_rustc_threads(
    args: &[String],
    env_override: Option<&str>,
    available_cpus: usize,
) -> Option<usize> {
    if has_z_threads(args) {
        return None;
    }
    if let Some(raw) = env_override {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            if let Ok(parsed) = trimmed.parse::<usize>() {
                return (parsed >= 2).then_some(parsed);
            }
            match mires_config::parse_env_bool(trimmed) {
                Some(false) => return None,
                Some(true) => {}
                None => return None,
            }
        }
    }
    if available_cpus <= 1 {
        return None;
    }
    if is_dependency_crate(args) {
        Some((available_cpus / 2).clamp(2, 4))
    } else {
        Some(available_cpus.min(8))
    }
}

fn inject_cfgs(out: &mut Vec<String>, cfgs: &[CfgSpec]) {
    if !has_cfg(out, "mires") {
        out.push("--cfg".to_owned());
        out.push("mires".to_owned());
    }
    if !has_check_cfg(out, "cfg(mires)") {
        out.push("--check-cfg=cfg(mires)".to_owned());
    }
    for spec in cfgs {
        let rendered = spec.to_string();
        if !has_cfg(out, &rendered) {
            out.push("--cfg".to_owned());
            out.push(rendered);
        }
        let expr = spec.check_cfg_expr();
        if !has_check_cfg(out, &expr) {
            out.push(format!("--check-cfg={expr}"));
        }
    }
}

/// Strip `--cfg feature="wasm_js"` when compiling the `getrandom` crate under
/// `getrandom_backend="custom"`.
///
/// Upstream `getrandom` 0.4.x (`src/error.rs`) gates `Error::WEB_CRYPTO` only on
/// `feature = "wasm_js"` on `wasm32-unknown-unknown`, while defining the constant in
/// `src/backends/wasm_js.rs` (which is skipped when `getrandom_backend="custom"` is active).
/// Crates such as `ahash` 0.8.15 unconditionally enable `getrandom/wasm_js` on `wasm32`, so
/// clearing that feature on `getrandom` itself lets Mires's built-in custom CSPRNG backend
/// compile cleanly without requiring downstream lockfile overrides.
fn sanitize_getrandom_wasm_js_feature(args: &mut Vec<String>) {
    if extract_crate_name(args) != Some("getrandom")
        || !has_cfg(args, crate::build_cmd::DEFAULT_GETRANDOM_BACKEND_CFG)
    {
        return;
    }
    const FEATURE_WASM_JS: &str = "feature=\"wasm_js\"";
    let inline = format!("--cfg={FEATURE_WASM_JS}");
    let mut filtered = Vec::with_capacity(args.len());
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == inline {
            index += 1;
            continue;
        }
        if arg == "--cfg" && args.get(index + 1).map(String::as_str) == Some(FEATURE_WASM_JS) {
            index += 2;
            continue;
        }
        filtered.push(std::mem::take(&mut args[index]));
        index += 1;
    }
    *args = filtered;
}

pub(super) fn has_cfg(args: &[String], spec: &str) -> bool {
    let inline = format!("--cfg={spec}");
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == inline {
            return true;
        }
        if arg == "--cfg" && args.get(index + 1).map(String::as_str) == Some(spec) {
            return true;
        }
        index += 1;
    }
    false
}

fn has_check_cfg(args: &[String], expr: &str) -> bool {
    let inline = format!("--check-cfg={expr}");
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == inline {
            return true;
        }
        if arg == "--check-cfg" && args.get(index + 1).map(String::as_str) == Some(expr) {
            return true;
        }
        index += 1;
    }
    false
}

/// Predict the exact output paths rustc/mires-link writes and Cargo expects for a program crate.
fn predict_program_output(args: &[String]) -> Option<ProgramOutputPaths> {
    let mut out_dir: Option<&str> = None;
    let mut crate_name: Option<&str> = None;
    let mut extra_filename: &str = "";

    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "-o" {
            let path = PathBuf::from(args.get(index + 1)?);
            return Some(ProgramOutputPaths {
                raw_output: path.clone(),
                cargo_expected: path,
            });
        }
        if let Some(path) = arg.strip_prefix("-o") {
            if !path.is_empty() {
                let path = PathBuf::from(path);
                return Some(ProgramOutputPaths {
                    raw_output: path.clone(),
                    cargo_expected: path,
                });
            }
        }
        if arg == "--out-dir" {
            out_dir = args.get(index + 1).map(String::as_str);
            index += 2;
            continue;
        }
        if let Some(dir) = arg.strip_prefix("--out-dir=") {
            out_dir = Some(dir);
        } else if arg == "--crate-name" {
            crate_name = args.get(index + 1).map(String::as_str);
            index += 2;
            continue;
        } else if let Some(name) = arg.strip_prefix("--crate-name=") {
            crate_name = Some(name);
        } else if arg == "-C" {
            if let Some(val) = args.get(index + 1) {
                if let Some(ext) = val.strip_prefix("extra-filename=") {
                    extra_filename = ext;
                }
            }
            index += 2;
            continue;
        } else if let Some(ext) = arg.strip_prefix("-Cextra-filename=") {
            extra_filename = ext;
        }
        index += 1;
    }

    let dir = Path::new(out_dir?);
    let name = crate_name?;
    Some(ProgramOutputPaths {
        raw_output: dir.join(format!("{name}{extra_filename}")),
        cargo_expected: dir.join(format!("{name}{extra_filename}.wasm")),
    })
}

/// Predict the `.d` dep-info file written by `rustc` for a program invocation, returning `None`
/// if `--emit` did not request `dep-info`.
pub(crate) fn predict_dep_info_path(
    args: &[String],
    program_output: &ProgramOutputPaths,
) -> Option<PathBuf> {
    let mut has_dep_info = false;
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        let emit_spec = if let Some(val) = arg.strip_prefix("--emit=") {
            Some(val)
        } else if arg == "--emit" {
            index += 1;
            args.get(index).map(String::as_str)
        } else {
            None
        };
        if let Some(spec) = emit_spec {
            for item in spec.split(',') {
                if let Some(explicit) = item.strip_prefix("dep-info=") {
                    if !explicit.is_empty() {
                        return Some(PathBuf::from(explicit));
                    }
                } else if item == "dep-info" {
                    has_dep_info = true;
                }
            }
        }
        index += 1;
    }

    if !has_dep_info {
        return None;
    }

    if program_output.raw_output == program_output.cargo_expected {
        Some(program_output.raw_output.with_extension("d"))
    } else {
        Some(crate::util::append_ext(&program_output.raw_output, ".d"))
    }
}
