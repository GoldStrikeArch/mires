//! Target RUSTFLAGS synthesis, Cargo default env knobs, and build/link fingerprinting.

use std::env;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

use mires_config::EnvKnob;

use crate::cli::{CfgSpec, PanicMode, Profile};
use crate::sysroot::ToolchainInfo;
use crate::util::fingerprint;

/// Default `getrandom` backend cfg automatically injected unless the user explicitly configures
/// `getrandom_backend` via `--cfg`, `[package.metadata.mires] cfgs`, `RUSTFLAGS`, or
/// `CARGO_TARGET_*_RUSTFLAGS`.
pub(crate) const DEFAULT_GETRANDOM_BACKEND_CFG: &str = "getrandom_backend=\"custom\"";

const GETRANDOM_BACKEND_KEY: &str = "getrandom_backend";

pub(crate) fn default_getrandom_backend_cfg() -> CfgSpec {
    CfgSpec::KeyValue {
        key: GETRANDOM_BACKEND_KEY.to_owned(),
        value: "\"custom\"".to_owned(),
    }
}

/// Extracts the identifier key from a raw `RUSTFLAGS` `--cfg` token (`"foo"` -> `"foo"`,
/// `"foo=\"bar\""` -> `"foo"`).
fn cfg_spec_key(spec: &str) -> &str {
    let trimmed = spec.trim();
    match trimmed.split_once('=') {
        Some((key, _)) => key.trim(),
        None => trimmed,
    }
}

/// Splits a `RUSTFLAGS`-formatted string into shell-like tokens, honoring single/double quotes
/// and backslash escapes.
fn split_rustflags_tokens(flags: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;

    for ch in flags.chars() {
        if escaped {
            current.push(ch);
            in_token = true;
            escaped = false;
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                current.push(ch);
            }
            in_token = true;
            continue;
        }
        if in_double {
            match ch {
                '\\' => escaped = true,
                '"' => in_double = false,
                _ => current.push(ch),
            }
            in_token = true;
            continue;
        }
        match ch {
            '\\' => {
                escaped = true;
                in_token = true;
            }
            '\'' => {
                in_single = true;
                in_token = true;
            }
            '"' => {
                in_double = true;
                in_token = true;
            }
            c if c.is_ascii_whitespace() => {
                if in_token {
                    tokens.push(std::mem::take(&mut current));
                    in_token = false;
                }
            }
            _ => {
                current.push(ch);
                in_token = true;
            }
        }
    }
    if in_token {
        tokens.push(current);
    }
    tokens
}

/// Returns `true` when `flags` contains `--cfg <key>` / `--cfg <key>=...` or
/// `--cfg=<key>` / `--cfg=<key>=...`. Ignores `--check-cfg`.
pub(crate) fn rustflags_has_cfg(flags: &str, key: &str) -> bool {
    let tokens = split_rustflags_tokens(flags);
    let mut i = 0;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok == "--cfg" {
            if let Some(next) = tokens.get(i + 1) {
                if cfg_spec_key(next) == key {
                    return true;
                }
            }
            i += 2;
            continue;
        }
        if let Some(rest) = tok.strip_prefix("--cfg=") {
            if cfg_spec_key(rest) == key {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Returns `cfgs` with [`DEFAULT_GETRANDOM_BACKEND_CFG`] appended unless `getrandom_backend`
/// is already supplied in `cfgs`, `target_rustflags` (`CARGO_TARGET_*_RUSTFLAGS`), or
/// `global_rustflags` (`RUSTFLAGS`).
pub(crate) fn effective_cfgs(
    cfgs: &[CfgSpec],
    target_rustflags: Option<&str>,
    global_rustflags: Option<&str>,
) -> Vec<CfgSpec> {
    let mut out = cfgs.to_vec();
    let user_specified = out.iter().any(|spec| spec.key() == GETRANDOM_BACKEND_KEY)
        || target_rustflags.is_some_and(|flags| rustflags_has_cfg(flags, GETRANDOM_BACKEND_KEY))
        || global_rustflags.is_some_and(|flags| rustflags_has_cfg(flags, GETRANDOM_BACKEND_KEY));
    if !user_specified {
        out.push(default_getrandom_backend_cfg());
    }
    out
}

pub(crate) fn build_target_rustflags(
    existing: Option<&str>,
    build_fp: Option<&str>,
    cfgs: &[CfgSpec],
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(existing) = existing.filter(|s| !s.trim().is_empty()) {
        parts.push(existing.to_owned());
    }
    parts.push("--cfg mires --check-cfg=cfg(mires)".to_owned());
    if let Some(fp) = build_fp {
        parts.push(format!("--cfg mires_build_fp=\"{fp}\""));
    }
    for spec in cfgs {
        parts.push(format!("--cfg {spec}"));
        parts.push(format!("--check-cfg={}", spec.check_cfg_expr()));
    }
    parts.join(" ")
}

pub(crate) const ENV_CODEGEN_UNITS: &str = "MIRES_CODEGEN_UNITS";
pub(crate) const ENV_CARGO_INCREMENTAL: &str = "CARGO_INCREMENTAL";
pub(crate) const ENV_CACHE_DIR: &str = EnvKnob::CacheDir.name();
pub(crate) const ENV_CACHE_DISABLE: &str = EnvKnob::CacheDisable.name();
pub(crate) const DEFAULT_DEV_CODEGEN_UNITS: u32 = 16;
pub(crate) const DEFAULT_RELEASE_CODEGEN_UNITS: u32 = 1;
const MAX_CODEGEN_UNITS: u32 = 256;
const DEFAULT_CACHE_DIR_NAME: &str = "mires-cache";

pub(crate) fn resolve_codegen_units(profile: Profile) -> u32 {
    resolve_codegen_units_with_override(profile, env::var(ENV_CODEGEN_UNITS).ok().as_deref())
}

pub(crate) fn resolve_codegen_units_with_override(
    profile: Profile,
    env_override: Option<&str>,
) -> u32 {
    if let Some(parsed) = env_override
        .map(str::trim)
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&n| n > 0)
    {
        return parsed.clamp(1, MAX_CODEGEN_UNITS);
    }
    match profile {
        Profile::Dev | Profile::ReleaseFast => DEFAULT_DEV_CODEGEN_UNITS,
        Profile::ReleaseSpeed | Profile::ReleaseSize => DEFAULT_RELEASE_CODEGEN_UNITS,
    }
}

pub(crate) fn default_cargo_incremental(
    profile: Profile,
    existing: Option<&OsStr>,
) -> Option<&'static str> {
    match profile {
        Profile::Dev | Profile::ReleaseFast if existing.is_none() => Some("1"),
        Profile::Dev | Profile::ReleaseFast | Profile::ReleaseSpeed | Profile::ReleaseSize => None,
    }
}

pub(crate) fn resolve_default_cache_dir(
    target_dir: &Path,
    existing_cache_dir: Option<&OsStr>,
    cache_disable: Option<&OsStr>,
) -> Option<PathBuf> {
    if existing_cache_dir.is_some() || cache_disable.is_some_and(|v| v == OsStr::new("1")) {
        return None;
    }
    Some(target_dir.join(DEFAULT_CACHE_DIR_NAME))
}

pub(crate) fn apply_default_cargo_env(
    cmd: &mut Command,
    profile: Profile,
    target_dir: Option<&Path>,
) {
    if let Some(val) =
        default_cargo_incremental(profile, env::var_os(ENV_CARGO_INCREMENTAL).as_deref())
    {
        cmd.env(ENV_CARGO_INCREMENTAL, val);
    }
    if let Some(target_dir) = target_dir {
        if let Some(cache_dir) = resolve_default_cache_dir(
            target_dir,
            env::var_os(ENV_CACHE_DIR).as_deref(),
            env::var_os(ENV_CACHE_DISABLE).as_deref(),
        ) {
            // Cargo spawns `rustc` / `mires-link` in the workspace root rather than the caller's
            // CWD, so resolve relative `--target-dir` paths up front.
            let resolved = if cache_dir.is_relative() {
                env::current_dir()
                    .map(|cwd| cwd.join(&cache_dir))
                    .unwrap_or(cache_dir)
            } else {
                cache_dir
            };
            cmd.env(ENV_CACHE_DIR, resolved);
        }
    }
}

/// Collect currently set link-affecting environment overrides in deterministic order.
///
/// Derived from [`EnvKnob::ALL`] so `cargo-mires`'s link fingerprint (`mires_link_fp`) and
/// `cargo mires test`'s build fingerprint stay in lockstep with `mires-link` without invalidating
/// cached dependency `.rlib`s.
pub(crate) fn collect_link_env_overrides() -> Vec<(String, String)> {
    EnvKnob::ALL
        .iter()
        .copied()
        .filter(|knob| knob.affects_link_fingerprint())
        .filter_map(|knob| {
            let key = knob.name();
            env::var_os(key).map(|val| (key.to_owned(), val.to_string_lossy().into_owned()))
        })
        .collect()
}

/// Compute Cargo's dependency-wide build fingerprint (`--cfg mires_build_fp="..."`).
///
/// Intentionally hashes `dylib_sha256` (not `mires_link_sha256`) so rebuilding `mires-link`
/// or `runtime/shim.js` preserves cached dependency `.rlib`s and only relinks the program.
pub(crate) fn compute_build_fp(
    toolchain: &ToolchainInfo,
    panic: PanicMode,
    emit_args: &[String],
    cfgs: &[CfgSpec],
    codegen_units: u32,
) -> String {
    let sysroot = toolchain.sysroot_dir.to_string_lossy();
    let emit_joined = emit_args.join("\n");
    let cfgs_joined: String = cfgs
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    let cgu = format!("cgu={codegen_units}");
    fingerprint(&[
        toolchain.dylib_sha256.as_str(),
        sysroot.as_ref(),
        panic.as_str(),
        &emit_joined,
        &cfgs_joined,
        &cgu,
    ])
}

/// Compute Cargo's program-only link fingerprint (`--cfg mires_link_fp="..."`).
///
/// Hashes `mires_link_sha256` (which embeds `runtime/shim.js`), all linker args, and any
/// link-affecting environment overrides so Cargo never reuses stale `.artifacts.json` /
/// `.mjs` / `.d.mts` outputs when `mires-link` or the runtime shim changes.
pub(crate) fn compute_link_fp(
    toolchain: &ToolchainInfo,
    link_args: &[String],
    link_env_overrides: &[(String, String)],
) -> String {
    let link_joined = link_args.join("\n");
    let mut parts: Vec<String> = Vec::with_capacity(2 + link_env_overrides.len());
    parts.push(toolchain.mires_link_sha256.as_str().to_owned());
    parts.push(link_joined);
    for (key, value) in link_env_overrides {
        parts.push(format!("{key}={value}"));
    }
    let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
    fingerprint(&refs)
}
