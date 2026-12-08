//! Environment skip guards, Cargo workspace/target discovery, and `cargo-mires` binary location.

use std::{
    env,
    ffi::{OsStr, OsString},
    fs,
    path::{Path, PathBuf},
};

use crate::{checkout_root, dylib_filename, BuildError, Result, TOOLCHAIN_ROOT_ENV};

use super::SKIP_BUILD_ENV;

#[derive(Debug, Default)]
pub(super) struct SkipEnv {
    pub(super) skip_build: Option<OsString>,
    pub(super) cargo_cfg_clippy: Option<OsString>,
    pub(super) rustc_wrapper: Option<OsString>,
    pub(super) rustc_workspace_wrapper: Option<OsString>,
}

impl SkipEnv {
    pub(super) fn from_process() -> Self {
        Self {
            skip_build: env::var_os(SKIP_BUILD_ENV),
            cargo_cfg_clippy: env::var_os("CARGO_CFG_CLIPPY"),
            rustc_wrapper: env::var_os("RUSTC_WRAPPER"),
            rustc_workspace_wrapper: env::var_os("RUSTC_WORKSPACE_WRAPPER"),
        }
    }
}

pub(super) fn parse_env_bool(value: Option<&OsStr>) -> Option<bool> {
    let raw = value?.to_str()?.trim();
    if raw.is_empty() {
        return None;
    }
    match raw.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

pub(super) fn wrapper_matches(wrapper: Option<&OsStr>, needle: &str) -> bool {
    let Some(wrapper) = wrapper.filter(|value| !value.is_empty()) else {
        return false;
    };
    let stem_matches = Path::new(wrapper)
        .file_stem()
        .and_then(OsStr::to_str)
        .is_some_and(|stem| stem.eq_ignore_ascii_case(needle));
    let raw_matches = wrapper.to_str().is_some_and(|raw| {
        let trimmed = raw.trim();
        let trimmed = trimmed
            .strip_suffix(".exe")
            .or_else(|| trimmed.strip_suffix(".EXE"))
            .unwrap_or(trimmed);
        trimmed.ends_with(needle)
    });
    stem_matches || raw_matches
}

pub(super) fn manifest_crate_name(manifest_path: &Path) -> Option<String> {
    let contents = fs::read_to_string(manifest_path).ok()?;
    let mut section = "";
    let mut package_name = None;
    let mut lib_name = None;

    for raw_line in contents.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(header) = line.strip_prefix('[') {
            section = header.split(']').next().map_or("", str::trim);
            continue;
        }
        if section != "package" && section != "lib" {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() != "name" {
            continue;
        }
        let value = value.trim();
        let parsed = value
            .strip_prefix('"')
            .and_then(|rest| rest.split('"').next())
            .or_else(|| {
                value
                    .strip_prefix('\'')
                    .and_then(|rest| rest.split('\'').next())
            })
            .filter(|name| !name.is_empty())
            .map(str::to_owned);
        if let Some(name) = parsed {
            if section == "lib" {
                lib_name = Some(name);
            } else if package_name.is_none() {
                package_name = Some(name);
            }
        }
    }

    lib_name.or(package_name)
}

/// Locate the enclosing Cargo target root from a build script `OUT_DIR`.
///
/// Recognizes both standard Cargo layouts:
/// * `<target_root>/<profile>/build/<pkg-hash>/out`
/// * `<target_root>/<triple>/<profile>/build/<pkg-hash>/out`
pub(super) fn derive_cargo_target_root(out_dir: &Path) -> Option<&Path> {
    if out_dir.file_name() != Some(OsStr::new("out")) {
        return None;
    }
    let pkg_dir = out_dir.parent()?;
    pkg_dir.file_name()?;
    let build_dir = pkg_dir.parent()?;
    if build_dir.file_name() != Some(OsStr::new("build")) {
        return None;
    }
    let profile_dir = build_dir.parent()?;
    profile_dir.file_name()?;
    let candidate_root = profile_dir.parent()?;
    candidate_root.file_name()?;

    if has_cargo_target_marker(candidate_root) {
        return Some(candidate_root);
    }

    if let Some(parent) = candidate_root.parent().filter(|p| p.file_name().is_some()) {
        if has_cargo_target_marker(parent)
            || candidate_root
                .file_name()
                .and_then(OsStr::to_str)
                .is_some_and(looks_like_target_triple)
        {
            return Some(parent);
        }
    }

    Some(candidate_root)
}

pub(super) fn has_cargo_target_marker(dir: &Path) -> bool {
    dir.join(".cargo-lock").is_file()
        || dir.join("CACHEDIR.TAG").is_file()
        || dir.join(".rustc_info.json").is_file()
}

pub(super) fn looks_like_target_triple(name: &str) -> bool {
    let Some((arch, rest)) = name.split_once('-') else {
        return false;
    };
    if rest.is_empty() {
        return false;
    }
    let known_arch = matches!(
        arch,
        "aarch64"
            | "aarch64_be"
            | "aarch64v8r"
            | "amdgcn"
            | "arm"
            | "arm64_32"
            | "arm64e"
            | "arm64ec"
            | "armeb"
            | "armebv7r"
            | "avr"
            | "bpfeb"
            | "bpfel"
            | "csky"
            | "hexagon"
            | "i386"
            | "i586"
            | "i686"
            | "loongarch32"
            | "loongarch64"
            | "m68k"
            | "mires32"
            | "msp430"
            | "nvptx64"
            | "powerpc"
            | "powerpc64"
            | "powerpc64le"
            | "s390x"
            | "sparc"
            | "sparc64"
            | "sparcv9"
            | "wasm32"
            | "wasm32v1"
            | "wasm64"
            | "x86_64"
            | "x86_64h"
            | "xtensa"
    ) || arch.starts_with("armv")
        || arch.starts_with("mips")
        || arch.starts_with("riscv")
        || arch.starts_with("thumbv");
    if !known_arch {
        return false;
    }
    rest.contains('-')
        || rest.starts_with("wasi")
        || matches!(rest, "none" | "unwind" | "emscripten")
}

pub(super) fn resolve_manifest_and_dir(path: &Path) -> (PathBuf, PathBuf) {
    let is_manifest_file = path.file_name() == Some(OsStr::new("Cargo.toml")) || path.is_file();
    if is_manifest_file {
        let dir = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        (path.to_path_buf(), dir)
    } else {
        (path.join("Cargo.toml"), path.to_path_buf())
    }
}

pub(super) fn resolve_toolchain_root(configured: Option<&Path>) -> Option<PathBuf> {
    resolve_toolchain_root_from(
        configured,
        env::var_os(TOOLCHAIN_ROOT_ENV).as_deref(),
        env::var_os("JSC_SPIKE_ROOT").as_deref(),
        &checkout_root(),
    )
}

pub(super) fn resolve_toolchain_root_from(
    configured: Option<&Path>,
    mires_root_env: Option<&OsStr>,
    legacy_root_env: Option<&OsStr>,
    checkout: &Path,
) -> Option<PathBuf> {
    if let Some(root) = configured {
        return Some(root.to_path_buf());
    }
    if let Some(env_root) = mires_root_env
        .filter(|value| !value.is_empty())
        .or_else(|| legacy_root_env.filter(|value| !value.is_empty()))
    {
        return Some(PathBuf::from(env_root));
    }
    is_mires_root(checkout).then(|| checkout.to_path_buf())
}

pub(super) fn is_mires_root(dir: &Path) -> bool {
    dir.join("rust-toolchain.toml").is_file()
        && dir.join("scripts").join("build_sysroot.sh").is_file()
}

pub(super) fn cargo_mires_bin_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "cargo-mires.exe"
    } else {
        "cargo-mires"
    }
}

pub(super) fn jsc_link_bin_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "jsc-link.exe"
    } else {
        "jsc-link"
    }
}

pub(super) fn watched_toolchain_binaries(root: &Path) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(dylib) = dylib_filename() {
        candidates.push(root.join("target").join("release").join(dylib));
        candidates.push(root.join("lib").join(dylib));
        candidates.push(root.join("bin").join(dylib));
    }
    let linker = jsc_link_bin_name();
    candidates.push(root.join("target").join("release").join(linker));
    candidates.push(root.join("bin").join(linker));
    candidates
}

pub(super) fn default_cargo_bin_dir() -> Option<PathBuf> {
    cargo_bin_dir_from_env(
        env::var_os("CARGO_HOME").as_deref(),
        env::var_os("HOME")
            .filter(|value| !value.is_empty())
            .or_else(|| env::var_os("USERPROFILE").filter(|value| !value.is_empty()))
            .as_deref(),
    )
}

pub(super) fn cargo_bin_dir_from_env(
    cargo_home: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Option<PathBuf> {
    if let Some(cargo_home) = cargo_home.filter(|value| !value.is_empty()) {
        return Some(PathBuf::from(cargo_home).join("bin"));
    }
    home.filter(|value| !value.is_empty())
        .map(|home| PathBuf::from(home).join(".cargo").join("bin"))
}

pub(super) fn locate_cargo_mires(toolchain_root: Option<&Path>) -> Result<PathBuf> {
    let cargo_bin = default_cargo_bin_dir();
    locate_cargo_mires_in(
        toolchain_root,
        cargo_bin.as_deref(),
        env::var_os("PATH").as_deref(),
    )
}

pub(super) fn locate_cargo_mires_in(
    toolchain_root: Option<&Path>,
    cargo_bin_dir: Option<&Path>,
    path_var: Option<&OsStr>,
) -> Result<PathBuf> {
    let bin = cargo_mires_bin_name();
    let mut searched = Vec::new();

    if let Some(root) = toolchain_root {
        let candidates = [
            root.join("target").join("release").join(bin),
            root.join("target").join("debug").join(bin),
            root.join("bin").join(bin),
        ];
        for candidate in candidates {
            if candidate.is_file() {
                return Ok(candidate);
            }
            searched.push(candidate);
        }
    }

    if let Some(cargo_bin) = cargo_bin_dir {
        let candidate = cargo_bin.join(bin);
        if candidate.is_file() {
            return Ok(candidate);
        }
        searched.push(candidate);
    }

    if let Some(paths) = path_var {
        for dir in env::split_paths(paths) {
            let candidate = dir.join(bin);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    searched.push(PathBuf::from(format!("$PATH/{bin}")));

    Err(BuildError::CargoMiresMissing { searched })
}

pub(super) fn collect_rs_paths(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if path.is_dir() {
            if name != "target" && !name.starts_with('.') {
                collect_rs_paths(&path, out);
            }
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}
