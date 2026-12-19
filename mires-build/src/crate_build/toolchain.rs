//! Environment skip guards, Cargo workspace/target discovery, and `cargo-mires` binary location.

use std::{
    collections::BTreeSet,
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
    pub(super) rust_analyzer_internals: Option<OsString>,
    pub(super) ra_proc_macro_client: Option<OsString>,
}

impl SkipEnv {
    pub(super) fn from_process() -> Self {
        Self {
            skip_build: env::var_os(SKIP_BUILD_ENV),
            cargo_cfg_clippy: env::var_os("CARGO_CFG_CLIPPY"),
            rustc_wrapper: env::var_os("RUSTC_WRAPPER"),
            rustc_workspace_wrapper: env::var_os("RUSTC_WORKSPACE_WRAPPER"),
            rust_analyzer_internals: env::var_os("RUST_ANALYZER_INTERNALS"),
            ra_proc_macro_client: env::var_os("RA_PROC_MACRO_CLIENT"),
        }
    }
}

pub(super) fn env_var_enabled(value: Option<&OsStr>) -> bool {
    let Some(raw) = value.filter(|v| !v.is_empty()) else {
        return false;
    };
    parse_env_bool(Some(raw)) != Some(false)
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

pub(super) fn wrapper_contains(wrapper: Option<&OsStr>, needle: &str) -> bool {
    let Some(wrapper) = wrapper.filter(|value| !value.is_empty()) else {
        return false;
    };
    let needle_lower = needle.to_ascii_lowercase();
    wrapper
        .to_string_lossy()
        .to_ascii_lowercase()
        .contains(&needle_lower)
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

/// Locate the enclosing Cargo target root from a build script `OUT_DIR` or any subdirectory
/// beneath it (e.g. `OUT_DIR/client`).
///
/// Recognizes both standard Cargo layouts:
/// * `<target_root>/<profile>/build/<pkg-hash>/out[/...]`
/// * `<target_root>/<triple>/<profile>/build/<pkg-hash>/out[/...]`
pub(super) fn derive_cargo_target_root(out_dir: &Path) -> Option<&Path> {
    for ancestor in out_dir.ancestors() {
        if let Some(root) = derive_cargo_target_root_at_out(ancestor) {
            return Some(root);
        }
    }
    None
}

fn derive_cargo_target_root_at_out(out_dir: &Path) -> Option<&Path> {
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
        &checkout_root(),
    )
}

pub(super) fn resolve_toolchain_root_from(
    configured: Option<&Path>,
    mires_root_env: Option<&OsStr>,
    checkout: &Path,
) -> Option<PathBuf> {
    if let Some(root) = configured {
        return Some(root.to_path_buf());
    }
    if let Some(env_root) = mires_root_env.filter(|value| !value.is_empty()) {
        return Some(PathBuf::from(env_root));
    }
    is_mires_root(checkout).then(|| checkout.to_path_buf())
}

pub(super) fn is_mires_root(dir: &Path) -> bool {
    dir.join("rust-toolchain.toml").is_file()
        && dir.join("patches").is_dir()
        && dir.join("mires-std").is_dir()
}

pub(super) fn cargo_mires_bin_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "cargo-mires.exe"
    } else {
        "cargo-mires"
    }
}

pub(super) fn mires_link_bin_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "mires-link.exe"
    } else {
        "mires-link"
    }
}

pub(super) fn watched_toolchain_binaries(root: &Path) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(dylib) = dylib_filename() {
        candidates.push(root.join("target").join("release").join(dylib));
        candidates.push(root.join("lib").join(dylib));
        candidates.push(root.join("bin").join(dylib));
    }
    let linker = mires_link_bin_name();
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
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        let Ok(entries) = fs::read_dir(&current) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if path.is_dir() {
                if name != "target" && !name.starts_with('.') {
                    stack.push(path);
                }
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                out.push(path);
            }
        }
    }
}

/// Iteratively discover sibling/child `.rs` files referenced by out-of-line `mod foo;`
/// (and `#[path = "..."] mod foo;`) declarations starting from `entry_rs`.
pub(super) fn collect_sibling_mod_rs_files(entry_rs: &Path) -> Vec<PathBuf> {
    let mut visited = BTreeSet::new();
    let mut discovered = Vec::new();
    let mut worklist = vec![(entry_rs.to_path_buf(), true)];
    visited.insert(entry_rs.to_path_buf());

    while let Some((file_path, is_root)) = worklist.pop() {
        let Ok(src) = fs::read_to_string(&file_path) else {
            continue;
        };
        let parent_dir = file_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = file_path.file_name().and_then(OsStr::to_str);
        let uses_parent_directly =
            is_root || matches!(file_name, Some("mod.rs" | "lib.rs" | "main.rs"));
        let mod_base_dir = if uses_parent_directly {
            parent_dir.to_path_buf()
        } else if let Some(stem) = file_path.file_stem().and_then(OsStr::to_str) {
            parent_dir.join(stem)
        } else {
            parent_dir.to_path_buf()
        };

        for (mod_name, path_attr) in extract_out_of_line_mods(&src) {
            let candidate = if let Some(custom_rel) = path_attr {
                let p = join_slash_relative(&mod_base_dir, &custom_rel);
                if p.is_file() {
                    Some(p)
                } else {
                    let alt = join_slash_relative(parent_dir, &custom_rel);
                    alt.is_file().then_some(alt)
                }
            } else {
                let flat = mod_base_dir.join(format!("{mod_name}.rs"));
                if flat.is_file() {
                    Some(flat)
                } else {
                    let nested = mod_base_dir.join(&mod_name).join("mod.rs");
                    nested.is_file().then_some(nested)
                }
            };

            if let Some(found) = candidate {
                if visited.insert(found.clone()) {
                    discovered.push(found.clone());
                    worklist.push((found, false));
                }
            }
        }
    }

    discovered.sort();
    discovered
}

/// Scan `.rs` files for `include_str!("...")` and `include_bytes!("...")` literal paths
/// and return existing resolved asset paths.
pub(super) fn collect_included_asset_paths(rs_files: &[PathBuf]) -> Vec<PathBuf> {
    let mut assets = BTreeSet::new();
    for rs_path in rs_files {
        let Ok(src) = fs::read_to_string(rs_path) else {
            continue;
        };
        let base_dir = rs_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        for rel in extract_include_macro_literals(&src) {
            let candidate = join_slash_relative(base_dir, &rel);
            if candidate.is_file() {
                assets.insert(candidate);
            }
        }
    }
    assets.into_iter().collect()
}

fn join_slash_relative(base: &Path, rel: &str) -> PathBuf {
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return rel_path.to_path_buf();
    }
    let mut out = base.to_path_buf();
    for seg in rel.split(['/', '\\']) {
        if seg.is_empty() || seg == "." {
            continue;
        }
        out = out.join(seg);
    }
    out
}

/// Strip Rust `//` and nested `/* ... */` comments while preserving string literals verbatim.
fn strip_rust_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut block_depth = 0usize;

    while i < bytes.len() {
        if block_depth > 0 {
            if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                block_depth += 1;
                i += 2;
            } else if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                block_depth -= 1;
                i += 2;
                out.push(' ');
            } else {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            continue;
        }

        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
            block_depth = 1;
            i += 2;
            continue;
        }

        // Raw string literal: r"...", r#"..."#, br#"..."#
        if (bytes[i] == b'r' || (bytes[i] == b'b' && bytes.get(i + 1) == Some(&b'r')))
            && (i == 0 || !is_ident_continue_byte(bytes[i - 1]))
        {
            if let Some(end) = scan_raw_string_end(bytes, i) {
                out.push_str(&src[i..end]);
                i = end;
                continue;
            }
        }

        // Normal string literal
        if bytes[i] == b'"' {
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(bytes.len());
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            out.push_str(&src[start..i]);
            continue;
        }

        let ch = src[i..]
            .chars()
            .next()
            .expect("invariant: valid UTF-8 char");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_ident_start_byte(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_continue_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn scan_raw_string_end(bytes: &[u8], start: usize) -> Option<usize> {
    let mut j = start;
    if bytes.get(j) == Some(&b'b') {
        j += 1;
    }
    if bytes.get(j) != Some(&b'r') {
        return None;
    }
    j += 1;
    let mut hashes = 0usize;
    while bytes.get(j) == Some(&b'#') {
        hashes += 1;
        j += 1;
    }
    if bytes.get(j) != Some(&b'"') {
        return None;
    }
    j += 1;
    while j < bytes.len() {
        if bytes[j] == b'"' {
            let mut matched = 0usize;
            while matched < hashes && bytes.get(j + 1 + matched) == Some(&b'#') {
                matched += 1;
            }
            if matched == hashes {
                return Some(j + 1 + hashes);
            }
        }
        j += 1;
    }
    Some(bytes.len())
}

fn parse_rust_string_literal(s: &str) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
    if bytes.first() == Some(&b'"') {
        let mut out = String::new();
        let mut i = 1usize;
        while i < bytes.len() {
            match bytes[i] {
                b'\\' => {
                    let next = *bytes.get(i + 1)?;
                    match next {
                        b'\\' => out.push('\\'),
                        b'"' => out.push('"'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        _ => return None,
                    }
                    i += 2;
                }
                b'"' => return Some((out, i + 1)),
                _ => {
                    let ch = s[i..].chars().next()?;
                    out.push(ch);
                    i += ch.len_utf8();
                }
            }
        }
        return None;
    }

    if bytes.first() == Some(&b'r') {
        let mut i = 1usize;
        let mut hashes = 0usize;
        while bytes.get(i) == Some(&b'#') {
            hashes += 1;
            i += 1;
        }
        if bytes.get(i) != Some(&b'"') {
            return None;
        }
        i += 1;
        let content_start = i;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                let mut matched = 0usize;
                while matched < hashes && bytes.get(i + 1 + matched) == Some(&b'#') {
                    matched += 1;
                }
                if matched == hashes {
                    return Some((s[content_start..i].to_owned(), i + 1 + hashes));
                }
            }
            i += 1;
        }
    }
    None
}

fn extract_out_of_line_mods(src: &str) -> Vec<(String, Option<String>)> {
    let cleaned = strip_rust_comments(src);
    let mut results = Vec::new();
    let mut pending_path: Option<String> = None;

    for raw_line in cleaned.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }

        if let Some(attr) = parse_path_attribute(line) {
            pending_path = Some(attr);
            continue;
        }

        if line.starts_with('#') {
            continue;
        }

        if let Some(mod_name) = parse_mod_decl_line(line) {
            results.push((mod_name, pending_path.take()));
        } else {
            pending_path = None;
        }
    }

    results
}

fn parse_path_attribute(line: &str) -> Option<String> {
    let inner = line.strip_prefix("#[")?.strip_suffix(']')?.trim();
    let rest = inner.strip_prefix("path")?.trim_start();
    let rest = rest.strip_prefix('=')?.trim();
    let (val, consumed) = parse_rust_string_literal(rest)?;
    if rest[consumed..].trim().is_empty() && !val.is_empty() {
        Some(val)
    } else {
        None
    }
}

fn parse_mod_decl_line(line: &str) -> Option<String> {
    let mut rest = line.trim();
    // Skip optional `pub` or `pub(...)` visibility prefix.
    if let Some(after_pub) = rest.strip_prefix("pub") {
        let next = after_pub.as_bytes().first().copied();
        if next == Some(b'(') {
            let close = after_pub.find(')')?;
            rest = after_pub[close + 1..].trim_start();
        } else if next.is_some_and(|b| b.is_ascii_whitespace()) {
            rest = after_pub.trim_start();
        }
    }
    let after_mod = rest.strip_prefix("mod")?;
    if !after_mod
        .as_bytes()
        .first()
        .is_some_and(|b| b.is_ascii_whitespace())
    {
        return None;
    }
    let after_mod = after_mod.trim_start();
    let after_mod = after_mod.strip_prefix("r#").unwrap_or(after_mod);
    let ident_len = after_mod
        .bytes()
        .take_while(|&b| is_ident_continue_byte(b))
        .count();
    if ident_len == 0 || !is_ident_start_byte(after_mod.as_bytes()[0]) {
        return None;
    }
    let ident = &after_mod[..ident_len];
    let tail = after_mod[ident_len..].trim_start();
    tail.starts_with(';').then(|| ident.to_owned())
}

fn extract_include_macro_literals(src: &str) -> Vec<String> {
    let cleaned = strip_rust_comments(src);
    let bytes = cleaned.as_bytes();
    let mut results = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        // Skip string literals so mentions inside strings are not matched.
        if (bytes[i] == b'r' || (bytes[i] == b'b' && bytes.get(i + 1) == Some(&b'r')))
            && (i == 0 || !is_ident_continue_byte(bytes[i - 1]))
        {
            if let Some(end) = scan_raw_string_end(bytes, i) {
                i = end;
                continue;
            }
        }
        if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(bytes.len());
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }

        let is_word_boundary = i == 0 || !is_ident_continue_byte(bytes[i - 1]);
        if is_word_boundary {
            let tail = &cleaned[i..];
            let matched = tail
                .strip_prefix("include_str!")
                .or_else(|| tail.strip_prefix("include_bytes!"));
            if let Some(after_macro) = matched {
                let trimmed = after_macro.trim_start();
                let close_delim = match trimmed.as_bytes().first() {
                    Some(b'(') => Some(b')'),
                    Some(b'[') => Some(b']'),
                    Some(b'{') => Some(b'}'),
                    _ => None,
                };
                if let Some(close) = close_delim {
                    let arg = trimmed[1..].trim_start();
                    if let Some((literal, consumed)) = parse_rust_string_literal(arg) {
                        let after_lit = arg[consumed..].trim_start();
                        if after_lit.as_bytes().first() == Some(&close) && !literal.is_empty() {
                            results.push(literal);
                        }
                    }
                }
            }
        }
        i += 1;
    }

    results
}
