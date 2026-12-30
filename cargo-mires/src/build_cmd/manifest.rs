//! Raw Cargo artifact & sidecar discovery, dev `.parts/` sync, and artifact manifest extraction.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::OsString;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use mires_config::{Artifact, ArtifactManifest, EntryKind, JsonChunkInfo, Sha256Hex};

use crate::error::{io_err, MiresError, Result};
use crate::util::{
    append_ext, collect_cargo_artifact_dirs,
    find_artifact_manifest as find_single_artifact_manifest,
};

use super::local_assets::{
    any_esm_specifier, for_each_esm_specifier, join_posix_relative, join_posix_segments,
    EsmSpecifierKind, EsmSpecifierSpan,
};
use super::publish::{external_shim_relative_path_str, same_existing_file};

/// Locate the actual output path `rustc` / `mires-link` wrote (inside `deps/` or
/// Cargo 1.102+'s `build/<pkg>/<hash>/out/`), where `.map`, `.d.ts`, and `.artifacts.json`
/// sidecars reside.
pub(super) fn locate_raw_artifact(
    uplifted: &Path,
    recorded_raw: Option<&Path>,
    uplifted_bytes: &[u8],
) -> PathBuf {
    if let Some(raw) = recorded_raw {
        if raw.is_file() {
            return raw.to_path_buf();
        }
    }

    if has_any_sidecar(uplifted) {
        return uplifted.to_path_buf();
    }

    let (Some(parent), Some(file_name)) = (uplifted.parent(), uplifted.file_name()) else {
        return uplifted.to_path_buf();
    };
    let stem = uplifted.file_stem().and_then(|s| s.to_str());
    let crate_stem = stem.map(|s| s.replace('-', "_"));
    let ext = uplifted.extension().and_then(|s| s.to_str());

    let mut best_match: Option<((u8, SystemTime), PathBuf)> = None;
    for dir in collect_cargo_artifact_dirs(parent) {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let candidate = entry.path();
            if !candidate.is_file() {
                continue;
            }
            let Some(name) = candidate.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let is_exact_bare =
                stem.is_some_and(|s| name == s) || crate_stem.as_deref().is_some_and(|s| name == s);
            let cand_ext = candidate.extension().and_then(|e| e.to_str());
            let cand_stem = candidate.file_stem().and_then(|s| s.to_str());
            let is_exact_ext = cand_ext == ext
                && (stem.is_some_and(|s| cand_stem == Some(s))
                    || crate_stem.as_deref().is_some_and(|s| cand_stem == Some(s)));
            let is_prefixed = stem.is_some_and(|s| {
                name.starts_with(s) && name.as_bytes().get(s.len()) == Some(&b'-')
            }) || crate_stem.as_deref().is_some_and(|s| {
                name.starts_with(s) && name.as_bytes().get(s.len()) == Some(&b'-')
            });
            let is_bare = is_exact_bare || cand_ext.is_none();
            let matches_name = is_exact_bare
                || is_exact_ext
                || (is_prefixed && (cand_ext.is_none() || cand_ext == ext));
            if !matches_name {
                continue;
            }
            if !fs::read(&candidate).is_ok_and(|bytes| bytes == uplifted_bytes) {
                continue;
            }
            let rank = match (has_any_sidecar(&candidate), is_bare) {
                (true, true) => 4,
                (true, false) => 3,
                (false, true) => 2,
                (false, false) => 1,
            };
            let modified = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(UNIX_EPOCH);
            let key = (rank, modified);
            if best_match
                .as_ref()
                .is_none_or(|(best_key, best_p)| (key, &candidate) > (*best_key, best_p))
            {
                best_match = Some((key, candidate));
            }
        }
    }

    if let Some((_, found)) = best_match {
        return found;
    }

    let deps_dir = parent.join("deps");
    if let Some(stem) = stem {
        let bare_candidates = [deps_dir.join(stem), deps_dir.join(stem.replace('-', "_"))];
        for candidate in bare_candidates {
            if candidate.is_file() && has_any_sidecar(&candidate) {
                return candidate;
            }
        }
    }
    let direct_dep = deps_dir.join(file_name);
    if direct_dep.is_file() {
        return direct_dep;
    }

    uplifted.to_path_buf()
}

fn has_any_sidecar(path: &Path) -> bool {
    append_ext(path, ".map").is_file()
        || path.with_extension("d.ts").is_file()
        || append_ext(path, ".artifacts.json").is_file()
        || parts_dir_for(path).is_some_and(|dir| dir.is_dir())
}

fn parts_dir_for(path: &Path) -> Option<PathBuf> {
    let parent = path.parent()?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())?;
    Some(parent.join(format!("{stem}.parts")))
}

pub(super) fn find_parts_dir(raw: &Path, uplifted: &Path) -> Option<PathBuf> {
    if let Some(primary) = parts_dir_for(raw) {
        if primary.is_dir() {
            return Some(primary);
        }
    }
    if let Some(fallback) = parts_dir_for(uplifted) {
        if fallback.is_dir() {
            return Some(fallback);
        }
    }
    None
}

const PARALLEL_PARTS_THRESHOLD: usize = 32;
const MAX_PARTS_SYNC_THREADS: usize = 8;
const DEV_HASH_HEADER_PREFIX: &[u8] = b"// mires-dev-hash:";
/// `// mires-dev-hash:` (18) + 32 hex chars + `\n` (1) = 51 bytes.
const DEV_HASH_HEADER_MIN_LEN: u64 = 51;
const DEV_HASH_HEADER_PROBE_BYTES: usize = 64;

pub(super) fn publish_parts_dir(src_dir: &Path, dst_dir: &Path) -> Result<(u64, Vec<PathBuf>)> {
    let mut src_files: BTreeMap<OsString, PathBuf> = BTreeMap::new();
    let entries = fs::read_dir(src_dir).map_err(|err| {
        io_err(
            format!("failed to read dev parts directory `{}`", src_dir.display()),
            err,
        )
    })?;
    for entry in entries {
        let entry = entry.map_err(|err| {
            io_err(
                format!(
                    "failed to iterate dev parts directory `{}`",
                    src_dir.display()
                ),
                err,
            )
        })?;
        let file_type = entry.file_type().map_err(|err| {
            io_err(
                format!("failed to inspect `{}`", entry.path().display()),
                err,
            )
        })?;
        if file_type.is_file() {
            src_files.insert(entry.file_name(), entry.path());
        }
    }

    if same_existing_file(src_dir, dst_dir) {
        let mut total_bytes = 0u64;
        let mut paths = Vec::with_capacity(src_files.len());
        for src_path in src_files.values() {
            total_bytes += fs::metadata(src_path).map(|m| m.len()).unwrap_or(0);
            paths.push(src_path.clone());
        }
        return Ok((total_bytes, paths));
    }

    fs::create_dir_all(dst_dir).map_err(|err| {
        io_err(
            format!(
                "failed to create dev parts directory `{}`",
                dst_dir.display()
            ),
            err,
        )
    })?;

    let pairs: Vec<(&Path, PathBuf)> = src_files
        .iter()
        .map(|(name, src_path)| (src_path.as_path(), dst_dir.join(name)))
        .collect();

    let total_bytes = sync_parts_files(&pairs)?;
    let published_paths: Vec<PathBuf> = pairs.into_iter().map(|(_, dst)| dst).collect();

    let existing = fs::read_dir(dst_dir).map_err(|err| {
        io_err(
            format!("failed to read dev parts directory `{}`", dst_dir.display()),
            err,
        )
    })?;
    for entry in existing {
        let entry = entry.map_err(|err| {
            io_err(
                format!(
                    "failed to iterate dev parts directory `{}`",
                    dst_dir.display()
                ),
                err,
            )
        })?;
        if src_files.contains_key(&entry.file_name()) {
            continue;
        }
        let stale = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|err| io_err(format!("failed to inspect `{}`", stale.display()), err))?;
        if file_type.is_dir() {
            fs::remove_dir_all(&stale).map_err(|err| {
                io_err(
                    format!("failed to remove stale directory `{}`", stale.display()),
                    err,
                )
            })?;
        } else {
            fs::remove_file(&stale).map_err(|err| {
                io_err(
                    format!("failed to remove stale file `{}`", stale.display()),
                    err,
                )
            })?;
        }
    }

    Ok((total_bytes, published_paths))
}

fn sync_parts_files(pairs: &[(&Path, PathBuf)]) -> Result<u64> {
    let workers = if pairs.len() >= PARALLEL_PARTS_THRESHOLD {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .clamp(1, MAX_PARTS_SYNC_THREADS)
            .min(pairs.len())
    } else {
        1
    };

    if workers <= 1 {
        let mut total = 0u64;
        for (src, dst) in pairs {
            total += copy_if_changed_file(src, dst)?;
        }
        return Ok(total);
    }

    let chunk_size = pairs.len().div_ceil(workers);
    let chunk_results: Vec<Result<u64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = pairs
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    let mut subtotal = 0u64;
                    for (src, dst) in chunk {
                        subtotal += copy_if_changed_file(src, dst)?;
                    }
                    Ok(subtotal)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(MiresError::Build(
                        "dev parts sync worker thread panicked".to_owned(),
                    ))
                })
            })
            .collect()
    });

    let mut total = 0u64;
    for res in chunk_results {
        total += res?;
    }
    Ok(total)
}

fn read_prefix<const N: usize>(path: &Path) -> Option<([u8; N], usize)> {
    let mut file = fs::File::open(path).ok()?;
    let mut buf = [0u8; N];
    let mut total = 0;
    while total < N {
        match file.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    Some((buf, total))
}

fn extract_dev_hash_header_line(buf: &[u8]) -> Option<&[u8]> {
    if !buf.starts_with(DEV_HASH_HEADER_PREFIX) {
        return None;
    }
    let nl = buf.iter().position(|&b| b == b'\n')?;
    let payload = &buf[DEV_HASH_HEADER_PREFIX.len()..nl];
    if payload.len() < 32 || !payload.iter().all(u8::is_ascii_hexdigit) {
        return None;
    }
    Some(&buf[..=nl])
}

fn have_identical_dev_hash_header(src: &Path, dst: &Path) -> bool {
    let Some((src_buf, src_n)) = read_prefix::<DEV_HASH_HEADER_PROBE_BYTES>(src) else {
        return false;
    };
    let Some(src_line) = extract_dev_hash_header_line(&src_buf[..src_n]) else {
        return false;
    };
    let Some((dst_buf, dst_n)) = read_prefix::<DEV_HASH_HEADER_PROBE_BYTES>(dst) else {
        return false;
    };
    let Some(dst_line) = extract_dev_hash_header_line(&dst_buf[..dst_n]) else {
        return false;
    };
    src_line == dst_line
}

fn copy_if_changed_file(src: &Path, dst: &Path) -> Result<u64> {
    let src_meta = fs::metadata(src)
        .map_err(|err| io_err(format!("failed to stat `{}`", src.display()), err))?;
    let src_len = src_meta.len();
    if let Ok(dst_meta) = fs::metadata(dst) {
        if dst_meta.is_file() && dst_meta.len() == src_len {
            if let (Ok(src_mtime), Ok(dst_mtime)) = (src_meta.modified(), dst_meta.modified()) {
                if dst_mtime > src_mtime {
                    return Ok(src_len);
                }
            }
            if src_len >= DEV_HASH_HEADER_MIN_LEN
                && src.extension().and_then(|e| e.to_str()) == Some("mjs")
                && have_identical_dev_hash_header(src, dst)
            {
                return Ok(src_len);
            }
            let src_bytes = fs::read(src)
                .map_err(|err| io_err(format!("failed to read `{}`", src.display()), err))?;
            let dst_bytes = fs::read(dst)
                .map_err(|err| io_err(format!("failed to read `{}`", dst.display()), err))?;
            if src_bytes == dst_bytes {
                return Ok(src_len);
            }
            fs::write(dst, &src_bytes)
                .map_err(|err| io_err(format!("failed to write `{}`", dst.display()), err))?;
            return Ok(src_len);
        }
    }
    fs::copy(src, dst).map_err(|err| {
        io_err(
            format!("failed to copy `{}` to `{}`", src.display(), dst.display()),
            err,
        )
    })?;
    Ok(src_len)
}

pub(super) fn find_sidecar<F>(raw: &Path, uplifted: &Path, derive: F) -> Option<PathBuf>
where
    F: Fn(&Path) -> PathBuf,
{
    let primary = derive(raw);
    if primary.is_file() {
        return Some(primary);
    }
    let fallback = derive(uplifted);
    fallback.is_file().then_some(fallback)
}

pub(super) fn find_artifact_manifest(raw: &Path, uplifted: &Path) -> Option<PathBuf> {
    find_single_artifact_manifest(raw).or_else(|| find_single_artifact_manifest(uplifted))
}

#[derive(Clone, Debug)]
pub(super) struct PublishedManifest {
    pub(super) manifest_path: PathBuf,
    pub(super) manifest: ArtifactManifest,
    pub(super) chunks: Vec<JsonChunkInfo>,
    pub(super) external_imports: Vec<String>,
}

/// Extract unique external bare/non-local import specifiers from a linker `.artifacts.json`
/// manifest, sorted and deduplicated.
///
/// Inspects every artifact's `imports` map and collects specifiers whose mapped target is
/// `null`, excluding relative (`./` / `../`) chunk, runtime, and local asset imports.
pub fn extract_external_imports(doc: &ArtifactManifest) -> Vec<String> {
    let mut external = BTreeSet::new();
    for artifact in doc.artifacts.values() {
        for (specifier, target) in &artifact.imports {
            if target.is_none()
                && !specifier.is_empty()
                && !specifier.starts_with("./")
                && !specifier.starts_with("../")
            {
                external.insert(specifier.clone());
            }
        }
    }
    external.into_iter().collect()
}

/// Extract safe relative paths (e.g. `"helper.js"`, `"sub/util.mjs"`) for `./...` imports in
/// `manifest.artifacts[*].imports` that are not already known emitted files in `out_dir`.
pub fn extract_local_asset_candidates(
    doc: &ArtifactManifest,
    known_emitted: &BTreeSet<String>,
) -> Vec<String> {
    let mut candidates = BTreeSet::new();
    for artifact in doc.artifacts.values() {
        for (specifier, target) in &artifact.imports {
            if target.is_some() {
                continue;
            }
            let Some(rel) = external_shim_relative_path_str(specifier) else {
                continue;
            };
            if known_emitted.contains(&rel)
                || rel
                    .split('/')
                    .next()
                    .is_some_and(|first| known_emitted.contains(first))
                || doc.artifacts.contains_key(&rel)
            {
                continue;
            }
            candidates.insert(rel);
        }
    }
    candidates.into_iter().collect()
}

/// Classification of an import specifier that cannot be resolved by downstream npm consumers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum NonPortableImportReason {
    Empty,
    PathAlias,
    VirtualModule,
    AbsolutePath,
    InvalidScopedPackage,
    UnresolvedRelative,
    InvalidBareSpecifier,
}

impl NonPortableImportReason {
    pub(super) const fn explanation(&self) -> &'static str {
        match self {
            Self::Empty => "empty or whitespace-padded import specifier",
            Self::PathAlias => "app-local path alias (not a valid npm package specifier)",
            Self::VirtualModule => "bundler-only virtual module specifier",
            Self::AbsolutePath => "absolute or machine-local filesystem path",
            Self::InvalidScopedPackage => {
                "malformed npm scoped package specifier (expected `@scope/pkg`)"
            }
            Self::UnresolvedRelative => {
                "relative import target does not exist in the npm output directory"
            }
            Self::InvalidBareSpecifier => "malformed bare package specifier",
        }
    }
}

pub(super) fn classify_non_portable_npm_import(
    spec: &str,
    artifact_dir: &str,
    out_parts_name: &str,
    published_files: &BTreeSet<String>,
    out_dir: &Path,
) -> Option<NonPortableImportReason> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed != spec || trimmed.chars().any(char::is_whitespace) {
        return Some(NonPortableImportReason::Empty);
    }

    if trimmed == "." || trimmed == ".." || trimmed.starts_with("./") || trimmed.starts_with("../")
    {
        return validate_relative_npm_import(
            trimmed,
            artifact_dir,
            out_parts_name,
            published_files,
            out_dir,
        );
    }

    if trimmed.starts_with('.') {
        return Some(NonPortableImportReason::UnresolvedRelative);
    }
    if trimmed.starts_with('/') || trimmed.starts_with('\\') {
        return Some(NonPortableImportReason::AbsolutePath);
    }
    if trimmed.starts_with("@/")
        || trimmed.starts_with("@@/")
        || trimmed == "~"
        || trimmed.starts_with("~/")
        || trimmed.starts_with("~~/")
        || trimmed.starts_with('#')
    {
        return Some(NonPortableImportReason::PathAlias);
    }

    if let Some((scheme, rest)) = trimmed.split_once(':') {
        if scheme.len() == 1 && scheme.as_bytes()[0].is_ascii_alphabetic() {
            return Some(NonPortableImportReason::AbsolutePath);
        }
        if scheme.eq_ignore_ascii_case("virtual") {
            return Some(NonPortableImportReason::VirtualModule);
        }
        if scheme.eq_ignore_ascii_case("file") {
            return Some(NonPortableImportReason::AbsolutePath);
        }
        if matches!(
            scheme,
            "node" | "bun" | "deno" | "cloudflare" | "http" | "https" | "data"
        ) && !rest.is_empty()
        {
            return None;
        }
        return Some(NonPortableImportReason::VirtualModule);
    }

    if trimmed.contains('\\') {
        return Some(NonPortableImportReason::AbsolutePath);
    }

    if let Some(rest) = trimmed.strip_prefix('@') {
        let mut parts = rest.split('/');
        let Some(scope) = parts.next() else {
            return Some(NonPortableImportReason::InvalidScopedPackage);
        };
        let Some(pkg) = parts.next() else {
            return Some(NonPortableImportReason::InvalidScopedPackage);
        };
        if !is_valid_npm_segment(scope)
            || scope.contains('@')
            || scope.contains('~')
            || !is_valid_npm_segment(pkg)
        {
            return Some(NonPortableImportReason::InvalidScopedPackage);
        }
        if !parts.all(is_valid_npm_segment) {
            return Some(NonPortableImportReason::InvalidScopedPackage);
        }
        return None;
    }

    let mut parts = trimmed.split('/');
    let Some(pkg) = parts.next() else {
        return Some(NonPortableImportReason::InvalidBareSpecifier);
    };
    if !is_valid_npm_segment(pkg) || !parts.all(is_valid_npm_segment) {
        return Some(NonPortableImportReason::InvalidBareSpecifier);
    }
    None
}

fn is_valid_npm_segment(seg: &str) -> bool {
    !seg.is_empty() && seg != "." && seg != ".."
}

fn validate_relative_npm_import(
    spec: &str,
    artifact_dir: &str,
    out_parts_name: &str,
    published_files: &BTreeSet<String>,
    out_dir: &Path,
) -> Option<NonPortableImportReason> {
    if spec.contains('\\') {
        return Some(NonPortableImportReason::UnresolvedRelative);
    }
    let mut parts: Vec<&str> = artifact_dir
        .split('/')
        .filter(|seg| !seg.is_empty())
        .collect();
    for seg in spec.split('/') {
        match seg {
            "" => return Some(NonPortableImportReason::UnresolvedRelative),
            "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Some(NonPortableImportReason::UnresolvedRelative);
                }
            }
            normal => parts.push(normal),
        }
    }
    if parts.is_empty() {
        return Some(NonPortableImportReason::UnresolvedRelative);
    }
    let resolved = parts.join("/");
    if published_files.contains(&resolved) {
        return None;
    }
    if parts.first().copied() == Some(out_parts_name)
        && published_files.contains(out_parts_name)
        && join_posix_relative(out_dir, &resolved).is_file()
    {
        return None;
    }
    Some(NonPortableImportReason::UnresolvedRelative)
}

pub(super) fn merge_dep_files(base: Vec<PathBuf>, local_assets: &[PathBuf]) -> Vec<PathBuf> {
    let mut merged: BTreeSet<PathBuf> = base.into_iter().collect();
    merged.extend(local_assets.iter().cloned());
    merged.into_iter().collect()
}

fn is_react_server_specifier(spec: &str) -> bool {
    spec == "react-dom/server"
        || spec.starts_with("react-dom/server.")
        || spec.starts_with("react-dom/server/")
}

fn is_react_dom_server_export(name: &str) -> bool {
    matches!(
        name,
        "preconnect" | "preload" | "preloadModule" | "preinit" | "preinitModule" | "prefetchDNS"
    )
}

fn is_react_client_specifier(spec: &str) -> bool {
    !is_react_server_specifier(spec)
        && (spec == "react"
            || spec.starts_with("react/")
            || spec == "react-dom"
            || spec == "react-dom/client")
}

/// Returns `true` when `js_text` contains any static import/re-export from `"react-dom"` other
/// than pure named imports of React 19 server resource hints (`preconnect`, `preload`, etc.).
fn js_has_non_server_react_dom_import(js_text: &str) -> bool {
    if !js_text.contains("react-dom") {
        return false;
    }
    let bytes = js_text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut prev_non_trivia = b'\0';

    let is_ident_start = |b: u8| b.is_ascii_alphabetic() || b == b'_' || b == b'$';
    let is_ident_part = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'$';

    let skip_trivia = |i: &mut usize| {
        while *i < len {
            let b = bytes[*i];
            if b.is_ascii_whitespace() {
                *i += 1;
                continue;
            }
            if *i + 3 <= len && &bytes[*i..*i + 3] == b"\xef\xbb\xbf" {
                *i += 3;
                continue;
            }
            if b == b'/' && *i + 1 < len && bytes[*i + 1] == b'/' {
                *i += 2;
                while *i < len && bytes[*i] != b'\n' && bytes[*i] != b'\r' {
                    *i += 1;
                }
                continue;
            }
            if b == b'/' && *i + 1 < len && bytes[*i + 1] == b'*' {
                *i += 2;
                while *i + 1 < len && !(bytes[*i] == b'*' && bytes[*i + 1] == b'/') {
                    *i += 1;
                }
                *i = (*i + 2).min(len);
                continue;
            }
            break;
        }
    };

    let read_string = |i: &mut usize| -> Option<String> {
        if *i >= len || (bytes[*i] != b'"' && bytes[*i] != b'\'') {
            return None;
        }
        let quote = bytes[*i];
        *i += 1;
        let mut out = String::new();
        while *i < len {
            let b = bytes[*i];
            if b == b'\\' {
                if *i + 1 < len {
                    out.push(bytes[*i + 1] as char);
                    *i += 2;
                } else {
                    *i = len;
                }
                continue;
            }
            if b == quote {
                *i += 1;
                return Some(out);
            }
            out.push(b as char);
            *i += 1;
        }
        None
    };

    let read_ident = |i: &mut usize| -> Option<&str> {
        if *i >= len || !is_ident_start(bytes[*i]) {
            return None;
        }
        let start = *i;
        *i += 1;
        while *i < len && is_ident_part(bytes[*i]) {
            *i += 1;
        }
        std::str::from_utf8(&bytes[start..*i]).ok()
    };

    while i < len {
        skip_trivia(&mut i);
        if i >= len {
            break;
        }
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            let _ = read_string(&mut i);
            prev_non_trivia = b'"';
            continue;
        }
        if b == b'`' {
            i += 1;
            while i < len {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(len);
                    continue;
                }
                if bytes[i] == b'`' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            prev_non_trivia = b'`';
            continue;
        }
        if is_ident_start(b) {
            let Some(word) = read_ident(&mut i) else {
                i += 1;
                continue;
            };
            if (word == "import" || word == "export") && prev_non_trivia != b'.' {
                skip_trivia(&mut i);
                if word == "import" && i < len && (bytes[i] == b'"' || bytes[i] == b'\'') {
                    if read_string(&mut i).as_deref() == Some("react-dom") {
                        return true;
                    }
                    prev_non_trivia = b'"';
                    continue;
                }
                if word == "import" && i < len && bytes[i] == b'{' {
                    i += 1;
                    let mut names: Vec<String> = Vec::new();
                    let mut valid_named = true;
                    while i < len {
                        skip_trivia(&mut i);
                        if i >= len {
                            valid_named = false;
                            break;
                        }
                        if bytes[i] == b'}' {
                            i += 1;
                            break;
                        }
                        let Some(exported) = read_ident(&mut i) else {
                            valid_named = false;
                            break;
                        };
                        names.push(exported.to_owned());
                        skip_trivia(&mut i);
                        if i < len && is_ident_start(bytes[i]) {
                            if read_ident(&mut i) == Some("as") {
                                skip_trivia(&mut i);
                                if read_ident(&mut i).is_none() {
                                    valid_named = false;
                                    break;
                                }
                                skip_trivia(&mut i);
                            } else {
                                valid_named = false;
                                break;
                            }
                        }
                        if i < len && bytes[i] == b',' {
                            i += 1;
                        } else if i < len && bytes[i] == b'}' {
                            i += 1;
                            break;
                        } else {
                            valid_named = false;
                            break;
                        }
                    }
                    skip_trivia(&mut i);
                    if valid_named && read_ident(&mut i) == Some("from") {
                        skip_trivia(&mut i);
                        if i < len && (bytes[i] == b'"' || bytes[i] == b'\'') {
                            if read_string(&mut i).as_deref() == Some("react-dom")
                                && (names.is_empty()
                                    || names.iter().any(|n| !is_react_dom_server_export(n)))
                            {
                                return true;
                            }
                            prev_non_trivia = b'"';
                            continue;
                        }
                    }
                }
                let mut stmt_braces = 0usize;
                let mut seen_from = false;
                while i < len {
                    skip_trivia(&mut i);
                    if i >= len {
                        break;
                    }
                    let sc = bytes[i];
                    if sc == b';' || sc == b'\n' {
                        i += 1;
                        break;
                    }
                    if sc == b'{' {
                        stmt_braces += 1;
                        seen_from = false;
                        i += 1;
                        continue;
                    }
                    if sc == b'}' {
                        stmt_braces = stmt_braces.saturating_sub(1);
                        seen_from = false;
                        i += 1;
                        continue;
                    }
                    if sc == b'"' || sc == b'\'' {
                        if read_string(&mut i).as_deref() == Some("react-dom")
                            && seen_from
                            && stmt_braces == 0
                        {
                            return true;
                        }
                        seen_from = false;
                        continue;
                    }
                    if is_ident_start(sc) {
                        let sw = read_ident(&mut i).unwrap_or("");
                        if stmt_braces == 0 && sw == "from" {
                            seen_from = true;
                            continue;
                        }
                        if word == "export"
                            && stmt_braces == 0
                            && matches!(
                                sw,
                                "function"
                                    | "class"
                                    | "const"
                                    | "let"
                                    | "var"
                                    | "default"
                                    | "async"
                            )
                        {
                            break;
                        }
                        seen_from = false;
                        continue;
                    }
                    if sc == b'(' || sc == b'=' {
                        break;
                    }
                    i += 1;
                }
                prev_non_trivia = b'a';
                continue;
            }
            prev_non_trivia = b'a';
            continue;
        }
        prev_non_trivia = b;
        i += 1;
    }
    false
}

/// Returns `true` when `js_text` begins with a leading directive prologue containing `directive`
/// (e.g. `"use client"` or `"use server"`), after optional BOM, shebang, whitespace, comments,
/// and other leading string-literal directives such as `"use strict"`.
pub(super) fn has_leading_directive(js_text: &str, directive: &str) -> bool {
    let bytes = js_text.as_bytes();
    let len = bytes.len();
    let mut i = if bytes.starts_with(b"\xef\xbb\xbf") {
        3
    } else {
        0
    };
    if i + 1 < len && bytes[i] == b'#' && bytes[i + 1] == b'!' {
        while i < len && bytes[i] != b'\n' {
            i += 1;
        }
    }
    loop {
        while i < len {
            let ch = bytes[i];
            if ch.is_ascii_whitespace() {
                i += 1;
                continue;
            }
            if ch == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
                i += 2;
                while i < len && bytes[i] != b'\n' && bytes[i] != b'\r' {
                    i += 1;
                }
                continue;
            }
            if ch == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                i += 2;
                while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = if i + 1 < len { i + 2 } else { len };
                continue;
            }
            break;
        }
        if i >= len || !matches!(bytes[i], b'"' | b'\'') {
            return false;
        }
        let quote = bytes[i];
        let start = i + 1;
        i = start;
        while i < len && bytes[i] != quote {
            if bytes[i] == b'\\' || bytes[i] == b'\n' || bytes[i] == b'\r' {
                return false;
            }
            i += 1;
        }
        if i >= len {
            return false;
        }
        let literal = &js_text[start..i];
        i += 1;
        while i < len && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        let is_directive_end = i >= len
            || matches!(bytes[i], b';' | b'\n' | b'\r')
            || (bytes[i] == b'/' && i + 1 < len && matches!(bytes[i + 1], b'/' | b'*'));
        if !is_directive_end {
            return false;
        }
        if literal == directive {
            return true;
        }
        if i < len && bytes[i] == b';' {
            i += 1;
        }
    }
}

/// Returns `true` when the linker artifact manifest reflects an automatic mixed RSC split
/// (a synthesized shared `<crate>.client` boundary chunk imported by the primary artifact).
pub(super) fn manifest_has_mixed_rsc_split(
    doc: &ArtifactManifest,
    primary_raw_name: Option<&str>,
) -> bool {
    let client_programs: BTreeSet<String> = doc
        .entries
        .iter()
        .filter(|(name, entry)| entry.kind.is_shared() && name.ends_with(".client"))
        .map(|(_, entry)| format!("./{}", entry.program))
        .collect();
    if client_programs.is_empty() {
        return false;
    }
    if let Some(raw_name) = primary_raw_name {
        if let Some(primary) = doc.artifacts.get(raw_name) {
            return primary
                .imports
                .keys()
                .any(|spec| client_programs.contains(spec));
        }
    }
    true
}

fn reexports_synthesized_rsc_client_chunk(direct_specifiers: &[EsmSpecifierSpan]) -> bool {
    direct_specifiers.iter().any(|span| {
        span.kind == EsmSpecifierKind::StaticReexport
            && span.specifier.starts_with("./")
            && (span.specifier.ends_with(".client.mjs") || span.specifier.ends_with(".client.js"))
    })
}

fn is_safe_single_part_filename(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('\0')
        && name != "."
        && name != ".."
        && name != "runtime.mjs"
        && name != "runtime.js"
}

fn for_each_static_esm_specifier(js_text: &str, mut visit: impl FnMut(String)) {
    for_each_esm_specifier(js_text, |span| {
        if matches!(
            span.kind,
            EsmSpecifierKind::StaticImport | EsmSpecifierKind::StaticReexport
        ) {
            visit(span.specifier);
        }
    });
}

/// Returns `true` when any pre-scanned specifier references `./<parts_dir>/`.
pub(super) fn specifiers_reference_parts_dir(
    specifiers: &[EsmSpecifierSpan],
    parts_dir_name: &str,
) -> bool {
    let prefix = format!("./{parts_dir_name}/");
    specifiers
        .iter()
        .any(|span| span.specifier.starts_with(&prefix))
}

/// Returns `true` when the linker artifact manifest contains separate non-shared client entry
/// chunks (for example `#[component(export, chunk = "widget")]` or `#[js_export(client, chunk = "widget")]`),
/// meaning client exports were explicitly isolated from the primary module.
pub(super) fn manifest_has_separate_client_entry_chunks(
    doc: &ArtifactManifest,
    artifact_dir: &Path,
    primary_raw_name: Option<&str>,
) -> bool {
    for (name, entry) in &doc.entries {
        if entry.kind.is_shared() || name.eq_ignore_ascii_case("ssr") {
            continue;
        }
        let program = entry.program.as_str();
        if primary_raw_name.is_some_and(|raw| raw == program) {
            continue;
        }
        if let Some(artifact) = doc.artifacts.get(program) {
            if artifact
                .imports
                .keys()
                .any(|spec| is_react_client_specifier(spec))
            {
                return true;
            }
        }
        let chunk_path = artifact_dir.join(program);
        if let Ok(chunk_text) = fs::read_to_string(&chunk_path) {
            if has_leading_directive(&chunk_text, "use client") {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if a primary JS module should receive `"use client";\n` for `use_client_mode`:
/// - Returns `false` when `use_client_mode` is `UseClientMode::Off`.
/// - Never double-emits when `"use client"` or `"use server"` is already present.
/// - Never tags an automatic mixed server+client barrel (which re-exports from `./<crate>.client.<ext>`).
/// - Never tags modules that import `react-dom/server` (directly or through `.parts/*.mjs`).
/// - Under `UseClientMode::Auto` (or when separate manual client entry chunks exist), only tags
///   the primary module if it imports React client APIs itself — preserving pure-Rust Server
///   Components (`word_count()`) while honoring any `"use client";` directive already emitted by
///   `mires-link` for direct React elements, `#[js_export(client)]`, or local `"use client"` imports.
/// - Under `UseClientMode::Always` on single-entry builds without separate client chunks, emits
///   `"use client";\n` unconditionally, preserving v0.2.2 semantics for crates using third-party
///   hooks (`@tanstack/react-query`, `zustand`, `swr`), local client context modules, or browser
///   APIs without direct `react` imports.
#[expect(
    clippy::too_many_arguments,
    reason = "primary use-client predicate combines directive mode, scanned specifiers, parts dir, and split-chunk state"
)]
pub(super) fn primary_should_emit_use_client_from_specifiers(
    use_client_mode: crate::cli::UseClientMode,
    js_text: &str,
    direct_specifiers: &[EsmSpecifierSpan],
    rewrite_parts: Option<(&str, &str)>,
    src_parts_dir: Option<&Path>,
    out_parts_name: &str,
    has_mixed_rsc_split: bool,
    has_separate_client_chunks: bool,
) -> bool {
    if !use_client_mode.is_enabled()
        || has_leading_directive(js_text, "use client")
        || has_leading_directive(js_text, "use server")
        || has_mixed_rsc_split
        || reexports_synthesized_rsc_client_chunk(direct_specifiers)
    {
        return false;
    }

    let rewrite_prefix = rewrite_parts.map(|(from, _)| format!("./{from}/"));
    let direct: Vec<String> = direct_specifiers
        .iter()
        .filter(|span| {
            matches!(
                span.kind,
                EsmSpecifierKind::StaticImport | EsmSpecifierKind::StaticReexport
            )
        })
        .map(|span| {
            if let (Some(prefix), Some((_, to))) = (rewrite_prefix.as_deref(), rewrite_parts) {
                if let Some(rest) = span.specifier.strip_prefix(prefix) {
                    return format!("./{to}/{rest}");
                }
            }
            span.specifier.clone()
        })
        .collect();
    primary_should_emit_use_client_with_direct(
        use_client_mode,
        js_text,
        &direct,
        src_parts_dir,
        out_parts_name,
        has_separate_client_chunks,
    )
}

fn primary_should_emit_use_client_with_direct(
    use_client_mode: crate::cli::UseClientMode,
    js_text: &str,
    direct: &[String],
    src_parts_dir: Option<&Path>,
    out_parts_name: &str,
    has_separate_client_chunks: bool,
) -> bool {
    let mut all_specs: BTreeSet<String> = direct.iter().cloned().collect();
    let mut has_client_import = direct
        .iter()
        .any(|spec| spec != "react-dom" && is_react_client_specifier(spec))
        || (all_specs.contains("react-dom") && js_has_non_server_react_dom_import(js_text));

    if let Some(parts_dir) = src_parts_dir {
        let parts_prefix = format!("./{out_parts_name}/");
        let mut queue: VecDeque<String> = VecDeque::new();
        let mut visited: BTreeSet<String> = BTreeSet::new();

        for spec in direct {
            if let Some(file_name) = spec.strip_prefix(&parts_prefix) {
                if is_safe_single_part_filename(file_name) && visited.insert(file_name.to_owned()) {
                    queue.push_back(file_name.to_owned());
                }
            }
        }

        while let Some(file_name) = queue.pop_front() {
            let part_path = parts_dir.join(&file_name);
            let Ok(part_text) = fs::read_to_string(&part_path) else {
                continue;
            };
            let mut part_imports_react_dom = false;
            for_each_static_esm_specifier(&part_text, |spec| {
                if let Some(next_file) = spec.strip_prefix("./") {
                    if is_safe_single_part_filename(next_file)
                        && visited.insert(next_file.to_owned())
                    {
                        queue.push_back(next_file.to_owned());
                    }
                }
                if spec == "react-dom" {
                    part_imports_react_dom = true;
                } else if is_react_client_specifier(&spec) {
                    has_client_import = true;
                }
                all_specs.insert(spec);
            });
            if part_imports_react_dom && js_has_non_server_react_dom_import(&part_text) {
                has_client_import = true;
            }
        }
    }

    if all_specs.iter().any(|spec| is_react_server_specifier(spec)) {
        return false;
    }
    match use_client_mode {
        crate::cli::UseClientMode::Off => false,
        crate::cli::UseClientMode::Auto => has_client_import,
        crate::cli::UseClientMode::Always => {
            if has_separate_client_chunks {
                has_client_import
            } else {
                true
            }
        }
    }
}

/// Returns `true` if a code-split chunk should receive a `"use client";` directive when
/// `--use-client` is enabled: only non-shared entry chunks importing React client APIs, never
/// shared internal chunks (`shared.mjs`, `shared.react.mjs`, `shared.runtime.mjs`, or pre-tagged
/// `<crate>.client.mjs`) and never `ssr` chunks.
pub(crate) fn chunk_should_emit_use_client(
    chunk_name: Option<&str>,
    entry_kind: Option<EntryKind>,
    artifact_doc: &Artifact,
    js_text: &str,
) -> bool {
    if entry_kind.is_some_and(EntryKind::is_shared) {
        return false;
    }
    if chunk_name.is_some_and(|name| name.eq_ignore_ascii_case("ssr")) {
        return false;
    }
    if has_leading_directive(js_text, "use client") || has_leading_directive(js_text, "use server")
    {
        return false;
    }
    if artifact_doc
        .imports
        .keys()
        .any(|spec| is_react_server_specifier(spec))
    {
        return false;
    }
    let mut saw_client = artifact_doc
        .imports
        .keys()
        .any(|spec| spec != "react-dom" && is_react_client_specifier(spec));
    let mut saw_react_dom = artifact_doc.imports.contains_key("react-dom");
    let saw_server = any_esm_specifier(js_text, |span| {
        if !matches!(
            span.kind,
            EsmSpecifierKind::StaticImport | EsmSpecifierKind::StaticReexport
        ) {
            return false;
        }
        if is_react_server_specifier(&span.specifier) {
            return true;
        }
        if span.specifier == "react-dom" {
            saw_react_dom = true;
        } else if is_react_client_specifier(&span.specifier) {
            saw_client = true;
        }
        false
    });
    if !saw_client && saw_react_dom && js_has_non_server_react_dom_import(js_text) {
        saw_client = true;
    }
    !saw_server && saw_client
}

pub(super) fn extract_published_chunks(
    doc: &ArtifactManifest,
    raw_name: Option<&str>,
    out_dir: &Path,
    rewritten_chunks: &BTreeMap<String, (u64, Sha256Hex)>,
    include_source_map: bool,
    include_dts: bool,
) -> Result<Vec<JsonChunkInfo>> {
    let mut chunks = Vec::new();
    for (name, entry) in &doc.entries {
        let prog_rel = entry.program.as_str();
        if raw_name == Some(prog_rel) {
            continue;
        }
        let path = join_posix_segments(out_dir, prog_rel);
        if !path.is_file() {
            continue;
        }
        let kind = entry.kind;
        let art = doc.artifacts.get(prog_rel);

        let source_map = if include_source_map {
            art.and_then(|a| a.source_map.as_deref())
                .map(|rel| join_posix_segments(out_dir, rel))
                .filter(|p| p.is_file())
        } else {
            None
        };

        let dts = if include_dts {
            art.and_then(|a| a.declarations.as_deref())
                .map(|rel| join_posix_segments(out_dir, rel))
                .filter(|p| p.is_file())
        } else {
            None
        };

        let (bytes, sha256) = if let Some((b, h)) = rewritten_chunks.get(prog_rel) {
            (*b, h.clone())
        } else if let Some(a) = art {
            (a.bytes, a.sha256.clone())
        } else {
            let raw = fs::read(&path)
                .map_err(|err| io_err(format!("failed to read chunk `{}`", path.display()), err))?;
            (raw.len() as u64, mires_config::sha256_bytes(&raw))
        };

        chunks.push(JsonChunkInfo {
            name: name.clone(),
            kind,
            path,
            source_map,
            dts,
            sha256,
            bytes,
        });
    }
    Ok(chunks)
}
