//! Raw Cargo artifact & sidecar discovery, dev `.parts/` sync, and artifact manifest extraction.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use mires_config::{Artifact, ArtifactManifest, JsonChunkInfo, Sha256Hex};

use crate::error::{io_err, MiresError, Result};
use crate::util::{
    append_ext, collect_cargo_artifact_dirs,
    find_artifact_manifest as find_single_artifact_manifest,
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
    const fn explanation(&self) -> &'static str {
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

/// One non-portable or unresolved import found in a published JS artifact under `--npm`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct NonPortableImport {
    pub(super) artifact: String,
    pub(super) specifier: String,
    pub(super) reason: NonPortableImportReason,
}

/// Parameters describing the published JS outputs for portable npm import validation.
pub(super) struct NpmImportValidationContext<'a> {
    pub(super) primary_raw_name: Option<&'a str>,
    pub(super) primary_out_name: &'a str,
    pub(super) rewrite_parts_from: Option<&'a str>,
    pub(super) out_parts_name: &'a str,
    pub(super) published_files: &'a BTreeSet<String>,
    pub(super) out_dir: &'a Path,
}

/// Validate that every import across all published JS artifacts in `doc` is portable for
/// downstream npm consumers (valid npm package/builtin specifiers, or relative imports whose
/// targets exist in `out_dir`).
pub(super) fn validate_npm_portable_imports(
    doc: &ArtifactManifest,
    ctx: &NpmImportValidationContext<'_>,
) -> Result<()> {
    let mut violations = Vec::new();
    let rewrite_prefix = ctx.rewrite_parts_from.map(|from| format!("./{from}/"));

    for (artifact_name, artifact) in &doc.artifacts {
        if artifact.imports.is_empty() {
            continue;
        }
        let display_name = if ctx.primary_raw_name == Some(artifact_name.as_str()) {
            ctx.primary_out_name
        } else if ctx.published_files.contains(artifact_name) {
            artifact_name.as_str()
        } else {
            continue;
        };
        let artifact_dir = display_name.rsplit_once('/').map_or("", |(dir, _)| dir);

        for raw_spec in artifact.imports.keys() {
            let effective_spec = if let Some(prefix) = rewrite_prefix.as_deref() {
                if let Some(rest) = raw_spec.strip_prefix(prefix) {
                    format!("./{}/{rest}", ctx.out_parts_name)
                } else {
                    raw_spec.clone()
                }
            } else {
                raw_spec.clone()
            };
            if let Some(reason) = classify_non_portable_npm_import(
                &effective_spec,
                artifact_dir,
                ctx.out_parts_name,
                ctx.published_files,
                ctx.out_dir,
            ) {
                violations.push(NonPortableImport {
                    artifact: display_name.to_owned(),
                    specifier: effective_spec,
                    reason,
                });
            }
        }
    }

    if violations.is_empty() {
        return Ok(());
    }

    let mut msg = String::from(
        "cannot build portable npm package (`--npm`): emitted JavaScript contains non-portable or unresolved import(s) that will break downstream npm consumers:\n",
    );
    for item in &violations {
        msg.push_str(&format!(
            "  - `{}` imports `{}` ({})\n",
            item.artifact,
            item.specifier,
            item.reason.explanation()
        ));
    }
    msg.push_str(
        "Replace app-local aliases (`@/...`, `~/...`) and virtual modules with npm packages or crate-local `./` JS files, ensure every relative JS asset exists in the crate, or bundle with Vite library mode before publishing.",
    );
    Err(MiresError::Build(msg))
}

fn classify_non_portable_npm_import(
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
        && out_dir.join(&resolved).is_file()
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

fn is_react_client_specifier(spec: &str) -> bool {
    spec == "react"
        || spec.starts_with("react/")
        || spec == "react-dom"
        || spec == "react-dom/client"
}

pub(super) fn js_imports_react_server(js_text: &str) -> bool {
    js_text.contains("\"react-dom/server") || js_text.contains("'react-dom/server")
}

/// Returns `true` if a code-split chunk should receive a `"use client";` directive when
/// `--use-client` is enabled: only chunks importing React client APIs, never `ssr` chunks.
pub(crate) fn chunk_should_emit_use_client(
    chunk_name: Option<&str>,
    artifact_doc: &Artifact,
    js_text: &str,
) -> bool {
    if chunk_name.is_some_and(|name| name.eq_ignore_ascii_case("ssr")) {
        return false;
    }
    if artifact_doc
        .imports
        .keys()
        .any(|spec| is_react_server_specifier(spec))
        || js_imports_react_server(js_text)
    {
        return false;
    }
    artifact_doc
        .imports
        .keys()
        .any(|spec| is_react_client_specifier(spec))
        || js_text.contains("\"react\"")
        || js_text.contains("'react'")
        || js_text.contains("\"react/")
        || js_text.contains("'react/")
        || js_text.contains("\"react-dom/client\"")
        || js_text.contains("'react-dom/client'")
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
        let path = out_dir.join(prog_rel);
        if !path.is_file() {
            continue;
        }
        let kind = entry.kind;
        let art = doc.artifacts.get(prog_rel);

        let source_map = if include_source_map {
            art.and_then(|a| a.source_map.as_deref())
                .map(|rel| out_dir.join(rel))
                .filter(|p| p.is_file())
        } else {
            None
        };

        let dts = if include_dts {
            art.and_then(|a| a.declarations.as_deref())
                .map(|rel| out_dir.join(rel))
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
