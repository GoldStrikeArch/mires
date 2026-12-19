//! IPC JSON decoding, generated Rust assets module rendering, and published output reconciliation.

use std::{
    collections::BTreeSet,
    ffi::OsStr,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
};

use mires_config::{BuildJsonOutput, SafeRelPath, IPC_JSON_SCHEMA};
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};

use crate::{BuildError, Result};

use super::crate_spec::{ArtifactManifestFile, CrateArtifacts, CrateChunk};
use super::single_file::SingleFileArtifacts;

pub(super) fn parse_ipc_json<T: DeserializeOwned>(
    stdout: &str,
    schema_of: fn(&T) -> u32,
) -> Result<T> {
    let trimmed = stdout.trim();
    let parsed: T = match serde_json::from_str(trimmed) {
        Ok(val) => val,
        Err(primary_err) => {
            // Fall back to scanning from the end for a JSON line in case an upstream tool
            // (e.g., auto-installer) emitted informational lines before the final JSON payload.
            trimmed
                .lines()
                .rev()
                .map(str::trim)
                .filter(|line| line.starts_with('{'))
                .find_map(|line| serde_json::from_str::<T>(line).ok())
                .ok_or_else(|| BuildError::InvalidCargoMiresJson {
                    detail: primary_err.to_string(),
                })?
        }
    };

    let schema = schema_of(&parsed);
    if schema != IPC_JSON_SCHEMA {
        return Err(BuildError::InvalidCargoMiresJson {
            detail: format!("unsupported schema version {schema} (expected {IPC_JSON_SCHEMA})"),
        });
    }

    Ok(parsed)
}

pub(super) fn parse_cargo_mires_json(stdout: &str) -> Result<BuildJsonOutput<serde_json::Value>> {
    parse_ipc_json(stdout, |parsed| parsed.schema)
}

pub(super) fn load_artifact_manifest(
    manifest_path: Option<PathBuf>,
    fallback_value: Option<&serde_json::Value>,
) -> Result<(Option<PathBuf>, Option<String>)> {
    if let Some(path) = manifest_path {
        if path.is_file() {
            let json = fs::read_to_string(&path).map_err(|source| BuildError::Io {
                path: path.clone(),
                source,
            })?;
            let pair = ArtifactManifestFile { path, json };
            return Ok((Some(pair.path), Some(pair.json)));
        }
        let fallback_json = fallback_value.and_then(|v| serde_json::to_string_pretty(v).ok());
        return Ok((Some(path), fallback_json));
    }
    Ok((
        None,
        fallback_value.and_then(|v| serde_json::to_string_pretty(v).ok()),
    ))
}

pub(super) fn build_artifacts_from_json(
    parsed: BuildJsonOutput<serde_json::Value>,
) -> Result<CrateArtifacts> {
    if !parsed.program.is_file() {
        return Err(BuildError::MissingOutput {
            path: parsed.program,
        });
    }

    let (manifest_path, manifest_json) =
        load_artifact_manifest(parsed.manifest_path, parsed.manifest.as_ref())?;

    let chunks: Vec<CrateChunk> = parsed
        .chunks
        .into_iter()
        .map(|chunk| CrateChunk {
            name: chunk.name,
            kind: chunk.kind,
            path: chunk.path,
            source_map: chunk.source_map,
            dts: chunk.dts,
            sha256: chunk.sha256,
            bytes: chunk.bytes,
        })
        .collect();

    let extra_files = collect_extra_asset_files(
        &parsed.out_dir,
        &parsed.program,
        parsed.source_map.as_deref(),
        parsed.dts.as_deref(),
        parsed.runtime_file.as_deref(),
        parsed.package_json.as_deref(),
        manifest_path.as_deref(),
        &chunks,
        &parsed.extra_files,
        parsed.manifest.as_ref(),
        manifest_json.as_deref(),
    );

    Ok(CrateArtifacts {
        program: parsed.program,
        source_map: parsed.source_map,
        dts: parsed.dts,
        runtime: parsed.runtime_file,
        package_json: parsed.package_json,
        out_dir: parsed.out_dir,
        chunks,
        external_imports: parsed.external_imports,
        extra_files,
        manifest_path,
        manifest_json,
        rust_module: None,
        is_stub: false,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "asset collection deduplicates against all primary, chunk, and manifest paths"
)]
fn collect_extra_asset_files(
    out_dir: &Path,
    program: &Path,
    source_map: Option<&Path>,
    dts: Option<&Path>,
    runtime: Option<&Path>,
    package_json: Option<&Path>,
    manifest_path: Option<&Path>,
    chunks: &[CrateChunk],
    reported_extra: &[PathBuf],
    manifest_val: Option<&serde_json::Value>,
    manifest_json: Option<&str>,
) -> Vec<PathBuf> {
    let mut known_rel = BTreeSet::new();
    let mut record_known = |path: &Path| {
        if let Ok(rel) = path.strip_prefix(out_dir) {
            known_rel.insert(to_forward_slash(rel));
        }
    };
    record_known(program);
    if let Some(p) = source_map {
        record_known(p);
    }
    if let Some(p) = dts {
        record_known(p);
    }
    if let Some(p) = runtime {
        record_known(p);
    }
    if let Some(p) = package_json {
        record_known(p);
    }
    if let Some(p) = manifest_path {
        record_known(p);
    }
    for chunk in chunks {
        record_known(&chunk.path);
        if let Some(p) = &chunk.source_map {
            record_known(p);
        }
        if let Some(p) = &chunk.dts {
            record_known(p);
        }
    }

    let mut extras = BTreeSet::new();
    let mut maybe_add = |path: PathBuf| {
        if !path.is_file() {
            return;
        }
        let Ok(rel) = path.strip_prefix(out_dir) else {
            return;
        };
        let rel_str = to_forward_slash(rel);
        if SafeRelPath::parse(&rel_str).is_ok() && !known_rel.contains(&rel_str) {
            extras.insert(path);
        }
    };

    for path in reported_extra {
        maybe_add(path.clone());
    }

    // Discover `--dev-esm` partition files under `<out_dir>/<stem>.parts/`.
    if let Some(stem) = program.file_stem().and_then(OsStr::to_str) {
        let parts_dir = out_dir.join(format!("{stem}.parts"));
        if parts_dir.is_dir() {
            let mut stack = vec![parts_dir];
            while let Some(dir) = stack.pop() {
                let Ok(entries) = fs::read_dir(&dir) else {
                    continue;
                };
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        stack.push(path);
                    } else if path.is_file() {
                        maybe_add(path);
                    }
                }
            }
        }
    }

    // Discover crate-local `./...` JS assets referenced in the linker manifest.
    let parsed_fallback = if manifest_val.is_none() {
        manifest_json.and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
    } else {
        None
    };
    if let Some(doc) = manifest_val.or(parsed_fallback.as_ref()) {
        if let Some(artifacts_obj) = doc.get("artifacts").and_then(serde_json::Value::as_object) {
            for artifact in artifacts_obj.values() {
                let Some(imports) = artifact
                    .get("imports")
                    .and_then(serde_json::Value::as_object)
                else {
                    continue;
                };
                for (specifier, target) in imports {
                    if !target.is_null() {
                        continue;
                    }
                    let Some(safe_rel) = SafeRelPath::parse_dot_slash(specifier) else {
                        continue;
                    };
                    maybe_add(safe_rel.join_onto(out_dir));
                }
            }
        }
    }

    extras.into_iter().collect()
}

#[cfg(test)]
pub(super) fn write_rust_module(artifacts: &CrateArtifacts, file_name: &str) -> Result<PathBuf> {
    let rel = validate_relative_module_path(file_name)?;
    write_rust_module_rel(artifacts, &rel, true)
}

pub(super) fn write_rust_module_rel(
    artifacts: &CrateArtifacts,
    rel: &SafeRelPath,
    embed_source_map: bool,
) -> Result<PathBuf> {
    let module_path = rel.join_onto(&artifacts.out_dir);
    if let Some(parent) = module_path.parent() {
        fs::create_dir_all(parent).map_err(|source| BuildError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let rendered = render_rust_module(artifacts, &module_path, embed_source_map)?;
    fs::write(&module_path, rendered.as_bytes()).map_err(|source| BuildError::Io {
        path: module_path.clone(),
        source,
    })?;
    Ok(module_path)
}

pub(super) fn write_single_file_rust_module_rel(
    artifacts: &SingleFileArtifacts,
    rel: &SafeRelPath,
    embed_source_map: bool,
) -> Result<PathBuf> {
    let view = CrateArtifacts {
        program: artifacts.program.clone(),
        source_map: artifacts.source_map.clone(),
        dts: artifacts.dts.clone(),
        runtime: artifacts.runtime.clone(),
        package_json: None,
        out_dir: artifacts.out_dir.clone(),
        chunks: Vec::new(),
        external_imports: Vec::new(),
        extra_files: Vec::new(),
        manifest_path: artifacts.manifest_path.clone(),
        manifest_json: artifacts.manifest_json.clone(),
        rust_module: artifacts.rust_module.clone(),
        is_stub: artifacts.is_stub,
    };
    write_rust_module_rel(&view, rel, embed_source_map)
}

pub(super) fn validate_relative_module_path(file_name: &str) -> Result<SafeRelPath> {
    SafeRelPath::parse(file_name.trim()).map_err(|_| BuildError::InvalidRustModulePath {
        path: file_name.to_owned(),
    })
}

pub(super) fn collect_published_relative_paths(
    out_dir: &Path,
    artifacts: &CrateArtifacts,
) -> BTreeSet<String> {
    let mut published = BTreeSet::new();
    let mut record = |path: &Path| {
        if let Ok(rel) = path.strip_prefix(out_dir) {
            let rel_str = to_forward_slash(rel);
            if let Ok(safe) = SafeRelPath::parse(&rel_str) {
                published.insert(safe.into_string());
            }
        }
    };

    record(&artifacts.program);
    if let Some(path) = &artifacts.source_map {
        record(path);
    }
    if let Some(path) = &artifacts.dts {
        record(path);
    }
    if let Some(path) = &artifacts.runtime {
        record(path);
    }
    if let Some(path) = &artifacts.package_json {
        record(path);
    }
    if let Some(path) = &artifacts.manifest_path {
        record(path);
    }
    if let Some(path) = &artifacts.rust_module {
        record(path);
    }
    for chunk in &artifacts.chunks {
        record(&chunk.path);
        if let Some(path) = &chunk.source_map {
            record(path);
        }
        if let Some(path) = &chunk.dts {
            record(path);
        }
    }
    for extra in &artifacts.extra_files {
        record(extra);
    }

    published
}

pub(super) fn reconcile_published_outputs(
    out_dir: &Path,
    stamp_path: &Path,
    current: &BTreeSet<String>,
) -> Result<()> {
    if stamp_path.is_file() {
        let previous = fs::read_to_string(stamp_path).map_err(|source| BuildError::Io {
            path: stamp_path.to_path_buf(),
            source,
        })?;
        for line in previous.lines() {
            let rel = line.trim();
            if rel.is_empty() || current.contains(rel) {
                continue;
            }
            let Ok(safe_rel) = SafeRelPath::parse(rel) else {
                continue;
            };
            let stale_path = safe_rel.join_onto(out_dir);
            if stale_path.is_file() {
                if let Err(err) = fs::remove_file(&stale_path) {
                    if err.kind() != std::io::ErrorKind::NotFound {
                        return Err(BuildError::Io {
                            path: stale_path,
                            source: err,
                        });
                    }
                }
                let mut parent = stale_path.parent();
                while let Some(dir) = parent {
                    if dir == out_dir {
                        break;
                    }
                    if fs::remove_dir(dir).is_err() {
                        break;
                    }
                    parent = dir.parent();
                }
            }
        }
    }

    let mut content = String::new();
    for rel in current {
        content.push_str(rel);
        content.push('\n');
    }
    if let Some(parent) = stamp_path.parent() {
        fs::create_dir_all(parent).map_err(|source| BuildError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    fs::write(stamp_path, content.as_bytes()).map_err(|source| BuildError::Io {
        path: stamp_path.to_path_buf(),
        source,
    })?;
    Ok(())
}

pub(super) fn render_rust_module(
    artifacts: &CrateArtifacts,
    module_path: &Path,
    embed_source_map: bool,
) -> Result<String> {
    let module_dir = module_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(&artifacts.out_dir);

    let entry_bytes = fs::read(&artifacts.program).map_err(|source| BuildError::Io {
        path: artifacts.program.clone(),
        source,
    })?;
    let entry_sha256 = format!("{:x}", Sha256::digest(&entry_bytes));
    let entry_name = relative_asset_name(&artifacts.out_dir, &artifacts.program);
    let entry_inc = include_path_for(module_dir, &artifacts.program);

    let mut out = String::new();
    out.push_str("// @generated by mires-build; do not edit.\n\n");

    let _ = writeln!(
        out,
        "#[allow(clippy::allow_attributes, dead_code, reason = \"generated asset constants may be used selectively\")]"
    );
    let _ = writeln!(
        out,
        "pub const ENTRY_NAME: &str = {};",
        rust_str_lit(&entry_name)
    );
    let _ = writeln!(
        out,
        "#[allow(clippy::allow_attributes, dead_code, reason = \"generated asset constants may be used selectively\")]"
    );
    let _ = writeln!(
        out,
        "pub const ENTRY_JS: &str = include_str!({});",
        rust_str_lit(&entry_inc)
    );
    let _ = writeln!(
        out,
        "#[allow(clippy::allow_attributes, dead_code, reason = \"generated asset constants may be used selectively\")]"
    );
    let _ = writeln!(
        out,
        "pub const ENTRY_SHA256: &str = {};",
        rust_str_lit(&entry_sha256)
    );

    let _ = writeln!(
        out,
        "#[allow(clippy::allow_attributes, dead_code, reason = \"generated asset constants may be used selectively\")]"
    );
    if let Some(map_path) = &artifacts.source_map {
        let map_inc = include_path_for(module_dir, map_path);
        let _ = writeln!(
            out,
            "pub const SOURCE_MAP: Option<&str> = Some(include_str!({}));",
            rust_str_lit(&map_inc)
        );
    } else {
        out.push_str("pub const SOURCE_MAP: Option<&str> = None;\n");
    }

    out.push_str(
        "\n#[allow(clippy::allow_attributes, dead_code, reason = \"generated asset constants may be used selectively\")]\n\
         #[derive(Clone, Copy, Debug, Eq, PartialEq)]\n\
         pub struct ChunkAsset {\n\
             pub name: &'static str,\n\
             pub kind: &'static str,\n\
             pub file_name: &'static str,\n\
             pub sha256: &'static str,\n\
             pub bytes: &'static [u8],\n\
             pub source_map: Option<&'static [u8]>,\n\
             pub dts: Option<&'static str>,\n\
         }\n\n",
    );

    let _ = writeln!(
        out,
        "#[allow(clippy::allow_attributes, dead_code, reason = \"generated asset constants may be used selectively\")]"
    );
    out.push_str("pub const CHUNKS: &[ChunkAsset] = &[\n");
    for chunk in &artifacts.chunks {
        let chunk_file = relative_asset_name(&artifacts.out_dir, &chunk.path);
        let chunk_inc = include_path_for(module_dir, &chunk.path);
        let map_expr = match &chunk.source_map {
            Some(map) => format!(
                "Some(include_bytes!({}))",
                rust_str_lit(&include_path_for(module_dir, map))
            ),
            None => "None".to_owned(),
        };
        let dts_expr = match &chunk.dts {
            Some(dts) if dts.is_file() => format!(
                "Some(include_str!({}))",
                rust_str_lit(&include_path_for(module_dir, dts))
            ),
            _ => "None".to_owned(),
        };
        let _ = writeln!(
            out,
            "    ChunkAsset {{\n\
             \x20       name: {},\n\
             \x20       kind: {},\n\
             \x20       file_name: {},\n\
             \x20       sha256: {},\n\
             \x20       bytes: include_bytes!({}),\n\
             \x20       source_map: {map_expr},\n\
             \x20       dts: {dts_expr},\n\
             \x20   }},",
            rust_str_lit(&chunk.name),
            rust_str_lit(chunk.kind.as_str()),
            rust_str_lit(&chunk_file),
            rust_str_lit(chunk.sha256.as_str()),
            rust_str_lit(&chunk_inc),
        );
    }
    out.push_str("];\n\n");

    let mut files: Vec<(String, String)> = Vec::new();
    let mut seen_files = BTreeSet::new();
    let mut push_file = |path: &Path| {
        let rel = relative_asset_name(&artifacts.out_dir, path);
        if seen_files.insert(rel.clone()) {
            let inc = include_path_for(module_dir, path);
            files.push((rel, inc));
        }
    };

    push_file(&artifacts.program);
    if embed_source_map {
        if let Some(map_path) = &artifacts.source_map {
            push_file(map_path);
        }
    }
    if let Some(runtime_path) = &artifacts.runtime {
        push_file(runtime_path);
    }
    for chunk in &artifacts.chunks {
        push_file(&chunk.path);
        if embed_source_map {
            if let Some(map_path) = &chunk.source_map {
                push_file(map_path);
            }
        }
    }
    for extra in &artifacts.extra_files {
        if !embed_source_map && extra.extension() == Some(OsStr::new("map")) {
            continue;
        }
        push_file(extra);
    }

    let _ = writeln!(
        out,
        "#[allow(clippy::allow_attributes, dead_code, reason = \"generated asset constants may be used selectively\")]"
    );
    out.push_str("pub const FILES: &[(&str, &[u8])] = &[\n");
    for (rel, inc) in &files {
        let _ = writeln!(
            out,
            "    ({}, include_bytes!({})),",
            rust_str_lit(rel),
            rust_str_lit(inc)
        );
    }
    out.push_str("];\n\n");

    let _ = writeln!(
        out,
        "#[allow(clippy::allow_attributes, dead_code, reason = \"generated asset constants may be used selectively\")]"
    );
    out.push_str("pub const EXTERNAL_IMPORTS: &[&str] = &[\n");
    for specifier in &artifacts.external_imports {
        let _ = writeln!(out, "    {},", rust_str_lit(specifier));
    }
    out.push_str("];\n\n");

    let _ = writeln!(
        out,
        "#[allow(clippy::allow_attributes, dead_code, reason = \"generated asset constants may be used selectively\")]"
    );
    if let Some(manifest_path) = &artifacts.manifest_path {
        if manifest_path.is_file() {
            let manifest_inc = include_path_for(module_dir, manifest_path);
            let _ = writeln!(
                out,
                "pub const MANIFEST_JSON: Option<&str> = Some(include_str!({}));",
                rust_str_lit(&manifest_inc)
            );
        } else if let Some(json) = &artifacts.manifest_json {
            let _ = writeln!(
                out,
                "pub const MANIFEST_JSON: Option<&str> = Some({});",
                rust_str_lit(json)
            );
        } else {
            out.push_str("pub const MANIFEST_JSON: Option<&str> = None;\n");
        }
    } else if let Some(json) = &artifacts.manifest_json {
        let _ = writeln!(
            out,
            "pub const MANIFEST_JSON: Option<&str> = Some({});",
            rust_str_lit(json)
        );
    } else {
        out.push_str("pub const MANIFEST_JSON: Option<&str> = None;\n");
    }

    Ok(out)
}

fn relative_asset_name(out_dir: &Path, path: &Path) -> String {
    if let Ok(rel) = path.strip_prefix(out_dir) {
        return to_forward_slash(rel);
    }
    path.file_name()
        .and_then(OsStr::to_str)
        .map_or_else(|| to_forward_slash(path), str::to_owned)
}

fn include_path_for(module_dir: &Path, asset_path: &Path) -> String {
    if let Ok(rel) = asset_path.strip_prefix(module_dir) {
        return to_forward_slash(rel);
    }
    let resolved = fs::canonicalize(asset_path).unwrap_or_else(|_| asset_path.to_path_buf());
    to_forward_slash(&resolved)
}

fn to_forward_slash(path: &Path) -> String {
    path.components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
        .replace("//", "/")
}

pub(super) fn rust_str_lit(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}
