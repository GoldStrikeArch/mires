//! Pure-Rust runtime shim trimmer and emitter.
//!
//! Replaces `scripts/minimal-shim.mjs` with an in-process implementation over the bundled
//! `runtime/shim.js` index (`crate::plan::cost::shim()`). Supports three output formats:
//!
//! * [`RuntimeFormat::Script`] — plain script assigning `globalThis.__rt.<name> = ...`.
//! * [`RuntimeFormat::EsmModule`] — lexical `$rt_<name>` ES module with dead-feature elisions and
//!   `export { $rt_<name> as <name>, ... };`.
//! * [`RuntimeFormat::InlinePrelude`] — compact lexical `$rt_<name>` prelude with the same
//!   dead-feature elisions, ending in `const __rt = { <direct>: $rt_<direct>, ... };` so a
//!   self-contained module resolves `__rt.<name>` lexically with zero global mutation.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use rcgjs_object::artifact::{Artifact, ArtifactKind, ArtifactManifest};

use crate::plan::cost::{self, ShimIndex};

/// Output shape for [`emit_minimal_shim`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RuntimeFormat {
    /// Plain script setting members on `globalThis.__rt`.
    Script,
    /// Lexical ES module exporting `$rt_<name> as <name>` with dead-feature elisions.
    EsmModule,
    /// Lexical inline prelude ending with `const __rt = { ... };` for directly referenced members.
    InlinePrelude,
}

struct EmittedShim {
    names: Vec<String>,
    source: String,
}

/// Options controlling manifest-driven runtime emission (`--emit-runtime`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EmitRuntimeOptions {
    /// Emit an ES module (`export { ... }`) instead of a plain `globalThis.__rt` script.
    pub module: bool,
    /// Emit every canonical helper in `runtime/shim.js` instead of only the reachable subset.
    pub full: bool,
    /// Strip comments and unnecessary whitespace from the emitted JavaScript runtime.
    pub minify: bool,
}

/// Emits the smallest closed subset of the bundled `runtime/shim.js` needed by `direct`.
///
/// Member statements are emitted in original `runtime/shim.js` declaration order. Returns an error
/// if any directly or transitively reached member is absent from `runtime/shim.js`.
pub fn emit_minimal_shim(
    direct: &BTreeSet<String>,
    format: RuntimeFormat,
) -> Result<String, String> {
    emit_minimal_shim_with_minify(direct, format, false)
}

/// Like [`emit_minimal_shim`], with optional comment/whitespace minification for release builds.
pub fn emit_minimal_shim_with_minify(
    direct: &BTreeSet<String>,
    format: RuntimeFormat,
    minify: bool,
) -> Result<String, String> {
    emit_minimal_shim_from(cost::shim(), direct, format, minify).map(|emitted| emitted.source)
}

/// Emits every member of the bundled `runtime/shim.js` as either an ES module (`module == true`)
/// or a plain script (`module == false`).
pub fn emit_full_shim(module: bool) -> String {
    emit_full_shim_from(cost::shim(), module, false).source
}

/// Pure-Rust equivalent of `scripts/minimal-shim.mjs --manifest <manifest.json> <out.js>`.
///
/// Verifies the artifact manifest and all referenced program files, computes the union of direct
/// runtime helpers across reachable program entries (or all helpers when `full` is set), writes
/// `<out.js>`, binds `runtime.artifact` (and ESM runtime import edges) in `<manifest.json>`, and
/// re-verifies the updated manifest on disk.
pub fn emit_runtime_from_manifest(
    manifest_path: &Path,
    out_path: &Path,
    module: bool,
    full: bool,
) -> Result<(), String> {
    emit_runtime_from_manifest_with_options(
        manifest_path,
        out_path,
        EmitRuntimeOptions {
            module,
            full,
            minify: false,
        },
    )
}

/// Manifest-driven runtime emission with explicit [`EmitRuntimeOptions`].
pub fn emit_runtime_from_manifest_with_options(
    manifest_path: &Path,
    out_path: &Path,
    options: EmitRuntimeOptions,
) -> Result<(), String> {
    let EmitRuntimeOptions {
        module,
        full,
        minify,
    } = options;
    let mut manifest = ArtifactManifest::read(manifest_path).map_err(|err| err.to_string())?;
    let manifest_dir = manifest_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    manifest
        .verify(manifest_dir)
        .map_err(|err| err.to_string())?;
    let directory = fs::canonicalize(manifest_dir).map_err(|err| err.to_string())?;

    let (output_identity, provider_name) =
        resolve_provider_output(&directory, out_path, &manifest)?;

    let mut resources = BTreeSet::new();
    for entry_name in manifest.entries.keys() {
        let reachable = manifest
            .reachable(entry_name)
            .map_err(|err| err.to_string())?;
        resources.extend(reachable);
    }

    let index = cost::shim();
    let canonical_sha256 = cost::runtime_source_sha256();
    let (direct, requirements) = collect_manifest_requirements(
        &manifest,
        &directory,
        &resources,
        index,
        &canonical_sha256,
        &output_identity,
        module,
    )?;

    let emitted = if full {
        emit_full_shim_from(index, module, minify)
    } else {
        let format = if module {
            RuntimeFormat::EsmModule
        } else {
            RuntimeFormat::Script
        };
        emit_minimal_shim_from(index, &direct, format, minify)?
    };

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|err| format!("error creating `{}`: {err}", parent.display()))?;
    }
    fs::write(out_path, emitted.source.as_bytes())
        .map_err(|err| format!("error writing `{}`: {err}", out_path.display()))?;

    for name in &requirements {
        if let Some(artifact) = manifest.artifacts.get_mut(name) {
            if let Some(runtime) = artifact.runtime.as_mut() {
                runtime.artifact = Some(provider_name.clone());
                if let Some(mod_spec) = &runtime.module {
                    artifact
                        .imports
                        .insert(mod_spec.clone(), Some(provider_name.clone()));
                }
            }
        }
    }

    let mut runtime_artifact = Artifact::new(ArtifactKind::Runtime, emitted.source.as_bytes());
    if module {
        runtime_artifact.exports = emitted.names.into_iter().collect();
    }
    manifest.artifacts.insert(provider_name, runtime_artifact);

    manifest
        .write(manifest_path)
        .map_err(|err| format!("error writing `{}`: {err}", manifest_path.display()))?;
    ArtifactManifest::read(manifest_path)
        .and_then(|reloaded| reloaded.verify(manifest_dir))
        .map_err(|err| format!("artifact verification after runtime emission failed: {err}"))?;
    Ok(())
}

fn resolve_provider_output(
    directory: &Path,
    out_path: &Path,
    manifest: &ArtifactManifest,
) -> Result<(PathBuf, String), String> {
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|err| format!("error creating `{}`: {err}", parent.display()))?;
    }
    let output_identity = if out_path.exists() {
        fs::canonicalize(out_path).map_err(|err| err.to_string())?
    } else {
        let out_parent = out_path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = out_path
            .file_name()
            .ok_or_else(|| "runtime output must name a file".to_owned())?;
        fs::canonicalize(out_parent)
            .map_err(|err| err.to_string())?
            .join(file_name)
    };

    let rel = output_identity
        .strip_prefix(directory)
        .map_err(|_| "runtime output must be inside the artifact package".to_owned())?;
    let mut parts = Vec::new();
    for component in rel.components() {
        match component {
            Component::Normal(part) => {
                let text = part
                    .to_str()
                    .ok_or_else(|| "runtime output path must be valid UTF-8".to_owned())?;
                if text.is_empty() || text.contains('\\') {
                    return Err("runtime output must be inside the artifact package".to_owned());
                }
                parts.push(text);
            }
            _ => return Err("runtime output must be inside the artifact package".to_owned()),
        }
    }
    if parts.is_empty() {
        return Err("runtime output must be inside the artifact package".to_owned());
    }
    let provider_name = parts.join("/");

    if manifest
        .artifacts
        .get(&provider_name)
        .is_some_and(|existing| existing.kind != ArtifactKind::Runtime)
    {
        return Err("runtime output collides with a compiler artifact".to_owned());
    }

    Ok((output_identity, provider_name))
}

fn collect_manifest_requirements(
    manifest: &ArtifactManifest,
    directory: &Path,
    resources: &BTreeSet<String>,
    index: &ShimIndex,
    canonical_sha256: &str,
    output_identity: &Path,
    module: bool,
) -> Result<(BTreeSet<String>, Vec<String>), String> {
    let mut direct = BTreeSet::new();
    let mut requirements = Vec::new();

    for name in resources {
        let Some(artifact) = manifest.artifacts.get(name) else {
            continue;
        };
        if artifact.kind != ArtifactKind::Program {
            continue;
        }
        let program_text = fs::read_to_string(directory.join(name))
            .map_err(|err| format!("{name}: error reading program artifact: {err}"))?;
        let observed = cost::runtime_members(&program_text);
        let declared: BTreeSet<String> = artifact
            .runtime
            .as_ref()
            .map(|rt| {
                rt.direct
                    .iter()
                    .chain(rt.external.iter())
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        if observed != declared {
            return Err(format!(
                "{name}: runtime members disagree with linker manifest"
            ));
        }
        let Some(runtime) = &artifact.runtime else {
            continue;
        };
        if runtime.source_sha256 != canonical_sha256 {
            return Err("canonical runtime source differs from compiler manifest".to_owned());
        }
        if module != runtime.module.is_some() {
            return Err(format!(
                "{name}: runtime module mode disagrees with manifest"
            ));
        }
        if module && !runtime.external.is_empty() {
            let ext: Vec<&str> = runtime.external.iter().map(String::as_str).collect();
            return Err(format!(
                "{name}: canonical runtime cannot supply external host members ({}); \
                 use an application provider with shim(false)",
                ext.join(", ")
            ));
        }
        if runtime
            .external
            .iter()
            .any(|member| index.members.contains_key(member))
        {
            return Err(format!(
                "{name}: canonical runtime helper declared as external"
            ));
        }
        if let Some(mod_spec) = &runtime.module {
            if !mod_spec.starts_with("./")
                || lexical_join(directory, Path::new(mod_spec)) != output_identity
            {
                return Err(format!(
                    "{name}: output does not supply declared runtime {mod_spec}"
                ));
            }
        }
        let closed = index.closure(&runtime.direct);
        let missing: Vec<&str> = closed
            .iter()
            .filter(|member| !index.members.contains_key(member.as_str()))
            .map(String::as_str)
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "the program reaches missing runtime members: {}",
                missing.join(", ")
            ));
        }
        if closed != runtime.closure {
            return Err(format!("{name}: runtime closure differs from manifest"));
        }
        direct.extend(runtime.direct.iter().cloned());
        requirements.push(name.clone());
    }

    Ok((direct, requirements))
}

fn lexical_join(base: &Path, relative: &Path) -> PathBuf {
    let mut normalized = base.to_path_buf();
    for component in relative.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            Component::Normal(part) => normalized.push(part),
            Component::RootDir | Component::Prefix(_) => {
                normalized = PathBuf::from(component.as_os_str());
            }
        }
    }
    normalized
}

fn emit_minimal_shim_from(
    index: &ShimIndex,
    direct: &BTreeSet<String>,
    format: RuntimeFormat,
    minify: bool,
) -> Result<EmittedShim, String> {
    if format == RuntimeFormat::InlinePrelude && direct.is_empty() {
        return Ok(EmittedShim {
            names: Vec::new(),
            source: String::new(),
        });
    }

    let needed = index.closure(direct);
    let missing: Vec<&str> = needed
        .iter()
        .filter(|name| !index.members.contains_key(name.as_str()))
        .map(String::as_str)
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "the program reaches missing runtime members: {}",
            missing.join(", ")
        ));
    }

    let names: Vec<String> = index
        .order
        .iter()
        .filter(|name| needed.contains(*name))
        .cloned()
        .collect();
    let raw_source = render_shim(index, &names, &needed, direct, format);
    let source = if minify {
        let mangled = match format {
            RuntimeFormat::EsmModule => mangle_shim_js(&raw_source, MangleScope::Module),
            RuntimeFormat::InlinePrelude => mangle_shim_js(&raw_source, MangleScope::InlinePrelude),
            RuntimeFormat::Script => raw_source,
        };
        minify_shim_js(&mangled)
    } else {
        raw_source
    };
    Ok(EmittedShim { names, source })
}

fn emit_full_shim_from(index: &ShimIndex, module: bool, minify: bool) -> EmittedShim {
    let names = index.order.clone();
    let needed: BTreeSet<String> = names.iter().cloned().collect();
    let format = if module {
        RuntimeFormat::EsmModule
    } else {
        RuntimeFormat::Script
    };
    let raw_source = render_shim(index, &names, &needed, &needed, format);
    let source = if minify {
        let mangled = match format {
            RuntimeFormat::EsmModule => mangle_shim_js(&raw_source, MangleScope::Module),
            RuntimeFormat::InlinePrelude => mangle_shim_js(&raw_source, MangleScope::InlinePrelude),
            RuntimeFormat::Script => raw_source,
        };
        minify_shim_js(&mangled)
    } else {
        raw_source
    };
    EmittedShim { names, source }
}

fn render_shim(
    index: &ShimIndex,
    names: &[String],
    needed: &BTreeSet<String>,
    direct: &BTreeSet<String>,
    format: RuntimeFormat,
) -> String {
    if format == RuntimeFormat::Script {
        let mut lines = Vec::with_capacity(names.len() + 3);
        lines
            .push("// The subset of runtime/shim.js this program reaches. Generated; do not edit.");
        lines.push("globalThis.__rt = globalThis.__rt || {};");
        for name in names {
            lines.push(index.members[name].as_str());
        }
        lines.push("");
        return lines.join("\n");
    }

    let elide_rc = !needed.contains("retype_rc");
    let elide_boxes = !needed.contains("box")
        && !needed.contains("tail_ref")
        && (!needed.contains("tail_slice") || elide_rc);
    let elide_byte_views = !needed.contains("_bv_enable");
    let elide_element_views = !needed.contains("_element_view");
    let elide_flatten_views = !needed.contains("_flatten_view");
    let elide_blocks = !needed.contains("_register");

    let mut statements = Vec::with_capacity(names.len());
    for name in names {
        let transformed = match name.as_str() {
            "_boxes" if elide_boxes => "const $rt__boxes = null;".to_owned(),
            "_bv" if elide_byte_views => "const $rt__bv = null;".to_owned(),
            "_element_view_of" if elide_element_views => {
                "const $rt__element_view_of = null;".to_owned()
            }
            "_flatten_view_of" if elide_flatten_views => {
                "const $rt__flatten_view_of = null;".to_owned()
            }
            "tail_slice" if elide_rc => {
                "let $rt_tail_slice = (record, key, len) => ({ $b: record[key], $o: 0, $l: len });"
                    .to_owned()
            }
            "tail_slice_raw" if elide_rc => {
                "let $rt_tail_slice_raw = (p, key) => ({ $b: p.$p.$b[p.$p.$o][key], $o: 0, $l: p.$m });"
                    .to_owned()
            }
            "_blocks" if elide_blocks => "const $rt__blocks = null;".to_owned(),
            "_blk_get" if elide_blocks => "let $rt__blk_get = () => undefined;".to_owned(),
            _ => {
                let mut stmt = index.members[name].clone();
                if elide_boxes && name == "_put" {
                    stmt = strip_put_boxes_block(&stmt);
                }
                stmt = rewrite_leading_assignment(&stmt);
                rewrite_rt_refs(&stmt)
            }
        };
        statements.push(transformed);
    }

    let raw_body = statements.join("\n");
    let (body, has_err_helper) = dedup_err_prefix(&raw_body);

    let mut output = Vec::new();
    if format == RuntimeFormat::EsmModule {
        output.push(
            "// The subset of runtime/shim.js this program reaches. Generated; do not edit."
                .to_owned(),
        );
    }
    if has_err_helper {
        output.push("const $rt_err = (m) => new Error(\"rustc_codegen_js: \" + m);".to_owned());
    }
    if !body.is_empty() {
        output.push(body);
    }

    match format {
        RuntimeFormat::EsmModule => {
            if names.is_empty() {
                output.push("export {};".to_owned());
            } else {
                let exports: Vec<String> = names
                    .iter()
                    .map(|name| format!("  $rt_{name} as {name},"))
                    .collect();
                output.push(format!("export {{\n{}\n}};", exports.join("\n")));
            }
            output.push(String::new());
        }
        RuntimeFormat::InlinePrelude => {
            let bindings: Vec<String> = names
                .iter()
                .filter(|name| direct.contains(*name))
                .map(|name| format!("{name}: $rt_{name}"))
                .collect();
            output.push(format!("const __rt = {{ {} }};", bindings.join(", ")));
            output.push(String::new());
        }
        RuntimeFormat::Script => unreachable!(),
    }

    output.join("\n")
}

/// Replaces a leading `globalThis.__rt.<ident>\s*=` with `let $rt_<ident> =`.
fn rewrite_leading_assignment(stmt: &str) -> String {
    let Some(rest) = stmt.strip_prefix("globalThis.__rt.") else {
        return stmt.to_owned();
    };
    let id_len = ident_prefix_len(rest);
    if id_len == 0 {
        return stmt.to_owned();
    }
    let name = &rest[..id_len];
    let after_name = &rest[id_len..];
    let trimmed = after_name.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let Some(rhs) = trimmed.strip_prefix('=') else {
        return stmt.to_owned();
    };
    format!("let $rt_{name} ={rhs}")
}

/// Rewrites `(globalThis.)?__rt.<ident>` references outside string literals and comments to
/// `$rt_<ident>`, ignoring references embedded in a larger identifier or property chain.
fn rewrite_rt_refs(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\'' | b'"' => {
                let quote = bytes[i];
                let start = i;
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 1;
                        i += source[i..].chars().next().map_or(1, char::len_utf8);
                        continue;
                    }
                    let ch = bytes[i];
                    i += 1;
                    if ch == quote {
                        break;
                    }
                }
                out.push_str(&source[start..i]);
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                let start = i;
                i += 2;
                while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
                    i += 1;
                }
                out.push_str(&source[start..i]);
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'*' => {
                let start = i;
                i += 2;
                while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                if i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i = bytes.len();
                }
                out.push_str(&source[start..i]);
            }
            _ => {
                let rest = &source[i..];
                let prefix_len = if rest.starts_with("globalThis.__rt.") {
                    Some("globalThis.__rt.".len())
                } else if rest.starts_with("__rt.") {
                    Some("__rt.".len())
                } else {
                    None
                };
                if let Some(plen) = prefix_len {
                    let after = &rest[plen..];
                    let id_len = ident_prefix_len(after);
                    if id_len > 0 {
                        let blocked = i > 0 && is_boundary_blocker(bytes[i - 1]);
                        if blocked {
                            out.push_str(&rest[..plen + id_len]);
                        } else {
                            out.push_str("$rt_");
                            out.push_str(&after[..id_len]);
                        }
                        i += plen + id_len;
                        continue;
                    }
                }
                let ch = rest.chars().next().expect("i < bytes.len()");
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    out
}

/// Factors repeated `new Error(<ws>"rustc_codegen_js: ...)` prefixes into `$rt_err(<ws>"...)`
/// when at least two sites appear in `body`.
fn dedup_err_prefix(body: &str) -> (String, bool) {
    const NEEDLE: &str = "new Error(";
    const PREFIX: &str = "\"rustc_codegen_js: ";
    let mut matches = Vec::new();
    let mut cursor = 0;
    while let Some(rel) = body[cursor..].find(NEEDLE) {
        let start = cursor + rel;
        let after_open = start + NEEDLE.len();
        let ws_len = body[after_open..]
            .bytes()
            .take_while(u8::is_ascii_whitespace)
            .count();
        let after_ws = after_open + ws_len;
        if body[after_ws..].starts_with(PREFIX) {
            let end = after_ws + PREFIX.len();
            matches.push((start, after_open, after_ws, end));
            cursor = end;
        } else {
            cursor = after_open;
        }
    }
    if matches.len() < 2 {
        return (body.to_owned(), false);
    }
    let mut out = String::with_capacity(body.len());
    let mut last = 0;
    for (start, after_open, after_ws, end) in matches {
        out.push_str(&body[last..start]);
        out.push_str("$rt_err(");
        out.push_str(&body[after_open..after_ws]);
        out.push('"');
        last = end;
    }
    out.push_str(&body[last..]);
    (out, true)
}

/// Removes `_put`'s `_boxes` registration branch when `_boxes` is elided.
///
/// Mirrors `scripts/minimal-shim.mjs`'s `_put` elision regex.
fn strip_put_boxes_block(stmt: &str) -> String {
    let Some((start, end)) = find_put_boxes_block(stmt) else {
        return stmt.to_owned();
    };
    let mut out = String::with_capacity(stmt.len() - (end - start));
    out.push_str(&stmt[..start]);
    out.push_str(&stmt[end..]);
    out
}

fn find_put_boxes_block(stmt: &str) -> Option<(usize, usize)> {
    let bytes = stmt.as_bytes();
    let mut search = 0;
    while let Some(rel) = stmt[search..].find('\n') {
        let nl = search + rel;
        search = nl + 1;
        let match_start = if nl > 0 && bytes[nl - 1] == b'\r' {
            nl - 1
        } else {
            nl
        };
        let mut p = nl + 1;
        let header_ok = consume_ws_token(stmt, &mut p, "if")
            && consume_ws_token(stmt, &mut p, "(")
            && consume_ws_token(stmt, &mut p, "value")
            && consume_ws_token(stmt, &mut p, "!==")
            && consume_ws_token(stmt, &mut p, "null")
            && consume_ws_token(stmt, &mut p, "&&")
            && consume_ws_token(stmt, &mut p, "typeof value")
            && consume_ws_token(stmt, &mut p, "===")
            && consume_ws_token(stmt, &mut p, "\"object\"")
            && consume_ws_token(stmt, &mut p, "&&");
        if !header_ok {
            continue;
        }
        let Some(has_rel) = stmt[p..].find("_boxes.has(value)") else {
            continue;
        };
        p += has_rel + "_boxes.has(value)".len();
        if !consume_ws_token(stmt, &mut p, ")") || !consume_ws_token(stmt, &mut p, "{") {
            continue;
        }
        let Some(set_rel) = stmt[p..].find("_boxes.set(") else {
            continue;
        };
        if stmt[p..p + set_rel].contains('}') {
            continue;
        }
        p += set_rel + "_boxes.set(".len();
        let Some(semi_rel) = stmt[p..].find(';') else {
            continue;
        };
        if semi_rel == 0 || bytes[p + semi_rel - 1] != b')' {
            continue;
        }
        p += semi_rel + 1;
        if !consume_ws_token(stmt, &mut p, "}") {
            continue;
        }
        return Some((match_start, p));
    }
    None
}

fn consume_ws_token(source: &str, cursor: &mut usize, token: &str) -> bool {
    let bytes = source.as_bytes();
    while *cursor < bytes.len() && bytes[*cursor].is_ascii_whitespace() {
        *cursor += 1;
    }
    if source[*cursor..].starts_with(token) {
        *cursor += token.len();
        true
    } else {
        false
    }
}

fn ident_prefix_len(s: &str) -> usize {
    let bytes = s.as_bytes();
    let Some(&first) = bytes.first() else {
        return 0;
    };
    if !(first.is_ascii_alphabetic() || first == b'_' || first == b'$') {
        return 0;
    }
    1 + bytes[1..]
        .iter()
        .take_while(|&&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
        .count()
}

const fn is_boundary_blocker(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'$' | b'.')
}

/// Minifies generated JavaScript runtime shim source by stripping comments and unnecessary
/// whitespace while preserving strings, template literals, regex literals, and ASI boundaries.
pub fn minify_shim_js(source: &str) -> String {
    let mut minifier = JsMinifier::new(source);
    minifier.run();
    minifier.finish()
}

/// Scope mode controlling how [`mangle_shim_js`] picks collision-free internal identifiers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MangleScope {
    /// Standalone ES module (`shim.mjs`): isolated lexical scope allowing 1-2 character names and
    /// a module-local `void 0` alias for repeated `undefined` literals.
    Module,
    /// Inline prelude sharing top-level scope with the compiled program: uses `$_`-prefixed names
    /// that cannot collide with program-generated `$<base62>` top-level symbols or `__rt`.
    InlinePrelude,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum LexTokKind {
    Ident,
    Other,
    Punct,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum DelimKind {
    Brace,
    ExportBrace,
    Paren,
    Bracket,
}

#[derive(Clone, Copy)]
struct LexTok {
    kind: LexTokKind,
    start: usize,
    end: usize,
    brace_depth: usize,
    enclosing_delim: Option<DelimKind>,
}

/// Mangles internal top-level runtime helper bindings (`$rt_*` and `_*`) in a lexical runtime
/// shim while preserving every exported name in `export { ... as <name> }`, every `__rt` property
/// key in `const __rt = { <name>: ... }`, and every string, template literal, regex, and property
/// access.
fn mangle_shim_js(source: &str, scope: MangleScope) -> String {
    let tokens = tokenize_non_trivia(source);
    if tokens.is_empty() {
        return source.to_owned();
    }

    let mut all_idents: HashSet<&str> = HashSet::with_capacity(tokens.len() / 3);
    let mut declared_top: BTreeSet<&str> = BTreeSet::new();

    for (idx, tok) in tokens.iter().enumerate() {
        if tok.kind != LexTokKind::Ident {
            continue;
        }
        let word = &source[tok.start..tok.end];
        all_idents.insert(word);

        if tok.brace_depth == 0
            && word != "__rt"
            && (word.starts_with("$rt_") || word.starts_with('_'))
            && idx > 0
            && tokens[idx - 1].kind == LexTokKind::Ident
            && matches!(
                &source[tokens[idx - 1].start..tokens[idx - 1].end],
                "let" | "const" | "var" | "function"
            )
        {
            declared_top.insert(word);
        }
    }

    if declared_top.is_empty() {
        return source.to_owned();
    }

    // Count reference frequencies and exclude any candidate ever used as an object shorthand key.
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut unsafe_candidates: HashSet<&str> = HashSet::new();
    let mut safe_undefined_positions: Vec<usize> = Vec::new();

    for (idx, tok) in tokens.iter().enumerate() {
        if tok.kind != LexTokKind::Ident {
            continue;
        }
        let word = &source[tok.start..tok.end];
        let prev = idx
            .checked_sub(1)
            .map(|i| &source[tokens[i].start..tokens[i].end]);
        let next = tokens.get(idx + 1).map(|t| &source[t.start..t.end]);
        let prev_is_dot = prev == Some(".");
        let in_export_as =
            tok.enclosing_delim == Some(DelimKind::ExportBrace) && prev == Some("as");
        let in_brace = tok.enclosing_delim == Some(DelimKind::Brace);
        let is_obj_key = in_brace && matches!(prev, Some("{" | ",")) && next == Some(":");
        let is_obj_shorthand =
            in_brace && matches!(prev, Some("{" | ",")) && matches!(next, Some("," | "}"));

        if word == "undefined" && scope == MangleScope::Module {
            let safe_undef = !prev_is_dot
                && !in_export_as
                && !is_obj_key
                && !is_obj_shorthand
                && !matches!(
                    prev,
                    Some("let" | "const" | "var" | "function" | "class" | "as" | "get" | "set")
                )
                && next != Some("=");
            if safe_undef {
                safe_undefined_positions.push(idx);
            }
            continue;
        }

        if !declared_top.contains(word) {
            continue;
        }
        if prev_is_dot || in_export_as || is_obj_key {
            continue;
        }
        if is_obj_shorthand {
            unsafe_candidates.insert(word);
            continue;
        }
        *counts.entry(word).or_insert(0) += 1;
    }

    for bad in unsafe_candidates {
        counts.remove(bad);
    }

    let alias_undefined = scope == MangleScope::Module && safe_undefined_positions.len() >= 4;
    if counts.is_empty() && !alias_undefined {
        return source.to_owned();
    }

    let mut ranked: Vec<(&str, usize)> = counts.into_iter().collect();
    ranked.sort_by(|a, b| {
        let score_a = a.1 * a.0.len().saturating_sub(1);
        let score_b = b.1 * b.0.len().saturating_sub(1);
        score_b.cmp(&score_a).then_with(|| a.0.cmp(b.0))
    });

    let mut name_gen = ShortNameGen::new(scope, &all_idents);
    let undef_alias: Option<String> = if alias_undefined {
        Some(name_gen.next_name())
    } else {
        None
    };

    let mut rename_map: HashMap<&str, String> = HashMap::with_capacity(ranked.len());
    for (orig, _count) in ranked {
        let short = name_gen.next_name();
        if short.len() < orig.len() {
            rename_map.insert(orig, short);
        }
    }

    if rename_map.is_empty() && undef_alias.is_none() {
        return source.to_owned();
    }

    let undef_set: HashSet<usize> = if undef_alias.is_some() {
        safe_undefined_positions.into_iter().collect()
    } else {
        HashSet::new()
    };

    let mut out = String::with_capacity(source.len());
    if let Some(alias) = &undef_alias {
        out.push_str("const ");
        out.push_str(alias);
        out.push_str("=void 0;\n");
    }

    let mut cursor = 0;
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.kind != LexTokKind::Ident {
            continue;
        }
        let replacement: Option<&str> = if undef_set.contains(&idx) {
            undef_alias.as_deref()
        } else {
            let word = &source[tok.start..tok.end];
            if let Some(mangled) = rename_map.get(word) {
                let prev = idx
                    .checked_sub(1)
                    .map(|i| &source[tokens[i].start..tokens[i].end]);
                let next = tokens.get(idx + 1).map(|t| &source[t.start..t.end]);
                let prev_is_dot = prev == Some(".");
                let in_export_as =
                    tok.enclosing_delim == Some(DelimKind::ExportBrace) && prev == Some("as");
                let is_obj_key = tok.enclosing_delim == Some(DelimKind::Brace)
                    && matches!(prev, Some("{" | ","))
                    && next == Some(":");
                if prev_is_dot || in_export_as || is_obj_key {
                    None
                } else {
                    Some(mangled.as_str())
                }
            } else {
                None
            }
        };

        if let Some(rep) = replacement {
            out.push_str(&source[cursor..tok.start]);
            out.push_str(rep);
            cursor = tok.end;
        }
    }
    out.push_str(&source[cursor..]);
    out
}

struct ShortNameGen<'a> {
    scope: MangleScope,
    forbidden: &'a HashSet<&'a str>,
    next_index: usize,
}

impl<'a> ShortNameGen<'a> {
    fn new(scope: MangleScope, forbidden: &'a HashSet<&'a str>) -> Self {
        Self {
            scope,
            forbidden,
            next_index: 0,
        }
    }

    fn next_name(&mut self) -> String {
        loop {
            let candidate = match self.scope {
                MangleScope::Module => encode_short_ident(self.next_index),
                MangleScope::InlinePrelude => format!("$_{}", encode_base62(self.next_index)),
            };
            self.next_index += 1;
            if !is_reserved_js_name(&candidate) && !self.forbidden.contains(candidate.as_str()) {
                return candidate;
            }
        }
    }
}

fn encode_short_ident(mut n: usize) -> String {
    const FIRST: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_$";
    const REST: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_$";
    if n < FIRST.len() {
        return (FIRST[n] as char).to_string();
    }
    n -= FIRST.len();
    let mut out = String::new();
    let mut rem = n;
    let first_idx = rem % FIRST.len();
    rem /= FIRST.len();
    out.push(FIRST[first_idx] as char);
    loop {
        out.push(REST[rem % REST.len()] as char);
        rem /= REST.len();
        if rem == 0 {
            break;
        }
        rem -= 1;
    }
    out
}

fn encode_base62(mut n: usize) -> String {
    const DIGITS: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let mut chars = Vec::new();
    loop {
        chars.push(DIGITS[n % DIGITS.len()] as char);
        n /= DIGITS.len();
        if n == 0 {
            break;
        }
    }
    chars.into_iter().rev().collect()
}

fn is_reserved_js_name(word: &str) -> bool {
    matches!(
        word,
        "as" | "async"
            | "await"
            | "break"
            | "case"
            | "catch"
            | "class"
            | "const"
            | "continue"
            | "debugger"
            | "default"
            | "delete"
            | "do"
            | "else"
            | "enum"
            | "eval"
            | "export"
            | "extends"
            | "false"
            | "finally"
            | "for"
            | "from"
            | "function"
            | "get"
            | "if"
            | "implements"
            | "import"
            | "in"
            | "instanceof"
            | "interface"
            | "let"
            | "new"
            | "null"
            | "of"
            | "package"
            | "private"
            | "protected"
            | "public"
            | "return"
            | "set"
            | "static"
            | "super"
            | "switch"
            | "this"
            | "throw"
            | "true"
            | "try"
            | "typeof"
            | "undefined"
            | "var"
            | "void"
            | "while"
            | "with"
            | "yield"
            | "NaN"
            | "Infinity"
            | "arguments"
            | "__rt"
    )
}

fn scan_quoted_end(bytes: &[u8], mut i: usize, quote: u8) -> usize {
    i += 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
        } else if bytes[i] == quote {
            i += 1;
            break;
        } else {
            i += 1;
        }
    }
    i
}

fn scan_regex_end(bytes: &[u8], mut i: usize) -> usize {
    i += 1;
    let mut in_class = false;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
        } else if bytes[i] == b'[' {
            in_class = true;
            i += 1;
        } else if bytes[i] == b']' && in_class {
            in_class = false;
            i += 1;
        } else if bytes[i] == b'/' && !in_class {
            i += 1;
            break;
        } else {
            i += 1;
        }
    }
    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
        i += 1;
    }
    i
}

fn scan_number_end(bytes: &[u8], mut i: usize) -> usize {
    if bytes[i] == b'0'
        && i + 1 < bytes.len()
        && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
    {
        i += 2;
        while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
            i += 1;
        }
    } else {
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
        if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
        }
        if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
            i += 1;
            if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
                i += 1;
            }
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
        }
    }
    if i < bytes.len() && bytes[i] == b'n' {
        i += 1;
    }
    i
}

fn skip_trivia_at(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || b == 0x0c || b == 0x0b {
            i += 1;
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
                i += 1;
            }
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else {
            break;
        }
    }
    i
}

fn scan_template_tail(
    source: &str,
    i: &mut usize,
    brace_depth: &mut usize,
    template_braces: &mut Vec<usize>,
    prev: &mut PrevToken,
) {
    let bytes = source.as_bytes();
    while *i < bytes.len() {
        let b = bytes[*i];
        if b == b'\\' && *i + 1 < bytes.len() {
            *i += 1;
            let ch = source[*i..].chars().next().expect("non-empty");
            *i += ch.len_utf8();
        } else if b == b'`' {
            *i += 1;
            *prev = PrevToken::StringOrRe;
            return;
        } else if b == b'$' && *i + 1 < bytes.len() && bytes[*i + 1] == b'{' {
            *i += 2;
            template_braces.push(*brace_depth);
            *brace_depth += 1;
            *prev = PrevToken::Start;
            return;
        } else {
            let ch = source[*i..].chars().next().expect("non-empty");
            *i += ch.len_utf8();
        }
    }
    *prev = PrevToken::StringOrRe;
}

/// Tokenizes JavaScript source into non-trivia tokens with brace depth and delimiter stack
/// context, accurately skipping comments, strings, regex literals, and static template text
/// while descending into `${ ... }` template interpolations.
fn tokenize_non_trivia(source: &str) -> Vec<LexTok> {
    let bytes = source.as_bytes();
    let mut i = 0usize;
    let mut tokens: Vec<LexTok> = Vec::with_capacity(source.len() / 6);
    let mut prev = PrevToken::Start;
    let mut brace_depth = 0usize;
    let mut template_braces: Vec<usize> = Vec::new();
    let mut delim_stack: Vec<DelimKind> = Vec::new();

    while i < bytes.len() {
        i = skip_trivia_at(bytes, i);
        if i >= bytes.len() {
            break;
        }

        let b = bytes[i];
        let start = i;
        let enclosing_delim = delim_stack.last().copied();
        match b {
            b'\'' | b'"' => {
                i = scan_quoted_end(bytes, i, b);
                tokens.push(LexTok {
                    kind: LexTokKind::Other,
                    start,
                    end: i,
                    brace_depth,
                    enclosing_delim,
                });
                prev = PrevToken::StringOrRe;
            }
            b'`' => {
                i += 1;
                scan_template_tail(
                    source,
                    &mut i,
                    &mut brace_depth,
                    &mut template_braces,
                    &mut prev,
                );
                tokens.push(LexTok {
                    kind: LexTokKind::Other,
                    start,
                    end: i,
                    brace_depth,
                    enclosing_delim,
                });
            }
            b'/' if prev.allows_regex() => {
                i = scan_regex_end(bytes, i);
                tokens.push(LexTok {
                    kind: LexTokKind::Other,
                    start,
                    end: i,
                    brace_depth,
                    enclosing_delim,
                });
                prev = PrevToken::StringOrRe;
            }
            b'0'..=b'9' => {
                i = scan_number_end(bytes, i);
                tokens.push(LexTok {
                    kind: LexTokKind::Other,
                    start,
                    end: i,
                    brace_depth,
                    enclosing_delim,
                });
                prev = PrevToken::IdentOrNum;
            }
            _ if is_js_ident_start(b) => {
                while i < bytes.len() && is_js_ident_continue(bytes[i]) {
                    let ch = source[i..].chars().next().expect("non-empty");
                    i += ch.len_utf8();
                }
                let word = &source[start..i];
                tokens.push(LexTok {
                    kind: LexTokKind::Ident,
                    start,
                    end: i,
                    brace_depth,
                    enclosing_delim,
                });
                prev = if is_regex_preceding_keyword(word) {
                    PrevToken::RegexKeyword
                } else {
                    PrevToken::IdentOrNum
                };
            }
            b'}' => {
                brace_depth = brace_depth.saturating_sub(1);
                if template_braces.last() == Some(&brace_depth) {
                    template_braces.pop();
                    i += 1;
                    tokens.push(LexTok {
                        kind: LexTokKind::Punct,
                        start,
                        end: i,
                        brace_depth,
                        enclosing_delim,
                    });
                    scan_template_tail(
                        source,
                        &mut i,
                        &mut brace_depth,
                        &mut template_braces,
                        &mut prev,
                    );
                } else {
                    if matches!(
                        delim_stack.last(),
                        Some(DelimKind::Brace | DelimKind::ExportBrace)
                    ) {
                        delim_stack.pop();
                    }
                    i += 1;
                    tokens.push(LexTok {
                        kind: LexTokKind::Punct,
                        start,
                        end: i,
                        brace_depth,
                        enclosing_delim,
                    });
                    prev = PrevToken::CloseBrace;
                }
            }
            b'{' => {
                let is_export = tokens.last().is_some_and(|t| {
                    t.kind == LexTokKind::Ident && &source[t.start..t.end] == "export"
                });
                let depth_before = brace_depth;
                brace_depth += 1;
                delim_stack.push(if is_export {
                    DelimKind::ExportBrace
                } else {
                    DelimKind::Brace
                });
                i += 1;
                tokens.push(LexTok {
                    kind: LexTokKind::Punct,
                    start,
                    end: i,
                    brace_depth: depth_before,
                    enclosing_delim,
                });
                prev = PrevToken::Start;
            }
            b'(' => {
                delim_stack.push(DelimKind::Paren);
                i += 1;
                tokens.push(LexTok {
                    kind: LexTokKind::Punct,
                    start,
                    end: i,
                    brace_depth,
                    enclosing_delim,
                });
                prev = PrevToken::Start;
            }
            b')' => {
                if delim_stack.last() == Some(&DelimKind::Paren) {
                    delim_stack.pop();
                }
                i += 1;
                tokens.push(LexTok {
                    kind: LexTokKind::Punct,
                    start,
                    end: i,
                    brace_depth,
                    enclosing_delim,
                });
                prev = PrevToken::CloseDelim;
            }
            b'[' => {
                delim_stack.push(DelimKind::Bracket);
                i += 1;
                tokens.push(LexTok {
                    kind: LexTokKind::Punct,
                    start,
                    end: i,
                    brace_depth,
                    enclosing_delim,
                });
                prev = PrevToken::Start;
            }
            b']' => {
                if delim_stack.last() == Some(&DelimKind::Bracket) {
                    delim_stack.pop();
                }
                i += 1;
                tokens.push(LexTok {
                    kind: LexTokKind::Punct,
                    start,
                    end: i,
                    brace_depth,
                    enclosing_delim,
                });
                prev = PrevToken::CloseDelim;
            }
            b'=' => {
                if i + 2 < bytes.len() && bytes[i + 1] == b'=' && bytes[i + 2] == b'=' {
                    i += 3;
                } else if i + 1 < bytes.len() && matches!(bytes[i + 1], b'=' | b'>') {
                    i += 2;
                } else {
                    i += 1;
                }
                tokens.push(LexTok {
                    kind: LexTokKind::Punct,
                    start,
                    end: i,
                    brace_depth,
                    enclosing_delim,
                });
                prev = PrevToken::Start;
            }
            b'+' | b'-' if i + 1 < bytes.len() && bytes[i + 1] == b => {
                i += 2;
                tokens.push(LexTok {
                    kind: LexTokKind::Punct,
                    start,
                    end: i,
                    brace_depth,
                    enclosing_delim,
                });
                prev = PrevToken::IncDec;
            }
            _ => {
                let ch = source[i..].chars().next().expect("non-empty");
                i += ch.len_utf8();
                tokens.push(LexTok {
                    kind: LexTokKind::Punct,
                    start,
                    end: i,
                    brace_depth,
                    enclosing_delim,
                });
                prev = match b {
                    b'+' => PrevToken::Plus,
                    b'-' => PrevToken::Minus,
                    b'/' => PrevToken::Slash,
                    _ => PrevToken::Start,
                };
            }
        }
    }

    tokens
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum PrevToken {
    Start,
    RegexKeyword,
    IdentOrNum,
    CloseDelim,
    CloseBrace,
    StringOrRe,
    Plus,
    Minus,
    IncDec,
    Slash,
}

impl PrevToken {
    const fn allows_regex(self) -> bool {
        matches!(
            self,
            Self::Start
                | Self::RegexKeyword
                | Self::CloseBrace
                | Self::Plus
                | Self::Minus
                | Self::Slash
        )
    }

    const fn may_end_stmt(self) -> bool {
        matches!(
            self,
            Self::IdentOrNum
                | Self::RegexKeyword
                | Self::CloseDelim
                | Self::CloseBrace
                | Self::StringOrRe
                | Self::IncDec
        )
    }
}

struct JsMinifier<'a> {
    source: &'a str,
    bytes: &'a [u8],
    i: usize,
    out: String,
    prev: PrevToken,
    prev_restricted_nl: bool,
    prev_ended_word: bool,
    prev_ended_digit: bool,
    pending_space: bool,
    pending_newline: bool,
    brace_depth: usize,
    template_braces: Vec<usize>,
}

impl<'a> JsMinifier<'a> {
    fn new(source: &'a str) -> Self {
        Self {
            source,
            bytes: source.as_bytes(),
            i: 0,
            out: String::with_capacity(source.len() / 2),
            prev: PrevToken::Start,
            prev_restricted_nl: false,
            prev_ended_word: false,
            prev_ended_digit: false,
            pending_space: false,
            pending_newline: false,
            brace_depth: 0,
            template_braces: Vec::new(),
        }
    }

    fn finish(mut self) -> String {
        if !self.out.is_empty() && !self.out.ends_with('\n') {
            self.out.push('\n');
        }
        self.out
    }

    fn run(&mut self) {
        while self.i < self.bytes.len() {
            if self.skip_whitespace_and_comments() {
                continue;
            }
            let b = self.bytes[self.i];
            match b {
                b'\'' | b'"' => self.scan_quoted(b),
                b'`' => self.scan_template_start(),
                b'/' if self.prev.allows_regex() => self.scan_regex(),
                b'0'..=b'9' => self.scan_number(),
                _ if is_js_ident_start(b) => self.scan_ident(),
                _ => self.scan_punct(),
            }
        }
    }

    fn skip_whitespace_and_comments(&mut self) -> bool {
        let b = self.bytes[self.i];
        if b == b'\n' || b == b'\r' {
            self.pending_newline = true;
            self.pending_space = true;
            self.i += 1;
            return true;
        }
        if b == b' ' || b == b'\t' || b == 0x0c || b == 0x0b {
            self.pending_space = true;
            self.i += 1;
            return true;
        }
        if b == b'/' && self.i + 1 < self.bytes.len() && self.bytes[self.i + 1] == b'/' {
            self.i += 2;
            while self.i < self.bytes.len()
                && self.bytes[self.i] != b'\n'
                && self.bytes[self.i] != b'\r'
            {
                self.i += 1;
            }
            self.pending_space = true;
            return true;
        }
        if b == b'/' && self.i + 1 < self.bytes.len() && self.bytes[self.i + 1] == b'*' {
            self.i += 2;
            while self.i + 1 < self.bytes.len()
                && !(self.bytes[self.i] == b'*' && self.bytes[self.i + 1] == b'/')
            {
                if self.bytes[self.i] == b'\n' || self.bytes[self.i] == b'\r' {
                    self.pending_newline = true;
                }
                self.i += 1;
            }
            self.i = (self.i + 2).min(self.bytes.len());
            self.pending_space = true;
            return true;
        }
        false
    }

    fn emit_separator(&mut self, next_ch: u8, next_is_word: bool, next_is_regex: bool) {
        if self.out.is_empty() {
            self.pending_space = false;
            self.pending_newline = false;
            return;
        }
        let keep_newline = self.pending_newline
            && (self.prev_restricted_nl
                || (self.prev.may_end_stmt()
                    && !matches!(
                        next_ch,
                        b';' | b',' | b')' | b']' | b'}' | b'.' | b':' | b'?'
                    )));
        if keep_newline {
            self.out.push('\n');
        } else if self.pending_space || self.pending_newline {
            let need_space = (self.prev_ended_word && next_is_word)
                || (self.prev == PrevToken::Plus && next_ch == b'+')
                || (self.prev == PrevToken::Minus && next_ch == b'-')
                || (self.prev == PrevToken::IncDec && matches!(next_ch, b'+' | b'-'))
                || (self.prev == PrevToken::Slash && matches!(next_ch, b'/' | b'*'))
                || (self.prev == PrevToken::RegexKeyword && next_is_regex)
                || (self.prev_ended_digit && next_ch == b'.');
            if need_space {
                self.out.push(' ');
            }
        }
        self.pending_space = false;
        self.pending_newline = false;
    }

    fn set_token(&mut self, prev: PrevToken, restricted_nl: bool, word: bool, digit: bool) {
        self.prev = prev;
        self.prev_restricted_nl = restricted_nl;
        self.prev_ended_word = word;
        self.prev_ended_digit = digit;
    }

    fn scan_quoted(&mut self, quote: u8) {
        self.emit_separator(quote, false, false);
        let start = self.i;
        self.i += 1;
        while self.i < self.bytes.len() {
            let b = self.bytes[self.i];
            if b == b'\\' && self.i + 1 < self.bytes.len() {
                self.i += 2;
            } else if b == quote {
                self.i += 1;
                break;
            } else {
                self.i += 1;
            }
        }
        self.out.push_str(&self.source[start..self.i]);
        self.set_token(PrevToken::StringOrRe, false, false, false);
    }

    fn scan_template_start(&mut self) {
        self.emit_separator(b'`', false, false);
        self.out.push('`');
        self.i += 1;
        self.scan_template_text();
    }

    fn scan_template_text(&mut self) {
        let start = self.i;
        while self.i < self.bytes.len() {
            let b = self.bytes[self.i];
            if b == b'\\' && self.i + 1 < self.bytes.len() {
                self.i += 1;
                let ch = self.source[self.i..].chars().next().expect("non-empty");
                self.i += ch.len_utf8();
            } else if b == b'`' {
                self.i += 1;
                self.out.push_str(&self.source[start..self.i]);
                self.set_token(PrevToken::StringOrRe, false, false, false);
                return;
            } else if b == b'$' && self.i + 1 < self.bytes.len() && self.bytes[self.i + 1] == b'{' {
                self.i += 2;
                self.out.push_str(&self.source[start..self.i]);
                self.template_braces.push(self.brace_depth);
                self.brace_depth += 1;
                self.pending_space = false;
                self.pending_newline = false;
                self.set_token(PrevToken::Start, false, false, false);
                return;
            } else {
                let ch = self.source[self.i..].chars().next().expect("non-empty");
                self.i += ch.len_utf8();
            }
        }
        self.out.push_str(&self.source[start..self.i]);
        self.set_token(PrevToken::StringOrRe, false, false, false);
    }

    fn scan_regex(&mut self) {
        self.emit_separator(b'/', false, true);
        let start = self.i;
        self.i += 1;
        let mut in_class = false;
        while self.i < self.bytes.len() {
            let b = self.bytes[self.i];
            if b == b'\\' && self.i + 1 < self.bytes.len() {
                self.i += 2;
            } else if b == b'[' {
                in_class = true;
                self.i += 1;
            } else if b == b']' && in_class {
                in_class = false;
                self.i += 1;
            } else if b == b'/' && !in_class {
                self.i += 1;
                break;
            } else {
                self.i += 1;
            }
        }
        while self.i < self.bytes.len() && self.bytes[self.i].is_ascii_alphabetic() {
            self.i += 1;
        }
        self.out.push_str(&self.source[start..self.i]);
        self.set_token(PrevToken::StringOrRe, false, false, false);
    }

    fn scan_number(&mut self) {
        self.emit_separator(self.bytes[self.i], true, false);
        let start = self.i;
        if self.bytes[self.i] == b'0'
            && self.i + 1 < self.bytes.len()
            && matches!(
                self.bytes[self.i + 1],
                b'x' | b'X' | b'b' | b'B' | b'o' | b'O'
            )
        {
            self.i += 2;
            while self.i < self.bytes.len()
                && (self.bytes[self.i].is_ascii_hexdigit() || self.bytes[self.i] == b'_')
            {
                self.i += 1;
            }
        } else {
            while self.i < self.bytes.len()
                && (self.bytes[self.i].is_ascii_digit() || self.bytes[self.i] == b'_')
            {
                self.i += 1;
            }
            if self.i + 1 < self.bytes.len()
                && self.bytes[self.i] == b'.'
                && self.bytes[self.i + 1].is_ascii_digit()
            {
                self.i += 1;
                while self.i < self.bytes.len()
                    && (self.bytes[self.i].is_ascii_digit() || self.bytes[self.i] == b'_')
                {
                    self.i += 1;
                }
            }
            if self.i < self.bytes.len() && matches!(self.bytes[self.i], b'e' | b'E') {
                self.i += 1;
                if self.i < self.bytes.len() && matches!(self.bytes[self.i], b'+' | b'-') {
                    self.i += 1;
                }
                while self.i < self.bytes.len()
                    && (self.bytes[self.i].is_ascii_digit() || self.bytes[self.i] == b'_')
                {
                    self.i += 1;
                }
            }
        }
        if self.i < self.bytes.len() && self.bytes[self.i] == b'n' {
            self.i += 1;
        }
        let token = &self.source[start..self.i];
        let ends_digit = token.as_bytes().last().is_some_and(u8::is_ascii_digit);
        self.out.push_str(token);
        self.set_token(PrevToken::IdentOrNum, false, true, ends_digit);
    }

    fn scan_ident(&mut self) {
        self.emit_separator(self.bytes[self.i], true, false);
        let start = self.i;
        while self.i < self.bytes.len() && is_js_ident_continue(self.bytes[self.i]) {
            let ch = self.source[self.i..].chars().next().expect("non-empty");
            self.i += ch.len_utf8();
        }
        let word = &self.source[start..self.i];
        self.out.push_str(word);
        let restricted = matches!(word, "return" | "throw" | "break" | "continue" | "yield");
        let prev = if is_regex_preceding_keyword(word) {
            PrevToken::RegexKeyword
        } else {
            PrevToken::IdentOrNum
        };
        self.set_token(prev, restricted, true, false);
    }

    fn scan_punct(&mut self) {
        let b = self.bytes[self.i];
        if b == b'}' {
            self.brace_depth = self.brace_depth.saturating_sub(1);
            if self.template_braces.last() == Some(&self.brace_depth) {
                self.template_braces.pop();
                self.out.push('}');
                self.i += 1;
                self.pending_space = false;
                self.pending_newline = false;
                self.scan_template_text();
                return;
            }
            self.emit_separator(b'}', false, false);
            self.out.push('}');
            self.i += 1;
            self.set_token(PrevToken::CloseBrace, false, false, false);
            return;
        }
        if b == b'{' {
            self.brace_depth += 1;
        }
        if (b == b'+' || b == b'-') && self.i + 1 < self.bytes.len() && self.bytes[self.i + 1] == b
        {
            self.emit_separator(b, false, false);
            self.out.push(b as char);
            self.out.push(b as char);
            self.i += 2;
            self.set_token(PrevToken::IncDec, false, false, false);
            return;
        }
        if b == b'=' && self.i + 1 < self.bytes.len() && self.bytes[self.i + 1] == b'>' {
            self.emit_separator(b'=', false, false);
            self.out.push_str("=>");
            self.i += 2;
            self.set_token(PrevToken::Start, false, false, false);
            return;
        }
        self.emit_separator(b, false, false);
        let ch = self.source[self.i..].chars().next().expect("non-empty");
        self.out.push(ch);
        self.i += ch.len_utf8();
        let prev = match b {
            b')' | b']' => PrevToken::CloseDelim,
            b'+' => PrevToken::Plus,
            b'-' => PrevToken::Minus,
            b'/' => PrevToken::Slash,
            _ => PrevToken::Start,
        };
        self.set_token(prev, false, false, false);
    }
}

const fn is_js_ident_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || matches!(byte, b'_' | b'$') || byte >= 0x80
}

const fn is_js_ident_continue(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'$') || byte >= 0x80
}

fn is_regex_preceding_keyword(word: &str) -> bool {
    matches!(
        word,
        "return"
            | "throw"
            | "case"
            | "in"
            | "instanceof"
            | "typeof"
            | "void"
            | "delete"
            | "new"
            | "of"
            | "yield"
            | "await"
            | "else"
            | "do"
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    use rcgjs_object::artifact::{Entry, EntryRole, RuntimeRequirement, ARTIFACT_SCHEMA};
    use rcgjs_object::item::FORMAT_VERSION;
    use rcgjs_object::jir::JIR_SCHEMA;

    use super::*;

    fn set(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|s| (*s).to_owned()).collect()
    }

    fn temp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "jsc-link-runtime-emit-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn script_mode_emits_transitive_closure_in_declaration_order() {
        let out = emit_minimal_shim(
            &set(&["js_catch_unwind", "js_panic_error"]),
            RuntimeFormat::Script,
        )
        .expect("emit script");
        assert!(out.starts_with(
            "// The subset of runtime/shim.js this program reaches. Generated; do not edit.\n\
             globalThis.__rt = globalThis.__rt || {};\n"
        ));
        assert!(out.ends_with('\n'));
        // js_catch_unwind transitively pulls is_abort -> _abort_errors; js_panic_error does not
        // pull abort_error (so panics are caught while compiler aborts propagate).
        let pos_abort_errors = out
            .find("globalThis.__rt._abort_errors =")
            .expect("_abort_errors");
        let pos_is_abort = out.find("globalThis.__rt.is_abort =").expect("is_abort");
        let pos_panic = out
            .find("globalThis.__rt.js_panic_error =")
            .expect("js_panic_error");
        let pos_catch = out
            .find("globalThis.__rt.js_catch_unwind =")
            .expect("js_catch_unwind");
        assert!(pos_abort_errors < pos_is_abort);
        assert!(pos_is_abort < pos_panic);
        assert!(pos_panic < pos_catch);
        assert!(!out.contains("globalThis.__rt.abort_error ="));
        assert!(!out.contains("globalThis.__rt.js_abort ="));
    }

    #[test]
    fn esm_module_mode_applies_lexical_transform_and_elisions() {
        let out = emit_minimal_shim(
            &set(&["_put", "tail_slice", "slice_from_parts"]),
            RuntimeFormat::EsmModule,
        )
        .expect("emit esm");
        // No global mutation of __rt.
        assert!(!out.contains("globalThis.__rt."));
        // Dead-feature elisions kick in when triggers (box/retype_rc/_bv_enable/_element_view/_register) are absent.
        assert!(out.contains("const $rt__boxes = null;"), "{out}");
        assert!(out.contains("const $rt__bv = null;"), "{out}");
        assert!(out.contains("const $rt__element_view_of = null;"), "{out}");
        assert!(!out.contains("$rt__flatten_view"), "{out}");
        assert!(out.contains("const $rt__blocks = null;"), "{out}");
        assert!(out.contains("let $rt__blk_get = () => undefined;"), "{out}");
        assert!(
            out.contains(
                "let $rt_tail_slice = (record, key, len) => ({ $b: record[key], $o: 0, $l: len });"
            ),
            "{out}"
        );
        // `_put`'s `_boxes.set` branch was stripped.
        assert!(!out.contains("$rt__boxes.set("), "{out}");
        // Repeated `new Error("rustc_codegen_js: ...)` sites factored into `$rt_err`.
        assert!(
            out.contains("const $rt_err = (m) => new Error(\"rustc_codegen_js: \" + m);"),
            "{out}"
        );
        assert!(out.contains("$rt_err("), "{out}");
        assert!(out.contains("export {\n"), "{out}");
        assert!(out.contains("  $rt_tail_slice as tail_slice,\n"), "{out}");
        assert!(
            out.contains("  $rt_slice_from_parts as slice_from_parts,\n"),
            "{out}"
        );

        // Empty ESM module emits `export {};`.
        let empty =
            emit_minimal_shim(&BTreeSet::new(), RuntimeFormat::EsmModule).expect("empty esm");
        assert!(empty.ends_with("export {};\n"), "{empty}");
    }

    #[test]
    fn esm_module_mode_keeps_features_when_triggers_are_reachable() {
        let out = emit_minimal_shim(
            &set(&[
                "box",
                "_bv_enable",
                "_element_view",
                "_register",
                "retype_rc",
                "_put",
            ]),
            RuntimeFormat::EsmModule,
        )
        .expect("emit full-featured esm");
        assert!(!out.contains("const $rt__boxes = null;"));
        assert!(!out.contains("const $rt__bv = null;"));
        assert!(!out.contains("const $rt__element_view_of = null;"));
        assert!(!out.contains("const $rt__blocks = null;"));
        assert!(!out.contains("let $rt__blk_get = () => undefined;"));
        assert!(out.contains("$rt__boxes.set("));
    }

    #[test]
    fn inline_prelude_binds_only_direct_members_and_empty_is_empty() {
        let empty = emit_minimal_shim(&BTreeSet::new(), RuntimeFormat::InlinePrelude)
            .expect("empty inline");
        assert!(empty.is_empty());

        let out = emit_minimal_shim(
            &set(&["js_catch_unwind", "js_now_ms"]),
            RuntimeFormat::InlinePrelude,
        )
        .expect("inline prelude");
        assert!(out.ends_with('\n'));
        assert!(!out.contains("export "));
        assert!(!out.contains("globalThis.__rt."));
        // Transitive dependencies exist lexically as `$rt_*`...
        assert!(out.contains("let $rt__abort_errors ="), "{out}");
        assert!(out.contains("let $rt_is_abort ="), "{out}");
        assert!(out.contains("$rt_is_abort(e)"), "{out}");
        // ...while `const __rt` binds ONLY the directly requested members.
        let last_line = out.lines().last().expect("const __rt line");
        assert_eq!(
            last_line,
            "const __rt = { js_now_ms: $rt_js_now_ms, js_catch_unwind: $rt_js_catch_unwind };"
        );
    }

    #[test]
    fn rewrite_rt_refs_skips_strings_comments_and_non_boundaries() {
        let input = r#"
const a = "__rt.in_double";
const b = 'globalThis.__rt.in_single';
const c = "escaped \" __rt.still_double \" end";
const d = 'escaped \' globalThis.__rt.still_single \' end';
// __rt.in_line_comment globalThis.__rt.also_line
/* __rt.in_block_comment
   globalThis.__rt.also_block */
const e = foo__rt.nope + obj.__rt.nope2 + obj.globalThis.__rt.nope3;
const f = __rt.yes1(globalThis.__rt.yes2, (__rt.yes3));
"#;
        let rewritten = rewrite_rt_refs(input);
        assert!(rewritten.contains("\"__rt.in_double\""));
        assert!(rewritten.contains("'globalThis.__rt.in_single'"));
        assert!(rewritten.contains("\"escaped \\\" __rt.still_double \\\" end\""));
        assert!(rewritten.contains("'escaped \\' globalThis.__rt.still_single \\' end'"));
        assert!(rewritten.contains("// __rt.in_line_comment globalThis.__rt.also_line"));
        assert!(rewritten.contains("/* __rt.in_block_comment\n   globalThis.__rt.also_block */"));
        assert!(rewritten.contains("foo__rt.nope + obj.__rt.nope2 + obj.globalThis.__rt.nope3"));
        assert!(rewritten.contains("const f = $rt_yes1($rt_yes2, ($rt_yes3));"));
    }

    #[test]
    fn missing_member_reports_clear_error() {
        let err = emit_minimal_shim(
            &set(&["no_such_helper", "js_log_i32"]),
            RuntimeFormat::EsmModule,
        )
        .expect_err("must fail");
        assert!(err.contains("no_such_helper"), "{err}");
    }

    #[test]
    fn emit_full_shim_includes_new_std_helpers() {
        let script = emit_full_shim(false);
        let esm = emit_full_shim(true);
        for helper in [
            "js_eprint_str",
            "js_panic_error",
            "js_throw_error",
            "js_now_ms",
            "js_epoch_ms",
            "js_catch_unwind",
        ] {
            assert!(
                script.contains(&format!("globalThis.__rt.{helper} =")),
                "missing {helper} in script full shim"
            );
            assert!(
                esm.contains(&format!("  $rt_{helper} as {helper},")),
                "missing {helper} export in ESM full shim"
            );
        }
    }

    #[test]
    fn emit_runtime_from_manifest_round_trips_and_verifies() {
        for (module, full) in [(true, false), (false, false), (true, true)] {
            let dir = temp_dir(if module { "esm" } else { "script" });
            let program_name = "prog.js";
            let program_js = if module {
                "import * as __rt from \"./shim.js\";\nexport function main() { __rt.js_catch_unwind(() => __rt.js_panic_error(\"boom\"), 0); }\n"
            } else {
                "function main() { __rt.js_catch_unwind(() => __rt.js_panic_error(\"boom\"), 0); }\n"
            };
            fs::write(dir.join(program_name), program_js.as_bytes()).expect("write program");

            let direct = set(&["js_catch_unwind", "js_panic_error"]);
            let closure = cost::helper_closure(&direct);
            let mut program_artifact = Artifact::new(ArtifactKind::Program, program_js.as_bytes());
            program_artifact.items.insert("export:main".to_owned());
            program_artifact.exports.insert("main".to_owned());
            if module {
                program_artifact
                    .imports
                    .insert("./shim.js".to_owned(), None);
            }
            program_artifact.runtime = Some(RuntimeRequirement {
                module: module.then(|| "./shim.js".to_owned()),
                source_sha256: cost::runtime_source_sha256(),
                direct,
                closure,
                external: BTreeSet::new(),
                artifact: None,
            });

            let manifest = ArtifactManifest {
                schema: ARTIFACT_SCHEMA,
                object_format: FORMAT_VERSION,
                jir_schema: JIR_SCHEMA,
                semantic_policy: "faithful".to_owned(),
                syntax_ceiling: "latest".to_owned(),
                entries: BTreeMap::from([(
                    "program".to_owned(),
                    Entry {
                        role: EntryRole::Main,
                        program: program_name.to_owned(),
                        roots: BTreeMap::from([("main".to_owned(), "export:main".to_owned())]),
                    },
                )]),
                artifacts: BTreeMap::from([(program_name.to_owned(), program_artifact)]),
            };
            let manifest_path = dir.join("prog.js.artifacts.json");
            manifest.write(&manifest_path).expect("write manifest");

            let out_path = dir.join("shim.js");
            emit_runtime_from_manifest(&manifest_path, &out_path, module, full)
                .expect("emit_runtime_from_manifest");

            let reloaded = ArtifactManifest::read(&manifest_path).expect("read updated manifest");
            reloaded.verify(&dir).expect("verify updated manifest");

            let prog = &reloaded.artifacts[program_name];
            let rt = prog.runtime.as_ref().expect("program runtime requirement");
            assert_eq!(rt.artifact.as_deref(), Some("shim.js"));
            if module {
                assert_eq!(
                    prog.imports.get("./shim.js").and_then(Option::as_deref),
                    Some("shim.js")
                );
            }
            let rt_artifact = &reloaded.artifacts["shim.js"];
            assert_eq!(rt_artifact.kind, ArtifactKind::Runtime);
            if module {
                assert!(rt_artifact.exports.contains("js_catch_unwind"));
                assert!(rt_artifact.exports.contains("js_panic_error"));
                assert!(rt_artifact.exports.contains("is_abort"));
                assert!(rt_artifact.exports.contains("_abort_errors"));
                if full {
                    assert!(rt_artifact.exports.contains("js_now_ms"));
                } else {
                    assert!(!rt_artifact.exports.contains("js_now_ms"));
                }
            } else {
                assert!(rt_artifact.exports.is_empty());
            }

            // Mismatched module mode must fail cleanly.
            let mismatch = emit_runtime_from_manifest(&manifest_path, &out_path, !module, false);
            assert!(mismatch.is_err(), "module mode mismatch must fail");

            // Output colliding with the program artifact or escaping the package must fail cleanly.
            let collision =
                emit_runtime_from_manifest(&manifest_path, &dir.join(program_name), module, false);
            assert!(collision
                .expect_err("collision must fail")
                .contains("collides with a compiler artifact"));
            let outside = emit_runtime_from_manifest(
                &manifest_path,
                &dir.parent().expect("temp parent").join("outside-shim.js"),
                module,
                false,
            );
            assert!(outside
                .expect_err("escape must fail")
                .contains("inside the artifact package"));

            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn minify_shim_js_preserves_strings_templates_regexes_and_asi() {
        let src = r#"
// Header comment that should vanish.
const re = /^[1-9]\d*$/;
/* multi-line
   block comment */
function demo(x, y) {
  const s = "a // not a comment /* nope */";
  const t = `nested ${`inner ${x + +y}`} end`;
  return re.test(s) ? x - -y : t.replace(/\//g, "_");
}
const a = 1
const b = 2
export { demo as demo, a as a, b as b, };
"#;
        let min = minify_shim_js(src);
        assert!(!min.contains("Header comment"), "{min}");
        assert!(!min.contains("block comment"), "{min}");
        assert!(min.contains("\"a // not a comment /* nope */\""), "{min}");
        assert!(min.contains("`nested ${`inner ${x+ +y}`} end`"), "{min}");
        assert!(min.contains("/^[1-9]\\d*$/"), "{min}");
        assert!(min.contains(".replace(/\\//g,\"_\")"), "{min}");
        assert!(min.contains("x- -y"), "{min}");
        assert!(min.contains("const a=1\nconst b=2"), "{min}");
        assert!(
            min.contains("export{demo as demo,a as a,b as b,};"),
            "{min}"
        );
    }

    #[test]
    fn minified_full_shim_parses_and_exports_match_unminified_in_node() {
        let dir = temp_dir("minified-full");
        let full_esm = emit_full_shim_from(cost::shim(), true, false);
        let min_esm = emit_full_shim_from(cost::shim(), true, true);
        let min_script = emit_full_shim_from(cost::shim(), false, true);

        assert!(
            min_esm.source.len() * 100 < full_esm.source.len() * 62,
            "expected minified+mangled ESM shim to shrink by >38%: raw={} min={}",
            full_esm.source.len(),
            min_esm.source.len()
        );
        assert!(
            !min_esm.source.contains("$rt__element_view_of"),
            "internal $rt_* identifiers should be mangled in release ESM shim"
        );
        assert!(
            !min_esm.source.contains("_bstr_sub_propagate"),
            "internal _* top-level helper names should be mangled in release ESM shim"
        );
        assert_eq!(min_esm.names, full_esm.names);

        let full_path = dir.join("full.mjs");
        let min_path = dir.join("min.mjs");
        let script_path = dir.join("min.js");
        fs::write(&full_path, &full_esm.source).expect("write full.mjs");
        fs::write(&min_path, &min_esm.source).expect("write min.mjs");
        fs::write(&script_path, &min_script.source).expect("write min.js");

        let check = format!(
            "import * as full from {full:?};\n\
             import * as min from {min:?};\n\
             const fk = Object.keys(full).sort();\n\
             const mk = Object.keys(min).sort();\n\
             if (JSON.stringify(fk) !== JSON.stringify(mk)) throw new Error('export mismatch');\n\
             let caught = null;\n\
             try {{ min.js_panic_error('boom'); }} catch (e) {{ caught = e; }}\n\
             if (!caught || !String(caught.message).includes('boom')) throw new Error('panic helper failed');\n",
            full = format!("file://{}", full_path.display()),
            min = format!("file://{}", min_path.display()),
        );
        let check_path = dir.join("check.mjs");
        fs::write(&check_path, check).expect("write check.mjs");

        let status = std::process::Command::new("node")
            .arg(&check_path)
            .status()
            .expect("spawn node for ESM shim check");
        assert!(
            status.success(),
            "minified ESM shim failed node import check"
        );

        let script_status = std::process::Command::new("node")
            .arg("--check")
            .arg(&script_path)
            .status()
            .expect("spawn node --check for script shim");
        assert!(
            script_status.success(),
            "minified script shim failed node --check"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn emit_runtime_from_manifest_minified_round_trips_and_verifies() {
        let dir = temp_dir("manifest-min");
        let program_name = "prog.mjs";
        let program_js = "import * as __rt from \"./shim.mjs\";\nexport function main() { return __rt.bstr_bytes(\"hi\"); }\n";
        fs::write(dir.join(program_name), program_js.as_bytes()).expect("write prog.mjs");

        let direct = set(&["bstr_bytes"]);
        let closure = cost::helper_closure(&direct);
        let mut program_artifact = Artifact::new(ArtifactKind::Program, program_js.as_bytes());
        program_artifact.items.insert("export:main".to_owned());
        program_artifact.exports.insert("main".to_owned());
        program_artifact
            .imports
            .insert("./shim.mjs".to_owned(), None);
        program_artifact.runtime = Some(RuntimeRequirement {
            module: Some("./shim.mjs".to_owned()),
            source_sha256: cost::runtime_source_sha256(),
            direct,
            closure,
            external: BTreeSet::new(),
            artifact: None,
        });
        let manifest = ArtifactManifest {
            schema: ARTIFACT_SCHEMA,
            object_format: FORMAT_VERSION,
            jir_schema: JIR_SCHEMA,
            semantic_policy: "faithful".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries: BTreeMap::from([(
                "program".to_owned(),
                Entry {
                    role: EntryRole::Main,
                    program: program_name.to_owned(),
                    roots: BTreeMap::from([("main".to_owned(), "export:main".to_owned())]),
                },
            )]),
            artifacts: BTreeMap::from([(program_name.to_owned(), program_artifact)]),
        };
        let manifest_path = dir.join("prog.mjs.artifacts.json");
        manifest.write(&manifest_path).expect("write manifest");

        let out_path = dir.join("shim.mjs");
        emit_runtime_from_manifest_with_options(
            &manifest_path,
            &out_path,
            EmitRuntimeOptions {
                module: true,
                full: false,
                minify: true,
            },
        )
        .expect("emit minified runtime from manifest");

        let minified_text = fs::read_to_string(&out_path).expect("read shim.mjs");
        let unminified_text =
            emit_minimal_shim(&set(&["bstr_bytes"]), RuntimeFormat::EsmModule).unwrap();
        assert!(
            minified_text.len() < unminified_text.len(),
            "expected minified manifest shim to be smaller than unminified"
        );
        assert!(!minified_text.contains("// The subset of runtime/shim.js"));

        let reloaded = ArtifactManifest::read(&manifest_path).expect("read manifest");
        reloaded
            .verify(&dir)
            .expect("verify manifest with minified shim");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mangled_inline_prelude_and_esm_helpers_execute_in_node() {
        let dir = temp_dir("mangled-exec");
        let direct = set(&[
            "alloc",
            "dealloc",
            "bstr_in",
            "bstr_out",
            "bstr_bytes",
            "box",
        ]);
        let inline = emit_minimal_shim_with_minify(&direct, RuntimeFormat::InlinePrelude, true)
            .expect("emit minified inline prelude");
        assert!(
            !inline.contains("$rt_alloc"),
            "expected InlinePrelude internal $rt_* bindings to be mangled: {inline}"
        );
        assert!(
            inline.contains("const __rt={"),
            "expected InlinePrelude __rt binding object: {inline}"
        );

        let check_inline = format!(
            "{inline}\n\
             const bs = __rt.bstr_in('héllo mires 🌍');\n\
             const roundtrip = __rt.bstr_out(bs);\n\
             if (roundtrip !== 'héllo mires 🌍') throw new Error('bstr roundtrip failed: ' + roundtrip);\n\
             const bytes = __rt.bstr_bytes(bs);\n\
             if (bytes.$l !== 17) throw new Error('bstr_bytes len failed: ' + bytes.$l);\n\
             const ptr = __rt.alloc(16, 4);\n\
             __rt.dealloc(ptr, 16, 4);\n\
             const obj = {{ x: 42 }};\n\
             const b = __rt.box(obj);\n\
             if (b.$b[b.$o] !== obj) throw new Error('box failed');\n"
        );
        let inline_path = dir.join("inline.mjs");
        fs::write(&inline_path, check_inline).expect("write inline.mjs");

        let status = std::process::Command::new("node")
            .arg(&inline_path)
            .status()
            .expect("spawn node for inline prelude check");
        assert!(status.success(), "mangled inline prelude failed in node");

        let _ = fs::remove_dir_all(&dir);
    }
}
