//! Runtime shim rendering (Script / ESM / Inline prelude), manifest verification, and emission
//! orchestration.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use mires_jsast::artifact::{
    Artifact, ArtifactKind, ArtifactManifest, ArtifactPath, ValidatedManifest, VerifiedManifest,
};
use mires_object::jslex::{self, TokenKind};

use crate::rt_helper::ShimHelper;
use crate::runtime_shim::{self, ShimIndex};

use super::elide::{
    collect_dead_false_flags, is_assign_or_update_punct, prepare_member_stmt,
    prune_elided_branches, reachable_after_pruning, rewrite_false_flag_decls_to_const,
    rewrite_top_level_let_to_var, ElisionPlan,
};
use super::mangle::{
    find_matching_delim, mangle_shim_js, mangle_shim_js_with_options, minify_shim_js,
    scan_non_trivia_tokens, DelimDepth, MangleScope,
};
use super::{
    DirectInlinePrelude, EmitRuntimeOptions, LexicalFormat, RuntimeBundleOptions, RuntimeEmitError,
    RuntimeFormat, RuntimeKnob, ShimMode, DEVTOOLS_FORMATTERS_MEMBER,
};

#[derive(Debug)]
pub(super) struct EmittedShim {
    pub(super) names: Vec<String>,
    pub(super) source: String,
}

pub(super) fn try_emit_runtime_from_manifest(
    manifest_path: &Path,
    out_path: &Path,
    options: EmitRuntimeOptions,
) -> Result<(), RuntimeEmitError> {
    let EmitRuntimeOptions {
        module,
        full,
        minify,
    } = options;
    let manifest_dir = manifest_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let verified = VerifiedManifest::read_and_verify(manifest_path, manifest_dir)
        .map_err(|err| RuntimeEmitError::Manifest(err.to_string()))?;
    let directory = verified.directory().to_path_buf();

    let (output_identity, provider_name) =
        resolve_provider_output(&directory, out_path, verified.manifest())?;

    let mut resources = BTreeSet::new();
    for entry_name in verified.manifest().entries.keys() {
        let reachable = verified
            .reachable(entry_name)
            .map_err(|err| RuntimeEmitError::Manifest(err.to_string()))?;
        resources.extend(reachable.into_iter().map(ArtifactPath::into_string));
    }
    let mut manifest = verified.into_inner();
    // Include every `ArtifactKind::Program` artifact present in the manifest (for example, the
    // unsplit entry module alongside attribute-discovered chunks when `split == true`) so the
    // emitted shared runtime shim satisfies every program artifact in the package.
    for (name, artifact) in &manifest.artifacts {
        if artifact.kind == ArtifactKind::Program {
            resources.insert(name.clone());
        }
    }

    let index = runtime_shim::shim();
    let canonical_sha256 = runtime_shim::runtime_source_sha256();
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
        fs::create_dir_all(parent).map_err(|err| {
            RuntimeEmitError::io(format!("error creating `{}`", parent.display()), err)
        })?;
    }
    fs::write(out_path, emitted.source.as_bytes()).map_err(|err| {
        RuntimeEmitError::io(format!("error writing `{}`", out_path.display()), err)
    })?;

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

    ValidatedManifest::validate(manifest)
        .and_then(|validated| validated.write(manifest_path))
        .map_err(|err| {
            RuntimeEmitError::Manifest(format!(
                "error writing `{}`: {err}",
                manifest_path.display()
            ))
        })?;
    VerifiedManifest::read_and_verify(manifest_path, manifest_dir)
        .map_err(|err| RuntimeEmitError::VerificationFailed(err.to_string()))?;
    Ok(())
}

fn resolve_provider_output(
    directory: &Path,
    out_path: &Path,
    manifest: &ArtifactManifest,
) -> Result<(PathBuf, String), RuntimeEmitError> {
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|err| {
            RuntimeEmitError::io(format!("error creating `{}`", parent.display()), err)
        })?;
    }
    let output_identity = if out_path.exists() {
        fs::canonicalize(out_path).map_err(|err| RuntimeEmitError::io("", err))?
    } else {
        let out_parent = out_path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = out_path
            .file_name()
            .ok_or(RuntimeEmitError::InvalidOutputPath(
                "runtime output must name a file",
            ))?;
        fs::canonicalize(out_parent)
            .map_err(|err| RuntimeEmitError::io("", err))?
            .join(file_name)
    };

    let rel = output_identity.strip_prefix(directory).map_err(|_| {
        RuntimeEmitError::InvalidOutputPath("runtime output must be inside the artifact package")
    })?;
    let mut parts = Vec::new();
    for component in rel.components() {
        match component {
            Component::Normal(part) => {
                let text = part.to_str().ok_or(RuntimeEmitError::InvalidOutputPath(
                    "runtime output path must be valid UTF-8",
                ))?;
                if text.is_empty() || text.contains('\\') {
                    return Err(RuntimeEmitError::InvalidOutputPath(
                        "runtime output must be inside the artifact package",
                    ));
                }
                parts.push(text);
            }
            _ => {
                return Err(RuntimeEmitError::InvalidOutputPath(
                    "runtime output must be inside the artifact package",
                ));
            }
        }
    }
    if parts.is_empty() {
        return Err(RuntimeEmitError::InvalidOutputPath(
            "runtime output must be inside the artifact package",
        ));
    }
    let provider_name = parts.join("/");

    if manifest
        .artifacts
        .get(&provider_name)
        .is_some_and(|existing| existing.kind != ArtifactKind::Runtime)
    {
        return Err(RuntimeEmitError::OutputCollision);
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
) -> Result<(BTreeSet<String>, Vec<String>), RuntimeEmitError> {
    let mut direct = BTreeSet::new();
    let mut requirements = Vec::new();

    for name in resources {
        let Some(artifact) = manifest.artifacts.get(name) else {
            continue;
        };
        if artifact.kind != ArtifactKind::Program {
            continue;
        }
        let program_text = fs::read_to_string(directory.join(name)).map_err(|err| {
            RuntimeEmitError::io(format!("{name}: error reading program artifact"), err)
        })?;
        let observed = runtime_shim::runtime_members(&program_text);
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
            return Err(RuntimeEmitError::MembersDisagree {
                artifact: name.clone(),
            });
        }
        let Some(runtime) = &artifact.runtime else {
            continue;
        };
        if runtime.source_sha256 != canonical_sha256 {
            return Err(RuntimeEmitError::SourceHashMismatch);
        }
        if module != runtime.module.is_some() {
            return Err(RuntimeEmitError::ModuleModeMismatch {
                artifact: name.clone(),
            });
        }
        if module && !runtime.external.is_empty() {
            return Err(RuntimeEmitError::ExternalInModuleMode {
                artifact: name.clone(),
                members: runtime.external.iter().cloned().collect(),
            });
        }
        if runtime
            .external
            .iter()
            .any(|member| index.members.contains_key(member))
        {
            return Err(RuntimeEmitError::CanonicalDeclaredExternal {
                artifact: name.clone(),
            });
        }
        if let Some(mod_spec) = &runtime.module {
            if !mod_spec.starts_with("./")
                || lexical_join(directory, Path::new(mod_spec)) != output_identity
            {
                return Err(RuntimeEmitError::OutputDoesNotSupplyModule {
                    artifact: name.clone(),
                    specifier: mod_spec.clone(),
                });
            }
        }
        let closed = index
            .try_closure(&runtime.direct)
            .map_err(RuntimeEmitError::MissingMembers)?;
        if closed != runtime.closure {
            return Err(RuntimeEmitError::ClosureMismatch {
                artifact: name.clone(),
            });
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

type MinimalShimSubset = (Vec<String>, BTreeSet<String>, BTreeMap<String, String>);

fn resolve_minimal_subset(
    index: &ShimIndex,
    direct: &BTreeSet<String>,
    prune_dead_branches: bool,
    options: RuntimeBundleOptions,
) -> Result<MinimalShimSubset, RuntimeEmitError> {
    let mut needed = index
        .try_closure(direct)
        .map_err(RuntimeEmitError::MissingMembers)?;

    let mut pruned_stmts: BTreeMap<String, String> = BTreeMap::new();
    if prune_dead_branches {
        let mut all_false_flags: BTreeSet<String> = BTreeSet::new();
        for _ in 0..6 {
            let plan = ElisionPlan::from_needed(direct, &needed, options);
            let candidates = index.false_init_let_candidates(needed.iter().map(String::as_str));
            let round_false_flags = collect_dead_false_flags(
                candidates,
                needed.iter().map(|name| {
                    pruned_stmts
                        .get(name)
                        .unwrap_or(&index.members[name])
                        .as_str()
                }),
            );
            all_false_flags.extend(round_false_flags);
            let mut next_pruned: BTreeMap<String, String> = BTreeMap::new();
            for name in &needed {
                let raw = prepare_member_stmt(index, name, &plan, &all_false_flags, true);
                next_pruned.insert(name.clone(), raw);
            }
            let changed = next_pruned != pruned_stmts;
            pruned_stmts = next_pruned;
            let reachable = reachable_after_pruning(index, direct, &pruned_stmts);
            if reachable.len() >= needed.len() && !changed {
                break;
            }
            needed = reachable;
        }
    }

    let names: Vec<String> = index
        .order
        .iter()
        .filter(|name| needed.contains(*name))
        .cloned()
        .collect();
    Ok((names, needed, pruned_stmts))
}

pub(super) fn emit_minimal_shim_from(
    index: &ShimIndex,
    direct: &BTreeSet<String>,
    format: RuntimeFormat,
    minify: bool,
) -> Result<EmittedShim, RuntimeEmitError> {
    emit_minimal_shim_from_with_options(
        index,
        direct,
        format,
        RuntimeBundleOptions {
            minify,
            ..Default::default()
        },
    )
}

fn effective_direct_members<'a>(
    index: &ShimIndex,
    direct: &'a BTreeSet<String>,
    options: RuntimeBundleOptions,
) -> Cow<'a, BTreeSet<String>> {
    if options.include_devtools_formatters
        && index.members.contains_key(DEVTOOLS_FORMATTERS_MEMBER)
        && !direct.contains(DEVTOOLS_FORMATTERS_MEMBER)
    {
        let mut extended = direct.clone();
        extended.insert(DEVTOOLS_FORMATTERS_MEMBER.to_owned());
        Cow::Owned(extended)
    } else {
        Cow::Borrowed(direct)
    }
}

pub(super) fn emit_minimal_shim_from_with_options(
    index: &ShimIndex,
    direct: &BTreeSet<String>,
    format: RuntimeFormat,
    options: RuntimeBundleOptions,
) -> Result<EmittedShim, RuntimeEmitError> {
    let effective_direct = effective_direct_members(index, direct, options);
    if format == RuntimeFormat::InlinePrelude && effective_direct.is_empty() {
        return Ok(EmittedShim {
            names: Vec::new(),
            source: String::new(),
        });
    }

    let mode = ShimMode::from(format);
    let prune_dead_branches = options.minify && matches!(mode, ShimMode::Lexical(_));
    let (names, needed, pruned_stmts) =
        resolve_minimal_subset(index, &effective_direct, prune_dead_branches, options)?;
    let raw_source = render_shim(
        index,
        &names,
        &needed,
        if format == RuntimeFormat::SharedModule {
            direct
        } else {
            &effective_direct
        },
        mode,
        if prune_dead_branches {
            Some(&pruned_stmts)
        } else {
            None
        },
        options,
    );
    let source = finalize_shim(raw_source, mode, options.minify);
    Ok(EmittedShim { names, source })
}

fn finalize_shim(raw_source: String, mode: ShimMode, minify: bool) -> String {
    if !minify {
        return raw_source;
    }
    let mangled = match mode {
        ShimMode::Script => raw_source,
        ShimMode::Lexical(LexicalFormat::EsmModule | LexicalFormat::SharedModule) => {
            mangle_shim_js(&raw_source, MangleScope::Module)
        }
        ShimMode::Lexical(LexicalFormat::InlineNamespace | LexicalFormat::InlineDirect) => {
            mangle_shim_js(&raw_source, MangleScope::InlinePrelude)
        }
    };
    minify_shim_js(&mangled)
}

pub(super) fn emit_inline_direct_prelude_from_with_options(
    index: &ShimIndex,
    direct: &BTreeSet<String>,
    forbidden_idents: &BTreeSet<String>,
    options: RuntimeBundleOptions,
) -> Result<DirectInlinePrelude, RuntimeEmitError> {
    let effective_direct = effective_direct_members(index, direct, options);
    if effective_direct.is_empty() {
        return Ok(DirectInlinePrelude {
            source: String::new(),
            member_idents: BTreeMap::new(),
        });
    }

    let (names, needed, pruned_stmts) =
        resolve_minimal_subset(index, &effective_direct, true, options)?;
    let raw_source = render_lexical_shim(
        index,
        &names,
        &needed,
        &effective_direct,
        LexicalFormat::InlineDirect,
        Some(&pruned_stmts),
        options,
    );
    let mangled = mangle_shim_js_with_options(
        &raw_source,
        MangleScope::InlinePrelude,
        Some(forbidden_idents),
        Some(&effective_direct),
    );
    let mut member_idents = BTreeMap::new();
    for name in direct {
        let rt_ident = format!("$rt_{name}");
        let final_ident = mangled.renames.get(&rt_ident).cloned().unwrap_or(rt_ident);
        member_idents.insert(name.clone(), final_ident);
    }
    let source = minify_shim_js(&mangled.source);
    Ok(DirectInlinePrelude {
        source,
        member_idents,
    })
}

pub(super) fn emit_full_shim_from(index: &ShimIndex, module: bool, minify: bool) -> EmittedShim {
    emit_full_shim_from_with_options(
        index,
        module,
        RuntimeBundleOptions {
            minify,
            ..Default::default()
        },
    )
}

pub(super) fn emit_full_shim_from_with_options(
    index: &ShimIndex,
    module: bool,
    options: RuntimeBundleOptions,
) -> EmittedShim {
    let names = index.order.clone();
    let needed: BTreeSet<String> = names.iter().cloned().collect();
    let mode = if module {
        ShimMode::Lexical(LexicalFormat::EsmModule)
    } else {
        ShimMode::Script
    };
    let raw_source = render_shim(index, &names, &needed, &needed, mode, None, options);
    let source = finalize_shim(raw_source, mode, options.minify);
    EmittedShim { names, source }
}

enum PreparedMember {
    Direct(String),
    Assignment { name: String, rhs: String },
    Verbatim(String),
}

fn render_shim(
    index: &ShimIndex,
    names: &[String],
    needed: &BTreeSet<String>,
    direct: &BTreeSet<String>,
    mode: ShimMode,
    pruned_stmts: Option<&BTreeMap<String, String>>,
    options: RuntimeBundleOptions,
) -> String {
    match mode {
        ShimMode::Script => render_script_shim(index, names, needed, direct, options),
        ShimMode::Lexical(format) => {
            render_lexical_shim(index, names, needed, direct, format, pruned_stmts, options)
        }
    }
}

fn render_script_shim(
    index: &ShimIndex,
    names: &[String],
    needed: &BTreeSet<String>,
    direct: &BTreeSet<String>,
    options: RuntimeBundleOptions,
) -> String {
    let plan = ElisionPlan::from_needed(direct, needed, options);
    let mut lines = Vec::with_capacity(names.len() + 3);
    lines.push("// The subset of runtime/shim.js this program reaches. Generated; do not edit.");
    lines.push("globalThis.__rt = globalThis.__rt || {};");
    for name in names {
        match RuntimeKnob::from_name(name) {
            Some(RuntimeKnob::FastSym) if plan.knob_value(RuntimeKnob::FastSym) => {
                lines.push("globalThis.__rt._fast_sym = true;");
            }
            Some(RuntimeKnob::BoxChildProxyGuard)
                if !plan.knob_value(RuntimeKnob::BoxChildProxyGuard) =>
            {
                lines.push("globalThis.__rt._box_child_proxy_guard = false;");
            }
            Some(RuntimeKnob::HasW) if !plan.knob_value(RuntimeKnob::HasW) => {
                lines.push("globalThis.__rt._has_w = false;");
            }
            Some(RuntimeKnob::WbHasAgg) if !plan.knob_value(RuntimeKnob::WbHasAgg) => {
                lines.push("globalThis.__rt._wb_has_agg = false;");
            }
            Some(RuntimeKnob::WaHasIndirect) if !plan.knob_value(RuntimeKnob::WaHasIndirect) => {
                lines.push("globalThis.__rt._wa_has_indirect = false;");
            }
            _ if ShimHelper::from_name(name) == Some(ShimHelper::UnwindPanic)
                && plan.is_null_replaced(ShimHelper::UnwindPanic) =>
            {
                lines.push("globalThis.__rt._unwind_panic = null;");
            }
            _ => {
                lines.push(index.members[name].as_str());
            }
        }
    }
    lines.push("");
    lines.join("\n")
}

fn render_lexical_shim(
    index: &ShimIndex,
    names: &[String],
    needed: &BTreeSet<String>,
    direct: &BTreeSet<String>,
    format: LexicalFormat,
    pruned_stmts: Option<&BTreeMap<String, String>>,
    options: RuntimeBundleOptions,
) -> String {
    let plan = ElisionPlan::from_needed(direct, needed, options);
    let empty_false_flags = BTreeSet::new();
    let mut prepared = Vec::with_capacity(names.len());
    for name in names {
        let entry = if let Some(elided) = plan.replacement(name) {
            PreparedMember::Direct(elided.to_lexical_stmt(name))
        } else {
            let stmt = if let Some(map) = pruned_stmts {
                map.get(name).cloned().unwrap_or_else(|| {
                    prepare_member_stmt(index, name, &plan, &empty_false_flags, true)
                })
            } else {
                prepare_member_stmt(index, name, &plan, &empty_false_flags, false)
            };
            if let Some((decl_name, rhs)) = split_leading_assignment(&stmt) {
                PreparedMember::Assignment {
                    name: decl_name.to_owned(),
                    rhs: rewrite_rt_refs(rhs),
                }
            } else {
                PreparedMember::Verbatim(rewrite_rt_refs(&stmt))
            }
        };
        prepared.push(entry);
    }

    let mut reassigned: BTreeSet<String> = BTreeSet::new();
    for entry in &prepared {
        match entry {
            PreparedMember::Direct(src) | PreparedMember::Verbatim(src) => {
                collect_reassigned_rt_bindings(src, &mut reassigned);
            }
            PreparedMember::Assignment { rhs, .. } => {
                collect_reassigned_rt_bindings(rhs, &mut reassigned);
            }
        }
    }

    let mut statements = Vec::with_capacity(prepared.len());
    for entry in prepared {
        let rendered = match entry {
            PreparedMember::Direct(src) | PreparedMember::Verbatim(src) => src,
            PreparedMember::Assignment { name, rhs } => {
                if reassigned.contains(&name) {
                    format!("var $rt_{name} ={rhs}")
                } else if let Some(func_decl) = try_arrow_to_function(&name, &rhs) {
                    func_decl
                } else {
                    format!("const $rt_{name} ={rhs}")
                }
            }
        };
        statements.push(rendered);
    }

    let raw_body = statements.join("\n");
    let folded_body = if pruned_stmts.is_none() {
        let candidates = index.false_init_let_candidates(names.iter().map(String::as_str));
        let false_flags = collect_dead_false_flags(candidates, std::iter::once(raw_body.as_str()));
        if false_flags.is_empty() {
            raw_body
        } else {
            let empty_nulls = BTreeSet::new();
            let pruned = prune_elided_branches(&raw_body, &empty_nulls, &false_flags);
            rewrite_false_flag_decls_to_const(&pruned, &false_flags)
        }
    } else {
        raw_body
    };
    let var_body = rewrite_top_level_let_to_var(&folded_body);
    let (body, has_err_helper) = dedup_err_prefix(&var_body);

    let mut output = Vec::new();
    if matches!(
        format,
        LexicalFormat::EsmModule | LexicalFormat::SharedModule
    ) {
        output.push(
            "// The subset of runtime/shim.js this program reaches. Generated; do not edit."
                .to_owned(),
        );
    }
    if has_err_helper {
        output.push("function $rt_err(m) { return new Error(\"mires: \" + m); }".to_owned());
    }
    if !body.is_empty() {
        output.push(body);
    }

    match format {
        LexicalFormat::EsmModule | LexicalFormat::SharedModule => {
            if names.is_empty() {
                output.push("export {};".to_owned());
            } else {
                let exports: Vec<String> = names
                    .iter()
                    .filter(|name| format == LexicalFormat::EsmModule || direct.contains(*name))
                    .map(|name| format!("  $rt_{name} as {name},"))
                    .collect();
                output.push(format!("export {{\n{}\n}};", exports.join("\n")));
            }
            output.push(String::new());
        }
        LexicalFormat::InlineNamespace => {
            let bindings: Vec<String> = names
                .iter()
                .filter(|name| direct.contains(*name))
                .map(|name| {
                    if reassigned.contains(name) {
                        format!("get {name}() {{ return $rt_{name}; }}")
                    } else {
                        format!("{name}: $rt_{name}")
                    }
                })
                .collect();
            output.push(format!("const __rt = {{ {} }};", bindings.join(", ")));
            output.push(String::new());
        }
        LexicalFormat::InlineDirect => {
            output.push(String::new());
        }
    }

    output.join("\n")
}

/// Splits a leading `globalThis.__rt.<ident>\s*=<rhs>` into `(<ident>, <rhs>)`.
fn split_leading_assignment(stmt: &str) -> Option<(&str, &str)> {
    let rest = stmt.strip_prefix("globalThis.__rt.")?;
    let id_len = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
        .unwrap_or(rest.len());
    let name = &rest[..id_len];
    if !jslex::is_ascii_ident(name) {
        return None;
    }
    let rhs = rest[id_len..]
        .trim_start_matches(|c: char| c.is_ascii_whitespace())
        .strip_prefix('=')?;
    Some((name, rhs))
}

/// Records every `<name>` whose `$rt_<name>` binding is reassigned or updated (`=`, compound
/// assignment, prefix/postfix `++`/`--`) anywhere in `source`.
pub(super) fn collect_reassigned_rt_bindings(source: &str, reassigned: &mut BTreeSet<String>) {
    if !source.contains("$rt_") {
        return;
    }
    let tokens = scan_non_trivia_tokens(source);
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.kind != TokenKind::Ident {
            continue;
        }
        let Some(member) = tok.text(source).strip_prefix("$rt_") else {
            continue;
        };
        if member.is_empty() {
            continue;
        }
        let prev = idx.checked_sub(1).map(|i| tokens[i]);
        if prev.is_some_and(|p| {
            (p.kind == TokenKind::Punct && matches!(p.text(source), "." | "?."))
                || (p.kind == TokenKind::Ident
                    && matches!(p.text(source), "let" | "const" | "var" | "function"))
        }) {
            continue;
        }
        let prev_is_update = prev
            .is_some_and(|p| p.kind == TokenKind::Punct && matches!(p.text(source), "++" | "--"));
        let next_is_assign = tokens.get(idx + 1).is_some_and(|n| {
            n.kind == TokenKind::Punct && is_assign_or_update_punct(n.text(source))
        });
        if prev_is_update || next_is_assign {
            reassigned.insert(member.to_owned());
        }
    }
}

/// Converts a top-level arrow function RHS (`(params) => { ... }`, `param => { ... }`,
/// `(params) => expr`, or `param => expr`) into a hoisted `function $rt_<name>(<params>) { ... }`
/// declaration, preserving any trailing helper statements in the same member group.
///
/// Returns `None` if the RHS is not a plain top-level arrow function (e.g. an IIFE, `async` arrow,
/// or value expression) or if the arrow references `this`, `arguments`, `super`, or `new.target`.
pub(super) fn try_arrow_to_function(name: &str, rhs: &str) -> Option<String> {
    let tokens = scan_non_trivia_tokens(rhs);
    if tokens.len() < 3 {
        return None;
    }

    let (params, arrow_idx) = if tokens[0].kind == TokenKind::Punct && tokens[0].text(rhs) == "(" {
        let close_paren = find_matching_delim(rhs, &tokens, 0, "(", ")")?;
        let arrow = close_paren + 1;
        if arrow + 1 >= tokens.len()
            || tokens[arrow].kind != TokenKind::Punct
            || tokens[arrow].text(rhs) != "=>"
        {
            return None;
        }
        (
            rhs[tokens[0].start..tokens[close_paren].end].to_owned(),
            arrow,
        )
    } else if tokens[0].kind == TokenKind::Ident
        && tokens[1].kind == TokenKind::Punct
        && tokens[1].text(rhs) == "=>"
    {
        (format!("({})", tokens[0].text(rhs)), 1)
    } else {
        return None;
    };

    let body_start = arrow_idx + 1;
    if tokens[body_start].kind == TokenKind::Punct && tokens[body_start].text(rhs) == "{" {
        let close_brace = find_matching_delim(rhs, &tokens, body_start, "{", "}")?;
        let trailing = if close_brace + 1 == tokens.len() {
            &rhs[tokens[close_brace].end..]
        } else if tokens[close_brace + 1].kind == TokenKind::Punct
            && tokens[close_brace + 1].text(rhs) == ";"
        {
            &rhs[tokens[close_brace + 1].end..]
        } else {
            return None;
        };
        if contains_lexical_arrow_only_ident(rhs, &tokens[..=close_brace]) {
            return None;
        }
        let body = &rhs[tokens[body_start].start..tokens[close_brace].end];
        return Some(format!("function $rt_{name}{params} {body}{trailing}"));
    }

    let mut depth = DelimDepth::default();
    let mut semi_idx = None;
    for (idx, tok) in tokens.iter().enumerate().skip(body_start) {
        let text = tok.text(rhs);
        if depth.is_zero() {
            if tok.kind == TokenKind::Punct {
                match text {
                    ";" => {
                        semi_idx = Some(idx);
                        break;
                    }
                    "," => return None,
                    _ => {}
                }
            } else if tok.kind == TokenKind::Ident {
                let prev_is_dot = idx > body_start
                    && tokens[idx - 1].kind == TokenKind::Punct
                    && matches!(tokens[idx - 1].text(rhs), "." | "?.");
                if !prev_is_dot
                    && matches!(
                        text,
                        "const"
                            | "let"
                            | "var"
                            | "function"
                            | "class"
                            | "do"
                            | "with"
                            | "debugger"
                            | "if"
                            | "for"
                            | "while"
                            | "switch"
                            | "try"
                            | "return"
                            | "throw"
                    )
                {
                    return None;
                }
            }
        }
        if !depth.try_step(tok.kind, text) {
            return None;
        }
    }
    if !depth.is_zero() {
        return None;
    }

    let (expr_end_idx, trailing) = match semi_idx {
        Some(semi) if semi > body_start => (semi - 1, &rhs[tokens[semi].end..]),
        Some(_) => return None,
        None => (tokens.len() - 1, ""),
    };
    if contains_lexical_arrow_only_ident(rhs, &tokens[..=expr_end_idx]) {
        return None;
    }
    let expr = &rhs[tokens[body_start].start..tokens[expr_end_idx].end];
    Some(format!(
        "function $rt_{name}{params} {{ return {expr}; }}{trailing}"
    ))
}

fn contains_lexical_arrow_only_ident(source: &str, tokens: &[jslex::Token]) -> bool {
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.kind != TokenKind::Ident {
            continue;
        }
        let word = tok.text(source);
        if word == "target"
            && idx >= 2
            && tokens[idx - 1].kind == TokenKind::Punct
            && tokens[idx - 1].text(source) == "."
            && tokens[idx - 2].kind == TokenKind::Ident
            && tokens[idx - 2].text(source) == "new"
        {
            return true;
        }
        if !matches!(word, "this" | "arguments" | "super") {
            continue;
        }
        let prev = idx.checked_sub(1).map(|i| tokens[i]);
        let prev_is_dot = prev
            .is_some_and(|p| p.kind == TokenKind::Punct && matches!(p.text(source), "." | "?."));
        let next = tokens.get(idx + 1);
        let is_obj_key = prev
            .is_some_and(|p| p.kind == TokenKind::Punct && matches!(p.text(source), "{" | ","))
            && next.is_some_and(|n| n.kind == TokenKind::Punct && n.text(source) == ":");
        if !prev_is_dot && !is_obj_key {
            return true;
        }
    }
    false
}

/// Rewrites `(globalThis.)?__rt.<ident>` references outside string literals, static template text,
/// comments, and regular expression literals to `$rt_<ident>`, ignoring references embedded in a
/// larger identifier or property chain.
pub(super) fn rewrite_rt_refs(source: &str) -> String {
    #[derive(Clone, Copy)]
    enum RtMatch {
        None,
        Dot,
        GlobalThis(usize),
        GlobalThisDot(usize),
        Rt(usize),
        RtDot(usize),
    }

    let mut out = String::with_capacity(source.len());
    let mut cursor = 0usize;
    let mut state = RtMatch::None;

    jslex::for_each_non_trivia_token(source, |tok, text| match tok.kind {
        TokenKind::Ident => match state {
            RtMatch::RtDot(span_start) => {
                if jslex::is_ascii_ident(text) {
                    out.push_str(&source[cursor..span_start]);
                    out.push_str("$rt_");
                    out.push_str(text);
                    cursor = tok.end;
                }
                state = RtMatch::None;
            }
            RtMatch::GlobalThisDot(span_start) if text == "__rt" => {
                state = RtMatch::Rt(span_start);
            }
            RtMatch::Dot | RtMatch::GlobalThisDot(_) => {
                state = RtMatch::None;
            }
            RtMatch::None | RtMatch::GlobalThis(_) | RtMatch::Rt(_) => {
                state = match text {
                    "globalThis" => RtMatch::GlobalThis(tok.start),
                    "__rt" => RtMatch::Rt(tok.start),
                    _ => RtMatch::None,
                };
            }
        },
        TokenKind::Punct if text == "." => {
            state = match state {
                RtMatch::GlobalThis(start) => RtMatch::GlobalThisDot(start),
                RtMatch::Rt(start) => RtMatch::RtDot(start),
                _ => RtMatch::Dot,
            };
        }
        TokenKind::Punct if text == "?." => {
            state = RtMatch::Dot;
        }
        _ => {
            state = RtMatch::None;
        }
    });

    out.push_str(&source[cursor..]);
    out
}

/// Factors repeated `new Error(<ws>"mires: ...)` prefixes into `$rt_err(<ws>"...)`
/// when at least two sites appear in `body`.
fn dedup_err_prefix(body: &str) -> (String, bool) {
    const NEEDLE: &str = "new Error(";
    const PREFIX: &str = "\"mires: ";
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
