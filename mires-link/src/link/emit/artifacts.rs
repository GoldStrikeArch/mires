//! Deployment manifest generation, parallel source-map & `.d.ts` sidecar emission, dynamic
//! relative import scanning, and deterministic [`root_identity`] formatting.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use mires_jsast::artifact::{
    Artifact, ArtifactKind, ArtifactManifest, ArtifactPath, Entry, EntryKind, RuntimeRequirement,
    ValidatedManifest, ARTIFACT_SCHEMA,
};

use crate::diag::Sink;
use crate::item::{ItemKind, ItemMap, JsName, FORMAT_VERSION};
use crate::jslex::TokenKind;
use crate::opts::{Opts, RuntimeMode};

use super::super::classes::ExportWireName;
use super::emitted::{byte_balanced_item_chunks, EmittedItem, PrintedUnit, Unit};
use super::print::export_name_of;

struct SourceMapPlan {
    file: String,
    map_name: ArtifactPath,
    map_path: PathBuf,
}

struct ProgramMetadata {
    imports: BTreeMap<String, Option<String>>,
    items: BTreeSet<String>,
    exports: BTreeSet<String>,
    runtime: Option<RuntimeRequirement>,
}

struct PreparedDeclarations {
    dts_path: PathBuf,
    file_name: ArtifactPath,
    contents: Vec<u8>,
}

pub(super) struct FinalizeUnitContext<'a> {
    pub(super) starts: &'a [u32],
    pub(super) renames: &'a BTreeMap<String, String>,
    pub(super) extra_slices: &'a [&'a str],
    pub(super) extra_dts_items: &'a [&'a EmittedItem],
    pub(super) non_inline_members: Option<BTreeSet<String>>,
    pub(super) synthesized_test_main: bool,
}

pub(in super::super) fn build_deployment_manifest(
    opts: &Opts,
    unit: &Unit<'_>,
    printed: &mut [PrintedUnit],
    label: &str,
    path: Option<&Path>,
    split: bool,
    react: Option<&mires_jsast::artifact::ReactArtifactReport>,
) -> ArtifactManifest {
    let mut deployment = ArtifactManifest {
        schema: ARTIFACT_SCHEMA,
        object_format: FORMAT_VERSION,
        jir_schema: crate::jir::JIR_SCHEMA,
        semantic_policy: "faithful".to_owned(),
        syntax_ceiling: opts.ecma_target().as_str().to_owned(),
        entries: BTreeMap::new(),
        artifacts: printed
            .first_mut()
            .map(|unit| std::mem::take(&mut unit.artifacts))
            .unwrap_or_default(),
        react: react.cloned(),
    };
    if !split {
        if let Some(file) = path.and_then(|path| ArtifactPath::from_file_name(path).ok()) {
            let mut roots = BTreeMap::new();
            for item in unit.items.iter().filter(|item| {
                item.linkage.is_root() || opts.roots().iter().any(|name| name == item.name.as_str())
            }) {
                roots.insert(item.name.to_string(), root_identity(item));
            }
            if !roots.is_empty() {
                deployment.entries.insert(
                    label.to_owned(),
                    Entry {
                        kind: EntryKind::Entry,
                        program: file.into_string(),
                        roots,
                    },
                );
            }
        }
    }
    deployment
}

pub(in super::super) fn finalize_deployment_manifest(
    dcx: &Sink,
    path: &Path,
    mut deployment: ArtifactManifest,
) {
    let names = deployment
        .artifacts
        .keys()
        .cloned()
        .collect::<BTreeSet<_>>();
    for artifact in deployment.artifacts.values_mut() {
        for (specifier, target) in &mut artifact.imports {
            if let Some(local) = specifier
                .strip_prefix("./")
                .filter(|local| names.contains(*local))
            {
                *target = Some(local.to_owned());
            }
        }
    }
    let manifest_path = mires_jsast::artifact::manifest_path(path);
    if let Err(error) = ValidatedManifest::validate(deployment)
        .and_then(|validated| validated.write(&manifest_path))
    {
        dcx.err(format!(
            "error writing `{}`: {error}",
            manifest_path.display()
        ));
    }
}

fn push_hex_u64(out: &mut String, value: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 16];
    for (idx, slot) in buf.iter_mut().enumerate() {
        let shift = (15 - idx) * 4;
        *slot = HEX[((value >> shift) & 0xf) as usize];
    }
    out.push_str(std::str::from_utf8(&buf).expect("invariant: ASCII hex"));
}

fn push_hex_u128(out: &mut String, value: u128) {
    push_hex_u64(out, (value >> 64) as u64);
    push_hex_u64(out, value as u64);
}

pub(in super::super) fn root_identity(item: &EmittedItem) -> String {
    match item.root_item_id {
        Some(item) => {
            let mut out = String::with_capacity(5 + 16 + 1 + 16 + 1 + 32);
            out.push_str("rust:");
            push_hex_u64(&mut out, item.definition.crate_id);
            out.push(':');
            push_hex_u64(&mut out, item.definition.local_hash);
            out.push(':');
            push_hex_u128(&mut out, item.instantiation);
            out
        }
        None => {
            let name = item.name.as_str();
            let mut out = String::with_capacity(7 + name.len());
            out.push_str("export:");
            out.push_str(name);
            out
        }
    }
}

fn build_item_bytes(items: &[&EmittedItem]) -> BTreeMap<JsName, usize> {
    items
        .iter()
        .map(|item| (item.name.clone(), item.js.len()))
        .collect()
}

fn build_runtime_requirement(opts: &Opts, members: BTreeSet<String>) -> Option<RuntimeRequirement> {
    if members.is_empty() {
        return None;
    }
    let helpers = crate::plan::cost::helper_bytes();
    let (direct, external): (BTreeSet<_>, BTreeSet<_>) = members
        .into_iter()
        .partition(|member| helpers.contains_key(member));
    Some(RuntimeRequirement {
        module: opts.esm_shim_module().map(str::to_owned),
        source_sha256: crate::plan::cost::runtime_source_sha256(),
        closure: crate::plan::cost::helper_closure(&direct),
        direct,
        external,
        artifact: None,
    })
}

fn build_program_metadata(
    opts: &Opts,
    unit: &Unit<'_>,
    renamed_refs: &[&EmittedItem],
    ctx: &FinalizeUnitContext<'_>,
) -> ProgramMetadata {
    let mut imports = BTreeMap::new();
    let mut item_ids: Vec<String> = Vec::with_capacity(unit.items.len());
    let mut exports = BTreeSet::new();
    // Every compiler-generated import stores its module specifier as the item's debug path.
    // This holds for extern imports, DOM imports, the runtime, and cross-chunk imports.
    for item in &unit.items {
        if item.kind == ItemKind::Import {
            imports.insert(item.debug_path.clone(), None);
        } else {
            item_ids.push(root_identity(item));
        }
        if unit.dest.emits_public_exports() && item.linkage.is_exported() {
            match ExportWireName::parse(export_name_of(item)) {
                ExportWireName::Class {
                    is_default: true, ..
                }
                | ExportWireName::DefaultItem(_) => {
                    exports.insert("default".to_owned());
                }
                ExportWireName::Class {
                    name,
                    is_default: false,
                    ..
                } => {
                    exports.insert(name.to_owned());
                }
                ExportWireName::Plain(_) => {
                    exports.insert(
                        ctx.renames
                            .get(item.name.as_str())
                            .cloned()
                            .unwrap_or_else(|| item.name.to_string()),
                    );
                }
            }
        }
        if unit.exports.contains(&item.name) {
            exports.insert(
                ctx.renames
                    .get(item.name.as_str())
                    .cloned()
                    .unwrap_or_else(|| item.name.to_string()),
            );
        }
    }
    item_ids.sort_unstable();
    item_ids.dedup();
    let items: BTreeSet<String> = item_ids.into_iter().collect();
    if ctx.synthesized_test_main {
        exports.insert("main".to_owned());
    }
    if let Some(reexport) = unit.dest.client_reexport() {
        imports.insert(reexport.specifier.clone(), None);
        for name in &reexport.named {
            exports.insert(name.clone());
        }
        if reexport.default {
            exports.insert("default".to_owned());
        }
    }
    let mut dynamic_imports = BTreeSet::new();
    let dyn_candidates: Vec<&EmittedItem> = renamed_refs
        .iter()
        .copied()
        .filter(|item| {
            item.lex_facts
                .as_ref()
                .is_none_or(|facts| facts.has_rel_dyn_imports())
        })
        .collect();
    let workers = crate::par::num_threads();
    if dyn_candidates.len() > 256 && workers > 1 {
        let chunks = byte_balanced_item_chunks(&dyn_candidates, workers);
        let partials: Vec<BTreeSet<String>> = crate::par::map(&chunks, |chunk| {
            let mut local = BTreeSet::new();
            for &item in *chunk {
                collect_dynamic_relative_imports_into(&item.js, &mut local);
            }
            local
        });
        for partial in partials {
            dynamic_imports.extend(partial);
        }
    } else {
        for item in dyn_candidates {
            collect_dynamic_relative_imports_into(&item.js, &mut dynamic_imports);
        }
    }
    for &slice in ctx.extra_slices {
        collect_dynamic_relative_imports_into(slice, &mut dynamic_imports);
    }
    for spec in dynamic_imports {
        imports.entry(spec).or_insert(None);
    }
    let runtime = if opts.runtime_mode() != RuntimeMode::Inline {
        ctx.non_inline_members
            .clone()
            .and_then(|members| build_runtime_requirement(opts, members))
    } else {
        None
    };
    ProgramMetadata {
        imports,
        items,
        exports,
        runtime,
    }
}

fn prepare_source_map_plan(dcx: &Sink, path: &Path) -> Option<SourceMapPlan> {
    let Some(file_name) = path.file_name() else {
        dcx.err(format!(
            "cannot write source map for `{}`: path has no file name",
            path.display()
        ));
        return None;
    };
    let file = file_name.to_string_lossy().into_owned();
    let map_name = match ArtifactPath::parse(&format!("{file}.map")) {
        Ok(name) => name,
        Err(err) => {
            dcx.err(format!(
                "cannot write source map for `{}`: {err}",
                path.display()
            ));
            return None;
        }
    };
    let map_path = path.with_file_name(map_name.as_str());
    Some(SourceMapPlan {
        file,
        map_name,
        map_path,
    })
}

/// Declaration sidecar path for a printed program or chunk (`*.mjs` → `*.d.mts`, else `*.d.ts`).
fn dts_path_for(program_path: &Path) -> PathBuf {
    match program_path.extension().and_then(|ext| ext.to_str()) {
        Some("mjs") => program_path.with_extension("d.mts"),
        _ => program_path.with_extension("d.ts"),
    }
}

fn prepare_declarations(
    path: &Path,
    unit: &Unit<'_>,
    extra_dts_items: &[&EmittedItem],
) -> Result<PreparedDeclarations, String> {
    let dts_path = dts_path_for(path);
    let file_name = ArtifactPath::from_file_name(&dts_path).map_err(|err| {
        format!(
            "cannot write declarations for `{}`: {err}",
            dts_path.display()
        )
    })?;
    let dts_entries: Vec<crate::dts::DtsEntry<'_>> = unit
        .items
        .iter()
        .chain(extra_dts_items.iter())
        .map(|item| item.as_dts_entry())
        .collect();
    let contents = crate::dts::module_dts_entries(&unit.label, &dts_entries).into_bytes();
    Ok(PreparedDeclarations {
        dts_path,
        file_name,
        contents,
    })
}

fn write_and_hash_declarations(
    prep: Result<PreparedDeclarations, String>,
) -> Result<(ArtifactPath, Artifact), String> {
    let prep = prep?;
    fs::write(&prep.dts_path, &prep.contents)
        .map_err(|err| format!("error writing `{}`: {err}", prep.dts_path.display()))?;
    let artifact = Artifact::new(ArtifactKind::Declarations, &prep.contents);
    Ok((prep.file_name, artifact))
}

fn assemble_artifacts(
    dcx: &Sink,
    program_entry: Option<(ArtifactPath, Artifact)>,
    meta: ProgramMetadata,
    source_map: Option<(ArtifactPath, Artifact)>,
    declarations: Option<(ArtifactPath, Artifact)>,
) -> BTreeMap<String, Artifact> {
    let mut artifacts = BTreeMap::new();
    let Some((file, mut program)) = program_entry else {
        dcx.err("artifact output needs a UTF-8 file name");
        return artifacts;
    };
    program.imports = meta.imports;
    program.items = meta.items;
    program.exports = meta.exports;
    program.runtime = meta.runtime;
    if let Some((map_name, map_artifact)) = source_map {
        program.source_map = Some(map_name.as_str().to_owned());
        artifacts.insert(map_name.into_string(), map_artifact);
    }
    if let Some((dts_name, dts_artifact)) = declarations {
        program.declarations = Some(dts_name.as_str().to_owned());
        artifacts.insert(dts_name.into_string(), dts_artifact);
    }
    artifacts.insert(file.into_string(), program);
    artifacts
}

pub(super) fn finalize_unit_outputs(
    dcx: &Sink,
    opts: &Opts,
    sources: &BTreeMap<String, String>,
    unit: &Unit<'_>,
    text: &mut String,
    renamed_refs: &[&EmittedItem],
    mut ctx: FinalizeUnitContext<'_>,
) -> (BTreeMap<JsName, usize>, BTreeMap<String, Artifact>) {
    let want_item_bytes = opts.optimization_report().is_some();
    let emit_dts = opts.dts() && unit.dest.emits_dts();
    let Some(path) = unit.dest.path() else {
        let item_bytes = if want_item_bytes {
            build_item_bytes(renamed_refs)
        } else {
            BTreeMap::new()
        };
        return (item_bytes, BTreeMap::new());
    };
    let source_map_plan = opts
        .source_map()
        .then(|| prepare_source_map_plan(dcx, path))
        .flatten();
    let parallel = crate::par::num_threads() > 1;
    let program_file = ArtifactPath::from_file_name(path).ok();

    let Some(plan) = source_map_plan else {
        let (item_bytes, meta, dts_outcome, program_entry) = if parallel {
            std::thread::scope(|scope| {
                let hash_handle = scope.spawn(|| {
                    program_file
                        .map(|file| (file, Artifact::new(ArtifactKind::Program, text.as_bytes())))
                });
                let dts_handle = emit_dts.then(|| {
                    scope.spawn(|| {
                        write_and_hash_declarations(prepare_declarations(
                            path,
                            unit,
                            ctx.extra_dts_items,
                        ))
                    })
                });
                let meta = build_program_metadata(opts, unit, renamed_refs, &ctx);
                let item_bytes = if want_item_bytes {
                    build_item_bytes(renamed_refs)
                } else {
                    BTreeMap::new()
                };
                let program_entry = hash_handle.join().expect("program hash worker panicked");
                let dts_outcome =
                    dts_handle.map(|h| h.join().expect("dts sidecar worker panicked"));
                (item_bytes, meta, dts_outcome, program_entry)
            })
        } else {
            let item_bytes = if want_item_bytes {
                build_item_bytes(renamed_refs)
            } else {
                BTreeMap::new()
            };
            let dts_outcome = emit_dts.then(|| {
                write_and_hash_declarations(prepare_declarations(path, unit, ctx.extra_dts_items))
            });
            let meta = build_program_metadata(opts, unit, renamed_refs, &ctx);
            let program_entry = program_file
                .map(|file| (file, Artifact::new(ArtifactKind::Program, text.as_bytes())));
            (item_bytes, meta, dts_outcome, program_entry)
        };
        let dts_sidecar = match dts_outcome {
            Some(Ok(sidecar)) => Some(sidecar),
            Some(Err(msg)) => {
                dcx.err(msg);
                None
            }
            None => None,
        };
        let artifacts = assemble_artifacts(dcx, program_entry, meta, None, dts_sidecar);
        return (item_bytes, artifacts);
    };

    // Stage A: overlap parallel source-map generation (SWAR JSON escaping + multi-threaded VLQ)
    // with item-byte accounting, metadata extraction, and `.d.ts` synthesis.
    let workers = crate::par::num_threads();
    let (map_bytes, item_bytes, mut meta, dts_prep) = if parallel {
        std::thread::scope(|scope| {
            let side_handle = scope.spawn(|| {
                let item_bytes = if want_item_bytes {
                    build_item_bytes(renamed_refs)
                } else {
                    BTreeMap::new()
                };
                let meta = build_program_metadata(opts, unit, renamed_refs, &ctx);
                let dts_prep =
                    emit_dts.then(|| prepare_declarations(path, unit, ctx.extra_dts_items));
                (item_bytes, meta, dts_prep)
            });
            let maps: Vec<&ItemMap> = renamed_refs.iter().map(|item| &item.map).collect();
            let map_bytes = crate::sourcemap::build_bytes_from_maps_configured(
                sources,
                text,
                &maps,
                ctx.starts,
                &plan.file,
                workers,
                |_| None,
            );
            let (item_bytes, meta, dts_prep) =
                side_handle.join().expect("unit metadata worker panicked");
            (map_bytes, item_bytes, meta, dts_prep)
        })
    } else {
        let maps: Vec<&ItemMap> = renamed_refs.iter().map(|item| &item.map).collect();
        let map_bytes = crate::sourcemap::build_bytes_from_maps_configured(
            sources,
            text,
            &maps,
            ctx.starts,
            &plan.file,
            1,
            |_| None,
        );
        let item_bytes = if want_item_bytes {
            build_item_bytes(renamed_refs)
        } else {
            BTreeMap::new()
        };
        let meta = build_program_metadata(opts, unit, renamed_refs, &ctx);
        let dts_prep = emit_dts.then(|| prepare_declarations(path, unit, ctx.extra_dts_items));
        (map_bytes, item_bytes, meta, dts_prep)
    };

    // Stage B: append `//# sourceMappingURL=...` optimistically into the pre-reserved slack so
    // disk write of `.map`, SHA-256 of `.map`, `.d.ts` write+hash, and SHA-256 of the program all
    // run concurrently. If writing `.map` fails, truncate back and re-hash on the cold error path.
    let comment = format!("//# sourceMappingURL={}\n", plan.map_name);
    let len_before_comment = text.len();
    text.push_str(&comment);
    let (map_write_res, map_artifact, dts_outcome, mut program_entry) = if parallel {
        std::thread::scope(|scope| {
            let write_handle = scope.spawn(|| fs::write(&plan.map_path, &map_bytes));
            let hash_map_handle =
                scope.spawn(|| Artifact::new(ArtifactKind::SourceMap, &map_bytes));
            let dts_handle =
                dts_prep.map(|prep| scope.spawn(move || write_and_hash_declarations(prep)));
            let program_entry = program_file
                .map(|file| (file, Artifact::new(ArtifactKind::Program, text.as_bytes())));
            let map_write_res = write_handle
                .join()
                .expect("source map disk writer panicked");
            let map_artifact = hash_map_handle
                .join()
                .expect("source map hash worker panicked");
            let dts_outcome = dts_handle.map(|h| h.join().expect("dts sidecar worker panicked"));
            (map_write_res, map_artifact, dts_outcome, program_entry)
        })
    } else {
        let map_write_res = fs::write(&plan.map_path, &map_bytes);
        let map_artifact = Artifact::new(ArtifactKind::SourceMap, &map_bytes);
        let dts_outcome = dts_prep.map(write_and_hash_declarations);
        let program_entry =
            program_file.map(|file| (file, Artifact::new(ArtifactKind::Program, text.as_bytes())));
        (map_write_res, map_artifact, dts_outcome, program_entry)
    };

    let map_sidecar = match map_write_res {
        Ok(()) => {
            let mut comment_imports = BTreeSet::new();
            collect_dynamic_relative_imports_into(&comment, &mut comment_imports);
            for spec in comment_imports {
                meta.imports.entry(spec).or_insert(None);
            }
            if opts.runtime_mode() != RuntimeMode::Inline
                && crate::plan::cost::has_rt_member_candidate(&comment)
            {
                if let Some(members) = ctx.non_inline_members.as_mut() {
                    crate::plan::cost::runtime_members_into(&comment, members);
                    meta.runtime = build_runtime_requirement(opts, members.clone());
                }
            }
            Some((plan.map_name, map_artifact))
        }
        Err(err) => {
            dcx.err(format!(
                "error writing `{}`: {err}",
                plan.map_path.display()
            ));
            text.truncate(len_before_comment);
            if let Some((_, artifact)) = program_entry.as_mut() {
                *artifact = Artifact::new(ArtifactKind::Program, text.as_bytes());
            }
            None
        }
    };
    let dts_sidecar = match dts_outcome {
        Some(Ok(sidecar)) => Some(sidecar),
        Some(Err(msg)) => {
            dcx.err(msg);
            None
        }
        None => None,
    };
    let artifacts = assemble_artifacts(dcx, program_entry, meta, map_sidecar, dts_sidecar);
    (item_bytes, artifacts)
}

/// Fast conservative pre-check for whether `text` could contain a static relative dynamic
/// import (`import("./...")` or `import('./...')`).
///
/// Guarantees zero false negatives with respect to the full `jslex` scan: returns `true` whenever
/// `"import"` is followed (after optional ASCII whitespace) by `(`, `/` (possible comment), or any
/// non-ASCII byte (possible Unicode whitespace/line terminator), and after `(` (plus optional
/// ASCII whitespace) by `"./`, `'./`, `/`, or any non-ASCII byte.
pub(super) fn has_dynamic_import_candidate(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut search = 0usize;
    while let Some(rel) = text[search..].find("import") {
        let after_import = search + rel + 6;
        let mut i = after_import;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
            i += 1;
        }
        match bytes.get(i).copied() {
            Some(b'/' | 0x80..=0xff) => return true,
            Some(b'(') => {
                i += 1;
                while i < bytes.len()
                    && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
                {
                    i += 1;
                }
                match bytes.get(i).copied() {
                    Some(b'/' | 0x80..=0xff) => return true,
                    Some(b'"' | b'\'') if bytes.get(i + 1..i + 3) == Some(b"./") => {
                        return true;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        search = after_import;
    }
    false
}

/// Scans emitted JavaScript for static relative dynamic imports (`import("./<file>")` or
/// `import('./<file>')`) so `ArtifactManifest` binds dynamically loaded chunks automatically.
#[cfg(test)]
pub(super) fn collect_dynamic_relative_imports(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    collect_dynamic_relative_imports_into(text, &mut out);
    out
}

fn collect_dynamic_relative_imports_into(text: &str, out: &mut BTreeSet<String>) {
    #[derive(Clone, Copy)]
    enum State<'a> {
        Idle,
        AfterImport,
        AfterOpenParen,
        AfterSpecifier(&'a str),
    }

    if !has_dynamic_import_candidate(text) {
        return;
    }
    let mut state = State::Idle;
    let mut prev_is_dot = false;
    crate::jslex::for_each_non_trivia_token(text, |tok, slice| {
        state = match (state, tok.kind, slice) {
            (State::AfterImport, TokenKind::Punct, "(") => State::AfterOpenParen,
            (State::AfterOpenParen, TokenKind::String, lit) => State::AfterSpecifier(lit),
            (State::AfterSpecifier(lit), TokenKind::Punct, ")" | ",") => {
                if let Some(unquoted) = lit
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .or_else(|| lit.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
                {
                    if unquoted.len() > 2 && unquoted.starts_with("./") && !unquoted.contains('\\')
                    {
                        out.insert(unquoted.to_owned());
                    }
                }
                State::Idle
            }
            (_, TokenKind::Ident, "import") if !prev_is_dot => State::AfterImport,
            _ => State::Idle,
        };
        prev_is_dot = tok.kind == TokenKind::Punct && matches!(slice, "." | "?.");
    });
}
