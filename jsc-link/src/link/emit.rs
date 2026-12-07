//! Program and chunk emission: unit printing, item & allocator-shim minification, inline runtime
//! injection, artifact manifests, source maps, `.d.ts` sidecars, export clauses, and stubs.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use mires_jsast::artifact::{
    Artifact, ArtifactKind, ArtifactManifest, ArtifactPath, Entry, RuntimeRequirement,
    ValidatedManifest, ARTIFACT_SCHEMA,
};

use crate::diag::Sink;
use crate::item::{
    prologue, write_program, ItemKind, ItemMap, JsName, LinkItem, Linkage, FORMAT_VERSION,
};
use crate::jir::semantic::{Body, BodySemantic, CallSemantic, HostPayload, Terminator};
use crate::jir::types::{RepresentationCandidate, TypeId, TypeKind, TypeTable};
use crate::jsast;
use crate::jslex::TokenKind;
use crate::opts::{Opts, RuntimeMode};
use crate::runtime_emit::{BoxSymMode, RuntimeBundleOptions, RuntimeFormat};

use super::chunks::chunk_registration;
use super::classes::{synthesize_classes, ExportWireName};
use super::SHIM_NAMESPACE;

/// Where a printed [`Unit`] is written.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum UnitDest {
    /// Emitted directly to stdout (no path to anchor `.map`/`.d.ts` sidecars or manifest binding).
    Stdout,
    /// Written to a file on disk (sidecars and artifact metadata are anchored to this path).
    File(PathBuf),
}

impl UnitDest {
    pub(super) fn from_opt_path(path: Option<&Path>) -> Self {
        match path {
            Some(path) => Self::File(path.to_path_buf()),
            None => Self::Stdout,
        }
    }
}

/// Kind of sidecar file emitted beside a JS unit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SidecarKind {
    SourceMap,
    Declarations,
}

impl SidecarKind {
    const fn artifact_kind(self) -> ArtifactKind {
        match self {
            Self::SourceMap => ArtifactKind::SourceMap,
            Self::Declarations => ArtifactKind::Declarations,
        }
    }
}

/// In-memory content of a written sidecar, passed directly to [`artifact_records`] so artifact
/// hashing never re-reads the file from disk.
struct EmittedSidecar {
    kind: SidecarKind,
    file_name: ArtifactPath,
    bytes: Vec<u8>,
}

/// One output file: the items it holds, the extra names it must export, and where it goes.
pub(super) struct Unit<'a> {
    /// What the file's header comment calls it.
    pub(super) label: String,
    /// Where the file is written, which is what its source map and `.d.ts` are named after.
    pub(super) dest: UnitDest,
    /// The items in print order: imports, then module level bindings, then the rest.
    pub(super) items: Vec<&'a LinkItem>,
    /// Names the export clause must carry beyond the items' own linkage, because another unit
    /// imports them from this one.
    pub(super) exports: BTreeSet<&'a JsName>,
    /// The entry a named chunk publishes for a module-script loader.
    pub(super) entry: Option<&'a JsName>,
    /// Optional test-harness `main` symbol for which ES module output synthesizes
    /// `export function main() { return <sym>(); }` before source-map attachment and hashing.
    pub(super) test_main: Option<&'a str>,
}

/// The rendered text, byte accounting, and bound artifact metadata for one printed [`Unit`].
pub(super) struct PrintedUnit {
    pub(super) text: String,
    /// Exact contribution of each item after the link-time rename.
    pub(super) item_bytes: BTreeMap<JsName, usize>,
    /// Prologue, exports, source map comment, and other link-synthesized text.
    pub(super) synthesized_bytes: usize,
    pub(super) artifacts: BTreeMap<String, Artifact>,
}

pub(super) fn build_deployment_manifest(
    opts: &Opts,
    unit: &Unit<'_>,
    printed: &[PrintedUnit],
    label: &str,
    path: Option<&Path>,
    split: bool,
) -> ArtifactManifest {
    let mut deployment = ArtifactManifest {
        schema: ARTIFACT_SCHEMA,
        object_format: FORMAT_VERSION,
        jir_schema: crate::jir::JIR_SCHEMA,
        semantic_policy: "faithful".to_owned(),
        syntax_ceiling: match opts.link.ecma_target {
            crate::opts::EcmaTarget::Es2018 => "2018",
            crate::opts::EcmaTarget::Latest => "latest",
        }
        .to_owned(),
        entries: BTreeMap::new(),
        artifacts: printed
            .first()
            .map(|unit| unit.artifacts.clone())
            .unwrap_or_default(),
    };
    if !split {
        if let Some(file) = path.and_then(|path| ArtifactPath::from_file_name(path).ok()) {
            let mut roots = BTreeMap::new();
            for item in unit.items.iter().filter(|item| {
                item.linkage.is_root()
                    || opts
                        .link
                        .roots
                        .iter()
                        .any(|name| name == item.name.as_str())
            }) {
                roots.insert(item.name.to_string(), root_identity(item));
            }
            if !roots.is_empty() {
                deployment.entries.insert(
                    label.to_owned(),
                    Entry {
                        role: opts.link.entry_role,
                        program: file.into_string(),
                        roots,
                    },
                );
            }
        }
    }
    deployment
}

pub(super) fn finalize_deployment_manifest(
    dcx: &Sink,
    path: &Path,
    deployment: &mut ArtifactManifest,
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
    if let Err(error) = ValidatedManifest::validate(deployment.clone())
        .and_then(|validated| validated.write(&manifest_path))
    {
        dcx.err(format!(
            "error writing `{}`: {error}",
            manifest_path.display()
        ));
    }
}

fn is_simple_js_ident(s: &str) -> bool {
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_' || first == b'$')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
}

/// Re-minifies a codegen-synthesized allocator shim (`ItemKind::Alloc`) at link time so
/// `js-minify` stays 100% link-only even when objects were compiled unminified.
fn minify_alloc_shim_js(item: &LinkItem, opts: &Opts) -> Option<String> {
    let code = item.code().trim();
    let rest = code.strip_prefix("function ")?;
    let (fn_name, rest) = rest.split_once('(')?;
    let fn_name = fn_name.trim();
    if !is_simple_js_ident(fn_name) {
        return None;
    }
    let (params_str, rest) = rest.split_once(')')?;
    let mut params = Vec::new();
    for raw in params_str.split(',') {
        let param = raw.trim();
        if param.is_empty() {
            if !params_str.trim().is_empty() {
                return None;
            }
            continue;
        }
        if !is_simple_js_ident(param) {
            return None;
        }
        params.push(param.to_owned());
    }
    let body_str = rest.trim().strip_prefix('{')?.strip_suffix('}')?.trim();
    let body = if body_str.is_empty() {
        Vec::new()
    } else {
        let stmt_str = body_str.strip_suffix(';').unwrap_or(body_str).trim();
        let (is_ret, call_str) = match stmt_str.strip_prefix("return") {
            Some(after) if after.starts_with(char::is_whitespace) => (true, after.trim_start()),
            _ => (false, stmt_str),
        };
        let (callee_str, args_rest) = call_str.split_once('(')?;
        let args_str = args_rest.trim().strip_suffix(')')?;
        let callee_str = callee_str.trim();
        let callee = if let Some((obj, prop)) = callee_str.split_once('.') {
            let (obj, prop) = (obj.trim(), prop.trim());
            if !is_simple_js_ident(obj) || !is_simple_js_ident(prop) {
                return None;
            }
            jsast::member(jsast::id(obj), prop)
        } else {
            if !is_simple_js_ident(callee_str) {
                return None;
            }
            jsast::id(callee_str)
        };
        let mut args = Vec::new();
        for raw in args_str.split(',') {
            let arg = raw.trim();
            if arg.is_empty() {
                if !args_str.trim().is_empty() {
                    return None;
                }
                continue;
            }
            if !is_simple_js_ident(arg) {
                return None;
            }
            args.push(jsast::id(arg));
        }
        let call = jsast::call(callee, args);
        if is_ret {
            vec![jsast::ret(call)]
        } else {
            vec![jsast::expr_stmt(call)]
        }
    };
    let mut decl = jsast::function(fn_name, params, body);
    crate::minify::shorten_locals_for_measurement(&mut decl);
    let mut stmts = Vec::with_capacity(2);
    if opts.link.comments && !item.debug_path.is_empty() {
        stmts.push(jsast::comment(item.debug_path.clone()));
    }
    stmts.push(decl);
    Some(jsast::program_to_string_styled_for_target(
        &stmts,
        jsast::Style::Compact,
        opts.link.ecma_target,
    ))
}

/// Prints each unit, sharing one item rename across all of them.
///
/// The rename is shared because a name that crosses a file boundary is spelled in two places: the
/// definition in the unit that owns it, and the `import` clause of every unit that reaches it. One
/// map computed over the whole set is what keeps those spellings equal; computing a map per file
/// would rename the definition and the import to two different short names.
///
/// A single unit is the ordinary case, and then the corpus is that one program, so an unsplit
/// program is renamed exactly as it was before chunks existed.
pub(super) fn print_units_with_opts(
    dcx: &Sink,
    opts: &Opts,
    sources: &BTreeMap<String, String>,
    units: &[Unit<'_>],
    wide_byte_views: bool,
) -> Vec<PrintedUnit> {
    // The whole-program half of minification: an item name can only be shortened once every
    // reference to it is in one place, which is here and nowhere earlier. See `minify.rs`.
    let renames = match opts.link.minify.renames_items() {
        false => BTreeMap::new(),
        true => {
            let bodies: Vec<String> = units
                .iter()
                .map(|unit| write_program(&prologue(&unit.label), &unit.items).0)
                .collect();
            let items: Vec<&LinkItem> = units
                .iter()
                .flat_map(|unit| unit.items.iter().copied())
                .collect();
            warn_short_fixed_names(dcx, &items);
            let corpus: String = bodies.iter().map(String::as_str).collect();
            crate::minify::item_renames(&corpus, &items)
        }
    };

    let mut printed = Vec::with_capacity(units.len());
    for unit in units {
        let mut renamed = rename_unit_items(&unit.items, opts, &renames);
        let mut wide_bv_js = String::new();
        if wide_byte_views {
            let mut item_direct = BTreeSet::new();
            for item in &renamed {
                item_direct.extend(crate::plan::cost::runtime_members(&item.js));
            }
            if !item_direct.is_empty()
                && !crate::plan::cost::helper_closure(&item_direct).contains("_bv_enable")
            {
                wide_bv_js.push_str("__rt._bv_enable;\n");
            }
        }
        // Synthesize ES6 wrapper classes for `#[js_export] impl ClassName` groups after all items
        // (preserving `starts` source-map offsets) and before the export clause.
        let mut classes_js = synthesize_classes(opts, unit, &renames);
        // After the rename, so that the clause is written once, out of the names that survived it,
        // and never scanned as if it were an item's code.
        let exports_js = export_clause(dcx, opts, unit, &renames);
        let chunk_reg_js = chunk_registration(opts, unit, &renames);
        let test_main_js = test_main_export(opts, unit);

        let box_sym_mode = select_box_sym_mode(opts, units.len(), unit);
        let inline_prelude = if opts.runtime_mode() == RuntimeMode::Inline {
            prepare_inline_runtime(
                dcx,
                opts,
                box_sym_mode,
                &mut renamed,
                &mut wide_bv_js,
                &mut classes_js,
                &[
                    &exports_js,
                    &chunk_reg_js,
                    test_main_js.as_deref().unwrap_or(""),
                ],
            )
        } else {
            None
        };

        let renamed_refs: Vec<&LinkItem> = renamed.iter().collect();
        let (mut text, mut starts) = write_program(&prologue(&unit.label), &renamed_refs);
        text.push_str(&wide_bv_js);
        text.push_str(&classes_js);
        text.push_str(&exports_js);
        text.push_str(&chunk_reg_js);
        if let Some(snippet) = &test_main_js {
            if !text.ends_with('\n') {
                text.push('\n');
            }
            text.push_str(snippet);
        }

        if let Some(prelude) = inline_prelude {
            prepend_prelude(&prelude, &mut text, &mut starts);
        } else if opts.runtime_mode() != RuntimeMode::Inline {
            check_non_inline_wasm_bindgen_members(dcx, &text);
        }

        let mut sidecars = Vec::new();
        if let UnitDest::File(path) = &unit.dest {
            if opts.link.source_map {
                if let Some((comment, sidecar)) =
                    write_source_map(dcx, sources, path, &text, &renamed_refs, &starts)
                {
                    text.push_str(&comment);
                    sidecars.push(sidecar);
                }
            }
            // The `.d.ts` is written here because this is where a unit's surviving items and its
            // output path are both known, which is exactly what the file describes. It is
            // synthesized rather than emitted: nothing about `text` changes, which is why
            // `js-dts` is not an emit-affecting option.
            if opts.link.dts {
                if let Some(sidecar) = write_declarations(dcx, path, unit) {
                    sidecars.push(sidecar);
                }
            }
        }
        let item_bytes: BTreeMap<JsName, usize> = renamed
            .iter()
            .map(|item| (item.name.clone(), item.js.len()))
            .collect();
        let item_total: usize = item_bytes.values().sum();
        let synthesized_bytes = text
            .len()
            .checked_sub(item_total)
            .expect("renamed items are contained in their printed unit");
        let artifacts = artifact_records(
            dcx,
            opts,
            unit,
            &text,
            &renames,
            &sidecars,
            test_main_js.is_some(),
        );
        printed.push(PrintedUnit {
            text,
            item_bytes,
            synthesized_bytes,
            artifacts,
        });
    }
    printed
}

/// Clones, re-minifies allocator shims, and applies whole-program item renames to every item in a
/// unit, running `apply_renames_mapped` in parallel when renaming is active while preserving exact
/// item order and source-map positions.
fn rename_unit_items(
    items: &[&LinkItem],
    opts: &Opts,
    renames: &BTreeMap<String, String>,
) -> Vec<LinkItem> {
    let rename_one = |item: &LinkItem| {
        let mut item = item.clone();
        if item.kind == ItemKind::Alloc && opts.link.minify.is_enabled() {
            if let Some(compact) = minify_alloc_shim_js(&item, opts) {
                item.js = compact;
            }
        }
        if !renames.is_empty() {
            let (js, map) = crate::minify::apply_renames_mapped(&item.js, &item.map, renames);
            item.js = js;
            item.map = map;
        }
        rewrite_esm_static_let_to_var(&mut item, opts);
        item
    };
    if renames.is_empty() || items.len() <= 1 {
        return items.iter().map(|item| rename_one(item)).collect();
    }
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| {
        items[b]
            .js
            .len()
            .cmp(&items[a].js.len())
            .then_with(|| a.cmp(&b))
    });
    let renamed = crate::par::map(&order, |&idx| (idx, rename_one(items[idx])));
    let mut ordered: Vec<Option<LinkItem>> = (0..items.len()).map(|_| None).collect();
    for (idx, item) in renamed {
        ordered[idx] = Some(item);
    }
    ordered
        .into_iter()
        .map(|slot| slot.expect("every unit item was renamed"))
        .collect()
}

/// In ESM `ReleaseSpeed` builds, rewrites a leading `let ` on `ItemKind::Static` bindings to
/// `var ` to eliminate per-access TDZ checks (module-scoped in ESM; never applied in Script mode
/// or to `const` bindings). Both `"let"` and `"var"` are 3 UTF-16 code units, so `item.map`
/// columns remain unchanged.
fn rewrite_esm_static_let_to_var(item: &mut LinkItem, opts: &Opts) {
    if item.kind != ItemKind::Static || !opts.is_esm() || !opts.esm_var_statics() {
        return;
    }
    let Some(tok) = crate::jslex::Lexer::new(&item.js).find(|tok| !tok.is_trivia()) else {
        return;
    };
    if tok.kind != TokenKind::Ident || tok.text(&item.js) != "let" {
        return;
    }
    if !item.js.as_bytes()[tok.end..]
        .first()
        .is_some_and(u8::is_ascii_whitespace)
    {
        return;
    }
    item.js.replace_range(tok.start..tok.end, "var");
}

/// Returns `true` when `sym` looks like a `wasm-bindgen` / `js-sys` FFI symbol (`__wbg_*`,
/// `__wbindgen_*`, `wbg_*`, or containing `wasm_bindgen`, including v0-mangled forms such as
/// `_RNv..._6js_sys...___wbg_new_0_...`).
pub(crate) fn is_wasm_bindgen_symbol(sym: &str) -> bool {
    sym.contains("__wbg_")
        || sym.contains("__wbindgen_")
        || sym.starts_with("wbg_")
        || sym.contains("wasm_bindgen")
}

fn format_wasm_bindgen_error(symbols: &BTreeSet<String>) -> String {
    let list: Vec<&str> = symbols.iter().map(String::as_str).collect();
    format!(
        "mires: detected wasm-bindgen symbol(s) ({}). Mires compiles Rust directly to JS without \
         wasm-bindgen/js-sys/web-sys (even though Cargo targets wasm32). Disable wasm-bindgen \
         crate features (e.g. `default-features = false`, such as \
         `chrono = {{ version = \"0.4\", default-features = false, features = [\"clock\", \"std\"] }}` \
         or `getrandom = {{ version = \"0.2\", features = [\"custom\"] }}` without `\"js\"`) or \
         use `mires::web` / `mires::js_bindings!` instead.",
        list.join(", ")
    )
}

pub(crate) fn emit_wasm_bindgen_error(dcx: &Sink, symbols: &BTreeSet<String>) {
    if !symbols.is_empty() {
        dcx.err(format_wasm_bindgen_error(symbols));
    }
}

fn check_non_inline_wasm_bindgen_members(dcx: &Sink, text: &str) {
    let helpers = crate::plan::cost::helper_bytes();
    let wbg: BTreeSet<String> = crate::plan::cost::runtime_members(text)
        .into_iter()
        .filter(|member| !helpers.contains_key(member) && is_wasm_bindgen_symbol(member))
        .collect();
    emit_wasm_bindgen_error(dcx, &wbg);
}

/// Whether `ty` crossing an external JS↔Rust entry boundary is guaranteed to be a JS primitive
/// or `undefined` (never a Rust aggregate/object that could enter `_boxes` / `_offset0_of` and
/// have an enumerable Symbol property observed via `assert.deepStrictEqual` or `{ ...obj }`).
fn is_box_sym_safe_boundary_ty(table: &TypeTable, ty: TypeId, is_wrapped_js_export: bool) -> bool {
    if table.is_zst(ty) {
        return true;
    }
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never,
        ) => true,
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if is_wrapped_js_export => matches!(
            table.get(table.peeled(*pointee)).map(|d| &d.kind),
            Some(TypeKind::Str)
        ),
        Some(TypeKind::Adt { .. }) if is_wrapped_js_export => table
            .get(peeled)
            .is_some_and(|d| d.candidate() == RepresentationCandidate::String),
        _ => false,
    }
}

/// Selects [`BoxSymMode::FastDirect`] iff the unit is an optimized single-unit bundle whose
/// externally visible entry points cannot pass or return any Rust aggregate/reference/opaque
/// object by identity (e.g. scalar/void/`#[js_export]` string-only entry points with no user JS
/// imports or `marshal_to_js` / async export bridges). Falls back conservatively to
/// [`BoxSymMode::NonEnumerable`] whenever any uncertainty exists.
fn select_box_sym_mode(opts: &Opts, total_units: usize, unit: &Unit<'_>) -> BoxSymMode {
    if !opts.is_optimized() || total_units != 1 || !unit.exports.is_empty() {
        return BoxSymMode::NonEnumerable;
    }
    let by_name: BTreeMap<&str, &LinkItem> = unit
        .items
        .iter()
        .map(|item| (item.name.as_str(), *item))
        .collect();
    let mut saw_verified_entry = false;
    for &item in &unit.items {
        if item.kind == ItemKind::Import && item.name.as_str() != SHIM_NAMESPACE {
            return BoxSymMode::NonEnumerable;
        }
        if let Some(body) = item.jir.body() {
            if matches!(
                body.semantic(),
                Some(BodySemantic::JsMarshalToJs | BodySemantic::JsExportOut)
            ) {
                return BoxSymMode::NonEnumerable;
            }
            if let Some(fn_body) = body.as_fn() {
                if fn_body.blocks.iter().any(|block| {
                    matches!(
                        &block.terminator,
                        Terminator::Call(call)
                            if matches!(
                                call.semantic,
                                CallSemantic::Host(HostPayload::Block(_) | HostPayload::Extern(_))
                            )
                    )
                }) {
                    return BoxSymMode::NonEnumerable;
                }
            }
        }
        let is_entry = item.linkage.is_exported()
            || item.linkage.is_root()
            || opts.link.roots.iter().any(|r| r == item.name.as_str())
            || unit.test_main == Some(item.name.as_str());
        if !is_entry {
            continue;
        }
        if item.kind != ItemKind::Fn {
            return BoxSymMode::NonEnumerable;
        }
        if item.linkage.is_exported()
            && matches!(
                ExportWireName::parse(export_name_of(item)),
                ExportWireName::Class { .. }
            )
        {
            return BoxSymMode::NonEnumerable;
        }
        let (fn_body, interns, is_wrapped_js_export) = if let (Some(fn_body), Some(interns)) =
            (item.jir.body().and_then(Body::as_fn), item.jir.interns())
        {
            (fn_body, interns, false)
        } else if item.debug_path.ends_with("(js_export wrapper)") {
            let prefix = format!("{}$rs", item.name.as_str());
            let mut inner_matches = item
                .refs
                .iter()
                .filter(|r| r.as_str().starts_with(&prefix))
                .filter_map(|r| by_name.get(r.as_str()).copied());
            let Some(inner) = inner_matches.next() else {
                return BoxSymMode::NonEnumerable;
            };
            if inner_matches.next().is_some() {
                return BoxSymMode::NonEnumerable;
            }
            let (Some(fn_body), Some(interns)) =
                (inner.jir.body().and_then(Body::as_fn), inner.jir.interns())
            else {
                return BoxSymMode::NonEnumerable;
            };
            if fn_body.semantic != BodySemantic::JsExport {
                return BoxSymMode::NonEnumerable;
            }
            (fn_body, interns, true)
        } else {
            return BoxSymMode::NonEnumerable;
        };
        if fn_body.signature.abi.spread.is_some() {
            return BoxSymMode::NonEnumerable;
        }
        let types = &interns.types;
        let all_safe = fn_body
            .signature
            .arguments
            .iter()
            .copied()
            .chain(std::iter::once(fn_body.signature.result))
            .all(|ty| is_box_sym_safe_boundary_ty(types, ty, is_wrapped_js_export));
        if !all_safe {
            return BoxSymMode::NonEnumerable;
        }
        saw_verified_entry = true;
    }
    if saw_verified_entry {
        BoxSymMode::FastDirect
    } else {
        BoxSymMode::NonEnumerable
    }
}

fn prepare_inline_runtime(
    dcx: &Sink,
    opts: &Opts,
    box_sym_mode: BoxSymMode,
    renamed: &mut [LinkItem],
    wide_bv_js: &mut String,
    classes_js: &mut String,
    extra_tails: &[&str],
) -> Option<String> {
    let mut members = BTreeSet::new();
    for item in renamed.iter() {
        members.extend(crate::plan::cost::runtime_members(&item.js));
    }
    members.extend(crate::plan::cost::runtime_members(wide_bv_js));
    members.extend(crate::plan::cost::runtime_members(classes_js));
    for tail in extra_tails {
        members.extend(crate::plan::cost::runtime_members(tail));
    }
    if members.is_empty() {
        return None;
    }

    let helpers = crate::plan::cost::helper_bytes();
    let (direct, external): (BTreeSet<_>, BTreeSet<_>) = members
        .into_iter()
        .partition(|member| helpers.contains_key(member));
    if !external.is_empty() {
        let (wbg, other): (BTreeSet<_>, BTreeSet<_>) = external
            .into_iter()
            .partition(|member| is_wasm_bindgen_symbol(member));
        emit_wasm_bindgen_error(dcx, &wbg);
        if !other.is_empty() {
            let missing: Vec<&str> = other.iter().map(String::as_str).collect();
            dcx.err(format!(
                "rustc_codegen_js: `js-runtime=inline` cannot supply external runtime members ({}); \
                 use `js-runtime=external` or `js-runtime=none`",
                missing.join(", ")
            ));
        }
    }
    if direct.is_empty() {
        return None;
    }

    let minify_runtime = opts.link.minify != crate::opts::MinifyMode::Off;
    if minify_runtime {
        let has_bare = renamed
            .iter()
            .any(|item| has_bare_rt_ref(&item.js, &direct))
            || has_bare_rt_ref(wide_bv_js, &direct)
            || has_bare_rt_ref(classes_js, &direct)
            || extra_tails
                .iter()
                .any(|tail| has_bare_rt_ref(tail, &direct));
        if !has_bare {
            let mut program_idents: HashSet<String> = HashSet::new();
            for item in renamed.iter() {
                collect_idents_into(&item.js, &mut program_idents);
            }
            collect_idents_into(wide_bv_js, &mut program_idents);
            collect_idents_into(classes_js, &mut program_idents);
            for tail in extra_tails {
                collect_idents_into(tail, &mut program_idents);
            }
            return match crate::runtime_emit::emit_inline_direct_prelude_with_box_sym(
                &direct,
                &program_idents,
                box_sym_mode,
            ) {
                Ok(prelude) if !prelude.source.is_empty() => {
                    for item in renamed.iter_mut() {
                        rewrite_rt_member_calls_in_item(item, &prelude.member_idents);
                    }
                    *wide_bv_js = rewrite_rt_member_calls_str(wide_bv_js, &prelude.member_idents);
                    *classes_js = rewrite_rt_member_calls_str(classes_js, &prelude.member_idents);
                    Some(prelude.source)
                }
                Ok(_) => None,
                Err(err) => {
                    dcx.err(format!("rustc_codegen_js: {err}"));
                    None
                }
            };
        }
    }

    match crate::runtime_emit::emit_minimal_shim_with_options(
        &direct,
        RuntimeFormat::InlinePrelude,
        RuntimeBundleOptions {
            minify: minify_runtime,
            box_sym_mode,
        },
    ) {
        Ok(prelude) if !prelude.is_empty() => Some(prelude),
        Ok(_) => None,
        Err(err) => {
            dcx.err(format!("rustc_codegen_js: {err}"));
            None
        }
    }
}

fn prepend_prelude(prelude: &str, text: &mut String, starts: &mut [u32]) {
    let prelude_lines = prelude.bytes().filter(|&b| b == b'\n').count() as u32;
    for start in starts {
        *start += prelude_lines;
    }
    let mut combined = String::with_capacity(prelude.len() + text.len());
    combined.push_str(prelude);
    combined.push_str(text);
    *text = combined;
}

fn collect_idents_into(source: &str, out: &mut HashSet<String>) {
    crate::jslex::for_each_non_trivia_token(source, |tok, text| {
        if tok.kind == TokenKind::Ident && !out.contains(text) {
            out.insert(text.to_owned());
        }
    });
}

fn is_mutation_punct(punct: &str) -> bool {
    matches!(
        punct,
        "=" | "+="
            | "-="
            | "*="
            | "/="
            | "%="
            | "**="
            | "|="
            | "&="
            | "^="
            | "<<="
            | ">>="
            | ">>>="
            | "&&="
            | "||="
            | "??="
            | "++"
            | "--"
    )
}

fn is_property_or_key_ident(source: &str, tokens: &[crate::jslex::Token], idx: usize) -> bool {
    let prev = idx.checked_sub(1).map(|i| tokens[i]);
    if prev.is_some_and(|p| p.kind == TokenKind::Punct && matches!(p.text(source), "." | "?.")) {
        return true;
    }
    let next = tokens.get(idx + 1);
    prev.is_some_and(|p| p.kind == TokenKind::Punct && matches!(p.text(source), "{" | ","))
        && next.is_some_and(|n| n.kind == TokenKind::Punct && n.text(source) == ":")
}

/// Returns `true` if `source` contains any lexical `__rt` identifier that cannot be safely
/// rewritten as a direct `__rt.<known_direct_member>` read (for example, bare `__rt`, `__rt[k]`,
/// `__rt?.foo`, `__rt.unknown`, `__rt.foo = ...`, `delete __rt.foo`, or multi-line `__rt\n.foo`).
fn has_bare_rt_ref(source: &str, direct: &BTreeSet<String>) -> bool {
    if !source.contains("__rt") {
        return false;
    }
    let mut tokens = Vec::with_capacity(source.len() / 6);
    crate::jslex::for_each_non_trivia_token(source, |tok, _| tokens.push(tok));

    for (idx, tok) in tokens.iter().enumerate() {
        if tok.kind != TokenKind::Ident || tok.text(source) != "__rt" {
            continue;
        }
        if is_property_or_key_ident(source, &tokens, idx) {
            // `globalThis.__rt` / `globalThis?.__rt` is scanned by `runtime_shim` as a runtime
            // reference; fall back rather than omitting `const __rt` / leaving it unrewritten.
            let is_global_this_rt = idx >= 2
                && tokens[idx - 1].kind == TokenKind::Punct
                && matches!(tokens[idx - 1].text(source), "." | "?.")
                && tokens[idx - 2].kind == TokenKind::Ident
                && tokens[idx - 2].text(source) == "globalThis"
                && !is_property_or_key_ident(source, &tokens, idx - 2);
            if is_global_this_rt {
                return true;
            }
            continue;
        }
        let prev_mutates = idx.checked_sub(1).is_some_and(|i| {
            let p = tokens[i];
            (p.kind == TokenKind::Ident && p.text(source) == "delete")
                || (p.kind == TokenKind::Punct && matches!(p.text(source), "++" | "--"))
        });
        if prev_mutates {
            return true;
        }
        let Some(dot) = tokens.get(idx + 1) else {
            return true;
        };
        let Some(member) = tokens.get(idx + 2) else {
            return true;
        };
        if dot.kind != TokenKind::Punct
            || dot.text(source) != "."
            || member.kind != TokenKind::Ident
            || !direct.contains(member.text(source))
        {
            return true;
        }
        if crate::jslex::contains_line_terminator(&source[tok.start..member.end]) {
            return true;
        }
        let next_mutates = tokens
            .get(idx + 3)
            .is_some_and(|n| n.kind == TokenKind::Punct && is_mutation_punct(n.text(source)));
        if next_mutates {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy)]
struct ColReplacement {
    line: u32,
    start: u32,
    end: u32,
    replacement_len: u32,
}

fn collect_rt_member_spans<'a>(
    source: &str,
    member_idents: &'a BTreeMap<String, String>,
) -> Vec<(usize, usize, &'a str)> {
    if !source.contains("__rt") || member_idents.is_empty() {
        return Vec::new();
    }
    let mut tokens = Vec::with_capacity(source.len() / 6);
    crate::jslex::for_each_non_trivia_token(source, |tok, _| tokens.push(tok));

    let mut spans = Vec::new();
    let mut idx = 0usize;
    while idx < tokens.len() {
        let tok = tokens[idx];
        if tok.kind == TokenKind::Ident
            && tok.text(source) == "__rt"
            && !is_property_or_key_ident(source, &tokens, idx)
        {
            if let (Some(dot), Some(member)) = (tokens.get(idx + 1), tokens.get(idx + 2)) {
                if dot.kind == TokenKind::Punct
                    && dot.text(source) == "."
                    && member.kind == TokenKind::Ident
                    && !crate::jslex::contains_line_terminator(&source[tok.start..member.end])
                {
                    if let Some(mangled) = member_idents.get(member.text(source)) {
                        spans.push((tok.start, member.end, mangled.as_str()));
                        idx += 3;
                        continue;
                    }
                }
            }
        }
        idx += 1;
    }
    spans
}

fn rewrite_rt_member_calls_str(source: &str, member_idents: &BTreeMap<String, String>) -> String {
    let spans = collect_rt_member_spans(source, member_idents);
    if spans.is_empty() {
        return source.to_owned();
    }
    let mut out = String::with_capacity(source.len());
    let mut cursor = 0usize;
    for (start, end, mangled) in spans {
        out.push_str(&source[cursor..start]);
        out.push_str(mangled);
        cursor = end;
    }
    out.push_str(&source[cursor..]);
    out
}

fn rewrite_rt_member_calls_in_item(item: &mut LinkItem, member_idents: &BTreeMap<String, String>) {
    let spans = collect_rt_member_spans(&item.js, member_idents);
    if spans.is_empty() {
        return;
    }
    let source = &item.js;
    let mut out = String::with_capacity(source.len());
    let mut output_cursor = 0usize;
    let mut scan_cursor = 0usize;
    let mut line = 0u32;
    let mut col = 0u32;
    let track_map = !item.map.segments.is_empty();
    let mut replacements = if track_map {
        Vec::with_capacity(spans.len())
    } else {
        Vec::new()
    };

    for (start_byte, end_byte, mangled) in spans {
        if track_map {
            advance_utf16_pos(&source[scan_cursor..start_byte], &mut line, &mut col);
            let start_col = col;
            advance_utf16_pos(&source[start_byte..end_byte], &mut line, &mut col);
            scan_cursor = end_byte;
            replacements.push(ColReplacement {
                line,
                start: start_col,
                end: col,
                replacement_len: mangled.encode_utf16().count() as u32,
            });
        }
        out.push_str(&source[output_cursor..start_byte]);
        out.push_str(mangled);
        output_cursor = end_byte;
    }
    out.push_str(&source[output_cursor..]);
    item.js = out;

    if track_map {
        for segment in &mut item.map.segments {
            segment.col = adjust_column(segment.line, segment.col, &replacements);
        }
    }
}

fn advance_utf16_pos(text: &str, line: &mut u32, col: &mut u32) {
    for ch in text.chars() {
        if ch == '\n' {
            *line += 1;
            *col = 0;
        } else {
            *col += ch.len_utf16() as u32;
        }
    }
}

fn adjust_column(line: u32, original: u32, replacements: &[ColReplacement]) -> u32 {
    let first = replacements.partition_point(|r| r.line < line);
    let mut delta = 0i64;
    for replacement in &replacements[first..] {
        if replacement.line != line {
            break;
        }
        let start = i64::from(replacement.start);
        let end = i64::from(replacement.end);
        let replacement_len = i64::from(replacement.replacement_len);
        let orig = i64::from(original);
        if orig < start {
            break;
        }
        if orig >= end {
            delta += replacement_len - (end - start);
            continue;
        }
        let within = (orig - start).min(replacement_len);
        return u32::try_from(start + delta + within)
            .expect("a generated column stays nonnegative");
    }
    u32::try_from(i64::from(original) + delta).expect("a generated column stays nonnegative")
}

pub(super) fn root_identity(item: &LinkItem) -> String {
    match item.jir.summary().and_then(|summary| summary.key.item) {
        Some(item) => format!(
            "rust:{:016x}:{:016x}:{:032x}",
            item.definition.crate_id, item.definition.local_hash, item.instantiation
        ),
        None => format!("export:{}", item.name),
    }
}

fn test_main_export(opts: &Opts, unit: &Unit<'_>) -> Option<String> {
    if !opts.is_esm() {
        return None;
    }
    let main_sym = unit.test_main?;
    let already_exports_main = main_sym == "main"
        || unit.items.iter().any(|item| {
            (item.linkage.is_exported() && export_name_of(item) == "main")
                || item.js.contains("export function main(")
        });
    if already_exports_main {
        return None;
    }
    Some(format!(
        "export function main() {{ return {main_sym}(); }}\n"
    ))
}

fn artifact_records(
    dcx: &Sink,
    opts: &Opts,
    unit: &Unit<'_>,
    text: &str,
    renames: &BTreeMap<String, String>,
    sidecars: &[EmittedSidecar],
    synthesized_test_main: bool,
) -> BTreeMap<String, Artifact> {
    let mut artifacts = BTreeMap::new();
    let UnitDest::File(path) = &unit.dest else {
        return artifacts;
    };
    let file = match ArtifactPath::from_file_name(path) {
        Ok(file) => file,
        Err(_) => {
            dcx.err("artifact output needs a UTF-8 file name");
            return artifacts;
        }
    };
    let mut program = Artifact::new(ArtifactKind::Program, text.as_bytes());
    // Every compiler-generated import stores its module specifier as the item's debug path.
    // This holds for extern imports, DOM imports, the runtime, and cross-chunk imports.
    for item in &unit.items {
        if item.kind == ItemKind::Import {
            program.imports.insert(item.debug_path.clone(), None);
        } else {
            program.items.insert(root_identity(item));
        }
        if item.linkage.is_exported() {
            match ExportWireName::parse(export_name_of(item)) {
                ExportWireName::Class {
                    is_default: true, ..
                }
                | ExportWireName::DefaultItem(_) => {
                    program.exports.insert("default".to_owned());
                }
                ExportWireName::Class {
                    name,
                    is_default: false,
                    ..
                } => {
                    program.exports.insert(name.to_owned());
                }
                ExportWireName::Plain(_) => {
                    program.exports.insert(
                        renames
                            .get(item.name.as_str())
                            .cloned()
                            .unwrap_or_else(|| item.name.to_string()),
                    );
                }
            }
        }
        if unit.exports.contains(&item.name) {
            program.exports.insert(
                renames
                    .get(item.name.as_str())
                    .cloned()
                    .unwrap_or_else(|| item.name.to_string()),
            );
        }
    }
    if synthesized_test_main {
        program.exports.insert("main".to_owned());
    }
    for spec in collect_dynamic_relative_imports(text) {
        program.imports.entry(spec).or_insert(None);
    }
    if opts.runtime_mode() != RuntimeMode::Inline {
        let members = crate::plan::cost::runtime_members(text);
        if !members.is_empty() {
            let helpers = crate::plan::cost::helper_bytes();
            let (direct, external): (BTreeSet<_>, BTreeSet<_>) = members
                .into_iter()
                .partition(|member| helpers.contains_key(member));
            program.runtime = Some(RuntimeRequirement {
                module: opts.esm_shim_module().map(str::to_owned),
                source_sha256: crate::plan::cost::runtime_source_sha256(),
                closure: crate::plan::cost::helper_closure(&direct),
                direct,
                external,
                artifact: None,
            });
        }
    }
    for sidecar in sidecars {
        match sidecar.kind {
            SidecarKind::SourceMap => {
                program.source_map = Some(sidecar.file_name.as_str().to_owned());
            }
            SidecarKind::Declarations => {
                program.declarations = Some(sidecar.file_name.as_str().to_owned());
            }
        }
        artifacts.insert(
            sidecar.file_name.as_str().to_owned(),
            Artifact::new(sidecar.kind.artifact_kind(), &sidecar.bytes),
        );
    }
    artifacts.insert(file.into_string(), program);
    artifacts
}

/// Scans emitted JavaScript for static relative dynamic imports (`import("./<file>")` or
/// `import('./<file>')`) so `ArtifactManifest` binds dynamically loaded chunks automatically.
fn collect_dynamic_relative_imports(text: &str) -> BTreeSet<String> {
    #[derive(Clone, Copy)]
    enum State<'a> {
        Idle,
        AfterImport,
        AfterOpenParen,
        AfterSpecifier(&'a str),
    }

    let mut out = BTreeSet::new();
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
    out
}

/// The `import * as __rt from "..."` an ES module program calls the runtime shim through.
///
/// Synthesized here rather than by codegen, because it belongs to the program and not to any one
/// item: an item's own JavaScript is byte for byte the same in both module modes, which is what
/// keeps `js-modules` out of the options every object in a program must agree on.
///
/// It is deliberately not a root. `refs` already reports `__rt` for every `__rt.foo(...)` call in
/// the program — [`crate::jsast::visit_idents`] walks the object of a member expression — so the
/// reachability pass keeps this item exactly when something uses the shim, and drops it when
/// nothing does.
pub(super) fn shim_import(opts: &Opts, shim_module: &str) -> LinkItem {
    let source = shim_module.to_owned();
    let decl = jsast::import_namespace(SHIM_NAMESPACE, source.clone());
    let style = match opts.link.minify.is_enabled() {
        true => jsast::Style::Compact,
        false => jsast::Style::Readable,
    };
    let name = JsName::new(SHIM_NAMESPACE.to_owned());
    LinkItem {
        name: name.clone(),
        kind: ItemKind::Import,
        js: jsast::program_to_string_with_str_repr(
            std::slice::from_ref(&decl),
            style,
            opts.link.ecma_target,
            opts.link.str_repr,
        ),
        refs: Default::default(),
        zombies: Vec::new(),
        linkage: Linkage::fixed(name),
        debug_path: source,
        crate_name: "generated".to_owned(),
        order: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    }
}

pub(super) fn export_name_of(item: &LinkItem) -> &str {
    item.linkage
        .fixed_name_str()
        .unwrap_or_else(|| item.name.as_str())
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum DefaultExport<'a> {
    Class(&'a str),
    Item {
        local_ident: &'a str,
        local_name: &'a str,
    },
}

impl<'a> DefaultExport<'a> {
    fn local_binding(self) -> &'a str {
        match self {
            Self::Class(class_name) => class_name,
            Self::Item { local_ident, .. } => local_ident,
        }
    }

    fn display_name(self) -> &'a str {
        match self {
            Self::Class(class_name) => class_name,
            Self::Item { local_name, .. } => local_name,
        }
    }

    fn conflict_key(self) -> (bool, &'a str) {
        (matches!(self, Self::Class(_)), self.display_name())
    }
}

fn record_default_export<'a>(
    dcx: &Sink,
    unit_label: &str,
    default_export: &mut Option<DefaultExport<'a>>,
    reported_conflicts: &mut BTreeSet<(bool, &'a str)>,
    candidate: DefaultExport<'a>,
) {
    match *default_export {
        None => *default_export = Some(candidate),
        Some(prev) if prev == candidate => {}
        Some(prev) => {
            if reported_conflicts.insert(candidate.conflict_key()) {
                dcx.err(format!(
                    "duplicate default export in `{unit_label}`: both `{}` and `{}` are marked \
                     `#[js_export(default)]`",
                    prev.display_name(),
                    candidate.display_name(),
                ));
            }
        }
    }
}

/// The trailing `export { .. };` naming the items the module exposes. Empty in script mode (except
/// attaching `globalThis.<name>` for a default-exported free function when unambiguous).
///
/// One clause at the end rather than an `export` keyword on each declaration, for the same reason
/// the import is synthesized here: an item's text must not depend on the module mode.
///
/// An item the program exposes to its host keeps its exact name, so minification never reaches it.
/// A name another chunk imports is a different case: it is internal to the program and gets
/// shortened like any other, so the clause is written out of `renames` rather than out of the
/// items, which is what makes the two ends of a cross-chunk import agree.
fn export_clause(
    dcx: &Sink,
    opts: &Opts,
    unit: &Unit<'_>,
    renames: &BTreeMap<String, String>,
) -> String {
    let mut names: BTreeSet<&str> = BTreeSet::new();
    let mut default_export: Option<DefaultExport<'_>> = None;
    let mut reported_conflicts: BTreeSet<(bool, &str)> = BTreeSet::new();

    for item in &unit.items {
        if !item.linkage.is_exported() {
            continue;
        }
        match ExportWireName::parse(export_name_of(item)) {
            ExportWireName::Class {
                name,
                is_default: true,
                ..
            } => {
                record_default_export(
                    dcx,
                    &unit.label,
                    &mut default_export,
                    &mut reported_conflicts,
                    DefaultExport::Class(name),
                );
            }
            ExportWireName::Class {
                name,
                is_default: false,
                ..
            } => {
                names.insert(name);
            }
            ExportWireName::DefaultItem(local_name) => {
                let exported = item.name.as_str();
                let local_ident = renames.get(exported).map_or(exported, String::as_str);
                record_default_export(
                    dcx,
                    &unit.label,
                    &mut default_export,
                    &mut reported_conflicts,
                    DefaultExport::Item {
                        local_ident,
                        local_name,
                    },
                );
            }
            ExportWireName::Plain(_) => {
                let exported = item.name.as_str();
                names.insert(renames.get(exported).map_or(exported, String::as_str));
            }
        }
    }

    if !opts.is_esm() {
        if let Some(DefaultExport::Item {
            local_ident,
            local_name,
        }) = default_export
        {
            if !names.contains(local_name) {
                return match opts.link.minify.is_enabled() {
                    true => format!(
                        "if(typeof globalThis!==\"undefined\")globalThis.{local_name}={local_ident};\n"
                    ),
                    false => format!(
                        "if (typeof globalThis !== \"undefined\") globalThis.{local_name} = {local_ident};\n"
                    ),
                };
            }
        }
        return String::new();
    }

    for exported in &unit.exports {
        names.insert(
            renames
                .get(exported.as_str())
                .map_or(exported.as_str(), String::as_str),
        );
    }
    let default_spec = default_export.map(|def| format!("{} as default", def.local_binding()));
    let mut specs: Vec<&str> = names.into_iter().collect();
    if let Some(spec) = default_spec.as_deref() {
        specs.push(spec);
    }
    if specs.is_empty() {
        return String::new();
    }
    match opts.link.minify.is_enabled() {
        true => format!("export{{{}}};\n", specs.join(",")),
        false => format!("export {{ {} }};\n", specs.join(", ")),
    }
}

/// Warns about a fixed name a minified local could shadow.
///
/// A fixed name keeps its exact spelling, so it is the one kind of name in a minified program that
/// the local renamer cannot see and therefore cannot avoid. It only avoids the identifiers a
/// function *mentions*: a function that calls `counter_clicked` will never name a local that, but a
/// function that does not call it could — if the name were short enough for the allocator to reach,
/// which for anything past three characters it never is (that needs more than 3445 distinct locals
/// in one function). So the hazard is real only for a very short `#[no_mangle]` name, and saying so
/// is better than silently narrowing what the flag may be used on. `names.rs` documents the same
/// hazard for readable local names, which have had it all along.
fn warn_short_fixed_names(dcx: &Sink, items: &[&LinkItem]) {
    let mut warned: BTreeSet<&str> = BTreeSet::new();
    for item in items {
        let Some(name) = item.linkage.fixed_name_str() else {
            continue;
        };
        if name.len() <= 3 && !name.starts_with('$') && warned.insert(name) {
            dcx.warn(format!(
                "`{name}` keeps its exact name and is short enough that \
                 `-Cllvm-args=js-minify=on` could give a local the same one; rename it or drop \
                 the minification"
            ));
        }
    }
}

/// Writes the `.map` beside the program and returns both the trailing comment and the in-memory
/// sidecar bytes for artifact hashing.
///
/// The comment goes last, as the format requires, and a finished program carries no `rcgjs` footer
/// for it to collide with — the footer belongs to object files, which never get a map because
/// nothing steps through an intermediate.
fn write_source_map(
    dcx: &Sink,
    sources: &BTreeMap<String, String>,
    path: &Path,
    program: &str,
    items: &[&LinkItem],
    starts: &[u32],
) -> Option<(String, EmittedSidecar)> {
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

    let json = crate::sourcemap::build(sources, program, items, starts, &file);
    if let Err(err) = fs::write(&map_path, json.as_bytes()) {
        dcx.err(format!("error writing `{}`: {err}", map_path.display()));
        return None;
    }
    let comment = format!("//# sourceMappingURL={map_name}\n");
    Some((
        comment,
        EmittedSidecar {
            kind: SidecarKind::SourceMap,
            file_name: map_name,
            bytes: json.into_bytes(),
        },
    ))
}

/// Writes the `.d.ts` / `.d.mts` declaration sidecar beside `path` and returns its in-memory
/// bytes for artifact hashing.
fn write_declarations(dcx: &Sink, path: &Path, unit: &Unit<'_>) -> Option<EmittedSidecar> {
    let dts_path = dts_path_for(path);
    let file_name = match ArtifactPath::from_file_name(&dts_path) {
        Ok(name) => name,
        Err(err) => {
            dcx.err(format!(
                "cannot write declarations for `{}`: {err}",
                dts_path.display()
            ));
            return None;
        }
    };
    let contents = crate::dts::module_dts(&unit.label, &unit.items);
    if let Err(err) = fs::write(&dts_path, contents.as_bytes()) {
        dcx.err(format!("error writing `{}`: {err}", dts_path.display()));
        return None;
    }
    Some(EmittedSidecar {
        kind: SidecarKind::Declarations,
        file_name,
        bytes: contents.into_bytes(),
    })
}

/// Declaration sidecar path for a printed program or chunk (`*.mjs` → `*.d.mts`, else `*.d.ts`).
fn dts_path_for(program_path: &Path) -> PathBuf {
    match program_path.extension().and_then(|ext| ext.to_str()) {
        Some("mjs") => program_path.with_extension("d.mts"),
        _ => program_path.with_extension("d.ts"),
    }
}

/// Weak fallback symbol name expected by `getrandom` 0.3 & 0.4 (`getrandom_backend="custom"`).
const GETRANDOM_V03_CUSTOM: &str = "__getrandom_v03_custom";
/// Weak fallback symbol name expected by `getrandom` 0.2 (`features = ["custom"]`).
const GETRANDOM_V02_CUSTOM: &str = "__getrandom_custom";

/// Installs weak fallback shims for well-known ecosystem foreign Rust hooks (`getrandom` 0.2 and
/// 0.3/0.4) when referenced in the link graph and not already defined by any linked crate.
///
/// User-defined overrides (e.g. `getrandom::register_custom_getrandom!` or an explicit
/// `#[no_mangle] pub unsafe extern "Rust" fn __getrandom_v03_custom`) always win cleanly because
/// this check only inserts when `!table.contains_key(symbol)`. Installed items have internal
/// linkage and no JIR body, so:
/// - unused hooks are tree-shaken to zero bytes;
/// - callers keep tagged `Result<(), getrandom::Error>` ABI (`EnumRepr::Tag`) at the foreign
///   boundary across all optimization levels;
/// - referencing `SHIM_NAMESPACE` (`__rt`) ensures external ESM runtime imports stay live when
///   `js_getrandom_bytes` is the only runtime helper used.
pub(super) fn insert_weak_fallbacks(table: &mut BTreeMap<JsName, LinkItem>, opts: &Opts) {
    let compact = opts.link.minify.is_enabled();
    let specs: [(&str, &str, &str); 2] = [
        (
            GETRANDOM_V03_CUSTOM,
            "function __getrandom_v03_custom(a,b){const c=__rt.js_getrandom_bytes(a,b);return c===0?{TAG:\"Ok\",_0:void 0}:{TAG:\"Err\",_0:{_0:c}}}\n",
            "\nfunction __getrandom_v03_custom(dest, len) {\n  const err = __rt.js_getrandom_bytes(dest, len);\n  return err === 0 ? { TAG: \"Ok\", _0: undefined } : { TAG: \"Err\", _0: { _0: err } };\n}\n",
        ),
        (
            GETRANDOM_V02_CUSTOM,
            "function __getrandom_custom(a,b){return __rt.js_getrandom_bytes(a,b)}\n",
            "\nfunction __getrandom_custom(dest, len) {\n  return __rt.js_getrandom_bytes(dest, len);\n}\n",
        ),
    ];

    for (symbol, compact_js, readable_js) in specs {
        if table.contains_key(symbol) {
            continue;
        }
        let referenced = table.values().any(|item| item.refs.contains(symbol));
        if !referenced {
            continue;
        }
        let name = JsName::new(symbol.to_owned());
        table.insert(
            name.clone(),
            LinkItem {
                name,
                kind: ItemKind::Fn,
                js: if compact {
                    compact_js.to_owned()
                } else {
                    readable_js.to_owned()
                },
                refs: BTreeSet::from([JsName::new(SHIM_NAMESPACE.to_owned())]),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: format!("mires weak fallback for `{symbol}`"),
                crate_name: "generated".to_owned(),
                order: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: Default::default(),
            },
        );
    }
}

/// Stands in for every function a reachable item calls that no item defines.
///
/// rustc's monomorphization collector walks *mono-reachable* blocks: it folds the switch conditions
/// that are constant once the instance is known and never descends into a block the fold proves
/// dead. `core` is full of those — every `assert_unsafe_precondition!` compiles to
/// `if false { precondition_check(..) }` in a release build — so the collector deliberately does
/// not produce the callee, while this backend, which emits blocks rather than pruning them, still
/// prints the call.
///
/// The call is unreachable, so any body would do; a body that throws is the one that keeps the
/// property worth having, namely that a *reachable* call to a function the collector never produced
/// says so, loudly, at the point of the mistake instead of as a bare `ReferenceError`.
pub(crate) fn stub_missing(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
) -> Vec<LinkItem> {
    let mut missing: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    for name in reachable {
        let Some(item) = table.get(name) else {
            continue;
        };
        for referenced in &item.refs {
            // The namer's 16-hex `$h` suffix is what makes an identifier certainly an item's
            // name rather than a local, a property or a JavaScript builtin. See `naming.rs`.
            if table.contains_key(referenced)
                || !is_namer_name(referenced.as_str())
                || missing.contains_key(referenced)
            {
                continue;
            }
            let js = format!(
                "\nfunction {name}() {{\n  throw new Error(\"rustc_codegen_js: `{name}` was \
                 never codegenned; the monomorphization collector proved every call to it \
                 unreachable\");\n}}\n",
                name = referenced.as_str(),
            );
            missing.insert(
                referenced.clone(),
                LinkItem {
                    name: referenced.clone(),
                    kind: ItemKind::Fn,
                    js,
                    refs: Default::default(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: format!("stub for `{}`", referenced.as_str()),
                    crate_name: "generated".to_owned(),
                    order: None,
                    map: ItemMap::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: Default::default(),
                    jir: Default::default(),
                },
            );
        }
    }
    missing.into_values().collect()
}

/// Like [`stub_missing`], but reports an actionable link error instead of emitting a silent
/// runtime stub whenever any unresolved reference matches [`is_wasm_bindgen_symbol`].
pub(crate) fn stub_missing_checked(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
) -> Vec<LinkItem> {
    let mut wbg_missing: BTreeSet<String> = BTreeSet::new();
    for name in reachable {
        let Some(item) = table.get(name) else {
            continue;
        };
        for referenced in &item.refs {
            if !table.contains_key(referenced) && is_wasm_bindgen_symbol(referenced.as_str()) {
                wbg_missing.insert(referenced.as_str().to_owned());
            }
        }
    }
    let mut stubs = Vec::new();
    for stub in stub_missing(table, reachable) {
        if is_wasm_bindgen_symbol(stub.name.as_str()) {
            wbg_missing.insert(stub.name.as_str().to_owned());
        } else {
            stubs.push(stub);
        }
    }
    emit_wasm_bindgen_error(dcx, &wbg_missing);
    stubs
}

/// Whether `name` has the exact readable-name hash shape produced by `backend::naming`.
///
/// Checking for the substring `$h` is insufficient: physicalized locals such as `$v4$high` and
/// `acc$high` contain it too. Native versions retain the source hash and append `$n1`, optionally
/// followed by the collision suffix selected by `versions`.
pub(crate) fn is_namer_name(name: &str) -> bool {
    const HASH_DIGITS: usize = 16;

    if name.starts_with('$') {
        return false;
    }
    let Some((stem, rest)) = name.rsplit_once("$h") else {
        return false;
    };
    if stem.is_empty() || rest.len() < HASH_DIGITS {
        return false;
    }
    let Some(hash) = rest.as_bytes().get(..HASH_DIGITS) else {
        return false;
    };
    if !hash.iter().all(u8::is_ascii_hexdigit) {
        return false;
    }

    let suffix = &rest[HASH_DIGITS..];
    if suffix.is_empty() {
        return true;
    }
    let Some(version_and_collision) = suffix.strip_prefix("$n") else {
        return false;
    };
    let mut parts = version_and_collision.split('$');
    let Some(version) = parts.next() else {
        return false;
    };
    if version.is_empty() || !version.bytes().all(|byte| byte.is_ascii_digit()) {
        return false;
    }
    parts.all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use mires_jsast::dts::{try_encode_class_export, try_encode_default_export, ClassExportOp};

    use crate::opts::{EsmConfig, LinkOpts, ModuleConfig, OptimizerConfig, RuntimeDelivery};

    fn make_exported_fn(name: String, js: String) -> LinkItem {
        LinkItem {
            name: JsName::new(name.clone()),
            kind: ItemKind::Fn,
            js,
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::exported(JsName::new(name.clone())),
            debug_path: name,
            crate_name: "demo".to_owned(),
            order: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "jsc-link-{tag}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn default_export_fn_emits_esm_minified_script_and_manifest_exports() {
        let dir = temp_dir("default-fn");
        let sym = try_encode_default_export("greet").unwrap();
        let default_fn = make_exported_fn(
            sym.clone(),
            format!("function {sym}(who) {{ return \"hi \" + who; }}\n"),
        );
        let helper_fn = make_exported_fn(
            "helper".to_owned(),
            "function helper() { return 7; }\n".to_owned(),
        );

        let esm_path = dir.join("entry.mjs");
        let esm_opts = Opts::from_link(LinkOpts {
            module: ModuleConfig::Esm(EsmConfig::default()),
            runtime: RuntimeDelivery::None,
            ..LinkOpts::default()
        });
        let dcx = Sink::new();
        let unit = Unit {
            label: "entry".to_owned(),
            dest: UnitDest::File(esm_path.clone()),
            items: vec![&default_fn, &helper_fn],
            exports: BTreeSet::new(),
            entry: None,
            test_main: None,
        };
        let printed = print_units_with_opts(&dcx, &esm_opts, &BTreeMap::new(), &[unit], false);
        assert_eq!(dcx.errors(), 0);
        let esm_text = &printed[0].text;
        assert!(
            esm_text.contains("export { helper, __mires_default$greet as default };\n"),
            "{esm_text}"
        );
        assert_eq!(
            printed[0].artifacts["entry.mjs"].exports,
            BTreeSet::from(["default".to_owned(), "helper".to_owned()])
        );
        fs::write(&esm_path, esm_text).expect("write esm");

        // Minified ESM keeps valid `as default` syntax.
        let min_path = dir.join("entry.min.mjs");
        let min_opts = Opts::from_link(LinkOpts {
            module: ModuleConfig::Esm(EsmConfig::default()),
            runtime: RuntimeDelivery::None,
            minify: crate::opts::MinifyMode::All,
            ..LinkOpts::default()
        });
        let dcx_m = Sink::new();
        let min_unit = Unit {
            label: "entry".to_owned(),
            dest: UnitDest::File(min_path.clone()),
            items: vec![&default_fn, &helper_fn],
            exports: BTreeSet::new(),
            entry: None,
            test_main: None,
        };
        let min_printed =
            print_units_with_opts(&dcx_m, &min_opts, &BTreeMap::new(), &[min_unit], false);
        assert_eq!(dcx_m.errors(), 0);
        let min_text = &min_printed[0].text;
        assert!(
            min_text.contains("export{helper,__mires_default$greet as default};\n"),
            "{min_text}"
        );
        fs::write(&min_path, min_text).expect("write min esm");

        let runner = dir.join("check.mjs");
        fs::write(
            &runner,
            "\
import assert from 'node:assert';
import greet, { helper } from './entry.mjs';
import greetMin, { helper as helperMin } from './entry.min.mjs';
assert.strictEqual(greet('world'), 'hi world');
assert.strictEqual(helper(), 7);
assert.strictEqual(greetMin('min'), 'hi min');
assert.strictEqual(helperMin(), 7);
",
        )
        .expect("write runner");
        let out = Command::new("node").arg(&runner).output().expect("node");
        assert!(
            out.status.success(),
            "node ESM default fn failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );

        // Script mode attaches globalThis.<local_name> without emitting ESM export syntax.
        let script_opts = Opts::from_link(LinkOpts {
            module: ModuleConfig::Script,
            runtime: RuntimeDelivery::None,
            ..LinkOpts::default()
        });
        let dcx_s = Sink::new();
        let script_unit = Unit {
            label: "entry".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&default_fn, &helper_fn],
            exports: BTreeSet::new(),
            entry: None,
            test_main: None,
        };
        let script_printed = print_units_with_opts(
            &dcx_s,
            &script_opts,
            &BTreeMap::new(),
            &[script_unit],
            false,
        );
        assert_eq!(dcx_s.errors(), 0);
        let script_text = &script_printed[0].text;
        assert!(!script_text.contains("export "), "{script_text}");
        assert!(
            script_text.contains("globalThis.greet = __mires_default$greet;"),
            "{script_text}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_export_class_emits_clean_class_esm_script_and_manifest_exports() {
        let dir = temp_dir("default-cls");
        let wire_cls = try_encode_default_export("App").unwrap();
        let drop_sym = try_encode_class_export(&wire_cls, ClassExportOp::Drop).unwrap();
        let ctor_sym = try_encode_class_export(&wire_cls, ClassExportOp::Ctor).unwrap();
        let get_sym = try_encode_class_export(&wire_cls, ClassExportOp::Method("value")).unwrap();
        let from_sym =
            try_encode_class_export(&wire_cls, ClassExportOp::StaticCtor("fromZero")).unwrap();

        let state = LinkItem {
            name: JsName::new("__slots".to_owned()),
            kind: ItemKind::Static,
            js: "let __slots = [];\n".to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "__slots".to_owned(),
            crate_name: "demo".to_owned(),
            order: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        let cls_drop = make_exported_fn(
            drop_sym.clone(),
            format!("function {drop_sym}(p) {{ __slots[p] = null; }}\n"),
        );
        let cls_ctor = make_exported_fn(
            ctor_sym.clone(),
            format!("function {ctor_sym}(v) {{ __slots.push(v); return __slots.length - 1; }}\n"),
        );
        let cls_get = make_exported_fn(
            get_sym.clone(),
            format!("function {get_sym}(p) {{ return __slots[p]; }}\n"),
        );
        let cls_from = make_exported_fn(
            from_sym.clone(),
            format!("function {from_sym}() {{ __slots.push(0); return __slots.length - 1; }}\n"),
        );
        let helper_fn = make_exported_fn(
            "helper".to_owned(),
            "function helper() { return 42; }\n".to_owned(),
        );

        let items = vec![
            &state, &cls_drop, &cls_ctor, &cls_get, &cls_from, &helper_fn,
        ];
        let esm_path = dir.join("app.mjs");
        let esm_opts = Opts::from_link(LinkOpts {
            module: ModuleConfig::Esm(EsmConfig::default()),
            runtime: RuntimeDelivery::None,
            ..LinkOpts::default()
        });
        let dcx = Sink::new();
        let printed = print_units_with_opts(
            &dcx,
            &esm_opts,
            &BTreeMap::new(),
            &[Unit {
                label: "app".to_owned(),
                dest: UnitDest::File(esm_path.clone()),
                items: items.clone(),
                exports: BTreeSet::new(),
                entry: None,
                test_main: None,
            }],
            false,
        );
        assert_eq!(dcx.errors(), 0);
        let esm_text = &printed[0].text;
        assert!(esm_text.contains("class App {\n"), "{esm_text}");
        assert!(!esm_text.contains("class __mires_default$"), "{esm_text}");
        assert!(
            esm_text.contains("export { helper, App as default };\n"),
            "{esm_text}"
        );
        assert_eq!(
            printed[0].artifacts["app.mjs"].exports,
            BTreeSet::from(["default".to_owned(), "helper".to_owned()])
        );
        fs::write(&esm_path, esm_text).expect("write app.mjs");

        let runner = dir.join("check_cls.mjs");
        fs::write(
            &runner,
            "\
import assert from 'node:assert';
import App, { helper } from './app.mjs';
const a = new App(10);
assert.ok(a instanceof App);
assert.strictEqual(a.value(), 10);
a.free();
assert.throws(() => a.value(), /App was already freed/);
const z = App.fromZero();
assert.ok(z instanceof App);
assert.strictEqual(z.value(), 0);
z.free();
assert.strictEqual(helper(), 42);
",
        )
        .expect("write runner");
        let out = Command::new("node").arg(&runner).output().expect("node");
        assert!(
            out.status.success(),
            "node ESM default class failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );

        // Script + minified mode attaches globalThis.App = App without ESM export clause.
        let script_opts = Opts::from_link(LinkOpts {
            module: ModuleConfig::Script,
            runtime: RuntimeDelivery::None,
            minify: crate::opts::MinifyMode::All,
            ..LinkOpts::default()
        });
        let dcx_s = Sink::new();
        let script_printed = print_units_with_opts(
            &dcx_s,
            &script_opts,
            &BTreeMap::new(),
            &[Unit {
                label: "app".to_owned(),
                dest: UnitDest::Stdout,
                items,
                exports: BTreeSet::new(),
                entry: None,
                test_main: None,
            }],
            false,
        );
        assert_eq!(dcx_s.errors(), 0);
        let script_text = &script_printed[0].text;
        assert!(script_text.contains("class App{"), "{script_text}");
        assert!(script_text.contains("globalThis.App=App;"), "{script_text}");
        assert!(!script_text.contains("export{"), "{script_text}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn duplicate_default_exports_emit_diagnostic_and_single_default_clause() {
        let fn_a_sym = try_encode_default_export("alpha").unwrap();
        let fn_b_sym = try_encode_default_export("beta").unwrap();
        let fn_a = make_exported_fn(fn_a_sym.clone(), format!("function {fn_a_sym}() {{}}\n"));
        let fn_b = make_exported_fn(fn_b_sym.clone(), format!("function {fn_b_sym}() {{}}\n"));

        let wire_a = try_encode_default_export("AppA").unwrap();
        let wire_b = try_encode_default_export("AppB").unwrap();
        let cls_a_drop = make_exported_fn(
            try_encode_class_export(&wire_a, ClassExportOp::Drop).unwrap(),
            "function __a_drop() {}\n".to_owned(),
        );
        let cls_a_ctor = make_exported_fn(
            try_encode_class_export(&wire_a, ClassExportOp::Ctor).unwrap(),
            "function __a_ctor() {}\n".to_owned(),
        );
        let cls_b_drop = make_exported_fn(
            try_encode_class_export(&wire_b, ClassExportOp::Drop).unwrap(),
            "function __b_drop() {}\n".to_owned(),
        );
        let cls_b_ctor = make_exported_fn(
            try_encode_class_export(&wire_b, ClassExportOp::Ctor).unwrap(),
            "function __b_ctor() {}\n".to_owned(),
        );

        let esm_opts = Opts::from_link(LinkOpts {
            module: ModuleConfig::Esm(EsmConfig::default()),
            runtime: RuntimeDelivery::None,
            ..LinkOpts::default()
        });

        // 1. Two default functions -> 1 error, only 1 `as default`.
        let dcx1 = Sink::new();
        let out1 = print_units_with_opts(
            &dcx1,
            &esm_opts,
            &BTreeMap::new(),
            &[Unit {
                label: "dup_fns".to_owned(),
                dest: UnitDest::Stdout,
                items: vec![&fn_a, &fn_b],
                exports: BTreeSet::new(),
                entry: None,
                test_main: None,
            }],
            false,
        );
        assert_eq!(dcx1.errors(), 1);
        assert_eq!(out1[0].text.matches("as default").count(), 1);

        // 2. Two multi-method default classes -> 1 error (not duplicated per method), 1 `as default`.
        let dcx2 = Sink::new();
        let out2 = print_units_with_opts(
            &dcx2,
            &esm_opts,
            &BTreeMap::new(),
            &[Unit {
                label: "dup_cls".to_owned(),
                dest: UnitDest::Stdout,
                items: vec![&cls_a_drop, &cls_a_ctor, &cls_b_drop, &cls_b_ctor],
                exports: BTreeSet::new(),
                entry: None,
                test_main: None,
            }],
            false,
        );
        assert_eq!(dcx2.errors(), 1);
        assert_eq!(out2[0].text.matches("as default").count(), 1);

        // 3. Default class + default function -> 1 error, 1 `as default`.
        let dcx3 = Sink::new();
        let out3 = print_units_with_opts(
            &dcx3,
            &esm_opts,
            &BTreeMap::new(),
            &[Unit {
                label: "dup_mixed".to_owned(),
                dest: UnitDest::Stdout,
                items: vec![&cls_a_drop, &cls_a_ctor, &fn_a],
                exports: BTreeSet::new(),
                entry: None,
                test_main: None,
            }],
            false,
        );
        assert_eq!(dcx3.errors(), 1);
        assert_eq!(out3[0].text.matches("as default").count(), 1);
    }

    #[test]
    fn collect_dynamic_relative_imports_and_binds_in_deployment_manifest() {
        let sample = r#"
            // import("./commented.mjs")
            /* import('./block_comment.js') */
            const literal = 'import("./in_string.mjs")';
            obj.import("./method_call.mjs");
            obj?.import('./opt_chain.mjs');
            function load(name) {
                import("node:fs");
                import("../parent.mjs");
                import("./" + name + ".mjs");
                import("./counter.mjs");
                return import('./widget.js').then(() => import("./nested/lazy.mjs", { with: {} }));
            }
        "#;
        let found = collect_dynamic_relative_imports(sample);
        assert_eq!(
            found,
            BTreeSet::from([
                "./counter.mjs".to_owned(),
                "./nested/lazy.mjs".to_owned(),
                "./widget.js".to_owned(),
            ])
        );

        let dir = temp_dir("dynamic-import-manifest");
        let entry_path = dir.join("entry.mjs");
        let counter_path = dir.join("counter.mjs");
        let load_fn = make_exported_fn(
            "load_counter".to_owned(),
            "function load_counter() { return import(\"./counter.mjs\"); }\n".to_owned(),
        );
        let counter_fn = make_exported_fn(
            "inc".to_owned(),
            "function inc(x) { return x + 1; }\n".to_owned(),
        );
        let opts = Opts::from_link(LinkOpts {
            module: ModuleConfig::Esm(EsmConfig::default()),
            runtime: RuntimeDelivery::None,
            ..LinkOpts::default()
        });
        let dcx = Sink::new();
        let units = vec![
            Unit {
                label: "entry".to_owned(),
                dest: UnitDest::File(entry_path.clone()),
                items: vec![&load_fn],
                exports: BTreeSet::new(),
                entry: None,
                test_main: None,
            },
            Unit {
                label: "counter".to_owned(),
                dest: UnitDest::File(counter_path),
                items: vec![&counter_fn],
                exports: BTreeSet::new(),
                entry: None,
                test_main: None,
            },
        ];
        let printed = print_units_with_opts(&dcx, &opts, &BTreeMap::new(), &units, false);
        assert_eq!(dcx.errors(), 0);
        assert_eq!(
            printed[0].artifacts["entry.mjs"]
                .imports
                .get("./counter.mjs"),
            Some(&None),
            "artifact_records must record static dynamic import before finalization"
        );

        let mut deployment = build_deployment_manifest(
            &opts,
            &units[0],
            &printed,
            "entry",
            Some(&entry_path),
            false,
        );
        for unit in &printed[1..] {
            deployment.artifacts.extend(unit.artifacts.clone());
        }
        finalize_deployment_manifest(&dcx, &entry_path, &mut deployment);
        assert_eq!(dcx.errors(), 0);
        assert_eq!(
            deployment.artifacts["entry.mjs"]
                .imports
                .get("./counter.mjs"),
            Some(&Some("counter.mjs".to_owned())),
            "finalize_deployment_manifest must bind dynamic chunk import to counter.mjs"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wasm_bindgen_symbol_classifier_and_diagnostic_message() {
        assert!(is_wasm_bindgen_symbol("__wbg_log_1234"));
        assert!(is_wasm_bindgen_symbol("__wbindgen_throw"));
        assert!(is_wasm_bindgen_symbol("wbg_init"));
        assert!(is_wasm_bindgen_symbol(
            "wasm_bindgen$describe$h0123456789abcdef"
        ));
        assert!(is_wasm_bindgen_symbol(
            "_RNvNvMsjF_CskgCZ3XSziiZ_6js_sysNtB8_4Date5new_028___wbg_new_0_36d738a0c8cfac43"
        ));
        assert!(!is_wasm_bindgen_symbol("alloc"));
        assert!(!is_wasm_bindgen_symbol("bstr_in"));
        assert!(!is_wasm_bindgen_symbol("my_helper"));

        let syms = BTreeSet::from(["__wbg_alert".to_owned(), "__wbindgen_throw".to_owned()]);
        let msg = format_wasm_bindgen_error(&syms);
        assert!(
            msg.contains("mires: detected wasm-bindgen symbol(s) (__wbg_alert, __wbindgen_throw)"),
            "{msg}"
        );
        assert!(msg.contains("default-features = false"), "{msg}");
        assert!(msg.contains("chrono"), "{msg}");
        assert!(msg.contains("features = [\"clock\", \"std\"]"), "{msg}");
        assert!(msg.contains("getrandom"), "{msg}");
        assert!(msg.contains("features = [\"custom\"]"), "{msg}");
        assert!(msg.contains("mires::web"), "{msg}");
        assert!(msg.contains("mires::js_bindings!"), "{msg}");
    }

    #[test]
    fn getrandom_weak_fallbacks_resolve_respect_overrides_and_tree_shake() {
        let dir = temp_dir("getrandom-fallbacks");
        let inline_opts = Opts::from_link(LinkOpts {
            module: ModuleConfig::Esm(EsmConfig::default()),
            runtime: RuntimeDelivery::Inline,
            ..LinkOpts::default()
        });

        // 1. Referenced `__getrandom_v03_custom` + `__getrandom_custom` with no user definition
        //    synthesize weak fallbacks and inline `__rt.js_getrandom_bytes`.
        let mut caller = make_exported_fn(
            "run_both".to_owned(),
            "\
function run_both() {
  const a = [0, 0, 0, 0];
  const r3 = __getrandom_v03_custom({ $b: a, $o: 0 }, 4);
  const b = new Uint8Array(4);
  const r2 = __getrandom_custom({ $b: b, $o: 0 }, 4);
  return { r3, r2, a, b: Array.from(b) };
}
"
            .to_owned(),
        );
        caller
            .refs
            .insert(JsName::new(GETRANDOM_V03_CUSTOM.to_owned()));
        caller
            .refs
            .insert(JsName::new(GETRANDOM_V02_CUSTOM.to_owned()));

        let out_path = dir.join("both.mjs");
        let dcx = Sink::new();
        let text = super::super::resolve(
            &dcx,
            &inline_opts,
            &BTreeMap::new(),
            vec![caller],
            "both",
            Some(&out_path),
            None,
        );
        assert_eq!(dcx.errors(), 0);
        assert!(text.contains("js_getrandom_bytes"), "{text}");
        fs::write(&out_path, &text).expect("write both.mjs");

        let runner = dir.join("check_both.mjs");
        fs::write(
            &runner,
            "\
import assert from 'node:assert/strict';
import { run_both } from './both.mjs';
const res = run_both();
assert.equal(res.r3.TAG, 'Ok');
assert.equal(res.r3._0, undefined);
assert.equal(res.r2, 0);
assert.ok(res.a.some((v) => v !== 0) || res.b.some((v) => v !== 0));
",
        )
        .expect("write runner");
        let out = Command::new("node").arg(&runner).output().expect("node");
        assert!(
            out.status.success(),
            "node fallback test failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );

        // 2. User-defined `__getrandom_custom` wins cleanly over weak fallback with zero errors.
        let mut caller_v2 = make_exported_fn(
            "call_v2".to_owned(),
            "function call_v2() { const a = [0, 0]; const r = __getrandom_custom({ $b: a, $o: 0 }, 2); return [r, a[0], a[1]]; }\n".to_owned(),
        );
        caller_v2
            .refs
            .insert(JsName::new(GETRANDOM_V02_CUSTOM.to_owned()));
        let user_override = make_exported_fn(
            GETRANDOM_V02_CUSTOM.to_owned(),
            "function __getrandom_custom(dest, len) { for (let i = 0; i < len; i++) dest.$b[dest.$o + i] = 42; return 0; }\n".to_owned(),
        );
        let dcx_ovr = Sink::new();
        let text_ovr = super::super::resolve(
            &dcx_ovr,
            &inline_opts,
            &BTreeMap::new(),
            vec![caller_v2, user_override],
            "ovr",
            None,
            None,
        );
        assert_eq!(dcx_ovr.errors(), 0);
        assert!(text_ovr.contains("= 42"), "{text_ovr}");
        assert!(
            !text_ovr.contains("js_getrandom_bytes"),
            "user override must not pull in js_getrandom_bytes:\n{text_ovr}"
        );

        // 3. Unused programs get zero fallback code and zero `js_getrandom_bytes`.
        let plain = make_exported_fn(
            "noop".to_owned(),
            "function noop() { return 1; }\n".to_owned(),
        );
        let dcx_plain = Sink::new();
        let text_plain = super::super::resolve(
            &dcx_plain,
            &inline_opts,
            &BTreeMap::new(),
            vec![plain],
            "plain",
            None,
            None,
        );
        assert_eq!(dcx_plain.errors(), 0);
        assert!(!text_plain.contains("js_getrandom_bytes"), "{text_plain}");
        assert!(!text_plain.contains("__getrandom_"), "{text_plain}");

        // 4. External ESM mode keeps `import * as __rt` alive when only the weak fallback uses it.
        let mut caller_ext = make_exported_fn(
            "call_v3".to_owned(),
            "function call_v3() { return __getrandom_v03_custom({ $b: [0], $o: 0 }, 1); }\n"
                .to_owned(),
        );
        caller_ext
            .refs
            .insert(JsName::new(GETRANDOM_V03_CUSTOM.to_owned()));
        let ext_opts = Opts::from_link(LinkOpts {
            module: ModuleConfig::Esm(EsmConfig::default()),
            runtime: RuntimeDelivery::External {
                shim_module: "./shim.mjs".to_owned(),
            },
            ..LinkOpts::default()
        });
        let dcx_ext = Sink::new();
        let text_ext = super::super::resolve(
            &dcx_ext,
            &ext_opts,
            &BTreeMap::new(),
            vec![caller_ext],
            "ext",
            None,
            None,
        );
        assert_eq!(dcx_ext.errors(), 0);
        assert!(
            text_ext.contains("import * as __rt from \"./shim.mjs\""),
            "external ESM must preserve __rt import for weak fallback:\n{text_ext}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wasm_bindgen_inline_external_and_stubbed_symbols_emit_link_errors() {
        // 1. Inline runtime mode: `__rt.__wbindgen_throw` reports wasm-bindgen error, and a
        //    separate non-wbg external member still reports the existing inline runtime error.
        let wbg_only = make_exported_fn(
            "call_wbg".to_owned(),
            "function call_wbg() { return __rt.__wbindgen_throw(1, 2); }\n".to_owned(),
        );
        let inline_opts = Opts::from_link(LinkOpts {
            module: ModuleConfig::Esm(EsmConfig::default()),
            runtime: RuntimeDelivery::Inline,
            ..LinkOpts::default()
        });
        let dcx_inline = Sink::new();
        let _ = print_units_with_opts(
            &dcx_inline,
            &inline_opts,
            &BTreeMap::new(),
            &[Unit {
                label: "program".to_owned(),
                dest: UnitDest::Stdout,
                items: vec![&wbg_only],
                exports: BTreeSet::new(),
                entry: None,
                test_main: None,
            }],
            false,
        );
        assert_eq!(dcx_inline.errors(), 1);

        let mixed = make_exported_fn(
            "call_mixed".to_owned(),
            "function call_mixed() { __rt.__wbg_alert(1); __rt.custom_host(); }\n".to_owned(),
        );
        let dcx_mixed = Sink::new();
        let _ = print_units_with_opts(
            &dcx_mixed,
            &inline_opts,
            &BTreeMap::new(),
            &[Unit {
                label: "program".to_owned(),
                dest: UnitDest::Stdout,
                items: vec![&mixed],
                exports: BTreeSet::new(),
                entry: None,
                test_main: None,
            }],
            false,
        );
        assert_eq!(
            dcx_mixed.errors(),
            2,
            "mixed wbg + external runtime members must emit both diagnostics"
        );

        // 2. External runtime mode also rejects `__rt.__wbg_*` symbols at link time.
        let ext_opts = Opts::from_link(LinkOpts {
            module: ModuleConfig::Esm(EsmConfig::default()),
            runtime: RuntimeDelivery::default(),
            ..LinkOpts::default()
        });
        let dcx_ext = Sink::new();
        let _ = print_units_with_opts(
            &dcx_ext,
            &ext_opts,
            &BTreeMap::new(),
            &[Unit {
                label: "program".to_owned(),
                dest: UnitDest::Stdout,
                items: vec![&wbg_only],
                exports: BTreeSet::new(),
                entry: None,
                test_main: None,
            }],
            false,
        );
        assert_eq!(dcx_ext.errors(), 1);

        // 3. Unresolved foreign / namer-shaped wasm-bindgen symbols in `stub_missing_checked`
        //    report an error instead of emitting silent runtime stubs, while non-wbg dead calls
        //    keep normal stubbing.
        let mut caller = make_exported_fn(
            "entry".to_owned(),
            "function entry() { return 0; }\n".to_owned(),
        );
        caller.refs.insert(JsName::new(
            "wasm_bindgen$describe$h0123456789abcdef".to_owned(),
        ));
        caller.refs.insert(JsName::new("__wbg_new_0".to_owned()));
        caller
            .refs
            .insert(JsName::new("core$dead_helper$h0123456789abcdef".to_owned()));
        let mut table = BTreeMap::new();
        table.insert(caller.name.clone(), caller);
        let reachable = vec![JsName::new("entry".to_owned())];
        let dcx_stub = Sink::new();
        let stubs = stub_missing_checked(&dcx_stub, &table, &reachable);
        assert_eq!(dcx_stub.errors(), 1);
        assert_eq!(stubs.len(), 1);
        assert_eq!(stubs[0].name.as_str(), "core$dead_helper$h0123456789abcdef");
    }

    #[test]
    fn minified_inline_runtime_direct_calls_fallback_and_source_map_alignment() {
        let dir = temp_dir("inline-direct-emit");

        // 1. Direct lexical calls rewrite `__rt.<member>` in items (including template `${...}`)
        //    and `wide_byte_views`, omit `const __rt = { ... }`, keep strings/comments/regexes/
        //    property accesses untouched, align source map columns, and run in Node.
        let mut run_fn = make_exported_fn(
            "run".to_owned(),
            "function run(s) {\n\
             const lit = \"__rt.bstr_in\";\n\
             const re = /__rt.bstr_out/;\n\
             const key = { __rt: 1 };\n\
             const tpl = `__rt.bstr_in ${__rt.bstr_out(__rt.bstr_in(s))}`;\n\
             return lit.length + Number(re.test(\"__rt.bstr_out\")) + key.__rt + tpl.length;\n\
             }\n"
            .to_owned(),
        );
        // Line 4 col 28 is `__rt.bstr_out`, col 42 is `__rt.bstr_in`.
        run_fn.map = ItemMap {
            sources: vec!["src/lib.rs".to_owned()],
            names: vec!["bstr_out".to_owned(), "bstr_in".to_owned()],
            segments: vec![
                crate::item::MapSegment {
                    line: 4,
                    col: 28,
                    source: 0,
                    src_line: 10,
                    src_col: 0,
                    name: Some(0),
                },
                crate::item::MapSegment {
                    line: 4,
                    col: 42,
                    source: 0,
                    src_line: 10,
                    src_col: 12,
                    name: Some(1),
                },
            ],
        };
        let out_path = dir.join("direct.mjs");
        let opts = Opts::from_link(LinkOpts {
            module: ModuleConfig::Esm(EsmConfig::default()),
            runtime: RuntimeDelivery::Inline,
            minify: crate::opts::MinifyMode::All,
            source_map: true,
            ..LinkOpts::default()
        });
        let dcx = Sink::new();
        let printed = print_units_with_opts(
            &dcx,
            &opts,
            &BTreeMap::from([("src/lib.rs".to_owned(), "fn run() {}\n".to_owned())]),
            &[Unit {
                label: "direct".to_owned(),
                dest: UnitDest::File(out_path.clone()),
                items: vec![&run_fn],
                exports: BTreeSet::new(),
                entry: None,
                test_main: None,
            }],
            true,
        );
        assert_eq!(dcx.errors(), 0);
        let text = &printed[0].text;
        assert!(
            !text.contains("const __rt="),
            "expected direct inline prelude without `const __rt`:\n{text}"
        );
        assert!(text.contains("const lit = \"__rt.bstr_in\";"), "{text}");
        assert!(text.contains("const re = /__rt.bstr_out/;"), "{text}");
        assert!(text.contains("const key = { __rt: 1 };"), "{text}");
        assert!(text.contains("key.__rt"), "{text}");
        assert!(!text.contains("__rt._bv_enable"), "{text}");
        assert!(!text.contains("${__rt.bstr_out"), "{text}");
        fs::write(&out_path, text).expect("write direct.mjs");

        // Verify source map JSON parses and was generated cleanly.
        let map_text = fs::read_to_string(dir.join("direct.mjs.map")).expect("read map");
        let map_json: serde_json::Value = serde_json::from_str(&map_text).expect("valid map json");
        assert_eq!(map_json["version"], 3);

        // 2. Bare `__rt` in verbatim JS falls back cleanly to `const __rt = { ... };`.
        let bare_fn = make_exported_fn(
            "bare".to_owned(),
            "function bare(s) { const rt = __rt; const b = __rt.bstr_in(s); return rt.bstr_in(s) === b ? __rt.bstr_out(b) : ''; }\n"
                .to_owned(),
        );
        let bare_path = dir.join("bare.mjs");
        let dcx_b = Sink::new();
        let printed_b = print_units_with_opts(
            &dcx_b,
            &Opts::from_link(LinkOpts {
                module: ModuleConfig::Esm(EsmConfig::default()),
                runtime: RuntimeDelivery::Inline,
                minify: crate::opts::MinifyMode::All,
                ..LinkOpts::default()
            }),
            &BTreeMap::new(),
            &[Unit {
                label: "bare".to_owned(),
                dest: UnitDest::File(bare_path.clone()),
                items: vec![&bare_fn],
                exports: BTreeSet::new(),
                entry: None,
                test_main: None,
            }],
            false,
        );
        assert_eq!(dcx_b.errors(), 0);
        let bare_text = &printed_b[0].text;
        assert!(
            bare_text.contains("const __rt={"),
            "bare `__rt` must fall back to namespace object:\n{bare_text}"
        );
        fs::write(&bare_path, bare_text).expect("write bare.mjs");

        let runner = dir.join("check.mjs");
        fs::write(
            &runner,
            "\
import assert from 'node:assert';
import { run } from './direct.mjs';
import { bare } from './bare.mjs';
assert.strictEqual(run('hi'), 12 + 1 + 1 + '__rt.bstr_in hi'.length);
assert.strictEqual(bare('ok'), 'ok');
",
        )
        .expect("write runner");
        let out = Command::new("node").arg(&runner).output().expect("node");
        assert!(
            out.status.success(),
            "node direct inline test failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn release_speed_esm_rewrites_static_let_to_var_without_affecting_const_or_script() {
        let make_static = |name: &str, js: &str| LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Static,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "demo".to_owned(),
            order: None,
            map: ItemMap {
                sources: vec!["src/lib.rs".to_owned()],
                names: vec![name.to_owned()],
                segments: vec![crate::item::MapSegment {
                    line: 0,
                    col: 4,
                    source: 0,
                    src_line: 1,
                    src_col: 0,
                    name: Some(0),
                }],
            },
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        let s_let = make_static("$r1", "let $r1;\n");
        let s_let_init = make_static("$__mires_i64_hi", "// hi\nlet $__mires_i64_hi = 0;\n");
        let s_const = make_static("$c1", "const $c1 = 42;\n");

        // ESM + ReleaseSpeed (optimized) rewrites `let ` -> `var ` for `ItemKind::Static`, keeps `const `.
        let esm_speed = Opts::from_link(LinkOpts {
            module: ModuleConfig::Esm(EsmConfig::default()),
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            optimizer: OptimizerConfig::on(),
            ..LinkOpts::default()
        });
        let renamed_esm = rename_unit_items(
            &[&s_let, &s_let_init, &s_const],
            &esm_speed,
            &BTreeMap::new(),
        );
        assert_eq!(renamed_esm[0].js, "var $r1;\n");
        assert_eq!(renamed_esm[0].map.segments[0].col, 4);
        assert_eq!(renamed_esm[1].js, "// hi\nvar $__mires_i64_hi = 0;\n");
        assert_eq!(renamed_esm[2].js, "const $c1 = 42;\n");

        // ESM + ReleaseSpeed with optimizer off keeps `let ` (matching `esm_var_statics`).
        let esm_speed_unopt = Opts::from_link(LinkOpts {
            module: ModuleConfig::Esm(EsmConfig::default()),
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            optimizer: OptimizerConfig::default(),
            ..LinkOpts::default()
        });
        let renamed_unopt = rename_unit_items(&[&s_let], &esm_speed_unopt, &BTreeMap::new());
        assert_eq!(renamed_unopt[0].js, "let $r1;\n");

        // Script + ReleaseSpeed must NEVER rewrite `let ` -> `var `.
        let script_speed = Opts::from_link(LinkOpts {
            module: ModuleConfig::Script,
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            optimizer: OptimizerConfig::on(),
            ..LinkOpts::default()
        });
        let renamed_script = rename_unit_items(
            &[&s_let, &s_let_init, &s_const],
            &script_speed,
            &BTreeMap::new(),
        );
        assert_eq!(renamed_script[0].js, "let $r1;\n");
        assert_eq!(renamed_script[1].js, "// hi\nlet $__mires_i64_hi = 0;\n");

        // ESM + ReleaseSize must NOT rewrite `let ` -> `var `.
        let esm_size = Opts::from_link(LinkOpts {
            module: ModuleConfig::Esm(EsmConfig::default()),
            profile: Some(crate::opts::Profile::ReleaseSize),
            optimizer: OptimizerConfig::on(),
            ..LinkOpts::default()
        });
        let renamed_size = rename_unit_items(
            &[&s_let, &s_let_init, &s_const],
            &esm_size,
            &BTreeMap::new(),
        );
        assert_eq!(renamed_size[0].js, "let $r1;\n");
        assert!(has_bare_rt_ref(
            "function f(s) { return globalThis.__rt.bstr_in(s); }",
            &BTreeSet::from(["bstr_in".to_owned()])
        ));
    }

    #[test]
    fn select_box_sym_mode_enables_fast_direct_only_when_no_aggregate_escapes() {
        use rcgjs_object::jir::interns::Interns;
        use rcgjs_object::jir::semantic::{AbiSignature, DefinitionId, FnBody, ItemId, Signature};
        use rcgjs_object::jir::types::{
            AdtKind, AdtMeta, IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor,
        };
        use std::sync::Arc;

        let mut interns = Interns::new();
        let u32_ty = TypeId(1);
        let struct_ty = TypeId(2);
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                peeled: u32_ty,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        });
        let agg_name = interns.strings.intern("Agg".to_owned());
        interns.types.insert(TypeDescriptor {
            id: struct_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 42,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: agg_name,
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                peeled: struct_ty,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        });
        let interns = Arc::new(interns);
        let mk_jir_export = |name: &str, args: Vec<TypeId>, result: TypeId, semantic| {
            let mut item = make_exported_fn(
                name.to_owned(),
                format!("function {name}(x){{return __rt.box({{a:x}}).$b[0].a;}}\n"),
            );
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                signature: Signature {
                    arguments: args,
                    result,
                    abi: AbiSignature::default(),
                },
                locals: Default::default(),
                blocks: Default::default(),
                semantic,
            });
            item.jir = crate::item::LinkJir::from_decoded(
                crate::jir::ItemSummary::synthetic_available(JsName::new(name.to_owned()), None),
                body,
                crate::jir::OriginTable::empty(agg_name),
                Arc::clone(&interns),
                crate::opts::StrRepr::default(),
            );
            item
        };

        let opt_inline = Opts::from_link(LinkOpts {
            optimizer: OptimizerConfig::on(),
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            module: ModuleConfig::Esm(EsmConfig::default()),
            runtime: RuntimeDelivery::Inline,
            ..LinkOpts::default()
        });
        let unopt_inline = Opts::from_link(LinkOpts {
            optimizer: OptimizerConfig::default(),
            module: ModuleConfig::Esm(EsmConfig::default()),
            runtime: RuntimeDelivery::Inline,
            ..LinkOpts::default()
        });

        // 1. Scalar-only exported JIR function under optimized single-unit build -> FastDirect.
        let scalar_fn = mk_jir_export("bench_run", vec![u32_ty], u32_ty, BodySemantic::Ordinary);
        let scalar_unit = Unit {
            label: "bench".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&scalar_fn],
            exports: BTreeSet::new(),
            entry: None,
            test_main: None,
        };
        assert_eq!(
            select_box_sym_mode(&opt_inline, 1, &scalar_unit),
            BoxSymMode::FastDirect
        );
        assert_eq!(
            select_box_sym_mode(&unopt_inline, 1, &scalar_unit),
            BoxSymMode::NonEnumerable
        );
        let dcx = Sink::new();
        let printed =
            print_units_with_opts(&dcx, &opt_inline, &BTreeMap::new(), &[scalar_unit], false);
        assert!(
            printed[0].text.contains("const $rt__fast_sym = true;"),
            "FastDirect inline runtime must set `$rt__fast_sym = true`:\n{}",
            printed[0].text
        );
        let opt_min = Opts::from_link(LinkOpts {
            optimizer: OptimizerConfig::on(),
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            module: ModuleConfig::Esm(EsmConfig::default()),
            runtime: RuntimeDelivery::Inline,
            minify: crate::opts::MinifyMode::All,
            ..LinkOpts::default()
        });
        let scalar_unit_min = Unit {
            label: "bench".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&scalar_fn],
            exports: BTreeSet::new(),
            entry: None,
            test_main: None,
        };
        let printed_min =
            print_units_with_opts(&dcx, &opt_min, &BTreeMap::new(), &[scalar_unit_min], false);
        assert!(
            printed_min[0].text.contains("Symbol(\"mires.box\")")
                && !printed_min[0].text.contains("defineProperty"),
            "minified FastDirect inline prelude must dead-code-elide Object.defineProperty:\n{}",
            printed_min[0].text
        );

        // 2. Identity-exported aggregate struct -> conservatively NonEnumerable.
        let agg_fn = mk_jir_export("make_agg", vec![u32_ty], struct_ty, BodySemantic::JsExport);
        let agg_unit = Unit {
            label: "agg".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&agg_fn],
            exports: BTreeSet::new(),
            entry: None,
            test_main: None,
        };
        assert_eq!(
            select_box_sym_mode(&opt_inline, 1, &agg_unit),
            BoxSymMode::NonEnumerable
        );
        let printed_agg =
            print_units_with_opts(&dcx, &opt_inline, &BTreeMap::new(), &[agg_unit], false);
        assert!(
            printed_agg[0].text.contains("const $rt__fast_sym = false;"),
            "NonEnumerable inline runtime must set `$rt__fast_sym = false`:\n{}",
            printed_agg[0].text
        );
        let agg_unit_min = Unit {
            label: "agg".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&agg_fn],
            exports: BTreeSet::new(),
            entry: None,
            test_main: None,
        };
        let printed_agg_min =
            print_units_with_opts(&dcx, &opt_min, &BTreeMap::new(), &[agg_unit_min], false);
        assert!(
            printed_agg_min[0].text.contains("Object.defineProperty"),
            "minified NonEnumerable inline prelude must retain Object.defineProperty:\n{}",
            printed_agg_min[0].text
        );

        // 3. Export without JIR metadata -> conservatively NonEnumerable.
        let plain_fn = make_exported_fn(
            "no_jir".to_owned(),
            "function no_jir(){return 1;}\n".to_owned(),
        );
        let plain_unit = Unit {
            label: "plain".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&plain_fn],
            exports: BTreeSet::new(),
            entry: None,
            test_main: None,
        };
        assert_eq!(
            select_box_sym_mode(&opt_inline, 1, &plain_unit),
            BoxSymMode::NonEnumerable
        );
    }
}
