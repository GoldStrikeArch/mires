//! Program and chunk emission: unit printing, item & allocator-shim minification, inline runtime
//! injection, artifact manifests, source maps, `.d.ts` sidecars, export clauses, and stubs.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use rcgjs_object::artifact::{
    Artifact, ArtifactKind, ArtifactManifest, Entry, RuntimeRequirement, ARTIFACT_SCHEMA,
};

use crate::diag::Sink;
use crate::item::{
    prologue, write_program, ItemKind, ItemMap, JsName, LinkItem, Linkage, FORMAT_VERSION,
};
use crate::jsast;
use crate::opts::{Modules, Opts, RuntimeMode};

use super::chunks::chunk_registration;
use super::classes::synthesize_classes;
use super::SHIM_NAMESPACE;

/// One output file: the items it holds, the extra names it must export, and where it goes.
pub(super) struct Unit<'a> {
    /// What the file's header comment calls it.
    pub(super) label: String,
    /// Where the file is written, which is what its source map is named after. `None` for a
    /// program printed to stdout, which has no path to hang a `.map` off.
    pub(super) path: Option<PathBuf>,
    /// The items in print order: imports, then module level bindings, then the rest.
    pub(super) items: Vec<&'a LinkItem>,
    /// Names the export clause must carry beyond the items' own linkage, because another unit
    /// imports them from this one.
    pub(super) exports: BTreeSet<&'a str>,
    /// The entry a named chunk publishes for a module-script loader.
    pub(super) entry: Option<&'a str>,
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
        syntax_ceiling: match opts.ecma_target {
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
        if let Some(file) = path
            .and_then(|path| path.file_name())
            .and_then(|name| name.to_str())
        {
            let mut roots = BTreeMap::new();
            for item in unit.items.iter().filter(|item| {
                item.linkage.root || opts.roots.iter().any(|name| name == item.name.as_str())
            }) {
                roots.insert(item.name.to_string(), root_identity(item));
            }
            if !roots.is_empty() {
                deployment.entries.insert(
                    label.to_owned(),
                    Entry {
                        role: opts.entry_role,
                        program: file.to_owned(),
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
    let manifest_path = rcgjs_object::artifact::manifest_path(path);
    if let Err(error) = deployment.write(&manifest_path) {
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
    if opts.comments && !item.debug_path.is_empty() {
        stmts.push(jsast::comment(item.debug_path.clone()));
    }
    stmts.push(decl);
    Some(jsast::program_to_string_styled_for_target(
        &stmts,
        jsast::Style::Compact,
        opts.ecma_target,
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
    let renames = match opts.minify.renames_items() {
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
        let renamed = rename_unit_items(&unit.items, opts, &renames);
        let renamed_refs: Vec<&LinkItem> = renamed.iter().collect();
        let (mut text, mut starts) = write_program(&prologue(&unit.label), &renamed_refs);
        if wide_byte_views {
            let direct = crate::plan::cost::runtime_members(&text);
            if !direct.is_empty()
                && !crate::plan::cost::helper_closure(&direct).contains("_bv_enable")
            {
                text.push_str("__rt._bv_enable;\n");
            }
        }
        // Synthesize ES6 wrapper classes for `#[js_export] impl ClassName` groups after all items
        // (preserving `starts` source-map offsets) and before the export clause.
        text.push_str(&synthesize_classes(opts, unit, &renames));
        // After the rename, so that the clause is written once, out of the names that survived it,
        // and never scanned as if it were an item's code.
        text.push_str(&export_clause(opts, unit, &renames));
        text.push_str(&chunk_registration(opts, unit, &renames));

        if opts.runtime == RuntimeMode::Inline {
            apply_inline_runtime(dcx, opts, &mut text, &mut starts);
        }

        if let (true, Some(path)) = (opts.source_map, &unit.path) {
            let comment = write_source_map(dcx, sources, path, &text, &renamed_refs, &starts);
            text.push_str(&comment);
        }
        // The `.d.ts` is written here because this is where a unit's surviving items and its
        // output path are both known, which is exactly what the file describes. It is synthesized
        // rather than emitted: nothing about `text` changes, which is why `js-dts` is not an
        // emit-affecting option.
        if let (true, Some(path)) = (opts.dts, &unit.path) {
            let path = dts_path_for(path);
            let contents = crate::dts::module_dts(&unit.label, &unit.items);
            if let Err(err) = fs::write(&path, contents.as_bytes()) {
                dcx.err(format!("error writing `{}`: {err}", path.display()));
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
        let artifacts = artifact_records(dcx, opts, unit, &text, &renames);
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
        if item.kind == ItemKind::Alloc && opts.minify.is_enabled() {
            if let Some(compact) = minify_alloc_shim_js(&item, opts) {
                item.js = compact;
            }
        }
        if !renames.is_empty() {
            let (js, map) = crate::minify::apply_renames_mapped(&item.js, &item.map, renames);
            item.js = js;
            item.map = map;
        }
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

fn apply_inline_runtime(dcx: &Sink, opts: &Opts, text: &mut String, starts: &mut [u32]) {
    let members = crate::plan::cost::runtime_members(text);
    if members.is_empty() {
        return;
    }
    let helpers = crate::plan::cost::helper_bytes();
    let (direct, external): (BTreeSet<_>, BTreeSet<_>) = members
        .into_iter()
        .partition(|member| helpers.contains_key(member));
    if !external.is_empty() {
        let missing: Vec<&str> = external.iter().map(String::as_str).collect();
        dcx.err(format!(
            "rustc_codegen_js: `js-runtime=inline` cannot supply external runtime members ({}); \
             use `js-runtime=external` or `js-runtime=none`",
            missing.join(", ")
        ));
    }
    if direct.is_empty() {
        return;
    }
    let minify_runtime = opts.minify != crate::opts::MinifyMode::Off;
    match crate::runtime_emit::emit_minimal_shim_with_minify(
        &direct,
        crate::runtime_emit::RuntimeFormat::InlinePrelude,
        minify_runtime,
    ) {
        Ok(prelude) if !prelude.is_empty() => {
            let prelude_lines = prelude.bytes().filter(|&b| b == b'\n').count() as u32;
            for start in starts {
                *start += prelude_lines;
            }
            let mut combined = String::with_capacity(prelude.len() + text.len());
            combined.push_str(&prelude);
            combined.push_str(text);
            *text = combined;
        }
        Ok(_) => {}
        Err(err) => dcx.err(format!("rustc_codegen_js: {err}")),
    }
}

pub(super) fn root_identity(item: &LinkItem) -> String {
    match item
        .jir
        .summary
        .as_ref()
        .and_then(|summary| summary.key.item)
    {
        Some(item) => format!(
            "rust:{:016x}:{:016x}:{:032x}",
            item.definition.crate_id, item.definition.local_hash, item.instantiation
        ),
        None => format!("export:{}", item.name),
    }
}

fn artifact_records(
    dcx: &Sink,
    opts: &Opts,
    unit: &Unit<'_>,
    text: &str,
    renames: &BTreeMap<String, String>,
) -> BTreeMap<String, Artifact> {
    let mut artifacts = BTreeMap::new();
    let Some(path) = &unit.path else {
        return artifacts;
    };
    let Some(file) = path.file_name().and_then(|name| name.to_str()) else {
        dcx.err("artifact output needs a UTF-8 file name");
        return artifacts;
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
        if item.linkage.exported {
            if let Some((class_name, _)) =
                rcgjs_object::dts::parse_class_export(export_name_of(item))
            {
                program.exports.insert(class_name.to_owned());
            } else {
                program.exports.insert(
                    renames
                        .get(item.name.as_str())
                        .cloned()
                        .unwrap_or_else(|| item.name.to_string()),
                );
            }
        } else if unit.exports.contains(item.name.as_str()) {
            program.exports.insert(
                renames
                    .get(item.name.as_str())
                    .cloned()
                    .unwrap_or_else(|| item.name.to_string()),
            );
        }
    }
    if opts.runtime != RuntimeMode::Inline {
        let members = crate::plan::cost::runtime_members(text);
        if !members.is_empty() {
            let helpers = crate::plan::cost::helper_bytes();
            let (direct, external): (BTreeSet<_>, BTreeSet<_>) = members
                .into_iter()
                .partition(|member| helpers.contains_key(member));
            program.runtime = Some(RuntimeRequirement {
                module: (opts.modules == Modules::Esm && opts.runtime == RuntimeMode::External)
                    .then(|| opts.shim_module.clone()),
                source_sha256: crate::plan::cost::runtime_source_sha256(),
                closure: crate::plan::cost::helper_closure(&direct),
                direct,
                external,
                artifact: None,
            });
        }
    }
    for (enabled, related, kind) in [
        (
            opts.source_map,
            path.with_file_name(format!("{file}.map")),
            ArtifactKind::SourceMap,
        ),
        (opts.dts, dts_path_for(path), ArtifactKind::Declarations),
    ] {
        if !enabled {
            continue;
        }
        match fs::read(&related) {
            Ok(bytes) => {
                let Some(file_name) = related.file_name() else {
                    dcx.err(format!(
                        "cannot bind artifact `{}`: path has no file name",
                        related.display()
                    ));
                    continue;
                };
                let name = file_name.to_string_lossy().into_owned();
                match kind {
                    ArtifactKind::SourceMap => program.source_map = Some(name.clone()),
                    ArtifactKind::Declarations => program.declarations = Some(name.clone()),
                    ArtifactKind::Program | ArtifactKind::Runtime => unreachable!(),
                }
                artifacts.insert(name, Artifact::new(kind, &bytes));
            }
            Err(error) => dcx.err(format!(
                "cannot bind artifact `{}`: {error}",
                related.display()
            )),
        }
    }
    artifacts.insert(file.to_owned(), program);
    artifacts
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
pub(super) fn shim_import(opts: &Opts) -> LinkItem {
    let source = opts.shim_module.clone();
    let decl = jsast::import_namespace(SHIM_NAMESPACE, source.clone());
    let style = match opts.minify.is_enabled() {
        true => jsast::Style::Compact,
        false => jsast::Style::Readable,
    };
    LinkItem {
        name: JsName::new(SHIM_NAMESPACE.to_owned()),
        kind: ItemKind::Import,
        js: jsast::program_to_string_with_str_repr(
            std::slice::from_ref(&decl),
            style,
            opts.ecma_target,
            opts.str_repr,
        ),
        refs: Default::default(),
        zombies: Vec::new(),
        linkage: Linkage {
            fixed_name: Some(SHIM_NAMESPACE.to_owned()),
            root: false,
            exported: false,
            chunk: None,
        },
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
        .fixed_name
        .as_deref()
        .unwrap_or_else(|| item.name.as_str())
}

/// The trailing `export { .. };` naming the items the module exposes. Empty in script mode.
///
/// One clause at the end rather than an `export` keyword on each declaration, for the same reason
/// the import is synthesized here: an item's text must not depend on the module mode.
///
/// An item the program exposes to its host keeps its exact name, so minification never reaches it.
/// A name another chunk imports is a different case: it is internal to the program and gets
/// shortened like any other, so the clause is written out of `renames` rather than out of the
/// items, which is what makes the two ends of a cross-chunk import agree.
fn export_clause(opts: &Opts, unit: &Unit<'_>, renames: &BTreeMap<String, String>) -> String {
    if opts.modules != Modules::Esm {
        return String::new();
    }
    let mut names: BTreeSet<&str> = BTreeSet::new();
    for item in &unit.items {
        if !item.linkage.exported {
            continue;
        }
        if let Some((class_name, _)) = rcgjs_object::dts::parse_class_export(export_name_of(item)) {
            names.insert(class_name);
        } else {
            let exported = item.name.as_str();
            names.insert(renames.get(exported).map_or(exported, String::as_str));
        }
    }
    for exported in &unit.exports {
        names.insert(renames.get(*exported).map_or(*exported, String::as_str));
    }
    if names.is_empty() {
        return String::new();
    }
    let names: Vec<&str> = names.into_iter().collect();
    match opts.minify.is_enabled() {
        true => format!("export{{{}}};\n", names.join(",")),
        false => format!("export {{ {} }};\n", names.join(", ")),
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
        let Some(name) = &item.linkage.fixed_name else {
            continue;
        };
        if name.len() <= 3 && !name.starts_with('$') && warned.insert(name.as_str()) {
            dcx.warn(format!(
                "`{name}` keeps its exact name and is short enough that \
                 `-Cllvm-args=js-minify=on` could give a local the same one; rename it or drop \
                 the minification"
            ));
        }
    }
}

/// Writes the `.map` beside the program and returns the comment that points at it.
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
) -> String {
    let Some(file_name) = path.file_name() else {
        dcx.err(format!(
            "cannot write source map for `{}`: path has no file name",
            path.display()
        ));
        return String::new();
    };
    let file = file_name.to_string_lossy().into_owned();
    let map_name = format!("{file}.map");
    let map_path = path.with_file_name(&map_name);

    let json = crate::sourcemap::build(sources, program, items, starts, &file);
    if let Err(err) = fs::write(&map_path, json.as_bytes()) {
        dcx.err(format!("error writing `{}`: {err}", map_path.display()));
        return String::new();
    }
    format!("//# sourceMappingURL={map_name}\n")
}

/// Declaration sidecar path for a printed program or chunk (`*.mjs` → `*.d.mts`, else `*.d.ts`).
fn dts_path_for(program_path: &Path) -> PathBuf {
    match program_path.extension().and_then(|ext| ext.to_str()) {
        Some("mjs") => program_path.with_extension("d.mts"),
        _ => program_path.with_extension("d.ts"),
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
