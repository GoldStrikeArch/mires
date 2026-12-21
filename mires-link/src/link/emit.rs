//! Program and chunk emission: unit printing, item & allocator-shim minification, inline runtime
//! injection, artifact manifests, source maps, `.d.ts` sidecars, export clauses, and stubs.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use mires_jsast::artifact::{
    Artifact, ArtifactKind, ArtifactManifest, ArtifactPath, Entry, EntryKind, RuntimeRequirement,
    ValidatedManifest, ARTIFACT_SCHEMA,
};

use crate::diag::Sink;
use crate::item::{prologue, ItemKind, ItemMap, JsName, LinkItem, Linkage, FORMAT_VERSION};
use crate::jir::semantic::{BodySemantic, CallSemantic, HostPayload, Terminator};
use crate::jir::types::{RepresentationCandidate, TypeId, TypeKind, TypeTable};
use crate::jsast;
use crate::jslex::TokenKind;
use crate::opts::{Opts, RuntimeMode};
use crate::runtime_emit::{BoxSymMode, RuntimeBundleOptions, RuntimeFormat};

use super::classes::{synthesize_classes, ExportWireName};
use super::SHIM_NAMESPACE;

/// Where a printed [`Unit`] is written.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum UnitDest {
    /// Emitted directly to stdout (no path to anchor `.map`/`.d.ts` sidecars or manifest binding).
    Stdout,
    /// Entry unit written to a file on disk (emits public exports, classes, and `.d.ts` sidecars).
    File(PathBuf),
    /// Shared internal chunk written to a file on disk: emits only cross-chunk `unit.exports`
    /// bindings, never public `#[js_export]` clauses, synthesized classes, or public `.d.ts` files.
    SharedFile(PathBuf),
}

impl UnitDest {
    pub(super) fn from_opt_path(path: Option<&Path>) -> Self {
        match path {
            Some(path) => Self::File(path.to_path_buf()),
            None => Self::Stdout,
        }
    }

    pub(super) fn path(&self) -> Option<&Path> {
        match self {
            Self::Stdout => None,
            Self::File(path) | Self::SharedFile(path) => Some(path.as_path()),
        }
    }

    pub(super) const fn emits_public_exports(&self) -> bool {
        !matches!(self, Self::SharedFile(_))
    }
}

enum PreparedItem<'a> {
    Borrowed(&'a LinkItem),
    Owned(Box<LinkItem>),
}

impl PreparedItem<'_> {
    fn as_ref(&self) -> &LinkItem {
        match self {
            Self::Borrowed(item) => item,
            Self::Owned(item) => item.as_ref(),
        }
    }
}

/// Either borrowed references to unmodified unit items (zero-copy `dev` fast path), mixed
/// borrowed/owned entries (zero-copy for items untouched by minified inline-runtime rewrites), or
/// owned slim copies materialized when item renaming or static `let -> var` rewrites mutate items.
enum PreparedItems<'a> {
    Borrowed(&'a [&'a LinkItem]),
    Mixed(Vec<PreparedItem<'a>>),
    Owned(Vec<LinkItem>),
}

impl PreparedItems<'_> {
    fn as_refs(&self) -> Cow<'_, [&LinkItem]> {
        match self {
            Self::Borrowed(items) => Cow::Borrowed(items),
            Self::Mixed(items) => Cow::Owned(items.iter().map(PreparedItem::as_ref).collect()),
            Self::Owned(items) => Cow::Owned(items.iter().collect()),
        }
    }
}

fn slim_clone_item(orig: &LinkItem, js: String, map: ItemMap) -> LinkItem {
    LinkItem {
        name: orig.name.clone(),
        kind: orig.kind,
        js,
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: orig.linkage.clone(),
        debug_path: String::new(),
        crate_name: String::new(),
        map,
        dts: None,
        optimization: Default::default(),
        allocator_provider: orig.allocator_provider,
        synthesized: None,
        jir: crate::item::LinkJir::Synthesized,
    }
}

fn prepare_unit_items<'a>(
    items: &'a [&'a LinkItem],
    opts: &Opts,
    renames: &BTreeMap<String, String>,
    noinline_callees: &BTreeSet<String>,
) -> PreparedItems<'a> {
    let needs_static_var =
        opts.esm_var_statics() && items.iter().any(|item| item.kind == ItemKind::Static);
    if renames.is_empty() && noinline_callees.is_empty() && !needs_static_var {
        return PreparedItems::Borrowed(items);
    }
    PreparedItems::Owned(rename_unit_items(items, opts, renames, noinline_callees))
}

fn count_newlines(text: &str) -> u32 {
    text.bytes().filter(|&b| b == b'\n').count() as u32
}

struct AssembledUnit {
    text: String,
    starts: Vec<u32>,
}

struct UnitFragments<'a> {
    inline_prelude: Option<&'a str>,
    prologue: &'a str,
    wide_bv_js: &'a str,
    classes_js: &'a str,
    exports_js: &'a str,
    test_main_js: Option<&'a str>,
}

/// Concatenates prelude, prologue, items, and synthesized tails in a single pre-sized allocation,
/// recording per-item start lines only when source-map emission needs them.
fn assemble_unit_program(
    items: &[&LinkItem],
    fragments: &UnitFragments<'_>,
    need_source_map: bool,
) -> AssembledUnit {
    let items_bytes: usize = items.iter().map(|item| item.js.len()).sum();
    let sm_reserve = if need_source_map { 256 } else { 0 };
    let total_cap = fragments.inline_prelude.map_or(0, str::len)
        + fragments.prologue.len()
        + items_bytes
        + fragments.wide_bv_js.len()
        + fragments.classes_js.len()
        + fragments.exports_js.len()
        + fragments.test_main_js.map_or(0, |s| s.len() + 1)
        + sm_reserve;
    let mut text = String::with_capacity(total_cap);
    let mut line = 0u32;
    if let Some(prelude) = fragments.inline_prelude {
        text.push_str(prelude);
        if need_source_map {
            line += count_newlines(prelude);
        }
    }
    text.push_str(fragments.prologue);
    if need_source_map {
        line += count_newlines(fragments.prologue);
    }
    let mut starts = if need_source_map {
        Vec::with_capacity(items.len())
    } else {
        Vec::new()
    };
    for item in items {
        if need_source_map {
            starts.push(line);
            line += count_newlines(&item.js);
        }
        text.push_str(&item.js);
    }
    text.push_str(fragments.wide_bv_js);
    text.push_str(fragments.classes_js);
    text.push_str(fragments.exports_js);
    if let Some(snippet) = fragments.test_main_js {
        if !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str(snippet);
    }
    AssembledUnit { text, starts }
}

struct InlineRuntimeTails<'a> {
    wide_bv_js: &'a mut String,
    classes_js: &'a mut String,
    exports_js: &'a str,
    test_main_js: Option<&'a str>,
}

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
        syntax_ceiling: opts.ecma_target.as_str().to_owned(),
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
                item.linkage.is_root() || opts.roots.iter().any(|name| name == item.name.as_str())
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

pub(super) fn finalize_deployment_manifest(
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

#[cfg(test)]
pub(super) fn print_units_with_opts(
    dcx: &Sink,
    opts: &Opts,
    sources: &BTreeMap<String, String>,
    units: &[Unit<'_>],
    wide_byte_views: bool,
) -> Vec<PrintedUnit> {
    print_units(
        dcx,
        opts,
        sources,
        units,
        wide_byte_views,
        crate::analysis::heap::World2Mode::Off,
        InlineRuntime::Local(None),
    )
}

/// A local prelude can specialize box symbols. Modules exchanging pointers or allocations
/// need the same symbols and heap tables, even with the runtime bundled into the output.
pub(super) enum InlineRuntime<'a> {
    Local(Option<BoxSymMode>),
    Shared(&'a mut SharedRuntime),
}

pub(super) struct SharedRuntime {
    import: LinkItem,
    direct: BTreeSet<String>,
    options: RuntimeBundleOptions,
}

impl SharedRuntime {
    pub(super) fn new(opts: &Opts, program: &str) -> Self {
        Self {
            import: shim_import(opts, &format!("./{program}")),
            direct: BTreeSet::new(),
            options: RuntimeBundleOptions {
                minify: opts.minify.is_enabled(),
                elide_window_slots: true,
                elide_signed_byte_views: true,
                include_devtools_formatters: should_include_devtools_formatters(opts),
                ..RuntimeBundleOptions::default()
            },
        }
    }

    fn collect(
        &mut self,
        dcx: &Sink,
        members: BTreeSet<String>,
        items: &[&LinkItem],
        tails: &[&str],
    ) -> Option<String> {
        // Even a unit without helper calls may construct a value used in another unit.
        self.options.elide_window_slots &= !unit_may_construct_window_slots(items, tails, &members);
        self.options.elide_signed_byte_views &=
            !unit_may_use_signed_byte_views(items, tails, &members);
        self.direct.extend(inline_members(dcx, members, false)?);
        Some(self.import.js.clone())
    }

    pub(super) fn finish(self, dcx: &Sink) -> Option<(String, Artifact)> {
        if self.direct.is_empty() {
            return None;
        }
        match crate::runtime_emit::emit_minimal_shim_with_options(
            &self.direct,
            RuntimeFormat::SharedModule,
            self.options,
        ) {
            Ok(js) => {
                let mut program = Artifact::new(ArtifactKind::Program, js.as_bytes());
                program.exports = self.direct;
                Some((js, program))
            }
            Err(err) => {
                dcx.err(format!("mires: {err}"));
                None
            }
        }
    }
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
pub(super) fn print_units(
    dcx: &Sink,
    opts: &Opts,
    sources: &BTreeMap<String, String>,
    units: &[Unit<'_>],
    wide_byte_views: bool,
    world2_mode: crate::analysis::heap::World2Mode,
    mut runtime: InlineRuntime<'_>,
) -> Vec<PrintedUnit> {
    // The whole-program half of minification: an item name can only be shortened once every
    // reference to it is in one place, which is here and nowhere earlier. See `minify.rs`.
    let (renames, noinline_callees) = match opts.minify.renames_items() {
        false => (BTreeMap::new(), BTreeSet::new()),
        true => {
            let items: Vec<&LinkItem> = units
                .iter()
                .flat_map(|unit| unit.items.iter().copied())
                .collect();
            warn_short_fixed_names(dcx, &items);
            let prologues: Vec<String> = units.iter().map(|unit| prologue(&unit.label)).collect();
            let (renames, single_use) = compute_item_renames_with_single_use(&prologues, &items);
            let noinline = if opts.profile == Some(crate::opts::Profile::ReleaseSpeed)
                && !single_use.is_empty()
            {
                collect_module_noinline_callees(&items, &single_use)
            } else {
                BTreeSet::new()
            };
            (renames, noinline)
        }
    };

    let mut printed = Vec::with_capacity(units.len());
    for unit in units {
        let mut prepared = prepare_unit_items(&unit.items, opts, &renames, &noinline_callees);
        let item_members = {
            let refs = prepared.as_refs();
            let js_slices: Vec<&str> = refs.iter().map(|item| item.js.as_str()).collect();
            crate::plan::cost::runtime_members_parallel(&js_slices)
        };
        let item_closure = if !item_members.is_empty() {
            Some(crate::plan::cost::helper_closure(&item_members))
        } else {
            None
        };
        let mut wide_bv_js = String::new();
        if wide_byte_views
            && item_closure
                .as_ref()
                .is_some_and(|closure| !closure.contains("_bv_enable"))
        {
            wide_bv_js.push_str("__rt._bv_enable;\n");
        }
        if world2_mode.is_all_raw() && !item_members.is_empty() {
            wide_bv_js.push_str("__rt.w2_set_all_raw(true);\n");
        } else if (!opts.is_optimized()
            || matches!(
                world2_mode,
                crate::analysis::heap::World2Mode::Active { .. }
            ))
            && wide_byte_views
            && item_closure
                .as_ref()
                .is_some_and(|closure| closure.contains("unscale_scalar"))
        {
            wide_bv_js.push_str("__rt._set_pod_reinterp(true);\n");
        }
        if opts.runtime_mode() == RuntimeMode::External
            && should_include_devtools_formatters(opts)
            && unit
                .items
                .iter()
                .any(|item| item.kind == ItemKind::Import && item.name.as_str() == SHIM_NAMESPACE)
        {
            wide_bv_js.push_str("__rt._install_devtools_formatters;\n");
        }
        let prologue_str = prologue(&unit.label);
        // Synthesize ES6 wrapper classes for `#[js_export] impl ClassName` groups after all items
        // (preserving `starts` source-map offsets) and before the export clause.
        let mut classes_js = if unit.dest.emits_public_exports() {
            synthesize_classes(opts, unit, &renames)
        } else {
            String::new()
        };
        // After the rename, so that the clause is written once, out of the names that survived it,
        // and never scanned as if it were an item's code.
        let exports_js = export_clause(dcx, opts, unit, &renames);
        let test_main_js = test_main_export(unit);

        let mut unit_members = item_members;
        let tails = [
            wide_bv_js.as_str(),
            classes_js.as_str(),
            exports_js.as_str(),
            test_main_js.as_deref().unwrap_or(""),
        ];
        for snippet in tails {
            crate::plan::cost::runtime_members_into(snippet, &mut unit_members);
        }

        let (inline_prelude, non_inline_members) = if opts.runtime_mode() == RuntimeMode::Inline {
            let prelude = match &mut runtime {
                InlineRuntime::Shared(shared) => {
                    shared.collect(dcx, unit_members, &prepared.as_refs(), &tails)
                }
                InlineRuntime::Local(precomputed) => {
                    let mut tails = InlineRuntimeTails {
                        wide_bv_js: &mut wide_bv_js,
                        classes_js: &mut classes_js,
                        exports_js: &exports_js,
                        test_main_js: test_main_js.as_deref(),
                    };
                    prepare_inline_runtime(
                        dcx,
                        opts,
                        precomputed.unwrap_or_else(|| select_box_sym_mode(opts, units.len(), unit)),
                        units.len() == 1 && unit.exports.is_empty(),
                        unit_members,
                        &mut prepared,
                        &mut tails,
                    )
                }
            };
            (prelude, None)
        } else {
            crate::plan::cost::runtime_members_into(&prologue_str, &mut unit_members);
            check_non_inline_wasm_bindgen_members(dcx, &unit_members);
            (None, Some(unit_members))
        };

        let renamed_refs = prepared.as_refs();
        let need_source_map = opts.source_map && unit.dest.path().is_some();
        let fragments = UnitFragments {
            inline_prelude: inline_prelude.as_deref(),
            prologue: &prologue_str,
            wide_bv_js: &wide_bv_js,
            classes_js: &classes_js,
            exports_js: &exports_js,
            test_main_js: test_main_js.as_deref(),
        };
        let AssembledUnit { mut text, starts } =
            assemble_unit_program(&renamed_refs, &fragments, need_source_map);

        let extra_slices = [
            inline_prelude.as_deref().unwrap_or(""),
            prologue_str.as_str(),
            wide_bv_js.as_str(),
            classes_js.as_str(),
            exports_js.as_str(),
            test_main_js.as_deref().unwrap_or(""),
        ];
        let (item_bytes, mut artifacts) = finalize_unit_outputs(
            dcx,
            opts,
            sources,
            unit,
            &mut text,
            &renamed_refs,
            FinalizeUnitContext {
                starts: &starts,
                renames: &renames,
                extra_slices: &extra_slices,
                non_inline_members,
                synthesized_test_main: test_main_js.is_some(),
            },
        );
        if let (InlineRuntime::Shared(shared), Some(_)) = (&runtime, inline_prelude) {
            for artifact in artifacts
                .values_mut()
                .filter(|a| a.kind == ArtifactKind::Program)
            {
                artifact
                    .imports
                    .insert(shared.import.debug_path.clone(), None);
            }
        }
        let item_total: usize = if opts.optimization_report.is_some() {
            item_bytes.values().sum()
        } else {
            renamed_refs.iter().map(|item| item.js.len()).sum()
        };
        let synthesized_bytes = text
            .len()
            .checked_sub(item_total)
            .expect("renamed items are contained in their printed unit");
        printed.push(PrintedUnit {
            text,
            item_bytes,
            synthesized_bytes,
            artifacts,
        });
    }
    printed
}

/// Non-exported single-use functions whose compact JS body is at least this many bytes (or
/// contains a loop) receive `/*#__NOINLINE__*/` at their call site under `ReleaseSpeed` so
/// downstream bundlers/Terser `reduce_funcs` do not collapse them into per-call anonymous IIFEs.
const MODULE_NOINLINE_MIN_BYTES: usize = 400;

fn collect_module_noinline_callees(
    items: &[&LinkItem],
    single_use: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for item in items {
        if item.kind != ItemKind::Fn || item.linkage.fixed_name().is_some() {
            continue;
        }
        let name = item.name.as_str();
        if !single_use.contains(name) {
            continue;
        }
        if item.js.len() >= MODULE_NOINLINE_MIN_BYTES
            || crate::minify::js_contains_loop_keyword(&item.js)
        {
            out.insert(name.to_owned());
        }
    }
    out
}

/// Computes whole-program item renames in a single parallel lexer pass over `prologues` and
/// `items` without allocating a concatenated corpus string, producing bit-identical output to
/// [`crate::minify::item_renames`], along with the single-use (`count == 2`) original item names.
fn compute_item_renames_with_single_use(
    prologues: &[String],
    items: &[&LinkItem],
) -> (BTreeMap<String, String>, BTreeSet<String>) {
    let mut renamable: BTreeSet<&str> = BTreeSet::new();
    let mut kept: BTreeSet<&str> = BTreeSet::new();
    let mut renamable_lookup: HashSet<&str> = HashSet::with_capacity(items.len());
    for item in items {
        let name = item.name.as_str();
        if item.linkage.fixed_name().is_some() {
            kept.insert(name);
        } else {
            renamable.insert(name);
            renamable_lookup.insert(name);
        }
    }
    if renamable.is_empty() {
        return (BTreeMap::new(), BTreeSet::new());
    }

    let is_renamable = |ident: &str| renamable_lookup.contains(ident);
    let workers = crate::par::num_threads();
    let scans = if workers <= 1 || items.len() <= 64 {
        let mut scan = crate::minify::ItemRenameScan::new();
        for unit_prologue in prologues {
            scan.scan_into(unit_prologue, is_renamable);
        }
        for item in items {
            scan.scan_into(&item.js, is_renamable);
        }
        vec![scan]
    } else {
        let chunks = byte_balanced_item_chunks(items, workers);
        let mut partials = crate::par::map(&chunks, |chunk| {
            let mut local = crate::minify::ItemRenameScan::new();
            for &item in *chunk {
                local.scan_into(&item.js, is_renamable);
            }
            local
        });
        for unit_prologue in prologues {
            partials.push(crate::minify::scan_js_for_renames(
                unit_prologue,
                is_renamable,
            ));
        }
        if partials.len() > workers {
            let group_size = partials.len().div_ceil(workers);
            let mut groups: Vec<Vec<crate::minify::ItemRenameScan<'_>>> =
                Vec::with_capacity(workers);
            let mut iter = partials.into_iter();
            loop {
                let group: Vec<_> = iter.by_ref().take(group_size).collect();
                if group.is_empty() {
                    break;
                }
                groups.push(group);
            }
            partials = crate::par::map_owned(groups, |group| {
                let mut it = group.into_iter();
                let mut acc = it.next().expect("invariant: scan group is non-empty");
                for scan in it {
                    acc.merge(scan);
                }
                acc
            });
        }
        partials
    };

    crate::minify::finalize_item_renames_with_single_use(renamable, kept, scans)
}

#[cfg(test)]
fn compute_item_renames(prologues: &[String], items: &[&LinkItem]) -> BTreeMap<String, String> {
    compute_item_renames_with_single_use(prologues, items).0
}

/// Builds slim emit-only copies of every item in a unit, applying whole-program item renames in
/// parallel while preserving exact item order and source-map positions. Drops `jir` (`Body` +
/// `OriginTable` + `ItemSummary`) and non-emit metadata so multi-threaded emission never
/// deep-clones decoded JIR bodies.
fn rename_unit_items(
    items: &[&LinkItem],
    opts: &Opts,
    renames: &BTreeMap<String, String>,
    noinline_callees: &BTreeSet<String>,
) -> Vec<LinkItem> {
    let lookup: HashMap<&str, &str> = renames
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let noinline_lookup: HashSet<&str> = noinline_callees.iter().map(String::as_str).collect();
    let rename_one = |orig: &LinkItem| {
        let (js, map) = if !noinline_lookup.is_empty() {
            crate::minify::apply_renames_and_noinline_mapped_with(
                &orig.js,
                &orig.map,
                |id| lookup.get(id).copied(),
                |id| noinline_lookup.contains(id),
            )
        } else if !lookup.is_empty() {
            crate::minify::apply_renames_mapped_with(&orig.js, &orig.map, |id| {
                lookup.get(id).copied()
            })
        } else {
            (orig.js.clone(), orig.map.clone())
        };
        let mut item = slim_clone_item(orig, js, map);
        rewrite_esm_static_let_to_var(&mut item, opts);
        item
    };
    let workers = crate::par::num_threads();
    if (lookup.is_empty() && noinline_lookup.is_empty()) || items.len() <= 64 || workers <= 1 {
        return items.iter().map(|item| rename_one(item)).collect();
    }
    let chunks = byte_balanced_indexed_item_chunks(items, workers);
    let chunk_count = chunks.len();
    let renamed = crate::par::map(&chunks, |&(pos, chunk)| {
        let out: Vec<LinkItem> = chunk.iter().map(|&orig| rename_one(orig)).collect();
        (pos, out)
    });
    let mut ordered: Vec<Option<Vec<LinkItem>>> = (0..chunk_count).map(|_| None).collect();
    for (pos, chunk_items) in renamed {
        ordered[pos] = Some(chunk_items);
    }
    let mut flat = Vec::with_capacity(items.len());
    for slot in ordered {
        flat.extend(slot.expect("invariant: every unit item chunk was renamed"));
    }
    flat
}

/// In ESM `ReleaseSpeed` builds, rewrites a leading `let ` on `ItemKind::Static` bindings to
/// `var ` to eliminate per-access TDZ checks (module-scoped in ESM; never applied in Script mode
/// or to `const` bindings). Both `"let"` and `"var"` are 3 UTF-16 code units, so `item.map`
/// columns remain unchanged.
fn rewrite_esm_static_let_to_var(item: &mut LinkItem, opts: &Opts) {
    if item.kind != ItemKind::Static || !opts.esm_var_statics() {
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
         use `mires-web` (`mires_web`) / `mires::js_bindings!` instead.",
        list.join(", ")
    )
}

pub(crate) fn emit_wasm_bindgen_error(dcx: &Sink, symbols: &BTreeSet<String>) {
    if !symbols.is_empty() {
        dcx.err(format_wasm_bindgen_error(symbols));
    }
}

fn check_non_inline_wasm_bindgen_members(dcx: &Sink, members: &BTreeSet<String>) {
    if members.is_empty() {
        return;
    }
    let helpers = crate::plan::cost::helper_bytes();
    let wbg: BTreeSet<String> = members
        .iter()
        .filter(|member| !helpers.contains_key(*member) && is_wasm_bindgen_symbol(member))
        .cloned()
        .collect();
    emit_wasm_bindgen_error(dcx, &wbg);
}

fn is_primitive_or_zst(table: &TypeTable, ty: TypeId) -> bool {
    if table.is_zst(ty) {
        return true;
    }
    let peeled = table.peeled(ty);
    matches!(
        table.get(peeled).map(|d| &d.kind),
        Some(
            TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Never
        )
    )
}

/// Whether a JIR call is a `Host(Block | Extern)` call whose arguments or return value could pass
/// or receive a non-primitive JS object (allowing external JS to observe an enumerable
/// `Symbol("mires.box")` property via `{ ...obj }` or `assert.deepStrictEqual`). Pure
/// scalar/ZST host calls (such as `RandomState` entropy or `performance.now()`) cannot expose any
/// boxed Rust aggregate.
pub(crate) fn host_call_may_expose_box_sym(
    types: Option<&TypeTable>,
    call: &mires_object::jir::semantic::Call,
) -> bool {
    if !matches!(
        call.semantic,
        CallSemantic::Host(HostPayload::Block(_) | HostPayload::Extern(_))
    ) {
        return false;
    }
    let Some(types) = types else {
        return true;
    };
    !is_primitive_or_zst(types, call.destination.ty)
        || call
            .arguments
            .iter()
            .any(|arg| !is_primitive_or_zst(types, arg.ty))
}

/// Whether `ty` crossing an external JS↔Rust entry boundary is guaranteed to be a JS primitive,
/// `undefined`, or a freshly-marshaled JS string/array/null containing only safe values (never a
/// Rust aggregate/object passed by identity that could enter `_boxes` / `_offset0_of` and have an
/// enumerable Symbol property observed via `assert.deepStrictEqual` or `{ ...obj }`).
fn is_box_sym_safe_boundary_ty(table: &TypeTable, ty: TypeId, is_wrapped_js_export: bool) -> bool {
    is_box_sym_safe_boundary_ty_at(table, ty, is_wrapped_js_export, 0)
}

fn is_box_sym_safe_boundary_ty_at(
    table: &TypeTable,
    ty: TypeId,
    is_wrapped_js_export: bool,
    depth: u8,
) -> bool {
    if is_primitive_or_zst(table, ty) {
        return true;
    }
    if !is_wrapped_js_export || depth >= 4 {
        return false;
    }
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    match &desc.kind {
        TypeKind::Reference {
            pointee,
            mutable: false,
        } => matches!(
            table.get(table.peeled(*pointee)).map(|d| &d.kind),
            Some(TypeKind::Str)
        ),
        TypeKind::Adt { kind, .. } => {
            if desc.candidate() == RepresentationCandidate::String
                || desc.boundary_kind() == mires_object::jir::types::BoundaryKind::String
            {
                return true;
            }
            if let Some(elem_ty) = crate::analysis::heap::global_vec_elem_ty(table, ty) {
                return is_box_sym_safe_boundary_ty_at(table, elem_ty, true, depth + 1);
            }
            if desc.boundary_kind() == mires_object::jir::types::BoundaryKind::Option {
                if let mires_object::jir::types::AdtKind::Enum { variants, .. } = kind {
                    if variants.len() == 2 {
                        let non_zst_fields: Vec<TypeId> = variants
                            .iter()
                            .flat_map(|v| v.fields.iter().map(|f| f.ty))
                            .filter(|&fty| !table.is_zst(fty))
                            .collect();
                        if non_zst_fields.len() <= 1 {
                            return non_zst_fields.into_iter().all(|fty| {
                                is_box_sym_safe_boundary_ty_at(table, fty, true, depth + 1)
                            });
                        }
                    }
                }
            }
            false
        }
        _ => false,
    }
}

/// Selects [`BoxSymMode::FastDirect`] iff the unit is an optimized single-unit bundle whose
/// externally visible entry points cannot pass or return any Rust aggregate/reference/opaque
/// object by identity (e.g. scalar/void/`#[js_export]` string-only entry points with no user JS
/// imports or `marshal_to_js` / async export bridges). Falls back conservatively to
/// [`BoxSymMode::NonEnumerable`] whenever any uncertainty exists.
pub(super) fn select_box_sym_mode(opts: &Opts, total_units: usize, unit: &Unit<'_>) -> BoxSymMode {
    select_box_sym_mode_with_prescan(opts, total_units, unit, super::BoxSymPrescan::NotScanned)
}

/// ThinLTO-aware counterpart to [`select_box_sym_mode`].
///
/// When `prescan` is [`super::BoxSymPrescan::NeedsNonEnumerable`], fails closed to
/// [`BoxSymMode::NonEnumerable`]. When [`super::BoxSymPrescan::BodiesSafe`], skips per-item JIR
/// body scanning (already aggregated across cache-hit and cache-miss partitions) while still
/// checking non-shim `Import` items and verifying every exported, root, or `test_main` entry
/// point's boundary signature via [`is_box_sym_safe_boundary_ty`] (failing closed if any entry
/// lacks `fn_signature` or `interns`).
pub(super) fn select_box_sym_mode_with_prescan(
    opts: &Opts,
    total_units: usize,
    unit: &Unit<'_>,
    prescan: super::BoxSymPrescan,
) -> BoxSymMode {
    if !opts.is_optimized()
        || total_units != 1
        || !unit.exports.is_empty()
        || prescan == super::BoxSymPrescan::NeedsNonEnumerable
    {
        return BoxSymMode::NonEnumerable;
    }
    let skip_body_scan = prescan == super::BoxSymPrescan::BodiesSafe;
    let mut by_name: Option<BTreeMap<&str, &LinkItem>> = None;
    let mut saw_verified_entry = false;
    for &item in &unit.items {
        if item.kind == ItemKind::Import && item.name.as_str() != SHIM_NAMESPACE {
            return BoxSymMode::NonEnumerable;
        }
        if !skip_body_scan {
            if let Some(body_ref) = item.jir.body_ref() {
                if matches!(
                    body_ref.semantic(),
                    Some(BodySemantic::JsMarshalToJs | BodySemantic::JsExportOut)
                ) {
                    return BoxSymMode::NonEnumerable;
                }
                let types = item.jir.interns().map(|i| &i.types);
                let has_host_block_or_extern = match body_ref {
                    crate::item::BodyRef::EvictedFn(header) => header.has_host_block_or_extern,
                    crate::item::BodyRef::Decoded(body) => body.as_fn().is_some_and(|fn_body| {
                        fn_body.blocks.iter().any(|block| {
                            matches!(
                                &block.terminator,
                                Terminator::Call(call) if host_call_may_expose_box_sym(types, call)
                            )
                        })
                    }),
                };
                if has_host_block_or_extern {
                    return BoxSymMode::NonEnumerable;
                }
            }
        }
        let is_entry = item.linkage.is_exported()
            || item.linkage.is_root()
            || opts.roots.iter().any(|r| r == item.name.as_str())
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
        let (fn_sig, interns, is_wrapped_js_export) =
            if let (Some(fn_sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) {
                (fn_sig, interns, false)
            } else if item.debug_path.ends_with("(js_export wrapper)") {
                let lookup = by_name.get_or_insert_with(|| {
                    unit.items
                        .iter()
                        .map(|item| (item.name.as_str(), *item))
                        .collect()
                });
                let prefix = format!("{}$rs", item.name.as_str());
                let mut inner_matches = item
                    .refs
                    .iter()
                    .filter(|r| r.as_str().starts_with(&prefix))
                    .filter_map(|r| lookup.get(r.as_str()).copied());
                let Some(inner) = inner_matches.next() else {
                    return BoxSymMode::NonEnumerable;
                };
                if inner_matches.next().is_some() {
                    return BoxSymMode::NonEnumerable;
                }
                let (Some(inner_semantic), Some(inner_sig), Some(interns)) = (
                    inner.jir.semantic(),
                    inner.jir.fn_signature(),
                    inner.jir.interns(),
                ) else {
                    return BoxSymMode::NonEnumerable;
                };
                if !inner_semantic.is_js_export() {
                    return BoxSymMode::NonEnumerable;
                }
                (inner_sig, interns, true)
            } else {
                return BoxSymMode::NonEnumerable;
            };
        if fn_sig.abi.spread.is_some() {
            return BoxSymMode::NonEnumerable;
        }
        let types = &interns.types;
        let all_safe = fn_sig
            .arguments
            .iter()
            .copied()
            .chain(std::iter::once(fn_sig.result))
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

const fn should_include_devtools_formatters(opts: &Opts) -> bool {
    matches!(opts.profile, Some(crate::opts::Profile::Dev)) && !opts.is_optimized()
}

fn inline_members(
    dcx: &Sink,
    members: BTreeSet<String>,
    include_devtools_formatters: bool,
) -> Option<BTreeSet<String>> {
    if members.is_empty() && !include_devtools_formatters {
        return None;
    }

    let helpers = crate::plan::cost::helper_bytes();
    let (direct, external): (BTreeSet<_>, BTreeSet<_>) = members
        .into_iter()
        .partition(|member| helpers.contains_key(member));
    let has_external = !external.is_empty();
    if has_external {
        let (wbg, other): (BTreeSet<_>, BTreeSet<_>) = external
            .into_iter()
            .partition(|member| is_wasm_bindgen_symbol(member));
        emit_wasm_bindgen_error(dcx, &wbg);
        if !other.is_empty() {
            let missing: Vec<&str> = other.iter().map(String::as_str).collect();
            dcx.err(format!(
                "mires: `js-runtime=inline` cannot supply external runtime members ({}); \
                 use `js-runtime=external` or `js-runtime=none`",
                missing.join(", ")
            ));
        }
    }
    if direct.is_empty() && (!include_devtools_formatters || has_external) {
        return None;
    }

    Some(direct)
}

fn prepare_inline_runtime(
    dcx: &Sink,
    opts: &Opts,
    box_sym_mode: BoxSymMode,
    whole_program: bool,
    members: BTreeSet<String>,
    prepared: &mut PreparedItems<'_>,
    tails: &mut InlineRuntimeTails<'_>,
) -> Option<String> {
    let include_devtools_formatters = should_include_devtools_formatters(opts);
    let direct = inline_members(dcx, members, include_devtools_formatters)?;
    let extra_tails = [
        tails.wide_bv_js.as_str(),
        tails.classes_js.as_str(),
        tails.exports_js,
        tails.test_main_js.unwrap_or(""),
    ];
    let elide_window_slots = whole_program && {
        let refs = prepared.as_refs();
        !unit_may_construct_window_slots(&refs, &extra_tails, &direct)
    };
    let elide_signed_byte_views = whole_program && {
        let refs = prepared.as_refs();
        !unit_may_use_signed_byte_views(&refs, &extra_tails, &direct)
    };
    let minify_runtime = opts.minify != crate::opts::MinifyMode::Off;
    let bundle_options = RuntimeBundleOptions {
        minify: minify_runtime,
        box_sym_mode,
        elide_window_slots,
        elide_signed_byte_views,
        include_devtools_formatters,
    };
    if minify_runtime {
        let direct_lookup: HashSet<&str> = direct.iter().map(String::as_str).collect();
        let program_idents = {
            let refs = prepared.as_refs();
            let has_bare = items_have_bare_rt_ref(&refs, &direct_lookup)
                || extra_tails
                    .iter()
                    .any(|tail| has_bare_rt_ref(tail, &direct_lookup));
            (!has_bare).then(|| collect_program_idents(&refs, &extra_tails))
        };
        if let Some(program_idents) = program_idents {
            return match crate::runtime_emit::emit_inline_direct_prelude_with_options(
                &direct,
                &program_idents,
                bundle_options,
            ) {
                Ok(prelude) if !prelude.source.is_empty() => {
                    let member_idents: HashMap<&str, &str> = prelude
                        .member_idents
                        .iter()
                        .map(|(k, v)| (k.as_str(), v.as_str()))
                        .collect();
                    rewrite_rt_member_calls_prepared(prepared, &member_idents);
                    *tails.wide_bv_js =
                        rewrite_rt_member_calls_str(tails.wide_bv_js, &member_idents);
                    *tails.classes_js =
                        rewrite_rt_member_calls_str(tails.classes_js, &member_idents);
                    Some(prelude.source)
                }
                Ok(_) => None,
                Err(err) => {
                    dcx.err(format!("mires: {err}"));
                    None
                }
            };
        }
    }

    match crate::runtime_emit::emit_minimal_shim_with_options(
        &direct,
        RuntimeFormat::InlinePrelude,
        bundle_options,
    ) {
        Ok(prelude) if !prelude.is_empty() => Some(prelude),
        Ok(_) => None,
        Err(err) => {
            dcx.err(format!("mires: {err}"));
            None
        }
    }
}

fn source_may_construct_window_slot(source: &str) -> bool {
    if !source.contains("$w") {
        return false;
    }
    let mut delims: Vec<u8> = Vec::new();
    let mut iter = crate::jslex::Lexer::new(source).filter(|tok| !tok.is_trivia());
    let mut prev1: Option<crate::jslex::Token> = None;
    let mut curr = iter.next();
    let mut next1 = iter.next();
    while let Some(tok) = curr {
        let text = tok.text(source);
        match tok.kind {
            TokenKind::String
            | TokenKind::TemplateNoSub
            | TokenKind::TemplateHead
            | TokenKind::TemplateMiddle
            | TokenKind::TemplateTail => {
                if text.contains("$w") {
                    return true;
                }
            }
            TokenKind::Punct => match text {
                "{" => delims.push(b'{'),
                "(" => delims.push(b'('),
                "[" => delims.push(b'['),
                "}" | ")" | "]" => {
                    delims.pop();
                }
                _ => {}
            },
            TokenKind::Ident if text == "$w" => {
                let prev_text = prev1.map(|p| p.text(source));
                let next_text = next1.map(|n| n.text(source));
                let is_member_write = matches!(prev_text, Some("." | "?."))
                    && next_text.is_some_and(is_mutation_punct);
                let is_obj_key = matches!(prev_text, Some("{" | ","))
                    && (next_text == Some(":")
                        || (delims.last() == Some(&b'{') && matches!(next_text, Some("," | "}"))));
                if is_member_write || is_obj_key {
                    return true;
                }
            }
            _ => {}
        }
        prev1 = Some(tok);
        curr = next1;
        next1 = iter.next();
    }
    false
}

fn unit_may_construct_window_slots(
    items: &[&LinkItem],
    extra_slices: &[&str],
    direct: &BTreeSet<String>,
) -> bool {
    if direct.contains("pod_window_slot") {
        return true;
    }
    if extra_slices
        .iter()
        .any(|slice| source_may_construct_window_slot(slice))
    {
        return true;
    }
    let workers = crate::par::num_threads();
    if workers <= 1 || items.len() <= 64 {
        return items
            .iter()
            .any(|item| source_may_construct_window_slot(&item.js));
    }
    let chunks = byte_balanced_item_chunks(items, workers);
    let found = AtomicBool::new(false);
    crate::par::map(&chunks, |chunk| {
        for &item in *chunk {
            if found.load(Ordering::Relaxed) {
                return;
            }
            if source_may_construct_window_slot(&item.js) {
                found.store(true, Ordering::Relaxed);
                return;
            }
        }
    });
    found.load(Ordering::Relaxed)
}

/// Fail-closed lexical scan proving whether a closed whole-program unit can ever request a
/// signed byte view (`byte_sign`, `pod_byte_*`, `byte_slice_ref(p, truthy)`,
/// `slice_from_parts(p, len, -1 | non-1)`, `thin(p, size, truthy)`, or
/// `scale_scalar(p, size, kind, truthy)`).
fn source_may_use_signed_byte_views(source: &str) -> bool {
    if !source.contains(SHIM_NAMESPACE) {
        return false;
    }
    let tokens: Vec<crate::jslex::Token> = crate::jslex::Lexer::new(source)
        .filter(|tok| !tok.is_trivia())
        .collect();
    let len = tokens.len();
    for i in 0..len {
        let tok = tokens[i];
        if tok.kind != TokenKind::Ident || tok.text(source) != SHIM_NAMESPACE {
            continue;
        }
        // Ignore property access like `globalThis.__rt` (the `.__rt` is a property name, not the
        // receiver of a standalone bare reference unless followed by `.` below).
        let next_dot = tokens.get(i + 1).map(|t| (t.kind, t.text(source)));
        if !matches!(next_dot, Some((TokenKind::Punct, "."))) {
            // Bare `__rt` reference or computed lookup `__rt[...]` — fail closed.
            return true;
        }
        let Some(member_tok) = tokens.get(i + 2) else {
            return true;
        };
        if member_tok.kind != TokenKind::Ident {
            return true;
        }
        let member = member_tok.text(source);
        if !matches!(
            member,
            "byte_slice_ref" | "slice_from_parts" | "thin" | "scale_scalar"
        ) {
            continue;
        }
        let Some(open_tok) = tokens.get(i + 3) else {
            return true;
        };
        if open_tok.kind != TokenKind::Punct || open_tok.text(source) != "(" {
            // Helper function value escapes without an immediate call — fail closed.
            return true;
        }
        // Parse top-level arguments inside `(...)` without skipping nested `__rt.*` checks in the
        // outer loop.
        let mut depth = 1usize;
        let mut arg_ranges: Vec<(usize, usize)> = Vec::new();
        let mut arg_start = i + 4;
        let mut j = i + 4;
        let mut closed = false;
        while j < len {
            let t = tokens[j];
            let txt = t.text(source);
            if t.kind == TokenKind::Punct {
                match txt {
                    "(" | "[" | "{" => depth += 1,
                    ")" | "]" | "}" => {
                        depth -= 1;
                        if depth == 0 {
                            if j > arg_start || !arg_ranges.is_empty() {
                                arg_ranges.push((arg_start, j));
                            }
                            closed = true;
                            break;
                        }
                    }
                    "," if depth == 1 => {
                        arg_ranges.push((arg_start, j));
                        arg_start = j + 1;
                    }
                    "..." if depth == 1 => return true,
                    _ => {}
                }
            }
            j += 1;
        }
        if !closed {
            return true;
        }
        let arg_is_literal = |idx: usize, kind: TokenKind, expected: &str| -> bool {
            let Some(&(s, e)) = arg_ranges.get(idx) else {
                return false;
            };
            e == s + 1 && tokens[s].kind == kind && tokens[s].text(source) == expected
        };
        let safe = match member {
            "byte_slice_ref" => {
                arg_ranges.len() <= 1
                    || (arg_ranges.len() == 2 && arg_is_literal(1, TokenKind::Ident, "false"))
            }
            "slice_from_parts" => {
                arg_ranges.len() <= 2
                    || (arg_ranges.len() == 3 && arg_is_literal(2, TokenKind::Number, "1"))
            }
            "thin" => {
                arg_ranges.len() <= 2
                    || (arg_ranges.len() == 3 && arg_is_literal(2, TokenKind::Ident, "false"))
            }
            "scale_scalar" => {
                arg_ranges.len() <= 3
                    || (arg_ranges.len() == 4 && arg_is_literal(3, TokenKind::Ident, "false"))
            }
            _ => false,
        };
        if !safe {
            return true;
        }
    }
    false
}

fn unit_may_use_signed_byte_views(
    items: &[&LinkItem],
    extra_slices: &[&str],
    direct: &BTreeSet<String>,
) -> bool {
    if direct.contains("byte_sign")
        || direct.contains("pod_byte_view")
        || direct.contains("pod_unbyte_view")
        || direct.contains("pod_byte_array_view")
    {
        return true;
    }
    if extra_slices
        .iter()
        .any(|slice| source_may_use_signed_byte_views(slice))
    {
        return true;
    }
    let workers = crate::par::num_threads();
    if workers <= 1 || items.len() <= 64 {
        return items
            .iter()
            .any(|item| source_may_use_signed_byte_views(&item.js));
    }
    let chunks = byte_balanced_item_chunks(items, workers);
    let found = AtomicBool::new(false);
    crate::par::map(&chunks, |chunk| {
        for &item in *chunk {
            if found.load(Ordering::Relaxed) {
                return;
            }
            if source_may_use_signed_byte_views(&item.js) {
                found.store(true, Ordering::Relaxed);
                return;
            }
        }
    });
    found.load(Ordering::Relaxed)
}

fn items_have_bare_rt_ref(items: &[&LinkItem], direct: &HashSet<&str>) -> bool {
    let workers = crate::par::num_threads();
    if workers <= 1 || items.len() <= 64 {
        return items.iter().any(|item| has_bare_rt_ref(&item.js, direct));
    }
    let chunks = byte_balanced_item_chunks(items, workers);
    let found = AtomicBool::new(false);
    crate::par::map(&chunks, |chunk| {
        for &item in *chunk {
            if found.load(Ordering::Relaxed) {
                return;
            }
            if has_bare_rt_ref(&item.js, direct) {
                found.store(true, Ordering::Relaxed);
                return;
            }
        }
    });
    found.load(Ordering::Relaxed)
}

fn collect_idents_borrowed<'a>(source: &'a str, out: &mut HashSet<&'a str>) {
    crate::jslex::for_each_non_trivia_token(source, |tok, text| {
        if tok.kind == TokenKind::Ident {
            out.insert(text);
        }
    });
}

fn collect_program_idents(items: &[&LinkItem], extra_slices: &[&str]) -> BTreeSet<String> {
    let workers = crate::par::num_threads();
    let merged: HashSet<&str> = if workers <= 1 || items.len() <= 32 {
        let mut borrowed = HashSet::new();
        for item in items {
            collect_idents_borrowed(&item.js, &mut borrowed);
        }
        for &slice in extra_slices {
            collect_idents_borrowed(slice, &mut borrowed);
        }
        borrowed
    } else {
        let chunks = byte_balanced_item_chunks(items, workers);
        let mut partials: Vec<HashSet<&str>> = crate::par::map(&chunks, |chunk| {
            let mut local = HashSet::new();
            for &item in *chunk {
                collect_idents_borrowed(&item.js, &mut local);
            }
            local
        });
        let largest_idx = partials
            .iter()
            .enumerate()
            .max_by_key(|(_, set)| set.len())
            .map(|(idx, _)| idx);
        let mut merged = match largest_idx {
            Some(idx) => partials.swap_remove(idx),
            None => HashSet::new(),
        };
        for partial in partials {
            merged.extend(partial);
        }
        for &slice in extra_slices {
            collect_idents_borrowed(slice, &mut merged);
        }
        merged
    };
    let mut sorted: Vec<&str> = merged.into_iter().collect();
    sorted.sort_unstable();
    sorted.into_iter().map(str::to_owned).collect()
}

fn byte_balanced_item_chunks<'a>(
    items: &'a [&'a LinkItem],
    workers: usize,
) -> Vec<&'a [&'a LinkItem]> {
    byte_balanced_indexed_item_chunks(items, workers)
        .into_iter()
        .map(|(_, chunk)| chunk)
        .collect()
}

fn byte_balanced_indexed_item_chunks<'a>(
    items: &'a [&'a LinkItem],
    workers: usize,
) -> Vec<(usize, &'a [&'a LinkItem])> {
    let total_bytes: usize = items.iter().map(|item| item.js.len()).sum();
    let target = (total_bytes / (workers * 8)).max(16 * 1024);
    let mut weighted: Vec<(usize, usize, &'a [&'a LinkItem])> = Vec::with_capacity(workers * 8 + 1);
    let mut start = 0usize;
    let mut acc = 0usize;
    let mut pos = 0usize;
    for (idx, item) in items.iter().enumerate() {
        acc += item.js.len();
        if acc >= target {
            weighted.push((acc, pos, &items[start..=idx]));
            pos += 1;
            start = idx + 1;
            acc = 0;
        }
    }
    if start < items.len() {
        weighted.push((acc, pos, &items[start..]));
    }
    weighted.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    weighted
        .into_iter()
        .map(|(_, pos, chunk)| (pos, chunk))
        .collect()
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

fn is_prop_or_key_window(
    source: &str,
    prev: Option<crate::jslex::Token>,
    next: Option<crate::jslex::Token>,
) -> bool {
    if prev.is_some_and(|p| p.kind == TokenKind::Punct && matches!(p.text(source), "." | "?.")) {
        return true;
    }
    prev.is_some_and(|p| p.kind == TokenKind::Punct && matches!(p.text(source), "{" | ","))
        && next.is_some_and(|n| n.kind == TokenKind::Punct && n.text(source) == ":")
}

/// Returns `true` if `source` contains any lexical `__rt` identifier that cannot be safely
/// rewritten as a direct `__rt.<known_direct_member>` read (for example, bare `__rt`, `__rt[k]`,
/// `__rt?.foo`, `__rt.unknown`, `__rt.foo = ...`, `delete __rt.foo`, or multi-line `__rt\n.foo`).
fn has_bare_rt_ref(source: &str, direct: &HashSet<&str>) -> bool {
    if !source.contains("__rt") {
        return false;
    }
    let mut iter = crate::jslex::Lexer::new(source).filter(|tok| !tok.is_trivia());
    let mut prev3: Option<crate::jslex::Token> = None;
    let mut prev2: Option<crate::jslex::Token> = None;
    let mut prev1: Option<crate::jslex::Token> = None;
    let mut curr = iter.next();
    let mut next1 = iter.next();
    let mut next2 = iter.next();
    let mut next3 = iter.next();

    while let Some(tok) = curr {
        if tok.kind == TokenKind::Ident && tok.text(source) == "__rt" {
            if is_prop_or_key_window(source, prev1, next1) {
                // `globalThis.__rt` / `globalThis?.__rt` is scanned by `runtime_shim` as a runtime
                // reference; fall back rather than omitting `const __rt` / leaving it unrewritten.
                let is_global_this_rt = prev1.is_some_and(|p1| {
                    p1.kind == TokenKind::Punct && matches!(p1.text(source), "." | "?.")
                }) && prev2.is_some_and(|p2| {
                    p2.kind == TokenKind::Ident && p2.text(source) == "globalThis"
                }) && !is_prop_or_key_window(source, prev3, prev1);
                if is_global_this_rt {
                    return true;
                }
            } else {
                let prev_mutates = prev1.is_some_and(|p| {
                    (p.kind == TokenKind::Ident && p.text(source) == "delete")
                        || (p.kind == TokenKind::Punct && matches!(p.text(source), "++" | "--"))
                });
                if prev_mutates {
                    return true;
                }
                let (Some(dot), Some(member)) = (next1, next2) else {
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
                let next_mutates = next3.is_some_and(|n| {
                    n.kind == TokenKind::Punct && is_mutation_punct(n.text(source))
                });
                if next_mutates {
                    return true;
                }
            }
        }
        prev3 = prev2;
        prev2 = prev1;
        prev1 = Some(tok);
        curr = next1;
        next1 = next2;
        next2 = next3;
        next3 = iter.next();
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
    member_idents: &HashMap<&str, &'a str>,
) -> Vec<(usize, usize, &'a str)> {
    if !source.contains("__rt") || member_idents.is_empty() {
        return Vec::new();
    }
    let mut iter = crate::jslex::Lexer::new(source).filter(|tok| !tok.is_trivia());
    let mut prev1: Option<crate::jslex::Token> = None;
    let mut curr = iter.next();
    let mut next1 = iter.next();
    let mut next2 = iter.next();
    let mut spans = Vec::new();
    while let Some(tok) = curr {
        if tok.kind == TokenKind::Ident
            && tok.text(source) == "__rt"
            && !is_prop_or_key_window(source, prev1, next1)
        {
            if let (Some(dot), Some(member)) = (next1, next2) {
                if dot.kind == TokenKind::Punct
                    && dot.text(source) == "."
                    && member.kind == TokenKind::Ident
                    && !crate::jslex::contains_line_terminator(&source[tok.start..member.end])
                {
                    if let Some(&mangled) = member_idents.get(member.text(source)) {
                        spans.push((tok.start, member.end, mangled));
                        prev1 = Some(member);
                        curr = iter.next();
                        next1 = iter.next();
                        next2 = iter.next();
                        continue;
                    }
                }
            }
        }
        prev1 = Some(tok);
        curr = next1;
        next1 = next2;
        next2 = iter.next();
    }
    spans
}

fn rewrite_rt_member_calls_prepared<'a>(
    prepared: &mut PreparedItems<'a>,
    member_idents: &HashMap<&str, &str>,
) {
    match prepared {
        PreparedItems::Borrowed(items) => {
            let slice = *items;
            let rewrite_one = |orig: &'a LinkItem| -> PreparedItem<'a> {
                match rewrite_rt_member_calls_from_ref(orig, member_idents) {
                    Some((js, map)) => {
                        PreparedItem::Owned(Box::new(slim_clone_item(orig, js, map)))
                    }
                    None => PreparedItem::Borrowed(orig),
                }
            };
            let workers = crate::par::num_threads();
            let mixed: Vec<PreparedItem<'a>> = if slice.len() > 64 && workers > 1 {
                let n_chunks = (workers * 8).clamp(1, slice.len());
                let chunk_size = slice.len().div_ceil(n_chunks).max(1);
                let chunks: Vec<&'a [&'a LinkItem]> = slice.chunks(chunk_size).collect();
                crate::par::map(&chunks, |chunk| {
                    chunk
                        .iter()
                        .map(|&orig| rewrite_one(orig))
                        .collect::<Vec<_>>()
                })
                .into_iter()
                .flatten()
                .collect()
            } else {
                slice.iter().map(|&orig| rewrite_one(orig)).collect()
            };
            *prepared = PreparedItems::Mixed(mixed);
        }
        PreparedItems::Owned(owned_items) => {
            if owned_items.len() > 1 && crate::par::num_threads() > 1 {
                crate::par::for_each_mut(owned_items, |item| {
                    rewrite_rt_member_calls_in_item(item, member_idents);
                });
            } else {
                for item in owned_items.iter_mut() {
                    rewrite_rt_member_calls_in_item(item, member_idents);
                }
            }
        }
        PreparedItems::Mixed(mixed_items) => {
            let rewrite_slot = |slot: &mut PreparedItem<'a>| match slot {
                PreparedItem::Borrowed(orig) => {
                    let orig = *orig;
                    if let Some((js, map)) = rewrite_rt_member_calls_from_ref(orig, member_idents) {
                        *slot = PreparedItem::Owned(Box::new(slim_clone_item(orig, js, map)));
                    }
                }
                PreparedItem::Owned(item) => {
                    rewrite_rt_member_calls_in_item(item, member_idents);
                }
            };
            if mixed_items.len() > 1 && crate::par::num_threads() > 1 {
                crate::par::for_each_mut(mixed_items, rewrite_slot);
            } else {
                for slot in mixed_items.iter_mut() {
                    rewrite_slot(slot);
                }
            }
        }
    }
}

fn rewrite_rt_member_calls_from_ref(
    orig: &LinkItem,
    member_idents: &HashMap<&str, &str>,
) -> Option<(String, ItemMap)> {
    let spans = collect_rt_member_spans(&orig.js, member_idents);
    if spans.is_empty() {
        return None;
    }
    let source = &orig.js;
    let mut out = String::with_capacity(source.len());
    let mut output_cursor = 0usize;
    let mut scan_cursor = 0usize;
    let mut line = 0u32;
    let mut col = 0u32;
    let track_map = !orig.map.segments.is_empty();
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

    let mut map = orig.map.clone();
    if track_map {
        for segment in &mut map.segments {
            segment.col = adjust_column(segment.line, segment.col, &replacements);
        }
    }
    Some((out, map))
}

fn rewrite_rt_member_calls_str(source: &str, member_idents: &HashMap<&str, &str>) -> String {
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

fn rewrite_rt_member_calls_in_item(item: &mut LinkItem, member_idents: &HashMap<&str, &str>) {
    if let Some((js, map)) = rewrite_rt_member_calls_from_ref(item, member_idents) {
        item.js = js;
        item.map = map;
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

pub(super) fn root_identity(item: &LinkItem) -> String {
    match item.jir.summary().and_then(|summary| summary.key.item) {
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

fn test_main_export(unit: &Unit<'_>) -> Option<String> {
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

struct FinalizeUnitContext<'a> {
    starts: &'a [u32],
    renames: &'a BTreeMap<String, String>,
    extra_slices: &'a [&'a str],
    non_inline_members: Option<BTreeSet<String>>,
    synthesized_test_main: bool,
}

fn build_item_bytes(items: &[&LinkItem]) -> BTreeMap<JsName, usize> {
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
    renamed_refs: &[&LinkItem],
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
    let mut dynamic_imports = BTreeSet::new();
    let workers = crate::par::num_threads();
    if renamed_refs.len() > 256 && workers > 1 {
        let chunks = byte_balanced_item_chunks(renamed_refs, workers);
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
        for item in renamed_refs {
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

fn prepare_declarations(path: &Path, unit: &Unit<'_>) -> Result<PreparedDeclarations, String> {
    let dts_path = dts_path_for(path);
    let file_name = ArtifactPath::from_file_name(&dts_path).map_err(|err| {
        format!(
            "cannot write declarations for `{}`: {err}",
            dts_path.display()
        )
    })?;
    let contents = crate::dts::module_dts(&unit.label, &unit.items).into_bytes();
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

fn finalize_unit_outputs(
    dcx: &Sink,
    opts: &Opts,
    sources: &BTreeMap<String, String>,
    unit: &Unit<'_>,
    text: &mut String,
    renamed_refs: &[&LinkItem],
    mut ctx: FinalizeUnitContext<'_>,
) -> (BTreeMap<JsName, usize>, BTreeMap<String, Artifact>) {
    let want_item_bytes = opts.optimization_report.is_some();
    let emit_dts = opts.dts && unit.dest.emits_public_exports();
    let Some(path) = unit.dest.path() else {
        let item_bytes = if want_item_bytes {
            build_item_bytes(renamed_refs)
        } else {
            BTreeMap::new()
        };
        return (item_bytes, BTreeMap::new());
    };
    let source_map_plan = opts
        .source_map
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
                    scope.spawn(|| write_and_hash_declarations(prepare_declarations(path, unit)))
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
            let dts_outcome =
                emit_dts.then(|| write_and_hash_declarations(prepare_declarations(path, unit)));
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

    // Stage A: overlap source-map generation with item-byte accounting, metadata extraction, and
    // `.d.ts` synthesis.
    let (map_bytes, item_bytes, mut meta, dts_prep) = if parallel {
        std::thread::scope(|scope| {
            let sm_handle = scope.spawn(|| {
                crate::sourcemap::build_bytes(sources, text, renamed_refs, ctx.starts, &plan.file)
            });
            let item_bytes = if want_item_bytes {
                build_item_bytes(renamed_refs)
            } else {
                BTreeMap::new()
            };
            let meta = build_program_metadata(opts, unit, renamed_refs, &ctx);
            let dts_prep = emit_dts.then(|| prepare_declarations(path, unit));
            let map_bytes = sm_handle.join().expect("source map worker panicked");
            (map_bytes, item_bytes, meta, dts_prep)
        })
    } else {
        let map_bytes =
            crate::sourcemap::build_bytes(sources, text, renamed_refs, ctx.starts, &plan.file);
        let item_bytes = if want_item_bytes {
            build_item_bytes(renamed_refs)
        } else {
            BTreeMap::new()
        };
        let meta = build_program_metadata(opts, unit, renamed_refs, &ctx);
        let dts_prep = emit_dts.then(|| prepare_declarations(path, unit));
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
fn has_dynamic_import_candidate(text: &str) -> bool {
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
fn collect_dynamic_relative_imports(text: &str) -> BTreeSet<String> {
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
    let style = match opts.minify.is_enabled() {
        true => jsast::Style::Compact,
        false => jsast::Style::Readable,
    };
    let name = JsName::new(SHIM_NAMESPACE.to_owned());
    LinkItem {
        name: name.clone(),
        kind: ItemKind::Import,
        js: jsast::program_to_string_styled_for_target(
            std::slice::from_ref(&decl),
            style,
            opts.ecma_target,
        ),
        refs: Default::default(),
        zombies: Vec::new(),
        linkage: Linkage::fixed(name),
        debug_path: source,
        crate_name: "generated".to_owned(),
        synthesized: None,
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

    if unit.dest.emits_public_exports() {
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
    match opts.minify.is_enabled() {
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
    let compact = opts.minify.is_enabled();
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

    let mut pending: [bool; 2] = [
        !table.contains_key(specs[0].0),
        !table.contains_key(specs[1].0),
    ];
    if !pending[0] && !pending[1] {
        return;
    }
    let mut found = [false; 2];
    for item in table.values() {
        if item.refs.is_empty() {
            continue;
        }
        if pending[0] && !found[0] && item.refs.contains(specs[0].0) {
            found[0] = true;
            pending[0] = false;
        }
        if pending[1] && !found[1] && item.refs.contains(specs[1].0) {
            found[1] = true;
            pending[1] = false;
        }
        if !pending[0] && !pending[1] {
            break;
        }
    }

    for ((symbol, compact_js, readable_js), is_referenced) in specs.into_iter().zip(found) {
        if !is_referenced {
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
                synthesized: None,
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
fn scan_items_for_missing_stubs<'a>(
    table: &BTreeMap<JsName, LinkItem>,
    items: &[&'a LinkItem],
    live_in_table: &HashSet<&str>,
) -> (Vec<&'a str>, Vec<&'a JsName>) {
    let mut checked: HashSet<&'a str> = HashSet::new();
    let mut wbg_found: Vec<&'a str> = Vec::new();
    let mut missing_found: Vec<&'a JsName> = Vec::new();
    for &item in items {
        for referenced in &item.refs {
            let name_str = referenced.as_str();
            if live_in_table.contains(name_str) || !checked.insert(name_str) {
                continue;
            }
            let is_wbg = is_wasm_bindgen_symbol(name_str);
            // The namer's 16-hex `$h` suffix is what makes an identifier certainly an item's
            // name rather than a local, a property or a JavaScript builtin. See `naming.rs`.
            let is_namer = !is_wbg && is_namer_name(name_str);
            if !is_wbg && !is_namer {
                continue;
            }
            if table.contains_key(referenced) {
                continue;
            }
            if is_wbg {
                wbg_found.push(name_str);
            } else {
                missing_found.push(referenced);
            }
        }
    }
    (wbg_found, missing_found)
}

fn collect_missing_stubs_from_live(
    table: &BTreeMap<JsName, LinkItem>,
    live_items: &[&LinkItem],
    live_in_table: &HashSet<&str>,
    wbg_missing: &mut BTreeSet<String>,
) -> Vec<LinkItem> {
    let workers = crate::par::num_threads();
    let mut missing_names: BTreeSet<&JsName> = BTreeSet::new();
    if live_items.len() > 256 && workers > 1 {
        let n_chunks = (workers * 4).clamp(1, live_items.len());
        let chunk_size = live_items.len().div_ceil(n_chunks).max(1);
        let chunks: Vec<&[&LinkItem]> = live_items.chunks(chunk_size).collect();
        let partials = crate::par::map(&chunks, |chunk| {
            scan_items_for_missing_stubs(table, chunk, live_in_table)
        });
        for (wbg_found, missing_found) in partials {
            wbg_missing.extend(wbg_found.into_iter().map(str::to_owned));
            missing_names.extend(missing_found);
        }
    } else {
        let (wbg_found, missing_found) =
            scan_items_for_missing_stubs(table, live_items, live_in_table);
        wbg_missing.extend(wbg_found.into_iter().map(str::to_owned));
        missing_names.extend(missing_found);
    }

    missing_names
        .into_iter()
        .map(|referenced| {
            let name_str = referenced.as_str();
            let js = format!(
                "\nfunction {name_str}() {{\n  throw new Error(\"mires: `{name_str}` was \
                 never codegenned; the monomorphization collector proved every call to it \
                 unreachable\");\n}}\n",
            );
            LinkItem {
                name: referenced.clone(),
                kind: ItemKind::Fn,
                js,
                refs: Default::default(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: format!("stub for `{name_str}`"),
                crate_name: "generated".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: Default::default(),
            }
        })
        .collect()
}

/// Resolve missing references and report unsupported wasm-bindgen imports in any unit.
pub(crate) fn stub_missing_checked(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
) -> Vec<LinkItem> {
    let mut live_items: Vec<&LinkItem> = Vec::with_capacity(reachable.len());
    let mut live_in_table: HashSet<&str> = HashSet::with_capacity(reachable.len());
    for name in reachable {
        if let Some(item) = table.get(name) {
            live_items.push(item);
            live_in_table.insert(item.name.as_str());
        }
    }
    stub_missing_checked_with_live(dcx, table, &live_items, &live_in_table)
}

/// Like [`stub_missing_checked`], reusing pre-resolved live items and membership set.
pub(super) fn stub_missing_checked_with_live(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    live_items: &[&LinkItem],
    live_in_table: &HashSet<&str>,
) -> Vec<LinkItem> {
    let mut wbg_missing: BTreeSet<String> = BTreeSet::new();
    let stubs = collect_missing_stubs_from_live(table, live_items, live_in_table, &mut wbg_missing);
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

    use crate::jir::Body;
    use crate::opts::{EsmConfig, OptimizerConfig, RuntimeDelivery};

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
            synthesized: None,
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
            "mires-link-{tag}-{}-{}",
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
        let esm_opts = Opts {
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::None,
            ..Opts::default()
        };
        let dcx = Sink::new();
        let unit = Unit {
            label: "entry".to_owned(),
            dest: UnitDest::File(esm_path.clone()),
            items: vec![&default_fn, &helper_fn],
            exports: BTreeSet::new(),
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
        let min_opts = Opts {
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::None,
            minify: crate::opts::MinifyMode::All,
            ..Opts::default()
        };
        let dcx_m = Sink::new();
        let min_unit = Unit {
            label: "entry".to_owned(),
            dest: UnitDest::File(min_path.clone()),
            items: vec![&default_fn, &helper_fn],
            exports: BTreeSet::new(),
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

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_export_class_emits_clean_class_esm_and_manifest_exports() {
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
            synthesized: None,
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
        let esm_opts = Opts {
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::None,
            ..Opts::default()
        };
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

        let esm_opts = Opts {
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::None,
            ..Opts::default()
        };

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
        let opts = Opts {
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::None,
            ..Opts::default()
        };
        let dcx = Sink::new();
        let units = vec![
            Unit {
                label: "entry".to_owned(),
                dest: UnitDest::File(entry_path.clone()),
                items: vec![&load_fn],
                exports: BTreeSet::new(),
                test_main: None,
            },
            Unit {
                label: "counter".to_owned(),
                dest: UnitDest::File(counter_path),
                items: vec![&counter_fn],
                exports: BTreeSet::new(),
                test_main: None,
            },
        ];
        let mut printed = print_units_with_opts(&dcx, &opts, &BTreeMap::new(), &units, false);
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
            &mut printed,
            "entry",
            Some(&entry_path),
            false,
            None,
        );
        for unit in &mut printed[1..] {
            deployment
                .artifacts
                .extend(std::mem::take(&mut unit.artifacts));
        }
        finalize_deployment_manifest(&dcx, &entry_path, deployment);
        assert_eq!(dcx.errors(), 0);
        let written = ValidatedManifest::read(&mires_jsast::artifact::manifest_path(&entry_path))
            .expect("read finalized manifest");
        assert_eq!(
            written.manifest().artifacts["entry.mjs"]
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
        assert!(msg.contains("mires-web"), "{msg}");
        assert!(msg.contains("mires_web"), "{msg}");
        assert!(msg.contains("mires::js_bindings!"), "{msg}");
    }

    #[test]
    fn getrandom_weak_fallbacks_resolve_respect_overrides_and_tree_shake() {
        let dir = temp_dir("getrandom-fallbacks");
        let inline_opts = Opts {
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::Inline,
            ..Opts::default()
        };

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
        let ext_opts = Opts {
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::External {
                shim_module: "./shim.mjs".to_owned(),
            },
            ..Opts::default()
        };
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
        let inline_opts = Opts {
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::Inline,
            ..Opts::default()
        };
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
        let ext_opts = Opts {
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::default(),
            ..Opts::default()
        };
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
        let opts = Opts {
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::Inline,
            minify: crate::opts::MinifyMode::All,
            source_map: true,
            ..Opts::default()
        };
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
            &Opts {
                module: EsmConfig::default(),
                runtime: RuntimeDelivery::Inline,
                minify: crate::opts::MinifyMode::All,
                ..Opts::default()
            },
            &BTreeMap::new(),
            &[Unit {
                label: "bare".to_owned(),
                dest: UnitDest::File(bare_path.clone()),
                items: vec![&bare_fn],
                exports: BTreeSet::new(),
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
            synthesized: None,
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
        let esm_speed = Opts {
            module: EsmConfig::default(),
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            optimizer: OptimizerConfig::on(),
            ..Opts::default()
        };
        let renamed_esm = rename_unit_items(
            &[&s_let, &s_let_init, &s_const],
            &esm_speed,
            &BTreeMap::new(),
            &BTreeSet::new(),
        );
        assert_eq!(renamed_esm[0].js, "var $r1;\n");
        assert_eq!(renamed_esm[0].map.segments[0].col, 4);
        assert!(matches!(
            renamed_esm[0].jir,
            crate::item::LinkJir::Synthesized
        ));
        assert_eq!(renamed_esm[1].js, "// hi\nvar $__mires_i64_hi = 0;\n");
        assert_eq!(renamed_esm[2].js, "const $c1 = 42;\n");

        // ESM + ReleaseSpeed with optimizer off keeps `let ` (matching `esm_var_statics`).
        let esm_speed_unopt = Opts {
            module: EsmConfig::default(),
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            optimizer: OptimizerConfig::default(),
            ..Opts::default()
        };
        let renamed_unopt = rename_unit_items(
            &[&s_let],
            &esm_speed_unopt,
            &BTreeMap::new(),
            &BTreeSet::new(),
        );
        assert_eq!(renamed_unopt[0].js, "let $r1;\n");

        // ESM + ReleaseSize must NOT rewrite `let ` -> `var `.
        let esm_size = Opts {
            module: EsmConfig::default(),
            profile: Some(crate::opts::Profile::ReleaseSize),
            optimizer: OptimizerConfig::on(),
            ..Opts::default()
        };
        let renamed_size = rename_unit_items(
            &[&s_let, &s_let_init, &s_const],
            &esm_size,
            &BTreeMap::new(),
            &BTreeSet::new(),
        );
        assert_eq!(renamed_size[0].js, "let $r1;\n");
        assert!(has_bare_rt_ref(
            "function f(s) { return globalThis.__rt.bstr_in(s); }",
            &HashSet::from(["bstr_in"])
        ));
    }

    #[test]
    fn select_box_sym_mode_enables_fast_direct_only_when_no_aggregate_escapes() {
        use mires_object::jir::interns::Interns;
        use mires_object::jir::semantic::{AbiSignature, DefinitionId, FnBody, ItemId, Signature};
        use mires_object::jir::types::{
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
            );
            item
        };

        let opt_inline = Opts {
            optimizer: OptimizerConfig::on(),
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::Inline,
            ..Opts::default()
        };
        let unopt_inline = Opts {
            optimizer: OptimizerConfig::default(),
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::Inline,
            ..Opts::default()
        };

        // 1. Scalar-only exported JIR function under optimized single-unit build -> FastDirect.
        let scalar_fn = mk_jir_export("bench_run", vec![u32_ty], u32_ty, BodySemantic::Ordinary);
        let scalar_unit = Unit {
            label: "bench".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&scalar_fn],
            exports: BTreeSet::new(),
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
        let opt_min = Opts {
            optimizer: OptimizerConfig::on(),
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::Inline,
            minify: crate::opts::MinifyMode::All,
            ..Opts::default()
        };
        let scalar_unit_min = Unit {
            label: "bench".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&scalar_fn],
            exports: BTreeSet::new(),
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
            test_main: None,
        };
        assert_eq!(
            select_box_sym_mode(&opt_inline, 1, &plain_unit),
            BoxSymMode::NonEnumerable
        );
    }

    #[test]
    fn select_box_sym_mode_with_prescan_respects_prescan_and_boundary_safety() {
        use mires_object::jir::interns::Interns;
        use mires_object::jir::semantic::{AbiSignature, DefinitionId, FnBody, ItemId, Signature};
        use mires_object::jir::types::{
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
            );
            item
        };

        let opt_inline = Opts {
            optimizer: OptimizerConfig::on(),
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::Inline,
            ..Opts::default()
        };
        let unopt_inline = Opts {
            optimizer: OptimizerConfig::default(),
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::Inline,
            ..Opts::default()
        };

        let scalar_fn = mk_jir_export("bench_run", vec![u32_ty], u32_ty, BodySemantic::Ordinary);
        let agg_fn = mk_jir_export("make_agg", vec![u32_ty], struct_ty, BodySemantic::JsExport);
        let plain_fn = make_exported_fn(
            "no_jir".to_owned(),
            "function no_jir(){return 1;}\n".to_owned(),
        );
        let user_import = LinkItem {
            name: JsName::new("user_import".to_owned()),
            kind: ItemKind::Import,
            js: "import * as user_import from \"./host.js\";\n".to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "user_import".to_owned(),
            crate_name: "app".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: crate::item::LinkJir::Synthesized,
        };

        let scalar_unit = Unit {
            label: "scalar-prescan".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&scalar_fn],
            exports: BTreeSet::new(),
            test_main: None,
        };
        assert_eq!(
            select_box_sym_mode_with_prescan(
                &opt_inline,
                1,
                &scalar_unit,
                crate::link::BoxSymPrescan::BodiesSafe,
            ),
            BoxSymMode::FastDirect
        );
        assert_eq!(
            select_box_sym_mode_with_prescan(
                &opt_inline,
                1,
                &scalar_unit,
                crate::link::BoxSymPrescan::NeedsNonEnumerable,
            ),
            BoxSymMode::NonEnumerable
        );
        assert_eq!(
            select_box_sym_mode_with_prescan(
                &unopt_inline,
                1,
                &scalar_unit,
                crate::link::BoxSymPrescan::BodiesSafe,
            ),
            BoxSymMode::NonEnumerable
        );

        let plain_unit = Unit {
            label: "plain-prescan".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&plain_fn],
            exports: BTreeSet::new(),
            test_main: None,
        };
        assert_eq!(
            select_box_sym_mode_with_prescan(
                &opt_inline,
                1,
                &plain_unit,
                crate::link::BoxSymPrescan::BodiesSafe,
            ),
            BoxSymMode::NonEnumerable
        );

        let agg_unit = Unit {
            label: "agg-prescan".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&agg_fn],
            exports: BTreeSet::new(),
            test_main: None,
        };
        assert_eq!(
            select_box_sym_mode_with_prescan(
                &opt_inline,
                1,
                &agg_unit,
                crate::link::BoxSymPrescan::BodiesSafe,
            ),
            BoxSymMode::NonEnumerable
        );

        let import_unit = Unit {
            label: "import-prescan".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&scalar_fn, &user_import],
            exports: BTreeSet::new(),
            test_main: None,
        };
        assert_eq!(
            select_box_sym_mode_with_prescan(
                &opt_inline,
                1,
                &import_unit,
                crate::link::BoxSymPrescan::BodiesSafe,
            ),
            BoxSymMode::NonEnumerable
        );
    }

    #[test]
    fn host_call_may_expose_box_sym_allows_primitive_host_block_and_rejects_agg() {
        use mires_object::jir::interns::Interns;
        use mires_object::jir::semantic::{DefinitionId, ItemId};
        use mires_object::jir::types::{
            AdtKind, AdtMeta, IntWidth, JsFacts, LayoutFacts, TypeDescriptor,
        };
        // Primitive-only Host(Block) (e.g. entropy/logging) does NOT disable FastDirect, while a
        // Host(Block) taking an aggregate/pointer argument still fails closed to NonEnumerable.
        let mut host_interns = Interns::new();
        let h_u32 = TypeId(1);
        let h_struct = TypeId(2);
        let h_ref_struct = TypeId(3);
        let h_name = host_interns.strings.intern("Agg".to_owned());
        let h_arg = host_interns.strings.intern("a".to_owned());
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let mk_js = |peeled, is_indirect| JsFacts {
            int: None,
            is_indirect,
            needs_clone: false,
            peeled,
            transparent: None,
            crosses_transparent_union: false,
            enum_repr: None,
            unsized_tail: None,
            byte_element: false,
            pointer_form: None,
            fields: Vec::new(),
        };
        host_interns.types.insert(TypeDescriptor {
            id: h_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: mk_js(h_u32, false),
        });
        host_interns.types.insert(TypeDescriptor {
            id: h_struct,
            name: Some(h_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 5,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: h_name,
                    fields: vec![],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, nz4),
            js: mk_js(h_struct, true),
        });
        host_interns.types.insert(TypeDescriptor {
            id: h_ref_struct,
            name: None,
            kind: TypeKind::Reference {
                pointee: h_struct,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: mk_js(h_ref_struct, false),
        });
        let mk_host_call = |arg_ty: TypeId| mires_object::jir::semantic::Call {
            callee: mires_object::jir::semantic::Callee::Direct(
                mires_object::jir::semantic::DirectItemRef {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 9,
                        },
                        instantiation: 0,
                    },
                    link_name: h_arg,
                },
            ),
            arguments: vec![mires_object::jir::semantic::Operand {
                kind: mires_object::jir::semantic::OperandKind::Copy(
                    mires_object::jir::semantic::Place {
                        local: mires_object::jir::semantic::LocalId(0),
                        projection: Vec::new(),
                        ty: arg_ty,
                    },
                ),
                ty: arg_ty,
            }],
            destination: mires_object::jir::semantic::Place {
                local: mires_object::jir::semantic::LocalId(0),
                projection: Vec::new(),
                ty: h_u32,
            },
            target: None,
            unwind: mires_object::jir::semantic::Unwind::Continue,
            semantic: CallSemantic::Host(HostPayload::Block(mires_object::jir::interns::BytesId(
                0,
            ))),
            track_caller: mires_object::jir::origin::CallerLocation::None,
        };
        assert!(!host_call_may_expose_box_sym(
            Some(&host_interns.types),
            &mk_host_call(h_u32)
        ));
        assert!(host_call_may_expose_box_sym(
            Some(&host_interns.types),
            &mk_host_call(h_ref_struct)
        ));
    }

    #[test]
    fn fast_dynamic_import_precheck_matches_full_lexer_on_edge_cases() {
        fn ref_collect(text: &str) -> BTreeSet<String> {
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
                            if unquoted.len() > 2
                                && unquoted.starts_with("./")
                                && !unquoted.contains('\\')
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

        // Fast-skip negatives: zero `jslex` needed.
        for negative in [
            "",
            "function important(x) { return x + 1; }\n",
            "import * as __rt from \"./shim.js\";\n",
            "import { a, b } from './shared.mjs';\n",
            "const p = import(\"node:fs\");\n",
            "const q = import('../parent.mjs');\n",
            "const r = import(dynamicPath);\n",
        ] {
            assert!(
                !has_dynamic_import_candidate(negative),
                "unexpected candidate hit for `{negative}`"
            );
            assert!(ref_collect(negative).is_empty());
            assert!(collect_dynamic_relative_imports(negative).is_empty());
        }

        let cases = [
            "// import(\"./commented.mjs\")\n",
            "/* import('./block.mjs') */\n",
            "const s = \"import(\\\"./in_double.mjs\\\")\";\n",
            "const t = 'import(\"./in_single.mjs\")';\n",
            "const tpl = `import(\"./in_tpl.mjs\") ${import(\"./inside_tpl.mjs\")}`;\n",
            "foo.import(\"./method.mjs\");\n",
            "foo?.import('./opt.mjs');\n",
            "import(\"./chunk.mjs\");\n",
            "import ( './a.mjs' );\n",
            "import /* c */ (\"./after_comment.mjs\");\n",
            "import( /* c */ './before_spec.mjs' );\n",
            "import\u{00a0}(\"./after_nbsp.mjs\");\n",
            "import(\u{2028}\"./after_ls.mjs\");\n",
            "import(\"./\");\n",
            "import(\"./esc\\\\a.mjs\");\n",
            "import(import(\"./nested.mjs\"));\n",
            "import(\"foo\" + import(\"./second.mjs\"));\n",
            "0nimport(\"./after_bigint.mjs\");\n",
        ];
        for case in cases {
            assert_eq!(
                collect_dynamic_relative_imports(case),
                ref_collect(case),
                "mismatch on `{case}`"
            );
        }
        let combined = cases.concat();
        assert_eq!(
            collect_dynamic_relative_imports(&combined),
            ref_collect(&combined)
        );
    }

    #[test]
    fn fast_root_identity_matches_formatted_hex() {
        use mires_object::jir::semantic::{DefinitionId, ItemId};

        let plain = make_exported_fn(
            "my_export".to_owned(),
            "function my_export(){}\n".to_owned(),
        );
        assert_eq!(root_identity(&plain), "export:my_export");

        for (crate_id, local_hash, instantiation) in [
            (0u64, 0u64, 0u128),
            (u64::MAX, u64::MAX, u128::MAX),
            (
                0x0123_4567_89ab_cdef,
                0x0000_00ff_dead_beef,
                0x0011_2233_4455_6677_8899_aabb_ccdd_eeff,
            ),
        ] {
            let mut item = make_exported_fn("f".to_owned(), "function f(){}\n".to_owned());
            item.jir =
                crate::item::LinkJir::from_summary(crate::jir::ItemSummary::synthetic_available(
                    JsName::new("f".to_owned()),
                    Some(ItemId {
                        definition: DefinitionId {
                            crate_id,
                            local_hash,
                        },
                        instantiation,
                    }),
                ));
            assert_eq!(
                root_identity(&item),
                format!("rust:{crate_id:016x}:{local_hash:016x}:{instantiation:032x}")
            );
        }
    }

    #[test]
    fn parallel_sidecar_emission_and_source_map_write_error_rollback() {
        let dir = temp_dir("sidecar-emit");
        let out_path = dir.join("bundle.mjs");
        let mut run_fn = make_exported_fn(
            "run".to_owned(),
            "function run(x) {\n  return __rt.bstr_in(x);\n}\n".to_owned(),
        );
        run_fn.map = ItemMap {
            sources: vec!["src/main.rs".to_owned()],
            names: vec!["run".to_owned()],
            segments: vec![crate::item::MapSegment {
                line: 0,
                col: 0,
                source: 0,
                src_line: 1,
                src_col: 0,
                name: Some(0),
            }],
        };
        let sources = BTreeMap::from([("src/main.rs".to_owned(), "pub fn run() {}\n".to_owned())]);
        let opts = Opts {
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::External {
                shim_module: "./shim.mjs".to_owned(),
            },
            source_map: true,
            dts: true,
            ..Opts::default()
        };

        let dcx = Sink::new();
        let printed = print_units_with_opts(
            &dcx,
            &opts,
            &sources,
            &[Unit {
                label: "bundle".to_owned(),
                dest: UnitDest::File(out_path),
                items: vec![&run_fn],
                exports: BTreeSet::new(),
                test_main: None,
            }],
            true,
        );
        assert_eq!(dcx.errors(), 0);
        let unit = &printed[0];
        assert!(unit.text.ends_with("//# sourceMappingURL=bundle.mjs.map\n"));
        assert!(unit.text.contains("__rt._bv_enable;"));
        let map_disk = fs::read(dir.join("bundle.mjs.map")).expect("read .map");
        let dts_disk = fs::read(dir.join("bundle.d.mts")).expect("read .d.mts");
        assert_eq!(
            unit.artifacts["bundle.mjs"].sha256,
            mires_jsast::artifact::Sha256Hex::digest(unit.text.as_bytes())
        );
        assert_eq!(
            unit.artifacts["bundle.mjs.map"].sha256,
            mires_jsast::artifact::Sha256Hex::digest(&map_disk)
        );
        assert_eq!(
            unit.artifacts["bundle.d.mts"].sha256,
            mires_jsast::artifact::Sha256Hex::digest(&dts_disk)
        );
        let rt = unit.artifacts["bundle.mjs"]
            .runtime
            .as_ref()
            .expect("external runtime requirement");
        assert!(rt.direct.contains("bstr_in"));
        assert!(rt.direct.contains("_bv_enable"));

        // Missing parent directory triggers `.map` write failure rollback: no trailing comment,
        // no `source_map` artifact, and program SHA-256 matches the rolled-back text.
        let bad_path = dir.join("missing_parent").join("bundle.mjs");
        let dcx_err = Sink::new();
        let printed_err = print_units_with_opts(
            &dcx_err,
            &opts,
            &sources,
            &[Unit {
                label: "bundle".to_owned(),
                dest: UnitDest::File(bad_path),
                items: vec![&run_fn],
                exports: BTreeSet::new(),
                test_main: None,
            }],
            false,
        );
        assert_eq!(dcx_err.errors(), 2, "expected .map and .d.mts write errors");
        let err_unit = &printed_err[0];
        assert!(!err_unit.text.contains("sourceMappingURL"));
        assert!(err_unit.artifacts["bundle.mjs"].source_map.is_none());
        assert!(err_unit.artifacts["bundle.mjs"].declarations.is_none());
        assert_eq!(
            err_unit.artifacts["bundle.mjs"].sha256,
            mires_jsast::artifact::Sha256Hex::digest(err_unit.text.as_bytes())
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_item_renames_and_rename_unit_items_are_bit_identical_to_sequential() {
        let mk_internal = |name: String, js: String, map: ItemMap| LinkItem {
            name: JsName::new(name.clone()),
            kind: ItemKind::Fn,
            js,
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name,
            crate_name: "demo".to_owned(),
            synthesized: None,
            map,
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };

        // > 300 items exercises the parallel byte-balanced chunk paths in `compute_item_renames`,
        // `rename_unit_items`, `collect_program_idents`, `items_have_bare_rt_ref`, and
        // `stub_missing_checked_with_live`.
        let mut owned: Vec<LinkItem> = Vec::with_capacity(320);
        owned.push(mk_internal(
            "exp".to_owned(),
            "function exp(x){return x+1;}\n".to_owned(),
            ItemMap::default(),
        ));
        owned.push(mk_internal(
            "$a".to_owned(),
            "function $a(x){return x*2;}\n".to_owned(),
            ItemMap::default(),
        ));
        owned.push(make_exported_fn(
            "public_entry".to_owned(),
            "function public_entry(d){let $b=d.$a;return exp($b)+fn_000$h0123456789abcdef(d);}\n"
                .to_owned(),
        ));
        for idx in 0..310usize {
            let name = format!("fn_{idx:03}$h{idx:016x}");
            let callee = format!("fn_{:03}$h{:016x}", (idx + 1) % 310, (idx + 1) % 310);
            let js = if idx % 17 == 0 {
                format!(
                    "function {name}(d){{\n  const msg=\"😀\";\n  return {callee}(d)+{{exp:d.exp}}.exp+__rt.bstr_in(msg);\n}}\n"
                )
            } else {
                format!("function {name}(x){{return {callee}(x)+$a(x)+1;}}\n")
            };
            let map = if idx % 17 == 0 {
                let line2 = js.lines().nth(2).unwrap();
                let col_callee = line2.find(&callee).unwrap() as u32;
                ItemMap {
                    sources: vec!["src/mod.rs".to_owned()],
                    names: vec![name.clone()],
                    segments: vec![
                        crate::item::MapSegment {
                            line: 0,
                            col: 9,
                            source: 0,
                            src_line: 1,
                            src_col: 0,
                            name: Some(0),
                        },
                        crate::item::MapSegment {
                            line: 2,
                            col: col_callee,
                            source: 0,
                            src_line: 3,
                            src_col: 2,
                            name: None,
                        },
                    ],
                }
            } else {
                ItemMap::default()
            };
            owned.push(mk_internal(name, js, map));
        }

        let refs: Vec<&LinkItem> = owned.iter().collect();
        let prologues = vec![prologue("unit0"), prologue("unit1")];
        let mut corpus = String::new();
        for p in &prologues {
            corpus.push_str(p);
        }
        for item in &refs {
            corpus.push_str(&item.js);
        }

        let expected_renames = crate::minify::item_renames(&corpus, &refs);
        let parallel_renames = compute_item_renames(&prologues, &refs);
        assert_eq!(parallel_renames, expected_renames);
        assert!(!parallel_renames.contains_key("exp"));
        assert!(!parallel_renames.contains_key("$a"));
        assert!(parallel_renames.values().all(|v| v != "$a" && v != "$b"));

        let opts = Opts {
            minify: crate::opts::MinifyMode::All,
            ..Opts::default()
        };
        let parallel_renamed = rename_unit_items(&refs, &opts, &parallel_renames, &BTreeSet::new());
        assert_eq!(parallel_renamed.len(), refs.len());
        for (orig, got) in refs.iter().zip(&parallel_renamed) {
            let (exp_js, exp_map) =
                crate::minify::apply_renames_mapped(&orig.js, &orig.map, &expected_renames);
            assert_eq!(got.js, exp_js);
            assert_eq!(got.map, exp_map);
        }

        // Verify `collect_program_idents` & `items_have_bare_rt_ref` parallel parity.
        let extra = ["const tail_sym = __rt.bstr_in(x);\n"];
        let got_idents = collect_program_idents(&refs, &extra);
        let mut seq_idents: HashSet<&str> = HashSet::new();
        for item in &refs {
            collect_idents_borrowed(&item.js, &mut seq_idents);
        }
        for s in extra {
            collect_idents_borrowed(s, &mut seq_idents);
        }
        let expected_idents: BTreeSet<String> = seq_idents.into_iter().map(str::to_owned).collect();
        assert_eq!(got_idents, expected_idents);
        assert!(!items_have_bare_rt_ref(&refs, &HashSet::from(["bstr_in"])));
        assert!(items_have_bare_rt_ref(&refs, &HashSet::from(["other"])));

        // Verify parallel `stub_missing_checked_with_live` matches `stub_missing_checked`.
        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut reachable: Vec<JsName> = Vec::with_capacity(owned.len());
        for (idx, mut it) in owned.into_iter().enumerate() {
            it.refs.insert(JsName::new("__rt".to_owned()));
            it.refs.insert(JsName::new("Object".to_owned()));
            if idx % 50 == 0 {
                it.refs
                    .insert(JsName::new(format!("missing_{idx:03}$h0123456789abcdef")));
            }
            reachable.push(it.name.clone());
            table.insert(it.name.clone(), it);
        }
        let dcx_a = Sink::new();
        let dcx_b = Sink::new();
        let live_set: HashSet<&str> = reachable.iter().map(JsName::as_str).collect();
        let sorted_live: Vec<&LinkItem> = table
            .iter()
            .filter(|(k, _)| live_set.contains(k.as_str()))
            .map(|(_, v)| v)
            .collect();
        let stubs_a = stub_missing_checked(&dcx_a, &table, &reachable);
        let stubs_b = stub_missing_checked_with_live(&dcx_b, &table, &sorted_live, &live_set);
        assert_eq!(dcx_a.errors(), 0);
        assert_eq!(dcx_b.errors(), 0);
        assert_eq!(stubs_a.len(), stubs_b.len());
        for (a, b) in stubs_a.iter().zip(&stubs_b) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.js, b.js);
        }
    }

    #[test]
    fn signed_byte_view_lexical_scan_elides_unsigned_and_fails_closed_on_signed_or_escapes() {
        // Unsigned-only calls must allow `elide_signed_byte_views = true`.
        for safe in [
            "function f(p, n) { return __rt.byte_slice_ref(__rt.slice_from_parts(p, n, 1)); }",
            "function f(p, n) { return __rt.byte_slice_ref(p, false); }",
            "function f(p, n) { return __rt.slice_from_parts(p, n); }",
            "function f(p) { return __rt.thin(p, 8); }",
            "function f(p) { return __rt.thin(p, 1, false); }",
            "function f(p) { return __rt.scale_scalar(p, 4, \"u32\"); }",
            "function f(p) { return __rt.scale_scalar(p, 4, \"u32\", false); }",
            "__rt._bv_enable;\n",
        ] {
            assert!(
                !source_may_use_signed_byte_views(safe),
                "unsigned-only JS should allow signed-byte elision: {safe}"
            );
        }

        // Signed calls, dynamic flags, nested signed calls, spreads, and bare/escaped refs MUST
        // fail closed (`true`).
        for unsafe_js in [
            "function f(p) { return __rt.byte_slice_ref(p, true); }",
            "function f(p, flag) { return __rt.byte_slice_ref(p, flag); }",
            "function f(p, n) { return __rt.slice_from_parts(p, n, -1); }",
            "function f(p, n) { return __rt.byte_slice_ref(__rt.slice_from_parts(p, n, -1)); }",
            "function f(p, n, s) { return __rt.slice_from_parts(p, n, s); }",
            "function f(p) { return __rt.thin(p, 1, true); }",
            "function f(p) { return __rt.scale_scalar(p, 4, \"u32\", true); }",
            "const g = __rt.byte_slice_ref;",
            "function f(a) { return __rt.slice_from_parts(...a); }",
            "const r = __rt; r.byte_slice_ref(p, true);",
            "__rt[\"byte_slice_ref\"](p, true);",
        ] {
            assert!(
                source_may_use_signed_byte_views(unsafe_js),
                "signed/dynamic/escaped JS MUST fail closed: {unsafe_js}"
            );
        }
    }

    #[test]
    fn devtools_formatters_only_emitted_in_dev_profile_and_omitted_in_release() {
        use crate::opts::Profile;

        let rt_user = make_exported_fn(
            "greet".to_owned(),
            "function greet(s) { return __rt.bstr_in(s); }\n".to_owned(),
        );
        let pure_fn = make_exported_fn(
            "make_some".to_owned(),
            "function make_some(x) { return { TAG: \"Some\", _0: x }; }\n".to_owned(),
        );

        let emit_with = |opts: &Opts, items: Vec<&LinkItem>| -> PrintedUnit {
            let dcx = Sink::new();
            let printed = print_units_with_opts(
                &dcx,
                opts,
                &BTreeMap::new(),
                &[Unit {
                    label: "unit".to_owned(),
                    dest: UnitDest::Stdout,
                    items,
                    exports: BTreeSet::new(),
                    test_main: None,
                }],
                false,
            );
            assert_eq!(dcx.errors(), 0);
            printed.into_iter().next().expect("single unit")
        };

        // 1. `Profile::Dev` + `RuntimeDelivery::Inline` emits DevTools formatters both when
        //    runtime helpers are used AND when the program makes zero `__rt.*` calls.
        let mut dev_inline = Opts::for_profile(Profile::Dev);
        dev_inline.runtime = RuntimeDelivery::Inline;
        let dev_with_rt = emit_with(&dev_inline, vec![&rt_user]);
        assert!(
            dev_with_rt.text.contains("devtoolsFormatters")
                && dev_with_rt.text.contains("_install_devtools_formatters"),
            "dev inline build with __rt calls must include devtools formatters"
        );
        let dev_no_rt = emit_with(&dev_inline, vec![&pure_fn]);
        assert!(
            dev_no_rt.text.contains("devtoolsFormatters")
                && dev_no_rt.text.contains("_install_devtools_formatters"),
            "dev inline build without __rt calls must still include devtools formatters"
        );

        // 2. `Profile::Dev` + `RuntimeDelivery::External` pulls `_install_devtools_formatters`
        //    when the unit imports `__rt`.
        let mut dev_ext = Opts::for_profile(Profile::Dev);
        dev_ext.runtime = RuntimeDelivery::External {
            shim_module: "./shim.js".to_owned(),
        };
        let rt_import = shim_import(&dev_ext, "./shim.js");
        let dev_ext_unit = emit_with(&dev_ext, vec![&rt_import, &rt_user]);
        assert!(
            dev_ext_unit
                .text
                .contains("__rt._install_devtools_formatters;"),
            "dev external build importing __rt must pull _install_devtools_formatters"
        );

        // 3. `ReleaseSpeed`, `ReleaseSize`, `ReleaseFast`, `Dev` + `js-opt=on`, and `Opts::default()`
        //    (`profile: None`) MUST emit 0 bytes of DevTools formatters!
        let mut dev_opt_on = Opts::for_profile(Profile::Dev);
        dev_opt_on.runtime = RuntimeDelivery::Inline;
        dev_opt_on.optimizer = OptimizerConfig::on();

        let default_inline = Opts {
            runtime: RuntimeDelivery::Inline,
            ..Opts::default()
        };

        for (label, mut opts) in [
            ("release-speed", Opts::for_profile(Profile::ReleaseSpeed)),
            ("release-size", Opts::for_profile(Profile::ReleaseSize)),
            ("release-fast", Opts::for_profile(Profile::ReleaseFast)),
            ("dev+opt=on", dev_opt_on),
            ("default", default_inline),
        ] {
            opts.runtime = RuntimeDelivery::Inline;
            for items in [vec![&rt_user], vec![&pure_fn]] {
                let unit = emit_with(&opts, items);
                assert!(
                    !unit.text.contains("devtoolsFormatters")
                        && !unit.text.contains("_install_devtools_formatters")
                        && !unit.text.contains("mires.devtools-formatter"),
                    "{label} must emit 0 bytes of devtools formatters:\n{}",
                    unit.text
                );
            }
        }
    }
}
