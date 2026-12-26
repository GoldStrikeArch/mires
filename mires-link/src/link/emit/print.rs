//! Unit printing orchestration, whole-program item renaming, static `let -> var` rewriting,
//! assembly, and ES module export clauses.

use std::collections::{BTreeMap, BTreeSet};

use mires_jsast::artifact::ArtifactKind;

use crate::diag::Sink;
use crate::fast_hash::{LookupMap, LookupSet};
use crate::item::{prologue, ItemKind, JsName, LinkItem, Linkage};
use crate::jslex::TokenKind;
use crate::opts::{Opts, RuntimeMode};
#[cfg(test)]
use crate::runtime_emit::BoxSymMode;

use super::super::classes::{synthesize_classes, ExportWireName};
use super::super::SHIM_NAMESPACE;
use super::artifacts::{finalize_unit_outputs, FinalizeUnitContext};
use super::emitted::{
    byte_balanced_indexed_item_chunks, byte_balanced_item_chunks, EmittedItem, PreparedItems,
    PrintedUnit, Unit,
};
use super::runtime::{
    check_non_inline_wasm_bindgen_members, prepare_inline_runtime,
    should_include_devtools_formatters, InlineRuntime, InlineRuntimeTails,
};

fn prepare_unit_items<'a>(
    items: &'a [&'a EmittedItem],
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
    crate::sourcemap::count_newlines(text)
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
    items: &[&EmittedItem],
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

#[cfg(test)]
pub(in super::super) fn print_units_with_opts(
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
        InlineRuntime::Local(BoxSymMode::NonEnumerable),
    )
}

fn runtime_members_for_items(items: &[&EmittedItem]) -> BTreeSet<String> {
    let mut borrowed_known: LookupSet<&str> = LookupSet::new();
    let mut fallback_slices: Vec<&str> = Vec::new();
    for &item in items {
        if let Some(facts) = item.lex_facts.as_ref() {
            for member in &facts.rt_members {
                borrowed_known.insert(member.as_str());
            }
        } else {
            fallback_slices.push(item.js.as_str());
        }
    }
    let mut members: BTreeSet<String> = if fallback_slices.is_empty() {
        BTreeSet::new()
    } else {
        crate::plan::cost::runtime_members_parallel(&fallback_slices)
    };
    for member in borrowed_known.into_sorted_vec() {
        if !members.contains(member) {
            members.insert(member.to_owned());
        }
    }
    members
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
pub(in super::super) fn print_units(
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
    let harvest_single_unit_idents = units.len() == 1
        && opts.runtime_mode() == RuntimeMode::Inline
        && opts.minify() != crate::opts::MinifyMode::Off;
    let (renames, noinline_callees, mut harvested_item_idents) = match opts.minify().renames_items()
    {
        false => (BTreeMap::new(), BTreeSet::new(), None),
        true => {
            let items: Vec<&EmittedItem> = units
                .iter()
                .flat_map(|unit| unit.items.iter().copied())
                .collect();
            warn_short_fixed_names(dcx, &items);
            let prologues: Vec<String> = units.iter().map(|unit| prologue(&unit.label)).collect();
            let (renames, single_use, harvested) = compute_item_renames_with_single_use(
                &prologues,
                &items,
                harvest_single_unit_idents,
            );
            let noinline = if opts.profile() == Some(crate::opts::Profile::ReleaseSpeed)
                && !single_use.is_empty()
            {
                collect_module_noinline_callees(&items, &single_use)
            } else {
                BTreeSet::new()
            };
            (renames, noinline, harvested)
        }
    };
    if let Some(idents) = harvested_item_idents.as_mut() {
        if opts.esm_var_statics()
            && units
                .first()
                .is_some_and(|u| u.items.iter().any(|item| item.kind == ItemKind::Static))
        {
            idents.insert("var".to_owned());
        }
    }

    let mut printed = Vec::with_capacity(units.len());
    for unit in units {
        let mut prepared = prepare_unit_items(&unit.items, opts, &renames, &noinline_callees);
        let item_members = {
            let refs = prepared.as_refs();
            runtime_members_for_items(&refs)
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
                InlineRuntime::Local(box_sym_mode) => {
                    let mut tails = InlineRuntimeTails {
                        wide_bv_js: &mut wide_bv_js,
                        classes_js: &mut classes_js,
                        exports_js: &exports_js,
                        test_main_js: test_main_js.as_deref(),
                    };
                    prepare_inline_runtime(
                        dcx,
                        opts,
                        *box_sym_mode,
                        units.len() == 1 && unit.exports.is_empty(),
                        unit_members,
                        harvested_item_idents.take(),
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
        let need_source_map = opts.source_map() && unit.dest.path().is_some();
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
                    .insert(shared.import_debug_path().to_owned(), None);
            }
        }
        let item_total: usize = if opts.optimization_report().is_some() {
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
    items: &[&EmittedItem],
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
/// [`crate::minify::item_renames`], along with the single-use (`count == 2`) original item names
/// and (when `harvest_item_idents` is true) the exact post-rename identifier set across `items`
/// so inline runtime mangling skips a redundant full lex pass.
pub(super) fn compute_item_renames_with_single_use(
    prologues: &[String],
    items: &[&EmittedItem],
    harvest_item_idents: bool,
) -> (
    BTreeMap<String, String>,
    BTreeSet<String>,
    Option<BTreeSet<String>>,
) {
    let mut renamable: BTreeSet<&str> = BTreeSet::new();
    let mut kept: BTreeSet<&str> = BTreeSet::new();
    let mut renamable_lookup: LookupMap<&str, &str> = LookupMap::with_capacity(items.len());
    for item in items {
        let name = item.name.as_str();
        if item.linkage.fixed_name().is_some() {
            kept.insert(name);
        } else {
            renamable.insert(name);
            renamable_lookup.insert(name, name);
        }
    }
    if renamable.is_empty() {
        return (BTreeMap::new(), BTreeSet::new(), None);
    }

    let workers = crate::par::num_threads();
    let (scans, merged_non_renamable, merged_seen_renamable) = if workers <= 1 || items.len() <= 64
    {
        let mut scan = crate::minify::ItemRenameScan::new();
        for unit_prologue in prologues {
            scan.scan_into(unit_prologue, |ident| renamable_lookup.contains_key(ident));
        }
        let non_renamable = std::cell::RefCell::new(LookupSet::<String>::new());
        let seen_renamable = std::cell::RefCell::new(LookupSet::<&str>::new());
        let check = |ident: &str| -> bool {
            if let Some(&orig) = renamable_lookup.get(ident) {
                if harvest_item_idents {
                    seen_renamable.borrow_mut().insert(orig);
                }
                true
            } else {
                if harvest_item_idents {
                    let mut set = non_renamable.borrow_mut();
                    if !set.contains(ident) {
                        set.insert(ident.to_owned());
                    }
                }
                false
            }
        };
        for item in items {
            scan.scan_into(&item.js, check);
        }
        (
            vec![scan],
            non_renamable.into_inner(),
            seen_renamable.into_inner(),
        )
    } else {
        let chunks = byte_balanced_item_chunks(items, workers);
        let chunk_outputs = crate::par::map(&chunks, |chunk| {
            let mut local = crate::minify::ItemRenameScan::new();
            let non_renamable = std::cell::RefCell::new(LookupSet::<String>::new());
            let seen_renamable = std::cell::RefCell::new(LookupSet::<&str>::new());
            let check = |ident: &str| -> bool {
                if let Some(&orig) = renamable_lookup.get(ident) {
                    if harvest_item_idents {
                        seen_renamable.borrow_mut().insert(orig);
                    }
                    true
                } else {
                    if harvest_item_idents {
                        let mut set = non_renamable.borrow_mut();
                        if !set.contains(ident) {
                            set.insert(ident.to_owned());
                        }
                    }
                    false
                }
            };
            for &item in *chunk {
                local.scan_into(&item.js, check);
            }
            (
                local,
                non_renamable.into_inner(),
                seen_renamable.into_inner(),
            )
        });
        let mut partials = Vec::with_capacity(chunk_outputs.len() + prologues.len());
        let mut non_sets = Vec::with_capacity(chunk_outputs.len());
        let mut seen_sets = Vec::with_capacity(chunk_outputs.len());
        for (scan, non, seen) in chunk_outputs {
            partials.push(scan);
            if harvest_item_idents {
                non_sets.push(non);
                seen_sets.push(seen);
            }
        }
        for unit_prologue in prologues {
            partials.push(crate::minify::scan_js_for_renames(unit_prologue, |ident| {
                renamable_lookup.contains_key(ident)
            }));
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
        let mut merged_non = LookupSet::new();
        let mut merged_seen = LookupSet::new();
        if harvest_item_idents {
            for s in non_sets {
                merged_non.extend_from_set(s);
            }
            for s in seen_sets {
                merged_seen.extend_from_set(s);
            }
        }
        (partials, merged_non, merged_seen)
    };

    let (renames, single_use) =
        crate::minify::finalize_item_renames_with_single_use(renamable, kept, scans);
    let harvested = harvest_item_idents.then(|| {
        let mut idents: BTreeSet<String> = merged_non_renamable.into_btree_set();
        for orig in merged_seen_renamable.into_sorted_vec() {
            if let Some(short) = renames.get(orig) {
                idents.insert(short.clone());
            } else {
                idents.insert(orig.to_owned());
            }
        }
        idents
    });
    (renames, single_use, harvested)
}

#[cfg(test)]
pub(super) fn compute_item_renames(
    prologues: &[String],
    items: &[&EmittedItem],
) -> BTreeMap<String, String> {
    compute_item_renames_with_single_use(prologues, items, false).0
}

/// Applies whole-program item renames and static `let -> var` rewrites in parallel over
/// JIR-free [`EmittedItem`]s while preserving exact item order, source-map positions, and
/// precomputed [`ItemLexFacts`] whenever `__rt` and `globalThis` are untouched by `renames`.
pub(super) fn rename_unit_items(
    items: &[&EmittedItem],
    opts: &Opts,
    renames: &BTreeMap<String, String>,
    noinline_callees: &BTreeSet<String>,
) -> Vec<EmittedItem> {
    let can_preserve_lex_facts = !renames.contains_key(SHIM_NAMESPACE)
        && !renames.contains_key("globalThis")
        && !renames
            .values()
            .any(|v| v == SHIM_NAMESPACE || v == "globalThis");
    let lookup: LookupMap<&str, &str> = renames
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let noinline_lookup: LookupSet<&str> = noinline_callees.iter().map(String::as_str).collect();
    let rename_one = |orig: &EmittedItem| {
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
        let mut item = if can_preserve_lex_facts {
            orig.with_rewritten_js_preserving_lex_facts(js, map)
        } else {
            orig.with_rewritten_js(js, map)
        };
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
        let out: Vec<EmittedItem> = chunk.iter().map(|&orig| rename_one(orig)).collect();
        (pos, out)
    });
    let mut ordered: Vec<Option<Vec<EmittedItem>>> = (0..chunk_count).map(|_| None).collect();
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
fn rewrite_esm_static_let_to_var(item: &mut EmittedItem, opts: &Opts) {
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

pub(in super::super) fn export_name_of_linkage<'a>(
    linkage: &'a Linkage,
    name: &'a JsName,
) -> &'a str {
    linkage.fixed_name_str().unwrap_or_else(|| name.as_str())
}

pub(in super::super) fn export_name_of(item: &EmittedItem) -> &str {
    export_name_of_linkage(&item.linkage, &item.name)
}

pub(in super::super) fn export_name_of_link(item: &LinkItem) -> &str {
    export_name_of_linkage(&item.linkage, &item.name)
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
    match opts.minify().is_enabled() {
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
fn warn_short_fixed_names(dcx: &Sink, items: &[&EmittedItem]) {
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
