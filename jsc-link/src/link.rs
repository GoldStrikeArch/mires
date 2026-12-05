//! Whole-program linking: reachability, zombie reporting and emission.
//!
//! # What "linking" means here
//!
//! There is no linker. A program is the set of JavaScript items reachable from its roots, printed
//! in an order that respects module level initialization. So the link step is a graph walk:
//!
//! 1. collect every item from this crate's compiled modules and from each linked rlib — the summary
//!    index and the printed text only, never a JIR body;
//! 2. deduplicate — the same generic instantiation may be codegenned in several crates, which is
//!    fine as long as the two spellings agree, and an outright bug if they do not;
//! 3. mark the roots: the `#[no_mangle]`/`#[export_name]`/`#[used]` items **of the crate being
//!    linked** and any `--js-root=NAME`;
//! 4. breadth-first search over `refs` (the summary's `deps`) **intersected with the item table**,
//!    remembering which item first reached each one;
//! 5. decode and verify the JIR bodies of the reachable items, and only those;
//! 6. report the zombies in reachable items only, each with the chain that made it reachable;
//! 7. print the reachable items, module level bindings first.
//!
//! Step 4 is where the naming invariants earn their keep: `refs` is every identifier the item's
//! JavaScript mentions, `Object` and `_3` and `bb` included, and the intersection is what turns
//! that into a call graph. Step 5 is what keeps the link step's cost proportional to the program
//! rather than to the sysroot: an unreachable body is never inflated.
//!
//! # Two modes
//!
//! [`Mode::Program`] is the real one, used for `--crate-type bin`/`cdylib`. An rlib never gets
//! here at all: the dylib hands it to rustc's own `link_binary`, which packs the objects into an
//! archive for a later link to read back.
//!
//! [`Mode::Prune`] handles the single-crate `--emit=obj` path that `scripts/compile.sh` uses. It
//! runs the same graph walk over the objects that were just written and rewrites them in place, so
//! a plain `rustc --emit=obj -o out.js` gets the same dead-code elimination and the same zombie
//! reporting as a real link.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs;
use std::path::Path;

use crate::diag::Sink;
use crate::item::{prologue, read_object, ItemKind, JsName, LinkItem, CLEANUP_LOWERING_REQUIRED};
use crate::jir::conflict::ConflictRecord;
use crate::lane_report::{ItemLane, LaneAvailability, LaneItem};
use crate::manifest::{Manifest, Mode};
use crate::opts::{Modules, Opts, RuntimeMode};

mod chunks;
mod classes;
mod dedup_items;
mod emit;
mod facades;
// `pub(crate)`: the representation planner (`plan/representation.rs`, W4b) fills the sidecar's
// `ReprBlock`, which is defined beside the sidecar it is rendered into.
mod hoist_consts;
pub(crate) mod lane;
/// The initialization order of module level bindings, and the two-step form of a cycle of statics.
mod statics;

#[allow(
    unused_imports,
    reason = "preserves crate::link::has_discovered_chunks crate-level helper"
)]
pub(crate) use chunks::has_discovered_chunks;
pub(crate) use chunks::is_chunked;
pub(crate) use emit::is_namer_name;
pub(crate) use facades::{collect_panic_location_context, item_caller_location_def};

use chunks::{resolve_effective_opts, validate_split_output, write_chunks};
use dedup_items::dedup;
use emit::{
    build_deployment_manifest, finalize_deployment_manifest, insert_weak_fallbacks,
    print_units_with_opts, shim_import, stub_missing_checked, PrintedUnit, Unit,
};
use facades::{
    byte_string_facades, js_export_facades, refuse_hybrid_strings, track_caller_location_facades,
};
use statics::Placed;

/// The name the runtime shim is bound to. Emitted calls are `__rt.<symbol>(...)`, in either mode.
const SHIM_NAMESPACE: &str = "__rt";

/// Runs one link step. Returns the number of errors reported.
///
/// The whole of `jsc-link` hangs off this: the manifest names the objects, the rlibs, the output
/// and the options, and nothing else about the compilation is visible from here.
pub fn run(manifest: &Manifest) -> u32 {
    run_with_test_main(manifest, None)
}

/// Runs one link step with an optional resolved test harness `main` symbol.
///
/// When `test_main` is `Some(sym)`, the linker pins `sym` so minification cannot rename it and
/// synthesizes `export function main() { return <sym>(); }` on ES module outputs before finalizing
/// the artifact manifest.
pub(crate) fn run_with_test_main(manifest: &Manifest, test_main: Option<&str>) -> u32 {
    let total_scope = crate::profile::scope("link.total");
    let dcx = Sink::new();
    let opts = &manifest.opts;
    let read_scope = crate::profile::scope("link.read");

    let mut items = Read {
        source_map: manifest.opts.source_map,
        ..Read::default()
    };
    items.sources.extend(manifest.sources.iter().cloned());
    for path in &manifest.objects {
        read_into(&dcx, path, &mut items);
    }
    // Everything this crate depends on, in the archives rustc built for them.
    //
    // A dependency's exports are *not* this program's roots. That is how a static archive behaves
    // everywhere else — a member is pulled in when something needs it, not because it defines a
    // public symbol — and here it is the difference between a hello-world and all of `core`:
    // `compiler_builtins` marks a few hundred items `#[no_mangle]`, and rooting them would drag in
    // `libm`, `fmt` and the whole panic machinery for a program that never calls any of it.
    let mut demoted_js_export_crates: BTreeSet<String> = BTreeSet::new();
    for path in &manifest.rlibs {
        let first = items.items.len();
        read_archive_into(&dcx, path, &mut items);
        process_rlib_linkage(
            path,
            &mut items.items[first..],
            opts,
            test_main,
            &mut demoted_js_export_crates,
        );
    }
    let has_any_export = items.items.iter().any(|item| item.linkage.exported);
    if opts.modules == Modules::Esm
        && test_main.is_none()
        && !has_any_export
        && !demoted_js_export_crates.is_empty()
    {
        let crates: Vec<&str> = demoted_js_export_crates
            .iter()
            .map(String::as_str)
            .collect();
        dcx.warn(format!(
            "mires: dependency crate(s) ({}) define #[js_export] items that were not \
             re-exported; add `reexport = [...]` under `[package.metadata.mires]` or pass \
             `--reexport <crate>`",
            crates.join(", "),
        ));
    }
    drop(read_scope);
    let sources = std::mem::take(&mut items.sources);

    match &manifest.mode {
        Mode::Program { output: Some(path) } => {
            let program = emit(
                &dcx,
                opts,
                &sources,
                items.items,
                Some(path.as_path()),
                test_main,
            );
            if let Err(err) = fs::write(path, program.as_bytes()) {
                dcx.err(format!("error writing `{}`: {err}", path.display()));
            }
        }
        // Nothing to hang a `.map` off: a program on stdout has no path to name one after.
        Mode::Program { output: None } => {
            let program = emit(&dcx, opts, &sources, items.items, None, test_main);
            print!("{program}");
        }
        Mode::Prune { first, rest } => {
            let program = emit(
                &dcx,
                opts,
                &sources,
                items.items,
                Some(first.as_path()),
                test_main,
            );
            if let Err(err) = fs::write(first, program.as_bytes()) {
                dcx.err(format!("error writing `{}`: {err}", first.display()));
            }
            for path in rest {
                let _ = fs::write(path, prologue("(empty)").as_bytes());
            }
        }
    }
    drop(total_scope);
    crate::profile::dump();
    dcx.errors()
}

fn emit(
    dcx: &Sink,
    opts: &Opts,
    sources: &BTreeMap<String, String>,
    items: Vec<LinkItem>,
    path: Option<&Path>,
    test_main: Option<&str>,
) -> String {
    resolve(dcx, opts, sources, items, "program", path, test_main)
}

/// Extracts a normalized Rust crate name (`-` → `_`) from an `.rlib` path.
///
/// Handles both Cargo-hashed archives (`libfoo_bar-0123abcd.rlib` → `"foo_bar"`) and unhashed
/// archives (`libfoo_bar.rlib` / `foo_bar.rlib` → `"foo_bar"`).
fn rlib_crate_name(path: &Path) -> Option<String> {
    let stem = path.file_stem()?.to_str()?;
    let without_lib = stem.strip_prefix("lib").unwrap_or(stem);
    let crate_part = match without_lib.rsplit_once('-') {
        Some((prefix, suffix))
            if !prefix.is_empty()
                && suffix.len() >= 8
                && suffix.bytes().all(|b| b.is_ascii_hexdigit()) =>
        {
            prefix
        }
        _ => without_lib,
    };
    if crate_part.is_empty() {
        return None;
    }
    Some(crate_part.replace('-', "_"))
}

fn is_builtin_or_mires_crate(name: &str) -> bool {
    matches!(name, "" | "core" | "alloc" | "std" | "compiler_builtins")
        || name.starts_with("panic_")
        || name.starts_with("mires")
}

fn is_js_export_item(item: &LinkItem) -> bool {
    mires_marker_abi::export::parse_class_export(item.name.as_str()).is_some()
        || mires_marker_abi::export::parse_default_export(item.name.as_str()).is_some()
        || item.dts.is_some()
        || item.linkage.chunk.is_some()
}

fn process_rlib_linkage(
    path: &Path,
    items: &mut [LinkItem],
    opts: &Opts,
    test_main: Option<&str>,
    demoted_js_export_crates: &mut BTreeSet<String>,
) {
    let crate_from_path = rlib_crate_name(path);
    let reexport_crate = crate_from_path.as_ref().is_some_and(|c| {
        opts.reexport_crates
            .iter()
            .any(|r| r == c || r.replace('-', "_") == *c)
    });
    for item in items {
        if item.linkage.exported && reexport_crate {
            item.linkage.root = true;
            item.linkage.exported = true;
            continue;
        }
        let was_js_export = item.linkage.exported && is_js_export_item(item);
        let promoted_root = item.linkage.exported
            && opts
                .roots
                .iter()
                .any(|root| root == item.name.as_str() && test_main != Some(root.as_str()));
        item.linkage.demote();
        if promoted_root {
            item.linkage.root = true;
            item.linkage.exported = true;
        } else if was_js_export {
            let crate_name = crate_from_path
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or(item.crate_name.as_str());
            if !is_builtin_or_mires_crate(crate_name) {
                demoted_js_export_crates.insert(crate_name.to_owned());
            }
        }
    }
}

// -------------------------------------------------------------------------------------------
// Reading
// -------------------------------------------------------------------------------------------

#[derive(Default)]
struct Read {
    items: Vec<LinkItem>,
    sources: BTreeMap<String, String>,
    source_map: bool,
    /// The first header seen, and where it came from. Every later object is held to it.
    header: Option<(String, crate::item::Header)>,
}

impl Read {
    fn extend(&mut self, dcx: &Sink, label: &str, read: crate::item::ReadObject) {
        if self.source_map {
            match read.sources() {
                Ok(sources) => {
                    for (name, text) in sources {
                        if name.starts_with('<') && name.ends_with('>') {
                            self.sources.entry(name).or_insert(text);
                            continue;
                        }
                        match self.sources.entry(name) {
                            std::collections::btree_map::Entry::Vacant(entry) => {
                                entry.insert(text);
                            }
                            std::collections::btree_map::Entry::Occupied(entry)
                                if entry.get() != &text =>
                            {
                                dcx.err(format!("conflicting source contents for `{}` in `{label}`; rebuild dependencies with distinct source paths", entry.key()));
                            }
                            _ => {}
                        }
                    }
                }
                Err(error) => dcx.err(format!("`{label}`: {error}")),
            }
        }
        // Once per object, not once per item: the answer is a property of the object pair.
        match &self.header {
            None => self.header = Some((label.to_owned(), read.header)),
            Some((first_label, first)) => {
                if let Err(decline) = crate::jir::summary::merge_headers(first, &read.header) {
                    let mut diag = dcx.struct_err(format!(
                        "rustc_codegen_js: `{label}` cannot be linked with `{first_label}`: \
                         {decline}"
                    ));
                    diag.note(
                        "every object in a program must be compiled with the same toolchain, \
                         target and `-Cllvm-args=js-*` options; rebuild the sysroot with the \
                         ones this crate uses (`JS_EXTRA_ARGS='...' scripts/build_sysroot.sh`)",
                    );
                    diag.emit();
                }
            }
        }
        self.items.extend(read.items);
    }
}

fn read_into(dcx: &Sink, path: &Path, out: &mut Read) {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) => {
            dcx.err(format!("error reading `{}`: {err}", path.display()));
            return;
        }
    };
    match read_object(&bytes) {
        Ok(Some(read)) => out.extend(dcx, &path.display().to_string(), read),
        // Neither trailer nor footer: not one of ours, or already a finished program. Nothing to
        // link.
        Ok(None) => {}
        Err(err) => {
            dcx.err(format!("`{}`: {err}", path.display()));
        }
    }
}

/// Reads every `rcgjs` object out of an `ar` archive.
///
/// Members are read as bytes: a format 20 object is not UTF-8 past its text section, and rustc's
/// metadata member never was. `read_object` tells the three apart.
fn read_archive_into(dcx: &Sink, path: &Path, out: &mut Read) {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) => {
            dcx.err(format!("error reading `{}`: {err}", path.display()));
            return;
        }
    };
    let archive = match object::read::archive::ArchiveFile::parse(&*bytes) {
        Ok(archive) => archive,
        Err(err) => {
            dcx.err(format!(
                "`{}` is not a readable archive: {err}",
                path.display()
            ));
            return;
        }
    };
    for member in archive.members() {
        let Ok(member) = member else { continue };
        let Ok(data) = member.data(&*bytes) else {
            continue;
        };
        match read_object(data) {
            Ok(Some(read)) => out.extend(
                dcx,
                &format!(
                    "{}({})",
                    path.display(),
                    String::from_utf8_lossy(member.name())
                ),
                read,
            ),
            Ok(None) => {}
            Err(err) => {
                dcx.err(format!(
                    "`{}`, member `{}`: {err}",
                    path.display(),
                    String::from_utf8_lossy(member.name())
                ));
            }
        }
    }
}

// -------------------------------------------------------------------------------------------
// The graph walk
// -------------------------------------------------------------------------------------------

/// Deduplicates, walks, reports and prints. The whole link step, once the items are in hand.
///
/// `path` is where the program is about to be written, which is what a source map is named after
/// and what the `sourceMappingURL` comment points at. Writing the `.map` happens here rather than
/// at the call site because this is the only place that holds both the program text and the line
/// each item landed on.
fn resolve(
    dcx: &Sink,
    opts: &Opts,
    sources: &BTreeMap<String, String>,
    mut items: Vec<LinkItem>,
    label: &str,
    path: Option<&Path>,
    test_main: Option<&str>,
) -> String {
    if opts.modules == Modules::Esm && opts.runtime == RuntimeMode::External {
        items.push(shim_import(opts));
    }

    let mut conflicts: Vec<ConflictRecord> = Vec::new();
    let mut table = dedup(dcx, items, &mut conflicts);
    if let Some(main_sym) = test_main {
        if let Some(item) = table.get_mut(main_sym) {
            item.linkage
                .fixed_name
                .get_or_insert_with(|| main_sym.to_owned());
            if main_sym == "main" && opts.modules == Modules::Esm {
                item.linkage.exported = true;
            }
        }
    }
    let Some(effective_opts) = resolve_effective_opts(dcx, opts, &table) else {
        return String::new();
    };
    let split = !effective_opts.chunks.is_empty();
    if split && !validate_split_output(dcx, &effective_opts, path) {
        return String::new();
    }

    insert_weak_fallbacks(&mut table, &effective_opts);

    let analysis = analyze_reachable_graph(dcx, &mut table, conflicts, &effective_opts);

    let stubs = stub_missing_checked(dcx, &table, &analysis.reachable);
    let placed = layout(&table, &analysis.reachable);
    let cycles = statics::initialize_cycles(dcx, &placed);
    let mut ordered = statics::print_order(&placed, &cycles);
    ordered.extend(stubs.iter());
    let unit = Unit {
        label: label.to_owned(),
        path: path.map(Path::to_path_buf),
        items: ordered,
        exports: BTreeSet::new(),
        entry: None,
    };
    let wide_byte_views = analysis.lane_run.wide_byte_views();
    let mut printed = crate::profile::time("link.print", || {
        print_units_with_opts(
            dcx,
            &effective_opts,
            sources,
            std::slice::from_ref(&unit),
            wide_byte_views,
        )
    });
    if let (Some(main_sym), Some(program)) = (test_main, printed.first_mut()) {
        if effective_opts.modules == Modules::Esm && !split && table.contains_key(main_sym) {
            append_test_main_export(program, &unit, path, main_sym);
        }
    }
    let mut deployment =
        build_deployment_manifest(&effective_opts, &unit, &printed, label, path, split);

    write_reports_and_sidecars(
        dcx,
        &effective_opts,
        label,
        path,
        &table,
        &analysis,
        printed.first(),
        split,
    );

    if split {
        match path {
            Some(path) => write_chunks(
                dcx,
                &effective_opts,
                sources,
                &table,
                path,
                &mut deployment,
                wide_byte_views,
            ),
            None => {
                dcx.err(
                    "`-Cllvm-args=js-chunk` (or attribute-discovered chunks) needs an output path \
                     to write the chunk files beside",
                );
            }
        }
    }

    if let Some(path) = path.filter(|_| dcx.errors() == 0) {
        finalize_deployment_manifest(dcx, path, &mut deployment);
    }

    printed
        .pop()
        .map(|program| program.text)
        .unwrap_or_default()
}

fn append_test_main_export(
    program: &mut PrintedUnit,
    unit: &Unit<'_>,
    path: Option<&Path>,
    main_sym: &str,
) {
    let already_exports_main = main_sym == "main"
        || unit
            .items
            .iter()
            .any(|item| item.linkage.exported && emit::export_name_of(item) == "main")
        || program.text.contains("export function main(");
    if already_exports_main {
        return;
    }

    let snippet = format!("export function main() {{ return {main_sym}(); }}\n");
    let before_len = program.text.len();

    if let Some(comment_pos) = trailing_source_map_comment_pos(&program.text) {
        let mut updated = String::with_capacity(program.text.len() + snippet.len() + 1);
        updated.push_str(&program.text[..comment_pos]);
        if !updated.ends_with('\n') {
            updated.push('\n');
        }
        updated.push_str(&snippet);
        updated.push_str(&program.text[comment_pos..]);
        program.text = updated;
    } else {
        if !program.text.ends_with('\n') {
            program.text.push('\n');
        }
        program.text.push_str(&snippet);
    }

    program.synthesized_bytes += program.text.len().saturating_sub(before_len);

    if let Some(file) = path
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
    {
        if let Some(artifact) = program.artifacts.get_mut(file) {
            artifact.bytes = program.text.len() as u64;
            artifact.sha256 = mires_jsast::artifact::sha256(program.text.as_bytes());
            artifact.exports.insert("main".to_owned());
        }
    }
}

fn trailing_source_map_comment_pos(text: &str) -> Option<usize> {
    let trimmed = text.strip_suffix('\n').unwrap_or(text);
    let line_start = trimmed.rfind('\n').map_or(0, |idx| idx + 1);
    trimmed[line_start..]
        .starts_with("//# sourceMappingURL=")
        .then_some(line_start)
}

struct LinkAnalysis {
    reachable: Vec<JsName>,
    parents: HashMap<JsName, JsName>,
    dedup: crate::link_dedup::DedupSummary,
    lane_run: lane::LaneRun,
    conflicts: Vec<ConflictRecord>,
}

fn analyze_reachable_graph(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    mut conflicts: Vec<ConflictRecord>,
    opts: &Opts,
) -> LinkAnalysis {
    let split = !opts.chunks.is_empty();
    let (mut reachable, mut parents) = reach(dcx, table, opts);
    let initial_count = reachable.len();
    decode_reachable_bodies(dcx, table, &mut reachable, true, opts);
    let mut lane_run = lane::run(dcx, table, &reachable, opts);
    if crate::opt::witness::strict_zero_failures() {
        eprintln!(
            "[witness] recorded={} failed={}",
            lane_run.witnesses_recorded(),
            lane_run.witnesses_failed()
        );
        if lane_run.witnesses_failed() > 0 {
            dcx.err(format!(
                "witness verification failed: {} witness failure(s) out of {} recorded \
                 (--assert-zero-witness-failures / RCGJS_WITNESS_STRICT=1)",
                lane_run.witnesses_failed(),
                lane_run.witnesses_recorded(),
            ));
        }
    }
    if table.values().any(|item| {
        item.jir
            .body
            .as_ref()
            .is_some_and(|body| body.function_blocks().iter().any(|block| block.cleanup))
    }) {
        let (live, _) = reach(dcx, table, opts);
        reject_cleanup_fallbacks(dcx, table, &live, Some(&lane_run));
    }
    let pre_changed =
        initial_count != reachable.len() || lane_run.added_items() || lane_run.references_changed();
    if pre_changed {
        (reachable, parents) = reach(dcx, table, opts);
    }
    let fat_str = lane_run.fat_str();
    let js_export_moved = js_export_facades(table, &mut reachable, lane_run.heap(), opts, fat_str);
    for (name, body) in &js_export_moved {
        lane_run.rename(name, body);
    }
    let str_host_mode = if fat_str {
        Some(crate::lower::bstr::StrHostMode::FatSlice)
    } else if crate::lower::bstr::enabled_for(opts) {
        Some(crate::lower::bstr::StrHostMode::Bytes)
    } else {
        None
    };
    let facades_changed = if let Some(mode) = str_host_mode {
        let facades = byte_string_facades(dcx, table, &mut reachable, mode, opts);
        for (name, body) in &facades {
            lane_run.rename(name, body);
        }
        let pre_synth = reachable.len();
        let native_vec_enabled = lane_run.native_vec_enabled();
        crate::lower::bstr::synthesize_converters_for(
            table,
            &mut reachable,
            native_vec_enabled,
            mode,
            opts,
        );
        !js_export_moved.is_empty() || !facades.is_empty() || reachable.len() != pre_synth
    } else {
        let facades = track_caller_location_facades(table, &mut reachable, opts);
        for (name, body) in &facades {
            lane_run.rename(name, body);
        }
        pre_changed || !js_export_moved.is_empty() || !facades.is_empty()
    };
    let mut dedup = crate::profile::time("link.dedup", || {
        crate::link_dedup::merge_duplicates(
            table,
            &reachable,
            &BTreeSet::new(),
            opts,
            &mut conflicts,
        )
    });
    if facades_changed || dedup.references_changed() {
        (reachable, parents) = reach(dcx, table, opts);
    }
    if !fat_str && crate::lower::bstr::enabled_for(opts) {
        refuse_hybrid_strings(dcx, table, &reachable);
    }
    dedup.retain_reachable(&reachable);
    lane_run.retain_reachable(&reachable);
    crate::report::warn_misses(dcx, table, &reachable, opts);
    // With chunks the same zombie would otherwise be reported twice, once here and once for the
    // chunk that reaches it. The per-chunk report is the more useful of the two: its chain names
    // the entry point that pulled the item in.
    if !split {
        report_zombies(dcx, table, &reachable, &parents, None, &mut BTreeSet::new());
    }
    LinkAnalysis {
        reachable,
        parents,
        dedup,
        lane_run,
        conflicts,
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "gathers link reporting inputs at the end of resolve"
)]
fn write_reports_and_sidecars(
    dcx: &Sink,
    opts: &Opts,
    label: &str,
    path: Option<&Path>,
    table: &BTreeMap<JsName, LinkItem>,
    analysis: &LinkAnalysis,
    program: Option<&PrintedUnit>,
    split: bool,
) {
    if !split {
        if let (Some(report_path), Some(program)) = (&opts.optimization_report, program) {
            crate::report::write(&crate::report::ReportInput {
                dcx,
                opts,
                path: Path::new(report_path),
                label,
                program_bytes: program.text.len(),
                item_bytes: &program.item_bytes,
                synthesized_bytes: program.synthesized_bytes,
                table,
                reachable: &analysis.reachable,
                parents: &analysis.parents,
                dedup: &analysis.dedup,
                lane: Some(&analysis.lane_run),
            });
        }
    }

    if let Some(report_path) = &opts.lane_report {
        write_lane_report(
            dcx,
            Path::new(report_path),
            table,
            &analysis.reachable,
            Some(&analysis.lane_run),
        );
    }
    if opts.needs_lane_telemetry() {
        if let Some(sidecar) = path {
            lane::write_sidecar(dcx, sidecar, &analysis.lane_run);
        }
    }
    if let Some(dump_path) = &opts.jir_dump_conflicts {
        if let Err(err) = crate::jir::conflict::write(Path::new(dump_path), &analysis.conflicts) {
            dcx.err(format!("error writing `{dump_path}`: {err}"));
        }
    }
}

/// Decodes the baseline graph and, for JIR lanes, its potential semantic dependencies.
///
/// Each verified body can reveal items absent from its baseline declaration, including cleanup
/// glue. Those items and their baseline support graphs are prepared before lowering. Final
/// emitted references decide which prepared items survive. Unrelated bodies remain lazy.
/// An invalid body is a rebuild error, never a silent fallback. `JSC_JIR_SELFCHECK=1` reports
/// the number of prepared items and decoded bodies.
fn decode_reachable_bodies(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &mut Vec<JsName>,
    semantic: bool,
    opts: &Opts,
) {
    let mut decoded = 0usize;
    let mut with_body = 0usize;
    let mut prepared: BTreeSet<_> = reachable.iter().cloned().collect();
    let mut cursor = 0;
    while cursor < reachable.len() {
        let name = reachable[cursor].clone();
        cursor += 1;
        let Some(item) = table.get_mut(&name) else {
            continue;
        };
        if item.jir.has_body() {
            with_body += 1;
        }
        match item.jir.decode_for(opts.str_repr) {
            Ok(true) => decoded += 1,
            Ok(false) => {}
            Err(err) => {
                dcx.err(format!(
                    "rustc_codegen_js: {err}; rebuild the sysroot and dependencies \
                     (`scripts/build_sysroot.sh --clean`)"
                ));
            }
        }
        if semantic {
            let mut dependencies = item.refs.clone();
            if let (Some(body), Some(interns)) = (&item.jir.body, item.jir.interns()) {
                // Lowering can introduce runtime operations absent from baseline text, such as
                // the abort classifier on a cleanup edge. Prepare the namespace when defined;
                // final emitted references still decide whether its import survives.
                dependencies.insert(JsName::new(SHIM_NAMESPACE.to_owned()));
                dependencies.extend(
                    body.link_dependencies().into_iter().filter_map(|name| {
                        interns.str(name).map(|name| JsName::new(name.to_owned()))
                    }),
                );
                if matches!(
                    body.semantic,
                    crate::jir::semantic::BodySemantic::JsExport
                        | crate::jir::semantic::BodySemantic::JsExportOut
                        | crate::jir::semantic::BodySemantic::JsMarshalToJs
                        | crate::jir::semantic::BodySemantic::JsMarshalFromJs
                        | crate::jir::semantic::BodySemantic::JsCodecToJs
                        | crate::jir::semantic::BodySemantic::JsCodecFromJs
                ) {
                    dependencies.extend(
                        interns
                            .reachable_export_default_fns(
                                body.signature
                                    .arguments
                                    .iter()
                                    .copied()
                                    .chain([body.signature.result]),
                            )
                            .into_iter()
                            .filter_map(|name| {
                                interns.str(name).map(|name| JsName::new(name.to_owned()))
                            }),
                    );
                }
            }
            for dependency in dependencies {
                if table.contains_key(&dependency) && prepared.insert(dependency.clone()) {
                    reachable.push(dependency);
                }
            }
        }
    }
    if cfg!(debug_assertions) {
        let reachable: BTreeSet<&JsName> = reachable.iter().collect();
        assert!(
            table
                .iter()
                .filter(|(name, _)| !reachable.contains(name))
                .all(|(_, item)| item.jir.body.is_none()),
            "an unreachable body was decoded"
        );
    }
    if std::env::var_os("JSC_JIR_SELFCHECK").is_some_and(|value| value == "1") {
        eprintln!(
            "rcgjs jir selfcheck: reachable items {}, with JIR body {with_body}, decoded {decoded}",
            reachable.len()
        );
    }
}

/// Baseline text cannot satisfy a semantic cleanup body. Check final references before text
/// deduplication can merge that text with an item carrying a different cleanup obligation.
fn reject_cleanup_fallbacks(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    run: Option<&lane::LaneRun>,
) {
    for name in reachable {
        let Some(body) = table.get(name).and_then(|item| item.jir.body.as_ref()) else {
            continue;
        };
        if !body.function_blocks().iter().any(|block| block.cleanup) {
            continue;
        }
        let outcome = run.and_then(|run| run.outcome(name));
        if outcome.is_some_and(lane::LaneOutcome::is_jir) {
            continue;
        }
        let mut diagnostic = dcx.struct_err(format!(
            "rustc_codegen_js: `{name}` {CLEANUP_LOWERING_REQUIRED}"
        ));
        if let Some(decline) = outcome.and_then(lane::LaneOutcome::decline) {
            diagnostic.note(format!("JIR lowering declined: {decline}"));
        }
        diagnostic.emit();
    }
}

/// One entry per name. Identical duplicates are dropped; conflicting ones are an error.
/// Writes `-Cllvm-args=js-lane-report=<path>`: one row per reachable item saying what the JIR
/// lane could own and, when it could not, why.
///
/// Rows are built after dedup and reachability, so the file describes the program that was
/// actually printed rather than everything the objects happened to contain. `bytes` is the printed
/// item's own length, which is the measure the optimizer report and `scripts/jir-coverage.sh`
/// both attribute to an item.
///
/// An item that carries a decoded body is `semantic`, not `available`: Phase 1 still prints from
/// the baseline lane, so having a body is not having produced JavaScript from it. Phase 2's lowerer
/// is what moves a row to `available`.
fn write_lane_report(
    dcx: &Sink,
    path: &Path,
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    lane_run: Option<&lane::LaneRun>,
) {
    let mut rows = Vec::with_capacity(reachable.len());
    for name in reachable {
        let Some(item) = table.get(name) else {
            continue;
        };
        let mut row = match &item.jir.summary {
            Some(summary) => LaneItem::of(summary),
            // No summary at all: a format 19 object, or an item the link step synthesized.
            None => LaneItem {
                name: name.as_str().to_owned(),
                bytes: 0,
                availability: LaneAvailability::Unavailable,
                decline: Some(crate::jir::Decline::Encode(
                    crate::jir::decline::EncodeDecline::Synthesized,
                )),
                class: Default::default(),
                lane: ItemLane::Baseline,
            },
        };
        row.name = name.as_str().to_owned();
        row.bytes = item.js.len() as u64;
        // What the lane did with the item, when a lane ran. An item the driver never offered to
        // the lowerer keeps the row the summary produced: `semantic`, printed from the baseline.
        if let Some(outcome) = lane_run.and_then(|run| run.outcome(name)) {
            row.lane = outcome.lane();
            match outcome.decline() {
                None => {
                    row.availability = LaneAvailability::Available;
                    row.decline = None;
                }
                Some(decline) => {
                    row.availability = LaneAvailability::Semantic;
                    row.decline = Some(decline.clone());
                }
            }
        }
        rows.push(row);
    }
    if let Err(err) = crate::lane_report::write(path, &rows) {
        dcx.err(format!("error writing `{}`: {err}", path.display()));
    }
}

/// Breadth-first search from the roots. Returns the reachable names and, for each, the item that
/// first reached it.
fn reach(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    opts: &Opts,
) -> (Vec<JsName>, HashMap<JsName, JsName>) {
    let extra_roots = &opts.roots;
    for root in extra_roots {
        if !table.contains_key(root.as_str()) {
            dcx.warn(format!(
                "`-Cllvm-args=js-root={root}` names no item in this program"
            ));
        }
    }

    let roots: Vec<JsName> = table
        .iter()
        .filter(|(name, item)| {
            item.linkage.root || extra_roots.iter().any(|root| root == name.as_str())
        })
        .map(|(name, _)| name.clone())
        .collect();

    reach_from(table, &roots)
}

/// Breadth-first search from `roots`, which is what a chunk's contents are (see [`write_chunks`]).
fn reach_from(
    table: &BTreeMap<JsName, LinkItem>,
    roots: &[JsName],
) -> (Vec<JsName>, HashMap<JsName, JsName>) {
    let mut queue: VecDeque<JsName> = VecDeque::new();
    let mut seen: Vec<JsName> = Vec::new();
    let mut in_set: std::collections::HashSet<JsName> = std::collections::HashSet::new();
    let mut parents: HashMap<JsName, JsName> = HashMap::new();

    for root in roots {
        if table.contains_key(root) && in_set.insert(root.clone()) {
            queue.push_back(root.clone());
        }
    }

    while let Some(name) = queue.pop_front() {
        seen.push(name.clone());
        let Some(item) = table.get(&name) else {
            continue;
        };
        for referenced in &item.refs {
            // The intersection: an identifier that names no item is a local, a JS builtin or a
            // property, and none of those keep anything alive. A namer-shaped name (its `$h` hash
            // infix) that no item defines is a call the monomorphization collector proved
            // unreachable and therefore never produced; `stub_missing` gives it a body that
            // throws. Either way there is nothing to walk into.
            if !table.contains_key(referenced) {
                continue;
            }
            if in_set.insert(referenced.clone()) {
                parents.insert(referenced.clone(), name.clone());
                queue.push_back(referenced.clone());
            }
        }
    }

    (seen, parents)
}

/// Reports every zombie the program can reach, with the chain of items that reach it.
///
/// `chunk` names the chunk the walk started from, so a split program says which entry point is the
/// one that cannot be built. `reported` carries across the chunks of one program: an item two
/// chunks reach is one mistake, and is reported by the first chunk that reaches it.
fn report_zombies(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    parents: &HashMap<JsName, JsName>,
    chunk: Option<&str>,
    reported: &mut BTreeSet<JsName>,
) {
    // Deterministic order: `reachable` is discovery order, which depends on the BFS; sorting by
    // name makes two runs of the same compilation report the same way.
    let mut named: Vec<&JsName> = reachable.iter().collect();
    named.sort();

    for name in named {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.zombies.is_empty() || !reported.insert(name.clone()) {
            continue;
        }
        for zombie in &item.zombies {
            let mut diag = dcx.struct_err(format!("{}: {}", zombie.loc, zombie.message));
            diag.note(format!("in `{}`", item.debug_path));
            if let Some(chunk) = chunk {
                diag.note(format!("in the chunk `{chunk}`"));
            }
            // Walk back to the root, so the report says why this item is in the program at all.
            let mut current = name;
            let mut steps = 0;
            while let Some(parent) = parents.get(current) {
                let Some(parent_item) = table.get(parent) else {
                    break;
                };
                diag.note(format!("required by `{}`", parent_item.debug_path));
                current = parent;
                steps += 1;
                if steps == 16 {
                    diag.note("...");
                    break;
                }
            }
            diag.emit();
        }
    }
}

/// The reachable items: imports, then module level bindings, then everything else.
///
/// Imports come first because a module's bindings are its header, and because an imported name may
/// be read by a binding's initializer. They are ordered by `(module, binding)` — an import item's
/// `debug_path` is the module it imports from — which depends on nothing but the items themselves.
///
/// Function declarations hoist, so their order never matters. A `let` does not: a binding that
/// names another binding has to come after it. The dependency order among bindings is a
/// depth-first post-order over `refs`. Rust allows statics that name each other, and no order of
/// plain `let`s initializes those; [`layout`] keeps such a cycle together, and the printed program
/// initializes it in two steps (`link/statics.rs`). Here, for the measurements that only count
/// bytes, a cycle is listed member by member.
///
/// Only the items of `reachable` are placed. The walk that orders a binding after the bindings it
/// names follows `refs`, and in a chunk (see [`write_chunks`]) some of those belong to another file
/// and arrive through its `import` clause: following them into this file as well would declare one
/// name twice, which is a `SyntaxError` before the module runs.
///
/// A binding carrying a [`SourceOrder`] is placed before the rest and among its own kind in that
/// order. `view!` template cloners are what need it: a trace numbers them in declaration order, so
/// a program that declares the same cloners in another order is observably different from the
/// reference one. Nothing else is disturbed, because such a binding's initializer reads only
/// imports.
#[cfg(test)]
pub(crate) fn order<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    reachable: &'a [JsName],
) -> Vec<&'a LinkItem> {
    let mut out = Vec::with_capacity(reachable.len());
    for step in layout(table, reachable) {
        match step {
            Placed::Item(item) => out.push(item),
            Placed::Cycle(members) => out.extend(members),
        }
    }
    out
}

/// [`order`], with each cycle among the bindings kept together as one [`Placed::Cycle`].
fn layout<'a>(table: &'a BTreeMap<JsName, LinkItem>, reachable: &'a [JsName]) -> Vec<Placed<'a>> {
    let members: std::collections::HashSet<&JsName> = reachable.iter().collect();
    let mut names: Vec<&JsName> = reachable.iter().collect();
    names.sort();
    // The ordered bindings first, in their own order; the rest keep the name order above. The sort
    // is stable, which is what leaves everything without an order where it already was.
    names.sort_by_key(|name| {
        let order = table.get(*name).and_then(|item| item.order.clone());
        (order.is_none(), order)
    });

    let mut out: Vec<Placed<'a>> = Vec::with_capacity(names.len());

    let mut imports: Vec<&LinkItem> = names
        .iter()
        .filter_map(|name| table.get(*name))
        .filter(|item| item.kind == ItemKind::Import)
        .collect();
    imports.sort_by(|a, b| (&a.debug_path, &a.name).cmp(&(&b.debug_path, &b.name)));
    out.extend(imports.into_iter().map(Placed::Item));

    out.extend(statics::layout(table, &members, &names));
    for name in &names {
        if let Some(item) = table.get(*name) {
            if !item.kind.is_binding() && item.kind != ItemKind::Import {
                out.push(Placed::Item(item));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use mires_jsast::artifact::{ArtifactManifest, EntryRole, ARTIFACT_SCHEMA};

    use crate::item::{ItemMap, Linkage, FORMAT_VERSION};
    use crate::jir::conflict::ConflictRelation;
    use crate::opts::DiscoverChunks;

    use super::*;

    #[test]
    fn cleanup_fallback_rejection_uses_final_references_before_text_deduplication() {
        use crate::jir::semantic::*;
        use rcgjs_object::index_vec::IndexVec;

        let mut entry = duplicate("entry", "function entry(){}", None, None);
        let mut cleanup = duplicate("cleanup", "function cleanup(){}", None, None);
        let body = Body {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            kind: BodyKind::Function {
                locals: IndexVec::new(),
                blocks: IndexVec::from(vec![BasicBlock {
                    id: BlockId(0),
                    cleanup: true,
                    statements: vec![],
                    terminator: Terminator::UnwindResume,
                }]),
            },
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![],
                result: TypeId(0),
                abi: Default::default(),
            },
        };
        cleanup.jir.body = Some(body);
        let roots = vec![entry.name.clone()];
        let empty_run = lane::LaneRun::default();
        for run in [None, Some(&empty_run)] {
            for retained in [false, true] {
                entry.refs.clear();
                if retained {
                    entry.refs.insert(cleanup.name.clone());
                }
                let table = BTreeMap::from([
                    (entry.name.clone(), entry.clone()),
                    (cleanup.name.clone(), cleanup.clone()),
                ]);
                let (reachable, _) = reach_from(&table, &roots);
                let dcx = Sink::new();
                reject_cleanup_fallbacks(&dcx, &table, &reachable, run);
                assert_eq!(dcx.errors(), u32::from(retained));
            }
        }
    }

    #[test]
    fn semantic_preparation_follows_lazy_objects_without_retaining_unused_edges() {
        use crate::item::{JirItem, JsItemJir, ObjectIdentity};
        use crate::jir::interns::Interns;
        use crate::jir::origin::OriginTable;
        use crate::jir::semantic::*;
        use crate::jir::types::*;

        // Independent objects deliberately use different string ID orders.
        let object = |name: &str, edges: &[&str], baseline: &[&str]| {
            let mut interns = Interns::new();
            let item_path = interns.intern_str(name);
            let ty = TypeId(1);
            interns.intern_type(TypeDescriptor {
                id: ty,
                name: None,
                kind: TypeKind::Tuple(vec![]),
                layout: LayoutFacts {
                    size: Some(0),
                    unsized_prefix: None,
                    align: Some(1),
                    sized: true,
                    zst: true,
                    one_zst: true,
                    needs_drop: false,
                    has_own_drop: false,
                },
                meta: Default::default(),
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: ty,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: vec![],
                },
            });
            let id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 0,
                },
                instantiation: 0,
            };
            let body = Body {
                item: id,
                kind: BodyKind::Vtable {
                    concrete: ty,
                    trait_ref: None,
                    entries: edges
                        .iter()
                        .map(|edge| VtableEntry::TraitVPtr(interns.intern_str(edge)))
                        .collect(),
                },
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![],
                    result: ty,
                    abi: Default::default(),
                },
            };
            let origins = OriginTable {
                origins: vec![],
                statements: vec![],
                terminators: vec![],
                locals: vec![],
                item_path,
                root: None,
            };
            let item = crate::jsast::js_item_from_stmt(
                JsName::new(name.to_owned()),
                ItemKind::Vtable,
                &crate::jsast::const_(
                    name,
                    crate::jsast::array(
                        baseline
                            .iter()
                            .map(|name| crate::jsast::id(*name))
                            .collect(),
                    ),
                ),
                vec![],
                Linkage::internal(),
                name.to_owned(),
            )
            .with_jir(JsItemJir::from(JirItem { body, origins }));
            let bytes = crate::item::write_object(
                "",
                &[item],
                false,
                name,
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            );
            crate::item::read_object(&bytes)
                .unwrap()
                .unwrap()
                .items
                .pop()
                .unwrap()
        };
        let items = [
            object("entry", &["cleanup"], &[]),
            object("__rt", &[], &[]),
            object("cleanup", &["missing", "entry"], &["support"]),
            object("support", &[], &[]),
            object("unused", &["entry"], &[]),
        ];
        let original: BTreeMap<_, _> = items
            .into_iter()
            .map(|item| (item.name.clone(), item))
            .collect();
        let roots = vec![JsName::new("entry".to_owned())];
        for semantic in [false, true] {
            let dcx = Sink::new();
            let mut table = original.clone();
            assert!(table.values().all(|item| item.jir.body.is_none()));
            let (mut prepared, _) = reach_from(&table, &roots);
            decode_reachable_bodies(&dcx, &mut table, &mut prepared, semantic, &Opts::default());
            assert_eq!(dcx.errors(), 0);
            let expected = if semantic {
                vec!["entry", "__rt", "cleanup", "support"]
            } else {
                vec!["entry"]
            };
            assert_eq!(
                prepared.iter().map(JsName::as_str).collect::<Vec<_>>(),
                expected
            );
            for (name, item) in &table {
                assert_eq!(item.jir.body.is_some(), prepared.contains(name));
                assert_eq!(
                    item.refs, original[name].refs,
                    "preparing cannot change printed references"
                );
            }
            assert_eq!(
                reach_from(&table, &roots).0,
                roots,
                "unused semantic candidates must be pruned"
            );
            if semantic {
                table
                    .get_mut(&roots[0])
                    .unwrap()
                    .refs
                    .insert(JsName::new("cleanup".to_owned()));
                assert_eq!(
                    reach_from(&table, &roots).0,
                    prepared.iter().filter(|name| name.as_str() != "__rt")
                        .cloned().collect::<Vec<_>>(),
                    "a retained cleanup keeps its support graph without retaining an unused runtime"
                );
            }
        }
    }

    fn unit_type_desc(id: crate::jir::types::TypeId) -> crate::jir::types::TypeDescriptor {
        use crate::jir::types::*;
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Tuple(vec![]),
            layout: LayoutFacts {
                size: Some(0),
                align: Some(1),
                sized: true,
                zst: true,
                one_zst: true,
                ..LayoutFacts::default()
            },
            meta: Default::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: vec![],
            },
        }
    }

    fn export_item_with_default_fn(
        name: &str,
        semantic: crate::jir::semantic::BodySemantic,
        default_fn_name: &str,
    ) -> LinkItem {
        use crate::item::{JirItem, JsItemJir, ObjectIdentity};
        use crate::jir::interns::Interns;
        use crate::jir::origin::OriginTable;
        use crate::jir::semantic::*;
        use crate::jir::types::*;
        use crate::jir::{ExportFieldSchema, ExportSchema};
        use rcgjs_object::index_vec::IndexVec;

        let mut interns = Interns::new();
        let item_path = interns.intern_str(name);
        let cfg_name = interns.intern_str("Config");
        let def_link = interns.intern_str(default_fn_name);
        let unit_ty = TypeId(1);
        let cfg_ty = TypeId(2);
        interns.intern_type(unit_type_desc(unit_ty));
        let mut cfg_desc = unit_type_desc(cfg_ty);
        cfg_desc.name = Some(cfg_name);
        cfg_desc.kind = TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 7,
            },
            args: vec![],
            form: NominalForm::Struct,
            variants: vec![VariantDescriptor {
                name: cfg_name,
                fields: vec![],
                logical_discr: 0,
                physical_tag: None,
                result_ok: false,
                saved_local_keys: vec![],
            }],
            niche: None,
        };
        interns.intern_type(cfg_desc);
        interns.intern_export_schema(
            cfg_ty,
            ExportSchema {
                variant_names: vec![],
                fields: vec![(
                    0,
                    0,
                    ExportFieldSchema {
                        js_name: None,
                        skip: false,
                        default: true,
                        skip_if_none: false,
                        default_fn: Some(DirectItemRef {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 99,
                                },
                                instantiation: 0,
                            },
                            link_name: def_link,
                        }),
                    },
                )],
            },
        );
        let body = Body {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            kind: BodyKind::Function {
                locals: IndexVec::from(vec![
                    Local {
                        id: LocalId(0),
                        ty: unit_ty,
                        role: LocalRole::Return,
                    },
                    Local {
                        id: LocalId(1),
                        ty: cfg_ty,
                        role: LocalRole::Argument,
                    },
                ]),
                blocks: IndexVec::from(vec![BasicBlock {
                    id: BlockId(0),
                    cleanup: false,
                    statements: vec![],
                    terminator: Terminator::Return,
                }]),
            },
            semantic,
            signature: Signature {
                arguments: vec![cfg_ty],
                result: unit_ty,
                abi: Default::default(),
            },
        };
        use crate::jir::origin::{Origin, OriginId, OriginKind};
        let origins = OriginTable {
            origins: vec![Origin {
                kind: OriginKind::Generated(item_path),
                source: None,
                inline_stack: vec![],
                local_name: None,
            }],
            statements: vec![],
            terminators: vec![OriginId(0)],
            locals: vec![OriginId(0), OriginId(0)],
            item_path,
            root: None,
        };
        let item = crate::jsast::js_item_from_stmt(
            JsName::new(name.to_owned()),
            ItemKind::Fn,
            &crate::jsast::function(name, vec!["_1".to_owned()], vec![]),
            vec![],
            Linkage::exported(name.to_owned()),
            name.to_owned(),
        )
        .with_jir(JsItemJir::from(JirItem { body, origins }));
        let bytes = crate::item::write_object(
            "",
            &[item],
            false,
            name,
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        crate::item::read_object(&bytes)
            .unwrap()
            .unwrap()
            .items
            .pop()
            .unwrap()
    }

    fn plain_lazy_fn(name: &str, baseline_ref: Option<&str>) -> LinkItem {
        use crate::item::{JirItem, JsItemJir, ObjectIdentity};
        use crate::jir::interns::Interns;
        use crate::jir::origin::OriginTable;
        use crate::jir::semantic::*;
        use crate::jir::types::TypeId;
        use rcgjs_object::index_vec::IndexVec;

        let mut interns = Interns::new();
        let item_path = interns.intern_str(name);
        let unit_ty = TypeId(1);
        interns.intern_type(unit_type_desc(unit_ty));
        let body = Body {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            kind: BodyKind::Function {
                locals: IndexVec::from(vec![Local {
                    id: LocalId(0),
                    ty: unit_ty,
                    role: LocalRole::Return,
                }]),
                blocks: IndexVec::from(vec![BasicBlock {
                    id: BlockId(0),
                    cleanup: false,
                    statements: vec![],
                    terminator: Terminator::Return,
                }]),
            },
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![],
                result: unit_ty,
                abi: Default::default(),
            },
        };
        use crate::jir::origin::{Origin, OriginId, OriginKind};
        let origins = OriginTable {
            origins: vec![Origin {
                kind: OriginKind::Generated(item_path),
                source: None,
                inline_stack: vec![],
                local_name: None,
            }],
            statements: vec![],
            terminators: vec![OriginId(0)],
            locals: vec![OriginId(0)],
            item_path,
            root: None,
        };
        let stmts = baseline_ref
            .map(|r| {
                vec![crate::jsast::expr_stmt(crate::jsast::call(
                    crate::jsast::id(r),
                    vec![],
                ))]
            })
            .unwrap_or_default();
        let item = crate::jsast::js_item_from_stmt(
            JsName::new(name.to_owned()),
            ItemKind::Fn,
            &crate::jsast::function(name, vec![], stmts),
            vec![],
            Linkage::internal(),
            name.to_owned(),
        )
        .with_jir(JsItemJir::from(JirItem { body, origins }));
        let bytes = crate::item::write_object(
            "",
            &[item],
            false,
            name,
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        crate::item::read_object(&bytes)
            .unwrap()
            .unwrap()
            .items
            .pop()
            .unwrap()
    }

    #[test]
    fn decode_reachable_bodies_prepares_export_schema_default_fns() {
        use crate::jir::semantic::BodySemantic;

        for semantic in [BodySemantic::JsExport, BodySemantic::JsCodecFromJs] {
            let items = [
                export_item_with_default_fn("entry", semantic, "default_field_fn"),
                plain_lazy_fn("default_field_fn", Some("default_helper")),
                plain_lazy_fn("default_helper", None),
                plain_lazy_fn("unrelated", None),
            ];
            let mut table: BTreeMap<_, _> = items
                .into_iter()
                .map(|item| (item.name.clone(), item))
                .collect();
            let roots = vec![JsName::new("entry".to_owned())];
            let dcx = Sink::new();
            let (mut prepared, _) = reach_from(&table, &roots);
            decode_reachable_bodies(&dcx, &mut table, &mut prepared, true, &Opts::default());
            assert_eq!(dcx.errors(), 0);
            let names: Vec<&str> = prepared.iter().map(JsName::as_str).collect();
            assert_eq!(names, vec!["entry", "default_field_fn", "default_helper"]);
            assert!(table[&JsName::new("default_field_fn".to_owned())]
                .jir
                .body
                .is_some());
            assert!(table[&JsName::new("default_helper".to_owned())]
                .jir
                .body
                .is_some());
            assert!(table[&JsName::new("unrelated".to_owned())]
                .jir
                .body
                .is_none());
        }
    }

    #[test]
    fn conflicting_object_sources_are_rejected_only_for_maps() {
        let object = |text: &str| {
            let bytes = crate::item::write_object(
                "",
                &[],
                false,
                "dependency",
                &crate::item::ObjectIdentity::default(),
                crate::jir::interns::Interns::new(),
                &BTreeMap::from([("src/lib.rs".to_owned(), text.to_owned())]),
            );
            crate::item::read_object(&bytes).unwrap().unwrap()
        };
        for source_map in [false, true] {
            let dcx = Sink::new();
            let mut read = Read {
                source_map,
                ..Read::default()
            };
            read.extend(&dcx, "first", object("first source"));
            read.extend(&dcx, "same", object("first source"));
            assert_eq!(dcx.errors(), 0);
            read.extend(&dcx, "different", object("different source"));
            assert_eq!(dcx.errors(), u32::from(source_map));
            if source_map {
                assert_eq!(read.sources["src/lib.rs"], "first source");
            } else {
                assert!(read.sources.is_empty());
            }
        }
    }

    use crate::item::{Availability, ItemSummary, SemanticKey};
    use crate::jir::hash::Hash128;
    use crate::jir::semantic::{DefinitionId, ItemId};

    #[test]
    fn namer_shape_requires_the_exact_hash_suffix() {
        assert!(is_namer_name("crate$item$h0123456789abcdef"));
        assert!(is_namer_name("crate$item$h0123456789abcdef$n1"));
        assert!(is_namer_name("crate$item$h0123456789abcdef$n1$2"));
        assert!(!is_namer_name("$v4$high"));
        assert!(!is_namer_name("acc$high"));
        assert!(!is_namer_name("crate$item$h0123"));
        assert!(!is_namer_name("crate$item$h0123456789abcdef$other"));
    }

    fn duplicate(name: &str, js: &str, item: Option<u64>, hash: Option<u64>) -> LinkItem {
        let summary = ItemSummary {
            key: SemanticKey {
                link_name: name.to_owned(),
                item: item.map(|local_hash| ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash,
                    },
                    instantiation: u128::from(local_hash),
                }),
            },
            body_hash: hash.map(|lo| Hash128 { lo, hi: 0 }),
            semantic_hash: hash.map(|lo| Hash128 { lo, hi: 0 }),
            availability: Availability::Available,
            deps: Vec::new(),
            abi: None,
            physical: None,
            kind: ItemKind::Fn,
            linkage: Linkage::internal(),
            order: None,
            dts: false,
            fallback: Default::default(),
            body: None,
            origin: None,
            estimated_bytes: js.len() as u32,
            class: Default::default(),
        };
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: format!("path::{name}"),
            crate_name: "test".to_owned(),
            order: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: crate::item::LinkJir::from_summary(summary),
        }
    }

    /// The case v1 declined on and this rule merges: one item, two objects, bodies that normalize
    /// to the same thing even though their encoded bytes (and, here, their printed text) differ.
    #[test]
    fn one_item_from_two_objects_merges_on_the_normalized_hash() {
        let dcx = Sink::new();
        let mut conflicts = Vec::new();
        let table = dedup(
            &dcx,
            vec![
                duplicate("f", "function f(){/*a*/}", Some(1), Some(7)),
                duplicate("f", "function f(){/*b*/}", Some(1), Some(7)),
            ],
            &mut conflicts,
        );
        assert_eq!(dcx.errors(), 0, "equal bodies are never an error");
        assert_eq!(table.len(), 1);
        assert!(conflicts.is_empty(), "nothing had to be chosen");
    }

    /// Two bodies for one item: a choice recorded for the autopsy, never a lost item and never an
    /// error. The smaller normalized hash wins whichever order the objects were read in.
    #[test]
    fn two_bodies_for_one_item_choose_the_smaller_hash_either_way_round() {
        for (first, second) in [(9u64, 4u64), (4, 9)] {
            let dcx = Sink::new();
            let mut conflicts = Vec::new();
            let table = dedup(
                &dcx,
                vec![
                    duplicate("f", "function f(){/*a*/}", Some(1), Some(first)),
                    duplicate("f", "function f(){/*b*/}", Some(1), Some(second)),
                ],
                &mut conflicts,
            );
            assert_eq!(dcx.errors(), 0, "a body difference is not an error");
            let kept = table[&JsName::new("f".to_owned())]
                .jir
                .summary
                .as_ref()
                .and_then(|summary| summary.semantic_hash)
                .expect("a body survived");
            assert_eq!(kept, Hash128 { lo: 4, hi: 0 });
            assert_eq!(conflicts.len(), 1);
            assert_eq!(conflicts[0].relation, ConflictRelation::Duplicate);
        }
    }

    /// The one case that is still a hard error: one JavaScript name over two Rust items.
    #[test]
    fn one_name_over_two_items_is_still_an_error() {
        let dcx = Sink::new();
        let mut conflicts = Vec::new();
        dedup(
            &dcx,
            vec![
                duplicate("f", "function f(){}", Some(1), Some(1)),
                duplicate("f", "function f(){}", Some(2), Some(1)),
            ],
            &mut conflicts,
        );
        assert_eq!(dcx.errors(), 1);
    }

    /// A copy of `name` with a body (`hash`), with or without cleanup edges in its summary.
    fn body_copy(name: &str, hash: u64, cleanup: bool) -> LinkItem {
        let mut copy = duplicate(
            name,
            &format!("function {name}(){{/*{hash}*/}}"),
            Some(1),
            Some(hash),
        );
        let summary = copy.jir.summary.as_mut().expect("a summary");
        summary.body = Some(Default::default());
        if cleanup {
            summary.class.insert(crate::jir::summary::ItemClass::UNWIND);
        }
        copy
    }

    /// A copy of `name` that owes cleanup but declined encoding, as the producer writes it.
    fn declined_cleanup_copy(name: &str) -> LinkItem {
        let mut copy = duplicate(
            name,
            &format!("function {name}(){{/*declined*/}}"),
            Some(1),
            None,
        );
        copy.zombies.push(crate::item::FlatZombie {
            loc: "src/lib.rs:1:1".to_owned(),
            message: format!("{CLEANUP_LOWERING_REQUIRED} (encoding: None)"),
            kind: crate::item::ZombieKind::Unsupported,
        });
        copy
    }

    fn kept(table: &BTreeMap<JsName, LinkItem>, name: &str) -> LinkItem {
        table[&JsName::new(name.to_owned())].clone()
    }

    /// The copy lowered from MIR that kept its cleanup paths survives even when the copy lowered
    /// from MIR that lost them (rustc's optimized MIR under `-Cpanic=abort`) has the smaller hash,
    /// whichever order the objects were read in. With cleanup on both sides the smaller hash wins.
    #[test]
    fn a_copy_with_cleanup_edges_beats_a_smaller_hash_without_them() {
        for (cleanup_low, cleanup_high, expected) in [
            (false, true, 9u64),
            (true, false, 4),
            (true, true, 4),
            (false, false, 4),
        ] {
            for reversed in [false, true] {
                let dcx = Sink::new();
                let mut conflicts = Vec::new();
                let mut items = vec![
                    body_copy("f", 4, cleanup_low),
                    body_copy("f", 9, cleanup_high),
                ];
                if reversed {
                    items.reverse();
                }
                let table = dedup(&dcx, items, &mut conflicts);
                assert_eq!(dcx.errors(), 0);
                assert_eq!(conflicts.len(), 1);
                let summary = kept(&table, "f").jir.summary.expect("a summary");
                assert_eq!(
                    summary.semantic_hash,
                    Some(Hash128 {
                        lo: expected,
                        hi: 0
                    })
                );
            }
        }
    }

    /// A copy that owes cleanup but has no body is kept, zombie and all, over a body without
    /// cleanup edges, so a reachable use fails the link instead of losing its destructors. A body
    /// with cleanup edges is the faithful copy and is kept over both.
    #[test]
    fn a_declined_cleanup_copy_is_not_replaced_by_a_body_without_cleanup() {
        let orders = |items: Vec<LinkItem>| {
            let mut reversed = items.clone();
            reversed.reverse();
            [items, reversed]
        };
        for items in orders(vec![declined_cleanup_copy("f"), body_copy("f", 3, false)])
            .into_iter()
            .chain(orders(vec![
                declined_cleanup_copy("f"),
                duplicate("f", "function f(){}", Some(1), None),
            ]))
        {
            let dcx = Sink::new();
            let table = dedup(&dcx, items, &mut Vec::new());
            let f = kept(&table, "f");
            assert!(
                !f.jir.has_body(),
                "the cleanup-free body must not be adopted"
            );
            assert!(f.zombies[0].message.starts_with(CLEANUP_LOWERING_REQUIRED));
            let (reachable, parents) = reach_from(&table, std::slice::from_ref(&f.name));
            report_zombies(
                &dcx,
                &table,
                &reachable,
                &parents,
                None,
                &mut BTreeSet::new(),
            );
            assert_eq!(
                dcx.errors(),
                1,
                "a reachable copy that owes cleanup fails the link"
            );
        }
        for items in orders(vec![
            declined_cleanup_copy("f"),
            body_copy("f", 3, true),
            body_copy("f", 2, false),
        ]) {
            let dcx = Sink::new();
            let table = dedup(&dcx, items, &mut Vec::new());
            let f = kept(&table, "f");
            assert_eq!(dcx.errors(), 0);
            assert!(f.zombies.is_empty());
            assert_eq!(
                f.jir.summary.and_then(|summary| summary.semantic_hash),
                Some(Hash128 { lo: 3, hi: 0 })
            );
        }
    }

    /// An item encoded in one crate and declined in another keeps the body that exists, with no
    /// decline of its own: that is ordinary, not a conflict.
    #[test]
    fn a_body_on_one_side_only_is_kept_without_a_conflict() {
        for order in [false, true] {
            let dcx = Sink::new();
            let mut conflicts = Vec::new();
            let with = duplicate("f", "function f(){}", Some(1), Some(3));
            let without = duplicate("f", "function f(){}", Some(1), None);
            let items = match order {
                false => vec![with, without],
                true => vec![without, with],
            };
            let table = dedup(&dcx, items, &mut conflicts);
            assert_eq!(dcx.errors(), 0);
            assert!(conflicts.is_empty());
            assert_eq!(
                table[&JsName::new("f".to_owned())]
                    .jir
                    .summary
                    .as_ref()
                    .and_then(|summary| summary.semantic_hash),
                Some(Hash128 { lo: 3, hi: 0 })
            );
        }
    }

    /// A chunk's `order` places what the chunk owns and nothing it imports: a binding that names a
    /// binding another chunk owns comes after its `import`, and the import is not declared again.
    #[test]
    fn order_places_only_the_items_it_is_given() {
        let binding = |name: &str, refs: &[&str]| {
            let mut item = duplicate(name, &format!("let {name};\n"), None, None);
            item.kind = ItemKind::Static;
            item.refs = refs.iter().map(|r| JsName::new((*r).to_owned())).collect();
            item
        };
        let table: BTreeMap<JsName, LinkItem> = [
            binding("shared_table", &[]),
            binding("own_index", &["shared_table"]),
            binding("own_other", &["own_index"]),
        ]
        .into_iter()
        .map(|item| (item.name.clone(), item))
        .collect();
        let whole: Vec<JsName> = table.keys().cloned().collect();
        let placed: Vec<&str> = order(&table, &whole)
            .iter()
            .map(|item| item.name.as_str())
            .collect();
        assert_eq!(placed, ["shared_table", "own_index", "own_other"]);
        let chunk = [
            JsName::new("own_other".to_owned()),
            JsName::new("own_index".to_owned()),
        ];
        let placed: Vec<&str> = order(&table, &chunk)
            .iter()
            .map(|item| item.name.as_str())
            .collect();
        assert_eq!(placed, ["own_index", "own_other"]);
    }

    #[test]
    fn track_caller_export_gets_byte_string_facade_with_default_and_wrapped_location() {
        use crate::jir::interns::Interns;
        use crate::jir::semantic::*;
        use crate::jir::types::*;
        use rcgjs_object::item::LinkJir;

        let mut interns = Interns::new();
        let loc_name = interns.intern_str("Location");
        let filename_key = interns.intern_str("filename");
        let line_key = interns.intern_str("line");
        let col_key = interns.intern_str("col");

        let make_desc = |id: u128, kind: TypeKind| TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind,
            layout: LayoutFacts::default(),
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(id),
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        };

        let str_ty = TypeId(1);
        let str_ref_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let loc_ty = TypeId(4);
        interns.types = TypeTable::from(vec![
            make_desc(str_ty.0, TypeKind::Str),
            make_desc(
                str_ref_ty.0,
                TypeKind::Reference {
                    pointee: str_ty,
                    mutable: false,
                },
            ),
            make_desc(
                u32_ty.0,
                TypeKind::Integer {
                    signed: false,
                    bits: 32,
                },
            ),
            make_desc(
                loc_ty.0,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 42,
                    },
                    args: Vec::new(),
                    form: NominalForm::Struct,
                    variants: vec![VariantDescriptor {
                        name: loc_name,
                        fields: vec![
                            FieldDescriptor {
                                key: FieldKey::Name(filename_key),
                                ty: str_ref_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(line_key),
                                ty: u32_ty,
                                offset: 4,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(col_key),
                                ty: u32_ty,
                                offset: 8,
                            },
                        ],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
            ),
        ]);

        let mut tc_item = duplicate(
            "tc_exported",
            "function tc_exported(s, $loc) { return s.length + $loc.filename.length; }",
            Some(1),
            Some(1),
        );
        tc_item.linkage = Linkage::exported("tc_exported".to_owned());
        tc_item.jir = LinkJir::default();
        tc_item.jir.use_interns(interns);
        tc_item.jir.body = Some(Body {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            kind: BodyKind::Function {
                locals: rcgjs_object::index_vec::IndexVec::new(),
                blocks: rcgjs_object::index_vec::IndexVec::new(),
            },
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![str_ref_ty],
                result: u32_ty,
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: true,
                    inline: InlineHint::None,
                },
            },
        });

        let mut table = BTreeMap::from([(JsName::new("tc_exported".to_owned()), tc_item)]);
        let mut reachable = vec![JsName::new("tc_exported".to_owned())];
        let dcx = Sink::new();
        let moved = byte_string_facades(
            &dcx,
            &mut table,
            &mut reachable,
            crate::lower::bstr::StrHostMode::Bytes,
            &Opts::default(),
        );
        assert_eq!(dcx.errors(), 0);
        assert_eq!(
            moved,
            vec![(
                JsName::new("tc_exported".to_owned()),
                JsName::new("tc_exported$bstr".to_owned())
            )]
        );
        let facade_js = &table[&JsName::new("tc_exported".to_owned())].js;
        assert!(facade_js.contains("a_loc"), "{facade_js}");
        assert!(facade_js.contains("<host>"), "{facade_js}");
        assert!(facade_js.contains("filename"), "{facade_js}");
        assert!(facade_js.contains("bstr_ref_in"), "{facade_js}");
    }

    #[test]
    fn track_caller_export_disambiguates_core_location_from_user_location_struct() {
        use crate::jir::interns::{Interns, StrId};
        use crate::jir::origin::CallerLocation;
        use crate::jir::semantic::*;
        use crate::jir::types::*;
        use rcgjs_object::index_vec::IndexVec;
        use rcgjs_object::item::LinkJir;

        let mut interns = Interns::new();
        let loc_name = interns.intern_str("Location");
        let name_key = interns.intern_str("name");
        let x_key = interns.intern_str("x");
        let y_key = interns.intern_str("y");
        let filename_key = interns.intern_str("filename");
        let line_key = interns.intern_str("line");
        let col_key = interns.intern_str("col");
        let intrinsic_name = interns.intern_str("caller_location");

        let make_desc = |id: u128, kind: TypeKind| TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind,
            layout: LayoutFacts::default(),
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(id),
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        };

        let str_ty = TypeId(1);
        let str_ref_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let user_loc_ty = TypeId(4);
        let user_loc_ref_ty = TypeId(5);
        let core_loc_ty = TypeId(6);
        let core_loc_ref_ty = TypeId(7);

        let make_loc_struct =
            |ty: u128, crate_id: u64, local_hash: u64, keys: (StrId, StrId, StrId)| {
                make_desc(
                    ty,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id,
                            local_hash,
                        },
                        args: Vec::new(),
                        form: NominalForm::Struct,
                        variants: vec![VariantDescriptor {
                            name: loc_name,
                            fields: vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(keys.0),
                                    ty: str_ref_ty,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(keys.1),
                                    ty: u32_ty,
                                    offset: 4,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(keys.2),
                                    ty: u32_ty,
                                    offset: 8,
                                },
                            ],
                            logical_discr: 0,
                            physical_tag: None,
                            result_ok: false,
                            saved_local_keys: Vec::new(),
                        }],
                        niche: None,
                    },
                )
            };

        let mut str_ref_desc = make_desc(
            str_ref_ty.0,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
        );
        str_ref_desc.js.pointer_form = Some(PointerForm::Str);

        let mut user_loc_desc = make_loc_struct(user_loc_ty.0, 7, 100, (name_key, x_key, y_key));
        user_loc_desc.js.is_indirect = true;
        user_loc_desc.js.fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(name_key),
                ty: str_ref_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(x_key),
                ty: u32_ty,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(y_key),
                ty: u32_ty,
                offset: 8,
            },
        ];

        let mut user_loc_ref_desc = make_desc(
            user_loc_ref_ty.0,
            TypeKind::Reference {
                pointee: user_loc_ty,
                mutable: false,
            },
        );
        user_loc_ref_desc.js.pointer_form = Some(PointerForm::Thin);

        let mut core_loc_desc =
            make_loc_struct(core_loc_ty.0, 99, 200, (filename_key, line_key, col_key));
        core_loc_desc.js.is_indirect = true;

        let mut core_loc_ref_desc = make_desc(
            core_loc_ref_ty.0,
            TypeKind::Reference {
                pointee: core_loc_ty,
                mutable: false,
            },
        );
        core_loc_ref_desc.js.pointer_form = Some(PointerForm::Thin);

        interns.types = TypeTable::from(vec![
            make_desc(str_ty.0, TypeKind::Str),
            str_ref_desc,
            make_desc(
                u32_ty.0,
                TypeKind::Integer {
                    signed: false,
                    bits: 32,
                },
            ),
            user_loc_desc,
            user_loc_ref_desc,
            core_loc_desc,
            core_loc_ref_desc,
        ]);

        let mut tc_item = duplicate(
            "tc_ambig",
            "function tc_ambig(u, $loc) { return u.name.length + $loc.filename.length; }",
            Some(1),
            Some(1),
        );
        tc_item.linkage = Linkage::exported("tc_ambig".to_owned());
        tc_item.jir = LinkJir::default();
        tc_item.jir.use_interns(interns);
        tc_item.jir.body = Some(Body {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            kind: BodyKind::Function {
                locals: IndexVec::from(vec![
                    Local {
                        id: LocalId(0),
                        role: LocalRole::Return,
                        ty: u32_ty,
                    },
                    Local {
                        id: LocalId(1),
                        role: LocalRole::Argument,
                        ty: user_loc_ref_ty,
                    },
                    Local {
                        id: LocalId(2),
                        role: LocalRole::Temporary,
                        ty: core_loc_ref_ty,
                    },
                ]),
                blocks: IndexVec::from(vec![BasicBlock {
                    id: BlockId(0),
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        function: Operand {
                            ty: TypeId(1),
                            kind: OperandKind::Constant(Constant::ZeroSized),
                        },
                        callee: Callee::Intrinsic {
                            name: intrinsic_name,
                            types: Vec::new(),
                            fallback: None,
                        },
                        arguments: Vec::new(),
                        destination: Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: core_loc_ref_ty,
                        },
                        target: None,
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    }),
                }]),
            },
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![user_loc_ref_ty],
                result: u32_ty,
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: true,
                    inline: InlineHint::None,
                },
            },
        });

        let mut table = BTreeMap::from([(JsName::new("tc_ambig".to_owned()), tc_item)]);
        let mut reachable = vec![JsName::new("tc_ambig".to_owned())];
        let dcx = Sink::new();
        let moved = byte_string_facades(
            &dcx,
            &mut table,
            &mut reachable,
            crate::lower::bstr::StrHostMode::Bytes,
            &Opts::default(),
        );
        assert_eq!(dcx.errors(), 0);
        assert_eq!(moved.len(), 1);
        let facade_js = &table[&JsName::new("tc_ambig".to_owned())].js;
        assert!(facade_js.contains("filename:"), "{facade_js}");
        assert!(facade_js.contains("col: 1"), "{facade_js}");
        assert!(!facade_js.contains("file:"), "{facade_js}");
        assert!(!facade_js.contains("{ name:"), "{facade_js}");
    }

    #[test]
    fn inline_runtime_rebases_source_map_lines_and_clears_manifest_runtime() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "jsc-link-inline-rt-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let mut item = duplicate(
            "run",
            "function run() {\n  return __rt.js_catch_unwind(() => __rt.js_now_ms(), 0);\n}\n",
            Some(1),
            Some(1),
        );
        item.linkage = Linkage::exported("run".to_owned());
        item.map = ItemMap {
            sources: vec!["src/lib.rs".to_owned()],
            names: vec!["run".to_owned()],
            // Line 1, col 9 inside `item.js` -> `__rt.js_catch_unwind...` at src line 10, col 4.
            segments: vec![crate::item::MapSegment {
                line: 1,
                col: 9,
                source: 0,
                src_line: 10,
                src_col: 4,
                name: Some(0),
            }],
        };

        let out_path = dir.join("app.js");
        let unit = Unit {
            label: "program".to_owned(),
            path: Some(out_path),
            items: vec![&item],
            exports: BTreeSet::new(),
            entry: None,
        };
        let sources = BTreeMap::from([("src/lib.rs".to_owned(), "fn run() {}\n".to_owned())]);
        let opts = crate::opts::Opts {
            modules: Modules::Esm,
            runtime: RuntimeMode::Inline,
            source_map: true,
            ..crate::opts::Opts::default()
        };

        let dcx = Sink::new();
        let printed = print_units_with_opts(&dcx, &opts, &sources, &[unit], false);
        assert_eq!(dcx.errors(), 0);
        let printed = &printed[0];

        // Prelude is prepended ahead of the prologue with no import and no global mutation.
        assert!(!printed.text.contains("import * as __rt"));
        assert!(!printed.text.contains("globalThis.__rt."));
        assert!(printed.text.contains(
            "const __rt = { js_now_ms: $rt_js_now_ms, js_catch_unwind: $rt_js_catch_unwind };"
        ));
        assert!(printed.text.contains("export { run };\n"));

        // Self-contained inline module clears `program.runtime`.
        let program_artifact = &printed.artifacts["app.js"];
        assert!(program_artifact.runtime.is_none());
        assert!(program_artifact.imports.is_empty());

        // Find the actual 0-based line index of the mapped statement in the emitted program.
        let actual_line = printed
            .text
            .lines()
            .position(|line| line.contains("__rt.js_catch_unwind"))
            .expect("mapped line present in output");
        assert!(
            actual_line > 2,
            "prelude must shift the item down: {actual_line}"
        );

        // Read the emitted source map and verify the mapping landed on `actual_line` (not line 2).
        let map_text = fs::read_to_string(dir.join("app.js.map")).expect("read source map");
        let map_json: serde_json::Value = serde_json::from_str(&map_text).expect("valid map JSON");
        let mappings = map_json["mappings"].as_str().expect("mappings string");
        let mapping_lines: Vec<&str> = mappings.split(';').collect();
        // Every line before `actual_line` maps only to the generated source (col 0, single 4-tuple).
        // `actual_line` carries the 5-tuple segment with `name` index 0 (column 9).
        assert!(actual_line < mapping_lines.len());
        // Column 9 in VLQ is 'S' (9 << 1 = 18 -> BASE64[18] = 'S').
        assert!(
            mapping_lines[actual_line].starts_with('S'),
            "expected column-9 mapping on line {actual_line}, got `{}`",
            mapping_lines[actual_line]
        );
        // Line 2 (where the unshifted segment would have landed) must NOT carry that mapping.
        assert!(
            !mapping_lines[2].starts_with('S'),
            "old unshifted line 2 should only have generated filler, got `{}`",
            mapping_lines[2]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inline_runtime_reports_unknown_external_members_and_none_mode_omits_module() {
        let mut ext_item = duplicate(
            "run",
            "function run() { return __rt.host_only(); }\n",
            Some(1),
            Some(1),
        );
        ext_item.linkage = Linkage::exported("run".to_owned());

        let unit = Unit {
            label: "program".to_owned(),
            path: Some(PathBuf::from("/tmp/nonexistent-test-unit.js")),
            items: vec![&ext_item],
            exports: BTreeSet::new(),
            entry: None,
        };
        let inline_opts = crate::opts::Opts {
            modules: Modules::Esm,
            runtime: RuntimeMode::Inline,
            ..crate::opts::Opts::default()
        };
        let dcx = Sink::new();
        let _ = print_units_with_opts(&dcx, &inline_opts, &BTreeMap::new(), &[unit], false);
        assert_eq!(dcx.errors(), 1, "external member in inline mode must error");

        let unit_none = Unit {
            label: "program".to_owned(),
            path: Some(PathBuf::from("/tmp/nonexistent-test-unit.js")),
            items: vec![&ext_item],
            exports: BTreeSet::new(),
            entry: None,
        };
        let none_opts = crate::opts::Opts {
            modules: Modules::Esm,
            runtime: RuntimeMode::None,
            ..crate::opts::Opts::default()
        };
        let dcx_none = Sink::new();
        let printed =
            print_units_with_opts(&dcx_none, &none_opts, &BTreeMap::new(), &[unit_none], false);
        assert_eq!(dcx_none.errors(), 0);
        let rt = printed[0].artifacts["nonexistent-test-unit.js"]
            .runtime
            .as_ref()
            .expect("none mode still records runtime requirement");
        assert!(
            rt.module.is_none(),
            "none mode does not declare an ESM import"
        );
        assert!(rt.external.contains("host_only"));
    }

    #[test]
    fn synthesizes_es6_class_in_esm_script_and_minified_modes_and_runs_in_node() {
        use std::process::Command;
        use std::sync::atomic::{AtomicU64, Ordering};

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "jsc-link-class-synth-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let make_exported = |name: &str, js: &str| {
            let mut item = duplicate(name, js, Some(1), Some(1));
            item.linkage = Linkage::exported(name.to_owned());
            item
        };

        let drop_log = duplicate("let $drops = 0;\n", "let $drops = 0;\n", Some(1), Some(1));
        let mut drop_state = drop_log;
        drop_state.name = JsName::new("$drops".to_owned());
        drop_state.kind = ItemKind::Static;
        drop_state.linkage = Linkage {
            fixed_name: Some("$drops".to_owned()),
            root: false,
            exported: false,
            chunk: None,
        };

        let cls_drop = make_exported(
            "__mires_cls$Counter$__drop",
            "function __mires_cls$Counter$__drop(p) { $drops += 1; p.freed = true; }\n",
        );
        let cls_new = make_exported(
            "__mires_cls$Counter$new",
            "function __mires_cls$Counter$new(init) { return { v: init, freed: false }; }\n",
        );
        let cls_inc = make_exported(
            "__mires_cls$Counter$increment",
            "function __mires_cls$Counter$increment(p, by) { p.v += by; return p.v; }\n",
        );
        let cls_val = make_exported(
            "__mires_cls$Counter$value",
            "function __mires_cls$Counter$value(p) { return p.v; }\n",
        );
        let cls_take = make_exported(
            "__mires_cls$Counter$__take$intoValue",
            "function __mires_cls$Counter$__take$intoValue(p) { return p.v; }\n",
        );
        let cls_from_zero = make_exported(
            "__mires_cls$Counter$__static_ctor$fromZero",
            "function __mires_cls$Counter$__static_ctor$fromZero() { return { v: 0, freed: false }; }\n",
        );
        let cls_version = make_exported(
            "__mires_cls$Counter$__static$version",
            "function __mires_cls$Counter$__static$version() { return \"1.0\"; }\n",
        );
        let ro_drop = make_exported(
            "__mires_cls$ReadOnly$__drop",
            "function __mires_cls$ReadOnly$__drop(p) { $drops += 1; }\n",
        );
        let ro_open = make_exported(
            "__mires_cls$ReadOnly$__static_ctor$open",
            "function __mires_cls$ReadOnly$__static_ctor$open(x) { return { x }; }\n",
        );
        let ro_get = make_exported(
            "__mires_cls$ReadOnly$get",
            "function __mires_cls$ReadOnly$get(p) { return p.x; }\n",
        );
        let drops_fn = make_exported("get_drops", "function get_drops() { return $drops; }\n");

        let items = vec![
            &drop_state,
            &cls_drop,
            &cls_new,
            &cls_inc,
            &cls_val,
            &cls_take,
            &cls_from_zero,
            &cls_version,
            &ro_drop,
            &ro_open,
            &ro_get,
            &drops_fn,
        ];

        // 1. ESM mode
        let esm_path = dir.join("counter.mjs");
        let unit_esm = Unit {
            label: "program".to_owned(),
            path: Some(esm_path.clone()),
            items: items.clone(),
            exports: BTreeSet::new(),
            entry: None,
        };
        let esm_opts = crate::opts::Opts {
            modules: Modules::Esm,
            runtime: RuntimeMode::None,
            ..crate::opts::Opts::default()
        };
        let dcx = Sink::new();
        let printed_esm =
            print_units_with_opts(&dcx, &esm_opts, &BTreeMap::new(), &[unit_esm], false);
        assert_eq!(dcx.errors(), 0);
        let esm_text = &printed_esm[0].text;
        assert!(esm_text.contains("class Counter {"), "{esm_text}");
        assert!(esm_text.contains("class ReadOnly {"), "{esm_text}");
        assert!(
            esm_text.contains("export { Counter, ReadOnly, get_drops };\n"),
            "{esm_text}"
        );
        assert!(
            !esm_text.contains("export { __mires_cls$"),
            "raw class helpers must not be exported:\n{esm_text}"
        );
        assert!(
            !esm_text.contains("#ptr") && !esm_text.contains("??"),
            "synthesized class must stay ES2018-compatible:\n{esm_text}"
        );
        let art = &printed_esm[0].artifacts["counter.mjs"];
        assert_eq!(
            art.exports,
            BTreeSet::from([
                "Counter".to_owned(),
                "ReadOnly".to_owned(),
                "get_drops".to_owned()
            ])
        );
        fs::write(&esm_path, esm_text).expect("write esm file");

        let esm_runner = dir.join("test_esm.mjs");
        fs::write(
            &esm_runner,
            "\
import assert from 'node:assert';
import { Counter, ReadOnly, get_drops } from './counter.mjs';
const c = new Counter(10);
assert.strictEqual(c.value(), 10);
assert.strictEqual(c.increment(5), 15);
assert.strictEqual(c.intoValue(), 15);
assert.throws(() => c.value(), /Counter was already freed/);
c.free(); // already consumed -> must not double drop
assert.strictEqual(get_drops(), 0);

const z = Counter.fromZero();
assert.ok(z instanceof Counter);
assert.strictEqual(z.value(), 0);
assert.strictEqual(Counter.version(), '1.0');
z.free();
z.free(); // idempotent
assert.strictEqual(get_drops(), 1);
assert.throws(() => z.increment(1), /Counter was already freed/);

assert.throws(() => new ReadOnly(), /ReadOnly cannot be constructed directly/);
const ro = ReadOnly.open(99);
assert.ok(ro instanceof ReadOnly);
assert.strictEqual(ro.get(), 99);
ro.free();
assert.strictEqual(get_drops(), 2);
",
        )
        .expect("write esm runner");

        let out = Command::new("node")
            .arg(&esm_runner)
            .output()
            .expect("node executable must be available");
        assert!(
            out.status.success(),
            "node ESM test failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );

        // 2. Script + minified mode
        let script_unit = Unit {
            label: "program".to_owned(),
            path: None,
            items,
            exports: BTreeSet::new(),
            entry: None,
        };
        let script_opts = crate::opts::Opts {
            modules: Modules::Script,
            runtime: RuntimeMode::None,
            minify: rcgjs_object::opts::MinifyMode::All,
            ..crate::opts::Opts::default()
        };
        let dcx_s = Sink::new();
        let printed_s = print_units_with_opts(
            &dcx_s,
            &script_opts,
            &BTreeMap::new(),
            &[script_unit],
            false,
        );
        assert_eq!(dcx_s.errors(), 0);
        let script_text = &printed_s[0].text;
        assert!(!script_text.contains("export{"), "{script_text}");
        assert!(script_text.contains("class Counter{"), "{script_text}");
        assert!(
            script_text.contains("globalThis.Counter=Counter;"),
            "{script_text}"
        );

        let script_check = format!(
            "const assert = require('assert');\n{script_text}\n\
             const c = new globalThis.Counter(3);\n\
             assert.strictEqual(c.increment(4), 7);\n\
             c.free();\n\
             assert.throws(() => c.value(), /Counter was already freed/);\n"
        );
        let out_s = Command::new("node")
            .arg("-e")
            .arg(&script_check)
            .output()
            .expect("node executable must be available");
        assert!(
            out_s.status.success(),
            "node Script+Minified test failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out_s.stdout),
            String::from_utf8_lossy(&out_s.stderr),
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_and_writes_attribute_discovered_chunks_with_roles_and_validation() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "jsc-link-discover-chunks-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let mut shared_helper = duplicate(
            "shared_helper",
            "function shared_helper() { return 42; }\n",
            Some(1),
            Some(1),
        );
        shared_helper.linkage = Linkage::internal();

        let mut counter_fn = duplicate(
            "mount_counter",
            "function mount_counter() { return shared_helper() + 1; }\n",
            Some(2),
            Some(2),
        );
        counter_fn
            .refs
            .insert(JsName::new("shared_helper".to_owned()));
        counter_fn.linkage = Linkage::exported("mount_counter".to_owned())
            .with_chunk("counter".to_owned(), EntryRole::Island);

        let mut worker_fn = duplicate(
            "run_worker",
            "function run_worker() { return shared_helper() + 2; }\n",
            Some(3),
            Some(3),
        );
        worker_fn
            .refs
            .insert(JsName::new("shared_helper".to_owned()));
        worker_fn.linkage = Linkage::exported("run_worker".to_owned())
            .with_chunk("bg".to_owned(), EntryRole::Worker);

        let table: BTreeMap<JsName, LinkItem> = [shared_helper, counter_fn, worker_fn]
            .into_iter()
            .map(|item| (item.name.clone(), item))
            .collect();

        // 1. Auto + Script silently ignores discovered chunks.
        let script_opts = Opts {
            modules: Modules::Script,
            discover_chunks: DiscoverChunks::Auto,
            ..Opts::default()
        };
        assert!(!is_chunked(&script_opts, &table));
        let dcx = Sink::new();
        let eff = resolve_effective_opts(&dcx, &script_opts, &table).expect("valid script opts");
        assert_eq!(dcx.errors(), 0);
        assert!(eff.chunks.is_empty());

        // 2. Off + ESM ignores discovered chunks.
        let off_opts = Opts {
            modules: Modules::Esm,
            discover_chunks: DiscoverChunks::Off,
            ..Opts::default()
        };
        assert!(!is_chunked(&off_opts, &table));
        let dcx = Sink::new();
        let eff = resolve_effective_opts(&dcx, &off_opts, &table).expect("valid off opts");
        assert_eq!(dcx.errors(), 0);
        assert!(eff.chunks.is_empty());

        // 3. Auto + ESM discovers both chunks in deterministic `(chunk.name, export_name)` order
        //    and writes per-chunk files + shared chunk + manifest roles.
        let esm_opts = Opts {
            modules: Modules::Esm,
            runtime: RuntimeMode::None,
            discover_chunks: DiscoverChunks::Auto,
            ..Opts::default()
        };
        assert!(is_chunked(&esm_opts, &table));
        let dcx = Sink::new();
        let eff = resolve_effective_opts(&dcx, &esm_opts, &table).expect("discovered chunks");
        assert_eq!(dcx.errors(), 0);
        assert_eq!(
            eff.chunks,
            vec![
                ("bg".to_owned(), "run_worker".to_owned()),
                ("counter".to_owned(), "mount_counter".to_owned()),
            ]
        );
        let out_path = dir.join("app.js");
        let mut deployment = ArtifactManifest {
            schema: ARTIFACT_SCHEMA,
            object_format: FORMAT_VERSION,
            jir_schema: crate::jir::JIR_SCHEMA,
            semantic_policy: "faithful".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries: BTreeMap::new(),
            artifacts: BTreeMap::new(),
        };
        write_chunks(
            &dcx,
            &eff,
            &BTreeMap::new(),
            &table,
            &out_path,
            &mut deployment,
            false,
        );
        assert_eq!(dcx.errors(), 0);
        assert_eq!(deployment.entries["counter"].role, EntryRole::Island);
        assert_eq!(deployment.entries["bg"].role, EntryRole::Worker);
        assert_eq!(deployment.entries["shared"].role, EntryRole::Shared);
        assert!(dir.join("counter.js").exists());
        assert!(dir.join("bg.js").exists());
        assert!(dir.join("shared.js").exists());

        // 4. Explicit `js-chunk=` matching discovered `(name, entry)` deduplicates cleanly and
        //    preserves discovered role unless explicit `js-chunk-role=` overrides it.
        let mut dedup_opts = esm_opts.clone();
        dedup_opts
            .chunks
            .push(("counter".to_owned(), "mount_counter".to_owned()));
        let dcx = Sink::new();
        let eff = resolve_effective_opts(&dcx, &dedup_opts, &table).expect("dedup succeeds");
        assert_eq!(dcx.errors(), 0);
        assert_eq!(eff.chunks.len(), 2);
        assert_eq!(
            eff.chunk_roles
                .iter()
                .find(|(name, _)| name == "counter")
                .map(|(_, role)| *role),
            Some(EntryRole::Island)
        );
        dedup_opts
            .chunk_roles
            .push(("counter".to_owned(), EntryRole::Procedure));
        let dcx = Sink::new();
        let eff = resolve_effective_opts(&dcx, &dedup_opts, &table).expect("override succeeds");
        assert_eq!(dcx.errors(), 0);
        assert_eq!(
            eff.chunk_roles
                .iter()
                .find(|(name, _)| name == "counter")
                .map(|(_, role)| *role),
            Some(EntryRole::Procedure)
        );

        // 5. Explicit `js-chunk=` pinning the same name to a different entry errors.
        let mut conflict_opts = esm_opts.clone();
        conflict_opts
            .chunks
            .push(("counter".to_owned(), "run_worker".to_owned()));
        let dcx = Sink::new();
        assert!(resolve_effective_opts(&dcx, &conflict_opts, &table).is_none());
        assert_eq!(dcx.errors(), 1);

        // 6. Discovered chunk name colliding with `shared_chunk` errors.
        let mut shared_clash_opts = esm_opts.clone();
        shared_clash_opts.shared_chunk = "counter".to_owned();
        let dcx = Sink::new();
        assert!(resolve_effective_opts(&dcx, &shared_clash_opts, &table).is_none());
        assert_eq!(dcx.errors(), 1);

        // 7. Two different exported items claiming the same discovered chunk name with conflicting
        //    roles errors.
        let mut dup_table = table.clone();
        dup_table
            .get_mut(&JsName::new("run_worker".to_owned()))
            .unwrap()
            .linkage = Linkage::exported("run_worker".to_owned())
            .with_chunk("counter".to_owned(), EntryRole::Worker);
        let dcx = Sink::new();
        assert!(resolve_effective_opts(&dcx, &esm_opts, &dup_table).is_none());
        assert_eq!(dcx.errors(), 1);

        // 8. Two different exported items claiming the same discovered chunk name with the SAME
        //    role group cleanly into one chunk, and `ChunkExt::Mjs` emits `.mjs` + `.d.mts`.
        let mut multi_table = table.clone();
        multi_table
            .get_mut(&JsName::new("run_worker".to_owned()))
            .unwrap()
            .linkage = Linkage::exported("run_worker".to_owned())
            .with_chunk("counter".to_owned(), EntryRole::Island);
        let mjs_opts = Opts {
            modules: Modules::Esm,
            runtime: RuntimeMode::None,
            dts: true,
            discover_chunks: DiscoverChunks::Auto,
            chunk_ext: crate::opts::ChunkExt::Mjs,
            ..Opts::default()
        };
        let dcx = Sink::new();
        let eff = resolve_effective_opts(&dcx, &mjs_opts, &multi_table).expect("multi-root chunk");
        assert_eq!(dcx.errors(), 0);
        assert_eq!(eff.chunks.len(), 2);
        let mjs_dir = dir.join("mjs");
        fs::create_dir_all(&mjs_dir).unwrap();
        let mut mjs_deployment = ArtifactManifest {
            schema: ARTIFACT_SCHEMA,
            object_format: FORMAT_VERSION,
            jir_schema: crate::jir::JIR_SCHEMA,
            semantic_policy: "faithful".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries: BTreeMap::new(),
            artifacts: BTreeMap::new(),
        };
        write_chunks(
            &dcx,
            &eff,
            &BTreeMap::new(),
            &multi_table,
            &mjs_dir.join("app.mjs"),
            &mut mjs_deployment,
            false,
        );
        assert_eq!(dcx.errors(), 0);
        assert!(mjs_dir.join("counter.mjs").exists());
        assert!(mjs_dir.join("counter.d.mts").exists());
        assert_eq!(mjs_deployment.entries["counter"].program, "counter.mjs");
        assert_eq!(mjs_deployment.entries["counter"].roots.len(), 2);
        assert_eq!(
            mjs_deployment.artifacts["counter.mjs"]
                .declarations
                .as_deref(),
            Some("counter.d.mts")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn minifies_unminified_allocator_shims_at_link_time() {
        let make_alloc = |name: &str, js: &str, debug_path: &str| {
            let mut item = duplicate(name, js, None, None);
            item.kind = ItemKind::Alloc;
            item.linkage = Linkage::fixed(name.to_owned());
            item.debug_path = debug_path.to_owned();
            item
        };
        let alloc_fn = make_alloc(
            "__rg_alloc",
            "// `alloc` allocator shim\nfunction __rg_alloc(layout$size, layout$align) {\n  return __rt.alloc(layout$size, layout$align);\n}\n",
            "`alloc` allocator shim",
        );
        let dealloc_fn = make_alloc(
            "__rg_dealloc",
            "// `dealloc` allocator shim\nfunction __rg_dealloc(ptr, layout$size, layout$align) {\n  __rt.dealloc(ptr, layout$size, layout$align);\n}\n",
            "`dealloc` allocator shim",
        );
        let marker_fn = make_alloc(
            "__rust_no_alloc_shim_is_unstable_v2",
            "// `__rust_no_alloc_shim_is_unstable_v2` allocator shim\nfunction __rust_no_alloc_shim_is_unstable_v2() {\n}\n",
            "`__rust_no_alloc_shim_is_unstable_v2` allocator shim",
        );

        let unit = |items| Unit {
            label: "program".to_owned(),
            path: None,
            items,
            exports: BTreeSet::new(),
            entry: None,
        };
        let items = vec![&alloc_fn, &dealloc_fn, &marker_fn];

        // Off: allocator shims keep their readable object text verbatim.
        let dcx = Sink::new();
        let off_opts = Opts {
            runtime: RuntimeMode::None,
            minify: crate::opts::MinifyMode::Off,
            ..Opts::default()
        };
        let off = print_units_with_opts(
            &dcx,
            &off_opts,
            &BTreeMap::new(),
            &[unit(items.clone())],
            false,
        );
        assert_eq!(dcx.errors(), 0);
        assert!(off[0]
            .text
            .contains("function __rg_alloc(layout$size, layout$align) {"));

        // Locals / All: allocator shims are compacted and have their parameters shortened.
        for minify in [
            crate::opts::MinifyMode::Locals,
            crate::opts::MinifyMode::All,
        ] {
            let dcx = Sink::new();
            let opts = Opts {
                runtime: RuntimeMode::None,
                minify,
                comments: false,
                ..Opts::default()
            };
            let printed =
                print_units_with_opts(&dcx, &opts, &BTreeMap::new(), &[unit(items.clone())], false);
            assert_eq!(dcx.errors(), 0);
            let text = &printed[0].text;
            assert!(
                text.contains("function __rg_alloc(a,b){return __rt.alloc(a,b)}\n"),
                "{text}"
            );
            assert!(
                text.contains("function __rg_dealloc(a,b,c){__rt.dealloc(a,b,c)}\n"),
                "{text}"
            );
            assert!(
                text.contains("function __rust_no_alloc_shim_is_unstable_v2(){}\n"),
                "{text}"
            );
            assert!(!text.contains("// `alloc` allocator shim"), "{text}");
        }
    }

    #[test]
    fn paths_without_file_name_report_diagnostics_instead_of_panicking() {
        let mut entry = duplicate(
            "entry",
            "function entry() { return 1; }\n",
            Some(1),
            Some(1),
        );
        entry.linkage = Linkage::exported("entry".to_owned());

        let dcx = Sink::new();
        let unit = Unit {
            label: "program".to_owned(),
            path: Some(PathBuf::from("..")),
            items: vec![&entry],
            exports: BTreeSet::new(),
            entry: None,
        };
        let opts = Opts {
            modules: Modules::Esm,
            runtime: RuntimeMode::None,
            source_map: true,
            dts: true,
            ..Opts::default()
        };
        let printed = print_units_with_opts(&dcx, &opts, &BTreeMap::new(), &[unit], false);
        assert_eq!(printed.len(), 1);
        assert!(dcx.errors() > 0, "invalid output path must emit diagnostic");
    }

    #[test]
    fn rlib_crate_name_parses_hashed_and_unhashed_archives() {
        assert_eq!(
            rlib_crate_name(Path::new("/tmp/deps/libmy_ui-a1b2c3d4e5.rlib")).as_deref(),
            Some("my_ui")
        );
        assert_eq!(
            rlib_crate_name(Path::new("libfoo_bar-0123abcd.rlib")).as_deref(),
            Some("foo_bar")
        );
        assert_eq!(
            rlib_crate_name(Path::new("libfoo-bar-0123456789abcdef.rlib")).as_deref(),
            Some("foo_bar")
        );
        assert_eq!(
            rlib_crate_name(Path::new("libfoo_bar.rlib")).as_deref(),
            Some("foo_bar")
        );
        assert_eq!(
            rlib_crate_name(Path::new("foo_bar.rlib")).as_deref(),
            Some("foo_bar")
        );
        assert_eq!(
            rlib_crate_name(Path::new("foo-bar.rlib")).as_deref(),
            Some("foo_bar")
        );
        assert_eq!(
            rlib_crate_name(Path::new("libmy-crate.rlib")).as_deref(),
            Some("my_crate")
        );
        assert_eq!(
            rlib_crate_name(Path::new("liblib-0123abcd.rlib")).as_deref(),
            Some("lib")
        );
        assert_eq!(rlib_crate_name(Path::new("lib.rlib")), None);
    }

    fn make_ar_archive(member_name: &str, data: &[u8]) -> Vec<u8> {
        let mut out = b"!<arch>\n".to_vec();
        let header = format!(
            "{member_name:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            "0",
            "0",
            "0",
            "100644",
            data.len(),
        );
        assert_eq!(header.len(), 60);
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        if data.len() % 2 == 1 {
            out.push(b'\n');
        }
        out
    }

    fn make_test_rlib_bytes(crate_name: &str, items: &[crate::item::JsItem]) -> Vec<u8> {
        let obj = crate::item::write_object(
            "",
            items,
            false,
            crate_name,
            &crate::item::ObjectIdentity::default(),
            crate::jir::Interns::new(),
            &BTreeMap::new(),
        );
        make_ar_archive(&format!("{crate_name}.rcgu.o"), &obj)
    }

    #[test]
    fn reexport_crates_preserves_dependency_exports_and_chunks_while_demoting_others() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "jsc-link-reexport-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let make_fn_item = |name: &str, ret: f64, linkage: Linkage, with_dts: bool| {
            let mut item = crate::jsast::js_item_from_stmt(
                JsName::new(name.to_owned()),
                ItemKind::Fn,
                &crate::jsast::function(
                    name,
                    Vec::new(),
                    vec![crate::jsast::ret(crate::jsast::num(ret))],
                ),
                Vec::new(),
                linkage,
                name.to_owned(),
            );
            if with_dts {
                item = item.with_dts(Some(mires_jsast::dts::Dts {
                    params: Vec::new(),
                    ret: "number".to_owned(),
                    types: BTreeMap::new(),
                    rust: format!("pub fn {name}() -> i32"),
                    throws: None,
                    docs: Vec::new(),
                }));
            }
            item
        };

        let ui_rlib = dir.join("libmy_ui-a1b2c3d4e5.rlib");
        let ui_items = vec![
            make_fn_item(
                "render_button",
                1.0,
                Linkage::exported("render_button".to_owned()),
                true,
            ),
            make_fn_item(
                "mount_panel",
                2.0,
                Linkage::exported("mount_panel".to_owned())
                    .with_chunk("panel".to_owned(), EntryRole::Island),
                true,
            ),
            make_fn_item("ui_internal", 3.0, Linkage::internal(), false),
        ];
        fs::write(&ui_rlib, make_test_rlib_bytes("my_ui", &ui_items)).expect("write ui rlib");

        let other_rlib = dir.join("libother_dep-0123abcd.rlib");
        let other_items = vec![make_fn_item(
            "secret_export",
            99.0,
            Linkage::exported("secret_export".to_owned()),
            true,
        )];
        fs::write(&other_rlib, make_test_rlib_bytes("other_dep", &other_items))
            .expect("write other rlib");

        let core_rlib = dir.join("libcore-deadbeef.rlib");
        let core_items = vec![make_fn_item(
            "core_export",
            7.0,
            Linkage::exported("core_export".to_owned()),
            true,
        )];
        fs::write(&core_rlib, make_test_rlib_bytes("core", &core_items)).expect("write core rlib");

        // 1. With `reexport_crates: ["my_ui"]`, `my_ui`'s exports AND chunk metadata survive,
        //    while `other_dep` and `core` stay demoted.
        let out_js = dir.join("app.mjs");
        let manifest = Manifest {
            version: crate::manifest::MANIFEST_VERSION,
            crate_name: "app".to_owned(),
            crate_type: "cdylib".to_owned(),
            objects: Vec::new(),
            rlibs: vec![ui_rlib, other_rlib.clone(), core_rlib.clone()],
            sources: Vec::new(),
            mode: Mode::Program {
                output: Some(out_js.clone()),
            },
            opts: Opts {
                modules: Modules::Esm,
                runtime: RuntimeMode::None,
                discover_chunks: DiscoverChunks::Auto,
                chunk_ext: crate::opts::ChunkExt::Mjs,
                reexport_crates: vec!["my_ui".to_owned()],
                ..Opts::default()
            },
        };
        assert_eq!(run(&manifest), 0);
        let program = fs::read_to_string(&out_js).expect("read linked program");
        assert!(program.contains("render_button"), "{program}");
        assert!(program.contains("mount_panel"), "{program}");
        assert!(!program.contains("secret_export"), "{program}");
        assert!(!program.contains("core_export"), "{program}");
        assert!(
            dir.join("panel.mjs").exists(),
            "preserved chunk metadata on re-exported rlib item must emit panel.mjs"
        );

        // 2. Unit test `process_rlib_linkage` demoted-js-export tracking: skips `core`, records
        //    `other_dep`, and preserves `my_ui` when listed.
        let mut demoted = BTreeSet::new();
        let mut opts_none = Opts::default();
        let mut other_link_items = crate::item::read_object(&crate::item::write_object(
            "",
            &other_items,
            false,
            "other_dep",
            &crate::item::ObjectIdentity::default(),
            crate::jir::Interns::new(),
            &BTreeMap::new(),
        ))
        .unwrap()
        .unwrap()
        .items;
        let mut core_link_items = crate::item::read_object(&crate::item::write_object(
            "",
            &core_items,
            false,
            "core",
            &crate::item::ObjectIdentity::default(),
            crate::jir::Interns::new(),
            &BTreeMap::new(),
        ))
        .unwrap()
        .unwrap()
        .items;
        process_rlib_linkage(
            &other_rlib,
            &mut other_link_items,
            &opts_none,
            None,
            &mut demoted,
        );
        process_rlib_linkage(
            &core_rlib,
            &mut core_link_items,
            &opts_none,
            None,
            &mut demoted,
        );
        assert!(!other_link_items[0].linkage.exported);
        assert!(!core_link_items[0].linkage.exported);
        assert_eq!(demoted, BTreeSet::from(["other_dep".to_owned()]));

        opts_none.reexport_crates.push("other_dep".to_owned());
        let mut other_reexp = crate::item::read_object(&crate::item::write_object(
            "",
            &other_items,
            false,
            "other_dep",
            &crate::item::ObjectIdentity::default(),
            crate::jir::Interns::new(),
            &BTreeMap::new(),
        ))
        .unwrap()
        .unwrap()
        .items;
        let mut demoted2 = BTreeSet::new();
        process_rlib_linkage(
            &other_rlib,
            &mut other_reexp,
            &opts_none,
            None,
            &mut demoted2,
        );
        assert!(other_reexp[0].linkage.exported);
        assert!(other_reexp[0].linkage.root);
        assert!(demoted2.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_reports_link_error_for_unresolved_wasm_bindgen_symbol() {
        let mut entry = duplicate(
            "entry",
            "function entry() { return __wbindgen_throw(0, 0); }\n",
            Some(1),
            Some(1),
        );
        entry.linkage = Linkage::exported("entry".to_owned());
        entry
            .refs
            .insert(JsName::new("__wbindgen_throw".to_owned()));

        let dcx = Sink::new();
        let opts = Opts {
            modules: Modules::Esm,
            runtime: RuntimeMode::None,
            ..Opts::default()
        };
        let text = resolve(
            &dcx,
            &opts,
            &BTreeMap::new(),
            vec![entry],
            "program",
            None,
            None,
        );
        assert_eq!(dcx.errors(), 1);
        assert!(
            !text.contains("function __wbindgen_throw("),
            "must not emit silent runtime stub for wasm-bindgen symbol:\n{text}"
        );
    }
}
