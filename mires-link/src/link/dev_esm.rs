//! Per-partition ES module emission for incremental `dev` builds.
//!
//! Splits output for `<dir>/<stem>.mjs` into `<dir>/<stem>.parts/`:
//! - `runtime.mjs`: canonical full ESM runtime (or external runtime re-export), written only when
//!   its content hash changes.
//! - `globals.mjs`: all non-`Fn` items (`Import`, `Static`, `Vtable`, `Const`, `Alloc`, static
//!   cycles, stubs, plus any `Fn` that is non-hoisted or directly reassigns a top-level static
//!   binding) in topological `layout` order, preventing cross-module TDZ and read-only ESM binding
//!   mutation errors.
//! - `p_<crate>_<bucket>.mjs`: hoisted `ItemKind::Fn` declarations partitioned by edit-stable
//!   [`super::partition::PartitionId`], wired via hoisted ES module imports/exports and
//!   write-if-changed content hash headers (`// mires-dev-hash:<32-hex>\n`).
//! - `<dir>/<stem>.mjs` (returned as `entry_js`): thin entry barrel importing public exports,
//!   synthesizing `#[js_export] impl` ES6 classes, and emitting `export { ... }` / `test_main`.
//!
//! Whole-program item renaming is intentionally omitted so symbol spellings stay edit-stable
//! across incremental rebuilds.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use mires_object::ident::write_js_string;
use mires_object::jir::hash::{Hash128, Hasher128};

use crate::diag::Sink;
use crate::fast_hash::{LookupMap, LookupSet};
use crate::item::{prologue, ItemKind, ItemMap, JsName, MapSegment};
use crate::jslex::{self, Token, TokenKind};
use crate::opts::{MinifyMode, Opts, RuntimeMode};
use crate::runtime_emit::{BoxSymMode, RuntimeBundleOptions};

use super::classes::{synthesize_classes, ExportWireName};
use super::emit::{
    emit_wasm_bindgen_error, export_name_of, is_wasm_bindgen_symbol, EmittedItem, Unit, UnitDest,
};
#[cfg(test)]
use super::partition::PartitionId;
use super::{FinalizedStep, SHIM_NAMESPACE};

const HASH_HEADER_PREFIX: &str = "// mires-dev-hash:";
/// `// mires-dev-hash:` (18) + 32 hex chars + `\n` (1) = 51 bytes.
const HASH_HEADER_LEN: usize = HASH_HEADER_PREFIX.len() + 32 + 1;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct DevEsmStats {
    pub(super) total_partitions: usize,
    pub(super) written_partitions: usize,
    pub(super) unchanged_partitions: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct DevEsmOutput {
    pub(super) entry_js: String,
    pub(super) stats: DevEsmStats,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
enum ModuleOwner {
    Globals,
    Partition(usize),
}

struct SourceItem<'a> {
    item: &'a EmittedItem,
    force_globals: bool,
}

struct RelImportSpan {
    start: usize,
    end: usize,
    replacement: String,
}

struct ItemScan<'a> {
    uses_rt: bool,
    referenced_items: Vec<&'a str>,
    partition_bucket: Option<u32>,
    already_exports_self: bool,
    unknown_rt_members: BTreeSet<String>,
    rel_dyn_imports: Vec<RelImportSpan>,
}

enum PreparedItem<'a> {
    Borrowed(&'a EmittedItem),
    Rewritten(Box<EmittedItem>),
}

impl<'a> PreparedItem<'a> {
    fn as_ref(&self) -> &EmittedItem {
        match self {
            Self::Borrowed(item) => item,
            Self::Rewritten(item) => item.as_ref(),
        }
    }
}

struct CrossModuleGraph<'a> {
    globals_uses_rt: bool,
    globals_imports: Vec<(ModuleOwner, Vec<&'a str>)>,
    globals_exports: Vec<&'a str>,
    part_uses_rt: Vec<bool>,
    part_imports: Vec<Vec<(ModuleOwner, Vec<&'a str>)>>,
    part_exports: Vec<Vec<&'a str>>,
}

struct ModuleWriteJob<'a> {
    file_name: &'a str,
    uses_rt: bool,
    imports: Vec<(ModuleOwner, Vec<&'a str>)>,
    item_indices: &'a [usize],
    exports: Vec<&'a str>,
    is_partition: bool,
}

struct PartsDirSnapshot {
    existing: LookupMap<String, bool>,
    managed_names: Vec<String>,
}

/// Lazy per-source-file hash & JSON-escaped content cache shared across all partition jobs so
/// each referenced Rust source file is hashed at most once and JSON-escaped at most once even
/// when 150+ partition `.map` files reference the same stdlib/crate source.
struct SourceCacheEntry<'a> {
    text: &'a str,
    hash: OnceLock<Hash128>,
    escaped_json: OnceLock<Vec<u8>>,
}

impl<'a> SourceCacheEntry<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            text,
            hash: OnceLock::new(),
            escaped_json: OnceLock::new(),
        }
    }

    #[inline]
    fn hash(&self) -> Hash128 {
        *self.hash.get_or_init(|| Hash128::of(self.text.as_bytes()))
    }

    #[inline]
    fn escaped_json(&self) -> &[u8] {
        self.escaped_json
            .get_or_init(|| crate::sourcemap::escape_json_string_bytes(self.text))
            .as_slice()
    }
}

struct ModuleWriteCtx<'a> {
    parts_dir: &'a Path,
    partition_list: &'a [(String, Vec<usize>)],
    source_items: &'a [SourceItem<'a>],
    scans: &'a [ItemScan<'a>],
    sources: &'a BTreeMap<String, String>,
    source_cache: &'a LookupMap<&'a str, SourceCacheEntry<'a>>,
    existing: Option<&'a LookupMap<String, bool>>,
    dev_esm_written: Option<&'a crate::daemon::DevEsmWrittenCache>,
    source_map: bool,
}

enum ModuleWriteOutcome {
    Written,
    Unchanged,
    Failed(String),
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

/// Inputs for emitting a partitioned dev-ESM program in [`emit_dev_esm`].
pub(super) struct DevEsmEmitInput<'a> {
    pub(super) dcx: &'a Sink,
    pub(super) opts: &'a Opts,
    pub(super) sources: &'a BTreeMap<String, String>,
    pub(super) table: &'a BTreeMap<JsName, EmittedItem>,
    pub(super) reachable: &'a [JsName],
    pub(super) stubs: &'a [EmittedItem],
    pub(super) layout: &'a [FinalizedStep],
    pub(super) out_path: &'a Path,
    pub(super) test_main: Option<&'a str>,
    pub(super) use_client: bool,
    pub(super) caches: Option<&'a crate::daemon::LinkCaches>,
}

pub(super) fn emit_dev_esm(input: DevEsmEmitInput<'_>) -> DevEsmOutput {
    let DevEsmEmitInput {
        dcx,
        opts,
        sources,
        table,
        reachable,
        stubs,
        layout,
        out_path,
        test_main,
        use_client,
        caches,
    } = input;
    let dev_esm_written = caches.map(|c| &c.dev_esm_written);
    let out_dir = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = out_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("program");
    let parts_dir_name = format!("{stem}.parts");
    let parts_dir = out_dir.join(&parts_dir_name);

    let (source_items, fallback_shim_spec) = collect_source_items(table, reachable, stubs, layout);

    let scans: Vec<ItemScan<'_>> = {
        let _prof = crate::profile::scope("link.dev_esm.scan");
        scan_source_items(&source_items)
    };

    let mut unknown_rt_members = BTreeSet::new();
    for scan in &scans {
        unknown_rt_members.extend(scan.unknown_rt_members.iter().cloned());
    }
    report_unknown_rt_members(dcx, opts, &unknown_rt_members);

    let (globals_indices, partition_list, owner_of, mut graph) = {
        let _prof = crate::profile::scope("link.dev_esm.graph");
        let (globals_indices, partition_list) = partition_source_items(&source_items, &scans);
        let owner_of = build_owner_map(&source_items, &globals_indices, &partition_list);
        let runtime_enabled = opts.runtime_mode() != RuntimeMode::None;
        let graph = build_cross_module_graph(
            &scans,
            &globals_indices,
            &partition_list,
            &owner_of,
            runtime_enabled,
        );
        (globals_indices, partition_list, owner_of, graph)
    };

    let has_globals = !globals_indices.is_empty();
    let entry = build_entry_barrel(
        EntryBarrelSpec {
            dcx,
            opts,
            stem,
            parts_dir_name: &parts_dir_name,
            source_items: &source_items,
            owner_of: &owner_of,
            partition_list: &partition_list,
            has_globals,
            test_main,
            use_client,
        },
        &mut graph,
    );

    finalize_module_exports(&source_items, &scans, &mut graph);

    if let Err(err) = fs::create_dir_all(&parts_dir) {
        dcx.err(format!("error creating `{}`: {err}", parts_dir.display()));
        return DevEsmOutput {
            entry_js: entry.js,
            stats: DevEsmStats {
                total_partitions: partition_list.len(),
                written_partitions: 0,
                unchanged_partitions: 0,
            },
        };
    }

    let snapshot = snapshot_parts_dir(&parts_dir);
    let existing = snapshot.as_ref().ok().map(|snap| &snap.existing);

    let runtime_enabled = opts.runtime_mode() != RuntimeMode::None;
    let any_uses_rt = runtime_enabled
        && (graph.globals_uses_rt || entry.uses_rt || graph.part_uses_rt.iter().any(|&u| u));
    if any_uses_rt {
        write_runtime_module(
            dcx,
            opts,
            &parts_dir,
            fallback_shim_spec,
            existing,
            dev_esm_written,
        );
    }

    let (written_partitions, unchanged_partitions) = {
        let _prof = crate::profile::scope("link.dev_esm.write");
        let jobs = build_module_write_jobs(&globals_indices, &partition_list, graph);
        let source_map = opts.source_map();
        let source_cache = if source_map {
            build_lazy_source_cache(sources)
        } else {
            LookupMap::new()
        };
        let ctx = ModuleWriteCtx {
            parts_dir: &parts_dir,
            partition_list: &partition_list,
            source_items: &source_items,
            scans: &scans,
            sources,
            source_cache: &source_cache,
            existing,
            dev_esm_written,
            source_map,
        };
        // LPT dispatch: start heaviest modules (such as `globals.mjs` and large partitions) first
        // so work-stealing never hits a tail straggler, then restore original job order for
        // deterministic diagnostic ordering.
        let outcomes: Vec<ModuleWriteOutcome> = if jobs.len() > 1 && crate::par::num_threads() > 1 {
            let mut order: Vec<(usize, usize)> = jobs
                .iter()
                .enumerate()
                .map(|(job_idx, job)| {
                    let weight: usize = job
                        .item_indices
                        .iter()
                        .map(|&idx| {
                            let item = source_items[idx].item;
                            item.js.len()
                                + if source_map {
                                    item.map.segments.len() * 16
                                } else {
                                    0
                                }
                        })
                        .sum();
                    (job_idx, weight)
                })
                .collect();
            order.sort_by_key(|&(_, weight)| std::cmp::Reverse(weight));
            let par_results = crate::par::map(&order, |&(job_idx, _)| {
                (job_idx, write_module_job(&jobs[job_idx], &ctx))
            });
            let mut ordered: Vec<Option<ModuleWriteOutcome>> =
                (0..jobs.len()).map(|_| None).collect();
            for (job_idx, outcome) in par_results {
                ordered[job_idx] = Some(outcome);
            }
            ordered
                .into_iter()
                .map(|slot| slot.expect("invariant: every dev_esm write job completed"))
                .collect()
        } else {
            jobs.iter().map(|job| write_module_job(job, &ctx)).collect()
        };

        let mut written_partitions = 0usize;
        let mut unchanged_partitions = 0usize;
        for (job, outcome) in jobs.iter().zip(outcomes) {
            match outcome {
                ModuleWriteOutcome::Written => {
                    if job.is_partition {
                        written_partitions += 1;
                    }
                }
                ModuleWriteOutcome::Unchanged => {
                    if job.is_partition {
                        unchanged_partitions += 1;
                    }
                }
                ModuleWriteOutcome::Failed(err) => dcx.err(err),
            }
        }
        (written_partitions, unchanged_partitions)
    };

    cleanup_stale_part_files(
        dcx,
        &parts_dir,
        snapshot,
        opts,
        any_uses_rt,
        has_globals,
        &partition_list,
        dev_esm_written,
    );
    write_dts_if_enabled(dcx, opts, out_path, stem, &source_items);

    DevEsmOutput {
        entry_js: entry.js,
        stats: DevEsmStats {
            total_partitions: partition_list.len(),
            written_partitions,
            unchanged_partitions,
        },
    }
}

fn scan_source_items<'a>(source_items: &[SourceItem<'a>]) -> Vec<ItemScan<'a>> {
    let mut initial_is_partition = Vec::with_capacity(source_items.len());
    let mut all_defined: LookupMap<&'a str, &'a str> = LookupMap::with_capacity(source_items.len());
    let mut globals_bindings: LookupSet<&'a str> = LookupSet::new();
    let mut mutable_globals_bindings: LookupSet<&'a str> = LookupSet::new();
    for src in source_items {
        let name = src.item.name.as_str();
        all_defined.insert(name, name);
        let is_hoisted = src.item.lex_facts.as_ref().map_or_else(
            || is_hoisted_function_decl(&src.item.js),
            |f| f.is_hoisted_fn_decl(),
        );
        let in_partition = !src.force_globals && src.item.kind == ItemKind::Fn && is_hoisted;
        initial_is_partition.push(in_partition);
        if !in_partition && src.item.kind != ItemKind::Import {
            globals_bindings.insert(name);
            if !is_const_decl_prefix(&src.item.js) {
                mutable_globals_bindings.insert(name);
            }
        }
    }

    let known_rt_helpers: LookupSet<&str> = crate::runtime_shim::shim()
        .members
        .keys()
        .map(String::as_str)
        .collect();

    let n = source_items.len();
    let workers = crate::par::num_threads();
    if workers <= 1 || n < 64 {
        return (0..n)
            .map(|idx| {
                scan_item(
                    source_items[idx].item,
                    initial_is_partition[idx],
                    &all_defined,
                    &globals_bindings,
                    &mutable_globals_bindings,
                    &known_rt_helpers,
                )
            })
            .collect();
    }

    let n_chunks = (workers * 8).clamp(1, n);
    let chunk_size = n.div_ceil(n_chunks).max(1);
    let ranges: Vec<std::ops::Range<usize>> = (0..n)
        .step_by(chunk_size)
        .map(|start| start..(start + chunk_size).min(n))
        .collect();
    let chunk_scans: Vec<Vec<ItemScan<'a>>> = crate::par::map(&ranges, |range| {
        let mut out = Vec::with_capacity(range.len());
        for idx in range.clone() {
            out.push(scan_item(
                source_items[idx].item,
                initial_is_partition[idx],
                &all_defined,
                &globals_bindings,
                &mutable_globals_bindings,
                &known_rt_helpers,
            ));
        }
        out
    });
    let mut scans = Vec::with_capacity(n);
    for chunk in chunk_scans {
        scans.extend(chunk);
    }
    scans
}

fn partition_source_items<'a>(
    source_items: &[SourceItem<'a>],
    scans: &[ItemScan<'a>],
) -> (Vec<usize>, Vec<(String, Vec<usize>)>) {
    let mut globals_indices: Vec<usize> = Vec::new();
    let mut partition_groups: BTreeMap<(&'a str, u32), Vec<usize>> = BTreeMap::new();
    for (idx, (src, scan)) in source_items.iter().zip(scans).enumerate() {
        if let Some(bucket) = scan.partition_bucket {
            partition_groups
                .entry((src.item.crate_name.as_str(), bucket))
                .or_default()
                .push(idx);
        } else {
            globals_indices.push(idx);
        }
    }
    let mut partition_list = assign_partition_list(partition_groups);
    crate::par::for_each_mut(&mut partition_list, |(_, indices)| {
        indices
            .sort_unstable_by(|&a, &b| source_items[a].item.name.cmp(&source_items[b].item.name));
    });
    (globals_indices, partition_list)
}

fn build_owner_map<'a>(
    source_items: &[SourceItem<'a>],
    globals_indices: &[usize],
    partition_list: &[(String, Vec<usize>)],
) -> LookupMap<&'a str, ModuleOwner> {
    let mut owner_of: LookupMap<&'a str, ModuleOwner> =
        LookupMap::with_capacity(source_items.len());
    for &idx in globals_indices {
        owner_of.insert(source_items[idx].item.name.as_str(), ModuleOwner::Globals);
    }
    for (p_idx, (_, indices)) in partition_list.iter().enumerate() {
        for &idx in indices {
            owner_of.insert(
                source_items[idx].item.name.as_str(),
                ModuleOwner::Partition(p_idx),
            );
        }
    }
    owner_of
}

fn group_sorted_edges<'a>(
    mut edges: Vec<(ModuleOwner, &'a str)>,
) -> Vec<(ModuleOwner, Vec<&'a str>)> {
    if edges.is_empty() {
        return Vec::new();
    }
    edges.sort_unstable();
    edges.dedup();
    let mut grouped: Vec<(ModuleOwner, Vec<&'a str>)> = Vec::new();
    for (owner, sym) in edges {
        if let Some((last_owner, syms)) = grouped.last_mut() {
            if *last_owner == owner {
                syms.push(sym);
                continue;
            }
        }
        grouped.push((owner, vec![sym]));
    }
    grouped
}

fn build_cross_module_graph<'a>(
    scans: &[ItemScan<'a>],
    globals_indices: &[usize],
    partition_list: &[(String, Vec<usize>)],
    owner_of: &LookupMap<&'a str, ModuleOwner>,
    runtime_enabled: bool,
) -> CrossModuleGraph<'a> {
    let globals_uses_rt = runtime_enabled && globals_indices.iter().any(|&idx| scans[idx].uses_rt);
    let mut globals_edges: Vec<(ModuleOwner, &'a str)> = Vec::new();
    for &idx in globals_indices {
        for &sym in &scans[idx].referenced_items {
            if let Some(&ModuleOwner::Partition(target_p)) = owner_of.get(sym) {
                globals_edges.push((ModuleOwner::Partition(target_p), sym));
            }
        }
    }
    let globals_imports = group_sorted_edges(globals_edges);

    type PartitionImportSummary<'b> = (bool, Vec<(ModuleOwner, Vec<&'b str>)>);

    let n_parts = partition_list.len();
    let workers = crate::par::num_threads();
    let part_results: Vec<PartitionImportSummary<'a>> = if workers <= 1 || n_parts < 16 {
        partition_list
            .iter()
            .enumerate()
            .map(|(p_idx, (_, indices))| {
                compute_partition_imports(p_idx, indices, scans, owner_of, runtime_enabled)
            })
            .collect()
    } else {
        let n_chunks = (workers * 8).clamp(1, n_parts);
        let chunk_size = n_parts.div_ceil(n_chunks).max(1);
        let ranges: Vec<std::ops::Range<usize>> = (0..n_parts)
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(n_parts))
            .collect();
        let chunk_out: Vec<Vec<PartitionImportSummary<'a>>> = crate::par::map(&ranges, |range| {
            let mut out = Vec::with_capacity(range.len());
            for p_idx in range.clone() {
                out.push(compute_partition_imports(
                    p_idx,
                    &partition_list[p_idx].1,
                    scans,
                    owner_of,
                    runtime_enabled,
                ));
            }
            out
        });
        let mut flat = Vec::with_capacity(n_parts);
        for chunk in chunk_out {
            flat.extend(chunk);
        }
        flat
    };

    let mut globals_exports: Vec<&'a str> = Vec::new();
    let mut part_exports: Vec<Vec<&'a str>> = (0..n_parts).map(|_| Vec::new()).collect();
    for (owner, syms) in &globals_imports {
        if let ModuleOwner::Partition(target_p) = *owner {
            part_exports[target_p].extend(syms.iter().copied());
        }
    }

    let mut part_uses_rt = Vec::with_capacity(n_parts);
    let mut part_imports = Vec::with_capacity(n_parts);
    for (uses_rt, imports) in part_results {
        for (owner, syms) in &imports {
            match *owner {
                ModuleOwner::Globals => globals_exports.extend(syms.iter().copied()),
                ModuleOwner::Partition(target_p) => {
                    part_exports[target_p].extend(syms.iter().copied());
                }
            }
        }
        part_uses_rt.push(uses_rt);
        part_imports.push(imports);
    }

    CrossModuleGraph {
        globals_uses_rt,
        globals_imports,
        globals_exports,
        part_uses_rt,
        part_imports,
        part_exports,
    }
}

fn compute_partition_imports<'a>(
    p_idx: usize,
    indices: &[usize],
    scans: &[ItemScan<'a>],
    owner_of: &LookupMap<&'a str, ModuleOwner>,
    runtime_enabled: bool,
) -> (bool, Vec<(ModuleOwner, Vec<&'a str>)>) {
    let uses_rt = runtime_enabled && indices.iter().any(|&idx| scans[idx].uses_rt);
    let mut edges: Vec<(ModuleOwner, &'a str)> = Vec::new();
    for &idx in indices {
        for &sym in &scans[idx].referenced_items {
            let Some(&target) = owner_of.get(sym) else {
                continue;
            };
            if target != ModuleOwner::Partition(p_idx) {
                edges.push((target, sym));
            }
        }
    }
    (uses_rt, group_sorted_edges(edges))
}

fn finalize_module_exports<'a>(
    source_items: &[SourceItem<'a>],
    scans: &[ItemScan<'a>],
    graph: &mut CrossModuleGraph<'a>,
) {
    let self_exported: LookupSet<&'a str> = source_items
        .iter()
        .enumerate()
        .filter(|(idx, _)| scans[*idx].already_exports_self)
        .map(|(_, src)| src.item.name.as_str())
        .collect();
    if !self_exported.is_empty() {
        graph
            .globals_exports
            .retain(|sym| !self_exported.contains(sym));
    }
    graph.globals_exports.sort_unstable();
    graph.globals_exports.dedup();

    crate::par::for_each_mut(&mut graph.part_exports, |exports| {
        if !self_exported.is_empty() {
            exports.retain(|sym| !self_exported.contains(sym));
        }
        exports.sort_unstable();
        exports.dedup();
    });
}

fn build_module_write_jobs<'a>(
    globals_indices: &'a [usize],
    partition_list: &'a [(String, Vec<usize>)],
    graph: CrossModuleGraph<'a>,
) -> Vec<ModuleWriteJob<'a>> {
    let has_globals = !globals_indices.is_empty();
    let mut jobs: Vec<ModuleWriteJob<'a>> =
        Vec::with_capacity(usize::from(has_globals) + partition_list.len());
    if has_globals {
        jobs.push(ModuleWriteJob {
            file_name: "globals.mjs",
            uses_rt: graph.globals_uses_rt,
            imports: graph.globals_imports,
            item_indices: globals_indices,
            exports: graph.globals_exports,
            is_partition: false,
        });
    }

    for (((file_name, indices), uses_rt), (imports, exports)) in partition_list
        .iter()
        .zip(graph.part_uses_rt)
        .zip(graph.part_imports.into_iter().zip(graph.part_exports))
    {
        jobs.push(ModuleWriteJob {
            file_name: file_name.as_str(),
            uses_rt,
            imports,
            item_indices: indices.as_slice(),
            exports,
            is_partition: true,
        });
    }
    jobs
}

fn snapshot_parts_dir(parts_dir: &Path) -> std::io::Result<PartsDirSnapshot> {
    let entries = fs::read_dir(parts_dir)?;
    let mut existing: LookupMap<String, bool> = LookupMap::new();
    let mut managed_names: Vec<String> = Vec::new();
    for entry in entries {
        let Ok(entry) = entry else { continue };
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        let is_file = match entry.file_type() {
            Ok(ft) if ft.is_file() => true,
            Ok(ft) if ft.is_symlink() => entry.path().is_file(),
            _ => false,
        };
        if name.ends_with(".mjs") || name.ends_with(".mjs.map") {
            managed_names.push(name.clone());
        }
        existing.insert(name, is_file);
    }
    Ok(PartsDirSnapshot {
        existing,
        managed_names,
    })
}

fn collect_source_items<'a>(
    table: &'a BTreeMap<JsName, EmittedItem>,
    reachable: &[JsName],
    stubs: &'a [EmittedItem],
    layout: &'a [FinalizedStep],
) -> (Vec<SourceItem<'a>>, Option<&'a str>) {
    let cap = layout.len().max(reachable.len()) + stubs.len();
    let mut out = Vec::with_capacity(cap);
    let mut fallback_shim_spec: Option<&'a str> = None;
    let mut seen: LookupSet<&'a str> = LookupSet::with_capacity(cap);

    let mut push_item = |item: &'a EmittedItem, force_globals: bool| {
        if item.kind == ItemKind::Import && item.name.as_str() == SHIM_NAMESPACE {
            if !item.debug_path.is_empty() {
                fallback_shim_spec = Some(item.debug_path.as_str());
            }
            return;
        }
        if seen.insert(item.name.as_str()) {
            out.push(SourceItem {
                item,
                force_globals,
            });
        }
    };

    if !layout.is_empty() {
        for step in layout {
            match step {
                FinalizedStep::Item(name) => {
                    if let Some(item) = table.get(name) {
                        push_item(item, false);
                    }
                }
                FinalizedStep::Cycle(items) => {
                    for item in items {
                        push_item(item, true);
                    }
                }
            }
        }
    } else {
        for name in reachable {
            if let Some(item) = table.get(name) {
                push_item(item, false);
            }
        }
    }

    for stub in stubs {
        push_item(stub, true);
    }

    (out, fallback_shim_spec)
}

fn skip_leading_ws_and_line_comments(mut js: &str) -> &str {
    loop {
        js = js.trim_start();
        if let Some(rest) = js.strip_prefix("//") {
            js = match rest.find('\n') {
                Some(nl) => &rest[nl + 1..],
                None => "",
            };
            continue;
        }
        return js;
    }
}

fn is_const_decl_prefix(js: &str) -> bool {
    let head = skip_leading_ws_and_line_comments(js);
    head.starts_with("const ") || head.starts_with("export const ")
}

pub(crate) fn is_hoisted_function_decl(js: &str) -> bool {
    let head = skip_leading_ws_and_line_comments(js);
    if head.starts_with("function ") || head.starts_with("function(") {
        return true;
    }
    let mut tokens = jslex::Lexer::new(head).filter(|tok| !tok.is_trivia());
    let Some(first) = tokens.next() else {
        return false;
    };
    if first.kind != TokenKind::Ident {
        return false;
    }
    let first_text = first.text(head);
    if first_text == "function" {
        return true;
    }
    let Some(second) = tokens.next() else {
        return false;
    };
    if second.kind != TokenKind::Ident {
        return false;
    }
    let second_text = second.text(head);
    if (first_text == "async" || first_text == "export") && second_text == "function" {
        return true;
    }
    if first_text == "export" && second_text == "async" {
        return tokens
            .next()
            .is_some_and(|tok| tok.kind == TokenKind::Ident && tok.text(head) == "function");
    }
    false
}

pub(crate) fn check_already_exports_self(js: &str, item_name: &str) -> bool {
    let head = skip_leading_ws_and_line_comments(js);
    if !head.starts_with("export") {
        return false;
    }
    let mut tokens = jslex::Lexer::new(head).filter(|tok| !tok.is_trivia());
    let Some(t0) = tokens.next() else {
        return false;
    };
    if t0.kind != TokenKind::Ident || t0.text(head) != "export" {
        return false;
    }
    let Some(t1) = tokens.next() else {
        return false;
    };
    if t1.kind != TokenKind::Ident {
        return false;
    }
    let name_tok = match t1.text(head) {
        "function" | "const" | "let" | "var" | "class" => tokens.next(),
        "async" => {
            let Some(t2) = tokens.next() else {
                return false;
            };
            if t2.kind != TokenKind::Ident || t2.text(head) != "function" {
                return false;
            }
            tokens.next()
        }
        _ => return false,
    };
    name_tok.is_some_and(|tok| tok.kind == TokenKind::Ident && tok.text(head) == item_name)
}

fn all_rt_members_known_fast(js: &str, known_rt_helpers: &LookupSet<&str>) -> bool {
    let bytes = js.as_bytes();
    for (idx, _) in js.match_indices("__rt.") {
        if idx > 0 {
            let prev = bytes[idx - 1];
            if prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'$' {
                continue;
            }
        }
        let start = idx + 5;
        let mut end = start;
        while end < bytes.len()
            && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_' || bytes[end] == b'$')
        {
            end += 1;
        }
        if end == start {
            continue;
        }
        if !known_rt_helpers.contains(&js[start..end]) {
            return false;
        }
    }
    true
}

/// Fast zero-false-negative pre-check for relative dynamic imports (`import("./...")`,
/// `import("../...")`, `import(".")`, `import("..")`, single- or double-quoted) so identifiers
/// like `parse_import` do not force verified JIR items through full `jslex` tokenization.
pub(crate) fn has_rel_dyn_import_candidate(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut search = 0usize;
    while let Some(rel) = text[search..].find("import") {
        let start = search + rel;
        let after_import = start + 6;
        if start > 0 {
            let prev = bytes[start - 1];
            if prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'$' {
                search = after_import;
                continue;
            }
        }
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
                    Some(b'"' | b'\'') if bytes.get(i + 1) == Some(&b'.') => return true,
                    _ => {}
                }
            }
            _ => {}
        }
        search = after_import;
    }
    false
}

pub(crate) fn is_mutation_punct(punct: &str) -> bool {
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

fn scan_item<'a>(
    item: &'a EmittedItem,
    check_global_mutations: bool,
    all_defined: &LookupMap<&'a str, &'a str>,
    globals_bindings: &LookupSet<&'a str>,
    mutable_globals_bindings: &LookupSet<&'a str>,
    known_rt_helpers: &LookupSet<&str>,
) -> ItemScan<'a> {
    let item_name = item.name.as_str();
    let mut uses_rt = item.refs.contains(SHIM_NAMESPACE);
    let mut referenced_items: Vec<&'a str> = Vec::with_capacity(item.refs.len());
    for referenced in &item.refs {
        let name = referenced.as_str();
        if name != item_name {
            if let Some(&defined) = all_defined.get(name) {
                referenced_items.push(defined);
            }
        }
    }

    if item.kind == ItemKind::Import {
        return ItemScan {
            uses_rt,
            referenced_items,
            partition_bucket: None,
            already_exports_self: false,
            unknown_rt_members: BTreeSet::new(),
            rel_dyn_imports: Vec::new(),
        };
    }

    // Reuse precomputed lexical facts carried from lowering / `PartitionCache` so unchanged
    // JIR-lowered functions skip all JS re-lexing and substring scans while preserving exact
    // global-mutation, `__rt`, and export detection.
    if item.kind == ItemKind::Fn && item.has_jir_summary {
        if let Some(facts) = item.lex_facts.as_ref() {
            if !facts.has_rel_dyn_imports() {
                let mutates_global_binding = check_global_mutations
                    && facts
                        .mutated_refs
                        .iter()
                        .any(|sym| globals_bindings.contains(sym.as_str()));
                let uses_rt = uses_rt || facts.uses_rt();
                let unknown_rt_members: BTreeSet<String> =
                    facts.unknown_rt_members.iter().cloned().collect();
                return ItemScan {
                    uses_rt,
                    referenced_items,
                    partition_bucket: (check_global_mutations && !mutates_global_binding)
                        .then(|| item.partition_bucket()),
                    already_exports_self: facts.already_exports_self(),
                    unknown_rt_members,
                    rel_dyn_imports: Vec::new(),
                };
            }
        }
    }

    let js = item.js.as_str();
    let already_exports_self = check_already_exports_self(js, item_name);
    let scan_dyn_imports = has_rel_dyn_import_candidate(js);

    // Verified JIR-lowered functions already carry exact free-identifier `item.refs`; skip full
    // `jslex` tokenization unless the function may dynamically import, mutate a non-const global,
    // or mention an unknown `__rt.*` member.
    let may_mutate_global = check_global_mutations
        && referenced_items
            .iter()
            .any(|sym| mutable_globals_bindings.contains(sym));
    if item.kind == ItemKind::Fn
        && item.has_jir_summary
        && !scan_dyn_imports
        && !may_mutate_global
        && (if uses_rt {
            all_rt_members_known_fast(js, known_rt_helpers)
        } else {
            // Bare `__rt` appears in `item.refs`, but `globalThis.__rt` is a property read on
            // `globalThis` and is omitted from free-identifier `refs`. Fall through to `jslex`
            // whenever the substring `"__rt"` appears so `globalThis.__rt` is never missed.
            !js.contains(SHIM_NAMESPACE)
        })
    {
        return ItemScan {
            uses_rt,
            referenced_items,
            partition_bucket: check_global_mutations.then(|| item.partition_bucket()),
            already_exports_self,
            unknown_rt_members: BTreeSet::new(),
            rel_dyn_imports: Vec::new(),
        };
    }

    let initial_ref_len = referenced_items.len();
    let mut mutates_global_binding = false;
    let mut unknown_rt_members: BTreeSet<String> = BTreeSet::new();
    let mut rel_dyn_imports: Vec<RelImportSpan> = Vec::new();

    #[derive(Clone, Copy)]
    enum DynState {
        Idle,
        AfterImport,
        AfterOpenParen,
        AfterSpecifier(Token),
    }

    let mut dyn_state = DynState::Idle;
    let mut tokens = jslex::Lexer::new(js).filter(|tok| !tok.is_trivia());
    let mut prev2: Option<Token> = None;
    let mut prev: Option<Token> = None;
    let mut curr = tokens.next();
    let mut next = tokens.next();
    let mut next2 = tokens.next();

    while let Some(tok) = curr {
        let slice = tok.text(js);
        let prev_is_punct = prev.is_some_and(|p| p.kind == TokenKind::Punct);
        let prev_text = prev.map(|p| p.text(js));
        let is_prop_read = prev_is_punct && matches!(prev_text, Some("." | "?."));

        if scan_dyn_imports {
            dyn_state = match (dyn_state, tok.kind, slice) {
                (DynState::AfterImport, TokenKind::Punct, "(") => DynState::AfterOpenParen,
                (DynState::AfterOpenParen, TokenKind::String, _) => DynState::AfterSpecifier(tok),
                (DynState::AfterSpecifier(spec_tok), TokenKind::Punct, ")" | ",") => {
                    if let Some(replacement) = rebase_quoted_specifier(spec_tok.text(js)) {
                        rel_dyn_imports.push(RelImportSpan {
                            start: spec_tok.start,
                            end: spec_tok.end,
                            replacement,
                        });
                    }
                    DynState::Idle
                }
                (_, TokenKind::Ident, "import") if !is_prop_read => DynState::AfterImport,
                _ => DynState::Idle,
            };
        }

        if tok.kind == TokenKind::Ident {
            let is_obj_key = prev_is_punct
                && matches!(prev_text, Some("{" | ","))
                && next.is_some_and(|n| {
                    n.kind == TokenKind::Punct
                        && n.text(js) == ":"
                        && js.as_bytes().get(n.end) != Some(&b':')
                });
            if is_prop_read && slice == SHIM_NAMESPACE {
                if prev2
                    .is_some_and(|p2| p2.kind == TokenKind::Ident && p2.text(js) == "globalThis")
                {
                    uses_rt = true;
                }
            } else if !is_prop_read && !is_obj_key {
                if slice == SHIM_NAMESPACE {
                    uses_rt = true;
                    if let (Some(dot), Some(member)) = (next, next2) {
                        if dot.kind == TokenKind::Punct
                            && dot.text(js) == "."
                            && member.kind == TokenKind::Ident
                        {
                            let member_name = member.text(js);
                            if !known_rt_helpers.contains(member_name) {
                                unknown_rt_members.insert(member_name.to_owned());
                            }
                        }
                    }
                } else if slice != item_name {
                    if let Some(&defined) = all_defined.get(slice) {
                        referenced_items.push(defined);
                        if check_global_mutations
                            && !mutates_global_binding
                            && globals_bindings.contains(defined)
                        {
                            let prev_updates =
                                prev_is_punct && matches!(prev_text, Some("++" | "--"));
                            let next_mutates = next.is_some_and(|n| {
                                n.kind == TokenKind::Punct && is_mutation_punct(n.text(js))
                            });
                            if prev_updates || next_mutates {
                                mutates_global_binding = true;
                            }
                        }
                    }
                }
            }
        }

        prev2 = prev;
        prev = Some(tok);
        curr = next;
        next = next2;
        next2 = tokens.next();
    }

    if referenced_items.len() > initial_ref_len && referenced_items.len() > 1 {
        referenced_items.sort_unstable();
        referenced_items.dedup();
    }

    ItemScan {
        uses_rt,
        referenced_items,
        partition_bucket: (check_global_mutations && !mutates_global_binding)
            .then(|| item.partition_bucket()),
        already_exports_self,
        unknown_rt_members,
        rel_dyn_imports,
    }
}

fn report_unknown_rt_members(dcx: &Sink, opts: &Opts, unknown: &BTreeSet<String>) {
    if unknown.is_empty() {
        return;
    }
    let (wbg, other): (BTreeSet<String>, BTreeSet<String>) = unknown
        .iter()
        .cloned()
        .partition(|member| is_wasm_bindgen_symbol(member));
    emit_wasm_bindgen_error(dcx, &wbg);
    if opts.runtime_mode() == RuntimeMode::Inline && !other.is_empty() {
        let missing: Vec<&str> = other.iter().map(String::as_str).collect();
        dcx.err(format!(
            "mires: `js-runtime=inline` cannot supply external runtime members ({}); \
             use `js-runtime=external` or `js-runtime=none`",
            missing.join(", ")
        ));
    }
}

fn is_clean_lowercase_crate(name: &str) -> bool {
    !name.is_empty()
        && !name.contains("__")
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

fn sanitize_crate_component(name: &str) -> String {
    if name.is_empty() {
        return "anon".to_owned();
    }
    let mut out = String::with_capacity(name.len());
    for byte in name.bytes() {
        if byte.is_ascii_alphanumeric() || byte == b'_' {
            out.push(byte.to_ascii_lowercase() as char);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "anon".to_owned()
    } else {
        out
    }
}

fn partition_filename_parts(crate_name: &str, bucket: u32) -> String {
    if is_clean_lowercase_crate(crate_name) {
        if bucket < 0x100 {
            format!("p_{crate_name}_{bucket:02x}.mjs")
        } else {
            format!("p_{crate_name}_{bucket:08x}.mjs")
        }
    } else {
        let sanitized = sanitize_crate_component(crate_name);
        let digest = Hash128::of(crate_name.as_bytes());
        if bucket < 0x100 {
            format!("p_{sanitized}__{:08x}_{bucket:02x}.mjs", digest.lo as u32)
        } else {
            format!("p_{sanitized}__{:08x}_{bucket:08x}.mjs", digest.lo as u32)
        }
    }
}

fn pick_unique_partition_filename(
    crate_name: &str,
    bucket: u32,
    used_lower: &mut LookupSet<String>,
) -> String {
    let base = partition_filename_parts(crate_name, bucket);
    let lower = base.to_ascii_lowercase();
    if used_lower.insert(lower) {
        return base;
    }
    let stem = base.strip_suffix(".mjs").unwrap_or(&base);
    let mut suffix = 2u32;
    loop {
        let candidate = format!("{stem}_{suffix}.mjs");
        if used_lower.insert(candidate.to_ascii_lowercase()) {
            return candidate;
        }
        suffix += 1;
    }
}

fn assign_partition_list(
    partitions: BTreeMap<(&str, u32), Vec<usize>>,
) -> Vec<(String, Vec<usize>)> {
    let mut out = Vec::with_capacity(partitions.len());
    let mut used_lower: LookupSet<String> = LookupSet::with_capacity(partitions.len());
    for ((crate_name, bucket), indices) in partitions {
        let file_name = pick_unique_partition_filename(crate_name, bucket, &mut used_lower);
        out.push((file_name, indices));
    }
    out
}

#[cfg(test)]
fn partition_filename(pid: &PartitionId) -> String {
    partition_filename_parts(&pid.crate_name, pid.bucket)
}

#[cfg(test)]
fn assign_partition_filenames(
    partitions: &BTreeMap<PartitionId, Vec<usize>>,
) -> BTreeMap<PartitionId, String> {
    let mut out = BTreeMap::new();
    let mut used_lower: LookupSet<String> = LookupSet::with_capacity(partitions.len());
    for pid in partitions.keys() {
        let file_name =
            pick_unique_partition_filename(&pid.crate_name, pid.bucket, &mut used_lower);
        out.insert(pid.clone(), file_name);
    }
    out
}

/// Rebases a relative ESM specifier from `<dir>/` into `<dir>/<stem>.parts/`.
fn rebase_relative_specifier(spec: &str) -> Option<String> {
    if spec == "." {
        Some("..".to_owned())
    } else if spec == ".." {
        Some("../..".to_owned())
    } else if let Some(rest) = spec.strip_prefix("./") {
        Some(format!("../{rest}"))
    } else if spec.starts_with("../") {
        Some(format!("../{spec}"))
    } else {
        None
    }
}

fn rebase_quoted_specifier(quoted: &str) -> Option<String> {
    let (quote, inner) =
        if let Some(inner) = quoted.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
            ('"', inner)
        } else {
            let inner = quoted
                .strip_prefix('\'')
                .and_then(|s| s.strip_suffix('\''))?;
            ('\'', inner)
        };
    if inner.contains('\\') {
        return None;
    }
    let rebased = rebase_relative_specifier(inner)?;
    Some(format!("{quote}{rebased}{quote}"))
}

fn rebase_import_decl_js(js: &str) -> Option<String> {
    let mut tokens = jslex::Lexer::new(js).filter(|tok| !tok.is_trivia());
    let mut prev: Option<Token> = None;
    let mut spans: Vec<RelImportSpan> = Vec::new();
    for tok in tokens.by_ref() {
        if tok.kind == TokenKind::String
            && prev.is_some_and(|p| {
                p.kind == TokenKind::Ident && matches!(p.text(js), "from" | "import")
            })
        {
            if let Some(replacement) = rebase_quoted_specifier(tok.text(js)) {
                spans.push(RelImportSpan {
                    start: tok.start,
                    end: tok.end,
                    replacement,
                });
            }
        }
        prev = Some(tok);
    }
    if spans.is_empty() {
        return None;
    }
    let mut out = String::with_capacity(js.len() + spans.len() * 3);
    let mut cursor = 0usize;
    for span in spans {
        out.push_str(&js[cursor..span.start]);
        out.push_str(&span.replacement);
        cursor = span.end;
    }
    out.push_str(&js[cursor..]);
    Some(out)
}

#[derive(Clone, Copy)]
struct ColAdjustment {
    line: u32,
    start: u32,
    end: u32,
    replacement_len: u32,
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

fn adjust_column(line: u32, original: u32, adjustments: &[ColAdjustment]) -> u32 {
    let first = adjustments.partition_point(|adj| adj.line < line);
    let mut delta = 0i64;
    for adj in &adjustments[first..] {
        if adj.line != line {
            break;
        }
        let start = i64::from(adj.start);
        let end = i64::from(adj.end);
        let rep = i64::from(adj.replacement_len);
        let orig = i64::from(original);
        if orig < start {
            break;
        }
        if orig >= end {
            delta += rep - (end - start);
            continue;
        }
        let within = (orig - start).min(rep);
        return u32::try_from(start + delta + within)
            .expect("invariant: adjusted source-map column is non-negative");
    }
    u32::try_from(i64::from(original) + delta)
        .expect("invariant: adjusted source-map column is non-negative")
}

fn apply_rel_dyn_imports(orig: &EmittedItem, spans: &[RelImportSpan]) -> EmittedItem {
    let source = orig.js.as_str();
    let mut out = String::with_capacity(source.len() + spans.len() * 3);
    let mut output_cursor = 0usize;
    let mut scan_cursor = 0usize;
    let mut line = 0u32;
    let mut col = 0u32;
    let track_map = !orig.map.segments.is_empty();
    let mut adjustments = if track_map {
        Vec::with_capacity(spans.len())
    } else {
        Vec::new()
    };

    for span in spans {
        if track_map {
            advance_utf16_pos(&source[scan_cursor..span.start], &mut line, &mut col);
            let start_col = col;
            advance_utf16_pos(&source[span.start..span.end], &mut line, &mut col);
            scan_cursor = span.end;
            adjustments.push(ColAdjustment {
                line,
                start: start_col,
                end: col,
                replacement_len: span.replacement.encode_utf16().count() as u32,
            });
        }
        out.push_str(&source[output_cursor..span.start]);
        out.push_str(&span.replacement);
        output_cursor = span.end;
    }
    out.push_str(&source[output_cursor..]);

    let mut map = orig.map.clone();
    if track_map {
        for seg in &mut map.segments {
            seg.col = adjust_column(seg.line, seg.col, &adjustments);
        }
    }
    orig.with_rewritten_js(out, map)
}

fn prepare_emitted_item<'a>(item: &'a EmittedItem, scan: &ItemScan<'_>) -> PreparedItem<'a> {
    if item.kind == ItemKind::Import {
        if let Some(rebased) = rebase_import_decl_js(&item.js) {
            return PreparedItem::Rewritten(Box::new(
                item.with_rewritten_js(rebased, item.map.clone()),
            ));
        }
        return PreparedItem::Borrowed(item);
    }
    if !scan.rel_dyn_imports.is_empty() {
        return PreparedItem::Rewritten(Box::new(apply_rel_dyn_imports(
            item,
            &scan.rel_dyn_imports,
        )));
    }
    PreparedItem::Borrowed(item)
}

struct EntryBarrel {
    js: String,
    uses_rt: bool,
}

struct EntryBarrelSpec<'a, 'b> {
    dcx: &'b Sink,
    opts: &'b Opts,
    stem: &'b str,
    parts_dir_name: &'b str,
    source_items: &'b [SourceItem<'a>],
    owner_of: &'b LookupMap<&'a str, ModuleOwner>,
    partition_list: &'b [(String, Vec<usize>)],
    has_globals: bool,
    test_main: Option<&'b str>,
    use_client: bool,
}

fn build_entry_barrel<'a>(
    spec: EntryBarrelSpec<'a, '_>,
    graph: &mut CrossModuleGraph<'a>,
) -> EntryBarrel {
    let EntryBarrelSpec {
        dcx,
        opts,
        stem,
        parts_dir_name,
        source_items,
        owner_of,
        partition_list,
        has_globals,
        test_main,
        use_client,
    } = spec;
    let globals_exports = &mut graph.globals_exports;
    let part_exports = &mut graph.part_exports;
    let mut exported_items: Vec<&'a EmittedItem> = source_items
        .iter()
        .filter(|src| src.item.linkage.is_exported())
        .map(|src| src.item)
        .collect();
    exported_items.sort_by(|a, b| a.name.cmp(&b.name));

    let mut entry_imports: BTreeMap<ModuleOwner, BTreeSet<&'a str>> = BTreeMap::new();
    let mut record_import = |sym: &'a str| {
        if let Some(&owner) = owner_of.get(sym) {
            entry_imports.entry(owner).or_default().insert(sym);
            match owner {
                ModuleOwner::Globals => {
                    globals_exports.push(sym);
                }
                ModuleOwner::Partition(p_idx) => {
                    part_exports[p_idx].push(sym);
                }
            }
        }
    };

    let mut export_names: BTreeSet<&'a str> = BTreeSet::new();
    let mut default_export: Option<DefaultExport<'a>> = None;
    let mut reported_conflicts: BTreeSet<(bool, &'a str)> = BTreeSet::new();
    let mut already_exports_main = false;

    for &item in &exported_items {
        record_import(item.name.as_str());
        let wire = export_name_of(item);
        if wire == "main" {
            already_exports_main = true;
        }
        match ExportWireName::parse(wire) {
            ExportWireName::Class {
                name,
                is_default: true,
                ..
            } => record_default_export(
                dcx,
                stem,
                &mut default_export,
                &mut reported_conflicts,
                DefaultExport::Class(name),
            ),
            ExportWireName::Class {
                name,
                is_default: false,
                ..
            } => {
                export_names.insert(name);
            }
            ExportWireName::DefaultItem(local_name) => record_default_export(
                dcx,
                stem,
                &mut default_export,
                &mut reported_conflicts,
                DefaultExport::Item {
                    local_ident: item.name.as_str(),
                    local_name,
                },
            ),
            ExportWireName::Plain(_) => {
                export_names.insert(item.name.as_str());
            }
        }
    }

    let mut test_main_js: Option<String> = None;
    if let Some(main_sym) = test_main {
        if owner_of.contains_key(main_sym) {
            if let Some(defined_sym) = source_items
                .iter()
                .find(|src| src.item.name.as_str() == main_sym)
                .map(|src| src.item.name.as_str())
            {
                record_import(defined_sym);
                if defined_sym == "main" {
                    if !already_exports_main {
                        export_names.insert(defined_sym);
                    }
                } else if !already_exports_main {
                    test_main_js = Some(format!(
                        "export function main() {{ return {defined_sym}(); }}\n"
                    ));
                }
            }
        }
    }

    let class_unit = Unit {
        label: stem.to_owned(),
        dest: UnitDest::Stdout,
        items: exported_items,
        exports: BTreeSet::new(),
        test_main,
    };
    let no_renames = BTreeMap::new();
    let classes_js = synthesize_classes(opts, &class_unit, &no_renames);
    let uses_rt = opts.runtime_mode() != RuntimeMode::None && classes_js.contains(SHIM_NAMESPACE);

    let mut js = if use_client {
        format!("\"use client\";\n{}", prologue(stem))
    } else {
        prologue(stem)
    };
    if uses_rt {
        let spec = format!("./{parts_dir_name}/runtime.mjs");
        js.push_str("import * as __rt from ");
        write_js_string(&mut js, &spec);
        js.push_str(";\n");
    }

    let imported_globals = entry_imports.contains_key(&ModuleOwner::Globals);
    for (owner, syms) in entry_imports {
        let file = match owner {
            ModuleOwner::Globals => "globals.mjs",
            ModuleOwner::Partition(p_idx) => partition_list[p_idx].0.as_str(),
        };
        let spec = format!("./{parts_dir_name}/{file}");
        write_named_import(&mut js, syms.into_iter(), &spec);
    }
    if has_globals && !imported_globals {
        let spec = format!("./{parts_dir_name}/globals.mjs");
        js.push_str("import ");
        write_js_string(&mut js, &spec);
        js.push_str(";\n");
    }

    js.push_str(&classes_js);

    let default_spec = default_export.map(|def| format!("{} as default", def.local_binding()));
    let mut specs: Vec<&str> = export_names.into_iter().collect();
    if let Some(spec) = default_spec.as_deref() {
        specs.push(spec);
    }
    if !specs.is_empty() {
        let _ = writeln!(js, "export {{ {} }};", specs.join(", "));
    }
    if let Some(snippet) = test_main_js {
        js.push_str(&snippet);
    }

    EntryBarrel { js, uses_rt }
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

fn write_named_import<'a>(out: &mut String, names: impl Iterator<Item = &'a str>, specifier: &str) {
    let mut iter = names.peekable();
    if iter.peek().is_none() {
        return;
    }
    out.push_str("import { ");
    for (idx, name) in iter.enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push_str(name);
    }
    out.push_str(" } from ");
    write_js_string(out, specifier);
    out.push_str(";\n");
}

fn format_hash_header(digest: Hash128) -> String {
    let mut out = String::with_capacity(HASH_HEADER_LEN);
    out.push_str(HASH_HEADER_PREFIX);
    let _ = writeln!(out, "{digest}");
    debug_assert_eq!(out.len(), HASH_HEADER_LEN);
    out
}

fn file_matches_hash(path: &Path, expected_header: &[u8]) -> bool {
    let Ok(mut file) = fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 64];
    let want = expected_header.len().min(buf.len());
    let mut read_total = 0usize;
    while read_total < want {
        match file.read(&mut buf[read_total..want]) {
            Ok(0) => return false,
            Ok(n) => read_total += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return false,
        }
    }
    buf[..want] == expected_header[..want]
}

const fn should_include_devtools_formatters(opts: &Opts) -> bool {
    matches!(opts.profile(), Some(crate::opts::Profile::Dev)) && !opts.is_optimized()
}

fn emit_dev_esm_runtime_body(options: RuntimeBundleOptions) -> String {
    if options.include_devtools_formatters {
        crate::runtime_emit::emit_full_shim_with_options(true, options)
    } else {
        let members: BTreeSet<String> = crate::runtime_shim::shim()
            .order
            .iter()
            .filter(|name| name.as_str() != crate::runtime_emit::DEVTOOLS_FORMATTERS_MEMBER)
            .cloned()
            .collect();
        crate::runtime_emit::emit_minimal_shim_with_options(
            &members,
            crate::runtime_emit::RuntimeFormat::EsmModule,
            options,
        )
        .expect("invariant: bundled shim members always resolve cleanly")
    }
}

fn cached_full_dev_runtime(
    include_devtools_formatters: bool,
) -> &'static (Hash128, String, String) {
    static FULL_DEV_RUNTIME_PLAIN: OnceLock<(Hash128, String, String)> = OnceLock::new();
    static FULL_DEV_RUNTIME_DEVTOOLS: OnceLock<(Hash128, String, String)> = OnceLock::new();
    let slot = if include_devtools_formatters {
        &FULL_DEV_RUNTIME_DEVTOOLS
    } else {
        &FULL_DEV_RUNTIME_PLAIN
    };
    slot.get_or_init(|| {
        let body = emit_dev_esm_runtime_body(RuntimeBundleOptions {
            include_devtools_formatters,
            ..Default::default()
        });
        let mut hasher = Hasher128::new();
        hasher.write(b"mires.dev_esm.runtime.v1\0");
        hasher.write(body.as_bytes());
        let digest = hasher.finish();
        let header = format_hash_header(digest);
        let mut full = String::with_capacity(header.len() + body.len());
        full.push_str(&header);
        full.push_str(&body);
        (digest, header, full)
    })
}

fn write_runtime_module(
    dcx: &Sink,
    opts: &Opts,
    parts_dir: &Path,
    fallback_shim_spec: Option<&str>,
    existing: Option<&LookupMap<String, bool>>,
    dev_esm_written: Option<&crate::daemon::DevEsmWrittenCache>,
) {
    let runtime_path = parts_dir.join("runtime.mjs");
    let (digest, header, full_text): (Hash128, Cow<'_, str>, Cow<'_, str>) = match opts
        .runtime_mode()
    {
        RuntimeMode::Inline => {
            let include_devtools_formatters = should_include_devtools_formatters(opts);
            if opts.minify() == MinifyMode::Off {
                let (digest, header, full) = cached_full_dev_runtime(include_devtools_formatters);
                (
                    *digest,
                    Cow::Borrowed(header.as_str()),
                    Cow::Borrowed(full.as_str()),
                )
            } else {
                let body = emit_dev_esm_runtime_body(RuntimeBundleOptions {
                    minify: true,
                    box_sym_mode: BoxSymMode::NonEnumerable,
                    include_devtools_formatters,
                    ..Default::default()
                });
                let mut hasher = Hasher128::new();
                hasher.write(b"mires.dev_esm.runtime.v1\0");
                hasher.write(body.as_bytes());
                let digest = hasher.finish();
                let header = format_hash_header(digest);
                let mut full = String::with_capacity(header.len() + body.len());
                full.push_str(&header);
                full.push_str(&body);
                (digest, Cow::Owned(header), Cow::Owned(full))
            }
        }
        RuntimeMode::External => {
            let raw_spec = opts
                .esm_shim_module()
                .or(fallback_shim_spec)
                .unwrap_or("./shim.js");
            let rebased =
                rebase_relative_specifier(raw_spec).unwrap_or_else(|| raw_spec.to_owned());
            let mut body = String::from("export * from ");
            write_js_string(&mut body, &rebased);
            body.push_str(";\n");
            let mut hasher = Hasher128::new();
            hasher.write(b"mires.dev_esm.runtime.v1\0");
            hasher.write(body.as_bytes());
            let digest = hasher.finish();
            let header = format_hash_header(digest);
            let mut full = String::with_capacity(header.len() + body.len());
            full.push_str(&header);
            full.push_str(&body);
            (digest, Cow::Owned(header), Cow::Owned(full))
        }
        RuntimeMode::None => {
            if let Some(cache) = dev_esm_written {
                cache.remove(&runtime_path);
            }
            if let Err(err) = fs::remove_file(&runtime_path) {
                if err.kind() != std::io::ErrorKind::NotFound {
                    dcx.err(format!(
                        "error removing stale dev runtime `{}`: {err}",
                        runtime_path.display()
                    ));
                }
            }
            return;
        }
    };

    let runtime_exists =
        existing.is_none_or(|map| map.get("runtime.mjs").copied().unwrap_or(false));
    if runtime_exists {
        let stat_stamp =
            dev_esm_written.and_then(|_| crate::daemon::FileStamp::from_path(&runtime_path).ok());
        if let (Some(cache), Some(stamp)) = (dev_esm_written, stat_stamp) {
            if cache.matches_disk_stamp(&runtime_path, stamp, digest) {
                return;
            }
        }
        if file_matches_hash(&runtime_path, header.as_bytes()) {
            if let (Some(cache), Some(stamp)) = (dev_esm_written, stat_stamp) {
                cache.record(&runtime_path, stamp, digest);
            }
            return;
        }
    }
    if let Err(err) = fs::write(&runtime_path, full_text.as_bytes()) {
        if let Some(cache) = dev_esm_written {
            cache.remove(&runtime_path);
        }
        dcx.err(format!("error writing `{}`: {err}", runtime_path.display()));
    } else if let Some(cache) = dev_esm_written {
        match crate::daemon::FileStamp::from_path(&runtime_path) {
            Ok(stamp) => cache.record(&runtime_path, stamp, digest),
            Err(_) => cache.remove(&runtime_path),
        }
    }
}

fn build_lazy_source_cache(
    sources: &BTreeMap<String, String>,
) -> LookupMap<&str, SourceCacheEntry<'_>> {
    let mut cache = LookupMap::with_capacity(sources.len());
    for (path, text) in sources {
        cache.insert(path.as_str(), SourceCacheEntry::new(text.as_str()));
    }
    cache
}

fn hash_str(hasher: &mut Hasher128, s: &str) {
    hasher.write(&(s.len() as u64).to_le_bytes());
    hasher.write(s.as_bytes());
}

fn hash_item_map(
    hasher: &mut Hasher128,
    map: &ItemMap,
    source_cache: &LookupMap<&str, SourceCacheEntry<'_>>,
) {
    hasher.write(&(map.sources.len() as u64).to_le_bytes());
    for src in &map.sources {
        hash_str(hasher, src);
        match source_cache.get(src.as_str()) {
            Some(entry) => {
                let digest = entry.hash();
                let mut buf = [0u8; 17];
                buf[0] = 1;
                buf[1..9].copy_from_slice(&digest.lo.to_le_bytes());
                buf[9..17].copy_from_slice(&digest.hi.to_le_bytes());
                hasher.write(&buf);
            }
            None => hasher.write(&[0]),
        }
    }
    hasher.write(&(map.names.len() as u64).to_le_bytes());
    for name in &map.names {
        hash_str(hasher, name);
    }
    hasher.write(&(map.segments.len() as u64).to_le_bytes());
    // Pack segments into a stack buffer so `Hasher128::write` compresses full 8-byte words
    // instead of 6-7 small tail writes per segment (bit-exact byte stream).
    let mut seg_buf = [0u8; 512];
    let mut seg_pos = 0usize;
    for &MapSegment {
        line,
        col,
        source,
        src_line,
        src_col,
        name,
    } in &map.segments
    {
        if seg_pos + 25 > seg_buf.len() {
            hasher.write(&seg_buf[..seg_pos]);
            seg_pos = 0;
        }
        seg_buf[seg_pos..seg_pos + 4].copy_from_slice(&line.to_le_bytes());
        seg_buf[seg_pos + 4..seg_pos + 8].copy_from_slice(&col.to_le_bytes());
        seg_buf[seg_pos + 8..seg_pos + 12].copy_from_slice(&source.to_le_bytes());
        seg_buf[seg_pos + 12..seg_pos + 16].copy_from_slice(&src_line.to_le_bytes());
        seg_buf[seg_pos + 16..seg_pos + 20].copy_from_slice(&src_col.to_le_bytes());
        match name {
            Some(idx) => {
                seg_buf[seg_pos + 20] = 1;
                seg_buf[seg_pos + 21..seg_pos + 25].copy_from_slice(&idx.to_le_bytes());
                seg_pos += 25;
            }
            None => {
                seg_buf[seg_pos + 20] = 0;
                seg_pos += 21;
            }
        }
    }
    if seg_pos > 0 {
        hasher.write(&seg_buf[..seg_pos]);
    }
}

fn import_spec_name(owner: ModuleOwner, partition_list: &[(String, Vec<usize>)]) -> &str {
    match owner {
        ModuleOwner::Globals => "globals.mjs",
        ModuleOwner::Partition(target_p) => partition_list[target_p].0.as_str(),
    }
}

fn render_module_imports(
    job: &ModuleWriteJob<'_>,
    partition_list: &[(String, Vec<usize>)],
) -> String {
    let mut out = String::new();
    if job.uses_rt {
        out.push_str("import * as __rt from \"./runtime.mjs\";\n");
    }
    let mut spec = String::new();
    for (owner, syms) in &job.imports {
        spec.clear();
        spec.push_str("./");
        spec.push_str(import_spec_name(*owner, partition_list));
        write_named_import(&mut out, syms.iter().copied(), &spec);
    }
    out
}

fn render_module_exports(exports: &[&str]) -> String {
    if exports.is_empty() {
        return String::new();
    }
    format!("export {{ {} }};\n", exports.join(", "))
}

fn compute_module_hash<'a>(
    job: &ModuleWriteJob<'_>,
    items: impl ExactSizeIterator<Item = &'a EmittedItem>,
    ctx: &ModuleWriteCtx<'_>,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.dev_esm.module.v2\0");
    hasher.write(&[u8::from(ctx.source_map), u8::from(job.uses_rt)]);
    if ctx.source_map {
        hash_str(&mut hasher, job.file_name);
    }
    hasher.write(&(job.imports.len() as u64).to_le_bytes());
    for (owner, syms) in &job.imports {
        hash_str(&mut hasher, import_spec_name(*owner, ctx.partition_list));
        hasher.write(&(syms.len() as u64).to_le_bytes());
        for &sym in syms {
            hash_str(&mut hasher, sym);
        }
    }
    hasher.write(&(items.len() as u64).to_le_bytes());
    for item in items {
        hash_str(&mut hasher, &item.js);
        hasher.write(&[u8::from(!item.js.ends_with('\n'))]);
        if ctx.source_map {
            hash_item_map(&mut hasher, &item.map, ctx.source_cache);
        }
    }
    hasher.write(&(job.exports.len() as u64).to_le_bytes());
    for &sym in &job.exports {
        hash_str(&mut hasher, sym);
    }
    hasher.finish()
}

fn has_existing_map(existing: &LookupMap<String, bool>, file_name: &str) -> bool {
    let mut stack_buf = [0u8; 128];
    let total = file_name.len() + 4;
    if total <= stack_buf.len() {
        stack_buf[..file_name.len()].copy_from_slice(file_name.as_bytes());
        stack_buf[file_name.len()..total].copy_from_slice(b".map");
        if let Ok(name) = std::str::from_utf8(&stack_buf[..total]) {
            return existing.get(name).copied().unwrap_or(false);
        }
    }
    let mut owned = String::with_capacity(total);
    owned.push_str(file_name);
    owned.push_str(".map");
    existing.get(owned.as_str()).copied().unwrap_or(false)
}

fn count_newlines(text: &str) -> u32 {
    crate::sourcemap::count_newlines(text)
}

fn write_module_job(job: &ModuleWriteJob<'_>, ctx: &ModuleWriteCtx<'_>) -> ModuleWriteOutcome {
    let needs_rewrite = job.item_indices.iter().any(|&idx| {
        (ctx.source_items[idx].item.kind == ItemKind::Import
            && ctx.source_items[idx].item.js.contains('.'))
            || !ctx.scans[idx].rel_dyn_imports.is_empty()
    });
    let rewritten: Vec<PreparedItem<'_>> = if needs_rewrite {
        job.item_indices
            .iter()
            .map(|&idx| prepare_emitted_item(ctx.source_items[idx].item, &ctx.scans[idx]))
            .collect()
    } else {
        Vec::new()
    };

    let digest = if needs_rewrite {
        compute_module_hash(job, rewritten.iter().map(PreparedItem::as_ref), ctx)
    } else {
        compute_module_hash(
            job,
            job.item_indices
                .iter()
                .map(|&idx| ctx.source_items[idx].item),
            ctx,
        )
    };
    let file_path = ctx.parts_dir.join(job.file_name);

    let file_exists = ctx
        .existing
        .is_none_or(|map| map.get(job.file_name).copied().unwrap_or(false));
    let map_up_to_date = if !ctx.source_map {
        true
    } else if let Some(map) = ctx.existing {
        has_existing_map(map, job.file_name)
    } else {
        ctx.parts_dir
            .join(format!("{}.map", job.file_name))
            .is_file()
    };
    let mut header_opt: Option<String> = None;
    if file_exists && map_up_to_date {
        let stat_stamp = ctx
            .dev_esm_written
            .and_then(|_| crate::daemon::FileStamp::from_path(&file_path).ok());
        if let (Some(cache), Some(stamp)) = (ctx.dev_esm_written, stat_stamp) {
            if cache.matches_disk_stamp(&file_path, stamp, digest) {
                return ModuleWriteOutcome::Unchanged;
            }
        }
        let header = format_hash_header(digest);
        if file_matches_hash(&file_path, header.as_bytes()) {
            if let (Some(cache), Some(stamp)) = (ctx.dev_esm_written, stat_stamp) {
                cache.record(&file_path, stamp, digest);
            }
            return ModuleWriteOutcome::Unchanged;
        }
        header_opt = Some(header);
    }
    let header = header_opt.unwrap_or_else(|| format_hash_header(digest));

    let item_refs: Vec<&EmittedItem> = if needs_rewrite {
        rewritten.iter().map(PreparedItem::as_ref).collect()
    } else {
        job.item_indices
            .iter()
            .map(|&idx| ctx.source_items[idx].item)
            .collect()
    };

    let imports_js = render_module_imports(job, ctx.partition_list);
    let exports_js = render_module_exports(&job.exports);
    let items_bytes: usize = item_refs.iter().map(|item| item.js.len() + 1).sum();
    let sm_comment = if ctx.source_map {
        format!("//# sourceMappingURL={}.map\n", job.file_name)
    } else {
        String::new()
    };
    let cap = header.len() + imports_js.len() + items_bytes + exports_js.len() + sm_comment.len();
    let mut text = String::with_capacity(cap);
    text.push_str(&header);
    text.push_str(&imports_js);

    let mut line = 1u32 + count_newlines(&imports_js);
    let mut starts = if ctx.source_map {
        Vec::with_capacity(item_refs.len())
    } else {
        Vec::new()
    };
    for &item in &item_refs {
        let js = item.js.as_str();
        if ctx.source_map {
            starts.push(line);
            line += count_newlines(js);
        }
        text.push_str(js);
        if !js.ends_with('\n') {
            text.push('\n');
            if ctx.source_map {
                line += 1;
            }
        }
    }
    text.push_str(&exports_js);

    if ctx.source_map {
        let map_path = ctx.parts_dir.join(format!("{}.map", job.file_name));
        let maps: Vec<&ItemMap> = item_refs.iter().map(|item| &item.map).collect();
        let map_bytes = crate::sourcemap::build_bytes_from_maps_configured(
            ctx.sources,
            &text,
            &maps,
            &starts,
            job.file_name,
            1,
            |src| {
                ctx.source_cache
                    .get(src)
                    .map(SourceCacheEntry::escaped_json)
            },
        );
        if let Err(err) = fs::write(&map_path, &map_bytes) {
            return ModuleWriteOutcome::Failed(format!(
                "error writing `{}`: {err}",
                map_path.display()
            ));
        }
        text.push_str(&sm_comment);
    }

    if let Err(err) = fs::write(&file_path, text.as_bytes()) {
        if let Some(cache) = ctx.dev_esm_written {
            cache.remove(&file_path);
        }
        return ModuleWriteOutcome::Failed(format!(
            "error writing `{}`: {err}",
            file_path.display()
        ));
    }
    if let Some(cache) = ctx.dev_esm_written {
        match crate::daemon::FileStamp::from_path(&file_path) {
            Ok(stamp) => cache.record(&file_path, stamp, digest),
            Err(_) => cache.remove(&file_path),
        }
    }
    ModuleWriteOutcome::Written
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal dev_esm stale-file cleanup helper receiving snapshot and optional daemon cache"
)]
fn cleanup_stale_part_files(
    dcx: &Sink,
    parts_dir: &Path,
    snapshot: std::io::Result<PartsDirSnapshot>,
    opts: &Opts,
    any_uses_rt: bool,
    has_globals: bool,
    partition_list: &[(String, Vec<usize>)],
    dev_esm_written: Option<&crate::daemon::DevEsmWrittenCache>,
) {
    let source_map = opts.source_map();
    let snap = match snapshot {
        Ok(snap) => snap,
        Err(err) => {
            dcx.err(format!("error reading `{}`: {err}", parts_dir.display()));
            return;
        }
    };
    if snap.managed_names.is_empty() {
        return;
    }

    let keep_runtime = opts.runtime_mode() != RuntimeMode::None && any_uses_rt;
    let mut live_mjs: LookupSet<&str> = LookupSet::with_capacity(
        usize::from(keep_runtime) + usize::from(has_globals) + partition_list.len(),
    );
    if keep_runtime {
        live_mjs.insert("runtime.mjs");
    }
    if has_globals {
        live_mjs.insert("globals.mjs");
    }
    for (file_name, _) in partition_list {
        live_mjs.insert(file_name.as_str());
    }

    let mut stale: Vec<PathBuf> = Vec::new();
    for name in snap.managed_names {
        let is_live = if let Some(base) = name.strip_suffix(".map") {
            source_map && base != "runtime.mjs" && live_mjs.contains(base)
        } else {
            live_mjs.contains(name.as_str())
        };
        if !is_live {
            stale.push(parts_dir.join(name));
        }
    }
    stale.sort();
    for path in stale {
        if let Some(cache) = dev_esm_written {
            cache.remove(&path);
        }
        if let Err(err) = fs::remove_file(&path) {
            if err.kind() != std::io::ErrorKind::NotFound {
                dcx.err(format!(
                    "error removing stale dev module `{}`: {err}",
                    path.display()
                ));
            }
        }
    }
}

fn write_dts_if_enabled(
    dcx: &Sink,
    opts: &Opts,
    out_path: &Path,
    stem: &str,
    source_items: &[SourceItem<'_>],
) {
    if !opts.dts() {
        return;
    }
    let dts_path = match out_path.extension().and_then(|ext| ext.to_str()) {
        Some("mjs") => out_path.with_extension("d.mts"),
        _ => out_path.with_extension("d.ts"),
    };
    let entries: Vec<crate::dts::DtsEntry<'_>> = source_items
        .iter()
        .map(|src| src.item.as_dts_entry())
        .collect();
    let contents = crate::dts::module_dts_entries(stem, &entries);
    if fs::read_to_string(&dts_path).ok().as_deref() == Some(contents.as_str()) {
        return;
    }
    if let Err(err) = fs::write(&dts_path, contents.as_bytes()) {
        dcx.err(format!("error writing `{}`: {err}", dts_path.display()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, SystemTime};

    use mires_jsast::dts::{try_encode_class_export, try_encode_default_export, ClassExportOp};

    use crate::item::Linkage;
    use crate::opts::RuntimeDelivery;

    fn temp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mires-link-dev-esm-{tag}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn dev_esm_opts(runtime: RuntimeDelivery, source_map: bool) -> Opts {
        Opts::default()
            .with_runtime(runtime)
            .with_source_map(source_map)
    }

    fn make_item(
        name: &str,
        kind: ItemKind,
        crate_name: &str,
        debug_path: &str,
        linkage: Linkage,
        refs: &[&str],
        js: &str,
    ) -> EmittedItem {
        EmittedItem {
            name: JsName::new(name.to_owned()),
            kind,
            js: js.to_owned(),
            refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
            linkage,
            debug_path: debug_path.to_owned(),
            crate_name: crate_name.to_owned(),
            map: ItemMap::default(),
            dts: None,
            root_item_id: None,
            fn_abi_params: None,
            has_jir_summary: false,
            cgu_bucket: None,
            lex_facts: None,
        }
    }

    fn layout_for(items: &[&EmittedItem]) -> Vec<FinalizedStep> {
        items
            .iter()
            .map(|item| FinalizedStep::Item(item.name.clone()))
            .collect()
    }

    fn build_table(items: Vec<EmittedItem>) -> (BTreeMap<JsName, EmittedItem>, Vec<JsName>) {
        let mut table = BTreeMap::new();
        let mut reachable = Vec::with_capacity(items.len());
        for item in items {
            reachable.push(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        (table, reachable)
    }

    fn run_node(script: &Path) -> String {
        let out = Command::new("node")
            .arg(script)
            .output()
            .expect("spawn node");
        assert!(
            out.status.success(),
            "node execution failed for `{}`:\nstdout:\n{}\nstderr:\n{}",
            script.display(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn backdate_mtime(path: &Path, secs: u64) -> SystemTime {
        let target = SystemTime::now() - Duration::from_secs(secs);
        let file = fs::OpenOptions::new()
            .write(true)
            .open(path)
            .expect("open file to backdate mtime");
        file.set_modified(target).expect("set_modified");
        fs::metadata(path)
            .expect("metadata after backdate")
            .modified()
            .expect("modified time")
    }

    #[test]
    fn cross_partition_calls_and_exported_api_run_in_node() {
        let dir = temp_dir("cross-part");
        let out_path = dir.join("app.mjs");

        let helper_core = make_item(
            "add_one$h0000000000000001",
            ItemKind::Fn,
            "core_math",
            "core_math::ops::add_one",
            Linkage::internal(),
            &[],
            "function add_one$h0000000000000001(x) {\n  return x + 1;\n}\n",
        );
        let mid_util = make_item(
            "double_and_inc$h0000000000000002",
            ItemKind::Fn,
            "mid_util",
            "mid_util::calc::double_and_inc",
            Linkage::internal(),
            &["add_one$h0000000000000001"],
            "function double_and_inc$h0000000000000002(x) {\n  return add_one$h0000000000000001(x * 2);\n}\n",
        );
        let entry_api = make_item(
            "compute",
            ItemKind::Fn,
            "app_bin",
            "app_bin::api::compute",
            Linkage::exported(JsName::new("compute".to_owned())),
            &["double_and_inc$h0000000000000002"],
            "function compute(x) {\n  return double_and_inc$h0000000000000002(x) + 10;\n}\n",
        );

        let (table, reachable) = build_table(vec![helper_core, mid_util, entry_api]);
        let ordered: Vec<&EmittedItem> = reachable.iter().map(|n| &table[n]).collect();
        let layout = layout_for(&ordered);

        let dcx = Sink::new();
        let opts = dev_esm_opts(RuntimeDelivery::Inline, false);
        let out = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx,
            opts: &opts,
            sources: &BTreeMap::new(),
            table: &table,
            reachable: &reachable,
            stubs: &[],
            layout: &layout,
            out_path: &out_path,
            test_main: None,
            use_client: false,
            caches: None,
        });
        assert_eq!(dcx.errors(), 0);
        assert_eq!(out.stats.total_partitions, 3);
        assert_eq!(out.stats.written_partitions, 3);
        assert_eq!(out.stats.unchanged_partitions, 0);

        fs::write(&out_path, &out.entry_js).expect("write entry");
        let runner = dir.join("run.mjs");
        fs::write(
            &runner,
            "import assert from 'node:assert';\n\
             import { compute } from './app.mjs';\n\
             assert.strictEqual(compute(5), 21);\n\
             assert.strictEqual(compute(0), 11);\n\
             console.log('ok');\n",
        )
        .expect("write runner");
        assert_eq!(run_node(&runner).trim(), "ok");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cross_partition_mutual_recursion_works_via_esm_hoisting() {
        let dir = temp_dir("mutual-rec");
        let out_path = dir.join("rec.mjs");

        let is_even = make_item(
            "is_even",
            ItemKind::Fn,
            "crate_even",
            "crate_even::parity::is_even",
            Linkage::exported(JsName::new("is_even".to_owned())),
            &["is_odd"],
            "function is_even(n) {\n  return n === 0 ? true : is_odd(n - 1);\n}\n",
        );
        let is_odd = make_item(
            "is_odd",
            ItemKind::Fn,
            "crate_odd",
            "crate_odd::parity::is_odd",
            Linkage::exported(JsName::new("is_odd".to_owned())),
            &["is_even"],
            "function is_odd(n) {\n  return n === 0 ? false : is_even(n - 1);\n}\n",
        );

        let (table, reachable) = build_table(vec![is_even, is_odd]);
        let ordered: Vec<&EmittedItem> = reachable.iter().map(|n| &table[n]).collect();
        let layout = layout_for(&ordered);

        let dcx = Sink::new();
        let opts = dev_esm_opts(RuntimeDelivery::Inline, false);
        let out = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx,
            opts: &opts,
            sources: &BTreeMap::new(),
            table: &table,
            reachable: &reachable,
            stubs: &[],
            layout: &layout,
            out_path: &out_path,
            test_main: None,
            use_client: false,
            caches: None,
        });
        assert_eq!(dcx.errors(), 0);
        assert_eq!(out.stats.total_partitions, 2);

        fs::write(&out_path, &out.entry_js).expect("write entry");
        let runner = dir.join("run.mjs");
        fs::write(
            &runner,
            "import assert from 'node:assert';\n\
             import { is_even, is_odd } from './rec.mjs';\n\
             assert.strictEqual(is_even(10), true);\n\
             assert.strictEqual(is_even(7), false);\n\
             assert.strictEqual(is_odd(9), true);\n\
             assert.strictEqual(is_odd(4), false);\n\
             console.log('hoisted-ok');\n",
        )
        .expect("write runner");
        assert_eq!(run_node(&runner).trim(), "hoisted-ok");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shared_statics_consts_vtables_cycles_and_rt_helpers_run_in_node() {
        let dir = temp_dir("globals-rt");
        let out_path = dir.join("prog.mjs");

        let c_mul = make_item(
            "SCALE$h0000000000000001",
            ItemKind::Const,
            "app",
            "app::SCALE",
            Linkage::internal(),
            &[],
            "const SCALE$h0000000000000001 = 3;\n",
        );
        let s_counter = make_item(
            "COUNTER$h0000000000000002",
            ItemKind::Static,
            "app",
            "app::COUNTER",
            Linkage::internal(),
            &[],
            "let COUNTER$h0000000000000002 = [10];\n",
        );
        let vtable = make_item(
            "VTABLE$h0000000000000003",
            ItemKind::Vtable,
            "app",
            "app::VTABLE",
            Linkage::internal(),
            &["vtable_method$h0000000000000004"],
            "const VTABLE$h0000000000000003 = [null, 4, 4, vtable_method$h0000000000000004];\n",
        );
        let vtable_fn = make_item(
            "vtable_method$h0000000000000004",
            ItemKind::Fn,
            "trait_impl",
            "trait_impl::vtable_method",
            Linkage::internal(),
            &["SCALE$h0000000000000001"],
            "function vtable_method$h0000000000000004(v) {\n  return v * SCALE$h0000000000000001;\n}\n",
        );
        let alloc_fn = make_item(
            "__rust_alloc",
            ItemKind::Alloc,
            "generated",
            "__rust_alloc",
            Linkage::fixed(JsName::new("__rust_alloc".to_owned())),
            &["__rt"],
            "function __rust_alloc(size, align) {\n  return __rt.alloc(size, align);\n}\n",
        );
        let run_fn = make_item(
            "run_demo",
            ItemKind::Fn,
            "app",
            "app::run_demo",
            Linkage::exported(JsName::new("run_demo".to_owned())),
            &[
                "COUNTER$h0000000000000002",
                "VTABLE$h0000000000000003",
                "NODE_A",
                "__rust_alloc",
                "__rt",
            ],
            "function run_demo(delta) {\n\
               COUNTER$h0000000000000002[0] += delta;\n\
               const scaled = VTABLE$h0000000000000003[3](COUNTER$h0000000000000002[0]);\n\
               const ptr = __rust_alloc(4, 4);\n\
               const boxed = __rt.box(COUNTER$h0000000000000002);\n\
               return { scaled, cycleOk: NODE_A.next === NODE_B && NODE_B.next === NODE_A, hasPtr: ptr != null, hasBox: boxed != null };\n\
             }\n",
        );

        let cycle_a = make_item(
            "NODE_A",
            ItemKind::Static,
            "app",
            "app::NODE_A",
            Linkage::internal(),
            &["NODE_B"],
            "let NODE_A = {};\n",
        );
        let cycle_b = make_item(
            "NODE_B",
            ItemKind::Static,
            "app",
            "app::NODE_B",
            Linkage::internal(),
            &["NODE_A"],
            "let NODE_B = {};\nObject.assign(NODE_A, { next: NODE_B });\nObject.assign(NODE_B, { next: NODE_A });\n",
        );
        let dead_stub = make_item(
            "dead_stub$h0000000000000009",
            ItemKind::Fn,
            "generated",
            "stub for dead_stub",
            Linkage::internal(),
            &[],
            "function dead_stub$h0000000000000009() { throw new Error('unreachable'); }\n",
        );

        let (table, reachable) =
            build_table(vec![c_mul, s_counter, vtable, vtable_fn, alloc_fn, run_fn]);
        let layout = vec![
            FinalizedStep::Item(JsName::new("SCALE$h0000000000000001".to_owned())),
            FinalizedStep::Item(JsName::new("COUNTER$h0000000000000002".to_owned())),
            FinalizedStep::Cycle(vec![cycle_a, cycle_b]),
            FinalizedStep::Item(JsName::new("VTABLE$h0000000000000003".to_owned())),
            FinalizedStep::Item(JsName::new("__rust_alloc".to_owned())),
            FinalizedStep::Item(JsName::new("vtable_method$h0000000000000004".to_owned())),
            FinalizedStep::Item(JsName::new("run_demo".to_owned())),
        ];

        let dcx = Sink::new();
        let opts = dev_esm_opts(RuntimeDelivery::Inline, false);
        let out = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx,
            opts: &opts,
            sources: &BTreeMap::new(),
            table: &table,
            reachable: &reachable,
            stubs: &[dead_stub],
            layout: &layout,
            out_path: &out_path,
            test_main: None,
            use_client: false,
            caches: None,
        });
        assert_eq!(dcx.errors(), 0);
        assert_eq!(out.stats.total_partitions, 2);
        assert!(dir.join("prog.parts").join("runtime.mjs").is_file());
        assert!(dir.join("prog.parts").join("globals.mjs").is_file());

        fs::write(&out_path, &out.entry_js).expect("write entry");
        let runner = dir.join("run.mjs");
        fs::write(
            &runner,
            "import assert from 'node:assert';\n\
             import { run_demo } from './prog.mjs';\n\
             const r1 = run_demo(5);\n\
             assert.strictEqual(r1.scaled, 45);\n\
             assert.strictEqual(r1.cycleOk, true);\n\
             assert.strictEqual(r1.hasPtr, true);\n\
             assert.strictEqual(r1.hasBox, true);\n\
             const r2 = run_demo(1);\n\
             assert.strictEqual(r2.scaled, 48);\n\
             console.log('globals-rt-ok');\n",
        )
        .expect("write runner");
        assert_eq!(run_node(&runner).trim(), "globals-rt-ok");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn incremental_edit_only_rewrites_dirty_partition_and_preserves_untouched_mtimes() {
        let dir = temp_dir("incremental");
        let out_path = dir.join("inc.mjs");

        let make_program = |fn_a_body: &str| {
            let s_base = make_item(
                "BASE$h0000000000000001",
                ItemKind::Static,
                "app",
                "app::BASE",
                Linkage::internal(),
                &[],
                "let BASE$h0000000000000001 = [100];\n",
            );
            let fn_a = make_item(
                "part_a_fn",
                ItemKind::Fn,
                "crate_a",
                "crate_a::mod_a::part_a_fn",
                Linkage::internal(),
                &["__rt"],
                fn_a_body,
            );
            let fn_b = make_item(
                "part_b_fn",
                ItemKind::Fn,
                "crate_b",
                "crate_b::mod_b::part_b_fn",
                Linkage::internal(),
                &["BASE$h0000000000000001"],
                "function part_b_fn() {\n  return BASE$h0000000000000001[0] + 7;\n}\n",
            );
            let fn_c = make_item(
                "entry",
                ItemKind::Fn,
                "crate_c",
                "crate_c::api::entry",
                Linkage::exported(JsName::new("entry".to_owned())),
                &["part_a_fn", "part_b_fn"],
                "function entry() {\n  return part_a_fn() + part_b_fn();\n}\n",
            );
            let (table, reachable) = build_table(vec![s_base, fn_a, fn_b, fn_c]);
            let layout = vec![
                FinalizedStep::Item(JsName::new("BASE$h0000000000000001".to_owned())),
                FinalizedStep::Item(JsName::new("part_a_fn".to_owned())),
                FinalizedStep::Item(JsName::new("part_b_fn".to_owned())),
                FinalizedStep::Item(JsName::new("entry".to_owned())),
            ];
            (table, reachable, layout)
        };

        let opts = dev_esm_opts(RuntimeDelivery::Inline, false);
        let (table1, reach1, layout1) =
            make_program("function part_a_fn() {\n  void __rt.box;\n  return 10;\n}\n");
        let dcx1 = Sink::new();
        let out1 = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx1,
            opts: &opts,
            sources: &BTreeMap::new(),
            table: &table1,
            reachable: &reach1,
            stubs: &[],
            layout: &layout1,
            out_path: &out_path,
            test_main: None,
            use_client: false,
            caches: None,
        });
        assert_eq!(dcx1.errors(), 0);
        assert_eq!(out1.stats.total_partitions, 3);
        assert_eq!(out1.stats.written_partitions, 3);
        assert_eq!(out1.stats.unchanged_partitions, 0);
        fs::write(&out_path, &out1.entry_js).expect("write entry1");

        let parts_dir = dir.join("inc.parts");
        let part_a_file = parts_dir.join(partition_filename(&table1["part_a_fn"].partition_id()));
        let part_b_file = parts_dir.join(partition_filename(&table1["part_b_fn"].partition_id()));
        let part_c_file = parts_dir.join(partition_filename(&table1["entry"].partition_id()));
        let globals_file = parts_dir.join("globals.mjs");
        let runtime_file = parts_dir.join("runtime.mjs");

        // Backdate every emitted file by 120 seconds so any rewrite is unambiguously detectable.
        let mtime_a_before = backdate_mtime(&part_a_file, 120);
        let mtime_b_before = backdate_mtime(&part_b_file, 120);
        let mtime_c_before = backdate_mtime(&part_c_file, 120);
        let mtime_globals_before = backdate_mtime(&globals_file, 120);
        let mtime_runtime_before = backdate_mtime(&runtime_file, 120);
        let content_b_before = fs::read_to_string(&part_b_file).expect("read b");

        // Run 2: edit ONLY `part_a_fn` in `crate_a`.
        let (table2, reach2, layout2) =
            make_program("function part_a_fn() {\n  void __rt.box;\n  return 42;\n}\n");
        let dcx2 = Sink::new();
        let out2 = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx2,
            opts: &opts,
            sources: &BTreeMap::new(),
            table: &table2,
            reachable: &reach2,
            stubs: &[],
            layout: &layout2,
            out_path: &out_path,
            test_main: None,
            use_client: false,
            caches: None,
        });
        assert_eq!(dcx2.errors(), 0);
        assert_eq!(out2.stats.total_partitions, 3);
        assert_eq!(out2.stats.written_partitions, 1);
        assert_eq!(out2.stats.unchanged_partitions, 2);
        fs::write(&out_path, &out2.entry_js).expect("write entry2");

        // Dirty partition WAS rewritten; untouched partitions + globals + runtime kept exact mtime.
        assert!(
            fs::metadata(&part_a_file)
                .expect("meta a")
                .modified()
                .expect("mtime a")
                > mtime_a_before
        );
        assert_eq!(
            fs::metadata(&part_b_file)
                .expect("meta b")
                .modified()
                .expect("mtime b"),
            mtime_b_before
        );
        assert_eq!(
            fs::metadata(&part_c_file)
                .expect("meta c")
                .modified()
                .expect("mtime c"),
            mtime_c_before
        );
        assert_eq!(
            fs::metadata(&globals_file)
                .expect("meta globals")
                .modified()
                .expect("mtime globals"),
            mtime_globals_before
        );
        assert_eq!(
            fs::metadata(&runtime_file)
                .expect("meta runtime")
                .modified()
                .expect("mtime runtime"),
            mtime_runtime_before
        );
        assert_eq!(
            fs::read_to_string(&part_b_file).expect("read b after"),
            content_b_before
        );

        let runner = dir.join("run.mjs");
        fs::write(
            &runner,
            "import assert from 'node:assert';\n\
             import { entry } from './inc.mjs';\n\
             assert.strictEqual(entry(), 149);\n\
             console.log('inc-ok');\n",
        )
        .expect("write runner");
        assert_eq!(run_node(&runner).trim(), "inc-ok");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn source_maps_are_valid_and_only_rewritten_for_dirty_partitions() {
        let dir = temp_dir("sourcemaps");
        let out_path = dir.join("mapped.mjs");

        let mut sources = BTreeMap::new();
        sources.insert(
            "src/a.rs".to_owned(),
            "pub fn alpha() -> i32 { 1 }\n".to_owned(),
        );
        sources.insert(
            "src/b.rs".to_owned(),
            "pub fn beta() -> i32 { 2 }\n".to_owned(),
        );

        let make_mapped = |alpha_js: &str| {
            let mut fn_a = make_item(
                "alpha",
                ItemKind::Fn,
                "crate_a",
                "crate_a::alpha",
                Linkage::exported(JsName::new("alpha".to_owned())),
                &["beta"],
                alpha_js,
            );
            fn_a.map = ItemMap {
                sources: vec!["src/a.rs".to_owned()],
                names: vec!["alpha".to_owned()],
                segments: vec![MapSegment {
                    line: 0,
                    col: 0,
                    source: 0,
                    src_line: 1,
                    src_col: 0,
                    name: Some(0),
                }],
            };

            let mut fn_b = make_item(
                "beta",
                ItemKind::Fn,
                "crate_b",
                "crate_b::beta",
                Linkage::internal(),
                &[],
                "function beta() {\n  return 2;\n}\n",
            );
            fn_b.map = ItemMap {
                sources: vec!["src/b.rs".to_owned()],
                names: vec!["beta".to_owned()],
                segments: vec![MapSegment {
                    line: 0,
                    col: 0,
                    source: 0,
                    src_line: 1,
                    src_col: 0,
                    name: Some(0),
                }],
            };

            let (table, reachable) = build_table(vec![fn_a, fn_b]);
            let layout = vec![
                FinalizedStep::Item(JsName::new("alpha".to_owned())),
                FinalizedStep::Item(JsName::new("beta".to_owned())),
            ];
            (table, reachable, layout)
        };

        let opts_sm = dev_esm_opts(RuntimeDelivery::None, true);
        let (table1, reach1, layout1) =
            make_mapped("function alpha() {\n  return beta() + 1;\n}\n");
        let dcx1 = Sink::new();
        let out1 = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx1,
            opts: &opts_sm,
            sources: &sources,
            table: &table1,
            reachable: &reach1,
            stubs: &[],
            layout: &layout1,
            out_path: &out_path,
            test_main: None,
            use_client: false,
            caches: None,
        });
        assert_eq!(dcx1.errors(), 0);
        assert_eq!(out1.stats.written_partitions, 2);

        let parts_dir = dir.join("mapped.parts");
        let file_a = partition_filename(&table1["alpha"].partition_id());
        let file_b = partition_filename(&table1["beta"].partition_id());
        let path_a = parts_dir.join(&file_a);
        let map_a = parts_dir.join(format!("{file_a}.map"));
        let path_b = parts_dir.join(&file_b);
        let map_b = parts_dir.join(format!("{file_b}.map"));

        assert!(map_a.is_file());
        assert!(map_b.is_file());

        let js_a = fs::read_to_string(&path_a).expect("read a");
        assert!(js_a.contains(&format!("//# sourceMappingURL={file_a}.map\n")));
        let map_a_json: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&map_a).expect("read map a"))
                .expect("valid v3 source map JSON");
        assert_eq!(map_a_json["version"], 3);
        assert_eq!(map_a_json["file"], file_a);
        assert!(map_a_json["sources"]
            .as_array()
            .expect("sources array")
            .iter()
            .any(|s| s == "src/a.rs"));
        // Line 0 = hash header (GENERATED), line 1 = import `{ beta }` (GENERATED),
        // line 2 = `function alpha() {` (source 1 = `src/a.rs`, line 0, col 0, name 0 = `alpha`).
        let mappings = map_a_json["mappings"].as_str().expect("mappings string");
        let mapped_lines: Vec<&str> = mappings.split(';').collect();
        assert!(
            mapped_lines.len() >= 3
                && mapped_lines[0] == "AAAA"
                && mapped_lines[1] == "AAAA"
                && mapped_lines[2] == "ACAAA",
            "expected `function alpha` mapped on 0-based line 2 (after hash header + import): {mappings}"
        );

        let mtime_a_js = backdate_mtime(&path_a, 120);
        let mtime_a_map = backdate_mtime(&map_a, 120);
        let mtime_b_js = backdate_mtime(&path_b, 120);
        let mtime_b_map = backdate_mtime(&map_b, 120);

        // Modify only alpha -> only file_a and file_a.map should be rewritten.
        let (table2, reach2, layout2) =
            make_mapped("function alpha() {\n  return beta() + 99;\n}\n");
        let dcx2 = Sink::new();
        let out2 = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx2,
            opts: &opts_sm,
            sources: &sources,
            table: &table2,
            reachable: &reach2,
            stubs: &[],
            layout: &layout2,
            out_path: &out_path,
            test_main: None,
            use_client: false,
            caches: None,
        });
        assert_eq!(dcx2.errors(), 0);
        assert_eq!(out2.stats.written_partitions, 1);
        assert_eq!(out2.stats.unchanged_partitions, 1);

        assert!(fs::metadata(&path_a).unwrap().modified().unwrap() > mtime_a_js);
        assert!(fs::metadata(&map_a).unwrap().modified().unwrap() > mtime_a_map);
        assert_eq!(
            fs::metadata(&path_b).unwrap().modified().unwrap(),
            mtime_b_js
        );
        assert_eq!(
            fs::metadata(&map_b).unwrap().modified().unwrap(),
            mtime_b_map
        );

        // Turning source_map off rewrites files without sourceMappingURL and removes stale `.map`s.
        let opts_no_sm = dev_esm_opts(RuntimeDelivery::None, false);
        let dcx3 = Sink::new();
        let out3 = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx3,
            opts: &opts_no_sm,
            sources: &sources,
            table: &table2,
            reachable: &reach2,
            stubs: &[],
            layout: &layout2,
            out_path: &out_path,
            test_main: None,
            use_client: false,
            caches: None,
        });
        assert_eq!(dcx3.errors(), 0);
        assert_eq!(out3.stats.written_partitions, 2);
        assert!(!map_a.exists());
        assert!(!map_b.exists());
        assert!(!fs::read_to_string(&path_a)
            .expect("read a")
            .contains("sourceMappingURL"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn edge_cases_imports_mutated_static_classes_default_test_main_and_stale_cleanup() {
        let dir = temp_dir("edge-cases");
        let out_path = dir.join("edge.mjs");

        // External host module sitting beside `edge.mjs`.
        fs::write(
            dir.join("host_ext.mjs"),
            "export function hostGreet(who) { return 'hello ' + who; }\n",
        )
        .expect("write host_ext");
        // Lazy dynamic-import target sitting beside `edge.mjs`.
        fs::write(dir.join("lazy_mod.mjs"), "export const magic = 777;\n").expect("write lazy_mod");

        let ext_import = make_item(
            "$__ext_hostGreet",
            ItemKind::Import,
            "app",
            "./host_ext.mjs",
            Linkage::fixed(JsName::new("$__ext_hostGreet".to_owned())),
            &[],
            "import { hostGreet as $__ext_hostGreet } from \"./host_ext.mjs\";\n",
        );

        // Direct mutable scalar static register (like `i64_pair`'s `$__mires_i64_hi`) written by
        // a function and read by another partition: writer must be co-located in `globals.mjs`
        // so ESM read-only imports never throw TypeError!
        let mut_reg = make_item(
            "$__mut_reg",
            ItemKind::Static,
            "generated",
            "mut_reg",
            Linkage::internal(),
            &[],
            "let $__mut_reg = 0;\n",
        );
        let mut_writer = make_item(
            "set_reg",
            ItemKind::Fn,
            "crate_writer",
            "crate_writer::set_reg",
            Linkage::internal(),
            &["$__mut_reg"],
            "function set_reg(v) {\n  $__mut_reg = v;\n}\n",
        );
        let mut_reader = make_item(
            "use_reg_and_ext",
            ItemKind::Fn,
            "crate_reader",
            "crate_reader::use_reg_and_ext",
            Linkage::exported(JsName::new("use_reg_and_ext".to_owned())),
            &["set_reg", "$__mut_reg", "$__ext_hostGreet"],
            "export function use_reg_and_ext(who) {\n  set_reg(123);\n  return $__ext_hostGreet(who) + ':' + $__mut_reg;\n}\n",
        );
        let dyn_loader = make_item(
            "load_lazy",
            ItemKind::Fn,
            "crate_dyn",
            "crate_dyn::load_lazy",
            Linkage::exported(JsName::new("load_lazy".to_owned())),
            &[],
            "async function load_lazy() {\n  const m = await import(\"./lazy_mod.mjs\");\n  return m.magic;\n}\n",
        );

        // Synthesized ES6 class (`#[js_export] impl Boxed`) + default export.
        let wire_cls = try_encode_default_export("Boxed").unwrap();
        let ctor_sym = try_encode_class_export(&wire_cls, ClassExportOp::Ctor).unwrap();
        let val_sym = try_encode_class_export(&wire_cls, ClassExportOp::Method("value")).unwrap();
        let drop_sym = try_encode_class_export(&wire_cls, ClassExportOp::Drop).unwrap();
        let cls_ctor = make_item(
            &ctor_sym,
            ItemKind::Fn,
            "crate_cls",
            "crate_cls::Boxed::new",
            Linkage::exported(JsName::new(ctor_sym.clone())),
            &[],
            &format!("function {ctor_sym}(v) {{ return {{ v }}; }}\n"),
        );
        let cls_val = make_item(
            &val_sym,
            ItemKind::Fn,
            "crate_cls",
            "crate_cls::Boxed::value",
            Linkage::exported(JsName::new(val_sym.clone())),
            &[],
            &format!("function {val_sym}(p) {{ return p.v; }}\n"),
        );
        let cls_drop = make_item(
            &drop_sym,
            ItemKind::Fn,
            "crate_cls",
            "crate_cls::Boxed::drop",
            Linkage::exported(JsName::new(drop_sym.clone())),
            &[],
            &format!("function {drop_sym}(p) {{ p.v = -1; }}\n"),
        );

        let test_harness = make_item(
            "my_test_main$h0000000000000005",
            ItemKind::Fn,
            "crate_test",
            "crate_test::main",
            Linkage::fixed(JsName::new("my_test_main$h0000000000000005".to_owned())),
            &["use_reg_and_ext"],
            "function my_test_main$h0000000000000005() {\n  return use_reg_and_ext('test');\n}\n",
        );

        let stale_part = dir.join("edge.parts").join("p_removed_crate_00.mjs");
        fs::create_dir_all(dir.join("edge.parts")).expect("create parts dir");
        fs::write(&stale_part, "// stale\n").expect("write stale");

        let (table, reachable) = build_table(vec![
            ext_import,
            mut_reg,
            mut_writer,
            mut_reader,
            dyn_loader,
            cls_ctor,
            cls_val,
            cls_drop,
            test_harness,
        ]);
        let ordered: Vec<&EmittedItem> = reachable.iter().map(|n| &table[n]).collect();
        let layout = layout_for(&ordered);

        let dcx = Sink::new();
        let opts = dev_esm_opts(RuntimeDelivery::None, false);
        let out = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx,
            opts: &opts,
            sources: &BTreeMap::new(),
            table: &table,
            reachable: &reachable,
            stubs: &[],
            layout: &layout,
            out_path: &out_path,
            test_main: Some("my_test_main$h0000000000000005"),
            use_client: false,
            caches: None,
        });
        assert_eq!(dcx.errors(), 0);
        // Stale file must be removed cleanly.
        assert!(!stale_part.exists());

        fs::write(&out_path, &out.entry_js).expect("write edge.mjs");
        let runner = dir.join("run.mjs");
        fs::write(
            &runner,
            "import assert from 'node:assert';\n\
             import Boxed, { use_reg_and_ext, load_lazy, main } from './edge.mjs';\n\
             assert.strictEqual(use_reg_and_ext('world'), 'hello world:123');\n\
             assert.strictEqual(await load_lazy(), 777);\n\
             assert.strictEqual(main(), 'hello test:123');\n\
             const b = new Boxed(55);\n\
             assert.strictEqual(b.value(), 55);\n\
             b.free();\n\
             console.log('edge-ok');\n",
        )
        .expect("write runner");
        assert_eq!(run_node(&runner).trim(), "edge-ok");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn external_runtime_mode_reexports_rebased_shim_and_skips_synthetic_rt_import() {
        let dir = temp_dir("ext-rt");
        let out_path = dir.join("app.mjs");

        fs::write(
            dir.join("custom_shim.mjs"),
            "export function custom_add(a, b) { return a + b + 100; }\n",
        )
        .expect("write custom shim");

        let opts = dev_esm_opts(
            RuntimeDelivery::External {
                shim_module: "./custom_shim.mjs".to_owned(),
            },
            false,
        );
        let rt_import = EmittedItem::from_link_item(
            super::super::emit::shim_import(&opts, "./custom_shim.mjs"),
            &super::super::partition::CguPartitionMap::default(),
        );
        let entry_fn = make_item(
            "run_ext",
            ItemKind::Fn,
            "app",
            "app::run_ext",
            Linkage::exported(JsName::new("run_ext".to_owned())),
            &["__rt"],
            "function run_ext(a, b) {\n  return __rt.custom_add(a, b);\n}\n",
        );

        let (table, reachable) = build_table(vec![rt_import, entry_fn]);
        let ordered: Vec<&EmittedItem> = reachable.iter().map(|n| &table[n]).collect();
        let layout = layout_for(&ordered);

        let dcx = Sink::new();
        let out = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx,
            opts: &opts,
            sources: &BTreeMap::new(),
            table: &table,
            reachable: &reachable,
            stubs: &[],
            layout: &layout,
            out_path: &out_path,
            test_main: None,
            use_client: false,
            caches: None,
        });
        assert_eq!(dcx.errors(), 0);
        // Synthetic `__rt` import must not force a `globals.mjs` file.
        assert!(!dir.join("app.parts").join("globals.mjs").exists());
        let rt_js =
            fs::read_to_string(dir.join("app.parts").join("runtime.mjs")).expect("read runtime");
        assert!(rt_js.contains("export * from \"../custom_shim.mjs\";\n"));

        fs::write(&out_path, &out.entry_js).expect("write entry");
        let runner = dir.join("run.mjs");
        fs::write(
            &runner,
            "import assert from 'node:assert';\n\
             import { run_ext } from './app.mjs';\n\
             assert.strictEqual(run_ext(4, 5), 109);\n\
             console.log('ext-rt-ok');\n",
        )
        .expect("write runner");
        assert_eq!(run_node(&runner).trim(), "ext-rt-ok");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lexical_discovery_non_hoisted_fn_default_fn_globals_only_and_multi_bin_isolation() {
        let dir = temp_dir("multi-bin");
        let bin_a = dir.join("bin_a.mjs");
        let bin_b = dir.join("bin_b.mjs");

        // `refs` deliberately left empty to prove lexical discovery catches synthesized helpers
        // (`bi$0`, non-hoisted `Fn` items, and cross-partition calls).
        let bi_const = make_item(
            "bi$0",
            ItemKind::Const,
            "generated",
            "BigInt 42",
            Linkage::internal(),
            &[],
            "const bi$0 = 42;\n",
        );
        let arrow_fn = make_item(
            "arrow_helper",
            ItemKind::Fn,
            "crate_arrow",
            "crate_arrow::arrow_helper",
            Linkage::internal(),
            &[],
            "const arrow_helper = (x) => x + bi$0;\n",
        );
        let def_sym = try_encode_default_export("greet").unwrap();
        let def_fn = make_item(
            &def_sym,
            ItemKind::Fn,
            "crate_def",
            "crate_def::greet",
            Linkage::exported(JsName::new(def_sym.clone())),
            &[],
            &format!("function {def_sym}(x) {{ return arrow_helper(x); }}\n"),
        );

        let (table_a, reach_a) = build_table(vec![bi_const, arrow_fn, def_fn]);
        let ordered_a: Vec<&EmittedItem> = reach_a.iter().map(|n| &table_a[n]).collect();
        let layout_a = layout_for(&ordered_a);
        let opts = dev_esm_opts(RuntimeDelivery::None, false);

        let dcx_a = Sink::new();
        let out_a = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx_a,
            opts: &opts,
            sources: &BTreeMap::new(),
            table: &table_a,
            reachable: &reach_a,
            stubs: &[],
            layout: &layout_a,
            out_path: &bin_a,
            test_main: None,
            use_client: false,
            caches: None,
        });
        assert_eq!(dcx_a.errors(), 0);
        // `arrow_helper` is non-hoisted so only `def_fn` lands in a partition.
        assert_eq!(out_a.stats.total_partitions, 1);
        fs::write(&bin_a, &out_a.entry_js).expect("write bin_a");

        // Second binary in the same dir: globals-only with side effect and 0 exports.
        let side_effect = make_item(
            "INIT_MARK",
            ItemKind::Static,
            "crate_b",
            "crate_b::INIT_MARK",
            Linkage::rooted(JsName::new("INIT_MARK".to_owned())),
            &[],
            "let INIT_MARK = (globalThis.__mires_side_effect = 'ran');\n",
        );
        let (table_b, reach_b) = build_table(vec![side_effect]);
        let ordered_b: Vec<&EmittedItem> = reach_b.iter().map(|n| &table_b[n]).collect();
        let layout_b = layout_for(&ordered_b);
        let dcx_b = Sink::new();
        let out_b = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx_b,
            opts: &opts,
            sources: &BTreeMap::new(),
            table: &table_b,
            reachable: &reach_b,
            stubs: &[],
            layout: &layout_b,
            out_path: &bin_b,
            test_main: None,
            use_client: false,
            caches: None,
        });
        assert_eq!(dcx_b.errors(), 0);
        assert!(dir.join("bin_a.parts").is_dir());
        assert!(dir.join("bin_b.parts").is_dir());
        fs::write(&bin_b, &out_b.entry_js).expect("write bin_b");

        let runner = dir.join("run.mjs");
        fs::write(
            &runner,
            "import assert from 'node:assert';\n\
             import greet from './bin_a.mjs';\n\
             import './bin_b.mjs';\n\
             assert.strictEqual(greet(8), 50);\n\
             assert.strictEqual(globalThis.__mires_side_effect, 'ran');\n\
             console.log('multi-ok');\n",
        )
        .expect("write runner");
        assert_eq!(run_node(&runner).trim(), "multi-ok");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn partition_filenames_avoid_case_collisions_and_inline_reports_unknown_rt_members() {
        let mut groups: BTreeMap<PartitionId, Vec<usize>> = BTreeMap::new();
        let p_clean = PartitionId {
            crate_name: "sqlparser".to_owned(),
            bucket: 3,
        };
        let p_upper = PartitionId {
            crate_name: "SqlParser".to_owned(),
            bucket: 3,
        };
        let p_dash = PartitionId {
            crate_name: "sql-parser".to_owned(),
            bucket: 3,
        };
        let p_empty = PartitionId {
            crate_name: String::new(),
            bucket: 0,
        };
        let p_cgu = PartitionId {
            crate_name: "sqlparser".to_owned(),
            bucket: 0x80ab_cdef,
        };
        groups.insert(p_clean.clone(), vec![0]);
        groups.insert(p_upper, vec![1]);
        groups.insert(p_dash, vec![2]);
        groups.insert(p_empty, vec![3]);
        groups.insert(p_cgu.clone(), vec![4]);

        let names = assign_partition_filenames(&groups);
        assert_eq!(names[&p_clean], "p_sqlparser_03.mjs");
        assert_eq!(names[&p_cgu], "p_sqlparser_80abcdef.mjs");
        let lower_unique: BTreeSet<String> = names
            .values()
            .map(|name| name.to_ascii_lowercase())
            .collect();
        assert_eq!(lower_unique.len(), names.len());

        // Unknown external runtime helper under Inline mode reports a diagnostic error.
        let dir = temp_dir("rt-diag");
        let out_path = dir.join("diag.mjs");
        let bad_fn = make_item(
            "calls_missing_rt",
            ItemKind::Fn,
            "app",
            "app::calls_missing_rt",
            Linkage::exported(JsName::new("calls_missing_rt".to_owned())),
            &["__rt"],
            "function calls_missing_rt() { return __rt.not_a_canonical_helper(); }\n",
        );
        let (table, reachable) = build_table(vec![bad_fn]);
        let layout = vec![FinalizedStep::Item(JsName::new(
            "calls_missing_rt".to_owned(),
        ))];
        let dcx = Sink::new();
        let opts = dev_esm_opts(RuntimeDelivery::Inline, false);
        let _ = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx,
            opts: &opts,
            sources: &BTreeMap::new(),
            table: &table,
            reachable: &reachable,
            stubs: &[],
            layout: &layout,
            out_path: &out_path,
            test_main: None,
            use_client: false,
            caches: None,
        });
        assert!(dcx.errors() >= 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn precomputed_lex_facts_match_live_scan_and_written_cache_fails_closed() {
        use crate::link::partition::cache::ItemLexFacts;

        let dir = temp_dir("lex-facts-and-written-cache");
        let out_live = dir.join("live.mjs");
        let out_cached = dir.join("cached.mjs");

        let make_prog = |with_facts: bool| {
            let mut_reg = make_item(
                "$__reg",
                ItemKind::Static,
                "generated",
                "reg",
                Linkage::internal(),
                &[],
                "let $__reg = 0;\n",
            );
            let mut writer = make_item(
                "write_reg",
                ItemKind::Fn,
                "crate_w",
                "crate_w::write_reg",
                Linkage::internal(),
                &["$__reg"],
                "function write_reg(v) {\n  $__reg = v;\n}\n",
            );
            writer.has_jir_summary = true;
            let mut reader = make_item(
                "read_reg",
                ItemKind::Fn,
                "crate_r",
                "crate_r::read_reg",
                Linkage::exported(JsName::new("read_reg".to_owned())),
                &["write_reg", "$__reg", "__rt"],
                "export function read_reg(v) {\n  write_reg(v);\n  return __rt.box($__reg);\n}\n",
            );
            reader.has_jir_summary = true;
            let mut items = vec![mut_reg, writer, reader];
            if with_facts {
                for item in &mut items {
                    item.lex_facts = Some(ItemLexFacts::compute(
                        item.name.as_str(),
                        &item.js,
                        &item.refs,
                    ));
                }
            }
            let (table, reachable) = build_table(items);
            let layout = vec![
                FinalizedStep::Item(JsName::new("$__reg".to_owned())),
                FinalizedStep::Item(JsName::new("write_reg".to_owned())),
                FinalizedStep::Item(JsName::new("read_reg".to_owned())),
            ];
            (table, reachable, layout)
        };

        let opts = dev_esm_opts(RuntimeDelivery::Inline, true);
        let caches = crate::daemon::LinkCaches::new();

        // 1. Compare live scan (`lex_facts: None`) vs precomputed (`lex_facts: Some`).
        let (table_live, reach_live, layout_live) = make_prog(false);
        let dcx_live = Sink::new();
        let res_live = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx_live,
            opts: &opts,
            sources: &BTreeMap::new(),
            table: &table_live,
            reachable: &reach_live,
            stubs: &[],
            layout: &layout_live,
            out_path: &out_live,
            test_main: None,
            use_client: false,
            caches: None,
        });
        assert_eq!(dcx_live.errors(), 0);

        let (table_cached, reach_cached, layout_cached) = make_prog(true);
        let dcx_cached = Sink::new();
        let res_cached = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx_cached,
            opts: &opts,
            sources: &BTreeMap::new(),
            table: &table_cached,
            reachable: &reach_cached,
            stubs: &[],
            layout: &layout_cached,
            out_path: &out_cached,
            test_main: None,
            use_client: false,
            caches: Some(&caches),
        });
        assert_eq!(dcx_cached.errors(), 0);
        assert_eq!(res_cached.stats, res_live.stats);
        assert_eq!(
            res_cached
                .entry_js
                .replace("cached.parts", "live.parts")
                .replace("cached", "live"),
            res_live.entry_js
        );
        // `write_reg` directly reassigns `$__reg`, so both runs place it in `globals.mjs`
        // (leaving only `read_reg` in a partition).
        assert_eq!(res_cached.stats.total_partitions, 1);

        // 2. Second identical run with `caches`: hits `dev_esm_written` in RAM without reopening.
        let parts_dir = dir.join("cached.parts");
        let part_file =
            parts_dir.join(partition_filename(&table_cached["read_reg"].partition_id()));
        let map_file = parts_dir.join(format!(
            "{}.map",
            partition_filename(&table_cached["read_reg"].partition_id())
        ));
        let stats_before = caches.dev_esm_written.stats();
        assert_eq!(stats_before.hits, 0);
        let dcx_warm = Sink::new();
        let res_warm = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx_warm,
            opts: &opts,
            sources: &BTreeMap::new(),
            table: &table_cached,
            reachable: &reach_cached,
            stubs: &[],
            layout: &layout_cached,
            out_path: &out_cached,
            test_main: None,
            use_client: false,
            caches: Some(&caches),
        });
        assert_eq!(dcx_warm.errors(), 0);
        assert_eq!(res_warm.stats.written_partitions, 0);
        assert_eq!(res_warm.stats.unchanged_partitions, 1);
        assert!(
            caches.dev_esm_written.stats().hits >= 3,
            "expected hits for runtime.mjs, globals.mjs, and partition file"
        );

        // 3. External edit to partition file changes its FileStamp -> cache fails closed and rewrites.
        fs::write(&part_file, "// externally corrupted\n").expect("corrupt part file");
        let dcx_corrupt = Sink::new();
        let res_corrupt = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx_corrupt,
            opts: &opts,
            sources: &BTreeMap::new(),
            table: &table_cached,
            reachable: &reach_cached,
            stubs: &[],
            layout: &layout_cached,
            out_path: &out_cached,
            test_main: None,
            use_client: false,
            caches: Some(&caches),
        });
        assert_eq!(dcx_corrupt.errors(), 0);
        assert_eq!(res_corrupt.stats.written_partitions, 1);
        assert!(fs::read_to_string(&part_file)
            .expect("read restored part")
            .contains("export function read_reg"));

        // 4. Deleting the `.mjs.map` sidecar forces rewrite even though `.mjs` stamp is unchanged.
        fs::remove_file(&map_file).expect("remove map file");
        let dcx_nomap = Sink::new();
        let res_nomap = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx_nomap,
            opts: &opts,
            sources: &BTreeMap::new(),
            table: &table_cached,
            reachable: &reach_cached,
            stubs: &[],
            layout: &layout_cached,
            out_path: &out_cached,
            test_main: None,
            use_client: false,
            caches: Some(&caches),
        });
        assert_eq!(dcx_nomap.errors(), 0);
        assert_eq!(res_nomap.stats.written_partitions, 1);
        assert!(map_file.is_file());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn emitted_item_partition_bucket_uses_stable_32_buckets_ignoring_cgu() {
        let mut a = make_item(
            "alpha_fn",
            ItemKind::Fn,
            "leaf",
            "leaf::m::alpha_fn",
            Linkage::internal(),
            &[],
            "function alpha_fn() { return 1; }\n",
        );
        a.cgu_bucket = Some(0x8000_0001);
        let mut b = a.clone();
        b.cgu_bucket = Some(0x8000_0007);

        let expected = super::super::partition::stable_item_bucket(
            "leaf",
            "alpha_fn",
            super::super::partition::DEV_ESM_PARTITION_BUCKETS,
        );
        assert_eq!(a.partition_bucket(), expected);
        assert_eq!(b.partition_bucket(), expected);
        assert!(expected < 32);
        assert_eq!(expected & 0x8000_0000, 0);
    }

    #[test]
    fn scan_item_fast_path_detects_global_this_rt_without_bare_rt_ref() {
        let dir = temp_dir("global-this-rt-fast-path");
        let out_path = dir.join("app.mjs");

        // Verified JIR function (`has_jir_summary = true`, `lex_facts = None`) referencing
        // `globalThis.__rt` without bare `__rt` in `refs`.
        let mut item = make_item(
            "read_global_rt",
            ItemKind::Fn,
            "app",
            "app::read_global_rt",
            Linkage::exported(JsName::new("read_global_rt".to_owned())),
            &["globalThis"],
            "function read_global_rt() { return globalThis.__rt.box(7); }\n",
        );
        item.has_jir_summary = true;
        let part_file_name = partition_filename(&item.partition_id());
        let (table, reachable) = build_table(vec![item]);
        let layout = vec![FinalizedStep::Item(JsName::new(
            "read_global_rt".to_owned(),
        ))];

        let dcx = Sink::new();
        let opts = dev_esm_opts(RuntimeDelivery::Inline, false);
        let _ = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx,
            opts: &opts,
            sources: &BTreeMap::new(),
            table: &table,
            reachable: &reachable,
            stubs: &[],
            layout: &layout,
            out_path: &out_path,
            test_main: None,
            use_client: false,
            caches: None,
        });
        assert_eq!(dcx.errors(), 0);

        let parts_dir = dir.join("app.parts");
        assert!(
            parts_dir.join("runtime.mjs").is_file(),
            "globalThis.__rt usage must emit runtime.mjs"
        );
        let part_js = fs::read_to_string(parts_dir.join(part_file_name)).expect("read part file");
        assert!(
            part_js.contains("import * as __rt from \"./runtime.mjs\";"),
            "partition using globalThis.__rt must import runtime.mjs: {part_js}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn switching_to_runtime_mode_none_removes_stale_runtime_mjs_and_evicts_cache() {
        let dir = temp_dir("runtime-none-stale-cleanup");
        let out_path = dir.join("app.mjs");
        let parts_dir = dir.join("app.parts");
        let runtime_path = parts_dir.join("runtime.mjs");

        let item = make_item(
            "uses_box",
            ItemKind::Fn,
            "app",
            "app::uses_box",
            Linkage::exported(JsName::new("uses_box".to_owned())),
            &["__rt"],
            "function uses_box(v) { return __rt.box(v); }\n",
        );
        let part_file_name = partition_filename(&item.partition_id());
        let (table, reachable) = build_table(vec![item]);
        let layout = vec![FinalizedStep::Item(JsName::new("uses_box".to_owned()))];
        let caches = crate::daemon::LinkCaches::new();

        // 1. Emit under Inline mode -> creates `.parts/runtime.mjs` and caches its stamp.
        let dcx1 = Sink::new();
        let opts_inline = dev_esm_opts(RuntimeDelivery::Inline, false);
        let _ = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx1,
            opts: &opts_inline,
            sources: &BTreeMap::new(),
            table: &table,
            reachable: &reachable,
            stubs: &[],
            layout: &layout,
            out_path: &out_path,
            test_main: None,
            use_client: false,
            caches: Some(&caches),
        });
        assert_eq!(dcx1.errors(), 0);
        assert!(runtime_path.is_file());

        // 2. Switch to RuntimeDelivery::None -> must remove stale `.parts/runtime.mjs` and stop
        //    importing it from partitions.
        let dcx2 = Sink::new();
        let opts_none = dev_esm_opts(RuntimeDelivery::None, false);
        let _ = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx2,
            opts: &opts_none,
            sources: &BTreeMap::new(),
            table: &table,
            reachable: &reachable,
            stubs: &[],
            layout: &layout,
            out_path: &out_path,
            test_main: None,
            use_client: false,
            caches: Some(&caches),
        });
        assert_eq!(dcx2.errors(), 0);
        assert!(
            !runtime_path.exists(),
            "switching to RuntimeMode::None must delete stale .parts/runtime.mjs"
        );
        let part_js = fs::read_to_string(parts_dir.join(&part_file_name)).expect("read part");
        assert!(!part_js.contains("./runtime.mjs"));

        // 3. Also verify direct `write_runtime_module` under `RuntimeMode::None` removes stale file.
        fs::write(&runtime_path, "// stale\n").expect("write stale runtime");
        let dcx3 = Sink::new();
        write_runtime_module(
            &dcx3,
            &opts_none,
            &parts_dir,
            None,
            None,
            Some(&caches.dev_esm_written),
        );
        assert_eq!(dcx3.errors(), 0);
        assert!(!runtime_path.exists());

        // 4. Switching back to Inline recreates `.parts/runtime.mjs` cleanly.
        let dcx4 = Sink::new();
        let _ = emit_dev_esm(DevEsmEmitInput {
            dcx: &dcx4,
            opts: &opts_inline,
            sources: &BTreeMap::new(),
            table: &table,
            reachable: &reachable,
            stubs: &[],
            layout: &layout,
            out_path: &out_path,
            test_main: None,
            use_client: false,
            caches: Some(&caches),
        });
        assert_eq!(dcx4.errors(), 0);
        assert!(runtime_path.is_file());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dev_runtime_devtools_formatters_align_with_profile_and_optimization() {
        let dir = temp_dir("runtime-devtools-alignment");
        let item = make_item(
            "uses_box",
            ItemKind::Fn,
            "app",
            "app::uses_box",
            Linkage::exported(JsName::new("uses_box".to_owned())),
            &["__rt"],
            "function uses_box(v) { return __rt.box(v); }\n",
        );
        let (table, reachable) = build_table(vec![item]);
        let layout = vec![FinalizedStep::Item(JsName::new("uses_box".to_owned()))];

        let emit_runtime_text = |tag: &str, opts: &Opts| -> String {
            let out_path = dir.join(format!("{tag}.mjs"));
            let dcx = Sink::new();
            let _ = emit_dev_esm(DevEsmEmitInput {
                dcx: &dcx,
                opts,
                sources: &BTreeMap::new(),
                table: &table,
                reachable: &reachable,
                stubs: &[],
                layout: &layout,
                out_path: &out_path,
                test_main: None,
                use_client: false,
                caches: None,
            });
            assert_eq!(dcx.errors(), 0, "{tag}: unexpected errors");
            fs::read_to_string(dir.join(format!("{tag}.parts")).join("runtime.mjs"))
                .expect("read runtime.mjs")
        };

        // Unoptimized Profile::Dev -> includes DevTools custom formatters (matching emit/runtime.rs).
        let dev_unopt = dev_esm_opts(RuntimeDelivery::Inline, false)
            .with_profile(Some(crate::opts::Profile::Dev));
        let rt_dev_unopt = emit_runtime_text("dev_unopt", &dev_unopt);
        assert!(
            rt_dev_unopt.contains("devtoolsFormatters"),
            "unoptimized Dev profile must include devtoolsFormatters"
        );

        // Optimized Profile::Dev -> omits DevTools formatters.
        let dev_opt = dev_esm_opts(RuntimeDelivery::Inline, false)
            .with_profile(Some(crate::opts::Profile::Dev))
            .with_optimized();
        let rt_dev_opt = emit_runtime_text("dev_opt", &dev_opt);
        assert!(
            !rt_dev_opt.contains("devtoolsFormatters"),
            "optimized Dev profile must omit devtoolsFormatters"
        );

        // Release / no profile -> omits DevTools formatters.
        let no_profile = dev_esm_opts(RuntimeDelivery::Inline, false);
        let rt_plain = emit_runtime_text("no_profile", &no_profile);
        assert!(
            !rt_plain.contains("devtoolsFormatters"),
            "default (non-Dev) profile must omit devtoolsFormatters"
        );

        // Cached digests differ cleanly between DevTools-enabled and plain runtimes.
        assert_ne!(
            cached_full_dev_runtime(true).0,
            cached_full_dev_runtime(false).0
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
