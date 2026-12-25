//! Multi-chunk partitioning, attribute-discovered chunk resolution, and cross-chunk wiring.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;

use mires_jsast::artifact::{ArtifactManifest, ArtifactPath, Entry, EntryKind};
use mires_object::index_vec::{Idx, IndexVec};

use crate::diag::Sink;
use crate::item::{ItemKind, ItemMap, JsName, LinkItem, Linkage};
use crate::jsast;
use crate::opts::{ChunkName, DiscoverChunks, Opts, RuntimeMode};

use super::emit::{
    build_deployment_manifest, export_name_of_link, print_units, root_identity,
    stub_missing_checked, EmittedItem, InlineRuntime, PrintedUnit, SharedRuntime, Unit, UnitDest,
};
use super::partition::CguPartitionMap;
use super::statics::{self, EvalUnit, InitializedItem};
use super::{compile::LaneRun, layout, reach_from, report_zombies, FinalizedStep};

/// Dense index identifying an entry in a `ChunkPartition`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(crate) struct ChunkId(u32);

impl Idx for ChunkId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("chunk count fits in u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// Owner of an item: one entry (including the primary module), or the shared chunk.
///
/// Variant ordering places all [`ChunkOwner::Entry`] values ahead of [`ChunkOwner::Shared`],
/// keeping diagnostic and cross-chunk import ordering deterministic.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(crate) enum ChunkOwner {
    Entry(ChunkId),
    Shared,
}

/// Validated specification for one named output chunk.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ChunkSpec {
    /// Exported entry names routed to this chunk, deduplicated in deterministic order.
    pub(crate) entries: Vec<String>,
}

/// Validated output target for a link run: either a single bundle or an entry + split chunks.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum LinkTarget<'a> {
    Single {
        output: Option<&'a Path>,
    },
    Split {
        output: &'a Path,
        shared_name: String,
        chunks: BTreeMap<String, ChunkSpec>,
    },
}

/// Owned split-chunk bucket produced during `LoweredProgram::finalize` after `statics` and
/// zombie analysis complete and JIR payloads are stripped into [`EmittedItem`]s.
pub(super) struct PlannedChunkBucket {
    label: String,
    owned_empty: bool,
    exported: BTreeSet<JsName>,
    steps: Vec<FinalizedStep>,
    crossings: Vec<EmittedItem>,
    stubs: Vec<EmittedItem>,
}

pub(super) struct PlannedEntryBucket {
    roots: Vec<JsName>,
    bucket: PlannedChunkBucket,
}

/// Complete, JIR-free split-chunk plan consumed by [`write_chunks`].
pub(super) struct PlannedChunks {
    primary: ChunkId,
    entries: IndexVec<ChunkId, PlannedEntryBucket>,
    shared: PlannedChunkBucket,
}

impl PlannedChunks {
    fn iter_buckets(&self) -> impl Iterator<Item = (ChunkOwner, &PlannedChunkBucket)> {
        self.entries
            .iter_enumerated()
            .map(|(id, entry)| (ChunkOwner::Entry(id), &entry.bucket))
            .chain(std::iter::once((ChunkOwner::Shared, &self.shared)))
    }

    fn kind(&self, owner: ChunkOwner) -> EntryKind {
        match owner {
            ChunkOwner::Entry(_) => EntryKind::Entry,
            ChunkOwner::Shared => EntryKind::Shared,
        }
    }

    fn roots(&self, owner: ChunkOwner) -> &[JsName] {
        match owner {
            ChunkOwner::Entry(id) => &self.entries[id].roots,
            ChunkOwner::Shared => &[],
        }
    }
}

impl<'a> LinkTarget<'a> {
    #[cfg(test)]
    pub(crate) const fn is_split(&self) -> bool {
        matches!(self, Self::Split { .. })
    }
}

/// Upfront-validated effective options and single-vs-split target for one link run.
pub(crate) struct ResolvedLinkConfig<'a> {
    /// Effective options with attribute-discovered chunks and roles merged.
    pub(crate) opts: Opts,
    /// Validated output layout (`Single` or `Split`, with output path guaranteed in split mode).
    pub(crate) target: LinkTarget<'a>,
}

impl<'a> ResolvedLinkConfig<'a> {
    /// Combines explicit `-Cllvm-args=js-chunk` flags with attribute-discovered `Linkage::chunk`
    /// entries in `table` and validates split-output requirements upfront.
    ///
    /// When `test_main` is `Some(_)`, chunk discovery and splitting are disabled so a `--test`
    /// harness always links as a single executable ES module exporting `main()`.
    ///
    /// Returns `None` after reporting diagnostics if any chunk declaration is invalid, conflicting,
    /// missing an output path in split mode, or collides with the unsplit output path.
    pub(super) fn resolve(
        dcx: &Sink,
        opts: &Opts,
        table: &BTreeMap<JsName, LinkItem>,
        output: Option<&'a Path>,
        test_main: Option<&str>,
    ) -> Option<Self> {
        if let Some(main_sym) = test_main {
            let mut effective = opts
                .clone()
                .with_discover_chunks(DiscoverChunks::Off)
                .try_with_chunks(Vec::new())
                .expect("empty chunk list satisfies EsmConfig invariants");
            if table.contains_key(main_sym)
                && !effective.roots().iter().any(|root| root == main_sym)
            {
                let mut roots = effective.roots().to_vec();
                roots.push(main_sym.to_owned());
                effective = effective.with_roots(roots);
            }
            return Some(Self {
                opts: effective,
                target: LinkTarget::Single { output },
            });
        }

        let esm = opts.module();
        let discover = !matches!(esm.discover_chunks(), DiscoverChunks::Off);

        let mut chunks_list: Vec<(ChunkName, String)> = esm.chunks().to_vec();

        if discover {
            let explicit_by_name: BTreeMap<&str, &str> = esm
                .chunks()
                .iter()
                .map(|(name, entry)| (name.as_str(), entry.as_str()))
                .collect();
            let mut seen_pairs: BTreeSet<(String, String)> = esm
                .chunks()
                .iter()
                .map(|(name, entry)| (name.as_str().to_owned(), entry.clone()))
                .collect();

            let mut discovered: Vec<(&str, &str)> = table
                .values()
                .filter_map(|item| {
                    let chunk = item.linkage.chunk()?;
                    Some((chunk, export_name_of_link(item)))
                })
                .collect();
            discovered.sort();

            let mut had_error = false;
            for (chunk_name, entry_name) in discovered {
                let Ok(parsed_chunk_name) = ChunkName::parse(chunk_name) else {
                    dcx.err(format!(
                        "the attribute-discovered chunk `{chunk_name}` (on `{entry_name}`) is not \
                         a valid chunk name"
                    ));
                    had_error = true;
                    continue;
                };
                if entry_name.is_empty() {
                    dcx.err(format!(
                        "the attribute-discovered chunk `{chunk_name}` has an empty entry name"
                    ));
                    had_error = true;
                    continue;
                }
                if parsed_chunk_name == *esm.shared_chunk() {
                    dcx.err(format!(
                        "the attribute-discovered chunk `{chunk_name}` (on `{entry_name}`) has the same \
                         name as the shared chunk; rename it or pass \
                         `-Cllvm-args=js-chunk-shared=<other name>`"
                    ));
                    had_error = true;
                    continue;
                }
                if let Some(&existing_entry) = explicit_by_name.get(chunk_name) {
                    if existing_entry != entry_name {
                        dcx.err(format!(
                            "chunk `{chunk_name}` is pinned to `{existing_entry}` by \
                             `-Cllvm-args=js-chunk`, conflicting with attribute-discovered chunk \
                             `{chunk_name}` on `{entry_name}`"
                        ));
                        had_error = true;
                    }
                    continue;
                }
                if seen_pairs.insert((chunk_name.to_owned(), entry_name.to_owned())) {
                    chunks_list.push((parsed_chunk_name, entry_name.to_owned()));
                }
            }

            if had_error {
                return None;
            }
        }

        let mut chunks: BTreeMap<String, ChunkSpec> = BTreeMap::new();
        let mut unique_chunks: Vec<(ChunkName, String)> = Vec::new();
        for (name, entry) in &chunks_list {
            let spec = chunks.entry(name.as_str().to_owned()).or_insert_with(|| {
                unique_chunks.push((name.clone(), entry.clone()));
                ChunkSpec {
                    entries: Vec::new(),
                }
            });
            if !spec.entries.contains(entry) {
                spec.entries.push(entry.clone());
            }
        }

        let effective = opts
            .clone()
            .try_with_chunks(unique_chunks)
            .expect("validated chunk list satisfies EsmConfig invariants");

        if chunks.is_empty() {
            return Some(Self {
                opts: effective,
                target: LinkTarget::Single { output },
            });
        }

        let Some(output) = output else {
            dcx.err(
                "`-Cllvm-args=js-chunk` (or attribute-discovered chunks) needs an output path \
                 to write the chunk files beside",
            );
            return None;
        };

        let file_name = output.file_name().and_then(|name| name.to_str());
        let chunk_ext = effective.chunk_ext().js_ext();
        let shared_name = effective.shared_chunk().as_str().to_owned();
        let collides = chunks.keys().any(|chunk| {
            file_name == Some(format!("{chunk}.js").as_str())
                || file_name == Some(format!("{chunk}.{chunk_ext}").as_str())
        }) || file_name == Some(format!("{shared_name}.js").as_str())
            || file_name == Some(format!("{shared_name}.{chunk_ext}").as_str());
        if collides {
            dcx.err(
                "the unsplit output path collides with an emitted chunk; choose a different output name",
            );
            return None;
        }
        if effective.optimization_report().is_some() {
            dcx.err(
                "`js-opt-report` cannot be combined with `js-chunk` until reports account for each \
                 emitted chunk",
            );
        }

        Some(Self {
            opts: effective,
            target: LinkTarget::Split {
                output,
                shared_name,
                chunks,
            },
        })
    }

    #[cfg(test)]
    pub(crate) const fn is_split(&self) -> bool {
        self.target.is_split()
    }
}

/// Whether attribute-discovered chunks are active for `opts` and `table`.
pub(crate) fn has_discovered_chunks(opts: &Opts, table: &BTreeMap<JsName, LinkItem>) -> bool {
    !matches!(opts.discover_chunks(), DiscoverChunks::Off)
        && table.values().any(|item| item.linkage.chunk().is_some())
}

/// Whether this link splits output into chunks (explicit `js-chunk` or attribute-discovered chunks).
pub(crate) fn is_chunked(opts: &Opts, table: &BTreeMap<JsName, LinkItem>) -> bool {
    !opts.chunks().is_empty() || has_discovered_chunks(opts, table)
}

/// One requested chunk and what its entry points reach.
struct ChunkPlan<'a> {
    /// The items the chunk exists to hold, none of which are moved into the shared chunk.
    roots: Vec<&'a JsName>,
    /// Every item the entry points reach, and which item first reached each one.
    reachable: Vec<JsName>,
    parents: HashMap<JsName, JsName>,
}

/// Owned items, cross-chunk wiring, and initialized print steps for one output chunk.
struct ChunkBucket<'a> {
    label: &'a str,
    owned: Vec<JsName>,
    imported: BTreeMap<ChunkOwner, BTreeSet<&'a JsName>>,
    exported: BTreeSet<&'a JsName>,
    steps: Vec<FinalizedStep>,
    crossings: Vec<EmittedItem>,
    stubs: Vec<EmittedItem>,
}

impl<'a> ChunkBucket<'a> {
    fn new(label: &'a str) -> Self {
        Self {
            label,
            owned: Vec::new(),
            imported: BTreeMap::new(),
            exported: BTreeSet::new(),
            steps: Vec::new(),
            crossings: Vec::new(),
            stubs: Vec::new(),
        }
    }

    fn into_planned(self) -> PlannedChunkBucket {
        PlannedChunkBucket {
            label: self.label.to_owned(),
            owned_empty: self.owned.is_empty(),
            exported: self.exported.into_iter().cloned().collect(),
            steps: self.steps,
            crossings: self.crossings,
            stubs: self.stubs,
        }
    }
}

struct EntryChunkBucket<'a> {
    plan: ChunkPlan<'a>,
    bucket: ChunkBucket<'a>,
}

impl<'a> EntryChunkBucket<'a> {
    fn new(label: &'a str, roots: Vec<&'a JsName>, table: &BTreeMap<JsName, LinkItem>) -> Self {
        let owned_roots: Vec<_> = roots.iter().copied().cloned().collect();
        let (reachable, parents) = reach_from(table, &owned_roots);
        Self {
            plan: ChunkPlan {
                roots,
                reachable,
                parents,
            },
            bucket: ChunkBucket::new(label),
        }
    }
}

struct SharedChunkBucket<'a> {
    bucket: ChunkBucket<'a>,
}

/// The primary module participates in the same ownership and initialization plan as named chunks.
struct ChunkPartition<'a> {
    primary: ChunkId,
    entries: IndexVec<ChunkId, EntryChunkBucket<'a>>,
    shared: SharedChunkBucket<'a>,
}

impl<'a> ChunkPartition<'a> {
    fn bucket(&self, owner: ChunkOwner) -> &ChunkBucket<'a> {
        match owner {
            ChunkOwner::Entry(id) => &self.entries[id].bucket,
            ChunkOwner::Shared => &self.shared.bucket,
        }
    }

    fn bucket_mut(&mut self, owner: ChunkOwner) -> &mut ChunkBucket<'a> {
        match owner {
            ChunkOwner::Entry(id) => &mut self.entries[id].bucket,
            ChunkOwner::Shared => &mut self.shared.bucket,
        }
    }

    fn label(&self, owner: ChunkOwner) -> &'a str {
        self.bucket(owner).label
    }

    fn all_owners(&self) -> Vec<ChunkOwner> {
        self.entries
            .indices()
            .map(ChunkOwner::Entry)
            .chain(std::iter::once(ChunkOwner::Shared))
            .collect()
    }

    fn iter_buckets(&self) -> impl Iterator<Item = (ChunkOwner, &ChunkBucket<'a>)> {
        self.entries
            .iter_enumerated()
            .map(|(id, entry)| (ChunkOwner::Entry(id), &entry.bucket))
            .chain(std::iter::once((ChunkOwner::Shared, &self.shared.bucket)))
    }

    fn roots(&self, owner: ChunkOwner) -> &[&'a JsName] {
        match owner {
            ChunkOwner::Entry(id) => &self.entries[id].plan.roots,
            ChunkOwner::Shared => &[],
        }
    }

    fn eval_units(&self) -> Vec<EvalUnit<'_>> {
        self.iter_buckets()
            .map(|(owner, bucket)| EvalUnit {
                owner,
                held: &bucket.owned,
                imported: &bucket.imported,
            })
            .collect()
    }
}

/// Every binding reached from several entries lives in shared, except pinned named entry
/// points. External imports instead declare a local binding in every unit that uses them.
pub(super) fn plan_chunks(
    dcx: &Sink,
    opts: &Opts,
    table: &BTreeMap<JsName, LinkItem>,
    cgu_map: &CguPartitionMap,
    shared_name: &str,
    chunks: &BTreeMap<String, ChunkSpec>,
    label: &str,
) -> Option<PlannedChunks> {
    let mut entries: IndexVec<ChunkId, EntryChunkBucket<'_>> =
        IndexVec::with_capacity(chunks.len() + 1);
    let claimed: BTreeSet<&JsName> = chunks
        .values()
        .flat_map(|spec| &spec.entries)
        .filter_map(|entry| entry_item(table, entry))
        .collect();
    let extra_roots: BTreeSet<&str> = opts.roots().iter().map(String::as_str).collect();
    let roots = table
        .iter()
        .filter(|(name, item)| {
            (item.linkage.is_root() || extra_roots.contains(name.as_str()))
                && !claimed.contains(name)
        })
        .map(|(name, _)| name)
        .collect();
    let primary_id = entries.push(EntryChunkBucket::new(label, roots, table));
    let primary = ChunkOwner::Entry(primary_id);
    let mut missing = false;
    for (name, spec) in chunks {
        let mut roots: Vec<&JsName> = Vec::with_capacity(spec.entries.len());
        for entry in &spec.entries {
            let Some(root) = entry_item(table, entry) else {
                dcx.err(format!(
                    "`-Cllvm-args=js-chunk={name}:{entry}` names no item in this program; the entry \
                     point of a chunk is an exported item's name, spelled exactly"
                ));
                missing = true;
                continue;
            };
            if !roots.contains(&root) {
                roots.push(root);
            }
        }
        if !missing {
            entries.push(EntryChunkBucket::new(name, roots, table));
        }
    }
    if missing {
        return None;
    }

    let mut partition = ChunkPartition {
        primary: primary_id,
        entries,
        shared: SharedChunkBucket {
            bucket: ChunkBucket::new(shared_name),
        },
    };

    let mut owner: BTreeMap<&JsName, ChunkOwner> = BTreeMap::new();
    for (id, entry) in partition.entries.iter_enumerated() {
        let entry_owner = ChunkOwner::Entry(id);
        for name in &entry.plan.reachable {
            let Some((name, item)) = table.get_key_value(name) else {
                continue;
            };
            if item.kind == ItemKind::Import {
                continue;
            }
            owner
                .entry(name)
                .and_modify(|at| {
                    if *at != entry_owner {
                        *at = ChunkOwner::Shared;
                    }
                })
                .or_insert(entry_owner);
        }
    }
    // Only named entries have stable filenames. Cargo can rename the primary during
    // publication, so no other unit may import from it. A primary export needed by a
    // named chunk lives in shared and is re-exported from the primary.
    let mut reported = BTreeSet::new();
    for (id, entry) in partition.entries.iter_enumerated() {
        if id != primary_id {
            for &root in &entry.plan.roots {
                owner.insert(root, ChunkOwner::Entry(id));
            }
        }
        report_zombies(
            dcx,
            table,
            &entry.plan.reachable,
            &entry.plan.parents,
            (id != primary_id).then_some(entry.bucket.label),
            &mut reported,
        );
    }

    for (&name, &at) in &owner {
        partition.bucket_mut(at).owned.push(name.clone());
    }
    // An import has to be declared in every unit that uses it. Include explicitly
    // rooted imports even if no item refers to them, preserving module side effects.
    let owners = partition.all_owners();
    for &at in &owners {
        let mut local_imports = BTreeSet::new();
        let mut edges = Vec::new();
        let held = partition
            .bucket(at)
            .owned
            .iter()
            .flat_map(|name| &table[name].refs);
        for referenced in held.chain(partition.roots(at).iter().copied()) {
            if let Some((&key, &from)) = owner.get_key_value(referenced) {
                if from != at {
                    edges.push((from, key));
                }
            } else if table
                .get(referenced)
                .is_some_and(|item| item.kind == ItemKind::Import)
            {
                local_imports.insert(referenced.clone());
            }
        }
        partition.bucket_mut(at).owned.extend(local_imports);
        for (from, key) in edges {
            partition
                .bucket_mut(at)
                .imported
                .entry(from)
                .or_default()
                .insert(key);
            partition.bucket_mut(from).exported.insert(key);
        }
    }

    // No module level initializer may read a binding around a cycle of chunk imports, which only
    // a `static` named as an entry point can create (`link/statics.rs`). A cycle of statics split
    // that way is reported first, in its own words.
    let errors = dcx.errors();
    statics::split_cycles(dcx, table, &owner, |at| partition.label(at).to_owned());
    if dcx.errors() == errors {
        let eval_units = partition.eval_units();
        statics::evaluation_cycles(dcx, table, &eval_units, &owner, |at| {
            partition.label(at).to_owned()
        });
    }

    // Each unit's bindings in initialization order, over the names it owns and only those: a
    // binding another unit owns arrives through the `import` above it, and placing it here as well
    // would declare one name twice, a `SyntaxError` before the module runs. A cycle of statics is
    // always owned by one unit, and is initialized in two steps there (`link/statics.rs`).
    let chunk_ext = opts.chunk_ext().js_ext();
    for &at in &owners {
        let mut crossings = Vec::new();
        for (&from, names) in &partition.bucket(at).imported {
            assert_ne!(
                from, primary,
                "no imports from the relocatable primary module"
            );
            let label = partition.label(from);
            let mut internal = Vec::new();
            for &name in names {
                let item = &table[name];
                if at == primary && from == ChunkOwner::Shared && item.linkage.is_exported() {
                    // Keep the entry's public name and declaration on the imported live
                    // binding, without copying its implementation or initializer.
                    let mut import = cross_chunk_import(label, chunk_ext, [name], opts);
                    import.name = name.clone();
                    import.linkage = item.linkage.clone();
                    import.dts = item.dts.clone();
                    crossings.push(import);
                } else {
                    internal.push(name);
                }
            }
            if !internal.is_empty() {
                crossings.push(cross_chunk_import(label, chunk_ext, internal, opts));
            }
        }
        let bucket = partition.bucket_mut(at);
        let placed = layout(table, &bucket.owned);
        bucket.steps = statics::initialize_all(dcx, placed)
            .into_iter()
            .map(|step| match step {
                InitializedItem::Single(item) => FinalizedStep::Item(item.name.clone()),
                InitializedItem::Cycle(items) => FinalizedStep::Cycle(
                    items
                        .into_iter()
                        .map(|item| EmittedItem::from_link_item(item, cgu_map))
                        .collect(),
                ),
            })
            .collect();
        bucket.crossings = crossings;
        bucket.stubs = stub_missing_checked(dcx, table, &bucket.owned);
    }
    let planned_entries: IndexVec<ChunkId, PlannedEntryBucket> = partition
        .entries
        .into_vec()
        .into_iter()
        .map(|entry| PlannedEntryBucket {
            roots: entry.plan.roots.into_iter().cloned().collect(),
            bucket: entry.bucket.into_planned(),
        })
        .collect();
    Some(PlannedChunks {
        primary: partition.primary,
        entries: planned_entries,
        shared: partition.shared.bucket.into_planned(),
    })
}

/// Inputs for rendering and writing pre-planned split chunks in [`write_chunks`].
pub(super) struct WriteChunksInput<'a> {
    pub(super) dcx: &'a Sink,
    pub(super) opts: &'a Opts,
    pub(super) sources: &'a BTreeMap<String, String>,
    pub(super) table: &'a BTreeMap<JsName, EmittedItem>,
    pub(super) output: &'a Path,
    pub(super) shared_name: &'a str,
    pub(super) planned: &'a PlannedChunks,
    pub(super) label: &'a str,
    pub(super) lane: &'a LaneRun,
}

/// Print the primary and the other units with one rename map, returning the primary
/// to the caller that writes it and publishes the deployment manifest.
pub(super) fn write_chunks(input: WriteChunksInput<'_>) -> Option<(PrintedUnit, ArtifactManifest)> {
    let WriteChunksInput {
        dcx,
        opts,
        sources,
        table,
        output,
        shared_name,
        planned,
        label,
        lane,
    } = input;
    let primary = ChunkOwner::Entry(planned.primary);
    let chunk_ext = opts.chunk_ext().js_ext();
    let mut units: Vec<Unit<'_>> = Vec::with_capacity(planned.entries.len() + 1);
    for (at, bucket) in planned.iter_buckets() {
        // The shared chunk is written only when there is something to share: its absence is how
        // mires-build reads "two chunks had nothing in common".
        if at == ChunkOwner::Shared && bucket.owned_empty {
            continue;
        }
        let mut items: Vec<&EmittedItem> =
            Vec::with_capacity(bucket.crossings.len() + bucket.steps.len() + bucket.stubs.len());
        items.extend(bucket.crossings.iter());
        for step in &bucket.steps {
            match step {
                FinalizedStep::Item(name) => {
                    if let Some(item) = table.get(name) {
                        items.push(item);
                    }
                }
                FinalizedStep::Cycle(cycle_items) => items.extend(cycle_items.iter()),
            }
        }
        items.extend(bucket.stubs.iter());
        let dest = if at == primary {
            UnitDest::File(output.to_owned())
        } else if at == ChunkOwner::Shared {
            UnitDest::SharedFile(output.with_file_name(format!("{}.{chunk_ext}", bucket.label)))
        } else {
            UnitDest::File(output.with_file_name(format!("{}.{chunk_ext}", bucket.label)))
        };
        units.push(Unit {
            label: bucket.label.clone(),
            dest,
            items,
            exports: bucket.exported.iter().collect(),
            test_main: None,
        });
    }

    // Keep the runtime in a leaf module whenever a split link produces multiple units so
    // allocation tables, box symbols, and linear heap state stay shared even when two entries
    // exchange values through JS without sharing any Rust helper items.
    // A dot is never valid in a user-supplied chunk name.
    let runtime_label = format!("{shared_name}.runtime");
    let runtime_file = format!("{runtime_label}.{chunk_ext}");
    let mut runtime = (opts.runtime_mode() == RuntimeMode::Inline && units.len() > 1)
        .then(|| SharedRuntime::new(opts, &runtime_file));
    let mut printed = print_units(
        dcx,
        opts,
        sources,
        &units,
        lane.wide_byte_views(),
        lane.world2_mode(),
        runtime.as_mut().map_or(
            InlineRuntime::Local(crate::runtime_emit::BoxSymMode::NonEnumerable),
            InlineRuntime::Shared,
        ),
    );
    let mut deployment = build_deployment_manifest(
        opts,
        &units[0],
        &mut printed,
        label,
        Some(output),
        true,
        lane.react_report(),
    );
    if let Some((js, artifact)) = runtime.and_then(|runtime| runtime.finish(dcx)) {
        let path = output.with_file_name(&runtime_file);
        if path == output {
            dcx.err("the primary output path collides with the shared runtime; choose a different output name");
            return None;
        }
        if let Err(err) = fs::write(&path, js.as_bytes()) {
            dcx.err(format!("error writing `{}`: {err}", path.display()));
        }
        deployment.artifacts.insert(runtime_file.clone(), artifact);
        deployment.entries.insert(
            runtime_label,
            Entry {
                kind: EntryKind::Shared,
                program: runtime_file,
                roots: BTreeMap::new(),
            },
        );
    }
    // The primary module is returned to the caller, which writes its destination.
    // Only the optional shared unit at the end can be absent.
    for (((at, _), unit), printed) in planned
        .iter_buckets()
        .zip(&units)
        .skip(1)
        .zip(printed.drain(1..))
    {
        let Some(path) = unit.dest.path() else {
            continue;
        };
        if let Err(err) = fs::write(path, printed.text.as_bytes()) {
            dcx.err(format!("error writing `{}`: {err}", path.display()));
        }
        deployment.artifacts.extend(printed.artifacts);
        let roots: BTreeMap<String, String> = planned
            .roots(at)
            .iter()
            .filter_map(|root| {
                table
                    .get(root)
                    .map(|item| (item.name.to_string(), root_identity(item)))
            })
            .collect();
        let kind = planned.kind(at);
        let file_name = match ArtifactPath::from_file_name(path) {
            Ok(name) => name,
            Err(err) => {
                dcx.err(format!(
                    "chunk output `{}` has an invalid artifact name: {err}",
                    path.display()
                ));
                continue;
            }
        };
        deployment.entries.insert(
            unit.label.clone(),
            Entry {
                kind,
                program: file_name.into_string(),
                roots,
            },
        );
    }
    Some((printed.pop().expect("primary module"), deployment))
}

/// The item a `js-chunk=<name>:<entry>` names, by the exact spelling the caller used.
///
/// An exported item's JavaScript name *is* its symbol name (see `naming.rs`), so the usual case is
/// a direct hit. The fallback covers an item whose emitted name and fixed name differ.
fn entry_item<'a>(table: &'a BTreeMap<JsName, LinkItem>, entry: &str) -> Option<&'a JsName> {
    if let Some((name, _)) = table.get_key_value(entry) {
        return Some(name);
    }
    table
        .iter()
        .find(|(_, item)| item.linkage.fixed_name_str() == Some(entry))
        .map(|(name, _)| name)
}

/// The `import { .. } from "./<chunk>.js"` one chunk reaches another chunk's items through.
///
/// The specifier is **relative**, and deliberately: every chunk is published into one directory, so
/// a sibling path is correct wherever the files are served from and needs no import map entry to
/// resolve. The bare chunk name would need one, and the prefix that map is written with belongs to
/// the build tool rather than to the compiler, which never learns it.
///
/// The names are the items' own long ones. The item rename is a text pass that runs over this
/// declaration like any other, so both ends of the import come out spelled the same way.
fn cross_chunk_import<'a>(
    chunk: &str,
    ext: &str,
    names: impl IntoIterator<Item = &'a JsName>,
    opts: &Opts,
) -> EmittedItem {
    let source = format!("./{chunk}.{ext}");
    let named: Vec<(String, String)> = names
        .into_iter()
        .map(|name| (name.as_str().to_owned(), name.as_str().to_owned()))
        .collect();
    let decl = jsast::import_named(named, source.clone());
    let style = match opts.minify().is_enabled() {
        true => jsast::Style::compact(),
        false => jsast::Style::Readable,
    };
    EmittedItem {
        name: JsName::new(format!("$chunk${chunk}")),
        kind: ItemKind::Import,
        js: jsast::program_to_string_styled_for_target(
            std::slice::from_ref(&decl),
            style,
            opts.ecma_target(),
        ),
        refs: Default::default(),
        linkage: Linkage::internal(),
        debug_path: source,
        crate_name: "generated".to_owned(),
        map: ItemMap::default(),
        dts: None,
        root_item_id: None,
        fn_abi_params: None,
        has_jir_summary: false,
        cgu_bucket: None,
        lex_facts: None,
    }
}
