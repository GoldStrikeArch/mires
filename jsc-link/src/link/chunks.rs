//! Multi-chunk partitioning, attribute-discovered chunk resolution, and cross-chunk wiring.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;

use mires_jsast::artifact::{ArtifactManifest, ArtifactPath, Entry, EntryRole};
use rcgjs_object::index_vec::{Idx, IndexVec};

use crate::diag::Sink;
use crate::item::{ItemKind, ItemMap, JsName, LinkItem, Linkage};
use crate::jsast;
use crate::opts::{DiscoverChunks, ModuleConfig, Opts};

use super::emit::{
    export_name_of, print_units_with_opts, root_identity, stub_missing, Unit, UnitDest,
};
use super::statics::{self, EvalUnit, InitializedItem};
use super::{layout, reach_from, report_zombies};

/// Dense index identifying one named entry chunk in a `ChunkPartition`.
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

/// Which output chunk owns an item: either a specific named entry chunk or the shared chunk.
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
    /// Deployment manifest role for this chunk.
    pub(crate) role: EntryRole,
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

/// Borrowed view of a validated [`LinkTarget::Split`] passed to [`write_chunks`].
pub(super) struct SplitTarget<'a> {
    pub(super) output: &'a Path,
    pub(super) shared_name: &'a str,
    pub(super) chunks: &'a BTreeMap<String, ChunkSpec>,
}

impl<'a> LinkTarget<'a> {
    pub(crate) const fn output(&self) -> Option<&'a Path> {
        match *self {
            Self::Single { output } => output,
            Self::Split { output, .. } => Some(output),
        }
    }

    pub(crate) const fn is_split(&self) -> bool {
        matches!(self, Self::Split { .. })
    }

    pub(super) fn unit_dest(&self) -> UnitDest {
        UnitDest::from_opt_path(self.output())
    }

    pub(super) fn as_split(&self) -> Option<SplitTarget<'_>> {
        match self {
            Self::Single { .. } => None,
            Self::Split {
                output,
                shared_name,
                chunks,
            } => Some(SplitTarget {
                output,
                shared_name: shared_name.as_str(),
                chunks,
            }),
        }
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
    /// Returns `None` after reporting diagnostics if any chunk declaration is invalid, conflicting,
    /// missing an output path in split mode, or collides with the unsplit output path.
    pub(super) fn resolve(
        dcx: &Sink,
        opts: &Opts,
        table: &BTreeMap<JsName, LinkItem>,
        output: Option<&'a Path>,
    ) -> Option<Self> {
        let ModuleConfig::Esm(esm) = &opts.link.module else {
            return Some(Self {
                opts: opts.clone(),
                target: LinkTarget::Single { output },
            });
        };
        let discover = !matches!(esm.discover_chunks, DiscoverChunks::Off);

        let mut chunks_list = esm.chunks.clone();
        let mut roles: BTreeMap<String, EntryRole> = esm.chunk_roles.iter().cloned().collect();

        if discover {
            let explicit_roles: BTreeSet<String> = esm
                .chunk_roles
                .iter()
                .map(|(name, _)| name.clone())
                .collect();
            let explicit_by_name: BTreeMap<String, String> = esm.chunks.iter().cloned().collect();
            let mut seen_pairs: BTreeSet<(String, String)> = esm.chunks.iter().cloned().collect();
            let mut discovered_roles: BTreeMap<String, (EntryRole, String)> = BTreeMap::new();

            let mut discovered: Vec<(&str, &str, EntryRole)> = table
                .values()
                .filter_map(|item| {
                    let chunk = item.linkage.chunk()?;
                    Some((chunk.name.as_str(), export_name_of(item), chunk.role))
                })
                .collect();
            discovered.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));

            let mut had_error = false;
            for (chunk_name, entry_name, role) in discovered {
                if chunk_name == esm.shared_chunk {
                    dcx.err(format!(
                        "the attribute-discovered chunk `{chunk_name}` (on `{entry_name}`) has the same \
                         name as the shared chunk; rename it or pass \
                         `-Cllvm-args=js-chunk-shared=<other name>`"
                    ));
                    had_error = true;
                    continue;
                }
                if let Some(existing_entry) = explicit_by_name.get(chunk_name) {
                    if existing_entry == entry_name {
                        roles.entry(chunk_name.to_owned()).or_insert(role);
                    } else {
                        dcx.err(format!(
                            "chunk `{chunk_name}` is pinned to `{existing_entry}` by \
                             `-Cllvm-args=js-chunk`, conflicting with attribute-discovered chunk \
                             `{chunk_name}` on `{entry_name}`"
                        ));
                        had_error = true;
                    }
                    continue;
                }
                if let Some((prev_role, prev_entry)) = discovered_roles.get(chunk_name) {
                    if *prev_role != role && !explicit_roles.contains(chunk_name) {
                        dcx.err(format!(
                            "attribute-discovered chunk `{chunk_name}` has conflicting roles: \
                             `{prev_entry}` declares `{}` while `{entry_name}` declares `{}`",
                            prev_role.as_str(),
                            role.as_str(),
                        ));
                        had_error = true;
                        continue;
                    }
                } else {
                    discovered_roles.insert(chunk_name.to_owned(), (role, entry_name.to_owned()));
                }
                if seen_pairs.insert((chunk_name.to_owned(), entry_name.to_owned())) {
                    chunks_list.push((chunk_name.to_owned(), entry_name.to_owned()));
                }
                roles.entry(chunk_name.to_owned()).or_insert(role);
            }

            if had_error {
                return None;
            }
        }

        let mut chunks: BTreeMap<String, ChunkSpec> = BTreeMap::new();
        for (name, entry) in &chunks_list {
            let role = roles.get(name).copied().unwrap_or(EntryRole::Main);
            let spec = chunks.entry(name.clone()).or_insert_with(|| ChunkSpec {
                entries: Vec::new(),
                role,
            });
            if !spec.entries.contains(entry) {
                spec.entries.push(entry.clone());
            }
        }

        let mut effective = opts.clone();
        if let Some(effective_esm) = effective.esm_mut() {
            effective_esm.chunks = chunks_list;
            effective_esm.chunk_roles = roles.into_iter().collect();
        }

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
        let shared_name = effective
            .esm()
            .expect("chunked output requires ESM config")
            .shared_chunk
            .clone();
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
        if effective.link.optimization_report.is_some() {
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

    pub(crate) const fn is_split(&self) -> bool {
        self.target.is_split()
    }

    pub(crate) const fn output(&self) -> Option<&'a Path> {
        self.target.output()
    }
}

/// Whether attribute-discovered chunks are active for `opts` and `table`.
pub(crate) fn has_discovered_chunks(opts: &Opts, table: &BTreeMap<JsName, LinkItem>) -> bool {
    let Some(esm) = opts.esm() else {
        return false;
    };
    !matches!(esm.discover_chunks, DiscoverChunks::Off)
        && table.values().any(|item| item.linkage.chunk().is_some())
}

/// Whether this link splits output into chunks (explicit `js-chunk` or attribute-discovered chunks).
pub(crate) fn is_chunked(opts: &Opts, table: &BTreeMap<JsName, LinkItem>) -> bool {
    !opts.chunks().is_empty() || has_discovered_chunks(opts, table)
}

/// One requested chunk and what its entry points reach.
struct ChunkPlan<'a> {
    /// The name the chunk is requested, written and served under.
    name: &'a str,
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
    initialized: Vec<InitializedItem<'a>>,
    crossings: Vec<LinkItem>,
    stubs: Vec<LinkItem>,
}

impl<'a> ChunkBucket<'a> {
    fn new(label: &'a str) -> Self {
        Self {
            label,
            owned: Vec::new(),
            imported: BTreeMap::new(),
            exported: BTreeSet::new(),
            initialized: Vec::new(),
            crossings: Vec::new(),
            stubs: Vec::new(),
        }
    }
}

struct EntryChunkBucket<'a> {
    plan: ChunkPlan<'a>,
    role: EntryRole,
    bucket: ChunkBucket<'a>,
}

struct SharedChunkBucket<'a> {
    bucket: ChunkBucket<'a>,
}

/// Partition of every owned item, cross-chunk import/export, and initialized static layout across
/// the named entry chunks and the shared chunk.
struct ChunkPartition<'a> {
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

    fn iter_buckets_mut(&mut self) -> impl Iterator<Item = (ChunkOwner, &mut ChunkBucket<'a>)> {
        self.entries
            .iter_enumerated_mut()
            .map(|(id, entry)| (ChunkOwner::Entry(id), &mut entry.bucket))
            .chain(std::iter::once((
                ChunkOwner::Shared,
                &mut self.shared.bucket,
            )))
    }

    fn role(&self, owner: ChunkOwner) -> EntryRole {
        match owner {
            ChunkOwner::Entry(id) => self.entries[id].role,
            ChunkOwner::Shared => EntryRole::Shared,
        }
    }

    fn roots(&self, owner: ChunkOwner) -> &[&'a JsName] {
        match owner {
            ChunkOwner::Entry(id) => &self.entries[id].plan.roots,
            ChunkOwner::Shared => &[],
        }
    }

    fn registry_entry(&self, owner: ChunkOwner) -> Option<&'a JsName> {
        match owner {
            ChunkOwner::Entry(id) => self.entries[id].plan.roots.first().copied(),
            ChunkOwner::Shared => None,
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

/// Writes one file per requested chunk beside `output`, plus the shared chunk when two chunks reach
/// a common item.
///
/// # How the split is decided
///
/// Reachability is already a pure walk over the item table, so a chunk is one more walk from one
/// more root. Every name reached that way gets exactly one owner:
///
/// 1. a name that is some chunk's entry point belongs to that chunk, so `<name>.js` always exports
///    the entry the caller asked it for;
/// 2. a name only one chunk reaches belongs to that chunk;
/// 3. a name two or more chunks reach belongs to the shared chunk;
/// 4. an [`ItemKind::Import`] is the exception: it is replicated into every chunk that reaches it
///    rather than owned by one. An import *declares* a binding the module has to have, so moving
///    one into the shared chunk would leave a chunk calling `__rt.foo(..)` with no `__rt`.
///
/// A chunk then imports every name its own items mention that another chunk owns, and the owner
/// exports it. The shared chunk is closed under references, because everything an item two chunks
/// reach can reach is also reached by both, so it never imports from a chunk and the module graph
/// has no cycles.
///
/// The file the compiler was asked for is written as it always was: a split is an *extra*
/// emission, which is what keeps `--emit=obj` runnable and leaves an unsplit build untouched.
pub(super) fn write_chunks(
    dcx: &Sink,
    opts: &Opts,
    sources: &BTreeMap<String, String>,
    table: &BTreeMap<JsName, LinkItem>,
    target: &SplitTarget<'_>,
    deployment: &mut ArtifactManifest,
    wide_byte_views: bool,
) {
    let SplitTarget {
        output,
        shared_name,
        chunks,
    } = *target;
    let mut entries: IndexVec<ChunkId, EntryChunkBucket<'_>> =
        IndexVec::with_capacity(chunks.len());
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
            let owned_roots: Vec<JsName> = roots.iter().map(|r| (*r).clone()).collect();
            let (reachable, parents) = reach_from(table, &owned_roots);
            entries.push(EntryChunkBucket {
                plan: ChunkPlan {
                    name: name.as_str(),
                    roots,
                    reachable,
                    parents,
                },
                role: spec.role,
                bucket: ChunkBucket::new(name.as_str()),
            });
        }
    }
    if missing {
        return;
    }

    let mut partition = ChunkPartition {
        entries,
        shared: SharedChunkBucket {
            bucket: ChunkBucket::new(shared_name),
        },
    };

    // Rule 1 comes last so that an entry another chunk also reaches stays in its own chunk; the
    // chunk that reaches it then imports it, like any other name it does not own.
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
    for (id, entry) in partition.entries.iter_enumerated() {
        let entry_owner = ChunkOwner::Entry(id);
        for &root in &entry.plan.roots {
            owner.insert(root, entry_owner);
        }
    }

    // Zombies once each, reported by the first chunk that reaches the item, so that the chain
    // walks back to an entry point the caller asked for.
    let mut reported = BTreeSet::new();
    for entry in &partition.entries {
        report_zombies(
            dcx,
            table,
            &entry.plan.reachable,
            &entry.plan.parents,
            Some(entry.plan.name),
            &mut reported,
        );
    }

    for (&name, &at) in &owner {
        partition.bucket_mut(at).owned.push(name.clone());
    }
    // The owned names decide what the unit holds; the imports it reaches come with them, because
    // an import belongs to every unit that mentions what it binds. They carry no references of
    // their own, so nothing below has to tell them apart from what the unit owns.
    for (at, bucket) in partition.iter_buckets_mut() {
        bucket.owned.extend(replicated_imports(table, &owner, at));
    }

    // Every unit's cross-file imports, and every unit's extra exports, in one pass over the
    // references of the items each unit owns.
    let owners = partition.all_owners();
    for &at in &owners {
        let mut edges: Vec<(ChunkOwner, &JsName)> = Vec::new();
        for name in &partition.bucket(at).owned {
            let Some(item) = table.get(name) else {
                continue;
            };
            for referenced in &item.refs {
                let Some((&key, &from)) = owner.get_key_value(referenced) else {
                    continue;
                };
                if from == at {
                    continue;
                }
                edges.push((from, key));
            }
        }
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
    let chunk_registry = opts.esm().is_some_and(|esm| esm.chunk_registry);
    for &at in &owners {
        let crossings: Vec<LinkItem> = partition
            .bucket(at)
            .imported
            .iter()
            .map(|(&from, names)| cross_chunk_import(partition.label(from), chunk_ext, names, opts))
            .collect();
        let bucket = partition.bucket_mut(at);
        let placed = layout(table, &bucket.owned);
        bucket.initialized = statics::initialize_all(dcx, placed);
        bucket.crossings = crossings;
        bucket.stubs = stub_missing(table, &bucket.owned);
    }

    let mut unit_owners: Vec<ChunkOwner> = Vec::with_capacity(owners.len());
    let mut units: Vec<Unit<'_>> = Vec::with_capacity(owners.len());
    for (at, bucket) in partition.iter_buckets() {
        // The shared chunk is written only when there is something to share: its absence is how
        // mires-build reads "two chunks had nothing in common".
        if at == ChunkOwner::Shared && bucket.owned.is_empty() {
            continue;
        }
        let mut items = statics::print_order(&bucket.initialized);
        items.splice(0..0, bucket.crossings.iter());
        items.extend(bucket.stubs.iter());
        unit_owners.push(at);
        units.push(Unit {
            label: bucket.label.to_owned(),
            dest: UnitDest::File(output.with_file_name(format!("{}.{chunk_ext}", bucket.label))),
            items,
            exports: bucket.exported.clone(),
            entry: if chunk_registry {
                partition.registry_entry(at)
            } else {
                None
            },
            test_main: None,
        });
    }

    for ((&at, unit), printed) in unit_owners
        .iter()
        .zip(units.iter())
        .zip(print_units_with_opts(
            dcx,
            opts,
            sources,
            &units,
            wide_byte_views,
        ))
    {
        let UnitDest::File(path) = &unit.dest else {
            continue;
        };
        if let Err(err) = fs::write(path, printed.text.as_bytes()) {
            dcx.err(format!("error writing `{}`: {err}", path.display()));
        }
        deployment.artifacts.extend(printed.artifacts);
        let roots: BTreeMap<String, String> = partition
            .roots(at)
            .iter()
            .filter_map(|&root| {
                table
                    .get(root)
                    .map(|item| (item.name.to_string(), root_identity(item)))
            })
            .collect();
        let role = partition.role(at);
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
                role,
                program: file_name.into_string(),
                roots,
            },
        );
    }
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
fn cross_chunk_import(chunk: &str, ext: &str, names: &BTreeSet<&JsName>, opts: &Opts) -> LinkItem {
    let source = format!("./{chunk}.{ext}");
    let named: Vec<(String, String)> = names
        .iter()
        .map(|name| (name.as_str().to_owned(), name.as_str().to_owned()))
        .collect();
    let decl = jsast::import_named(named, source.clone());
    let style = match opts.link.minify.is_enabled() {
        true => jsast::Style::Compact,
        false => jsast::Style::Readable,
    };
    LinkItem {
        name: JsName::new(format!("$chunk${chunk}")),
        kind: ItemKind::Import,
        js: jsast::program_to_string_with_str_repr(
            std::slice::from_ref(&decl),
            style,
            opts.link.ecma_target,
            opts.link.str_repr,
        ),
        refs: Default::default(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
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

/// The import declarations the unit at `at` needs, which belong to every unit that reaches them.
///
/// An import is not owned by one chunk (see [`write_chunks`]), so it is picked up here from the
/// references of the items the unit does own.
fn replicated_imports(
    table: &BTreeMap<JsName, LinkItem>,
    owner: &BTreeMap<&JsName, ChunkOwner>,
    at: ChunkOwner,
) -> BTreeSet<JsName> {
    let mut wanted: BTreeSet<JsName> = BTreeSet::new();
    for (name, _) in owner.iter().filter(|(_, owned)| **owned == at) {
        let Some(item) = table.get(*name) else {
            continue;
        };
        for referenced in &item.refs {
            if table
                .get(referenced)
                .is_some_and(|item| item.kind == ItemKind::Import)
            {
                wanted.insert(referenced.clone());
            }
        }
    }
    wanted
}

/// Registers a chunk's entry so an ES2018 loader can fetch it with a module script element.
///
/// Dynamic `import()` is ES2020 syntax. A module script still executes ordinary ES2018 module
/// syntax, and this shared map gives its loader the entry value after the script's load event.
pub(super) fn chunk_registration(
    opts: &Opts,
    unit: &Unit<'_>,
    renames: &BTreeMap<String, String>,
) -> String {
    let Some(entry) = unit.entry else {
        return String::new();
    };
    let entry = renames
        .get(entry.as_str())
        .map_or(entry.as_str(), String::as_str);
    let registry = jsast::binary(
        jsast::BinOp::Or,
        jsast::member(jsast::id("globalThis"), "__rcgjsChunks"),
        jsast::assign(
            jsast::AssignTarget::member(jsast::id("globalThis"), "__rcgjsChunks"),
            jsast::new(jsast::id("Map"), Vec::new()),
        ),
    );
    let register = jsast::call(
        jsast::member(registry, "set"),
        vec![jsast::string(&unit.label), jsast::id(entry)],
    );
    let style = match opts.link.minify.is_enabled() {
        true => jsast::Style::Compact,
        false => jsast::Style::Readable,
    };
    jsast::program_to_string_styled_for_target(
        &[jsast::expr_stmt(register)],
        style,
        opts.link.ecma_target,
    )
}
