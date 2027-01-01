//! Multi-chunk partitioning, attribute-discovered chunk resolution, and cross-chunk wiring.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use mires_jsast::artifact::{ArtifactManifest, ArtifactPath, Entry, EntryKind};
use mires_marker_abi::block::Block;
use mires_marker_abi::export::decode_linkage_chunk_meta;
use mires_object::index_vec::{Idx, IndexVec};
use mires_object::item::{LinkJir, SynthesizedItem};
use mires_object::jir::interns::{BytesId, Interns, StrId};
use mires_object::jir::semantic::{
    Body, CallSemantic, Callee, ConstTree, Constant, HostPayload, Operand, OperandKind, Rvalue,
    StatementKind, Terminator,
};

use crate::diag::Sink;
use crate::env::RscSplitMode;
use crate::item::{ItemKind, ItemMap, JsName, LinkItem, Linkage};
use crate::jsast;
use crate::jslex::{self, Token, TokenKind};
use crate::opts::{ChunkName, DiscoverChunks, Opts, RuntimeMode};
use crate::ptr_key::InternsKey;

use super::classes::ExportWireName;
use super::emit::{
    build_deployment_manifest, export_name_of_link, print_units, root_identity,
    stub_missing_checked, ClientReexport, EmittedItem, InlineRuntime, PrintedUnit, SharedRuntime,
    Unit, UnitDest,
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

/// Owner of an item: one entry (including the primary module), the pure shared chunk,
/// or the React-client shared chunk.
///
/// Variant ordering places all [`ChunkOwner::Entry`] values ahead of [`ChunkOwner::Shared`]
/// and [`ChunkOwner::SharedReact`], keeping diagnostic and cross-chunk import ordering
/// deterministic.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(crate) enum ChunkOwner {
    Entry(ChunkId),
    Shared,
    SharedReact,
}

/// Validated specification for one named output chunk.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ChunkSpec {
    /// Exported entry names routed to this chunk, deduplicated in deterministic order.
    pub(crate) entries: Vec<String>,
}

/// Semantic React Server Component classification of one primary export.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RscExportKind {
    /// Reaches `react-dom/server` (must remain server-side, never client).
    Server,
    /// Reaches React client runtime (`react`, `react/*`, `react-dom`, `react-dom/client`)
    /// without reaching `react-dom/server`.
    Client,
    /// Pure Rust / universal (reaches neither React server nor React client runtime).
    Universal,
}

/// Synthesized internal `"use client"` boundary chunk metadata for mixed primary RSC modules.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct RscClientSplit {
    /// Synthesized chunk stem, e.g. `"my_crate.client"`.
    pub(crate) chunk_label: String,
    /// Sorted public named exports re-exported explicitly from `./<chunk_label>.<ext>`.
    pub(crate) reexported_names: BTreeSet<String>,
    /// Whether `export { default } from "./<chunk_label>.<ext>";` must be emitted on the barrel.
    pub(crate) reexports_default: bool,
}

/// Resolved per-link RSC client module specifier set carried from resolution into chunk planning.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct RscSplitContext {
    /// Import specifiers explicitly marked or locally detected as `"use client"` modules.
    pub(crate) client_specifiers: BTreeSet<String>,
}

/// Validated RSC client/server boundary mode for a [`LinkTarget::Split`] link.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum SplitRscMode {
    /// `--rsc-split` is disabled: emit no automatic `"use client";` directives.
    Off,
    /// `--rsc-split` is active; primary stays plain (all Server/Universal or zero primary exports)
    /// while manual `EntryKind::Entry` client chunks receive `"use client";\n`.
    ActivePlainPrimary(RscSplitContext),
    /// `--rsc-split` is active; every primary export is `Client` so primary emits
    /// `"use client";\n`, and manual `EntryKind::Entry` client chunks also receive `"use client";\n`.
    ActiveClientPrimary(RscSplitContext),
    /// `--rsc-split` is active; mixed primary exports split into a barrel + synthesized
    /// `<crate>.client` boundary chunk, and manual `EntryKind::Entry` client chunks also receive
    /// `"use client";\n`.
    ActiveMixedBarrel {
        split: RscClientSplit,
        ctx: RscSplitContext,
    },
}

impl SplitRscMode {
    const fn is_active(&self) -> bool {
        !matches!(self, Self::Off)
    }

    const fn primary_use_client(&self) -> bool {
        matches!(self, Self::ActiveClientPrimary(_))
    }

    const fn rsc_client(&self) -> Option<&RscClientSplit> {
        match self {
            Self::ActiveMixedBarrel { split, .. } => Some(split),
            Self::Off | Self::ActivePlainPrimary(_) | Self::ActiveClientPrimary(_) => None,
        }
    }

    fn client_specifiers(&self) -> Option<&BTreeSet<String>> {
        match self {
            Self::Off => None,
            Self::ActivePlainPrimary(ctx)
            | Self::ActiveClientPrimary(ctx)
            | Self::ActiveMixedBarrel { ctx, .. } => Some(&ctx.client_specifiers),
        }
    }
}

/// Outcome of classifying primary (un-chunked) exports under `--rsc-split`.
enum PrimaryRscPlan {
    NoClientDirective,
    AllClient,
    MixedSplit {
        split: RscClientSplit,
        client_entries: Vec<String>,
    },
}

/// Validated output target for a link run: either a single bundle or an entry + split chunks.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum LinkTarget<'a> {
    Single {
        output: Option<&'a Path>,
        use_client: bool,
    },
    Split {
        output: &'a Path,
        shared_name: String,
        chunks: BTreeMap<String, ChunkSpec>,
        rsc_mode: SplitRscMode,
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
    use_client: bool,
    bucket: PlannedChunkBucket,
}

struct PlannedRscClient {
    chunk_id: ChunkId,
    reexported_names: BTreeSet<String>,
    reexports_default: bool,
}

/// Complete, JIR-free split-chunk plan consumed by [`write_chunks`].
pub(super) struct PlannedChunks {
    primary: ChunkId,
    entries: IndexVec<ChunkId, PlannedEntryBucket>,
    shared: PlannedChunkBucket,
    shared_react: PlannedChunkBucket,
    rsc_client: Option<PlannedRscClient>,
}

impl PlannedChunks {
    fn iter_buckets(&self) -> impl Iterator<Item = (ChunkOwner, &PlannedChunkBucket)> {
        self.entries
            .iter_enumerated()
            .map(|(id, entry)| (ChunkOwner::Entry(id), &entry.bucket))
            .chain([
                (ChunkOwner::Shared, &self.shared),
                (ChunkOwner::SharedReact, &self.shared_react),
            ])
    }

    fn is_rsc_client(&self, owner: ChunkOwner) -> bool {
        self.rsc_client
            .as_ref()
            .is_some_and(|rsc| owner == ChunkOwner::Entry(rsc.chunk_id))
    }

    fn kind(&self, owner: ChunkOwner) -> EntryKind {
        if self.is_rsc_client(owner) {
            return EntryKind::Shared;
        }
        match owner {
            ChunkOwner::Entry(_) => EntryKind::Entry,
            ChunkOwner::Shared | ChunkOwner::SharedReact => EntryKind::Shared,
        }
    }

    fn roots(&self, owner: ChunkOwner) -> &[JsName] {
        if self.is_rsc_client(owner) {
            return &[];
        }
        match owner {
            ChunkOwner::Entry(id) => &self.entries[id].roots,
            ChunkOwner::Shared | ChunkOwner::SharedReact => &[],
        }
    }
}

impl<'a> LinkTarget<'a> {
    #[cfg(test)]
    pub(crate) const fn is_split(&self) -> bool {
        matches!(self, Self::Split { .. })
    }
}

/// State retained from pre-optimization RSC setup so [`ResolvedLinkConfig::reconcile_rsc_after_opt`]
/// can re-classify exports against the post-optimization item graph before chunk planning.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct RscReconcileConfig {
    pub(crate) crate_name: String,
    pub(crate) rsc_split: RscSplitMode,
    pub(crate) ctx: RscSplitContext,
    /// Primary client item names detected pre-opt (retained monotonically across post-opt
    /// reconciliation so newly devirtualized/inlined hook calls are added without dropping
    /// pre-opt detections).
    pub(crate) pre_opt_client_items: BTreeSet<JsName>,
}

/// Controls whether whole-program closed-world CHA, multi-target `ssa_pic`, and Phase C
/// `vtable_pics` may specialize indirect `dyn Trait` dispatch during lowering.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum DevirtWorldPolicy {
    /// Whole-program closed-world CHA + speculative vtable PICs (normal single-unit links, plain
    /// `chunk = "..."` code-split crates, `use-client = true` all-client crates, and
    /// `RscSplitMode::Auto` crates without an active or pending mixed server/client boundary).
    #[default]
    WholeProgram,
    /// Open-world CHA without speculative vtable PICs: an active or pending mixed RSC
    /// server/client boundary exists, so shared `dyn Trait` helpers must not acquire speculative
    /// call edges to client-only vtable methods in release builds.
    OpenForRscBoundary,
}

impl DevirtWorldPolicy {
    #[must_use]
    pub(crate) const fn allows_whole_program(self) -> bool {
        matches!(self, Self::WholeProgram)
    }

    #[must_use]
    pub(crate) const fn cache_tag(self) -> u8 {
        match self {
            Self::WholeProgram => 0,
            Self::OpenForRscBoundary => 1,
        }
    }
}

/// Upfront-validated effective options and single-vs-split target for one link run.
pub(crate) struct ResolvedLinkConfig<'a> {
    /// Effective options with attribute-discovered chunks and roles merged.
    pub(crate) opts: Opts,
    /// Validated output layout (`Single` or `Split`, with output path guaranteed in split mode).
    pub(crate) target: LinkTarget<'a>,
    /// Present when `--rsc-split` is active and `test_main` is `None`.
    pub(crate) rsc_reconcile: Option<RscReconcileConfig>,
    /// Whether whole-program CHA and speculative vtable PICs are allowed for this link.
    pub(crate) devirt_policy: DevirtWorldPolicy,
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
    #[cfg(test)]
    pub(super) fn resolve(
        dcx: &Sink,
        opts: &Opts,
        table: &BTreeMap<JsName, LinkItem>,
        output: Option<&'a Path>,
        test_main: Option<&str>,
    ) -> Option<Self> {
        let empty_specs = BTreeSet::new();
        Self::resolve_with_rsc(
            dcx,
            opts,
            table,
            output,
            test_main,
            RscSplitMode::Off,
            "",
            &empty_specs,
            &[],
        )
    }

    /// Resolves explicit, attribute-discovered, and (when `rsc_split` is enabled and an output path
    /// is available) automatic per-export RSC client/server boundary chunks.
    #[expect(
        clippy::too_many_arguments,
        reason = "link target resolver coordinates explicit/discovered chunks, test-main override, and RSC client inputs"
    )]
    pub(super) fn resolve_with_rsc(
        dcx: &Sink,
        opts: &Opts,
        table: &BTreeMap<JsName, LinkItem>,
        output: Option<&'a Path>,
        test_main: Option<&str>,
        rsc_split: RscSplitMode,
        crate_name: &str,
        rsc_client_specifiers: &BTreeSet<String>,
        rsc_local_dirs: &[PathBuf],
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
                target: LinkTarget::Single {
                    output,
                    use_client: false,
                },
                rsc_reconcile: None,
                devirt_policy: DevirtWorldPolicy::WholeProgram,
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
                    let chunk = decode_linkage_chunk_meta(item.linkage.chunk()).chunk?;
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

        let mut split_rsc_mode = SplitRscMode::Off;
        let mut rsc_reconcile: Option<RscReconcileConfig> = None;
        let mut devirt_policy = DevirtWorldPolicy::WholeProgram;
        if rsc_split.is_enabled() {
            let resolved_client_specs = resolve_local_client_specifiers(
                table,
                output,
                rsc_client_specifiers,
                rsc_local_dirs,
            );
            let ctx = RscSplitContext {
                client_specifiers: resolved_client_specs,
            };
            split_rsc_mode = SplitRscMode::ActivePlainPrimary(ctx.clone());
            let mut pre_opt_client_items = BTreeSet::new();
            if let Some(out_path) = output {
                let analysis = plan_rsc_client_split_with_hints(
                    dcx,
                    table,
                    &chunks,
                    crate_name,
                    out_path,
                    rsc_split,
                    &ctx.client_specifiers,
                    opts.esm_shim_module(),
                    &BTreeSet::new(),
                    false,
                    false,
                );
                pre_opt_client_items = analysis.client_items;
                match analysis.plan {
                    PrimaryRscPlan::NoClientDirective => {
                        // When multiple primary exports exist and client-tainted code exists in
                        // the table (e.g. a hook-using trait impl behind dynamic dispatch), keep
                        // optimization passes chunk-safe so post-opt devirtualization/inlining can
                        // promote `Single` -> `Split` without leaking single-unit sentinels or ABI.
                        if analysis.primary_export_count > 1 && analysis.has_any_client_taint {
                            if rsc_split == RscSplitMode::Auto {
                                devirt_policy = DevirtWorldPolicy::OpenForRscBoundary;
                            }
                            if chunks.is_empty() && opts.optimization_report().is_none() {
                                let marker_name = alloc_internal_rsc_chunk_name(
                                    esm.shared_chunk(),
                                    &unique_chunks,
                                );
                                unique_chunks.push((marker_name, "$mires_rsc_pending".to_owned()));
                            }
                        }
                    }
                    PrimaryRscPlan::AllClient => {
                        split_rsc_mode = SplitRscMode::ActiveClientPrimary(ctx.clone());
                    }
                    PrimaryRscPlan::MixedSplit {
                        split,
                        client_entries,
                    } => {
                        devirt_policy = DevirtWorldPolicy::OpenForRscBoundary;
                        let marker_name =
                            alloc_internal_rsc_chunk_name(esm.shared_chunk(), &unique_chunks);
                        let first_entry = client_entries
                            .first()
                            .expect("invariant: mixed RSC split has at least one client entry")
                            .clone();
                        unique_chunks.push((marker_name, first_entry));
                        chunks.insert(
                            split.chunk_label.clone(),
                            ChunkSpec {
                                entries: client_entries,
                            },
                        );
                        split_rsc_mode = SplitRscMode::ActiveMixedBarrel {
                            split,
                            ctx: ctx.clone(),
                        };
                    }
                }
            }
            rsc_reconcile = Some(RscReconcileConfig {
                crate_name: crate_name.to_owned(),
                rsc_split,
                ctx,
                pre_opt_client_items,
            });
        }

        let effective = opts
            .clone()
            .try_with_chunks(unique_chunks)
            .expect("validated chunk list satisfies EsmConfig invariants");

        if chunks.is_empty() {
            return Some(Self {
                opts: effective,
                target: LinkTarget::Single {
                    output,
                    use_client: split_rsc_mode.primary_use_client(),
                },
                rsc_reconcile,
                devirt_policy,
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
        let shared_name = if split_rsc_mode.is_active() && effective.shared_chunk() == "shared" {
            rsc_shared_chunk_label(crate_name, output)
        } else {
            effective.shared_chunk().as_str().to_owned()
        };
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
                rsc_mode: split_rsc_mode,
            },
            rsc_reconcile,
            devirt_policy,
        })
    }

    /// Re-runs RSC export classification against the post-optimization `table` right before chunk
    /// planning / single-unit finalization so devirtualization or inlining that pulls a React
    /// client hook/element into an export moves that export into the client boundary cleanly.
    pub(crate) fn reconcile_rsc_after_opt(
        &mut self,
        dcx: &Sink,
        table: &BTreeMap<JsName, LinkItem>,
        emit_warnings: bool,
    ) {
        let Some(reconcile) = self.rsc_reconcile.as_mut() else {
            return;
        };
        let Some(out_path) = (match &self.target {
            LinkTarget::Single { output, .. } => *output,
            LinkTarget::Split { output, .. } => Some(*output),
        }) else {
            return;
        };

        let mut base_chunks = match &self.target {
            LinkTarget::Single { .. } => BTreeMap::new(),
            LinkTarget::Split {
                chunks, rsc_mode, ..
            } => {
                let mut cloned = chunks.clone();
                if let Some(prev_split) = rsc_mode.rsc_client() {
                    cloned.remove(&prev_split.chunk_label);
                }
                cloned
            }
        };

        let analysis = plan_rsc_client_split_with_hints(
            dcx,
            table,
            &base_chunks,
            &reconcile.crate_name,
            out_path,
            reconcile.rsc_split,
            &reconcile.ctx.client_specifiers,
            self.opts.esm_shim_module(),
            &reconcile.pre_opt_client_items,
            emit_warnings,
            true,
        );
        reconcile.pre_opt_client_items.extend(analysis.client_items);

        let ctx = reconcile.ctx.clone();
        match analysis.plan {
            PrimaryRscPlan::NoClientDirective => match &mut self.target {
                LinkTarget::Single { use_client, .. } => {
                    *use_client = false;
                }
                LinkTarget::Split {
                    chunks, rsc_mode, ..
                } => {
                    *chunks = base_chunks;
                    *rsc_mode = SplitRscMode::ActivePlainPrimary(ctx);
                }
            },
            PrimaryRscPlan::AllClient => match &mut self.target {
                LinkTarget::Single { use_client, .. } => {
                    *use_client = true;
                }
                LinkTarget::Split {
                    chunks, rsc_mode, ..
                } => {
                    *chunks = base_chunks;
                    *rsc_mode = SplitRscMode::ActiveClientPrimary(ctx);
                }
            },
            PrimaryRscPlan::MixedSplit {
                split,
                client_entries,
            } => {
                base_chunks.insert(
                    split.chunk_label.clone(),
                    ChunkSpec {
                        entries: client_entries,
                    },
                );
                let shared_name = if self.opts.shared_chunk() == "shared" {
                    rsc_shared_chunk_label(&reconcile.crate_name, out_path)
                } else {
                    self.opts.shared_chunk().as_str().to_owned()
                };
                let file_name = out_path.file_name().and_then(|name| name.to_str());
                let chunk_ext = self.opts.chunk_ext().js_ext();
                let collides = base_chunks.keys().any(|chunk| {
                    file_name == Some(format!("{chunk}.js").as_str())
                        || file_name == Some(format!("{chunk}.{chunk_ext}").as_str())
                }) || file_name == Some(format!("{shared_name}.js").as_str())
                    || file_name == Some(format!("{shared_name}.{chunk_ext}").as_str());
                if collides {
                    dcx.err(
                        "the unsplit output path collides with an emitted chunk; choose a different output name",
                    );
                    return;
                }
                if self.opts.optimization_report().is_some() {
                    dcx.err(
                        "`js-opt-report` cannot be combined with `js-chunk` until reports account for each \
                         emitted chunk",
                    );
                }
                self.target = LinkTarget::Split {
                    output: out_path,
                    shared_name,
                    chunks: base_chunks,
                    rsc_mode: SplitRscMode::ActiveMixedBarrel { split, ctx },
                };
            }
        }
    }

    #[cfg(test)]
    pub(crate) const fn is_split(&self) -> bool {
        self.target.is_split()
    }
}

/// Whether attribute-discovered chunks are active for `opts` and `table`.
pub(crate) fn has_discovered_chunks(opts: &Opts, table: &BTreeMap<JsName, LinkItem>) -> bool {
    !matches!(opts.discover_chunks(), DiscoverChunks::Off)
        && table.values().any(|item| {
            decode_linkage_chunk_meta(item.linkage.chunk())
                .chunk
                .is_some()
        })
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
    shared_react: SharedChunkBucket<'a>,
}

impl<'a> ChunkPartition<'a> {
    fn bucket(&self, owner: ChunkOwner) -> &ChunkBucket<'a> {
        match owner {
            ChunkOwner::Entry(id) => &self.entries[id].bucket,
            ChunkOwner::Shared => &self.shared.bucket,
            ChunkOwner::SharedReact => &self.shared_react.bucket,
        }
    }

    fn bucket_mut(&mut self, owner: ChunkOwner) -> &mut ChunkBucket<'a> {
        match owner {
            ChunkOwner::Entry(id) => &mut self.entries[id].bucket,
            ChunkOwner::Shared => &mut self.shared.bucket,
            ChunkOwner::SharedReact => &mut self.shared_react.bucket,
        }
    }

    fn label(&self, owner: ChunkOwner) -> &'a str {
        self.bucket(owner).label
    }

    fn all_owners(&self) -> Vec<ChunkOwner> {
        self.entries
            .indices()
            .map(ChunkOwner::Entry)
            .chain([ChunkOwner::Shared, ChunkOwner::SharedReact])
            .collect()
    }

    fn iter_buckets(&self) -> impl Iterator<Item = (ChunkOwner, &ChunkBucket<'a>)> {
        self.entries
            .iter_enumerated()
            .map(|(id, entry)| (ChunkOwner::Entry(id), &entry.bucket))
            .chain([
                (ChunkOwner::Shared, &self.shared.bucket),
                (ChunkOwner::SharedReact, &self.shared_react.bucket),
            ])
    }

    fn roots(&self, owner: ChunkOwner) -> &[&'a JsName] {
        match owner {
            ChunkOwner::Entry(id) => &self.entries[id].plan.roots,
            ChunkOwner::Shared | ChunkOwner::SharedReact => &[],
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

/// Per-entry RSC reachability classification used to keep `shared.mjs` free of React-client
/// imports and prevent server code from importing through a `"use client"` boundary.
struct RscChunkIsolation<'a> {
    react_client_tainted: HashSet<&'a str>,
    has_universal: bool,
    universal_reachable: HashSet<&'a str>,
    non_client_reachable: HashSet<&'a str>,
    client_entry_chunks: BTreeSet<ChunkId>,
}

impl<'a> RscChunkIsolation<'a> {
    fn analyze(
        table: &'a BTreeMap<JsName, LinkItem>,
        partition: &ChunkPartition<'a>,
        primary_id: ChunkId,
        rsc_client_id: Option<ChunkId>,
        rsc_mode: &SplitRscMode,
        extra_roots: &BTreeSet<&str>,
    ) -> Self {
        let rsc_split = rsc_mode.is_active();
        let empty_specs = BTreeSet::new();
        let client_specifiers = rsc_mode.client_specifiers().unwrap_or(&empty_specs);
        let taint = RscTaintAnalysis::compute(table, client_specifiers, None, false);
        let mut has_universal = false;
        let mut universal_reachable: HashSet<&'a str> = HashSet::new();
        let mut non_client_reachable: HashSet<&'a str> = HashSet::new();
        let mut client_entry_chunks: BTreeSet<ChunkId> = BTreeSet::new();
        if !rsc_split && rsc_client_id.is_none() && taint.client_tainted.is_empty() {
            return Self {
                react_client_tainted: taint.client_tainted,
                has_universal,
                universal_reachable,
                non_client_reachable,
                client_entry_chunks,
            };
        }

        let mut universal_roots: Vec<JsName> = Vec::new();
        for (id, entry) in partition.entries.iter_enumerated() {
            if id == primary_id {
                let mut grouped_exports: BTreeMap<LogicalPrimaryExport, Vec<JsName>> =
                    BTreeMap::new();
                let mut ungrouped_roots: Vec<JsName> = Vec::new();
                for &root in &entry.plan.roots {
                    let item = &table[root];
                    if item.linkage.is_exported() {
                        grouped_exports
                            .entry(logical_primary_export(item))
                            .or_default()
                            .push(root.clone());
                    } else {
                        ungrouped_roots.push(root.clone());
                    }
                }
                let mut primary_has_non_client = false;
                for items in grouped_exports.into_values() {
                    let kind = taint.classify_names(&items);
                    if kind == RscExportKind::Universal {
                        has_universal = true;
                        universal_roots.extend(items);
                    }
                    if kind != RscExportKind::Client {
                        primary_has_non_client = true;
                    }
                }
                for root in ungrouped_roots {
                    let kind = taint.classify_name(&root);
                    if kind == RscExportKind::Universal {
                        if extra_roots.contains(root.as_str()) {
                            has_universal = true;
                        }
                        universal_roots.push(root);
                    }
                    if kind != RscExportKind::Client {
                        primary_has_non_client = true;
                    }
                }
                if rsc_client_id.is_some() || primary_has_non_client {
                    insert_table_keys(table, &entry.plan.reachable, &mut non_client_reachable);
                }
            } else if rsc_client_id == Some(id) {
                // Synthesized `"use client"` boundary chunk: client-only by construction.
            } else {
                match taint.classify_refs(&entry.plan.roots) {
                    RscExportKind::Universal => {
                        has_universal = true;
                        universal_roots.extend(entry.plan.roots.iter().copied().cloned());
                        insert_table_keys(table, &entry.plan.reachable, &mut non_client_reachable);
                    }
                    RscExportKind::Server => {
                        insert_table_keys(table, &entry.plan.reachable, &mut non_client_reachable);
                    }
                    RscExportKind::Client => {
                        if rsc_split
                            && !entry.plan.roots.is_empty()
                            && !entry.bucket.label.eq_ignore_ascii_case("ssr")
                        {
                            client_entry_chunks.insert(id);
                        }
                    }
                }
            }
        }

        if !universal_roots.is_empty() {
            let (u_reach, _) = reach_from(table, &universal_roots);
            insert_table_keys(table, &u_reach, &mut universal_reachable);
        }

        Self {
            react_client_tainted: taint.client_tainted,
            has_universal,
            universal_reachable,
            non_client_reachable,
            client_entry_chunks,
        }
    }

    /// Moves React-client-tainted `ChunkOwner::Shared` items out of `shared.mjs`:
    /// - When a synthesized RSC client boundary chunk exists and no non-client chunk needs the
    ///   item (e.g. shared across manual client chunks `modal` + `drawer`, or between `client_id`
    ///   and a manual client chunk), moves it into `Entry(client_id)`.
    /// - Otherwise, when pure universal exports exist, isolates it into `ChunkOwner::SharedReact`
    ///   (`<shared_name>.react.<ext>`, no `"use client"`), so both client chunks and server SSR
    ///   code can import it directly without crossing a `"use client"` boundary while `shared.mjs`
    ///   remains 100% React-free.
    fn isolate_shared(
        &self,
        owner: &mut BTreeMap<&'a JsName, ChunkOwner>,
        rsc_client_id: Option<ChunkId>,
    ) {
        if self.react_client_tainted.is_empty() || (rsc_client_id.is_none() && !self.has_universal)
        {
            return;
        }
        for (&name, at) in owner {
            if *at != ChunkOwner::Shared
                || !self.react_client_tainted.contains(name.as_str())
                || self.universal_reachable.contains(name.as_str())
            {
                continue;
            }
            if let Some(client_id) = rsc_client_id {
                if !self.non_client_reachable.contains(name.as_str()) {
                    *at = ChunkOwner::Entry(client_id);
                    continue;
                }
            }
            if self.has_universal {
                *at = ChunkOwner::SharedReact;
            }
        }
    }
}

fn insert_table_keys<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    names: &[JsName],
    dest: &mut HashSet<&'a str>,
) {
    for name in names {
        if let Some((key, _)) = table.get_key_value(name) {
            dest.insert(key.as_str());
        }
    }
}

/// Every binding reached from several entries lives in shared, except pinned named entry
/// points. External imports instead declare a local binding in every unit that uses them.
#[expect(
    clippy::too_many_arguments,
    reason = "split-chunk planner coordinates explicit chunk specs, optional synthesized RSC client split, CGU map, and diagnostics"
)]
pub(super) fn plan_chunks(
    dcx: &Sink,
    opts: &Opts,
    table: &BTreeMap<JsName, LinkItem>,
    cgu_map: &CguPartitionMap,
    shared_name: &str,
    chunks: &BTreeMap<String, ChunkSpec>,
    rsc_mode: &SplitRscMode,
    label: &str,
) -> Option<PlannedChunks> {
    let rsc_client = rsc_mode.rsc_client();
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
    let mut rsc_client_id: Option<ChunkId> = None;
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
            let id = entries.push(EntryChunkBucket::new(name, roots, table));
            if rsc_client.is_some_and(|rsc| rsc.chunk_label == *name) {
                rsc_client_id = Some(id);
            }
        }
    }
    if missing {
        return None;
    }

    // A dot is never valid in a user-supplied chunk name.
    let shared_react_name = format!("{shared_name}.react");
    let mut partition = ChunkPartition {
        primary: primary_id,
        entries,
        shared: SharedChunkBucket {
            bucket: ChunkBucket::new(shared_name),
        },
        shared_react: SharedChunkBucket {
            bucket: ChunkBucket::new(&shared_react_name),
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

    let rsc_isolation = RscChunkIsolation::analyze(
        table,
        &partition,
        primary_id,
        rsc_client_id,
        rsc_mode,
        &extra_roots,
    );

    // Only named entries have stable filenames. Cargo can rename the primary during
    // publication, so no other unit may import from it. A primary export needed by a
    // named chunk lives in shared and is re-exported from the primary.
    let mut reported = BTreeSet::new();
    for (id, entry) in partition.entries.iter_enumerated() {
        if id != primary_id {
            let is_rsc_client = rsc_client_id == Some(id);
            for &root in &entry.plan.roots {
                if is_rsc_client && rsc_isolation.non_client_reachable.contains(root.as_str()) {
                    // Shared between a non-client export (e.g. `renderSsr`) and the synthesized
                    // `"use client"` chunk: keep it out of `<crate>.client.mjs` so server code
                    // never imports through a `"use client"` boundary; `<crate>.client.mjs`
                    // re-exports it as a live binding from the shared chunk.
                    continue;
                }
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

    rsc_isolation.isolate_shared(&mut owner, rsc_client_id);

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
        let can_live_reexport = at == primary
            || rsc_client_id.is_some_and(|client_id| at == ChunkOwner::Entry(client_id));
        for (&from, names) in &partition.bucket(at).imported {
            assert_ne!(
                from, primary,
                "no imports from the relocatable primary module"
            );
            let label = partition.label(from);
            let mut internal = Vec::new();
            for &name in names {
                let item = &table[name];
                if can_live_reexport
                    && matches!(from, ChunkOwner::Shared | ChunkOwner::SharedReact)
                    && item.linkage.is_exported()
                    && partition.roots(at).contains(&name)
                {
                    // Keep the entry's public name and declaration on the imported live
                    // binding, without copying its implementation or initializer.
                    let mut import = cross_chunk_import(label, chunk_ext, [name], opts);
                    import.name = name.clone();
                    import.linkage = item.linkage.clone();
                    import.dts = item.dts.clone();
                    import.fn_abi_params = item
                        .jir
                        .summary()
                        .and_then(|summary| summary.abi())
                        .map(|abi| abi.parameters);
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
        .enumerate()
        .map(|(idx, entry)| {
            let id = ChunkId::new(idx);
            let use_client = if id == primary_id {
                rsc_client_id.is_none() && rsc_mode.primary_use_client()
            } else {
                rsc_isolation.client_entry_chunks.contains(&id)
            };
            PlannedEntryBucket {
                roots: entry.plan.roots.into_iter().cloned().collect(),
                use_client,
                bucket: entry.bucket.into_planned(),
            }
        })
        .collect();
    let planned_rsc_client =
        rsc_client
            .zip(rsc_client_id)
            .map(|(rsc, chunk_id)| PlannedRscClient {
                chunk_id,
                reexported_names: rsc.reexported_names.clone(),
                reexports_default: rsc.reexports_default,
            });
    Some(PlannedChunks {
        primary: partition.primary,
        entries: planned_entries,
        shared: partition.shared.bucket.into_planned(),
        shared_react: partition.shared_react.bucket.into_planned(),
        rsc_client: planned_rsc_client,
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
    let mut units: Vec<Unit<'_>> = Vec::with_capacity(planned.entries.len() + 2);
    let mut unit_owners: Vec<ChunkOwner> = Vec::with_capacity(planned.entries.len() + 2);
    for (at, bucket) in planned.iter_buckets() {
        // Optional shared chunks are written only when they own at least one item: `shared`'s
        // absence is how mires-build reads "two chunks had nothing in common".
        if matches!(at, ChunkOwner::Shared | ChunkOwner::SharedReact) && bucket.owned_empty {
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
            match &planned.rsc_client {
                Some(rsc) => {
                    let client_label = &planned.entries[rsc.chunk_id].bucket.label;
                    UnitDest::RscBarrelFile {
                        path: output.to_owned(),
                        client_reexport: ClientReexport {
                            specifier: format!("./{client_label}.{chunk_ext}"),
                            named: rsc.reexported_names.clone(),
                            default: rsc.reexports_default,
                        },
                    }
                }
                None if planned.entries[planned.primary].use_client => {
                    UnitDest::ClientEntryFile(output.to_owned())
                }
                None => UnitDest::File(output.to_owned()),
            }
        } else if planned.is_rsc_client(at) {
            UnitDest::ClientBoundaryFile(
                output.with_file_name(format!("{}.{chunk_ext}", bucket.label)),
            )
        } else if matches!(at, ChunkOwner::Shared | ChunkOwner::SharedReact) {
            let path = output.with_file_name(format!("{}.{chunk_ext}", bucket.label));
            if at == ChunkOwner::SharedReact && path == output {
                dcx.err(
                    "the primary output path collides with the React shared chunk; choose a \
                     different output name",
                );
                return None;
            }
            UnitDest::SharedFile(path)
        } else {
            let ChunkOwner::Entry(entry_id) = at else {
                unreachable!("non-shared chunk owner must be Entry")
            };
            let path = output.with_file_name(format!("{}.{chunk_ext}", bucket.label));
            if planned.entries[entry_id].use_client {
                UnitDest::ClientEntryFile(path)
            } else {
                UnitDest::File(path)
            }
        };
        units.push(Unit {
            label: bucket.label.clone(),
            dest,
            items,
            exports: bucket.exported.iter().collect(),
            test_main: None,
        });
        unit_owners.push(at);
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
            InlineRuntime::Local(super::emit::LocalRuntimeSpecialization::CONSERVATIVE),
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
    for ((at, unit), printed) in unit_owners
        .into_iter()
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

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum LogicalPrimaryExport {
    Named(String),
    Default,
}

fn is_react_server_specifier(spec: &str) -> bool {
    spec == "react-dom/server"
        || spec.starts_with("react-dom/server.")
        || spec.starts_with("react-dom/server/")
}

fn is_react_dom_server_export(name: &str) -> bool {
    matches!(
        name,
        "preconnect" | "preload" | "preloadModule" | "preinit" | "preinitModule" | "prefetchDNS"
    )
}

/// Extracts named import bindings from a single ESM `import { a, b as c } from "..."` item.
/// Returns `None` for default imports, namespace imports, side-effect imports, or complex forms.
fn extract_named_imports_from_js(js: &str) -> Option<Vec<String>> {
    let tokens: Vec<Token> = jslex::Lexer::new(js)
        .filter(|tok| !tok.is_trivia())
        .collect();
    let import_pos = tokens
        .iter()
        .position(|t| t.kind == TokenKind::Ident && t.text(js) == "import")?;
    let brace_open = import_pos + 1;
    if tokens.get(brace_open)?.text(js) != "{" {
        return None;
    }
    let mut names = Vec::new();
    let mut i = brace_open + 1;
    while i < tokens.len() {
        let tok_txt = tokens[i].text(js);
        if tok_txt == "}" {
            return (!names.is_empty()).then_some(names);
        }
        if tok_txt == "," {
            i += 1;
            continue;
        }
        if tokens[i].kind != TokenKind::Ident {
            return None;
        }
        let exported = tok_txt.to_owned();
        i += 1;
        if tokens
            .get(i)
            .is_some_and(|t| t.kind == TokenKind::Ident && t.text(js) == "as")
        {
            i += 1;
            if tokens.get(i)?.kind != TokenKind::Ident {
                return None;
            }
            i += 1;
        }
        names.push(exported);
    }
    None
}

fn is_react_client_import_item(item: &LinkItem, spec: &str) -> bool {
    if !is_react_client_specifier(spec) {
        return false;
    }
    if spec == "react-dom" {
        if let Some(SynthesizedItem::ExternImport { exported_name, .. }) = item.synthesized.as_ref()
        {
            if is_react_dom_server_export(exported_name) {
                return false;
            }
        } else if !item.js.is_empty() {
            if let Some(names) = extract_named_imports_from_js(&item.js) {
                if names.iter().all(|n| is_react_dom_server_export(n)) {
                    return false;
                }
            }
        }
    }
    true
}

fn is_react_client_specifier(spec: &str) -> bool {
    !is_react_server_specifier(spec)
        && (spec == "react"
            || spec.starts_with("react/")
            || spec == "react-dom"
            || spec == "react-dom/client")
}

fn extract_import_specifier_from_js(js: &str) -> Option<String> {
    let mut prev: Option<Token> = None;
    for tok in jslex::Lexer::new(js).filter(|tok| !tok.is_trivia()) {
        if tok.kind == TokenKind::String
            && prev.is_some_and(|p| {
                p.kind == TokenKind::Ident && matches!(p.text(js), "from" | "import")
            })
        {
            let raw = tok.text(js);
            if let Some(inner) = raw
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .or_else(|| raw.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
            {
                return Some(inner.to_owned());
            }
        }
        prev = Some(tok);
    }
    None
}

fn import_module_specifier(item: &LinkItem) -> Option<Cow<'_, str>> {
    if item.kind != ItemKind::Import || item.name.as_str() == super::SHIM_NAMESPACE {
        return None;
    }
    if let Some(SynthesizedItem::ExternImport { module, .. }) = item.synthesized.as_ref() {
        return Some(Cow::Borrowed(module.as_str()));
    }
    if !item.js.is_empty() {
        if let Some(spec) = extract_import_specifier_from_js(&item.js) {
            return Some(Cow::Owned(spec));
        }
    }
    (!item.debug_path.is_empty()).then_some(Cow::Borrowed(item.debug_path.as_str()))
}

/// React's well-known global `Symbol.for(...)` element/fragment registry keys used when release
/// `rsx!` lowering constructs `{ $$typeof: Symbol.for("react.transitional.element"), ... }`
/// directly without importing `react` or `react/jsx-runtime`.
const REACT_ELEMENT_SYMBOLS: [&str; 3] = [
    "react.transitional.element",
    "react.element",
    "react.fragment",
];

fn is_react_element_symbol(s: &str) -> bool {
    REACT_ELEMENT_SYMBOLS.contains(&s)
}

fn unquote_js_string_token(raw: &str) -> Option<&str> {
    raw.strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| raw.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
}

fn js_contains_react_element_symbol(js: &str) -> bool {
    for tok in jslex::Lexer::new(js) {
        if tok.kind != TokenKind::String {
            continue;
        }
        if unquote_js_string_token(tok.text(js)).is_some_and(is_react_element_symbol) {
            return true;
        }
    }
    false
}

struct ReactSymbolTargets {
    str_ids: [Option<StrId>; 3],
    block_bytes_ids: Vec<BytesId>,
}

impl ReactSymbolTargets {
    fn from_interns(interns: &Interns) -> Self {
        let str_ids = REACT_ELEMENT_SYMBOLS.map(|sym| interns.str_id(sym));
        let mut block_bytes_ids = Vec::new();
        for (idx, bytes) in interns.bytes.iter().enumerate() {
            if let Ok(text) = std::str::from_utf8(bytes) {
                if let Ok(block) = Block::decode(text) {
                    if js_contains_react_element_symbol(&block.text) {
                        block_bytes_ids.push(BytesId::new(idx));
                    }
                }
            }
        }
        Self {
            str_ids,
            block_bytes_ids,
        }
    }

    fn is_empty(&self) -> bool {
        self.str_ids.iter().all(Option::is_none) && self.block_bytes_ids.is_empty()
    }

    fn has_str(&self, id: StrId) -> bool {
        self.str_ids.contains(&Some(id))
    }

    fn has_block(&self, id: BytesId) -> bool {
        self.block_bytes_ids.contains(&id)
    }
}

fn const_tree_references_react_element_symbol(
    root: &ConstTree,
    targets: &ReactSymbolTargets,
) -> bool {
    let mut work = vec![root];
    while let Some(tree) = work.pop() {
        match tree {
            ConstTree::Str(id) if targets.has_str(*id) => return true,
            ConstTree::Aggregate(fields)
            | ConstTree::Variant { fields, .. }
            | ConstTree::Slice(fields)
            | ConstTree::ConstSlot {
                elements: fields, ..
            } => work.extend(fields),
            ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => work.push(inner),
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Global { .. }
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. } => {}
        }
    }
    false
}

fn operand_references_react_element_symbol(op: &Operand, targets: &ReactSymbolTargets) -> bool {
    match &op.kind {
        OperandKind::Constant(constant) => match constant {
            Constant::String(id) => targets.has_str(*id),
            Constant::Memory(tree) => const_tree_references_react_element_symbol(tree, targets),
            Constant::ZeroSized | Constant::Scalar { .. } | Constant::Pointer { .. } => false,
        },
        OperandKind::Copy(_) | OperandKind::Move(_) | OperandKind::RuntimeCheck(_) => false,
    }
}

fn rvalue_references_react_element_symbol(value: &Rvalue, targets: &ReactSymbolTargets) -> bool {
    match value {
        Rvalue::Use(op)
        | Rvalue::Repeat { value: op, .. }
        | Rvalue::Cast { value: op, .. }
        | Rvalue::Unary { value: op, .. }
        | Rvalue::WrapUnsafeBinder(op) => operand_references_react_element_symbol(op, targets),
        Rvalue::Binary { left, right, .. } => {
            operand_references_react_element_symbol(left, targets)
                || operand_references_react_element_symbol(right, targets)
        }
        Rvalue::Aggregate { operands, .. } => operands
            .iter()
            .any(|op| operand_references_react_element_symbol(op, targets)),
        Rvalue::Reference { .. }
        | Rvalue::RawPointer { .. }
        | Rvalue::Discriminant(_)
        | Rvalue::CopyForDeref(_)
        | Rvalue::Reborrow { .. } => false,
    }
}

fn body_references_react_element_symbol(body: &Body, targets: &ReactSymbolTargets) -> bool {
    match body {
        Body::Function(func) => {
            for block in &func.blocks {
                for stmt in &block.statements {
                    let hit = match &stmt.kind {
                        StatementKind::Assign { value, .. } => {
                            rvalue_references_react_element_symbol(value, targets)
                        }
                        StatementKind::Assume(op) => {
                            operand_references_react_element_symbol(op, targets)
                        }
                        StatementKind::CopyNonOverlapping {
                            source,
                            destination,
                            count,
                        } => [source, destination, count]
                            .into_iter()
                            .any(|op| operand_references_react_element_symbol(op, targets)),
                        StatementKind::SetDiscriminant { .. }
                        | StatementKind::StorageLive(_)
                        | StatementKind::StorageDead(_)
                        | StatementKind::Nop => false,
                    };
                    if hit {
                        return true;
                    }
                }
                match &block.terminator {
                    Terminator::Call(call) => {
                        if matches!(
                            call.semantic,
                            CallSemantic::Host(HostPayload::Block(bytes_id))
                                if targets.has_block(bytes_id)
                        ) {
                            return true;
                        }
                        if call
                            .arguments
                            .iter()
                            .any(|arg| operand_references_react_element_symbol(arg, targets))
                        {
                            return true;
                        }
                        if let Callee::Indirect { function, .. } = &call.callee {
                            if operand_references_react_element_symbol(function, targets) {
                                return true;
                            }
                        }
                    }
                    Terminator::Switch { discriminant, .. } => {
                        if operand_references_react_element_symbol(discriminant, targets) {
                            return true;
                        }
                    }
                    Terminator::Assert {
                        condition, message, ..
                    } => {
                        if operand_references_react_element_symbol(condition, targets) {
                            return true;
                        }
                        let mut hit = false;
                        message.for_each_operand(|op| {
                            if !hit && operand_references_react_element_symbol(op, targets) {
                                hit = true;
                            }
                        });
                        if hit {
                            return true;
                        }
                    }
                    Terminator::Drop { .. }
                    | Terminator::Goto(_)
                    | Terminator::Return
                    | Terminator::Unreachable
                    | Terminator::UnwindResume
                    | Terminator::UnwindTerminate(_)
                    | Terminator::FalseEdge { .. }
                    | Terminator::FalseUnwind { .. } => {}
                }
            }
            false
        }
        Body::Static(static_body) => {
            const_tree_references_react_element_symbol(&static_body.init, targets)
        }
        Body::Vtable(_) => false,
    }
}

/// Cached detector for items that construct React elements directly via React's global
/// `Symbol.for(...)` element/fragment keys (both pre-lowering JIR bodies and post-lowering JS).
#[derive(Default)]
struct ReactElementDetector<'a> {
    interns_targets: HashMap<InternsKey<'a>, ReactSymbolTargets>,
    item_cache: HashMap<&'a str, bool>,
}

impl<'a> ReactElementDetector<'a> {
    fn item_constructs_react_element(&mut self, name: &'a JsName, item: &'a LinkItem) -> bool {
        if let Some(&cached) = self.item_cache.get(name.as_str()) {
            return cached;
        }
        let found = self.compute_item_constructs_react_element(item);
        self.item_cache.insert(name.as_str(), found);
        found
    }

    fn compute_item_constructs_react_element(&mut self, item: &'a LinkItem) -> bool {
        if !item.js.is_empty() && js_contains_react_element_symbol(&item.js) {
            return true;
        }
        match &item.jir {
            LinkJir::Decoded { body, .. } => {
                let Some(interns) = item.jir.interns() else {
                    return false;
                };
                let targets = self.targets_for_interns(interns);
                !targets.is_empty() && body_references_react_element_symbol(body, targets)
            }
            LinkJir::Encoded {
                summary, object, ..
            }
            | LinkJir::EvictedFn {
                summary, object, ..
            } => {
                if !summary.has_body() {
                    return false;
                }
                let Ok(interns) = object.interns() else {
                    return false;
                };
                let targets = self.targets_for_interns(interns);
                if targets.is_empty() {
                    return false;
                }
                match object.decode_verified_body_only(summary) {
                    Ok(Some(body)) => body_references_react_element_symbol(&body, targets),
                    Ok(None) | Err(_) => false,
                }
            }
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } => false,
        }
    }

    fn targets_for_interns(&mut self, interns: &'a Interns) -> &ReactSymbolTargets {
        self.interns_targets
            .entry(InternsKey::of(interns))
            .or_insert_with(|| ReactSymbolTargets::from_interns(interns))
    }
}

fn logical_primary_export(item: &LinkItem) -> LogicalPrimaryExport {
    match ExportWireName::parse(export_name_of_link(item)) {
        ExportWireName::Class {
            is_default: true, ..
        }
        | ExportWireName::DefaultItem(_) => LogicalPrimaryExport::Default,
        ExportWireName::Class {
            name: class_name,
            is_default: false,
            ..
        } => LogicalPrimaryExport::Named(class_name.to_owned()),
        ExportWireName::Plain(_) => LogicalPrimaryExport::Named(item.name.to_string()),
    }
}

fn is_node_builtin_specifier(spec: &str) -> bool {
    spec.starts_with("node:")
}

/// Normalizes a relative POSIX module specifier (`./...` or `../...`) by collapsing `.` and
/// interior `dir/..` segments without ever matching bare filenames or non-relative packages.
fn normalize_relative_specifier(spec: &str) -> Option<String> {
    if !(spec.starts_with("./") || spec.starts_with("../"))
        || spec.contains('\\')
        || spec.contains('\0')
    {
        return None;
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in spec.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|&last| last != "..") {
                    parts.pop();
                } else {
                    parts.push("..");
                }
            }
            normal => parts.push(normal),
        }
    }
    if parts.is_empty() {
        return None;
    }
    if parts[0] == ".." {
        Some(parts.join("/"))
    } else {
        Some(format!("./{}", parts.join("/")))
    }
}

fn matches_client_specifier(spec: &str, client_specifiers: &BTreeSet<String>) -> bool {
    if client_specifiers.contains(spec) {
        return true;
    }
    normalize_relative_specifier(spec)
        .is_some_and(|normalized| client_specifiers.contains(&normalized))
}

fn matches_shim_specifier(spec: &str, shim_module: Option<&str>) -> bool {
    let Some(shim) = shim_module.filter(|s| !s.is_empty()) else {
        return false;
    };
    if spec == shim {
        return true;
    }
    match (
        normalize_relative_specifier(spec),
        normalize_relative_specifier(shim),
    ) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

fn is_non_react_external_specifier(
    spec: &str,
    client_specifiers: &BTreeSet<String>,
    shim_module: Option<&str>,
) -> bool {
    !spec.is_empty()
        && !is_react_server_specifier(spec)
        && !is_react_client_specifier(spec)
        && !matches_client_specifier(spec, client_specifiers)
        && !matches_shim_specifier(spec, shim_module)
        && !is_node_builtin_specifier(spec)
}

const LOCAL_JS_TS_RESOLVE_EXTS: &[&str] =
    &[".tsx", ".ts", ".mts", ".cts", ".jsx", ".js", ".mjs", ".cjs"];

fn resolve_local_module_file(base: &Path, spec: &str) -> Option<PathBuf> {
    if spec.contains('\\') || spec.contains('\0') {
        return None;
    }
    let mut candidate = base.to_path_buf();
    for seg in spec.split('/') {
        match seg {
            "" | "." => {}
            ".." => candidate.push(".."),
            normal => candidate.push(normal),
        }
    }
    if candidate.is_file() {
        return Some(candidate);
    }
    if let Some(ext) = candidate.extension().and_then(|e| e.to_str()) {
        let ts_fallbacks: &[&str] = match ext {
            "js" => &["ts", "tsx"],
            "jsx" => &["tsx", "ts"],
            "mjs" => &["mts", "ts", "tsx"],
            "cjs" => &["cts", "ts"],
            _ => &[],
        };
        for fallback in ts_fallbacks {
            let alt = candidate.with_extension(fallback);
            if alt.is_file() {
                return Some(alt);
            }
        }
    }
    for ext in LOCAL_JS_TS_RESOLVE_EXTS {
        let mut os = candidate.as_os_str().to_os_string();
        os.push(ext);
        let with_ext = PathBuf::from(os);
        if with_ext.is_file() {
            return Some(with_ext);
        }
    }
    if candidate.is_dir() {
        for ext in LOCAL_JS_TS_RESOLVE_EXTS {
            let idx = candidate.join(format!("index{ext}"));
            if idx.is_file() {
                return Some(idx);
            }
        }
    }
    None
}

fn has_leading_use_client_directive(text: &str) -> bool {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = if bytes.starts_with(b"\xef\xbb\xbf") {
        3
    } else {
        0
    };
    if i + 1 < len && bytes[i] == b'#' && bytes[i + 1] == b'!' {
        while i < len && bytes[i] != b'\n' {
            i += 1;
        }
    }
    loop {
        while i < len {
            let ch = bytes[i];
            if ch.is_ascii_whitespace() {
                i += 1;
                continue;
            }
            if ch == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
                i += 2;
                while i < len && bytes[i] != b'\n' && bytes[i] != b'\r' {
                    i += 1;
                }
                continue;
            }
            if ch == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                i += 2;
                while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = if i + 1 < len { i + 2 } else { len };
                continue;
            }
            break;
        }
        if i >= len || !matches!(bytes[i], b'"' | b'\'') {
            return false;
        }
        let quote = bytes[i];
        let start = i + 1;
        i = start;
        while i < len && bytes[i] != quote {
            if bytes[i] == b'\\' || bytes[i] == b'\n' || bytes[i] == b'\r' {
                return false;
            }
            i += 1;
        }
        if i >= len {
            return false;
        }
        let literal = &text[start..i];
        i += 1;
        while i < len && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        let is_directive_end = i >= len
            || matches!(bytes[i], b';' | b'\n' | b'\r')
            || (bytes[i] == b'/' && i + 1 < len && matches!(bytes[i + 1], b'/' | b'*'));
        if !is_directive_end {
            return false;
        }
        if literal == "use client" {
            return true;
        }
        if literal == "use server" {
            return false;
        }
        if i < len && bytes[i] == b';' {
            i += 1;
        }
    }
}

fn file_has_leading_use_client(path: &Path) -> bool {
    let Ok(file) = fs::File::open(path) else {
        return false;
    };
    let mut buf = Vec::new();
    if file.take(8192).read_to_end(&mut buf).is_err() {
        return false;
    }
    let text = String::from_utf8_lossy(&buf);
    has_leading_use_client_directive(&text)
}

fn resolve_local_client_specifiers(
    table: &BTreeMap<JsName, LinkItem>,
    output: Option<&Path>,
    explicit_client_specifiers: &BTreeSet<String>,
    local_dirs: &[PathBuf],
) -> BTreeSet<String> {
    let mut resolved = BTreeSet::new();
    for spec in explicit_client_specifiers {
        resolved.insert(spec.clone());
        if let Some(normalized) = normalize_relative_specifier(spec) {
            resolved.insert(normalized);
        }
    }

    // Prefer explicit local project directories (`crate/src`, `crate`, `js_dir`) ahead of the
    // linker output directory (`target/.../deps`) so source files are resolved consistently.
    let mut search_dirs: Vec<&Path> = Vec::with_capacity(local_dirs.len() + 1);
    for dir in local_dirs {
        if !search_dirs.contains(&dir.as_path()) {
            search_dirs.push(dir.as_path());
        }
    }
    if let Some(parent) = output
        .and_then(Path::parent)
        .filter(|p| !p.as_os_str().is_empty())
    {
        if !search_dirs.contains(&parent) {
            search_dirs.push(parent);
        }
    }
    if search_dirs.is_empty() {
        return resolved;
    }

    for item in table.values() {
        let Some(spec) = import_module_specifier(item) else {
            continue;
        };
        if matches_client_specifier(&spec, &resolved)
            || is_react_client_specifier(&spec)
            || is_react_server_specifier(&spec)
        {
            continue;
        }
        let Some(normalized) = normalize_relative_specifier(&spec) else {
            continue;
        };
        for &base in &search_dirs {
            if let Some(file_path) = resolve_local_module_file(base, &normalized) {
                if file_has_leading_use_client(&file_path) {
                    resolved.insert(spec.into_owned());
                    resolved.insert(normalized);
                }
                break;
            }
        }
    }
    resolved
}

/// Linear $O(V + E)$ reverse-BFS RSC taint sets across the whole program item graph.
struct RscTaintAnalysis<'a> {
    server_tainted: HashSet<&'a str>,
    client_tainted: HashSet<&'a str>,
    non_react_ext_tainted: HashSet<&'a str>,
}

impl<'a> RscTaintAnalysis<'a> {
    fn compute(
        table: &'a BTreeMap<JsName, LinkItem>,
        client_specifiers: &BTreeSet<String>,
        shim_module: Option<&str>,
        track_non_react_ext: bool,
    ) -> Self {
        let mut reverse_refs: HashMap<&'a str, Vec<&'a str>> = HashMap::with_capacity(table.len());
        let mut server_seeds: Vec<&'a str> = Vec::new();
        let mut import_client_seeds: Vec<&'a str> = Vec::new();
        let mut explicit_client_seeds: Vec<&'a str> = Vec::new();
        let mut non_react_ext_seeds: Vec<&'a str> = Vec::new();

        for (name, item) in table {
            let name_str = name.as_str();
            if let Some(spec) = import_module_specifier(item) {
                if is_react_server_specifier(&spec) {
                    server_seeds.push(name_str);
                } else if is_react_client_import_item(item, &spec)
                    || matches_client_specifier(&spec, client_specifiers)
                {
                    import_client_seeds.push(name_str);
                } else if track_non_react_ext
                    && is_non_react_external_specifier(&spec, client_specifiers, shim_module)
                {
                    non_react_ext_seeds.push(name_str);
                }
            }
            if decode_linkage_chunk_meta(item.linkage.chunk()).is_client {
                explicit_client_seeds.push(name_str);
            }
            for dep in &item.refs {
                reverse_refs.entry(dep.as_str()).or_default().push(name_str);
            }
        }

        let server_tainted = propagate_reverse_taint(server_seeds, &reverse_refs);
        let mut client_tainted = propagate_reverse_taint(import_client_seeds, &reverse_refs);

        let mut extra_client_seeds: Vec<&'a str> = Vec::new();
        for seed in explicit_client_seeds {
            if !client_tainted.contains(seed) {
                extra_client_seeds.push(seed);
            }
        }

        let mut detector = ReactElementDetector::default();
        for (name, item) in table {
            let name_str = name.as_str();
            if server_tainted.contains(name_str) || client_tainted.contains(name_str) {
                continue;
            }
            if detector.item_constructs_react_element(name, item) {
                extra_client_seeds.push(name_str);
            }
        }
        extend_reverse_taint(&mut client_tainted, extra_client_seeds, &reverse_refs);

        let non_react_ext_tainted = if track_non_react_ext {
            propagate_reverse_taint(non_react_ext_seeds, &reverse_refs)
        } else {
            HashSet::new()
        };

        Self {
            server_tainted,
            client_tainted,
            non_react_ext_tainted,
        }
    }

    fn classify_name(&self, name: &JsName) -> RscExportKind {
        let s = name.as_str();
        if self.server_tainted.contains(s) {
            RscExportKind::Server
        } else if self.client_tainted.contains(s) {
            RscExportKind::Client
        } else {
            RscExportKind::Universal
        }
    }

    fn classify_names(&self, items: &[JsName]) -> RscExportKind {
        let mut has_client = false;
        for name in items {
            let s = name.as_str();
            if self.server_tainted.contains(s) {
                return RscExportKind::Server;
            }
            if self.client_tainted.contains(s) {
                has_client = true;
            }
        }
        if has_client {
            RscExportKind::Client
        } else {
            RscExportKind::Universal
        }
    }

    fn classify_refs(&self, items: &[&JsName]) -> RscExportKind {
        let mut has_client = false;
        for name in items {
            let s = name.as_str();
            if self.server_tainted.contains(s) {
                return RscExportKind::Server;
            }
            if self.client_tainted.contains(s) {
                has_client = true;
            }
        }
        if has_client {
            RscExportKind::Client
        } else {
            RscExportKind::Universal
        }
    }
}

fn propagate_reverse_taint<'a>(
    seeds: Vec<&'a str>,
    reverse_refs: &HashMap<&'a str, Vec<&'a str>>,
) -> HashSet<&'a str> {
    let mut tainted = HashSet::with_capacity(seeds.len());
    extend_reverse_taint(&mut tainted, seeds, reverse_refs);
    tainted
}

fn extend_reverse_taint<'a>(
    tainted: &mut HashSet<&'a str>,
    seeds: Vec<&'a str>,
    reverse_refs: &HashMap<&'a str, Vec<&'a str>>,
) {
    let mut queue = VecDeque::with_capacity(seeds.len());
    for seed in seeds {
        if tainted.insert(seed) {
            queue.push_back(seed);
        }
    }
    while let Some(cur) = queue.pop_front() {
        if let Some(parents) = reverse_refs.get(cur) {
            for &parent in parents {
                if tainted.insert(parent) {
                    queue.push_back(parent);
                }
            }
        }
    }
}

fn rsc_crate_stem(crate_name: &str, output: &Path) -> String {
    let raw_stem = if !crate_name.is_empty() && crate_name != "program" {
        crate_name
    } else {
        output
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("program")
    };
    let sanitized: String = raw_stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.is_empty() {
        "program".to_owned()
    } else {
        sanitized
    }
}

fn rsc_client_chunk_label(crate_name: &str, output: &Path) -> String {
    format!("{}.client", rsc_crate_stem(crate_name, output))
}

fn rsc_shared_chunk_label(crate_name: &str, output: &Path) -> String {
    format!("{}.shared", rsc_crate_stem(crate_name, output))
}

fn alloc_internal_rsc_chunk_name(
    shared_chunk: &ChunkName,
    existing: &[(ChunkName, String)],
) -> ChunkName {
    let is_taken =
        |cand: &str| shared_chunk == cand || existing.iter().any(|(name, _)| name.as_str() == cand);
    if !is_taken("$mires_rsc_client") {
        return ChunkName::parse("$mires_rsc_client").expect("valid internal chunk marker");
    }
    let mut suffix = 1u32;
    loop {
        let cand = format!("$mires_rsc_client_{suffix}");
        if !is_taken(&cand) {
            return ChunkName::parse(&cand).expect("valid internal chunk marker");
        }
        suffix += 1;
    }
}

struct PrimaryRscAnalysis {
    plan: PrimaryRscPlan,
    client_items: BTreeSet<JsName>,
    primary_export_count: usize,
    has_any_client_taint: bool,
}

#[cfg(test)]
fn plan_rsc_client_split(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    existing_chunks: &BTreeMap<String, ChunkSpec>,
    crate_name: &str,
    output: &Path,
    client_specifiers: &BTreeSet<String>,
) -> PrimaryRscPlan {
    plan_rsc_client_split_with_hints(
        dcx,
        table,
        existing_chunks,
        crate_name,
        output,
        RscSplitMode::Auto,
        client_specifiers,
        None,
        &BTreeSet::new(),
        true,
        false,
    )
    .plan
}

/// Classifies all primary (un-chunked) exports in linear $O(V + E)$ time by their transitive
/// external JS imports, direct React element/fragment symbol usage, explicit `#[js_export(client)]`
/// pins, and local `"use client"` modules.
///
/// Under [`RscSplitMode::Auto`]:
/// - Mixed primary exports (at least one `Client` and at least one `Server`/`Universal`) return
///   [`PrimaryRscPlan::MixedSplit`], synthesizing `<crate>.client.<ext>`.
/// - All-Client primary exports (at least one `Client`, zero `Server`/`Universal`) return
///   [`PrimaryRscPlan::AllClient`] so no extra chunk is created while the primary module itself
///   emits `"use client";\n`.
/// - Zero primary exports, all Server/Universal, or conflicting default exports return
///   [`PrimaryRscPlan::NoClientDirective`].
///
/// Under [`RscSplitMode::AlwaysPrimary`] (`use-client = true` / `useClient: true`):
/// - Keeps the primary module `"use client";\n` ([`PrimaryRscPlan::AllClient`]) whenever no
///   primary export reaches `react-dom/server`, avoiding splitting third-party hook wrappers
///   (`zustand`, `swr`, `@tanstack/react-query`) out into a server-only barrel alongside a
///   React component. Only splits when a `Server` (`react-dom/server`) export shares the primary
///   module with a `Client` export, or leaves a pure-Universal primary untagged when client
///   exports are explicitly isolated into manual chunks.
#[expect(
    clippy::too_many_arguments,
    reason = "RSC export classifier takes table, user chunks, output metadata, split mode, specifier set, pre-opt client hints, and warning toggles"
)]
fn plan_rsc_client_split_with_hints(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    existing_chunks: &BTreeMap<String, ChunkSpec>,
    crate_name: &str,
    output: &Path,
    rsc_split: RscSplitMode,
    client_specifiers: &BTreeSet<String>,
    shim_module: Option<&str>,
    pre_opt_client_items: &BTreeSet<JsName>,
    emit_warnings: bool,
    is_post_opt: bool,
) -> PrimaryRscAnalysis {
    let claimed: BTreeSet<&JsName> = existing_chunks
        .values()
        .flat_map(|spec| &spec.entries)
        .filter_map(|entry| entry_item(table, entry))
        .collect();

    let mut grouped: BTreeMap<LogicalPrimaryExport, Vec<JsName>> = BTreeMap::new();
    let mut default_identities: BTreeSet<(bool, String)> = BTreeSet::new();
    for (name, item) in table {
        if !item.linkage.is_exported() || claimed.contains(name) {
            continue;
        }
        let logical = match ExportWireName::parse(export_name_of_link(item)) {
            ExportWireName::Class {
                name: class_name,
                is_default: true,
                ..
            } => {
                default_identities.insert((true, class_name.to_owned()));
                LogicalPrimaryExport::Default
            }
            ExportWireName::Class {
                name: class_name,
                is_default: false,
                ..
            } => LogicalPrimaryExport::Named(class_name.to_owned()),
            ExportWireName::DefaultItem(local_name) => {
                default_identities.insert((false, local_name.to_owned()));
                LogicalPrimaryExport::Default
            }
            ExportWireName::Plain(_) => LogicalPrimaryExport::Named(item.name.to_string()),
        };
        grouped.entry(logical).or_default().push(name.clone());
    }

    let primary_export_count = grouped.len();
    let taint = RscTaintAnalysis::compute(table, client_specifiers, shim_module, true);
    let has_any_client_taint = !taint.client_tainted.is_empty();

    if emit_warnings {
        let mut conflicting_client_pins: BTreeSet<String> = BTreeSet::new();
        for (name, item) in table {
            if item.linkage.is_exported()
                && decode_linkage_chunk_meta(item.linkage.chunk()).is_client
                && taint.server_tainted.contains(name.as_str())
            {
                conflicting_client_pins.insert(export_name_of_link(item).to_owned());
            }
        }
        if !conflicting_client_pins.is_empty() {
            let formatted: Vec<String> = conflicting_client_pins
                .iter()
                .map(|e| format!("`{e}`"))
                .collect();
            dcx.warn(format!(
                "mires: `#[js_export(client)]` export(s) ({}) also reach `react-dom/server`; \
                 keeping them on the server side because server-only React APIs cannot run in a \
                 client bundle",
                formatted.join(", "),
            ));
        }
    }

    // Fail closed if duplicate default exports exist so `export_clause` reports the conflict cleanly.
    if default_identities.len() > 1 {
        return PrimaryRscAnalysis {
            plan: PrimaryRscPlan::NoClientDirective,
            client_items: BTreeSet::new(),
            primary_export_count,
            has_any_client_taint,
        };
    }

    let mut has_server = false;
    let mut has_universal = false;
    let mut reexported_names = BTreeSet::new();
    let mut reexports_default = false;
    let mut client_entries: BTreeSet<String> = BTreeSet::new();
    let mut client_items: BTreeSet<JsName> = BTreeSet::new();
    let mut flagged_universal_exports: BTreeSet<String> = BTreeSet::new();
    let mut flagged_universal_roots: Vec<JsName> = Vec::new();
    let mut newly_promoted_exports: BTreeSet<String> = BTreeSet::new();

    for (logical, items) in grouped {
        let raw_kind = taint.classify_names(&items);
        let was_pre_opt_client = items.iter().any(|name| pre_opt_client_items.contains(name));
        let kind = if raw_kind == RscExportKind::Universal && was_pre_opt_client {
            RscExportKind::Client
        } else {
            raw_kind
        };
        match kind {
            RscExportKind::Client => {
                if is_post_opt && !was_pre_opt_client {
                    let display_name = match &logical {
                        LogicalPrimaryExport::Named(name) => name.clone(),
                        LogicalPrimaryExport::Default => "default".to_owned(),
                    };
                    newly_promoted_exports.insert(display_name);
                }
                match logical {
                    LogicalPrimaryExport::Named(name) => {
                        reexported_names.insert(name);
                    }
                    LogicalPrimaryExport::Default => {
                        reexports_default = true;
                    }
                }
                for item_name in items {
                    client_items.insert(item_name.clone());
                    client_entries.insert(item_name.into_string());
                }
            }
            RscExportKind::Server => {
                has_server = true;
            }
            RscExportKind::Universal => {
                has_universal = true;
                if items
                    .iter()
                    .any(|item_name| taint.non_react_ext_tainted.contains(item_name.as_str()))
                {
                    let display_name = match logical {
                        LogicalPrimaryExport::Named(name) => name,
                        LogicalPrimaryExport::Default => "default".to_owned(),
                    };
                    flagged_universal_exports.insert(display_name);
                    flagged_universal_roots.extend(items);
                }
            }
        }
    }

    if rsc_split == RscSplitMode::AlwaysPrimary {
        if !has_server {
            if !client_entries.is_empty() {
                return PrimaryRscAnalysis {
                    plan: PrimaryRscPlan::AllClient,
                    client_items,
                    primary_export_count,
                    has_any_client_taint,
                };
            }
            let has_separate_client_chunk = existing_chunks.values().any(|spec| {
                let chunk_items: Vec<&JsName> = spec
                    .entries
                    .iter()
                    .filter_map(|e| entry_item(table, e))
                    .collect();
                !chunk_items.is_empty()
                    && taint.classify_refs(&chunk_items) == RscExportKind::Client
            });
            return PrimaryRscAnalysis {
                plan: if primary_export_count > 0 && !has_separate_client_chunk {
                    PrimaryRscPlan::AllClient
                } else {
                    PrimaryRscPlan::NoClientDirective
                },
                client_items,
                primary_export_count,
                has_any_client_taint,
            };
        }
        if client_entries.is_empty() {
            return PrimaryRscAnalysis {
                plan: PrimaryRscPlan::NoClientDirective,
                client_items,
                primary_export_count,
                has_any_client_taint,
            };
        }
    } else {
        if client_entries.is_empty() {
            return PrimaryRscAnalysis {
                plan: PrimaryRscPlan::NoClientDirective,
                client_items,
                primary_export_count,
                has_any_client_taint,
            };
        }
        if !has_server && !has_universal {
            return PrimaryRscAnalysis {
                plan: PrimaryRscPlan::AllClient,
                client_items,
                primary_export_count,
                has_any_client_taint,
            };
        }
    }

    if emit_warnings && is_post_opt && !newly_promoted_exports.is_empty() {
        let promoted_fmt: Vec<String> = newly_promoted_exports
            .iter()
            .map(|e| format!("`{e}`"))
            .collect();
        dcx.warn(format!(
            "mires: post-optimization RSC classification moved export(s) ({}) into the client \
             boundary (`\"use client\"`); if these exports should remain server-callable across \
             dev and release builds, avoid sharing client-only dispatch helpers with them",
            promoted_fmt.join(", "),
        ));
    }

    if emit_warnings && !flagged_universal_exports.is_empty() {
        let (reached, _) = reach_from(table, &flagged_universal_roots);
        let mut ext_specs: BTreeSet<String> = BTreeSet::new();
        for name in &reached {
            if let Some(item) = table.get(name) {
                if let Some(spec) = import_module_specifier(item) {
                    if is_non_react_external_specifier(&spec, client_specifiers, shim_module) {
                        ext_specs.insert(spec.into_owned());
                    }
                }
            }
        }
        if !ext_specs.is_empty() {
            let exports_fmt: Vec<String> = flagged_universal_exports
                .iter()
                .map(|e| format!("`{e}`"))
                .collect();
            let specs_fmt: Vec<String> = ext_specs.iter().map(|s| format!("`{s}`")).collect();
            dcx.warn(format!(
                "mires: RSC auto-split left export(s) ({}) with non-React external import(s) \
                 ({}) in the server barrel; if they call a client-only hook or store, annotate \
                 them with `#[js_export(client)]`, set `use-client = true` in `Cargo.toml`, \
                 or add `\"use client\";` to local JS/TS modules",
                exports_fmt.join(", "),
                specs_fmt.join(", "),
            ));
        }
    }

    let chunk_label = rsc_client_chunk_label(crate_name, output);
    PrimaryRscAnalysis {
        plan: PrimaryRscPlan::MixedSplit {
            split: RscClientSplit {
                chunk_label,
                reexported_names,
                reexports_default,
            },
            client_entries: client_entries.into_iter().collect(),
        },
        client_items,
        primary_export_count,
        has_any_client_taint,
    }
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use mires_marker_abi::block::Block;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::SynthesizedItem;
    use mires_object::jir::origin::{CallerLocation, OriginTable};
    use mires_object::jir::semantic::{
        BasicBlock, BlockId, Body, BodySemantic, Call, CallSemantic, Callee, ConstTree, Constant,
        DefinitionId, FnBody, HostPayload, ItemId, Local, LocalId, LocalRole, Operand, OperandKind,
        Place, Rvalue, Signature, Statement, StatementKind, StaticBody, Terminator, TypeId, Unwind,
    };
    use mires_object::jir::summary::ItemSummary;

    use super::*;

    fn synthetic_item_id(local_hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash,
            },
            instantiation: 0,
        }
    }

    fn make_jir_item(
        name: &str,
        kind: ItemKind,
        body: Body,
        interns: Arc<Interns>,
        refs: &[&str],
    ) -> LinkItem {
        let js_name = JsName::new(name.to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(body.item()));
        LinkItem {
            name: js_name,
            kind,
            js: String::new(),
            refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
            zombies: Vec::new(),
            linkage: Linkage::exported(JsName::new(name.to_owned())),
            debug_path: String::new(),
            crate_name: "app".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            synthesized: None,
            jir: LinkJir::from_decoded(summary, body, OriginTable::empty(StrId(0)), interns),
        }
    }

    fn fn_returning_string_const(local_hash: u64, str_id: StrId) -> Body {
        let mut locals = IndexVec::new();
        locals.push(Local {
            role: LocalRole::Return,
            ty: TypeId(1),
        });
        let block = BasicBlock {
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: TypeId(1),
                    },
                    value: Rvalue::Use(Operand {
                        ty: TypeId(1),
                        kind: OperandKind::Constant(Constant::String(str_id)),
                    }),
                },
            }],
            terminator: Terminator::Return,
            cleanup: false,
        };
        Body::Function(FnBody {
            item: synthetic_item_id(local_hash),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: TypeId(1),
                abi: Default::default(),
            },
            locals,
            blocks: IndexVec::from(vec![block]),
        })
    }

    #[test]
    fn jir_react_element_detector_distinguishes_items_sharing_one_cgu_interns() {
        let mut interns = Interns::new();
        let s_pure = interns.intern_str("hello world");
        let s_transitional = interns.intern_str("react.transitional.element");
        let s_fragment = interns.intern_str("react.fragment");
        let block_encoded = Block {
            slots: 0,
            text: "Symbol.for('react.element')".to_owned(),
        }
        .encode();
        let block_body = block_encoded
            .strip_prefix(mires_marker_abi::block::PREFIX)
            .expect("encoded block has prefix");
        let block_bytes = interns.intern_bytes(block_body.as_bytes());
        let shared_interns = Arc::new(interns);

        let pure_item = make_jir_item(
            "computeTax",
            ItemKind::Fn,
            fn_returning_string_const(1, s_pure),
            Arc::clone(&shared_interns),
            &[],
        );
        let transitional_item = make_jir_item(
            "RenderBtn",
            ItemKind::Fn,
            fn_returning_string_const(2, s_transitional),
            Arc::clone(&shared_interns),
            &[],
        );
        let fragment_static = make_jir_item(
            "FRAG_SYM",
            ItemKind::Static,
            Body::Static(StaticBody {
                item: synthetic_item_id(3),
                ty: TypeId(1),
                init: ConstTree::Reference(Box::new(ConstTree::Str(s_fragment))),
                mutable: false,
            }),
            Arc::clone(&shared_interns),
            &[],
        );
        let frag_comp = make_jir_item(
            "FragComp",
            ItemKind::Fn,
            fn_returning_string_const(4, s_pure),
            Arc::clone(&shared_interns),
            &["FRAG_SYM"],
        );
        let mut block_locals = IndexVec::new();
        block_locals.push(Local {
            role: LocalRole::Return,
            ty: TypeId(1),
        });
        let block_fn = make_jir_item(
            "RawElBlock",
            ItemKind::Fn,
            Body::Function(FnBody {
                item: synthetic_item_id(5),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: Vec::new(),
                    result: TypeId(1),
                    abi: Default::default(),
                },
                locals: block_locals,
                blocks: IndexVec::from(vec![
                    BasicBlock {
                        statements: Vec::new(),
                        terminator: Terminator::Call(Call {
                            callee: Callee::Nop,
                            semantic: CallSemantic::Host(HostPayload::Block(block_bytes)),
                            arguments: Vec::new(),
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: TypeId(1),
                            },
                            target: Some(BlockId(1)),
                            unwind: Unwind::Continue,
                            track_caller: CallerLocation::None,
                        }),
                        cleanup: false,
                    },
                    BasicBlock {
                        statements: Vec::new(),
                        terminator: Terminator::Return,
                        cleanup: false,
                    },
                ]),
            }),
            Arc::clone(&shared_interns),
            &[],
        );

        let mut ssr_import = LinkItem {
            name: JsName::new("$__ext_renderToString".to_owned()),
            kind: ItemKind::Import,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "react-dom/server".to_owned(),
            crate_name: "app".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            synthesized: Some(SynthesizedItem::ExternImport {
                exported_name: "renderToString".to_owned(),
                module: "react-dom/server".to_owned(),
            }),
            jir: LinkJir::Synthesized,
        };
        ssr_import.linkage = Linkage::internal();
        let ssr_fn = make_jir_item(
            "renderSsr",
            ItemKind::Fn,
            fn_returning_string_const(6, s_transitional),
            Arc::clone(&shared_interns),
            &["$__ext_renderToString"],
        );

        let table: BTreeMap<JsName, LinkItem> = [
            pure_item,
            transitional_item,
            fragment_static,
            frag_comp,
            block_fn,
            ssr_import,
            ssr_fn,
        ]
        .into_iter()
        .map(|it| (it.name.clone(), it))
        .collect();

        let empty_specs = BTreeSet::new();
        let taint = RscTaintAnalysis::compute(&table, &empty_specs, None, false);
        assert_eq!(
            taint.classify_name(&JsName::new("computeTax".to_owned())),
            RscExportKind::Universal,
            "pure item sharing CGU interns with React element symbol must stay Universal"
        );
        assert_eq!(
            taint.classify_name(&JsName::new("RenderBtn".to_owned())),
            RscExportKind::Client,
            "release item referencing react.transitional.element must be Client"
        );
        assert_eq!(
            taint.classify_name(&JsName::new("FragComp".to_owned())),
            RscExportKind::Client,
            "item transitively referencing react.fragment static must be Client"
        );
        assert_eq!(
            taint.classify_name(&JsName::new("RawElBlock".to_owned())),
            RscExportKind::Client,
            "item with HostPayload::Block referencing react.element must be Client"
        );
        assert_eq!(
            taint.classify_name(&JsName::new("renderSsr".to_owned())),
            RscExportKind::Server,
            "react-dom/server export referencing react.transitional.element must stay Server"
        );
    }

    #[test]
    fn rsc_linear_taint_classifies_1600_exports_with_exact_parity() {
        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let make_import = |name: &str, module: &str| LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Import,
            js: format!("import {{ x as {name} }} from \"{module}\";\n"),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: module.to_owned(),
            crate_name: "app".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            synthesized: Some(SynthesizedItem::ExternImport {
                exported_name: "x".to_owned(),
                module: module.to_owned(),
            }),
            jir: LinkJir::Synthesized,
        };
        let make_js = |name: &str, js: &str, refs: &[&str], linkage: Linkage| LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: js.to_owned(),
            refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
            zombies: Vec::new(),
            linkage,
            debug_path: String::new(),
            crate_name: "app".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            synthesized: None,
            jir: LinkJir::Synthesized,
        };

        for imp in [
            make_import("$imp_react", "react"),
            make_import("$imp_ssr", "react-dom/server"),
            make_import("$imp_local_client", "./client_store.tsx"),
            make_import("$imp_third_party", "zustand"),
        ] {
            table.insert(imp.name.clone(), imp);
        }

        // Build a shared chain of 64 pure helpers so naive per-export BFS would traverse it 1600x.
        for i in 0..64usize {
            let name = format!("pure_chain_{i}");
            let next = (i > 0).then(|| format!("pure_chain_{}", i - 1));
            let refs: Vec<&str> = next.as_deref().into_iter().collect();
            table.insert(
                JsName::new(name.clone()),
                make_js(
                    &name,
                    &format!("function {name}(x) {{ return x + 1; }}\n"),
                    &refs,
                    Linkage::internal(),
                ),
            );
        }

        let client_specifiers = BTreeSet::from(["./client_store.tsx".to_owned()]);
        let mut expected = BTreeMap::new();
        for i in 0..1600usize {
            let name = format!("exp_{i:04}");
            let (kind, refs, linkage) = match i % 5 {
                0 => (
                    RscExportKind::Universal,
                    vec!["pure_chain_63"],
                    Linkage::exported(JsName::new(name.clone())),
                ),
                1 => (
                    RscExportKind::Client,
                    vec!["pure_chain_63", "$imp_react"],
                    Linkage::exported(JsName::new(name.clone())),
                ),
                2 => (
                    RscExportKind::Client,
                    vec!["pure_chain_63", "$imp_local_client"],
                    Linkage::exported(JsName::new(name.clone())),
                ),
                3 => (
                    RscExportKind::Client,
                    vec!["pure_chain_63", "$imp_third_party"],
                    Linkage::exported(JsName::new(name.clone()))
                        .with_chunk(mires_marker_abi::export::LINKAGE_CLIENT_MARKER.to_owned()),
                ),
                _ => (
                    RscExportKind::Server,
                    vec!["pure_chain_63", "$imp_react", "$imp_ssr"],
                    Linkage::exported(JsName::new(name.clone())),
                ),
            };
            expected.insert(JsName::new(name.clone()), kind);
            table.insert(
                JsName::new(name.clone()),
                make_js(
                    &name,
                    &format!("function {name}(x) {{ return x; }}\n"),
                    &refs,
                    linkage,
                ),
            );
        }

        let start = std::time::Instant::now();
        let taint = RscTaintAnalysis::compute(&table, &client_specifiers, None, true);
        let elapsed = start.elapsed();
        assert!(
            elapsed.as_secs_f64() < 2.0,
            "linear O(V+E) RSC classification of 1600 exports took too long: {elapsed:?}"
        );
        for (name, exp_kind) in &expected {
            assert_eq!(taint.classify_name(name), *exp_kind, "mismatch for {name}");
        }

        let dcx = Sink::new();
        let out_path = PathBuf::from("big_app.mjs");
        let plan = plan_rsc_client_split(
            &dcx,
            &table,
            &BTreeMap::new(),
            "big_app",
            &out_path,
            &client_specifiers,
        );
        let PrimaryRscPlan::MixedSplit {
            split,
            client_entries,
        } = plan
        else {
            panic!("expected MixedSplit for 1600 mixed exports");
        };
        assert_eq!(split.chunk_label, "big_app.client");
        assert_eq!(client_entries.len(), 960);
        assert_eq!(split.reexported_names.len(), 960);
    }
}
