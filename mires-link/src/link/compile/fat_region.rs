//! Region-scoped `fat_str` partition installation, synthetic clone/adapter allocation,
//! vtable remapping, and fast `Uint8Array` / `NativeString` bridge `NativeBody` installation.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use crate::analysis::byte_views::{ByteViewMode, ByteViewPlan};
use crate::analysis::func_table::FuncTable;
use crate::analysis::heap::HeapPlan;
use crate::analysis::host_str_region::{HostBridgeKind, HostStrRegion, HostToBytesAdapter};
use crate::analysis::str_provenance::{ActiveFatStrRegion, FatStrRegion, StrProvenancePlan};
use crate::diag::Sink;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{Func, OpKind, RCallee, VerifiedFunc};
use crate::jir::semantic::{
    Body, BodySemantic, CallSemantic, DefinitionId, ItemId, StandardOperation, VtableMethod,
};
use crate::jsast;
use crate::lower::bstr::{
    build_fat_str_fast_op_body, build_fat_str_nstr_bridge_body, fat_slice_to_bstr,
    is_fat_str_bridged_nstr_op, FatStrFnRole, FatStrOptCtx,
};
use crate::lower::js::host::ItemIndex;
use crate::lower::js::unsize::VtableIndex;
use crate::lower::StrWireRepr;
use crate::opts::Opts;
use crate::plan::abi_flat::AbiPlan;
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::native_types::NativeBody;
use mires_object::jir::hash::{Hash128, Hasher128};

use super::report::LaneHostStrMode;

/// Whole-program `&str` representation and owned-`String` provenance state shared across the
/// monolithic compiler lane and ThinLTO Stage 1/2.
///
/// Encoding this as a 3-state enum eliminates the impossible `(fat_str = false,
/// string_provenance_observed = true)` combination.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum StrProvState {
    /// Default primitive JS string representation for `&str`.
    #[default]
    Primitive,
    /// Fat-slice `&str` (`{ $b, $o, $l }`) with owned-`String` provenance still unobserved, so
    /// universal `{ s, cap }` `String` and fast fat-slice `str` hooks stay decoupled.
    FatDecoupled,
    /// Fat-slice `&str` with observed (or conservatively assumed) owned-`String` provenance.
    FatObserved,
}

impl StrProvState {
    pub(crate) fn from_plan(plan: &StrProvenancePlan) -> Self {
        match plan {
            StrProvenancePlan::Primitive => Self::Primitive,
            StrProvenancePlan::FatDecoupled { .. } => Self::FatDecoupled,
            StrProvenancePlan::FatObserved { .. } => Self::FatObserved,
        }
    }

    #[inline]
    pub(crate) const fn from_flags(fat_str: bool, string_prov_obs: bool) -> Self {
        if !fat_str {
            Self::Primitive
        } else if string_prov_obs {
            Self::FatObserved
        } else {
            Self::FatDecoupled
        }
    }

    #[inline]
    pub(crate) const fn is_fat(self) -> bool {
        !matches!(self, Self::Primitive)
    }

    #[inline]
    pub(crate) const fn string_observed(self) -> bool {
        matches!(self, Self::FatObserved)
    }

    #[inline]
    pub(crate) const fn is_fat_decoupled(self) -> bool {
        matches!(self, Self::FatDecoupled)
    }

    #[inline]
    pub(crate) fn observe_string_provenance(&mut self, observed: bool) {
        if observed && matches!(self, Self::FatDecoupled) {
            *self = Self::FatObserved;
        }
    }
}

/// Pre-repr native container mode snapshot kept in lockstep between `repr.bodies` and post-repr
/// heap refreshes across both monolithic and ThinLTO lanes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct NativeContainerModes {
    pub(crate) native_string: bool,
    pub(crate) native_vec: bool,
}

impl NativeContainerModes {
    #[inline]
    pub(crate) const fn from_heap(heap: &HeapPlan) -> Self {
        Self {
            native_string: heap.native_string_enabled(),
            native_vec: heap.native_vec_enabled(),
        }
    }

    #[inline]
    pub(crate) const fn can_upgrade(self) -> bool {
        !self.native_string || !self.native_vec
    }

    #[inline]
    pub(crate) const fn is_upgraded_by(self, heap: &HeapPlan) -> bool {
        (heap.native_string_enabled() && !self.native_string)
            || (heap.native_vec_enabled() && !self.native_vec)
    }

    #[inline]
    pub(crate) fn clamp_heap(self, heap: &mut HeapPlan) {
        heap.clamp_native_container_modes(self.native_string, self.native_vec);
    }
}

/// Atomically refreshed whole-program byte-view and heap analysis snapshot shared across the
/// monolithic lane, partitioned baseline lane, and ThinLTO Stage 2.
#[derive(Clone, Debug)]
pub(crate) struct HeapSnapshot {
    pub(crate) byte_views: ByteViewPlan,
    pub(crate) heap: HeapPlan,
    pub(crate) plain_box_only: bool,
    pub(crate) windowed_chunk_slice_params: BTreeMap<JsName, u64>,
    pub(crate) has_int_to_ptr: bool,
}

impl Default for HeapSnapshot {
    fn default() -> Self {
        Self {
            byte_views: ByteViewPlan::default(),
            heap: HeapPlan::default(),
            plain_box_only: false,
            windowed_chunk_slice_params: BTreeMap::new(),
            has_int_to_ptr: true,
        }
    }
}

impl HeapSnapshot {
    /// Sound conservative snapshot for unoptimized (`dev`) builds, avoiding whole-program
    /// byte-view and heap reachability scans whose optimizations are all disabled in `dev`.
    pub(crate) fn conservative_dev(fat_str: bool) -> Self {
        let heap = HeapPlan::conservative_with_fat_str(fat_str);
        Self {
            byte_views: ByteViewPlan::RawByteDerefs,
            heap,
            plain_box_only: false,
            windowed_chunk_slice_params: BTreeMap::new(),
            has_int_to_ptr: true,
        }
    }

    #[inline]
    pub(crate) fn fast_direct_bytes(&self) -> bool {
        self.heap.typed_heap_enabled()
            && !self.heap.non_rc_raw_alloc_reachable()
            && self.byte_views.mode() != ByteViewMode::RawByteDerefs
    }

    /// Re-filters post-SSA SMI `u32` and split `i64` field sets against `self.heap.ptr_world()`
    /// and `self.byte_views`, installing the resulting sets into `self.heap`.
    pub(crate) fn refresh_post_ssa_enum_fields<F: Borrow<Func>>(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        enum_plan: Option<&EnumReprPlan>,
    ) {
        let Some(enum_plan) = enum_plan else {
            self.heap.set_smi_u32_fields(BTreeSet::new());
            self.heap.set_split_i64_fields(BTreeSet::new());
            return;
        };
        let raw_bv = self.byte_views.mode() == ByteViewMode::RawByteDerefs;
        let smi_u32_fields = if enum_plan.smi_u32_fields.is_empty() {
            BTreeSet::new()
        } else {
            let filtered = crate::analysis::heap::filter_ptr_world_escaped_fields(
                table,
                self.heap.ptr_world(),
                raw_bv,
                &enum_plan.smi_u32_fields,
            );
            crate::analysis::heap::filter_smi_u32_fields_post_ssa(table, funcs, &filtered)
        };
        self.heap.set_smi_u32_fields(smi_u32_fields);
        let split_i64_fields = if enum_plan.split_i64_fields.is_empty() {
            BTreeSet::new()
        } else {
            let filtered = crate::analysis::heap::filter_ptr_world_escaped_fields(
                table,
                self.heap.ptr_world(),
                raw_bv,
                &enum_plan.split_i64_fields,
            );
            crate::analysis::heap::filter_split_i64_fields_post_ssa(table, funcs, &filtered)
        };
        self.heap.set_split_i64_fields(split_i64_fields);
    }
}

/// Complete registry of Phase B1 optimization and representation steps across all compilation lanes.
///
/// Adding a new variant forces [`LaneStrategy::disposition`] (exhaustive `match`, zero `_`
/// wildcards) to explicitly declare how every lane handles it, preventing silent optimization
/// drift between the monolithic and ThinLTO pipelines.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) enum B1Step {
    PreReprOGroup,
    DeadStaticOnce,
    PodFlat,
    NativeTypes,
    PreOPruneDrops,
    PreOReactMemoZeroCopy,
    PostReprOGroup,
    PostONativeTypesUpgrade,
    PostReprPruneDrops,
    ReactMemo,
    FmtKernel,
    Utf16StrPlan,
    StrRegion,
    TailCallOpt,
    FlatI64Array,
    FlatFields,
    PostAbiErasedCast,
    SoaPlan,
}

impl B1Step {
    #[cfg(test)]
    pub(crate) const ALL: [Self; 18] = [
        Self::PreReprOGroup,
        Self::DeadStaticOnce,
        Self::PodFlat,
        Self::NativeTypes,
        Self::PreOPruneDrops,
        Self::PreOReactMemoZeroCopy,
        Self::PostReprOGroup,
        Self::PostONativeTypesUpgrade,
        Self::PostReprPruneDrops,
        Self::ReactMemo,
        Self::FmtKernel,
        Self::Utf16StrPlan,
        Self::StrRegion,
        Self::TailCallOpt,
        Self::FlatI64Array,
        Self::FlatFields,
        Self::PostAbiErasedCast,
        Self::SoaPlan,
    ];
}

/// How a compilation lane executes one [`B1Step`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum B1Disposition {
    /// Runs whole-program during Phase B1.
    WholeProgram,
    /// Runs per-partition in Stage 1 summary/facts or isolated Stage 2 Phase O.
    PartitionLocal,
    /// Deferred to Phase C lowering (`SoaPlan`, `PostAbiErasedCast` in monolithic).
    PhaseC,
    /// Intentionally skipped by this lane.
    Skipped,
}

/// Compilation lane selector governing exhaustive [`B1Step`] dispositions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LaneStrategy {
    MonolithicDev,
    MonolithicOpt,
    ThinLtoWholeProgramB1,
    ThinLtoIncremental,
    PartitionedBaseline,
}

impl LaneStrategy {
    /// Exhaustive disposition matrix for every [`B1Step`] across every lane (deliberately zero `_`
    /// wildcard arms so new B1 passes cannot silently bypass ThinLTO or monolithic accounting).
    pub(crate) const fn disposition(self, step: B1Step) -> B1Disposition {
        match self {
            Self::MonolithicDev | Self::PartitionedBaseline => match step {
                B1Step::TailCallOpt => B1Disposition::WholeProgram,
                B1Step::PreReprOGroup
                | B1Step::DeadStaticOnce
                | B1Step::PodFlat
                | B1Step::NativeTypes
                | B1Step::PreOPruneDrops
                | B1Step::PreOReactMemoZeroCopy
                | B1Step::PostReprOGroup
                | B1Step::PostONativeTypesUpgrade
                | B1Step::PostReprPruneDrops
                | B1Step::ReactMemo
                | B1Step::FmtKernel
                | B1Step::Utf16StrPlan
                | B1Step::StrRegion
                | B1Step::FlatI64Array
                | B1Step::FlatFields
                | B1Step::PostAbiErasedCast
                | B1Step::SoaPlan => B1Disposition::Skipped,
            },
            Self::MonolithicOpt => match step {
                B1Step::PreReprOGroup
                | B1Step::DeadStaticOnce
                | B1Step::PodFlat
                | B1Step::NativeTypes
                | B1Step::PreOPruneDrops
                | B1Step::PreOReactMemoZeroCopy
                | B1Step::PostReprOGroup
                | B1Step::PostONativeTypesUpgrade
                | B1Step::PostReprPruneDrops
                | B1Step::ReactMemo
                | B1Step::FmtKernel
                | B1Step::Utf16StrPlan
                | B1Step::StrRegion
                | B1Step::TailCallOpt
                | B1Step::FlatI64Array
                | B1Step::FlatFields => B1Disposition::WholeProgram,
                B1Step::PostAbiErasedCast | B1Step::SoaPlan => B1Disposition::PhaseC,
            },
            Self::ThinLtoWholeProgramB1 => match step {
                B1Step::PodFlat
                | B1Step::PreReprOGroup
                | B1Step::PostReprOGroup
                | B1Step::PreOPruneDrops
                | B1Step::PreOReactMemoZeroCopy => B1Disposition::PartitionLocal,
                B1Step::DeadStaticOnce
                | B1Step::NativeTypes
                | B1Step::PostONativeTypesUpgrade
                | B1Step::PostReprPruneDrops
                | B1Step::ReactMemo
                | B1Step::FmtKernel
                | B1Step::Utf16StrPlan
                | B1Step::StrRegion
                | B1Step::TailCallOpt
                | B1Step::FlatI64Array
                | B1Step::FlatFields
                | B1Step::PostAbiErasedCast
                | B1Step::SoaPlan => B1Disposition::WholeProgram,
            },
            // Incremental partition-only mode splices already-lowered cached hit partitions whose
            // representation/layout/calling-convention contracts cannot be retroactively changed by
            // whole-program B1 analyses. Only partition-local passes (including partition-local
            // `abi_flat`) may run on miss partitions; full cross-partition `abi_flat` and
            // whole-program B1 run under `ThinLtoWholeProgramB1` (and monolithic links).
            Self::ThinLtoIncremental => match step {
                B1Step::PodFlat
                | B1Step::PreReprOGroup
                | B1Step::PostReprOGroup
                | B1Step::PreOPruneDrops
                | B1Step::FmtKernel
                | B1Step::TailCallOpt => B1Disposition::PartitionLocal,
                B1Step::DeadStaticOnce
                | B1Step::NativeTypes
                | B1Step::PreOReactMemoZeroCopy
                | B1Step::PostONativeTypesUpgrade
                | B1Step::PostReprPruneDrops
                | B1Step::ReactMemo
                | B1Step::Utf16StrPlan
                | B1Step::StrRegion
                | B1Step::FlatI64Array
                | B1Step::FlatFields
                | B1Step::PostAbiErasedCast
                | B1Step::SoaPlan => B1Disposition::Skipped,
            },
        }
    }

    #[inline]
    pub(crate) const fn runs_whole_program(self, step: B1Step) -> bool {
        matches!(self.disposition(step), B1Disposition::WholeProgram)
    }

    #[inline]
    pub(crate) const fn runs_partition_local(self, step: B1Step) -> bool {
        matches!(self.disposition(step), B1Disposition::PartitionLocal)
    }
}

enum OriginUndo {
    /// Original `OriginTable` lives in backing `Object` S5 (kept alive until `SelectedLane::run`
    /// returns): drop the displaced heap table immediately and re-decode only on rare retry.
    ReDecodeFromObject,
    /// Original `OriginTable` came from a synthetic item without S5 backing: retain in heap RAM.
    Saved(crate::jir::origin::OriginTable),
}

fn restore_table_undo(
    table: &mut BTreeMap<JsName, LinkItem>,
    summaries: BTreeMap<JsName, crate::jir::summary::ItemSummary>,
    origins: BTreeMap<JsName, OriginUndo>,
    bodies: BTreeMap<JsName, Body>,
) {
    // Restore summaries before origins so `redecode_origins_from_object` reads pristine blob
    // descriptors even when Phase O updated both summary and origins.
    for (name, prev) in summaries {
        if let Some(item) = table.get_mut(&name) {
            let _ = item.jir.replace_summary(prev);
        }
    }
    for (name, prev) in origins {
        if let Some(item) = table.get_mut(&name) {
            match prev {
                OriginUndo::Saved(orig) => {
                    let _ = item.jir.replace_origins(orig);
                }
                OriginUndo::ReDecodeFromObject => {
                    item.jir.redecode_origins_from_object().expect(
                        "invariant: backing object S5 origins remain available during retry",
                    );
                }
            }
        }
    }
    for (name, prev) in bodies {
        if let Some(item) = table.get_mut(&name) {
            let _ = item.jir.replace_body(prev);
        }
    }
}

/// RAII transactional guard over `&'a mut BTreeMap<JsName, LinkItem>`.
///
/// Records the first displaced summary, origin table, or body for each mutated item before
/// applying the edit. Dropping without calling [`Self::commit`] automatically restores every
/// recorded item to its pre-transaction state.
pub(crate) struct TableTxn<'a> {
    table: Option<&'a mut BTreeMap<JsName, LinkItem>>,
    origins: BTreeMap<JsName, OriginUndo>,
    summaries: BTreeMap<JsName, crate::jir::summary::ItemSummary>,
    bodies: BTreeMap<JsName, Body>,
}

impl<'a> TableTxn<'a> {
    pub(crate) fn new(table: &'a mut BTreeMap<JsName, LinkItem>) -> Self {
        Self {
            table: Some(table),
            origins: BTreeMap::new(),
            summaries: BTreeMap::new(),
            bodies: BTreeMap::new(),
        }
    }

    #[inline]
    pub(crate) fn table(&self) -> &BTreeMap<JsName, LinkItem> {
        self.table
            .as_deref()
            .expect("invariant: TableTxn active until commit or rollback")
    }

    #[inline]
    pub(crate) fn table_mut(&mut self) -> &mut BTreeMap<JsName, LinkItem> {
        self.table
            .as_deref_mut()
            .expect("invariant: TableTxn active until commit or rollback")
    }

    pub(crate) fn replace_origins(
        &mut self,
        name: &JsName,
        origins: crate::jir::origin::OriginTable,
    ) {
        let Some(item) = self.table_mut().get_mut(name) else {
            return;
        };
        let can_redecode = item.jir.can_redecode_origins_from_object();
        if let Some(prev) = item.jir.replace_origins(origins) {
            self.origins.entry(name.clone()).or_insert_with(|| {
                if can_redecode {
                    OriginUndo::ReDecodeFromObject
                } else {
                    OriginUndo::Saved(prev)
                }
            });
        }
    }

    pub(crate) fn replace_summary(
        &mut self,
        name: &JsName,
        summary: crate::jir::summary::ItemSummary,
    ) {
        let Some(item) = self.table_mut().get_mut(name) else {
            return;
        };
        if let Some(prev) = item.jir.replace_summary(summary) {
            self.summaries.entry(name.clone()).or_insert(prev);
        }
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "transactional body replacement API tested directly alongside edit_body_in_place"
        )
    )]
    pub(crate) fn replace_body(&mut self, name: &JsName, body: Body) {
        let Some(item) = self.table_mut().get_mut(name) else {
            return;
        };
        if let Some(prev) = item.jir.replace_body(body) {
            self.bodies.entry(name.clone()).or_insert(prev);
        }
    }

    /// Snapshots `name`'s body on first mutation before invoking `edit` in place.
    pub(crate) fn edit_body_in_place(&mut self, name: &JsName, edit: impl FnOnce(&mut LinkItem)) {
        let Self { table, bodies, .. } = self;
        let Some(item) = table
            .as_deref_mut()
            .expect("invariant: TableTxn active until commit or rollback")
            .get_mut(name)
        else {
            return;
        };
        if !bodies.contains_key(name) {
            if let Some(prev) = item.jir.body().cloned() {
                bodies.insert(name.clone(), prev);
            }
        }
        edit(item);
    }

    /// Commits all recorded edits, dropping the undo log without restoring, and returns the
    /// underlying mutable item table.
    pub(crate) fn commit(mut self) -> &'a mut BTreeMap<JsName, LinkItem> {
        self.origins.clear();
        self.summaries.clear();
        self.bodies.clear();
        self.table
            .take()
            .expect("invariant: TableTxn active until commit or rollback")
    }

    /// Explicitly rolls back all recorded edits and returns the restored item table.
    pub(crate) fn rollback(mut self) -> &'a mut BTreeMap<JsName, LinkItem> {
        let table = self
            .table
            .take()
            .expect("invariant: TableTxn active until commit or rollback");
        restore_table_undo(
            table,
            std::mem::take(&mut self.summaries),
            std::mem::take(&mut self.origins),
            std::mem::take(&mut self.bodies),
        );
        table
    }
}

impl Drop for TableTxn<'_> {
    fn drop(&mut self) {
        if let Some(table) = self.table.take() {
            restore_table_undo(
                table,
                std::mem::take(&mut self.summaries),
                std::mem::take(&mut self.origins),
                std::mem::take(&mut self.bodies),
            );
        }
    }
}

/// Encapsulates `(table, defined, live)` so synthetic item registration and removal always keep
/// all three structures in lockstep.
pub(crate) struct LinkWorld<'a> {
    table: &'a mut BTreeMap<JsName, LinkItem>,
    defined: BTreeSet<JsName>,
    live: BTreeSet<JsName>,
}

impl<'a> LinkWorld<'a> {
    pub(crate) fn from_reachable(
        table: &'a mut BTreeMap<JsName, LinkItem>,
        reachable: &[JsName],
    ) -> Self {
        let defined: BTreeSet<JsName> = table.keys().cloned().collect();
        let live: BTreeSet<JsName> = reachable.iter().cloned().collect();
        Self {
            table,
            defined,
            live,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_parts(
        table: &'a mut BTreeMap<JsName, LinkItem>,
        defined: BTreeSet<JsName>,
        live: BTreeSet<JsName>,
    ) -> Self {
        Self {
            table,
            defined,
            live,
        }
    }

    #[inline]
    pub(crate) fn table(&self) -> &BTreeMap<JsName, LinkItem> {
        self.table
    }

    #[inline]
    pub(crate) fn table_mut(&mut self) -> &mut BTreeMap<JsName, LinkItem> {
        self.table
    }

    #[inline]
    pub(crate) fn defined(&self) -> &BTreeSet<JsName> {
        &self.defined
    }

    #[inline]
    pub(crate) fn live(&self) -> &BTreeSet<JsName> {
        &self.live
    }

    #[inline]
    pub(crate) fn split_mut(
        &mut self,
    ) -> (
        &mut BTreeMap<JsName, LinkItem>,
        &mut BTreeSet<JsName>,
        &mut BTreeSet<JsName>,
    ) {
        (self.table, &mut self.defined, &mut self.live)
    }

    #[inline]
    pub(crate) fn register_name(&mut self, name: JsName) {
        self.defined.insert(name.clone());
        self.live.insert(name);
    }

    /// Registers `item` in `defined` and `live` and inserts it into `table` iff absent.
    pub(crate) fn register_item(&mut self, item: LinkItem) -> bool {
        self.register_name(item.name.clone());
        match self.table.entry(item.name.clone()) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(item);
                true
            }
            std::collections::btree_map::Entry::Occupied(_) => false,
        }
    }

    /// Registers `item` in `defined`, `live`, and `table` (overwriting any existing entry, e.g.
    /// enum sentinels).
    pub(crate) fn insert_or_overwrite_item(&mut self, item: LinkItem) {
        self.register_name(item.name.clone());
        self.table.insert(item.name.clone(), item);
    }

    /// Registers a freshly allocated compiler-generated item in `defined`, `live`, and `table`,
    /// emitting a compiler-bug diagnostic if the name collides with an existing item.
    pub(crate) fn insert_fresh_item_or_err(
        &mut self,
        dcx: &Sink,
        item: LinkItem,
        pass_label: &str,
    ) -> bool {
        self.register_name(item.name.clone());
        match self.table.entry(item.name.clone()) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(item);
                true
            }
            std::collections::btree_map::Entry::Occupied(slot) => {
                dcx.err(format!(
                    "mires: {pass_label} allocated the name `{}`, which the \
                     program already defines; this is a compiler bug, please report it",
                    slot.key().as_str()
                ));
                false
            }
        }
    }

    /// Removes a previously installed synthetic item from `table`, `defined`, and `live` in
    /// lockstep.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "symmetric LinkWorld counterpart to WorldTxn::remove_synthetic_item; exercised in unit tests"
        )
    )]
    pub(crate) fn remove_synthetic_item(&mut self, name: &JsName) {
        self.table.remove(name);
        self.defined.remove(name);
        self.live.remove(name);
    }

    /// Opens an RAII transactional [`WorldTxn`] over this world.
    pub(crate) fn begin_txn(self) -> WorldTxn<'a> {
        WorldTxn {
            txn: TableTxn::new(self.table),
            defined: self.defined,
            live: self.live,
        }
    }
}

/// Transactional [`LinkWorld`] pairing an RAII [`TableTxn`] with lockstep `defined`/`live` sets.
pub(crate) struct WorldTxn<'a> {
    txn: TableTxn<'a>,
    defined: BTreeSet<JsName>,
    live: BTreeSet<JsName>,
}

impl<'a> WorldTxn<'a> {
    #[inline]
    pub(crate) fn table(&self) -> &BTreeMap<JsName, LinkItem> {
        self.txn.table()
    }

    #[inline]
    pub(crate) fn table_mut(&mut self) -> &mut BTreeMap<JsName, LinkItem> {
        self.txn.table_mut()
    }

    #[inline]
    pub(crate) fn defined(&self) -> &BTreeSet<JsName> {
        &self.defined
    }

    #[inline]
    pub(crate) fn live(&self) -> &BTreeSet<JsName> {
        &self.live
    }

    #[inline]
    pub(crate) fn split_txn_and_sets_mut(
        &mut self,
    ) -> (
        &mut TableTxn<'a>,
        &mut BTreeSet<JsName>,
        &mut BTreeSet<JsName>,
    ) {
        (&mut self.txn, &mut self.defined, &mut self.live)
    }

    #[inline]
    pub(crate) fn split_table_and_sets_mut(
        &mut self,
    ) -> (
        &mut BTreeMap<JsName, LinkItem>,
        &mut BTreeSet<JsName>,
        &mut BTreeSet<JsName>,
    ) {
        (self.txn.table_mut(), &mut self.defined, &mut self.live)
    }

    #[inline]
    pub(crate) fn register_name(&mut self, name: JsName) {
        self.defined.insert(name.clone());
        self.live.insert(name);
    }

    #[inline]
    pub(crate) fn unregister_name_if_absent(&mut self, name: &JsName) {
        if !self.txn.table().contains_key(name) {
            self.defined.remove(name);
            self.live.remove(name);
        }
    }

    /// Removes a synthetic item from `table`, `defined`, and `live` in lockstep.
    pub(crate) fn remove_synthetic_item(&mut self, name: &JsName) {
        self.txn.table_mut().remove(name);
        self.defined.remove(name);
        self.live.remove(name);
    }

    /// Commits all recorded table edits and returns the underlying [`LinkWorld`].
    pub(crate) fn commit(self) -> LinkWorld<'a> {
        LinkWorld {
            table: self.txn.commit(),
            defined: self.defined,
            live: self.live,
        }
    }

    /// Rolls back all recorded table edits and returns the restored [`LinkWorld`].
    pub(crate) fn rollback(self) -> LinkWorld<'a> {
        LinkWorld {
            table: self.txn.rollback(),
            defined: self.defined,
            live: self.live,
        }
    }
}

/// Scoped RAII guard that temporarily detaches `repr_bodies` entries from a [`FuncTable`] so
/// interprocedural passes do not transform functions already replaced by native bodies, then
/// restores the detached entries verbatim on [`Drop`] without spuriously bumping `IrEpoch`.
pub(crate) struct WithoutReprBodiesGuard<'a, S> {
    funcs: &'a mut FuncTable<S>,
    excluded: Vec<(JsName, Result<VerifiedFunc<S>, Decline>)>,
}

impl<'a, S> WithoutReprBodiesGuard<'a, S> {
    pub(crate) fn new(
        funcs: &'a mut FuncTable<S>,
        repr_bodies: &BTreeMap<JsName, NativeBody>,
    ) -> Self {
        let mut excluded = Vec::new();
        if !repr_bodies.is_empty() {
            funcs.mutate_batch(|entries, _touched| {
                for name in repr_bodies.keys() {
                    if let Some(entry) = entries.remove(name) {
                        excluded.push((name.clone(), entry));
                    }
                }
                false
            });
        }
        Self { funcs, excluded }
    }
}

impl<S> Deref for WithoutReprBodiesGuard<'_, S> {
    type Target = FuncTable<S>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.funcs
    }
}

impl<S> DerefMut for WithoutReprBodiesGuard<'_, S> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.funcs
    }
}

impl<S> Drop for WithoutReprBodiesGuard<'_, S> {
    fn drop(&mut self) {
        if !self.excluded.is_empty() {
            let excluded = std::mem::take(&mut self.excluded);
            self.funcs.mutate_batch(|entries, _touched| {
                for (name, entry) in excluded {
                    entries.insert(name, entry);
                }
                false
            });
        }
    }
}

/// Scoped RAII guard detaching `repr_bodies` from a raw `BTreeMap` function map (used by ThinLTO
/// Stage 2) and restoring them verbatim on [`Drop`].
pub(crate) struct WithoutReprBodiesMapGuard<'a, S> {
    funcs: &'a mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    excluded: Vec<(JsName, Result<VerifiedFunc<S>, Decline>)>,
}

impl<'a, S> WithoutReprBodiesMapGuard<'a, S> {
    pub(crate) fn new(
        funcs: &'a mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        repr_bodies: &BTreeMap<JsName, NativeBody>,
    ) -> Self {
        let mut excluded = Vec::new();
        if !repr_bodies.is_empty() {
            for name in repr_bodies.keys() {
                if let Some(entry) = funcs.remove(name) {
                    excluded.push((name.clone(), entry));
                }
            }
        }
        Self { funcs, excluded }
    }
}

impl<S> Deref for WithoutReprBodiesMapGuard<'_, S> {
    type Target = BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.funcs
    }
}

impl<S> DerefMut for WithoutReprBodiesMapGuard<'_, S> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.funcs
    }
}

impl<S> Drop for WithoutReprBodiesMapGuard<'_, S> {
    fn drop(&mut self) {
        for (name, entry) in std::mem::take(&mut self.excluded) {
            self.funcs.insert(name, entry);
        }
    }
}

/// Synthetic `DefinitionId::crate_id` namespace reserved for fat-region clones and adapters.
const FAT_CLONE_CRATE_ID: u64 = u64::MAX - 2;

/// State owned by an active region-scoped `fat_str` partition (`fat_items` lowered with
/// `fat_str = true`, remaining items lowered with `fat_str = false`).
#[derive(Default)]
pub(crate) struct ActiveFatRegion {
    pub(crate) fat_items: BTreeSet<JsName>,
    pub(crate) added_items: BTreeSet<JsName>,
    pub(crate) added_item_ids: Vec<ItemId>,
    pub(crate) fat_call_retargets: crate::lower::CallRetargets,
    pub(crate) bstr_call_retargets: crate::lower::CallRetargets,
    pub(crate) fat_vtables: Option<VtableIndex>,
    pub(crate) abi_excluded_ids: BTreeSet<ItemId>,
}

/// State owned by an active partitioned `HostUtf16` string region (`host_items` lowered with
/// `StrWireRepr::HostUtf16`, remaining items lowered with `StrWireRepr::Bytes`, and direct
/// `H -> B` string-carrying edges routed through `$h2b` adapters).
#[derive(Default)]
pub(crate) struct ActiveHostRegionInstalled {
    pub(crate) host_items: BTreeSet<JsName>,
    pub(crate) added_items: BTreeSet<JsName>,
    pub(crate) host_call_retargets: crate::lower::CallRetargets,
    pub(crate) abi_excluded_ids: BTreeSet<ItemId>,
}

/// Self-contained whole-program string representation region: uniform `Bytes`, uniform `FatSlice`,
/// partitioned `FatSlice` vs `Bytes`, whole-program `HostUtf16`, or partitioned `HostUtf16` vs
/// `Bytes`.
///
/// Folds the former separate `fat_str: bool` + `InstalledFatRegion` pair into one exhaustive enum
/// so impossible combinations (e.g. `fat_str = true` with `HostUtf16Whole`) are unrepresentable.
#[derive(Default)]
pub(crate) enum InstalledStrRegion {
    #[default]
    UniformBytes,
    UniformFat,
    PartitionedFat(Box<ActiveFatRegion>),
    HostUtf16Whole,
    HostUtf16Partition(Box<ActiveHostRegionInstalled>),
}

impl InstalledStrRegion {
    #[inline]
    pub(crate) const fn uniform(fat_str: bool) -> Self {
        if fat_str {
            Self::UniformFat
        } else {
            Self::UniformBytes
        }
    }

    /// Whether a non-uniform speculative string region (`PartitionedFat`, `HostUtf16Whole`, or
    /// `HostUtf16Partition`) is active (for retry eligibility and ThinLTO cache persistence).
    #[inline]
    pub(crate) const fn is_speculative_region(&self) -> bool {
        matches!(
            self,
            Self::PartitionedFat(_) | Self::HostUtf16Whole | Self::HostUtf16Partition(_)
        )
    }

    #[inline]
    pub(crate) const fn is_fat_partition(&self) -> bool {
        matches!(self, Self::PartitionedFat(_))
    }

    /// Whether at least one item in the program uses `StrWireRepr::FatSlice`.
    #[inline]
    pub(crate) const fn has_fat_items(&self) -> bool {
        matches!(self, Self::UniformFat | Self::PartitionedFat(_))
    }

    /// Whether at least one item in the program uses a non-fat (`Bytes` or `HostUtf16`) string
    /// representation (eligibility gate for ASCII bstr analysis).
    #[inline]
    pub(crate) const fn has_non_fat_items(&self) -> bool {
        !matches!(self, Self::UniformFat)
    }

    /// Effective `fat_str` flag reported to link-time JS export facades: `true` only under uniform
    /// fat strings (a fat partition keeps every root/export outside `R` on `StrWireRepr::Bytes`).
    #[inline]
    pub(crate) const fn facade_fat_str(&self) -> bool {
        matches!(self, Self::UniformFat)
    }

    pub(crate) fn host_str_mode(&self) -> LaneHostStrMode {
        match self {
            Self::HostUtf16Whole => LaneHostStrMode::WholeProgram,
            Self::HostUtf16Partition(active) => {
                LaneHostStrMode::Partitioned(active.host_items.clone())
            }
            Self::UniformBytes | Self::UniformFat | Self::PartitionedFat(_) => LaneHostStrMode::Off,
        }
    }

    pub(crate) fn has_added_items(&self) -> bool {
        match self {
            Self::PartitionedFat(active) => !active.added_items.is_empty(),
            Self::HostUtf16Partition(active) => !active.added_items.is_empty(),
            Self::UniformBytes | Self::UniformFat | Self::HostUtf16Whole => false,
        }
    }

    pub(crate) fn added_items(&self) -> impl Iterator<Item = &JsName> {
        let items = match self {
            Self::PartitionedFat(active) => Some(&active.added_items),
            Self::HostUtf16Partition(active) => Some(&active.added_items),
            Self::UniformBytes | Self::UniformFat | Self::HostUtf16Whole => None,
        };
        items.into_iter().flat_map(|set| set.iter())
    }

    pub(crate) fn added_item_ids(&self) -> &[ItemId] {
        match self {
            Self::PartitionedFat(active) => &active.added_item_ids,
            Self::UniformBytes
            | Self::UniformFat
            | Self::HostUtf16Whole
            | Self::HostUtf16Partition(_) => &[],
        }
    }

    pub(crate) fn abi_excluded_ids(&self) -> impl Iterator<Item = ItemId> + '_ {
        let ids = match self {
            Self::PartitionedFat(active) => Some(&active.abi_excluded_ids),
            Self::HostUtf16Partition(active) => Some(&active.abi_excluded_ids),
            Self::UniformBytes | Self::UniformFat | Self::HostUtf16Whole => None,
        };
        ids.into_iter().flat_map(|set| set.iter().copied())
    }

    pub(crate) fn str_repr_for(&self, name: &JsName, plan: Option<&AbiPlan>) -> StrWireRepr {
        match self {
            Self::UniformBytes => StrWireRepr::Bytes,
            Self::UniformFat => StrWireRepr::FatSlice,
            Self::PartitionedFat(active) => {
                let is_fat = active.fat_items.contains(name)
                    || plan
                        .and_then(|p| p.clones().get(name))
                        .is_some_and(|src| active.fat_items.contains(src));
                StrWireRepr::from_fat(is_fat)
            }
            Self::HostUtf16Whole => StrWireRepr::HostUtf16,
            Self::HostUtf16Partition(active) => {
                let is_host = active.host_items.contains(name)
                    || plan
                        .and_then(|p| p.clones().get(name))
                        .is_some_and(|src| active.host_items.contains(src));
                if is_host {
                    StrWireRepr::HostUtf16
                } else {
                    StrWireRepr::Bytes
                }
            }
        }
    }

    pub(crate) fn host_str_mask(&self) -> crate::plan::bstr_abi::HostStrMask<'_> {
        match self {
            Self::HostUtf16Whole => crate::plan::bstr_abi::HostStrMask::WholeProgram,
            Self::HostUtf16Partition(active) => {
                crate::plan::bstr_abi::HostStrMask::Partition(&active.host_items)
            }
            Self::UniformBytes | Self::UniformFat | Self::PartitionedFat(_) => {
                crate::plan::bstr_abi::HostStrMask::None
            }
        }
    }

    #[inline]
    pub(crate) fn is_fat(&self, name: &JsName, plan: Option<&AbiPlan>) -> bool {
        self.str_repr_for(name, plan).is_fat()
    }

    pub(crate) fn vtables_for<'a>(
        &'a self,
        is_fat: bool,
        default_vtables: &'a VtableIndex,
    ) -> &'a VtableIndex {
        if let Self::PartitionedFat(active) = self {
            if is_fat {
                return active.fat_vtables.as_ref().unwrap_or(default_vtables);
            }
        }
        default_vtables
    }

    pub(crate) fn merged_retargets_for(
        &self,
        repr: StrWireRepr,
        plan_retargets: &crate::lower::CallRetargets,
    ) -> Option<crate::lower::CallRetargets> {
        let base = match self {
            Self::PartitionedFat(active) => {
                if repr.is_fat() {
                    &active.fat_call_retargets
                } else {
                    &active.bstr_call_retargets
                }
            }
            Self::HostUtf16Partition(active) if repr.is_host_utf16() => &active.host_call_retargets,
            Self::UniformBytes
            | Self::UniformFat
            | Self::HostUtf16Whole
            | Self::HostUtf16Partition(_) => return None,
        };
        if base.is_empty() {
            return None;
        }
        let mut merged = base.clone();
        for (&id, target) in plan_retargets {
            merged.insert(id, target.clone());
        }
        Some(merged)
    }

    /// Computes a deterministic 128-bit content digest over the active string region variant and
    /// every semantically observable field so Stage-2 whole-program `.part` entries are
    /// domain-separated by the resolved string region plan.
    pub(crate) fn digest(&self) -> Hash128 {
        fn hash_str(h: &mut Hasher128, s: &str) {
            h.write(&(s.len() as u64).to_le_bytes());
            h.write(s.as_bytes());
        }
        fn hash_def_id(h: &mut Hasher128, def: DefinitionId) {
            h.write(&def.crate_id.to_le_bytes());
            h.write(&def.local_hash.to_le_bytes());
        }
        fn hash_item_id(h: &mut Hasher128, id: ItemId) {
            hash_def_id(h, id.definition);
            h.write(&id.instantiation.to_le_bytes());
        }
        fn hash_name_set(h: &mut Hasher128, set: &BTreeSet<JsName>) {
            h.write(&(set.len() as u64).to_le_bytes());
            for name in set {
                hash_str(h, name.as_str());
            }
        }
        fn hash_item_id_set(h: &mut Hasher128, set: &BTreeSet<ItemId>) {
            h.write(&(set.len() as u64).to_le_bytes());
            for &id in set {
                hash_item_id(h, id);
            }
        }
        fn hash_call_retargets(h: &mut Hasher128, map: &crate::lower::CallRetargets) {
            h.write(&(map.len() as u64).to_le_bytes());
            for (&id, target) in map {
                hash_item_id(h, id);
                hash_str(h, target.as_str());
            }
        }

        let mut h = Hasher128::new();
        h.write(b"mires.str_region.digest.v1\0");
        match self {
            Self::UniformBytes => h.write(&[0]),
            Self::UniformFat => h.write(&[1]),
            Self::PartitionedFat(active) => {
                h.write(&[2]);
                let ActiveFatRegion {
                    fat_items,
                    added_items,
                    added_item_ids,
                    fat_call_retargets,
                    bstr_call_retargets,
                    fat_vtables,
                    abi_excluded_ids,
                } = active.as_ref();
                hash_name_set(&mut h, fat_items);
                hash_name_set(&mut h, added_items);
                let mut sorted_added_ids = added_item_ids.clone();
                sorted_added_ids.sort_unstable();
                h.write(&(sorted_added_ids.len() as u64).to_le_bytes());
                for id in sorted_added_ids {
                    hash_item_id(&mut h, id);
                }
                hash_call_retargets(&mut h, fat_call_retargets);
                hash_call_retargets(&mut h, bstr_call_retargets);
                match fat_vtables {
                    Some(vtables) => {
                        h.write(&[1]);
                        h.write(&(vtables.len() as u64).to_le_bytes());
                        for (&(ty, def), name) in vtables {
                            h.write(&ty.0.to_le_bytes());
                            match def {
                                Some(key) => {
                                    h.write(&[1]);
                                    hash_def_id(&mut h, key.def);
                                    h.write(&key.args_hash.to_le_bytes());
                                }
                                None => h.write(&[0]),
                            }
                            hash_str(&mut h, name);
                        }
                    }
                    None => h.write(&[0]),
                }
                hash_item_id_set(&mut h, abi_excluded_ids);
            }
            Self::HostUtf16Whole => h.write(&[3]),
            Self::HostUtf16Partition(active) => {
                h.write(&[4]);
                let ActiveHostRegionInstalled {
                    host_items,
                    added_items,
                    host_call_retargets,
                    abi_excluded_ids,
                } = active.as_ref();
                hash_name_set(&mut h, host_items);
                hash_name_set(&mut h, added_items);
                hash_call_retargets(&mut h, host_call_retargets);
                hash_item_id_set(&mut h, abi_excluded_ids);
            }
        }
        h.finish()
    }
}

/// Mutable lane driver state threaded into [`install_fat_region_and_bodies`] and
/// [`install_host_region_and_bodies`].
pub(crate) struct FatRegionEnv<'a> {
    pub(crate) defined: &'a mut BTreeSet<JsName>,
    pub(crate) live: &'a mut BTreeSet<JsName>,
    pub(crate) names: &'a mut Vec<JsName>,
    pub(crate) items: &'a mut ItemIndex,
    pub(crate) vtables: &'a VtableIndex,
    pub(crate) byte_views: ByteViewPlan,
    pub(crate) heap: &'a mut HeapPlan,
    pub(crate) fat_str: bool,
    pub(crate) opts: &'a Opts,
}

/// Payload installed alongside a cloned [`LinkItem`].
enum ClonePayload<S> {
    /// A cloned verified JIR-R [`VerifiedFunc`] whose `item` is rewritten to the synthetic `ItemId`.
    Func(VerifiedFunc<S>),
    /// A synthesized JS [`NativeBody`] (clears `entry.standard` and excludes from flat ABI).
    Native(NativeBody),
}

/// Allocates collision-free synthetic clone/adapter names and [`ItemId`]s and registers cloned
/// [`LinkItem`]s into `txn`, `items`, `funcs`/`repr_bodies`, and an active region partition.
struct CloneInstaller<'a, 't> {
    txn: &'a mut TableTxn<'t>,
    defined: &'a BTreeSet<JsName>,
    items: &'a mut ItemIndex,
    active: Option<Box<ActiveFatRegion>>,
    next_hash: u64,
}

impl<'a, 't> CloneInstaller<'a, 't> {
    fn new(
        txn: &'a mut TableTxn<'t>,
        defined: &'a BTreeSet<JsName>,
        items: &'a mut ItemIndex,
    ) -> Self {
        Self {
            txn,
            defined,
            items,
            active: None,
            next_hash: 1,
        }
    }

    fn into_installed(self) -> InstalledStrRegion {
        match self.active {
            Some(active) => InstalledStrRegion::PartitionedFat(active),
            None => InstalledStrRegion::UniformFat,
        }
    }

    fn activate(&mut self) -> &mut ActiveFatRegion {
        self.active
            .get_or_insert_with(|| Box::new(ActiveFatRegion::default()))
    }

    fn is_region_active(&self) -> bool {
        self.active.is_some()
    }

    fn fresh_name(&mut self, base: &JsName, suffix: &str) -> JsName {
        let mut candidate = JsName::new(format!("{}${suffix}", base.as_str()));
        while self.txn.table().contains_key(&candidate) || self.defined.contains(&candidate) {
            self.next_hash += 1;
            candidate = JsName::new(format!("{}${suffix}{}", base.as_str(), self.next_hash));
        }
        candidate
    }

    fn fresh_item_id(&mut self) -> ItemId {
        loop {
            let id = ItemId {
                definition: DefinitionId {
                    crate_id: FAT_CLONE_CRATE_ID,
                    local_hash: self.next_hash,
                },
                instantiation: 0,
            };
            self.next_hash += 1;
            if !self.items.contains_key(&id) {
                return id;
            }
        }
    }

    /// Clones `orig_name` under a fresh `{orig_name}${suffix}` name and synthetic `ItemId`,
    /// registering its `LinkItem`, `ItemIndex` entry, `VerifiedFunc`/`NativeBody`, and
    /// `fat_call_retargets`. Requires an active region partition.
    fn install_synthetic_clone<S>(
        &mut self,
        orig_name: &JsName,
        orig_id: Option<ItemId>,
        suffix: &str,
        payload: ClonePayload<S>,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    ) -> Option<(JsName, ItemId)> {
        if !self.is_region_active() {
            return None;
        }
        let orig_item = self.txn.table().get(orig_name)?.clone();
        let clone_name = self.fresh_name(orig_name, suffix);
        let synth_id = self.fresh_item_id();

        let mut cloned_item = crate::plan::native_types::clone_link_item(orig_item, &clone_name);
        cloned_item.jir.set_body_item_id(synth_id);
        if let Some(summary) = cloned_item.jir.summary_mut() {
            summary.key.item = Some(synth_id);
        }

        let active = self.active.as_deref_mut()?;
        let is_native = matches!(payload, ClonePayload::Native(_));
        if let Some(oid) = orig_id {
            if let Some(mut entry) = self.items.get(&oid).cloned() {
                entry.name = clone_name.as_str().to_owned();
                if is_native {
                    entry.standard = None;
                }
                self.items.insert(synth_id, entry);
                active.added_item_ids.push(synth_id);
            }
        }

        self.txn.table_mut().insert(clone_name.clone(), cloned_item);
        match payload {
            ClonePayload::Func(cloned_func) => {
                funcs.insert(clone_name.clone(), Ok(cloned_func.with_item(synth_id)));
            }
            ClonePayload::Native(native_body) => {
                repr_bodies.insert(clone_name.clone(), native_body);
                active.abi_excluded_ids.insert(synth_id);
            }
        }

        active.fat_items.insert(clone_name.clone());
        active.added_items.insert(clone_name.clone());
        active
            .fat_call_retargets
            .insert(synth_id, clone_name.clone());
        Some((clone_name, synth_id))
    }

    /// Installs a thin `$b2f` boundary entry adapter converting a `!R` byte-string argument to a
    /// fat slice before calling `entry_name`.
    fn install_entry_adapter(
        &mut self,
        entry_name: &JsName,
        entry_id: ItemId,
        adapter_body: NativeBody,
        repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    ) {
        if !self.is_region_active() {
            return;
        }
        let Some(entry_item) = self.txn.table().get(entry_name).cloned() else {
            return;
        };
        let adapter_name = self.fresh_name(entry_name, "b2f");
        let adapter_item = crate::plan::native_types::clone_link_item(entry_item, &adapter_name);
        self.txn
            .table_mut()
            .insert(adapter_name.clone(), adapter_item);
        repr_bodies.insert(adapter_name.clone(), adapter_body);
        if let Some(active) = self.active.as_deref_mut() {
            active.fat_items.insert(adapter_name.clone());
            active.added_items.insert(adapter_name.clone());
            active.bstr_call_retargets.insert(entry_id, adapter_name);
            active.abi_excluded_ids.insert(entry_id);
        }
    }
}

/// Builds a thin parameter-forwarding adapter `NativeBody` that transforms parameter
/// `str_param_idx` via `convert_str` before invoking `target_name`.
fn build_str_param_adapter_body(
    target_name: &JsName,
    param_count: usize,
    str_param_idx: usize,
    has_loc: bool,
    mut convert_str: impl FnMut(jsast::Expr) -> jsast::Expr,
) -> NativeBody {
    let mut params: Vec<String> = (0..param_count).map(|i| format!("$p{i}")).collect();
    let mut call_args: Vec<jsast::Expr> = (0..param_count)
        .map(|i| {
            let p = jsast::id(format!("$p{i}"));
            if i == str_param_idx {
                convert_str(p)
            } else {
                p
            }
        })
        .collect();
    if has_loc {
        params.push("$loc".to_owned());
        call_args.push(jsast::id("$loc"));
    }
    NativeBody {
        parameters: params,
        statements: vec![jsast::ret(jsast::call(
            jsast::id(target_name.as_str()),
            call_args,
        ))],
    }
}

/// Retargets direct `Call` (and optionally `Drop`) `ItemId`s inside `fat_items` functions from
/// original callee IDs/names to their synthetic `$fstr`/`$f2b` clone IDs.
fn retarget_fat_item_calls<S>(
    fat_items: &BTreeSet<JsName>,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    id_retargets: &BTreeMap<ItemId, ItemId>,
    name_retargets: &BTreeMap<JsName, ItemId>,
    include_drops: bool,
) {
    if name_retargets.is_empty() && id_retargets.is_empty() {
        return;
    }
    for fname in fat_items {
        if !include_drops && repr_bodies.contains_key(fname) {
            continue;
        }
        let Some(Ok(func)) = funcs.get_mut(fname) else {
            continue;
        };
        let Some(interns) = table.get(fname).and_then(|i| i.jir.interns()) else {
            continue;
        };
        let remap = |item: ItemId, link_name| {
            id_retargets.get(&item).copied().or_else(|| {
                interns
                    .str(link_name)
                    .and_then(|target_str| name_retargets.get(target_str).copied())
            })
        };
        func.retarget_direct_items(remap, |item, link_name| {
            include_drops.then(|| remap(item, link_name)).flatten()
        });
    }
}

/// Remaps `$fstr`-cloned methods and supertrait vtables inside a single vtable [`LinkItem`].
fn remap_vtable_item(
    vt_item: &mut LinkItem,
    clone_name_map: &BTreeMap<JsName, (JsName, ItemId)>,
    vtable_clone_names: &BTreeMap<JsName, JsName>,
) {
    let Some(orig_interns) = vt_item.jir.interns().cloned() else {
        return;
    };
    let mut new_interns = orig_interns;
    let mut changed = false;
    if let Some(vtable) = vt_item.jir.body_mut().and_then(Body::as_vtable_mut) {
        if let Some(d) = &mut vtable.drop_in_place {
            if let Some(mname) = new_interns.str(d.link_name).map(str::to_owned) {
                let key = JsName::new(mname);
                if let Some((clone_n, clone_id)) = clone_name_map.get(&key) {
                    d.item = *clone_id;
                    d.link_name = new_interns.intern_str(clone_n.as_str());
                    changed = true;
                }
            }
        }
        for entry in &mut vtable.methods {
            match entry {
                VtableMethod::Method(d) => {
                    if let Some(mname) = new_interns.str(d.link_name).map(str::to_owned) {
                        let key = JsName::new(mname);
                        if let Some((clone_n, clone_id)) = clone_name_map.get(&key) {
                            d.item = *clone_id;
                            d.link_name = new_interns.intern_str(clone_n.as_str());
                            changed = true;
                        }
                    }
                }
                VtableMethod::TraitVPtr(sv) => {
                    if let Some(sname) = new_interns.str(*sv).map(str::to_owned) {
                        let key = JsName::new(sname);
                        if let Some(clone_sv) = vtable_clone_names.get(&key) {
                            *sv = new_interns.intern_str(clone_sv.as_str());
                            changed = true;
                        }
                    }
                }
                VtableMethod::Vacant => {}
            }
        }
    }
    if changed {
        vt_item.jir.use_shared_interns(Arc::new(new_interns));
    }
}

/// Installs region-scoped `$fstr` clones, vtables, `$f2b`/`$b2f` boundary adapters, fast
/// `Uint8Array` `core::str` `NativeBody`s, and `&str`-crossing `NativeString` bridges without
/// retaining a caller-owned transaction (commits immediately).
pub(crate) fn install_fat_region_and_bodies_no_undo<S>(
    table: &mut BTreeMap<JsName, LinkItem>,
    env: &mut FatRegionEnv<'_>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    region_plan: &FatStrRegion,
) -> (InstalledStrRegion, FatStrOptCtx) {
    let mut txn = TableTxn::new(table);
    let out = install_fat_region_and_bodies(&mut txn, env, funcs, repr_bodies, region_plan);
    let _ = txn.commit();
    out
}

/// Installs region-scoped `$fstr` clones, vtables, `$f2b`/`$b2f` boundary adapters, fast
/// `Uint8Array` `core::str` `NativeBody`s, and `&str`-crossing `NativeString` bridges, recording
/// any in-place vtable edits into `txn`.
pub(super) fn install_fat_region_and_bodies<S>(
    txn: &mut TableTxn<'_>,
    env: &mut FatRegionEnv<'_>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    region_plan: &FatStrRegion,
) -> (InstalledStrRegion, FatStrOptCtx) {
    let passes = crate::opt::pass_config::PassConfig::from_opts(env.opts);
    if !env.fat_str {
        return (InstalledStrRegion::UniformBytes, FatStrOptCtx::default());
    }
    if !passes.is_optimized() || !passes.bstr_opt() {
        return (InstalledStrRegion::UniformFat, FatStrOptCtx::default());
    }

    let mut opt_ctx = FatStrOptCtx::default();
    let offered_set: BTreeSet<JsName> = env.names.iter().cloned().collect();

    let installed = {
        let mut installer = CloneInstaller::new(txn, env.defined, env.items);

        // 0. If region-scoped `fat_str` is enabled, install `$fstr` clones for shared downward
        //    callees, clone shared `&str`-carrying vtables, install `$f2b`/`$b2f` adapters, and
        //    retarget `R` calls/drops to the `$fstr` clones.
        if let FatStrRegion::Active(active_region) = region_plan {
            install_region_partition(
                &mut installer,
                env.vtables,
                funcs,
                repr_bodies,
                active_region,
                &mut opt_ctx,
            );
        }

        // 1. Record authenticated `core::char::encode_utf8_raw*` names (and `$fstr` clones)
        //    for constant-char `starts_with`/`ends_with`/`eq` folding inside `fat_str` items.
        record_encode_utf8_names(installer.items, &mut opt_ctx);

        // Helper maps for region-scoped mode: retarget `R` calls to dedicated `$fstr` `NativeBody`
        // clones so `!R` callers never invoke fat-slice bodies.
        let mut std_retargets = FatStdRetargets::default();

        // 2. Install fast `Uint8Array` fat-slice `NativeBody`s for all live `is_fast_str_op()`
        //    items when Tier A typed heap is active and raw byte views are absent.
        let fast_direct_bytes = env.heap.typed_heap_enabled()
            && !env.heap.non_rc_raw_alloc_reachable()
            && env.byte_views.mode() != ByteViewMode::RawByteDerefs;
        opt_ctx.fast_direct_bytes = fast_direct_bytes;
        opt_ctx.track_string_capacity = env.heap.string_capacity_observed();
        if fast_direct_bytes {
            install_fast_str_op_bodies(
                &mut installer,
                env.live,
                &offered_set,
                funcs,
                repr_bodies,
                &mut opt_ctx,
                &mut std_retargets,
            );
        }

        // 3. Bridge the 10 `&str`-crossing `NativeString` operations inside `fat_str = true`
        //    functions (`fat_items` when region-scoped, or all functions when whole-program).
        if env.heap.native_string_enabled() {
            install_nstr_bridges(
                &mut installer,
                &mut NstrBridgeScope {
                    live: env.live,
                    offered_set: &offered_set,
                    heap: env.heap,
                },
                funcs,
                repr_bodies,
                &mut opt_ctx,
                &mut std_retargets,
            );
        }

        // Retarget calls inside `fat_items` to the dedicated `$fstr` fast-str and bridge clones.
        if let Some(active) = installer.active.as_deref() {
            retarget_fat_item_calls(
                &active.fat_items,
                installer.txn.table(),
                funcs,
                repr_bodies,
                &std_retargets.by_id,
                &std_retargets.by_name,
                false,
            );
        }
        installer.into_installed()
    };

    // Register all added region items (`$fstr` clones, vtables, `$b2f` adapters, bridges).
    if installed.has_added_items() {
        for added in installed.added_items() {
            env.names.push(added.clone());
            env.defined.insert(added.clone());
            env.live.insert(added.clone());
        }
        env.names.sort();
        env.names.dedup();
    }

    (installed, opt_ctx)
}

fn install_region_partition<S>(
    installer: &mut CloneInstaller<'_, '_>,
    default_vtables: &VtableIndex,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    region_plan: &ActiveFatStrRegion,
    opt_ctx: &mut FatStrOptCtx,
) {
    {
        let active = installer.activate();
        active
            .fat_items
            .extend(region_plan.fat_only.iter().cloned());
        active
            .fat_items
            .extend(region_plan.fat_statics.iter().cloned());
        active
            .fat_items
            .extend(region_plan.fat_only_vtables.iter().cloned());
    }

    // Allocate `$fstr` clones for shared downward callees.
    let mut clone_name_map: BTreeMap<JsName, (JsName, ItemId)> = BTreeMap::new();
    let mut orig_id_to_clone: BTreeMap<ItemId, ItemId> = BTreeMap::new();
    let mut orig_name_to_clone: BTreeMap<JsName, ItemId> = BTreeMap::new();
    for orig_name in &region_plan.shared_clones {
        let Some(Ok(orig_func)) = funcs.get(orig_name).cloned() else {
            continue;
        };
        let orig_id = orig_func.item;
        if let Some((clone_name, synth_id)) = installer.install_synthetic_clone(
            orig_name,
            Some(orig_id),
            "fstr",
            ClonePayload::Func(orig_func),
            funcs,
            repr_bodies,
        ) {
            opt_ctx.vtable_remaps.insert(
                orig_name.as_str().to_owned(),
                clone_name.as_str().to_owned(),
            );
            clone_name_map.insert(orig_name.clone(), (clone_name, synth_id));
            orig_id_to_clone.insert(orig_id, synth_id);
            orig_name_to_clone.insert(orig_name.clone(), synth_id);
        }
    }

    // Allocate `$fstr` names for shared `&str`-carrying vtables.
    let mut vtable_clone_names: BTreeMap<JsName, JsName> = BTreeMap::new();
    for vt_name in &region_plan.shared_vtables {
        let clone_vt = installer.fresh_name(vt_name, "fstr");
        vtable_clone_names.insert(vt_name.clone(), clone_vt.clone());
        opt_ctx
            .vtable_remaps
            .insert(vt_name.as_str().to_owned(), clone_vt.as_str().to_owned());
    }

    // Remap `fat_only_vtables` in place in `table`, recording original bodies in `txn`.
    for vt_name in &region_plan.fat_only_vtables {
        installer.txn.edit_body_in_place(vt_name, |vt_item| {
            remap_vtable_item(vt_item, &clone_name_map, &vtable_clone_names);
        });
    }

    // Clone and remap `shared_vtables` into `table` and build `fat_vtables` index.
    if !vtable_clone_names.is_empty() {
        let mut fat_vt_idx = default_vtables.clone();
        for (orig_vt, clone_vt) in &vtable_clone_names {
            if let Some(orig_item) = installer.txn.table().get(orig_vt).cloned() {
                let mut cloned_vt = crate::plan::native_types::clone_link_item(orig_item, clone_vt);
                remap_vtable_item(&mut cloned_vt, &clone_name_map, &vtable_clone_names);
                if let Some(vtable) = cloned_vt.jir.body().and_then(Body::as_vtable) {
                    fat_vt_idx.insert(
                        (vtable.concrete, vtable.trait_ref),
                        clone_vt.as_str().to_owned(),
                    );
                }
                installer
                    .txn
                    .table_mut()
                    .insert(clone_vt.clone(), cloned_vt);
                let active = installer.activate();
                active.fat_items.insert(clone_vt.clone());
                active.added_items.insert(clone_vt.clone());
            }
        }
        installer.activate().fat_vtables = Some(fat_vt_idx);
    }

    // Install thin `$f2b` downward exit adapters for large shared single-`&str`-param
    // callees kept in `!R` (`fat_str = false`).
    for (exit_name, &str_param_idx) in &region_plan.exit_str_params {
        let Some(Ok(exit_func)) = funcs.get(exit_name) else {
            continue;
        };
        let exit_id = exit_func.item;
        let adapter_body = build_str_param_adapter_body(
            exit_name,
            exit_func.sig.arguments.len(),
            str_param_idx,
            exit_func.sig.abi.caller_location,
            fat_slice_to_bstr,
        );
        if let Some((_, synth_id)) = installer.install_synthetic_clone(
            exit_name,
            Some(exit_id),
            "f2b",
            ClonePayload::Native(adapter_body),
            funcs,
            repr_bodies,
        ) {
            installer.activate().abi_excluded_ids.insert(exit_id);
            orig_id_to_clone.insert(exit_id, synth_id);
            orig_name_to_clone.insert(exit_name.clone(), synth_id);
        }
    }

    // Retarget direct calls and drops inside all `fat_items` functions from `orig_id`
    // (or `orig_name`) -> `clone_id` so `fat_items` exclusively call `$fstr` clones and
    // `$f2b` exit adapters.
    if let Some(active) = installer.active.as_deref() {
        retarget_fat_item_calls(
            &active.fat_items,
            installer.txn.table(),
            funcs,
            repr_bodies,
            &orig_id_to_clone,
            &orig_name_to_clone,
            true,
        );
    }

    // Install thin `$b2f` boundary entry adapters for any `!R -> R` entry with 1 `&str` param.
    for (entry_name, &str_param_idx) in &region_plan.entry_str_params {
        let Some(Ok(entry_func)) = funcs.get(entry_name) else {
            continue;
        };
        let entry_id = entry_func.item;
        let adapter_body = build_str_param_adapter_body(
            entry_name,
            entry_func.sig.arguments.len(),
            str_param_idx,
            entry_func.sig.abi.caller_location,
            |p| jsast::rt_call("bstr_bytes", vec![p]),
        );
        installer.install_entry_adapter(entry_name, entry_id, adapter_body, repr_bodies);
    }
}

fn record_encode_utf8_names(items: &ItemIndex, opt_ctx: &mut FatStrOptCtx) {
    for entry in items.values() {
        if !entry.is_core {
            continue;
        }
        let is_encode_utf8 = entry
            .name
            .starts_with("core$char$methods$encode_utf8_raw$h")
            || entry
                .name
                .starts_with("core$char$methods$encode_utf8_raw_unchecked$h")
            || entry.name.starts_with("core$char$encode_utf8_raw$h")
            || entry
                .name
                .starts_with("core$char$encode_utf8_raw_unchecked$h")
            || entry.name.starts_with("core$char$methods$encode_utf8$h");
        if is_encode_utf8 {
            opt_ctx.register_role(entry.name.clone(), FatStrFnRole::EncodeUtf8);
            if let Some(cloned) = opt_ctx.vtable_remaps.get(&entry.name).cloned() {
                opt_ctx.register_role(cloned, FatStrFnRole::EncodeUtf8);
            }
        }
    }
}

/// Retarget maps for region-scoped `$fstr` fast-str and `NativeString` bridge clones.
#[derive(Default)]
struct FatStdRetargets {
    by_name: BTreeMap<JsName, ItemId>,
    by_id: BTreeMap<ItemId, ItemId>,
}

fn install_fast_str_op_bodies<S>(
    installer: &mut CloneInstaller<'_, '_>,
    live: &BTreeSet<JsName>,
    offered_set: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    opt_ctx: &mut FatStrOptCtx,
    retargets: &mut FatStdRetargets,
) {
    let mut fast_ops = Vec::new();
    for (name, item) in installer.txn.table().iter() {
        if !live.contains(name) || !offered_set.contains(name) || repr_bodies.contains_key(name) {
            continue;
        }
        let Some(body_ref) = item.jir.body_ref() else {
            continue;
        };
        let Some(BodySemantic::Standard(op)) = body_ref.semantic() else {
            continue;
        };
        if !op.is_fast_str_op() {
            continue;
        }
        if let Some((native_body, cmp_variants)) = build_fat_str_fast_op_body(op, item, body_ref) {
            fast_ops.push((name.clone(), body_ref.item(), op, native_body, cmp_variants));
        }
    }

    for (name, orig_id, op, native_body, cmp_variants) in fast_ops {
        let installed_name = if installer.is_region_active() {
            let Some((clone_name, synth_id)) = installer.install_synthetic_clone(
                &name,
                Some(orig_id),
                "fstr",
                ClonePayload::Native(native_body),
                funcs,
                repr_bodies,
            ) else {
                continue;
            };
            retargets.by_name.insert(name, synth_id);
            retargets.by_id.insert(orig_id, synth_id);
            clone_name
        } else {
            repr_bodies.insert(name.clone(), native_body);
            name
        };
        match op {
            StandardOperation::BstrEq => {
                opt_ctx.register_role(installed_name.as_str().to_owned(), FatStrFnRole::StrEq);
            }
            StandardOperation::BstrCmp => {
                if let Some((less, equal, greater)) = cmp_variants {
                    opt_ctx.register_role(
                        installed_name.as_str().to_owned(),
                        FatStrFnRole::StrCmp {
                            less,
                            equal,
                            greater,
                        },
                    );
                }
            }
            StandardOperation::BstrStartsWith => {
                opt_ctx.register_role(
                    installed_name.as_str().to_owned(),
                    FatStrFnRole::StrStartsWith,
                );
            }
            StandardOperation::BstrEndsWith => {
                opt_ctx.register_role(
                    installed_name.as_str().to_owned(),
                    FatStrFnRole::StrEndsWith,
                );
            }
            _ => {}
        }
    }
}

struct NstrBridgeScope<'a> {
    live: &'a BTreeSet<JsName>,
    offered_set: &'a BTreeSet<JsName>,
    heap: &'a mut HeapPlan,
}

fn install_nstr_bridges<S>(
    installer: &mut CloneInstaller<'_, '_>,
    scope: &mut NstrBridgeScope<'_>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    opt_ctx: &mut FatStrOptCtx,
    retargets: &mut FatStdRetargets,
) {
    let live = scope.live;
    let offered_set = scope.offered_set;
    let heap = &mut *scope.heap;
    let mut bridge_targets: BTreeMap<JsName, StandardOperation> = BTreeMap::new();
    let mut unbridgeable = false;
    if !installer.is_region_active() {
        for (name, item) in installer.txn.table().iter() {
            if !live.contains(name) || !offered_set.contains(name) {
                continue;
            }
            if let Some(BodySemantic::Standard(op)) = item.jir.semantic() {
                if is_fat_str_bridged_nstr_op(op) {
                    bridge_targets.insert(name.clone(), op);
                }
            }
        }
    }
    for (fname, entry) in funcs.iter() {
        if repr_bodies.contains_key(fname)
            || installer
                .active
                .as_deref()
                .is_some_and(|active| !active.fat_items.contains(fname))
        {
            continue;
        }
        let Ok(func) = entry else { continue };
        let Some(interns) = installer
            .txn
            .table()
            .get(fname)
            .and_then(|item| item.jir.interns())
        else {
            continue;
        };
        for block in &func.blocks {
            for op in block.all_ops() {
                if let OpKind::Call {
                    callee,
                    semantic: CallSemantic::Standard(std_op),
                    ..
                } = &op.kind
                {
                    if !is_fat_str_bridged_nstr_op(*std_op) {
                        continue;
                    }
                    let RCallee::Direct { link_name, .. } = callee else {
                        unbridgeable = true;
                        continue;
                    };
                    let Some(target_str) = interns.str(*link_name) else {
                        unbridgeable = true;
                        continue;
                    };
                    let target_name = JsName::new(target_str.to_owned());
                    if !offered_set.contains(&target_name)
                        || !installer.txn.table().contains_key(&target_name)
                    {
                        unbridgeable = true;
                        continue;
                    }
                    bridge_targets.entry(target_name).or_insert(*std_op);
                }
            }
        }
    }

    if unbridgeable {
        // Fail closed if any `&str`-crossing `NativeString` call cannot be routed to a
        // bridged `NativeBody` (e.g. under partial `lane_only` filtering).
        heap.disable_native_string();
        return;
    }

    for (target_name, op) in bridge_targets {
        let installed_name = if installer.is_region_active() {
            let orig_id = installer
                .txn
                .table()
                .get(&target_name)
                .and_then(|item| item.jir.body_item_id());
            let Some((clone_name, synth_id)) = installer.install_synthetic_clone(
                &target_name,
                orig_id,
                "fstr",
                ClonePayload::Native(build_fat_str_nstr_bridge_body(
                    op,
                    heap.string_capacity_observed(),
                )),
                funcs,
                repr_bodies,
            ) else {
                continue;
            };
            if let Some(oid) = orig_id {
                retargets.by_id.insert(oid, synth_id);
            }
            retargets.by_name.insert(target_name, synth_id);
            clone_name
        } else {
            if !repr_bodies.contains_key(&target_name) {
                repr_bodies.insert(
                    target_name.clone(),
                    build_fat_str_nstr_bridge_body(op, heap.string_capacity_observed()),
                );
            }
            target_name
        };
        match op {
            StandardOperation::NativeStrAsStr | StandardOperation::StringAsStr => {
                opt_ctx.register_role(installed_name.as_str().to_owned(), FatStrFnRole::NstrAsStr);
            }
            StandardOperation::NativeStrFromStr => {
                opt_ctx.register_role(
                    installed_name.as_str().to_owned(),
                    FatStrFnRole::NstrFromStr,
                );
            }
            StandardOperation::NativeStrPushStr => {
                opt_ctx.register_role(
                    installed_name.as_str().to_owned(),
                    FatStrFnRole::NstrPushStr,
                );
            }
            _ => {}
        }
    }

    for (fname, entry) in funcs.iter_mut() {
        if repr_bodies.contains_key(fname)
            || installer
                .active
                .as_deref()
                .is_some_and(|active| !active.fat_items.contains(fname))
        {
            continue;
        }
        let Ok(func) = entry else { continue };
        func.map_call_semantics(|semantic| {
            if matches!(
                semantic,
                CallSemantic::Standard(std_op) if is_fat_str_bridged_nstr_op(*std_op)
            ) {
                *semantic = CallSemantic::Ordinary;
            }
        });
    }
}

/// Builds a thin `$h2b` boundary adapter `NativeBody` converting bare `&str`/`String`/`&String`
/// arguments from `HostUtf16` to `Bytes` (via `__rt.bstr_in`) before invoking `target_name`, and
/// converting any bare `&str`/`String` return value back to `HostUtf16` (via `__rt.bstr_out`).
fn build_host_to_bytes_adapter_body(
    target_name: &JsName,
    spec: &HostToBytesAdapter,
    track_string_capacity: bool,
) -> NativeBody {
    let mut parameters: Vec<String> = (0..spec.params.len()).map(|i| format!("$p{i}")).collect();
    let mut statements = Vec::new();
    let mut call_args = Vec::with_capacity(spec.params.len() + usize::from(spec.caller_location));
    for (i, &kind) in spec.params.iter().enumerate() {
        let p = jsast::id(format!("$p{i}"));
        match kind {
            HostBridgeKind::Pass => call_args.push(p),
            HostBridgeKind::StrRef => {
                call_args.push(jsast::rt_call("bstr_in", vec![p]));
            }
            HostBridgeKind::OwnedString | HostBridgeKind::SharedStringRef => {
                let converted = jsast::rt_call("bstr_in", vec![jsast::member(p, "s")]);
                if track_string_capacity {
                    let s_name = format!("$hs{i}");
                    let s_id = jsast::id(s_name.clone());
                    statements.push(jsast::const_(s_name, converted));
                    call_args.push(jsast::object_of(vec![
                        ("s", s_id.clone()),
                        ("cap", jsast::member(s_id, "length")),
                    ]));
                } else {
                    call_args.push(jsast::object_of(vec![("s", converted)]));
                }
            }
        }
    }
    if spec.caller_location {
        parameters.push("$loc".to_owned());
        call_args.push(jsast::id("$loc"));
    }
    let call = jsast::call(jsast::id(target_name.as_str()), call_args);
    match spec.result {
        HostBridgeKind::Pass => {
            statements.push(jsast::ret(call));
        }
        HostBridgeKind::StrRef => {
            statements.push(jsast::ret(jsast::rt_call("bstr_out", vec![call])));
        }
        HostBridgeKind::OwnedString | HostBridgeKind::SharedStringRef => {
            let r_name = "$hr".to_owned();
            let r_id = jsast::id(r_name.clone());
            statements.push(jsast::const_(r_name, call));
            let converted = jsast::rt_call("bstr_out", vec![jsast::member(r_id, "s")]);
            if track_string_capacity {
                let s_name = "$hrs".to_owned();
                let s_id = jsast::id(s_name.clone());
                statements.push(jsast::const_(s_name, converted));
                statements.push(jsast::ret(jsast::object_of(vec![
                    ("s", s_id.clone()),
                    ("cap", jsast::member(s_id, "length")),
                ])));
            } else {
                statements.push(jsast::ret(jsast::object_of(vec![("s", converted)])));
            }
        }
    }
    NativeBody {
        parameters,
        statements,
    }
}

/// Installs a whole-program or partitioned `HostUtf16` region plan, synthesizing `$h2b` boundary
/// adapters for direct `HostUtf16 -> Bytes` calls.
pub(crate) fn install_host_region_and_bodies(
    table: &mut BTreeMap<JsName, LinkItem>,
    env: &mut FatRegionEnv<'_>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    plan: &HostStrRegion,
) -> InstalledStrRegion {
    match plan {
        HostStrRegion::Disabled => InstalledStrRegion::UniformBytes,
        HostStrRegion::WholeProgram => InstalledStrRegion::HostUtf16Whole,
        HostStrRegion::Partitioned(active_plan) => {
            let track_string_capacity = env.heap.string_capacity_observed();
            let mut installed = Box::new(ActiveHostRegionInstalled {
                host_items: active_plan.host_items.clone(),
                ..ActiveHostRegionInstalled::default()
            });
            let mut counter = 1u64;
            for (callee_name, spec) in &active_plan.h2b_adapters {
                let Some(callee_item) = table.get(callee_name).cloned() else {
                    continue;
                };
                let Some(callee_id) = callee_item.jir.body_item_id() else {
                    return InstalledStrRegion::UniformBytes;
                };
                let mut adapter_name = JsName::new(format!("{}$h2b", callee_name.as_str()));
                while table.contains_key(&adapter_name) || env.defined.contains(&adapter_name) {
                    counter += 1;
                    adapter_name = JsName::new(format!("{}$h2b{}", callee_name.as_str(), counter));
                }
                let adapter_item =
                    crate::plan::native_types::clone_link_item(callee_item, &adapter_name);
                let adapter_body =
                    build_host_to_bytes_adapter_body(callee_name, spec, track_string_capacity);
                table.insert(adapter_name.clone(), adapter_item);
                env.defined.insert(adapter_name.clone());
                env.live.insert(adapter_name.clone());
                env.names.push(adapter_name.clone());
                repr_bodies.insert(adapter_name.clone(), adapter_body);
                installed.added_items.insert(adapter_name.clone());
                installed
                    .host_call_retargets
                    .insert(callee_id, adapter_name);
                installed.abi_excluded_ids.insert(callee_id);
            }
            InstalledStrRegion::HostUtf16Partition(installed)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::item::{ItemKind, ItemMap, Linkage};
    use crate::jir::repr::PreAbi;

    fn dummy_item(name: &str) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        }
    }

    #[test]
    fn install_fat_region_and_bodies_no_undo_noop_when_disabled() {
        let mut table = BTreeMap::new();
        let mut defined = BTreeSet::new();
        let mut live = BTreeSet::new();
        let mut names = Vec::new();
        let mut items = ItemIndex::new();
        let vtables = VtableIndex::new();
        let mut heap = HeapPlan::default();
        let opts = Opts::default();
        let mut env = FatRegionEnv {
            defined: &mut defined,
            live: &mut live,
            names: &mut names,
            items: &mut items,
            vtables: &vtables,
            byte_views: ByteViewPlan::default(),
            heap: &mut heap,
            fat_str: false,
            opts: &opts,
        };
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
        let mut repr_bodies = BTreeMap::new();
        let (installed, opt_ctx) = install_fat_region_and_bodies_no_undo(
            &mut table,
            &mut env,
            &mut funcs,
            &mut repr_bodies,
            &FatStrRegion::Disabled,
        );
        assert!(!installed.is_speculative_region());
        assert!(!installed.has_fat_items());
        assert!(installed.has_non_fat_items());
        assert!(!installed.facade_fat_str());
        assert!(!installed.has_added_items());
        assert!(installed.added_item_ids().is_empty());
        assert!(!opt_ctx.fast_direct_bytes);
    }

    #[test]
    fn installed_str_region_folds_fat_str_and_facade_semantics() {
        let f = JsName::new("app$f".to_owned());
        let g = JsName::new("app$g".to_owned());
        assert_eq!(
            InstalledStrRegion::UniformBytes.str_repr_for(&f, None),
            StrWireRepr::Bytes
        );
        assert!(!InstalledStrRegion::UniformBytes.facade_fat_str());
        assert!(InstalledStrRegion::UniformBytes.has_non_fat_items());
        assert!(!InstalledStrRegion::UniformBytes.has_fat_items());

        assert_eq!(
            InstalledStrRegion::UniformFat.str_repr_for(&f, None),
            StrWireRepr::FatSlice
        );
        assert!(InstalledStrRegion::UniformFat.facade_fat_str());
        assert!(!InstalledStrRegion::UniformFat.has_non_fat_items());
        assert!(InstalledStrRegion::UniformFat.has_fat_items());

        let part = InstalledStrRegion::PartitionedFat(Box::new(ActiveFatRegion {
            fat_items: BTreeSet::from([f.clone()]),
            ..ActiveFatRegion::default()
        }));
        assert_eq!(part.str_repr_for(&f, None), StrWireRepr::FatSlice);
        assert_eq!(part.str_repr_for(&g, None), StrWireRepr::Bytes);
        assert!(!part.facade_fat_str());
        assert!(part.has_non_fat_items());
        assert!(part.has_fat_items());
        assert!(part.is_speculative_region());
    }

    #[test]
    fn table_txn_auto_restores_on_drop_and_persists_on_commit() {
        let name = JsName::new("item$h1".to_owned());
        let mut item = dummy_item(name.as_str());
        let orig_summary =
            crate::jir::summary::ItemSummary::synthetic_available(name.clone(), None);
        let mut edited_summary = orig_summary.clone();
        edited_summary.key.link_name = JsName::new("mutated".to_owned());
        item.jir = crate::item::LinkJir::from_decoded(
            orig_summary,
            Body::Static(mires_object::jir::semantic::StaticBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                ty: mires_object::jir::TypeId(1),
                mutable: false,
                init: mires_object::jir::semantic::ConstTree::Unit,
            }),
            crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
            Arc::new(crate::jir::Interns::new()),
        );
        let mutated_body = Body::Static(mires_object::jir::semantic::StaticBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            ty: mires_object::jir::TypeId(1),
            mutable: true,
            init: mires_object::jir::semantic::ConstTree::Unit,
        });
        let mut table = BTreeMap::from([(name.clone(), item)]);

        {
            let mut txn = TableTxn::new(&mut table);
            txn.replace_summary(&name, edited_summary.clone());
            txn.replace_body(&name, mutated_body.clone());
            assert_eq!(
                txn.table()[&name]
                    .jir
                    .summary()
                    .map(|s| s.key.link_name.as_str()),
                Some("mutated")
            );
            assert!(matches!(
                txn.table()[&name].jir.body(),
                Some(Body::Static(s)) if s.mutable
            ));
            // Drop without commit -> auto-restores!
        }
        assert_eq!(
            table[&name].jir.summary().map(|s| s.key.link_name.as_str()),
            Some("item$h1")
        );
        assert!(matches!(
            table[&name].jir.body(),
            Some(Body::Static(s)) if !s.mutable
        ));

        let mut txn = TableTxn::new(&mut table);
        txn.replace_summary(&name, edited_summary);
        txn.replace_body(&name, mutated_body);
        let _ = txn.commit();
        assert_eq!(
            table[&name].jir.summary().map(|s| s.key.link_name.as_str()),
            Some("mutated")
        );
        assert!(matches!(
            table[&name].jir.body(),
            Some(Body::Static(s)) if s.mutable
        ));
    }

    #[test]
    fn link_world_keeps_table_defined_live_in_lockstep() {
        let orig = JsName::new("orig".to_owned());
        let synth = JsName::new("synth".to_owned());
        let mut table = BTreeMap::from([(orig.clone(), dummy_item(orig.as_str()))]);
        let reachable = vec![orig];
        let mut world = LinkWorld::from_reachable(&mut table, &reachable);
        assert!(world.register_item(dummy_item(synth.as_str())));
        assert!(world.table().contains_key(&synth));
        assert!(world.defined().contains(&synth));
        assert!(world.live().contains(&synth));
        world.remove_synthetic_item(&synth);
        assert!(!world.table().contains_key(&synth));
        assert!(!world.defined().contains(&synth));
        assert!(!world.live().contains(&synth));
    }

    #[test]
    fn without_repr_bodies_guard_restores_without_bumping_epoch() {
        let keep = JsName::new("keep".to_owned());
        let hidden = JsName::new("hidden".to_owned());
        let mut map: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
        map.insert(
            keep.clone(),
            Err(Decline::Boundary(
                crate::jir::decline::BoundaryDecline::Exported,
            )),
        );
        map.insert(
            hidden.clone(),
            Err(Decline::Boundary(
                crate::jir::decline::BoundaryDecline::Exported,
            )),
        );
        let mut funcs = FuncTable::from_map(map);
        let epoch_before = funcs.epoch();
        let repr_bodies = BTreeMap::from([(
            hidden.clone(),
            NativeBody {
                parameters: Vec::new(),
                statements: Vec::new(),
            },
        )]);
        {
            let guard = WithoutReprBodiesGuard::new(&mut funcs, &repr_bodies);
            assert!(guard.get(&keep).is_some());
            assert!(guard.get(&hidden).is_none());
            assert_eq!(guard.epoch(), epoch_before);
        }
        assert!(funcs.get(&hidden).is_some());
        assert_eq!(funcs.epoch(), epoch_before);
    }

    #[test]
    fn b1_step_disposition_matrix_covers_all_steps_without_drift() {
        for step in B1Step::ALL {
            let mono = LaneStrategy::MonolithicOpt.disposition(step);
            let thin_b1 = LaneStrategy::ThinLtoWholeProgramB1.disposition(step);
            assert_ne!(
                mono,
                B1Disposition::Skipped,
                "MonolithicOpt must execute every B1Step ({step:?})"
            );
            assert_ne!(
                thin_b1,
                B1Disposition::Skipped,
                "ThinLtoWholeProgramB1 must account for every B1Step ({step:?})"
            );
        }
    }

    #[test]
    fn host_to_bytes_adapter_omits_cap_when_string_capacity_unobserved() {
        let target = JsName::new("bytes_fn".to_owned());
        let spec = HostToBytesAdapter {
            params: vec![
                HostBridgeKind::Pass,
                HostBridgeKind::StrRef,
                HostBridgeKind::OwnedString,
                HostBridgeKind::SharedStringRef,
            ],
            result: HostBridgeKind::OwnedString,
            caller_location: true,
        };
        let render = |body: &NativeBody| -> String {
            body.statements
                .iter()
                .map(jsast::stmt_to_string)
                .collect::<Vec<_>>()
                .join("\n")
        };

        let no_cap = build_host_to_bytes_adapter_body(&target, &spec, false);
        assert_eq!(no_cap.parameters, vec!["$p0", "$p1", "$p2", "$p3", "$loc"]);
        let js_no_cap = render(&no_cap);
        assert!(
            !js_no_cap.contains("cap:"),
            "unobserved capacity $h2b adapter must omit cap writes:\n{js_no_cap}"
        );
        assert!(
            js_no_cap.contains("__rt.bstr_in($p1)")
                && js_no_cap.contains("{ s: __rt.bstr_in($p2.s) }")
                && js_no_cap.contains("{ s: __rt.bstr_in($p3.s) }")
                && js_no_cap.contains("const $hr = bytes_fn(")
                && js_no_cap.contains("return { s: __rt.bstr_out($hr.s) };"),
            "unexpected cap-free $h2b adapter body:\n{js_no_cap}"
        );

        let with_cap = build_host_to_bytes_adapter_body(&target, &spec, true);
        let js_with_cap = render(&with_cap);
        assert!(
            js_with_cap.contains("cap: $hs2.length")
                && js_with_cap.contains("cap: $hs3.length")
                && js_with_cap.contains("cap: $hrs.length"),
            "observed capacity $h2b adapter must preserve cap fields:\n{js_with_cap}"
        );
    }

    #[test]
    fn installed_str_region_digest_is_distinct_and_deterministic() {
        let mk_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: h,
            },
            instantiation: 0,
        };
        let a = JsName::new("app$a".to_owned());
        let b = JsName::new("app$b".to_owned());
        let h2b = JsName::new("app$b$h2b".to_owned());

        let uniform_bytes = InstalledStrRegion::UniformBytes;
        let uniform_fat = InstalledStrRegion::UniformFat;
        let host_whole = InstalledStrRegion::HostUtf16Whole;
        let part_fat_1 = InstalledStrRegion::PartitionedFat(Box::new(ActiveFatRegion {
            fat_items: BTreeSet::from([a.clone()]),
            added_items: BTreeSet::from([b.clone()]),
            added_item_ids: vec![mk_id(2), mk_id(1)],
            fat_call_retargets: BTreeMap::from([(mk_id(1), b.clone())]),
            bstr_call_retargets: BTreeMap::new(),
            fat_vtables: Some(BTreeMap::from([(
                (mires_object::jir::TypeId(10), None),
                "vt$fstr".to_owned(),
            )])),
            abi_excluded_ids: BTreeSet::from([mk_id(1)]),
        }));
        let part_fat_reordered = InstalledStrRegion::PartitionedFat(Box::new(ActiveFatRegion {
            fat_items: BTreeSet::from([a.clone()]),
            added_items: BTreeSet::from([b.clone()]),
            added_item_ids: vec![mk_id(1), mk_id(2)],
            fat_call_retargets: BTreeMap::from([(mk_id(1), b.clone())]),
            bstr_call_retargets: BTreeMap::new(),
            fat_vtables: Some(BTreeMap::from([(
                (mires_object::jir::TypeId(10), None),
                "vt$fstr".to_owned(),
            )])),
            abi_excluded_ids: BTreeSet::from([mk_id(1)]),
        }));
        let part_fat_diff_vt = InstalledStrRegion::PartitionedFat(Box::new(ActiveFatRegion {
            fat_items: BTreeSet::from([a.clone()]),
            added_items: BTreeSet::from([b]),
            added_item_ids: vec![mk_id(1), mk_id(2)],
            fat_call_retargets: BTreeMap::from([(mk_id(1), JsName::new("app$b".to_owned()))]),
            bstr_call_retargets: BTreeMap::new(),
            fat_vtables: None,
            abi_excluded_ids: BTreeSet::from([mk_id(1)]),
        }));
        let host_part_1 =
            InstalledStrRegion::HostUtf16Partition(Box::new(ActiveHostRegionInstalled {
                host_items: BTreeSet::from([a.clone()]),
                added_items: BTreeSet::from([h2b.clone()]),
                host_call_retargets: BTreeMap::from([(mk_id(3), h2b)]),
                abi_excluded_ids: BTreeSet::from([mk_id(3)]),
            }));
        let host_part_2 =
            InstalledStrRegion::HostUtf16Partition(Box::new(ActiveHostRegionInstalled {
                host_items: BTreeSet::from([a]),
                added_items: BTreeSet::new(),
                host_call_retargets: BTreeMap::new(),
                abi_excluded_ids: BTreeSet::new(),
            }));

        assert_eq!(
            part_fat_1.digest(),
            part_fat_reordered.digest(),
            "digest must be deterministic across added_item_ids ordering"
        );
        let all_distinct = BTreeSet::from([
            uniform_bytes.digest(),
            uniform_fat.digest(),
            host_whole.digest(),
            part_fat_1.digest(),
            part_fat_diff_vt.digest(),
            host_part_1.digest(),
            host_part_2.digest(),
        ]);
        assert_eq!(
            all_distinct.len(),
            7,
            "every distinct InstalledStrRegion variant and configuration must hash uniquely"
        );
    }
}
