//! Thread known enum variants past a discriminant switch at a merge so escape
//! analysis can scalarize each path. Folding invariant loop parameters afterwards
//! keeps speculative per-field parameters cheap.

mod checked_arith;
pub(crate) mod cleanup;
pub(in crate::opt) mod const_fold;
mod copy_elide;
pub(crate) mod jump_thread;
mod switch_collapse;
#[cfg(test)]
mod tests;

use mires_object::index_vec::{Idx, IndexVec};

use crate::jir::interns::Interns;
use crate::jir::repr::{
    Carrier, CellId, Dominators, Func, FuncMut, OpKind, Proj, RBlockId, RCallee, RTerm, Root,
    ValueId,
};
use crate::jir::semantic::{
    BinaryOp, CastKind, ConstTree, DropGlue, GlobalReference, TypeId, UnaryOp,
};
use crate::jir::types::{AdtKind, EnumTagLayout, TypeDescriptor, TypeKind};
use crate::jir::TypeTable;

use super::cfg::Cfg;
use super::copy_elide::FreshOwnedTypeCache;
use super::witness::ClosedWitness;

const ROUNDS: usize = 4;

#[derive(Clone, Copy, Default)]
pub struct Options<'a> {
    pub no_constant_params: bool,
    pub no_deletions: bool,
    /// Even a discarded result can have effects. Require proof before deleting a call.
    pub pure_call: Option<&'a dyn Fn(&RCallee) -> bool>,
}

/// Positive-polarity internal view of [`Options`], avoiding double negations across `opt::dce`.
#[derive(Clone, Copy)]
struct DcePolicy<'a> {
    fold_constant_params: bool,
    allow_deletions: bool,
    pure_call: Option<&'a dyn Fn(&RCallee) -> bool>,
}

/// Scoped knobs for speculative DCE runs (e.g. inline sizing probes) without changing [`Options`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DceScope {
    pub max_rounds: Option<usize>,
    pub skip_copy_elide: bool,
    pub skip_payload_merge: bool,
}

/// Read-only IR context and pass configuration for [`run_scoped_with_workspace_and_interns`].
#[derive(Clone, Copy)]
pub(crate) struct DceRunEnv<'a> {
    pub(crate) table: &'a TypeTable,
    pub(crate) interns: Option<&'a Interns>,
    pub(crate) options: Options<'a>,
    pub(crate) scope: DceScope,
}

/// Per-subpass change summary returned by [`run_scoped_with`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DceRunOutcome {
    pub changed: bool,
    pub copy_elide_changed: bool,
    pub payload_merge_changed: bool,
}

impl<'a> Options<'a> {
    /// Constructs [`Options`] using positive-polarity flags.
    pub fn with_policy(
        fold_constant_params: bool,
        allow_deletions: bool,
        pure_call: Option<&'a dyn Fn(&RCallee) -> bool>,
    ) -> Self {
        Self {
            no_constant_params: !fold_constant_params,
            no_deletions: !allow_deletions,
            pure_call,
        }
    }

    fn policy(&self) -> DcePolicy<'a> {
        DcePolicy {
            fold_constant_params: !self.no_constant_params,
            allow_deletions: !self.no_deletions,
            pure_call: self.pure_call,
        }
    }
}

/// Classification of how a sub-pass modified the function, used to auto-invalidate [`CfgCache`]
/// whenever CFG edges or blocks changed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[must_use = "pass CfgMutation to CfgCache::record so CFG invalidation cannot be skipped"]
pub(crate) enum CfgMutation {
    Unchanged,
    OpsOnly,
    CfgChanged,
}

impl CfgMutation {
    pub(crate) const fn changed(self) -> bool {
        !matches!(self, Self::Unchanged)
    }

    pub(crate) const fn cfg_if(changed: bool) -> Self {
        if changed {
            Self::CfgChanged
        } else {
            Self::Unchanged
        }
    }
}

/// Lazily computed, CFG-invalidated cache of [`Cfg`] (wrapping [`Dominators`]) shared across
/// passes inside [`run_with`].
///
/// Passes that only inspect or rewrite ops, value types, block parameters, or edge arguments keep
/// the cache warm. Passes that may modify CFG edges or block membership return [`CfgMutation`] and
/// route it through [`CfgCache::record`] so invalidation cannot be forgotten.
pub(crate) struct CfgCache {
    cfg: Option<Cfg>,
}

impl CfgCache {
    pub(crate) fn new() -> Self {
        Self { cfg: None }
    }

    /// Returns the cached [`Cfg`], computing [`Cfg::of`] on first demand.
    pub(super) fn get(&mut self, func: &Func) -> &Cfg {
        self.cfg.get_or_insert_with(|| Cfg::of(func))
    }

    /// Returns the cached [`Dominators`], computing [`Cfg::of`] on first demand.
    pub(super) fn doms(&mut self, func: &Func) -> &Dominators {
        &self.get(func).doms
    }

    /// Returns the cached [`Cfg`] if already populated, without triggering computation.
    pub(super) fn get_cached(&self) -> Option<&Cfg> {
        self.cfg.as_ref()
    }

    /// Applies `mutation`, dropping the cached [`Cfg`] whenever edges or blocks changed, and
    /// returns whether the sub-pass made any change.
    pub(crate) fn record(&mut self, mutation: CfgMutation) -> bool {
        if matches!(mutation, CfgMutation::CfgChanged) {
            self.cfg = None;
        }
        mutation.changed()
    }
}

#[inline]
pub(super) fn peeled_desc(table: &TypeTable, ty: TypeId) -> Option<&TypeDescriptor> {
    let desc = table.get(ty)?;
    if desc.js.peeled == ty {
        Some(desc)
    } else {
        table.get(desc.js.peeled)
    }
}

#[inline]
pub(super) fn ptr_info_fast(table: &TypeTable, ty: TypeId) -> Option<(TypeId, bool, bool)> {
    match peeled_desc(table, ty)?.kind {
        TypeKind::Reference { pointee, mutable } => Some((pointee, mutable, false)),
        TypeKind::RawPointer { pointee, mutable } => Some((pointee, mutable, true)),
        _ => None,
    }
}

#[inline]
pub(super) fn is_direct_non_cloned(table: &TypeTable, ty: TypeId) -> bool {
    match table.get(ty) {
        Some(desc) => !desc.js.is_indirect && !desc.js.needs_clone,
        None => true,
    }
}

#[inline]
pub(super) fn is_rematerializable_const_ty(table: &TypeTable, ty: TypeId) -> bool {
    match table.get(ty) {
        Some(desc) => desc.layout.is_zst() || (!desc.js.is_indirect && !desc.js.needs_clone),
        None => true,
    }
}

#[inline]
pub(super) fn reset_index_vec<I: Idx, T: Copy>(vec: &mut IndexVec<I, T>, len: usize, value: T) {
    vec.clear();
    vec.resize(len, value);
}

/// Reusable scratch buffers shared across all rounds and sub-passes of one [`run_with`] or
/// [`prune_constant_cfg`] invocation to avoid repeated per-round heap allocations.
#[derive(Default)]
struct DceScratch {
    val_uses: IndexVec<ValueId, u32>,
    deletable_def: IndexVec<ValueId, cleanup::DefLoc>,
    val_slots: IndexVec<ValueId, u32>,
    const_pool: Vec<(u128, u8)>,
    val_flags: IndexVec<ValueId, u8>,
    val_remap: IndexVec<ValueId, Option<ValueId>>,
    cell_used: IndexVec<CellId, u32>,
    cell_observed: IndexVec<CellId, u32>,
    cell_store_head: IndexVec<CellId, u32>,
    cell_alloc_head: IndexVec<CellId, u32>,
    cell_store_nodes: Vec<(RBlockId, u32, u32)>,
    cell_alloc_nodes: Vec<(RBlockId, u32, u32)>,
    dead_block_offsets: IndexVec<RBlockId, usize>,
    dead_mask: Vec<bool>,
    block_has_dead: IndexVec<RBlockId, bool>,
    dead_queue: Vec<(RBlockId, usize)>,
    initial_dead: Vec<(RBlockId, usize)>,
    prop_ops: Vec<(RBlockId, usize)>,
    deferred_bin: Vec<(RBlockId, usize)>,
    switch_blocks: Vec<RBlockId>,
    work_vals: Vec<ValueId>,
    block_slots: IndexVec<RBlockId, u32>,
    param_blocks: Vec<RBlockId>,
    const_def_loc: IndexVec<ValueId, cleanup::DefLoc>,
    edge_head: Vec<u32>,
    edge_next: Vec<u32>,
}

/// Reusable scratch buffers for `opt::inline::eligibility::fold_pure_aggregate_fields_inner`,
/// stored inside [`DceWorkspace`] so inline candidate cleanups avoid per-probe map allocations.
#[derive(Default)]
pub(crate) struct AggFoldScratch {
    pub(crate) cand_aggs: Vec<(ValueId, RBlockId, usize, TypeId)>,
    pub(crate) agg_slot: IndexVec<ValueId, u32>,
    pub(crate) agg_locs: Vec<(ValueId, RBlockId, usize)>,
    pub(crate) agg_flags: Vec<u8>,
    pub(crate) seen_mask: Vec<u64>,
    pub(crate) field_matches: Vec<(ValueId, ValueId, u32)>,
    pub(crate) subst: IndexVec<ValueId, u32>,
    pub(crate) dead_vals: IndexVec<ValueId, u8>,
}

/// Caller-owned reusable workspace for [`run_with_workspace`], retaining heap buffer capacities
/// across repeated DCE runs (e.g. sequential or per-worker inliner candidate cleanups) without
/// ambient thread-local state.
pub(crate) struct DceWorkspace {
    round: RoundCache,
    scratch: DceScratch,
    agg_fold: AggFoldScratch,
}

impl Default for DceWorkspace {
    fn default() -> Self {
        Self {
            round: RoundCache::new(),
            scratch: DceScratch::default(),
            agg_fold: AggFoldScratch::default(),
        }
    }
}

impl DceWorkspace {
    #[inline]
    pub(crate) fn agg_fold_scratch(&mut self) -> &mut AggFoldScratch {
        &mut self.agg_fold
    }
}

#[inline]
fn small_ty_contains<const N: usize>(buf: &[TypeId; N], len: usize, ty: TypeId) -> bool {
    let mut i = 0;
    while i < len {
        if buf[i] == ty {
            return true;
        }
        i += 1;
    }
    false
}

#[inline]
fn small_ty_insert<const N: usize>(buf: &mut [TypeId; N], len: &mut usize, ty: TypeId) {
    if *len < N {
        buf[*len] = ty;
        *len += 1;
    }
}

/// Compact single-pass bitflag summary of op and terminator kinds present in a [`Func`], used to
/// skip inapplicable sub-passes in [`run_with`] and [`prune_constant_cfg`] without rescanning IR.
#[derive(Clone, Copy, Default)]
pub(super) struct OpPresence(u32);

impl OpPresence {
    const DEREF: u32 = 1 << 0;
    const CONST_COMPOUND: u32 = 1 << 1;
    const DISCR: u32 = 1 << 2;
    const BITAND: u32 = 1 << 3;
    const BINARY: u32 = 1 << 4;
    const UNSIGNED_ADD_OVF: u32 = 1 << 5;
    const SIGNED_ADD_OVF: u32 = 1 << 6;
    const ASSERT: u32 = 1 << 7;
    const SWITCH: u32 = 1 << 8;
    const NON_ENTRY_PARAMS: u32 = 1 << 9;
    const COPY: u32 = 1 << 10;
    const PTR_ROUNDTRIP_SEED: u32 = 1 << 11;
    const PTR_ROUNDTRIP_CONSUMER: u32 = 1 << 12;
    const AGGREGATE: u32 = 1 << 13;
    const VARIANT_FIELD: u32 = 1 << 14;
    const CELL_LOAD: u32 = 1 << 15;
    const CELL_STORE: u32 = 1 << 16;
    const MULTI_PTR_METADATA: u32 = 1 << 17;
    const ENUM_CTOR: u32 = 1 << 18;
    const SCALAR_CONST: u32 = 1 << 19;
    const TYPE_ID_CONST: u32 = 1 << 20;
    const PLAIN_OPS: u32 = 1 << 21;
    const EMPTY_PATH_VIEW: u32 = 1 << 22;
    const PTR_METADATA: u32 = 1 << 23;
    const PTR_COERCION: u32 = 1 << 24;
    const INTRINSIC: u32 = 1 << 25;
    const BYTE_SLICE_STR_CAST: u32 = 1 << 26;
    const HOST_CALL: u32 = 1 << 27;
    const NATIVE_MAP: u32 = 1 << 28;
    const MULTI_SWITCH: u32 = 1 << 29;
    const MULTI_DISCR: u32 = 1 << 30;

    #[inline]
    pub(super) const fn has(self, flag: u32) -> bool {
        (self.0 & flag) != 0
    }

    pub(super) fn of(func: &Func, table: &TypeTable) -> Self {
        let mut bits = 0u32;
        let mut ptr_meta_count = 0u8;
        let mut switch_count = 0u8;
        let mut discr_count = 0u8;
        let mut non_clone_tys = [TypeId(0); 8];
        let mut non_clone_len = 0usize;
        let mut non_ptr_tys = [TypeId(0); 8];
        let mut non_ptr_len = 0usize;
        for (block_id, block) in func.blocks.iter_enumerated() {
            if block_id.0 != 0 && !block.params.is_empty() {
                bits |= Self::NON_ENTRY_PARAMS;
            }
            if matches!(block.term, RTerm::Switch { .. }) {
                bits |= Self::SWITCH;
                if switch_count < 2 {
                    switch_count += 1;
                    if switch_count == 2 {
                        bits |= Self::MULTI_SWITCH;
                    }
                }
            }
            if !block.plain_ops.is_empty() {
                bits |= Self::PLAIN_OPS;
            }
            for op in &block.plain_ops {
                match &op.kind {
                    OpKind::Deref(_) => {
                        bits |= Self::DEREF;
                        if op.result.is_some() {
                            bits |= Self::PTR_ROUNDTRIP_CONSUMER;
                        }
                    }
                    OpKind::StoreThrough { .. } => {
                        bits |= Self::PTR_ROUNDTRIP_CONSUMER;
                    }
                    OpKind::Const(ConstTree::Scalar { .. }) => {
                        if op.result.is_some() {
                            bits |= Self::SCALAR_CONST;
                        }
                    }
                    OpKind::Const(
                        ConstTree::Reference(_) | ConstTree::ConstSlot { .. } | ConstTree::Slice(_),
                    ) => bits |= Self::CONST_COMPOUND,
                    OpKind::Const(
                        tree @ (ConstTree::Aggregate(fields) | ConstTree::Variant { fields, .. }),
                    ) => {
                        bits |= Self::CONST_COMPOUND | Self::ENUM_CTOR;
                        if (bits & Self::TYPE_ID_CONST) == 0
                            && op.result.is_some()
                            && (fields.len() == 1 || fields.len() == 4)
                            && crate::opt::type_id_fold::extract_const_type_id(tree).is_some()
                        {
                            bits |= Self::TYPE_ID_CONST;
                        }
                    }
                    OpKind::Const(ConstTree::Global {
                        target: GlobalReference::Type(_),
                        ..
                    }) => {
                        if op.result.is_some() {
                            bits |= Self::TYPE_ID_CONST;
                        }
                    }
                    OpKind::Discriminant(_) => {
                        bits |= Self::DISCR;
                        if op.result.is_some() && discr_count < 2 {
                            discr_count += 1;
                            if discr_count == 2 {
                                bits |= Self::MULTI_DISCR;
                            }
                        }
                    }
                    OpKind::Binary { op: bin_op, ty, .. } => {
                        bits |= Self::BINARY;
                        match bin_op {
                            BinaryOp::BitAnd => bits |= Self::BITAND,
                            BinaryOp::AddWithOverflow
                                if (bits & (Self::UNSIGNED_ADD_OVF | Self::SIGNED_ADD_OVF))
                                    != (Self::UNSIGNED_ADD_OVF | Self::SIGNED_ADD_OVF) =>
                            {
                                match table.int_info(*ty) {
                                    Some((false, _)) => bits |= Self::UNSIGNED_ADD_OVF,
                                    Some((true, width)) if width >= 2 => {
                                        bits |= Self::SIGNED_ADD_OVF;
                                    }
                                    _ => {}
                                }
                            }
                            _ => {}
                        }
                    }
                    OpKind::Assert { .. } => bits |= Self::ASSERT,
                    OpKind::Copy(src) if (bits & Self::COPY) == 0 => {
                        if let Some(res) = op.result {
                            let def = func.values[res];
                            let src_def = func.values[*src];
                            if def.carrier == Carrier::Baseline
                                && src_def.carrier == Carrier::Baseline
                                && def.ty == src_def.ty
                                && !small_ty_contains(&non_clone_tys, non_clone_len, def.ty)
                            {
                                if table.needs_clone(def.ty) {
                                    bits |= Self::COPY;
                                } else {
                                    small_ty_insert(&mut non_clone_tys, &mut non_clone_len, def.ty);
                                }
                            }
                        }
                    }
                    OpKind::Cast {
                        kind:
                            kind
                            @ (CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerCoercion),
                        v: src,
                        from,
                        to,
                    } if op.result.is_some() => {
                        let is_coercion = matches!(kind, CastKind::PointerCoercion);
                        if is_coercion {
                            bits |= Self::PTR_COERCION;
                        }
                        let need_str_cast = !is_coercion && (bits & Self::BYTE_SLICE_STR_CAST) == 0;
                        let need_seed = (bits & Self::PTR_ROUNDTRIP_SEED) == 0;
                        let need_cons = (bits & Self::PTR_ROUNDTRIP_CONSUMER) == 0;
                        if (need_str_cast || need_seed || need_cons)
                            && !small_ty_contains(&non_ptr_tys, non_ptr_len, *to)
                        {
                            if let Some((to_pt, to_mut, to_raw)) = ptr_info_fast(table, *to) {
                                if !to_raw {
                                    bits |= Self::PTR_ROUNDTRIP_CONSUMER;
                                    if need_str_cast
                                        && !to_mut
                                        && matches!(
                                            peeled_desc(table, to_pt).map(|d| &d.kind),
                                            Some(TypeKind::Str)
                                        )
                                        && const_fold::is_imm_byte_slice_ref(table, *from)
                                    {
                                        bits |= Self::BYTE_SLICE_STR_CAST;
                                    }
                                } else if need_seed {
                                    let res = op.result.expect("checked Some above");
                                    let res_def = func.values[res];
                                    let src_def = func.values[*src];
                                    if res_def.carrier == Carrier::Baseline
                                        && src_def.carrier == Carrier::Baseline
                                        && src_def.ty == *from
                                        && res_def.ty == *to
                                    {
                                        if let Some((from_pt, _, false)) =
                                            ptr_info_fast(table, *from)
                                        {
                                            if table.peeled(from_pt) == table.peeled(to_pt)
                                                && copy_elide::is_thin_indirect_pointee(
                                                    table, from_pt,
                                                )
                                            {
                                                bits |= Self::PTR_ROUNDTRIP_SEED;
                                            }
                                        }
                                    }
                                }
                            } else {
                                small_ty_insert(&mut non_ptr_tys, &mut non_ptr_len, *to);
                            }
                        }
                    }
                    OpKind::RawView { root, path, .. } => {
                        if path.is_empty() {
                            bits |= Self::EMPTY_PATH_VIEW;
                        } else if matches!(root, Root::Value(_))
                            && op.result.is_some()
                            && (bits & Self::PTR_ROUNDTRIP_SEED) == 0
                            && copy_elide::is_thin_indirect_ref_to_raw_op(func, table, op)
                        {
                            bits |= Self::PTR_ROUNDTRIP_SEED;
                        }
                    }
                    OpKind::BorrowView { root, path, .. } => {
                        if path.is_empty() {
                            bits |= Self::EMPTY_PATH_VIEW;
                        } else if matches!(root, Root::Value(_))
                            && op.result.is_some()
                            && matches!(path.as_slice(), [Proj::Deref])
                        {
                            bits |= Self::PTR_ROUNDTRIP_CONSUMER;
                        }
                    }
                    OpKind::Aggregate { active_field, .. } => {
                        bits |= Self::ENUM_CTOR;
                        if active_field.is_none() {
                            bits |= Self::AGGREGATE;
                        }
                    }
                    OpKind::Intrinsic { .. } => {
                        bits |= Self::INTRINSIC;
                    }
                    OpKind::Call { semantic, .. } if semantic.host_payload().is_some() => {
                        bits |= Self::HOST_CALL;
                    }
                    OpKind::Field {
                        variant: Some(_), ..
                    } => bits |= Self::VARIANT_FIELD,
                    OpKind::CellLoad(_) => bits |= Self::CELL_LOAD,
                    OpKind::CellStore { .. } => bits |= Self::CELL_STORE,
                    OpKind::NativeMap(_) => bits |= Self::NATIVE_MAP,
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        ..
                    } if op.result.is_some() => {
                        bits |= Self::PTR_METADATA;
                        if ptr_meta_count < 2 {
                            ptr_meta_count += 1;
                            if ptr_meta_count == 2 {
                                bits |= Self::MULTI_PTR_METADATA;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // Only check whether scalar constants construct enum values when the function actually
        // reads a discriminant and has no `Aggregate`/`Const(Aggregate|Variant)` enum constructors,
        // avoiding `TypeTable` lookups on integer/bool constants in the 99% case.
        if (bits & Self::DISCR) != 0
            && (bits & Self::ENUM_CTOR) == 0
            && (bits & Self::SCALAR_CONST) != 0
            && func_has_scalar_enum_ctor(func, table)
        {
            bits |= Self::ENUM_CTOR;
        }
        Self(bits)
    }
}

fn func_has_scalar_enum_ctor(func: &Func, table: &TypeTable) -> bool {
    let mut non_enum_tys = [TypeId(0); 8];
    let mut non_enum_len = 0usize;
    for block in &func.blocks {
        for op in &block.plain_ops {
            if matches!(op.kind, OpKind::Const(ConstTree::Scalar { .. })) {
                if let Some(res) = op.result {
                    let def = func.values[res];
                    if def.carrier == Carrier::Baseline
                        && !small_ty_contains(&non_enum_tys, non_enum_len, def.ty)
                    {
                        if matches!(
                            peeled_desc(table, def.ty).map(|d| &d.kind),
                            Some(TypeKind::Adt {
                                kind: AdtKind::Enum { .. },
                                ..
                            })
                        ) {
                            return true;
                        }
                        small_ty_insert(&mut non_enum_tys, &mut non_enum_len, def.ty);
                    }
                }
            }
        }
    }
    false
}

/// Compact dense map of unpinned values built as a statically known enum variant `(TypeId, variant)`.
pub(super) struct BuiltUnpinned {
    by_val: IndexVec<ValueId, u32>,
    entries: Vec<(TypeId, u32)>,
}

impl BuiltUnpinned {
    fn new() -> Self {
        Self {
            by_val: IndexVec::new(),
            entries: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub(super) fn get(&self, v: ValueId) -> Option<(TypeId, u32)> {
        let idx = *self.by_val.get(v)?;
        if idx == u32::MAX {
            None
        } else {
            Some(self.entries[idx as usize])
        }
    }

    #[inline]
    pub(super) fn contains(&self, v: ValueId) -> bool {
        self.by_val.get(v).is_some_and(|&idx| idx != u32::MAX)
    }
}

/// Lazily computed per-round facts (`OpPresence`, `pinned_values`, `built_unpinned`) shared across
/// DCE sub-passes, retaining backing buffers across invalidations and keeping `OpPresence`
/// monotonically warm within a round.
pub(super) struct RoundCache {
    presence: Option<OpPresence>,
    pinned_valid: bool,
    pinned: IndexVec<ValueId, bool>,
    built_valid: bool,
    built: BuiltUnpinned,
}

impl RoundCache {
    pub(super) fn new() -> Self {
        Self {
            presence: None,
            pinned_valid: false,
            pinned: IndexVec::new(),
            built_valid: false,
            built: BuiltUnpinned::new(),
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.presence = None;
        self.pinned_valid = false;
        self.built_valid = false;
    }

    /// Records a sub-pass mutation while keeping [`OpPresence`] warm as a sound upper bound by
    /// ORing in `added_bits` (every op/term kind the sub-pass may introduce).
    #[inline]
    pub(super) fn record_ops(&mut self, changed: bool, added_bits: u32) -> bool {
        if changed {
            if let Some(p) = &mut self.presence {
                p.0 |= added_bits;
            }
            self.pinned_valid = false;
            self.built_valid = false;
        }
        changed
    }

    #[inline]
    pub(super) fn invalidate_presence(&mut self) {
        self.presence = None;
    }

    #[inline]
    pub(super) fn presence(&mut self, func: &Func, table: &TypeTable) -> OpPresence {
        *self
            .presence
            .get_or_insert_with(|| OpPresence::of(func, table))
    }

    pub(super) fn pinned(&mut self, func: &Func) -> &IndexVec<ValueId, bool> {
        if !self.pinned_valid {
            fill_pinned_values(func, &mut self.pinned);
            self.pinned_valid = true;
        }
        &self.pinned
    }

    #[inline]
    pub(super) fn is_built_valid(&self) -> bool {
        self.built_valid
    }

    pub(super) fn built(&mut self, func: &Func, table: &TypeTable) -> &BuiltUnpinned {
        if !self.built_valid && !self.presence(func, table).has(OpPresence::ENUM_CTOR) {
            self.built.entries.clear();
            self.built.by_val.clear();
            self.built_valid = true;
            return &self.built;
        }
        let (_, built) = self.pinned_and_built(func, table);
        built
    }

    pub(super) fn pinned_and_built(
        &mut self,
        func: &Func,
        table: &TypeTable,
    ) -> (&IndexVec<ValueId, bool>, &BuiltUnpinned) {
        if !self.pinned_valid && !self.built_valid {
            compute_pinned_and_built(func, table, &mut self.pinned, &mut self.built);
            self.pinned_valid = true;
            self.built_valid = true;
        } else {
            if !self.pinned_valid {
                fill_pinned_values(func, &mut self.pinned);
                self.pinned_valid = true;
            }
            if !self.built_valid {
                fill_built_unpinned_from(func, table, &self.pinned, &mut self.built);
                self.built_valid = true;
            }
        }
        (&self.pinned, &self.built)
    }
}

/// Always-on constant-CFG simplification used after compile-time `TypeId` folding so dead
/// type-specialized branches (`if TypeId::of::<A>() == TypeId::of::<B>()`) are pruned before
/// lowering and reachability in both `dev` and `release`.
pub(crate) fn prune_constant_cfg(func: &mut Func, table: &TypeTable) -> bool {
    let (changed, _) = FuncMut::track(func, |fm| prune_constant_cfg_tracked(fm, table));
    changed
}

fn prune_constant_cfg_tracked(func: &mut FuncMut<'_>, table: &TypeTable) -> bool {
    let mut changed = false;
    let mut cfg = CfgCache::new();
    let mut cache = RoundCache::new();
    let mut scratch = DceScratch::default();
    let mut witnesses = Vec::new();
    let mut check_unreachable = func.blocks.len() > 1;
    for round_idx in 0..ROUNDS {
        let mut round = false;
        let mut cfg_mutated = false;
        let p = cache.presence(func, table);
        if p.has(OpPresence::PTR_METADATA) && p.has(OpPresence::PTR_COERCION) {
            round |= cache.record_ops(
                const_fold::fold_array_unsize_ptr_metadata(func, table),
                OpPresence::SCALAR_CONST,
            );
        }
        let p = cache.presence(func, table);
        if p.has(OpPresence::BINARY) && p.has(OpPresence::SCALAR_CONST | OpPresence::TYPE_ID_CONST)
        {
            round |= cache.record_ops(
                const_fold::fold_constant_comparisons_with(
                    func,
                    table,
                    &mut witnesses,
                    p.has(OpPresence::TYPE_ID_CONST),
                    &mut scratch,
                ),
                OpPresence::SCALAR_CONST,
            );
        }
        if cache.presence(func, table).has(OpPresence::SWITCH) {
            let folded = const_fold::fold_constant_switches(
                func,
                table,
                &mut witnesses,
                &mut cache,
                &mut scratch,
            );
            if matches!(folded, CfgMutation::CfgChanged) {
                cfg_mutated = true;
            }
            round |= cache.record_ops(cfg.record(folded), 0);
        }
        if check_unreachable || cfg_mutated {
            let pruned = cfg.record(jump_thread::remove_unreachable_blocks_tracked(func, &cfg));
            round |= cache.record_ops(pruned, 0);
            check_unreachable = false;
        }
        if cache
            .presence(func, table)
            .has(OpPresence::NON_ENTRY_PARAMS)
        {
            let tp = cleanup::remove_trivial_params(func, table, true, &mut cfg, &mut scratch);
            let added = if tp.inserted_const {
                OpPresence::SCALAR_CONST
                    | OpPresence::CONST_COMPOUND
                    | OpPresence::ENUM_CTOR
                    | OpPresence::TYPE_ID_CONST
                    | OpPresence::PLAIN_OPS
            } else {
                0
            };
            round |= cache.record_ops(tp.changed, added);
        }
        changed |= round;
        if !round {
            break;
        }
        if round_idx + 1 < ROUNDS {
            cache.invalidate_presence();
        }
    }
    cleanup::compact_values_with_scratch(func, &mut scratch);
    changed
}

pub(crate) use switch_collapse::func_has_switch_and_atomic_intrinsic;

/// Pre-inline single-threaded atomic `Ordering` switch canonicalization and collapse.
///
/// Runs only on functions containing both an `RTerm::Switch` and an `atomic_*` intrinsic, folding
/// nested `Ordering` switches (such as `core::sync::atomic::atomic_compare_exchange_weak`) down
/// to a single fast arm plus any invalid-ordering panic guards BEFORE `opt::inline` measures and
/// inlines them.
pub(crate) fn pre_inline_collapse_atomic_switches(
    func: &mut Func,
    table: &TypeTable,
    interns: &Interns,
    witnesses: &mut Vec<ClosedWitness>,
) -> bool {
    let (changed, _) = FuncMut::track(func, |fm| {
        if !switch_collapse::func_has_switch_and_atomic_intrinsic(fm, interns) {
            return false;
        }
        let mut changed = switch_collapse::canonicalize_atomic_intrinsics(fm, interns);
        let mut cfg = CfgCache::new();
        let mut scratch = DceScratch::default();
        for _ in 0..6 {
            let mut round = false;
            let collapsed_enum =
                const_fold::collapse_exhaustive_enum_switches(fm, table, &mut scratch);
            round |= cfg.record(collapsed_enum);
            let collapsed_ident = switch_collapse::collapse_identical_switches(
                fm,
                table,
                Some(interns),
                true,
                &mut cfg,
                &mut scratch,
            );
            round |= cfg.record(collapsed_ident);
            if round {
                let _ = cfg.record(jump_thread::remove_unreachable_blocks_tracked(fm, &cfg));
                changed = true;
            } else {
                break;
            }
        }
        if changed {
            let _ = run_tracked_with_interns(fm, table, interns, &Options::default(), witnesses);
        }
        changed
    });
    changed
}

/// [`run_with`] under default options, discarding witnesses: the tests' spelling.
#[cfg(test)]
pub(crate) fn run(func: &mut Func, table: &TypeTable) -> bool {
    run_with(func, table, &Options::default(), &mut Vec::new())
}

/// Eliminates no-op `Intrinsic("forget")` ops and dead pure pointer/metadata intrinsics
/// (`offset`, `arith_offset`, `slice_get_unchecked`, `ptr_metadata`) in `plain_ops` so dead
/// wrapper structs (such as `core::array::from_fn`'s drop guard) and folded constant-array
/// pointer chains are swept by `remove_dead_ops` in the same DCE round.
fn sweep_pure_intrinsics(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: &Interns,
    scratch: &mut DceScratch,
) -> bool {
    let mut has_dead_check = false;
    let mut forget_drops: Vec<(RBlockId, Vec<usize>)> = Vec::new();
    let mut forget_units: Vec<(RBlockId, usize)> = Vec::new();
    for (bb, block) in func.blocks.iter_enumerated() {
        let mut drop_indices: Vec<usize> = Vec::new();
        for (idx, op) in block.plain_ops.iter().enumerate() {
            let OpKind::Intrinsic { name, .. } = &op.kind else {
                continue;
            };
            match interns.str(*name) {
                Some("forget") => match op.result {
                    None => {
                        drop_indices.push(idx);
                    }
                    Some(res) => {
                        let res_def = func.values[res];
                        if res_def.carrier == Carrier::Baseline && table.is_zst(res_def.ty) {
                            forget_units.push((bb, idx));
                        }
                    }
                },
                Some(
                    "offset"
                    | "arith_offset"
                    | "slice_get_unchecked"
                    | "ptr_metadata"
                    | "caller_location",
                ) => {
                    has_dead_check = true;
                }
                _ => {}
            }
        }
        if !drop_indices.is_empty() {
            forget_drops.push((bb, drop_indices));
        }
    }
    let mut changed = !forget_units.is_empty() || !forget_drops.is_empty();
    for (bb, idx) in forget_units {
        func.plain_ops_mut(bb)[idx].kind = OpKind::Const(ConstTree::Unit);
    }
    for (bb, drop_indices) in forget_drops {
        let plain_ops = func.plain_ops_mut(bb);
        for idx in drop_indices.into_iter().rev() {
            plain_ops.remove(idx);
        }
    }
    if !has_dead_check {
        return changed;
    }

    reset_index_vec(&mut scratch.val_flags, func.values.len(), 0);
    let used = &mut scratch.val_flags;
    for block in &func.blocks {
        for op in block.all_ops() {
            op.kind.for_each_use(|v| {
                if let Some(slot) = used.get_mut(v) {
                    *slot = 1;
                }
            });
        }
        block.term.for_each_use(|v| {
            if let Some(slot) = used.get_mut(v) {
                *slot = 1;
            }
        });
    }
    let dead_blocks: Vec<RBlockId> = func
        .blocks
        .iter_enumerated()
        .filter_map(|(bb, block)| {
            let has_dead = block.plain_ops.iter().any(|op| {
                let OpKind::Intrinsic { name, .. } = &op.kind else {
                    return false;
                };
                matches!(
                    interns.str(*name),
                    Some(
                        "offset"
                            | "arith_offset"
                            | "slice_get_unchecked"
                            | "ptr_metadata"
                            | "caller_location"
                    )
                ) && !op
                    .result
                    .is_some_and(|r| used.get(r).copied().unwrap_or(1) != 0)
            });
            has_dead.then_some(bb)
        })
        .collect();
    for bb in dead_blocks {
        let plain_ops = func.plain_ops_mut(bb);
        let before = plain_ops.len();
        plain_ops.retain(|op| {
            let OpKind::Intrinsic { name, .. } = &op.kind else {
                return true;
            };
            if !matches!(
                interns.str(*name),
                Some(
                    "offset"
                        | "arith_offset"
                        | "slice_get_unchecked"
                        | "ptr_metadata"
                        | "caller_location"
                )
            ) {
                return true;
            }
            op.result
                .is_some_and(|r| used.get(r).copied().unwrap_or(1) != 0)
        });
        changed |= plain_ops.len() != before;
    }
    changed
}

/// Runs `ast-dce` with pass options and a witness log for the rewrites that carry one.
pub fn run_with(
    func: &mut Func,
    table: &TypeTable,
    options: &Options<'_>,
    witnesses: &mut Vec<ClosedWitness>,
) -> bool {
    let mut workspace = DceWorkspace::default();
    run_with_workspace(func, table, options, witnesses, &mut workspace)
}

/// Runs `ast-dce` with [`Interns`] access enabled for intrinsic-aware promoted constant folding
/// (`volatile_load`/`read_via_copy`/`offset`/`slice_get_unchecked`) and no-op `forget` sweeping.
pub fn run_with_interns(
    func: &mut Func,
    table: &TypeTable,
    interns: &Interns,
    options: &Options<'_>,
    witnesses: &mut Vec<ClosedWitness>,
) -> bool {
    let (changed, _) = FuncMut::track(func, |fm| {
        run_tracked_with_interns(fm, table, interns, options, witnesses)
    });
    changed
}

/// Dirty-tracking [`FuncMut`] entry point for `ast-dce` with [`Interns`] access enabled.
pub(crate) fn run_tracked_with_interns(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: &Interns,
    options: &Options<'_>,
    witnesses: &mut Vec<ClosedWitness>,
) -> bool {
    let mut workspace = DceWorkspace::default();
    let mut fresh_cache = FreshOwnedTypeCache::default();
    run_scoped_with_workspace_and_interns_tracked(
        func,
        DceRunEnv {
            table,
            interns: Some(interns),
            options: *options,
            scope: DceScope::default(),
        },
        &mut fresh_cache,
        witnesses,
        &mut workspace,
    )
    .changed
}

/// Runs `ast-dce` reusing heap buffers from `workspace` across invocations.
pub(crate) fn run_with_workspace(
    func: &mut Func,
    table: &TypeTable,
    options: &Options<'_>,
    witnesses: &mut Vec<ClosedWitness>,
    workspace: &mut DceWorkspace,
) -> bool {
    let mut fresh_cache = FreshOwnedTypeCache::default();
    run_scoped_with_workspace_and_interns(
        func,
        DceRunEnv {
            table,
            interns: None,
            options: *options,
            scope: DceScope::default(),
        },
        &mut fresh_cache,
        witnesses,
        workspace,
    )
    .changed
}

/// Runs `ast-dce` with scoped round/sub-pass bounds and a caller-reusable [`FreshOwnedTypeCache`]
/// tied to `table`.
#[cfg(test)]
pub(crate) fn run_scoped_with(
    func: &mut Func,
    table: &TypeTable,
    options: &Options<'_>,
    scope: DceScope,
    fresh_cache: &mut FreshOwnedTypeCache,
    witnesses: &mut Vec<ClosedWitness>,
) -> DceRunOutcome {
    let mut workspace = DceWorkspace::default();
    run_scoped_with_workspace_and_interns(
        func,
        DceRunEnv {
            table,
            interns: None,
            options: *options,
            scope,
        },
        fresh_cache,
        witnesses,
        &mut workspace,
    )
}

/// Runs `ast-dce` with scoped round/sub-pass bounds, a caller-reusable [`FreshOwnedTypeCache`]
/// tied to `table`, and reusable heap buffers from `workspace`.
pub(crate) fn run_scoped_with_workspace(
    func: &mut Func,
    table: &TypeTable,
    options: &Options<'_>,
    scope: DceScope,
    fresh_cache: &mut FreshOwnedTypeCache,
    witnesses: &mut Vec<ClosedWitness>,
    workspace: &mut DceWorkspace,
) -> DceRunOutcome {
    run_scoped_with_workspace_and_interns(
        func,
        DceRunEnv {
            table,
            interns: None,
            options: *options,
            scope,
        },
        fresh_cache,
        witnesses,
        workspace,
    )
}

fn run_pre_comparison_folds(
    func: &mut FuncMut<'_>,
    ctx: &mut DceRoundCtx<'_>,
    prev_only_dead_ops: bool,
    df: cleanup::DeadOpsFlags,
) -> bool {
    use cleanup::DeadOpsFlags as Df;

    let table = ctx.table;
    let interns = ctx.interns;
    let pure_call = ctx.policy.pure_call;
    let cfg = &mut *ctx.cfg;
    let cache = &mut *ctx.cache;
    let scratch = &mut *ctx.scratch;

    let mut round = false;
    let p = cache.presence(func, table);
    if p.has(OpPresence::NATIVE_MAP)
        && p.has(OpPresence::SWITCH)
        && func.blocks.len() > 1
        && (!prev_only_dead_ops || df.has(Df::DELETED_CALL_OR_VIEW | Df::DELETED_CELL_OP))
    {
        round |= cache.record_ops(
            const_fold::fold_dominating_absent_map_inserts(func, table, pure_call, cfg),
            OpPresence::AGGREGATE | OpPresence::ENUM_CTOR | OpPresence::PLAIN_OPS,
        );
    }
    let p = cache.presence(func, table);
    if p.has(OpPresence::CONST_COMPOUND)
        && (p.has(OpPresence::DEREF) || (interns.is_some() && p.has(OpPresence::INTRINSIC)))
        && (!prev_only_dead_ops || round || df.has(Df::DELETED_CALL_OR_VIEW))
    {
        round |= cache.record_ops(
            const_fold::fold_const_ref_derefs(func, table, interns),
            OpPresence::SCALAR_CONST
                | OpPresence::CONST_COMPOUND
                | OpPresence::ENUM_CTOR
                | OpPresence::TYPE_ID_CONST,
        );
    }
    let p = cache.presence(func, table);
    if p.has(OpPresence::DISCR) {
        if !prev_only_dead_ops
            || round
            || df.has(Df::DELETED_CALL_OR_VIEW | Df::DELETED_CELL_OP | Df::DELETED_PINNING_USE)
        {
            let step =
                const_fold::fold_constant_discriminants(func, table, interns, cfg, cache, scratch);
            round |= cache.record_ops(step, OpPresence::SCALAR_CONST);
        }
        if p.has(OpPresence::MULTI_DISCR)
            && p.has(OpPresence::SWITCH)
            && func.blocks.len() > 1
            && (!prev_only_dead_ops
                || round
                || df.has(Df::DELETED_CALL_OR_VIEW | Df::DELETED_CELL_OP | Df::DELETED_PINNING_USE))
        {
            let dom_step =
                const_fold::fold_dominating_discriminants(func, table, interns, cfg, scratch);
            round |= cache.record_ops(dom_step, OpPresence::SCALAR_CONST);
        }
    }
    if (!prev_only_dead_ops || round)
        && cache.presence(func, table).has(OpPresence::MULTI_SWITCH)
        && func.blocks.len() > 1
    {
        let sw_step = const_fold::fold_dominating_switch_values(func, table, cfg, scratch);
        round |= cache.record_ops(sw_step, 0);
    }
    if !func.cells.is_empty() {
        let p = cache.presence(func, table);
        if p.has(OpPresence::CELL_LOAD)
            && p.has(OpPresence::CELL_STORE)
            && (!prev_only_dead_ops
                || round
                || df.has(Df::DELETED_CELL_OP | Df::DELETED_CALL_OR_VIEW))
        {
            round |= cache.record_ops(
                copy_elide::forward_single_store_cells(func, table, cfg),
                OpPresence::COPY,
            );
        }
        if p.has(OpPresence::CELL_STORE)
            && p.has(OpPresence::CELL_LOAD | OpPresence::DEREF)
            && (!prev_only_dead_ops
                || round
                || df.has(Df::DELETED_CELL_OP | Df::DELETED_CALL_OR_VIEW | Df::DELETED_PINNING_USE))
        {
            let field_step = copy_elide::forward_same_block_cell_field_loads(func, table);
            round |= cache.record_ops(field_step, OpPresence::SCALAR_CONST);
        }
    }
    let p = cache.presence(func, table);
    if p.has(OpPresence::PTR_ROUNDTRIP_SEED)
        && p.has(OpPresence::PTR_ROUNDTRIP_CONSUMER)
        && (!prev_only_dead_ops || round || df.has(Df::DELETED_ANY_USE))
    {
        round |= cache.record_ops(
            copy_elide::elide_ref_raw_roundtrips_seeded(func, table, cfg),
            OpPresence::DEREF | OpPresence::PTR_ROUNDTRIP_CONSUMER,
        );
    }
    if !prev_only_dead_ops || round {
        let p = cache.presence(func, table);
        if p.has(OpPresence::BYTE_SLICE_STR_CAST) {
            round |= cache.record_ops(
                const_fold::fold_imm_byte_slice_str_roundtrips(func, table),
                OpPresence::PTR_METADATA | OpPresence::COPY,
            );
        }
        let p = cache.presence(func, table);
        if p.has(OpPresence::HOST_CALL) {
            if let Some(interns) = interns {
                let step = const_fold::fold_tautological_host_predicates(func, table, interns);
                round |= cache.record_ops(step, OpPresence::SCALAR_CONST);
            }
        }
    }
    let p = cache.presence(func, table);
    if p.has(OpPresence::BITAND)
        && p.has(OpPresence::SCALAR_CONST)
        && (!prev_only_dead_ops || round || df.has(Df::DELETED_PINNING_USE))
    {
        let step = const_fold::fold_bitand_and_aligned_ptrs(
            func,
            table,
            cache,
            p.has(OpPresence::EMPTY_PATH_VIEW),
            scratch,
        );
        round |= cache.record_ops(step, OpPresence::SCALAR_CONST);
    }
    round
}

pub(crate) fn run_scoped_with_workspace_and_interns(
    func: &mut Func,
    env: DceRunEnv<'_>,
    fresh_cache: &mut FreshOwnedTypeCache,
    witnesses: &mut Vec<ClosedWitness>,
    workspace: &mut DceWorkspace,
) -> DceRunOutcome {
    let (outcome, _) = FuncMut::track(func, |fm| {
        run_scoped_with_workspace_and_interns_tracked(fm, env, fresh_cache, witnesses, workspace)
    });
    outcome
}

struct DceRoundState {
    outcome: DceRunOutcome,
    check_unreachable: bool,
    prev_only_dead_ops: bool,
    prev_dead_flags: cleanup::DeadOpsFlags,
    all_values_alive: bool,
}

struct DceRoundCtx<'a> {
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    policy: DcePolicy<'a>,
    scope: DceScope,
    fresh_cache: &'a mut FreshOwnedTypeCache,
    witnesses: &'a mut Vec<ClosedWitness>,
    cfg: &'a mut CfgCache,
    cache: &'a mut RoundCache,
    scratch: &'a mut DceScratch,
}

fn run_dce_round_folds(
    func: &mut FuncMut<'_>,
    ctx: &mut DceRoundCtx<'_>,
    state: &mut DceRoundState,
) -> (bool, bool, bool) {
    use cleanup::DeadOpsFlags as Df;

    let mut round = false;
    let mut cfg_mutated = false;
    let mut deleted_any = false;
    let table = ctx.table;
    let interns = ctx.interns;
    let df = state.prev_dead_flags;

    if ctx.policy.allow_deletions {
        if !state.prev_only_dead_ops {
            if let Some(interns) = interns {
                if ctx.cache.presence(func, table).has(OpPresence::INTRINSIC) {
                    round |= ctx.cache.record_ops(
                        switch_collapse::canonicalize_atomic_intrinsics(func, interns),
                        0,
                    );
                }
            }
        }
        round |= run_pre_comparison_folds(func, ctx, state.prev_only_dead_ops && !round, df);
    }
    if !state.prev_only_dead_ops || round {
        let p = ctx.cache.presence(func, table);
        if p.has(OpPresence::PTR_METADATA) && p.has(OpPresence::PTR_COERCION) {
            round |= ctx.cache.record_ops(
                const_fold::fold_array_unsize_ptr_metadata(func, table),
                OpPresence::SCALAR_CONST,
            );
        }
        let p = ctx.cache.presence(func, table);
        if p.has(OpPresence::BINARY) && p.has(OpPresence::SCALAR_CONST | OpPresence::TYPE_ID_CONST)
        {
            round |= ctx.cache.record_ops(
                const_fold::fold_constant_comparisons_with(
                    func,
                    table,
                    ctx.witnesses,
                    p.has(OpPresence::TYPE_ID_CONST),
                    ctx.scratch,
                ),
                OpPresence::SCALAR_CONST,
            );
        }
    }
    if ctx.policy.allow_deletions {
        let p = ctx.cache.presence(func, table);
        if (!state.prev_only_dead_ops || round)
            && p.has(OpPresence::SIGNED_ADD_OVF)
            && p.has(OpPresence::SWITCH)
            && func.blocks.len() > 1
        {
            round |= ctx.cache.record_ops(
                checked_arith::fold_signed_lt_step_overflow(func, table, ctx.cfg),
                OpPresence::SCALAR_CONST,
            );
        }
        if !ctx.scope.skip_copy_elide
            && p.has(OpPresence::COPY)
            && (!state.prev_only_dead_ops
                || round
                || df.has(Df::DELETED_ANY_USE | Df::DELETED_CALL_OR_VIEW | Df::DELETED_CELL_OP))
        {
            let step = copy_elide::elide_redundant_copies_with(
                func,
                table,
                interns,
                ctx.cfg,
                ctx.scratch,
                ctx.fresh_cache,
            );
            state.outcome.copy_elide_changed |= step;
            round |= ctx.cache.record_ops(step, 0);
        }
        if p.has(OpPresence::MULTI_PTR_METADATA)
            && (!state.prev_only_dead_ops
                || round
                || df.has(Df::DELETED_MOVE | Df::DELETED_CALL_OR_VIEW | Df::DELETED_CELL_OP))
        {
            round |= ctx.cache.record_ops(
                copy_elide::cse_ptr_metadata(func, table, ctx.cfg, ctx.scratch),
                0,
            );
        }
    }
    if !state.prev_only_dead_ops || round {
        let p = ctx.cache.presence(func, table);
        if p.has(OpPresence::ASSERT) && p.has(OpPresence::SCALAR_CONST) {
            let removed = const_fold::remove_settled_asserts(func, ctx.scratch);
            deleted_any |= removed;
            round |= ctx.cache.record_ops(removed, 0);
        }
    }
    {
        let p = ctx.cache.presence(func, table);
        if p.has(OpPresence::SWITCH)
            && (!state.prev_only_dead_ops
                || round
                || (df.has(Df::DELETED_PINNING_USE)
                    && p.has(OpPresence::DISCR)
                    && p.has(OpPresence::ENUM_CTOR)))
        {
            let folded = const_fold::fold_constant_switches(
                func,
                table,
                ctx.witnesses,
                ctx.cache,
                ctx.scratch,
            );
            if matches!(folded, CfgMutation::CfgChanged) {
                cfg_mutated = true;
            }
            round |= ctx.cache.record_ops(ctx.cfg.record(folded), 0);
        }
    }
    if ctx.policy.allow_deletions {
        let p = ctx.cache.presence(func, table);
        if p.has(OpPresence::SWITCH)
            && p.has(OpPresence::DISCR)
            && (!state.prev_only_dead_ops || round || df.has(Df::EMPTIED_BLOCK))
        {
            let collapsed = const_fold::collapse_exhaustive_enum_switches(func, table, ctx.scratch);
            if matches!(collapsed, CfgMutation::CfgChanged) {
                cfg_mutated = true;
            }
            round |= ctx.cache.record_ops(ctx.cfg.record(collapsed), 0);
        }
        let p = ctx.cache.presence(func, table);
        if p.has(OpPresence::SWITCH)
            && p.has(OpPresence::NON_ENTRY_PARAMS)
            && p.has(OpPresence::SCALAR_CONST | OpPresence::ENUM_CTOR)
            && (!state.prev_only_dead_ops
                || round
                || df.has(Df::DELETED_ANY_OP | Df::EMPTIED_BLOCK))
        {
            let folded = const_fold::fold_two_arm_const_params(func, table, ctx.cfg, ctx.cache);
            if matches!(folded, CfgMutation::CfgChanged) {
                cfg_mutated = true;
            }
            round |= ctx.cache.record_ops(
                ctx.cfg.record(folded),
                OpPresence::SCALAR_CONST | OpPresence::COPY | OpPresence::SWITCH,
            );
        }
        let p = ctx.cache.presence(func, table);
        if p.has(OpPresence::SWITCH)
            && (!state.prev_only_dead_ops || round || df.has(Df::DELETED_ANY_OP))
        {
            let collapsed = switch_collapse::collapse_identical_switches(
                func,
                table,
                interns,
                p.has(OpPresence::DISCR),
                ctx.cfg,
                ctx.scratch,
            );
            if matches!(collapsed, CfgMutation::CfgChanged) {
                cfg_mutated = true;
            }
            round |= ctx.cache.record_ops(ctx.cfg.record(collapsed), 0);
        }
        let p = ctx.cache.presence(func, table);
        if p.has(OpPresence::SWITCH)
            && p.has(OpPresence::NON_ENTRY_PARAMS)
            && p.has(OpPresence::DISCR)
            && p.has(OpPresence::ENUM_CTOR)
            && (!state.prev_only_dead_ops
                || round
                || df.has(Df::DELETED_PINNING_USE | Df::SHRUNK_TO_ONE_OP))
        {
            let step = jump_thread::thread_variant_switches(
                func,
                table,
                ctx.witnesses,
                ctx.cfg,
                ctx.cache,
            );
            if step {
                cfg_mutated = true;
            }
            round |= ctx.cache.record_ops(step, OpPresence::NON_ENTRY_PARAMS);
        }
        let p = ctx.cache.presence(func, table);
        if p.has(OpPresence::SWITCH) && p.has(OpPresence::DISCR) && func.blocks.len() > 2 {
            let step = jump_thread::thread_dominating_discr_switches(
                func,
                table,
                interns,
                ctx.witnesses,
                ctx.cfg,
                ctx.cache,
            );
            if step {
                cfg_mutated = true;
            }
            round |= ctx.cache.record_ops(step, OpPresence::NON_ENTRY_PARAMS);
        }
        let p = ctx.cache.presence(func, table);
        if p.has(OpPresence::SWITCH)
            && p.has(OpPresence::NON_ENTRY_PARAMS)
            && p.has(OpPresence::SCALAR_CONST)
        {
            let step = jump_thread::thread_constant_param_switches(
                func,
                table,
                ctx.witnesses,
                ctx.cfg,
                ctx.cache,
            );
            if step {
                cfg_mutated = true;
            }
            round |= ctx.cache.record_ops(step, OpPresence::NON_ENTRY_PARAMS);
        }
        if !ctx.scope.skip_payload_merge {
            let p = ctx.cache.presence(func, table);
            if p.has(OpPresence::NON_ENTRY_PARAMS)
                && p.has(OpPresence::AGGREGATE)
                && p.has(OpPresence::VARIANT_FIELD)
                && (!state.prev_only_dead_ops || round || df.has(Df::DELETED_ANY_USE))
            {
                let step = jump_thread::split_payload_merges(func, table, ctx.cfg, ctx.cache);
                if step {
                    cfg_mutated = true;
                }
                state.outcome.payload_merge_changed |= step;
                round |= ctx.cache.record_ops(
                    step,
                    OpPresence::NON_ENTRY_PARAMS
                        | OpPresence::VARIANT_FIELD
                        | OpPresence::PLAIN_OPS,
                );
            }
        }
    }
    if state.check_unreachable || cfg_mutated {
        let pruned = ctx
            .cfg
            .record(jump_thread::remove_unreachable_blocks_tracked(
                func, ctx.cfg,
            ));
        deleted_any |= pruned;
        round |= ctx.cache.record_ops(pruned, 0);
        state.check_unreachable = false;
    }
    (round, cfg_mutated, deleted_any)
}

pub(crate) fn run_scoped_with_workspace_and_interns_tracked(
    func: &mut FuncMut<'_>,
    env: DceRunEnv<'_>,
    fresh_cache: &mut FreshOwnedTypeCache,
    witnesses: &mut Vec<ClosedWitness>,
    workspace: &mut DceWorkspace,
) -> DceRunOutcome {
    use cleanup::DeadOpsFlags as Df;

    let DceRunEnv {
        table,
        interns,
        options,
        scope,
    } = env;
    let policy = options.policy();
    let DceWorkspace {
        round: cache,
        scratch,
        ..
    } = workspace;
    cache.reset();
    let initial_changed = if policy.allow_deletions
        && cache
            .presence(func, table)
            .has(OpPresence::UNSIGNED_ADD_OVF)
    {
        cache.record_ops(
            checked_arith::split_unsigned_checked_adds(func, table),
            OpPresence::BINARY,
        )
    } else {
        false
    };
    let mut cfg = CfgCache::new();
    let mut state = DceRoundState {
        outcome: DceRunOutcome {
            changed: initial_changed,
            copy_elide_changed: false,
            payload_merge_changed: false,
        },
        check_unreachable: func.blocks.len() > 1,
        prev_only_dead_ops: false,
        prev_dead_flags: Df::default(),
        all_values_alive: false,
    };
    let mut ctx = DceRoundCtx {
        table,
        interns,
        policy,
        scope,
        fresh_cache,
        witnesses,
        cfg: &mut cfg,
        cache,
        scratch,
    };
    let max_rounds = scope.max_rounds.unwrap_or(ROUNDS);
    for round_idx in 0..max_rounds {
        let (mut round, cfg_mutated, mut deleted_any) =
            run_dce_round_folds(func, &mut ctx, &mut state);
        let changed_before_dead_ops = round;
        // If the prior round only ran `remove_dead_ops` (which already swept to a full fixpoint)
        // and nothing before `remove_dead_ops` fired in this round, neither `remove_dead_ops` nor
        // `remove_trivial_params` can make progress.
        if state.prev_only_dead_ops && !changed_before_dead_ops {
            break;
        }
        let mut sweep_intrinsics_changed = false;
        let mut dead_ops_changed = false;
        let mut dead_ops_flags = Df::default();
        let mut trivial_params_changed = false;
        state.all_values_alive = false;
        if ctx.policy.allow_deletions {
            if let Some(interns) = ctx.interns {
                if ctx.cache.presence(func, table).has(OpPresence::INTRINSIC) {
                    sweep_intrinsics_changed = ctx.cache.record_ops(
                        sweep_pure_intrinsics(func, table, interns, ctx.scratch),
                        OpPresence::PLAIN_OPS,
                    );
                    deleted_any |= sweep_intrinsics_changed;
                    round |= sweep_intrinsics_changed;
                }
            }
            if ctx.cache.presence(func, table).has(OpPresence::PLAIN_OPS) {
                let outcome = cleanup::remove_dead_ops(
                    func,
                    table,
                    ctx.policy.pure_call,
                    ctx.interns,
                    ctx.scratch,
                );
                dead_ops_changed = ctx.cache.record_ops(outcome.changed, 0);
                dead_ops_flags = outcome.flags;
                deleted_any |= dead_ops_changed;
                state.all_values_alive = outcome.all_values_alive;
                round |= dead_ops_changed;
            }
            if ctx
                .cache
                .presence(func, table)
                .has(OpPresence::NON_ENTRY_PARAMS)
            {
                let tp = cleanup::remove_trivial_params(
                    func,
                    table,
                    ctx.policy.fold_constant_params,
                    ctx.cfg,
                    ctx.scratch,
                );
                let added = if tp.inserted_const {
                    OpPresence::SCALAR_CONST
                        | OpPresence::CONST_COMPOUND
                        | OpPresence::ENUM_CTOR
                        | OpPresence::TYPE_ID_CONST
                        | OpPresence::PLAIN_OPS
                } else {
                    0
                };
                trivial_params_changed = ctx.cache.record_ops(tp.changed, added);
                if trivial_params_changed {
                    state.all_values_alive = false;
                    deleted_any = true;
                }
                round |= trivial_params_changed;
            }
        }
        let may_sweep_intrinsics =
            ctx.interns.is_some() && ctx.cache.presence(func, table).has(OpPresence::INTRINSIC);
        state.prev_only_dead_ops = !changed_before_dead_ops
            && !sweep_intrinsics_changed
            && dead_ops_changed
            && !trivial_params_changed
            && !may_sweep_intrinsics;
        state.prev_dead_flags = dead_ops_flags;
        state.outcome.changed |= round;
        if !round {
            break;
        }
        // When only `remove_dead_ops` ran and deleted zero uses/cells/views/blocks that could
        // unlock any sub-pass in the next round, exit immediately without running a no-op round.
        if state.prev_only_dead_ops
            && !dead_ops_flags.has(
                Df::DELETED_ANY_USE
                    | Df::DELETED_CELL_OP
                    | Df::DELETED_CALL_OR_VIEW
                    | Df::EMPTIED_BLOCK
                    | Df::SHRUNK_TO_ONE_OP,
            )
            && (!dead_ops_flags.has(Df::DELETED_ANY_OP)
                || !ctx.cache.presence(func, table).has(OpPresence::SWITCH))
        {
            break;
        }
        // Keep `OpPresence` monotonically warm when only `remove_dead_ops` ran (`remove_dead_ops`
        // never introduces new ops, and the next round's `DeadOpsFlags` already gate sub-passes).
        if round_idx + 1 < max_rounds && (cfg_mutated || (deleted_any && !state.prev_only_dead_ops))
        {
            ctx.cache.invalidate_presence();
        }
    }
    if !state.all_values_alive {
        cleanup::compact_values_with_scratch(func, ctx.scratch);
    }
    state.outcome
}

/// `bits` read as a signed integer of `width` bits, sign-extended to `i128`.
pub(super) fn signed_value(bits: u128, width: u32) -> i128 {
    if width == 0 || width >= 128 {
        return bits as i128;
    }
    let shift = 128 - width;
    ((bits << shift) as i128) >> shift
}

/// Populates `pinned` with values that are non-baseline or used outside
/// `Discriminant`/`Field`/`Copy`/`Move`/no-op `Drop`/edge arguments (propagating pinnedness
/// backward across `Move` chains so mutating a moved alias pins its source too).
fn fill_pinned_values(func: &Func, pinned: &mut IndexVec<ValueId, bool>) {
    reset_index_vec(pinned, func.values.len(), false);
    for (id, def) in func.values.iter_enumerated() {
        if def.carrier != Carrier::Baseline {
            pinned[id] = true;
        }
    }
    let mut move_edges: Vec<(ValueId, ValueId)> = Vec::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let (Some(res), OpKind::Move(src)) = (op.result, &op.kind) {
                move_edges.push((res, *src));
                continue;
            }
            if matches!(
                op.kind,
                OpKind::Discriminant(_)
                    | OpKind::Field { .. }
                    | OpKind::Copy(_)
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
            ) {
                continue;
            }
            op.kind.for_each_use(|v| {
                pinned[v] = true;
            });
        }
    }
    propagate_pinned_through_moves(&move_edges, pinned);
}

fn propagate_pinned_through_moves(
    move_edges: &[(ValueId, ValueId)],
    pinned: &mut IndexVec<ValueId, bool>,
) {
    if move_edges.is_empty() {
        return;
    }
    loop {
        let mut changed = false;
        for &(res, src) in move_edges {
            if pinned[res] && !pinned[src] {
                pinned[src] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

enum CtorCandidate {
    Direct {
        result: ValueId,
        ty: TypeId,
        variant: u32,
        check_transparent: bool,
    },
    Scalar {
        result: ValueId,
        ty: TypeId,
        bits: u128,
    },
}

/// Computes `pinned` and `built` together in a single scan over `func.blocks`, avoiding a second
/// full-IR walk and skipping `scalar_variant` / `transparent_field` lookups on pinned values.
fn compute_pinned_and_built(
    func: &Func,
    table: &TypeTable,
    pinned: &mut IndexVec<ValueId, bool>,
    built: &mut BuiltUnpinned,
) {
    let n_values = func.values.len();
    reset_index_vec(pinned, n_values, false);
    for (id, def) in func.values.iter_enumerated() {
        if def.carrier != Carrier::Baseline {
            pinned[id] = true;
        }
    }
    let mut cands: Vec<CtorCandidate> = Vec::new();
    let mut move_edges: Vec<(ValueId, ValueId)> = Vec::new();
    let mut non_enum_tys = [TypeId(0); 8];
    let mut non_enum_len = 0usize;
    for block in &func.blocks {
        for op in block.all_ops() {
            if let (Some(res), OpKind::Move(src)) = (op.result, &op.kind) {
                move_edges.push((res, *src));
            } else if !matches!(
                op.kind,
                OpKind::Discriminant(_)
                    | OpKind::Field { .. }
                    | OpKind::Copy(_)
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
            ) {
                op.kind.for_each_use(|v| {
                    pinned[v] = true;
                });
            }
            let Some(result) = op.result else {
                continue;
            };
            if pinned[result] {
                continue;
            }
            let ty = func.values[result].ty;
            match &op.kind {
                OpKind::Aggregate { variant, .. } => cands.push(CtorCandidate::Direct {
                    result,
                    ty,
                    variant: *variant,
                    check_transparent: false,
                }),
                OpKind::Const(ConstTree::Variant { variant, .. }) => {
                    cands.push(CtorCandidate::Direct {
                        result,
                        ty,
                        variant: variant.0,
                        check_transparent: true,
                    });
                }
                OpKind::Const(ConstTree::Aggregate(_)) => cands.push(CtorCandidate::Direct {
                    result,
                    ty,
                    variant: 0,
                    check_transparent: false,
                }),
                OpKind::Const(ConstTree::Scalar { bits, .. })
                    if !small_ty_contains(&non_enum_tys, non_enum_len, ty) =>
                {
                    let Some(desc) = table.get(ty) else {
                        small_ty_insert(&mut non_enum_tys, &mut non_enum_len, ty);
                        continue;
                    };
                    if desc.js.transparent.is_some()
                        || !matches!(
                            peeled_desc(table, ty).map(|d| &d.kind),
                            Some(TypeKind::Adt {
                                kind: AdtKind::Enum { .. },
                                ..
                            })
                        )
                    {
                        small_ty_insert(&mut non_enum_tys, &mut non_enum_len, ty);
                        continue;
                    }
                    cands.push(CtorCandidate::Scalar {
                        result,
                        ty,
                        bits: *bits,
                    });
                }
                _ => {}
            }
        }
    }
    propagate_pinned_through_moves(&move_edges, pinned);
    built.entries.clear();
    if cands.is_empty() {
        built.by_val.clear();
        return;
    }
    reset_index_vec(&mut built.by_val, n_values, u32::MAX);
    for cand in cands {
        match cand {
            CtorCandidate::Direct {
                result,
                ty,
                variant,
                check_transparent,
            } => {
                if pinned[result] || (check_transparent && table.transparent_field(ty).is_some()) {
                    continue;
                }
                let idx = built.entries.len() as u32;
                built.entries.push((ty, variant));
                built.by_val[result] = idx;
            }
            CtorCandidate::Scalar { result, ty, bits } => {
                if pinned[result] {
                    continue;
                }
                let Some(desc) = table.get(ty) else {
                    continue;
                };
                if desc.js.transparent.is_some() {
                    continue;
                }
                if let Some(variant) = scalar_variant_from_desc(table, desc, bits) {
                    let idx = built.entries.len() as u32;
                    built.entries.push((ty, variant));
                    built.by_val[result] = idx;
                }
            }
        }
    }
}

fn fill_built_unpinned_from(
    func: &Func,
    table: &TypeTable,
    pinned: &IndexVec<ValueId, bool>,
    built: &mut BuiltUnpinned,
) {
    let n_values = func.values.len();
    built.entries.clear();
    reset_index_vec(&mut built.by_val, n_values, u32::MAX);
    let mut non_enum_tys = [TypeId(0); 8];
    let mut non_enum_len = 0usize;
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(result) = op.result else {
                continue;
            };
            if pinned[result] {
                continue;
            }
            let ty = func.values[result].ty;
            let variant = match &op.kind {
                OpKind::Aggregate { variant, .. } => *variant,
                OpKind::Const(ConstTree::Variant { variant, .. })
                    if table.transparent_field(ty).is_none() =>
                {
                    variant.0
                }
                OpKind::Const(ConstTree::Aggregate(_)) => 0,
                OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                    if small_ty_contains(&non_enum_tys, non_enum_len, ty) {
                        continue;
                    }
                    let Some(desc) = table.get(ty) else {
                        small_ty_insert(&mut non_enum_tys, &mut non_enum_len, ty);
                        continue;
                    };
                    if desc.js.transparent.is_some() {
                        small_ty_insert(&mut non_enum_tys, &mut non_enum_len, ty);
                        continue;
                    }
                    match scalar_variant_from_desc(table, desc, *bits) {
                        Some(variant) => variant,
                        None => {
                            if !matches!(
                                peeled_desc(table, ty).map(|d| &d.kind),
                                Some(TypeKind::Adt {
                                    kind: AdtKind::Enum { .. },
                                    ..
                                })
                            ) {
                                small_ty_insert(&mut non_enum_tys, &mut non_enum_len, ty);
                            }
                            continue;
                        }
                    }
                }
                _ => continue,
            };
            let idx = built.entries.len() as u32;
            built.entries.push((ty, variant));
            built.by_val[result] = idx;
        }
    }
}

/// The variant a scalar constant at enum type names: the variant whose direct tag is the bit
/// pattern, or the niche decode — the same rules `lower/js/constant.rs::scalar_expr` prints by.
/// `None` for a non-enum type or a bit pattern no variant owns.
fn scalar_variant_from_desc(table: &TypeTable, desc: &TypeDescriptor, bits: u128) -> Option<u32> {
    let peeled_desc = if desc.js.peeled == desc.id {
        desc
    } else {
        table.get(desc.js.peeled)?
    };
    let TypeKind::Adt {
        kind: AdtKind::Enum {
            variants,
            tag_layout,
            ..
        },
        ..
    } = &peeled_desc.kind
    else {
        return None;
    };
    match tag_layout {
        EnumTagLayout::Niche(niche) => Some(crate::lower::js::value::niche_variant(
            table,
            variants.as_slice(),
            niche,
            bits,
        )),
        EnumTagLayout::Direct(width) => variants
            .iter()
            .position(|variant| width.truncate(variant.logical_discr as u128) == bits)
            .map(|position| position as u32),
        EnumTagLayout::None => None,
    }
}

/// Rewrites every use of a value in `map` to what it maps to.
pub(super) fn substitute(func: &mut Func, map: &IndexVec<ValueId, Option<ValueId>>) {
    for block in &mut func.blocks {
        block.visit_values_mut(|v| {
            if let Some(new) = map.get(*v).copied().flatten() {
                *v = new;
            }
        });
    }
}

#[cfg(test)]
mod scoped_tests {
    use std::num::NonZeroU64;

    use mires_object::jir::interns::StrId;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, InlineHint, ItemId, Signature};
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, StructMeta, TypeDescriptor,
    };

    use super::*;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::FuncBuilder;

    fn mk_desc(id: u128, kind: TypeKind, size: u64) -> TypeDescriptor {
        let tid = TypeId(id);
        let shape = match kind {
            TypeKind::Integer { signed, width } => JsShape::Int(IntFacts { signed, width }),
            _ => JsShape::Plain,
        };
        let is_indirect = matches!(kind, TypeKind::Array { .. } | TypeKind::Adt { .. });
        let needs_clone = is_indirect;
        let byte_element = matches!(
            kind,
            TypeKind::Integer {
                width: IntWidth::W8,
                ..
            }
        );
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                is_indirect,
                needs_clone,
                byte_element,
                shape,
                ..JsFacts::plain(tid)
            },
        }
    }

    #[test]
    fn ptr_metadata_folds_without_binary_ops_and_dce_scope_controls_subpasses() {
        let mut tbl = TypeTable::new();
        let u8_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let arr_ty = TypeId(3);
        let ref_arr_ty = TypeId(4);
        let slice_ty = TypeId(5);
        let ref_slice_ty = TypeId(6);
        let pair_ty = TypeId(7);

        tbl.insert(mk_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        ));
        tbl.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        tbl.insert(mk_desc(
            3,
            TypeKind::Array {
                element: u8_ty,
                length: 16,
            },
            16,
        ));
        tbl.insert(mk_desc(
            4,
            TypeKind::Reference {
                pointee: arr_ty,
                mutable: false,
            },
            4,
        ));
        let mut slice_desc = mk_desc(5, TypeKind::Slice(u8_ty), 0);
        slice_desc.layout = LayoutFacts::unknown(false);
        tbl.insert(slice_desc);
        tbl.insert(mk_desc(
            6,
            TypeKind::Reference {
                pointee: slice_ty,
                mutable: false,
            },
            8,
        ));
        tbl.insert(mk_desc(
            7,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 7,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: usize_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
        ));

        // 1. Unary-only function (zero `OpKind::Binary` ops): `PtrMetadata` of array-unsize
        //    coercion must fold in both `run_with` and `prune_constant_cfg`.
        let build_unary_only = || {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![ref_arr_ty],
                    result: usize_ty,
                },
            );
            let p = b.param(ref_arr_ty, OriginId(0));
            let slice = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: p,
                    from: ref_arr_ty,
                    to: ref_slice_ty,
                },
                ref_slice_ty,
                OriginId(0),
            );
            let len = b.op(
                FuncBuilder::ENTRY,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: slice,
                    ty: ref_slice_ty,
                },
                usize_ty,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(len)));
            b.finish()
        };

        let mut f_run = build_unary_only();
        assert!(!OpPresence::of(&f_run, &tbl).has(OpPresence::BINARY));
        assert!(OpPresence::of(&f_run, &tbl).has(OpPresence::PTR_METADATA));
        assert!(run_with(
            &mut f_run,
            &tbl,
            &Options::default(),
            &mut Vec::new()
        ));
        f_run.verify(&tbl).expect("folded unary-only func verifies");
        assert!(f_run.blocks[FuncBuilder::ENTRY].plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 16,
                    width: IntWidth::W32,
                })
            )
        }));

        let mut f_prune = build_unary_only();
        assert!(prune_constant_cfg(&mut f_prune, &tbl));
        f_prune
            .verify(&tbl)
            .expect("pruned unary-only func verifies");
        assert!(f_prune.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .any(|op| matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 16,
                    width: IntWidth::W32,
                })
            )));

        // 2. `DceScope::skip_copy_elide` skips copy elision while reusing `FreshOwnedTypeCache`.
        let build_fresh_copy = || {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 2,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![usize_ty],
                    result: pair_ty,
                },
            );
            let x = b.param(usize_ty, OriginId(0));
            let agg = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: pair_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![x],
                },
                pair_ty,
                OriginId(0),
            );
            let cp = b.op(FuncBuilder::ENTRY, OpKind::Copy(agg), pair_ty, OriginId(0));
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cp)));
            b.finish()
        };

        let mut fresh_cache = FreshOwnedTypeCache::default();
        let mut f_skip = build_fresh_copy();
        let skipped = run_scoped_with(
            &mut f_skip,
            &tbl,
            &Options::default(),
            DceScope {
                max_rounds: Some(2),
                skip_copy_elide: true,
                skip_payload_merge: true,
            },
            &mut fresh_cache,
            &mut Vec::new(),
        );
        assert!(!skipped.copy_elide_changed);
        assert!(f_skip.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::Copy(_))));

        let mut f_full = build_fresh_copy();
        let full = run_scoped_with(
            &mut f_full,
            &tbl,
            &Options::default(),
            DceScope {
                max_rounds: Some(2),
                skip_copy_elide: false,
                skip_payload_merge: false,
            },
            &mut fresh_cache,
            &mut Vec::new(),
        );
        assert!(full.copy_elide_changed);
        assert!(!f_full.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::Copy(_))));
    }
}
