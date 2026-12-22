//! Native-map `SlotReadRef` folding pass.
//!
//! Rewrites `Deref(SlotReadRef)` -> `SlotReadVal` (for non-cloning values),
//! `StoreThrough(SlotReadRef, v)` -> `SlotWriteVal` (for in-place writable mutable slots), and
//! `StoreThrough(SlotReadRef, v)` -> `Insert { map, key, val }` (for unboxed Tier-2 `JsMap`
//! mutable slots) when no potentially rehashing map op, key-memory mutation, or opaque call
//! intervenes between `Probe`/`SlotReadRef` and its use.

use mires_jir_ssa::repr::{
    Decision, Func, FuncMut, FuncStage, NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp,
    OpKind, Proj, RBlockId, RTerm, Root, ValueId, VerifiedFunc,
};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::verify::VerifyError;

use crate::jir::TypeTable;

/// Maximum number of single-predecessor hops / fixpoint propagation rounds.
const MAX_CHAIN_HOPS: usize = 4;

#[derive(Clone, Copy)]
struct SlotRefInfo {
    meta: NativeMapMeta,
    map: ValueId,
    slot: ValueId,
    mutable: bool,
    def_bb: RBlockId,
    def_idx: usize,
}

#[derive(Clone)]
struct ProbeInfo {
    map: ValueId,
    key: NativeMapKey,
    def_bb: RBlockId,
    def_idx: usize,
}

/// SSA facts tracked per `ValueId`. `SlotReadRef` (a reference to a slot value) and `Probe`
/// (an opaque `Carrier::NativeMap` slot token) are disjoint by op kind and SSA definition.
#[derive(Clone)]
enum ValueFact {
    Unknown,
    SlotRef(SlotRefInfo),
    Probe(ProbeInfo),
}

/// Incoming edge multiplicity for a basic block.
///
/// Block `0` starts as `Entry` so any CFG backedge to block `0` transitions to `Multiple`
/// rather than treating block `0` as single-predecessor. Likewise, two edges from the *same*
/// predecessor block (e.g., two `Switch` arms to the same target) transition `One(bb)` ->
/// `Multiple` because they may pass different block-parameter arguments.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Incoming {
    None,
    Entry,
    One(RBlockId),
    Multiple,
}

impl Incoming {
    fn record_edge(&mut self, pred: RBlockId) {
        *self = match *self {
            Self::None => Self::One(pred),
            Self::Entry | Self::One(_) | Self::Multiple => Self::Multiple,
        };
    }

    const fn single_pred(self) -> Option<RBlockId> {
        match self {
            Self::One(pred) => Some(pred),
            Self::None | Self::Entry | Self::Multiple => None,
        }
    }
}

struct SlotRewrite {
    block: RBlockId,
    op_idx: usize,
    kind: OpKind,
}

pub(crate) struct SlotRewritePlan {
    rewrites: Vec<SlotRewrite>,
}

struct FoldAnalysis {
    facts: IndexVec<ValueId, ValueFact>,
    incoming: IndexVec<RBlockId, Incoming>,
    block_has_barrier: IndexVec<RBlockId, bool>,
    block_has_key_mem_barrier: IndexVec<RBlockId, bool>,
}

/// Read-only analysis phase for native-map `SlotReadRef` folding.
///
/// Returns [`Decision::Skip(false)`] when no eligible `Deref` / `StoreThrough` sites exist, or
/// [`Decision::Rewrite`] carrying the validated rewrite plan.
pub(crate) fn plan_slot_ref_folds(
    func: &Func,
    table: &TypeTable,
) -> Decision<bool, SlotRewritePlan> {
    let rewrites = analyze(func, table);
    if rewrites.is_empty() {
        Decision::Skip(false)
    } else {
        Decision::Rewrite(SlotRewritePlan { rewrites })
    }
}

/// Applies a non-empty [`SlotRewritePlan`] produced by [`plan_slot_ref_folds`].
pub(crate) fn apply_slot_ref_folds(func: &mut Func, plan: SlotRewritePlan) -> bool {
    apply(func, plan.rewrites)
}

/// Runs native-map `SlotReadRef` folding through a dirty-tracking [`FuncMut`] handle, leaving the
/// handle clean (zero re-verification) whenever [`plan_slot_ref_folds`] returns [`Decision::Skip`].
pub(crate) fn fold_native_map_slot_refs_tracked(func: &mut FuncMut<'_>, table: &TypeTable) -> bool {
    match plan_slot_ref_folds(func, table) {
        Decision::Skip(changed) => changed,
        Decision::Rewrite(plan) => apply_slot_ref_folds(func.raw_mut(), plan),
    }
}

/// Outcome of [`run_verified`]: either `(updated_func, changed)` or the unverified function and
/// verification error.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "verified plan-based entry point exercised by unit tests and standalone callers"
    )
)]
pub(crate) type FoldVerifiedResult<S> = Result<(VerifiedFunc<S>, bool), Box<(Func, VerifyError)>>;

/// Runs native-map `SlotReadRef` folding over a [`VerifiedFunc<S>`] via
/// [`VerifiedFunc::run_plan_with_interns`]: skips re-verification with zero cost on
/// [`Decision::Skip`] and unconditionally re-verifies under `func.carrier_policy()` on
/// [`Decision::Rewrite`].
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "verified plan-based entry point exercised by unit tests and standalone callers"
    )
)]
pub(crate) fn run_verified<S: FuncStage>(
    func: VerifiedFunc<S>,
    interns: &Interns,
) -> FoldVerifiedResult<S> {
    func.run_plan_with_interns(
        interns,
        |f| plan_slot_ref_folds(f, &interns.types),
        apply_slot_ref_folds,
    )
}

/// Folds eligible `Deref` and `StoreThrough` operations on native-map `SlotReadRef` values.
#[cfg(test)]
pub(crate) fn fold_native_map_slot_refs(func: &mut Func, table: &TypeTable) -> bool {
    let (changed, _) = FuncMut::track(func, |fm| fold_native_map_slot_refs_tracked(fm, table));
    changed
}

fn has_slot_read_ref(func: &Func) -> bool {
    func.blocks.iter().any(|b| {
        b.plain_ops.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::NativeMap(m) if matches!(m.action, NativeMapAction::SlotReadRef { .. })
            )
        })
    })
}

fn analyze(func: &Func, table: &TypeTable) -> Vec<SlotRewrite> {
    if !has_slot_read_ref(func) {
        return Vec::new();
    }
    let analysis = collect_analysis(func);
    let mut rewrites = Vec::new();
    for (bb, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            let folded = match &op.kind {
                OpKind::Deref(ptr) => {
                    try_fold_deref(func, table, &analysis, bb, op_idx, *ptr, op.result)
                }
                OpKind::StoreThrough { ptr, v } => {
                    try_fold_store_through(func, table, &analysis, bb, op_idx, *ptr, *v)
                }
                _ => None,
            };
            if let Some(kind) = folded {
                rewrites.push(SlotRewrite {
                    block: bb,
                    op_idx,
                    kind,
                });
            }
        }
    }
    rewrites
}

fn apply(func: &mut Func, rewrites: Vec<SlotRewrite>) -> bool {
    if rewrites.is_empty() {
        return false;
    }
    for rw in rewrites {
        func.blocks[rw.block].plain_ops[rw.op_idx].kind = rw.kind;
    }
    true
}

fn op_is_rehash_barrier(kind: &OpKind) -> bool {
    match kind {
        OpKind::NativeMap(m) => m.action.may_rehash_or_remove(),
        OpKind::Call { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. } => true,
        _ => false,
    }
}

fn op_is_key_mem_barrier(kind: &OpKind, facts: &IndexVec<ValueId, ValueFact>) -> bool {
    if op_is_rehash_barrier(kind) {
        return true;
    }
    match kind {
        OpKind::SetField { .. } | OpKind::CellStore { .. } => true,
        OpKind::StoreThrough { ptr, .. } => !matches!(facts[*ptr], ValueFact::SlotRef(_)),
        _ => false,
    }
}

fn collect_analysis(func: &Func) -> FoldAnalysis {
    let mut facts = IndexVec::from_elem(ValueFact::Unknown, func.values.len());
    let mut block_has_barrier = IndexVec::from_elem(false, func.blocks.len());
    let mut incoming = IndexVec::from_elem(Incoming::None, func.blocks.len());
    if !func.blocks.is_empty() {
        incoming[RBlockId(0)] = Incoming::Entry;
    }

    for (bb, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            if op_is_rehash_barrier(&op.kind) {
                block_has_barrier[bb] = true;
            }
            if let (Some(res), OpKind::NativeMap(m)) = (op.result, &op.kind) {
                match &m.action {
                    NativeMapAction::SlotReadRef { map, slot, mutable } => {
                        facts[res] = ValueFact::SlotRef(SlotRefInfo {
                            meta: m.meta,
                            map: *map,
                            slot: *slot,
                            mutable: *mutable,
                            def_bb: bb,
                            def_idx: op_idx,
                        });
                    }
                    NativeMapAction::Probe { map, key } => {
                        facts[res] = ValueFact::Probe(ProbeInfo {
                            map: *map,
                            key: *key,
                            def_bb: bb,
                            def_idx: op_idx,
                        });
                    }
                    _ => {}
                }
            }
        }
        if matches!(block.term, RTerm::Invoke { .. }) {
            block_has_barrier[bb] = true;
        }
        block.term.for_each_target(|target| {
            incoming[target.block].record_edge(bb);
        });
    }

    propagate_facts(func, &incoming, &mut facts);
    let block_has_key_mem_barrier = compute_key_mem_barriers(func, &block_has_barrier, &facts);

    FoldAnalysis {
        facts,
        incoming,
        block_has_barrier,
        block_has_key_mem_barrier,
    }
}

/// Propagates `SlotRef` and `Probe` facts through plain `Copy`/`Move`, `[Deref]` reborrows,
/// and strictly single-edge (`Incoming::One`) block parameters.
fn propagate_facts(
    func: &Func,
    incoming: &IndexVec<RBlockId, Incoming>,
    facts: &mut IndexVec<ValueId, ValueFact>,
) {
    for _ in 0..MAX_CHAIN_HOPS {
        let mut changed = false;
        for block in &func.blocks {
            for op in &block.plain_ops {
                match (op.result, &op.kind) {
                    (Some(res), OpKind::Copy(src) | OpKind::Move(src))
                        if matches!(facts[res], ValueFact::Unknown)
                            && !matches!(facts[*src], ValueFact::Unknown) =>
                    {
                        facts[res] = facts[*src].clone();
                        changed = true;
                    }
                    (
                        Some(res),
                        OpKind::BorrowView {
                            root: Root::Value(src),
                            path,
                            mutable,
                        },
                    ) if path.as_slice() == [Proj::Deref]
                        && matches!(facts[res], ValueFact::Unknown) =>
                    {
                        if let ValueFact::SlotRef(mut info) = facts[*src] {
                            info.mutable &= *mutable;
                            facts[res] = ValueFact::SlotRef(info);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
            block.term.for_each_target(|target| {
                if incoming[target.block].single_pred().is_some() {
                    for (&param, &arg) in func.blocks[target.block]
                        .params
                        .iter()
                        .zip(target.args.iter())
                    {
                        if matches!(facts[param], ValueFact::Unknown)
                            && !matches!(facts[arg], ValueFact::Unknown)
                        {
                            facts[param] = facts[arg].clone();
                            changed = true;
                        }
                    }
                }
            });
        }
        if !changed {
            break;
        }
    }
}

fn compute_key_mem_barriers(
    func: &Func,
    block_has_barrier: &IndexVec<RBlockId, bool>,
    facts: &IndexVec<ValueId, ValueFact>,
) -> IndexVec<RBlockId, bool> {
    let mut key_barriers = IndexVec::from_elem(false, func.blocks.len());
    for (bb, block) in func.blocks.iter_enumerated() {
        if block_has_barrier[bb]
            || block
                .plain_ops
                .iter()
                .any(|o| op_is_key_mem_barrier(&o.kind, facts))
        {
            key_barriers[bb] = true;
        }
    }
    key_barriers
}

impl FoldAnalysis {
    fn path_is_free(
        &self,
        func: &Func,
        (def_bb, def_idx): (RBlockId, usize),
        (use_bb, use_idx): (RBlockId, usize),
        block_barriers: &IndexVec<RBlockId, bool>,
        is_barrier: impl Fn(&OpKind) -> bool,
    ) -> bool {
        if def_bb == use_bb {
            if use_idx <= def_idx {
                return false;
            }
            return !func.blocks[def_bb].plain_ops[def_idx + 1..use_idx]
                .iter()
                .any(|o| is_barrier(&o.kind));
        }
        if func.blocks[use_bb].plain_ops[..use_idx]
            .iter()
            .any(|o| is_barrier(&o.kind))
        {
            return false;
        }
        let mut cur = use_bb;
        for _ in 0..MAX_CHAIN_HOPS {
            let Some(pred) = self.incoming[cur].single_pred() else {
                return false;
            };
            if pred == def_bb {
                return !func.blocks[def_bb].plain_ops[def_idx + 1..]
                    .iter()
                    .any(|o| is_barrier(&o.kind))
                    && !matches!(func.blocks[def_bb].term, RTerm::Invoke { .. });
            }
            if block_barriers[pred] {
                return false;
            }
            cur = pred;
        }
        false
    }

    fn rehash_path_is_free(
        &self,
        func: &Func,
        def_bb: RBlockId,
        def_idx: usize,
        use_bb: RBlockId,
        use_idx: usize,
    ) -> bool {
        self.path_is_free(
            func,
            (def_bb, def_idx),
            (use_bb, use_idx),
            &self.block_has_barrier,
            op_is_rehash_barrier,
        )
    }

    fn key_mem_path_is_free(
        &self,
        func: &Func,
        def_bb: RBlockId,
        def_idx: usize,
        use_bb: RBlockId,
        use_idx: usize,
    ) -> bool {
        self.path_is_free(
            func,
            (def_bb, def_idx),
            (use_bb, use_idx),
            &self.block_has_key_mem_barrier,
            |kind| op_is_key_mem_barrier(kind, &self.facts),
        )
    }
}

fn try_fold_deref(
    func: &Func,
    table: &TypeTable,
    analysis: &FoldAnalysis,
    bb: RBlockId,
    op_idx: usize,
    ptr: ValueId,
    result: Option<ValueId>,
) -> Option<OpKind> {
    let ValueFact::SlotRef(info) = analysis.facts[ptr] else {
        return None;
    };
    let res = result?;
    if table.needs_clone(func.values[res].ty) {
        return None;
    }
    if !analysis.rehash_path_is_free(func, info.def_bb, info.def_idx, bb, op_idx) {
        return None;
    }
    Some(OpKind::NativeMap(Box::new(NativeMapOp {
        meta: info.meta,
        action: NativeMapAction::SlotReadVal {
            map: info.map,
            slot: info.slot,
        },
    })))
}

fn try_fold_store_through(
    func: &Func,
    table: &TypeTable,
    analysis: &FoldAnalysis,
    bb: RBlockId,
    op_idx: usize,
    ptr: ValueId,
    val: ValueId,
) -> Option<OpKind> {
    let ValueFact::SlotRef(info) = analysis.facts[ptr] else {
        return None;
    };
    if !info.mutable {
        return None;
    }
    let val_is_indirect = info
        .meta
        .val_ty()
        .and_then(|t| table.get(table.peeled(t)))
        .is_some_and(|d| d.js.is_indirect);
    let writable_in_place =
        info.meta.is_tier1() || (!val_is_indirect && !info.meta.unboxed_values());
    if writable_in_place {
        if !analysis.rehash_path_is_free(func, info.def_bb, info.def_idx, bb, op_idx) {
            return None;
        }
        return Some(OpKind::NativeMap(Box::new(NativeMapOp {
            meta: info.meta,
            action: NativeMapAction::SlotWriteVal {
                map: info.map,
                slot: info.slot,
                val,
            },
        })));
    }
    if !info.meta.is_tier1()
        && !val_is_indirect
        && info.meta.unboxed_values()
        && !info.meta.preserve_key()
    {
        return try_fold_unboxed_insert(func, analysis, info, bb, op_idx, val);
    }
    None
}

fn try_fold_unboxed_insert(
    func: &Func,
    analysis: &FoldAnalysis,
    info: SlotRefInfo,
    bb: RBlockId,
    op_idx: usize,
    val: ValueId,
) -> Option<OpKind> {
    let ValueFact::Probe(probe) = &analysis.facts[info.slot] else {
        return None;
    };
    if probe.map != info.map {
        return None;
    }
    if !analysis.rehash_path_is_free(func, info.def_bb, info.def_idx, bb, op_idx) {
        return None;
    }
    let probe_ok = if probe.key.reads_memory() {
        analysis.key_mem_path_is_free(func, probe.def_bb, probe.def_idx, bb, op_idx)
    } else {
        analysis.rehash_path_is_free(func, probe.def_bb, probe.def_idx, bb, op_idx)
    };
    if !probe_ok {
        return None;
    }
    Some(OpKind::NativeMap(Box::new(NativeMapOp {
        meta: info.meta,
        action: NativeMapAction::Insert {
            map: info.map,
            key: probe.key,
            val,
        },
    })))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{
        BlockTarget, Carrier, CarrierPolicy, FuncBuilder, NativeMapStorage, SwitchCase,
        Tier1KeyKind, Tier1Layout, Tier1ValKind, TypedArrayKind,
    };
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature, TypeId};
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
    };

    use super::*;

    const O: OriginId = OriginId(0);
    const U32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const MAP_TY: TypeId = TypeId(3);
    const MUT_REF_U32: TypeId = TypeId(4);
    const SLOT_TY: TypeId = TypeId(5);

    fn make_table() -> TypeTable {
        let mut table = TypeTable::new();
        let plain_js = |id: TypeId, int: Option<IntFacts>| JsFacts {
            shape: int.map_or(JsShape::Plain, JsShape::Int),
            ..JsFacts::plain(id)
        };
        let w32 = IntWidth::W32;
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: w32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: plain_js(
                U32,
                Some(IntFacts {
                    signed: false,
                    width: w32,
                }),
            ),
        });
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: plain_js(BOOL, None),
        });
        table.insert(TypeDescriptor {
            id: MAP_TY,
            name: None,
            kind: TypeKind::Opaque,
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: plain_js(MAP_TY, None),
        });
        table.insert(TypeDescriptor {
            id: MUT_REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(MUT_REF_U32)
            },
        });
        table.insert(TypeDescriptor {
            id: SLOT_TY,
            name: None,
            kind: TypeKind::Opaque,
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: plain_js(SLOT_TY, None),
        });
        table
    }

    fn tier1_meta() -> NativeMapMeta {
        NativeMapMeta {
            map_ty: MAP_TY,
            key_ty: U32,
            storage: NativeMapStorage::Tier1Map {
                val_ty: U32,
                layout: Tier1Layout {
                    key: Tier1KeyKind::U32,
                    val: Tier1ValKind::Typed(TypedArrayKind::U8),
                    key_is_bool: false,
                },
            },
            checks_hash_capacity: false,
        }
    }

    fn unboxed_js_map_meta() -> NativeMapMeta {
        NativeMapMeta {
            map_ty: MAP_TY,
            key_ty: U32,
            storage: NativeMapStorage::JsMap {
                val_ty: U32,
                unboxed_values: true,
                preserve_key: false,
                is_btree_str: false,
            },
            checks_hash_capacity: false,
        }
    }

    fn direct_key(val: ValueId) -> NativeMapKey {
        NativeMapKey::Direct {
            val,
            is_bool: false,
        }
    }

    fn test_item(hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: hash,
            },
            instantiation: 0,
        }
    }

    fn make_sig(args: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: u16::try_from(args.len()).unwrap(),
                ..AbiSignature::default()
            },
            arguments: args,
            result,
        }
    }

    fn native_map_carriers() -> CarrierPolicy {
        CarrierPolicy::BASELINE.with(Carrier::NativeMap)
    }

    fn probe_op(meta: NativeMapMeta, map: ValueId, key: ValueId) -> OpKind {
        OpKind::NativeMap(Box::new(NativeMapOp {
            meta,
            action: NativeMapAction::Probe {
                map,
                key: direct_key(key),
            },
        }))
    }

    fn slot_ref_op(meta: NativeMapMeta, map: ValueId, slot: ValueId, mutable: bool) -> OpKind {
        OpKind::NativeMap(Box::new(NativeMapOp {
            meta,
            action: NativeMapAction::SlotReadRef { map, slot, mutable },
        }))
    }

    #[test]
    fn multi_edge_switch_to_same_target_does_not_fold_deref_or_store_through() {
        let table = make_table();
        let meta = tier1_meta();
        let sig = make_sig(vec![MAP_TY, U32, U32, U32, U32], U32);
        let mut b = FuncBuilder::new(test_item(1), sig);
        let map = b.param(MAP_TY, O);
        let k1 = b.param(U32, O);
        let k2 = b.param(U32, O);
        let new_val = b.param(U32, O);
        let scrut = b.param(U32, O);

        let bb0 = FuncBuilder::ENTRY;
        let bb1 = b.block();
        let slot1 = b.op_with_carrier(bb0, probe_op(meta, map, k1), SLOT_TY, Carrier::NativeMap, O);
        let slot2 = b.op_with_carrier(bb0, probe_op(meta, map, k2), SLOT_TY, Carrier::NativeMap, O);
        let ref1 = b.op(bb0, slot_ref_op(meta, map, slot1, true), MUT_REF_U32, O);
        let ref2 = b.op(bb0, slot_ref_op(meta, map, slot2, true), MUT_REF_U32, O);

        // Two edges from the SAME block `bb0` into `bb1` carrying different `SlotReadRef` args.
        b.terminate(
            bb0,
            RTerm::Switch {
                scrut,
                scrut_ty: U32,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget {
                        block: bb1,
                        args: vec![ref1],
                    },
                }],
                default: BlockTarget {
                    block: bb1,
                    args: vec![ref2],
                },
            },
        );

        let p = b.block_param(bb1, MUT_REF_U32, O);
        let read = b.op(bb1, OpKind::Deref(p), U32, O);
        b.effect(bb1, OpKind::StoreThrough { ptr: p, v: new_val }, O);
        b.terminate(bb1, RTerm::Return(Some(read)));

        let mut func = b.finish();
        func.verify_carriers(&table, native_map_carriers())
            .expect("pre-fold IR must verify");

        assert!(
            !fold_native_map_slot_refs(&mut func, &table),
            "multi-edge Switch to the same target must not fold Deref or StoreThrough"
        );
        assert!(matches!(func.blocks[bb1].plain_ops[0].kind, OpKind::Deref(v) if v == p));
        assert!(matches!(
            func.blocks[bb1].plain_ops[1].kind,
            OpKind::StoreThrough { ptr, v } if ptr == p && v == new_val
        ));
        func.verify_carriers(&table, native_map_carriers())
            .expect("post-fold IR must verify");
    }

    #[test]
    fn backedge_to_entry_block_does_not_treat_block_0_as_single_pred() {
        let table = make_table();
        let meta = tier1_meta();
        let sig = make_sig(vec![MUT_REF_U32, MAP_TY, U32, U32, BOOL], U32);
        let mut b = FuncBuilder::new(test_item(2), sig);
        let p = b.param(MUT_REF_U32, O);
        let map = b.param(MAP_TY, O);
        let key = b.param(U32, O);
        let new_val = b.param(U32, O);
        let cond = b.param(BOOL, O);

        let bb0 = FuncBuilder::ENTRY;
        let bb1 = b.block();
        let bb_exit = b.block();

        let read = b.op(bb0, OpKind::Deref(p), U32, O);
        b.effect(bb0, OpKind::StoreThrough { ptr: p, v: new_val }, O);
        b.terminate(bb0, RTerm::Goto(BlockTarget::bare(bb1)));

        // Single CFG backedge targeting entry block `bb0` carrying a `SlotReadRef`.
        let slot = b.op_with_carrier(
            bb1,
            probe_op(meta, map, key),
            SLOT_TY,
            Carrier::NativeMap,
            O,
        );
        let slot_ref = b.op(bb1, slot_ref_op(meta, map, slot, true), MUT_REF_U32, O);
        b.terminate(
            bb1,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: bb0,
                        args: vec![slot_ref, map, key, new_val, cond],
                    },
                }],
                default: BlockTarget::bare(bb_exit),
            },
        );
        b.terminate(bb_exit, RTerm::Return(Some(read)));

        let mut func = b.finish();
        func.verify_carriers(&table, native_map_carriers())
            .expect("pre-fold IR must verify");

        assert!(
            !fold_native_map_slot_refs(&mut func, &table),
            "backedge to entry block 0 must not fold entry-param Deref or StoreThrough"
        );
        assert!(matches!(func.blocks[bb0].plain_ops[0].kind, OpKind::Deref(v) if v == p));
        assert!(matches!(
            func.blocks[bb0].plain_ops[1].kind,
            OpKind::StoreThrough { ptr, v } if ptr == p && v == new_val
        ));
        func.verify_carriers(&table, native_map_carriers())
            .expect("post-fold IR must verify");
    }

    #[test]
    fn single_edge_propagates_and_folds_deref_and_slot_write_val() {
        let table = make_table();
        let meta = tier1_meta();
        let sig = make_sig(vec![MAP_TY, U32, U32], U32);
        let mut b = FuncBuilder::new(test_item(3), sig);
        let map = b.param(MAP_TY, O);
        let key = b.param(U32, O);
        let new_val = b.param(U32, O);

        let bb0 = FuncBuilder::ENTRY;
        let bb1 = b.block();
        let slot = b.op_with_carrier(
            bb0,
            probe_op(meta, map, key),
            SLOT_TY,
            Carrier::NativeMap,
            O,
        );
        let slot_ref = b.op(bb0, slot_ref_op(meta, map, slot, true), MUT_REF_U32, O);
        b.terminate(
            bb0,
            RTerm::Goto(BlockTarget {
                block: bb1,
                args: vec![slot_ref],
            }),
        );

        let p = b.block_param(bb1, MUT_REF_U32, O);
        let read = b.op(bb1, OpKind::Deref(p), U32, O);
        b.effect(bb1, OpKind::StoreThrough { ptr: p, v: new_val }, O);
        b.terminate(bb1, RTerm::Return(Some(read)));

        let mut func = b.finish();
        func.verify_carriers(&table, native_map_carriers())
            .expect("pre-fold IR must verify");

        assert!(fold_native_map_slot_refs(&mut func, &table));
        assert!(matches!(
            &func.blocks[bb1].plain_ops[0].kind,
            OpKind::NativeMap(op)
                if matches!(op.action, NativeMapAction::SlotReadVal { map: m, slot: s } if m == map && s == slot)
        ));
        assert!(matches!(
            &func.blocks[bb1].plain_ops[1].kind,
            OpKind::NativeMap(op)
                if matches!(op.action, NativeMapAction::SlotWriteVal { map: m, slot: s, val } if m == map && s == slot && val == new_val)
        ));
        func.verify_carriers(&table, native_map_carriers())
            .expect("post-fold IR must verify");
    }

    #[test]
    fn single_edge_folds_unboxed_tier2_store_through_to_insert() {
        let table = make_table();
        let meta = unboxed_js_map_meta();
        let sig = make_sig(vec![MAP_TY, U32, U32], U32);
        let mut b = FuncBuilder::new(test_item(4), sig);
        let map = b.param(MAP_TY, O);
        let key = b.param(U32, O);
        let new_val = b.param(U32, O);

        let bb0 = FuncBuilder::ENTRY;
        let bb1 = b.block();
        let slot = b.op_with_carrier(
            bb0,
            probe_op(meta, map, key),
            SLOT_TY,
            Carrier::NativeMap,
            O,
        );
        let slot_ref = b.op(bb0, slot_ref_op(meta, map, slot, true), MUT_REF_U32, O);
        b.terminate(
            bb0,
            RTerm::Goto(BlockTarget {
                block: bb1,
                args: vec![slot_ref],
            }),
        );

        let p = b.block_param(bb1, MUT_REF_U32, O);
        let read = b.op(bb1, OpKind::Deref(p), U32, O);
        b.effect(bb1, OpKind::StoreThrough { ptr: p, v: new_val }, O);
        b.terminate(bb1, RTerm::Return(Some(read)));

        let mut func = b.finish();
        func.verify_carriers(&table, native_map_carriers())
            .expect("pre-fold IR must verify");

        assert!(fold_native_map_slot_refs(&mut func, &table));
        assert!(matches!(
            &func.blocks[bb1].plain_ops[0].kind,
            OpKind::NativeMap(op)
                if matches!(op.action, NativeMapAction::SlotReadVal { map: m, slot: s } if m == map && s == slot)
        ));
        assert!(matches!(
            &func.blocks[bb1].plain_ops[1].kind,
            OpKind::NativeMap(op)
                if matches!(&op.action, NativeMapAction::Insert { map: m, key: k, val } if *m == map && k.primary_val() == key && *val == new_val)
        ));
        func.verify_carriers(&table, native_map_carriers())
            .expect("post-fold IR must verify");
    }

    #[test]
    fn run_verified_uses_decision_and_preserves_native_map_policy() {
        use mires_jir_ssa::repr::PreAbi;

        let table = make_table();
        let interns = Interns {
            types: table,
            ..Interns::default()
        };
        let meta = unboxed_js_map_meta();
        let sig = make_sig(vec![MAP_TY, U32, U32], U32);
        let mut b = FuncBuilder::new(test_item(5), sig);
        let map = b.param(MAP_TY, O);
        let key = b.param(U32, O);
        let new_val = b.param(U32, O);
        let bb0 = FuncBuilder::ENTRY;
        let slot = b.op_with_carrier(
            bb0,
            probe_op(meta, map, key),
            SLOT_TY,
            Carrier::NativeMap,
            O,
        );
        let slot_ref = b.op(bb0, slot_ref_op(meta, map, slot, true), MUT_REF_U32, O);
        let read = b.op(bb0, OpKind::Deref(slot_ref), U32, O);
        b.effect(
            bb0,
            OpKind::StoreThrough {
                ptr: slot_ref,
                v: new_val,
            },
            O,
        );
        b.terminate(bb0, RTerm::Return(Some(read)));

        let vf: VerifiedFunc<PreAbi> = b
            .finish()
            .into_verified_carriers_with_interns(&interns, native_map_carriers())
            .expect("pre-fold verified");
        let (vf, changed) = run_verified(vf, &interns).expect("first pass commits");
        assert!(changed);
        assert_eq!(vf.carrier_policy(), native_map_carriers());

        // Second pass returns `Decision::Skip(false)` and leaves `FuncMut` clean.
        let (vf2, changed2) = run_verified(vf, &interns).expect("second pass skips cleanly");
        assert!(!changed2);
        assert_eq!(vf2.carrier_policy(), native_map_carriers());
    }
}
