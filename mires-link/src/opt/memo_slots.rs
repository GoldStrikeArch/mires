//! Per-function dead React memo-cache slot elimination and compaction.
//!
//! Recognizes local non-escaping slot arrays allocated by `react/compiler-runtime`'s `c(N)`
//! (`HostPayload::Extern`), identifies slots in `0..N` that are never read by any reachable
//! `HostIntrinsic::SlotGet`, deletes dead `HostIntrinsic::SlotSet` writes, densely compacts live
//! slots to `0..K`, updates `c(N)` to `c(K)`, and removes `c(0)` completely when all slots are
//! dead.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::bitset::BitSet;
use mires_marker_abi::descriptor::{BindingRoot, Descriptor, JsOp, ReturnKind};
use mires_marker_abi::host::{HostIntrinsic, HOST_PREFIX};
use mires_object::index_vec::IndexVec;

use crate::jir::interns::Interns;
use crate::jir::origin::OriginId;
use crate::jir::repr::{
    Carrier, Defs, Func, FuncMut, Op, OpKind, OpLoc, OpSlotKind, RBlockId, RCallee, RTerm, Root,
    ValueId,
};
use crate::jir::semantic::{ConstTree, DropGlue, HostPayload};
use crate::jir::types::{IntWidth, TypeKind, TypeTable};

const MAX_MEMO_SLOTS: usize = 4096;

/// Recognizes a call to `react/compiler-runtime`'s `c(size)` (`useMemoCache`).
pub(crate) fn is_memo_cache_alloc(op: &Op, interns: &Interns) -> Option<ValueId> {
    let OpKind::Call { args, semantic, .. } = &op.kind else {
        return None;
    };
    let &[size_arg] = args.as_slice() else {
        return None;
    };
    let Some(HostPayload::Extern(bytes_id)) = semantic.host_payload() else {
        return None;
    };
    let text = std::str::from_utf8(interns.bytes(*bytes_id)?).ok()?;
    let desc = Descriptor::decode(text).ok()?;
    let JsOp::Call {
        root: BindingRoot::Module(spec),
        return_kind: ReturnKind::Plain,
        variadic: false,
    } = desc.op
    else {
        return None;
    };
    (spec.as_str() == "react/compiler-runtime" && desc.name == "c").then_some(size_arg)
}

/// Classifies a `mires.host.*` marker call.
pub(crate) fn call_host_intrinsic(op: &Op, interns: &Interns) -> Option<HostIntrinsic> {
    let OpKind::Call {
        callee, semantic, ..
    } = &op.kind
    else {
        return None;
    };
    match semantic.host_payload() {
        Some(HostPayload::Marker { section, .. }) => interns
            .str(*section)?
            .strip_prefix(HOST_PREFIX)
            .and_then(HostIntrinsic::from_host_marker),
        None => {
            let RCallee::Direct { link_name, .. } = callee else {
                return None;
            };
            interns
                .str(*link_name)?
                .strip_prefix(HOST_PREFIX)
                .and_then(HostIntrinsic::from_host_marker)
        }
        _ => None,
    }
}

fn const_u32_of(
    func: &Func,
    table: &TypeTable,
    defs: &Defs,
    mut v: ValueId,
) -> Option<(usize, mires_object::jir::semantic::TypeId, IntWidth)> {
    for _ in 0..8 {
        let loc = defs.op_loc(v)?;
        let op = func.plain_op(loc)?;
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, width }) => {
                let ty = func.values[v].ty;
                if matches!(
                    table.get(ty).map(|d| &d.kind),
                    Some(TypeKind::Integer { .. })
                ) {
                    let n = usize::try_from(*bits).ok()?;
                    return Some((n, ty, *width));
                }
                return None;
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return None,
        }
    }
    None
}

struct MemoUseIndex {
    defs: Defs,
    use_sites: IndexVec<ValueId, Vec<OpLoc>>,
    use_count: IndexVec<ValueId, u32>,
    term_uses: BitSet<ValueId>,
}

struct MemoPlan {
    site: OpLoc,
    size_ty: mires_object::jir::semantic::TypeId,
    size_width: IntWidth,
    old_n: usize,
    remap: Vec<Option<usize>>,
    new_k: usize,
    slot_gets: Vec<(
        RBlockId,
        usize,
        usize,
        mires_object::jir::semantic::TypeId,
        IntWidth,
    )>,
    slot_sets: Vec<(
        RBlockId,
        usize,
        usize,
        mires_object::jir::semantic::TypeId,
        IntWidth,
    )>,
    alias_ops: Vec<(RBlockId, usize)>,
    noop_drops: Vec<(RBlockId, usize)>,
}

/// Eliminates dead (never-read) memo-cache slots, compacts surviving slots densely to `0..K`,
/// updates `c(N)` to `c(K)`, and removes `c(0)` completely when `K == 0`.
#[cfg(test)]
pub(crate) fn run(func: &mut Func, table: &TypeTable, interns: &Interns) -> bool {
    let (changed, _) = FuncMut::track(func, |fm| run_tracked(fm, table, interns));
    changed
}

/// Dirty-tracking [`FuncMut`] entry point for memo-cache slot compaction.
pub(crate) fn run_tracked(func: &mut FuncMut<'_>, table: &TypeTable, interns: &Interns) -> bool {
    let allocs = collect_memo_allocs(func, interns);
    if allocs.is_empty() {
        return false;
    }

    let index = build_memo_use_index(func);
    let mut plans: Vec<MemoPlan> = Vec::new();
    for (site, size_arg, arr_root) in allocs {
        if let Some(plan) =
            plan_memo_compaction(func, table, interns, &index, site, size_arg, arr_root)
        {
            plans.push(plan);
        }
    }

    if plans.is_empty() {
        return false;
    }

    apply_memo_plans(func.raw_mut(), table, plans);
    true
}

fn collect_memo_allocs(func: &Func, interns: &Interns) -> Vec<(OpLoc, ValueId, ValueId)> {
    let mut allocs = Vec::new();
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let Some(size_arg) = is_memo_cache_alloc(op, interns) {
                if let Some(res) = op.result {
                    allocs.push((OpLoc::plain(bi, oi), size_arg, res));
                }
            }
        }
        if let Some(inv) = block.invoke_op() {
            if let Some(size_arg) = is_memo_cache_alloc(inv, interns) {
                if let Some(res) = inv.result {
                    allocs.push((OpLoc::invoke(bi), size_arg, res));
                }
            }
        }
    }
    allocs
}

fn build_memo_use_index(func: &Func) -> MemoUseIndex {
    let n_values = func.values.len();
    let defs = Defs::compute(func);
    let mut use_sites: IndexVec<ValueId, Vec<OpLoc>> = IndexVec::from_elem(Vec::new(), n_values);
    let mut use_count: IndexVec<ValueId, u32> = IndexVec::from_elem(0, n_values);
    let mut term_uses: BitSet<ValueId> = BitSet::with_capacity(n_values);
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            let loc = OpLoc::plain(bi, oi);
            op.kind.for_each_use(|v| {
                use_count[v] = use_count[v].saturating_add(1);
                let list = &mut use_sites[v];
                if list.last().copied() != Some(loc) {
                    list.push(loc);
                }
            });
        }
        if let Some(inv) = block.invoke_op() {
            let loc = OpLoc::invoke(bi);
            inv.kind.for_each_use(|v| {
                use_count[v] = use_count[v].saturating_add(1);
                let list = &mut use_sites[v];
                if list.last().copied() != Some(loc) {
                    list.push(loc);
                }
            });
        }
        block.term.for_each_use(|v| {
            term_uses.insert(v);
            use_count[v] = use_count[v].saturating_add(1);
        });
    }
    MemoUseIndex {
        defs,
        use_sites,
        use_count,
        term_uses,
    }
}

fn plan_memo_compaction(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    index: &MemoUseIndex,
    site: OpLoc,
    size_arg: ValueId,
    arr_root: ValueId,
) -> Option<MemoPlan> {
    let (old_n, size_ty, size_width) = const_u32_of(func, table, &index.defs, size_arg)?;
    if old_n == 0 || old_n > MAX_MEMO_SLOTS {
        return None;
    }

    let mut aliases: BTreeSet<ValueId> = BTreeSet::from([arr_root]);
    let mut queue: Vec<ValueId> = vec![arr_root];
    let mut read_slots = vec![false; old_n];
    let mut slot_gets = Vec::new();
    let mut slot_sets = Vec::new();
    let mut alias_ops = Vec::new();
    let mut noop_drops = Vec::new();

    while let Some(val) = queue.pop() {
        if index.term_uses.contains(val) {
            return None;
        }
        for &loc in &index.use_sites[val] {
            // Reject any use inside an `Invoke` op (conservative fail-closed).
            let oi = loc.plain_index()?;
            let bi = loc.block;
            let op = func.plain_op(loc)?;
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) if *src == val => {
                    let res = op.result?;
                    alias_ops.push((bi, oi));
                    if aliases.insert(res) {
                        queue.push(res);
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let res = op.result?;
                    let ok_transparent = table
                        .transparent_field(func.values[res].ty)
                        .and_then(|tf| fields.get(tf.field.as_usize()))
                        .is_some_and(|&f| f == val)
                        && fields.iter().enumerate().all(|(fi, &f)| {
                            table
                                .transparent_field(func.values[res].ty)
                                .is_some_and(|tf| tf.field.as_usize() == fi)
                                || f != val
                        });
                    if !ok_transparent {
                        return None;
                    }
                    alias_ops.push((bi, oi));
                    if aliases.insert(res) {
                        queue.push(res);
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == val => {
                    let res = op.result?;
                    let ok_transparent = table
                        .transparent_field(func.values[*base].ty)
                        .is_some_and(|tf| tf.field.as_u32() == *field);
                    if !ok_transparent {
                        return None;
                    }
                    alias_ops.push((bi, oi));
                    if aliases.insert(res) {
                        queue.push(res);
                    }
                }
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == val && path.is_empty() => {
                    noop_drops.push((bi, oi));
                }
                OpKind::Call { args, .. } => match call_host_intrinsic(op, interns) {
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                        if args.as_slice() == [val] =>
                    {
                        let res = op.result?;
                        alias_ops.push((bi, oi));
                        if aliases.insert(res) {
                            queue.push(res);
                        }
                    }
                    Some(HostIntrinsic::SlotGet) if args.len() == 2 && args[0] == val => {
                        if args[1] == val {
                            return None;
                        }
                        let (idx, idx_ty, idx_bytes) =
                            const_u32_of(func, table, &index.defs, args[1])?;
                        if idx >= old_n {
                            return None;
                        }
                        read_slots[idx] = true;
                        slot_gets.push((bi, oi, idx, idx_ty, idx_bytes));
                    }
                    Some(HostIntrinsic::SlotSet) if args.len() == 3 && args[0] == val => {
                        // Refuse storing the memo cache array inside itself or using it as an
                        // index, and refuse live non-ZST results from `SlotSet`.
                        if args[1] == val
                            || aliases.contains(&args[2])
                            || op.result.is_some_and(|r| {
                                index.use_count[r] > 0 && !table.is_zst(func.values[r].ty)
                            })
                        {
                            return None;
                        }
                        let (idx, idx_ty, idx_bytes) =
                            const_u32_of(func, table, &index.defs, args[1])?;
                        if idx >= old_n {
                            return None;
                        }
                        slot_sets.push((bi, oi, idx, idx_ty, idx_bytes));
                    }
                    _ => return None,
                },
                _ => return None,
            }
        }
    }

    // Re-check that no `SlotSet` stored an alias added later in the BFS.
    if slot_sets.iter().any(|&(bi, oi, _, _, _)| {
        matches!(
            &func.blocks[bi].plain_ops[oi].kind,
            OpKind::Call { args, .. } if args.get(2).is_some_and(|v| aliases.contains(v))
        )
    }) {
        return None;
    }

    let mut remap = vec![None; old_n];
    let mut new_k = 0usize;
    for (old_idx, &is_read) in read_slots.iter().enumerate() {
        if is_read {
            remap[old_idx] = Some(new_k);
            new_k += 1;
        }
    }
    if new_k == old_n {
        return None;
    }
    Some(MemoPlan {
        site,
        size_ty,
        size_width,
        old_n,
        remap,
        new_k,
        slot_gets,
        slot_sets,
        alias_ops,
        noop_drops,
    })
}

fn apply_memo_plans(func: &mut Func, table: &TypeTable, plans: Vec<MemoPlan>) {
    // Apply all plans cleanly per block so op indices never shift while rewriting.
    enum OpEdit {
        Delete,
        ReplaceUnit,
        ReplaceDummyScalar(IntWidth),
        RewriteArgConst {
            arg_pos: usize,
            new_bits: u128,
            ty: mires_object::jir::semantic::TypeId,
            width: IntWidth,
        },
    }

    let mut plain_edits: BTreeMap<RBlockId, BTreeMap<usize, OpEdit>> = BTreeMap::new();
    let mut invoke_elide: BTreeMap<RBlockId, Option<(ValueId, OriginId, IntWidth)>> =
        BTreeMap::new();
    let mut invoke_resize: BTreeMap<
        RBlockId,
        (u128, mires_object::jir::semantic::TypeId, IntWidth),
    > = BTreeMap::new();

    for plan in plans {
        if plan.new_k == 0 {
            for (bi, oi, _, _, _) in plan.slot_sets {
                let is_zst_res = func.blocks[bi].plain_ops[oi]
                    .result
                    .is_some_and(|r| table.is_zst(func.values[r].ty));
                plain_edits.entry(bi).or_default().insert(
                    oi,
                    if is_zst_res {
                        OpEdit::ReplaceUnit
                    } else {
                        OpEdit::Delete
                    },
                );
            }
            for (bi, oi) in plan.noop_drops {
                plain_edits
                    .entry(bi)
                    .or_default()
                    .insert(oi, OpEdit::Delete);
            }
            // Leave pure `alias_ops` in place for `dce` to sweep once `c(N)` becomes a dead
            // pure constant, preserving SSA value-definition completeness before value compaction.
            let _ = plan.alias_ops;
            match plan.site.slot.kind() {
                OpSlotKind::Plain(oi) => {
                    let bi = plan.site.block;
                    let edit = match func.blocks[bi].plain_ops[oi].result {
                        None => OpEdit::Delete,
                        Some(res) => {
                            let width = table
                                .get(func.values[res].ty)
                                .and_then(|d| d.layout.size())
                                .and_then(|s| u8::try_from(s).ok())
                                .and_then(IntWidth::from_bytes)
                                .unwrap_or(IntWidth::W32);
                            OpEdit::ReplaceDummyScalar(width)
                        }
                    };
                    plain_edits.entry(bi).or_default().insert(oi, edit);
                }
                OpSlotKind::Invoke => {
                    let bi = plan.site.block;
                    let def = func.blocks[bi].invoke_op().and_then(|inv| {
                        let res = inv.result?;
                        let width = table
                            .get(func.values[res].ty)
                            .and_then(|d| d.layout.size())
                            .and_then(|s| u8::try_from(s).ok())
                            .and_then(IntWidth::from_bytes)
                            .unwrap_or(IntWidth::W32);
                        Some((res, inv.origin, width))
                    });
                    invoke_elide.insert(bi, def);
                }
            }
            continue;
        }

        // `0 < new_k < old_n`: delete dead `SlotSet`s, remap live `SlotGet`/`SlotSet` indices,
        // and shrink `c(old_n)` -> `c(new_k)`.
        for (bi, oi, old_idx, idx_ty, idx_width) in plan.slot_sets {
            match plan.remap[old_idx] {
                None => {
                    let is_zst_res = func.blocks[bi].plain_ops[oi]
                        .result
                        .is_some_and(|r| table.is_zst(func.values[r].ty));
                    plain_edits.entry(bi).or_default().insert(
                        oi,
                        if is_zst_res {
                            OpEdit::ReplaceUnit
                        } else {
                            OpEdit::Delete
                        },
                    );
                }
                Some(new_idx) if new_idx != old_idx => {
                    plain_edits.entry(bi).or_default().insert(
                        oi,
                        OpEdit::RewriteArgConst {
                            arg_pos: 1,
                            new_bits: new_idx as u128,
                            ty: idx_ty,
                            width: idx_width,
                        },
                    );
                }
                Some(_) => {}
            }
        }
        for (bi, oi, old_idx, idx_ty, idx_width) in plan.slot_gets {
            if let Some(new_idx) = plan.remap[old_idx] {
                if new_idx != old_idx {
                    plain_edits.entry(bi).or_default().insert(
                        oi,
                        OpEdit::RewriteArgConst {
                            arg_pos: 1,
                            new_bits: new_idx as u128,
                            ty: idx_ty,
                            width: idx_width,
                        },
                    );
                }
            }
        }
        if plan.new_k != plan.old_n {
            match plan.site.slot.kind() {
                OpSlotKind::Plain(oi) => {
                    plain_edits.entry(plan.site.block).or_default().insert(
                        oi,
                        OpEdit::RewriteArgConst {
                            arg_pos: 0,
                            new_bits: plan.new_k as u128,
                            ty: plan.size_ty,
                            width: plan.size_width,
                        },
                    );
                }
                OpSlotKind::Invoke => {
                    invoke_resize.insert(
                        plan.site.block,
                        (plan.new_k as u128, plan.size_ty, plan.size_width),
                    );
                }
            }
        }
    }

    for (bi, edits) in plain_edits {
        let old_ops = std::mem::take(&mut func.blocks[bi].plain_ops);
        let mut new_ops = Vec::with_capacity(old_ops.len() + edits.len());
        for (oi, mut op) in old_ops.into_iter().enumerate() {
            match edits.get(&oi) {
                None => new_ops.push(op),
                Some(OpEdit::Delete) => {}
                Some(OpEdit::ReplaceUnit) => {
                    op.kind = OpKind::Const(ConstTree::Unit);
                    new_ops.push(op);
                }
                Some(OpEdit::ReplaceDummyScalar(width)) => {
                    op.kind = OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: *width,
                    });
                    new_ops.push(op);
                }
                Some(OpEdit::RewriteArgConst {
                    arg_pos,
                    new_bits,
                    ty,
                    width,
                }) => {
                    let const_val = func.push_value(*ty, Carrier::Baseline, op.origin);
                    new_ops.push(Op {
                        result: Some(const_val),
                        origin: op.origin,
                        kind: OpKind::Const(ConstTree::Scalar {
                            bits: *new_bits,
                            width: *width,
                        }),
                    });
                    if let OpKind::Call { args, .. } = &mut op.kind {
                        args[*arg_pos] = const_val;
                    }
                    new_ops.push(op);
                }
            }
        }
        func.blocks[bi].plain_ops = new_ops;
    }

    for (bi, def) in invoke_elide {
        let target = match &func.blocks[bi].term {
            RTerm::Invoke { normal, .. } => normal.clone(),
            _ => continue,
        };
        if let Some((res, origin, width)) = def {
            func.blocks[bi].plain_ops.push(Op {
                result: Some(res),
                origin,
                kind: OpKind::Const(ConstTree::Scalar { bits: 0, width }),
            });
        }
        func.blocks[bi].term = RTerm::Goto(target);
    }

    for (bi, (new_bits, ty, width)) in invoke_resize {
        let origin = func.blocks[bi]
            .invoke_op()
            .map_or(mires_object::jir::origin::OriginId(0), |op| op.origin);
        let const_val = func.push_value(ty, Carrier::Baseline, origin);
        func.blocks[bi].plain_ops.push(Op {
            result: Some(const_val),
            origin,
            kind: OpKind::Const(ConstTree::Scalar {
                bits: new_bits,
                width,
            }),
        });
        if let Some(inv) = func.blocks[bi].term.invoke_op_mut() {
            if let crate::jir::repr::ThrowingOpMut::Call { args, .. } = inv.as_throwing_mut() {
                args[0] = const_val;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::origin::{CallerLocation, OriginId};
    use crate::jir::repr::{FuncBuilder, RCallee};
    use crate::jir::semantic::{
        AbiSignature, CallSemantic, DefinitionId, ItemId, Signature, TypeId,
    };
    use crate::jir::types::{
        AdtKind, FieldDescriptor, FieldIdx, FieldKey, IntFacts, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, StructMeta, TransparentField, TypeDescriptor,
    };
    use mires_marker_abi::descriptor::ModuleSpecifier;
    use mires_object::jir::StrId;

    const O: OriginId = OriginId(0);
    const UNIT: TypeId = TypeId(1);
    const U32: TypeId = TypeId(2);
    const JS_VAL: TypeId = TypeId(3);

    fn setup_interns() -> (Interns, mires_object::jir::BytesId, StrId, StrId, StrId) {
        let mut interns = Interns::new();
        let plain_js = |id: TypeId, int: Option<IntFacts>| JsFacts {
            shape: int.map_or(JsShape::Plain, JsShape::Int),
            ..JsFacts::plain(id)
        };
        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: plain_js(UNIT, None),
        });
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(
                U32,
                Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
            ),
        });
        interns.intern_type(TypeDescriptor {
            id: JS_VAL,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: U32,
                }),
                peeled: U32,
                ..plain_js(U32, None)
            },
        });
        let c_desc = Descriptor {
            op: JsOp::Call {
                root: BindingRoot::Module(ModuleSpecifier::new("react/compiler-runtime").unwrap()),
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "c".to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let c_bytes = interns.intern_bytes(
            c_desc
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .unwrap()
                .as_bytes(),
        );
        let s_get = interns.intern_str("mires.host.slotget");
        let s_set = interns.intern_str("mires.host.slotset");
        let s_dummy = interns.intern_str("dummy");
        (interns, c_bytes, s_get, s_set, s_dummy)
    }

    fn item_id(h: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: h,
            },
            instantiation: 0,
        }
    }

    fn assert_partial_memo_compaction(
        interns: &Interns,
        c_bytes: mires_object::jir::BytesId,
        s_get: StrId,
        s_set: StrId,
        s_dummy: StrId,
    ) {
        let table = &interns.types;
        // 1. Partial compaction: `c(4)` where only slots 1 and 3 are read -> compacted to `c(2)`
        //    with indices remapped 1 -> 0, 3 -> 1, and dead `SlotSet`s to slots 0 and 2 deleted.
        let mut b = FuncBuilder::new(
            item_id(10),
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL],
                result: JS_VAL,
            },
        );
        let e = FuncBuilder::ENTRY;
        let pv = b.param(JS_VAL, O);
        let n4 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let arr = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(1),
                    link_name: s_dummy,
                },
                args: vec![n4],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            O,
        );
        for slot in 0u128..4 {
            let idx = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: slot,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id(2),
                        link_name: s_dummy,
                    },
                    args: vec![arr, idx, pv],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_set,
                        def: DefinitionId {
                            crate_id: 0,
                            local_hash: 2,
                        },
                        helpers: Vec::new(),
                    }),
                },
                O,
            );
        }
        let idx1 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let _g1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(3),
                    link_name: s_dummy,
                },
                args: vec![arr, idx1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_get,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 3,
                    },
                    helpers: Vec::new(),
                }),
            },
            JS_VAL,
            O,
        );
        let idx3 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 3,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let g3 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(3),
                    link_name: s_dummy,
                },
                args: vec![arr, idx3],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_get,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 3,
                    },
                    helpers: Vec::new(),
                }),
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(g3)));
        let mut func = b.finish();
        func.verify(table).expect("pre compact verify");
        assert!(run(&mut func, table, interns));
        func.verify(table).expect("post compact verify");

        // Check `c(2)` and exact remapped SlotSet/SlotGet indices (0 and 1).
        let defs = Defs::compute(&func);
        let mut c_size = None;
        let mut set_indices = Vec::new();
        let mut get_indices = Vec::new();
        for op in &func.blocks[e].plain_ops {
            if let Some(sz) = is_memo_cache_alloc(op, interns) {
                c_size = const_u32_of(&func, table, &defs, sz).map(|t| t.0);
            } else if let OpKind::Call { args, .. } = &op.kind {
                match call_host_intrinsic(op, interns) {
                    Some(HostIntrinsic::SlotSet) => {
                        set_indices.push(const_u32_of(&func, table, &defs, args[1]).unwrap().0);
                    }
                    Some(HostIntrinsic::SlotGet) => {
                        get_indices.push(const_u32_of(&func, table, &defs, args[1]).unwrap().0);
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(c_size, Some(2));
        assert_eq!(set_indices, vec![0, 1]);
        assert_eq!(get_indices, vec![0, 1]);
    }

    fn assert_empty_memo_cache_removed(
        interns: &Interns,
        c_bytes: mires_object::jir::BytesId,
        s_set: StrId,
        s_dummy: StrId,
    ) {
        let table = &interns.types;
        // 2. All slots dead (`K == 0`): deletes all `SlotSet`s and `c(N)` completely!
        let mut b = FuncBuilder::new(
            item_id(11),
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL],
                result: JS_VAL,
            },
        );
        let e = FuncBuilder::ENTRY;
        let pv = b.param(JS_VAL, O);
        let n2 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let arr = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(1),
                    link_name: s_dummy,
                },
                args: vec![n2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            O,
        );
        let idx0 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(2),
                    link_name: s_dummy,
                },
                args: vec![arr, idx0, pv],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_set,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 2,
                    },
                    helpers: Vec::new(),
                }),
            },
            O,
        );
        b.terminate(e, RTerm::Return(Some(pv)));
        let mut func = b.finish();
        assert!(run(&mut func, table, interns));
        func.verify(table).expect("post K==0 verify");
        assert!(
            func.blocks[e]
                .plain_ops
                .iter()
                .all(|op| is_memo_cache_alloc(op, interns).is_none()
                    && call_host_intrinsic(op, interns).is_none()),
            "c(0) and dead SlotSet must be completely removed"
        );
    }

    #[test]
    fn compacts_dead_memo_slots_and_deletes_empty_cache_while_respecting_escapes() {
        let (interns, c_bytes, s_get, s_set, s_dummy) = setup_interns();
        assert_partial_memo_compaction(&interns, c_bytes, s_get, s_set, s_dummy);
        assert_empty_memo_cache_removed(&interns, c_bytes, s_set, s_dummy);

        // 3. Negative: escaping cache array returned to caller must NOT be touched!
        let table = &interns.types;
        let mut b = FuncBuilder::new(
            item_id(12),
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: JS_VAL,
            },
        );
        let e = FuncBuilder::ENTRY;
        let n2 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let arr = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(1),
                    link_name: s_dummy,
                },
                args: vec![n2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(arr)));
        let mut func = b.finish();
        assert!(
            !run(&mut func, table, &interns),
            "escaping c(N) must not change"
        );
    }
}
