//! Per-function dead React memo-cache slot elimination and compaction.
//!
//! Recognizes local non-escaping slot arrays allocated by `react/compiler-runtime`'s `c(N)`
//! (`HostPayload::Extern`), identifies slots in `0..N` that are never read by any reachable
//! `HostIntrinsic::SlotGet`, deletes dead `HostIntrinsic::SlotSet` writes, densely compacts live
//! slots to `0..K`, updates `c(N)` to `c(K)`, and removes `c(0)` completely when all slots are
//! dead.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{BindingRoot, Descriptor, JsOp, ReturnKind};
use mires_marker_abi::host::{HostIntrinsic, HOST_PREFIX};
use mires_object::index_vec::IndexVec;

use crate::jir::interns::Interns;
use crate::jir::origin::OriginId;
use crate::jir::repr::{Carrier, Func, Op, OpKind, RBlockId, RCallee, RTerm, Root, ValueId};
use crate::jir::semantic::{ConstTree, DropGlue, HostPayload};
use crate::jir::types::{TypeKind, TypeTable};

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
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> Option<(usize, mires_object::jir::semantic::TypeId, u8)> {
    for _ in 0..8 {
        let (bi, oi) = defs[v]?;
        let op = &func.blocks[bi].plain_ops[oi];
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                let ty = func.values[v].ty;
                if matches!(
                    table.get(ty).map(|d| &d.kind),
                    Some(TypeKind::Integer { .. })
                ) {
                    let n = usize::try_from(*bits).ok()?;
                    return Some((n, ty, *bytes));
                }
                return None;
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return None,
        }
    }
    None
}

enum AllocSite {
    Plain(RBlockId, usize),
    Invoke(RBlockId),
}

struct MemoPlan {
    site: AllocSite,
    size_ty: mires_object::jir::semantic::TypeId,
    size_bytes: u8,
    old_n: usize,
    remap: Vec<Option<usize>>,
    new_k: usize,
    slot_gets: Vec<(
        RBlockId,
        usize,
        usize,
        mires_object::jir::semantic::TypeId,
        u8,
    )>,
    slot_sets: Vec<(
        RBlockId,
        usize,
        usize,
        mires_object::jir::semantic::TypeId,
        u8,
    )>,
    alias_ops: Vec<(RBlockId, usize)>,
    noop_drops: Vec<(RBlockId, usize)>,
}

/// Eliminates dead (never-read) memo-cache slots, compacts surviving slots densely to `0..K`,
/// updates `c(N)` to `c(K)`, and removes `c(0)` completely when `K == 0`.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass non-escaping slot-array audit and index-compacting rewrite"
)]
pub(crate) fn run(func: &mut Func, table: &TypeTable, interns: &Interns) -> bool {
    let n_values = func.values.len();
    let mut allocs: Vec<(AllocSite, ValueId, ValueId)> = Vec::new();
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let Some(size_arg) = is_memo_cache_alloc(op, interns) {
                if let Some(res) = op.result {
                    allocs.push((AllocSite::Plain(bi, oi), size_arg, res));
                }
            }
        }
        if let Some(inv) = block.invoke_op() {
            if let Some(size_arg) = is_memo_cache_alloc(inv, interns) {
                if let Some(res) = inv.result {
                    allocs.push((AllocSite::Invoke(bi), size_arg, res));
                }
            }
        }
    }
    if allocs.is_empty() {
        return false;
    }

    let mut defs: IndexVec<ValueId, Option<(RBlockId, usize)>> =
        IndexVec::from_elem(None, n_values);
    let mut use_sites: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_values);
    let mut use_count: IndexVec<ValueId, u32> = IndexVec::from_elem(0, n_values);
    let mut term_uses: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let Some(res) = op.result {
                defs[res] = Some((bi, oi));
            }
            op.kind.for_each_use(|v| {
                use_count[v] = use_count[v].saturating_add(1);
                let list = &mut use_sites[v];
                if list.last().copied() != Some((bi, oi)) {
                    list.push((bi, oi));
                }
            });
        }
        if let Some(inv) = block.invoke_op() {
            let inv_idx = block.plain_ops.len();
            inv.kind.for_each_use(|v| {
                use_count[v] = use_count[v].saturating_add(1);
                let list = &mut use_sites[v];
                if list.last().copied() != Some((bi, inv_idx)) {
                    list.push((bi, inv_idx));
                }
            });
        }
        block.term.for_each_use(|v| {
            term_uses[v] = true;
            use_count[v] = use_count[v].saturating_add(1);
        });
    }

    let mut plans: Vec<MemoPlan> = Vec::new();
    for (site, size_arg, arr_root) in allocs {
        let Some((old_n, size_ty, size_bytes)) = const_u32_of(func, table, &defs, size_arg) else {
            continue;
        };
        if old_n == 0 || old_n > MAX_MEMO_SLOTS {
            continue;
        }

        let mut aliases: BTreeSet<ValueId> = BTreeSet::from([arr_root]);
        let mut queue: Vec<ValueId> = vec![arr_root];
        let mut read_slots = vec![false; old_n];
        let mut slot_gets = Vec::new();
        let mut slot_sets = Vec::new();
        let mut alias_ops = Vec::new();
        let mut noop_drops = Vec::new();
        let mut ok = true;

        while let Some(val) = queue.pop() {
            if term_uses[val] {
                ok = false;
                break;
            }
            for &(bi, oi) in &use_sites[val] {
                let block = &func.blocks[bi];
                // Reject any use inside an `Invoke` op (conservative fail-closed).
                let Some(op) = block.plain_ops.get(oi) else {
                    ok = false;
                    break;
                };
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == val => {
                        let Some(res) = op.result else {
                            ok = false;
                            break;
                        };
                        alias_ops.push((bi, oi));
                        if aliases.insert(res) {
                            queue.push(res);
                        }
                    }
                    OpKind::Aggregate { fields, .. } => {
                        let Some(res) = op.result else {
                            ok = false;
                            break;
                        };
                        let ok_transparent = table
                            .transparent_field(func.values[res].ty)
                            .and_then(|tf| fields.get(tf.field as usize))
                            .is_some_and(|&f| f == val)
                            && fields.iter().enumerate().all(|(fi, &f)| {
                                table
                                    .transparent_field(func.values[res].ty)
                                    .is_some_and(|tf| tf.field as usize == fi)
                                    || f != val
                            });
                        if !ok_transparent {
                            ok = false;
                            break;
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
                        let Some(res) = op.result else {
                            ok = false;
                            break;
                        };
                        let ok_transparent = table
                            .transparent_field(func.values[*base].ty)
                            .is_some_and(|tf| tf.field == *field);
                        if !ok_transparent {
                            ok = false;
                            break;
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
                            let Some(res) = op.result else {
                                ok = false;
                                break;
                            };
                            alias_ops.push((bi, oi));
                            if aliases.insert(res) {
                                queue.push(res);
                            }
                        }
                        Some(HostIntrinsic::SlotGet) if args.len() == 2 && args[0] == val => {
                            if args[1] == val {
                                ok = false;
                                break;
                            }
                            let Some((idx, idx_ty, idx_bytes)) =
                                const_u32_of(func, table, &defs, args[1])
                            else {
                                ok = false;
                                break;
                            };
                            if idx >= old_n {
                                ok = false;
                                break;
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
                                    use_count[r] > 0 && !table.is_zst(func.values[r].ty)
                                })
                            {
                                ok = false;
                                break;
                            }
                            let Some((idx, idx_ty, idx_bytes)) =
                                const_u32_of(func, table, &defs, args[1])
                            else {
                                ok = false;
                                break;
                            };
                            if idx >= old_n {
                                ok = false;
                                break;
                            }
                            slot_sets.push((bi, oi, idx, idx_ty, idx_bytes));
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    },
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                break;
            }
        }

        if !ok {
            continue;
        }
        // Re-check that no `SlotSet` stored an alias added later in the BFS.
        if slot_sets.iter().any(|&(bi, oi, _, _, _)| {
            matches!(
                &func.blocks[bi].plain_ops[oi].kind,
                OpKind::Call { args, .. } if args.get(2).is_some_and(|v| aliases.contains(v))
            )
        }) {
            continue;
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
            continue;
        }
        plans.push(MemoPlan {
            site,
            size_ty,
            size_bytes,
            old_n,
            remap,
            new_k,
            slot_gets,
            slot_sets,
            alias_ops,
            noop_drops,
        });
    }

    if plans.is_empty() {
        return false;
    }

    // Apply all plans cleanly per block so op indices never shift while rewriting.
    enum OpEdit {
        Delete,
        ReplaceUnit,
        ReplaceDummyScalar(u8),
        RewriteArgConst {
            arg_pos: usize,
            new_bits: u128,
            ty: mires_object::jir::semantic::TypeId,
            bytes: u8,
        },
    }

    let mut plain_edits: BTreeMap<RBlockId, BTreeMap<usize, OpEdit>> = BTreeMap::new();
    let mut invoke_elide: BTreeMap<RBlockId, Option<(ValueId, OriginId, u8)>> = BTreeMap::new();
    let mut invoke_resize: BTreeMap<RBlockId, (u128, mires_object::jir::semantic::TypeId, u8)> =
        BTreeMap::new();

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
            match plan.site {
                AllocSite::Plain(bi, oi) => {
                    let edit = match func.blocks[bi].plain_ops[oi].result {
                        None => OpEdit::Delete,
                        Some(res) => {
                            let bytes = table
                                .get(func.values[res].ty)
                                .and_then(|d| d.layout.size())
                                .and_then(|s| u8::try_from(s).ok())
                                .filter(|&s| matches!(s, 1 | 2 | 4 | 8 | 16))
                                .unwrap_or(4);
                            OpEdit::ReplaceDummyScalar(bytes)
                        }
                    };
                    plain_edits.entry(bi).or_default().insert(oi, edit);
                }
                AllocSite::Invoke(bi) => {
                    let def = func.blocks[bi].invoke_op().and_then(|inv| {
                        let res = inv.result?;
                        let bytes = table
                            .get(func.values[res].ty)
                            .and_then(|d| d.layout.size())
                            .and_then(|s| u8::try_from(s).ok())
                            .filter(|&s| matches!(s, 1 | 2 | 4 | 8 | 16))
                            .unwrap_or(4);
                        Some((res, inv.origin, bytes))
                    });
                    invoke_elide.insert(bi, def);
                }
            }
            continue;
        }

        // `0 < new_k < old_n`: delete dead `SlotSet`s, remap live `SlotGet`/`SlotSet` indices,
        // and shrink `c(old_n)` -> `c(new_k)`.
        for (bi, oi, old_idx, idx_ty, idx_bytes) in plan.slot_sets {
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
                            bytes: idx_bytes,
                        },
                    );
                }
                Some(_) => {}
            }
        }
        for (bi, oi, old_idx, idx_ty, idx_bytes) in plan.slot_gets {
            if let Some(new_idx) = plan.remap[old_idx] {
                if new_idx != old_idx {
                    plain_edits.entry(bi).or_default().insert(
                        oi,
                        OpEdit::RewriteArgConst {
                            arg_pos: 1,
                            new_bits: new_idx as u128,
                            ty: idx_ty,
                            bytes: idx_bytes,
                        },
                    );
                }
            }
        }
        if plan.new_k != plan.old_n {
            match plan.site {
                AllocSite::Plain(bi, oi) => {
                    plain_edits.entry(bi).or_default().insert(
                        oi,
                        OpEdit::RewriteArgConst {
                            arg_pos: 0,
                            new_bits: plan.new_k as u128,
                            ty: plan.size_ty,
                            bytes: plan.size_bytes,
                        },
                    );
                }
                AllocSite::Invoke(bi) => {
                    invoke_resize.insert(bi, (plan.new_k as u128, plan.size_ty, plan.size_bytes));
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
                Some(OpEdit::ReplaceDummyScalar(bytes)) => {
                    op.kind = OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        bytes: *bytes,
                    });
                    new_ops.push(op);
                }
                Some(OpEdit::RewriteArgConst {
                    arg_pos,
                    new_bits,
                    ty,
                    bytes,
                }) => {
                    let const_val = func.push_value(*ty, Carrier::Baseline, op.origin);
                    new_ops.push(Op {
                        result: Some(const_val),
                        origin: op.origin,
                        kind: OpKind::Const(ConstTree::Scalar {
                            bits: *new_bits,
                            bytes: *bytes,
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
        if let Some((res, origin, bytes)) = def {
            func.blocks[bi].plain_ops.push(Op {
                result: Some(res),
                origin,
                kind: OpKind::Const(ConstTree::Scalar { bits: 0, bytes }),
            });
        }
        func.blocks[bi].term = RTerm::Goto(target);
    }

    for (bi, (new_bits, ty, bytes)) in invoke_resize {
        let origin = func.blocks[bi]
            .invoke_op()
            .map_or(mires_object::jir::origin::OriginId(0), |op| op.origin);
        let const_val = func.push_value(ty, Carrier::Baseline, origin);
        func.blocks[bi].plain_ops.push(Op {
            result: Some(const_val),
            origin,
            kind: OpKind::Const(ConstTree::Scalar {
                bits: new_bits,
                bytes,
            }),
        });
        if let Some(inv) = func.blocks[bi].term.invoke_op_mut() {
            if let crate::jir::repr::ThrowingOpMut::Call { args, .. } = inv.as_throwing_mut() {
                args[0] = const_val;
            }
        }
    }

    true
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
        AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
        TransparentField, TypeDescriptor,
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
            int,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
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
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField { field: 0, ty: U32 }),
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

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers partial compaction, empty c(0) removal, and escaping-cache preservation"
    )]
    fn compacts_dead_memo_slots_and_deletes_empty_cache_while_respecting_escapes() {
        let (interns, c_bytes, s_get, s_set, s_dummy) = setup_interns();
        let table = &interns.types;

        // 1. Partial compaction: `c(4)` where only slots 1 and 3 are read -> compacted to `c(2)`
        //    with indices remapped 1 -> 0, 3 -> 1, and dead `SlotSet`s to slots 0 and 2 deleted.
        {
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
                OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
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
                        bytes: 4,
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
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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
                OpKind::Const(ConstTree::Scalar { bits: 3, bytes: 4 }),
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
            assert!(run(&mut func, table, &interns));
            func.verify(table).expect("post compact verify");

            // Check `c(2)` and exact remapped SlotSet/SlotGet indices (0 and 1).
            let mut defs: IndexVec<ValueId, Option<(RBlockId, usize)>> =
                IndexVec::from_elem(None, func.values.len());
            for (oi, op) in func.blocks[e].plain_ops.iter().enumerate() {
                if let Some(res) = op.result {
                    defs[res] = Some((e, oi));
                }
            }
            let mut c_size = None;
            let mut set_indices = Vec::new();
            let mut get_indices = Vec::new();
            for op in &func.blocks[e].plain_ops {
                if let Some(sz) = is_memo_cache_alloc(op, &interns) {
                    c_size = const_u32_of(&func, table, &defs, sz).map(|t| t.0);
                } else if let OpKind::Call { args, .. } = &op.kind {
                    match call_host_intrinsic(op, &interns) {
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

        // 2. All slots dead (`K == 0`): deletes all `SlotSet`s and `c(N)` completely!
        {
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
                OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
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
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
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
            assert!(run(&mut func, table, &interns));
            func.verify(table).expect("post K==0 verify");
            assert!(
                func.blocks[e]
                    .plain_ops
                    .iter()
                    .all(|op| is_memo_cache_alloc(op, &interns).is_none()
                        && call_host_intrinsic(op, &interns).is_none()),
                "c(0) and dead SlotSet must be completely removed"
            );
        }

        // 3. Negative: escaping cache array returned to caller must NOT be touched!
        {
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
                OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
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
}
