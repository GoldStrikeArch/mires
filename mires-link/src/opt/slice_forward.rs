//! Forwards immutable indexed reads through locally built slice views.
//!
//! `SliceView(ptr, len)` is a logical fat pointer. When an immutable indexed borrow is its only
//! consumer, building `{ buf, off, len }` first is unnecessary: offset the element pointer and
//! borrow through it directly. The original view remains whenever any other use needs it, so this
//! pass changes no storage or aliasing behavior.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::jir::interns::Interns;
use crate::jir::repr::{Carrier, Func, Op, OpKind, Proj, RBlockId, Root, ValueId};
use crate::jir::semantic::{BinaryOp, CastKind, TypeId};
use crate::jir::types::{PointerForm, TypeKind};
use crate::jir::TypeTable;

use super::cfg::{Cfg, DefUse};
use super::dynamic_witness::{self, SliceForwardShadowSite};

/// Extracts the slice element type `T` when `ty` is a reference or raw pointer to `[T]`.
pub(crate) fn slice_pointee_elem(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let pointee = table.pointee(ty)?;
    match table.get(table.peeled(pointee))?.kind {
        TypeKind::Slice(elem) => Some(elem),
        _ => None,
    }
}

/// Extracts `(ptr, len)` from a slice-view constructor: either `OpKind::SliceView` or
/// `OpKind::Intrinsic { name: "aggregate_raw_ptr", args: [ptr, len] }` returning a slice pointer.
pub(crate) fn slice_view_parts(
    table: &TypeTable,
    interns: Option<&Interns>,
    op: &OpKind,
    res_ty: TypeId,
) -> Option<(ValueId, ValueId)> {
    match op {
        OpKind::SliceView { ptr, len } => Some((*ptr, *len)),
        OpKind::Intrinsic { name, args, .. }
            if args.len() == 2
                && interns.is_some_and(|i| i.str(*name) == Some("aggregate_raw_ptr"))
                && slice_pointee_elem(table, res_ty).is_some() =>
        {
            Some((args[0], args[1]))
        }
        _ => None,
    }
}

/// Configuration for [`propagate_slice_views`].
pub(crate) struct SliceViewPropagation<'a> {
    /// Restrict propagated values and parameters to `Carrier::Baseline`.
    pub baseline_only: bool,
    /// Propagate through immutable `RawView(_, [Proj::Deref])` in addition to `BorrowView`.
    pub allow_raw_reborrow: bool,
    /// Optional [`DefUse`] index enabling propagation through `Field(Aggregate)` projections.
    pub def_use: Option<&'a DefUse>,
    /// Optional intern table enabling `OpKind::Intrinsic("aggregate_raw_ptr")` slice recognition.
    pub interns: Option<&'a Interns>,
}

/// Computes the set of `OpKind::Aggregate`-defined values in `func` that are provably never
/// mutated in place. A value is excluded if it (or any `Copy`/`Move` alias of it) is touched by
/// `SetField`, mutable `BorrowView`, `RawView`, `StoreThrough`, `CellStore`, an immutable
/// `BorrowView` of a non-`Freeze` type, a call/intrinsic/host/cast/aggregate/terminator use, etc.
fn compute_immutable_aggregates(func: &Func, table: &TypeTable, du: &DefUse) -> BTreeSet<ValueId> {
    let n = func.values.len();
    // Map each value -> list of values it is copied/moved into, plus a `mutated_or_escaped` flag.
    let mut mutated_or_escaped = vec![false; n];
    let mut copy_edges: Vec<(ValueId, ValueId)> = Vec::new();
    let mark_bad = |v: ValueId, bad: &mut [bool]| {
        if let Some(slot) = bad.get_mut(v.0 as usize) {
            *slot = true;
        }
    };
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Field { .. } => {
                    // Pure read of a field does not mutate `base`.
                }
                OpKind::Copy(src) | OpKind::Move(src) => {
                    if let Some(res) = op.result {
                        copy_edges.push((*src, res));
                    } else {
                        mark_bad(*src, &mut mutated_or_escaped);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(base),
                    path,
                    mutable: false,
                } => {
                    if !table.is_freeze(func.values[*base].ty) {
                        mark_bad(*base, &mut mutated_or_escaped);
                    }
                    for proj in path {
                        if let Proj::Index(idx) = *proj {
                            mark_bad(idx, &mut mutated_or_escaped);
                        }
                    }
                }
                OpKind::Drop { .. } => {
                    // Dropping a value happens after its last read; wait: only non-unsafe-cell
                    // drops or non-mutating drops — conservative: drop cannot affect earlier reads
                    // unless a custom Drop mutates through an alias (impossible without escape).
                }
                _ => {
                    op.kind
                        .for_each_use(|u| mark_bad(u, &mut mutated_or_escaped));
                }
            }
        }
        block
            .term
            .for_each_use(|u| mark_bad(u, &mut mutated_or_escaped));
    }
    // Propagate `mutated_or_escaped` backward across `Copy`/`Move` edges: if a copy/move alias
    // is mutated or escapes, its source aggregate can also be mutated in place in JS.
    loop {
        let mut changed = false;
        for &(src, dst) in &copy_edges {
            if mutated_or_escaped
                .get(dst.0 as usize)
                .copied()
                .unwrap_or(true)
                && !mutated_or_escaped
                    .get(src.0 as usize)
                    .copied()
                    .unwrap_or(true)
            {
                mutated_or_escaped[src.0 as usize] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut out = BTreeSet::new();
    for (idx, &bad) in mutated_or_escaped.iter().enumerate() {
        if !bad {
            let v = ValueId(idx as u32);
            if matches!(du.def_kind(func, v), Some(OpKind::Aggregate { .. })) {
                out.insert(v);
            }
        }
    }
    out
}

/// Runs a 4-round RPO monotone fixpoint propagating slice-view metadata across `SliceView`
/// constructors, `Copy`/`Move` aliases, immutable `[Proj::Deref]` slice reborrows, optional
/// `Field(Aggregate)` projections, and agreeing block parameters.
pub(crate) fn propagate_slice_views<T: Copy + Eq>(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    opts: SliceViewPropagation<'_>,
    mut on_slice_view: impl FnMut(ValueId, ValueId, ValueId, &BTreeMap<ValueId, T>) -> Option<T>,
) -> BTreeMap<ValueId, T> {
    let incoming: IndexVec<RBlockId, _> = cfg.reachable_incoming_args(func).into();
    let immutable_aggs = opts
        .def_use
        .map(|du| compute_immutable_aggregates(func, table, du));
    let mut views: BTreeMap<ValueId, T> = BTreeMap::new();
    for _ in 0..4 {
        let before = views.len();
        for &bb in &cfg.doms.rpo {
            if bb.0 != 0 {
                let edges = &incoming[bb];
                if !edges.is_empty() {
                    for (pos, &param) in func.blocks[bb].params.iter().enumerate() {
                        if views.contains_key(&param)
                            || (opts.baseline_only
                                && func.values[param].carrier != Carrier::Baseline)
                        {
                            continue;
                        }
                        let mut agreed: Option<T> = None;
                        let mut ok = true;
                        for args in edges {
                            let Some(&arg) = args.get(pos) else {
                                ok = false;
                                break;
                            };
                            if arg == param {
                                continue;
                            }
                            let Some(&info) = views.get(&arg) else {
                                ok = false;
                                break;
                            };
                            match agreed {
                                None => agreed = Some(info),
                                Some(prev) if prev == info => {}
                                Some(_) => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            if let Some(info) = agreed {
                                views.insert(param, info);
                            }
                        }
                    }
                }
            }
            for op in func.blocks[bb].all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                if views.contains_key(&res)
                    || (opts.baseline_only && func.values[res].carrier != Carrier::Baseline)
                {
                    continue;
                }
                let info = if let Some((ptr, len)) =
                    slice_view_parts(table, opts.interns, &op.kind, func.values[res].ty)
                {
                    on_slice_view(res, ptr, len, &views)
                } else {
                    match &op.kind {
                        OpKind::Copy(x) | OpKind::Move(x) => views.get(x).copied(),
                        OpKind::BorrowView {
                            root: Root::Value(x),
                            path,
                            mutable: false,
                        } if path.as_slice() == [Proj::Deref]
                            && slice_pointee_elem(table, func.values[res].ty).is_some() =>
                        {
                            views.get(x).copied()
                        }
                        OpKind::RawView {
                            root: Root::Value(x),
                            path,
                            mutable: false,
                        } if opts.allow_raw_reborrow
                            && path.as_slice() == [Proj::Deref]
                            && slice_pointee_elem(table, func.values[res].ty).is_some() =>
                        {
                            views.get(x).copied()
                        }
                        OpKind::Field {
                            base,
                            variant,
                            field,
                        } => opts.def_use.and_then(|du| {
                            if !immutable_aggs
                                .as_ref()
                                .is_some_and(|set| set.contains(base))
                            {
                                return None;
                            }
                            match du.def_kind(func, *base) {
                                Some(OpKind::Aggregate {
                                    variant: agg_v,
                                    fields,
                                    ..
                                }) if variant.unwrap_or(0) == *agg_v => fields
                                    .get(*field as usize)
                                    .and_then(|fv| views.get(fv).copied()),
                                _ => None,
                            }
                        }),
                        _ => None,
                    }
                };
                if let Some(info) = info {
                    views.insert(res, info);
                }
            }
        }
        if views.len() == before {
            break;
        }
    }
    views
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct View {
    ptr: ValueId,
    len: ValueId,
}

/// Rewrites indexed borrows and returns their count.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "default-shadow slice_forward wrapper used by unit tests and direct callers"
    )
)]
pub fn run(func: &mut Func, table: &TypeTable) -> u32 {
    run_with_dynamic_witness(func, table, None, dynamic_witness::enabled())
}

/// Rewrites indexed borrows with explicit control over dynamic shadow witness emission
/// (`MIRES_DYNAMIC_WITNESS=1`).
pub(crate) fn run_with_dynamic_witness(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    emit_dynamic_witness: bool,
) -> u32 {
    if !func.blocks.iter().any(|b| {
        b.all_ops().any(|op| {
            op.result.is_some_and(|res| {
                slice_view_parts(table, interns, &op.kind, func.values[res].ty).is_some()
            })
        })
    }) {
        return 0;
    }
    let cfg = Cfg::of(func);
    let du = DefUse::of(func);
    let views = propagate_slice_views(
        func,
        table,
        &cfg,
        SliceViewPropagation {
            baseline_only: false,
            allow_raw_reborrow: false,
            def_use: None,
            interns,
        },
        |res, ptr, len, _| {
            (slice_view_ptr_matches_element(table, func.values[ptr].ty, func.values[res].ty)
                && !byte_slice_ptr_reinterprets_non_byte(
                    func,
                    table,
                    &du,
                    ptr,
                    func.values[res].ty,
                ))
            .then_some(View { ptr, len })
        },
    );
    if views.is_empty() {
        return 0;
    }

    let emit_shadows = emit_dynamic_witness && dynamic_witness::find_bool_ty(table).is_some();
    let mut shadow_sites: Vec<SliceForwardShadowSite> = Vec::new();
    let mut changed = 0u32;
    for block_id in func.blocks.indices() {
        let ops = std::mem::take(&mut func.blocks[block_id].plain_ops);
        let mut rewritten = Vec::with_capacity(ops.len());
        for mut op in ops {
            let view_and_index = match &op.kind {
                OpKind::BorrowView {
                    root: Root::Value(value),
                    path,
                    mutable: false,
                } => match path.as_slice() {
                    [Proj::Deref, Proj::Index(index)] => {
                        views.get(value).copied().map(|view| (*value, view, *index))
                    }
                    _ => None,
                },
                _ => None,
            };
            let Some((orig_view, view, index)) = view_and_index else {
                rewritten.push(op);
                continue;
            };
            let ptr_def = func.values[view.ptr];
            let offset = func.push_value(ptr_def.ty, ptr_def.carrier, op.origin);
            rewritten.push(Op {
                result: Some(offset),
                origin: op.origin,
                kind: OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: view.ptr,
                    r: index,
                    ty: ptr_def.ty,
                },
            });
            op.kind = OpKind::BorrowView {
                root: Root::Value(offset),
                path: vec![Proj::Deref],
                mutable: false,
            };
            let forwarded_ref = op.result;
            let origin = op.origin;
            rewritten.push(op);
            if emit_shadows {
                shadow_sites.push(SliceForwardShadowSite {
                    block: block_id,
                    split_idx: rewritten.len(),
                    orig_view,
                    expected_len: view.len,
                    index,
                    forwarded_ref,
                    origin,
                });
            }
            changed += 1;
        }
        func.blocks[block_id].plain_ops = rewritten;
    }
    if !shadow_sites.is_empty() {
        let _ =
            dynamic_witness::materialize_slice_forward_checks(func, table, interns, &shadow_sites);
    }
    changed
}

/// Whether `ptr_ty` is already a slot-form element pointer matching `result_ty`'s slice element.
///
/// `SliceView` can carry a pointer whose pointee differs from the slice element (for example
/// `*mut MaybeUninit<[T; N]>` folded by rustc into `from_raw_parts_mut` for `[MaybeUninit<T>]`,
/// or `*const ()` / `*const u8`). Forwarding an indexed read directly to `Offset(ptr, i)` would
/// bypass the pointee conversion `build_fat` performs.
fn slice_view_ptr_matches_element(table: &TypeTable, ptr_ty: TypeId, result_ty: TypeId) -> bool {
    if super::range::is_slice_pointer(table, ptr_ty)
        || table.pointer_form(ptr_ty) != Some(PointerForm::Slot)
    {
        return false;
    }
    let Some(ptr_pointee) = table.pointee(ptr_ty) else {
        return false;
    };
    let Some(element) = slice_pointee_elem(table, result_ty) else {
        return false;
    };
    !table.is_zst(element) && table.peeled(ptr_pointee) == table.peeled(element)
}

/// Returns `true` when `result_ty` is a 1-byte slice (`&[u8]` / `&[i8]`) built from a pointer
/// originating from a `PtrToPtr` cast out of a non-1-byte pointee (for example `*const Padded as
/// *const u8`). Bypassing `OpKind::SliceView` would skip `__rt.slice_from_parts`'s fail-closed
/// non-POD byte-view guard.
fn byte_slice_ptr_reinterprets_non_byte(
    func: &Func,
    table: &TypeTable,
    du: &DefUse,
    mut ptr: ValueId,
    result_ty: TypeId,
) -> bool {
    let Some(elem) = slice_pointee_elem(table, result_ty) else {
        return false;
    };
    if table.get(table.peeled(elem)).and_then(|d| d.layout.size()) != Some(1) {
        return false;
    }
    for _ in 0..8 {
        match du.def_kind(func, ptr) {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => ptr = *src,
            Some(OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                ..
            }) => ptr = *l,
            Some(OpKind::Cast {
                kind: CastKind::PtrToPtr,
                from,
                ..
            }) => {
                let from_size = table
                    .pointee(*from)
                    .and_then(|pt| table.get(table.peeled(pt)))
                    .and_then(|d| d.layout.size());
                return from_size != Some(1);
            }
            _ => return false,
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::repr::{CarrierPolicy, FuncBuilder, RTerm};
    use crate::jir::semantic::{AbiSignature, ConstTree, DefinitionId, ItemId, Signature, TypeId};
    use crate::jir::types::{
        IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
    };
    use crate::jir::OriginId;

    const U32: TypeId = TypeId(1);
    const U8: TypeId = TypeId(2);
    const SLICE: TypeId = TypeId(3);
    const RAW_U8: TypeId = TypeId(4);
    const REF_SLICE: TypeId = TypeId(5);
    const REF_U8: TypeId = TypeId(6);
    const O: OriginId = OriginId(0);

    fn js(peeled: TypeId) -> JsFacts {
        JsFacts::plain(peeled)
    }

    fn table() -> TypeTable {
        let mut table = TypeTable::new();
        for (id, width) in [
            (U32, mires_object::jir::types::IntWidth::W32),
            (U8, mires_object::jir::types::IntWidth::W8),
        ] {
            let mut facts = js(id);
            facts.shape = crate::jir::types::JsShape::Int(IntFacts {
                signed: false,
                width,
            });
            facts.byte_element = width == mires_object::jir::types::IntWidth::W8;
            table.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width,
                },
                layout: LayoutFacts::unknown(true),
                js: facts,
            });
        }
        table.insert(TypeDescriptor {
            id: SLICE,
            name: None,
            kind: TypeKind::Slice(U8),
            layout: LayoutFacts::default(),
            js: js(SLICE),
        });
        for (id, pointee, form, raw) in [
            (RAW_U8, U8, PointerForm::Slot, true),
            (REF_SLICE, SLICE, PointerForm::FatSlice, false),
            (REF_U8, U8, PointerForm::Slot, false),
        ] {
            let mut facts = js(id);
            facts.shape = crate::jir::types::JsShape::Pointer(form);
            table.insert(TypeDescriptor {
                id,
                name: None,
                kind: if raw {
                    TypeKind::RawPointer {
                        pointee,
                        mutable: false,
                    }
                } else {
                    TypeKind::Reference {
                        pointee,
                        mutable: false,
                    }
                },
                layout: LayoutFacts::unknown(true),
                js: facts,
            });
        }
        table
    }

    #[test]
    fn an_immutable_index_borrows_through_the_source_pointer() {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 0,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![RAW_U8, U32],
                result: U8,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let ptr = b.param(RAW_U8, O);
        let index = b.param(U32, O);
        let len = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 16,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            O,
        );
        let view = b.op(entry, OpKind::SliceView { ptr, len }, REF_SLICE, O);
        let borrowed = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(view),
                path: vec![Proj::Deref, Proj::Index(index)],
                mutable: false,
            },
            REF_U8,
            O,
        );
        let read = b.op(entry, OpKind::Deref(borrowed), U8, O);
        b.terminate(entry, RTerm::Return(Some(read)));
        let mut func = b.finish();

        assert_eq!(run(&mut func, &table()), 1);
        assert!(func.blocks[entry].plain_ops.iter().any(|op| matches!(
            op.kind,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } if l == ptr && r == index
        )));
        assert!(func.blocks[entry].plain_ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::BorrowView {
                root: Root::Value(_),
                path,
                mutable: false,
            } if path.as_slice() == [Proj::Deref]
        )));
        func.verify_carriers(&table(), CarrierPolicy::BASELINE)
            .unwrap();
    }

    #[test]
    fn array_pointer_slice_view_is_not_forwarded() {
        let mut t = table();
        const ARR_U8: TypeId = TypeId(7);
        const RAW_ARR_U8: TypeId = TypeId(8);
        let mut arr_facts = js(ARR_U8);
        arr_facts.is_indirect = true;
        t.insert(TypeDescriptor {
            id: ARR_U8,
            name: None,
            kind: TypeKind::Array {
                element: U8,
                length: 16,
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::MIN),
            js: arr_facts,
        });
        let mut raw_arr_facts = js(RAW_ARR_U8);
        raw_arr_facts.shape = crate::jir::types::JsShape::Pointer(PointerForm::Slot);
        t.insert(TypeDescriptor {
            id: RAW_ARR_U8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: ARR_U8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: raw_arr_facts,
        });

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 0,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![RAW_ARR_U8, U32],
                result: U8,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let ptr = b.param(RAW_ARR_U8, O);
        let index = b.param(U32, O);
        let len = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 16,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            O,
        );
        let view = b.op(entry, OpKind::SliceView { ptr, len }, REF_SLICE, O);
        let borrowed = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(view),
                path: vec![Proj::Deref, Proj::Index(index)],
                mutable: false,
            },
            REF_U8,
            O,
        );
        let read = b.op(entry, OpKind::Deref(borrowed), U8, O);
        b.terminate(entry, RTerm::Return(Some(read)));
        let mut func = b.finish();

        assert_eq!(run(&mut func, &t), 0);
        assert!(func.blocks[entry].plain_ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                mutable: false,
            } if *v == view && path.as_slice() == [Proj::Deref, Proj::Index(index)]
        )));
    }

    #[test]
    fn slice_view_forwarding_refuses_non_slot_non_pointer_and_non_slice_result() {
        let mut t = table();
        const THIN_U8: TypeId = TypeId(20);
        const OPAQUE_SLOT: TypeId = TypeId(21);
        const STR_TY: TypeId = TypeId(22);
        const REF_STR: TypeId = TypeId(23);

        // 1. Non-Slot pointer form (`PointerForm::Thin`) pointing to `U8`.
        let mut thin_js = js(THIN_U8);
        thin_js.shape = crate::jir::types::JsShape::Pointer(PointerForm::Thin);
        t.insert(TypeDescriptor {
            id: THIN_U8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U8,
                mutable: false,
            },
            layout: LayoutFacts::unknown(true),
            js: thin_js,
        });

        // 2. Non-pointer kind carrying `PointerForm::Slot` (`table.pointee(OPAQUE_SLOT) == None`).
        let mut opaque_slot_js = js(OPAQUE_SLOT);
        opaque_slot_js.shape = crate::jir::types::JsShape::Pointer(PointerForm::Slot);
        t.insert(TypeDescriptor {
            id: OPAQUE_SLOT,
            name: None,
            kind: TypeKind::Opaque,
            layout: LayoutFacts::unknown(true),
            js: opaque_slot_js,
        });

        // 3. `&str` result (`slice_pointee_elem(REF_STR) == None`).
        t.insert(TypeDescriptor {
            id: STR_TY,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::default(),
            js: js(STR_TY),
        });
        let mut ref_str_js = js(REF_STR);
        ref_str_js.shape = crate::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        t.insert(TypeDescriptor {
            id: REF_STR,
            name: None,
            kind: TypeKind::Reference {
                pointee: STR_TY,
                mutable: false,
            },
            layout: LayoutFacts::unknown(true),
            js: ref_str_js,
        });

        // Direct guard checks on `slice_view_ptr_matches_element`:
        assert!(slice_view_ptr_matches_element(&t, RAW_U8, REF_SLICE));
        assert!(
            !slice_view_ptr_matches_element(&t, THIN_U8, REF_SLICE),
            "non-Slot pointer must be rejected"
        );
        assert!(
            !slice_view_ptr_matches_element(&t, REF_SLICE, REF_SLICE),
            "slice pointer input must be rejected"
        );
        assert!(
            !slice_view_ptr_matches_element(&t, OPAQUE_SLOT, REF_SLICE),
            "slot-shaped type without pointee must be rejected"
        );
        assert!(
            !slice_view_ptr_matches_element(&t, RAW_U8, REF_STR),
            "non-slice (&str) SliceView result must be rejected"
        );

        // End-to-end `run` checks: none of the guarded shapes may forward.
        for (ptr_ty, view_ty) in [
            (THIN_U8, REF_SLICE),
            (OPAQUE_SLOT, REF_SLICE),
            (RAW_U8, REF_STR),
        ] {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 0,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ptr_ty, U32],
                    result: U8,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let ptr = b.param(ptr_ty, O);
            let index = b.param(U32, O);
            let len = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 16,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                U32,
                O,
            );
            let view = b.op(entry, OpKind::SliceView { ptr, len }, view_ty, O);
            let borrowed = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(view),
                    path: vec![Proj::Deref, Proj::Index(index)],
                    mutable: false,
                },
                REF_U8,
                O,
            );
            let read = b.op(entry, OpKind::Deref(borrowed), U8, O);
            b.terminate(entry, RTerm::Return(Some(read)));
            let mut func = b.finish();
            assert_eq!(
                run(&mut func, &t),
                0,
                "SliceView({ptr_ty:?} -> {view_ty:?}) must not forward"
            );
        }
    }

    #[test]
    fn byte_slice_ptr_reinterprets_non_byte_handles_non_slice_and_ptr_casts() {
        let mut t = TypeTable::new();
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let mut u8_js = js(U8);
        u8_js.shape = crate::jir::types::JsShape::Int(IntFacts {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        });
        u8_js.byte_element = true;
        t.insert(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: u8_js,
        });
        let mut u32_js = js(U32);
        u32_js.shape = crate::jir::types::JsShape::Int(IntFacts {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        });
        t.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: u32_js,
        });
        t.insert(TypeDescriptor {
            id: SLICE,
            name: None,
            kind: TypeKind::Slice(U8),
            layout: LayoutFacts::default(),
            js: js(SLICE),
        });
        for (id, pointee, form, raw) in [
            (RAW_U8, U8, PointerForm::Slot, true),
            (REF_SLICE, SLICE, PointerForm::FatSlice, false),
            (REF_U8, U8, PointerForm::Slot, false),
        ] {
            let mut facts = js(id);
            facts.shape = crate::jir::types::JsShape::Pointer(form);
            t.insert(TypeDescriptor {
                id,
                name: None,
                kind: if raw {
                    TypeKind::RawPointer {
                        pointee,
                        mutable: false,
                    }
                } else {
                    TypeKind::Reference {
                        pointee,
                        mutable: false,
                    }
                },
                layout: LayoutFacts::sized(4, align4),
                js: facts,
            });
        }
        const RAW_U32: TypeId = TypeId(30);
        let mut raw_u32_js = js(RAW_U32);
        raw_u32_js.shape = crate::jir::types::JsShape::Pointer(PointerForm::Slot);
        t.insert(TypeDescriptor {
            id: RAW_U32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: raw_u32_js,
        });
        const STR_TY: TypeId = TypeId(31);
        const REF_STR: TypeId = TypeId(32);
        t.insert(TypeDescriptor {
            id: STR_TY,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::default(),
            js: js(STR_TY),
        });
        let mut ref_str_js = js(REF_STR);
        ref_str_js.shape = crate::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        t.insert(TypeDescriptor {
            id: REF_STR,
            name: None,
            kind: TypeKind::Reference {
                pointee: STR_TY,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align4),
            js: ref_str_js,
        });

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 0,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![RAW_U32, U32],
                result: U8,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let ptr_u32 = b.param(RAW_U32, O);
        let index = b.param(U32, O);
        let cast_u8 = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: ptr_u32,
                from: RAW_U32,
                to: RAW_U8,
            },
            RAW_U8,
            O,
        );
        let len = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            O,
        );
        let view = b.op(entry, OpKind::SliceView { ptr: cast_u8, len }, REF_SLICE, O);
        let borrowed = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(view),
                path: vec![Proj::Deref, Proj::Index(index)],
                mutable: false,
            },
            REF_U8,
            O,
        );
        let read = b.op(entry, OpKind::Deref(borrowed), U8, O);
        b.terminate(entry, RTerm::Return(Some(read)));
        let mut func = b.finish();
        let du = DefUse::of(&func);

        // Non-slice `result_ty` (`&str` / `U8`) must return `false`.
        assert!(!byte_slice_ptr_reinterprets_non_byte(
            &func, &t, &du, cast_u8, REF_STR
        ));
        assert!(!byte_slice_ptr_reinterprets_non_byte(
            &func, &t, &du, cast_u8, U8
        ));
        // `*const u32 as *const u8` into `&[u8]` MUST be flagged as reinterpreting non-byte.
        assert!(byte_slice_ptr_reinterprets_non_byte(
            &func, &t, &du, cast_u8, REF_SLICE
        ));
        // End-to-end: `run` must refuse to forward the byte-reinterpreted slice view.
        assert_eq!(run(&mut func, &t), 0);
    }

    #[test]
    fn aggregate_raw_ptr_forwards_matching_slice_and_refuses_non_byte_cast() {
        use crate::jir::origin::CallerLocation;
        use crate::jir::types::IntWidth;
        let mut interns = Interns::new();
        let agg = interns.intern_str("aggregate_raw_ptr");
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let mut t = TypeTable::new();
        let js = |peeled: TypeId| JsFacts::plain(peeled);
        const RAW_U8: TypeId = TypeId(20);
        const RAW_U32: TypeId = TypeId(21);
        const RAW_SLICE: TypeId = TypeId(22);
        const REF_SLICE: TypeId = TypeId(23);
        const REF_U8: TypeId = TypeId(24);
        t.insert(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts {
                shape: crate::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                ..js(U8)
            },
        });
        t.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                shape: crate::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..js(U32)
            },
        });
        t.insert(TypeDescriptor {
            id: SLICE,
            name: None,
            kind: TypeKind::Slice(U8),
            layout: LayoutFacts::default(),
            js: js(SLICE),
        });
        for (id, pointee, form, raw) in [
            (RAW_U8, U8, PointerForm::Slot, true),
            (RAW_U32, U32, PointerForm::Slot, true),
            (RAW_SLICE, SLICE, PointerForm::FatSlice, true),
            (REF_SLICE, SLICE, PointerForm::FatSlice, false),
            (REF_U8, U8, PointerForm::Slot, false),
        ] {
            let mut facts = js(id);
            facts.shape = crate::jir::types::JsShape::Pointer(form);
            t.insert(TypeDescriptor {
                id,
                name: None,
                kind: if raw {
                    TypeKind::RawPointer {
                        pointee,
                        mutable: false,
                    }
                } else {
                    TypeKind::Reference {
                        pointee,
                        mutable: false,
                    }
                },
                layout: LayoutFacts::sized(4, align4),
                js: facts,
            });
        }

        // Positive: `aggregate_raw_ptr(*const u8, len)` -> `&*raw` -> `&s[idx]` forwards.
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 10,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
                arguments: vec![RAW_U8, U32, U32],
                result: U8,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let ptr = b.param(RAW_U8, O);
        let len = b.param(U32, O);
        let idx = b.param(U32, O);
        let raw_view = b.op(
            entry,
            OpKind::Intrinsic {
                name: agg,
                args: vec![ptr, len],
                types: vec![RAW_SLICE],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            RAW_SLICE,
            O,
        );
        let slice_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(raw_view),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_SLICE,
            O,
        );
        let elem_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(slice_ref),
                path: vec![Proj::Deref, Proj::Index(idx)],
                mutable: false,
            },
            REF_U8,
            O,
        );
        let read = b.op(entry, OpKind::Deref(elem_ref), U8, O);
        b.terminate(entry, RTerm::Return(Some(read)));
        let mut pos = b.finish();
        assert_eq!(
            run_with_dynamic_witness(&mut pos, &t, Some(&interns), false),
            1
        );
        pos.verify(&t)
            .expect("forwarded aggregate_raw_ptr verifies");

        // Negative: `*const u32 as *const u8` into `aggregate_raw_ptr` MUST NOT forward.
        let mut bn = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 11,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
                arguments: vec![RAW_U32, U32, U32],
                result: U8,
            },
        );
        let en = FuncBuilder::ENTRY;
        let ptr32 = bn.param(RAW_U32, O);
        let len2 = bn.param(U32, O);
        let idx2 = bn.param(U32, O);
        let cast = bn.op(
            en,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: ptr32,
                from: RAW_U32,
                to: RAW_U8,
            },
            RAW_U8,
            O,
        );
        let raw_view2 = bn.op(
            en,
            OpKind::Intrinsic {
                name: agg,
                args: vec![cast, len2],
                types: vec![RAW_SLICE],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            RAW_SLICE,
            O,
        );
        let slice_ref2 = bn.op(
            en,
            OpKind::BorrowView {
                root: Root::Value(raw_view2),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_SLICE,
            O,
        );
        let elem_ref2 = bn.op(
            en,
            OpKind::BorrowView {
                root: Root::Value(slice_ref2),
                path: vec![Proj::Deref, Proj::Index(idx2)],
                mutable: false,
            },
            REF_U8,
            O,
        );
        let read2 = bn.op(en, OpKind::Deref(elem_ref2), U8, O);
        bn.terminate(en, RTerm::Return(Some(read2)));
        let mut neg = bn.finish();
        assert_eq!(
            run_with_dynamic_witness(&mut neg, &t, Some(&interns), false),
            0
        );
    }
}
