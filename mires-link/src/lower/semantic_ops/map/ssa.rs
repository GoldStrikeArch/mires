//! Typed SSA [`Func`] builders for committed native collection operations (`BTreeMap`,
//! `StdHashMap`, `StdHashSet`, `HostHashMap`, Tier-1 flat TypedArray and Tier-2 JS `Map`/`Set`).
//!
//! Emitting verified [`VerifiedFunc<PreAbi>`] SSA bodies carrying [`OpKind::NativeMap`] instead
//! of opaque JS-AST `NativeBody` blobs lets Post-Repr Phase O (`inline`, `effects`, `prune_invoke`,
//! `prune_drops`, `summary_dce`) and Phase C (`partial_escape`, `gvn`, `licm`, `dce`) optimize
//! directly across collection call boundaries while deferring physical key encoding (`HostUtf16`
//! vs `Bytes` vs `FatSlice`, `NativeString` vs baseline) to Phase C.

use std::collections::BTreeSet;

use mires_jir_ssa::repr::{
    BlockTarget, Carrier, CarrierPolicy, FuncBuilder, NativeMapAction, NativeMapKey, NativeMapMeta,
    NativeMapOp, NativeMapStorage, OpKind, PreAbi, RBlockId, RTerm, SwitchCase, ValueId,
    VerifiedFunc,
};
use mires_object::jir::origin::OriginId;
use mires_object::jir::semantic::ItemId;
use mires_object::jir::types::{TypeDescriptor, TypeId, TypeKind, TypeTable};

use crate::lower::semantic_ops::{slot_type, type_get, LowerCx, SignatureSlot};

use super::classify::{
    collection_kind_of, collection_ty_from_sig, validate_collection_desc_with_proofs, KeyKind,
};
use super::{MapLowerConfig, MapOp, MapProofs, MapStorage, NativeCollectionKind, ObjIdRawPtrMode};

const NO_ORIGIN: OriginId = OriginId(0);

fn find_bool_ty(table: &TypeTable) -> Option<TypeId> {
    table
        .iter()
        .find_map(|desc| (desc.kind == TypeKind::Bool).then_some(desc.id))
}

fn find_option_variants(table: &TypeTable, opt_ty: TypeId) -> Option<(u32, u32, TypeId)> {
    let peeled = table.peeled(opt_ty);
    let variants = table.variants(peeled);
    if variants.len() != 2 {
        return None;
    }
    let mut none_var = None;
    let mut some_var = None;
    let mut some_field_ty = None;
    for (idx, v) in variants.iter().enumerate() {
        match v.fields.as_slice() {
            [] => none_var = Some(idx as u32),
            [f] => {
                some_var = Some(idx as u32);
                some_field_ty = Some(f.ty);
            }
            _ => return None,
        }
    }
    Some((none_var?, some_var?, some_field_ty?))
}

fn build_meta(
    kind: NativeCollectionKind,
    map_ty: TypeId,
    k_desc: &TypeDescriptor,
    k_kind: KeyKind,
    raw_v_ty: Option<TypeId>,
    storage: MapStorage,
    cfg: MapLowerConfig,
) -> Option<NativeMapMeta> {
    let is_btree_str = kind == NativeCollectionKind::BTreeMap
        && matches!(k_kind, KeyKind::StrRef | KeyKind::OwnedString);
    let nm_storage = match (kind, storage) {
        (NativeCollectionKind::StdHashSet, MapStorage::Tier1(t1)) => NativeMapStorage::Tier1Set {
            key: t1.key,
            key_is_bool: t1.key_is_bool,
        },
        (
            NativeCollectionKind::StdHashSet,
            MapStorage::JsMap { .. } | MapStorage::AdaptiveStrMap { .. },
        ) => {
            if cfg.preserve_key {
                return None;
            }
            NativeMapStorage::JsSet
        }
        (_, MapStorage::Tier1(layout)) => NativeMapStorage::Tier1Map {
            val_ty: raw_v_ty?,
            layout,
        },
        (_, MapStorage::JsMap { .. } | MapStorage::AdaptiveStrMap { .. }) => {
            NativeMapStorage::JsMap {
                val_ty: raw_v_ty?,
                unboxed_values: storage.is_unboxed_js_map(),
                preserve_key: cfg.preserve_key,
                is_btree_str,
            }
        }
        (_, MapStorage::Tier1I64 { .. } | MapStorage::NestedStrMap { .. }) => return None,
    };
    let checks_hash_capacity = matches!(
        kind,
        NativeCollectionKind::StdHashMap | NativeCollectionKind::StdHashSet
    );
    Some(NativeMapMeta {
        map_ty,
        key_ty: k_desc.id,
        storage: nm_storage,
        checks_hash_capacity,
    })
}

/// Emits SSA extraction for a borrowed lookup key `arg_val: &Q`, returning a [`NativeMapKey`].
///
/// For primitive `&K`, `&&str`, `&&[u16]`, `&&[u8]`, and `&(A, B)` packed tuples, dereferences
/// and tuple-field projections are emitted as ordinary SSA `Deref`/`Field` ops so `promote_cell_borrows`
/// and `partial_escape` eliminate temporary cells and tuple allocations automatically after inlining.
#[expect(
    clippy::too_many_arguments,
    reason = "SSA lookup key lowering carries builder, block, type tables, key descriptors, config, and committed_rcfree set"
)]
fn emit_ssa_lookup_key(
    b: &mut FuncBuilder,
    bb: RBlockId,
    table: &TypeTable,
    k_desc: &TypeDescriptor,
    k_kind: KeyKind,
    arg_val: ValueId,
    arg_ty: TypeId,
    cfg: MapLowerConfig,
    committed_rcfree: &BTreeSet<TypeId>,
) -> Option<NativeMapKey> {
    let peeled_arg = table.peeled(arg_ty);
    let TypeKind::Reference {
        pointee,
        mutable: false,
    } = table.get(peeled_arg)?.kind
    else {
        return None;
    };
    let q_ty = table.peeled(pointee);
    let q_desc = table.get(q_ty)?;
    match k_kind {
        KeyKind::StrPair { .. }
        | KeyKind::IntPair64(_)
        | KeyKind::CowStr
        | KeyKind::SimpleTaggedEnum
        | KeyKind::ThinRawPtr { .. }
        | KeyKind::ObjIdRawPtr(ObjIdRawPtrMode::UnwrapSlotToObj) => None,
        KeyKind::RcStr => {
            if cfg.str_repr.is_fat() {
                return None;
            }
            if q_desc.kind == TypeKind::Str {
                Some(NativeMapKey::StrRef { val: arg_val })
            } else if (pointee == k_desc.id || q_ty == k_desc.id || q_ty == table.peeled(k_desc.id))
                && !k_desc.js.is_indirect
                && (committed_rcfree.contains(&k_desc.id)
                    || committed_rcfree.contains(&table.peeled(k_desc.id)))
            {
                let s = b.op(bb, OpKind::Deref(arg_val), pointee, NO_ORIGIN);
                Some(NativeMapKey::Direct {
                    val: s,
                    is_bool: false,
                })
            } else {
                None
            }
        }
        KeyKind::FieldlessEnum
        | KeyKind::JsString
        | KeyKind::ObjIdRawPtr(ObjIdRawPtrMode::DirectObj) => {
            if q_ty != k_desc.id {
                return None;
            }
            let k = b.op(bb, OpKind::Deref(arg_val), pointee, NO_ORIGIN);
            Some(NativeMapKey::Direct {
                val: k,
                is_bool: false,
            })
        }
        KeyKind::Primitive => {
            if q_ty != k_desc.id {
                return None;
            }
            let k = b.op(bb, OpKind::Deref(arg_val), pointee, NO_ORIGIN);
            Some(NativeMapKey::Direct {
                val: k,
                is_bool: k_desc.kind == TypeKind::Bool,
            })
        }
        KeyKind::PackedIntTuple(spec) => {
            if q_ty != k_desc.id {
                return None;
            }
            let TypeKind::Tuple(elems) = &k_desc.kind else {
                return None;
            };
            if elems.len() != 2 {
                return None;
            }
            let k_val = b.op(bb, OpKind::Deref(arg_val), pointee, NO_ORIGIN);
            let f0 = b.op(
                bb,
                OpKind::Field {
                    base: k_val,
                    variant: None,
                    field: 0,
                },
                elems[0],
                NO_ORIGIN,
            );
            let f1 = b.op(
                bb,
                OpKind::Field {
                    base: k_val,
                    variant: None,
                    field: 1,
                },
                elems[1],
                NO_ORIGIN,
            );
            Some(NativeMapKey::PackedPair {
                first: f0,
                second: f1,
                a_bits: spec.a.bits,
                b_bits: spec.b.bits,
                a_bool: spec.a.is_bool(),
                b_bool: spec.b.is_bool(),
            })
        }
        KeyKind::StrRef => {
            if q_desc.kind == TypeKind::Str {
                Some(NativeMapKey::StrRef { val: arg_val })
            } else if matches!(
                q_desc.kind,
                TypeKind::Reference { pointee: p, mutable: false }
                    if table.get(table.peeled(p)).is_some_and(|d| d.kind == TypeKind::Str)
            ) {
                let s = b.op(bb, OpKind::Deref(arg_val), pointee, NO_ORIGIN);
                Some(NativeMapKey::StrRef { val: s })
            } else {
                None
            }
        }
        KeyKind::OwnedString => {
            if q_desc.kind == TypeKind::Str {
                Some(NativeMapKey::StrRef { val: arg_val })
            } else if q_ty == k_desc.id {
                Some(NativeMapKey::OwnedString {
                    val: arg_val,
                    preserve_orig: None,
                })
            } else {
                None
            }
        }
        KeyKind::U16SliceRef => {
            if matches!(q_desc.kind, TypeKind::Slice(_)) {
                Some(NativeMapKey::U16SliceRef { val: arg_val })
            } else if matches!(
                q_desc.kind,
                TypeKind::Reference { pointee: p, mutable: false }
                    if matches!(table.get(table.peeled(p)).map(|d| &d.kind), Some(TypeKind::Slice(_)))
            ) {
                let s = b.op(bb, OpKind::Deref(arg_val), pointee, NO_ORIGIN);
                Some(NativeMapKey::U16SliceRef { val: s })
            } else {
                None
            }
        }
        KeyKind::OwnedU16Vec => {
            if matches!(q_desc.kind, TypeKind::Slice(_)) {
                Some(NativeMapKey::U16SliceRef { val: arg_val })
            } else if q_ty == k_desc.id {
                Some(NativeMapKey::OwnedU16Vec {
                    val: arg_val,
                    preserve_orig: None,
                })
            } else {
                None
            }
        }
        KeyKind::U8SliceRef => {
            if matches!(q_desc.kind, TypeKind::Slice(_)) {
                Some(NativeMapKey::U8SliceRef { val: arg_val })
            } else if matches!(
                q_desc.kind,
                TypeKind::Reference { pointee: p, mutable: false }
                    if matches!(table.get(table.peeled(p)).map(|d| &d.kind), Some(TypeKind::Slice(_)))
            ) {
                let s = b.op(bb, OpKind::Deref(arg_val), pointee, NO_ORIGIN);
                Some(NativeMapKey::U8SliceRef { val: s })
            } else {
                None
            }
        }
        KeyKind::OwnedU8Vec => {
            if matches!(q_desc.kind, TypeKind::Slice(_)) {
                Some(NativeMapKey::U8SliceRef { val: arg_val })
            } else if q_ty == k_desc.id {
                Some(NativeMapKey::OwnedU8Vec {
                    val: arg_val,
                    preserve_orig: None,
                })
            } else {
                None
            }
        }
    }
}

struct OwnedKeyArg {
    val: ValueId,
    ty: TypeId,
    preserve: bool,
}

/// Emits SSA extraction for an owned key `arg.val: K`, returning a [`NativeMapKey`].
fn emit_ssa_owned_key(
    b: &mut FuncBuilder,
    bb: RBlockId,
    table: &TypeTable,
    validated: &super::classify::ValidatedCollection<'_>,
    arg: OwnedKeyArg,
    cfg: MapLowerConfig,
    committed_rcfree: &BTreeSet<TypeId>,
) -> Option<NativeMapKey> {
    let k_desc = validated.k_desc;
    let k_kind = validated.k_kind;
    let peeled_arg = table.peeled(arg.ty);
    if arg.ty != k_desc.id
        && peeled_arg != k_desc.id
        && !(k_kind == KeyKind::RcStr && peeled_arg == table.peeled(k_desc.id))
    {
        return None;
    }
    let preserve_orig = arg.preserve.then_some(arg.val);
    match k_kind {
        KeyKind::StrPair { .. }
        | KeyKind::IntPair64(_)
        | KeyKind::CowStr
        | KeyKind::SimpleTaggedEnum
        | KeyKind::ThinRawPtr { .. }
        | KeyKind::ObjIdRawPtr(ObjIdRawPtrMode::UnwrapSlotToObj) => None,
        KeyKind::RcStr => {
            if !arg.preserve
                && !cfg.str_repr.is_fat()
                && !k_desc.js.is_indirect
                && (committed_rcfree.contains(&k_desc.id)
                    || committed_rcfree.contains(&table.peeled(k_desc.id)))
            {
                Some(NativeMapKey::Direct {
                    val: arg.val,
                    is_bool: false,
                })
            } else {
                None
            }
        }
        KeyKind::FieldlessEnum
        | KeyKind::JsString
        | KeyKind::ObjIdRawPtr(ObjIdRawPtrMode::DirectObj) => Some(NativeMapKey::Direct {
            val: arg.val,
            is_bool: false,
        }),
        KeyKind::Primitive => Some(NativeMapKey::Direct {
            val: arg.val,
            is_bool: k_desc.kind == TypeKind::Bool,
        }),
        KeyKind::PackedIntTuple(spec) => {
            let TypeKind::Tuple(elems) = &k_desc.kind else {
                return None;
            };
            if elems.len() != 2 {
                return None;
            }
            let f0 = b.op(
                bb,
                OpKind::Field {
                    base: arg.val,
                    variant: None,
                    field: 0,
                },
                elems[0],
                NO_ORIGIN,
            );
            let f1 = b.op(
                bb,
                OpKind::Field {
                    base: arg.val,
                    variant: None,
                    field: 1,
                },
                elems[1],
                NO_ORIGIN,
            );
            Some(NativeMapKey::PackedPair {
                first: f0,
                second: f1,
                a_bits: spec.a.bits,
                b_bits: spec.b.bits,
                a_bool: spec.a.is_bool(),
                b_bool: spec.b.is_bool(),
            })
        }
        KeyKind::StrRef => Some(NativeMapKey::StrRef { val: arg.val }),
        KeyKind::OwnedString => Some(NativeMapKey::OwnedString {
            val: arg.val,
            preserve_orig,
        }),
        KeyKind::U16SliceRef => Some(NativeMapKey::U16SliceRef { val: arg.val }),
        KeyKind::OwnedU16Vec => Some(NativeMapKey::OwnedU16Vec {
            val: arg.val,
            preserve_orig,
        }),
        KeyKind::U8SliceRef => Some(NativeMapKey::U8SliceRef { val: arg.val }),
        KeyKind::OwnedU8Vec => Some(NativeMapKey::OwnedU8Vec {
            val: arg.val,
            preserve_orig,
        }),
    }
}

/// An explicit slot dereference lets inlined callers eliminate the receiver cell.
fn emit_ssa_map_recv(
    b: &mut FuncBuilder,
    bb: RBlockId,
    table: &TypeTable,
    arg0: ValueId,
    arg0_ty: TypeId,
) -> ValueId {
    if crate::lower::js::value::is_slot(table, arg0_ty) {
        if let Some(TypeKind::Reference { pointee, .. }) =
            table.get(table.peeled(arg0_ty)).map(|d| &d.kind)
        {
            return b.op(bb, OpKind::Deref(arg0), *pointee, NO_ORIGIN);
        }
    }
    arg0
}

/// Attempts to build a verified typed SSA [`VerifiedFunc<PreAbi>`] for a validated collection op.
///
/// Returns `None` for operations that remain on `NativeBody` (iterators, `Clone`, `Entry`,
/// `GetKeyValue`, `RemoveEntry`, or `Clear`/`Drop` requiring an element drop-glue loop).
pub(crate) fn try_build_ssa_op(
    item_id: ItemId,
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    op: MapOp,
    storage: MapStorage,
    cfg: MapLowerConfig,
) -> Option<VerifiedFunc<PreAbi>> {
    try_build_ssa_op_with_proofs(
        item_id,
        cx,
        kind,
        op,
        storage,
        cfg,
        &BTreeSet::new(),
        &MapProofs::default(),
    )
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single exhaustive MapOp to typed OpKind::NativeMap SSA body builder"
)]
pub(crate) fn try_build_ssa_op_with_proofs(
    item_id: ItemId,
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    op: MapOp,
    storage: MapStorage,
    cfg: MapLowerConfig,
    committed_rcfree: &BTreeSet<TypeId>,
    proofs: &MapProofs,
) -> Option<VerifiedFunc<PreAbi>> {
    if matches!(
        storage,
        MapStorage::Tier1I64 { .. } | MapStorage::NestedStrMap { .. }
    ) {
        return None;
    }
    // Only lift core collection ops; `Clear`/`Drop` with non-trivial element drop glues stay on
    // `NativeBody`'s try/catch drop-guard loop.
    match op {
        MapOp::New
        | MapOp::WithCapacity
        | MapOp::WithHasher
        | MapOp::WithCapacityAndHasher
        | MapOp::Len
        | MapOp::IsEmpty
        | MapOp::ContainsKey
        | MapOp::Get
        | MapOp::GetMut
        | MapOp::Insert
        | MapOp::Remove
        | MapOp::Reserve
        | MapOp::ShrinkToFit
        | MapOp::ShrinkTo => {}
        MapOp::Clear | MapOp::Drop if cx.element_glue.is_none() => {}
        _ => return None,
    }

    let (map_ty, _) = collection_ty_from_sig(cx, op).ok()?;
    let validated =
        validate_collection_desc_with_proofs(cx, kind, map_ty, committed_rcfree, proofs).ok()?;
    if validated.newtype_wrapper_prop().is_some()
        || matches!(validated.k_kind, KeyKind::StrPair { .. })
    {
        return None;
    }
    // Preserve unpeeled `#[repr(transparent)]` `HostHashMap` identity while still peeling
    // transparent wrappers around `BTreeMap` / `StdHashMap` / `StdHashSet`, matching
    // `plan::native_types::audit` and `baked_native_map_meta`.
    let canon_map_ty =
        collection_kind_of(cx.table, map_ty).map_or_else(|| cx.table.peeled(map_ty), |(_, ty)| ty);
    let raw_v_ty = validated.val.map(|(raw_ty, _)| raw_ty);
    let meta = build_meta(
        kind,
        canon_map_ty,
        validated.k_desc,
        validated.k_kind,
        raw_v_ty,
        storage,
        cfg,
    )?;

    let mut b = FuncBuilder::new(item_id, cx.sig.clone());
    let entry = FuncBuilder::ENTRY;
    let params: Vec<ValueId> = cx
        .sig
        .arguments
        .iter()
        .map(|&ty| b.param(ty, NO_ORIGIN))
        .collect();

    let mut uses_native_map_carrier = false;

    match op {
        MapOp::New | MapOp::WithHasher => {
            let res = b.op(
                entry,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::New,
                })),
                cx.sig.result,
                NO_ORIGIN,
            );
            b.terminate(entry, RTerm::Return(Some(res)));
        }
        MapOp::WithCapacity | MapOp::WithCapacityAndHasher => {
            let cap = *params.first()?;
            let res = b.op(
                entry,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::WithCapacity { cap },
                })),
                cx.sig.result,
                NO_ORIGIN,
            );
            b.terminate(entry, RTerm::Return(Some(res)));
        }
        MapOp::Len => {
            let arg0_ty = slot_type(cx.sig, SignatureSlot::Argument(0)).ok()?;
            let map = emit_ssa_map_recv(&mut b, entry, cx.table, params[0], arg0_ty);
            let res = b.op(
                entry,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::Len { map },
                })),
                cx.sig.result,
                NO_ORIGIN,
            );
            b.terminate(entry, RTerm::Return(Some(res)));
        }
        MapOp::IsEmpty => {
            let arg0_ty = slot_type(cx.sig, SignatureSlot::Argument(0)).ok()?;
            let map = emit_ssa_map_recv(&mut b, entry, cx.table, params[0], arg0_ty);
            let res = b.op(
                entry,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::IsEmpty { map },
                })),
                cx.sig.result,
                NO_ORIGIN,
            );
            b.terminate(entry, RTerm::Return(Some(res)));
        }
        MapOp::ContainsKey => {
            let arg0_ty = slot_type(cx.sig, SignatureSlot::Argument(0)).ok()?;
            let arg1_ty = slot_type(cx.sig, SignatureSlot::Argument(1)).ok()?;
            let map = emit_ssa_map_recv(&mut b, entry, cx.table, params[0], arg0_ty);
            let key = emit_ssa_lookup_key(
                &mut b,
                entry,
                cx.table,
                validated.k_desc,
                validated.k_kind,
                params[1],
                arg1_ty,
                cfg,
                committed_rcfree,
            )?;
            // Emit `Probe` + `SlotIsHit` so GVN unifies `contains_key(&k)` + `get(&k)` into one lookup.
            uses_native_map_carrier = true;
            let tok = b.op_with_carrier(
                entry,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::Probe { map, key },
                })),
                meta.map_ty,
                Carrier::NativeMap,
                NO_ORIGIN,
            );
            let hit = b.op(
                entry,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::SlotIsHit { slot: tok },
                })),
                cx.sig.result,
                NO_ORIGIN,
            );
            b.terminate(entry, RTerm::Return(Some(hit)));
        }
        MapOp::Get | MapOp::GetMut => {
            let bool_ty = find_bool_ty(cx.table)?;
            let (none_var, some_var, ref_ty) = find_option_variants(cx.table, cx.sig.result)?;
            let arg0_ty = slot_type(cx.sig, SignatureSlot::Argument(0)).ok()?;
            let arg1_ty = slot_type(cx.sig, SignatureSlot::Argument(1)).ok()?;
            let map = emit_ssa_map_recv(&mut b, entry, cx.table, params[0], arg0_ty);
            let key = emit_ssa_lookup_key(
                &mut b,
                entry,
                cx.table,
                validated.k_desc,
                validated.k_kind,
                params[1],
                arg1_ty,
                cfg,
                committed_rcfree,
            )?;
            uses_native_map_carrier = true;
            let tok = b.op_with_carrier(
                entry,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::Probe { map, key },
                })),
                meta.map_ty,
                Carrier::NativeMap,
                NO_ORIGIN,
            );
            let hit = b.op(
                entry,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::SlotIsHit { slot: tok },
                })),
                bool_ty,
                NO_ORIGIN,
            );
            let bb_hit = b.block();
            let bb_miss = b.block();
            let bb_merge = b.block();
            let merged_res = b.block_param(bb_merge, cx.sig.result, NO_ORIGIN);

            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: hit,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget {
                            block: bb_hit,
                            args: Vec::new(),
                        },
                    }],
                    default: BlockTarget {
                        block: bb_miss,
                        args: Vec::new(),
                    },
                },
            );

            let slot_ref = b.op(
                bb_hit,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::SlotReadRef {
                        map,
                        slot: tok,
                        mutable: op == MapOp::GetMut,
                    },
                })),
                ref_ty,
                NO_ORIGIN,
            );
            let some_val = b.op(
                bb_hit,
                OpKind::Aggregate {
                    ty: cx.sig.result,
                    variant: some_var,
                    active_field: None,
                    fields: vec![slot_ref],
                },
                cx.sig.result,
                NO_ORIGIN,
            );
            b.terminate(
                bb_hit,
                RTerm::Goto(BlockTarget {
                    block: bb_merge,
                    args: vec![some_val],
                }),
            );

            let none_val = b.op(
                bb_miss,
                OpKind::Aggregate {
                    ty: cx.sig.result,
                    variant: none_var,
                    active_field: None,
                    fields: Vec::new(),
                },
                cx.sig.result,
                NO_ORIGIN,
            );
            b.terminate(
                bb_miss,
                RTerm::Goto(BlockTarget {
                    block: bb_merge,
                    args: vec![none_val],
                }),
            );

            b.terminate(bb_merge, RTerm::Return(Some(merged_res)));
        }
        MapOp::Insert => {
            let arg0_ty = slot_type(cx.sig, SignatureSlot::Argument(0)).ok()?;
            let arg1_ty = slot_type(cx.sig, SignatureSlot::Argument(1)).ok()?;
            let map = emit_ssa_map_recv(&mut b, entry, cx.table, params[0], arg0_ty);
            let key = emit_ssa_owned_key(
                &mut b,
                entry,
                cx.table,
                &validated,
                OwnedKeyArg {
                    val: params[1],
                    ty: arg1_ty,
                    preserve: cfg.preserve_key,
                },
                cfg,
                committed_rcfree,
            )?;
            let action = if kind == NativeCollectionKind::StdHashSet {
                NativeMapAction::SetInsert { map, key }
            } else {
                NativeMapAction::Insert {
                    map,
                    key,
                    val: params[2],
                }
            };
            let res = b.op(
                entry,
                OpKind::NativeMap(Box::new(NativeMapOp { meta, action })),
                cx.sig.result,
                NO_ORIGIN,
            );
            b.terminate(entry, RTerm::Return(Some(res)));
        }
        MapOp::Remove => {
            let arg0_ty = slot_type(cx.sig, SignatureSlot::Argument(0)).ok()?;
            let arg1_ty = slot_type(cx.sig, SignatureSlot::Argument(1)).ok()?;
            let map = emit_ssa_map_recv(&mut b, entry, cx.table, params[0], arg0_ty);
            let key = emit_ssa_lookup_key(
                &mut b,
                entry,
                cx.table,
                validated.k_desc,
                validated.k_kind,
                params[1],
                arg1_ty,
                cfg,
                committed_rcfree,
            )?;
            let res = b.op(
                entry,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::Remove { map, key },
                })),
                cx.sig.result,
                NO_ORIGIN,
            );
            b.terminate(entry, RTerm::Return(Some(res)));
        }
        MapOp::Clear => {
            let arg0_ty = slot_type(cx.sig, SignatureSlot::Argument(0)).ok()?;
            let map = emit_ssa_map_recv(&mut b, entry, cx.table, params[0], arg0_ty);
            b.effect(
                entry,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::Clear { map },
                })),
                NO_ORIGIN,
            );
            b.terminate(entry, RTerm::Return(None));
        }
        MapOp::Reserve => {
            let arg0_ty = slot_type(cx.sig, SignatureSlot::Argument(0)).ok()?;
            let map = emit_ssa_map_recv(&mut b, entry, cx.table, params[0], arg0_ty);
            b.effect(
                entry,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::Reserve {
                        map,
                        additional: params[1],
                    },
                })),
                NO_ORIGIN,
            );
            b.terminate(entry, RTerm::Return(None));
        }
        MapOp::ShrinkToFit | MapOp::ShrinkTo | MapOp::Drop => {
            let res_desc = type_get(cx.table, cx.sig.result).ok()?;
            if !res_desc.layout.is_zst() {
                return None;
            }
            b.terminate(entry, RTerm::Return(None));
        }
        _ => return None,
    }

    let policy = if uses_native_map_carrier {
        CarrierPolicy::BASELINE.with(Carrier::NativeMap)
    } else {
        CarrierPolicy::BASELINE
    };
    b.finish().into_verified_carriers(cx.table, policy).ok()
}
