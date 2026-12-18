//! Typed SSA [`Func`] builders for committed native collection operations (`BTreeMap`,
//! `StdHashMap`, `StdHashSet`, `HostHashMap`, Tier-1 flat TypedArray and Tier-2 JS `Map`/`Set`).
//!
//! Emitting verified [`VerifiedFunc<PreAbi>`] SSA bodies carrying [`OpKind::NativeMap`] instead
//! of opaque JS-AST `NativeBody` blobs lets Post-Repr Phase O (`inline`, `effects`, `prune_invoke`,
//! `prune_drops`, `summary_dce`) and Phase C (`partial_escape`, `gvn`, `licm`, `dce`) optimize
//! directly across collection call boundaries while deferring physical key encoding (`HostUtf16`
//! vs `Bytes` vs `FatSlice`, `NativeString` vs baseline) to Phase C.

use mires_jir_ssa::repr::{
    BlockTarget, Carrier, CarrierPolicy, FuncBuilder, NativeMapAction, NativeMapKey,
    NativeMapKeyKind, NativeMapKind, NativeMapMeta, NativeMapOp, OpKind, PreAbi, RBlockId, RTerm,
    SwitchCase, ValueId, VerifiedFunc,
};
use mires_object::jir::origin::OriginId;
use mires_object::jir::semantic::ItemId;
use mires_object::jir::types::{TypeDescriptor, TypeId, TypeKind, TypeTable};

use crate::lower::semantic_ops::{slot_type, type_get, LowerCx, SignatureSlot};

use super::classify::{collection_ty_from_sig, validate_collection_desc, KeyKind};
use super::{MapLowerConfig, MapOp, MapRewriteOpts, NativeCollectionKind};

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
    opts: MapRewriteOpts,
    cfg: MapLowerConfig,
) -> NativeMapMeta {
    let (nm_kind, t1_key_code, t1_val_code, t1_key_is_bool) = match (kind, opts.tier1) {
        (NativeCollectionKind::StdHashSet, Some(t1)) => {
            (NativeMapKind::Tier1Set, t1.key.code(), -1, t1.key_is_bool)
        }
        (NativeCollectionKind::StdHashSet, None) => (NativeMapKind::JsSet, 0, -1, false),
        (_, Some(t1)) => (
            NativeMapKind::Tier1Map,
            t1.key.code(),
            t1.val.code(),
            t1.key_is_bool,
        ),
        (_, None) => (NativeMapKind::JsMap, 0, -1, false),
    };
    let is_btree_str = kind == NativeCollectionKind::BTreeMap
        && matches!(k_kind, KeyKind::StrRef | KeyKind::OwnedString);
    let checks_hash_capacity = matches!(
        kind,
        NativeCollectionKind::StdHashMap | NativeCollectionKind::StdHashSet
    );
    NativeMapMeta {
        map_ty,
        key_ty: k_desc.id,
        val_ty: raw_v_ty,
        kind: nm_kind,
        unboxed_values: opts.unboxed_values,
        preserve_key: cfg.preserve_key,
        tier1_key_code: t1_key_code,
        tier1_val_code: t1_val_code,
        tier1_key_is_bool: t1_key_is_bool,
        is_btree_str,
        checks_hash_capacity,
    }
}

/// Emits SSA extraction for a borrowed lookup key `arg_val: &Q`, returning a [`NativeMapKey`].
///
/// For primitive `&K`, `&&str`, `&&[u16]`, `&&[u8]`, and `&(A, B)` packed tuples, dereferences
/// and tuple-field projections are emitted as ordinary SSA `Deref`/`Field` ops so `promote_cell_borrows`
/// and `partial_escape` eliminate temporary cells and tuple allocations automatically after inlining.
fn emit_ssa_lookup_key(
    b: &mut FuncBuilder,
    bb: RBlockId,
    table: &TypeTable,
    k_desc: &TypeDescriptor,
    k_kind: KeyKind,
    arg_val: ValueId,
    arg_ty: TypeId,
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
        KeyKind::Primitive => {
            if q_ty != k_desc.id {
                return None;
            }
            let k = b.op(bb, OpKind::Deref(arg_val), pointee, NO_ORIGIN);
            Some(NativeMapKey {
                kind: NativeMapKeyKind::Direct {
                    is_bool: k_desc.kind == TypeKind::Bool,
                },
                primary: k,
                secondary: None,
                preserve_orig: None,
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
            Some(NativeMapKey {
                kind: NativeMapKeyKind::PackedPair {
                    a_bits: spec.a_bits,
                    b_bits: spec.b_bits,
                    a_bool: spec.a_bool,
                    b_bool: spec.b_bool,
                },
                primary: f0,
                secondary: Some(f1),
                preserve_orig: None,
            })
        }
        KeyKind::StrRef => {
            if q_desc.kind == TypeKind::Str {
                Some(NativeMapKey {
                    kind: NativeMapKeyKind::StrRef,
                    primary: arg_val,
                    secondary: None,
                    preserve_orig: None,
                })
            } else if matches!(
                q_desc.kind,
                TypeKind::Reference { pointee: p, mutable: false }
                    if table.get(table.peeled(p)).is_some_and(|d| d.kind == TypeKind::Str)
            ) {
                let s = b.op(bb, OpKind::Deref(arg_val), pointee, NO_ORIGIN);
                Some(NativeMapKey {
                    kind: NativeMapKeyKind::StrRef,
                    primary: s,
                    secondary: None,
                    preserve_orig: None,
                })
            } else {
                None
            }
        }
        KeyKind::OwnedString => {
            if q_desc.kind == TypeKind::Str {
                Some(NativeMapKey {
                    kind: NativeMapKeyKind::StrRef,
                    primary: arg_val,
                    secondary: None,
                    preserve_orig: None,
                })
            } else if q_ty == k_desc.id {
                Some(NativeMapKey {
                    kind: NativeMapKeyKind::OwnedString,
                    primary: arg_val,
                    secondary: None,
                    preserve_orig: None,
                })
            } else {
                None
            }
        }
        KeyKind::U16SliceRef => {
            if matches!(q_desc.kind, TypeKind::Slice(_)) {
                Some(NativeMapKey {
                    kind: NativeMapKeyKind::U16SliceRef,
                    primary: arg_val,
                    secondary: None,
                    preserve_orig: None,
                })
            } else if matches!(
                q_desc.kind,
                TypeKind::Reference { pointee: p, mutable: false }
                    if matches!(table.get(table.peeled(p)).map(|d| &d.kind), Some(TypeKind::Slice(_)))
            ) {
                let s = b.op(bb, OpKind::Deref(arg_val), pointee, NO_ORIGIN);
                Some(NativeMapKey {
                    kind: NativeMapKeyKind::U16SliceRef,
                    primary: s,
                    secondary: None,
                    preserve_orig: None,
                })
            } else {
                None
            }
        }
        KeyKind::OwnedU16Vec => {
            if matches!(q_desc.kind, TypeKind::Slice(_)) {
                Some(NativeMapKey {
                    kind: NativeMapKeyKind::U16SliceRef,
                    primary: arg_val,
                    secondary: None,
                    preserve_orig: None,
                })
            } else if q_ty == k_desc.id {
                Some(NativeMapKey {
                    kind: NativeMapKeyKind::OwnedU16Vec,
                    primary: arg_val,
                    secondary: None,
                    preserve_orig: None,
                })
            } else {
                None
            }
        }
        KeyKind::U8SliceRef => {
            if matches!(q_desc.kind, TypeKind::Slice(_)) {
                Some(NativeMapKey {
                    kind: NativeMapKeyKind::U8SliceRef,
                    primary: arg_val,
                    secondary: None,
                    preserve_orig: None,
                })
            } else if matches!(
                q_desc.kind,
                TypeKind::Reference { pointee: p, mutable: false }
                    if matches!(table.get(table.peeled(p)).map(|d| &d.kind), Some(TypeKind::Slice(_)))
            ) {
                let s = b.op(bb, OpKind::Deref(arg_val), pointee, NO_ORIGIN);
                Some(NativeMapKey {
                    kind: NativeMapKeyKind::U8SliceRef,
                    primary: s,
                    secondary: None,
                    preserve_orig: None,
                })
            } else {
                None
            }
        }
        KeyKind::OwnedU8Vec => {
            if matches!(q_desc.kind, TypeKind::Slice(_)) {
                Some(NativeMapKey {
                    kind: NativeMapKeyKind::U8SliceRef,
                    primary: arg_val,
                    secondary: None,
                    preserve_orig: None,
                })
            } else if q_ty == k_desc.id {
                Some(NativeMapKey {
                    kind: NativeMapKeyKind::OwnedU8Vec,
                    primary: arg_val,
                    secondary: None,
                    preserve_orig: None,
                })
            } else {
                None
            }
        }
    }
}

/// Emits SSA extraction for an owned key `arg_val: K`, returning a [`NativeMapKey`].
#[expect(
    clippy::too_many_arguments,
    reason = "key builder threads SSA builder, target block, type metadata, and preservation flag"
)]
fn emit_ssa_owned_key(
    b: &mut FuncBuilder,
    bb: RBlockId,
    table: &TypeTable,
    k_desc: &TypeDescriptor,
    k_kind: KeyKind,
    arg_val: ValueId,
    arg_ty: TypeId,
    preserve_key: bool,
) -> Option<NativeMapKey> {
    if table.peeled(arg_ty) != k_desc.id {
        return None;
    }
    let preserve_orig = preserve_key.then_some(arg_val);
    match k_kind {
        KeyKind::Primitive => Some(NativeMapKey {
            kind: NativeMapKeyKind::Direct {
                is_bool: k_desc.kind == TypeKind::Bool,
            },
            primary: arg_val,
            secondary: None,
            preserve_orig,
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
                    base: arg_val,
                    variant: None,
                    field: 0,
                },
                elems[0],
                NO_ORIGIN,
            );
            let f1 = b.op(
                bb,
                OpKind::Field {
                    base: arg_val,
                    variant: None,
                    field: 1,
                },
                elems[1],
                NO_ORIGIN,
            );
            Some(NativeMapKey {
                kind: NativeMapKeyKind::PackedPair {
                    a_bits: spec.a_bits,
                    b_bits: spec.b_bits,
                    a_bool: spec.a_bool,
                    b_bool: spec.b_bool,
                },
                primary: f0,
                secondary: Some(f1),
                preserve_orig,
            })
        }
        KeyKind::StrRef => Some(NativeMapKey {
            kind: NativeMapKeyKind::StrRef,
            primary: arg_val,
            secondary: None,
            preserve_orig,
        }),
        KeyKind::OwnedString => Some(NativeMapKey {
            kind: NativeMapKeyKind::OwnedString,
            primary: arg_val,
            secondary: None,
            preserve_orig,
        }),
        KeyKind::U16SliceRef => Some(NativeMapKey {
            kind: NativeMapKeyKind::U16SliceRef,
            primary: arg_val,
            secondary: None,
            preserve_orig,
        }),
        KeyKind::OwnedU16Vec => Some(NativeMapKey {
            kind: NativeMapKeyKind::OwnedU16Vec,
            primary: arg_val,
            secondary: None,
            preserve_orig,
        }),
        KeyKind::U8SliceRef => Some(NativeMapKey {
            kind: NativeMapKeyKind::U8SliceRef,
            primary: arg_val,
            secondary: None,
            preserve_orig,
        }),
        KeyKind::OwnedU8Vec => Some(NativeMapKey {
            kind: NativeMapKeyKind::OwnedU8Vec,
            primary: arg_val,
            secondary: None,
            preserve_orig,
        }),
    }
}

/// Extracts the map receiver operand in SSA: if `arg0` is a `PointerForm::Slot` reference
/// (e.g. `&mires_js::HashMap` which is `#[repr(transparent)]`), emits `OpKind::Deref(arg0)` so
/// `promote_cell_borrows` + PEA can eliminate the temporary slot cell on inlined callers.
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
#[expect(
    clippy::too_many_lines,
    reason = "single exhaustive MapOp to typed OpKind::NativeMap SSA body builder"
)]
pub(crate) fn try_build_ssa_op(
    item_id: ItemId,
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    op: MapOp,
    opts: MapRewriteOpts,
    cfg: MapLowerConfig,
) -> Option<VerifiedFunc<PreAbi>> {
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
    let validated = validate_collection_desc(cx, kind, map_ty).ok()?;
    let peeled_map_ty = cx.table.peeled(map_ty);
    let raw_v_ty = validated.val.map(|(raw_ty, _)| raw_ty);
    let meta = build_meta(
        kind,
        peeled_map_ty,
        validated.k_desc,
        validated.k_kind,
        raw_v_ty,
        opts,
        cfg,
    );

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
                validated.k_desc,
                validated.k_kind,
                params[1],
                arg1_ty,
                cfg.preserve_key,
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
