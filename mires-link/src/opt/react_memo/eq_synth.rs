//! JIR-R synthesis primitives for React memo cache slots, structural equality, and keyed maps.
//!
//! Shared by `scopes.rs`, `keyed.rs`, and `island.rs` so every synthesized memo check/store/loop
//! obeys `PreAbi` invariants and passes `witness::check_all` without `PartialEq` monomorphization.

use std::collections::{BTreeMap, BTreeSet};

use mires_jsast::ptr::PtrProp;
use mires_marker_abi::descriptor::{BindingRoot, Descriptor, JsOp, MemberRoot, ReturnKind};
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, ConstTree, DirectItemRef, HostPayload, ItemId, TypeId,
};
use mires_object::jir::types::{
    AdtKind, EnumRepr, FloatWidth, IntWidth, JsFacts, LayoutFacts, SigAbi, SigDescriptor,
    SpecializedEnumRepr, TypeDescriptor, TypeKind, TypeTable, VariantIdx,
};

use crate::analysis::heap::HeapPlan;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::{BytesId, Interns, StrId};
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    BlockTarget, Carrier, Dominators, Func, Op, OpKind, PreAbi, RBlock, RBlockId, RCallee, RTerm,
    SwitchCase, ValueId, VerifiedFunc,
};
use crate::opt::tx::{try_rewrite_func_with_interns, Evidence, TxOutcome};

use super::analysis::{eq_class_of_with_rcfree, field_path_ty, EqClass};
use super::callbacks::static_str_of;
use super::common::{
    build_defs_and_uses, decode_extern_desc, ensure_memo_interns, host_handle_may_be_js_float,
    host_marker_op, is_fieldless_comparable_enum, is_host_handle_like, is_plain_primitive_scalar,
    synthetic_def, synthetic_type_id, MemoInternIds, SmallFieldPath,
};

/// Extended interned strings, descriptors, and types for synthesizing SSA memo caches, structural
/// equality checks, and per-key `Map` caches in JIR-R.
pub(super) struct SynthIds {
    pub(super) base: MemoInternIds,
    pub(super) symbol_for_bytes: BytesId,
    pub(super) object_is_bytes: BytesId,
    pub(super) map_new_bytes: BytesId,
    pub(super) map_get_bytes: BytesId,
    pub(super) map_set_bytes: BytesId,
    pub(super) map_entries_bytes: BytesId,
    pub(super) iter_next_bytes: BytesId,
    pub(super) map_delete_bytes: BytesId,
    pub(super) s_propget: StrId,
    pub(super) s_propset: StrId,
    pub(super) s_arrlit: StrId,
    pub(super) s_isundefined: StrId,
    pub(super) s_undefined: StrId,
    pub(super) s_init: StrId,
    pub(super) s_sentinel_str: StrId,
    pub(super) s_s: StrId,
    pub(super) s_v: StrId,
    pub(super) s_len: StrId,
    pub(super) s_length: StrId,
    pub(super) s_size: StrId,
    pub(super) s_done: StrId,
    pub(super) s_value: StrId,
    pub(super) s_buf: StrId,
    pub(super) s_box_val: StrId,
    pub(super) str_ref_ty: TypeId,
    pub(super) f64_ty: TypeId,
    pub(super) array_fndef_ty: TypeId,
    pub(super) object_fndef_ty: TypeId,
}

impl SynthIds {
    pub(super) fn content_digest(&self) -> mires_object::jir::hash::Hash128 {
        let mut h = mires_object::jir::hash::Hasher128::new();
        h.write(b"mires.react.synth_ids.v1\0");
        self.base.hash_into(&mut h);
        for b in [
            self.symbol_for_bytes,
            self.object_is_bytes,
            self.map_new_bytes,
            self.map_get_bytes,
            self.map_set_bytes,
            self.map_entries_bytes,
            self.iter_next_bytes,
            self.map_delete_bytes,
        ] {
            h.write(&b.0.to_le_bytes());
        }
        for s in [
            self.s_propget,
            self.s_propset,
            self.s_arrlit,
            self.s_isundefined,
            self.s_undefined,
            self.s_init,
            self.s_sentinel_str,
            self.s_s,
            self.s_v,
            self.s_len,
            self.s_length,
            self.s_size,
            self.s_done,
            self.s_value,
            self.s_buf,
            self.s_box_val,
        ] {
            h.write(&s.0.to_le_bytes());
        }
        for t in [
            self.str_ref_ty,
            self.f64_ty,
            self.array_fndef_ty,
            self.object_fndef_ty,
        ] {
            h.write(&t.0.to_le_bytes());
        }
        h.finish()
    }
}

fn encode_desc_body(desc: &Descriptor) -> String {
    let encoded = desc.encode();
    encoded
        .strip_prefix(mires_marker_abi::descriptor::PREFIX)
        .expect("encoded descriptor starts with prefix")
        .to_owned()
}

fn intern_synth_global_fndef(
    interns: &mut Interns,
    max_ty_id: &mut u128,
    sig: mires_object::jir::SigId,
    salt: u64,
    tag: &[u8],
    link_name: StrId,
) -> TypeId {
    let def = synthetic_def(salt);
    let preferred = synthetic_type_id(tag);
    let matches_fndef = |existing: &TypeDescriptor| {
        matches!(
            existing.kind,
            TypeKind::FnDef {
                def: existing_def,
                sig: existing_sig,
                instance: Some(DirectItemRef { link_name: existing_ln, .. }),
            } if existing_def == def && existing_sig == sig && existing_ln == link_name
        )
    };
    if let Some(existing) = interns.types.get(preferred) {
        if matches_fndef(existing) {
            return preferred;
        }
    }
    for existing in interns.types.iter() {
        if matches_fndef(existing) {
            return existing.id;
        }
    }
    let id = if interns.types.get(preferred).is_none() {
        preferred
    } else {
        *max_ty_id = max_ty_id.saturating_add(1);
        TypeId(*max_ty_id)
    };
    interns.intern_type(TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::FnDef {
            def,
            sig,
            instance: Some(DirectItemRef {
                item: ItemId {
                    definition: def,
                    instantiation: 0,
                },
                link_name,
            }),
        },
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(id),
    });
    id
}

pub(super) fn ensure_synth_interns(interns: &mut Interns) -> SynthIds {
    let base = ensure_memo_interns(interns);

    let sym_for_body = encode_desc_body(&Descriptor {
        op: JsOp::Call {
            root: BindingRoot::Global,
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: "Symbol.for".to_owned(),
        slots: BTreeMap::new(),
    });
    let object_is_body = encode_desc_body(&Descriptor {
        op: JsOp::Call {
            root: BindingRoot::Global,
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: "Object.is".to_owned(),
        slots: BTreeMap::new(),
    });
    let map_new_body = encode_desc_body(&Descriptor {
        op: JsOp::New {
            root: BindingRoot::Global,
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: "Map".to_owned(),
        slots: BTreeMap::new(),
    });
    let map_get_body = encode_desc_body(&Descriptor {
        op: JsOp::Method {
            root: MemberRoot::Argument,
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: "get".to_owned(),
        slots: BTreeMap::new(),
    });
    let map_set_body = encode_desc_body(&Descriptor {
        op: JsOp::Method {
            root: MemberRoot::Argument,
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: "set".to_owned(),
        slots: BTreeMap::new(),
    });
    let map_entries_body = encode_desc_body(&Descriptor {
        op: JsOp::Method {
            root: MemberRoot::Argument,
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: "entries".to_owned(),
        slots: BTreeMap::new(),
    });
    let iter_next_body = encode_desc_body(&Descriptor {
        op: JsOp::Method {
            root: MemberRoot::Argument,
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: "next".to_owned(),
        slots: BTreeMap::new(),
    });
    let map_delete_body = encode_desc_body(&Descriptor {
        op: JsOp::Method {
            root: MemberRoot::Argument,
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: "delete".to_owned(),
        slots: BTreeMap::new(),
    });

    let symbol_for_bytes = interns.intern_bytes(sym_for_body.as_bytes());
    let object_is_bytes = interns.intern_bytes(object_is_body.as_bytes());
    let map_new_bytes = interns.intern_bytes(map_new_body.as_bytes());
    let map_get_bytes = interns.intern_bytes(map_get_body.as_bytes());
    let map_set_bytes = interns.intern_bytes(map_set_body.as_bytes());
    let map_entries_bytes = interns.intern_bytes(map_entries_body.as_bytes());
    let iter_next_bytes = interns.intern_bytes(iter_next_body.as_bytes());
    let map_delete_bytes = interns.intern_bytes(map_delete_body.as_bytes());

    let s_propget = interns.intern_str("mires.host.propget");
    let s_propset = interns.intern_str("mires.host.propset");
    let s_arrlit = interns.intern_str("mires.host.arrlit");
    let s_isundefined = interns.intern_str("mires.host.isundefined");
    let s_undefined = interns.intern_str("mires.host.undefined");
    let s_init = interns.intern_str("mires.host.init");
    let s_array_fn = interns.intern_str("Array");
    let s_object_fn = interns.intern_str("Object");
    let s_sentinel_str = interns.intern_str("react.memo_cache_sentinel");
    let s_s = interns.intern_str("s");
    let s_v = interns.intern_str("v");
    let s_len = interns.intern_str("len");
    let s_length = interns.intern_str("length");
    let s_size = interns.intern_str("size");
    let s_done = interns.intern_str("done");
    let s_value = interns.intern_str("value");
    let s_buf = interns.intern_str("buf");
    let s_box_val = interns.intern_str(PtrProp::BoxVal.as_str());

    // Reuse an existing `&str` and `f64` type in `interns.types` deterministically if present;
    // otherwise intern them at fixed domain-hashed synthetic `TypeId`s so repeated calls and
    // cross-partition `Interns_B ⊆ Interns_A` universes are 100% idempotent and conflict-free.
    let mut max_ty_id = 0u128;
    let mut str_ty: Option<TypeId> = None;
    let mut str_ref_ty: Option<TypeId> = None;
    let mut f64_ty: Option<TypeId> = None;
    for d in interns.types.iter() {
        max_ty_id = max_ty_id.max(d.id.0);
        if matches!(d.kind, TypeKind::Str) && str_ty.is_none_or(|cur| d.id < cur) {
            str_ty = Some(d.id);
        }
        if matches!(d.kind, TypeKind::Float(FloatWidth::F64))
            && d.js.transparent.is_none()
            && f64_ty.is_none_or(|cur| d.id < cur)
        {
            f64_ty = Some(d.id);
        }
    }
    if let Some(st) = str_ty {
        for d in interns.types.iter() {
            if matches!(
                d.kind,
                TypeKind::Reference {
                    pointee,
                    mutable: false,
                } if pointee == st
            ) && d.js.transparent.is_none()
                && str_ref_ty.is_none_or(|cur| d.id < cur)
            {
                str_ref_ty = Some(d.id);
            }
        }
    }
    let plain_js = |id: TypeId| JsFacts::plain(id);
    let mut alloc_synth_id = |tag: &[u8], types: &TypeTable| -> TypeId {
        let preferred = synthetic_type_id(tag);
        if types.get(preferred).is_none() {
            preferred
        } else {
            max_ty_id = max_ty_id.saturating_add(1);
            TypeId(max_ty_id)
        }
    };
    let str_ref_ty = str_ref_ty.unwrap_or_else(|| {
        let st = str_ty.unwrap_or_else(|| {
            let id = alloc_synth_id(b"str", &interns.types);
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Str,
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
                js: plain_js(id),
            });
            id
        });
        let id = alloc_synth_id(b"str_ref", &interns.types);
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: st,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: plain_js(id),
        });
        id
    });
    let f64_ty = f64_ty.unwrap_or_else(|| {
        let id = alloc_synth_id(b"f64", &interns.types);
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).expect("non-zero")),
            js: plain_js(id),
        });
        id
    });

    // Intern zero-sized `FnDef`s resolving to JS globals `Array` / `Object` so
    // `HostIntrinsic::Init` hoists module-scoped `$mires_init_<hash>` cells without adding extra
    // Rust items. Reuse an already-interned synthetic `FnDef` so repeated calls are idempotent.
    let array_sig = interns.intern_sig(SigDescriptor {
        inputs: Vec::new(),
        output: base.js_val_ty,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let array_fndef_ty = intern_synth_global_fndef(
        interns,
        &mut max_ty_id,
        array_sig,
        120,
        b"array_fndef",
        s_array_fn,
    );
    let object_fndef_ty = intern_synth_global_fndef(
        interns,
        &mut max_ty_id,
        array_sig,
        121,
        b"object_fndef",
        s_object_fn,
    );

    SynthIds {
        base,
        symbol_for_bytes,
        object_is_bytes,
        map_new_bytes,
        map_get_bytes,
        map_set_bytes,
        map_entries_bytes,
        iter_next_bytes,
        map_delete_bytes,
        s_propget,
        s_propset,
        s_arrlit,
        s_isundefined,
        s_undefined,
        s_init,
        s_sentinel_str,
        s_s,
        s_v,
        s_len,
        s_length,
        s_size,
        s_done,
        s_value,
        s_buf,
        s_box_val,
        str_ref_ty,
        f64_ty,
        array_fndef_ty,
        object_fndef_ty,
    }
}

pub(super) fn push_empty_block(func: &mut Func) -> RBlockId {
    func.blocks.push(RBlock {
        params: Vec::new(),
        plain_ops: Vec::new(),
        term: RTerm::Unreachable,
    })
}

pub(super) fn emit_const_u32(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    n: u32,
    origin: OriginId,
) -> ValueId {
    let v = func.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(Op {
        result: Some(v),
        origin,
        kind: OpKind::Const(ConstTree::Scalar {
            bits: u128::from(n),
            width: IntWidth::W32,
        }),
    });
    v
}

pub(super) fn emit_const_bool(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    val: bool,
    origin: OriginId,
) -> ValueId {
    let v = func.push_value(ids.base.bool_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(Op {
        result: Some(v),
        origin,
        kind: OpKind::Const(ConstTree::Scalar {
            bits: u128::from(u8::from(val)),
            width: IntWidth::W8,
        }),
    });
    v
}

pub(super) fn emit_const_f64(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    val: f64,
    origin: OriginId,
) -> ValueId {
    let v = func.push_value(ids.f64_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(Op {
        result: Some(v),
        origin,
        kind: OpKind::Const(ConstTree::Scalar {
            bits: u128::from(val.to_bits()),
            width: IntWidth::W64,
        }),
    });
    v
}

pub(super) fn emit_f64_inc(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    val_f64: ValueId,
    origin: OriginId,
) -> ValueId {
    let one = emit_const_f64(func, bb, ids, 1.0, origin);
    let next = func.push_value(ids.f64_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(Op {
        result: Some(next),
        origin,
        kind: OpKind::Binary {
            op: BinaryOp::Add,
            l: val_f64,
            r: one,
            ty: ids.f64_ty,
        },
    });
    next
}

pub(super) fn emit_const_str(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    sid: StrId,
    origin: OriginId,
) -> ValueId {
    let v = func.push_value(ids.str_ref_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(Op {
        result: Some(v),
        origin,
        kind: OpKind::Const(ConstTree::Str(sid)),
    });
    v
}

struct ExternCall {
    res_ty: Option<TypeId>,
    bytes_id: BytesId,
    link_name: StrId,
    salt: u64,
}

fn emit_extern_call(
    func: &mut Func,
    bb: RBlockId,
    call: ExternCall,
    args: Vec<ValueId>,
    origin: OriginId,
) -> Option<ValueId> {
    let res = call
        .res_ty
        .map(|ty| func.push_value(ty, Carrier::Baseline, origin));
    func.blocks[bb].plain_ops.push(Op {
        result: res,
        origin,
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: synthetic_def(call.salt),
                    instantiation: 0,
                },
                link_name: call.link_name,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(call.bytes_id)),
        },
    });
    res
}

pub(super) fn make_sentinel_ops(
    func: &mut Func,
    ids: &SynthIds,
    origin: OriginId,
) -> (ValueId, [Op; 2]) {
    let k = func.push_value(ids.str_ref_ty, Carrier::Baseline, origin);
    let s = func.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    let ops = [
        Op {
            result: Some(k),
            origin,
            kind: OpKind::Const(ConstTree::Str(ids.s_sentinel_str)),
        },
        Op {
            result: Some(s),
            origin,
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(101),
                        instantiation: 0,
                    },
                    link_name: ids.base.s_memo_synth,
                },
                args: vec![k],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(ids.symbol_for_bytes)),
            },
        },
    ];
    (s, ops)
}

pub(super) fn emit_sentinel_val(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    origin: OriginId,
) -> ValueId {
    let (s, ops) = make_sentinel_ops(func, ids, origin);
    func.blocks[bb].plain_ops.extend(ops);
    s
}

pub(super) fn emit_slot_get(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    arr: ValueId,
    slot: u32,
    origin: OriginId,
) -> ValueId {
    let idx = emit_const_u32(func, bb, ids, slot, origin);
    emit_slot_get_val(func, bb, ids, arr, idx, origin)
}

pub(super) fn emit_slot_get_val(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    arr: ValueId,
    idx: ValueId,
    origin: OriginId,
) -> ValueId {
    let res = func.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(host_marker_op(
        Some(res),
        origin,
        ids.base.s_slotget,
        ids.base.s_memo_synth,
        vec![arr, idx],
        102,
    ));
    res
}

pub(super) fn emit_slot_set(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    arr: ValueId,
    slot: u32,
    val: ValueId,
    origin: OriginId,
) {
    let idx = emit_const_u32(func, bb, ids, slot, origin);
    func.blocks[bb].plain_ops.push(host_marker_op(
        None,
        origin,
        ids.base.s_slotset,
        ids.base.s_memo_synth,
        vec![arr, idx, val],
        103,
    ));
}

pub(super) fn emit_prop_get_str(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    obj: ValueId,
    prop_sid: StrId,
    origin: OriginId,
) -> ValueId {
    let key = emit_const_str(func, bb, ids, prop_sid, origin);
    let res = func.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(host_marker_op(
        Some(res),
        origin,
        ids.s_propget,
        ids.base.s_memo_synth,
        vec![obj, key],
        104,
    ));
    res
}

pub(super) fn emit_prop_set_str(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    obj: ValueId,
    prop_sid: StrId,
    val: ValueId,
    origin: OriginId,
) {
    let key = emit_const_str(func, bb, ids, prop_sid, origin);
    func.blocks[bb].plain_ops.push(host_marker_op(
        None,
        origin,
        ids.s_propset,
        ids.base.s_memo_synth,
        vec![obj, key, val],
        118,
    ));
}

pub(super) fn emit_raw_to_js(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    val: ValueId,
    origin: OriginId,
) -> ValueId {
    let res = func.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(host_marker_op(
        Some(res),
        origin,
        ids.base.s_rawtojs,
        ids.base.s_memo_synth,
        vec![val],
        105,
    ));
    res
}

pub(super) fn emit_raw_from_js(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    raw: ValueId,
    out_ty: TypeId,
    origin: OriginId,
) -> ValueId {
    let res = func.push_value(out_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(host_marker_op(
        Some(res),
        origin,
        ids.base.s_rawfromjs,
        ids.base.s_memo_synth,
        vec![raw],
        106,
    ));
    res
}

pub(super) fn emit_read_typed(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    raw: ValueId,
    out_ty: TypeId,
    origin: OriginId,
) -> ValueId {
    let res = func.push_value(out_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(host_marker_op(
        Some(res),
        origin,
        ids.base.s_read,
        ids.base.s_memo_synth,
        vec![raw],
        107,
    ));
    res
}

pub(super) fn emit_strict_eq(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    a: ValueId,
    b: ValueId,
    origin: OriginId,
) -> ValueId {
    let res = func.push_value(ids.base.bool_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(host_marker_op(
        Some(res),
        origin,
        ids.base.s_stricteq,
        ids.base.s_memo_synth,
        vec![a, b],
        108,
    ));
    res
}

pub(super) fn emit_is_undefined(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    v: ValueId,
    origin: OriginId,
) -> ValueId {
    let res = func.push_value(ids.base.bool_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(host_marker_op(
        Some(res),
        origin,
        ids.s_isundefined,
        ids.base.s_memo_synth,
        vec![v],
        109,
    ));
    res
}

pub(super) fn emit_undefined(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    origin: OriginId,
) -> ValueId {
    let res = func.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(host_marker_op(
        Some(res),
        origin,
        ids.s_undefined,
        ids.base.s_memo_synth,
        Vec::new(),
        114,
    ));
    res
}

/// Emits a handle to the module-scoped `[active_frame, child_slot_box]` JS array cell via
/// `HostIntrinsic::Init(Array)`.
pub(super) fn emit_keyed_stack_cell(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    origin: OriginId,
) -> ValueId {
    let fndef = func.push_value(ids.array_fndef_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(Op {
        result: Some(fndef),
        origin,
        kind: OpKind::Const(ConstTree::Unit),
    });
    let res = func.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(host_marker_op(
        Some(res),
        origin,
        ids.s_init,
        ids.base.s_memo_synth,
        vec![fndef],
        115,
    ));
    res
}

/// Emits a handle to the module-scoped JS object cell (`const $S = Object()`) caching
/// `Symbol.for("react.memo_cache_sentinel")` on property `.v` across every component render.
fn emit_sentinel_cache_cell(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    origin: OriginId,
) -> ValueId {
    let fndef = func.push_value(ids.object_fndef_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(Op {
        result: Some(fndef),
        origin,
        kind: OpKind::Const(ConstTree::Unit),
    });
    let res = func.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(host_marker_op(
        Some(res),
        origin,
        ids.s_init,
        ids.base.s_memo_synth,
        vec![fndef],
        117,
    ));
    res
}

/// Rewrites an in-block `k = "react.memo_cache_sentinel"; s = Symbol.for(k)` pair in `block`
/// into a module-cached lazy-once lookup through `HostIntrinsic::Init(Object)` (`$S.v`) sunk to
/// just before the first use of `sentinel_val` in `block` (keeping preceding entry-block ops such
/// as hooks, field projections, and top-level calls in `block`):
///
/// ```js
/// let s = $S.v;
/// if (s === undefined) { s = Symbol.for("react.memo_cache_sentinel"); $S.v = s; }
/// ```
///
/// Avoids calling into V8's global Symbol registry hash table on every component render while
/// keeping `Symbol.for("react.memo_cache_sentinel")` present once in the cold init block.
pub(super) fn wrap_sentinel_in_module_cache(
    func: &mut Func,
    ids: &SynthIds,
    block: RBlockId,
    sentinel_val: ValueId,
) -> bool {
    let Some(sym_idx) = func.blocks[block]
        .plain_ops
        .iter()
        .position(|op| op.result == Some(sentinel_val))
    else {
        return false;
    };
    if sym_idx == 0 {
        return false;
    }
    let key_val = match &func.blocks[block].plain_ops[sym_idx].kind {
        OpKind::Call {
            args,
            semantic: CallSemantic::Host(HostPayload::Extern(bytes_id)),
            ..
        } if *bytes_id == ids.symbol_for_bytes && args.len() == 1 => args[0],
        _ => return false,
    };
    let key_matches = func.blocks[block].plain_ops[sym_idx - 1].result == Some(key_val)
        && matches!(
            func.blocks[block].plain_ops[sym_idx - 1].kind,
            OpKind::Const(ConstTree::Str(sid)) if sid == ids.s_sentinel_str
        );
    if !key_matches {
        return false;
    }
    // Idempotence: already wrapped if the sentinel is stored into the module cache cell
    // (`emit_prop_set_str` emits `Const("v")` at `sym_idx + 1` and `propset` at `sym_idx + 2`).
    if func.blocks[block]
        .plain_ops
        .get((sym_idx + 1)..)
        .is_some_and(|rest| {
            rest.iter().take(3).any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        args,
                        semantic: CallSemantic::Host(HostPayload::Marker { section, .. }),
                        ..
                    } if *section == ids.s_propset && args.len() == 3 && args[2] == sentinel_val
                )
            })
        })
    {
        return false;
    }
    // Fail closed if `key_val` has any other use besides `sym_op`.
    let du = build_defs_and_uses(func);
    if du.term_uses[key_val] || du.uses[key_val].len() != 1 {
        return false;
    }
    // Do not split if `sentinel_val` is dead.
    if du.uses[sentinel_val].is_empty() && !du.term_uses[sentinel_val] {
        return false;
    }
    let origin = func.blocks[block].plain_ops[sym_idx].origin;

    // Remove `k_op` and `sym_op` from `block`, then sink the module-cache diamond right before the
    // first plain op in `block` that reads `sentinel_val` (or before `block.term` if none does).
    let mut removed = func.blocks[block].plain_ops.drain((sym_idx - 1)..=sym_idx);
    let k_op = removed.next().expect("k_op present");
    let sym_op = removed.next().expect("sym_op present");
    drop(removed);

    let split_idx = func.blocks[block]
        .plain_ops
        .iter()
        .enumerate()
        .skip(sym_idx - 1)
        .find_map(|(oi, op)| {
            let mut uses_sentinel = false;
            op.kind.for_each_use(|v| {
                if v == sentinel_val {
                    uses_sentinel = true;
                }
            });
            uses_sentinel.then_some(oi)
        })
        .unwrap_or(func.blocks[block].plain_ops.len());

    let after_ops = func.blocks[block].plain_ops.split_off(split_idx);
    let orig_term = std::mem::replace(&mut func.blocks[block].term, RTerm::Unreachable);

    let init_bb = push_empty_block(func);
    let cont_bb = push_empty_block(func);
    let sentinel_param = func.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    func.blocks[cont_bb].params.push(sentinel_param);
    func.blocks[cont_bb].plain_ops = after_ops;
    func.blocks[cont_bb].term = orig_term;

    let cell = emit_sentinel_cache_cell(func, block, ids, origin);
    let cached = emit_prop_get_str(func, block, ids, cell, ids.s_v, origin);
    let is_undef = emit_is_undefined(func, block, ids, cached, origin);
    func.blocks[block].term = RTerm::Switch {
        scrut: is_undef,
        scrut_ty: ids.base.bool_ty,
        cases: vec![SwitchCase {
            value: 1,
            target: BlockTarget::bare(init_bb),
        }],
        default: BlockTarget {
            block: cont_bb,
            args: vec![cached],
        },
    };

    func.blocks[init_bb].plain_ops.push(k_op);
    func.blocks[init_bb].plain_ops.push(sym_op);
    emit_prop_set_str(func, init_bb, ids, cell, ids.s_v, sentinel_val, origin);
    func.blocks[init_bb].term = RTerm::Goto(BlockTarget {
        block: cont_bb,
        args: vec![sentinel_val],
    });

    for (bi, blk) in func.blocks.iter_enumerated_mut() {
        if bi == init_bb {
            continue;
        }
        for op in &mut blk.plain_ops {
            op.kind.visit_values_mut(|v| {
                if *v == sentinel_val {
                    *v = sentinel_param;
                }
            });
        }
        if let Some(inv) = blk.invoke_op_mut() {
            inv.visit_values_mut(|v| {
                if *v == sentinel_val {
                    *v = sentinel_param;
                }
            });
        }
        blk.term.visit_values_mut(|v| {
            if *v == sentinel_val {
                *v = sentinel_param;
            }
        });
    }
    true
}

/// Finds the first reachable, unwrapped `k = "react.memo_cache_sentinel"; s = Symbol.for(k)` pair
/// whose result is actually used.
fn find_unwrapped_sentinel(func: &Func, interns: &Interns) -> Option<(RBlockId, ValueId)> {
    let doms = Dominators::of(func);
    let du = build_defs_and_uses(func);
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for (oi, op) in blk.plain_ops.iter().enumerate() {
            if oi == 0 {
                continue;
            }
            let Some(res) = op.result else { continue };
            let OpKind::Call { args, .. } = &op.kind else {
                continue;
            };
            if args.len() != 1
                || !decode_extern_desc(op, interns)
                    .is_some_and(|d| d.name == "Symbol.for" && matches!(d.op, JsOp::Call { .. }))
                || static_str_of(func, interns, &du.defs, args[0]).as_deref()
                    != Some("react.memo_cache_sentinel")
            {
                continue;
            }
            if blk.plain_ops[oi - 1].result != Some(args[0])
                || !matches!(blk.plain_ops[oi - 1].kind, OpKind::Const(ConstTree::Str(_)))
            {
                continue;
            }
            // Skip sentinels already inside a module-cache init block (`Const("v")` + `$S.v = res`).
            if blk.plain_ops.get((oi + 1)..).is_some_and(|rest| {
                rest.iter().take(3).any(|next| {
                    matches!(
                        &next.kind,
                        OpKind::Call {
                            args: next_args,
                            semantic: CallSemantic::Host(HostPayload::Marker { section, .. }),
                            ..
                        } if interns.str(*section) == Some("mires.host.propset")
                            && next_args.len() == 3
                            && next_args[2] == res
                    )
                })
            }) {
                continue;
            }
            if du.term_uses[args[0]] || du.uses[args[0]].len() != 1 {
                continue;
            }
            if du.uses[res].is_empty() && !du.term_uses[res] {
                continue;
            }
            return Some((bi, res));
        }
    }
    None
}

/// Wraps every unwrapped `Symbol.for("react.memo_cache_sentinel")` lookup in `targets` in a
/// module-scoped `HostIntrinsic::Init(Object)` cache cell so subsequent component renders read a
/// cached property instead of querying V8's global Symbol registry on every render.
pub(super) fn wrap_module_cached_sentinels(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    targets: &BTreeSet<JsName>,
) {
    // Share the cloned + `ensure_synth_interns`-extended `Arc<Interns>` across targets that enter
    // with the same `Arc<Interns>` handle (retaining strong `orig_arc` so `Arc::ptr_eq` is ABA-free).
    let mut synth_pool: Vec<(std::sync::Arc<Interns>, std::sync::Arc<Interns>, SynthIds)> =
        Vec::new();
    for fn_name in targets {
        let Some(item) = table.get(fn_name) else {
            continue;
        };
        let (Some(Ok(func)), Some(orig_interns)) = (funcs.get(fn_name), item.jir.interns()) else {
            continue;
        };
        if find_unwrapped_sentinel(func, orig_interns).is_none() {
            continue;
        }
        let orig_arc_opt = super::extract_linked_interns_arc(item);
        let (next_arc, ids_ref_idx): (Option<std::sync::Arc<Interns>>, Option<usize>) =
            if let Some(orig_arc) = orig_arc_opt {
                if let Some(pos) = synth_pool
                    .iter()
                    .position(|(a, _, _)| std::sync::Arc::ptr_eq(a, &orig_arc))
                {
                    (Some(std::sync::Arc::clone(&synth_pool[pos].1)), Some(pos))
                } else {
                    let mut cloned = (*orig_arc).clone();
                    let ids = ensure_synth_interns(&mut cloned);
                    let next_arc = std::sync::Arc::new(cloned);
                    let pos = synth_pool.len();
                    synth_pool.push((orig_arc, std::sync::Arc::clone(&next_arc), ids));
                    (Some(next_arc), Some(pos))
                }
            } else {
                (None, None)
            };

        let mut owned_fallback: Option<(Interns, SynthIds)> = None;
        if next_arc.is_none() {
            let mut cloned = orig_interns.clone();
            let ids = ensure_synth_interns(&mut cloned);
            owned_fallback = Some((cloned, ids));
        }

        let (next_ins_ref, ids_ref): (&Interns, &SynthIds) = match (&next_arc, ids_ref_idx) {
            (Some(arc), Some(pos)) => (arc.as_ref(), &synth_pool[pos].2),
            _ => {
                let (ins, ids) = owned_fallback.as_ref().expect("populated above");
                (ins, ids)
            }
        };

        let Some(Ok(func_mut)) = funcs.get_mut(fn_name) else {
            continue;
        };
        let outcome = try_rewrite_func_with_interns(func_mut, next_ins_ref, |candidate| {
            let mut wrapped = false;
            for _ in 0..8 {
                let Some((bi, sv)) = find_unwrapped_sentinel(candidate, next_ins_ref) else {
                    break;
                };
                if wrap_sentinel_in_module_cache(candidate, ids_ref, bi, sv) {
                    wrapped = true;
                } else {
                    break;
                }
            }
            wrapped.then_some((
                (),
                Evidence::StructuralOnly(
                    "cache React memo sentinel in module-level HostIntrinsic::Init(Object) cell",
                ),
            ))
        });
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = table.get_mut(fn_name) {
                if let Some(arc) = next_arc {
                    item.jir.use_shared_interns(arc);
                } else if let Some((ins, _)) = owned_fallback {
                    item.jir.use_interns(ins);
                }
            }
            *func_mut = updated;
        }
    }
}

pub(super) fn emit_arr_lit(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    elems: Vec<ValueId>,
    origin: OriginId,
) -> ValueId {
    let res = func.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    func.blocks[bb].plain_ops.push(host_marker_op(
        Some(res),
        origin,
        ids.s_arrlit,
        ids.base.s_memo_synth,
        elems,
        110,
    ));
    res
}

pub(super) fn emit_map_new(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    origin: OriginId,
) -> ValueId {
    emit_extern_call(
        func,
        bb,
        ExternCall {
            res_ty: Some(ids.base.js_val_ty),
            bytes_id: ids.map_new_bytes,
            link_name: ids.base.s_memo_synth,
            salt: 111,
        },
        Vec::new(),
        origin,
    )
    .expect("new Map() returns JsValue")
}

pub(super) fn emit_map_get(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    map: ValueId,
    key: ValueId,
    origin: OriginId,
) -> ValueId {
    emit_extern_call(
        func,
        bb,
        ExternCall {
            res_ty: Some(ids.base.js_val_ty),
            bytes_id: ids.map_get_bytes,
            link_name: ids.base.s_memo_synth,
            salt: 112,
        },
        vec![map, key],
        origin,
    )
    .expect("Map.get returns JsValue")
}

pub(super) fn emit_map_set(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    map: ValueId,
    key: ValueId,
    val: ValueId,
    origin: OriginId,
) {
    let _ = emit_extern_call(
        func,
        bb,
        ExternCall {
            res_ty: None,
            bytes_id: ids.map_set_bytes,
            link_name: ids.base.s_memo_synth,
            salt: 113,
        },
        vec![map, key, val],
        origin,
    );
}

pub(super) fn emit_map_entries(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    map: ValueId,
    origin: OriginId,
) -> ValueId {
    emit_extern_call(
        func,
        bb,
        ExternCall {
            res_ty: Some(ids.base.js_val_ty),
            bytes_id: ids.map_entries_bytes,
            link_name: ids.base.s_memo_synth,
            salt: 121,
        },
        vec![map],
        origin,
    )
    .expect("Map.entries returns iterator JsValue")
}

pub(super) fn emit_iter_next(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    iter: ValueId,
    origin: OriginId,
) -> ValueId {
    emit_extern_call(
        func,
        bb,
        ExternCall {
            res_ty: Some(ids.base.js_val_ty),
            bytes_id: ids.iter_next_bytes,
            link_name: ids.base.s_memo_synth,
            salt: 122,
        },
        vec![iter],
        origin,
    )
    .expect("Iterator.next returns result JsValue")
}

pub(super) fn emit_map_delete(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    map: ValueId,
    key: ValueId,
    origin: OriginId,
) {
    let _ = emit_extern_call(
        func,
        bb,
        ExternCall {
            res_ty: None,
            bytes_id: ids.map_delete_bytes,
            link_name: ids.base.s_memo_synth,
            salt: 123,
        },
        vec![map, key],
        origin,
    );
}

/// Emits the O(1) stale-entry check (`map.size === state[2]`) and, only when keys were deleted
/// (or a prior render unwound), sweeps entries whose trailing `entry[entry.length - 1] !== gen`.
pub(super) fn emit_sweep_stale_map_entries(
    func: &mut Func,
    ids: &SynthIds,
    bb: RBlockId,
    state: ValueId,
    gen_val: ValueId,
    cont_bb: RBlockId,
    origin: OriginId,
) {
    let map = emit_slot_get(func, bb, ids, state, 0, origin);
    let map_size = emit_prop_get_str(func, bb, ids, map, ids.s_size, origin);
    let touched = emit_slot_get(func, bb, ids, state, 2, origin);
    let all_live = emit_strict_eq(func, bb, ids, map_size, touched, origin);

    let sweep_init_bb = push_empty_block(func);
    emit_branch_bool(func, bb, ids, all_live, cont_bb, sweep_init_bb);

    let it = emit_map_entries(func, sweep_init_bb, ids, map, origin);
    let sweep_hdr_bb = push_empty_block(func);
    func.blocks[sweep_init_bb].term = RTerm::Goto(BlockTarget::bare(sweep_hdr_bb));

    let step = emit_iter_next(func, sweep_hdr_bb, ids, it, origin);
    let done_raw = emit_prop_get_str(func, sweep_hdr_bb, ids, step, ids.s_done, origin);
    let is_done = emit_read_typed(func, sweep_hdr_bb, ids, done_raw, ids.base.bool_ty, origin);
    let sweep_body_bb = push_empty_block(func);
    emit_branch_bool(func, sweep_hdr_bb, ids, is_done, cont_bb, sweep_body_bb);

    let pair = emit_prop_get_str(func, sweep_body_bb, ids, step, ids.s_value, origin);
    let entry = emit_slot_get(func, sweep_body_bb, ids, pair, 1, origin);
    let elen_raw = emit_prop_get_str(func, sweep_body_bb, ids, entry, ids.s_length, origin);
    let elen_u32 = emit_read_typed(func, sweep_body_bb, ids, elen_raw, ids.base.u32_ty, origin);
    let one_u32 = emit_const_u32(func, sweep_body_bb, ids, 1, origin);
    let last_idx = func.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
    func.blocks[sweep_body_bb].plain_ops.push(Op {
        result: Some(last_idx),
        origin,
        kind: OpKind::Binary {
            op: BinaryOp::Sub,
            l: elen_u32,
            r: one_u32,
            ty: ids.base.u32_ty,
        },
    });
    let entry_gen = emit_slot_get_val(func, sweep_body_bb, ids, entry, last_idx, origin);
    let is_live = emit_strict_eq(func, sweep_body_bb, ids, entry_gen, gen_val, origin);

    let sweep_del_bb = push_empty_block(func);
    emit_branch_bool(
        func,
        sweep_body_bb,
        ids,
        is_live,
        sweep_hdr_bb,
        sweep_del_bb,
    );

    let key = emit_slot_get(func, sweep_del_bb, ids, pair, 0, origin);
    emit_map_delete(func, sweep_del_bb, ids, map, key, origin);
    func.blocks[sweep_del_bb].term = RTerm::Goto(BlockTarget::bare(sweep_hdr_bb));
}

/// Emits an element-by-element JS `===` equality check over two plain JS arrays (`a.length ===
/// b.length && ∀i a[i] === b[i]`), jumping to `targets.on_eq` or `targets.on_ne`.
pub(super) fn emit_js_array_strict_eq(
    func: &mut Func,
    ids: &SynthIds,
    bb: RBlockId,
    (a, b): (ValueId, ValueId),
    targets: EqTargets,
    origin: OriginId,
) {
    let EqTargets {
        on_eq: eq_bb,
        on_ne: ne_bb,
    } = targets;
    let len_a_raw = emit_prop_get_str(func, bb, ids, a, ids.s_length, origin);
    let len_b_raw = emit_prop_get_str(func, bb, ids, b, ids.s_length, origin);
    let len_eq = emit_strict_eq(func, bb, ids, len_a_raw, len_b_raw, origin);
    let init_bb = push_empty_block(func);
    emit_branch_bool(func, bb, ids, len_eq, init_bb, ne_bb);

    let len_u32 = emit_read_typed(func, init_bb, ids, len_a_raw, ids.base.u32_ty, origin);
    let zero = emit_const_u32(func, init_bb, ids, 0, origin);
    let loop_bb = push_empty_block(func);
    let idx_p = func.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
    func.blocks[loop_bb].params.push(idx_p);
    func.blocks[init_bb].term = RTerm::Goto(BlockTarget {
        block: loop_bb,
        args: vec![zero],
    });

    let done = func.push_value(ids.base.bool_ty, Carrier::Baseline, origin);
    func.blocks[loop_bb].plain_ops.push(Op {
        result: Some(done),
        origin,
        kind: OpKind::Binary {
            op: BinaryOp::Eq,
            l: idx_p,
            r: len_u32,
            ty: ids.base.u32_ty,
        },
    });
    let body_bb = push_empty_block(func);
    emit_branch_bool(func, loop_bb, ids, done, eq_bb, body_bb);

    let ea = emit_slot_get_val(func, body_bb, ids, a, idx_p, origin);
    let eb = emit_slot_get_val(func, body_bb, ids, b, idx_p, origin);
    let elem_eq = emit_strict_eq(func, body_bb, ids, ea, eb, origin);
    let step_bb = push_empty_block(func);
    emit_branch_bool(func, body_bb, ids, elem_eq, step_bb, ne_bb);

    let one = emit_const_u32(func, step_bb, ids, 1, origin);
    let next_idx = func.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
    func.blocks[step_bb].plain_ops.push(Op {
        result: Some(next_idx),
        origin,
        kind: OpKind::Binary {
            op: BinaryOp::Add,
            l: idx_p,
            r: one,
            ty: ids.base.u32_ty,
        },
    });
    func.blocks[step_bb].term = RTerm::Goto(BlockTarget {
        block: loop_bb,
        args: vec![next_idx],
    });
}

pub(super) fn emit_branch_bool(
    func: &mut Func,
    bb: RBlockId,
    ids: &SynthIds,
    cond: ValueId,
    on_true: RBlockId,
    on_false: RBlockId,
) {
    func.blocks[bb].term = RTerm::Switch {
        scrut: cond,
        scrut_ty: ids.base.bool_ty,
        cases: vec![SwitchCase {
            value: 1,
            target: BlockTarget {
                block: on_true,
                args: Vec::new(),
            },
        }],
        default: BlockTarget {
            block: on_false,
            args: Vec::new(),
        },
    };
}

/// Whether values of `ty` can be compared directly via JS `===` (`StrictEq`) against a React memo
/// cache slot without a separate sentinel guard (non-float host handles, booleans, chars, <=32-bit
/// ints, fieldless enums — never floats or float-capable host handles like `State<f64>`/`JsValue`
/// due to `NaN`/`-0.0`, and never 64/128-bit ints due to ES2018 pair objects).
pub(super) fn is_direct_strict_eq_slot_ty(types: &TypeTable, ty: TypeId) -> bool {
    if (is_host_handle_like(types, ty) && !host_handle_may_be_js_float(types, ty))
        || is_fieldless_comparable_enum(types, ty)
    {
        return true;
    }
    if !is_plain_primitive_scalar(types, ty) {
        return false;
    }
    let Some(desc) = types.get(ty) else {
        return false;
    };
    matches!(
        desc.kind,
        TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer {
                width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                ..
            }
    )
}

pub(super) struct EqSynthCtx<'a> {
    pub(super) func: &'a mut Func,
    pub(super) interns: &'a Interns,
    pub(super) heap: &'a HeapPlan,
    pub(super) rcfree: &'a BTreeSet<TypeId>,
    pub(super) ids: &'a SynthIds,
    pub(super) origin: OriginId,
}

#[derive(Clone, Copy)]
pub(super) struct EqTargets {
    pub(super) on_eq: RBlockId,
    pub(super) on_ne: RBlockId,
}

#[derive(Clone, Copy)]
pub(super) struct EqPair {
    pub(super) ty: TypeId,
    pub(super) lhs: ValueId,
    pub(super) rhs: ValueId,
}

#[derive(Clone, Copy)]
pub(super) struct CacheSlot {
    pub(super) arr: ValueId,
    pub(super) slot: u32,
}

#[derive(Clone, Copy)]
pub(super) struct BoxRefFieldsDep<'a> {
    pub(super) cur_box: ValueId,
    pub(super) struct_ty: TypeId,
    pub(super) fields: &'a [SmallFieldPath],
}

impl<'a> EqSynthCtx<'a> {
    fn emit_structural_eq(
        &mut self,
        cur_bb: RBlockId,
        pair: EqPair,
        targets: EqTargets,
        skip_outer_ref_eq: bool,
    ) -> bool {
        let interns = self.interns;
        let types = &interns.types;
        let eq_class = eq_class_of_with_rcfree(interns, self.heap, self.rcfree, pair.ty);
        match eq_class {
            EqClass::Opaque => return false,
            EqClass::Zst => {
                self.func.blocks[cur_bb].term = RTerm::Goto(BlockTarget::bare(targets.on_eq));
                return true;
            }
            EqClass::HandleStrictEq => {
                if host_handle_may_be_js_float(types, pair.ty) {
                    let l_js = emit_raw_to_js(self.func, cur_bb, self.ids, pair.lhs, self.origin);
                    let r_js = emit_raw_to_js(self.func, cur_bb, self.ids, pair.rhs, self.origin);
                    let eq_raw = emit_extern_call(
                        self.func,
                        cur_bb,
                        ExternCall {
                            res_ty: Some(self.ids.base.bool_ty),
                            bytes_id: self.ids.object_is_bytes,
                            link_name: self.ids.base.s_memo_synth,
                            salt: 114,
                        },
                        vec![l_js, r_js],
                        self.origin,
                    )
                    .expect("Object.is returns bool");
                    emit_branch_bool(
                        self.func,
                        cur_bb,
                        self.ids,
                        eq_raw,
                        targets.on_eq,
                        targets.on_ne,
                    );
                    return true;
                }
                let eq =
                    emit_strict_eq(self.func, cur_bb, self.ids, pair.lhs, pair.rhs, self.origin);
                emit_branch_bool(
                    self.func,
                    cur_bb,
                    self.ids,
                    eq,
                    targets.on_eq,
                    targets.on_ne,
                );
                return true;
            }
            EqClass::RcFreeStrictEq | EqClass::StrStrictEq => {
                let l_js = emit_raw_to_js(self.func, cur_bb, self.ids, pair.lhs, self.origin);
                let r_js = emit_raw_to_js(self.func, cur_bb, self.ids, pair.rhs, self.origin);
                let eq = emit_strict_eq(self.func, cur_bb, self.ids, l_js, r_js, self.origin);
                emit_branch_bool(
                    self.func,
                    cur_bb,
                    self.ids,
                    eq,
                    targets.on_eq,
                    targets.on_ne,
                );
                return true;
            }
            _ => {}
        }
        // `classify_eq_class` peels `js.transparent` wrappers (so a single-field transparent struct
        // around a scalar/enum/string/vec reports the inner `EqClass`). Unwrap via `OpKind::Field`
        // before emitting `BinaryOp::Eq` or inner checks so every operand has the peeled SSA type.
        if let Some((desc, tf)) = types
            .get(pair.ty)
            .and_then(|d| d.js.transparent.map(|tf| (d, tf)))
        {
            let variant = matches!(
                desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Enum { .. },
                    ..
                }
            )
            .then_some(0);
            let lf = self.func.push_value(tf.ty, Carrier::Baseline, self.origin);
            let rf = self.func.push_value(tf.ty, Carrier::Baseline, self.origin);
            self.func.blocks[cur_bb].plain_ops.push(Op {
                result: Some(lf),
                origin: self.origin,
                kind: OpKind::Field {
                    base: pair.lhs,
                    variant,
                    field: tf.field.0,
                },
            });
            self.func.blocks[cur_bb].plain_ops.push(Op {
                result: Some(rf),
                origin: self.origin,
                kind: OpKind::Field {
                    base: pair.rhs,
                    variant,
                    field: tf.field.0,
                },
            });
            return self.emit_structural_eq(
                cur_bb,
                EqPair {
                    ty: tf.ty,
                    lhs: lf,
                    rhs: rf,
                },
                targets,
                skip_outer_ref_eq,
            );
        }
        match eq_class {
            EqClass::Opaque
            | EqClass::Zst
            | EqClass::HandleStrictEq
            | EqClass::RcFreeStrictEq
            | EqClass::StrStrictEq => {
                unreachable!()
            }
            EqClass::ScalarEq => {
                let eq =
                    self.func
                        .push_value(self.ids.base.bool_ty, Carrier::Baseline, self.origin);
                self.func.blocks[cur_bb].plain_ops.push(Op {
                    result: Some(eq),
                    origin: self.origin,
                    kind: OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: pair.lhs,
                        r: pair.rhs,
                        ty: pair.ty,
                    },
                });
                emit_branch_bool(
                    self.func,
                    cur_bb,
                    self.ids,
                    eq,
                    targets.on_eq,
                    targets.on_ne,
                );
                true
            }
            EqClass::FloatEq => {
                let l_js = emit_raw_to_js(self.func, cur_bb, self.ids, pair.lhs, self.origin);
                let r_js = emit_raw_to_js(self.func, cur_bb, self.ids, pair.rhs, self.origin);
                let eq_raw = emit_extern_call(
                    self.func,
                    cur_bb,
                    ExternCall {
                        res_ty: Some(self.ids.base.bool_ty),
                        bytes_id: self.ids.object_is_bytes,
                        link_name: self.ids.base.s_memo_synth,
                        salt: 114,
                    },
                    vec![l_js, r_js],
                    self.origin,
                )
                .expect("Object.is returns bool");
                emit_branch_bool(
                    self.func,
                    cur_bb,
                    self.ids,
                    eq_raw,
                    targets.on_eq,
                    targets.on_ne,
                );
                true
            }
            EqClass::NativeString => {
                let l_js = emit_raw_to_js(self.func, cur_bb, self.ids, pair.lhs, self.origin);
                let r_js = emit_raw_to_js(self.func, cur_bb, self.ids, pair.rhs, self.origin);
                let ls =
                    emit_prop_get_str(self.func, cur_bb, self.ids, l_js, self.ids.s_s, self.origin);
                let rs =
                    emit_prop_get_str(self.func, cur_bb, self.ids, r_js, self.ids.s_s, self.origin);
                let eq = emit_strict_eq(self.func, cur_bb, self.ids, ls, rs, self.origin);
                emit_branch_bool(
                    self.func,
                    cur_bb,
                    self.ids,
                    eq,
                    targets.on_eq,
                    targets.on_ne,
                );
                true
            }
            EqClass::NativeVec(elem_ty) => self.emit_native_vec_eq(
                cur_bb,
                pair.ty,
                elem_ty,
                (pair.lhs, pair.rhs),
                targets,
                skip_outer_ref_eq,
            ),
            EqClass::Structural => self.emit_aggregate_eq(cur_bb, pair, targets),
        }
    }

    fn emit_native_vec_eq(
        &mut self,
        cur_bb: RBlockId,
        vec_ty: TypeId,
        elem_ty: TypeId,
        vals: (ValueId, ValueId),
        targets: EqTargets,
        skip_outer_ref_eq: bool,
    ) -> bool {
        let (lhs, rhs) = vals;
        let ids = self.ids;
        let origin = self.origin;
        let types = &self.interns.types;
        let is_bare = self.heap.is_bare_arr_vec(types, vec_ty);
        let l_js = emit_raw_to_js(self.func, cur_bb, ids, lhs, origin);
        let r_js = emit_raw_to_js(self.func, cur_bb, ids, rhs, origin);
        let check_len_bb = if skip_outer_ref_eq {
            cur_bb
        } else {
            let same_ref = emit_strict_eq(self.func, cur_bb, ids, l_js, r_js, origin);
            let next = push_empty_block(self.func);
            emit_branch_bool(self.func, cur_bb, ids, same_ref, targets.on_eq, next);
            next
        };

        let len_prop = if is_bare { ids.s_length } else { ids.s_len };
        let len_l_raw = emit_prop_get_str(self.func, check_len_bb, ids, l_js, len_prop, origin);
        let len_r_raw = emit_prop_get_str(self.func, check_len_bb, ids, r_js, len_prop, origin);
        let len_l = emit_read_typed(
            self.func,
            check_len_bb,
            ids,
            len_l_raw,
            ids.base.u32_ty,
            origin,
        );
        let len_r = emit_read_typed(
            self.func,
            check_len_bb,
            ids,
            len_r_raw,
            ids.base.u32_ty,
            origin,
        );
        let len_eq = self
            .func
            .push_value(ids.base.bool_ty, Carrier::Baseline, origin);
        self.func.blocks[check_len_bb].plain_ops.push(Op {
            result: Some(len_eq),
            origin,
            kind: OpKind::Binary {
                op: BinaryOp::Eq,
                l: len_l,
                r: len_r,
                ty: ids.base.u32_ty,
            },
        });
        if types.is_zst(elem_ty) {
            emit_branch_bool(
                self.func,
                check_len_bb,
                ids,
                len_eq,
                targets.on_eq,
                targets.on_ne,
            );
            return true;
        }

        let init_loop_bb = push_empty_block(self.func);
        emit_branch_bool(
            self.func,
            check_len_bb,
            ids,
            len_eq,
            init_loop_bb,
            targets.on_ne,
        );

        let (buf_l, buf_r) = if is_bare {
            (l_js, r_js)
        } else {
            (
                emit_prop_get_str(self.func, init_loop_bb, ids, l_js, ids.s_buf, origin),
                emit_prop_get_str(self.func, init_loop_bb, ids, r_js, ids.s_buf, origin),
            )
        };
        self.emit_indexed_elem_loop(init_loop_bb, elem_ty, (buf_l, buf_r), len_l, targets)
    }

    fn emit_indexed_elem_loop(
        &mut self,
        init_bb: RBlockId,
        elem_ty: TypeId,
        bufs: (ValueId, ValueId),
        len_val: ValueId,
        targets: EqTargets,
    ) -> bool {
        let (buf_l, buf_r) = bufs;
        let ids = self.ids;
        let origin = self.origin;
        let zero = emit_const_u32(self.func, init_bb, ids, 0, origin);

        let hdr_bb = push_empty_block(self.func);
        let idx_param = self
            .func
            .push_value(ids.base.u32_ty, Carrier::Baseline, origin);
        self.func.blocks[hdr_bb].params.push(idx_param);
        self.func.blocks[init_bb].term = RTerm::Goto(BlockTarget {
            block: hdr_bb,
            args: vec![zero],
        });

        let done = self
            .func
            .push_value(ids.base.bool_ty, Carrier::Baseline, origin);
        self.func.blocks[hdr_bb].plain_ops.push(Op {
            result: Some(done),
            origin,
            kind: OpKind::Binary {
                op: BinaryOp::Eq,
                l: idx_param,
                r: len_val,
                ty: ids.base.u32_ty,
            },
        });
        let body_bb = push_empty_block(self.func);
        emit_branch_bool(self.func, hdr_bb, ids, done, targets.on_eq, body_bb);

        let el_l_raw = emit_slot_get_val(self.func, body_bb, ids, buf_l, idx_param, origin);
        let el_r_raw = emit_slot_get_val(self.func, body_bb, ids, buf_r, idx_param, origin);
        let el_l = emit_raw_from_js(self.func, body_bb, ids, el_l_raw, elem_ty, origin);
        let el_r = emit_raw_from_js(self.func, body_bb, ids, el_r_raw, elem_ty, origin);

        let step_bb = push_empty_block(self.func);
        if !self.emit_structural_eq(
            body_bb,
            EqPair {
                ty: elem_ty,
                lhs: el_l,
                rhs: el_r,
            },
            EqTargets {
                on_eq: step_bb,
                on_ne: targets.on_ne,
            },
            false,
        ) {
            return false;
        }
        let one = emit_const_u32(self.func, step_bb, ids, 1, origin);
        let next_idx = self
            .func
            .push_value(ids.base.u32_ty, Carrier::Baseline, origin);
        self.func.blocks[step_bb].plain_ops.push(Op {
            result: Some(next_idx),
            origin,
            kind: OpKind::Binary {
                op: BinaryOp::Add,
                l: idx_param,
                r: one,
                ty: ids.base.u32_ty,
            },
        });
        self.func.blocks[step_bb].term = RTerm::Goto(BlockTarget {
            block: hdr_bb,
            args: vec![next_idx],
        });
        true
    }

    fn emit_aggregate_eq(&mut self, cur_bb: RBlockId, pair: EqPair, targets: EqTargets) -> bool {
        let types = &self.interns.types;
        let Some(desc) = types.get(pair.ty) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Tuple(elems) => {
                let fields: Vec<(u32, TypeId)> = elems
                    .iter()
                    .enumerate()
                    .filter(|&(_, &ft)| !types.is_zst(ft))
                    .map(|(i, &ft)| (i as u32, ft))
                    .collect();
                self.emit_field_list_eq(cur_bb, None, &fields, (pair.lhs, pair.rhs), targets)
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                let non_zst: Vec<(u32, TypeId)> = fields
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| !types.is_zst(f.ty))
                    .map(|(i, f)| (i as u32, f.ty))
                    .collect();
                self.emit_field_list_eq(cur_bb, None, &non_zst, (pair.lhs, pair.rhs), targets)
            }
            TypeKind::Array { element, length } => {
                let elem_ty = *element;
                let Ok(arr_len) = u32::try_from(*length) else {
                    return false;
                };
                if arr_len == 0 || types.is_zst(elem_ty) {
                    self.func.blocks[cur_bb].term = RTerm::Goto(BlockTarget::bare(targets.on_eq));
                    return true;
                }
                let l_js = emit_raw_to_js(self.func, cur_bb, self.ids, pair.lhs, self.origin);
                let r_js = emit_raw_to_js(self.func, cur_bb, self.ids, pair.rhs, self.origin);
                let zero = emit_const_u32(self.func, cur_bb, self.ids, 0, self.origin);
                let len_v = emit_const_u32(self.func, cur_bb, self.ids, arr_len, self.origin);
                self.emit_array_elem_loop(cur_bb, elem_ty, (l_js, r_js), (zero, len_v), targets)
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => self.emit_enum_eq(cur_bb, variants.as_slice(), (pair.lhs, pair.rhs), targets),
            _ => false,
        }
    }

    fn emit_array_elem_loop(
        &mut self,
        cur_bb: RBlockId,
        elem_ty: TypeId,
        arrays: (ValueId, ValueId),
        bounds: (ValueId, ValueId),
        targets: EqTargets,
    ) -> bool {
        let (l_js, r_js) = arrays;
        let (zero, len_v) = bounds;
        let ids = self.ids;
        let origin = self.origin;
        let hdr_bb = push_empty_block(self.func);
        let idx_param = self
            .func
            .push_value(ids.base.u32_ty, Carrier::Baseline, origin);
        self.func.blocks[hdr_bb].params.push(idx_param);
        self.func.blocks[cur_bb].term = RTerm::Goto(BlockTarget {
            block: hdr_bb,
            args: vec![zero],
        });
        let done = self
            .func
            .push_value(ids.base.bool_ty, Carrier::Baseline, origin);
        self.func.blocks[hdr_bb].plain_ops.push(Op {
            result: Some(done),
            origin,
            kind: OpKind::Binary {
                op: BinaryOp::Eq,
                l: idx_param,
                r: len_v,
                ty: ids.base.u32_ty,
            },
        });
        let body_bb = push_empty_block(self.func);
        emit_branch_bool(self.func, hdr_bb, ids, done, targets.on_eq, body_bb);
        let el_l_raw = emit_slot_get_val(self.func, body_bb, ids, l_js, idx_param, origin);
        let el_r_raw = emit_slot_get_val(self.func, body_bb, ids, r_js, idx_param, origin);
        let el_l = emit_raw_from_js(self.func, body_bb, ids, el_l_raw, elem_ty, origin);
        let el_r = emit_raw_from_js(self.func, body_bb, ids, el_r_raw, elem_ty, origin);
        let step_bb = push_empty_block(self.func);
        if !self.emit_structural_eq(
            body_bb,
            EqPair {
                ty: elem_ty,
                lhs: el_l,
                rhs: el_r,
            },
            EqTargets {
                on_eq: step_bb,
                on_ne: targets.on_ne,
            },
            false,
        ) {
            return false;
        }
        let one = emit_const_u32(self.func, step_bb, ids, 1, origin);
        let next_idx = self
            .func
            .push_value(ids.base.u32_ty, Carrier::Baseline, origin);
        self.func.blocks[step_bb].plain_ops.push(Op {
            result: Some(next_idx),
            origin,
            kind: OpKind::Binary {
                op: BinaryOp::Add,
                l: idx_param,
                r: one,
                ty: ids.base.u32_ty,
            },
        });
        self.func.blocks[step_bb].term = RTerm::Goto(BlockTarget {
            block: hdr_bb,
            args: vec![next_idx],
        });
        true
    }

    fn emit_enum_eq(
        &mut self,
        cur_bb: RBlockId,
        variants: &[mires_object::jir::types::VariantDescriptor],
        vals: (ValueId, ValueId),
        targets: EqTargets,
    ) -> bool {
        let (lhs, rhs) = vals;
        let ids = self.ids;
        let origin = self.origin;
        let types = &self.interns.types;
        if variants.is_empty() {
            self.func.blocks[cur_bb].term = RTerm::Goto(BlockTarget::bare(targets.on_eq));
            return true;
        }
        // Ensure all discriminants fit in u32 for our synthesized `u32` discriminant.
        if variants
            .iter()
            .any(|v| u32::try_from(v.logical_discr).is_err())
        {
            return false;
        }
        let dl = self
            .func
            .push_value(ids.base.u32_ty, Carrier::Baseline, origin);
        let dr = self
            .func
            .push_value(ids.base.u32_ty, Carrier::Baseline, origin);
        self.func.blocks[cur_bb].plain_ops.push(Op {
            result: Some(dl),
            origin,
            kind: OpKind::Discriminant(lhs),
        });
        self.func.blocks[cur_bb].plain_ops.push(Op {
            result: Some(dr),
            origin,
            kind: OpKind::Discriminant(rhs),
        });
        let disc_eq = self
            .func
            .push_value(ids.base.bool_ty, Carrier::Baseline, origin);
        self.func.blocks[cur_bb].plain_ops.push(Op {
            result: Some(disc_eq),
            origin,
            kind: OpKind::Binary {
                op: BinaryOp::Eq,
                l: dl,
                r: dr,
                ty: ids.base.u32_ty,
            },
        });
        let any_payload = variants
            .iter()
            .any(|v| v.fields.iter().any(|f| !types.is_zst(f.ty)));
        if !any_payload {
            emit_branch_bool(
                self.func,
                cur_bb,
                ids,
                disc_eq,
                targets.on_eq,
                targets.on_ne,
            );
            return true;
        }
        let dispatch_bb = push_empty_block(self.func);
        emit_branch_bool(self.func, cur_bb, ids, disc_eq, dispatch_bb, targets.on_ne);

        let mut cases = Vec::with_capacity(variants.len());
        for (vi, variant) in variants.iter().enumerate() {
            let non_zst: Vec<(u32, TypeId)> = variant
                .fields
                .iter()
                .enumerate()
                .filter(|(_, f)| !types.is_zst(f.ty))
                .map(|(i, f)| (i as u32, f.ty))
                .collect();
            let discr_u128 =
                u128::from(u32::try_from(variant.logical_discr).expect("checked u32 discriminant"));
            if non_zst.is_empty() {
                cases.push(SwitchCase {
                    value: discr_u128,
                    target: BlockTarget::bare(targets.on_eq),
                });
            } else {
                let arm_bb = push_empty_block(self.func);
                if !self.emit_field_list_eq(arm_bb, Some(vi as u32), &non_zst, (lhs, rhs), targets)
                {
                    return false;
                }
                cases.push(SwitchCase {
                    value: discr_u128,
                    target: BlockTarget::bare(arm_bb),
                });
            }
        }
        self.func.blocks[dispatch_bb].term = RTerm::Switch {
            scrut: dl,
            scrut_ty: ids.base.u32_ty,
            cases,
            default: BlockTarget::bare(targets.on_ne),
        };
        true
    }

    fn emit_field_list_eq(
        &mut self,
        mut bb: RBlockId,
        variant: Option<u32>,
        fields: &[(u32, TypeId)],
        vals: (ValueId, ValueId),
        targets: EqTargets,
    ) -> bool {
        let (lhs, rhs) = vals;
        let origin = self.origin;
        if fields.is_empty() {
            self.func.blocks[bb].term = RTerm::Goto(BlockTarget::bare(targets.on_eq));
            return true;
        }
        for (idx, &(fi, fty)) in fields.iter().enumerate() {
            let lf = self.func.push_value(fty, Carrier::Baseline, origin);
            let rf = self.func.push_value(fty, Carrier::Baseline, origin);
            self.func.blocks[bb].plain_ops.push(Op {
                result: Some(lf),
                origin,
                kind: OpKind::Field {
                    base: lhs,
                    variant,
                    field: fi,
                },
            });
            self.func.blocks[bb].plain_ops.push(Op {
                result: Some(rf),
                origin,
                kind: OpKind::Field {
                    base: rhs,
                    variant,
                    field: fi,
                },
            });
            let next_eq = if idx + 1 < fields.len() {
                push_empty_block(self.func)
            } else {
                targets.on_eq
            };
            if !self.emit_structural_eq(
                bb,
                EqPair {
                    ty: fty,
                    lhs: lf,
                    rhs: rf,
                },
                EqTargets {
                    on_eq: next_eq,
                    on_ne: targets.on_ne,
                },
                false,
            ) {
                return false;
            }
            bb = next_eq;
        }
        true
    }

    fn emit_project_path_pair(
        &mut self,
        bb: RBlockId,
        mut cur_ty: TypeId,
        vals: (ValueId, ValueId),
        path: &SmallFieldPath,
    ) -> Option<(ValueId, ValueId)> {
        let types = &self.interns.types;
        let origin = self.origin;
        let (mut lhs, mut rhs) = vals;
        for &field_idx in &path.fields[..usize::from(path.len)] {
            let peeled = types.peeled(cur_ty);
            let desc = types.get(peeled)?;
            let next_ty = match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => {
                    fields
                        .get(mires_object::jir::types::FieldIdx(field_idx))?
                        .ty
                }
                TypeKind::Tuple(elems) => *elems.get(field_idx as usize)?,
                _ => return None,
            };
            let nl = self.func.push_value(next_ty, Carrier::Baseline, origin);
            let nr = self.func.push_value(next_ty, Carrier::Baseline, origin);
            self.func.blocks[bb].plain_ops.push(Op {
                result: Some(nl),
                origin,
                kind: OpKind::Field {
                    base: lhs,
                    variant: None,
                    field: field_idx,
                },
            });
            self.func.blocks[bb].plain_ops.push(Op {
                result: Some(nr),
                origin,
                kind: OpKind::Field {
                    base: rhs,
                    variant: None,
                    field: field_idx,
                },
            });
            lhs = nl;
            rhs = nr;
            cur_ty = next_ty;
        }
        Some((lhs, rhs))
    }
}

/// Emits a short-circuiting structural equality CFG starting at `cur_bb` that jumps to
/// `targets.on_eq` iff `pair.lhs` and `pair.rhs` (both of type `pair.ty`) are structurally
/// identical, else `targets.on_ne`.
pub(super) fn emit_structural_eq(
    ctx: &mut EqSynthCtx<'_>,
    cur_bb: RBlockId,
    pair: EqPair,
    targets: EqTargets,
) -> bool {
    ctx.emit_structural_eq(cur_bb, pair, targets, false)
}

/// Emits an O(1) reference-identity dependency check (`slot.arr[slot.slot] === RawToJs(dep_val)`)
/// for a value directly produced by a post-dominated `retain_if_equal` scope in the same function.
pub(super) fn emit_ref_eq_dep_check_from_slot(
    ctx: &mut EqSynthCtx<'_>,
    cur_bb: RBlockId,
    slot: CacheSlot,
    dep_val: ValueId,
    targets: EqTargets,
) {
    let prev_raw = emit_slot_get(ctx.func, cur_bb, ctx.ids, slot.arr, slot.slot, ctx.origin);
    let cur_raw = emit_raw_to_js(ctx.func, cur_bb, ctx.ids, dep_val, ctx.origin);
    let eq = emit_strict_eq(ctx.func, cur_bb, ctx.ids, prev_raw, cur_raw, ctx.origin);
    emit_branch_bool(ctx.func, cur_bb, ctx.ids, eq, targets.on_eq, targets.on_ne);
}

/// Whether a dependency of `ty` compares directly against a React memo cache slot without needing a
/// separate `Symbol.for("react.memo_cache_sentinel")` guard.
///
/// Holds for ZSTs, `===`-direct handles/scalars/fieldless enums, `RcFreeStrictEq`/`StrStrictEq`,
/// and `FloatEq` (`Object.is(Symbol.for(...), number)` is strictly `false`, while preserving
/// exact `NaN`/`-0.0` semantics).
pub(super) fn dep_ty_skips_sentinel(
    interns: &Interns,
    heap: &HeapPlan,
    rcfree: &BTreeSet<TypeId>,
    ty: TypeId,
) -> bool {
    let eq_cls = eq_class_of_with_rcfree(interns, heap, rcfree, ty);
    matches!(
        eq_cls,
        EqClass::Zst
            | EqClass::HandleStrictEq
            | EqClass::RcFreeStrictEq
            | EqClass::StrStrictEq
            | EqClass::FloatEq
    ) || is_direct_strict_eq_slot_ty(&interns.types, ty)
}

/// Emits a dependency check comparing `slot.arr[slot.slot]` against `dep_val: dep_ty` (with
/// sentinel handling and structural equality fallback when applicable).
pub(super) fn emit_dep_check_from_slot(
    ctx: &mut EqSynthCtx<'_>,
    cur_bb: RBlockId,
    slot: CacheSlot,
    sentinel_opt: Option<ValueId>,
    (dep_val, dep_ty): (ValueId, TypeId),
    targets: EqTargets,
) -> bool {
    let EqTargets {
        on_eq: on_hit,
        on_ne: on_miss,
    } = targets;
    let origin = ctx.origin;
    let types = &ctx.interns.types;
    let eq_cls = eq_class_of_with_rcfree(ctx.interns, ctx.heap, ctx.rcfree, dep_ty);
    if eq_cls == EqClass::Zst {
        ctx.func.blocks[cur_bb].term = RTerm::Goto(BlockTarget::bare(on_hit));
        return true;
    }
    if eq_cls == EqClass::Opaque {
        return false;
    }

    let prev_raw = emit_slot_get(ctx.func, cur_bb, ctx.ids, slot.arr, slot.slot, origin);
    if is_direct_strict_eq_slot_ty(types, dep_ty) {
        let eq = emit_strict_eq(ctx.func, cur_bb, ctx.ids, prev_raw, dep_val, origin);
        emit_branch_bool(ctx.func, cur_bb, ctx.ids, eq, on_hit, on_miss);
        return true;
    }
    if matches!(eq_cls, EqClass::RcFreeStrictEq | EqClass::StrStrictEq) {
        let cur_raw = emit_raw_to_js(ctx.func, cur_bb, ctx.ids, dep_val, origin);
        let eq = emit_strict_eq(ctx.func, cur_bb, ctx.ids, prev_raw, cur_raw, origin);
        emit_branch_bool(ctx.func, cur_bb, ctx.ids, eq, on_hit, on_miss);
        return true;
    }
    if matches!(eq_cls, EqClass::FloatEq | EqClass::HandleStrictEq) {
        // `Object.is(Symbol.for(...), value)` is always `false`, so floats and float-capable host
        // handles (`State<f64>`, `HostBox<f64>`, `JsValue`) need no separate sentinel check while
        // preserving `Object.is(NaN, NaN) === true` and `Object.is(-0.0, +0.0) === false`.
        let cur_raw = emit_raw_to_js(ctx.func, cur_bb, ctx.ids, dep_val, origin);
        let eq = emit_extern_call(
            ctx.func,
            cur_bb,
            ExternCall {
                res_ty: Some(ctx.ids.base.bool_ty),
                bytes_id: ctx.ids.object_is_bytes,
                link_name: ctx.ids.base.s_memo_synth,
                salt: 114,
            },
            vec![prev_raw, cur_raw],
            origin,
        )
        .expect("Object.is returns bool");
        emit_branch_bool(ctx.func, cur_bb, ctx.ids, eq, on_hit, on_miss);
        return true;
    }

    // Check `prev_raw === sentinel` first so we never dereference/unpack the sentinel symbol.
    let sentinel =
        sentinel_opt.unwrap_or_else(|| emit_sentinel_val(ctx.func, cur_bb, ctx.ids, origin));
    let is_sent = emit_strict_eq(ctx.func, cur_bb, ctx.ids, prev_raw, sentinel, origin);
    let non_sent_bb = push_empty_block(ctx.func);
    emit_branch_bool(ctx.func, cur_bb, ctx.ids, is_sent, on_miss, non_sent_bb);

    // Fast-path O(1) reference identity hit for non-float aggregates/strings/vecs (`prev === cur`).
    // Skip `===` whenever `dep_ty` can directly hold a JS float (`FloatEq`, or a direct
    // specialized enum such as `Option<f64>`, `Result<f64, E>`, or `TypeofUnion` with a float
    // payload), because `-0.0 === +0.0` would conflate distinct sign bits.
    let did_ref_eq =
        !matches!(eq_cls, EqClass::FloatEq) && !direct_value_may_be_float(types, dep_ty);
    let cmp_bb = if did_ref_eq {
        let cur_raw = emit_raw_to_js(ctx.func, non_sent_bb, ctx.ids, dep_val, origin);
        let ref_eq = emit_strict_eq(ctx.func, non_sent_bb, ctx.ids, prev_raw, cur_raw, origin);
        let slow_bb = push_empty_block(ctx.func);
        emit_branch_bool(ctx.func, non_sent_bb, ctx.ids, ref_eq, on_hit, slow_bb);
        slow_bb
    } else {
        non_sent_bb
    };

    let prev_val = emit_raw_from_js(ctx.func, cmp_bb, ctx.ids, prev_raw, dep_ty, origin);
    ctx.emit_structural_eq(
        cmp_bb,
        EqPair {
            ty: dep_ty,
            lhs: prev_val,
            rhs: dep_val,
        },
        targets,
        did_ref_eq,
    )
}

/// Returns `true` when `ty` may lower directly (`!is_indirect`) to a JS floating-point `number`
/// (either a bare float or a direct specialized enum carrying a float variant), so a `prev === cur`
/// fast path would unsoundly conflate `-0.0` and `+0.0`.
fn direct_value_may_be_float(types: &TypeTable, ty: TypeId) -> bool {
    direct_value_may_be_float_rec(types, ty, 16)
}

fn direct_value_may_be_float_rec(types: &TypeTable, mut cur: TypeId, budget: u8) -> bool {
    for _ in 0..budget {
        cur = types.peeled(cur);
        let Some(desc) = types.get(cur) else {
            return true;
        };
        if matches!(desc.kind, TypeKind::Float(_))
            || (is_host_handle_like(types, cur) && host_handle_may_be_js_float(types, cur))
        {
            return true;
        }
        if desc.js.is_indirect {
            return false;
        }
        let TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &desc.kind
        else {
            return false;
        };
        match types.enum_repr(cur) {
            Some(EnumRepr::Specialized(
                SpecializedEnumRepr::NullNiche { some_variant, .. }
                | SpecializedEnumRepr::SentinelNiche { some_variant, .. },
            )) => {
                let Some(v) = variants.get(some_variant) else {
                    return true;
                };
                let Some(f) = v.fields.iter().find(|f| !types.is_zst(f.ty)) else {
                    return false;
                };
                cur = f.ty;
            }
            Some(EnumRepr::Specialized(SpecializedEnumRepr::ErrBox {
                ok_variant,
                ok_field,
                ..
            })) => {
                let Some(f) = variants
                    .get(ok_variant)
                    .and_then(|v| v.fields.get(ok_field))
                else {
                    return true;
                };
                cur = f.ty;
            }
            Some(EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(tu))) => {
                if budget <= 1 {
                    return true;
                }
                return tu.variants().iter().enumerate().any(|(vi, tv)| {
                    tv.field_idx().is_some_and(|fi| {
                        variants
                            .get(VariantIdx(vi as u32))
                            .and_then(|v| v.fields.get(fi))
                            .is_none_or(|f| direct_value_may_be_float_rec(types, f.ty, budget - 1))
                    })
                });
            }
            Some(EnumRepr::Specialized(
                SpecializedEnumRepr::ZeroNicheU32 { .. } | SpecializedEnumRepr::TaggedInt(_),
            )) => return false,
            _ => return false,
        }
    }
    true
}

/// Emits a field-precise `HostBox<Struct>` dependency check: fast-path `prev_box === cur_box`,
/// slow-path structural comparison of `box_dep.fields` on `prev_box.$v` vs `cur_box.$v` (updating
/// the stored handle on slow-path hit so subsequent renders hit in O(1)).
pub(super) fn emit_boxref_fields_check_from_slot(
    ctx: &mut EqSynthCtx<'_>,
    cur_bb: RBlockId,
    slot: CacheSlot,
    sentinel: ValueId,
    box_dep: BoxRefFieldsDep<'_>,
    targets: EqTargets,
) -> bool {
    let EqTargets {
        on_eq: on_hit,
        on_ne: on_miss,
    } = targets;
    let BoxRefFieldsDep {
        cur_box,
        struct_ty,
        fields,
    } = box_dep;
    let origin = ctx.origin;
    let prev_box = emit_slot_get(ctx.func, cur_bb, ctx.ids, slot.arr, slot.slot, origin);
    let same_box = emit_strict_eq(ctx.func, cur_bb, ctx.ids, prev_box, cur_box, origin);
    let check_sent_bb = push_empty_block(ctx.func);
    emit_branch_bool(ctx.func, cur_bb, ctx.ids, same_box, on_hit, check_sent_bb);

    let is_sent = emit_strict_eq(ctx.func, check_sent_bb, ctx.ids, prev_box, sentinel, origin);
    let slow_bb = push_empty_block(ctx.func);
    emit_branch_bool(ctx.func, check_sent_bb, ctx.ids, is_sent, on_miss, slow_bb);

    let prev_v_raw = emit_prop_get_str(
        ctx.func,
        slow_bb,
        ctx.ids,
        prev_box,
        ctx.ids.s_box_val,
        origin,
    );
    let prev_undef = emit_is_undefined(ctx.func, slow_bb, ctx.ids, prev_v_raw, origin);
    let check_cur_bb = push_empty_block(ctx.func);
    emit_branch_bool(
        ctx.func,
        slow_bb,
        ctx.ids,
        prev_undef,
        on_miss,
        check_cur_bb,
    );

    let cur_v_raw = emit_prop_get_str(
        ctx.func,
        check_cur_bb,
        ctx.ids,
        cur_box,
        ctx.ids.s_box_val,
        origin,
    );
    let cur_undef = emit_is_undefined(ctx.func, check_cur_bb, ctx.ids, cur_v_raw, origin);
    let compare_bb = push_empty_block(ctx.func);
    emit_branch_bool(
        ctx.func,
        check_cur_bb,
        ctx.ids,
        cur_undef,
        on_miss,
        compare_bb,
    );

    let prev_struct =
        emit_raw_from_js(ctx.func, compare_bb, ctx.ids, prev_v_raw, struct_ty, origin);
    let cur_struct = emit_raw_from_js(ctx.func, compare_bb, ctx.ids, cur_v_raw, struct_ty, origin);

    let update_hit_bb = push_empty_block(ctx.func);
    emit_slot_set(
        ctx.func,
        update_hit_bb,
        ctx.ids,
        slot.arr,
        slot.slot,
        cur_box,
        origin,
    );
    ctx.func.blocks[update_hit_bb].term = RTerm::Goto(BlockTarget::bare(on_hit));

    let mut bb = compare_bb;
    for (idx, path) in fields.iter().enumerate() {
        let Some(leaf_ty) = field_path_ty(&ctx.interns.types, struct_ty, path) else {
            return false;
        };
        let Some((pf, cf)) =
            ctx.emit_project_path_pair(bb, struct_ty, (prev_struct, cur_struct), path)
        else {
            return false;
        };
        let next_ok = if idx + 1 < fields.len() {
            push_empty_block(ctx.func)
        } else {
            update_hit_bb
        };
        if !ctx.emit_structural_eq(
            bb,
            EqPair {
                ty: leaf_ty,
                lhs: pf,
                rhs: cf,
            },
            EqTargets {
                on_eq: next_ok,
                on_ne: on_miss,
            },
            false,
        ) {
            return false;
        }
        bb = next_ok;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::repr::FuncBuilder;
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, InlineHint, Signature};
    use mires_object::jir::types::{
        FieldDescriptor, FieldIdx, FieldKey, NominalAbi, PinnedBoundary, StructMeta,
        TransparentField,
    };

    #[test]
    fn structural_eq_peels_transparent_scalar_wrapper_before_binary_eq() {
        let mut interns = Interns::new();
        let ids = ensure_synth_interns(&mut interns);
        let inner_ty = ids.base.bool_ty;
        let wrap_ty = TypeId(0xDEAD_BEEF_1234_5678);
        let name_id = interns.intern_str("WrapBool");
        let field_desc = FieldDescriptor {
            key: FieldKey::Index(0),
            ty: inner_ty,
            offset: 0,
        };
        let wrap_js = JsFacts {
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: inner_ty,
            }),
            ..JsFacts::plain(inner_ty)
        };
        interns.intern_type(TypeDescriptor {
            id: wrap_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 4242,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: name_id,
                    fields: IndexVec::from(vec![field_desc]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: wrap_js,
        });

        let heap = HeapPlan::default();
        let empty_rcfree = BTreeSet::new();
        assert_eq!(
            eq_class_of_with_rcfree(&interns, &heap, &empty_rcfree, wrap_ty),
            EqClass::ScalarEq
        );

        let o = OriginId(0);
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 9001,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![wrap_ty, wrap_ty],
                result: ids.base.bool_ty,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let a = b.param(wrap_ty, o);
        let b_val = b.param(wrap_ty, o);
        let eq_bb = b.block();
        let ne_bb = b.block();
        let t = b.op(
            eq_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            ids.base.bool_ty,
            o,
        );
        let f = b.op(
            ne_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            ids.base.bool_ty,
            o,
        );
        b.terminate(eq_bb, RTerm::Return(Some(t)));
        b.terminate(ne_bb, RTerm::Return(Some(f)));
        b.terminate(entry, RTerm::Unreachable);
        let mut func = b.finish();

        let mut eq_ctx = EqSynthCtx {
            func: &mut func,
            interns: &interns,
            heap: &heap,
            rcfree: &empty_rcfree,
            ids: &ids,
            origin: o,
        };
        assert!(emit_structural_eq(
            &mut eq_ctx,
            entry,
            EqPair {
                ty: wrap_ty,
                lhs: a,
                rhs: b_val,
            },
            EqTargets {
                on_eq: eq_bb,
                on_ne: ne_bb,
            },
        ));
        func.verify(&interns.types)
            .expect("synthesized eq on transparent scalar wrapper must verify");
        let bin_eq = func.blocks[entry]
            .plain_ops
            .iter()
            .find_map(|op| match op.kind {
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    ty,
                    ..
                } => Some(ty),
                _ => None,
            })
            .expect("must emit BinaryOp::Eq");
        assert_eq!(
            bin_eq, inner_ty,
            "BinaryOp::Eq must compare peeled inner scalar, not transparent wrapper"
        );
    }

    #[test]
    fn rcfree_freeze_rc_classifies_as_strict_eq_and_refcell_or_non_rcfree_stays_opaque() {
        let mut interns = Interns::new();
        let ids = ensure_synth_interns(&mut interns);
        let heap = HeapPlan::default();
        let row_ty = TypeId(0xAA01);
        let ptr_ty = TypeId(0xAA02);
        let rc_row_ty = TypeId(0xAA03);
        let uc_ty = TypeId(0xAA04);
        let rc_uc_ty = TypeId(0xAA05);
        let row_name = interns.intern_str("RowData");
        let rc_name = interns.intern_str("alloc::rc::Rc");
        let uc_name = interns.intern_str("UnsafeCell");
        let id_field = interns.intern_str("id");
        let ptr_field = interns.intern_str("ptr");
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let mut rc_layout = LayoutFacts::sized(4, align4);
        rc_layout.drop = mires_object::jir::types::DropKind::Own;
        let row_js = JsFacts {
            is_indirect: true,
            ..JsFacts::plain(row_ty)
        };
        interns.intern_type(TypeDescriptor {
            id: row_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 101,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: row_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(id_field),
                        ty: ids.base.u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: row_js,
        });
        interns.intern_type(TypeDescriptor {
            id: ptr_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: row_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts::plain(ptr_ty),
        });
        let rc_js = JsFacts {
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: ptr_ty,
            }),
            ..JsFacts::plain(ptr_ty)
        };
        interns.intern_type(TypeDescriptor {
            id: rc_row_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 102,
                },
                args: vec![row_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: rc_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(ptr_field),
                        ty: ptr_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Rc(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..StructMeta::default()
                    },
                },
            },
            layout: rc_layout,
            js: rc_js.clone(),
        });
        interns.intern_type(TypeDescriptor {
            id: uc_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 103,
                },
                args: vec![ids.base.u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: uc_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(id_field),
                        ty: ids.base.u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(uc_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: rc_uc_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 104,
                },
                args: vec![uc_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: rc_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(ptr_field),
                        ty: ptr_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Rc(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..StructMeta::default()
                    },
                },
            },
            layout: rc_layout,
            js: rc_js,
        });

        let empty = BTreeSet::new();
        assert_eq!(
            eq_class_of_with_rcfree(&interns, &heap, &empty, rc_row_ty),
            EqClass::Opaque,
            "non-rcfree Rc<RowData> must remain Opaque"
        );
        let rcfree = BTreeSet::from([rc_row_ty, rc_uc_ty]);
        assert_eq!(
            eq_class_of_with_rcfree(&interns, &heap, &rcfree, rc_row_ty),
            EqClass::RcFreeStrictEq,
            "committed rcfree deeply-Freeze Rc<RowData> must use O(1) RcFreeStrictEq"
        );
        assert_eq!(
            eq_class_of_with_rcfree(&interns, &heap, &rcfree, rc_uc_ty),
            EqClass::Opaque,
            "committed rcfree Rc<UnsafeCell<T>> MUST fail closed as Opaque"
        );
    }

    struct StrRefEqFixture {
        interns: Interns,
        ids: SynthIds,
        ref_str_ty: TypeId,
        mut_str_ty: TypeId,
        raw_str_ty: TypeId,
        ref_u32_slice_ty: TypeId,
        opt_str_ty: TypeId,
        styled_ty: TypeId,
    }

    fn build_str_ref_eq_fixture() -> StrRefEqFixture {
        use mires_object::jir::types::{
            EnumMeta, EnumTagLayout, JsShape, PointerForm, VariantDescriptor, WireEnumRepr,
        };

        let mut interns = Interns::new();
        let ids = ensure_synth_interns(&mut interns);
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let align1 = std::num::NonZeroU64::MIN;

        let str_ty = TypeId(0xBB01);
        let ref_str_ty = TypeId(0xBB02);
        let mut_str_ty = TypeId(0xBB03);
        let raw_str_ty = TypeId(0xBB04);
        let u32_slice_ty = TypeId(0xBB05);
        let ref_u32_slice_ty = TypeId(0xBB06);
        let opt_str_ty = TypeId(0xBB07);
        let styled_ty = TypeId(0xBB08);

        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_styled = interns.intern_str("Styled");
        let s_cls = interns.intern_str("class_name");

        interns.intern_type(TypeDescriptor {
            id: str_ty,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, align1),
            js: JsFacts::plain(str_ty),
        });
        for (id, kind) in [
            (
                ref_str_ty,
                TypeKind::Reference {
                    pointee: str_ty,
                    mutable: false,
                },
            ),
            (
                mut_str_ty,
                TypeKind::Reference {
                    pointee: str_ty,
                    mutable: true,
                },
            ),
            (
                raw_str_ty,
                TypeKind::RawPointer {
                    pointee: str_ty,
                    mutable: false,
                },
            ),
        ] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(8, align4),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Str),
                    ..JsFacts::plain(id)
                },
            });
        }
        interns.intern_type(TypeDescriptor {
            id: u32_slice_ty,
            name: None,
            kind: TypeKind::Slice(ids.base.u32_ty),
            layout: LayoutFacts::unsized_layout(0, align4),
            js: JsFacts::plain(u32_slice_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_u32_slice_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: u32_slice_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(ref_u32_slice_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: opt_str_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 201,
                },
                args: vec![ref_str_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: ref_str_ty,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: JsFacts {
                is_indirect: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(opt_str_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: styled_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 202,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_styled,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_cls),
                        ty: ref_str_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(styled_ty)
            },
        });

        StrRefEqFixture {
            interns,
            ids,
            ref_str_ty,
            mut_str_ty,
            raw_str_ty,
            ref_u32_slice_ty,
            opt_str_ty,
            styled_ty,
        }
    }

    #[test]
    fn thin_str_ref_classifies_as_str_strict_eq_emits_raw_to_js_and_fails_closed_when_fat_or_mut() {
        use crate::opt::memo_slots::call_host_intrinsic;
        use crate::opt::react_memo::analysis::is_raw_js_slot_storable_with_rcfree;
        use mires_marker_abi::host::HostIntrinsic;

        let StrRefEqFixture {
            interns,
            ids,
            ref_str_ty,
            mut_str_ty,
            raw_str_ty,
            ref_u32_slice_ty,
            opt_str_ty,
            styled_ty,
        } = build_str_ref_eq_fixture();

        let thin_heap = HeapPlan::default();
        let fat_heap = HeapPlan::default().with_fat_str(true);
        let empty = BTreeSet::new();

        // Thin `&str` (`PointerForm::Str`, `!heap.fat_str()`):
        assert_eq!(
            eq_class_of_with_rcfree(&interns, &thin_heap, &empty, ref_str_ty),
            EqClass::StrStrictEq
        );
        assert_eq!(
            eq_class_of_with_rcfree(&interns, &thin_heap, &empty, opt_str_ty),
            EqClass::Structural
        );
        assert_eq!(
            eq_class_of_with_rcfree(&interns, &thin_heap, &empty, styled_ty),
            EqClass::Structural
        );
        assert!(is_raw_js_slot_storable_with_rcfree(
            &interns, &thin_heap, &empty, ref_str_ty
        ));

        // Fail-closed under fat `&str`, `&mut str`, `*const str`, and `&[u32]`:
        assert_eq!(
            eq_class_of_with_rcfree(&interns, &fat_heap, &empty, ref_str_ty),
            EqClass::Opaque
        );
        assert_eq!(
            eq_class_of_with_rcfree(&interns, &fat_heap, &empty, opt_str_ty),
            EqClass::Opaque
        );
        assert!(!is_raw_js_slot_storable_with_rcfree(
            &interns, &fat_heap, &empty, ref_str_ty
        ));
        assert_eq!(
            eq_class_of_with_rcfree(&interns, &thin_heap, &empty, mut_str_ty),
            EqClass::Opaque
        );
        assert_eq!(
            eq_class_of_with_rcfree(&interns, &thin_heap, &empty, raw_str_ty),
            EqClass::Opaque
        );
        assert_eq!(
            eq_class_of_with_rcfree(&interns, &thin_heap, &empty, ref_u32_slice_ty),
            EqClass::Opaque
        );

        // Emit structural eq on `&str` and verify it emits `RawToJs` + `StrictEq` (no bstr_decode).
        let o = OriginId(0);
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 9010,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![ref_str_ty, ref_str_ty],
                result: ids.base.bool_ty,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let a = b.param(ref_str_ty, o);
        let b_val = b.param(ref_str_ty, o);
        let eq_bb = b.block();
        let ne_bb = b.block();
        let t = b.op(
            eq_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            ids.base.bool_ty,
            o,
        );
        let f = b.op(
            ne_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            ids.base.bool_ty,
            o,
        );
        b.terminate(eq_bb, RTerm::Return(Some(t)));
        b.terminate(ne_bb, RTerm::Return(Some(f)));
        b.terminate(entry, RTerm::Unreachable);
        let mut func = b.finish();

        let mut eq_ctx = EqSynthCtx {
            func: &mut func,
            interns: &interns,
            heap: &thin_heap,
            rcfree: &empty,
            ids: &ids,
            origin: o,
        };
        assert!(emit_structural_eq(
            &mut eq_ctx,
            entry,
            EqPair {
                ty: ref_str_ty,
                lhs: a,
                rhs: b_val,
            },
            EqTargets {
                on_eq: eq_bb,
                on_ne: ne_bb,
            },
        ));
        func.verify(&interns.types)
            .expect("StrStrictEq synthesized equality must verify");
        let markers: Vec<HostIntrinsic> = func
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter_map(|op| call_host_intrinsic(op, &interns))
            .collect();
        assert_eq!(
            markers,
            vec![
                HostIntrinsic::RawToJs,
                HostIntrinsic::RawToJs,
                HostIntrinsic::StrictEq,
            ],
            "&str equality must convert both operands via RawToJs before StrictEq"
        );
    }
}
