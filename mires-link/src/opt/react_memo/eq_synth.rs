//! JIR-R synthesis primitives for React memo cache slots, structural equality, and keyed maps.
//!
//! Shared by `scopes.rs`, `keyed.rs`, and `island.rs` so every synthesized memo check/store/loop
//! obeys `PreAbi` invariants and passes `witness::check_all` without `PartialEq` monomorphization.

use std::collections::BTreeMap;

use mires_jsast::ptr::PtrProp;
use mires_marker_abi::descriptor::{BindingRoot, Descriptor, JsOp, MemberRoot, ReturnKind};
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, ConstTree, DirectItemRef, HostPayload, ItemId, TypeId,
};
use mires_object::jir::types::{
    AdtKind, FloatWidth, IntWidth, JsFacts, LayoutFacts, SigAbi, SigDescriptor, TypeDescriptor,
    TypeKind, TypeTable,
};

use crate::analysis::heap::HeapPlan;
use crate::jir::interns::{BytesId, Interns, StrId};
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    BlockTarget, Carrier, Func, Op, OpKind, RBlock, RBlockId, RCallee, RTerm, SwitchCase, ValueId,
};

use super::analysis::{eq_class_of, field_path_ty, EqClass};
use super::common::{
    ensure_memo_interns, host_marker_op, is_fieldless_comparable_enum, is_host_handle_like,
    is_plain_primitive_scalar, synthetic_def, MemoInternIds, SmallFieldPath,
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
    pub(super) s_arrlit: StrId,
    pub(super) s_isundefined: StrId,
    pub(super) s_undefined: StrId,
    pub(super) s_init: StrId,
    pub(super) s_sentinel_str: StrId,
    pub(super) s_s: StrId,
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
}

fn encode_desc_body(desc: &Descriptor) -> String {
    let encoded = desc.encode();
    encoded
        .strip_prefix(mires_marker_abi::descriptor::PREFIX)
        .expect("encoded descriptor starts with prefix")
        .to_owned()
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
    let s_arrlit = interns.intern_str("mires.host.arrlit");
    let s_isundefined = interns.intern_str("mires.host.isundefined");
    let s_undefined = interns.intern_str("mires.host.undefined");
    let s_init = interns.intern_str("mires.host.init");
    let s_array_fn = interns.intern_str("Array");
    let s_sentinel_str = interns.intern_str("react.memo_cache_sentinel");
    let s_s = interns.intern_str("s");
    let s_len = interns.intern_str("len");
    let s_length = interns.intern_str("length");
    let s_size = interns.intern_str("size");
    let s_done = interns.intern_str("done");
    let s_value = interns.intern_str("value");
    let s_buf = interns.intern_str("buf");
    let s_box_val = interns.intern_str(PtrProp::BoxVal.as_str());

    // Reuse an existing `&str` and `f64` type in `interns.types` if present; otherwise intern them.
    let mut max_ty_id = 0u128;
    let mut str_ty = None;
    let mut str_ref_ty = None;
    let mut f64_ty = None;
    for d in interns.types.iter() {
        max_ty_id = max_ty_id.max(d.id.0);
        if str_ty.is_none() && matches!(d.kind, TypeKind::Str) {
            str_ty = Some(d.id);
        }
        if f64_ty.is_none()
            && matches!(d.kind, TypeKind::Float(FloatWidth::F64))
            && d.js.transparent.is_none()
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
            {
                str_ref_ty = Some(d.id);
                break;
            }
        }
    }
    let plain_js = |id: TypeId| JsFacts {
        int: None,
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
    let str_ref_ty = str_ref_ty.unwrap_or_else(|| {
        let st = str_ty.unwrap_or_else(|| {
            max_ty_id = max_ty_id.saturating_add(1);
            let id = TypeId(max_ty_id);
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Str,
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
                js: plain_js(id),
            });
            id
        });
        max_ty_id = max_ty_id.saturating_add(1);
        let id = TypeId(max_ty_id);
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
        max_ty_id = max_ty_id.saturating_add(1);
        let id = TypeId(max_ty_id);
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).expect("non-zero")),
            js: plain_js(id),
        });
        id
    });

    // Intern a zero-sized `FnDef` resolving to JS global `Array` so `HostIntrinsic::Init` hoists
    // one module-scoped `const $mires_init_<hash> = Array();` active-keyed-list stack cell without
    // polluting `globalThis` or adding any extra Rust items.
    let array_sig = interns.intern_sig(SigDescriptor {
        inputs: Vec::new(),
        output: base.js_val_ty,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let array_fndef_ty = {
        max_ty_id = max_ty_id.saturating_add(1);
        let id = TypeId(max_ty_id);
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::FnDef {
                def: synthetic_def(120),
                sig: array_sig,
                instance: Some(DirectItemRef {
                    item: ItemId {
                        definition: synthetic_def(120),
                        instantiation: 0,
                    },
                    link_name: s_array_fn,
                }),
            },
            layout: LayoutFacts::zst(),
            js: plain_js(id),
        });
        id
    };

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
        s_arrlit,
        s_isundefined,
        s_undefined,
        s_init,
        s_sentinel_str,
        s_s,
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
            bytes: 4,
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
            bytes: 1,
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
            bytes: 8,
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

#[expect(
    clippy::too_many_arguments,
    reason = "emits a synthetic JIR-R extern call with explicit result type, descriptor, and args"
)]
pub(super) fn emit_extern_call(
    func: &mut Func,
    bb: RBlockId,
    res_ty: Option<TypeId>,
    bytes_id: BytesId,
    link_name: StrId,
    args: Vec<ValueId>,
    salt: u64,
    origin: OriginId,
) -> Option<ValueId> {
    let res = res_ty.map(|ty| func.push_value(ty, Carrier::Baseline, origin));
    func.blocks[bb].plain_ops.push(Op {
        result: res,
        origin,
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: synthetic_def(salt),
                    instantiation: 0,
                },
                link_name,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(bytes_id)),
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
        Some(ids.base.js_val_ty),
        ids.map_new_bytes,
        ids.base.s_memo_synth,
        Vec::new(),
        111,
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
        Some(ids.base.js_val_ty),
        ids.map_get_bytes,
        ids.base.s_memo_synth,
        vec![map, key],
        112,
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
        None,
        ids.map_set_bytes,
        ids.base.s_memo_synth,
        vec![map, key, val],
        113,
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
        Some(ids.base.js_val_ty),
        ids.map_entries_bytes,
        ids.base.s_memo_synth,
        vec![map],
        121,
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
        Some(ids.base.js_val_ty),
        ids.iter_next_bytes,
        ids.base.s_memo_synth,
        vec![iter],
        122,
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
        None,
        ids.map_delete_bytes,
        ids.base.s_memo_synth,
        vec![map, key],
        123,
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
/// b.length && ∀i a[i] === b[i]`), jumping to `eq_bb` or `ne_bb`.
#[expect(
    clippy::too_many_arguments,
    reason = "emits JS Array length + indexed StrictEq comparison loop into eq_bb/ne_bb"
)]
pub(super) fn emit_js_array_strict_eq(
    func: &mut Func,
    ids: &SynthIds,
    bb: RBlockId,
    a: ValueId,
    b: ValueId,
    eq_bb: RBlockId,
    ne_bb: RBlockId,
    origin: OriginId,
) {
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
/// cache slot without a separate sentinel guard (handles, booleans, chars, <=32-bit ints, fieldless
/// enums — never floats due to `NaN` or 64/128-bit ints due to ES2018 pair objects).
pub(super) fn is_direct_strict_eq_slot_ty(types: &TypeTable, ty: TypeId) -> bool {
    if is_host_handle_like(types, ty) || is_fieldless_comparable_enum(types, ty) {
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

/// Emits a short-circuiting structural equality CFG starting at `cur_bb` that jumps to `on_eq` iff
/// `lhs` and `rhs` (both of type `ty`) are structurally identical, else `on_ne`.
#[expect(
    clippy::too_many_arguments,
    reason = "recursive JIR-R structural equality builder threads CFG targets and type context"
)]
pub(super) fn emit_structural_eq(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    cur_bb: RBlockId,
    ty: TypeId,
    lhs: ValueId,
    rhs: ValueId,
    on_eq: RBlockId,
    on_ne: RBlockId,
    origin: OriginId,
) -> bool {
    emit_structural_eq_impl(
        func, interns, heap, ids, cur_bb, ty, lhs, rhs, on_eq, on_ne, origin, false,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "recursive JIR-R structural equality builder threads CFG targets, type context, and outer ref-eq flag"
)]
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive structural equality synthesis across scalars, floats, strings, vecs, structs, arrays, and enums"
)]
fn emit_structural_eq_impl(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    cur_bb: RBlockId,
    ty: TypeId,
    lhs: ValueId,
    rhs: ValueId,
    on_eq: RBlockId,
    on_ne: RBlockId,
    origin: OriginId,
    skip_outer_ref_eq: bool,
) -> bool {
    let types = &interns.types;
    let eq_class = eq_class_of(interns, heap, ty);
    match eq_class {
        EqClass::Opaque => return false,
        EqClass::Zst => {
            func.blocks[cur_bb].term = RTerm::Goto(BlockTarget::bare(on_eq));
            return true;
        }
        EqClass::HandleStrictEq => {
            let eq = emit_strict_eq(func, cur_bb, ids, lhs, rhs, origin);
            emit_branch_bool(func, cur_bb, ids, eq, on_eq, on_ne);
            return true;
        }
        _ => {}
    }
    // `classify_eq_class` peels `js.transparent` wrappers (so a single-field transparent struct
    // around a scalar/enum/string/vec reports the inner `EqClass`). Unwrap via `OpKind::Field`
    // before emitting `BinaryOp::Eq` or inner checks so every operand has the peeled SSA type.
    if let Some((desc, tf)) = types
        .get(ty)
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
        let lf = func.push_value(tf.ty, Carrier::Baseline, origin);
        let rf = func.push_value(tf.ty, Carrier::Baseline, origin);
        func.blocks[cur_bb].plain_ops.push(Op {
            result: Some(lf),
            origin,
            kind: OpKind::Field {
                base: lhs,
                variant,
                field: tf.field,
            },
        });
        func.blocks[cur_bb].plain_ops.push(Op {
            result: Some(rf),
            origin,
            kind: OpKind::Field {
                base: rhs,
                variant,
                field: tf.field,
            },
        });
        return emit_structural_eq_impl(
            func,
            interns,
            heap,
            ids,
            cur_bb,
            tf.ty,
            lf,
            rf,
            on_eq,
            on_ne,
            origin,
            skip_outer_ref_eq,
        );
    }
    match eq_class {
        EqClass::Opaque | EqClass::Zst | EqClass::HandleStrictEq => unreachable!(),
        EqClass::ScalarEq => {
            let eq = func.push_value(ids.base.bool_ty, Carrier::Baseline, origin);
            func.blocks[cur_bb].plain_ops.push(Op {
                result: Some(eq),
                origin,
                kind: OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: lhs,
                    r: rhs,
                    ty,
                },
            });
            emit_branch_bool(func, cur_bb, ids, eq, on_eq, on_ne);
            true
        }
        EqClass::FloatEq => {
            let l_js = emit_raw_to_js(func, cur_bb, ids, lhs, origin);
            let r_js = emit_raw_to_js(func, cur_bb, ids, rhs, origin);
            let eq_raw = emit_extern_call(
                func,
                cur_bb,
                Some(ids.base.bool_ty),
                ids.object_is_bytes,
                ids.base.s_memo_synth,
                vec![l_js, r_js],
                114,
                origin,
            )
            .expect("Object.is returns bool");
            emit_branch_bool(func, cur_bb, ids, eq_raw, on_eq, on_ne);
            true
        }
        EqClass::NativeString => {
            let l_js = emit_raw_to_js(func, cur_bb, ids, lhs, origin);
            let r_js = emit_raw_to_js(func, cur_bb, ids, rhs, origin);
            let ls = emit_prop_get_str(func, cur_bb, ids, l_js, ids.s_s, origin);
            let rs = emit_prop_get_str(func, cur_bb, ids, r_js, ids.s_s, origin);
            let eq = emit_strict_eq(func, cur_bb, ids, ls, rs, origin);
            emit_branch_bool(func, cur_bb, ids, eq, on_eq, on_ne);
            true
        }
        EqClass::NativeVec(elem_ty) => {
            let l_js = emit_raw_to_js(func, cur_bb, ids, lhs, origin);
            let r_js = emit_raw_to_js(func, cur_bb, ids, rhs, origin);
            let check_len_bb = if skip_outer_ref_eq {
                cur_bb
            } else {
                let same_ref = emit_strict_eq(func, cur_bb, ids, l_js, r_js, origin);
                let next = push_empty_block(func);
                emit_branch_bool(func, cur_bb, ids, same_ref, on_eq, next);
                next
            };

            let len_l_raw = emit_prop_get_str(func, check_len_bb, ids, l_js, ids.s_len, origin);
            let len_r_raw = emit_prop_get_str(func, check_len_bb, ids, r_js, ids.s_len, origin);
            let len_l =
                emit_read_typed(func, check_len_bb, ids, len_l_raw, ids.base.u32_ty, origin);
            let len_r =
                emit_read_typed(func, check_len_bb, ids, len_r_raw, ids.base.u32_ty, origin);
            let len_eq = func.push_value(ids.base.bool_ty, Carrier::Baseline, origin);
            func.blocks[check_len_bb].plain_ops.push(Op {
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
                emit_branch_bool(func, check_len_bb, ids, len_eq, on_eq, on_ne);
                return true;
            }

            let init_loop_bb = push_empty_block(func);
            emit_branch_bool(func, check_len_bb, ids, len_eq, init_loop_bb, on_ne);

            let buf_l = emit_prop_get_str(func, init_loop_bb, ids, l_js, ids.s_buf, origin);
            let buf_r = emit_prop_get_str(func, init_loop_bb, ids, r_js, ids.s_buf, origin);
            let zero = emit_const_u32(func, init_loop_bb, ids, 0, origin);

            let hdr_bb = push_empty_block(func);
            let idx_param = func.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
            func.blocks[hdr_bb].params.push(idx_param);
            func.blocks[init_loop_bb].term = RTerm::Goto(BlockTarget {
                block: hdr_bb,
                args: vec![zero],
            });

            let done = func.push_value(ids.base.bool_ty, Carrier::Baseline, origin);
            func.blocks[hdr_bb].plain_ops.push(Op {
                result: Some(done),
                origin,
                kind: OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: idx_param,
                    r: len_l,
                    ty: ids.base.u32_ty,
                },
            });
            let body_bb = push_empty_block(func);
            emit_branch_bool(func, hdr_bb, ids, done, on_eq, body_bb);

            let el_l_raw = emit_slot_get_val(func, body_bb, ids, buf_l, idx_param, origin);
            let el_r_raw = emit_slot_get_val(func, body_bb, ids, buf_r, idx_param, origin);
            let el_l = emit_raw_from_js(func, body_bb, ids, el_l_raw, elem_ty, origin);
            let el_r = emit_raw_from_js(func, body_bb, ids, el_r_raw, elem_ty, origin);

            let step_bb = push_empty_block(func);
            if !emit_structural_eq(
                func, interns, heap, ids, body_bb, elem_ty, el_l, el_r, step_bb, on_ne, origin,
            ) {
                return false;
            }
            let one = emit_const_u32(func, step_bb, ids, 1, origin);
            let next_idx = func.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
            func.blocks[step_bb].plain_ops.push(Op {
                result: Some(next_idx),
                origin,
                kind: OpKind::Binary {
                    op: BinaryOp::Add,
                    l: idx_param,
                    r: one,
                    ty: ids.base.u32_ty,
                },
            });
            func.blocks[step_bb].term = RTerm::Goto(BlockTarget {
                block: hdr_bb,
                args: vec![next_idx],
            });
            true
        }
        EqClass::Structural => {
            let Some(desc) = types.get(ty) else {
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
                    emit_field_list_eq(
                        func, interns, heap, ids, cur_bb, None, &fields, lhs, rhs, on_eq, on_ne,
                        origin,
                    )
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
                    emit_field_list_eq(
                        func, interns, heap, ids, cur_bb, None, &non_zst, lhs, rhs, on_eq, on_ne,
                        origin,
                    )
                }
                TypeKind::Array { element, length } => {
                    let elem_ty = *element;
                    let Ok(arr_len) = u32::try_from(*length) else {
                        return false;
                    };
                    if arr_len == 0 || types.is_zst(elem_ty) {
                        func.blocks[cur_bb].term = RTerm::Goto(BlockTarget::bare(on_eq));
                        return true;
                    }
                    let l_js = emit_raw_to_js(func, cur_bb, ids, lhs, origin);
                    let r_js = emit_raw_to_js(func, cur_bb, ids, rhs, origin);
                    let zero = emit_const_u32(func, cur_bb, ids, 0, origin);
                    let len_v = emit_const_u32(func, cur_bb, ids, arr_len, origin);
                    let hdr_bb = push_empty_block(func);
                    let idx_param = func.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
                    func.blocks[hdr_bb].params.push(idx_param);
                    func.blocks[cur_bb].term = RTerm::Goto(BlockTarget {
                        block: hdr_bb,
                        args: vec![zero],
                    });
                    let done = func.push_value(ids.base.bool_ty, Carrier::Baseline, origin);
                    func.blocks[hdr_bb].plain_ops.push(Op {
                        result: Some(done),
                        origin,
                        kind: OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: idx_param,
                            r: len_v,
                            ty: ids.base.u32_ty,
                        },
                    });
                    let body_bb = push_empty_block(func);
                    emit_branch_bool(func, hdr_bb, ids, done, on_eq, body_bb);
                    let el_l_raw = emit_slot_get_val(func, body_bb, ids, l_js, idx_param, origin);
                    let el_r_raw = emit_slot_get_val(func, body_bb, ids, r_js, idx_param, origin);
                    let el_l = emit_raw_from_js(func, body_bb, ids, el_l_raw, elem_ty, origin);
                    let el_r = emit_raw_from_js(func, body_bb, ids, el_r_raw, elem_ty, origin);
                    let step_bb = push_empty_block(func);
                    if !emit_structural_eq(
                        func, interns, heap, ids, body_bb, elem_ty, el_l, el_r, step_bb, on_ne,
                        origin,
                    ) {
                        return false;
                    }
                    let one = emit_const_u32(func, step_bb, ids, 1, origin);
                    let next_idx = func.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
                    func.blocks[step_bb].plain_ops.push(Op {
                        result: Some(next_idx),
                        origin,
                        kind: OpKind::Binary {
                            op: BinaryOp::Add,
                            l: idx_param,
                            r: one,
                            ty: ids.base.u32_ty,
                        },
                    });
                    func.blocks[step_bb].term = RTerm::Goto(BlockTarget {
                        block: hdr_bb,
                        args: vec![next_idx],
                    });
                    true
                }
                TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } => {
                    if variants.is_empty() {
                        func.blocks[cur_bb].term = RTerm::Goto(BlockTarget::bare(on_eq));
                        return true;
                    }
                    // Ensure all discriminants fit in u32 for our synthesized `u32` discriminant.
                    if variants
                        .iter()
                        .any(|v| u32::try_from(v.logical_discr).is_err())
                    {
                        return false;
                    }
                    let dl = func.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
                    let dr = func.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
                    func.blocks[cur_bb].plain_ops.push(Op {
                        result: Some(dl),
                        origin,
                        kind: OpKind::Discriminant(lhs),
                    });
                    func.blocks[cur_bb].plain_ops.push(Op {
                        result: Some(dr),
                        origin,
                        kind: OpKind::Discriminant(rhs),
                    });
                    let disc_eq = func.push_value(ids.base.bool_ty, Carrier::Baseline, origin);
                    func.blocks[cur_bb].plain_ops.push(Op {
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
                        emit_branch_bool(func, cur_bb, ids, disc_eq, on_eq, on_ne);
                        return true;
                    }
                    let dispatch_bb = push_empty_block(func);
                    emit_branch_bool(func, cur_bb, ids, disc_eq, dispatch_bb, on_ne);

                    let mut cases = Vec::with_capacity(variants.len());
                    for (vi, variant) in variants.iter().enumerate() {
                        let non_zst: Vec<(u32, TypeId)> = variant
                            .fields
                            .iter()
                            .enumerate()
                            .filter(|(_, f)| !types.is_zst(f.ty))
                            .map(|(i, f)| (i as u32, f.ty))
                            .collect();
                        let discr_u128 = u128::from(
                            u32::try_from(variant.logical_discr).expect("checked u32 discriminant"),
                        );
                        if non_zst.is_empty() {
                            cases.push(SwitchCase {
                                value: discr_u128,
                                target: BlockTarget::bare(on_eq),
                            });
                        } else {
                            let arm_bb = push_empty_block(func);
                            if !emit_field_list_eq(
                                func,
                                interns,
                                heap,
                                ids,
                                arm_bb,
                                Some(vi as u32),
                                &non_zst,
                                lhs,
                                rhs,
                                on_eq,
                                on_ne,
                                origin,
                            ) {
                                return false;
                            }
                            cases.push(SwitchCase {
                                value: discr_u128,
                                target: BlockTarget::bare(arm_bb),
                            });
                        }
                    }
                    func.blocks[dispatch_bb].term = RTerm::Switch {
                        scrut: dl,
                        scrut_ty: ids.base.u32_ty,
                        cases,
                        default: BlockTarget::bare(on_ne),
                    };
                    true
                }
                _ => false,
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "helper chains field-by-field structural equality across basic blocks"
)]
fn emit_field_list_eq(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    mut bb: RBlockId,
    variant: Option<u32>,
    fields: &[(u32, TypeId)],
    lhs: ValueId,
    rhs: ValueId,
    on_eq: RBlockId,
    on_ne: RBlockId,
    origin: OriginId,
) -> bool {
    if fields.is_empty() {
        func.blocks[bb].term = RTerm::Goto(BlockTarget::bare(on_eq));
        return true;
    }
    for (idx, &(fi, fty)) in fields.iter().enumerate() {
        let lf = func.push_value(fty, Carrier::Baseline, origin);
        let rf = func.push_value(fty, Carrier::Baseline, origin);
        func.blocks[bb].plain_ops.push(Op {
            result: Some(lf),
            origin,
            kind: OpKind::Field {
                base: lhs,
                variant,
                field: fi,
            },
        });
        func.blocks[bb].plain_ops.push(Op {
            result: Some(rf),
            origin,
            kind: OpKind::Field {
                base: rhs,
                variant,
                field: fi,
            },
        });
        let next_eq = if idx + 1 < fields.len() {
            push_empty_block(func)
        } else {
            on_eq
        };
        if !emit_structural_eq(
            func, interns, heap, ids, bb, fty, lf, rf, next_eq, on_ne, origin,
        ) {
            return false;
        }
        bb = next_eq;
    }
    true
}

/// Emits an O(1) reference-identity dependency check (`cache_arr[slot] === RawToJs(dep_val)`) for
/// a value directly produced by a post-dominated `retain_if_equal` scope in the same function.
#[expect(
    clippy::too_many_arguments,
    reason = "O(1) retained-output dependency check threads cache array, slot, value, and CFG targets"
)]
pub(super) fn emit_ref_eq_dep_check_from_slot(
    func: &mut Func,
    ids: &SynthIds,
    cur_bb: RBlockId,
    cache_arr: ValueId,
    slot: u32,
    dep_val: ValueId,
    on_hit: RBlockId,
    on_miss: RBlockId,
    origin: OriginId,
) {
    let prev_raw = emit_slot_get(func, cur_bb, ids, cache_arr, slot, origin);
    let cur_raw = emit_raw_to_js(func, cur_bb, ids, dep_val, origin);
    let eq = emit_strict_eq(func, cur_bb, ids, prev_raw, cur_raw, origin);
    emit_branch_bool(func, cur_bb, ids, eq, on_hit, on_miss);
}

/// Emits a dependency check comparing `cache_arr[slot]` against `dep_val: dep_ty` (with sentinel
/// handling and structural equality fallback when applicable).
#[expect(
    clippy::too_many_arguments,
    reason = "dependency slot comparison threads cache array, sentinel, and CFG continuation targets"
)]
pub(super) fn emit_dep_check_from_slot(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    cur_bb: RBlockId,
    cache_arr: ValueId,
    slot: u32,
    sentinel_opt: Option<ValueId>,
    dep_val: ValueId,
    dep_ty: TypeId,
    on_hit: RBlockId,
    on_miss: RBlockId,
    origin: OriginId,
) -> bool {
    let types = &interns.types;
    let eq_cls = eq_class_of(interns, heap, dep_ty);
    if eq_cls == EqClass::Zst {
        func.blocks[cur_bb].term = RTerm::Goto(BlockTarget::bare(on_hit));
        return true;
    }
    if eq_cls == EqClass::Opaque {
        return false;
    }

    let prev_raw = emit_slot_get(func, cur_bb, ids, cache_arr, slot, origin);
    if is_direct_strict_eq_slot_ty(types, dep_ty) {
        let eq = emit_strict_eq(func, cur_bb, ids, prev_raw, dep_val, origin);
        emit_branch_bool(func, cur_bb, ids, eq, on_hit, on_miss);
        return true;
    }

    // Check `prev_raw === sentinel` first so we never dereference/unpack the sentinel symbol.
    let sentinel = sentinel_opt.unwrap_or_else(|| emit_sentinel_val(func, cur_bb, ids, origin));
    let is_sent = emit_strict_eq(func, cur_bb, ids, prev_raw, sentinel, origin);
    let non_sent_bb = push_empty_block(func);
    emit_branch_bool(func, cur_bb, ids, is_sent, on_miss, non_sent_bb);

    // Fast-path O(1) reference identity hit for non-float aggregates/strings/vecs (`prev === cur`).
    let did_ref_eq = !matches!(eq_cls, EqClass::FloatEq);
    let cmp_bb = if did_ref_eq {
        let cur_raw = emit_raw_to_js(func, non_sent_bb, ids, dep_val, origin);
        let ref_eq = emit_strict_eq(func, non_sent_bb, ids, prev_raw, cur_raw, origin);
        let slow_bb = push_empty_block(func);
        emit_branch_bool(func, non_sent_bb, ids, ref_eq, on_hit, slow_bb);
        slow_bb
    } else {
        non_sent_bb
    };

    let prev_val = emit_raw_from_js(func, cmp_bb, ids, prev_raw, dep_ty, origin);
    emit_structural_eq_impl(
        func, interns, heap, ids, cmp_bb, dep_ty, prev_val, dep_val, on_hit, on_miss, origin,
        did_ref_eq,
    )
}

/// Emits a field-precise `HostBox<Struct>` dependency check: fast-path `prev_box === cur_box`,
/// slow-path structural comparison of `fields` on `prev_box.$v` vs `cur_box.$v` (updating the
/// stored handle on slow-path hit so subsequent renders hit in O(1)).
#[expect(
    clippy::too_many_arguments,
    reason = "HostBox field-precise check threads cache array, sentinel, field paths, and CFG targets"
)]
pub(super) fn emit_boxref_fields_check_from_slot(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    cur_bb: RBlockId,
    cache_arr: ValueId,
    slot: u32,
    sentinel: ValueId,
    cur_box: ValueId,
    struct_ty: TypeId,
    fields: &[SmallFieldPath],
    on_hit: RBlockId,
    on_miss: RBlockId,
    origin: OriginId,
) -> bool {
    let prev_box = emit_slot_get(func, cur_bb, ids, cache_arr, slot, origin);
    let same_box = emit_strict_eq(func, cur_bb, ids, prev_box, cur_box, origin);
    let check_sent_bb = push_empty_block(func);
    emit_branch_bool(func, cur_bb, ids, same_box, on_hit, check_sent_bb);

    let is_sent = emit_strict_eq(func, check_sent_bb, ids, prev_box, sentinel, origin);
    let slow_bb = push_empty_block(func);
    emit_branch_bool(func, check_sent_bb, ids, is_sent, on_miss, slow_bb);

    let prev_v_raw = emit_prop_get_str(func, slow_bb, ids, prev_box, ids.s_box_val, origin);
    let prev_undef = emit_is_undefined(func, slow_bb, ids, prev_v_raw, origin);
    let check_cur_bb = push_empty_block(func);
    emit_branch_bool(func, slow_bb, ids, prev_undef, on_miss, check_cur_bb);

    let cur_v_raw = emit_prop_get_str(func, check_cur_bb, ids, cur_box, ids.s_box_val, origin);
    let cur_undef = emit_is_undefined(func, check_cur_bb, ids, cur_v_raw, origin);
    let compare_bb = push_empty_block(func);
    emit_branch_bool(func, check_cur_bb, ids, cur_undef, on_miss, compare_bb);

    let prev_struct = emit_raw_from_js(func, compare_bb, ids, prev_v_raw, struct_ty, origin);
    let cur_struct = emit_raw_from_js(func, compare_bb, ids, cur_v_raw, struct_ty, origin);

    let update_hit_bb = push_empty_block(func);
    emit_slot_set(func, update_hit_bb, ids, cache_arr, slot, cur_box, origin);
    func.blocks[update_hit_bb].term = RTerm::Goto(BlockTarget::bare(on_hit));

    let mut bb = compare_bb;
    for (idx, path) in fields.iter().enumerate() {
        let Some(leaf_ty) = field_path_ty(&interns.types, struct_ty, path) else {
            return false;
        };
        let Some((pf, cf)) = emit_project_path_pair(
            func,
            &interns.types,
            bb,
            struct_ty,
            prev_struct,
            cur_struct,
            path,
            origin,
        ) else {
            return false;
        };
        let next_ok = if idx + 1 < fields.len() {
            push_empty_block(func)
        } else {
            update_hit_bb
        };
        if !emit_structural_eq(
            func, interns, heap, ids, bb, leaf_ty, pf, cf, next_ok, on_miss, origin,
        ) {
            return false;
        }
        bb = next_ok;
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "projects identical SmallFieldPath along both previous and current struct values"
)]
fn emit_project_path_pair(
    func: &mut Func,
    types: &TypeTable,
    bb: RBlockId,
    mut cur_ty: TypeId,
    mut lhs: ValueId,
    mut rhs: ValueId,
    path: &SmallFieldPath,
    origin: OriginId,
) -> Option<(ValueId, ValueId)> {
    for &field_idx in &path.fields[..usize::from(path.len)] {
        let peeled = types.peeled(cur_ty);
        let desc = types.get(peeled)?;
        let next_ty = match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => fields.get(field_idx as usize)?.ty,
            TypeKind::Tuple(elems) => *elems.get(field_idx as usize)?,
            _ => return None,
        };
        let nl = func.push_value(next_ty, Carrier::Baseline, origin);
        let nr = func.push_value(next_ty, Carrier::Baseline, origin);
        func.blocks[bb].plain_ops.push(Op {
            result: Some(nl),
            origin,
            kind: OpKind::Field {
                base: lhs,
                variant: None,
                field: field_idx,
            },
        });
        func.blocks[bb].plain_ops.push(Op {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::repr::FuncBuilder;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, InlineHint, Signature};
    use mires_object::jir::types::{AdtMeta, FieldDescriptor, FieldKey, TransparentField};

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
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: Some(TransparentField {
                field: 0,
                ty: inner_ty,
            }),
            peeled: inner_ty,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: vec![field_desc.clone()],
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
                kind: AdtKind::Struct {
                    name: name_id,
                    fields: vec![field_desc],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: wrap_js,
        });

        let heap = HeapPlan::default();
        assert_eq!(eq_class_of(&interns, &heap, wrap_ty), EqClass::ScalarEq);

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
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 }),
            ids.base.bool_ty,
            o,
        );
        let f = b.op(
            ne_bb,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
            ids.base.bool_ty,
            o,
        );
        b.terminate(eq_bb, RTerm::Return(Some(t)));
        b.terminate(ne_bb, RTerm::Return(Some(f)));
        b.terminate(entry, RTerm::Unreachable);
        let mut func = b.finish();

        assert!(emit_structural_eq(
            &mut func, &interns, &heap, &ids, entry, wrap_ty, a, b_val, eq_bb, ne_bb, o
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
}
