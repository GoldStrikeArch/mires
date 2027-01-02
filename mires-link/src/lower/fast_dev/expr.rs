//! Direct JIR-S place, operand, constant, rvalue, and statement JavaScript emission.

use std::fmt::Write as _;

use crate::lower::js::value::{self, TAG};
use crate::ptr::PtrProp;
use crate::rt_helper::ShimHelper;
use mires_object::jir::semantic::{
    AggregateKind, BinaryOp, BorrowKind, CastKind, ConstTree, Constant, GlobalReference, LocalId,
    Operand, OperandKind, Place, Projection, Rvalue, Statement, StatementKind, UnaryOp,
};
use mires_object::jir::types::{
    AdtKind, EnumRepr, EnumTagLayout, FieldKey, FloatWidth, IntRepr, IntWidth, TypeId, TypeKind,
    TypeTable, VariantIdx, WireEnumRepr,
};

use super::{
    format_fat_slice, format_int_lit, format_slot, write_f64_literal, write_prop_access,
    write_prop_key, write_quoted_bstr, write_quoted_host_str, Emitter, PtrMember, PtrSlotElem,
};

/// A lowered JavaScript storage location produced by walking a JIR-S [`Place`].
#[derive(Clone, Debug)]
pub(super) enum JsPlace {
    /// Unboxed local variable `name`.
    Local(String),
    /// Direct bare-borrowed local stored in a 1-element box array `name[0]`.
    BoxedLocal(String),
    /// Object property `base.key` / `base["key"]`.
    Prop { base: String, key: String },
    /// Array/tuple element `base[idx]`.
    Index { base: String, idx: String },
    /// Direct-value slot pointer `{ $b, $o }`, read/written via `p.$b[p.$o]`.
    Slot(String),
    /// Indirect-aggregate raw slot pointer `{ $b, $o }`, read via `p.$b[p.$o]` and written via
    /// `__rt._put(p.$b, p.$o, v)`.
    IndirectSlot(String),
    /// `u8`/`i8` slot pointer under conservative `dev` `raw_byte_derefs`, read/written via
    /// `__rt.read_byte` / `__rt.write_byte`.
    ByteSlot { ptr: String, signed: bool },
    /// Indirect-value thin reference: read is identity `ptr`, whole write is `__rt.overwrite(ptr, v)`.
    IndirectDeref(String),
    /// Dereferenced fat slice `{ $b, $o, $l }` (only valid as base for indexing/subslicing/reborrow).
    FatSlice { ptr: String, elem_ty: TypeId },
    /// Dereferenced fat trait-object pointer `{ $p, $m }` (only valid for `&*d` / `&raw *d`).
    FatDyn(String),
    /// Dereferenced shared `&str` under `fat_str = false` (only valid for `&*s` / `&raw const *s`).
    ThinStr(String),
    /// Dereferenced fat `{ $b, $o, $l }` `str` pointer (`&str` under `fat_str = true`, or
    /// `*const str` / `*mut str` / `&mut str`).
    FatStr { ptr: String, mutable: bool },
    /// Zero-sized place (`undefined`).
    Unit,
}

pub(super) fn fresh_container_expr(em: &mut Emitter<'_>, ty: TypeId) -> Option<String> {
    let table = em.input().table;
    let peeled = table.peeled(ty);
    match table.get(peeled)?.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { .. },
            ..
        } => Some("{}".to_owned()),
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        } => matches!(
            table.enum_repr(peeled),
            Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }))
        )
        .then(|| "{}".to_owned()),
        TypeKind::Tuple(_) | TypeKind::Closure { .. } => Some("[]".to_owned()),
        TypeKind::Array { element, length } => {
            if let Some(bits) = value::float_bits(table, element) {
                let ctor = if bits == 32 {
                    "Float32Array"
                } else {
                    "Float64Array"
                };
                em.record_ref(ctor);
                Some(format!("new {ctor}({length})"))
            } else {
                em.record_ref("Array");
                Some(format!("new Array({length})"))
            }
        }
        _ => None,
    }
}

/// Whether `expr` is already a simple JS identifier that can be evaluated multiple times cheaply
/// with zero side effects and without binding to a `$tN` temp.
pub(super) fn is_simple_ident(expr: &str) -> bool {
    !expr.is_empty()
        && expr
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
        && !expr.as_bytes()[0].is_ascii_digit()
}

/// Ensures `expr` is reusable across multiple reads by materializing non-ident expressions into
/// a hoisted `$tN` statement in `em.out`.
pub(super) fn materialize_if_needed(em: &mut Emitter<'_>, indent: &str, expr: String) -> String {
    if is_simple_ident(&expr) {
        return expr;
    }
    bind_temp(em, indent, &expr)
}

fn bind_temp(em: &mut Emitter<'_>, indent: &str, expr: &str) -> String {
    let tmp = em.alloc_temp();
    let _ = writeln!(em.out, "{indent}{tmp} = {expr};");
    tmp
}

fn read_local_expr(em: &Emitter<'_>, local: LocalId) -> String {
    let name = em.local_name(local);
    if em.is_boxed(local) {
        format!("{name}[0]")
    } else {
        name.to_owned()
    }
}

type ParentSlot = (String, FieldKey, u64);

/// Extra place metadata needed by `emit_borrow_place` and `emit_raw_ptr_place` to match
/// `place.rs::{borrow_view, raw_view}`.
enum PlaceRawMeta {
    Plain,
    ObjectValue,
    Field {
        parent_slot: Option<ParentSlot>,
        track_parent_slot: Option<String>,
        owned_slot: bool,
        field_offset: u64,
        parent_size: u64,
        is_tuple_idx: bool,
    },
}

/// Walks a JIR-S [`Place`] to its [`JsPlace`], emitting any necessary `$tN` binding statements
/// into `em.out` at `indent`.
pub(super) fn walk_place(em: &mut Emitter<'_>, indent: &str, place: &Place) -> Option<JsPlace> {
    walk_place_meta(em, indent, place, false).map(|(p, _)| p)
}

fn step_field_base(
    em: &mut Emitter<'_>,
    indent: &str,
    cur: JsPlace,
    was_downcast: bool,
    fd: &mires_object::jir::types::FieldDescriptor,
    track_elem_parent_size: Option<u64>,
) -> Option<(Option<ParentSlot>, Option<String>, String)> {
    match cur {
        JsPlace::Slot(ptr) => {
            let p = materialize_if_needed(em, indent, ptr);
            let elem = PtrSlotElem(&p).to_string();
            let parent_slot =
                (!was_downcast && fd.offset > 0).then(|| (p.clone(), fd.key, fd.offset));
            Some((parent_slot, Some(p), elem))
        }
        JsPlace::IndirectSlot(ptr) => {
            let p = materialize_if_needed(em, indent, ptr);
            let elem = if let Some(parent_size) =
                track_elem_parent_size.filter(|&sz| !was_downcast && fd.offset == 0 && sz > 0)
            {
                let track_elem = em.rt(ShimHelper::TrackElem);
                let pb = PtrMember(&p, PtrProp::Buf);
                let po = PtrMember(&p, PtrProp::Off);
                bind_temp(
                    em,
                    indent,
                    &format!("{track_elem}({pb}, {po}, {parent_size})"),
                )
            } else {
                PtrSlotElem(&p).to_string()
            };
            let parent_slot =
                (!was_downcast && fd.offset > 0).then(|| (p.clone(), fd.key, fd.offset));
            Some((parent_slot, Some(p), elem))
        }
        other => Some((None, None, read_js_place(em, indent, &other)?)),
    }
}

fn remaining_has_non_transparent_proj(
    table: &TypeTable,
    mut ty: TypeId,
    rest: &[Projection],
) -> bool {
    let mut variant: Option<VariantIdx> = None;
    for proj in rest {
        match *proj {
            Projection::Downcast { variant: v } => variant = Some(v),
            Projection::OpaqueCast(t) => {
                ty = t;
                variant = None;
            }
            Projection::Field { field, ty: fty } => {
                if table
                    .field(ty, variant, field)
                    .is_some_and(|fd| matches!(fd.key, FieldKey::Transparent))
                {
                    ty = fty;
                    variant = None;
                } else {
                    return true;
                }
            }
            Projection::Deref
            | Projection::Index(_)
            | Projection::ConstantIndex { .. }
            | Projection::Subslice { .. }
            | Projection::UnwrapUnsafeBinder(_) => return true,
        }
    }
    false
}

fn emit_track_field_expr(
    em: &mut Emitter<'_>,
    base: &str,
    key_expr: &str,
    field_offset: u64,
    parent_size: u64,
    track_parent_slot: Option<&str>,
) -> String {
    let track_field = em.rt(ShimHelper::TrackField);
    match track_parent_slot {
        Some(ps) => {
            format!("{track_field}({base}, {key_expr}, {field_offset}, {parent_size}, {ps})")
        }
        None => format!("{track_field}({base}, {key_expr}, {field_offset}, {parent_size})"),
    }
}

fn format_field_slot_expr(
    base: &str,
    key_expr: &str,
    owned_indirect: bool,
    field_offset: u64,
    parent_size: u64,
    include_zero_bo: bool,
) -> String {
    let mut out = format!("{{ {}: {base}, {}: {key_expr}", PtrProp::Buf, PtrProp::Off);
    if owned_indirect {
        let _ = write!(out, ", {}: 1", PtrProp::FieldOwned);
    }
    if field_offset > 0 || include_zero_bo {
        let _ = write!(out, ", {}: {field_offset}", PtrProp::ByteOff);
    }
    if field_offset > 0 || parent_size > 16 {
        let _ = write!(out, ", {}: {parent_size}", PtrProp::PrefixStride);
    }
    out.push_str(" }");
    out
}

fn maybe_track_indirect_elem(
    em: &mut Emitter<'_>,
    indent: &str,
    next_place: JsPlace,
    elem_ty: TypeId,
    track: bool,
) -> (JsPlace, PlaceRawMeta) {
    let table = em.input().table;
    if track && table.is_indirect(elem_ty) {
        if let JsPlace::Index { base, idx } = next_place {
            let elem_size = value::size_of(table, elem_ty).unwrap_or(1);
            let track_elem = em.rt(ShimHelper::TrackElem);
            let tracked = bind_temp(
                em,
                indent,
                &format!("{track_elem}({base}, {idx}, {elem_size})"),
            );
            return (JsPlace::IndirectDeref(tracked), PlaceRawMeta::ObjectValue);
        }
    }
    (next_place, PlaceRawMeta::Plain)
}

fn step_field_proj(
    em: &mut Emitter<'_>,
    indent: &str,
    cur: JsPlace,
    fd: &mires_object::jir::types::FieldDescriptor,
    ty: TypeId,
    parent_size: u64,
    flags: (bool, bool, bool),
) -> Option<(JsPlace, PlaceRawMeta)> {
    let (was_downcast, track_fields, has_more) = flags;
    let table = em.input().table;
    let interns = em.input().interns;
    let track_elem_sz = (track_fields && !has_more).then_some(parent_size);
    match fd.key {
        FieldKey::Transparent => None,
        FieldKey::Name(id) => {
            let key = interns.str(id)?.to_owned();
            let (parent_slot, track_parent_slot, base) =
                step_field_base(em, indent, cur, was_downcast, fd, track_elem_sz)?;
            if track_fields && table.is_indirect(ty) && has_more {
                let mut key_expr = String::new();
                write_quoted_host_str(&mut key_expr, &key);
                let call = emit_track_field_expr(
                    em,
                    &base,
                    &key_expr,
                    fd.offset,
                    parent_size,
                    track_parent_slot.as_deref(),
                );
                let tracked = bind_temp(em, indent, &call);
                Some((JsPlace::IndirectDeref(tracked), PlaceRawMeta::ObjectValue))
            } else {
                Some((
                    JsPlace::Prop { base, key },
                    PlaceRawMeta::Field {
                        parent_slot,
                        track_parent_slot,
                        owned_slot: true,
                        field_offset: fd.offset,
                        parent_size,
                        is_tuple_idx: false,
                    },
                ))
            }
        }
        FieldKey::Index(i) => {
            let (parent_slot, track_parent_slot, base) =
                step_field_base(em, indent, cur, was_downcast, fd, track_elem_sz)?;
            let idx = i.to_string();
            if track_fields && table.is_indirect(ty) && has_more {
                let call = emit_track_field_expr(
                    em,
                    &base,
                    &idx,
                    fd.offset,
                    parent_size,
                    track_parent_slot.as_deref(),
                );
                let tracked = bind_temp(em, indent, &call);
                Some((JsPlace::IndirectDeref(tracked), PlaceRawMeta::ObjectValue))
            } else {
                Some((
                    JsPlace::Index { base, idx },
                    PlaceRawMeta::Field {
                        parent_slot,
                        track_parent_slot,
                        owned_slot: true,
                        field_offset: fd.offset,
                        parent_size,
                        is_tuple_idx: true,
                    },
                ))
            }
        }
    }
}

fn walk_place_meta(
    em: &mut Emitter<'_>,
    indent: &str,
    place: &Place,
    track_fields: bool,
) -> Option<(JsPlace, PlaceRawMeta)> {
    let table = em.input().table;
    let decl = em.input().body.locals.get(place.local)?;
    let mut cur_ty = decl.ty;
    let mut cur_variant: Option<VariantIdx> = None;
    let (mut cur, mut meta) = if table.is_zst(cur_ty) {
        (JsPlace::Unit, PlaceRawMeta::Plain)
    } else if em.is_boxed(place.local) {
        (
            JsPlace::BoxedLocal(em.local_name(place.local).to_owned()),
            PlaceRawMeta::Plain,
        )
    } else {
        let m = if table.is_indirect(cur_ty) {
            PlaceRawMeta::ObjectValue
        } else {
            PlaceRawMeta::Plain
        };
        (JsPlace::Local(em.local_name(place.local).to_owned()), m)
    };

    for (proj_idx, proj) in place.projection.iter().enumerate() {
        let rest_projs = &place.projection[proj_idx + 1..];
        match *proj {
            Projection::Downcast { variant } => {
                cur_variant = Some(variant);
            }
            Projection::OpaqueCast(ty) => {
                cur_ty = ty;
                cur_variant = None;
            }
            Projection::Deref => {
                let ptr_expr = read_js_place(em, indent, &cur)?;
                let ptr_ty = cur_ty;
                let peeled = table.peeled(ptr_ty);
                let (pointee, is_raw) = match table.get(peeled)?.kind {
                    TypeKind::Reference { pointee, .. } => (pointee, false),
                    TypeKind::RawPointer { pointee, .. } => (pointee, true),
                    _ => return None,
                };
                cur_ty = pointee;
                cur_variant = None;
                meta = PlaceRawMeta::Plain;
                if table.is_zst(pointee) {
                    cur = JsPlace::Unit;
                } else if value::is_str(table, pointee) {
                    if super::is_fat_str_ptr(table, em.input().str_repr, ptr_ty) {
                        cur = JsPlace::FatStr {
                            ptr: ptr_expr,
                            mutable: value::is_mutable_ptr(table, ptr_ty),
                        };
                    } else {
                        cur = JsPlace::ThinStr(ptr_expr);
                    }
                } else if let Some(TypeKind::Slice(elem)) =
                    table.get(table.peeled(pointee)).map(|d| &d.kind)
                {
                    cur = JsPlace::FatSlice {
                        ptr: ptr_expr,
                        elem_ty: *elem,
                    };
                } else if matches!(
                    table.get(table.peeled(pointee)).map(|d| &d.kind),
                    Some(TypeKind::Dynamic { .. })
                ) {
                    cur = JsPlace::FatDyn(ptr_expr);
                } else if table.is_indirect(pointee) {
                    if is_raw {
                        cur = JsPlace::IndirectSlot(ptr_expr);
                    } else {
                        cur = JsPlace::IndirectDeref(ptr_expr);
                        meta = PlaceRawMeta::ObjectValue;
                    }
                } else if let Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    signed,
                }) = table.get(table.peeled(pointee)).map(|d| &d.kind)
                {
                    // Under conservative `dev` `ByteViewPlan::RawByteDerefs`, a `&u8`/`&i8`/`*u8`/`*i8`
                    // slot may point into a byte-scaled view of a wider buffer.
                    cur = JsPlace::ByteSlot {
                        ptr: ptr_expr,
                        signed: *signed,
                    };
                } else {
                    cur = JsPlace::Slot(ptr_expr);
                }
            }
            Projection::Field { field, ty } => {
                let fd = table.field(cur_ty, cur_variant, field)?;
                let parent_size = value::size_of(table, table.peeled(cur_ty)).unwrap_or(0);
                let was_downcast = cur_variant.is_some();
                cur_ty = ty;
                cur_variant = None;
                if table.is_zst(ty) {
                    cur = JsPlace::Unit;
                    meta = PlaceRawMeta::Plain;
                    continue;
                }
                if matches!(fd.key, FieldKey::Transparent) {
                    // Transparent single-field wrapper: identity on the enclosing place & meta.
                } else {
                    let has_more = remaining_has_non_transparent_proj(table, ty, rest_projs);
                    let (next_cur, next_meta) = step_field_proj(
                        em,
                        indent,
                        cur,
                        &fd,
                        ty,
                        parent_size,
                        (was_downcast, track_fields, has_more),
                    )?;
                    cur = next_cur;
                    meta = next_meta;
                }
            }
            Projection::Index(idx_local) => {
                let idx_expr = read_local_expr(em, idx_local);
                let peeled = table.peeled(cur_ty);
                let elem_ty = match table.get(peeled)?.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => element,
                    _ => return None,
                };
                cur_ty = elem_ty;
                cur_variant = None;
                meta = PlaceRawMeta::Plain;
                if table.is_zst(elem_ty) {
                    cur = JsPlace::Unit;
                    continue;
                }
                let next_place = step_index(em, indent, cur, idx_expr, elem_ty)?;
                let track =
                    track_fields && remaining_has_non_transparent_proj(table, elem_ty, rest_projs);
                let (next_cur, next_meta) =
                    maybe_track_indirect_elem(em, indent, next_place, elem_ty, track);
                cur = next_cur;
                meta = next_meta;
            }
            Projection::ConstantIndex {
                offset, from_end, ..
            } => {
                let peeled = table.peeled(cur_ty);
                let (elem_ty, arr_len) = match table.get(peeled)?.kind {
                    TypeKind::Array { element, length } => (element, Some(length)),
                    TypeKind::Slice(element) => (element, None),
                    _ => return None,
                };
                cur_ty = elem_ty;
                cur_variant = None;
                meta = PlaceRawMeta::Plain;
                if table.is_zst(elem_ty) {
                    cur = JsPlace::Unit;
                    continue;
                }
                let next_place = match cur {
                    JsPlace::FatSlice { ptr, .. } => {
                        let s = materialize_if_needed(em, indent, ptr);
                        let s_off = PtrMember(&s, PtrProp::Off);
                        let s_len = PtrMember(&s, PtrProp::Len);
                        let off = if from_end {
                            format!("{s_off} + ({s_len} - {offset})")
                        } else if offset == 0 {
                            s_off.to_string()
                        } else {
                            format!("{s_off} + {offset}")
                        };
                        JsPlace::Index {
                            base: PtrMember(&s, PtrProp::Buf).to_string(),
                            idx: off,
                        }
                    }
                    other => {
                        let base = read_js_place(em, indent, &other)?;
                        let idx = if from_end {
                            let len = arr_len?;
                            len.checked_sub(offset)?.to_string()
                        } else {
                            offset.to_string()
                        };
                        JsPlace::Index { base, idx }
                    }
                };
                let track =
                    track_fields && remaining_has_non_transparent_proj(table, elem_ty, rest_projs);
                let (next_cur, next_meta) =
                    maybe_track_indirect_elem(em, indent, next_place, elem_ty, track);
                cur = next_cur;
                meta = next_meta;
            }
            Projection::Subslice { from, to, from_end } => {
                let JsPlace::FatSlice { ptr, elem_ty } = cur else {
                    return None;
                };
                let s = materialize_if_needed(em, indent, ptr);
                let s_off = PtrMember(&s, PtrProp::Off);
                let s_len = PtrMember(&s, PtrProp::Len);
                let new_off = if from == 0 || table.is_zst(elem_ty) {
                    s_off.to_string()
                } else {
                    format!("{s_off} + {from}")
                };
                let new_len = if from_end {
                    let sub = from.checked_add(to)?;
                    if sub == 0 {
                        s_len.to_string()
                    } else {
                        format!("{s_len} - {sub}")
                    }
                } else {
                    to.checked_sub(from)?.to_string()
                };
                let sub_expr = if table.is_zst(elem_ty) {
                    let sfp = em.rt(ShimHelper::SliceFromParts);
                    format!("{sfp}({s}, {new_len}, 0)")
                } else {
                    format_fat_slice(PtrMember(&s, PtrProp::Buf), new_off, new_len)
                };
                cur = JsPlace::FatSlice {
                    ptr: sub_expr,
                    elem_ty,
                };
                cur_variant = None;
                meta = PlaceRawMeta::Plain;
            }
            Projection::UnwrapUnsafeBinder(_) => return None,
        }
    }

    Some((cur, meta))
}

fn step_index(
    em: &mut Emitter<'_>,
    indent: &str,
    base_place: JsPlace,
    idx_expr: String,
    _elem_ty: TypeId,
) -> Option<JsPlace> {
    match base_place {
        JsPlace::FatSlice { ptr, .. } => {
            let s = materialize_if_needed(em, indent, ptr);
            let off = format!("{} + {idx_expr}", PtrMember(&s, PtrProp::Off));
            Some(JsPlace::Index {
                base: PtrMember(&s, PtrProp::Buf).to_string(),
                idx: off,
            })
        }
        other => {
            let base = read_js_place(em, indent, &other)?;
            Some(JsPlace::Index {
                base,
                idx: idx_expr,
            })
        }
    }
}

/// Evaluates a [`JsPlace`] into a JavaScript value expression.
pub(super) fn read_js_place(em: &mut Emitter<'_>, indent: &str, place: &JsPlace) -> Option<String> {
    Some(match place {
        JsPlace::Local(name) => name.clone(),
        JsPlace::BoxedLocal(name) => format!("{name}[0]"),
        JsPlace::Prop { base, key } => {
            let mut out = String::with_capacity(base.len() + key.len() + 4);
            write_prop_access(&mut out, base, key);
            out
        }
        JsPlace::Index { base, idx } => format!("{base}[{idx}]"),
        JsPlace::Slot(ptr) | JsPlace::IndirectSlot(ptr) => {
            let p = materialize_if_needed(em, indent, ptr.clone());
            PtrSlotElem(&p).to_string()
        }
        JsPlace::ByteSlot { ptr, signed } => {
            let read_byte = em.rt(ShimHelper::ReadByte);
            if *signed {
                format!("{read_byte}({ptr}, true)")
            } else {
                format!("{read_byte}({ptr})")
            }
        }
        JsPlace::IndirectDeref(ptr)
        | JsPlace::FatSlice { ptr, .. }
        | JsPlace::ThinStr(ptr)
        | JsPlace::FatStr { ptr, .. } => ptr.clone(),
        JsPlace::FatDyn(_) => return None,
        JsPlace::Unit => "undefined".to_owned(),
    })
}

/// Emits statement(s) writing `rhs` into `place` at `indent`.
pub(super) fn emit_write_place(
    em: &mut Emitter<'_>,
    indent: &str,
    place: &Place,
    rhs: String,
) -> Option<()> {
    let table = em.input().table;
    if table.is_zst(place.ty) {
        if !is_pure_zst_rhs(&rhs) {
            let _ = writeln!(em.out, "{indent}{rhs};");
        }
        return Some(());
    }
    let js_place = walk_place(em, indent, place)?;
    emit_write_js_place(em, indent, &js_place, rhs)
}

fn is_pure_zst_rhs(rhs: &str) -> bool {
    rhs == "undefined" || is_simple_ident(rhs)
}

pub(super) fn emit_write_js_place(
    em: &mut Emitter<'_>,
    indent: &str,
    place: &JsPlace,
    rhs: String,
) -> Option<()> {
    match place {
        JsPlace::Local(name) => {
            let _ = writeln!(em.out, "{indent}{name} = {rhs};");
        }
        JsPlace::BoxedLocal(name) => {
            let _ = writeln!(em.out, "{indent}{name}[0] = {rhs};");
        }
        JsPlace::Prop { base, key } => {
            em.out.push_str(indent);
            write_prop_access(&mut em.out, base, key);
            let _ = writeln!(em.out, " = {rhs};");
        }
        JsPlace::Index { base, idx } => {
            let _ = writeln!(em.out, "{indent}{base}[{idx}] = {rhs};");
        }
        JsPlace::Slot(ptr) => {
            let p = materialize_if_needed(em, indent, ptr.clone());
            let _ = writeln!(em.out, "{indent}{} = {rhs};", PtrSlotElem(&p));
        }
        JsPlace::IndirectSlot(ptr) => {
            let p = materialize_if_needed(em, indent, ptr.clone());
            let put = em.rt(ShimHelper::Put);
            let _ = writeln!(
                em.out,
                "{indent}{put}({}, {}, {rhs});",
                PtrMember(&p, PtrProp::Buf),
                PtrMember(&p, PtrProp::Off)
            );
        }
        JsPlace::ByteSlot { ptr, .. } => {
            let write_byte = em.rt(ShimHelper::WriteByte);
            let _ = writeln!(em.out, "{indent}{write_byte}({ptr}, {rhs});");
        }
        JsPlace::IndirectDeref(ptr) => {
            // Preserve JS object identity through `&mut T` writes in `dev`.
            let overwrite = em.rt(ShimHelper::Overwrite);
            let _ = writeln!(em.out, "{indent}{overwrite}({ptr}, {rhs});");
        }
        JsPlace::Unit => {
            if !is_pure_zst_rhs(&rhs) {
                let _ = writeln!(em.out, "{indent}{rhs};");
            }
        }
        JsPlace::FatSlice { .. }
        | JsPlace::FatDyn(_)
        | JsPlace::ThinStr(_)
        | JsPlace::FatStr { .. } => return None,
    }
    Some(())
}

/// Emits a borrow expression (`&place` / `&mut place`) matching `place.rs::borrow_view`.
pub(super) fn emit_borrow_place(
    em: &mut Emitter<'_>,
    indent: &str,
    place: &Place,
    mutable: bool,
) -> Option<String> {
    let table = em.input().table;
    if table.is_zst(place.ty) {
        return Some("undefined".to_owned());
    }
    let (js_place, meta) = walk_place_meta(em, indent, place, true)?;
    match js_place {
        JsPlace::ThinStr(expr) => (!mutable).then_some(expr),
        JsPlace::FatStr {
            ptr,
            mutable: src_mut,
        } => {
            if mutable {
                if src_mut {
                    Some(em.rt_call(ShimHelper::ByteSliceRef, &ptr))
                } else {
                    let detached = em.rt_call(ShimHelper::DetachStrMemo, &ptr);
                    Some(em.rt_call(ShimHelper::ByteSliceRef, detached))
                }
            } else if em.input().str_repr.is_fat() {
                Some(em.rt_call(ShimHelper::ByteSliceRef, &ptr))
            } else {
                None
            }
        }
        JsPlace::FatDyn(expr) => Some(expr),
        JsPlace::FatSlice { ptr, elem_ty } => {
            // In conservative `dev`, `needs_byte_slice_ref()` is always true: wrap `&[u8]`/`&[i8]`
            // slice reborrows/subslices in `__rt.byte_slice_ref`.
            if let Some(TypeKind::Integer {
                width: IntWidth::W8,
                signed,
            }) = table.get(table.peeled(elem_ty)).map(|d| &d.kind)
            {
                let byte_slice_ref = em.rt(ShimHelper::ByteSliceRef);
                if *signed {
                    return Some(format!("{byte_slice_ref}({ptr}, true)"));
                }
                return Some(format!("{byte_slice_ref}({ptr})"));
            }
            Some(ptr)
        }
        JsPlace::Unit => Some("undefined".to_owned()),
        other => {
            if table.is_indirect(place.ty) {
                match meta {
                    PlaceRawMeta::Field {
                        track_parent_slot,
                        field_offset,
                        parent_size,
                        ..
                    } => match other {
                        JsPlace::Prop { base, key } => {
                            let mut key_expr = String::new();
                            write_quoted_host_str(&mut key_expr, &key);
                            return Some(emit_track_field_expr(
                                em,
                                &base,
                                &key_expr,
                                field_offset,
                                parent_size,
                                track_parent_slot.as_deref(),
                            ));
                        }
                        JsPlace::Index { base, idx } => {
                            return Some(emit_track_field_expr(
                                em,
                                &base,
                                &idx,
                                field_offset,
                                parent_size,
                                track_parent_slot.as_deref(),
                            ));
                        }
                        other => return read_js_place(em, indent, &other),
                    },
                    PlaceRawMeta::Plain => {
                        if let JsPlace::Index { base, idx } = other {
                            let elem_size = value::size_of(table, place.ty).unwrap_or(1);
                            let track_elem = em.rt(ShimHelper::TrackElem);
                            return Some(format!("{track_elem}({base}, {idx}, {elem_size})"));
                        }
                    }
                    PlaceRawMeta::ObjectValue => {}
                }
                return read_js_place(em, indent, &other);
            }
            // Direct (non-indirect) place -> Slot `{ $b, $o }`.
            match other {
                JsPlace::BoxedLocal(name) => Some(format_slot(name, 0)),
                JsPlace::Prop { base, key } => {
                    let mut key_expr = String::new();
                    write_quoted_host_str(&mut key_expr, &key);
                    if let PlaceRawMeta::Field {
                        field_offset,
                        parent_size,
                        ..
                    } = meta
                    {
                        Some(format_field_slot_expr(
                            &base,
                            &key_expr,
                            false,
                            field_offset,
                            parent_size,
                            true,
                        ))
                    } else {
                        Some(format_slot(base, key_expr))
                    }
                }
                JsPlace::Index { base, idx } => {
                    if let PlaceRawMeta::Field {
                        field_offset,
                        parent_size,
                        is_tuple_idx,
                        ..
                    } = meta
                    {
                        Some(format_field_slot_expr(
                            &base,
                            &idx,
                            false,
                            field_offset,
                            parent_size,
                            is_tuple_idx,
                        ))
                    } else {
                        Some(format_slot(base, idx))
                    }
                }
                JsPlace::Slot(ptr) | JsPlace::ByteSlot { ptr, .. } => Some(ptr),
                JsPlace::Local(_) | JsPlace::IndirectDeref(_) | JsPlace::IndirectSlot(_) => None,
                JsPlace::FatSlice { .. }
                | JsPlace::FatDyn(_)
                | JsPlace::ThinStr(_)
                | JsPlace::FatStr { .. }
                | JsPlace::Unit => unreachable!(),
            }
        }
    }
}

/// Emits a raw pointer expression (`&raw const place` / `&raw mut place`) matching
/// `place.rs::raw_view`.
pub(super) fn emit_raw_ptr_place(
    em: &mut Emitter<'_>,
    indent: &str,
    place: &Place,
    mutable: bool,
) -> Option<String> {
    let table = em.input().table;
    if table.is_zst(place.ty) {
        return Some("undefined".to_owned());
    }
    let (js_place, meta) = walk_place_meta(em, indent, place, true)?;
    match js_place {
        JsPlace::ThinStr(expr) => {
            if mutable {
                return None;
            }
            Some(em.rt_call(ShimHelper::BstrBytes, &expr))
        }
        JsPlace::FatStr {
            ptr,
            mutable: src_mut,
        } => {
            if mutable && !src_mut {
                Some(em.rt_call(ShimHelper::DetachStrMemo, &ptr))
            } else {
                Some(ptr)
            }
        }
        JsPlace::FatSlice { ptr, .. }
        | JsPlace::FatDyn(ptr)
        | JsPlace::Slot(ptr)
        | JsPlace::ByteSlot { ptr, .. }
        | JsPlace::IndirectSlot(ptr) => Some(ptr),
        JsPlace::Unit => Some("undefined".to_owned()),
        JsPlace::BoxedLocal(name) => Some(format_slot(name, 0)),
        other => {
            if !value::is_slot_pointee(table, place.ty) {
                return read_js_place(em, indent, &other);
            }
            match meta {
                PlaceRawMeta::ObjectValue => {
                    let val = read_js_place(em, indent, &other)?;
                    Some(em.rt_call(ShimHelper::Box, &val))
                }
                PlaceRawMeta::Field {
                    parent_slot: Some((ps, key, offset)),
                    ..
                } => {
                    let key_expr = match key {
                        FieldKey::Name(id) => {
                            let mut s = String::new();
                            write_quoted_host_str(&mut s, em.input().interns.str(id)?);
                            s
                        }
                        FieldKey::Index(i) => i.to_string(),
                        FieldKey::Transparent => "undefined".to_owned(),
                    };
                    let mode = if table.is_indirect(place.ty) {
                        1
                    } else if value::size_of(table, place.ty) == Some(1) {
                        2
                    } else {
                        0
                    };
                    let field_ptr = em.rt(ShimHelper::FieldPtr);
                    Some(format!("{field_ptr}({ps}, {key_expr}, {mode}, {offset})"))
                }
                PlaceRawMeta::Field {
                    owned_slot: true,
                    field_offset,
                    parent_size,
                    is_tuple_idx,
                    ..
                } if table.is_indirect(place.ty) => match other {
                    JsPlace::Prop { base, key } => {
                        let mut key_expr = String::new();
                        write_quoted_host_str(&mut key_expr, &key);
                        Some(format_field_slot_expr(
                            &base,
                            &key_expr,
                            true,
                            field_offset,
                            parent_size,
                            true,
                        ))
                    }
                    JsPlace::Index { base, idx } => Some(format_field_slot_expr(
                        &base,
                        &idx,
                        true,
                        field_offset,
                        parent_size,
                        is_tuple_idx,
                    )),
                    _ => None,
                },
                PlaceRawMeta::Field {
                    field_offset,
                    parent_size,
                    is_tuple_idx,
                    ..
                } => match other {
                    JsPlace::Prop { base, key } => {
                        let mut key_expr = String::new();
                        write_quoted_host_str(&mut key_expr, &key);
                        Some(format_field_slot_expr(
                            &base,
                            &key_expr,
                            false,
                            field_offset,
                            parent_size,
                            true,
                        ))
                    }
                    JsPlace::Index { base, idx } => Some(format_field_slot_expr(
                        &base,
                        &idx,
                        false,
                        field_offset,
                        parent_size,
                        is_tuple_idx,
                    )),
                    _ => None,
                },
                _ => match other {
                    JsPlace::Prop { base, key } => {
                        let mut key_expr = String::new();
                        write_quoted_host_str(&mut key_expr, &key);
                        Some(format_slot(base, key_expr))
                    }
                    JsPlace::Index { base, idx } => Some(format_slot(base, idx)),
                    JsPlace::Local(name) | JsPlace::IndirectDeref(name)
                        if table.is_indirect(place.ty) =>
                    {
                        Some(em.rt_call(ShimHelper::Box, &name))
                    }
                    _ => None,
                },
            }
        }
    }
}

/// Evaluates an [`Operand`] to a JavaScript expression.
pub(super) fn emit_operand(em: &mut Emitter<'_>, indent: &str, op: &Operand) -> Option<String> {
    let table = em.input().table;
    match &op.kind {
        OperandKind::Copy(place) => {
            if table.is_zst(op.ty) {
                return Some("undefined".to_owned());
            }
            let js_place = walk_place(em, indent, place)?;
            let val = read_js_place(em, indent, &js_place)?;
            if table.needs_clone(op.ty) {
                emit_clone_expr(em, indent, op.ty, val, 0, false)
            } else {
                Some(val)
            }
        }
        OperandKind::Move(place) => {
            if table.is_zst(op.ty) {
                return Some("undefined".to_owned());
            }
            let js_place = walk_place(em, indent, place)?;
            let val = read_js_place(em, indent, &js_place)?;
            // Moving out of a dereferenced place (`let old = *b; *b = new;`) or partially out of
            // an indirectly borrowed local (`let m = w.inner; *pw = new;`) must detach from the
            // referent's JS object/slot so a subsequent in-place overwrite through the same
            // pointer cannot clobber or alias the moved value.
            let must_detach = place
                .projection
                .iter()
                .any(|p| matches!(p, Projection::Deref))
                || (!place.projection.is_empty() && em.analysis().indirect_borrowed[place.local]);
            if must_detach && table.needs_clone(op.ty) {
                emit_clone_expr(em, indent, op.ty, val, 0, false)
            } else {
                Some(val)
            }
        }
        OperandKind::RuntimeCheck(b) => emit_scalar_bits(em, u128::from(*b), op.ty, 0),
        OperandKind::Constant(c) => emit_constant(em, c, op.ty),
    }
}

fn emit_clone_expr(
    em: &mut Emitter<'_>,
    indent: &str,
    ty: TypeId,
    val: String,
    depth: usize,
    in_arrow: bool,
) -> Option<String> {
    if depth > super::MAX_CLONE_DEPTH {
        return None;
    }
    let table = em.input().table;
    let interns = em.input().interns;
    if !table.needs_clone(ty) {
        return Some(val);
    }
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;

    // Inside `.map(...)` or `Array.from(..., () => ...)` arrows, avoid hoisting statements into
    // `em.out` (which would escape arrow parameter scope); bind non-ident values with an IIFE.
    let wrap_iife = |em: &mut Emitter<'_>,
                     val: String,
                     build: &mut dyn FnMut(&mut Emitter<'_>, &str) -> Option<String>|
     -> Option<String> {
        if is_simple_ident(&val) {
            build(em, &val)
        } else if in_arrow {
            let param = format!("$c{depth}");
            let body = build(em, &param)?;
            Some(format!("(({param}) => ({body}))({val})"))
        } else {
            let v = materialize_if_needed(em, indent, val);
            build(em, &v)
        }
    };

    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => wrap_iife(em, val, &mut |em, v| {
            let mut out = String::from("{ ");
            let mut first = true;
            for f in fields {
                if matches!(f.key, FieldKey::Transparent) {
                    continue;
                }
                let key = field_key_str(interns, f.key)?;
                if !first {
                    out.push_str(", ");
                }
                first = false;
                write_prop_key(&mut out, key);
                out.push_str(": ");
                let mut access = String::new();
                write_prop_access(&mut access, v, key);
                if table.needs_clone(f.ty) {
                    let cloned = emit_clone_expr(em, indent, f.ty, access, depth + 1, in_arrow)?;
                    out.push_str(&cloned);
                } else {
                    out.push_str(&access);
                }
            }
            if first {
                Some("{}".to_owned())
            } else {
                out.push_str(" }");
                Some(out)
            }
        }),
        TypeKind::Tuple(elems) | TypeKind::Closure { upvars: elems, .. } => {
            if elems.is_empty() {
                return Some("undefined".to_owned());
            }
            wrap_iife(em, val, &mut |em, v| {
                let mut out = String::from("[");
                for (i, &et) in elems.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let access = format!("{v}[{i}]");
                    if table.needs_clone(et) {
                        let cloned = emit_clone_expr(em, indent, et, access, depth + 1, in_arrow)?;
                        out.push_str(&cloned);
                    } else {
                        out.push_str(&access);
                    }
                }
                out.push(']');
                Some(out)
            })
        }
        TypeKind::Array { element, .. } => {
            if !table.needs_clone(*element) {
                return Some(format!("{val}.slice()"));
            }
            let elem_param = format!("$e{depth}");
            let cloned =
                emit_clone_expr(em, indent, *element, elem_param.clone(), depth + 1, true)?;
            Some(format!("{val}.map({elem_param} => ({cloned}))"))
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            if !matches!(
                table.enum_repr(peeled),
                Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }))
            ) {
                return None;
            }
            let any_deep = variants.iter().any(|var| {
                var.fields
                    .iter()
                    .any(|f| !matches!(f.key, FieldKey::Transparent) && table.needs_clone(f.ty))
            });
            if !any_deep {
                em.record_ref("Object");
                return Some(format!("Object.assign({{}}, {val})"));
            }
            if variants.len() > super::MAX_CLONE_VARIANTS {
                return None;
            }
            wrap_iife(em, val, &mut |em, v| {
                let mut arms: Vec<(String, String)> = Vec::with_capacity(variants.len());
                for var in variants {
                    let vname = value::variant_name(interns, var);
                    let mut tag_lit = String::new();
                    write_quoted_host_str(&mut tag_lit, vname);
                    let mut obj = format!("{{ {TAG}: {tag_lit}");
                    for f in &var.fields {
                        if matches!(f.key, FieldKey::Transparent) {
                            continue;
                        }
                        let key = field_key_str(interns, f.key)?;
                        obj.push_str(", ");
                        write_prop_key(&mut obj, key);
                        obj.push_str(": ");
                        let mut access = String::new();
                        write_prop_access(&mut access, v, key);
                        if table.needs_clone(f.ty) {
                            // Never hoist evaluation statements outside the `TAG === ...` ternary
                            // guard; an inactive variant's missing field would dereference `undefined`.
                            let cloned =
                                emit_clone_expr(em, indent, f.ty, access, depth + 1, true)?;
                            obj.push_str(&cloned);
                        } else {
                            obj.push_str(&access);
                        }
                    }
                    obj.push_str(" }");
                    arms.push((tag_lit, obj));
                }
                em.record_ref("Object");
                let mut out = format!("Object.assign({{}}, {v})");
                for (tag_lit, obj) in arms.into_iter().rev() {
                    out = format!("({v}.{TAG} === {tag_lit} ? {obj} : {out})");
                }
                Some(out)
            })
        }
        _ => None,
    }
}

fn field_key_str(interns: &mires_object::jir::interns::Interns, key: FieldKey) -> Option<&str> {
    match key {
        FieldKey::Name(id) => interns.str(id),
        FieldKey::Index(_) | FieldKey::Transparent => None,
    }
}

// ---------------------------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------------------------

pub(super) fn emit_constant(
    em: &mut Emitter<'_>,
    constant: &Constant,
    ty: TypeId,
) -> Option<String> {
    match constant {
        Constant::ZeroSized => Some("undefined".to_owned()),
        Constant::Scalar { bits, .. } => emit_scalar_bits(em, *bits, ty, 0),
        Constant::String(id) => emit_const_tree(em, &ConstTree::Str(*id), ty, 0),
        Constant::Pointer { target, offset } => emit_const_tree(
            em,
            &ConstTree::Global {
                target: *target,
                offset: *offset,
            },
            ty,
            0,
        ),
        Constant::Memory(tree) => emit_const_tree(em, tree, ty, 0),
    }
}

pub(super) fn emit_string_literal(em: &mut Emitter<'_>, text: &str) -> String {
    if em.input().str_repr.is_fat() {
        let bstr_bytes = em.rt(ShimHelper::BstrBytes);
        let encoded = crate::lower::bstr::byte_string(text);
        let mut out = String::with_capacity(encoded.len() + 18);
        let _ = write!(out, "{bstr_bytes}(");
        write_quoted_bstr(&mut out, &encoded);
        out.push(')');
        return out;
    }
    let mut out = String::with_capacity(text.len() + 2);
    let encoded = crate::lower::bstr::byte_string(text);
    write_quoted_bstr(&mut out, &encoded);
    out
}

fn emit_const_tree(
    em: &mut Emitter<'_>,
    tree: &ConstTree,
    ty: TypeId,
    depth: usize,
) -> Option<String> {
    if depth > super::MAX_CONST_DEPTH {
        return None;
    }
    let table = em.input().table;
    let interns = em.input().interns;
    let desc = table.get(ty)?;

    if let Some(inner) = desc.js.transparent {
        if let ConstTree::Aggregate(fields) = tree {
            let inner_is_agg = table.get(table.peeled(inner.ty)).is_some_and(|d| {
                matches!(
                    d.kind,
                    TypeKind::Adt {
                        kind: AdtKind::Struct { .. } | AdtKind::Union { .. },
                        ..
                    } | TypeKind::Tuple(_)
                        | TypeKind::Array { .. }
                        | TypeKind::Closure { .. }
                        | TypeKind::CoroutineClosure { .. }
                )
            });
            if !inner_is_agg {
                if let TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                } = &desc.kind
                {
                    if fields.len() == sfields.len() {
                        if let Some(sub) = fields.get(inner.field.as_usize()) {
                            return emit_const_tree(em, sub, inner.ty, depth + 1);
                        }
                    }
                }
            }
        }
        return emit_const_tree(em, tree, inner.ty, depth + 1);
    }
    if let TypeKind::Pattern(base) = desc.kind {
        return emit_const_tree(em, tree, base, depth + 1);
    }

    match tree {
        ConstTree::Unit => {
            if !table.is_zst(ty) {
                if let TypeKind::Array { length, .. } = desc.kind {
                    return Some(format!("new Array({length})"));
                }
            }
            Some("undefined".to_owned())
        }
        ConstTree::Address(addr) => Some(addr.to_string()),
        ConstTree::Scalar { bits, .. } => emit_scalar_bits(em, *bits, ty, depth),
        ConstTree::Str(id) => {
            let text = interns.str(*id)?;
            Some(emit_string_literal(em, text))
        }
        ConstTree::Aggregate(fields) => match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct {
                    fields: sfields, ..
                },
                ..
            } => {
                let mut out = String::from("{ ");
                let mut first = true;
                for (fd, sub) in sfields.iter().zip(fields.iter()) {
                    if matches!(fd.key, FieldKey::Transparent) {
                        continue;
                    }
                    let key = field_key_str(interns, fd.key)?;
                    let val = emit_const_tree(em, sub, fd.ty, depth + 1)?;
                    if !first {
                        out.push_str(", ");
                    }
                    first = false;
                    write_prop_key(&mut out, key);
                    out.push_str(": ");
                    out.push_str(&val);
                }
                if first {
                    Some("{}".to_owned())
                } else {
                    out.push_str(" }");
                    Some(out)
                }
            }
            TypeKind::Tuple(elems) | TypeKind::Closure { upvars: elems, .. } => {
                if elems.is_empty() {
                    return Some("undefined".to_owned());
                }
                let mut out = String::from("[");
                for (i, (&et, sub)) in elems.iter().zip(fields.iter()).enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let val = emit_const_tree(em, sub, et, depth + 1)?;
                    out.push_str(&val);
                }
                out.push(']');
                Some(out)
            }
            TypeKind::Array { element, length } => {
                if table.crosses_transparent_union(*element)
                    && !table.needs_clone(*element)
                    && fields.len() == *length as usize
                    && *length >= 4
                    && fields.iter().all(|sub| matches!(sub, ConstTree::Unit))
                    && emit_const_tree(em, &ConstTree::Unit, *element, depth + 1).as_deref()
                        == Some("undefined")
                {
                    em.record_ref("Array");
                    return Some(format!("new Array({length}).fill(undefined)"));
                }
                let mut out = String::from("[");
                for (i, sub) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let val = emit_const_tree(em, sub, *element, depth + 1)?;
                    out.push_str(&val);
                }
                out.push(']');
                Some(out)
            }
            _ => None,
        },
        ConstTree::Variant { variant, fields } => {
            let variants = table.variants(ty);
            let vdesc = variants.get(variant.as_usize())?;
            let mut entries = Vec::with_capacity(fields.len());
            for (fd, sub) in vdesc.fields.iter().zip(fields.iter()) {
                if matches!(fd.key, FieldKey::Transparent) {
                    continue;
                }
                let key = field_key_str(interns, fd.key)?.to_owned();
                let val = emit_const_tree(em, sub, fd.ty, depth + 1)?;
                entries.push((key, val));
            }
            emit_enum_value(em, ty, *variant, entries)
        }
        ConstTree::Global { target, offset } => match target {
            GlobalReference::Function(f) => {
                let name = interns.str(f.link_name)?.to_owned();
                em.record_ref(&name);
                Some(name)
            }
            GlobalReference::Static(s) => {
                let TypeKind::Reference { pointee, .. } = desc.kind else {
                    return None;
                };
                let name = interns.str(s.link_name)?.to_owned();
                em.record_ref(&name);
                if table.is_indirect(pointee) {
                    Some(name)
                } else {
                    Some(format_slot(name, 0))
                }
            }
            GlobalReference::Type(_) => Some(offset.to_string()),
        },
        ConstTree::Reference(inner) => match desc.kind {
            TypeKind::Reference { pointee, .. } => {
                if value::is_str(table, pointee) {
                    emit_const_tree(em, inner, ty, depth + 1)
                } else if table.is_zst(pointee) {
                    Some("undefined".to_owned())
                } else {
                    None
                }
            }
            TypeKind::RawPointer {
                pointee,
                mutable: false,
            } if em.input().str_repr.is_fat() && value::is_str(table, pointee) => {
                emit_const_tree(em, inner, ty, depth + 1)
            }
            _ => None,
        },
        ConstTree::Slice(elems) if elems.is_empty() => Some(format_fat_slice("[]", 0, 0)),
        _ => None,
    }
}

fn emit_scalar_bits(em: &mut Emitter<'_>, bits: u128, ty: TypeId, depth: usize) -> Option<String> {
    if depth > super::MAX_CONST_DEPTH {
        return None;
    }
    let table = em.input().table;
    let interns = em.input().interns;
    let desc = table.get(ty)?;
    if let Some(inner) = desc.js.transparent {
        return emit_scalar_bits(em, bits, inner.ty, depth + 1);
    }
    if let TypeKind::Pattern(base) = desc.kind {
        return emit_scalar_bits(em, bits, base, depth + 1);
    }
    match &desc.kind {
        TypeKind::Bool => Some(if bits != 0 { "true" } else { "false" }.to_owned()),
        TypeKind::Char => Some((bits as u32).to_string()),
        TypeKind::Integer { width, signed } => match width.int_repr() {
            IntRepr::Number => Some(value::resign(*signed, width.bits(), bits).to_string()),
            IntRepr::BigInt => em.bigint_lits().format_bits(*signed, width.bits(), bits),
        },
        TypeKind::Float(FloatWidth::F32) => {
            let raw = bits as u32;
            let f = f32::from_bits(raw);
            if f.is_nan() && raw != 0x7fc0_0000 {
                em.record_ref("Float32Array");
                em.record_ref("Uint32Array");
                return Some(format!("new Float32Array(Uint32Array.of({raw}).buffer)[0]"));
            }
            let mut out = String::new();
            write_f64_literal(&mut out, f64::from(f));
            Some(out)
        }
        TypeKind::Float(FloatWidth::F64) => {
            let raw = bits as u64;
            let f = f64::from_bits(raw);
            if f.is_nan() && raw != 0x7ff8_0000_0000_0000 {
                let lo = raw as u32;
                let hi = (raw >> 32) as u32;
                em.record_ref("Float64Array");
                em.record_ref("Uint32Array");
                return Some(format!(
                    "new Float64Array(Uint32Array.of({lo}, {hi}).buffer)[0]"
                ));
            }
            let mut out = String::new();
            write_f64_literal(&mut out, f);
            Some(out)
        }
        TypeKind::Reference { .. } | TypeKind::RawPointer { .. } | TypeKind::FnPtr { .. } => {
            Some((bits as u64).to_string())
        }
        TypeKind::Adt {
            kind:
                AdtKind::Enum {
                    variants,
                    tag_layout,
                    ..
                },
            ..
        } => {
            if let Some(EnumRepr::Wire(WireEnumRepr::Number { width, signed })) =
                table.enum_repr(ty)
            {
                let discr = value::resign(signed, width.bits(), bits);
                return format_int_lit(em.bigint_lits(), width.int_repr(), discr);
            }
            if let EnumTagLayout::Direct(width) = tag_layout {
                let idx = variants
                    .iter_enumerated()
                    .find(|(_, v)| width.truncate(v.logical_discr as u128) == bits)
                    .map(|(idx, _)| idx)?;
                return emit_enum_value(em, ty, idx, Vec::new());
            }
            let (idx, carries_payload) = if let EnumTagLayout::Niche(niche) = tag_layout {
                let idx = VariantIdx(value::niche_variant(
                    table,
                    variants.as_slice(),
                    niche,
                    bits,
                ));
                (idx, idx == niche.untagged_variant)
            } else {
                let mut inhabited = variants
                    .iter_enumerated()
                    .filter(|(_, v)| !v.fields.iter().any(|f| value::is_uninhabited(table, f.ty)));
                match (inhabited.next(), inhabited.next()) {
                    (Some((sole, _)), None) => (sole, true),
                    _ => return None,
                }
            };
            let vdesc = variants.get(idx)?;
            let mut entries = Vec::new();
            for f in &vdesc.fields {
                if matches!(f.key, FieldKey::Transparent) {
                    continue;
                }
                let key = field_key_str(interns, f.key)?.to_owned();
                if table.is_zst(f.ty) {
                    entries.push((key, "undefined".to_owned()));
                } else if carries_payload {
                    let val = emit_scalar_bits(em, bits, f.ty, depth + 1)?;
                    entries.push((key, val));
                } else {
                    return None;
                }
            }
            emit_enum_value(em, ty, idx, entries)
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            let mut out = String::from("{ ");
            let mut first = true;
            for f in fields {
                if matches!(f.key, FieldKey::Transparent) {
                    continue;
                }
                let key = field_key_str(interns, f.key)?;
                let val = if table.is_zst(f.ty) {
                    "undefined".to_owned()
                } else {
                    emit_scalar_bits(em, bits, f.ty, depth + 1)?
                };
                if !first {
                    out.push_str(", ");
                }
                first = false;
                write_prop_key(&mut out, key);
                out.push_str(": ");
                out.push_str(&val);
            }
            if first {
                Some("{}".to_owned())
            } else {
                out.push_str(" }");
                Some(out)
            }
        }
        TypeKind::Tuple(elems) | TypeKind::Closure { upvars: elems, .. } => {
            if elems.is_empty() {
                return Some("undefined".to_owned());
            }
            let mut out = String::from("[");
            for (i, &et) in elems.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                if table.is_zst(et) {
                    out.push_str("undefined");
                } else {
                    let val = emit_scalar_bits(em, bits, et, depth + 1)?;
                    out.push_str(&val);
                }
            }
            out.push(']');
            Some(out)
        }
        TypeKind::Array { element, length } => {
            if *length == 0 {
                return Some("[]".to_owned());
            }
            if table.is_zst(*element) {
                em.record_ref("Array");
                return Some(format!("new Array({length}).fill(undefined)"));
            }
            let val = emit_scalar_bits(em, bits, *element, depth + 1)?;
            Some(format!("[{val}]"))
        }
        _ => None,
    }
}

pub(super) fn emit_enum_value(
    em: &Emitter<'_>,
    ty: TypeId,
    variant: VariantIdx,
    fields: Vec<(String, String)>,
) -> Option<String> {
    let table = em.input().table;
    let interns = em.input().interns;
    let peeled = table.peeled(ty);
    let repr = table.enum_repr(peeled)?;
    match repr {
        EnumRepr::Wire(WireEnumRepr::Number { width, .. }) => {
            let discr = table.logical_discriminant(peeled, variant)?;
            format_int_lit(em.bigint_lits(), width.int_repr(), discr)
        }
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: true }) => {
            let vdesc = table.variant(peeled, variant)?;
            let mut out = String::new();
            write_quoted_host_str(&mut out, value::variant_name(interns, vdesc));
            Some(out)
        }
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }) => {
            let vdesc = table.variant(peeled, variant)?;
            let mut tag = String::new();
            write_quoted_host_str(&mut tag, value::variant_name(interns, vdesc));
            let mut out = format!("{{ {TAG}: {tag}");
            for (k, v) in fields {
                out.push_str(", ");
                write_prop_key(&mut out, &k);
                out.push_str(": ");
                out.push_str(&v);
            }
            out.push_str(" }");
            Some(out)
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// Integer masking, binary, unary, casts, aggregates, discriminants
// ---------------------------------------------------------------------------------------------

pub(super) fn mask_expr(
    em: &mut Emitter<'_>,
    repr: IntRepr,
    signed: bool,
    bits: u32,
    expr: String,
) -> String {
    match repr {
        IntRepr::BigInt => {
            em.record_ref("BigInt");
            if signed {
                format!("BigInt.asIntN({bits}, {expr})")
            } else {
                format!("BigInt.asUintN({bits}, {expr})")
            }
        }
        IntRepr::Number => match (signed, bits) {
            (_, 33..) => expr,
            (true, 32) => format!("(({expr}) | 0)"),
            (true, b) => {
                let shift = 32 - b;
                format!("((({expr}) << {shift}) >> {shift})")
            }
            (false, 32) => format!("(({expr}) >>> 0)"),
            (false, b) => {
                let mask = (1u64 << b) - 1;
                format!("(({expr}) & {mask})")
            }
        },
    }
}

fn mask_ty_expr(em: &mut Emitter<'_>, ty: TypeId, expr: String) -> String {
    let table = em.input().table;
    match table.int_info(ty) {
        Some((signed, bits)) => mask_expr(em, table.int_repr(ty), signed, bits, expr),
        None => expr,
    }
}

fn scalar_int_repr(table: &TypeTable, ty: TypeId) -> IntRepr {
    if table.int_info(ty).is_some() {
        return table.int_repr(ty);
    }
    if let Some(EnumRepr::Wire(WireEnumRepr::Number { width, .. })) =
        table.enum_repr(table.peeled(ty))
    {
        return width.int_repr();
    }
    IntRepr::Number
}

pub(super) fn float_round(em: &mut Emitter<'_>, ty: TypeId, expr: String) -> String {
    if value::float_bits(em.input().table, ty) == Some(32) {
        em.record_ref("Math");
        format!("Math.fround({expr})")
    } else {
        expr
    }
}

pub(super) fn emit_rvalue(
    em: &mut Emitter<'_>,
    indent: &str,
    rvalue: &Rvalue,
    dest_ty: TypeId,
) -> Option<String> {
    let table = em.input().table;
    let interns = em.input().interns;

    match rvalue {
        Rvalue::Use(op) | Rvalue::WrapUnsafeBinder(op) => emit_operand(em, indent, op),
        Rvalue::CopyForDeref(place) => {
            let js_place = walk_place(em, indent, place)?;
            read_js_place(em, indent, &js_place)
        }
        Rvalue::Repeat { value: op, count } => {
            let elem = emit_operand(em, indent, op)?;
            if !table.needs_clone(op.ty) {
                if let Some(bits) = value::float_bits(table, op.ty) {
                    if *count == 0 {
                        return Some("[]".to_owned());
                    }
                    let ctor = if bits == 32 {
                        "Float32Array"
                    } else {
                        "Float64Array"
                    };
                    em.record_ref(ctor);
                    Some(format!("new {ctor}({count}).fill({elem})"))
                } else {
                    em.record_ref("Array");
                    Some(format!("new Array({count}).fill({elem})"))
                }
            } else {
                em.record_ref("Array");
                let seed = materialize_if_needed(em, indent, elem);
                let cloned = emit_clone_expr(em, indent, op.ty, seed, 0, true)?;
                Some(format!(
                    "Array.from({{ length: {count} }}, () => ({cloned}))"
                ))
            }
        }
        Rvalue::Reference { kind, place } => {
            let mutable = matches!(kind, BorrowKind::Mutable | BorrowKind::TwoPhase);
            emit_borrow_place(em, indent, place, mutable)
        }
        Rvalue::Reborrow { mutable, place } => emit_borrow_place(em, indent, place, *mutable),
        Rvalue::Cast {
            kind,
            value: op,
            result,
        } => emit_cast(em, indent, *kind, op, *result),
        Rvalue::Binary { op, left, right } => emit_binary(em, indent, *op, left, right, dest_ty),
        Rvalue::Unary { op, value: operand } => {
            let v = emit_operand(em, indent, operand)?;
            match op {
                UnaryOp::Not => {
                    if value::is_bool(table, operand.ty) {
                        Some(format!("!({v})"))
                    } else {
                        Some(mask_ty_expr(em, operand.ty, format!("~({v})")))
                    }
                }
                UnaryOp::Neg => {
                    if value::float_bits(table, operand.ty).is_some() {
                        Some(format!("-({v})"))
                    } else {
                        Some(mask_ty_expr(em, operand.ty, format!("-({v})")))
                    }
                }
                UnaryOp::PtrMetadata => emit_ptr_metadata(em, operand.ty, v),
            }
        }
        Rvalue::Discriminant(place) => emit_discriminant(em, indent, place, dest_ty),
        Rvalue::Aggregate {
            kind,
            result,
            operands,
        } => {
            let mut vals = Vec::with_capacity(operands.len());
            for op in operands {
                vals.push(emit_operand(em, indent, op)?);
            }
            if table.is_zst(*result) {
                return Some("undefined".to_owned());
            }
            // Transparent single-field struct wrapper: aggregate evaluates directly to its one
            // non-ZST field.
            if let Some(inner) = table.transparent_field(*result) {
                return vals.into_iter().nth(inner.field.as_usize());
            }
            match kind {
                AggregateKind::Array(elem_ty) => {
                    if !table.needs_clone(*elem_ty) && !vals.is_empty() && vals.len() <= 256 {
                        if let Some(bits) = value::float_bits(table, *elem_ty) {
                            let ctor = if bits == 32 {
                                "Float32Array"
                            } else {
                                "Float64Array"
                            };
                            em.record_ref(ctor);
                            return Some(format!("{ctor}.of({})", vals.join(", ")));
                        }
                    }
                    let mut out = String::from("[");
                    for (i, v) in vals.into_iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        out.push_str(&v);
                    }
                    out.push(']');
                    Some(out)
                }
                AggregateKind::Tuple | AggregateKind::Closure(_) => {
                    let mut out = String::from("[");
                    for (i, v) in vals.into_iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        out.push_str(&v);
                    }
                    out.push(']');
                    Some(out)
                }
                AggregateKind::Adt { variant, .. } => {
                    let peeled = table.peeled(*result);
                    match &table.get(peeled)?.kind {
                        TypeKind::Adt {
                            kind: AdtKind::Struct { fields, .. },
                            ..
                        } => {
                            let mut out = String::from("{ ");
                            let mut first = true;
                            for (fd, v) in fields.iter().zip(vals) {
                                if matches!(fd.key, FieldKey::Transparent) {
                                    continue;
                                }
                                let key = field_key_str(interns, fd.key)?;
                                if !first {
                                    out.push_str(", ");
                                }
                                first = false;
                                write_prop_key(&mut out, key);
                                out.push_str(": ");
                                out.push_str(&v);
                            }
                            if first {
                                Some("{}".to_owned())
                            } else {
                                out.push_str(" }");
                                Some(out)
                            }
                        }
                        TypeKind::Adt {
                            kind: AdtKind::Enum { variants, .. },
                            ..
                        } => {
                            let vdesc = variants.get(*variant)?;
                            let mut entries = Vec::with_capacity(vals.len());
                            for (fd, v) in vdesc.fields.iter().zip(vals) {
                                if matches!(fd.key, FieldKey::Transparent) {
                                    continue;
                                }
                                let key = field_key_str(interns, fd.key)?.to_owned();
                                entries.push((key, v));
                            }
                            emit_enum_value(em, *result, *variant, entries)
                        }
                        _ => None,
                    }
                }
                _ => None,
            }
        }
        Rvalue::RawPointer { kind, place } => {
            let mutable = matches!(kind, mires_object::jir::semantic::RawPointerKind::Mutable);
            emit_raw_ptr_place(em, indent, place, mutable)
        }
    }
}

fn emit_ref_value_to_raw(em: &mut Emitter<'_>, pointee: TypeId, value: String) -> String {
    let table = em.input().table;
    if !value::is_slot_pointee(table, pointee) || !table.is_indirect(pointee) {
        return value;
    }
    em.rt_call(ShimHelper::Box, &value)
}

fn scalar_view_kind(table: &TypeTable, ty: TypeId) -> Option<String> {
    if value::is_host_boundary(table, ty) {
        return None;
    }
    match value::kind(table, table.peeled(ty)) {
        Some(TypeKind::Integer { signed, width }) if *width > IntWidth::W8 => Some(format!(
            "\"{}{}\"",
            if *signed { 'i' } else { 'u' },
            width.bits()
        )),
        Some(TypeKind::Float(FloatWidth::F32)) => Some("\"f32\"".to_owned()),
        Some(TypeKind::Float(FloatWidth::F64)) => Some("\"f64\"".to_owned()),
        Some(TypeKind::Char) => Some("\"u32\"".to_owned()),
        _ => None,
    }
}

fn emit_fat_str_cast(
    em: &mut Emitter<'_>,
    indent: &str,
    from_ty: TypeId,
    to_ty: TypeId,
    v: String,
) -> Option<String> {
    match super::classify_fat_str_cast(em.input().table, em.input().str_repr, from_ty, to_ty)? {
        super::FatStrCast::Identity => Some(v),
        super::FatStrCast::DataSlot => {
            let p = materialize_if_needed(em, indent, v);
            Some(format_slot(
                PtrMember(&p, PtrProp::Buf),
                PtrMember(&p, PtrProp::Off),
            ))
        }
    }
}

fn emit_ptr_to_ptr(
    em: &mut Emitter<'_>,
    indent: &str,
    from_ty: TypeId,
    to_ty: TypeId,
    mut v: String,
    from_is_ref_in_transmute: bool,
) -> Option<String> {
    let table = em.input().table;
    if super::is_any_str_ptr(table, from_ty) || super::is_any_str_ptr(table, to_ty) {
        return emit_fat_str_cast(em, indent, from_ty, to_ty, v);
    }
    let (Some(from_pt), Some(to_pt)) = (
        value::pointee_of(table, from_ty),
        value::pointee_of(table, to_ty),
    ) else {
        return Some(v);
    };
    let from = table.peeled(from_pt);
    let to = table.peeled(to_pt);
    let from_is_ref = !value::is_raw(table, from_ty) || from_is_ref_in_transmute;
    let to_is_raw = value::is_raw(table, to_ty);

    // Same-principal `dyn` pointer cast.
    if let (
        Some(TypeKind::Dynamic { principal: a, .. }),
        Some(TypeKind::Dynamic { principal: b, .. }),
    ) = (value::kind(table, from), value::kind(table, to))
    {
        if a == b || b.is_none() {
            return Some(v);
        }
        return None;
    }

    // Ref -> Raw erasure to `*const ()` when indirect: `unwrap_rt_box(__rt.box(v)) == v`.
    if from_is_ref
        && to_is_raw
        && table.is_zst(to)
        && value::is_slot_pointee(table, from)
        && table.is_indirect(from)
    {
        return Some(v);
    }

    if from_is_ref && to_is_raw {
        v = emit_ref_value_to_raw(em, from_pt, v);
    }

    if from == to {
        return Some(v);
    }
    if let Some(TypeKind::Slice(elem)) = value::kind(table, from) {
        if table.peeled(*elem) == to {
            return Some(v);
        }
    }
    if table.is_zst(to) {
        if let Some(TypeKind::Slice(elem)) = value::kind(table, from) {
            if table.is_zst(*elem) {
                return Some(v);
            }
            return None;
        }
        let size = value::size_of(table, from)?;
        if table.is_indirect(from) {
            let erase_indirect = em.rt(ShimHelper::EraseIndirect);
            if size > 1 {
                return Some(format!("{erase_indirect}({v}, {size})"));
            }
            return Some(format!("{erase_indirect}({v})"));
        }
        if size > 1 {
            let erase = em.rt(ShimHelper::Erase);
            if let Some(kind) = scalar_view_kind(table, from_pt) {
                return Some(format!("{erase}({v}, {size}, {kind})"));
            }
            return Some(format!("{erase}({v}, {size})"));
        }
        return Some(v);
    }
    if table.is_zst(from) {
        let size = value::size_of(table, to)?;
        let thin = em.rt(ShimHelper::Thin);
        if matches!(
            value::kind(table, table.peeled(to)),
            Some(TypeKind::Array { length: 1, .. })
        ) {
            return Some(format!("{thin}({v}, {size}, 2)"));
        }
        let signed_byte = matches!(
            value::kind(table, to),
            Some(TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            })
        );
        if signed_byte {
            return Some(format!("{thin}({v}, {size}, true)"));
        }
        return Some(format!("{thin}({v}, {size})"));
    }
    None
}

fn emit_transmute(
    em: &mut Emitter<'_>,
    indent: &str,
    from_ty: TypeId,
    to_ty: TypeId,
    v: String,
) -> Option<String> {
    let table = em.input().table;
    let from = table.peeled(from_ty);
    let to = table.peeled(to_ty);
    if from_ty == to_ty || from == to {
        return Some(v);
    }
    if table.is_zst(to_ty) {
        if !is_simple_ident(&v) {
            let _ = writeln!(em.out, "{indent}{v};");
        }
        return Some("undefined".to_owned());
    }
    if super::is_any_str_ptr(table, from) || super::is_any_str_ptr(table, to) {
        return emit_fat_str_cast(em, indent, from, to, v);
    }
    if let (Some((_, fb)), Some((ts, tb))) = (table.int_info(from), table.int_info(to)) {
        if fb == tb {
            return Some(mask_expr(em, table.int_repr(to), ts, tb, v));
        }
    }
    if value::is_bool(table, from) {
        let (ts, tb) = table.int_info(to)?;
        return Some(mask_expr(
            em,
            table.int_repr(to),
            ts,
            tb,
            format!("({v} ? 1 : 0)"),
        ));
    }
    if value::is_bool(table, to) {
        return Some(format!("(({v}) !== 0)"));
    }
    if value::is_char(table, from) {
        let (ts, tb) = table.int_info(to)?;
        return Some(mask_expr(em, IntRepr::Number, ts, tb, v));
    }
    if value::is_char(table, to) {
        return Some(v);
    }
    if let (Some((ebits, esigned)), Some((isigned, ibits))) =
        (super::direct_enum_int_tag(table, from), table.int_info(to))
    {
        if ebits == ibits {
            return Some(if esigned == isigned {
                v
            } else {
                mask_expr(em, table.int_repr(to), isigned, ibits, v)
            });
        }
    }
    if let (Some((isigned, ibits)), Some((ebits, esigned))) =
        (table.int_info(from), super::direct_enum_int_tag(table, to))
    {
        if ibits == ebits {
            return Some(if isigned == esigned {
                v
            } else {
                mask_expr(em, table.int_repr(from), esigned, ebits, v)
            });
        }
    }
    if matches!(
        (value::kind(table, from), value::kind(table, to)),
        (Some(TypeKind::FnPtr { .. }), Some(TypeKind::FnPtr { .. }))
    ) {
        return Some(v);
    }
    if super::direct_enum_int_tag(table, from) == Some((32, false)) {
        return Some(v);
    }
    if let Some((from_signed, 32)) = table.int_info(from) {
        return Some(if from_signed {
            format!("(({v}) >>> 0)")
        } else {
            v
        });
    }
    if let Some((to_signed, 32)) = table.int_info(to) {
        let addr_fn = em.rt(ShimHelper::Addr);
        let addr = match value::pointee_of(table, from) {
            Some(pointee) => {
                let raw = if !value::is_raw(table, from) {
                    emit_ref_value_to_raw(em, pointee, v)
                } else {
                    v
                };
                let stride = super::ptr_addr_stride(table, pointee);
                format!("{addr_fn}({raw}, {stride})")
            }
            None => format!("{addr_fn}({v}, 1)"),
        };
        return Some(mask_expr(em, IntRepr::Number, to_signed, 32, addr));
    }
    // Pointer <-> Pointer.
    let (Some(from_pt), Some(to_pt)) =
        (value::pointee_of(table, from), value::pointee_of(table, to))
    else {
        return None;
    };
    let from_is_ref = !value::is_raw(table, from);
    let to_is_ref = !value::is_raw(table, to);
    let from_shape = table.peeled(from_pt);
    let to_shape = table.peeled(to_pt);
    if from_is_ref && to_is_ref && from_shape == to_shape {
        return Some(v);
    }
    let out = emit_ptr_to_ptr(em, indent, from, to, v, from_is_ref)?;
    if to_is_ref {
        // Wrap raw byte slice -> `&[u8]`/`&[i8]` under conservative `dev` `needs_byte_slice_ref`.
        if let Some(TypeKind::Slice(elem)) = value::kind(table, to_shape) {
            if let Some(TypeKind::Integer {
                width: IntWidth::W8,
                signed,
            }) = value::kind(table, table.peeled(*elem))
            {
                let byte_slice_ref = em.rt(ShimHelper::ByteSliceRef);
                return Some(if *signed {
                    format!("{byte_slice_ref}({out}, true)")
                } else {
                    format!("{byte_slice_ref}({out})")
                });
            }
        }
    }
    Some(out)
}

fn emit_cast(
    em: &mut Emitter<'_>,
    indent: &str,
    kind: CastKind,
    operand: &Operand,
    to_ty: TypeId,
) -> Option<String> {
    let table = em.input().table;
    let from_ty = operand.ty;
    match kind {
        CastKind::PointerCoercion => {
            let from_kind = value::kind(table, from_ty)?;
            let to_kind = value::kind(table, to_ty)?;
            match (from_kind, to_kind) {
                (
                    TypeKind::FnDef {
                        instance: Some(inst),
                        ..
                    },
                    TypeKind::FnPtr { .. },
                ) => {
                    let name = em.input().interns.str(inst.link_name)?.to_owned();
                    em.record_ref(&name);
                    Some(name)
                }
                (
                    TypeKind::Reference {
                        pointee: src_pt, ..
                    },
                    TypeKind::Reference {
                        pointee: dst_pt, ..
                    },
                ) => {
                    if let (Some(TypeKind::Array { element, length }), Some(TypeKind::Slice(_))) =
                        (value::kind(table, *src_pt), value::kind(table, *dst_pt))
                    {
                        let v = emit_operand(em, indent, operand)?;
                        if table.is_zst(*element) {
                            let sfp = em.rt(ShimHelper::SliceFromParts);
                            return Some(format!("{sfp}({v}, {length}, 0)"));
                        }
                        if *length == 0 {
                            let uws = em.rt(ShimHelper::UnwindowSlice);
                            return Some(format!("{uws}({v}, 0)"));
                        }
                        return Some(format_fat_slice(v, 0, *length));
                    }
                    None
                }
                (
                    TypeKind::RawPointer {
                        pointee: src_pt, ..
                    },
                    TypeKind::RawPointer {
                        pointee: dst_pt, ..
                    },
                ) => {
                    let v = emit_operand(em, indent, operand)?;
                    if *src_pt == *dst_pt {
                        return Some(v);
                    }
                    if let Some(TypeKind::Array { element, .. }) = value::kind(table, *src_pt) {
                        if table.peeled(*element) == table.peeled(*dst_pt) {
                            let p = materialize_if_needed(em, indent, v);
                            return Some(format_slot(PtrSlotElem(&p), 0));
                        }
                    }
                    None
                }
                _ => None,
            }
        }
        CastKind::PtrToPtr => {
            let v = emit_operand(em, indent, operand)?;
            emit_ptr_to_ptr(em, indent, from_ty, to_ty, v, false)
        }
        CastKind::Transmute => {
            let v = emit_operand(em, indent, operand)?;
            emit_transmute(em, indent, from_ty, to_ty, v)
        }
        CastKind::Subtype => emit_operand(em, indent, operand),
        CastKind::FloatToFloat => {
            let v = emit_operand(em, indent, operand)?;
            Some(float_round(em, to_ty, v))
        }
        CastKind::IntToFloat => {
            let v = emit_operand(em, indent, operand)?;
            if table.int_repr(from_ty) == IntRepr::BigInt {
                if value::float_bits(table, to_ty) == Some(32) {
                    return Some(em.rt_call(ShimHelper::I2f32Big, &v));
                }
                em.record_ref("Number");
                return Some(format!("Number({v})"));
            }
            Some(float_round(em, to_ty, v))
        }
        CastKind::FloatToInt => {
            let v = emit_operand(em, indent, operand)?;
            let (signed, bits) = table.int_info(to_ty)?;
            match table.int_repr(to_ty) {
                IntRepr::BigInt => {
                    let f2i_big = em.rt(ShimHelper::F2iBig);
                    let s = if signed { "true" } else { "false" };
                    Some(format!("{f2i_big}({v}, {bits}, {s})"))
                }
                IntRepr::Number => {
                    let f2i = em.rt(ShimHelper::F2i);
                    let (min, max): (i64, u64) = if signed {
                        (-(1i64 << (bits - 1)), (1u64 << (bits - 1)) - 1)
                    } else {
                        (0, (1u64 << bits) - 1)
                    };
                    Some(format!("{f2i}({v}, {min}, {max})"))
                }
            }
        }
        CastKind::IntToInt => {
            let v = emit_operand(em, indent, operand)?;
            if value::is_char(table, to_ty) {
                return Some(v);
            }
            let (signed, bits) = table.int_info(to_ty)?;
            let to_repr = table.int_repr(to_ty);
            if value::is_bool(table, from_ty) {
                return Some(match to_repr {
                    IntRepr::BigInt => {
                        let one = em.bigint_lits().format_signed(1)?;
                        let zero = em.bigint_lits().format_signed(0)?;
                        format!("({v} ? {one} : {zero})")
                    }
                    IntRepr::Number => format!("({v} ? 1 : 0)"),
                });
            }
            let from_repr = scalar_int_repr(table, from_ty);
            match (from_repr, to_repr) {
                (IntRepr::Number, IntRepr::Number) => {
                    Some(mask_expr(em, IntRepr::Number, signed, bits, v))
                }
                (IntRepr::Number, IntRepr::BigInt) => {
                    em.record_ref("BigInt");
                    Some(mask_expr(
                        em,
                        IntRepr::BigInt,
                        signed,
                        bits,
                        format!("BigInt({v})"),
                    ))
                }
                (IntRepr::BigInt, IntRepr::BigInt) => {
                    Some(mask_expr(em, IntRepr::BigInt, signed, bits, v))
                }
                (IntRepr::BigInt, IntRepr::Number) => {
                    em.record_ref("Number");
                    let narrowed = mask_expr(em, IntRepr::BigInt, signed, bits, v);
                    Some(format!("Number({narrowed})"))
                }
            }
        }
        _ => None,
    }
}

pub(super) fn emit_ptr_metadata(em: &Emitter<'_>, pointer_ty: TypeId, v: String) -> Option<String> {
    let table = em.input().table;
    let pointee = value::pointee_of(table, pointer_ty)?;
    let pt = table.peeled(pointee);
    match &table.get(pt)?.kind {
        TypeKind::Slice(_) => Some(format!("({v}).{}", PtrProp::Len)),
        TypeKind::Dynamic { .. } => Some(format!("({v}).{}", PtrProp::Meta)),
        TypeKind::Str => {
            if super::is_fat_str_ptr(table, em.input().str_repr, pointer_ty) {
                Some(format!("({v}).{}", PtrProp::Len))
            } else {
                Some(format!("({v}).length"))
            }
        }
        _ if table.get(pt)?.layout.is_sized() => Some("undefined".to_owned()),
        _ => None,
    }
}

pub(super) fn emit_ordering_cmp(
    em: &mut Emitter<'_>,
    indent: &str,
    l: String,
    r: String,
    ordering_ty: TypeId,
) -> Option<String> {
    let table = em.input().table;
    let variants = value::enum_variants(table, ordering_ty);
    let find_var = |wanted: &str| -> Option<String> {
        let idx = variants
            .iter()
            .position(|v| value::variant_name(em.input().interns, v) == wanted)?;
        emit_enum_value(em, ordering_ty, VariantIdx(idx as u32), Vec::new())
    };
    let less = find_var("Less")?;
    let equal = find_var("Equal")?;
    let greater = find_var("Greater")?;
    let lv = materialize_if_needed(em, indent, l);
    let rv = materialize_if_needed(em, indent, r);
    Some(format!(
        "({lv} < {rv} ? {less} : {lv} === {rv} ? {equal} : {greater})"
    ))
}

pub(super) fn emit_binary(
    em: &mut Emitter<'_>,
    indent: &str,
    op: BinaryOp,
    left: &Operand,
    right: &Operand,
    dest_ty: TypeId,
) -> Option<String> {
    let table = em.input().table;
    let l = emit_operand(em, indent, left)?;
    let r = emit_operand(em, indent, right)?;
    let ty = left.ty;

    match op {
        BinaryOp::Cmp => emit_ordering_cmp(em, indent, l, r, dest_ty),
        BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow | BinaryOp::MulWithOverflow => {
            let (signed, bits) = table.int_info(ty)?;
            let repr = table.int_repr(ty);
            if op == BinaryOp::MulWithOverflow && repr == IntRepr::Number && bits == 32 {
                // In JS f64, `l * r` outside i32/u32 range always rounds outside i32/u32 range,
                // while `Math.imul(l, r)` computes the exact low 32 bits.
                let lv = materialize_if_needed(em, indent, l);
                let rv = materialize_if_needed(em, indent, r);
                em.record_ref("Math");
                let prod = format!("Math.imul({lv}, {rv})");
                let wrapped_expr = if signed {
                    prod
                } else {
                    format!("({prod} >>> 0)")
                };
                let w = em.alloc_temp();
                let _ = writeln!(em.out, "{indent}{w} = {wrapped_expr};");
                return Some(format!("[{w}, {w} !== ({lv} * {rv})]"));
            }
            let js_op = match op {
                BinaryOp::AddWithOverflow => "+",
                BinaryOp::SubWithOverflow => "-",
                BinaryOp::MulWithOverflow => "*",
                _ => unreachable!(),
            };
            let exact = em.alloc_temp();
            let _ = writeln!(em.out, "{indent}{exact} = ({l}) {js_op} ({r});");
            let wrapped = em.alloc_temp();
            let masked = mask_expr(em, repr, signed, bits, exact.clone());
            let _ = writeln!(em.out, "{indent}{wrapped} = {masked};");
            Some(format!("[{wrapped}, {wrapped} !== {exact}]"))
        }
        BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
            let js_op = match op {
                BinaryOp::Eq => "===",
                BinaryOp::Ne => "!==",
                BinaryOp::Lt => "<",
                BinaryOp::Le => "<=",
                BinaryOp::Gt => ">",
                BinaryOp::Ge => ">=",
                _ => unreachable!(),
            };
            Some(format!("(({l}) {js_op} ({r}))"))
        }
        BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
            if value::is_bool(table, ty) {
                return Some(match op {
                    BinaryOp::BitAnd => format!("!!(({l}) & ({r}))"),
                    BinaryOp::BitOr => format!("!!(({l}) | ({r}))"),
                    BinaryOp::BitXor => format!("(({l}) !== ({r}))"),
                    _ => unreachable!(),
                });
            }
            let (signed, bits) = table.int_info(ty)?;
            let repr = table.int_repr(ty);
            let js_op = match op {
                BinaryOp::BitAnd => "&",
                BinaryOp::BitOr => "|",
                BinaryOp::BitXor => "^",
                _ => unreachable!(),
            };
            Some(mask_expr(
                em,
                repr,
                signed,
                bits,
                format!("({l}) {js_op} ({r})"),
            ))
        }
        BinaryOp::Shl | BinaryOp::ShlUnchecked | BinaryOp::Shr | BinaryOp::ShrUnchecked => {
            let (signed, bits) = table.int_info(ty)?;
            let repr = table.int_repr(ty);
            let rhs_repr = table.int_repr(right.ty);
            let amt = match repr {
                IntRepr::BigInt => {
                    let r_big = if rhs_repr == IntRepr::BigInt {
                        r
                    } else {
                        em.record_ref("BigInt");
                        format!("BigInt({r})")
                    };
                    let mask_lit = em.bigint_lits().format_signed(i128::from(bits - 1))?;
                    format!("(({r_big}) & {mask_lit})")
                }
                IntRepr::Number => {
                    let r_num = if rhs_repr == IntRepr::BigInt {
                        em.record_ref("Number");
                        em.record_ref("BigInt");
                        format!("Number(BigInt.asUintN(32, {r}))")
                    } else {
                        r
                    };
                    if bits < 32 {
                        format!("(({r_num}) & {})", bits - 1)
                    } else {
                        r_num
                    }
                }
            };
            let js_op = match op {
                BinaryOp::Shl | BinaryOp::ShlUnchecked => "<<",
                BinaryOp::Shr | BinaryOp::ShrUnchecked => {
                    if signed || repr == IntRepr::BigInt {
                        ">>"
                    } else {
                        ">>>"
                    }
                }
                _ => unreachable!(),
            };
            Some(mask_expr(
                em,
                repr,
                signed,
                bits,
                format!("({l}) {js_op} ({amt})"),
            ))
        }
        BinaryOp::Add
        | BinaryOp::AddUnchecked
        | BinaryOp::Sub
        | BinaryOp::SubUnchecked
        | BinaryOp::Mul
        | BinaryOp::MulUnchecked
        | BinaryOp::Div
        | BinaryOp::Rem => {
            if value::float_bits(table, ty).is_some() {
                let js_op = match op {
                    BinaryOp::Add | BinaryOp::AddUnchecked => "+",
                    BinaryOp::Sub | BinaryOp::SubUnchecked => "-",
                    BinaryOp::Mul | BinaryOp::MulUnchecked => "*",
                    BinaryOp::Div => "/",
                    BinaryOp::Rem => "%",
                    _ => unreachable!(),
                };
                return Some(float_round(em, ty, format!("({l}) {js_op} ({r})")));
            }
            let (signed, bits) = table.int_info(ty)?;
            let repr = table.int_repr(ty);
            if matches!(op, BinaryOp::Mul | BinaryOp::MulUnchecked)
                && repr == IntRepr::Number
                && bits == 32
            {
                em.record_ref("Math");
                let prod = format!("Math.imul({l}, {r})");
                return Some(if signed {
                    prod
                } else {
                    format!("({prod} >>> 0)")
                });
            }
            let js_op = match op {
                BinaryOp::Add | BinaryOp::AddUnchecked => "+",
                BinaryOp::Sub | BinaryOp::SubUnchecked => "-",
                BinaryOp::Mul | BinaryOp::MulUnchecked => "*",
                BinaryOp::Div => "/",
                BinaryOp::Rem => "%",
                _ => unreachable!(),
            };
            Some(mask_expr(
                em,
                repr,
                signed,
                bits,
                format!("({l}) {js_op} ({r})"),
            ))
        }
        BinaryOp::Offset => {
            let TypeKind::RawPointer { pointee, .. } = table.get(table.peeled(ty))?.kind else {
                return None;
            };
            let size = value::size_of(table, pointee)?;
            if size == 0 {
                return Some(l);
            }
            let lv = materialize_if_needed(em, indent, l);
            let rv = materialize_if_needed(em, indent, r);
            let buf = PtrMember(&lv, PtrProp::Buf);
            let off = PtrMember(&lv, PtrProp::Off);
            let offset_fn = em.rt(ShimHelper::Offset);
            let fast = if size == 1 {
                let scale = PtrMember(&lv, PtrProp::Scale);
                format!(
                    "{{ {}: {buf}, {}: {off} + {rv}, {}: {scale} }}",
                    PtrProp::Buf,
                    PtrProp::Off,
                    PtrProp::Scale
                )
            } else {
                format_slot(buf, format_args!("{off} + {rv}"))
            };
            let pr = PtrMember(&lv, PtrProp::Provenance);
            let f = PtrMember(&lv, PtrProp::FieldOwned);
            let bo = PtrMember(&lv, PtrProp::ByteOff);
            Some(format!(
                "({rv} === 0 ? {lv} : typeof {off} === \"number\" && {pr} === undefined && {f} === undefined && {bo} === undefined ? {fast} : {offset_fn}({lv}, {rv}, {size}))"
            ))
        }
    }
}

fn emit_discriminant(
    em: &mut Emitter<'_>,
    indent: &str,
    place: &Place,
    discr_ty: TypeId,
) -> Option<String> {
    let table = em.input().table;
    let interns = em.input().interns;
    let ty = place.ty;
    let discr_repr = table.int_repr(discr_ty);

    // Transparent wrapper struct/single-variant enum always has discriminant 0.
    if table.transparent_field(ty).is_some() {
        return format_int_lit(em.bigint_lits(), discr_repr, 0);
    }
    let peeled = table.peeled(ty);
    let Some(repr) = table.enum_repr(peeled) else {
        return format_int_lit(em.bigint_lits(), discr_repr, 0);
    };

    let variants = table.variants(peeled);
    let inhabited: Vec<usize> = variants
        .iter()
        .enumerate()
        .filter(|(_, v)| !v.fields.iter().any(|f| value::is_uninhabited(table, f.ty)))
        .map(|(i, _)| i)
        .collect();
    let untagged = matches!(
        table.get(peeled).map(|d| &d.kind),
        Some(TypeKind::Adt {
            kind: AdtKind::Enum {
                tag_layout: EnumTagLayout::None,
                ..
            },
            ..
        }) if !matches!(repr, EnumRepr::Wire(WireEnumRepr::Number { .. }))
    );
    if inhabited.len() <= 1 || untagged {
        let idx = VariantIdx(inhabited.first().copied().unwrap_or(0) as u32);
        let discr = table.logical_discriminant(peeled, idx).unwrap_or(0);
        let eff_repr = match repr {
            EnumRepr::Wire(WireEnumRepr::Number { width, .. }) => width.int_repr(),
            _ => discr_repr,
        };
        return format_int_lit(em.bigint_lits(), eff_repr, discr);
    }

    let js_place = walk_place(em, indent, place)?;
    let val = read_js_place(em, indent, &js_place)?;

    match repr {
        EnumRepr::Wire(WireEnumRepr::Number { .. }) => Some(val),
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless }) => {
            let tag_expr = if fieldless {
                val
            } else {
                format!("{val}.{TAG}")
            };
            let t = materialize_if_needed(em, indent, tag_expr);
            let mut iter = variants.iter().enumerate();
            let last_idx = variants.len().checked_sub(1)?;
            let last_discr = table.logical_discriminant(peeled, VariantIdx(last_idx as u32))?;
            let mut chain = format_int_lit(em.bigint_lits(), discr_repr, last_discr)?;
            let mut prefix: Vec<(String, String)> = Vec::with_capacity(last_idx);
            for (i, vdesc) in &mut iter {
                if i == last_idx {
                    break;
                }
                let mut tag_lit = String::new();
                write_quoted_host_str(&mut tag_lit, value::variant_name(interns, vdesc));
                let discr = table.logical_discriminant(peeled, VariantIdx(i as u32))?;
                prefix.push((
                    tag_lit,
                    format_int_lit(em.bigint_lits(), discr_repr, discr)?,
                ));
            }
            for (tag_lit, discr_lit) in prefix.into_iter().rev() {
                chain = format!("({t} === {tag_lit} ? {discr_lit} : {chain})");
            }
            Some(chain)
        }
        _ => None,
    }
}

pub(super) fn emit_statement(em: &mut Emitter<'_>, indent: &str, stmt: &Statement) -> Option<()> {
    let table = em.input().table;
    match &stmt.kind {
        StatementKind::Nop | StatementKind::StorageDead(_) | StatementKind::Assume(_) => Some(()),
        StatementKind::StorageLive(local) => {
            if em.analysis().needs_fresh_container[*local] {
                let ty = em.input().body.locals[*local].ty;
                let init = fresh_container_expr(em, ty)?;
                let name = em.local_name(*local).to_owned();
                let _ = writeln!(em.out, "{indent}{name} = {init};");
            }
            Some(())
        }
        StatementKind::Assign { destination, value } => {
            let rhs = emit_rvalue(em, indent, value, destination.ty)?;
            emit_write_place(em, indent, destination, rhs)
        }
        StatementKind::SetDiscriminant { place, variant } => {
            let peeled = table.peeled(place.ty);
            let repr = table.enum_repr(peeled)?;
            match repr {
                EnumRepr::Wire(WireEnumRepr::Number { width, .. }) => {
                    let discr = table.logical_discriminant(peeled, *variant)?;
                    let lit = format_int_lit(em.bigint_lits(), width.int_repr(), discr)?;
                    emit_write_place(em, indent, place, lit)
                }
                EnumRepr::Wire(WireEnumRepr::Tag { fieldless: true }) => {
                    let vdesc = table.variant(peeled, *variant)?;
                    let mut lit = String::new();
                    write_quoted_host_str(&mut lit, value::variant_name(em.input().interns, vdesc));
                    emit_write_place(em, indent, place, lit)
                }
                EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }) => {
                    let vdesc = table.variant(peeled, *variant)?;
                    let mut tag = String::new();
                    write_quoted_host_str(&mut tag, value::variant_name(em.input().interns, vdesc));
                    let js_place = walk_place(em, indent, place)?;
                    let is_fieldless_var = vdesc
                        .fields
                        .iter()
                        .all(|f| matches!(f.key, FieldKey::Transparent) || table.is_zst(f.ty));
                    if is_fieldless_var
                        && place.projection.is_empty()
                        && !em.analysis().indirect_borrowed[place.local]
                    {
                        emit_write_js_place(em, indent, &js_place, format!("{{ {TAG}: {tag} }}"))
                    } else {
                        let base = read_js_place(em, indent, &js_place)?;
                        let _ = writeln!(em.out, "{indent}{base}.{TAG} = {tag};");
                        Some(())
                    }
                }
                _ => None,
            }
        }
        StatementKind::CopyNonOverlapping { .. } => None,
    }
}
