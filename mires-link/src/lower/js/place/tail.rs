//! Unsized tail projections (`dyn Trait`, nested DST structs, ZST slices, `str`/slice tails).

use crate::jir::decline::OpClass;
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr::{self, BUF, META, OFF, PTR};
use mires_object::jir::types::{AdtKind, BoundaryKind, FieldKey, TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use super::super::value;
use super::super::{decline, shim_call, JsCx, Res};
use super::{DerefCarry, JsPlace, PlaceMeta, StrPlace};

/// Projection inputs for an unsized tail field step.
pub(super) struct TailProj {
    pub(super) owner_ty: TypeId,
    pub(super) record: Expr,
    pub(super) key: FieldKey,
    pub(super) tail_ty: TypeId,
    pub(super) field_offset: u64,
}

/// Carried fat-pointer metadata and walk flags for [`JsCx::tail_place`].
pub(super) struct TailCarry {
    pub(super) meta: Option<Expr>,
    pub(super) raw: Option<Expr>,
    pub(super) has_more: bool,
    pub(super) track_addr: bool,
}

/// Static layout metadata for projecting a nested custom DST tail field.
struct NestedDstLayout {
    field_offset: u64,
    owner_stride: u64,
    dyn_tail_static_align: Option<u64>,
}

fn is_js_obj(expr: &Expr) -> Expr {
    jsast::binary(
        BinOp::And,
        jsast::binary(BinOp::StrictNe, expr.clone(), jsast::null()),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(jsast::UnOp::TypeOf, expr.clone()),
            jsast::string("object"),
        ),
    )
}

/// Whole-program classification of the concrete values stored in a `dyn Trait` unsized tail.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DynTailValRepr {
    /// At least one live concrete implementor may be a `{ $b, $o }` slot, `{ $p, $m }` fat
    /// pointer, or unavailable in `self.table` — emit the full 6-branch direct-vs-indirect check.
    Unknown,
    /// Every live concrete implementor is proven non-slot and non-fat-pointer (e.g. closures,
    /// structs, tuples, arrays, primitives, or ZSTs), so `v.$b`/`v.$o`/`v.$p`/`v.$m` can never
    /// match and only `v === null || typeof v !== "object"` is needed.
    NonSlotOrPrimitive,
    /// Every live concrete implementor is a non-ZST, indirect, non-slot, non-fat-pointer JS
    /// object (`Struct` / `Tuple` / `Closure` / `Array`), so `r[key]` is already the data pointer.
    AlwaysIndirectObject,
}

fn is_direct_dyn_tail_val_non_slot(v_id: &Expr) -> Expr {
    jsast::binary(
        BinOp::Or,
        jsast::binary(BinOp::StrictEq, v_id.clone(), jsast::null()),
        jsast::binary(
            BinOp::StrictNe,
            jsast::unary(jsast::UnOp::TypeOf, v_id.clone()),
            jsast::string("object"),
        ),
    )
}

fn is_direct_dyn_tail_val(v_id: &Expr) -> Expr {
    jsast::binary(
        BinOp::Or,
        jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::StrictEq, v_id.clone(), jsast::null()),
            jsast::binary(
                BinOp::StrictNe,
                jsast::unary(jsast::UnOp::TypeOf, v_id.clone()),
                jsast::string("object"),
            ),
        ),
        jsast::binary(
            BinOp::Or,
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(v_id.clone(), BUF),
                    jsast::undefined(),
                ),
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(v_id.clone(), OFF),
                    jsast::undefined(),
                ),
            ),
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(v_id.clone(), PTR),
                    jsast::undefined(),
                ),
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(v_id.clone(), META),
                    jsast::undefined(),
                ),
            ),
        ),
    )
}

impl<'a> JsCx<'a> {
    /// Classifies all live concrete implementors of `tail_peeled` (`TypeKind::Dynamic`) via
    /// `self.plans.vtables` so `tail_place_dynamic_untracked` can elide impossible `.$b`/`$p`
    /// prototype-chain checks (or the entire direct-vs-indirect branch) while failing closed when
    /// any live vtable is missing from `self.table` or may lower to a slot/fat pointer.
    fn classify_dyn_tail_val_repr(&self, tail_peeled: TypeId) -> DynTailValRepr {
        let Some(TypeKind::Dynamic {
            principal: Some(principal),
            ..
        }) = value::kind(self.table, tail_peeled)
        else {
            return DynTailValRepr::Unknown;
        };
        let mut matched = 0usize;
        let mut all_indirect = true;
        for (concrete_ty, p) in self.env.plans.vtables.keys() {
            if *p != Some(*principal) {
                continue;
            }
            matched += 1;
            let peeled = self.table.peeled(*concrete_ty);
            let Some(desc) = self.table.get(peeled) else {
                return DynTailValRepr::Unknown;
            };
            if desc.js.pointer_form().is_some() || desc.boundary_kind() != BoundaryKind::None {
                return DynTailValRepr::Unknown;
            }
            let is_plain_indirect_obj = !desc.layout.is_zst()
                && desc.js.is_indirect
                && matches!(
                    desc.kind,
                    TypeKind::Adt {
                        kind: AdtKind::Struct { .. },
                        ..
                    } | TypeKind::Tuple(_)
                        | TypeKind::Closure { .. }
                        | TypeKind::Array { .. }
                );
            if is_plain_indirect_obj {
                continue;
            }
            let is_non_slot_prim_or_zst = desc.layout.is_zst()
                || matches!(
                    desc.kind,
                    TypeKind::Bool
                        | TypeKind::Char
                        | TypeKind::Integer { .. }
                        | TypeKind::Float(_)
                        | TypeKind::FnDef { .. }
                );
            if is_non_slot_prim_or_zst {
                all_indirect = false;
                continue;
            }
            return DynTailValRepr::Unknown;
        }
        if matched == 0 {
            DynTailValRepr::Unknown
        } else if all_indirect {
            DynTailValRepr::AlwaysIndirectObject
        } else {
            DynTailValRepr::NonSlotOrPrimitive
        }
    }

    /// Zero-IIFE inline comma sequence for an address-unobserved (`!track_addr`) `dyn Trait` tail
    /// projection, avoiding per-deref arrow closure allocation and `_boxes` / `_track_field`
    /// provenance overhead while preserving null/non-object and direct-vs-indirect tail semantics.
    fn tail_place_dynamic_untracked(
        &mut self,
        record: Expr,
        key_name: String,
        tail: Expr,
        raw_tail: Option<Expr>,
        val_repr: DynTailValRepr,
    ) -> (JsPlace, DerefCarry, PlaceMeta) {
        let mut seq = Vec::new();
        let (r_id, m_expr) = if let Some(raw_ptr) = raw_tail {
            let rp_id = if matches!(&raw_ptr, Expr::Ident(_)) {
                raw_ptr
            } else {
                let t = self.alloc_temp();
                seq.push(jsast::assign(
                    jsast::AssignTarget::ident(t.clone()),
                    raw_ptr,
                ));
                jsast::id(t)
            };
            let s_tmp = self.alloc_temp();
            let s_id = jsast::id(s_tmp.clone());
            seq.push(jsast::assign(
                jsast::AssignTarget::ident(s_tmp),
                jsast::member(rp_id.clone(), PTR),
            ));
            let r_tmp = self.alloc_temp();
            let r_id = jsast::id(r_tmp.clone());
            let rec = jsast::cond(
                is_js_obj(&s_id),
                jsast::index(ptr::slot_buf(s_id.clone()), ptr::slot_off(s_id.clone())),
                s_id,
            );
            seq.push(jsast::assign(jsast::AssignTarget::ident(r_tmp), rec));
            (r_id, jsast::member(rp_id, META))
        } else {
            let r_id = if matches!(&record, Expr::Ident(_)) {
                record
            } else {
                let t = self.alloc_temp();
                seq.push(jsast::assign(jsast::AssignTarget::ident(t.clone()), record));
                jsast::id(t)
            };
            let m_id = if matches!(&tail, Expr::Ident(_)) {
                tail
            } else {
                let t = self.alloc_temp();
                seq.push(jsast::assign(jsast::AssignTarget::ident(t.clone()), tail));
                jsast::id(t)
            };
            (r_id, m_id)
        };
        let obj_data = match val_repr {
            DynTailValRepr::AlwaysIndirectObject => jsast::member(r_id.clone(), key_name),
            DynTailValRepr::NonSlotOrPrimitive | DynTailValRepr::Unknown => {
                let v_tmp = self.alloc_temp();
                let v_id = jsast::id(v_tmp.clone());
                let direct_slot = ptr::slot(r_id.clone(), jsast::string(key_name.clone()));
                let direct_cond = match val_repr {
                    DynTailValRepr::NonSlotOrPrimitive => is_direct_dyn_tail_val_non_slot(&v_id),
                    DynTailValRepr::Unknown => is_direct_dyn_tail_val(&v_id),
                    DynTailValRepr::AlwaysIndirectObject => unreachable!(),
                };
                super::super::ptr::sequenced_vec(
                    vec![jsast::assign(
                        jsast::AssignTarget::ident(v_tmp),
                        jsast::member(r_id.clone(), key_name),
                    )],
                    jsast::cond(direct_cond, direct_slot, v_id),
                )
            }
        };
        let data_ptr = jsast::cond(is_js_obj(&r_id), obj_data, r_id);
        let expr = super::super::ptr::sequenced_vec(seq, ptr::fat_dyn(data_ptr, m_expr));
        (JsPlace::Deref(expr), DerefCarry::None, PlaceMeta::Plain)
    }

    /// Projects the `dyn Trait` unsized tail of a custom DST struct into its `{ $p, $m }` fat
    /// pointer representation, preserving either an indirect object field or a direct field slot.
    #[cfg(test)]
    pub(super) fn tail_place_dynamic(
        &mut self,
        record: Expr,
        key: FieldKey,
        field_offset: u64,
        tail: Expr,
        raw_tail: Option<Expr>,
        track_addr: bool,
    ) -> (JsPlace, DerefCarry, PlaceMeta) {
        self.tail_place_dynamic_with_repr(
            record,
            key,
            field_offset,
            tail,
            raw_tail,
            track_addr,
            DynTailValRepr::Unknown,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal tail projection helper carrying already-unpacked TailProj/TailCarry fields"
    )]
    fn tail_place_dynamic_with_repr(
        &mut self,
        record: Expr,
        key: FieldKey,
        field_offset: u64,
        tail: Expr,
        raw_tail: Option<Expr>,
        track_addr: bool,
        val_repr: DynTailValRepr,
    ) -> (JsPlace, DerefCarry, PlaceMeta) {
        let key_name = value::key_name(self.interns, key).expect("tail field key");
        if !track_addr {
            return self.tail_place_dynamic_untracked(record, key_name, tail, raw_tail, val_repr);
        }
        let v_id = jsast::id("$v");
        let r_id = jsast::id("$r");
        let m_id = jsast::id("$m");
        let is_direct = is_direct_dyn_tail_val(&v_id);
        let emit_bo = field_offset > 0 && track_addr;
        let track_dyn_boxes = emit_bo && self.heap().any_boxed();
        let bo_id = jsast::id("$bo");
        let aligned_bo_stmts = || -> Vec<Stmt> {
            // A `dyn Trait` unsized tail's actual byte offset inside its enclosing DST struct is
            // `round_up(field_offset, align)` where `align` is vtable slot 2 (`$m[2]`).
            let a_id = jsast::id("$a");
            let align_expr = jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::And,
                    m_id.clone(),
                    jsast::index(m_id.clone(), jsast::num(2.0)),
                ),
                jsast::num(1.0),
            );
            let aligned = jsast::binary(
                BinOp::UShr,
                jsast::binary(
                    BinOp::BitAnd,
                    jsast::binary(
                        BinOp::Add,
                        jsast::num(field_offset as f64),
                        jsast::binary(BinOp::Sub, a_id.clone(), jsast::num(1.0)),
                    ),
                    jsast::unary(jsast::UnOp::Neg, a_id),
                ),
                jsast::num(0.0),
            );
            vec![
                jsast::const_("$a", align_expr),
                jsast::const_("$bo", aligned),
            ]
        };
        let direct_slot = if emit_bo {
            jsast::object_of(vec![
                (ptr::BUF, r_id.clone()),
                (ptr::OFF, jsast::string(key_name.clone())),
                (ptr::PtrProp::ByteOff.as_str(), bo_id.clone()),
            ])
        } else {
            ptr::slot(r_id.clone(), jsast::string(key_name.clone()))
        };
        let d_id = jsast::id("$d");
        let data_ptr = jsast::cond(
            if track_dyn_boxes {
                d_id.clone()
            } else {
                is_direct.clone()
            },
            direct_slot,
            v_id,
        );
        let dyn_expr = if let Some(raw_ptr) = raw_tail {
            let rp_id = jsast::id("$rp");
            let s_id = jsast::id("$s");
            let rec = jsast::cond(
                is_js_obj(&s_id),
                jsast::index(ptr::slot_buf(s_id.clone()), ptr::slot_off(s_id.clone())),
                s_id.clone(),
            );
            let mut stmts = vec![
                jsast::const_("$s", jsast::member(rp_id.clone(), PTR)),
                jsast::const_("$m", jsast::member(rp_id, META)),
                jsast::const_("$r", rec),
                jsast::if_(
                    jsast::unary(jsast::UnOp::Not, is_js_obj(&r_id)),
                    vec![jsast::ret(ptr::fat_dyn(r_id.clone(), m_id.clone()))],
                ),
            ];
            if emit_bo {
                stmts.extend(aligned_bo_stmts());
            }
            stmts.push(jsast::const_(
                "$v",
                jsast::member(r_id.clone(), key_name.clone()),
            ));
            if track_dyn_boxes {
                stmts.push(jsast::const_("$d", is_direct));
                let boxes = jsast::member(jsast::id("__rt"), "_boxes");
                let set_parent = jsast::if_(
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(
                            BinOp::And,
                            jsast::binary(BinOp::StrictNe, boxes.clone(), jsast::null()),
                            is_js_obj(&s_id),
                        ),
                        jsast::unary(
                            jsast::UnOp::Not,
                            jsast::method_call(boxes.clone(), "has", vec![r_id.clone()]),
                        ),
                    ),
                    vec![jsast::expr_stmt(jsast::method_call(
                        boxes,
                        "set",
                        vec![r_id.clone(), s_id.clone()],
                    ))],
                );
                let track_field = jsast::expr_stmt(shim_call(
                    ShimHelper::TrackField,
                    vec![
                        r_id,
                        jsast::string(key_name),
                        bo_id,
                        jsast::undefined(),
                        s_id,
                    ],
                ));
                stmts.push(jsast::if_else(d_id, vec![set_parent], vec![track_field]));
            }
            stmts.push(jsast::ret(ptr::fat_dyn(data_ptr, m_id)));
            jsast::call(
                jsast::arrow_block(vec!["$rp".to_owned()], stmts),
                vec![raw_ptr],
            )
        } else {
            let mut stmts = vec![jsast::if_(
                jsast::unary(jsast::UnOp::Not, is_js_obj(&r_id)),
                vec![jsast::ret(ptr::fat_dyn(r_id.clone(), m_id.clone()))],
            )];
            if emit_bo {
                stmts.extend(aligned_bo_stmts());
            }
            stmts.push(jsast::const_(
                "$v",
                jsast::member(r_id.clone(), key_name.clone()),
            ));
            if track_dyn_boxes {
                stmts.push(jsast::const_("$d", is_direct));
                stmts.push(jsast::if_(
                    jsast::unary(jsast::UnOp::Not, d_id),
                    vec![jsast::expr_stmt(shim_call(
                        ShimHelper::TrackField,
                        vec![r_id, jsast::string(key_name), bo_id],
                    ))],
                ));
            }
            stmts.push(jsast::ret(ptr::fat_dyn(data_ptr, m_id)));
            jsast::call(
                jsast::arrow_block(vec!["$r".to_owned(), "$m".to_owned()], stmts),
                vec![record, tail],
            )
        };
        (JsPlace::Deref(dyn_expr), DerefCarry::None, PlaceMeta::Plain)
    }

    fn tail_place_nested_dst(
        &self,
        record: Expr,
        key: FieldKey,
        layout: NestedDstLayout,
        tail: Expr,
        raw_tail: Option<Expr>,
        has_more: bool,
    ) -> (JsPlace, DerefCarry, PlaceMeta) {
        let NestedDstLayout {
            field_offset,
            owner_stride,
            dyn_tail_static_align,
        } = layout;
        let key_name = value::key_name(self.interns, key).expect("tail field key");
        let r_id = jsast::id("$r");
        let read_inner_field = jsast::cond(
            is_js_obj(&r_id),
            value::field_expr(self.interns, r_id.clone(), key),
            r_id.clone(),
        );
        if has_more {
            let inner_record = jsast::call(
                jsast::arrow(vec!["$r".to_owned()], read_inner_field),
                vec![record],
            );
            let inner_raw = raw_tail.map(|raw_ptr| {
                let rp_id = jsast::id("$rp");
                let s_id = jsast::id("$s");
                jsast::call(
                    jsast::arrow_block(
                        vec!["$rp".to_owned()],
                        vec![
                            jsast::const_("$s", jsast::member(rp_id.clone(), PTR)),
                            jsast::if_(
                                jsast::unary(jsast::UnOp::Not, is_js_obj(&s_id)),
                                vec![jsast::ret(rp_id.clone())],
                            ),
                            jsast::const_(
                                "$r",
                                jsast::index(ptr::slot_buf(s_id.clone()), ptr::slot_off(s_id)),
                            ),
                            jsast::if_(
                                jsast::unary(jsast::UnOp::Not, is_js_obj(&r_id)),
                                vec![jsast::ret(ptr::fat_dyn(
                                    r_id.clone(),
                                    jsast::member(rp_id.clone(), META),
                                ))],
                            ),
                            jsast::ret(ptr::fat_dyn(
                                ptr::slot(r_id, jsast::string(key_name)),
                                jsast::member(rp_id, META),
                            )),
                        ],
                    ),
                    vec![raw_ptr],
                )
            });
            return (
                JsPlace::Deref(inner_record),
                DerefCarry::UnsizedTail {
                    meta: tail,
                    raw: inner_raw,
                },
                PlaceMeta::Plain,
            );
        }
        let inner_fat = if let Some(raw_ptr) = raw_tail {
            let rp_id = jsast::id("$rp");
            let s_id = jsast::id("$s");
            let v_id = jsast::id("$v");
            let sc_id = jsast::id("$sc");
            let rec = jsast::cond(
                is_js_obj(&s_id),
                jsast::index(ptr::slot_buf(s_id.clone()), ptr::slot_off(s_id.clone())),
                s_id.clone(),
            );
            let mut stmts = vec![
                jsast::const_("$s", jsast::member(rp_id.clone(), PTR)),
                jsast::const_("$r", rec),
                jsast::const_("$v", read_inner_field),
            ];
            if field_offset > 0 {
                let (off_expr, stride_expr) = if let Some(static_align) = dyn_tail_static_align {
                    // For a nested `dyn Trait` DST field (e.g. `RcInner<RefCell<dyn T>>.value`),
                    // the runtime byte offset rounds `field_offset` up to `max(static_align, $m[2])`.
                    let m_id = jsast::id("$m");
                    let a_id = jsast::id("$a");
                    let bo_id = jsast::id("$bo");
                    let dyn_align = jsast::binary(
                        BinOp::Or,
                        jsast::binary(
                            BinOp::And,
                            m_id.clone(),
                            jsast::index(m_id, jsast::num(2.0)),
                        ),
                        jsast::num(1.0),
                    );
                    let eff_align = if static_align > 1 {
                        jsast::method_call(
                            jsast::id("Math"),
                            "max",
                            vec![jsast::num(static_align as f64), dyn_align],
                        )
                    } else {
                        dyn_align
                    };
                    let aligned_bo = jsast::binary(
                        BinOp::UShr,
                        jsast::binary(
                            BinOp::BitAnd,
                            jsast::binary(
                                BinOp::Add,
                                jsast::num(field_offset as f64),
                                jsast::binary(BinOp::Sub, a_id.clone(), jsast::num(1.0)),
                            ),
                            jsast::unary(jsast::UnOp::Neg, a_id),
                        ),
                        jsast::num(0.0),
                    );
                    stmts.push(jsast::const_("$m", jsast::member(rp_id.clone(), META)));
                    stmts.push(jsast::const_("$a", eff_align));
                    stmts.push(jsast::const_("$bo", aligned_bo));
                    let stride = if owner_stride > field_offset {
                        jsast::method_call(
                            jsast::id("Math"),
                            "max",
                            vec![jsast::num(owner_stride as f64), bo_id.clone()],
                        )
                    } else {
                        bo_id.clone()
                    };
                    (bo_id, stride)
                } else {
                    (
                        jsast::num(field_offset as f64),
                        jsast::num(owner_stride.max(field_offset) as f64),
                    )
                };
                let sc_shifted = jsast::cond(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(jsast::UnOp::TypeOf, sc_id.clone()),
                        jsast::string("number"),
                    ),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, sc_id.clone(), off_expr.clone()),
                        jsast::num(0.0),
                    ),
                    jsast::object_of(vec![
                        (ptr::BUF, ptr::slot_buf(sc_id.clone())),
                        (
                            ptr::OFF,
                            jsast::binary(
                                BinOp::Add,
                                ptr::slot_off(sc_id.clone()),
                                off_expr.clone(),
                            ),
                        ),
                        (ptr::SCALE, jsast::member(sc_id, ptr::SCALE)),
                    ]),
                );
                // ZST nested DST payloads (e.g. `RcInner<ZstWrap<[u32; 0]>>`) omit the field
                // (`$v === undefined`); preserve a byte-scaled pointer into the parent allocation
                // so `Rc::from_raw(Rc::into_raw(rc))` can subtract `field_offset` back to `RcInner`.
                stmts.push(jsast::if_(
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(
                            BinOp::And,
                            jsast::binary(BinOp::StrictEq, v_id.clone(), jsast::undefined()),
                            is_js_obj(&r_id),
                        ),
                        is_js_obj(&s_id),
                    ),
                    vec![
                        jsast::const_(
                            "$sc",
                            shim_call(ShimHelper::Scale, vec![s_id.clone(), stride_expr.clone()]),
                        ),
                        jsast::ret(ptr::fat_dyn(sc_shifted, jsast::member(rp_id.clone(), META))),
                    ],
                ));
                // Non-ZST nested DST payloads (e.g. `RcInner<Wrap<[u32]>>`,
                // `RcInner<RefCell<dyn T>>`): register the parent field slot in `_boxes` so
                // `byte_sub(offset)` can recover the enclosing `RcInner`.
                stmts.push(jsast::if_(
                    jsast::binary(BinOp::And, is_js_obj(&v_id), is_js_obj(&r_id)),
                    vec![jsast::expr_stmt(shim_call(
                        ShimHelper::TrackField,
                        vec![r_id, jsast::string(key_name), off_expr, stride_expr, s_id],
                    ))],
                ));
            }
            stmts.push(jsast::ret(ptr::fat_dyn(v_id, jsast::member(rp_id, META))));
            jsast::call(
                jsast::arrow_block(vec!["$rp".to_owned()], stmts),
                vec![raw_ptr],
            )
        } else {
            let m_id = jsast::id("$m");
            jsast::call(
                jsast::arrow(
                    vec!["$r".to_owned(), "$m".to_owned()],
                    ptr::fat_dyn(read_inner_field, m_id),
                ),
                vec![record, tail],
            )
        };
        (
            JsPlace::Deref(inner_fat.clone()),
            DerefCarry::None,
            PlaceMeta::FatIdentity(inner_fat),
        )
    }

    fn tail_place_zst_slice_raw(
        raw_ptr: Expr,
        key_name: String,
        field_offset: u64,
        owner_stride: u64,
    ) -> Expr {
        let rp_id = jsast::id("$rp");
        if field_offset == 0 {
            return jsast::call(
                jsast::arrow(
                    vec!["$rp".to_owned()],
                    shim_call(
                        ShimHelper::SliceFromParts,
                        vec![
                            jsast::member(rp_id.clone(), PTR),
                            jsast::member(rp_id, META),
                            jsast::num(0),
                        ],
                    ),
                ),
                vec![raw_ptr],
            );
        }
        let off_num = jsast::num(field_offset as f64);
        let stride_num = jsast::num(owner_stride as f64);
        let p_id = jsast::id("$p");
        let is_slot = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::And,
                        is_js_obj(&p_id),
                        jsast::binary(
                            BinOp::StrictNe,
                            ptr::slot_buf(p_id.clone()),
                            jsast::undefined(),
                        ),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(jsast::UnOp::TypeOf, ptr::slot_off(p_id.clone())),
                        jsast::string("number"),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(p_id.clone(), ptr::PtrProp::FieldOwned.as_str()),
                    jsast::undefined(),
                ),
            ),
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(p_id.clone(), ptr::PtrProp::ByteOff.as_str()),
                jsast::undefined(),
            ),
        );
        let has_scale = jsast::binary(
            BinOp::StrictNe,
            jsast::member(p_id.clone(), ptr::SCALE),
            jsast::undefined(),
        );
        let base_byte_off = jsast::cond(
            has_scale.clone(),
            ptr::slot_off(p_id.clone()),
            jsast::binary(BinOp::Mul, ptr::slot_off(p_id.clone()), stride_num.clone()),
        );
        let scaled_slice = jsast::object_of(vec![
            (ptr::BUF, ptr::slot_buf(p_id.clone())),
            (
                ptr::OFF,
                jsast::binary(BinOp::Add, base_byte_off, off_num.clone()),
            ),
            (
                ptr::SCALE,
                jsast::cond(
                    has_scale,
                    jsast::member(p_id.clone(), ptr::SCALE),
                    stride_num,
                ),
            ),
            (ptr::LEN, jsast::member(rp_id.clone(), META)),
        ]);
        let rec_id = jsast::id("$rec");
        let is_field_slot = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictNe,
                ptr::slot_buf(p_id.clone()),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(p_id.clone(), ptr::PtrProp::FieldOwned.as_str()),
                    jsast::num(1.0),
                ),
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(p_id.clone(), ptr::PtrProp::ByteOff.as_str()),
                    jsast::undefined(),
                ),
            ),
        );
        let base_obj_expr = jsast::cond(is_js_obj(&rec_id), rec_id.clone(), p_id.clone());
        let obj_field_slot = jsast::object_of(vec![
            (ptr::BUF, base_obj_expr),
            (ptr::OFF, jsast::string(key_name)),
            (ptr::PtrProp::FieldOwned.as_str(), jsast::num(1.0)),
            (ptr::PtrProp::ByteOff.as_str(), off_num.clone()),
        ]);
        let shifted_zst_field_slot = jsast::object_of(vec![
            (ptr::BUF, ptr::slot_buf(p_id.clone())),
            (ptr::OFF, ptr::slot_off(p_id.clone())),
            (
                ptr::PtrProp::FieldOwned.as_str(),
                jsast::member(p_id.clone(), ptr::PtrProp::FieldOwned.as_str()),
            ),
            (
                ptr::PtrProp::ByteOff.as_str(),
                jsast::binary(
                    BinOp::Add,
                    jsast::member(p_id.clone(), ptr::PtrProp::ByteOff.as_str()),
                    off_num.clone(),
                ),
            ),
            (
                ptr::PtrProp::PrefixStride.as_str(),
                jsast::member(p_id.clone(), ptr::PtrProp::PrefixStride.as_str()),
            ),
        ]);
        let field_slot_slice = jsast::cond(
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictEq, rec_id, jsast::undefined()),
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(p_id.clone(), ptr::PtrProp::ByteOff.as_str()),
                    jsast::undefined(),
                ),
            ),
            shim_call(
                ShimHelper::SliceFromParts,
                vec![
                    shifted_zst_field_slot,
                    jsast::member(rp_id.clone(), META),
                    jsast::num(0),
                ],
            ),
            shim_call(
                ShimHelper::SliceFromParts,
                vec![
                    obj_field_slot,
                    jsast::member(rp_id.clone(), META),
                    jsast::num(0),
                ],
            ),
        );
        let is_num = jsast::binary(
            BinOp::StrictEq,
            jsast::unary(jsast::UnOp::TypeOf, p_id.clone()),
            jsast::string("number"),
        );
        let num_shifted = jsast::binary(
            BinOp::UShr,
            jsast::binary(BinOp::Add, p_id.clone(), off_num),
            jsast::num(0.0),
        );
        jsast::call(
            jsast::arrow_block(
                vec!["$rp".to_owned()],
                vec![
                    jsast::const_("$p", jsast::member(rp_id.clone(), PTR)),
                    jsast::if_(is_slot, vec![jsast::ret(scaled_slice)]),
                    jsast::if_(
                        is_js_obj(&p_id),
                        vec![
                            jsast::const_(
                                "$rec",
                                jsast::cond(
                                    is_field_slot,
                                    jsast::index(
                                        ptr::slot_buf(p_id.clone()),
                                        ptr::slot_off(p_id.clone()),
                                    ),
                                    p_id.clone(),
                                ),
                            ),
                            jsast::ret(field_slot_slice),
                        ],
                    ),
                    jsast::ret(shim_call(
                        ShimHelper::SliceFromParts,
                        vec![
                            jsast::cond(is_num, num_shifted, p_id),
                            jsast::member(rp_id, META),
                            jsast::num(0),
                        ],
                    )),
                ],
            ),
            vec![raw_ptr],
        )
    }

    fn tail_place_zst_slice(
        record: Expr,
        key_name: String,
        field_offset: u64,
        owner_stride: u64,
        tail: Expr,
        raw_tail: Option<Expr>,
    ) -> (JsPlace, DerefCarry, PlaceMeta) {
        let zst_slice = if let Some(raw_ptr) = raw_tail {
            Self::tail_place_zst_slice_raw(raw_ptr, key_name, field_offset, owner_stride)
        } else if field_offset > 0 {
            let off_num = jsast::num(field_offset as f64);
            let r_id = jsast::id("$r");
            let m_id = jsast::id("$m");
            let obj_field_slot = jsast::object_of(vec![
                (ptr::BUF, r_id.clone()),
                (ptr::OFF, jsast::string(key_name)),
                (ptr::PtrProp::FieldOwned.as_str(), jsast::num(1.0)),
                (ptr::PtrProp::ByteOff.as_str(), off_num.clone()),
            ]);
            let is_num = jsast::binary(
                BinOp::StrictEq,
                jsast::unary(jsast::UnOp::TypeOf, r_id.clone()),
                jsast::string("number"),
            );
            let num_shifted = jsast::binary(
                BinOp::UShr,
                jsast::binary(BinOp::Add, r_id.clone(), off_num),
                jsast::num(0.0),
            );
            jsast::call(
                jsast::arrow(
                    vec!["$r".to_owned(), "$m".to_owned()],
                    jsast::cond(
                        is_js_obj(&r_id),
                        shim_call(
                            ShimHelper::SliceFromParts,
                            vec![obj_field_slot, m_id.clone(), jsast::num(0)],
                        ),
                        shim_call(
                            ShimHelper::SliceFromParts,
                            vec![jsast::cond(is_num, num_shifted, r_id), m_id, jsast::num(0)],
                        ),
                    ),
                ),
                vec![record, tail],
            )
        } else {
            shim_call(
                ShimHelper::SliceFromParts,
                vec![record, tail, jsast::num(0)],
            )
        };
        (
            JsPlace::Deref(zst_slice),
            DerefCarry::None,
            PlaceMeta::Plain,
        )
    }

    /// The place a struct's unsized tail is (`place.rs::tail_place`), along with any `DerefCarry`
    /// and [`PlaceMeta`] the tail's JS representation needs (such as `PlaceMeta::Str(StrPlace::Fat)`
    /// for a live `str` byte-buffer tail, or propagating `DerefCarry::UnsizedTail` across
    /// arbitrarily nested custom DST structs).
    pub(super) fn tail_place(
        &mut self,
        proj: TailProj,
        carry: TailCarry,
    ) -> Res<(JsPlace, DerefCarry, PlaceMeta)> {
        let TailProj {
            owner_ty,
            record,
            key,
            tail_ty,
            field_offset,
        } = proj;
        let TailCarry {
            meta: tail,
            raw: raw_tail,
            has_more,
            track_addr,
        } = carry;
        let Some(tail) = tail else {
            return Err(decline(
                OpClass::Place,
                "the unsized tail of a struct projected out of a place that is not behind a { ptr, meta } pointer",
            ));
        };
        let tail_peeled = self.table.peeled(tail_ty);
        let tail_kind = value::kind(self.table, tail_peeled);
        if matches!(tail_kind, Some(TypeKind::Dynamic { .. })) {
            let val_repr = self.classify_dyn_tail_val_repr(tail_peeled);
            return Ok(self.tail_place_dynamic_with_repr(
                record,
                key,
                field_offset,
                tail,
                raw_tail,
                track_addr,
                val_repr,
            ));
        }
        // Nested custom DST struct (e.g. `RcInner<RefCell<[isize]>>`, `Outer<Inner<dyn Trait>>`,
        // `P<P<[u8]>>`): peel one struct layer while carrying `{ ptr, meta }` forward to deeper
        // projections or returning the inner `{ $p, $m }` fat pointer at the end of the path.
        if self.table.unsized_tail(tail_peeled).is_some() {
            let owner_peeled = self.table.peeled(owner_ty);
            let owner_align = self
                .table
                .get(owner_peeled)
                .and_then(|d| d.layout.align())
                .unwrap_or(1);
            let owner_stride = field_offset.next_multiple_of(owner_align);
            let dyn_tail_static_align =
                crate::analysis::heap::leaf_unsized_tail_ty(self.table, tail_peeled)
                    .filter(|&leaf| {
                        matches!(
                            value::kind(self.table, leaf),
                            Some(TypeKind::Dynamic { .. })
                        )
                    })
                    .map(|_| {
                        self.table
                            .get(tail_peeled)
                            .and_then(|d| d.layout.align())
                            .unwrap_or(1)
                    });
            return Ok(self.tail_place_nested_dst(
                record,
                key,
                NestedDstLayout {
                    field_offset,
                    owner_stride,
                    dyn_tail_static_align,
                },
                tail,
                raw_tail,
                has_more,
            ));
        }
        // A slice tail of ZST elements (e.g. `struct Fat<T: ?Sized> { ptr: T }` with `T = [Bar]`)
        // carries no element storage; a sized `Fat<[Bar; N]>` may itself be a ZST (`undefined` or
        // a dangling address), so build the fat slice directly without indexing `record[key]`.
        if let Some(TypeKind::Slice(element)) = tail_kind {
            if self.table.is_zst(*element) {
                let key_name = value::key_name(self.interns, key).expect("tail field key");
                let owner_peeled = self.table.peeled(owner_ty);
                let owner_align = self
                    .table
                    .get(owner_peeled)
                    .and_then(|d| d.layout.align())
                    .unwrap_or(1);
                let owner_stride = field_offset.next_multiple_of(owner_align);
                return Ok(Self::tail_place_zst_slice(
                    record,
                    key_name,
                    field_offset,
                    owner_stride,
                    tail,
                    raw_tail,
                ));
            }
        }
        let is_str_tail = matches!(tail_kind, Some(TypeKind::Str));
        let tail_elem_size = match tail_kind {
            Some(TypeKind::Str) => 1u64,
            Some(TypeKind::Slice(elem)) => value::size_of(self.table, *elem).unwrap_or(0),
            _ => {
                return Ok((
                    JsPlace::Value(self.zombie(format!(
                        "a struct with a `{}` tail is not supported by mires; only a slice, \
                         `str`, or `dyn` tail is supported",
                        self.type_display(tail_ty),
                    ))),
                    DerefCarry::None,
                    PlaceMeta::Plain,
                ));
            }
        };
        let tail_meta = if is_str_tail {
            PlaceMeta::Str(StrPlace::Fat {
                mutable: true,
                identity: None,
            })
        } else {
            PlaceMeta::Plain
        };
        let key_name = value::key_name(self.interns, key).expect("tail field key");
        let key_str = jsast::string(key_name);
        let bo_num = jsast::num(field_offset as f64);
        let heap = self.heap();
        let owner_peeled = self.table.peeled(owner_ty);
        if heap.is_unregistered_typed_heap()
            && !heap.raw_alloc_reachable()
            && !heap.is_rc_retyped(owner_peeled)
            && !heap.is_rc_retyped(tail_peeled)
        {
            let owner_align = self
                .table
                .get(owner_peeled)
                .and_then(|d| d.layout.align())
                .unwrap_or(1);
            let owner_stride = field_offset.next_multiple_of(owner_align).max(1);
            let slice = self.tail_place_inline_slice(
                record,
                key,
                key_str,
                (field_offset, owner_stride, tail_elem_size),
                tail,
                raw_tail,
            );
            return Ok((JsPlace::Deref(slice), DerefCarry::None, tail_meta));
        }
        if let Some(raw_ptr) = raw_tail {
            let mut args = vec![raw_ptr, key_str];
            if tail_elem_size > 0 {
                args.push(bo_num);
                args.push(jsast::num(tail_elem_size as f64));
            } else if field_offset > 0 {
                args.push(bo_num);
            }
            return Ok((
                JsPlace::Deref(shim_call(ShimHelper::TailSliceRaw, args)),
                DerefCarry::None,
                tail_meta,
            ));
        }
        let mut args = vec![record, key_str, tail];
        if tail_elem_size > 0 {
            args.push(bo_num);
            args.push(jsast::num(tail_elem_size as f64));
        } else if field_offset > 0 {
            args.push(bo_num);
        }
        Ok((
            JsPlace::Deref(shim_call(ShimHelper::TailSlice, args)),
            DerefCarry::None,
            tail_meta,
        ))
    }

    fn tail_place_inline_slice(
        &self,
        record: Expr,
        key: FieldKey,
        key_str: Expr,
        owner_layout: (u64, u64, u64),
        tail: Expr,
        raw_tail: Option<Expr>,
    ) -> Expr {
        let (field_offset, owner_stride, elem_size) = owner_layout;
        let bo_num = jsast::num(field_offset as f64);
        let track_tail_field = self.heap().any_boxed();
        let r_id = jsast::id("$r");
        let t_id = jsast::id("$t");
        let is_scaled_slot = jsast::binary(
            BinOp::And,
            is_js_obj(&r_id),
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictNe,
                    ptr::slot_buf(r_id.clone()),
                    jsast::undefined(),
                ),
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(r_id.clone(), ptr::SCALE),
                    jsast::undefined(),
                ),
            ),
        );
        let shifted_scaled = if field_offset > 0 {
            jsast::object_of(vec![
                (ptr::BUF, ptr::slot_buf(r_id.clone())),
                (
                    ptr::OFF,
                    jsast::binary(BinOp::Add, ptr::slot_off(r_id.clone()), bo_num.clone()),
                ),
                (ptr::SCALE, jsast::member(r_id.clone(), ptr::SCALE)),
            ])
        } else {
            r_id.clone()
        };
        let read_tail_buf = jsast::cond(
            is_js_obj(&r_id),
            value::field_expr(self.interns, r_id.clone(), key),
            r_id.clone(),
        );
        let build_stmts = |len_expr: Expr, parent_slot: Option<Expr>| -> Vec<Stmt> {
            let obj_field_slot = jsast::object_of(vec![
                (ptr::BUF, r_id.clone()),
                (ptr::OFF, key_str.clone()),
                (ptr::PtrProp::FieldOwned.as_str(), jsast::num(1.0)),
                (ptr::PtrProp::ByteOff.as_str(), bo_num.clone()),
            ]);
            let is_num = jsast::binary(
                BinOp::StrictEq,
                jsast::unary(jsast::UnOp::TypeOf, r_id.clone()),
                jsast::string("number"),
            );
            let non_obj_ptr = if field_offset > 0 {
                jsast::cond(
                    is_num,
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, r_id.clone(), bo_num.clone()),
                        jsast::num(0.0),
                    ),
                    r_id.clone(),
                )
            } else {
                r_id.clone()
            };
            let fallback = jsast::cond(
                is_js_obj(&r_id),
                shim_call(
                    ShimHelper::SliceFromParts,
                    vec![obj_field_slot, len_expr.clone()],
                ),
                shim_call(
                    ShimHelper::SliceFromParts,
                    vec![non_obj_ptr, len_expr.clone()],
                ),
            );
            let mut out = vec![jsast::if_(
                is_scaled_slot.clone(),
                vec![jsast::ret(shim_call(
                    ShimHelper::SliceFromParts,
                    vec![shifted_scaled.clone(), len_expr.clone()],
                ))],
            )];
            let has_tail = jsast::binary(
                BinOp::And,
                is_js_obj(&r_id),
                jsast::binary(BinOp::StrictNe, t_id.clone(), jsast::undefined()),
            );
            if track_tail_field {
                let tail_bytes = match elem_size {
                    0 => jsast::num(0.0),
                    1 => len_expr.clone(),
                    es => jsast::binary(BinOp::Mul, len_expr.clone(), jsast::num(es as f64)),
                };
                let parent_size = if field_offset == 0 {
                    tail_bytes
                } else if elem_size == 0 {
                    bo_num.clone()
                } else {
                    jsast::binary(BinOp::Add, bo_num.clone(), tail_bytes)
                };
                let mut track_args =
                    vec![r_id.clone(), key_str.clone(), bo_num.clone(), parent_size];
                if let Some(ps) = parent_slot.clone() {
                    track_args.push(ps);
                }
                out.push(jsast::if_(
                    has_tail,
                    vec![
                        jsast::if_(
                            is_js_obj(&t_id),
                            vec![jsast::expr_stmt(shim_call(
                                ShimHelper::TrackField,
                                track_args,
                            ))],
                        ),
                        jsast::ret(ptr::fat_slice(
                            t_id.clone(),
                            jsast::num(0),
                            len_expr.clone(),
                        )),
                    ],
                ));
            } else {
                out.push(jsast::if_(
                    has_tail,
                    vec![jsast::ret(ptr::fat_slice(
                        t_id.clone(),
                        jsast::num(0),
                        len_expr.clone(),
                    ))],
                ));
            }
            // Empty-array unsizing (e.g. `Rc<[T; 0]> -> Rc<[T]>` / `Arc<[T; 0]> -> Arc<[T]>`):
            // the ZST `[T; 0]` tail field is omitted (`$t === undefined`) and unregistered typed
            // heap records have no `_boxes` entry, so preserve pointer identity by scaling the
            // parent slot `$s` by `owner_stride` and shifting by `field_offset` (matching
            // `runtime/shim/08_heap.js::tail_slice_raw` and sized `Rc::as_ptr` / `Arc::as_ptr`).
            if let Some(ps) = parent_slot {
                let sc_id = jsast::id("$sc");
                let stride_num = jsast::num(owner_stride.max(field_offset).max(1) as f64);
                let num_buf = if field_offset > 0 {
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, sc_id.clone(), bo_num.clone()),
                        jsast::num(0.0),
                    )
                } else {
                    sc_id.clone()
                };
                let slot_off = if field_offset > 0 {
                    jsast::binary(BinOp::Add, ptr::slot_off(sc_id.clone()), bo_num.clone())
                } else {
                    ptr::slot_off(sc_id.clone())
                };
                let scaled_empty_slice = jsast::cond(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(jsast::UnOp::TypeOf, sc_id.clone()),
                        jsast::string("number"),
                    ),
                    ptr::fat_slice(num_buf, jsast::num(0.0), len_expr.clone()),
                    jsast::object_of(vec![
                        (ptr::BUF, ptr::slot_buf(sc_id.clone())),
                        (ptr::OFF, slot_off),
                        (ptr::SCALE, jsast::member(sc_id, ptr::SCALE)),
                        (ptr::LEN, len_expr),
                    ]),
                );
                out.push(jsast::if_(
                    jsast::binary(BinOp::And, is_js_obj(&r_id), is_js_obj(&ps)),
                    vec![
                        jsast::const_("$sc", shim_call(ShimHelper::Scale, vec![ps, stride_num])),
                        jsast::ret(scaled_empty_slice),
                    ],
                ));
            }
            out.push(jsast::ret(fallback));
            out
        };
        if let Some(raw_ptr) = raw_tail {
            let rp_id = jsast::id("$rp");
            let s_id = jsast::id("$s");
            let rec = jsast::cond(
                jsast::binary(
                    BinOp::And,
                    is_js_obj(&s_id),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(s_id.clone(), ptr::SCALE),
                        jsast::undefined(),
                    ),
                ),
                jsast::index(ptr::slot_buf(s_id.clone()), ptr::slot_off(s_id.clone())),
                s_id.clone(),
            );
            let mut stmts = vec![
                jsast::const_("$s", jsast::member(rp_id.clone(), PTR)),
                jsast::const_("$r", rec),
                jsast::const_("$t", read_tail_buf),
            ];
            stmts.extend(build_stmts(jsast::member(rp_id, META), Some(s_id)));
            return jsast::call(
                jsast::arrow_block(vec!["$rp".to_owned()], stmts),
                vec![raw_ptr],
            );
        }
        let m_id = jsast::id("$m");
        let mut stmts = vec![jsast::const_("$t", read_tail_buf)];
        stmts.extend(build_stmts(m_id, None));
        jsast::call(
            jsast::arrow_block(vec!["$r".to_owned(), "$m".to_owned()], stmts),
            vec![record, tail],
        )
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use mires_jir_ssa::repr::{Func, RBlock, RTerm};
    use mires_jsast::jsast;
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, PointerForm, StructMeta, TypeDescriptor, TypeId, TypeKind,
    };
    use mires_object::jir::Interns;

    use crate::analysis::heap::HeapPlan;
    use crate::item::JsName;
    use crate::jir::summary::ItemSummary;
    use crate::lower::js::place::tail::{TailCarry, TailProj};
    use crate::lower::js::unsize::VtableIndex;
    use crate::lower::js::JsCx;

    #[test]
    fn tail_place_dynamic_untracked_classifies_vtable_implementors_and_fails_closed() {
        let mut interns = Interns::default();
        let s_value = interns.intern_str("value");
        let s_rc_inner = interns.intern_str("RcInner");
        let s_clos_struct = interns.intern_str("ClosStruct");

        let principal = DefinitionId {
            crate_id: 9,
            local_hash: 777,
        };
        let t_unit = TypeId(0);
        let t_dyn = TypeId(1);
        let t_rc_inner = TypeId(2);
        let t_clos = TypeId(3);
        let t_struct = TypeId(4);
        let t_ref_struct = TypeId(5);

        let nz8 = std::num::NonZeroU64::new(8).unwrap();
        let indirect_js = |id: TypeId| {
            let mut f = JsFacts::plain(id);
            f.is_indirect = true;
            f
        };
        interns.intern_type(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        interns.intern_type(TypeDescriptor {
            id: t_dyn,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    principal,
                )),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, nz8),
            js: JsFacts::plain(t_dyn),
        });
        interns.intern_type(TypeDescriptor {
            id: t_rc_inner,
            name: Some(s_rc_inner),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 778,
                },
                args: vec![t_dyn],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc_inner,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_value),
                        ty: t_dyn,
                        offset: 16,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::unsized_layout(16, nz8),
            js: indirect_js(t_rc_inner),
        });
        interns.intern_type(TypeDescriptor {
            id: t_clos,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 779,
                },
                upvars: vec![t_struct],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, nz8),
            js: indirect_js(t_clos),
        });
        interns.intern_type(TypeDescriptor {
            id: t_struct,
            name: Some(s_clos_struct),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 780,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_clos_struct,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz8),
            js: indirect_js(t_struct),
        });
        let mut ref_js = JsFacts::plain(t_ref_struct);
        ref_js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(TypeDescriptor {
            id: t_ref_struct,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_struct,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz8),
            js: ref_js,
        });

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 781,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
            values: IndexVec::new(),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
        };
        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from("tail_dyn_test"), None);
        let heap = HeapPlan::default();

        let lower_with_vtables = |vtables: &VtableIndex| -> String {
            let plans = crate::lower::WholeProgramPlans {
                heap: &heap,
                vtables,
                ..crate::lower::WholeProgramPlans::default()
            };
            let mut cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            let (place, _, _) = cx
                .tail_place(
                    TailProj {
                        owner_ty: t_rc_inner,
                        record: jsast::id("rec"),
                        key: FieldKey::Name(s_value),
                        tail_ty: t_dyn,
                        field_offset: 16,
                    },
                    TailCarry {
                        meta: Some(jsast::id("meta")),
                        raw: Some(jsast::id("rp")),
                        has_more: false,
                        track_addr: false,
                    },
                )
                .expect("tail_place");
            jsast::expr_to_string(&cx.read_place(&place))
        };

        // 1. Positive (`AlwaysIndirectObject`): all live implementors are indirect non-ZST objects
        //    (`Closure` + `Struct`) -> emits `r.value` directly with ZERO inner ternary or `$b`/`$p` checks!
        let mut vt_indirect: VtableIndex = BTreeMap::new();
        vt_indirect.insert(
            (
                t_clos,
                Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    principal,
                )),
            ),
            "vt_clos".to_owned(),
        );
        vt_indirect.insert(
            (
                t_struct,
                Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    principal,
                )),
            ),
            "vt_struct".to_owned(),
        );
        let js_indirect = lower_with_vtables(&vt_indirect);
        assert!(
            js_indirect.contains(".value")
                && !js_indirect.contains("$o: \"value\"")
                && !js_indirect.contains("$p !== undefined"),
            "AlwaysIndirectObject must project r.value directly without direct-slot wrapping:\n{js_indirect}"
        );

        // 2. Positive (`NonSlotOrPrimitive`): mixed `Closure` + ZST `()` -> keeps `null`/`object`
        //    check but elides `.$b`/`$o`/`$p`/`$m` prototype-chain checks!
        let mut vt_mixed = vt_indirect.clone();
        vt_mixed.insert(
            (
                t_unit,
                Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    principal,
                )),
            ),
            "vt_unit".to_owned(),
        );
        let js_mixed = lower_with_vtables(&vt_mixed);
        assert!(
            js_mixed.contains("$o: \"value\"")
                && !js_mixed.contains(".$b !== undefined")
                && !js_mixed.contains(".$p !== undefined"),
            "NonSlotOrPrimitive must keep null/typeof check while eliding $b/$p checks:\n{js_mixed}"
        );

        // 3. Negative fail-closed (`Unknown` — empty vtable index): keeps full 6-branch check!
        let vt_empty: VtableIndex = BTreeMap::new();
        let js_empty = lower_with_vtables(&vt_empty);
        assert!(
            js_empty.contains(".$b !== undefined") && js_empty.contains(".$p !== undefined"),
            "empty vtable index must fail closed to full 6-branch check:\n{js_empty}"
        );

        // 4. Negative fail-closed (`Unknown` — `&Struct` pointer implementor): keeps full 6-branch check!
        let mut vt_ptr = vt_indirect;
        vt_ptr.insert(
            (
                t_ref_struct,
                Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    principal,
                )),
            ),
            "vt_ref".to_owned(),
        );
        let js_ptr = lower_with_vtables(&vt_ptr);
        assert!(
            js_ptr.contains(".$b !== undefined") && js_ptr.contains(".$p !== undefined"),
            "pointer implementor must fail closed to full 6-branch check:\n{js_ptr}"
        );
        let _ = OriginId(0);
    }

    #[test]
    fn tail_place_inline_slice_empty_array_preserves_unregistered_rc_addr_identity() {
        let mut interns = Interns::default();
        let s_data = interns.intern_str("data");
        let s_rc_inner = interns.intern_str("RcInner");
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let t_unit = TypeId(0);
        let t_u32 = TypeId(1);
        let t_slice_u32 = TypeId(2);
        let t_rc_inner = TypeId(3);

        interns.intern_type(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        interns.intern_type(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_u32),
        });
        interns.intern_type(TypeDescriptor {
            id: t_slice_u32,
            name: None,
            kind: TypeKind::Slice(t_u32),
            layout: LayoutFacts::unsized_layout(0, nz4),
            js: JsFacts::plain(t_slice_u32),
        });
        let mut rc_js = JsFacts::plain(t_rc_inner);
        rc_js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id: t_rc_inner,
            name: Some(s_rc_inner),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 801,
                },
                args: vec![t_slice_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc_inner,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_data),
                        ty: t_slice_u32,
                        offset: 8,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::unsized_layout(8, nz4),
            js: rc_js,
        });

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 802,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
            values: IndexVec::new(),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
        };
        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from("tail_empty_slice"), None);
        let heap = HeapPlan::default()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None)
            .with_rc_retype_reachable(false);
        let plans = crate::lower::WholeProgramPlans {
            heap: &heap,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let (place, _, _) = cx
            .tail_place(
                TailProj {
                    owner_ty: t_rc_inner,
                    record: jsast::id("rec"),
                    key: FieldKey::Name(s_data),
                    tail_ty: t_slice_u32,
                    field_offset: 8,
                },
                TailCarry {
                    meta: Some(jsast::id("meta")),
                    raw: Some(jsast::id("rp")),
                    has_more: false,
                    track_addr: true,
                },
            )
            .expect("tail_place");
        let js = jsast::expr_to_string(&cx.read_place(&place));
        assert!(
            js.contains("__rt.scale($s, 8)"),
            "unregistered empty-array tail must scale parent slot by owner stride:\n{js}"
        );

        let script = format!(
            "{shim}\n\
             const project = (rp) => {js};\n\
             const rec = {{ strong: 1, weak: 1, data: undefined }};\n\
             const slot = {{ $b: [rec], $o: 0 }};\n\
             const sizedPtr = __rt.offset(__rt.scale(slot, 8), 8, 1);\n\
             const unsizedSlice = project({{ $p: slot, $m: 0 }});\n\
             const a1 = __rt.addr(sizedPtr, 4);\n\
             const a2 = __rt.addr(unsizedSlice, 4);\n\
             if (a1 !== a2) throw new Error('addr mismatch: ' + a1 + ' vs ' + a2);\n\
             if (unsizedSlice.$l !== 0) throw new Error('bad len: ' + unsizedSlice.$l);\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn tail_place_nested_dst_dyn_tail_computes_aligned_runtime_offset() {
        let mut interns = Interns::default();
        let s_value = interns.intern_str("value");
        let s_inner = interns.intern_str("inner");
        let s_refcell = interns.intern_str("RefCell");
        let s_rc_inner = interns.intern_str("RcInner");
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let principal = DefinitionId {
            crate_id: 9,
            local_hash: 810,
        };
        let t_unit = TypeId(0);
        let t_dyn = TypeId(1);
        let t_refcell = TypeId(2);
        let t_rc_inner = TypeId(3);
        let indirect_js = |id: TypeId| {
            let mut f = JsFacts::plain(id);
            f.is_indirect = true;
            f
        };

        interns.intern_type(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        interns.intern_type(TypeDescriptor {
            id: t_dyn,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    principal,
                )),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, nz4),
            js: JsFacts::plain(t_dyn),
        });
        let mut refcell_js = indirect_js(t_refcell);
        refcell_js.shape = JsShape::UnsizedTail(mires_object::jir::types::TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: t_dyn,
        });
        interns.intern_type(TypeDescriptor {
            id: t_refcell,
            name: Some(s_refcell),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 811,
                },
                args: vec![t_dyn],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_refcell,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_inner),
                        ty: t_dyn,
                        offset: 4,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::unsized_layout(4, nz4),
            js: refcell_js,
        });
        let mut rc_inner_js = indirect_js(t_rc_inner);
        rc_inner_js.shape = JsShape::UnsizedTail(mires_object::jir::types::TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: t_refcell,
        });
        interns.intern_type(TypeDescriptor {
            id: t_rc_inner,
            name: Some(s_rc_inner),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 812,
                },
                args: vec![t_refcell],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc_inner,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_value),
                        ty: t_refcell,
                        offset: 8,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::unsized_layout(8, nz4),
            js: rc_inner_js,
        });

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 813,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
            values: IndexVec::new(),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
        };
        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from("tail_nested_dyn"), None);
        let heap = HeapPlan::default();
        let plans = crate::lower::WholeProgramPlans {
            heap: &heap,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let (place, _, _) = cx
            .tail_place(
                TailProj {
                    owner_ty: t_rc_inner,
                    record: jsast::id("rec"),
                    key: FieldKey::Name(s_value),
                    tail_ty: t_refcell,
                    field_offset: 8,
                },
                TailCarry {
                    meta: Some(jsast::id("meta")),
                    raw: Some(jsast::id("rp")),
                    has_more: false,
                    track_addr: true,
                },
            )
            .expect("tail_place");
        let js = jsast::expr_to_string(&cx.read_place(&place));
        assert!(
            js.contains("Math.max(4, $m && $m[2] || 1)")
                && js.contains("__rt._track_field($r, \"value\", $bo"),
            "nested dyn DST tail must align field offset to max(static_align, vtable_align):\n{js}"
        );
    }
}
