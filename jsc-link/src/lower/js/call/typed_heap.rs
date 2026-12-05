//! Phase 3 Tier A typed-heap `Global` allocation/deallocation hooks
//! (`StandardOperation::is_typed_heap`).

use mires_jir_ssa::repr::{Op, OpKind, ValueId};
use mires_jsast::jsast::{self, Expr};
use mires_jsast::ptr;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::semantic::{CastKind, StandardOperation};
use rcgjs_object::jir::types::{
    NominalForm, PointerForm, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};

use crate::analysis::heap::HeapPlan;

use super::super::ast_util::{TA_CTORS, TA_SUFFIXES};
use super::super::ptr::sequenced;
use super::super::{soa, value, JsCx, Res};
use super::Lowered;

impl JsCx<'_> {
    fn box_clone_arg(&self, pointee: TypeId) -> Option<Expr> {
        if self.table.needs_clone(pointee) {
            Some(jsast::arrow(
                vec!["$v".to_owned()],
                value::clone_expr_with(
                    self.table,
                    self.interns,
                    pointee,
                    jsast::id("$v"),
                    self.nested_clone,
                ),
            ))
        } else if self.table.is_indirect(pointee) {
            Some(Expr::Bool(true))
        } else {
            None
        }
    }

    /// Unwraps redundant inlined pointer-to-pointer casts (such as `*mut T as *mut u8`, which
    /// otherwise emit `__rt.scale` / `__rt.scale_scalar`) right before `dealloc` /
    /// `t_dealloc_maybe`.
    ///
    /// Steps only through inlined ops (`self.is_inline(v)`) so register-coalesced locals are
    /// never read past their live range and no expression is evaluated twice, and only when both
    /// source and target pointers use thin/slice slot representation (`Slot | FatSlice`) so fat
    /// `{ $p, $m }` pointers and bare indirect objects are preserved faithfully.
    pub(super) fn unwrap_dealloc_ptr(&self, mut v: ValueId) -> ValueId {
        for _ in 0..8 {
            if !self.is_inline(v) {
                break;
            }
            let Some(def) = self.def_of(v) else {
                break;
            };
            match &def.kind {
                OpKind::Move(inner) | OpKind::Copy(inner) => v = *inner,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    from,
                    to,
                    v: operand,
                } => {
                    let from_form = self
                        .table
                        .get(self.table.peeled(*from))
                        .and_then(|d| d.js.pointer_form);
                    let to_form = self
                        .table
                        .get(self.table.peeled(*to))
                        .and_then(|d| d.js.pointer_form);
                    if matches!(from_form, Some(PointerForm::Slot | PointerForm::FatSlice))
                        && matches!(to_form, Some(PointerForm::Slot | PointerForm::FatSlice))
                    {
                        v = *operand;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        v
    }

    /// Lowers the five Phase 3 Tier A typed-heap `Global` hooks (`StandardOperation::is_typed_heap`)
    /// directly at call sites when `self.heap().typed_heap_enabled` holds.
    pub(super) fn lower_typed_heap_call(
        &mut self,
        op: &Op,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let table = self.table;
        let heap = self.heap();

        let result_pointee = || -> Option<TypeId> {
            let res = op.result?;
            let ty = self.ty_of(res).ok()?;
            value::pointee_of(table, ty)
        };

        match operation {
            StandardOperation::BoxNew => {
                let [val] = args else {
                    return Ok(None);
                };
                let Some(elem) = result_pointee() else {
                    return Ok(None);
                };
                let peeled = table.peeled(elem);
                let tracked =
                    heap.needs_box_tracking(table, elem) && value::is_slot_pointee(table, peeled);
                if heap.non_rc_raw_alloc_reachable {
                    let Some(size) = table.get(peeled).and_then(|d| d.layout.size) else {
                        return Ok(None);
                    };
                    let expr = self.expr_of(*val)?;
                    if size == 0 || table.is_zst(peeled) {
                        return Ok(Some(Lowered::value(ptr::slot(
                            jsast::array(vec![expr]),
                            jsast::num(0),
                        ))));
                    }
                    let ind1 = size == 1 && table.is_indirect(peeled);
                    let cl = self.box_clone_arg(elem);
                    let slot = if tracked && table.is_indirect(peeled) {
                        let mut call_args = vec![expr, jsast::num(size as f64)];
                        if let Some(cl_expr) = cl {
                            call_args.push(if ind1 {
                                Expr::Bool(true)
                            } else {
                                jsast::undefined()
                            });
                            call_args.push(cl_expr);
                        } else if ind1 {
                            call_args.push(Expr::Bool(true));
                        }
                        jsast::rt_call("t_box_new_blk_tracked", call_args)
                    } else {
                        let mut call_args = vec![expr, jsast::num(size as f64)];
                        let sk = box_scalar_kind(table, peeled);
                        if let Some(cl_expr) = cl {
                            call_args.push(sk.map_or_else(jsast::undefined, jsast::string));
                            call_args.push(if ind1 {
                                Expr::Bool(true)
                            } else {
                                jsast::undefined()
                            });
                            call_args.push(cl_expr);
                        } else if ind1 {
                            call_args.push(sk.map_or_else(jsast::undefined, jsast::string));
                            call_args.push(Expr::Bool(true));
                        } else if let Some(sk) = sk {
                            call_args.push(jsast::string(sk));
                        }
                        jsast::rt_call("t_box_new_blk", call_args)
                    };
                    return Ok(Some(Lowered::value(slot)));
                }
                let expr = self.expr_of(*val)?;
                let slot = if tracked && table.is_indirect(peeled) {
                    jsast::rt_call("t_box_new_tracked", vec![expr])
                } else {
                    ptr::slot(jsast::array(vec![expr]), jsast::num(0))
                };
                Ok(Some(Lowered::value(slot)))
            }
            StandardOperation::TypedAlloc => {
                let Some(elem) = result_pointee() else {
                    return Ok(None);
                };
                self.lower_typed_alloc(elem, args)
            }
            StandardOperation::TypedRealloc => {
                let Some(elem) = result_pointee() else {
                    return Ok(None);
                };
                self.lower_typed_realloc(elem, args)
            }
            StandardOperation::TypedDealloc => {
                let Some(&ptr_v) = args.first() else {
                    return Ok(None);
                };
                if !heap.non_rc_raw_alloc_reachable {
                    return Ok(Some(Lowered::Done(Vec::new())));
                }
                let p = self.expr_of(self.unwrap_dealloc_ptr(ptr_v))?;
                Ok(Some(Lowered::Done(vec![jsast::expr_stmt(jsast::rt_call(
                    "t_dealloc_maybe",
                    vec![p],
                ))])))
            }
            StandardOperation::TypedDeallocRaw => {
                let Some(&ptr_v) = args.first() else {
                    return Ok(None);
                };
                if !heap.raw_alloc_reachable {
                    return Ok(Some(Lowered::Done(Vec::new())));
                }
                let p = self.expr_of(self.unwrap_dealloc_ptr(ptr_v))?;
                Ok(Some(Lowered::Done(vec![jsast::expr_stmt(jsast::rt_call(
                    "t_dealloc_maybe",
                    vec![p],
                ))])))
            }
            StandardOperation::RcAllocSlice | StandardOperation::ArcAllocSlice => {
                let Some(rc_inner_ty) = result_pointee() else {
                    return Ok(None);
                };
                self.lower_rc_alloc_slice(rc_inner_ty, args)
            }
            _ => Ok(None),
        }
    }

    fn lower_typed_alloc(&mut self, elem: TypeId, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [cap_v, zeroed_v] = args else {
            return Ok(None);
        };
        let table = self.table;
        let heap = self.heap();
        let peeled = table.peeled(elem);
        if let Some((k, _)) =
            crate::analysis::heap::peeled_typed_array_kind(table, self.interns, elem)
        {
            if self.const_scalar_u128(*zeroed_v) == Some(0)
                || crate::analysis::heap::ta_zero_is_numeric_zero(table, self.interns, elem)
            {
                let cap = self.expr_of(*cap_v)?;
                if heap.non_rc_raw_alloc_reachable {
                    let mut call_args = vec![cap, jsast::num(f64::from(k))];
                    if k >= 2 {
                        call_args.push(jsast::string(TA_SUFFIXES[k as usize]));
                    }
                    return Ok(Some(Lowered::value(jsast::rt_call(
                        "t_alloc_ta_blk",
                        call_args,
                    ))));
                }
                let buf = jsast::new(jsast::id(TA_CTORS[k as usize]), vec![cap]);
                return Ok(Some(Lowered::value(ptr::slot(buf, jsast::num(0)))));
            }
        }
        let tracked = heap.needs_box_tracking(table, elem) && value::is_slot_pointee(table, peeled);
        let needs_shell = table.is_indirect(peeled)
            || matches!(value::kind(table, peeled), Some(TypeKind::Array { .. }));
        if heap.non_rc_raw_alloc_reachable {
            if self.const_scalar_u128(*zeroed_v) != Some(0) {
                return Ok(None);
            }
            let Some(desc) = table.get(peeled) else {
                return Ok(None);
            };
            let (Some(size), Some(align)) = (desc.layout.size, desc.layout.align) else {
                return Ok(None);
            };
            if size == 0 || align == 0 || desc.layout.zst {
                return Ok(None);
            }
            let ind1 = size == 1 && table.is_indirect(peeled);
            let cl = self.box_clone_arg(elem);
            if !needs_shell || self.const_scalar_u128(*cap_v).is_some_and(|n| n != 1) {
                let cap = self.expr_of(*cap_v)?;
                let mut call_args = vec![cap, jsast::num(size as f64), jsast::num(align as f64)];
                let sk = box_scalar_kind(table, peeled);
                if let Some(cl_expr) = cl {
                    call_args.push(sk.map_or_else(jsast::undefined, jsast::string));
                    call_args.push(if ind1 {
                        Expr::Bool(true)
                    } else {
                        jsast::undefined()
                    });
                    call_args.push(cl_expr);
                } else if ind1 {
                    call_args.push(sk.map_or_else(jsast::undefined, jsast::string));
                    call_args.push(Expr::Bool(true));
                } else if let Some(sk) = sk {
                    call_args.push(jsast::string(sk));
                }
                return Ok(Some(Lowered::value(jsast::rt_call(
                    "t_alloc_arr_blk",
                    call_args,
                ))));
            }
            if self.const_scalar_u128(*cap_v) == Some(1) {
                let shell_expr = uninit_shell(table, self.interns, elem, 0, heap, self.soa);
                if let Some(shell) = shell_expr {
                    let slot = if tracked {
                        let mut call_args = vec![shell, jsast::num(size as f64)];
                        if let Some(cl_expr) = cl {
                            call_args.push(if ind1 {
                                Expr::Bool(true)
                            } else {
                                jsast::undefined()
                            });
                            call_args.push(cl_expr);
                        } else if ind1 {
                            call_args.push(Expr::Bool(true));
                        }
                        jsast::rt_call("t_box_new_blk_tracked", call_args)
                    } else {
                        let mut call_args = vec![shell, jsast::num(size as f64)];
                        if let Some(cl_expr) = cl {
                            call_args.push(jsast::undefined());
                            call_args.push(if ind1 {
                                Expr::Bool(true)
                            } else {
                                jsast::undefined()
                            });
                            call_args.push(cl_expr);
                        } else if ind1 {
                            call_args.push(jsast::undefined());
                            call_args.push(Expr::Bool(true));
                        }
                        jsast::rt_call("t_box_new_blk", call_args)
                    };
                    return Ok(Some(Lowered::value(slot)));
                }
                let mut call_args = vec![
                    jsast::num(1),
                    jsast::num(size as f64),
                    jsast::num(align as f64),
                ];
                if let Some(cl_expr) = cl {
                    call_args.push(jsast::undefined());
                    call_args.push(if ind1 {
                        Expr::Bool(true)
                    } else {
                        jsast::undefined()
                    });
                    call_args.push(cl_expr);
                } else if ind1 {
                    call_args.push(jsast::undefined());
                    call_args.push(Expr::Bool(true));
                }
                return Ok(Some(Lowered::value(jsast::rt_call(
                    "t_alloc_arr_blk",
                    call_args,
                ))));
            }
            return Ok(None);
        }
        let cap = self.expr_of(*cap_v)?;
        if self.const_scalar_u128(*zeroed_v) == Some(0) {
            if !needs_shell || self.const_scalar_u128(*cap_v).is_some_and(|n| n != 1) {
                let buf = jsast::new(jsast::id("Array"), vec![cap]);
                return Ok(Some(Lowered::value(ptr::slot(buf, jsast::num(0)))));
            }
            let shell_expr = uninit_shell(table, self.interns, elem, 0, heap, self.soa);
            if self.const_scalar_u128(*cap_v) == Some(1) {
                if let Some(shell) = shell_expr {
                    let slot = if tracked {
                        jsast::rt_call("t_box_new_tracked", vec![shell])
                    } else {
                        ptr::slot(jsast::array(vec![shell]), jsast::num(0))
                    };
                    return Ok(Some(Lowered::value(slot)));
                }
                let buf = jsast::new(jsast::id("Array"), vec![jsast::num(1)]);
                return Ok(Some(Lowered::value(ptr::slot(buf, jsast::num(0)))));
            }
            if let Some(shell) = shell_expr {
                let mut call_args = vec![cap, jsast::arrow(Vec::new(), shell)];
                if tracked {
                    call_args.push(Expr::Bool(true));
                }
                return Ok(Some(Lowered::value(jsast::rt_call(
                    "t_alloc_arr",
                    call_args,
                ))));
            }
            let buf = jsast::new(jsast::id("Array"), vec![cap]);
            return Ok(Some(Lowered::value(ptr::slot(buf, jsast::num(0)))));
        }
        let zeroed = self.expr_of(*zeroed_v)?;
        let mk = match value::zero_value_for_heap_plan(table, self.interns, elem, heap) {
            Some(v) => jsast::arrow(Vec::new(), v),
            None => jsast::null(),
        };
        let mut call_args = vec![cap, zeroed, mk];
        if tracked {
            call_args.push(Expr::Bool(true));
        }
        Ok(Some(Lowered::value(jsast::rt_call("t_alloc_z", call_args))))
    }

    fn lower_typed_realloc(&mut self, elem: TypeId, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [ptr_v, old_cap_v, new_cap_v] = args else {
            return Ok(None);
        };
        let table = self.table;
        let heap = self.heap();
        let peeled = table.peeled(elem);
        let p = self.expr_of(*ptr_v)?;
        let old_cap = self.expr_of(*old_cap_v)?;
        let new_cap = self.expr_of(*new_cap_v)?;
        let checked = heap.non_rc_raw_alloc_reachable;
        if let Some((k, _)) =
            crate::analysis::heap::peeled_typed_array_kind(table, self.interns, elem)
        {
            let helper = if checked {
                "t_realloc_ta_checked"
            } else {
                "t_realloc_ta"
            };
            return Ok(Some(Lowered::value(jsast::rt_call(
                helper,
                vec![p, old_cap, new_cap, jsast::num(f64::from(k))],
            ))));
        }
        if !checked {
            Ok(Some(Lowered::value(jsast::rt_call(
                "t_realloc_arr",
                vec![p, new_cap],
            ))))
        } else {
            let es = table
                .get(peeled)
                .and_then(|d| d.layout.size)
                .unwrap_or(1)
                .max(1);
            Ok(Some(Lowered::value(jsast::rt_call(
                "t_realloc_arr_checked",
                vec![p, old_cap, new_cap, jsast::num(es as f64)],
            ))))
        }
    }

    fn lower_rc_alloc_slice(
        &mut self,
        rc_inner_ty: TypeId,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [len_v] = args else {
            return Ok(None);
        };
        let table = self.table;
        let heap = self.heap();
        let Some(tail_info) = table.unsized_tail(rc_inner_ty) else {
            return Ok(None);
        };
        let tail_idx = tail_info.field as usize;
        let Some(TypeKind::Adt { variants, .. }) = value::kind(table, rc_inner_ty) else {
            return Ok(None);
        };
        let [variant] = variants.as_slice() else {
            return Ok(None);
        };
        let Some(tail_field) = variant.fields.get(tail_idx) else {
            return Ok(None);
        };
        let Some(TypeKind::Slice(elem_ty)) = value::kind(table, tail_field.ty) else {
            return Ok(None);
        };
        let elem_peeled = table.peeled(*elem_ty);
        let len_expr = self.expr_of(*len_v)?;
        let (setup, len_ref) = self.reread(len_expr, &[]);
        let tail_buf = if table.is_zst(elem_peeled) {
            let align = table
                .get(*elem_ty)
                .and_then(|d| d.layout.align)
                .unwrap_or(1)
                .max(1);
            jsast::num(align as f64)
        } else if let Some((k, _)) =
            crate::analysis::heap::peeled_typed_array_kind(table, self.interns, *elem_ty)
        {
            jsast::new(jsast::id(TA_CTORS[k as usize]), vec![len_ref.clone()])
        } else {
            jsast::new(jsast::id("Array"), vec![len_ref.clone()])
        };

        let mut fields: Vec<(String, Expr)> = Vec::with_capacity(variant.fields.len());
        for (idx, field) in variant.fields.iter().enumerate() {
            let Some(key_name) = value::key_name(self.interns, field.key) else {
                return Ok(None);
            };
            if idx == tail_idx {
                fields.push((key_name, tail_buf.clone()));
                continue;
            }
            let Some(init) = init_counter_one(table, self.interns, field.ty, 0) else {
                return Ok(None);
            };
            fields.push((key_name, init));
        }

        let record = Expr::Object(fields);
        let slot = if heap.needs_box_tracking(table, rc_inner_ty) {
            jsast::rt_call("t_box_new_tracked", vec![record])
        } else {
            ptr::slot(jsast::array(vec![record]), jsast::num(0))
        };
        let fat = jsast::object_of(vec![
            (mires_jsast::ptr::PTR, slot),
            (mires_jsast::ptr::META, len_ref),
        ]);
        Ok(Some(Lowered::value(sequenced(setup, fat))))
    }
}

/// Scalar kind string matching `runtime/shim.js`'s `_SCALAR_PARTS` table for wider scalar
/// elements (`bits >= 16`, floats, `char`, thin pointers/fn pointers).
fn box_scalar_kind(table: &TypeTable, peeled: TypeId) -> Option<&'static str> {
    match value::kind(table, peeled)? {
        TypeKind::Integer {
            signed: false,
            bits: 16,
        } => Some("u16"),
        TypeKind::Integer {
            signed: true,
            bits: 16,
        } => Some("i16"),
        TypeKind::Integer {
            signed: false,
            bits: 32,
        } => Some("u32"),
        TypeKind::Integer {
            signed: true,
            bits: 32,
        } => Some("i32"),
        TypeKind::Integer {
            signed: false,
            bits: 64,
        } => Some("u64"),
        TypeKind::Integer {
            signed: true,
            bits: 64,
        } => Some("i64"),
        TypeKind::Integer {
            signed: false,
            bits: 128,
        } => Some("u128"),
        TypeKind::Integer {
            signed: true,
            bits: 128,
        } => Some("i128"),
        TypeKind::Float { bits: 32 } => Some("f32"),
        TypeKind::Float { bits: 64 } => Some("f64"),
        TypeKind::Char => Some("u32"),
        TypeKind::RawPointer { pointee, .. } | TypeKind::Reference { pointee, .. }
            if table.get(*pointee).is_some_and(|d| d.layout.sized) =>
        {
            Some("u32")
        }
        TypeKind::FnPtr { .. } => Some("u32"),
        _ => None,
    }
}

/// Header counter field (`Cell<usize>` peels to `usize` -> `1`;
/// `AtomicUsize { v: Atomic<usize>(UnsafeCell<usize>) }` -> `{ v: { _0: 1 } }`).
fn init_counter_one(table: &TypeTable, interns: &Interns, ty: TypeId, depth: u8) -> Option<Expr> {
    if depth > 4 {
        return None;
    }
    let peeled = table.peeled(ty);
    match value::kind(table, peeled) {
        Some(TypeKind::Integer { .. }) => Some(jsast::num(1)),
        Some(TypeKind::Adt { variants, .. }) => {
            let [v] = variants.as_slice() else {
                return None;
            };
            let mut real_fields = v.fields.iter().filter(|f| !table.is_zst(f.ty));
            let inner_f = real_fields.next()?;
            if real_fields.next().is_some() {
                return None;
            }
            let ik = value::key_name(interns, inner_f.key)?;
            let iv = init_counter_one(table, interns, inner_f.ty, depth + 1)?;
            Some(Expr::Object(vec![(ik, iv)]))
        }
        _ => None,
    }
}

/// Lightweight uninitialized container shell for `Box::<T>::new_uninit()` (`TypedAlloc` with
/// `zeroed == 0`). Provides arrays for fixed-array fields (so `BTreeMap` `LeafNode` / `vec![...]`
/// element writes have a target container) without deep zero-initializing element structs.
fn uninit_shell(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    depth: u32,
    heap: &HeapPlan,
    soa: Option<&crate::plan::soa_vec::SoaPlan>,
) -> Option<Expr> {
    if depth > 4 {
        return None;
    }
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.layout.zst {
        return Some(jsast::undefined());
    }
    if heap.native_string_enabled && desc.meta.candidate == RepresentationCandidate::String {
        return Some(jsast::object_of(vec![
            ("s", jsast::string("")),
            ("cap", jsast::num(0)),
        ]));
    }
    if heap.native_vec_enabled && crate::analysis::heap::is_direct_global_vec_ty(table, peeled) {
        if let Some(plan) = soa {
            if let Some(elem_ty) = crate::analysis::heap::global_vec_elem_ty(table, peeled) {
                if let Some(layout) = plan.get(table, elem_ty) {
                    return Some(soa::empty_vec_expr(layout));
                }
            }
        }
        if let Some(empty) = value::empty_native_vec_expr_for_heap(table, interns, peeled, heap) {
            return Some(empty);
        }
    }
    match &desc.kind {
        TypeKind::Array { element, length } => {
            if depth == 0 {
                if let Some((k, _)) =
                    crate::analysis::heap::peeled_typed_array_kind(table, interns, *element)
                {
                    return Some(jsast::new(
                        jsast::id(TA_CTORS[k as usize]),
                        vec![jsast::num(*length as f64)],
                    ));
                }
            }
            if *length <= 4 {
                Some(jsast::array(
                    (0..*length).map(|_| jsast::undefined()).collect(),
                ))
            } else {
                Some(jsast::new(
                    jsast::id("Array"),
                    vec![jsast::num(*length as f64)],
                ))
            }
        }
        TypeKind::Tuple(elems) => {
            if elems.len() <= 4 {
                Some(jsast::array(
                    elems
                        .iter()
                        .map(|e| uninit_field_shell(table, interns, *e, depth + 1, heap, soa))
                        .collect(),
                ))
            } else {
                Some(jsast::new(
                    jsast::id("Array"),
                    vec![jsast::num(elems.len() as f64)],
                ))
            }
        }
        TypeKind::Adt {
            form: NominalForm::Struct,
            variants,
            ..
        } => {
            let variant = variants.first()?;
            let mut entries = Vec::with_capacity(variant.fields.len());
            for field in &variant.fields {
                let key = value::key_name(interns, field.key)?;
                entries.push((
                    key,
                    uninit_field_shell(table, interns, field.ty, depth + 1, heap, soa),
                ));
            }
            Some(jsast::object(entries))
        }
        TypeKind::Adt {
            form: NominalForm::Enum | NominalForm::Union,
            ..
        } if desc.js.is_indirect => Some(jsast::object(Vec::new())),
        _ => None,
    }
}

fn uninit_field_shell(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    depth: u32,
    heap: &HeapPlan,
    soa: Option<&crate::plan::soa_vec::SoaPlan>,
) -> Expr {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(
            TypeKind::Array { .. }
            | TypeKind::Tuple(_)
            | TypeKind::Adt {
                form: NominalForm::Struct,
                ..
            },
        ) => {
            uninit_shell(table, interns, peeled, depth, heap, soa).unwrap_or_else(jsast::undefined)
        }
        _ => jsast::undefined(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use mires_jir_ssa::repr::{
        Carrier, Func, Op, OpKind, RBlock, RBlockId, RTerm, ValueDef, ValueId,
    };
    use mires_jsast::jsast;
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::{Availability, ItemSummary, JsName, SemanticKey};
    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::origin::{CallerLocation, OriginId};
    use rcgjs_object::jir::semantic::{
        AbiSignature, Body, BodyKind, BodySemantic, CallSemantic, Callee, CastKind, ConstTree,
        DefinitionId, ItemId, Signature, StandardOperation,
    };
    use rcgjs_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntRepr, JsFacts, LayoutFacts, NominalForm,
        PointerForm, TypeDescriptor, TypeId, TypeKind, TypeMeta, VariantDescriptor,
    };
    use rcgjs_object::jir::ItemClass;
    use rcgjs_object::object::{BlobRef, ItemKind, Linkage};

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::{LowerInput, NestedClone};
    use crate::opts::{Opts, Profile};

    fn mk_item(id: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: id,
            },
            instantiation: 1,
        }
    }

    fn mk_val(ty: TypeId) -> ValueDef {
        ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        }
    }

    fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, bits } => Some(IntFacts {
                signed,
                bits,
                repr: if bits > 32 {
                    IntRepr::BigInt
                } else {
                    IntRepr::Number
                },
            }),
            _ => None,
        };
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts {
                size: Some(size),
                align: Some(size.max(1)),
                sized: true,
                zst: size == 0,
                ..LayoutFacts::default()
            },
            js: JsFacts {
                int,
                is_indirect,
                needs_clone: is_indirect,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                is_primitive_enum: false,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
            meta: TypeMeta::default(),
        }
    }

    fn mk_raw_ptr(id: u128, pointee: TypeId) -> TypeDescriptor {
        let mut d = mk_desc(
            id,
            TypeKind::RawPointer {
                pointee,
                mutable: true,
            },
            4,
            false,
        );
        d.js.pointer_form = Some(PointerForm::Slot);
        d
    }

    fn lower_with(
        interns: &Interns,
        func: &Func,
        heap: &HeapPlan,
        items: &host::ItemIndex,
        nested_clone: NestedClone,
    ) -> String {
        let body = Body {
            item: func.item,
            kind: BodyKind::Function {
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
            },
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        };
        let summary = ItemSummary {
            key: SemanticKey {
                link_name: "test_fn".to_owned(),
                item: None,
            },
            body_hash: None,
            semantic_hash: None,
            availability: Availability::Available,
            deps: Vec::new(),
            abi: None,
            physical: None,
            kind: ItemKind::Fn,
            linkage: Linkage::internal(),
            order: None,
            dts: false,
            fallback: BlobRef {
                offset: 0,
                clen: 0,
                ulen: 0,
            },
            body: None,
            origin: None,
            estimated_bytes: 0,
            class: ItemClass::default(),
        };
        let js_name = JsName::new("test_fn".to_owned());
        let opts = Opts {
            optimizer: crate::opts::OptimizerMode::On,
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };
        let vtables = unsize::VtableIndex::new();
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: &body,
            origins: None,
            interns,
            table: &interns.types,
            opts: &opts,
            items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            spills: &[],
            abi: None,
            final_lowering: false,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            bigints: None,
            byte_views: ByteViewPlan {
                raw_byte_derefs: false,
                elide_scale_scalar: true,
            },
            heap: Some(heap),
            nested_clone,
            fat_str: false,
            track_panic_unwind: false,
        };
        let verified = func
            .clone()
            .into_verified_carriers::<crate::jir::repr::AnyStage>(
                input.table,
                crate::opt::observed_carriers(func),
            )
            .expect("valid test func");
        jsast::stmt_to_string(
            &crate::lower::lower_func(&input, &verified)
                .expect("lower")
                .decl,
        )
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "unit test builds multi-op lowering fixture inline"
    )]
    fn box_new_and_typed_alloc_emit_blk_helpers_when_raw_alloc_reachable() {
        let mut interns = Interns::new();
        let hook = interns.intern_str("std_hook");
        let fx = interns.intern_str("x");
        let dealloc_member = interns.intern_str("dealloc");

        let unit = TypeId(1);
        let u8_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let usize_ty = TypeId(4);
        let bool_ty = TypeId(5);
        let struct_ty = TypeId(6);
        let ind1_ty = TypeId(7);
        let ptr_u8 = TypeId(10);
        let ptr_u32 = TypeId(11);
        let ptr_struct = TypeId(12);
        let ptr_ind1 = TypeId(13);
        let ptr_unit = TypeId(14);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                bits: 8,
            },
            1,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(5, TypeKind::Bool, 1, false));
        interns.types.insert(mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 101,
                },
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![VariantDescriptor {
                    name: fx,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(fx),
                        ty: u32_ty,
                        offset: 0,
                    }],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            4,
            true,
        ));
        interns.types.insert(mk_desc(
            7,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 102,
                },
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![VariantDescriptor {
                    name: fx,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(fx),
                        ty: u8_ty,
                        offset: 0,
                    }],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            1,
            true,
        ));
        interns.types.insert(mk_raw_ptr(10, u8_ty));
        interns.types.insert(mk_raw_ptr(11, u32_ty));
        interns.types.insert(mk_raw_ptr(12, struct_ty));
        interns.types.insert(mk_raw_ptr(13, ind1_ty));
        interns.types.insert(mk_raw_ptr(14, unit));

        let mut boxed_defs = BTreeSet::new();
        boxed_defs.insert(DefinitionId {
            crate_id: 4,
            local_hash: 101,
        });
        let heap = HeapPlan {
            typed_heap_enabled: true,
            native_string_enabled: false,
            native_vec_enabled: false,
            raw_alloc_reachable: true,
            non_rc_raw_alloc_reachable: true,
            any_boxed: true,
            boxed_defs,
            boxed_non_adt_keys: BTreeSet::new(),
            all_non_adt_boxed: false,
            all_adts_boxed: false,
            raw_field_projected_defs: BTreeSet::new(),
            raw_field_projected_non_adt_keys: BTreeSet::new(),
            smi_u32_fields: BTreeSet::new(),
            packed_arr_vec_types: BTreeSet::new(),
            fat_str: false,
            identity_free_array_params: std::collections::BTreeMap::new(),
            observed_zst_fields: BTreeSet::new(),
            all_zst_fields_observed: false,
        };

        let mut values: IndexVec<ValueId, ValueDef> = IndexVec::new();
        let v_u32 = values.push(mk_val(u32_ty));
        let v_struct = values.push(mk_val(struct_ty));
        let v_ind1 = values.push(mk_val(ind1_ty));
        let v_unit = values.push(mk_val(unit));
        let v_cap = values.push(mk_val(usize_ty));
        let v_zero = values.push(mk_val(bool_ty));
        let v_b_u32 = values.push(mk_val(ptr_u32));
        let v_b_struct = values.push(mk_val(ptr_struct));
        let v_b_ind1 = values.push(mk_val(ptr_ind1));
        let v_b_zst = values.push(mk_val(ptr_unit));
        let v_ta_u32 = values.push(mk_val(ptr_u32));
        let v_ta_u8 = values.push(mk_val(ptr_u8));
        let v_arr_ind1 = values.push(mk_val(ptr_ind1));
        let v_arr_ind1_const = values.push(mk_val(ptr_ind1));
        let v_cast_u8 = values.push(mk_val(ptr_u8));
        let v_dealloc_res = values.push(mk_val(unit));
        let v_cast_u8_raw = values.push(mk_val(ptr_u8));
        let v_four = values.push(mk_val(usize_ty));
        let v_rt_dealloc_res = values.push(mk_val(unit));

        let plain_ops = vec![
            Op {
                result: Some(v_zero),
                kind: OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                origin: OriginId(0),
            },
            Op {
                result: Some(v_four),
                kind: OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
                origin: OriginId(0),
            },
            Op {
                result: Some(v_b_u32),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: mk_item(1),
                        link_name: hook,
                    },
                    function: None,
                    args: vec![v_u32],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                    host: None,
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_b_struct),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: mk_item(2),
                        link_name: hook,
                    },
                    function: None,
                    args: vec![v_struct],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                    host: None,
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_b_ind1),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: mk_item(3),
                        link_name: hook,
                    },
                    function: None,
                    args: vec![v_ind1],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                    host: None,
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_b_zst),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: mk_item(4),
                        link_name: hook,
                    },
                    function: None,
                    args: vec![v_unit],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                    host: None,
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_ta_u32),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: mk_item(5),
                        link_name: hook,
                    },
                    function: None,
                    args: vec![v_cap, v_zero],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
                    host: None,
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_ta_u8),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: mk_item(6),
                        link_name: hook,
                    },
                    function: None,
                    args: vec![v_cap, v_zero],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
                    host: None,
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_arr_ind1),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: mk_item(7),
                        link_name: hook,
                    },
                    function: None,
                    args: vec![v_cap, v_zero],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
                    host: None,
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_arr_ind1_const),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: mk_item(70),
                        link_name: hook,
                    },
                    function: None,
                    args: vec![v_four, v_zero],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
                    host: None,
                },
                origin: OriginId(0),
            },
            // Redundant PtrToPtr `*mut u32 -> *mut u8` directly into TypedDealloc -> must unwrap.
            Op {
                result: Some(v_cast_u8),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: v_b_u32,
                    from: ptr_u32,
                    to: ptr_u8,
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_dealloc_res),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: mk_item(8),
                        link_name: hook,
                    },
                    function: None,
                    args: vec![v_cast_u8],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedDealloc),
                    host: None,
                },
                origin: OriginId(0),
            },
            // Redundant PtrToPtr `*mut Struct -> *mut u8` directly into `__rt.dealloc` -> must unwrap.
            Op {
                result: Some(v_cast_u8_raw),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: v_b_struct,
                    from: ptr_struct,
                    to: ptr_u8,
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_rt_dealloc_res),
                kind: OpKind::Call {
                    callee: Callee::Runtime {
                        member: dealloc_member,
                        sysroot: false,
                    },
                    function: None,
                    args: vec![v_cast_u8_raw, v_four, v_four],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
                origin: OriginId(0),
            },
        ];

        let func = Func {
            item: mk_item(0),
            sig: Signature {
                arguments: vec![u32_ty, struct_ty, ind1_ty, unit, usize_ty],
                result: ptr_ind1,
                abi: AbiSignature {
                    parameters: 5,
                    ..AbiSignature::default()
                },
            },
            params: vec![v_u32, v_struct, v_ind1, v_unit, v_cap],
            cells: IndexVec::new(),
            values,
            blocks: IndexVec::from(vec![RBlock {
                id: RBlockId(0),
                params: vec![v_u32, v_struct, v_ind1, v_unit, v_cap],
                plain_ops,
                term: RTerm::Return(Some(v_arr_ind1)),
            }]),
        };

        let js = lower_with(
            &interns,
            &func,
            &heap,
            &host::ItemIndex::new(),
            NestedClone::default(),
        );
        assert!(
            js.contains("__rt.t_box_new_blk($v0, 4, \"u32\")"),
            "expected scalar BoxNew to emit t_box_new_blk with sk=\"u32\":\n{js}"
        );
        assert!(
            js.contains("__rt.t_box_new_blk_tracked($v1, 4, undefined,"),
            "expected tracked struct BoxNew to emit t_box_new_blk_tracked with clone cb:\n{js}"
        );
        assert!(
            js.contains("__rt.t_box_new_blk($v2, 1, undefined, true,"),
            "expected untracked 1-byte indirect BoxNew to emit ind1=true + clone cb:\n{js}"
        );
        assert!(
            js.contains("__rt.t_alloc_ta_blk($v4, 4, \"u32\")"),
            "expected u32 TypedAlloc to emit t_alloc_ta_blk with sk=\"u32\":\n{js}"
        );
        assert!(
            js.contains("__rt.t_alloc_ta_blk($v4, 0)"),
            "expected u8 TypedAlloc to emit t_alloc_ta_blk without sk:\n{js}"
        );
        assert!(
            js.contains("std_hook($v4, false)"),
            "expected dynamic-cap indirect TypedAlloc to decline fail-closed:\n{js}"
        );
        assert!(
            js.contains("__rt.t_alloc_arr_blk(4, 1, 1, undefined, true,"),
            "expected constant-cap 1-byte indirect TypedAlloc to emit t_alloc_arr_blk with ind1=true + cl:\n{js}"
        );
        assert!(
            !js.contains("__rt.scale(") && !js.contains("__rt.scale_scalar("),
            "expected redundant PtrToPtr casts before TypedDealloc and __rt.dealloc to be unwrapped:\n{js}"
        );
        assert!(
            js.contains("__rt.t_dealloc_maybe(") && js.contains("__rt.dealloc("),
            "expected both t_dealloc_maybe and __rt.dealloc calls:\n{js}"
        );
        let _ = (
            v_b_zst,
            v_ta_u32,
            v_ta_u8,
            v_arr_ind1_const,
            v_dealloc_res,
            v_rt_dealloc_res,
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "unit test builds multi-op lowering fixture inline"
    )]
    fn unused_btree_map_insert_and_remove_pass_trailing_sentinel_when_native_map_committed() {
        let mut interns = Interns::new();
        let insert_sym = interns.intern_str("map_insert");
        let remove_sym = interns.intern_str("map_remove");

        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let map_ref = TypeId(3);
        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_raw_ptr(3, u32_ty));

        let insert_item = mk_item(10);
        let remove_item = mk_item(11);
        let mut items = host::ItemIndex::new();
        items.insert(
            insert_item,
            host::ItemEntry {
                name: "map_insert".to_owned(),
                params: 3,
                abi_known: true,
                result: Some(u32_ty),
                arguments: vec![map_ref, u32_ty, u32_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::BTreeMapInsert),
            },
        );
        items.insert(
            remove_item,
            host::ItemEntry {
                name: "map_remove".to_owned(),
                params: 2,
                abi_known: true,
                result: Some(u32_ty),
                arguments: vec![map_ref, u32_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::BTreeMapRemove),
            },
        );

        let mut values: IndexVec<ValueId, ValueDef> = IndexVec::new();
        let v_map = values.push(mk_val(map_ref));
        let v_k = values.push(mk_val(u32_ty));
        let v_v = values.push(mk_val(u32_ty));
        let v_unused_ins = values.push(mk_val(u32_ty));
        let v_unused_rem = values.push(mk_val(u32_ty));
        let v_used_ins = values.push(mk_val(u32_ty));

        let plain_ops = vec![
            Op {
                result: Some(v_unused_ins),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: insert_item,
                        link_name: insert_sym,
                    },
                    function: None,
                    args: vec![v_map, v_k, v_v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BTreeMapInsert),
                    host: None,
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_unused_rem),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: remove_item,
                        link_name: remove_sym,
                    },
                    function: None,
                    args: vec![v_map, v_k],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BTreeMapRemove),
                    host: None,
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_used_ins),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: insert_item,
                        link_name: insert_sym,
                    },
                    function: None,
                    args: vec![v_map, v_k, v_v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BTreeMapInsert),
                    host: None,
                },
                origin: OriginId(0),
            },
        ];

        let func = Func {
            item: mk_item(0),
            sig: Signature {
                arguments: vec![map_ref, u32_ty, u32_ty],
                result: u32_ty,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
            params: vec![v_map, v_k, v_v],
            cells: IndexVec::new(),
            values,
            blocks: IndexVec::from(vec![RBlock {
                id: RBlockId(0),
                params: vec![v_map, v_k, v_v],
                plain_ops,
                term: RTerm::Return(Some(v_used_ins)),
            }]),
        };

        let with_map = NestedClone {
            map: true,
            ..NestedClone::default()
        };
        let js_map = lower_with(&interns, &func, &HeapPlan::default(), &items, with_map);
        assert!(
            js_map.contains("map_insert($v0, $v1, $v2, 1);"),
            "expected unused BTreeMapInsert to append trailing sentinel 1:\n{js_map}"
        );
        assert!(
            js_map.contains("map_remove($v0, $v1, 1);"),
            "expected unused BTreeMapRemove to append trailing sentinel 1:\n{js_map}"
        );
        assert!(
            js_map.contains("return map_insert($v0, $v1, $v2);"),
            "expected used BTreeMapInsert NOT to append trailing sentinel:\n{js_map}"
        );

        let js_no_map = lower_with(
            &interns,
            &func,
            &HeapPlan::default(),
            &items,
            NestedClone::default(),
        );
        assert!(
            !js_no_map.contains(", 1)"),
            "expected no trailing sentinel when nested_clone.map is false:\n{js_no_map}"
        );
        let _ = (unit, v_unused_ins, v_unused_rem);
    }
}
