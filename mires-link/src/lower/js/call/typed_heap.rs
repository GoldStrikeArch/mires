//! Tier A typed-heap `Global` allocation/deallocation hooks (`StandardOperation::is_typed_heap`).

use mires_jir_ssa::repr::{Op, OpKind, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr};
use mires_jsast::ptr;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{CastKind, StandardOperation};
use mires_object::jir::types::{
    AdtKind, FloatWidth, IntWidth, PointerForm, RepresentationCandidate, TypeId, TypeKind,
    TypeTable,
};
use mires_runtime::rt_helper::ShimHelper;

use crate::analysis::heap::HeapPlan;

use super::super::ast_util::{TypedArrayKind, TypedArrayKindExt};
use super::super::ptr::sequenced;
use super::super::{shim_call, soa, value, JsCx, Res};
use super::Lowered;

impl JsCx<'_> {
    fn box_clone_arg(&mut self, pointee: TypeId) -> Option<Expr> {
        if self.table.needs_clone(pointee) {
            let arrow = jsast::arrow(
                vec![value::CLONE_PARAM.to_owned()],
                self.clone_value(pointee, jsast::id(value::CLONE_PARAM)),
            );
            if self.plans.items.is_empty() || !self.opts.is_optimized() {
                Some(arrow)
            } else {
                let key = jsast::expr_to_string(&arrow);
                let name = super::super::constant::hoisted_name("$cl", &key);
                self.state
                    .hoisted_consts
                    .entry(mires_object::item::JsName::new(name.clone()))
                    .or_insert(arrow);
                Some(jsast::id(name))
            }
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
                        .and_then(|d| d.js.pointer_form());
                    let to_form = self
                        .table
                        .get(self.table.peeled(*to))
                        .and_then(|d| d.js.pointer_form());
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

    /// Lowers the Tier A typed-heap `Global` hooks (`StandardOperation::is_typed_heap`) directly
    /// at call sites when `self.heap().has_typed_heap()` holds (`Unregistered` or `BlkRegistered`).
    pub(super) fn lower_typed_heap_call(
        &mut self,
        op: &Op,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let table = self.table;
        let heap = self.heap();
        let blk_registered =
            heap.is_blk_registered_typed_heap() || !heap.is_unregistered_typed_heap();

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
                if blk_registered {
                    let Some(desc) = table.get(peeled) else {
                        return Ok(None);
                    };
                    let (Some(size), Some(align)) = (desc.layout.size(), desc.layout.align())
                    else {
                        return Ok(None);
                    };
                    if align > 16
                        || table
                            .get(elem)
                            .and_then(|d| d.layout.align())
                            .is_some_and(|a| a > 16)
                    {
                        return Ok(None);
                    }
                    let expr = self.expr_of(*val)?;
                    if size == 0 || table.is_zst(peeled) {
                        return Ok(Some(Lowered::value(ptr::slot(
                            jsast::array(vec![expr]),
                            jsast::num(0),
                        ))));
                    }
                    let ind1 = size == 1 && table.is_indirect(peeled);
                    let cl = self.box_clone_arg(elem);
                    let sk = box_scalar_kind(table, peeled);
                    let slot = blk_box_new_call(
                        expr,
                        size,
                        sk,
                        ind1,
                        cl,
                        tracked && table.is_indirect(peeled),
                    );
                    return Ok(Some(Lowered::value(slot)));
                }
                let expr = self.expr_of(*val)?;
                let slot = if tracked && table.is_indirect(peeled) {
                    shim_call(ShimHelper::TBoxNewTracked, vec![expr])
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
                if !blk_registered && !heap.has_vec_from_raw_disqualified() {
                    return Ok(Some(Lowered::Done(Vec::new())));
                }
                let p = self.expr_of(self.unwrap_dealloc_ptr(ptr_v))?;
                Ok(Some(Lowered::Done(vec![jsast::expr_stmt(shim_call(
                    ShimHelper::TDeallocMaybe,
                    vec![p],
                ))])))
            }
            StandardOperation::TypedDeallocRaw => {
                let Some(&ptr_v) = args.first() else {
                    return Ok(None);
                };
                if !blk_registered && !self.ptr_may_be_raw_alloc_of_val(Some(ptr_v)) {
                    return Ok(Some(Lowered::Done(Vec::new())));
                }
                let p = self.expr_of(self.unwrap_dealloc_ptr(ptr_v))?;
                Ok(Some(Lowered::Done(vec![jsast::expr_stmt(shim_call(
                    ShimHelper::TDeallocMaybe,
                    vec![p],
                ))])))
            }
            StandardOperation::RcAllocSlice | StandardOperation::ArcAllocSlice => {
                // `lower_rc_alloc_slice` emits an unregistered `{ strong, weak, value }` record;
                // decline to the standard `retype_rc` path under `BlkRegistered` or whenever this
                // specific pointee (or unsized tail) type is reachable through `retype_rc`.
                if !heap.is_unregistered_typed_heap() {
                    return Ok(None);
                }
                let Some(rc_inner_ty) = result_pointee() else {
                    return Ok(None);
                };
                if heap.is_rc_retyped(table.peeled(rc_inner_ty))
                    || crate::analysis::heap::leaf_unsized_tail_ty(table, rc_inner_ty)
                        .is_some_and(|t| heap.is_rc_retyped(table.peeled(t)))
                {
                    return Ok(None);
                }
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
        let blk_registered =
            heap.is_blk_registered_typed_heap() || !heap.is_unregistered_typed_heap();
        let peeled = table.peeled(elem);
        if let Some(ta) = crate::analysis::heap::peeled_typed_array_kind(table, self.interns, elem)
            .and_then(|(k, _)| TypedArrayKind::from_raw_kind(k))
        {
            if self.const_scalar_u128(*zeroed_v) == Some(0)
                || crate::analysis::heap::ta_zero_is_numeric_zero(table, self.interns, elem)
            {
                if blk_registered
                    && table
                        .get(elem)
                        .and_then(|d| d.layout.align())
                        .is_some_and(|a| a > 16)
                {
                    return Ok(None);
                }
                let cap = self.expr_of(*cap_v)?;
                if blk_registered {
                    let mut call_args = vec![cap, jsast::num(f64::from(ta.raw_tag()))];
                    if ta.raw_tag() >= 2 {
                        call_args.push(jsast::string(ta.suffix()));
                    }
                    return Ok(Some(Lowered::value(shim_call(
                        ShimHelper::TAllocTaBlk,
                        call_args,
                    ))));
                }
                let buf = ta.new_expr(cap);
                return Ok(Some(Lowered::value(ptr::slot(buf, jsast::num(0)))));
            }
        }
        let tracked = heap.needs_box_tracking(table, elem) && value::is_slot_pointee(table, peeled);
        let needs_shell = table.is_indirect(peeled)
            || matches!(value::kind(table, peeled), Some(TypeKind::Array { .. }));
        if blk_registered {
            if self.const_scalar_u128(*zeroed_v) != Some(0) {
                return Ok(None);
            }
            let Some(desc) = table.get(peeled) else {
                return Ok(None);
            };
            let (Some(size), Some(align)) = (desc.layout.size(), desc.layout.align()) else {
                return Ok(None);
            };
            let eff_align = table
                .get(elem)
                .and_then(|d| d.layout.align())
                .unwrap_or(align)
                .max(align);
            if size == 0 || eff_align == 0 || eff_align > 16 || desc.layout.is_zst() {
                return Ok(None);
            }
            let ind1 = size == 1 && table.is_indirect(peeled);
            let sk = box_scalar_kind(table, peeled);
            let const_cap = self.const_scalar_u128(*cap_v);
            let shell_expr = if needs_shell && !const_cap.is_some_and(|n| n != 1) {
                uninit_shell(
                    table,
                    self.interns,
                    elem,
                    0,
                    heap,
                    self.plans.soa,
                    self.plans.pod_flat,
                )
            } else {
                None
            };
            let cl = self.box_clone_arg(elem);
            if !needs_shell || const_cap.is_some_and(|n| n != 1) || shell_expr.is_none() {
                let cap = self.expr_of(*cap_v)?;
                return Ok(Some(Lowered::value(blk_alloc_arr_call(
                    cap, size, eff_align, sk, ind1, cl,
                ))));
            }
            let shell = shell_expr.expect("checked is_some above");
            if const_cap == Some(1) {
                return Ok(Some(Lowered::value(blk_box_new_call(
                    shell, size, sk, ind1, cl, tracked,
                ))));
            }
            let cap = self.expr_of(*cap_v)?;
            let (cap_setup, cap_ref) = self.reread(cap, &[]);
            let one_branch = blk_box_new_call(shell, size, sk, ind1, cl.clone(), tracked);
            let arr_branch = blk_alloc_arr_call(cap_ref.clone(), size, eff_align, sk, ind1, cl);
            let cond = jsast::cond(
                jsast::binary(BinOp::StrictEq, cap_ref, jsast::num(1)),
                one_branch,
                arr_branch,
            );
            return Ok(Some(Lowered::value(sequenced(cap_setup, cond))));
        }
        let cap = self.expr_of(*cap_v)?;
        if self.const_scalar_u128(*zeroed_v) == Some(0) {
            if !needs_shell || self.const_scalar_u128(*cap_v).is_some_and(|n| n != 1) {
                let buf = jsast::new(jsast::id("Array"), vec![cap]);
                return Ok(Some(Lowered::value(ptr::slot(buf, jsast::num(0)))));
            }
            let shell_expr = uninit_shell(
                table,
                self.interns,
                elem,
                0,
                heap,
                self.plans.soa,
                self.plans.pod_flat,
            );
            if self.const_scalar_u128(*cap_v) == Some(1) {
                if let Some(shell) = shell_expr {
                    let slot = if tracked {
                        shim_call(ShimHelper::TBoxNewTracked, vec![shell])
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
                return Ok(Some(Lowered::value(shim_call(
                    ShimHelper::TAllocArr,
                    call_args,
                ))));
            }
            let buf = jsast::new(jsast::id("Array"), vec![cap]);
            return Ok(Some(Lowered::value(ptr::slot(buf, jsast::num(0)))));
        }
        let zeroed = self.expr_of(*zeroed_v)?;
        let mk = match self.zero_value_for_heap_plan(elem, heap) {
            Some(v) => jsast::arrow(Vec::new(), v),
            None => jsast::null(),
        };
        let mut call_args = vec![cap, zeroed, mk];
        if tracked {
            call_args.push(Expr::Bool(true));
        }
        Ok(Some(Lowered::value(shim_call(
            ShimHelper::TAllocZ,
            call_args,
        ))))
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
        let checked = heap.is_blk_registered_typed_heap()
            || !heap.is_unregistered_typed_heap()
            || heap.has_vec_from_raw_disqualified();
        if let Some((k, _)) =
            crate::analysis::heap::peeled_typed_array_kind(table, self.interns, elem)
        {
            let helper = if checked {
                ShimHelper::TReallocTaChecked
            } else {
                ShimHelper::TReallocTa
            };
            return Ok(Some(Lowered::value(shim_call(
                helper,
                vec![p, old_cap, new_cap, jsast::num(f64::from(k))],
            ))));
        }
        if !checked {
            Ok(Some(Lowered::value(shim_call(
                ShimHelper::TReallocArr,
                vec![p, new_cap],
            ))))
        } else {
            let es = table
                .get(peeled)
                .and_then(|d| d.layout.size())
                .unwrap_or(1)
                .max(1);
            Ok(Some(Lowered::value(shim_call(
                ShimHelper::TReallocArrChecked,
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
        let tail_idx = tail_info.field.as_usize();
        let Some(sfields) = table.struct_fields(rc_inner_ty) else {
            return Ok(None);
        };
        let Some(tail_field) = sfields.get(tail_idx) else {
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
                .and_then(|d| d.layout.align())
                .unwrap_or(1)
                .max(1);
            jsast::num(align as f64)
        } else if let Some(ta) =
            crate::analysis::heap::peeled_typed_array_kind(table, self.interns, *elem_ty)
                .and_then(|(k, _)| TypedArrayKind::from_raw_kind(k))
        {
            ta.new_expr(len_ref.clone())
        } else {
            jsast::new(jsast::id("Array"), vec![len_ref.clone()])
        };

        let mut fields: Vec<(String, Expr)> = Vec::with_capacity(sfields.len());
        for (idx, field) in sfields.iter().enumerate() {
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

        let record = jsast::object(fields);
        let slot = if heap.needs_box_tracking(table, rc_inner_ty) {
            shim_call(ShimHelper::TBoxNewTracked, vec![record])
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
fn blk_box_new_call(
    val: Expr,
    size: u64,
    sk: Option<&'static str>,
    ind1: bool,
    cl: Option<Expr>,
    tracked: bool,
) -> Expr {
    if tracked {
        let mut call_args = vec![val, jsast::num(size as f64)];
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
        shim_call(ShimHelper::TBoxNewBlkTracked, call_args)
    } else {
        let mut call_args = vec![val, jsast::num(size as f64)];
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
        shim_call(ShimHelper::TBoxNewBlk, call_args)
    }
}

fn blk_alloc_arr_call(
    cap: Expr,
    size: u64,
    align: u64,
    sk: Option<&'static str>,
    ind1: bool,
    cl: Option<Expr>,
) -> Expr {
    let mut call_args = vec![cap, jsast::num(size as f64), jsast::num(align as f64)];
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
    shim_call(ShimHelper::TAllocArrBlk, call_args)
}

fn box_scalar_kind(table: &TypeTable, peeled: TypeId) -> Option<&'static str> {
    match value::kind(table, peeled)? {
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        } => Some("u16"),
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W16,
        } => Some("i16"),
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        } => Some("u32"),
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        } => Some("i32"),
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        } => Some("u64"),
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W64,
        } => Some("i64"),
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W128,
        } => Some("u128"),
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W128,
        } => Some("i128"),
        TypeKind::Float(FloatWidth::F32) => Some("f32"),
        TypeKind::Float(FloatWidth::F64) => Some("f64"),
        TypeKind::Char => Some("u32"),
        TypeKind::RawPointer { pointee, .. } | TypeKind::Reference { pointee, .. }
            if table.get(*pointee).is_some_and(|d| d.layout.is_sized()) =>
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
        Some(TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        }) => {
            let mut real_fields = fields.iter().filter(|f| !table.is_zst(f.ty));
            let inner_f = real_fields.next()?;
            if real_fields.next().is_some() {
                return None;
            }
            let ik = value::key_name(interns, inner_f.key)?;
            let iv = init_counter_one(table, interns, inner_f.ty, depth + 1)?;
            Some(jsast::object(vec![(ik, iv)]))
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
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Option<Expr> {
    if depth > 4 {
        return None;
    }
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.layout.is_zst() {
        return Some(jsast::undefined());
    }
    if heap.native_string_enabled() && desc.candidate() == RepresentationCandidate::String {
        return Some(jsast::object_of(vec![
            ("s", jsast::string("")),
            ("cap", jsast::num(0)),
        ]));
    }
    if heap.is_native_vec_ty(table, peeled)
        && crate::analysis::heap::is_direct_global_vec_ty(table, peeled)
    {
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
    if let Some(layout) = pod_flat.and_then(|p| p.get(table, peeled)) {
        return Some(jsast::new(
            jsast::id(layout.elem.ta_ctor()),
            vec![jsast::num(layout.len as f64)],
        ));
    }
    match &desc.kind {
        TypeKind::Array { element, length } => {
            if *length > 0 {
                if let Some(layout) = soa.and_then(|p| p.get(table, *element)) {
                    let entries = layout
                        .fields
                        .iter()
                        .map(|f| {
                            (
                                f.col_name.clone(),
                                jsast::new(
                                    jsast::id(f.scalar.ta_ctor()),
                                    vec![jsast::num(*length as f64)],
                                ),
                            )
                        })
                        .collect();
                    return Some(jsast::object(entries));
                }
            }
            if depth == 0 {
                if let Some(ta) =
                    crate::analysis::heap::peeled_typed_array_kind(table, interns, *element)
                        .and_then(|(k, _)| TypedArrayKind::from_raw_kind(k))
                {
                    return Some(ta.new_expr(jsast::num(*length as f64)));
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
                        .map(|e| {
                            uninit_field_shell(table, interns, *e, depth + 1, heap, soa, pod_flat)
                        })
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
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            let mut entries = Vec::with_capacity(fields.len());
            for (fi, field) in fields.iter().enumerate() {
                let key = value::key_name(interns, field.key)?;
                if heap.split_i64_fields().contains(&(peeled, fi as u32)) {
                    let (k_lo, k_hi) = crate::plan::smi_fields::split_i64_field_keys(&key);
                    entries.push((k_lo, jsast::num(0)));
                    entries.push((k_hi, jsast::num(0)));
                    continue;
                }
                entries.push((
                    key,
                    uninit_field_shell(table, interns, field.ty, depth + 1, heap, soa, pod_flat),
                ));
            }
            Some(jsast::object(entries))
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { .. } | AdtKind::Union { .. },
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
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Expr {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(
            TypeKind::Array { .. }
            | TypeKind::Tuple(_)
            | TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            },
        ) => uninit_shell(table, interns, peeled, depth, heap, soa, pod_flat)
            .unwrap_or_else(jsast::undefined),
        _ => jsast::undefined(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use mires_jir_ssa::repr::{
        Carrier, Func, Op, OpKind, RBlock, RCallee, RTerm, ValueDef, ValueId,
    };
    use mires_jsast::jsast;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, FnBody,
        ItemId, Signature, StandardOperation,
    };
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor,
        TypeId, TypeKind,
    };

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::{LowerInput, NestedClone};
    use crate::opts::Profile;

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
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                is_indirect,
                needs_clone: is_indirect,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                byte_element: false,
                shape: match int {
                    Some(i) => mires_object::jir::types::JsShape::Int(i),
                    None => mires_object::jir::types::JsShape::Plain,
                },
            },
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
        d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        d
    }

    fn lower_with(
        interns: &Interns,
        func: &Func,
        heap: &HeapPlan,
        items: &host::ItemIndex,
        nested_clone: NestedClone,
    ) -> String {
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
        let js_name = JsName::new("test_fn".to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let vtables = unsize::VtableIndex::new();
        let plans = crate::lower::WholeProgramPlans {
            items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap,
            repr: crate::lower::CommittedReprBundle {
                has_native_map: nested_clone.map,
                has_rc_cell: nested_clone.rc_cell,
                ..crate::lower::CommittedReprBundle::EMPTY
            },
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            origin_object: None,
            interns,
            table: &interns.types,
            opts: &opts,
            plans: &plans,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };
        let verified = func
            .clone()
            .into_verified::<crate::jir::repr::AnyStage>(input.table)
            .expect("valid test func");
        jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input, &verified)
                .expect("lower")
                .decl,
        )
    }

    #[test]
    #[expect(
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
                width: mires_object::jir::types::IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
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
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: fx,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(fx),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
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
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: fx,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(fx),
                        ty: u8_ty,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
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
        let heap = HeapPlan::default()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::BlkRegistered)
            .with_string_capacity_observed(false)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General)
            .with_boxed_defs(crate::analysis::heap::TrackedSet::Exact(boxed_defs))
            .with_boxed_non_adt_keys(crate::analysis::heap::TrackedSet::empty())
            .with_observed_zst_fields(crate::analysis::heap::TrackedSet::empty());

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
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W8,
                }),
                origin: OriginId(0),
            },
            Op {
                result: Some(v_four),
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: 4,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                origin: OriginId(0),
            },
            Op {
                result: Some(v_b_u32),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(1),
                        link_name: hook,
                    },
                    args: vec![v_u32],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_b_struct),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(2),
                        link_name: hook,
                    },
                    args: vec![v_struct],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_b_ind1),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(3),
                        link_name: hook,
                    },
                    args: vec![v_ind1],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_b_zst),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(4),
                        link_name: hook,
                    },
                    args: vec![v_unit],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_ta_u32),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(5),
                        link_name: hook,
                    },
                    args: vec![v_cap, v_zero],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_ta_u8),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(6),
                        link_name: hook,
                    },
                    args: vec![v_cap, v_zero],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_arr_ind1),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(7),
                        link_name: hook,
                    },
                    args: vec![v_cap, v_zero],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_arr_ind1_const),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(70),
                        link_name: hook,
                    },
                    args: vec![v_four, v_zero],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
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
                    callee: RCallee::Direct {
                        item: mk_item(8),
                        link_name: hook,
                    },
                    args: vec![v_cast_u8],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedDealloc),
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
                    callee: RCallee::Runtime {
                        member: dealloc_member,
                        sysroot: false,
                    },
                    args: vec![v_cast_u8_raw, v_four, v_four],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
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
            cells: IndexVec::new(),
            values,
            blocks: IndexVec::from(vec![RBlock {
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
            js.contains("__rt.t_box_new_blk({ x: undefined }, 1, undefined, true,")
                && js.contains("__rt.t_alloc_arr_blk($v4, 1, 1, undefined, true,"),
            "expected dynamic-cap 1-byte indirect TypedAlloc under BlkRegistered to dispatch cap===1 shell vs t_alloc_arr_blk:\n{js}"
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
                width: mires_object::jir::types::IntWidth::W32,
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
                params: Some(3),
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
                params: Some(2),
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
                    callee: RCallee::Direct {
                        item: insert_item,
                        link_name: insert_sym,
                    },
                    args: vec![v_map, v_k, v_v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BTreeMapInsert),
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_unused_rem),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: remove_item,
                        link_name: remove_sym,
                    },
                    args: vec![v_map, v_k],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BTreeMapRemove),
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_used_ins),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: insert_item,
                        link_name: insert_sym,
                    },
                    args: vec![v_map, v_k, v_v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BTreeMapInsert),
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
            cells: IndexVec::new(),
            values,
            blocks: IndexVec::from(vec![RBlock {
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

    #[test]
    fn blk_registered_hoists_clone_cb_and_declines_overaligned_allocs() {
        let mut interns = Interns::new();
        let hook = interns.intern_str("std_hook");
        let fx = interns.intern_str("x");

        let u32_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let struct_ty = TypeId(4);
        let aligned64_ty = TypeId(5);
        let ptr_struct = TypeId(10);
        let ptr_aligned64 = TypeId(11);

        interns.types.insert(mk_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(3, TypeKind::Bool, 1, false));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 201,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: fx,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(fx),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            4,
            true,
        ));
        let mut aligned64 = mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 202,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: fx,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(fx),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            64,
            true,
        );
        aligned64.layout = LayoutFacts::sized(64, std::num::NonZeroU64::new(64).unwrap());
        interns.types.insert(aligned64);
        interns.types.insert(mk_raw_ptr(10, struct_ty));
        interns.types.insert(mk_raw_ptr(11, aligned64_ty));

        let heap = HeapPlan::default()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::BlkRegistered)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General);

        let mut items = host::ItemIndex::new();
        items.insert(
            mk_item(1),
            host::ItemEntry {
                name: "std_hook".to_owned(),
                params: Some(1),
                result: Some(ptr_struct),
                arguments: vec![struct_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::BoxNew),
            },
        );

        let mut values: IndexVec<ValueId, ValueDef> = IndexVec::new();
        let v_s = values.push(mk_val(struct_ty));
        let v_a64 = values.push(mk_val(aligned64_ty));
        let v_cap = values.push(mk_val(usize_ty));
        let v_zero = values.push(mk_val(bool_ty));
        let v_b_s = values.push(mk_val(ptr_struct));
        let v_b_a64 = values.push(mk_val(ptr_aligned64));
        let v_ta_a64 = values.push(mk_val(ptr_aligned64));

        let plain_ops = vec![
            Op {
                result: Some(v_zero),
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W8,
                }),
                origin: OriginId(0),
            },
            Op {
                result: Some(v_b_s),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(1),
                        link_name: hook,
                    },
                    args: vec![v_s],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_b_a64),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(2),
                        link_name: hook,
                    },
                    args: vec![v_a64],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                origin: OriginId(0),
            },
            Op {
                result: Some(v_ta_a64),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(3),
                        link_name: hook,
                    },
                    args: vec![v_cap, v_zero],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
                },
                origin: OriginId(0),
            },
        ];

        let func = Func {
            item: mk_item(0),
            sig: Signature {
                arguments: vec![struct_ty, aligned64_ty, usize_ty],
                result: ptr_struct,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values,
            blocks: IndexVec::from(vec![RBlock {
                params: vec![v_s, v_a64, v_cap],
                plain_ops,
                term: RTerm::Return(Some(v_b_s)),
            }]),
        };

        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
        let js_name = JsName::new("test_fn".to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let vtables = unsize::VtableIndex::new();
        let _plans_1 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_1,
            ascii: None,
        };
        let verified = func
            .into_verified::<crate::jir::repr::AnyStage>(input.table)
            .expect("valid test func");
        let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
        let js = jsast::stmt_to_string(&lowered.decl);

        assert!(
            lowered
                .hoisted_consts
                .keys()
                .any(|k| k.as_str().starts_with("$cl$h")),
            "expected box_clone_arg to hoist $cl$h... into hoisted_consts: {:?}",
            lowered.hoisted_consts.keys().collect::<Vec<_>>()
        );
        assert!(
            js.contains("$cl$h"),
            "expected BoxNew to reference hoisted $cl$h... clone helper:\n{js}"
        );
        assert!(
            js.contains("std_hook($v1)") && js.contains("std_hook($v2, false)"),
            "expected align > 16 BoxNew and TypedAlloc under BlkRegistered to decline fail-closed:\n{js}"
        );
        let _ = (v_b_a64, v_ta_a64);
    }
}
