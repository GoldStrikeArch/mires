//! Tier A typed-heap `Global` allocation/deallocation hooks (`StandardOperation::is_typed_heap`).

use mires_jir_ssa::repr::{Carrier, Op, OpKind, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr};
use mires_jsast::ptr;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{CallSemantic, CastKind, ConstTree, StandardOperation};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, FloatWidth, IntWidth, NominalAbi, PinnedBoundary, PointerForm,
    RepresentationCandidate, TypeId, TypeKind, TypeTable,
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

    /// Returns `Some((from_pointee, principal))` when `box_res` is a `StandardOperation::BoxNew`
    /// result whose sole use chain (`Move`, raw-to-raw `Transmute`/`PtrToPtr`/`Subtype`, or
    /// transparent wrapper `Aggregate`) terminates at a `Cast(CastKind::PointerCoercion)` unsizing
    /// `Box<T, Global> -> Box<dyn Trait, Global>` where `T` is a sized, non-ZST, indirect
    /// slot-pointee carried directly as a bare JS object in `{ $p: val, $m: vtable }`.
    ///
    /// Under `TypedHeapMode::Unregistered`, eliding the throwaway `{ $b: [val], $o: 0 }` /
    /// `t_box_new_tracked(val)` slot allocation at `BoxNew` and skipping `raw_to_ref` at the
    /// `PointerCoercion` cast preserves exact `Box<dyn Trait>` method dispatch, `unref` (via lazy
    /// `__rt.box(val)` registration on freshly created objects), and drop/unwind semantics.
    pub(in super::super) fn elided_box_new_dyn_unsize_target(
        &self,
        box_res: ValueId,
    ) -> Option<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>)> {
        let table = self.table;
        let heap = self.heap();
        if !heap.is_unregistered_typed_heap() {
            return None;
        }
        let def_op = self.def_of(box_res)?;
        let OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::BoxNew),
            args,
            ..
        } = &def_op.kind
        else {
            return None;
        };
        let [val_arg] = args.as_slice() else {
            return None;
        };
        let box_res_ty = self.ty_of(box_res).ok()?;
        if heap.is_unboxed_box_ty(table, box_res_ty) {
            return None;
        }
        let from_pointee = value::pointee_of(table, box_res_ty)?;
        let peeled_t = table.peeled(from_pointee);
        if !table
            .get(from_pointee)
            .is_some_and(|d| d.layout.is_sized() && !d.layout.is_zst())
            || table.is_zst(peeled_t)
            || table.crosses_transparent_union(from_pointee)
            || table.crosses_transparent_union(peeled_t)
            || !table.is_indirect(peeled_t)
            || !value::is_slot_pointee(table, peeled_t)
            || table.unsized_tail(from_pointee).is_some()
            || table.unsized_tail(peeled_t).is_some()
            || self.soa_layout(from_pointee).is_some()
            || self.flat_array_shape(from_pointee).is_some()
        {
            return None;
        }
        if heap.needs_box_tracking(table, from_pointee)
            && (self.plans.byte_views.raw_byte_derefs()
                || !self.is_fresh_untracked_box_new_arg(*val_arg, peeled_t))
        {
            return None;
        }

        let mut cur = box_res;
        for _ in 0..8 {
            if !self
                .func
                .values
                .get(cur)
                .is_some_and(|d| d.carrier == Carrier::Baseline)
            {
                return None;
            }
            let use_op = self.sole_op_use_of(cur)?;
            match &use_op.kind {
                OpKind::Move(src) if *src == cur => {
                    cur = use_op.result?;
                }
                OpKind::Cast {
                    kind: CastKind::Transmute | CastKind::PtrToPtr | CastKind::Subtype,
                    from,
                    to,
                    v,
                } if *v == cur => {
                    if !value::is_raw(table, *from) || !value::is_raw(table, *to) {
                        return None;
                    }
                    if value::pointee_of(table, *from).map(|p| table.peeled(p)) != Some(peeled_t)
                        || value::pointee_of(table, *to).map(|p| table.peeled(p)) != Some(peeled_t)
                    {
                        return None;
                    }
                    if heap.is_unboxed_box_ty(table, *to) {
                        return None;
                    }
                    cur = use_op.result?;
                }
                OpKind::Aggregate {
                    ty,
                    fields,
                    active_field: None,
                    ..
                } => {
                    let tf = table.transparent_field(*ty)?;
                    if heap.is_unboxed_box_ty(table, *ty)
                        || !value::is_raw(table, *ty)
                        || value::pointee_of(table, *ty).map(|p| table.peeled(p)) != Some(peeled_t)
                    {
                        return None;
                    }
                    let idx = tf.field.as_usize();
                    if fields.get(idx) != Some(&cur)
                        || fields
                            .iter()
                            .enumerate()
                            .any(|(i, &f)| i != idx && (f == cur || !self.is_zst_value(f)))
                    {
                        return None;
                    }
                    cur = use_op.result?;
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    from,
                    to,
                    v,
                } if *v == cur => {
                    let is_global_box = |ty: TypeId| {
                        table.get(ty).is_some_and(|d| {
                            d.candidate() == RepresentationCandidate::Box
                                && d.allocator() == AllocatorIdentity::Global
                                && d.abi() == NominalAbi::Rust
                                && d.boundary() == PinnedBoundary::None
                        })
                    };
                    if !is_global_box(*from) || !is_global_box(*to) {
                        return None;
                    }
                    let (fp, tp) = peel_lockstep_raw_pointees(table, *from, *to)?;
                    if table.peeled(fp) != peeled_t || table.unsized_tail(tp).is_some() {
                        return None;
                    }
                    let Some(TypeKind::Dynamic { principal, .. }) = value::kind(table, tp) else {
                        return None;
                    };
                    if self.vtable_name(fp, *principal).is_err() {
                        return None;
                    }
                    return Some((fp, *principal));
                }
                _ => return None,
            }
        }
        None
    }

    /// Traces a `Cast(CastKind::PointerCoercion)` source value backwards through the same
    /// single-use pass-through hops accepted by [`Self::elided_box_new_dyn_unsize_target`] and
    /// returns `Some((from_pointee, principal))` iff the origin `BoxNew` elided its slot.
    pub(in super::super) fn find_elided_box_new_dyn_unsize(
        &self,
        mut v: ValueId,
    ) -> Option<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>)> {
        let table = self.table;
        if !self.heap().is_unregistered_typed_heap() {
            return None;
        }
        for _ in 0..8 {
            let def = self.def_of(v)?;
            match &def.kind {
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                    ..
                } => return self.elided_box_new_dyn_unsize_target(v),
                OpKind::Move(src) => v = *src,
                OpKind::Cast {
                    kind: CastKind::Transmute | CastKind::PtrToPtr | CastKind::Subtype,
                    from,
                    to,
                    v: src,
                } if value::is_raw(table, *from) && value::is_raw(table, *to) => {
                    v = *src;
                }
                OpKind::Aggregate {
                    ty,
                    fields,
                    active_field: None,
                    ..
                } => {
                    let tf = table.transparent_field(*ty)?;
                    v = *fields.get(tf.field.as_usize())?;
                }
                _ => return None,
            }
        }
        None
    }

    /// Returns the sole op across `self.func` that uses `v`, or `None` if `v` has 0 uses, `>= 2`
    /// uses, or any terminator use.
    fn sole_op_use_of(&self, v: ValueId) -> Option<&Op> {
        let mut found: Option<&Op> = None;
        for block in &self.func.blocks {
            let mut term_used = false;
            block.term.for_each_use(|u| {
                if u == v {
                    term_used = true;
                }
            });
            if term_used {
                return None;
            }
            for op in block.all_ops() {
                let mut count = 0usize;
                op.kind.for_each_use(|u| {
                    if u == v {
                        count += 1;
                    }
                });
                if count == 0 {
                    continue;
                }
                if count > 1 || found.is_some() {
                    return None;
                }
                found = Some(op);
            }
        }
        found
    }

    /// Whether `val` (the argument to `BoxNew`) provably evaluates to a freshly allocated JS
    /// object/array that has never been registered in `__rt._boxes` under a prior slot.
    fn is_fresh_untracked_box_new_arg(&self, mut val: ValueId, peeled_t: TypeId) -> bool {
        let table = self.table;
        for _ in 0..8 {
            let Some(def) = self.def_of(val) else {
                return false;
            };
            match &def.kind {
                OpKind::Move(src) | OpKind::Copy(src) => val = *src,
                OpKind::Aggregate {
                    active_field: None, ..
                } => {
                    return match value::kind(table, peeled_t) {
                        Some(
                            TypeKind::Closure { .. }
                            | TypeKind::Tuple(_)
                            | TypeKind::Adt {
                                kind: AdtKind::Struct { .. },
                                ..
                            },
                        ) => true,
                        Some(TypeKind::Adt {
                            kind: AdtKind::Enum { .. },
                            ..
                        }) => table.needs_clone(peeled_t),
                        _ => false,
                    };
                }
                OpKind::Repeat { .. } => return true,
                OpKind::Const(ConstTree::Aggregate(_) | ConstTree::Variant { .. }) => {
                    return table.needs_clone(peeled_t);
                }
                _ => return false,
            }
        }
        false
    }

    /// Returns `Some(box_ty)` when `box_res` is a `StandardOperation::BoxNew` raw-pointer result
    /// (`*mut T`) whose sole use chain constructs a committed unboxed `Box<T, Global>` (matching
    /// rustc's `Box::new` lowering `mires_box_new(x) -> *mut T -> transmute -> Box<T, Global>`).
    pub(in super::super) fn elided_box_new_unboxed_box_target(
        &self,
        box_res: ValueId,
    ) -> Option<TypeId> {
        let table = self.table;
        let heap = self.heap();
        if !heap.is_unregistered_typed_heap() || heap.unboxed_box_types().is_empty() {
            return None;
        }
        let (_, box_ty) =
            crate::analysis::heap::trace_box_new_to_global_box(self.func, table, box_res)?;
        heap.is_unboxed_box_ty(table, box_ty).then_some(box_ty)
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
                if let Some(res) = op.result {
                    if let Ok(res_ty) = self.ty_of(res) {
                        if heap.is_unboxed_box_ty(table, res_ty)
                            || self.elided_box_new_unboxed_box_target(res).is_some()
                            || self.elided_box_new_dyn_unsize_target(res).is_some()
                        {
                            return Ok(Some(Lowered::value(self.expr_of(*val)?)));
                        }
                    }
                }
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

/// Peels transparent single-field wrappers on `(from_ty, to_ty)` in lockstep until reaching two
/// raw pointers, returning their `(from_pointee, to_pointee)` pair (matching `coerce_unsized`).
fn peel_lockstep_raw_pointees(
    table: &TypeTable,
    mut from_ty: TypeId,
    mut to_ty: TypeId,
) -> Option<(TypeId, TypeId)> {
    for _ in 0..8 {
        match (value::kind(table, from_ty), value::kind(table, to_ty)) {
            (
                Some(TypeKind::RawPointer {
                    pointee: from_pt, ..
                }),
                Some(TypeKind::RawPointer { pointee: to_pt, .. }),
            ) => return Some((*from_pt, *to_pt)),
            (Some(TypeKind::Adt { .. }), Some(TypeKind::Adt { .. })) => {
                let from_f = table.transparent_field(from_ty)?;
                let to_f = table.transparent_field(to_ty)?;
                from_ty = from_f.ty;
                to_ty = to_f.ty;
            }
            _ => return None,
        }
    }
    None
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
/// `zeroed == 0`) and fresh non-zeroed heap blocks retyped to non-zeroable indirect structs
/// (such as `RcInner<&[T; N]>` in dev `Rc::make_mut`). Provides arrays for fixed-array fields
/// without deep zero-initializing element structs.
pub(in crate::lower::js) fn uninit_shell(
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
                is_freeze: false,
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

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end lowering + Node.js execution test for recursive unboxed Option<Box<Quad>>"
    )]
    fn unboxed_box_recursive_enum_lowering_and_node_execution() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::lower::js::unsize;
        use crate::lower::LowerInput;
        use mires_jir_ssa::repr::{
            CellDef, CellId, Func, Op, OpKind, Proj, RBlock, RCallee, RTerm, Root, ValueDef,
            ValueId,
        };
        use mires_object::index_vec::IndexVec;
        use mires_object::item::JsName;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, DirectItemRef,
            DropGlue, FnBody, ItemId, Signature, StandardOperation,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor,
            FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
            PinnedBoundary, PointerForm, SpecializedEnumRepr, StructCandidate, StructMeta,
            TypeDescriptor, TypeKind, VariantDescriptor, VariantIdx, WireEnumRepr,
        };
        use mires_object::opts::Profile;
        use std::collections::BTreeSet;
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let quad_ty = TypeId(3);
        let ptr_quad = TypeId(4);
        let box_quad = TypeId(5);
        let opt_box_quad = TypeId(6);
        let ref_mut_quad = TypeId(7);
        let ref_mut_u32 = TypeId(8);

        let s_leaf = interns.intern_str("Leaf");
        let s_internal = interns.intern_str("Internal");
        let s_val = interns.intern_str("val");
        let s_child = interns.intern_str("child");
        let s_box = interns.intern_str("Box");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_box_new = interns.intern_str("mires_box_new");
        let s_box_drop_glue = interns.intern_str("box_quad_drop_glue");

        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(u32_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: quad_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_leaf,
                            logical_discr: 0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_val),
                                ty: u32_ty,
                                offset: 4,
                            }]),
                        },
                        VariantDescriptor {
                            name: s_internal,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_val),
                                    ty: u32_ty,
                                    offset: 4,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_child),
                                    ty: opt_box_quad,
                                    offset: 8,
                                },
                            ]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap())
                .with_drop(DropKind::Structural),
            js: JsFacts {
                is_indirect: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(quad_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: ptr_quad,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: quad_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(ptr_quad)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: box_quad,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: vec![quad_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: ptr_quad,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own),
            js: JsFacts {
                peeled: ptr_quad,
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(box_quad)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: opt_box_quad,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: vec![box_quad],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: box_quad,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap())
                .with_drop(DropKind::Structural),
            js: JsFacts {
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(opt_box_quad)
            },
        });
        interns.types.set_specialized_enum_repr(
            opt_box_quad,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        interns.types.insert(TypeDescriptor {
            id: ref_mut_quad,
            name: None,
            kind: TypeKind::Reference {
                pointee: quad_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(ref_mut_quad)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: ref_mut_u32,
            name: None,
            kind: TypeKind::Reference {
                pointee: u32_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(ref_mut_u32)
            },
        });

        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };
        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: mires_jir_ssa::repr::Carrier::Baseline,
            origin: OriginId(0),
        };

        // Function:
        //   leaf = Box::new(Quad::Leaf { val: p0 })
        //   (*leaf).val = p1                                (field mutation via BorrowView + StoreThrough)
        //   opt_leaf = Some(leaf)                           (NullNiche Option<Box<Quad>>)
        //   root = Box::new(Quad::Internal { val: 7, child: opt_leaf })
        //   r_root: &mut Quad = &mut *root
        //   (*root) = Quad::Internal { val: 100, child: Some(Box::new(Quad::Leaf { val: 42 })) }
        //                                                   (in-place overwrite visible via r_root!)
        //   drop(root)                                      (OpKind::Drop -> no-op when unboxed!)
        //   return r_root.val + (*r_root.child.unwrap()).val
        let values = IndexVec::from(vec![
            vdef(u32_ty),       // 0: p0
            vdef(u32_ty),       // 1: p1
            vdef(quad_ty),      // 2: Quad::Leaf { val: p0 }
            vdef(box_quad),     // 3: leaf = Box::new(v2)
            vdef(ref_mut_u32),  // 4: &mut (*leaf).val
            vdef(opt_box_quad), // 5: Some(leaf)
            vdef(u32_ty),       // 6: 7
            vdef(quad_ty),      // 7: Quad::Internal { val: 7, child: Some(leaf) }
            vdef(box_quad),     // 8: root = Box::new(v7)
            vdef(ref_mut_quad), // 9: r_root = &mut *root
            vdef(u32_ty),       // 10: 42
            vdef(quad_ty),      // 11: Quad::Leaf { val: 42 }
            vdef(box_quad),     // 12: leaf2 = Box::new(v11)
            vdef(opt_box_quad), // 13: Some(leaf2)
            vdef(u32_ty),       // 14: 100
            vdef(quad_ty),      // 15: Quad::Internal { val: 100, child: Some(leaf2) }
            vdef(ref_mut_quad), // 16: &mut *root (overwrite target)
            vdef(quad_ty),      // 17: *r_root
            vdef(u32_ty),       // 18: (*r_root).val
            vdef(opt_box_quad), // 19: (*r_root).child
            vdef(box_quad),     // 20: child_box (Downcast Some -> Field 0)
            vdef(quad_ty),      // 21: *child_box
            vdef(u32_ty),       // 22: (*child_box).val
            vdef(u32_ty),       // 23: v18 + v22
        ]);
        let ops = vec![
            Op {
                result: Some(ValueId(2)),
                origin: OriginId(0),
                kind: OpKind::Aggregate {
                    ty: quad_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(0)],
                },
            },
            Op {
                result: Some(ValueId(3)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(10),
                        link_name: s_box_new,
                    },
                    args: vec![ValueId(2)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
            },
            Op {
                result: Some(ValueId(4)),
                origin: OriginId(0),
                kind: OpKind::BorrowView {
                    root: Root::Value(ValueId(3)),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 0 },
                        Proj::Field {
                            field: 0,
                            ty: u32_ty,
                        },
                    ],
                    mutable: true,
                },
            },
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::StoreThrough {
                    ptr: ValueId(4),
                    v: ValueId(1),
                },
            },
            Op {
                result: Some(ValueId(5)),
                origin: OriginId(0),
                kind: OpKind::Aggregate {
                    ty: opt_box_quad,
                    variant: 1,
                    active_field: None,
                    fields: vec![ValueId(3)],
                },
            },
            Op {
                result: Some(ValueId(6)),
                origin: OriginId(0),
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: 7,
                    width: IntWidth::W32,
                }),
            },
            Op {
                result: Some(ValueId(7)),
                origin: OriginId(0),
                kind: OpKind::Aggregate {
                    ty: quad_ty,
                    variant: 1,
                    active_field: None,
                    fields: vec![ValueId(6), ValueId(5)],
                },
            },
            Op {
                result: Some(ValueId(8)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(10),
                        link_name: s_box_new,
                    },
                    args: vec![ValueId(7)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
            },
            Op {
                result: Some(ValueId(9)),
                origin: OriginId(0),
                kind: OpKind::BorrowView {
                    root: Root::Value(ValueId(8)),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
            },
            Op {
                result: Some(ValueId(10)),
                origin: OriginId(0),
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: 42,
                    width: IntWidth::W32,
                }),
            },
            Op {
                result: Some(ValueId(11)),
                origin: OriginId(0),
                kind: OpKind::Aggregate {
                    ty: quad_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(10)],
                },
            },
            Op {
                result: Some(ValueId(12)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(10),
                        link_name: s_box_new,
                    },
                    args: vec![ValueId(11)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
            },
            Op {
                result: Some(ValueId(13)),
                origin: OriginId(0),
                kind: OpKind::Aggregate {
                    ty: opt_box_quad,
                    variant: 1,
                    active_field: None,
                    fields: vec![ValueId(12)],
                },
            },
            Op {
                result: Some(ValueId(14)),
                origin: OriginId(0),
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: 100,
                    width: IntWidth::W32,
                }),
            },
            Op {
                result: Some(ValueId(15)),
                origin: OriginId(0),
                kind: OpKind::Aggregate {
                    ty: quad_ty,
                    variant: 1,
                    active_field: None,
                    fields: vec![ValueId(14), ValueId(13)],
                },
            },
            Op {
                result: Some(ValueId(16)),
                origin: OriginId(0),
                kind: OpKind::BorrowView {
                    root: Root::Value(ValueId(8)),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
            },
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::StoreThrough {
                    ptr: ValueId(16),
                    v: ValueId(15),
                },
            },
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::CellAlloc(CellId(0)),
            },
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::CellStore {
                    cell: CellId(0),
                    v: ValueId(8),
                },
            },
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Drop {
                    root: Root::Cell(CellId(0)),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: mk_item(11),
                        link_name: s_box_drop_glue,
                    }),
                },
            },
            Op {
                result: Some(ValueId(17)),
                origin: OriginId(0),
                kind: OpKind::Deref(ValueId(9)),
            },
            Op {
                result: Some(ValueId(18)),
                origin: OriginId(0),
                kind: OpKind::Field {
                    base: ValueId(17),
                    variant: Some(1),
                    field: 0,
                },
            },
            Op {
                result: Some(ValueId(19)),
                origin: OriginId(0),
                kind: OpKind::Field {
                    base: ValueId(17),
                    variant: Some(1),
                    field: 1,
                },
            },
            Op {
                result: Some(ValueId(20)),
                origin: OriginId(0),
                kind: OpKind::Field {
                    base: ValueId(19),
                    variant: Some(1),
                    field: 0,
                },
            },
            Op {
                result: Some(ValueId(21)),
                origin: OriginId(0),
                kind: OpKind::Deref(ValueId(20)),
            },
            Op {
                result: Some(ValueId(22)),
                origin: OriginId(0),
                kind: OpKind::Field {
                    base: ValueId(21),
                    variant: Some(0),
                    field: 0,
                },
            },
            Op {
                result: Some(ValueId(23)),
                origin: OriginId(0),
                kind: OpKind::Binary {
                    op: mires_object::jir::semantic::BinaryOp::Add,
                    l: ValueId(18),
                    r: ValueId(22),
                    ty: u32_ty,
                },
            },
        ];

        let func = Func {
            item: mk_item(0),
            sig: Signature {
                arguments: vec![u32_ty, u32_ty],
                result: u32_ty,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::from(vec![CellDef {
                ty: box_quad,
                boxed: true,
                preserve_identity: false,
                origin: OriginId(0),
            }]),
            values,
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: ops,
                term: RTerm::Return(Some(ValueId(23))),
            }]),
        };

        let lower_with = |unboxed: bool| {
            let mut heap = HeapPlan::test_unregistered();
            if unboxed {
                heap = heap.with_unboxed_box_types(BTreeSet::from([box_quad]));
            }
            let items = std::collections::BTreeMap::new();
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from("quad_test"), None);
            let js_name = JsName::new("quad_test".to_owned());
            let opts = crate::opts::Opts::default()
                .with_optimizer(crate::opts::OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let vtables = unsize::VtableIndex::new();
            let whole_plans = crate::lower::WholeProgramPlans {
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
                plans: &whole_plans,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid quad func");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
            jsast::stmt_to_string(&lowered.decl)
        };

        let js_unboxed = lower_with(true);
        let js_boxed = lower_with(false);
        assert!(
            js_boxed.contains("$b: [") || js_boxed.contains("= [{"),
            "baseline Box<Quad> should allocate slot wrapper:\n{js_boxed}"
        );
        assert!(
            !js_unboxed.contains("$b: [")
                && !js_unboxed.contains("[{")
                && !js_unboxed.contains("box_quad_drop_glue"),
            "unboxed Box<Quad> must eliminate slot wrappers and elide Box drop glue:\n{js_unboxed}"
        );

        let script = format!(
            "const assert = require('assert');\n\
             const __rt = {{\n\
               overwrite(dst, src) {{\n\
                 for (const k of Object.keys(dst)) delete dst[k];\n\
                 Object.assign(dst, src);\n\
               }},\n\
             }};\n\
             {js_unboxed}\n\
             assert.strictEqual(quad_test(10, 25), 142);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "Node unboxed Box<Quad> execution failed:\n{}\nJS:\n{js_unboxed}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end lowering + Node.js execution test for droppable recursive unboxed Box<AstNode>, Option<Box<AstNode>>, deref-move, StdContainerDrop no-op, and direct non-recursive Box<LeafDrop> drop inlining"
    )]
    fn unboxed_box_droppable_recursive_ast_node_lowering_and_node_execution() {
        use mires_jir_ssa::repr::{FuncBuilder, Proj, Root};
        use mires_object::jir::semantic::{DirectItemRef, DropGlue, DropGlueLoop};
        use mires_object::jir::types::{
            AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, HeapAllocator, IntWidth,
            JsShape, NominalAbi, PinnedBoundary, SpecializedEnumRepr, StructBoundaryKind,
            StructCandidate, StructMeta, VariantDescriptor, VariantIdx, WireEnumRepr,
        };
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let nz1 = NonZeroU64::new(1).unwrap();
        let nz4 = NonZeroU64::new(4).unwrap();
        let unit_ty = TypeId(1);
        let u8_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let ast_ty = TypeId(4);
        let ptr_mut_ast = TypeId(5);
        let ptr_const_ast = TypeId(6);
        let box_ast = TypeId(7);
        let opt_box_ast = TypeId(8);
        let ref_mut_box_ast = TypeId(9);
        let ptr_mut_u8 = TypeId(10);
        let leaf_ty = TypeId(11);
        let ptr_mut_leaf = TypeId(12);
        let ptr_const_leaf = TypeId(13);
        let box_leaf = TypeId(14);
        let opt_box_leaf = TypeId(15);

        let s_ast = interns.intern_str("AstNode");
        let s_leaf = interns.intern_str("LeafDrop");
        let s_tag = interns.intern_str("tag");
        let s_child = interns.intern_str("child");
        let s_box = interns.intern_str("Box");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_box_new = interns.intern_str("mires_box_new");
        let s_dealloc_raw = interns.intern_str("mires_typed_dealloc_raw");
        let s_dg_ast = interns.intern_str("dg_ast");
        let s_dg_box_ast = interns.intern_str("dg_box_ast");
        let s_std_box_drop = interns.intern_str("std_box_ast_drop");
        let _s_dg_leaf = interns.intern_str("dg_leaf");
        let s_dg_box_leaf = interns.intern_str("dg_box_leaf");
        let s_dg_opt_box_leaf = interns.intern_str("dg_opt_box_leaf");

        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: u8_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, nz1),
            js: JsFacts::plain(u8_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(u32_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: ast_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_ast,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_tag),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_child),
                            ty: opt_box_ast,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(ast_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: leaf_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_leaf,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_tag),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(leaf_ty)
            },
        });

        for (id, pointee, mutable) in [
            (ptr_mut_ast, ast_ty, true),
            (ptr_const_ast, ast_ty, false),
            (ptr_mut_u8, u8_ty, true),
            (ptr_mut_leaf, leaf_ty, true),
            (ptr_const_leaf, leaf_ty, false),
        ] {
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::RawPointer { pointee, mutable },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(id)
                },
            });
        }
        interns.types.insert(TypeDescriptor {
            id: ref_mut_box_ast,
            name: None,
            kind: TypeKind::Reference {
                pointee: box_ast,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(ref_mut_box_ast)
            },
        });
        for (bid, pt, cptr, hash) in [
            (box_ast, ast_ty, ptr_const_ast, 10u64),
            (box_leaf, leaf_ty, ptr_const_leaf, 11),
        ] {
            interns.types.insert(TypeDescriptor {
                id: bid,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: vec![pt],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_box,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: cptr,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: StructCandidate::Box(HeapAllocator::Global),
                            boundary_kind: StructBoundaryKind::Box(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
                js: JsFacts {
                    peeled: cptr,
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(bid)
                },
            });
        }
        for (oid, inner, hash) in [(opt_box_ast, box_ast, 20u64), (opt_box_leaf, box_leaf, 21)] {
            interns.types.insert(TypeDescriptor {
                id: oid,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_none,
                                logical_discr: 0,
                                fields: IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: s_some,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: inner,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta {
                            boundary_kind: EnumBoundaryKind::Option,
                            ..EnumMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Structural),
                js: JsFacts {
                    shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                    ..JsFacts::plain(oid)
                },
            });
            interns.types.set_specialized_enum_repr(
                oid,
                SpecializedEnumRepr::NullNiche {
                    none_variant: VariantIdx(0),
                    some_variant: VariantIdx(1),
                },
            );
        }

        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };
        const O: OriginId = OriginId(0);

        // 1. `build_and_drop_ast(parent_tag, child_tag)`: builds recursive `Box<AstNode>` via
        //    real rustc `mires_box_new -> *mut AstNode -> Transmute -> Box<AstNode>` and drops it.
        let build_and_drop_ast = {
            let mut b = FuncBuilder::new(
                mk_item(1),
                Signature {
                    arguments: vec![u32_ty, u32_ty],
                    result: unit_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_tag = b.param(u32_ty, O);
            let c_tag = b.param(u32_ty, O);
            let none = b.op(
                e,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                opt_box_ast,
                O,
            );
            let child_val = b.op(
                e,
                OpKind::Aggregate {
                    ty: ast_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![c_tag, none],
                },
                ast_ty,
                O,
            );
            let child_raw = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(100),
                        link_name: s_box_new,
                    },
                    args: vec![child_val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                ptr_mut_ast,
                O,
            );
            let child_box = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: child_raw,
                    from: ptr_mut_ast,
                    to: box_ast,
                },
                box_ast,
                O,
            );
            let some_child = b.op(
                e,
                OpKind::Aggregate {
                    ty: opt_box_ast,
                    variant: 1,
                    active_field: None,
                    fields: vec![child_box],
                },
                opt_box_ast,
                O,
            );
            let root_val = b.op(
                e,
                OpKind::Aggregate {
                    ty: ast_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![p_tag, some_child],
                },
                ast_ty,
                O,
            );
            let root_raw = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(100),
                        link_name: s_box_new,
                    },
                    args: vec![root_val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                ptr_mut_ast,
                O,
            );
            let root_box = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: root_raw,
                    from: ptr_mut_ast,
                    to: box_ast,
                },
                box_ast,
                O,
            );
            let c_root = b.cell(box_ast, true, O);
            b.effect(e, OpKind::CellAlloc(c_root), O);
            b.effect(
                e,
                OpKind::CellStore {
                    cell: c_root,
                    v: root_box,
                },
                O,
            );
            b.effect(
                e,
                OpKind::Drop {
                    root: Root::Cell(c_root),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: mk_item(2),
                        link_name: s_dg_box_ast,
                    }),
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };

        // 2. `dg_box_ast(p0: &mut Box<AstNode>)`: real rustc `DropGlue(Box<AstNode>)` shape:
        //    `box_val = Deref(p0)` -> `raw = Field(box_val, 0)` -> `Drop(raw, [Deref], dg_ast)`
        //    -> `Call(std_box_ast_drop, [p0])`.
        let dg_box_ast = {
            let mut b = FuncBuilder::new(
                mk_item(2),
                Signature {
                    arguments: vec![ref_mut_box_ast],
                    result: unit_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p0 = b.param(ref_mut_box_ast, O);
            let bv = b.op(e, OpKind::Deref(p0), box_ast, O);
            let raw = b.op(
                e,
                OpKind::Field {
                    base: bv,
                    variant: None,
                    field: 0,
                },
                ptr_const_ast,
                O,
            );
            b.effect(
                e,
                OpKind::Drop {
                    root: Root::Value(raw),
                    path: vec![Proj::Deref],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: mk_item(3),
                        link_name: s_dg_ast,
                    }),
                },
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(4),
                        link_name: s_std_box_drop,
                    },
                    args: vec![p0],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };

        // 3. `std_box_ast_drop(p0: &mut Box<AstNode>)`: `BodySemantic::StdContainerDrop` with
        //    `*const AstNode -> *mut u8` cast + `TypedDeallocRaw`; must lower to empty no-op!
        let std_box_ast_drop = {
            let mut b = FuncBuilder::new(
                mk_item(4),
                Signature {
                    arguments: vec![ref_mut_box_ast],
                    result: unit_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p0 = b.param(ref_mut_box_ast, O);
            let bv = b.op(e, OpKind::Deref(p0), box_ast, O);
            let raw = b.op(
                e,
                OpKind::Field {
                    base: bv,
                    variant: None,
                    field: 0,
                },
                ptr_const_ast,
                O,
            );
            let raw_u8 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw,
                    from: ptr_const_ast,
                    to: ptr_mut_u8,
                },
                ptr_mut_u8,
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(101),
                        link_name: s_dealloc_raw,
                    },
                    args: vec![raw_u8],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedDeallocRaw),
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };

        // 4. `unbox_ast(tag: u32) -> AstNode`: builds `Box<AstNode>`, moves `*b` out, shallow-drops
        //    the box via `std_box_ast_drop`, and returns the moved `AstNode` intact.
        let unbox_ast = {
            let mut b = FuncBuilder::new(
                mk_item(5),
                Signature {
                    arguments: vec![u32_ty],
                    result: ast_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let tag = b.param(u32_ty, O);
            let none = b.op(
                e,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                opt_box_ast,
                O,
            );
            let node = b.op(
                e,
                OpKind::Aggregate {
                    ty: ast_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![tag, none],
                },
                ast_ty,
                O,
            );
            let raw = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(100),
                        link_name: s_box_new,
                    },
                    args: vec![node],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                ptr_mut_ast,
                O,
            );
            let bx = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: raw,
                    from: ptr_mut_ast,
                    to: box_ast,
                },
                box_ast,
                O,
            );
            let moved = b.op(e, OpKind::Deref(bx), ast_ty, O);
            let c0 = b.cell(box_ast, true, O);
            b.effect(e, OpKind::CellAlloc(c0), O);
            b.effect(e, OpKind::CellStore { cell: c0, v: bx }, O);
            let r_box = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c0),
                    path: Vec::new(),
                    mutable: true,
                },
                ref_mut_box_ast,
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(4),
                        link_name: s_std_box_drop,
                    },
                    args: vec![r_box],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(e, RTerm::Return(Some(moved)));
            b.finish()
        };

        // 5. `drop_leaf_direct(tag: u32, opt_leaf: Option<Box<LeafDrop>>)`: non-recursive droppable
        //    `Box<LeafDrop>` and `Option<Box<LeafDrop>>` inline directly to `dg_leaf(b)` without
        //    allocating any `{ $b: [b], $o: 0 }` slot wrapper!
        let drop_leaf_direct = {
            let mut b = FuncBuilder::new(
                mk_item(6),
                Signature {
                    arguments: vec![u32_ty, opt_box_leaf],
                    result: unit_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let tag = b.param(u32_ty, O);
            let opt_l = b.param(opt_box_leaf, O);
            let lv = b.op(
                e,
                OpKind::Aggregate {
                    ty: leaf_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![tag],
                },
                leaf_ty,
                O,
            );
            let raw = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(100),
                        link_name: s_box_new,
                    },
                    args: vec![lv],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                ptr_mut_leaf,
                O,
            );
            let bx = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: raw,
                    from: ptr_mut_leaf,
                    to: box_leaf,
                },
                box_leaf,
                O,
            );
            let c_bx = b.cell(box_leaf, true, O);
            b.effect(e, OpKind::CellAlloc(c_bx), O);
            b.effect(e, OpKind::CellStore { cell: c_bx, v: bx }, O);
            b.effect(
                e,
                OpKind::Drop {
                    root: Root::Cell(c_bx),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: mk_item(7),
                        link_name: s_dg_box_leaf,
                    }),
                },
                O,
            );
            let c_opt = b.cell(opt_box_leaf, true, O);
            b.effect(e, OpKind::CellAlloc(c_opt), O);
            b.effect(
                e,
                OpKind::CellStore {
                    cell: c_opt,
                    v: opt_l,
                },
                O,
            );
            b.effect(
                e,
                OpKind::Drop {
                    root: Root::Cell(c_opt),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: mk_item(8),
                        link_name: s_dg_opt_box_leaf,
                    }),
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };

        let mut drop_glue = host::DropGlueIndex::new();
        drop_glue.insert(ast_ty, "dg_ast".to_owned());
        drop_glue.insert(leaf_ty, "dg_leaf".to_owned());

        let heap = HeapPlan::test_unregistered()
            .with_unboxed_box_types(BTreeSet::from([box_ast, box_leaf]));
        let items = std::collections::BTreeMap::new();
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let vtables = unsize::VtableIndex::new();
        let whole_plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };

        let lower_one = |name: &str, semantic: BodySemantic, func: &Func| -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::new(name.to_owned());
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
                plans: &whole_plans,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid func");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
            jsast::stmt_to_string(&lowered.decl)
        };

        let js_build_and_drop = lower_one(
            "build_and_drop_ast",
            BodySemantic::Ordinary,
            &build_and_drop_ast,
        );
        let js_dg_box_ast = lower_one(
            "dg_box_ast",
            BodySemantic::DropGlue {
                ty: box_ast,
                loop_bound: DropGlueLoop::General,
            },
            &dg_box_ast,
        );
        let js_std_box_drop = lower_one(
            "std_box_ast_drop",
            BodySemantic::StdContainerDrop,
            &std_box_ast_drop,
        );
        let js_unbox_ast = lower_one("unbox_ast", BodySemantic::Ordinary, &unbox_ast);
        let js_drop_leaf = lower_one(
            "drop_leaf_direct",
            BodySemantic::Ordinary,
            &drop_leaf_direct,
        );

        // 1. Recursive `Box<AstNode>` construction via `mires_box_new -> Transmute` must emit zero
        //    slot wrappers for the box values themselves, and `dg_box_ast` must call `dg_ast($p0.$b[$p0.$o])`
        //    directly with zero `std_box_ast_drop` call.
        assert!(
            !js_build_and_drop.contains("mires_box_new")
                && js_build_and_drop.matches("$b: [").count() <= 1,
            "build_and_drop_ast must elide BoxNew slot wrappers for both child and root AstNode:\n{js_build_and_drop}"
        );
        assert!(
            js_dg_box_ast.contains("dg_ast($p0.$b[$p0.$o])")
                && !js_dg_box_ast.contains("std_box_ast_drop"),
            "dg_box_ast must call dg_ast($p0.$b[$p0.$o]) directly:\n{js_dg_box_ast}"
        );
        assert!(
            !js_std_box_drop.contains("scale") && !js_std_box_drop.contains("dealloc"),
            "StdContainerDrop for unboxed Box<AstNode> must lower to empty no-op:\n{js_std_box_drop}"
        );
        // 2. Non-recursive droppable `Box<LeafDrop>` and `Option<Box<LeafDrop>>` must call
        //    `dg_leaf` directly with zero `{ $b: [...], $o: 0 }` wrapper allocations!
        assert!(
            !js_drop_leaf.contains("$b: [")
                && js_drop_leaf.contains("dg_leaf(")
                && !js_drop_leaf.contains("dg_box_leaf")
                && !js_drop_leaf.contains("dg_opt_box_leaf"),
            "non-recursive droppable Box<LeafDrop> / Option<Box<LeafDrop>> must call dg_leaf directly with zero slot wrappers:\n{js_drop_leaf}"
        );

        let script = format!(
            "const assert = require('assert');\n\
             const log = [];\n\
             function dg_ast(node) {{\n\
               log.push('ast:' + node.tag);\n\
               if (node.child !== null) dg_box_ast({{ $b: [node.child], $o: 0 }});\n\
             }}\n\
             function dg_leaf(leaf) {{ log.push('leaf:' + leaf.tag); }}\n\
             {js_std_box_drop}\n\
             {js_dg_box_ast}\n\
             {js_build_and_drop}\n\
             {js_unbox_ast}\n\
             {js_drop_leaf}\n\
             build_and_drop_ast(10, 20);\n\
             assert.deepStrictEqual(log, ['ast:10', 'ast:20']);\n\
             log.length = 0;\n\
             const moved = unbox_ast(77);\n\
             assert.strictEqual(moved.tag, 77);\n\
             assert.strictEqual(moved.child, null);\n\
             assert.deepStrictEqual(log, []);\n\
             drop_leaf_direct(3, null);\n\
             assert.deepStrictEqual(log, ['leaf:3']);\n\
             log.length = 0;\n\
             drop_leaf_direct(4, {{ tag: 5 }});\n\
             assert.deepStrictEqual(log, ['leaf:4', 'leaf:5']);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "Node droppable unboxed Box<AstNode> execution failed:\n{}\nJS:\n{js_build_and_drop}\n{js_dg_box_ast}\n{js_std_box_drop}\n{js_unbox_ast}\n{js_drop_leaf}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests Box::new(closure) -> Box<dyn Trait> slot elision across fused/unfused, tracked/untracked, BlkRegistered/multi-use/non-fresh fail-closed cases, and Node execution"
    )]
    fn box_new_dyn_unsize_elides_slot_fused_unfused_tracked_and_executes_in_node() {
        use std::collections::BTreeSet;

        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm};
        use mires_jsast::jsast;
        use mires_object::index_vec::IndexVec;
        use mires_object::item::JsName;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, CastKind, DefinitionId, FnBody, ItemId,
            Signature, StandardOperation,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            AdtKind, DropKind, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth,
            JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
            StructCandidate, StructMeta, TransparentField, TypeDescriptor, TypeId, TypeKind,
        };
        use mires_object::opts::Profile;

        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::{HeapPlan, TypedHeapMode};
        use crate::lower::js::{host, unsize};
        use crate::lower::LowerInput;

        const O: OriginId = OriginId(0);
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let mut interns = Interns::new();
        let s_box_new = interns.intern_str("mires_box_new");
        let s_ptr_field = interns.intern_str("ptr");
        let s_side = interns.intern_str("side_effect");

        let u32_ty = TypeId(1);
        let closure_ty = TypeId(2);
        let raw_mut_closure = TypeId(3);
        let raw_const_closure = TypeId(4);
        let box_closure = TypeId(5);
        let dyn_trait = TypeId(6);
        let raw_const_dyn = TypeId(7);
        let box_dyn = TypeId(8);
        let pair_ret = TypeId(9);

        let principal = Some(DefinitionId {
            crate_id: 2,
            local_hash: 777,
        });

        let mut u32_js = JsFacts::plain(u32_ty);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: u32_js,
        });
        let mut cl_js = JsFacts::plain(closure_ty);
        cl_js.is_indirect = true;
        cl_js.needs_clone = true;
        cl_js.shape = JsShape::PositionalFields(IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: u32_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: u32_ty,
                offset: 4,
            },
        ]));
        interns.intern_type(TypeDescriptor {
            id: closure_ty,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                upvars: vec![u32_ty, u32_ty],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, align4).with_drop(DropKind::Own),
            js: cl_js,
        });
        for (id, mutable) in [(raw_mut_closure, true), (raw_const_closure, false)] {
            let mut rjs = JsFacts::plain(id);
            rjs.shape = JsShape::Pointer(PointerForm::Slot);
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: closure_ty,
                    mutable,
                },
                layout: LayoutFacts::sized(4, align4),
                js: rjs,
            });
        }
        let mut box_cl_js = JsFacts::plain(box_closure);
        box_cl_js.peeled = raw_const_closure;
        box_cl_js.transparent = Some(TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: raw_const_closure,
        });
        box_cl_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(TypeDescriptor {
            id: box_closure,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 5,
                },
                args: vec![closure_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_ptr_field,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_ptr_field),
                        ty: raw_const_closure,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Own),
            js: box_cl_js,
        });
        interns.intern_type(TypeDescriptor {
            id: dyn_trait,
            name: None,
            kind: TypeKind::Dynamic {
                principal: principal.map(mires_object::jir::semantic::TraitRefKey::non_generic),
                auto: vec![],
            },
            layout: LayoutFacts::unsized_layout(0, align4),
            js: JsFacts::plain(dyn_trait),
        });
        let mut rcd_js = JsFacts::plain(raw_const_dyn);
        rcd_js.shape = JsShape::Pointer(PointerForm::FatDyn);
        interns.intern_type(TypeDescriptor {
            id: raw_const_dyn,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: dyn_trait,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align4),
            js: rcd_js,
        });
        let mut box_dyn_js = JsFacts::plain(box_dyn);
        box_dyn_js.peeled = raw_const_dyn;
        box_dyn_js.transparent = Some(TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: raw_const_dyn,
        });
        box_dyn_js.shape = JsShape::Pointer(PointerForm::FatDyn);
        interns.intern_type(TypeDescriptor {
            id: box_dyn,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 8,
                },
                args: vec![dyn_trait],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_ptr_field,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_ptr_field),
                        ty: raw_const_dyn,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, align4).with_drop(DropKind::Own),
            js: box_dyn_js,
        });
        let mut pair_js = JsFacts::plain(pair_ret);
        pair_js.is_indirect = true;
        pair_js.shape = JsShape::PositionalFields(IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: box_dyn,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: raw_mut_closure,
                offset: 8,
            },
        ]));
        interns.intern_type(TypeDescriptor {
            id: pair_ret,
            name: None,
            kind: TypeKind::Tuple(vec![box_dyn, raw_mut_closure]),
            layout: LayoutFacts::sized(12, align4),
            js: pair_js,
        });

        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };

        #[derive(Clone, Copy)]
        enum Case {
            FusedUntracked,
            FusedTrackedFresh,
            UnfusedTrackedFresh,
            BlkRegistered,
            TrackedNonFreshParam,
            MultiUseBoxNew,
        }

        let lower_case = |case: Case| -> String {
            let (args, res_ty) = match case {
                Case::TrackedNonFreshParam => (vec![closure_ty], box_dyn),
                Case::MultiUseBoxNew => (vec![u32_ty, u32_ty], pair_ret),
                _ => (vec![u32_ty, u32_ty], box_dyn),
            };
            let sig = Signature {
                arguments: args.clone(),
                result: res_ty,
                abi: AbiSignature {
                    parameters: args.len() as u16,
                    ..Default::default()
                },
            };
            let mut b = FuncBuilder::new(mk_item(1), sig.clone());
            let bb0 = FuncBuilder::ENTRY;
            let cl_val = match case {
                Case::TrackedNonFreshParam => b.param(closure_ty, O),
                _ => {
                    let a = b.param(u32_ty, O);
                    let c = b.param(u32_ty, O);
                    b.op(
                        bb0,
                        OpKind::Aggregate {
                            ty: closure_ty,
                            variant: 0,
                            active_field: None,
                            fields: vec![a, c],
                        },
                        closure_ty,
                        O,
                    )
                }
            };
            // Real rustc MIR shape: `mires_box_new(cl) -> *mut Closure` -> `Transmute -> Box<Closure>`
            // -> `PointerCoercion -> Box<dyn Trait>`.
            let raw_box = b.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(10),
                        link_name: s_box_new,
                    },
                    args: vec![cl_val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                raw_mut_closure,
                O,
            );
            let cast_bb = if matches!(case, Case::UnfusedTrackedFresh) {
                // Force `raw_box` to be non-inline (unfused local) by inserting a barrier call
                // between `BoxNew` and `Transmute`/`PointerCoercion`.
                let bb1 = b.block();
                b.effect(
                    bb0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(11),
                            link_name: s_side,
                        },
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    O,
                );
                b.terminate(
                    bb0,
                    RTerm::Goto(mires_jir_ssa::repr::BlockTarget {
                        block: bb1,
                        args: vec![],
                    }),
                );
                bb1
            } else {
                bb0
            };
            let typed_box = b.op(
                cast_bb,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: raw_box,
                    from: raw_mut_closure,
                    to: box_closure,
                },
                box_closure,
                O,
            );
            let fat = b.op(
                cast_bb,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: typed_box,
                    from: box_closure,
                    to: box_dyn,
                },
                box_dyn,
                O,
            );
            if matches!(case, Case::MultiUseBoxNew) {
                let ret = b.op(
                    cast_bb,
                    OpKind::Aggregate {
                        ty: pair_ret,
                        variant: 0,
                        active_field: None,
                        fields: vec![fat, raw_box],
                    },
                    pair_ret,
                    O,
                );
                b.terminate(cast_bb, RTerm::Return(Some(ret)));
            } else {
                b.terminate(cast_bb, RTerm::Return(Some(fat)));
            }
            let func = b.finish();

            let mut heap = match case {
                Case::BlkRegistered => {
                    HeapPlan::default().with_typed_heap_mode(TypedHeapMode::BlkRegistered)
                }
                _ => HeapPlan::test_unregistered(),
            };
            if matches!(
                case,
                Case::FusedTrackedFresh | Case::UnfusedTrackedFresh | Case::TrackedNonFreshParam
            ) {
                heap = heap.with_boxed_non_adt_keys(crate::analysis::heap::TrackedSet::Exact(
                    BTreeSet::from([crate::analysis::heap::NonAdtBoxKey::Closure(DefinitionId {
                        crate_id: 1,
                        local_hash: 2,
                    })]),
                ));
            }
            let mut vtables = unsize::VtableIndex::new();
            vtables.insert(
                (
                    closure_ty,
                    principal.map(mires_object::jir::semantic::TraitRefKey::non_generic),
                ),
                "vt_closure".to_owned(),
            );
            let items = std::collections::BTreeMap::new();
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: sig,
            });
            let fn_name = match case {
                Case::FusedUntracked => "mk_fused_untracked",
                Case::FusedTrackedFresh => "mk_fused_tracked",
                Case::UnfusedTrackedFresh => "mk_unfused_tracked",
                Case::BlkRegistered => "mk_blk_reg",
                Case::TrackedNonFreshParam => "mk_tracked_param",
                Case::MultiUseBoxNew => "mk_multi_use",
            };
            let js_name = JsName::new(fn_name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let opts = crate::opts::Opts::default()
                .with_optimizer(crate::opts::OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let whole_plans = crate::lower::WholeProgramPlans {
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
                plans: &whole_plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid func");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
            jsast::stmt_to_string(&lowered.decl)
        };

        let js_fused_untracked = lower_case(Case::FusedUntracked);
        let js_fused_tracked = lower_case(Case::FusedTrackedFresh);
        let js_unfused_tracked = lower_case(Case::UnfusedTrackedFresh);
        let js_blk_reg = lower_case(Case::BlkRegistered);
        let js_tracked_param = lower_case(Case::TrackedNonFreshParam);
        let js_multi_use = lower_case(Case::MultiUseBoxNew);

        for (label, js) in [
            ("fused untracked", &js_fused_untracked),
            ("fused tracked fresh", &js_fused_tracked),
            ("unfused tracked fresh", &js_unfused_tracked),
        ] {
            assert!(
                !js.contains("t_box_new_tracked")
                    && !js.contains("$b:")
                    && !js.contains(".$b[")
                    && js.contains("$p:")
                    && js.contains("$m: vt_closure"),
                "{label} Box::new -> Box<dyn Trait> must elide slot allocation:\n{js}"
            );
        }
        assert!(
            js_blk_reg.contains("t_box_new_blk"),
            "BlkRegistered mode must NOT elide BoxNew:\n{js_blk_reg}"
        );
        assert!(
            js_tracked_param.contains("t_box_new_tracked"),
            "tracked BoxNew with non-fresh param must fail closed to t_box_new_tracked:\n{js_tracked_param}"
        );
        assert!(
            js_multi_use.contains("$b:"),
            "multi-use BoxNew must NOT elide slot allocation:\n{js_multi_use}"
        );

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             const log = [];\n\
             const _boxes = new WeakMap();\n\
             const __rt = {{\n\
               box(v) {{\n\
                 let s = _boxes.get(v);\n\
                 if (!s) {{ s = {{ $b: [v], $o: 0 }}; _boxes.set(v, s); }}\n\
                 return s;\n\
               }},\n\
               unref(p) {{ return (p && typeof p === 'object' && !('$b' in p)) ? __rt.box(p) : p; }},\n\
             }};\n\
             function side_effect() {{ log.push('side'); }}\n\
             const vt_closure = [\n\
               (self) => {{ log.push('drop:' + self[0] + ',' + self[1]); }},\n\
               8,\n\
               4,\n\
               (self, x) => self[0] + self[1] + x,\n\
               (boxSlot) => {{ const cl = boxSlot.$b[boxSlot.$o]; return cl[0] * cl[1]; }},\n\
             ];\n\
             {js_fused_untracked}\n\
             {js_fused_tracked}\n\
             {js_unfused_tracked}\n\
             const d1 = mk_fused_untracked(3, 4);\n\
             assert.strictEqual(d1.$m[3](d1.$p, 10), 17);\n\
             d1.$m[0](d1.$p);\n\
             const d2 = mk_fused_tracked(5, 6);\n\
             assert.strictEqual(d2.$m[3](d2.$p, 1), 12);\n\
             assert.strictEqual(d2.$m[4](__rt.unref(d2.$p)), 30);\n\
             assert.strictEqual(__rt.unref(d2.$p), __rt.unref(d2.$p));\n\
             d2.$m[0](d2.$p);\n\
             const d3 = mk_unfused_tracked(7, 8);\n\
             assert.strictEqual(d3.$m[3](d3.$p, 2), 17);\n\
             d3.$m[0](d3.$p);\n\
             assert.deepStrictEqual(log, ['drop:3,4', 'drop:5,6', 'side', 'drop:7,8']);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "Node Box::new -> Box<dyn Trait> elision test failed:\n{}\n{}\n{}\n{}",
            String::from_utf8_lossy(&out.stderr),
            js_fused_untracked,
            js_fused_tracked,
            js_unfused_tracked,
        );
    }

    struct RcSliceEnumFixture {
        interns: Interns,
        hook_sym: mires_object::jir::interns::StrId,
        t_usize: TypeId,
        rc_inner_def: DefinitionId,
        ptr_side_u8: TypeId,
        ptr_side_tag: TypeId,
        ptr_wide_u16: TypeId,
        ptr_wide_u32: TypeId,
        ptr_bool: TypeId,
    }

    fn build_rc_slice_enum_fixture() -> RcSliceEnumFixture {
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, FieldIdx, IntWidth, JsShape, NominalAbi,
            PinnedBoundary, SpecializedEnumRepr, StructMeta, TransparentField, VariantDescriptor,
            WireEnumRepr,
        };

        let mut interns = Interns::new();
        let hook_sym = interns.intern_str("rc_alloc_hook");
        let s_north = interns.intern_str("North");
        let s_south = interns.intern_str("South");
        let s_east = interns.intern_str("East");
        let s_strong = interns.intern_str("strong");
        let s_weak = interns.intern_str("weak");
        let s_value = interns.intern_str("value");
        let s_rc_inner = interns.intern_str("RcInner");

        let align1 = std::num::NonZeroU64::new(1).expect("align 1");
        let align2 = std::num::NonZeroU64::new(2).expect("align 2");
        let align4 = std::num::NonZeroU64::new(4).expect("align 4");
        let (t_usize, t_bool, t_side_u8, t_side_tag, t_wide_u16, t_wide_u32) = (
            TypeId(1),
            TypeId(2),
            TypeId(3),
            TypeId(4),
            TypeId(5),
            TypeId(6),
        );

        interns.types.insert(mk_desc(
            t_usize.0,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns
            .types
            .insert(mk_desc(t_bool.0, TypeKind::Bool, 1, false));

        let mut add_enum = |id: TypeId, local_hash: u64, size: u64, width: IntWidth, int_tag| {
            let mut d = mk_desc(
                id.0,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_north,
                                fields: IndexVec::new(),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: s_south,
                                fields: IndexVec::new(),
                                logical_discr: 1,
                            },
                            VariantDescriptor {
                                name: s_east,
                                fields: IndexVec::new(),
                                logical_discr: 2,
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(width),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                size,
                false,
            );
            d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: true });
            interns.types.insert(d);
            if int_tag {
                interns
                    .types
                    .set_specialized_enum_repr(id, SpecializedEnumRepr::IntTag { fieldless: true });
            }
        };
        add_enum(t_side_u8, 10, 1, IntWidth::W8, true);
        add_enum(t_side_tag, 11, 1, IntWidth::W8, false);
        add_enum(t_wide_u16, 12, 2, IntWidth::W16, true);
        add_enum(t_wide_u32, 13, 4, IntWidth::W32, true);

        let rc_inner_def = DefinitionId {
            crate_id: 1,
            local_hash: 700,
        };
        let mut next_id = 20u128;
        let mut add_ptr = |elem_ty: TypeId, elem_align: std::num::NonZeroU64| -> TypeId {
            let (slice_ty, inner_ty, ptr_ty) =
                (TypeId(next_id), TypeId(next_id + 1), TypeId(next_id + 2));
            next_id += 3;
            let mut sl = mk_desc(slice_ty.0, TypeKind::Slice(elem_ty), 0, false);
            sl.layout = LayoutFacts::unsized_layout(0, elem_align);
            interns.types.insert(sl);

            let mut inner = mk_desc(
                inner_ty.0,
                TypeKind::Adt {
                    def: rc_inner_def,
                    args: vec![slice_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_rc_inner,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_strong),
                                ty: t_usize,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_weak),
                                ty: t_usize,
                                offset: 4,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_value),
                                ty: slice_ty,
                                offset: 8,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                8,
                true,
            );
            inner.layout = LayoutFacts::unsized_layout(8, align4);
            inner.js.shape = JsShape::UnsizedTail(TransparentField {
                field: FieldIdx(2),
                ty: slice_ty,
            });
            interns.types.insert(inner);

            let mut ptr = mk_desc(
                ptr_ty.0,
                TypeKind::RawPointer {
                    pointee: inner_ty,
                    mutable: true,
                },
                8,
                false,
            );
            ptr.js.shape = JsShape::Pointer(PointerForm::FatTail);
            interns.types.insert(ptr);
            ptr_ty
        };

        let ptr_side_u8 = add_ptr(t_side_u8, align1);
        let ptr_side_tag = add_ptr(t_side_tag, align1);
        let ptr_wide_u16 = add_ptr(t_wide_u16, align2);
        let ptr_wide_u32 = add_ptr(t_wide_u32, align4);
        let ptr_bool = add_ptr(t_bool, align1);

        RcSliceEnumFixture {
            interns,
            hook_sym,
            t_usize,
            rc_inner_def,
            ptr_side_u8,
            ptr_side_tag,
            ptr_wide_u16,
            ptr_wide_u32,
            ptr_bool,
        }
    }

    #[test]
    fn rc_and_arc_alloc_slice_lower_fieldless_enums_and_bool() {
        use crate::analysis::heap::{TrackedSet, TypedHeapMode};

        let fx = build_rc_slice_enum_fixture();
        let lower_alloc = |ptr_ty: TypeId, std_op: StandardOperation, heap: &HeapPlan| -> String {
            let hook_item = mk_item(50);
            let mut items = host::ItemIndex::new();
            items.insert(
                hook_item,
                host::ItemEntry {
                    name: "rc_alloc_hook".to_owned(),
                    params: Some(1),
                    result: Some(ptr_ty),
                    arguments: vec![fx.t_usize],
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: Some(std_op),
                },
            );
            let mut values: IndexVec<ValueId, ValueDef> = IndexVec::new();
            let v_len = values.push(mk_val(fx.t_usize));
            let v_res = values.push(mk_val(ptr_ty));
            let func = Func {
                item: mk_item(51),
                sig: Signature {
                    arguments: vec![fx.t_usize],
                    result: ptr_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
                cells: IndexVec::new(),
                values,
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![v_len],
                    plain_ops: vec![Op {
                        result: Some(v_res),
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: hook_item,
                                link_name: fx.hook_sym,
                            },
                            args: vec![v_len],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(std_op),
                        },
                        origin: OriginId(0),
                    }],
                    term: RTerm::Return(Some(v_res)),
                }]),
            };
            lower_with(&fx.interns, &func, heap, &items, NestedClone::default())
        };

        let unreg = HeapPlan::test_unregistered();
        let js_rc_side_u8 = lower_alloc(fx.ptr_side_u8, StandardOperation::RcAllocSlice, &unreg);
        let js_arc_side_u8 = lower_alloc(fx.ptr_side_u8, StandardOperation::ArcAllocSlice, &unreg);
        let js_rc_side_tag = lower_alloc(fx.ptr_side_tag, StandardOperation::RcAllocSlice, &unreg);
        let js_rc_u16 = lower_alloc(fx.ptr_wide_u16, StandardOperation::RcAllocSlice, &unreg);
        let js_rc_u32 = lower_alloc(fx.ptr_wide_u32, StandardOperation::RcAllocSlice, &unreg);
        let js_rc_bool = lower_alloc(fx.ptr_bool, StandardOperation::RcAllocSlice, &unreg);

        assert!(
            js_rc_side_u8.contains("new Uint8Array(") && !js_rc_side_u8.contains("rc_alloc_hook"),
            "Rc<[Side]> (IntTag u8) must allocate Uint8Array tail under header record:\n{js_rc_side_u8}"
        );
        assert!(
            js_arc_side_u8.contains("new Uint8Array(") && !js_arc_side_u8.contains("rc_alloc_hook"),
            "Arc<[Side]> (IntTag u8) must allocate Uint8Array tail under header record:\n{js_arc_side_u8}"
        );
        assert!(
            js_rc_u16.contains("new Uint16Array(") && !js_rc_u16.contains("rc_alloc_hook"),
            "Rc<[WideU16]> must allocate Uint16Array tail:\n{js_rc_u16}"
        );
        assert!(
            js_rc_u32.contains("new Uint32Array(") && !js_rc_u32.contains("rc_alloc_hook"),
            "Rc<[WideU32]> must allocate Uint32Array tail:\n{js_rc_u32}"
        );
        assert!(
            js_rc_side_tag.contains("new Array(")
                && !js_rc_side_tag.contains("Uint8Array")
                && !js_rc_side_tag.contains("rc_alloc_hook"),
            "Rc<[Side]> (WireTag dev) must allocate JS Array tail:\n{js_rc_side_tag}"
        );
        assert!(
            js_rc_bool.contains("new Array(")
                && !js_rc_bool.contains("Uint8Array")
                && !js_rc_bool.contains("rc_alloc_hook"),
            "Rc<[bool]> must allocate JS Array tail:\n{js_rc_bool}"
        );

        let tracked = HeapPlan::test_unregistered()
            .with_boxed_defs(TrackedSet::Exact(BTreeSet::from([fx.rc_inner_def])));
        let js_tracked = lower_alloc(fx.ptr_side_u8, StandardOperation::RcAllocSlice, &tracked);
        assert!(
            js_tracked.contains("__rt.t_box_new_tracked("),
            "tracked RcInner<[Side]> must register record in _boxes:\n{js_tracked}"
        );

        let blk_reg = HeapPlan::default().with_typed_heap_mode(TypedHeapMode::BlkRegistered);
        let js_blk = lower_alloc(fx.ptr_side_u8, StandardOperation::RcAllocSlice, &blk_reg);
        assert!(
            js_blk.contains("rc_alloc_hook("),
            "BlkRegistered must decline RcAllocSlice to retype_rc hook:\n{js_blk}"
        );

        let rc_retyped = HeapPlan::test_unregistered().with_rc_retype_reachable(true);
        let js_retyped = lower_alloc(fx.ptr_side_u8, StandardOperation::RcAllocSlice, &rc_retyped);
        assert!(
            js_retyped.contains("rc_alloc_hook("),
            "rc_retyped must decline RcAllocSlice to retype_rc hook:\n{js_retyped}"
        );

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             const allocU8 = (() => {{ {js_rc_side_u8}\n return test_fn; }})();\n\
             const allocTag = (() => {{ {js_rc_side_tag}\n return test_fn; }})();\n\
             const allocBool = (() => {{ {js_rc_bool}\n return test_fn; }})();\n\
             const r1 = allocU8(3);\n\
             assert.strictEqual(r1.$m, 3);\n\
             const hdr1 = r1.$p.$b[r1.$p.$o];\n\
             assert.strictEqual(hdr1.strong, 1);\n\
             assert.strictEqual(hdr1.weak, 1);\n\
             assert.ok(hdr1.value instanceof Uint8Array && hdr1.value.length === 3);\n\
             hdr1.value[0] = 0; hdr1.value[1] = 1; hdr1.value[2] = 2;\n\
             hdr1.strong += 1;\n\
             assert.strictEqual(hdr1.strong, 2);\n\
             assert.strictEqual(hdr1.weak, 1);\n\
             assert.deepStrictEqual(Array.from(hdr1.value), [0, 1, 2]);\n\
             const r2 = allocTag(2);\n\
             const hdr2 = r2.$p.$b[r2.$p.$o];\n\
             assert.ok(Array.isArray(hdr2.value) && hdr2.value.length === 2);\n\
             hdr2.value[0] = 'North'; hdr2.value[1] = 'East';\n\
             assert.strictEqual(hdr2.strong, 1);\n\
             assert.strictEqual(hdr2.weak, 1);\n\
             const r3 = allocBool(2);\n\
             const hdr3 = r3.$p.$b[r3.$p.$o];\n\
             assert.ok(Array.isArray(hdr3.value) && hdr3.value.length === 2);\n\
             hdr3.value[0] = false; hdr3.value[1] = true;\n\
             assert.strictEqual(hdr3.weak, 1);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "Node Rc<[FieldlessEnum]> / Rc<[bool]> lowering test failed:\n{}\n{}\n{}\n{}",
            String::from_utf8_lossy(&out.stderr),
            js_rc_side_u8,
            js_rc_side_tag,
            js_rc_bool,
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Node execution test for ElaborateBoxDerefs Field(0)->Transmute->Deref/StoreThrough on unboxed Box<AstNode>"
    )]
    fn node_exec_unboxed_box_elaborate_box_derefs_field_transmute_deref_and_store_through() {
        use mires_jir_ssa::repr::{FuncBuilder, Proj, Root};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, CastKind, DefinitionId, FnBody, ItemId,
            Signature, StandardOperation,
        };
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntWidth, JsFacts,
            JsShape, LayoutFacts, NominalAbi, PinnedBoundary, StructCandidate, StructMeta,
            TransparentField, TypeDescriptor, TypeId, TypeKind,
        };
        use mires_object::opts::Profile;
        use std::collections::BTreeSet;
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let s_node = interns.intern_str("AstNode");
        let s_tag = interns.intern_str("tag");
        let s_val = interns.intern_str("val");
        let s_ptr = interns.intern_str("pointer");
        let s_nonnull = interns.intern_str("NonNull");
        let s_unique = interns.intern_str("Unique");
        let s_box = interns.intern_str("Box");
        let s_box_new = interns.intern_str("mires_box_new_node");

        let t_u32 = TypeId(1);
        let t_node = TypeId(2);
        let t_const_node = TypeId(3);
        let t_mut_node = TypeId(4);
        let t_pat_const_node = TypeId(5);
        let t_nonnull_node = TypeId(6);
        let t_unique_node = TypeId(7);
        let t_box_node = TypeId(8);
        let t_ref_u32 = TypeId(9);
        let t_ref_box_node = TypeId(10);
        let t_ref_unique_node = TypeId(11);

        let nz4 = NonZeroU64::new(4).expect("nz");
        let nz8 = NonZeroU64::new(8).expect("nz");
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Int(mires_object::jir::types::IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_u32)
            },
        });
        let mut node_fields = IndexVec::new();
        node_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_tag),
            ty: t_u32,
            offset: 0,
        });
        node_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_val),
            ty: t_u32,
            offset: 4,
        });
        interns.types.insert(TypeDescriptor {
            id: t_node,
            name: Some(s_node),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 801,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: node_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Plain,
                ..JsFacts::plain(t_node)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_node,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_node,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(t_const_node),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_node,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_node,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(t_mut_node),
        });
        interns.types.insert(TypeDescriptor {
            id: t_pat_const_node,
            name: None,
            kind: TypeKind::Pattern(t_const_node),
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts {
                peeled: t_const_node,
                ..JsFacts::plain(t_pat_const_node)
            },
        });
        let mut nn_fields = IndexVec::new();
        nn_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_ptr),
            ty: t_pat_const_node,
            offset: 0,
        });
        interns.types.insert(TypeDescriptor {
            id: t_nonnull_node,
            name: Some(s_nonnull),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 802,
                },
                args: vec![t_node],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_nonnull,
                    fields: nn_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts {
                peeled: t_const_node,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_pat_const_node,
                }),
                ..JsFacts::plain(t_nonnull_node)
            },
        });
        let mut uniq_fields = IndexVec::new();
        uniq_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_ptr),
            ty: t_nonnull_node,
            offset: 0,
        });
        interns.types.insert(TypeDescriptor {
            id: t_unique_node,
            name: Some(s_unique),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 803,
                },
                args: vec![t_node],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_unique,
                    fields: uniq_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts {
                peeled: t_const_node,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_nonnull_node,
                }),
                ..JsFacts::plain(t_unique_node)
            },
        });
        let mut box_fields = IndexVec::new();
        box_fields.push(FieldDescriptor {
            key: FieldKey::Index(0),
            ty: t_unique_node,
            offset: 0,
        });
        interns.types.insert(TypeDescriptor {
            id: t_box_node,
            name: Some(s_box),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 804,
                },
                args: vec![t_node],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: box_fields,
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts {
                peeled: t_const_node,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_unique_node,
                }),
                ..JsFacts::plain(t_box_node)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_u32,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_u32,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(t_ref_u32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_box_node,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_box_node,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(t_ref_box_node),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_unique_node,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_unique_node,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(t_ref_unique_node),
        });

        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: 0,
        };
        const O: OriginId = OriginId(0);

        // Function 1: `Box::new(AstNode { tag, val }) -> Field(box, 0) -> Transmute(*mut AstNode)
        // -> read initial tag via BorrowView([Deref, Field(0)]) -> StoreThrough(new_node) ->
        // read updated val via Field(box, 0) -> Transmute(*const AstNode) -> BorrowView([Deref, Field(1)])`.
        let func_read_write = {
            let mut b = FuncBuilder::new(
                mk_item(900),
                Signature {
                    arguments: vec![t_u32, t_u32, t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_tag = b.param(t_u32, O);
            let p_val = b.param(t_u32, O);
            let p_new_val = b.param(t_u32, O);
            let node1 = b.op(
                e,
                OpKind::Aggregate {
                    ty: t_node,
                    variant: 0,
                    active_field: None,
                    fields: vec![p_tag, p_val],
                },
                t_node,
                O,
            );
            let bx = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(901),
                        link_name: s_box_new,
                    },
                    args: vec![node1],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                t_box_node,
                O,
            );
            let u1 = b.op(
                e,
                OpKind::Field {
                    base: bx,
                    variant: None,
                    field: 0,
                },
                t_unique_node,
                O,
            );
            let p_mut = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: u1,
                    from: t_unique_node,
                    to: t_mut_node,
                },
                t_mut_node,
                O,
            );
            let r_tag = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p_mut),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: t_u32,
                        },
                    ],
                    mutable: false,
                },
                t_ref_u32,
                O,
            );
            let old_tag = b.op(e, OpKind::Deref(r_tag), t_u32, O);
            let node2 = b.op(
                e,
                OpKind::Aggregate {
                    ty: t_node,
                    variant: 0,
                    active_field: None,
                    fields: vec![old_tag, p_new_val],
                },
                t_node,
                O,
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: p_mut,
                    v: node2,
                },
                O,
            );
            let u2 = b.op(
                e,
                OpKind::Field {
                    base: bx,
                    variant: None,
                    field: 0,
                },
                t_unique_node,
                O,
            );
            let p_const = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: u2,
                    from: t_unique_node,
                    to: t_const_node,
                },
                t_const_node,
                O,
            );
            let r_val = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p_const),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: t_u32,
                        },
                    ],
                    mutable: false,
                },
                t_ref_u32,
                O,
            );
            let updated_val = b.op(e, OpKind::Deref(r_val), t_u32, O);
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: mires_object::jir::semantic::BinaryOp::Add,
                    l: old_tag,
                    r: updated_val,
                    ty: t_u32,
                },
                t_u32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(sum)));
            b.finish()
        };

        // Function 2: takes `&Box<AstNode>` and reads `(*ref_box).0` via
        // `BorrowView([Deref, Field(0)]) -> Deref -> Transmute(*const AstNode) -> Deref -> Field(1)`.
        let func_ref_box = {
            let mut b = FuncBuilder::new(
                mk_item(902),
                Signature {
                    arguments: vec![t_ref_box_node],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_ref_box = b.param(t_ref_box_node, O);
            let r_u = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p_ref_box),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: t_unique_node,
                        },
                    ],
                    mutable: false,
                },
                t_ref_unique_node,
                O,
            );
            let u = b.op(e, OpKind::Deref(r_u), t_unique_node, O);
            let ptr = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: u,
                    from: t_unique_node,
                    to: t_const_node,
                },
                t_const_node,
                O,
            );
            let loaded = b.op(e, OpKind::Deref(ptr), t_node, O);
            let val = b.op(
                e,
                OpKind::Field {
                    base: loaded,
                    variant: None,
                    field: 1,
                },
                t_u32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(val)));
            b.finish()
        };

        let drop_glue = host::DropGlueIndex::new();
        let heap =
            HeapPlan::test_unregistered().with_unboxed_box_types(BTreeSet::from([t_box_node]));
        let items = std::collections::BTreeMap::new();
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let vtables = unsize::VtableIndex::new();
        let whole_plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };

        let lower_one = |name: &str, func: &Func| -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::new(name.to_owned());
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
                plans: &whole_plans,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid func");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
            jsast::stmt_to_string(&lowered.decl)
        };

        let js_rw = lower_one("rw_elaborated_box", &func_read_write);
        let js_ref = lower_one("read_ref_box", &func_ref_box);
        assert!(
            !js_rw.contains("$b") && !js_rw.contains("$o") && !js_rw.contains("mires_box_new"),
            "ElaborateBoxDerefs on unboxed Box<AstNode> must emit zero slot derefs or BoxNew wrappers:\n{js_rw}"
        );
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             {js_rw}\n\
             {js_ref}\n\
             assert.strictEqual(rw_elaborated_box(10, 20, 35), 45);\n\
             assert.strictEqual(read_ref_box({{ $b: [{{ tag: 7, val: 99 }}], $o: 0 }}), 99);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "Node ElaborateBoxDerefs unboxed Box<AstNode> test failed:\n{}\n{js_rw}\n{js_ref}",
            String::from_utf8_lossy(&out.stderr),
        );
    }
}
