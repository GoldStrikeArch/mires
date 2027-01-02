//! Calls and drops.
//!
//! # The calling convention
//!
//! Every function takes its MIR arguments as positional JavaScript parameters in MIR order and
//! returns its return local. Two things sit beside that:
//!
//! * a `"rust-call"` callee (a closure body, an `Fn*` shim) takes the elements of its argument
//!   tuple as separate parameters. The **encoder** splats the caller side
//!   (`backend/src/jir/encode/call.rs`) exactly as it flattens the callee side into
//!   [`AbiSignature::parameters`], so a JIR-R call's arguments and its callee's parameters line up
//!   one to one and nothing here has to know the call site's Rust ABI;
//! * a `#[track_caller]` callee takes the caller's `Location` as a trailing argument. Which
//!   `Location` is the JIR-S call's to say: `track_caller: Some(fact)` is a concrete call site to
//!   spell as a constant, and `None` inside a `#[track_caller]` body means the body forwards its
//!   own [`CALLER_LOCATION_PARAM`] — a distinction only the callee's own ABI can make, which is
//!   what the driver's item index ([`super::host::ItemIndex`]) is consulted for.
//!
//! # Statements around an expression
//!
//! A call is an expression, but two of the shapes here need statements to run first: a virtual
//! call reads its receiver three times and so binds it to a temporary, and a native intrinsic
//! lowering may need a loop. [`Lowered`] is that pair, and `emit.rs` splices the statements in
//! before the assignment to the result. A value the plan inlined has no statement position of its
//! own, so a lowering that needs one there is either folded into a comma expression (when every
//! statement is an assignment) or declined.

pub(crate) mod native_rc;
mod native_string;
pub(in crate::lower::js) mod native_vec;
mod slice_ops;
pub(crate) mod str_ops;
pub(in crate::lower::js) mod typed_heap;

#[cfg(test)]
mod tests;

use std::collections::BTreeSet;

use crate::jir::decline::OpClass;
use crate::plan::rc_cell::{
    build_rc_same_alloc_expr, build_rc_slice_copy_stmts, rc_counted_dec_expr, rc_counted_inc_expr,
    rc_counted_ref_to_v, wrap_rc_target, RcCellInlineOp, RcCountedDetail, RcMakeMutClone,
    RcPayloadKind,
};
use mires_jir_ssa::repr::{Dominators, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use mires_jsast::jsast::{self, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::jir::interns::StrId;
use mires_object::jir::origin::CallerLocation;
use mires_object::jir::semantic::{
    CallSemantic, CastKind, ConstTree, DropGlue, GlobalReference, ItemId, StandardOperation,
    UnaryOp,
};
use mires_runtime::rt_helper::ShimHelper;

use super::ptr::sequenced;
use super::{decline, emit, host, intrinsics, shim_call, value, JsCx, Res, CALLER_LOCATION_PARAM};

pub(super) use native_vec::resolve_vec_call_target;

/// Whether `expr` is an object literal (or nested ternary of object literals) that can absorb
/// an intrusive `$rc: 1` property directly at position 0 without colliding with existing keys.
fn can_prepend_intrusive_rc_to_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Object(entries) => !entries.iter().any(|(k, _)| k == "$rc" || k == "__proto__"),
        Expr::Cond(_, then_expr, else_expr) => {
            can_prepend_intrusive_rc_to_expr(then_expr)
                && can_prepend_intrusive_rc_to_expr(else_expr)
        }
        _ => false,
    }
}

fn prepend_intrusive_rc_to_expr(expr: &mut Expr) {
    match expr {
        Expr::Object(entries) => {
            entries.insert(0, (jsast::PropKey::from_raw("$rc"), jsast::num(1)));
        }
        Expr::Cond(_, then_expr, else_expr) => {
            prepend_intrusive_rc_to_expr(then_expr);
            prepend_intrusive_rc_to_expr(else_expr);
        }
        _ => unreachable!("guarded by can_prepend_intrusive_rc_to_expr"),
    }
}

/// The vtable slot holding the drop glue.
pub const VTABLE_DROP_SLOT: f64 = 0.0;

struct VirtualCallSite<'a> {
    call_op: Option<&'a Op>,
    slot: u32,
    receiver_ty: crate::jir::types::TypeId,
    arg_values: &'a [ValueId],
    result: Option<ValueId>,
    arguments: Vec<Expr>,
    owned_virtual_receiver: bool,
}

/// What one call-shaped op became: statements that have to run first, and either a value or
/// nothing.
pub enum Lowered {
    /// The statements run, then `1` is the op's value.
    Value(Vec<Stmt>, Expr),
    /// The statements capture a tagged call's scalar result lanes; `1` is its virtual canonical
    /// description and must be cached rather than assigned as a JavaScript object.
    Virtual(Vec<Stmt>, Expr),
    /// The statements run, then `1` is the lowered 64-bit integer `(lo, hi)` pair.
    Pair(Vec<Stmt>, super::i64_pair::I64PairExpr),
    /// The statements are the whole lowering; the op has no value.
    Done(Vec<Stmt>),
}

impl Lowered {
    /// A value with nothing to run before it.
    pub fn value(expr: Expr) -> Lowered {
        Lowered::Value(Vec::new(), expr)
    }

    /// The value of a lowering that needs no statement position, folding a prelude of plain
    /// assignments into a comma expression the way `ptr.rs::sequenced` does.
    pub fn into_expr(self) -> Option<Expr> {
        let (prelude, value) = match self {
            Lowered::Value(prelude, value) | Lowered::Virtual(prelude, value) => (prelude, value),
            Lowered::Pair(..) | Lowered::Done(_) => return None,
        };
        if prelude.is_empty() {
            return Some(value);
        }
        let mut items = Vec::with_capacity(prelude.len() + 1);
        for stmt in prelude {
            match stmt {
                Stmt::ExprStmt(expr) => items.push(expr),
                _ => return None,
            }
        }
        items.push(value);
        Some(jsast::seq(items))
    }
}

impl JsCx<'_> {
    /// The whole lowering of one call-shaped op: `Call`, `Intrinsic`, `Host` or `Drop`.
    pub(super) fn lower_call_like(&mut self, op: &Op) -> Res<Lowered> {
        match &op.kind {
            OpKind::Call { .. } => self.lower_call(op),
            OpKind::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            } => {
                if let Some(lowered) = self.lower_soa_intrinsic(op, *name, types, args)? {
                    return Ok(lowered);
                }
                if let Some(lowered) = self.try_lower_hoisted_slice_intrinsic(op, *name, args)? {
                    return Ok(lowered);
                }
                intrinsics::lower(self, op, *name, types, *fallback, args, *track_caller)
            }
            OpKind::Host { .. } => host::lower_host(self, op).map(Lowered::value),
            OpKind::Drop { root, path, glue } => self.lower_drop(root, path, *glue),
            OpKind::NativeMap(_) => self.lower_native_map_op(op),
            OpKind::NativeRc(rc) => self.lower_native_rc_op(op, rc),
            OpKind::NativeVec(nv) => self.lower_native_vec_op(op, nv),
            OpKind::SoaVec(soa) => self.lower_soa_vec_op(op, soa),
            _ => Err(decline(OpClass::Call, "not a call")),
        }
    }

    /// Reads a constant scalar integer value if `v` is defined by an `OpKind::Const(Scalar)`.
    fn const_scalar_u128(&self, v: ValueId) -> Option<u128> {
        match self.def_of(v).map(|def| &def.kind) {
            Some(OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                bits, ..
            })) => Some(*bits),
            _ => None,
        }
    }

    /// Lowers a `Call` op.
    fn lower_call(&mut self, op: &Op) -> Res<Lowered> {
        let OpKind::Call {
            callee,
            args,
            track_caller,
            semantic,
        } = &op.kind
        else {
            return Err(decline(OpClass::Call, "not a call"));
        };

        if let Some(lowered) =
            self.try_lower_special_call(op, callee, args, *track_caller, semantic)?
        {
            return Ok(lowered);
        }

        let physical = match (callee, self.abi_plan()) {
            (RCallee::Direct { item, .. }, Some(abi)) => abi.call_signature(*item),
            _ => None,
        };

        // Unwrap redundant inlined thin/slice pointer casts (e.g. `*mut T as *mut u8` ->
        // `__rt.scale`) directly before `__rt.dealloc`, since `dealloc` unwraps views directly.
        let unwrapped_args_buf;
        let effective_args: &[ValueId] = match callee {
            RCallee::Runtime { member, .. }
                if self.interns.str(*member) == Some("dealloc") && !args.is_empty() =>
            {
                let unwrapped = self.unwrap_dealloc_ptr(args[0]);
                if unwrapped != args[0] {
                    let mut buf = args.to_vec();
                    buf[0] = unwrapped;
                    unwrapped_args_buf = buf;
                    &unwrapped_args_buf
                } else {
                    args
                }
            }
            _ => args,
        };

        let (mut arguments, owned_virtual_receiver) =
            self.lower_call_arguments(callee, effective_args, *track_caller, physical)?;

        // When a committed `NativeMap` `BTreeMap::{insert,remove}` call discards its `Option<V>`
        // return value, append a trailing sentinel argument so `semantic_ops/map.rs` skips the
        // dead pre-`map.get(k)` lookup and `Option` construction. Baseline `BTreeMap` bodies
        // ignore extra trailing JS arguments (guarded by `physical.is_none()` and exact arity).
        if self.opts.is_optimized()
            && self.nested_clone.map
            && physical.is_none()
            && !track_caller.is_tracked()
        {
            if let RCallee::Direct { item, .. } = callee {
                let expected_arity = match semantic {
                    CallSemantic::Standard(StandardOperation::BTreeMapInsert) => Some(3),
                    CallSemantic::Standard(StandardOperation::BTreeMapRemove) => Some(2),
                    _ => None,
                };
                if let Some(arity) = expected_arity {
                    let result_unused = op.result.is_none_or(|r| {
                        self.name_of(r).is_none()
                            && !self.is_inline(r)
                            && self.virtual_sentinel(r).is_none()
                    });
                    let callee_ok =
                        self.plans.items.get(item).is_some_and(|entry| {
                            entry.params == Some(arity) && !entry.caller_location
                        });
                    if result_unused && callee_ok && arguments.len() == arity {
                        arguments.push(jsast::num(1));
                    }
                }
            }
        }

        match callee {
            RCallee::Direct { item, link_name } => {
                self.emit_direct_call(op, *item, *link_name, effective_args, arguments, physical)
            }
            RCallee::Foreign { symbol, .. } => {
                let sym = self.link_name(*symbol)?;
                if let Some(helper) =
                    self.try_specialized_raw_alloc_helper(&sym, op, effective_args, arguments.len())
                {
                    return Ok(Lowered::value(shim_call(helper, arguments)));
                }
                Ok(Lowered::value(jsast::call(jsast::id(sym), arguments)))
            }
            RCallee::Runtime { member, .. } => {
                self.emit_runtime_call(op, *member, effective_args, arguments)
            }
            RCallee::Indirect { function, .. } => {
                let callee_expr = if let Some(hoisted) =
                    self.state.loop_hoist.resolved_fn_addrs.get(function)
                {
                    jsast::id(hoisted.clone())
                } else {
                    let mut expr = self.expr_of(*function)?;
                    if self.has_int_to_ptr() && !self.is_known_callable_fn_ptr(*function, &expr) {
                        expr = shim_call(ShimHelper::ResolveFnAddr, vec![expr]);
                    }
                    expr
                };
                Ok(Lowered::value(jsast::call(callee_expr, arguments)))
            }
            RCallee::Virtual { slot, receiver } => {
                self.emit_virtual_call_with_op(VirtualCallSite {
                    call_op: Some(op),
                    slot: *slot,
                    receiver_ty: *receiver,
                    arg_values: effective_args,
                    result: op.result,
                    arguments,
                    owned_virtual_receiver,
                })
            }
            RCallee::Nop => unreachable!("handled above"),
        }
    }

    /// Uses preheader-hoisted fat-slice lanes or zero-offset views for `ptr_metadata` and
    /// `slice_get_unchecked` intrinsics inside optimized loops.
    fn try_lower_hoisted_slice_intrinsic(
        &mut self,
        op: &Op,
        name_id: StrId,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if self.state.loop_hoist.slice_lanes.is_empty()
            && self.state.loop_hoist.zero_off_slices.is_empty()
        {
            return Ok(None);
        }
        let Some(name) = self.interns.str(name_id) else {
            return Ok(None);
        };
        match name {
            "ptr_metadata" => {
                let [slice_v] = args else {
                    return Ok(None);
                };
                let Some(len) = self.state.loop_hoist.slice_len(*slice_v).cloned() else {
                    return Ok(None);
                };
                Ok(Some(Lowered::value(len)))
            }
            "slice_get_unchecked" => {
                let [slice_v, idx_v] = args else {
                    return Ok(None);
                };
                let Some(res) = op.result else {
                    return Ok(None);
                };
                if self.byte_view(*slice_v).is_some() {
                    return Ok(None);
                }
                let slice_ty = self.ty_of(*slice_v)?;
                let Some(pointee) = value::pointee_of(self.table, slice_ty) else {
                    return Ok(None);
                };
                if !matches!(
                    value::kind(self.table, self.table.peeled(pointee)),
                    Some(mires_object::jir::types::TypeKind::Slice(_))
                ) || self.is_utf16_str_slice_ty(pointee)
                    || self.soa_slice_layout(pointee).is_some()
                {
                    return Ok(None);
                }
                let ret_ty = self.ty_of(res)?;
                if let Some(hz) = self.state.loop_hoist.zero_off_slices.get(slice_v).cloned() {
                    if value::is_slot(self.table, ret_ty) && self.is_deref_only_value(res) {
                        let idx = self.expr_of(*idx_v)?;
                        return Ok(Some(Lowered::value(ptr::slot(jsast::id(hz), idx))));
                    }
                }
                let Some((hb, ho)) = self.state.loop_hoist.slice_buf_off(*slice_v) else {
                    return Ok(None);
                };
                let idx = self.expr_of(*idx_v)?;
                let total_off = if super::ast_util::is_zero_num(&ho) {
                    idx
                } else {
                    super::place::offset(ho, idx)
                };
                let element = ptr::slot(hb, total_off);
                Ok(Some(Lowered::value(
                    if value::is_slot(self.table, ret_ty) {
                        element
                    } else {
                        ptr::slot_element(element)
                    },
                )))
            }
            _ => Ok(None),
        }
    }

    pub(super) fn is_known_callable_fn_ptr(&self, mut function: ValueId, expr: &Expr) -> bool {
        if matches!(expr, Expr::Arrow { .. }) {
            return true;
        }
        if let Expr::Call(callee, _) = expr {
            if matches!(
                super::ast_util::rt_shim_member(callee),
                Some(ShimHelper::ResolveAddr | ShimHelper::ResolveFnAddr)
            ) {
                return true;
            }
        }
        for _ in 0..8 {
            let Some(def) = self.def_of(function) else {
                break;
            };
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) => function = *src,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v,
                    from,
                    ..
                } => {
                    if matches!(
                        value::kind(self.table, self.table.peeled(*from)),
                        Some(
                            mires_object::jir::types::TypeKind::FnDef { .. }
                                | mires_object::jir::types::TypeKind::Closure { .. }
                        )
                    ) {
                        return true;
                    }
                    function = *v;
                }
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Function(_),
                    ..
                }) => return true,
                _ => break,
            }
        }
        false
    }

    fn try_lower_special_call(
        &mut self,
        op: &Op,
        callee: &RCallee,
        args: &[ValueId],
        track_caller: CallerLocation,
        semantic: &CallSemantic,
    ) -> Res<Option<Lowered>> {
        // Everything host-shaped is routed to `host` before inspecting the callee: a marker
        // resolves to an ordinary Rust stub whose body is `unreachable!`, so calling it would
        // compile and abort at run time. Async markers with safe Rust bodies remain ordinary calls
        // unless the future-poller pass applies (`host::intercepts`).
        if host::intercepts(self, op) {
            return host::lower_call_lowered(self, op).map(Some);
        }

        if let Some(lowered) = self.try_lower_rc_cell_call(callee, args)? {
            return Ok(Some(lowered));
        }

        if let Some(lowered) = self.try_lower_scalar_entry_call(callee, args)? {
            return Ok(Some(lowered));
        }

        if self.heap().native_string_enabled() && !self.is_fat_str() {
            if let Some(lowered) =
                self.try_lower_str_slice_join_call(op, callee, args, track_caller, semantic)?
            {
                return Ok(Some(lowered));
            }
        }

        if let Some(lowered) =
            self.try_lower_standard_semantic_call(op, callee, args, track_caller, semantic)?
        {
            return Ok(Some(lowered));
        }

        if let Some(lowered) = self.try_lower_core_slice_is_ascii(op, callee, args, track_caller)? {
            return Ok(Some(lowered));
        }

        // A format call committed by the representation plan: the constructor's text or the
        // consumer's concatenation, inlined at the site. Inert unless the plan marked the site's
        // carriers, so uncommitted calls stay plain calls. Guarded in O(1) before entering
        // `fmt_kernel::intercept` so giant functions with many unmarked `write!` calls never
        // rebuild `fmt_kernel::View`'s full-function def map per call site.
        if self.might_intercept_fmt_kernel(op, callee, args, semantic) {
            if let Some(lowered) = crate::lower::semantic_ops::fmt_kernel::intercept(self, op)? {
                return Ok(Some(lowered));
            }
        }

        if matches!(callee, RCallee::Nop) {
            // `drop_in_place::<T>` for a `T` with empty glue: the arguments are place reads with
            // no effect, so the whole call is nothing.
            return Ok(Some(Lowered::Done(Vec::new())));
        }

        // Constant-char `core::char::methods::encode_utf8*` folding (panic-free when destination
        // buffer length is statically >= `ch.len_utf8()`, so `#[track_caller]` `$loc` is dead),
        // native ByteStr `core::slice::<impl [u8]>::{starts_with,ends_with}`, inline
        // `core::slice::<impl [T]>::{reverse,revswap}`, and unpadded `mires_pad_float` ->
        // `native_f64_to_string`/`native_f32_to_string` when optimized.
        if self.opts.is_optimized() {
            if self.heap().native_string_enabled() {
                if let Some(lowered) = self.try_lower_unpadded_float_pad_call(op, callee, args)? {
                    return Ok(Some(lowered));
                }
            }
            if self.bstr_enabled() {
                if let Some(lowered) = self.try_lower_encode_utf8_raw(op, callee, args)? {
                    return Ok(Some(lowered));
                }
            }
            if !track_caller.is_tracked() {
                if self.bstr_enabled() {
                    if let Some(lowered) = self.lower_bstr_slice_search(op, callee, args)? {
                        return Ok(Some(lowered));
                    }
                }
                if let Some(lowered) = self.lower_slice_reverse(op, callee, args, semantic)? {
                    return Ok(Some(lowered));
                }
            }
        }

        Ok(None)
    }

    /// Exact O(1) pre-filter mirroring `fmt_kernel::intercept`'s carrier-mark preconditions,
    /// avoiding repeated full-function `View::new` scans on unmarked format calls.
    fn might_intercept_fmt_kernel(
        &self,
        op: &Op,
        callee: &RCallee,
        args: &[ValueId],
        semantic: &CallSemantic,
    ) -> bool {
        use mires_jir_ssa::repr::Carrier;

        if !self.has_non_baseline_carrier() {
            return false;
        }
        let operation = match callee {
            RCallee::Nop => match semantic {
                CallSemantic::Standard(operation)
                    if matches!(
                        operation,
                        StandardOperation::FormatArgsNew
                            | StandardOperation::FormatArgumentNewDisplay
                            | StandardOperation::FormatArgumentNewLowerHex
                            | StandardOperation::FormatArgumentNewUpperHex
                    ) =>
                {
                    *operation
                }
                _ => return false,
            },
            RCallee::Direct { item, .. } => {
                match self.plans.items.get(item).and_then(|entry| entry.standard) {
                    Some(operation)
                        if crate::lower::semantic_ops::fmt_kernel::is_format_machinery(
                            operation,
                        ) =>
                    {
                        operation
                    }
                    _ => match semantic {
                        CallSemantic::Standard(
                            operation @ (StandardOperation::FormatArgsToString
                            | StandardOperation::StringFmtWriteFmt),
                        ) => *operation,
                        _ => return false,
                    },
                }
            }
            _ => return false,
        };
        let is_marked = |v: ValueId| self.func.values[v].carrier != Carrier::Baseline;
        let chase_marked = |mut at: ValueId| {
            let limit = self.func.values.len().saturating_add(1);
            for _ in 0..limit {
                match self.def_of(at).map(|def| &def.kind) {
                    Some(OpKind::Copy(inner) | OpKind::Move(inner)) => at = *inner,
                    _ => break,
                }
            }
            is_marked(at)
        };
        match operation {
            StandardOperation::FormatArgumentNewDisplay
            | StandardOperation::FormatArgumentNewLowerHex
            | StandardOperation::FormatArgumentNewUpperHex
            | StandardOperation::FormatArgsNew => op.result.is_some_and(is_marked),
            StandardOperation::FormatArgsToString => match args {
                [arguments] => chase_marked(*arguments),
                _ => args.iter().copied().any(chase_marked),
            },
            StandardOperation::StringFmtWriteFmt => match args {
                [_receiver, arguments] => chase_marked(*arguments),
                _ => args.iter().copied().any(chase_marked),
            },
            _ => false,
        }
    }

    fn deref_direct_slot_expr(&mut self, expr: Expr) -> (Vec<Stmt>, Expr) {
        if matches!(&expr, Expr::Ident(_)) {
            (
                Vec::new(),
                jsast::index(ptr::slot_buf(expr.clone()), ptr::slot_off(expr)),
            )
        } else {
            let (stmt, id) = self.temp(expr);
            (
                vec![stmt],
                jsast::index(ptr::slot_buf(id.clone()), ptr::slot_off(id)),
            )
        }
    }

    pub(super) fn bind_ident_or_temp(&mut self, expr: Expr, prelude: &mut Vec<Stmt>) -> Expr {
        if matches!(&expr, Expr::Ident(_)) {
            expr
        } else {
            let (stmt, id) = self.temp(expr);
            prelude.push(stmt);
            id
        }
    }

    fn try_lower_rc_cell_call(
        &mut self,
        callee: &RCallee,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let Some(rc_cell_ops) = self.plans.repr.rc_cell_ops else {
            return Ok(None);
        };
        let RCallee::Direct { link_name, .. } = callee else {
            return Ok(None);
        };
        let Some(name) = self.interns.str(*link_name) else {
            return Ok(None);
        };
        let Some(inline) = rc_cell_ops.get(name).cloned() else {
            return Ok(None);
        };
        match inline.op {
            StandardOperation::RcNew
            | StandardOperation::RcClone
            | StandardOperation::RcDeref
            | StandardOperation::RcDrop
            | StandardOperation::RcFromVec
            | StandardOperation::RcFromSliceCopy
            | StandardOperation::RcFromBox
            | StandardOperation::RcFromStr
            | StandardOperation::RcFromString
            | StandardOperation::RcSameAlloc
            | StandardOperation::RcPtrEq
            | StandardOperation::RcStrongCount
            | StandardOperation::RcGetMut
            | StandardOperation::RcMakeMut
            | StandardOperation::RcTryUnwrap => self.lower_rc_inline_op(&inline, args),
            StandardOperation::RefCellNew
            | StandardOperation::MutexNew
            | StandardOperation::RwLockNew
            | StandardOperation::RefCellBorrow
            | StandardOperation::RefCellBorrowMut
            | StandardOperation::MutexLock
            | StandardOperation::MutexTryLock
            | StandardOperation::RwLockRead
            | StandardOperation::RwLockTryRead
            | StandardOperation::RwLockWrite
            | StandardOperation::RwLockTryWrite
            | StandardOperation::RefCellIntoInner
            | StandardOperation::MutexIntoInner
            | StandardOperation::RwLockIntoInner
            | StandardOperation::RefCellGetMut
            | StandardOperation::MutexGetMut
            | StandardOperation::RwLockGetMut
            | StandardOperation::MutexIsPoisoned
            | StandardOperation::RwLockIsPoisoned
            | StandardOperation::MutexClearPoison
            | StandardOperation::RwLockClearPoison
            | StandardOperation::RefCellRefDeref
            | StandardOperation::RefCellRefMutDeref
            | StandardOperation::RefCellRefMutDerefMut
            | StandardOperation::MutexGuardDeref
            | StandardOperation::MutexGuardDerefMut
            | StandardOperation::RwLockReadGuardDeref
            | StandardOperation::RwLockWriteGuardDeref
            | StandardOperation::RwLockWriteGuardDerefMut
            | StandardOperation::RefCellReplace => self.lower_cell_inline_op(&inline, args),
            _ => Ok(None),
        }
    }

    fn lower_rc_inline_op(
        &mut self,
        inline: &RcCellInlineOp,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if let Some(RcPayloadKind::Counted {
            indirect,
            zst,
            intrusive,
            detail,
        }) = &inline.rc_payload
        {
            return self
                .lower_rc_counted_inline_op(inline, *indirect, *zst, *intrusive, detail, args);
        }
        match inline.op {
            StandardOperation::RcNew => {
                let [val] = args else {
                    return Ok(None);
                };
                let target = if inline.payload_indirect {
                    self.expr_of(*val)?
                } else if inline.payload_zst {
                    ptr::slot(jsast::array(vec![jsast::undefined()]), jsast::num(0))
                } else {
                    ptr::slot(jsast::array(vec![self.expr_of(*val)?]), jsast::num(0))
                };
                let out = if inline.rc_direct {
                    target
                } else {
                    jsast::object_of(vec![("ptr", target)])
                };
                Ok(Some(Lowered::value(out)))
            }
            StandardOperation::RcClone => {
                let [recv] = args else {
                    return Ok(None);
                };
                let r = self.expr_of(*recv)?;
                if inline.rc_direct {
                    let (prelude, val) = self.deref_direct_slot_expr(r);
                    Ok(Some(if prelude.is_empty() {
                        Lowered::value(val)
                    } else {
                        Lowered::Value(prelude, val)
                    }))
                } else {
                    Ok(Some(Lowered::value(jsast::object_of(vec![(
                        "ptr",
                        jsast::member(r, "ptr"),
                    )]))))
                }
            }
            StandardOperation::RcDeref => {
                let [recv] = args else {
                    return Ok(None);
                };
                let r = self.expr_of(*recv)?;
                if inline.rc_direct {
                    let (prelude, val) = self.deref_direct_slot_expr(r);
                    Ok(Some(if prelude.is_empty() {
                        Lowered::value(val)
                    } else {
                        Lowered::Value(prelude, val)
                    }))
                } else {
                    Ok(Some(Lowered::value(jsast::member(r, "ptr"))))
                }
            }
            StandardOperation::RcDrop => Ok(Some(Lowered::Done(Vec::new()))),
            StandardOperation::RcFromVec => self.lower_rc_from_vec(inline, args),
            StandardOperation::RcFromSliceCopy => self.lower_rc_from_slice_copy(inline, args),
            StandardOperation::RcFromBox => self.lower_rc_from_box(inline, args),
            StandardOperation::RcFromStr => {
                let [s_arg] = args else {
                    return Ok(None);
                };
                let s = self.expr_of(*s_arg)?;
                Ok(Some(Lowered::value(wrap_rc_target(inline.rc_direct, s))))
            }
            StandardOperation::RcFromString => {
                let [s_arg] = args else {
                    return Ok(None);
                };
                let s = self.expr_of(*s_arg)?;
                Ok(Some(Lowered::value(wrap_rc_target(
                    inline.rc_direct,
                    jsast::member(s, "s"),
                ))))
            }
            StandardOperation::RcSameAlloc | StandardOperation::RcPtrEq => {
                self.lower_rc_same_alloc(inline, args)
            }
            _ => Ok(None),
        }
    }

    fn unwrap_rc_ref_with_prelude(
        &mut self,
        rc_direct: bool,
        arg: Expr,
        prelude: &mut Vec<Stmt>,
    ) -> Expr {
        if rc_direct {
            let r_ref = self.bind_ident_or_temp(arg, prelude);
            ptr::slot_element(r_ref)
        } else {
            jsast::member(arg, "ptr")
        }
    }

    fn lower_rc_counted_inline_op(
        &mut self,
        inline: &RcCellInlineOp,
        indirect: bool,
        zst: bool,
        intrusive: bool,
        detail: &RcCountedDetail,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match inline.op {
            StandardOperation::RcNew => {
                let [val] = args else {
                    return Ok(None);
                };
                let mut prelude = Vec::new();
                let mut v_expr = self.expr_of(*val)?;
                if intrusive {
                    if can_prepend_intrusive_rc_to_expr(&v_expr) {
                        prepend_intrusive_rc_to_expr(&mut v_expr);
                        return Ok(Some(Lowered::Value(
                            prelude,
                            wrap_rc_target(inline.rc_direct, v_expr),
                        )));
                    }
                    let c_id = self.bind_ident_or_temp(v_expr, &mut prelude);
                    prelude.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(c_id.clone(), "$rc"),
                        jsast::num(1),
                    ));
                    return Ok(Some(Lowered::Value(
                        prelude,
                        wrap_rc_target(inline.rc_direct, c_id),
                    )));
                }
                let payload_val = if zst {
                    if !jsast::is_droppable(&v_expr) {
                        prelude.push(jsast::expr_stmt(v_expr));
                    }
                    jsast::undefined()
                } else {
                    v_expr
                };
                let cell = jsast::object_of(vec![("$rc", jsast::num(1)), ("v", payload_val)]);
                Ok(Some(Lowered::Value(
                    prelude,
                    wrap_rc_target(inline.rc_direct, cell),
                )))
            }
            StandardOperation::RcFromBox => {
                debug_assert!(
                    !intrusive,
                    "invariant: FromBox disqualifies intrusive rc_counted"
                );
                let [b_arg] = args else {
                    return Ok(None);
                };
                let b = self.expr_of(*b_arg)?;
                let mut prelude = Vec::new();
                let payload_val = if zst {
                    if !jsast::is_droppable(&b) {
                        prelude.push(jsast::expr_stmt(b));
                    }
                    jsast::undefined()
                } else {
                    let b_ref = self.bind_ident_or_temp(b, &mut prelude);
                    ptr::slot_element(b_ref)
                };
                let cell = jsast::object_of(vec![("$rc", jsast::num(1)), ("v", payload_val)]);
                Ok(Some(Lowered::Value(
                    prelude,
                    wrap_rc_target(inline.rc_direct, cell),
                )))
            }
            StandardOperation::RcClone => {
                let [recv] = args else {
                    return Ok(None);
                };
                let r = self.expr_of(*recv)?;
                let mut prelude = Vec::new();
                let c_expr = self.unwrap_rc_ref_with_prelude(inline.rc_direct, r, &mut prelude);
                let (stmt, c_id) = self.temp(c_expr);
                prelude.push(stmt);
                prelude.push(jsast::expr_stmt(rc_counted_inc_expr(c_id.clone())));
                Ok(Some(Lowered::Value(
                    prelude,
                    wrap_rc_target(inline.rc_direct, c_id),
                )))
            }
            StandardOperation::RcDeref => {
                let [recv] = args else {
                    return Ok(None);
                };
                let r = self.expr_of(*recv)?;
                let mut prelude = Vec::new();
                let c_expr = self.unwrap_rc_ref_with_prelude(inline.rc_direct, r, &mut prelude);
                Ok(Some(Lowered::Value(
                    prelude,
                    rc_counted_ref_to_v(indirect, intrusive, c_expr),
                )))
            }
            StandardOperation::RcDrop => {
                let [recv] = args else {
                    return Ok(None);
                };
                let RcCountedDetail::Drop { elem_drop_glue } = detail else {
                    return Ok(None);
                };
                let r = self.expr_of(*recv)?;
                let mut stmts = Vec::new();
                let c_expr = self.unwrap_rc_ref_with_prelude(inline.rc_direct, r, &mut stmts);
                let c_id = self.bind_ident_or_temp(c_expr, &mut stmts);
                if let Some(glue) = elem_drop_glue {
                    stmts.push(jsast::if_(
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            rc_counted_dec_expr(c_id.clone()),
                            jsast::num(0),
                        ),
                        vec![jsast::expr_stmt(jsast::call(
                            jsast::id(glue.as_str()),
                            vec![rc_counted_ref_to_v(indirect, intrusive, c_id)],
                        ))],
                    ));
                } else {
                    stmts.push(jsast::expr_stmt(rc_counted_dec_expr(c_id)));
                }
                Ok(Some(Lowered::Done(stmts)))
            }
            StandardOperation::RcSameAlloc | StandardOperation::RcPtrEq => {
                let [a_arg, b_arg] = args else {
                    return Ok(None);
                };
                let a = self.expr_of(*a_arg)?;
                let b = self.expr_of(*b_arg)?;
                let mut prelude = Vec::new();
                let ca = self.unwrap_rc_ref_with_prelude(inline.rc_direct, a, &mut prelude);
                let cb = self.unwrap_rc_ref_with_prelude(inline.rc_direct, b, &mut prelude);
                Ok(Some(Lowered::Value(
                    prelude,
                    jsast::binary(jsast::BinOp::StrictEq, ca, cb),
                )))
            }
            StandardOperation::RcStrongCount => {
                let [recv] = args else {
                    return Ok(None);
                };
                let r = self.expr_of(*recv)?;
                let mut prelude = Vec::new();
                let c_expr = self.unwrap_rc_ref_with_prelude(inline.rc_direct, r, &mut prelude);
                Ok(Some(Lowered::Value(prelude, jsast::member(c_expr, "$rc"))))
            }
            StandardOperation::RcGetMut => {
                let [recv] = args else {
                    return Ok(None);
                };
                let RcCountedDetail::GetMut { option_repr } = detail else {
                    return Ok(None);
                };
                let r = self.expr_of(*recv)?;
                let mut prelude = Vec::new();
                let c_expr = self.unwrap_rc_ref_with_prelude(inline.rc_direct, r, &mut prelude);
                let c_id = self.bind_ident_or_temp(c_expr, &mut prelude);
                let res = jsast::cond(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        jsast::member(c_id.clone(), "$rc"),
                        jsast::num(1),
                    ),
                    option_repr.wrap_some(rc_counted_ref_to_v(indirect, intrusive, c_id)),
                    option_repr.none_expr(),
                );
                Ok(Some(Lowered::Value(prelude, res)))
            }
            StandardOperation::RcMakeMut => {
                self.lower_rc_counted_make_mut(inline, indirect, zst, intrusive, detail, args)
            }
            StandardOperation::RcTryUnwrap => {
                debug_assert!(
                    !intrusive,
                    "invariant: TryUnwrap disqualifies intrusive rc_counted"
                );
                let [recv] = args else {
                    return Ok(None);
                };
                let RcCountedDetail::TryUnwrap { result_repr } = detail else {
                    return Ok(None);
                };
                let r = self.expr_of(*recv)?;
                let mut prelude = Vec::new();
                let (c_id, err_rc) = if inline.rc_direct {
                    let c_id = self.bind_ident_or_temp(r, &mut prelude);
                    (c_id.clone(), c_id)
                } else {
                    let r_ref = self.bind_ident_or_temp(r, &mut prelude);
                    let (stmt, c_id) = self.temp(jsast::member(r_ref.clone(), "ptr"));
                    prelude.push(stmt);
                    (c_id, r_ref)
                };
                let ok_val = if zst {
                    jsast::undefined()
                } else {
                    jsast::member(c_id.clone(), "v")
                };
                let ok_branch = jsast::seq(vec![
                    jsast::assign(
                        jsast::AssignTarget::member(c_id.clone(), "$rc"),
                        jsast::num(0),
                    ),
                    result_repr.wrap_ok(ok_val),
                ]);
                let err_branch = result_repr.wrap_err(err_rc);
                let res = jsast::cond(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        jsast::member(c_id, "$rc"),
                        jsast::num(1),
                    ),
                    ok_branch,
                    err_branch,
                );
                Ok(Some(Lowered::Value(prelude, res)))
            }
            _ => Ok(None),
        }
    }

    fn lower_rc_counted_make_mut(
        &mut self,
        inline: &RcCellInlineOp,
        indirect: bool,
        zst: bool,
        intrusive: bool,
        detail: &RcCountedDetail,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [recv] = args else {
            return Ok(None);
        };
        let RcCountedDetail::MakeMut {
            clone_mode,
            elem_drop_glue,
        } = detail
        else {
            return Ok(None);
        };
        let r = self.expr_of(*recv)?;
        let mut prelude = Vec::new();
        let r_ref = self.bind_ident_or_temp(r, &mut prelude);
        let c_expr = if inline.rc_direct {
            ptr::slot_element(r_ref.clone())
        } else {
            jsast::member(r_ref.clone(), "ptr")
        };
        let c_id = self.bind_ident_or_temp(c_expr, &mut prelude);
        let nc_name = self.alloc_temp();
        let nc_id = jsast::id(nc_name.clone());
        let mut slow_seq = Vec::new();
        // Clone payload FIRST before mutating `$c.$rc` or `*r` so unwinding during
        // `T::clone` leaves the original `Rc<T>` and its refcount intact.
        let cloned_val = match clone_mode {
            RcMakeMutClone::CopyScalar => {
                debug_assert!(
                    !intrusive,
                    "invariant: CopyScalar clone_mode requires non-intrusive scalar payload"
                );
                jsast::member(c_id.clone(), "v")
            }
            RcMakeMutClone::Call(clone_fn) => {
                let call = jsast::call(
                    jsast::id(clone_fn.as_str()),
                    vec![rc_counted_ref_to_v(indirect, intrusive, c_id.clone())],
                );
                if zst {
                    slow_seq.push(call);
                    jsast::undefined()
                } else if intrusive {
                    slow_seq.push(jsast::assign(
                        jsast::AssignTarget::ident(nc_name.clone()),
                        call,
                    ));
                    nc_id.clone()
                } else {
                    let cl_name = self.alloc_temp();
                    slow_seq.push(jsast::assign(
                        jsast::AssignTarget::ident(cl_name.clone()),
                        call,
                    ));
                    jsast::id(cl_name)
                }
            }
        };
        if intrusive {
            slow_seq.push(jsast::assign(
                jsast::AssignTarget::member(nc_id.clone(), "$rc"),
                jsast::num(1),
            ));
        } else {
            slow_seq.push(jsast::assign(
                jsast::AssignTarget::ident(nc_name),
                jsast::object_of(vec![("$rc", jsast::num(1)), ("v", cloned_val)]),
            ));
        }
        let write_target = if inline.rc_direct {
            jsast::AssignTarget::Index(
                Box::new(ptr::slot_buf(r_ref.clone())),
                Box::new(ptr::slot_off(r_ref)),
            )
        } else {
            jsast::AssignTarget::member(r_ref, "ptr")
        };
        slow_seq.push(jsast::assign(write_target, nc_id.clone()));
        // Decrement old cell AFTER installing `$nc` into `*r` so re-entrant `T::clone`
        // dropping all other handles still triggers old payload drop glue cleanly.
        if let Some(glue) = elem_drop_glue {
            slow_seq.push(jsast::binary(
                jsast::BinOp::And,
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    rc_counted_dec_expr(c_id.clone()),
                    jsast::num(0),
                ),
                jsast::call(
                    jsast::id(glue.as_str()),
                    vec![rc_counted_ref_to_v(indirect, intrusive, c_id.clone())],
                ),
            ));
        } else {
            slow_seq.push(rc_counted_dec_expr(c_id.clone()));
        }
        slow_seq.push(rc_counted_ref_to_v(indirect, intrusive, nc_id));
        let res = jsast::cond(
            jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::member(c_id.clone(), "$rc"),
                jsast::num(1),
            ),
            rc_counted_ref_to_v(indirect, intrusive, c_id),
            jsast::seq(slow_seq),
        );
        Ok(Some(Lowered::Value(prelude, res)))
    }

    fn lower_rc_from_vec(
        &mut self,
        inline: &RcCellInlineOp,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_arg] = args else {
            return Ok(None);
        };
        let Some(RcPayloadKind::Slice {
            elem_ty,
            elem_zst,
            elem_align,
            elem_utf16_str,
            ..
        }) = &inline.rc_payload
        else {
            return Ok(None);
        };
        let v_ty = self.ty_of(*v_arg)?;
        let v = self.expr_of(*v_arg)?;
        let is_bare = match self.vec_tier(v_ty) {
            crate::plan::vec_repr::VecTier::Baseline => {
                if *elem_utf16_str {
                    return Err(decline(
                        OpClass::Call,
                        "Rc::from(Vec) UTF-16 inline lowering requires NativeVec backing for source Vec",
                    ));
                }
                let mut prelude = Vec::new();
                let v_ref = self.bind_ident_or_temp(v, &mut prelude);
                let len_expr = jsast::member(v_ref.clone(), "len");
                let target = if *elem_zst {
                    ptr::fat_slice(jsast::num(*elem_align as f64), jsast::num(0), len_expr)
                } else {
                    let Some(raw_pt) = self.baseline_vec_raw_ptr_pointee(v_ty) else {
                        return Err(decline(
                            OpClass::Call,
                            "Rc::from(Vec) baseline fallback could not resolve Vec raw pointer field",
                        ));
                    };
                    let raw_ptr =
                        jsast::member(jsast::member(jsast::member(v_ref, "buf"), "inner"), "ptr");
                    let elem_ptr = self.cast_pointer(raw_pt, *elem_ty, raw_ptr)?;
                    let mut sfp_args = vec![elem_ptr, len_expr];
                    if let Some(mires_object::jir::types::TypeKind::Integer {
                        signed,
                        width: mires_object::jir::types::IntWidth::W8,
                    }) = value::kind(self.table, self.table.peeled(*elem_ty))
                    {
                        sfp_args.push(jsast::num(if *signed { -1.0 } else { 1.0 }));
                    }
                    shim_call(ShimHelper::SliceFromParts, sfp_args)
                };
                return Ok(Some(Lowered::Value(
                    prelude,
                    wrap_rc_target(inline.rc_direct, target),
                )));
            }
            crate::plan::vec_repr::VecTier::Soa { .. } => {
                return Err(decline(
                    OpClass::Call,
                    "Rc::from(Vec) inline lowering requires a non-SoA NativeVec source",
                ));
            }
            crate::plan::vec_repr::VecTier::Native { bare, .. } => bare,
        };
        if *elem_utf16_str {
            return Ok(Some(Lowered::value(wrap_rc_target(
                inline.rc_direct,
                jsast::member(v, "buf"),
            ))));
        }
        let mut prelude = Vec::new();
        let v_ref = self.bind_ident_or_temp(v, &mut prelude);
        let buf = if *elem_zst {
            jsast::num(*elem_align as f64)
        } else if is_bare {
            v_ref.clone()
        } else {
            jsast::member(v_ref.clone(), "buf")
        };
        let len_prop = if is_bare { "length" } else { "len" };
        let target = ptr::fat_slice(buf, jsast::num(0), jsast::member(v_ref, len_prop));
        Ok(Some(Lowered::Value(
            prelude,
            wrap_rc_target(inline.rc_direct, target),
        )))
    }

    fn baseline_vec_raw_ptr_pointee(
        &self,
        vec_ty: mires_object::jir::types::TypeId,
    ) -> Option<mires_object::jir::types::TypeId> {
        use mires_object::jir::types::{AdtKind, TypeId, TypeKind};
        let field_ty = |owner: TypeId, name: &str| -> Option<TypeId> {
            let peeled = self.table.peeled(owner);
            let TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } = value::kind(self.table, peeled)?
            else {
                return None;
            };
            fields.iter().find_map(|f| {
                (value::key_name(self.interns, f.key).as_deref() == Some(name)).then_some(f.ty)
            })
        };
        let buf_ty = field_ty(vec_ty, "buf")?;
        let inner_ty = field_ty(buf_ty, "inner")?;
        let ptr_ty = field_ty(inner_ty, "ptr")?;
        value::pointee_of(self.table, ptr_ty)
    }

    fn lower_rc_from_slice_copy(
        &mut self,
        inline: &RcCellInlineOp,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [s_arg] = args else {
            return Ok(None);
        };
        let Some(RcPayloadKind::Slice {
            elem_zst,
            elem_align,
            elem_ta,
            elem_utf16_str,
            ..
        }) = &inline.rc_payload
        else {
            return Ok(None);
        };
        let s = self.expr_of(*s_arg)?;
        if *elem_utf16_str {
            return Ok(Some(Lowered::value(wrap_rc_target(inline.rc_direct, s))));
        }
        if *elem_zst {
            let target = ptr::fat_slice(
                jsast::num(*elem_align as f64),
                jsast::num(0),
                ptr::slot_len(s),
            );
            return Ok(Some(Lowered::value(wrap_rc_target(
                inline.rc_direct,
                target,
            ))));
        }
        let mut prelude = Vec::new();
        let s_ref = self.bind_ident_or_temp(s, &mut prelude);
        let l_name = self.alloc_temp();
        let dst_name = self.alloc_temp();
        let sb_name = self.alloc_temp();
        let so_name = self.alloc_temp();
        let i_name = self.alloc_temp();
        let (mut copy_stmts, target) = build_rc_slice_copy_stmts(
            s_ref, *elem_ta, &l_name, &dst_name, &sb_name, &so_name, &i_name, false,
        );
        prelude.append(&mut copy_stmts);
        Ok(Some(Lowered::Value(
            prelude,
            wrap_rc_target(inline.rc_direct, target),
        )))
    }

    fn lower_rc_from_box(
        &mut self,
        inline: &RcCellInlineOp,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [b_arg] = args else {
            return Ok(None);
        };
        let Some(payload) = &inline.rc_payload else {
            return Ok(None);
        };
        let b = self.expr_of(*b_arg)?;
        let mut prelude = Vec::new();
        let target = match payload {
            RcPayloadKind::Slice { .. }
            | RcPayloadKind::Sized {
                indirect: false,
                zst: false,
            } => b,
            RcPayloadKind::Str => {
                if self.is_host_utf16() {
                    shim_call(ShimHelper::FstrOut, vec![b])
                } else {
                    let b_ref = self.bind_ident_or_temp(b, &mut prelude);
                    shim_call(
                        ShimHelper::BstrOf,
                        vec![
                            ptr::slot_buf(b_ref.clone()),
                            ptr::slot_off(b_ref.clone()),
                            ptr::slot_len(b_ref),
                        ],
                    )
                }
            }
            RcPayloadKind::Sized { zst: true, .. } => {
                if !jsast::is_droppable(&b) {
                    prelude.push(jsast::expr_stmt(b));
                }
                ptr::slot(jsast::array(vec![jsast::undefined()]), jsast::num(0))
            }
            RcPayloadKind::Sized { indirect: true, .. } => {
                let b_ref = self.bind_ident_or_temp(b, &mut prelude);
                ptr::slot_element(b_ref)
            }
            RcPayloadKind::Counted { .. } => {
                unreachable!("counted RcFromBox handled in lower_rc_counted_inline_op")
            }
        };
        Ok(Some(Lowered::Value(
            prelude,
            wrap_rc_target(inline.rc_direct, target),
        )))
    }

    fn lower_rc_same_alloc(
        &mut self,
        inline: &RcCellInlineOp,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [a_arg, b_arg] = args else {
            return Ok(None);
        };
        let Some(payload) = &inline.rc_payload else {
            return Ok(None);
        };
        let a = self.expr_of(*a_arg)?;
        let b = self.expr_of(*b_arg)?;
        let mut prelude = Vec::new();
        let ta = self.unwrap_rc_ref_with_prelude(inline.rc_direct, a, &mut prelude);
        let tb = self.unwrap_rc_ref_with_prelude(inline.rc_direct, b, &mut prelude);
        let (ta_id, tb_id) = match payload {
            RcPayloadKind::Str
            | RcPayloadKind::Sized { indirect: true, .. }
            | RcPayloadKind::Counted { .. }
            | RcPayloadKind::Slice {
                elem_utf16_str: true,
                ..
            } => (ta, tb),
            _ => {
                let (sa, ida) = self.temp(ta);
                let (sb, idb) = self.temp(tb);
                prelude.push(sa);
                prelude.push(sb);
                (ida, idb)
            }
        };
        Ok(Some(Lowered::Value(
            prelude,
            build_rc_same_alloc_expr(payload, ta_id, tb_id),
        )))
    }

    fn lower_cell_inline_op(
        &mut self,
        inline: &RcCellInlineOp,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match inline.op {
            StandardOperation::RefCellNew
            | StandardOperation::MutexNew
            | StandardOperation::RwLockNew => {
                let [val] = args else {
                    return Ok(None);
                };
                let inner = if inline.payload_zst {
                    jsast::undefined()
                } else {
                    self.expr_of(*val)?
                };
                Ok(Some(Lowered::value(jsast::object_of(vec![(
                    "value", inner,
                )]))))
            }
            StandardOperation::RefCellBorrow
            | StandardOperation::RefCellBorrowMut
            | StandardOperation::MutexLock
            | StandardOperation::MutexTryLock
            | StandardOperation::RwLockRead
            | StandardOperation::RwLockTryRead
            | StandardOperation::RwLockWrite
            | StandardOperation::RwLockTryWrite => {
                let [recv] = args else {
                    return Ok(None);
                };
                let r = self.expr_of(*recv)?;
                let out = match inline.lock_ok_repr {
                    Some(repr) => repr.wrap_ok(r),
                    None => r,
                };
                Ok(Some(Lowered::value(out)))
            }
            StandardOperation::RefCellIntoInner
            | StandardOperation::MutexIntoInner
            | StandardOperation::RwLockIntoInner => {
                let [recv] = args else {
                    return Ok(None);
                };
                let r = self.expr_of(*recv)?;
                let val = if inline.payload_zst {
                    jsast::undefined()
                } else {
                    jsast::member(r, "value")
                };
                let out = match inline.lock_ok_repr {
                    Some(repr) => repr.wrap_ok(val),
                    None => val,
                };
                Ok(Some(Lowered::value(out)))
            }
            StandardOperation::RefCellGetMut
            | StandardOperation::MutexGetMut
            | StandardOperation::RwLockGetMut => {
                let [recv] = args else {
                    return Ok(None);
                };
                let r = self.expr_of(*recv)?;
                let deref = if inline.payload_indirect {
                    jsast::member(r, "value")
                } else {
                    ptr::slot(r, jsast::string("value"))
                };
                let out = match inline.lock_ok_repr {
                    Some(repr) => repr.wrap_ok(deref),
                    None => deref,
                };
                Ok(Some(Lowered::value(out)))
            }
            StandardOperation::MutexIsPoisoned | StandardOperation::RwLockIsPoisoned => {
                let [_recv] = args else {
                    return Ok(None);
                };
                Ok(Some(Lowered::value(Expr::Bool(false))))
            }
            StandardOperation::MutexClearPoison | StandardOperation::RwLockClearPoison => {
                let [_recv] = args else {
                    return Ok(None);
                };
                Ok(Some(Lowered::Done(Vec::new())))
            }
            StandardOperation::RefCellRefDeref
            | StandardOperation::RefCellRefMutDeref
            | StandardOperation::RefCellRefMutDerefMut
            | StandardOperation::MutexGuardDeref
            | StandardOperation::MutexGuardDerefMut
            | StandardOperation::RwLockReadGuardDeref
            | StandardOperation::RwLockWriteGuardDeref
            | StandardOperation::RwLockWriteGuardDerefMut => {
                let [recv] = args else {
                    return Ok(None);
                };
                let r = self.expr_of(*recv)?;
                let (prelude, cell_obj) = if inline.guard_direct {
                    self.deref_direct_slot_expr(r)
                } else {
                    (Vec::new(), r)
                };
                let expr = if inline.payload_indirect {
                    jsast::member(cell_obj, "value")
                } else {
                    ptr::slot(cell_obj, jsast::string("value"))
                };
                if prelude.is_empty() {
                    Ok(Some(Lowered::value(expr)))
                } else {
                    Ok(Some(Lowered::Value(prelude, expr)))
                }
            }
            StandardOperation::RefCellReplace => {
                let [recv, val] = args else {
                    return Ok(None);
                };
                let r = self.expr_of(*recv)?;
                let new_v = if inline.payload_zst {
                    jsast::undefined()
                } else {
                    self.expr_of(*val)?
                };
                let mut prelude = Vec::with_capacity(3);
                let cell_id = self.bind_ident_or_temp(r, &mut prelude);
                let val_id = if matches!(
                    &new_v,
                    Expr::Ident(_) | Expr::Num(_) | Expr::Bool(_) | Expr::Null | Expr::Undefined
                ) {
                    new_v
                } else {
                    let (stmt, id) = self.temp(new_v);
                    prelude.push(stmt);
                    id
                };
                let (old_stmt, old_id) = self.temp(jsast::member(cell_id.clone(), "value"));
                prelude.push(old_stmt);
                prelude.push(jsast::expr_stmt(jsast::assign(
                    jsast::AssignTarget::member(cell_id, "value"),
                    val_id,
                )));
                Ok(Some(Lowered::Value(prelude, old_id)))
            }
            _ => Ok(None),
        }
    }

    fn try_lower_standard_semantic_call(
        &mut self,
        op: &Op,
        callee: &RCallee,
        args: &[ValueId],
        track_caller: CallerLocation,
        semantic: &CallSemantic,
    ) -> Res<Option<Lowered>> {
        let CallSemantic::Standard(operation) = semantic else {
            return Ok(None);
        };
        if let RCallee::Direct { item, .. } = callee {
            if self
                .abi_plan()
                .and_then(|abi| abi.call_signature(*item))
                .is_some_and(|sig| sig.result.is_some() || sig.params.iter().any(Option::is_some))
            {
                return Ok(None);
            }
        }

        // Opt-in exact numeric storage is value-local, so it is intercepted at the prepared caller
        // rather than changing the shared `Vec::with_capacity`/`Vec::push` bodies for every vector
        // of the same element type.
        if *operation == StandardOperation::VecAsSlice && self.heap().native_vec_enabled() {
            if let Some(lowered) =
                self.lower_soa_vec_call(op, StandardOperation::NativeVecAsSlice, args)?
            {
                return Ok(Some(lowered));
            }
            if let Some(lowered) =
                self.lower_native_vec_call(op, StandardOperation::NativeVecAsSlice, args)?
            {
                return Ok(Some(lowered));
            }
        }

        // A compiler-tagged `String::deref` at a committed carrier is a boundary operation, not a
        // reason to enter (or replace) the shared `alloc` body.
        if *operation == StandardOperation::StringAsStr {
            let [receiver] = args else {
                return Err(decline(OpClass::Call, "String::deref with the wrong arity"));
            };
            if self.heap().native_string_enabled() {
                let receiver_expr = self.expr_of(*receiver)?;
                if self.is_unboxed_string_borrow(*receiver) {
                    return Ok(Some(Lowered::value(receiver_expr)));
                }
                return Ok(Some(Lowered::value(jsast::member(receiver_expr, "s"))));
            }
        }

        // Fast `core::str` comparison/search hooks when optimized.
        if !self.is_fat_str() && operation.is_fast_str_op() && self.opts.is_optimized() {
            if let Some(lowered) = self.lower_fast_str_call(op, *operation, args)? {
                return Ok(Some(lowered));
            }
        }

        if self.heap().native_string_enabled() {
            match *operation {
                StandardOperation::F64SpecToString => {
                    if let Some(lowered) = self.try_lower_f64_spec_to_string(op, args)? {
                        return Ok(Some(lowered));
                    }
                }
                StandardOperation::IntToString => {
                    if let Some(lowered) = self.try_lower_int_to_string(op, args)? {
                        return Ok(Some(lowered));
                    }
                }
                StandardOperation::BoolToString => {
                    if let Some(lowered) = self.try_lower_bool_to_string(op, args)? {
                        return Ok(Some(lowered));
                    }
                }
                _ => {}
            }
        }
        // Direct zero-allocation lowering for read-only `NativeString` ops on shared borrows of
        // committed `FlatStructField::UnboxedString` fields (already bare JS strings).
        if self.heap().native_string_enabled() {
            if let Some(lowered) = self.try_lower_unboxed_string_std_call(op, *operation, args)? {
                return Ok(Some(lowered));
            }
        }
        if self.heap().native_string_enabled()
            && (operation.is_native_string()
                || matches!(
                    operation,
                    StandardOperation::StrToLowercase | StandardOperation::StrToUppercase
                ))
        {
            let nstr_result = match op.result {
                Some(r) => native_string::NativeStrResult::Typed(self.ty_of(r)?),
                None => native_string::NativeStrResult::Unused,
            };
            if let Some(lowered) =
                self.lower_native_string_call_with_result(*operation, args, nstr_result)?
            {
                return Ok(Some(lowered));
            }
        }

        // Whole-program lossless UTF-16 JS-string container hooks (`Utf16StrPlan`).
        if self.utf16_str_enabled() {
            if let Some(lowered) = self.lower_utf16_str_vec_or_slice_call(op, *operation, args)? {
                return Ok(Some(lowered));
            }
        }

        // Universal flat `Vec<T, Global>` hooks (`opts.is_optimized()` + `Default` allocator +
        // `!byte_views` + `!non_rc_raw_alloc_reachable`).
        if self.heap().native_vec_enabled() {
            if operation.is_native_vec() {
                if let Some(lowered) = self.lower_soa_vec_call(op, *operation, args)? {
                    return Ok(Some(lowered));
                }
                if let Some(lowered) = self.lower_native_vec_call(op, *operation, args)? {
                    return Ok(Some(lowered));
                }
            } else if *operation == StandardOperation::VecResize {
                if let Some(lowered) = self.lower_soa_vec_resize(args)? {
                    return Ok(Some(lowered));
                }
                if let Some(lowered) = self.lower_native_vec_resize(args)? {
                    return Ok(Some(lowered));
                }
            } else if native_vec::is_native_vec_method_op(*operation) {
                if let Some(lowered) = self.lower_soa_vec_method_call(op, *operation, args)? {
                    return Ok(Some(lowered));
                }
                if let Some(lowered) = self.lower_native_vec_method_call(op, *operation, args)? {
                    return Ok(Some(lowered));
                }
            }
        }

        if *operation == StandardOperation::BoxDrop && !self.heap().unboxed_box_types().is_empty() {
            if let [arg0] = args {
                if let Ok(arg_ty) = self.ty_of(*arg0) {
                    if let Some(pt) = value::pointee_of(self.table, arg_ty) {
                        if self.heap().is_unboxed_box_ty(self.table, pt) {
                            let mut stmts = Vec::new();
                            if self.is_inline(*arg0) {
                                let expr = self.expr_of(*arg0)?;
                                if !jsast::is_droppable(&expr) {
                                    stmts.push(jsast::expr_stmt(expr));
                                }
                            }
                            return Ok(Some(Lowered::Done(stmts)));
                        }
                    }
                }
            }
        }

        if self.heap().native_rc_enabled() {
            if operation.is_native_rc_or_weak() {
                if let Some(lowered) = self.try_lower_native_rc_call(op, *operation, args)? {
                    return Ok(Some(lowered));
                }
            } else if matches!(
                *operation,
                StandardOperation::RcPtrEq | StandardOperation::RcSameAlloc
            ) {
                let check_meta = *operation == StandardOperation::RcSameAlloc;
                if let Some(lowered) = self.try_lower_native_rc_ptr_eq(args, check_meta)? {
                    return Ok(Some(lowered));
                }
            }
        }

        // Tier A typed managed heap (`Unregistered` or `BlkRegistered`): lower `Global`
        // `RawVec`/`Box`/`BTreeMap`/`Rc` allocation hooks directly to TypedArrays / plain Arrays
        // (`_blk`-registered whenever `BlkRegistered` is active) and no-op/checked deallocations.
        if operation.is_typed_heap() && self.heap().has_typed_heap() {
            if let Some(lowered) = self.lower_typed_heap_call(op, *operation, args)? {
                return Ok(Some(lowered));
            }
        }

        // UTF-16 `String::from_utf16*`, `str::encode_utf16`, `str::replace*`, and `str::chars`
        // fast hooks.
        if matches!(
            operation,
            StandardOperation::StrFromUtf16
                | StandardOperation::StrFromUtf16Lossy
                | StandardOperation::StrEncodeUtf16
                | StandardOperation::EncodeUtf16Next
                | StandardOperation::EncodeUtf16SizeHint
                | StandardOperation::EncodeUtf16Count
                | StandardOperation::VecFromEncodeUtf16
                | StandardOperation::VecExtendEncodeUtf16
                | StandardOperation::StrReplace
                | StandardOperation::StrReplacen
                | StandardOperation::StrChars
                | StandardOperation::CharsNext
                | StandardOperation::CharsNextBack
                | StandardOperation::CharsCount
                | StandardOperation::CharsAsStr
                | StandardOperation::CharsSizeHint
        ) {
            if let Some(lowered) = self.lower_utf16_str_call(op, *operation, callee, args)? {
                return Ok(Some(lowered));
            }
        }

        if operation.is_str()
            && (self.str_repr.is_js_string() || *operation == StandardOperation::SliceIsAscii)
        {
            if let Some(lowered) =
                self.lower_str_call(op, *operation, callee, args, track_caller)?
            {
                return Ok(Some(lowered));
            }
        }

        Ok(None)
    }

    fn try_lower_unboxed_string_std_call(
        &mut self,
        op: &Op,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match operation {
            StandardOperation::NativeStrAsStr => {
                if let [s_v] = args {
                    if self.is_unboxed_string_borrow(*s_v) {
                        let bare = self.expr_of(*s_v)?;
                        return Ok(Some(Lowered::value(bare)));
                    }
                }
            }
            StandardOperation::NativeStrLen | StandardOperation::StringLen => {
                if let [s_v] = args {
                    if self.is_unboxed_string_borrow(*s_v) {
                        let bare = self.expr_of(*s_v)?;
                        let empty_only = op.result.is_none_or(|r| {
                            crate::analysis::host_str_region::len_used_only_for_empty_check(
                                self.func, r,
                            )
                        });
                        let expr =
                            if self.is_host_utf16() && !self.is_known_ascii(*s_v) && !empty_only {
                                self.str_len(bare)
                            } else {
                                jsast::member(bare, "length")
                            };
                        return Ok(Some(Lowered::value(expr)));
                    }
                }
            }
            StandardOperation::NativeStrCloneFrom if !self.heap().string_capacity_observed() => {
                if let [dst_v, src_v] = args {
                    if self.is_unboxed_string_borrow(*src_v)
                        && !self.is_unboxed_string_borrow(*dst_v)
                    {
                        let dst = self.expr_of(*dst_v)?;
                        let src = self.expr_of(*src_v)?;
                        return Ok(Some(Lowered::Done(vec![jsast::assign_stmt(
                            jsast::AssignTarget::member(dst, "s"),
                            src,
                        )])));
                    }
                }
            }
            _ => {}
        }
        Ok(None)
    }

    fn lower_call_arguments(
        &mut self,
        callee: &RCallee,
        args: &[ValueId],
        track_caller: CallerLocation,
        physical: Option<&crate::plan::abi_flat::FlatSig>,
    ) -> Res<(Vec<Expr>, bool)> {
        let slice_positions = physical.map_or_else(Vec::new, |sig| sig.slice_jir_positions());
        let byte_str_positions = physical.map_or_else(Vec::new, |sig| sig.byte_str_jir_positions());
        let tagged_positions = physical.map_or_else(Vec::new, |sig| sig.tagged_jir_positions());
        let recursive_positions =
            physical.map_or_else(Vec::new, |sig| sig.recursive_jir_positions());
        let i64_positions = physical.map_or_else(Vec::new, |sig| sig.i64_pair_jir_positions());
        let mut arguments = Vec::with_capacity(args.len());
        let mut owned_virtual_receiver = false;
        for (position, arg) in args.iter().enumerate() {
            if i64_positions.contains(&position) {
                let (lo, hi) = self.pair_of(*arg)?.into_pair();
                arguments.extend([lo, hi]);
                continue;
            }
            if let Some(&(_, bs_mode)) = byte_str_positions
                .iter()
                .find(|(bs_pos, _)| *bs_pos == position)
            {
                let Some(bv) = self.byte_view(*arg) else {
                    return Err(decline(
                        OpClass::Call,
                        "byte_str ABI argument did not survive byte_view_analysis",
                    ));
                };
                match bs_mode {
                    crate::plan::abi_flat::ByteStrParam::Full => {
                        arguments.push(self.byte_view_to_str_expr(*arg)?);
                    }
                    crate::plan::abi_flat::ByteStrParam::Sub => {
                        let base = self.byte_view_base_expr(bv, *arg)?;
                        let off = self.byte_view_off_expr(*arg)?;
                        let len = self.byte_view_len_expr(*arg)?;
                        arguments.extend([base, off, len]);
                    }
                }
                continue;
            }
            let value = if position == 0 && matches!(callee, RCallee::Virtual { .. }) {
                let (value, owned) = self.virtual_receiver(*arg)?;
                owned_virtual_receiver = owned;
                value
            } else if let Some((bv, mat)) = self
                .bstr_enabled()
                .then(|| self.byte_view(*arg).zip(self.lazy_byte_view_mat(*arg)))
                .flatten()
            {
                self.byte_view_materialize_expr(*arg, bv, mat)?
            } else {
                self.expr_of(*arg)?
            };
            if slice_positions.contains(&position) {
                // `reread` preserves inline `{ $b, $o, $l }` literals with zero temp when each
                // extracted property is duplicable while materializing calls/impure expressions
                // once before reading `$b`, `$o`, `$l` (preventing 3x call evaluation).
                let (setup, value) = self.reread(value, &[ptr::BUF, ptr::OFF, ptr::LEN]);
                arguments.extend([
                    sequenced(setup, ptr::slot_buf(value.clone())),
                    ptr::slot_off(value.clone()),
                    ptr::slot_len(value),
                ]);
            } else if let Some((_, shape)) = tagged_positions
                .iter()
                .find(|(tagged_position, _)| *tagged_position == position)
            {
                let Some(keys) = value::tagged_product_keys(self.table, self.interns, shape) else {
                    return Err(decline(
                        OpClass::Call,
                        "tagged argument has an unprintable product shape",
                    ));
                };
                let reads = keys.iter().map(String::as_str).collect::<Vec<_>>();
                let (setup, value) = self.reread(value, &reads);
                let Some(mut lanes) =
                    value::tagged_product_lanes(self.table, self.interns, shape, value)
                else {
                    return Err(decline(
                        OpClass::Call,
                        "tagged argument lanes do not agree with its type",
                    ));
                };
                if let Some(first) = lanes.first_mut() {
                    *first = sequenced(setup, first.clone());
                }
                arguments.extend(lanes);
            } else if let Some((_, shape)) = recursive_positions
                .iter()
                .find(|(recursive_position, _)| *recursive_position == position)
            {
                let Some(keys) = value::recursive_product_keys(self.table, self.interns, shape)
                else {
                    return Err(decline(
                        OpClass::Call,
                        "recursive argument has an unprintable product shape",
                    ));
                };
                let reads = keys.iter().map(String::as_str).collect::<Vec<_>>();
                let (setup, value) = self.reread(value, &reads);
                let Some(mut lanes) =
                    value::recursive_product_lanes(self.table, self.interns, shape, value)
                else {
                    return Err(decline(
                        OpClass::Call,
                        "recursive argument lanes do not agree with its type",
                    ));
                };
                if let Some(first) = lanes.first_mut() {
                    *first = sequenced(setup, first.clone());
                }
                arguments.extend(lanes);
            } else {
                arguments.push(value);
            }
        }
        if let Some(location) = self.caller_location_argument(callee, args.len(), track_caller)? {
            arguments.push(location);
        }
        Ok((arguments, owned_virtual_receiver))
    }

    fn emit_direct_call(
        &mut self,
        op: &Op,
        item: ItemId,
        link_name: StrId,
        effective_args: &[ValueId],
        arguments: Vec<Expr>,
        physical: Option<&crate::plan::abi_flat::FlatSig>,
    ) -> Res<Lowered> {
        let name = match self.call_retargets.get(&item) {
            Some(name) => name.as_str().to_owned(),
            None => self.link_name(link_name)?,
        };
        if physical.is_none() {
            if let Some(helper) =
                self.try_specialized_raw_alloc_helper(&name, op, effective_args, arguments.len())
            {
                return Ok(Lowered::value(shim_call(helper, arguments)));
            }
        }
        let call = jsast::call(jsast::id(name), arguments);
        let tagged = physical
            .and_then(|sig| sig.result.as_ref())
            .and_then(|result| result.tagged())
            .filter(|shape| !shape.is_small_virtual_enum(self.table));
        let is_slice_result = physical
            .and_then(|sig| sig.result.as_ref())
            .is_some_and(|result| result.is_slice());
        let recursive = physical
            .and_then(|sig| sig.result.as_ref())
            .and_then(|result| {
                result
                    .recursive()
                    .cloned()
                    .or_else(|| result.slice_as_recursive())
            });
        let i64_pair = physical
            .and_then(|sig| sig.result.as_ref())
            .is_some_and(|result| result.is_i64_pair());
        if tagged.is_none() && recursive.is_none() && !i64_pair {
            return Ok(Lowered::value(call));
        }
        let spills = self.spills();
        if i64_pair {
            if op.result.is_none() {
                return Ok(Lowered::Done(vec![jsast::expr_stmt(call)]));
            }
            let (bind_lo, lo) = self.temp_var(call);
            let (bind_hi, hi) = self.temp_var(jsast::id(emit::spill_name_of(spills, 1)));
            return Ok(Lowered::Pair(
                vec![bind_lo, bind_hi],
                super::i64_pair::I64PairExpr::from_names(lo, hi),
            ));
        }
        let fields = tagged.map_or_else(
            || {
                recursive
                    .as_ref()
                    .expect("one physical result shape")
                    .fields()
            },
            |tagged| tagged.fields(),
        );
        let may_hold_obj = match (tagged, recursive.as_ref()) {
            (Some(tagged), None) => value::tagged_lane_may_hold_object(tagged),
            (None, Some(recursive)) => {
                value::product_node_lane_may_hold_object(self.table, &recursive.root)
            }
            _ => Vec::new(),
        };
        if op.result.is_none() {
            let mut stmts = vec![jsast::expr_stmt(call)];
            for index in 1..fields {
                if may_hold_obj.get(index as usize).copied().unwrap_or(false) {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(emit::spill_name_of(spills, index)),
                        jsast::undefined(),
                    ));
                }
            }
            return Ok(Lowered::Done(stmts));
        }
        // The call runs before any spill read, then every lane is copied into a local: another
        // flattened call may reuse the module-scope registers before this value is consumed.
        // Object-holding spill registers are cleared to `undefined` right after capture so GC
        // does not retain dead references across calls. Unboxed callers keep the result as a
        // virtual semantic description (`Lowered::Virtual`); escaping `Recursive`/`Slice` callers
        // materialize the canonical object once (`Lowered::Value`).
        let (bind, tag) = self.temp(call);
        let mut prelude = vec![bind];
        let payloads: Vec<Expr> = (1..fields)
            .map(|index| {
                let spill_name = emit::spill_name_of(spills, index);
                let (bind, payload) = self.temp(jsast::id(spill_name.clone()));
                prelude.push(bind);
                if may_hold_obj.get(index as usize).copied().unwrap_or(false) {
                    prelude.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(spill_name),
                        jsast::undefined(),
                    ));
                }
                payload
            })
            .collect();
        let op_result = op.result.expect("checked above");
        if let Some(tagged) = tagged {
            let Some(value) =
                value::tagged_product_value(self.table, self.interns, tagged, tag, payloads)
            else {
                return Err(decline(
                    OpClass::Call,
                    "physical result has an unprintable product shape",
                ));
            };
            return Ok(Lowered::Virtual(prelude, value));
        }
        let recursive = recursive.expect("checked above");
        let mut lanes = Vec::with_capacity(fields as usize);
        lanes.push(tag);
        lanes.extend(payloads);
        let Some(value) =
            value::recursive_product_value(self.table, self.interns, &recursive, lanes)
        else {
            return Err(decline(
                OpClass::Call,
                "physical result has an unprintable product shape",
            ));
        };
        if self.is_flat_result_unboxed_at_site(op_result, is_slice_result) {
            Ok(Lowered::Virtual(prelude, value))
        } else {
            Ok(Lowered::Value(prelude, value))
        }
    }

    fn emit_runtime_call(
        &mut self,
        op: &Op,
        member: StrId,
        args: &[ValueId],
        mut arguments: Vec<Expr>,
    ) -> Res<Lowered> {
        let name = self.link_name(member)?;
        if let Some(helper) =
            self.try_specialized_raw_alloc_helper(&name, op, args, arguments.len())
        {
            return Ok(Lowered::value(shim_call(helper, arguments)));
        }
        if let Some(expr) = super::intrinsics::try_lower_math_runtime_call(&name, &arguments) {
            return Ok(Lowered::value(expr));
        }
        if name == "mires_fmt_float_parts" && args.len() == 7 && arguments.len() == 7 {
            if let Some(is_f32) = self.const_scalar_u128(args[1]) {
                if jsast::is_droppable(&arguments[1]) {
                    arguments.remove(1);
                    let helper = if is_f32 == 0 {
                        ShimHelper::MiresFmtF64Parts
                    } else {
                        ShimHelper::MiresFmtF32Parts
                    };
                    return Ok(Lowered::value(shim_call(helper, arguments)));
                }
            }
        }
        if let Some(lowered) = self.try_lower_host_int_fmt_call(&name, op, args, &arguments)? {
            return Ok(lowered);
        }
        // Host text and UTF-8 byte strings coincide for ASCII arguments.
        let mode = self.str_repr;
        for (argument, arg) in arguments.iter_mut().zip(args.iter()) {
            if mode.is_host_utf16() || (mode.is_bytes() && self.is_known_ascii(*arg)) {
                continue;
            }
            *argument = host::crossing(
                self,
                self.ty_of(*arg)?,
                argument.clone(),
                crate::lower::bstr::Crossing::Out,
            )?;
        }
        let call = jsast::rt_call(name, arguments);
        match op.result {
            Some(result) => Ok(Lowered::value(host::crossing(
                self,
                self.ty_of(result)?,
                call,
                crate::lower::bstr::Crossing::In,
            )?)),
            None => Ok(Lowered::value(call)),
        }
    }

    /// Lowers sysroot `core::fmt::num` host integer formatting hooks
    /// (`mires_fmt_int_{i32,i64,i128,u32,u64,u128}`) directly to inline JS formatting
    /// expressions without emitting any `__rt.*` runtime helper call.
    fn try_lower_host_int_fmt_call(
        &mut self,
        name: &str,
        op: &Op,
        args: &[ValueId],
        arguments: &[Expr],
    ) -> Res<Option<Lowered>> {
        enum IntFmtKind {
            Signed32,
            Signed64,
            Signed128,
            Unsigned32,
            Unsigned64,
            Unsigned128,
        }
        let kind = match name {
            "mires_fmt_int_i32" => IntFmtKind::Signed32,
            "mires_fmt_int_i64" => IntFmtKind::Signed64,
            "mires_fmt_int_i128" => IntFmtKind::Signed128,
            "mires_fmt_int_u32" => IntFmtKind::Unsigned32,
            "mires_fmt_int_u64" => IntFmtKind::Unsigned64,
            "mires_fmt_int_u128" => IntFmtKind::Unsigned128,
            _ => return Ok(None),
        };
        let expected_arity = match kind {
            IntFmtKind::Signed32 | IntFmtKind::Signed64 | IntFmtKind::Signed128 => 1,
            IntFmtKind::Unsigned32 | IntFmtKind::Unsigned64 | IntFmtKind::Unsigned128 => 3,
        };
        if args.len() != expected_arity || arguments.len() != expected_arity {
            return Ok(None);
        }
        let Some(res) = op.result else {
            let stmts: Vec<Stmt> = arguments
                .iter()
                .filter(|expr| !jsast::is_droppable(expr))
                .cloned()
                .map(jsast::expr_stmt)
                .collect();
            return Ok(Some(Lowered::Done(stmts)));
        };

        let mut setup = Vec::new();
        let text = match kind {
            IntFmtKind::Signed32 => jsast::binary(
                jsast::BinOp::Add,
                jsast::string(""),
                value::simplify_i32_wrap(arguments[0].clone()),
            ),
            IntFmtKind::Signed64 => jsast::binary(
                jsast::BinOp::Add,
                jsast::string(""),
                jsast::call(
                    jsast::member(jsast::id("BigInt"), "asIntN"),
                    vec![jsast::num(64), arguments[0].clone()],
                ),
            ),
            IntFmtKind::Signed128 => jsast::binary(
                jsast::BinOp::Add,
                jsast::string(""),
                jsast::call(
                    jsast::member(jsast::id("BigInt"), "asIntN"),
                    vec![jsast::num(128), arguments[0].clone()],
                ),
            ),
            IntFmtKind::Unsigned32 | IntFmtKind::Unsigned64 | IntFmtKind::Unsigned128 => {
                let normalized = match kind {
                    IntFmtKind::Unsigned32 => value::simplify_u32_wrap(arguments[0].clone()),
                    IntFmtKind::Unsigned64 => jsast::call(
                        jsast::member(jsast::id("BigInt"), "asUintN"),
                        vec![jsast::num(64), arguments[0].clone()],
                    ),
                    IntFmtKind::Unsigned128 => jsast::call(
                        jsast::member(jsast::id("BigInt"), "asUintN"),
                        vec![jsast::num(128), arguments[0].clone()],
                    ),
                    IntFmtKind::Signed32 | IntFmtKind::Signed64 | IntFmtKind::Signed128 => {
                        unreachable!()
                    }
                };
                let const_radix = self.const_scalar_u128(args[1]).and_then(|r| {
                    (matches!(r, 2 | 8 | 10 | 16) && jsast::is_droppable(&arguments[1]))
                        .then_some(r as u8)
                });
                let const_upper = self
                    .const_scalar_u128(args[2])
                    .and_then(|u| (u <= 1 && jsast::is_droppable(&arguments[2])).then_some(u != 0));
                match (const_radix, const_upper) {
                    (Some(10), Some(_)) => {
                        jsast::binary(jsast::BinOp::Add, jsast::string(""), normalized)
                    }
                    (Some(radix), Some(upper)) => {
                        let base = jsast::call(
                            jsast::member(normalized, "toString"),
                            vec![jsast::num(f64::from(radix))],
                        );
                        if upper && radix > 10 {
                            jsast::call(jsast::member(base, "toUpperCase"), Vec::new())
                        } else {
                            base
                        }
                    }
                    _ => {
                        // Preserve exact left-to-right argument evaluation order.
                        let u_atom = self.bind_atom(&mut setup, normalized).into_expr();
                        let r_atom = match const_radix {
                            Some(radix) => jsast::num(f64::from(radix)),
                            None => self.bind_atom(&mut setup, arguments[1].clone()).into_expr(),
                        };
                        let up_opt = match const_upper {
                            Some(_) => None,
                            None => {
                                Some(self.bind_atom(&mut setup, arguments[2].clone()).into_expr())
                            }
                        };
                        let formatted =
                            jsast::call(jsast::member(u_atom, "toString"), vec![r_atom]);
                        match (const_upper, up_opt) {
                            (Some(false), None) => formatted,
                            (Some(true), None) => {
                                jsast::call(jsast::member(formatted, "toUpperCase"), Vec::new())
                            }
                            (_, Some(up_atom)) => {
                                let (bind_s, s_id) = self.temp(formatted);
                                setup.push(bind_s);
                                jsast::cond(
                                    jsast::binary(jsast::BinOp::StrictNe, up_atom, jsast::num(0)),
                                    jsast::call(
                                        jsast::member(s_id.clone(), "toUpperCase"),
                                        Vec::new(),
                                    ),
                                    s_id,
                                )
                            }
                            (None, None) => unreachable!(),
                        }
                    }
                }
            }
        };

        // Formatted integer digits (`-`, `0-9`, `a-f`, `A-F`) are strictly ASCII, so `Bytes` and
        // `HostUtf16` `&str` representations coincide directly without `__rt.bstr_in` / `hstr_in`.
        let lowered = if self.str_repr.is_fat() {
            host::crossing(
                self,
                self.ty_of(res)?,
                text,
                crate::lower::bstr::Crossing::In,
            )?
        } else {
            text
        };
        Ok(Some(Lowered::Value(setup, lowered)))
    }

    /// `slot` is absolute: `first_method_vtable_slot` counts the three header entries, so it
    /// indexes the array `vtable.rs` builds directly.
    ///
    /// Under `ReleaseSpeed`, when `self.vtable_pics` records `1..=4` live vtables for the
    /// receiver's `dyn` principal trait with concrete direct targets at `slot`, emits a guarded
    /// polymorphic inline cache (`m === vt0 ? fn0(d, ...) : ... : m[slot](d, ...)`) so V8/JSC can
    /// inline each monomorphic target while keeping the fallback 100% sound in open worlds.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "test entry point delegating to emit_virtual_call_with_op"
        )
    )]
    fn emit_virtual_call(
        &mut self,
        slot: u32,
        receiver_ty: crate::jir::types::TypeId,
        arg_values: &[ValueId],
        result: Option<ValueId>,
        arguments: Vec<Expr>,
        owned_virtual_receiver: bool,
    ) -> Res<Lowered> {
        self.emit_virtual_call_with_op(VirtualCallSite {
            call_op: None,
            slot,
            receiver_ty,
            arg_values,
            result,
            arguments,
            owned_virtual_receiver,
        })
    }

    fn emit_virtual_call_with_op(&mut self, site: VirtualCallSite<'_>) -> Res<Lowered> {
        let VirtualCallSite {
            call_op,
            slot,
            receiver_ty,
            arg_values,
            result,
            arguments,
            owned_virtual_receiver,
        } = site;
        let Some((receiver, rest)) = arguments.split_first() else {
            return Err(decline(
                OpClass::Call,
                "a virtual call takes at least a receiver",
            ));
        };
        let arg0_ty = arg_values.first().and_then(|&v| self.ty_of(v).ok());
        let (mut prelude, receiver, data) = if !owned_virtual_receiver
            && arg0_ty.is_some_and(|ty| self.is_dispatch_from_dyn_struct(ty))
        {
            self.lower_dispatch_from_dyn_struct_receiver(
                receiver.clone(),
                arg0_ty.expect("checked is_some_and"),
                0,
            )?
        } else {
            let (setup, receiver) = self.reread(receiver.clone(), &[ptr::META, ptr::PTR]);
            let data = jsast::member(receiver.clone(), ptr::PTR);
            let data = if owned_virtual_receiver {
                super::shim_call(mires_runtime::rt_helper::ShimHelper::Unref, vec![data])
            } else {
                data
            };
            (
                setup.map(jsast::expr_stmt).into_iter().collect(),
                receiver,
                data,
            )
        };

        if matches!(
            self.opts.profile(),
            Some(mires_object::opts::Profile::ReleaseSpeed)
        ) && slot >= 3
            && !self.plans.vtable_pics.is_empty()
            && arg_values.len() == arguments.len()
        {
            if let Some(principal) = self.dyn_principal_of(receiver_ty) {
                if let Some(entries) = self.env.plans.vtable_pics.get(&principal) {
                    let call_arg_tys: Option<Vec<crate::jir::types::TypeId>> = arg_values
                        .iter()
                        .skip(1)
                        .map(|&v| self.ty_of(v).ok().map(|ty| self.table.peeled(ty)))
                        .collect();
                    let call_ret_ty: Option<Option<crate::jir::types::TypeId>> =
                        result.and_then(|r| {
                            self.ty_of(r)
                                .ok()
                                .map(|ty| (!self.table.is_zst(ty)).then(|| self.table.peeled(ty)))
                        });
                    if let Some(call_arg_tys) = call_arg_tys {
                        let excluded_vtables = excluded_pic_vtables(
                            &self.env,
                            call_op,
                            slot,
                            receiver_ty,
                            arg_values,
                            result,
                        );
                        // Filter by call-site parameter arity, non-receiver arg types, and return
                        // type before enforcing `MAX_VIRTUAL_PIC_TARGETS`, excluding any vtables
                        // already rejected on dominating SSA `OpKind::VtableEq` false-edges so
                        // open-world SSA PIC fallbacks never emit duplicate JS ternary checks.
                        let mut matched_count = 0usize;
                        let mut grouped: Vec<(Vec<&str>, &str)> = Vec::new();
                        for entry in entries {
                            let Some(method) = entry.methods.get(&slot) else {
                                continue;
                            };
                            if !method.matches_call_site(
                                arguments.len(),
                                &call_arg_tys,
                                call_ret_ty,
                            ) {
                                continue;
                            }
                            if excluded_vtables.contains(entry.vtable.as_str()) {
                                continue;
                            }
                            matched_count += 1;
                            if matched_count > super::unsize::MAX_VIRTUAL_PIC_TARGETS {
                                grouped.clear();
                                break;
                            }
                            if let Some((vts, _)) =
                                grouped.iter_mut().find(|(_, m)| *m == method.name.as_str())
                            {
                                vts.push(entry.vtable.as_str());
                            } else {
                                grouped.push((vec![entry.vtable.as_str()], method.name.as_str()));
                            }
                        }
                        if !grouped.is_empty() {
                            let vt_tmp = self.alloc_temp();
                            prelude.push(jsast::expr_stmt(jsast::assign(
                                jsast::AssignTarget::ident(vt_tmp.clone()),
                                jsast::member(receiver, ptr::META),
                            )));
                            let vt_id = jsast::id(vt_tmp);

                            let mut call_args = Vec::with_capacity(1 + rest.len());
                            let data_arg = if is_trivial_pic_arg(&data) {
                                data
                            } else {
                                let tmp = self.alloc_temp();
                                prelude.push(jsast::expr_stmt(jsast::assign(
                                    jsast::AssignTarget::ident(tmp.clone()),
                                    data,
                                )));
                                jsast::id(tmp)
                            };
                            call_args.push(data_arg);
                            for arg in rest {
                                if is_trivial_pic_arg(arg) {
                                    call_args.push(arg.clone());
                                } else {
                                    let tmp = self.alloc_temp();
                                    prelude.push(jsast::expr_stmt(jsast::assign(
                                        jsast::AssignTarget::ident(tmp.clone()),
                                        arg.clone(),
                                    )));
                                    call_args.push(jsast::id(tmp));
                                }
                            }

                            // Build the guarded PIC ternary right-to-left ending in the exact
                            // fallback `vt[slot](d, ...args)`.
                            let mut expr = jsast::call(
                                jsast::index(vt_id.clone(), jsast::num(f64::from(slot))),
                                call_args.clone(),
                            );
                            for (vts, method_name) in grouped.into_iter().rev() {
                                let mut test = jsast::binary(
                                    jsast::BinOp::StrictEq,
                                    vt_id.clone(),
                                    jsast::id(vts[0]),
                                );
                                for &vt_name in &vts[1..] {
                                    let eq = jsast::binary(
                                        jsast::BinOp::StrictEq,
                                        vt_id.clone(),
                                        jsast::id(vt_name),
                                    );
                                    test = jsast::binary(jsast::BinOp::Or, test, eq);
                                }
                                let direct_call =
                                    jsast::call(jsast::id(method_name), call_args.clone());
                                expr = jsast::cond(test, direct_call, expr);
                            }
                            return Ok(Lowered::Value(prelude, expr));
                        }
                    }
                }
            }
        }

        let mut call_args = vec![data];
        call_args.extend(rest.iter().cloned());
        let call = jsast::call(vtable_slot(receiver, f64::from(slot)), call_args);
        Ok(Lowered::Value(prelude, call))
    }

    fn dyn_principal_of(
        &self,
        ty: crate::jir::types::TypeId,
    ) -> Option<mires_object::jir::semantic::TraitRefKey> {
        let mut cur = self.table.peeled(ty);
        for _ in 0..4 {
            match &self.table.get(cur)?.kind {
                mires_object::jir::types::TypeKind::Dynamic { principal, .. } => return *principal,
                mires_object::jir::types::TypeKind::Reference { pointee, .. }
                | mires_object::jir::types::TypeKind::RawPointer { pointee, .. } => {
                    cur = self.table.peeled(*pointee);
                }
                _ => return None,
            }
        }
        None
    }

    /// The fat pointer a virtual call dispatches through.
    ///
    /// An owned trait-object receiver reaches JIR-R as `Deref(BorrowView(..))`: the `Deref` is the
    /// unsized `dyn Trait` place rustc passes, while the synthetic view is its `{ ptr, meta }` ABI
    /// value. Ordinary dereferences read the concrete value behind `ptr`; virtual dispatch needs
    /// the view itself so it can select `meta[slot]` and pass `ptr` to the selected method.
    fn virtual_receiver(&mut self, receiver: ValueId) -> Res<(Expr, bool)> {
        let mut value = receiver;
        for _ in 0..8 {
            let Some(def) = self.def_of(value) else {
                break;
            };
            match &def.kind {
                OpKind::Move(inner) | OpKind::Copy(inner) => value = *inner,
                OpKind::Deref(pointer)
                    if matches!(
                        value::kind(self.table, self.ty_of(value)?),
                        Some(mires_object::jir::types::TypeKind::Dynamic { .. })
                    ) =>
                {
                    return Ok((self.expr_of(*pointer)?, true));
                }
                _ => break,
            }
        }
        // `Box<dyn Trait>` / `Pin<Box<dyn Trait>>` / `*[const|mut] dyn Trait` peel to a raw
        // pointer whose direct pointee is `TypeKind::Dynamic`: unsizing stored the bare reference
        // in `.$p`, whereas concrete `self: Box<Self>` methods expect the raw box slot, recovered
        // via `__rt.unref(.$p)`. (`Rc<dyn Trait>` / `Arc<dyn Trait>` point to unsized-tail
        // `RcInner<dyn Trait>`, not bare `Dynamic`, so `fatten_tail` kept their raw slot intact.)
        let raw_dyn_ptr = matches!(
            value::kind(self.table, self.table.peeled(self.ty_of(receiver)?)),
            Some(mires_object::jir::types::TypeKind::RawPointer { pointee, .. })
                if matches!(
                    value::kind(self.table, self.table.peeled(*pointee)),
                    Some(mires_object::jir::types::TypeKind::Dynamic { .. })
                )
        );
        Ok((self.expr_of(receiver)?, raw_dyn_ptr))
    }

    /// Returns `true` when `ty` (after transparent peeling) is a non-transparent `DispatchFromDyn`
    /// struct wrapper such as un-erased `Rc<dyn Trait>`, `Arc<dyn Trait>`, `Pin<Rc<dyn Trait>>`,
    /// or `Box<dyn Trait, CustomAlloc>` containing a single fat `dyn` pointer field.
    fn is_dispatch_from_dyn_struct(&self, ty: crate::jir::types::TypeId) -> bool {
        let peeled = self.table.peeled(ty);
        self.table.is_indirect(peeled) && find_dispatch_dyn_field(self.table, peeled, 0).is_some()
    }

    /// Unwraps a non-transparent `DispatchFromDyn` struct receiver (`{ ptr: { $p, $m }, ... }`),
    /// returning `(prelude_stmts, fat_ptr_expr, rebuilt_concrete_receiver)` so virtual dispatch
    /// reads the vtable from the inner fat pointer (`fat.$m[slot]`) and passes the reconstructed
    /// concrete receiver struct (`{ ptr: fat.$p, ... }`, or `__rt.unref(fat.$p)` for raw direct
    /// `dyn` pointees such as `Box<dyn Trait, CustomAlloc>`) to the target method.
    fn lower_dispatch_from_dyn_struct_receiver(
        &mut self,
        receiver: Expr,
        ty: crate::jir::types::TypeId,
        depth: u32,
    ) -> Res<(Vec<Stmt>, Expr, Expr)> {
        if depth >= 16 {
            return Err(decline(
                OpClass::Call,
                "`DispatchFromDyn` receiver wrapper nesting deeper than 16 levels",
            ));
        }
        let table = self.table;
        let peeled = table.peeled(ty);
        if let Some(needs_unref) = dispatch_dyn_ptr_needs_unref(table, peeled) {
            let (setup, fat) = self.reread(receiver, &[ptr::META, ptr::PTR]);
            let data = jsast::member(fat.clone(), ptr::PTR);
            let data = if needs_unref {
                super::shim_call(ShimHelper::Unref, vec![data])
            } else {
                data
            };
            return Ok((setup.map(jsast::expr_stmt).into_iter().collect(), fat, data));
        }
        let Some(dyn_field_idx) = find_dispatch_dyn_field(table, peeled, depth) else {
            return Err(decline(
                OpClass::Call,
                "unsupported `DispatchFromDyn` virtual receiver struct layout",
            ));
        };
        let Some(mires_object::jir::types::TypeKind::Adt {
            kind: mires_object::jir::types::AdtKind::Struct { fields, .. },
            ..
        }) = value::kind(table, peeled)
        else {
            return Err(decline(
                OpClass::Call,
                "`DispatchFromDyn` receiver is not a struct",
            ));
        };
        let omit_zst = value::can_omit_zst_struct_fields(table, self.interns, peeled);
        let mut retained: Vec<(usize, String, crate::jir::types::TypeId)> =
            Vec::with_capacity(fields.len());
        for (idx, field) in fields.iter().enumerate() {
            if omit_zst && table.is_zst(field.ty) {
                continue;
            }
            let Some(key) = value::key_name(self.interns, field.key) else {
                continue;
            };
            retained.push((idx, key, field.ty));
        }
        let read_refs: Vec<&str> = retained.iter().map(|(_, k, _)| k.as_str()).collect();
        let (setup, src) = self.reread(receiver, &read_refs);
        let mut prelude: Vec<Stmt> = setup.map(jsast::expr_stmt).into_iter().collect();
        let mut fat_out: Option<Expr> = None;
        let mut entries: Vec<(String, Expr)> = Vec::with_capacity(retained.len());
        for (idx, key, field_ty) in retained {
            let field_expr = jsast::member(src.clone(), key.clone());
            if idx == dyn_field_idx {
                let (inner_prelude, fat, thin_field) =
                    self.lower_dispatch_from_dyn_struct_receiver(field_expr, field_ty, depth + 1)?;
                prelude.extend(inner_prelude);
                fat_out = Some(fat);
                entries.push((key, thin_field));
            } else {
                entries.push((key, field_expr));
            }
        }
        let Some(fat) = fat_out else {
            return Err(decline(
                OpClass::Call,
                "`DispatchFromDyn` receiver field was omitted during lowering",
            ));
        };
        let rebuilt = jsast::object(entries);
        Ok((prelude, fat, rebuilt))
    }

    /// The trailing caller `Location` argument of a call, or `None` when the callee takes none
    /// (`intrinsics.rs::caller_location_argument`).
    ///
    /// `Some(fact)` is a concrete call site the encoder resolved. `None` is only ambiguous inside
    /// a `#[track_caller]` body, where a callee that tracks its caller is handed this body's own
    /// `$loc` instead: the driver's item index answers which, and its parameter count is checked
    /// against the argument list so a disagreement declines rather than mis-shapes the call.
    fn caller_location_argument(
        &mut self,
        callee: &RCallee,
        args: usize,
        track_caller: CallerLocation,
    ) -> Res<Option<Expr>> {
        if let RCallee::Direct { item, .. } = callee {
            if self
                .plans
                .items
                .get(item)
                .is_some_and(|entry| !entry.caller_location)
            {
                return Ok(None);
            }
        }
        match track_caller {
            CallerLocation::NotTracked => return Ok(None),
            CallerLocation::Forward => {
                if !self.func.sig.abi.caller_location {
                    return Err(decline(
                        OpClass::Call,
                        "a `#[track_caller]` forwarding call inside a non-`#[track_caller]` body",
                    ));
                }
                return Ok(Some(jsast::id(CALLER_LOCATION_PARAM)));
            }
            CallerLocation::Site(fact) => {
                let Some(fact) = self.interns.source_fact(fact) else {
                    return Err(decline(
                        OpClass::Call,
                        "a `#[track_caller]` call whose caller location fact is not in the interns",
                    ));
                };
                return Ok(Some(self.caller_location_value(fact)?));
            }
            CallerLocation::None => {}
        }
        if !self.func.sig.abi.caller_location {
            return Ok(None);
        }
        // Inside a `#[track_caller]` body. Only a resolved Rust item can itself be
        // `#[track_caller]`: a foreign symbol, a `__rt` member, and a function pointer never are.
        let item = match callee {
            RCallee::Direct { item, .. } => *item,
            RCallee::Foreign { .. }
            | RCallee::Runtime { .. }
            | RCallee::Indirect { .. }
            | RCallee::Virtual { .. }
            | RCallee::Nop => return Ok(None),
        };
        match self.callee_takes_caller_location(item, args)? {
            true => Ok(Some(jsast::id(CALLER_LOCATION_PARAM))),
            false => Ok(None),
        }
    }

    /// Whether the callee item takes a trailing caller `Location`, checked against its parameter
    /// count.
    fn callee_takes_caller_location(&self, item: ItemId, args: usize) -> Res<bool> {
        let Some(entry) = self.plans.items.get(&item) else {
            // The callee is not in the program at all: typically a `ub_checks` precondition shim
            // that mono collection never emitted, left behind in an unreachable branch. Forward
            // `$loc` to match the `#[track_caller]` shim ABI; reaching the call is a
            // `ReferenceError` either way.
            return Ok(true);
        };
        // A missing ABI (`None`) is distinct from a known zero-argument function (`Some(0)`).
        // Never infer caller-location forwarding from a default parameter count.
        let Some(params) = entry.params else {
            return Err(decline(
                OpClass::Call,
                "a call inside a `#[track_caller]` body whose callee records no parameter shape",
            ));
        };
        if params != args + usize::from(entry.caller_location) {
            return Err(decline(
                OpClass::Call,
                format!(
                    "a call passing {args} arguments to a callee that takes {params} parameters"
                ),
            ));
        }
        Ok(entry.caller_location)
    }

    /// Routes raw allocator calls (`__rust_alloc*` / `__rg_alloc*` / `alloc*` including mangled
    /// `RCallee::Direct` shims recognized by `is_raw_alloc_shim_name`) based on solved `ptr_world`:
    /// - `World2Linear` -> `w2_alloc` / `w2_alloc_zeroed` / `w2_realloc` / `w2_dealloc`.
    /// - `MixedStraddling` with `scalar_only_raw_alloc` -> `alloc_raw_u8` / `alloc_raw_u8_zeroed`
    ///   (byte-granular `Uint8Array` backing avoiding `_arr_scalar_proxy` Proxies).
    fn try_specialized_raw_alloc_helper(
        &self,
        name: &str,
        op: &Op,
        args: &[ValueId],
        arg_count: usize,
    ) -> Option<ShimHelper> {
        #[derive(Clone, Copy)]
        enum Kind {
            Alloc,
            AllocZeroed,
            Realloc,
            Dealloc,
        }
        let kind = match name {
            "__rust_alloc" | "__rg_alloc" | "alloc" => Kind::Alloc,
            "__rust_alloc_zeroed" | "__rg_alloc_zeroed" | "alloc_zeroed" => Kind::AllocZeroed,
            "__rust_realloc" | "__rg_realloc" | "realloc" => Kind::Realloc,
            "__rust_dealloc" | "__rg_dealloc" | "dealloc" => Kind::Dealloc,
            _ if crate::analysis::ptr_world::is_raw_alloc_shim_name(name) => {
                if name.contains("dealloc") {
                    Kind::Dealloc
                } else if name.contains("realloc") {
                    Kind::Realloc
                } else if name.contains("zeroed") {
                    Kind::AllocZeroed
                } else {
                    Kind::Alloc
                }
            }
            _ => return None,
        };
        let (expected_arity, ptr_val) = match kind {
            Kind::Alloc | Kind::AllocZeroed => (2, op.result),
            Kind::Realloc => (4, args.first().copied().or(op.result)),
            Kind::Dealloc => (3, args.first().copied()),
        };
        if arg_count != expected_arity {
            return None;
        }
        let ptr_v = ptr_val?;
        let summary = self.ptr_summary_of_val(Some(ptr_v));
        if summary.world.is_world2_linear() {
            return Some(match kind {
                Kind::Alloc => ShimHelper::W2Alloc,
                Kind::AllocZeroed => ShimHelper::W2AllocZeroed,
                Kind::Realloc => ShimHelper::W2Realloc,
                Kind::Dealloc => ShimHelper::W2Dealloc,
            });
        }
        if summary.scalar_only_raw_alloc {
            return match kind {
                Kind::Alloc => Some(ShimHelper::AllocRawU8),
                Kind::AllocZeroed => Some(ShimHelper::AllocRawU8Zeroed),
                Kind::Realloc | Kind::Dealloc => None,
            };
        }
        None
    }

    /// An interned link name, as a `String`.
    fn link_name(&self, id: StrId) -> Res<String> {
        self.interns.str(id).map(str::to_owned).ok_or_else(|| {
            decline(
                OpClass::Call,
                "a callee whose link name is not in the interns",
            )
        })
    }

    /// Lowers `<f64 as alloc::string::SpecToString>::spec_to_string(&f64) -> String` directly
    /// through `__rt.native_f64_to_string` when universal `NativeString` (`{ s, cap }`) is active,
    /// avoiding `core::fmt::Formatter` and `mires_fmt_float_parts`.
    fn try_lower_f64_spec_to_string(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        use mires_object::jir::types::{FloatWidth, TypeKind};
        let [f64_ref] = args else {
            return Ok(None);
        };
        let ref_ty = self.ty_of(*f64_ref)?;
        let Some(pointee) = value::pointee_of(self.table, ref_ty) else {
            return Ok(None);
        };
        if !matches!(
            value::kind(self.table, self.table.peeled(pointee)),
            Some(TypeKind::Float(FloatWidth::F64))
        ) {
            return Ok(None);
        }
        let ref_expr = self.expr_of(*f64_ref)?;
        if op.result.is_none() {
            let stmts = if jsast::is_droppable(&ref_expr) {
                Vec::new()
            } else {
                vec![jsast::expr_stmt(ref_expr)]
            };
            return Ok(Some(Lowered::Done(stmts)));
        }
        let loaded = self.deref_read_val(pointee, ref_expr, Some(*f64_ref));
        let formatted = shim_call(ShimHelper::NativeF64ToString, vec![loaded]);
        if self.heap().string_capacity_observed() {
            let (bind, res_id) = self.temp(formatted);
            let str_obj = jsast::object_of(vec![
                ("s", jsast::member(res_id.clone(), "text")),
                ("cap", jsast::member(res_id, "cap")),
            ]);
            Ok(Some(Lowered::Value(vec![bind], str_obj)))
        } else {
            let str_obj = jsast::object_of(vec![("s", jsast::member(formatted, "text"))]);
            Ok(Some(Lowered::value(str_obj)))
        }
    }

    /// Lowers `<Int as ToString>::to_string(&Int) -> String` directly into a native
    /// `{ s, cap }` `String` when universal `NativeString` is active. Decimal integer
    /// digits are pure ASCII, so `"" + val` is identical in both `Bytes` and `HostUtf16`
    /// string representations and `cap === s.length`.
    fn try_lower_int_to_string(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        use mires_object::jir::types::{IntWidth, RepresentationCandidate, TypeKind};
        let [int_ref] = args else {
            return Ok(None);
        };
        if self.is_split_i64_ptr(*int_ref)
            || self.is_soa_ptr(*int_ref)
            || self.pair_arrays().elem_ptrs.contains_key(int_ref)
            || self.unboxed_map_key_cell(*int_ref).is_some()
            || self.is_by_value_opt_ref_unwrap(*int_ref)
        {
            return Ok(None);
        }
        let ref_ty = self.ty_of(*int_ref)?;
        let Some(pointee) = value::pointee_of(self.table, ref_ty) else {
            return Ok(None);
        };
        let Some(TypeKind::Integer { signed, width }) =
            value::kind(self.table, self.table.peeled(pointee))
        else {
            return Ok(None);
        };
        let signed = *signed;
        let width = *width;
        if let Some(res) = op.result {
            let res_ty = self.ty_of(res)?;
            if !self
                .table
                .get(self.table.peeled(res_ty))
                .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
            {
                return Ok(None);
            }
        }
        let ref_expr = self.expr_of(*int_ref)?;
        if op.result.is_none() {
            let stmts = if jsast::is_droppable(&ref_expr) {
                Vec::new()
            } else {
                vec![jsast::expr_stmt(ref_expr)]
            };
            return Ok(Some(Lowered::Done(stmts)));
        }
        let loaded = self.deref_read_val(pointee, ref_expr, Some(*int_ref));
        let val_expr = if !signed && width == IntWidth::W32 {
            value::simplify_u32_wrap(loaded)
        } else {
            loaded
        };
        let text = jsast::binary(jsast::BinOp::Add, jsast::string(""), val_expr);
        if self.heap().string_capacity_observed() {
            let (bind, str_id) = self.temp(text);
            let str_obj = jsast::object_of(vec![
                ("s", str_id.clone()),
                ("cap", jsast::member(str_id, "length")),
            ]);
            Ok(Some(Lowered::Value(vec![bind], str_obj)))
        } else {
            Ok(Some(Lowered::value(jsast::object_of(vec![("s", text)]))))
        }
    }

    /// Lowers `<bool as ToString>::to_string(&bool) -> String` directly into a native
    /// `{ s, cap }` `String` when universal `NativeString` is active.
    fn try_lower_bool_to_string(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        use mires_object::jir::types::{RepresentationCandidate, TypeKind};
        let [bool_ref] = args else {
            return Ok(None);
        };
        if self.is_soa_ptr(*bool_ref)
            || self.unboxed_map_key_cell(*bool_ref).is_some()
            || self.is_by_value_opt_ref_unwrap(*bool_ref)
        {
            return Ok(None);
        }
        let ref_ty = self.ty_of(*bool_ref)?;
        let Some(pointee) = value::pointee_of(self.table, ref_ty) else {
            return Ok(None);
        };
        if !matches!(
            value::kind(self.table, self.table.peeled(pointee)),
            Some(TypeKind::Bool)
        ) {
            return Ok(None);
        }
        if let Some(res) = op.result {
            let res_ty = self.ty_of(res)?;
            if !self
                .table
                .get(self.table.peeled(res_ty))
                .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
            {
                return Ok(None);
            }
        }
        let ref_expr = self.expr_of(*bool_ref)?;
        if op.result.is_none() {
            let stmts = if jsast::is_droppable(&ref_expr) {
                Vec::new()
            } else {
                vec![jsast::expr_stmt(ref_expr)]
            };
            return Ok(Some(Lowered::Done(stmts)));
        }
        let loaded = self.deref_read_val(pointee, ref_expr, Some(*bool_ref));
        let text = jsast::cond(loaded, jsast::string("true"), jsast::string("false"));
        if self.heap().string_capacity_observed() {
            let (bind, str_id) = self.temp(text);
            let str_obj = jsast::object_of(vec![
                ("s", str_id.clone()),
                ("cap", jsast::member(str_id, "length")),
            ]);
            Ok(Some(Lowered::Value(vec![bind], str_obj)))
        } else {
            Ok(Some(Lowered::value(jsast::object_of(vec![("s", text)]))))
        }
    }

    /// Lowers MIR-inlined unpadded `<f64|f32 as Display>::fmt` (`core::fmt::float::mires_pad_float`
    /// with `mode == 1`, `param == 0`, constant default `FormattingOptions`, and `&mut String`
    /// `NativeString` buffer) directly to `__rt.native_f64_to_string` / `__rt.native_f32_to_string`,
    /// letting post-opt DCE drop the local `Formatter`, `String as fmt::Write` vtable,
    /// `mires_pad_float`, and `mires_fmt_float_parts`.
    fn is_default_formatting_options(&self, mut opt_v: ValueId) -> bool {
        use mires_object::jir::semantic::ConstTree;
        use mires_object::jir::types::{AdtKind, FieldKey, TypeKind};
        const DEFAULT_FMT_FLAGS: u128 = ((' ' as u32) | (3 << 29)) as u128;

        for _ in 0..8 {
            let Some(def) = self.def_of(opt_v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(inner) | OpKind::Move(inner) => opt_v = *inner,
                OpKind::Const(ConstTree::Aggregate(cfields)) => {
                    let Ok(opt_ty) = self.ty_of(opt_v) else {
                        return false;
                    };
                    let Some(TypeKind::Adt {
                        kind:
                            AdtKind::Struct {
                                fields: ofields, ..
                            },
                        ..
                    }) = value::kind(self.table, self.table.peeled(opt_ty))
                    else {
                        return false;
                    };
                    if ofields.len() != cfields.len() {
                        return false;
                    }
                    let mut flags_ok = false;
                    for (of, cf) in ofields.iter().zip(cfields) {
                        if self.table.is_zst(of.ty) {
                            continue;
                        }
                        let ConstTree::Scalar { bits, .. } = cf else {
                            return false;
                        };
                        match of.key {
                            FieldKey::Name(k) if self.interns.str(k) == Some("flags") => {
                                if *bits != DEFAULT_FMT_FLAGS {
                                    return false;
                                }
                                flags_ok = true;
                            }
                            FieldKey::Name(k)
                                if matches!(self.interns.str(k), Some("width" | "precision")) =>
                            {
                                if *bits != 0 {
                                    return false;
                                }
                            }
                            _ => return false,
                        }
                    }
                    return flags_ok;
                }
                OpKind::Aggregate {
                    ty: opt_ty,
                    variant: 0,
                    active_field: None,
                    fields: afields,
                } => {
                    let Some(TypeKind::Adt {
                        kind:
                            AdtKind::Struct {
                                fields: ofields, ..
                            },
                        ..
                    }) = value::kind(self.table, self.table.peeled(*opt_ty))
                    else {
                        return false;
                    };
                    if ofields.len() != afields.len() {
                        return false;
                    }
                    let mut flags_ok = false;
                    for (of, &af) in ofields.iter().zip(afields) {
                        if self.table.is_zst(of.ty) {
                            continue;
                        }
                        let Some(bits) = self.const_scalar_u128(af) else {
                            return false;
                        };
                        match of.key {
                            FieldKey::Name(k) if self.interns.str(k) == Some("flags") => {
                                if bits != DEFAULT_FMT_FLAGS {
                                    return false;
                                }
                                flags_ok = true;
                            }
                            FieldKey::Name(k)
                                if matches!(self.interns.str(k), Some("width" | "precision")) =>
                            {
                                if bits != 0 {
                                    return false;
                                }
                            }
                            _ => return false,
                        }
                    }
                    return flags_ok;
                }
                _ => return false,
            }
        }
        false
    }

    fn resolve_native_string_dyn_buf_cell(
        &self,
        mut buf_v: ValueId,
    ) -> Option<crate::jir::repr::CellId> {
        use mires_object::jir::types::{AllocatorIdentity, RepresentationCandidate, TypeKind};
        for _ in 0..8 {
            let def = self.def_of(buf_v)?;
            match &def.kind {
                OpKind::Copy(inner)
                | OpKind::Move(inner)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: inner,
                    ..
                } => buf_v = *inner,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: inner,
                    from,
                    to,
                } => {
                    let Some(TypeKind::Reference {
                        pointee: from_pt,
                        mutable: true,
                    }) = value::kind(self.table, self.table.peeled(*from))
                    else {
                        return None;
                    };
                    let Some(TypeKind::Reference {
                        pointee: to_pt,
                        mutable: true,
                    }) = value::kind(self.table, self.table.peeled(*to))
                    else {
                        return None;
                    };
                    if !matches!(
                        value::kind(self.table, self.table.peeled(*to_pt)),
                        Some(TypeKind::Dynamic { .. })
                    ) {
                        return None;
                    }
                    let str_desc = self.table.get(self.table.peeled(*from_pt))?;
                    if str_desc.candidate() != RepresentationCandidate::String
                        || str_desc.allocator() != AllocatorIdentity::Global
                    {
                        return None;
                    }
                    let mut sref = *inner;
                    for _ in 0..8 {
                        let sdef = self.def_of(sref)?;
                        match &sdef.kind {
                            OpKind::Copy(x)
                            | OpKind::Move(x)
                            | OpKind::Cast {
                                kind: CastKind::Subtype,
                                v: x,
                                ..
                            } => sref = *x,
                            OpKind::BorrowView {
                                root: Root::Cell(c),
                                path,
                                mutable: true,
                            } if path.is_empty() => return Some(*c),
                            _ => return None,
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    fn try_lower_unpadded_float_pad_call(
        &mut self,
        op: &Op,
        callee: &RCallee,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        use mires_object::jir::types::{AdtKind, FieldKey, TypeKind};

        let RCallee::Direct { item, .. } = callee else {
            return Ok(None);
        };
        let Some(entry) = self.plans.items.get(item) else {
            return Ok(None);
        };
        if !entry.is_core || !crate::lower::js::emit::names_lang_fn(&entry.name, "mires_pad_float")
        {
            return Ok(None);
        }
        if self.abi_plan().is_some_and(|abi| {
            abi.call_signature(*item)
                .is_some_and(|sig| sig.result.is_some())
        }) {
            return Ok(None);
        }
        let [fmt_ref, val_v, is_f32_v, mode_v, param_v] = args else {
            return Ok(None);
        };
        let is_f32 = match self.const_scalar_u128(*is_f32_v) {
            Some(0) => false,
            Some(1) => true,
            _ => return Ok(None),
        };
        // Only mode=1, param=0 is unpadded Display shortest decimal (mode=1, param=1 is Debug).
        if self.const_scalar_u128(*mode_v) != Some(1) || self.const_scalar_u128(*param_v) != Some(0)
        {
            return Ok(None);
        }
        // Trace `fmt_ref` to a local `Formatter` cell with a single store and no other borrows.
        let mut cur_fmt = *fmt_ref;
        let mut fmt_cell = None;
        for _ in 0..8 {
            let Some(def) = self.def_of(cur_fmt) else {
                break;
            };
            match &def.kind {
                OpKind::Copy(inner)
                | OpKind::Move(inner)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: inner,
                    ..
                } => cur_fmt = *inner,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    mutable: true,
                } if path.is_empty() => {
                    fmt_cell = Some((*cell, cur_fmt));
                    break;
                }
                _ => break,
            }
        }
        let Some((fmt_cell, borrow_val)) = fmt_cell else {
            return Ok(None);
        };
        // Inspect all ops touching `fmt_cell`: require exactly one `CellStore`, no `CellLoad`
        // (constant options checks must already have been folded), no `SetField`/`RawView`, and
        // `borrow_val` as the sole `BorrowView` of `fmt_cell`.
        let mut fmt_init = None;
        let mut borrow_count = 0usize;
        for block in &self.func.blocks {
            for b_op in block.all_ops() {
                match &b_op.kind {
                    OpKind::CellAlloc(c) if *c == fmt_cell => {}
                    OpKind::CellStore { cell, v } if *cell == fmt_cell => {
                        if fmt_init.is_some() {
                            return Ok(None);
                        }
                        fmt_init = Some(*v);
                    }
                    OpKind::CellLoad(c) if *c == fmt_cell => return Ok(None),
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    } if *c == fmt_cell => {
                        if b_op.result != Some(borrow_val) {
                            return Ok(None);
                        }
                        borrow_count += 1;
                    }
                    OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Cell(c),
                        ..
                    } if *c == fmt_cell => return Ok(None),
                    _ => {}
                }
            }
        }
        let Some(mut fmt_init_v) = fmt_init else {
            return Ok(None);
        };
        if borrow_count != 1 {
            return Ok(None);
        }
        // `fmt_init_v` must be an `Aggregate` constructing `Formatter { options, buf }`.
        let (fmt_ty, fmt_fields) = loop {
            let Some(def) = self.def_of(fmt_init_v) else {
                return Ok(None);
            };
            match &def.kind {
                OpKind::Copy(inner) | OpKind::Move(inner) => fmt_init_v = *inner,
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields,
                } => break (*ty, fields.as_slice()),
                _ => return Ok(None),
            }
        };
        let Some(TypeKind::Adt {
            kind: AdtKind::Struct {
                fields: sfields, ..
            },
            ..
        }) = value::kind(self.table, self.table.peeled(fmt_ty))
        else {
            return Ok(None);
        };
        if sfields.len() != fmt_fields.len() {
            return Ok(None);
        }
        let mut options_val = None;
        let mut buf_val = None;
        for (sf, &fv) in sfields.iter().zip(fmt_fields) {
            if self.table.is_zst(sf.ty) {
                continue;
            }
            match sf.key {
                FieldKey::Name(k) if self.interns.str(k) == Some("options") => {
                    options_val = Some(fv);
                }
                FieldKey::Name(k) if self.interns.str(k) == Some("buf") => {
                    buf_val = Some(fv);
                }
                _ => return Ok(None),
            }
        }
        let (Some(opt_v), Some(buf_v)) = (options_val, buf_val) else {
            return Ok(None);
        };
        if !self.is_default_formatting_options(opt_v) {
            return Ok(None);
        }
        let Some(str_cell) = self.resolve_native_string_dyn_buf_cell(buf_v) else {
            return Ok(None);
        };
        let ok_expr = if let Some(res) = op.result {
            let res_ty = self.ty_of(res)?;
            let peeled = self.table.peeled(res_ty);
            let variants = self.table.variants(peeled);
            let Some(ok_idx) = variants
                .iter()
                .position(|v| value::variant_name(self.interns, v) == "Ok")
            else {
                return Ok(None);
            };
            if variants[ok_idx]
                .fields
                .iter()
                .any(|f| !self.table.is_zst(f.ty))
            {
                return Ok(None);
            }
            let Some(ok_val) =
                value::enum_value(self.table, self.interns, res_ty, ok_idx as u32, Vec::new())
            else {
                return Ok(None);
            };
            Some(ok_val)
        } else {
            None
        };

        let val_expr = self.expr_of(*val_v)?;
        let str_expr = self.cell_expr(str_cell)?;
        let helper = if is_f32 {
            ShimHelper::NativeF32ToString
        } else {
            ShimHelper::NativeF64ToString
        };
        let (bind_txt, txt_id) =
            self.temp(jsast::member(shim_call(helper, vec![val_expr]), "text"));
        let mut prelude = vec![
            bind_txt,
            jsast::assign_stmt(
                jsast::AssignTarget::member(str_expr.clone(), "s"),
                jsast::binary(
                    jsast::BinOp::Add,
                    jsast::member(str_expr.clone(), "s"),
                    txt_id,
                ),
            ),
        ];
        if self.heap().string_capacity_observed() {
            prelude.push(jsast::if_(
                jsast::binary(
                    jsast::BinOp::Gt,
                    jsast::member(jsast::member(str_expr.clone(), "s"), "length"),
                    jsast::member(str_expr.clone(), "cap"),
                ),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::member(str_expr.clone(), "cap"),
                    jsast::member(jsast::member(str_expr, "s"), "length"),
                )],
            ));
        }
        match ok_expr {
            Some(expr) => Ok(Some(Lowered::Value(prelude, expr))),
            None => Ok(Some(Lowered::Done(std::mem::take(&mut prelude)))),
        }
    }

    /// Whether `lower_drop(root, path, glue)` provably skips the drop without reading `root`'s
    /// runtime value (emitting at most non-droppable inline operand expressions).
    ///
    /// Shared by [`Self::lower_drop`] and [`Self::lower_native_map_op`] so dead-result fast paths
    /// never omit a binding that a downstream `Drop` would still read.
    pub(super) fn drop_is_noop_in_js(&self, root: &Root, path: &[Proj], glue: DropGlue) -> bool {
        if matches!(glue, DropGlue::None) {
            return true;
        }
        if self.heap().native_string_enabled()
            && crate::analysis::heap::drop_targets_native_string(self.func, self.table, root, path)
        {
            return true;
        }
        if crate::analysis::heap::drop_targets_noop_native_vec_for_heap(
            self.func,
            self.table,
            self.interns,
            root,
            path,
            self.heap(),
        ) {
            return true;
        }
        if self.plans.soa.is_some_and(|soa| {
            !soa.is_empty()
                && (matches!(
                    glue,
                    DropGlue::Direct(target)
                        if self
                            .interns
                            .str(target.link_name)
                            .is_some_and(|s| soa.is_noop_drop_fn_str(s))
                ) || self.drop_place_targets_soa(root, path))
        }) {
            return true;
        }
        if crate::analysis::heap::drop_targets_unboxed_box(
            self.func,
            self.table,
            self.heap(),
            root,
            path,
        ) {
            return true;
        }
        if let DropGlue::Direct(target) = glue {
            if self.opts.is_optimized() && !self.call_retargets.contains_key(&target.item) {
                if self
                    .interns
                    .str(target.link_name)
                    .and_then(|s| self.plans.repr.rc_cell_ops.and_then(|m| m.get(s)))
                    .is_some_and(|inline| {
                        inline
                            .rc_payload
                            .as_ref()
                            .is_some_and(RcPayloadKind::is_rcfree)
                    })
                {
                    return true;
                }
                if path.is_empty()
                    && (self.heap().native_string_enabled()
                        || (self.heap().native_vec_enabled()
                            && !self.heap().non_rc_raw_alloc_reachable()))
                {
                    if let Some(root_ty) = self.func.root_ty(*root) {
                        if !crate::analysis::heap::ty_effectively_needs_drop_for_heap(
                            self.table,
                            root_ty,
                            self.heap(),
                            &BTreeSet::new(),
                        ) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// A `Drop` op: the glue called with a reference to the place.
    fn lower_drop(&mut self, root: &Root, path: &[Proj], glue: DropGlue) -> Res<Lowered> {
        let drop_noop_nstr = self.heap().native_string_enabled()
            && crate::analysis::heap::drop_targets_native_string(self.func, self.table, root, path);
        let drop_noop_nvec = crate::analysis::heap::drop_targets_noop_native_vec_for_heap(
            self.func,
            self.table,
            self.interns,
            root,
            path,
            self.heap(),
        );
        if drop_noop_nstr || drop_noop_nvec {
            let mut stmts = Vec::new();
            if path.is_empty() {
                if let Root::Value(v) = root {
                    if self.is_inline(*v) {
                        let expr = self.expr_of(*v)?;
                        if !jsast::is_droppable(&expr) {
                            stmts.push(jsast::expr_stmt(expr));
                        }
                    }
                }
            }
            return Ok(Lowered::Done(stmts));
        }
        if self.drop_is_noop_in_js(root, path, glue) {
            let mut stmts = Vec::new();
            if let Root::Value(v) = root {
                if self.is_inline(*v) {
                    let expr = self.expr_of(*v)?;
                    if !jsast::is_droppable(&expr) {
                        stmts.push(jsast::expr_stmt(expr));
                    }
                }
            }
            for step in path {
                if let Proj::Index(idx) = step {
                    if self.is_inline(*idx) {
                        let expr = self.expr_of(*idx)?;
                        if !jsast::is_droppable(&expr) {
                            stmts.push(jsast::expr_stmt(expr));
                        }
                    }
                }
            }
            return Ok(Lowered::Done(stmts));
        }
        match glue {
            DropGlue::None => unreachable!("handled by drop_is_noop_in_js"),
            DropGlue::Direct(target) => {
                let item = target.item;
                let link_name = target.link_name;
                // Inline direct `DropGlue(Rc<T>)` / `DropGlue(Arc<T>)` for committed `rc_counted`
                // (`GcBox1`) types so local drops decrement `$rc` directly without boxing the
                // receiver into a `{ $b, $o }` slot.
                if self.opts.is_optimized() && !self.call_retargets.contains_key(&item) {
                    if let Some(inline) = self
                        .interns
                        .str(link_name)
                        .and_then(|s| self.plans.repr.rc_cell_ops.and_then(|m| m.get(s)))
                        .cloned()
                    {
                        if let Some(RcPayloadKind::Counted {
                            indirect,
                            intrusive,
                            detail: RcCountedDetail::Drop { elem_drop_glue },
                            ..
                        }) = inline.rc_payload
                        {
                            let walk = self.walk_place(root, path)?;
                            let rc_val = self.read_place(&walk.place);
                            let cell_expr = if inline.rc_direct {
                                rc_val
                            } else {
                                jsast::member(rc_val, "ptr")
                            };
                            let mut stmts = Vec::new();
                            let c_id = self.bind_ident_or_temp(cell_expr, &mut stmts);
                            if let Some(glue) = elem_drop_glue {
                                stmts.push(jsast::if_(
                                    jsast::binary(
                                        jsast::BinOp::StrictEq,
                                        rc_counted_dec_expr(c_id.clone()),
                                        jsast::num(0),
                                    ),
                                    vec![jsast::expr_stmt(jsast::call(
                                        jsast::id(glue.as_str()),
                                        vec![rc_counted_ref_to_v(indirect, intrusive, c_id)],
                                    ))],
                                ));
                            } else {
                                stmts.push(jsast::expr_stmt(rc_counted_dec_expr(c_id)));
                            }
                            return Ok(Lowered::Done(stmts));
                        }
                    }
                    // Also inline `DropGlue(Option<Rc<T>>)` / `DropGlue(Option<Arc<T>>)` for
                    // exact unpeeled `NullNiche` `Option` wrapping a direct committed `rc_counted`
                    // `Rc`/`Arc`, avoiding `{ $b, $o }` slot allocation and wrapper calls.
                    if let Some(rc_drop) = self.inline_option_rc_counted_drop(root, path) {
                        let walk = self.walk_place(root, path)?;
                        let opt_val = self.read_place(&walk.place);
                        let mut stmts = Vec::new();
                        let c_id = self.bind_ident_or_temp(opt_val, &mut stmts);
                        let dec_stmt = if let Some(glue) = rc_drop.elem_drop_glue {
                            jsast::if_(
                                jsast::binary(
                                    jsast::BinOp::StrictEq,
                                    rc_counted_dec_expr(c_id.clone()),
                                    jsast::num(0),
                                ),
                                vec![jsast::expr_stmt(jsast::call(
                                    jsast::id(glue.as_str()),
                                    vec![rc_counted_ref_to_v(
                                        rc_drop.indirect,
                                        rc_drop.intrusive,
                                        c_id.clone(),
                                    )],
                                ))],
                            )
                        } else {
                            jsast::expr_stmt(rc_counted_dec_expr(c_id.clone()))
                        };
                        stmts.push(jsast::if_(
                            jsast::binary(jsast::BinOp::StrictNe, c_id, jsast::null()),
                            vec![dec_stmt],
                        ));
                        return Ok(Lowered::Done(stmts));
                    }
                    // Inline non-recursive droppable unboxed `Box<T, Global>` and `NullNiche`
                    // `Option<Box<T, Global>>` drops directly to `drop_glue_T(b)` /
                    // `if (b !== null) drop_glue_T(b)`, avoiding a transient `{ $b: [b], $o: 0 }`
                    // slot allocation at the drop site while keeping recursive `Box<T>` routed
                    // through `DropGlue(Box<T>)` (preserving O(1)-stack `tail_call` loopification).
                    if let Some(lowered) = self.try_lower_inline_unboxed_box_drop(root, path)? {
                        return Ok(lowered);
                    }
                    // Inline direct `OpKind::Drop` for `NativeRc`, `NativeWeak`, and `NullNiche`
                    // `Option<direct NativeRc / NativeWeak>`, avoiding `{ $b, $o }` slot boxing
                    // and `drop_in_place` wrapper calls.
                    if self.heap().native_rc_enabled() {
                        if let Some(lowered) = self.try_lower_inline_native_rc_drop(root, path)? {
                            return Ok(lowered);
                        }
                    }
                }
                // Elide direct drops of bare `core::option::Option<T>` values and non-escaping
                // cells whose value is statically known to be `Option::None` (e.g., after
                // dominating absent-key `NativeMap::insert` folding). Done in JS lowering rather
                // than JIR-SSA DCE so the JIR-SSA interpreter's drop trace stays unchanged.
                if self.opts.is_optimized()
                    && path.is_empty()
                    && self.is_known_none_option_root(root)?
                {
                    let mut stmts = Vec::new();
                    if let Root::Value(v) = root {
                        if self.is_inline(*v) {
                            let expr = self.expr_of(*v)?;
                            if !jsast::is_droppable(&expr) {
                                stmts.push(jsast::expr_stmt(expr));
                            }
                        }
                    }
                    return Ok(Lowered::Done(stmts));
                }
                // Guard bare `core::option::Option<T>` (`NullNiche`) drops with `if (val !== null)`
                // so `None` skips both slot-box allocation and the `drop_in_place` call.
                let null_niche_guard = if self.opts.is_optimized() && path.is_empty() {
                    let root_check = match root {
                        Root::Value(v) if !self.is_inline(*v) => {
                            let ty = self.ty_of(*v)?;
                            let expr = self.expr_of(*v)?;
                            matches!(expr, Expr::Ident(_)).then_some((ty, expr))
                        }
                        Root::Cell(cell) => Some((self.cell_ty(*cell)?, self.cell_expr(*cell)?)),
                        _ => None,
                    };
                    root_check.and_then(|(ty, expr)| {
                        // Never peel transparent/newtype-erased wrappers (e.g. an RAII guard
                        // `struct ResetOnDrop(Option<T>)` with a custom `Drop` impl whose drop
                        // must still execute when the inner `Option` is `None`).
                        if self.table.peeled(ty) != ty {
                            return None;
                        }
                        let desc = self.table.get(ty)?;
                        (desc.boundary_kind() == mires_object::jir::types::BoundaryKind::Option
                            && matches!(
                                self.table.enum_repr(ty),
                                Some(mires_object::jir::types::EnumRepr::Specialized(
                                    mires_object::jir::types::SpecializedEnumRepr::NullNiche { .. }
                                ))
                            ))
                        .then_some(expr)
                    })
                } else {
                    None
                };
                let argument = self.borrow_view(root, path, true)?;
                let target = self
                    .call_retargets
                    .get(&item)
                    .map(|name| name.as_str().to_owned())
                    .map(Ok)
                    .unwrap_or_else(|| self.link_name(link_name))?;
                let drop_stmt = jsast::expr_stmt(jsast::call(jsast::id(target), vec![argument]));
                if let Some(guard_expr) = null_niche_guard {
                    Ok(Lowered::Done(vec![jsast::if_(
                        jsast::binary(jsast::BinOp::StrictNe, guard_expr, jsast::null()),
                        vec![drop_stmt],
                    )]))
                } else {
                    Ok(Lowered::Done(vec![drop_stmt]))
                }
            }
            // A trait object's glue is slot 0 of the receiver's vtable, called with the data
            // pointer and skipped when the slot is null.
            DropGlue::Dynamic => {
                let value = self.borrow_view(root, path, true)?;
                let (setup, receiver) = self.reread(value, &[ptr::META, ptr::PTR]);
                let slot = vtable_slot(receiver.clone(), VTABLE_DROP_SLOT);
                let mut out: Vec<Stmt> = setup.map(jsast::expr_stmt).into_iter().collect();
                out.push(jsast::if_(
                    jsast::binary(jsast::BinOp::StrictNe, slot.clone(), jsast::null()),
                    vec![jsast::expr_stmt(jsast::call(
                        slot,
                        vec![jsast::member(receiver, ptr::PTR)],
                    ))],
                ));
                Ok(Lowered::Done(out))
            }
        }
    }

    fn try_lower_inline_unboxed_box_drop(
        &mut self,
        root: &Root,
        path: &[Proj],
    ) -> Res<Option<Lowered>> {
        let Some((pointee_glue, nullable)) = self.inline_unboxed_box_drop(root, path) else {
            return Ok(None);
        };
        let walk = self.walk_place(root, path)?;
        let val_expr = self.read_place(&walk.place);
        if nullable {
            let mut stmts = Vec::new();
            let b_id = self.bind_ident_or_temp(val_expr, &mut stmts);
            stmts.push(jsast::if_(
                jsast::binary(jsast::BinOp::StrictNe, b_id.clone(), jsast::null()),
                vec![jsast::expr_stmt(jsast::call(
                    jsast::id(pointee_glue),
                    vec![b_id],
                ))],
            ));
            Ok(Some(Lowered::Done(stmts)))
        } else {
            Ok(Some(Lowered::Done(vec![jsast::expr_stmt(jsast::call(
                jsast::id(pointee_glue),
                vec![val_expr],
            ))])))
        }
    }

    fn inline_unboxed_box_drop(&self, root: &Root, path: &[Proj]) -> Option<(String, bool)> {
        if self.heap().unboxed_box_types().is_empty() {
            return None;
        }
        let mut cur_ty = self.func.root_ty(*root)?;
        for proj in path {
            match proj {
                Proj::Deref => cur_ty = value::pointee_of(self.table, cur_ty)?,
                Proj::Field { ty, .. } => cur_ty = *ty,
                Proj::Downcast { .. } | Proj::Subslice { .. } => {}
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let Some(
                        mires_object::jir::types::TypeKind::Array { element, .. }
                        | mires_object::jir::types::TypeKind::Slice(element),
                    ) = self.table.get(self.table.peeled(cur_ty)).map(|d| &d.kind)
                    else {
                        return None;
                    };
                    cur_ty = *element;
                }
            }
        }
        let (box_ty, nullable) = if self.heap().is_unboxed_box_ty(self.table, cur_ty) {
            (cur_ty, false)
        } else {
            if self.table.peeled(cur_ty) != cur_ty || self.table.is_indirect(cur_ty) {
                return None;
            }
            let desc = self.table.get(cur_ty)?;
            if desc.boundary_kind() != mires_object::jir::types::BoundaryKind::Option
                || desc.layout.has_own_drop()
            {
                return None;
            }
            let mires_object::jir::types::EnumRepr::Specialized(
                mires_object::jir::types::SpecializedEnumRepr::NullNiche {
                    none_variant,
                    some_variant,
                },
            ) = self.table.enum_repr(cur_ty)?
            else {
                return None;
            };
            let mires_object::jir::types::TypeKind::Adt {
                kind: mires_object::jir::types::AdtKind::Enum { variants, .. },
                ..
            } = &desc.kind
            else {
                return None;
            };
            let none_v = variants.get(none_variant)?;
            let some_v = variants.get(some_variant)?;
            if !none_v.fields.is_empty() || some_v.fields.len() != 1 {
                return None;
            }
            let payload_ty = some_v.fields.iter().next()?.ty;
            if !self.heap().is_unboxed_box_ty(self.table, payload_ty) {
                return None;
            }
            (payload_ty, true)
        };
        if crate::analysis::heap::is_drop_free_unboxed_box_ty(self.table, box_ty, self.heap()) {
            return None;
        }
        let mires_object::jir::types::TypeKind::Adt { args, .. } = &self.table.get(box_ty)?.kind
        else {
            return None;
        };
        let &pointee_ty = args.first()?;
        if !self.table.is_indirect(pointee_ty)
            || ty_transitively_reaches(self.table, pointee_ty, box_ty)
        {
            return None;
        }
        let glue = self.plans.drop_glue.get(&pointee_ty)?;
        if super::host::is_known_noop_drop_glue(self, glue) {
            return None;
        }
        Some((glue.clone(), nullable))
    }

    fn inline_option_rc_counted_drop(
        &self,
        root: &Root,
        path: &[Proj],
    ) -> Option<InlineOptionRcDrop> {
        let rc_cell_ops = self.plans.repr.rc_cell_ops?;
        let mut cur_ty = self.func.root_ty(*root)?;
        for proj in path {
            match proj {
                Proj::Deref => cur_ty = value::pointee_of(self.table, cur_ty)?,
                Proj::Field { ty, .. } => cur_ty = *ty,
                Proj::Downcast { .. } | Proj::Subslice { .. } => {}
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let Some(
                        mires_object::jir::types::TypeKind::Array { element, .. }
                        | mires_object::jir::types::TypeKind::Slice(element),
                    ) = self.table.get(self.table.peeled(cur_ty)).map(|d| &d.kind)
                    else {
                        return None;
                    };
                    cur_ty = *element;
                }
            }
        }
        if self.table.peeled(cur_ty) != cur_ty || self.table.is_indirect(cur_ty) {
            return None;
        }
        let desc = self.table.get(cur_ty)?;
        if desc.boundary_kind() != mires_object::jir::types::BoundaryKind::Option {
            return None;
        }
        let mires_object::jir::types::EnumRepr::Specialized(
            mires_object::jir::types::SpecializedEnumRepr::NullNiche {
                none_variant,
                some_variant,
            },
        ) = self.table.enum_repr(cur_ty)?
        else {
            return None;
        };
        let mires_object::jir::types::TypeKind::Adt {
            kind: mires_object::jir::types::AdtKind::Enum { variants, .. },
            ..
        } = &desc.kind
        else {
            return None;
        };
        let none_v = variants.get(none_variant)?;
        let some_v = variants.get(some_variant)?;
        if !none_v.fields.is_empty() || some_v.fields.len() != 1 {
            return None;
        }
        let payload_ty = some_v.fields.iter().next()?.ty;
        if self.table.is_indirect(payload_ty) {
            return None;
        }
        let payload_desc = self.table.get(payload_ty)?;
        if !matches!(
            payload_desc.candidate(),
            mires_object::jir::types::RepresentationCandidate::Rc
                | mires_object::jir::types::RepresentationCandidate::Arc
        ) {
            return None;
        }
        let drop_name = self.plans.drop_glue.get(&payload_ty)?;
        let inline = rc_cell_ops.get(drop_name.as_str())?;
        if !inline.rc_direct || inline.op != StandardOperation::RcDrop {
            return None;
        }
        let Some(RcPayloadKind::Counted {
            indirect,
            intrusive,
            detail: RcCountedDetail::Drop { elem_drop_glue },
            ..
        }) = inline.rc_payload.as_ref()
        else {
            return None;
        };
        Some(InlineOptionRcDrop {
            indirect: *indirect,
            intrusive: *intrusive,
            elem_drop_glue: elem_drop_glue.clone(),
        })
    }

    fn is_known_none_option_value(&self, mut v: ValueId, none_var: u32) -> bool {
        for _ in 0..16 {
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                OpKind::Aggregate {
                    variant,
                    active_field: None,
                    fields,
                    ..
                } => return *variant == none_var && fields.is_empty(),
                OpKind::Const(mires_object::jir::semantic::ConstTree::Variant {
                    variant,
                    fields,
                }) => return variant.as_u32() == none_var && fields.is_empty(),
                _ => return false,
            }
        }
        false
    }

    fn is_known_none_option_root(&mut self, root: &Root) -> Res<bool> {
        match root {
            Root::Value(v) => {
                let ty = self.ty_of(*v)?;
                let Some(none_var) = bare_option_none_variant(self.table, ty) else {
                    return Ok(false);
                };
                Ok(self.is_known_none_option_value(*v, none_var))
            }
            Root::Cell(cell) => {
                let ty = self.cell_ty(*cell)?;
                let Some(none_var) = bare_option_none_variant(self.table, ty) else {
                    return Ok(false);
                };
                if self.state.known_none_option_cells.is_none() {
                    let n = self.func.cells.len();
                    let mut escaped = mires_object::index_vec::IndexVec::from_elem(false, n);
                    let mut all_stores_none = mires_object::index_vec::IndexVec::from_elem(true, n);
                    let mut store_count = vec![0u32; n];
                    let cell_none_var: Vec<Option<u32>> = self
                        .func
                        .cells
                        .iter()
                        .map(|def| bare_option_none_variant(self.table, def.ty))
                        .collect();
                    for block in &self.func.blocks {
                        for op in block.all_ops() {
                            match &op.kind {
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    ..
                                } => {
                                    escaped[*c] = true;
                                }
                                OpKind::Drop {
                                    root: Root::Cell(c),
                                    path,
                                    glue,
                                } if !path.is_empty() || matches!(glue, DropGlue::Dynamic) => {
                                    escaped[*c] = true;
                                }
                                OpKind::CellStore { cell: c, v } => {
                                    let ci = c.0 as usize;
                                    store_count[ci] = store_count[ci].saturating_add(1);
                                    if all_stores_none[*c] {
                                        let ok = cell_none_var[ci].is_some_and(|nv| {
                                            self.is_known_none_option_value(*v, nv)
                                        });
                                        if !ok {
                                            all_stores_none[*c] = false;
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    for (ci, count) in store_count.into_iter().enumerate() {
                        if count == 0 || cell_none_var[ci].is_none() {
                            all_stores_none[mires_jir_ssa::repr::CellId(ci as u32)] = false;
                        }
                    }
                    self.state.known_none_option_cells = Some(super::KnownNoneOptionCells {
                        escaped,
                        all_stores_none,
                    });
                }
                let summary = self
                    .state
                    .known_none_option_cells
                    .as_ref()
                    .expect("initialized above");
                if summary.escaped[*cell] {
                    return Ok(false);
                }
                if summary.all_stores_none[*cell] {
                    return Ok(true);
                }
                let Some((bb, oi)) = self.state.cur_op_loc else {
                    return Ok(false);
                };
                let plain = &self.func.blocks[bb].plain_ops;
                let limit = (oi as usize).min(plain.len());
                for prev in plain[..limit].iter().rev() {
                    match &prev.kind {
                        OpKind::CellStore { cell: c, v } if *c == *cell => {
                            return Ok(self.is_known_none_option_value(*v, none_var));
                        }
                        OpKind::CellAlloc(c) if *c == *cell => return Ok(false),
                        _ => {}
                    }
                }
                Ok(false)
            }
        }
    }
}

struct InlineOptionRcDrop {
    indirect: bool,
    intrusive: bool,
    elem_drop_glue: Option<crate::item::JsName>,
}

/// Iterative worklist check returning `true` iff `target` is transitively reachable inside `start`
/// (used to keep recursive `Box<T>` drops routed through `DropGlue(Box<T>)` so `tail_call`
/// loopification stays active on deep recursive structures).
fn ty_transitively_reaches(
    table: &mires_object::jir::types::TypeTable,
    start: mires_object::jir::types::TypeId,
    target: mires_object::jir::types::TypeId,
) -> bool {
    use mires_object::jir::types::{AdtKind, TypeKind};
    let mut visited = BTreeSet::new();
    let mut stack = vec![start];
    while let Some(ty) = stack.pop() {
        if ty == target {
            return true;
        }
        if !visited.insert(ty) {
            continue;
        }
        let Some(desc) = table.get(ty) else {
            continue;
        };
        match &desc.kind {
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element) => stack.push(*element),
            TypeKind::Adt { args, kind, .. } => {
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        stack.extend(fields.iter().map(|f| f.ty));
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            stack.extend(v.fields.iter().map(|f| f.ty));
                        }
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
            }
            _ => {}
        }
    }
    false
}

/// Returns the zero-field `None` variant index of a bare `core::option::Option<T>`.
///
/// Rejects transparent/newtype wrappers (`peeled(ty) != ty`) so a custom `Drop` impl on a wrapper
/// like `struct Guard(Option<T>)` is never skipped when the inner `Option` is `None`.
fn bare_option_none_variant(
    table: &mires_object::jir::types::TypeTable,
    ty: mires_object::jir::types::TypeId,
) -> Option<u32> {
    if table.peeled(ty) != ty {
        return None;
    }
    let desc = table.get(ty)?;
    if desc.boundary_kind() != mires_object::jir::types::BoundaryKind::Option {
        return None;
    }
    let variants = table.variants(ty);
    if variants.len() != 2 {
        return None;
    }
    let mut none_var = None;
    let mut some_var = None;
    for (idx, v) in variants.iter().enumerate() {
        match v.fields.as_slice() {
            [] => none_var = Some(idx as u32),
            [_] => some_var = Some(idx as u32),
            _ => return None,
        }
    }
    some_var?;
    none_var
}

/// `receiver.meta[slot]`: one entry of the vtable a fat pointer carries.
pub fn is_trivial_pic_arg(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Ident(_) | Expr::Num(_) | Expr::Bool(_) | Expr::Null | Expr::Undefined
    )
}

fn vtable_slot(receiver: Expr, slot: f64) -> Expr {
    jsast::index(super::ptr::meta(receiver), jsast::num(slot))
}

fn pointee_reaches_dyn(
    table: &mires_object::jir::types::TypeTable,
    mut pointee: mires_object::jir::types::TypeId,
) -> bool {
    for _ in 0..16 {
        let p = table.peeled(pointee);
        if matches!(
            value::kind(table, p),
            Some(mires_object::jir::types::TypeKind::Dynamic { .. })
        ) {
            return true;
        }
        if let Some(tail) = table.unsized_tail(p) {
            pointee = tail.ty;
            continue;
        }
        return false;
    }
    false
}

/// If `ty` (after transparent peeling) is a fat `dyn` reference or raw pointer, returns
/// `Some(needs_unref)` where `needs_unref` is `true` iff `ty` is a raw pointer directly to
/// `TypeKind::Dynamic` (matching [`JsCx::virtual_receiver`]'s `Box<dyn Trait>` rule).
fn dispatch_dyn_ptr_needs_unref(
    table: &mires_object::jir::types::TypeTable,
    ty: mires_object::jir::types::TypeId,
) -> Option<bool> {
    let peeled = table.peeled(ty);
    match value::kind(table, peeled) {
        Some(mires_object::jir::types::TypeKind::Reference { pointee, .. })
            if pointee_reaches_dyn(table, *pointee) =>
        {
            Some(false)
        }
        Some(mires_object::jir::types::TypeKind::RawPointer { pointee, .. }) => {
            if matches!(
                value::kind(table, table.peeled(*pointee)),
                Some(mires_object::jir::types::TypeKind::Dynamic { .. })
            ) {
                Some(true)
            } else if pointee_reaches_dyn(table, *pointee) {
                Some(false)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Finds the unique non-ZST field index inside a non-transparent `DispatchFromDyn` struct `ty`
/// that carries the inner fat `dyn` pointer (recursively through nested wrapper structs).
fn find_dispatch_dyn_field(
    table: &mires_object::jir::types::TypeTable,
    ty: mires_object::jir::types::TypeId,
    depth: u32,
) -> Option<usize> {
    if depth >= 16 {
        return None;
    }
    let peeled = table.peeled(ty);
    let mires_object::jir::types::TypeKind::Adt {
        kind: mires_object::jir::types::AdtKind::Struct { fields, .. },
        ..
    } = value::kind(table, peeled)?
    else {
        return None;
    };
    let mut found = None;
    for (idx, field) in fields.iter().enumerate() {
        if table.is_zst(field.ty) {
            continue;
        }
        let field_has_dyn = dispatch_dyn_ptr_needs_unref(table, field.ty).is_some()
            || find_dispatch_dyn_field(table, field.ty, depth + 1).is_some();
        if field_has_dyn {
            if found.is_some() {
                return None;
            }
            found = Some(idx);
        }
    }
    found
}

fn peel_vtable_receiver(env: &super::LowerEnv<'_>, mut v: ValueId) -> ValueId {
    for _ in 0..16 {
        let Some(def) = env.def_of(v) else {
            break;
        };
        match &def.kind {
            OpKind::Copy(inner)
            | OpKind::Move(inner)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: inner,
                ..
            } => v = *inner,
            OpKind::Deref(pointer)
                if env.ty_of(v).ok().is_some_and(|ty| {
                    matches!(
                        value::kind(env.table, ty),
                        Some(mires_object::jir::types::TypeKind::Dynamic { .. })
                    )
                }) =>
            {
                v = *pointer;
            }
            _ => break,
        }
    }
    v
}

fn resolve_vtable_eq_scrut(
    env: &super::LowerEnv<'_>,
    mut v: ValueId,
) -> Option<(ValueId, StrId, bool)> {
    let mut negated = false;
    for _ in 0..16 {
        let def = env.def_of(v)?;
        match &def.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => v = *inner,
            OpKind::Unary {
                op: UnaryOp::Not,
                v: inner,
                ..
            } => {
                negated = !negated;
                v = *inner;
            }
            OpKind::VtableEq { fat, vtable } => return Some((*fat, *vtable, negated)),
            _ => return None,
        }
    }
    None
}

fn switch_false_vtable_eq(
    env: &super::LowerEnv<'_>,
    pred: RBlockId,
    cur: RBlockId,
) -> Option<(ValueId, StrId)> {
    let RTerm::Switch {
        scrut,
        scrut_ty,
        cases,
        default,
    } = &env.func.blocks[pred].term
    else {
        return None;
    };
    let (eq_fat, vtable, negated) = resolve_vtable_eq_scrut(env, *scrut)?;
    let (false_val, true_val) = if negated {
        (1u128, 0u128)
    } else {
        (0u128, 1u128)
    };
    if cases
        .iter()
        .any(|c| c.value != false_val && c.target.block == cur)
    {
        return None;
    }
    let guaranteed_false = if default.block == cur {
        let is_bool = matches!(
            env.table.get(env.table.peeled(*scrut_ty)).map(|d| &d.kind),
            Some(mires_object::jir::types::TypeKind::Bool)
        );
        is_bool && cases.iter().any(|c| c.value == true_val)
    } else {
        cases
            .iter()
            .any(|c| c.value == false_val && c.target.block == cur)
    };
    guaranteed_false.then_some((eq_fat, vtable))
}

fn find_virtual_call_block(
    env: &super::LowerEnv<'_>,
    call_op: Option<&Op>,
    slot: u32,
    receiver_ty: crate::jir::types::TypeId,
    arg_values: &[ValueId],
    result: Option<ValueId>,
) -> Option<RBlockId> {
    if let Some(res) = result {
        if let Some(Some((bi, _))) = env.defs.get(res) {
            return Some(RBlockId(*bi));
        }
    }
    if let Some(op_ref) = call_op {
        return env.func.blocks.iter_enumerated().find_map(|(bi, block)| {
            block
                .all_ops()
                .any(|cand| std::ptr::eq(cand, op_ref))
                .then_some(bi)
        });
    }
    let mut matched: Option<RBlockId> = None;
    for (bi, block) in env.func.blocks.iter_enumerated() {
        for op in block.all_ops() {
            if op.result != result {
                continue;
            }
            if let OpKind::Call {
                callee: RCallee::Virtual { slot: s, receiver },
                args,
                ..
            } = &op.kind
            {
                if *s == slot && *receiver == receiver_ty && args.as_slice() == arg_values {
                    if matched.is_some() && matched != Some(bi) {
                        return None;
                    }
                    matched = Some(bi);
                }
            }
        }
    }
    matched
}

/// Collects vtable symbols already proven `receiver.$m !== vtable` on dominating single-predecessor
/// false-arms of `OpKind::VtableEq` switches so Phase-C virtual-call PIC emission skips them.
fn excluded_pic_vtables<'a>(
    env: &super::LowerEnv<'a>,
    call_op: Option<&Op>,
    slot: u32,
    receiver_ty: crate::jir::types::TypeId,
    arg_values: &[ValueId],
    result: Option<ValueId>,
) -> BTreeSet<&'a str> {
    let mut excluded = BTreeSet::new();
    let Some(&receiver_val) = arg_values.first() else {
        return excluded;
    };
    let has_vtable_eq = env.func.blocks.iter().any(|b| {
        b.plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::VtableEq { .. }))
    });
    if !has_vtable_eq {
        return excluded;
    }
    let Some(call_bb) =
        find_virtual_call_block(env, call_op, slot, receiver_ty, arg_values, result)
    else {
        return excluded;
    };
    let doms = Dominators::of(env.func);
    if !doms.is_reachable(call_bb) {
        return excluded;
    }
    let target_fat = peel_vtable_receiver(env, receiver_val);
    let mut cur = call_bb;
    for _ in 0..=env.func.blocks.len() {
        let mut preds = doms.preds[cur]
            .iter()
            .copied()
            .filter(|&p| doms.is_reachable(p));
        if let (Some(pred), None) = (preds.next(), preds.next()) {
            if let Some((eq_fat, vt_str)) = switch_false_vtable_eq(env, pred, cur) {
                if peel_vtable_receiver(env, eq_fat) == target_fat {
                    if let Some(vt_name) = env.interns.str(vt_str) {
                        excluded.insert(vt_name);
                    }
                }
            }
        }
        match doms.idom[cur] {
            Some(idom) if idom != cur => cur = idom,
            _ => break,
        }
    }
    excluded
}

#[cfg(test)]
mod pic_suppression_tests {
    use std::collections::BTreeMap;

    use mires_jir_ssa::repr::{
        BlockTarget, Carrier, Func, Op, OpKind, RBlock, RBlockId, RCallee, RTerm, SwitchCase,
        ValueDef, ValueId,
    };
    use mires_jsast::jsast;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, DefinitionId, ItemId, Signature,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeId, TypeKind,
    };
    use mires_object::opts::{OptimizerConfig, Opts, Profile};

    use super::super::unsize::{VtablePicEntry, VtablePicIndex, VtablePicMethod};
    use super::super::JsCx;
    use super::Lowered;

    fn make_base_interns(principal: DefinitionId) -> (Interns, TypeId, TypeId, TypeId, TypeId) {
        let mut interns = Interns::new();
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let align1 = std::num::NonZeroU64::new(1).expect("non-zero");
        let base_js = |id: TypeId| JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        };

        let t_bool = TypeId(1);
        let t_u32 = TypeId(2);
        let t_dyn = TypeId(3);
        let t_ref_dyn = TypeId(4);

        interns.intern_type(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, align1),
            js: base_js(t_bool),
        });
        interns.intern_type(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..base_js(t_u32)
            },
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
            layout: LayoutFacts::unknown(false),
            js: base_js(t_dyn),
        });
        interns.intern_type(TypeDescriptor {
            id: t_ref_dyn,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_dyn,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align4),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::FatDyn),
                ..base_js(t_ref_dyn)
            },
        });
        (interns, t_bool, t_u32, t_dyn, t_ref_dyn)
    }

    fn render_lowered(lowered: Lowered) -> String {
        let Lowered::Value(prelude, expr) = lowered else {
            panic!("expected Lowered::Value");
        };
        let mut out = String::new();
        for stmt in &prelude {
            out.push_str(&jsast::stmt_to_string(stmt));
        }
        out.push_str(&jsast::expr_to_string(&expr));
        out
    }

    fn build_two_arm_pic_func(
        t_bool: TypeId,
        t_u32: TypeId,
        t_dyn: TypeId,
        t_ref_dyn: TypeId,
        vt_a_str: mires_object::jir::interns::StrId,
        vt_b_str: mires_object::jir::interns::StrId,
    ) -> Func {
        let vd = |ty| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let vcall = |result| Op {
            result,
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: t_dyn,
                },
                semantic: CallSemantic::Ordinary,
                args: vec![ValueId(0), ValueId(1)],
                track_caller: CallerLocation::None,
            },
        };
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![t_ref_dyn, t_u32],
                result: t_u32,
                abi: AbiSignature::default(),
            },
            values: IndexVec::from(vec![
                vd(t_ref_dyn),
                vd(t_u32),
                vd(t_bool),
                vd(t_bool),
                vd(t_u32),
                vd(t_u32),
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![
                RBlock {
                    params: vec![ValueId(0), ValueId(1)],
                    plain_ops: vec![Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::VtableEq {
                            fat: ValueId(0),
                            vtable: vt_a_str,
                        },
                    }],
                    term: RTerm::Switch {
                        scrut: ValueId(2),
                        scrut_ty: t_bool,
                        cases: vec![SwitchCase {
                            value: 1,
                            target: BlockTarget::bare(RBlockId(2)),
                        }],
                        default: BlockTarget::bare(RBlockId(1)),
                    },
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: vec![Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::VtableEq {
                            fat: ValueId(0),
                            vtable: vt_b_str,
                        },
                    }],
                    term: RTerm::Switch {
                        scrut: ValueId(3),
                        scrut_ty: t_bool,
                        cases: vec![SwitchCase {
                            value: 1,
                            target: BlockTarget::bare(RBlockId(3)),
                        }],
                        default: BlockTarget::bare(RBlockId(4)),
                    },
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: Vec::new(),
                    term: RTerm::Goto(BlockTarget::bare(RBlockId(5))),
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: Vec::new(),
                    term: RTerm::Goto(BlockTarget::bare(RBlockId(5))),
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: vec![vcall(Some(ValueId(4)))],
                    term: RTerm::Goto(BlockTarget::bare(RBlockId(5))),
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: vec![vcall(Some(ValueId(5)))],
                    term: RTerm::Return(Some(ValueId(5))),
                },
            ]),
        }
    }

    fn build_flipped_void_pic_func(
        t_bool: TypeId,
        t_u32: TypeId,
        t_dyn: TypeId,
        t_ref_dyn: TypeId,
        vt_a_str: mires_object::jir::interns::StrId,
    ) -> Func {
        let vd = |ty| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 2,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![t_ref_dyn, t_u32],
                result: t_u32,
                abi: AbiSignature::default(),
            },
            values: IndexVec::from(vec![vd(t_ref_dyn), vd(t_u32), vd(t_bool)]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![
                RBlock {
                    params: vec![ValueId(0), ValueId(1)],
                    plain_ops: vec![Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::VtableEq {
                            fat: ValueId(0),
                            vtable: vt_a_str,
                        },
                    }],
                    term: RTerm::Switch {
                        scrut: ValueId(2),
                        scrut_ty: t_bool,
                        cases: vec![SwitchCase {
                            value: 0,
                            target: BlockTarget::bare(RBlockId(1)),
                        }],
                        default: BlockTarget::bare(RBlockId(2)),
                    },
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: vec![Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Virtual {
                                slot: 3,
                                receiver: t_dyn,
                            },
                            semantic: CallSemantic::Ordinary,
                            args: vec![ValueId(0), ValueId(1)],
                            track_caller: CallerLocation::None,
                        },
                    }],
                    term: RTerm::Return(None),
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: Vec::new(),
                    term: RTerm::Return(None),
                },
            ]),
        }
    }

    #[test]
    fn double_pic_suppression_excludes_dominating_vtable_eq_false_arms() {
        let principal = DefinitionId {
            crate_id: 9,
            local_hash: 42,
        };
        let (mut interns, t_bool, t_u32, t_dyn, t_ref_dyn) = make_base_interns(principal);
        let vt_a_str = interns.intern_str("vt_a");
        let vt_b_str = interns.intern_str("vt_b");

        let method_sig = |name: &str, ret_ty: Option<TypeId>| VtablePicMethod {
            name: name.to_owned(),
            param_count: 2,
            arg_tys: vec![t_u32],
            ret_ty,
        };
        let speed_opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let summary = ItemSummary::synthetic_available(JsName::from("dispatch"), None);

        // 1. Standard 2-arm SSA PIC chain (`1 -> direct, default -> next_check/fallback`)
        //    plus a post-PIC merge block with a second virtual call on the same receiver.
        let func = build_two_arm_pic_func(t_bool, t_u32, t_dyn, t_ref_dyn, vt_a_str, vt_b_str);
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &speed_opts);

        // 1a. All CHA targets (`vt_a`, `vt_b`) already checked on the SSA path -> bare fallback!
        let mut pics_ab = VtablePicIndex::new();
        pics_ab.insert(
            mires_object::jir::semantic::TraitRefKey::non_generic(principal),
            vec![
                VtablePicEntry {
                    vtable: "vt_a".to_owned(),
                    methods: BTreeMap::from([(3, method_sig("fn_a", Some(t_u32)))]),
                },
                VtablePicEntry {
                    vtable: "vt_b".to_owned(),
                    methods: BTreeMap::from([(3, method_sig("fn_b", Some(t_u32)))]),
                },
            ],
        );
        let plans_1 = crate::lower::WholeProgramPlans {
            vtable_pics: &pics_ab,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &speed_opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans_1,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let fb_js = render_lowered(
            cx.emit_virtual_call(
                3,
                t_dyn,
                &[ValueId(0), ValueId(1)],
                Some(ValueId(4)),
                vec![jsast::id("r"), jsast::id("x")],
                false,
            )
            .expect("fallback lowers"),
        );
        assert!(
            !fb_js.contains("vt_a") && !fb_js.contains("vt_b") && fb_js.contains(".$m[3]("),
            "fallback dominated by VtableEq(vt_a)==0 and VtableEq(vt_b)==0 must emit bare dispatch: {fb_js}"
        );

        // 1b. Post-PIC merge block (multiple predecessors) must NOT exclude `vt_a` or `vt_b`!
        let merge_js = render_lowered(
            cx.emit_virtual_call(
                3,
                t_dyn,
                &[ValueId(0), ValueId(1)],
                Some(ValueId(5)),
                vec![jsast::id("r"), jsast::id("x")],
                false,
            )
            .expect("merge call lowers"),
        );
        assert!(
            merge_js.contains("vt_a") && merge_js.contains("vt_b"),
            "post-merge virtual call must retain vt_a and vt_b PIC arms: {merge_js}"
        );

        // 1c. When `vt_c` was NOT checked on the SSA path, emit ONLY `vt_c` (exclude `vt_a`, `vt_b`).
        let mut pics_abc = pics_ab.clone();
        pics_abc
            .get_mut(&mires_object::jir::semantic::TraitRefKey::non_generic(
                principal,
            ))
            .unwrap()
            .push(VtablePicEntry {
                vtable: "vt_c".to_owned(),
                methods: BTreeMap::from([(3, method_sig("fn_c", Some(t_u32)))]),
            });
        let plans_2 = crate::lower::WholeProgramPlans {
            vtable_pics: &pics_abc,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx_abc = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &speed_opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans_2,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let partial_js = render_lowered(
            cx_abc
                .emit_virtual_call(
                    3,
                    t_dyn,
                    &[ValueId(0), ValueId(1)],
                    Some(ValueId(4)),
                    vec![jsast::id("r"), jsast::id("x")],
                    false,
                )
                .expect("partial fallback lowers"),
        );
        assert!(
            !partial_js.contains("vt_a")
                && !partial_js.contains("vt_b")
                && partial_js.contains("vt_c")
                && partial_js.contains("fn_c("),
            "partial exclusion must skip vt_a/vt_b and keep only unchecked vt_c: {partial_js}"
        );

        // 2. Flipped `Switch(VtableEq(fat, vt_a)) { 0 -> fallback, default -> arm_a }` with a
        //    void-returning (`result: None`) virtual call lowered via `lower_call`:
        let void_func = build_flipped_void_pic_func(t_bool, t_u32, t_dyn, t_ref_dyn, vt_a_str);
        let void_plan =
            crate::lower::fuse::plan_raw(&void_func, None, &interns.types, &interns, &speed_opts);
        let mut void_pics = VtablePicIndex::new();
        void_pics.insert(
            mires_object::jir::semantic::TraitRefKey::non_generic(principal),
            vec![
                VtablePicEntry {
                    vtable: "vt_a".to_owned(),
                    methods: BTreeMap::from([(3, method_sig("fn_a", None))]),
                },
                VtablePicEntry {
                    vtable: "vt_b".to_owned(),
                    methods: BTreeMap::from([(3, method_sig("fn_b", None))]),
                },
            ],
        );
        let plans_3 = crate::lower::WholeProgramPlans {
            vtable_pics: &void_pics,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut void_cx = JsCx::for_test(
            &void_func,
            &void_plan,
            &interns.types,
            &interns,
            &speed_opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans_3,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let void_op = &void_func.blocks[RBlockId(1)].plain_ops[0];
        let void_js = render_lowered(void_cx.lower_call(void_op).expect("void virtual lowers"));
        assert!(
            !void_js.contains("vt_a") && void_js.contains("vt_b") && void_js.contains("fn_b("),
            "flipped 0->fallback switch on void virtual call must exclude vt_a and keep vt_b: {void_js}"
        );
    }

    struct FmtFloatFixture {
        interns: mires_object::jir::interns::Interns,
        items: crate::lower::js::host::ItemIndex,
        vtables: crate::lower::js::unsize::VtableIndex,
        heap: crate::analysis::heap::HeapPlan,
        opts: crate::opts::Opts,
        origins: mires_object::jir::origin::OriginTable,
        fact_id: mires_object::jir::origin::SourceFactId,
        unit: TypeId,
        u8_ty: TypeId,
        u16_ty: TypeId,
        u32_ty: TypeId,
        f64_ty: TypeId,
        string_ty: TypeId,
        ref_mut_string: TypeId,
        ref_mut_dyn: TypeId,
        fmt_opts_ty: TypeId,
        formatter_ty: TypeId,
        ref_mut_formatter: TypeId,
        fmt_res_ty: TypeId,
        ref_f64: TypeId,
        pad_item: ItemId,
        pad_sym: mires_object::jir::interns::StrId,
        spec_item: ItemId,
        spec_sym: mires_object::jir::interns::StrId,
        no_loc_item: ItemId,
        no_loc_sym: mires_object::jir::interns::StrId,
        fmt_parts_sym: mires_object::jir::interns::StrId,
    }

    impl FmtFloatFixture {
        fn build_formatter_types(
            interns: &mut mires_object::jir::interns::Interns,
            ids: (TypeId, TypeId, TypeId, TypeId, TypeId, TypeId, TypeId),
        ) {
            use mires_object::jir::types::{
                EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts,
                PointerForm, TypeDescriptor, TypeKind, VariantDescriptor, WireEnumRepr,
            };
            let (unit, u16_ty, u32_ty, ref_mut_dyn, fmt_opts_ty, formatter_ty, fmt_res_ty) = ids;
            let ref_mut_formatter = TypeId(12);
            let mk_js = |id: TypeId, is_indirect: bool| JsFacts {
                is_indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            };
            let k_flags = FieldKey::Name(interns.intern_str("flags"));
            let k_width = FieldKey::Name(interns.intern_str("width"));
            let k_precision = FieldKey::Name(interns.intern_str("precision"));
            let opts_name = interns.intern_str("core::fmt::FormattingOptions");
            let opts_short = interns.intern_str("FormattingOptions");
            interns.types.insert(TypeDescriptor {
                id: fmt_opts_ty,
                name: Some(opts_name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 20,
                    },
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: opts_short,
                        fields: mires_object::index_vec::IndexVec::from(vec![
                            FieldDescriptor {
                                key: k_flags,
                                ty: u32_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: k_width,
                                ty: u16_ty,
                                offset: 4,
                            },
                            FieldDescriptor {
                                key: k_precision,
                                ty: u16_ty,
                                offset: 6,
                            },
                        ]),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: mk_js(fmt_opts_ty, true),
            });
            let k_options = FieldKey::Name(interns.intern_str("options"));
            let k_buf = FieldKey::Name(interns.intern_str("buf"));
            let fmt_name = interns.intern_str("core::fmt::Formatter");
            let fmt_short = interns.intern_str("Formatter");
            interns.types.insert(TypeDescriptor {
                id: formatter_ty,
                name: Some(fmt_name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 21,
                    },
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: fmt_short,
                        fields: mires_object::index_vec::IndexVec::from(vec![
                            FieldDescriptor {
                                key: k_options,
                                ty: fmt_opts_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: k_buf,
                                ty: ref_mut_dyn,
                                offset: 8,
                            },
                        ]),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
                js: mk_js(formatter_ty, true),
            });
            let mut r_mut_fmt_js = mk_js(ref_mut_formatter, false);
            r_mut_fmt_js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
            interns.types.insert(TypeDescriptor {
                id: ref_mut_formatter,
                name: None,
                kind: TypeKind::Reference {
                    pointee: formatter_ty,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: r_mut_fmt_js,
            });
            let ok_name = interns.intern_str("Ok");
            let err_name = interns.intern_str("Err");
            let k_0 = FieldKey::Name(interns.intern_str("_0"));
            let mut res_js = mk_js(fmt_res_ty, true);
            res_js.shape =
                mires_object::jir::types::JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            interns.types.insert(TypeDescriptor {
                id: fmt_res_ty,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 22,
                    },
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Enum {
                        variants: mires_object::index_vec::IndexVec::from(vec![
                            VariantDescriptor {
                                name: ok_name,
                                fields: mires_object::index_vec::IndexVec::from(vec![
                                    FieldDescriptor {
                                        key: k_0,
                                        ty: unit,
                                        offset: 0,
                                    },
                                ]),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: err_name,
                                fields: mires_object::index_vec::IndexVec::from(vec![
                                    FieldDescriptor {
                                        key: k_0,
                                        ty: unit,
                                        offset: 0,
                                    },
                                ]),
                                logical_discr: 1,
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: Some(mires_object::jir::types::VariantIdx(0)),
                        tag_key: None,
                        meta: mires_object::jir::types::EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
                js: res_js,
            });
        }

        fn insert_base_types(interns: &mut mires_object::jir::interns::Interns) {
            use mires_object::jir::types::{
                FloatWidth, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor,
                TypeKind,
            };
            let (unit, u8_ty, u16_ty, u32_ty, f64_ty) =
                (TypeId(1), TypeId(2), TypeId(3), TypeId(4), TypeId(5));
            let (string_ty, ref_mut_string, dyn_write, ref_mut_dyn) =
                (TypeId(6), TypeId(7), TypeId(8), TypeId(9));
            let (fmt_opts_ty, formatter_ty, _ref_mut_formatter, fmt_res_ty, ref_f64) =
                (TypeId(10), TypeId(11), TypeId(12), TypeId(13), TypeId(14));

            let mk_js = |id: TypeId, is_indirect: bool| JsFacts {
                is_indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            };
            let mk_int = |id: TypeId, width: IntWidth, size: u64| {
                let mut js = mk_js(id, false);
                js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width,
                });
                TypeDescriptor {
                    id,
                    name: None,
                    kind: TypeKind::Integer {
                        signed: false,
                        width,
                    },
                    layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size).unwrap()),
                    js,
                }
            };
            interns.types.insert(TypeDescriptor {
                id: unit,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
                js: mk_js(unit, false),
            });
            interns.types.insert(mk_int(u8_ty, IntWidth::W8, 1));
            interns.types.insert(mk_int(u16_ty, IntWidth::W16, 2));
            interns.types.insert(mk_int(u32_ty, IntWidth::W32, 4));
            interns.types.insert(TypeDescriptor {
                id: f64_ty,
                name: None,
                kind: TypeKind::Float(FloatWidth::F64),
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
                js: mk_js(f64_ty, false),
            });
            let mut r_f64_js = mk_js(ref_f64, false);
            r_f64_js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
            interns.types.insert(TypeDescriptor {
                id: ref_f64,
                name: None,
                kind: TypeKind::Reference {
                    pointee: f64_ty,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: r_f64_js,
            });
            let str_name = interns.intern_str("alloc::string::String");
            let str_short = interns.intern_str("String");
            interns.types.insert(TypeDescriptor {
                id: string_ty,
                name: Some(str_name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 1,
                    },
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: str_short,
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: mires_object::jir::types::StructMeta {
                            candidate: mires_object::jir::types::StructCandidate::String,
                            ..mires_object::jir::types::StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
                js: mk_js(string_ty, true),
            });
            let mut r_mut_str_js = mk_js(ref_mut_string, false);
            r_mut_str_js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
            interns.types.insert(TypeDescriptor {
                id: ref_mut_string,
                name: None,
                kind: TypeKind::Reference {
                    pointee: string_ty,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: r_mut_str_js,
            });
            interns.types.insert(TypeDescriptor {
                id: dyn_write,
                name: None,
                kind: TypeKind::Dynamic {
                    principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        DefinitionId {
                            crate_id: 0,
                            local_hash: 77,
                        },
                    )),
                    auto: Vec::new(),
                },
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
                js: mk_js(dyn_write, true),
            });
            let mut r_mut_dyn_js = mk_js(ref_mut_dyn, false);
            r_mut_dyn_js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatDyn);
            interns.types.insert(TypeDescriptor {
                id: ref_mut_dyn,
                name: None,
                kind: TypeKind::Reference {
                    pointee: dyn_write,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: r_mut_dyn_js,
            });
            Self::build_formatter_types(
                interns,
                (
                    unit,
                    u16_ty,
                    u32_ty,
                    ref_mut_dyn,
                    fmt_opts_ty,
                    formatter_ty,
                    fmt_res_ty,
                ),
            );
        }

        fn new() -> Self {
            use crate::analysis::heap::HeapPlan;
            use crate::lower::js::host::{ItemEntry, ItemIndex};
            use crate::opts::{OptimizerConfig, Opts, Profile};
            use mires_object::jir::interns::Interns;
            use mires_object::jir::origin::{Origin, OriginKind, OriginTable, SourceFact};

            let mut interns = Interns::new();
            let file_id = interns.intern_str("/Users/secret-host/src/app.rs");
            let fact_id = interns.intern_source_fact(SourceFact {
                file: file_id,
                line: 10,
                col: 1,
            });
            let (unit, u8_ty, u16_ty, u32_ty, f64_ty) =
                (TypeId(1), TypeId(2), TypeId(3), TypeId(4), TypeId(5));
            let (string_ty, ref_mut_string, _dyn_write, ref_mut_dyn) =
                (TypeId(6), TypeId(7), TypeId(8), TypeId(9));
            let (fmt_opts_ty, formatter_ty, ref_mut_formatter, fmt_res_ty, ref_f64) =
                (TypeId(10), TypeId(11), TypeId(12), TypeId(13), TypeId(14));
            Self::insert_base_types(&mut interns);

            let pad_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 300,
                },
                instantiation: 0,
            };
            let pad_sym_name = "core$fmt$float$mires_pad_float$hba3b1a028411272a";
            let pad_sym = interns.intern_str(pad_sym_name);
            let spec_item = ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 301,
                },
                instantiation: 0,
            };
            let spec_sym = interns.intern_str("alloc$string$f64_spec_to_string");
            let no_loc_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 302,
                },
                instantiation: 0,
            };
            let no_loc_sym = interns.intern_str("core$panicking$panic_explicit$h0000000000000001");
            let fmt_parts_sym = interns.intern_str("mires_fmt_float_parts");

            let mut items = ItemIndex::new();
            items.insert(
                pad_item,
                ItemEntry {
                    name: pad_sym_name.to_owned(),
                    params: Some(5),
                    result: Some(fmt_res_ty),
                    arguments: vec![ref_mut_formatter, f64_ty, u8_ty, u8_ty, u16_ty],
                    caller_location: false,
                    caller_location_def: None,
                    is_core: true,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            items.insert(
                no_loc_item,
                ItemEntry {
                    name: "core$panicking$panic_explicit$h0000000000000001".to_owned(),
                    params: Some(0),
                    result: Some(unit),
                    arguments: Vec::new(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core: true,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );

            let mut vtables = crate::lower::js::unsize::VtableIndex::new();
            vtables.insert(
                (
                    string_ty,
                    Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        DefinitionId {
                            crate_id: 0,
                            local_hash: 77,
                        },
                    )),
                ),
                "vtable$String$Write".to_owned(),
            );
            let heap = HeapPlan::default().with_native_string(true);
            let opts = Opts::default()
                .with_optimizer(OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSize));
            let item_path = interns.intern_str("pad_float_test");
            let origins = OriginTable {
                root: Some(fact_id),
                item_path,
                origins: IndexVec::from(vec![Origin {
                    kind: OriginKind::Statement,
                    source: Some(fact_id),
                    local_name: None,
                    inline_stack: Vec::new(),
                }]),
                statements: Vec::new(),
                terminators: IndexVec::new(),
                locals: IndexVec::new(),
            };
            Self {
                interns,
                items,
                vtables,
                heap,
                opts,
                origins,
                fact_id,
                unit,
                u8_ty,
                u16_ty,
                u32_ty,
                f64_ty,
                string_ty,
                ref_mut_string,
                ref_mut_dyn,
                fmt_opts_ty,
                formatter_ty,
                ref_mut_formatter,
                fmt_res_ty,
                ref_f64,
                pad_item,
                pad_sym,
                spec_item,
                spec_sym,
                no_loc_item,
                no_loc_sym,
                fmt_parts_sym,
            }
        }

        fn lower_js(&self, name: &str, func: &mires_jir_ssa::repr::Func) -> String {
            self.lower_js_with(name, func, &self.heap, crate::lower::StrWireRepr::Bytes)
        }

        fn lower_js_with(
            &self,
            name: &str,
            func: &mires_jir_ssa::repr::Func,
            heap: &crate::analysis::heap::HeapPlan,
            str_repr: crate::lower::StrWireRepr,
        ) -> String {
            use mires_object::jir::semantic::{Body, BodySemantic, FnBody};
            let js_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let dummy_body = Body::Function(FnBody {
                item: func.item,
                signature: func.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let plans_1 = crate::lower::WholeProgramPlans {
                items: &self.items,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &self.vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: Some(&self.origins),
                interns: &self.interns,
                table: &self.interns.types,
                summary: &summary,
                opts: &self.opts,
                str_repr,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans_1,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&self.interns.types)
                .expect("func verifies")
                .into_abi_rewritten_unchanged();
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        }

        fn build_pad_func(&self, flags: u128, width: u128, mode: u128, hash: u64) -> Func {
            use mires_jir_ssa::repr::{FuncBuilder, Root};
            use mires_object::jir::semantic::{CastKind, ConstTree};
            const O: OriginId = OriginId(0);
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![self.f64_ty],
                    result: self.fmt_res_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let val = b.param(self.f64_ty, O);
            let c_str = b.cell(self.string_ty, false, O);
            b.effect(e, OpKind::CellAlloc(c_str), O);
            let init_str = b.op(
                e,
                OpKind::Aggregate {
                    ty: self.string_ty,
                    variant: 0,
                    fields: Vec::new(),
                    active_field: None,
                },
                self.string_ty,
                O,
            );
            b.effect(
                e,
                OpKind::CellStore {
                    cell: c_str,
                    v: init_str,
                },
                O,
            );
            let r_str = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c_str),
                    path: Vec::new(),
                    mutable: true,
                },
                self.ref_mut_string,
                O,
            );
            let dyn_buf = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: r_str,
                    from: self.ref_mut_string,
                    to: self.ref_mut_dyn,
                },
                self.ref_mut_dyn,
                O,
            );
            let c_flags = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: flags,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                self.u32_ty,
                O,
            );
            let c_width = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: width,
                    width: mires_object::jir::types::IntWidth::W16,
                }),
                self.u16_ty,
                O,
            );
            let c_prec = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W16,
                }),
                self.u16_ty,
                O,
            );
            let fopts = b.op(
                e,
                OpKind::Aggregate {
                    ty: self.fmt_opts_ty,
                    variant: 0,
                    fields: vec![c_flags, c_width, c_prec],
                    active_field: None,
                },
                self.fmt_opts_ty,
                O,
            );
            let fmt_val = b.op(
                e,
                OpKind::Aggregate {
                    ty: self.formatter_ty,
                    variant: 0,
                    fields: vec![fopts, dyn_buf],
                    active_field: None,
                },
                self.formatter_ty,
                O,
            );
            let c_fmt = b.cell(self.formatter_ty, false, O);
            b.effect(e, OpKind::CellAlloc(c_fmt), O);
            b.effect(
                e,
                OpKind::CellStore {
                    cell: c_fmt,
                    v: fmt_val,
                },
                O,
            );
            let r_fmt = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c_fmt),
                    path: Vec::new(),
                    mutable: true,
                },
                self.ref_mut_formatter,
                O,
            );
            let is_f32 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W8,
                }),
                self.u8_ty,
                O,
            );
            let mode_v = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: mode,
                    width: mires_object::jir::types::IntWidth::W8,
                }),
                self.u8_ty,
                O,
            );
            let param_v = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W16,
                }),
                self.u16_ty,
                O,
            );
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: self.pad_item,
                        link_name: self.pad_sym,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: vec![r_fmt, val, is_f32, mode_v, param_v],
                    track_caller: CallerLocation::NotTracked,
                },
                self.fmt_res_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(res)));
            b.finish()
        }

        fn build_fmt_parts_func(&self, const_is_f32: Option<u128>, hash: u64) -> Func {
            use mires_jir_ssa::repr::FuncBuilder;
            use mires_object::jir::semantic::ConstTree;
            const O: OriginId = OriginId(0);
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![self.f64_ty, self.u8_ty],
                    result: self.unit,
                },
            );
            let ef = FuncBuilder::ENTRY;
            let val = b.param(self.f64_ty, O);
            let dyn_f32 = b.param(self.u8_ty, O);
            let is_f32_v = match const_is_f32 {
                Some(v) => b.op(
                    ef,
                    OpKind::Const(ConstTree::Scalar {
                        bits: v,
                        width: mires_object::jir::types::IntWidth::W8,
                    }),
                    self.u8_ty,
                    O,
                ),
                None => dyn_f32,
            };
            let mode_v = b.op(
                ef,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: mires_object::jir::types::IntWidth::W8,
                }),
                self.u8_ty,
                O,
            );
            let param_v = b.op(
                ef,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W16,
                }),
                self.u16_ty,
                O,
            );
            let sign_v = b.op(
                ef,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W8,
                }),
                self.u8_ty,
                O,
            );
            let out_v = b.op(
                ef,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                self.u32_ty,
                O,
            );
            let meta_v = b.op(
                ef,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                self.u32_ty,
                O,
            );
            b.effect(
                ef,
                OpKind::Call {
                    callee: RCallee::Runtime {
                        member: self.fmt_parts_sym,
                        sysroot: true,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: vec![val, is_f32_v, mode_v, param_v, sign_v, out_v, meta_v],
                    track_caller: CallerLocation::NotTracked,
                },
                O,
            );
            b.terminate(ef, RTerm::Return(None));
            b.finish()
        }
    }

    #[test]
    fn f64_spec_to_string_and_unpadded_mires_pad_float_lower_via_native_f64_to_string() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::jir::semantic::StandardOperation;
        const O: OriginId = OriginId(0);
        let fx = FmtFloatFixture::new();

        // 1. Direct `StandardOperation::F64SpecToString` -> `__rt.native_f64_to_string`.
        let mut b_spec = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 400,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![fx.ref_f64],
                result: fx.string_ty,
            },
        );
        let e = FuncBuilder::ENTRY;
        let x = b_spec.param(fx.ref_f64, O);
        let s = b_spec.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: fx.spec_item,
                    link_name: fx.spec_sym,
                },
                semantic: CallSemantic::Standard(StandardOperation::F64SpecToString),
                args: vec![x],
                track_caller: CallerLocation::NotTracked,
            },
            fx.string_ty,
            O,
        );
        b_spec.terminate(e, RTerm::Return(Some(s)));
        let js_spec = fx.lower_js("f64_spec", &b_spec.finish());
        assert!(
            js_spec.contains("__rt.native_f64_to_string("),
            "F64SpecToString must lower via __rt.native_f64_to_string:\n{js_spec}"
        );

        // 2. MIR-inlined default-Formatter `mires_pad_float(&mut fmt, x, 0, 1, 0)` vs non-default.
        let js_pad_default = fx.lower_js("pad_default", &fx.build_pad_func(0x6000_0020, 0, 1, 401));
        assert!(
            js_pad_default.contains("__rt.native_f64_to_string(")
                && !js_pad_default.contains("mires_pad_float"),
            "default Formatter mires_pad_float must lower via __rt.native_f64_to_string:\n{js_pad_default}"
        );

        let js_pad_width = fx.lower_js("pad_width", &fx.build_pad_func(0x6000_0020, 8, 1, 402));
        assert!(
            js_pad_width.contains("mires_pad_float"),
            "non-zero width must keep calling mires_pad_float:\n{js_pad_width}"
        );

        let js_pad_mode = fx.lower_js("pad_mode", &fx.build_pad_func(0x6000_0020, 0, 0, 403));
        assert!(
            js_pad_mode.contains("mires_pad_float"),
            "mode != 1 (explicit precision/exp) must keep calling mires_pad_float:\n{js_pad_mode}"
        );

        // 3. Direct call with `CallerLocation::Site` to callee with `entry.caller_location == false`
        //    must omit the Location argument and host path.
        let mut b_noloc = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 404,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: fx.unit,
            },
        );
        let en = FuncBuilder::ENTRY;
        let _c = b_noloc.op(
            en,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: fx.no_loc_item,
                    link_name: fx.no_loc_sym,
                },
                semantic: CallSemantic::Ordinary,
                args: Vec::new(),
                track_caller: CallerLocation::Site(fx.fact_id),
            },
            fx.unit,
            O,
        );
        b_noloc.terminate(en, RTerm::Return(None));
        let js_noloc = fx.lower_js("call_no_loc", &b_noloc.finish());
        assert!(
            !js_noloc.contains("secret-host") && !js_noloc.contains("filename"),
            "call to callee with entry.caller_location == false must omit Location:\n{js_noloc}"
        );

        // 4. `mires_fmt_float_parts` with constant `is_f32` specializes to `mires_fmt_f64_parts` /
        //    `mires_fmt_f32_parts`, while dynamic `is_f32` retains `mires_fmt_float_parts`.
        let js_f64_parts = fx.lower_js("fmt_f64_parts", &fx.build_fmt_parts_func(Some(0), 405));
        assert!(
            js_f64_parts.contains("__rt.mires_fmt_f64_parts(")
                && !js_f64_parts.contains("mires_fmt_float_parts"),
            "const is_f32=0 must specialize to __rt.mires_fmt_f64_parts:\n{js_f64_parts}"
        );
        let js_f32_parts = fx.lower_js("fmt_f32_parts", &fx.build_fmt_parts_func(Some(1), 406));
        assert!(
            js_f32_parts.contains("__rt.mires_fmt_f32_parts(")
                && !js_f32_parts.contains("mires_fmt_float_parts"),
            "const is_f32=1 must specialize to __rt.mires_fmt_f32_parts:\n{js_f32_parts}"
        );
        let js_dyn_parts = fx.lower_js("fmt_dyn_parts", &fx.build_fmt_parts_func(None, 407));
        assert!(
            js_dyn_parts.contains("__rt.mires_fmt_float_parts("),
            "dynamic is_f32 must retain __rt.mires_fmt_float_parts:\n{js_dyn_parts}"
        );
    }

    #[test]
    fn int_and_bool_to_string_lower_directly_under_native_string() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::jir::semantic::StandardOperation;
        use mires_object::jir::types::{
            IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, PointerForm, TypeDescriptor,
            TypeKind,
        };
        const O: OriginId = OriginId(0);
        let mut fx = FmtFloatFixture::new();

        let mk_int = |id: TypeId, signed: bool, width: IntWidth| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: LayoutFacts::sized(
                u64::from(width.bytes()),
                std::num::NonZeroU64::new(u64::from(width.bytes().min(8))).unwrap(),
            ),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: width == IntWidth::W8,
                shape: JsShape::Int(IntFacts { signed, width }),
                is_freeze: false,
            },
        };
        let mk_ref = |id: TypeId, pointee: TypeId| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: JsShape::Pointer(PointerForm::Slot),
                is_freeze: false,
            },
        };

        let i32_ty = TypeId(40);
        let i64_ty = TypeId(41);
        let u64_ty = TypeId(42);
        let i128_ty = TypeId(43);
        let bool_ty = TypeId(44);
        let ref_u8 = TypeId(50);
        let ref_u32 = TypeId(51);
        let ref_i32 = TypeId(52);
        let ref_i64 = TypeId(53);
        let ref_u64 = TypeId(54);
        let ref_i128 = TypeId(55);
        let ref_bool = TypeId(56);

        fx.interns.types.insert(mk_int(i32_ty, true, IntWidth::W32));
        fx.interns.types.insert(mk_int(i64_ty, true, IntWidth::W64));
        fx.interns
            .types
            .insert(mk_int(u64_ty, false, IntWidth::W64));
        fx.interns
            .types
            .insert(mk_int(i128_ty, true, IntWidth::W128));
        fx.interns.types.insert(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: bool_ty,
                byte_element: false,
                shape: JsShape::Plain,
                is_freeze: false,
            },
        });
        for (rid, pt) in [
            (ref_u8, fx.u8_ty),
            (ref_u32, fx.u32_ty),
            (ref_i32, i32_ty),
            (ref_i64, i64_ty),
            (ref_u64, u64_ty),
            (ref_i128, i128_ty),
            (ref_bool, bool_ty),
        ] {
            fx.interns.types.insert(mk_ref(rid, pt));
        }

        let to_str_sym = fx.interns.intern_str("fallback_to_string");
        let to_str_item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 99,
            },
            instantiation: 0,
        };

        let build_call = |hash: u64, arg_ty: TypeId, std_op: StandardOperation| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![arg_ty],
                    result: fx.string_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let x = b.param(arg_ty, O);
            let s = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: to_str_item,
                        link_name: to_str_sym,
                    },
                    semantic: CallSemantic::Standard(std_op),
                    args: vec![x],
                    track_caller: CallerLocation::NotTracked,
                },
                fx.string_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(s)));
            b.finish()
        };

        let [js_u8, js_u32, js_i32, js_i64, js_u64, js_i128, js_bool] = [
            ("u8_to_str", 501, ref_u8, StandardOperation::IntToString),
            ("u32_to_str", 502, ref_u32, StandardOperation::IntToString),
            ("i32_to_str", 503, ref_i32, StandardOperation::IntToString),
            ("i64_to_str", 504, ref_i64, StandardOperation::IntToString),
            ("u64_to_str", 505, ref_u64, StandardOperation::IntToString),
            ("i128_to_str", 506, ref_i128, StandardOperation::IntToString),
            (
                "bool_to_str",
                507,
                ref_bool,
                StandardOperation::BoolToString,
            ),
        ]
        .map(|(name, hash, ty, op)| {
            let js = fx.lower_js(name, &build_call(hash, ty, op));
            assert!(
                !js.contains("fallback_to_string") && js.contains("cap:") && js.contains(".length"),
                "{name} must lower directly to {{ s, cap: .length }}:\n{js}"
            );
            js
        });
        assert!(
            js_u32.contains(">>> 0"),
            "u32 IntToString must normalize unsigned 32-bit decimal:\n{js_u32}"
        );
        assert!(
            js_bool.contains("\"true\"") && js_bool.contains("\"false\""),
            "BoolToString must select \"true\" / \"false\":\n{js_bool}"
        );

        // HostUtf16 mode emits the identical ASCII `{ s, cap: .length }` lowering.
        let js_u32_utf16 = fx.lower_js_with(
            "u32_utf16",
            &build_call(508, ref_u32, StandardOperation::IntToString),
            &fx.heap,
            crate::lower::StrWireRepr::HostUtf16,
        );
        assert!(
            !js_u32_utf16.contains("fallback_to_string")
                && js_u32_utf16.contains(">>> 0")
                && js_u32_utf16.contains("cap:"),
            "HostUtf16 u32 IntToString must lower directly:\n{js_u32_utf16}"
        );

        // When native_string_enabled is false, IntToString / BoolToString must fall back to the callee.
        let non_native_heap = crate::analysis::heap::HeapPlan::default();
        let js_u32_fb = fx.lower_js_with(
            "u32_fb",
            &build_call(509, ref_u32, StandardOperation::IntToString),
            &non_native_heap,
            crate::lower::StrWireRepr::Bytes,
        );
        let js_bool_fb = fx.lower_js_with(
            "bool_fb",
            &build_call(510, ref_bool, StandardOperation::BoolToString),
            &non_native_heap,
            crate::lower::StrWireRepr::Bytes,
        );
        assert!(
            js_u32_fb.contains("fallback_to_string"),
            "non-native IntToString must fall back:\n{js_u32_fb}"
        );
        assert!(
            js_bool_fb.contains("fallback_to_string"),
            "non-native BoolToString must fall back:\n{js_bool_fb}"
        );

        let script = format!(
            r#"'use strict';
const assert = require('node:assert/strict');
{js_u8}
{js_u32}
{js_i32}
{js_i64}
{js_u64}
{js_i128}
{js_bool}
const slot = (v) => ({{ $b: [v], $o: 0 }});
assert.deepEqual(u8_to_str(slot(255)), {{ s: "255", cap: 3 }});
assert.deepEqual(u32_to_str(slot(-1)), {{ s: "4294967295", cap: 10 }});
assert.deepEqual(i32_to_str(slot(-42)), {{ s: "-42", cap: 3 }});
assert.deepEqual(i64_to_str(slot(-9223372036854775808n)), {{ s: "-9223372036854775808", cap: 20 }});
assert.deepEqual(u64_to_str(slot(18446744073709551615n)), {{ s: "18446744073709551615", cap: 20 }});
assert.deepEqual(i128_to_str(slot(-170141183460469231731687303715884105728n)), {{ s: "-170141183460469231731687303715884105728", cap: 40 }});
assert.deepEqual(bool_to_str(slot(true)), {{ s: "true", cap: 4 }});
assert.deepEqual(bool_to_str(slot(false)), {{ s: "false", cap: 5 }});
"#
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "node failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests direct and indirect rc_counted inline call + lower_drop codegen and Node execution"
    )]
    fn rc_counted_inline_call_and_drop_lowering_executes_in_node() {
        use crate::item::JsName;
        use crate::plan::rc_cell::{
            RcCellInlineOp, RcCountedDetail, RcMakeMutClone, RcOptionRepr, RcPayloadKind,
            RcResultRepr,
        };
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm, Root};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, DirectItemRef,
            DropGlue, FnBody, ItemId, Signature, StandardOperation,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            AdtKind, DropKind, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth,
            JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
            StructCandidate, StructMeta, TypeDescriptor, TypeId, TypeKind,
        };
        use std::collections::BTreeMap;
        use std::num::NonZeroU64;

        const O: OriginId = OriginId(0);
        let run_mode = |rc_direct: bool| -> String {
            let mut interns = Interns::new();
            let unit = TypeId(1);
            let u32_ty = TypeId(2);
            let bool_ty = TypeId(3);
            let rc_ty = TypeId(4);
            let rc_ref = TypeId(5);
            let rc_mut = TypeId(6);
            let u32_ref = TypeId(7);
            let u32_mut = TypeId(8);
            let opt_mut = TypeId(9);
            let res_ty = TypeId(10);

            interns.types.insert(TypeDescriptor {
                id: unit,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::sized(0, NonZeroU64::MIN),
                js: JsFacts::plain(unit),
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
                id: bool_ty,
                name: None,
                kind: TypeKind::Bool,
                layout: LayoutFacts::sized(1, NonZeroU64::MIN),
                js: JsFacts::plain(bool_ty),
            });
            let s_rc = interns.intern_str("Rc");
            interns.types.insert(TypeDescriptor {
                id: rc_ty,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 4,
                    },
                    args: vec![u32_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_rc,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own),
                js: JsFacts {
                    is_indirect: !rc_direct,
                    needs_clone: !rc_direct,
                    ..JsFacts::plain(rc_ty)
                },
            });
            for (id, pointee, mutable) in [
                (rc_ref, rc_ty, false),
                (rc_mut, rc_ty, true),
                (u32_ref, u32_ty, false),
                (u32_mut, u32_ty, true),
            ] {
                interns.types.insert(TypeDescriptor {
                    id,
                    name: None,
                    kind: TypeKind::Reference { pointee, mutable },
                    layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                    js: JsFacts {
                        shape: JsShape::Pointer(PointerForm::Slot),
                        ..JsFacts::plain(id)
                    },
                });
            }
            for id in [opt_mut, res_ty] {
                interns.types.insert(TypeDescriptor {
                    id,
                    name: None,
                    kind: TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 2,
                            local_hash: id.0 as u64,
                        },
                        args: Vec::new(),
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: s_rc,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: u32_ty,
                                offset: 0,
                            }]),
                            meta: StructMeta::default(),
                        },
                    },
                    layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                    js: JsFacts::plain(id),
                });
            }

            let mk_ref = |interns: &mut Interns, name: &str, h: u64| DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: h,
                    },
                    instantiation: 0,
                },
                link_name: interns.intern_str(name),
            };
            let d_new = mk_ref(&mut interns, "rc_new", 10);
            let d_clone = mk_ref(&mut interns, "rc_clone", 11);
            let d_sc = mk_ref(&mut interns, "rc_sc", 12);
            let d_make_mut = mk_ref(&mut interns, "rc_make_mut", 13);
            let d_get_mut = mk_ref(&mut interns, "rc_get_mut", 14);
            let d_try_unwrap = mk_ref(&mut interns, "rc_try_unwrap", 15);
            let d_ptr_eq = mk_ref(&mut interns, "rc_ptr_eq", 16);
            let d_dg = mk_ref(&mut interns, "rc_dg", 17);

            // Build `exercise(x: u32) -> u32`:
            //   r1 = Rc::new(x);
            //   r2 = Rc::clone(&r1);
            //   sc_before = Rc::strong_count(&r1); // 2
            //   eq_same = Rc::ptr_eq(&r1, &r2);    // true
            //   _ = Rc::get_mut(&mut r1);          // null
            //   m = Rc::make_mut(&mut r1);         // clones into new { $rc: 1, v: x }, decrements r2.$rc -> 1
            //   *m = x + 5;
            //   drop(r2);                          // inline lower_drop decrements r2.$rc -> 0, calls elem_drop!
            //   _ = Rc::try_unwrap(r1);            // Ok(x + 5)
            //   return sc_before + (eq_same ? 10 : 0) + (x + 5)
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 99,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![u32_ty],
                    result: u32_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let x = b.param(u32_ty, O);
            let r1_init = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_new.item,
                        link_name: d_new.link_name,
                    },
                    args: vec![x],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcNew),
                },
                rc_ty,
                O,
            );
            let c_r1 = b.cell(rc_ty, rc_direct, O);
            b.effect(e, OpKind::CellAlloc(c_r1), O);
            b.effect(
                e,
                OpKind::CellStore {
                    cell: c_r1,
                    v: r1_init,
                },
                O,
            );
            let ref_r1 = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c_r1),
                    path: Vec::new(),
                    mutable: false,
                },
                rc_ref,
                O,
            );
            let r2_init = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_clone.item,
                        link_name: d_clone.link_name,
                    },
                    args: vec![ref_r1],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcClone),
                },
                rc_ty,
                O,
            );
            let c_r2 = b.cell(rc_ty, rc_direct, O);
            b.effect(e, OpKind::CellAlloc(c_r2), O);
            b.effect(
                e,
                OpKind::CellStore {
                    cell: c_r2,
                    v: r2_init,
                },
                O,
            );
            let ref_r1_b = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c_r1),
                    path: Vec::new(),
                    mutable: false,
                },
                rc_ref,
                O,
            );
            let ref_r2 = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c_r2),
                    path: Vec::new(),
                    mutable: false,
                },
                rc_ref,
                O,
            );
            let sc = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_sc.item,
                        link_name: d_sc.link_name,
                    },
                    args: vec![ref_r1_b],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcStrongCount),
                },
                u32_ty,
                O,
            );
            let _eq = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_ptr_eq.item,
                        link_name: d_ptr_eq.link_name,
                    },
                    args: vec![ref_r1_b, ref_r2],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcPtrEq),
                },
                bool_ty,
                O,
            );
            let mut_r1 = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c_r1),
                    path: Vec::new(),
                    mutable: true,
                },
                rc_mut,
                O,
            );
            let _gm = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_get_mut.item,
                        link_name: d_get_mut.link_name,
                    },
                    args: vec![mut_r1],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcGetMut),
                },
                opt_mut,
                O,
            );
            let mref = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_make_mut.item,
                        link_name: d_make_mut.link_name,
                    },
                    args: vec![mut_r1],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcMakeMut),
                },
                u32_mut,
                O,
            );
            let c5 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 5,
                    width: IntWidth::W32,
                }),
                u32_ty,
                O,
            );
            let x5 = b.op(
                e,
                OpKind::Binary {
                    op: mires_object::jir::semantic::BinaryOp::Add,
                    l: x,
                    r: c5,
                    ty: u32_ty,
                },
                u32_ty,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: mref, v: x5 }, O);
            // Direct `OpKind::Drop` on `c_r2` via `rc_dg`: MUST lower inline without calling `rc_dg`!
            b.effect(
                e,
                OpKind::Drop {
                    root: Root::Cell(c_r2),
                    path: Vec::new(),
                    glue: DropGlue::Direct(d_dg),
                },
                O,
            );
            let r1_loaded = b.op(e, OpKind::CellLoad(c_r1), rc_ty, O);
            let _tu = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_try_unwrap.item,
                        link_name: d_try_unwrap.link_name,
                    },
                    args: vec![r1_loaded],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcTryUnwrap),
                },
                res_ty,
                O,
            );
            let out_val = b.op(
                e,
                OpKind::Binary {
                    op: mires_object::jir::semantic::BinaryOp::Add,
                    l: sc,
                    r: x5,
                    ty: u32_ty,
                },
                u32_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(out_val)));
            let func = b.finish();

            let mk_op = |op: StandardOperation, detail: RcCountedDetail| RcCellInlineOp {
                op,
                payload_indirect: false,
                payload_zst: false,
                rc_payload: Some(RcPayloadKind::Counted {
                    indirect: false,
                    zst: false,
                    intrusive: false,
                    detail,
                }),
                rc_direct,
                guard_direct: false,
                lock_ok_repr: None,
            };
            let mut rc_cell_ops: BTreeMap<JsName, RcCellInlineOp> = BTreeMap::new();
            rc_cell_ops.insert(
                JsName::new("rc_new".to_owned()),
                mk_op(StandardOperation::RcNew, RcCountedDetail::Basic),
            );
            rc_cell_ops.insert(
                JsName::new("rc_clone".to_owned()),
                mk_op(StandardOperation::RcClone, RcCountedDetail::Basic),
            );
            rc_cell_ops.insert(
                JsName::new("rc_sc".to_owned()),
                mk_op(StandardOperation::RcStrongCount, RcCountedDetail::Basic),
            );
            rc_cell_ops.insert(
                JsName::new("rc_ptr_eq".to_owned()),
                mk_op(StandardOperation::RcPtrEq, RcCountedDetail::Basic),
            );
            rc_cell_ops.insert(
                JsName::new("rc_get_mut".to_owned()),
                mk_op(
                    StandardOperation::RcGetMut,
                    RcCountedDetail::GetMut {
                        option_repr: RcOptionRepr::NullNiche,
                    },
                ),
            );
            rc_cell_ops.insert(
                JsName::new("rc_make_mut".to_owned()),
                mk_op(
                    StandardOperation::RcMakeMut,
                    RcCountedDetail::MakeMut {
                        clone_mode: RcMakeMutClone::CopyScalar,
                        elem_drop_glue: Some(JsName::new("elem_drop".to_owned())),
                    },
                ),
            );
            rc_cell_ops.insert(
                JsName::new("rc_try_unwrap".to_owned()),
                mk_op(
                    StandardOperation::RcTryUnwrap,
                    RcCountedDetail::TryUnwrap {
                        result_repr: RcResultRepr::IntTag {
                            ok_zst: false,
                            ok_key_is_underscore: true,
                            err_key_is_underscore: true,
                        },
                    },
                ),
            );
            rc_cell_ops.insert(
                JsName::new("rc_dg".to_owned()),
                mk_op(
                    StandardOperation::RcDrop,
                    RcCountedDetail::Drop {
                        elem_drop_glue: Some(JsName::new("elem_drop".to_owned())),
                    },
                ),
            );

            let fn_name = if rc_direct {
                "exercise_direct"
            } else {
                "exercise_wrapped"
            };
            let js_name = JsName::new(fn_name.to_owned());
            let summary = ItemSummary::synthetic_available(JsName::from(fn_name), None);
            let dummy_body = Body::Function(FnBody {
                item: func.item,
                signature: func.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let origins = OriginTable::empty(mires_object::jir::StrId(0));
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let heap = crate::analysis::heap::HeapPlan::default();
            let items = crate::lower::js::host::ItemIndex::default();
            let vtables = crate::lower::js::unsize::VtableIndex::default();
            let mut plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            plans.repr.rc_cell_ops = Some(&rc_cell_ops);
            plans.repr.has_rc_cell = true;
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: Some(&origins),
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("func verifies")
                .into_abi_rewritten_unchanged();
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            let js = jsast::stmt_to_string(&lowered.decl);
            assert!(
                !js.contains("rc_new(")
                    && !js.contains("rc_clone(")
                    && !js.contains("rc_sc(")
                    && !js.contains("rc_make_mut(")
                    && !js.contains("rc_get_mut(")
                    && !js.contains("rc_try_unwrap(")
                    && !js.contains("rc_ptr_eq(")
                    && !js.contains("rc_dg("),
                "all rc_counted ops and direct DropGlue must lower inline:\n{js}"
            );
            assert!(
                js.contains("elem_drop("),
                "inline rc_counted drop must invoke elem_drop on refcount 0:\n{js}"
            );
            js
        };

        let js_direct = run_mode(true);
        let js_wrapped = run_mode(false);
        let script = format!(
            r#"'use strict';
const assert = require('node:assert/strict');
const dropped = [];
function elem_drop(slot) {{ dropped.push(slot.$b[slot.$o]); }}
{js_direct}
{js_wrapped}
assert.equal(exercise_direct(10), 17);
assert.deepEqual(dropped, [10]);
assert.equal(exercise_wrapped(20), 27);
assert.deepEqual(dropped, [10, 20]);
"#
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "inline rc_counted lowering Node execution failed:\nstdout: {}\nstderr: {}\ndirect:\n{js_direct}\nwrapped:\n{js_wrapped}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    #[test]
    fn rc_from_box_str_lowers_fstr_out_under_host_utf16_and_bstr_of_under_bytes() {
        use std::collections::BTreeMap;

        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm};
        use mires_jsast::jsast;
        use mires_object::index_vec::IndexVec;
        use mires_object::item::JsName;
        use mires_object::jir::interns::{Interns, StrId};
        use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, DefinitionId, FnBody, ItemId,
            Signature, StandardOperation,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, HeapAllocator, JsFacts, JsShape, LayoutFacts,
            NominalAbi, PinnedBoundary, PointerForm, StructBoundaryKind, StructCandidate,
            StructMeta, TypeDescriptor, TypeId, TypeKind,
        };

        use crate::plan::rc_cell::{RcCellInlineOp, RcPayloadKind};

        const O: OriginId = OriginId(0);

        let lower_case = |str_repr: crate::lower::StrWireRepr, rc_direct: bool| -> String {
            let mut interns = Interns::new();
            let s_box = interns.intern_str("Box");
            let s_rc = interns.intern_str("Rc");
            let s_ptr = interns.intern_str("ptr");
            let s_from_box = interns.intern_str("rc_from_box_str");

            let t_str = TypeId(1);
            let t_raw_str = TypeId(2);
            let t_box_str = TypeId(3);
            let t_rc_str = TypeId(4);

            interns.intern_type(TypeDescriptor {
                id: t_str,
                name: None,
                kind: TypeKind::Str,
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
                js: JsFacts::plain(t_str),
            });
            let mut raw_js = JsFacts::plain(t_raw_str);
            raw_js.shape = JsShape::Pointer(PointerForm::FatSlice);
            interns.intern_type(TypeDescriptor {
                id: t_raw_str,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: t_str,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: raw_js,
            });
            let mut box_js = JsFacts::plain(t_box_str);
            box_js.peeled = t_raw_str;
            box_js.shape = JsShape::Pointer(PointerForm::FatSlice);
            interns.intern_type(TypeDescriptor {
                id: t_box_str,
                name: Some(s_box),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 701,
                    },
                    args: vec![t_str],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_box,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: t_raw_str,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: StructCandidate::Box(HeapAllocator::Global),
                            boundary_kind: StructBoundaryKind::Box(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: box_js,
            });
            let mut rc_js = JsFacts::plain(t_rc_str);
            rc_js.is_indirect = !rc_direct;
            interns.intern_type(TypeDescriptor {
                id: t_rc_str,
                name: Some(s_rc),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 702,
                    },
                    args: vec![t_str],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_rc,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: t_raw_str,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: rc_js,
            });

            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 710,
                },
                instantiation: 0,
            };
            let from_box_id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 711,
                },
                instantiation: 0,
            };
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![t_box_str],
                result: t_rc_str,
            };
            let mut b = FuncBuilder::new(item_id, sig.clone());
            let boxed = b.param(t_box_str, O);
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: from_box_id,
                        link_name: s_from_box,
                    },
                    args: vec![boxed],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcFromBox),
                },
                t_rc_str,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            let func = b.finish();

            let rc_cell_ops = BTreeMap::from([(
                JsName::new("rc_from_box_str".to_owned()),
                RcCellInlineOp {
                    op: StandardOperation::RcFromBox,
                    payload_indirect: false,
                    payload_zst: false,
                    rc_payload: Some(RcPayloadKind::Str),
                    rc_direct,
                    guard_direct: false,
                    lock_ok_repr: None,
                },
            )]);
            let js_name = JsName::new("convert_rc_str".to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id));
            let dummy_body = Body::Function(FnBody {
                item: item_id,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let origins = OriginTable::empty(StrId(0));
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let heap = crate::analysis::heap::HeapPlan::default();
            let items = crate::lower::js::host::ItemIndex::default();
            let vtables = crate::lower::js::unsize::VtableIndex::default();
            let mut plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            plans.repr.rc_cell_ops = Some(&rc_cell_ops);
            plans.repr.has_rc_cell = true;
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: Some(&origins),
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("func verifies")
                .into_abi_rewritten_unchanged();
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };

        let host_direct = lower_case(crate::lower::StrWireRepr::HostUtf16, true);
        assert!(
            host_direct.contains("__rt.fstr_out(")
                && !host_direct.contains("__rt.bstr_of(")
                && !host_direct.contains("ptr:"),
            "HostUtf16 direct RcFromBox(Box<str>) must emit __rt.fstr_out without ptr wrapper:\n{host_direct}"
        );
        let host_wrapped = lower_case(crate::lower::StrWireRepr::HostUtf16, false);
        assert!(
            host_wrapped.contains("__rt.fstr_out(") && host_wrapped.contains("ptr:"),
            "HostUtf16 wrapped RcFromBox(Box<str>) must emit {{ ptr: __rt.fstr_out(...) }}:\n{host_wrapped}"
        );
        let bytes_direct = lower_case(crate::lower::StrWireRepr::Bytes, true);
        assert!(
            bytes_direct.contains("__rt.bstr_of(") && !bytes_direct.contains("__rt.fstr_out("),
            "Bytes RcFromBox(Box<str>) must keep __rt.bstr_of:\n{bytes_direct}"
        );
    }

    #[test]
    fn native_string_to_string_hooks_omit_cap_when_capacity_unobserved() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm};
        use mires_jsast::jsast;
        use mires_object::index_vec::IndexVec;
        use mires_object::item::JsName;
        use mires_object::jir::interns::{Interns, StrId};
        use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, DefinitionId, FnBody, ItemId,
            Signature, StandardOperation,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, FloatWidth, IntFacts, IntWidth, JsFacts, JsShape,
            LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructBoundaryKind,
            StructCandidate, StructMeta, TypeDescriptor, TypeId, TypeKind,
        };

        const O: OriginId = OriginId(0);

        let lower_to_str = |op: StandardOperation, cap_observed: bool| -> String {
            let mut interns = Interns::new();
            let s_string = interns.intern_str("String");
            let s_vec = interns.intern_str("vec");
            let s_callee = interns.intern_str("to_string_callee");

            let t_f64 = TypeId(1);
            let t_u32 = TypeId(2);
            let t_bool = TypeId(3);
            let t_ref_f64 = TypeId(4);
            let t_ref_u32 = TypeId(5);
            let t_ref_bool = TypeId(6);
            let t_string = TypeId(7);

            interns.intern_type(TypeDescriptor {
                id: t_f64,
                name: None,
                kind: TypeKind::Float(FloatWidth::F64),
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
                js: JsFacts::plain(t_f64),
            });
            let mut u32_js = JsFacts::plain(t_u32);
            u32_js.shape = JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            });
            interns.intern_type(TypeDescriptor {
                id: t_u32,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: u32_js,
            });
            interns.intern_type(TypeDescriptor {
                id: t_bool,
                name: None,
                kind: TypeKind::Bool,
                layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
                js: JsFacts::plain(t_bool),
            });
            for (rid, pt) in [(t_ref_f64, t_f64), (t_ref_u32, t_u32), (t_ref_bool, t_bool)] {
                let mut rjs = JsFacts::plain(rid);
                rjs.shape = JsShape::Pointer(PointerForm::Slot);
                interns.intern_type(TypeDescriptor {
                    id: rid,
                    name: None,
                    kind: TypeKind::Reference {
                        pointee: pt,
                        mutable: false,
                    },
                    layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                    js: rjs,
                });
            }
            let mut str_js = JsFacts::plain(t_string);
            str_js.is_indirect = true;
            interns.intern_type(TypeDescriptor {
                id: t_string,
                name: Some(s_string),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 720,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_string,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_vec),
                            ty: t_u32,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: StructCandidate::String,
                            boundary_kind: StructBoundaryKind::String,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
                js: str_js,
            });

            let arg_ty = match op {
                StandardOperation::F64SpecToString => t_ref_f64,
                StandardOperation::IntToString => t_ref_u32,
                StandardOperation::BoolToString => t_ref_bool,
                _ => unreachable!(),
            };
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 721,
                },
                instantiation: 0,
            };
            let callee_id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 722,
                },
                instantiation: 0,
            };
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![arg_ty],
                result: t_string,
            };
            let mut b = FuncBuilder::new(item_id, sig.clone());
            let x = b.param(arg_ty, O);
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee_id,
                        link_name: s_callee,
                    },
                    args: vec![x],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(op),
                },
                t_string,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            let func = b.finish();

            let js_name = JsName::new("fmt_val".to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id));
            let dummy_body = Body::Function(FnBody {
                item: item_id,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let origins = OriginTable::empty(StrId(0));
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let heap = crate::analysis::heap::HeapPlan::default()
                .with_native_string(true)
                .with_string_capacity_observed(cap_observed);
            let items = crate::lower::js::host::ItemIndex::default();
            let vtables = crate::lower::js::unsize::VtableIndex::default();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: Some(&origins),
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::HostUtf16,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("func verifies")
                .into_abi_rewritten_unchanged();
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };

        for op in [
            StandardOperation::F64SpecToString,
            StandardOperation::IntToString,
            StandardOperation::BoolToString,
        ] {
            let no_cap = lower_to_str(op, false);
            assert!(
                no_cap.contains("s:") && !no_cap.contains("cap:"),
                "{op:?} with !string_capacity_observed must omit cap:\n{no_cap}"
            );
            let with_cap = lower_to_str(op, true);
            assert!(
                with_cap.contains("s:") && with_cap.contains("cap:"),
                "{op:?} with string_capacity_observed must emit cap:\n{with_cap}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests inline intrusive Rc<Entry> new/deref/get_mut/*get_mut=new_val/clone/make_mut/Option<Rc> drop and executes in Node"
    )]
    fn rc_counted_intrusive_inline_get_mut_overwrite_and_option_drop_executes_in_node() {
        use std::collections::BTreeMap;

        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm, Root};
        use mires_jsast::jsast;
        use mires_object::index_vec::IndexVec;
        use mires_object::item::JsName;
        use mires_object::jir::interns::{Interns, StrId};
        use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, DefinitionId, DirectItemRef, DropGlue,
            FnBody, ItemId, Signature, StandardOperation,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            AdtKind, DropKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, HeapAllocator,
            IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
            PointerForm, SpecializedEnumRepr, StructCandidate, StructMeta, TypeDescriptor, TypeId,
            TypeKind, VariantDescriptor, VariantIdx, WireEnumRepr,
        };

        use crate::plan::rc_cell::{
            RcCellInlineOp, RcCountedDetail, RcMakeMutClone, RcOptionRepr, RcPayloadKind,
        };

        const O: OriginId = OriginId(0);
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let mut interns = Interns::new();

        let s_entry = interns.intern_str("Entry");
        let s_key = interns.intern_str("key");
        let s_val = interns.intern_str("val");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_rc_new = interns.intern_str("rc_new");
        let s_rc_deref = interns.intern_str("rc_deref");
        let s_rc_clone = interns.intern_str("rc_clone");
        let s_rc_sc = interns.intern_str("rc_sc");
        let s_rc_get_mut = interns.intern_str("rc_get_mut");
        let s_rc_make_mut = interns.intern_str("rc_make_mut");
        let s_rc_dg = interns.intern_str("rc_dg");
        let s_opt_rc_dg = interns.intern_str("opt_rc_dg");

        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let entry_ty = TypeId(3);
        let entry_ref = TypeId(4);
        let entry_mut = TypeId(5);
        let rc_ty = TypeId(6);
        let rc_ref = TypeId(7);
        let rc_mut = TypeId(8);
        let opt_entry_mut = TypeId(9);
        let opt_rc_ty = TypeId(10);

        interns.intern_type(TypeDescriptor {
            id: unit,
            name: None,
            kind: TypeKind::Tuple(vec![]),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit),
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
        let mut entry_js = JsFacts::plain(entry_ty);
        entry_js.is_indirect = true;
        entry_js.needs_clone = true;
        interns.intern_type(TypeDescriptor {
            id: entry_ty,
            name: Some(s_entry),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 3,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_entry,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_key),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_val),
                            ty: u32_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4).with_drop(DropKind::Own),
            js: entry_js,
        });
        for (id, pointee, mutable, form) in [
            (entry_ref, entry_ty, false, PointerForm::Thin),
            (entry_mut, entry_ty, true, PointerForm::Thin),
            (rc_ref, rc_ty, false, PointerForm::Slot),
            (rc_mut, rc_ty, true, PointerForm::Slot),
        ] {
            let mut rjs = JsFacts::plain(id);
            rjs.shape = JsShape::Pointer(form);
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(4, align4),
                js: rjs,
            });
        }
        let rc_js = JsFacts::plain(rc_ty);
        interns.intern_type(TypeDescriptor {
            id: rc_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 6,
                },
                args: vec![entry_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Own),
            js: rc_js,
        });
        for (id, payload, is_opt_boundary) in
            [(opt_entry_mut, entry_mut, false), (opt_rc_ty, rc_ty, true)]
        {
            let mut ojs = JsFacts::plain(id);
            ojs.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 3,
                        local_hash: id.0 as u64,
                    },
                    args: vec![payload],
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
                                    ty: payload,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta {
                            boundary_kind: if is_opt_boundary {
                                mires_object::jir::types::EnumBoundaryKind::Option
                            } else {
                                mires_object::jir::types::EnumBoundaryKind::None
                            },
                            ..EnumMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, align4).with_drop(if is_opt_boundary {
                    DropKind::Structural
                } else {
                    DropKind::None
                }),
                js: ojs,
            });
            interns.types.set_specialized_enum_repr(
                id,
                SpecializedEnumRepr::NullNiche {
                    none_variant: VariantIdx(0),
                    some_variant: VariantIdx(1),
                },
            );
        }

        let item_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: h,
            },
            instantiation: 0,
        };
        let sig = Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![u32_ty, u32_ty],
            result: u32_ty,
        };
        let mut b = FuncBuilder::new(item_id(1), sig.clone());
        let e = FuncBuilder::ENTRY;
        let k0 = b.param(u32_ty, O);
        let v0 = b.param(u32_ty, O);

        // `let mut r1 = Rc::new(Entry { key: k0, val: v0 });`
        let init_entry = b.op(
            e,
            OpKind::Aggregate {
                ty: entry_ty,
                variant: 0,
                active_field: None,
                fields: vec![k0, v0],
            },
            entry_ty,
            O,
        );
        let r1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(10),
                    link_name: s_rc_new,
                },
                args: vec![init_entry],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
            },
            rc_ty,
            O,
        );
        let c1 = b.cell(rc_ty, true, O);
        b.effect(e, OpKind::CellAlloc(c1), O);
        b.effect(e, OpKind::CellStore { cell: c1, v: r1 }, O);

        // `*Rc::get_mut(&mut r1).unwrap() = Entry { key: 99, val: 100 }` (must preserve `$rc === 1`!)
        let mut_r1 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c1),
                path: vec![],
                mutable: true,
            },
            rc_mut,
            O,
        );
        let opt_gm = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(11),
                    link_name: s_rc_get_mut,
                },
                args: vec![mut_r1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcGetMut),
            },
            opt_entry_mut,
            O,
        );
        let gm_ref = b.op(
            e,
            OpKind::Field {
                base: opt_gm,
                variant: Some(1),
                field: 0,
            },
            entry_mut,
            O,
        );
        let c99 = b.op(
            e,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                bits: 99,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let c100 = b.op(
            e,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                bits: 100,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let repl_entry = b.op(
            e,
            OpKind::Aggregate {
                ty: entry_ty,
                variant: 0,
                active_field: None,
                fields: vec![c99, c100],
            },
            entry_ty,
            O,
        );
        b.effect(
            e,
            OpKind::StoreThrough {
                ptr: gm_ref,
                v: repl_entry,
            },
            O,
        );

        // Verify `$rc` is STILL `1` after `*get_mut = new_val`!
        let ref_r1 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c1),
                path: vec![],
                mutable: false,
            },
            rc_ref,
            O,
        );
        let sc_after_ow = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(12),
                    link_name: s_rc_sc,
                },
                args: vec![ref_r1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcStrongCount),
            },
            u32_ty,
            O,
        );

        // Clone `r1` into `r2`, call `make_mut(&mut r1)` (must clone `Entry` and set `$rc = 1`).
        let ref_r1_b = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c1),
                path: vec![],
                mutable: false,
            },
            rc_ref,
            O,
        );
        let r2 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(13),
                    link_name: s_rc_clone,
                },
                args: vec![ref_r1_b],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcClone),
            },
            rc_ty,
            O,
        );
        let mut_r1_b = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c1),
                path: vec![],
                mutable: true,
            },
            rc_mut,
            O,
        );
        let mm_ref = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(14),
                    link_name: s_rc_make_mut,
                },
                args: vec![mut_r1_b],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcMakeMut),
            },
            entry_mut,
            O,
        );
        let c5 = b.op(
            e,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                bits: 5,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let mm_deref = b.op(e, OpKind::Deref(mm_ref), entry_ty, O);
        b.effect(
            e,
            OpKind::SetField {
                base: mm_deref,
                variant: None,
                field: 0,
                v: c5,
            },
            O,
        );

        // Read `r1.key` via `Rc::deref` and drop `r1` + `Option::Some(r2)` + `Option::None`.
        let ref_r1_c = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c1),
                path: vec![],
                mutable: false,
            },
            rc_ref,
            O,
        );
        let d_ref = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(15),
                    link_name: s_rc_deref,
                },
                args: vec![ref_r1_c],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            },
            entry_ref,
            O,
        );
        let d_deref = b.op(e, OpKind::Deref(d_ref), entry_ty, O);
        let key_after_mm = b.op(
            e,
            OpKind::Field {
                base: d_deref,
                variant: None,
                field: 0,
            },
            u32_ty,
            O,
        );
        let sum = b.op(
            e,
            OpKind::Binary {
                op: mires_object::jir::semantic::BinaryOp::Add,
                l: sc_after_ow,
                r: key_after_mm,
                ty: u32_ty,
            },
            u32_ty,
            O,
        );
        let opt_some = b.op(
            e,
            OpKind::Aggregate {
                ty: opt_rc_ty,
                variant: 1,
                active_field: None,
                fields: vec![r2],
            },
            opt_rc_ty,
            O,
        );
        let opt_none = b.op(
            e,
            OpKind::Aggregate {
                ty: opt_rc_ty,
                variant: 0,
                active_field: None,
                fields: vec![],
            },
            opt_rc_ty,
            O,
        );
        let c_some = b.cell(opt_rc_ty, false, O);
        b.effect(e, OpKind::CellAlloc(c_some), O);
        b.effect(
            e,
            OpKind::CellStore {
                cell: c_some,
                v: opt_some,
            },
            O,
        );
        let c_none = b.cell(opt_rc_ty, false, O);
        b.effect(e, OpKind::CellAlloc(c_none), O);
        b.effect(
            e,
            OpKind::CellStore {
                cell: c_none,
                v: opt_none,
            },
            O,
        );
        b.effect(
            e,
            OpKind::Drop {
                root: Root::Cell(c1),
                path: vec![],
                glue: DropGlue::Direct(DirectItemRef {
                    item: item_id(16),
                    link_name: s_rc_dg,
                }),
            },
            O,
        );
        b.effect(
            e,
            OpKind::Drop {
                root: Root::Cell(c_some),
                path: vec![],
                glue: DropGlue::Direct(DirectItemRef {
                    item: item_id(17),
                    link_name: s_opt_rc_dg,
                }),
            },
            O,
        );
        b.effect(
            e,
            OpKind::Drop {
                root: Root::Cell(c_none),
                path: vec![],
                glue: DropGlue::Direct(DirectItemRef {
                    item: item_id(17),
                    link_name: s_opt_rc_dg,
                }),
            },
            O,
        );
        b.terminate(e, RTerm::Return(Some(sum)));
        let func = b.finish();

        let mk_op = |op: StandardOperation, detail: RcCountedDetail| RcCellInlineOp {
            op,
            payload_indirect: true,
            payload_zst: false,
            rc_payload: Some(RcPayloadKind::Counted {
                indirect: true,
                zst: false,
                intrusive: true,
                detail,
            }),
            rc_direct: true,
            guard_direct: false,
            lock_ok_repr: None,
        };
        let mut rc_cell_ops: BTreeMap<JsName, RcCellInlineOp> = BTreeMap::new();
        rc_cell_ops.insert(
            JsName::new("rc_new".to_owned()),
            mk_op(StandardOperation::RcNew, RcCountedDetail::Basic),
        );
        rc_cell_ops.insert(
            JsName::new("rc_deref".to_owned()),
            mk_op(StandardOperation::RcDeref, RcCountedDetail::Basic),
        );
        rc_cell_ops.insert(
            JsName::new("rc_clone".to_owned()),
            mk_op(StandardOperation::RcClone, RcCountedDetail::Basic),
        );
        rc_cell_ops.insert(
            JsName::new("rc_sc".to_owned()),
            mk_op(StandardOperation::RcStrongCount, RcCountedDetail::Basic),
        );
        rc_cell_ops.insert(
            JsName::new("rc_get_mut".to_owned()),
            mk_op(
                StandardOperation::RcGetMut,
                RcCountedDetail::GetMut {
                    option_repr: RcOptionRepr::NullNiche,
                },
            ),
        );
        rc_cell_ops.insert(
            JsName::new("rc_make_mut".to_owned()),
            mk_op(
                StandardOperation::RcMakeMut,
                RcCountedDetail::MakeMut {
                    clone_mode: RcMakeMutClone::Call(JsName::new("entry_clone".to_owned())),
                    elem_drop_glue: Some(JsName::new("elem_drop".to_owned())),
                },
            ),
        );
        rc_cell_ops.insert(
            JsName::new("rc_dg".to_owned()),
            mk_op(
                StandardOperation::RcDrop,
                RcCountedDetail::Drop {
                    elem_drop_glue: Some(JsName::new("elem_drop".to_owned())),
                },
            ),
        );
        let drop_glue = BTreeMap::from([(rc_ty, "rc_dg".to_owned())]);

        let js_name = JsName::new("exercise_intrusive".to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id(1)));
        let dummy_body = Body::Function(FnBody {
            item: item_id(1),
            signature: sig,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let origins = OriginTable::empty(StrId(0));
        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let heap = crate::analysis::heap::HeapPlan::default();
        let items = crate::lower::js::host::ItemIndex::default();
        let vtables = crate::lower::js::unsize::VtableIndex::default();
        let mut plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            vtables: &vtables,
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        plans.repr.rc_cell_ops = Some(&rc_cell_ops);
        plans.repr.has_rc_cell = true;
        let input = crate::lower::LowerInput {
            name: &js_name,
            body: crate::item::BodyRef::Decoded(&dummy_body),
            origins: Some(&origins),
            interns: &interns,
            table: &interns.types,
            summary: &summary,
            opts: &opts,
            str_repr: crate::lower::StrWireRepr::Bytes,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            origin_object: None,
            plans: &plans,
            ascii: None,
        };
        let verified = func
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
            .expect("func verifies")
            .into_abi_rewritten_unchanged();
        let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
        let js = jsast::stmt_to_string(&lowered.decl);
        assert!(
            !js.contains(" v:")
                && !js.contains(".v.")
                && !js.contains(".v)")
                && !js.contains(".v;")
                && !js.contains("__rt.overwrite")
                && !js.contains("opt_rc_dg")
                && (js.contains("$rc: 1") || js.contains(".$rc = 1")),
            "intrusive inline Rc<Entry> + Option<Rc<Entry>> must emit zero .v wrapper / __rt.overwrite / opt_rc_dg calls:\n{js}"
        );
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             const dropped = [];\n\
             function entry_clone(e) {{ return {{ key: e.key, val: e.val }}; }}\n\
             function elem_drop(e) {{ dropped.push([e.key, e.val]); }}\n\
             {js}\n\
             assert.equal(exercise_intrusive(1, 2), 6);\n\
             assert.deepEqual(dropped, [[5, 100], [99, 100]]);\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "inline intrusive Rc<Entry> Node execution failed:\nstdout: {}\nstderr: {}\nJS:\n{js}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    #[test]
    fn intrusive_rc_new_prepends_rc_into_object_literals_and_fails_closed() {
        let mut lit = jsast::object_of(vec![("TAG", jsast::num(1)), ("val", jsast::id("x"))]);
        assert!(super::can_prepend_intrusive_rc_to_expr(&lit));
        super::prepend_intrusive_rc_to_expr(&mut lit);
        assert_eq!(jsast::expr_to_string(&lit), "{ $rc: 1, TAG: 1, val: x }");

        let mut cond_lit = jsast::cond(
            jsast::id("c"),
            jsast::object_of(vec![("TAG", jsast::num(0))]),
            jsast::object_of(vec![("TAG", jsast::num(1)), ("v", jsast::num(2))]),
        );
        assert!(super::can_prepend_intrusive_rc_to_expr(&cond_lit));
        super::prepend_intrusive_rc_to_expr(&mut cond_lit);
        assert_eq!(
            jsast::expr_to_string(&cond_lit),
            "c ? { $rc: 1, TAG: 0 } : { $rc: 1, TAG: 1, v: 2 }"
        );

        // Fail closed when `$rc` or `__proto__` already exists, or when expr is not an object literal.
        let dup_rc = jsast::object_of(vec![("$rc", jsast::num(2)), ("a", jsast::num(1))]);
        assert!(!super::can_prepend_intrusive_rc_to_expr(&dup_rc));
        let proto = jsast::object_of(vec![("__proto__", jsast::null())]);
        assert!(!super::can_prepend_intrusive_rc_to_expr(&proto));
        assert!(!super::can_prepend_intrusive_rc_to_expr(&jsast::id("x")));
        let mixed_cond = jsast::cond(
            jsast::id("c"),
            jsast::object_of(vec![("a", jsast::num(1))]),
            jsast::id("other"),
        );
        assert!(!super::can_prepend_intrusive_rc_to_expr(&mixed_cond));
    }

    #[test]
    fn host_int_fmt_runtime_calls_lower_inline_and_execute_in_node() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::jir::semantic::ConstTree;
        use mires_object::jir::types::{JsShape, TypeDescriptor};

        const O: OriginId = OriginId(0);
        let mut fx = FmtFloatFixture::new();

        let mk_int = |id: TypeId, signed: bool, width: IntWidth| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: LayoutFacts::sized(
                u64::from(width.bytes()),
                std::num::NonZeroU64::new(u64::from(width.bytes().min(8))).unwrap(),
            ),
            js: JsFacts {
                byte_element: width == IntWidth::W8,
                shape: JsShape::Int(IntFacts { signed, width }),
                ..JsFacts::plain(id)
            },
        };

        let t_str = TypeId(60);
        let t_ref_str = TypeId(61);
        let t_i32 = TypeId(62);
        let t_i64 = TypeId(63);
        let t_u64 = TypeId(64);
        let t_i128 = TypeId(65);
        let t_u128 = TypeId(66);

        fx.interns.types.insert(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(t_str),
        });
        fx.interns.types.insert(TypeDescriptor {
            id: t_ref_str,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Str),
                ..JsFacts::plain(t_ref_str)
            },
        });
        fx.interns.types.insert(mk_int(t_i32, true, IntWidth::W32));
        fx.interns.types.insert(mk_int(t_i64, true, IntWidth::W64));
        fx.interns.types.insert(mk_int(t_u64, false, IntWidth::W64));
        fx.interns
            .types
            .insert(mk_int(t_i128, true, IntWidth::W128));
        fx.interns
            .types
            .insert(mk_int(t_u128, false, IntWidth::W128));

        let sym_i32 = fx.interns.intern_str("mires_fmt_int_i32");
        let sym_i64 = fx.interns.intern_str("mires_fmt_int_i64");
        let sym_i128 = fx.interns.intern_str("mires_fmt_int_i128");
        let sym_u32 = fx.interns.intern_str("mires_fmt_int_u32");
        let sym_u64 = fx.interns.intern_str("mires_fmt_int_u64");
        let sym_u128 = fx.interns.intern_str("mires_fmt_int_u128");

        let build_signed = |sym, val_ty: TypeId, hash: u64| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![val_ty],
                    result: t_ref_str,
                },
            );
            let e = FuncBuilder::ENTRY;
            let x = b.param(val_ty, O);
            let r = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Runtime {
                        member: sym,
                        sysroot: true,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: vec![x],
                    track_caller: CallerLocation::NotTracked,
                },
                t_ref_str,
                O,
            );
            b.terminate(e, RTerm::Return(Some(r)));
            b.finish()
        };

        let build_unsigned = |sym, val_ty: TypeId, const_ru: Option<(u8, u8)>, hash: u64| {
            let (param_tys, param_count) = if const_ru.is_some() {
                (vec![val_ty], 1)
            } else {
                (vec![val_ty, fx.u8_ty, fx.u8_ty], 3)
            };
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: param_count,
                        ..AbiSignature::default()
                    },
                    arguments: param_tys,
                    result: t_ref_str,
                },
            );
            let e = FuncBuilder::ENTRY;
            let x = b.param(val_ty, O);
            let (rv, uv) = match const_ru {
                Some((r, u)) => (
                    b.op(
                        e,
                        OpKind::Const(ConstTree::Scalar {
                            bits: u128::from(r),
                            width: IntWidth::W8,
                        }),
                        fx.u8_ty,
                        O,
                    ),
                    b.op(
                        e,
                        OpKind::Const(ConstTree::Scalar {
                            bits: u128::from(u),
                            width: IntWidth::W8,
                        }),
                        fx.u8_ty,
                        O,
                    ),
                ),
                None => (b.param(fx.u8_ty, O), b.param(fx.u8_ty, O)),
            };
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Runtime {
                        member: sym,
                        sysroot: true,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: vec![x, rv, uv],
                    track_caller: CallerLocation::NotTracked,
                },
                t_ref_str,
                O,
            );
            b.terminate(e, RTerm::Return(Some(res)));
            b.finish()
        };

        let js_i32 = fx.lower_js("fmt_i32", &build_signed(sym_i32, t_i32, 901));
        let js_i64 = fx.lower_js("fmt_i64", &build_signed(sym_i64, t_i64, 902));
        let js_i128 = fx.lower_js("fmt_i128", &build_signed(sym_i128, t_i128, 903));
        let js_u32_dec = fx.lower_js(
            "fmt_u32_dec",
            &build_unsigned(sym_u32, fx.u32_ty, Some((10, 0)), 904),
        );
        let js_u32_hex_up = fx.lower_js(
            "fmt_u32_hex_up",
            &build_unsigned(sym_u32, fx.u32_ty, Some((16, 1)), 905),
        );
        let js_u32_dyn = fx.lower_js(
            "fmt_u32_dyn",
            &build_unsigned(sym_u32, fx.u32_ty, None, 906),
        );
        let js_u64_dyn = fx.lower_js("fmt_u64_dyn", &build_unsigned(sym_u64, t_u64, None, 907));
        let js_u128_dyn = fx.lower_js("fmt_u128_dyn", &build_unsigned(sym_u128, t_u128, None, 908));
        let js_u32_fat = fx.lower_js_with(
            "fmt_u32_fat",
            &build_unsigned(sym_u32, fx.u32_ty, Some((10, 0)), 909),
            &fx.heap,
            crate::lower::StrWireRepr::FatSlice,
        );
        let js_u32_utf16 = fx.lower_js_with(
            "fmt_u32_utf16",
            &build_unsigned(sym_u32, fx.u32_ty, Some((10, 0)), 910),
            &fx.heap,
            crate::lower::StrWireRepr::HostUtf16,
        );

        for (label, js) in [
            ("i32", &js_i32),
            ("i64", &js_i64),
            ("i128", &js_i128),
            ("u32_dec", &js_u32_dec),
            ("u32_hex_up", &js_u32_hex_up),
            ("u32_dyn", &js_u32_dyn),
            ("u64_dyn", &js_u64_dyn),
            ("u128_dyn", &js_u128_dyn),
            ("u32_utf16", &js_u32_utf16),
        ] {
            assert!(
                !js.contains("__rt.") && !js.contains("mires_fmt_int"),
                "{label} must emit inline JS with zero __rt calls:\n{js}"
            );
        }
        assert!(
            !js_u32_dec.contains("toString") && !js_u32_dec.contains("toUpperCase"),
            "const radix=10 u32 must use string concat without toString:\n{js_u32_dec}"
        );
        assert!(
            js_u32_hex_up.contains(".toString(16).toUpperCase()"),
            "const radix=16 upper=1 must emit .toString(16).toUpperCase():\n{js_u32_hex_up}"
        );
        assert!(
            js_u32_fat.contains("__rt.bstr_utf8_bytes("),
            "FatSlice mode must cross through __rt.bstr_utf8_bytes:\n{js_u32_fat}"
        );

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             {js_i32}\n{js_i64}\n{js_i128}\n{js_u32_dec}\n{js_u32_hex_up}\n\
             {js_u32_dyn}\n{js_u64_dyn}\n{js_u128_dyn}\n\
             assert.equal(fmt_i32(-2147483648), '-2147483648');\n\
             assert.equal(fmt_i32(42), '42');\n\
             assert.equal(fmt_i64(-9223372036854775808n), '-9223372036854775808');\n\
             assert.equal(fmt_i128(-(1n << 127n)), '-170141183460469231731687303715884105728');\n\
             assert.equal(fmt_u32_dec(-1), '4294967295');\n\
             assert.equal(fmt_u32_hex_up(255), 'FF');\n\
             assert.equal(fmt_u32_dyn(-1, 16, 0), 'ffffffff');\n\
             assert.equal(fmt_u32_dyn(-1, 16, 1), 'FFFFFFFF');\n\
             assert.equal(fmt_u32_dyn(10, 2, 0), '1010');\n\
             assert.equal(fmt_u32_dyn(63, 8, 0), '77');\n\
             assert.equal(fmt_u64_dyn(-1n, 16, 1), 'FFFFFFFFFFFFFFFF');\n\
             assert.equal(fmt_u128_dyn((1n << 128n) - 1n, 16, 0), 'ffffffffffffffffffffffffffffffff');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "host int fmt Node execution failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}
