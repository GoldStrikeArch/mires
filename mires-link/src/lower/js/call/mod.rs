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

mod native_string;
mod native_vec;
mod slice_ops;
mod str_ops;
mod typed_heap;

#[cfg(test)]
mod tests;

use std::collections::BTreeSet;

use crate::jir::decline::OpClass;
use crate::plan::rc_cell::{
    build_rc_same_alloc_expr, build_rc_slice_copy_stmts, wrap_rc_target, RcCellInlineOp,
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
                intrinsics::lower(self, op, *name, types, *fallback, args, *track_caller)
            }
            OpKind::Host { .. } => host::lower_host(self, op).map(Lowered::value),
            OpKind::Drop { root, path, glue } => self.lower_drop(root, path, *glue),
            OpKind::NativeMap(_) => self.lower_native_map_op(op),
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
                let mut callee_expr = self.expr_of(*function)?;
                if self.has_int_to_ptr() && !self.is_known_callable_fn_ptr(*function, &callee_expr)
                {
                    callee_expr = shim_call(ShimHelper::ResolveFnAddr, vec![callee_expr]);
                }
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

    fn is_known_callable_fn_ptr(&self, mut function: ValueId, expr: &Expr) -> bool {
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

        if let Some(lowered) =
            self.try_lower_standard_semantic_call(op, callee, args, track_caller, semantic)?
        {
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

    fn bind_ident_or_temp(&mut self, expr: Expr, prelude: &mut Vec<Stmt>) -> Expr {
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
        let Some(&inline) = rc_cell_ops.get(name) else {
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
            | StandardOperation::RcSameAlloc => self.lower_rc_inline_op(inline, args),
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
            | StandardOperation::RefCellReplace => self.lower_cell_inline_op(inline, args),
            _ => Ok(None),
        }
    }

    fn lower_rc_inline_op(
        &mut self,
        inline: RcCellInlineOp,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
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
            StandardOperation::RcSameAlloc => self.lower_rc_same_alloc(inline, args),
            _ => Ok(None),
        }
    }

    fn lower_rc_from_vec(
        &mut self,
        inline: RcCellInlineOp,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_arg] = args else {
            return Ok(None);
        };
        let Some(RcPayloadKind::Slice {
            elem_zst,
            elem_align,
            elem_utf16_str,
            ..
        }) = inline.rc_payload
        else {
            return Ok(None);
        };
        let v = self.expr_of(*v_arg)?;
        if elem_utf16_str {
            return Ok(Some(Lowered::value(wrap_rc_target(
                inline.rc_direct,
                jsast::member(v, "buf"),
            ))));
        }
        let mut prelude = Vec::new();
        let v_ref = self.bind_ident_or_temp(v, &mut prelude);
        let buf = if elem_zst {
            jsast::num(elem_align as f64)
        } else {
            jsast::member(v_ref.clone(), "buf")
        };
        let target = ptr::fat_slice(buf, jsast::num(0), jsast::member(v_ref, "len"));
        Ok(Some(Lowered::Value(
            prelude,
            wrap_rc_target(inline.rc_direct, target),
        )))
    }

    fn lower_rc_from_slice_copy(
        &mut self,
        inline: RcCellInlineOp,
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
        }) = inline.rc_payload
        else {
            return Ok(None);
        };
        let s = self.expr_of(*s_arg)?;
        if elem_utf16_str {
            return Ok(Some(Lowered::value(wrap_rc_target(inline.rc_direct, s))));
        }
        if elem_zst {
            let target = ptr::fat_slice(
                jsast::num(elem_align as f64),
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
            s_ref, elem_ta, &l_name, &dst_name, &sb_name, &so_name, &i_name,
        );
        prelude.append(&mut copy_stmts);
        Ok(Some(Lowered::Value(
            prelude,
            wrap_rc_target(inline.rc_direct, target),
        )))
    }

    fn lower_rc_from_box(
        &mut self,
        inline: RcCellInlineOp,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [b_arg] = args else {
            return Ok(None);
        };
        let Some(payload) = inline.rc_payload else {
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
        };
        Ok(Some(Lowered::Value(
            prelude,
            wrap_rc_target(inline.rc_direct, target),
        )))
    }

    fn lower_rc_same_alloc(
        &mut self,
        inline: RcCellInlineOp,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [a_arg, b_arg] = args else {
            return Ok(None);
        };
        let Some(payload) = inline.rc_payload else {
            return Ok(None);
        };
        let a = self.expr_of(*a_arg)?;
        let b = self.expr_of(*b_arg)?;
        let mut prelude = Vec::new();
        let unwrap = |this: &mut Self, arg: Expr, pre: &mut Vec<Stmt>| -> Expr {
            if inline.rc_direct {
                let r = this.bind_ident_or_temp(arg, pre);
                jsast::index(ptr::slot_buf(r.clone()), ptr::slot_off(r))
            } else {
                jsast::member(arg, "ptr")
            }
        };
        let ta = unwrap(self, a, &mut prelude);
        let tb = unwrap(self, b, &mut prelude);
        let (ta_id, tb_id) = match payload {
            RcPayloadKind::Str
            | RcPayloadKind::Sized { indirect: true, .. }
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
        inline: RcCellInlineOp,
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
                .and_then(|sig| sig.result.as_ref())
                .is_some_and(|result| {
                    result.sentinel().is_some()
                        || result.niche_product().is_some()
                        || result.is_by_value_ref()
                        || result.is_by_value_opt_ref()
                })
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
                let receiver = self.expr_of(*receiver)?;
                return Ok(Some(Lowered::value(jsast::member(receiver, "s"))));
            }
        }

        // Fast `core::str` comparison/search hooks when optimized.
        if !self.is_fat_str() && operation.is_fast_str_op() && self.opts.is_optimized() {
            if let Some(lowered) = self.lower_fast_str_call(op, *operation, args)? {
                return Ok(Some(lowered));
            }
        }

        if self.heap().native_string_enabled() && *operation == StandardOperation::F64SpecToString {
            if let Some(lowered) = self.try_lower_f64_spec_to_string(op, args)? {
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

        if operation.is_str() && self.str_repr.is_js_string() {
            if let Some(lowered) =
                self.lower_str_call(op, *operation, callee, args, track_caller)?
            {
                return Ok(Some(lowered));
            }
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
            .and_then(|result| result.tagged());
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
        let (setup, receiver) = self.reread(receiver.clone(), &[ptr::META, ptr::PTR]);
        let data = jsast::member(receiver.clone(), ptr::PTR);
        let data = if owned_virtual_receiver {
            super::shim_call(mires_runtime::rt_helper::ShimHelper::Unref, vec![data])
        } else {
            data
        };
        let mut prelude: Vec<Stmt> = setup.map(jsast::expr_stmt).into_iter().collect();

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
    ) -> Option<mires_object::jir::semantic::DefinitionId> {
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
        Ok((self.expr_of(receiver)?, false))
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
        let (bind, res_id) = self.temp(shim_call(ShimHelper::NativeF64ToString, vec![loaded]));
        let str_obj = jsast::object_of(vec![
            ("s", jsast::member(res_id.clone(), "text")),
            ("cap", jsast::member(res_id, "cap")),
        ]);
        Ok(Some(Lowered::Value(vec![bind], str_obj)))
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
            jsast::if_(
                jsast::binary(
                    jsast::BinOp::Gt,
                    jsast::member(jsast::member(str_expr.clone(), "s"), "length"),
                    jsast::member(str_expr.clone(), "cap"),
                ),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::member(str_expr.clone(), "cap"),
                    jsast::member(jsast::member(str_expr, "s"), "length"),
                )],
            ),
        ];
        match ok_expr {
            Some(expr) => Ok(Some(Lowered::Value(prelude, expr))),
            None => Ok(Some(Lowered::Done(std::mem::take(&mut prelude)))),
        }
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
        match glue {
            // Empty glue is not emitted as an item, so naming it would dangle. Evaluate any
            // inlined non-droppable root/index operand as defense-in-depth so effects never drop.
            DropGlue::None => {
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
                Ok(Lowered::Done(stmts))
            }
            DropGlue::Direct(target) => {
                let item = target.item;
                let link_name = target.link_name;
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
                principal: Some(principal),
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
            principal,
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
        pics_abc.get_mut(&principal).unwrap().push(VtablePicEntry {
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
            principal,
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
                    principal: Some(DefinitionId {
                        crate_id: 0,
                        local_hash: 77,
                    }),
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
                    Some(DefinitionId {
                        crate_id: 0,
                        local_hash: 77,
                    }),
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
                heap: &self.heap,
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
                str_repr: crate::lower::StrWireRepr::Bytes,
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
}
