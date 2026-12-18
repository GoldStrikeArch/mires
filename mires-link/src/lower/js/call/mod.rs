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

use crate::jir::decline::OpClass;
use crate::plan::rc_cell::{
    build_rc_same_alloc_expr, build_rc_slice_copy_stmts, wrap_rc_target, RcPayloadKind,
};
use mires_jir_ssa::repr::{Op, OpKind, Proj, RCallee, Root, ValueId};
use mires_jsast::jsast::{self, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::jir::interns::StrId;
use mires_object::jir::origin::CallerLocation;
use mires_object::jir::semantic::{CallSemantic, DropGlue, ItemId, StandardOperation};
use mires_runtime::rt_helper::ShimHelper;

use super::ptr::sequenced;
use super::{decline, emit, host, intrinsics, shim_call, value, JsCx, Res, CALLER_LOCATION_PARAM};

pub(super) use native_vec::resolve_vec_call_target;

/// The vtable slot holding the drop glue.
pub const VTABLE_DROP_SLOT: f64 = 0.0;

/// What one call-shaped op became: statements that have to run first, and either a value or
/// nothing.
pub enum Lowered {
    /// The statements run, then `1` is the op's value.
    Value(Vec<Stmt>, Expr),
    /// The statements capture a tagged call's scalar result lanes; `1` is its virtual canonical
    /// description and must be cached rather than assigned as a JavaScript object.
    Virtual(Vec<Stmt>, Expr),
    /// The statements run, then `1` is the lowered 64-bit integer `(lo, hi)` pair.
    Pair(Vec<Stmt>, (Expr, Expr)),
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
                    let callee_ok = self
                        .items
                        .get(item)
                        .is_some_and(|entry| entry.params == Some(arity) && !entry.caller_location);
                    if result_unused && callee_ok && arguments.len() == arity {
                        arguments.push(jsast::num(1));
                    }
                }
            }
        }

        match callee {
            RCallee::Direct { item, link_name } => {
                self.emit_direct_call(op, *item, *link_name, arguments, physical)
            }
            RCallee::Foreign { symbol, .. } => {
                let sym = self.link_name(*symbol)?;
                if let Some(w2_helper) =
                    self.try_w2_linear_raw_alloc_helper(&sym, op, effective_args)
                {
                    return Ok(Lowered::value(shim_call(w2_helper, arguments)));
                }
                Ok(Lowered::value(jsast::call(jsast::id(sym), arguments)))
            }
            RCallee::Runtime { member, .. } => {
                self.emit_runtime_call(op, *member, effective_args, arguments)
            }
            RCallee::Indirect { function, .. } => Ok(Lowered::value(jsast::call(
                self.expr_of(*function)?,
                arguments,
            ))),
            RCallee::Virtual { slot, receiver } => {
                self.emit_virtual_call(*slot, *receiver, arguments, owned_virtual_receiver)
            }
            RCallee::Nop => unreachable!("handled above"),
        }
    }

    /// Tries all call-site lowering interceptors (host markers, native Vec/String/SoA/typed-heap,
    /// `js-str=bytes` str ops, format kernel, `RCallee::Nop`, and slice search/reverse).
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
        // native ByteStr `core::slice::<impl [u8]>::{starts_with,ends_with}`, and inline
        // `core::slice::<impl [T]>::{reverse,revswap}` when optimized.
        if self.opts.is_optimized() {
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
                if let Some(lowered) = self.lower_slice_reverse(op, callee, args)? {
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
                match self.items.get(item).and_then(|entry| entry.standard) {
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

    #[expect(
        clippy::too_many_lines,
        reason = "single dispatch table for all committed rcfree Rc/Arc and cell_form RefCell/Mutex/RwLock inline ops"
    )]
    fn try_lower_rc_cell_call(
        &mut self,
        callee: &RCallee,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let Some(rc_cell_ops) = self.rc_cell_ops else {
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
                    if matches!(&r, Expr::Ident(_)) {
                        Ok(Some(Lowered::value(jsast::index(
                            ptr::slot_buf(r.clone()),
                            ptr::slot_off(r),
                        ))))
                    } else {
                        let (stmt, id) = self.temp(r);
                        Ok(Some(Lowered::Value(
                            vec![stmt],
                            jsast::index(ptr::slot_buf(id.clone()), ptr::slot_off(id)),
                        )))
                    }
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
                    if matches!(&r, Expr::Ident(_)) {
                        Ok(Some(Lowered::value(jsast::index(
                            ptr::slot_buf(r.clone()),
                            ptr::slot_off(r),
                        ))))
                    } else {
                        let (stmt, id) = self.temp(r);
                        Ok(Some(Lowered::Value(
                            vec![stmt],
                            jsast::index(ptr::slot_buf(id.clone()), ptr::slot_off(id)),
                        )))
                    }
                } else {
                    Ok(Some(Lowered::value(jsast::member(r, "ptr"))))
                }
            }
            StandardOperation::RcDrop => Ok(Some(Lowered::Done(Vec::new()))),
            StandardOperation::RcFromVec => {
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
                let v_ref = if matches!(&v, Expr::Ident(_)) {
                    v
                } else {
                    let (stmt, id) = self.temp(v);
                    prelude.push(stmt);
                    id
                };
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
            StandardOperation::RcFromSliceCopy => {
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
                let s_ref = if matches!(&s, Expr::Ident(_)) {
                    s
                } else {
                    let (stmt, id) = self.temp(s);
                    prelude.push(stmt);
                    id
                };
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
            StandardOperation::RcFromBox => {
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
                        let b_ref = if matches!(&b, Expr::Ident(_)) {
                            b
                        } else {
                            let (stmt, id) = self.temp(b);
                            prelude.push(stmt);
                            id
                        };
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
                        let b_ref = if matches!(&b, Expr::Ident(_)) {
                            b
                        } else {
                            let (stmt, id) = self.temp(b);
                            prelude.push(stmt);
                            id
                        };
                        ptr::slot_element(b_ref)
                    }
                };
                Ok(Some(Lowered::Value(
                    prelude,
                    wrap_rc_target(inline.rc_direct, target),
                )))
            }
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
            StandardOperation::RcSameAlloc => {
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
                        let r = if matches!(&arg, Expr::Ident(_)) {
                            arg
                        } else {
                            let (stmt, id) = this.temp(arg);
                            pre.push(stmt);
                            id
                        };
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
                    if matches!(&r, Expr::Ident(_)) {
                        (
                            Vec::new(),
                            jsast::index(ptr::slot_buf(r.clone()), ptr::slot_off(r)),
                        )
                    } else {
                        let (stmt, id) = self.temp(r);
                        (
                            vec![stmt],
                            jsast::index(ptr::slot_buf(id.clone()), ptr::slot_off(id)),
                        )
                    }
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
                let cell_id = if matches!(&r, Expr::Ident(_)) {
                    r
                } else {
                    let (stmt, id) = self.temp(r);
                    prelude.push(stmt);
                    id
                };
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
        if *operation == StandardOperation::VecAsSlice && self.heap().native_vec_enabled {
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
            if self.heap().native_string_enabled {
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

        // Universal native `{ s, cap }` `String` hooks (`opts.is_optimized()` + `js-str=bytes`).
        if self.heap().native_string_enabled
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
        if self.heap().native_vec_enabled {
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

        // `js-str=bytes` / `HostUtf16`: a `str` method with a producer-tagged identity is the
        // JavaScript string operation it is on that string carrier (`lower/bstr.rs`).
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
                let (lo, hi) = self.pair_of(*arg)?;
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
        arguments: Vec<Expr>,
        physical: Option<&crate::plan::abi_flat::FlatSig>,
    ) -> Res<Lowered> {
        let name = match self.call_retargets.get(&item) {
            Some(name) => name.as_str().to_owned(),
            None => self.link_name(link_name)?,
        };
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
            let (bind_lo, lo) = self.temp(call);
            let (bind_hi, hi) = self.temp(jsast::id(emit::spill_name_of(spills, 1)));
            return Ok(Lowered::Pair(vec![bind_lo, bind_hi], (lo, hi)));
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
        if let Some(w2_helper) = self.try_w2_linear_raw_alloc_helper(&name, op, args) {
            return Ok(Lowered::value(shim_call(w2_helper, arguments)));
        }
        if let Some(expr) = super::intrinsics::try_lower_math_runtime_call(&name, &arguments) {
            return Ok(Lowered::value(expr));
        }
        // An `extern "C"` item is the host's (`__rt.<symbol>`): under `js-str=bytes` every `str`
        // an argument reaches is decoded to the host text it encodes and every `str` the result
        // reaches is encoded into the byte string Rust holds (`lower/bstr.rs`).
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
    fn emit_virtual_call(
        &mut self,
        slot: u32,
        receiver_ty: crate::jir::types::TypeId,
        arguments: Vec<Expr>,
        owned_virtual_receiver: bool,
    ) -> Res<Lowered> {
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
            self.opts.profile,
            Some(mires_object::opts::Profile::ReleaseSpeed)
        ) && slot >= 3
            && !self.vtable_pics.is_empty()
        {
            if let Some(principal) = self.dyn_principal_of(receiver_ty) {
                if let Some(entries) = self.vtable_pics.get(&principal) {
                    // Group vtables sharing the exact same method function in deterministic order.
                    let mut grouped: Vec<(Vec<&str>, &str)> = Vec::new();
                    for entry in entries {
                        let Some(method_name) = entry.methods.get(&slot) else {
                            continue;
                        };
                        if let Some((vts, _)) =
                            grouped.iter_mut().find(|(_, m)| *m == method_name.as_str())
                        {
                            vts.push(entry.vtable.as_str());
                        } else {
                            grouped.push((vec![entry.vtable.as_str()], method_name.as_str()));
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

                        // Build the guarded PIC ternary right-to-left ending in the exact fallback
                        // `vt[slot](d, ...args)`.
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
        let Some(entry) = self.items.get(&item) else {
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

    /// Maps raw allocator calls (`__rust_alloc*`/`__rg_alloc*`/`alloc*`) whose pointer SSA value
    /// belongs to a proven `PtrWorldKind::World2Linear` component directly to `ShimHelper::W2*`.
    fn try_w2_linear_raw_alloc_helper(
        &self,
        name: &str,
        op: &Op,
        args: &[ValueId],
    ) -> Option<ShimHelper> {
        let (helper, ptr_val) = match name {
            "__rust_alloc" | "__rg_alloc" | "alloc" => (ShimHelper::W2Alloc, op.result),
            "__rust_alloc_zeroed" | "__rg_alloc_zeroed" | "alloc_zeroed" => {
                (ShimHelper::W2AllocZeroed, op.result)
            }
            "__rust_realloc" | "__rg_realloc" | "realloc" => {
                (ShimHelper::W2Realloc, args.first().copied().or(op.result))
            }
            "__rust_dealloc" | "__rg_dealloc" | "dealloc" => {
                (ShimHelper::W2Dealloc, args.first().copied())
            }
            _ => return None,
        };
        let ptr_v = ptr_val?;
        self.ptr_world_of_val(Some(ptr_v))
            .is_world2_linear()
            .then_some(helper)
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

    /// A `Drop` op: the glue called with a reference to the place.
    fn lower_drop(&mut self, root: &Root, path: &[Proj], glue: DropGlue) -> Res<Lowered> {
        let drop_noop_nstr = self.heap().native_string_enabled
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
                                Some(mires_object::jir::types::EnumRepr::NullNiche { .. })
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
