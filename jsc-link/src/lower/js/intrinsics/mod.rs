//! Native intrinsic lowerings: v1 `backend/src/intrinsics.rs`, over the type table instead of
//! `tcx`.
//!
//! [`lower`] is what `call.rs` reaches for an `OpKind::Intrinsic`. It answers in one of three
//! ways, exactly as v1 does:
//!
//! * a native lowering — the whole call, including any statements it needs first;
//! * the intrinsic's own MIR body, when the mono collector emitted one (`fallback`), called like
//!   any other direct callee;
//! * v1's zombie, when neither exists. A zombie is *not* a decline: v1 emits one too, so the two
//!   lanes abort at the same place with the same message and the item still lowers.
//!
//! A construct v1 answers from a `tcx` query the type table does not carry is a [`decline`]
//! instead — the item keeps its baseline text rather than aborting where v1 worked. Those are
//! `type_name` (when the descriptor carries no printed path) and `const_eval_select` (when the
//! runtime callee is unresolved); see the workstream report.
//!
//! # Integer representation
//!
//! Every integer arm dispatches on [`rcgjs_object::jir::types::IntRepr`]: up to 32 bits a value is a JavaScript number and
//! the bit twiddling is the usual 32 bit folklore; at 64 and 128 bits it is a `BigInt` and the
//! same operations are small loops.

mod copy;
mod math;
mod mem;
mod ptr;

#[cfg(test)]
mod tests;

use mires_jir_ssa::repr::{Op, OpKind, ValueId};
use mires_jsast::evaluation::OperandEvaluation;
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr as js_ptr;
use rcgjs_object::jir::decline::OpClass;
use rcgjs_object::jir::interns::StrId;
use rcgjs_object::jir::origin::CallerLocation;
use rcgjs_object::jir::semantic::{ConstTree, DirectItemRef};
use rcgjs_object::jir::types::TypeId;

use super::call::Lowered;
use super::{decline, value, JsCx, Res};

pub(super) use math::try_lower_math_runtime_call;
pub(super) use mem::direct_swap_bare_args;
pub(super) use ptr::try_lower_unscale_scalar_read_pair;

/// One lowered intrinsic call.
enum Outcome {
    /// The value to bind to the result.
    Value(Expr),
    /// The 64-bit integer `(lo, hi)` pair to bind to the result.
    Pair((Expr, Expr)),
    /// Statements that are the whole lowering; there is no value.
    Done(Vec<Stmt>),
}

/// Lowers one `OpKind::Intrinsic`.
pub fn lower(
    cx: &mut JsCx<'_>,
    op: &Op,
    name: StrId,
    types: &[TypeId],
    fallback: Option<DirectItemRef>,
    args: &[ValueId],
    track_caller: CallerLocation,
) -> Res<Lowered> {
    let Some(name) = cx.interns.str(name) else {
        return Err(decline(
            OpClass::Intrinsic,
            "an intrinsic whose name is not in the interns",
        ));
    };
    if name == "copy_nonoverlapping" && args.len() == 3 {
        if let Some(stmts) = copy::try_lower_local_scalar_byte_copy(cx, args[0], args[1], args[2])?
        {
            return Ok(Lowered::Done(stmts));
        }
    }
    if name == "typed_swap_nonoverlapping" && args.len() >= 2 && !types.is_empty() {
        if let Some(stmts) = mem::try_lower_bare_swap(cx, types[0], args)? {
            return Ok(Lowered::Done(stmts));
        }
    }
    let result_ty = op.result.map(|result| cx.ty_of(result)).transpose()?;
    let int32_only = op.result.is_some_and(|result| cx.is_int32_only(result));
    let smi_i31 = op.result.is_some_and(|result| cx.is_smi_i31_u32(result));
    if cx.opts.is_optimized() {
        if let Some(lowered) =
            ptr::try_lower_unscale_scalar_access(cx, name, types, args, result_ty, int32_only)?
        {
            return Ok(lowered);
        }
        if matches!(name, "transmute" | "transmute_unchecked") && args.len() == 1 {
            if let Some(ret_ty) = result_ty {
                let from_ty = cx.ty_of(args[0])?;
                let mut stmts = Vec::new();
                if let Some(pair) =
                    cx.try_fold_byte_splat_to_i64_pair(&mut stmts, from_ty, ret_ty, args[0])?
                {
                    return Ok(Lowered::Pair(stmts, pair));
                }
                if let Some(expr) =
                    cx.try_fold_byte_splat_to_int(from_ty, ret_ty, args[0], int32_only)?
                {
                    return Ok(Lowered::Value(stmts, expr));
                }
            }
        }
    }
    let mut prelude = Vec::new();
    let mut captured = None;
    let has_i64 = result_ty.is_some_and(|ty| cx.is_i64_ty(ty))
        || args.iter().any(|arg| cx.is_i64_value(*arg));
    if OperandEvaluation::intrinsic(name) == OperandEvaluation::Materialize && !has_i64 {
        let mut arguments = args
            .iter()
            .map(|arg| cx.expr_of(*arg))
            .collect::<Res<Vec<_>>>()?;
        let is_deref_intrinsic = matches!(
            name,
            "write_via_move"
                | "volatile_store"
                | "unaligned_volatile_store"
                | "nontemporal_store"
                | "read_via_copy"
                | "volatile_load"
                | "unaligned_volatile_load"
        );
        let unwrapped_slot = if is_deref_intrinsic && !arguments.is_empty() {
            let candidate = super::ptr::unwrap_offset_cond(arguments[0].clone());
            if let Expr::Object(ref fields) = candidate {
                let buf = fields
                    .iter()
                    .find(|(k, _)| k == js_ptr::BUF)
                    .map(|(_, v)| v.clone());
                let off = fields
                    .iter()
                    .find(|(k, _)| k == js_ptr::OFF)
                    .map(|(_, v)| v.clone());
                match (buf, off) {
                    (Some(b), Some(o)) if fields.len() == 2 => Some((b, o)),
                    _ => None,
                }
            } else {
                None
            }
        } else {
            None
        };
        let unwrapped_copy_slots = if name == "copy_nonoverlapping" && arguments.len() == 3 {
            if cx.byte_views.proxy_free() {
                for idx in 0..2 {
                    if let Some(unwrapped) =
                        unwrap_copy_slice_view_arg(cx, args[idx], &arguments[idx])
                    {
                        arguments[idx] = unwrapped;
                    }
                }
            }
            let s0 = unwrap_safe_slot(&arguments[0]);
            let s1 = unwrap_safe_slot(&arguments[1]);
            if s0.is_some() || s1.is_some() {
                Some((s0, s1))
            } else {
                None
            }
        } else {
            None
        };
        if let Some((buf, off)) = unwrapped_slot {
            let rest = arguments.split_off(1);
            if rest.iter().all(jsast::is_droppable)
                && jsast::is_droppable(&buf)
                && jsast::is_droppable(&off)
            {
                let mut rebuilt = vec![js_ptr::slot(buf, off)];
                rebuilt.extend(rest);
                captured = Some(rebuilt);
            } else {
                let mut flat = Vec::with_capacity(2 + rest.len());
                flat.push(buf);
                flat.push(off);
                flat.extend(rest);
                let (setup, mut cap) =
                    OperandEvaluation::Materialize.capture(flat, |value| cx.temp(value));
                prelude.extend(setup);
                let cap_off = cap.remove(1);
                let cap_buf = cap.remove(0);
                let mut rebuilt = vec![js_ptr::slot(cap_buf, cap_off)];
                rebuilt.extend(cap);
                captured = Some(rebuilt);
            }
        } else if let Some((s0, s1)) = unwrapped_copy_slots {
            let mut flat = Vec::with_capacity(5);
            let s0_unwrapped = if let Some((b, o)) = s0 {
                flat.push(b);
                flat.push(o);
                true
            } else {
                flat.push(arguments[0].clone());
                false
            };
            let s1_unwrapped = if let Some((b, o)) = s1 {
                flat.push(b);
                flat.push(o);
                true
            } else {
                flat.push(arguments[1].clone());
                false
            };
            flat.push(arguments[2].clone());
            let mut cap = if flat.iter().all(jsast::is_droppable) {
                flat
            } else {
                let (setup, cap_args) =
                    OperandEvaluation::Materialize.capture(flat, |value| cx.temp(value));
                prelude.extend(setup);
                cap_args
            };
            let mut idx = 0;
            let a0 = if s0_unwrapped {
                let b = cap[idx].clone();
                let o = cap[idx + 1].clone();
                idx += 2;
                js_ptr::slot(b, o)
            } else {
                let v = cap[idx].clone();
                idx += 1;
                v
            };
            let a1 = if s1_unwrapped {
                let b = cap[idx].clone();
                let o = cap[idx + 1].clone();
                idx += 2;
                js_ptr::slot(b, o)
            } else {
                let v = cap[idx].clone();
                idx += 1;
                v
            };
            let a2 = cap.remove(idx);
            captured = Some(vec![a0, a1, a2]);
        } else {
            let (setup, arguments) =
                OperandEvaluation::Materialize.capture(arguments, |value| cx.temp(value));
            prelude.extend(setup);
            captured = Some(arguments);
        }
    }
    let mut intrinsic = Intrinsic {
        cx,
        types,
        args,
        result: op.result,
        result_ty,
        int32_only,
        smi_i31,
        track_caller,
        captured,
        prelude,
    };
    let outcome = match intrinsic.lower(name)? {
        Some(outcome) => outcome,
        // No native lowering: the intrinsic's own MIR body, or v1's zombie.
        None => {
            let Intrinsic {
                cx,
                captured,
                prelude,
                ..
            } = intrinsic;
            return match fallback {
                Some(item) => {
                    let name = cx.interns.str(item.link_name).unwrap_or("").to_owned();
                    let arguments = match captured {
                        Some(arguments) => arguments,
                        None => args
                            .iter()
                            .map(|arg| cx.expr_of(*arg))
                            .collect::<Res<_>>()?,
                    };
                    Ok(Lowered::Value(
                        prelude,
                        jsast::call(jsast::id(name), arguments),
                    ))
                }
                None => Ok(Lowered::Value(
                    prelude,
                    cx.zombie(format!(
                        "intrinsic `{name}` is not supported by rustc_codegen_js"
                    )),
                )),
            };
        }
    };
    let prelude = intrinsic.prelude;
    Ok(match outcome {
        Outcome::Value(value) => Lowered::Value(prelude, value),
        Outcome::Pair(pair) => Lowered::Pair(prelude, pair),
        Outcome::Done(stmts) => {
            let mut out = prelude;
            out.extend(stmts);
            Lowered::Done(out)
        }
    })
}

/// The state of one intrinsic call's lowering.
struct Intrinsic<'a, 'b> {
    cx: &'a mut JsCx<'b>,
    types: &'a [TypeId],
    args: &'a [ValueId],
    result: Option<ValueId>,
    result_ty: Option<TypeId>,
    int32_only: bool,
    smi_i31: bool,
    track_caller: CallerLocation,
    captured: Option<Vec<Expr>>,
    prelude: Vec<Stmt>,
}

impl Intrinsic<'_, '_> {
    /// The dispatch table (`intrinsics.rs::lower`). `None` means "no native lowering".
    fn lower(&mut self, name: &str) -> Res<Option<Outcome>> {
        if name.starts_with("simd_") {
            return Ok(Some(self.unsupported(format!(
                "the SIMD intrinsic `{name}` is not supported by rustc_codegen_js"
            ))));
        }
        if name.ends_with("f16") || name.ends_with("f128") {
            return Ok(Some(self.unsupported(format!(
                "`{name}` is not supported by rustc_codegen_js: JavaScript has no `f16` or `f128`"
            ))));
        }
        if let Some(outcome) = self.layout(name)? {
            return Ok(Some(outcome));
        }
        if let Some(outcome) = self.control(name)? {
            return Ok(Some(outcome));
        }
        if let Some(outcome) = self.integer(name)? {
            return Ok(Some(outcome));
        }
        if let Some(outcome) = self.float(name)? {
            return Ok(Some(outcome));
        }
        if let Some(outcome) = self.memory(name)? {
            return Ok(Some(outcome));
        }
        if let Some(outcome) = self.mem_copy(name)? {
            return Ok(Some(outcome));
        }
        if let Some(outcome) = self.pointer(name)? {
            return Ok(Some(outcome));
        }
        self.atomic(name)
    }

    // -----------------------------------------------------------------------------------------
    // Plumbing
    // -----------------------------------------------------------------------------------------

    /// One argument.
    fn arg(&mut self, index: usize) -> Res<Expr> {
        if let Some(value) = self.captured.as_ref().and_then(|args| args.get(index)) {
            return Ok(value.clone());
        }
        match self.args.get(index) {
            Some(arg) => self.cx.expr_of(*arg),
            None => Ok(self.cx.zombie(format!(
                "an intrinsic was called with {} arguments, but needs at least {}",
                self.args.len(),
                index + 1
            ))),
        }
    }

    /// The `u32` an argument holds when it is a constant. The plan names every operand of a
    /// materializing intrinsic, a constant included (`fuse.rs`), so the value is read off the
    /// operand's own definition rather than off its spelling.
    fn constant_u32(&self, index: usize) -> Option<u32> {
        let mut cur = *self.args.get(index)?;
        for _ in 0..8 {
            let op = self.cx.def_of(cur)?;
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, bytes: 4 }) => {
                    return u32::try_from(*bits).ok();
                }
                OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
                _ => return None,
            }
        }
        None
    }

    /// The type of one argument.
    fn arg_ty(&self, index: usize) -> Res<TypeId> {
        match self.args.get(index) {
            Some(arg) => self.cx.ty_of(*arg),
            None => Err(decline(
                OpClass::Intrinsic,
                "an intrinsic read the type of an argument it was not given",
            )),
        }
    }

    /// One of the intrinsic's generic type arguments.
    fn type_at(&self, index: usize) -> Res<TypeId> {
        self.types.get(index).copied().ok_or_else(|| {
            decline(
                OpClass::Intrinsic,
                "an intrinsic read a type argument it was not instantiated with",
            )
        })
    }

    /// The type the result is bound at.
    fn ret_ty(&self) -> Res<TypeId> {
        self.result_ty.ok_or_else(|| {
            decline(
                OpClass::Intrinsic,
                "an intrinsic whose lowering needs its result type has no result",
            )
        })
    }

    /// The pointee of an argument that is a pointer.
    fn pointee_of(&self, index: usize) -> Res<Option<TypeId>> {
        Ok(value::pointee_of(self.cx.table, self.arg_ty(index)?))
    }

    fn not_a_pointer(&mut self, name: &str) -> Outcome {
        self.unsupported(format!(
            "`{name}` was called on a value that is not a pointer"
        ))
    }

    /// Evaluates `value` into a hoisted temporary, and returns the expression that reads it.
    fn temp(&mut self, value: Expr) -> Expr {
        let (statement, name) = self.cx.temp(value);
        self.prelude.push(statement);
        name
    }

    /// Evaluates `value` into a hoisted temporary, and returns its identifier name for mutable
    /// updates via [`jsast::AssignTarget::ident`].
    fn temp_var(&mut self, value: Expr) -> String {
        let (statement, name) = self.cx.temp_var(value);
        self.prelude.push(statement);
        name
    }

    /// A `usize` literal, in whichever representation `usize` has on this target.
    fn usize_literal(&self, value: u64) -> Res<Expr> {
        let ty = self.ret_ty()?;
        Ok(value::int_literal(self.cx.table, ty, u128::from(value))
            .unwrap_or_else(|| jsast::num(value as f64)))
    }

    /// Records an intrinsic this backend cannot lower, exactly as v1 does: the zombie stands in
    /// for the value, so the call site is still a complete lowering.
    fn unsupported(&mut self, message: String) -> Outcome {
        Outcome::Value(self.cx.zombie(message))
    }
}

/// When `byte_views.proxy_free()` holds, unwraps an inlined (`__rt.sfp(inner_ptr, len)`) or
/// local-bound `OpKind::SliceView` over a 1-byte non-indirect `PointerForm::Slot` pointer feeding
/// `copy_nonoverlapping`, eliminating the throwaway fat-slice indirection (allowing dead-store
/// elimination of `__rt.sfp` when no other use remains).
fn unwrap_copy_slice_view_arg(cx: &JsCx<'_>, val: ValueId, expr: &Expr) -> Option<Expr> {
    let inlined_inner = if let Expr::Call(callee, call_args) = expr {
        if super::match_shim_member(callee) != Some(jsc_runtime::rt_helper::ShimHelper::Sfp) {
            return None;
        }
        let [mires_jsast::jsast::ArgOrElem::Value(inner_expr), mires_jsast::jsast::ArgOrElem::Value(len_expr)] =
            call_args.as_slice()
        else {
            return None;
        };
        if !jsast::is_droppable(len_expr) {
            return None;
        }
        Some(inner_expr.clone())
    } else if matches!(expr, Expr::Ident(_)) {
        None
    } else {
        return None;
    };
    let table = cx.table;
    let mut cur = val;
    for _ in 0..8 {
        let op = cx.def_of(cur)?;
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) => cur = *u,
            OpKind::Cast {
                kind:
                    rcgjs_object::jir::semantic::CastKind::PtrToPtr
                    | rcgjs_object::jir::semantic::CastKind::PointerCoercion,
                v,
                ..
            } => cur = *v,
            OpKind::SliceView { ptr: inner_val, .. } => {
                let slice_pt = value::pointee_of(table, cx.ty_of(cur).ok()?)?;
                let rcgjs_object::jir::types::TypeKind::Slice(elem) =
                    value::kind(table, table.peeled(slice_pt))?
                else {
                    return None;
                };
                if value::size_of(table, *elem) != Some(1) || table.is_indirect(*elem) {
                    return None;
                }
                let inner_ty = cx.ty_of(*inner_val).ok()?;
                if table.pointer_form(inner_ty) != Some(rcgjs_object::jir::types::PointerForm::Slot)
                {
                    return None;
                }
                let inner_pt = value::pointee_of(table, inner_ty)?;
                if value::size_of(table, inner_pt) != Some(1)
                    || table.is_indirect(inner_pt)
                    || value::is_str(table, inner_pt)
                {
                    return None;
                }
                if let Some(inner_expr) = inlined_inner {
                    return Some(inner_expr);
                }
                if cx.is_inline(*inner_val) {
                    return None;
                }
                let name = cx.env.plan.names.get(inner_val)?;
                if cx.unique_ssa_ident_value(name) == Some(*inner_val) {
                    return Some(jsast::id(name.clone()));
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// Extracts `(buf, off)` from a plain `{ buf, off }` (or droppable-len `{ buf, off, len }`) slot
/// literal, or a zero-offset guard `c === 0 ? { buf, off: num } : { buf, off: ... }` whose `then`
/// arm is already a numeric slot literal, safe to evaluate even when `count === 0`.
fn unwrap_safe_slot(expr: &Expr) -> Option<(Expr, Expr)> {
    let fields = match expr {
        Expr::Object(fields) => fields,
        Expr::Cond(cond, then_expr, else_expr)
            if matches!(
                cond.as_ref(),
                Expr::Binary(BinOp::StrictEq, _, zero) if **zero == jsast::num(0)
            ) =>
        {
            let Expr::Object(then_fields) = then_expr.as_ref() else {
                return None;
            };
            if then_fields.len() != 2
                || !then_fields
                    .iter()
                    .any(|(k, v)| k == js_ptr::OFF && matches!(v, Expr::Num(_) | Expr::RawNum(_)))
            {
                return None;
            }
            match else_expr.as_ref() {
                Expr::Object(else_fields) => else_fields,
                _ => return None,
            }
        }
        _ => return None,
    };
    let is_plain_or_droppable_slice = fields.len() == 2
        || (fields.len() == 3
            && fields
                .iter()
                .any(|(k, v)| k == js_ptr::LEN && jsast::is_droppable(v)));
    if !is_plain_or_droppable_slice {
        return None;
    }
    let buf = fields
        .iter()
        .find(|(k, _)| k == js_ptr::BUF)
        .map(|(_, v)| v.clone())?;
    let off = fields
        .iter()
        .find(|(k, _)| k == js_ptr::OFF)
        .map(|(_, v)| v.clone())?;
    Some((buf, off))
}
