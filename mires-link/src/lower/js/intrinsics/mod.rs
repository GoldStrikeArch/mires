//! Native intrinsic lowerings over the type table.
//!
//! [`lower`] handles an `OpKind::Intrinsic` from `call/` in one of three ways:
//!
//! * a native lowering — the whole call, including any statements it needs first;
//! * the intrinsic's own MIR body, when the mono collector emitted one (`fallback`), called like
//!   any other direct callee;
//! * a runtime-abort zombie, when neither exists. A zombie is *not* a decline: the item still
//!   lowers and aborts if the unsupported intrinsic is reached at runtime.
//!
//! A construct whose metadata is missing from the type table or interns is a [`decline`] instead —
//! for example `type_name` (when the descriptor carries no printed path) and `const_eval_select`
//! (when the runtime callee is unresolved).
//!
//! # Integer representation
//!
//! Every integer arm dispatches on [`mires_object::jir::types::IntRepr`]: up to 32 bits a value is a JavaScript number and
//! the bit twiddling is the usual 32 bit folklore; at 64 and 128 bits it is a `BigInt` and the
//! same operations are small loops.

mod copy;
mod math;
mod mem;
mod ptr;

#[cfg(test)]
mod tests;

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{Op, OpKind, ValueId};
use mires_jsast::evaluation::OperandEvaluation;
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr as js_ptr;
use mires_object::jir::interns::StrId;
use mires_object::jir::origin::CallerLocation;
use mires_object::jir::semantic::{ConstTree, DirectItemRef};
use mires_object::jir::types::TypeId;

use super::call::Lowered;
use super::i128_limbs::I128LimbsExpr;
use super::i64_pair::{FreshPair, I64PairExpr};
use super::ptr::SlotParts;
use super::rvalue::U32Norm;
use super::{decline, value, JsCx, Res};

pub(super) use math::try_lower_math_runtime_call;
pub(super) use mem::direct_swap_bare_args;
pub(super) use ptr::try_lower_unscale_scalar_read_pair;

/// One lowered intrinsic call.
enum Outcome {
    /// The value to bind to the result.
    Value(Expr),
    /// A settled 64-bit integer `(lo, hi)` pair to bind to the result.
    Pair(I64PairExpr),
    /// A 64-bit integer pair whose high (or both) lanes may still reference helper scratch globals.
    FreshPair(FreshPair),
    /// The 128-bit integer `[l0, l1, l2, l3]` signed-`Int32` limbs to bind to the result.
    Limbs(I128LimbsExpr),
    /// Statements that are the whole lowering; there is no value.
    Done(Vec<Stmt>),
}

/// Lowers one `OpKind::Intrinsic`.
#[expect(
    clippy::too_many_lines,
    reason = "central intrinsic lowering dispatcher with pre-evaluation, carrier fast paths, and argument materialization"
)]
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
    if name == "compare_bytes" && args.len() == 3 {
        if let Some(result) = op.result {
            if let Some(plan) = cx.scalar_compare_eq().compare_ops.get(&result).copied() {
                return mem::lower_scalar_compare_eq(cx, plan);
            }
        }
    }
    let result_ty = op.result.map(|result| cx.ty_of(result)).transpose()?;
    let u32_norm = op
        .result
        .map_or(U32Norm::Unsigned, |result| cx.u32_norm(result));
    let int32_only = u32_norm.uses_i32_wrap();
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
                if let Some(res) = op.result.filter(|&r| cx.is_i128_limbs_value(r)) {
                    if let Some(limbs) =
                        cx.try_fold_byte_splat_to_i128_limbs(&mut stmts, from_ty, ret_ty, args[0])?
                    {
                        return cx
                            .bind_i128_limbs_result(res, stmts, limbs)
                            .map(Lowered::Done);
                    }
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
    let has_i128_limbs = op.result.is_some_and(|r| cx.is_i128_limbs_value(r))
        || args.iter().any(|arg| cx.is_i128_limbs_value(*arg));
    if OperandEvaluation::intrinsic(name) == OperandEvaluation::Materialize
        && !has_i64
        && !has_i128_limbs
    {
        let table = cx.table;
        let arg0_ty = args.first().and_then(|a| cx.ty_of(*a).ok());
        let arg0_is_32_num = arg0_ty.is_some_and(|ty| {
            table.int_repr(ty) == mires_object::jir::types::IntRepr::Number
                && table.int_info(ty).is_some_and(|(_, bits)| bits == 32)
        });
        let arg0_is_num =
            arg0_ty.is_some_and(|t| table.int_repr(t) == mires_object::jir::types::IntRepr::Number);
        let is_bit32_arg = |idx: usize| -> bool {
            match name {
                "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "unchecked_add"
                | "unchecked_sub" | "unchecked_mul" | "disjoint_bitor" | "rotate_left"
                | "rotate_right" | "bswap" | "bitreverse" | "ctlz" | "ctlz_nonzero" | "cttz"
                | "cttz_nonzero" | "ctpop" => arg0_is_32_num,
                "unchecked_shl" | "unchecked_shr" => match idx {
                    0 => arg0_is_32_num,
                    1 => arg0_is_num,
                    _ => false,
                },
                _ => false,
            }
        };
        let mut arguments = args
            .iter()
            .enumerate()
            .map(|(idx, arg)| {
                if is_bit32_arg(idx) {
                    cx.bit32_of(*arg)
                } else {
                    cx.expr_of(*arg)
                }
            })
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
                    (Some(b), Some(o)) if fields.len() == 2 => Some(SlotParts::new(b, o)),
                    _ => None,
                }
            } else {
                None
            }
        } else {
            None
        };
        let unwrapped_copy_slots = if name == "copy_nonoverlapping" && arguments.len() == 3 {
            for idx in 0..2 {
                if let Some(unwrapped) = unwrap_copy_slice_view_arg(cx, args[idx], &arguments[idx])
                {
                    arguments[idx] = unwrapped;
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
        if let Some(SlotParts { buf, off }) = unwrapped_slot {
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
            let s0_unwrapped = if let Some(SlotParts { buf, off }) = s0 {
                flat.push(buf);
                flat.push(off);
                true
            } else {
                flat.push(arguments[0].clone());
                false
            };
            let s1_unwrapped = if let Some(SlotParts { buf, off }) = s1 {
                flat.push(buf);
                flat.push(off);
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
        u32_norm,
        track_caller,
        captured,
        prelude,
    };
    let outcome = match intrinsic.lower(name)? {
        Some(outcome) => outcome,
        // No native lowering: fall back to the intrinsic's own MIR body, or emit a zombie.
        None => {
            return lower_intrinsic_fallback(
                intrinsic.cx,
                name,
                fallback,
                args,
                intrinsic.captured,
                intrinsic.prelude,
            );
        }
    };
    let prelude = intrinsic.prelude;
    let cx = intrinsic.cx;
    Ok(match outcome {
        Outcome::Value(value) => Lowered::Value(prelude, value),
        Outcome::Pair(pair) => Lowered::Pair(prelude, pair),
        Outcome::FreshPair(fresh) => lower_outcome_fresh_pair(cx, op.result, prelude, fresh)?,
        Outcome::Limbs(limbs) => lower_outcome_limbs(cx, op.result, prelude, limbs)?,
        Outcome::Done(stmts) => {
            let mut out = prelude;
            out.extend(stmts);
            Lowered::Done(out)
        }
    })
}

fn lower_intrinsic_fallback(
    cx: &mut JsCx<'_>,
    name: &str,
    fallback: Option<DirectItemRef>,
    args: &[ValueId],
    captured: Option<Vec<Expr>>,
    prelude: Vec<Stmt>,
) -> Res<Lowered> {
    match fallback {
        Some(item) => {
            let fn_name = cx
                .interned_str(
                    item.link_name,
                    OpClass::Intrinsic,
                    "intrinsic fallback link name",
                )?
                .to_owned();
            let arguments = match captured {
                Some(arguments) => arguments,
                None => args
                    .iter()
                    .map(|arg| cx.expr_of(*arg))
                    .collect::<Res<_>>()?,
            };
            Ok(Lowered::Value(
                prelude,
                jsast::call(jsast::id(fn_name), arguments),
            ))
        }
        None => Ok(Lowered::Value(
            prelude,
            cx.zombie(format!("intrinsic `{name}` is not supported by mires")),
        )),
    }
}

fn lower_outcome_fresh_pair(
    cx: &mut JsCx<'_>,
    result: Option<ValueId>,
    mut prelude: Vec<Stmt>,
    fresh: FreshPair,
) -> Res<Lowered> {
    if let Some(res) = result {
        if cx.is_i64_pair_value(res) && !cx.is_inline(res) {
            return cx
                .bind_fresh_i64_pair_result(res, prelude, fresh)
                .map(Lowered::Done);
        }
        let settled = fresh.settle(cx, &mut prelude);
        Ok(Lowered::Pair(prelude, settled))
    } else {
        fresh.discard(&mut prelude);
        Ok(Lowered::Done(prelude))
    }
}

fn lower_outcome_limbs(
    cx: &mut JsCx<'_>,
    result: Option<ValueId>,
    prelude: Vec<Stmt>,
    limbs: I128LimbsExpr,
) -> Res<Lowered> {
    if let Some(res) = result {
        if cx.is_i128_limbs_value(res) {
            return cx
                .bind_i128_limbs_result(res, prelude, limbs)
                .map(Lowered::Done);
        }
        let signed = super::i128_limbs::i128_signedness(cx.table, cx.ty_of(res)?).unwrap_or(false);
        Ok(Lowered::Value(
            prelude,
            limbs.into_bigint(signed).into_expr(),
        ))
    } else {
        let mut out = prelude;
        for lane in limbs.0 {
            if !lane.is_trivial() {
                out.push(jsast::expr_stmt(lane.into_expr()));
            }
        }
        Ok(Lowered::Done(out))
    }
}

/// The state of one intrinsic call's lowering.
struct Intrinsic<'a, 'b> {
    cx: &'a mut JsCx<'b>,
    types: &'a [TypeId],
    args: &'a [ValueId],
    result: Option<ValueId>,
    result_ty: Option<TypeId>,
    u32_norm: U32Norm,
    track_caller: CallerLocation,
    captured: Option<Vec<Expr>>,
    prelude: Vec<Stmt>,
}

impl Intrinsic<'_, '_> {
    /// The dispatch table. `None` means "no native lowering".
    fn lower(&mut self, name: &str) -> Res<Option<Outcome>> {
        if name.starts_with("simd_") {
            return Ok(Some(self.unsupported(format!(
                "the SIMD intrinsic `{name}` is not supported by mires"
            ))));
        }
        if name.ends_with("f16") || name.ends_with("f128") {
            return Ok(Some(self.unsupported(format!(
                "`{name}` is not supported by mires: JavaScript has no `f16` or `f128`"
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
                OpKind::Const(ConstTree::Scalar {
                    bits,
                    width: mires_object::jir::types::IntWidth::W32,
                }) => {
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

    /// Binds `value` into a hoisted temporary in `self.prelude` unless it is already a simple
    /// atomic expression, returning a reusable [`super::Atom`].
    fn bind_atom(&mut self, value: Expr) -> super::Atom {
        self.cx.bind_atom(&mut self.prelude, value)
    }

    /// A `usize` literal, in whichever representation `usize` has on this target.
    fn usize_literal(&self, value: u64) -> Res<Expr> {
        let ty = self.ret_ty()?;
        Ok(value::int_literal(self.cx.table, ty, u128::from(value))
            .unwrap_or_else(|| jsast::num(value as f64)))
    }

    /// Records an intrinsic this backend cannot lower: the zombie stands in for the value so the
    /// call site still lowers completely and aborts if reached at runtime.
    fn unsupported(&mut self, message: String) -> Outcome {
        Outcome::Value(self.cx.zombie(message))
    }
}

/// Returns `true` when `path` is `[Proj::Deref]` followed exclusively by zero-offset
/// transparent-wrapper non-ZST field projections (`#[repr(transparent)] struct UninitSlice([MaybeUninit<u8>])`).
fn is_zero_offset_transparent_deref_path(
    table: &mires_object::jir::types::TypeTable,
    base_ptr_ty: TypeId,
    path: &[mires_jir_ssa::repr::Proj],
) -> bool {
    use mires_jir_ssa::repr::Proj;
    use mires_object::jir::types::FieldKey;

    let [Proj::Deref, rest @ ..] = path else {
        return false;
    };
    let Some(mut cur_ty) = value::pointee_of(table, base_ptr_ty) else {
        return false;
    };
    for proj in rest {
        let Proj::Field { field, ty } = proj else {
            return false;
        };
        if table.is_zst(cur_ty) || table.is_zst(*ty) {
            return false;
        }
        let Some(tf) = table.get(cur_ty).and_then(|d| d.js.transparent) else {
            return false;
        };
        if tf.field.as_u32() != *field {
            return false;
        }
        if !table
            .field(cur_ty, None, mires_object::jir::types::FieldIdx(*field))
            .is_some_and(|f| f.key == FieldKey::Transparent && f.offset == 0)
        {
            return false;
        }
        cur_ty = *ty;
    }
    true
}

/// Returns `true` when `ty` is a 1-byte non-indirect type or a slice of one.
fn is_byte_ptr_or_slice_pointee(
    table: &mires_object::jir::types::TypeTable,
    ptr_ty: TypeId,
) -> bool {
    let Some(pt) = value::pointee_of(table, ptr_ty) else {
        return false;
    };
    if let Some(mires_object::jir::types::TypeKind::Slice(elem)) =
        value::kind(table, table.peeled(pt))
    {
        value::size_of(table, *elem) == Some(1) && !table.is_indirect(*elem)
    } else {
        value::size_of(table, pt) == Some(1) && !table.is_indirect(pt)
    }
}

fn is_exact_byte_int(
    table: &mires_object::jir::types::TypeTable,
    ty: TypeId,
    expected_signed: bool,
) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(mires_object::jir::types::TypeKind::Integer {
            signed,
            width: mires_object::jir::types::IntWidth::W8,
        }) if *signed == expected_signed
    )
}

fn is_exact_byte_pointee_or_container(
    table: &mires_object::jir::types::TypeTable,
    ptr_ty: TypeId,
    expected_signed: bool,
) -> bool {
    let Some(pt) = value::pointee_of(table, ptr_ty) else {
        return false;
    };
    match value::kind(table, table.peeled(pt)) {
        Some(mires_object::jir::types::TypeKind::Slice(elem)) => {
            is_exact_byte_int(table, *elem, expected_signed)
        }
        Some(mires_object::jir::types::TypeKind::Array { element, length }) if *length > 0 => {
            is_exact_byte_int(table, *element, expected_signed)
        }
        _ => is_exact_byte_int(table, pt, expected_signed),
    }
}

pub(super) fn call_receiver_is_native_vec(cx: &JsCx<'_>, args: &[ValueId]) -> bool {
    args.first()
        .and_then(|&a| cx.ty_of(a).ok())
        .and_then(|t| value::pointee_of(cx.table, t))
        .is_some_and(|vt| cx.heap().is_native_vec_ty(cx.table, vt))
}

/// Returns `true` only when `val` is statically guaranteed to be a plain unscaled byte-buffer slot
/// (no `$s` scale, no `$es` element-size tag, no `_view_sym` proxy, no `_unscale_refuse_of`, no
/// numeric address, and no string field key), making `__rt.slice_from_parts` and
/// `__rt.pod_field_byte` provably redundant for `copy_nonoverlapping` even when `!proxy_free()`.
fn is_provably_unscaled_byte_slot(cx: &JsCx<'_>, val: ValueId, expected_signed: bool) -> bool {
    use mires_jir_ssa::repr::{Proj, Root};
    use mires_object::jir::semantic::{BinaryOp, CallSemantic, CastKind, StandardOperation};
    use mires_object::jir::types::TypeKind;

    let table = cx.table;
    let is_byte_arr = |ty: TypeId| {
        matches!(
            value::kind(table, table.peeled(ty)),
            Some(TypeKind::Array { element, length })
                if *length > 0 && is_exact_byte_int(table, *element, expected_signed)
        )
    };
    let mut cur = val;
    for _ in 0..8 {
        let Some(op) = cx.def_of(cur) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) => cur = *u,
            OpKind::Aggregate { ty, fields, .. }
                if fields.len() == 1
                    && table.peeled(*ty) == table.peeled(cx.func.values[fields[0]].ty) =>
            {
                cur = fields[0];
            }
            OpKind::Field { base, field: 0, .. }
                if table.peeled(cx.func.values[cur].ty)
                    == table.peeled(cx.func.values[*base].ty) =>
            {
                cur = *base;
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                ..
            } if value::pointee_of(table, cx.func.values[*l].ty)
                .is_some_and(|pt| is_exact_byte_int(table, pt, expected_signed)) =>
            {
                cur = *l;
            }
            OpKind::Intrinsic { name, args, .. }
                if matches!(cx.interns.str(*name), Some("offset" | "arith_offset"))
                    && args.first().is_some_and(|a| {
                        value::pointee_of(table, cx.func.values[*a].ty)
                            .is_some_and(|pt| is_exact_byte_int(table, pt, expected_signed))
                    }) =>
            {
                cur = args[0];
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                v,
                from,
                to,
            } if is_exact_byte_pointee_or_container(table, *from, expected_signed)
                && is_exact_byte_pointee_or_container(table, *to, expected_signed) =>
            {
                cur = *v;
            }
            OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::NativeVecAsPtr
                        | StandardOperation::NativeVecAsMutPtr
                        | StandardOperation::NativeVecAsSlice
                        | StandardOperation::NativeVecAsMutSlice
                        | StandardOperation::VecAsSlice
                        | StandardOperation::VecAsMutSlice,
                    ),
                args,
                ..
            } => {
                return call_receiver_is_native_vec(cx, args)
                    && is_exact_byte_pointee_or_container(
                        table,
                        cx.func.values[cur].ty,
                        expected_signed,
                    );
            }
            OpKind::NativeVec(nv)
                if matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::AsPtr { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                ) =>
            {
                return !matches!(
                    nv.meta.storage,
                    mires_jir_ssa::repr::NativeVecStorage::Zst
                        | mires_jir_ssa::repr::NativeVecStorage::Utf16Str
                ) && is_exact_byte_pointee_or_container(
                    table,
                    cx.func.values[cur].ty,
                    expected_signed,
                );
            }
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }
                if path.is_empty()
                    || matches!(
                        path.as_slice(),
                        [Proj::Index(_)
                            | Proj::ConstantIndex {
                                from_end: false,
                                ..
                            }]
                    ) =>
            {
                return match root {
                    Root::Cell(cell) => {
                        !cx.cell_boxed(*cell) && is_byte_arr(cx.func.cells[*cell].ty)
                    }
                    Root::Value(inner) => {
                        is_byte_arr(cx.func.values[*inner].ty)
                            && cx.def_of(*inner).is_some_and(|def| {
                                matches!(
                                    def.kind,
                                    OpKind::Aggregate { .. }
                                        | OpKind::Repeat { .. }
                                        | OpKind::Const(_)
                                )
                            })
                    }
                };
            }
            _ => return false,
        }
    }
    false
}

/// Unwraps an inlined (`__rt.sfp` / `__rt.slice_from_parts`) or local-bound `OpKind::SliceView`
/// over a 1-byte non-indirect `PointerForm::Slot` pointer feeding `copy_nonoverlapping`,
/// eliminating the throwaway fat-slice indirection whenever either `byte_views.proxy_free()` holds
/// (covering both `has_typed_heap()` and `!has_typed_heap()`) or the inner slot is statically
/// proven to be an unscaled plain byte buffer.
fn unwrap_copy_slice_view_arg(cx: &JsCx<'_>, val: ValueId, expr: &Expr) -> Option<Expr> {
    use mires_jsast::jsast::ArgOrElem;
    use mires_runtime::rt_helper::ShimHelper;

    let table = cx.table;
    let val_pt = value::pointee_of(table, cx.ty_of(val).ok()?)?;
    if value::size_of(table, val_pt) != Some(1) || table.is_indirect(val_pt) {
        return None;
    }

    let (inlined_inner, peeled_pod_field_byte) = if let Expr::Call(callee, call_args) = expr {
        let raw_inner = match super::match_shim_member(callee) {
            Some(ShimHelper::Sfp) => {
                let [ArgOrElem::Value(inner_expr), ArgOrElem::Value(len_expr)] =
                    call_args.as_slice()
                else {
                    return None;
                };
                if !jsast::is_droppable(len_expr) {
                    return None;
                }
                inner_expr
            }
            Some(ShimHelper::SliceFromParts) => match call_args.as_slice() {
                [ArgOrElem::Value(inner_expr), ArgOrElem::Value(len_expr)]
                    if jsast::is_droppable(len_expr) =>
                {
                    inner_expr
                }
                [ArgOrElem::Value(inner_expr), ArgOrElem::Value(len_expr), ArgOrElem::Value(tag_expr)]
                    if jsast::is_droppable(len_expr) && jsast::is_droppable(tag_expr) =>
                {
                    inner_expr
                }
                _ => return None,
            },
            _ => return None,
        };
        if let Expr::Call(inner_callee, inner_args) = raw_inner {
            if super::match_shim_member(inner_callee) == Some(ShimHelper::PodFieldByte) {
                let [ArgOrElem::Value(unwrapped), ArgOrElem::Value(len_expr)] =
                    inner_args.as_slice()
                else {
                    return None;
                };
                if !jsast::is_droppable(len_expr) {
                    return None;
                }
                (Some(unwrapped.clone()), true)
            } else {
                (Some(raw_inner.clone()), false)
            }
        } else {
            (Some(raw_inner.clone()), false)
        }
    } else if matches!(expr, Expr::Ident(_)) {
        (None, false)
    } else {
        return None;
    };

    let mut cur = val;
    for _ in 0..16 {
        let op = cx.def_of(cur)?;
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) => cur = *u,
            OpKind::Cast {
                kind:
                    kind @ (mires_object::jir::semantic::CastKind::PtrToPtr
                    | mires_object::jir::semantic::CastKind::PointerCoercion
                    | mires_object::jir::semantic::CastKind::Transmute
                    | mires_object::jir::semantic::CastKind::Subtype),
                v,
                from,
                to,
            } if is_byte_ptr_or_slice_pointee(table, *from)
                && is_byte_ptr_or_slice_pointee(table, *to)
                && (!matches!(kind, mires_object::jir::semantic::CastKind::Transmute)
                    || table.pointer_form(*from) == table.pointer_form(*to)) =>
            {
                cur = *v;
            }
            OpKind::BorrowView {
                root: mires_jir_ssa::repr::Root::Value(u),
                path,
                ..
            }
            | OpKind::RawView {
                root: mires_jir_ssa::repr::Root::Value(u),
                path,
                ..
            } if cx.ty_of(*u).ok().is_some_and(|u_ty| {
                is_byte_ptr_or_slice_pointee(table, u_ty)
                    && is_zero_offset_transparent_deref_path(table, u_ty, path)
            }) =>
            {
                cur = *u;
            }
            OpKind::SliceView { ptr: inner_val, .. } => {
                let slice_pt = value::pointee_of(table, cx.ty_of(cur).ok()?)?;
                let mires_object::jir::types::TypeKind::Slice(elem) =
                    value::kind(table, table.peeled(slice_pt))?
                else {
                    return None;
                };
                if value::size_of(table, *elem) != Some(1) || table.is_indirect(*elem) {
                    return None;
                }
                let inner_ty = cx.ty_of(*inner_val).ok()?;
                if table.pointer_form(inner_ty) != Some(mires_object::jir::types::PointerForm::Slot)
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
                if !cx.plans.byte_views.proxy_free() || peeled_pod_field_byte {
                    let Some(mires_object::jir::types::TypeKind::Integer {
                        signed,
                        width: mires_object::jir::types::IntWidth::W8,
                    }) = value::kind(table, table.peeled(*elem))
                    else {
                        return None;
                    };
                    if !is_exact_byte_int(table, inner_pt, *signed)
                        || !is_provably_unscaled_byte_slot(cx, *inner_val, *signed)
                    {
                        return None;
                    }
                }
                if let Some(inner_expr) = inlined_inner {
                    return Some(inner_expr);
                }
                if cx.is_inline(*inner_val) {
                    if let Some(Op {
                        kind: OpKind::NativeVec(nv),
                        ..
                    }) = cx.def_of(*inner_val)
                    {
                        if let mires_jir_ssa::repr::NativeVecAction::AsPtr { vec: vec_arg }
                        | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { vec: vec_arg } =
                            nv.action
                        {
                            if !matches!(
                                nv.meta.storage,
                                mires_jir_ssa::repr::NativeVecStorage::Zst
                                    | mires_jir_ssa::repr::NativeVecStorage::Utf16Str
                            ) && !cx.is_inline(vec_arg)
                                && cx.ty_of(vec_arg).ok().and_then(|ty| table.pointer_form(ty))
                                    == Some(mires_object::jir::types::PointerForm::Thin)
                            {
                                let is_bare = nv.meta.storage.is_bare_array();
                                if let Some(vec_name) = cx.env.plan.names.get(&vec_arg) {
                                    if cx.unique_ssa_ident_value(vec_name) == Some(vec_arg) {
                                        let buf = if is_bare {
                                            jsast::id(vec_name.clone())
                                        } else {
                                            jsast::member(jsast::id(vec_name.clone()), "buf")
                                        };
                                        return Some(js_ptr::slot(buf, jsast::num(0.0)));
                                    }
                                }
                            }
                        }
                    }
                    if cx.heap().native_vec_enabled() {
                        if let Some(Op {
                            kind:
                                OpKind::Call {
                                    semantic:
                                        mires_object::jir::semantic::CallSemantic::Standard(
                                            mires_object::jir::semantic::StandardOperation::NativeVecAsPtr
                                            | mires_object::jir::semantic::StandardOperation::NativeVecAsMutPtr,
                                        ),
                                    args,
                                    ..
                                },
                            ..
                        }) = cx.def_of(*inner_val)
                        {
                            if let [vec_arg] = args.as_slice() {
                                let arg_ty = cx.ty_of(*vec_arg).ok();
                                let is_nvec = arg_ty
                                    .and_then(|ty| value::pointee_of(table, ty))
                                    .is_some_and(|vt| cx.heap().is_native_vec_ty(table, vt));
                                if is_nvec
                                    && !cx.is_inline(*vec_arg)
                                    && arg_ty.and_then(|ty| table.pointer_form(ty))
                                        == Some(mires_object::jir::types::PointerForm::Thin)
                                {
                                    let is_bare = arg_ty
                                        .and_then(|ty| value::pointee_of(table, ty))
                                        .is_some_and(|vt| cx.is_bare_arr_vec(vt));
                                    if let Some(vec_name) = cx.env.plan.names.get(vec_arg) {
                                        if cx.unique_ssa_ident_value(vec_name) == Some(*vec_arg) {
                                            let buf = if is_bare {
                                                jsast::id(vec_name.clone())
                                            } else {
                                                jsast::member(jsast::id(vec_name.clone()), "buf")
                                            };
                                            return Some(js_ptr::slot(buf, jsast::num(0.0)));
                                        }
                                    }
                                }
                            }
                        }
                    }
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
fn unwrap_safe_slot(expr: &Expr) -> Option<SlotParts> {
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
                    .any(|(k, v)| k == js_ptr::OFF && matches!(v, Expr::Num(_)))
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
    Some(SlotParts::new(buf, off))
}

#[cfg(test)]
mod unwrap_slice_view_tests {
    use mires_jir_ssa::repr::{
        Carrier, Func, Op, OpKind, RBlock, RCallee, RTerm, ValueDef, ValueId,
    };
    use mires_jsast::jsast;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, CastKind, DefinitionId, FnBody, InlineHint,
        ItemId, Signature, StandardOperation,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeId, TypeKind,
    };
    use mires_object::opts::{OptimizerConfig, Opts, Profile};

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::{LowerInput, StrWireRepr};

    fn mk_desc(id: u128, kind: TypeKind, size: u64) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: tid,
                byte_element: size == 1
                    && matches!(
                        int,
                        Some(IntFacts {
                            width: IntWidth::W8,
                            ..
                        })
                    ),
                shape: match int {
                    Some(i) => mires_object::jir::types::JsShape::Int(i),
                    None => mires_object::jir::types::JsShape::Plain,
                },
                is_freeze: false,
            },
        }
    }

    fn lower_with_plans(
        func: &Func,
        interns: &Interns,
        heap: HeapPlan,
        byte_views: ByteViewPlan,
    ) -> String {
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let js_name = JsName::new("copy_test".to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), None);
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let _plans_1 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_1,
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

    struct SliceCopyFixture {
        interns: Interns,
        copy_name: mires_object::jir::interns::StrId,
        vec_as_ptr: mires_object::jir::interns::StrId,
        u8_ty: TypeId,
        usize_ty: TypeId,
        unit_ty: TypeId,
        ptr_const_u8: TypeId,
        ptr_mut_u8: TypeId,
        ref_slice_u8: TypeId,
        ref_vec_u8: TypeId,
    }

    fn build_slice_copy_fixture() -> SliceCopyFixture {
        let mut interns = Interns::new();
        let copy_name = interns.intern_str("copy_nonoverlapping");
        let vec_as_ptr = interns.intern_str("vec_as_ptr");
        let vec_name = interns.intern_str("Vec");
        let u8_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let unit_ty = TypeId(3);
        let ptr_const_u8 = TypeId(4);
        let ptr_mut_u8 = TypeId(5);
        let slice_u8 = TypeId(6);
        let ref_slice_u8 = TypeId(7);
        let vec_u8 = TypeId(8);
        let ref_vec_u8 = TypeId(9);

        interns.types.insert(mk_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        ));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        interns
            .types
            .insert(mk_desc(3, TypeKind::Tuple(Vec::new()), 0));
        let mut pc = mk_desc(
            4,
            TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: false,
            },
            4,
        );
        pc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(pc);
        let mut pm = mk_desc(
            5,
            TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: true,
            },
            4,
        );
        pm.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(pm);
        let mut sl = mk_desc(6, TypeKind::Slice(u8_ty), 0);
        sl.js.is_indirect = true;
        sl.js.needs_clone = true;
        sl.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap());
        interns.types.insert(sl);
        let mut rsl = mk_desc(
            7,
            TypeKind::Reference {
                pointee: slice_u8,
                mutable: false,
            },
            8,
        );
        rsl.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        interns.types.insert(rsl);
        let mut vdesc = mk_desc(
            8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 500,
                },
                args: vec![u8_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: vec_name,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Vec(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            12,
        );
        vdesc.js.is_indirect = true;
        interns.types.insert(vdesc);
        let mut rv = mk_desc(
            9,
            TypeKind::Reference {
                pointee: vec_u8,
                mutable: false,
            },
            4,
        );
        rv.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(rv);

        SliceCopyFixture {
            interns,
            copy_name,
            vec_as_ptr,
            u8_ty,
            usize_ty,
            unit_ty,
            ptr_const_u8,
            ptr_mut_u8,
            ref_slice_u8,
            ref_vec_u8,
        }
    }

    fn test_item(h: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 1,
        }
    }

    fn test_vdef(ty: TypeId) -> ValueDef {
        ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        }
    }

    #[test]
    fn copy_nonoverlapping_unwraps_slice_from_parts_without_typed_heap_and_fails_closed() {
        let fx = build_slice_copy_fixture();
        let abi3 = AbiSignature {
            parameters: 3,
            spread: None,
            caller_location: false,
            inline: InlineHint::None,
        };
        let opaque_func = Func {
            item: test_item(901),
            sig: Signature {
                arguments: vec![fx.ptr_const_u8, fx.ptr_mut_u8, fx.usize_ty],
                result: fx.unit_ty,
                abi: abi3,
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                test_vdef(fx.ptr_const_u8),
                test_vdef(fx.ptr_mut_u8),
                test_vdef(fx.usize_ty),
                test_vdef(fx.ref_slice_u8),
                test_vdef(fx.ptr_const_u8),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::SliceView {
                            ptr: ValueId(0),
                            len: ValueId(2),
                        },
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(3),
                            from: fx.ref_slice_u8,
                            to: fx.ptr_const_u8,
                        },
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Intrinsic {
                            name: fx.copy_name,
                            types: vec![fx.u8_ty],
                            fallback: None,
                            args: vec![ValueId(4), ValueId(1), ValueId(2)],
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };

        let no_typed_heap = HeapPlan::default().with_native_vec(true);
        assert!(!no_typed_heap.has_typed_heap());
        let js_proxy_free_no_th = lower_with_plans(
            &opaque_func,
            &fx.interns,
            no_typed_heap.clone(),
            ByteViewPlan::proxy_free_elide_scalar(),
        );
        assert!(
            js_proxy_free_no_th.contains("__rt.copy_nonoverlapping($v1, $v0, $v2)")
                && !js_proxy_free_no_th.contains("let $v4"),
            "proxy_free without typed_heap must unwrap SliceView directly to $v0 for copy_nonoverlapping:\n{js_proxy_free_no_th}"
        );

        let js_raw_opaque = lower_with_plans(
            &opaque_func,
            &fx.interns,
            no_typed_heap,
            ByteViewPlan::raw_byte_derefs_plan(),
        );
        assert!(
            js_raw_opaque.contains("__rt.slice_from_parts(")
                && !js_raw_opaque.contains("__rt.copy_nonoverlapping($v1, $v0, $v2)"),
            "RawByteDerefs must NOT unwrap opaque *const u8 SliceView:\n{js_raw_opaque}"
        );
    }

    #[test]
    fn copy_nonoverlapping_unwraps_proven_unscaled_vec_slice_view_under_raw_byte_derefs() {
        let fx = build_slice_copy_fixture();
        let abi3 = AbiSignature {
            parameters: 3,
            spread: None,
            caller_location: false,
            inline: InlineHint::None,
        };
        let vec_func = Func {
            item: test_item(902),
            sig: Signature {
                arguments: vec![fx.ref_vec_u8, fx.ptr_mut_u8, fx.usize_ty],
                result: fx.unit_ty,
                abi: abi3,
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                test_vdef(fx.ref_vec_u8),
                test_vdef(fx.ptr_mut_u8),
                test_vdef(fx.usize_ty),
                test_vdef(fx.ptr_const_u8),
                test_vdef(fx.ref_slice_u8),
                test_vdef(fx.ptr_const_u8),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: test_item(903),
                                link_name: fx.vec_as_ptr,
                            },
                            args: vec![ValueId(0)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsPtr),
                        },
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::SliceView {
                            ptr: ValueId(3),
                            len: ValueId(2),
                        },
                    },
                    Op {
                        result: Some(ValueId(5)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(4),
                            from: fx.ref_slice_u8,
                            to: fx.ptr_const_u8,
                        },
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Intrinsic {
                            name: fx.copy_name,
                            types: vec![fx.u8_ty],
                            fallback: None,
                            args: vec![ValueId(5), ValueId(1), ValueId(2)],
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };
        let no_typed_heap = HeapPlan::default().with_native_vec(true);
        let js_raw_vec = lower_with_plans(
            &vec_func,
            &fx.interns,
            no_typed_heap,
            ByteViewPlan::raw_byte_derefs_plan(),
        );
        assert!(
            !js_raw_vec.contains("__rt.copy_nonoverlapping($v1, $v5, $v2)")
                && !js_raw_vec.contains("let $v5"),
            "provably unscaled NativeVecAsPtr SliceView must unwrap directly to $v0.buf slot for copy_nonoverlapping even under RawByteDerefs:\n{js_raw_vec}"
        );
    }
}
