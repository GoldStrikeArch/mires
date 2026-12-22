//! Inline `unscale_scalar` offset-chain peeling and guarded bitwise LE read/write lowering.

use mires_jir_ssa::repr::ValueId;
use mires_jsast::jsast::{self, AssignTarget, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr::{self, BUF, OFF};
use mires_object::jir::types::TypeId;
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::ast_util::{expr_mentions_ident, is_zero_num};
use super::super::super::{match_shim_member, shim_call, JsCx};
use super::super::cast::type_fp;
use super::super::{parse_slot_literal, peel_seq_ref, sequenced_vec, SlotExpr, SlotLiteralKind};
use super::le_bytes::{
    flat_byte_buf_guard_at, flat_u8_ta_guard_at, le_byte_load_32, le_byte_load_64_pair,
    le_byte_store_stmts, scalar_int_le_spec, FlatBufGuardSpec,
};

pub(super) const SAFE_OFFSET_LIMIT: f64 = 4_503_599_627_370_495.0;

struct PeeledOffsetStep {
    after_base: Vec<Expr>,
    deltas: Vec<Expr>,
    wrapping_width: Option<u64>,
}

struct UnscaleScalarAccess {
    pre_src: Vec<Expr>,
    src_expr: Expr,
    src_val: Option<ValueId>,
    force_may_raw_alloc: Option<bool>,
    force_w2_guard: bool,
    tail_args: Vec<Expr>,
    signed: bool,
    bits: u32,
    width: u64,
    steps: Vec<PeeledOffsetStep>,
}

struct PeeledStepRef<'a> {
    before_base: Vec<Expr>,
    base: &'a Expr,
    after_base: Vec<Expr>,
    deltas: Vec<Expr>,
    wrapping_width: Option<u64>,
}

impl<'a> JsCx<'a> {
    /// Peels zero or more `ptr_add` / `ptr_wrapping_add` offset layers surrounding either a
    /// syntactic `__rt.unscale_scalar(src, size, mk, kind[, tfp])` call or an identifier naming an
    /// elided non-inline byte-to-scalar `Cast`.
    fn extract_unscale_scalar_access(
        &mut self,
        expected_pointee: Option<TypeId>,
        pointer: &Expr,
    ) -> Option<UnscaleScalarAccess> {
        let expected_spec = match expected_pointee {
            Some(ty) => Some(scalar_int_le_spec(self.table, ty)?),
            None => None,
        };
        let expected_width = expected_spec.map(|(_, bits)| u64::from(bits / 8));

        let mut cur = pointer;
        let mut steps: Vec<PeeledOffsetStep> = Vec::new();
        let mut pre_src: Vec<Expr> = Vec::new();
        const MAX_OFFSET_PEEL: usize = 16;

        for _ in 0..MAX_OFFSET_PEEL {
            if let Some(peeled) = peel_unscale_offset_step(cur, expected_width) {
                pre_src.extend(peeled.before_base);
                steps.push(PeeledOffsetStep {
                    after_base: peeled.after_base,
                    deltas: peeled.deltas,
                    wrapping_width: peeled.wrapping_width,
                });
                cur = peeled.base;
                continue;
            }
            if let Expr::Seq(items) = cur {
                if items.len() >= 2 {
                    pre_src.extend(items[..items.len() - 1].iter().cloned());
                    cur = items.last()?;
                    continue;
                }
            }
            break;
        }

        let (
            src_expr,
            src_val,
            force_may_raw_alloc,
            force_w2_guard,
            tail_args,
            signed,
            bits,
            width,
        ) = match cur {
            Expr::Call(callee, args)
                if match_shim_member(callee) == Some(ShimHelper::UnscaleScalar)
                    && (4..=5).contains(&args.len()) =>
            {
                let Expr::Str(kind) = args[3].as_value()? else {
                    return None;
                };
                let (signed, bits) = match kind.as_str() {
                    "u16" => (false, 16u32),
                    "i16" => (true, 16u32),
                    "u32" => (false, 32u32),
                    "i32" => (true, 32u32),
                    "u64" => (false, 64u32),
                    "i64" => (true, 64u32),
                    _ => return None,
                };
                if let Some((exp_signed, exp_bits)) = expected_spec {
                    if bits != exp_bits || signed != exp_signed {
                        // Allow signedness mismatch only if caller explicitly passed `expected_pointee`
                        // and bits match (preserving existing `try_inline_unscale_scalar_read` behavior).
                        if bits != exp_bits {
                            return None;
                        }
                    }
                }
                let (signed, bits) = expected_spec.unwrap_or((signed, bits));
                let width = u64::from(bits / 8);
                if args[1].as_value() != Some(&jsast::num(width as f64)) {
                    return None;
                }
                let mut all_args = args
                    .iter()
                    .map(|arg| arg.as_value().cloned())
                    .collect::<Option<Vec<Expr>>>()?;
                let src_expr = all_args.remove(0);
                let src_val = match &src_expr {
                    Expr::Ident(name) => self.unique_ssa_ident_value(name),
                    _ => None,
                };
                (
                    src_expr, src_val, None, false, all_args, signed, bits, width,
                )
            }
            Expr::Ident(name) => {
                let ptr_val = self.unique_ssa_ident_value(name)?;
                let info = self.deferred_unscale_scalar_info(ptr_val)?;
                if let Some((_, exp_bits)) = expected_spec {
                    if info.bits != exp_bits {
                        return None;
                    }
                }
                let (signed, bits) = expected_spec.unwrap_or((info.signed, info.bits));
                let slot_id = jsast::id(name.clone());
                let src_expr = ptr::slot_buf(slot_id.clone());
                if info.has_offset {
                    steps.push(PeeledOffsetStep {
                        after_base: Vec::new(),
                        deltas: vec![ptr::slot_off(slot_id)],
                        wrapping_width: None,
                    });
                }
                let kind_expr = self.scalar_view_kind(info.to_pointee)?;
                let mk = self.zero_factory(info.to_pointee);
                let mut tail_args = vec![jsast::num(info.width as f64), mk, kind_expr];
                if !info.flags.elide_scale {
                    tail_args.push(jsast::num(f64::from(type_fp(self.table, info.to_peeled))));
                }
                (
                    src_expr,
                    None,
                    Some(info.flags.may_raw_alloc),
                    info.flags.needs_w2_guard,
                    tail_args,
                    signed,
                    bits,
                    info.width,
                )
            }
            _ => return None,
        };

        if steps
            .iter()
            .any(|s| s.wrapping_width.is_some_and(|w| w != width))
        {
            return None;
        }
        steps.reverse();
        Some(UnscaleScalarAccess {
            pre_src,
            src_expr,
            src_val,
            force_may_raw_alloc,
            force_w2_guard,
            tail_args,
            signed,
            bits,
            width,
            steps,
        })
    }

    /// Rewrites a syntactic `__rt.unscale_scalar(src, size, mk, kind[, tfp])` read (optionally
    /// wrapped in `PtrOffset` chains, or referencing an elided non-inline byte-to-scalar cast)
    /// using the scalar kind tag in `args[3]` (`"u16"`, `"i16"`, `"u32"`, `"i32"`, `"u64"`, `"i64"`).
    pub(in super::super) fn try_inline_unscale_scalar_read_from_ast(
        &mut self,
        pointer: &Expr,
    ) -> Option<Expr> {
        let access = self.extract_unscale_scalar_access(None, pointer)?;
        if access.force_w2_guard {
            return None;
        }
        self.emit_inline_unscale_scalar_read_access_with_w2(access, None, None, false)
    }

    /// Rewrites a single-access deref read of `__rt.unscale_scalar(src, size, mk, kind[, tfp])`
    /// (optionally wrapped in `PtrOffset` chains, or referencing an elided non-inline cast)
    /// on `u16|i16|u32|i32|u64|i64` to an inline bitwise LE load on flat byte buffers, falling
    /// back to World-2 inline loads (when `needs_w2_guard`) or `__rt.unscale_scalar`.
    pub(super) fn try_inline_unscale_scalar_read_with_w2(
        &mut self,
        pointee: TypeId,
        pointer: &Expr,
        ptr_val: Option<ValueId>,
        needs_w2_guard: bool,
    ) -> Option<Expr> {
        let access = self.extract_unscale_scalar_access(Some(pointee), pointer)?;
        let eff_w2 = needs_w2_guard || access.force_w2_guard;
        self.emit_inline_unscale_scalar_read_access_with_w2(access, Some(pointee), ptr_val, eff_w2)
    }

    /// Materializes `access` left-to-right (prefixes -> `p` -> offset setups -> materialized
    /// element deltas), returning `(p, byte_delta, slow_steps, may_raw_alloc)`.
    fn materialize_unscale_scalar_access(
        &mut self,
        access: UnscaleScalarAccess,
        prelude: &mut Vec<Expr>,
    ) -> (Expr, Option<Expr>, Vec<(Expr, bool)>, bool) {
        prelude.extend(access.pre_src);
        let may_raw_alloc = access.force_may_raw_alloc.unwrap_or_else(|| {
            self.ptr_summary_of_val_or_expr(access.src_val, &access.src_expr)
                .may_be_raw_alloc
        });
        let src_written_later = matches!(
            &access.src_expr,
            Expr::Ident(name)
                if access.steps.iter().any(|s| {
                    s.after_base.iter().any(|e| expr_mentions_ident(e, name))
                        || s.deltas.iter().any(|d| expr_mentions_ident(d, name))
                })
        );
        let p = if matches!(access.src_expr, Expr::Ident(_)) && !src_written_later {
            access.src_expr
        } else {
            let name = self.alloc_temp();
            prelude.push(jsast::assign(
                AssignTarget::ident(name.clone()),
                access.src_expr,
            ));
            jsast::id(name)
        };

        // Flatten step-by-step in exact inner-to-outer execution order, coalescing consecutive
        // non-wrapping steps while keeping each wrapping step separate for exact slow fallback.
        let mut slow_steps: Vec<(Expr, bool)> = Vec::new();
        let mut pending_nonwrap: Option<Expr> = None;

        let flush_nonwrap = |cx: &mut JsCx<'_>,
                             pending: &mut Option<Expr>,
                             prelude: &mut Vec<Expr>,
                             out: &mut Vec<(Expr, bool)>| {
            let Some(delta) = pending.take() else {
                return;
            };
            if is_zero_num(&delta) {
                return;
            }
            let atom = if matches!(delta, Expr::Ident(_) | Expr::Num(_)) {
                delta
            } else {
                let name = cx.alloc_temp();
                prelude.push(jsast::assign(AssignTarget::ident(name.clone()), delta));
                jsast::id(name)
            };
            out.push((atom, false));
        };

        for step in access.steps {
            let is_wrapping = step.wrapping_width.is_some();
            if !step.after_base.is_empty() {
                if let Some(prev) = pending_nonwrap.as_mut() {
                    if !matches!(prev, Expr::Ident(_) | Expr::Num(_)) {
                        let name = self.alloc_temp();
                        let val = std::mem::replace(prev, jsast::id(name.clone()));
                        prelude.push(jsast::assign(AssignTarget::ident(name), val));
                    }
                }
                prelude.extend(step.after_base);
            }
            if is_wrapping {
                flush_nonwrap(self, &mut pending_nonwrap, prelude, &mut slow_steps);
                for delta in step.deltas {
                    let atom = if matches!(delta, Expr::Ident(_) | Expr::Num(_)) {
                        delta
                    } else {
                        let name = self.alloc_temp();
                        prelude.push(jsast::assign(AssignTarget::ident(name.clone()), delta));
                        jsast::id(name)
                    };
                    slow_steps.push((atom, true));
                }
            } else {
                for delta in step.deltas {
                    pending_nonwrap = Some(match pending_nonwrap {
                        None => delta,
                        Some(prev) => add_elem_deltas(prev, delta),
                    });
                }
            }
        }
        flush_nonwrap(self, &mut pending_nonwrap, prelude, &mut slow_steps);

        let mut total_delta: Option<Expr> = None;
        for (d, _) in &slow_steps {
            total_delta = Some(match total_delta {
                None => d.clone(),
                Some(prev) => add_elem_deltas(prev, d.clone()),
            });
        }
        let byte_delta = match total_delta {
            None => None,
            Some(ref e) if is_zero_num(e) => None,
            Some(ref e)
                if const_int_f64(e)
                    .is_some_and(|n| (n * access.width as f64).abs() <= SAFE_OFFSET_LIMIT) =>
            {
                let n = const_int_f64(e).expect("checked Some");
                Some(jsast::num(n * access.width as f64))
            }
            Some(other) => {
                let d_atom = if matches!(other, Expr::Ident(_) | Expr::Num(_)) {
                    other
                } else {
                    let name = self.alloc_temp();
                    prelude.push(jsast::assign(AssignTarget::ident(name.clone()), other));
                    jsast::id(name)
                };
                // Multiply in JS f64 (never `<<`), so huge/negative offsets cannot wrap mod 2^32
                // and forge an in-bounds byte offset.
                Some(jsast::binary(
                    BinOp::Mul,
                    d_atom,
                    jsast::num(access.width as f64),
                ))
            }
        };

        (p, byte_delta, slow_steps, may_raw_alloc)
    }

    fn apply_slow_unscale_steps(
        &mut self,
        unscaled: Expr,
        slow_steps: Vec<(Expr, bool)>,
        width: u64,
    ) -> Expr {
        let mut cur = unscaled;
        for (delta, is_wrapping) in slow_steps {
            if is_wrapping {
                cur = shim_call(
                    ShimHelper::Offset,
                    vec![cur, delta, jsast::num(width as f64)],
                );
            } else if is_zero_num(&delta) {
                continue;
            } else {
                let mut seq = Vec::new();
                let u = if matches!(cur, Expr::Ident(_)) {
                    cur
                } else {
                    let name = self.alloc_temp();
                    seq.push(jsast::assign(AssignTarget::ident(name.clone()), cur));
                    jsast::id(name)
                };
                let shifted = ptr::slot(
                    ptr::slot_buf(u.clone()),
                    jsast::binary(BinOp::Add, ptr::slot_off(u.clone()), delta.clone()),
                );
                let step_expr = if const_int_f64(&delta).is_some_and(|n| n != 0.0) {
                    shifted
                } else {
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, delta, jsast::num(0)),
                        u,
                        shifted,
                    )
                };
                cur = sequenced_vec(seq, step_expr);
            }
        }
        cur
    }

    fn emit_inline_unscale_scalar_read_access_with_w2(
        &mut self,
        access: UnscaleScalarAccess,
        pointee: Option<TypeId>,
        ptr_val: Option<ValueId>,
        needs_w2_guard: bool,
    ) -> Option<Expr> {
        let signed = access.signed;
        let bits = access.bits;
        let width = access.width;
        let mut fb_args = Vec::with_capacity(1 + access.tail_args.len());
        let tail_args = access.tail_args.clone();
        let mut seq = Vec::new();
        let (p, byte_delta, slow_steps, may_raw_alloc) =
            self.materialize_unscale_scalar_access(access, &mut seq);
        let w2_load_opt = if needs_w2_guard {
            let pt = pointee?;
            let w2_ptr = match &byte_delta {
                Some(bd) => jsast::binary(
                    BinOp::UShr,
                    jsast::binary(BinOp::Add, p.clone(), bd.clone()),
                    jsast::num(0),
                ),
                None => p.clone(),
            };
            Some(self.try_emit_world2_scalar_read_val(pt, &w2_ptr, ptr_val, true)?)
        } else {
            None
        };
        fb_args.push(p.clone());
        fb_args.extend(tail_args);
        let buf_var = self.alloc_temp();
        let off_var = self.alloc_temp();
        let buf_id = jsast::id(buf_var.clone());
        let off_id = jsast::id(off_var.clone());
        let guard = flat_byte_buf_guard_at(
            self,
            &FlatBufGuardSpec {
                ptr_id: &p,
                buf_var: &buf_var,
                off_var: &off_var,
                width,
                byte_delta: byte_delta.as_ref(),
                may_raw_alloc,
            },
            true,
        );
        let fast = match bits {
            16 | 32 => le_byte_load_32(&buf_id, &off_id, 0, bits, signed, true, false),
            64 => le_byte_load_64_pair(&buf_id, &off_id, true)
                .into_bigint(signed)
                .into_expr(),
            _ => return None,
        };
        let slow_slot = self.apply_slow_unscale_steps(
            shim_call(ShimHelper::UnscaleScalar, fb_args),
            slow_steps,
            width,
        );
        let w1_slow = SlotExpr::from_expr(slow_slot).read(self);
        let slow = match w2_load_opt {
            Some(w2_load) => jsast::cond(Self::world2_ptr_guard(&p), w2_load, w1_slow),
            None => w1_slow,
        };
        Some(sequenced_vec(seq, jsast::cond(guard, fast, slow)))
    }

    /// Rewrites a single-access deref write through `__rt.unscale_scalar(src, size, mk, kind[, tfp])`
    /// (optionally wrapped in `PtrOffset` chains, or referencing an elided non-inline cast)
    /// on `u16|i16|u32|i32|u64|i64` to inline bitwise LE byte stores on flat byte buffers, falling
    /// back to World-2 inline stores or `__rt.unscale_scalar` for scaled/fresh/Proxy pointers.
    pub(in super::super::super) fn try_inline_unscale_scalar_write(
        &mut self,
        pointee: TypeId,
        pointer: &Expr,
        value: &Expr,
    ) -> Option<Vec<Stmt>> {
        let ptr_world = self.ptr_world_of_expr(pointer);
        if ptr_world.is_world2_linear() {
            return self.try_emit_world2_scalar_write_val(pointee, pointer, None, value, true);
        }
        if let Some(stmts) = self.try_inline_unscale_scalar_write_with_w2(
            pointee,
            pointer,
            None,
            value,
            ptr_world.needs_w2_guard(),
        ) {
            return Some(stmts);
        }
        if ptr_world.needs_w2_guard() {
            return self.try_emit_world2_scalar_write_val(pointee, pointer, None, value, false);
        }
        None
    }

    pub(super) fn try_inline_unscale_scalar_write_with_w2(
        &mut self,
        pointee: TypeId,
        pointer: &Expr,
        ptr_val: Option<ValueId>,
        value: &Expr,
        needs_w2_guard: bool,
    ) -> Option<Vec<Stmt>> {
        let access = self.extract_unscale_scalar_access(Some(pointee), pointer)?;
        let eff_w2 = needs_w2_guard || access.force_w2_guard;
        let bits = access.bits;
        let width = access.width;
        let tail_args = access.tail_args.clone();
        let mut prelude = Vec::new();
        let (p, byte_delta, slow_steps, may_raw_alloc) =
            self.materialize_unscale_scalar_access(access, &mut prelude);
        let mut stmts: Vec<Stmt> = prelude.into_iter().map(jsast::expr_stmt).collect();
        let v = if matches!(value, Expr::Ident(_) | Expr::Num(_)) {
            value.clone()
        } else {
            let (bv, id_v) = self.temp(value.clone());
            stmts.push(bv);
            id_v
        };
        let w2_store_opt = if eff_w2 {
            let w2_ptr = match &byte_delta {
                Some(bd) => jsast::binary(
                    BinOp::UShr,
                    jsast::binary(BinOp::Add, p.clone(), bd.clone()),
                    jsast::num(0),
                ),
                None => p.clone(),
            };
            Some(self.try_emit_world2_scalar_write_val(pointee, &w2_ptr, ptr_val, &v, true)?)
        } else {
            None
        };
        let mut fb_args = Vec::with_capacity(1 + tail_args.len());
        fb_args.push(p.clone());
        fb_args.extend(tail_args);
        let buf_var = self.alloc_temp();
        let off_var = self.alloc_temp();
        let buf_id = jsast::id(buf_var.clone());
        let off_id = jsast::id(off_var.clone());
        // Only fast-path `Uint8Array` (unsigned 0..255) and non-`i8` raw heap `Array`s; `Int8Array`
        // falls back cleanly to `__rt.unscale_scalar`.
        let guard = flat_u8_ta_guard_at(
            self,
            &FlatBufGuardSpec {
                ptr_id: &p,
                buf_var: &buf_var,
                off_var: &off_var,
                width,
                byte_delta: byte_delta.as_ref(),
                may_raw_alloc,
            },
        );
        let fast = if bits == 64 {
            let (lo_e, hi_e) = super::super::super::i64_pair::BigIntExpr::from_bigint(v.clone())
                .unpack_to_pair()
                .into_pair();
            let (bl, lo_id) = self.temp(lo_e);
            let (bh, hi_id) = self.temp(hi_e);
            let mut body = vec![bl, bh];
            body.extend(le_byte_store_stmts(
                &buf_id,
                &off_id,
                &lo_id,
                Some(&hi_id),
                8,
                false,
            ));
            body
        } else {
            le_byte_store_stmts(&buf_id, &off_id, &v, None, width, false)
        };
        let slow_slot = self.apply_slow_unscale_steps(
            shim_call(ShimHelper::UnscaleScalar, fb_args),
            slow_steps,
            width,
        );
        let (mut w1_slow, target) = SlotExpr::from_expr(slow_slot).element_target(self);
        w1_slow.push(jsast::assign_stmt(target, v));
        let slow = match w2_store_opt {
            Some(w2_body) => vec![jsast::if_else(Self::world2_ptr_guard(&p), w2_body, w1_slow)],
            None => w1_slow,
        };
        stmts.push(jsast::if_else(guard, fast, slow));
        Some(stmts)
    }
}

fn const_int_f64(expr: &Expr) -> Option<f64> {
    let n = match expr {
        Expr::Num(n) => *n,
        Expr::Unary(UnOp::Neg, inner) => match inner.as_ref() {
            Expr::Num(n) => -*n,
            _ => return None,
        },
        _ => return None,
    };
    (n.is_finite() && n.fract() == 0.0).then_some(n)
}

fn add_elem_deltas(a: Expr, b: Expr) -> Expr {
    if is_zero_num(&b) {
        return a;
    }
    if is_zero_num(&a) {
        return b;
    }
    if let (Some(x), Some(y)) = (const_int_f64(&a), const_int_f64(&b)) {
        if (x + y).abs() <= SAFE_OFFSET_LIMIT {
            return jsast::num(x + y);
        }
    }
    jsast::binary(BinOp::Add, a, b)
}

fn peel_member_off_adds(expr: &Expr, base_obj: &Expr) -> Option<Vec<Expr>> {
    let mut deltas = Vec::new();
    let mut cur = expr;
    for _ in 0..16 {
        match cur {
            Expr::Binary(BinOp::Add, lhs, rhs) => {
                deltas.push((**rhs).clone());
                cur = lhs;
            }
            Expr::Binary(BinOp::Sub, lhs, rhs) => {
                deltas.push(jsast::unary(UnOp::Neg, (**rhs).clone()));
                cur = lhs;
            }
            Expr::Member(obj, prop) if prop == OFF && obj.as_ref() == base_obj => {
                if deltas.is_empty() {
                    return None;
                }
                deltas.reverse();
                return Some(deltas);
            }
            _ => return None,
        }
    }
    None
}

fn match_ident_binding_in_prefix<'a>(
    prefix: &'a [Expr],
    ident: &str,
    deltas: &[Expr],
) -> Option<(Vec<Expr>, &'a Expr, Vec<Expr>)> {
    let bind_idx = prefix.iter().rposition(|e| {
        matches!(
            e,
            Expr::Assign(AssignTarget::Ident(lhs), _) if lhs == ident
        )
    })?;
    let Expr::Assign(_, rhs) = &prefix[bind_idx] else {
        return None;
    };
    if prefix[..bind_idx]
        .iter()
        .any(|e| expr_mentions_ident(e, ident))
        || prefix[bind_idx + 1..]
            .iter()
            .any(|e| expr_mentions_ident(e, ident))
        || deltas.iter().any(|d| expr_mentions_ident(d, ident))
    {
        return None;
    }
    Some((
        prefix[..bind_idx].to_vec(),
        rhs.as_ref(),
        prefix[bind_idx + 1..].to_vec(),
    ))
}

fn match_world2_ptr_guard(expr: &Expr) -> Option<&Expr> {
    let Expr::Binary(BinOp::And, lhs, rhs) = expr else {
        return None;
    };
    let Expr::Binary(BinOp::StrictEq, ty_e, str_e) = lhs.as_ref() else {
        return None;
    };
    let Expr::Unary(UnOp::TypeOf, p1) = ty_e.as_ref() else {
        return None;
    };
    if !matches!(str_e.as_ref(), Expr::Str(s) if s == "number") {
        return None;
    }
    let Expr::Binary(BinOp::Lt, or_e, zero_e) = rhs.as_ref() else {
        return None;
    };
    if !is_zero_num(zero_e) {
        return None;
    }
    let Expr::Binary(BinOp::BitOr, p2, zero2) = or_e.as_ref() else {
        return None;
    };
    if !is_zero_num(zero2) || p1.as_ref() != p2.as_ref() {
        return None;
    }
    Some(p1.as_ref())
}

fn match_world2_offset_expr(
    expr: &Expr,
    base: &Expr,
    delta: &Expr,
    expected_width: Option<u64>,
) -> bool {
    let Expr::Binary(BinOp::UShr, add_e, zero_e) = expr else {
        return false;
    };
    if !is_zero_num(zero_e) {
        return false;
    }
    let Expr::Binary(BinOp::Add, p_in, scaled_e) = add_e.as_ref() else {
        return false;
    };
    if p_in.as_ref() != base {
        return false;
    }
    let width_ok = |w: f64| {
        let wi = w as u64;
        matches!(wi, 2 | 4 | 8) && w == wi as f64 && expected_width.is_none_or(|ew| ew == wi)
    };
    match scaled_e.as_ref() {
        Expr::Call(callee, args) if args.len() == 2 => {
            if !matches!(
                callee.as_ref(),
                Expr::Member(obj, prop) if matches!(obj.as_ref(), Expr::Ident(m) if m == "Math") && prop == "imul"
            ) {
                return false;
            }
            let (Some(a0), Some(a1)) = (args[0].as_value(), args[1].as_value()) else {
                return false;
            };
            a0 == delta && matches!(a1, Expr::Num(w) if width_ok(*w))
        }
        Expr::Num(scaled) => {
            let Some(d) = const_int_f64(delta) else {
                return false;
            };
            if d == 0.0 {
                *scaled == 0.0
            } else if let Some(ew) = expected_width {
                *scaled == d * (ew as f64)
            } else {
                [2.0, 4.0, 8.0].iter().any(|w| *scaled == d * w)
            }
        }
        _ => false,
    }
}

fn peel_unscale_offset_step<'a>(
    expr: &'a Expr,
    expected_width: Option<u64>,
) -> Option<PeeledStepRef<'a>> {
    // 1. Wrapping offset: `__rt.offset(base, delta, width)` (size 2, 4, or 8).
    if let Expr::Call(callee, args) = expr {
        if match_shim_member(callee) == Some(ShimHelper::Offset) && args.len() == 3 {
            let base = args[0].as_value()?;
            let delta = args[1].as_value()?;
            let Expr::Num(w) = args[2].as_value()? else {
                return None;
            };
            let width = match *w as u64 {
                2 if *w == 2.0 => 2,
                4 if *w == 4.0 => 4,
                8 if *w == 8.0 => 8,
                _ => return None,
            };
            if expected_width.is_some_and(|ew| ew != width) {
                return None;
            }
            return Some(PeeledStepRef {
                before_base: Vec::new(),
                base,
                after_base: Vec::new(),
                deltas: vec![delta.clone()],
                wrapping_width: Some(width),
            });
        }
    }

    let (prefix, tail) = peel_seq_ref(expr);

    // 1.5. World-2 guarded offset from `ptr_add_raw`:
    //      `(prefix..., typeof p === "number" && (p | 0) < 0 ? ((p + delta) >>> 0) : w1_offset)`.
    if let Expr::Cond(cond, then_e, else_e) = tail {
        if let Some(w2_base) = match_world2_ptr_guard(cond) {
            if let Some(inner) = peel_unscale_offset_step(else_e, expected_width) {
                if inner.before_base.is_empty()
                    && inner.after_base.is_empty()
                    && inner.wrapping_width.is_none()
                    && inner.base == w2_base
                    && inner.deltas.len() == 1
                    && match_world2_offset_expr(then_e, w2_base, &inner.deltas[0], expected_width)
                {
                    if let Expr::Ident(base_var) = w2_base {
                        if let Some((before_base, base_rhs, after_base)) =
                            match_ident_binding_in_prefix(prefix, base_var, &inner.deltas)
                        {
                            return Some(PeeledStepRef {
                                before_base,
                                base: base_rhs,
                                after_base,
                                deltas: inner.deltas,
                                wrapping_width: None,
                            });
                        }
                    }
                    return Some(PeeledStepRef {
                        before_base: Vec::new(),
                        base: w2_base,
                        after_base: prefix.to_vec(),
                        deltas: inner.deltas,
                        wrapping_width: None,
                    });
                }
            }
        }
    }

    // 2. Zero-guarded offset: `(prefix..., c === 0 ? base : { $b: base.$b, $o: base.$o + c })`.
    if let Expr::Cond(cond, then_e, else_e) = tail {
        if let Expr::Binary(BinOp::StrictEq, lhs, rhs) = cond.as_ref() {
            let c_cmp = if is_zero_num(rhs) {
                lhs.as_ref()
            } else if is_zero_num(lhs) {
                rhs.as_ref()
            } else {
                return None;
            };
            let slot = parse_slot_literal(else_e)?;
            if !matches!(slot.kind, SlotLiteralKind::Plain) || !slot.extras_droppable {
                return None;
            }
            let Expr::Member(buf_obj, buf_prop) = slot.buf else {
                return None;
            };
            if buf_prop != BUF || buf_obj.as_ref() != then_e.as_ref() {
                return None;
            }
            let Expr::Binary(BinOp::Add, off_lhs, off_rhs) = slot.off else {
                return None;
            };
            let Expr::Member(off_obj, off_prop) = off_lhs.as_ref() else {
                return None;
            };
            if off_prop != OFF || off_obj.as_ref() != then_e.as_ref() || off_rhs.as_ref() != c_cmp {
                return None;
            }
            let deltas = vec![c_cmp.clone()];
            if let Expr::Ident(base_var) = then_e.as_ref() {
                if let Some((before_base, base_rhs, after_base)) =
                    match_ident_binding_in_prefix(prefix, base_var, &deltas)
                {
                    return Some(PeeledStepRef {
                        before_base,
                        base: base_rhs,
                        after_base,
                        deltas,
                        wrapping_width: None,
                    });
                }
            }
            return Some(PeeledStepRef {
                before_base: Vec::new(),
                base: then_e.as_ref(),
                after_base: prefix.to_vec(),
                deltas,
                wrapping_width: None,
            });
        }
    }

    // 3. Unconditional offset slot literal: `(prefix..., { $b: base.$b, $o: base.$o + c1 [+ c2 ...] })`.
    if let Some(slot) = parse_slot_literal(tail) {
        if matches!(slot.kind, SlotLiteralKind::Plain) && slot.extras_droppable {
            if let Expr::Member(buf_obj, buf_prop) = slot.buf {
                if buf_prop == BUF {
                    if let Some(deltas) = peel_member_off_adds(slot.off, buf_obj.as_ref()) {
                        if let Expr::Ident(base_var) = buf_obj.as_ref() {
                            if let Some((before_base, base_rhs, after_base)) =
                                match_ident_binding_in_prefix(prefix, base_var, &deltas)
                            {
                                return Some(PeeledStepRef {
                                    before_base,
                                    base: base_rhs,
                                    after_base,
                                    deltas,
                                    wrapping_width: None,
                                });
                            }
                        }
                        return Some(PeeledStepRef {
                            before_base: Vec::new(),
                            base: buf_obj.as_ref(),
                            after_base: prefix.to_vec(),
                            deltas,
                            wrapping_width: None,
                        });
                    }
                }
            }
        }
    }

    None
}
