//! Local scalar <-> byte-array `copy_nonoverlapping` fast-path lowering.

use mires_jir_ssa::repr::{OpKind, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::jir::semantic::ConstTree;
use mires_object::jir::types::{IntWidth, TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::{shim_call, value, JsCx, Res};

/// Resolves `v` through trivial `Copy`/`Move` chains to an integer constant `1..=8`.
fn small_const_copy_count(cx: &JsCx<'_>, mut v: ValueId) -> Option<u64> {
    let mut seen = std::collections::BTreeSet::new();
    while seen.insert(v) {
        let op = cx.def_of(v)?;
        match op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => v = inner,
            OpKind::Const(ConstTree::Scalar { bits, .. }) if (1..=8).contains(&bits) => {
                return Some(bits as u64);
            }
            _ => return None,
        }
    }
    None
}

fn byte_ptr_signedness(cx: &JsCx<'_>, ty: TypeId) -> Option<bool> {
    let p = value::pointee_of(cx.table, ty)?;
    match value::kind(cx.table, cx.table.peeled(p)) {
        Some(TypeKind::Integer {
            signed,
            width: IntWidth::W8,
        }) => Some(*signed),
        _ => None,
    }
}

/// Walks `v` backwards through `Copy`/`Move` and same-sign byte-pointer casts looking for `target`.
fn traces_to_byte_cast(cx: &JsCx<'_>, mut v: ValueId, target: ValueId) -> bool {
    let mut seen = std::collections::BTreeSet::new();
    while seen.insert(v) {
        if v == target {
            return true;
        }
        let Some(op) = cx.def_of(v) else {
            return false;
        };
        match op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => v = inner,
            OpKind::Cast {
                v: inner, from, to, ..
            } if byte_ptr_signedness(cx, from).is_some()
                && byte_ptr_signedness(cx, from) == byte_ptr_signedness(cx, to) =>
            {
                v = inner;
            }
            _ => return false,
        }
    }
    false
}

/// Lowers verified `LocalScalarByteCopy` `copy_nonoverlapping(src, dst, count)` sites inline to
/// direct little-endian bitwise loads/stores on the byte buffer, avoiding `__rt.scale_scalar` and
/// `__rt.copy_nonoverlapping`.
pub(in crate::lower::js::intrinsics) fn try_lower_local_scalar_byte_copy(
    cx: &mut JsCx<'_>,
    src_val: ValueId,
    dst_val: ValueId,
    count_val: ValueId,
) -> Res<Option<Vec<Stmt>>> {
    let Some(count) = small_const_copy_count(cx, count_val) else {
        return Ok(None);
    };
    let (Ok(src_ty), Ok(dst_ty)) = (cx.ty_of(src_val), cx.ty_of(dst_val)) else {
        return Ok(None);
    };
    let (Some(src_signed), Some(dst_signed)) = (
        byte_ptr_signedness(cx, src_ty),
        byte_ptr_signedness(cx, dst_ty),
    ) else {
        return Ok(None);
    };

    let copies = crate::analysis::byte_views::find_local_scalar_byte_copies(cx.func, cx.interns);
    if copies.is_empty() {
        return Ok(None);
    }

    let matched = copies.into_iter().find_map(|copy| {
        if copy.copy_count != count {
            return None;
        }
        match copy.kind {
            crate::analysis::byte_views::LocalScalarByteCopyKind::LoadFromBytes
                if traces_to_byte_cast(cx, dst_val, copy.cast_val) =>
            {
                Some((copy, src_val, src_signed))
            }
            crate::analysis::byte_views::LocalScalarByteCopyKind::StoreToBytes
                if traces_to_byte_cast(cx, src_val, copy.cast_val) =>
            {
                Some((copy, dst_val, dst_signed))
            }
            _ => None,
        }
    });
    let Some((copy, other_val, other_signed)) = matched else {
        return Ok(None);
    };

    if let Some(bv) = cx.byte_view(other_val) {
        if !matches!(
            copy.kind,
            crate::analysis::byte_views::LocalScalarByteCopyKind::LoadFromBytes
        ) || copy.copy_count * 8 != u64::from(copy.bits)
        {
            return Ok(None);
        }
        let base_raw = cx.byte_view_base_expr(bv, other_val)?;
        let off_raw = cx.byte_view_off_expr(other_val)?;
        let cell_target = cx.cell_target(copy.cell)?;
        let mut stmts = Vec::new();
        let reuse = copy.copy_count > 1;
        let base = if !reuse || matches!(base_raw, Expr::Ident(_)) {
            base_raw
        } else {
            let (bb, b) = cx.temp(base_raw);
            stmts.push(bb);
            b
        };
        let off = if !reuse || matches!(off_raw, Expr::Ident(_) | Expr::Num(_)) {
            off_raw
        } else {
            let (bo, o) = cx.temp(off_raw);
            stmts.push(bo);
            o
        };
        let read_k = |k: u64| {
            let idx = if k == 0 {
                off.clone()
            } else if let Expr::Num(n) = off {
                jsast::num(n + k as f64)
            } else {
                jsast::u32_wrap(jsast::binary(BinOp::Add, off.clone(), jsast::num(k as f64)))
            };
            jsast::method_call(base.clone(), "charCodeAt", vec![idx])
        };
        let combine_i32 = |start: u64| {
            let lo16 = jsast::binary(
                BinOp::BitOr,
                read_k(start),
                jsast::binary(BinOp::Shl, read_k(start + 1), jsast::num(8)),
            );
            let lo24 = jsast::binary(
                BinOp::BitOr,
                lo16,
                jsast::binary(BinOp::Shl, read_k(start + 2), jsast::num(16)),
            );
            super::super::super::i64_pair::Int32Expr::bit_or(
                lo24,
                jsast::binary(BinOp::Shl, read_k(start + 3), jsast::num(24)),
            )
        };
        let combine_32 = |start: u64, bits: u32, signed: bool| match bits {
            16 => {
                let raw = jsast::binary(
                    BinOp::BitOr,
                    read_k(start),
                    jsast::binary(BinOp::Shl, read_k(start + 1), jsast::num(8)),
                );
                if signed {
                    jsast::binary(
                        BinOp::Shr,
                        jsast::binary(BinOp::Shl, raw, jsast::num(16)),
                        jsast::num(16),
                    )
                } else {
                    raw
                }
            }
            32 => {
                let raw = combine_i32(start);
                if signed {
                    raw.into_expr()
                } else {
                    raw.into_u32_expr()
                }
            }
            _ => unreachable!("handled by caller"),
        };
        let loaded = match copy.bits {
            16 | 32 => combine_32(0, copy.bits, copy.signed),
            64 => super::super::super::i64_pair::I64PairExpr::new(combine_i32(0), combine_i32(4))
                .into_bigint(copy.signed)
                .into_expr(),
            _ => return Ok(None),
        };
        stmts.push(jsast::assign_stmt(cell_target, loaded));
        return Ok(Some(stmts));
    }

    let other_expr = cx.expr_of(other_val)?;
    let cell_target = cx.cell_target(copy.cell)?;
    let mut stmts = Vec::new();

    if cx.plans.byte_views.raw_byte_derefs() {
        return lower_local_scalar_byte_copy_guarded(
            cx,
            copy,
            other_expr,
            cell_target,
            other_signed,
        );
    }

    // Fast `!raw_byte_derefs` path: `other_expr` is guaranteed to be a flat byte slot `{ $b, $o }`.
    let candidate = super::super::super::ptr::unwrap_offset_cond(other_expr);
    let (buf_raw, off_raw) = if let Some(slot) = super::super::unwrap_safe_slot(&candidate) {
        (slot.buf, slot.off)
    } else if matches!(candidate, Expr::Ident(_)) {
        (ptr::slot_buf(candidate.clone()), ptr::slot_off(candidate))
    } else {
        let (bp, p) = cx.temp(candidate);
        stmts.push(bp);
        (ptr::slot_buf(p.clone()), ptr::slot_off(p))
    };
    let reuse = copy.copy_count > 1;
    let buf = if !reuse || matches!(buf_raw, Expr::Ident(_)) {
        buf_raw
    } else {
        let (bb, b) = cx.temp(buf_raw);
        stmts.push(bb);
        b
    };
    let off = if !reuse || matches!(off_raw, Expr::Ident(_) | Expr::Num(_)) {
        off_raw
    } else {
        let (bo, o) = cx.temp(off_raw);
        stmts.push(bo);
        o
    };

    match copy.kind {
        crate::analysis::byte_views::LocalScalarByteCopyKind::LoadFromBytes => {
            let loaded = match copy.bits {
                16 | 32 => super::super::super::ptr::le_byte_load_32(
                    &buf,
                    &off,
                    0,
                    copy.bits,
                    copy.signed,
                    other_signed,
                    false,
                ),
                64 => super::super::super::ptr::le_byte_load_64_pair(&buf, &off, other_signed)
                    .into_bigint(copy.signed)
                    .into_expr(),
                _ => return Ok(None),
            };
            stmts.push(jsast::assign_stmt(cell_target, loaded));
        }
        crate::analysis::byte_views::LocalScalarByteCopyKind::StoreToBytes => {
            let cell_expr = cell_target.into_expr();
            let (lo_id, hi_id) = if copy.bits == 64 {
                let (bv, v) = cx.temp(cell_expr);
                stmts.push(bv);
                let (lo_e, hi_e) = super::super::super::i64_pair::BigIntExpr::from_bigint(v)
                    .unpack_to_pair()
                    .into_pair();
                let (bl, l) = cx.temp(lo_e);
                stmts.push(bl);
                let h = if copy.copy_count > 4 {
                    let (bh, h) = cx.temp(hi_e);
                    stmts.push(bh);
                    Some(h)
                } else {
                    None
                };
                (l, h)
            } else if copy.copy_count > 1 {
                let (bv, v) = cx.temp(cell_expr);
                stmts.push(bv);
                (v, None)
            } else {
                (cell_expr, None)
            };
            stmts.extend(super::super::super::ptr::le_byte_store_stmts(
                &buf,
                &off,
                &lo_id,
                hi_id.as_ref(),
                copy.copy_count,
                other_signed,
            ));
        }
    }
    Ok(Some(stmts))
}

/// Guarded `raw_byte_derefs == true` lowering for a verified `LocalScalarByteCopy`, using the
/// inline bitwise LE fast path on flat byte buffers and falling back to `__rt.read_byte` /
/// `__rt.write_byte` on byte-view Proxies or scaled pointers.
fn lower_local_scalar_byte_copy_guarded(
    cx: &mut JsCx<'_>,
    copy: crate::analysis::byte_views::LocalScalarByteCopy,
    other_expr: Expr,
    cell_target: jsast::AssignTarget,
    other_signed: bool,
) -> Res<Option<Vec<Stmt>>> {
    let mut stmts = Vec::new();
    let p = if matches!(other_expr, Expr::Ident(_)) {
        other_expr
    } else {
        let (bind_p, id_p) = cx.temp(other_expr);
        stmts.push(bind_p);
        id_p
    };
    let buf_var = cx.alloc_temp();
    let off_var = cx.alloc_temp();
    let buf_id = jsast::id(buf_var.clone());
    let off_id = jsast::id(off_var.clone());
    let guard = super::super::super::ptr::flat_byte_buf_guard(
        cx,
        &p,
        &buf_var,
        &off_var,
        copy.copy_count,
        other_signed,
    );
    let (fast_stmts, slow_stmts) = match copy.kind {
        crate::analysis::byte_views::LocalScalarByteCopyKind::LoadFromBytes => {
            let fast_val = match copy.bits {
                16 | 32 => super::super::super::ptr::le_byte_load_32(
                    &buf_id,
                    &off_id,
                    0,
                    copy.bits,
                    copy.signed,
                    true,
                    false,
                ),
                64 => super::super::super::ptr::le_byte_load_64_pair(&buf_id, &off_id, true)
                    .into_bigint(copy.signed)
                    .into_expr(),
                _ => return Ok(None),
            };
            let fast = vec![jsast::assign_stmt(cell_target.clone(), fast_val)];
            let read_k = |k: u64| {
                let pk = if k == 0 {
                    p.clone()
                } else {
                    shim_call(
                        ShimHelper::Offset,
                        vec![p.clone(), jsast::num(k as f64), jsast::num(1)],
                    )
                };
                shim_call(ShimHelper::ReadByte, vec![pk])
            };
            let combine_i32 = |base: u64| {
                let lo16 = jsast::binary(
                    BinOp::BitOr,
                    read_k(base),
                    jsast::binary(BinOp::Shl, read_k(base + 1), jsast::num(8)),
                );
                let lo24 = jsast::binary(
                    BinOp::BitOr,
                    lo16,
                    jsast::binary(BinOp::Shl, read_k(base + 2), jsast::num(16)),
                );
                super::super::super::i64_pair::Int32Expr::bit_or(
                    lo24,
                    jsast::binary(BinOp::Shl, read_k(base + 3), jsast::num(24)),
                )
            };
            let combine_32 = |base: u64, bits: u32, signed: bool| match bits {
                16 => {
                    let raw = jsast::binary(
                        BinOp::BitOr,
                        read_k(base),
                        jsast::binary(BinOp::Shl, read_k(base + 1), jsast::num(8)),
                    );
                    if signed {
                        jsast::binary(
                            BinOp::Shr,
                            jsast::binary(BinOp::Shl, raw, jsast::num(16)),
                            jsast::num(16),
                        )
                    } else {
                        raw
                    }
                }
                32 => {
                    let raw = combine_i32(base);
                    if signed {
                        raw.into_expr()
                    } else {
                        raw.into_u32_expr()
                    }
                }
                _ => unreachable!(),
            };
            let slow_val = match copy.bits {
                16 | 32 => combine_32(0, copy.bits, copy.signed),
                64 => {
                    super::super::super::i64_pair::I64PairExpr::new(combine_i32(0), combine_i32(4))
                        .into_bigint(copy.signed)
                        .into_expr()
                }
                _ => unreachable!(),
            };
            let slow = vec![jsast::assign_stmt(cell_target, slow_val)];
            (fast, slow)
        }
        crate::analysis::byte_views::LocalScalarByteCopyKind::StoreToBytes => {
            let (bind_v, v_id) = cx.temp(cell_target.into_expr());
            stmts.push(bind_v);
            let (lo_id, hi_id) = if copy.bits == 64 {
                let (lo_e, hi_e) = super::super::super::i64_pair::BigIntExpr::from_bigint(v_id)
                    .unpack_to_pair()
                    .into_pair();
                let (bl, l) = cx.temp(lo_e);
                stmts.push(bl);
                let h = if copy.copy_count > 4 {
                    let (bh, h) = cx.temp(hi_e);
                    stmts.push(bh);
                    Some(h)
                } else {
                    None
                };
                (l, h)
            } else {
                (v_id, None)
            };
            let fast = super::super::super::ptr::le_byte_store_stmts(
                &buf_id,
                &off_id,
                &lo_id,
                hi_id.as_ref(),
                copy.copy_count,
                other_signed,
            );
            let mut slow = Vec::with_capacity(copy.copy_count as usize);
            for k in 0..copy.copy_count {
                let word = if k < 4 {
                    &lo_id
                } else {
                    hi_id.as_ref().expect("hi lane required for k >= 4")
                };
                let shift = (k % 4) * 8;
                let byte_val = if shift == 0 {
                    jsast::binary(BinOp::BitAnd, word.clone(), jsast::num(255))
                } else if shift == 24 {
                    jsast::binary(BinOp::UShr, word.clone(), jsast::num(24))
                } else {
                    jsast::binary(
                        BinOp::BitAnd,
                        jsast::binary(BinOp::UShr, word.clone(), jsast::num(shift as f64)),
                        jsast::num(255),
                    )
                };
                let pk = if k == 0 {
                    p.clone()
                } else {
                    shim_call(
                        ShimHelper::Offset,
                        vec![p.clone(), jsast::num(k as f64), jsast::num(1)],
                    )
                };
                slow.push(jsast::expr_stmt(shim_call(
                    ShimHelper::WriteByte,
                    vec![pk, byte_val],
                )));
            }
            (fast, slow)
        }
    };
    stmts.push(jsast::if_else(guard, fast_stmts, slow_stmts));
    Ok(Some(stmts))
}
