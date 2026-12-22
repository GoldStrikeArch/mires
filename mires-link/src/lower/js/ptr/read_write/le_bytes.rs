//! Little-endian bitwise byte load/store lowering and flat byte/TypedArray runtime guards.

use mires_jsast::jsast::{self, AssignTarget, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr::{self, PtrProp};
use mires_object::jir::types::{IntWidth, TypeId, TypeKind, TypeTable};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::ast_util::is_zero_num;
use super::super::super::{shim_call, value, JsCx};

/// Returns `(signed, bits)` when `ty` (peeled) is a 16-, 32-, or 64-bit integer scalar eligible
/// for little-endian bitwise load/store lowering.
pub(in super::super::super) fn scalar_int_le_spec(
    table: &TypeTable,
    ty: TypeId,
) -> Option<(bool, u32)> {
    let peeled = table.peeled(ty);
    if table.is_indirect(peeled) {
        return None;
    }
    match value::kind(table, peeled) {
        Some(TypeKind::Integer {
            signed,
            width: width @ (IntWidth::W16 | IntWidth::W32 | IntWidth::W64),
        }) => Some((*signed, width.bits())),
        _ => None,
    }
}

/// `off + k`, constant-folding numeric literals and eliding `+ 0`.
pub(in super::super::super) fn offset_plus(off: &Expr, k: u64) -> Expr {
    if k == 0 {
        return off.clone();
    }
    if let Expr::Num(n) = off {
        return jsast::num(*n + k as f64);
    }
    jsast::binary(BinOp::Add, off.clone(), jsast::num(k as f64))
}

/// Inline little-endian bitwise load of a 16-bit or 32-bit integer from `buf[off + base_k ..]`.
pub(in super::super::super) fn le_byte_load_32(
    buf: &Expr,
    off: &Expr,
    base_k: u64,
    bits: u32,
    signed: bool,
    mask_bytes: bool,
    int32_only: bool,
) -> Expr {
    let byte_at = |k: u64, mask: bool| {
        let idx = jsast::index(buf.clone(), offset_plus(off, base_k + k));
        if mask {
            jsast::binary(BinOp::BitAnd, idx, jsast::num(255))
        } else {
            idx
        }
    };
    match bits {
        16 => {
            let b0 = byte_at(0, mask_bytes);
            let b1 = byte_at(1, mask_bytes && !signed);
            let raw = jsast::binary(
                BinOp::BitOr,
                b0,
                jsast::binary(BinOp::Shl, b1, jsast::num(8)),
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
            let raw = le_byte_load_i32(buf, off, base_k, mask_bytes);
            if signed || int32_only {
                raw.into_expr()
            } else {
                raw.into_u32_expr()
            }
        }
        _ => unreachable!("le_byte_load_32 only accepts 16 or 32 bits, got {bits}"),
    }
}

fn le_byte_load_i32(
    buf: &Expr,
    off: &Expr,
    base_k: u64,
    mask_bytes: bool,
) -> super::super::super::i64_pair::Int32Expr {
    let byte_at = |k: u64, mask: bool| {
        let idx = jsast::index(buf.clone(), offset_plus(off, base_k + k));
        if mask {
            jsast::binary(BinOp::BitAnd, idx, jsast::num(255))
        } else {
            idx
        }
    };
    let b0 = byte_at(0, mask_bytes);
    let b1 = byte_at(1, mask_bytes);
    let b2 = byte_at(2, mask_bytes);
    let b3 = byte_at(3, false);
    let lo16 = jsast::binary(
        BinOp::BitOr,
        b0,
        jsast::binary(BinOp::Shl, b1, jsast::num(8)),
    );
    let lo24 = jsast::binary(
        BinOp::BitOr,
        lo16,
        jsast::binary(BinOp::Shl, b2, jsast::num(16)),
    );
    super::super::super::i64_pair::Int32Expr::bit_or(
        lo24,
        jsast::binary(BinOp::Shl, b3, jsast::num(24)),
    )
}

/// Inline little-endian bitwise load of a 64-bit integer as signed-`Int32` `(lo, hi)` pair.
pub(in super::super::super) fn le_byte_load_64_pair(
    buf: &Expr,
    off: &Expr,
    mask_bytes: bool,
) -> super::super::super::i64_pair::I64PairExpr {
    super::super::super::i64_pair::I64PairExpr::new(
        le_byte_load_i32(buf, off, 0, mask_bytes),
        le_byte_load_i32(buf, off, 4, mask_bytes),
    )
}

/// Inline little-endian bitwise store of `copy_count` (`1..=8`) low bytes from `(lo, hi)` into
/// `buf[off .. off + copy_count]`.
pub(in super::super::super) fn le_byte_store_stmts(
    buf: &Expr,
    off: &Expr,
    lo: &Expr,
    hi: Option<&Expr>,
    copy_count: u64,
    dst_signed_byte: bool,
) -> Vec<Stmt> {
    let mut stmts = Vec::with_capacity(copy_count as usize);
    for k in 0..copy_count {
        let word = if k < 4 {
            lo
        } else {
            hi.expect("hi lane required for copy_count > 4")
        };
        let shift = (k % 4) * 8;
        let val = if dst_signed_byte {
            if shift == 24 {
                jsast::binary(BinOp::Shr, word.clone(), jsast::num(24))
            } else {
                jsast::binary(
                    BinOp::Shr,
                    jsast::binary(BinOp::Shl, word.clone(), jsast::num((24 - shift) as f64)),
                    jsast::num(24),
                )
            }
        } else if shift == 0 {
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
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::index(buf.clone(), offset_plus(off, k)),
            val,
        ));
    }
    stmts
}

/// `ArrayBuffer.isView(buf) && buf.constructor === <ctor>` (immune to Proxies, null, primitives,
/// and forged plain objects with a `.constructor` property).
pub(in super::super) fn is_typed_array_of(buf: &Expr, ctor: &str) -> Expr {
    jsast::binary(
        BinOp::And,
        jsast::call(
            jsast::member(jsast::id("ArrayBuffer"), "isView"),
            vec![buf.clone()],
        ),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(buf.clone(), "constructor"),
            jsast::id(ctor),
        ),
    )
}

pub(super) fn pod_flat_window_ta_guard(
    p: &Expr,
    buf: &Expr,
    off: &Expr,
    end: &Expr,
    ta_ctor: &str,
    write_val: Option<&Expr>,
) -> Expr {
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let mut guard = and(
        jsast::binary(BinOp::StrictNe, p.clone(), jsast::null()),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, p.clone()),
            jsast::string("object"),
        ),
    );
    guard = and(
        guard,
        jsast::binary(
            BinOp::StrictNe,
            ptr::slot_window(p.clone()),
            jsast::undefined(),
        ),
    );
    if write_val.is_some() {
        guard = and(
            guard,
            jsast::binary(BinOp::StrictNe, ptr::slot_window(p.clone()), jsast::num(0)),
        );
    }
    guard = and(guard, is_typed_array_of(buf, ta_ctor));
    guard = and(
        guard,
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, off.clone()),
            jsast::string("number"),
        ),
    );
    guard = and(guard, jsast::binary(BinOp::Ge, off.clone(), jsast::num(0)));
    guard = and(
        guard,
        jsast::binary(BinOp::Le, end.clone(), jsast::member(buf.clone(), "length")),
    );
    if let Some(v) = write_val {
        guard = and(
            guard,
            jsast::binary(BinOp::StrictNe, v.clone(), jsast::undefined()),
        );
    }
    guard
}

/// Parameters describing one flat byte-buffer runtime guard check.
pub(super) struct FlatBufGuardSpec<'a> {
    pub(super) ptr_id: &'a Expr,
    pub(super) buf_var: &'a str,
    pub(super) off_var: &'a str,
    pub(super) width: u64,
    pub(super) byte_delta: Option<&'a Expr>,
    pub(super) may_raw_alloc: bool,
}

/// Short-circuiting runtime guard proving `ptr_id` names a flat, non-Proxy, non-freed,
/// non-retyped, non-fresh byte buffer (`Uint8Array`, `Int8Array` when `allow_i8`, or plain JS
/// `Array`) with `width` in-bounds bytes starting at `off_id`. Binds `buf_id = ptr_id.$b` and
/// `off_id = ptr_id.$o` inside the `&&` chain so the fast path reuses them with zero extra reads.
pub(in super::super::super) fn flat_byte_buf_guard(
    cx: &mut JsCx<'_>,
    ptr_id: &Expr,
    buf_var: &str,
    off_var: &str,
    width: u64,
    allow_i8: bool,
) -> Expr {
    let may_raw_alloc = cx.ptr_may_be_raw_alloc_of_expr(ptr_id);
    flat_byte_buf_guard_at(
        cx,
        &FlatBufGuardSpec {
            ptr_id,
            buf_var,
            off_var,
            width,
            byte_delta: None,
            may_raw_alloc,
        },
        allow_i8,
    )
}

pub(super) fn flat_byte_buf_guard_at(
    cx: &mut JsCx<'_>,
    spec: &FlatBufGuardSpec<'_>,
    allow_i8: bool,
) -> Expr {
    let FlatBufGuardSpec {
        ptr_id,
        buf_var,
        off_var,
        width,
        byte_delta,
        may_raw_alloc,
    } = *spec;
    let buf_id = jsast::id(buf_var);
    let off_id = jsast::id(off_var);
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let is_obj = and(
        jsast::binary(BinOp::StrictNe, ptr_id.clone(), jsast::null()),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, ptr_id.clone()),
            jsast::string("object"),
        ),
    );
    let no_tags = and(
        and(
            jsast::binary(
                BinOp::StrictEq,
                ptr::slot_scale(ptr_id.clone()),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::FieldOwned),
                jsast::undefined(),
            ),
        ),
        and(
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::PrefixView),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::Provenance),
                jsast::undefined(),
            ),
        ),
    );
    let rt_prop = |name: &str| jsast::member(jsast::id("__rt"), name);
    let is_u8_ta = is_typed_array_of(&buf_id, "Uint8Array");
    let is_plain_arr = and(
        jsast::call(
            jsast::member(jsast::id("Array"), "isArray"),
            vec![buf_id.clone()],
        ),
        jsast::binary(
            BinOp::StrictEq,
            jsast::index(buf_id.clone(), rt_prop("_view_sym")),
            jsast::undefined(),
        ),
    );
    let buf_kind = if allow_i8 {
        let is_byte_ta = and(
            jsast::call(
                jsast::member(jsast::id("ArrayBuffer"), "isView"),
                vec![buf_id.clone()],
            ),
            jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(buf_id.clone(), "constructor"),
                    jsast::id("Uint8Array"),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(buf_id.clone(), "constructor"),
                    jsast::id("Int8Array"),
                ),
            ),
        );
        jsast::binary(BinOp::Or, is_byte_ta, is_plain_arr)
    } else {
        jsast::binary(BinOp::Or, is_u8_ta, is_plain_arr)
    };
    let bind_and_check_buf = jsast::seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident(buf_var),
            ptr::slot_buf(ptr_id.clone()),
        ),
        buf_kind,
    ]);
    let off_bounds = flat_off_bounds_check(off_var, &off_id, &buf_id, width, byte_delta);
    let bind_and_check_off = jsast::seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident(off_var),
            ptr::slot_off(ptr_id.clone()),
        ),
        off_bounds,
    ]);
    let mut guard = and(
        and(and(is_obj, no_tags), bind_and_check_buf),
        bind_and_check_off,
    );
    if may_raw_alloc {
        let not_freed_or_retyped = and(
            jsast::binary(
                BinOp::StrictNe,
                jsast::index(buf_id.clone(), rt_prop("_freed")),
                Expr::Bool(true),
            ),
            jsast::binary(
                BinOp::StrictNe,
                jsast::index(buf_id.clone(), rt_prop("_retyped")),
                Expr::Bool(true),
            ),
        );
        let blk_var = cx.alloc_temp();
        let blk_id = jsast::id(blk_var.clone());
        let blk_ok = jsast::seq(vec![
            jsast::assign(
                jsast::AssignTarget::ident(blk_var),
                shim_call(ShimHelper::BlkGet, vec![buf_id]),
            ),
            jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::StrictEq, blk_id.clone(), jsast::undefined()),
                and(
                    and(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(blk_id.clone(), "es"),
                            jsast::num(1),
                        ),
                        jsast::unary(UnOp::Not, jsast::member(blk_id.clone(), "fresh")),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(blk_id, "regions"),
                        jsast::undefined(),
                    ),
                ),
            ),
        ]);
        guard = and(and(guard, not_freed_or_retyped), blk_ok);
    }
    guard
}

fn flat_off_bounds_check(
    off_var: &str,
    off_id: &Expr,
    buf_id: &Expr,
    width: u64,
    byte_delta: Option<&Expr>,
) -> Expr {
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let base_nonneg = and(
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, off_id.clone()),
            jsast::string("number"),
        ),
        jsast::binary(BinOp::Ge, off_id.clone(), jsast::num(0)),
    );
    let checked_base = match byte_delta {
        Some(delta) if !is_zero_num(delta) => and(
            base_nonneg,
            jsast::binary(
                BinOp::Ge,
                jsast::assign(
                    AssignTarget::ident(off_var),
                    jsast::binary(BinOp::Add, off_id.clone(), delta.clone()),
                ),
                jsast::num(0),
            ),
        ),
        _ => base_nonneg,
    };
    and(
        checked_base,
        jsast::binary(
            BinOp::Le,
            offset_plus(off_id, width),
            jsast::member(buf_id.clone(), "length"),
        ),
    )
}

/// Narrower variant of [`flat_byte_buf_guard_at`] accepting `Uint8Array` (unsigned 0..255) and,
/// when raw allocations may reach `ptr_id`, non-fresh unsigned 1-byte raw heap `Array`s
/// (`es === 1 && !fresh && sk !== "i8" && regions === undefined`) so raw byte-slab scalar writes
/// inline directly without allocating `_scalar_view` Proxies.
pub(super) fn flat_u8_ta_guard_at(cx: &mut JsCx<'_>, spec: &FlatBufGuardSpec<'_>) -> Expr {
    let FlatBufGuardSpec {
        ptr_id,
        buf_var,
        off_var,
        width,
        byte_delta,
        may_raw_alloc,
    } = *spec;
    let buf_id = jsast::id(buf_var);
    let off_id = jsast::id(off_var);
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let rt_prop = |name: &str| jsast::member(jsast::id("__rt"), name);
    let is_obj = and(
        jsast::binary(BinOp::StrictNe, ptr_id.clone(), jsast::null()),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, ptr_id.clone()),
            jsast::string("object"),
        ),
    );
    let no_tags = and(
        and(
            jsast::binary(
                BinOp::StrictEq,
                ptr::slot_scale(ptr_id.clone()),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::FieldOwned),
                jsast::undefined(),
            ),
        ),
        and(
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::PrefixView),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::Provenance),
                jsast::undefined(),
            ),
        ),
    );
    let is_u8_ta = is_typed_array_of(&buf_id, "Uint8Array");
    let buf_kind = if may_raw_alloc {
        let is_plain_arr = and(
            jsast::call(
                jsast::member(jsast::id("Array"), "isArray"),
                vec![buf_id.clone()],
            ),
            jsast::binary(
                BinOp::StrictEq,
                jsast::index(buf_id.clone(), rt_prop("_view_sym")),
                jsast::undefined(),
            ),
        );
        jsast::binary(BinOp::Or, is_u8_ta.clone(), is_plain_arr)
    } else {
        is_u8_ta.clone()
    };
    let bind_and_check_buf = jsast::seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident(buf_var),
            ptr::slot_buf(ptr_id.clone()),
        ),
        buf_kind,
    ]);
    let off_bounds = flat_off_bounds_check(off_var, &off_id, &buf_id, width, byte_delta);
    let bind_and_check_off = jsast::seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident(off_var),
            ptr::slot_off(ptr_id.clone()),
        ),
        off_bounds,
    ]);
    let mut guard = and(
        and(and(is_obj, no_tags), bind_and_check_buf),
        bind_and_check_off,
    );
    if may_raw_alloc {
        let not_freed_or_retyped = and(
            jsast::binary(
                BinOp::StrictNe,
                jsast::index(buf_id.clone(), rt_prop("_freed")),
                Expr::Bool(true),
            ),
            jsast::binary(
                BinOp::StrictNe,
                jsast::index(buf_id.clone(), rt_prop("_retyped")),
                Expr::Bool(true),
            ),
        );
        let blk_var = cx.alloc_temp();
        let blk_id = jsast::id(blk_var.clone());
        let blk_ok = jsast::seq(vec![
            jsast::assign(
                jsast::AssignTarget::ident(blk_var),
                shim_call(ShimHelper::BlkGet, vec![buf_id]),
            ),
            jsast::cond(
                jsast::binary(BinOp::StrictEq, blk_id.clone(), jsast::undefined()),
                is_u8_ta,
                and(
                    and(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(blk_id.clone(), "es"),
                            jsast::num(1),
                        ),
                        jsast::unary(UnOp::Not, jsast::member(blk_id.clone(), "fresh")),
                    ),
                    and(
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::member(blk_id.clone(), "sk"),
                            jsast::string("i8"),
                        ),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(blk_id, "regions"),
                            jsast::undefined(),
                        ),
                    ),
                ),
            ),
        ]);
        guard = and(and(guard, not_freed_or_retyped), blk_ok);
    }
    guard
}
