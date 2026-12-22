//! JS AST simplification for `__rt.addr(ptr, align)` zero/constant comparisons and alignment masks.

use mires_jsast::jsast::{self, BinOp, Expr, UnOp};
use mires_jsast::ptr::{self, PtrProp};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::ast_util::{is_one_num, is_zero_num};
use super::super::super::{match_shim_member, shim_call, value};
use super::super::duplicable;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AddrWrap {
    Bare,
    U32,
    I32,
}

fn unwrap_addr_ptr_wrapped(expr: &Expr) -> Option<(Expr, Expr, AddrWrap)> {
    let (inner, wrap) = match expr {
        Expr::Binary(BinOp::UShr, lhs, rhs) if is_zero_num(rhs) => (lhs.as_ref(), AddrWrap::U32),
        Expr::Binary(BinOp::BitOr, lhs, rhs) if is_zero_num(rhs) => (lhs.as_ref(), AddrWrap::I32),
        other => (other, AddrWrap::Bare),
    };
    let Expr::Call(callee, args) = inner else {
        return None;
    };
    if let [jsast::ArgOrElem::Value(ptr), jsast::ArgOrElem::Value(align)]
    | [jsast::ArgOrElem::Value(ptr), jsast::ArgOrElem::Value(align), jsast::ArgOrElem::Value(_)] =
        args.as_slice()
    {
        if match_shim_member(callee) == Some(ShimHelper::Addr) && jsast::is_droppable(align) {
            return Some((ptr.clone(), align.clone(), wrap));
        }
    }
    None
}

fn exact_u32_lit(expr: &Expr) -> Option<u32> {
    match expr {
        Expr::Num(n)
            if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= f64::from(u32::MAX) =>
        {
            Some(*n as u32)
        }
        _ => None,
    }
}

fn exact_i32_lit(expr: &Expr) -> Option<i32> {
    match expr {
        Expr::Num(n)
            if n.is_finite()
                && n.fract() == 0.0
                && *n >= f64::from(i32::MIN)
                && *n <= f64::from(i32::MAX) =>
        {
            Some(*n as i32)
        }
        Expr::Unary(UnOp::Neg, inner) => {
            if let Expr::Num(n) = inner.as_ref() {
                let neg = -*n;
                if neg.is_finite()
                    && neg.fract() == 0.0
                    && neg >= f64::from(i32::MIN)
                    && neg <= f64::from(i32::MAX)
                {
                    return Some(neg as i32);
                }
            }
            None
        }
        _ => None,
    }
}

fn unwrap_addr_ptr_for_mask(expr: &Expr, mask: u32) -> Option<(Expr, Expr)> {
    let mut cur = expr;
    loop {
        match cur {
            Expr::Binary(BinOp::UShr | BinOp::BitOr, lhs, rhs) if is_zero_num(rhs) => {
                cur = lhs.as_ref();
            }
            Expr::Binary(BinOp::BitAnd, lhs, rhs) => {
                if let Some(m) = exact_u32_lit(rhs) {
                    if (m & mask) == mask {
                        cur = lhs.as_ref();
                        continue;
                    }
                }
                if let Some(m) = exact_u32_lit(lhs) {
                    if (m & mask) == mask {
                        cur = rhs.as_ref();
                        continue;
                    }
                }
                break;
            }
            _ => break,
        }
    }
    let Expr::Call(callee, args) = cur else {
        return None;
    };
    if let [jsast::ArgOrElem::Value(ptr), jsast::ArgOrElem::Value(align)]
    | [jsast::ArgOrElem::Value(ptr), jsast::ArgOrElem::Value(align), jsast::ArgOrElem::Value(_)] =
        args.as_slice()
    {
        if match_shim_member(callee) == Some(ShimHelper::Addr) && jsast::is_droppable(align) {
            return Some((ptr.clone(), align.clone()));
        }
    }
    None
}

/// Threshold above which a live bare object or offset-0 slot cannot reach when `_addrNext < 2^31`
/// (matching `02_addrs.js::ptr_is_null`). Sentinels like `usize::MAX` (`Weak::is_dangling`) can
/// skip `ptr_align_mask`/`addr` whenever `_addrNext < 2^31` and the pointer is a bare object or
/// offset-0 array/TypedArray slot, falling back to exact checks if `_addrNext` ever reaches `2^31`.
pub(super) const UNMINTABLE_HIGH_ADDR: u32 = 0xFFFF_0001;
const HIGH_ADDR_NEXT_GUARD: f64 = 2_147_483_648.0;

/// Rejects bare non-view objects and offset-0 non-view object slots (`{ $b: obj|arr|ta, $o: 0 }`)
/// in O(1) without `Array.isArray`/`ArrayBuffer.isView` calls, while forcing any pointer carrying
/// provenance (`$pr`), a runtime view tag (`__rt._view_sym` — including `new Proxy([], ...)` views
/// where `Array.isArray` is true!), a non-zero offset, `$bo`, or a non-object `$b` onto the exact
/// slow path.
fn may_hold_unmintable_high_addr(ptr: &Expr) -> Expr {
    let view_sym = || jsast::member(jsast::id("__rt"), "_view_sym");
    let non_zero_off = jsast::binary(BinOp::StrictNe, ptr::slot_off(ptr.clone()), jsast::num(0.0));
    let has_byte_off = jsast::binary(
        BinOp::StrictNe,
        ptr::prop(ptr.clone(), PtrProp::ByteOff),
        jsast::undefined(),
    );
    let buf_non_obj_or_view = jsast::binary(
        BinOp::Or,
        jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::StrictEq, ptr::slot_buf(ptr.clone()), jsast::null()),
            jsast::binary(
                BinOp::StrictNe,
                jsast::unary(UnOp::TypeOf, ptr::slot_buf(ptr.clone())),
                jsast::string("object"),
            ),
        ),
        jsast::binary(
            BinOp::StrictNe,
            jsast::index(ptr::slot_buf(ptr.clone()), view_sym()),
            jsast::undefined(),
        ),
    );
    let slot_slow = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::StrictNe,
            ptr::slot_buf(ptr.clone()),
            jsast::undefined(),
        ),
        jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::Or, non_zero_off, has_byte_off),
            buf_non_obj_or_view,
        ),
    );
    jsast::binary(
        BinOp::Or,
        jsast::binary(
            BinOp::Or,
            jsast::binary(
                BinOp::StrictNe,
                ptr::prop(ptr.clone(), PtrProp::Provenance),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictNe,
                jsast::index(ptr.clone(), view_sym()),
                jsast::undefined(),
            ),
        ),
        slot_slow,
    )
}

fn may_hold_small_dangling_addr(ptr: &Expr) -> Expr {
    jsast::binary(
        BinOp::Or,
        jsast::binary(
            BinOp::Or,
            jsast::binary(
                BinOp::StrictNe,
                ptr::prop(ptr.clone(), PtrProp::Provenance),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictNe,
                ptr::slot_buf(ptr.clone()),
                jsast::undefined(),
            ),
        ),
        jsast::call(
            jsast::member(jsast::id("Array"), "isArray"),
            vec![ptr.clone()],
        ),
    )
}

/// Matches a strict comparison between `__rt.addr(ptr, align)` (optionally `>>> 0` or `| 0`) and:
/// - `0`: returns `__rt.ptr_is_null(ptr)` (or `__rt.ptr_is_null(ptr, align)` when `align != 1`);
/// - an unmintable high sentinel `C >= 0xFFFF_0001` (including `4294967295` / `usize::MAX` in
///   `Weak::is_dangling` and `-1` for `| 0`): short-circuits live bare JS objects and offset-0
///   array/TypedArray slots without calling `__rt.ptr_align_mask` or `__rt.addr`;
/// - any other non-16-aligned constant `C` (`(C & 15) != 0`, including `1, 2, 4, 8`): guards
///   `__rt.addr` with `typeof ptr === "number"` and `__rt.ptr_align_mask(ptr, align, 15) === (C & 15)`
///   (and short-circuits bare non-array objects for `C < 4096`) so live aligned pointers never
///   trigger `_addr_mint` or `FinalizationRegistry.register`;
/// - any 16-aligned dangling constant `16 <= C < 4096`: handles bare integers directly and
///   short-circuits bare non-array objects and non-empty TypedArray offset-0 slots without touching
///   private `__rt._*` state or minting a synthetic address.
pub fn simplify_addr_zero_eq(lhs: &Expr, rhs: &Expr) -> Option<Expr> {
    let ((ptr, align, wrap), const_expr) = if let Some(info) = unwrap_addr_ptr_wrapped(lhs) {
        (info, rhs)
    } else {
        (unwrap_addr_ptr_wrapped(rhs)?, lhs)
    };

    if is_zero_num(const_expr) {
        let args = if is_one_num(&align) {
            vec![ptr]
        } else {
            vec![ptr, align]
        };
        return Some(shim_call(ShimHelper::PtrIsNull, args));
    }

    // Non-zero constant fast paths evaluate `ptr` in multiple positions, so require a cheap
    // side-effect-free expression.
    if !duplicable(&ptr, &[]) {
        return None;
    }

    let c_u32 = match wrap {
        AddrWrap::U32 | AddrWrap::Bare => exact_u32_lit(const_expr)?,
        AddrWrap::I32 => exact_i32_lit(const_expr)? as u32,
    };
    if c_u32 == 0 {
        return None;
    }

    let num_val = match wrap {
        AddrWrap::Bare => ptr.clone(),
        AddrWrap::U32 => jsast::u32_wrap(ptr.clone()),
        AddrWrap::I32 => jsast::binary(BinOp::BitOr, ptr.clone(), jsast::num(0.0)),
    };
    let num_cmp = jsast::binary(BinOp::StrictEq, num_val, const_expr.clone());

    let addr_call = shim_call(ShimHelper::Addr, vec![ptr.clone(), align.clone()]);
    let addr_val = match wrap {
        AddrWrap::Bare => addr_call,
        AddrWrap::U32 => jsast::u32_wrap(addr_call),
        AddrWrap::I32 => jsast::binary(BinOp::BitOr, addr_call, jsast::num(0.0)),
    };
    let addr_cmp = jsast::binary(BinOp::StrictEq, addr_val, const_expr.clone());

    let is_num = jsast::binary(
        BinOp::StrictEq,
        jsast::unary(UnOp::TypeOf, ptr.clone()),
        jsast::string("number"),
    );
    let non_nullish = jsast::binary(
        BinOp::And,
        jsast::binary(BinOp::StrictNe, ptr.clone(), jsast::null()),
        jsast::binary(BinOp::StrictNe, ptr.clone(), jsast::undefined()),
    );

    let low = c_u32 & 15;
    if c_u32 >= UNMINTABLE_HIGH_ADDR {
        let high_minted = jsast::binary(
            BinOp::Ge,
            jsast::member(jsast::id("__rt"), ShimHelper::AddrNext.name()),
            jsast::num(HIGH_ADDR_NEXT_GUARD),
        );
        let may_match = jsast::binary(BinOp::Or, high_minted, may_hold_unmintable_high_addr(&ptr));
        let mut guard = jsast::binary(BinOp::And, non_nullish, may_match);
        if low != 0 {
            let mask_match = jsast::binary(
                BinOp::StrictEq,
                shim_call(ShimHelper::PtrAlignMask, vec![ptr, align, jsast::num(15.0)]),
                jsast::num(f64::from(low)),
            );
            guard = jsast::binary(BinOp::And, guard, mask_match);
        }
        let obj_branch = jsast::binary(BinOp::And, guard, addr_cmp);
        return Some(jsast::cond(is_num, num_cmp, obj_branch));
    }

    if low != 0 {
        // Every synthetic base minted by `_addr_mint` is a multiple of at least 16, and
        // `_zst_addr` (`2^29`) is also a multiple of 16, so `ptr_align_mask(ptr, align, 15)`
        // filters out all offset-0 / 16-aligned live pointers without minting.
        let mut guard = non_nullish;
        if c_u32 < 4096 {
            guard = jsast::binary(BinOp::And, guard, may_hold_small_dangling_addr(&ptr));
        }
        let mask_match = jsast::binary(
            BinOp::StrictEq,
            shim_call(ShimHelper::PtrAlignMask, vec![ptr, align, jsast::num(15.0)]),
            jsast::num(f64::from(low)),
        );
        let obj_branch = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::And, guard, mask_match),
            addr_cmp,
        );
        return Some(jsast::cond(is_num, num_cmp, obj_branch));
    }

    if c_u32 < 4096 {
        // 16-aligned dangling constant `16 <= C < 4096`: a live bare non-array object or a live
        // non-empty TypedArray slot at offset 0 with no `$pr`/`$f` cannot be `_dangling(C)` (which
        // uses frozen empty `[]`), `_boxed`, or `_field_view_of`, and its synthetic base is always
        // in `[4096, 0xFFFF_0000 - span]`.
        let is_live_typed_array_slot0 = [
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, ptr.clone()),
                jsast::string("object"),
            ),
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr.clone(), PtrProp::Provenance),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr.clone(), PtrProp::FieldOwned),
                jsast::undefined(),
            ),
            jsast::binary(BinOp::StrictEq, ptr::slot_off(ptr.clone()), jsast::num(0.0)),
            jsast::call(
                jsast::member(jsast::id("ArrayBuffer"), "isView"),
                vec![ptr::slot_buf(ptr.clone())],
            ),
            jsast::binary(
                BinOp::Gt,
                jsast::member(ptr::slot_buf(ptr.clone()), "byteLength"),
                jsast::num(0.0),
            ),
        ]
        .into_iter()
        .reduce(|acc, item| jsast::binary(BinOp::And, acc, item))
        .expect("non-empty predicate list");

        let guard = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::And, non_nullish, may_hold_small_dangling_addr(&ptr)),
            jsast::not(is_live_typed_array_slot0),
        );
        let obj_branch = jsast::binary(BinOp::And, guard, addr_cmp);
        return Some(jsast::cond(is_num, num_cmp, obj_branch));
    }

    None
}

/// Matches `__rt.addr(ptr, size)` (optionally wrapped in `>>> 0`, `| 0`, or a wider bitmask)
/// masked by a power-of-two alignment mask `mask` in `{1, 3, 7, 15}` (via `& mask` or unsigned
/// `% (mask + 1)`), returning `__rt.ptr_align_mask(ptr, size, mask)` so callers avoid `_addr_mint`.
///
/// Sound because every synthetic base minted by `_addr_mint` is a multiple of at least 16
/// (`k >= 4`), and `_zst_addr` (`2^29`) is also a multiple of 16.
pub fn simplify_addr_align_mask(addr_expr: &Expr, mask: u32) -> Option<Expr> {
    if !matches!(mask, 1 | 3 | 7 | 15) {
        return None;
    }
    let (ptr, size) = unwrap_addr_ptr_for_mask(addr_expr, mask)?;
    Some(shim_call(
        ShimHelper::PtrAlignMask,
        vec![ptr, size, jsast::num(f64::from(mask))],
    ))
}

/// Guards a dynamic 32-bit `BitAnd` of `__rt.addr(ptr, size)` against a non-constant mask so
/// alignments `<= 16` (e.g. debug `core::ptr::const_ptr::is_aligned_to`) resolve via
/// `__rt.ptr_align_mask` without minting synthetic addresses or retaining `WeakRef`s during a
/// synchronous turn.
pub fn simplify_addr_dynamic_align_mask(
    addr_expr: &Expr,
    mask_expr: &Expr,
    signed: bool,
    alloc_temp: &mut impl FnMut() -> String,
) -> Option<Expr> {
    let (ptr, size, _) = unwrap_addr_ptr_wrapped(addr_expr)?;
    if !duplicable(&ptr, &[])
        || !jsast::is_droppable(&size)
        || super::super::super::ast_util::expr_has_side_effect(mask_expr)
    {
        return None;
    }
    let tmp = alloc_temp();
    let mask_u32 = jsast::binary(
        BinOp::UShr,
        value::strip_32bit_wrap(mask_expr.clone()),
        jsast::num(0.0),
    );
    let assign = jsast::assign(jsast::AssignTarget::ident(tmp.clone()), mask_u32);
    let m = jsast::id(tmp);
    let fast = jsast::cond(
        jsast::binary(BinOp::StrictEq, m.clone(), jsast::num(0.0)),
        jsast::num(0.0),
        shim_call(
            ShimHelper::PtrAlignMask,
            vec![ptr.clone(), size.clone(), m.clone()],
        ),
    );
    let raw_and = jsast::binary(
        BinOp::BitAnd,
        shim_call(ShimHelper::Addr, vec![ptr, size]),
        m.clone(),
    );
    let slow = if signed {
        jsast::binary(BinOp::BitOr, raw_and, jsast::num(0.0))
    } else {
        jsast::binary(BinOp::UShr, raw_and, jsast::num(0.0))
    };
    let body = jsast::cond(jsast::binary(BinOp::Le, m, jsast::num(15.0)), fast, slow);
    Some(jsast::seq(vec![assign, body]))
}
