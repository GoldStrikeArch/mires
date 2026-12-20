//! Typed SSA `PtrToInt` analysis and address-diff / alignment-mask / zero-equality lowering.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_jir_ssa::repr::{Dominators, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, UnOp};
use mires_jsast::ptr::{self, PtrProp};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree, DropGlue, UnaryOp};
use mires_object::jir::types::{IntRepr, TypeId, TypeKind, TypeTable};
use mires_runtime::rt_helper::ShimHelper;

use super::super::ast_util::{is_one_num, is_zero_num};
use super::super::value::{self, size_of};
use super::super::{match_shim_member, shim_call, JsCx};
use super::duplicable;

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
const UNMINTABLE_HIGH_ADDR: u32 = 0xFFFF_0001;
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
        || super::super::ast_util::expr_has_side_effect(mask_expr)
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

/// Canonical byte stride passed as the 2nd argument to `__rt.addr(ptr, stride)` /
/// `__rt.ptr_align_mask` / `__rt.ptr_is_null` / `__rt.addr_diff` for `pointee`.
pub(in super::super) fn ptr_addr_stride(table: &TypeTable, pointee: TypeId) -> u64 {
    let elem = match value::kind(table, table.peeled(pointee)) {
        Some(TypeKind::Slice(el)) => *el,
        _ => pointee,
    };
    size_of(table, elem)
        .filter(|&s| s > 0)
        .or_else(|| value::align_of(table, elem))
        .unwrap_or(1)
        .max(1)
}

fn ptr_addr_align(table: &TypeTable, pointee: TypeId) -> u64 {
    let elem = match value::kind(table, table.peeled(pointee)) {
        Some(TypeKind::Slice(el)) => *el,
        _ => pointee,
    };
    value::align_of(table, elem).unwrap_or(1).max(1)
}

/// Source pointer, byte stride, and alignment of a 32-bit `PtrToInt` SSA op
/// (`PointerExposeProvenance` or thin raw-pointer / non-boxing-ref `Transmute` to a 32-bit
/// `Number` integer).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) struct PtrToIntSource {
    pub ptr: ValueId,
    pub stride: u64,
    pub align: u64,
}

/// How an SSA `PtrToInt` root op is lowered instead of eager `__rt.addr(ptr, stride)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum PtrToIntRootPlan {
    /// Emit `__rt.ptr_align_mask(ptr, stride, mask)` in place at the `PtrToInt` site (`mask` in
    /// `{1, 3, 7, 15}`).
    AlignMask {
        source: PtrToIntSource,
        mask: u32,
        /// For inline `Intrinsic` transmutes with a downstream effect before the use site.
        eager_temp: bool,
    },
    /// Emit `typeof p === "number" ? (p >>> 0 | p | 0) : 0` in place at the `PtrToInt` site when
    /// `stride >= 2`, `stride % 2 == 0`, `align >= 2`, `align % 2 == 0`, `!raw_byte_derefs`, and
    /// every non-parity use is strictly dominated by the private odd-parity (`(v & 1) === 1`) arm.
    OddTagOnly {
        source: PtrToIntSource,
        signed: bool,
        /// For inline `Intrinsic` transmutes with a downstream effect before the use site.
        eager_temp: bool,
    },
    /// Skip emitting the `PtrToInt` op (and its pure aliases); every consumer lowers directly from
    /// `source` via `__rt.addr_diff` or `simplify_addr_zero_eq`.
    Deferred(PtrToIntSource),
}

/// Direct `__rt.addr_diff(lhs, rhs[, stride])` lowering for a 32-bit `Sub` / `wrapping_sub` /
/// `unchecked_sub` op whose operands both originate from same-stride `PtrToInt` roots.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) struct AddrDiffLowering {
    pub lhs_ptr: ValueId,
    pub rhs_ptr: ValueId,
    pub stride: u64,
    pub signed: bool,
    pub eager_temp: bool,
}

/// Direct `simplify_addr_zero_eq` lowering for a 32-bit `Eq` / `Ne` comparison of a deferred
/// `PtrToInt` value against `0`, a non-16-aligned constant, or a 16-aligned constant `< 4096`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) struct AddrZeroEqLowering {
    pub ptr: ValueId,
    pub stride: u64,
    pub cmp_signed: bool,
    pub const_u32: u32,
    pub negated: bool,
    pub eager_temp: bool,
}

/// Precomputed per-function typed SSA `PtrToInt` lowering plan.
#[derive(Default)]
pub(in super::super) struct PtrToIntAnalysis {
    pub roots: BTreeMap<ValueId, PtrToIntRootPlan>,
    pub skipped_aliases: BTreeSet<ValueId>,
    pub addr_diffs: BTreeMap<ValueId, AddrDiffLowering>,
    pub addr_zero_eqs: BTreeMap<ValueId, AddrZeroEqLowering>,
    pub switch_zero_eqs: BTreeMap<ValueId, (PtrToIntSource, bool)>,
    pub align_masked_values: BTreeMap<ValueId, u32>,
    /// Branch-guarded tagged-pointer `PtrToInt` roots/aliases deferred past a `Switch` on
    /// `(v & mask) ==/!= C` (`mask in {1, 3, 7, 15}`): `mask` lowers to `__rt.ptr_align_mask` via
    /// `rvalue::binary` and non-mask uses inside the single dominated arm emit `__rt.addr`.
    pub sunk_addrs: BTreeMap<ValueId, (PtrToIntSource, bool)>,
}

impl PtrToIntAnalysis {
    /// Whether `value` is a deferred `PtrToInt` root or skipped alias that needs no `let` binding.
    pub(in super::super) fn is_skipped_decl(&self, value: ValueId) -> bool {
        matches!(self.roots.get(&value), Some(PtrToIntRootPlan::Deferred(_)))
            || self.skipped_aliases.contains(&value)
    }
}

pub(super) fn is_32_num_int(table: &TypeTable, ty: TypeId) -> Option<bool> {
    if table.int_repr(ty) != IntRepr::Number {
        return None;
    }
    match table.int_info(ty) {
        Some((signed, 32)) => Some(signed),
        _ => None,
    }
}

fn ptr_to_int_source(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    op: &Op,
    byte_views: &BTreeMap<ValueId, super::super::ByteView>,
    carried_pairs: &BTreeMap<ValueId, super::super::rvalue::CarriedPair>,
) -> Option<(ValueId, PtrToIntSource)> {
    let result = op.result?;
    if carried_pairs.contains_key(&result) || byte_views.contains_key(&result) {
        return None;
    }
    let result_ty = func.values[result].ty;
    is_32_num_int(table, result_ty)?;
    match &op.kind {
        OpKind::Cast {
            kind: CastKind::PointerExposeProvenance,
            v,
            from,
            to,
        } => {
            is_32_num_int(table, *to)?;
            if byte_views.contains_key(v) {
                return None;
            }
            let (stride, align) = match value::pointee_of(table, *from) {
                Some(pointee) => (
                    ptr_addr_stride(table, pointee),
                    ptr_addr_align(table, pointee),
                ),
                None if matches!(value::kind(table, *from), Some(TypeKind::FnPtr { .. })) => (1, 1),
                None => return None,
            };
            Some((
                result,
                PtrToIntSource {
                    ptr: *v,
                    stride,
                    align,
                },
            ))
        }
        OpKind::Cast {
            kind: CastKind::Transmute,
            v,
            from,
            to,
        } => {
            is_32_num_int(table, *to)?;
            thin_transmute_ptr_source(table, *v, *from, byte_views).map(|src| (result, src))
        }
        OpKind::Intrinsic { name, args, .. }
            if args.len() == 1
                && matches!(
                    interns.str(*name),
                    Some("transmute" | "transmute_unchecked")
                ) =>
        {
            let v = args[0];
            let from = func.values[v].ty;
            thin_transmute_ptr_source(table, v, from, byte_views).map(|src| (result, src))
        }
        _ => None,
    }
}

fn thin_transmute_ptr_source(
    table: &TypeTable,
    v: ValueId,
    from: TypeId,
    byte_views: &BTreeMap<ValueId, super::super::ByteView>,
) -> Option<PtrToIntSource> {
    if byte_views.contains_key(&v) {
        return None;
    }
    let peeled_from = table.peeled(from);
    if matches!(
        value::kind(table, peeled_from),
        Some(TypeKind::FnPtr { .. })
    ) {
        return Some(PtrToIntSource {
            ptr: v,
            stride: 1,
            align: 1,
        });
    }
    let pointee = value::pointee_of(table, from)?;
    let peeled_pointee = table.peeled(pointee);
    let thin = table
        .get(peeled_pointee)
        .is_some_and(|d| d.layout.is_sized() || matches!(d.kind, TypeKind::Foreign(_)));
    if !thin {
        return None;
    }
    // Only admit references when `unsize::ref_value_to_raw` is a pure identity (never boxes via
    // `__rt.box` or wraps via `__rt.tail_raw`), so deferring cannot change box identity.
    let raw_or_identity_ref = value::is_raw(table, from)
        || (table.unsized_tail(pointee).is_none()
            && (!value::is_slot_pointee(table, pointee) || !table.is_indirect(pointee)));
    if !raw_or_identity_ref {
        return None;
    }
    Some(PtrToIntSource {
        ptr: v,
        stride: ptr_addr_stride(table, pointee),
        align: ptr_addr_align(table, pointee),
    })
}

pub(super) fn is_non_mutating_between(op: &Op, interns: &Interns) -> bool {
    match &op.kind {
        OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => true,
        OpKind::Intrinsic { name, .. } => interns.str(*name).is_some_and(|n| {
            matches!(
                n,
                "transmute"
                    | "transmute_unchecked"
                    | "ptr_metadata"
                    | "offset"
                    | "arith_offset"
                    | "aggregate_raw_ptr"
                    | "slice_get_unchecked"
                    | "read_via_copy"
                    | "wrapping_add"
                    | "wrapping_sub"
                    | "wrapping_mul"
                    | "unchecked_add"
                    | "unchecked_sub"
                    | "unchecked_mul"
                    | "unchecked_div"
                    | "exact_div"
                    | "unchecked_rem"
                    | "unchecked_shl"
                    | "unchecked_shr"
                    | "saturating_add"
                    | "saturating_sub"
                    | "disjoint_bitor"
                    | "rotate_left"
                    | "rotate_right"
                    | "ctlz"
                    | "ctlz_nonzero"
                    | "cttz"
                    | "cttz_nonzero"
                    | "ctpop"
                    | "bswap"
                    | "bitreverse"
            )
        }),
        kind => crate::lower::fuse::op_purity(kind) != crate::lower::fuse::Purity::Effect,
    }
}

pub(super) fn has_intervening_effect(
    func: &Func,
    interns: &Interns,
    block: RBlockId,
    start_idx: usize,
    end_idx: usize,
) -> bool {
    let blk = &func.blocks[block];
    for idx in (start_idx + 1)..end_idx {
        if let Some(op) = blk.op(idx) {
            if !is_non_mutating_between(op, interns) {
                return true;
            }
        }
    }
    false
}

pub(super) fn const_scalar_u32(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    mut v: ValueId,
) -> Option<u32> {
    for _ in 0..8 {
        let (bi, oi) = defs.get(v).copied().flatten()?;
        let op = func.blocks[RBlockId(bi)].op(oi as usize)?;
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                let ty = func.values[v].ty;
                if table.int_repr(ty) != IntRepr::Number {
                    return None;
                }
                let (_, width) = table.int_info(ty)?;
                if width > 32 {
                    return None;
                }
                let val = if width < 32 {
                    (*bits as u32) & ((1u32 << width) - 1)
                } else {
                    *bits as u32
                };
                return Some(val);
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return None,
        }
    }
    None
}

fn round_align_mask(mask: u32) -> u32 {
    if mask <= 1 {
        1
    } else if mask <= 3 {
        3
    } else if mask <= 7 {
        7
    } else {
        15
    }
}

fn is_zero_eq_const_eligible(c_u32: u32) -> bool {
    c_u32 == 0 || (c_u32 & 15) != 0 || (16..4096).contains(&c_u32) || c_u32 >= UNMINTABLE_HIGH_ADDR
}

fn match_sub_32_op(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    op: &Op,
) -> Option<(ValueId, ValueId, ValueId, bool)> {
    let res = op.result?;
    let signed = is_32_num_int(table, func.values[res].ty)?;
    match &op.kind {
        OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l,
            r,
            ty,
        } => {
            is_32_num_int(table, *ty)?;
            Some((res, *l, *r, signed))
        }
        OpKind::Intrinsic { name, args, .. }
            if args.len() == 2
                && matches!(interns.str(*name), Some("wrapping_sub" | "unchecked_sub")) =>
        {
            is_32_num_int(table, func.values[args[0]].ty)?;
            is_32_num_int(table, func.values[args[1]].ty)?;
            Some((res, args[0], args[1], signed))
        }
        _ => None,
    }
}

struct PtrToIntCx<'a> {
    func: &'a Func,
    plan: &'a super::super::Plan,
    table: &'a TypeTable,
    interns: &'a Interns,
    defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    op_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    term_uses: IndexVec<ValueId, Vec<RBlockId>>,
}

impl PtrToIntCx<'_> {
    fn has_effect_after_inline_def(&self, block: RBlockId, def_idx: usize, val: ValueId) -> bool {
        for &(ub, ui) in &self.op_uses[val] {
            if ub != block
                || ui <= def_idx
                || has_intervening_effect(self.func, self.interns, block, def_idx, ui)
            {
                return true;
            }
        }
        let op_count = self.func.blocks[block].plain_ops.len()
            + usize::from(matches!(self.func.blocks[block].term, RTerm::Invoke { .. }));
        for &tb in &self.term_uses[val] {
            if tb != block
                || has_intervening_effect(self.func, self.interns, block, def_idx, op_count)
            {
                return true;
            }
        }
        false
    }

    fn const_u32(&self, v: ValueId) -> Option<u32> {
        const_scalar_u32(self.func, self.table, self.defs, v)
    }

    fn const_bool(&self, mut v: ValueId) -> Option<bool> {
        for _ in 0..8 {
            let (bi, oi) = self.defs.get(v).copied().flatten()?;
            let op = self.func.blocks[RBlockId(bi)].op(oi as usize)?;
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, .. })
                    if value::is_bool(self.table, self.func.values[v].ty) =>
                {
                    return Some(*bits != 0);
                }
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                _ => return None,
            }
        }
        None
    }

    /// If `op` at `(ub, ui)` is a pure same-block 32-bit `Copy`/`Move`/`IntToInt` alias of `cur`
    /// with no intervening effect since `(root_blk, root_idx)`, returns `Ok(Some(res))`. Returns
    /// `Ok(None)` if `op` is a non-alias op (caller should inspect as leaf), or `Err(())` if an
    /// alias op fails the same-block/no-effect/32-bit check.
    fn try_same_block_32_alias(
        &self,
        op: &Op,
        cur: ValueId,
        root_blk: RBlockId,
        root_idx: usize,
        ub: RBlockId,
        ui: usize,
    ) -> Result<Option<ValueId>, ()> {
        let is_alias = match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) if *src == cur => true,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: src,
                to,
                ..
            } if *src == cur => is_32_num_int(self.table, *to).is_some(),
            _ => return Ok(None),
        };
        if !is_alias
            || ub != root_blk
            || ui <= root_idx
            || has_intervening_effect(self.func, self.interns, root_blk, root_idx, ui)
        {
            return Err(());
        }
        let res = op.result.ok_or(())?;
        is_32_num_int(self.table, self.func.values[res].ty).ok_or(())?;
        Ok(Some(res))
    }

    fn classify_align_mask_only(&self, root_v: ValueId) -> Option<(u32, Vec<ValueId>)> {
        let mut visited: BTreeMap<ValueId, bool> = BTreeMap::from([(root_v, false)]);
        let mut queue: VecDeque<(ValueId, bool)> = VecDeque::from([(root_v, false)]);
        let mut direct_aliases = vec![root_v];
        let mut union_mask = 0u32;
        let mut saw_mask_use = false;

        while let Some((cur, transformed)) = queue.pop_front() {
            if !self.term_uses[cur].is_empty() {
                return None;
            }
            for &(ub, ui) in &self.op_uses[cur] {
                let op = self.func.blocks[ub].op(ui)?;
                match &op.kind {
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                        let res = op.result?;
                        if visited.insert(res, transformed).is_none() {
                            if !transformed {
                                direct_aliases.push(res);
                            }
                            queue.push_back((res, transformed));
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: src,
                        to,
                        ..
                    } if *src == cur && self.table.int_repr(*to) == IntRepr::Number => {
                        let res = op.result?;
                        let next_t = match self.table.int_info(*to) {
                            Some((_, 32)) => transformed,
                            Some((false, 8 | 16)) => true,
                            _ => return None,
                        };
                        if visited.insert(res, next_t).is_none() {
                            if !next_t {
                                direct_aliases.push(res);
                            }
                            queue.push_back((res, next_t));
                        }
                    }
                    OpKind::Unary {
                        op: UnaryOp::Neg | UnaryOp::Not,
                        v: src,
                        ty,
                    } if *src == cur && is_32_num_int(self.table, *ty).is_some() => {
                        let res = op.result?;
                        if visited.insert(res, true).is_none() {
                            queue.push_back((res, true));
                        }
                    }
                    OpKind::Binary {
                        op:
                            BinaryOp::Add
                            | BinaryOp::AddUnchecked
                            | BinaryOp::Sub
                            | BinaryOp::SubUnchecked,
                        ty,
                        ..
                    } if is_32_num_int(self.table, *ty).is_some() => {
                        let res = op.result?;
                        if visited.insert(res, true).is_none() {
                            queue.push_back((res, true));
                        }
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.len() == 2
                            && matches!(
                                self.interns.str(*name),
                                Some(
                                    "wrapping_add"
                                        | "unchecked_add"
                                        | "wrapping_sub"
                                        | "unchecked_sub"
                                )
                            )
                            && op.result.is_some_and(|r| {
                                is_32_num_int(self.table, self.func.values[r].ty).is_some()
                            }) =>
                    {
                        let res = op.result?;
                        if visited.insert(res, true).is_none() {
                            queue.push_back((res, true));
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::BitAnd,
                        l,
                        r,
                        ..
                    } if (*l == cur) ^ (*r == cur) => {
                        let res = op.result?;
                        let res_ty = self.func.values[res].ty;
                        if self.table.int_repr(res_ty) != IntRepr::Number
                            || !self.table.int_info(res_ty).is_some_and(|(_, b)| b <= 32)
                        {
                            return None;
                        }
                        let other = if *l == cur { *r } else { *l };
                        let m = self.const_u32(other)?;
                        if (m & !15) != 0 {
                            return None;
                        }
                        union_mask |= m;
                        saw_mask_use = true;
                    }
                    OpKind::Binary {
                        op: BinaryOp::Rem,
                        l,
                        r,
                        ..
                    } if *l == cur && *r != cur => {
                        let res = op.result?;
                        let res_ty = self.func.values[res].ty;
                        if self.table.int_repr(res_ty) != IntRepr::Number
                            || !self
                                .table
                                .int_info(res_ty)
                                .is_some_and(|(signed, b)| !signed && b <= 32)
                        {
                            return None;
                        }
                        let c = self.const_u32(*r)?;
                        if !matches!(c, 2 | 4 | 8 | 16) {
                            return None;
                        }
                        union_mask |= c - 1;
                        saw_mask_use = true;
                    }
                    _ => return None,
                }
            }
        }

        (saw_mask_use && union_mask > 0).then(|| (round_align_mask(union_mask), direct_aliases))
    }

    fn classify_zero_eq_only(
        &self,
        root_v: ValueId,
        root_blk: RBlockId,
        root_idx: usize,
        source: PtrToIntSource,
    ) -> Option<ZeroEqPlan> {
        let mut visited: BTreeSet<ValueId> = BTreeSet::from([root_v]);
        let mut queue: VecDeque<ValueId> = VecDeque::from([root_v]);
        let mut aliases: Vec<ValueId> = Vec::new();
        let mut cmps: Vec<(ValueId, AddrZeroEqLowering)> = Vec::new();
        let mut switches: Vec<(ValueId, bool)> = Vec::new();
        let op_count = self.func.blocks[root_blk].plain_ops.len()
            + usize::from(matches!(
                self.func.blocks[root_blk].term,
                RTerm::Invoke { .. }
            ));

        while let Some(cur) = queue.pop_front() {
            for &(ub, ui) in &self.op_uses[cur] {
                let op = self.func.blocks[ub].op(ui)?;
                if matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    continue;
                }
                if let Some(res) = self
                    .try_same_block_32_alias(op, cur, root_blk, root_idx, ub, ui)
                    .ok()?
                {
                    if visited.insert(res) {
                        aliases.push(res);
                        queue.push_back(res);
                    }
                    continue;
                }
                let OpKind::Binary {
                    op: bin @ (BinaryOp::Eq | BinaryOp::Ne),
                    l,
                    r,
                    ..
                } = &op.kind
                else {
                    return None;
                };
                if ub != root_blk
                    || ui <= root_idx
                    || has_intervening_effect(self.func, self.interns, root_blk, root_idx, ui)
                    || !((*l == cur) ^ (*r == cur))
                {
                    return None;
                }
                let other = if *l == cur { *r } else { *l };
                let cmp_signed = is_32_num_int(self.table, self.func.values[cur].ty)?;
                let c_u32 = self.const_u32(other)?;
                if !is_zero_eq_const_eligible(c_u32) {
                    return None;
                }
                let cmp_res = op.result?;
                let eager_temp = self.plan.inline.contains(&cmp_res)
                    && self.has_effect_after_inline_def(ub, ui, cmp_res);
                cmps.push((
                    cmp_res,
                    AddrZeroEqLowering {
                        ptr: source.ptr,
                        stride: source.stride,
                        cmp_signed,
                        const_u32: c_u32,
                        negated: *bin == BinaryOp::Ne,
                        eager_temp,
                    },
                ));
            }
            for &tb in &self.term_uses[cur] {
                if tb != root_blk
                    || has_intervening_effect(self.func, self.interns, root_blk, root_idx, op_count)
                {
                    return None;
                }
                let RTerm::Switch {
                    scrut,
                    scrut_ty,
                    cases,
                    default,
                } = &self.func.blocks[tb].term
                else {
                    return None;
                };
                if *scrut != cur
                    || cases.len() != 1
                    || cases[0].target.args.contains(&cur)
                    || default.args.contains(&cur)
                {
                    return None;
                }
                let scrut_signed = is_32_num_int(self.table, *scrut_ty)?;
                let c_u32 =
                    crate::lower::plan::decode(self.table, *scrut_ty, cases[0].value) as u32;
                if !is_zero_eq_const_eligible(c_u32)
                    || (c_u32 != 0 && self.plan.inline.contains(&source.ptr))
                {
                    return None;
                }
                switches.push((cur, scrut_signed));
            }
        }

        let total = cmps.len() + switches.len();
        if total == 0 || (total > 1 && self.plan.inline.contains(&source.ptr)) {
            return None;
        }
        Some(ZeroEqPlan {
            aliases,
            cmps,
            switches,
        })
    }

    fn classify_sub_only(
        &self,
        root_v: ValueId,
        root_blk: RBlockId,
        root_idx: usize,
        source: PtrToIntSource,
    ) -> Option<SubOnlyPlan> {
        let mut visited: BTreeSet<ValueId> = BTreeSet::from([root_v]);
        let mut queue: VecDeque<ValueId> = VecDeque::from([root_v]);
        let mut aliases: Vec<ValueId> = Vec::new();
        let mut subs: Vec<(ValueId, RBlockId, usize)> = Vec::new();
        let mut operand_reads = 0usize;

        while let Some(cur) = queue.pop_front() {
            if !self.term_uses[cur].is_empty() {
                return None;
            }
            for &(ub, ui) in &self.op_uses[cur] {
                let op = self.func.blocks[ub].op(ui)?;
                if matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    continue;
                }
                if let Some(res) = self
                    .try_same_block_32_alias(op, cur, root_blk, root_idx, ub, ui)
                    .ok()?
                {
                    if visited.insert(res) {
                        aliases.push(res);
                        queue.push_back(res);
                    }
                    continue;
                }
                let (sub_res, l, r, _) = match_sub_32_op(self.func, self.table, self.interns, op)?;
                if ub != root_blk
                    || ui <= root_idx
                    || has_intervening_effect(self.func, self.interns, root_blk, root_idx, ui)
                {
                    return None;
                }
                operand_reads += usize::from(l == cur) + usize::from(r == cur);
                if !subs.iter().any(|&(sr, _, _)| sr == sub_res) {
                    subs.push((sub_res, ub, ui));
                }
            }
        }

        if subs.is_empty() || (operand_reads > 1 && self.plan.inline.contains(&source.ptr)) {
            return None;
        }
        Some(SubOnlyPlan { aliases, subs })
    }

    /// Pass 4: Branch-guarded tagged-pointer `PtrToInt` sinking.
    ///
    /// Matches a `PtrToInt(ptr, stride)` root `v` in `root_blk` that feeds `(v & mask)` (`mask` in
    /// `{1, 3, 7, 15}`) or unsigned `(v % (mask + 1))` into `root_blk`'s `Switch` terminator, with
    /// ALL non-mask uses of `v` strictly dominated by a single private successor arm `arm_used`
    /// (dead in every other arm), no intervening mutating effects, and `ptr`'s JS variable name
    /// live and unmodified along every path to those uses.
    fn classify_branch_guarded_sink(
        &self,
        root_v: ValueId,
        root_blk: RBlockId,
        root_idx: usize,
        source: PtrToIntSource,
        doms: &Dominators,
        preds: &IndexVec<RBlockId, Vec<RBlockId>>,
    ) -> Option<BranchSinkPlan> {
        // `source.ptr` is read both at the mask test and inside `arm_used`, so it must be a named
        // variable (never an inline expression evaluated twice).
        if self.plan.inline.contains(&source.ptr) {
            return None;
        }
        let ptr_name = self.plan.names.get(&source.ptr)?;
        let root_signed = is_32_num_int(self.table, self.func.values[root_v].ty)?;

        let RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } = &self.func.blocks[root_blk].term
        else {
            return None;
        };
        let mut distinct_targets: Vec<RBlockId> = Vec::new();
        for c in cases {
            if !distinct_targets.contains(&c.target.block) {
                distinct_targets.push(c.target.block);
            }
        }
        if !distinct_targets.contains(&default.block) {
            distinct_targets.push(default.block);
        }
        if distinct_targets.len() < 2 {
            return None;
        }

        let root_op_count = self.func.blocks[root_blk].plain_ops.len()
            + usize::from(matches!(
                self.func.blocks[root_blk].term,
                RTerm::Invoke { .. }
            ));
        if has_intervening_effect(self.func, self.interns, root_blk, root_idx, root_op_count) {
            return None;
        }

        let mut visited: BTreeSet<ValueId> = BTreeSet::from([root_v]);
        let mut queue: VecDeque<ValueId> = VecDeque::from([root_v]);
        let mut aliases: Vec<(ValueId, bool)> = Vec::new();
        let mut mask_vals: BTreeSet<ValueId> = BTreeSet::new();
        let mut non_mask_op_uses: Vec<(RBlockId, usize)> = Vec::new();
        let mut non_mask_term_uses: Vec<(RBlockId, ValueId)> = Vec::new();

        let is_align_mask_op = |op: &Op, cur: ValueId| -> Option<ValueId> {
            let res = op.result?;
            let res_ty = self.func.values[res].ty;
            if self.table.int_repr(res_ty) != IntRepr::Number {
                return None;
            }
            let (res_signed, res_bits) = self.table.int_info(res_ty)?;
            if res_bits > 32 {
                return None;
            }
            match &op.kind {
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    l,
                    r,
                    ..
                } if (*l == cur) ^ (*r == cur) => {
                    let other = if *l == cur { *r } else { *l };
                    let m = self.const_u32(other)?;
                    matches!(m, 1 | 3 | 7 | 15).then_some(res)
                }
                OpKind::Binary {
                    op: BinaryOp::Rem,
                    l,
                    r,
                    ..
                } if !res_signed && *l == cur && *r != cur => {
                    let c = self.const_u32(*r)?;
                    matches!(c, 2 | 4 | 8 | 16).then_some(res)
                }
                _ => None,
            }
        };

        while let Some(cur) = queue.pop_front() {
            for &(ub, ui) in &self.op_uses[cur] {
                let op = self.func.blocks[ub].op(ui)?;
                if matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    continue;
                }
                if ub == root_blk {
                    if ui <= root_idx {
                        return None;
                    }
                    if let Ok(Some(res)) =
                        self.try_same_block_32_alias(op, cur, root_blk, root_idx, ub, ui)
                    {
                        if visited.insert(res) {
                            let a_signed = is_32_num_int(self.table, self.func.values[res].ty)?;
                            aliases.push((res, a_signed));
                            queue.push_back(res);
                        }
                        continue;
                    }
                    if let Some(m_res) = is_align_mask_op(op, cur) {
                        mask_vals.insert(m_res);
                        continue;
                    }
                    // Inline narrowing cast `(v as u8/u16)` whose only uses are align masks in `root_blk`.
                    if let OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: src,
                        to,
                        ..
                    } = &op.kind
                    {
                        if *src == cur
                            && self.table.int_repr(*to) == IntRepr::Number
                            && matches!(self.table.int_info(*to), Some((false, 8 | 16)))
                        {
                            let res = op.result?;
                            if self.plan.inline.contains(&res)
                                && self.term_uses[res].is_empty()
                                && !self.op_uses[res].is_empty()
                            {
                                let mut sub_masks = Vec::new();
                                let all_masks = self.op_uses[res].iter().all(|&(mb, mi)| {
                                    mb == root_blk
                                        && mi > ui
                                        && self.func.blocks[mb]
                                            .op(mi)
                                            .and_then(|mop| is_align_mask_op(mop, res))
                                            .is_some_and(|mr| {
                                                sub_masks.push(mr);
                                                true
                                            })
                                });
                                if all_masks {
                                    mask_vals.extend(sub_masks);
                                    continue;
                                }
                            }
                        }
                    }
                    // Any non-mask op use in `root_blk` would run before the branch.
                    return None;
                }
                non_mask_op_uses.push((ub, ui));
            }
            for &tb in &self.term_uses[cur] {
                if tb == root_blk && *scrut == cur {
                    return None;
                }
                non_mask_term_uses.push((tb, cur));
            }
        }

        if mask_vals.is_empty() {
            return None;
        }
        let total_non_mask = non_mask_op_uses.len() + non_mask_term_uses.len();
        if total_non_mask == 0 || total_non_mask > 2 {
            return None;
        }

        // Verify at least one mask result feeds `root_blk`'s `Switch` scrutinee (`(v & mask) ==/!= C`
        // or direct `Switch(v & mask)`).
        let mut mask_reaches_scrut = false;
        let mut m_seen: BTreeSet<ValueId> = mask_vals.clone();
        let mut m_q: VecDeque<ValueId> = mask_vals.iter().copied().collect();
        while let Some(mv) = m_q.pop_front() {
            if mv == *scrut {
                mask_reaches_scrut = true;
                break;
            }
            for &(ub, ui) in &self.op_uses[mv] {
                if ub != root_blk {
                    continue;
                }
                let Some(op) = self.func.blocks[ub].op(ui) else {
                    continue;
                };
                let Some(res) = op.result else {
                    continue;
                };
                let feeds = match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) if *s == mv => true,
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: s,
                        ..
                    } if *s == mv => true,
                    OpKind::Binary {
                        op: BinaryOp::Eq | BinaryOp::Ne,
                        l,
                        r,
                        ..
                    } if (*l == mv) ^ (*r == mv) => {
                        let other = if *l == mv { *r } else { *l };
                        self.const_u32(other).is_some()
                    }
                    _ => false,
                };
                if feeds && m_seen.insert(res) {
                    m_q.push_back(res);
                }
            }
        }
        if !mask_reaches_scrut {
            return None;
        }

        // Find the unique private immediate successor arm `arm_used` of `root_blk` that dominates
        // every non-mask use (so every other arm of the `Switch` never touches `v`).
        let arm_used = distinct_targets.iter().copied().find(|&arm| {
            if arm == root_blk || !doms.is_reachable(arm) {
                return false;
            }
            // Private successor: `arm` is only entered from `root_blk` (no jump from another arm
            // or loop back-edge into `arm`).
            if preds[arm].is_empty() || preds[arm].iter().any(|&p| p != root_blk) {
                return false;
            }
            let ops_ok = non_mask_op_uses
                .iter()
                .all(|&(ub, _)| doms.dominates(arm, ub));
            if !ops_ok {
                return false;
            }
            non_mask_term_uses.iter().all(|&(tb, val)| {
                if tb == root_blk {
                    self.func.blocks[root_blk]
                        .term
                        .edges()
                        .into_iter()
                        .all(|(t, args)| !args.contains(&val) || t == arm)
                } else {
                    doms.dominates(arm, tb)
                }
            })
        })?;

        // Ensure no non-mask use lies inside a natural loop strictly dominated by `arm_used`,
        // `ptr_name` is never overwritten before any non-mask use, and no mutating effect intervenes.
        if !self.verify_branch_sink_path(
            root_blk,
            root_idx,
            source.ptr,
            ptr_name,
            arm_used,
            &non_mask_op_uses,
            &non_mask_term_uses,
            doms,
            preds,
        ) {
            return None;
        }

        Some(BranchSinkPlan {
            root_signed,
            aliases,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "helper verifying loop-freedom, ptr_name liveness, and effect safety for branch-guarded sinking"
    )]
    fn verify_branch_sink_path(
        &self,
        root_blk: RBlockId,
        root_idx: usize,
        ptr_val: ValueId,
        ptr_name: &str,
        arm_used: RBlockId,
        non_mask_op_uses: &[(RBlockId, usize)],
        non_mask_term_uses: &[(RBlockId, ValueId)],
        doms: &Dominators,
        preds: &IndexVec<RBlockId, Vec<RBlockId>>,
    ) -> bool {
        let use_blocks: BTreeSet<RBlockId> = non_mask_op_uses
            .iter()
            .map(|&(ub, _)| ub)
            .chain(
                non_mask_term_uses
                    .iter()
                    .filter_map(|&(tb, _)| (tb != root_blk).then_some(tb)),
            )
            .collect();
        for (bi, block) in self.func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) || !doms.dominates(arm_used, bi) {
                continue;
            }
            for (target, _) in block.term.edges() {
                if doms.dominates(arm_used, target)
                    && doms.dominates(target, bi)
                    && use_blocks.iter().any(|&ub| doms.dominates(target, ub))
                {
                    return false;
                }
            }
        }

        let overwrites_ptr_name = |op: &Op| {
            op.result.is_some_and(|r| {
                r != ptr_val && self.plan.names.get(&r).is_some_and(|n| n == ptr_name)
            })
        };
        if self.func.blocks[root_blk]
            .all_ops()
            .skip(root_idx + 1)
            .any(|op| !is_non_mutating_between(op, self.interns) || overwrites_ptr_name(op))
        {
            return false;
        }
        if self.func.blocks[arm_used]
            .params
            .iter()
            .any(|p| *p != ptr_val && self.plan.names.get(p).is_some_and(|n| n == ptr_name))
        {
            return false;
        }

        let mut on_path: BTreeSet<RBlockId> = BTreeSet::new();
        let mut rev_q: VecDeque<RBlockId> = use_blocks.iter().copied().collect();
        while let Some(b) = rev_q.pop_front() {
            if !on_path.insert(b) || b == arm_used {
                continue;
            }
            for &p in &preds[b] {
                if doms.dominates(arm_used, p) && !on_path.contains(&p) {
                    rev_q.push_back(p);
                }
            }
        }

        for &b in &on_path {
            let blk = &self.func.blocks[b];
            if b != arm_used
                && blk
                    .params
                    .iter()
                    .any(|p| *p != ptr_val && self.plan.names.get(p).is_some_and(|n| n == ptr_name))
            {
                return false;
            }
            let max_op_idx = if non_mask_term_uses.iter().any(|&(tb, _)| tb == b)
                || blk
                    .term
                    .edges()
                    .into_iter()
                    .any(|(t, _)| on_path.contains(&t))
            {
                blk.plain_ops.len() + usize::from(matches!(blk.term, RTerm::Invoke { .. }))
            } else {
                non_mask_op_uses
                    .iter()
                    .filter(|&&(ub, _)| ub == b)
                    .map(|&(_, ui)| ui)
                    .max()
                    .unwrap_or(0)
            };
            for oi in 0..max_op_idx {
                let Some(op) = blk.op(oi) else { continue };
                if !is_non_mutating_between(op, self.interns) || overwrites_ptr_name(op) {
                    return false;
                }
            }
        }
        true
    }

    /// Pass 4a: Odd-tagged even-aligned pointer `PtrToInt` lowering.
    ///
    /// When `!byte_views_plan.raw_byte_derefs()`, `source.stride >= 2 && source.stride % 2 == 0`,
    /// and `source.align >= 2 && source.align % 2 == 0`, every live non-integer pointer object
    /// (`{ $b, $o }`, `null`, `undefined`, or aligned `_dangling`) has an EVEN address, so ONLY a
    /// bare JS number (`typeof p === "number"`) can satisfy `(addr(p, stride) & 1) === 1`.
    ///
    /// When every use of `root_v` (and its same-block 32-bit aliases) is either a parity mask
    /// (`v & 1` or unsigned `v % 2`) feeding `root_blk`'s `Switch` terminator OR strictly
    /// dominated by the unique private `odd_arm` where `(v & 1) === 1` holds, we emit
    /// `typeof p === "number" ? (p >>> 0) : 0` (or `| 0` when signed) IN PLACE at `root_v`,
    /// eliminating `__rt.addr` and `__rt.ptr_align_mask` completely.
    fn classify_odd_tag_only(
        &self,
        root_v: ValueId,
        root_blk: RBlockId,
        root_idx: usize,
        source: PtrToIntSource,
        doms: &Dominators,
        preds: &IndexVec<RBlockId, Vec<RBlockId>>,
    ) -> Option<bool> {
        if source.stride < 2
            || (source.stride & 1) != 0
            || source.align < 2
            || (source.align & 1) != 0
        {
            return None;
        }
        let root_signed = is_32_num_int(self.table, self.func.values[root_v].ty)?;

        let RTerm::Switch { scrut, .. } = &self.func.blocks[root_blk].term else {
            return None;
        };

        let is_parity_op = |op: &Op, cur: ValueId| -> Option<ValueId> {
            let res = op.result?;
            let res_ty = self.func.values[res].ty;
            if self.table.int_repr(res_ty) != IntRepr::Number {
                return None;
            }
            let (res_signed, res_bits) = self.table.int_info(res_ty)?;
            if res_bits > 32 {
                return None;
            }
            match &op.kind {
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    l,
                    r,
                    ..
                } if (*l == cur) ^ (*r == cur) => {
                    let other = if *l == cur { *r } else { *l };
                    (self.const_u32(other) == Some(1)).then_some(res)
                }
                OpKind::Binary {
                    op: BinaryOp::Rem,
                    l,
                    r,
                    ..
                } if !res_signed && *l == cur && *r != cur => {
                    (self.const_u32(*r) == Some(2)).then_some(res)
                }
                _ => None,
            }
        };

        let mut visited: BTreeSet<ValueId> = BTreeSet::from([root_v]);
        let mut queue: VecDeque<ValueId> = VecDeque::from([root_v]);
        let mut parity_vals: BTreeSet<ValueId> = BTreeSet::new();
        let mut other_op_uses: Vec<(RBlockId, usize)> = Vec::new();
        let mut other_term_uses: Vec<(RBlockId, ValueId)> = Vec::new();

        while let Some(cur) = queue.pop_front() {
            for &(ub, ui) in &self.op_uses[cur] {
                let op = self.func.blocks[ub].op(ui)?;
                if matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    continue;
                }
                if ub == root_blk {
                    if ui <= root_idx {
                        return None;
                    }
                    let same_block_32_alias = match &op.kind {
                        OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                            op.result.filter(|&r| {
                                is_32_num_int(self.table, self.func.values[r].ty).is_some()
                            })
                        }
                        OpKind::Cast {
                            kind: CastKind::IntToInt,
                            v: src,
                            to,
                            ..
                        } if *src == cur && is_32_num_int(self.table, *to).is_some() => {
                            op.result.filter(|&r| {
                                is_32_num_int(self.table, self.func.values[r].ty).is_some()
                            })
                        }
                        _ => None,
                    };
                    if let Some(res) = same_block_32_alias {
                        if visited.insert(res) {
                            queue.push_back(res);
                        }
                        continue;
                    }
                    if let Some(p_res) = is_parity_op(op, cur) {
                        parity_vals.insert(p_res);
                        continue;
                    }
                    // Narrowing unsigned cast `(v as u8/u16)` whose only uses are parity ops in `root_blk`.
                    if let OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: src,
                        to,
                        ..
                    } = &op.kind
                    {
                        if *src == cur
                            && self.table.int_repr(*to) == IntRepr::Number
                            && matches!(self.table.int_info(*to), Some((false, 8 | 16)))
                        {
                            let res = op.result?;
                            if self.term_uses[res].is_empty() && !self.op_uses[res].is_empty() {
                                let mut sub_parity = Vec::new();
                                let all_parity = self.op_uses[res].iter().all(|&(mb, mi)| {
                                    mb == root_blk
                                        && mi > ui
                                        && self.func.blocks[mb]
                                            .op(mi)
                                            .and_then(|mop| is_parity_op(mop, res))
                                            .is_some_and(|pr| {
                                                sub_parity.push(pr);
                                                true
                                            })
                                });
                                if all_parity {
                                    parity_vals.extend(sub_parity);
                                    continue;
                                }
                            }
                        }
                    }
                    // Any non-parity op use in `root_blk` executes before the branch.
                    return None;
                }
                other_op_uses.push((ub, ui));
            }
            for &tb in &self.term_uses[cur] {
                if tb == root_blk && *scrut == cur {
                    return None;
                }
                other_term_uses.push((tb, cur));
            }
        }

        if parity_vals.is_empty() || (other_op_uses.is_empty() && other_term_uses.is_empty()) {
            return None;
        }

        let odd_arm = self.resolve_private_odd_arm(root_blk, parity_vals, doms, preds)?;
        let ops_ok = other_op_uses
            .iter()
            .all(|&(ub, _)| doms.dominates(odd_arm, ub));
        if !ops_ok {
            return None;
        }
        let terms_ok = other_term_uses.iter().all(|&(tb, val)| {
            if tb == root_blk {
                self.func.blocks[root_blk]
                    .term
                    .edges()
                    .into_iter()
                    .all(|(t, args)| !args.contains(&val) || t == odd_arm)
            } else {
                doms.dominates(odd_arm, tb)
            }
        });
        terms_ok.then_some(root_signed)
    }

    /// Propagates `{0, 1}` parity polarity from `parity_vals` inside `root_blk` to its `Switch`
    /// scrutinee and returns the unique private `odd_arm` entered exclusively when `(root_v & 1) == 1`.
    fn resolve_private_odd_arm(
        &self,
        root_blk: RBlockId,
        parity_vals: BTreeSet<ValueId>,
        doms: &Dominators,
        preds: &IndexVec<RBlockId, Vec<RBlockId>>,
    ) -> Option<RBlockId> {
        let RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } = &self.func.blocks[root_blk].term
        else {
            return None;
        };

        let mut signal: BTreeMap<ValueId, bool> = BTreeMap::new();
        let mut sig_q: VecDeque<(ValueId, bool)> = VecDeque::new();
        for pv in parity_vals {
            if signal.insert(pv, true).is_none() {
                sig_q.push_back((pv, true));
            }
        }
        while let Some((sv, odd_is_one)) = sig_q.pop_front() {
            if sv == *scrut {
                break;
            }
            for &(ub, ui) in &self.op_uses[sv] {
                if ub != root_blk {
                    continue;
                }
                let Some(op) = self.func.blocks[ub].op(ui) else {
                    continue;
                };
                let Some(res) = op.result else {
                    continue;
                };
                let next_odd = match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) if *s == sv => Some(odd_is_one),
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: s,
                        to,
                        ..
                    } if *s == sv
                        && self.table.int_repr(*to) == IntRepr::Number
                        && self.table.int_info(*to).is_some_and(|(_, b)| b <= 32) =>
                    {
                        Some(odd_is_one)
                    }
                    OpKind::Unary {
                        op: UnaryOp::Not,
                        v: s,
                        ty,
                    } if *s == sv && value::is_bool(self.table, *ty) => Some(!odd_is_one),
                    OpKind::Binary {
                        op: bin @ (BinaryOp::Eq | BinaryOp::Ne),
                        l,
                        r,
                        ty,
                    } if (*l == sv) ^ (*r == sv) => {
                        let other = if *l == sv { *r } else { *l };
                        let cmp_bit = if value::is_bool(self.table, *ty) {
                            self.const_bool(other).map(u32::from)
                        } else {
                            self.const_u32(other).filter(|&c| c <= 1)
                        };
                        cmp_bit.map(|c| {
                            let eq_one = c == 1;
                            let matches_one = if *bin == BinaryOp::Eq {
                                eq_one
                            } else {
                                !eq_one
                            };
                            if matches_one {
                                odd_is_one
                            } else {
                                !odd_is_one
                            }
                        })
                    }
                    _ => None,
                };
                if let Some(pol) = next_odd {
                    if signal.insert(res, pol).is_none() {
                        sig_q.push_back((res, pol));
                    }
                }
            }
        }

        let &odd_is_one = signal.get(scrut)?;
        let odd_val = u128::from(odd_is_one);
        let even_val = 1u128 - odd_val;
        let target_for = |wanted: u128| {
            cases
                .iter()
                .find(|c| c.value == wanted)
                .map_or(default.block, |c| c.target.block)
        };
        let odd_arm = target_for(odd_val);
        let even_arm = target_for(even_val);
        if odd_arm == even_arm || odd_arm == root_blk || !doms.is_reachable(odd_arm) {
            return None;
        }
        // Private successor: `odd_arm` is entered solely from `root_blk` (and only via `odd_val`,
        // since `scrut` is proven in `{0, 1}` and `even_val` routes to `even_arm != odd_arm`).
        if preds[odd_arm].is_empty() || preds[odd_arm].iter().any(|&p| p != root_blk) {
            return None;
        }
        Some(odd_arm)
    }
}

struct ZeroEqPlan {
    aliases: Vec<ValueId>,
    cmps: Vec<(ValueId, AddrZeroEqLowering)>,
    switches: Vec<(ValueId, bool)>,
}

struct SubOnlyPlan {
    aliases: Vec<ValueId>,
    subs: Vec<(ValueId, RBlockId, usize)>,
}

struct BranchSinkPlan {
    root_signed: bool,
    aliases: Vec<(ValueId, bool)>,
}

/// Analyzes typed SSA `PtrToInt` producers and their consumers to lower:
/// 1. Alignment-mask-only addresses (`& mask <= 15` / unsigned `% 2|4|8|16`) directly via
///    `__rt.ptr_align_mask(ptr, stride, union_mask)`;
/// 2. Null / non-16-aligned / `< 4096` constant equality-only addresses directly via
///    `simplify_addr_zero_eq` (`__rt.ptr_is_null` / guarded `ptr_align_mask`);
/// 3. Same-stride address differences (`Sub` / `wrapping_sub` / `unchecked_sub`) directly via
///    `__rt.addr_diff(p1, p2[, stride])`.
#[expect(
    clippy::too_many_arguments,
    reason = "shares precomputed per-function SSA defs, byte-view maps, and whole-program ByteViewPlan from LowerEnv"
)]
pub(in super::super) fn analyze_ptr_to_int(
    func: &Func,
    plan: &super::super::Plan,
    table: &TypeTable,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    byte_views: &BTreeMap<ValueId, super::super::ByteView>,
    carried_pairs: &BTreeMap<ValueId, super::super::rvalue::CarriedPair>,
    byte_views_plan: crate::analysis::byte_views::ByteViewPlan,
) -> PtrToIntAnalysis {
    let mut candidates: Vec<(ValueId, RBlockId, usize, PtrToIntSource, bool)> = Vec::new();
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            if let Some((res, source)) =
                ptr_to_int_source(func, table, interns, op, byte_views, carried_pairs)
            {
                candidates.push((
                    res,
                    bi,
                    oi,
                    source,
                    matches!(op.kind, OpKind::Intrinsic { .. }),
                ));
            }
        }
    }
    if candidates.is_empty() {
        return PtrToIntAnalysis::default();
    }

    let mut op_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_fn(func.values.len(), |_| Vec::new());
    let mut term_uses: IndexVec<ValueId, Vec<RBlockId>> =
        IndexVec::from_fn(func.values.len(), |_| Vec::new());
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|v| {
                let list = &mut op_uses[v];
                if list.last().copied() != Some((bi, oi)) {
                    list.push((bi, oi));
                }
            });
        }
        block.term.for_each_use(|v| {
            let list = &mut term_uses[v];
            if list.last().copied() != Some(bi) {
                list.push(bi);
            }
        });
    }

    let cx = PtrToIntCx {
        func,
        plan,
        table,
        interns,
        defs,
        op_uses,
        term_uses,
    };
    let mut out = PtrToIntAnalysis::default();

    // Pass 1: Alignment-mask-only roots (emitted in place at def(root) -> safe across blocks/calls).
    for &(root_v, root_blk, root_idx, source, is_intrinsic) in &candidates {
        if let Some((mask, direct_aliases)) = cx.classify_align_mask_only(root_v) {
            let eager_temp = is_intrinsic
                && plan.inline.contains(&root_v)
                && cx.has_effect_after_inline_def(root_blk, root_idx, root_v);
            out.roots.insert(
                root_v,
                PtrToIntRootPlan::AlignMask {
                    source,
                    mask,
                    eager_temp,
                },
            );
            for alias in direct_aliases {
                out.align_masked_values.insert(alias, mask);
            }
        }
    }

    // Pass 2: Null / non-16-aligned / `< 4096` constant equality-only roots.
    for &(root_v, root_blk, root_idx, source, _) in &candidates {
        if out.roots.contains_key(&root_v) {
            continue;
        }
        if let Some(plan_eq) = cx.classify_zero_eq_only(root_v, root_blk, root_idx, source) {
            out.roots.insert(root_v, PtrToIntRootPlan::Deferred(source));
            out.skipped_aliases.extend(plan_eq.aliases);
            out.addr_zero_eqs.extend(plan_eq.cmps);
            for (scrut_v, scrut_signed) in plan_eq.switches {
                out.switch_zero_eqs.insert(scrut_v, (source, scrut_signed));
            }
        }
    }

    // Pass 3: Same-stride `addr_diff` pairs (`Sub` / `SubUnchecked` / `wrapping_sub` / `unchecked_sub`).
    struct SubRootCand {
        source: PtrToIntSource,
        aliases: Vec<ValueId>,
        subs: Vec<(ValueId, RBlockId, usize)>,
    }
    let mut sub_roots: BTreeMap<ValueId, SubRootCand> = BTreeMap::new();
    let mut alias_to_root: BTreeMap<ValueId, ValueId> = BTreeMap::new();

    for &(root_v, root_blk, root_idx, source, _) in &candidates {
        if out.roots.contains_key(&root_v) {
            continue;
        }
        if let Some(SubOnlyPlan { aliases, subs }) =
            cx.classify_sub_only(root_v, root_blk, root_idx, source)
        {
            alias_to_root.insert(root_v, root_v);
            for &a in &aliases {
                alias_to_root.insert(a, root_v);
            }
            sub_roots.insert(
                root_v,
                SubRootCand {
                    source,
                    aliases,
                    subs,
                },
            );
        }
    }

    // Fixpoint prune: every `Sub` fed by a deferred root must pair with a live same-stride root.
    loop {
        let drop_roots: Vec<ValueId> = sub_roots
            .iter()
            .filter_map(|(&root_v, cand)| {
                let all_valid = cand.subs.iter().all(|&(_, sb, si)| {
                    let Some(op) = func.blocks[sb].op(si) else {
                        return false;
                    };
                    let Some((_, l, r, _)) = match_sub_32_op(func, table, interns, op) else {
                        return false;
                    };
                    let (Some(&rl), Some(&rr)) = (alias_to_root.get(&l), alias_to_root.get(&r))
                    else {
                        return false;
                    };
                    let (Some(cl), Some(cr)) = (sub_roots.get(&rl), sub_roots.get(&rr)) else {
                        return false;
                    };
                    cl.source.stride == cr.source.stride && cl.source.stride >= 1
                });
                (!all_valid).then_some(root_v)
            })
            .collect();
        if drop_roots.is_empty() {
            break;
        }
        for root_v in drop_roots {
            if let Some(removed) = sub_roots.remove(&root_v) {
                alias_to_root.remove(&root_v);
                for a in removed.aliases {
                    alias_to_root.remove(&a);
                }
            }
        }
    }

    for (&root_v, cand) in &sub_roots {
        out.roots
            .insert(root_v, PtrToIntRootPlan::Deferred(cand.source));
        out.skipped_aliases.extend(&cand.aliases);
        for &(sub_res, sb, si) in &cand.subs {
            if out.addr_diffs.contains_key(&sub_res) {
                continue;
            }
            let op = func.blocks[sb].op(si).expect("validated sub op");
            let (_, l, r, signed) =
                match_sub_32_op(func, table, interns, op).expect("validated sub op");
            let sl = sub_roots[&alias_to_root[&l]].source;
            let sr = sub_roots[&alias_to_root[&r]].source;
            let eager_temp =
                plan.inline.contains(&sub_res) && cx.has_effect_after_inline_def(sb, si, sub_res);
            out.addr_diffs.insert(
                sub_res,
                AddrDiffLowering {
                    lhs_ptr: sl.ptr,
                    rhs_ptr: sr.ptr,
                    stride: sl.stride,
                    signed,
                    eager_temp,
                },
            );
        }
    }

    // Pass 4a & 4b: Branch-guarded tagged-pointer lowering.
    // - Pass 4a (`OddTagOnly`): when `!byte_views_plan.raw_byte_derefs()` and `stride`/`align` are
    //   even (`>= 2`), odd-only uses dominated by `(v & 1) === 1` lower in place to
    //   `typeof p === "number" ? (p >>> 0) : 0`, eliminating `__rt.addr` completely.
    // - Pass 4b (`sunk_addrs`): general branch-guarded sinking for wider masks / raw byte derefs.
    let has_remaining = candidates
        .iter()
        .any(|&(root_v, _, _, _, _)| !out.roots.contains_key(&root_v));
    if has_remaining && func.blocks.len() > 1 {
        let doms = Dominators::of(func);
        let mut preds: IndexVec<RBlockId, Vec<RBlockId>> =
            IndexVec::from_fn(func.blocks.len(), |_| Vec::new());
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            for (target, _) in block.term.edges() {
                let list = &mut preds[target];
                if !list.contains(&bi) {
                    list.push(bi);
                }
            }
        }
        if !byte_views_plan.raw_byte_derefs() {
            for &(root_v, root_blk, root_idx, source, is_intrinsic) in &candidates {
                if out.roots.contains_key(&root_v) {
                    continue;
                }
                if let Some(signed) =
                    cx.classify_odd_tag_only(root_v, root_blk, root_idx, source, &doms, &preds)
                {
                    let eager_temp = is_intrinsic
                        && plan.inline.contains(&root_v)
                        && cx.has_effect_after_inline_def(root_blk, root_idx, root_v);
                    out.roots.insert(
                        root_v,
                        PtrToIntRootPlan::OddTagOnly {
                            source,
                            signed,
                            eager_temp,
                        },
                    );
                }
            }
        }
        for &(root_v, root_blk, root_idx, source, _) in &candidates {
            if out.roots.contains_key(&root_v) {
                continue;
            }
            if let Some(sink) =
                cx.classify_branch_guarded_sink(root_v, root_blk, root_idx, source, &doms, &preds)
            {
                out.roots.insert(root_v, PtrToIntRootPlan::Deferred(source));
                out.sunk_addrs.insert(root_v, (source, sink.root_signed));
                for (alias_v, alias_signed) in sink.aliases {
                    out.skipped_aliases.insert(alias_v);
                    out.sunk_addrs.insert(alias_v, (source, alias_signed));
                }
            }
        }
    }

    out
}

impl<'a> JsCx<'a> {
    /// Whether any `BorrowView` / `RawView` result in `seeds` may reach an address-observing
    /// operation (`PtrToInt`, `Transmute`, pointer comparison, offset/slice construction, raw
    /// boxing cast, or escaping into an unverified call/return/store) rather than being consumed
    /// only by local reads/writes, metadata queries, no-op drops, safe intrinsics, or direct calls
    /// proven address-free by [`crate::analysis::heap::AddrFreeRefParams`].
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive two-state SSA address-observation worklist over OpKind variants"
    )]
    pub(in super::super) fn view_may_observe_addr(&mut self, seeds: &[ValueId]) -> bool {
        use crate::analysis::heap::addr_free::{
            aggregate_track_state, collect_fmt_placeholder_formatters_for_val,
            is_addr_free_intrinsic, is_addr_free_same_raw_ptr_cast, is_array_to_slice_coercion,
            is_ever_intercepted_std_op, is_raw_ptr_or_non_null, is_ref_or_raw_ptr,
            is_select_unpredictable_branch, is_shared_dyn_ref_ty, path_uses_value,
            peel_single_field_struct, projected_place_ty, same_repr_pointee,
            shared_dyn_unsize_target, single_field_ref_to_raw_wrapper, std_op_addr_free_arg_mode,
            std_op_deep_param0_addr_mode, target_is_dynamic, ty_may_contain_ptr, AddrTrackState,
            StdOpArgAddrMode, DEEP_PARAM0_SLOT,
        };
        use mires_jir_ssa::repr::{CellId, RCallee};
        use mires_object::jir::semantic::CallSemantic;

        if seeds.is_empty() {
            return false;
        }
        let env = &self.env;
        let func = env.func;
        let table = env.table;
        let interns = env.interns;
        let idx = self.state.ptr_use_index(func, table, interns);
        let mut worklist: Vec<(ValueId, AddrTrackState)> = Vec::with_capacity(seeds.len());
        let mut seen: Vec<u8> = vec![0; func.values.len()];
        let mut seen_cells_direct: BTreeSet<CellId> = BTreeSet::new();
        let mut seen_cells_wrapped: BTreeSet<CellId> = BTreeSet::new();
        let mut seen_cells_ref_wrapped: BTreeSet<CellId> = BTreeSet::new();
        let mut verified_dyn_vals: BTreeSet<ValueId> = BTreeSet::new();
        for &seed in seeds {
            worklist.push((seed, AddrTrackState::DirectRef));
        }

        let lookup_addr_free = |item: mires_object::jir::semantic::ItemId,
                                link_name: mires_object::jir::interns::StrId,
                                slot_idx: usize|
         -> StdOpArgAddrMode {
            let primary = match env.call_retargets.get(&item) {
                Some(r) => r.as_str(),
                None => match interns.str(link_name) {
                    Some(s) => s,
                    None => return StdOpArgAddrMode::MayObserveOrEscape,
                },
            };
            let mode = env.heap().addr_free_ref_params.lookup(primary, slot_idx);
            if !matches!(mode, StdOpArgAddrMode::MayObserveOrEscape) {
                return mode;
            }
            // `abi_flat` retargets internal calls to private `$f$abiN` clones whose
            // semantic bodies preserve their source function's pre-ABI parameter address
            // behavior; `addr_free_ref_params` is keyed by the pre-ABI source name.
            if let Some(retarget) = env.call_retargets.get(&item) {
                if let Some(source) = env.abi_plan().and_then(|abi| abi.clones().get(retarget)) {
                    return env
                        .heap()
                        .addr_free_ref_params
                        .lookup(source.as_str(), slot_idx);
                }
            }
            StdOpArgAddrMode::MayObserveOrEscape
        };

        let check_drop_arg0 =
            |drop_ref: &mires_object::jir::semantic::DirectItemRef, deep: bool| -> bool {
                let pre_idx = match env
                    .abi_plan()
                    .and_then(|abi| abi.call_signature(drop_ref.item))
                {
                    Some(sig) => match sig.pre_abi_param_index(0) {
                        Some(i) => i,
                        None => return false,
                    },
                    None => 0,
                };
                let slot_idx = if deep {
                    if pre_idx != 0 {
                        return false;
                    }
                    DEEP_PARAM0_SLOT
                } else {
                    if pre_idx >= DEEP_PARAM0_SLOT {
                        return false;
                    }
                    pre_idx
                };
                !matches!(
                    lookup_addr_free(drop_ref.item, drop_ref.link_name, slot_idx),
                    StdOpArgAddrMode::MayObserveOrEscape
                )
            };

        let check_call = |op: &Op,
                          cur: ValueId,
                          input_state: AddrTrackState,
                          verified_dyn_vals: &BTreeSet<ValueId>,
                          worklist: &mut Vec<(ValueId, AddrTrackState)>|
         -> bool {
            let OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } = &op.kind
            else {
                return false;
            };
            if matches!(callee, RCallee::Indirect { function, .. } if *function == cur) {
                return false;
            }
            if matches!(callee, RCallee::Virtual { .. })
                && matches!(semantic, CallSemantic::Ordinary)
                && input_state == AddrTrackState::DirectRef
                && args.first() == Some(&cur)
                && !args[1..].contains(&cur)
                && verified_dyn_vals.contains(&cur)
                && func.ty(cur).is_some_and(|t| is_shared_dyn_ref_ty(table, t))
            {
                return true;
            }
            let mut may_ret = false;
            let mut matched_arg = false;
            for (arg_idx, &arg) in args.iter().enumerate() {
                if arg != cur {
                    continue;
                }
                matched_arg = true;
                let mode = match semantic {
                    CallSemantic::Standard(std_op) => {
                        let pre_idx = match callee {
                            RCallee::Direct { item, .. } => {
                                match env.abi_plan().and_then(|abi| abi.call_signature(*item)) {
                                    Some(sig) => sig.pre_abi_param_index(arg_idx),
                                    None => Some(arg_idx),
                                }
                            }
                            _ => Some(arg_idx),
                        };
                        let Some(pre_idx) = pre_idx else {
                            return false;
                        };
                        let std_mode = match input_state {
                            AddrTrackState::DirectRef => {
                                std_op_addr_free_arg_mode(*std_op, pre_idx)
                            }
                            AddrTrackState::RefToWrappedAgg if pre_idx == 0 => {
                                std_op_deep_param0_addr_mode(*std_op)
                            }
                            AddrTrackState::WrappedInAgg | AddrTrackState::RefToWrappedAgg => {
                                StdOpArgAddrMode::MayObserveOrEscape
                            }
                        };
                        match std_mode {
                            StdOpArgAddrMode::MayObserveOrEscape
                                if !is_ever_intercepted_std_op(*std_op) =>
                            {
                                let RCallee::Direct { item, link_name } = callee else {
                                    return false;
                                };
                                let slot_idx = if input_state == AddrTrackState::RefToWrappedAgg {
                                    if pre_idx != 0 {
                                        return false;
                                    }
                                    DEEP_PARAM0_SLOT
                                } else {
                                    if pre_idx >= DEEP_PARAM0_SLOT {
                                        return false;
                                    }
                                    pre_idx
                                };
                                lookup_addr_free(*item, *link_name, slot_idx)
                            }
                            other => other,
                        }
                    }
                    CallSemantic::Ordinary => {
                        let RCallee::Direct { item, link_name } = callee else {
                            return false;
                        };
                        let pre_idx = match env.abi_plan().and_then(|abi| abi.call_signature(*item))
                        {
                            Some(sig) => match sig.pre_abi_param_index(arg_idx) {
                                Some(i) => i,
                                None => return false,
                            },
                            None => arg_idx,
                        };
                        let slot_idx = if input_state == AddrTrackState::RefToWrappedAgg {
                            if pre_idx != 0 {
                                return false;
                            }
                            DEEP_PARAM0_SLOT
                        } else {
                            if pre_idx >= DEEP_PARAM0_SLOT {
                                return false;
                            }
                            pre_idx
                        };
                        lookup_addr_free(*item, *link_name, slot_idx)
                    }
                    CallSemantic::GlobalAllocator
                    | CallSemantic::RawParts
                    | CallSemantic::Host(_) => StdOpArgAddrMode::MayObserveOrEscape,
                };
                match mode {
                    StdOpArgAddrMode::NoAddrNoRet => {}
                    StdOpArgAddrMode::NoAddrMayRet => {
                        may_ret = true;
                    }
                    StdOpArgAddrMode::MayObserveOrEscape => return false,
                }
            }
            if !matched_arg {
                return false;
            }
            if may_ret {
                if let Some(res) = op.result {
                    let Some(res_ty) = func.ty(res) else {
                        return false;
                    };
                    if is_ref_or_raw_ptr(table, res_ty) {
                        worklist.push((res, AddrTrackState::DirectRef));
                    } else if ty_may_contain_ptr(table, res_ty) {
                        worklist.push((res, AddrTrackState::WrappedInAgg));
                    }
                }
            }
            true
        };

        let trace_cell_store = |cell: CellId,
                                stored_state: AddrTrackState,
                                worklist: &mut Vec<(ValueId, AddrTrackState)>|
         -> bool {
            for block in &func.blocks {
                for cop in block.all_ops() {
                    match &cop.kind {
                        OpKind::CellLoad(c) if *c == cell => {
                            if let Some(res) = cop.result {
                                worklist.push((res, stored_state));
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(c),
                            path,
                            ..
                        } if *c == cell => {
                            let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                            if derefs == 0 {
                                if let Some(res) = cop.result {
                                    let Some(res_ty) = func.ty(res) else {
                                        return false;
                                    };
                                    let needs_track =
                                        value::pointee_of(table, table.peeled(res_ty))
                                            .is_none_or(|pt| ty_may_contain_ptr(table, pt));
                                    if needs_track {
                                        worklist.push((res, AddrTrackState::RefToWrappedAgg));
                                    }
                                }
                            } else if derefs == 1 {
                                if let Some(res) = cop.result {
                                    worklist.push((res, AddrTrackState::DirectRef));
                                }
                            }
                        }
                        OpKind::Drop {
                            root: root @ Root::Cell(c),
                            path,
                            glue,
                        } if *c == cell => match glue {
                            DropGlue::None => {}
                            DropGlue::Direct(drop_ref) => {
                                let derefs =
                                    path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                                if derefs == 1 {
                                    if !check_drop_arg0(drop_ref, false) {
                                        return false;
                                    }
                                } else if derefs == 0 {
                                    let need_deep =
                                        match projected_place_ty(func, table, *root, path) {
                                            Some(dt) => ty_may_contain_ptr(table, dt),
                                            None => true,
                                        };
                                    if need_deep && !check_drop_arg0(drop_ref, true) {
                                        return false;
                                    }
                                }
                            }
                            DropGlue::Dynamic => return false,
                        },
                        _ => {}
                    }
                }
            }
            true
        };

        while let Some((cur, state)) = worklist.pop() {
            let Some(slot) = seen.get_mut(cur.0 as usize) else {
                return true;
            };
            let mask = state.bit();
            if (*slot & mask) != 0 {
                continue;
            }
            *slot |= mask;

            for site in idx.uses_of(func, cur) {
                match site {
                    super::use_index::PtrUseSite::EdgeArg(param) => {
                        if state == AddrTrackState::DirectRef && verified_dyn_vals.contains(&cur) {
                            verified_dyn_vals.insert(param);
                        }
                        worklist.push((param, state));
                    }
                    super::use_index::PtrUseSite::Escape => return true,
                    super::use_index::PtrUseSite::Op(op) => match state {
                        AddrTrackState::WrappedInAgg => match &op.kind {
                            OpKind::Copy(u) | OpKind::Move(u) if *u == cur => {
                                if let Some(res) = op.result {
                                    worklist.push((res, AddrTrackState::WrappedInAgg));
                                }
                            }
                            OpKind::Discriminant(base) if *base == cur => {}
                            OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            } => {}
                            OpKind::Drop {
                                root: root @ Root::Value(u),
                                path,
                                glue: DropGlue::Direct(drop_ref),
                            } if *u == cur && !path_uses_value(path, cur) => {
                                let derefs =
                                    path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                                if derefs >= 2 {
                                    // Drops an inner loaded pointer target (separate allocation).
                                } else if derefs == 1 {
                                    if !check_drop_arg0(drop_ref, false) {
                                        return true;
                                    }
                                } else {
                                    let need_deep =
                                        match projected_place_ty(func, table, *root, path) {
                                            Some(dt) => ty_may_contain_ptr(table, dt),
                                            None => true,
                                        };
                                    if need_deep && !check_drop_arg0(drop_ref, true) {
                                        return true;
                                    }
                                }
                            }
                            OpKind::BorrowView {
                                root: Root::Value(u),
                                path,
                                ..
                            }
                            | OpKind::RawView {
                                root: Root::Value(u),
                                path,
                                ..
                            } if *u == cur && !path_uses_value(path, cur) => {
                                let derefs =
                                    path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                                if derefs >= 2 {
                                    // Dereferences an inner loaded pointer (separate allocation).
                                } else if derefs == 1 {
                                    if let Some(res) = op.result {
                                        worklist.push((res, AddrTrackState::DirectRef));
                                    }
                                } else if let Some(res) = op.result {
                                    let Some(res_ty) = func.ty(res) else {
                                        return true;
                                    };
                                    let needs_track =
                                        value::pointee_of(table, table.peeled(res_ty))
                                            .is_none_or(|pt| ty_may_contain_ptr(table, pt));
                                    if needs_track {
                                        worklist.push((res, AddrTrackState::RefToWrappedAgg));
                                    }
                                }
                            }
                            OpKind::CellStore { cell, v } if *v == cur => {
                                if seen_cells_wrapped.insert(*cell) {
                                    if let Some(loads) = idx.safe_cell_loads(*cell) {
                                        worklist.extend(
                                            loads
                                                .iter()
                                                .map(|&l| (l, AddrTrackState::WrappedInAgg)),
                                        );
                                    } else if !trace_cell_store(
                                        *cell,
                                        AddrTrackState::WrappedInAgg,
                                        &mut worklist,
                                    ) {
                                        return true;
                                    }
                                }
                            }
                            OpKind::Aggregate { ty, .. } => {
                                let Some(next) =
                                    aggregate_track_state(table, *ty, AddrTrackState::WrappedInAgg)
                                else {
                                    return true;
                                };
                                if let Some(res) = op.result {
                                    worklist.push((res, next));
                                }
                            }
                            OpKind::Intrinsic { name, args, .. }
                                if is_select_unpredictable_branch(interns, *name, args, cur) =>
                            {
                                if let Some(res) = op.result {
                                    worklist.push((res, AddrTrackState::WrappedInAgg));
                                }
                            }
                            OpKind::Field { base, .. } if *base == cur => {
                                if let Some(res) = op.result {
                                    let Some(res_ty) = func.ty(res) else {
                                        return true;
                                    };
                                    if is_ref_or_raw_ptr(table, res_ty) {
                                        worklist.push((res, AddrTrackState::DirectRef));
                                    } else if ty_may_contain_ptr(table, res_ty) {
                                        worklist.push((res, AddrTrackState::WrappedInAgg));
                                    }
                                }
                            }
                            OpKind::Call { .. } => {
                                if !check_call(
                                    op,
                                    cur,
                                    AddrTrackState::WrappedInAgg,
                                    &verified_dyn_vals,
                                    &mut worklist,
                                ) {
                                    return true;
                                }
                            }
                            _ => return true,
                        },
                        AddrTrackState::DirectRef => match &op.kind {
                            OpKind::Deref(ptr) if *ptr == cur => {}
                            OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => {}
                            OpKind::Discriminant(base) | OpKind::SetDiscriminant { base, .. }
                                if *base == cur => {}
                            OpKind::Unary {
                                op: UnaryOp::PtrMetadata,
                                v,
                                ..
                            } if *v == cur => {}
                            OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            } => {}
                            OpKind::Drop {
                                root: root @ Root::Value(u),
                                path,
                                glue: DropGlue::Direct(drop_ref),
                            } if *u == cur && !path_uses_value(path, cur) => {
                                let derefs =
                                    path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                                if derefs >= 2 {
                                    // Drops an inner loaded pointer target (separate allocation).
                                } else if derefs == 1 {
                                    if !check_drop_arg0(drop_ref, false) {
                                        return true;
                                    }
                                } else {
                                    let need_deep =
                                        match projected_place_ty(func, table, *root, path) {
                                            Some(dt) => ty_may_contain_ptr(table, dt),
                                            None => true,
                                        };
                                    if need_deep && !check_drop_arg0(drop_ref, true) {
                                        return true;
                                    }
                                }
                            }
                            OpKind::BorrowView {
                                root: Root::Value(u),
                                path,
                                ..
                            }
                            | OpKind::RawView {
                                root: Root::Value(u),
                                path,
                                ..
                            } if *u == cur && !path_uses_value(path, cur) => {
                                let derefs =
                                    path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                                if derefs >= 2 {
                                    // Dereferences an inner loaded pointer (separate allocation).
                                } else if derefs == 1 {
                                    if let Some(res) = op.result {
                                        worklist.push((res, AddrTrackState::DirectRef));
                                    }
                                } else if let Some(res) = op.result {
                                    let Some(res_ty) = func.ty(res) else {
                                        return true;
                                    };
                                    let needs_track =
                                        value::pointee_of(table, table.peeled(res_ty))
                                            .is_none_or(|pt| ty_may_contain_ptr(table, pt));
                                    if needs_track {
                                        worklist.push((res, AddrTrackState::RefToWrappedAgg));
                                    }
                                }
                            }
                            OpKind::Drop {
                                root: Root::Value(u),
                                path,
                                glue: DropGlue::Direct(drop_ref),
                            } if *u == cur
                                && path.first() == Some(&Proj::Deref)
                                && !path_uses_value(path, cur) =>
                            {
                                if path[1..].iter().any(|p| matches!(p, Proj::Deref)) {
                                    // Drops an inner loaded pointer target (separate allocation).
                                } else if !check_drop_arg0(drop_ref, false) {
                                    return true;
                                }
                            }
                            OpKind::CellStore { cell, v } if *v == cur => {
                                if seen_cells_direct.insert(*cell) {
                                    if let Some(reads) = idx.safe_cell_direct_reads(*cell) {
                                        worklist.extend(
                                            reads.iter().map(|&l| (l, AddrTrackState::DirectRef)),
                                        );
                                    } else if !trace_cell_store(
                                        *cell,
                                        AddrTrackState::DirectRef,
                                        &mut worklist,
                                    ) {
                                        return true;
                                    }
                                }
                            }
                            OpKind::Copy(u) | OpKind::Move(u) if *u == cur => {
                                if let Some(res) = op.result {
                                    if verified_dyn_vals.contains(&cur) {
                                        verified_dyn_vals.insert(res);
                                    }
                                    worklist.push((res, AddrTrackState::DirectRef));
                                }
                            }
                            OpKind::BorrowView {
                                root: Root::Value(u),
                                path,
                                ..
                            }
                            | OpKind::RawView {
                                root: Root::Value(u),
                                path,
                                ..
                            } if *u == cur
                                && path.first() == Some(&Proj::Deref)
                                && !path_uses_value(path, cur) =>
                            {
                                if path[1..].iter().any(|p| matches!(p, Proj::Deref)) {
                                    // Dereferences an inner loaded pointer (separate allocation).
                                } else if let Some(res) = op.result {
                                    if path.len() == 1 && verified_dyn_vals.contains(&cur) {
                                        verified_dyn_vals.insert(res);
                                    }
                                    worklist.push((res, AddrTrackState::DirectRef));
                                }
                            }
                            OpKind::Field { base, .. }
                                if *base == cur
                                    && matches!(
                                        func.ty(cur).and_then(|t| table.get(t)).map(|d| &d.kind),
                                        Some(TypeKind::Adt { .. })
                                    ) =>
                            {
                                if let Some(res) = op.result {
                                    let Some(res_ty) = func.ty(res) else {
                                        return true;
                                    };
                                    if is_ref_or_raw_ptr(table, res_ty) {
                                        worklist.push((res, AddrTrackState::DirectRef));
                                    } else if ty_may_contain_ptr(table, res_ty) {
                                        worklist.push((res, AddrTrackState::WrappedInAgg));
                                    }
                                }
                            }
                            OpKind::Aggregate { ty, .. } => {
                                let Some(next) =
                                    aggregate_track_state(table, *ty, AddrTrackState::DirectRef)
                                else {
                                    return true;
                                };
                                if let Some(res) = op.result {
                                    worklist.push((res, next));
                                }
                            }
                            OpKind::Binary {
                                op: BinaryOp::Offset,
                                l,
                                r: rhs,
                                ..
                            } if *l == cur
                                && *rhs != cur
                                && func.ty(cur).is_some_and(|ty| value::is_raw(table, ty)) =>
                            {
                                if let Some(res) = op.result {
                                    worklist.push((res, AddrTrackState::DirectRef));
                                }
                            }
                            OpKind::SliceView { ptr, len }
                                if *ptr == cur
                                    && *len != cur
                                    && func.ty(cur).is_some_and(|ty| value::is_raw(table, ty)) =>
                            {
                                if let Some(res) = op.result {
                                    worklist.push((res, AddrTrackState::DirectRef));
                                }
                            }
                            OpKind::Cast {
                                kind: CastKind::Subtype,
                                v,
                                ..
                            } if *v == cur => {
                                if let Some(res) = op.result {
                                    if verified_dyn_vals.contains(&cur) {
                                        verified_dyn_vals.insert(res);
                                    }
                                    worklist.push((res, AddrTrackState::DirectRef));
                                }
                            }
                            OpKind::Cast {
                                kind: CastKind::PointerCoercion,
                                v,
                                from,
                                to,
                            } if *v == cur
                                && !target_is_dynamic(table, *to)
                                && (is_addr_free_same_raw_ptr_cast(table, *from, *to)
                                    || (value::is_raw(table, *from)
                                        == value::is_raw(table, *to)
                                        && is_array_to_slice_coercion(table, *from, *to))) =>
                            {
                                if let Some(res) = op.result {
                                    worklist.push((res, AddrTrackState::DirectRef));
                                }
                            }
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                                v,
                                from,
                                to,
                            } if *v == cur
                                && single_field_ref_to_raw_wrapper(table, *from, *to).is_some() =>
                            {
                                let Some(wrapper_ty) =
                                    single_field_ref_to_raw_wrapper(table, *from, *to)
                                else {
                                    return true;
                                };
                                let Some(res) = op.result else {
                                    return true;
                                };
                                let peeled_inner = peel_single_field_struct(table, wrapper_ty);
                                let mut peel_stack = vec![res];
                                let mut peel_seen = BTreeSet::new();
                                while let Some(pv) = peel_stack.pop() {
                                    if !peel_seen.insert(pv) {
                                        continue;
                                    }
                                    for psite in idx.uses_of(func, pv) {
                                        match psite {
                                            super::use_index::PtrUseSite::Op(pop) => {
                                                match &pop.kind {
                                                    OpKind::Copy(u) | OpKind::Move(u)
                                                        if *u == pv =>
                                                    {
                                                        let Some(pr) = pop.result else {
                                                            return true;
                                                        };
                                                        peel_stack.push(pr);
                                                    }
                                                    OpKind::Cast {
                                                        kind: CastKind::Subtype,
                                                        v: u,
                                                        ..
                                                    } if *u == pv => {
                                                        let Some(pr) = pop.result else {
                                                            return true;
                                                        };
                                                        peel_stack.push(pr);
                                                    }
                                                    OpKind::Drop {
                                                        glue: DropGlue::None,
                                                        ..
                                                    } => {}
                                                    OpKind::Cast {
                                                        kind:
                                                            CastKind::PtrToPtr
                                                            | CastKind::PointerCoercion,
                                                        v: u,
                                                        from: pf,
                                                        to: pt,
                                                    } if *u == pv
                                                        && !target_is_dynamic(table, *pt)
                                                        && value::is_raw(table, *pf)
                                                        && value::is_raw(table, *pt) =>
                                                    {
                                                        let Some(tp_raw) = value::pointee_of(
                                                            table,
                                                            table.peeled(*pt),
                                                        ) else {
                                                            return true;
                                                        };
                                                        let tp = table.peeled(tp_raw);
                                                        let Some(pr) = pop.result else {
                                                            return true;
                                                        };
                                                        if tp == wrapper_ty {
                                                            peel_stack.push(pr);
                                                        } else if peel_single_field_struct(
                                                            table, tp,
                                                        ) == peeled_inner
                                                        {
                                                            worklist.push((
                                                                pr,
                                                                AddrTrackState::DirectRef,
                                                            ));
                                                        } else {
                                                            return true;
                                                        }
                                                    }
                                                    _ => return true,
                                                }
                                            }
                                            super::use_index::PtrUseSite::EdgeArg(_)
                                            | super::use_index::PtrUseSite::Escape => {
                                                return true;
                                            }
                                        }
                                    }
                                }
                            }
                            OpKind::Cast {
                                kind: CastKind::PointerCoercion,
                                v,
                                from,
                                to,
                            } if *v == cur
                                && shared_dyn_unsize_target(table, *from, *to).is_some() =>
                            {
                                let Some((concrete, peeled, principal)) =
                                    shared_dyn_unsize_target(table, *from, *to)
                                else {
                                    return true;
                                };
                                if !env
                                    .heap()
                                    .addr_free_ref_params
                                    .lookup_unsize(concrete, peeled, principal, false)
                                {
                                    return true;
                                }
                                if let Some(res) = op.result {
                                    verified_dyn_vals.insert(res);
                                    worklist.push((res, AddrTrackState::DirectRef));
                                }
                            }
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr | CastKind::Transmute,
                                v,
                                from,
                                to,
                            } if *v == cur && is_addr_free_same_raw_ptr_cast(table, *from, *to) => {
                                if let Some(res) = op.result {
                                    worklist.push((res, AddrTrackState::DirectRef));
                                }
                            }
                            OpKind::Cast {
                                kind:
                                    CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                                v,
                                to,
                                ..
                            } if *v == cur
                                && !target_is_dynamic(table, *to)
                                && is_raw_ptr_or_non_null(table, *to) =>
                            {
                                let Some(res) = op.result else {
                                    return true;
                                };
                                let mut fmts = Vec::new();
                                if !collect_fmt_placeholder_formatters_for_val(
                                    func,
                                    table,
                                    interns,
                                    env.heap().addr_free_ref_params.std_crate_ids(),
                                    res,
                                    &mut fmts,
                                ) {
                                    return true;
                                }
                                if fmts.iter().any(|callee| {
                                    env.heap().addr_free_ref_params.lookup(callee.as_str(), 0)
                                        != StdOpArgAddrMode::NoAddrNoRet
                                }) {
                                    return true;
                                }
                            }
                            OpKind::Intrinsic { name, args, .. }
                                if is_select_unpredictable_branch(interns, *name, args, cur) =>
                            {
                                if let Some(res) = op.result {
                                    if verified_dyn_vals.contains(&cur) {
                                        verified_dyn_vals.insert(res);
                                    }
                                    worklist.push((res, AddrTrackState::DirectRef));
                                }
                            }
                            OpKind::Intrinsic { name, args, .. }
                                if is_addr_free_intrinsic(interns, *name, args, cur) => {}
                            OpKind::Call { .. } => {
                                if !check_call(
                                    op,
                                    cur,
                                    AddrTrackState::DirectRef,
                                    &verified_dyn_vals,
                                    &mut worklist,
                                ) {
                                    return true;
                                }
                            }
                            _ => return true,
                        },
                        AddrTrackState::RefToWrappedAgg => match &op.kind {
                            OpKind::Copy(u) | OpKind::Move(u) if *u == cur => {
                                if let Some(res) = op.result {
                                    worklist.push((res, AddrTrackState::RefToWrappedAgg));
                                }
                            }
                            OpKind::Deref(ptr) if *ptr == cur => {
                                if let Some(res) = op.result {
                                    let Some(res_ty) = func.ty(res) else {
                                        return true;
                                    };
                                    if is_ref_or_raw_ptr(table, res_ty) {
                                        worklist.push((res, AddrTrackState::DirectRef));
                                    } else if ty_may_contain_ptr(table, res_ty) {
                                        worklist.push((res, AddrTrackState::WrappedInAgg));
                                    }
                                }
                            }
                            OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => {}
                            OpKind::Discriminant(base) | OpKind::SetDiscriminant { base, .. }
                                if *base == cur => {}
                            OpKind::Unary {
                                op: UnaryOp::PtrMetadata,
                                v,
                                ..
                            } if *v == cur => {}
                            OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            } => {}
                            OpKind::Drop {
                                root: root @ Root::Value(u),
                                path,
                                glue: DropGlue::Direct(drop_ref),
                            } if *u == cur && !path_uses_value(path, cur) => {
                                let derefs =
                                    path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                                if derefs == 0 || derefs >= 3 {
                                    // 0 derefs drops the reference itself; >= 3 drops a separate
                                    // allocation loaded through the tracked reference.
                                } else if derefs == 2 {
                                    if !check_drop_arg0(drop_ref, false) {
                                        return true;
                                    }
                                } else {
                                    let need_deep =
                                        match projected_place_ty(func, table, *root, path) {
                                            Some(dt) => ty_may_contain_ptr(table, dt),
                                            None => true,
                                        };
                                    if need_deep && !check_drop_arg0(drop_ref, true) {
                                        return true;
                                    }
                                }
                            }
                            OpKind::CellStore { cell, v } if *v == cur => {
                                let Some(reads) = idx.safe_cell_direct_reads(*cell) else {
                                    return true;
                                };
                                if seen_cells_ref_wrapped.insert(*cell) {
                                    worklist.extend(
                                        reads.iter().map(|&l| (l, AddrTrackState::RefToWrappedAgg)),
                                    );
                                }
                            }
                            OpKind::BorrowView {
                                root: Root::Value(u),
                                path,
                                ..
                            }
                            | OpKind::RawView {
                                root: Root::Value(u),
                                path,
                                ..
                            } if *u == cur
                                && path.first() == Some(&Proj::Deref)
                                && !path_uses_value(path, cur) =>
                            {
                                let derefs =
                                    path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                                if derefs >= 3 {
                                    // Dereferences a separate allocation beyond the tracked ref.
                                } else if derefs == 2 {
                                    if let Some(res) = op.result {
                                        worklist.push((res, AddrTrackState::DirectRef));
                                    }
                                } else if let Some(res) = op.result {
                                    let Some(res_ty) = func.ty(res) else {
                                        return true;
                                    };
                                    let needs_track =
                                        value::pointee_of(table, table.peeled(res_ty))
                                            .is_none_or(|pt| ty_may_contain_ptr(table, pt));
                                    if needs_track {
                                        worklist.push((res, AddrTrackState::RefToWrappedAgg));
                                    }
                                }
                            }
                            OpKind::Cast {
                                kind: CastKind::Subtype,
                                v,
                                ..
                            } if *v == cur => {
                                if let Some(res) = op.result {
                                    worklist.push((res, AddrTrackState::RefToWrappedAgg));
                                }
                            }
                            OpKind::Cast {
                                kind: CastKind::PointerCoercion,
                                v,
                                from,
                                to,
                            } if *v == cur
                                && shared_dyn_unsize_target(table, *from, *to).is_some() =>
                            {
                                let Some((concrete, peeled, principal)) =
                                    shared_dyn_unsize_target(table, *from, *to)
                                else {
                                    return true;
                                };
                                if !env
                                    .heap()
                                    .addr_free_ref_params
                                    .lookup_unsize(concrete, peeled, principal, true)
                                {
                                    return true;
                                }
                                if let Some(res) = op.result {
                                    verified_dyn_vals.insert(res);
                                    worklist.push((res, AddrTrackState::DirectRef));
                                }
                            }
                            OpKind::Cast {
                                kind:
                                    CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Transmute,
                                v,
                                from,
                                to,
                            } if *v == cur
                                && !target_is_dynamic(table, *to)
                                && is_ref_or_raw_ptr(table, *from)
                                && is_ref_or_raw_ptr(table, *to)
                                && value::pointee_of(table, table.peeled(*from))
                                    .zip(value::pointee_of(table, table.peeled(*to)))
                                    .is_some_and(|(fp, tp)| same_repr_pointee(table, fp, tp)) =>
                            {
                                if let Some(res) = op.result {
                                    worklist.push((res, AddrTrackState::RefToWrappedAgg));
                                }
                            }
                            OpKind::Cast {
                                kind:
                                    CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                                v,
                                to,
                                ..
                            } if *v == cur
                                && !target_is_dynamic(table, *to)
                                && is_raw_ptr_or_non_null(table, *to) =>
                            {
                                let Some(res) = op.result else {
                                    return true;
                                };
                                let mut fmts = Vec::new();
                                if !collect_fmt_placeholder_formatters_for_val(
                                    func,
                                    table,
                                    interns,
                                    env.heap().addr_free_ref_params.std_crate_ids(),
                                    res,
                                    &mut fmts,
                                ) {
                                    return true;
                                }
                                if fmts.iter().any(|callee| {
                                    env.heap()
                                        .addr_free_ref_params
                                        .lookup(callee.as_str(), DEEP_PARAM0_SLOT)
                                        != StdOpArgAddrMode::NoAddrNoRet
                                }) {
                                    return true;
                                }
                            }
                            OpKind::Intrinsic { name, args, .. }
                                if is_select_unpredictable_branch(interns, *name, args, cur) =>
                            {
                                if let Some(res) = op.result {
                                    worklist.push((res, AddrTrackState::RefToWrappedAgg));
                                }
                            }
                            OpKind::Intrinsic { name, args, .. }
                                if matches!(
                                    interns.str(*name),
                                    Some(
                                        "read_via_copy"
                                            | "volatile_load"
                                            | "unaligned_volatile_load"
                                    )
                                ) && args.len() == 1
                                    && args[0] == cur =>
                            {
                                if let Some(res) = op.result {
                                    let Some(res_ty) = func.ty(res) else {
                                        return true;
                                    };
                                    if is_ref_or_raw_ptr(table, res_ty) {
                                        worklist.push((res, AddrTrackState::DirectRef));
                                    } else if ty_may_contain_ptr(table, res_ty) {
                                        worklist.push((res, AddrTrackState::WrappedInAgg));
                                    }
                                }
                            }
                            OpKind::Intrinsic { name, .. }
                                if matches!(
                                    interns.str(*name),
                                    Some(
                                        "forget"
                                            | "needs_drop"
                                            | "discriminant_value"
                                            | "size_of_val"
                                            | "align_of_val"
                                    )
                                ) => {}
                            OpKind::Call { .. } => {
                                if !check_call(
                                    op,
                                    cur,
                                    AddrTrackState::RefToWrappedAgg,
                                    &verified_dyn_vals,
                                    &mut worklist,
                                ) {
                                    return true;
                                }
                            }
                            _ => return true,
                        },
                    },
                }
            }
        }
        false
    }

    pub(in super::super) fn borrow_view_may_observe_addr(
        &mut self,
        root: &Root,
        path: &[Proj],
        mutable: bool,
    ) -> bool {
        if path.is_empty() {
            return false;
        }
        let mut seeds = Vec::new();
        for block in &self.env.func.blocks {
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    if matches!(
                        &op.kind,
                        OpKind::BorrowView {
                            root: r,
                            path: p,
                            mutable: m,
                        } if r == root && p.as_slice() == path && *m == mutable
                    ) {
                        seeds.push(res);
                    }
                }
            }
        }
        self.view_may_observe_addr(&seeds)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::process::{Command, Stdio};

    use super::*;

    fn run_node(tag: &str, script: &str) {
        let mut child = Command::new("node")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("node executable must be available");
        child
            .stdin
            .take()
            .expect("stdin piped")
            .write_all(script.as_bytes())
            .expect("failed to write JS test script to node stdin");
        let out = child
            .wait_with_output()
            .expect("node process must complete");
        assert!(
            out.status.success(),
            "node `{tag}` failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    #[test]
    fn unmintable_high_addr_short_circuits_live_objects_without_rt_calls() {
        let addr_u32 = jsast::u32_wrap(shim_call(
            ShimHelper::Addr,
            vec![jsast::id("p"), jsast::num(1.0)],
        ));
        let eq_max = simplify_addr_zero_eq(&addr_u32, &jsast::num(f64::from(u32::MAX)))
            .expect("usize::MAX must simplify");
        let eq_max_js = jsast::expr_to_string(&eq_max);
        assert!(
            eq_max_js.contains("__rt.ptr_align_mask(p, 1, 15) === 15"),
            "fallback mask check must remain present for slow-path pointers: {eq_max_js}"
        );
        assert!(
            !eq_max_js.contains("Array.isArray") && !eq_max_js.contains("ArrayBuffer.isView"),
            "live plain-object slots must fast-path without Array.isArray/ArrayBuffer.isView: {eq_max_js}"
        );

        let eq_high_aligned =
            simplify_addr_zero_eq(&addr_u32, &jsast::num(f64::from(0xFFFF_0010u32)))
                .expect("16-aligned unmintable high address must simplify");
        let eq_high_aligned_js = jsast::expr_to_string(&eq_high_aligned);
        assert!(
            !eq_high_aligned_js.contains("ptr_align_mask"),
            "16-aligned high sentinel needs no align-mask call: {eq_high_aligned_js}"
        );

        let eq_small = simplify_addr_zero_eq(&addr_u32, &jsast::num(8.0))
            .expect("small dangling address must simplify");
        let eq_small_js = jsast::expr_to_string(&eq_small);

        let shim = mires_runtime::runtime_shim::SHIM;
        let script = format!(
            r#"
{shim}
let maskCalls = 0;
let addrCalls = 0;
const origMask = __rt.ptr_align_mask;
const origAddr = __rt.addr;
__rt.ptr_align_mask = (...a) => {{ maskCalls++; return origMask(...a); }};
__rt.addr = (...a) => {{ addrCalls++; return origAddr(...a); }};

const checkMax = (p) => ({eq_max_js});
const checkHighAligned = (p) => ({eq_high_aligned_js});
const checkSmall = (p) => ({eq_small_js});

const liveObj = {{ strong: 1, weak: 1, value: 42 }};
const plainObjSlot = {{ $b: liveObj, $o: 0 }};
const boxedSlot = __rt.box(liveObj);
const vecSlot = {{ $b: [liveObj], $o: 0 }};
const taSlot = {{ $b: new Uint8Array(16), $o: 0 }};

if (checkMax(liveObj) !== false) throw new Error("liveObj must not match MAX");
if (checkMax(plainObjSlot) !== false) throw new Error("plainObjSlot must not match MAX");
if (checkMax(boxedSlot) !== false) throw new Error("boxedSlot must not match MAX");
if (checkMax(vecSlot) !== false) throw new Error("vecSlot must not match MAX");
if (checkMax(taSlot) !== false) throw new Error("taSlot must not match MAX");
if (checkHighAligned(liveObj) !== false) throw new Error("liveObj must not match 0xFFFF0010");
if (checkHighAligned(plainObjSlot) !== false) throw new Error("plainObjSlot must not match 0xFFFF0010");
if (checkHighAligned(taSlot) !== false) throw new Error("taSlot must not match 0xFFFF0010");
if (checkSmall(liveObj) !== false) throw new Error("liveObj must not match 8");
if (maskCalls !== 0 || addrCalls !== 0) {{
  throw new Error(`expected 0 rt calls on live objects/slots, got mask=${{maskCalls}}, addr=${{addrCalls}}`);
}}

// Sentinels and adversarial pointer shapes must remain exact.
if (checkMax(4294967295) !== true) throw new Error("u32::MAX number failed");
if (checkMax(-1) !== true) throw new Error("-1 number failed");
if (checkMax(null) !== false) throw new Error("null failed");
if (checkMax(undefined) !== false) throw new Error("undefined failed");
if (checkMax({{ $b: 4294967295, $o: 0 }}) !== true) throw new Error("numeric-base slot failed");
if (checkMax({{ $pr: 4294967295 }}) !== true) throw new Error("provenance wrapper failed");
if (checkHighAligned({{ $b: 0xFFFF0010, $o: 0 }}) !== true) throw new Error("0xFFFF0010 slot failed");
if (checkSmall(__rt._dangling(8)) !== true) throw new Error("dangling(8) failed");
if (checkSmall(__rt._dangling(8).$b) !== true) throw new Error("dangling(8).$b failed");

// Tagged Proxy/accessor views carrying numeric base or negative offset MUST hit slow path even
// when `Array.isArray(p.$b) === true` and `p.$o === 0`!
const podProxyMax = __rt.pod_view({{ $b: 4294967295, $o: 0 }}, (x) => x, (x) => x);
if (checkMax(podProxyMax) !== true) throw new Error("pod_view Proxy over MAX failed");

// Wrapping negative offset / negative byte offset to 0xFFFF_FFFF must stay exact.
const buf = new Uint8Array(16);
const base = origAddr({{ $b: buf, $o: 0 }}, 1) >>> 0;
if (checkMax({{ $b: buf, $o: -base - 1 }}) !== true) throw new Error("negative-offset wrap failed");
if (checkMax({{ $b: buf, $o: 0, $bo: -base - 1 }}) !== true) throw new Error("negative-$bo wrap failed");
const refuseMax = {{ $b: __rt._unscale_refuse_view(buf, -base - 1, 1), $o: 0 }};
if (checkMax(refuseMax) !== true) throw new Error("unscale_refuse_view wrap failed");
const fieldViewMax = __rt.pod_view({{ $b: buf, $o: "f", $bo: -base - 1 }}, (x) => x, (x) => x);
if (checkMax(fieldViewMax) !== true) throw new Error("pod_view field_view negative $bo wrap failed");

// Verify sound fallback when `_addrNext >= 2^31` reaches high addresses (`0xFFFF_0010`).
__rt._addrNext = 0xFFFF0010;
const topBuf = new Uint8Array(16);
const topSlot = {{ $b: topBuf, $o: 0 }};
if (checkHighAligned(topSlot) !== true) throw new Error("expected high-address fallback match at 0xFFFF0010");

// Verify --polluted-proto safety: polluted `$b`/`$pr` falls through to exact slow path.
__rt._addrNext = 65536;
Object.prototype.$pr = undefined;
Object.prototype.$b = 123;
try {{
  if (checkMax({{ strong: 1 }}) !== false) throw new Error("polluted liveObj returned true");
  if (checkMax(4294967295) !== true) throw new Error("polluted MAX returned false");
}} finally {{
  delete Object.prototype.$pr;
  delete Object.prototype.$b;
}}
"#
        );
        run_node("unmintable_high_addr_short_circuit", &script);
    }
}
