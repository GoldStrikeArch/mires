//! 64-bit integer (`i64` / `u64`) scalar-pair lowering to signed 32-bit `Int32` lanes.
//!
//! Inside lowered JIR functions, every `i64` and `u64` SSA value lives as two normalized signed
//! `Int32` JavaScript expressions `(lo, hi)` (where `lo` holds bits `0..31` signed via `| 0` and
//! `hi` holds bits `32..63` signed via `| 0`). Keeping both lanes strictly in signed `Int32` avoids
//! JavaScriptCore's `>>> 0` + `+` `DoubleRep` promotion cliff while matching Rust 64-bit two's
//! complement semantics identically across arithmetic, bitwise ops, shifts, rotates, comparisons,
//! overflow checks, bit intrinsics, casts, and `[u8; 8]` byte transmutations.
//!
//! `i128` and `u128` remain canonical `BigInt`, and explicit JS FFI / public export / memory /
//! aggregate boundaries convert seamlessly between `(lo, hi)` and canonical 64-bit `BigInt`.

mod analyze;
mod arith;
mod arrays;
mod bitwise;
mod carriers;
mod helpers;
mod null_niche;
#[cfg(test)]
mod tests;

use rcgjs_object::jir::types::{TypeId, TypeKind, TypeTable};

pub(super) use analyze::{analyze_i64_function, FusedDivRemRole, I64FuncAnalysis};
pub use arith::{
    add_pair, cmp_pair, div_rem_both_pair, div_rem_pair, mul_pair, neg_pair, saturating_pair,
    sub_pair, three_way_ordering, with_overflow_pair,
};
pub(super) use arrays::{
    emit_assign_typed_array_pair, emit_parallel_scalar_assigns, emit_unpack_bigint_array_to_slots,
    emit_unpack_bigint_array_to_typed_arrays, DynElemPtrInit, PairArrayAnalysis,
    PairArrayElemIndex, PairArrayElemPtr, PairArrayInfo, PairArrayRoot, PairArrayStorage,
};
pub use bitwise::{
    bit_count_intrinsic, bit_not_pair, bit_permute_pair, bitwise_pair, rotate_pair, shl_pair,
    shr_pair,
};
pub use carriers::{
    bits_pair_to_f64, bytes_expr_to_i64_pair, cast_to_i64_pair, const_i32, emit_assign_pair,
    f64_to_bits_pair, float_to_i64_pair, i64_pair_to_bytes_expr, i64_pair_to_float, is_trivial,
    literal_pair, materialize, materialize_pair, pack_8_bytes, pack_bigint, pair_names,
    unpack_bigint_exprs,
};
pub use helpers::{
    needed_helper_items, HELPER_BITS_TO_F64, HELPER_DIV, HELPER_DIVREM, HELPER_F2I,
    HELPER_F64_TO_BITS, HELPER_HI, HELPER_I64_F32, HELPER_MUL, HELPER_MUL_OVF, HELPER_NAMES,
    HELPER_OVF, HELPER_RH, HELPER_RL, HELPER_SDIV, HELPER_SDIVREM, HELPER_SREM, HELPER_U64_F32,
    HELPER_UDIV, HELPER_UDIVREM, HELPER_UREM,
};
pub use null_niche::{
    null_niche_i64_info, null_niche_or_expr, pack_null_niche_i64, pack_null_niche_i64_stmts,
    unpack_null_niche_i64_stmts, NullNicheI64Info,
};

#[cfg_attr(
    not(test),
    expect(
        unused_imports,
        reason = "zero-cost carrier types and standalone helper preamble re-exported for unit tests and module API"
    )
)]
pub use carriers::{BigIntExpr, I64PairExpr, Int32Expr};
#[cfg_attr(
    not(test),
    expect(
        unused_imports,
        reason = "standalone helper preamble re-exported for unit-test harnesses"
    )
)]
pub use helpers::helper_preamble_js;

#[expect(
    unused_imports,
    reason = "preserved i64_pair internal analysis types re-exported at module root"
)]
pub(super) use analyze::FusedDivRemFirst;
#[expect(
    unused_imports,
    reason = "preserved i64_pair API re-exports for lowering extensions and helper metadata"
)]
pub use arith::three_way_sign_expr;
#[expect(
    unused_imports,
    reason = "preserved i64_pair API re-exports for lowering extensions and helper metadata"
)]
pub use carriers::{emit_assign_pair_typed, emit_unpack_bigint};
#[expect(
    unused_imports,
    reason = "preserved i64_pair API re-exports for lowering extensions and helper metadata"
)]
pub use helpers::{HELPER_F64_VIEW, HELPER_I32_VIEW};
#[expect(
    unused_imports,
    reason = "preserved i64_pair internal analysis types re-exported at module root"
)]
pub(super) use null_niche::NullNicheI64Analysis;

/// Returns `Some(signed)` if `ty` peels to a 64-bit integer (`i64` or `u64`), `None` otherwise
/// (including `i128` / `u128`, smaller integers, enums, structs, etc.).
pub fn i64_signedness(table: &TypeTable, ty: TypeId) -> Option<bool> {
    if let Some((signed, 64)) = table.int_info(ty) {
        return Some(signed);
    }
    match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Integer {
            signed,
            width: rcgjs_object::jir::types::IntWidth::W64,
        }) => Some(*signed),
        _ => None,
    }
}

/// Whether `ty` is lowered as a signed-`Int32` `(lo, hi)` pair inside JIR functions.
pub fn is_i64(table: &TypeTable, ty: TypeId) -> bool {
    i64_signedness(table, ty).is_some()
}
