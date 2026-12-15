//! 128-bit integer (`i128` / `u128`) scalar 4-limb lowering to signed 32-bit `Int32` lanes.
//!
//! Inside optimized JIR functions, eligible 128-bit integer SSA values participating in
//! arithmetic, bitwise, shift/rotate, comparison, byte-transmute, or overflow operations are
//! lowered as four normalized signed `Int32` JavaScript expressions `[l0, l1, l2, l3]` in
//! little-endian order (where `l_k` holds bits `32*k .. 32*(k+1)` signed via `| 0`). Keeping all
//! four lanes in signed `Int32` eliminates `BigInt` heap allocations on hot 128-bit kernels while
//! ABI/memory boundaries convert seamlessly between `[l0, l1, l2, l3]` and canonical 128-bit
//! `BigInt`.

mod analyze;
mod arith;
mod bitwise;
mod carriers;
#[cfg(test)]
mod tests;

use mires_object::jir::types::{IntWidth, TypeId, TypeKind, TypeTable};
use mires_object::opts::{Opts, Profile};

pub(super) use analyze::{analyze_i128_function, const_u128_from_tree, I128FuncAnalysis};
pub use arith::{
    add_limbs, cmp_limbs, min_max_limbs, mul_limbs, mul_limbs_values, neg_limbs, saturating_limbs,
    sub_limbs, three_way_ordering_limbs, with_overflow_limbs,
};
pub use bitwise::{
    bit_count_intrinsic_limbs, bit_not_limbs, bit_permute_limbs, bitwise_limbs,
    bytes_expr_to_i128_limbs_with, i128_limbs_to_bytes_expr, pack_16_bytes_with, rotate_limbs,
    shl_limbs, shr_limbs,
};
pub use carriers::{
    emit_assign_limbs, limb_names, literal_limbs, materialize_limbs, pack_bigint,
    unpack_bigint_exprs, unpack_bigint_stmts, I128LimbsExpr,
};

/// Returns `Some(signed)` if `ty` peels to a 128-bit integer (`i128` or `u128`), `None` otherwise.
pub fn i128_signedness(table: &TypeTable, ty: TypeId) -> Option<bool> {
    if let Some((signed, 128)) = table.int_info(ty) {
        return Some(signed);
    }
    match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Integer {
            signed,
            width: IntWidth::W128,
        }) => Some(*signed),
        _ => None,
    }
}

/// Whether `ty` is a 128-bit integer (`i128` or `u128` or a transparent wrapper around one).
pub fn is_i128(table: &TypeTable, ty: TypeId) -> bool {
    i128_signedness(table, ty).is_some()
}

/// Whether 128-bit 4-limb lowering is enabled for `opts`.
///
/// Requires optimization (`js-opt=on`), `PassGroup::I64Pair` not disabled via `MIRES_DISABLE_PASSES`,
/// and a non-`ReleaseSize` profile so unoptimized debug codegen and code-size profiles keep
/// compact canonical `BigInt` expressions.
pub fn i128_limbs_enabled(opts: &Opts) -> bool {
    let cfg = crate::opt::pass_config::PassConfig::from_opts(opts);
    cfg.is_optimized()
        && cfg.group_enabled(crate::opt::pass_config::PassGroup::I64Pair)
        && opts.profile != Some(Profile::ReleaseSize)
}
