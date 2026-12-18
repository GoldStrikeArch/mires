//! Operators, casts, aggregates, discriminants, and pointer coercions that require no vtable name.

mod aggregate;
mod binary;
mod cast;
mod discriminant;
mod int32_analysis;
#[cfg(test)]
mod tests;

pub(super) use aggregate::{is_typed_array_zero_elem, typed_array_ctor};
pub use binary::{BinaryArgs, U32Norm};
#[cfg(test)]
pub(super) use int32_analysis::int32_only_values;
pub(super) use int32_analysis::{
    carried_overflow_pairs, compute_u32_reprs, CarriedPair, LocalU32TypedArrays, U32ReprInputs,
};
