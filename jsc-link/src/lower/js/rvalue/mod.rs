//! Operators, casts, aggregates, discriminants, and pointer coercions that require no vtable name.

mod aggregate;
mod binary;
mod cast;
mod discriminant;
mod int32_analysis;
#[cfg(test)]
mod tests;

pub(super) use aggregate::typed_array_ctor;
pub use binary::{BinaryArgs, U32Norm};
pub(super) use int32_analysis::{
    carried_overflow_pairs, int32_only_values, strict_i32_u32_values, CarriedPair,
};
