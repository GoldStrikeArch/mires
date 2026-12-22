//! Derive JavaScript values from the active type table. Specialization can
//! change a type's representation without changing its Rust identity.

mod classify;
mod clone;
mod clone_helpers;
mod enum_repr;
mod integers;
mod product;
mod zero;

#[cfg(test)]
mod tests;

use std::collections::BTreeSet;

use mires_object::jir::types::{TypeId, TypeKind, TypeTable};

pub(super) use classify::field_key_name;
pub use classify::{
    align_of, can_omit_zst_struct_fields, compares_by_value, define_proto_prop, field_expr,
    float_bits, is_bool, is_char, is_const_str_ptr, is_mut_str_ptr, is_mutable_ptr, is_pointer,
    is_raw, is_slot, is_slot_pointee, is_str, is_u8, is_uninhabited, key_name, kind, pointee_of,
    size_of, strip_zst_struct_fields,
};

pub(super) use clone::clone_expr_with_flat_plans;
pub use clone::{clone_expr, ClonePolicy, CLONE_PARAM};
#[cfg(test)]
pub use clone::{clone_expr_with_pod_flat, clone_expr_with_policy};

pub use clone_helpers::{
    all_large_enum_clone_helper_names, needed_enum_clone_lowerings_for_table,
    LARGE_ENUM_CLONE_PREFIX,
};
#[cfg(test)]
pub use clone_helpers::{
    clone_helper_name, large_enum_clone_helper_name, needed_enum_clone_lowerings,
    needed_enum_clone_lowerings_with_pod_flat, type_needs_clone_helper,
};

#[cfg(test)]
pub use enum_repr::{discriminant_literal, is_pure_float_enum_key};
pub use enum_repr::{
    discriminant_literal_for, discriminant_number_for, enum_value, enum_variants,
    err_box_ctor_expr, niche_none_expr, niche_variant, niche_variant_tags, niche_width,
    pad_uniform_int_tag_expr, sentinel_none_expr, tag_expr, tag_literal, uniform_int_tag_keys,
    uniform_int_tag_pad_expr, variant_name, variant_tag, variant_with_logical_discr, OrderingExprs,
    TAG, UNIFORM_INT_TAG_MAX_KEYS,
};

pub use integers::{
    int_literal, mask, mask_ty, resign, signed_literal, simplify_i32_wrap, simplify_u32_wrap,
    strip_32bit_wrap, wide_int_literal,
};

pub use product::{
    niche_payload_canonical_value, niche_payload_keys, niche_payload_lane_may_hold_object,
    niche_payload_lanes, niche_payload_value, product_node_lane_may_hold_object,
    recursive_product_keys, recursive_product_lanes, recursive_product_value,
    tagged_lane_may_hold_object, tagged_product_keys, tagged_product_lanes, tagged_product_value,
};

pub use zero::{empty_native_vec_expr_for_heap, fresh_container, zero_value_for_heap};
#[cfg(test)]
pub use zero::{
    fresh_container_for, fresh_container_for_with_plans, fresh_container_for_with_pod_flat,
    uninit_with_plans, uninit_with_pod_flat, zero_value, zero_value_for_heap_plan_with_plans,
    zero_value_for_heap_with_pod_flat,
};
pub(super) use zero::{
    fresh_container_for_with_flat_plans, uninit_with_flat_plans,
    zero_value_for_heap_plan_with_flat_plans,
};

/// Bundled whole-program flat-layout plans threaded through clone, container, uninit, and zero
/// synthesizers in `value.rs`.
#[derive(Clone, Copy, Default)]
pub(super) struct FlatPlans<'a> {
    pub(super) pod_flat: Option<&'a crate::plan::pod_flat::PodFlatPlan>,
    pub(super) flat_i64_array: Option<&'a crate::plan::flat_i64_array::FlatI64ArrayPlan>,
    pub(super) split_i64_fields: Option<&'a BTreeSet<(TypeId, u32)>>,
    pub(super) soa: Option<&'a crate::plan::soa_vec::SoaPlan>,
    pub(super) native_map_iters: Option<&'a BTreeSet<TypeId>>,
}

impl<'a> FlatPlans<'a> {
    #[inline]
    fn is_split_i64_field(self, peeled_struct_ty: TypeId, field_idx: u32) -> bool {
        self.split_i64_fields
            .is_some_and(|set| set.contains(&(peeled_struct_ty, field_idx)))
    }

    #[inline]
    fn soa_array_layout(
        self,
        table: &TypeTable,
        ty: TypeId,
    ) -> Option<(&'a crate::plan::soa_vec::SoaLayout, u64)> {
        let soa = self.soa.filter(|s| !s.is_empty())?;
        match kind(table, table.peeled(ty)) {
            Some(TypeKind::Array { element, length }) if *length > 0 => {
                Some((soa.get(table, *element)?, *length))
            }
            _ => None,
        }
    }
}
