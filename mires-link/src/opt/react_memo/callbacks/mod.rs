//! Pass 5.3: Whole-program verified event-only `Callback` stabilization and private cache discovery.

mod audit;
mod helpers;
mod inner_cache;
mod private_cache;
mod stabilize;

pub(super) use helpers::{
    is_callable_box_payload, is_direct_react_element_objlit, is_fresh_detached_array_val,
    is_intrinsic_react_element_objlit, is_js_arg_prop_get, is_new_js_map_call, js_arg_method_name,
    objlit_stores_val_only_in_dom_event_props, static_str_of, static_tag_str_of,
    unique_block_param_arg, unique_cell_store_val, unwrap_trivial_value,
};
pub(super) use inner_cache::{
    collect_local_slot_array_aliases, is_entry_inner_cache_helper_call,
    is_retrieved_sub_cache_slot, verify_entry_stored_only_in_private_cache, InnerCacheCaller,
};
pub(super) use private_cache::{
    analyze_private_cache_slot, discover_indirect_private_caches, PrivateCacheIndex,
    PrivateCacheOwnerCtx,
};
pub(super) use stabilize::{
    is_pure_box_new_wrapper, stabilize_event_only_callbacks_with_counts_cached, CallbackCacheCtx,
};
