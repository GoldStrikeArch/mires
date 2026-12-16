//! Whole-program link-time enum representation specialization (`EnumRepr::NullNiche` and
//! `EnumRepr::IntTag`) under `OptimizerMode::On`.
//!
//! Runs BEFORE Phase A (`ssa::lower` / `build_funcs`) so SSA cell boxing, `SetDiscriminant`,
//! `needs_clone`, `fresh_container`, and `PointerForm::Thin -> Slot` all observe one consistent
//! `TypeTable` across the entire program — without requiring a sysroot rebuild or bumping
//! `JIR_SCHEMA`.
//!
//! # Soundness Guarantees
//! - Every enum type crossing a JS/host/FFI/export/import/DTS/C-ABI boundary, an unlowered
//!   `static`, a non-offered (fallback) item, or an explicit retry exclusion keeps its baseline
//!   `EnumRepr::Tag` representation (per-`TypeId`, never string-name poisoning).
//! - `mires.map.*` (`mires-js` `HashMap` / `HashSet`) markers are exempted from boundary
//!   exclusion because `mires-link/src/lower/js/host.rs` emits them through `value::enum_value`
//!   and `mires-js::HashMap` stores indirect `MapEntry<V>` cells. If a legacy prebuilt crate
//!   ever stores an enum directly inside a host `Map` (without `MapEntry`), that inner stored
//!   enum is excluded so its `PointerForm::Thin` assumption stays intact. When a
//!   `BoundaryKind::HostHashMap` (`mires_js::collections::HashMap<K, V>`) itself crosses a
//!   boundary (e.g. `#[js_export]`), `MapEntry<V>`'s `Option<V>` is excluded across all CGUs so
//!   cross-CGU JS→Rust boundary marshaling fallback (`{ TAG: "Some", _0: v }`) stays sound while
//!   internal non-exported host maps keep full niche/`IntTag` optimization.
//! - `EnumRepr::NullNiche` (`None => null`, `Some(x) => x`) is selected bottom-up ONLY when:
//!   1. The enum has 2 inhabited variants: one all-ZST-field `none_variant` and one `some_variant`
//!      whose sole non-ZST payload field `T` is at field index `0` (trailing ZST sibling fields
//!      such as `PhantomData` are allowed).
//!   2. `may_inhabit_null(T)` is false across every transparent / `Pattern` wrapper layer
//!      (rejecting `PinnedBoundary != None`, host-boundary transparent wrappers, `Opaque`/
//!      `Foreign`/`Never`, and any inner `NullNiche` enum such as `Option<Option<T>>`).
//! - Any non-excluded internal enum whose variants all carry only ZST fields (e.g. `Option<()>`,
//!   `Result<(), fmt::Error>`) is promoted to `EnumRepr::IntTag { fieldless: true }` (`0 | 1`).
//! - All remaining non-excluded internal `EnumRepr::Tag` enums become `EnumRepr::IntTag`
//!   (`0, 1, 2, ...`).

mod analyze;
mod apply;
pub mod partition_facts;
mod scan;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use mires_object::jir::semantic::TypeId;
use mires_object::jir::types::{SpecializedEnumRepr, TransparentField};

use crate::analysis::type_escape::{build_global_type_map, TypeEscapeAudit, TypeEscapeFlags};
use crate::item::{JsName, LinkItem};
use crate::opts::Opts;
use crate::plan::names::synthesized_static_item;

use self::analyze::{select_enum_reprs, select_newtype_erasures};
use self::apply::{apply_newtype_erasures_to_global, rewrite_shared_interns};
use self::scan::{
    apply_global_descriptor_pins, collect_table_enum_key_shapes, collect_table_map_entry_options,
    exclude_boundary_host_hashmap_entry_options_from_facts, propagate_closure_seeds,
    scan_items_chunk, RawScanOutput, ScanSharedCtx,
};

pub(crate) use self::apply::reapply_newtype_const_trees;
pub(crate) use self::scan::is_representation_opaque_runtime;

/// Outcome of link-time enum representation specialization, single-non-ZST-field newtype erasure,
/// deep-immutability analysis for `IntTag` enums, and signed-`Int32` Smi `u32` struct field
/// analysis.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct EnumReprPlan {
    pub decisions: BTreeMap<TypeId, SpecializedEnumRepr>,
    /// Internal single-non-ZST-field newtype structs (e.g. `Rc<T>`, `Arc<T>`, user newtypes)
    /// promoted to transparent wrappers over their offset-0 sole non-ZST field.
    pub newtype_erasures: BTreeMap<TypeId, TransparentField>,
    /// Internal `>=2`-variant `IntTag { fieldless: false }` enums proven deeply immutable across
    /// the whole program (`needs_clone = false`, enabling shared fieldless singletons in JS).
    pub immutable_int_tag_enums: BTreeSet<TypeId>,
    /// Collision-free module-scope sentinel binding (`const $sn = {};`) allocated when
    /// `opts.chunks.is_empty()` and at least one [`EnumRepr::SentinelNiche`] enum is selected.
    pub sentinel_none: Option<JsName>,
    /// Collision-free module-scope constructor (`function $er(e) { this._0 = e; }`) allocated when
    /// `opts.chunks.is_empty()` and at least one [`EnumRepr::ErrBox`] enum is selected.
    pub err_box_ctor: Option<JsName>,
    /// `(peeled_struct_ty, field_idx)` pairs for internal multi-field structs whose plain `u32`
    /// fields never escape by reference/raw-pointer/transmute/static/JS-boundary and can therefore
    /// be stored as signed `Int32` (`-2^31..=2^31-1`) so V8 keeps them as Smi instead of
    /// boxing `u32::MAX` (`4294967295`) into a `HeapNumber` `Double` field.
    pub smi_u32_fields: BTreeSet<(TypeId, u32)>,
    /// `(peeled_struct_ty, field_idx)` pairs for internal structs whose plain `i64`/`u64` fields
    /// are split into `(f$lo, f$hi)` signed-`Int32` properties on the JS struct object.
    pub split_i64_fields: BTreeSet<(TypeId, u32)>,
}

impl EnumReprPlan {
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.decisions.is_empty()
            && self.newtype_erasures.is_empty()
            && self.immutable_int_tag_enums.is_empty()
            && self.sentinel_none.is_none()
            && self.err_box_ctor.is_none()
            && self.smi_u32_fields.is_empty()
            && self.split_i64_fields.is_empty()
    }

    /// Number of enums specialized to [`SpecializedEnumRepr::SentinelNiche`].
    pub fn sentinel_niche_count(&self) -> usize {
        self.decisions
            .values()
            .filter(|r| matches!(r, SpecializedEnumRepr::SentinelNiche { .. }))
            .count()
    }

    /// Number of enums specialized to [`SpecializedEnumRepr::ErrBox`].
    pub fn err_box_count(&self) -> usize {
        self.decisions
            .values()
            .filter(|r| matches!(r, SpecializedEnumRepr::ErrBox { .. }))
            .count()
    }

    /// Whether any synthesized module-scope sentinel or enum constructor item is active.
    pub fn has_synthesized_items(&self) -> bool {
        self.sentinel_none.is_some() || self.err_box_ctor.is_some()
    }

    /// All synthesized module-scope item names (`$sn`, `$er`) currently active.
    pub fn synthesized_item_names(&self) -> Vec<&JsName> {
        let mut out = Vec::new();
        if let Some(name) = self.sentinel_none.as_ref() {
            out.push(name);
        }
        if let Some(name) = self.err_box_ctor.as_ref() {
            out.push(name);
        }
        out
    }

    /// Synthesized module-scope sentinel item (`const $sn = {};`) when [`EnumRepr::SentinelNiche`]
    /// is active; empty otherwise.
    pub fn sentinel_items(&self) -> Vec<LinkItem> {
        let Some(name) = self.sentinel_none.clone() else {
            return Vec::new();
        };
        let js = format!("\nconst {} = {{}};\n", name.as_str());
        vec![synthesized_static_item(
            name,
            js,
            "enum SentinelNiche none sentinel",
        )]
    }

    /// All synthesized module-scope items (`$sn`, `$er`) required by this plan.
    pub fn synthesized_items(&self) -> Vec<LinkItem> {
        let mut items = self.sentinel_items();
        if let Some(name) = self.err_box_ctor.clone() {
            let js = format!("\nfunction {}(e) {{ this._0 = e; }}\n", name.as_str());
            items.push(synthesized_static_item(name, js, "enum ErrBox constructor"));
        }
        items
    }
}

/// Specializes internal enums across all live items' `TypeTable`s under `OptimizerMode::On`.
pub fn specialize_table(
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    offered: &[JsName],
    extra_excluded: &BTreeSet<TypeId>,
    opts: &Opts,
) -> EnumReprPlan {
    if !opts.is_optimized() {
        return EnumReprPlan::default();
    }

    let mut global_types = build_global_type_map(table);
    let (audit, cast_pairs, mut smi_u32_fields, mut split_i64_fields) = {
        let ctx = ScanSharedCtx::new(table, offered, &global_types, opts);
        let live_set: BTreeSet<&str> = reachable.iter().map(JsName::as_str).collect();
        let live_items: Vec<&LinkItem> = table
            .values()
            .filter(|item| live_set.contains(item.name.as_str()))
            .collect();
        let workers = crate::par::num_threads();
        let mut merged = if live_items.len() > 256 && workers > 1 {
            let n_chunks = (workers * 4).clamp(1, live_items.len());
            let chunk_size = live_items.len().div_ceil(n_chunks).max(1);
            let chunks: Vec<&[&LinkItem]> = live_items.chunks(chunk_size).collect();
            let partials = crate::par::map(&chunks, |chunk| scan_items_chunk(&ctx, chunk));
            let mut acc = RawScanOutput::default();
            for partial in partials {
                acc.merge(partial);
            }
            acc
        } else {
            scan_items_chunk(&ctx, &live_items)
        };

        let mut audit = TypeEscapeAudit::default();
        for &ty in extra_excluded {
            merged
                .closure_seeds
                .entry(ty)
                .or_default()
                .insert(TypeEscapeFlags::UNLOWERED_REF);
        }
        apply_global_descriptor_pins(&global_types, &mut audit);
        for (ty, flags) in merged.direct_flags {
            audit.mark_direct(ty, flags);
        }
        propagate_closure_seeds(
            &global_types,
            &merged.fn_sig_edges,
            &merged.closure_seeds,
            &mut audit,
        );
        let map_entry_options = collect_table_map_entry_options(table);
        exclude_boundary_host_hashmap_entry_options_from_facts(
            &global_types,
            &map_entry_options,
            &mut audit,
        );
        let smi_u32_fields = merged.smi.select(&global_types, &audit);
        let split_i64_fields = if crate::opt::pass_config::PassConfig::from_opts(opts)
            .group_enabled(crate::opt::pass_config::PassGroup::I64Pair)
        {
            merged.smi.select_split_i64_fields(&global_types, &audit)
        } else {
            BTreeSet::new()
        };
        (audit, merged.cast_pairs, smi_u32_fields, split_i64_fields)
    };

    // Erase eligible single-non-ZST-field newtypes BEFORE enum niche selection so `Option<Wrap>`
    // sees the exact inner payload type and preserves niche / `SentinelNiche` soundness.
    let newtype_erasures = select_newtype_erasures(&global_types, &audit, &cast_pairs);
    if !newtype_erasures.is_empty() {
        apply_newtype_erasures_to_global(&mut global_types, &newtype_erasures);
        smi_u32_fields.retain(|(ty, _)| !newtype_erasures.contains_key(ty));
        split_i64_fields.retain(|(ty, _)| !newtype_erasures.contains_key(ty));
    }

    let enum_key_shapes = collect_table_enum_key_shapes(table);
    let mut plan = select_enum_reprs(table, &global_types, &audit, &enum_key_shapes, opts);
    plan.newtype_erasures = newtype_erasures;
    plan.smi_u32_fields = smi_u32_fields;
    plan.split_i64_fields = split_i64_fields;

    if !plan.decisions.is_empty()
        || !plan.newtype_erasures.is_empty()
        || !plan.immutable_int_tag_enums.is_empty()
        || plan.has_synthesized_items()
    {
        rewrite_shared_interns(table, reachable, &plan);
    }
    plan
}
