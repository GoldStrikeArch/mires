//! Whole-program link-time enum representation specialization (`EnumRepr::NullNiche` and
//! `EnumRepr::IntTag`) under `OptimizerMode::On`.
//!
//! Runs BEFORE Phase A (`ssa::lower` / `build_funcs`) so SSA cell boxing, `SetDiscriminant`,
//! `needs_clone`, `fresh_container`, and `PointerForm::Thin -> Slot` all observe one consistent
//! `TypeTable` across the entire program — without requiring a sysroot rebuild or bumping
//! `JIR_SCHEMA`.
//!
//! # Soundness Guarantees
//! - Every enum type crossing a JS/host/FFI/export/import/DTS/C-ABI boundary, a v1-emitted
//!   `static`, a non-offered (v1 fallback) item, or an explicit retry exclusion keeps its
//!   baseline `EnumRepr::Tag` representation (per-`TypeId`, never string-name poisoning).
//! - `rcgjs.map.*` (`mires-js` `HashMap` / `HashSet`) markers are exempted from boundary
//!   exclusion because `jsc-link/src/lower/js/host.rs` emits them through `value::enum_value`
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

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::semantic::{
    BlockId, Body, BodySemantic, BorrowKind, Call, CallSemantic, Callee, CastKind, ConstTree,
    Constant, DropGlue, FnBody, GlobalReference, HostPayload, ItemId, LocalId, Operand,
    OperandKind, Place, Projection, Rvalue, Statement, StatementKind, StaticRef, StaticStep,
    Terminator, TypeId, Unwind,
};
use rcgjs_object::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, FieldDescriptor, FieldKey, IteratorIdentity, NominalAbi,
    PinnedBoundary, PointerForm, SpecializedEnumRepr, TransparentField, TypeDescriptor, TypeKind,
    TypeTable, WireEnumRepr,
};
use rcgjs_object::object::ItemKind;

use crate::analysis::type_escape::{
    build_global_type_map, build_global_type_map_from_interns, descriptor_escape_flags,
    is_js_boundary_item, lookup_desc, peel_global, transparent_step, visit_type_closure,
    InternsKey, TypeCycleGuard, TypeEscapeAudit, TypeEscapeFlags,
};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::opts::{OptimizerPass, Opts};

use super::names::{synthesized_static_item, NamePool};
use super::smi_fields::{SmiFuncScanner, SmiScanState};

/// Whether `callee` is a pure representation-opaque sysroot runtime helper (memory/pointer/alloc/
/// string/byte/NativeVec primitive) that never inspects `.TAG` or struct field names and never
/// exposes Rust values across the JS host boundary.
///
/// Delegates to the canonical single-source registry in
/// [`jsc_runtime::rt_helper::is_repr_opaque_sysroot_member`].
pub(crate) fn is_representation_opaque_runtime(callee: &Callee, interns: &Interns) -> bool {
    let Callee::Runtime {
        member,
        sysroot: true,
    } = callee
    else {
        return false;
    };
    interns
        .str(*member)
        .is_some_and(jsc_runtime::rt_helper::is_repr_opaque_sysroot_member)
}

/// Outcome of link-time enum representation specialization, single-non-ZST-field newtype erasure,
/// deep-immutability analysis for `IntTag` enums, and signed-`Int32` Smi `u32` struct field
/// analysis.
#[derive(Clone, Debug, Default)]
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
    /// `(peeled_struct_ty, field_idx)` pairs for internal multi-field structs whose plain `u32`
    /// fields never escape by reference/raw-pointer/transmute/static/JS-boundary and can therefore
    /// be stored as signed `Int32` (`-2^31..=2^31-1`) so V8 keeps them as Smi instead of
    /// boxing `u32::MAX` (`4294967295`) into a `HeapNumber` `Double` field.
    pub smi_u32_fields: BTreeSet<(TypeId, u32)>,
}

impl EnumReprPlan {
    pub fn is_empty(&self) -> bool {
        self.decisions.is_empty()
            && self.newtype_erasures.is_empty()
            && self.immutable_int_tag_enums.is_empty()
            && self.smi_u32_fields.is_empty()
    }

    /// Number of enums specialized to [`SpecializedEnumRepr::SentinelNiche`].
    pub fn sentinel_niche_count(&self) -> usize {
        self.decisions
            .values()
            .filter(|r| matches!(r, SpecializedEnumRepr::SentinelNiche { .. }))
            .count()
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
}

/// Move-consumed rollback token holding original `Body`s for items whose `ConstTree` constants
/// were rewritten in place by link-time newtype erasure.
#[derive(Clone, Debug, Default)]
pub struct EnumUndoSnapshot {
    bodies: Vec<(JsName, Body)>,
}

impl EnumUndoSnapshot {
    /// Restores all recorded pre-specialization `Body`s back into `table`, consuming the token so
    /// a rollback snapshot cannot be replayed twice.
    pub fn restore(self, table: &mut BTreeMap<JsName, LinkItem>) {
        for (name, body) in self.bodies {
            if let Some(item) = table.get_mut(&name) {
                let _ = item.jir.replace_body(body);
            }
        }
    }
}

/// Complete output of link-time enum/newtype specialization: the computed [`EnumReprPlan`] paired
/// with its [`EnumUndoSnapshot`] rollback token.
#[derive(Clone, Debug, Default)]
pub struct EnumSpecialization {
    pub plan: EnumReprPlan,
    pub undo: EnumUndoSnapshot,
}

/// Collects all `TypeId`s reachable from an item's JIR signature using externally supplied
/// unspecialized `Interns` handles, without requiring `table` to be mutated or restored first.
pub fn collect_item_signature_types_from_interns<'a>(
    table: &BTreeMap<JsName, LinkItem>,
    interns_for: impl Fn(&JsName) -> Option<&'a Interns>,
    all_interns: impl IntoIterator<Item = &'a Interns>,
    names: &[JsName],
    out: &mut BTreeSet<TypeId>,
) {
    let global_types = build_global_type_map_from_interns(all_interns);
    let mut visited = BTreeSet::new();
    for name in names {
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(body) = item.jir.body() else {
            continue;
        };
        let Some(interns) = interns_for(name) else {
            continue;
        };
        match body {
            Body::Function(fn_body) => {
                for &input in &fn_body.signature.arguments {
                    visit_type_closure(input, interns, &global_types, out, &mut visited);
                }
                visit_type_closure(
                    fn_body.signature.result,
                    interns,
                    &global_types,
                    out,
                    &mut visited,
                );
            }
            Body::Static(static_body) => {
                visit_type_closure(static_body.ty, interns, &global_types, out, &mut visited);
            }
            Body::Vtable(vtable) => {
                visit_type_closure(vtable.concrete, interns, &global_types, out, &mut visited);
            }
        }
    }
}

/// Collects all `TypeId`s reachable from an item's JIR signature (used to exclude declined items'
/// types on retry so v1 fallback items never disagree with JIR items).
pub fn collect_item_signature_types(
    table: &BTreeMap<JsName, LinkItem>,
    names: &[JsName],
    out: &mut BTreeSet<TypeId>,
) {
    collect_item_signature_types_from_interns(
        table,
        |name| table.get(name).and_then(|item| item.jir.interns()),
        table.values().filter_map(|item| item.jir.interns()),
        names,
        out,
    );
}

/// Specializes internal enums across all live items' `TypeTable`s under `OptimizerMode::On`.
#[cfg(test)]
pub fn specialize_table(
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    offered: &[JsName],
    extra_excluded: &BTreeSet<TypeId>,
    opts: &Opts,
) -> EnumReprPlan {
    specialize_table_with_undo(table, reachable, offered, extra_excluded, opts, false).plan
}

/// Like [`specialize_table`], returning [`EnumSpecialization`] with an [`EnumUndoSnapshot`]
/// rollback token capturing original `Body`s rewritten in place by newtype erasure when
/// `record_undo` is `true`.
pub fn specialize_table_with_undo(
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    offered: &[JsName],
    extra_excluded: &BTreeSet<TypeId>,
    opts: &Opts,
    record_undo: bool,
) -> EnumSpecialization {
    if !opts.is_optimized() {
        return EnumSpecialization::default();
    }

    let mut global_types = build_global_type_map(table);
    let (audit, cast_pairs, mut smi_u32_fields) = {
        let mut scanner =
            EnumBoundaryScanner::new(table, offered, extra_excluded, &global_types, opts);
        let mut smi = SmiScanState::default();
        let live_set: BTreeSet<&str> = reachable.iter().map(JsName::as_str).collect();
        scanner.scan_live_items(&live_set, &mut smi);
        scanner.exclude_boundary_host_hashmap_entry_options();
        let smi_u32_fields = smi.select(&global_types, &scanner.audit);
        (scanner.audit, scanner.cast_pairs, smi_u32_fields)
    };

    // Erase eligible single-non-ZST-field newtypes BEFORE enum niche selection so `Option<Wrap>`
    // sees the exact inner payload type and preserves niche / `SentinelNiche` soundness.
    let newtype_erasures = select_newtype_erasures(&global_types, &audit, &cast_pairs);
    if !newtype_erasures.is_empty() {
        apply_newtype_erasures_to_global(&mut global_types, &newtype_erasures);
        smi_u32_fields.retain(|(ty, _)| !newtype_erasures.contains_key(ty));
    }

    let mut plan = select_enum_reprs(table, &global_types, &audit, opts);
    plan.newtype_erasures = newtype_erasures;
    plan.smi_u32_fields = smi_u32_fields;

    let undo = if !plan.decisions.is_empty()
        || !plan.newtype_erasures.is_empty()
        || !plan.immutable_int_tag_enums.is_empty()
    {
        rewrite_shared_interns(table, reachable, &plan, record_undo)
    } else {
        EnumUndoSnapshot::default()
    };
    EnumSpecialization { plan, undo }
}

/// Scans every live item's descriptors, signatures, and reachable MIR blocks to record boundary
/// enum exclusions, host-boundary types, newtype exclusions, deep-immutability disqualifications,
/// and `smi_u32_fields` disqualifications.
struct EnumBoundaryScanner<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    offered_set: BTreeSet<&'a str>,
    items_by_id: BTreeMap<ItemId, &'a str>,
    drop_glue_by_ty: BTreeMap<TypeId, &'a str>,
    global_types: &'a BTreeMap<TypeId, TypeDescriptor>,
    opts: &'a Opts,
    audit: TypeEscapeAudit,
    cast_pairs: Vec<(TypeId, TypeId)>,
}

impl<'a> EnumBoundaryScanner<'a> {
    fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        offered: &'a [JsName],
        extra_excluded: &BTreeSet<TypeId>,
        global_types: &'a BTreeMap<TypeId, TypeDescriptor>,
        opts: &'a Opts,
    ) -> Self {
        let offered_set: BTreeSet<&'a str> = offered.iter().map(JsName::as_str).collect();
        let items_by_id: BTreeMap<ItemId, &'a str> = table
            .values()
            .filter_map(|item| {
                let id = item
                    .jir
                    .summary()
                    .and_then(|s| s.key.item)
                    .or_else(|| item.jir.body().map(Body::item))?;
                Some((id, item.name.as_str()))
            })
            .collect();
        let drop_glue_by_ty: BTreeMap<TypeId, &'a str> = table
            .values()
            .filter_map(|item| {
                let body = item.jir.body()?;
                let Some(BodySemantic::DropGlue { ty, .. }) = body.semantic() else {
                    return None;
                };
                Some((peel_global(ty, global_types), item.name.as_str()))
            })
            .collect();

        let mut audit = TypeEscapeAudit::default();
        for &ty in extra_excluded {
            audit.mark_closure_global(ty, TypeEscapeFlags::UNLOWERED_REF, global_types);
        }

        // Protect any struct that appears as a field of a compiler-recognized container,
        // boundary kind, or iterator struct (e.g. `RawVec`, `RawVecInner`, `MapEntry`) so
        // hardcoded lowering paths never lose expected field names. Do NOT walk variant payload
        // fields of generic boundary enums (`BoundaryKind::Option` / `Result`), whose payloads
        // are arbitrary user/stdlib types (such as `Rc<T>`, `Arc<T>`, user newtypes) that
        // lowering never opens by hardcoded struct field names.
        for desc in global_types.values() {
            if desc.candidate().is_special_repr()
                || desc.boundary_kind() != BoundaryKind::None
                || desc.iterator() != IteratorIdentity::None
            {
                audit.mark_direct(desc.id, TypeEscapeFlags::NEWTYPE_PINNED);
                if let TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } = &desc.kind
                {
                    for field in &desc.js.fields {
                        audit.mark_direct(field.ty, TypeEscapeFlags::NEWTYPE_PINNED);
                        audit.mark_direct(
                            peel_global(field.ty, global_types),
                            TypeEscapeFlags::NEWTYPE_PINNED,
                        );
                    }
                    for f in fields {
                        audit.mark_direct(f.ty, TypeEscapeFlags::NEWTYPE_PINNED);
                        audit.mark_direct(
                            peel_global(f.ty, global_types),
                            TypeEscapeFlags::NEWTYPE_PINNED,
                        );
                    }
                }
            }
        }

        Self {
            table,
            offered_set,
            items_by_id,
            drop_glue_by_ty,
            global_types,
            opts,
            audit,
            cast_pairs: Vec::new(),
        }
    }

    fn walk_mutated(&mut self, ty: TypeId, interns: &Interns) {
        self.audit
            .mark_closure(ty, TypeEscapeFlags::MUTATED, interns, self.global_types);
    }

    fn mark_place_mutated(
        &mut self,
        place: &Place,
        locals: &[crate::jir::semantic::Local],
        interns: &Interns,
    ) {
        if let Some(local_def) = locals.get(place.local.0 as usize) {
            self.walk_mutated(local_def.ty, interns);
        }
        self.walk_mutated(place.ty, interns);
    }

    fn walk_excluded(&mut self, ty: TypeId, interns: &Interns) {
        self.audit.mark_closure(
            ty,
            TypeEscapeFlags::UNLOWERED_REF,
            interns,
            self.global_types,
        );
    }

    fn walk_both(&mut self, ty: TypeId, interns: &Interns) {
        self.audit.mark_closure(
            ty,
            TypeEscapeFlags::HOST_BOUNDARY,
            interns,
            self.global_types,
        );
    }

    fn walk_signature_exported(&mut self, body: &Body, interns: &Interns) {
        self.audit.mark_signature_closure(
            body,
            TypeEscapeFlags::EXPORTED | TypeEscapeFlags::HOST_BOUNDARY,
            interns,
            self.global_types,
        );
    }

    fn walk_signature_both(&mut self, body: &Body, interns: &Interns) {
        self.audit.mark_signature_closure(
            body,
            TypeEscapeFlags::HOST_BOUNDARY,
            interns,
            self.global_types,
        );
    }

    fn walk_signature_excluded(&mut self, body: &Body, interns: &Interns) {
        self.audit.mark_signature_closure(
            body,
            TypeEscapeFlags::UNLOWERED_REF,
            interns,
            self.global_types,
        );
    }

    fn scan_live_items(&mut self, live_set: &BTreeSet<&str>, smi: &mut SmiScanState) {
        for item in self.table.values() {
            if !live_set.contains(item.name.as_str()) {
                continue;
            }
            self.scan_item(item, smi);
        }
    }

    /// Excludes `MapEntry<V>`'s `Option<V>` across all CGUs whenever a
    /// `BoundaryKind::HostHashMap` (`mires_js::collections::HashMap<K, V>`) crossed a boundary
    /// walk (`visited_excl`), keeping cross-CGU export marshaling fallback (`{ TAG: "Some", _0 }`)
    /// sound while leaving internal non-exported `HostHashMap`s eligible for niche/`IntTag`
    /// specialization.
    fn exclude_boundary_host_hashmap_entry_options(&mut self) {
        let mut val_tys: BTreeSet<TypeId> = BTreeSet::new();
        for ty in self
            .audit
            .types_with_closure_flags(TypeEscapeFlags::BOUNDARY_WALK)
        {
            let Some(desc) = self.global_types.get(&ty) else {
                continue;
            };
            if desc.boundary_kind() != BoundaryKind::HostHashMap {
                continue;
            }
            if let TypeKind::Adt { args, .. } = &desc.kind {
                if let Some(&val_ty) = args.get(1) {
                    val_tys.insert(val_ty);
                }
            }
        }
        if val_tys.is_empty() {
            return;
        }

        // 1. Exclude `Option<V>` inside any `mires_js::collections::map::MapEntry<V>` across all
        //    CGUs (resolving `StrId`s against each descriptor's own `Interns`).
        let mut seen_interns: BTreeSet<InternsKey> = BTreeSet::new();
        for item in self.table.values() {
            let Some(interns) = item.jir.interns() else {
                continue;
            };
            if !seen_interns.insert(InternsKey::of(interns)) {
                continue;
            }
            for desc in interns.types.descriptors() {
                if desc.boundary() != PinnedBoundary::Host {
                    continue;
                }
                let TypeKind::Adt {
                    args,
                    kind: AdtKind::Struct { name, fields },
                    ..
                } = &desc.kind
                else {
                    continue;
                };
                if interns.str(*name) != Some("MapEntry")
                    || !args.first().is_some_and(|t| val_tys.contains(t))
                {
                    continue;
                }
                if let Some(field) = fields.iter().find(
                    |f| matches!(f.key, FieldKey::Name(id) if interns.str(id) == Some("value")),
                ) {
                    let opt_ty = peel_global(field.ty, self.global_types);
                    self.audit
                        .mark_direct(opt_ty, TypeEscapeFlags::UNLOWERED_REF);
                }
            }
        }

        // 2. Also exclude any `BoundaryKind::Option` descriptor in `global_types` matching `V`
        //    (covers CGUs where `Option<V>` exists even when `MapEntry<V>` is not present in the
        //    same descriptor table).
        for (&id, desc) in self.global_types {
            if desc.boundary_kind() != BoundaryKind::Option {
                continue;
            }
            let TypeKind::Adt {
                args,
                kind: AdtKind::Enum { variants, .. },
                ..
            } = &desc.kind
            else {
                continue;
            };
            let matches_val = args.first().is_some_and(|t| val_tys.contains(t))
                || variants
                    .iter()
                    .any(|v| v.fields.len() == 1 && val_tys.contains(&v.fields[0].ty));
            if matches_val {
                self.audit.mark_direct(
                    peel_global(id, self.global_types),
                    TypeEscapeFlags::UNLOWERED_REF,
                );
            }
        }
    }

    fn scan_item(&mut self, item: &LinkItem, smi: &mut SmiScanState) {
        let Some(interns) = item.jir.interns() else {
            return;
        };
        let local = &interns.types;

        // 1. Pin `#[repr(C)]` and `PinnedBoundary::Host` descriptors themselves (never transitively
        // walking internal `#[repr(C)]` wrappers such as `alloc::sync::ArcInner<T>`, `RcInner<T>`,
        // or `#[repr(C, align(64))] CacheLine<T>`, which are pure internal Rust layout headers;
        // any `#[repr(C)]` type that actually crosses an export/import/host/unoffered boundary is
        // walked transitively by `walk_signature_exported` / `walk_signature_excluded` /
        // `is_host_boundary`). Also protect standard range/container helper structs whose field
        // keys (`start`/`end`/`inner`/`value`) are matched by name in lowering, and mark
        // `UnsafeCell` descriptors mutated for deep-immutability analysis.
        for desc in local.descriptors() {
            let dflags = descriptor_escape_flags(desc, interns);
            if dflags.contains(TypeEscapeFlags::REPR_C) {
                self.audit.mark_direct(
                    desc.id,
                    TypeEscapeFlags::REPR_C | TypeEscapeFlags::NEWTYPE_PINNED,
                );
            }
            if dflags.contains(TypeEscapeFlags::HOST_BOUNDARY) {
                self.audit
                    .mark_direct(desc.id, TypeEscapeFlags::HOST_BOUNDARY);
            }
            if dflags.contains(TypeEscapeFlags::UNSAFE_CELL) {
                self.audit.mark_direct(
                    desc.id,
                    TypeEscapeFlags::UNSAFE_CELL | TypeEscapeFlags::NEWTYPE_PINNED,
                );
                self.walk_mutated(desc.id, interns);
            }
            if let TypeKind::Adt {
                kind: AdtKind::Struct { name, .. },
                ..
            } = &desc.kind
            {
                if matches!(
                    interns.str(*name),
                    Some(
                        "RangeFrom"
                            | "RangeTo"
                            | "RangeToInclusive"
                            | "MapEntry"
                            | "RawVec"
                            | "RawVecInner"
                    )
                ) {
                    self.audit
                        .mark_direct(desc.id, TypeEscapeFlags::NEWTYPE_PINNED);
                }
            }
        }

        let Some(body) = item.jir.body() else {
            return;
        };

        match body {
            Body::Static(static_body) => {
                self.scan_const_tree(&static_body.init, static_body.ty, local, interns, 0);
                if static_body.mutable {
                    self.walk_mutated(static_body.ty, interns);
                }
                SmiScanState::record_static(
                    static_body.ty,
                    interns,
                    self.global_types,
                    &mut self.audit,
                );
            }
            Body::Vtable(vtable) => {
                let peeled = peel_global(vtable.concrete, self.global_types);
                let vt_flags = TypeEscapeFlags::VTABLE_CONCRETE | TypeEscapeFlags::NEWTYPE_PINNED;
                self.audit.mark_direct(vtable.concrete, vt_flags);
                self.audit.mark_direct(peeled, vt_flags);
            }
            Body::Function(_) => {}
        }

        // 2. Exported / imported / DTS-bearing / async export-out items cross the JS boundary.
        let item_is_offered = self.offered_set.contains(item.name.as_str());
        if is_js_boundary_item(item) {
            self.walk_signature_exported(body, interns);
        } else if !item_is_offered {
            self.walk_signature_excluded(body, interns);
        }

        // 3. Scan reachable MIR blocks for calls, drops, and constant trees crossing boundaries.
        let reachable_blocks = reachable_mir_blocks(
            body,
            item_is_offered && self.opts.applies(OptimizerPass::AstDce),
        );
        let Some(fn_body) = body.as_fn() else {
            return;
        };
        let locals = &fn_body.locals;
        let blocks = &fn_body.blocks;
        let mut smi_fn = smi.for_function(local, locals.as_slice());
        for (block_id, block) in blocks.iter_enumerated() {
            if !reachable_blocks.contains(&block_id) {
                continue;
            }
            for stmt in &block.statements {
                self.scan_stmt(stmt, locals.as_slice(), local, interns, &mut smi_fn);
            }
            self.scan_terminator(
                &block.terminator,
                item_is_offered,
                locals.as_slice(),
                local,
                interns,
                &mut smi_fn,
            );
        }
    }

    fn scan_stmt(
        &mut self,
        stmt: &Statement,
        locals: &[crate::jir::semantic::Local],
        local: &TypeTable,
        interns: &Interns,
        smi: &mut SmiFuncScanner<'_>,
    ) {
        match &stmt.kind {
            StatementKind::Assign {
                destination: place,
                value: rv,
            } => {
                if !place.projection.is_empty() {
                    self.mark_place_mutated(place, locals, interns);
                }
                match rv {
                    Rvalue::Cast {
                        kind,
                        value: op,
                        result,
                    } => {
                        self.scan_operand_consts(op, local, interns);
                        smi.record_cast(
                            *kind,
                            op,
                            *result,
                            interns,
                            self.global_types,
                            &mut self.audit,
                        );
                        if matches!(
                            kind,
                            CastKind::PointerCoercion
                                | CastKind::DynUpcast { .. }
                                | CastKind::Transmute
                        ) {
                            self.cast_pairs.push((op.ty, *result));
                            let from_p = peel_global(op.ty, self.global_types);
                            let to_p = peel_global(*result, self.global_types);
                            if (from_p, to_p) != (op.ty, *result) {
                                self.cast_pairs.push((from_p, to_p));
                            }
                        }
                        if matches!(
                            kind,
                            CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerCoercion
                        ) {
                            self.walk_mutated(op.ty, interns);
                            self.walk_mutated(*result, interns);
                        }
                    }
                    Rvalue::Use(op) => {
                        self.scan_operand_consts(op, local, interns);
                        smi.record_use_assign(place, op, self.global_types);
                    }
                    Rvalue::Repeat { value: op, .. }
                    | Rvalue::Unary { value: op, .. }
                    | Rvalue::WrapUnsafeBinder(op) => self.scan_operand_consts(op, local, interns),
                    Rvalue::Binary { left, right, .. } => {
                        self.scan_operand_consts(left, local, interns);
                        self.scan_operand_consts(right, local, interns);
                    }
                    Rvalue::Aggregate {
                        result, operands, ..
                    } => {
                        for op in operands {
                            self.scan_operand_consts(op, local, interns);
                            smi.record_aggregate_operand(*result, op, self.global_types);
                        }
                    }
                    Rvalue::Reference {
                        place: ref_place,
                        kind,
                    } => {
                        if !matches!(
                            kind,
                            BorrowKind::Shared | BorrowKind::FakeShallow | BorrowKind::FakeDeep
                        ) {
                            self.mark_place_mutated(ref_place, locals, interns);
                        }
                        smi.record_ref_place(ref_place, self.global_types, &mut self.audit);
                    }
                    Rvalue::Reborrow {
                        place: ref_place,
                        mutable,
                    } => {
                        if *mutable {
                            self.mark_place_mutated(ref_place, locals, interns);
                        }
                        smi.record_ref_place(ref_place, self.global_types, &mut self.audit);
                    }
                    Rvalue::RawPointer {
                        place: ref_place, ..
                    } => {
                        self.mark_place_mutated(ref_place, locals, interns);
                        smi.record_ref_place(ref_place, self.global_types, &mut self.audit);
                    }
                    Rvalue::Discriminant(_) | Rvalue::CopyForDeref(_) => {}
                }
            }
            StatementKind::Assume(op) => self.scan_operand_consts(op, local, interns),
            StatementKind::CopyNonOverlapping {
                source,
                destination,
                count,
            } => {
                self.walk_mutated(destination.ty, interns);
                for op in [source, destination, count] {
                    self.scan_operand_consts(op, local, interns);
                }
            }
            StatementKind::SetDiscriminant { place, .. } => {
                self.mark_place_mutated(place, locals, interns);
            }
            StatementKind::StorageLive(_) | StatementKind::StorageDead(_) | StatementKind::Nop => {}
        }
    }

    fn scan_terminator(
        &mut self,
        term: &Terminator,
        item_is_offered: bool,
        locals: &[crate::jir::semantic::Local],
        local: &TypeTable,
        interns: &Interns,
        smi: &mut SmiFuncScanner<'_>,
    ) {
        match term {
            Terminator::Switch { discriminant, .. } => {
                self.scan_operand_consts(discriminant, local, interns);
            }
            Terminator::Assert { condition, .. } => {
                self.scan_operand_consts(condition, local, interns);
            }
            Terminator::Drop {
                place,
                glue: DropGlue::Direct(target),
                ..
            } => {
                let target_name = self
                    .items_by_id
                    .get(&target.item)
                    .copied()
                    .or_else(|| interns.str(target.link_name));
                if !target_name.is_some_and(|n| self.offered_set.contains(n)) {
                    self.walk_excluded(place.ty, interns);
                }
            }
            Terminator::Call(call) => {
                if !call.destination.projection.is_empty() {
                    self.mark_place_mutated(&call.destination, locals, interns);
                }
                self.scan_call(call, item_is_offered, local, interns, smi);
            }
            _ => {}
        }
    }

    fn scan_call(
        &mut self,
        call: &Call,
        item_is_offered: bool,
        local: &TypeTable,
        interns: &Interns,
        smi: &mut SmiFuncScanner<'_>,
    ) {
        if let Some(function) = call.callee.indirect_function() {
            self.scan_operand_consts(function, local, interns);
        }
        for arg in &call.arguments {
            self.scan_operand_consts(arg, local, interns);
        }

        let host_payload = call.semantic.host_payload();
        let map_marker = match host_payload {
            Some(HostPayload::Map { marker }) => {
                interns.str(*marker).and_then(MapIntrinsic::from_marker)
            }
            Some(HostPayload::Marker { section, .. }) => {
                interns.str(*section).and_then(MapIntrinsic::from_section)
            }
            _ => None,
        };
        if let Some(marker) = map_marker {
            let stored_ty = match marker {
                MapIntrinsic::TryGet | MapIntrinsic::TryGetMut => {
                    option_ref_inner_pointee(local, self.global_types, call.destination.ty)
                }
                MapIntrinsic::Values => {
                    slice_of_ref_pointee(local, self.global_types, call.destination.ty)
                }
                MapIntrinsic::New
                | MapIntrinsic::Len
                | MapIntrinsic::Clear
                | MapIntrinsic::Has
                | MapIntrinsic::Set
                | MapIntrinsic::Del
                | MapIntrinsic::Get
                | MapIntrinsic::GetMut
                | MapIntrinsic::Keys => None,
            };
            if let Some(stored_ty) = stored_ty {
                let peeled = peel_global(stored_ty, self.global_types);
                if self
                    .global_types
                    .get(&peeled)
                    .is_some_and(|d| d.js.enum_repr.is_some())
                {
                    self.audit
                        .mark_direct(peeled, TypeEscapeFlags::UNLOWERED_REF);
                }
            }
            return;
        }

        smi.record_call(call, interns, self.global_types, &mut self.audit);

        if item_is_offered {
            if let Some(HostPayload::Marker { section, .. }) = host_payload {
                if let Some(intrinsic) = interns.str(*section).and_then(HostIntrinsic::from_section)
                {
                    if self.handle_opaque_host_marker(intrinsic, call, interns) {
                        return;
                    }
                }
            }
        }

        let is_internal_foreign = match &call.callee {
            Callee::Foreign { symbol, .. } => interns.str(*symbol).is_some_and(|sym| {
                self.table.get(sym).is_some_and(|target| {
                    target.kind == ItemKind::Alloc
                        || (target.kind == ItemKind::Fn
                            && self.offered_set.contains(sym)
                            && !target.linkage.is_exported()
                            && target.dts.is_none())
                })
            }),
            _ => false,
        };

        let is_host_boundary = matches!(call.semantic, CallSemantic::Host(_))
            || (matches!(call.callee, Callee::Foreign { .. }) && !is_internal_foreign)
            || (matches!(call.callee, Callee::Runtime { .. })
                && !is_representation_opaque_runtime(&call.callee, interns));

        let is_non_offered_direct = match &call.callee {
            Callee::Direct(target) => {
                let target_name = self
                    .items_by_id
                    .get(&target.item)
                    .copied()
                    .or_else(|| interns.str(target.link_name));
                !target_name.is_some_and(|n| {
                    self.offered_set.contains(n)
                        || self.table.get(n).is_some_and(|t| t.kind == ItemKind::Alloc)
                })
            }
            _ => false,
        };

        if is_host_boundary {
            for arg in &call.arguments {
                self.walk_both(arg.ty, interns);
            }
            self.walk_both(call.destination.ty, interns);
            if let Some(host) = host_payload {
                for (_, helper) in host.helpers() {
                    if let Some(&helper_name) = self.items_by_id.get(&helper.item) {
                        if let Some(helper_item) = self.table.get(helper_name) {
                            if let (Some(h_body), Some(h_interns)) =
                                (helper_item.jir.body(), helper_item.jir.interns())
                            {
                                self.walk_signature_both(h_body, h_interns);
                            }
                        }
                    }
                }
            }
        } else if is_non_offered_direct {
            for arg in &call.arguments {
                self.walk_excluded(arg.ty, interns);
            }
            self.walk_excluded(call.destination.ty, interns);
        }
    }

    fn resolve_offered_closure(
        &self,
        ty: TypeId,
        check_drop: bool,
    ) -> Option<(&'a FnBody, &'a Interns)> {
        let closure_peeled = peel_global(ty, self.global_types);
        let closure_desc = self.global_types.get(&closure_peeled)?;
        let TypeKind::Closure { def, .. } = closure_desc.kind else {
            return None;
        };
        let closure_item_id = ItemId {
            definition: def,
            instantiation: closure_peeled.0,
        };
        let &closure_name = self.items_by_id.get(&closure_item_id)?;
        if !self.offered_set.contains(closure_name) {
            return None;
        }
        let closure_item = self.table.get(closure_name)?;
        let (Some(c_body), Some(c_interns)) = (
            closure_item.jir.body().and_then(Body::as_fn),
            closure_item.jir.interns(),
        ) else {
            return None;
        };
        if check_drop && closure_desc.layout.needs_drop() {
            let &glue_name = self.drop_glue_by_ty.get(&closure_peeled)?;
            if !self.offered_set.contains(glue_name) {
                return None;
            }
        }
        Some((c_body, c_interns))
    }

    fn is_offered_module_init_callee(&self, ty: TypeId, interns: &Interns) -> bool {
        let peeled = peel_global(ty, self.global_types);
        let Some(desc) = lookup_desc(peeled, &interns.types, self.global_types) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Closure { upvars, .. } => {
                upvars.iter().all(|&u| is_zst_global(u, self.global_types))
                    && self.resolve_offered_closure(ty, false).is_some()
            }
            TypeKind::FnDef { def, instance, .. } => {
                let item_id = instance.map(|direct| direct.item).unwrap_or(ItemId {
                    definition: *def,
                    instantiation: peeled.0,
                });
                let target_name = self.items_by_id.get(&item_id).copied().or_else(|| {
                    interns.types.get(peeled).and_then(|local_desc| {
                        let TypeKind::FnDef {
                            instance: Some(direct),
                            ..
                        } = &local_desc.kind
                        else {
                            return None;
                        };
                        interns.str(direct.link_name)
                    })
                });
                target_name.is_some_and(|name| self.offered_set.contains(name))
            }
            _ => false,
        }
    }

    /// Handles closure-taking and async-driver `rcgjs.host.*` markers whose JS host wrappers store
    /// a Rust closure environment or coroutine future opaquely without inspecting its captured
    /// fields or saved locals.
    fn handle_opaque_host_marker(
        &mut self,
        intrinsic: HostIntrinsic,
        call: &Call,
        interns: &Interns,
    ) -> bool {
        // 0. Module-level constant hoisting (`init`, `once`) and dynamic chunk loading
        // (`importchunk`). `init`/`once` invoke an offered zero-capture Rust initializer whose
        // return value flows directly back to Rust without crossing the JS host boundary.
        if matches!(intrinsic, HostIntrinsic::Init | HostIntrinsic::Once)
            && call.arguments.len() == 1
        {
            return self.is_offered_module_init_callee(call.arguments[0].ty, interns);
        }
        if intrinsic == HostIntrinsic::ImportChunk && call.arguments.len() == 1 {
            self.walk_both(call.arguments[0].ty, interns);
            self.walk_both(call.destination.ty, interns);
            return true;
        }

        // 1a. Scoped two-closure markers: JS receives `(f, scope)` and returns `scope(wrapped)`
        // verbatim back to the offered Rust caller without inspecting `Out`.
        if matches!(
            intrinsic,
            HostIntrinsic::CallbackScoped
                | HostIntrinsic::CallbackScopedMut
                | HostIntrinsic::CallbackScopedOnce
        ) && call.arguments.len() == 2
        {
            let Some((f_body, f_interns)) =
                self.resolve_offered_closure(call.arguments[0].ty, false)
            else {
                return false;
            };
            let Some((s_body, s_interns)) =
                self.resolve_offered_closure(call.arguments[1].ty, false)
            else {
                return false;
            };
            for &inp in f_body.signature.arguments.iter().skip(1) {
                self.walk_both(inp, f_interns);
            }
            self.walk_both(f_body.signature.result, f_interns);
            for &inp in s_body.signature.arguments.iter().skip(1) {
                self.walk_both(inp, s_interns);
            }
            return true;
        }

        // 1b. Single-closure markers: JS receives `(...$a) => body(env, ...$a)`.
        let closure_idx = match intrinsic {
            HostIntrinsic::Callback0
            | HostIntrinsic::Callback1
            | HostIntrinsic::Callback2
            | HostIntrinsic::Callback3
            | HostIntrinsic::Callback4
            | HostIntrinsic::CallbackOnce
            | HostIntrinsic::CallbackMut
            | HostIntrinsic::CallbackDisposable
            | HostIntrinsic::Promise
            | HostIntrinsic::LocalWaker
            | HostIntrinsic::Microtask
            | HostIntrinsic::Task
            | HostIntrinsic::Try
                if call.arguments.len() == 1 =>
            {
                Some(0usize)
            }
            HostIntrinsic::Settled if call.arguments.len() == 2 => Some(1usize),
            _ => None,
        };
        if let Some(c_idx) = closure_idx {
            let check_drop = matches!(
                intrinsic,
                HostIntrinsic::Try
                    | HostIntrinsic::CallbackOnce
                    | HostIntrinsic::CallbackDisposable
            );
            let Some((c_body, c_interns)) =
                self.resolve_offered_closure(call.arguments[c_idx].ty, check_drop)
            else {
                return false;
            };

            for (i, arg) in call.arguments.iter().enumerate() {
                if i != c_idx {
                    self.walk_both(arg.ty, interns);
                }
            }
            self.walk_both(call.destination.ty, interns);
            for &inp in c_body.signature.arguments.iter().skip(1) {
                self.walk_both(inp, c_interns);
            }
            self.walk_both(c_body.signature.result, c_interns);
            return true;
        }

        // 2. Async-driver markers: JS stores `state.future` opaquely.
        let (is_promise, expected_args) = match intrinsic {
            HostIntrinsic::FuturePromise | HostIntrinsic::FutureNativePromise => (true, 1usize),
            HostIntrinsic::Spawn => (false, 1usize),
            HostIntrinsic::SpawnScoped => (false, 5usize),
            _ => return false,
        };
        if !self.opts.applies(OptimizerPass::FuturePoller) || call.arguments.len() != expected_args
        {
            return false;
        }
        let Some(host) = call.semantic.host_payload() else {
            return false;
        };
        let helper_key = if is_promise {
            "poll_result"
        } else {
            "poll_once"
        };
        let Some(helper_ref) = host.helper(interns, helper_key) else {
            return false;
        };
        let Some(helper_name) = self
            .items_by_id
            .get(&helper_ref.item)
            .copied()
            .or_else(|| interns.str(helper_ref.link_name))
        else {
            return false;
        };
        if !self.offered_set.contains(helper_name) {
            return false;
        }
        let Some(helper_item) = self.table.get(helper_name) else {
            return false;
        };
        let (Some(h_body), Some(h_interns)) = (
            helper_item.jir.body().and_then(Body::as_fn),
            helper_item.jir.interns(),
        ) else {
            return false;
        };
        let future_peeled = peel_global(call.arguments[0].ty, self.global_types);
        let Some(future_desc) = self.global_types.get(&future_peeled) else {
            return false;
        };
        if future_desc.layout.needs_drop() {
            let Some(&glue_name) = self.drop_glue_by_ty.get(&future_peeled) else {
                return false;
            };
            if !self.offered_set.contains(glue_name) {
                return false;
            }
        }

        for arg in call.arguments.iter().skip(1) {
            self.walk_both(arg.ty, interns);
        }
        self.walk_both(call.destination.ty, interns);
        for &inp in h_body.signature.arguments.iter().skip(1) {
            self.walk_both(inp, h_interns);
        }
        self.walk_both(h_body.signature.result, h_interns);
        true
    }

    fn is_offered_internal_static(&self, target: &StaticRef, interns: &Interns) -> bool {
        let Some(name_str) = interns.str(target.link_name) else {
            return false;
        };
        self.offered_set.contains(name_str)
            && self
                .table
                .get(name_str)
                .is_some_and(|item| !item.linkage.is_exported() && item.dts.is_none())
    }

    fn scan_operand_consts(&mut self, op: &Operand, local: &TypeTable, interns: &Interns) {
        let OperandKind::Constant(constant) = &op.kind else {
            return;
        };
        match constant {
            Constant::Pointer {
                target: GlobalReference::Static(stat),
                ..
            } => {
                if !self.is_offered_internal_static(stat, interns) {
                    self.walk_excluded(op.ty, interns);
                }
            }
            Constant::Pointer {
                target: GlobalReference::Function(target),
                ..
            } => {
                let offered = interns
                    .str(target.link_name)
                    .is_some_and(|s| self.offered_set.contains(s));
                if !offered {
                    self.walk_excluded(op.ty, interns);
                }
            }
            Constant::Memory(tree) => {
                self.scan_const_tree(tree, op.ty, local, interns, 0);
            }
            _ => {}
        }
    }

    /// Protects any struct whose field key is traversed by a `ConstTree::StaticField` /
    /// `StaticSlice` `StaticStep::Field` projection so link-time newtype erasure cannot erase
    /// a property that a static sub-pointer still reads by name.
    fn exclude_static_path_newtypes<'p>(
        &mut self,
        target: &StaticRef,
        path: impl IntoIterator<Item = &'p StaticStep>,
        interns: &Interns,
    ) {
        let Some(static_name) = interns.str(target.link_name) else {
            return;
        };
        let Some(static_item) = self.table.get(static_name) else {
            return;
        };
        let (Some(s_body), Some(s_interns)) = (
            static_item.jir.body().and_then(Body::as_static),
            static_item.jir.interns(),
        ) else {
            return;
        };
        let mut cur = s_body.ty;
        for step in path {
            let peeled = peel_global(cur, self.global_types);
            match step {
                StaticStep::Field(field_name) => {
                    self.audit.mark_direct(cur, TypeEscapeFlags::NEWTYPE_PINNED);
                    self.audit
                        .mark_direct(peeled, TypeEscapeFlags::NEWTYPE_PINNED);
                    let wanted = interns.str(*field_name);
                    let next =
                        lookup_desc(peeled, &s_interns.types, self.global_types).and_then(|desc| {
                            let fields = match &desc.kind {
                                TypeKind::Adt {
                                    kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
                                    ..
                                } => fields.as_slice(),
                                TypeKind::Adt {
                                    kind: AdtKind::Enum { variants, .. },
                                    ..
                                } => variants.first()?.fields.as_slice(),
                                _ => return None,
                            };
                            fields.iter().find_map(|f| {
                                let fname = match f.key {
                                    FieldKey::Name(id) => s_interns.str(id).map(str::to_owned),
                                    FieldKey::Index(i) => Some(format!("_{i}")),
                                    FieldKey::Transparent => None,
                                };
                                (fname.as_deref() == wanted).then_some(f.ty)
                            })
                        });
                    let Some(next_ty) = next else {
                        self.audit.mark_closure(
                            s_body.ty,
                            TypeEscapeFlags::NEWTYPE_PINNED,
                            s_interns,
                            self.global_types,
                        );
                        return;
                    };
                    cur = next_ty;
                }
                StaticStep::Index(idx) => {
                    let next =
                        lookup_desc(peeled, &s_interns.types, self.global_types).and_then(|desc| {
                            match &desc.kind {
                                TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                                    Some(*element)
                                }
                                TypeKind::Tuple(elems) => elems.get(*idx as usize).copied(),
                                _ => None,
                            }
                        });
                    let Some(next_ty) = next else {
                        self.audit.mark_closure(
                            s_body.ty,
                            TypeEscapeFlags::NEWTYPE_PINNED,
                            s_interns,
                            self.global_types,
                        );
                        return;
                    };
                    cur = next_ty;
                }
            }
        }
    }

    fn scan_const_tree(
        &mut self,
        tree: &ConstTree,
        ty: TypeId,
        local: &TypeTable,
        interns: &Interns,
        depth: u32,
    ) {
        if depth > 64 {
            let peeled = peel_global(ty, self.global_types);
            self.audit.mark_direct(ty, TypeEscapeFlags::NEWTYPE_PINNED);
            self.audit
                .mark_direct(peeled, TypeEscapeFlags::NEWTYPE_PINNED);
            return;
        }
        match tree {
            ConstTree::Global {
                target: GlobalReference::Static(stat),
                ..
            } => {
                if !self.is_offered_internal_static(stat, interns) {
                    self.walk_excluded(ty, interns);
                }
            }
            ConstTree::StaticField { target, path } => {
                if !self.is_offered_internal_static(target, interns) {
                    self.walk_excluded(ty, interns);
                }
                self.exclude_static_path_newtypes(target, path.iter(), interns);
            }
            ConstTree::StaticSlice { target, path, .. } => {
                if !self.is_offered_internal_static(target, interns) {
                    self.walk_excluded(ty, interns);
                }
                self.exclude_static_path_newtypes(target, path.iter(), interns);
            }
            ConstTree::Global {
                target: GlobalReference::Function(target),
                ..
            } => {
                let offered = interns
                    .str(target.link_name)
                    .is_some_and(|s| self.offered_set.contains(s));
                if !offered {
                    self.walk_excluded(ty, interns);
                }
            }
            ConstTree::Reference(inner) => {
                let peeled = peel_global(ty, self.global_types);
                if let Some(desc) = lookup_desc(peeled, local, self.global_types) {
                    if let TypeKind::Reference { pointee, .. }
                    | TypeKind::RawPointer { pointee, .. } = desc.kind
                    {
                        self.scan_const_tree(inner, pointee, local, interns, depth + 1);
                    }
                }
            }
            ConstTree::Slice(elems) => {
                let peeled = peel_global(ty, self.global_types);
                if let Some(desc) = lookup_desc(peeled, local, self.global_types) {
                    let elem_ty = match desc.kind {
                        TypeKind::Slice(e) | TypeKind::Array { element: e, .. } => Some(e),
                        TypeKind::Reference { pointee, .. }
                        | TypeKind::RawPointer { pointee, .. } => match lookup_desc(
                            peel_global(pointee, self.global_types),
                            local,
                            self.global_types,
                        )
                        .map(|d| &d.kind)
                        {
                            Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => {
                                Some(*e)
                            }
                            _ => Some(pointee),
                        },
                        _ => None,
                    };
                    if let Some(e) = elem_ty {
                        for elem in elems {
                            self.scan_const_tree(elem, e, local, interns, depth + 1);
                        }
                    }
                }
            }
            ConstTree::Aggregate(fields) => {
                let peeled = peel_global(ty, self.global_types);
                if let Some(desc) = lookup_desc(peeled, local, self.global_types) {
                    let valid_erased_newtype = matches!(
                        &desc.kind,
                        TypeKind::Adt {
                            kind: AdtKind::Struct { fields: sfields, .. },
                            ..
                        } if fields.len() == sfields.len()
                            && single_non_zst_field(sfields, self.global_types).is_some()
                    );
                    if !valid_erased_newtype {
                        self.audit.mark_direct(ty, TypeEscapeFlags::NEWTYPE_PINNED);
                        self.audit
                            .mark_direct(peeled, TypeEscapeFlags::NEWTYPE_PINNED);
                    }
                    match &desc.kind {
                        TypeKind::Array { element, .. } => {
                            let elem = *element;
                            for f in fields {
                                self.scan_const_tree(f, elem, local, interns, depth + 1);
                            }
                        }
                        TypeKind::Tuple(elems) => {
                            for (f, &e_ty) in fields.iter().zip(elems) {
                                self.scan_const_tree(f, e_ty, local, interns, depth + 1);
                            }
                        }
                        TypeKind::Adt {
                            kind:
                                AdtKind::Struct { fields: af, .. } | AdtKind::Union { fields: af, .. },
                            ..
                        } => {
                            for (f, fd) in fields.iter().zip(af) {
                                self.scan_const_tree(f, fd.ty, local, interns, depth + 1);
                            }
                        }
                        TypeKind::Adt {
                            kind: AdtKind::Enum { variants, .. },
                            ..
                        } => {
                            if let Some(v) = variants.first() {
                                for (f, fd) in fields.iter().zip(&v.fields) {
                                    self.scan_const_tree(f, fd.ty, local, interns, depth + 1);
                                }
                            }
                        }
                        TypeKind::Closure { upvars, .. }
                        | TypeKind::CoroutineClosure { upvars, .. } => {
                            for (f, &u_ty) in fields.iter().zip(upvars) {
                                self.scan_const_tree(f, u_ty, local, interns, depth + 1);
                            }
                        }
                        _ => {}
                    }
                } else {
                    self.audit.mark_direct(ty, TypeEscapeFlags::NEWTYPE_PINNED);
                    self.audit
                        .mark_direct(peeled, TypeEscapeFlags::NEWTYPE_PINNED);
                }
            }
            ConstTree::ConstSlot { elements, .. } => {
                let peeled = peel_global(ty, self.global_types);
                if let Some(desc) = lookup_desc(peeled, local, self.global_types) {
                    if let TypeKind::Reference { pointee, .. }
                    | TypeKind::RawPointer { pointee, .. } = desc.kind
                    {
                        for elem in elements {
                            self.scan_const_tree(elem, pointee, local, interns, depth + 1);
                        }
                    }
                }
            }
            ConstTree::Variant { variant, fields } => {
                let peeled = peel_global(ty, self.global_types);
                if let Some(desc) = lookup_desc(peeled, local, self.global_types) {
                    if let TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    } = &desc.kind
                    {
                        if let Some(v) = variants.get(*variant as usize) {
                            for (f, fd) in fields.iter().zip(&v.fields) {
                                self.scan_const_tree(f, fd.ty, local, interns, depth + 1);
                            }
                        }
                    }
                }
            }
            ConstTree::Dyn {
                data,
                concrete,
                vtable,
            } => {
                let peeled = peel_global(*concrete, self.global_types);
                self.audit
                    .mark_direct(*concrete, TypeEscapeFlags::VTABLE_CONCRETE);
                self.audit
                    .mark_direct(peeled, TypeEscapeFlags::VTABLE_CONCRETE);
                if let ConstTree::Reference(inner) = data.as_ref() {
                    self.scan_const_tree(inner, *concrete, local, interns, depth + 1);
                } else {
                    self.scan_const_tree(data, *concrete, local, interns, depth + 1);
                }
                if let Some(vt_name) = interns.str(*vtable) {
                    if let Some(vt_item) = self.table.get(vt_name) {
                        for r in &vt_item.refs {
                            if let Some(ref_item) = self.table.get(r) {
                                if ref_item.kind == ItemKind::Fn
                                    && !self.offered_set.contains(r.as_str())
                                {
                                    self.walk_excluded(*concrete, interns);
                                    if let (Some(rb), Some(ri)) =
                                        (ref_item.jir.body(), ref_item.jir.interns())
                                    {
                                        self.walk_signature_excluded(rb, ri);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::Global {
                target: GlobalReference::Type(_),
                ..
            } => {}
        }
    }
}

/// Selects eligible internal single-non-ZST-field newtype structs (such as `Rc<T>`, `Arc<T>`,
/// and user wrapper structs) whose layout matches their offset-0 sole non-ZST field and that
/// never cross a boundary or `ConstTree::Aggregate`.
fn select_newtype_erasures(
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    audit: &TypeEscapeAudit,
    cast_pairs: &[(TypeId, TypeId)],
) -> BTreeMap<TypeId, TransparentField> {
    let mut cands: BTreeMap<TypeId, TransparentField> = BTreeMap::new();
    for (&id, desc) in global_types {
        if audit.intersects(
            id,
            TypeEscapeFlags::ENUM_PINNED | TypeEscapeFlags::NEWTYPE_PINNED,
        ) || desc.abi() != NominalAbi::Rust
            || desc.boundary() != PinnedBoundary::None
            || desc.boundary_kind() != BoundaryKind::None
            || desc.candidate().is_special_repr()
            || desc.iterator() != IteratorIdentity::None
            || desc.tag_key().is_some()
            || !desc.layout.is_sized()
            || desc.layout.is_zst()
            || desc.js.transparent.is_some()
            || desc.js.crosses_transparent_union
            || desc.js.unsized_tail.is_some()
        {
            continue;
        }
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            continue;
        };
        let Some((field_idx, inner_ty)) = single_non_zst_field(fields, global_types) else {
            continue;
        };
        let Some(field_desc) = fields.get(field_idx as usize) else {
            continue;
        };
        if field_desc.offset != 0 {
            continue;
        }
        let Some(inner_desc) = global_types.get(&inner_ty) else {
            continue;
        };
        if !inner_desc.layout.is_sized()
            || inner_desc.layout.is_zst()
            || desc.layout.size().is_none()
            || desc.layout.size() != inner_desc.layout.size()
            || matches!(
                inner_desc.kind,
                TypeKind::Opaque | TypeKind::Foreign(_) | TypeKind::Never
            )
            || is_uninhabited_global(inner_ty, global_types)
            || inner_desc.js.unsized_tail.is_some()
            || inner_desc.js.crosses_transparent_union
        {
            continue;
        }
        cands.insert(
            id,
            TransparentField {
                field: field_idx,
                ty: inner_ty,
            },
        );
    }

    // Drop any wrapper cycle so topological erasure order is guaranteed acyclic.
    let cyclic: Vec<TypeId> = cands
        .keys()
        .copied()
        .filter(|&start| {
            let mut cur = start;
            let mut seen = TypeCycleGuard::default();
            while seen.insert(cur) {
                let next = if let Some(tf) = cands.get(&cur) {
                    Some(tf.ty)
                } else {
                    global_types.get(&cur).and_then(transparent_step)
                };
                match next {
                    Some(n) => cur = n,
                    None => return false,
                }
            }
            true
        })
        .collect();
    for id in cyclic {
        cands.remove(&id);
    }

    // Enforce lockstep erasure across `PointerCoercion` / `DynUpcast` / `Transmute` pairs
    // between two non-transparent structs (e.g. `CoerceUnsized` `Rc<T> -> Rc<dyn Trait>`),
    // transitively walking pointer pointees, single-non-ZST-field smart-pointer wrappers
    // (`Box`/`Rc`/`Unique`/`NonNull`), and unsized-tail struct fields (e.g.
    // `&HasDrop<Baz<[i32; 4]>> -> &HasDrop<Baz<[i32]>>`, where `Baz<[i32; 4]>` must not be erased
    // when `Baz<[i32]>` stays a non-transparent record).
    let mut expanded_pairs: BTreeSet<(TypeId, TypeId)> = BTreeSet::new();
    let mut pair_worklist: Vec<(TypeId, TypeId)> = Vec::with_capacity(cast_pairs.len());
    for &(a, b) in cast_pairs {
        if expanded_pairs.insert((a, b)) {
            pair_worklist.push((a, b));
        }
    }
    let single_non_zst_field_ty = |ty: TypeId| -> Option<TypeId> {
        let desc = global_types.get(&ty)?;
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            return None;
        };
        let mut found = None;
        for field in fields {
            if global_types
                .get(&field.ty)
                .is_some_and(|d| d.layout.is_zst())
            {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some(field.ty);
        }
        found
    };
    while let Some((a, b)) = pair_worklist.pop() {
        let a_p = peel_global(a, global_types);
        let b_p = peel_global(b, global_types);
        if (a_p, b_p) != (a, b) && expanded_pairs.insert((a_p, b_p)) {
            pair_worklist.push((a_p, b_p));
        }
        let (Some(da), Some(db)) = (global_types.get(&a_p), global_types.get(&b_p)) else {
            continue;
        };
        match (&da.kind, &db.kind) {
            (
                TypeKind::Reference { pointee: pa, .. } | TypeKind::RawPointer { pointee: pa, .. },
                TypeKind::Reference { pointee: pb, .. } | TypeKind::RawPointer { pointee: pb, .. },
            ) => {
                if expanded_pairs.insert((*pa, *pb)) {
                    pair_worklist.push((*pa, *pb));
                }
            }
            (
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields: fa, .. },
                    ..
                },
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields: fb, .. },
                    ..
                },
            ) => {
                if let Some(tail_tf) = db.js.unsized_tail {
                    let tail_idx = tail_tf.field as usize;
                    if let (Some(ta), Some(tb)) = (fa.get(tail_idx), fb.get(tail_idx)) {
                        if expanded_pairs.insert((ta.ty, tb.ty)) {
                            pair_worklist.push((ta.ty, tb.ty));
                        }
                    }
                } else if let Some(tail_tf) = da.js.unsized_tail {
                    let tail_idx = tail_tf.field as usize;
                    if let (Some(ta), Some(tb)) = (fa.get(tail_idx), fb.get(tail_idx)) {
                        if expanded_pairs.insert((ta.ty, tb.ty)) {
                            pair_worklist.push((ta.ty, tb.ty));
                        }
                    }
                }
                if let (Some(ia), Some(ib)) =
                    (single_non_zst_field_ty(a_p), single_non_zst_field_ty(b_p))
                {
                    if expanded_pairs.insert((ia, ib)) {
                        pair_worklist.push((ia, ib));
                    }
                }
            }
            _ => {}
        }
    }
    let is_non_transparent_struct = |ty: TypeId| {
        global_types.get(&ty).is_some_and(|d| {
            d.js.transparent.is_none()
                && matches!(
                    d.kind,
                    TypeKind::Adt {
                        kind: AdtKind::Struct { .. },
                        ..
                    }
                )
        })
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &(a, b) in &expanded_pairs {
            let a_erased = cands.contains_key(&a);
            let b_erased = cands.contains_key(&b);
            if a_erased && !b_erased && is_non_transparent_struct(b) {
                cands.remove(&a);
                changed = true;
            } else if b_erased && !a_erased && is_non_transparent_struct(a) {
                cands.remove(&b);
                changed = true;
            }
        }
    }

    cands
}

/// Computes topological erasure depth for a candidate newtype so inner newtypes are applied
/// before outer newtypes wrapping them.
fn newtype_chain_depth(
    start: TypeId,
    erasures: &BTreeMap<TypeId, TransparentField>,
    mut lookup_inner: impl FnMut(TypeId) -> Option<TypeId>,
) -> u32 {
    let mut cur = start;
    let mut depth = 0u32;
    let mut seen = TypeCycleGuard::default();
    while seen.insert(cur) {
        let next = erasures
            .get(&cur)
            .map(|tf| tf.ty)
            .or_else(|| lookup_inner(cur));
        match next {
            Some(n) if n != cur => {
                depth += 1;
                cur = n;
            }
            _ => break,
        }
    }
    depth
}

/// Applies `erasures` to `global_types` before enum niche selection so `Option<Newtype>` observes
/// the exact peeled inner type.
fn apply_newtype_erasures_to_global(
    global_types: &mut BTreeMap<TypeId, TypeDescriptor>,
    erasures: &BTreeMap<TypeId, TransparentField>,
) {
    let mut ordered: Vec<(u32, TypeId, TransparentField)> = erasures
        .iter()
        .map(|(&id, &tf)| {
            let depth = newtype_chain_depth(id, erasures, |t| {
                global_types.get(&t).and_then(transparent_step)
            });
            (depth, id, tf)
        })
        .collect();
    ordered.sort_by_key(|&(d, id, _)| (d, id));

    for (_, id, tf) in ordered {
        let target_peeled = peel_global(tf.ty, global_types);
        let Some(target) = global_types.get(&target_peeled).cloned() else {
            continue;
        };
        if let Some(desc) = global_types.get_mut(&id) {
            apply_transparent_facts(desc, tf, &target);
        }
    }

    // Cascade `peeled` + facts on any pre-existing outer transparent / `Pattern` wrappers.
    let wrapper_ids: Vec<TypeId> = global_types
        .values()
        .filter_map(|d| (d.js.peeled != d.id).then_some(d.id))
        .collect();
    for id in wrapper_ids {
        let new_peeled = peel_global(id, global_types);
        if global_types[&id].js.peeled != new_peeled {
            if let Some(target) = global_types.get(&new_peeled).cloned() {
                if let Some(desc) = global_types.get_mut(&id) {
                    copy_peeled_facts(desc, &target);
                }
            }
        }
    }
}

fn apply_transparent_facts(
    desc: &mut TypeDescriptor,
    tf: TransparentField,
    target: &TypeDescriptor,
) {
    desc.js.transparent = Some(tf);
    copy_peeled_facts(desc, target);
    if let Some(field) = desc.js.fields.get_mut(tf.field as usize) {
        field.key = FieldKey::Transparent;
    }
    if let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
        ..
    } = &mut desc.kind
    {
        if let Some(field) = fields.get_mut(tf.field as usize) {
            field.key = FieldKey::Transparent;
        }
    }
}

fn copy_peeled_facts(desc: &mut TypeDescriptor, target: &TypeDescriptor) {
    let crosses_union = desc.js.crosses_transparent_union || target.js.crosses_transparent_union;
    desc.js.peeled = target.js.peeled;
    desc.js.int = target.js.int;
    desc.js.is_indirect = if crosses_union {
        false
    } else {
        target.js.is_indirect
    };
    desc.js.needs_clone = target.js.needs_clone;
    desc.js.enum_repr = target.js.enum_repr;
    desc.js.pointer_form = target.js.pointer_form;
    desc.js.byte_element = target.js.byte_element;
    desc.js.unsized_tail = target.js.unsized_tail;
    desc.js.crosses_transparent_union = crosses_union;
}

/// Candidate 2-variant enum eligible for bottom-up `NullNiche` / `SentinelNiche` selection.
struct NicheCandidate {
    depth: u32,
    id: TypeId,
    none_variant: u32,
    some_variant: u32,
    some_field: u32,
    payload_ty: TypeId,
    /// True when the `none_variant` is uninhabited (e.g. `ControlFlow<Ordering, Infallible>`,
    /// `Result<T, Infallible>`). If niche selection fails (e.g. chunked build with null-inhabiting
    /// payload), such untagged `Variants::Single` enums must stay `EnumRepr::Tag` rather than
    /// falling back to `IntTag`.
    single_inhabited_untagged: bool,
}

/// Computes canonical bottom-up enum representation decisions over `global_types`.
fn select_enum_reprs(
    table: &BTreeMap<JsName, LinkItem>,
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    audit: &TypeEscapeAudit,
    opts: &Opts,
) -> EnumReprPlan {
    let mut plan = EnumReprPlan::default();

    // Collect eligible internal `EnumRepr::Tag` enums.
    let mut candidates: Vec<TypeId> = Vec::new();
    let mut niche_candidates: Vec<NicheCandidate> = Vec::new();
    for (&id, desc) in global_types {
        if audit.is_enum_pinned(id)
            || desc.abi() == NominalAbi::C
            || desc.boundary() != PinnedBoundary::None
            || desc.js.transparent.is_some()
        {
            continue;
        }
        let Some(WireEnumRepr::Tag { fieldless }) = desc.js.enum_repr else {
            continue;
        };
        let TypeKind::Adt {
            kind:
                AdtKind::Enum {
                    variants,
                    tag_layout,
                    ..
                },
            ..
        } = &desc.kind
        else {
            continue;
        };
        if variants.len() < 2 {
            continue;
        }
        let untagged = tag_layout.is_untagged();
        let inhabited_indices: Vec<usize> = variants
            .iter()
            .enumerate()
            .filter_map(|(idx, v)| {
                (!v.fields
                    .iter()
                    .any(|f| is_uninhabited_global(f.ty, global_types)))
                .then_some(idx)
            })
            .collect();
        if inhabited_indices.len() == 1 {
            // Single-inhabited-variant 2-variant enum (e.g. `ControlFlow<Ordering, Infallible>`,
            // `Result<T, Infallible>`): unbox the sole inhabited single-non-ZST payload via
            // `NullNiche` / `SentinelNiche` so values never allocate `{ TAG, _0 }` wrappers.
            if !fieldless && variants.len() == 2 {
                let some_idx = inhabited_indices[0];
                let none_idx = 1 - some_idx;
                if let Some((some_field, payload_ty)) =
                    single_non_zst_field(&variants[some_idx].fields, global_types)
                {
                    if !is_zst_global(payload_ty, global_types)
                        && !is_uninhabited_global(payload_ty, global_types)
                    {
                        niche_candidates.push(NicheCandidate {
                            depth: transparent_enum_depth(payload_ty, global_types),
                            id,
                            none_variant: none_idx as u32,
                            some_variant: some_idx as u32,
                            some_field,
                            payload_ty,
                            single_inhabited_untagged: untagged,
                        });
                    }
                }
            }
            continue;
        }
        if untagged || inhabited_indices.len() < 2 {
            continue;
        }
        candidates.push(id);
    }

    // Pass A: All-ZST-field enums -> `IntTag { fieldless: true }`; 2-variant option-like enums ->
    // Pass B; everything else -> Pass C.
    let mut remaining_tag_enums: Vec<(TypeId, bool)> = Vec::new();
    for id in candidates {
        let desc = &global_types[&id];
        let Some(WireEnumRepr::Tag { fieldless }) = desc.js.enum_repr else {
            continue;
        };
        let TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &desc.kind
        else {
            continue;
        };
        if !fieldless
            && variants
                .iter()
                .all(|v| v.fields.iter().all(|f| is_zst_global(f.ty, global_types)))
        {
            plan.decisions
                .insert(id, SpecializedEnumRepr::IntTag { fieldless: true });
            continue;
        }
        if !fieldless && variants.len() == 2 {
            let v0_zst = variants[0]
                .fields
                .iter()
                .all(|f| is_zst_global(f.ty, global_types));
            let v1_zst = variants[1]
                .fields
                .iter()
                .all(|f| is_zst_global(f.ty, global_types));
            let niche = if v0_zst {
                single_non_zst_field(&variants[1].fields, global_types).map(
                    |(some_field, payload_ty)| NicheCandidate {
                        depth: transparent_enum_depth(payload_ty, global_types),
                        id,
                        none_variant: 0,
                        some_variant: 1,
                        some_field,
                        payload_ty,
                        single_inhabited_untagged: false,
                    },
                )
            } else if v1_zst {
                single_non_zst_field(&variants[0].fields, global_types).map(
                    |(some_field, payload_ty)| NicheCandidate {
                        depth: transparent_enum_depth(payload_ty, global_types),
                        id,
                        none_variant: 1,
                        some_variant: 0,
                        some_field,
                        payload_ty,
                        single_inhabited_untagged: false,
                    },
                )
            } else {
                None
            };
            if let Some(cand) = niche {
                if !is_zst_global(cand.payload_ty, global_types)
                    && !is_uninhabited_global(cand.payload_ty, global_types)
                {
                    niche_candidates.push(cand);
                    continue;
                }
            }
        }
        remaining_tag_enums.push((id, fieldless));
    }

    // Pass B: NullNiche / SentinelNiche in ascending nesting depth so inner `Option<T>` is decided
    // before `Option<Option<T>>` / `Option<ManuallyDrop<Option<T>>>`.
    let sentinel_candidate = (!crate::link::is_chunked(opts, table))
        .then(|| NamePool::from_table(table).alloc_suffixed("$sn"))
        .flatten();
    niche_candidates.sort_by_key(|c| (c.depth, c.id));
    for cand in niche_candidates {
        let is_vtable_concrete = audit.has(cand.id, TypeEscapeFlags::VTABLE_CONCRETE);
        if cand.some_field == 0
            && !may_inhabit_null(cand.payload_ty, global_types, audit, &plan.decisions)
            && (!is_vtable_concrete
                || payload_is_non_object_primitive(cand.payload_ty, global_types, &plan.decisions))
        {
            plan.decisions.insert(
                cand.id,
                SpecializedEnumRepr::NullNiche {
                    none_variant: cand.none_variant,
                    some_variant: cand.some_variant,
                },
            );
        } else if !is_vtable_concrete
            && sentinel_candidate.is_some()
            && !may_inhabit_sentinel_none(cand.payload_ty, global_types, &plan.decisions)
        {
            plan.decisions.insert(
                cand.id,
                SpecializedEnumRepr::SentinelNiche {
                    none_variant: cand.none_variant,
                    some_variant: cand.some_variant,
                    some_field: cand.some_field,
                },
            );
        } else if !cand.single_inhabited_untagged {
            remaining_tag_enums.push((cand.id, false));
        }
    }
    if plan.sentinel_niche_count() > 0 {
        plan.sentinel_none = sentinel_candidate;
    }

    // Pass C: All remaining internal `WireEnumRepr::Tag` enums -> `SpecializedEnumRepr::IntTag`.
    for (id, fieldless) in remaining_tag_enums {
        plan.decisions
            .insert(id, SpecializedEnumRepr::IntTag { fieldless });
    }

    // Pass D: Identify deeply immutable `>=2`-variant `IntTag { fieldless: false }` enums so
    // lowering can set `needs_clone = false` and hoist fieldless variants to shared singletons.
    collect_immutable_int_tag_enums(&mut plan, global_types, audit);

    plan
}

/// Identifies deeply immutable `>=2`-variant `IntTag { fieldless: false }` enums so lowering can
/// set `needs_clone = false` and hoist fieldless variants to shared singletons.
///
/// JS primitive values (`u32`, `f64`, `bool`, `char`, `IntTag { fieldless: true }`,
/// `NullNiche`/`SentinelNiche` over those, non-fat `&T`) are immutable by value even if the
/// same primitive type appears as a field of some other `&mut`-borrowed struct/enum, whereas
/// `UnsafeCell` wrappers along any transparent chain are always rejected.
fn collect_immutable_int_tag_enums(
    plan: &mut EnumReprPlan,
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    audit: &TypeEscapeAudit,
) {
    let effective_direct_immutable = |ty: TypeId| -> bool {
        let mut cur = ty;
        let mut seen = TypeCycleGuard::default();
        while seen.insert(cur) {
            if audit.has(cur, TypeEscapeFlags::UNSAFE_CELL) {
                return false;
            }
            let Some(d) = global_types.get(&cur) else {
                return false;
            };
            if d.layout.is_zst() {
                return true;
            }
            if let Some(next) = transparent_step(d) {
                cur = next;
                continue;
            }
            match effective_repr(cur, d, &plan.decisions) {
                Some(EnumRepr::IntTag { fieldless: true }) => return true,
                Some(EnumRepr::NullNiche { some_variant, .. }) => {
                    let TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    } = &d.kind
                    else {
                        return false;
                    };
                    let Some(f) = variants
                        .get(some_variant as usize)
                        .and_then(|v| v.fields.first())
                    else {
                        return false;
                    };
                    cur = f.ty;
                    continue;
                }
                Some(EnumRepr::SentinelNiche {
                    some_variant,
                    some_field,
                    ..
                }) => {
                    let TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    } = &d.kind
                    else {
                        return false;
                    };
                    let Some(f) = variants
                        .get(some_variant as usize)
                        .and_then(|v| v.fields.get(some_field as usize))
                    else {
                        return false;
                    };
                    cur = f.ty;
                    continue;
                }
                _ => {
                    return !d.js.is_indirect
                        && !d.js.needs_clone
                        && matches!(
                            d.kind,
                            TypeKind::Bool
                                | TypeKind::Char
                                | TypeKind::Integer { .. }
                                | TypeKind::Float(_)
                                | TypeKind::Never
                                | TypeKind::Str
                                | TypeKind::FnDef { .. }
                                | TypeKind::FnPtr { .. }
                                | TypeKind::Reference { mutable: false, .. }
                        );
                }
            }
        }
        false
    };

    for (&id, &repr) in &plan.decisions {
        if !matches!(repr, SpecializedEnumRepr::IntTag { fieldless: false })
            || audit.has(id, TypeEscapeFlags::MUTATED)
        {
            continue;
        }
        let Some(desc) = global_types.get(&id) else {
            continue;
        };
        if desc.layout.needs_drop() || desc.tag_key().is_some() {
            continue;
        }
        let TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &desc.kind
        else {
            continue;
        };
        if variants.len() < 2 {
            continue;
        }
        let all_payloads_immutable = variants.iter().all(|v| {
            v.fields
                .iter()
                .all(|f| is_zst_global(f.ty, global_types) || effective_direct_immutable(f.ty))
        });
        if all_payloads_immutable {
            plan.immutable_int_tag_enums.insert(id);
        }
    }
}

/// Applies `plan` (`newtype_erasures`, `decisions`, and `immutable_int_tag_enums`) to every live
/// item's `TypeTable`, deduplicating mutated `Arc<Interns>` by original pointer identity so items
/// from the same crate share one table.
fn rewrite_shared_interns(
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    plan: &EnumReprPlan,
    record_undo: bool,
) -> EnumUndoSnapshot {
    let mut undo = EnumUndoSnapshot::default();
    let mut mutated_interns: BTreeMap<InternsKey, Arc<Interns>> = BTreeMap::new();
    let mut rewritten_arcs: BTreeSet<InternsKey> = BTreeSet::new();
    // Pin replaced `Arc<Interns>` allocations until both loops finish: if an original `Arc` were
    // dropped mid-pass, the allocator (e.g. glibc tcache) could hand its exact address to a later
    // `Arc::new(cloned)`, causing ABA collisions in `mutated_interns`.
    let mut pinned_orig: Vec<Arc<Interns>> = Vec::new();
    let sentinel_str = plan.sentinel_none.as_ref().map(JsName::as_str);
    for name in reachable {
        let Some(item) = table.get_mut(name) else {
            continue;
        };
        let Some(orig_interns) = item.jir.interns() else {
            continue;
        };
        let key = InternsKey::of(orig_interns);
        if rewritten_arcs.contains(&key) {
            continue;
        }
        let shared = if let Some(cached) = mutated_interns.get(&key) {
            cached.clone()
        } else {
            let mut cloned = orig_interns.clone();
            apply_decisions_to_table(
                &mut cloned.types,
                &plan.newtype_erasures,
                &plan.decisions,
                &plan.immutable_int_tag_enums,
                sentinel_str,
            );
            let arc = Arc::new(cloned);
            rewritten_arcs.insert(InternsKey::of(&arc));
            mutated_interns.insert(key, arc.clone());
            arc
        };
        if let Some(prev) = item.jir.swap_shared_interns(shared.clone()) {
            pinned_orig.push(prev);
        }
        if !plan.newtype_erasures.is_empty() {
            if let Some(body) = item.jir.body_mut() {
                rewrite_body_const_trees_recorded(
                    name,
                    body,
                    &shared.types,
                    &plan.newtype_erasures,
                    record_undo.then_some(&mut undo.bodies),
                );
            }
        }
    }
    // Keep non-reachable items sharing any rewritten `Interns` allocation on the same `Arc` so no
    // downstream table scan can ever observe a pre-specialization `TypeTable`.
    for (name, item) in table.iter_mut() {
        let Some(orig_interns) = item.jir.interns() else {
            continue;
        };
        let key = InternsKey::of(orig_interns);
        if rewritten_arcs.contains(&key) {
            continue;
        }
        if let Some(shared) = mutated_interns.get(&key) {
            if let Some(prev) = item.jir.swap_shared_interns(shared.clone()) {
                pinned_orig.push(prev);
            }
            if !plan.newtype_erasures.is_empty() {
                if let Some(body) = item.jir.body_mut() {
                    rewrite_body_const_trees_recorded(
                        name,
                        body,
                        &shared.types,
                        &plan.newtype_erasures,
                        record_undo.then_some(&mut undo.bodies),
                    );
                }
            }
        }
    }
    drop(pinned_orig);
    undo
}

fn const_tree_has_aggregate(tree: &ConstTree) -> bool {
    match tree {
        ConstTree::Aggregate(_) => true,
        ConstTree::Variant { fields, .. }
        | ConstTree::Slice(fields)
        | ConstTree::ConstSlot {
            elements: fields, ..
        } => fields.iter().any(const_tree_has_aggregate),
        ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
            const_tree_has_aggregate(inner)
        }
        _ => false,
    }
}

fn body_has_aggregate_const(body: &Body) -> bool {
    match body {
        Body::Static(static_body) => const_tree_has_aggregate(&static_body.init),
        Body::Vtable(_) => false,
        Body::Function(fn_body) => {
            let op_has_agg = |op: &Operand| match &op.kind {
                OperandKind::Constant(Constant::Memory(tree)) => const_tree_has_aggregate(tree),
                _ => false,
            };
            fn_body.blocks.iter().any(|block| {
                block.statements.iter().any(|stmt| match &stmt.kind {
                    StatementKind::Assign { value, .. } => match value {
                        Rvalue::Use(op)
                        | Rvalue::Repeat { value: op, .. }
                        | Rvalue::Cast { value: op, .. }
                        | Rvalue::Unary { value: op, .. }
                        | Rvalue::WrapUnsafeBinder(op) => op_has_agg(op),
                        Rvalue::Binary { left, right, .. } => op_has_agg(left) || op_has_agg(right),
                        Rvalue::Aggregate { operands, .. } => operands.iter().any(op_has_agg),
                        _ => false,
                    },
                    StatementKind::Assume(op) => op_has_agg(op),
                    StatementKind::CopyNonOverlapping {
                        source,
                        destination,
                        count,
                    } => op_has_agg(source) || op_has_agg(destination) || op_has_agg(count),
                    _ => false,
                }) || match &block.terminator {
                    Terminator::Switch { discriminant, .. } => op_has_agg(discriminant),
                    Terminator::Assert { condition, .. } => op_has_agg(condition),
                    Terminator::Call(call) => {
                        call.callee.indirect_function().is_some_and(&op_has_agg)
                            || call.arguments.iter().any(op_has_agg)
                    }
                    _ => false,
                }
            })
        }
    }
}

fn rewrite_body_const_trees_recorded(
    name: &JsName,
    body: &mut Body,
    types: &TypeTable,
    erasures: &BTreeMap<TypeId, TransparentField>,
    body_undo: Option<&mut Vec<(JsName, Body)>>,
) {
    if !body_has_aggregate_const(body) {
        return;
    }
    let Some(undo) = body_undo else {
        let _ = rewrite_body_const_trees(body, types, erasures);
        return;
    };
    let snapshot = body.clone();
    if rewrite_body_const_trees(body, types, erasures) {
        undo.push((name.clone(), snapshot));
    }
}

/// Unwraps `ConstTree::Aggregate` wrappers for structs newly erased in `erasures` (without
/// stripping wrappers that were already transparent in the backend) so every downstream pass
/// (`const_fold`, `const_i64_pair`, `partial_escape`, `range`, `witness`, `constant.rs`) sees
/// canonical peeled constants. Returns `true` if at least one `ConstTree::Aggregate` was stripped.
fn rewrite_body_const_trees(
    body: &mut Body,
    types: &TypeTable,
    erasures: &BTreeMap<TypeId, TransparentField>,
) -> bool {
    let mut changed = false;
    match body {
        Body::Static(static_body) => {
            changed |=
                rewrite_const_tree(&mut static_body.init, static_body.ty, types, erasures, 0);
        }
        Body::Vtable(_) => {}
        Body::Function(fn_body) => {
            let mut rewrite_op = |op: &mut Operand| {
                if let OperandKind::Constant(Constant::Memory(tree)) = &mut op.kind {
                    changed |= rewrite_const_tree(tree, op.ty, types, erasures, 0);
                }
            };
            for block in &mut fn_body.blocks {
                for stmt in &mut block.statements {
                    match &mut stmt.kind {
                        StatementKind::Assign { value, .. } => match value {
                            Rvalue::Use(op)
                            | Rvalue::Repeat { value: op, .. }
                            | Rvalue::Cast { value: op, .. }
                            | Rvalue::Unary { value: op, .. }
                            | Rvalue::WrapUnsafeBinder(op) => rewrite_op(op),
                            Rvalue::Binary { left, right, .. } => {
                                rewrite_op(left);
                                rewrite_op(right);
                            }
                            Rvalue::Aggregate { operands, .. } => {
                                for op in operands {
                                    rewrite_op(op);
                                }
                            }
                            Rvalue::Reference { .. }
                            | Rvalue::RawPointer { .. }
                            | Rvalue::Discriminant(_)
                            | Rvalue::CopyForDeref(_)
                            | Rvalue::Reborrow { .. } => {}
                        },
                        StatementKind::Assume(op) => rewrite_op(op),
                        StatementKind::CopyNonOverlapping {
                            source,
                            destination,
                            count,
                        } => {
                            rewrite_op(source);
                            rewrite_op(destination);
                            rewrite_op(count);
                        }
                        StatementKind::SetDiscriminant { .. }
                        | StatementKind::StorageLive(_)
                        | StatementKind::StorageDead(_)
                        | StatementKind::Nop => {}
                    }
                }
                match &mut block.terminator {
                    Terminator::Switch { discriminant, .. } => rewrite_op(discriminant),
                    Terminator::Assert { condition, .. } => rewrite_op(condition),
                    Terminator::Call(call) => {
                        if let Some(function) = call.callee.indirect_function_mut() {
                            rewrite_op(function);
                        }
                        for arg in &mut call.arguments {
                            rewrite_op(arg);
                        }
                    }
                    Terminator::Goto(_)
                    | Terminator::Drop { .. }
                    | Terminator::Return
                    | Terminator::Unreachable
                    | Terminator::UnwindResume
                    | Terminator::UnwindTerminate(_)
                    | Terminator::FalseEdge { .. }
                    | Terminator::FalseUnwind { .. } => {}
                }
            }
        }
    }
    changed
}

fn rewrite_const_tree(
    tree: &mut ConstTree,
    ty: TypeId,
    types: &TypeTable,
    erasures: &BTreeMap<TypeId, TransparentField>,
    depth: u32,
) -> bool {
    if depth > 256 {
        return false;
    }
    let Some(desc) = types.get(ty) else {
        return false;
    };
    if let Some(&tf) = erasures.get(&ty) {
        let mut changed = false;
        if let ConstTree::Aggregate(fields) = tree {
            if let TypeKind::Adt {
                kind: AdtKind::Struct {
                    fields: sfields, ..
                },
                ..
            } = &desc.kind
            {
                let idx = tf.field as usize;
                if fields.len() == sfields.len() && idx < fields.len() {
                    let inner = std::mem::replace(&mut fields[idx], ConstTree::Unit);
                    *tree = inner;
                    changed = true;
                }
            }
        }
        changed |= rewrite_const_tree(tree, tf.ty, types, erasures, depth + 1);
        return changed;
    }
    // Pre-existing backend-transparent wrappers and pattern types were already peeled by
    // `backend/src/jir/encode/constant.rs::const_tree`, so do NOT strip `ConstTree::Aggregate`.
    if let Some(tf) = desc.js.transparent {
        if tf.ty != ty {
            return rewrite_const_tree(tree, tf.ty, types, erasures, depth + 1);
        }
        return false;
    }
    if let TypeKind::Pattern(base) = desc.kind {
        if base != ty {
            return rewrite_const_tree(tree, base, types, erasures, depth + 1);
        }
        return false;
    }

    let mut changed = false;
    match tree {
        ConstTree::Aggregate(fields) => match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields: af, .. } | AdtKind::Union { fields: af, .. },
                ..
            } => {
                for (sub, fd) in fields.iter_mut().zip(af) {
                    changed |= rewrite_const_tree(sub, fd.ty, types, erasures, depth + 1);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                if let Some(v) = variants.first() {
                    for (sub, fd) in fields.iter_mut().zip(&v.fields) {
                        changed |= rewrite_const_tree(sub, fd.ty, types, erasures, depth + 1);
                    }
                }
            }
            TypeKind::Tuple(elems) => {
                for (sub, &e_ty) in fields.iter_mut().zip(elems) {
                    changed |= rewrite_const_tree(sub, e_ty, types, erasures, depth + 1);
                }
            }
            TypeKind::Array { element, .. } => {
                let elem = *element;
                for sub in fields.iter_mut() {
                    changed |= rewrite_const_tree(sub, elem, types, erasures, depth + 1);
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for (sub, &u_ty) in fields.iter_mut().zip(upvars) {
                    changed |= rewrite_const_tree(sub, u_ty, types, erasures, depth + 1);
                }
            }
            _ => {}
        },
        ConstTree::ConstSlot { elements, .. } => {
            if let TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } =
                desc.kind
            {
                for sub in elements.iter_mut() {
                    changed |= rewrite_const_tree(sub, pointee, types, erasures, depth + 1);
                }
            }
        }
        ConstTree::Variant { variant, fields } => {
            if let TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } = &desc.kind
            {
                if let Some(v) = variants.get(*variant as usize) {
                    for (sub, fd) in fields.iter_mut().zip(&v.fields) {
                        changed |= rewrite_const_tree(sub, fd.ty, types, erasures, depth + 1);
                    }
                }
            }
        }
        ConstTree::Reference(inner) => {
            if let TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } =
                desc.kind
            {
                changed |= rewrite_const_tree(inner, pointee, types, erasures, depth + 1);
            }
        }
        ConstTree::Slice(elems) => {
            let elem_ty = match desc.kind {
                TypeKind::Slice(e) | TypeKind::Array { element: e, .. } => Some(e),
                TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                    match types.get(types.peeled(pointee)).map(|d| &d.kind) {
                        Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => Some(*e),
                        _ => Some(pointee),
                    }
                }
                _ => None,
            };
            if let Some(e) = elem_ty {
                for sub in elems.iter_mut() {
                    changed |= rewrite_const_tree(sub, e, types, erasures, depth + 1);
                }
            }
        }
        ConstTree::Dyn { data, concrete, .. } => {
            let concrete_ty = *concrete;
            if let ConstTree::Reference(inner) = data.as_mut() {
                changed |= rewrite_const_tree(inner, concrete_ty, types, erasures, depth + 1);
            } else {
                changed |= rewrite_const_tree(data, concrete_ty, types, erasures, depth + 1);
            }
        }
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. }
        | ConstTree::Global { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. } => {}
    }
    changed
}

fn is_zst_global(ty: TypeId, global: &BTreeMap<TypeId, TypeDescriptor>) -> bool {
    global.get(&ty).is_some_and(|d| d.layout.is_zst())
}

fn is_uninhabited_global(ty: TypeId, global: &BTreeMap<TypeId, TypeDescriptor>) -> bool {
    is_uninhabited_global_at(ty, global, 0)
}

fn is_uninhabited_global_at(
    ty: TypeId,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    depth: usize,
) -> bool {
    if depth > 16 {
        return false;
    }
    let peeled = peel_global(ty, global);
    match global.get(&peeled).map(|d| &d.kind) {
        Some(TypeKind::Never) => true,
        Some(TypeKind::Pattern(base)) => is_uninhabited_global_at(*base, global, depth + 1),
        Some(TypeKind::Tuple(elements)) => elements
            .iter()
            .any(|e| is_uninhabited_global_at(*e, global, depth + 1)),
        Some(TypeKind::Array { element, length }) => {
            *length > 0 && is_uninhabited_global_at(*element, global, depth + 1)
        }
        Some(TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        }) => fields
            .iter()
            .any(|f| is_uninhabited_global_at(f.ty, global, depth + 1)),
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        }) => variants.iter().all(|variant| {
            variant
                .fields
                .iter()
                .any(|f| is_uninhabited_global_at(f.ty, global, depth + 1))
        }),
        _ => false,
    }
}

fn single_non_zst_field(
    fields: &[FieldDescriptor],
    global: &BTreeMap<TypeId, TypeDescriptor>,
) -> Option<(u32, TypeId)> {
    let mut found = None;
    for (idx, field) in fields.iter().enumerate() {
        if is_zst_global(field.ty, global) {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some((idx as u32, field.ty));
    }
    found
}

/// Counts transparent + single-field-enum nesting depth so `Option<T>` is decided before
/// `Option<Option<T>>` / `Option<ManuallyDrop<Option<T>>>`.
fn transparent_enum_depth(mut ty: TypeId, global: &BTreeMap<TypeId, TypeDescriptor>) -> u32 {
    let mut depth = 0u32;
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(desc) = global.get(&ty) else {
            break;
        };
        if let Some(next) = transparent_step(desc) {
            depth += 1;
            ty = next;
            continue;
        }
        if let TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &desc.kind
        {
            if variants.len() == 2 {
                let next = single_non_zst_field(&variants[0].fields, global)
                    .or_else(|| single_non_zst_field(&variants[1].fields, global))
                    .map(|(_, inner)| inner);
                if let Some(inner) = next {
                    depth += 1;
                    ty = inner;
                    continue;
                }
            }
        }
        break;
    }
    depth
}

fn effective_repr(
    ty: TypeId,
    desc: &TypeDescriptor,
    decisions: &BTreeMap<TypeId, SpecializedEnumRepr>,
) -> Option<EnumRepr> {
    decisions
        .get(&ty)
        .copied()
        .map(EnumRepr::from)
        .or_else(|| desc.js.enum_repr.map(EnumRepr::from))
}

/// Whether JS `null` could ever be a valid runtime value of `ty`.
fn may_inhabit_null(
    mut ty: TypeId,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    audit: &TypeEscapeAudit,
    decisions: &BTreeMap<TypeId, SpecializedEnumRepr>,
) -> bool {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(desc) = global.get(&ty) else {
            return true;
        };
        if desc.boundary() != PinnedBoundary::None {
            return true;
        }
        if desc.js.transparent.is_some() && audit.has(ty, TypeEscapeFlags::HOST_BOUNDARY) {
            return true;
        }
        if matches!(
            desc.kind,
            TypeKind::Opaque | TypeKind::Foreign(_) | TypeKind::Never
        ) {
            return true;
        }
        if matches!(
            decisions.get(&ty),
            Some(SpecializedEnumRepr::NullNiche { .. } | SpecializedEnumRepr::SentinelNiche { .. })
        ) {
            return true;
        }
        if let Some(next) = transparent_step(desc) {
            ty = next;
            continue;
        }
        return false;
    }
    true
}

/// Whether every runtime value of `ty` is a JS non-object primitive (`typeof v !== "object"`),
/// so `place.rs::tail_place_dynamic` always classifies a `NullNiche` enum over `ty` as direct
/// (`v === null || typeof v !== "object"`).
fn payload_is_non_object_primitive(
    mut ty: TypeId,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    decisions: &BTreeMap<TypeId, SpecializedEnumRepr>,
) -> bool {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(desc) = global.get(&ty) else {
            return false;
        };
        if let Some(next) = transparent_step(desc) {
            ty = next;
            continue;
        }
        if matches!(
            effective_repr(ty, desc, decisions),
            Some(
                EnumRepr::Number { .. }
                    | EnumRepr::Tag { fieldless: true }
                    | EnumRepr::IntTag { fieldless: true }
            )
        ) {
            return true;
        }
        return !desc.js.is_indirect
            && matches!(
                desc.kind,
                TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Never
                    | TypeKind::FnDef { .. }
                    | TypeKind::FnPtr { .. }
            );
    }
    false
}

/// Whether our private module-scope sentinel (`const $sn = {};`) could ever be a valid runtime
/// value of `ty`.
fn may_inhabit_sentinel_none(
    mut ty: TypeId,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    decisions: &BTreeMap<TypeId, SpecializedEnumRepr>,
) -> bool {
    let mut seen = TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(desc) = global.get(&ty) else {
            return true;
        };
        if matches!(
            desc.kind,
            TypeKind::Opaque | TypeKind::Foreign(_) | TypeKind::Never
        ) {
            return true;
        }
        match effective_repr(ty, desc, decisions) {
            Some(EnumRepr::SentinelNiche { .. }) => return true,
            Some(EnumRepr::NullNiche { some_variant, .. }) => {
                let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                else {
                    return true;
                };
                let Some(payload_ty) = variants
                    .get(some_variant as usize)
                    .and_then(|v| v.fields.first())
                    .map(|f| f.ty)
                else {
                    return true;
                };
                ty = payload_ty;
                continue;
            }
            _ => {}
        }
        if let Some(next) = transparent_step(desc) {
            ty = next;
            continue;
        }
        return false;
    }
    true
}

fn option_ref_inner_pointee(
    local: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    ty: TypeId,
) -> Option<TypeId> {
    let desc = lookup_desc(peel_global(ty, global), local, global)?;
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    let some_field = variants.iter().find(|v| v.fields.len() == 1)?.fields[0].ty;
    let ref_desc = lookup_desc(peel_global(some_field, global), local, global)?;
    match ref_desc.kind {
        TypeKind::Reference { pointee, .. } => Some(pointee),
        _ => None,
    }
}

fn slice_of_ref_pointee(
    local: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    ty: TypeId,
) -> Option<TypeId> {
    let ref_desc = lookup_desc(peel_global(ty, global), local, global)?;
    let TypeKind::Reference { pointee, .. } = ref_desc.kind else {
        return None;
    };
    let slice_desc = lookup_desc(peel_global(pointee, global), local, global)?;
    let TypeKind::Slice(elem) = slice_desc.kind else {
        return None;
    };
    let elem_desc = lookup_desc(peel_global(elem, global), local, global)?;
    match elem_desc.kind {
        TypeKind::Reference { pointee, .. } => Some(pointee),
        _ => None,
    }
}

fn reachable_mir_blocks(body: &Body, fold_runtime_checks: bool) -> BTreeSet<BlockId> {
    let mut visited = BTreeSet::new();
    let Some(fn_body) = body.as_fn() else {
        return visited;
    };
    let blocks = &fn_body.blocks;
    if blocks.is_empty() {
        return visited;
    }
    let mut work = vec![BlockId(0)];
    while let Some(bid) = work.pop() {
        if !visited.insert(bid) {
            continue;
        }
        let Some(block) = blocks.get(bid) else {
            continue;
        };
        let mut const_locals: BTreeMap<LocalId, u128> = BTreeMap::new();
        if fold_runtime_checks {
            for stmt in &block.statements {
                match &stmt.kind {
                    StatementKind::Assign { destination, value } => {
                        if destination.projection.contains(&Projection::Deref) {
                            const_locals.clear();
                        } else if destination.projection.is_empty() {
                            match value {
                                Rvalue::Use(op) => match &op.kind {
                                    OperandKind::RuntimeCheck(v) => {
                                        const_locals.insert(destination.local, u128::from(*v));
                                    }
                                    OperandKind::Constant(Constant::Scalar { bits, .. }) => {
                                        const_locals.insert(destination.local, *bits);
                                    }
                                    _ => {
                                        const_locals.remove(&destination.local);
                                    }
                                },
                                Rvalue::Reference { place, .. }
                                | Rvalue::RawPointer { place, .. }
                                | Rvalue::Reborrow { place, .. } => {
                                    const_locals.remove(&destination.local);
                                    const_locals.remove(&place.local);
                                }
                                _ => {
                                    const_locals.remove(&destination.local);
                                }
                            }
                        } else {
                            const_locals.remove(&destination.local);
                        }
                    }
                    StatementKind::CopyNonOverlapping { .. } => {
                        const_locals.clear();
                    }
                    _ => {}
                }
            }
        }
        let push_unwind = |u: Unwind, work: &mut Vec<BlockId>| {
            if let Unwind::Cleanup(b) = u {
                work.push(b);
            }
        };
        match &block.terminator {
            Terminator::Goto(b)
            | Terminator::FalseEdge { real: b, .. }
            | Terminator::FalseUnwind { real: b, .. } => {
                work.push(*b);
            }
            Terminator::Switch {
                discriminant,
                targets,
                otherwise,
            } => {
                let folded = if fold_runtime_checks {
                    match &discriminant.kind {
                        OperandKind::RuntimeCheck(v) => Some(u128::from(*v)),
                        OperandKind::Constant(Constant::Scalar { bits, .. }) => Some(*bits),
                        OperandKind::Copy(p) | OperandKind::Move(p) if p.projection.is_empty() => {
                            const_locals.get(&p.local).copied()
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(val) = folded {
                    let target = targets
                        .iter()
                        .find_map(|&(bits, b)| (bits == val).then_some(b))
                        .unwrap_or(*otherwise);
                    work.push(target);
                } else {
                    work.push(*otherwise);
                    for &(_, b) in targets {
                        work.push(b);
                    }
                }
            }
            Terminator::Call(call) => {
                if let Some(t) = call.target {
                    work.push(t);
                }
                push_unwind(call.unwind, &mut work);
            }
            Terminator::Drop {
                target,
                unwind,
                async_drop,
                ..
            } => {
                work.push(*target);
                push_unwind(*unwind, &mut work);
                if let Some(b) = async_drop {
                    work.push(*b);
                }
            }
            Terminator::Assert {
                condition,
                expected,
                target,
                unwind,
                ..
            } => {
                work.push(*target);
                let proven_ok = fold_runtime_checks
                    && match &condition.kind {
                        OperandKind::RuntimeCheck(v) => *v == *expected,
                        OperandKind::Copy(p) | OperandKind::Move(p) if p.projection.is_empty() => {
                            const_locals
                                .get(&p.local)
                                .is_some_and(|&bits| (bits != 0) == *expected)
                        }
                        _ => false,
                    };
                if !proven_ok {
                    push_unwind(*unwind, &mut work);
                }
            }
            Terminator::Return
            | Terminator::Unreachable
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_) => {}
        }
    }
    visited
}

/// Applies `newtype_erasures`, `decisions`, and `immutable_int_tag_enums` to one `TypeTable`,
/// cascading to transparent/pattern wrappers and references whose pointee transitioned from
/// `is_indirect = true` to `false`.
fn apply_decisions_to_table(
    table: &mut TypeTable,
    newtype_erasures: &BTreeMap<TypeId, TransparentField>,
    decisions: &BTreeMap<TypeId, SpecializedEnumRepr>,
    immutable_int_tag_enums: &BTreeSet<TypeId>,
    sentinel_none: Option<&str>,
) {
    // Pass 0: Erase single-non-ZST-field newtypes in ascending wrapper depth order, then cascade
    // `peeled` and JS facts onto any pre-existing outer transparent / `Pattern` wrappers.
    if !newtype_erasures.is_empty() {
        let mut ordered: Vec<(u32, TypeId, TransparentField)> = newtype_erasures
            .iter()
            .filter(|(&id, _)| table.get(id).is_some())
            .map(|(&id, &tf)| {
                let depth = newtype_chain_depth(id, newtype_erasures, |t| {
                    table.get(t).and_then(transparent_step)
                });
                (depth, id, tf)
            })
            .collect();
        ordered.sort_by_key(|&(d, id, _)| (d, id));

        for (_, id, tf) in ordered {
            let target_peeled = table.peeled(tf.ty);
            let Some(target) = table.get(target_peeled).cloned() else {
                continue;
            };
            if let Some(desc) = table.get_mut(id) {
                apply_transparent_facts(desc, tf, &target);
            }
        }

        let outer_wrappers: Vec<(TypeId, TypeId)> = table
            .descriptors()
            .iter()
            .filter_map(|desc| {
                if desc.js.peeled == desc.id {
                    return None;
                }
                let next_peeled = table.peeled(desc.js.peeled);
                (next_peeled != desc.js.peeled).then_some((desc.id, next_peeled))
            })
            .collect();
        for (id, new_peeled) in outer_wrappers {
            let Some(target) = table.get(new_peeled).cloned() else {
                continue;
            };
            if let Some(desc) = table.get_mut(id) {
                copy_peeled_facts(desc, &target);
            }
        }
    }

    // Pass 1a: `IntTag { fieldless: true }` first so `needs_clone` is false when `NullNiche` /
    // `SentinelNiche` queries its payload.
    for (&id, &repr) in decisions {
        if let SpecializedEnumRepr::IntTag { fieldless: true } = repr {
            if table.get(id).is_some() {
                table.set_specialized_enum_repr(id, repr);
            }
            if let Some(desc) = table.get_mut(id) {
                desc.js.is_indirect = false;
                desc.js.needs_clone = false;
            }
        }
    }

    // Pass 1b: `NullNiche` before `SentinelNiche`, so `Option<Option<T>>` (`SentinelNiche`)
    // reads the updated `needs_clone` of its inner `NullNiche` `Option<T>`.
    let null_niche_updates: Vec<(TypeId, SpecializedEnumRepr, bool)> = decisions
        .iter()
        .filter_map(|(&id, &repr)| {
            let SpecializedEnumRepr::NullNiche { some_variant, .. } = repr else {
                return None;
            };
            let desc = table.get(id)?;
            let TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } = &desc.kind
            else {
                return None;
            };
            let payload_ty = variants.get(some_variant as usize)?.fields.first()?.ty;
            let payload_needs_clone = table.needs_clone(table.peeled(payload_ty));
            Some((id, repr, payload_needs_clone))
        })
        .collect();
    for (id, repr, payload_needs_clone) in null_niche_updates {
        table.set_specialized_enum_repr(id, repr);
        if let Some(desc) = table.get_mut(id) {
            desc.js.is_indirect = false;
            desc.js.needs_clone = payload_needs_clone;
        }
    }
    let sentinel_niche_updates: Vec<(TypeId, SpecializedEnumRepr, bool)> = decisions
        .iter()
        .filter_map(|(&id, &repr)| {
            let SpecializedEnumRepr::SentinelNiche {
                some_variant,
                some_field,
                ..
            } = repr
            else {
                return None;
            };
            let desc = table.get(id)?;
            let TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } = &desc.kind
            else {
                return None;
            };
            let payload_ty = variants
                .get(some_variant as usize)?
                .fields
                .get(some_field as usize)?
                .ty;
            let payload_needs_clone = table.needs_clone(table.peeled(payload_ty));
            Some((id, repr, payload_needs_clone))
        })
        .collect();
    for (id, repr, payload_needs_clone) in sentinel_niche_updates {
        table.set_specialized_enum_repr(id, repr);
        if let Some(desc) = table.get_mut(id) {
            desc.js.is_indirect = false;
            desc.js.needs_clone = payload_needs_clone;
        }
    }
    for (&id, &repr) in decisions {
        if let SpecializedEnumRepr::IntTag { fieldless: false } = repr {
            if table.get(id).is_some() {
                table.set_specialized_enum_repr(id, repr);
            }
            if let Some(desc) = table.get_mut(id) {
                if immutable_int_tag_enums.contains(&id) {
                    desc.js.needs_clone = false;
                }
            }
        }
    }
    table.set_sentinel_none(sentinel_none.map(str::to_owned));

    // Pass 2: Cascade enum facts to transparent and `Pattern` wrappers whose `peeled` changed.
    let wrapper_updates: Vec<(TypeId, Option<SpecializedEnumRepr>, bool, bool)> = table
        .descriptors()
        .iter()
        .filter_map(|desc| {
            let peeled = desc.js.peeled;
            if peeled == desc.id
                || (!decisions.contains_key(&peeled) && !immutable_int_tag_enums.contains(&peeled))
            {
                return None;
            }
            let target = table.get(peeled)?;
            let is_indirect = if desc.js.crosses_transparent_union {
                false
            } else {
                target.js.is_indirect
            };
            Some((
                desc.id,
                table.specialized_enum_repr(peeled),
                is_indirect,
                target.js.needs_clone,
            ))
        })
        .collect();
    for (id, spec_repr, is_indirect, needs_clone) in wrapper_updates {
        if let Some(spec) = spec_repr {
            table.set_specialized_enum_repr(id, spec);
        }
        if let Some(desc) = table.get_mut(id) {
            desc.js.is_indirect = is_indirect;
            desc.js.needs_clone = needs_clone;
        }
    }

    // Pass 3: Cascade `PointerForm::Thin -> PointerForm::Slot` on references whose pointee became
    // direct (`!is_indirect`), then propagate updated `pointer_form` to transparent wrappers.
    let ref_updates: Vec<TypeId> = table
        .descriptors()
        .iter()
        .filter_map(|desc| {
            if desc.js.pointer_form != Some(PointerForm::Thin) {
                return None;
            }
            let TypeKind::Reference { pointee, .. } = desc.kind else {
                return None;
            };
            if table.is_indirect(pointee) || !value::is_slot_pointee(table, pointee) {
                return None;
            }
            if value::is_str(table, pointee)
                || table.unsized_tail(pointee).is_some()
                || matches!(
                    value::kind(table, pointee),
                    Some(TypeKind::Slice(_) | TypeKind::Dynamic { .. })
                )
            {
                return None;
            }
            Some(desc.id)
        })
        .collect();
    for id in ref_updates {
        if let Some(desc) = table.get_mut(id) {
            desc.js.pointer_form = Some(PointerForm::Slot);
        }
    }

    let ptr_wrapper_updates: Vec<(TypeId, Option<PointerForm>)> = table
        .descriptors()
        .iter()
        .filter_map(|desc| {
            let peeled = desc.js.peeled;
            if peeled == desc.id {
                return None;
            }
            let target = table.get(peeled)?;
            if target.js.pointer_form != desc.js.pointer_form {
                Some((desc.id, target.js.pointer_form))
            } else {
                None
            }
        })
        .collect();
    for (id, pointer_form) in ptr_wrapper_updates {
        if let Some(desc) = table.get_mut(id) {
            desc.js.pointer_form = pointer_form;
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-block JIR fixtures inline"
)]
mod tests {
    use super::*;
    use crate::item::{ItemMap, LinkJir, Linkage};
    use crate::opts::Profile;
    use rcgjs_object::jir::interns::StrId;
    use rcgjs_object::jir::semantic::{
        AbiSignature, BasicBlock, BlockId, Body, BodySemantic, DefinitionId, DirectItemRef,
        DropGlueLoop, FnBody, Place, Signature, StaticBody, StaticPath, StaticRef, Terminator,
    };
    use rcgjs_object::jir::types::{
        AdtKind, AdtMeta, CoroutineDesc, DropKind, EnumTagLayout, FieldDescriptor, IntFacts,
        IntWidth, JsFacts, LayoutFacts, SavedLocal, SavedLocalId, SpecializedEnumRepr,
        TransparentField, VariantDescriptor, WireEnumRepr,
    };

    fn base_facts(id: TypeId) -> JsFacts {
        JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
    }

    fn unit_desc(id: TypeId) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_facts(id),
        }
    }

    fn u32_desc(id: TypeId) -> TypeDescriptor {
        let mut js = base_facts(id);
        js.int = Some(IntFacts {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W32,
        });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    }

    fn option_desc(
        id: TypeId,
        payload_ty: TypeId,
        none_name: StrId,
        some_name: StrId,
        f0_name: StrId,
    ) -> TypeDescriptor {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                args: vec![payload_ty],
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: none_name,
                            fields: Vec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: some_name,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: payload_ty,
                                offset: 4,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    }

    fn ref_desc(id: TypeId, pointee: TypeId, form: PointerForm) -> TypeDescriptor {
        let mut js = base_facts(id);
        js.pointer_form = Some(form);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    }

    fn dummy_item(name: &str, interns: Arc<Interns>, arg_ty: TypeId, exported: bool) -> LinkItem {
        let js_name = JsName::new(name.to_owned());
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: if exported { 2 } else { 1 },
                },
                instantiation: 0,
            },
            locals: rcgjs_object::index_vec::IndexVec::new(),
            blocks: rcgjs_object::index_vec::IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![arg_ty],
                result: TypeId(1),
                abi: AbiSignature::default(),
            },
        });
        let linkage = if exported {
            Linkage::exported(js_name.clone())
        } else {
            Linkage::internal()
        };
        let summary = rcgjs_object::jir::summary::ItemSummary::synthetic_available(
            js_name.clone(),
            Some(body.item()),
        )
        .with_linkage(linkage.clone());
        let jir = LinkJir::from_decoded(
            summary,
            body,
            rcgjs_object::jir::origin::OriginTable::empty(StrId(0)),
            interns,
            crate::opts::StrRepr::Bytes,
        );
        LinkItem {
            name: js_name,
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage,
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            order: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        }
    }

    #[test]
    fn specializes_null_niche_int_tag_nested_option_and_protects_boundary() {
        let mut interns = Interns::default();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_opt_u32 = TypeId(3);
        let t_opt_opt_u32 = TypeId(4);
        let t_opt_unit = TypeId(5);
        let t_ref_opt_u32 = TypeId(6);
        let t_exported_opt = TypeId(7);

        let mut exported_opt = option_desc(t_exported_opt, t_u32, s_none, s_some, s_f0);
        exported_opt.id = t_exported_opt;
        exported_opt.js.peeled = t_exported_opt;

        for desc in [
            unit_desc(t_unit),
            u32_desc(t_u32),
            option_desc(t_opt_u32, t_u32, s_none, s_some, s_f0),
            option_desc(t_opt_opt_u32, t_opt_u32, s_none, s_some, s_f0),
            option_desc(t_opt_unit, t_unit, s_none, s_some, s_f0),
            ref_desc(t_ref_opt_u32, t_opt_u32, PointerForm::Thin),
            exported_opt,
        ] {
            interns.types.insert(desc);
        }
        let shared = Arc::new(interns);

        let f_int = JsName::new("internal_fn".to_owned());
        let f_exp = JsName::new("exported_fn".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            f_int.clone(),
            dummy_item("internal_fn", shared.clone(), t_opt_opt_u32, false),
        );
        table.insert(
            f_exp.clone(),
            dummy_item("exported_fn", shared, t_exported_opt, true),
        );
        let reachable = vec![f_int.clone(), f_exp];

        // OptimizerMode::Off makes zero decisions.
        let off_opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::default(),
            ..crate::opts::LinkOpts::default()
        });
        let off_plan = specialize_table(
            &mut table.clone(),
            &reachable,
            &reachable,
            &BTreeSet::new(),
            &off_opts,
        );
        assert!(off_plan.is_empty());

        // ReleaseSize runs the same unified pipeline when optimizer == On.
        let size_opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSize),
            ..crate::opts::LinkOpts::default()
        });
        let size_plan = specialize_table(
            &mut table.clone(),
            &reachable,
            &reachable,
            &BTreeSet::new(),
            &size_opts,
        );
        assert!(!size_plan.is_empty());

        // ReleaseSpeed specializes bottom-up and protects exported boundary enum.
        let spd_opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });
        let plan = specialize_table(
            &mut table,
            &reachable,
            &reachable,
            &BTreeSet::new(),
            &spd_opts,
        );
        assert_eq!(
            plan.decisions.get(&t_opt_u32),
            Some(&SpecializedEnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1
            })
        );
        assert_eq!(
            plan.decisions.get(&t_opt_opt_u32),
            Some(&SpecializedEnumRepr::SentinelNiche {
                none_variant: 0,
                some_variant: 1,
                some_field: 0,
            })
        );
        assert_eq!(plan.sentinel_none.as_ref().map(JsName::as_str), Some("$sn"));
        assert_eq!(plan.sentinel_items().len(), 1);
        assert_eq!(
            plan.decisions.get(&t_opt_unit),
            Some(&SpecializedEnumRepr::IntTag { fieldless: true })
        );
        assert!(
            !plan.decisions.contains_key(&t_exported_opt),
            "exported enum must keep baseline EnumRepr::Tag"
        );

        let updated = &table[&f_int].jir.interns().unwrap().types;
        assert!(!updated.is_indirect(t_opt_u32));
        assert!(!updated.is_indirect(t_opt_unit));
        assert!(updated.is_primitive_enum(t_opt_unit));
        assert_eq!(
            updated.get(t_ref_opt_u32).unwrap().js.pointer_form,
            Some(PointerForm::Slot),
            "&Option<u32> must cascade Thin -> Slot when Option<u32> becomes NullNiche"
        );
        assert_eq!(
            updated.enum_repr(t_exported_opt),
            Some(EnumRepr::Tag { fieldless: false })
        );
    }

    fn payload_enum_desc(
        id: TypeId,
        def_hash: u64,
        v0_name: StrId,
        v0_ty: TypeId,
        v1_name: StrId,
        v1_ty: TypeId,
        f0_name: StrId,
    ) -> TypeDescriptor {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: v0_name,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: v0_ty,
                                offset: 4,
                            }],
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v1_name,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: v1_ty,
                                offset: 4,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    }

    fn js_value_desc(id: TypeId) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 900,
                },
                args: Vec::new(),
                kind: rcgjs_object::jir::types::AdtKind::Opaque,
                meta: rcgjs_object::jir::types::AdtMeta {
                    boundary: PinnedBoundary::Host,
                    ..Default::default()
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(id),
        }
    }

    fn custom_item(
        name: &str,
        item_id: ItemId,
        semantic: BodySemantic,
        interns: Arc<Interns>,
        arguments: Vec<TypeId>,
        result: TypeId,
        blocks: Vec<BasicBlock>,
    ) -> LinkItem {
        let body = Body::Function(FnBody {
            item: item_id,
            locals: rcgjs_object::index_vec::IndexVec::new(),
            blocks: rcgjs_object::index_vec::IndexVec::from(blocks),
            semantic,
            signature: Signature {
                arguments,
                result,
                abi: AbiSignature::default(),
            },
        });
        let summary = rcgjs_object::jir::summary::ItemSummary::synthetic_available(
            JsName::from(name),
            Some(item_id),
        );
        let jir = LinkJir::from_decoded(
            summary,
            body,
            rcgjs_object::jir::origin::OriginTable::empty(StrId(0)),
            interns,
            crate::opts::StrRepr::Bytes,
        );
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            order: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        }
    }

    fn dummy_place(ty: TypeId) -> Place {
        Place {
            local: LocalId(0),
            projection: Vec::new(),
            ty,
        }
    }

    fn dummy_operand(ty: TypeId) -> Operand {
        Operand {
            ty,
            kind: OperandKind::Copy(dummy_place(ty)),
        }
    }

    #[test]
    fn opaque_runtime_allowlist_covers_audited_helpers_and_rejects_boundary_helpers() {
        let mut interns = Interns::default();
        for sym in [
            "write_bytes",
            "compare_bytes",
            "t_alloc_arr",
            "t_alloc_z",
            "t_realloc_arr",
            "t_realloc_arr_checked",
            "t_realloc_ta",
            "t_realloc_ta_checked",
            "t_dealloc_maybe",
            "t_box_new_tracked",
            "_put_plain",
            "_put_tracked",
            "rc_alloc_slice",
            "arc_alloc_slice",
            "typed_alloc_arr",
            "nstr_into_vec",
            "nstr_ascii_lower",
            "bstr_in",
            "bstr_out",
            "bstr_bytes",
            "bstr_of",
            "bstr_sub",
            "bstr_sub_from",
            "bstr_sub_to",
            "bstr_cmp",
            "bstr_cmp_range",
            "bstr_char",
            "bstr_find_char",
            "bstr_rfind_char",
            "bstr_find_str",
            "bstr_rfind_str",
            "bstr_trim",
            "bstr_trim_start",
            "bstr_trim_end",
            "js_abort",
            "abort_error",
            "panic",
            "unreachable",
            "nv_grow_u8",
            "nv_grow_i8",
            "nv_grow_u16",
            "nv_grow_i16",
            "nv_grow_u32",
            "nv_grow_i32",
            "nv_grow_f32",
            "nv_grow_f64",
            "nv_with_cap_u8",
            "nv_with_cap_i8",
            "nv_with_cap_u16",
            "nv_with_cap_i16",
            "nv_with_cap_u32",
            "nv_with_cap_i32",
            "nv_with_cap_f32",
            "nv_with_cap_f64",
            "nv_zeroed_u8",
            "nv_zeroed_i8",
            "nv_zeroed_u16",
            "nv_zeroed_i16",
            "nv_zeroed_u32",
            "nv_zeroed_i32",
            "nv_zeroed_f32",
            "nv_zeroed_f64",
            "nv_resize_zero_ta",
        ] {
            let id = interns.intern_str(sym);
            assert!(
                is_representation_opaque_runtime(
                    &Callee::Runtime {
                        member: id,
                        sysroot: true,
                    },
                    &interns,
                ),
                "sysroot helper `{sym}` must be representation-opaque"
            );
            assert!(
                !is_representation_opaque_runtime(
                    &Callee::Runtime {
                        member: id,
                        sysroot: false,
                    },
                    &interns,
                ),
                "non-sysroot helper `{sym}` must never be treated as opaque"
            );
        }
        for boundary in [
            "host_try",
            "host_spawn",
            "host_future_promise",
            "host_str_to_lowercase",
            "bstr_boundary",
            "bstr_ref",
            "bstr_ref_in",
            "bstr_str_in",
            "bstr_utf8_bytes",
            "map_new",
            "map_get",
            "map_set",
        ] {
            let id = interns.intern_str(boundary);
            assert!(
                !is_representation_opaque_runtime(
                    &Callee::Runtime {
                        member: id,
                        sysroot: true,
                    },
                    &interns,
                ),
                "boundary helper `{boundary}` must NOT be in is_representation_opaque_runtime"
            );
        }
    }

    #[test]
    fn opaque_runtime_host_try_async_foreign_and_dead_branch_specialize_internal_enums() {
        use rcgjs_object::jir::semantic::{Call, DirectItemRef};

        let mut interns = Interns::default();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_leaf = interns.intern_str("Leaf");
        let s_edge = interns.intern_str("Edge");
        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");
        let s_pending = interns.intern_str("Pending");
        let s_ready = interns.intern_str("Ready");
        let s_f0 = interns.intern_str("_0");
        let _s_empty = interns.intern_str("");
        let s_t_alloc_arr = interns.intern_str("t_alloc_arr");
        let s_write_bytes = interns.intern_str("write_bytes");
        let s_nv_grow_u8 = interns.intern_str("nv_grow_u8");
        let s_bstr_boundary = interns.intern_str("bstr_boundary");
        let s_host_try = interns.intern_str("rcgjs.host.try");
        let s_host_fp = interns.intern_str("rcgjs.host.futurepromise");
        let s_poll_result_key = interns.intern_str("poll_result");
        let s_poll_result_name = interns.intern_str("poll_result_fn");
        let s_panic_sym = interns.intern_str("rust_begin_unwind");
        let s_ext_sym = interns.intern_str("external_c_fn");
        let s_v1_name = interns.intern_str("v1_only_fn");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_js = TypeId(3);
        let t_entry = TypeId(4);
        let t_opt_u32 = TypeId(5);
        let t_try_res = TypeId(6);
        let t_poll_res = TypeId(7);
        let t_boundary_enum = TypeId(8);
        let t_foreign_enum = TypeId(9);
        let t_closure = TypeId(10);
        let t_coro = TypeId(11);
        let t_ref_coro = TypeId(12);

        let closure_def = DefinitionId {
            crate_id: 1,
            local_hash: 500,
        };
        let closure_item_id = ItemId {
            definition: closure_def,
            instantiation: t_closure.0,
        };
        let poll_item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 501,
            },
            instantiation: 0,
        };
        let v1_item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 502,
            },
            instantiation: 0,
        };

        let mut closure_desc = TypeDescriptor {
            id: t_closure,
            name: None,
            kind: TypeKind::Closure {
                def: closure_def,
                upvars: vec![t_entry, t_opt_u32],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(rcgjs_object::jir::types::DropKind::Structural),
            js: base_facts(t_closure),
        };
        closure_desc.js.is_indirect = true;

        let mut coro_desc = TypeDescriptor {
            id: t_coro,
            name: None,
            kind: TypeKind::Coroutine(CoroutineDesc {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 503,
                },
                upvars: vec![t_opt_u32],
                saved_locals: rcgjs_object::index_vec::IndexVec::from(vec![SavedLocal {
                    key: s_f0,
                    ty: t_entry,
                }]),
                states: vec![vec![], vec![SavedLocalId(0)]],
            }),
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_coro),
        };
        coro_desc.js.is_indirect = true;

        for desc in [
            unit_desc(t_unit),
            u32_desc(t_u32),
            js_value_desc(t_js),
            payload_enum_desc(t_entry, 200, s_leaf, t_u32, s_edge, t_u32, s_f0),
            option_desc(t_opt_u32, t_u32, s_none, s_some, s_f0),
            payload_enum_desc(t_try_res, 201, s_ok, t_u32, s_err, t_js, s_f0),
            option_desc(t_poll_res, t_try_res, s_pending, s_ready, s_f0),
            payload_enum_desc(t_boundary_enum, 202, s_leaf, t_u32, s_edge, t_u32, s_f0),
            payload_enum_desc(t_foreign_enum, 203, s_leaf, t_u32, s_edge, t_u32, s_f0),
            closure_desc,
            coro_desc,
            ref_desc(t_ref_coro, t_coro, PointerForm::Thin),
        ] {
            interns.types.insert(desc);
        }
        let shared = Arc::new(interns);

        let mk_call = |callee: Callee,
                       semantic: CallSemantic,
                       arguments: Vec<Operand>,
                       dest_ty: TypeId,
                       next: BlockId| BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Call(Call {
                callee,
                semantic,
                arguments,
                destination: dummy_place(dest_ty),
                target: Some(next),
                unwind: Unwind::Continue,
                track_caller: crate::jir::origin::CallerLocation::None,
            }),
        };

        // Main offered function exercises:
        // bb0: RuntimeCheck(false) switch -> dead bb1 (calls non-offered v1_only_fn(Entry)), live bb2
        // bb2: opaque sysroot Runtime `t_alloc_arr(Entry)`
        // bb3: opaque sysroot Runtime `write_bytes(Option<u32>)`
        // bb4: opaque sysroot Runtime `nv_grow_u8(Entry)`
        // bb5: `rcgjs.host.try(closure_capturing_Entry_and_Option)` -> Result<u32, JsValue>
        // bb6: `rcgjs.host.futurepromise(coro_saving_Entry)` with `poll_result` -> JsValue
        // bb7: internal offered `Callee::Foreign(rust_begin_unwind)` with `Option<u32>`
        // bb8: non-opaque sysroot `bstr_boundary(BoundaryEnum)` -> MUST protect BoundaryEnum
        // bb9: unresolved `Callee::Foreign(external_c_fn)` with `ForeignEnum` -> MUST protect ForeignEnum
        // bb10: Return
        let blocks = vec![
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Switch {
                    discriminant: Operand {
                        ty: t_u32,
                        kind: OperandKind::RuntimeCheck(false),
                    },
                    targets: vec![(1, BlockId(1))],
                    otherwise: BlockId(2),
                },
            },
            mk_call(
                Callee::Direct(DirectItemRef {
                    item: v1_item_id,
                    link_name: s_v1_name,
                }),
                CallSemantic::Ordinary,
                vec![dummy_operand(t_entry)],
                t_unit,
                BlockId(10),
            ),
            mk_call(
                Callee::Runtime {
                    member: s_t_alloc_arr,
                    sysroot: true,
                },
                CallSemantic::Ordinary,
                vec![dummy_operand(t_entry)],
                t_entry,
                BlockId(3),
            ),
            mk_call(
                Callee::Runtime {
                    member: s_write_bytes,
                    sysroot: true,
                },
                CallSemantic::Ordinary,
                vec![dummy_operand(t_opt_u32)],
                t_unit,
                BlockId(4),
            ),
            mk_call(
                Callee::Runtime {
                    member: s_nv_grow_u8,
                    sysroot: true,
                },
                CallSemantic::Ordinary,
                vec![dummy_operand(t_entry)],
                t_unit,
                BlockId(5),
            ),
            mk_call(
                Callee::Direct(DirectItemRef {
                    item: closure_item_id,
                    link_name: s_host_try,
                }),
                CallSemantic::Host(HostPayload::Marker {
                    section: s_host_try,
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 1,
                    },
                    helpers: Vec::new(),
                }),
                vec![dummy_operand(t_closure)],
                t_try_res,
                BlockId(6),
            ),
            mk_call(
                Callee::Direct(DirectItemRef {
                    item: poll_item_id,
                    link_name: s_host_fp,
                }),
                CallSemantic::Host(HostPayload::Marker {
                    section: s_host_fp,
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 2,
                    },
                    helpers: vec![(
                        s_poll_result_key,
                        DirectItemRef {
                            item: poll_item_id,
                            link_name: s_poll_result_name,
                        },
                    )],
                }),
                vec![dummy_operand(t_coro)],
                t_js,
                BlockId(7),
            ),
            mk_call(
                Callee::Foreign {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 99,
                    },
                    symbol: s_panic_sym,
                },
                CallSemantic::Ordinary,
                vec![dummy_operand(t_opt_u32)],
                t_unit,
                BlockId(8),
            ),
            mk_call(
                Callee::Runtime {
                    member: s_bstr_boundary,
                    sysroot: true,
                },
                CallSemantic::Ordinary,
                vec![dummy_operand(t_boundary_enum)],
                t_unit,
                BlockId(9),
            ),
            mk_call(
                Callee::Foreign {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 100,
                    },
                    symbol: s_ext_sym,
                },
                CallSemantic::Ordinary,
                vec![dummy_operand(t_foreign_enum)],
                t_unit,
                BlockId(10),
            ),
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ];

        let ret_block = vec![BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Return,
        }];

        let f_main = JsName::new("main_fn".to_owned());
        let f_closure = JsName::new("closure_body".to_owned());
        let f_closure_drop = JsName::new("closure_drop".to_owned());
        let f_poll = JsName::new("poll_result_fn".to_owned());
        let f_panic = JsName::new("rust_begin_unwind".to_owned());

        let mut table = BTreeMap::new();
        table.insert(
            f_main.clone(),
            custom_item(
                "main_fn",
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                BodySemantic::Ordinary,
                shared.clone(),
                Vec::new(),
                t_unit,
                blocks,
            ),
        );
        table.insert(
            f_closure.clone(),
            custom_item(
                "closure_body",
                closure_item_id,
                BodySemantic::Ordinary,
                shared.clone(),
                vec![t_closure],
                t_u32,
                ret_block.clone(),
            ),
        );
        table.insert(
            f_closure_drop.clone(),
            custom_item(
                "closure_drop",
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 504,
                    },
                    instantiation: 0,
                },
                BodySemantic::DropGlue {
                    ty: t_closure,
                    loop_bound: DropGlueLoop::General,
                },
                shared.clone(),
                vec![t_closure],
                t_unit,
                ret_block.clone(),
            ),
        );
        table.insert(
            f_poll.clone(),
            custom_item(
                "poll_result_fn",
                poll_item_id,
                BodySemantic::Ordinary,
                shared.clone(),
                vec![t_ref_coro, t_js],
                t_poll_res,
                ret_block.clone(),
            ),
        );
        table.insert(
            f_panic.clone(),
            custom_item(
                "rust_begin_unwind",
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 505,
                    },
                    instantiation: 0,
                },
                BodySemantic::Ordinary,
                shared,
                vec![t_opt_u32],
                t_unit,
                ret_block,
            ),
        );

        let reachable = vec![
            f_main.clone(),
            f_closure,
            f_closure_drop.clone(),
            f_poll.clone(),
            f_panic.clone(),
        ];
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });
        let mut table_unspec = table.clone();
        let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);

        assert_eq!(
            plan.decisions.get(&t_entry),
            Some(&SpecializedEnumRepr::IntTag { fieldless: false }),
            "internal payload enum behind opaque runtime/host_try/futurepromise/dead-branch must get IntTag"
        );
        assert_eq!(
            plan.decisions.get(&t_opt_u32),
            Some(&SpecializedEnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1
            }),
            "internal Option<u32> must get NullNiche"
        );
        assert!(
            !plan.decisions.contains_key(&t_try_res),
            "Result<u32, JsValue> returned by host_try must keep EnumRepr::Tag"
        );
        assert!(
            !plan.decisions.contains_key(&t_poll_res),
            "Poll<Result<u32, JsValue>> returned by poll_result must keep EnumRepr::Tag"
        );
        assert!(
            !plan.decisions.contains_key(&t_boundary_enum),
            "enum crossing bstr_boundary must keep EnumRepr::Tag"
        );
        assert!(
            !plan.decisions.contains_key(&t_foreign_enum),
            "enum crossing unresolved Callee::Foreign must keep EnumRepr::Tag"
        );

        // Negative check: if the closure body is NOT offered (v1 fallback), `rcgjs.host.try`
        // must conservatively exclude the closure's captured enums (`Entry` and `Option<u32>`).
        let offered_without_closure = vec![f_main, f_closure_drop, f_poll, f_panic];
        let fallback_plan = specialize_table(
            &mut table_unspec,
            &reachable,
            &offered_without_closure,
            &BTreeSet::new(),
            &opts,
        );
        assert!(
            !fallback_plan.decisions.contains_key(&t_entry),
            "non-offered closure body in host_try must conservatively protect captured Entry"
        );
        assert!(
            !fallback_plan.decisions.contains_key(&t_opt_u32),
            "non-offered closure body in host_try must conservatively protect captured Option<u32>"
        );
    }

    #[test]
    fn sentinel_niche_covers_option_jsvalue_nested_options_triple_fallback_and_chunks() {
        let mut interns = Interns::default();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_f1 = interns.intern_str("_1");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_js = TypeId(3);
        let t_opt_js = TypeId(4);
        let t_opt_opt_js = TypeId(5);
        let t_opt_u32 = TypeId(6);
        let t_opt_opt_u32 = TypeId(7);
        let t_opt_opt_opt_u32 = TypeId(8);
        let t_ref_opt_js = TypeId(9);
        let t_exported_opt_js = TypeId(10);
        let t_zst_prefix_opt = TypeId(11);

        let mut zst_prefix_opt = option_desc(t_zst_prefix_opt, t_u32, s_none, s_some, s_f1);
        if let TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &mut zst_prefix_opt.kind
        {
            variants[1].fields = vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: t_unit,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_f1),
                    ty: t_u32,
                    offset: 4,
                },
            ];
        }

        for desc in [
            unit_desc(t_unit),
            u32_desc(t_u32),
            js_value_desc(t_js),
            option_desc(t_opt_js, t_js, s_none, s_some, s_f0),
            option_desc(t_opt_opt_js, t_opt_js, s_none, s_some, s_f0),
            option_desc(t_opt_u32, t_u32, s_none, s_some, s_f0),
            option_desc(t_opt_opt_u32, t_opt_u32, s_none, s_some, s_f0),
            option_desc(t_opt_opt_opt_u32, t_opt_opt_u32, s_none, s_some, s_f0),
            ref_desc(t_ref_opt_js, t_opt_js, PointerForm::Thin),
            option_desc(t_exported_opt_js, t_js, s_none, s_some, s_f0),
            zst_prefix_opt,
        ] {
            interns.types.insert(desc);
        }
        let shared = Arc::new(interns);

        let f_int = JsName::new("internal_fn".to_owned());
        let f_exp = JsName::new("exported_fn".to_owned());
        let f_clash = JsName::new("$sn".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            f_int.clone(),
            dummy_item("internal_fn", shared.clone(), t_opt_opt_opt_u32, false),
        );
        table.insert(
            f_exp.clone(),
            dummy_item("exported_fn", shared.clone(), t_exported_opt_js, true),
        );
        let reachable = vec![f_int.clone(), f_exp.clone()];

        let spd_opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });
        let mut t1 = table.clone();
        let plan = specialize_table(&mut t1, &reachable, &reachable, &BTreeSet::new(), &spd_opts);

        assert_eq!(
            plan.decisions.get(&t_opt_js),
            Some(&SpecializedEnumRepr::SentinelNiche {
                none_variant: 0,
                some_variant: 1,
                some_field: 0,
            }),
            "Option<JsValue> must use SentinelNiche (host JsValue cannot equal private $sn)"
        );
        assert_eq!(
            plan.decisions.get(&t_opt_opt_js),
            Some(&SpecializedEnumRepr::IntTag { fieldless: false }),
            "Option<Option<JsValue>> must fall back to IntTag (inner already inhabits $sn)"
        );
        assert_eq!(
            plan.decisions.get(&t_opt_u32),
            Some(&SpecializedEnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            })
        );
        assert_eq!(
            plan.decisions.get(&t_opt_opt_u32),
            Some(&SpecializedEnumRepr::SentinelNiche {
                none_variant: 0,
                some_variant: 1,
                some_field: 0,
            }),
            "Option<Option<u32>> must use SentinelNiche (inner NullNiche inhabits null, not $sn)"
        );
        assert_eq!(
            plan.decisions.get(&t_opt_opt_opt_u32),
            Some(&SpecializedEnumRepr::IntTag { fieldless: false }),
            "Option<Option<Option<u32>>> must fall back to IntTag (inner inhabits both null and $sn)"
        );
        assert_eq!(
            plan.decisions.get(&t_zst_prefix_opt),
            Some(&SpecializedEnumRepr::SentinelNiche {
                none_variant: 0,
                some_variant: 1,
                some_field: 1,
            }),
            "2-variant enum with leading ZST field must use SentinelNiche at some_field=1"
        );
        assert!(
            !plan.decisions.contains_key(&t_exported_opt_js),
            "exported Option<JsValue> must stay baseline Tag"
        );
        assert_eq!(plan.sentinel_none.as_ref().map(JsName::as_str), Some("$sn"));
        let sent_items = plan.sentinel_items();
        assert_eq!(sent_items.len(), 1);
        assert_eq!(sent_items[0].name.as_str(), "$sn");
        assert!(sent_items[0].js.contains("const $sn = {};"));

        let updated = &t1[&f_int].jir.interns().unwrap().types;
        assert_eq!(updated.sentinel_none(), Some("$sn"));
        assert!(!updated.is_indirect(t_opt_js));
        assert!(!updated.needs_clone(t_opt_js));
        assert_eq!(
            updated.get(t_ref_opt_js).unwrap().js.pointer_form,
            Some(PointerForm::Slot),
            "&Option<JsValue> must cascade Thin -> Slot"
        );
        assert_eq!(
            updated.field(t_zst_prefix_opt, Some(1), 1).unwrap().key,
            FieldKey::Transparent,
            "SentinelNiche some_field projection must be FieldKey::Transparent"
        );

        // Collision avoidance when `$sn` is already taken in the program.
        let mut t_clash = table.clone();
        t_clash.insert(f_clash.clone(), dummy_item("$sn", shared, t_unit, false));
        let plan_clash = specialize_table(
            &mut t_clash,
            &[f_int.clone(), f_exp, f_clash],
            &reachable,
            &BTreeSet::new(),
            &spd_opts,
        );
        assert_eq!(
            plan_clash.sentinel_none.as_ref().map(JsName::as_str),
            Some("$sn$1")
        );

        // Chunked mode must disable SentinelNiche cleanly (falls back to IntTag, no sentinel item).
        let mut chunked_opts = spd_opts.clone();
        chunked_opts.link.module = crate::opts::ModuleConfig::Esm(crate::opts::EsmConfig {
            chunks: vec![("extra".to_owned(), "exported_fn".to_owned())],
            ..crate::opts::EsmConfig::default()
        });
        let mut t_chunked = table.clone();
        let plan_chunked = specialize_table(
            &mut t_chunked,
            &reachable,
            &reachable,
            &BTreeSet::new(),
            &chunked_opts,
        );
        assert_eq!(
            plan_chunked.decisions.get(&t_opt_js),
            Some(&SpecializedEnumRepr::IntTag { fieldless: false })
        );
        assert_eq!(
            plan_chunked.decisions.get(&t_opt_opt_u32),
            Some(&SpecializedEnumRepr::IntTag { fieldless: false })
        );
        assert!(plan_chunked.sentinel_none.is_none());
        assert!(plan_chunked.sentinel_items().is_empty());

        // Attribute-discovered chunks in ESM mode must also disable SentinelNiche.
        let mut discovered_opts = spd_opts;
        discovered_opts.link.module =
            crate::opts::ModuleConfig::Esm(crate::opts::EsmConfig::default());
        let mut t_discovered = table;
        t_discovered
            .get_mut(&JsName::new("exported_fn".to_owned()))
            .unwrap()
            .linkage = crate::item::Linkage::exported("exported_fn".into()).with_chunk(
            "island".to_owned(),
            mires_jsast::artifact::EntryRole::Island,
        );
        let plan_discovered = specialize_table(
            &mut t_discovered,
            &reachable,
            &reachable,
            &BTreeSet::new(),
            &discovered_opts,
        );
        assert_eq!(
            plan_discovered.decisions.get(&t_opt_js),
            Some(&SpecializedEnumRepr::IntTag { fieldless: false })
        );
        assert!(plan_discovered.sentinel_none.is_none());
        assert!(plan_discovered.sentinel_items().is_empty());
    }

    #[test]
    fn exported_host_hashmap_excludes_map_entry_option_across_cgus_but_internal_does_not() {
        let mk_struct = |id: TypeId, def_hash: u64, name: StrId, fields: Vec<FieldDescriptor>| {
            let mut js = base_facts(id);
            js.is_indirect = true;
            js.needs_clone = true;
            js.fields = fields.clone();
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: def_hash,
                    },
                    args: Vec::new(),
                    kind: rcgjs_object::jir::types::AdtKind::Struct { name, fields },
                    meta: rcgjs_object::jir::types::AdtMeta::default(),
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js,
            }
        };
        let mk_host_hm = |id: TypeId,
                          def_hash: u64,
                          key_ty: TypeId,
                          val_ty: TypeId,
                          raw_ty: TypeId,
                          hm_name: StrId,
                          raw_field: StrId| {
            let field = FieldDescriptor {
                key: FieldKey::Name(raw_field),
                ty: raw_ty,
                offset: 0,
            };
            let mut js = base_facts(id);
            js.transparent = Some(TransparentField {
                field: 0,
                ty: raw_ty,
            });
            js.peeled = raw_ty;
            js.fields = vec![field.clone()];
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: def_hash,
                    },
                    args: vec![key_ty, val_ty],
                    kind: rcgjs_object::jir::types::AdtKind::Struct {
                        name: hm_name,
                        fields: vec![field],
                    },
                    meta: rcgjs_object::jir::types::AdtMeta {
                        abi: NominalAbi::Transparent,
                        boundary: PinnedBoundary::Host,
                        boundary_kind: BoundaryKind::HostHashMap,
                        ..Default::default()
                    },
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js,
            }
        };

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_raw = TypeId(3);
        let t_exp_val = TypeId(10);
        let t_nested_val = TypeId(11);
        let t_int_val = TypeId(12);
        let t_exp_hm = TypeId(20);
        let t_nested_hm = TypeId(21);
        let t_exp_zst_hm = TypeId(22);
        let t_int_hm = TypeId(23);
        let t_config = TypeId(24);
        let t_opt_exp_val = TypeId(30);
        let t_cell_exp_val = TypeId(31);
        let t_entry_exp_val = TypeId(32);
        let t_opt_nested_val = TypeId(33);
        let t_opt_zst = TypeId(34);
        let t_opt_int_val = TypeId(35);
        let t_cell_int_val = TypeId(36);
        let t_entry_int_val = TypeId(37);

        // CGU 1 (exported items): has `HostHashMap<u32, ExportedVal>`, `Config { map: HostHashMap<u32, NestedVal> }`,
        // and `HostHashMap<u32, ()>`, with NO `MapEntry` or `Option` descriptors locally.
        let mut cgu1 = Interns::default();
        let c1_hm = cgu1.intern_str("HashMap");
        let c1_raw = cgu1.intern_str("raw");
        let c1_x = cgu1.intern_str("x");
        let c1_ev = cgu1.intern_str("ExportedVal");
        let c1_nv = cgu1.intern_str("NestedVal");
        let c1_cfg = cgu1.intern_str("Config");
        let c1_map = cgu1.intern_str("map");
        for desc in [
            unit_desc(t_unit),
            u32_desc(t_u32),
            js_value_desc(t_raw),
            mk_struct(
                t_exp_val,
                701,
                c1_ev,
                vec![FieldDescriptor {
                    key: FieldKey::Name(c1_x),
                    ty: t_u32,
                    offset: 0,
                }],
            ),
            mk_struct(
                t_nested_val,
                702,
                c1_nv,
                vec![FieldDescriptor {
                    key: FieldKey::Name(c1_x),
                    ty: t_u32,
                    offset: 0,
                }],
            ),
            mk_host_hm(t_exp_hm, 710, t_u32, t_exp_val, t_raw, c1_hm, c1_raw),
            mk_host_hm(t_nested_hm, 711, t_u32, t_nested_val, t_raw, c1_hm, c1_raw),
            mk_host_hm(t_exp_zst_hm, 712, t_u32, t_unit, t_raw, c1_hm, c1_raw),
            mk_struct(
                t_config,
                720,
                c1_cfg,
                vec![FieldDescriptor {
                    key: FieldKey::Name(c1_map),
                    ty: t_nested_hm,
                    offset: 0,
                }],
            ),
        ] {
            cgu1.types.insert(desc);
        }

        // CGU 2 (internal map operations): different StrId layout, holds `MapEntry<ExportedVal>`,
        // `Option<NestedVal>`, `Option<()>`, and an internal-only `HostHashMap<u32, InternalVal>`
        // with its `MapEntry<InternalVal>` / `Option<InternalVal>`.
        let mut cgu2 = Interns::default();
        let _pad1 = cgu2.intern_str("decoy_str_0");
        let _pad2 = cgu2.intern_str("decoy_str_1");
        let c2_none = cgu2.intern_str("None");
        let c2_some = cgu2.intern_str("Some");
        let c2_f0 = cgu2.intern_str("_0");
        let c2_hm = cgu2.intern_str("HashMap");
        let c2_raw = cgu2.intern_str("raw");
        let c2_entry = cgu2.intern_str("MapEntry");
        let c2_value = cgu2.intern_str("value");
        let c2_cell = cgu2.intern_str("Cell");
        let c2_iv = cgu2.intern_str("InternalVal");
        let c2_x = cgu2.intern_str("x");

        let mk_cell = |id: TypeId, def_hash: u64, inner: TypeId| {
            let field = FieldDescriptor {
                key: FieldKey::Transparent,
                ty: inner,
                offset: 0,
            };
            let mut js = base_facts(id);
            js.is_indirect = true;
            js.needs_clone = true;
            js.transparent = Some(TransparentField {
                field: 0,
                ty: inner,
            });
            js.peeled = inner;
            js.fields = vec![field.clone()];
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 3,
                        local_hash: def_hash,
                    },
                    args: vec![inner],
                    kind: rcgjs_object::jir::types::AdtKind::Struct {
                        name: c2_cell,
                        fields: vec![field],
                    },
                    meta: rcgjs_object::jir::types::AdtMeta {
                        abi: NominalAbi::Transparent,
                        ..Default::default()
                    },
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js,
            }
        };
        let mk_map_entry = |id: TypeId, def_hash: u64, val_ty: TypeId, cell_ty: TypeId| {
            let field = FieldDescriptor {
                key: FieldKey::Name(c2_value),
                ty: cell_ty,
                offset: 0,
            };
            let mut js = base_facts(id);
            js.is_indirect = true;
            js.needs_clone = true;
            js.fields = vec![field.clone()];
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: def_hash,
                    },
                    args: vec![val_ty],
                    kind: rcgjs_object::jir::types::AdtKind::Struct {
                        name: c2_entry,
                        fields: vec![field],
                    },
                    meta: rcgjs_object::jir::types::AdtMeta {
                        boundary: PinnedBoundary::Host,
                        ..Default::default()
                    },
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js,
            }
        };

        // `t_opt_exp_val` omits `BoundaryKind::Option` to verify `MapEntry` field peeling alone excludes it.
        let opt_exp = option_desc(t_opt_exp_val, t_exp_val, c2_none, c2_some, c2_f0);
        // `t_opt_nested_val` has `BoundaryKind::Option` with no `MapEntry` descriptor.
        let mut opt_nested = option_desc(t_opt_nested_val, t_nested_val, c2_none, c2_some, c2_f0);
        opt_nested.adt_meta_mut().unwrap().boundary_kind = BoundaryKind::Option;
        // `t_opt_zst` would become `IntTag { fieldless: true }` if not excluded.
        let mut opt_zst = option_desc(t_opt_zst, t_unit, c2_none, c2_some, c2_f0);
        opt_zst.adt_meta_mut().unwrap().boundary_kind = BoundaryKind::Option;
        // `t_opt_int_val` belongs only to an internal non-exported `HostHashMap`.
        let mut opt_int = option_desc(t_opt_int_val, t_int_val, c2_none, c2_some, c2_f0);
        opt_int.adt_meta_mut().unwrap().boundary_kind = BoundaryKind::Option;

        for desc in [
            unit_desc(t_unit),
            u32_desc(t_u32),
            js_value_desc(t_raw),
            mk_struct(
                t_int_val,
                703,
                c2_iv,
                vec![FieldDescriptor {
                    key: FieldKey::Name(c2_x),
                    ty: t_u32,
                    offset: 0,
                }],
            ),
            mk_host_hm(t_int_hm, 713, t_u32, t_int_val, t_raw, c2_hm, c2_raw),
            opt_exp,
            mk_cell(t_cell_exp_val, 730, t_opt_exp_val),
            mk_map_entry(t_entry_exp_val, 731, t_exp_val, t_cell_exp_val),
            opt_nested,
            opt_zst,
            opt_int,
            mk_cell(t_cell_int_val, 732, t_opt_int_val),
            mk_map_entry(t_entry_int_val, 733, t_int_val, t_cell_int_val),
        ] {
            cgu2.types.insert(desc);
        }

        let shared_cgu1 = Arc::new(cgu1);
        let shared_cgu2 = Arc::new(cgu2);

        let f_exp_direct = JsName::new("exported_direct".to_owned());
        let f_exp_nested = JsName::new("exported_nested".to_owned());
        let f_internal = JsName::new("internal_map_fn".to_owned());

        let mut exp_nested_item =
            dummy_item("exported_nested", shared_cgu1.clone(), t_config, true);
        exp_nested_item
            .jir
            .body_mut()
            .unwrap()
            .as_fn_mut()
            .unwrap()
            .signature
            .result = t_exp_zst_hm;

        let mut table = BTreeMap::new();
        table.insert(
            f_exp_direct.clone(),
            dummy_item("exported_direct", shared_cgu1, t_exp_hm, true),
        );
        table.insert(f_exp_nested.clone(), exp_nested_item);
        table.insert(
            f_internal.clone(),
            dummy_item("internal_map_fn", shared_cgu2, t_int_hm, false),
        );
        let reachable = vec![f_exp_direct, f_exp_nested, f_internal.clone()];
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });

        let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);

        assert!(
            !plan.decisions.contains_key(&t_opt_exp_val),
            "exported HostHashMap must exclude MapEntry<ExportedVal>'s Option<ExportedVal> across CGUs"
        );
        assert!(
            !plan.decisions.contains_key(&t_opt_nested_val),
            "HostHashMap nested in an exported struct must exclude Option<NestedVal>"
        );
        assert!(
            !plan.decisions.contains_key(&t_opt_zst),
            "exported HostHashMap<K, ()> must exclude Option<()> from IntTag specialization"
        );
        assert_eq!(
            plan.decisions.get(&t_opt_int_val),
            Some(&SpecializedEnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            }),
            "internal non-exported HostHashMap must keep full NullNiche optimization on Option<InternalVal>"
        );
        let updated_cgu2 = &table[&f_internal].jir.interns().unwrap().types;
        assert_eq!(
            updated_cgu2.enum_repr(t_opt_exp_val),
            Some(EnumRepr::Tag { fieldless: false })
        );
        assert_eq!(
            updated_cgu2.enum_repr(t_opt_zst),
            Some(EnumRepr::Tag { fieldless: false })
        );
    }

    #[test]
    fn unified_closure_markers_preserve_internal_enum_specialization_and_protect_unoffered_drop() {
        let mut interns = Interns::default();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_cb_once = interns.intern_str("rcgjs.host.callbackonce");
        let s_cb_mut = interns.intern_str("rcgjs.host.callbackmut");
        let s_cb_disp = interns.intern_str("rcgjs.host.callbackdisposable");
        let s_cb_scoped = interns.intern_str("rcgjs.host.callbackscopedmut");

        let t_u32 = TypeId(10);
        let t_js = TypeId(11);
        let t_opt_once = TypeId(20);
        let t_opt_mut = TypeId(21);
        let t_opt_disp = TypeId(22);
        let t_opt_scoped_cap = TypeId(23);
        let t_opt_scoped_out = TypeId(24);
        let t_cl_once = TypeId(30);
        let t_cl_mut = TypeId(31);
        let t_cl_disp = TypeId(32);
        let t_cl_scoped_f = TypeId(33);
        let t_cl_scoped_s = TypeId(34);

        let mk_closure = |id: TypeId, def_hash: u64, upvars: Vec<TypeId>, needs_drop: bool| {
            let mut desc = TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Closure {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: def_hash,
                    },
                    upvars,
                    fn_pointer_shim: None,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()).with_drop(
                    if needs_drop {
                        DropKind::Structural
                    } else {
                        DropKind::None
                    },
                ),
                js: base_facts(id),
            };
            desc.js.is_indirect = true;
            desc
        };

        for desc in [
            u32_desc(t_u32),
            js_value_desc(t_js),
            option_desc(t_opt_once, t_u32, s_none, s_some, s_f0),
            option_desc(t_opt_mut, t_u32, s_none, s_some, s_f0),
            option_desc(t_opt_disp, t_u32, s_none, s_some, s_f0),
            option_desc(t_opt_scoped_cap, t_u32, s_none, s_some, s_f0),
            option_desc(t_opt_scoped_out, t_u32, s_none, s_some, s_f0),
            mk_closure(t_cl_once, 30, vec![t_opt_once], true),
            mk_closure(t_cl_mut, 31, vec![t_opt_mut], false),
            mk_closure(t_cl_disp, 32, vec![t_opt_disp], true),
            mk_closure(t_cl_scoped_f, 33, vec![t_opt_scoped_cap], false),
            mk_closure(t_cl_scoped_s, 34, Vec::new(), false),
        ] {
            interns.types.insert(desc);
        }
        let shared = Arc::new(interns);

        let mk_fn = |name: &str, def_hash: u64, inst: u128, args: Vec<TypeId>, result: TypeId| {
            let mut item = dummy_item(name, shared.clone(), result, false);
            let id = ItemId {
                definition: rcgjs_object::jir::semantic::DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                instantiation: inst,
            };
            if let Some(summary) = item.jir.summary_mut() {
                summary.key.item = Some(id);
            }
            let body = item.jir.body_mut().unwrap().as_fn_mut().unwrap();
            body.item = id;
            body.signature.arguments = args;
            body.signature.result = result;
            item
        };
        let mk_glue = |name: &str, def_hash: u64, ty: TypeId| {
            let mut item = mk_fn(name, def_hash, ty.0, vec![ty], t_u32);
            item.jir.body_mut().unwrap().as_fn_mut().unwrap().semantic = BodySemantic::DropGlue {
                ty,
                loop_bound: DropGlueLoop::General,
            };
            item
        };
        let mk_marker_call = |id: u32,
                              section: rcgjs_object::jir::interns::StrId,
                              args: Vec<TypeId>,
                              dest: TypeId| {
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: ItemId {
                            definition: rcgjs_object::jir::semantic::DefinitionId {
                                crate_id: 1,
                                local_hash: 900 + u64::from(id),
                            },
                            instantiation: u128::from(id),
                        },
                        link_name: section,
                    }),
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section,
                        def: rcgjs_object::jir::semantic::DefinitionId {
                            crate_id: 1,
                            local_hash: 900 + u64::from(id),
                        },
                        helpers: Vec::new(),
                    }),
                    arguments: args.into_iter().map(dummy_operand).collect(),
                    destination: dummy_place(dest),
                    target: Some(BlockId(id + 1)),
                    unwind: Unwind::Continue,
                    track_caller: crate::jir::origin::CallerLocation::None,
                }),
            }
        };

        let mut main = mk_fn("main_closures", 1, 1, Vec::new(), t_u32);
        {
            let fn_body = main.jir.body_mut().unwrap().as_fn_mut().unwrap();
            fn_body.locals = Vec::new().into();
            fn_body.blocks = vec![
                mk_marker_call(0, s_cb_once, vec![t_cl_once], t_js),
                mk_marker_call(1, s_cb_mut, vec![t_cl_mut], t_js),
                mk_marker_call(2, s_cb_disp, vec![t_cl_disp], t_js),
                mk_marker_call(
                    3,
                    s_cb_scoped,
                    vec![t_cl_scoped_f, t_cl_scoped_s],
                    t_opt_scoped_out,
                ),
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ]
            .into();
        }

        let items = [
            ("main_closures", main),
            (
                "cl_once_drop",
                mk_fn("cl_once_drop", 30, t_cl_once.0, vec![t_cl_once, t_js], t_js),
            ),
            ("drop_cl_once", mk_glue("drop_cl_once", 40, t_cl_once)),
            (
                "cl_mut",
                mk_fn("cl_mut", 31, t_cl_mut.0, vec![t_cl_mut, t_js], t_js),
            ),
            (
                "cl_disp",
                mk_fn("cl_disp", 32, t_cl_disp.0, vec![t_cl_disp, t_js], t_js),
            ),
            ("drop_cl_disp", mk_glue("drop_cl_disp", 42, t_cl_disp)),
            (
                "cl_scoped_f",
                mk_fn(
                    "cl_scoped_f",
                    33,
                    t_cl_scoped_f.0,
                    vec![t_cl_scoped_f, t_js],
                    t_js,
                ),
            ),
            (
                "cl_scoped_s",
                mk_fn(
                    "cl_scoped_s",
                    34,
                    t_cl_scoped_s.0,
                    vec![t_cl_scoped_s, t_js],
                    t_opt_scoped_out,
                ),
            ),
        ];

        let mut table = BTreeMap::new();
        let mut reachable = Vec::new();
        for (name, item) in items {
            let js_name = JsName::new(name.to_owned());
            reachable.push(js_name.clone());
            table.insert(js_name, item);
        }
        // Offer everything except `drop_cl_disp` to verify both positive specialization and
        // conservative protection when a drop-glue item falls back to v1.
        let offered: Vec<JsName> = reachable
            .iter()
            .filter(|n| n.as_str() != "drop_cl_disp")
            .cloned()
            .collect();
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });

        let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
        let null_niche = Some(&SpecializedEnumRepr::NullNiche {
            none_variant: 0,
            some_variant: 1,
        });
        assert_eq!(
            plan.decisions.get(&t_opt_once),
            null_niche,
            "offered callbackonce closure + drop glue must keep NullNiche on captured enum"
        );
        assert_eq!(
            plan.decisions.get(&t_opt_mut),
            null_niche,
            "offered callbackmut closure must keep NullNiche on captured enum"
        );
        assert!(
            !plan.decisions.contains_key(&t_opt_disp),
            "callbackdisposable with non-offered drop glue must conservatively protect captured enum"
        );
        assert_eq!(
            plan.decisions.get(&t_opt_scoped_cap),
            null_niche,
            "offered callbackscopedmut closures must keep NullNiche on captured enum"
        );
        assert_eq!(
            plan.decisions.get(&t_opt_scoped_out),
            null_niche,
            "offered callbackscopedmut must keep NullNiche on opaque Out return enum"
        );
    }

    fn make_zst_callable_desc(
        id: TypeId,
        def_hash: u64,
        fn_def_link: Option<rcgjs_object::jir::interns::StrId>,
    ) -> TypeDescriptor {
        let def = DefinitionId {
            crate_id: 1,
            local_hash: def_hash,
        };
        let kind = match fn_def_link {
            Some(link_name) => TypeKind::FnDef {
                def,
                sig: rcgjs_object::jir::interns::SigId(0),
                instance: Some(rcgjs_object::jir::semantic::DirectItemRef {
                    item: ItemId {
                        definition: def,
                        instantiation: id.0,
                    },
                    link_name,
                }),
            },
            None => TypeKind::Closure {
                def,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::zst(),
            js: base_facts(id),
        }
    }

    #[test]
    fn module_ops_markers_preserve_internal_enums_and_protect_unoffered_inits() {
        let mut interns = Interns::default();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_init = interns.intern_str("rcgjs.host.init");
        let s_once = interns.intern_str("rcgjs.host.once");
        let s_import_chunk = interns.intern_str("rcgjs.host.importchunk");
        let s_fn_link = interns.intern_str("fn_once_offered");

        let (t_u32, t_js, t_str, t_ref_str) = (TypeId(10), TypeId(11), TypeId(12), TypeId(13));
        let (t_opt_init, t_opt_once_fn, t_opt_unoffered) = (TypeId(20), TypeId(21), TypeId(22));
        let (t_cl_init, t_fn_once, t_cl_unoffered) = (TypeId(30), TypeId(31), TypeId(32));

        let str_desc = TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::default(),
            js: base_facts(t_str),
        };
        let ref_str_desc = TypeDescriptor {
            id: t_ref_str,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_ref_str),
        };

        for desc in [
            u32_desc(t_u32),
            js_value_desc(t_js),
            str_desc,
            ref_str_desc,
            option_desc(t_opt_init, t_u32, s_none, s_some, s_f0),
            option_desc(t_opt_once_fn, t_u32, s_none, s_some, s_f0),
            option_desc(t_opt_unoffered, t_u32, s_none, s_some, s_f0),
            make_zst_callable_desc(t_cl_init, 30, None),
            make_zst_callable_desc(t_fn_once, 31, Some(s_fn_link)),
            make_zst_callable_desc(t_cl_unoffered, 32, None),
        ] {
            interns.types.insert(desc);
        }
        let shared = Arc::new(interns);

        let mk_fn = |name: &str, def_hash: u64, inst: u128, args: Vec<TypeId>, result: TypeId| {
            let mut item = dummy_item(name, shared.clone(), result, false);
            let id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                instantiation: inst,
            };
            if let Some(summary) = item.jir.summary_mut() {
                summary.key.item = Some(id);
            }
            let body = item.jir.body_mut().unwrap().as_fn_mut().unwrap();
            body.item = id;
            body.signature.arguments = args;
            body.signature.result = result;
            item
        };
        let mk_call = |id: u32,
                       section: rcgjs_object::jir::interns::StrId,
                       arg: TypeId,
                       dest: TypeId| BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Call(Call {
                callee: Callee::Direct(DirectItemRef {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 950 + u64::from(id),
                        },
                        instantiation: u128::from(id),
                    },
                    link_name: section,
                }),
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 950 + u64::from(id),
                    },
                    helpers: Vec::new(),
                }),
                arguments: vec![dummy_operand(arg)],
                destination: dummy_place(dest),
                target: Some(BlockId(id + 1)),
                unwind: Unwind::Continue,
                track_caller: crate::jir::origin::CallerLocation::None,
            }),
        };

        let mut main = mk_fn("main_module_ops", 1, 1, Vec::new(), t_u32);
        {
            let fn_body = main.jir.body_mut().unwrap().as_fn_mut().unwrap();
            fn_body.locals = Vec::new().into();
            fn_body.blocks = vec![
                mk_call(0, s_init, t_cl_init, t_opt_init),
                mk_call(1, s_once, t_fn_once, t_opt_once_fn),
                mk_call(2, s_once, t_cl_unoffered, t_opt_unoffered),
                mk_call(3, s_import_chunk, t_ref_str, t_js),
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ]
            .into();
        }

        let items = [
            ("main_module_ops", main),
            (
                "cl_init_offered",
                mk_fn(
                    "cl_init_offered",
                    30,
                    t_cl_init.0,
                    vec![t_cl_init],
                    t_opt_init,
                ),
            ),
            (
                "fn_once_offered",
                mk_fn(
                    "fn_once_offered",
                    31,
                    t_fn_once.0,
                    Vec::new(),
                    t_opt_once_fn,
                ),
            ),
            (
                "cl_once_unoffered",
                mk_fn(
                    "cl_once_unoffered",
                    32,
                    t_cl_unoffered.0,
                    vec![t_cl_unoffered],
                    t_opt_unoffered,
                ),
            ),
        ];

        let mut table = BTreeMap::new();
        let mut reachable = Vec::new();
        for (name, item) in items {
            let js_name = JsName::new(name.to_owned());
            reachable.push(js_name.clone());
            table.insert(js_name, item);
        }
        let offered: Vec<JsName> = reachable
            .iter()
            .filter(|n| n.as_str() != "cl_once_unoffered")
            .cloned()
            .collect();
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });

        let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
        let null_niche = Some(&SpecializedEnumRepr::NullNiche {
            none_variant: 0,
            some_variant: 1,
        });
        assert_eq!(
            plan.decisions.get(&t_opt_init),
            null_niche,
            "offered init closure must keep NullNiche on internal return enum"
        );
        assert_eq!(
            plan.decisions.get(&t_opt_once_fn),
            null_niche,
            "offered once FnDef must keep NullNiche on internal return enum"
        );
        assert!(
            !plan.decisions.contains_key(&t_opt_unoffered),
            "unoffered once closure must conservatively protect its return enum"
        );
    }

    #[test]
    fn erases_single_non_zst_newtypes_preserves_niches_and_protects_boundaries() {
        let mut interns = Interns::default();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_ptr = interns.intern_str("ptr");
        let s_phantom = interns.intern_str("phantom");
        let s_alloc = interns.intern_str("alloc");
        let s_rc = interns.intern_str("Rc");
        let s_wrap = interns.intern_str("WrapOpt");
        let s_range_from = interns.intern_str("RangeFrom");
        let s_start = interns.intern_str("start");
        let s_c_wrap = interns.intern_str("CWrap");
        let s_const_wrap = interns.intern_str("ConstWrap");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_raw_ptr = TypeId(3);
        let t_rc = TypeId(4);
        let t_ref_rc = TypeId(5);
        let t_opt_u32 = TypeId(6);
        let t_wrap_opt = TypeId(7);
        let t_opt_wrap_opt = TypeId(8);
        let t_range_from = TypeId(9);
        let t_c_wrap = TypeId(10);
        let t_const_wrap = TypeId(11);

        interns.intern_type(unit_desc(t_unit));
        interns.intern_type(u32_desc(t_u32));
        let mut raw_ptr_js = base_facts(t_raw_ptr);
        raw_ptr_js.pointer_form = Some(PointerForm::Slot);
        interns.intern_type(TypeDescriptor {
            id: t_raw_ptr,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_u32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: raw_ptr_js,
        });

        // `Rc`-shaped struct: `{ ptr: *const u32, phantom: (), alloc: () }` (size 4, offset 0).
        let mk_struct = |id: TypeId,
                         def_hash: u64,
                         vname: StrId,
                         fields: Vec<FieldDescriptor>,
                         size: u64,
                         abi: NominalAbi| {
            let mut js = base_facts(id);
            js.is_indirect = true;
            js.needs_clone = true;
            js.fields = fields.clone();
            TypeDescriptor {
                id,
                name: Some(vname),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: def_hash,
                    },
                    args: Vec::new(),
                    kind: rcgjs_object::jir::types::AdtKind::Struct {
                        name: vname,
                        fields,
                    },
                    meta: rcgjs_object::jir::types::AdtMeta {
                        abi,
                        ..Default::default()
                    },
                },
                layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(4).unwrap()),
                js,
            }
        };

        interns.intern_type(mk_struct(
            t_rc,
            100,
            s_rc,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_ptr),
                    ty: t_raw_ptr,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_phantom),
                    ty: t_unit,
                    offset: 4,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_alloc),
                    ty: t_unit,
                    offset: 4,
                },
            ],
            4,
            NominalAbi::Rust,
        ));
        interns.intern_type(ref_desc(t_ref_rc, t_rc, PointerForm::Thin));
        interns.intern_type(option_desc(t_opt_u32, t_u32, s_none, s_some, s_f0));
        interns.intern_type(mk_struct(
            t_wrap_opt,
            102,
            s_wrap,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: t_opt_u32,
                offset: 0,
            }],
            8,
            NominalAbi::Rust,
        ));
        interns.intern_type(option_desc(
            t_opt_wrap_opt,
            t_wrap_opt,
            s_none,
            s_some,
            s_f0,
        ));
        interns.intern_type(mk_struct(
            t_range_from,
            104,
            s_range_from,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_start),
                ty: t_u32,
                offset: 0,
            }],
            4,
            NominalAbi::Rust,
        ));
        interns.intern_type(mk_struct(
            t_c_wrap,
            105,
            s_c_wrap,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: t_u32,
                offset: 0,
            }],
            4,
            NominalAbi::C,
        ));
        interns.intern_type(mk_struct(
            t_const_wrap,
            106,
            s_const_wrap,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: t_u32,
                offset: 0,
            }],
            4,
            NominalAbi::Rust,
        ));

        let shared = Arc::new(interns);
        let const_use_body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 200,
                },
                instantiation: 0,
            },
            locals: rcgjs_object::index_vec::IndexVec::from(vec![
                crate::jir::semantic::Local {
                    ty: t_unit,
                    role: crate::jir::semantic::LocalRole::Return,
                },
                crate::jir::semantic::Local {
                    ty: t_const_wrap,
                    role: crate::jir::semantic::LocalRole::Temporary,
                },
            ]),
            blocks: rcgjs_object::index_vec::IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(1),
                            projection: Vec::new(),
                            ty: t_const_wrap,
                        },
                        value: Rvalue::Use(Operand {
                            kind: OperandKind::Constant(Constant::Memory(ConstTree::Aggregate(
                                vec![ConstTree::Scalar { bits: 7, bytes: 4 }],
                            ))),
                            ty: t_const_wrap,
                        }),
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
        });
        let mut table = BTreeMap::new();
        let fn_name = JsName::new("internal_fn".to_owned());
        let jir = LinkJir::from_decoded(
            rcgjs_object::jir::summary::ItemSummary::synthetic_available(
                fn_name.clone(),
                Some(const_use_body.item()),
            ),
            const_use_body,
            rcgjs_object::jir::origin::OriginTable::empty(StrId(0)),
            shared,
            crate::opts::StrRepr::Bytes,
        );
        table.insert(
            fn_name.clone(),
            LinkItem {
                js: String::new(),
                name: fn_name.clone(),
                kind: ItemKind::Fn,
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: "test".to_owned(),
                order: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            },
        );
        let reachable = vec![fn_name.clone()];
        let offered = vec![fn_name.clone()];
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });

        let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
        // 1. `Rc` is erased to `*const u32`, and `&Rc` cascades `Thin -> Slot`.
        assert_eq!(
            plan.newtype_erasures.get(&t_rc),
            Some(&TransparentField {
                field: 0,
                ty: t_raw_ptr
            })
        );
        let updated = &table[&fn_name].jir.interns().unwrap().types;
        assert_eq!(updated.peeled(t_rc), t_raw_ptr);
        assert!(!updated.is_indirect(t_rc));
        assert!(!updated.needs_clone(t_rc));
        assert_eq!(updated.pointer_form(t_ref_rc), Some(PointerForm::Slot));
        assert_eq!(
            updated.field(t_rc, None, 0).map(|f| f.key),
            Some(FieldKey::Transparent)
        );

        // 2. `WrapOpt(Option<u32>)` is erased, `Option<u32>` gets `NullNiche`, and outer
        //    `Option<WrapOpt>` sees the peeled `NullNiche` and safely picks `SentinelNiche`!
        assert!(plan.newtype_erasures.contains_key(&t_wrap_opt));
        assert!(matches!(
            plan.decisions.get(&t_opt_u32),
            Some(SpecializedEnumRepr::NullNiche { .. })
        ));
        assert!(matches!(
            plan.decisions.get(&t_opt_wrap_opt),
            Some(SpecializedEnumRepr::SentinelNiche { .. })
        ));

        // 3. `RangeFrom` and `#[repr(C)]` structs are NOT erased, while a valid 1-field
        //    `ConstTree::Aggregate` newtype IS erased and its constant tree is unwrapped.
        assert!(!plan.newtype_erasures.contains_key(&t_range_from));
        assert!(!plan.newtype_erasures.contains_key(&t_c_wrap));
        assert_eq!(
            plan.newtype_erasures.get(&t_const_wrap),
            Some(&TransparentField {
                field: 0,
                ty: t_u32
            })
        );
        let rewritten_body = table[&fn_name].jir.body().unwrap();
        let blocks = &rewritten_body.as_fn().unwrap().blocks;
        let StatementKind::Assign {
            value: Rvalue::Use(op),
            ..
        } = &blocks[BlockId(0)].statements[0].kind
        else {
            panic!("expected constant assign");
        };
        assert_eq!(
            op.kind,
            OperandKind::Constant(Constant::Memory(ConstTree::Scalar { bits: 7, bytes: 4 }))
        );
    }

    #[test]
    fn marks_deeply_immutable_gt4_int_tag_enum_no_clone_and_rejects_mutated_one() {
        let mut interns = Interns::default();
        let s_f0 = interns.intern_str("_0");
        let v_names: Vec<StrId> = (0..5)
            .map(|i| interns.intern_str(&format!("V{i}")))
            .collect();
        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_immut_enum = TypeId(3);
        let t_mut_enum = TypeId(4);
        let t_ref_mut_enum = TypeId(5);

        interns.intern_type(unit_desc(t_unit));
        interns.intern_type(u32_desc(t_u32));

        let mk_5_enum = |id: TypeId, def_hash: u64| {
            let mut js = base_facts(id);
            js.is_indirect = true;
            js.needs_clone = true;
            js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
            let variants = vec![
                VariantDescriptor {
                    name: v_names[0],
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_u32,
                        offset: 4,
                    }],
                    logical_discr: 0,
                },
                VariantDescriptor {
                    name: v_names[1],
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_u32,
                        offset: 4,
                    }],
                    logical_discr: 1,
                },
                VariantDescriptor {
                    name: v_names[2],
                    fields: Vec::new(),
                    logical_discr: 2,
                },
                VariantDescriptor {
                    name: v_names[3],
                    fields: Vec::new(),
                    logical_discr: 3,
                },
                VariantDescriptor {
                    name: v_names[4],
                    fields: Vec::new(),
                    logical_discr: 4,
                },
            ];
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: def_hash,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Enum {
                        variants,
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js,
            }
        };
        interns.intern_type(mk_5_enum(t_immut_enum, 300));
        interns.intern_type(mk_5_enum(t_mut_enum, 301));
        let mut ref_mut_d = ref_desc(t_ref_mut_enum, t_mut_enum, PointerForm::Thin);
        ref_mut_d.kind = TypeKind::Reference {
            pointee: t_mut_enum,
            mutable: true,
        };
        interns.intern_type(ref_mut_d);

        let shared = Arc::new(interns);
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 302,
                },
                instantiation: 0,
            },
            locals: rcgjs_object::index_vec::IndexVec::from(vec![
                crate::jir::semantic::Local {
                    ty: t_unit,
                    role: crate::jir::semantic::LocalRole::Return,
                },
                crate::jir::semantic::Local {
                    ty: t_mut_enum,
                    role: crate::jir::semantic::LocalRole::Temporary,
                },
                crate::jir::semantic::Local {
                    ty: t_ref_mut_enum,
                    role: crate::jir::semantic::LocalRole::Temporary,
                },
            ]),
            blocks: rcgjs_object::index_vec::IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: t_ref_mut_enum,
                        },
                        value: Rvalue::Reference {
                            place: Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: t_mut_enum,
                            },
                            kind: BorrowKind::Mutable,
                        },
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
        });
        let mut table = BTreeMap::new();
        let fn_name = JsName::new("enum_user".to_owned());
        let jir = LinkJir::from_decoded(
            rcgjs_object::jir::summary::ItemSummary::synthetic_available(
                fn_name.clone(),
                Some(body.item()),
            ),
            body,
            rcgjs_object::jir::origin::OriginTable::empty(StrId(0)),
            shared,
            crate::opts::StrRepr::Bytes,
        );
        table.insert(
            fn_name.clone(),
            LinkItem {
                js: String::new(),
                name: fn_name.clone(),
                kind: ItemKind::Fn,
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: "test".to_owned(),
                order: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            },
        );
        let reachable = vec![fn_name.clone()];
        let offered = vec![fn_name.clone()];
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });

        let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
        assert!(plan.immutable_int_tag_enums.contains(&t_immut_enum));
        assert!(!plan.immutable_int_tag_enums.contains(&t_mut_enum));
        let updated = &table[&fn_name].jir.interns().unwrap().types;
        assert!(!updated.needs_clone(t_immut_enum));
        assert!(updated.is_indirect(t_immut_enum));
        assert!(updated.needs_clone(t_mut_enum));
    }

    #[test]
    fn option_wrapping_newtype_allows_erasure_and_single_inhabited_variant_unboxes() {
        let mut interns = Interns::default();
        let s_ptr = interns.intern_str("ptr");
        let s_zst = interns.intern_str("phantom");
        let s_some = interns.intern_str("Some");
        let s_none = interns.intern_str("None");
        let s_cont = interns.intern_str("Continue");
        let s_brk = interns.intern_str("Break");
        let s_v0 = interns.intern_str("A");
        let s_v1 = interns.intern_str("B");
        let s_f0 = interns.intern_str("v");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_never = TypeId(3);
        let t_rc = TypeId(4);
        let t_opt_rc = TypeId(5);
        let t_cf = TypeId(6);
        let t_small_immut = TypeId(7);
        let t_small_mut = TypeId(8);
        let t_ref_mut_small = TypeId(9);

        interns.intern_type(unit_desc(t_unit));
        interns.intern_type(u32_desc(t_u32));
        interns.intern_type(TypeDescriptor {
            id: t_never,
            name: None,
            kind: TypeKind::Never,
            layout: LayoutFacts::zst(),
            js: base_facts(t_never),
        });

        // Single-non-ZST-field struct `RcLike { ptr: u32, phantom: () }` wrapped inside
        // `BoundaryKind::Option` — the Option boundary must NOT poison `RcLike` newtype erasure.
        let mut rc_js = base_facts(t_rc);
        rc_js.is_indirect = true;
        rc_js.needs_clone = true;
        interns.intern_type(TypeDescriptor {
            id: t_rc,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 400,
                },
                args: Vec::new(),
                kind: rcgjs_object::jir::types::AdtKind::Struct {
                    name: s_ptr,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_zst),
                            ty: t_unit,
                            offset: 4,
                        },
                    ],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: rc_js,
        });

        let mut opt_js = base_facts(t_opt_rc);
        opt_js.is_indirect = true;
        opt_js.needs_clone = true;
        opt_js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(TypeDescriptor {
            id: t_opt_rc,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 401,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: Vec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: t_rc,
                                offset: 0,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta {
                    boundary_kind: BoundaryKind::Option,
                    ..Default::default()
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: opt_js,
        });

        // 2-variant `ControlFlow<u32, !>` with 1 uninhabited variant + 1 single-field variant:
        // must upgrade from `EnumRepr::Tag` to `NullNiche`/`SentinelNiche`.
        let mut cf_js = base_facts(t_cf);
        cf_js.is_indirect = true;
        cf_js.needs_clone = true;
        cf_js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(TypeDescriptor {
            id: t_cf,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 402,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: s_cont,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: t_never,
                                offset: 0,
                            }],
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_brk,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: t_u32,
                                offset: 0,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: cf_js,
        });

        // 2-variant `IntTag` enums: immutable gets `needs_clone = false`, mutated keeps `true`.
        let mk_2_enum = |id: TypeId, def_hash: u64| {
            let mut js = base_facts(id);
            js.is_indirect = true;
            js.needs_clone = true;
            js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: def_hash,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Enum {
                        variants: vec![
                            VariantDescriptor {
                                name: s_v0,
                                fields: vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: t_u32,
                                    offset: 4,
                                }],
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: s_v1,
                                fields: vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: t_u32,
                                    offset: 4,
                                }],
                                logical_discr: 1,
                            },
                        ],
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js,
            }
        };
        interns.intern_type(mk_2_enum(t_small_immut, 403));
        interns.intern_type(mk_2_enum(t_small_mut, 404));
        let mut ref_mut = ref_desc(t_ref_mut_small, t_small_mut, PointerForm::Thin);
        ref_mut.kind = TypeKind::Reference {
            pointee: t_small_mut,
            mutable: true,
        };
        interns.intern_type(ref_mut);

        let shared = Arc::new(interns);
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 405,
                },
                instantiation: 0,
            },
            locals: rcgjs_object::index_vec::IndexVec::from(vec![
                crate::jir::semantic::Local {
                    ty: t_unit,
                    role: crate::jir::semantic::LocalRole::Return,
                },
                crate::jir::semantic::Local {
                    ty: t_small_mut,
                    role: crate::jir::semantic::LocalRole::Temporary,
                },
                crate::jir::semantic::Local {
                    ty: t_ref_mut_small,
                    role: crate::jir::semantic::LocalRole::Temporary,
                },
            ]),
            blocks: rcgjs_object::index_vec::IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: t_ref_mut_small,
                        },
                        value: Rvalue::Reference {
                            place: Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: t_small_mut,
                            },
                            kind: BorrowKind::Mutable,
                        },
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
        });
        let mut table = BTreeMap::new();
        let fn_name = JsName::new("v7_enum_repr_test".to_owned());
        let jir = LinkJir::from_decoded(
            rcgjs_object::jir::summary::ItemSummary::synthetic_available(
                fn_name.clone(),
                Some(body.item()),
            ),
            body,
            rcgjs_object::jir::origin::OriginTable::empty(StrId(0)),
            shared,
            crate::opts::StrRepr::Bytes,
        );
        table.insert(
            fn_name.clone(),
            LinkItem {
                js: String::new(),
                name: fn_name.clone(),
                kind: ItemKind::Fn,
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: "test".to_owned(),
                order: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            },
        );
        let reachable = vec![fn_name.clone()];
        let offered = vec![fn_name.clone()];
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });

        let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
        let updated = &table[&fn_name].jir.interns().unwrap().types;

        // A1: `RcLike` wrapped in `Option` is erased to transparent `u32`.
        assert!(
            plan.newtype_erasures.contains_key(&t_rc),
            "BoundaryKind::Option must not poison inner newtype erasure"
        );
        assert_eq!(updated.peeled(t_rc), t_u32);

        // A2: 2-variant enum with 1 uninhabited + 1 single-field variant unboxes via niche.
        assert!(
            matches!(
                updated.enum_repr(t_cf),
                Some(EnumRepr::NullNiche { .. } | EnumRepr::SentinelNiche { .. })
            ),
            "single-inhabited-variant enum must unbox to niche repr, got {:?}",
            updated.enum_repr(t_cf)
        );

        // A3: Deeply immutable 2-variant IntTag enum skips clone; mutated keeps needs_clone.
        assert!(plan.immutable_int_tag_enums.contains(&t_small_immut));
        assert!(!plan.immutable_int_tag_enums.contains(&t_small_mut));
        assert!(!updated.needs_clone(t_small_immut));
        assert!(updated.needs_clone(t_small_mut));
    }

    #[test]
    fn large_enum_clone_helper_uses_specialized_reachable_interns() {
        let mut interns = Interns::default();
        let s_f0 = interns.intern_str("f0");
        let s_f1 = interns.intern_str("f1");
        let s_p0 = interns.intern_str("_0");
        let t_u32 = TypeId(10);
        let t_payload = TypeId(11);
        let t_big = TypeId(12);
        interns.intern_type(u32_desc(t_u32));

        let payload_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: t_u32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_f1),
                ty: t_u32,
                offset: 4,
            },
        ];
        let mut payload_js = base_facts(t_payload);
        payload_js.is_indirect = true;
        payload_js.needs_clone = true;
        payload_js.fields = payload_fields.clone();
        interns.intern_type(TypeDescriptor {
            id: t_payload,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 500,
                },
                args: Vec::new(),
                kind: rcgjs_object::jir::types::AdtKind::Struct {
                    name: s_f0,
                    fields: payload_fields,
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: payload_js,
        });

        let variants: Vec<VariantDescriptor> = (0..9u32)
            .map(|i| {
                let name = interns.intern_str(&format!("Var{i}"));
                VariantDescriptor {
                    name,
                    logical_discr: i128::from(i),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(s_p0),
                        ty: if i == 0 { t_payload } else { t_u32 },
                        offset: 0,
                    }],
                }
            })
            .collect();
        let mut big_js = base_facts(t_big);
        big_js.needs_clone = true;
        big_js.is_indirect = true;
        big_js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(TypeDescriptor {
            id: t_big,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 501,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants,
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: big_js,
        });

        // Two distinct `Interns` clones: an unreachable item sorting alphabetically BEFORE the
        // reachable item keeps unspecialized string tags unless skipped by `reachable` filtering.
        let unspec_interns = Arc::new(interns.clone());
        let spec_interns = Arc::new(interns);
        let mk_item = |name: &str, shared: Arc<Interns>| {
            let jir = LinkJir::from_summary_with_interns(
                rcgjs_object::jir::summary::ItemSummary::synthetic_available(
                    JsName::from(name),
                    None,
                ),
                shared,
            );
            LinkItem {
                js: String::new(),
                name: JsName::new(name.to_owned()),
                kind: ItemKind::Fn,
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: "test".to_owned(),
                order: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            }
        };
        let dead_name = JsName::new("aaa_unreachable".to_owned());
        let live_name = JsName::new("zzz_reachable".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            dead_name.clone(),
            mk_item(dead_name.as_str(), unspec_interns),
        );
        table.insert(live_name.clone(), mk_item(live_name.as_str(), spec_interns));

        let reachable = vec![live_name];
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });
        let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);
        assert!(
            matches!(
                plan.decisions.get(&t_big),
                Some(SpecializedEnumRepr::IntTag { .. })
            ),
            "expected large enum to specialize to IntTag"
        );

        let nc = crate::lower::NestedClone {
            map: false,
            native_string: false,
            native_vec: false,
        };
        let helper = JsName::new(crate::lower::js::value::large_enum_clone_helper_name(
            t_big, nc,
        ));
        let referenced = BTreeSet::from([helper]);
        let lowered = crate::lower::js::value::needed_enum_clone_lowerings(
            &table,
            &reachable,
            &referenced,
            &BTreeSet::new(),
        );
        assert_eq!(lowered.len(), 1);
        let printed = mires_jsast::jsast::program_to_string(&[lowered[0].1.decl.clone()]);
        assert!(
            printed.contains("case 0:") && !printed.contains("\"Var0\""),
            "clone helper must use reachable specialized IntTag, got:\n{printed}"
        );
    }

    #[test]
    fn broadens_immutable_int_tag_to_2_to_4_variants_and_null_niche_to_trailing_zst() {
        let mut interns = Interns::default();
        let s_f0 = interns.intern_str("_0");
        let s_f1 = interns.intern_str("_1");
        let v_a = interns.intern_str("A");
        let v_b = interns.intern_str("B");
        let v_c = interns.intern_str("C");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_immut_3 = TypeId(3);
        let t_mut_3 = TypeId(4);
        let t_ref_mut_3 = TypeId(5);
        let t_trailing_zst = TypeId(6);
        let t_leading_zst = TypeId(7);

        interns.intern_type(unit_desc(t_unit));
        interns.intern_type(u32_desc(t_u32));

        let mk_3_enum = |id: TypeId, def_hash: u64| {
            let mut js = base_facts(id);
            js.is_indirect = true;
            js.needs_clone = true;
            js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: def_hash,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Enum {
                        variants: vec![
                            VariantDescriptor {
                                name: v_a,
                                fields: vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: t_u32,
                                    offset: 4,
                                }],
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: v_b,
                                fields: vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: t_u32,
                                    offset: 4,
                                }],
                                logical_discr: 1,
                            },
                            VariantDescriptor {
                                name: v_c,
                                fields: Vec::new(),
                                logical_discr: 2,
                            },
                        ],
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js,
            }
        };
        interns.intern_type(mk_3_enum(t_immut_3, 400));
        interns.intern_type(mk_3_enum(t_mut_3, 401));
        let mut ref_mut_d = ref_desc(t_ref_mut_3, t_mut_3, PointerForm::Thin);
        ref_mut_d.kind = TypeKind::Reference {
            pointee: t_mut_3,
            mutable: true,
        };
        interns.intern_type(ref_mut_d);

        // 2-variant enum with trailing ZST field (`some_field == 0`) -> NullNiche.
        let mk_zst_niche = |id: TypeId, def_hash: u64, some_fields: Vec<FieldDescriptor>| {
            let mut js = base_facts(id);
            js.is_indirect = true;
            js.needs_clone = true;
            js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: def_hash,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Enum {
                        variants: vec![
                            VariantDescriptor {
                                name: v_a,
                                fields: Vec::new(),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: v_b,
                                fields: some_fields,
                                logical_discr: 1,
                            },
                        ],
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js,
            }
        };
        interns.intern_type(mk_zst_niche(
            t_trailing_zst,
            402,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: t_u32,
                    offset: 4,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_f1),
                    ty: t_unit,
                    offset: 8,
                },
            ],
        ));
        interns.intern_type(mk_zst_niche(
            t_leading_zst,
            403,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: t_unit,
                    offset: 4,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_f1),
                    ty: t_u32,
                    offset: 4,
                },
            ],
        ));

        let shared = Arc::new(interns);
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 404,
                },
                instantiation: 0,
            },
            locals: rcgjs_object::index_vec::IndexVec::from(vec![
                crate::jir::semantic::Local {
                    ty: t_unit,
                    role: crate::jir::semantic::LocalRole::Return,
                },
                crate::jir::semantic::Local {
                    ty: t_mut_3,
                    role: crate::jir::semantic::LocalRole::Temporary,
                },
                crate::jir::semantic::Local {
                    ty: t_ref_mut_3,
                    role: crate::jir::semantic::LocalRole::Temporary,
                },
            ]),
            blocks: rcgjs_object::index_vec::IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: t_ref_mut_3,
                        },
                        value: Rvalue::Reference {
                            place: Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: t_mut_3,
                            },
                            kind: BorrowKind::Mutable,
                        },
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
        });
        let mut table = BTreeMap::new();
        let fn_name = JsName::new("broaden_user".to_owned());
        let jir = LinkJir::from_decoded(
            rcgjs_object::jir::summary::ItemSummary::synthetic_available(
                fn_name.clone(),
                Some(body.item()),
            ),
            body,
            rcgjs_object::jir::origin::OriginTable::empty(StrId(0)),
            shared,
            crate::opts::StrRepr::Bytes,
        );
        table.insert(
            fn_name.clone(),
            LinkItem {
                js: String::new(),
                name: fn_name.clone(),
                kind: ItemKind::Fn,
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: "test".to_owned(),
                order: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            },
        );
        let reachable = vec![fn_name.clone()];
        let offered = vec![fn_name.clone()];
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });

        let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
        assert!(
            plan.immutable_int_tag_enums.contains(&t_immut_3),
            "3-variant deeply immutable IntTag enum must be marked immutable"
        );
        assert!(
            !plan.immutable_int_tag_enums.contains(&t_mut_3),
            "mutated 3-variant IntTag enum must stay mutable"
        );
        assert_eq!(
            plan.decisions.get(&t_trailing_zst),
            Some(&SpecializedEnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            }),
            "trailing ZST field at some_field == 0 must qualify for NullNiche"
        );
        assert_eq!(
            plan.decisions.get(&t_leading_zst),
            Some(&SpecializedEnumRepr::SentinelNiche {
                none_variant: 0,
                some_variant: 1,
                some_field: 1,
            }),
            "leading ZST field at some_field == 1 must keep SentinelNiche"
        );
        let updated = &table[&fn_name].jir.interns().unwrap().types;
        assert!(!updated.needs_clone(t_immut_3));
        assert!(updated.needs_clone(t_mut_3));
        assert!(!updated.is_indirect(t_trailing_zst));
        assert_eq!(
            updated.field(t_trailing_zst, Some(1), 0).unwrap().key,
            FieldKey::Transparent
        );
    }

    #[test]
    fn const_tree_aggregate_newtype_erasure_executes_in_node_and_respects_guards() {
        let mut interns = Interns::default();
        let s_f0 = interns.intern_str("_0");
        let s_f1 = interns.intern_str("_1");
        let s_lazy = interns.intern_str("LazyStateID");
        let s_trans = interns.intern_str("OnepassTrans");
        let s_tagged = interns.intern_str("TaggedId");
        let s_outer = interns.intern_str("OuterId");
        let s_bad = interns.intern_str("BadArity");
        let s_static_wrap = interns.intern_str("StaticProjWrap");
        let s_c_wrap = interns.intern_str("CWrap");
        let s_outer_transp = interns.intern_str("OuterTransparent");
        let s_static_name = interns.intern_str("STATIC_WRAP");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_u64 = TypeId(3);
        let t_lazy = TypeId(4);
        let t_trans = TypeId(5);
        let t_tagged = TypeId(6);
        let t_outer = TypeId(7);
        let t_bad = TypeId(8);
        let t_static_wrap = TypeId(9);
        let t_c_wrap = TypeId(10);
        let t_outer_transp = TypeId(11);
        let t_ref_u32 = TypeId(12);

        interns.intern_type(unit_desc(t_unit));
        interns.intern_type(u32_desc(t_u32));
        let mut u64_js = base_facts(t_u64);
        u64_js.int = Some(IntFacts {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W64,
        });
        interns.intern_type(TypeDescriptor {
            id: t_u64,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W64,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: u64_js,
        });
        interns.intern_type(ref_desc(t_ref_u32, t_u32, PointerForm::Slot));

        let mk_struct = |id: TypeId,
                         def_hash: u64,
                         vname: StrId,
                         fields: Vec<FieldDescriptor>,
                         size: u64,
                         align: u64,
                         abi: NominalAbi| {
            let mut js = base_facts(id);
            js.is_indirect = true;
            js.needs_clone = true;
            js.fields = fields.clone();
            TypeDescriptor {
                id,
                name: Some(vname),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: def_hash,
                    },
                    args: Vec::new(),
                    kind: rcgjs_object::jir::types::AdtKind::Struct {
                        name: vname,
                        fields,
                    },
                    meta: rcgjs_object::jir::types::AdtMeta {
                        abi,
                        ..Default::default()
                    },
                },
                layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(align).unwrap()),
                js,
            }
        };

        let one_field = |ty| {
            vec![FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty,
                offset: 0,
            }]
        };
        interns.intern_type(mk_struct(
            t_lazy,
            201,
            s_lazy,
            one_field(t_u32),
            4,
            4,
            NominalAbi::Rust,
        ));
        interns.intern_type(mk_struct(
            t_trans,
            202,
            s_trans,
            one_field(t_u64),
            8,
            8,
            NominalAbi::Rust,
        ));
        interns.intern_type(mk_struct(
            t_tagged,
            203,
            s_tagged,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: t_unit,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_f1),
                    ty: t_u32,
                    offset: 0,
                },
            ],
            4,
            4,
            NominalAbi::Rust,
        ));
        interns.intern_type(mk_struct(
            t_outer,
            204,
            s_outer,
            one_field(t_lazy),
            4,
            4,
            NominalAbi::Rust,
        ));
        interns.intern_type(mk_struct(
            t_bad,
            205,
            s_bad,
            one_field(t_u32),
            4,
            4,
            NominalAbi::Rust,
        ));
        interns.intern_type(mk_struct(
            t_static_wrap,
            206,
            s_static_wrap,
            one_field(t_u32),
            4,
            4,
            NominalAbi::Rust,
        ));
        interns.intern_type(mk_struct(
            t_c_wrap,
            207,
            s_c_wrap,
            one_field(t_u32),
            4,
            4,
            NominalAbi::C,
        ));
        // Pre-existing backend-transparent `#[repr(transparent)] struct OuterTransparent(CWrap)`:
        // its backend-emitted constant is ALREADY `ConstTree::Aggregate([Scalar(55)])` for `CWrap`.
        let mut outer_transp_desc = mk_struct(
            t_outer_transp,
            208,
            s_outer_transp,
            vec![FieldDescriptor {
                key: FieldKey::Transparent,
                ty: t_c_wrap,
                offset: 0,
            }],
            4,
            4,
            NominalAbi::Transparent,
        );
        outer_transp_desc.js.transparent = Some(TransparentField {
            field: 0,
            ty: t_c_wrap,
        });
        outer_transp_desc.js.peeled = t_c_wrap;
        interns.intern_type(outer_transp_desc);

        let shared = Arc::new(interns);
        let static_item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 900,
            },
            instantiation: 0,
        };
        let static_body = Body::Static(StaticBody {
            item: static_item_id,
            ty: t_static_wrap,
            init: ConstTree::Aggregate(vec![ConstTree::Scalar { bits: 11, bytes: 4 }]),
            mutable: false,
        });

        let mk_assign = |local: u32, ty: TypeId, tree: ConstTree| Statement {
            kind: StatementKind::Assign {
                destination: Place {
                    local: LocalId(local),
                    projection: Vec::new(),
                    ty,
                },
                value: Rvalue::Use(Operand {
                    kind: OperandKind::Constant(Constant::Memory(tree)),
                    ty,
                }),
            },
        };
        let fn_body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 901,
                },
                instantiation: 0,
            },
            locals: rcgjs_object::index_vec::IndexVec::from(vec![
                crate::jir::semantic::Local {
                    ty: t_unit,
                    role: crate::jir::semantic::LocalRole::Return,
                },
                crate::jir::semantic::Local {
                    ty: t_lazy,
                    role: crate::jir::semantic::LocalRole::Temporary,
                },
                crate::jir::semantic::Local {
                    ty: t_trans,
                    role: crate::jir::semantic::LocalRole::Temporary,
                },
                crate::jir::semantic::Local {
                    ty: t_tagged,
                    role: crate::jir::semantic::LocalRole::Temporary,
                },
                crate::jir::semantic::Local {
                    ty: t_outer,
                    role: crate::jir::semantic::LocalRole::Temporary,
                },
                crate::jir::semantic::Local {
                    ty: t_bad,
                    role: crate::jir::semantic::LocalRole::Temporary,
                },
                crate::jir::semantic::Local {
                    ty: t_ref_u32,
                    role: crate::jir::semantic::LocalRole::Temporary,
                },
                crate::jir::semantic::Local {
                    ty: t_outer_transp,
                    role: crate::jir::semantic::LocalRole::Temporary,
                },
            ]),
            blocks: rcgjs_object::index_vec::IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    mk_assign(
                        1,
                        t_lazy,
                        ConstTree::Aggregate(vec![ConstTree::Scalar { bits: 42, bytes: 4 }]),
                    ),
                    mk_assign(
                        2,
                        t_trans,
                        ConstTree::Aggregate(vec![ConstTree::Scalar {
                            bits: 0x1_0000_0005,
                            bytes: 8,
                        }]),
                    ),
                    mk_assign(
                        3,
                        t_tagged,
                        ConstTree::Aggregate(vec![
                            ConstTree::Unit,
                            ConstTree::Scalar { bits: 99, bytes: 4 },
                        ]),
                    ),
                    mk_assign(
                        4,
                        t_outer,
                        ConstTree::Aggregate(vec![ConstTree::Aggregate(vec![ConstTree::Scalar {
                            bits: 7,
                            bytes: 4,
                        }])]),
                    ),
                    // Mismatched arity (0 fields for 1-field struct) -> must keep BadArity un-erased.
                    mk_assign(5, t_bad, ConstTree::Aggregate(Vec::new())),
                    // StaticField named projection -> must keep StaticProjWrap un-erased.
                    mk_assign(
                        6,
                        t_ref_u32,
                        ConstTree::StaticField {
                            target: StaticRef {
                                definition: static_item_id.definition,
                                link_name: s_static_name,
                            },
                            path: StaticPath::single(
                                rcgjs_object::jir::semantic::StaticStep::Field(s_f0),
                            ),
                        },
                    ),
                    // Pre-existing transparent OuterTransparent(CWrap) -> must keep CWrap Aggregate intact.
                    mk_assign(
                        7,
                        t_outer_transp,
                        ConstTree::Aggregate(vec![ConstTree::Scalar { bits: 55, bytes: 4 }]),
                    ),
                ],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
        });

        let mut table = BTreeMap::new();
        let fn_name = JsName::new("const_agg_user".to_owned());
        let static_js = JsName::new("STATIC_WRAP".to_owned());
        let mk_item = |name: JsName, kind: ItemKind, body: Body| {
            let summary = rcgjs_object::jir::summary::ItemSummary::synthetic_available(
                name.clone(),
                Some(body.item()),
            )
            .with_kind(kind);
            let jir = LinkJir::from_decoded(
                summary,
                body,
                rcgjs_object::jir::origin::OriginTable::empty(StrId(0)),
                Arc::clone(&shared),
                crate::opts::StrRepr::Bytes,
            );
            LinkItem {
                js: String::new(),
                name,
                kind,
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: "test".to_owned(),
                order: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            }
        };
        table.insert(
            fn_name.clone(),
            mk_item(fn_name.clone(), ItemKind::Fn, fn_body),
        );
        table.insert(
            static_js.clone(),
            mk_item(static_js.clone(), ItemKind::Static, static_body),
        );
        let reachable = vec![fn_name.clone(), static_js.clone()];
        let offered = vec![fn_name.clone(), static_js];
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });

        let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
        assert_eq!(
            plan.newtype_erasures.get(&t_lazy),
            Some(&TransparentField {
                field: 0,
                ty: t_u32
            })
        );
        assert_eq!(
            plan.newtype_erasures.get(&t_trans),
            Some(&TransparentField {
                field: 0,
                ty: t_u64
            })
        );
        assert_eq!(
            plan.newtype_erasures.get(&t_tagged),
            Some(&TransparentField {
                field: 1,
                ty: t_u32
            })
        );
        assert_eq!(
            plan.newtype_erasures.get(&t_outer),
            Some(&TransparentField {
                field: 0,
                ty: t_lazy
            })
        );
        assert!(
            !plan.newtype_erasures.contains_key(&t_bad),
            "mismatched-arity ConstTree::Aggregate must keep newtype excluded"
        );
        assert!(
            !plan.newtype_erasures.contains_key(&t_static_wrap),
            "StaticField named projection must keep newtype excluded"
        );
        assert!(
            !plan.newtype_erasures.contains_key(&t_c_wrap),
            "#[repr(C)] struct must stay excluded"
        );

        let rewritten = table[&fn_name].jir.body().unwrap();
        let blocks = &rewritten.as_fn().unwrap().blocks;
        let stmts = &blocks[BlockId(0)].statements;
        let const_tree_at = |idx: usize| match &stmts[idx].kind {
            StatementKind::Assign {
                value: Rvalue::Use(op),
                ..
            } => match &op.kind {
                OperandKind::Constant(Constant::Memory(tree)) => tree.clone(),
                other => panic!("expected memory const at stmt {idx}, got {other:?}"),
            },
            other => panic!("expected assign at stmt {idx}, got {other:?}"),
        };
        assert_eq!(const_tree_at(0), ConstTree::Scalar { bits: 42, bytes: 4 });
        assert_eq!(
            const_tree_at(1),
            ConstTree::Scalar {
                bits: 0x1_0000_0005,
                bytes: 8
            }
        );
        assert_eq!(const_tree_at(2), ConstTree::Scalar { bits: 99, bytes: 4 });
        assert_eq!(const_tree_at(3), ConstTree::Scalar { bits: 7, bytes: 4 });
        assert_eq!(
            const_tree_at(6),
            ConstTree::Aggregate(vec![ConstTree::Scalar { bits: 55, bytes: 4 }]),
            "pre-existing backend-transparent OuterTransparent(CWrap) must NOT strip CWrap's Aggregate"
        );

        // Lower rewritten AND defense-in-depth un-rewritten constants to JS and verify in Node.
        let updated_interns = table[&fn_name].jir.interns().unwrap();
        let mut fb = mires_jir_ssa::repr::FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 999,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
        );
        fb.terminate(
            mires_jir_ssa::repr::FuncBuilder::ENTRY,
            mires_jir_ssa::repr::RTerm::Return(None),
        );
        let dummy_func = fb.finish();
        let plan_fn = crate::lower::fuse::plan(
            &dummy_func,
            None,
            &updated_interns.types,
            updated_interns,
            &opts,
        );
        let summary = rcgjs_object::jir::summary::ItemSummary::synthetic_available(
            JsName::from("const_agg_user"),
            None,
        );
        let mut cx = crate::lower::js::JsCx::new(
            &dummy_func,
            &plan_fn,
            &updated_interns.types,
            updated_interns,
            &opts,
            &summary,
            None,
        );
        let e_lazy = cx
            .const_expr(&const_tree_at(0), t_lazy)
            .expect("lower rewritten LazyStateID");
        let e_trans = cx
            .const_expr(&const_tree_at(1), t_trans)
            .expect("lower rewritten OnepassTrans");
        let e_tagged_raw = cx
            .const_expr(
                &ConstTree::Aggregate(vec![
                    ConstTree::Unit,
                    ConstTree::Scalar { bits: 99, bytes: 4 },
                ]),
                t_tagged,
            )
            .expect("lower raw Aggregate defense-in-depth TaggedId");
        let e_outer = cx
            .const_expr(&const_tree_at(3), t_outer)
            .expect("lower rewritten OuterId");
        let e_c_wrap = cx
            .const_expr(&const_tree_at(6), t_outer_transp)
            .expect("lower OuterTransparent(CWrap)");
        let (lo, hi) = cx
            .const_i64_pair(
                &ConstTree::Aggregate(vec![ConstTree::Scalar {
                    bits: 0x1_0000_0005,
                    bytes: 8,
                }]),
                t_trans,
            )
            .expect("const_i64_pair through transparent Aggregate");
        assert_eq!(mires_jsast::jsast::expr_to_string(&lo), "5");
        assert_eq!(mires_jsast::jsast::expr_to_string(&hi), "1");

        let js_check = format!(
            "const a = {};\n\
             const b = {};\n\
             const c = {};\n\
             const d = {};\n\
             const e = {};\n\
             if (a !== 42 || b !== 4294967301n || c !== 99 || d !== 7 || e._0 !== 55) {{\n\
               throw new Error(JSON.stringify({{ a, b: String(b), c, d, e }}));\n\
             }}\n\
             console.log('CONST_AGG_OK');\n",
            mires_jsast::jsast::expr_to_string(&e_lazy),
            mires_jsast::jsast::expr_to_string(&e_trans),
            mires_jsast::jsast::expr_to_string(&e_tagged_raw),
            mires_jsast::jsast::expr_to_string(&e_outer),
            mires_jsast::jsast::expr_to_string(&e_c_wrap),
        );
        let output = std::process::Command::new("node")
            .arg("-e")
            .arg(&js_check)
            .output()
            .expect("run node");
        assert!(
            output.status.success()
                && String::from_utf8_lossy(&output.stdout).contains("CONST_AGG_OK"),
            "node execution failed:\nstdout: {}\nstderr: {}\njs:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
            js_check
        );
    }

    #[test]
    fn internal_repr_c_pins_self_without_poisoning_inner_types_while_exported_repr_c_excludes() {
        let mut interns = Interns::default();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_data = interns.intern_str("data");
        let s_strong = interns.intern_str("strong");
        let s_id = interns.intern_str("id");
        let s_opt = interns.intern_str("opt");
        let s_arc_inner = interns.intern_str("ArcInner");
        let s_exp_c = interns.intern_str("ExportedC");
        let s_inner_id = interns.intern_str("InnerLazyId");
        let s_exp_id = interns.intern_str("ExportedLazyId");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_inner_id = TypeId(3);
        let t_inner_opt = TypeId(4);
        let t_arc_inner = TypeId(5);
        let t_exp_id = TypeId(6);
        let t_exp_opt = TypeId(7);
        let t_exp_c = TypeId(8);

        interns.intern_type(unit_desc(t_unit));
        interns.intern_type(u32_desc(t_u32));

        let mk_struct = |id: TypeId,
                         def_hash: u64,
                         vname: StrId,
                         fields: Vec<FieldDescriptor>,
                         size: u64,
                         abi: NominalAbi| {
            let mut js = base_facts(id);
            js.is_indirect = true;
            js.needs_clone = true;
            js.fields = fields.clone();
            TypeDescriptor {
                id,
                name: Some(vname),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: def_hash,
                    },
                    args: Vec::new(),
                    kind: rcgjs_object::jir::types::AdtKind::Struct {
                        name: vname,
                        fields,
                    },
                    meta: rcgjs_object::jir::types::AdtMeta {
                        abi,
                        ..Default::default()
                    },
                },
                layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(4).unwrap()),
                js,
            }
        };

        interns.intern_type(mk_struct(
            t_inner_id,
            301,
            s_inner_id,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: t_u32,
                offset: 0,
            }],
            4,
            NominalAbi::Rust,
        ));
        interns.intern_type(option_desc(t_inner_opt, t_inner_id, s_none, s_some, s_f0));
        interns.intern_type(mk_struct(
            t_arc_inner,
            302,
            s_arc_inner,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_strong),
                    ty: t_u32,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_data),
                    ty: t_inner_opt,
                    offset: 4,
                },
            ],
            12,
            NominalAbi::C,
        ));

        interns.intern_type(mk_struct(
            t_exp_id,
            303,
            s_exp_id,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: t_u32,
                offset: 0,
            }],
            4,
            NominalAbi::Rust,
        ));
        interns.intern_type(option_desc(t_exp_opt, t_exp_id, s_none, s_some, s_f0));
        interns.intern_type(mk_struct(
            t_exp_c,
            304,
            s_exp_c,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_id),
                    ty: t_exp_id,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_opt),
                    ty: t_exp_opt,
                    offset: 4,
                },
            ],
            12,
            NominalAbi::C,
        ));

        let shared = Arc::new(interns);
        let mk_fn = |name: &str, hash: u64, res: TypeId, exported: bool| {
            let linkage = if exported {
                Linkage::exported(name.into())
            } else {
                Linkage::internal()
            };
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                locals: rcgjs_object::index_vec::IndexVec::from(vec![
                    crate::jir::semantic::Local {
                        ty: res,
                        role: crate::jir::semantic::LocalRole::Return,
                    },
                ]),
                blocks: rcgjs_object::index_vec::IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: Vec::new(),
                    result: res,
                    abi: AbiSignature::default(),
                },
            });
            let summary = rcgjs_object::jir::summary::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(body.item()),
            )
            .with_linkage(linkage.clone());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                rcgjs_object::jir::origin::OriginTable::empty(StrId(0)),
                Arc::clone(&shared),
                crate::opts::StrRepr::Bytes,
            );
            LinkItem {
                js: String::new(),
                name: JsName::new(name.to_owned()),
                kind: ItemKind::Fn,
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                debug_path: String::new(),
                crate_name: "test".to_owned(),
                order: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            }
        };

        let mut table = BTreeMap::new();
        let internal_name = JsName::new("internal_arc_user".to_owned());
        let exported_name = JsName::new("exported_c_api".to_owned());
        table.insert(
            internal_name.clone(),
            mk_fn("internal_arc_user", 401, t_arc_inner, false),
        );
        table.insert(
            exported_name.clone(),
            mk_fn("exported_c_api", 402, t_exp_c, true),
        );
        let reachable = vec![internal_name, exported_name];
        let offered = reachable.clone();
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });

        let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
        assert!(
            !plan.newtype_erasures.contains_key(&t_arc_inner),
            "internal #[repr(C)] wrapper itself must stay pinned"
        );
        assert_eq!(
            plan.newtype_erasures.get(&t_inner_id),
            Some(&TransparentField {
                field: 0,
                ty: t_u32
            }),
            "internal #[repr(C)] wrapper (ArcInner/CacheLine) must NOT poison inner newtypes"
        );
        assert_eq!(
            plan.decisions.get(&t_inner_opt),
            Some(&SpecializedEnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1
            }),
            "internal #[repr(C)] wrapper must NOT poison inner Option<InnerLazyId> NullNiche"
        );
        assert!(
            !plan.newtype_erasures.contains_key(&t_exp_id),
            "exported #[repr(C)] struct must transitively exclude its inner newtypes"
        );
        assert!(
            !plan.decisions.contains_key(&t_exp_opt),
            "exported #[repr(C)] struct must transitively exclude its inner Option"
        );
    }
}
