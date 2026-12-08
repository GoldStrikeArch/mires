//! Whole-program and per-function eligibility & boundary scanning for link-time enum
//! representation specialization, newtype erasure, deep-immutability, and Smi `u32` fields.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::semantic::{
    BlockId, Body, BodySemantic, BorrowKind, Call, CallSemantic, Callee, CastKind, ConstTree,
    Constant, DropGlue, FnBody, GlobalReference, HostPayload, ItemId, LocalId, Operand,
    OperandKind, Place, Projection, Rvalue, Statement, StatementKind, StaticRef, StaticStep,
    Terminator, TypeId, Unwind,
};
use rcgjs_object::jir::types::{
    AdtKind, BoundaryKind, FieldKey, IteratorIdentity, PinnedBoundary, TypeDescriptor, TypeKind,
    TypeTable,
};
use rcgjs_object::object::ItemKind;

use crate::analysis::type_escape::{
    descriptor_escape_flags, is_js_boundary_item, lookup_desc, peel_global, InternsKey,
    TypeEscapeAudit, TypeEscapeFlags,
};
use crate::item::{JsName, LinkItem};
use crate::opts::{OptimizerPass, Opts};
use crate::plan::smi_fields::{SmiFuncScanner, SmiScanState};

use super::analyze::{is_zst_global, single_non_zst_field};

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

/// Scans every live item's descriptors, signatures, and reachable MIR blocks to record boundary
/// enum exclusions, host-boundary types, newtype exclusions, deep-immutability disqualifications,
/// and `smi_u32_fields` disqualifications.
pub(super) struct EnumBoundaryScanner<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    offered_set: BTreeSet<&'a str>,
    items_by_id: BTreeMap<ItemId, &'a str>,
    drop_glue_by_ty: BTreeMap<TypeId, &'a str>,
    global_types: &'a BTreeMap<TypeId, TypeDescriptor>,
    opts: &'a Opts,
    seen_interns: BTreeSet<InternsKey>,
    pub(super) audit: TypeEscapeAudit,
    pub(super) cast_pairs: Vec<(TypeId, TypeId)>,
}

impl<'a> EnumBoundaryScanner<'a> {
    pub(super) fn new(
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
            seen_interns: BTreeSet::new(),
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

    pub(super) fn scan_live_items(&mut self, live_set: &BTreeSet<&str>, smi: &mut SmiScanState) {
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
    pub(super) fn exclude_boundary_host_hashmap_entry_options(&mut self) {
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
        if self.seen_interns.insert(InternsKey::of(interns)) {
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
            HostIntrinsic::FuturePromise => (true, 1usize),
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
