//! Whole-program and per-function eligibility & boundary scanning for link-time enum
//! representation specialization, newtype erasure, deep-immutability, and Smi `u32` fields.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BlockId, Body, BodySemantic, BorrowKind, Call, CallSemantic, Callee, CastKind, ConstTree,
    Constant, DropGlue, FnBody, GlobalReference, HostPayload, ItemId, LocalId, Operand,
    OperandKind, Place, Projection, Rvalue, Statement, StatementKind, StaticRef, StaticStep,
    Terminator, TypeId, Unwind,
};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, FieldKey, IteratorIdentity, PinnedBoundary, TypeDescriptor, TypeKind,
    TypeTable, WireEnumRepr,
};
use mires_object::object::ItemKind;

use crate::analysis::type_escape::{
    child_escape_flags, descriptor_escape_flags, for_each_child_type, is_js_boundary_item,
    lookup_desc, peel_global, ChildTypeMode, TypeEscapeAudit, TypeEscapeFlags,
};
use crate::item::{JsName, LinkItem};
use crate::opt::pass_config::PassConfig;
use crate::opts::Opts;
use crate::plan::smi_fields::{SmiEscapeSink, SmiFuncScanner, SmiScanState};
use crate::ptr_key::InternsKey;

use super::analyze::{is_zst_global, single_non_zst_field};

const FLAG_BITS: [(u32, TypeEscapeFlags); 11] = [
    (1 << 0, TypeEscapeFlags::EXPORTED),
    (1 << 1, TypeEscapeFlags::HOST_BOUNDARY),
    (1 << 2, TypeEscapeFlags::REPR_C),
    (1 << 3, TypeEscapeFlags::VTABLE_CONCRETE),
    (1 << 4, TypeEscapeFlags::RAW_PTR_TAKEN),
    (1 << 5, TypeEscapeFlags::TRANSMUTED),
    (1 << 6, TypeEscapeFlags::UNSAFE_CELL),
    (1 << 7, TypeEscapeFlags::STATIC_INIT),
    (1 << 8, TypeEscapeFlags::UNLOWERED_REF),
    (1 << 9, TypeEscapeFlags::MUTATED),
    (1 << 10, TypeEscapeFlags::NEWTYPE_PINNED),
];

/// Encodes [`TypeEscapeFlags`] into a stable wire bitmask (`u32`).
pub(super) fn flags_to_bits(flags: TypeEscapeFlags) -> u32 {
    let mut bits = 0u32;
    for &(bit, flag) in &FLAG_BITS {
        if flags.contains(flag) {
            bits |= bit;
        }
    }
    bits
}

/// Decodes a wire bitmask (`u32`) back into [`TypeEscapeFlags`].
pub(super) fn bits_to_flags(bits: u32) -> TypeEscapeFlags {
    let mut flags = TypeEscapeFlags::NONE;
    for &(bit, flag) in &FLAG_BITS {
        if (bits & bit) != 0 {
            flags.insert(flag);
        }
    }
    flags
}

/// Builds `ItemId -> item name` from S2 `ItemSummary` metadata (falling back to decoded `Body`).
pub(super) fn build_items_by_id(table: &BTreeMap<JsName, LinkItem>) -> BTreeMap<ItemId, &str> {
    table
        .values()
        .filter_map(|item| {
            let id = item
                .jir
                .summary()
                .and_then(|s| s.key.item)
                .or_else(|| item.jir.body_item_id())?;
            Some((id, item.name.as_str()))
        })
        .collect()
}

/// Builds `peeled_dropped_ty -> drop_glue name` using S2 `ThinSummary::drop_glue_ty` when present
/// and falling back to decoded `BodySemantic::DropGlue`.
pub(super) fn build_drop_glue_by_ty<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
) -> BTreeMap<TypeId, &'a str> {
    table
        .values()
        .filter_map(|item| {
            let ty = item
                .jir
                .summary()
                .and_then(|s| s.thin())
                .and_then(|t| t.drop_glue_ty())
                .or_else(|| {
                    if let BodySemantic::DropGlue { ty, .. } = item.jir.semantic()? {
                        Some(ty)
                    } else {
                        None
                    }
                })?;
            Some((peel_global(ty, global_types), item.name.as_str()))
        })
        .collect()
}

/// Extracts `(fn_ty -> [input_tys..., output_ty])` edges from every `FnDef`/`FnPtr` descriptor in
/// `interns` so global transitive closure propagation preserves signature edges without retaining
/// `SigId` tables.
pub(super) fn collect_interns_fn_sig_edges(
    interns: &Interns,
    out: &mut BTreeMap<TypeId, BTreeSet<TypeId>>,
) {
    for desc in interns.types.iter() {
        let (TypeKind::FnDef { sig, .. } | TypeKind::FnPtr { sig }) = desc.kind else {
            continue;
        };
        let Some(sig_desc) = interns.sig(sig) else {
            continue;
        };
        let entry = out.entry(desc.id).or_default();
        entry.extend(sig_desc.inputs.iter().copied());
        entry.insert(sig_desc.output);
    }
}

/// Extracts `(val_ty, option_ty)` pairs from `PinnedBoundary::Host` `MapEntry<V>` descriptors in
/// `interns`.
pub(super) fn collect_interns_map_entry_options(
    interns: &Interns,
    out: &mut BTreeSet<(TypeId, TypeId)>,
) {
    for desc in interns.types.iter() {
        if desc.boundary() != PinnedBoundary::Host {
            continue;
        }
        let TypeKind::Adt {
            args,
            kind: AdtKind::Struct { name, fields, .. },
            ..
        } = &desc.kind
        else {
            continue;
        };
        if interns.str(*name) != Some("MapEntry") {
            continue;
        }
        let Some(&val_ty) = args.first() else {
            continue;
        };
        if let Some(field) = fields
            .iter()
            .find(|f| matches!(f.key, FieldKey::Name(id) if interns.str(id) == Some("value")))
        {
            out.insert((val_ty, field.ty));
        }
    }
}

/// Bitmask summarizing single-payload `"_0"` JS key shape for a 2-variant
/// `WireEnumRepr::Tag { fieldless: false }` enum, computed while `Interns` strings are in hand:
/// - `ENUM_SHAPE_V0_SINGLE_IS_0` (`1 << 0`): variant 0's sole non-ZST field has JS key `"_0"`.
/// - `ENUM_SHAPE_V1_SINGLE_IS_0` (`1 << 1`): variant 1's sole non-ZST field has JS key `"_0"`.
pub(super) const ENUM_SHAPE_V0_SINGLE_IS_0: u8 = 1 << 0;
pub(super) const ENUM_SHAPE_V1_SINGLE_IS_0: u8 = 1 << 1;

/// Extracts the single-payload `"_0"` JS key shape of `desc` using `interns`, returning `None`
/// if any variant field descriptor is absent from `interns.types`.
pub(super) fn compute_enum_key_shape(desc: &TypeDescriptor, interns: &Interns) -> Option<u8> {
    if !matches!(
        desc.js.enum_repr(),
        Some(WireEnumRepr::Tag { fieldless: false })
    ) || desc.tag_key().is_some()
    {
        return Some(0);
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return Some(0);
    };
    if variants.len() != 2 {
        return Some(0);
    }
    for v in variants {
        for f in &v.fields {
            interns.types.get(f.ty)?;
        }
    }
    let mut shape = 0u8;
    for (vi, bit) in [
        (
            mires_object::jir::types::VariantIdx(0),
            ENUM_SHAPE_V0_SINGLE_IS_0,
        ),
        (
            mires_object::jir::types::VariantIdx(1),
            ENUM_SHAPE_V1_SINGLE_IS_0,
        ),
    ] {
        let mut single: Option<FieldKey> = None;
        let mut multi = false;
        for f in &variants[vi].fields {
            if interns.types.is_zst(f.ty) {
                continue;
            }
            if single.is_some() {
                multi = true;
                break;
            }
            single = Some(f.key);
        }
        if !multi {
            if let Some(FieldKey::Name(str_id)) = single {
                if interns.str(str_id) == Some("_0") {
                    shape |= bit;
                }
            }
        }
    }
    Some(shape)
}

/// Collects tuple-field JS key shapes for all eligible enums in `interns` (`0` conflicts fail
/// closed).
pub(super) fn collect_interns_enum_key_shapes(interns: &Interns, out: &mut BTreeMap<TypeId, u8>) {
    for desc in interns.types.iter() {
        let Some(shape) = compute_enum_key_shape(desc, interns) else {
            continue;
        };
        if shape == 0 {
            continue;
        }
        out.entry(desc.id)
            .and_modify(|prev| {
                if *prev != shape {
                    *prev = 0;
                }
            })
            .or_insert(shape);
    }
}

/// Collects tuple-field JS key shapes across all unique `Interns` in `table`.
pub(super) fn collect_table_enum_key_shapes(
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeMap<TypeId, u8> {
    let mut seen_interns: BTreeSet<InternsKey<'_>> = BTreeSet::new();
    let mut out = BTreeMap::new();
    for item in table.values() {
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if seen_interns.insert(InternsKey::of(interns)) {
            collect_interns_enum_key_shapes(interns, &mut out);
        }
    }
    out.retain(|_, v| *v != 0);
    out
}

/// Collects all `(val_ty, option_ty)` `MapEntry<V>` pairs across unique `Interns` in `table`.
pub(super) fn collect_table_map_entry_options(
    table: &BTreeMap<JsName, LinkItem>,
) -> Vec<(TypeId, TypeId)> {
    let mut seen_interns: BTreeSet<InternsKey<'_>> = BTreeSet::new();
    let mut out = BTreeSet::new();
    for item in table.values() {
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if seen_interns.insert(InternsKey::of(interns)) {
            collect_interns_map_entry_options(interns, &mut out);
        }
    }
    out.into_iter().collect()
}

/// Pins every compiler-recognized container, boundary kind, or iterator struct and its field types
/// against link-time newtype erasure so hardcoded lowering paths never lose expected field names.
pub(super) fn apply_global_descriptor_pins(
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    audit: &mut TypeEscapeAudit,
) {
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
}

/// Propagates `seeds` transitively across `global_types` AND `fn_sig_edges`, populating both
/// `audit.flags` and `audit.closure_done` identically to per-`Interns` `mark_closure` walks.
pub(super) fn propagate_closure_seeds(
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    fn_sig_edges: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    seeds: &BTreeMap<TypeId, TypeEscapeFlags>,
    audit: &mut TypeEscapeAudit,
) {
    if fn_sig_edges.is_empty() {
        for (&ty, &flags) in seeds {
            audit.mark_closure_global(ty, flags, global_types);
        }
        return;
    }

    let mut visited_bits: BTreeMap<TypeId, u32> = BTreeMap::new();
    let mut stack: Vec<(TypeId, u32)> = seeds
        .iter()
        .filter_map(|(&ty, &flags)| {
            let bits = flags_to_bits(flags);
            (bits != 0).then_some((ty, bits))
        })
        .collect();
    let mut extra_seed_bits: BTreeMap<TypeId, u32> = BTreeMap::new();

    while let Some((ty, bits)) = stack.pop() {
        let seen = visited_bits.entry(ty).or_insert(0);
        let new_bits = bits & !*seen;
        if new_bits == 0 {
            continue;
        }
        *seen |= new_bits;
        if let Some(desc) = global_types.get(&ty) {
            let child_bits = flags_to_bits(child_escape_flags(desc, bits_to_flags(new_bits)));
            if child_bits != 0 {
                for_each_child_type(desc, None, ChildTypeMode::Full, |child| {
                    let child_seen = visited_bits.get(&child).copied().unwrap_or(0);
                    if (child_bits & !child_seen) != 0 {
                        stack.push((child, child_bits));
                    }
                });
            }
        }
        if let Some(sig_children) = fn_sig_edges.get(&ty) {
            for &child in sig_children {
                *extra_seed_bits.entry(child).or_insert(0) |= new_bits;
                let child_seen = visited_bits.get(&child).copied().unwrap_or(0);
                if (new_bits & !child_seen) != 0 {
                    stack.push((child, new_bits));
                }
            }
        }
    }

    for (&ty, &flags) in seeds {
        audit.mark_closure_global(ty, flags, global_types);
    }
    for (ty, bits) in extra_seed_bits {
        audit.mark_closure_global(ty, bits_to_flags(bits), global_types);
    }
}

/// A host map exposed by one codegen unit can have its entries built in another.
/// Protect the layout expected by export conversion in both.
pub(super) fn exclude_boundary_host_hashmap_entry_options_from_facts(
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    map_entry_options: &[(TypeId, TypeId)],
    audit: &mut TypeEscapeAudit,
) {
    let mut val_tys: BTreeSet<TypeId> = BTreeSet::new();
    for ty in audit.types_with_closure_flags(TypeEscapeFlags::BOUNDARY_WALK) {
        let Some(desc) = global_types.get(&ty) else {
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

    for &(val_ty, opt_ty) in map_entry_options {
        if val_tys.contains(&val_ty) {
            audit.mark_direct(
                peel_global(opt_ty, global_types),
                TypeEscapeFlags::UNLOWERED_REF,
            );
        }
    }

    // Some codegen units describe `Option<V>` without describing `MapEntry<V>`.
    for (&id, desc) in global_types {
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
            || variants.iter().any(|v| {
                v.fields.len() == 1
                    && val_tys.contains(&v.fields[mires_object::jir::types::FieldIdx(0)].ty)
            });
        if matches_val {
            audit.mark_direct(
                peel_global(id, global_types),
                TypeEscapeFlags::UNLOWERED_REF,
            );
        }
    }
}

/// Whether `callee` is a pure representation-opaque sysroot runtime helper (memory/pointer/alloc/
/// string/byte/NativeVec primitive) that never inspects `.TAG` or struct field names and never
/// exposes Rust values across the JS host boundary.
///
/// Delegates to the canonical single-source registry in
/// [`mires_runtime::rt_helper::is_repr_opaque_sysroot_member`].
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
        .is_some_and(mires_runtime::rt_helper::is_repr_opaque_sysroot_member)
}

/// Classification of representation-opaque `mires.host.*` intrinsics whose JS wrappers store a
/// Rust value, closure environment, or coroutine future opaquely without inspecting its layout.
///
/// Exhaustive over [`HostIntrinsic`] so any newly added intrinsic fails closed (`None`, treated as
/// a JS host boundary) until explicitly classified here.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum OpaqueHostMarker {
    ModuleInit,
    ImportChunk,
    BoxNew,
    BoxBorrow,
    BoxVal,
    BoxUnary,
    CallbackScoped,
    SingleClosure {
        closure_idx: usize,
        expected_args: usize,
        check_drop: bool,
    },
    AsyncDriver {
        is_promise: bool,
    },
}

pub(super) fn classify_opaque_host_intrinsic(intrinsic: HostIntrinsic) -> Option<OpaqueHostMarker> {
    use HostIntrinsic as H;
    match intrinsic {
        H::Init | H::Once => Some(OpaqueHostMarker::ModuleInit),
        H::ImportChunk => Some(OpaqueHostMarker::ImportChunk),
        H::BoxNew => Some(OpaqueHostMarker::BoxNew),
        H::BoxRef | H::BoxMut => Some(OpaqueHostMarker::BoxBorrow),
        H::BoxVal => Some(OpaqueHostMarker::BoxVal),
        H::BoxTake | H::BoxDrop | H::BoxAlive => Some(OpaqueHostMarker::BoxUnary),
        H::CallbackScoped | H::CallbackScopedMut | H::CallbackScopedOnce => {
            Some(OpaqueHostMarker::CallbackScoped)
        }
        H::Callback0
        | H::Callback1
        | H::Callback2
        | H::Callback3
        | H::Callback4
        | H::CallbackOnce
        | H::CallbackDisposable
        | H::Try => Some(OpaqueHostMarker::SingleClosure {
            closure_idx: 0,
            expected_args: 1,
            check_drop: true,
        }),
        H::CallbackMut | H::Task => Some(OpaqueHostMarker::SingleClosure {
            closure_idx: 0,
            expected_args: 1,
            check_drop: false,
        }),
        H::Settled => Some(OpaqueHostMarker::SingleClosure {
            closure_idx: 1,
            expected_args: 2,
            check_drop: false,
        }),
        H::FuturePromise => Some(OpaqueHostMarker::AsyncDriver { is_promise: true }),
        H::Spawn => Some(OpaqueHostMarker::AsyncDriver { is_promise: false }),
        // Non-opaque host intrinsics (including `RawToJs`/`RawFromJs`, which pass raw Rust values
        // directly as `JsValue`, and `Map(_)`, which is handled separately above) fail closed.
        H::Undefined
        | H::Null
        | H::IsUndefined
        | H::IsNull
        | H::Truthy
        | H::StrictEq
        | H::Add
        | H::IsBoolean
        | H::IsNumber
        | H::IsBigInt
        | H::IsString
        | H::IsFunction
        | H::IsObject
        | H::IsError
        | H::IsInteger
        | H::BigIntRange
        | H::Erase
        | H::Read
        | H::BadRead
        | H::Invoke
        | H::Construct
        | H::Throw
        | H::Abort
        | H::Uint8ArrayFromBytes
        | H::Uint8ArrayLength
        | H::Uint8ArrayIntoBytes
        | H::ObjLit
        | H::ArrLit
        | H::SlotGet
        | H::SlotSet
        | H::PropGet
        | H::PropSet
        | H::VecArr
        | H::RawToJs
        | H::RawFromJs
        | H::Map(_) => None,
    }
}

/// Immutable whole-program indexes shared across parallel chunk workers during
/// `specialize_table`.
pub(super) struct ScanSharedCtx<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) offered_set: BTreeSet<&'a str>,
    pub(super) items_by_id: BTreeMap<ItemId, &'a str>,
    pub(super) drop_glue_by_ty: BTreeMap<TypeId, &'a str>,
    pub(super) global_types: &'a BTreeMap<TypeId, TypeDescriptor>,
    pub(super) opts: &'a Opts,
}

impl<'a> ScanSharedCtx<'a> {
    pub(super) fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        offered: &'a [JsName],
        global_types: &'a BTreeMap<TypeId, TypeDescriptor>,
        opts: &'a Opts,
    ) -> Self {
        Self {
            table,
            offered_set: offered.iter().map(JsName::as_str).collect(),
            items_by_id: build_items_by_id(table),
            drop_glue_by_ty: build_drop_glue_by_ty(table, global_types),
            global_types,
            opts,
        }
    }
}

/// Per-chunk scan facts merged deterministically across parallel chunks before global closure
/// propagation and selection.
#[derive(Default)]
pub(super) struct RawScanOutput {
    pub(super) direct_flags: BTreeMap<TypeId, TypeEscapeFlags>,
    pub(super) closure_seeds: BTreeMap<TypeId, TypeEscapeFlags>,
    pub(super) fn_sig_edges: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) cast_pairs: Vec<(TypeId, TypeId)>,
    pub(super) smi: SmiScanState,
}

impl RawScanOutput {
    pub(super) fn merge(&mut self, other: Self) {
        for (ty, flags) in other.direct_flags {
            self.direct_flags.entry(ty).or_default().insert(flags);
        }
        for (ty, flags) in other.closure_seeds {
            self.closure_seeds.entry(ty).or_default().insert(flags);
        }
        for (fn_ty, children) in other.fn_sig_edges {
            self.fn_sig_edges.entry(fn_ty).or_default().extend(children);
        }
        self.cast_pairs.extend(other.cast_pairs);
        self.smi.merge(other.smi);
    }

    fn mark_direct(&mut self, ty: TypeId, flags: TypeEscapeFlags) {
        if !flags.is_empty() {
            self.direct_flags.entry(ty).or_default().insert(flags);
        }
    }

    fn seed_closure(&mut self, ty: TypeId, flags: TypeEscapeFlags) {
        if !flags.is_empty() {
            self.closure_seeds.entry(ty).or_default().insert(flags);
        }
    }
}

struct ChunkSmiSink<'a> {
    direct_flags: &'a mut BTreeMap<TypeId, TypeEscapeFlags>,
    closure_seeds: &'a mut BTreeMap<TypeId, TypeEscapeFlags>,
}

impl SmiEscapeSink for ChunkSmiSink<'_> {
    fn mark_direct_raw_ptr(&mut self, ty: TypeId) {
        self.direct_flags
            .entry(ty)
            .or_default()
            .insert(TypeEscapeFlags::RAW_PTR_TAKEN);
    }

    fn mark_transmuted_closure(
        &mut self,
        ty: TypeId,
        _interns: &Interns,
        _global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ) {
        self.closure_seeds
            .entry(ty)
            .or_default()
            .insert(TypeEscapeFlags::TRANSMUTED);
    }
}

/// Scans one chunk of live items against `ctx` and returns raw per-chunk facts for deterministic
/// merge.
pub(super) fn scan_items_chunk<'a>(
    ctx: &'a ScanSharedCtx<'a>,
    items: &[&'a LinkItem],
) -> RawScanOutput {
    let mut out = RawScanOutput::default();
    let mut smi = SmiScanState::default();
    {
        let mut scanner = EnumBoundaryScanner {
            ctx,
            seen_interns: BTreeSet::new(),
            seen_sig_interns: BTreeSet::new(),
            out: &mut out,
        };
        for &item in items {
            scanner.scan_item(item, &mut smi);
        }
    }
    out.smi = smi;
    out
}

/// Scans every live item's descriptors, signatures, and reachable MIR blocks to record boundary
/// enum exclusions, host-boundary types, newtype exclusions, deep-immutability disqualifications,
/// and `smi_u32_fields` disqualifications.
struct EnumBoundaryScanner<'a, 'b> {
    ctx: &'a ScanSharedCtx<'a>,
    seen_interns: BTreeSet<InternsKey<'a>>,
    seen_sig_interns: BTreeSet<InternsKey<'a>>,
    out: &'b mut RawScanOutput,
}

impl<'a> EnumBoundaryScanner<'a, '_> {
    fn record_sig_edges(&mut self, interns: &'a Interns) {
        if self.seen_sig_interns.insert(InternsKey::of(interns)) {
            collect_interns_fn_sig_edges(interns, &mut self.out.fn_sig_edges);
        }
    }

    fn walk_mutated(&mut self, ty: TypeId, interns: &'a Interns) {
        self.record_sig_edges(interns);
        self.out.seed_closure(ty, TypeEscapeFlags::MUTATED);
    }

    fn mark_place_mutated(
        &mut self,
        place: &Place,
        locals: &[crate::jir::semantic::Local],
        interns: &'a Interns,
    ) {
        if let Some(local_def) = locals.get(place.local.0 as usize) {
            self.walk_mutated(local_def.ty, interns);
        }
        self.walk_mutated(place.ty, interns);
    }

    fn walk_excluded(&mut self, ty: TypeId, interns: &'a Interns) {
        self.record_sig_edges(interns);
        self.out.seed_closure(ty, TypeEscapeFlags::UNLOWERED_REF);
    }

    fn walk_both(&mut self, ty: TypeId, interns: &'a Interns) {
        self.record_sig_edges(interns);
        self.out.seed_closure(ty, TypeEscapeFlags::HOST_BOUNDARY);
    }

    fn seed_signature_closure(
        &mut self,
        body: &Body,
        flags: TypeEscapeFlags,
        interns: &'a Interns,
    ) {
        self.record_sig_edges(interns);
        match body {
            Body::Function(fn_body) => {
                for &arg in &fn_body.signature.arguments {
                    self.out.seed_closure(arg, flags);
                }
                self.out.seed_closure(fn_body.signature.result, flags);
            }
            Body::Static(static_body) => self.out.seed_closure(static_body.ty, flags),
            Body::Vtable(vtable) => self.out.seed_closure(vtable.concrete, flags),
        }
    }

    fn walk_signature_exported(&mut self, body: &Body, interns: &'a Interns) {
        self.seed_signature_closure(
            body,
            TypeEscapeFlags::EXPORTED | TypeEscapeFlags::HOST_BOUNDARY,
            interns,
        );
    }

    fn walk_signature_both(&mut self, body: &Body, interns: &'a Interns) {
        self.seed_signature_closure(body, TypeEscapeFlags::HOST_BOUNDARY, interns);
    }

    fn walk_signature_excluded(&mut self, body: &Body, interns: &'a Interns) {
        self.seed_signature_closure(body, TypeEscapeFlags::UNLOWERED_REF, interns);
    }

    fn scan_item(&mut self, item: &'a LinkItem, smi: &mut SmiScanState) {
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
            self.record_sig_edges(interns);
            for desc in local.iter() {
                let dflags = descriptor_escape_flags(desc, interns);
                if dflags.contains(TypeEscapeFlags::REPR_C) {
                    self.out.mark_direct(
                        desc.id,
                        TypeEscapeFlags::REPR_C | TypeEscapeFlags::NEWTYPE_PINNED,
                    );
                }
                if dflags.contains(TypeEscapeFlags::HOST_BOUNDARY) {
                    self.out
                        .mark_direct(desc.id, TypeEscapeFlags::HOST_BOUNDARY);
                }
                if dflags.contains(TypeEscapeFlags::UNSAFE_CELL) {
                    self.out.mark_direct(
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
                        self.out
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
                self.record_sig_edges(interns);
                self.out
                    .seed_closure(static_body.ty, TypeEscapeFlags::STATIC_INIT);
            }
            Body::Vtable(vtable) => {
                let peeled = peel_global(vtable.concrete, self.ctx.global_types);
                let vt_flags = TypeEscapeFlags::VTABLE_CONCRETE | TypeEscapeFlags::NEWTYPE_PINNED;
                self.out.mark_direct(vtable.concrete, vt_flags);
                self.out.mark_direct(peeled, vt_flags);
            }
            Body::Function(_) => {}
        }

        // 2. Exported / imported / DTS-bearing / async export-out items cross the JS boundary.
        let item_is_offered = self.ctx.offered_set.contains(item.name.as_str());
        if is_js_boundary_item(item) {
            self.walk_signature_exported(body, interns);
        } else if !item_is_offered {
            self.walk_signature_excluded(body, interns);
        }

        // 3. Scan reachable MIR blocks for calls, drops, and constant trees crossing boundaries.
        let reachable_blocks = reachable_mir_blocks(
            body,
            item_is_offered && PassConfig::from_opts(self.ctx.opts).fold_runtime_checks(),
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
        interns: &'a Interns,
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
                        self.record_sig_edges(interns);
                        let mut sink = ChunkSmiSink {
                            direct_flags: &mut self.out.direct_flags,
                            closure_seeds: &mut self.out.closure_seeds,
                        };
                        smi.record_cast(
                            *kind,
                            op,
                            *result,
                            interns,
                            self.ctx.global_types,
                            &mut sink,
                        );
                        let may_bit31 =
                            smi.cast_may_set_bit31(*kind, op.ty, *result, self.ctx.global_types);
                        smi.record_bit31_assign(place, may_bit31, self.ctx.global_types);
                        if matches!(
                            kind,
                            CastKind::PointerCoercion
                                | CastKind::DynUpcast { .. }
                                | CastKind::Transmute
                        ) {
                            self.out.cast_pairs.push((op.ty, *result));
                            let from_p = peel_global(op.ty, self.ctx.global_types);
                            let to_p = peel_global(*result, self.ctx.global_types);
                            if (from_p, to_p) != (op.ty, *result) {
                                self.out.cast_pairs.push((from_p, to_p));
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
                        smi.record_use_assign(place, op, self.ctx.global_types);
                    }
                    Rvalue::Repeat { value: op, .. } | Rvalue::WrapUnsafeBinder(op) => {
                        self.scan_operand_consts(op, local, interns);
                        smi.record_bit31_assign(place, false, self.ctx.global_types);
                    }
                    Rvalue::Unary { op: un, value: op } => {
                        self.scan_operand_consts(op, local, interns);
                        let may_bit31 = matches!(
                            un,
                            crate::jir::semantic::UnaryOp::Not | crate::jir::semantic::UnaryOp::Neg
                        );
                        smi.record_bit31_assign(place, may_bit31, self.ctx.global_types);
                    }
                    Rvalue::Binary {
                        op: bin,
                        left,
                        right,
                    } => {
                        self.scan_operand_consts(left, local, interns);
                        self.scan_operand_consts(right, local, interns);
                        let may_bit31 = matches!(
                            bin,
                            crate::jir::semantic::BinaryOp::Shl
                                | crate::jir::semantic::BinaryOp::ShlUnchecked
                                | crate::jir::semantic::BinaryOp::BitXor
                                | crate::jir::semantic::BinaryOp::BitOr
                                | crate::jir::semantic::BinaryOp::Mul
                                | crate::jir::semantic::BinaryOp::MulUnchecked
                        );
                        smi.record_bit31_assign(place, may_bit31, self.ctx.global_types);
                    }
                    Rvalue::Aggregate {
                        result, operands, ..
                    } => {
                        for op in operands {
                            self.scan_operand_consts(op, local, interns);
                            smi.record_aggregate_operand(*result, op, self.ctx.global_types);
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
                        let mut sink = ChunkSmiSink {
                            direct_flags: &mut self.out.direct_flags,
                            closure_seeds: &mut self.out.closure_seeds,
                        };
                        smi.record_ref_place(ref_place, self.ctx.global_types, &mut sink);
                    }
                    Rvalue::Reborrow {
                        place: ref_place,
                        mutable,
                    } => {
                        if *mutable {
                            self.mark_place_mutated(ref_place, locals, interns);
                        }
                        let mut sink = ChunkSmiSink {
                            direct_flags: &mut self.out.direct_flags,
                            closure_seeds: &mut self.out.closure_seeds,
                        };
                        smi.record_ref_place(ref_place, self.ctx.global_types, &mut sink);
                    }
                    Rvalue::RawPointer {
                        place: ref_place, ..
                    } => {
                        self.mark_place_mutated(ref_place, locals, interns);
                        let mut sink = ChunkSmiSink {
                            direct_flags: &mut self.out.direct_flags,
                            closure_seeds: &mut self.out.closure_seeds,
                        };
                        smi.record_ref_place(ref_place, self.ctx.global_types, &mut sink);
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
        interns: &'a Interns,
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
                    .ctx
                    .items_by_id
                    .get(&target.item)
                    .copied()
                    .or_else(|| interns.str(target.link_name));
                if !target_name.is_some_and(|n| self.ctx.offered_set.contains(n)) {
                    self.walk_excluded(place.ty, interns);
                }
            }
            Terminator::Call(call) => {
                if !call.destination.projection.is_empty() {
                    self.mark_place_mutated(&call.destination, locals, interns);
                }
                self.scan_call(call, item_is_offered, local, interns, smi);
            }
            Terminator::Drop {
                glue: DropGlue::None | DropGlue::Dynamic,
                ..
            }
            | Terminator::Goto(_)
            | Terminator::Return
            | Terminator::Unreachable
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_)
            | Terminator::FalseEdge { .. }
            | Terminator::FalseUnwind { .. } => {}
        }
    }

    fn scan_call(
        &mut self,
        call: &Call,
        item_is_offered: bool,
        local: &TypeTable,
        interns: &'a Interns,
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
                    option_ref_inner_pointee(local, self.ctx.global_types, call.destination.ty)
                }
                MapIntrinsic::Values => {
                    slice_of_ref_pointee(local, self.ctx.global_types, call.destination.ty)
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
                let peeled = peel_global(stored_ty, self.ctx.global_types);
                if self
                    .ctx
                    .global_types
                    .get(&peeled)
                    .is_some_and(|d| d.js.enum_repr().is_some())
                {
                    self.out.mark_direct(peeled, TypeEscapeFlags::UNLOWERED_REF);
                }
            }
            return;
        }

        self.record_sig_edges(interns);
        {
            let mut sink = ChunkSmiSink {
                direct_flags: &mut self.out.direct_flags,
                closure_seeds: &mut self.out.closure_seeds,
            };
            smi.record_call(call, interns, self.ctx.global_types, &mut sink);
        }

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

        let is_internal_foreign = if let Callee::Foreign { symbol, .. } = &call.callee {
            interns.str(*symbol).is_some_and(|sym| {
                self.ctx.table.get(sym).is_some_and(|target| {
                    target.kind == ItemKind::Alloc
                        || (target.kind == ItemKind::Fn
                            && self.ctx.offered_set.contains(sym)
                            && !target.linkage.is_exported()
                            && target.dts.is_none())
                })
            })
        } else {
            false
        };

        let is_host_boundary = matches!(call.semantic, CallSemantic::Host(_))
            || (matches!(call.callee, Callee::Foreign { .. }) && !is_internal_foreign)
            || (matches!(call.callee, Callee::Runtime { .. })
                && !is_representation_opaque_runtime(&call.callee, interns));

        let is_non_offered_direct = if let Callee::Direct(target) = &call.callee {
            let target_name = self
                .ctx
                .items_by_id
                .get(&target.item)
                .copied()
                .or_else(|| interns.str(target.link_name));
            !target_name.is_some_and(|n| {
                self.ctx.offered_set.contains(n)
                    || self
                        .ctx
                        .table
                        .get(n)
                        .is_some_and(|t| t.kind == ItemKind::Alloc)
            })
        } else {
            false
        };

        if is_host_boundary {
            for arg in &call.arguments {
                self.walk_both(arg.ty, interns);
            }
            self.walk_both(call.destination.ty, interns);
            if let Some(host) = host_payload {
                for (_, helper) in host.helpers() {
                    if let Some(&helper_name) = self.ctx.items_by_id.get(&helper.item) {
                        if let Some(helper_item) = self.ctx.table.get(helper_name) {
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
        let closure_peeled = peel_global(ty, self.ctx.global_types);
        let closure_desc = self.ctx.global_types.get(&closure_peeled)?;
        let TypeKind::Closure { def, .. } = closure_desc.kind else {
            return None;
        };
        let closure_item_id = ItemId {
            definition: def,
            instantiation: closure_peeled.0,
        };
        let &closure_name = self.ctx.items_by_id.get(&closure_item_id)?;
        if !self.ctx.offered_set.contains(closure_name) {
            return None;
        }
        let closure_item = self.ctx.table.get(closure_name)?;
        let (Some(c_body), Some(c_interns)) = (
            closure_item.jir.body().and_then(Body::as_fn),
            closure_item.jir.interns(),
        ) else {
            return None;
        };
        if check_drop && closure_desc.layout.needs_drop() {
            let &glue_name = self
                .ctx
                .drop_glue_by_ty
                .get(&closure_peeled)
                .or_else(|| self.ctx.drop_glue_by_ty.get(&ty))?;
            if !self.ctx.offered_set.contains(glue_name) {
                return None;
            }
        }
        Some((c_body, c_interns))
    }

    fn is_offered_module_init_callee(&self, ty: TypeId, interns: &Interns) -> bool {
        let peeled = peel_global(ty, self.ctx.global_types);
        let Some(desc) = lookup_desc(peeled, &interns.types, self.ctx.global_types) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Closure { upvars, .. } => {
                upvars
                    .iter()
                    .all(|&u| is_zst_global(u, self.ctx.global_types))
                    && self.resolve_offered_closure(ty, false).is_some()
            }
            TypeKind::FnDef { def, instance, .. } => {
                let item_id = instance.map(|direct| direct.item).unwrap_or(ItemId {
                    definition: *def,
                    instantiation: peeled.0,
                });
                let target_name = self.ctx.items_by_id.get(&item_id).copied().or_else(|| {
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
                target_name.is_some_and(|name| self.ctx.offered_set.contains(name))
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => false,
        }
    }

    fn is_offered_box_borrow_callee(&self, ty: TypeId, interns: &Interns) -> bool {
        let peeled = peel_global(ty, self.ctx.global_types);
        let Some(desc) = lookup_desc(peeled, &interns.types, self.ctx.global_types) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Closure { .. } => self.resolve_offered_closure(ty, false).is_some(),
            TypeKind::FnDef { def, instance, .. } => {
                let item_id = instance.map(|direct| direct.item).unwrap_or(ItemId {
                    definition: *def,
                    instantiation: peeled.0,
                });
                let target_name = self.ctx.items_by_id.get(&item_id).copied().or_else(|| {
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
                target_name.is_some_and(|name| self.ctx.offered_set.contains(name))
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => false,
        }
    }

    fn check_host_box_new(&self, val_ty: TypeId, interns: &Interns) -> bool {
        let val_peeled = peel_global(val_ty, self.ctx.global_types);
        let Some(val_desc) = lookup_desc(val_ty, &interns.types, self.ctx.global_types)
            .or_else(|| self.ctx.global_types.get(&val_peeled))
        else {
            return false;
        };
        let peeled_needs_drop = self
            .ctx
            .global_types
            .get(&val_peeled)
            .is_some_and(|d| d.layout.needs_drop());
        if val_desc.layout.needs_drop() || peeled_needs_drop {
            let Some(&glue_name) = self
                .ctx
                .drop_glue_by_ty
                .get(&val_ty)
                .or_else(|| self.ctx.drop_glue_by_ty.get(&val_peeled))
            else {
                return false;
            };
            if !self.ctx.offered_set.contains(glue_name) {
                return false;
            }
        }
        true
    }

    fn check_host_box_val(&self, call: &Call, interns: &Interns) -> bool {
        if let Callee::Direct(target) = &call.callee {
            let target_name = self
                .ctx
                .items_by_id
                .get(&target.item)
                .copied()
                .or_else(|| interns.str(target.link_name));
            if target_name.is_some_and(|name| {
                self.ctx.table.contains_key(name) && !self.ctx.offered_set.contains(name)
            }) {
                return false;
            }
        }
        true
    }

    fn handle_scoped_two_closure_marker(&mut self, call: &Call) -> bool {
        let Some((f_body, f_interns)) = self.resolve_offered_closure(call.arguments[0].ty, false)
        else {
            return false;
        };
        let Some((s_body, s_interns)) = self.resolve_offered_closure(call.arguments[1].ty, false)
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
        true
    }

    fn handle_single_closure_marker(
        &mut self,
        call: &Call,
        closure_idx: usize,
        check_drop: bool,
        interns: &'a Interns,
    ) -> bool {
        let Some((c_body, c_interns)) =
            self.resolve_offered_closure(call.arguments[closure_idx].ty, check_drop)
        else {
            return false;
        };
        for (i, arg) in call.arguments.iter().enumerate() {
            if i != closure_idx {
                self.walk_both(arg.ty, interns);
            }
        }
        self.walk_both(call.destination.ty, interns);
        for &inp in c_body.signature.arguments.iter().skip(1) {
            self.walk_both(inp, c_interns);
        }
        self.walk_both(c_body.signature.result, c_interns);
        true
    }

    fn handle_async_driver_marker(
        &mut self,
        is_promise: bool,
        call: &Call,
        interns: &'a Interns,
    ) -> bool {
        if call.arguments.len() != 1 {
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
            .ctx
            .items_by_id
            .get(&helper_ref.item)
            .copied()
            .or_else(|| interns.str(helper_ref.link_name))
        else {
            return false;
        };
        if !self.ctx.offered_set.contains(helper_name) {
            return false;
        }
        let Some(helper_item) = self.ctx.table.get(helper_name) else {
            return false;
        };
        let (Some(h_body), Some(h_interns)) = (
            helper_item.jir.body().and_then(Body::as_fn),
            helper_item.jir.interns(),
        ) else {
            return false;
        };
        let future_peeled = peel_global(call.arguments[0].ty, self.ctx.global_types);
        let Some(future_desc) = self.ctx.global_types.get(&future_peeled) else {
            return false;
        };
        if future_desc.layout.needs_drop() {
            let Some(&glue_name) = self.ctx.drop_glue_by_ty.get(&future_peeled) else {
                return false;
            };
            if !self.ctx.offered_set.contains(glue_name) {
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

    /// Handles closure-taking, `HostBox<T>`, module-init, and async-driver `mires.host.*` markers
    /// whose JS host wrappers store a Rust value, closure environment, or coroutine future opaquely
    /// without inspecting its layout.
    fn handle_opaque_host_marker(
        &mut self,
        intrinsic: HostIntrinsic,
        call: &Call,
        interns: &'a Interns,
    ) -> bool {
        let Some(marker) = classify_opaque_host_intrinsic(intrinsic) else {
            return false;
        };
        match marker {
            OpaqueHostMarker::ModuleInit => {
                call.arguments.len() == 1
                    && self.is_offered_module_init_callee(call.arguments[0].ty, interns)
            }
            OpaqueHostMarker::ImportChunk => {
                if call.arguments.len() != 1 {
                    return false;
                }
                self.walk_both(call.arguments[0].ty, interns);
                self.walk_both(call.destination.ty, interns);
                true
            }
            OpaqueHostMarker::BoxNew => {
                matches!(call.arguments.len(), 1 | 2)
                    && self.check_host_box_new(call.arguments[0].ty, interns)
            }
            OpaqueHostMarker::BoxBorrow => {
                call.arguments.len() == 2
                    && self.is_offered_box_borrow_callee(call.arguments[1].ty, interns)
            }
            OpaqueHostMarker::BoxVal => {
                call.arguments.len() == 1 && self.check_host_box_val(call, interns)
            }
            OpaqueHostMarker::BoxUnary => call.arguments.len() == 1,
            OpaqueHostMarker::CallbackScoped => {
                call.arguments.len() == 2 && self.handle_scoped_two_closure_marker(call)
            }
            OpaqueHostMarker::SingleClosure {
                closure_idx,
                expected_args,
                check_drop,
            } => {
                call.arguments.len() == expected_args
                    && self.handle_single_closure_marker(call, closure_idx, check_drop, interns)
            }
            OpaqueHostMarker::AsyncDriver { is_promise } => {
                self.handle_async_driver_marker(is_promise, call, interns)
            }
        }
    }

    fn is_offered_internal_static(&self, target: &StaticRef, interns: &Interns) -> bool {
        let Some(name_str) = interns.str(target.link_name) else {
            return false;
        };
        self.ctx.offered_set.contains(name_str)
            && self
                .ctx
                .table
                .get(name_str)
                .is_some_and(|item| !item.linkage.is_exported() && item.dts.is_none())
    }

    fn scan_operand_consts(&mut self, op: &Operand, local: &TypeTable, interns: &'a Interns) {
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
                    .is_some_and(|s| self.ctx.offered_set.contains(s));
                if !offered {
                    self.walk_excluded(op.ty, interns);
                }
            }
            Constant::Memory(tree) => {
                self.scan_const_tree(tree, op.ty, local, interns, 0);
            }
            Constant::Pointer {
                target: GlobalReference::Type(_),
                ..
            }
            | Constant::ZeroSized
            | Constant::Scalar { .. }
            | Constant::String(_) => {}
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
        let Some(static_item) = self.ctx.table.get(static_name) else {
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
            let peeled = peel_global(cur, self.ctx.global_types);
            match step {
                StaticStep::Field(field_name) => {
                    self.out.mark_direct(cur, TypeEscapeFlags::NEWTYPE_PINNED);
                    self.out
                        .mark_direct(peeled, TypeEscapeFlags::NEWTYPE_PINNED);
                    let wanted = interns.str(*field_name);
                    let next =
                        lookup_desc(peeled, &s_interns.types, self.ctx.global_types).and_then(
                            |desc| {
                                let fields = match &desc.kind {
                                    TypeKind::Adt {
                                        kind:
                                            AdtKind::Struct { fields, .. }
                                            | AdtKind::Union { fields, .. },
                                        ..
                                    } => fields.as_slice(),
                                    TypeKind::Adt {
                                        kind: AdtKind::Enum { variants, .. },
                                        ..
                                    } => variants.first()?.fields.as_slice(),
                                    TypeKind::Adt {
                                        kind: AdtKind::Opaque,
                                        ..
                                    }
                                    | TypeKind::Bool
                                    | TypeKind::Char
                                    | TypeKind::Integer { .. }
                                    | TypeKind::Float(_)
                                    | TypeKind::Str
                                    | TypeKind::Never
                                    | TypeKind::Tuple(_)
                                    | TypeKind::Array { .. }
                                    | TypeKind::Slice(_)
                                    | TypeKind::Reference { .. }
                                    | TypeKind::RawPointer { .. }
                                    | TypeKind::Pattern(_)
                                    | TypeKind::Opaque
                                    | TypeKind::FnDef { .. }
                                    | TypeKind::FnPtr { .. }
                                    | TypeKind::Dynamic { .. }
                                    | TypeKind::Closure { .. }
                                    | TypeKind::Coroutine(_)
                                    | TypeKind::CoroutineClosure { .. }
                                    | TypeKind::Foreign(_) => return None,
                                };
                                fields.iter().find_map(|f| {
                                    let fname = match f.key {
                                        FieldKey::Name(id) => s_interns.str(id).map(str::to_owned),
                                        FieldKey::Index(i) => Some(format!("_{i}")),
                                        FieldKey::Transparent => None,
                                    };
                                    (fname.as_deref() == wanted).then_some(f.ty)
                                })
                            },
                        );
                    let Some(next_ty) = next else {
                        self.record_sig_edges(s_interns);
                        self.out
                            .seed_closure(s_body.ty, TypeEscapeFlags::NEWTYPE_PINNED);
                        return;
                    };
                    cur = next_ty;
                }
                StaticStep::Index(idx) => {
                    let next = lookup_desc(peeled, &s_interns.types, self.ctx.global_types)
                        .and_then(|desc| match &desc.kind {
                            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                                Some(*element)
                            }
                            TypeKind::Tuple(elems) => elems.get(*idx as usize).copied(),
                            TypeKind::Bool
                            | TypeKind::Char
                            | TypeKind::Integer { .. }
                            | TypeKind::Float(_)
                            | TypeKind::Str
                            | TypeKind::Never
                            | TypeKind::Reference { .. }
                            | TypeKind::RawPointer { .. }
                            | TypeKind::Adt { .. }
                            | TypeKind::Pattern(_)
                            | TypeKind::Opaque
                            | TypeKind::FnDef { .. }
                            | TypeKind::FnPtr { .. }
                            | TypeKind::Dynamic { .. }
                            | TypeKind::Closure { .. }
                            | TypeKind::Coroutine(_)
                            | TypeKind::CoroutineClosure { .. }
                            | TypeKind::Foreign(_) => None,
                        });
                    let Some(next_ty) = next else {
                        self.record_sig_edges(s_interns);
                        self.out
                            .seed_closure(s_body.ty, TypeEscapeFlags::NEWTYPE_PINNED);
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
        interns: &'a Interns,
        depth: u32,
    ) {
        if depth > 64 {
            let peeled = peel_global(ty, self.ctx.global_types);
            self.out.mark_direct(ty, TypeEscapeFlags::NEWTYPE_PINNED);
            self.out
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
                    .is_some_and(|s| self.ctx.offered_set.contains(s));
                if !offered {
                    self.walk_excluded(ty, interns);
                }
            }
            ConstTree::Reference(inner) => {
                let peeled = peel_global(ty, self.ctx.global_types);
                if let Some(desc) = lookup_desc(peeled, local, self.ctx.global_types) {
                    if let TypeKind::Reference { pointee, .. }
                    | TypeKind::RawPointer { pointee, .. } = desc.kind
                    {
                        self.scan_const_tree(inner, pointee, local, interns, depth + 1);
                    }
                }
            }
            ConstTree::Slice(elems) => {
                let peeled = peel_global(ty, self.ctx.global_types);
                if let Some(desc) = lookup_desc(peeled, local, self.ctx.global_types) {
                    let elem_ty = match desc.kind {
                        TypeKind::Slice(e) | TypeKind::Array { element: e, .. } => Some(e),
                        TypeKind::Reference { pointee, .. }
                        | TypeKind::RawPointer { pointee, .. } => match lookup_desc(
                            peel_global(pointee, self.ctx.global_types),
                            local,
                            self.ctx.global_types,
                        )
                        .map(|d| &d.kind)
                        {
                            Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => {
                                Some(*e)
                            }
                            _ => Some(pointee),
                        },
                        TypeKind::Bool
                        | TypeKind::Char
                        | TypeKind::Integer { .. }
                        | TypeKind::Float(_)
                        | TypeKind::Str
                        | TypeKind::Never
                        | TypeKind::Tuple(_)
                        | TypeKind::Adt { .. }
                        | TypeKind::Pattern(_)
                        | TypeKind::Opaque
                        | TypeKind::FnDef { .. }
                        | TypeKind::FnPtr { .. }
                        | TypeKind::Dynamic { .. }
                        | TypeKind::Closure { .. }
                        | TypeKind::Coroutine(_)
                        | TypeKind::CoroutineClosure { .. }
                        | TypeKind::Foreign(_) => None,
                    };
                    if let Some(e) = elem_ty {
                        for elem in elems {
                            self.scan_const_tree(elem, e, local, interns, depth + 1);
                        }
                    }
                }
            }
            ConstTree::Aggregate(fields) => {
                self.scan_const_aggregate(fields, ty, local, interns, depth);
            }
            ConstTree::ConstSlot { elements, .. } => {
                let peeled = peel_global(ty, self.ctx.global_types);
                if let Some(desc) = lookup_desc(peeled, local, self.ctx.global_types) {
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
                let peeled = peel_global(ty, self.ctx.global_types);
                if let Some(desc) = lookup_desc(peeled, local, self.ctx.global_types) {
                    if let TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    } = &desc.kind
                    {
                        if let Some(v) = variants.get(*variant) {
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
                let peeled = peel_global(*concrete, self.ctx.global_types);
                self.out
                    .mark_direct(*concrete, TypeEscapeFlags::VTABLE_CONCRETE);
                self.out
                    .mark_direct(peeled, TypeEscapeFlags::VTABLE_CONCRETE);
                if let ConstTree::Reference(inner) = data.as_ref() {
                    self.scan_const_tree(inner, *concrete, local, interns, depth + 1);
                } else {
                    self.scan_const_tree(data, *concrete, local, interns, depth + 1);
                }
                if let Some(vt_name) = interns.str(*vtable) {
                    if let Some(vt_item) = self.ctx.table.get(vt_name) {
                        for r in &vt_item.refs {
                            if let Some(ref_item) = self.ctx.table.get(r) {
                                if ref_item.kind == ItemKind::Fn
                                    && !self.ctx.offered_set.contains(r.as_str())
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

    fn scan_const_aggregate(
        &mut self,
        fields: &[ConstTree],
        ty: TypeId,
        local: &TypeTable,
        interns: &'a Interns,
        depth: u32,
    ) {
        let peeled = peel_global(ty, self.ctx.global_types);
        let Some(desc) = lookup_desc(peeled, local, self.ctx.global_types) else {
            self.out.mark_direct(ty, TypeEscapeFlags::NEWTYPE_PINNED);
            self.out
                .mark_direct(peeled, TypeEscapeFlags::NEWTYPE_PINNED);
            return;
        };
        let valid_erased_newtype = matches!(
            &desc.kind,
            TypeKind::Adt {
                kind: AdtKind::Struct {
                    fields: sfields, ..
                },
                ..
            } if fields.len() == sfields.len()
                && single_non_zst_field(sfields, self.ctx.global_types).is_some()
        );
        if !valid_erased_newtype {
            self.out.mark_direct(ty, TypeEscapeFlags::NEWTYPE_PINNED);
            self.out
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
                kind: AdtKind::Struct { fields: af, .. } | AdtKind::Union { fields: af, .. },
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
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for (f, &u_ty) in fields.iter().zip(upvars) {
                    self.scan_const_tree(f, u_ty, local, interns, depth + 1);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Opaque,
                ..
            }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::Foreign(_) => {}
        }
    }
}

pub(super) fn option_ref_inner_pointee(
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
    let some_field = variants.iter().find(|v| v.fields.len() == 1)?.fields
        [mires_object::jir::types::FieldIdx(0)]
    .ty;
    let ref_desc = lookup_desc(peel_global(some_field, global), local, global)?;
    let TypeKind::Reference { pointee, .. } = ref_desc.kind else {
        return None;
    };
    Some(pointee)
}

pub(super) fn slice_of_ref_pointee(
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
    let TypeKind::Reference { pointee, .. } = elem_desc.kind else {
        return None;
    };
    Some(pointee)
}

pub(super) fn reachable_mir_blocks(body: &Body, fold_runtime_checks: bool) -> BTreeSet<BlockId> {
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
                                    OperandKind::Copy(_)
                                    | OperandKind::Move(_)
                                    | OperandKind::Constant(
                                        Constant::ZeroSized
                                        | Constant::String(_)
                                        | Constant::Pointer { .. }
                                        | Constant::Memory(_),
                                    ) => {
                                        const_locals.remove(&destination.local);
                                    }
                                },
                                Rvalue::Reference { place, .. }
                                | Rvalue::RawPointer { place, .. }
                                | Rvalue::Reborrow { place, .. } => {
                                    const_locals.remove(&destination.local);
                                    const_locals.remove(&place.local);
                                }
                                Rvalue::Repeat { .. }
                                | Rvalue::Cast { .. }
                                | Rvalue::Binary { .. }
                                | Rvalue::Unary { .. }
                                | Rvalue::Discriminant(_)
                                | Rvalue::Aggregate { .. }
                                | Rvalue::CopyForDeref(_)
                                | Rvalue::WrapUnsafeBinder(_) => {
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
                    StatementKind::SetDiscriminant { .. }
                    | StatementKind::StorageLive(_)
                    | StatementKind::StorageDead(_)
                    | StatementKind::Assume(_)
                    | StatementKind::Nop => {}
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
                        OperandKind::Copy(p) | OperandKind::Move(p) => {
                            if p.projection.is_empty() {
                                const_locals.get(&p.local).copied()
                            } else {
                                None
                            }
                        }
                        OperandKind::Constant(
                            Constant::ZeroSized
                            | Constant::String(_)
                            | Constant::Pointer { .. }
                            | Constant::Memory(_),
                        ) => None,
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
                        OperandKind::Copy(p) | OperandKind::Move(p) => {
                            p.projection.is_empty()
                                && const_locals
                                    .get(&p.local)
                                    .is_some_and(|&bits| (bits != 0) == *expected)
                        }
                        OperandKind::Constant(_) => false,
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
