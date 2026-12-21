//! Tier-A allocator isolation and inter-procedural pointer-provenance verification.
//!
//! Proves whether non-`Rc`/`Arc` raw allocations (`__rust_alloc` / `__rust_dealloc` /
//! `__rust_realloc`) and byte-to-non-scalar pointer retypes (`unscale` / `unscale_uninit` /
//! `unscale_1_ind` / `retype`) are strictly isolated from Tier-A typed-heap buffers.

#![deny(clippy::wildcard_enum_match_arm)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{CellId, Func, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, DefinitionId, DropGlue, StandardOperation,
};
use mires_object::jir::types::{AdtKind, FloatWidth, IntWidth, TypeId, TypeKind, TypeTable};

use crate::analysis::byte_views::{reachable_blocks, ByteViewPlan};
use crate::analysis::dataflow::SsaFlowGraph;
use crate::analysis::graph::Lattice;
use crate::analysis::intrinsic::{IntrinsicId, MemEffect};
use crate::analysis::reach::InterceptedOpPolicy;
use crate::analysis::std_index::{visit_const_fn_names, StdCrateIndex};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::opts::Opts;
use crate::plan::pod_flat::PodFlatPlan;

use crate::opt::cfg::Cfg;

use super::boxes::target_is_dynamic;
use super::{is_raw_alloc_shim_name, item_std_op, peel_ptr_pointee, ReachOutcome};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum AdtTarget {
    Struct(DefinitionId),
    Enum(TypeId),
    Union(TypeId),
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum AdtFieldBase {
    Struct(DefinitionId, u32),
    Enum(TypeId, u32, u32),
    Union(TypeId, u32),
}

impl AdtFieldBase {
    const fn target(self) -> AdtTarget {
        match self {
            Self::Struct(def, _) => AdtTarget::Struct(def),
            Self::Enum(ty, _, _) => AdtTarget::Enum(ty),
            Self::Union(ty, _) => AdtTarget::Union(ty),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct AdtField {
    base: AdtFieldBase,
    /// Optional tuple element index when `base` has `TypeKind::Tuple` (e.g. a union's heap
    /// variant holding `(NonNull<T>, usize)` where element `0` is the heap pointer and element
    /// `1` is the mutable length).
    tuple_elem: Option<u32>,
}

impl AdtField {
    const fn plain(base: AdtFieldBase) -> Self {
        Self {
            base,
            tuple_elem: None,
        }
    }

    const fn with_tuple_elem(base: AdtFieldBase, elem: u32) -> Self {
        Self {
            base,
            tuple_elem: Some(elem),
        }
    }

    const fn target(self) -> AdtTarget {
        self.base.target()
    }
}

const MAX_TRACKED_FIELDS: usize = 8;

/// Finite set of tracked pointer provenance sources (`KnownProv::default()` is canonical bottom).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct KnownProv {
    raw_alloc: bool,
    const_or_dangling: bool,
    /// `true` when a provenance-free thin raw pointer was transmuted directly from a fieldless
    /// integer-repr enum (e.g. `core::ptr::Alignment::dangling()`). Safe at raw-alloc / isolated
    /// field sinks, while `is_pure_const()` remains `false` so re-exposing it still fails closed.
    no_prov_dangling: bool,
    /// `true` when a `Top` pointer passed through a wide-to-byte `scale` cast (safe for byte
    /// retypes, fails closed at `dealloc`/`realloc`).
    scaled_top: bool,
    fields: BTreeSet<AdtField>,
    /// ADT fields whose pointers passed through `scale`: required only at `dealloc`/`realloc`
    /// sinks (byte retypes reverse `$s` without consulting `_blocks`).
    scaled_fields: BTreeSet<AdtField>,
    params: u64,
    /// Parameter bits that passed through `scale`: required only at `dealloc`/`realloc` sinks.
    scaled_params: u64,
}

impl KnownProv {
    #[inline]
    fn is_empty(&self) -> bool {
        !self.raw_alloc
            && !self.const_or_dangling
            && !self.no_prov_dangling
            && !self.scaled_top
            && self.fields.is_empty()
            && self.scaled_fields.is_empty()
            && self.params == 0
            && self.scaled_params == 0
    }
}

/// Canonical abstract pointer provenance for verifying Tier-A isolation of raw allocations and
/// byte-to-non-scalar retype casts (`unscale` / `unscale_uninit` / `unscale_1_ind` / `retype`).
///
/// Bottom is uniquely represented by `PtrProv::Finite(KnownProv::default())`, making an empty
/// `Known` duplicating a separate `Bot` variant unrepresentable.
#[derive(Clone, Debug, PartialEq, Eq)]
enum PtrProv {
    Finite(KnownProv),
    Top,
}

impl PtrProv {
    fn raw_alloc() -> Self {
        Self::Finite(KnownProv {
            raw_alloc: true,
            ..KnownProv::default()
        })
    }

    fn const_or_dangling() -> Self {
        Self::Finite(KnownProv {
            const_or_dangling: true,
            ..KnownProv::default()
        })
    }

    fn no_prov_dangling() -> Self {
        Self::Finite(KnownProv {
            no_prov_dangling: true,
            ..KnownProv::default()
        })
    }

    fn scaled_from(inner: &Self) -> Self {
        match inner {
            Self::Top => Self::Finite(KnownProv {
                scaled_top: true,
                ..KnownProv::default()
            }),
            Self::Finite(known) => {
                let mut scaled_fields = known.scaled_fields.clone();
                scaled_fields.extend(known.fields.iter().copied());
                Self::Finite(KnownProv {
                    raw_alloc: known.raw_alloc,
                    const_or_dangling: known.const_or_dangling,
                    no_prov_dangling: known.no_prov_dangling,
                    scaled_top: known.scaled_top,
                    fields: BTreeSet::new(),
                    scaled_fields,
                    params: 0,
                    scaled_params: known.params | known.scaled_params,
                })
            }
        }
    }

    fn field(af: AdtField) -> Self {
        let mut fields = BTreeSet::new();
        fields.insert(af);
        Self::Finite(KnownProv {
            fields,
            ..KnownProv::default()
        })
    }

    fn param(idx: usize) -> Self {
        if idx < 64 {
            Self::Finite(KnownProv {
                params: 1u64 << idx,
                ..KnownProv::default()
            })
        } else {
            Self::Top
        }
    }

    fn is_non_empty_finite(&self) -> bool {
        matches!(self, Self::Finite(known) if !known.is_empty())
    }

    fn is_pure_const(&self) -> bool {
        matches!(
            self,
            Self::Finite(KnownProv {
                raw_alloc: false,
                const_or_dangling: true,
                no_prov_dangling: false,
                scaled_top: false,
                fields,
                scaled_fields,
                params: 0,
                scaled_params: 0,
            }) if fields.is_empty() && scaled_fields.is_empty()
        )
    }

    fn substitute_params(&self, args: &[ValueId], caller_prov: &[PtrProv]) -> Self {
        match self {
            Self::Top => Self::Top,
            Self::Finite(known) => {
                let mut out = Self::Finite(KnownProv {
                    raw_alloc: known.raw_alloc,
                    const_or_dangling: known.const_or_dangling,
                    no_prov_dangling: known.no_prov_dangling,
                    scaled_top: known.scaled_top,
                    fields: known.fields.clone(),
                    scaled_fields: known.scaled_fields.clone(),
                    params: 0,
                    scaled_params: 0,
                });
                let mut mask = known.params;
                while mask != 0 {
                    let idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    if let Some(&arg) = args.get(idx) {
                        out.join(&caller_prov[arg.0 as usize]);
                    } else {
                        out.join(&Self::Top);
                    }
                }
                let mut smask = known.scaled_params;
                while smask != 0 {
                    let idx = smask.trailing_zeros() as usize;
                    smask &= smask - 1;
                    if let Some(&arg) = args.get(idx) {
                        out.join(&Self::scaled_from(&caller_prov[arg.0 as usize]));
                    } else {
                        out.join(&Self::scaled_from(&Self::Top));
                    }
                }
                out
            }
        }
    }
}

impl Lattice for PtrProv {
    fn bottom() -> Self {
        Self::Finite(KnownProv::default())
    }

    fn join(&mut self, other: &Self) -> bool {
        match (&mut *self, other) {
            (Self::Top, Self::Finite(_) | Self::Top) => false,
            (Self::Finite(_), Self::Top) => {
                *self = Self::Top;
                true
            }
            (Self::Finite(dst), Self::Finite(src)) => {
                if src.is_empty() {
                    return false;
                }
                let mut changed = false;
                if src.raw_alloc && !dst.raw_alloc {
                    dst.raw_alloc = true;
                    changed = true;
                }
                if src.const_or_dangling && !dst.const_or_dangling {
                    dst.const_or_dangling = true;
                    changed = true;
                }
                if src.no_prov_dangling && !dst.no_prov_dangling {
                    dst.no_prov_dangling = true;
                    changed = true;
                }
                if src.scaled_top && !dst.scaled_top {
                    dst.scaled_top = true;
                    changed = true;
                }
                if (dst.params | src.params) != dst.params {
                    dst.params |= src.params;
                    changed = true;
                }
                if (dst.scaled_params | src.scaled_params) != dst.scaled_params {
                    dst.scaled_params |= src.scaled_params;
                    changed = true;
                }
                for af in &src.fields {
                    if dst.fields.insert(*af) {
                        changed = true;
                    }
                }
                for af in &src.scaled_fields {
                    if dst.scaled_fields.insert(*af) {
                        changed = true;
                    }
                }
                if dst.fields.len() + dst.scaled_fields.len() > MAX_TRACKED_FIELDS {
                    *self = Self::Top;
                    return true;
                }
                changed
            }
        }
    }
}

pub(super) struct TierAIsolation {
    pub(super) non_rc_raw_alloc_reachable: bool,
    pub(super) byte_buf_retyped_on_tier_a: bool,
    pub(super) isolated_raw_alloc_needs_byte_slice_ref: bool,
    pub(super) vec_from_raw_disqualified_types: BTreeSet<TypeId>,
    pub(super) all_vecs_from_raw_disqualified: bool,
    pub(super) debug_reason: Option<String>,
}

#[derive(Default)]
pub(super) struct ConversionHookFlags {
    pub(super) native_vec_from_raw_parts: bool,
    pub(super) native_str_into_bytes: bool,
    pub(super) native_str_from_vec: bool,
    pub(super) native_str_capacity: bool,
    pub(super) rc_retype: bool,
    pub(super) rc_retyped_types: BTreeSet<TypeId>,
}

pub(crate) fn leaf_unsized_tail_ty(table: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    let mut last = None;
    for _ in 0..8 {
        let Some(tail) = table.unsized_tail(ty) else {
            break;
        };
        last = Some(tail.ty);
        ty = tail.ty;
    }
    last
}

/// Collects peeled pointee and unsized-tail `TypeId`s (`RcInner<[T]>`, `[T]`, `str`) targeted by
/// pointer casts or fat-pointer constructions that lower to `__rt.retype_rc` (such as
/// `Rc::from_raw` / `Arc::from_raw` / `Rc::<CStr>::from` / `Rc::allocate_for_ptr_in`).
pub(super) fn collect_func_rc_retyped_types(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    out_types: &mut BTreeSet<TypeId>,
) -> bool {
    let mut found = false;
    for b_id in reachable_blocks(func, table) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Cast { kind, from, to, .. } => {
                    if !matches!(kind, CastKind::PtrToPtr | CastKind::Transmute) {
                        continue;
                    }
                    let Some(to_pt) = value::pointee_of(table, *to) else {
                        continue;
                    };
                    let Some(to_leaf) = leaf_unsized_tail_ty(table, to_pt) else {
                        continue;
                    };
                    if !matches!(
                        value::kind(table, to_leaf),
                        Some(TypeKind::Slice(_) | TypeKind::Str)
                    ) {
                        continue;
                    }
                    let from_has_tail = value::pointee_of(table, *from)
                        .and_then(|fp| leaf_unsized_tail_ty(table, fp))
                        .is_some();
                    if !from_has_tail {
                        out_types.insert(table.peeled(to_pt));
                        out_types.insert(table.peeled(to_leaf));
                        found = true;
                    }
                }
                OpKind::Aggregate { ty, .. } => {
                    if let Some(pt) = value::pointee_of(table, *ty) {
                        if let Some(tail) = table.unsized_tail(pt) {
                            if matches!(
                                value::kind(table, tail.ty),
                                Some(TypeKind::Slice(_) | TypeKind::Str)
                            ) {
                                out_types.insert(table.peeled(pt));
                                out_types.insert(table.peeled(tail.ty));
                                found = true;
                            }
                        }
                    }
                }
                OpKind::Intrinsic { name, .. } => {
                    if interns.str(*name) == Some("aggregate_raw_ptr") {
                        if let Some(res_ty) =
                            op.result.and_then(|r| func.values.get(r)).map(|d| d.ty)
                        {
                            if let Some(pt) = value::pointee_of(table, res_ty) {
                                if let Some(tail) = table.unsized_tail(pt) {
                                    if matches!(
                                        value::kind(table, tail.ty),
                                        Some(TypeKind::Slice(_) | TypeKind::Str)
                                    ) {
                                        out_types.insert(table.peeled(pt));
                                        out_types.insert(table.peeled(tail.ty));
                                        found = true;
                                    }
                                }
                            }
                        }
                    }
                }
                // No other op lowers to `__rt.retype_rc` on an unsized-tail pointer.
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Call { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    found
}

pub(super) fn scan_func_for_conversion_hooks_and_addr_taken(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    hooks: &mut ConversionHookFlags,
    addr_taken: &mut BTreeSet<JsName>,
) {
    for b_id in reachable_blocks(func, &interns.types) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            if let OpKind::Call {
                callee, semantic, ..
            } = &op.kind
            {
                let std_op = if let CallSemantic::Standard(std_op) = semantic {
                    Some(*std_op)
                } else if let RCallee::Direct { link_name, .. } = callee {
                    item_std_op(interns.str(*link_name).and_then(|s| table.get(s)))
                } else {
                    None
                };
                if let Some(sop) = std_op {
                    if sop == StandardOperation::NativeVecFromRawParts {
                        hooks.native_vec_from_raw_parts = true;
                    } else if sop == StandardOperation::NativeStrIntoBytes {
                        hooks.native_str_into_bytes = true;
                    } else if sop == StandardOperation::NativeStrFromVec {
                        hooks.native_str_from_vec = true;
                    } else if sop == StandardOperation::NativeStrCapacity {
                        hooks.native_str_capacity = true;
                    }
                }
            } else if let OpKind::Const(tree) = &op.kind {
                visit_const_fn_names(tree, interns, &mut |s| {
                    if let Some((key, _)) = table.get_key_value(s) {
                        addr_taken.insert(key.clone());
                    }
                });
            }
        }
    }
    if collect_func_rc_retyped_types(func, &interns.types, interns, &mut hooks.rc_retyped_types) {
        hooks.rc_retype = true;
    }
}

fn is_raw_alloc_producer_shim(name: &str) -> bool {
    (name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler"))
        || name.contains("__rust_realloc")
}

fn is_raw_dealloc_shim(name: &str) -> bool {
    name.contains("__rust_dealloc")
}

fn is_raw_dealloc_or_realloc_shim(name: &str) -> bool {
    is_raw_dealloc_shim(name) || name.contains("__rust_realloc")
}

/// Mirrors `lower/js/ptr.rs::scalar_view_kind`: types where `*const/mut u8 -> *const/mut To`
/// lowers to `__rt.unscale_scalar`, which works natively on unregistered Tier-A buffers.
fn is_scalar_view_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Integer { width, .. }) if *width != IntWidth::W8
    ) || matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Float(FloatWidth::F32 | FloatWidth::F64) | TypeKind::Char)
    )
}

/// Conservative check whether `ty` consists solely of 1-byte integer fields/elements (so a cast
/// to `*const/mut u8` might lower to `pod_byte_view` without setting `$s` rather than `scale`).
fn ty_is_all_byte_fields(table: &TypeTable, ty: TypeId) -> bool {
    fn go(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
        if depth > 8 {
            return true;
        }
        let peeled = table.peeled(ty);
        if table.is_zst(peeled) {
            return true;
        }
        let Some(kind) = value::kind(table, peeled) else {
            return false;
        };
        match kind {
            TypeKind::Integer { width, .. } => *width == IntWidth::W8,
            TypeKind::Array { element, .. } => go(table, *element, depth + 1),
            TypeKind::Tuple(elems) => elems.iter().all(|e| go(table, *e, depth + 1)),
            TypeKind::Adt { kind, .. } => {
                if let AdtKind::Struct { fields, .. } = kind {
                    fields.iter().all(|f| go(table, f.ty, depth + 1))
                } else {
                    false
                }
            }
            TypeKind::Bool
            | TypeKind::Char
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
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => false,
        }
    }
    go(table, ty, 0)
}

/// Whether a pointer cast `from -> to` emits a Tier-A-incompatible byte-to-non-scalar retype
/// (`__rt.unscale`, `__rt.unscale_uninit`, `__rt.unscale_1_ind`, or `__rt.retype`) that expects
/// either a `_blocks`-registered heap block or a `scale`d pointer (`p.$s !== undefined`).
fn is_tier_a_byte_retype_cast(
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
) -> bool {
    if !matches!(
        kind,
        CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute
    ) {
        return false;
    }
    let (Some(from_pointee), Some(to_pointee)) = (
        value::pointee_of(table, from).or_else(|| {
            (kind == CastKind::Transmute)
                .then(|| peel_ptr_pointee(table, from))
                .flatten()
        }),
        value::pointee_of(table, to).or_else(|| {
            (kind == CastKind::Transmute)
                .then(|| peel_ptr_pointee(table, to))
                .flatten()
        }),
    ) else {
        return false;
    };
    let from_peeled = table.peeled(from_pointee);
    let from_elem = if let Some(TypeKind::Slice(el)) = value::kind(table, from_peeled) {
        table.peeled(*el)
    } else {
        from_peeled
    };
    let from_is_pod_flat = pod_flat.is_some_and(|pf| pf.contains(table, from_elem));
    if !from_is_pod_flat
        && (value::size_of(table, from_elem) != Some(1) || table.is_indirect(from_elem))
    {
        return false;
    }
    let to_peeled = table.peeled(to_pointee);
    if from_elem == to_peeled
        || table.is_zst(to_peeled)
        || value::is_str(table, to_peeled)
        || table.unsized_tail(to_peeled).is_some()
    {
        return false;
    }
    if pod_flat.is_some_and(|pf| pf.contains(table, to_peeled)) {
        // Casting from a 1-byte scalar or `PodFlat` pointer into a `PodFlat` struct/tuple lowers
        // to `window` + optional `byte_sign` (never `unscale`/`unscale_1_ind`/`retype`).
        return false;
    }
    let target_pt = if let Some(TypeKind::Array { element, .. }) = value::kind(table, to_peeled) {
        *element
    } else {
        to_pointee
    };
    let target_peeled = table.peeled(target_pt);
    if from_elem == target_peeled || table.is_zst(target_peeled) {
        return false;
    }
    let Some(target_size) = value::size_of(table, target_peeled) else {
        return false;
    };
    if target_size == 1 {
        if table.is_indirect(target_peeled) {
            // `*mut u8 -> *mut ByteStruct` (`unscale_1_ind`).
            return true;
        }
        // `*mut u8 -> *mut i8` uses `byte_sign`; `*mut bool -> *mut u8` / `*mut Enum1 -> *mut u8`
        // (e.g. `Box<T>::drop` / `Box<[T]>::drop` on 1-byte enums or `bool`) is an identity cast
        // (`cast.rs`: `non_byte_zero_factory(u8|i8)` is always `None`). Only casting into a
        // non-`u8`/`i8` 1-byte scalar (`*mut u8 -> *mut bool`) may emit `__rt.retype(p, 1, zero)`.
        let target_is_byte_int = matches!(
            value::kind(table, target_peeled),
            Some(TypeKind::Integer {
                width: IntWidth::W8,
                ..
            })
        );
        return !target_is_byte_int;
    }
    // `target_size > 1`: `unscale_scalar` works natively on Tier-A buffers unless `from_pointee`
    // crosses a transparent union (`MaybeUninit<u8>` -> `unscale_uninit`).
    table.crosses_transparent_union(from_pointee) || !is_scalar_view_ty(table, target_pt)
}

/// Whether `func` contains any reachable Tier-A-incompatible byte-to-non-scalar retype cast
/// (`unscale` / `unscale_uninit` / `unscale_1_ind` / `retype`) that [`verify_tier_a_isolation`]
/// must audit.
pub(super) fn func_has_byte_retype_candidate(
    func: &Func,
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
) -> bool {
    for b_id in reachable_blocks(func, table) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            if let OpKind::Cast { kind, from, to, .. } = &op.kind {
                if is_tier_a_byte_retype_cast(table, pod_flat, *kind, *from, *to) {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns `true` when `func` casts an unsized `dyn Trait` (or `dyn`-tailed ADT) pointer into a
/// 1-byte pointer (`*const u8` / `*mut u8` / `i8` / `MaybeUninit<u8>`) and uses that erased byte
/// pointer in a byte/memory-access operation (e.g. `Arc::from(Box<dyn T>)` / `Rc::from(Box<dyn T>)`
/// calling `copy_nonoverlapping::<u8>`), rather than passing it solely to
/// `StandardOperation::TypedDealloc` (as `Box<dyn Trait>::drop` does).
///
/// Because `cast.rs` lowers `*const dyn Trait -> *const u8` via `__rt.unref` without a static `$s`
/// element stride (the concrete pointee layout is erased behind the vtable), runtime byte accesses
/// require `_blocks` metadata on `Box::new` allocations (`TypedHeapMode::Off`).
pub(super) fn func_has_unsized_dyn_byte_access(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> bool {
    let blocks = reachable_blocks(func, table);
    let mut erased_vals: Vec<bool> = vec![false; func.values.len()];
    let mut any_erased = false;

    for &b_id in &blocks {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            let (Some(res), OpKind::Cast { kind, from, to, .. }) = (op.result, &op.kind) else {
                continue;
            };
            if !matches!(
                kind,
                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute
            ) {
                continue;
            }
            if !target_is_dynamic(table, *from) {
                continue;
            }
            let Some(to_pt) =
                value::pointee_of(table, *to).or_else(|| peel_ptr_pointee(table, *to))
            else {
                continue;
            };
            let to_peeled = table.peeled(to_pt);
            if value::size_of(table, to_peeled) == Some(1) && !table.is_indirect(to_peeled) {
                if let Some(slot) = erased_vals.get_mut(res.0 as usize) {
                    *slot = true;
                    any_erased = true;
                }
            }
        }
    }
    if !any_erased {
        return false;
    }

    propagate_erased_dyn_byte_vals(func, table, &blocks, &mut erased_vals);
    has_erased_dyn_byte_use(func, table, interns, &blocks, &erased_vals)
}

fn propagate_erased_dyn_byte_vals(
    func: &Func,
    table: &TypeTable,
    blocks: &BTreeSet<RBlockId>,
    erased_vals: &mut [bool],
) {
    let mut erased_cells: Vec<bool> = vec![false; func.cells.len()];
    let is_erased = |v: ValueId, vals: &[bool]| vals.get(v.0 as usize).copied().unwrap_or(false);
    let mark_val = |v: ValueId, vals: &mut [bool], changed: &mut bool| {
        if let Some(slot) = vals.get_mut(v.0 as usize) {
            if !*slot {
                *slot = true;
                *changed = true;
            }
        }
    };

    // Propagate erased byte pointers through intra-procedural forwarding ops and local cells.
    for _ in 0..16 {
        let mut changed = false;
        for &b_id in blocks {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        if let Some(res) = op.result {
                            if is_erased(*src, erased_vals) {
                                mark_val(res, erased_vals, &mut changed);
                            }
                        }
                    }
                    OpKind::Cast { kind, v, to, .. }
                        if matches!(
                            kind,
                            CastKind::PtrToPtr
                                | CastKind::PointerCoercion
                                | CastKind::Transmute
                                | CastKind::Subtype
                        ) && !is_tier_a_byte_retype_cast(
                            table,
                            None,
                            *kind,
                            *v_ty_or_to(func, *v, to),
                            *to,
                        ) =>
                    {
                        if let Some(res) = op.result {
                            if is_erased(*v, erased_vals) {
                                mark_val(res, erased_vals, &mut changed);
                            }
                        }
                    }
                    OpKind::Aggregate { ty, fields, .. } if is_single_field_wrapper(table, *ty) => {
                        if let Some(res) = op.result {
                            if fields.iter().any(|&f| is_erased(f, erased_vals)) {
                                mark_val(res, erased_vals, &mut changed);
                            }
                        }
                    }
                    OpKind::Field { base, .. } => {
                        if let Some(res) = op.result {
                            if is_erased(*base, erased_vals) {
                                mark_val(res, erased_vals, &mut changed);
                            }
                        }
                    }
                    OpKind::CellStore { cell, v } => {
                        if is_erased(*v, erased_vals) {
                            if let Some(slot) = erased_cells.get_mut(cell.0 as usize) {
                                if !*slot {
                                    *slot = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    OpKind::CellLoad(cell) => {
                        if let Some(res) = op.result {
                            if erased_cells.get(cell.0 as usize).copied().unwrap_or(false) {
                                mark_val(res, erased_vals, &mut changed);
                            }
                        }
                    }
                    OpKind::Const(_)
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::VtableEq { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::SliceView { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. } => {}
                }
            }
            block.term.for_each_target(|target| {
                if let Some(dst_block) = func.blocks.get(target.block) {
                    for (&param, &arg) in dst_block.params.iter().zip(target.args.iter()) {
                        if is_erased(arg, erased_vals) {
                            mark_val(param, erased_vals, &mut changed);
                        }
                    }
                }
            });
        }
        if !changed {
            break;
        }
    }
}

fn has_erased_dyn_byte_use(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    blocks: &BTreeSet<RBlockId>,
    erased_vals: &[bool],
) -> bool {
    let is_erased = |v: ValueId| erased_vals.get(v.0 as usize).copied().unwrap_or(false);
    let callee_is_dealloc_or_precondition = |callee: &RCallee| -> bool {
        match callee {
            RCallee::Direct { link_name, .. } => interns.str(*link_name).is_some_and(|s| {
                is_raw_dealloc_shim(s)
                    || ((s.starts_with("alloc$alloc$")
                        || s.starts_with("std$alloc$")
                        || s.starts_with("mires_std$alloc$"))
                        && (s.contains("deallocate")
                            || s.contains("dealloc$")
                            || s.contains("mires_typed_dealloc")))
                    || ((s.starts_with("core$")
                        || s.starts_with("alloc$")
                        || s.starts_with("std$"))
                        && s.contains("precondition_check"))
            }),
            RCallee::Foreign { symbol, .. } => {
                interns.str(*symbol).is_some_and(is_raw_dealloc_shim)
            }
            RCallee::Indirect { .. }
            | RCallee::Virtual { .. }
            | RCallee::Runtime { .. }
            | RCallee::Nop => false,
        }
    };

    for &b_id in blocks {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Intrinsic { name, args, .. } if args.iter().any(|&a| is_erased(a)) => {
                    let id = IntrinsicId::from_interns(interns, *name);
                    if matches!(id, IntrinsicId::Offset | IntrinsicId::ArithOffset)
                        || !matches!(id.mem_effect(), MemEffect::Pure)
                    {
                        if super::debug_verbose() {
                            eprintln!(
                                "[heap.dyn_byte] intrinsic={:?} in {:?}",
                                interns.str(*name),
                                func.item
                            );
                        }
                        return true;
                    }
                }
                OpKind::Deref(ptr) if is_erased(*ptr) => {
                    if super::debug_verbose() {
                        eprintln!("[heap.dyn_byte] Deref in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::StoreThrough { ptr, .. } if is_erased(*ptr) => {
                    if super::debug_verbose() {
                        eprintln!("[heap.dyn_byte] StoreThrough in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::RawView {
                    root: Root::Value(ptr),
                    ..
                } if is_erased(*ptr) => {
                    if super::debug_verbose() {
                        eprintln!("[heap.dyn_byte] RawView in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::Cast { kind, v, from, to }
                    if is_erased(*v)
                        && is_tier_a_byte_retype_cast(table, None, *kind, *from, *to) =>
                {
                    if super::debug_verbose() {
                        eprintln!("[heap.dyn_byte] RetypeCast in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } if args.iter().any(|&a| is_erased(a))
                    && !matches!(
                        semantic,
                        CallSemantic::Standard(
                            StandardOperation::TypedDealloc | StandardOperation::TypedDeallocRaw
                        )
                    )
                    && !callee_is_dealloc_or_precondition(callee) =>
                {
                    if super::debug_verbose() {
                        eprintln!("[heap.dyn_byte] Call({callee:?}) in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::Host { args, .. } if args.iter().any(|&a| is_erased(a)) => {
                    if super::debug_verbose() {
                        eprintln!("[heap.dyn_byte] Host in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::SetField { v, .. } if is_erased(*v) => {
                    if super::debug_verbose() {
                        eprintln!("[heap.dyn_byte] SetField in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::SliceView { ptr, .. } if is_erased(*ptr) => {
                    if super::debug_verbose() {
                        eprintln!("[heap.dyn_byte] SliceView in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::SpillWrite { v, .. } if is_erased(*v) => {
                    if super::debug_verbose() {
                        eprintln!("[heap.dyn_byte] SpillWrite in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::VtableEq { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::NativeMap(_)
                | OpKind::SliceView { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. } => {}
            }
        }
        if let RTerm::Return(Some(v)) = block.term {
            if is_erased(v) {
                if super::debug_verbose() {
                    eprintln!("[heap.dyn_byte] Return in {:?}", func.item);
                }
                return true;
            }
        }
    }
    false
}

fn v_ty_or_to<'a>(func: &'a Func, v: ValueId, fallback: &'a TypeId) -> &'a TypeId {
    func.values.get(v).map_or(fallback, |vd| &vd.ty)
}

/// Whether `from -> to` casts a multi-byte non-all-byte pointer to a 1-byte pointer via
/// `__rt.scale` / `__rt.scale_scalar` (producing `p.$s !== undefined`, which `__rt.unscale`
/// reverses without consulting `_blocks`).
fn is_wide_to_byte_scale_cast(
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
) -> bool {
    if !matches!(kind, CastKind::PtrToPtr | CastKind::PointerCoercion) {
        return false;
    }
    let (Some(from_pt), Some(to_pt)) =
        (value::pointee_of(table, from), value::pointee_of(table, to))
    else {
        return false;
    };
    let from_peeled = table.peeled(from_pt);
    let to_peeled = table.peeled(to_pt);
    value::size_of(table, to_peeled) == Some(1)
        && !table.is_indirect(to_peeled)
        && value::size_of(table, from_peeled).is_some_and(|s| s > 1)
        && !matches!(
            value::kind(table, from_peeled),
            Some(TypeKind::Array { .. })
        )
        && !pod_flat.is_some_and(|pf| pf.contains(table, from_peeled))
        && !ty_is_all_byte_fields(table, from_peeled)
}

/// Whether `from` is a fieldless integer-repr enum (such as `core::ptr::Alignment`) and `to` is a
/// thin raw pointer (`*const T` / `*mut T` / `NonNull<T>`). A `CastKind::Transmute` between them
/// constructs a provenance-free dangling pointer (`without_provenance`) with no heap backing.
fn is_fieldless_enum_to_thin_raw_ptr(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let from_p = table.peeled(from);
    if !matches!(
        value::kind(table, from_p),
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        })
    ) {
        return false;
    }
    let variants = table.variants(from_p);
    if variants.is_empty() || !variants.iter().all(|v| v.fields.is_empty()) {
        return false;
    }
    let to_p = table.peeled(to);
    value::is_raw(table, to_p)
        && value::pointee_of(table, to_p)
            .and_then(|pt| table.get(pt))
            .is_some_and(|d| d.layout.is_sized())
}

/// Whether unpeeled `ty` is a transparent or single-non-ZST-field struct/union wrapper whose
/// sole non-ZST field carries the wrapped value directly (e.g. `NonNull<T>`, `ManuallyDrop<T>`,
/// `MaybeUninit<T>`, `RawTable<T, Global>`, `HashMap<K, V, ZstHasher>`).
fn is_single_field_wrapper(table: &TypeTable, ty: TypeId) -> bool {
    if table.peeled(ty) != ty {
        return true;
    }
    if let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
        ..
    }) = value::kind(table, ty)
    {
        fields.iter().filter(|f| !table.is_zst(f.ty)).count() == 1
    } else {
        false
    }
}

/// Whether unpeeled `ty` is a single-non-ZST-field struct wrapper (excluding unions).
fn is_single_field_struct_wrapper(table: &TypeTable, ty: TypeId) -> bool {
    if let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = value::kind(table, ty)
    {
        fields.iter().filter(|f| !table.is_zst(f.ty)).count() == 1
    } else {
        false
    }
}

/// Returns `(target, is_single_non_zst_field_wrapper)` if unpeeled `ty` is a concrete
/// (non-transparently-peeled) struct, explicitly-variant-indexed enum, or union whose JIR `field`
/// indices address `target`'s own fields.
///
/// Returns `None` when `table.peeled(ty) != ty`: JIR `Aggregate`/`Field`/`SetField`/`Proj::Field`
/// indices on a transparent wrapper (e.g. `HashMap<K, V, ZstHasher>` whose peeled type is
/// `RawTableInner`) index the wrapper's own fields, never the peeled inner ADT's fields.
fn adt_target_and_single_field(
    table: &TypeTable,
    ty: TypeId,
    variant: Option<u32>,
) -> Option<(AdtTarget, bool)> {
    if table.peeled(ty) != ty {
        return None;
    }
    let TypeKind::Adt { def, kind, .. } = value::kind(table, ty)? else {
        return None;
    };
    match kind {
        AdtKind::Struct { fields, .. } => {
            if variant.is_some() {
                return None;
            }
            let non_zst_count = fields.iter().filter(|f| !table.is_zst(f.ty)).count();
            Some((AdtTarget::Struct(*def), non_zst_count == 1))
        }
        AdtKind::Enum { .. } => variant.is_some().then_some((AdtTarget::Enum(ty), false)),
        AdtKind::Union { fields, .. } => {
            if variant.is_some() {
                return None;
            }
            let non_zst_count = fields.iter().filter(|f| !table.is_zst(f.ty)).count();
            Some((AdtTarget::Union(ty), non_zst_count == 1))
        }
        AdtKind::Opaque => None,
    }
}

fn make_adt_field_base(
    target: AdtTarget,
    variant: Option<u32>,
    field: u32,
) -> Option<AdtFieldBase> {
    match (target, variant) {
        (AdtTarget::Struct(def), None) => Some(AdtFieldBase::Struct(def, field)),
        (AdtTarget::Enum(ty), Some(v)) => Some(AdtFieldBase::Enum(ty, v, field)),
        (AdtTarget::Union(ty), None) => Some(AdtFieldBase::Union(ty, field)),
        (AdtTarget::Struct(_) | AdtTarget::Union(_), Some(_)) | (AdtTarget::Enum(_), None) => None,
    }
}

fn make_adt_field(target: AdtTarget, variant: Option<u32>, field: u32) -> Option<AdtField> {
    make_adt_field_base(target, variant, field).map(AdtField::plain)
}

/// Resolves the struct, enum-variant, or union `(adt_def, variant, field_idx[, tuple_elem])`
/// read by dereferencing a `BorrowView`/`RawView`, stepping past trailing single-non-ZST-field
/// wrapper fields (e.g. `NonNull::pointer`) and tracking one tuple element projection on tuple
/// ADT fields (e.g. `union.heap.0`).
fn view_adt_field_origin(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
) -> Option<AdtField> {
    let mut cur = func.root_ty(*root)?;
    let mut origin: Option<AdtField> = None;
    let mut downcast: Option<u32> = None;
    for proj in path {
        match proj {
            Proj::Deref => {
                origin = None;
                downcast = None;
                cur = value::pointee_of(table, table.peeled(cur))?;
            }
            Proj::Downcast { variant } => {
                origin = None;
                downcast = Some(*variant);
            }
            Proj::Field { field, ty } => {
                if table.peeled(cur) != cur {
                    if table.is_zst(*ty) {
                        origin = None;
                    }
                } else if let Some((target, is_single_wrapper)) =
                    adt_target_and_single_field(table, cur, downcast)
                {
                    if !(origin.is_some() && is_single_wrapper) {
                        origin = make_adt_field(target, downcast, *field);
                    }
                } else if downcast.is_none()
                    && matches!(value::kind(table, cur), Some(TypeKind::Tuple(_)))
                {
                    origin = if let Some(AdtField {
                        base,
                        tuple_elem: None,
                    }) = origin
                    {
                        Some(AdtField::with_tuple_elem(base, *field))
                    } else {
                        None
                    };
                } else {
                    origin = None;
                }
                downcast = None;
                cur = *ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                origin = None;
                downcast = None;
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    value::kind(table, table.peeled(cur))
                else {
                    return None;
                };
                cur = *element;
            }
            Proj::Subslice { .. } => {
                origin = None;
                downcast = None;
            }
        }
    }
    origin
}

/// Classifies whether `path` from `root` crosses any isolated ADT field in `targets`,
/// distinguishing whole-tuple views (`&mut union.heap`) from exact tuple-element views
/// (`&mut union.heap.0`) so disjoint sibling tuple elements (`&mut union.heap.1`) stay unflagged.
fn place_crosses_any_adt_field(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
    targets: &BTreeSet<AdtField>,
) -> IsolatedFieldView {
    let Some(mut cur) = func.root_ty(*root) else {
        return IsolatedFieldView::None;
    };
    let mut downcast: Option<u32> = None;
    let mut idx = 0usize;
    while idx < path.len() {
        match &path[idx] {
            Proj::Deref => {
                downcast = None;
                let Some(pt) = value::pointee_of(table, table.peeled(cur)) else {
                    return IsolatedFieldView::None;
                };
                cur = pt;
            }
            Proj::Downcast { variant } => {
                downcast = Some(*variant);
            }
            Proj::Field { field, ty } => {
                if let Some((target, _)) = adt_target_and_single_field(table, cur, downcast) {
                    if let Some(base) = make_adt_field_base(target, downcast, *field) {
                        let plain = AdtField::plain(base);
                        if targets.contains(&plain) {
                            return IsolatedFieldView::Exact(plain);
                        }
                        if matches!(
                            value::kind(table, table.peeled(*ty)),
                            Some(TypeKind::Tuple(_))
                        ) {
                            let has_tuple_target = targets
                                .iter()
                                .any(|t| t.base == base && t.tuple_elem.is_some());
                            if has_tuple_target {
                                if let Some(Proj::Field {
                                    field: elem,
                                    ty: elem_ty,
                                }) = path.get(idx + 1)
                                {
                                    let sub = AdtField::with_tuple_elem(base, *elem);
                                    if targets.contains(&sub) {
                                        return IsolatedFieldView::Exact(sub);
                                    }
                                    downcast = None;
                                    cur = *elem_ty;
                                    idx += 2;
                                    continue;
                                }
                                return IsolatedFieldView::WholeTuple(base);
                            }
                        }
                    }
                }
                downcast = None;
                cur = *ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                downcast = None;
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    value::kind(table, table.peeled(cur))
                else {
                    return IsolatedFieldView::None;
                };
                cur = *element;
            }
            Proj::Subslice { .. } => {
                downcast = None;
            }
        }
        idx += 1;
    }
    IsolatedFieldView::None
}

fn ty_matches_target(table: &TypeTable, cur: TypeId, target: AdtTarget) -> bool {
    let peeled = table.peeled(cur);
    match target {
        AdtTarget::Struct(def_target) => matches!(
            value::kind(table, peeled),
            Some(TypeKind::Adt { def, .. }) if *def == def_target
        ),
        AdtTarget::Enum(ty_target) | AdtTarget::Union(ty_target) => peeled == ty_target,
    }
}

/// Conservative over-approximation of `emit/places.rs::try_emit_union_field_pun`: returns `true`
/// whenever a dynamic `OpKind::Field` read of `dst_ty` on a multi-field union could reinterpret
/// another active non-ZST field `other_ty` via `try_transmute`.
fn may_union_field_pun(table: &TypeTable, other_ty: TypeId, dst_ty: TypeId) -> bool {
    let op = table.peeled(other_ty);
    let dp = table.peeled(dst_ty);
    if op == dp {
        return true;
    }
    let (Some(os), Some(ds)) = (value::size_of(table, op), value::size_of(table, dp)) else {
        return true;
    };
    if os != ds {
        return false;
    }
    let is_multi_array = |ty: TypeId| {
        matches!(
            value::kind(table, ty),
            Some(TypeKind::Array { length, .. }) if *length != 1
        )
    };
    let is_non_fat_struct_or_tuple = |ty: TypeId| {
        matches!(
            value::kind(table, ty),
            Some(
                TypeKind::Tuple(_)
                    | TypeKind::Adt {
                        kind: AdtKind::Struct { .. },
                        ..
                    }
            )
        )
    };
    // `try_transmute` never converts a multi-element `[T; N]` (`N != 1`) to a pointer-bearing
    // struct/tuple (neither `transmute_structural_aggregate`, `transmute_fat_ptr_aggregate`, nor
    // `pod_transmute` matches).
    !(is_multi_array(op)
        && is_non_fat_struct_or_tuple(dp)
        && super::addr_free::ty_may_contain_ptr(table, dp))
}

fn ty_contains_adt_by_value(table: &TypeTable, ty: TypeId, target: AdtTarget) -> bool {
    let mut found = false;
    table.visit_types(
        ty,
        mires_object::jir::types::TypeWalk::ByValue,
        &mut |cur| {
            if !found && ty_matches_target(table, cur, target) {
                found = true;
            }
        },
    );
    found
}

fn ty_mentions_adt(table: &TypeTable, ty: TypeId, target: AdtTarget) -> bool {
    let mut found = false;
    table.visit_types(
        ty,
        mires_object::jir::types::TypeWalk::ThroughPointers,
        &mut |cur| {
            if !found && ty_matches_target(table, cur, target) {
                found = true;
            }
        },
    );
    found
}

fn is_mut_ptr_or_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(
            TypeKind::Reference { mutable: true, .. } | TypeKind::RawPointer { mutable: true, .. }
        )
    )
}

fn is_intercepted_tier_a_call(
    semantic: &CallSemantic,
    callee: &RCallee,
    interns: &Interns,
    link_table: &BTreeMap<JsName, LinkItem>,
    policy: InterceptedOpPolicy,
) -> bool {
    if let CallSemantic::Standard(op) = semantic {
        if policy.is_dead_hook_item(*op) {
            return true;
        }
    }
    if let RCallee::Direct { link_name, .. } = callee {
        if let Some(target_item) = interns.str(*link_name).and_then(|s| link_table.get(s)) {
            if item_std_op(Some(target_item)).is_some_and(|op| policy.is_dead_hook_item(op)) {
                return true;
            }
        }
    }
    false
}

/// Three-state lattice for intra-function alias / field-view propagation across SSA edges
/// (`Copy`, `Move`, same-pointee casts, `[Proj::Deref]` reborrows, and block parameters).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AliasState<T: Copy + Eq> {
    Bot,
    Exact(T),
    Top,
}

impl<T: Copy + Eq> AliasState<T> {
    fn join(&mut self, other: Self) -> bool {
        match (*self, other) {
            (Self::Top, Self::Bot | Self::Exact(_) | Self::Top)
            | (Self::Bot | Self::Exact(_), Self::Bot) => false,
            (Self::Bot, x @ (Self::Exact(_) | Self::Top)) => {
                *self = x;
                true
            }
            (Self::Exact(a), Self::Exact(b)) => {
                if a == b {
                    false
                } else {
                    *self = Self::Top;
                    true
                }
            }
            (Self::Exact(_), Self::Top) => {
                *self = Self::Top;
                true
            }
        }
    }

    const fn into_option(self) -> Option<T> {
        match self {
            Self::Exact(x) => Some(x),
            Self::Bot | Self::Top => None,
        }
    }
}

/// Whether `path` on a pointer `rv` is a reborrow (`[Proj::Deref]`) or steps only through
/// single-non-ZST-field wrapper fields (e.g. `&mut (*r).pointer` on `NonNull<u8>`).
fn is_same_field_reborrow(func: &Func, table: &TypeTable, rv: ValueId, path: &[Proj]) -> bool {
    let Some((Proj::Deref, rest)) = path.split_first() else {
        return false;
    };
    if rest.is_empty() {
        return true;
    }
    let Some(mut cur) = func
        .ty(rv)
        .and_then(|t| value::pointee_of(table, table.peeled(t)))
    else {
        return false;
    };
    for proj in rest {
        let Proj::Field { ty, .. } = proj else {
            return false;
        };
        if !is_single_field_struct_wrapper(table, cur) {
            return false;
        }
        cur = *ty;
    }
    true
}

/// If `path` on a pointer `rv` whose pointee is a `TypeKind::Tuple` projects `[Proj::Deref,
/// Proj::Field { field: elem, .. }, ...]` with only single-non-ZST-field struct wrappers after
/// the tuple element, returns `Some(elem)`.
fn tuple_elem_reborrow_index(
    func: &Func,
    table: &TypeTable,
    rv: ValueId,
    path: &[Proj],
) -> Option<u32> {
    let (Proj::Deref, rest) = path.split_first()? else {
        return None;
    };
    let (Proj::Field { field: elem, ty }, tail) = rest.split_first()? else {
        return None;
    };
    let pt = func
        .ty(rv)
        .and_then(|t| value::pointee_of(table, table.peeled(t)))?;
    if !matches!(
        value::kind(table, table.peeled(pt)),
        Some(TypeKind::Tuple(_))
    ) {
        return None;
    }
    let mut cur = *ty;
    for proj in tail {
        let Proj::Field { ty: next_ty, .. } = proj else {
            return None;
        };
        if !is_single_field_struct_wrapper(table, cur) {
            return None;
        }
        cur = *next_ty;
    }
    Some(*elem)
}

/// Precomputed per-function RPO block order and direct (`path.is_empty()`) alias / field-view
/// tables for intra-procedural [`PtrProv`] fixed-point evaluation.
///
/// Unlike [`SsaFlowGraph`], `cell_alias` and `val_alias` strictly track empty-path views so
/// `Deref` / `StoreThrough` on field or deref projections cannot confuse a projected slot with
/// its enclosing cell or base value.
struct FnProvInfo {
    rpo_blocks: Vec<RBlockId>,
    cell_alias: Vec<Option<CellId>>,
    val_alias: Vec<Option<ValueId>>,
    view_field: Vec<Option<AdtField>>,
    /// Cells whose mutable/raw view escapes past tracked in-function ops (requiring `Top` prov).
    cell_addr_escaped: Vec<bool>,
    /// Values whose mutable/raw empty-path view escapes past tracked in-function ops.
    val_addr_escaped: Vec<bool>,
    /// Defining `(block, op_idx)` for each SSA value defined by an op.
    op_defs: Vec<Option<(RBlockId, usize)>>,
    /// Whether any `OpKind::SetField` mutates this SSA value in place.
    set_field_mutated: Vec<bool>,
}

impl FnProvInfo {
    #[expect(
        clippy::too_many_lines,
        reason = "cohesive RPO alias/field-view lattice closure and escape scan"
    )]
    fn build(func: &Func, interns: &Interns) -> Self {
        let table = &interns.types;
        let reached = reachable_blocks(func, table);
        let rpo_blocks = SsaFlowGraph::build(func, &reached)
            .reached_blocks()
            .to_vec();
        let n_vals = func.values.len();
        // Start every non-propagating SSA value at `Top` so mixed block-parameter merges
        // (`phi(field_view, non_view)`) always collapse conservatively to `Top`.
        let mut cell_state = vec![AliasState::<CellId>::Top; n_vals];
        let mut val_state = vec![AliasState::<ValueId>::Top; n_vals];
        let mut field_state = vec![AliasState::<AdtField>::Top; n_vals];

        // Track mutable/raw views rooted at local cells/values so opaque escapes poison them.
        let mut tracked_mut_cell: Vec<Option<(CellId, bool)>> = vec![None; n_vals];
        let mut tracked_mut_val: Vec<Option<ValueId>> = vec![None; n_vals];
        let mut op_defs: Vec<Option<(RBlockId, usize)>> = vec![None; n_vals];
        let mut set_field_mutated: Vec<bool> = vec![false; n_vals];

        // Block parameters (excluding entry function parameters) start at `Bot` and join over
        // all incoming reachable edges.
        for &b_id in &rpo_blocks {
            if b_id == RBlockId(0) {
                continue;
            }
            if let Some(block) = func.blocks.get(b_id) {
                for &p in &block.params {
                    let pi = p.0 as usize;
                    cell_state[pi] = AliasState::Bot;
                    val_state[pi] = AliasState::Bot;
                    field_state[pi] = AliasState::Bot;
                }
            }
        }

        for &b_id in &rpo_blocks {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for (op_idx, op) in block.all_ops().enumerate() {
                if let OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } =
                    &op.kind
                {
                    if let Some(slot) = set_field_mutated.get_mut(base.0 as usize) {
                        *slot = true;
                    }
                }
                let Some(res) = op.result else { continue };
                let r = res.0 as usize;
                op_defs[r] = Some((b_id, op_idx));
                match &op.kind {
                    OpKind::BorrowView {
                        root,
                        path,
                        mutable,
                    } => {
                        if path.is_empty() {
                            match root {
                                Root::Cell(c) => {
                                    cell_state[r] = AliasState::Exact(*c);
                                    if *mutable {
                                        tracked_mut_cell[r] = Some((*c, true));
                                    }
                                }
                                Root::Value(v) => {
                                    val_state[r] = AliasState::Exact(*v);
                                    if *mutable {
                                        tracked_mut_val[r] = Some(*v);
                                    }
                                }
                            }
                        } else {
                            if *mutable && !path.iter().any(|p| matches!(p, Proj::Deref)) {
                                if let Root::Cell(c) = root {
                                    tracked_mut_cell[r] = Some((*c, false));
                                }
                            }
                            if let Some(af) = view_adt_field_origin(func, table, root, path) {
                                field_state[r] = AliasState::Exact(af);
                            } else if let Root::Value(rv) = root {
                                if is_same_field_reborrow(func, table, *rv, path) {
                                    cell_state[r] = AliasState::Bot;
                                    val_state[r] = AliasState::Bot;
                                    field_state[r] = AliasState::Bot;
                                } else if tuple_elem_reborrow_index(func, table, *rv, path)
                                    .is_some()
                                {
                                    field_state[r] = AliasState::Bot;
                                }
                            }
                        }
                    }
                    OpKind::RawView { root, path, .. } => {
                        if path.is_empty() {
                            match root {
                                Root::Cell(c) => {
                                    cell_state[r] = AliasState::Exact(*c);
                                    tracked_mut_cell[r] = Some((*c, true));
                                }
                                Root::Value(v) => {
                                    val_state[r] = AliasState::Exact(*v);
                                    tracked_mut_val[r] = Some(*v);
                                }
                            }
                        } else {
                            if !path.iter().any(|p| matches!(p, Proj::Deref)) {
                                if let Root::Cell(c) = root {
                                    tracked_mut_cell[r] = Some((*c, false));
                                }
                            }
                            if let Some(af) = view_adt_field_origin(func, table, root, path) {
                                field_state[r] = AliasState::Exact(af);
                            } else if let Root::Value(rv) = root {
                                if is_same_field_reborrow(func, table, *rv, path) {
                                    cell_state[r] = AliasState::Bot;
                                    val_state[r] = AliasState::Bot;
                                    field_state[r] = AliasState::Bot;
                                } else if tuple_elem_reborrow_index(func, table, *rv, path)
                                    .is_some()
                                {
                                    field_state[r] = AliasState::Bot;
                                }
                            }
                        }
                    }
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        cell_state[r] = AliasState::Bot;
                        val_state[r] = AliasState::Bot;
                        field_state[r] = AliasState::Bot;
                    }
                    OpKind::Cast { kind, from, to, .. } => {
                        if matches!(
                            kind,
                            CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype
                        ) && peel_ptr_pointee(table, *from)
                            .is_some_and(|fp| Some(fp) == peel_ptr_pointee(table, *to))
                        {
                            cell_state[r] = AliasState::Bot;
                            val_state[r] = AliasState::Bot;
                            field_state[r] = AliasState::Bot;
                        }
                    }
                    // All other ops stay at conservative `Top` for empty-path alias / field-view.
                    OpKind::Const(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => {}
                }
            }
        }

        // Close empty-path aliases and `view_field` to exact convergence across `Copy`/`Move`,
        // same-pointee pointer casts, `[Proj::Deref]` reborrows, and SSA block-parameter edges.
        loop {
            let mut changed = false;
            for &b_id in &rpo_blocks {
                let Some(block) = func.blocks.get(b_id) else {
                    continue;
                };
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    let r = res.0 as usize;
                    let src_opt = if let OpKind::Copy(v) | OpKind::Move(v) = &op.kind {
                        Some(*v)
                    } else if let OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                        v,
                        from,
                        to,
                    } = &op.kind
                    {
                        peel_ptr_pointee(table, *from)
                            .is_some_and(|fp| Some(fp) == peel_ptr_pointee(table, *to))
                            .then_some(*v)
                    } else if let OpKind::BorrowView {
                        root: Root::Value(rv),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(rv),
                        path,
                        ..
                    } = &op.kind
                    {
                        (is_same_field_reborrow(func, table, *rv, path)
                            && view_adt_field_origin(func, table, &Root::Value(*rv), path)
                                .is_none())
                        .then_some(*rv)
                    } else {
                        None
                    };
                    if let Some(v) = src_opt {
                        let vi = v.0 as usize;
                        let cs = cell_state[vi];
                        let vs = val_state[vi];
                        let fs = field_state[vi];
                        changed |= cell_state[r].join(cs);
                        changed |= val_state[r].join(vs);
                        changed |= field_state[r].join(fs);
                        if tracked_mut_cell[r].is_none() && tracked_mut_cell[vi].is_some() {
                            tracked_mut_cell[r] = tracked_mut_cell[vi];
                            changed = true;
                        }
                        if tracked_mut_val[r].is_none() && tracked_mut_val[vi].is_some() {
                            tracked_mut_val[r] = tracked_mut_val[vi];
                            changed = true;
                        }
                    } else if let OpKind::BorrowView {
                        root: Root::Value(rv),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(rv),
                        path,
                        ..
                    } = &op.kind
                    {
                        if view_adt_field_origin(func, table, &Root::Value(*rv), path).is_none() {
                            if let Some(elem) = tuple_elem_reborrow_index(func, table, *rv, path) {
                                let lifted = match field_state[rv.0 as usize] {
                                    AliasState::Bot => AliasState::Bot,
                                    AliasState::Exact(AdtField {
                                        base,
                                        tuple_elem: None,
                                    }) => AliasState::Exact(AdtField::with_tuple_elem(base, elem)),
                                    AliasState::Exact(_) | AliasState::Top => AliasState::Top,
                                };
                                changed |= field_state[r].join(lifted);
                            }
                        }
                    }
                }
                for (target, edge_args) in block.term.edges() {
                    if !reached.contains(&target) {
                        continue;
                    }
                    let Some(tblock) = func.blocks.get(target) else {
                        continue;
                    };
                    for (param, arg) in tblock.params.iter().zip(edge_args) {
                        let pi = param.0 as usize;
                        let ai = arg.0 as usize;
                        let cs = cell_state[ai];
                        let vs = val_state[ai];
                        let fs = field_state[ai];
                        changed |= cell_state[pi].join(cs);
                        changed |= val_state[pi].join(vs);
                        changed |= field_state[pi].join(fs);
                        if tracked_mut_cell[pi].is_none() && tracked_mut_cell[ai].is_some() {
                            tracked_mut_cell[pi] = tracked_mut_cell[ai];
                            changed = true;
                        }
                        if tracked_mut_val[pi].is_none() && tracked_mut_val[ai].is_some() {
                            tracked_mut_val[pi] = tracked_mut_val[ai];
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let cell_alias: Vec<Option<CellId>> = cell_state
            .into_iter()
            .map(AliasState::into_option)
            .collect();
        let val_alias: Vec<Option<ValueId>> =
            val_state.into_iter().map(AliasState::into_option).collect();
        let view_field: Vec<Option<AdtField>> = field_state
            .into_iter()
            .map(AliasState::into_option)
            .collect();

        // Check whether any mutable/raw view of a local cell or value escapes to an untracked op
        // or terminator (so `compute_func_ptr_prov` fails closed with `PtrProv::Top` on it).
        let mut cell_addr_escaped = vec![false; func.cells.len()];
        let mut val_addr_escaped = vec![false; n_vals];
        for &b_id in &rpo_blocks {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            let mut mark_term_escape = |u: ValueId| {
                let is_mut_or_raw = func
                    .ty(u)
                    .is_some_and(|t| value::is_raw(table, t) || is_mut_ptr_or_ref(table, t));
                if let Some((c, _)) = tracked_mut_cell[u.0 as usize] {
                    cell_addr_escaped[c.0 as usize] = true;
                } else if is_mut_or_raw {
                    if let Some(c) = cell_alias[u.0 as usize] {
                        cell_addr_escaped[c.0 as usize] = true;
                    }
                }
                if let Some(v) = tracked_mut_val[u.0 as usize] {
                    val_addr_escaped[v.0 as usize] = true;
                } else if is_mut_or_raw {
                    if let Some(v) = val_alias[u.0 as usize] {
                        val_addr_escaped[v.0 as usize] = true;
                    }
                }
            };
            match &block.term {
                RTerm::Return(Some(u)) | RTerm::Throw(Some(u)) => mark_term_escape(*u),
                RTerm::Switch { scrut, .. } => mark_term_escape(*scrut),
                RTerm::Goto(_)
                | RTerm::Return(None)
                | RTerm::Throw(None)
                | RTerm::Unreachable
                | RTerm::Invoke { .. } => {}
            }
            for op in block.all_ops() {
                for u in op.kind.uses() {
                    let is_mut_or_raw = func
                        .ty(u)
                        .is_some_and(|t| value::is_raw(table, t) || is_mut_ptr_or_ref(table, t));
                    let cell_info = tracked_mut_cell[u.0 as usize].or_else(|| {
                        is_mut_or_raw
                            .then(|| cell_alias[u.0 as usize].map(|c| (c, true)))
                            .flatten()
                    });
                    let val_info = tracked_mut_val[u.0 as usize]
                        .or_else(|| is_mut_or_raw.then(|| val_alias[u.0 as usize]).flatten());
                    if cell_info.is_none() && val_info.is_none() {
                        continue;
                    }
                    let is_propagated = matches!(
                        &op.kind,
                        OpKind::Copy(x) | OpKind::Move(x) if *x == u && op.result.is_some()
                    ) || matches!(
                        &op.kind,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                            v: x,
                            from,
                            to,
                        } if *x == u
                            && op.result.is_some()
                            && peel_ptr_pointee(table, *from)
                                .is_some_and(|fp| Some(fp) == peel_ptr_pointee(table, *to))
                    ) || matches!(
                        &op.kind,
                        OpKind::BorrowView {
                            root: Root::Value(rv),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(rv),
                            path,
                            ..
                        } if *rv == u
                            && op.result.is_some()
                            && is_same_field_reborrow(func, table, *rv, path)
                    );
                    if is_propagated {
                        continue;
                    }
                    let safe_read_or_noop = matches!(
                        &op.kind,
                        OpKind::Deref(ptr) if *ptr == u
                    ) || matches!(
                        &op.kind,
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        }
                    ) || matches!(
                        &op.kind,
                        OpKind::Intrinsic { name, args, .. }
                            if matches!(interns.str(*name), Some("read_via_copy" | "volatile_load"))
                                && args.first() == Some(&u)
                                && !args[1..].contains(&u)
                    );
                    if safe_read_or_noop {
                        continue;
                    }
                    let safe_empty_path_write = matches!(
                        &op.kind,
                        OpKind::StoreThrough { ptr, v } if *ptr == u && *v != u
                    ) || matches!(
                        &op.kind,
                        OpKind::Intrinsic { name, args, .. }
                            if interns.str(*name) == Some("typed_swap_nonoverlapping")
                                && args.len() >= 2
                                && (args[0] == u || args[1] == u)
                                && !args[2..].contains(&u)
                    );
                    if let Some((c, is_empty_path)) = cell_info {
                        if !(safe_empty_path_write
                            && is_empty_path
                            && cell_alias[u.0 as usize] == Some(c))
                        {
                            cell_addr_escaped[c.0 as usize] = true;
                        }
                    }
                    if let Some(v) = val_info {
                        if !(safe_empty_path_write && val_alias[u.0 as usize] == Some(v)) {
                            val_addr_escaped[v.0 as usize] = true;
                        }
                    }
                }
            }
        }

        Self {
            rpo_blocks,
            cell_alias,
            val_alias,
            view_field,
            cell_addr_escaped,
            val_addr_escaped,
            op_defs,
            set_field_mutated,
        }
    }
}

/// Traces `v` through `Copy`/`Move` (refusing any value mutated in-place by `SetField`) to check
/// whether it was constructed by a union `OpKind::Aggregate` with a statically known `active_field`.
fn trace_union_active_field(func: &Func, info: &FnProvInfo, mut v: ValueId) -> Option<u32> {
    for _ in 0..8 {
        if info
            .set_field_mutated
            .get(v.0 as usize)
            .copied()
            .unwrap_or(true)
        {
            return None;
        }
        let (bb, oi) = info.op_defs.get(v.0 as usize).copied().flatten()?;
        if let OpKind::Copy(x) | OpKind::Move(x) = &func.blocks[bb].op(oi)?.kind {
            v = *x;
        } else if let OpKind::Aggregate {
            active_field: Some(active),
            ..
        } = &func.blocks[bb].op(oi)?.kind
        {
            return Some(*active);
        } else {
            return None;
        }
    }
    None
}

/// Traces `base` through `Copy`/`Move` (refusing any value mutated in-place by
/// `SetField`/`SetDiscriminant` or whose mutable/raw address escaped) to a local
/// `OpKind::Aggregate` with `active_field: None` and matching variant, returning the operand
/// stored at `field`.
fn trace_immutable_aggregate_field(
    func: &Func,
    info: &FnProvInfo,
    mut base: ValueId,
    variant: Option<u32>,
    field: u32,
) -> Option<ValueId> {
    for _ in 0..8 {
        if info
            .set_field_mutated
            .get(base.0 as usize)
            .copied()
            .unwrap_or(true)
            || info
                .val_addr_escaped
                .get(base.0 as usize)
                .copied()
                .unwrap_or(true)
        {
            return None;
        }
        let (bb, oi) = info.op_defs.get(base.0 as usize).copied().flatten()?;
        if let OpKind::Copy(x) | OpKind::Move(x) = &func.blocks[bb].op(oi)?.kind {
            base = *x;
        } else if let OpKind::Aggregate {
            variant: av,
            active_field: None,
            fields,
            ..
        } = &func.blocks[bb].op(oi)?.kind
        {
            if variant.is_none() || variant == Some(*av) {
                return fields.get(field as usize).copied();
            }
            return None;
        } else {
            return None;
        }
    }
    None
}

/// Refines a whole-tuple `PtrProv` by projecting tuple element `elem`: every `AdtField` with
/// `tuple_elem: None` becomes `tuple_elem: Some(elem)`; fails closed to `Top` if already sub-indexed.
fn refine_prov_tuple_elem(prov: &PtrProv, elem: u32) -> PtrProv {
    match prov {
        PtrProv::Top => PtrProv::Top,
        PtrProv::Finite(known) => {
            let mut fields = BTreeSet::new();
            for &af in &known.fields {
                if af.tuple_elem.is_some() {
                    return PtrProv::Top;
                }
                fields.insert(AdtField::with_tuple_elem(af.base, elem));
            }
            let mut scaled_fields = BTreeSet::new();
            for &af in &known.scaled_fields {
                if af.tuple_elem.is_some() {
                    return PtrProv::Top;
                }
                scaled_fields.insert(AdtField::with_tuple_elem(af.base, elem));
            }
            PtrProv::Finite(KnownProv {
                raw_alloc: known.raw_alloc,
                const_or_dangling: known.const_or_dangling,
                no_prov_dangling: known.no_prov_dangling,
                scaled_top: known.scaled_top,
                fields,
                scaled_fields,
                params: known.params,
                scaled_params: known.scaled_params,
            })
        }
    }
}

/// Resolves the provenance of tuple element `elem` of `v` without mixing sibling tuple elements
/// (such as `len: usize` in `SmallVecData::heap: (NonNull<T>, usize)`). Fails closed to
/// `val_prov[v]` whenever `v` is mutated or does not trace cleanly to a tuple `Aggregate`/`Deref`.
fn resolve_tuple_elem_prov(
    func: &Func,
    table: &TypeTable,
    info: &FnProvInfo,
    val_prov: &[PtrProv],
    v: ValueId,
    elem: u32,
    depth: u8,
) -> PtrProv {
    if depth >= 8
        || info
            .set_field_mutated
            .get(v.0 as usize)
            .copied()
            .unwrap_or(true)
    {
        return val_prov[v.0 as usize].clone();
    }
    if let Some((bb, oi)) = info.op_defs.get(v.0 as usize).copied().flatten() {
        if let Some(op) = func.blocks[bb].op(oi) {
            if let OpKind::Copy(x) | OpKind::Move(x) = &op.kind {
                return resolve_tuple_elem_prov(func, table, info, val_prov, *x, elem, depth + 1);
            } else if let OpKind::Aggregate {
                ty,
                active_field: None,
                fields,
                ..
            } = &op.kind
            {
                if matches!(
                    value::kind(table, table.peeled(*ty)),
                    Some(TypeKind::Tuple(_))
                ) {
                    return fields
                        .get(elem as usize)
                        .map_or(PtrProv::Top, |&f| val_prov[f.0 as usize].clone());
                }
            } else if let OpKind::Deref(ptr) = &op.kind {
                if let Some(AdtField {
                    base,
                    tuple_elem: None,
                }) = info.view_field[ptr.0 as usize]
                {
                    return PtrProv::field(AdtField::with_tuple_elem(base, elem));
                }
            }
        }
    }
    refine_prov_tuple_elem(&val_prov[v.0 as usize], elem)
}

/// Intra-function pointer-provenance least-fixpoint solver over RPO reachable blocks of `func`,
/// iterated to exact convergence over the finite-height [`PtrProv`] [`Lattice`].
#[expect(
    clippy::too_many_lines,
    reason = "single intra-function provenance transfer loop over all JIR OpKind variants"
)]
fn compute_func_ptr_prov(
    func: &Func,
    interns: &Interns,
    info: &FnProvInfo,
    link_table: &BTreeMap<JsName, LinkItem>,
    policy: InterceptedOpPolicy,
    func_ret_prov: &BTreeMap<JsName, PtrProv>,
    pod_flat: Option<&PodFlatPlan>,
) -> (Vec<PtrProv>, Vec<PtrProv>, PtrProv) {
    let table = &interns.types;
    let reached = &info.rpo_blocks;
    let cell_alias = &info.cell_alias;
    let val_alias = &info.val_alias;
    let view_field = &info.view_field;
    let mut val_prov = vec![PtrProv::bottom(); func.values.len()];
    let mut cell_prov = vec![PtrProv::bottom(); func.cells.len()];

    for (idx, param) in func.params().iter().enumerate() {
        val_prov[param.0 as usize] = PtrProv::param(idx);
    }
    for (ci, &escaped) in info.cell_addr_escaped.iter().enumerate() {
        if escaped {
            cell_prov[ci] = PtrProv::Top;
        }
    }
    for (vi, &escaped) in info.val_addr_escaped.iter().enumerate() {
        if escaped {
            val_prov[vi] = PtrProv::Top;
        }
    }

    loop {
        let mut changed = false;
        for &b_id in reached {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        let p = val_prov[v.0 as usize].clone();
                        if cell_prov[cell.0 as usize].join(&p) {
                            changed = true;
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        if let Some(c) = cell_alias[ptr.0 as usize] {
                            let p = val_prov[v.0 as usize].clone();
                            if cell_prov[c.0 as usize].join(&p) {
                                changed = true;
                            }
                        }
                        if let Some(base) = val_alias[ptr.0 as usize] {
                            let p = val_prov[v.0 as usize].clone();
                            if val_prov[base.0 as usize].join(&p) {
                                changed = true;
                            }
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } => {
                        if interns.str(*name) == Some("typed_swap_nonoverlapping")
                            && args.len() >= 2
                        {
                            let pointee_prov =
                                |ptr: ValueId, cp: &[PtrProv], vp: &[PtrProv]| -> PtrProv {
                                    if let Some(af) = view_field[ptr.0 as usize] {
                                        PtrProv::field(af)
                                    } else if let Some(c) = cell_alias[ptr.0 as usize] {
                                        cp[c.0 as usize].clone()
                                    } else if let Some(v) = val_alias[ptr.0 as usize] {
                                        vp[v.0 as usize].clone()
                                    } else {
                                        PtrProv::Top
                                    }
                                };
                            let pa = pointee_prov(args[0], &cell_prov, &val_prov);
                            let pb = pointee_prov(args[1], &cell_prov, &val_prov);
                            if let Some(c) = cell_alias[args[0].0 as usize] {
                                changed |= cell_prov[c.0 as usize].join(&pb);
                            }
                            if let Some(v) = val_alias[args[0].0 as usize] {
                                changed |= val_prov[v.0 as usize].join(&pb);
                            }
                            if let Some(c) = cell_alias[args[1].0 as usize] {
                                changed |= cell_prov[c.0 as usize].join(&pa);
                            }
                            if let Some(v) = val_alias[args[1].0 as usize] {
                                changed |= val_prov[v.0 as usize].join(&pa);
                            }
                        }
                    }
                    OpKind::SetField { base, v, .. } => {
                        if let Some(base_ty) = func.ty(*base) {
                            let is_wrapper = is_single_field_wrapper(table, base_ty);
                            if is_wrapper {
                                let p = val_prov[v.0 as usize].clone();
                                if val_prov[base.0 as usize].join(&p) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    // Other ops do not directly write into tracked local cells or single-field
                    // wrapper values (escaped mutable/raw views already poisoned `cell_prov` /
                    // `val_prov` to `PtrProv::Top` above).
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => {}
                }

                let Some(res) = op.result else { continue };
                let r = res.0 as usize;
                let next = match &op.kind {
                    OpKind::Const(_) => PtrProv::const_or_dangling(),
                    OpKind::Copy(v) | OpKind::Move(v) => val_prov[v.0 as usize].clone(),
                    OpKind::CellLoad(c) => cell_prov[c.0 as usize].clone(),
                    OpKind::Deref(ptr) => {
                        if let Some(af) = view_field[ptr.0 as usize] {
                            PtrProv::field(af)
                        } else if let Some(c) = cell_alias[ptr.0 as usize] {
                            cell_prov[c.0 as usize].clone()
                        } else if let Some(v) = val_alias[ptr.0 as usize] {
                            val_prov[v.0 as usize].clone()
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::Field {
                        base,
                        variant,
                        field,
                    } => {
                        if let Some(base_ty) = func.ty(*base) {
                            if let Some((target, is_single_wrapper)) =
                                adt_target_and_single_field(table, base_ty, *variant)
                            {
                                let af = make_adt_field(target, *variant, *field);
                                if matches!(target, AdtTarget::Union(_)) && !is_single_wrapper {
                                    if trace_union_active_field(func, info, *base)
                                        .is_some_and(|active| active != *field)
                                    {
                                        PtrProv::Top
                                    } else {
                                        af.map_or(PtrProv::Top, PtrProv::field)
                                    }
                                } else if is_single_wrapper {
                                    if val_prov[base.0 as usize].is_non_empty_finite() {
                                        val_prov[base.0 as usize].clone()
                                    } else {
                                        af.map_or(PtrProv::Top, PtrProv::field)
                                    }
                                } else if matches!(target, AdtTarget::Enum(_)) {
                                    if let Some(f_val) = trace_immutable_aggregate_field(
                                        func, info, *base, *variant, *field,
                                    ) {
                                        val_prov[f_val.0 as usize].clone()
                                    } else {
                                        af.map_or(PtrProv::Top, PtrProv::field)
                                    }
                                } else {
                                    af.map_or(PtrProv::Top, PtrProv::field)
                                }
                            } else if variant.is_none()
                                && table.peeled(base_ty) == base_ty
                                && matches!(value::kind(table, base_ty), Some(TypeKind::Tuple(_)))
                            {
                                resolve_tuple_elem_prov(
                                    func, table, info, &val_prov, *base, *field, 0,
                                )
                            } else {
                                val_prov[base.0 as usize].clone()
                            }
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                        let base_prov = match root {
                            Root::Cell(c) => &cell_prov[c.0 as usize],
                            Root::Value(v) => &val_prov[v.0 as usize],
                        };
                        if path.first() == Some(&Proj::Deref)
                            && !path[1..].iter().any(|p| matches!(p, Proj::Deref))
                        {
                            let no_field_proj = !path[1..]
                                .iter()
                                .any(|p| matches!(p, Proj::Field { .. } | Proj::Downcast { .. }));
                            if no_field_proj || base_prov.is_pure_const() {
                                base_prov.clone()
                            } else {
                                PtrProv::Top
                            }
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::SliceView { ptr, .. } => val_prov[ptr.0 as usize].clone(),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        ..
                    } => val_prov[l.0 as usize].clone(),
                    OpKind::Binary { l, r, .. } => {
                        if val_prov[l.0 as usize].is_pure_const()
                            && val_prov[r.0 as usize].is_pure_const()
                        {
                            PtrProv::const_or_dangling()
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::Unary { v, .. } => {
                        if val_prov[v.0 as usize].is_pure_const() {
                            PtrProv::const_or_dangling()
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::Aggregate { fields, .. } => {
                        let non_zst: Vec<ValueId> = fields
                            .iter()
                            .copied()
                            .filter(|f| func.ty(*f).is_none_or(|t| !table.is_zst(t)))
                            .collect();
                        if non_zst.is_empty() {
                            PtrProv::const_or_dangling()
                        } else {
                            let mut acc = PtrProv::bottom();
                            for f in non_zst {
                                acc.join(&val_prov[f.0 as usize]);
                            }
                            acc
                        }
                    }
                    OpKind::Cast {
                        kind, v, from, to, ..
                    } => {
                        if is_wide_to_byte_scale_cast(table, pod_flat, *kind, *from, *to) {
                            PtrProv::scaled_from(&val_prov[v.0 as usize])
                        } else if matches!(kind, CastKind::PtrToPtr | CastKind::PointerCoercion) {
                            val_prov[v.0 as usize].clone()
                        } else if *kind == CastKind::Transmute {
                            if peel_ptr_pointee(table, *from).is_some()
                                && peel_ptr_pointee(table, *to).is_some()
                            {
                                val_prov[v.0 as usize].clone()
                            } else if val_prov[v.0 as usize].is_pure_const() {
                                PtrProv::const_or_dangling()
                            } else if is_fieldless_enum_to_thin_raw_ptr(table, *from, *to) {
                                PtrProv::no_prov_dangling()
                            } else {
                                PtrProv::Top
                            }
                        } else if matches!(
                            kind,
                            CastKind::PointerWithExposedProvenance
                                | CastKind::IntToInt
                                | CastKind::PointerExposeProvenance
                        ) && val_prov[v.0 as usize].is_pure_const()
                        {
                            PtrProv::const_or_dangling()
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } => {
                        if let Some(iname) = interns.str(*name) {
                            match iname {
                                "offset" | "arith_offset" | "ptr_mask" => args
                                    .first()
                                    .map_or(PtrProv::Top, |a| val_prov[a.0 as usize].clone()),
                                "read_via_copy" | "volatile_load" => args
                                    .first()
                                    .and_then(|a| view_field[a.0 as usize])
                                    .map_or(PtrProv::Top, PtrProv::field),
                                _ => PtrProv::Top,
                            }
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        if is_intercepted_tier_a_call(semantic, callee, interns, link_table, policy)
                        {
                            PtrProv::Top
                        } else {
                            match callee {
                                RCallee::Direct { link_name, .. } => {
                                    if let Some(s) = interns.str(*link_name) {
                                        if is_raw_alloc_producer_shim(s) {
                                            PtrProv::raw_alloc()
                                        } else if let Some(ret) = func_ret_prov.get(s) {
                                            ret.substitute_params(args, &val_prov)
                                        } else {
                                            PtrProv::Top
                                        }
                                    } else {
                                        PtrProv::Top
                                    }
                                }
                                RCallee::Foreign { symbol, .. } => {
                                    if interns.str(*symbol).is_some_and(is_raw_alloc_producer_shim)
                                    {
                                        PtrProv::raw_alloc()
                                    } else {
                                        PtrProv::Top
                                    }
                                }
                                RCallee::Indirect { .. }
                                | RCallee::Virtual { .. }
                                | RCallee::Runtime { .. }
                                | RCallee::Nop => PtrProv::Top,
                            }
                        }
                    }
                    // Fail closed to `Top` for every other value-producing or effect-only op.
                    OpKind::Repeat { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellStore { .. }
                    | OpKind::StoreThrough { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => PtrProv::Top,
                };
                if val_prov[r].join(&next) {
                    changed = true;
                }
            }
            for (target, edge_args) in block.term.edges() {
                let Some(tblock) = func.blocks.get(target) else {
                    continue;
                };
                for (param, arg) in tblock.params.iter().zip(edge_args) {
                    let p = val_prov[arg.0 as usize].clone();
                    if val_prov[param.0 as usize].join(&p) {
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut ret_prov = PtrProv::bottom();
    for &b_id in reached {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        if let RTerm::Return(ret) = &block.term {
            match ret {
                Some(v) => {
                    ret_prov.join(&val_prov[v.0 as usize]);
                }
                None => {
                    ret_prov.join(&PtrProv::const_or_dangling());
                }
            }
        }
    }
    (val_prov, cell_prov, ret_prov)
}

fn callee_is_raw_dealloc_or_realloc(callee: &RCallee, interns: &Interns) -> bool {
    match callee {
        RCallee::Direct { link_name, .. } => interns
            .str(*link_name)
            .is_some_and(is_raw_dealloc_or_realloc_shim),
        RCallee::Foreign { symbol, .. } => interns
            .str(*symbol)
            .is_some_and(is_raw_dealloc_or_realloc_shim),
        RCallee::Indirect { .. }
        | RCallee::Virtual { .. }
        | RCallee::Runtime { .. }
        | RCallee::Nop => false,
    }
}

/// Checks whether a value's provenance satisfies a sink constraint (`allow_scaled = false` for
/// `__rust_dealloc`/`__rust_realloc`/field-writes; `allow_scaled = true` for `unscale` byte
/// retypes). Records any required ADT fields and parameter demand bits; returns `Err(reason)` if
/// the provenance fails closed.
fn check_prov_at_sink(
    prov: &PtrProv,
    allow_scaled: bool,
    caller_external: bool,
    required_fields: &mut BTreeSet<AdtField>,
    param_mask_out: &mut u64,
    context: &str,
) -> Result<(), String> {
    match prov {
        PtrProv::Top => Err(format!("{context}: Top provenance")),
        PtrProv::Finite(known) => {
            if !allow_scaled && known.scaled_top {
                return Err(format!("{context}: scaled non-raw pointer"));
            }
            let effective_params = if allow_scaled {
                known.params
            } else {
                known.params | known.scaled_params
            };
            if effective_params != 0 && caller_external {
                return Err(format!("{context}: param on external/addr-taken fn"));
            }
            required_fields.extend(known.fields.iter().copied());
            if !allow_scaled {
                required_fields.extend(known.scaled_fields.iter().copied());
            }
            *param_mask_out |= effective_params;
            Ok(())
        }
    }
}

const MAX_REFINE_CALL_DEPTH: u8 = 2;
const MAX_CONST_CALL_DEPTH: u8 = 4;

struct RefineCx<'a, F> {
    link_table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    policy: InterceptedOpPolicy,
    prov_info_map: &'a BTreeMap<JsName, FnProvInfo>,
    val_prov_map: &'a BTreeMap<JsName, Vec<PtrProv>>,
    pod_flat: Option<&'a PodFlatPlan>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PredOrigin {
    DerefSite(RBlockId, usize),
    EntryParam,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StructuralFieldPred {
    base_ptr: ValueId,
    pointee_ty: TypeId,
    origin: PredOrigin,
    field_idx: u32,
    int_ty: (bool, IntWidth),
    cmp_op: BinaryOp,
    rhs_const: u128,
    expect_true: bool,
}

fn build_param_defs(func: &Func) -> Vec<Option<(RBlockId, usize)>> {
    let mut param_defs: Vec<Option<(RBlockId, usize)>> = vec![None; func.values.len()];
    for (bb, block) in func.blocks.iter_enumerated() {
        for (p_idx, &bp) in block.params.iter().enumerate() {
            param_defs[bp.0 as usize] = Some((bb, p_idx));
        }
    }
    param_defs
}

fn single_pred_incoming_arg(
    func: &Func,
    cfg: &Cfg,
    param_defs: &[Option<(RBlockId, usize)>],
    v: ValueId,
) -> Option<ValueId> {
    let (blk, pos) = param_defs.get(v.0 as usize).copied().flatten()?;
    if blk == RBlockId(0) || cfg.preds[blk].len() != 1 {
        return None;
    }
    let pred = cfg.preds[blk][0];
    if pred == blk {
        return None;
    }
    let mut unique_arg: Option<ValueId> = None;
    for (target, args) in func.blocks[pred].term.edges() {
        if target == blk {
            let &arg = args.get(pos)?;
            match unique_arg {
                None => unique_arg = Some(arg),
                Some(prev) if prev == arg => {}
                Some(_) => return None,
            }
        }
    }
    unique_arg
}

fn eval_pure_const_0arg_callee<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    callee_name: &str,
    depth: u8,
) -> Option<u128> {
    if depth >= MAX_CONST_CALL_DEPTH {
        return None;
    }
    let item = cx.link_table.get(callee_name)?;
    if item_std_op(Some(item)).is_some_and(|sop| cx.policy.is_dead_hook_item(sop)) {
        return None;
    }
    let interns = item.jir.interns()?;
    let func: &Func = cx.funcs.get(callee_name)?.as_ref().ok()?.borrow();
    let prov_info = cx.prov_info_map.get(callee_name)?;
    if !func.params().is_empty() {
        return None;
    }
    let mut returns: Vec<ValueId> = Vec::new();
    for &b_id in &prov_info.rpo_blocks {
        let block = func.blocks.get(b_id)?;
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Const(_) | OpKind::Copy(_) | OpKind::Move(_) => {}
                OpKind::Drop { glue, .. } => {
                    if !matches!(glue, DropGlue::None) {
                        return None;
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    let RCallee::Direct { link_name, .. } = callee else {
                        return None;
                    };
                    if !args.is_empty()
                        || is_intercepted_tier_a_call(
                            semantic,
                            callee,
                            interns,
                            cx.link_table,
                            cx.policy,
                        )
                    {
                        return None;
                    }
                    let nested = interns.str(*link_name)?;
                    eval_pure_const_0arg_callee(cx, nested, depth + 1)?;
                }
                // Any other op disqualifies pure-constant 0-arg callee evaluation.
                OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::VtableEq { .. } => return None,
            }
        }
        match &block.term {
            RTerm::Goto(_) | RTerm::Unreachable => {}
            RTerm::Return(Some(ret_v)) => returns.push(*ret_v),
            RTerm::Return(None) | RTerm::Switch { .. } | RTerm::Throw(_) | RTerm::Invoke { .. } => {
                return None
            }
        }
    }
    if returns.is_empty() {
        return None;
    }
    let cfg = Cfg::of(func);
    let param_defs = build_param_defs(func);
    let mut result: Option<u128> = None;
    for ret_v in returns {
        let c = eval_const_u128(
            cx,
            func,
            interns,
            &cfg,
            &prov_info.op_defs,
            &param_defs,
            ret_v,
            depth + 1,
        )?;
        match result {
            None => result = Some(c),
            Some(prev) if prev == c => {}
            Some(_) => return None,
        }
    }
    result
}

#[expect(
    clippy::too_many_arguments,
    reason = "bounded constant scalar evaluator across Copy/Move, single-pred params, and pure 0-arg callees"
)]
fn eval_const_u128<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    func: &Func,
    interns: &Interns,
    cfg: &Cfg,
    op_defs: &[Option<(RBlockId, usize)>],
    param_defs: &[Option<(RBlockId, usize)>],
    mut cur: ValueId,
    call_depth: u8,
) -> Option<u128> {
    let mut visited: BTreeSet<ValueId> = BTreeSet::new();
    for _ in 0..12 {
        if !visited.insert(cur) {
            return None;
        }
        if let Some((bb, oi)) = op_defs.get(cur.0 as usize).copied().flatten() {
            let kind = &func.blocks[bb].op(oi)?.kind;
            if let OpKind::Copy(x) | OpKind::Move(x) = kind {
                cur = *x;
            } else if let OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                bits,
                bytes,
            }) = kind
            {
                return Some(crate::opt::cfg::mask(*bits, *bytes));
            } else if let OpKind::Call {
                callee: callee @ RCallee::Direct { link_name, .. },
                args,
                semantic,
                ..
            } = kind
            {
                if args.is_empty()
                    && !is_intercepted_tier_a_call(
                        semantic,
                        callee,
                        interns,
                        cx.link_table,
                        cx.policy,
                    )
                {
                    return eval_pure_const_0arg_callee(cx, interns.str(*link_name)?, call_depth);
                }
                return None;
            } else {
                return None;
            }
        } else {
            cur = single_pred_incoming_arg(func, cfg, param_defs, cur)?;
        }
    }
    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "boolean normalizer peeling Copy/Move, single-pred params, and boolean negation ops"
)]
fn normalize_bool_val<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    func: &Func,
    interns: &Interns,
    cfg: &Cfg,
    op_defs: &[Option<(RBlockId, usize)>],
    param_defs: &[Option<(RBlockId, usize)>],
    mut v: ValueId,
    mut expect_true: bool,
) -> (ValueId, bool) {
    let types = &interns.types;
    let mut visited: BTreeSet<ValueId> = BTreeSet::new();
    for _ in 0..16 {
        if !visited.insert(v) {
            break;
        }
        let Some((bb, oi)) = op_defs.get(v.0 as usize).copied().flatten() else {
            if let Some(incoming) = single_pred_incoming_arg(func, cfg, param_defs, v) {
                v = incoming;
                continue;
            }
            break;
        };
        let Some(op) = func.blocks[bb].op(oi) else {
            break;
        };
        if let OpKind::Copy(x) | OpKind::Move(x) = &op.kind {
            v = *x;
        } else if let OpKind::Unary {
            op: mires_object::jir::semantic::UnaryOp::Not,
            v: inner,
            ..
        } = &op.kind
        {
            if matches!(
                func.ty(*inner)
                    .and_then(|t| value::kind(types, types.peeled(t))),
                Some(TypeKind::Bool)
            ) {
                v = *inner;
                expect_true = !expect_true;
            } else {
                break;
            }
        } else if let OpKind::Binary { op: bop, l, r, .. } = &op.kind {
            if !matches!(
                func.ty(*l)
                    .and_then(|t| value::kind(types, types.peeled(t))),
                Some(TypeKind::Bool)
            ) {
                break;
            }
            if *bop == BinaryOp::BitXor {
                if eval_const_u128(cx, func, interns, cfg, op_defs, param_defs, *r, 0) == Some(1) {
                    v = *l;
                    expect_true = !expect_true;
                } else if eval_const_u128(cx, func, interns, cfg, op_defs, param_defs, *l, 0)
                    == Some(1)
                {
                    v = *r;
                    expect_true = !expect_true;
                } else {
                    break;
                }
            } else if *bop == BinaryOp::Eq {
                if eval_const_u128(cx, func, interns, cfg, op_defs, param_defs, *r, 0) == Some(0) {
                    v = *l;
                    expect_true = !expect_true;
                } else if eval_const_u128(cx, func, interns, cfg, op_defs, param_defs, *l, 0)
                    == Some(0)
                {
                    v = *r;
                    expect_true = !expect_true;
                } else if eval_const_u128(cx, func, interns, cfg, op_defs, param_defs, *r, 0)
                    == Some(1)
                {
                    v = *l;
                } else if eval_const_u128(cx, func, interns, cfg, op_defs, param_defs, *l, 0)
                    == Some(1)
                {
                    v = *r;
                } else {
                    break;
                }
            } else if *bop == BinaryOp::Ne {
                if eval_const_u128(cx, func, interns, cfg, op_defs, param_defs, *r, 0) == Some(0) {
                    v = *l;
                } else if eval_const_u128(cx, func, interns, cfg, op_defs, param_defs, *l, 0)
                    == Some(0)
                {
                    v = *r;
                } else {
                    break;
                }
            } else {
                break;
            }
        } else {
            break;
        }
    }
    (v, expect_true)
}

#[expect(
    clippy::too_many_arguments,
    reason = "extracts normalized boolean switch constraint for a single CFG edge"
)]
fn edge_bool_fact_fn<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    func: &Func,
    interns: &Interns,
    cfg: &Cfg,
    op_defs: &[Option<(RBlockId, usize)>],
    param_defs: &[Option<(RBlockId, usize)>],
    pred: RBlockId,
    target: RBlockId,
) -> Option<(ValueId, bool)> {
    let types = &interns.types;
    let RTerm::Switch {
        scrut,
        scrut_ty,
        cases,
        default,
    } = &func.blocks[pred].term
    else {
        return None;
    };
    if !matches!(
        value::kind(types, types.peeled(*scrut_ty)),
        Some(TypeKind::Bool)
    ) || cases.len() != 1
    {
        return None;
    }
    let case_val = cases[0].value;
    if case_val > 1 {
        return None;
    }
    let in_case = cases[0].target.block == target;
    let in_def = default.block == target;
    if in_case == in_def {
        return None;
    }
    let scrut_is_true = if in_case {
        case_val != 0
    } else {
        case_val == 0
    };
    Some(normalize_bool_val(
        cx,
        func,
        interns,
        cfg,
        op_defs,
        param_defs,
        *scrut,
        scrut_is_true,
    ))
}

fn canonical_ptr_root(
    func: &Func,
    cfg: &Cfg,
    op_defs: &[Option<(RBlockId, usize)>],
    param_defs: &[Option<(RBlockId, usize)>],
    mut v: ValueId,
) -> ValueId {
    let mut visited: BTreeSet<ValueId> = BTreeSet::new();
    for _ in 0..12 {
        if !visited.insert(v) {
            break;
        }
        if let Some((bb, oi)) = op_defs.get(v.0 as usize).copied().flatten() {
            let Some(op) = func.blocks[bb].op(oi) else {
                break;
            };
            if let OpKind::Copy(x) | OpKind::Move(x) = &op.kind {
                v = *x;
            } else if let OpKind::BorrowView {
                root: Root::Value(rv),
                path,
                ..
            } = &op.kind
            {
                if path.as_slice() == [Proj::Deref] {
                    v = *rv;
                } else {
                    break;
                }
            } else {
                break;
            }
        } else if let Some(incoming) = single_pred_incoming_arg(func, cfg, param_defs, v) {
            v = incoming;
        } else {
            break;
        }
    }
    v
}

fn flip_cmp_op(op: BinaryOp) -> Option<BinaryOp> {
    match op {
        BinaryOp::Eq => Some(BinaryOp::Eq),
        BinaryOp::Ne => Some(BinaryOp::Ne),
        BinaryOp::Lt => Some(BinaryOp::Gt),
        BinaryOp::Le => Some(BinaryOp::Ge),
        BinaryOp::Gt => Some(BinaryOp::Lt),
        BinaryOp::Ge => Some(BinaryOp::Le),
        BinaryOp::Add
        | BinaryOp::AddUnchecked
        | BinaryOp::AddWithOverflow
        | BinaryOp::Sub
        | BinaryOp::SubUnchecked
        | BinaryOp::SubWithOverflow
        | BinaryOp::Mul
        | BinaryOp::MulUnchecked
        | BinaryOp::MulWithOverflow
        | BinaryOp::Div
        | BinaryOp::Rem
        | BinaryOp::BitXor
        | BinaryOp::BitAnd
        | BinaryOp::BitOr
        | BinaryOp::Shl
        | BinaryOp::ShlUnchecked
        | BinaryOp::Shr
        | BinaryOp::ShrUnchecked
        | BinaryOp::Cmp
        | BinaryOp::Offset => None,
    }
}

fn negate_int_cmp(op: BinaryOp) -> Option<BinaryOp> {
    match op {
        BinaryOp::Eq => Some(BinaryOp::Ne),
        BinaryOp::Ne => Some(BinaryOp::Eq),
        BinaryOp::Lt => Some(BinaryOp::Ge),
        BinaryOp::Le => Some(BinaryOp::Gt),
        BinaryOp::Gt => Some(BinaryOp::Le),
        BinaryOp::Ge => Some(BinaryOp::Lt),
        BinaryOp::Add
        | BinaryOp::AddUnchecked
        | BinaryOp::AddWithOverflow
        | BinaryOp::Sub
        | BinaryOp::SubUnchecked
        | BinaryOp::SubWithOverflow
        | BinaryOp::Mul
        | BinaryOp::MulUnchecked
        | BinaryOp::MulWithOverflow
        | BinaryOp::Div
        | BinaryOp::Rem
        | BinaryOp::BitXor
        | BinaryOp::BitAnd
        | BinaryOp::BitOr
        | BinaryOp::Shl
        | BinaryOp::ShlUnchecked
        | BinaryOp::Shr
        | BinaryOp::ShrUnchecked
        | BinaryOp::Cmp
        | BinaryOp::Offset => None,
    }
}

fn eval_cmp_implication(
    known_op: BinaryOp,
    known_rhs: u128,
    known_true: bool,
    query_op: BinaryOp,
    query_rhs: u128,
) -> Option<bool> {
    let eff_known = if known_true {
        known_op
    } else {
        negate_int_cmp(known_op)?
    };
    if known_rhs != query_rhs {
        return None;
    }
    if eff_known == query_op {
        Some(true)
    } else if negate_int_cmp(eff_known) == Some(query_op) {
        Some(false)
    } else {
        None
    }
}

fn extract_deref_field_load(
    func: &Func,
    interns: &Interns,
    cfg: &Cfg,
    prov_info: &FnProvInfo,
    param_defs: &[Option<(RBlockId, usize)>],
    mut v: ValueId,
) -> Option<(ValueId, TypeId, (RBlockId, usize), u32)> {
    let op_defs = &prov_info.op_defs;
    let mut visited: BTreeSet<ValueId> = BTreeSet::new();
    let (field_base, field_idx) = loop {
        if !visited.insert(v) || visited.len() > 12 {
            return None;
        }
        if let Some((bb, oi)) = op_defs.get(v.0 as usize).copied().flatten() {
            let kind = &func.blocks[bb].op(oi)?.kind;
            if let OpKind::Copy(x) | OpKind::Move(x) = kind {
                v = *x;
            } else if let OpKind::Field {
                base,
                variant: None,
                field,
            } = kind
            {
                break (*base, *field);
            } else {
                return None;
            }
        } else {
            v = single_pred_incoming_arg(func, cfg, param_defs, v)?;
        }
    };

    let mut cur = field_base;
    visited.clear();
    let (deref_site, deref_ptr) = loop {
        if !visited.insert(cur) || visited.len() > 12 {
            return None;
        }
        if prov_info
            .set_field_mutated
            .get(cur.0 as usize)
            .copied()
            .unwrap_or(true)
            || prov_info
                .val_addr_escaped
                .get(cur.0 as usize)
                .copied()
                .unwrap_or(true)
        {
            return None;
        }
        if let Some((bb, oi)) = op_defs.get(cur.0 as usize).copied().flatten() {
            let kind = &func.blocks[bb].op(oi)?.kind;
            if let OpKind::Copy(x) | OpKind::Move(x) = kind {
                cur = *x;
            } else if let OpKind::Deref(ptr) = kind {
                break ((bb, oi), *ptr);
            } else {
                return None;
            }
        } else {
            cur = single_pred_incoming_arg(func, cfg, param_defs, cur)?;
        }
    };

    let base_ptr = canonical_ptr_root(func, cfg, op_defs, param_defs, deref_ptr);
    let pointee_ty = func
        .ty(base_ptr)
        .and_then(|t| peel_ptr_pointee(&interns.types, t))?;
    let deref_pt = func
        .ty(deref_ptr)
        .and_then(|t| peel_ptr_pointee(&interns.types, t))?;
    if deref_pt != pointee_ty {
        return None;
    }
    Some((base_ptr, pointee_ty, deref_site, field_idx))
}

#[expect(
    clippy::too_many_arguments,
    reason = "extracts structural integer field comparison predicate from a normalized boolean SSA value"
)]
fn extract_structural_field_pred<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    func: &Func,
    interns: &Interns,
    cfg: &Cfg,
    prov_info: &FnProvInfo,
    param_defs: &[Option<(RBlockId, usize)>],
    bool_val: ValueId,
    expect_true: bool,
) -> Option<StructuralFieldPred> {
    let (bb, oi) = prov_info
        .op_defs
        .get(bool_val.0 as usize)
        .copied()
        .flatten()?;
    let OpKind::Binary { op, l, r, ty } = &func.blocks[bb].op(oi)?.kind else {
        return None;
    };
    let flipped_op = flip_cmp_op(*op)?;
    let Some(TypeKind::Integer { signed, width }) =
        value::kind(&interns.types, interns.types.peeled(*ty))
    else {
        return None;
    };
    if let (Some((base_ptr, pointee_ty, deref_site, field_idx)), Some(rhs_const)) = (
        extract_deref_field_load(func, interns, cfg, prov_info, param_defs, *l),
        eval_const_u128(
            cx,
            func,
            interns,
            cfg,
            &prov_info.op_defs,
            param_defs,
            *r,
            0,
        ),
    ) {
        return Some(StructuralFieldPred {
            base_ptr,
            pointee_ty,
            origin: PredOrigin::DerefSite(deref_site.0, deref_site.1),
            field_idx,
            int_ty: (*signed, *width),
            cmp_op: *op,
            rhs_const,
            expect_true,
        });
    }
    if let (Some((base_ptr, pointee_ty, deref_site, field_idx)), Some(rhs_const)) = (
        extract_deref_field_load(func, interns, cfg, prov_info, param_defs, *r),
        eval_const_u128(
            cx,
            func,
            interns,
            cfg,
            &prov_info.op_defs,
            param_defs,
            *l,
            0,
        ),
    ) {
        return Some(StructuralFieldPred {
            base_ptr,
            pointee_ty,
            origin: PredOrigin::DerefSite(deref_site.0, deref_site.1),
            field_idx,
            int_ty: (*signed, *width),
            cmp_op: flipped_op,
            rhs_const,
            expect_true,
        });
    }
    None
}

fn op_is_non_mutating_for_pred<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    interns: &Interns,
    op: &mires_jir_ssa::repr::Op,
    allowed_reborrow_val: Option<ValueId>,
) -> bool {
    match &op.kind {
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::Deref(_)
        | OpKind::SliceView { .. }
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::Assert { .. }
        | OpKind::VtableEq { .. } => true,
        OpKind::Drop { glue, .. } => matches!(glue, DropGlue::None),
        OpKind::BorrowView {
            root,
            path,
            mutable,
        } => {
            if !*mutable {
                true
            } else {
                matches!(root, Root::Value(_))
                    && path.as_slice() == [Proj::Deref]
                    && allowed_reborrow_val.is_some()
                    && op.result == allowed_reborrow_val
            }
        }
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if let RCallee::Direct { link_name, .. } = callee {
                args.is_empty()
                    && !is_intercepted_tier_a_call(
                        semantic,
                        callee,
                        interns,
                        cx.link_table,
                        cx.policy,
                    )
                    && interns
                        .str(*link_name)
                        .and_then(|s| eval_pure_const_0arg_callee(cx, s, 0))
                        .is_some()
            } else {
                false
            }
        }
        // Fail closed on mutating/address-taking/side-effecting ops.
        OpKind::SetField { .. }
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellStore { .. }
        | OpKind::RawView { .. }
        | OpKind::StoreThrough { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_) => false,
    }
}

/// Fail-closed check that every execution path from `origin` (a dominating `Deref` site or
/// function entry `bb0`) to `(end_bb, end_before_oi)` contains exclusively `is_allowed` ops and
/// never cycles back through `end_bb` without re-executing `origin`.
fn no_mutation_between(
    func: &Func,
    cfg: &Cfg,
    origin: PredOrigin,
    end_bb: RBlockId,
    end_before_oi: usize,
    is_allowed: impl Fn(&mires_jir_ssa::repr::Op) -> bool,
) -> bool {
    let (start_bb, start_after_oi) = match origin {
        PredOrigin::DerefSite(bb, oi) => (bb, Some(oi)),
        PredOrigin::EntryParam => (RBlockId(0), None),
    };
    if start_after_oi.is_none() && !cfg.preds[RBlockId(0)].is_empty() {
        return false;
    }
    if !cfg.doms.dominates(start_bb, end_bb) {
        return false;
    }
    if start_bb == end_bb {
        let lo = match start_after_oi {
            Some(oi) if oi < end_before_oi => oi + 1,
            Some(_) => return false,
            None => 0,
        };
        for op in func.blocks[start_bb]
            .all_ops()
            .skip(lo)
            .take(end_before_oi - lo)
        {
            if !is_allowed(op) {
                return false;
            }
        }
        return true;
    }
    for op in func.blocks[end_bb].all_ops().take(end_before_oi) {
        if !is_allowed(op) {
            return false;
        }
    }
    if cfg.preds[end_bb].is_empty() {
        return false;
    }
    let mut visited: BTreeSet<RBlockId> = BTreeSet::new();
    let mut work: Vec<RBlockId> = Vec::new();
    for &p in &cfg.preds[end_bb] {
        if p == end_bb {
            return false;
        }
        if visited.insert(p) {
            work.push(p);
        }
    }
    while let Some(b) = work.pop() {
        if b == end_bb {
            return false;
        }
        if b == start_bb {
            let lo = start_after_oi.map_or(0, |oi| oi + 1);
            for op in func.blocks[b].all_ops().skip(lo) {
                if !is_allowed(op) {
                    return false;
                }
            }
            continue;
        }
        for op in func.blocks[b].all_ops() {
            if !is_allowed(op) {
                return false;
            }
        }
        if cfg.preds[b].is_empty() {
            return false;
        }
        for &p in &cfg.preds[b] {
            if p == end_bb {
                return false;
            }
            if visited.insert(p) {
                work.push(p);
            }
        }
    }
    true
}

struct FnRefineState<'a> {
    func: &'a Func,
    interns: &'a Interns,
    prov_info: &'a FnProvInfo,
    cfg: &'a Cfg,
    param_defs: &'a [Option<(RBlockId, usize)>],
    val_prov: &'a [PtrProv],
    known_bool: BTreeMap<ValueId, bool>,
    structural_preds: Vec<StructuralFieldPred>,
    reachable_filter: Option<&'a BTreeSet<RBlockId>>,
}

impl<'a> FnRefineState<'a> {
    fn bool_fact_contradicts<F: std::borrow::Borrow<Func>>(
        &self,
        cx: &RefineCx<'_, F>,
        bv: ValueId,
        expect: bool,
    ) -> bool {
        if self.known_bool.get(&bv) == Some(&!expect) {
            return true;
        }
        if self.structural_preds.is_empty() {
            return false;
        }
        let Some(q) = extract_structural_field_pred(
            cx,
            self.func,
            self.interns,
            self.cfg,
            self.prov_info,
            self.param_defs,
            bv,
            true,
        ) else {
            return false;
        };
        let PredOrigin::DerefSite(q_bb, q_oi) = q.origin else {
            return false;
        };
        let q_deref_ptr =
            if let Some(OpKind::Deref(ptr)) = self.func.blocks[q_bb].op(q_oi).map(|o| &o.kind) {
                Some(*ptr)
            } else {
                None
            };
        for sp in &self.structural_preds {
            if q.base_ptr != sp.base_ptr
                || q.pointee_ty != sp.pointee_ty
                || q.field_idx != sp.field_idx
                || q.int_ty != sp.int_ty
            {
                continue;
            }
            if eval_cmp_implication(
                sp.cmp_op,
                sp.rhs_const,
                sp.expect_true,
                q.cmp_op,
                q.rhs_const,
            ) != Some(!expect)
            {
                continue;
            }
            if sp.origin == q.origin {
                return true;
            }
            if no_mutation_between(self.func, self.cfg, sp.origin, q_bb, q_oi, |o| {
                op_is_non_mutating_for_pred(cx, self.interns, o, q_deref_ptr)
            }) {
                return true;
            }
            if let PredOrigin::DerefSite(sp_bb, sp_oi) = sp.origin {
                let sp_deref_ptr = if let Some(OpKind::Deref(ptr)) =
                    self.func.blocks[sp_bb].op(sp_oi).map(|o| &o.kind)
                {
                    Some(*ptr)
                } else {
                    None
                };
                if no_mutation_between(self.func, self.cfg, q.origin, sp_bb, sp_oi, |o| {
                    op_is_non_mutating_for_pred(cx, self.interns, o, sp_deref_ptr)
                }) {
                    return true;
                }
            }
        }
        false
    }

    fn edge_infeasible<F: std::borrow::Borrow<Func>>(
        &self,
        cx: &RefineCx<'_, F>,
        pred: RBlockId,
        join_blk: RBlockId,
    ) -> bool {
        if self.reachable_filter.is_some_and(|rf| !rf.contains(&pred)) {
            return true;
        }
        // A loop backedge (`join_blk` dominates `pred`) carries values from an earlier iteration
        // than predicates holding at `sink_blk`; never prune backedges using current-iteration facts.
        if self.cfg.doms.dominates(join_blk, pred) {
            return false;
        }
        let op_defs = &self.prov_info.op_defs;
        if let Some((bv, expect)) = edge_bool_fact_fn(
            cx,
            self.func,
            self.interns,
            self.cfg,
            op_defs,
            self.param_defs,
            pred,
            join_blk,
        ) {
            if self.bool_fact_contradicts(cx, bv, expect) {
                return true;
            }
        }
        let mut b = pred;
        while b != RBlockId(0) {
            if self.cfg.preds[b].len() == 1 {
                let p = self.cfg.preds[b][0];
                if let Some((bv, expect)) = edge_bool_fact_fn(
                    cx,
                    self.func,
                    self.interns,
                    self.cfg,
                    op_defs,
                    self.param_defs,
                    p,
                    b,
                ) {
                    if self.bool_fact_contradicts(cx, bv, expect) {
                        return true;
                    }
                }
            }
            let Some(idom) = self.cfg.doms.idom[b] else {
                break;
            };
            if idom == b {
                break;
            }
            b = idom;
        }
        false
    }
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "bounded inter-procedural predicate-correlated callee return refinement"
)]
fn refine_direct_call_with_preds<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    st: &FnRefineState<'_>,
    sink_blk: RBlockId,
    call_bb: RBlockId,
    call_oi: usize,
    callee_name: &str,
    args: &[ValueId],
    proj_tuple_elem: Option<u32>,
    depth: u8,
    call_depth: u8,
) -> Option<PtrProv> {
    if call_depth >= MAX_REFINE_CALL_DEPTH || st.structural_preds.is_empty() {
        return None;
    }
    let callee_item = cx.link_table.get(callee_name)?;
    let callee_interns = callee_item.jir.interns()?;
    let callee_func: &Func = cx.funcs.get(callee_name)?.as_ref().ok()?.borrow();
    let callee_prov_info = cx.prov_info_map.get(callee_name)?;
    let callee_val_prov = cx.val_prov_map.get(callee_name)?;

    // Map caller structural predicates whose base pointer matches an argument and is provably
    // unmutated between the field load (or entry) and the call site.
    let mut callee_entry_preds: Vec<StructuralFieldPred> = Vec::new();
    for sp in &st.structural_preds {
        for (arg_idx, &arg) in args.iter().enumerate() {
            let arg_root =
                canonical_ptr_root(st.func, st.cfg, &st.prov_info.op_defs, st.param_defs, arg);
            if arg_root != sp.base_ptr {
                continue;
            }
            let Some(&callee_param) = callee_func.params().get(arg_idx) else {
                continue;
            };
            let callee_pt = callee_func
                .ty(callee_param)
                .and_then(|t| peel_ptr_pointee(&callee_interns.types, t));
            if callee_pt != Some(sp.pointee_ty) {
                continue;
            }
            if !no_mutation_between(st.func, st.cfg, sp.origin, call_bb, call_oi, |o| {
                op_is_non_mutating_for_pred(cx, st.interns, o, Some(arg))
            }) {
                continue;
            }
            callee_entry_preds.push(StructuralFieldPred {
                base_ptr: callee_param,
                pointee_ty: sp.pointee_ty,
                origin: PredOrigin::EntryParam,
                field_idx: sp.field_idx,
                int_ty: sp.int_ty,
                cmp_op: sp.cmp_op,
                rhs_const: sp.rhs_const,
                expect_true: sp.expect_true,
            });
        }
    }
    if callee_entry_preds.is_empty() {
        return None;
    }

    let callee_cfg = Cfg::of(callee_func);
    let callee_param_defs = build_param_defs(callee_func);
    let mut callee_known_bool: BTreeMap<ValueId, bool> = BTreeMap::new();
    let mut has_forwarding_call = false;

    for &cb_id in &callee_prov_info.rpo_blocks {
        let Some(cblock) = callee_func.blocks.get(cb_id) else {
            continue;
        };
        for cop in cblock.all_ops() {
            if let OpKind::Binary { .. } = &cop.kind {
                let Some(res) = cop.result else { continue };
                let Some(q) = extract_structural_field_pred(
                    cx,
                    callee_func,
                    callee_interns,
                    &callee_cfg,
                    callee_prov_info,
                    &callee_param_defs,
                    res,
                    true,
                ) else {
                    continue;
                };
                let PredOrigin::DerefSite(dbb, doi) = q.origin else {
                    continue;
                };
                for mp in &callee_entry_preds {
                    if q.base_ptr == mp.base_ptr
                        && q.pointee_ty == mp.pointee_ty
                        && q.field_idx == mp.field_idx
                        && q.int_ty == mp.int_ty
                    {
                        if let Some(implied) = eval_cmp_implication(
                            mp.cmp_op,
                            mp.rhs_const,
                            mp.expect_true,
                            q.cmp_op,
                            q.rhs_const,
                        ) {
                            if no_mutation_between(
                                callee_func,
                                &callee_cfg,
                                PredOrigin::EntryParam,
                                dbb,
                                doi,
                                |o| op_is_non_mutating_for_pred(cx, callee_interns, o, None),
                            ) {
                                callee_known_bool.entry(res).or_insert(implied);
                                break;
                            }
                        }
                    }
                }
            } else if let OpKind::Call {
                callee: callee @ RCallee::Direct { .. },
                args: cargs,
                semantic,
                ..
            } = &cop.kind
            {
                if call_depth + 1 < MAX_REFINE_CALL_DEPTH
                    && !has_forwarding_call
                    && !is_intercepted_tier_a_call(
                        semantic,
                        callee,
                        callee_interns,
                        cx.link_table,
                        cx.policy,
                    )
                {
                    for &ca in cargs {
                        let root = canonical_ptr_root(
                            callee_func,
                            &callee_cfg,
                            &callee_prov_info.op_defs,
                            &callee_param_defs,
                            ca,
                        );
                        if callee_entry_preds.iter().any(|mp| mp.base_ptr == root) {
                            has_forwarding_call = true;
                            break;
                        }
                    }
                }
            }
        }
    }
    if callee_known_bool.is_empty() && !has_forwarding_call {
        return None;
    }

    // Filter the callee's CFG by skipping any boolean switch edge contradicting `callee_known_bool`.
    let mut callee_reachable: BTreeSet<RBlockId> = BTreeSet::new();
    let mut bfs: VecDeque<RBlockId> = VecDeque::new();
    callee_reachable.insert(RBlockId(0));
    bfs.push_back(RBlockId(0));
    while let Some(b) = bfs.pop_front() {
        let Some(block) = callee_func.blocks.get(b) else {
            continue;
        };
        if let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } = &block.term
        {
            if matches!(
                value::kind(
                    &callee_interns.types,
                    callee_interns.types.peeled(*scrut_ty)
                ),
                Some(TypeKind::Bool)
            ) {
                let (norm_v, expect_true) = normalize_bool_val(
                    cx,
                    callee_func,
                    callee_interns,
                    &callee_cfg,
                    &callee_prov_info.op_defs,
                    &callee_param_defs,
                    *scrut,
                    true,
                );
                if let Some(&known_val) = callee_known_bool.get(&norm_v) {
                    let scrut_val = u128::from(known_val == expect_true);
                    let target = cases
                        .iter()
                        .find(|c| c.value == scrut_val)
                        .map_or(default.block, |c| c.target.block);
                    if callee_reachable.insert(target) {
                        bfs.push_back(target);
                    }
                    continue;
                }
            }
        }
        for (target, _) in block.term.edges() {
            if callee_reachable.insert(target) {
                bfs.push_back(target);
            }
        }
    }

    let mut acc = PtrProv::bottom();
    for &ret_blk in &callee_reachable {
        let Some(block) = callee_func.blocks.get(ret_blk) else {
            continue;
        };
        let RTerm::Return(ret_opt) = &block.term else {
            continue;
        };
        match ret_opt {
            None => {
                acc.join(&PtrProv::const_or_dangling());
            }
            Some(ret_v) => {
                let mut ret_known_bool = callee_known_bool.clone();
                let mut cur_b = ret_blk;
                while cur_b != RBlockId(0) {
                    if callee_cfg.preds[cur_b].len() == 1 {
                        let pred = callee_cfg.preds[cur_b][0];
                        if let Some((bv, expect)) = edge_bool_fact_fn(
                            cx,
                            callee_func,
                            callee_interns,
                            &callee_cfg,
                            &callee_prov_info.op_defs,
                            &callee_param_defs,
                            pred,
                            cur_b,
                        ) {
                            ret_known_bool.entry(bv).or_insert(expect);
                        }
                    }
                    let Some(idom) = callee_cfg.doms.idom[cur_b] else {
                        break;
                    };
                    if idom == cur_b {
                        break;
                    }
                    cur_b = idom;
                }
                let mut ret_preds = callee_entry_preds.clone();
                for (&bv, &expect) in &ret_known_bool {
                    if let Some(sp) = extract_structural_field_pred(
                        cx,
                        callee_func,
                        callee_interns,
                        &callee_cfg,
                        callee_prov_info,
                        &callee_param_defs,
                        bv,
                        expect,
                    ) {
                        ret_preds.push(sp);
                    }
                }
                let callee_state = FnRefineState {
                    func: callee_func,
                    interns: callee_interns,
                    prov_info: callee_prov_info,
                    cfg: &callee_cfg,
                    param_defs: &callee_param_defs,
                    val_prov: callee_val_prov,
                    known_bool: ret_known_bool,
                    structural_preds: ret_preds,
                    reachable_filter: Some(&callee_reachable),
                };
                let callee_ret = resolve_val(
                    cx,
                    &callee_state,
                    ret_blk,
                    *ret_v,
                    proj_tuple_elem,
                    0,
                    call_depth + 1,
                );
                let mapped = match callee_ret {
                    PtrProv::Top => PtrProv::Top,
                    PtrProv::Finite(known) => {
                        let mut out = PtrProv::Finite(KnownProv {
                            raw_alloc: known.raw_alloc,
                            const_or_dangling: known.const_or_dangling,
                            no_prov_dangling: known.no_prov_dangling,
                            scaled_top: known.scaled_top,
                            fields: known.fields,
                            scaled_fields: known.scaled_fields,
                            params: 0,
                            scaled_params: 0,
                        });
                        let mut mask = known.params;
                        while mask != 0 {
                            let idx = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            if let Some(&arg) = args.get(idx) {
                                let ap =
                                    resolve_val(cx, st, sink_blk, arg, None, depth + 1, call_depth);
                                out.join(&ap);
                            } else {
                                out.join(&PtrProv::Top);
                            }
                        }
                        let mut smask = known.scaled_params;
                        while smask != 0 {
                            let idx = smask.trailing_zeros() as usize;
                            smask &= smask - 1;
                            if let Some(&arg) = args.get(idx) {
                                let ap =
                                    resolve_val(cx, st, sink_blk, arg, None, depth + 1, call_depth);
                                out.join(&PtrProv::scaled_from(&ap));
                            } else {
                                out.join(&PtrProv::scaled_from(&PtrProv::Top));
                            }
                        }
                        out
                    }
                };
                acc.join(&mapped);
            }
        }
    }
    Some(acc)
}

#[expect(
    clippy::too_many_lines,
    reason = "recursive bounded value provenance refinement across SSA ops, phis, and predicate-correlated calls"
)]
fn resolve_val<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    st: &FnRefineState<'_>,
    sink_blk: RBlockId,
    v: ValueId,
    proj_tuple_elem: Option<u32>,
    depth: u8,
    call_depth: u8,
) -> PtrProv {
    let cur = &st.val_prov[v.0 as usize];
    let fallback = || match proj_tuple_elem {
        Some(elem) => refine_prov_tuple_elem(cur, elem),
        None => cur.clone(),
    };
    let needs_refine =
        matches!(cur, PtrProv::Top) || matches!(cur, PtrProv::Finite(known) if known.scaled_top);
    if (!needs_refine && proj_tuple_elem.is_none()) || depth >= 12 {
        return fallback();
    }
    let types = &st.interns.types;
    if let Some((join_blk, pos)) = st.param_defs[v.0 as usize] {
        if join_blk != RBlockId(0) && st.cfg.doms.dominates(join_blk, sink_blk) {
            let is_single_pred =
                st.cfg.preds[join_blk].len() == 1 && st.cfg.preds[join_blk][0] != join_blk;
            let mut filtered_any = false;
            let mut acc = PtrProv::bottom();
            for &pred in &st.cfg.preds[join_blk] {
                if st.edge_infeasible(cx, pred, join_blk) {
                    filtered_any = true;
                    continue;
                }
                if st.cfg.doms.dominates(join_blk, pred) {
                    acc = PtrProv::Top;
                    continue;
                }
                let mut edge_hits = 0usize;
                let mut check_target = |t: &mires_jir_ssa::repr::BlockTarget| {
                    if t.block == join_blk {
                        edge_hits += 1;
                        if let Some(&arg) = t.args.get(pos) {
                            let ap = resolve_val(
                                cx,
                                st,
                                sink_blk,
                                arg,
                                proj_tuple_elem,
                                depth + 1,
                                call_depth,
                            );
                            acc.join(&ap);
                        } else {
                            acc = PtrProv::Top;
                        }
                    }
                };
                match &st.func.blocks[pred].term {
                    RTerm::Goto(t) => check_target(t),
                    RTerm::Switch { cases, default, .. } => {
                        for c in cases {
                            check_target(&c.target);
                        }
                        check_target(default);
                    }
                    RTerm::Invoke { normal, unwind, .. } => {
                        check_target(normal);
                        check_target(unwind);
                    }
                    RTerm::Return(_) | RTerm::Unreachable | RTerm::Throw(_) => {}
                }
                if edge_hits == 0 {
                    acc = PtrProv::Top;
                }
            }
            if filtered_any || is_single_pred {
                return acc;
            }
        }
        return fallback();
    }
    let Some((bb, oi)) = st.prov_info.op_defs[v.0 as usize] else {
        return fallback();
    };
    let Some(op) = st.func.blocks[bb].op(oi) else {
        return fallback();
    };
    match &op.kind {
        OpKind::Copy(x) | OpKind::Move(x) => {
            resolve_val(cx, st, sink_blk, *x, proj_tuple_elem, depth + 1, call_depth)
        }
        OpKind::SliceView { ptr: x, .. } => {
            if proj_tuple_elem.is_none() {
                resolve_val(cx, st, sink_blk, *x, None, depth + 1, call_depth)
            } else {
                fallback()
            }
        }
        OpKind::Binary { op: bop, l: x, .. } => {
            if *bop == BinaryOp::Offset && proj_tuple_elem.is_none() {
                resolve_val(cx, st, sink_blk, *x, None, depth + 1, call_depth)
            } else {
                fallback()
            }
        }
        OpKind::Deref(ptr) => {
            if let Some(af) = st.prov_info.view_field[ptr.0 as usize] {
                let p = PtrProv::field(af);
                return match proj_tuple_elem {
                    Some(elem) => refine_prov_tuple_elem(&p, elem),
                    None => p,
                };
            }
            // Correlated phi of field-view pointers (e.g. `if spilled { &self.data.heap.0 } else { ... }`).
            if let Some((join_blk, pos)) = st.param_defs[ptr.0 as usize] {
                if join_blk != RBlockId(0) && st.cfg.doms.dominates(join_blk, sink_blk) {
                    let mut filtered_any = false;
                    let mut acc = PtrProv::bottom();
                    for &pred in &st.cfg.preds[join_blk] {
                        if st.edge_infeasible(cx, pred, join_blk) {
                            filtered_any = true;
                            continue;
                        }
                        if st.cfg.doms.dominates(join_blk, pred) {
                            acc = PtrProv::Top;
                            continue;
                        }
                        let mut edge_hits = 0usize;
                        let mut check_target = |t: &mires_jir_ssa::repr::BlockTarget| {
                            if t.block == join_blk {
                                edge_hits += 1;
                                if let Some(&arg) = t.args.get(pos) {
                                    let ap =
                                        if let Some(af) = st.prov_info.view_field[arg.0 as usize] {
                                            let p = PtrProv::field(af);
                                            match proj_tuple_elem {
                                                Some(elem) => refine_prov_tuple_elem(&p, elem),
                                                None => p,
                                            }
                                        } else {
                                            PtrProv::Top
                                        };
                                    acc.join(&ap);
                                } else {
                                    acc = PtrProv::Top;
                                }
                            }
                        };
                        match &st.func.blocks[pred].term {
                            RTerm::Goto(t) => check_target(t),
                            RTerm::Switch { cases, default, .. } => {
                                for c in cases {
                                    check_target(&c.target);
                                }
                                check_target(default);
                            }
                            RTerm::Invoke { normal, unwind, .. } => {
                                check_target(normal);
                                check_target(unwind);
                            }
                            RTerm::Return(_) | RTerm::Unreachable | RTerm::Throw(_) => {}
                        }
                        if edge_hits == 0 {
                            acc = PtrProv::Top;
                        }
                    }
                    if filtered_any {
                        return acc;
                    }
                }
            }
            fallback()
        }
        OpKind::Cast {
            kind,
            v: x,
            from,
            to,
            ..
        } => {
            if proj_tuple_elem.is_some() {
                return fallback();
            }
            if is_wide_to_byte_scale_cast(types, cx.pod_flat, *kind, *from, *to) {
                let inner = resolve_val(cx, st, sink_blk, *x, None, depth + 1, call_depth);
                PtrProv::scaled_from(&inner)
            } else if matches!(kind, CastKind::PtrToPtr | CastKind::PointerCoercion)
                || (*kind == CastKind::Transmute
                    && peel_ptr_pointee(types, *from).is_some()
                    && peel_ptr_pointee(types, *to).is_some())
            {
                resolve_val(cx, st, sink_blk, *x, None, depth + 1, call_depth)
            } else if *kind == CastKind::Transmute
                && is_fieldless_enum_to_thin_raw_ptr(types, *from, *to)
            {
                PtrProv::no_prov_dangling()
            } else {
                fallback()
            }
        }
        OpKind::Aggregate {
            ty,
            active_field,
            fields,
            ..
        } => {
            if let Some(elem) = proj_tuple_elem {
                if active_field.is_none()
                    && !st
                        .prov_info
                        .set_field_mutated
                        .get(v.0 as usize)
                        .copied()
                        .unwrap_or(true)
                    && matches!(
                        value::kind(types, types.peeled(*ty)),
                        Some(TypeKind::Tuple(_))
                    )
                {
                    return match fields.get(elem as usize) {
                        Some(&f) => resolve_val(cx, st, sink_blk, f, None, depth + 1, call_depth),
                        None => PtrProv::Top,
                    };
                }
                fallback()
            } else if is_single_field_wrapper(types, *ty) {
                let mut acc = PtrProv::bottom();
                for &f in fields {
                    if st.func.ty(f).is_none_or(|t| !types.is_zst(t)) {
                        let fp = resolve_val(cx, st, sink_blk, f, None, depth + 1, call_depth);
                        acc.join(&fp);
                    }
                }
                acc
            } else {
                fallback()
            }
        }
        OpKind::Field {
            base,
            variant,
            field,
        } => {
            if proj_tuple_elem.is_some() {
                return fallback();
            }
            if let Some(bt) = st.func.ty(*base) {
                if variant.is_none() && is_single_field_wrapper(types, bt) {
                    return resolve_val(cx, st, sink_blk, *base, None, depth + 1, call_depth);
                }
                if let Some((target, is_single)) = adt_target_and_single_field(types, bt, *variant)
                {
                    if is_single {
                        return resolve_val(cx, st, sink_blk, *base, None, depth + 1, call_depth);
                    }
                    if matches!(target, AdtTarget::Enum(_)) {
                        if let Some(f_val) = trace_immutable_aggregate_field(
                            st.func,
                            st.prov_info,
                            *base,
                            *variant,
                            *field,
                        ) {
                            return resolve_val(
                                cx,
                                st,
                                sink_blk,
                                f_val,
                                None,
                                depth + 1,
                                call_depth,
                            );
                        }
                    }
                }
                if variant.is_none()
                    && types.peeled(bt) == bt
                    && matches!(value::kind(types, bt), Some(TypeKind::Tuple(_)))
                {
                    return resolve_val(
                        cx,
                        st,
                        sink_blk,
                        *base,
                        Some(*field),
                        depth + 1,
                        call_depth,
                    );
                }
            }
            fallback()
        }
        OpKind::Intrinsic { name, args, .. } => {
            if proj_tuple_elem.is_none()
                && matches!(
                    st.interns.str(*name),
                    Some("offset" | "arith_offset" | "ptr_mask")
                )
            {
                args.first().map_or_else(fallback, |&a| {
                    resolve_val(cx, st, sink_blk, a, None, depth + 1, call_depth)
                })
            } else {
                fallback()
            }
        }
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if let RCallee::Direct { link_name, .. } = callee {
                if !is_intercepted_tier_a_call(
                    semantic,
                    callee,
                    st.interns,
                    cx.link_table,
                    cx.policy,
                ) {
                    if let Some(cname) = st.interns.str(*link_name) {
                        if let Some(refined) = refine_direct_call_with_preds(
                            cx,
                            st,
                            sink_blk,
                            bb,
                            oi,
                            cname,
                            args,
                            proj_tuple_elem,
                            depth,
                            call_depth,
                        ) {
                            return refined;
                        }
                    }
                }
            }
            fallback()
        }
        // Any other op falls back conservatively to the flow-insensitive provenance.
        OpKind::Const(_)
        | OpKind::Repeat { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::StoreThrough { .. }
        | OpKind::Unary { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::VtableEq { .. } => fallback(),
    }
}

/// Path-sensitive correlated-branch refinement for `dealloc`/`realloc` sinks: when a value has
/// `Top` (or `scaled_top`) flow-insensitive provenance because it passed through a merge block
/// split on a boolean `Switch(b)` (e.g. `SmallVec`'s `if spilled { heap_ptr } else { inline_ptr }`)
/// or a predicate-correlated direct callee (e.g. `SmallVec::triple_mut`), and the sink block
/// `sink_blk` is dominated by a correlated `Switch` on `b` or `!b` that makes the non-heap
/// predecessor provably infeasible along every path to `sink_blk`, evaluates `val` using only the
/// feasible incoming edge(s).
fn refine_dealloc_prov_at_block<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    func: &Func,
    interns: &Interns,
    prov_info: &FnProvInfo,
    sink_blk: RBlockId,
    val: ValueId,
    val_prov: &[PtrProv],
) -> PtrProv {
    let base = &val_prov[val.0 as usize];
    let needs_refine =
        matches!(base, PtrProv::Top) || matches!(base, PtrProv::Finite(known) if known.scaled_top);
    if !needs_refine {
        return base.clone();
    }
    let cfg = Cfg::of(func);
    let param_defs = build_param_defs(func);

    // Collect every dominating boolean switch constraint holding on all paths to `sink_blk`.
    let mut known_bool: BTreeMap<ValueId, bool> = BTreeMap::new();
    let mut cur_b = sink_blk;
    while cur_b != RBlockId(0) {
        if cfg.preds[cur_b].len() == 1 {
            let pred = cfg.preds[cur_b][0];
            if let Some((bv, expect)) = edge_bool_fact_fn(
                cx,
                func,
                interns,
                &cfg,
                &prov_info.op_defs,
                &param_defs,
                pred,
                cur_b,
            ) {
                known_bool.entry(bv).or_insert(expect);
            }
        }
        let Some(idom) = cfg.doms.idom[cur_b] else {
            break;
        };
        if idom == cur_b {
            break;
        }
        cur_b = idom;
    }
    if known_bool.is_empty() {
        return base.clone();
    }

    let mut structural_preds: Vec<StructuralFieldPred> = Vec::new();
    for (&bv, &expect) in &known_bool {
        if let Some(sp) = extract_structural_field_pred(
            cx,
            func,
            interns,
            &cfg,
            prov_info,
            &param_defs,
            bv,
            expect,
        ) {
            structural_preds.push(sp);
        }
    }

    let st = FnRefineState {
        func,
        interns,
        prov_info,
        cfg: &cfg,
        param_defs: &param_defs,
        val_prov,
        known_bool,
        structural_preds,
        reachable_filter: None,
    };
    resolve_val(cx, &st, sink_blk, val, None, 0, 0)
}

/// Whether a pointer cast `from_pt -> to_pt` is a layout-preserving structural coercion
/// (array/slice element decay/unsize, `dyn Trait` unsizing, or offset-0 struct prefix) that
/// cannot forge or alias an isolated raw-alloc ADT `def`.
fn is_structural_same_element_cast(
    table: &TypeTable,
    from_pt: TypeId,
    to_pt: TypeId,
    to_ty: TypeId,
    def: AdtTarget,
) -> bool {
    let f = table.peeled(from_pt);
    let t = table.peeled(to_pt);
    if f == t || target_is_dynamic(table, to_ty) {
        return true;
    }
    let kf = value::kind(table, f);
    let kt = value::kind(table, t);
    if let (Some(TypeKind::Array { element: e1, .. }), Some(TypeKind::Slice(e2))) = (kf, kt) {
        if table.peeled(*e1) == table.peeled(*e2) {
            return true;
        }
    }
    if let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) = kf {
        if table.peeled(*element) == t {
            return true;
        }
    }
    if let Some(TypeKind::Array { element, .. }) = kt {
        if table.peeled(*element) == f {
            return true;
        }
    }
    // Same-ADT struct whose fields match 1:1 after peeling transparent wrappers
    // (e.g. `ArcInner<MaybeUninit<T>>` <-> `ArcInner<T>` in `Arc::new_cyclic_in`, or
    // `RcInner<MaybeUninit<T>>` <-> `RcInner<T>`).
    if let (
        Some(TypeKind::Adt {
            def: def_f,
            kind: AdtKind::Struct { fields: ff, .. },
            ..
        }),
        Some(TypeKind::Adt {
            def: def_t,
            kind: AdtKind::Struct { fields: ft, .. },
            ..
        }),
    ) = (kf, kt)
    {
        if def_f == def_t
            && ff.len() == ft.len()
            && ff.iter().zip(ft.iter()).all(|(a, b)| {
                a.key == b.key && a.offset == b.offset && table.peeled(a.ty) == table.peeled(b.ty)
            })
        {
            return true;
        }
    }
    // Offset-0 struct prefix (`InternalNode { data: LeafNode, .. } <-> LeafNode`).
    if let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = value::kind(table, f)
    {
        if fields
            .iter()
            .any(|fld| fld.offset == 0 && table.peeled(fld.ty) == t)
        {
            return true;
        }
    }
    if let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = value::kind(table, t)
    {
        let has_offset0 = fields
            .iter()
            .any(|fld| fld.offset == 0 && table.peeled(fld.ty) == f);
        if has_offset0
            && fields
                .iter()
                .filter(|fld| !(fld.offset == 0 && table.peeled(fld.ty) == f))
                .all(|fld| !ty_contains_adt_by_value(table, fld.ty, def))
        {
            return true;
        }
    }
    false
}

/// Result of verifying whether a `*mut T -> *mut u8` / `*mut ()` cast result (or direct-callee
/// parameter receiving it) only flows into non-mutating dealloc / comparison sinks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NonMutatingCastFlow {
    /// Only reaches non-mutating dealloc / comparison sinks and never flows to `Return`.
    SinkOnly,
    /// Never dereferences, mutates, or escapes memory, but may flow to the function's `Return`.
    MayReturn,
    /// May read/write memory, escape to an unverified call/term, or exceed recursion depth.
    Escapes,
}

const MAX_DEALLOC_FLOW_DEPTH: u8 = 4;

struct DeallocFlowCx<'a, F> {
    link_table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    prov_info_map: &'a BTreeMap<JsName, FnProvInfo>,
    policy: InterceptedOpPolicy,
}

/// Verifies whether `start` (the result of casting `*mut T -> *mut u8` / `*mut ()`, or a callee
/// parameter receiving it at `depth > 0`) is NEVER written through, dereferenced, or escaped —
/// only forwarded through pure pointer wrappers (`Unique`/`NonNull`/`From::from`) to
/// `TypedDealloc*` / `__rust_dealloc` / `ManagedDealloc::deallocate_managed` or pure comparisons.
#[expect(
    clippy::too_many_lines,
    reason = "bounded inter-procedural worklist verifier over all non-mutating pointer-forwarding ops"
)]
fn classify_non_mutating_dealloc_flow<F: std::borrow::Borrow<Func>>(
    cx: &DeallocFlowCx<'_, F>,
    func: &Func,
    reached: &[RBlockId],
    interns: &Interns,
    start: ValueId,
    depth: u8,
    allow_expose: bool,
) -> NonMutatingCastFlow {
    if depth > MAX_DEALLOC_FLOW_DEPTH {
        return NonMutatingCastFlow::Escapes;
    }
    let table = &interns.types;
    let mut cell_addr_taken = vec![false; func.cells.len()];
    for &b_id in reached {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            if let OpKind::BorrowView {
                root: Root::Cell(c),
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                ..
            } = &op.kind
            {
                cell_addr_taken[c.0 as usize] = true;
            } else if let OpKind::Drop {
                root: Root::Cell(c),
                glue,
                ..
            } = &op.kind
            {
                if !matches!(glue, DropGlue::None) {
                    cell_addr_taken[c.0 as usize] = true;
                }
            }
        }
    }

    let mut tracked: BTreeSet<ValueId> = BTreeSet::new();
    let mut queue: VecDeque<ValueId> = VecDeque::new();
    tracked.insert(start);
    queue.push_back(start);

    let mut tracked_cells: BTreeSet<CellId> = BTreeSet::new();
    let mut may_return = false;

    while let Some(cur) = queue.pop_front() {
        for &b_id in reached {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            // Follow SSA block-parameter edges (`Goto`/`Switch`/`Invoke` normal/unwind args);
            // allow `Return` only for `depth > 0` (caller then keeps tracking `call.result`),
            // and reject `Throw` escapes or `Switch` scrutinee uses.
            let mut escapes_term = false;
            match &block.term {
                RTerm::Return(Some(v)) => {
                    if *v == cur {
                        if depth == 0 {
                            escapes_term = true;
                        } else {
                            may_return = true;
                        }
                    }
                }
                RTerm::Throw(Some(v)) => {
                    if *v == cur {
                        escapes_term = true;
                    }
                }
                RTerm::Switch { scrut, .. } => {
                    if *scrut == cur {
                        escapes_term = true;
                    } else {
                        for (target, edge_args) in block.term.edges() {
                            if let Some(tblock) = func.blocks.get(target) {
                                for (param, arg) in tblock.params.iter().zip(edge_args) {
                                    if *arg == cur && tracked.insert(*param) {
                                        queue.push_back(*param);
                                    }
                                }
                            }
                        }
                    }
                }
                RTerm::Goto(_) | RTerm::Invoke { .. } => {
                    for (target, edge_args) in block.term.edges() {
                        if let Some(tblock) = func.blocks.get(target) {
                            for (param, arg) in tblock.params.iter().zip(edge_args) {
                                if *arg == cur && tracked.insert(*param) {
                                    queue.push_back(*param);
                                }
                            }
                        }
                    }
                }
                RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
            }
            if escapes_term {
                return NonMutatingCastFlow::Escapes;
            }
            for op in block.all_ops() {
                if !op.kind.uses().contains(&cur) {
                    continue;
                }
                let ok = match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        if *v != cur || cell_addr_taken[cell.0 as usize] {
                            false
                        } else {
                            if tracked_cells.insert(*cell) {
                                for &cb_id in reached {
                                    if let Some(cblock) = func.blocks.get(cb_id) {
                                        for cop in cblock.all_ops() {
                                            if let OpKind::CellLoad(c) = &cop.kind {
                                                if *c == *cell {
                                                    if let Some(res) = cop.result {
                                                        if tracked.insert(res) {
                                                            queue.push_back(res);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            true
                        }
                    }
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        if let Some(res) = op.result {
                            if tracked.insert(res) {
                                queue.push_back(res);
                            }
                        }
                        true
                    }
                    OpKind::Aggregate { ty, fields, .. } => {
                        if is_single_field_wrapper(table, *ty) {
                            if let Some(res) = op.result {
                                if tracked.insert(res) {
                                    queue.push_back(res);
                                }
                            }
                            true
                        } else if let Some(agg) = op.result {
                            // Allow packing into a local tuple/struct (e.g. `Weak::into_raw_with_allocator`'s
                            // `(ptr, alloc)`) when the aggregate itself never escapes and is only projected
                            // via `Field` or trivially dropped; propagate tracking only to fields holding `cur`.
                            let mut agg_ok = true;
                            let mut projected_uses: Vec<ValueId> = Vec::new();
                            for &ab_id in reached {
                                let Some(ablock) = func.blocks.get(ab_id) else {
                                    continue;
                                };
                                match &ablock.term {
                                    RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                                        if *v == agg {
                                            agg_ok = false;
                                            break;
                                        }
                                    }
                                    RTerm::Switch { scrut, .. } => {
                                        if *scrut == agg
                                            || ablock
                                                .term
                                                .edges()
                                                .into_iter()
                                                .any(|(_, eargs)| eargs.contains(&agg))
                                        {
                                            agg_ok = false;
                                            break;
                                        }
                                    }
                                    RTerm::Goto(_) | RTerm::Invoke { .. } => {
                                        if ablock
                                            .term
                                            .edges()
                                            .into_iter()
                                            .any(|(_, eargs)| eargs.contains(&agg))
                                        {
                                            agg_ok = false;
                                            break;
                                        }
                                    }
                                    RTerm::Return(None)
                                    | RTerm::Throw(None)
                                    | RTerm::Unreachable => {}
                                }
                                for aop in ablock.all_ops() {
                                    if !aop.kind.uses().contains(&agg) {
                                        continue;
                                    }
                                    match &aop.kind {
                                        OpKind::Drop { glue, .. } => {
                                            if !matches!(glue, DropGlue::None) {
                                                agg_ok = false;
                                                break;
                                            }
                                        }
                                        OpKind::Field { base, field, .. } => {
                                            if *base != agg {
                                                agg_ok = false;
                                                break;
                                            }
                                            if fields.get(*field as usize) == Some(&cur) {
                                                if let Some(fres) = aop.result {
                                                    projected_uses.push(fres);
                                                }
                                            }
                                        }
                                        // Any other use of the temporary aggregate escapes `cur`.
                                        OpKind::Const(_)
                                        | OpKind::Copy(_)
                                        | OpKind::Move(_)
                                        | OpKind::Aggregate { .. }
                                        | OpKind::Repeat { .. }
                                        | OpKind::SetField { .. }
                                        | OpKind::Discriminant(_)
                                        | OpKind::SetDiscriminant { .. }
                                        | OpKind::CellAlloc(_)
                                        | OpKind::CellLoad(_)
                                        | OpKind::CellStore { .. }
                                        | OpKind::BorrowView { .. }
                                        | OpKind::RawView { .. }
                                        | OpKind::SliceView { .. }
                                        | OpKind::Deref(_)
                                        | OpKind::StoreThrough { .. }
                                        | OpKind::Binary { .. }
                                        | OpKind::Unary { .. }
                                        | OpKind::Cast { .. }
                                        | OpKind::Call { .. }
                                        | OpKind::Intrinsic { .. }
                                        | OpKind::Host { .. }
                                        | OpKind::Assert { .. }
                                        | OpKind::SpillRead(_)
                                        | OpKind::SpillWrite { .. }
                                        | OpKind::NativeMap(_)
                                        | OpKind::VtableEq { .. } => {
                                            agg_ok = false;
                                            break;
                                        }
                                    }
                                }
                                if !agg_ok {
                                    break;
                                }
                            }
                            if agg_ok {
                                for fres in projected_uses {
                                    if tracked.insert(fres) {
                                        queue.push_back(fres);
                                    }
                                }
                            }
                            agg_ok
                        } else {
                            true
                        }
                    }
                    OpKind::Field { base, .. } => {
                        if *base == cur
                            && func
                                .ty(*base)
                                .is_some_and(|bt| is_single_field_wrapper(table, bt))
                        {
                            if let Some(res) = op.result {
                                if tracked.insert(res) {
                                    queue.push_back(res);
                                }
                            }
                            true
                        } else {
                            false
                        }
                    }
                    OpKind::Cast { kind, from, to, .. } => match kind {
                        CastKind::PointerExposeProvenance => allow_expose,
                        CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Transmute
                        | CastKind::Subtype => {
                            if peel_ptr_pointee(table, *from)
                                .is_some_and(|fp| Some(fp) == peel_ptr_pointee(table, *to))
                                || (allow_expose && value::pointee_of(table, *to).is_some())
                            {
                                if let Some(res) = op.result {
                                    if tracked.insert(res) {
                                        queue.push_back(res);
                                    }
                                }
                                true
                            } else {
                                false
                            }
                        }
                        CastKind::PointerWithExposedProvenance
                        | CastKind::IntToInt
                        | CastKind::FloatToInt
                        | CastKind::FloatToFloat
                        | CastKind::IntToFloat
                        | CastKind::FnPtrToPtr
                        | CastKind::DynUpcast { .. } => false,
                    },
                    OpKind::Drop { glue, .. } => matches!(glue, DropGlue::None),
                    OpKind::Binary { op: bop, .. } => matches!(
                        bop,
                        BinaryOp::Eq
                            | BinaryOp::Ne
                            | BinaryOp::Lt
                            | BinaryOp::Le
                            | BinaryOp::Gt
                            | BinaryOp::Ge
                            | BinaryOp::Cmp
                    ),
                    OpKind::Intrinsic { name, .. } => {
                        matches!(interns.str(*name), Some("ptr_guaranteed_cmp"))
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        let std_op = if let CallSemantic::Standard(op) = semantic {
                            Some(*op)
                        } else if let RCallee::Direct { link_name, .. } = callee {
                            item_std_op(interns.str(*link_name).and_then(|s| cx.link_table.get(s)))
                        } else {
                            None
                        };
                        let is_direct_dealloc = (cx.policy.typed_heap
                            && matches!(
                                std_op,
                                Some(
                                    StandardOperation::TypedDealloc
                                        | StandardOperation::TypedDeallocRaw
                                )
                            ))
                            || match callee {
                                RCallee::Direct { link_name, .. } => {
                                    interns.str(*link_name).is_some_and(is_raw_dealloc_shim)
                                }
                                RCallee::Foreign { symbol, .. } => {
                                    interns.str(*symbol).is_some_and(is_raw_dealloc_shim)
                                }
                                RCallee::Indirect { .. }
                                | RCallee::Virtual { .. }
                                | RCallee::Runtime { .. }
                                | RCallee::Nop => false,
                            };
                        if is_direct_dealloc {
                            true
                        } else if let RCallee::Direct { link_name, .. } = callee {
                            let Some(cname) = interns.str(*link_name) else {
                                return NonMutatingCastFlow::Escapes;
                            };
                            let (Some(Ok(callee_f)), Some(callee_interns), Some(callee_info)) = (
                                cx.funcs.get(cname),
                                cx.link_table.get(cname).and_then(|i| i.jir.interns()),
                                cx.prov_info_map.get(cname),
                            ) else {
                                return NonMutatingCastFlow::Escapes;
                            };
                            let callee_func: &Func = callee_f.borrow();
                            let mut flows_to_ret = false;
                            let mut all_args_ok = true;
                            for (arg_idx, &arg) in args.iter().enumerate() {
                                if arg != cur {
                                    continue;
                                }
                                let Some(&param) = callee_func.params().get(arg_idx) else {
                                    all_args_ok = false;
                                    break;
                                };
                                match classify_non_mutating_dealloc_flow(
                                    cx,
                                    callee_func,
                                    &callee_info.rpo_blocks,
                                    callee_interns,
                                    param,
                                    depth + 1,
                                    allow_expose,
                                ) {
                                    NonMutatingCastFlow::SinkOnly => {}
                                    NonMutatingCastFlow::MayReturn => flows_to_ret = true,
                                    NonMutatingCastFlow::Escapes => {
                                        all_args_ok = false;
                                        break;
                                    }
                                }
                            }
                            if all_args_ok && flows_to_ret {
                                if let Some(res) = op.result {
                                    if tracked.insert(res) {
                                        queue.push_back(res);
                                    }
                                }
                            }
                            all_args_ok
                        } else {
                            false
                        }
                    }
                    // Fail closed: any other op using the cast pointer may read, write, or escape.
                    OpKind::Const(_)
                    | OpKind::Repeat { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Host { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => false,
                };
                if !ok {
                    return NonMutatingCastFlow::Escapes;
                }
            }
        }
    }
    if may_return {
        NonMutatingCastFlow::MayReturn
    } else {
        NonMutatingCastFlow::SinkOnly
    }
}

fn cast_result_only_non_mutating_dealloc<F: std::borrow::Borrow<Func>>(
    cx: &DeallocFlowCx<'_, F>,
    func: &Func,
    reached: &[RBlockId],
    interns: &Interns,
    start: ValueId,
) -> bool {
    classify_non_mutating_dealloc_flow(cx, func, reached, interns, start, 0, false)
        == NonMutatingCastFlow::SinkOnly
}

fn cast_result_only_non_mutating_dealloc_or_expose<F: std::borrow::Borrow<Func>>(
    cx: &DeallocFlowCx<'_, F>,
    func: &Func,
    reached: &[RBlockId],
    interns: &Interns,
    start: ValueId,
) -> bool {
    classify_non_mutating_dealloc_flow(cx, func, reached, interns, start, 0, true)
        == NonMutatingCastFlow::SinkOnly
}

/// Abstract tracking state for an intra-function mutable/raw view of an isolated ADT field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IsolatedFieldView {
    None,
    /// Directly addresses the isolated ADT field (or exact isolated tuple element).
    Exact(AdtField),
    /// Addresses a whole tuple ADT field whose element(s) include one or more required
    /// `AdtField { base, tuple_elem: Some(k) }` targets (e.g. `&mut self.data.heap`).
    WholeTuple(AdtFieldBase),
    Multi,
}

impl IsolatedFieldView {
    fn join(&mut self, other: Self) -> bool {
        match (*self, other) {
            (Self::None | Self::Exact(_) | Self::WholeTuple(_) | Self::Multi, Self::None)
            | (Self::Multi, Self::Exact(_) | Self::WholeTuple(_) | Self::Multi) => false,
            (Self::None, x @ (Self::Exact(_) | Self::WholeTuple(_) | Self::Multi)) => {
                *self = x;
                true
            }
            (Self::Exact(a), Self::Exact(b)) => {
                if a == b {
                    false
                } else {
                    *self = Self::Multi;
                    true
                }
            }
            (Self::WholeTuple(a), Self::WholeTuple(b)) => {
                if a == b {
                    false
                } else {
                    *self = Self::Multi;
                    true
                }
            }
            (Self::Exact(_), Self::WholeTuple(_) | Self::Multi)
            | (Self::WholeTuple(_), Self::Exact(_) | Self::Multi) => {
                *self = Self::Multi;
                true
            }
        }
    }

    const fn is_some(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Audits whether every write and integrity constraint on `required_fields` holds across ALL
/// reachable non-hook JIR functions. Returns `Ok(())` only when every runtime value ever stored
/// into every `(adt_def, field_idx)` in `required_fields` (transitively closed over field-to-field
/// copies) originates exclusively from raw `__rust_alloc*` or compile-time `Const`/static/dangling
/// pointers, with zero escaping mutable/raw views, transmutes, or type-punning casts.
#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "whole-program write/alias/cast integrity audit for isolated raw-alloc ADT fields"
)]
fn audit_isolated_raw_fields<F: std::borrow::Borrow<Func>>(
    initial_fields: &BTreeSet<AdtField>,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    policy: InterceptedOpPolicy,
    prov_info_map: &BTreeMap<JsName, FnProvInfo>,
    val_prov_map: &BTreeMap<JsName, Vec<PtrProv>>,
    cell_prov_map: &BTreeMap<JsName, Vec<PtrProv>>,
    is_external: &impl Fn(&JsName) -> bool,
) -> Result<(), String> {
    let mut required = initial_fields.clone();
    let mut param_writes: BTreeMap<JsName, u64> = BTreeMap::new();
    let std_crate_ids = StdCrateIndex::discover(table).core_and_alloc;

    loop {
        let prev_req_len = required.len();
        let prev_pw = param_writes.clone();
        let required_defs: BTreeSet<AdtTarget> = required.iter().map(|af| af.target()).collect();

        // 1. No external/root/exported function may accept a parameter mentioning an isolated ADT.
        for name in prov_info_map.keys() {
            let Some(item) = table.get(name) else {
                continue;
            };
            if !(item.linkage.is_root() || item.linkage.is_exported()) {
                continue;
            }
            let (Some(Ok(func)), Some(interns)) = (funcs.get(name), item.jir.interns()) else {
                continue;
            };
            let func: &Func = func.borrow();
            for &p in func.params() {
                if let Some(ty) = func.ty(p) {
                    for &def in &required_defs {
                        if ty_mentions_adt(&interns.types, ty, def) {
                            return Err(format!("exported `{name}` takes isolated ADT param"));
                        }
                    }
                }
            }
        }

        // 2. Scan every reachable JIR function for writes, field views, transmutes, casts, and
        //    foreign/runtime boundaries touching `required`.
        for (name, prov_info) in prov_info_map {
            let reached = &prov_info.rpo_blocks;
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(name),
                table.get(name).and_then(|i| i.jir.interns()),
            ) else {
                continue;
            };
            let func: &Func = func.borrow();
            let types = &interns.types;
            let val_prov = &val_prov_map[name];
            let cell_prov = &cell_prov_map[name];
            let caller_ext = is_external(name);

            // Track mutable/raw views crossing any required field so we can verify every use.
            let mut field_views = vec![IsolatedFieldView::None; func.values.len()];
            let mut any_field_views = false;

            for &b_id in reached {
                let Some(block) = func.blocks.get(b_id) else {
                    continue;
                };
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::Aggregate {
                            ty,
                            variant,
                            active_field,
                            fields,
                        } => {
                            let eff_variant = matches!(
                                value::kind(types, types.peeled(*ty)),
                                Some(TypeKind::Adt {
                                    kind: AdtKind::Enum { .. },
                                    ..
                                })
                            )
                            .then_some(*variant);
                            if let Some((target, _)) =
                                adt_target_and_single_field(types, *ty, eff_variant)
                            {
                                if required_defs.contains(&target) {
                                    let field_writes: Vec<(u32, ValueId)> = match *active_field {
                                        Some(active) => {
                                            if fields.len() > 1 {
                                                return Err(format!(
                                                    "{name}: malformed multi-operand active_field Aggregate"
                                                ));
                                            }
                                            fields
                                                .first()
                                                .map(|&v| (active, v))
                                                .into_iter()
                                                .collect()
                                        }
                                        None => fields
                                            .iter()
                                            .enumerate()
                                            .map(|(i, &v)| (i as u32, v))
                                            .collect(),
                                    };
                                    for (f_idx, f_val) in field_writes {
                                        if let Some(af_base) =
                                            make_adt_field_base(target, eff_variant, f_idx)
                                        {
                                            if required.contains(&AdtField::plain(af_base)) {
                                                let mask =
                                                    param_writes.entry(name.clone()).or_insert(0);
                                                check_prov_at_sink(
                                                    &val_prov[f_val.0 as usize],
                                                    false,
                                                    caller_ext,
                                                    &mut required,
                                                    mask,
                                                    &format!("{name}: Aggregate field {f_idx}"),
                                                )?;
                                            }
                                            let tuple_elems: Vec<u32> = required
                                                .iter()
                                                .filter_map(|af| {
                                                    (af.base == af_base)
                                                        .then_some(af.tuple_elem)
                                                        .flatten()
                                                })
                                                .collect();
                                            for elem in tuple_elems {
                                                let elem_prov = resolve_tuple_elem_prov(
                                                    func, types, prov_info, val_prov, f_val, elem,
                                                    0,
                                                );
                                                let mask =
                                                    param_writes.entry(name.clone()).or_insert(0);
                                                check_prov_at_sink(
                                                    &elem_prov,
                                                    false,
                                                    caller_ext,
                                                    &mut required,
                                                    mask,
                                                    &format!(
                                                        "{name}: Aggregate field {f_idx}.{elem}"
                                                    ),
                                                )?;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        OpKind::SetField {
                            base,
                            variant,
                            field,
                            v,
                            ..
                        } => {
                            if let Some(base_ty) = func.ty(*base) {
                                if let Some((target, _)) =
                                    adt_target_and_single_field(types, base_ty, *variant)
                                {
                                    if let Some(af_base) =
                                        make_adt_field_base(target, *variant, *field)
                                    {
                                        if required.contains(&AdtField::plain(af_base)) {
                                            let mask =
                                                param_writes.entry(name.clone()).or_insert(0);
                                            check_prov_at_sink(
                                                &val_prov[v.0 as usize],
                                                false,
                                                caller_ext,
                                                &mut required,
                                                mask,
                                                &format!("{name}: SetField {field}"),
                                            )?;
                                        }
                                        let tuple_elems: Vec<u32> = required
                                            .iter()
                                            .filter_map(|af| {
                                                (af.base == af_base)
                                                    .then_some(af.tuple_elem)
                                                    .flatten()
                                            })
                                            .collect();
                                        for elem in tuple_elems {
                                            let elem_prov = resolve_tuple_elem_prov(
                                                func, types, prov_info, val_prov, *v, elem, 0,
                                            );
                                            let mask =
                                                param_writes.entry(name.clone()).or_insert(0);
                                            check_prov_at_sink(
                                                &elem_prov,
                                                false,
                                                caller_ext,
                                                &mut required,
                                                mask,
                                                &format!("{name}: SetField {field}.{elem}"),
                                            )?;
                                        }
                                    }
                                }
                            }
                        }
                        OpKind::Field {
                            base,
                            variant,
                            field,
                        } => {
                            if variant.is_some() {
                                continue;
                            }
                            // Guard against union field punning (`try_emit_union_field_pun`): reading
                            // an isolated field of a multi-field union via `OpKind::Field` is sound
                            // only if the union value statically activates `field` or no other
                            // non-ZST union field can transmute into `field`.
                            if let Some(base_ty) = func.ty(*base).filter(|&t| types.peeled(t) == t)
                            {
                                if let Some(TypeKind::Adt {
                                    kind:
                                        AdtKind::Union {
                                            fields: ufields, ..
                                        },
                                    ..
                                }) = value::kind(types, base_ty)
                                {
                                    let af_base = AdtFieldBase::Union(base_ty, *field);
                                    if required.iter().any(|af| af.base == af_base) {
                                        let non_zst_count =
                                            ufields.iter().filter(|f| !types.is_zst(f.ty)).count();
                                        if non_zst_count > 1 {
                                            match trace_union_active_field(func, prov_info, *base) {
                                                Some(active) if active == *field => {}
                                                Some(_) => {
                                                    return Err(format!(
                                                        "{name}: inactive union field {field} read on isolated union"
                                                    ));
                                                }
                                                None => {
                                                    let dst_ty =
                                                        ufields.get(*field as usize).map(|f| f.ty);
                                                    let Some(dst_ty) = dst_ty else {
                                                        return Err(format!(
                                                            "{name}: out-of-bounds union field {field}"
                                                        ));
                                                    };
                                                    for (other_idx, other) in
                                                        ufields.iter().enumerate()
                                                    {
                                                        if other_idx != *field as usize
                                                            && !types.is_zst(other.ty)
                                                            && may_union_field_pun(
                                                                types, other.ty, dst_ty,
                                                            )
                                                        {
                                                            return Err(format!(
                                                                "{name}: dynamic union field {field} read may pun field {other_idx}"
                                                            ));
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        OpKind::BorrowView {
                            root,
                            path,
                            mutable,
                        } => {
                            if *mutable {
                                let fv =
                                    place_crosses_any_adt_field(func, types, root, path, &required);
                                if fv.is_some() {
                                    if let Some(res) = op.result {
                                        field_views[res.0 as usize] = fv;
                                        any_field_views = true;
                                    }
                                }
                            }
                        }
                        OpKind::RawView { root, path, .. } => {
                            let fv =
                                place_crosses_any_adt_field(func, types, root, path, &required);
                            if fv.is_some() {
                                if let Some(res) = op.result {
                                    field_views[res.0 as usize] = fv;
                                    any_field_views = true;
                                }
                            }
                        }
                        OpKind::Cast { kind, v, from, to } => match kind {
                            CastKind::Transmute => {
                                if types.peeled(*from) != types.peeled(*to) {
                                    let pt_from = peel_ptr_pointee(types, *from);
                                    let pt_to = peel_ptr_pointee(types, *to);
                                    for &def in &required_defs {
                                        let by_value = ty_contains_adt_by_value(types, *to, def);
                                        let ptr_pun = pt_to.is_some_and(|pt_t| {
                                            ty_contains_adt_by_value(types, pt_t, def)
                                                && match pt_from {
                                                    Some(pt_f) => !is_structural_same_element_cast(
                                                        types, pt_f, pt_t, *to, def,
                                                    ),
                                                    None => !val_prov[v.0 as usize].is_pure_const(),
                                                }
                                        });
                                        if by_value || ptr_pun {
                                            if !by_value
                                                && op.result.is_some_and(|res| {
                                                    let dealloc_cx = DeallocFlowCx {
                                                        link_table: table,
                                                        funcs,
                                                        prov_info_map,
                                                        policy,
                                                    };
                                                    cast_result_only_non_mutating_dealloc_or_expose(
                                                        &dealloc_cx,
                                                        func,
                                                        reached,
                                                        interns,
                                                        res,
                                                    )
                                                })
                                            {
                                                continue;
                                            }
                                            return Err(format!(
                                                "{name}: transmute into isolated ADT"
                                            ));
                                        }
                                    }
                                }
                            }
                            CastKind::PointerWithExposedProvenance => {
                                if !val_prov[v.0 as usize].is_pure_const() {
                                    if let Some(pt_to) = peel_ptr_pointee(types, *to) {
                                        for &def in &required_defs {
                                            if ty_contains_adt_by_value(types, pt_to, def)
                                                && !op.result.is_some_and(|res| {
                                                    let dealloc_cx = DeallocFlowCx {
                                                        link_table: table,
                                                        funcs,
                                                        prov_info_map,
                                                        policy,
                                                    };
                                                    cast_result_only_non_mutating_dealloc_or_expose(
                                                        &dealloc_cx,
                                                        func,
                                                        reached,
                                                        interns,
                                                        res,
                                                    )
                                                })
                                            {
                                                return Err(format!(
                                                    "{name}: int-to-ptr into isolated ADT"
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                            CastKind::PtrToPtr | CastKind::PointerCoercion => {
                                if let (Some(from_pt), Some(to_pt)) = (
                                    value::pointee_of(types, *from),
                                    value::pointee_of(types, *to),
                                ) {
                                    if types.peeled(from_pt) != types.peeled(to_pt) {
                                        for &def in &required_defs {
                                            if is_structural_same_element_cast(
                                                types, from_pt, to_pt, *to, def,
                                            ) {
                                                continue;
                                            }
                                            let to_hits = ty_contains_adt_by_value(
                                                types, to_pt, def,
                                            ) && !op.result.is_some_and(|res| {
                                                let dealloc_cx = DeallocFlowCx {
                                                    link_table: table,
                                                    funcs,
                                                    prov_info_map,
                                                    policy,
                                                };
                                                cast_result_only_non_mutating_dealloc_or_expose(
                                                    &dealloc_cx,
                                                    func,
                                                    reached,
                                                    interns,
                                                    res,
                                                )
                                            });
                                            let is_core_same_type_swap = table
                                                .get(name)
                                                .is_some_and(|item| {
                                                    let is_std_def = item.crate_name == "core"
                                                        || item.jir.body_item_id().is_some_and(
                                                            |id| {
                                                                std_crate_ids.contains(
                                                                    &id.definition.crate_id,
                                                                )
                                                            },
                                                        );
                                                    let is_swap_path = item.debug_path.starts_with(
                                                        "core::ptr::swap_nonoverlapping",
                                                    ) || name.as_str().starts_with(
                                                        "core$ptr$swap_nonoverlapping",
                                                    ) || item.debug_path.starts_with(
                                                        "core::intrinsics::typed_swap_nonoverlapping",
                                                    ) || name.as_str().starts_with(
                                                        "core$intrinsics$typed_swap_nonoverlapping",
                                                    );
                                                    let same_mut_ptr_params =
                                                        func.params().len() >= 2
                                                            && func
                                                                .ty(func.params()[0])
                                                                .zip(func.ty(func.params()[1]))
                                                                .is_some_and(|(p0, p1)| {
                                                                    is_mut_ptr_or_ref(types, p0)
                                                                        && is_mut_ptr_or_ref(
                                                                            types, p1,
                                                                        )
                                                                        && peel_ptr_pointee(
                                                                            types, p0,
                                                                        )
                                                                        .is_some_and(|t0| {
                                                                            Some(t0)
                                                                                == peel_ptr_pointee(
                                                                                    types, p1,
                                                                                )
                                                                        })
                                                                });
                                                    is_std_def
                                                        && is_swap_path
                                                        && same_mut_ptr_params
                                                })
                                                && value::size_of(types, types.peeled(to_pt))
                                                    == Some(1)
                                                && !types.is_indirect(types.peeled(to_pt));
                                            let from_mut_hits = !to_hits
                                                && !is_core_same_type_swap
                                                && ty_contains_adt_by_value(types, from_pt, def)
                                                && is_mut_ptr_or_ref(types, *from)
                                                && !op.result.is_some_and(|res| {
                                                    let dealloc_cx = DeallocFlowCx {
                                                        link_table: table,
                                                        funcs,
                                                        prov_info_map,
                                                        policy,
                                                    };
                                                    cast_result_only_non_mutating_dealloc(
                                                        &dealloc_cx,
                                                        func,
                                                        reached,
                                                        interns,
                                                        res,
                                                    )
                                                });
                                            if to_hits || from_mut_hits {
                                                let fnm = types
                                                    .get(types.peeled(from_pt))
                                                    .and_then(|d| d.name)
                                                    .and_then(|id| interns.str(id))
                                                    .unwrap_or("?");
                                                let tnm = types
                                                    .get(types.peeled(to_pt))
                                                    .and_then(|d| d.name)
                                                    .and_then(|id| interns.str(id))
                                                    .unwrap_or("?");
                                                return Err(format!(
                                                    "{name}: ptr cast aliasing isolated ADT ({fnm} -> {tnm})"
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                            // Numeric, fn-ptr, lifetime-subtype, address-exposure, and dyn
                            // supertrait upcasts never forge or alias an isolated ADT pointer.
                            CastKind::PointerExposeProvenance
                            | CastKind::IntToInt
                            | CastKind::FloatToInt
                            | CastKind::FloatToFloat
                            | CastKind::IntToFloat
                            | CastKind::FnPtrToPtr
                            | CastKind::Subtype
                            | CastKind::DynUpcast { .. } => {}
                        },
                        OpKind::Intrinsic {
                            name: iname,
                            types: itypes,
                            args,
                            ..
                        } => match IntrinsicId::from_interns(interns, *iname) {
                            IntrinsicId::Transmute | IntrinsicId::TransmuteUnchecked => {
                                if let [from, to] = itypes.as_slice() {
                                    if types.peeled(*from) != types.peeled(*to) {
                                        let pt_from = peel_ptr_pointee(types, *from);
                                        let pt_to = peel_ptr_pointee(types, *to);
                                        let arg_is_const = args.first().is_some_and(|a| {
                                            val_prov[a.0 as usize].is_pure_const()
                                        });
                                        for &def in &required_defs {
                                            let by_value =
                                                ty_contains_adt_by_value(types, *to, def);
                                            let ptr_pun = pt_to.is_some_and(|pt_t| {
                                                ty_contains_adt_by_value(types, pt_t, def)
                                                    && match pt_from {
                                                        Some(pt_f) => {
                                                            !is_structural_same_element_cast(
                                                                types, pt_f, pt_t, *to, def,
                                                            )
                                                        }
                                                        None => !arg_is_const,
                                                    }
                                            });
                                            if by_value || ptr_pun {
                                                if !by_value && op.result.is_some_and(|res| {
                                                    let dealloc_cx = DeallocFlowCx {
                                                        link_table: table,
                                                        funcs,
                                                        prov_info_map,
                                                        policy,
                                                    };
                                                    cast_result_only_non_mutating_dealloc_or_expose(
                                                        &dealloc_cx,
                                                        func,
                                                        reached,
                                                        interns,
                                                        res,
                                                    )
                                                }) {
                                                    continue;
                                                }
                                                return Err(format!(
                                                    "{name}: intrinsic transmute into isolated ADT"
                                                ));
                                            }
                                        }
                                    }
                                } else {
                                    for &t in itypes {
                                        for &def in &required_defs {
                                            if ty_contains_adt_by_value(types, t, def) {
                                                return Err(format!(
                                                    "{name}: opaque transmute on isolated ADT"
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                            IntrinsicId::WriteBytes
                            | IntrinsicId::VolatileStore
                            | IntrinsicId::NontemporalStore => {
                                if let Some(dst_pt) = args
                                    .first()
                                    .and_then(|a| func.ty(*a))
                                    .and_then(|t| value::pointee_of(types, t))
                                {
                                    for &def in &required_defs {
                                        if ty_contains_adt_by_value(types, dst_pt, def) {
                                            return Err(format!(
                                                "{name}: write_bytes/volatile_store on isolated ADT"
                                            ));
                                        }
                                    }
                                }
                            }
                            IntrinsicId::VolatileMemOp => {
                                // `volatile_set_memory(dst, ..)` writes `args[0]`, while
                                // `volatile_copy*memory(src, dst, count)` writes `args[1]`.
                                for &arg in args.iter().take(2) {
                                    if let Some(dst_pt) =
                                        func.ty(arg).and_then(|t| value::pointee_of(types, t))
                                    {
                                        for &def in &required_defs {
                                            if ty_contains_adt_by_value(types, dst_pt, def) {
                                                return Err(format!(
                                                    "{name}: volatile memory op on isolated ADT"
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                            // Whole-value copies/moves/swaps preserve ADT invariants; field-view
                            // writes/swaps are checked in the `any_field_views` audit below; all
                            // remaining intrinsics do not synthesize or overwrite isolated ADTs.
                            IntrinsicId::PtrOffsetFrom
                            | IntrinsicId::PtrOffsetFromUnsigned
                            | IntrinsicId::SubPtr
                            | IntrinsicId::PtrGuaranteedCmp
                            | IntrinsicId::PtrMetadata
                            | IntrinsicId::PtrMask
                            | IntrinsicId::AggregateRawPtr
                            | IntrinsicId::SliceGetUnchecked
                            | IntrinsicId::ReadViaCopy
                            | IntrinsicId::Copy
                            | IntrinsicId::CopyNonOverlapping
                            | IntrinsicId::WriteViaMove
                            | IntrinsicId::TypedSwapNonOverlapping
                            | IntrinsicId::VolatileLoad
                            | IntrinsicId::AtomicLoad
                            | IntrinsicId::AtomicStore
                            | IntrinsicId::AtomicRmw(_)
                            | IntrinsicId::AtomicCmpXchg { .. }
                            | IntrinsicId::AtomicFence
                            | IntrinsicId::AtomicSingleThreadFence
                            | IntrinsicId::AtomicOther
                            | IntrinsicId::CallerLocation
                            | IntrinsicId::Assume
                            | IntrinsicId::Likely
                            | IntrinsicId::Unlikely
                            | IntrinsicId::BlackBox
                            | IntrinsicId::Forget
                            | IntrinsicId::SelectUnpredictable
                            | IntrinsicId::IsValStaticallyKnown
                            | IntrinsicId::UbChecks
                            | IntrinsicId::ContractChecks
                            | IntrinsicId::OverflowChecks
                            | IntrinsicId::CatchUnwind
                            | IntrinsicId::ConstEvalSelect
                            | IntrinsicId::Abort
                            | IntrinsicId::Unreachable
                            | IntrinsicId::SizeOf
                            | IntrinsicId::AlignOf
                            | IntrinsicId::SizeOfVal
                            | IntrinsicId::AlignOfVal
                            | IntrinsicId::MinAlignOfVal
                            | IntrinsicId::NeedsDrop
                            | IntrinsicId::TypeId
                            | IntrinsicId::TypeIdEq
                            | IntrinsicId::TypeName
                            | IntrinsicId::ArithOffset
                            | IntrinsicId::Offset
                            | IntrinsicId::ExactDiv
                            | IntrinsicId::UncheckedArith(_)
                            | IntrinsicId::WrappingArith(_)
                            | IntrinsicId::SaturatingArith(_)
                            | IntrinsicId::OverflowingArith(_)
                            | IntrinsicId::BitOp(_)
                            | IntrinsicId::FloatOp(_)
                            | IntrinsicId::CompareBytes
                            | IntrinsicId::RawEq
                            | IntrinsicId::DiscriminantValue
                            | IntrinsicId::VariantCount
                            | IntrinsicId::Unknown => {}
                        },
                        OpKind::Call { callee, args, .. } => {
                            // Propagate caller args for helpers whose parameter writes an isolated field.
                            if let RCallee::Direct { link_name, .. } = callee {
                                if let Some(cname) = interns.str(*link_name) {
                                    if let Some(&pmask) = prev_pw.get(cname) {
                                        let mut m = pmask;
                                        while m != 0 {
                                            let idx = m.trailing_zeros() as usize;
                                            m &= m - 1;
                                            let Some(&arg) = args.get(idx) else {
                                                return Err(format!(
                                                    "{name}: missing arg {idx} for `{cname}`"
                                                ));
                                            };
                                            let mask =
                                                param_writes.entry(name.clone()).or_insert(0);
                                            check_prov_at_sink(
                                                &val_prov[arg.0 as usize],
                                                false,
                                                caller_ext,
                                                &mut required,
                                                mask,
                                                &format!("{name}: arg {idx} -> `{cname}`"),
                                            )?;
                                        }
                                    }
                                }
                            }
                            // Foreign / runtime calls (other than raw alloc shims) must not touch
                            // isolated ADTs.
                            let is_opaque_extern = match callee {
                                RCallee::Foreign { symbol, .. } => {
                                    !interns.str(*symbol).is_some_and(is_raw_alloc_shim_name)
                                }
                                RCallee::Runtime { .. } => true,
                                RCallee::Direct { .. }
                                | RCallee::Indirect { .. }
                                | RCallee::Virtual { .. }
                                | RCallee::Nop => false,
                            };
                            if is_opaque_extern {
                                for &a in args {
                                    if let Some(ty) = func.ty(a) {
                                        for &def in &required_defs {
                                            if ty_mentions_adt(types, ty, def) {
                                                return Err(format!(
                                                    "{name}: extern/runtime arg mentions isolated ADT"
                                                ));
                                            }
                                        }
                                    }
                                }
                                if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                                    for &def in &required_defs {
                                        if ty_mentions_adt(types, res_ty, def) {
                                            return Err(format!(
                                                "{name}: extern/runtime result mentions isolated ADT"
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        // Other ops do not directly construct, overwrite, or pun an isolated ADT
                        // (field-view `StoreThrough`s are audited below when `any_field_views`).
                        OpKind::Const(_)
                        | OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Repeat { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellLoad(_)
                        | OpKind::CellStore { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::Deref(_)
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::VtableEq { .. } => {}
                    }
                }
            }

            if any_field_views {
                let reached_set: BTreeSet<RBlockId> = reached.iter().copied().collect();
                // Close intra-function `field_views` through `Copy`/`Move`, same-pointee pointer
                // casts, `[Proj::Deref]` / single-field-wrapper reborrows, and SSA block edges.
                loop {
                    let mut fv_changed = false;
                    for &b_id in reached {
                        let Some(block) = func.blocks.get(b_id) else {
                            continue;
                        };
                        for op in block.all_ops() {
                            let Some(res) = op.result else { continue };
                            let src_opt = if let OpKind::Copy(x) | OpKind::Move(x) = &op.kind {
                                Some(*x)
                            } else if let OpKind::Cast {
                                kind:
                                    CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                                v: x,
                                from,
                                to,
                            } = &op.kind
                            {
                                peel_ptr_pointee(types, *from)
                                    .is_some_and(|fp| Some(fp) == peel_ptr_pointee(types, *to))
                                    .then_some(*x)
                            } else if let OpKind::BorrowView {
                                root: Root::Value(rv),
                                path,
                                ..
                            }
                            | OpKind::RawView {
                                root: Root::Value(rv),
                                path,
                                ..
                            } = &op.kind
                            {
                                is_same_field_reborrow(func, types, *rv, path).then_some(*rv)
                            } else {
                                None
                            };
                            if let Some(src) = src_opt {
                                let fv = field_views[src.0 as usize];
                                fv_changed |= field_views[res.0 as usize].join(fv);
                            } else if let OpKind::BorrowView {
                                root: Root::Value(rv),
                                path,
                                ..
                            }
                            | OpKind::RawView {
                                root: Root::Value(rv),
                                path,
                                ..
                            } = &op.kind
                            {
                                if let IsolatedFieldView::WholeTuple(base) =
                                    field_views[rv.0 as usize]
                                {
                                    if let Some(elem) =
                                        tuple_elem_reborrow_index(func, types, *rv, path)
                                    {
                                        let sub = AdtField::with_tuple_elem(base, elem);
                                        if required.contains(&sub) {
                                            fv_changed |= field_views[res.0 as usize]
                                                .join(IsolatedFieldView::Exact(sub));
                                        }
                                    }
                                }
                            }
                        }
                        for (target, edge_args) in block.term.edges() {
                            if !reached_set.contains(&target) {
                                continue;
                            }
                            let Some(tblock) = func.blocks.get(target) else {
                                continue;
                            };
                            for (param, arg) in tblock.params.iter().zip(edge_args) {
                                let fv = field_views[arg.0 as usize];
                                fv_changed |= field_views[param.0 as usize].join(fv);
                            }
                        }
                    }
                    if !fv_changed {
                        break;
                    }
                }

                for &b_id in reached {
                    let Some(block) = func.blocks.get(b_id) else {
                        continue;
                    };
                    match &block.term {
                        RTerm::Return(Some(u)) | RTerm::Throw(Some(u)) => {
                            if field_views[u.0 as usize].is_some() {
                                return Err(format!(
                                    "{name}: mutable/raw view of isolated field escapes term"
                                ));
                            }
                        }
                        RTerm::Switch { scrut, .. } => {
                            if field_views[scrut.0 as usize].is_some() {
                                return Err(format!(
                                    "{name}: mutable/raw view of isolated field escapes term"
                                ));
                            }
                        }
                        RTerm::Goto(_)
                        | RTerm::Return(None)
                        | RTerm::Throw(None)
                        | RTerm::Unreachable
                        | RTerm::Invoke { .. } => {}
                    }
                    for op in block.all_ops() {
                        for u in op.kind.uses() {
                            if !field_views[u.0 as usize].is_some() {
                                continue;
                            }
                            match &op.kind {
                                OpKind::Copy(x) | OpKind::Move(x) => {
                                    if *x != u || op.result.is_none() {
                                        return Err(format!(
                                            "{name}: mutable/raw view of isolated field escapes"
                                        ));
                                    }
                                }
                                OpKind::Cast {
                                    kind,
                                    v: x,
                                    from,
                                    to,
                                } => {
                                    if !matches!(
                                        kind,
                                        CastKind::PtrToPtr
                                            | CastKind::PointerCoercion
                                            | CastKind::Subtype
                                    ) || *x != u
                                        || op.result.is_none()
                                        || !peel_ptr_pointee(types, *from).is_some_and(|fp| {
                                            Some(fp) == peel_ptr_pointee(types, *to)
                                        })
                                    {
                                        return Err(format!(
                                            "{name}: mutable/raw view of isolated field escapes"
                                        ));
                                    }
                                }
                                OpKind::BorrowView { root, path, .. } => {
                                    let Root::Value(rv) = root else {
                                        return Err(format!(
                                            "{name}: mutable/raw view of isolated field escapes"
                                        ));
                                    };
                                    let allowed = *rv == u
                                        && op.result.is_some()
                                        && (is_same_field_reborrow(func, types, *rv, path)
                                            || (matches!(
                                                field_views[u.0 as usize],
                                                IsolatedFieldView::WholeTuple(_)
                                            ) && tuple_elem_reborrow_index(
                                                func, types, *rv, path,
                                            )
                                            .is_some()));
                                    if !allowed {
                                        return Err(format!(
                                            "{name}: mutable/raw view of isolated field escapes"
                                        ));
                                    }
                                }
                                OpKind::RawView { root, path, .. } => {
                                    let Root::Value(rv) = root else {
                                        return Err(format!(
                                            "{name}: mutable/raw view of isolated field escapes"
                                        ));
                                    };
                                    let allowed = *rv == u
                                        && op.result.is_some()
                                        && (is_same_field_reborrow(func, types, *rv, path)
                                            || matches!(
                                                field_views[u.0 as usize],
                                                IsolatedFieldView::WholeTuple(base)
                                                    if tuple_elem_reborrow_index(
                                                        func, types, *rv, path
                                                    )
                                                    .is_some_and(|elem| {
                                                        required.contains(
                                                            &AdtField::with_tuple_elem(base, elem),
                                                        )
                                                    })
                                            ));
                                    if !allowed {
                                        return Err(format!(
                                            "{name}: mutable/raw view of isolated field escapes"
                                        ));
                                    }
                                }
                                OpKind::Deref(ptr) => {
                                    if *ptr != u {
                                        return Err(format!(
                                            "{name}: mutable/raw view of isolated field escapes"
                                        ));
                                    }
                                }
                                OpKind::Drop { root, path, glue } => match glue {
                                    DropGlue::None => {}
                                    DropGlue::Direct(target) => {
                                        let ok = matches!(root, Root::Value(rv) if *rv == u)
                                            && path.as_slice() == [Proj::Deref]
                                            && interns.str(target.link_name).is_some_and(|cname| {
                                                ptr_param_is_read_only(
                                                    table,
                                                    funcs,
                                                    prov_info_map,
                                                    cname,
                                                    0,
                                                    0,
                                                    &mut BTreeSet::new(),
                                                )
                                            });
                                        if !ok {
                                            return Err(format!(
                                                "{name}: mutable/raw view of isolated field escapes"
                                            ));
                                        }
                                    }
                                    DropGlue::Dynamic => {
                                        return Err(format!(
                                            "{name}: mutable/raw view of isolated field escapes"
                                        ));
                                    }
                                },
                                OpKind::StoreThrough { ptr, v } => {
                                    if *ptr != u || *v == u {
                                        return Err(format!(
                                            "{name}: mutable/raw view of isolated field escapes"
                                        ));
                                    }
                                    if let IsolatedFieldView::WholeTuple(base) =
                                        field_views[u.0 as usize]
                                    {
                                        let elems: Vec<u32> = required
                                            .iter()
                                            .filter_map(|af| {
                                                (af.base == base).then_some(af.tuple_elem).flatten()
                                            })
                                            .collect();
                                        for elem in elems {
                                            let elem_prov = resolve_tuple_elem_prov(
                                                func, types, prov_info, val_prov, *v, elem, 0,
                                            );
                                            let mask =
                                                param_writes.entry(name.clone()).or_insert(0);
                                            check_prov_at_sink(
                                                &elem_prov,
                                                false,
                                                caller_ext,
                                                &mut required,
                                                mask,
                                                &format!(
                                                    "{name}: StoreThrough isolated tuple field.{elem}"
                                                ),
                                            )?;
                                        }
                                    } else {
                                        let mask = param_writes.entry(name.clone()).or_insert(0);
                                        check_prov_at_sink(
                                            &val_prov[v.0 as usize],
                                            false,
                                            caller_ext,
                                            &mut required,
                                            mask,
                                            &format!("{name}: StoreThrough isolated field"),
                                        )?;
                                    }
                                }
                                OpKind::Intrinsic {
                                    name: iname, args, ..
                                } => {
                                    let iname_str = interns.str(*iname);
                                    if matches!(iname_str, Some("read_via_copy" | "volatile_load"))
                                        && args.first() == Some(&u)
                                        && !args[1..].contains(&u)
                                    {
                                        // Pure read of the isolated field view.
                                    } else if iname_str == Some("write_via_move")
                                        && args.len() >= 2
                                        && args[0] == u
                                        && args[1] != u
                                    {
                                        if let IsolatedFieldView::WholeTuple(base) =
                                            field_views[u.0 as usize]
                                        {
                                            let elems: Vec<u32> = required
                                                .iter()
                                                .filter_map(|af| {
                                                    (af.base == base)
                                                        .then_some(af.tuple_elem)
                                                        .flatten()
                                                })
                                                .collect();
                                            for elem in elems {
                                                let elem_prov = resolve_tuple_elem_prov(
                                                    func, types, prov_info, val_prov, args[1],
                                                    elem, 0,
                                                );
                                                let mask =
                                                    param_writes.entry(name.clone()).or_insert(0);
                                                check_prov_at_sink(
                                                    &elem_prov,
                                                    false,
                                                    caller_ext,
                                                    &mut required,
                                                    mask,
                                                    &format!(
                                                        "{name}: write_via_move isolated tuple field.{elem}"
                                                    ),
                                                )?;
                                            }
                                        } else {
                                            let mask =
                                                param_writes.entry(name.clone()).or_insert(0);
                                            check_prov_at_sink(
                                                &val_prov[args[1].0 as usize],
                                                false,
                                                caller_ext,
                                                &mut required,
                                                mask,
                                                &format!("{name}: write_via_move isolated field"),
                                            )?;
                                        }
                                    } else if iname_str == Some("typed_swap_nonoverlapping")
                                        && args.len() >= 2
                                        && (args[0] == u || args[1] == u)
                                        && !args[2..].contains(&u)
                                    {
                                        let same_pointee = func
                                            .ty(args[0])
                                            .zip(func.ty(args[1]))
                                            .is_some_and(|(t0, t1)| {
                                                peel_ptr_pointee(types, t0).is_some_and(|p0| {
                                                    Some(p0) == peel_ptr_pointee(types, t1)
                                                })
                                            });
                                        if !same_pointee {
                                            return Err(format!(
                                                "{name}: typed_swap_nonoverlapping pointee mismatch on isolated field"
                                            ));
                                        }
                                        if args[0] != args[1] {
                                            let other =
                                                if args[0] == u { args[1] } else { args[0] };
                                            let other_prov = match field_views[other.0 as usize] {
                                                IsolatedFieldView::Exact(af) => PtrProv::field(af),
                                                IsolatedFieldView::WholeTuple(other_base) => {
                                                    PtrProv::field(AdtField::plain(other_base))
                                                }
                                                IsolatedFieldView::Multi => PtrProv::Top,
                                                IsolatedFieldView::None => {
                                                    if let Some(af) =
                                                        prov_info.view_field[other.0 as usize]
                                                    {
                                                        PtrProv::field(af)
                                                    } else if let Some(c) =
                                                        prov_info.cell_alias[other.0 as usize]
                                                    {
                                                        cell_prov[c.0 as usize].clone()
                                                    } else if let Some(v) =
                                                        prov_info.val_alias[other.0 as usize]
                                                    {
                                                        val_prov[v.0 as usize].clone()
                                                    } else {
                                                        PtrProv::Top
                                                    }
                                                }
                                            };
                                            if let IsolatedFieldView::WholeTuple(base) =
                                                field_views[u.0 as usize]
                                            {
                                                let elems: Vec<u32> = required
                                                    .iter()
                                                    .filter_map(|af| {
                                                        (af.base == base)
                                                            .then_some(af.tuple_elem)
                                                            .flatten()
                                                    })
                                                    .collect();
                                                for elem in elems {
                                                    let ep = if let Some(v) =
                                                        prov_info.val_alias[other.0 as usize]
                                                    {
                                                        resolve_tuple_elem_prov(
                                                            func, types, prov_info, val_prov, v,
                                                            elem, 0,
                                                        )
                                                    } else {
                                                        refine_prov_tuple_elem(&other_prov, elem)
                                                    };
                                                    let mask = param_writes
                                                        .entry(name.clone())
                                                        .or_insert(0);
                                                    check_prov_at_sink(
                                                        &ep,
                                                        false,
                                                        caller_ext,
                                                        &mut required,
                                                        mask,
                                                        &format!(
                                                            "{name}: typed_swap_nonoverlapping isolated tuple field.{elem}"
                                                        ),
                                                    )?;
                                                }
                                            } else {
                                                let mask =
                                                    param_writes.entry(name.clone()).or_insert(0);
                                                check_prov_at_sink(
                                                    &other_prov,
                                                    false,
                                                    caller_ext,
                                                    &mut required,
                                                    mask,
                                                    &format!(
                                                        "{name}: typed_swap_nonoverlapping isolated field"
                                                    ),
                                                )?;
                                            }
                                        }
                                    } else {
                                        return Err(format!(
                                            "{name}: mutable/raw view of isolated field escapes"
                                        ));
                                    }
                                }
                                OpKind::Call {
                                    callee,
                                    args,
                                    semantic,
                                    ..
                                } => {
                                    let RCallee::Direct { link_name, .. } = callee else {
                                        return Err(format!(
                                            "{name}: mutable/raw view of isolated field escapes"
                                        ));
                                    };
                                    let ok = !semantic.is_host()
                                        && args.contains(&u)
                                        && interns.str(*link_name).is_some_and(|cname| {
                                            args.iter().enumerate().all(|(aidx, &arg)| {
                                                arg != u
                                                    || ptr_param_is_read_only(
                                                        table,
                                                        funcs,
                                                        prov_info_map,
                                                        cname,
                                                        aidx,
                                                        0,
                                                        &mut BTreeSet::new(),
                                                    )
                                            })
                                        });
                                    if !ok {
                                        return Err(format!(
                                            "{name}: mutable/raw view of isolated field escapes"
                                        ));
                                    }
                                }
                                // Fail closed: any other use of a mutable/raw isolated field view
                                // escapes the field.
                                OpKind::Const(_)
                                | OpKind::Aggregate { .. }
                                | OpKind::Repeat { .. }
                                | OpKind::Field { .. }
                                | OpKind::SetField { .. }
                                | OpKind::Discriminant(_)
                                | OpKind::SetDiscriminant { .. }
                                | OpKind::CellAlloc(_)
                                | OpKind::CellLoad(_)
                                | OpKind::CellStore { .. }
                                | OpKind::SliceView { .. }
                                | OpKind::Binary { .. }
                                | OpKind::Unary { .. }
                                | OpKind::Host { .. }
                                | OpKind::Assert { .. }
                                | OpKind::SpillRead(_)
                                | OpKind::SpillWrite { .. }
                                | OpKind::NativeMap(_)
                                | OpKind::VtableEq { .. } => {
                                    return Err(format!(
                                        "{name}: mutable/raw view of isolated field escapes"
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        if required.len() == prev_req_len && param_writes == prev_pw {
            return Ok(());
        }
    }
}

/// Fail-closed inter-procedural check that `callee_name`'s pointer/reference parameter `param_idx`
/// never mutates its pointee storage slot (`*param`, or any sub-field of `*param`) and never
/// escapes (returned, thrown, stored, address-exposed, or passed to an unverified callee).
///
/// This allows `core::ptr::drop_in_place` and similar wrappers to pass `&mut (*self).field` of an
/// isolated raw-allocated field (such as `Weak<dyn T>`, `Arc<dyn T>`, or `RawTable`) to read-only
/// `Drop::drop` helpers that load the stored pointer without overwriting the field itself.
fn ptr_param_is_read_only<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    prov_info_map: &BTreeMap<JsName, FnProvInfo>,
    callee_name: &str,
    param_idx: usize,
    depth: u8,
    visiting: &mut BTreeSet<(String, usize)>,
) -> bool {
    if depth >= 8 {
        return false;
    }
    let Some(item) = table.get(callee_name) else {
        return false;
    };
    if !matches!(
        item.jir.semantic(),
        Some(
            mires_object::jir::semantic::BodySemantic::Ordinary
                | mires_object::jir::semantic::BodySemantic::DropGlue { .. }
        )
    ) {
        return false;
    }
    let (Some(Ok(callee_f)), Some(callee_interns), Some(callee_info)) = (
        funcs.get(callee_name),
        item.jir.interns(),
        prov_info_map.get(callee_name),
    ) else {
        return false;
    };
    let key = (callee_name.to_owned(), param_idx);
    if !visiting.insert(key.clone()) {
        return false;
    }
    let ok = (|| {
        let callee_func: &Func = callee_f.borrow();
        let callee_types = &callee_interns.types;
        let Some(&param) = callee_func.params().get(param_idx) else {
            return false;
        };
        let reached = &callee_info.rpo_blocks;
        let reached_set: BTreeSet<RBlockId> = reached.iter().copied().collect();
        let mut tracked: BTreeSet<ValueId> = BTreeSet::new();
        let mut queue: VecDeque<ValueId> = VecDeque::new();
        tracked.insert(param);
        queue.push_back(param);

        while let Some(cur) = queue.pop_front() {
            for &b_id in reached {
                let Some(block) = callee_func.blocks.get(b_id) else {
                    continue;
                };
                match &block.term {
                    RTerm::Return(Some(v))
                    | RTerm::Throw(Some(v))
                    | RTerm::Switch { scrut: v, .. } => {
                        if *v == cur {
                            return false;
                        }
                    }
                    RTerm::Goto(_)
                    | RTerm::Return(None)
                    | RTerm::Throw(None)
                    | RTerm::Unreachable
                    | RTerm::Invoke { .. } => {}
                }
                for (target, edge_args) in block.term.edges() {
                    if !edge_args.contains(&cur) {
                        continue;
                    }
                    if !reached_set.contains(&target) {
                        return false;
                    }
                    let Some(tblock) = callee_func.blocks.get(target) else {
                        return false;
                    };
                    for (bp, &ea) in tblock.params.iter().zip(edge_args) {
                        if ea == cur && tracked.insert(*bp) {
                            queue.push_back(*bp);
                        }
                    }
                }
                for op in block.all_ops() {
                    if !op.kind.uses().contains(&cur) {
                        continue;
                    }
                    let op_ok = match &op.kind {
                        OpKind::Copy(x) | OpKind::Move(x) => {
                            if *x != cur {
                                false
                            } else {
                                if let Some(res) = op.result {
                                    if tracked.insert(res) {
                                        queue.push_back(res);
                                    }
                                }
                                true
                            }
                        }
                        OpKind::Cast { kind, v: x, to, .. } => {
                            if matches!(
                                kind,
                                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype
                            ) && *x == cur
                                && value::pointee_of(callee_types, *to).is_some()
                            {
                                if let Some(res) = op.result {
                                    if tracked.insert(res) {
                                        queue.push_back(res);
                                    }
                                }
                                true
                            } else {
                                false
                            }
                        }
                        OpKind::BorrowView { root, path, .. }
                        | OpKind::RawView { root, path, .. } => {
                            if matches!(root, Root::Value(rv) if *rv == cur)
                                && !path
                                    .iter()
                                    .any(|p| matches!(p, Proj::Index(idx) if *idx == cur))
                                && path.first() == Some(&Proj::Deref)
                            {
                                let has_second_deref =
                                    path[1..].iter().any(|p| matches!(p, Proj::Deref));
                                if !has_second_deref {
                                    if let Some(res) = op.result {
                                        if tracked.insert(res) {
                                            queue.push_back(res);
                                        }
                                    }
                                }
                                true
                            } else {
                                false
                            }
                        }
                        OpKind::Deref(ptr) => *ptr == cur,
                        OpKind::Drop { root, path, glue } => match glue {
                            DropGlue::None => true,
                            DropGlue::Direct(target) => {
                                if matches!(root, Root::Value(rv) if *rv == cur)
                                    && !path
                                        .iter()
                                        .any(|p| matches!(p, Proj::Index(idx) if *idx == cur))
                                {
                                    if path.as_slice() == [Proj::Deref] {
                                        callee_interns.str(target.link_name).is_some_and(|dname| {
                                            ptr_param_is_read_only(
                                                table,
                                                funcs,
                                                prov_info_map,
                                                dname,
                                                0,
                                                depth + 1,
                                                visiting,
                                            )
                                        })
                                    } else {
                                        path.first() == Some(&Proj::Deref)
                                            && path[1..].iter().any(|p| matches!(p, Proj::Deref))
                                    }
                                } else {
                                    false
                                }
                            }
                            DropGlue::Dynamic => false,
                        },
                        OpKind::Binary { op: bop, .. } => matches!(
                            bop,
                            BinaryOp::Eq
                                | BinaryOp::Ne
                                | BinaryOp::Lt
                                | BinaryOp::Le
                                | BinaryOp::Gt
                                | BinaryOp::Ge
                                | BinaryOp::Cmp
                        ),
                        OpKind::Intrinsic {
                            name: iname, args, ..
                        } => {
                            let iname_str = callee_interns.str(*iname);
                            (matches!(iname_str, Some("read_via_copy" | "volatile_load"))
                                && args.first() == Some(&cur)
                                && !args[1..].contains(&cur))
                                || iname_str == Some("ptr_guaranteed_cmp")
                        }
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => {
                            if let RCallee::Direct { link_name, .. } = callee {
                                !semantic.is_host()
                                    && callee_interns.str(*link_name).is_some_and(|next_name| {
                                        args.iter().enumerate().all(|(aidx, &arg)| {
                                            arg != cur
                                                || ptr_param_is_read_only(
                                                    table,
                                                    funcs,
                                                    prov_info_map,
                                                    next_name,
                                                    aidx,
                                                    depth + 1,
                                                    visiting,
                                                )
                                        })
                                    })
                            } else {
                                false
                            }
                        }
                        // Fail closed: any other op using `cur` may write or escape the pointee.
                        OpKind::Const(_)
                        | OpKind::Aggregate { .. }
                        | OpKind::Repeat { .. }
                        | OpKind::Field { .. }
                        | OpKind::SetField { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellLoad(_)
                        | OpKind::CellStore { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::StoreThrough { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Host { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::VtableEq { .. } => false,
                    };
                    if !op_ok {
                        return false;
                    }
                }
            }
        }
        true
    })();
    visiting.remove(&key);
    ok
}

/// Verifies whether Tier-A (`typed_heap_enabled` / `native_vec_enabled`) is sound in the presence
/// of non-RC raw allocations or byte-to-non-scalar retype casts (`unscale` / `unscale_uninit` /
/// `unscale_1_ind` / `retype`).
///
/// 100% fail-closed: any non-isolated raw dealloc/realloc or unverified byte retype disables Tier A.
#[expect(
    clippy::too_many_lines,
    reason = "cohesive inter-procedural Tier-A isolation verifier"
)]
pub(super) fn verify_tier_a_isolation<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    opts: &Opts,
    byte_views: ByteViewPlan,
    policy: InterceptedOpPolicy,
    reach: &ReachOutcome,
    pod_flat: Option<&PodFlatPlan>,
) -> TierAIsolation {
    let mut eff_non_rc_raw_alloc = false;
    let mut byte_buf_retyped = reach.has_fallback_byte_retype;
    let mut debug_reason: Option<String> = None;

    // Hard fail-closed preconditions for isolating non-RC raw allocations.
    // Note: `!byte_views.raw_byte_derefs()` no longer blocks Tier-A isolation globally; instead
    // `isolated_raw_alloc_needs_byte_slice_ref` keeps `needs_byte_slice_ref` / `try_inline_read_array`
    // guarded on raw-allocating components when raw allocations are isolated without global `bv_raw`.
    if reach.raw_alloc_reach.non_rc()
        && (reach.has_fallback_fn || reach.has_non_rc_fallback_raw_alloc)
    {
        eff_non_rc_raw_alloc = true;
        debug_reason = Some("fallback_fn_with_non_rc_raw_alloc".to_owned());
    }

    // Pre-scan reachable non-RC JIR items for any Tier-A-incompatible byte retype casts.
    // Fast path: if zero non-RC raw allocs (or dealloc isolation already failed) AND zero
    // byte-retype casts exist, skip the provenance fixpoint while keeping
    // `byte_buf_retyped_on_tier_a` accurate for `TypedHeapMode::BlkRegistered`.
    let mut has_any_byte_retype_cast = false;
    for name in &reach.reachable_non_rc_jir {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|i| i.jir.interns()),
        ) else {
            continue;
        };
        if func_has_byte_retype_candidate(func.borrow(), &interns.types, pod_flat) {
            has_any_byte_retype_cast = true;
            break;
        }
    }

    if (!reach.raw_alloc_reach.non_rc() || eff_non_rc_raw_alloc) && !has_any_byte_retype_cast {
        return TierAIsolation {
            non_rc_raw_alloc_reachable: eff_non_rc_raw_alloc,
            byte_buf_retyped_on_tier_a: byte_buf_retyped,
            isolated_raw_alloc_needs_byte_slice_ref: false,
            vec_from_raw_disqualified_types: BTreeSet::new(),
            all_vecs_from_raw_disqualified: false,
            debug_reason: debug_reason
                .or_else(|| byte_buf_retyped.then(|| "fallback_fn_byte_retype".to_owned())),
        };
    }

    // Precompute RPO block lists and empty-path alias tables once for all reachable JIR functions.
    let mut prov_info_map: BTreeMap<JsName, FnProvInfo> = BTreeMap::new();
    for name in &reach.reachable_jir {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|i| i.jir.interns()),
        ) else {
            continue;
        };
        let func: &Func = func.borrow();
        prov_info_map.insert(name.clone(), FnProvInfo::build(func, interns));
    }

    // Inter-procedural return-provenance least-fixpoint across reachable JIR functions.
    let mut func_ret_prov: BTreeMap<JsName, PtrProv> = BTreeMap::new();
    let mut val_prov_map: BTreeMap<JsName, Vec<PtrProv>> = BTreeMap::new();
    let mut cell_prov_map: BTreeMap<JsName, Vec<PtrProv>> = BTreeMap::new();
    loop {
        let mut changed = false;
        for (name, prov_info) in &prov_info_map {
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(name),
                table.get(name).and_then(|i| i.jir.interns()),
            ) else {
                continue;
            };
            let func: &Func = func.borrow();
            let (vprov, cprov, rprov) = compute_func_ptr_prov(
                func,
                interns,
                prov_info,
                table,
                policy,
                &func_ret_prov,
                pod_flat,
            );
            val_prov_map.insert(name.clone(), vprov);
            cell_prov_map.insert(name.clone(), cprov);
            let entry = func_ret_prov
                .entry(name.clone())
                .or_insert_with(PtrProv::bottom);
            if entry.join(&rprov) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let is_external = |name: &JsName| -> bool {
        reach.has_fallback_fn
            || reach.addr_taken_items.contains(name)
            || opts.roots.iter().any(|r| r == name.as_str())
            || table
                .get(name)
                .is_some_and(|item| item.linkage.is_root() || item.linkage.is_exported())
    };

    let refine_cx = RefineCx {
        link_table: table,
        funcs,
        policy,
        prov_info_map: &prov_info_map,
        val_prov_map: &val_prov_map,
        pod_flat,
    };

    // Collect direct dealloc/realloc and byte-retype sink demands.
    let mut dealloc_fields: BTreeSet<AdtField> = BTreeSet::new();
    let mut retype_fields: BTreeSet<AdtField> = BTreeSet::new();
    let mut param_reaches_dealloc: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut param_reaches_retype: BTreeMap<JsName, u64> = BTreeMap::new();

    for name in &reach.reachable_non_rc_jir {
        let (Some(prov_info), Some(val_prov)) = (prov_info_map.get(name), val_prov_map.get(name))
        else {
            continue;
        };
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|i| i.jir.interns()),
        ) else {
            continue;
        };
        let func: &Func = func.borrow();
        let caller_ext = is_external(name);
        for &b_id in &prov_info.rpo_blocks {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                if let OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } = &op.kind
                {
                    if reach.raw_alloc_reach.non_rc()
                        && !eff_non_rc_raw_alloc
                        && !is_intercepted_tier_a_call(semantic, callee, interns, table, policy)
                        && callee_is_raw_dealloc_or_realloc(callee, interns)
                    {
                        if let Some(&ptr_arg) = args.first() {
                            let mask = param_reaches_dealloc.entry(name.clone()).or_insert(0);
                            let refined = refine_dealloc_prov_at_block(
                                &refine_cx, func, interns, prov_info, b_id, ptr_arg, val_prov,
                            );
                            if let Err(err) = check_prov_at_sink(
                                &refined,
                                false,
                                caller_ext,
                                &mut dealloc_fields,
                                mask,
                                &format!("{name}: dealloc/realloc"),
                            ) {
                                eff_non_rc_raw_alloc = true;
                                debug_reason = Some(err);
                            }
                        } else {
                            eff_non_rc_raw_alloc = true;
                            debug_reason = Some(format!("{name}: dealloc/realloc missing ptr arg"));
                        }
                    }
                } else if let OpKind::Cast {
                    kind, v, from, to, ..
                } = &op.kind
                {
                    if !byte_buf_retyped
                        && is_tier_a_byte_retype_cast(&interns.types, pod_flat, *kind, *from, *to)
                    {
                        let mask = param_reaches_retype.entry(name.clone()).or_insert(0);
                        if let Err(err) = check_prov_at_sink(
                            &val_prov[v.0 as usize],
                            true,
                            caller_ext,
                            &mut retype_fields,
                            mask,
                            &format!("{name}: byte retype cast"),
                        ) {
                            byte_buf_retyped = true;
                            if debug_reason.is_none() {
                                debug_reason = Some(err);
                            }
                        }
                    }
                }
            }
        }
    }

    // Propagate parameter sink demands backward to direct callers to exact convergence.
    loop {
        let mut changed = false;
        let snapshot_dealloc = param_reaches_dealloc.clone();
        let snapshot_retype = param_reaches_retype.clone();
        for name in &reach.reachable_non_rc_jir {
            let (Some(prov_info), Some(val_prov)) =
                (prov_info_map.get(name), val_prov_map.get(name))
            else {
                continue;
            };
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(name),
                table.get(name).and_then(|i| i.jir.interns()),
            ) else {
                continue;
            };
            let func: &Func = func.borrow();
            let caller_ext = is_external(name);
            for &b_id in &prov_info.rpo_blocks {
                let Some(block) = func.blocks.get(b_id) else {
                    continue;
                };
                for op in block.all_ops() {
                    let OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } = &op.kind
                    else {
                        continue;
                    };
                    let RCallee::Direct { link_name, .. } = callee else {
                        continue;
                    };
                    if is_intercepted_tier_a_call(semantic, callee, interns, table, policy) {
                        continue;
                    }
                    let Some(cname) = interns.str(*link_name) else {
                        continue;
                    };
                    if !eff_non_rc_raw_alloc {
                        if let Some(&dmask) = snapshot_dealloc.get(cname) {
                            let mut m = dmask;
                            while m != 0 {
                                let idx = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let Some(&arg) = args.get(idx) else {
                                    eff_non_rc_raw_alloc = true;
                                    debug_reason =
                                        Some(format!("{name}: missing dealloc arg {idx}"));
                                    break;
                                };
                                let prev_fields = dealloc_fields.len();
                                let entry = param_reaches_dealloc.entry(name.clone()).or_insert(0);
                                let prev_mask = *entry;
                                let refined = refine_dealloc_prov_at_block(
                                    &refine_cx, func, interns, prov_info, b_id, arg, val_prov,
                                );
                                if let Err(err) = check_prov_at_sink(
                                    &refined,
                                    false,
                                    caller_ext,
                                    &mut dealloc_fields,
                                    entry,
                                    &format!("{name}: caller dealloc arg {idx} -> `{cname}`"),
                                ) {
                                    eff_non_rc_raw_alloc = true;
                                    debug_reason = Some(err);
                                    break;
                                }
                                if *entry != prev_mask || dealloc_fields.len() != prev_fields {
                                    changed = true;
                                }
                            }
                        }
                    }
                    if !byte_buf_retyped {
                        if let Some(&rmask) = snapshot_retype.get(cname) {
                            let mut m = rmask;
                            while m != 0 {
                                let idx = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let Some(&arg) = args.get(idx) else {
                                    byte_buf_retyped = true;
                                    if debug_reason.is_none() {
                                        debug_reason =
                                            Some(format!("{name}: missing retype arg {idx}"));
                                    }
                                    break;
                                };
                                let prev_fields = retype_fields.len();
                                let entry = param_reaches_retype.entry(name.clone()).or_insert(0);
                                let prev_mask = *entry;
                                if let Err(err) = check_prov_at_sink(
                                    &val_prov[arg.0 as usize],
                                    true,
                                    caller_ext,
                                    &mut retype_fields,
                                    entry,
                                    &format!("{name}: caller retype arg {idx} -> `{cname}`"),
                                ) {
                                    byte_buf_retyped = true;
                                    if debug_reason.is_none() {
                                        debug_reason = Some(err);
                                    }
                                    break;
                                }
                                if *entry != prev_mask || retype_fields.len() != prev_fields {
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Whole-program write/alias/cast audit for required ADT fields.
    if !eff_non_rc_raw_alloc && !dealloc_fields.is_empty() {
        if let Err(err) = audit_isolated_raw_fields(
            &dealloc_fields,
            table,
            funcs,
            policy,
            &prov_info_map,
            &val_prov_map,
            &cell_prov_map,
            &is_external,
        ) {
            eff_non_rc_raw_alloc = true;
            debug_reason = Some(format!("dealloc field audit failed: {err}"));
        }
    }
    if !byte_buf_retyped && !retype_fields.is_empty() {
        if let Err(err) = audit_isolated_raw_fields(
            &retype_fields,
            table,
            funcs,
            policy,
            &prov_info_map,
            &val_prov_map,
            &cell_prov_map,
            &is_external,
        ) {
            byte_buf_retyped = true;
            if debug_reason.is_none() {
                debug_reason = Some(format!("retype field audit failed: {err}"));
            }
        }
    }

    let mut vec_from_raw_disqualified_types = BTreeSet::new();
    let mut all_vecs_from_raw_disqualified = false;
    if reach.raw_alloc_reach.non_rc()
        && !eff_non_rc_raw_alloc
        && reach.native_vec_from_raw_parts_reachable
    {
        match verify_vec_from_raw_parts_tier_a_only(
            table,
            funcs,
            policy,
            reach,
            &prov_info_map,
            &is_external,
        ) {
            VecFromRawAudit::AllClean => {}
            VecFromRawAudit::DisqualifiedTypes { types, reason } => {
                vec_from_raw_disqualified_types = types;
                if debug_reason.is_none() {
                    debug_reason = Some(format!(
                        "vec_from_raw_parts per-type disqualification: {reason}"
                    ));
                }
            }
            VecFromRawAudit::DisqualifyAll(err) => {
                all_vecs_from_raw_disqualified = true;
                eff_non_rc_raw_alloc = true;
                debug_reason = Some(format!("vec_from_raw_parts tier-a audit failed: {err}"));
            }
        }
    }

    let isolated_raw_alloc_needs_byte_slice_ref =
        reach.raw_alloc_reach.non_rc() && !eff_non_rc_raw_alloc && !byte_views.raw_byte_derefs();

    TierAIsolation {
        non_rc_raw_alloc_reachable: eff_non_rc_raw_alloc,
        byte_buf_retyped_on_tier_a: byte_buf_retyped,
        isolated_raw_alloc_needs_byte_slice_ref,
        vec_from_raw_disqualified_types,
        all_vecs_from_raw_disqualified,
        debug_reason,
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive StandardOperation match required by wildcard_enum_match_arm"
)]
fn is_tier_a_ptr_producer(op: StandardOperation, policy: InterceptedOpPolicy) -> bool {
    use StandardOperation as S;
    match op {
        S::TypedAlloc | S::TypedRealloc | S::BoxNew => policy.typed_heap,
        S::RcAllocSlice | S::ArcAllocSlice => policy.rc_alloc_slice,
        S::NativeVecNew
        | S::NativeVecWithCapacity
        | S::NativeVecFromElemZeroed
        | S::NativeVecFromArray
        | S::NativeVecFromRawParts
        | S::NativeVecAsPtr
        | S::NativeVecAsMutPtr
        | S::NativeVecAsSlice
        | S::NativeVecAsMutSlice
        | S::NativeVecIntoBoxedSlice => policy.native_vec,
        S::NativeStrNew
        | S::NativeStrWithCapacity
        | S::NativeStrFromStr
        | S::NativeStrAsStr
        | S::NativeStrFromVec
        | S::NativeStrIntoBytes
        | S::NativeStrToAsciiLowercase
        | S::NativeStrToAsciiUppercase
        | S::NativeStrRepeat => policy.native_string,
        // All other standard operations do not directly produce a Tier-A heap buffer pointer.
        S::VecNew
        | S::VecWithCapacity
        | S::VecLen
        | S::VecCapacity
        | S::VecPush
        | S::VecClear
        | S::VecReserve
        | S::VecAsSlice
        | S::VecAsMutSlice
        | S::VecPop
        | S::VecIsEmpty
        | S::VecRemove
        | S::VecIndex
        | S::VecIndexMut
        | S::VecDrop
        | S::StringNew
        | S::StringWithCapacity
        | S::StringLen
        | S::StringCapacity
        | S::StringPush
        | S::StringPushStr
        | S::StringClear
        | S::StringAsStr
        | S::StringDrop
        | S::SliceSwap
        | S::StringFmtWriteStr
        | S::StringFmtWriteChar
        | S::StringFmtWriteFmt
        | S::F64SpecToString
        | S::IntToString
        | S::BoolToString
        | S::CharToString
        | S::FormatArgumentNewDisplay
        | S::FormatArgsNew
        | S::FormatArgsToString
        | S::BoxDrop
        | S::StrLen
        | S::StrIsCharBoundary
        | S::StrStartsWith
        | S::StrEndsWith
        | S::StrFind
        | S::StrRFind
        | S::StrContains
        | S::StrIndex
        | S::StrEq
        | S::StrCmp
        | S::StrStripPrefix
        | S::StrStripSuffix
        | S::StrTrim
        | S::StrTrimStart
        | S::StrTrimEnd
        | S::StrGet
        | S::StrPartialCmp
        | S::StrIsAscii
        | S::SliceIsAscii
        | S::FormatArgumentNewLowerHex
        | S::FormatArgumentNewUpperHex
        | S::F64FromStr
        | S::F32FromStr
        | S::SliceSort
        | S::SliceSortCmp
        | S::StrToLowercase
        | S::StrToUppercase
        | S::StrByteAt
        | S::StrSliceUnchecked
        | S::VecPushMut
        | S::VecReserveExact
        | S::VecShrinkToFit
        | S::VecTruncate
        | S::VecResize
        | S::VecSwapRemove
        | S::VecFromElem
        | S::VecExtendFromSlice
        | S::VecClone
        | S::SliceToVec
        | S::VecRangeIndex
        | S::VecRangeIndexMut
        | S::VecFromBoxArray
        | S::VecIter
        | S::VecIterMut
        | S::VecReplace
        | S::VecMemSwap
        | S::BTreeMapNew
        | S::BTreeMapLen
        | S::BTreeMapIsEmpty
        | S::BTreeMapClear
        | S::BTreeMapContainsKey
        | S::BTreeMapGet
        | S::BTreeMapGetMut
        | S::BTreeMapInsert
        | S::BTreeMapRemove
        | S::BTreeMapDrop
        | S::TypedDealloc
        | S::TypedDeallocRaw
        | S::NativeStrLen
        | S::NativeStrCapacity
        | S::NativeStrPushStr
        | S::NativeStrPush
        | S::NativeStrClear
        | S::NativeStrTruncate
        | S::NativeStrReserve
        | S::NativeStrShrinkTo
        | S::NativeStrReplaceSlice
        | S::NativeStrExtendWithin
        | S::NativeStrCloneFrom
        | S::BstrEq
        | S::BstrCmp
        | S::BstrStartsWith
        | S::BstrEndsWith
        | S::BstrContains
        | S::BstrFindChar
        | S::BstrRfindChar
        | S::BstrFindStr
        | S::BstrRfindStr
        | S::NativeVecCapacity
        | S::NativeVecReserve
        | S::NativeVecReserveExact
        | S::NativeVecTryReserve
        | S::NativeVecTryReserveExact
        | S::NativeVecShrinkTo
        | S::NativeVecTryShrinkTo
        | S::NativeVecGrowOne
        | S::NativeVecPush
        | S::NativeVecPushMut
        | S::NativeVecPop
        | S::BTreeMapIter
        | S::BTreeMapIterNext
        | S::BTreeMapIterNextBack
        | S::BTreeMapIterSizeHint
        | S::BTreeMapIterLen
        | S::BTreeMapIterClone
        | S::BTreeMapIterDefault
        | S::BTreeMapKeys
        | S::BTreeMapKeysNext
        | S::BTreeMapKeysNextBack
        | S::BTreeMapKeysSizeHint
        | S::BTreeMapKeysLen
        | S::BTreeMapKeysClone
        | S::BTreeMapKeysDefault
        | S::BTreeMapValues
        | S::BTreeMapValuesNext
        | S::BTreeMapValuesNextBack
        | S::BTreeMapValuesSizeHint
        | S::BTreeMapValuesLen
        | S::BTreeMapValuesClone
        | S::BTreeMapValuesDefault
        | S::BTreeMapIntoIter
        | S::BTreeMapIntoIterNext
        | S::BTreeMapIntoIterNextBack
        | S::BTreeMapIntoIterSizeHint
        | S::BTreeMapIntoIterLen
        | S::BTreeMapIntoIterDrop
        | S::BTreeMapIntoIterDefault
        | S::BTreeMapClone
        | S::TypeIdEq
        | S::TypeIdPartialEq
        | S::TypeIdPartialNe
        | S::RcNew
        | S::RcClone
        | S::RcDeref
        | S::RcDrop
        | S::RefCellNew
        | S::RefCellBorrow
        | S::RefCellBorrowMut
        | S::RefCellIntoInner
        | S::RefCellGetMut
        | S::RefCellReplace
        | S::RefCellRefDeref
        | S::RefCellRefMutDeref
        | S::RefCellRefMutDerefMut
        | S::StrFromUtf16
        | S::StrEncodeUtf16
        | S::EncodeUtf16Next
        | S::EncodeUtf16SizeHint
        | S::EncodeUtf16Count
        | S::VecFromEncodeUtf16
        | S::VecExtendEncodeUtf16
        | S::MutexNew
        | S::MutexLock
        | S::MutexTryLock
        | S::MutexIntoInner
        | S::MutexGetMut
        | S::MutexIsPoisoned
        | S::MutexClearPoison
        | S::MutexGuardDeref
        | S::MutexGuardDerefMut
        | S::RwLockNew
        | S::RwLockRead
        | S::RwLockTryRead
        | S::RwLockWrite
        | S::RwLockTryWrite
        | S::RwLockIntoInner
        | S::RwLockGetMut
        | S::RwLockIsPoisoned
        | S::RwLockClearPoison
        | S::RwLockReadGuardDeref
        | S::RwLockWriteGuardDeref
        | S::RwLockWriteGuardDerefMut
        | S::StrFromUtf16Lossy
        | S::StrEqIgnoreAsciiCase
        | S::StrTrimAscii
        | S::StrTrimAsciiStart
        | S::StrTrimAsciiEnd
        | S::StrReplace
        | S::StrReplacen
        | S::StrSplitOnce
        | S::StrRsplitOnce
        | S::StrChars
        | S::CharsNext
        | S::CharsNextBack
        | S::CharsCount
        | S::CharsAsStr
        | S::CharsSizeHint
        | S::SliceContainsU8
        | S::SliceStartsWithU8
        | S::SliceEndsWithU8
        | S::RcFromVec
        | S::RcFromSliceCopy
        | S::RcFromBox
        | S::RcFromStr
        | S::RcFromString
        | S::RcSameAlloc
        | S::NativeStrPop
        | S::SliceReverse
        | S::SliceStartsWithU16
        | S::SliceEndsWithU16
        | S::SliceEqU16
        | S::SliceCmpU16
        | S::VecExtendFromVec => false,
    }
}

#[derive(Clone, Copy)]
enum ValDefSite {
    Param(usize),
    BlockParam(RBlockId, usize),
    Op(RBlockId, usize),
}

struct FnBackwardIndex {
    defs: Vec<Option<ValDefSite>>,
    cell_writes: Vec<Vec<ValueId>>,
    cell_swapped: Vec<bool>,
}

impl FnBackwardIndex {
    fn build(func: &Func, info: &FnProvInfo, interns: &Interns) -> Self {
        let mut defs = vec![None; func.values.len()];
        for (idx, &p) in func.params().iter().enumerate() {
            defs[p.0 as usize] = Some(ValDefSite::Param(idx));
        }
        let mut cell_writes = vec![Vec::new(); func.cells.len()];
        let mut cell_swapped = vec![false; func.cells.len()];
        for &b_id in &info.rpo_blocks {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for (p_idx, &bp) in block.params.iter().enumerate() {
                if defs[bp.0 as usize].is_none() {
                    defs[bp.0 as usize] = Some(ValDefSite::BlockParam(b_id, p_idx));
                }
            }
            for (op_idx, op) in block.all_ops().enumerate() {
                if let Some(res) = op.result {
                    defs[res.0 as usize] = Some(ValDefSite::Op(b_id, op_idx));
                }
                if let OpKind::CellStore { cell, v } = &op.kind {
                    cell_writes[cell.0 as usize].push(*v);
                } else if let OpKind::StoreThrough { ptr, v } = &op.kind {
                    if let Some(c) = info.cell_alias[ptr.0 as usize] {
                        cell_writes[c.0 as usize].push(*v);
                    }
                } else if let OpKind::Intrinsic { name, args, .. } = &op.kind {
                    if interns.str(*name) == Some("typed_swap_nonoverlapping") && args.len() >= 2 {
                        if let Some(c) = info.cell_alias[args[0].0 as usize] {
                            cell_swapped[c.0 as usize] = true;
                        }
                        if let Some(c) = info.cell_alias[args[1].0 as usize] {
                            cell_swapped[c.0 as usize] = true;
                        }
                    }
                }
            }
        }
        Self {
            defs,
            cell_writes,
            cell_swapped,
        }
    }
}

enum VecFromRawAudit {
    AllClean,
    DisqualifiedTypes {
        types: BTreeSet<TypeId>,
        reason: String,
    },
    DisqualifyAll(String),
}

/// Fail-closed backward origin verifier proving per `Vec<T, Global>` type whether every reachable
/// `Vec::from_raw_parts` (`StandardOperation::NativeVecFromRawParts`) receives a pointer
/// originating strictly from Tier-A heap allocations (`BoxNew` / `TypedAlloc` / `TypedRealloc` /
/// `NativeVec*` / `NativeStr*`) or compile-time `Const`/dangling pointers — never from raw
/// `__rust_alloc` / World-2 blocks.
fn verify_vec_from_raw_parts_tier_a_only<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    policy: InterceptedOpPolicy,
    reach: &ReachOutcome,
    prov_info_map: &BTreeMap<JsName, FnProvInfo>,
    is_external: &impl Fn(&JsName) -> bool,
) -> VecFromRawAudit {
    // 1. Collect all reachable `NativeVecFromRawParts` pointer arguments AND build direct-caller map.
    let mut seeds: Vec<(JsName, ValueId, Option<TypeId>)> = Vec::new();
    let mut direct_callers: BTreeMap<JsName, Vec<(JsName, Vec<ValueId>)>> = BTreeMap::new();

    for name in &reach.reachable_non_rc_jir {
        let (Some(info), Some(Ok(func)), Some(interns)) = (
            prov_info_map.get(name),
            funcs.get(name),
            table.get(name).and_then(|i| i.jir.interns()),
        ) else {
            continue;
        };
        let func: &Func = func.borrow();
        let types = &interns.types;
        for &b_id in &info.rpo_blocks {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                let OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } = &op.kind
                else {
                    continue;
                };
                let std_op = if let CallSemantic::Standard(sop) = semantic {
                    Some(*sop)
                } else if let RCallee::Direct { link_name, .. } = callee {
                    item_std_op(interns.str(*link_name).and_then(|s| table.get(s)))
                } else {
                    None
                };
                if std_op == Some(StandardOperation::NativeVecFromRawParts) {
                    let Some(&ptr_arg) = args.first() else {
                        return VecFromRawAudit::DisqualifyAll(format!(
                            "{name}: NativeVecFromRawParts missing ptr arg"
                        ));
                    };
                    let ret_vec_ty = op
                        .result
                        .and_then(|r| func.ty(r))
                        .filter(|&ty| super::containers::is_global_vec_ty(types, ty))
                        .map(|ty| types.peeled(ty));
                    seeds.push((name.clone(), ptr_arg, ret_vec_ty));
                    continue;
                }
                if is_intercepted_tier_a_call(semantic, callee, interns, table, policy) {
                    continue;
                }
                if let RCallee::Direct { link_name, .. } = callee {
                    if let Some(cname) = interns.str(*link_name) {
                        direct_callers
                            .entry(JsName::new(cname.to_owned()))
                            .or_default()
                            .push((name.clone(), args.clone()));
                    }
                }
            }
        }
    }

    if seeds.is_empty() {
        return VecFromRawAudit::DisqualifyAll(
            "native_vec_from_raw_parts_reachable set without JIR call site".to_owned(),
        );
    }

    let mut fn_indices: BTreeMap<JsName, FnBackwardIndex> = BTreeMap::new();
    let mut disqualified_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut first_reason: Option<String> = None;

    for (seed_fn, seed_ptr, ret_vec_ty) in seeds {
        if let Err(err) = audit_single_vec_from_raw_seed(
            seed_fn,
            seed_ptr,
            table,
            funcs,
            policy,
            prov_info_map,
            &direct_callers,
            &mut fn_indices,
            is_external,
        ) {
            if let Some(vty) = ret_vec_ty {
                disqualified_types.insert(vty);
                if first_reason.is_none() {
                    first_reason = Some(err);
                }
            } else {
                return VecFromRawAudit::DisqualifyAll(err);
            }
        }
    }

    if disqualified_types.is_empty() {
        VecFromRawAudit::AllClean
    } else {
        VecFromRawAudit::DisqualifiedTypes {
            types: disqualified_types,
            reason: first_reason.unwrap_or_default(),
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-seed backward audit helper sharing precomputed caller and backward indices"
)]
#[expect(
    clippy::too_many_lines,
    reason = "fail-closed backward worklist over every pointer-producing JIR op"
)]
fn audit_single_vec_from_raw_seed<F: std::borrow::Borrow<Func>>(
    seed_fn: JsName,
    seed_ptr: ValueId,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    policy: InterceptedOpPolicy,
    prov_info_map: &BTreeMap<JsName, FnProvInfo>,
    direct_callers: &BTreeMap<JsName, Vec<(JsName, Vec<ValueId>)>>,
    fn_indices: &mut BTreeMap<JsName, FnBackwardIndex>,
    is_external: &impl Fn(&JsName) -> bool,
) -> Result<(), String> {
    const MAX_FIELD_DEPTH: usize = 4;
    const MAX_WORKLIST_STATES: usize = 4096;

    let mut visited: BTreeSet<(JsName, ValueId, Vec<u32>)> = BTreeSet::new();
    let mut queue: VecDeque<(JsName, ValueId, Vec<u32>)> = VecDeque::new();
    let init_key = (seed_fn, seed_ptr, Vec::new());
    visited.insert(init_key.clone());
    queue.push_back(init_key);

    let mut steps = 0usize;
    while let Some((fname, val, mut fpath)) = queue.pop_front() {
        steps += 1;
        if steps > MAX_WORKLIST_STATES {
            return Err(format!("{fname}: backward audit exceeded state limit"));
        }
        let (Some(info), Some(Ok(func)), Some(interns)) = (
            prov_info_map.get(&fname),
            funcs.get(&fname),
            table.get(&fname).and_then(|i| i.jir.interns()),
        ) else {
            return Err(format!("{fname}: missing JIR body during backward audit"));
        };
        let func: &Func = func.borrow();
        let types = &interns.types;

        if fpath.is_empty() && func.ty(val).is_some_and(|t| types.is_zst(t)) {
            continue;
        }

        let idx_entry = fn_indices
            .entry(fname.clone())
            .or_insert_with(|| FnBackwardIndex::build(func, info, interns));

        let Some(def_site) = idx_entry.defs.get(val.0 as usize).copied().flatten() else {
            return Err(format!("{fname}: undefined value v{}", val.0));
        };

        let mut push_state = |next_fn: JsName, next_val: ValueId, next_path: Vec<u32>| {
            let key = (next_fn, next_val, next_path);
            if visited.insert(key.clone()) {
                queue.push_back(key);
            }
        };

        match def_site {
            ValDefSite::Param(p_idx) => {
                if is_external(&fname) {
                    return Err(format!("{fname}: param {p_idx} on external/addr-taken fn"));
                }
                let Some(callers) = direct_callers.get(&fname) else {
                    return Err(format!("{fname}: param {p_idx} has no direct callers"));
                };
                for (caller_name, caller_args) in callers {
                    let Some(&arg) = caller_args.get(p_idx) else {
                        return Err(format!(
                            "{caller_name}: missing arg {p_idx} calling `{fname}`"
                        ));
                    };
                    push_state(caller_name.clone(), arg, fpath.clone());
                }
            }
            ValDefSite::BlockParam(target_b, p_idx) => {
                let mut found_pred = false;
                for &pred_b in &info.rpo_blocks {
                    let Some(pblock) = func.blocks.get(pred_b) else {
                        continue;
                    };
                    for (edge_target, edge_args) in pblock.term.edges() {
                        if edge_target == target_b {
                            found_pred = true;
                            let Some(&arg) = edge_args.get(p_idx) else {
                                return Err(format!("{fname}: missing block param arg {p_idx}"));
                            };
                            push_state(fname.clone(), arg, fpath.clone());
                        }
                    }
                }
                if !found_pred {
                    return Err(format!(
                        "{fname}: block param with no reachable predecessor"
                    ));
                }
            }
            ValDefSite::Op(b_id, op_idx) => {
                let Some(op) = func.blocks.get(b_id).and_then(|b| b.op(op_idx)) else {
                    return Err(format!("{fname}: missing op {op_idx}"));
                };
                match &op.kind {
                    OpKind::Const(_) => {}
                    OpKind::Copy(v) | OpKind::Move(v) => {
                        push_state(fname, *v, fpath);
                    }
                    OpKind::Cast { kind, v, from, to } => {
                        if !matches!(
                            kind,
                            CastKind::PtrToPtr
                                | CastKind::PointerCoercion
                                | CastKind::Transmute
                                | CastKind::Subtype
                        ) {
                            return Err(format!("{fname}: unsupported op producing ptr"));
                        }
                        if fpath.is_empty()
                            || types.peeled(*from) == types.peeled(*to)
                            || (is_single_field_wrapper(types, *from)
                                && is_single_field_wrapper(types, *to))
                        {
                            push_state(fname, *v, fpath);
                        } else {
                            return Err(format!(
                                "{fname}: cast with non-empty field path ({:?})",
                                op.kind
                            ));
                        }
                    }
                    OpKind::Binary { op: bop, l, .. } => {
                        if *bop == BinaryOp::Offset && fpath.is_empty() {
                            push_state(fname, *l, fpath);
                        } else {
                            return Err(format!("{fname}: unsupported op producing ptr"));
                        }
                    }
                    OpKind::SliceView { ptr, .. } => {
                        if fpath.is_empty() {
                            push_state(fname, *ptr, fpath);
                        } else {
                            return Err(format!("{fname}: unsupported op producing ptr"));
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } => {
                        if !fpath.is_empty() {
                            return Err(format!("{fname}: unsupported op producing ptr"));
                        }
                        if matches!(
                            interns.str(*name),
                            Some("offset" | "arith_offset" | "ptr_mask")
                        ) {
                            let Some(&p) = args.first() else {
                                return Err(format!("{fname}: pointer intrinsic missing arg"));
                            };
                            push_state(fname, p, fpath);
                        } else {
                            return Err(format!(
                                "{fname}: unsupported intrinsic `{}`",
                                interns.str(*name).unwrap_or("?")
                            ));
                        }
                    }
                    OpKind::Field { base, field, .. } => {
                        if fpath.len() >= MAX_FIELD_DEPTH {
                            return Err(format!("{fname}: field path depth limit exceeded"));
                        }
                        fpath.push(*field);
                        push_state(fname, *base, fpath);
                    }
                    OpKind::Aggregate { ty, fields, .. } => {
                        if let Some(f_idx) = fpath.pop() {
                            let Some(&fv) = fields.get(f_idx as usize) else {
                                return Err(format!("{fname}: aggregate missing field {f_idx}"));
                            };
                            push_state(fname, fv, fpath);
                        } else if is_single_field_wrapper(types, *ty) {
                            let mut non_zst = fields
                                .iter()
                                .copied()
                                .filter(|f| func.ty(*f).is_none_or(|t| !types.is_zst(t)));
                            let Some(only) = non_zst.next() else {
                                continue;
                            };
                            if non_zst.next().is_some() {
                                return Err(format!(
                                    "{fname}: multi-non-zst aggregate with empty field path"
                                ));
                            }
                            push_state(fname, only, fpath);
                        } else {
                            return Err(format!("{fname}: aggregate with empty field path"));
                        }
                    }
                    OpKind::SetField { base, field, v, .. } => {
                        if fpath.last() == Some(field) {
                            fpath.pop();
                            push_state(fname, *v, fpath);
                        } else if !fpath.is_empty() {
                            push_state(fname, *base, fpath);
                        } else if func
                            .ty(*base)
                            .is_some_and(|bt| is_single_field_wrapper(types, bt))
                        {
                            push_state(fname, *v, fpath);
                        } else {
                            return Err(format!("{fname}: SetField with empty field path"));
                        }
                    }
                    OpKind::CellLoad(c) => {
                        let ci = c.0 as usize;
                        if info.cell_addr_escaped[ci] || idx_entry.cell_swapped[ci] {
                            return Err(format!("{fname}: load from escaped/swapped cell c{ci}"));
                        }
                        if idx_entry.cell_writes[ci].is_empty() {
                            return Err(format!("{fname}: load from unwritten cell c{ci}"));
                        }
                        for &wv in &idx_entry.cell_writes[ci] {
                            push_state(fname.clone(), wv, fpath.clone());
                        }
                    }
                    OpKind::Deref(ptr) => {
                        if let Some(c) = info.cell_alias[ptr.0 as usize] {
                            let ci = c.0 as usize;
                            if info.cell_addr_escaped[ci] || idx_entry.cell_swapped[ci] {
                                return Err(format!(
                                    "{fname}: deref of escaped/swapped cell c{ci}"
                                ));
                            }
                            if idx_entry.cell_writes[ci].is_empty() {
                                return Err(format!("{fname}: deref of unwritten cell c{ci}"));
                            }
                            for &wv in &idx_entry.cell_writes[ci] {
                                push_state(fname.clone(), wv, fpath.clone());
                            }
                        } else if let Some(v) = info.val_alias[ptr.0 as usize] {
                            if info.val_addr_escaped[v.0 as usize] {
                                return Err(format!("{fname}: deref of escaped value v{}", v.0));
                            }
                            push_state(fname, v, fpath);
                        } else {
                            return Err(format!("{fname}: deref of non-local pointer"));
                        }
                    }
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                        if !fpath.is_empty() {
                            return Err(format!("{fname}: unsupported op producing ptr"));
                        }
                        // Handle `&raw mut **box_val` / `&(*ptr)[..]` where `path` has a single
                        // `Proj::Deref`, preceded only by `Proj::Field` projections (e.g.
                        // `ManuallyDrop<Box<[T]>>`), and followed only by slice/index projections.
                        let Some(deref_pos) = path.iter().position(|p| matches!(p, Proj::Deref))
                        else {
                            return Err(format!("{fname}: local stack view without Deref"));
                        };
                        let before_ok = path[..deref_pos]
                            .iter()
                            .all(|p| matches!(p, Proj::Field { .. }));
                        let after_ok = path[deref_pos + 1..].iter().all(|p| {
                            matches!(
                                p,
                                Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. }
                            )
                        });
                        if !before_ok || !after_ok || deref_pos > MAX_FIELD_DEPTH {
                            return Err(format!("{fname}: complex view projection path"));
                        }
                        let mut next_path: Vec<u32> = Vec::with_capacity(deref_pos);
                        for p in path[..deref_pos].iter().rev() {
                            if let Proj::Field { field, .. } = p {
                                next_path.push(*field);
                            }
                        }
                        match root {
                            Root::Value(rv) => {
                                if info.val_addr_escaped[rv.0 as usize] {
                                    return Err(format!(
                                        "{fname}: view deref of escaped value v{}",
                                        rv.0
                                    ));
                                }
                                push_state(fname, *rv, next_path);
                            }
                            Root::Cell(c) => {
                                let ci = c.0 as usize;
                                if info.cell_addr_escaped[ci] || idx_entry.cell_swapped[ci] {
                                    return Err(format!(
                                        "{fname}: view deref of escaped/swapped cell c{ci}"
                                    ));
                                }
                                if idx_entry.cell_writes[ci].is_empty() {
                                    return Err(format!(
                                        "{fname}: view deref of unwritten cell c{ci}"
                                    ));
                                }
                                for &wv in &idx_entry.cell_writes[ci] {
                                    push_state(fname.clone(), wv, next_path.clone());
                                }
                            }
                        }
                    }
                    OpKind::Call {
                        callee, semantic, ..
                    } => {
                        let std_op = if let CallSemantic::Standard(sop) = semantic {
                            Some(*sop)
                        } else if let RCallee::Direct { link_name, .. } = callee {
                            item_std_op(interns.str(*link_name).and_then(|s| table.get(s)))
                        } else {
                            None
                        };
                        if std_op.is_some_and(|sop| is_tier_a_ptr_producer(sop, policy)) {
                            continue;
                        }
                        let RCallee::Direct { link_name, .. } = callee else {
                            return Err(format!("{fname}: non-direct call produces ptr"));
                        };
                        let Some(cname) = interns.str(*link_name) else {
                            return Err(format!("{fname}: missing callee link name"));
                        };
                        if is_raw_alloc_producer_shim(cname) {
                            return Err(format!("{fname}: reaches raw alloc `{cname}`"));
                        }
                        let cjs = JsName::new(cname.to_owned());
                        let (Some(cinfo), Some(Ok(cfunc))) =
                            (prov_info_map.get(&cjs), funcs.get(&cjs))
                        else {
                            return Err(format!("{fname}: opaque callee `{cname}`"));
                        };
                        let cfunc: &Func = cfunc.borrow();
                        for &cb_id in &cinfo.rpo_blocks {
                            let Some(cblock) = cfunc.blocks.get(cb_id) else {
                                continue;
                            };
                            if let RTerm::Return(Some(ret_v)) = &cblock.term {
                                push_state(cjs.clone(), *ret_v, fpath.clone());
                            }
                        }
                    }
                    // Fail closed on any other op producing a pointer for `Vec::from_raw_parts`.
                    OpKind::Repeat { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellStore { .. }
                    | OpKind::StoreThrough { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => {
                        return Err(format!("{fname}: unsupported op producing ptr"));
                    }
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::heap::{analyze_reachable_with_str_prov_and_pod_flat_ex, TypedHeapMode};
    use crate::item::{AllocatorProvider, ItemKind, LinkJir};
    use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};
    use mires_jir_ssa::repr::{Carrier, Op, RBlock, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, FnBody, ItemId, Signature,
    };
    use mires_object::jir::types::{
        AdtMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts,
        PointerForm, TypeDescriptor, VariantDescriptor, WireEnumRepr,
    };
    use mires_object::object::Linkage;

    fn make_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
        let id = TypeId(id);
        let int = if let TypeKind::Integer { signed, width } = kind {
            Some(IntFacts { signed, width })
        } else {
            None
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                int,
                is_indirect,
                needs_clone: is_indirect,
                peeled: id,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        }
    }

    fn ptr_desc(id: u128, pointee: TypeId, form: PointerForm) -> TypeDescriptor {
        let mut d = make_desc(
            id,
            TypeKind::RawPointer {
                pointee,
                mutable: true,
            },
            4,
            false,
        );
        d.js.pointer_form = Some(form);
        d
    }

    #[test]
    fn tier_a_byte_retype_allows_one_byte_to_u8_and_pod_flat_while_failing_closed_on_bool_retype() {
        let mut table = TypeTable::default();
        let u8_ty = TypeId(1);
        let i8_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let enum1_ty = TypeId(4);
        let ind_byte_ty = TypeId(5);
        let pod_ty = TypeId(6);
        let non_pod_ty = TypeId(7);
        let dyn_ty = TypeId(8);
        let slice_bool_ty = TypeId(9);
        let u32_ty = TypeId(10);

        table.insert(make_desc(
            u8_ty.0,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        table.insert(make_desc(
            i8_ty.0,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        table.insert(make_desc(bool_ty.0, TypeKind::Bool, 1, false));
        table.insert(make_desc(
            u32_ty.0,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));

        let mut enum1 = make_desc(
            enum1_ty.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    variants: vec![
                        VariantDescriptor {
                            name: mires_object::jir::StrId(0),
                            logical_discr: 0,
                            fields: Vec::new(),
                        },
                        VariantDescriptor {
                            name: mires_object::jir::StrId(0),
                            logical_discr: 1,
                            fields: Vec::new(),
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            1,
            false,
        );
        enum1.js.enum_repr = Some(WireEnumRepr::Number {
            width: IntWidth::W8,
            signed: false,
        });
        table.insert(enum1);

        table.insert(make_desc(
            ind_byte_ty.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 101,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: u8_ty,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            1,
            true,
        ));

        table.insert(make_desc(
            pod_ty.0,
            TypeKind::Tuple(vec![u8_ty, u8_ty, u8_ty, u8_ty]),
            4,
            true,
        ));
        table.insert(make_desc(
            non_pod_ty.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 102,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: u32_ty,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            4,
            true,
        ));
        table.insert(TypeDescriptor {
            id: dyn_ty,
            name: None,
            kind: TypeKind::Dynamic {
                principal: None,
                auto: Vec::new(),
            },
            layout: LayoutFacts::unknown(false),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                peeled: dyn_ty,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        });
        table.insert(TypeDescriptor {
            id: slice_bool_ty,
            name: None,
            kind: TypeKind::Slice(bool_ty),
            layout: LayoutFacts::unknown(false),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                peeled: slice_bool_ty,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        });

        let p_u8 = TypeId(20);
        let p_i8 = TypeId(21);
        let p_bool = TypeId(22);
        let p_enum1 = TypeId(23);
        let p_ind_byte = TypeId(24);
        let p_pod = TypeId(25);
        let p_non_pod = TypeId(26);
        let p_dyn = TypeId(27);
        let p_slice_bool = TypeId(28);
        for (id, pt, form) in [
            (p_u8.0, u8_ty, PointerForm::Slot),
            (p_i8.0, i8_ty, PointerForm::Slot),
            (p_bool.0, bool_ty, PointerForm::Slot),
            (p_enum1.0, enum1_ty, PointerForm::Slot),
            (p_ind_byte.0, ind_byte_ty, PointerForm::Slot),
            (p_pod.0, pod_ty, PointerForm::Slot),
            (p_non_pod.0, non_pod_ty, PointerForm::Slot),
            (p_dyn.0, dyn_ty, PointerForm::FatDyn),
            (p_slice_bool.0, slice_bool_ty, PointerForm::FatSlice),
        ] {
            table.insert(ptr_desc(id, pt, form));
        }

        let mut layouts = BTreeMap::new();
        layouts.insert(
            pod_ty,
            PodFlatLayout {
                elem: PodFlatElem::U8,
                len: 4,
                depth: 1,
                fields: (0..4)
                    .map(|offset| PodFlatFieldKind::ByteLeaf { offset })
                    .collect(),
                nested_pod_flat: Vec::new(),
            },
        );
        let pod_flat = PodFlatPlan::from_layouts(layouts);

        // `Box<bool>::drop`, `Box<[bool]>::drop`, `Box<Enum1>::drop`, `Box<dyn Trait>::drop` cast
        // `*mut T -> *mut u8` (identity in `cast.rs`, never `__rt.retype`).
        for (from, to, label) in [
            (p_bool, p_u8, "*mut bool -> *mut u8"),
            (p_slice_bool, p_u8, "*mut [bool] -> *mut u8"),
            (p_enum1, p_u8, "*mut Enum1 -> *mut u8"),
            (p_dyn, p_u8, "*mut dyn Trait -> *mut u8"),
            (p_u8, p_i8, "*mut u8 -> *mut i8"),
            (p_u8, p_pod, "*mut u8 -> *mut PodFlat"),
            (p_pod, p_u8, "*mut PodFlat -> *mut u8"),
            (p_pod, p_i8, "*mut PodFlat -> *mut i8"),
        ] {
            assert!(
                !is_tier_a_byte_retype_cast(&table, Some(&pod_flat), CastKind::PtrToPtr, from, to),
                "{label} must NOT trigger byte retype cast"
            );
        }

        // Fail-closed: casts that actually emit `__rt.retype` / `__rt.unscale_1_ind` / `__rt.unscale`.
        for (from, to, label) in [
            (p_u8, p_bool, "*mut u8 -> *mut bool"),
            (p_u8, p_enum1, "*mut u8 -> *mut Enum1"),
            (p_u8, p_ind_byte, "*mut u8 -> *mut IndirectByteStruct"),
            (p_pod, p_bool, "*mut PodFlat -> *mut bool"),
            (p_pod, p_non_pod, "*mut PodFlat -> *mut NonPodStruct"),
        ] {
            assert!(
                is_tier_a_byte_retype_cast(&table, Some(&pod_flat), CastKind::PtrToPtr, from, to),
                "{label} MUST trigger byte retype cast fail-closed"
            );
        }
    }

    fn build_box_drop_interns() -> (Interns, TypeId, TypeId, TypeId, TypeId, TypeId, TypeId) {
        let mut interns = Interns::default();
        let unit_ty = TypeId(1);
        let u8_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let enum1_ty = TypeId(4);
        let slice_bool_ty = TypeId(5);
        let dyn_ty = TypeId(6);
        let p_u8 = TypeId(10);
        let p_enum1 = TypeId(11);
        let p_slice_bool = TypeId(12);
        let p_dyn = TypeId(13);
        let p_bool = TypeId(14);

        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: make_desc(unit_ty.0, TypeKind::Tuple(Vec::new()), 0, false).js,
        });
        interns.types.insert(make_desc(
            u8_ty.0,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns
            .types
            .insert(make_desc(bool_ty.0, TypeKind::Bool, 1, false));
        let mut enum1 = make_desc(
            enum1_ty.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 200,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    variants: vec![
                        VariantDescriptor {
                            name: mires_object::jir::StrId(0),
                            logical_discr: 0,
                            fields: Vec::new(),
                        },
                        VariantDescriptor {
                            name: mires_object::jir::StrId(0),
                            logical_discr: 1,
                            fields: Vec::new(),
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            1,
            false,
        );
        enum1.js.enum_repr = Some(WireEnumRepr::Number {
            width: IntWidth::W8,
            signed: false,
        });
        interns.types.insert(enum1);
        interns.types.insert(TypeDescriptor {
            id: slice_bool_ty,
            name: None,
            kind: TypeKind::Slice(bool_ty),
            layout: LayoutFacts::unknown(false),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                peeled: slice_bool_ty,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        });
        interns.types.insert(TypeDescriptor {
            id: dyn_ty,
            name: None,
            kind: TypeKind::Dynamic {
                principal: None,
                auto: Vec::new(),
            },
            layout: LayoutFacts::unknown(false),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                peeled: dyn_ty,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        });
        for (id, pt, form) in [
            (p_u8.0, u8_ty, PointerForm::Slot),
            (p_enum1.0, enum1_ty, PointerForm::Slot),
            (p_slice_bool.0, slice_bool_ty, PointerForm::FatSlice),
            (p_dyn.0, dyn_ty, PointerForm::FatDyn),
            (p_bool.0, bool_ty, PointerForm::Slot),
        ] {
            interns.types.insert(ptr_desc(id, pt, form));
        }
        (interns, unit_ty, p_u8, p_enum1, p_slice_bool, p_dyn, p_bool)
    }

    #[test]
    fn box_drop_on_one_byte_enum_slice_bool_and_dyn_keeps_tier_a_and_native_vec() {
        let build_case = |retype_into_bool: bool| {
            let (mut interns, unit_ty, p_u8, p_enum1, p_slice_bool, p_dyn, p_bool) =
                build_box_drop_interns();
            let dealloc_str = interns.intern_str("mires_typed_dealloc_raw");
            let dealloc_item = ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                instantiation: 0,
            };

            let mut values = IndexVec::new();
            let v_enum = values.push(ValueDef {
                ty: p_enum1,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            let v_slice = values.push(ValueDef {
                ty: p_slice_bool,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            let v_dyn = values.push(ValueDef {
                ty: p_dyn,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            let v_u8_a = values.push(ValueDef {
                ty: p_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            let v_u8_b = values.push(ValueDef {
                ty: p_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            let v_u8_c = values.push(ValueDef {
                ty: p_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            let mut ops = vec![
                Op {
                    result: Some(v_u8_a),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: v_enum,
                        from: p_enum1,
                        to: p_u8,
                    },
                },
                Op {
                    result: Some(v_u8_b),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: v_slice,
                        from: p_slice_bool,
                        to: p_u8,
                    },
                },
                Op {
                    result: Some(v_u8_c),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: v_dyn,
                        from: p_dyn,
                        to: p_u8,
                    },
                },
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: dealloc_item,
                            link_name: dealloc_str,
                        },
                        args: vec![v_u8_a],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::TypedDeallocRaw),
                    },
                },
            ];
            if retype_into_bool {
                let v_retyped = values.push(ValueDef {
                    ty: p_bool,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                });
                ops.push(Op {
                    result: Some(v_retyped),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: v_u8_a,
                        from: p_u8,
                        to: p_bool,
                    },
                });
            }

            let entry_item = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                instantiation: 0,
            };
            let sig = Signature {
                arguments: vec![p_enum1, p_slice_bool, p_dyn],
                result: unit_ty,
                abi: AbiSignature::default(),
            };
            let mut blocks = IndexVec::new();
            blocks.push(RBlock {
                params: vec![v_enum, v_slice, v_dyn],
                plain_ops: ops,
                term: RTerm::Return(None),
            });
            let func = Func {
                item: entry_item,
                sig: sig.clone(),
                values,
                cells: IndexVec::new(),
                blocks,
            };

            let name = JsName::new("box_drop_root".to_owned());
            let body = Body::Function(FnBody {
                item: entry_item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: sig,
            });
            let linkage = Linkage::rooted(name.clone());
            let summary = crate::jir::summary::ItemSummary::synthetic_available(
                name.clone(),
                Some(entry_item),
            )
            .with_kind(ItemKind::Fn)
            .with_linkage(linkage.clone());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
                std::sync::Arc::new(interns),
            );
            let mut table = BTreeMap::new();
            table.insert(
                name.clone(),
                LinkItem {
                    name: name.clone(),
                    kind: ItemKind::Fn,
                    crate_name: "alloc".to_owned(),
                    debug_path: "alloc::boxed::Box::drop".to_owned(),
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage,
                    synthesized: None,
                    map: Default::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: AllocatorProvider::Default,
                    jir,
                },
            );
            let mut funcs = BTreeMap::new();
            funcs.insert(name.clone(), Ok(func));
            let native_bodies: BTreeMap<JsName, crate::plan::native_types::NativeBody> =
                BTreeMap::new();
            let mut opts = Opts::default();
            opts.optimizer = opts.optimizer.enabled();
            opts.roots.push(name.as_str().to_owned());
            analyze_reachable_with_str_prov_and_pod_flat_ex(
                &table,
                &funcs,
                &native_bodies,
                &opts,
                ByteViewPlan::ProxyFreeElideScalar,
                false,
                false,
                None,
            )
        };

        let clean = build_case(false);
        assert!(
            clean.plan.typed_heap_enabled,
            "Box<Enum1|bool|[bool]|dyn>::drop must keep typed_heap_enabled"
        );
        assert_eq!(clean.plan.typed_heap_mode, TypedHeapMode::Unregistered);
        assert!(
            clean.plan.native_vec_enabled,
            "Box<Enum1|bool|[bool]|dyn>::drop must keep native_vec_enabled"
        );

        let retyped = build_case(true);
        assert_ne!(
            retyped.plan.typed_heap_mode,
            TypedHeapMode::Unregistered,
            "*mut u8 -> *mut bool with Top provenance must NOT stay Unregistered"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "four-case Tier-A isolation fixture test constructing full JIR tables inline"
    )]
    fn vec_from_raw_parts_and_non_mutating_expose_transmute_preserve_tier_a_and_fail_closed() {
        use crate::analysis::heap::HeapPlan;
        use mires_object::jir::semantic::ConstTree;

        #[derive(Clone, Copy)]
        enum Case {
            TierABoxNew,
            RawAlloc,
            NonMutatingExposeTransmute,
            DerefedTransmute,
        }

        let run_case = |case: Case| {
            let mut interns = Interns::new();
            let s_raw_tbl = interns.intern_str("RawTbl");
            let s_ptr_fld = interns.intern_str("ptr");
            let s_cap_fld = interns.intern_str("cap");
            let s_arc_inner = interns.intern_str("ArcInner");
            let s_strong = interns.intern_str("strong");
            let s_data = interns.intern_str("data");
            let s_alloc = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
            let s_dealloc = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");
            let s_box_new = interns.intern_str("alloc$alloc$mires_box_new$h1");
            let s_from_raw = interns.intern_str("alloc$vec$mires_vec_from_raw_parts$h1");

            let unit_ty = TypeId(1);
            let u8_ty = TypeId(2);
            let u32_ty = TypeId(3);
            let ptr_u8 = TypeId(4);
            let raw_tbl_ty = TypeId(5);
            let ptr_raw_tbl = TypeId(6);
            let arc_inner_ty = TypeId(7);
            let ptr_arc_inner = TypeId(8);
            let raw_tbl_def = DefinitionId {
                crate_id: 50,
                local_hash: 100,
            };
            let arc_inner_def = DefinitionId {
                crate_id: 50,
                local_hash: 101,
            };

            let mut raw_tbl_desc = make_desc(
                raw_tbl_ty.0,
                TypeKind::Adt {
                    def: raw_tbl_def,
                    args: Vec::new(),
                    meta: AdtMeta::default(),
                    kind: AdtKind::Struct {
                        name: s_raw_tbl,
                        fields: vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_ptr_fld),
                                ty: ptr_u8,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_cap_fld),
                                ty: u32_ty,
                                offset: 4,
                            },
                        ],
                    },
                },
                8,
                true,
            );
            raw_tbl_desc.name = Some(s_raw_tbl);

            let mut arc_inner_desc = make_desc(
                arc_inner_ty.0,
                TypeKind::Adt {
                    def: arc_inner_def,
                    args: Vec::new(),
                    meta: AdtMeta::default(),
                    kind: AdtKind::Struct {
                        name: s_arc_inner,
                        fields: vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_strong),
                                ty: u32_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_data),
                                ty: raw_tbl_ty,
                                offset: 4,
                            },
                        ],
                    },
                },
                8,
                true,
            );
            arc_inner_desc.name = Some(s_arc_inner);

            let mut ptr_u8_desc = make_desc(
                ptr_u8.0,
                TypeKind::RawPointer {
                    pointee: u8_ty,
                    mutable: true,
                },
                4,
                false,
            );
            ptr_u8_desc.js.pointer_form = Some(PointerForm::Slot);

            let mut ptr_raw_tbl_desc = make_desc(
                ptr_raw_tbl.0,
                TypeKind::RawPointer {
                    pointee: raw_tbl_ty,
                    mutable: false,
                },
                4,
                false,
            );
            ptr_raw_tbl_desc.js.pointer_form = Some(PointerForm::Slot);

            let mut ptr_arc_inner_desc = make_desc(
                ptr_arc_inner.0,
                TypeKind::RawPointer {
                    pointee: arc_inner_ty,
                    mutable: false,
                },
                4,
                false,
            );
            ptr_arc_inner_desc.js.pointer_form = Some(PointerForm::Slot);

            let types = TypeTable::from_vec(vec![
                make_desc(unit_ty.0, TypeKind::Tuple(Vec::new()), 0, false),
                make_desc(
                    u8_ty.0,
                    TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W8,
                    },
                    1,
                    false,
                ),
                make_desc(
                    u32_ty.0,
                    TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W32,
                    },
                    4,
                    false,
                ),
                ptr_u8_desc,
                raw_tbl_desc,
                ptr_raw_tbl_desc,
                arc_inner_desc,
                ptr_arc_inner_desc,
            ]);
            interns.types = types;

            let vdef = |ty: TypeId| ValueDef {
                ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            };

            let mut ops = vec![
                // v0 = const 16u32, v1 = const 8u32
                Op {
                    result: Some(ValueId(0)),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Scalar { bits: 16, bytes: 4 }),
                },
                Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Scalar { bits: 8, bytes: 4 }),
                },
                // v2 = __rust_alloc(16, 8) -> *mut u8
                Op {
                    result: Some(ValueId(2)),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 1,
                            },
                            symbol: s_alloc,
                        },
                        args: vec![ValueId(0), ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                },
                // v3 = RawTbl { ptr: v2, cap: v0 }
                Op {
                    result: Some(ValueId(3)),
                    origin: OriginId(0),
                    kind: OpKind::Aggregate {
                        ty: raw_tbl_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(2), ValueId(0)],
                    },
                },
                // v4 = v3.ptr
                Op {
                    result: Some(ValueId(4)),
                    origin: OriginId(0),
                    kind: OpKind::Field {
                        base: ValueId(3),
                        variant: None,
                        field: 0,
                    },
                },
                // __rust_dealloc(v4, 16, 8)
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 2,
                            },
                            symbol: s_dealloc,
                        },
                        args: vec![ValueId(4), ValueId(0), ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                },
            ];
            let mut values = vec![
                vdef(u32_ty),
                vdef(u32_ty),
                vdef(ptr_u8),
                vdef(raw_tbl_ty),
                vdef(ptr_u8),
            ];

            match case {
                Case::TierABoxNew => {
                    // v5 = BoxNew(v0) -> *mut u8, then NativeVecFromRawParts(v5, v0, v0)
                    ops.push(Op {
                        result: Some(ValueId(5)),
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 2,
                                        local_hash: 10,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_box_new,
                            },
                            args: vec![ValueId(0)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                        },
                    });
                    ops.push(Op {
                        result: Some(ValueId(6)),
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 2,
                                        local_hash: 11,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_from_raw,
                            },
                            args: vec![ValueId(5), ValueId(0), ValueId(0)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(
                                StandardOperation::NativeVecFromRawParts,
                            ),
                        },
                    });
                    values.push(vdef(ptr_u8));
                    values.push(vdef(unit_ty));
                }
                Case::RawAlloc => {
                    // NativeVecFromRawParts(v2 [from __rust_alloc], v0, v0) => MUST fail closed
                    ops.push(Op {
                        result: Some(ValueId(5)),
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 2,
                                        local_hash: 11,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_from_raw,
                            },
                            args: vec![ValueId(2), ValueId(0), ValueId(0)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(
                                StandardOperation::NativeVecFromRawParts,
                            ),
                        },
                    });
                    values.push(vdef(unit_ty));
                }
                Case::NonMutatingExposeTransmute | Case::DerefedTransmute => {
                    // v5 = ArcInner { strong: v0, data: v3 }, v6 = &raw const v5,
                    // v7 = Transmute(*const ArcInner -> *const RawTbl)
                    ops.push(Op {
                        result: Some(ValueId(5)),
                        origin: OriginId(0),
                        kind: OpKind::Aggregate {
                            ty: arc_inner_ty,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(0), ValueId(3)],
                        },
                    });
                    ops.push(Op {
                        result: Some(ValueId(6)),
                        origin: OriginId(0),
                        kind: OpKind::RawView {
                            root: Root::Value(ValueId(5)),
                            path: Vec::new(),
                            mutable: false,
                        },
                    });
                    ops.push(Op {
                        result: Some(ValueId(7)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(6),
                            from: ptr_arc_inner,
                            to: ptr_raw_tbl,
                        },
                    });
                    values.push(vdef(arc_inner_ty));
                    values.push(vdef(ptr_arc_inner));
                    values.push(vdef(ptr_raw_tbl));
                    if matches!(case, Case::NonMutatingExposeTransmute) {
                        // v8 = v7 as usize (pure PointerExposeProvenance)
                        ops.push(Op {
                            result: Some(ValueId(8)),
                            origin: OriginId(0),
                            kind: OpKind::Cast {
                                kind: CastKind::PointerExposeProvenance,
                                v: ValueId(7),
                                from: ptr_raw_tbl,
                                to: u32_ty,
                            },
                        });
                        values.push(vdef(u32_ty));
                    } else {
                        // v8 = *v7 (dereference of punned *const RawTbl => MUST fail closed)
                        ops.push(Op {
                            result: Some(ValueId(8)),
                            origin: OriginId(0),
                            kind: OpKind::Deref(ValueId(7)),
                        });
                        values.push(vdef(raw_tbl_ty));
                    }
                }
            }

            let entry_item = ItemId {
                definition: DefinitionId {
                    crate_id: 50,
                    local_hash: 200,
                },
                instantiation: 0,
            };
            let sig = Signature {
                arguments: Vec::new(),
                result: unit_ty,
                abi: AbiSignature::default(),
            };
            let func = Func {
                item: entry_item,
                sig: sig.clone(),
                cells: IndexVec::new(),
                values: IndexVec::from(values),
                blocks: IndexVec::from(vec![RBlock {
                    params: Vec::new(),
                    plain_ops: ops,
                    term: RTerm::Return(None),
                }]),
            };

            let name = JsName::new("entry".to_owned());
            let body = Body::Function(FnBody {
                item: entry_item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: sig,
            });
            let linkage = Linkage::rooted(name.clone());
            let summary = crate::jir::summary::ItemSummary::synthetic_available(
                name.clone(),
                Some(entry_item),
            )
            .with_kind(ItemKind::Fn)
            .with_linkage(linkage.clone());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
                std::sync::Arc::new(interns.clone()),
            );
            let mut table = BTreeMap::new();
            table.insert(
                name.clone(),
                LinkItem {
                    name: name.clone(),
                    kind: ItemKind::Fn,
                    crate_name: "app".to_owned(),
                    debug_path: "app::entry".to_owned(),
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage,
                    synthesized: None,
                    map: Default::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: AllocatorProvider::Default,
                    jir,
                },
            );
            let mut funcs = BTreeMap::new();
            funcs.insert(name.clone(), Ok(func));
            let native_bodies = BTreeMap::new();
            let mut opts = Opts::default();
            opts.optimizer = opts.optimizer.enabled();
            opts.roots.push(name.as_str().to_owned());
            let analysis = analyze_reachable_with_str_prov_and_pod_flat_ex(
                &table,
                &funcs,
                &native_bodies,
                &opts,
                ByteViewPlan::RawByteDerefs,
                false,
                false,
                None,
            );
            (
                analysis,
                interns,
                raw_tbl_def,
                arc_inner_def,
                raw_tbl_ty,
                arc_inner_ty,
                u32_ty,
            )
        };

        let (tier_a, interns, raw_tbl_def, _arc_def, raw_tbl_ty, arc_inner_ty, u32_ty) =
            run_case(Case::TierABoxNew);
        assert!(
            tier_a.plan.typed_heap_enabled && tier_a.plan.native_vec_enabled,
            "Vec::from_raw_parts receiving BoxNew alongside isolated RawTbl must preserve Tier-A"
        );
        let (raw_fail, ..) = run_case(Case::RawAlloc);
        assert!(
            !raw_fail.plan.typed_heap_enabled && !raw_fail.plan.native_vec_enabled,
            "Vec::from_raw_parts receiving __rust_alloc must fail closed"
        );
        let (expose_ok, ..) = run_case(Case::NonMutatingExposeTransmute);
        assert!(
            expose_ok.plan.typed_heap_enabled,
            "non-mutating Transmute + PointerExposeProvenance must preserve Tier-A"
        );
        let (deref_fail, ..) = run_case(Case::DerefedTransmute);
        assert!(
            !deref_fail.plan.typed_heap_enabled,
            "dereferenced Transmute into isolated ADT must fail closed"
        );

        // Verify `ty_needs_field_box_tracking` distinguishes boxed, nested-boxed, and unboxed ADTs.
        let mut plan = HeapPlan {
            any_boxed: true,
            all_adts_boxed: false,
            all_non_adt_boxed: false,
            boxed_defs: BTreeSet::from([raw_tbl_def]),
            ..HeapPlan::default()
        };
        assert!(plan.ty_needs_field_box_tracking(&interns.types, raw_tbl_ty));
        assert!(
            plan.ty_needs_field_box_tracking(&interns.types, arc_inner_ty),
            "parent containing boxed ADT by value must retain field tracking"
        );
        assert!(!plan.ty_needs_field_box_tracking(&interns.types, u32_ty));
        plan.boxed_defs.clear();
        assert!(!plan.ty_needs_field_box_tracking(&interns.types, raw_tbl_ty));
        assert!(!plan.ty_needs_field_box_tracking(&interns.types, arc_inner_ty));
    }

    #[test]
    fn unsized_dyn_byte_access_disables_tier_a_except_std_dealloc() {
        #[derive(Clone, Copy)]
        enum DynByteSink {
            CopyNonoverlapping,
            UserDeallocate,
            TypedDeallocRaw,
            StdGlobalDeallocateManaged,
            ForeignRustDealloc,
        }

        let run_case = |sink: DynByteSink| {
            let (mut interns, unit_ty, p_u8, _p_enum1, _p_slice_bool, p_dyn, _p_bool) =
                build_box_drop_interns();
            let s_copy = interns.intern_str("copy_nonoverlapping");
            let s_user_dealloc = interns.intern_str("my_crate$deallocate$h1");
            let s_typed_dealloc = interns.intern_str("mires_typed_dealloc_raw");
            let s_std_dealloc = interns.intern_str("alloc$alloc$deallocate_managed$h1");
            let s_rust_dealloc = interns.intern_str("__rust_dealloc");
            let callee_item = ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 7,
                },
                instantiation: 0,
            };

            let mut values = IndexVec::new();
            let v_dyn = values.push(ValueDef {
                ty: p_dyn,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            let v_dst = values.push(ValueDef {
                ty: p_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            let v_erased = values.push(ValueDef {
                ty: p_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });

            let sink_op = match sink {
                DynByteSink::CopyNonoverlapping => Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Intrinsic {
                        name: s_copy,
                        types: Vec::new(),
                        fallback: None,
                        args: vec![v_erased, v_dst],
                        track_caller: CallerLocation::None,
                    },
                },
                DynByteSink::UserDeallocate => Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: callee_item,
                            link_name: s_user_dealloc,
                        },
                        args: vec![v_erased],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                },
                DynByteSink::TypedDeallocRaw => Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: callee_item,
                            link_name: s_typed_dealloc,
                        },
                        args: vec![v_erased],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::TypedDeallocRaw),
                    },
                },
                DynByteSink::StdGlobalDeallocateManaged => Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: callee_item,
                            link_name: s_std_dealloc,
                        },
                        args: vec![v_erased],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                },
                DynByteSink::ForeignRustDealloc => Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: callee_item.definition,
                            symbol: s_rust_dealloc,
                        },
                        args: vec![v_erased],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                },
            };

            let ops = vec![
                Op {
                    result: Some(v_erased),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: v_dyn,
                        from: p_dyn,
                        to: p_u8,
                    },
                },
                sink_op,
            ];

            let entry_item = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 0,
            };
            let sig = Signature {
                arguments: vec![p_dyn, p_u8],
                result: unit_ty,
                abi: AbiSignature::default(),
            };
            let func = Func {
                item: entry_item,
                sig: sig.clone(),
                values,
                cells: IndexVec::new(),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![v_dyn, v_dst],
                    plain_ops: ops,
                    term: RTerm::Return(None),
                }]),
            };

            let direct_flag = func_has_unsized_dyn_byte_access(&func, &interns.types, &interns);

            // Place the item inside `alloc::sync::Arc` to verify `in_rc_or_sync` items are NOT
            // exempted from unsized-dyn byte-access detection (regression: `Arc::<dyn T>::from(Box<dyn T>)`).
            let name = JsName::new("alloc$sync$Arc$from_box_in$h1".to_owned());
            let body = Body::Function(FnBody {
                item: entry_item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: sig,
            });
            let linkage = Linkage::rooted(name.clone());
            let summary = crate::jir::summary::ItemSummary::synthetic_available(
                name.clone(),
                Some(entry_item),
            )
            .with_kind(ItemKind::Fn)
            .with_linkage(linkage.clone());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
                std::sync::Arc::new(interns),
            );
            let mut table = BTreeMap::new();
            table.insert(
                name.clone(),
                LinkItem {
                    name: name.clone(),
                    kind: ItemKind::Fn,
                    crate_name: "alloc".to_owned(),
                    debug_path: "alloc::sync::Arc::from_box_in".to_owned(),
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage,
                    synthesized: None,
                    map: Default::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: AllocatorProvider::Default,
                    jir,
                },
            );
            let mut funcs = BTreeMap::new();
            funcs.insert(name.clone(), Ok(func));
            let native_bodies: BTreeMap<JsName, crate::plan::native_types::NativeBody> =
                BTreeMap::new();
            let mut opts = Opts::default();
            opts.optimizer = opts.optimizer.enabled();
            opts.roots.push(name.as_str().to_owned());
            let analysis = analyze_reachable_with_str_prov_and_pod_flat_ex(
                &table,
                &funcs,
                &native_bodies,
                &opts,
                ByteViewPlan::ProxyFreeElideScalar,
                false,
                false,
                None,
            );
            (direct_flag, analysis)
        };

        let (copy_flag, copy_res) = run_case(DynByteSink::CopyNonoverlapping);
        assert!(copy_flag, "dyn -> *const u8 copy_nonoverlapping must trip");
        assert!(
            !copy_res.plan.typed_heap_enabled,
            "Arc::from_box_in copy_nonoverlapping on dyn -> *const u8 must disable Tier-A"
        );
        assert_eq!(copy_res.plan.typed_heap_mode, TypedHeapMode::Off);

        let (user_flag, user_res) = run_case(DynByteSink::UserDeallocate);
        assert!(
            user_flag,
            "user function named `deallocate` must NOT be exempted"
        );
        assert!(!user_res.plan.typed_heap_enabled);

        for (label, sink) in [
            ("TypedDeallocRaw", DynByteSink::TypedDeallocRaw),
            (
                "StdGlobalDeallocateManaged",
                DynByteSink::StdGlobalDeallocateManaged,
            ),
            ("ForeignRustDealloc", DynByteSink::ForeignRustDealloc),
        ] {
            let (flag, res) = run_case(sink);
            assert!(!flag, "{label} must NOT trip unsized-dyn byte access");
            assert!(res.plan.typed_heap_enabled, "{label} must keep Tier-A");
            assert_eq!(res.plan.typed_heap_mode, TypedHeapMode::Unregistered);
        }
    }
}
