//! Host-delegated and monomorphized slice sorting lowering (`StandardOperation::SliceSort`).
//!
//! Replaces `core::slice::sort::{stable,unstable}::sort` with:
//! - a bare `return;` for ZST elements,
//! - `TypedArray.prototype.sort()` with `__rt.slice_sort_val` fallback for bare 8/16/32-bit
//!   primitive integer slices under standard `PartialOrd::lt`,
//! - `__rt.slice_sort_str` for `&str` / `NativeString` under `Bytes` + `PartialOrd::lt`,
//! - monomorphized spec-stable, panic-safe, re-entrant inline insertion + bottom-up merge sort
//!   under optimized profiles, or
//! - `__rt.slice_sort_val` / `__rt.slice_sort_ind` fallback helpers.

use std::collections::BTreeSet;

use mires_jir_ssa::repr::Func;
use mires_jsast::jsast::{self, AssignTarget, BinOp, CompoundOp, Expr, Stmt};
use mires_jsast::ptr::{BUF, LEN, OFF};
use mires_object::jir::semantic::StandardOperation;

use crate::jir::decline::Decline;
use crate::opt::dynamic_witness::{self, WitnessPass};

use super::super::{LowerInput, LoweringPhase};
use super::function::{finish, FinishOutputs, LoweredOutput};

#[cfg(test)]
use super::super::LoweredItem;

#[cfg(test)]
fn try_lower_slice_sort(
    input: &LowerInput<'_>,
    func: &Func,
    phase: LoweringPhase<'_>,
    physical: Option<&crate::plan::abi_flat::FlatSig>,
) -> Result<Option<LoweredItem>, Decline> {
    try_lower_slice_sort_verified(input, func, phase, physical).map(|opt| opt.map(|out| out.item))
}

fn is_flat_single_lane_sig(sig: &crate::plan::abi_flat::FlatSig) -> bool {
    sig.result.is_none()
        && sig.spill == 0
        && !sig.returns_out_field
        && sig.slice_jir_positions().is_empty()
        && sig.off_zero_slice_jir_positions().is_empty()
        && sig.byte_str_jir_positions().is_empty()
        && sig.tagged_jir_positions().is_empty()
        && sig.recursive_jir_positions().is_empty()
        && sig.i64_pair_jir_positions().is_empty()
}

struct ValidatedSliceSortSig<'a> {
    elem_ty: mires_object::jir::types::TypeId,
    elem_desc: &'a mires_object::jir::types::TypeDescriptor,
    capture_count: usize,
    capture_params: Vec<String>,
    capture_is_zst: Vec<bool>,
    params: Vec<String>,
}

fn validate_slice_sort_sig<'a>(
    input: &LowerInput<'a>,
    func: &Func,
    physical: Option<&crate::plan::abi_flat::FlatSig>,
) -> Option<ValidatedSliceSortSig<'a>> {
    use mires_object::jir::types::TypeKind;

    let physical_ok = match physical {
        None => true,
        Some(sig) => is_flat_single_lane_sig(sig) && sig.params.first().is_none_or(Option::is_none),
    };
    if !physical_ok
        || func.params().is_empty()
        || func.sig.abi.caller_location
        || func.sig.abi.spread.is_some()
    {
        return None;
    }
    let capture_count = func.params().len() - 1;
    let &slice_ref_ty = func.sig.arguments.first()?;
    let TypeKind::Reference {
        pointee,
        mutable: true,
    } = input.table.get(slice_ref_ty).map(|d| &d.kind)?
    else {
        return None;
    };
    let TypeKind::Slice(elem_ty) = input.table.get(*pointee).map(|d| &d.kind)? else {
        return None;
    };
    let elem_desc = input.table.get(*elem_ty)?;
    if !elem_desc.layout.is_sized() {
        return None;
    }
    let capture_params: Vec<String> = if capture_count == 1 {
        vec!["_is_less".to_owned()]
    } else {
        (0..capture_count)
            .map(|i| format!("_is_less_{i}"))
            .collect()
    };
    let capture_is_zst: Vec<bool> = func
        .sig
        .arguments
        .iter()
        .skip(1)
        .take(capture_count)
        .map(|&arg_ty| input.table.is_zst(arg_ty))
        .collect();
    let params: Vec<String> = std::iter::once("_v".to_owned())
        .chain(capture_params.iter().cloned())
        .collect();
    Some(ValidatedSliceSortSig {
        elem_ty: *elem_ty,
        elem_desc,
        capture_count,
        capture_params,
        capture_is_zst,
        params,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct OrderingCmpRepr {
    /// Exact finite JS number for `core::cmp::Ordering::Less` (`-1.0` for `Number`, `0.0` for `IntTag`).
    less: f64,
    /// Exact finite JS number for `core::cmp::Ordering::Equal` (`0.0` for `Number`, `1.0` for `IntTag`).
    equal: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum SliceSortCmpKind {
    /// Standard 2-way `is_less(a, b) -> bool` comparator.
    /// Never wrap into `Array.prototype.sort` (empirical V8 regression: 1.25-2.01x slower).
    Bool,
    /// 3-way `core::cmp::Ordering` comparator returning a strictly increasing numeric encoding
    /// `(less < equal < greater)`.
    Ordering(OrderingCmpRepr),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SliceSortElemArgMode {
    /// Comparator expects canonical `&T` representation (direct element value iff `is_indirect`,
    /// otherwise a `{ $b, $o }` slot record).
    Canonical,
    /// Phase-B `abi_flat` flattened both immutable `&T` element parameters to
    /// `FlatParamKind::ScalarRef { access: ScalarRefAccess::ReadOnly }`, so the comparator
    /// accepts raw direct element values `(a, b)` even when `!is_indirect`.
    DirectValue,
}

struct ResolvedSliceSortCmp {
    name: String,
    item: mires_object::jir::semantic::ItemId,
    kind: SliceSortCmpKind,
    elem_arg_mode: SliceSortElemArgMode,
}

fn classify_ordering_cmp_repr(
    table: &mires_object::jir::types::TypeTable,
    interns: &mires_object::jir::interns::Interns,
    ret_ty: mires_object::jir::types::TypeId,
) -> Option<OrderingCmpRepr> {
    use mires_object::jir::types::{EnumRepr, SpecializedEnumRepr, WireEnumRepr};

    let peeled = table.peeled(ret_ty);
    if !matches!(
        table.enum_repr(peeled),
        Some(
            EnumRepr::Wire(WireEnumRepr::Number { .. })
                | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true })
        )
    ) {
        return None;
    }
    if super::value::enum_variants(table, peeled).len() != 3 {
        return None;
    }
    let ord = super::value::OrderingExprs::from_type(table, interns, peeled)?;
    let (Expr::Num(less), Expr::Num(equal), Expr::Num(greater)) =
        (ord.less, ord.equal, ord.greater)
    else {
        return None;
    };
    if !less.is_finite() || !equal.is_finite() || !greater.is_finite() {
        return None;
    }
    if !(less < equal && equal < greater) {
        return None;
    }
    Some(OrderingCmpRepr { less, equal })
}

fn resolve_slice_sort_cmp(
    input: &LowerInput<'_>,
    func: &Func,
    phase: LoweringPhase<'_>,
    capture_count: usize,
    elem_ty: mires_object::jir::types::TypeId,
) -> Option<ResolvedSliceSortCmp> {
    use crate::plan::abi_flat::{FlatParam, FlatParamKind, ScalarRefAccess};
    use mires_jir_ssa::repr::{OpKind, RCallee};
    use mires_object::jir::semantic::{CallSemantic, StandardOperation};
    use mires_object::jir::types::TypeKind;

    let mut cmp_target = None;
    'search: for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { item, link_name },
                args,
                semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                ..
            } = &op.kind
            {
                cmp_target = Some((*item, *link_name, args.clone(), op.result));
                break 'search;
            }
        }
    }
    let (cmp_item, cmp_link_name, cmp_args, cmp_result) = cmp_target?;
    // Verify `SliceSortCmp` expects the exact 1:1 capture parameters from `SliceSort` followed by
    // `(a, b)` and has no Phase-C JS parameter lane splits so flattened comparator signatures
    // never mismatch arity or argument order. When `abi_flat` flattened both immutable `&T`
    // element parameters to `ScalarRef { access: ReadOnly }` on a direct (`!is_indirect`)
    // `UnsafeCell`-free element type, pass raw element values `(a, b)` directly without scratch
    // `{ $b, $o }` slots.
    let elem_arg_mode = match phase
        .abi()
        .and_then(|abi| abi.plan().call_signature(cmp_item))
    {
        None => SliceSortElemArgMode::Canonical,
        Some(sig) => {
            if !is_flat_single_lane_sig(sig) || sig.params.len() < 2 {
                return None;
            }
            match &sig.params[sig.params.len() - 2..] {
                [None, None] => SliceSortElemArgMode::Canonical,
                [Some(FlatParam {
                    ty: a_ty,
                    kind:
                        FlatParamKind::ScalarRef {
                            access: ScalarRefAccess::Shared,
                        }
                        | FlatParamKind::DirectRef { mutable: false },
                }), Some(FlatParam {
                    ty: b_ty,
                    kind:
                        FlatParamKind::ScalarRef {
                            access: ScalarRefAccess::Shared,
                        }
                        | FlatParamKind::DirectRef { mutable: false },
                })] if input.table.peeled(*a_ty) == input.table.peeled(elem_ty)
                    && input.table.peeled(*b_ty) == input.table.peeled(elem_ty)
                    && !input.table.is_indirect(elem_ty)
                    && !elem_contains_unsafe_cell(input.table, input.interns, elem_ty) =>
                {
                    SliceSortElemArgMode::DirectValue
                }
                _ => return None,
            }
        }
    };
    let cmp_args_ok = if capture_count == 1 && cmp_args.is_empty() {
        elem_arg_mode == SliceSortElemArgMode::Canonical
    } else {
        cmp_args.len() == capture_count + 2
            && slice_sort_capture_args_match_params(func, input.table, &cmp_args[..capture_count])
            && (elem_arg_mode == SliceSortElemArgMode::Canonical
                || (func
                    .ty(cmp_args[capture_count])
                    .is_some_and(|t| input.table.peeled(t) == input.table.peeled(elem_ty))
                    && func
                        .ty(cmp_args[capture_count + 1])
                        .is_some_and(|t| input.table.peeled(t) == input.table.peeled(elem_ty))))
    };
    if !cmp_args_ok {
        return None;
    }
    let ret_ty = cmp_result
        .and_then(|r| func.ty(r))
        .or_else(|| input.plans.items.get(&cmp_item).and_then(|e| e.result));
    let kind = match ret_ty {
        None => SliceSortCmpKind::Bool,
        Some(ty)
            if matches!(
                input.table.get(input.table.peeled(ty)).map(|d| &d.kind),
                Some(TypeKind::Bool)
            ) =>
        {
            SliceSortCmpKind::Bool
        }
        Some(ty) => {
            SliceSortCmpKind::Ordering(classify_ordering_cmp_repr(input.table, input.interns, ty)?)
        }
    };
    let name = match input.call_retargets.get(&cmp_item) {
        Some(name) => name.as_str().to_owned(),
        None => input.interns.str(cmp_link_name)?.to_owned(),
    };
    Some(ResolvedSliceSortCmp {
        name,
        item: cmp_item,
        kind,
        elem_arg_mode,
    })
}

/// Returns `true` when elements of `elem_ty` can legally hold JS `undefined` at runtime (unions,
/// `MaybeUninit`, host/JS/opaque values, or `NullNiche` `Option` wrapping a value that may be
/// `undefined`). ECMAScript `Array.prototype.sort` never passes `undefined` to its comparator and
/// moves all `undefined` slots to the end, so Tier-1 native `Array.prototype.sort` must fail closed
/// on any such element type unless gated by a runtime `undefined`-free scan.
fn elem_may_be_js_undefined(
    table: &mires_object::jir::types::TypeTable,
    elem_ty: mires_object::jir::types::TypeId,
    elem_desc: &mires_object::jir::types::TypeDescriptor,
) -> bool {
    elem_may_be_js_undefined_at(table, elem_ty, elem_desc, 0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tier1UndefPolicy {
    /// Elements can never legally inhabit JS `undefined`; Tier-1 `Array.prototype.sort` is
    /// unconditionally sound on plain JS arrays.
    ProvablyDefined,
    /// Non-nullable-in-practice host/opaque JS handle type (`HostHandle`, `#[js_opaque]` DOM
    /// elements, `JsObject`, `JsString`, etc.) where a hostile JS interop value could still be
    /// `undefined`. Gate Tier-1 `Array.prototype.sort` on an O(N) `=== void 0` scan, falling back
    /// to Tier-2 merge/insertion sort if any slot is `undefined`.
    RuntimeUndefGuard,
    /// Elements may legitimately inhabit `undefined` (unions, `MaybeUninit`, `JsValue`, `Option`
    /// wrapping a nullable/host payload, raw opaque/foreign types); stay on Tier-2.
    Forbidden,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Tier1Native3Way {
    ord: OrderingCmpRepr,
    guard_undef: bool,
    /// Whether numeric JS TypedArrays (`Int8`/`Uint8`/`Uint8Clamped`/`Int16`/`Uint16`/`Int32`/
    /// `Uint32`/`Float32`/`Float64`) may use ES2019+ spec-stable `TypedArray.prototype.sort(cmp)`
    /// (requires `pass_direct_elem` so boxed `{ $b, $o }` scratch-array comparators fail closed to
    /// inline JS merge-sort; never enabled on ES2018, `panic=unwind`, indirect elements,
    /// `BigInt64Array`/`BigUint64Array`, or `DataView`).
    allow_typed_array: bool,
}

/// Whether `elem_ty` (peeling transparent wrappers) is a direct numeric scalar whose slice backing
/// buffer may be a numeric JS TypedArray (`Int8`/`Uint8`/`Int16`/`Uint16`/`Int32`/`Uint32`/
/// `Float32`/`Float64`) — excluding `BigInt` (`i64`/`u64`/`i128`/`u128`), `bool`, and non-scalars.
fn is_numeric_typed_array_elem(
    table: &mires_object::jir::types::TypeTable,
    elem_ty: mires_object::jir::types::TypeId,
) -> bool {
    use mires_object::jir::types::{FloatWidth, IntWidth, PinnedBoundary, TypeKind};

    let Some(outer) = table.get(elem_ty) else {
        return false;
    };
    if !outer.layout.is_sized()
        || outer.layout.is_zst()
        || outer.js.is_indirect
        || outer.js.crosses_transparent_union
        || outer.boundary() != PinnedBoundary::None
    {
        return false;
    }
    let Some(peeled) = table.get(table.peeled(elem_ty)) else {
        return false;
    };
    if !peeled.layout.is_sized()
        || peeled.layout.is_zst()
        || peeled.js.is_indirect
        || peeled.js.crosses_transparent_union
        || peeled.boundary() != PinnedBoundary::None
    {
        return false;
    }
    matches!(
        peeled.kind,
        TypeKind::Integer {
            width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
            ..
        } | TypeKind::Float(FloatWidth::F32 | FloatWidth::F64)
            | TypeKind::Char
    )
}

fn elem_tier1_undef_policy(
    table: &mires_object::jir::types::TypeTable,
    interns: &mires_object::jir::interns::Interns,
    elem_ty: mires_object::jir::types::TypeId,
    elem_desc: &mires_object::jir::types::TypeDescriptor,
) -> Tier1UndefPolicy {
    use mires_object::jir::types::{AdtKind, BoundaryKind, PinnedBoundary, TypeKind};

    if !elem_may_be_js_undefined(table, elem_ty, elem_desc) {
        return Tier1UndefPolicy::ProvablyDefined;
    }
    if elem_desc.js.crosses_transparent_union {
        return Tier1UndefPolicy::Forbidden;
    }
    let peeled = table.peeled(elem_ty);
    let Some(peeled_desc) = table.get(peeled) else {
        return Tier1UndefPolicy::Forbidden;
    };
    if peeled_desc.js.crosses_transparent_union {
        return Tier1UndefPolicy::Forbidden;
    }
    let shape_ok = matches!(
        &peeled_desc.kind,
        TypeKind::Adt {
            kind: AdtKind::Struct { .. },
            ..
        } | TypeKind::Integer { .. }
    );
    if !shape_ok {
        return Tier1UndefPolicy::Forbidden;
    }
    let is_named = |desc: &mires_object::jir::types::TypeDescriptor, expected: &str| {
        matches!(
            &desc.kind,
            TypeKind::Adt {
                kind: AdtKind::Struct { name, .. },
                ..
            } if interns.str(*name) == Some(expected)
        )
    };
    if is_named(elem_desc, "JsValue") {
        return Tier1UndefPolicy::Forbidden;
    }
    let is_non_nullable_host_boundary = |bk: BoundaryKind| {
        matches!(
            bk,
            BoundaryKind::Opaque
                | BoundaryKind::JsObject
                | BoundaryKind::JsString
                | BoundaryKind::JsArray
                | BoundaryKind::JsUint8Array
                | BoundaryKind::JsFn
                | BoundaryKind::Promise
                | BoundaryKind::TypedPromise
                | BoundaryKind::HostBox
                | BoundaryKind::DisposableCallback
                | BoundaryKind::JsCallback
        )
    };
    let is_host_handle = |desc: &mires_object::jir::types::TypeDescriptor| {
        desc.boundary() == PinnedBoundary::Host
            && desc.boundary_kind() == BoundaryKind::HostAny
            && is_named(desc, "HostHandle")
    };
    if is_non_nullable_host_boundary(elem_desc.boundary_kind())
        || (elem_desc.boundary_kind() == BoundaryKind::None
            && is_non_nullable_host_boundary(peeled_desc.boundary_kind()))
        || is_host_handle(elem_desc)
        || (elem_desc.boundary_kind() == BoundaryKind::None && is_host_handle(peeled_desc))
    {
        Tier1UndefPolicy::RuntimeUndefGuard
    } else {
        Tier1UndefPolicy::Forbidden
    }
}

fn elem_may_be_js_undefined_at(
    table: &mires_object::jir::types::TypeTable,
    elem_ty: mires_object::jir::types::TypeId,
    elem_desc: &mires_object::jir::types::TypeDescriptor,
    depth: u8,
) -> bool {
    use mires_object::jir::types::{
        AdtKind, BoundaryKind, EnumRepr, PinnedBoundary, SpecializedEnumRepr, TypeKind,
    };

    if depth >= 8
        || elem_desc.js.crosses_transparent_union
        || elem_desc.boundary() != PinnedBoundary::None
    {
        return true;
    }
    let peeled = table.peeled(elem_ty);
    let Some(peeled_desc) = table.get(peeled) else {
        return true;
    };
    if peeled_desc.js.crosses_transparent_union || peeled_desc.boundary() != PinnedBoundary::None {
        return true;
    }
    for bk in [elem_desc.boundary_kind(), peeled_desc.boundary_kind()] {
        match bk {
            BoundaryKind::None
            | BoundaryKind::String
            | BoundaryKind::Vec
            | BoundaryKind::Result
            | BoundaryKind::Box
            | BoundaryKind::StdHashMap
            | BoundaryKind::HostHashMap
            | BoundaryKind::BTreeMap
            | BoundaryKind::StdHashSet
            | BoundaryKind::HostHashSet
            | BoundaryKind::BTreeSet => {}
            BoundaryKind::Option => {
                if let Some(EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
                    some_variant,
                    ..
                })) = table.enum_repr(peeled)
                {
                    let TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    } = &peeled_desc.kind
                    else {
                        return true;
                    };
                    let Some(var) = variants.get(some_variant) else {
                        return true;
                    };
                    for field in &var.fields {
                        if table.is_zst(field.ty) {
                            continue;
                        }
                        let Some(payload_desc) = table.get(field.ty) else {
                            return true;
                        };
                        if elem_may_be_js_undefined_at(table, field.ty, payload_desc, depth + 1) {
                            return true;
                        }
                    }
                }
            }
            _ => return true,
        }
    }
    matches!(
        &peeled_desc.kind,
        TypeKind::Adt {
            kind: AdtKind::Union { .. } | AdtKind::Opaque,
            ..
        } | TypeKind::Opaque
            | TypeKind::Foreign(_)
            | TypeKind::Dynamic { .. }
    )
}

/// Returns `true` when `elem_ty` contains an `UnsafeCell`, `Union`, or opaque type by value so
/// passing a direct element through a scratch `{ $b, $o }` slot could drop interior mutations.
///
/// Stops descending at global `Rc<T>` / `Arc<T>` / `Box<T>` indirection boundaries: passing an
/// `Rc<T>` / `Arc<T>` / `Box<T>` handle into comparator args `(a, b)` copies the shared JS object
/// reference rather than copying `T`'s interior `Cell`/`UnsafeCell` fields by value.
fn elem_contains_unsafe_cell(
    table: &mires_object::jir::types::TypeTable,
    interns: &mires_object::jir::interns::Interns,
    elem_ty: mires_object::jir::types::TypeId,
) -> bool {
    use mires_object::jir::types::{AdtKind, AllocatorIdentity, RepresentationCandidate, TypeKind};

    let mut seen = BTreeSet::new();
    let mut stack = vec![elem_ty];
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let Some(desc) = table.get(cur) else {
            return true;
        };
        if desc.js.crosses_transparent_union
            || crate::analysis::heap::is_unsafe_cell_descriptor(desc, interns)
            || matches!(
                desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Union { .. } | AdtKind::Opaque,
                    ..
                } | TypeKind::Opaque
                    | TypeKind::Foreign(_)
            )
        {
            return true;
        }
        // Global `Rc<T>` / `Arc<T>` / `Box<T>` store `T` behind a heap object reference; copying
        // the handle into comparator arguments shares that object rather than copying `T` by value.
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
                | RepresentationCandidate::Box
        ) && desc.allocator() == AllocatorIdentity::Global
        {
            continue;
        }
        match &desc.kind {
            TypeKind::Tuple(elements) => {
                for &elem in elements.iter().rev() {
                    stack.push(elem);
                }
            }
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element) => stack.push(*element),
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } => {
                    for field in fields.iter().rev() {
                        stack.push(field.ty);
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for variant in variants.iter().rev() {
                        for field in variant.fields.iter().rev() {
                            stack.push(field.ty);
                        }
                    }
                }
                AdtKind::Union { .. } | AdtKind::Opaque => unreachable!("handled above"),
            },
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for &upvar in upvars.iter().rev() {
                    stack.push(upvar);
                }
            }
            TypeKind::Coroutine(coro) => {
                for saved in coro.saved_locals.iter().rev() {
                    stack.push(saved.ty);
                }
                for &upvar in coro.upvars.iter().rev() {
                    stack.push(upvar);
                }
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. } => {}
            TypeKind::Opaque | TypeKind::Foreign(_) => unreachable!("handled above"),
        }
    }
    false
}

/// Returns `true` when sorting `&mut [elem_ty]` may require `_boxes` slot relocation via
/// `__rt.sync_boxes`.
fn elem_needs_sort_box_tracking(
    input: &LowerInput<'_>,
    elem_ty: mires_object::jir::types::TypeId,
) -> bool {
    use mires_object::jir::types::TypeKind;

    if !input.table.is_indirect(elem_ty) || !input.plans.heap.any_boxed() {
        return false;
    }
    if input.plans.heap.needs_box_tracking(input.table, elem_ty) {
        return true;
    }
    if matches!(
        input
            .table
            .get(input.table.peeled(elem_ty))
            .map(|d| &d.kind),
        Some(TypeKind::Array { .. })
    ) {
        return input
            .plans
            .heap
            .ext()
            .is_none_or(|_| input.plans.heap.ty_needs_box_tracking(input.table, elem_ty));
    }
    false
}

/// Returns `true` when both `&T` element arguments of `cmp` are proven `NoAddrNoRet` by
/// whole-program `addr_free_ref_params` (so direct elements can soundly use frame-local scratch
/// `{ $b, $o }` slots in Tier-1 `Array.prototype.sort`).
fn direct_sort_cmp_args_addr_free(
    input: &LowerInput<'_>,
    phase: LoweringPhase<'_>,
    cmp: &ResolvedSliceSortCmp,
    capture_count: usize,
) -> bool {
    use crate::analysis::heap::addr_free::StdOpArgAddrMode;

    let pre_abi_name = input
        .call_retargets
        .get(&cmp.item)
        .and_then(|retarget| {
            phase
                .abi()
                .and_then(|abi| abi.plan().clones().get(retarget))
        })
        .map_or(cmp.name.as_str(), |source| source.as_str());
    let (a_slot, b_slot) = if let Some(sig) = phase
        .abi()
        .and_then(|abi| abi.plan().call_signature(cmp.item))
    {
        let (Some(a), Some(b)) = (
            sig.pre_abi_param_index(capture_count),
            sig.pre_abi_param_index(capture_count + 1),
        ) else {
            return false;
        };
        (a, b)
    } else if pre_abi_name != cmp.name.as_str() {
        let pre_abi_params = input
            .plans
            .items
            .get(&cmp.item)
            .and_then(|entry| entry.params)
            .unwrap_or(3);
        if pre_abi_params < 2 {
            return false;
        }
        (pre_abi_params - 2, pre_abi_params - 1)
    } else {
        (capture_count, capture_count + 1)
    };
    let params = input.plans.heap.addr_free_ref_params();
    params.lookup(pre_abi_name, a_slot) == StdOpArgAddrMode::NoAddrNoRet
        && params.lookup(pre_abi_name, b_slot) == StdOpArgAddrMode::NoAddrNoRet
}

/// Maximum slice length for inline JS insertion sort on integer TypedArrays.
const SMALL_INT_TYPED_ARRAY_INSERTION_SORT_MAX: f64 = 32.0;

/// Maximum slice length for inline iterative quartile dual-pivot quicksort on integer TypedArrays
/// before falling back to `TypedArray.prototype.subarray(...).sort()`.
///
/// Eliminates `.subarray(...)` view allocation and V8 C++/Torque runtime transition overhead for
/// small-to-medium integer slices (`2..=512`), while guaranteeing O(n) fast-exit on already-sorted
/// and reverse-sorted slices and delegating `> 512` slices to V8's worst-case `O(n log n)` native
/// sort. Strictly spec-identical to Rust `Ord::cmp` for all 8/16/32-bit signed and unsigned
/// integer TypedArrays (all values are finite JS numbers: no NaN / -0, and equal integers are
/// observationally indistinguishable).
const SMALL_INT_TYPED_ARRAY_QSORT_MAX: f64 = 512.0;

/// Subarray size threshold below which inline quicksort switches to insertion sort.
const SMALL_INT_TYPED_ARRAY_QSORT_CUTOFF: f64 = 24.0;

fn build_int_typed_array_insertion_loop(
    lo_expr: Expr,
    end_expr: Expr,
    inclusive_end: bool,
) -> Vec<Stmt> {
    let cmp_op = if inclusive_end { BinOp::Le } else { BinOp::Lt };
    vec![
        jsast::let_(
            "_i",
            jsast::binary(BinOp::Add, lo_expr.clone(), jsast::num(1.0)),
        ),
        jsast::while_(
            jsast::binary(cmp_op, jsast::id("_i"), end_expr),
            vec![
                jsast::let_("_k", jsast::index(jsast::id("_b"), jsast::id("_i"))),
                jsast::let_(
                    "_j",
                    jsast::binary(BinOp::Sub, jsast::id("_i"), jsast::num(1.0)),
                ),
                jsast::if_(
                    jsast::binary(
                        BinOp::Lt,
                        jsast::id("_k"),
                        jsast::index(jsast::id("_b"), jsast::id("_j")),
                    ),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::index(
                                jsast::id("_b"),
                                jsast::binary(BinOp::Add, jsast::id("_j"), jsast::num(1.0)),
                            ),
                            jsast::index(jsast::id("_b"), jsast::id("_j")),
                        ),
                        jsast::expr_stmt(jsast::compound_assign(
                            CompoundOp::Sub,
                            AssignTarget::ident("_j"),
                            jsast::num(1.0),
                        )),
                        jsast::while_(
                            jsast::binary(
                                BinOp::And,
                                jsast::binary(BinOp::Ge, jsast::id("_j"), lo_expr),
                                jsast::binary(
                                    BinOp::Lt,
                                    jsast::id("_k"),
                                    jsast::index(jsast::id("_b"), jsast::id("_j")),
                                ),
                            ),
                            vec![
                                jsast::assign_stmt(
                                    AssignTarget::index(
                                        jsast::id("_b"),
                                        jsast::binary(BinOp::Add, jsast::id("_j"), jsast::num(1.0)),
                                    ),
                                    jsast::index(jsast::id("_b"), jsast::id("_j")),
                                ),
                                jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Sub,
                                    AssignTarget::ident("_j"),
                                    jsast::num(1.0),
                                )),
                            ],
                        ),
                        jsast::assign_stmt(
                            AssignTarget::index(
                                jsast::id("_b"),
                                jsast::binary(BinOp::Add, jsast::id("_j"), jsast::num(1.0)),
                            ),
                            jsast::id("_k"),
                        ),
                    ],
                ),
                jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    AssignTarget::ident("_i"),
                    jsast::num(1.0),
                )),
            ],
        ),
    ]
}

fn build_int_typed_array_run_fastpath(v_off: Expr) -> Vec<Stmt> {
    let b = jsast::id("_b");
    let so = jsast::id("_so");
    let end = jsast::id("_e");
    vec![
        jsast::let_("_so", v_off),
        jsast::let_("_e", jsast::binary(BinOp::Add, so.clone(), jsast::id("_l"))),
        jsast::let_("_s", jsast::binary(BinOp::Add, so.clone(), jsast::num(1.0))),
        jsast::while_(
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Lt, jsast::id("_s"), end.clone()),
                jsast::binary(
                    BinOp::Le,
                    jsast::index(
                        b.clone(),
                        jsast::binary(BinOp::Sub, jsast::id("_s"), jsast::num(1.0)),
                    ),
                    jsast::index(b.clone(), jsast::id("_s")),
                ),
            ),
            vec![jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::ident("_s"),
                jsast::num(1.0),
            ))],
        ),
        jsast::if_(
            jsast::binary(BinOp::Ge, jsast::id("_s"), end.clone()),
            vec![jsast::ret_void()],
        ),
        jsast::if_(
            jsast::binary(
                BinOp::StrictEq,
                jsast::id("_s"),
                jsast::binary(BinOp::Add, so.clone(), jsast::num(1.0)),
            ),
            vec![
                jsast::let_("_d", jsast::id("_s")),
                jsast::while_(
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::Lt, jsast::id("_d"), end.clone()),
                        jsast::binary(
                            BinOp::Ge,
                            jsast::index(
                                b.clone(),
                                jsast::binary(BinOp::Sub, jsast::id("_d"), jsast::num(1.0)),
                            ),
                            jsast::index(b.clone(), jsast::id("_d")),
                        ),
                    ),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Add,
                        AssignTarget::ident("_d"),
                        jsast::num(1.0),
                    ))],
                ),
                jsast::if_(
                    jsast::binary(BinOp::Ge, jsast::id("_d"), end.clone()),
                    vec![
                        jsast::let_("_rx", so),
                        jsast::let_("_ry", jsast::binary(BinOp::Sub, end, jsast::num(1.0))),
                        jsast::while_(
                            jsast::binary(BinOp::Lt, jsast::id("_rx"), jsast::id("_ry")),
                            vec![
                                jsast::let_("_rt", jsast::index(b.clone(), jsast::id("_rx"))),
                                jsast::assign_stmt(
                                    AssignTarget::index(b.clone(), jsast::id("_rx")),
                                    jsast::index(b.clone(), jsast::id("_ry")),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::index(b, jsast::id("_ry")),
                                    jsast::id("_rt"),
                                ),
                                jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    AssignTarget::ident("_rx"),
                                    jsast::num(1.0),
                                )),
                                jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Sub,
                                    AssignTarget::ident("_ry"),
                                    jsast::num(1.0),
                                )),
                            ],
                        ),
                        jsast::ret_void(),
                    ],
                ),
            ],
        ),
    ]
}

fn build_int_typed_array_dual_pivot_partition() -> Vec<Stmt> {
    let b = jsast::id("_b");
    let lo = jsast::id("_lo");
    let hi = jsast::id("_hi");
    let st = jsast::id("_st");
    let sp = jsast::id("_sp");
    let p1 = jsast::id("_p1");
    let p2 = jsast::id("_p2");
    let lt = jsast::id("_lt");
    let gt = jsast::id("_gt");
    let k = jsast::id("_qk");
    let push_range = |a: Expr, z: Expr| -> Vec<Stmt> {
        vec![
            jsast::assign_stmt(AssignTarget::index(st.clone(), sp.clone()), a),
            jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::ident("_sp"),
                jsast::num(1.0),
            )),
            jsast::assign_stmt(AssignTarget::index(st.clone(), sp.clone()), z),
            jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::ident("_sp"),
                jsast::num(1.0),
            )),
        ]
    };

    let mut part_body = vec![
        jsast::let_(
            "_q",
            jsast::binary(
                BinOp::UShr,
                jsast::binary(BinOp::Sub, hi.clone(), lo.clone()),
                jsast::num(2.0),
            ),
        ),
        jsast::let_(
            "_m1",
            jsast::binary(BinOp::Add, lo.clone(), jsast::id("_q")),
        ),
        jsast::let_(
            "_m2",
            jsast::binary(BinOp::Sub, hi.clone(), jsast::id("_q")),
        ),
        jsast::let_("_p1", jsast::index(b.clone(), jsast::id("_m1"))),
        jsast::let_("_p2", jsast::index(b.clone(), jsast::id("_m2"))),
        jsast::assign_stmt(
            AssignTarget::index(b.clone(), jsast::id("_m1")),
            jsast::index(b.clone(), lo.clone()),
        ),
        jsast::assign_stmt(
            AssignTarget::index(b.clone(), jsast::id("_m2")),
            jsast::index(b.clone(), hi.clone()),
        ),
        jsast::if_(
            jsast::binary(BinOp::Gt, p1.clone(), p2.clone()),
            vec![
                jsast::let_("_pt", p1.clone()),
                jsast::assign_stmt(AssignTarget::ident("_p1"), p2.clone()),
                jsast::assign_stmt(AssignTarget::ident("_p2"), jsast::id("_pt")),
            ],
        ),
        jsast::assign_stmt(AssignTarget::index(b.clone(), lo.clone()), p1.clone()),
        jsast::assign_stmt(AssignTarget::index(b.clone(), hi.clone()), p2.clone()),
        jsast::let_(
            "_lt",
            jsast::binary(BinOp::Add, lo.clone(), jsast::num(1.0)),
        ),
        jsast::let_(
            "_gt",
            jsast::binary(BinOp::Sub, hi.clone(), jsast::num(1.0)),
        ),
        jsast::let_("_qk", lt.clone()),
        jsast::while_(
            jsast::binary(BinOp::Le, k.clone(), gt.clone()),
            vec![
                jsast::let_("_qv", jsast::index(b.clone(), k.clone())),
                jsast::if_else(
                    jsast::binary(BinOp::Lt, jsast::id("_qv"), p1.clone()),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::index(b.clone(), k.clone()),
                            jsast::index(b.clone(), lt.clone()),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::index(b.clone(), lt.clone()),
                            jsast::id("_qv"),
                        ),
                        jsast::expr_stmt(jsast::compound_assign(
                            CompoundOp::Add,
                            AssignTarget::ident("_lt"),
                            jsast::num(1.0),
                        )),
                    ],
                    vec![jsast::if_(
                        jsast::binary(BinOp::Gt, jsast::id("_qv"), p2.clone()),
                        vec![
                            jsast::while_(
                                jsast::binary(
                                    BinOp::And,
                                    jsast::binary(
                                        BinOp::Gt,
                                        jsast::index(b.clone(), gt.clone()),
                                        p2.clone(),
                                    ),
                                    jsast::binary(BinOp::Lt, k.clone(), gt.clone()),
                                ),
                                vec![jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Sub,
                                    AssignTarget::ident("_gt"),
                                    jsast::num(1.0),
                                ))],
                            ),
                            jsast::assign_stmt(
                                AssignTarget::index(b.clone(), k.clone()),
                                jsast::index(b.clone(), gt.clone()),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::index(b.clone(), gt.clone()),
                                jsast::id("_qv"),
                            ),
                            jsast::expr_stmt(jsast::compound_assign(
                                CompoundOp::Sub,
                                AssignTarget::ident("_gt"),
                                jsast::num(1.0),
                            )),
                            jsast::if_(
                                jsast::binary(
                                    BinOp::Lt,
                                    jsast::index(b.clone(), k.clone()),
                                    p1.clone(),
                                ),
                                vec![
                                    jsast::let_("_qt", jsast::index(b.clone(), k.clone())),
                                    jsast::assign_stmt(
                                        AssignTarget::index(b.clone(), k),
                                        jsast::index(b.clone(), lt.clone()),
                                    ),
                                    jsast::assign_stmt(
                                        AssignTarget::index(b.clone(), lt.clone()),
                                        jsast::id("_qt"),
                                    ),
                                    jsast::expr_stmt(jsast::compound_assign(
                                        CompoundOp::Add,
                                        AssignTarget::ident("_lt"),
                                        jsast::num(1.0),
                                    )),
                                ],
                            ),
                        ],
                    )],
                ),
                jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    AssignTarget::ident("_qk"),
                    jsast::num(1.0),
                )),
            ],
        ),
        jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Sub,
            AssignTarget::ident("_lt"),
            jsast::num(1.0),
        )),
        jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Add,
            AssignTarget::ident("_gt"),
            jsast::num(1.0),
        )),
        jsast::assign_stmt(
            AssignTarget::index(b.clone(), lo.clone()),
            jsast::index(b.clone(), lt.clone()),
        ),
        jsast::assign_stmt(AssignTarget::index(b.clone(), lt.clone()), p1.clone()),
        jsast::assign_stmt(
            AssignTarget::index(b.clone(), hi.clone()),
            jsast::index(b.clone(), gt.clone()),
        ),
        jsast::assign_stmt(AssignTarget::index(b, gt.clone()), p2.clone()),
        jsast::if_(
            jsast::binary(
                BinOp::Gt,
                jsast::binary(BinOp::Sub, lt.clone(), jsast::num(1.0)),
                lo.clone(),
            ),
            push_range(
                lo.clone(),
                jsast::binary(BinOp::Sub, lt.clone(), jsast::num(1.0)),
            ),
        ),
        jsast::if_(
            jsast::binary(
                BinOp::Lt,
                jsast::binary(BinOp::Add, gt.clone(), jsast::num(1.0)),
                hi.clone(),
            ),
            push_range(jsast::binary(BinOp::Add, gt.clone(), jsast::num(1.0)), hi),
        ),
    ];
    part_body.push(jsast::if_else(
        jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::Lt, p1, p2),
            jsast::binary(
                BinOp::Lt,
                jsast::binary(BinOp::Add, lt.clone(), jsast::num(1.0)),
                jsast::binary(BinOp::Sub, gt.clone(), jsast::num(1.0)),
            ),
        ),
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("_lo"),
                jsast::binary(BinOp::Add, lt, jsast::num(1.0)),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("_hi"),
                jsast::binary(BinOp::Sub, gt, jsast::num(1.0)),
            ),
        ],
        vec![
            jsast::assign_stmt(AssignTarget::ident("_hi"), lo),
            Stmt::Break(None),
        ],
    ));
    part_body
}

fn build_int_typed_array_qsort_stmts(v_off: Expr) -> Vec<Stmt> {
    let so = jsast::id("_so");
    let end = jsast::id("_e");
    let lo = jsast::id("_lo");
    let hi = jsast::id("_hi");
    let st = jsast::id("_st");
    let sp = jsast::id("_sp");

    let mut stmts = build_int_typed_array_run_fastpath(v_off);
    let mut outer_body = vec![jsast::while_(
        jsast::binary(
            BinOp::Gt,
            jsast::binary(BinOp::Sub, hi.clone(), lo.clone()),
            jsast::num(SMALL_INT_TYPED_ARRAY_QSORT_CUTOFF),
        ),
        build_int_typed_array_dual_pivot_partition(),
    )];
    outer_body.extend(build_int_typed_array_insertion_loop(lo, hi, true));
    outer_body.push(jsast::if_(
        jsast::binary(BinOp::StrictEq, sp.clone(), jsast::num(0.0)),
        vec![Stmt::Break(None)],
    ));
    outer_body.push(jsast::expr_stmt(jsast::compound_assign(
        CompoundOp::Sub,
        AssignTarget::ident("_sp"),
        jsast::num(1.0),
    )));
    outer_body.push(jsast::assign_stmt(
        AssignTarget::ident("_hi"),
        jsast::index(st.clone(), sp.clone()),
    ));
    outer_body.push(jsast::expr_stmt(jsast::compound_assign(
        CompoundOp::Sub,
        AssignTarget::ident("_sp"),
        jsast::num(1.0),
    )));
    outer_body.push(jsast::assign_stmt(
        AssignTarget::ident("_lo"),
        jsast::index(st, sp),
    ));

    stmts.push(jsast::const_("_st", jsast::array(Vec::new())));
    stmts.push(jsast::let_("_sp", jsast::num(0.0)));
    stmts.push(jsast::let_("_lo", so));
    stmts.push(jsast::let_(
        "_hi",
        jsast::binary(BinOp::Sub, end, jsast::num(1.0)),
    ));
    stmts.push(Stmt::LoopForever(outer_body));
    stmts
}

fn build_int_typed_array_sort_body(
    ctor: &str,
    cmp_name: String,
    capture_params: &[String],
    capture_is_zst: &[bool],
    elem_arg_mode: SliceSortElemArgMode,
) -> Vec<Stmt> {
    // Unboxed integer TypedArray fast path:
    // - For small slices (`len <= 32`), sort in place directly on `_b[_so.._so + _l]` via inline
    //   insertion sort (zero `.subarray(...)` allocation and zero C++ runtime call overhead).
    // - For medium slices (`33 <= len <= 512`), check sorted/reverse runs in O(n) and otherwise
    //   run inline iterative quartile dual-pivot quicksort directly on `_b[_so.._so + _l]`.
    // - For larger slices (`len > 512`), delegate to `TypedArray.prototype.subarray(...).sort()`,
    //   which uses worst-case `O(n log n)` numerical ascending order in C++/Torque.
    let v_off = jsast::member(jsast::id("_v"), OFF);
    let fast_cond = jsast::binary(
        BinOp::And,
        jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![jsast::id("_b")]),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(jsast::id("_b"), "constructor"),
            jsast::id(ctor),
        ),
    );
    let mut small_sort_stmts = vec![
        jsast::let_("_so", v_off.clone()),
        jsast::let_(
            "_e",
            jsast::binary(BinOp::Add, jsast::id("_so"), jsast::id("_l")),
        ),
    ];
    small_sort_stmts.extend(build_int_typed_array_insertion_loop(
        jsast::id("_so"),
        jsast::id("_e"),
        false,
    ));
    let medium_sort_stmts = build_int_typed_array_qsort_stmts(v_off.clone());
    let fast_sort = jsast::method_call(
        jsast::method_call(
            jsast::id("_b"),
            "subarray",
            vec![
                v_off.clone(),
                jsast::binary(BinOp::Add, v_off.clone(), jsast::id("_l")),
            ],
        ),
        "sort",
        Vec::new(),
    );
    let fast_branch = vec![jsast::if_else(
        jsast::binary(
            BinOp::Le,
            jsast::id("_l"),
            jsast::num(SMALL_INT_TYPED_ARRAY_INSERTION_SORT_MAX),
        ),
        small_sort_stmts,
        vec![jsast::if_else(
            jsast::binary(
                BinOp::Le,
                jsast::id("_l"),
                jsast::num(SMALL_INT_TYPED_ARRAY_QSORT_MAX),
            ),
            medium_sort_stmts,
            vec![jsast::expr_stmt(fast_sort)],
        )],
    )];
    let fallback_stmts = match elem_arg_mode {
        SliceSortElemArgMode::Canonical => vec![jsast::expr_stmt(jsast::rt_call(
            "slice_sort_val",
            vec![
                jsast::id("_b"),
                v_off,
                jsast::id("_l"),
                jsast::id("_is_less"),
                jsast::id(cmp_name),
            ],
        ))],
        SliceSortElemArgMode::DirectValue => build_monomorphized_direct_value_slice_sort_with(
            &cmp_name,
            capture_params,
            capture_is_zst,
            SliceSortCmpKind::Bool,
            None,
        ),
    };
    vec![
        jsast::let_("_l", jsast::member(jsast::id("_v"), LEN)),
        jsast::if_(
            jsast::binary(BinOp::Lt, jsast::id("_l"), jsast::num(2.0)),
            vec![jsast::ret_void()],
        ),
        jsast::let_("_b", jsast::member(jsast::id("_v"), BUF)),
        jsast::if_else(fast_cond, fast_branch, fallback_stmts),
    ]
}

fn build_str_sort_body(is_native_str: bool) -> Vec<Stmt> {
    let call = jsast::rt_call(
        "slice_sort_str",
        vec![
            jsast::member(jsast::id("_v"), BUF),
            jsast::member(jsast::id("_v"), OFF),
            jsast::id("_sl"),
            jsast::boolean(is_native_str),
        ],
    );
    vec![
        jsast::let_("_sl", jsast::member(jsast::id("_v"), LEN)),
        jsast::if_(
            jsast::binary(BinOp::Lt, jsast::id("_sl"), jsast::num(2.0)),
            vec![jsast::ret_void()],
        ),
        jsast::expr_stmt(call),
    ]
}

fn build_runtime_helper_sort_call(
    is_indirect: bool,
    capture_count: usize,
    capture_params: &[String],
    cmp_name: &str,
    cmp_kind: SliceSortCmpKind,
    buf_expr: Expr,
    off_expr: Expr,
) -> Expr {
    let helper = if is_indirect {
        "slice_sort_ind"
    } else {
        "slice_sort_val"
    };
    let (rt_env, rt_cmp) = match (capture_count, cmp_kind) {
        (1, SliceSortCmpKind::Bool) => (jsast::id("_is_less"), jsast::id(cmp_name)),
        (1, SliceSortCmpKind::Ordering(ord)) => (
            jsast::id("_is_less"),
            jsast::arrow(
                vec!["_il".to_owned(), "_a".to_owned(), "_b".to_owned()],
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::call(
                        jsast::id(cmp_name),
                        vec![jsast::id("_il"), jsast::id("_a"), jsast::id("_b")],
                    ),
                    jsast::num(ord.less),
                ),
            ),
        ),
        (_, kind) => {
            let mut call_args: Vec<Expr> = capture_params.iter().map(jsast::id).collect();
            call_args.push(jsast::id("_a"));
            call_args.push(jsast::id("_b"));
            let raw_call = jsast::call(jsast::id(cmp_name), call_args);
            let adapted = match kind {
                SliceSortCmpKind::Bool => raw_call,
                SliceSortCmpKind::Ordering(ord) => {
                    jsast::binary(BinOp::StrictEq, raw_call, jsast::num(ord.less))
                }
            };
            (
                jsast::null(),
                jsast::arrow(
                    vec!["_".to_owned(), "_a".to_owned(), "_b".to_owned()],
                    adapted,
                ),
            )
        }
    };
    jsast::rt_call(
        helper,
        vec![buf_expr, off_expr, jsast::id("_sl"), rt_env, rt_cmp],
    )
}

fn build_runtime_helper_sort_body(
    is_indirect: bool,
    capture_count: usize,
    capture_params: &[String],
    capture_is_zst: &[bool],
    cmp_name: &str,
    cmp_kind: SliceSortCmpKind,
    native_3way: Option<Tier1Native3Way>,
) -> Vec<Stmt> {
    if let Some(tier1) = native_3way {
        let emit = SortEmit {
            cmp_name,
            capture_params,
            capture_is_zst,
            cmp_kind,
            emit_dw: dynamic_witness::enabled(),
            bounds_msg: "native 3-way slice_sort bounds violated",
            invariant_msg: "native 3-way slice_sort length/buffer invariant violated",
        };
        let mut stmts = emit.prelude();
        stmts.push(emit.tier1_native_3way_if(is_indirect, tier1, true));
        stmts.push(jsast::expr_stmt(build_runtime_helper_sort_call(
            is_indirect,
            capture_count,
            capture_params,
            cmp_name,
            cmp_kind,
            id("_sb"),
            id("_so"),
        )));
        if emit.emit_dw {
            stmts.push(emit.post_invariant_check());
        }
        return stmts;
    }
    let call = build_runtime_helper_sort_call(
        is_indirect,
        capture_count,
        capture_params,
        cmp_name,
        cmp_kind,
        jsast::member(jsast::id("_v"), BUF),
        jsast::member(jsast::id("_v"), OFF),
    );
    vec![
        jsast::let_("_sl", jsast::member(jsast::id("_v"), LEN)),
        jsast::if_(
            jsast::binary(BinOp::Lt, jsast::id("_sl"), jsast::num(2.0)),
            vec![jsast::ret_void()],
        ),
        jsast::expr_stmt(call),
    ]
}

/// Host-delegated lowering for `core::slice::sort::{stable,unstable}::sort`
/// (`StandardOperation::SliceSort`). Replaces the fallback insertion-sort body with:
/// - a bare `return;` for ZST element types,
/// - `TypedArray.prototype.sort()` / `__rt.slice_sort_str` for primitive integer / string slices
///   under `PartialOrd::lt`,
/// - Tier-1 spec-stable native `Array.prototype.sort(cmp3way)` for full plain JS arrays under
///   ES2020+ + `panic=abort` + 3-way `Ordering` comparators with Tier-2 fallback for sub-slices
///   and TypedArrays, or
/// - Tier-2 monomorphized inline merge/insertion sort or `__rt.slice_sort_{val,ind}` helpers.
pub(super) fn try_lower_slice_sort_verified(
    input: &LowerInput<'_>,
    func: &Func,
    phase: LoweringPhase<'_>,
    physical: Option<&crate::plan::abi_flat::FlatSig>,
) -> Result<Option<LoweredOutput>, Decline> {
    let Some(sig) = validate_slice_sort_sig(input, func, physical) else {
        return Ok(None);
    };
    if sig.elem_desc.layout.is_zst() {
        let decl = jsast::function(input.name.as_str(), sig.params, vec![jsast::ret_void()]);
        return finish(input, phase, decl, FinishOutputs::default()).map(Some);
    }
    let Some(cmp) = resolve_slice_sort_cmp(input, func, phase, sig.capture_count, sig.elem_ty)
    else {
        return Ok(None);
    };
    let is_std_lt = cmp.kind == SliceSortCmpKind::Bool
        && sig.capture_count == 1
        && func
            .sig
            .arguments
            .get(1)
            .is_some_and(|&cmp_ty| is_standard_partial_ord_lt(input, cmp_ty));
    let is_indirect = input.table.is_indirect(sig.elem_ty);
    let pass_direct_elem = is_indirect || cmp.elem_arg_mode == SliceSortElemArgMode::DirectValue;
    // A slice of arrays can be backed by windows into a flat allocation. Both
    // native sort and the inline indirect sort retain references across stores.
    // The runtime helper recognizes these windows and moves their contents.
    let may_alias_chunks = is_indirect
        && crate::plan::pod_flat::PodFlatPlan::flat_array_shape(
            input.table,
            input.plans.pod_flat,
            sig.elem_ty,
        )
        .is_some();
    let needs_sync_boxes = elem_needs_sort_box_tracking(input, sig.elem_ty);
    // Tier-1 native `Array.prototype.sort(cmp3way)` soundness preconditions:
    // 1. ES2020+ target (`EcmaTarget::Es2020 | Latest` guarantees ES2019+ spec-stable sort;
    //    `Es2018` fails closed to Tier-2 stable merge/insertion sort).
    // 2. `panic=abort` (`!track_panic_unwind`: under unwind a comparator panic must preserve a
    //    valid slice permutation, which V8's in-place TimSort does not guarantee).
    // 3. Genuine 3-way `Ordering` comparator (never wrap 2-way `bool` `is_less` into `.sort()`).
    // 4. Elements need no `_boxes` relocation and either cannot legally inhabit JS `undefined`
    //    or are non-nullable-in-practice host/opaque handles gated by a runtime O(N) `=== void 0`
    //    scan (falling back to Tier-2 merge/insertion sort if any slot is `undefined`).
    // 5. Direct (`!is_indirect`) canonical-slot elements additionally require `UnsafeCell`-freedom
    //    and whole-program `NoAddrNoRet` on both comparator element parameters so frame-local
    //    scratch `{ $b, $o }` slot views are observationally indistinguishable from slice slots.
    //    Flattened `ScalarRef { ReadOnly }` comparators already take raw values by value.
    let undef_policy =
        elem_tier1_undef_policy(input.table, input.interns, sig.elem_ty, sig.elem_desc);
    let native_3way = match (cmp.kind, undef_policy) {
        (
            SliceSortCmpKind::Ordering(ord),
            Tier1UndefPolicy::ProvablyDefined | Tier1UndefPolicy::RuntimeUndefGuard,
        ) if matches!(
            input.opts.ecma_target(),
            mires_object::opts::EcmaTarget::Es2020 | mires_object::opts::EcmaTarget::Latest
        ) && !input.plans.track_panic_unwind
            && !may_alias_chunks
            && !needs_sync_boxes
            && (pass_direct_elem
                || (!elem_contains_unsafe_cell(input.table, input.interns, sig.elem_ty)
                    && direct_sort_cmp_args_addr_free(input, phase, &cmp, sig.capture_count))) =>
        {
            Some(Tier1Native3Way {
                ord,
                guard_undef: undef_policy == Tier1UndefPolicy::RuntimeUndefGuard,
                allow_typed_array: pass_direct_elem
                    && !is_indirect
                    && undef_policy == Tier1UndefPolicy::ProvablyDefined
                    && is_numeric_typed_array_elem(input.table, sig.elem_ty),
            })
        }
        _ => None,
    };
    let body = if let Some(ctor) = int_typed_array_ctor(sig.elem_desc).filter(|_| is_std_lt) {
        build_int_typed_array_sort_body(
            ctor,
            cmp.name,
            &sig.capture_params,
            &sig.capture_is_zst,
            cmp.elem_arg_mode,
        )
    } else if let Some(is_native_str) =
        str_slice_sort_kind(input, sig.elem_desc).filter(|_| is_std_lt)
    {
        build_str_sort_body(is_native_str)
    } else if !is_indirect && cmp.elem_arg_mode == SliceSortElemArgMode::DirectValue {
        build_monomorphized_direct_value_slice_sort_with(
            &cmp.name,
            &sig.capture_params,
            &sig.capture_is_zst,
            cmp.kind,
            native_3way,
        )
    } else if !is_indirect && input.opts.is_optimized() {
        build_monomorphized_direct_slice_sort_with(
            &cmp.name,
            &sig.capture_params,
            &sig.capture_is_zst,
            cmp.kind,
            native_3way,
        )
    } else if is_indirect
        && !may_alias_chunks
        && input.opts.is_optimized()
        && input.opts.profile() != Some(mires_object::opts::Profile::ReleaseSize)
    {
        build_monomorphized_indirect_slice_sort_with(
            &cmp.name,
            &sig.capture_params,
            &sig.capture_is_zst,
            cmp.kind,
            native_3way,
            needs_sync_boxes,
        )
    } else {
        build_runtime_helper_sort_body(
            is_indirect,
            sig.capture_count,
            &sig.capture_params,
            &sig.capture_is_zst,
            &cmp.name,
            cmp.kind,
            native_3way,
        )
    };
    let decl = jsast::function(input.name.as_str(), sig.params, body);
    finish(input, phase, decl, FinishOutputs::default()).map(Some)
}

/// Verifies that the leading `cmp_args` passed to `SliceSortCmp` trace 1:1 in exact order to
/// `func.params()[1..]` (supporting pass-through `Copy`/`Move`, reborrows, and un-simplified
/// `abi_flat` `Aggregate`+`BorrowView`+`Deref`+`Field` / `CellAlloc`+`CellStore`+`Deref` chains).
fn slice_sort_capture_args_match_params(
    func: &Func,
    table: &mires_object::jir::types::TypeTable,
    cmp_args: &[mires_jir_ssa::repr::ValueId],
) -> bool {
    use mires_jir_ssa::repr::{CellId, OpKind, Proj, Root, ValueId};

    let expected_params = &func.params()[1..];
    if cmp_args.len() != expected_params.len() {
        return false;
    }
    if cmp_args == expected_params {
        return true;
    }
    let mut def_op: std::collections::BTreeMap<ValueId, &mires_jir_ssa::repr::Op> =
        std::collections::BTreeMap::new();
    let mut single_cell_store: std::collections::BTreeMap<CellId, Option<ValueId>> =
        std::collections::BTreeMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                def_op.insert(res, op);
            }
            if let OpKind::CellStore { cell, v } = op.kind {
                single_cell_store
                    .entry(cell)
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some(v));
            }
        }
    }
    let trace_to_param = |mut v: ValueId| -> Option<ValueId> {
        for _ in 0..16 {
            if expected_params.contains(&v) {
                return Some(v);
            }
            let op = *def_op.get(&v)?;
            v = match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) => *src,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                } if path.as_slice() == [Proj::Deref] => *src,
                OpKind::Deref(ptr) => {
                    let ptr_op = *def_op.get(ptr)?;
                    match &ptr_op.kind {
                        OpKind::BorrowView {
                            root: Root::Value(agg),
                            path,
                            ..
                        } if path.is_empty() => *agg,
                        OpKind::BorrowView {
                            root: Root::Cell(cell),
                            path,
                            ..
                        } if path.is_empty() => (*single_cell_store.get(cell)?)?,
                        _ => return None,
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    let mut cur = *base;
                    for _ in 0..8 {
                        let base_op = *def_op.get(&cur)?;
                        match &base_op.kind {
                            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
                            OpKind::Deref(ptr) => {
                                let ptr_op = *def_op.get(ptr)?;
                                if let OpKind::BorrowView {
                                    root: Root::Value(agg),
                                    path,
                                    ..
                                } = &ptr_op.kind
                                {
                                    if path.is_empty() {
                                        cur = *agg;
                                        continue;
                                    }
                                }
                                return None;
                            }
                            OpKind::Aggregate { fields, .. } => {
                                cur = *fields.get(*field as usize)?;
                                break;
                            }
                            _ => return None,
                        }
                    }
                    cur
                }
                OpKind::CellLoad(cell) => (*single_cell_store.get(cell)?)?,
                _ => return None,
            };
        }
        expected_params.contains(&v).then_some(v)
    };
    cmp_args
        .iter()
        .zip(expected_params.iter())
        .all(|(&arg, &expected)| {
            trace_to_param(arg) == Some(expected)
                || func
                    .ty(arg)
                    .zip(func.ty(expected))
                    .is_some_and(|(a_ty, e_ty)| a_ty == e_ty && table.is_zst(a_ty))
        })
}

fn id(s: &str) -> Expr {
    jsast::id(s)
}

fn set_id(var: &str, rhs: Expr) -> Stmt {
    jsast::assign_stmt(AssignTarget::ident(var), rhs)
}

fn set_idx(arr: &str, i: Expr, rhs: Expr) -> Stmt {
    jsast::assign_stmt(AssignTarget::index(id(arr), i), rhs)
}

fn add_assign(var: &str, rhs: Expr) -> Stmt {
    jsast::expr_stmt(jsast::compound_assign(
        CompoundOp::Add,
        AssignTarget::ident(var),
        rhs,
    ))
}

fn sub_assign(var: &str, rhs: Expr) -> Stmt {
    jsast::expr_stmt(jsast::compound_assign(
        CompoundOp::Sub,
        AssignTarget::ident(var),
        rhs,
    ))
}

fn set_ra(off_expr: Expr) -> Stmt {
    jsast::assign_stmt(AssignTarget::member(id("_sra"), OFF), off_expr)
}

fn set_rb(off_expr: Expr) -> Stmt {
    jsast::assign_stmt(AssignTarget::member(id("_srb"), OFF), off_expr)
}

fn sync_boxes(len_expr: Expr) -> Stmt {
    jsast::expr_stmt(jsast::rt_call(
        mires_runtime::rt_helper::ShimHelper::SyncBoxes.js_name(),
        vec![id("_sb"), id("_so"), len_expr],
    ))
}

/// Maximum slice length sorted via in-place zero-alloc insertion sort before entering Tier-1
/// `Array.prototype.sort` (avoiding closure allocation, Torque TimSort entry, and over-capacity
/// `Vec` `.slice()` + copy-back on small slices while staying 100% spec-stable and panic-safe).
const SMALL_MONOMORPHIZED_INSERTION_SORT_MAX: f64 = 24.0;

/// Shared AST builder for monomorphized direct and indirect slice-sort bodies.
struct SortEmit<'a> {
    cmp_name: &'a str,
    capture_params: &'a [String],
    capture_is_zst: &'a [bool],
    cmp_kind: SliceSortCmpKind,
    emit_dw: bool,
    bounds_msg: &'static str,
    invariant_msg: &'static str,
}

impl<'a> SortEmit<'a> {
    fn cmp_raw_call(&self, a: Expr, b: Expr) -> Expr {
        let mut args: Vec<Expr> = self
            .capture_params
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if self.capture_is_zst.get(i).copied().unwrap_or(false) {
                    Expr::Undefined
                } else {
                    id(p)
                }
            })
            .collect();
        args.push(a);
        args.push(b);
        jsast::call(id(self.cmp_name), args)
    }

    fn cmp_call(&self, a: Expr, b: Expr) -> Expr {
        let raw = self.cmp_raw_call(a, b);
        match self.cmp_kind {
            SliceSortCmpKind::Bool => raw,
            SliceSortCmpKind::Ordering(ord) => {
                jsast::binary(BinOp::StrictEq, raw, jsast::num(ord.less))
            }
        }
    }

    fn cmp_3way_expr(&self, a: Expr, b: Expr, ord: OrderingCmpRepr) -> Expr {
        let raw = self.cmp_raw_call(a, b);
        if ord.equal == 0.0 {
            raw
        } else if ord.equal > 0.0 {
            jsast::binary(BinOp::Sub, raw, jsast::num(ord.equal))
        } else {
            jsast::binary(BinOp::Add, raw, jsast::num(-ord.equal))
        }
    }

    fn cmp_vars(&self, a: &str, b: &str) -> Expr {
        self.cmp_call(id(a), id(b))
    }

    /// Emits Tier-1 native `Array.prototype.sort(cmp3way)` guarded on plain JS arrays
    /// (`Array.isArray(_sb)`):
    /// - Fast path 1 (`_so === 0 && _sl === _sb.length`): sorts `_sb` in place with 0 allocations.
    /// - Fast path 2 (`_sl >= 16`, for non-packed `Vec` prefix slices and arbitrary sub-slices):
    ///   copies the live range into one packed `_st = _sb.slice(_so, _so + _sl)` array, runs
    ///   native `_st.sort(cmp)`, and writes back into `_sb[_so + _si]` without mutating
    ///   `_sb.length` (avoiding `HOLEY_ELEMENTS` transitions and Tier-2's two holey `new Array`
    ///   merge buffers).
    /// - Tiny sub-slices (`_sl < 16`) and TypedArrays fall through cleanly to Tier-2's zero-alloc
    ///   inline insertion sort / TypedArray path.
    fn tier1_native_3way_if(
        &self,
        pass_direct_elem: bool,
        tier1: Tier1Native3Way,
        guard_small_sub_slice: bool,
    ) -> Stmt {
        let ord = tier1.ord;
        let is_arr = jsast::method_call(id("Array"), "isArray", vec![id("_sb")]);
        let is_full = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictEq, id("_so"), jsast::num(0.0)),
            jsast::binary(
                BinOp::StrictEq,
                id("_sl"),
                jsast::member(id("_sb"), "length"),
            ),
        );
        // Emit local `function _sf1/_sf2(_sx, _sy)` helpers instead of `Expr::Arrow` so the
        // per-item compact printer (`noinline.rs`) does not stamp `/*#__NOINLINE__*/` onto small
        // sort comparator calls (letting bundlers and V8 TurboFan inline tiny comparators cleanly
        // into TimSort, while whole-program printing still protects large/loopy single-use callees).
        let build_sort_stmts = |target_name: &str, helper_name: &str| -> Vec<Stmt> {
            if pass_direct_elem {
                if self.capture_params.is_empty() && ord.equal == 0.0 {
                    vec![jsast::expr_stmt(jsast::method_call(
                        id(target_name),
                        "sort",
                        vec![id(self.cmp_name)],
                    ))]
                } else {
                    vec![
                        jsast::function(
                            helper_name,
                            vec!["_sx".to_owned(), "_sy".to_owned()],
                            vec![jsast::ret(self.cmp_3way_expr(id("_sx"), id("_sy"), ord))],
                        ),
                        jsast::expr_stmt(jsast::method_call(
                            id(target_name),
                            "sort",
                            vec![id(helper_name)],
                        )),
                    ]
                }
            } else {
                // Frame-local 2-element scratch array initialized from `target[0]` preserves V8's
                // elements kind (SMI / DOUBLE / PACKED), halves scratch array allocations, and
                // remains reentrant across nested sorts.
                vec![
                    jsast::let_(
                        "_sba",
                        jsast::array(vec![
                            jsast::index(id(target_name), jsast::num(0.0)),
                            jsast::index(id(target_name), jsast::num(0.0)),
                        ]),
                    ),
                    jsast::let_(
                        "_sra",
                        jsast::object_of(vec![(BUF, id("_sba")), (OFF, jsast::num(0.0))]),
                    ),
                    jsast::let_(
                        "_srb",
                        jsast::object_of(vec![(BUF, id("_sba")), (OFF, jsast::num(1.0))]),
                    ),
                    jsast::function(
                        helper_name,
                        vec!["_sx".to_owned(), "_sy".to_owned()],
                        vec![
                            set_idx("_sba", jsast::num(0.0), id("_sx")),
                            set_idx("_sba", jsast::num(1.0), id("_sy")),
                            jsast::ret(self.cmp_3way_expr(id("_sra"), id("_srb"), ord)),
                        ],
                    ),
                    jsast::expr_stmt(jsast::method_call(
                        id(target_name),
                        "sort",
                        vec![id(helper_name)],
                    )),
                ]
            }
        };

        let wrap_undef_guard = |indexed_elem: Expr, inner_body: Vec<Stmt>| -> Vec<Stmt> {
            if !tier1.guard_undef {
                return inner_body;
            }
            vec![
                jsast::let_("_su", jsast::boolean(false)),
                jsast::let_("_sk", jsast::num(0.0)),
                jsast::while_(
                    jsast::binary(BinOp::Lt, id("_sk"), id("_sl")),
                    vec![
                        jsast::if_(
                            jsast::binary(BinOp::StrictEq, indexed_elem, Expr::Undefined),
                            vec![set_id("_su", jsast::boolean(true)), Stmt::Break(None)],
                        ),
                        add_assign("_sk", jsast::num(1.0)),
                    ],
                ),
                jsast::if_(jsast::not(id("_su")), inner_body),
            ]
        };

        let mut full_sort_body = build_sort_stmts("_sb", "_sf1");
        if self.emit_dw {
            full_sort_body.push(self.post_invariant_check());
        }
        full_sort_body.push(jsast::ret_void());
        let full_body = wrap_undef_guard(jsast::index(id("_sb"), id("_sk")), full_sort_body);

        let mut sub_sort_body = Vec::new();
        // Zero-alloc already-sorted pre-check before `.slice()` + copy-back on over-capacity
        // `Vec`s / sub-slices (skipped when `guard_undef` is active to avoid extra host calls).
        if pass_direct_elem && !tier1.guard_undef && !guard_small_sub_slice {
            sub_sort_body.extend(self.indirect_sorted_precheck());
        }
        sub_sort_body.push(jsast::const_(
            "_st",
            jsast::method_call(
                id("_sb"),
                "slice",
                vec![id("_so"), jsast::binary(BinOp::Add, id("_so"), id("_sl"))],
            ),
        ));
        sub_sort_body.extend(build_sort_stmts("_st", "_sf2"));
        sub_sort_body.push(jsast::let_("_sc", jsast::num(0.0)));
        sub_sort_body.push(jsast::while_(
            jsast::binary(BinOp::Lt, id("_sc"), id("_sl")),
            vec![
                set_idx(
                    "_sb",
                    jsast::binary(BinOp::Add, id("_so"), id("_sc")),
                    jsast::index(id("_st"), id("_sc")),
                ),
                add_assign("_sc", jsast::num(1.0)),
            ],
        ));
        if self.emit_dw {
            sub_sort_body.push(self.post_invariant_check());
        }
        sub_sort_body.push(jsast::ret_void());
        let sub_body = wrap_undef_guard(
            jsast::index(id("_sb"), jsast::binary(BinOp::Add, id("_so"), id("_sk"))),
            sub_sort_body,
        );

        let else_branch = if guard_small_sub_slice {
            vec![jsast::if_(
                jsast::binary(BinOp::Ge, id("_sl"), jsast::num(16.0)),
                sub_body,
            )]
        } else {
            sub_body
        };

        let arr_body = vec![jsast::if_else(is_full.clone(), full_body, else_branch)];
        if !tier1.allow_typed_array || !pass_direct_elem {
            return jsast::if_(is_arr, arr_body);
        }

        // ES2019+ spec-stable `TypedArray.prototype.sort(cmp3way)` for numeric TypedArrays
        // (strictly gated on `EcmaTarget::Es2020 | Latest` + `panic=abort` via `native_3way`):
        // excludes `DataView` (`BYTES_PER_ELEMENT > 0`) and `BigInt64Array`/`BigUint64Array`
        // (`typeof _sb[0] === "number"`), sorting full buffers in place and sub-slices via
        // zero-copy `_sb.subarray(_so, _so + _sl).sort(...)` with zero element buffer copies.
        let is_num_ta = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::method_call(id("ArrayBuffer"), "isView", vec![id("_sb")]),
                jsast::binary(
                    BinOp::Gt,
                    jsast::member(id("_sb"), "BYTES_PER_ELEMENT"),
                    jsast::num(0.0),
                ),
            ),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(
                    jsast::UnOp::TypeOf,
                    jsast::index(id("_sb"), jsast::num(0.0)),
                ),
                jsast::string("number"),
            ),
        );
        let ta_view = jsast::cond(
            is_full,
            id("_sb"),
            jsast::method_call(
                id("_sb"),
                "subarray",
                vec![id("_so"), jsast::binary(BinOp::Add, id("_so"), id("_sl"))],
            ),
        );
        let mut ta_body = if self.capture_params.is_empty() && ord.equal == 0.0 {
            vec![jsast::expr_stmt(jsast::method_call(
                ta_view,
                "sort",
                vec![id(self.cmp_name)],
            ))]
        } else {
            vec![
                jsast::function(
                    "_sf3",
                    vec!["_sx".to_owned(), "_sy".to_owned()],
                    vec![jsast::ret(self.cmp_3way_expr(id("_sx"), id("_sy"), ord))],
                ),
                jsast::expr_stmt(jsast::method_call(ta_view, "sort", vec![id("_sf3")])),
            ]
        };
        if self.emit_dw {
            ta_body.push(self.post_invariant_check());
        }
        ta_body.push(jsast::ret_void());

        jsast::if_else(is_arr, arr_body, vec![jsast::if_(is_num_ta, ta_body)])
    }

    fn entry_bounds_check(&self) -> Stmt {
        dynamic_witness::js_shadow_abort_stmt(
            WitnessPass::SliceSort,
            self.bounds_msg,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Ne, id("_sb"), Expr::Null),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::Ge, id("_so"), jsast::num(0.0)),
                    jsast::binary(
                        BinOp::Le,
                        jsast::binary(BinOp::Add, id("_so"), id("_sl")),
                        jsast::member(id("_sb"), "length"),
                    ),
                ),
            ),
        )
    }

    fn post_invariant_check(&self) -> Stmt {
        dynamic_witness::js_shadow_abort_stmt(
            WitnessPass::SliceSort,
            self.invariant_msg,
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictEq, jsast::member(id("_v"), BUF), id("_sb")),
                    jsast::binary(BinOp::StrictEq, jsast::member(id("_v"), OFF), id("_so")),
                ),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictEq, jsast::member(id("_v"), LEN), id("_sl")),
                    jsast::binary(
                        BinOp::Le,
                        jsast::binary(BinOp::Add, id("_so"), id("_sl")),
                        jsast::member(id("_sb"), "length"),
                    ),
                ),
            ),
        )
    }

    fn prelude(&self) -> Vec<Stmt> {
        let mut stmts = vec![
            jsast::let_("_sl", jsast::member(id("_v"), LEN)),
            jsast::if_(
                jsast::binary(BinOp::Lt, id("_sl"), jsast::num(2.0)),
                vec![jsast::ret_void()],
            ),
            jsast::let_("_sb", jsast::member(id("_v"), BUF)),
            jsast::let_("_so", jsast::member(id("_v"), OFF)),
        ];
        if self.emit_dw {
            stmts.push(self.entry_bounds_check());
        }
        stmts
    }

    fn direct_len2_if(&self) -> Stmt {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        let mut len2_body = vec![jsast::if_(
            self.cmp_vars("_srb", "_sra"),
            vec![
                jsast::let_("_st", idx(id("_sb"), id("_so"))),
                set_idx(
                    "_sb",
                    id("_so"),
                    idx(id("_sb"), bin(BinOp::Add, id("_so"), num(1.0))),
                ),
                set_idx("_sb", bin(BinOp::Add, id("_so"), num(1.0)), id("_st")),
            ],
        )];
        if self.emit_dw {
            len2_body.push(self.post_invariant_check());
        }
        len2_body.push(jsast::ret_void());
        jsast::if_(bin(BinOp::StrictEq, id("_sl"), num(2.0)), len2_body)
    }

    fn direct_small_body(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        // len <= 24 zero-alloc find-then-shift insertion sort (panic-safe valid permutation on throw)
        let mut small_body = vec![
            jsast::let_("_se", bin(BinOp::Add, id("_so"), id("_sl"))),
            jsast::let_("_si", bin(BinOp::Add, id("_so"), num(1.0))),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_se")),
                vec![
                    set_ra(id("_si")),
                    set_rb(bin(BinOp::Sub, id("_si"), num(1.0))),
                    jsast::if_(
                        self.cmp_vars("_sra", "_srb"),
                        vec![
                            jsast::let_("_sj", bin(BinOp::Sub, id("_si"), num(2.0))),
                            jsast::while_(
                                bin(BinOp::Ge, id("_sj"), id("_so")),
                                vec![
                                    set_rb(id("_sj")),
                                    jsast::if_(
                                        jsast::not(self.cmp_vars("_sra", "_srb")),
                                        vec![Stmt::Break(None)],
                                    ),
                                    sub_assign("_sj", num(1.0)),
                                ],
                            ),
                            jsast::let_("_st", idx(id("_sb"), id("_si"))),
                            jsast::let_("_sk", id("_si")),
                            jsast::while_(
                                bin(BinOp::Gt, id("_sk"), bin(BinOp::Add, id("_sj"), num(1.0))),
                                vec![
                                    set_idx(
                                        "_sb",
                                        id("_sk"),
                                        idx(id("_sb"), bin(BinOp::Sub, id("_sk"), num(1.0))),
                                    ),
                                    sub_assign("_sk", num(1.0)),
                                ],
                            ),
                            set_idx("_sb", bin(BinOp::Add, id("_sj"), num(1.0)), id("_st")),
                        ],
                    ),
                    add_assign("_si", num(1.0)),
                ],
            ),
        ];
        if self.emit_dw {
            small_body.push(self.post_invariant_check());
        }
        small_body.push(jsast::ret_void());
        small_body
    }

    fn direct_small_if(&self) -> Stmt {
        jsast::if_(
            jsast::binary(
                BinOp::Le,
                id("_sl"),
                jsast::num(SMALL_MONOMORPHIZED_INSERTION_SORT_MAX),
            ),
            self.direct_small_body(),
        )
    }

    fn direct_sorted_precheck(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let num = jsast::num;
        // len > 16: O(N) zero-alloc already-sorted pre-check before allocating Int32Array buffers
        vec![
            jsast::let_("_sord", jsast::boolean(true)),
            jsast::let_("_si", num(1.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_sl")),
                vec![
                    jsast::let_("_sp", bin(BinOp::Add, id("_so"), id("_si"))),
                    set_ra(id("_sp")),
                    set_rb(bin(BinOp::Sub, id("_sp"), num(1.0))),
                    jsast::if_(
                        self.cmp_vars("_sra", "_srb"),
                        vec![set_id("_sord", jsast::boolean(false)), Stmt::Break(None)],
                    ),
                    add_assign("_si", num(1.0)),
                ],
            ),
            jsast::if_(
                id("_sord"),
                if self.emit_dw {
                    vec![self.post_invariant_check(), jsast::ret_void()]
                } else {
                    vec![jsast::ret_void()]
                },
            ),
        ]
    }

    fn direct_init_indices(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let num = jsast::num;
        vec![
            jsast::let_("_sa", jsast::new(id("Int32Array"), vec![id("_sl")])),
            set_id("_si", num(0.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_sl")),
                vec![
                    set_idx("_sa", id("_si"), bin(BinOp::Add, id("_so"), id("_si"))),
                    add_assign("_si", num(1.0)),
                ],
            ),
        ]
    }

    fn direct_run_sort(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        vec![
            jsast::let_("_sch", jsast::boolean(false)),
            jsast::let_("_ss", num(0.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_ss"), id("_sl")),
                vec![
                    jsast::let_(
                        "_se",
                        jsast::cond(
                            bin(BinOp::Lt, bin(BinOp::Add, id("_ss"), num(16.0)), id("_sl")),
                            bin(BinOp::Add, id("_ss"), num(16.0)),
                            id("_sl"),
                        ),
                    ),
                    jsast::let_("_si", bin(BinOp::Add, id("_ss"), num(1.0))),
                    jsast::while_(
                        bin(BinOp::Lt, id("_si"), id("_se")),
                        vec![
                            jsast::let_("_soi", idx(id("_sa"), id("_si"))),
                            set_ra(id("_soi")),
                            jsast::let_("_sj", bin(BinOp::Sub, id("_si"), num(1.0))),
                            jsast::let_("_soj", idx(id("_sa"), id("_sj"))),
                            set_rb(id("_soj")),
                            jsast::if_(
                                self.cmp_vars("_sra", "_srb"),
                                vec![
                                    set_id("_sch", jsast::boolean(true)),
                                    set_idx(
                                        "_sa",
                                        bin(BinOp::Add, id("_sj"), num(1.0)),
                                        id("_soj"),
                                    ),
                                    sub_assign("_sj", num(1.0)),
                                    jsast::while_(
                                        bin(BinOp::Ge, id("_sj"), id("_ss")),
                                        vec![
                                            set_id("_soj", idx(id("_sa"), id("_sj"))),
                                            set_rb(id("_soj")),
                                            jsast::if_(
                                                jsast::not(self.cmp_vars("_sra", "_srb")),
                                                vec![Stmt::Break(None)],
                                            ),
                                            set_idx(
                                                "_sa",
                                                bin(BinOp::Add, id("_sj"), num(1.0)),
                                                id("_soj"),
                                            ),
                                            sub_assign("_sj", num(1.0)),
                                        ],
                                    ),
                                    set_idx(
                                        "_sa",
                                        bin(BinOp::Add, id("_sj"), num(1.0)),
                                        id("_soi"),
                                    ),
                                ],
                            ),
                            add_assign("_si", num(1.0)),
                        ],
                    ),
                    add_assign("_ss", num(16.0)),
                ],
            ),
        ]
    }

    fn direct_merge_sort(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        vec![
            jsast::let_("_sc", jsast::new(id("Int32Array"), vec![id("_sl")])),
            jsast::let_("_sw", num(16.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_sw"), id("_sl")),
                vec![
                    jsast::let_("_s2w", bin(BinOp::Mul, id("_sw"), num(2.0))),
                    jsast::let_("_slo", num(0.0)),
                    jsast::while_(
                        bin(BinOp::Lt, id("_slo"), id("_sl")),
                        vec![
                            jsast::let_(
                                "_smid",
                                jsast::cond(
                                    bin(
                                        BinOp::Lt,
                                        bin(BinOp::Add, id("_slo"), id("_sw")),
                                        id("_sl"),
                                    ),
                                    bin(BinOp::Add, id("_slo"), id("_sw")),
                                    id("_sl"),
                                ),
                            ),
                            jsast::let_(
                                "_shi",
                                jsast::cond(
                                    bin(
                                        BinOp::Lt,
                                        bin(BinOp::Add, id("_slo"), id("_s2w")),
                                        id("_sl"),
                                    ),
                                    bin(BinOp::Add, id("_slo"), id("_s2w")),
                                    id("_sl"),
                                ),
                            ),
                            jsast::let_("_si", id("_slo")),
                            jsast::let_("_sj", id("_smid")),
                            jsast::let_("_sk", id("_slo")),
                            jsast::if_(
                                bin(BinOp::Lt, id("_smid"), id("_shi")),
                                vec![
                                    set_ra(idx(id("_sa"), id("_smid"))),
                                    set_rb(idx(id("_sa"), bin(BinOp::Sub, id("_smid"), num(1.0)))),
                                    jsast::if_(
                                        self.cmp_vars("_sra", "_srb"),
                                        vec![
                                            set_id("_sch", jsast::boolean(true)),
                                            jsast::let_("_sai", idx(id("_sa"), id("_si"))),
                                            jsast::let_("_saj", idx(id("_sa"), id("_sj"))),
                                            set_ra(id("_saj")),
                                            set_rb(id("_sai")),
                                            Stmt::LoopForever(vec![jsast::if_else(
                                                self.cmp_vars("_sra", "_srb"),
                                                vec![
                                                    set_idx("_sc", id("_sk"), id("_saj")),
                                                    add_assign("_sk", num(1.0)),
                                                    add_assign("_sj", num(1.0)),
                                                    jsast::if_(
                                                        bin(BinOp::Ge, id("_sj"), id("_shi")),
                                                        vec![Stmt::Break(None)],
                                                    ),
                                                    set_id("_saj", idx(id("_sa"), id("_sj"))),
                                                    set_ra(id("_saj")),
                                                ],
                                                vec![
                                                    set_idx("_sc", id("_sk"), id("_sai")),
                                                    add_assign("_sk", num(1.0)),
                                                    add_assign("_si", num(1.0)),
                                                    jsast::if_(
                                                        bin(BinOp::Ge, id("_si"), id("_smid")),
                                                        vec![Stmt::Break(None)],
                                                    ),
                                                    set_id("_sai", idx(id("_sa"), id("_si"))),
                                                    set_rb(id("_sai")),
                                                ],
                                            )]),
                                        ],
                                    ),
                                ],
                            ),
                            jsast::while_(
                                bin(BinOp::Lt, id("_si"), id("_smid")),
                                vec![
                                    set_idx("_sc", id("_sk"), idx(id("_sa"), id("_si"))),
                                    add_assign("_si", num(1.0)),
                                    add_assign("_sk", num(1.0)),
                                ],
                            ),
                            jsast::while_(
                                bin(BinOp::Lt, id("_sj"), id("_shi")),
                                vec![
                                    set_idx("_sc", id("_sk"), idx(id("_sa"), id("_sj"))),
                                    add_assign("_sj", num(1.0)),
                                    add_assign("_sk", num(1.0)),
                                ],
                            ),
                            add_assign("_slo", id("_s2w")),
                        ],
                    ),
                    jsast::let_("_st", id("_sa")),
                    set_id("_sa", id("_sc")),
                    set_id("_sc", id("_st")),
                    set_id("_sw", id("_s2w")),
                ],
            ),
        ]
    }

    fn direct_writeback(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        vec![
            jsast::if_(jsast::not(id("_sch")), vec![jsast::ret_void()]),
            jsast::let_(
                "_siv",
                bin(
                    BinOp::And,
                    jsast::method_call(id("ArrayBuffer"), "isView", vec![id("_sb")]),
                    bin(
                        BinOp::Gt,
                        jsast::member(id("_sb"), "BYTES_PER_ELEMENT"),
                        num(0.0),
                    ),
                ),
            ),
            jsast::let_(
                "_stp",
                jsast::cond(
                    id("_siv"),
                    jsast::new(jsast::member(id("_sb"), "constructor"), vec![id("_sl")]),
                    jsast::new(id("Array"), vec![id("_sl")]),
                ),
            ),
            set_id("_si", num(0.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_sl")),
                vec![
                    set_idx("_stp", id("_si"), idx(id("_sb"), idx(id("_sa"), id("_si")))),
                    add_assign("_si", num(1.0)),
                ],
            ),
            jsast::if_else(
                id("_siv"),
                vec![jsast::expr_stmt(jsast::method_call(
                    id("_sb"),
                    "set",
                    vec![id("_stp"), id("_so")],
                ))],
                vec![
                    set_id("_si", num(0.0)),
                    jsast::while_(
                        bin(BinOp::Lt, id("_si"), id("_sl")),
                        vec![
                            set_idx(
                                "_sb",
                                bin(BinOp::Add, id("_so"), id("_si")),
                                idx(id("_stp"), id("_si")),
                            ),
                            add_assign("_si", num(1.0)),
                        ],
                    ),
                ],
            ),
        ]
    }

    fn indirect_len2_if(&self, sync: bool) -> Stmt {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        let mut swap_body = vec![
            set_idx("_sb", id("_so"), id("_s1")),
            set_idx("_sb", bin(BinOp::Add, id("_so"), num(1.0)), id("_s0")),
        ];
        if sync {
            swap_body.push(sync_boxes(num(2.0)));
        }
        let mut len2_body = vec![
            jsast::let_("_s0", idx(id("_sb"), id("_so"))),
            jsast::let_("_s1", idx(id("_sb"), bin(BinOp::Add, id("_so"), num(1.0)))),
            jsast::if_(self.cmp_call(id("_s1"), id("_s0")), swap_body),
        ];
        if self.emit_dw {
            len2_body.push(self.post_invariant_check());
        }
        len2_body.push(jsast::ret_void());
        jsast::if_(bin(BinOp::StrictEq, id("_sl"), num(2.0)), len2_body)
    }

    fn indirect_small_if(&self, sync: bool) -> Stmt {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        // len <= 16 zero-alloc find-then-shift insertion sort (panic-safe valid permutation on
        // throw; syncs `_boxes` only when `sync` is true and mutated, including on unwind).
        let mut shift_body = vec![
            jsast::let_("_sj", bin(BinOp::Sub, id("_si"), num(2.0))),
            jsast::while_(
                bin(BinOp::Ge, id("_sj"), id("_so")),
                vec![
                    jsast::if_(
                        jsast::not(self.cmp_call(id("_sv"), idx(id("_sb"), id("_sj")))),
                        vec![Stmt::Break(None)],
                    ),
                    sub_assign("_sj", num(1.0)),
                ],
            ),
        ];
        if sync {
            shift_body.push(set_id("_sch", jsast::boolean(true)));
        }
        shift_body.extend([
            jsast::let_("_sk", id("_si")),
            jsast::while_(
                bin(BinOp::Gt, id("_sk"), bin(BinOp::Add, id("_sj"), num(1.0))),
                vec![
                    set_idx(
                        "_sb",
                        id("_sk"),
                        idx(id("_sb"), bin(BinOp::Sub, id("_sk"), num(1.0))),
                    ),
                    sub_assign("_sk", num(1.0)),
                ],
            ),
            set_idx("_sb", bin(BinOp::Add, id("_sj"), num(1.0)), id("_sv")),
        ]);
        let small_loop = vec![
            jsast::let_("_si", bin(BinOp::Add, id("_so"), num(1.0))),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_se")),
                vec![
                    jsast::let_("_sv", idx(id("_sb"), id("_si"))),
                    jsast::if_(
                        self.cmp_call(
                            id("_sv"),
                            idx(id("_sb"), bin(BinOp::Sub, id("_si"), num(1.0))),
                        ),
                        shift_body,
                    ),
                    add_assign("_si", num(1.0)),
                ],
            ),
        ];
        let mut small_body = vec![jsast::let_("_se", bin(BinOp::Add, id("_so"), id("_sl")))];
        if sync {
            small_body.extend([
                jsast::let_("_sch", jsast::boolean(false)),
                Stmt::TryCatch {
                    body: small_loop,
                    binding: "_sex".to_owned(),
                    handler: vec![
                        jsast::if_(id("_sch"), vec![sync_boxes(id("_sl"))]),
                        jsast::throw(id("_sex")),
                    ],
                },
                jsast::if_(id("_sch"), vec![sync_boxes(id("_sl"))]),
            ]);
        } else {
            small_body.extend(small_loop);
        }
        if self.emit_dw {
            small_body.push(self.post_invariant_check());
        }
        small_body.push(jsast::ret_void());
        jsast::if_(
            bin(
                BinOp::Le,
                id("_sl"),
                num(SMALL_MONOMORPHIZED_INSERTION_SORT_MAX),
            ),
            small_body,
        )
    }

    fn indirect_sorted_precheck(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        // len > 16: O(N) zero-alloc already-sorted pre-check before allocating element arrays
        vec![
            jsast::let_("_sord", jsast::boolean(true)),
            jsast::let_("_si", num(1.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_sl")),
                vec![
                    jsast::let_("_sp", bin(BinOp::Add, id("_so"), id("_si"))),
                    jsast::if_(
                        self.cmp_call(
                            idx(id("_sb"), id("_sp")),
                            idx(id("_sb"), bin(BinOp::Sub, id("_sp"), num(1.0))),
                        ),
                        vec![set_id("_sord", jsast::boolean(false)), Stmt::Break(None)],
                    ),
                    add_assign("_si", num(1.0)),
                ],
            ),
            jsast::if_(
                id("_sord"),
                if self.emit_dw {
                    vec![self.post_invariant_check(), jsast::ret_void()]
                } else {
                    vec![jsast::ret_void()]
                },
            ),
        ]
    }

    fn indirect_init_elems(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        vec![
            jsast::let_("_sa", jsast::new(id("Array"), vec![id("_sl")])),
            set_id("_si", num(0.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_sl")),
                vec![
                    set_idx(
                        "_sa",
                        id("_si"),
                        idx(id("_sb"), bin(BinOp::Add, id("_so"), id("_si"))),
                    ),
                    add_assign("_si", num(1.0)),
                ],
            ),
        ]
    }

    fn indirect_run_sort(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        vec![
            jsast::let_("_sch", jsast::boolean(false)),
            jsast::let_("_ss", num(0.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_ss"), id("_sl")),
                vec![
                    jsast::let_(
                        "_se",
                        jsast::cond(
                            bin(BinOp::Lt, bin(BinOp::Add, id("_ss"), num(16.0)), id("_sl")),
                            bin(BinOp::Add, id("_ss"), num(16.0)),
                            id("_sl"),
                        ),
                    ),
                    jsast::let_("_si", bin(BinOp::Add, id("_ss"), num(1.0))),
                    jsast::while_(
                        bin(BinOp::Lt, id("_si"), id("_se")),
                        vec![
                            jsast::let_("_sv", idx(id("_sa"), id("_si"))),
                            jsast::let_("_sj", bin(BinOp::Sub, id("_si"), num(1.0))),
                            jsast::if_(
                                self.cmp_call(id("_sv"), idx(id("_sa"), id("_sj"))),
                                vec![
                                    set_id("_sch", jsast::boolean(true)),
                                    set_idx(
                                        "_sa",
                                        bin(BinOp::Add, id("_sj"), num(1.0)),
                                        idx(id("_sa"), id("_sj")),
                                    ),
                                    sub_assign("_sj", num(1.0)),
                                    jsast::while_(
                                        bin(BinOp::Ge, id("_sj"), id("_ss")),
                                        vec![
                                            jsast::if_(
                                                jsast::not(self.cmp_call(
                                                    id("_sv"),
                                                    idx(id("_sa"), id("_sj")),
                                                )),
                                                vec![Stmt::Break(None)],
                                            ),
                                            set_idx(
                                                "_sa",
                                                bin(BinOp::Add, id("_sj"), num(1.0)),
                                                idx(id("_sa"), id("_sj")),
                                            ),
                                            sub_assign("_sj", num(1.0)),
                                        ],
                                    ),
                                    set_idx("_sa", bin(BinOp::Add, id("_sj"), num(1.0)), id("_sv")),
                                ],
                            ),
                            add_assign("_si", num(1.0)),
                        ],
                    ),
                    add_assign("_ss", num(16.0)),
                ],
            ),
        ]
    }

    fn indirect_merge_sort(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        vec![
            jsast::let_("_sc", jsast::new(id("Array"), vec![id("_sl")])),
            jsast::let_("_sw", num(16.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_sw"), id("_sl")),
                vec![
                    jsast::let_("_s2w", bin(BinOp::Mul, id("_sw"), num(2.0))),
                    jsast::let_("_slo", num(0.0)),
                    jsast::while_(
                        bin(BinOp::Lt, id("_slo"), id("_sl")),
                        vec![
                            jsast::let_(
                                "_smid",
                                jsast::cond(
                                    bin(
                                        BinOp::Lt,
                                        bin(BinOp::Add, id("_slo"), id("_sw")),
                                        id("_sl"),
                                    ),
                                    bin(BinOp::Add, id("_slo"), id("_sw")),
                                    id("_sl"),
                                ),
                            ),
                            jsast::let_(
                                "_shi",
                                jsast::cond(
                                    bin(
                                        BinOp::Lt,
                                        bin(BinOp::Add, id("_slo"), id("_s2w")),
                                        id("_sl"),
                                    ),
                                    bin(BinOp::Add, id("_slo"), id("_s2w")),
                                    id("_sl"),
                                ),
                            ),
                            jsast::let_("_si", id("_slo")),
                            jsast::let_("_sj", id("_smid")),
                            jsast::let_("_sk", id("_slo")),
                            jsast::if_(
                                bin(BinOp::Lt, id("_smid"), id("_shi")),
                                vec![jsast::if_(
                                    self.cmp_call(
                                        idx(id("_sa"), id("_smid")),
                                        idx(id("_sa"), bin(BinOp::Sub, id("_smid"), num(1.0))),
                                    ),
                                    vec![
                                        set_id("_sch", jsast::boolean(true)),
                                        jsast::let_("_sai", idx(id("_sa"), id("_si"))),
                                        jsast::let_("_saj", idx(id("_sa"), id("_sj"))),
                                        Stmt::LoopForever(vec![jsast::if_else(
                                            self.cmp_call(id("_saj"), id("_sai")),
                                            vec![
                                                set_idx("_sc", id("_sk"), id("_saj")),
                                                add_assign("_sk", num(1.0)),
                                                add_assign("_sj", num(1.0)),
                                                jsast::if_(
                                                    bin(BinOp::Ge, id("_sj"), id("_shi")),
                                                    vec![Stmt::Break(None)],
                                                ),
                                                set_id("_saj", idx(id("_sa"), id("_sj"))),
                                            ],
                                            vec![
                                                set_idx("_sc", id("_sk"), id("_sai")),
                                                add_assign("_sk", num(1.0)),
                                                add_assign("_si", num(1.0)),
                                                jsast::if_(
                                                    bin(BinOp::Ge, id("_si"), id("_smid")),
                                                    vec![Stmt::Break(None)],
                                                ),
                                                set_id("_sai", idx(id("_sa"), id("_si"))),
                                            ],
                                        )]),
                                    ],
                                )],
                            ),
                            jsast::while_(
                                bin(BinOp::Lt, id("_si"), id("_smid")),
                                vec![
                                    set_idx("_sc", id("_sk"), idx(id("_sa"), id("_si"))),
                                    add_assign("_si", num(1.0)),
                                    add_assign("_sk", num(1.0)),
                                ],
                            ),
                            jsast::while_(
                                bin(BinOp::Lt, id("_sj"), id("_shi")),
                                vec![
                                    set_idx("_sc", id("_sk"), idx(id("_sa"), id("_sj"))),
                                    add_assign("_sj", num(1.0)),
                                    add_assign("_sk", num(1.0)),
                                ],
                            ),
                            add_assign("_slo", id("_s2w")),
                        ],
                    ),
                    jsast::let_("_st", id("_sa")),
                    set_id("_sa", id("_sc")),
                    set_id("_sc", id("_st")),
                    set_id("_sw", id("_s2w")),
                ],
            ),
        ]
    }

    fn indirect_writeback(&self, sync: bool) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        let mut out = vec![
            jsast::if_(jsast::not(id("_sch")), vec![jsast::ret_void()]),
            set_id("_si", num(0.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_sl")),
                vec![
                    set_idx(
                        "_sb",
                        bin(BinOp::Add, id("_so"), id("_si")),
                        idx(id("_sa"), id("_si")),
                    ),
                    add_assign("_si", num(1.0)),
                ],
            ),
        ];
        if sync {
            out.push(sync_boxes(id("_sl")));
        }
        out
    }
}

/// Emits a monomorphized, spec-stable, panic-safe, re-entrant inline sort for direct
/// (`!is_indirect`) slices with a custom comparator `cmp_name`.
///
/// Calling `cmp_name` directly (instead of passing it as an opaque callback to the shared
/// `__rt.slice_sort`) gives V8/JSC a monomorphic call site so TurboFan inlines `cmp_name`,
/// escape-analyzes the reusable `{ $b, $o }` slot views into registers, and hoists closure/vtable
/// loads out of the comparison loops.
#[cfg(test)]
pub(crate) fn build_monomorphized_direct_slice_sort(
    cmp_name: &str,
    capture_params: &[String],
) -> Vec<Stmt> {
    build_monomorphized_direct_slice_sort_with(
        cmp_name,
        capture_params,
        &[],
        SliceSortCmpKind::Bool,
        None,
    )
}

fn build_monomorphized_direct_slice_sort_with(
    cmp_name: &str,
    capture_params: &[String],
    capture_is_zst: &[bool],
    cmp_kind: SliceSortCmpKind,
    native_3way: Option<Tier1Native3Way>,
) -> Vec<Stmt> {
    let emit = SortEmit {
        cmp_name,
        capture_params,
        capture_is_zst,
        cmp_kind,
        emit_dw: dynamic_witness::enabled(),
        bounds_msg: "monomorphized direct slice_sort bounds violated",
        invariant_msg: "monomorphized direct slice_sort length/buffer invariant violated",
    };
    let mut stmts = emit.prelude();
    let slot_decls = || {
        vec![
            jsast::let_(
                "_sra",
                jsast::object_of(vec![(BUF, id("_sb")), (OFF, id("_so"))]),
            ),
            jsast::let_(
                "_srb",
                jsast::object_of(vec![
                    (BUF, id("_sb")),
                    (OFF, jsast::binary(BinOp::Add, id("_so"), jsast::num(1.0))),
                ]),
            ),
        ]
    };
    if let Some(tier1) = native_3way {
        let mut small_guard_body = slot_decls();
        small_guard_body.push(emit.direct_len2_if());
        small_guard_body.extend(emit.direct_small_body());
        stmts.push(jsast::if_(
            jsast::binary(
                BinOp::Le,
                id("_sl"),
                jsast::num(SMALL_MONOMORPHIZED_INSERTION_SORT_MAX),
            ),
            small_guard_body,
        ));
        stmts.push(emit.tier1_native_3way_if(false, tier1, false));
        stmts.extend(slot_decls());
    } else {
        stmts.extend(slot_decls());
        stmts.push(emit.direct_len2_if());
        stmts.push(emit.direct_small_if());
    }
    stmts.extend(emit.direct_sorted_precheck());
    stmts.extend(emit.direct_init_indices());
    stmts.extend(emit.direct_run_sort());
    stmts.extend(emit.direct_merge_sort());
    stmts.extend(emit.direct_writeback());
    if emit.emit_dw {
        stmts.push(emit.post_invariant_check());
    }
    stmts
}

/// Emits a monomorphized, spec-stable, panic-safe, re-entrant inline sort for indirect
/// (`is_indirect`) slices under optimized non-`ReleaseSize` profiles, passing direct element
/// object references (`_sb[i]`) straight to `cmp_name` with zero `{ $b, $o }` wrapper allocations
/// and syncing `_boxes` via `__rt.sync_boxes`.
#[cfg(test)]
pub(crate) fn build_monomorphized_indirect_slice_sort(
    cmp_name: &str,
    capture_params: &[String],
) -> Vec<Stmt> {
    build_monomorphized_indirect_slice_sort_with(
        cmp_name,
        capture_params,
        &[],
        SliceSortCmpKind::Bool,
        None,
        true,
    )
}

fn build_monomorphized_direct_value_slice_sort_with(
    cmp_name: &str,
    capture_params: &[String],
    capture_is_zst: &[bool],
    cmp_kind: SliceSortCmpKind,
    native_3way: Option<Tier1Native3Way>,
) -> Vec<Stmt> {
    let emit = SortEmit {
        cmp_name,
        capture_params,
        capture_is_zst,
        cmp_kind,
        emit_dw: dynamic_witness::enabled(),
        bounds_msg: "monomorphized direct-value slice_sort bounds violated",
        invariant_msg: "monomorphized direct-value slice_sort length/buffer invariant violated",
    };
    let mut stmts = emit.prelude();
    stmts.extend([emit.indirect_len2_if(false), emit.indirect_small_if(false)]);
    if let Some(tier1) = native_3way {
        stmts.push(emit.tier1_native_3way_if(true, tier1, false));
    }
    stmts.extend(emit.indirect_sorted_precheck());
    stmts.extend(emit.indirect_init_elems());
    stmts.extend(emit.indirect_run_sort());
    stmts.extend(emit.indirect_merge_sort());
    stmts.extend(emit.indirect_writeback(false));
    if emit.emit_dw {
        stmts.push(emit.post_invariant_check());
    }
    stmts
}

fn build_monomorphized_indirect_slice_sort_with(
    cmp_name: &str,
    capture_params: &[String],
    capture_is_zst: &[bool],
    cmp_kind: SliceSortCmpKind,
    native_3way: Option<Tier1Native3Way>,
    needs_sync_boxes: bool,
) -> Vec<Stmt> {
    let emit = SortEmit {
        cmp_name,
        capture_params,
        capture_is_zst,
        cmp_kind,
        emit_dw: dynamic_witness::enabled(),
        bounds_msg: "monomorphized indirect slice_sort bounds violated",
        invariant_msg: "monomorphized indirect slice_sort length/buffer invariant violated",
    };
    let mut stmts = emit.prelude();
    stmts.extend([
        emit.indirect_len2_if(needs_sync_boxes),
        emit.indirect_small_if(needs_sync_boxes),
    ]);
    if let Some(tier1) = native_3way {
        stmts.push(emit.tier1_native_3way_if(true, tier1, false));
    }
    stmts.extend(emit.indirect_sorted_precheck());
    stmts.extend(emit.indirect_init_elems());
    stmts.extend(emit.indirect_run_sort());
    stmts.extend(emit.indirect_merge_sort());
    stmts.extend(emit.indirect_writeback(needs_sync_boxes));
    if emit.emit_dw {
        stmts.push(emit.post_invariant_check());
    }
    stmts
}

/// JS comparison follows Rust ordering when each code unit holds one UTF-8 byte.
/// Transparent wrappers may define their own `Ord`. A true result indicates
/// an owned string whose payload must be extracted.
fn str_slice_sort_kind(
    input: &LowerInput<'_>,
    desc: &mires_object::jir::types::TypeDescriptor,
) -> Option<bool> {
    use mires_object::jir::types::{RepresentationCandidate, TypeKind};
    if !input.str_repr.is_bytes()
        || desc.js.transparent.is_some()
        || desc.layout.is_zst()
        || !desc.layout.is_sized()
    {
        return None;
    }
    if let TypeKind::Reference {
        pointee,
        mutable: false,
    } = desc.kind
    {
        if input
            .table
            .get(pointee)
            .is_some_and(|p| p.js.transparent.is_none() && matches!(p.kind, TypeKind::Str))
        {
            return Some(false);
        }
    }
    if input.plans.heap.native_string_enabled()
        && desc.candidate() == RepresentationCandidate::String
    {
        return Some(true);
    }
    None
}

/// Returns the matching JavaScript integer TypedArray constructor for bare primitive 8/16/32-bit
/// Rust integers (`i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `isize`, `usize`). Deliberately does NOT
/// peel transparent newtypes (which may define custom `Ord`) and excludes floats (`-0`/`NaN`) and
/// 64/128-bit BigInt integers.
fn int_typed_array_ctor(desc: &mires_object::jir::types::TypeDescriptor) -> Option<&'static str> {
    use mires_object::jir::types::TypeKind;
    if desc.js.transparent.is_some() || desc.layout.is_zst() || !desc.layout.is_sized() {
        return None;
    }
    match desc.kind {
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        } => Some("Uint8Array"),
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W8,
        } => Some("Int8Array"),
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W16,
        } => Some("Uint16Array"),
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W16,
        } => Some("Int16Array"),
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        } => Some("Uint32Array"),
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W32,
        } => Some("Int32Array"),
        _ => None,
    }
}

/// Checks whether `cmp_arg_ty` (`&mut F` in `slice::sort::{stable,unstable}::sort<T, F>`) is a
/// zero-sized `FnDef` resolving directly to `core::cmp::PartialOrd::lt` (or its primitive impl in
/// `core::cmp::impls`), ruling out closures, function pointers, and custom comparators.
fn is_standard_partial_ord_lt(
    input: &LowerInput<'_>,
    cmp_arg_ty: mires_object::jir::semantic::TypeId,
) -> bool {
    use mires_object::jir::types::TypeKind;
    let Some(TypeKind::Reference {
        pointee: fn_ty,
        mutable: true,
    }) = input.table.get(cmp_arg_ty).map(|d| &d.kind)
    else {
        return false;
    };
    let Some(f_desc) = input.table.get(*fn_ty) else {
        return false;
    };
    if !f_desc.layout.is_zst() {
        return false;
    }
    let TypeKind::FnDef {
        instance: Some(direct),
        ..
    } = &f_desc.kind
    else {
        return false;
    };
    let Some(entry) = input.plans.items.get(&direct.item) else {
        return false;
    };
    entry.is_core && entry.standard == Some(StandardOperation::PartialOrdLt)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use mires_jir_ssa::repr::{FuncBuilder, OpKind, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::{Interns, SigId};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, DefinitionId, DirectItemRef, ItemId,
        Signature, StandardOperation, TypeId,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        FieldDescriptor, FieldIdx, FieldKey, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, StructCandidate, StructMeta, TransparentField, TypeDescriptor, TypeKind,
    };
    use mires_object::opts::Opts;

    use super::*;
    use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex};
    use crate::lower::js::unsize::VtableIndex;
    use crate::lower::{CallRetargets, LoweringPhase, WholeProgramPlans};

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs self-contained JIR fixtures covering positive and negative slice_sort cases"
    )]
    fn slice_sort_emits_typed_array_fast_path_for_primitive_ints_and_rejects_others() {
        const UNIT: TypeId = TypeId(1);
        const ELEM: TypeId = TypeId(2);
        const SLICE: TypeId = TypeId(3);
        const MUT_SLICE: TypeId = TypeId(4);
        const CMP_FN: TypeId = TypeId(5);
        const MUT_CMP_FN: TypeId = TypeId(6);
        const INNER_I32: TypeId = TypeId(7);

        let base_js = JsFacts::plain;

        let run_case = |elem_desc: TypeDescriptor,
                        cmp_kind: TypeKind,
                        cmp_zst: bool,
                        is_core: bool,
                        cmp_item: ItemId,
                        cmp_link: &str,
                        cmp_standard: Option<StandardOperation>|
         -> String {
            let mut interns = Interns::new();
            let cmp_str = interns.intern_str(cmp_link);
            let sort_cmp_str = interns.intern_str("mires_sort_cmp$h0123456789abcdef");

            interns.intern_type(TypeDescriptor {
                id: UNIT,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: base_js(UNIT),
            });
            interns.intern_type(TypeDescriptor {
                id: INNER_I32,
                name: None,
                kind: TypeKind::Integer {
                    signed: true,
                    width: mires_object::jir::types::IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: base_js(INNER_I32),
            });
            interns.intern_type(elem_desc);
            interns.intern_type(TypeDescriptor {
                id: SLICE,
                name: None,
                kind: TypeKind::Slice(ELEM),
                layout: LayoutFacts::unknown(false),
                js: base_js(SLICE),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_SLICE,
                name: None,
                kind: TypeKind::Reference {
                    pointee: SLICE,
                    mutable: true,
                },
                layout: LayoutFacts::unknown(true),
                js: base_js(MUT_SLICE),
            });
            let fn_kind = match cmp_kind {
                TypeKind::FnDef { def, sig, .. } => TypeKind::FnDef {
                    def,
                    sig,
                    instance: Some(DirectItemRef {
                        item: cmp_item,
                        link_name: cmp_str,
                    }),
                },
                other => other,
            };
            interns.intern_type(TypeDescriptor {
                id: CMP_FN,
                name: None,
                kind: fn_kind,
                layout: if cmp_zst {
                    LayoutFacts::zst()
                } else {
                    LayoutFacts::unknown(true)
                },
                js: base_js(CMP_FN),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_CMP_FN,
                name: None,
                kind: TypeKind::Reference {
                    pointee: CMP_FN,
                    mutable: true,
                },
                layout: LayoutFacts::unknown(true),
                js: base_js(MUT_CMP_FN),
            });

            let sort_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            };
            let sort_cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 2,
                },
                instantiation: 0,
            };
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![MUT_SLICE, MUT_CMP_FN],
                result: UNIT,
            };
            let mut b = FuncBuilder::new(sort_item, sig.clone());
            let entry = FuncBuilder::ENTRY;
            let _v = b.param(MUT_SLICE, OriginId(0));
            let _f = b.param(MUT_CMP_FN, OriginId(0));
            b.effect(
                entry,
                OpKind::Call {
                    callee: crate::jir::repr::RCallee::Direct {
                        item: sort_cmp_item,
                        link_name: sort_cmp_str,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                },
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();

            let mut items: ItemIndex = BTreeMap::new();
            items.insert(
                cmp_item,
                ItemEntry {
                    name: cmp_link.to_owned(),
                    params: Some(2),
                    result: None,
                    arguments: Vec::new(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core,
                    is_zst_closure_receiver: false,
                    standard: cmp_standard,
                },
            );
            let name = JsName::new("test_sort".to_owned());
            let summary = ItemSummary::synthetic_available(name.clone(), Some(sort_item))
                .with_abi(Some(sig.abi));
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: sort_item,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            });
            let opts = Opts::default();
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let plans = WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                ..WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                origin_object: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                plans: &plans,
                call_retargets: &call_retargets,
                str_repr: crate::lower::StrWireRepr::Bytes,
                ascii: None,
            };
            let lowered = try_lower_slice_sort(
                &input,
                &func,
                LoweringPhase::Final {
                    abi: None,
                    bigints: None,
                },
                None,
            )
            .expect("lowering succeeds")
            .expect("slice_sort produces lowered item");
            jsast::stmt_to_string(&lowered.decl)
        };

        let cmp_item = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 50,
            },
            instantiation: 0,
        };
        let fn_def = TypeKind::FnDef {
            def: cmp_item.definition,
            sig: SigId(0),
            instance: None,
        };
        let int_desc = |signed, bits: u32| {
            let width = mires_object::jir::types::IntWidth::from_bits(bits).unwrap();
            TypeDescriptor {
                id: ELEM,
                name: None,
                kind: TypeKind::Integer { signed, width },
                layout: LayoutFacts::sized(
                    u64::from(width.bytes()),
                    std::num::NonZeroU64::new(u64::from(width.bytes())).unwrap(),
                ),
                js: base_js(ELEM),
            }
        };

        // Positive: all 8/16/32-bit signed and unsigned integer slices with core PartialOrd::lt.
        for (signed, bits, ctor, link) in [
            (
                false,
                8,
                "Uint8Array",
                "core$cmp$impls$_impl_1$lt$h0123456789abcdef",
            ),
            (
                true,
                8,
                "Int8Array",
                "core$cmp$impls$_impl_2$lt$h0123456789abcdef",
            ),
            (
                false,
                16,
                "Uint16Array",
                "core$cmp$impls$_impl_3$lt$h0123456789abcdef",
            ),
            (
                true,
                16,
                "Int16Array",
                "core$cmp$impls$_impl_4$lt$h0123456789abcdef",
            ),
            (
                false,
                32,
                "Uint32Array",
                "core$cmp$PartialOrd$lt$h0123456789abcdef",
            ),
            (
                true,
                32,
                "Int32Array",
                "core$cmp$impls$_impl_5$lt$h0123456789abcdef",
            ),
        ] {
            let js = run_case(
                int_desc(signed, bits),
                fn_def.clone(),
                true,
                true,
                cmp_item,
                link,
                Some(StandardOperation::PartialOrdLt),
            );
            assert!(
                js.contains(&format!("constructor === {ctor}"))
                    && js.contains("ArrayBuffer.isView(_b)")
                    && js.contains(".subarray(_v.$o, _v.$o + _l).sort()")
                    && js.contains("__rt.slice_sort_val("),
                "expected {ctor} fast path with slice_sort_val fallback, got:\n{js}"
            );
        }

        // Negative 1: f64 must NOT emit Float64Array.sort (NaN / -0 semantics).
        let f64_desc = TypeDescriptor {
            id: ELEM,
            name: None,
            kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: base_js(ELEM),
        };
        let js_f64 = run_case(
            f64_desc,
            fn_def.clone(),
            true,
            true,
            cmp_item,
            "core$cmp$PartialOrd$lt$h0123456789abcdef",
            Some(StandardOperation::PartialOrdLt),
        );
        assert!(
            !js_f64.contains("subarray") && js_f64.contains("__rt.slice_sort_val("),
            "f64 must stay on __rt.slice_sort_val:\n{js_f64}"
        );

        // Negative 2: u64 must NOT emit BigUint64Array fast path.
        let js_u64 = run_case(
            int_desc(false, 64),
            fn_def.clone(),
            true,
            true,
            cmp_item,
            "core$cmp$PartialOrd$lt$h0123456789abcdef",
            Some(StandardOperation::PartialOrdLt),
        );
        assert!(
            !js_u64.contains("subarray") && js_u64.contains("__rt.slice_sort_val("),
            "u64 must stay on __rt.slice_sort_val:\n{js_u64}"
        );

        // Negative 3: transparent newtype over i32 (may have custom Ord) must NOT take fast path.
        let rev_desc = TypeDescriptor {
            id: ELEM,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 77,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::interns::StrId(0),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: INNER_I32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: INNER_I32,
                }),
                peeled: INNER_I32,
                ..base_js(ELEM)
            },
        };
        let js_rev = run_case(
            rev_desc,
            fn_def.clone(),
            true,
            true,
            cmp_item,
            "core$cmp$PartialOrd$lt$h0123456789abcdef",
            Some(StandardOperation::PartialOrdLt),
        );
        assert!(
            !js_rev.contains("subarray") && js_rev.contains("__rt.slice_sort_val("),
            "transparent newtype must stay on __rt.slice_sort_val:\n{js_rev}"
        );

        // Negative 4: custom Closure comparator on i32 must NOT take fast path.
        let closure_kind = TypeKind::Closure {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 88,
            },
            upvars: Vec::new(),
            fn_pointer_shim: None,
        };
        let js_closure = run_case(
            int_desc(true, 32),
            closure_kind,
            true,
            false,
            cmp_item,
            "my_crate$closure$h0123456789abcdef",
            None,
        );
        assert!(
            !js_closure.contains("subarray") && js_closure.contains("__rt.slice_sort_val("),
            "custom closure comparator must stay on __rt.slice_sort_val:\n{js_closure}"
        );

        // Negative 5: non-core FnDef or PartialOrd::gt must NOT take fast path.
        let js_non_core = run_case(
            int_desc(true, 32),
            fn_def.clone(),
            true,
            false,
            cmp_item,
            "core$cmp$PartialOrd$lt$h0123456789abcdef",
            Some(StandardOperation::PartialOrdLt),
        );
        assert!(
            !js_non_core.contains("subarray") && js_non_core.contains("__rt.slice_sort_val("),
            "non-core FnDef must stay on __rt.slice_sort_val:\n{js_non_core}"
        );
        let js_gt = run_case(
            int_desc(true, 32),
            fn_def,
            true,
            true,
            cmp_item,
            "core$cmp$impls$_impl_5$gt$h0123456789abcdef",
            None,
        );
        assert!(
            !js_gt.contains("subarray") && js_gt.contains("__rt.slice_sort_val("),
            "PartialOrd::gt must stay on __rt.slice_sort_val:\n{js_gt}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs JIR fixtures testing slice_sort_ind and slice_sort_str positive/negative cases"
    )]
    fn slice_sort_dispatches_specialized_val_ind_and_str_helpers() {
        const UNIT: TypeId = TypeId(1);
        const ELEM: TypeId = TypeId(2);
        const SLICE: TypeId = TypeId(3);
        const MUT_SLICE: TypeId = TypeId(4);
        const CMP_FN: TypeId = TypeId(5);
        const MUT_CMP_FN: TypeId = TypeId(6);
        const STR_TY: TypeId = TypeId(7);
        const WRAP_STR_TY: TypeId = TypeId(8);
        const INNER_STRING: TypeId = TypeId(9);

        let base_js = |id, is_indirect| JsFacts {
            is_indirect,
            ..JsFacts::plain(id)
        };

        struct CaseCfg {
            fat_str: bool,
            native_string: bool,
            custom_closure: bool,
        }

        let run_case = |elem_desc: TypeDescriptor, cfg: CaseCfg| -> String {
            let mut interns = Interns::new();
            let cmp_link = if cfg.custom_closure {
                "my_crate$closure$h0123456789abcdef"
            } else {
                "core$cmp$PartialOrd$lt$h0123456789abcdef"
            };
            let cmp_str = interns.intern_str(cmp_link);
            let sort_cmp_str = interns.intern_str("mires_sort_cmp$h0123456789abcdef");

            interns.intern_type(TypeDescriptor {
                id: UNIT,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: base_js(UNIT, false),
            });
            interns.intern_type(TypeDescriptor {
                id: STR_TY,
                name: None,
                kind: TypeKind::Str,
                layout: LayoutFacts::unknown(false),
                js: base_js(STR_TY, false),
            });
            interns.intern_type(TypeDescriptor {
                id: WRAP_STR_TY,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 91,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: mires_object::jir::interns::StrId(0),
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: STR_TY,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::unknown(false),
                js: JsFacts {
                    transparent: Some(TransparentField {
                        field: FieldIdx(0),
                        ty: STR_TY,
                    }),
                    peeled: STR_TY,
                    ..base_js(WRAP_STR_TY, false)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: INNER_STRING,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 92,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::String,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
                js: base_js(INNER_STRING, true),
            });
            interns.intern_type(elem_desc);
            interns.intern_type(TypeDescriptor {
                id: SLICE,
                name: None,
                kind: TypeKind::Slice(ELEM),
                layout: LayoutFacts::unknown(false),
                js: base_js(SLICE, false),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_SLICE,
                name: None,
                kind: TypeKind::Reference {
                    pointee: SLICE,
                    mutable: true,
                },
                layout: LayoutFacts::unknown(true),
                js: base_js(MUT_SLICE, false),
            });

            let cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 50,
                },
                instantiation: 0,
            };
            let cmp_kind = if cfg.custom_closure {
                TypeKind::Closure {
                    def: cmp_item.definition,
                    upvars: Vec::new(),
                    fn_pointer_shim: None,
                }
            } else {
                TypeKind::FnDef {
                    def: cmp_item.definition,
                    sig: SigId(0),
                    instance: Some(DirectItemRef {
                        item: cmp_item,
                        link_name: cmp_str,
                    }),
                }
            };
            interns.intern_type(TypeDescriptor {
                id: CMP_FN,
                name: None,
                kind: cmp_kind,
                layout: LayoutFacts::zst(),
                js: base_js(CMP_FN, false),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_CMP_FN,
                name: None,
                kind: TypeKind::Reference {
                    pointee: CMP_FN,
                    mutable: true,
                },
                layout: LayoutFacts::unknown(true),
                js: base_js(MUT_CMP_FN, false),
            });

            let sort_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            };
            let sort_cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 2,
                },
                instantiation: 0,
            };
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![MUT_SLICE, MUT_CMP_FN],
                result: UNIT,
            };
            let mut b = FuncBuilder::new(sort_item, sig.clone());
            let entry = FuncBuilder::ENTRY;
            let _v = b.param(MUT_SLICE, OriginId(0));
            let _f = b.param(MUT_CMP_FN, OriginId(0));
            b.effect(
                entry,
                OpKind::Call {
                    callee: crate::jir::repr::RCallee::Direct {
                        item: sort_cmp_item,
                        link_name: sort_cmp_str,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                },
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();

            let mut items: ItemIndex = BTreeMap::new();
            items.insert(
                cmp_item,
                ItemEntry {
                    name: cmp_link.to_owned(),
                    params: Some(2),
                    result: None,
                    arguments: Vec::new(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core: !cfg.custom_closure,
                    is_zst_closure_receiver: false,
                    standard: (!cfg.custom_closure).then_some(StandardOperation::PartialOrdLt),
                },
            );
            let name = JsName::new("test_sort".to_owned());
            let summary = ItemSummary::synthetic_available(name.clone(), Some(sort_item))
                .with_abi(Some(sig.abi));
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: sort_item,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            });
            let opts = Opts::default();
            let heap_plan = crate::analysis::heap::DEFAULT_HEAP_PLAN
                .clone()
                .with_native_string(cfg.native_string);
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let plans = WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                heap: &heap_plan,
                ..WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                origin_object: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                plans: &plans,
                call_retargets: &call_retargets,
                str_repr: crate::lower::StrWireRepr::from_fat(cfg.fat_str),
                ascii: None,
            };
            let lowered = try_lower_slice_sort(
                &input,
                &func,
                LoweringPhase::Final {
                    abi: None,
                    bigints: None,
                },
                None,
            )
            .expect("lowering succeeds")
            .expect("slice_sort produces lowered item");
            jsast::stmt_to_string(&lowered.decl)
        };

        let ref_str_desc = |pointee| TypeDescriptor {
            id: ELEM,
            name: None,
            kind: TypeKind::Reference {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
            js: base_js(ELEM, false),
        };
        let string_desc = |candidate| TypeDescriptor {
            id: ELEM,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 93,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
            js: base_js(ELEM, true),
        };

        // 1. Plain indirect struct -> __rt.slice_sort_ind
        let js_ind = run_case(
            string_desc(StructCandidate::None),
            CaseCfg {
                fat_str: false,
                native_string: true,
                custom_closure: false,
            },
        );
        assert!(
            js_ind.contains("__rt.slice_sort_ind(") && !js_ind.contains("slice_sort_str"),
            "indirect struct must dispatch to slice_sort_ind:\n{js_ind}"
        );

        // 2. `&str` under Bytes + !fat_str + Ord::lt -> __rt.slice_sort_str(..., false)
        let js_str = run_case(
            ref_str_desc(STR_TY),
            CaseCfg {
                fat_str: false,
                native_string: false,
                custom_closure: false,
            },
        );
        assert!(
            js_str.contains("if (_sl < 2)")
                && js_str.contains("__rt.slice_sort_str(_v.$b, _v.$o, _sl, false)"),
            "&str Ord::lt must guard len < 2 and dispatch to slice_sort_str(..., false):\n{js_str}"
        );

        // 3. NativeString (`String`) under Bytes + !fat_str + native_string_enabled -> slice_sort_str(..., true)
        let js_nstr = run_case(
            string_desc(StructCandidate::String),
            CaseCfg {
                fat_str: false,
                native_string: true,
                custom_closure: false,
            },
        );
        assert!(
            js_nstr.contains("if (_sl < 2)")
                && js_nstr.contains("__rt.slice_sort_str(_v.$b, _v.$o, _sl, true)"),
            "NativeString Ord::lt must guard len < 2 and dispatch to slice_sort_str(..., true):\n{js_nstr}"
        );

        // 4. Negative: `&str` with fat_str=true must NOT use slice_sort_str.
        let js_fat = run_case(
            ref_str_desc(STR_TY),
            CaseCfg {
                fat_str: true,
                native_string: false,
                custom_closure: false,
            },
        );
        assert!(
            js_fat.contains("__rt.slice_sort_val(") && !js_fat.contains("slice_sort_str"),
            "fat_str &str must fall back to slice_sort_val:\n{js_fat}"
        );

        // 5. Negative: `String` with native_string_enabled=false must use slice_sort_ind.
        let js_non_native = run_case(
            string_desc(StructCandidate::String),
            CaseCfg {
                fat_str: false,
                native_string: false,
                custom_closure: false,
            },
        );
        assert!(
            js_non_native.contains("__rt.slice_sort_ind(")
                && !js_non_native.contains("slice_sort_str"),
            "non-native String must fall back to slice_sort_ind:\n{js_non_native}"
        );

        // 7. Negative: `&MyStr` (transparent DST wrapper around `str`) must NOT use slice_sort_str.
        let js_wrap_str = run_case(
            ref_str_desc(WRAP_STR_TY),
            CaseCfg {
                fat_str: false,
                native_string: true,
                custom_closure: false,
            },
        );
        assert!(
            js_wrap_str.contains("__rt.slice_sort_val(") && !js_wrap_str.contains("slice_sort_str"),
            "&MyStr transparent wrapper must NOT use slice_sort_str:\n{js_wrap_str}"
        );

        // 8. Negative: transparent newtype over `String` must NOT use slice_sort_str.
        let mut wrap_string = string_desc(StructCandidate::String);
        wrap_string.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: INNER_STRING,
        });
        wrap_string.js.peeled = INNER_STRING;
        let js_wrap_string = run_case(
            wrap_string,
            CaseCfg {
                fat_str: false,
                native_string: true,
                custom_closure: false,
            },
        );
        assert!(
            js_wrap_string.contains("__rt.slice_sort_ind(")
                && !js_wrap_string.contains("slice_sort_str"),
            "transparent newtype over String must NOT use slice_sort_str:\n{js_wrap_string}"
        );

        // 9. Negative: custom closure comparator on `&str` must NOT use slice_sort_str.
        let js_custom = run_case(
            ref_str_desc(STR_TY),
            CaseCfg {
                fat_str: false,
                native_string: true,
                custom_closure: true,
            },
        );
        assert!(
            js_custom.contains("__rt.slice_sort_val(") && !js_custom.contains("slice_sort_str"),
            "custom closure on &str must fall back to slice_sort_val:\n{js_custom}"
        );
    }

    #[test]
    fn monomorphized_direct_slice_sort_respects_opt_mode_and_indirect() {
        use mires_object::opts::OptimizerMode;

        let base_js = JsFacts::plain;

        let run_case = |is_indirect: bool,
                        optimizer: OptimizerMode,
                        profile: Option<crate::opts::Profile>|
         -> String {
            let mut interns = Interns::new();
            let sort_cmp_str = interns.intern_str("mires_sort_cmp");

            const UNIT: TypeId = TypeId(1);
            const ELEM: TypeId = TypeId(2);
            const SLICE: TypeId = TypeId(3);
            const MUT_SLICE: TypeId = TypeId(4);
            const CMP_FN: TypeId = TypeId(5);
            const MUT_CMP_FN: TypeId = TypeId(6);

            interns.intern_type(TypeDescriptor {
                id: UNIT,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: base_js(UNIT),
            });
            interns.intern_type(TypeDescriptor {
                id: ELEM,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: mires_object::jir::types::IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    is_indirect,
                    ..base_js(ELEM)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: SLICE,
                name: None,
                kind: TypeKind::Slice(ELEM),
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
                js: base_js(SLICE),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_SLICE,
                name: None,
                kind: TypeKind::Reference {
                    pointee: SLICE,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: base_js(MUT_SLICE),
            });
            interns.intern_type(TypeDescriptor {
                id: CMP_FN,
                name: None,
                kind: TypeKind::Closure {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 91,
                    },
                    upvars: Vec::new(),
                    fn_pointer_shim: None,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: base_js(CMP_FN),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_CMP_FN,
                name: None,
                kind: TypeKind::Reference {
                    pointee: CMP_FN,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: base_js(MUT_CMP_FN),
            });

            let sort_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            };
            let sort_cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 2,
                },
                instantiation: 0,
            };
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![MUT_SLICE, MUT_CMP_FN],
                result: UNIT,
            };
            let mut b = FuncBuilder::new(sort_item, sig.clone());
            let entry = FuncBuilder::ENTRY;
            let _v = b.param(MUT_SLICE, OriginId(0));
            let _f = b.param(MUT_CMP_FN, OriginId(0));
            b.effect(
                entry,
                OpKind::Call {
                    callee: crate::jir::repr::RCallee::Direct {
                        item: sort_cmp_item,
                        link_name: sort_cmp_str,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                },
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();

            let mut items: ItemIndex = BTreeMap::new();
            items.insert(
                sort_cmp_item,
                ItemEntry {
                    name: "custom_direct_cmp".to_owned(),
                    params: Some(3),
                    result: None,
                    arguments: Vec::new(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            let name = JsName::new("test_direct_sort".to_owned());
            let summary = ItemSummary::synthetic_available(name.clone(), Some(sort_item))
                .with_abi(Some(sig.abi));
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: sort_item,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            });
            let opts = crate::opts::Opts::default()
                .with_optimizer(if optimizer == OptimizerMode::On {
                    crate::opts::OptimizerConfig::on()
                } else {
                    crate::opts::OptimizerConfig::default()
                })
                .with_profile(profile);
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let plans = WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                ..WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                origin_object: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                plans: &plans,
                call_retargets: &call_retargets,
                str_repr: crate::lower::StrWireRepr::Bytes,
                ascii: None,
            };
            let lowered = try_lower_slice_sort(
                &input,
                &func,
                LoweringPhase::Final {
                    abi: None,
                    bigints: None,
                },
                None,
            )
            .expect("lowering succeeds")
            .expect("slice_sort produces lowered item");
            jsast::stmt_to_string(&lowered.decl)
        };

        // Positive 1: non-indirect element with OptimizerMode::On emits monomorphized direct sort
        // with zero-alloc already-sorted pre-check before `Int32Array`.
        let opt_direct = run_case(false, OptimizerMode::On, None);
        assert!(
            opt_direct.contains("mires_sort_cmp(_is_less,")
                && !opt_direct.contains("__rt.slice_sort(")
                && opt_direct.contains("new Int32Array(")
                && opt_direct.contains("_sord"),
            "expected monomorphized direct slice sort with sorted pre-check, got:\n{opt_direct}"
        );

        // Positive 2: indirect element with OptimizerMode::On (non-ReleaseSize / ReleaseSpeed)
        // emits monomorphized indirect sort with direct comparator calls and `__rt.sync_boxes`.
        for prof in [None, Some(crate::opts::Profile::ReleaseSpeed)] {
            let opt_indirect = run_case(true, OptimizerMode::On, prof);
            assert!(
                opt_indirect.contains("mires_sort_cmp(_is_less,")
                    && opt_indirect.contains("__rt.sync_boxes(")
                    && !opt_indirect.contains("__rt.slice_sort_ind(")
                    && !opt_indirect.contains("new Int32Array("),
                "expected monomorphized indirect slice sort for profile={prof:?}, got:\n{opt_indirect}"
            );
        }

        // Negative 1: OptimizerMode::Off stays on __rt.slice_sort_val / __rt.slice_sort_ind.
        let unopt = run_case(false, OptimizerMode::Off, None);
        assert!(
            unopt.contains("__rt.slice_sort_val("),
            "unoptimized direct sort must stay on __rt.slice_sort_val:\n{unopt}"
        );
        let unopt_ind = run_case(true, OptimizerMode::Off, None);
        assert!(
            unopt_ind.contains("__rt.slice_sort_ind("),
            "unoptimized indirect sort must stay on __rt.slice_sort_ind:\n{unopt_ind}"
        );

        // Negative 2: ReleaseSize keeps indirect element sort compact on __rt.slice_sort_ind.
        let size_indirect = run_case(
            true,
            OptimizerMode::On,
            Some(crate::opts::Profile::ReleaseSize),
        );
        assert!(
            size_indirect.contains("__rt.slice_sort_ind(")
                && !size_indirect.contains("__rt.sync_boxes("),
            "ReleaseSize indirect element sort must stay on __rt.slice_sort_ind:\n{size_indirect}"
        );
    }

    #[test]
    fn flattened_slice_sort_forwards_capture_lanes_directly_and_adapts_indirect() {
        // Flattened multi-capture comparator (`capture_count == 2`): forwards both capture
        // lanes directly into `my_flat_cmp(_is_less_0, _is_less_1, ...)` with zero adapter in
        // optimized direct and non-ReleaseSize indirect modes, and adapts cleanly for ReleaseSize.
        let run_flat_cmp_case =
            |indirect_elem: bool, profile: Option<crate::opts::Profile>| -> String {
                use mires_object::jir::types::{IntFacts, IntWidth};
                const F_UNIT: TypeId = TypeId(1);
                const F_ELEM: TypeId = TypeId(2);
                const F_SLICE: TypeId = TypeId(3);
                const F_MUT_SLICE: TypeId = TypeId(4);
                let f_plain_js = |id: TypeId, is_indirect: bool| JsFacts {
                    is_indirect,
                    ..JsFacts::plain(id)
                };
                let mut interns = Interns::new();
                let sort_cmp_str = interns.intern_str("my_flat_cmp");
                interns.intern_type(TypeDescriptor {
                    id: F_UNIT,
                    name: None,
                    kind: TypeKind::Tuple(Vec::new()),
                    layout: LayoutFacts::zst(),
                    js: f_plain_js(F_UNIT, false),
                });
                interns.intern_type(TypeDescriptor {
                    id: F_ELEM,
                    name: None,
                    kind: if indirect_elem {
                        TypeKind::Tuple(vec![F_UNIT])
                    } else {
                        TypeKind::Integer {
                            signed: true,
                            width: IntWidth::W32,
                        }
                    },
                    layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                    js: JsFacts {
                        shape: if indirect_elem {
                            JsShape::Plain
                        } else {
                            JsShape::Int(IntFacts {
                                signed: true,
                                width: IntWidth::W32,
                            })
                        },
                        ..f_plain_js(F_ELEM, indirect_elem)
                    },
                });
                interns.intern_type(TypeDescriptor {
                    id: F_SLICE,
                    name: None,
                    kind: TypeKind::Slice(F_ELEM),
                    layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
                    js: f_plain_js(F_SLICE, false),
                });
                interns.intern_type(TypeDescriptor {
                    id: F_MUT_SLICE,
                    name: None,
                    kind: TypeKind::Reference {
                        pointee: F_SLICE,
                        mutable: true,
                    },
                    layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                    js: f_plain_js(F_MUT_SLICE, false),
                });
                let sort_item = ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 201,
                    },
                    instantiation: 0,
                };
                let cmp_item = ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 202,
                    },
                    instantiation: 0,
                };
                let sig = Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![F_MUT_SLICE, F_ELEM, F_ELEM],
                    result: F_UNIT,
                };
                let mut b = FuncBuilder::new(sort_item, sig.clone());
                let entry = FuncBuilder::ENTRY;
                let _v = b.param(F_MUT_SLICE, OriginId(0));
                let c0 = b.param(F_ELEM, OriginId(0));
                let c1 = b.param(F_ELEM, OriginId(0));
                let dummy = b.op(
                    entry,
                    OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                    F_ELEM,
                    OriginId(0),
                );
                b.effect(
                    entry,
                    OpKind::Call {
                        callee: crate::jir::repr::RCallee::Direct {
                            item: cmp_item,
                            link_name: sort_cmp_str,
                        },
                        args: vec![c0, c1, dummy, dummy],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                    },
                    OriginId(0),
                );
                b.terminate(entry, RTerm::Return(None));
                let func = b.finish();
                let name = JsName::new("test_flat_sort".to_owned());
                let summary = ItemSummary::synthetic_available(name.clone(), Some(sort_item))
                    .with_abi(Some(sig.abi));
                let body = Body::Function(mires_object::jir::semantic::FnBody {
                    item: sort_item,
                    signature: sig,
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Standard(StandardOperation::SliceSort),
                });
                let opts = Opts::default().with_optimized().with_profile(profile);
                let items: ItemIndex = BTreeMap::new();
                let drop_glue = DropGlueIndex::default();
                let vtables = VtableIndex::default();
                let call_retargets = CallRetargets::default();
                let plans = WholeProgramPlans {
                    items: &items,
                    drop_glue: &drop_glue,
                    vtables: &vtables,
                    ..WholeProgramPlans::default()
                };
                let input = LowerInput {
                    name: &name,
                    summary: &summary,
                    body: crate::item::BodyRef::Decoded(&body),
                    origins: None,
                    origin_object: None,
                    interns: &interns,
                    table: &interns.types,
                    opts: &opts,
                    plans: &plans,
                    call_retargets: &call_retargets,
                    str_repr: crate::lower::StrWireRepr::Bytes,
                    ascii: None,
                };
                let lowered = try_lower_slice_sort(
                    &input,
                    &func,
                    LoweringPhase::Final {
                        abi: None,
                        bigints: None,
                    },
                    None,
                )
                .expect("lowering succeeds")
                .expect("flattened slice_sort produces lowered item");
                jsast::stmt_to_string(&lowered.decl)
            };

        let flat_opt_js = run_flat_cmp_case(false, None);
        assert!(
            flat_opt_js.contains("function test_flat_sort(_v, _is_less_0, _is_less_1)")
                && flat_opt_js.contains("my_flat_cmp(_is_less_0, _is_less_1, _sra, _srb)"),
            "optimized flattened slice sort must pass capture lanes directly:\n{flat_opt_js}"
        );
        let flat_ind_speed_js = run_flat_cmp_case(true, Some(crate::opts::Profile::ReleaseSpeed));
        assert!(
            flat_ind_speed_js.contains("my_flat_cmp(_is_less_0, _is_less_1,")
                && flat_ind_speed_js.contains("__rt.sync_boxes(")
                && !flat_ind_speed_js.contains("__rt.slice_sort_ind("),
            "ReleaseSpeed indirect flattened slice sort must monomorphize directly:\n{flat_ind_speed_js}"
        );
        let flat_ind_size_js = run_flat_cmp_case(true, Some(crate::opts::Profile::ReleaseSize));
        assert!(
            flat_ind_size_js.contains("__rt.slice_sort_ind(")
                && flat_ind_size_js.contains("my_flat_cmp(_is_less_0, _is_less_1, _a, _b)"),
            "ReleaseSize indirect flattened slice sort must forward capture lanes through adapter:\n{flat_ind_size_js}"
        );
    }

    #[test]
    fn monomorphized_direct_and_indirect_slice_sort_execute_soundly_in_node() {
        let dir_decl = jsast::function(
            "sort_dir",
            vec!["_v".to_owned(), "_is_less".to_owned()],
            build_monomorphized_direct_slice_sort("cmp_dir", &["_is_less".to_owned()]),
        );
        let ind_decl = jsast::function(
            "sort_ind",
            vec!["_v".to_owned(), "_is_less".to_owned()],
            build_monomorphized_indirect_slice_sort("cmp_ind", &["_is_less".to_owned()]),
        );
        crate::lower::js::verify_ast::verify_decl(
            &dir_decl,
            &crate::lower::js::verify_ast::VerifyConfig::default(),
        )
        .expect("monomorphized direct sort AST verifies");
        crate::lower::js::verify_ast::verify_decl(
            &ind_decl,
            &crate::lower::js::verify_ast::VerifyConfig::default(),
        )
        .expect("monomorphized indirect sort AST verifies");

        let dir_js = jsast::stmt_to_string(&dir_decl);
        let ind_js = jsast::stmt_to_string(&ind_decl);
        let shim_js = mires_runtime::runtime_emit::emit_full_shim(false);
        let script = format!(
            "{shim_js}\n\
             const __rt = globalThis.__rt;\n\
             let dirCmps = 0;\n\
             function cmp_dir(_il, a, b) {{ dirCmps++; return a.$b[a.$o] < b.$b[b.$o]; }}\n\
             let indCmps = 0;\n\
             let indThrowAt = 0;\n\
             function cmp_ind(_il, a, b) {{\n\
               indCmps++;\n\
               if (indThrowAt > 0 && indCmps === indThrowAt) throw new Error('cmp-boom');\n\
               return a.k < b.k;\n\
             }}\n\
             {dir_js}\n\
             {ind_js}\n\
             // 1. Direct sort across all sizes + already-sorted pre-check.\n\
             for (const len of [0, 1, 2, 5, 16, 17, 36]) {{\n\
               const raw = Array.from({{ length: len }}, (_, i) => ((len - i) * 7) % 13);\n\
               const buf = [999, ...raw, -999];\n\
               sort_dir({{ $b: buf, $o: 1, $l: len }}, null);\n\
               const want = [...raw].sort((x, y) => x - y);\n\
               if (buf[0] !== 999 || buf[len + 1] !== -999) throw new Error('dir sentinel');\n\
               for (let i = 0; i < len; i++) if (buf[1 + i] !== want[i]) throw new Error('dir order ' + len);\n\
             }}\n\
             const preDir = Array.from({{ length: 32 }}, (_, i) => i);\n\
             dirCmps = 0;\n\
             sort_dir({{ $b: preDir, $o: 0, $l: 32 }}, null);\n\
             if (dirCmps !== 31) throw new Error('dir precheck cmps=' + dirCmps);\n\
             // 2. Indirect sort stability, tracked _boxes, untracked zero-symbol, already-sorted, and panic safety.\n\
             for (const len of [0, 1, 2, 6, 16, 17, 40]) {{\n\
               const pad = {{ k: -999, id: -1 }};\n\
               const items = Array.from({{ length: len }}, (_, i) => ({{ k: (len - i) % 5, id: i }}));\n\
               const buf = [pad, ...items, pad];\n\
               sort_ind({{ $b: buf, $o: 1, $l: len }}, null);\n\
               if (buf[0] !== pad || buf[len + 1] !== pad) throw new Error('ind sentinel');\n\
               for (let i = 0; i < len; i++) {{\n\
                 if (Object.getOwnPropertySymbols(buf[1 + i]).length !== 0) throw new Error('untracked sym');\n\
                 if (i > 0) {{\n\
                   const p = buf[i], c = buf[1 + i];\n\
                   if (!(p.k < c.k || (p.k === c.k && p.id < c.id))) throw new Error('ind unstable ' + len);\n\
                 }}\n\
               }}\n\
             }}\n\
             for (const len of [2, 6, 20]) {{\n\
               let seq = 0;\n\
               const nv = __rt.nv_zeroed_arr_fn_tracked(len, 8, 100, () => ({{ k: len - seq, id: seq++ }}));\n\
               __rt.erase_indirect({{ $b: nv.buf, $o: 1 }}, 16);\n\
               sort_ind({{ $b: nv.buf, $o: 0, $l: len }}, null);\n\
               for (let i = 0; i < len; i++) {{\n\
                 const slot = __rt._boxes.get(nv.buf[i]);\n\
                 if (!slot || slot.$b !== nv.buf || slot.$o !== i || slot.$es !== 16) throw new Error('ind boxes ' + len);\n\
               }}\n\
             }}\n\
             const preInd = Array.from({{ length: 32 }}, (_, i) => ({{ k: i >> 1, id: i }}));\n\
             indCmps = 0;\n\
             sort_ind({{ $b: preInd, $o: 0, $l: 32 }}, null);\n\
             if (indCmps !== 31) throw new Error('ind precheck cmps=' + indCmps);\n\
             let pSeq = 0;\n\
             const panicVec = __rt.nv_zeroed_arr_fn_tracked(8, 8, 100, () => ({{ k: 8 - pSeq, id: pSeq++ }}));\n\
             indCmps = 0; indThrowAt = 5;\n\
             let caught = false;\n\
             try {{ sort_ind({{ $b: panicVec.buf, $o: 0, $l: 8 }}, null); }} catch (e) {{ caught = String(e).includes('cmp-boom'); }}\n\
             indThrowAt = 0;\n\
             if (!caught) throw new Error('ind panic not thrown');\n\
             const ids = panicVec.buf.map((x) => x.id).sort((a, b) => a - b);\n\
             for (let i = 0; i < 8; i++) {{\n\
               if (ids[i] !== i) throw new Error('ind panic perm');\n\
               const slot = __rt._boxes.get(panicVec.buf[i]);\n\
               if (!slot || slot.$b !== panicVec.buf || slot.$o !== i) throw new Error('ind panic boxes');\n\
             }}\n"
        );
        let output = test_node::run(test_node::Node::Stdin(&script)).expect("spawn node");
        assert!(
            output.status.success(),
            "node verification of monomorphized slice_sort failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    #[derive(Clone, Copy)]
    enum OrdTestRepr {
        Bool,
        NumberSigned,
        IntTagFieldless,
        WireTagString,
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "test helper constructs synthetic 3-way Ordering SliceSort fixtures across lowering modes"
    )]
    fn build_3way_sort_case(
        fn_name: &str,
        cmp_name: &str,
        indirect_elem: bool,
        crosses_union: bool,
        capture_count: usize,
        ord_repr: OrdTestRepr,
        opts: Opts,
        track_panic_unwind: bool,
        heap: &crate::analysis::heap::HeapPlan,
    ) -> Result<Option<LoweredItem>, Decline> {
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, IntFacts, IntWidth, SpecializedEnumRepr,
            VariantDescriptor, WireEnumRepr,
        };

        const UNIT: TypeId = TypeId(1);
        const BOOL_TY: TypeId = TypeId(2);
        const ORD_TY: TypeId = TypeId(3);
        const ELEM: TypeId = TypeId(4);
        const SLICE: TypeId = TypeId(5);
        const MUT_SLICE: TypeId = TypeId(6);
        const CAP_TY: TypeId = TypeId(7);

        let mut interns = Interns::new();
        let cmp_str = interns.intern_str(cmp_name);
        let s_less = interns.intern_str("Less");
        let s_equal = interns.intern_str("Equal");
        let s_greater = interns.intern_str("Greater");
        let s_ordering = interns.intern_str("Ordering");
        let s_item = interns.intern_str("Row");

        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(UNIT),
        });
        interns.intern_type(TypeDescriptor {
            id: BOOL_TY,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(BOOL_TY),
        });
        let ord_variants = IndexVec::from(vec![
            VariantDescriptor {
                name: s_less,
                fields: IndexVec::new(),
                logical_discr: -1,
            },
            VariantDescriptor {
                name: s_equal,
                fields: IndexVec::new(),
                logical_discr: 0,
            },
            VariantDescriptor {
                name: s_greater,
                fields: IndexVec::new(),
                logical_discr: 1,
            },
        ]);
        let (wire_repr, spec_repr) = match ord_repr {
            OrdTestRepr::Bool | OrdTestRepr::NumberSigned => (
                WireEnumRepr::Number {
                    width: IntWidth::W8,
                    signed: true,
                },
                None,
            ),
            OrdTestRepr::IntTagFieldless => (
                WireEnumRepr::Tag { fieldless: true },
                Some(SpecializedEnumRepr::IntTag { fieldless: true }),
            ),
            OrdTestRepr::WireTagString => (WireEnumRepr::Tag { fieldless: true }, None),
        };
        let mut ord_js = JsFacts::plain(ORD_TY);
        ord_js.shape = JsShape::Enum(wire_repr);
        interns.intern_type(TypeDescriptor {
            id: ORD_TY,
            name: Some(s_ordering),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 300,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: ord_variants,
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: ord_js,
        });
        if let Some(spec) = spec_repr {
            interns.types.set_specialized_enum_repr(ORD_TY, spec);
        }
        let elem_def = DefinitionId {
            crate_id: 0,
            local_hash: 301,
        };
        interns.intern_type(TypeDescriptor {
            id: ELEM,
            name: indirect_elem.then_some(s_item),
            kind: if indirect_elem {
                TypeKind::Adt {
                    def: elem_def,
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_item,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: CAP_TY,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                }
            } else {
                TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W32,
                }
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: indirect_elem,
                crosses_transparent_union: crosses_union,
                shape: if indirect_elem {
                    JsShape::Plain
                } else {
                    JsShape::Int(IntFacts {
                        signed: true,
                        width: IntWidth::W32,
                    })
                },
                ..JsFacts::plain(ELEM)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: CAP_TY,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(CAP_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: SLICE,
            name: None,
            kind: TypeKind::Slice(ELEM),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(SLICE),
        });
        interns.intern_type(TypeDescriptor {
            id: MUT_SLICE,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(MUT_SLICE),
        });

        let sort_item = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 310,
            },
            instantiation: 0,
        };
        let cmp_item = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 311,
            },
            instantiation: 0,
        };
        let mut arguments = vec![MUT_SLICE];
        arguments.extend(std::iter::repeat_n(CAP_TY, capture_count));
        let sig = Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                ..AbiSignature::default()
            },
            arguments,
            result: UNIT,
        };
        let mut b = FuncBuilder::new(sort_item, sig.clone());
        let entry = FuncBuilder::ENTRY;
        let _v = b.param(MUT_SLICE, OriginId(0));
        let mut caps = Vec::with_capacity(capture_count);
        for _ in 0..capture_count {
            caps.push(b.param(CAP_TY, OriginId(0)));
        }
        let dummy = b.op(
            entry,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            CAP_TY,
            OriginId(0),
        );
        let mut cmp_args = caps;
        cmp_args.push(dummy);
        cmp_args.push(dummy);
        let ret_ty = match ord_repr {
            OrdTestRepr::Bool => BOOL_TY,
            OrdTestRepr::NumberSigned
            | OrdTestRepr::IntTagFieldless
            | OrdTestRepr::WireTagString => ORD_TY,
        };
        let _res = b.op(
            entry,
            OpKind::Call {
                callee: crate::jir::repr::RCallee::Direct {
                    item: cmp_item,
                    link_name: cmp_str,
                },
                args: cmp_args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
            },
            ret_ty,
            OriginId(0),
        );
        b.terminate(entry, RTerm::Return(None));
        let func = b.finish();

        let name = JsName::new(fn_name.to_owned());
        let summary =
            ItemSummary::synthetic_available(name.clone(), Some(sort_item)).with_abi(Some(sig.abi));
        let body = Body::Function(mires_object::jir::semantic::FnBody {
            item: sort_item,
            signature: sig,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Standard(StandardOperation::SliceSort),
        });
        let items: ItemIndex = BTreeMap::new();
        let drop_glue = DropGlueIndex::default();
        let vtables = VtableIndex::default();
        let call_retargets = CallRetargets::default();
        let plans = WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            vtables: &vtables,
            heap,
            track_panic_unwind,
            ..WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            plans: &plans,
            call_retargets: &call_retargets,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };
        try_lower_slice_sort(
            &input,
            &func,
            LoweringPhase::Final {
                abi: None,
                bigints: None,
            },
            None,
        )
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers positive Tier-1 3-way sort cases and every fail-closed gate in one table"
    )]
    fn slice_sort_3way_ordering_tier1_native_sort_and_fail_closed_gates() {
        use crate::analysis::heap::addr_free::AddrFreeRefParams;
        use crate::analysis::heap::{HeapPlan, TrackedSet};
        use mires_object::opts::{EcmaTarget, Profile};

        let opts_es2020 = Opts::default()
            .with_optimized()
            .with_ecma_target(EcmaTarget::Es2020);
        let opts_latest = Opts::default()
            .with_optimized()
            .with_ecma_target(EcmaTarget::Latest);
        let opts_es2018 = Opts::default()
            .with_optimized()
            .with_ecma_target(EcmaTarget::Es2018);
        let opts_size = Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSize))
            .with_ecma_target(EcmaTarget::Es2020);

        let clean_heap = HeapPlan::default().with_no_boxes();
        let boxed_heap = HeapPlan::default().with_boxed_defs(TrackedSet::All);
        let mut dir_af = AddrFreeRefParams::default();
        dir_af.no_addr_no_ret.insert(
            JsName::new("cmp_dir_3way".to_owned()),
            (1u64 << 1) | (1u64 << 2),
        );
        let dir_af_heap = HeapPlan::default()
            .with_no_boxes()
            .with_addr_free_ref_params(dir_af.into());

        // Positive 1: Indirect + Ordering::Number {-1, 0, 1} + Es2020 + abort -> Tier-1 `.sort(`
        // with zero subtraction and Tier-2 `=== -1`.
        let ind_num = jsast::stmt_to_string(
            &build_3way_sort_case(
                "sort_ind_num",
                "cmp_3way",
                true,
                false,
                1,
                OrdTestRepr::NumberSigned,
                opts_es2020.clone(),
                false,
                &clean_heap,
            )
            .expect("ok")
            .expect("lowered")
            .decl,
        );
        assert!(
            ind_num.contains("Array.isArray(_sb)")
                && ind_num.contains("function _sf1(_sx, _sy)")
                && ind_num.contains("return cmp_3way(_is_less, _sx, _sy);")
                && ind_num.contains("_sb.sort(_sf1)")
                && ind_num.contains("_sl <= 24")
                && ind_num.contains("_sb.slice(_so, _so + _sl)")
                && ind_num.contains("function _sf2(_sx, _sy)")
                && ind_num.contains("_st.sort(_sf2)")
                && ind_num.contains("=== -1"),
            "expected small <=24 in-place + Tier-1 full & sub-slice 3-way sort + Tier-2 === -1, got:\n{ind_num}"
        );

        // Positive 2: Indirect + Ordering::IntTag {0, 1, 2} + Latest + abort -> Tier-1 `- 1`
        // and Tier-2 `=== 0`.
        let ind_inttag = jsast::stmt_to_string(
            &build_3way_sort_case(
                "sort_ind_inttag",
                "cmp_inttag",
                true,
                false,
                1,
                OrdTestRepr::IntTagFieldless,
                opts_latest,
                false,
                &clean_heap,
            )
            .expect("ok")
            .expect("lowered")
            .decl,
        );
        assert!(
            ind_inttag.contains("return cmp_inttag(_is_less, _sx, _sy) - 1;")
                && ind_inttag.contains("_sb.sort(_sf1)")
                && ind_inttag.contains("=== 0"),
            "expected Tier-1 IntTag - 1 + Tier-2 === 0, got:\n{ind_inttag}"
        );

        // Positive 3: Zero-capture indirect Ordering::Number -> bare `_sb.sort(cmp_bare)`.
        let ind_bare = jsast::stmt_to_string(
            &build_3way_sort_case(
                "sort_ind_bare",
                "cmp_bare",
                true,
                false,
                0,
                OrdTestRepr::NumberSigned,
                opts_es2020.clone(),
                false,
                &clean_heap,
            )
            .expect("ok")
            .expect("lowered")
            .decl,
        );
        assert!(
            ind_bare.contains("_sb.sort(cmp_bare)") && ind_bare.contains("_st.sort(cmp_bare)"),
            "expected zero-capture bare `_sb.sort(cmp_bare)` and `_st.sort(cmp_bare)`, got:\n{ind_bare}"
        );

        // Positive 4: ReleaseSize indirect still gets Tier-1 `.sort(` + compact `__rt.slice_sort_ind`.
        let ind_size = jsast::stmt_to_string(
            &build_3way_sort_case(
                "sort_ind_size",
                "cmp_3way",
                true,
                false,
                1,
                OrdTestRepr::NumberSigned,
                opts_size,
                false,
                &clean_heap,
            )
            .expect("ok")
            .expect("lowered")
            .decl,
        );
        assert!(
            ind_size.contains("_sb.sort(")
                && ind_size.contains("__rt.slice_sort_ind(_sb, _so, _sl,")
                && ind_size.contains("=== -1"),
            "ReleaseSize indirect 3-way sort must keep Tier-1 + compact Tier-2:\n{ind_size}"
        );

        // Positive 5: Direct (`!is_indirect`) + NoAddrNoRet -> Tier-1 `.sort(` with frame-local
        // scratch slots `_sba`/`_sbb`/`_sra`/`_srb`.
        let dir_num = jsast::stmt_to_string(
            &build_3way_sort_case(
                "sort_dir_num",
                "cmp_dir_3way",
                false,
                false,
                1,
                OrdTestRepr::NumberSigned,
                opts_es2020.clone(),
                false,
                &dir_af_heap,
            )
            .expect("ok")
            .expect("lowered")
            .decl,
        );
        assert!(
            dir_num.contains("_sb.sort(")
                && dir_num.contains("_st.sort(")
                && dir_num.contains("_sba")
                && dir_num.contains("cmp_dir_3way(_is_less, _sra, _srb)"),
            "direct 3-way sort with NoAddrNoRet must emit Tier-1 scratch-slot full + sub-slice sort:\n{dir_num}"
        );

        // Negative 1: Es2018 fails closed to Tier-2 (no `.sort(`).
        let es2018_js = jsast::stmt_to_string(
            &build_3way_sort_case(
                "sort_es2018",
                "cmp_3way",
                true,
                false,
                1,
                OrdTestRepr::NumberSigned,
                opts_es2018,
                false,
                &clean_heap,
            )
            .expect("ok")
            .expect("lowered")
            .decl,
        );
        assert!(
            !es2018_js.contains(".sort(") && es2018_js.contains("=== -1"),
            "Es2018 must fail closed to Tier-2 stable merge sort:\n{es2018_js}"
        );

        // Negative 2: panic=unwind (`track_panic_unwind == true`) fails closed to Tier-2.
        let unwind_js = jsast::stmt_to_string(
            &build_3way_sort_case(
                "sort_unwind",
                "cmp_3way",
                true,
                false,
                1,
                OrdTestRepr::NumberSigned,
                opts_es2020.clone(),
                true,
                &clean_heap,
            )
            .expect("ok")
            .expect("lowered")
            .decl,
        );
        assert!(
            !unwind_js.contains(".sort(") && unwind_js.contains("=== -1"),
            "track_panic_unwind must fail closed to panic-safe Tier-2:\n{unwind_js}"
        );

        // Negative 3: `_boxes`-tracked element fails closed to Tier-2.
        let boxed_js = jsast::stmt_to_string(
            &build_3way_sort_case(
                "sort_boxed",
                "cmp_3way",
                true,
                false,
                1,
                OrdTestRepr::NumberSigned,
                opts_es2020.clone(),
                false,
                &boxed_heap,
            )
            .expect("ok")
            .expect("lowered")
            .decl,
        );
        assert!(
            !boxed_js.contains(".sort(") && boxed_js.contains("__rt.sync_boxes("),
            "needs_box_tracking element must fail closed to Tier-2 with sync_boxes:\n{boxed_js}"
        );

        // Negative 4: 2-way `bool` comparator NEVER delegates to `Array.prototype.sort`.
        let bool_js = jsast::stmt_to_string(
            &build_3way_sort_case(
                "sort_bool",
                "cmp_bool",
                true,
                false,
                1,
                OrdTestRepr::Bool,
                opts_es2020.clone(),
                false,
                &clean_heap,
            )
            .expect("ok")
            .expect("lowered")
            .decl,
        );
        assert!(
            !bool_js.contains(".sort("),
            "2-way bool comparator must NEVER delegate to Array.prototype.sort:\n{bool_js}"
        );

        // Negative 5: Direct (`!is_indirect`) without NoAddrNoRet fails closed to Tier-2.
        let dir_no_af_js = jsast::stmt_to_string(
            &build_3way_sort_case(
                "sort_dir_no_af",
                "cmp_dir_3way",
                false,
                false,
                1,
                OrdTestRepr::NumberSigned,
                opts_es2020.clone(),
                false,
                &clean_heap,
            )
            .expect("ok")
            .expect("lowered")
            .decl,
        );
        assert!(
            !dir_no_af_js.contains(".sort("),
            "direct 3-way sort without NoAddrNoRet must fail closed to Tier-2:\n{dir_no_af_js}"
        );

        // Negative 6: String `WireTag` Ordering fails closed (`Ok(None)`).
        let wire_tag = build_3way_sort_case(
            "sort_wire_tag",
            "cmp_wire_tag",
            true,
            false,
            1,
            OrdTestRepr::WireTagString,
            opts_es2020.clone(),
            false,
            &clean_heap,
        )
        .expect("ok");
        assert!(
            wire_tag.is_none(),
            "non-numeric string-tagged Ordering must fail closed (`Ok(None)`)"
        );

        // Negative 7: `crosses_transparent_union` (e.g. `MaybeUninit<T>`, may hold `undefined`)
        // fails closed to Tier-2.
        let union_js = jsast::stmt_to_string(
            &build_3way_sort_case(
                "sort_union",
                "cmp_3way",
                true,
                true,
                1,
                OrdTestRepr::NumberSigned,
                opts_es2020,
                false,
                &clean_heap,
            )
            .expect("ok")
            .expect("lowered")
            .decl,
        );
        assert!(
            !union_js.contains(".sort("),
            "transparent-union element (possible JS undefined) must fail closed to Tier-2:\n{union_js}"
        );
    }

    #[test]
    fn slice_sort_3way_ordering_executes_soundly_in_node() {
        use crate::analysis::heap::addr_free::AddrFreeRefParams;
        use crate::analysis::heap::HeapPlan;
        use mires_object::opts::{EcmaTarget, Profile};

        let opts_es2020 = Opts::default()
            .with_optimized()
            .with_ecma_target(EcmaTarget::Es2020);
        let opts_es2018 = Opts::default()
            .with_optimized()
            .with_ecma_target(EcmaTarget::Es2018);
        let opts_size = Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSize))
            .with_ecma_target(EcmaTarget::Es2020);

        let clean_heap = HeapPlan::default().with_no_boxes();
        let mut dir_af = AddrFreeRefParams::default();
        dir_af.no_addr_no_ret.insert(
            JsName::new("cmp_dir_num".to_owned()),
            (1u64 << 1) | (1u64 << 2),
        );
        let dir_af_heap = HeapPlan::default()
            .with_no_boxes()
            .with_addr_free_ref_params(dir_af.into());

        let decls = [
            build_3way_sort_case(
                "sort_ind_num",
                "cmp_ind_num",
                true,
                false,
                1,
                OrdTestRepr::NumberSigned,
                opts_es2020.clone(),
                false,
                &clean_heap,
            )
            .unwrap()
            .unwrap()
            .decl,
            build_3way_sort_case(
                "sort_ind_inttag",
                "cmp_ind_inttag",
                true,
                false,
                1,
                OrdTestRepr::IntTagFieldless,
                opts_es2020.clone(),
                false,
                &clean_heap,
            )
            .unwrap()
            .unwrap()
            .decl,
            build_3way_sort_case(
                "sort_dir_num",
                "cmp_dir_num",
                false,
                false,
                1,
                OrdTestRepr::NumberSigned,
                opts_es2020,
                false,
                &dir_af_heap,
            )
            .unwrap()
            .unwrap()
            .decl,
            build_3way_sort_case(
                "sort_es2018_num",
                "cmp_ind_num",
                true,
                false,
                1,
                OrdTestRepr::NumberSigned,
                opts_es2018,
                false,
                &clean_heap,
            )
            .unwrap()
            .unwrap()
            .decl,
            build_3way_sort_case(
                "sort_size_inttag",
                "cmp_ind_inttag",
                true,
                false,
                1,
                OrdTestRepr::IntTagFieldless,
                opts_size,
                false,
                &clean_heap,
            )
            .unwrap()
            .unwrap()
            .decl,
        ];
        for decl in &decls {
            crate::lower::js::verify_ast::verify_decl(
                decl,
                &crate::lower::js::verify_ast::VerifyConfig::default(),
            )
            .expect("3-way slice_sort AST verifies");
        }
        let funcs_js: String = decls
            .iter()
            .map(jsast::stmt_to_string)
            .collect::<Vec<_>>()
            .join("\n");
        let shim_js = mires_runtime::runtime_emit::emit_full_shim(false);
        let script = format!(
            "{shim_js}\n\
             const __rt = globalThis.__rt;\n\
             function cmp_ind_num(_cap, a, b) {{ return a.k < b.k ? -1 : a.k > b.k ? 1 : 0; }}\n\
             function cmp_ind_inttag(_cap, a, b) {{ return a.k < b.k ? 0 : a.k > b.k ? 2 : 1; }}\n\
             let reenterBudget = 0;\n\
             function cmp_dir_num(cap, a, b) {{\n\
               if (reenterBudget > 0) {{\n\
                 reenterBudget--;\n\
                 const inner = [9, 2, 7, 1];\n\
                 sort_dir_num({{ $b: inner, $o: 0, $l: 4 }}, 1);\n\
                 if (inner.join(',') !== '1,2,7,9') throw new Error('reentrant inner');\n\
               }}\n\
               const av = a.$b[a.$o], bv = b.$b[b.$o];\n\
               const d = (av - bv) * cap;\n\
               return d < 0 ? -1 : d > 0 ? 1 : 0;\n\
             }}\n\
             {funcs_js}\n\
             function checkStable(arr, off, len, label) {{\n\
               for (let i = 1; i < len; i++) {{\n\
                 const p = arr[off + i - 1], c = arr[off + i];\n\
                 if (!(p.k < c.k || (p.k === c.k && p.id < c.id))) {{\n\
                   throw new Error(label + ' unstable at ' + i + ' len=' + len);\n\
                 }}\n\
               }}\n\
             }}\n\
             const origProtoSort = Array.prototype.sort;\n\
             let protoSortCalls = 0;\n\
             Array.prototype.sort = function(cb) {{\n\
               protoSortCalls++;\n\
               return origProtoSort.call(this, cb);\n\
             }};\n\
             try {{\n\
               for (const [fn, label, expectNative, smallCutoff] of [\n\
                 [sort_ind_num, 'ind_num', true, 24],\n\
                 [sort_ind_inttag, 'ind_inttag', true, 24],\n\
                 [sort_es2018_num, 'es2018_num', false, 24],\n\
                 [sort_size_inttag, 'size_inttag', true, 1],\n\
               ]) {{\n\
                 for (const len of [0, 1, 2, 5, 15, 16, 24, 25, 40, 128]) {{\n\
                   // 1. Full plain JS Array (ReleaseSpeed <= 24 runs in-place insertion sort; ReleaseSize / > 24 uses Tier-1 when expectNative, Tier-2 for Es2018)\n\
                   const full = Array.from({{ length: len }}, (_, i) => ({{ k: ((len - i) * 5) % 7, id: i }}));\n\
                   let nativeCalls = 0;\n\
                   Object.defineProperty(full, 'sort', {{\n\
                     value(cb) {{ nativeCalls++; return origProtoSort.call(this, cb); }},\n\
                     configurable: true,\n\
                   }});\n\
                   protoSortCalls = 0;\n\
                   fn({{ $b: full, $o: 0, $l: len }}, null);\n\
                   checkStable(full, 0, len, label + '_full');\n\
                   if (len > smallCutoff) {{\n\
                     if (expectNative && nativeCalls !== 1) throw new Error(label + ' expected Tier-1 sort');\n\
                     if (!expectNative && nativeCalls !== 0) throw new Error(label + ' must not call native sort');\n\
                   }} else {{\n\
                     if (nativeCalls !== 0) throw new Error(label + ' <=cutoff must run in-place insertion sort');\n\
                   }}\n\
                   // 2. Non-packed Vec prefix slice (`o = 0`, `l < b.length`, trailing `undefined` cap slots):\n\
                   const prefix = [...Array.from({{ length: len }}, (_, i) => ({{ k: ((len - i) * 7) % 9, id: i }})), undefined, undefined, undefined, undefined];\n\
                   let prefixDirectCalls = 0;\n\
                   Object.defineProperty(prefix, 'sort', {{\n\
                     value(cb) {{ prefixDirectCalls++; return origProtoSort.call(this, cb); }},\n\
                     configurable: true,\n\
                   }});\n\
                   protoSortCalls = 0;\n\
                   fn({{ $b: prefix, $o: 0, $l: len }}, null);\n\
                   if (prefixDirectCalls !== 0) throw new Error(label + ' prefix must not sort backing buf directly');\n\
                   if (prefix.length !== len + 4) throw new Error(label + ' prefix mutated length');\n\
                   for (let k = len; k < len + 4; k++) if (prefix[k] !== undefined) throw new Error(label + ' prefix cap clobbered');\n\
                   checkStable(prefix, 0, len, label + '_prefix');\n\
                   const wantSubNative = expectNative && len > (smallCutoff === 1 ? 15 : smallCutoff) ? 1 : 0;\n\
                   if (protoSortCalls !== wantSubNative) throw new Error(label + '_prefix protoSortCalls=' + protoSortCalls + ' want=' + wantSubNative + ' len=' + len);\n\
                   // 3. Mid sub-slice (`o = 1`, `l < b.length`): len > 24 uses Tier-1 slice-sort-copy;\n\
                   //    len <= 24 runs zero-alloc in-place insertion sort; both preserve sentinels and length.\n\
                   const pad = {{ k: -999, id: -1 }};\n\
                   const sub = [pad, ...Array.from({{ length: len }}, (_, i) => ({{ k: ((len - i) * 3) % 5, id: i }})), pad];\n\
                   let subDirectCalls = 0;\n\
                   Object.defineProperty(sub, 'sort', {{\n\
                     value(cb) {{ subDirectCalls++; return origProtoSort.call(this, cb); }},\n\
                     configurable: true,\n\
                   }});\n\
                   protoSortCalls = 0;\n\
                   fn({{ $b: sub, $o: 1, $l: len }}, null);\n\
                   if (subDirectCalls !== 0) throw new Error(label + ' subslice must not sort backing buf directly');\n\
                   if (sub.length !== len + 2 || sub[0] !== pad || sub[len + 1] !== pad) throw new Error(label + ' sentinel');\n\
                   checkStable(sub, 1, len, label + '_sub');\n\
                   if (protoSortCalls !== wantSubNative) throw new Error(label + '_sub protoSortCalls=' + protoSortCalls + ' want=' + wantSubNative + ' len=' + len);\n\
                 }}\n\
               }}\n\
               // Direct 3-way sort: <= 24 in-place insertion sort; > 24 full Array (Tier-1 + reentrancy), Vec prefix & sub-slice (Tier-1), TypedArray (Tier-2).\n\
               for (const len of [0, 1, 2, 5, 15, 24, 25, 48]) {{\n\
                 const raw = Array.from({{ length: len }}, (_, i) => ((len - i) * 11) % 19 - 9);\n\
                 const full = [...raw];\n\
                 let dirNative = 0;\n\
                 Object.defineProperty(full, 'sort', {{\n\
                   value(cb) {{ dirNative++; return origProtoSort.call(this, cb); }},\n\
                   configurable: true,\n\
                 }});\n\
                 reenterBudget = len === 25 ? 2 : 0;\n\
                 sort_dir_num({{ $b: full, $o: 0, $l: len }}, 1);\n\
                 const want = [...raw].sort((a, b) => a - b);\n\
                 if (len > 24 && dirNative !== 1) throw new Error('dir expected Tier-1');\n\
                 if (len <= 24 && dirNative !== 0) throw new Error('dir <=24 must run in-place');\n\
                 for (let i = 0; i < len; i++) if (full[i] !== want[i]) throw new Error('dir full ' + len);\n\
                 const prefix = [...raw, undefined, undefined, undefined];\n\
                 protoSortCalls = 0;\n\
                 sort_dir_num({{ $b: prefix, $o: 0, $l: len }}, 1);\n\
                 if (prefix.length !== len + 3) throw new Error('dir prefix length');\n\
                 if (protoSortCalls !== (len > 24 ? 1 : 0)) throw new Error('dir prefix protoSortCalls ' + len + '=' + protoSortCalls);\n\
                 for (let i = 0; i < len; i++) if (prefix[i] !== want[i]) throw new Error('dir prefix ' + len);\n\
                 for (let k = len; k < len + 3; k++) if (prefix[k] !== undefined) throw new Error('dir prefix cap');\n\
                 const sub = [999, ...raw, -999];\n\
                 const wantDesc = [...raw].sort((a, b) => b - a);\n\
                 protoSortCalls = 0;\n\
                 reenterBudget = len === 25 ? 2 : 0;\n\
                 sort_dir_num({{ $b: sub, $o: 1, $l: len }}, -1);\n\
                 if (sub.length !== len + 2 || sub[0] !== 999 || sub[len + 1] !== -999) throw new Error('dir sub sentinel');\n\
                 if (len !== 25 && protoSortCalls !== (len > 24 ? 1 : 0)) throw new Error('dir sub protoSortCalls ' + len + '=' + protoSortCalls);\n\
                 if (len === 25 && protoSortCalls < 1) throw new Error('dir sub reentrant must use Tier-1');\n\
                 for (let i = 0; i < len; i++) if (sub[1 + i] !== wantDesc[i]) throw new Error('dir sub ' + len);\n\
                 const ta = Int32Array.from(raw);\n\
                 protoSortCalls = 0;\n\
                 sort_dir_num({{ $b: ta, $o: 0, $l: len }}, 1);\n\
                 if (protoSortCalls !== 0) throw new Error('dir ta must not call Array.prototype.sort');\n\
                 for (let i = 0; i < len; i++) if (ta[i] !== want[i]) throw new Error('dir ta ' + len);\n\
               }}\n\
             }} finally {{\n\
               Array.prototype.sort = origProtoSort;\n\
             }}\n"
        );
        let output = test_node::run(test_node::Node::Stdin(&script)).expect("spawn node");
        assert!(
            output.status.success(),
            "node verification of 3-way Ordering slice_sort failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    #[test]
    fn tier1_native_3way_dynamic_witness_emits_post_invariant_on_both_branches() {
        let emit = SortEmit {
            cmp_name: "cmp_ord",
            capture_params: &[],
            capture_is_zst: &[],
            cmp_kind: SliceSortCmpKind::Ordering(OrderingCmpRepr {
                less: -1.0,
                equal: 0.0,
            }),
            emit_dw: true,
            bounds_msg: "bounds",
            invariant_msg: "post_inv_marker",
        };
        let js_ind = jsast::stmt_to_string(&emit.tier1_native_3way_if(
            true,
            Tier1Native3Way {
                ord: OrderingCmpRepr {
                    less: -1.0,
                    equal: 0.0,
                },
                guard_undef: false,
                allow_typed_array: false,
            },
            true,
        ));
        assert_eq!(
            js_ind.matches("post_inv_marker").count(),
            2,
            "expected post_invariant_check on both full and sub-slice Tier-1 branches:\n{js_ind}"
        );
        let js_dir = jsast::stmt_to_string(&emit.tier1_native_3way_if(
            false,
            Tier1Native3Way {
                ord: OrderingCmpRepr {
                    less: -1.0,
                    equal: 0.0,
                },
                guard_undef: false,
                allow_typed_array: false,
            },
            true,
        ));
        assert_eq!(
            js_dir.matches("post_inv_marker").count(),
            2,
            "expected post_invariant_check on both direct full and sub-slice Tier-1 branches:\n{js_dir}"
        );
    }

    #[test]
    fn addr_free_analyzed_slice_sort_cmp_unlocks_tier1_direct_sort() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::analyze_reachable;
        use crate::item::{LinkItem, LinkJir};
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::item::AllocatorProvider;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{
            AbiSignature, BinaryOp, Body, BodySemantic, CastKind, DefinitionId, FnBody, ItemId,
            Signature, StandardOperation,
        };
        use mires_object::jir::types::{
            IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor, TypeId, TypeKind,
        };
        use mires_object::object::{ItemKind, Linkage};
        use mires_object::opts::EcmaTarget;
        use std::collections::BTreeSet;
        use std::num::NonZeroU64;
        use std::sync::Arc;

        const T_I32: TypeId = TypeId(1);
        const T_REF_I32: TypeId = TypeId(2);
        const T_CAP: TypeId = TypeId(3);
        const T_ORD: TypeId = TypeId(4);
        const T_RAW_I32: TypeId = TypeId(5);

        let build_cmp_item = |name: &str, local_hash: u64, expose_addr: bool| {
            let mut cmp_interns = Interns::new();
            let mk_int = |id, signed, width, bytes| TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer { signed, width },
                layout: LayoutFacts::sized(bytes, NonZeroU64::new(bytes).expect("non-zero")),
                js: JsFacts {
                    is_indirect: false,
                    needs_clone: false,
                    shape: JsShape::Int(IntFacts { signed, width }),
                    ..JsFacts::plain(id)
                },
            };
            cmp_interns.intern_type(mk_int(T_I32, true, IntWidth::W32, 4));
            cmp_interns.intern_type(TypeDescriptor {
                id: T_REF_I32,
                name: None,
                kind: TypeKind::Reference {
                    pointee: T_I32,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts::plain(T_REF_I32),
            });
            cmp_interns.intern_type(mk_int(T_CAP, false, IntWidth::W32, 4));
            cmp_interns.intern_type(mk_int(T_ORD, true, IntWidth::W8, 1));
            cmp_interns.intern_type(TypeDescriptor {
                id: T_RAW_I32,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: T_I32,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts::plain(T_RAW_I32),
            });

            let cmp_id = ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash,
                },
                instantiation: 0,
            };
            let cmp_sig = Signature {
                arguments: vec![T_CAP, T_REF_I32, T_REF_I32],
                result: T_ORD,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(cmp_id, cmp_sig.clone());
            let entry = FuncBuilder::ENTRY;
            let _cap = b.param(T_CAP, OriginId(0));
            let pa = b.param(T_REF_I32, OriginId(0));
            let pb = b.param(T_REF_I32, OriginId(0));
            let ord = if expose_addr {
                let raw_a = b.op(
                    entry,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: pa,
                        from: T_REF_I32,
                        to: T_RAW_I32,
                    },
                    T_RAW_I32,
                    OriginId(0),
                );
                let addr_a = b.op(
                    entry,
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: raw_a,
                        from: T_RAW_I32,
                        to: T_CAP,
                    },
                    T_CAP,
                    OriginId(0),
                );
                let vb = b.op(entry, OpKind::Deref(pb), T_I32, OriginId(0));
                let vb_u = b.op(
                    entry,
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: vb,
                        from: T_I32,
                        to: T_CAP,
                    },
                    T_CAP,
                    OriginId(0),
                );
                b.op(
                    entry,
                    OpKind::Binary {
                        op: BinaryOp::Cmp,
                        l: addr_a,
                        r: vb_u,
                        ty: T_CAP,
                    },
                    T_ORD,
                    OriginId(0),
                )
            } else {
                let va = b.op(entry, OpKind::Deref(pa), T_I32, OriginId(0));
                let vb = b.op(entry, OpKind::Deref(pb), T_I32, OriginId(0));
                b.op(
                    entry,
                    OpKind::Binary {
                        op: BinaryOp::Cmp,
                        l: va,
                        r: vb,
                        ty: T_I32,
                    },
                    T_ORD,
                    OriginId(0),
                )
            };
            b.terminate(entry, RTerm::Return(Some(ord)));
            let cmp_func = b.finish();

            let cmp_name = JsName::new(name.to_owned());
            let linkage = Linkage::rooted(name.into());
            let body = Body::Function(FnBody {
                item: cmp_id,
                signature: cmp_sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(StandardOperation::SliceSortCmp),
            });
            let summary = crate::jir::summary::ItemSummary::synthetic_available(
                cmp_name.clone(),
                Some(cmp_id),
            )
            .with_kind(ItemKind::Fn)
            .with_linkage(linkage.clone());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
                Arc::new(cmp_interns),
            );
            let link_item = LinkItem {
                name: cmp_name.clone(),
                kind: ItemKind::Fn,
                crate_name: "test".to_owned(),
                debug_path: name.to_owned(),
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
            };
            (cmp_name, link_item, cmp_func)
        };

        let (clean_name, clean_item, clean_func) =
            build_cmp_item("mires_sort_cmp_ord_direct", 42, false);
        let (addr_name, addr_item, addr_func) = build_cmp_item("mires_sort_cmp_ord_addr", 43, true);
        let mut table = BTreeMap::new();
        table.insert(clean_name.clone(), clean_item);
        table.insert(addr_name.clone(), addr_item);
        let mut funcs = BTreeMap::new();
        funcs.insert(clean_name.clone(), Ok(clean_func));
        funcs.insert(addr_name.clone(), Ok(addr_func));

        let opts = Opts::default()
            .with_optimized()
            .with_ecma_target(EcmaTarget::Es2020);
        let heap = analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::proxy_free_elide_scalar(),
        );

        let clean_lowered = build_3way_sort_case(
            "sort_dir_from_solver",
            clean_name.as_str(),
            false,
            false,
            1,
            OrdTestRepr::NumberSigned,
            opts.clone(),
            false,
            &heap,
        )
        .expect("ok")
        .expect("lowered");
        let clean_js = jsast::stmt_to_string(&clean_lowered.decl);
        assert!(
            clean_js.contains("_sb.sort(") && clean_js.contains("_st.sort("),
            "addr_free-analyzed clean SliceSortCmp must unlock Tier-1 direct .sort():\n{clean_js}"
        );

        let addr_lowered = build_3way_sort_case(
            "sort_dir_addr_observed",
            addr_name.as_str(),
            false,
            false,
            1,
            OrdTestRepr::NumberSigned,
            opts,
            false,
            &heap,
        )
        .expect("ok")
        .expect("lowered");
        let addr_js = jsast::stmt_to_string(&addr_lowered.decl);
        assert!(
            !addr_js.contains("_sb.sort(") && !addr_js.contains("_st.sort("),
            "address-observing SliceSortCmp must stay fail-closed without Tier-1 direct .sort():\n{addr_js}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds self-contained Tier-1 and ScalarRef SliceSort JIR fixtures"
    )]
    fn tier1_sort_avoids_noinline_and_supports_direct_value_scalar_ref_cmp() {
        use crate::analysis::heap::HeapPlan;
        use crate::lower::ActiveAbi;
        use crate::plan::abi_flat::{AbiPlan, FlatParam, FlatReturnMode, FlatSig};
        use mires_object::item::ItemKind;
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, IntFacts, IntWidth, VariantDescriptor, WireEnumRepr,
        };
        use mires_object::opts::{EcmaTarget, Profile};

        // 1. Positive (Goal 2a): Tier-1 comparator wrapper uses local `Stmt::FunctionDecl` so
        //    compact printing with `emit_noinline = true` (`ReleaseSpeed`) emits ZERO
        //    `/*#__NOINLINE__*/` annotations on the comparator call.
        let opts_speed = Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed))
            .with_ecma_target(EcmaTarget::Es2020);
        let clean_heap = HeapPlan::default().with_no_boxes();
        let lowered = build_3way_sort_case(
            "sort_speed_no_noinline",
            "cmp_tiny",
            true,
            false,
            1,
            OrdTestRepr::NumberSigned,
            opts_speed.clone(),
            false,
            &clean_heap,
        )
        .expect("ok")
        .expect("lowered");
        let (compact_js, _) = mires_jsast::jsast::render_item_mapped(
            &lowered.decl,
            ItemKind::Fn,
            "sort_speed_no_noinline",
            None,
            &[],
            false,
            &opts_speed,
        );
        assert!(
            !compact_js.contains("/*#__NOINLINE__*/"),
            "Tier-1 sort comparator call must not emit /*#__NOINLINE__*/ in ReleaseSpeed:\n{compact_js}"
        );
        assert!(
            compact_js.contains("function _sf1(") && compact_js.contains(".sort(_sf1)"),
            "expected local helper function for Tier-1 comparator:\n{compact_js}"
        );

        // 2. Positive & Negative (Goal 2b): Direct (`!is_indirect`) `i32` slice where `cmp_item`
        //    was flattened to `ScalarRef { access: Shared }` passes `(c, d)` directly with ZERO
        //    `_sba`/`_sbb`/`_sra`/`_srb` scratch slots; `MutWritten` fails closed.
        let build_scalar_ref_case = |written: bool| -> Option<LoweredItem> {
            let mut interns = Interns::new();
            let t_unit = TypeId(0);
            let t_i32 = TypeId(1);
            let t_slice_i32 = TypeId(2);
            let t_mut_slice = TypeId(3);
            let t_cap = TypeId(4);
            let t_ord = TypeId(5);
            interns.intern_type(TypeDescriptor {
                id: t_unit,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: JsFacts::plain(t_unit),
            });
            interns.intern_type(TypeDescriptor {
                id: t_i32,
                name: None,
                kind: TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    shape: JsShape::Int(IntFacts {
                        signed: true,
                        width: IntWidth::W32,
                    }),
                    ..JsFacts::plain(t_i32)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: t_slice_i32,
                name: None,
                kind: TypeKind::Slice(t_i32),
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(t_slice_i32),
            });
            interns.intern_type(TypeDescriptor {
                id: t_mut_slice,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_slice_i32,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(t_mut_slice),
            });
            interns.intern_type(TypeDescriptor {
                id: t_cap,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    shape: JsShape::Int(IntFacts {
                        signed: false,
                        width: IntWidth::W32,
                    }),
                    ..JsFacts::plain(t_cap)
                },
            });
            let less_n = interns.intern_str("Less");
            let eq_n = interns.intern_str("Equal");
            let gt_n = interns.intern_str("Greater");
            let ord_n = interns.intern_str("Ordering");
            let mk_v = |name, discr| VariantDescriptor {
                name,
                logical_discr: discr,
                fields: IndexVec::new(),
            };
            interns.intern_type(TypeDescriptor {
                id: t_ord,
                name: Some(ord_n),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 900,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            mk_v(less_n, -1),
                            mk_v(eq_n, 0),
                            mk_v(gt_n, 1),
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
                js: JsFacts {
                    shape: JsShape::Enum(WireEnumRepr::Number {
                        width: IntWidth::W8,
                        signed: true,
                    }),
                    ..JsFacts::plain(t_ord)
                },
            });

            let cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 8800,
                },
                instantiation: 0,
            };
            let sort_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 8801,
                },
                instantiation: 0,
            };
            let cmp_sym = interns.intern_str("cmp_direct_val");
            let sort_sig = Signature {
                arguments: vec![t_mut_slice, t_cap],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(sort_item, sort_sig.clone());
            let entry = FuncBuilder::ENTRY;
            let _slice_p = b.param(t_mut_slice, OriginId(0));
            let cap_p = b.param(t_cap, OriginId(0));
            let dummy_a = b.op(
                entry,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_i32,
                OriginId(0),
            );
            let dummy_b = b.op(
                entry,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_i32,
                OriginId(0),
            );
            let _c = b.op(
                entry,
                OpKind::Call {
                    callee: crate::jir::repr::RCallee::Direct {
                        item: cmp_item,
                        link_name: cmp_sym,
                    },
                    args: vec![cap_p, dummy_a, dummy_b],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                },
                t_ord,
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();

            let mut abi_plan = AbiPlan::default();
            let cmp_flat = FlatSig::from_parts(
                vec![
                    None,
                    Some(FlatParam::scalar_ref(t_i32, written, written)),
                    Some(FlatParam::scalar_ref(t_i32, written, written)),
                ],
                FlatReturnMode::Canonical,
            );
            abi_plan.insert_test_target(
                cmp_item,
                JsName::new("cmp_direct_val".to_owned()),
                cmp_flat,
            );

            let items: ItemIndex = BTreeMap::new();
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let plans = WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                heap: &clean_heap,
                ..WholeProgramPlans::default()
            };
            let name = JsName::new("sort_direct_scalar_ref".to_owned());
            let summary = ItemSummary::synthetic_available(name.clone(), Some(sort_item))
                .with_abi(Some(sort_sig.abi));
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: sort_item,
                signature: sort_sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            });
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                origin_object: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts_speed,
                plans: &plans,
                call_retargets: &call_retargets,
                str_repr: crate::lower::StrWireRepr::Bytes,
                ascii: None,
            };
            let phase = LoweringPhase::Final {
                abi: Some(ActiveAbi::new(&abi_plan)),
                bigints: None,
            };
            try_lower_slice_sort(&input, &func, phase, None).expect("lower ok")
        };

        let ok_item = build_scalar_ref_case(false).expect("Shared ScalarRef cmp must lower");
        let ok_js = jsast::stmt_to_string(&ok_item.decl);
        assert!(
            ok_js.contains("_sb.sort(_sf1)")
                && ok_js.contains("return cmp_direct_val(_is_less, _sx, _sy);")
                && !ok_js.contains("_sba")
                && !ok_js.contains("_sra"),
            "Shared ScalarRef direct comparator must emit zero scratch arrays/slots:\n{ok_js}"
        );
        assert!(
            build_scalar_ref_case(true).is_none(),
            "MutWritten ScalarRef comparator must fail closed"
        );

        // 3. Positive & Negative: Direct (`!is_indirect`) `rcfree` `Rc<Row>` slice where
        //    `cmp_item` was flattened to `DirectRef { mutable: false }` passes `(c, d)` directly
        //    with ZERO `_sba`/`_sbb`/`_sra`/`_srb` scratch slots; `DirectRef { mutable: true }`
        //    fails closed.
        let build_direct_rc_case = |mutable: bool| -> Option<LoweredItem> {
            let mut interns = Interns::new();
            let t_unit = TypeId(0);
            let t_row = TypeId(1);
            let t_rc_row = TypeId(2);
            let t_slice_rc = TypeId(3);
            let t_mut_slice = TypeId(4);
            let t_cap = TypeId(5);
            let t_ord = TypeId(6);
            let s_row = interns.intern_str("Row");
            let s_rc = interns.intern_str("Rc");
            interns.intern_type(TypeDescriptor {
                id: t_unit,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: JsFacts::plain(t_unit),
            });
            interns.intern_type(TypeDescriptor {
                id: t_row,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 901,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_row,
                        fields: IndexVec::new(),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(t_row)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: t_rc_row,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 902,
                    },
                    args: vec![t_row],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_rc,
                        fields: IndexVec::new(),
                        meta: mires_object::jir::types::StructMeta {
                            candidate: mires_object::jir::types::StructCandidate::Rc(
                                mires_object::jir::types::HeapAllocator::Global,
                            ),
                            ..mires_object::jir::types::StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    is_indirect: false,
                    ..JsFacts::plain(t_rc_row)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: t_slice_rc,
                name: None,
                kind: TypeKind::Slice(t_rc_row),
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(t_slice_rc),
            });
            interns.intern_type(TypeDescriptor {
                id: t_mut_slice,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_slice_rc,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(t_mut_slice),
            });
            interns.intern_type(TypeDescriptor {
                id: t_cap,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    shape: JsShape::Int(IntFacts {
                        signed: false,
                        width: IntWidth::W32,
                    }),
                    ..JsFacts::plain(t_cap)
                },
            });
            let less_n = interns.intern_str("Less");
            let eq_n = interns.intern_str("Equal");
            let gt_n = interns.intern_str("Greater");
            let ord_n = interns.intern_str("Ordering");
            let mk_v = |name, discr| VariantDescriptor {
                name,
                logical_discr: discr,
                fields: IndexVec::new(),
            };
            interns.intern_type(TypeDescriptor {
                id: t_ord,
                name: Some(ord_n),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 903,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            mk_v(less_n, -1),
                            mk_v(eq_n, 0),
                            mk_v(gt_n, 1),
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
                js: JsFacts {
                    shape: JsShape::Enum(WireEnumRepr::Number {
                        width: IntWidth::W8,
                        signed: true,
                    }),
                    ..JsFacts::plain(t_ord)
                },
            });

            let cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 8810,
                },
                instantiation: 0,
            };
            let sort_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 8811,
                },
                instantiation: 0,
            };
            let cmp_sym = interns.intern_str("cmp_direct_rc");
            let sort_sig = Signature {
                arguments: vec![t_mut_slice, t_cap],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(sort_item, sort_sig.clone());
            let entry = FuncBuilder::ENTRY;
            let _slice_p = b.param(t_mut_slice, OriginId(0));
            let cap_p = b.param(t_cap, OriginId(0));
            let dummy_a = b.op(
                entry,
                OpKind::Aggregate {
                    ty: t_rc_row,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                t_rc_row,
                OriginId(0),
            );
            let dummy_b = b.op(
                entry,
                OpKind::Aggregate {
                    ty: t_rc_row,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                t_rc_row,
                OriginId(0),
            );
            let _c = b.op(
                entry,
                OpKind::Call {
                    callee: crate::jir::repr::RCallee::Direct {
                        item: cmp_item,
                        link_name: cmp_sym,
                    },
                    args: vec![cap_p, dummy_a, dummy_b],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                },
                t_ord,
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();

            let mut abi_plan = AbiPlan::default();
            let cmp_flat = FlatSig::from_parts(
                vec![
                    None,
                    Some(FlatParam::direct_ref(t_rc_row, mutable)),
                    Some(FlatParam::direct_ref(t_rc_row, mutable)),
                ],
                FlatReturnMode::Canonical,
            );
            abi_plan.insert_test_target(
                cmp_item,
                JsName::new("cmp_direct_rc".to_owned()),
                cmp_flat,
            );

            let items: ItemIndex = BTreeMap::new();
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let plans = WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                heap: &clean_heap,
                ..WholeProgramPlans::default()
            };
            let name = JsName::new("sort_direct_rc_ref".to_owned());
            let summary = ItemSummary::synthetic_available(name.clone(), Some(sort_item))
                .with_abi(Some(sort_sig.abi));
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: sort_item,
                signature: sort_sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            });
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                origin_object: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts_speed,
                plans: &plans,
                call_retargets: &call_retargets,
                str_repr: crate::lower::StrWireRepr::Bytes,
                ascii: None,
            };
            let phase = LoweringPhase::Final {
                abi: Some(ActiveAbi::new(&abi_plan)),
                bigints: None,
            };
            try_lower_slice_sort(&input, &func, phase, None).expect("lower ok")
        };

        let ok_rc = build_direct_rc_case(false).expect("Shared DirectRef rcfree cmp must lower");
        let ok_rc_js = jsast::stmt_to_string(&ok_rc.decl);
        assert!(
            ok_rc_js.contains("_sb.sort(_sf1)")
                && ok_rc_js.contains("return cmp_direct_rc(_is_less, _sx, _sy);")
                && !ok_rc_js.contains("_sba")
                && !ok_rc_js.contains("_sra"),
            "Shared DirectRef rcfree comparator must emit zero scratch arrays/slots:\n{ok_rc_js}"
        );
        assert!(
            build_direct_rc_case(true).is_none(),
            "SOUNDNESS: mutable DirectRef comparator must fail closed"
        );
    }

    #[test]
    fn non_boxed_indirect_sort_elides_sync_boxes_and_direct_scratch_uses_single_array() {
        use crate::analysis::heap::addr_free::AddrFreeRefParams;
        use crate::analysis::heap::HeapPlan;
        use mires_object::opts::{EcmaTarget, Profile};

        let opts_speed = Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed))
            .with_ecma_target(EcmaTarget::Es2020);
        let opts_es2018 = Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed))
            .with_ecma_target(EcmaTarget::Es2018);
        let clean_heap = HeapPlan::default().with_no_boxes();

        // 1. Non-boxed indirect slice (even on Tier-2 Es2018 or Tier-1+Tier-2 Speed) must NEVER
        //    emit `__rt.sync_boxes`.
        let ind_speed = jsast::stmt_to_string(
            &build_3way_sort_case(
                "sort_ind_clean_speed",
                "cmp_3way",
                true,
                false,
                1,
                OrdTestRepr::NumberSigned,
                opts_speed.clone(),
                false,
                &clean_heap,
            )
            .expect("ok")
            .expect("lowered")
            .decl,
        );
        assert!(
            ind_speed.contains("_sb.sort(") && !ind_speed.contains("__rt.sync_boxes("),
            "non-boxed indirect 3-way sort must use Tier-1 .sort() and emit ZERO sync_boxes:\n{ind_speed}"
        );
        let ind_es2018 = jsast::stmt_to_string(
            &build_3way_sort_case(
                "sort_ind_clean_es2018",
                "cmp_3way",
                true,
                false,
                1,
                OrdTestRepr::NumberSigned,
                opts_es2018,
                false,
                &clean_heap,
            )
            .expect("ok")
            .expect("lowered")
            .decl,
        );
        assert!(
            !ind_es2018.contains(".sort(") && !ind_es2018.contains("__rt.sync_boxes("),
            "non-boxed indirect Tier-2 sort must omit __rt.sync_boxes:\n{ind_es2018}"
        );

        // 2. Direct canonical Tier-1 sort uses ONE 2-element scratch array `_sba` (no `_sbb`).
        let mut dir_af = AddrFreeRefParams::default();
        dir_af.no_addr_no_ret.insert(
            JsName::new("cmp_dir_single_arr".to_owned()),
            (1u64 << 1) | (1u64 << 2),
        );
        let dir_af_heap = HeapPlan::default()
            .with_no_boxes()
            .with_addr_free_ref_params(dir_af.into());
        let dir_js = jsast::stmt_to_string(
            &build_3way_sort_case(
                "sort_dir_single_arr",
                "cmp_dir_single_arr",
                false,
                false,
                1,
                OrdTestRepr::NumberSigned,
                opts_speed,
                false,
                &dir_af_heap,
            )
            .expect("ok")
            .expect("lowered")
            .decl,
        );
        assert!(
            dir_js.contains("_sba") && !dir_js.contains("_sbb"),
            "direct canonical Tier-1 sort must share one 2-element _sba scratch array:\n{dir_js}"
        );

        // 3. `elem_may_be_js_undefined` allows Rust-owned String/Vec/NullNiche Option<i32> while
        //    failing closed on PinnedBoundary::Host and NullNiche Option<Host>.
        let mut interns = Interns::new();
        let s_str = interns.intern_str("String");
        let s_host = interns.intern_str("Host");
        let s_opt = interns.intern_str("Option");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let t_i32 = TypeId(1);
        let t_str = TypeId(2);
        let t_host = TypeId(3);
        let t_opt_i32 = TypeId(4);
        let t_opt_host = TypeId(5);
        interns.intern_type(TypeDescriptor {
            id: t_i32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_i32),
        });
        interns.intern_type(TypeDescriptor {
            id: t_str,
            name: Some(s_str),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_str,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: mires_object::jir::types::StructBoundaryKind::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_str)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_host,
            name: Some(s_host),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_host,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_host),
        });
        let mk_nn_opt = |id: TypeId, hash: u64, payload: TypeId| TypeDescriptor {
            id,
            name: Some(s_opt),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: vec![payload],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        mires_object::jir::types::VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        mires_object::jir::types::VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: payload,
                                offset: 4,
                            }]),
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::Direct(
                        mires_object::jir::types::IntWidth::W8,
                    ),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta {
                        boundary_kind: mires_object::jir::types::EnumBoundaryKind::Option,
                        ..mires_object::jir::types::EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
                    fieldless: false,
                }),
                ..JsFacts::plain(id)
            },
        };
        interns.intern_type(mk_nn_opt(t_opt_i32, 3, t_i32));
        interns.intern_type(mk_nn_opt(t_opt_host, 4, t_host));
        let mut tbl = interns.types;
        tbl.set_specialized_enum_repr(
            t_opt_i32,
            mires_object::jir::types::SpecializedEnumRepr::NullNiche {
                none_variant: mires_object::jir::types::VariantIdx(0),
                some_variant: mires_object::jir::types::VariantIdx(1),
            },
        );
        tbl.set_specialized_enum_repr(
            t_opt_host,
            mires_object::jir::types::SpecializedEnumRepr::NullNiche {
                none_variant: mires_object::jir::types::VariantIdx(0),
                some_variant: mires_object::jir::types::VariantIdx(1),
            },
        );
        assert!(!elem_may_be_js_undefined(
            &tbl,
            t_str,
            tbl.get(t_str).unwrap()
        ));
        assert!(!elem_may_be_js_undefined(
            &tbl,
            t_opt_i32,
            tbl.get(t_opt_i32).unwrap()
        ));
        assert!(elem_may_be_js_undefined(
            &tbl,
            t_host,
            tbl.get(t_host).unwrap()
        ));
        assert!(elem_may_be_js_undefined(
            &tbl,
            t_opt_host,
            tbl.get(t_opt_host).unwrap()
        ));
    }

    #[test]
    fn small_int_typed_array_uses_inline_insertion_sort_and_matches_node_sort() {
        let emit_sort = |fn_name: &str, ctor: &'static str| -> String {
            let stmts = build_int_typed_array_sort_body(
                ctor,
                "__fallback_cmp".to_owned(),
                &["_is_less".to_owned()],
                &[],
                SliceSortElemArgMode::Canonical,
            );
            let decl =
                jsast::function(fn_name, vec!["_v".to_owned(), "_is_less".to_owned()], stmts);
            jsast::stmt_to_string(&decl)
        };

        let js_u32 = emit_sort("sort_u32", "Uint32Array");
        let js_i32 = emit_sort("sort_i32", "Int32Array");
        let js_i8 = emit_sort("sort_i8", "Int8Array");
        for (label, js, ctor) in [
            ("u32", &js_u32, "Uint32Array"),
            ("i32", &js_i32, "Int32Array"),
            ("i8", &js_i8, "Int8Array"),
        ] {
            assert!(
                js.contains(&format!("constructor === {ctor}"))
                    && js.contains("<= 32")
                    && js.contains("<= 512")
                    && js.contains(".subarray(_v.$o, _v.$o + _l).sort()"),
                "{label} sort must emit <= 32 insertion sort + <= 512 inline qsort + > 512 .subarray().sort():\n{js}"
            );
        }

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             const __rt = {{ slice_sort_val() {{ throw new Error('unexpected fallback'); }} }};\n\
             let subarrayCalls = 0;\n\
             const origSubarray = Object.getPrototypeOf(Uint32Array.prototype).subarray;\n\
             Object.getPrototypeOf(Uint32Array.prototype).subarray = function(s, e) {{\n\
               subarrayCalls++;\n\
               return origSubarray.call(this, s, e);\n\
             }};\n\
             {js_u32}\n{js_i32}\n{js_i8}\n\
             function check(fn, Ctor, vals, off, tail) {{\n\
               const prefix = Array.from({{ length: off }}, (_, i) => (i + 77) & 0x7f);\n\
               const suffix = Array.from({{ length: tail }}, (_, i) => (i + 55) & 0x7f);\n\
               const buf = new Ctor([...prefix, ...vals, ...suffix]);\n\
               const expected = Array.from(new Ctor(vals)).sort((a, b) => a - b);\n\
               const before = subarrayCalls;\n\
               fn({{ $b: buf, $o: off, $l: vals.length }}, null);\n\
               const calls = subarrayCalls - before;\n\
               if (vals.length <= 512) assert.strictEqual(calls, 0, 'len=' + vals.length + ' must NOT call subarray');\n\
               else assert.strictEqual(calls, 1, 'len=' + vals.length + ' must call subarray once');\n\
               assert.deepStrictEqual(Array.from(buf.slice(0, off)), Array.from(new Ctor(prefix)));\n\
               assert.deepStrictEqual(Array.from(buf.slice(off, off + vals.length)), expected);\n\
               assert.deepStrictEqual(Array.from(buf.slice(off + vals.length)), Array.from(new Ctor(suffix)));\n\
             }}\n\
             for (const len of [0, 1, 2, 3, 7, 16, 24, 25, 31, 32, 33, 64, 100, 256, 512, 513]) {{\n\
               const sorted = Array.from({{ length: len }}, (_, i) => i * 3);\n\
               const rev = Array.from({{ length: len }}, (_, i) => (len - i) * 3);\n\
               const dup = Array.from({{ length: len }}, (_, i) => (i * 17) % 5);\n\
               const eq = Array.from({{ length: len }}, () => 42);\n\
               const pipe = Array.from({{ length: len }}, (_, i) => i < (len >> 1) ? i : len - i);\n\
               let seed = 0x12345678 + len;\n\
               const rand = Array.from({{ length: len }}, () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0)));\n\
               check(sort_u32, Uint32Array, sorted, 3, 2);\n\
               check(sort_u32, Uint32Array, rev, 3, 2);\n\
               check(sort_u32, Uint32Array, dup, 0, 0);\n\
               check(sort_u32, Uint32Array, eq, 2, 1);\n\
               check(sort_u32, Uint32Array, pipe, 1, 3);\n\
               check(sort_u32, Uint32Array, rand, 4, 2);\n\
             }}\n\
             const bigU32 = Array.from({{ length: 100 }}, (_, i) => (i & 1) ? (0x80000000 + ((i * 7919) & 0x7fffffff)) >>> 0 : (i * 997) >>> 0);\n\
             bigU32[0] = 0xffffffff; bigU32[1] = 0; bigU32[2] = 0x80000000; bigU32[3] = 0x7fffffff;\n\
             check(sort_u32, Uint32Array, bigU32, 2, 2);\n\
             const negI32 = Array.from({{ length: 100 }}, (_, i) => (i & 1) ? -(i * 1234567) | 0 : (i * 987654) | 0);\n\
             negI32[0] = 2147483647; negI32[1] = -2147483648; negI32[2] = 0; negI32[3] = -1;\n\
             check(sort_i32, Int32Array, negI32, 3, 1);\n\
             check(sort_u32, Uint32Array, [0xffffffff, 0, 0x80000000, 1, 0x7fffffff, 0xffffffff, 0], 2, 2);\n\
             check(sort_i32, Int32Array, [2147483647, -2147483648, 0, -1, 1, -100, 100, -2147483648], 3, 1);\n\
             check(sort_i8, Int8Array, [127, -128, 0, -1, 1, -128, 127, 42, -42], 1, 3);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run small_int_typed_array insertion sort test");
        assert!(
            out.status.success(),
            "Node execution failed:\nstdout: {}\nstderr: {}\nscript:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
            script
        );
    }

    #[test]
    fn elem_contains_unsafe_cell_stops_at_global_rc_arc_box_and_fails_closed() {
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::semantic::DefinitionId;
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntWidth, JsFacts, LayoutFacts,
            NominalAbi, PinnedBoundary, StructCandidate, StructMeta, TypeDescriptor, TypeId,
            TypeKind,
        };

        let mut interns = Interns::new();
        let u32_ty = TypeId(1);
        let uc_ty = TypeId(2);
        let rc_uc_ty = TypeId(3);
        let arc_uc_ty = TypeId(4);
        let box_uc_ty = TypeId(5);
        let custom_box_uc_ty = TypeId(6);
        let outer_uc_rc_ty = TypeId(7);
        let tuple_rc_ty = TypeId(8);
        let struct_uc_ty = TypeId(9);

        let s_uc = interns.intern_str("UnsafeCell");
        let s_rc = interns.intern_str("Rc");
        let s_arc = interns.intern_str("Arc");
        let s_box = interns.intern_str("Box");
        let s_wrap = interns.intern_str("Wrap");
        let s_val = interns.intern_str("value");
        let s_ptr = interns.intern_str("ptr");

        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(u32_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: uc_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: vec![u32_ty],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_uc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_freeze: false,
                ..JsFacts::plain(uc_ty)
            },
        });
        for (id, name, cand) in [
            (rc_uc_ty, s_rc, StructCandidate::Rc(HeapAllocator::Global)),
            (
                arc_uc_ty,
                s_arc,
                StructCandidate::Arc(HeapAllocator::Global),
            ),
            (
                box_uc_ty,
                s_box,
                StructCandidate::Box(HeapAllocator::Global),
            ),
            (
                custom_box_uc_ty,
                s_box,
                StructCandidate::Box(HeapAllocator::Custom),
            ),
        ] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: id.0 as u64,
                    },
                    args: vec![uc_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: uc_ty,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: cand,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(id),
            });
        }
        interns.intern_type(TypeDescriptor {
            id: outer_uc_rc_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: vec![rc_uc_ty],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_uc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: rc_uc_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_freeze: false,
                ..JsFacts::plain(outer_uc_rc_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: tuple_rc_ty,
            name: None,
            kind: TypeKind::Tuple(vec![u32_ty, rc_uc_ty]),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(tuple_rc_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: struct_uc_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 20,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_wrap,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: uc_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_freeze: false,
                ..JsFacts::plain(struct_uc_ty)
            },
        });

        // Positive: global Rc/Arc/Box stop ByValue walk at the heap indirection boundary.
        assert!(!elem_contains_unsafe_cell(
            &interns.types,
            &interns,
            rc_uc_ty
        ));
        assert!(!elem_contains_unsafe_cell(
            &interns.types,
            &interns,
            arc_uc_ty
        ));
        assert!(!elem_contains_unsafe_cell(
            &interns.types,
            &interns,
            box_uc_ty
        ));
        assert!(!elem_contains_unsafe_cell(
            &interns.types,
            &interns,
            tuple_rc_ty
        ));

        // Fail closed: direct UnsafeCell, struct containing UnsafeCell, UnsafeCell<Rc<T>>, and
        // custom-allocator Box<UnsafeCell<T>, A> all return true.
        assert!(elem_contains_unsafe_cell(&interns.types, &interns, uc_ty));
        assert!(elem_contains_unsafe_cell(
            &interns.types,
            &interns,
            struct_uc_ty
        ));
        assert!(elem_contains_unsafe_cell(
            &interns.types,
            &interns,
            outer_uc_rc_ty
        ));
        assert!(elem_contains_unsafe_cell(
            &interns.types,
            &interns,
            custom_box_uc_ty
        ));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies Tier1UndefPolicy across HostHandle/DomElement/JsValue/Option<DomElement> and executes guarded sort in Node"
    )]
    fn host_handle_tier1_undef_policy_and_node_runtime_guard() {
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::semantic::DefinitionId;
        use mires_object::jir::types::{
            AdtKind, BoundaryKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor,
            FieldIdx, FieldKey, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
            PinnedBoundary, StructBoundaryKind, StructMeta, TransparentField, TypeDescriptor,
            TypeId, TypeKind, VariantDescriptor, VariantIdx, WireEnumRepr,
        };

        let mut interns = Interns::new();
        let s_u32 = interns.intern_str("u32");
        let s_hh = interns.intern_str("HostHandle");
        let s_jsv = interns.intern_str("JsValue");
        let s_dom = interns.intern_str("DomElement");
        let s_opt = interns.intern_str("Option");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_inner = interns.intern_str("0");

        let t_u32 = TypeId(1);
        let t_host_handle = TypeId(2);
        let t_dom_el = TypeId(3);
        let t_js_value = TypeId(4);
        let t_opt_dom = TypeId(5);

        interns.intern_type(TypeDescriptor {
            id: t_u32,
            name: Some(s_u32),
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_u32),
        });
        interns.intern_type(TypeDescriptor {
            id: t_host_handle,
            name: Some(s_hh),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_hh,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostAny,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_host_handle),
        });
        interns.intern_type(TypeDescriptor {
            id: t_dom_el,
            name: Some(s_dom),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_dom,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: t_host_handle,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::Opaque,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_host_handle,
                }),
                ..JsFacts::plain(t_dom_el)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_js_value,
            name: Some(s_jsv),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_jsv,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: t_host_handle,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostAny,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_host_handle,
                }),
                ..JsFacts::plain(t_js_value)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_opt_dom,
            name: Some(s_opt),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 4,
                },
                args: vec![t_dom_el],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_inner),
                                ty: t_dom_el,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(t_opt_dom)
            },
        });
        let mut tbl = interns.types.clone();
        tbl.set_specialized_enum_repr(
            t_opt_dom,
            mires_object::jir::types::SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        assert_eq!(
            tbl.get(t_dom_el).unwrap().boundary_kind(),
            BoundaryKind::Opaque
        );
        assert_eq!(
            elem_tier1_undef_policy(&tbl, &interns, t_u32, tbl.get(t_u32).unwrap()),
            Tier1UndefPolicy::ProvablyDefined
        );
        assert_eq!(
            elem_tier1_undef_policy(
                &tbl,
                &interns,
                t_host_handle,
                tbl.get(t_host_handle).unwrap()
            ),
            Tier1UndefPolicy::RuntimeUndefGuard
        );
        assert_eq!(
            elem_tier1_undef_policy(&tbl, &interns, t_dom_el, tbl.get(t_dom_el).unwrap()),
            Tier1UndefPolicy::RuntimeUndefGuard
        );
        // Fail closed on JsValue and Option<DomElement> (which legally hold undefined/nullish).
        assert_eq!(
            elem_tier1_undef_policy(&tbl, &interns, t_js_value, tbl.get(t_js_value).unwrap()),
            Tier1UndefPolicy::Forbidden
        );
        assert_eq!(
            elem_tier1_undef_policy(&tbl, &interns, t_opt_dom, tbl.get(t_opt_dom).unwrap()),
            Tier1UndefPolicy::Forbidden
        );

        let ord = OrderingCmpRepr {
            less: -1.0,
            equal: 0.0,
        };
        let stmts = build_monomorphized_direct_value_slice_sort_with(
            "cmp3",
            &[],
            &[],
            SliceSortCmpKind::Ordering(ord),
            Some(Tier1Native3Way {
                ord,
                guard_undef: true,
                allow_typed_array: false,
            }),
        );
        let decl = jsast::function("sort_handles", vec!["_v".to_owned()], stmts);
        let js = jsast::stmt_to_string(&decl);
        assert!(
            js.contains("=== undefined") || js.contains("=== void 0"),
            "guarded Tier-1 sort must scan for undefined:\n{js}"
        );
        assert!(
            js.contains(".sort(cmp3)"),
            "guarded Tier-1 sort must call native .sort(cmp3):\n{js}"
        );

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             let nativeSortCalls = 0;\n\
             const origSort = Array.prototype.sort;\n\
             Array.prototype.sort = function(fn) {{\n\
               nativeSortCalls++;\n\
               return origSort.call(this, fn);\n\
             }};\n\
             let cmpCalls = 0;\n\
             function keyOf(x) {{ return x === undefined ? -1 : x.k; }}\n\
             function cmp3(a, b) {{\n\
               cmpCalls++;\n\
               const ka = keyOf(a), kb = keyOf(b);\n\
               return ka < kb ? -1 : ka > kb ? 1 : 0;\n\
             }}\n\
             {js}\n\
             // 1. Empty & 1-element slices exit with 0 comparisons and 0 native sort calls.\n\
             cmpCalls = 0; nativeSortCalls = 0;\n\
             sort_handles({{ $b: [], $o: 0, $l: 0 }});\n\
             sort_handles({{ $b: [{{ k: 5 }}], $o: 0, $l: 1 }});\n\
             assert.strictEqual(cmpCalls, 0);\n\
             assert.strictEqual(nativeSortCalls, 0);\n\
             // 2a. Small slices (len <= 24) run in-place insertion sort with 0 native .sort() calls & preserve stability.\n\
             const smallItems = [\n\
               {{ k: 3, id: 'a' }}, {{ k: 1, id: 'b' }}, {{ k: 2, id: 'c' }},\n\
               {{ k: 1, id: 'd' }}, {{ k: 3, id: 'e' }}, {{ k: 0, id: 'f' }},\n\
             ];\n\
             nativeSortCalls = 0;\n\
             sort_handles({{ $b: smallItems, $o: 0, $l: smallItems.length }});\n\
             assert.strictEqual(nativeSortCalls, 0, 'small <=24 slice must run in-place insertion sort');\n\
             assert.deepStrictEqual(smallItems.map(x => x.id), ['f', 'b', 'd', 'c', 'a', 'e']);\n\
             // 2b. Clean HostHandle full array (> 24) uses Tier-1 Array.prototype.sort & preserves stability.\n\
             const items = Array.from({{ length: 30 }}, (_, i) => ({{ k: (30 - i) % 5, id: i }}));\n\
             const snapItems = items.slice();\n\
             nativeSortCalls = 0;\n\
             sort_handles({{ $b: items, $o: 0, $l: items.length }});\n\
             assert.strictEqual(nativeSortCalls, 1, 'clean HostHandle >24 array must use Tier-1 .sort');\n\
             assert.deepStrictEqual(items, snapItems.sort(cmp3));\n\
             // 3. Hostile undefined in >24 full array falls back to Tier-2 (does NOT mis-sort undefined to end!).\n\
             const hostile = Array.from({{ length: 28 }}, (_, i) => i === 13 ? undefined : ({{ k: 28 - i, id: i }}));\n\
             nativeSortCalls = 0;\n\
             sort_handles({{ $b: hostile, $o: 0, $l: hostile.length }});\n\
             assert.strictEqual(nativeSortCalls, 0, 'hostile undefined must skip Tier-1 .sort');\n\
             assert.strictEqual(hostile[0], undefined, 'undefined (key -1) must sort FIRST, not last');\n\
             // 4. Clean > 24 sub-slice uses Tier-1 .slice().sort(); hostile undefined > 24 sub-slice falls back to Tier-2.\n\
             const subClean = Array.from({{ length: 34 }}, (_, i) => ({{ k: (34 - i) % 7, id: i }}));\n\
             const snapClean = subClean.slice();\n\
             nativeSortCalls = 0;\n\
             sort_handles({{ $b: subClean, $o: 2, $l: 28 }});\n\
             assert.strictEqual(nativeSortCalls, 1, 'clean >24 sub-slice must use Tier-1 .sort');\n\
             assert.strictEqual(subClean[0], snapClean[0]);\n\
             assert.strictEqual(subClean[1], snapClean[1]);\n\
             assert.strictEqual(subClean[30], snapClean[30]);\n\
             assert.strictEqual(subClean[33], snapClean[33]);\n\
             const expectedSub = snapClean.slice(2, 30).sort(cmp3);\n\
             assert.deepStrictEqual(subClean.slice(2, 30), expectedSub);\n\
             const subHostile = Array.from({{ length: 34 }}, (_, i) => i === 12 ? undefined : ({{ k: 34 - i, id: i }}));\n\
             nativeSortCalls = 0;\n\
             sort_handles({{ $b: subHostile, $o: 2, $l: 28 }});\n\
             assert.strictEqual(nativeSortCalls, 0, 'hostile undefined sub-slice must skip Tier-1 .sort');\n\
             assert.strictEqual(subHostile[2], undefined, 'undefined in sub-slice must sort to offset 2');\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run host_handle_tier1_undef_policy test");
        assert!(
            out.status.success(),
            "Node execution failed:\nstdout: {}\nstderr: {}\nscript:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
            script
        );
    }

    #[test]
    fn wave7a_slice_sort_small_inplace_sorted_precheck_and_zst_capture_node() {
        let ord = OrderingCmpRepr {
            less: -1.0,
            equal: 0.0,
        };
        let stmts = build_monomorphized_indirect_slice_sort_with(
            "cmp3",
            &[],
            &[],
            SliceSortCmpKind::Ordering(ord),
            Some(Tier1Native3Way {
                ord,
                guard_undef: false,
                allow_typed_array: false,
            }),
            false,
        );
        let js_sort =
            jsast::stmt_to_string(&jsast::function("sort_items", vec!["_v".to_owned()], stmts));

        // ZST capture elision: comparator closure passes `void 0` instead of capturing `_is_less`.
        let stmts_zst = build_monomorphized_indirect_slice_sort_with(
            "cmp3_cap",
            &["_is_less".to_owned()],
            &[true],
            SliceSortCmpKind::Ordering(ord),
            Some(Tier1Native3Way {
                ord,
                guard_undef: false,
                allow_typed_array: false,
            }),
            false,
        );
        let js_zst = jsast::stmt_to_string(&jsast::function(
            "sort_zst_cap",
            vec!["_v".to_owned(), "_is_less".to_owned()],
            stmts_zst,
        ));
        assert!(
            js_zst.contains("cmp3_cap(undefined,") && !js_zst.contains("cmp3_cap(_is_less,"),
            "ZST closure capture must pass undefined instead of capturing _is_less:\n{js_zst}"
        );

        let stmts_non_zst = build_monomorphized_indirect_slice_sort_with(
            "cmp3_cap",
            &["_is_less".to_owned()],
            &[false],
            SliceSortCmpKind::Ordering(ord),
            Some(Tier1Native3Way {
                ord,
                guard_undef: false,
                allow_typed_array: false,
            }),
            false,
        );
        let js_non_zst = jsast::stmt_to_string(&jsast::function(
            "sort_non_zst_cap",
            vec!["_v".to_owned(), "_is_less".to_owned()],
            stmts_non_zst,
        ));
        assert!(
            js_non_zst.contains("cmp3_cap(_is_less,"),
            "non-ZST closure capture must forward _is_less:\n{js_non_zst}"
        );

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             let nativeSortCalls = 0;\n\
             let sliceCalls = 0;\n\
             const origSort = Array.prototype.sort;\n\
             const origSlice = Array.prototype.slice;\n\
             Array.prototype.sort = function(fn) {{\n\
               nativeSortCalls++;\n\
               return origSort.call(this, fn);\n\
             }};\n\
             Array.prototype.slice = function(...a) {{\n\
               sliceCalls++;\n\
               return origSlice.apply(this, a);\n\
             }};\n\
             function cmp3(a, b) {{ return a.k < b.k ? -1 : a.k > b.k ? 1 : 0; }}\n\
             function cmp3_cap(_c, a, b) {{ return cmp3(a, b); }}\n\
             {js_sort}\n{js_zst}\n\
             // 1. Over-capacity Vec with len=24 sorts in-place with ZERO .sort() and ZERO .slice().\n\
             const buf24 = Array.from({{ length: 48 }}, (_, i) => ({{ k: i < 24 ? (24 - i) % 6 : 999 - i, id: i }}));\n\
             const tail24 = origSlice.call(buf24, 24);\n\
             nativeSortCalls = 0; sliceCalls = 0;\n\
             sort_items({{ $b: buf24, $o: 0, $l: 24 }});\n\
             assert.strictEqual(nativeSortCalls, 0, 'len=24 over-capacity Vec must sort in-place');\n\
             assert.strictEqual(sliceCalls, 0, 'len=24 over-capacity Vec must not call .slice()');\n\
             for (let i = 1; i < 24; i++) {{\n\
               assert(buf24[i - 1].k < buf24[i].k || (buf24[i - 1].k === buf24[i].k && buf24[i - 1].id < buf24[i].id));\n\
             }}\n\
             assert.deepStrictEqual(origSlice.call(buf24, 24), tail24, 'elements past len must stay untouched');\n\
             // 2. Non-zero sub-slice with len=16 sorts in-place with ZERO .sort() / .slice().\n\
             const sub16 = Array.from({{ length: 30 }}, (_, i) => ({{ k: (30 - i) % 5, id: i }}));\n\
             const head16 = origSlice.call(sub16, 0, 5);\n\
             const back16 = origSlice.call(sub16, 21);\n\
             nativeSortCalls = 0; sliceCalls = 0;\n\
             sort_items({{ $b: sub16, $o: 5, $l: 16 }});\n\
             assert.strictEqual(nativeSortCalls, 0);\n\
             assert.strictEqual(sliceCalls, 0);\n\
             assert.deepStrictEqual(origSlice.call(sub16, 0, 5), head16);\n\
             assert.deepStrictEqual(origSlice.call(sub16, 21), back16);\n\
             for (let i = 6; i < 21; i++) {{\n\
               assert(sub16[i - 1].k < sub16[i].k || (sub16[i - 1].k === sub16[i].k && sub16[i - 1].id < sub16[i].id));\n\
             }}\n\
             // 3. Over-capacity Vec with len=40 ALREADY SORTED exits with ZERO .sort() and ZERO .slice()!\n\
             const sorted40 = Array.from({{ length: 64 }}, (_, i) => ({{ k: i < 40 ? (i >> 1) : 1000 - i, id: i }}));\n\
             const tail40s = origSlice.call(sorted40, 40);\n\
             nativeSortCalls = 0; sliceCalls = 0;\n\
             sort_items({{ $b: sorted40, $o: 0, $l: 40 }});\n\
             assert.strictEqual(nativeSortCalls, 0, 'already-sorted >24 over-capacity Vec must skip .sort()');\n\
             assert.strictEqual(sliceCalls, 0, 'already-sorted >24 over-capacity Vec must skip .slice()');\n\
             assert.deepStrictEqual(origSlice.call(sorted40, 40), tail40s);\n\
             // 4. Over-capacity Vec with len=40 UNSORTED uses .slice().sort() and preserves stability + tail [40..64].\n\
             const unsorted40 = Array.from({{ length: 64 }}, (_, i) => ({{ k: i < 40 ? (40 - i) % 8 : 500 - i, id: i }}));\n\
             const tail40u = origSlice.call(unsorted40, 40);\n\
             nativeSortCalls = 0; sliceCalls = 0;\n\
             sort_items({{ $b: unsorted40, $o: 0, $l: 40 }});\n\
             assert.strictEqual(nativeSortCalls, 1);\n\
             assert.strictEqual(sliceCalls, 1);\n\
             assert.deepStrictEqual(origSlice.call(unsorted40, 40), tail40u);\n\
             for (let i = 1; i < 40; i++) {{\n\
               assert(unsorted40[i - 1].k < unsorted40[i].k || (unsorted40[i - 1].k === unsorted40[i].k && unsorted40[i - 1].id < unsorted40[i].id));\n\
             }}\n\
             // 5. ZST capture sort executes cleanly on >24 unsorted slice.\n\
             const zbuf = Array.from({{ length: 30 }}, (_, i) => ({{ k: 30 - i, id: i }}));\n\
             sort_zst_cap({{ $b: zbuf, $o: 0, $l: 30 }}, undefined);\n\
             assert.strictEqual(zbuf[0].k, 1);\n\
             assert.strictEqual(zbuf[29].k, 30);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run wave7a slice_sort test");
        assert!(
            out.status.success(),
            "Node execution failed:\nstdout: {}\nstderr: {}\nscript:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
            script
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies TypedArray.prototype.sort(cmp) stability, bounds, ES2018 guard, and BigInt/DataView fallback in Node"
    )]
    fn wave9a_typed_array_native_3way_sort_es2020_stability_bounds_and_es2018_guard() {
        use crate::analysis::heap::addr_free::AddrFreeRefParams;
        use crate::analysis::heap::HeapPlan;
        use crate::lower::ActiveAbi;
        use crate::plan::abi_flat::{AbiPlan, FlatParam, FlatReturnMode, FlatSig};
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, FloatWidth, IntFacts, IntWidth, VariantDescriptor,
            WireEnumRepr,
        };
        use mires_object::opts::{EcmaTarget, Profile};

        let opts_es2020 = Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed))
            .with_ecma_target(EcmaTarget::Es2020);
        let opts_es2018 = Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed))
            .with_ecma_target(EcmaTarget::Es2018);

        let build_typed_elem_case = |sort_name: &str,
                                     cmp_name: &str,
                                     elem_desc: TypeDescriptor,
                                     extra_inner: Option<TypeDescriptor>,
                                     direct_value: bool,
                                     opts: &Opts,
                                     track_panic_unwind: bool|
         -> LoweredItem {
            let mut interns = Interns::new();
            let t_unit = TypeId(0);
            let t_elem = elem_desc.id;
            let t_slice = TypeId(10);
            let t_mut_slice = TypeId(11);
            let t_cap = TypeId(12);
            let t_ord = TypeId(13);
            interns.intern_type(TypeDescriptor {
                id: t_unit,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: JsFacts::plain(t_unit),
            });
            if let Some(inner) = extra_inner {
                interns.intern_type(inner);
            }
            interns.intern_type(elem_desc);
            interns.intern_type(TypeDescriptor {
                id: t_slice,
                name: None,
                kind: TypeKind::Slice(t_elem),
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(t_slice),
            });
            interns.intern_type(TypeDescriptor {
                id: t_mut_slice,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_slice,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(t_mut_slice),
            });
            interns.intern_type(TypeDescriptor {
                id: t_cap,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    shape: JsShape::Int(IntFacts {
                        signed: false,
                        width: IntWidth::W32,
                    }),
                    ..JsFacts::plain(t_cap)
                },
            });
            let less_n = interns.intern_str("Less");
            let eq_n = interns.intern_str("Equal");
            let gt_n = interns.intern_str("Greater");
            let ord_n = interns.intern_str("Ordering");
            let mk_v = |name, discr| VariantDescriptor {
                name,
                logical_discr: discr,
                fields: IndexVec::new(),
            };
            interns.intern_type(TypeDescriptor {
                id: t_ord,
                name: Some(ord_n),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 990,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            mk_v(less_n, -1),
                            mk_v(eq_n, 0),
                            mk_v(gt_n, 1),
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
                js: JsFacts {
                    shape: JsShape::Enum(WireEnumRepr::Number {
                        width: IntWidth::W8,
                        signed: true,
                    }),
                    ..JsFacts::plain(t_ord)
                },
            });

            let cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 9100,
                },
                instantiation: 0,
            };
            let sort_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 9101,
                },
                instantiation: 0,
            };
            let cmp_sym = interns.intern_str(cmp_name);
            let sort_sig = Signature {
                arguments: vec![t_mut_slice, t_cap],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(sort_item, sort_sig.clone());
            let entry = FuncBuilder::ENTRY;
            let _slice_p = b.param(t_mut_slice, OriginId(0));
            let cap_p = b.param(t_cap, OriginId(0));
            let dummy_a = b.op(
                entry,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_elem,
                OriginId(0),
            );
            let dummy_b = b.op(
                entry,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_elem,
                OriginId(0),
            );
            let _c = b.op(
                entry,
                OpKind::Call {
                    callee: crate::jir::repr::RCallee::Direct {
                        item: cmp_item,
                        link_name: cmp_sym,
                    },
                    args: vec![cap_p, dummy_a, dummy_b],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                },
                t_ord,
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();

            let mut abi_plan = AbiPlan::default();
            if direct_value {
                let cmp_flat = FlatSig::from_parts(
                    vec![
                        None,
                        Some(FlatParam::scalar_ref(t_elem, false, false)),
                        Some(FlatParam::scalar_ref(t_elem, false, false)),
                    ],
                    FlatReturnMode::Canonical,
                );
                abi_plan.insert_test_target(cmp_item, JsName::new(cmp_name.to_owned()), cmp_flat);
            }
            let mut af = AddrFreeRefParams::default();
            af.no_addr_no_ret
                .insert(JsName::new(cmp_name.to_owned()), (1u64 << 1) | (1u64 << 2));
            let heap = HeapPlan::default()
                .with_no_boxes()
                .with_addr_free_ref_params(af.into());
            let items: ItemIndex = BTreeMap::new();
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let plans = WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                heap: &heap,
                track_panic_unwind,
                ..WholeProgramPlans::default()
            };
            let name = JsName::new(sort_name.to_owned());
            let summary = ItemSummary::synthetic_available(name.clone(), Some(sort_item))
                .with_abi(Some(sort_sig.abi));
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: sort_item,
                signature: sort_sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            });
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                origin_object: None,
                interns: &interns,
                table: &interns.types,
                opts,
                plans: &plans,
                call_retargets: &call_retargets,
                str_repr: crate::lower::StrWireRepr::Bytes,
                ascii: None,
            };
            let phase = LoweringPhase::Final {
                abi: direct_value.then(|| ActiveAbi::new(&abi_plan)),
                bigints: None,
            };
            try_lower_slice_sort(&input, &func, phase, None)
                .expect("lower ok")
                .expect("lowered")
        };

        let u32_desc = TypeDescriptor {
            id: TypeId(1),
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(TypeId(1))
            },
        };
        let f64_desc = TypeDescriptor {
            id: TypeId(2),
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(TypeId(2)),
        };
        let i64_desc = TypeDescriptor {
            id: TypeId(3),
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W64,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(TypeId(3)),
        };
        let bool_desc = TypeDescriptor {
            id: TypeId(4),
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(TypeId(4)),
        };

        // 1. Positive: ES2020 + panic=abort emits TypedArray.prototype.sort(cmp) for u32 & f64.
        let sort_u32_dv = build_typed_elem_case(
            "sort_u32_dv",
            "cmp_u32_dv",
            u32_desc.clone(),
            None,
            true,
            &opts_es2020,
            false,
        );
        let sort_u32_canon = build_typed_elem_case(
            "sort_u32_canon",
            "cmp_u32_canon",
            u32_desc.clone(),
            None,
            false,
            &opts_es2020,
            false,
        );
        let sort_f64_dv = build_typed_elem_case(
            "sort_f64_dv",
            "cmp_f64_dv",
            f64_desc,
            None,
            true,
            &opts_es2020,
            false,
        );
        let js_u32_dv = jsast::stmt_to_string(&sort_u32_dv.decl);
        let js_u32_canon = jsast::stmt_to_string(&sort_u32_canon.decl);
        let js_f64_dv = jsast::stmt_to_string(&sort_f64_dv.decl);
        for (label, js) in [("u32_dv", &js_u32_dv), ("f64_dv", &js_f64_dv)] {
            assert!(
                js.contains("ArrayBuffer.isView(_sb)")
                    && js.contains("_sb.BYTES_PER_ELEMENT > 0")
                    && js.contains("typeof _sb[0] === \"number\"")
                    && js.contains(".subarray(_so, _so + _sl)"),
                "{label} on ES2020 must emit numeric TypedArray.prototype.sort fast path:\n{js}"
            );
        }
        // Fail-closed: boxed slot comparators (`pass_direct_elem == false`, e.g. canonical `{ $b, $o }`
        // closures) MUST NOT route scratch-boxing closures through `TypedArray.prototype.sort`.
        assert!(
            !js_u32_canon.contains("typeof _sb[0] === \"number\"")
                && !js_u32_canon.contains(".subarray("),
            "canonical boxed slot comparator must fail closed without TypedArray.prototype.sort:\n{js_u32_canon}"
        );

        // 2. Fail-closed: ES2018, panic=unwind, i64 (BigInt), and bool NEVER emit TypedArray sort.
        let sort_es2018 = build_typed_elem_case(
            "sort_u32_es2018",
            "cmp_u32_dv",
            u32_desc.clone(),
            None,
            true,
            &opts_es2018,
            false,
        );
        let js_es2018 = jsast::stmt_to_string(&sort_es2018.decl);
        assert!(
            !js_es2018.contains("ArrayBuffer.isView") && !js_es2018.contains(".sort("),
            "ES2018 must fail closed without TypedArray.prototype.sort:\n{js_es2018}"
        );
        let sort_unwind = build_typed_elem_case(
            "sort_u32_unwind",
            "cmp_u32_dv",
            u32_desc,
            None,
            true,
            &opts_es2020,
            true,
        );
        let js_unwind = jsast::stmt_to_string(&sort_unwind.decl);
        assert!(
            !js_unwind.contains("ArrayBuffer.isView") && !js_unwind.contains(".sort("),
            "panic=unwind must fail closed without TypedArray.prototype.sort:\n{js_unwind}"
        );
        let sort_i64 = build_typed_elem_case(
            "sort_i64_dv",
            "cmp_i64",
            i64_desc,
            None,
            false,
            &opts_es2020,
            false,
        );
        let js_i64 = jsast::stmt_to_string(&sort_i64.decl);
        assert!(
            !js_i64.contains("typeof _sb[0] === \"number\"") && !js_i64.contains(".subarray("),
            "i64 (BigInt) must not emit numeric TypedArray.prototype.sort:\n{js_i64}"
        );
        let sort_bool = build_typed_elem_case(
            "sort_bool_dv",
            "cmp_bool",
            bool_desc,
            None,
            true,
            &opts_es2020,
            false,
        );
        let js_bool = jsast::stmt_to_string(&sort_bool.decl);
        assert!(
            !js_bool.contains("typeof _sb[0] === \"number\"") && !js_bool.contains(".subarray("),
            "bool must not emit numeric TypedArray.prototype.sort:\n{js_bool}"
        );

        // 3. Dynamic witness emits post_invariant_check on all 3 Tier-1 branches (full Array,
        //    sub-slice Array, numeric TypedArray).
        let ord = OrderingCmpRepr {
            less: -1.0,
            equal: 0.0,
        };
        let dw_emit = SortEmit {
            cmp_name: "cmp3",
            capture_params: &[],
            capture_is_zst: &[],
            cmp_kind: SliceSortCmpKind::Ordering(ord),
            emit_dw: true,
            bounds_msg: "bounds",
            invariant_msg: "post_inv_marker",
        };
        let dw_js = jsast::stmt_to_string(&dw_emit.tier1_native_3way_if(
            true,
            Tier1Native3Way {
                ord,
                guard_undef: false,
                allow_typed_array: true,
            },
            false,
        ));
        assert_eq!(
            dw_js.matches("post_inv_marker").count(),
            4,
            "expected post_invariant_check on full Array, already-sorted sub-slice, sub-slice Array, and TypedArray branches:\n{dw_js}"
        );

        for decl in [&sort_u32_dv.decl, &sort_u32_canon.decl, &sort_f64_dv.decl] {
            crate::lower::js::verify_ast::verify_decl(
                decl,
                &crate::lower::js::verify_ast::VerifyConfig::default(),
            )
            .expect("TypedArray slice_sort AST must verify");
        }

        // 4. Execute in Node: verify stability, full vs sub-slice zero-copy subarray, bounds,
        //    -0.0/+0.0 bit preservation on Float64Array, BigInt64Array fallback, and throw safety.
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             const TypedArrayProto = Object.getPrototypeOf(Uint32Array.prototype);\n\
             const origTaSort = TypedArrayProto.sort;\n\
             const origTaSubarray = TypedArrayProto.subarray;\n\
             const origArrSort = Array.prototype.sort;\n\
             let taSortCalls = 0, subarrayCalls = 0, arrSortCalls = 0, cmpCalls = 0;\n\
             let throwOnCall = -1;\n\
             TypedArrayProto.sort = function(fn) {{ taSortCalls++; return origTaSort.call(this, fn); }};\n\
             TypedArrayProto.subarray = function(...a) {{ subarrayCalls++; return origTaSubarray.apply(this, a); }};\n\
             Array.prototype.sort = function(fn) {{ arrSortCalls++; return origArrSort.call(this, fn); }};\n\
             // Key table: multiple distinct u32 indices share the same key (k = idx % 7) so\n\
             // stability is directly observable on the sorted index order!\n\
             function cmp_u32_dv(mod, a, b) {{\n\
               cmpCalls++;\n\
               if (throwOnCall > 0 && cmpCalls === throwOnCall) throw new Error('cmp_boom');\n\
               const ka = a % mod, kb = b % mod;\n\
               return ka < kb ? -1 : ka > kb ? 1 : 0;\n\
             }}\n\
             function cmp_u32_canon(mod, a, b) {{\n\
               return cmp_u32_dv(mod, a.$b[a.$o], b.$b[b.$o]);\n\
             }}\n\
             function cmp_f64_dv(_cap, a, b) {{\n\
               const ka = Math.abs(a), kb = Math.abs(b);\n\
               return ka < kb ? -1 : ka > kb ? 1 : 0;\n\
             }}\n\
             {js_u32_dv}\n{js_u32_canon}\n{js_f64_dv}\n\
             function checkStableMod(buf, off, len, mod, label) {{\n\
               for (let i = 1; i < len; i++) {{\n\
                 const p = buf[off + i - 1], c = buf[off + i];\n\
                 const kp = p % mod, kc = c % mod;\n\
                 assert(kp < kc || (kp === kc && p > c), label + ' unstable at ' + i + ': ' + p + ',' + c);\n\
               }}\n\
             }}\n\
             // 4a. len=0 and len=1 are pure no-ops.\n\
             for (const len of [0, 1]) {{\n\
               const b = new Uint32Array([42, 7]);\n\
               taSortCalls = subarrayCalls = arrSortCalls = cmpCalls = 0;\n\
               sort_u32_dv({{ $b: b, $o: 0, $l: len }}, 7);\n\
               assert.strictEqual(taSortCalls, 0);\n\
               assert.strictEqual(subarrayCalls, 0);\n\
               assert.strictEqual(cmpCalls, 0);\n\
             }}\n\
             // 4b. Full Uint32Array (len=40, descending values so equal keys must stay descending):\n\
             const full = Uint32Array.from({{ length: 40 }}, (_, i) => 100 - i);\n\
             taSortCalls = subarrayCalls = arrSortCalls = 0;\n\
             sort_u32_dv({{ $b: full, $o: 0, $l: 40 }}, 7);\n\
             assert.strictEqual(taSortCalls, 1, 'full Uint32Array len=40 must use TypedArray.prototype.sort');\n\
             assert.strictEqual(subarrayCalls, 0, 'full Uint32Array must sort in-place without subarray()');\n\
             assert.strictEqual(arrSortCalls, 0);\n\
             checkStableMod(full, 0, 40, 7, 'u32_full');\n\
             // 4c. Sub-slice Uint32Array (o=5, l=40 inside len=52): uses subarray(5, 45).sort, outer untouched.\n\
             const sub = Uint32Array.from({{ length: 52 }}, (_, i) => i < 5 ? 900 + i : i >= 45 ? 800 + i : 100 - (i - 5));\n\
             const headSnap = Array.from(sub.slice(0, 5));\n\
             const tailSnap = Array.from(sub.slice(45));\n\
             taSortCalls = subarrayCalls = arrSortCalls = 0;\n\
             sort_u32_dv({{ $b: sub, $o: 5, $l: 40 }}, 7);\n\
             assert.strictEqual(taSortCalls, 1);\n\
             assert.strictEqual(subarrayCalls, 1);\n\
             assert.strictEqual(arrSortCalls, 0);\n\
             assert.deepStrictEqual(Array.from(sub.slice(0, 5)), headSnap);\n\
             assert.deepStrictEqual(Array.from(sub.slice(45)), tailSnap);\n\
             checkStableMod(sub, 5, 40, 7, 'u32_sub');\n\
             // 4d. Canonical boxed-slot Uint32Array sub-slice (len=36, o=3) fails closed to Tier-2\n\
             //     inline JS merge-sort (no TypedArray.prototype.sort / subarray scratch-boxing).\n\
             const csub = Uint32Array.from({{ length: 42 }}, (_, i) => i < 3 ? 777 : i >= 39 ? 888 : 100 - (i - 3));\n\
             taSortCalls = subarrayCalls = arrSortCalls = 0;\n\
             sort_u32_canon({{ $b: csub, $o: 3, $l: 36 }}, 5);\n\
             assert.strictEqual(taSortCalls, 0, 'boxed slot comparator must not use TypedArray.prototype.sort');\n\
             assert.strictEqual(subarrayCalls, 0);\n\
             assert.strictEqual(arrSortCalls, 0);\n\
             assert.strictEqual(csub[0], 777); assert.strictEqual(csub[2], 777);\n\
             assert.strictEqual(csub[39], 888); assert.strictEqual(csub[41], 888);\n\
             checkStableMod(csub, 3, 36, 5, 'u32_canon_sub');\n\
             // 4e. Float64Array preserves stability and -0.0 vs +0.0 order under |x| comparator.\n\
             const fbuf = new Float64Array(32);\n\
             for (let i = 0; i < 32; i++) fbuf[i] = i === 10 ? -0.0 : i === 20 ? 0.0 : (i % 2 === 0 ? -(32 - i) : (32 - i));\n\
             taSortCalls = subarrayCalls = 0;\n\
             sort_f64_dv({{ $b: fbuf, $o: 0, $l: 32 }}, 0);\n\
             assert.strictEqual(taSortCalls, 1);\n\
             assert.strictEqual(subarrayCalls, 0);\n\
             assert(Object.is(fbuf[0], -0.0), 'stability must keep -0.0 before +0.0');\n\
             assert(Object.is(fbuf[1], 0.0));\n\
             // 4f. Runtime BigInt64Array guard: typeof _sb[0] !== 'number' skips TypedArray.prototype.sort.\n\
             const bi = BigInt64Array.from({{ length: 30 }}, (_, i) => BigInt(30 - i));\n\
             taSortCalls = 0;\n\
             try {{\n\
               // Our u32 comparator uses `% mod` which throws TypeError on BigInt ONLY if Tier-2 runs it;\n\
               // the key assertion is that taSortCalls stays 0 (the numeric TypedArray branch is skipped).\n\
               sort_u32_dv({{ $b: bi, $o: 0, $l: 30 }}, 7);\n\
             }} catch (_e) {{}}\n\
             assert.strictEqual(taSortCalls, 0, 'BigInt64Array must NOT enter numeric TypedArray.prototype.sort');\n\
             // 4g. Comparator throw propagates cleanly out of TypedArray.prototype.sort.\n\
             const tbuf = Uint32Array.from({{ length: 32 }}, (_, i) => 32 - i);\n\
             cmpCalls = 0; throwOnCall = 5;\n\
             assert.throws(() => sort_u32_dv({{ $b: tbuf, $o: 0, $l: 32 }}, 7), /cmp_boom/);\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("spawn node");
        assert!(
            out.status.success(),
            "Node execution failed:\nstdout: {}\nstderr: {}\nscript:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
            script
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies DirectValue lowering for HostHandle/Opaque and UnsafeCell fail-closed guard"
    )]
    fn wave9a_slice_sort_direct_value_for_host_handle_and_unsafe_cell_guard() {
        use crate::analysis::heap::HeapPlan;
        use crate::lower::ActiveAbi;
        use crate::plan::abi_flat::{AbiPlan, FlatParam, FlatReturnMode, FlatSig};
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, IntFacts, IntWidth, StructBoundaryKind,
            VariantDescriptor, WireEnumRepr,
        };
        use mires_object::opts::{EcmaTarget, Profile};

        let opts_speed = Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed))
            .with_ecma_target(EcmaTarget::Es2020);
        let clean_heap = HeapPlan::default().with_no_boxes();

        let build_host_case = |mutable: bool, with_unsafe_cell: bool| -> Option<LoweredItem> {
            let mut interns = Interns::new();
            let t_unit = TypeId(0);
            let t_ucell = TypeId(1);
            let t_dom = TypeId(2);
            let t_slice = TypeId(3);
            let t_mut_slice = TypeId(4);
            let t_cap = TypeId(5);
            let t_ord = TypeId(6);
            let s_dom = interns.intern_str("DomElement");
            let s_ucell = interns.intern_str("UnsafeCell");
            let s_inner = interns.intern_str("inner");
            interns.intern_type(TypeDescriptor {
                id: t_unit,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: JsFacts::plain(t_unit),
            });
            interns.intern_type(TypeDescriptor {
                id: t_ucell,
                name: Some(s_ucell),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 9200,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_ucell,
                        fields: IndexVec::new(),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(t_ucell),
            });
            let dom_fields = if with_unsafe_cell {
                IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_inner),
                    ty: t_ucell,
                    offset: 0,
                }])
            } else {
                IndexVec::new()
            };
            interns.intern_type(TypeDescriptor {
                id: t_dom,
                name: Some(s_dom),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 9201,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::Host,
                    kind: AdtKind::Struct {
                        name: s_dom,
                        fields: dom_fields,
                        meta: StructMeta {
                            boundary_kind: StructBoundaryKind::Opaque,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    is_indirect: false,
                    ..JsFacts::plain(t_dom)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: t_slice,
                name: None,
                kind: TypeKind::Slice(t_dom),
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(t_slice),
            });
            interns.intern_type(TypeDescriptor {
                id: t_mut_slice,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_slice,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(t_mut_slice),
            });
            interns.intern_type(TypeDescriptor {
                id: t_cap,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    shape: JsShape::Int(IntFacts {
                        signed: false,
                        width: IntWidth::W32,
                    }),
                    ..JsFacts::plain(t_cap)
                },
            });
            let less_n = interns.intern_str("Less");
            let eq_n = interns.intern_str("Equal");
            let gt_n = interns.intern_str("Greater");
            let ord_n = interns.intern_str("Ordering");
            let mk_v = |name, discr| VariantDescriptor {
                name,
                logical_discr: discr,
                fields: IndexVec::new(),
            };
            interns.intern_type(TypeDescriptor {
                id: t_ord,
                name: Some(ord_n),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 9202,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            mk_v(less_n, -1),
                            mk_v(eq_n, 0),
                            mk_v(gt_n, 1),
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
                js: JsFacts {
                    shape: JsShape::Enum(WireEnumRepr::Number {
                        width: IntWidth::W8,
                        signed: true,
                    }),
                    ..JsFacts::plain(t_ord)
                },
            });

            let cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 9210,
                },
                instantiation: 0,
            };
            let sort_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 9211,
                },
                instantiation: 0,
            };
            let cmp_sym = interns.intern_str("cmp_dom_direct");
            let sort_sig = Signature {
                arguments: vec![t_mut_slice, t_cap],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(sort_item, sort_sig.clone());
            let entry = FuncBuilder::ENTRY;
            let _slice_p = b.param(t_mut_slice, OriginId(0));
            let cap_p = b.param(t_cap, OriginId(0));
            let dummy_a = b.op(
                entry,
                OpKind::Aggregate {
                    ty: t_dom,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                t_dom,
                OriginId(0),
            );
            let dummy_b = b.op(
                entry,
                OpKind::Aggregate {
                    ty: t_dom,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                t_dom,
                OriginId(0),
            );
            let _c = b.op(
                entry,
                OpKind::Call {
                    callee: crate::jir::repr::RCallee::Direct {
                        item: cmp_item,
                        link_name: cmp_sym,
                    },
                    args: vec![cap_p, dummy_a, dummy_b],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                },
                t_ord,
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();

            let mut abi_plan = AbiPlan::default();
            let cmp_flat = FlatSig::from_parts(
                vec![
                    None,
                    Some(FlatParam::direct_ref(t_dom, mutable)),
                    Some(FlatParam::direct_ref(t_dom, mutable)),
                ],
                FlatReturnMode::Canonical,
            );
            abi_plan.insert_test_target(
                cmp_item,
                JsName::new("cmp_dom_direct".to_owned()),
                cmp_flat,
            );

            let items: ItemIndex = BTreeMap::new();
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let plans = WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                heap: &clean_heap,
                ..WholeProgramPlans::default()
            };
            let name = JsName::new("sort_dom_direct".to_owned());
            let summary = ItemSummary::synthetic_available(name.clone(), Some(sort_item))
                .with_abi(Some(sort_sig.abi));
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: sort_item,
                signature: sort_sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            });
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                origin_object: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts_speed,
                plans: &plans,
                call_retargets: &call_retargets,
                str_repr: crate::lower::StrWireRepr::Bytes,
                ascii: None,
            };
            let phase = LoweringPhase::Final {
                abi: Some(ActiveAbi::new(&abi_plan)),
                bigints: None,
            };
            try_lower_slice_sort(&input, &func, phase, None).expect("lower ok")
        };

        let ok_dom = build_host_case(false, false)
            .expect("Shared DirectRef HostHandle/Opaque comparator must lower to DirectValue");
        let ok_js = jsast::stmt_to_string(&ok_dom.decl);
        assert!(
            ok_js.contains("_sb.sort(_sf1)")
                && ok_js.contains("return cmp_dom_direct(_is_less, _sx, _sy);")
                && (ok_js.contains("=== undefined") || ok_js.contains("=== void 0"))
                && !ok_js.contains("_sba")
                && !ok_js.contains("_sra")
                && !ok_js.contains("ArrayBuffer.isView"),
            "HostHandle DirectValue sort must eliminate scratch slots while retaining undefined guard:\n{ok_js}"
        );
        assert!(
            build_host_case(true, false).is_none(),
            "SOUNDNESS: mutable DirectRef HostHandle comparator must fail closed"
        );
        assert!(
            build_host_case(false, true).is_none(),
            "SOUNDNESS: UnsafeCell-containing HostHandle must fail closed"
        );
    }
}
