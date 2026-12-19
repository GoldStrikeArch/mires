//! Per-function and per-partition pointer-world graph extraction and Phase-C local resolution.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;

use mires_jir_ssa::repr::{CellId, Func, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use mires_object::index_vec::{Idx, IndexVec};
use mires_object::jir::hash::Hasher128;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue,
    GlobalReference, ItemId, StandardOperation, VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, FloatWidth, IntWidth, SigDescriptor, TypeId, TypeKind, TypeTable,
};
use mires_object::object::ItemKind;

use crate::analysis::byte_views::reachable_blocks;
use crate::analysis::heap::{is_raw_alloc_shim_name, item_std_op, HeapPlan};
use crate::analysis::reach::InterceptedOpPolicy;
use crate::analysis::std_index::{visit_const_tree_refs, ConstTreeRef};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::lower::js::value;

use super::solve::classify_flags;
use super::{
    ComponentByteView, ComponentFlags, ComponentSummary, FnPtrWorld, IndirectSlot, PtrNode,
    PtrWorldKind, PtrWorldPartitionSummary, PtrWorldPlan,
};

/// Context describing which Tier-A / native hooks are intercepted (and therefore represent pure
/// World-1 managed allocations rather than calling their raw-alloc fallback bodies).
#[derive(Clone, Copy)]
pub struct PtrSkipContext<'a> {
    pub op_policy: InterceptedOpPolicy,
    pub heap: Option<&'a HeapPlan>,
}

/// Abstraction over item lookup tables so [`populate_local_uf`] and [`resolve_func_ptr_world`]
/// work uniformly against both whole-program `BTreeMap<JsName, LinkItem>` maps (Stage 1 /
/// monolithic / verifier) and Phase-C [`crate::lower::js::host::ItemIndex`] tables.
pub trait PtrItemLookup {
    fn standard_op(&self, item: Option<ItemId>, link_name: &str) -> Option<StandardOperation>;
    fn fn_sig_by_name<'a>(
        &'a self,
        link_name: &str,
        fallback_table: &'a TypeTable,
    ) -> Option<(&'a TypeTable, &'a [TypeId], TypeId)>;
    fn fn_sig_by_id<'a>(
        &'a self,
        item: ItemId,
        fallback_table: &'a TypeTable,
    ) -> Option<(&'a TypeTable, &'a [TypeId], TypeId)>;
}

impl PtrItemLookup for BTreeMap<JsName, LinkItem> {
    fn standard_op(&self, _item: Option<ItemId>, link_name: &str) -> Option<StandardOperation> {
        self.get(link_name).and_then(|it| item_std_op(Some(it)))
    }

    fn fn_sig_by_name<'a>(
        &'a self,
        link_name: &str,
        fallback_table: &'a TypeTable,
    ) -> Option<(&'a TypeTable, &'a [TypeId], TypeId)> {
        let it = self.get(link_name)?;
        let sig = it.jir.fn_signature()?;
        let t = it.jir.interns().map_or(fallback_table, |i| &i.types);
        Some((t, &sig.arguments, sig.result))
    }

    fn fn_sig_by_id<'a>(
        &'a self,
        item: ItemId,
        fallback_table: &'a TypeTable,
    ) -> Option<(&'a TypeTable, &'a [TypeId], TypeId)> {
        let it = self
            .values()
            .find(|it| it.jir.is_function() && it.jir.body_item_id() == Some(item))?;
        let sig = it.jir.fn_signature()?;
        let t = it.jir.interns().map_or(fallback_table, |i| &i.types);
        Some((t, &sig.arguments, sig.result))
    }
}

impl PtrItemLookup for crate::lower::js::host::ItemIndex {
    fn standard_op(&self, item: Option<ItemId>, _link_name: &str) -> Option<StandardOperation> {
        item.and_then(|id| self.get(&id)).and_then(|e| e.standard)
    }

    fn fn_sig_by_name<'a>(
        &'a self,
        _link_name: &str,
        _fallback_table: &'a TypeTable,
    ) -> Option<(&'a TypeTable, &'a [TypeId], TypeId)> {
        None
    }

    fn fn_sig_by_id<'a>(
        &'a self,
        item: ItemId,
        fallback_table: &'a TypeTable,
    ) -> Option<(&'a TypeTable, &'a [TypeId], TypeId)> {
        let entry = self.get(&item)?;
        Some((fallback_table, &entry.arguments, entry.result?))
    }
}

impl<'a> PtrSkipContext<'a> {
    pub fn from_heap(heap: &'a HeapPlan) -> Self {
        Self {
            op_policy: InterceptedOpPolicy::from_heap(heap, heap.fat_str),
            heap: Some(heap),
        }
    }

    pub const fn baseline() -> Self {
        Self {
            op_policy: InterceptedOpPolicy {
                typed_heap: false,
                native_string: false,
                native_vec: false,
                fat_str: false,
                rc_alloc_slice: false,
                skip_fast_str_hooks: false,
            },
            heap: None,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors heap reachability interception predicate over call semantic, callee, types, args, and result"
    )]
    pub(super) fn call_is_intercepted<I: PtrItemLookup>(
        &self,
        semantic: &CallSemantic,
        callee: &RCallee,
        table: &TypeTable,
        interns: &Interns,
        items: &I,
        args: &[ValueId],
        result: Option<ValueId>,
        func: &Func,
    ) -> bool {
        let std_op = match semantic {
            CallSemantic::Standard(op) => Some(*op),
            CallSemantic::Ordinary | CallSemantic::GlobalAllocator | CallSemantic::RawParts => {
                match callee {
                    RCallee::Direct { item, link_name } => interns
                        .str(*link_name)
                        .and_then(|n| items.standard_op(Some(*item), n)),
                    _ => None,
                }
            }
            CallSemantic::Host(_) => return false,
        };
        let Some(op) = std_op else {
            return false;
        };
        if !self.op_policy.skips_hook_in_reachability(op) {
            return false;
        }
        if let Some(heap) = self.heap {
            if is_vec_std_op(op) {
                if let Some(vec_ty) = call_vec_ty(op, table, func, args, result) {
                    return heap.is_native_vec_ty(table, vec_ty);
                }
            }
            if matches!(
                op,
                StandardOperation::RcAllocSlice | StandardOperation::ArcAllocSlice
            ) {
                if let Some(rc_inner_ty) = result
                    .and_then(|r| func.ty(r))
                    .and_then(|ty| value::pointee_of(table, ty))
                {
                    if heap.is_rc_retyped(table.peeled(rc_inner_ty)) {
                        return false;
                    }
                    if let Some(tail) = leaf_unsized_tail_ty(table, rc_inner_ty) {
                        if heap.is_rc_retyped(table.peeled(tail)) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}

pub(super) fn is_vec_std_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::VecNew
            | StandardOperation::VecWithCapacity
            | StandardOperation::VecLen
            | StandardOperation::VecCapacity
            | StandardOperation::VecPush
            | StandardOperation::VecPushMut
            | StandardOperation::VecClear
            | StandardOperation::VecReserve
            | StandardOperation::VecReserveExact
            | StandardOperation::VecShrinkToFit
            | StandardOperation::VecTruncate
            | StandardOperation::VecResize
            | StandardOperation::VecAsSlice
            | StandardOperation::VecAsMutSlice
            | StandardOperation::VecPop
            | StandardOperation::VecIsEmpty
            | StandardOperation::VecRemove
            | StandardOperation::VecSwapRemove
            | StandardOperation::VecFromElem
            | StandardOperation::VecExtendFromSlice
            | StandardOperation::VecExtendFromVec
            | StandardOperation::VecClone
            | StandardOperation::VecIndex
            | StandardOperation::VecIndexMut
            | StandardOperation::VecRangeIndex
            | StandardOperation::VecRangeIndexMut
            | StandardOperation::VecFromBoxArray
            | StandardOperation::VecIter
            | StandardOperation::VecIterMut
            | StandardOperation::VecReplace
            | StandardOperation::VecMemSwap
            | StandardOperation::VecDrop
            | StandardOperation::VecFromEncodeUtf16
            | StandardOperation::VecExtendEncodeUtf16
            | StandardOperation::NativeVecNew
            | StandardOperation::NativeVecWithCapacity
            | StandardOperation::NativeVecFromElemZeroed
            | StandardOperation::NativeVecFromArray
            | StandardOperation::NativeVecFromRawParts
            | StandardOperation::NativeVecCapacity
            | StandardOperation::NativeVecAsPtr
            | StandardOperation::NativeVecAsMutPtr
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::NativeVecAsMutSlice
            | StandardOperation::NativeVecReserve
            | StandardOperation::NativeVecReserveExact
            | StandardOperation::NativeVecTryReserve
            | StandardOperation::NativeVecTryReserveExact
            | StandardOperation::NativeVecShrinkTo
            | StandardOperation::NativeVecTryShrinkTo
            | StandardOperation::NativeVecGrowOne
            | StandardOperation::NativeVecPush
            | StandardOperation::NativeVecPushMut
            | StandardOperation::NativeVecPop
            | StandardOperation::NativeVecIntoBoxedSlice
    )
}

fn call_vec_ty(
    op: StandardOperation,
    table: &TypeTable,
    func: &Func,
    args: &[ValueId],
    result: Option<ValueId>,
) -> Option<TypeId> {
    match op {
        StandardOperation::VecNew
        | StandardOperation::VecWithCapacity
        | StandardOperation::VecFromElem
        | StandardOperation::VecFromBoxArray
        | StandardOperation::VecFromEncodeUtf16
        | StandardOperation::NativeVecNew
        | StandardOperation::NativeVecWithCapacity
        | StandardOperation::NativeVecFromElemZeroed
        | StandardOperation::NativeVecFromArray
        | StandardOperation::NativeVecFromRawParts => result.and_then(|r| func.ty(r)),
        _ => args
            .first()
            .and_then(|&a| func.ty(a))
            .map(|ty| value::pointee_of(table, table.peeled(ty)).unwrap_or(ty)),
    }
}

fn leaf_unsized_tail_ty(table: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    for _ in 0..16 {
        let peeled = table.peeled(ty);
        match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Slice(_) | TypeKind::Str) => return Some(peeled),
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            }) => {
                let last = fields.last()?;
                ty = last.ty;
            }
            Some(TypeKind::Tuple(elems)) => {
                ty = *elems.last()?;
            }
            _ => return None,
        }
    }
    None
}

#[inline]
fn finish_u128(h: &Hasher128) -> u128 {
    let d = h.finish();
    (u128::from(d.hi) << 64) | u128::from(d.lo)
}

/// Deterministic iterative structural hash of a peeled [`TypeId`] (cross-crate canonical).
pub(super) fn type_structural_hash(table: &TypeTable, ty: TypeId) -> u128 {
    let mut h = Hasher128::new();
    let mut stack: Vec<(TypeId, u8)> = vec![(ty, 0)];
    let mut seen: BTreeMap<TypeId, u32> = BTreeMap::new();
    let mut steps: u32 = 0;
    while let Some((cur, depth)) = stack.pop() {
        let p = table.peeled(cur);
        if depth >= 12 || steps >= 128 {
            h.write(&[0xfe]);
            continue;
        }
        if let Some(&id) = seen.get(&p) {
            h.write(&[0xfd]);
            h.write(&id.to_le_bytes());
            continue;
        }
        seen.insert(p, steps);
        steps += 1;
        match table.get(p).map(|d| &d.kind) {
            Some(TypeKind::Bool) => h.write(&[1]),
            Some(TypeKind::Char) => h.write(&[2]),
            Some(TypeKind::Integer { signed, width }) => {
                h.write(&[3, u8::from(*signed)]);
                h.write(&width.bits().to_le_bytes());
            }
            Some(TypeKind::Float(fw)) => h.write(&[4, *fw as u8]),
            Some(TypeKind::Str) => h.write(&[5]),
            Some(TypeKind::Never) => h.write(&[6]),
            Some(TypeKind::Tuple(elems)) => {
                h.write(&[7]);
                h.write(&(elems.len() as u32).to_le_bytes());
                for &e in elems.iter().rev() {
                    stack.push((e, depth + 1));
                }
            }
            Some(TypeKind::Array { element, length }) => {
                h.write(&[8]);
                h.write(&length.to_le_bytes());
                stack.push((*element, depth + 1));
            }
            Some(TypeKind::Slice(elem)) => {
                h.write(&[9]);
                stack.push((*elem, depth + 1));
            }
            Some(TypeKind::Reference { pointee, mutable }) => {
                h.write(&[10, u8::from(*mutable)]);
                stack.push((*pointee, depth + 1));
            }
            Some(TypeKind::RawPointer { pointee, mutable }) => {
                h.write(&[11, u8::from(*mutable)]);
                stack.push((*pointee, depth + 1));
            }
            Some(TypeKind::Adt { def, args, .. }) => {
                h.write(&[12]);
                h.write(&def.crate_id.to_le_bytes());
                h.write(&def.local_hash.to_le_bytes());
                h.write(&(args.len() as u32).to_le_bytes());
                for &a in args.iter().rev() {
                    stack.push((a, depth + 1));
                }
            }
            Some(TypeKind::Pattern(inner)) => {
                h.write(&[13]);
                stack.push((*inner, depth + 1));
            }
            Some(TypeKind::Opaque) => h.write(&[14]),
            Some(TypeKind::FnDef { def, .. }) => {
                h.write(&[15]);
                h.write(&def.crate_id.to_le_bytes());
                h.write(&def.local_hash.to_le_bytes());
            }
            Some(TypeKind::FnPtr { .. }) => h.write(&[16]),
            Some(TypeKind::Dynamic { principal, auto }) => {
                h.write(&[17]);
                if let Some(d) = principal {
                    h.write(&[1]);
                    h.write(&d.crate_id.to_le_bytes());
                    h.write(&d.local_hash.to_le_bytes());
                } else {
                    h.write(&[0]);
                }
                h.write(&(auto.len() as u32).to_le_bytes());
                for d in auto {
                    h.write(&d.crate_id.to_le_bytes());
                    h.write(&d.local_hash.to_le_bytes());
                }
            }
            Some(TypeKind::Closure { def, upvars, .. })
            | Some(TypeKind::CoroutineClosure { def, upvars }) => {
                h.write(&[18]);
                h.write(&def.crate_id.to_le_bytes());
                h.write(&def.local_hash.to_le_bytes());
                h.write(&(upvars.len() as u32).to_le_bytes());
                for &u in upvars.iter().rev() {
                    stack.push((u, depth + 1));
                }
            }
            Some(TypeKind::Coroutine(_)) => h.write(&[19]),
            Some(TypeKind::Foreign(def)) => {
                h.write(&[20]);
                h.write(&def.crate_id.to_le_bytes());
                h.write(&def.local_hash.to_le_bytes());
            }
            None => h.write(&[0]),
        }
    }
    finish_u128(&h)
}

pub(super) fn sig_types_structural_hash(
    table: &TypeTable,
    inputs: &[TypeId],
    output: TypeId,
) -> u128 {
    let mut h = Hasher128::new();
    h.write(&(inputs.len() as u32).to_le_bytes());
    for &inp in inputs {
        let th = type_structural_hash(table, inp);
        h.write(&th.to_le_bytes());
    }
    let oh = type_structural_hash(table, output);
    h.write(&oh.to_le_bytes());
    finish_u128(&h)
}

pub(super) fn sig_structural_hash(table: &TypeTable, sig: &SigDescriptor) -> u128 {
    sig_types_structural_hash(table, &sig.inputs, sig.output)
}

pub(super) fn static_name_hash(name: &str) -> u128 {
    let mut h = Hasher128::new();
    h.write(name.as_bytes());
    finish_u128(&h)
}

/// Iterative check whether `ty` is a pointer/reference or an aggregate transitively containing
/// a pointer/reference/opaque carrier.
pub(super) fn ty_may_carry_ptr(
    table: &TypeTable,
    ty: TypeId,
    memo: &mut BTreeMap<TypeId, bool>,
) -> bool {
    let root = table.peeled(ty);
    if let Some(&cached) = memo.get(&root) {
        return cached;
    }
    let mut stack = vec![root];
    let mut visited = BTreeSet::new();
    let mut carries = false;
    while let Some(cur) = stack.pop() {
        let p = table.peeled(cur);
        if let Some(&cached) = memo.get(&p) {
            if cached {
                carries = true;
                break;
            }
            continue;
        }
        if !visited.insert(p) {
            continue;
        }
        match table.get(p).map(|d| &d.kind) {
            Some(
                TypeKind::RawPointer { .. }
                | TypeKind::Reference { .. }
                | TypeKind::Opaque
                | TypeKind::Dynamic { .. }
                | TypeKind::Foreign(_),
            ) => {
                carries = true;
                break;
            }
            Some(
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. },
            )
            | None => {}
            Some(TypeKind::Pattern(inner)) => stack.push(*inner),
            Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                stack.push(*element);
            }
            Some(TypeKind::Tuple(elems)) => {
                stack.extend(elems.iter().copied());
            }
            Some(TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. }) => {
                stack.extend(upvars.iter().copied());
            }
            Some(TypeKind::Coroutine(desc)) => {
                stack.extend(desc.upvars.iter().copied());
                for saved in &desc.saved_locals {
                    stack.push(saved.ty);
                }
            }
            Some(TypeKind::Adt { kind, .. }) => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    for f in fields {
                        stack.push(f.ty);
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        for f in &v.fields {
                            stack.push(f.ty);
                        }
                    }
                }
                AdtKind::Opaque => {
                    carries = true;
                    break;
                }
            },
        }
    }
    memo.insert(root, carries);
    carries
}

#[inline]
pub(super) fn is_direct_ptr_or_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. })
    )
}

#[inline]
pub(super) fn is_u16_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    let p = table.peeled(ty);
    let Some(pt) = value::pointee_of(table, p) else {
        return false;
    };
    let pt_p = table.peeled(pt);
    match table.get(pt_p).map(|d| &d.kind) {
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        }) => true,
        Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) => matches!(
            table.get(table.peeled(*elem)).map(|d| &d.kind),
            Some(TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            })
        ),
        _ => false,
    }
}

/// Whether `ty` (after transparent peeling) is a thin raw pointer (`*const/mut T` where `T` is
/// sized or foreign, never a fat slice/str/dyn pointer).
pub(super) fn ty_is_thin_raw_ptr(table: &TypeTable, ty: TypeId) -> bool {
    let p = table.peeled(ty);
    if table.is_indirect(p) {
        return false;
    }
    matches!(
        table.get(p).map(|d| &d.kind),
        Some(TypeKind::RawPointer { pointee, .. })
            if !matches!(
                table.get(table.peeled(*pointee)).map(|d| &d.kind),
                Some(TypeKind::Slice(_) | TypeKind::Str | TypeKind::Dynamic { .. })
            ) && table.unsized_tail(table.peeled(*pointee)).is_none()
    )
}

/// Whether a pointee type `ty` can be loaded/stored directly in World-2 linear memory without ever
/// storing a bare JS object or unsupported compound representation.
pub(super) fn ty_is_linear_storable_pointee(table: &TypeTable, ty: TypeId) -> bool {
    let p = table.peeled(ty);
    if table.is_zst(p) {
        return true;
    }
    if table.is_indirect(p) {
        return false;
    }
    match table.get(p).map(|d| &d.kind) {
        Some(
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Float(_)
            | TypeKind::Integer {
                width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32 | IntWidth::W64,
                ..
            },
        ) => true,
        Some(TypeKind::RawPointer { .. }) => ty_is_thin_raw_ptr(table, p),
        _ => false,
    }
}

/// Whether a pointee type `ty` is sound to store/view inside a byte-granular `Uint8Array`-backed
/// World-1 raw allocation (`alloc_raw_u8` / `alloc_raw_u8_zeroed`).
///
/// Permits numeric scalars (`u8..u64`, `i8..i64`, `f32`, `f64`, `char`), ZSTs, and byte
/// slices/arrays (`[u8]`, `[i8]`, `[u8; N]`, `[i8; N]`, e.g. `Global::allocate`'s `NonNull<[u8]>`
/// and static byte-table constants). Rejects `bool`, pointers/references/fn-ptrs, non-scalar
/// aggregates, non-byte arrays/slices, `i128`/`u128`, `str`, and trait objects.
pub(super) fn ty_is_numeric_raw_u8_pointee(table: &TypeTable, ty: TypeId) -> bool {
    let p = table.peeled(ty);
    if table.is_zst(p) {
        return true;
    }
    match table.get(p).map(|d| &d.kind) {
        Some(
            TypeKind::Char
            | TypeKind::Float(FloatWidth::F32 | FloatWidth::F64)
            | TypeKind::Integer {
                width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32 | IntWidth::W64,
                ..
            },
        ) => !table.is_indirect(p),
        Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) => {
            is_byte_scalar_ty(table, *elem)
        }
        _ => false,
    }
}

/// Whether `tree` contains only numeric scalar / unit constants (e.g. null `0`, dangling alignment
/// constants `< 0x8000_0000`, `NonNull::dangling()`, `Option::None`) with no World-1 backing
/// object, static, slice, or byte-array allocation.
pub(super) fn const_tree_is_pure_scalar(tree: &ConstTree) -> bool {
    if let ConstTree::Scalar { bits, .. } = tree {
        return *bits < 0x8000_0000;
    }
    let mut stack = vec![tree];
    while let Some(cur) = stack.pop() {
        match cur {
            ConstTree::Scalar { .. } | ConstTree::Unit => {}
            ConstTree::Address(addr) if *addr < 0x8000_0000 => {}
            ConstTree::Aggregate(fields) | ConstTree::Variant { fields, .. } => {
                for field in fields {
                    stack.push(field);
                }
            }
            _ => return false,
        }
    }
    true
}

/// Collects all struct `DefinitionId`s embedded by value inside `ty` (including `ty` itself).
pub(super) fn collect_struct_defs_in_ty(
    table: &TypeTable,
    ty: TypeId,
    out: &mut BTreeSet<DefinitionId>,
) {
    let mut stack = vec![ty];
    let mut visited = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        let p = table.peeled(cur);
        if !visited.insert(p) {
            continue;
        }
        match table.get(p).map(|d| &d.kind) {
            Some(TypeKind::Adt { def, kind, .. }) => match kind {
                AdtKind::Struct { fields, .. } => {
                    out.insert(*def);
                    for f in fields {
                        stack.push(f.ty);
                    }
                }
                AdtKind::Union { fields, .. } => {
                    out.insert(*def);
                    for f in fields {
                        stack.push(f.ty);
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        for f in &v.fields {
                            stack.push(f.ty);
                        }
                    }
                }
                AdtKind::Opaque => {}
            },
            Some(TypeKind::Tuple(elems)) => stack.extend(elems.iter().copied()),
            Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                stack.push(*element);
            }
            Some(TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. }) => {
                stack.extend(upvars.iter().copied());
            }
            _ => {}
        }
    }
}

/// If `ty` (after transparent peeling) is a `TypeKind::Tuple` with **exact-one** pointer-carrying
/// element, returns that element's field index.
///
/// Single-pointer-field tuples (e.g. Rust's `FnOnce`/`FnMut`/`Fn` 1-arg call tuples `(&T,)`, or
/// `(*mut u8, usize)` pairs) carry their sole pointer equivalence class directly on the tuple SSA
/// value instead of merging unrelated call sites through a program-wide `PtrNode::AnonField`.
pub(super) fn single_ptr_field_tuple(
    table: &TypeTable,
    ty: TypeId,
    memo: &mut BTreeMap<TypeId, bool>,
) -> Option<u32> {
    let p = table.peeled(ty);
    let TypeKind::Tuple(elems) = &table.get(p)?.kind else {
        return None;
    };
    let mut found: Option<u32> = None;
    for (idx, &elem) in elems.iter().enumerate() {
        if ty_may_carry_ptr(table, elem, memo) {
            if found.is_some() {
                return None;
            }
            found = Some(u32::try_from(idx).ok()?);
        }
    }
    found
}

/// Collects every canonical `AdtField`/`AnonField` node transitively contained in `ty` that carries
/// a pointer (used when `ty` crosses an opaque/transmute/union boundary).
pub(super) fn collect_contained_ptr_field_nodes(
    table: &TypeTable,
    ty: TypeId,
    memo: &mut BTreeMap<TypeId, bool>,
    out: &mut Vec<PtrNode>,
) {
    let mut stack = vec![ty];
    let mut visited = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        let p = table.peeled(cur);
        if !visited.insert(p) {
            continue;
        }
        match table.get(p).map(|d| &d.kind) {
            Some(TypeKind::Adt { def, kind, .. }) => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    let th = type_structural_hash(table, p);
                    for (idx, f) in fields.iter().enumerate() {
                        if ty_may_carry_ptr(table, f.ty, memo) {
                            out.push(PtrNode::AdtField {
                                def: *def,
                                type_hash: th,
                                variant: None,
                                field: idx as u32,
                            });
                            stack.push(f.ty);
                        }
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    let th = type_structural_hash(table, p);
                    for (vi, v) in variants.iter().enumerate() {
                        for (fi, f) in v.fields.iter().enumerate() {
                            if ty_may_carry_ptr(table, f.ty, memo) {
                                out.push(PtrNode::AdtField {
                                    def: *def,
                                    type_hash: th,
                                    variant: Some(vi as u32),
                                    field: fi as u32,
                                });
                                stack.push(f.ty);
                            }
                        }
                    }
                }
                AdtKind::Opaque => {}
            },
            Some(TypeKind::Tuple(elems)) => {
                if let Some(ptr_field) = single_ptr_field_tuple(table, p, memo) {
                    if let Some(&e) = elems.get(ptr_field as usize) {
                        stack.push(e);
                    }
                } else {
                    let th = type_structural_hash(table, p);
                    for (fi, &e) in elems.iter().enumerate() {
                        if ty_may_carry_ptr(table, e, memo) {
                            out.push(PtrNode::AnonField {
                                type_hash: th,
                                field: fi as u32,
                            });
                            stack.push(e);
                        }
                    }
                }
            }
            Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                if ty_may_carry_ptr(table, *element, memo) {
                    out.push(PtrNode::AnonField {
                        type_hash: type_structural_hash(table, p),
                        field: 0,
                    });
                    stack.push(*element);
                }
            }
            Some(TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. }) => {
                let th = type_structural_hash(table, p);
                for (fi, &u) in upvars.iter().enumerate() {
                    if ty_may_carry_ptr(table, u, memo) {
                        out.push(PtrNode::AnonField {
                            type_hash: th,
                            field: fi as u32,
                        });
                        stack.push(u);
                    }
                }
            }
            _ => {}
        }
    }
}

pub(super) fn field_node_for_type(
    table: &TypeTable,
    base_ty: TypeId,
    variant: Option<u32>,
    field: u32,
) -> Option<PtrNode> {
    let p = table.peeled(base_ty);
    match table.get(p).map(|d| &d.kind) {
        Some(TypeKind::Adt { def, kind, .. }) => {
            let v = match kind {
                AdtKind::Enum { .. } => variant,
                AdtKind::Struct { .. } | AdtKind::Union { .. } | AdtKind::Opaque => None,
            };
            Some(PtrNode::AdtField {
                def: *def,
                type_hash: type_structural_hash(table, p),
                variant: v,
                field,
            })
        }
        Some(
            TypeKind::Tuple(_)
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Coroutine(_),
        ) => Some(PtrNode::AnonField {
            type_hash: type_structural_hash(table, p),
            field,
        }),
        Some(TypeKind::Array { .. } | TypeKind::Slice(_)) => Some(PtrNode::AnonField {
            type_hash: type_structural_hash(table, p),
            field: 0,
        }),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RawAllocOpKind {
    Alloc,
    AllocZeroed,
    Realloc,
    Dealloc,
}

/// Recognizes leaf raw allocator shims (`__rust_alloc*` / `__rg_alloc*` / `alloc*` / `w2_alloc*`),
/// matching `lower/js/call/mod.rs::try_specialized_raw_alloc_helper` 1:1 (including exact arity).
///
/// Rust wrapper functions with JIR bodies (`alloc::alloc::alloc`, `Global::alloc_impl`, etc.) are
/// intentionally NOT matched here so callers link normally through `FnParam`/`FnRet` to the
/// wrapper's inner leaf allocator site (keeping Stage 1, witness verification, and Phase C identical).
pub(super) fn classify_raw_alloc_call(
    callee: &RCallee,
    interns: &Interns,
    arg_count: usize,
) -> Option<RawAllocOpKind> {
    let classify_by_name = |s: &str| {
        if s.contains("dealloc") {
            RawAllocOpKind::Dealloc
        } else if s.contains("realloc") {
            RawAllocOpKind::Realloc
        } else if s.contains("zeroed") {
            RawAllocOpKind::AllocZeroed
        } else {
            RawAllocOpKind::Alloc
        }
    };
    let classify_sym = |sym: &str| match sym {
        "__rust_alloc" | "__rg_alloc" | "alloc" | "w2_alloc" => Some(RawAllocOpKind::Alloc),
        "__rust_alloc_zeroed" | "__rg_alloc_zeroed" | "alloc_zeroed" | "w2_alloc_zeroed" => {
            Some(RawAllocOpKind::AllocZeroed)
        }
        "__rust_realloc" | "__rg_realloc" | "realloc" | "w2_realloc" => {
            Some(RawAllocOpKind::Realloc)
        }
        "__rust_dealloc" | "__rg_dealloc" | "dealloc" | "w2_dealloc" => {
            Some(RawAllocOpKind::Dealloc)
        }
        _ if is_raw_alloc_shim_name(sym) => Some(classify_by_name(sym)),
        _ => None,
    };
    let kind = match callee {
        RCallee::Foreign { symbol, .. } => interns.str(*symbol).and_then(classify_sym),
        RCallee::Runtime { member, .. } => interns.str(*member).and_then(classify_sym),
        RCallee::Direct { link_name, .. } => interns.str(*link_name).and_then(classify_sym),
        RCallee::Indirect { .. } | RCallee::Virtual { .. } | RCallee::Nop => None,
    }?;
    let expected_arity = match kind {
        RawAllocOpKind::Alloc | RawAllocOpKind::AllocZeroed => 2,
        RawAllocOpKind::Realloc => 4,
        RawAllocOpKind::Dealloc => 3,
    };
    (arg_count == expected_arity).then_some(kind)
}

fn const_u64(func: &Func, v: ValueId) -> Option<u64> {
    for block in &func.blocks {
        for op in block.all_ops() {
            if op.result == Some(v) {
                if let OpKind::Const(ConstTree::Scalar { bits, .. }) = &op.kind {
                    return u64::try_from(*bits).ok();
                }
                return None;
            }
        }
    }
    None
}

fn is_byte_scalar_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Integer {
            width: IntWidth::W8,
            ..
        })
    )
}

fn is_wide_scalar_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(
            TypeKind::Integer {
                width: IntWidth::W16 | IntWidth::W32 | IntWidth::W64 | IntWidth::W128,
                ..
            } | TypeKind::Float(_)
                | TypeKind::Char
        )
    )
}

/// Local iterative union-find over a function's `ValueId`s + `CellId`s + canonical `PtrNode`s.
struct LocalUf {
    parent: Vec<u32>,
    flags: Vec<ComponentFlags>,
    nodes: Vec<Vec<PtrNode>>,
    structs: Vec<BTreeSet<DefinitionId>>,
    node_id: BTreeMap<PtrNode, u32>,
    val_base: u32,
    cell_base: u32,
}

impl LocalUf {
    fn new(num_vals: usize, num_cells: usize) -> Self {
        let total = num_vals + num_cells;
        Self {
            parent: (0..total as u32).collect(),
            flags: vec![ComponentFlags::default(); total],
            nodes: vec![Vec::new(); total],
            structs: vec![BTreeSet::new(); total],
            node_id: BTreeMap::new(),
            val_base: 0,
            cell_base: num_vals as u32,
        }
    }

    #[inline]
    fn val(&self, v: ValueId) -> u32 {
        self.val_base + v.index() as u32
    }

    #[inline]
    fn cell(&self, c: CellId) -> u32 {
        self.cell_base + c.index() as u32
    }

    fn canonical(&mut self, node: PtrNode) -> u32 {
        if let Some(&id) = self.node_id.get(&node) {
            return id;
        }
        let id = self.parent.len() as u32;
        self.parent.push(id);
        self.flags.push(ComponentFlags::default());
        self.nodes.push(vec![node]);
        self.structs.push(BTreeSet::new());
        self.node_id.insert(node, id);
        id
    }

    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            let gp = self.parent[p as usize];
            self.parent[x as usize] = gp;
            x = gp;
        }
        x
    }

    fn union(&mut self, a: u32, b: u32) -> u32 {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return ra;
        }
        let (keep, drop) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[drop as usize] = keep;
        let df = self.flags[drop as usize];
        self.flags[keep as usize].join_in_place(df);
        let dn = std::mem::take(&mut self.nodes[drop as usize]);
        self.nodes[keep as usize].extend(dn);
        let ds = std::mem::take(&mut self.structs[drop as usize]);
        self.structs[keep as usize].extend(ds);
        keep
    }

    fn add_flag(&mut self, x: u32, f: impl FnOnce(&mut ComponentFlags)) {
        let r = self.find(x);
        f(&mut self.flags[r as usize]);
    }

    fn add_struct(&mut self, x: u32, def: DefinitionId) {
        let r = self.find(x);
        self.structs[r as usize].insert(def);
    }

    fn link_node(&mut self, x: u32, node: PtrNode) {
        let nid = self.canonical(node);
        self.union(x, nid);
    }
}

/// Identifies what canonical/local slot a pointer value points INTO (for 1-level pointee tracking
/// of `&mut self.field` / `&mut local_cell` / `FnParam` without merging unrelated `&mut *mut u8`).
#[derive(Clone, Copy, Eq, PartialEq)]
enum PointeeTarget {
    LocalCell(CellId),
    LocalValue(ValueId),
    Node(PtrNode),
}

fn link_pointee_target(uf: &mut LocalUf, target: PointeeTarget, node: PtrNode) {
    match target {
        PointeeTarget::LocalCell(c) => uf.link_node(uf.cell(c), node),
        PointeeTarget::LocalValue(v) => uf.link_node(uf.val(v), node),
        PointeeTarget::Node(n) => {
            let a = uf.canonical(n);
            let b = uf.canonical(node);
            uf.union(a, b);
        }
    }
}

fn pointee_target_uf_id(uf: &mut LocalUf, target: PointeeTarget) -> u32 {
    match target {
        PointeeTarget::LocalCell(c) => uf.cell(c),
        PointeeTarget::LocalValue(v) => uf.val(v),
        PointeeTarget::Node(n) => uf.canonical(n),
    }
}

/// Resolves the [`PointeeTarget`] of a `BorrowView`/`RawView`, peeling any trailing `Proj::Field`
/// projections through single-pointer-field tuples so `&mut t.0` / `&mut (*p).0` maps to the
/// enclosing tuple's slot instead of a type-global `AnonField`.
fn resolve_borrow_pointee_target(
    func: &Func,
    table: &TypeTable,
    root: Root,
    path: &[Proj],
    pointee_targets: &BTreeMap<ValueId, PointeeTarget>,
    memo: &mut BTreeMap<TypeId, bool>,
) -> Option<PointeeTarget> {
    let root_ty = match root {
        Root::Value(v) => func.ty(v)?,
        Root::Cell(c) => func.cells.get(c)?.ty,
    };
    let mut step_parents: Vec<(TypeId, Option<u32>, TypeId)> = Vec::with_capacity(path.len());
    let mut cur_ty = root_ty;
    let mut cur_variant: Option<u32> = None;
    for proj in path {
        let parent_ty = cur_ty;
        let parent_variant = cur_variant;
        match proj {
            Proj::Deref => {
                cur_ty = value::pointee_of(table, cur_ty)?;
                cur_variant = None;
            }
            Proj::Downcast { variant } => {
                cur_variant = Some(*variant);
            }
            Proj::Field { ty, .. } => {
                cur_ty = *ty;
                cur_variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let p = table.peeled(cur_ty);
                cur_ty = match table.get(p).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
                cur_variant = None;
            }
            Proj::Subslice { .. } => {
                cur_variant = None;
            }
        }
        step_parents.push((parent_ty, parent_variant, cur_ty));
    }

    let mut end = path.len();
    while end > 0 {
        if let Proj::Field { field, .. } = path[end - 1] {
            let (base_ty, _, _) = step_parents[end - 1];
            if single_ptr_field_tuple(table, base_ty, memo) == Some(field) {
                end -= 1;
                continue;
            }
        }
        break;
    }

    if end == 0 {
        if !ty_may_carry_ptr(table, root_ty, memo) {
            return None;
        }
        return Some(match root {
            Root::Cell(c) => PointeeTarget::LocalCell(c),
            Root::Value(v) => PointeeTarget::LocalValue(v),
        });
    }

    let (base_ty, variant, after_ty) = step_parents[end - 1];
    match path[end - 1] {
        Proj::Field { field, .. } => {
            field_node_for_type(table, base_ty, variant, field).map(PointeeTarget::Node)
        }
        Proj::Deref => {
            if end == 1 {
                if let Root::Value(v) = root {
                    if let Some(&pt) = pointee_targets.get(&v) {
                        return Some(pt);
                    }
                }
            }
            if end < path.len() {
                return Some(PointeeTarget::Node(PtrNode::IndirectPointee {
                    pointee_hash: type_structural_hash(table, after_ty),
                }));
            }
            None
        }
        Proj::Index(_) | Proj::ConstantIndex { .. } if end < path.len() => {
            field_node_for_type(table, base_ty, None, 0).map(PointeeTarget::Node)
        }
        _ => None,
    }
}

/// Walks a single function once, populating `LocalUf` with all pointer edges and local flags.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single-pass exhaustive SSA pointer-equivalence extractor over every OpKind and RTerm variant"
)]
fn populate_local_uf<I: PtrItemLookup>(
    item_id: ItemId,
    func: &Func,
    interns: &Interns,
    items: &I,
    skip: &PtrSkipContext<'_>,
    memo: &mut BTreeMap<TypeId, bool>,
    uf: &mut LocalUf,
    param_nodes_aligned: bool,
    record_alloc_sites: &mut Vec<(RBlockId, u32, ValueId)>,
    stored_ptr_deps: &mut Vec<(u32, u32)>,
) {
    let table = &interns.types;
    let reached = reachable_blocks(func, table);

    // 1. Parameters: connect each parameter to `FnParam` (when pre-abi_flat / aligned) and record
    //    `ParamPointee` when the param points to a pointer-carrying type.
    let mut pointee_targets: BTreeMap<ValueId, PointeeTarget> = BTreeMap::new();
    for (pi, &param) in func.params().iter().enumerate() {
        let Some(ty) = func.ty(param) else { continue };
        if !ty_may_carry_ptr(table, ty, memo) {
            continue;
        }
        if is_u16_ptr_ty(table, ty) {
            uf.add_flag(uf.val(param), |f| f.touches_u16_ptr = true);
        }
        if param_nodes_aligned {
            if let Ok(idx) = u16::try_from(pi) {
                uf.link_node(
                    uf.val(param),
                    PtrNode::FnParam {
                        item: item_id,
                        param_idx: idx,
                    },
                );
                if let Some(pt) = value::pointee_of(table, ty) {
                    if ty_may_carry_ptr(table, pt, memo) {
                        pointee_targets.insert(
                            param,
                            PointeeTarget::Node(PtrNode::ParamPointee {
                                item: item_id,
                                param_idx: idx,
                            }),
                        );
                    }
                    let mut sdefs = BTreeSet::new();
                    collect_struct_defs_in_ty(table, pt, &mut sdefs);
                    for d in sdefs {
                        uf.add_struct(uf.val(param), d);
                    }
                }
            }
        }
    }

    // Helper: track pointee_target across `Call` (`RetPointee`), `BorrowView`/`RawView`, and
    // `Copy`/`Move`/`Cast` to fixpoint (peeling single-pointer-field tuple field borrows).
    for (bid, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&bid) {
            continue;
        }
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            if let OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } = &op.kind
            {
                if let RCallee::Direct {
                    item: callee_id, ..
                } = callee
                {
                    if !skip.call_is_intercepted(
                        semantic, callee, table, interns, items, args, op.result, func,
                    ) && classify_raw_alloc_call(callee, interns, args.len()).is_none()
                        && !matches!(semantic, CallSemantic::RawParts | CallSemantic::Host(_))
                    {
                        if let Some(pt) = func.ty(res).and_then(|t| value::pointee_of(table, t)) {
                            if ty_may_carry_ptr(table, pt, memo) {
                                pointee_targets.entry(res).or_insert(PointeeTarget::Node(
                                    PtrNode::RetPointee { item: *callee_id },
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    let mut pt_changed = true;
    while pt_changed {
        pt_changed = false;
        for (bid, block) in func.blocks.iter_enumerated() {
            if !reached.contains(&bid) {
                continue;
            }
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if pointee_targets.contains_key(&res) {
                    continue;
                }
                let found = match &op.kind {
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                        resolve_borrow_pointee_target(
                            func,
                            table,
                            *root,
                            path,
                            &pointee_targets,
                            memo,
                        )
                    }
                    OpKind::Copy(src) | OpKind::Move(src) => pointee_targets.get(src).copied(),
                    OpKind::Cast {
                        kind:
                            CastKind::PtrToPtr
                            | CastKind::PointerCoercion
                            | CastKind::Subtype
                            | CastKind::DynUpcast { .. },
                        v,
                        from,
                        to,
                    } if is_direct_ptr_or_ref(table, *from) && is_direct_ptr_or_ref(table, *to) => {
                        pointee_targets.get(v).copied()
                    }
                    _ => None,
                };
                if let Some(pt) = found {
                    pointee_targets.insert(res, pt);
                    pt_changed = true;
                }
            }
        }
    }

    // 2. Process every reachable block's ops and terminator edges.
    for (bid, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&bid) {
            continue;
        }
        for (op_idx, op) in block.all_ops().enumerate() {
            let op_idx_u32 = op_idx as u32;
            if let Some(res) = op.result {
                if let Some(rty) = func.ty(res) {
                    if is_u16_ptr_ty(table, rty) {
                        uf.add_flag(uf.val(res), |f| f.touches_u16_ptr = true);
                    }
                    if let Some(pt) = value::pointee_of(table, rty) {
                        let mut sdefs = BTreeSet::new();
                        collect_struct_defs_in_ty(table, pt, &mut sdefs);
                        for d in sdefs {
                            uf.add_struct(uf.val(res), d);
                        }
                    }
                }
            }
            match &op.kind {
                OpKind::Const(tree) => {
                    if let Some(res) = op.result {
                        let r = uf.val(res);
                        let res_is_ptr = func
                            .ty(res)
                            .is_some_and(|t| ty_may_carry_ptr(table, t, memo));
                        // Numeric scalar / unit pointer constants (null `0`, dangling alignment
                        // constants `< 0x8000_0000`, `NonNull::dangling()`) are plain numbers and
                        // do NOT force a World-1 backing source.
                        if res_is_ptr && !const_tree_is_pure_scalar(tree) {
                            uf.add_flag(r, |f| f.has_w1_source = true);
                        }
                        let _ = visit_const_tree_refs(tree, &mut |cref| {
                            match cref {
                                ConstTreeRef::Global(GlobalReference::Static(sref))
                                | ConstTreeRef::StaticAccess(sref) => {
                                    if let Some(name) = interns.str(sref.link_name) {
                                        let snode = PtrNode::Static {
                                            name_hash: static_name_hash(name),
                                        };
                                        uf.link_node(r, snode);
                                        uf.add_flag(r, |f| f.has_w1_source = true);
                                    }
                                }
                                ConstTreeRef::Global(GlobalReference::Function(fref)) => {
                                    if let Some(fname) = interns.str(fref.link_name) {
                                        if let Some((target_table, sig_args, sig_ret)) =
                                            items.fn_sig_by_name(fname, table)
                                        {
                                            connect_fn_sig_to_indirect_sig(
                                                fref.item,
                                                target_table,
                                                sig_args,
                                                sig_ret,
                                                uf,
                                            );
                                        }
                                    }
                                }
                                ConstTreeRef::Global(GlobalReference::Type(_))
                                | ConstTreeRef::Vtable(_) => {}
                            }
                            ControlFlow::<()>::Continue(())
                        });
                    }
                }
                OpKind::Copy(src) | OpKind::Move(src) => {
                    if let Some(res) = op.result {
                        let src_carries = func
                            .ty(*src)
                            .is_some_and(|t| ty_may_carry_ptr(table, t, memo));
                        if src_carries {
                            uf.union(uf.val(*src), uf.val(res));
                        }
                        if let Some(&pt) = pointee_targets.get(src) {
                            pointee_targets.insert(res, pt);
                        }
                    }
                }
                OpKind::Aggregate {
                    ty,
                    variant,
                    fields,
                    ..
                } => {
                    let peeled = table.peeled(*ty);
                    let is_raw_ptr_agg = matches!(
                        table.get(peeled).map(|d| &d.kind),
                        Some(TypeKind::RawPointer { .. })
                    );
                    if is_raw_ptr_agg {
                        if let (Some(&first), Some(res)) = (fields.first(), op.result) {
                            uf.union(uf.val(first), uf.val(res));
                            if let Some(rty) = func.ty(res) {
                                if !ty_is_thin_raw_ptr(table, rty) {
                                    uf.add_flag(uf.val(res), |f| f.has_unsupported_w2_op = true);
                                }
                                if let Some(pt) = value::pointee_of(table, rty) {
                                    if !ty_is_numeric_raw_u8_pointee(table, pt) {
                                        uf.add_flag(uf.val(res), |f| {
                                            f.has_non_numeric_raw_u8_pointee = true;
                                        });
                                    }
                                }
                            }
                        }
                    } else if let Some(ptr_field) = single_ptr_field_tuple(table, peeled, memo) {
                        if let (Some(&fv), Some(res)) = (fields.get(ptr_field as usize), op.result)
                        {
                            uf.union(uf.val(fv), uf.val(res));
                        }
                    } else {
                        let var_opt = match table.get(peeled).map(|d| &d.kind) {
                            Some(TypeKind::Adt {
                                kind: AdtKind::Enum { .. },
                                ..
                            }) => Some(*variant),
                            _ => None,
                        };
                        let is_union = matches!(
                            table.get(peeled).map(|d| &d.kind),
                            Some(TypeKind::Adt {
                                kind: AdtKind::Union { .. },
                                ..
                            })
                        );
                        for (fi, &fv) in fields.iter().enumerate() {
                            if func
                                .ty(fv)
                                .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                            {
                                if let Some(fnode) =
                                    field_node_for_type(table, peeled, var_opt, fi as u32)
                                {
                                    uf.link_node(uf.val(fv), fnode);
                                }
                                if is_union {
                                    if let Some(res) = op.result {
                                        uf.union(uf.val(fv), uf.val(res));
                                        uf.add_flag(uf.val(fv), |f| {
                                            f.has_unsupported_w2_op = true;
                                            f.has_non_numeric_raw_u8_pointee = true;
                                            f.byte_view =
                                                f.byte_view.join(ComponentByteView::RawByteDerefs);
                                            f.touches_raw_bytes = true;
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::Repeat { v, .. } => {
                    if let Some(res) = op.result {
                        if func
                            .ty(*v)
                            .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                        {
                            if let Some(rty) = func.ty(res) {
                                if let Some(fnode) = field_node_for_type(table, rty, None, 0) {
                                    uf.link_node(uf.val(*v), fnode);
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
                    if let Some(res) = op.result {
                        if func
                            .ty(res)
                            .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                        {
                            if let Some(bty) = func.ty(*base) {
                                if single_ptr_field_tuple(table, bty, memo) == Some(*field) {
                                    uf.union(uf.val(*base), uf.val(res));
                                } else if let Some(fnode) =
                                    field_node_for_type(table, bty, *variant, *field)
                                {
                                    uf.link_node(uf.val(res), fnode);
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
                } => {
                    if func
                        .ty(*v)
                        .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                    {
                        if let Some(bty) = func.ty(*base) {
                            if single_ptr_field_tuple(table, bty, memo) == Some(*field) {
                                uf.union(uf.val(*base), uf.val(*v));
                            } else if let Some(fnode) =
                                field_node_for_type(table, bty, *variant, *field)
                            {
                                uf.link_node(uf.val(*v), fnode);
                            }
                        }
                    }
                }
                OpKind::CellLoad(cell) => {
                    if let Some(res) = op.result {
                        if func
                            .ty(res)
                            .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                        {
                            uf.union(uf.cell(*cell), uf.val(res));
                        }
                    }
                }
                OpKind::CellStore { cell, v } => {
                    if func
                        .ty(*v)
                        .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                    {
                        uf.union(uf.cell(*cell), uf.val(*v));
                    }
                }
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                    let is_borrow = matches!(op.kind, OpKind::BorrowView { .. });
                    if let Some(res) = op.result {
                        let r = uf.val(res);
                        let has_deref = path.iter().any(|p| matches!(p, Proj::Deref));
                        match root {
                            Root::Value(v) => {
                                if has_deref {
                                    uf.union(uf.val(*v), r);
                                    if is_borrow || path.len() > 1 {
                                        uf.add_flag(r, |f| f.has_unsupported_w2_op = true);
                                    }
                                    if path.len() > 1 {
                                        uf.add_flag(r, |f| f.has_non_numeric_raw_u8_pointee = true);
                                    }
                                    if let Some(vty) = func.ty(*v) {
                                        if let Some(pt) = value::pointee_of(table, vty) {
                                            let mut sdefs = BTreeSet::new();
                                            collect_struct_defs_in_ty(table, pt, &mut sdefs);
                                            for d in sdefs {
                                                uf.add_struct(r, d);
                                            }
                                        }
                                    }
                                } else {
                                    // Taking the address of a stack aggregate value -> World 1.
                                    uf.add_flag(r, |f| f.has_w1_source = true);
                                    if let Some(vty) = func.ty(*v) {
                                        let mut sdefs = BTreeSet::new();
                                        collect_struct_defs_in_ty(table, vty, &mut sdefs);
                                        for d in sdefs {
                                            uf.add_struct(r, d);
                                        }
                                    }
                                }
                            }
                            Root::Cell(c) => {
                                if has_deref {
                                    uf.union(uf.cell(*c), r);
                                    if is_borrow || path.len() > 1 {
                                        uf.add_flag(r, |f| f.has_unsupported_w2_op = true);
                                    }
                                    if path.len() > 1 {
                                        uf.add_flag(r, |f| f.has_non_numeric_raw_u8_pointee = true);
                                    }
                                } else {
                                    uf.add_flag(r, |f| f.has_w1_source = true);
                                    if let Some(cty) = func.cells.get(*c).map(|cd| cd.ty) {
                                        let mut sdefs = BTreeSet::new();
                                        collect_struct_defs_in_ty(table, cty, &mut sdefs);
                                        for d in sdefs {
                                            uf.add_struct(r, d);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::SliceView { ptr, .. } => {
                    if let Some(res) = op.result {
                        uf.union(uf.val(*ptr), uf.val(res));
                        // Constructing a fat slice over World-2 memory is unsupported for pure W2
                        // (needs W1 slice carrier).
                        uf.add_flag(uf.val(res), |f| f.has_unsupported_w2_op = true);
                        if let Some(rty) = func.ty(res) {
                            if let Some(pt) = value::pointee_of(table, rty) {
                                if !ty_is_numeric_raw_u8_pointee(table, pt) {
                                    uf.add_flag(uf.val(res), |f| {
                                        f.has_non_numeric_raw_u8_pointee = true;
                                    });
                                }
                            }
                        }
                    }
                }
                OpKind::Deref(ptr) => {
                    let p = uf.val(*ptr);
                    if let Some(res) = op.result {
                        if let Some(rty) = func.ty(res) {
                            if !ty_is_linear_storable_pointee(table, rty) {
                                uf.add_flag(p, |f| f.has_non_linear_pointee = true);
                            }
                            if !ty_is_numeric_raw_u8_pointee(table, rty) {
                                uf.add_flag(p, |f| f.has_non_numeric_raw_u8_pointee = true);
                            }
                            if is_byte_scalar_ty(table, rty) {
                                uf.add_flag(p, |f| f.has_byte_deref = true);
                            }
                            if ty_is_thin_raw_ptr(table, rty) {
                                stored_ptr_deps.push((p, uf.val(res)));
                            }
                            if ty_may_carry_ptr(table, rty, memo) {
                                connect_deref_contents(uf, table, *ptr, res, rty, &pointee_targets);
                            }
                        }
                    }
                }
                OpKind::StoreThrough { ptr, v } => {
                    let p = uf.val(*ptr);
                    if let Some(vty) = func.ty(*v) {
                        if !ty_is_linear_storable_pointee(table, vty) {
                            uf.add_flag(p, |f| f.has_non_linear_pointee = true);
                        }
                        if !ty_is_numeric_raw_u8_pointee(table, vty) {
                            uf.add_flag(p, |f| f.has_non_numeric_raw_u8_pointee = true);
                        }
                        if is_byte_scalar_ty(table, vty) {
                            uf.add_flag(p, |f| f.has_byte_deref = true);
                        }
                        if ty_is_thin_raw_ptr(table, vty) {
                            stored_ptr_deps.push((p, uf.val(*v)));
                        }
                        if ty_may_carry_ptr(table, vty, memo) {
                            connect_deref_contents(uf, table, *ptr, *v, vty, &pointee_targets);
                        }
                    }
                }
                OpKind::Binary { op: bop, l, r, .. } => {
                    match bop {
                        BinaryOp::Offset => {
                            if let Some(res) = op.result {
                                uf.union(uf.val(*l), uf.val(res));
                            }
                        }
                        BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
                            // Bitwise masking on exposed pointer ints is handled via `IntToPtr`;
                            // if a pointer itself appears in a binary op, preserve flow.
                            if let Some(res) = op.result {
                                if func.ty(*l).is_some_and(|t| is_direct_ptr_or_ref(table, t)) {
                                    uf.union(uf.val(*l), uf.val(res));
                                    uf.add_flag(uf.val(*l), |f| f.has_w2_demand = true);
                                }
                                if func.ty(*r).is_some_and(|t| is_direct_ptr_or_ref(table, t)) {
                                    uf.union(uf.val(*r), uf.val(res));
                                    uf.add_flag(uf.val(*r), |f| f.has_w2_demand = true);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                OpKind::Cast { kind, v, from, to } => {
                    let Some(res) = op.result else { continue };
                    let from_ptr = is_direct_ptr_or_ref(table, *from);
                    let to_ptr = is_direct_ptr_or_ref(table, *to);
                    match kind {
                        CastKind::PointerWithExposedProvenance => {
                            uf.add_flag(uf.val(res), |f| {
                                f.has_int_to_ptr = true;
                                f.has_w2_demand = true;
                                f.touches_raw_bytes = true;
                                f.has_unsupported_w2_op = true;
                            });
                        }
                        CastKind::PointerExposeProvenance => {
                            if from_ptr {
                                uf.add_flag(uf.val(*v), |f| {
                                    f.has_w2_demand = true;
                                });
                            }
                        }
                        CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Subtype
                        | CastKind::DynUpcast { .. } => {
                            if from_ptr && to_ptr {
                                uf.union(uf.val(*v), uf.val(res));
                                if let Some(&pt) = pointee_targets.get(v) {
                                    pointee_targets.insert(res, pt);
                                }
                                classify_ptr_cast_hazards(table, *from, *to, uf, uf.val(res));
                            } else if to_ptr && ty_may_carry_ptr(table, *from, memo) {
                                uf.union(uf.val(*v), uf.val(res));
                            } else if matches!(kind, CastKind::PointerCoercion) {
                                // `ClosureFnPointer` / `ReifyFnPointer`: connect fn item to `IndirectSig`.
                                connect_coerced_fn_to_indirect_sig(table, *from, items, uf);
                            }
                        }
                        CastKind::FnPtrToPtr => {
                            uf.add_flag(uf.val(res), |f| {
                                f.has_w1_source = true;
                                f.has_unsupported_w2_op = true;
                            });
                        }
                        CastKind::Transmute => {
                            let from_carries = ty_may_carry_ptr(table, *from, memo);
                            let to_carries = ty_may_carry_ptr(table, *to, memo);
                            if from_ptr && to_ptr {
                                uf.union(uf.val(*v), uf.val(res));
                                classify_ptr_cast_hazards(table, *from, *to, uf, uf.val(res));
                            } else if !from_carries && to_carries {
                                // Integer / bit-pattern transmuted into a pointer!
                                uf.add_flag(uf.val(res), |f| {
                                    f.has_int_to_ptr = true;
                                    f.has_w2_demand = true;
                                    f.touches_raw_bytes = true;
                                    f.has_unsupported_w2_op = true;
                                });
                                let mut fields = Vec::new();
                                collect_contained_ptr_field_nodes(table, *to, memo, &mut fields);
                                for fnod in fields {
                                    uf.link_node(uf.val(res), fnod);
                                }
                            } else if from_carries && to_carries {
                                uf.union(uf.val(*v), uf.val(res));
                                let mut fields = Vec::new();
                                collect_contained_ptr_field_nodes(table, *from, memo, &mut fields);
                                collect_contained_ptr_field_nodes(table, *to, memo, &mut fields);
                                for fnod in fields {
                                    uf.link_node(uf.val(res), fnod);
                                }
                                if table.peeled(*from) != table.peeled(*to) {
                                    uf.add_flag(uf.val(res), |f| {
                                        f.has_unsupported_w2_op = true;
                                        f.has_non_numeric_raw_u8_pointee = true;
                                        f.byte_view =
                                            f.byte_view.join(ComponentByteView::RawByteDerefs);
                                        f.touches_raw_bytes = true;
                                    });
                                }
                            }
                        }
                        CastKind::IntToInt
                        | CastKind::FloatToInt
                        | CastKind::FloatToFloat
                        | CastKind::IntToFloat => {}
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    // 1. Intercepted Tier-A / native stdlib calls (Box, RawVec, Vec, String, Rc):
                    //    modeled as pure World-1 managed sources without dragging in raw-alloc
                    //    fallback bodies!
                    if skip.call_is_intercepted(
                        semantic, callee, table, interns, items, args, op.result, func,
                    ) {
                        if let Some(res) = op.result {
                            if func
                                .ty(res)
                                .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                            {
                                uf.add_flag(uf.val(res), |f| f.has_w1_source = true);
                                // For slice/ptr-returning methods on a Vec/String/Box receiver,
                                // tie the returned pointer to the receiver's field/value if ptr.
                                if let Some(&a0) = args.first() {
                                    if func.ty(a0).is_some_and(|t| is_direct_ptr_or_ref(table, t))
                                        && func
                                            .ty(res)
                                            .is_some_and(|t| is_direct_ptr_or_ref(table, t))
                                    {
                                        uf.add_flag(uf.val(a0), |f| f.has_w1_source = true);
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    // 2. Direct raw allocator calls (`__rust_alloc`, `__rust_alloc_zeroed`,
                    //    `__rust_realloc`, `__rust_dealloc`).
                    if let Some(alloc_kind) = classify_raw_alloc_call(callee, interns, args.len()) {
                        let site_node = PtrNode::AllocSite {
                            item: item_id,
                            block: bid.index() as u32,
                            op_idx: op_idx_u32,
                        };
                        match alloc_kind {
                            RawAllocOpKind::Alloc | RawAllocOpKind::AllocZeroed => {
                                if let Some(res) = op.result {
                                    let r = uf.val(res);
                                    uf.link_node(r, site_node);
                                    record_alloc_sites.push((bid, op_idx_u32, res));
                                    let over_aligned = args
                                        .get(1)
                                        .and_then(|&a| const_u64(func, a))
                                        .is_some_and(|align| align > 16);
                                    uf.add_flag(r, |f| {
                                        f.may_be_raw_alloc = true;
                                        f.has_blk_raw_alloc = true;
                                        f.touches_raw_bytes = true;
                                        f.byte_view =
                                            f.byte_view.join(ComponentByteView::RawByteDerefs);
                                        if over_aligned {
                                            f.has_w2_demand = true;
                                        }
                                    });
                                }
                            }
                            RawAllocOpKind::Realloc => {
                                if let Some(&p_arg) = args.first() {
                                    uf.link_node(uf.val(p_arg), site_node);
                                    if let Some(res) = op.result {
                                        uf.union(uf.val(p_arg), uf.val(res));
                                        record_alloc_sites.push((bid, op_idx_u32, res));
                                    }
                                    let over_aligned = args
                                        .get(2)
                                        .and_then(|&a| const_u64(func, a))
                                        .is_some_and(|align| align > 16);
                                    uf.add_flag(uf.val(p_arg), |f| {
                                        f.may_be_raw_alloc = true;
                                        f.has_blk_raw_alloc = true;
                                        f.touches_raw_bytes = true;
                                        f.byte_view =
                                            f.byte_view.join(ComponentByteView::RawByteDerefs);
                                        if over_aligned {
                                            f.has_w2_demand = true;
                                        }
                                    });
                                }
                            }
                            RawAllocOpKind::Dealloc => {
                                if let Some(&p_arg) = args.first() {
                                    uf.link_node(uf.val(p_arg), site_node);
                                    record_alloc_sites.push((bid, op_idx_u32, p_arg));
                                }
                            }
                        }
                        continue;
                    }

                    // 3. `CallSemantic::RawParts`: `from_raw_parts` / `slice_from_raw_parts`.
                    if matches!(semantic, CallSemantic::RawParts) {
                        if let (Some(&a0), Some(res)) = (args.first(), op.result) {
                            uf.union(uf.val(a0), uf.val(res));
                            uf.add_flag(uf.val(res), |f| f.has_unsupported_w2_op = true);
                            if let Some(pt) = func.ty(res).and_then(|t| value::pointee_of(table, t))
                            {
                                if !ty_is_numeric_raw_u8_pointee(table, pt) {
                                    uf.add_flag(uf.val(res), |f| {
                                        f.has_non_numeric_raw_u8_pointee = true;
                                    });
                                }
                            }
                        }
                        continue;
                    }

                    // 4. `CallSemantic::Host`: opaque JS interop boundary.
                    if matches!(semantic, CallSemantic::Host(_)) {
                        taint_call_opaque(uf, table, func, args, op.result, memo);
                        continue;
                    }

                    // 5. Ordinary calls by `RCallee`.
                    match callee {
                        RCallee::Direct {
                            item: callee_id, ..
                        } => {
                            for (ai, &arg) in args.iter().enumerate() {
                                let Some(aty) = func.ty(arg) else { continue };
                                if !ty_may_carry_ptr(table, aty, memo) {
                                    continue;
                                }
                                if let Ok(idx) = u16::try_from(ai) {
                                    uf.link_node(
                                        uf.val(arg),
                                        PtrNode::FnParam {
                                            item: *callee_id,
                                            param_idx: idx,
                                        },
                                    );
                                    if let Some(&pt) = pointee_targets.get(&arg) {
                                        let pnode = PtrNode::ParamPointee {
                                            item: *callee_id,
                                            param_idx: idx,
                                        };
                                        link_pointee_target(uf, pt, pnode);
                                    }
                                }
                            }
                            if let Some(res) = op.result {
                                if func
                                    .ty(res)
                                    .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                                {
                                    uf.link_node(uf.val(res), PtrNode::FnRet { item: *callee_id });
                                    if let Some(pt) =
                                        func.ty(res).and_then(|t| value::pointee_of(table, t))
                                    {
                                        if ty_may_carry_ptr(table, pt, memo) {
                                            pointee_targets.insert(
                                                res,
                                                PointeeTarget::Node(PtrNode::RetPointee {
                                                    item: *callee_id,
                                                }),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        RCallee::Indirect { signature, .. } => {
                            let sig_hash =
                                match table.get(table.peeled(*signature)).map(|d| &d.kind) {
                                    Some(TypeKind::FnPtr { sig } | TypeKind::FnDef { sig, .. }) => {
                                        interns.sig(*sig).map(|s| sig_structural_hash(table, s))
                                    }
                                    _ => None,
                                };
                            if let Some(sh) = sig_hash {
                                for (ai, &arg) in args.iter().enumerate() {
                                    if func
                                        .ty(arg)
                                        .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                                    {
                                        if let Ok(idx) = u16::try_from(ai) {
                                            uf.link_node(
                                                uf.val(arg),
                                                PtrNode::IndirectSig {
                                                    sig_hash: sh,
                                                    slot: IndirectSlot::Param(idx),
                                                },
                                            );
                                        }
                                        uf.add_flag(uf.val(arg), |f| {
                                            f.has_w1_source = true;
                                            f.has_unsupported_w2_op = true;
                                        });
                                    }
                                }
                                if let Some(res) = op.result {
                                    if func
                                        .ty(res)
                                        .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                                    {
                                        uf.link_node(
                                            uf.val(res),
                                            PtrNode::IndirectSig {
                                                sig_hash: sh,
                                                slot: IndirectSlot::Ret,
                                            },
                                        );
                                        uf.add_flag(uf.val(res), |f| {
                                            f.has_w1_source = true;
                                            f.has_unsupported_w2_op = true;
                                        });
                                    }
                                }
                            } else {
                                taint_call_opaque(uf, table, func, args, op.result, memo);
                            }
                        }
                        RCallee::Virtual { slot, receiver } => {
                            let trait_def =
                                match table.get(table.peeled(*receiver)).map(|d| &d.kind) {
                                    Some(TypeKind::Dynamic { principal, .. }) => *principal,
                                    _ => None,
                                };
                            for (ai, &arg) in args.iter().enumerate() {
                                if func
                                    .ty(arg)
                                    .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                                {
                                    if let Ok(idx) = u16::try_from(ai) {
                                        uf.link_node(
                                            uf.val(arg),
                                            PtrNode::DynVtableSlot {
                                                trait_def,
                                                vtable_slot: *slot,
                                                slot: IndirectSlot::Param(idx),
                                            },
                                        );
                                    }
                                    uf.add_flag(uf.val(arg), |f| {
                                        f.has_w1_source = true;
                                        f.has_unsupported_w2_op = true;
                                    });
                                }
                            }
                            if let Some(res) = op.result {
                                if func
                                    .ty(res)
                                    .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                                {
                                    uf.link_node(
                                        uf.val(res),
                                        PtrNode::DynVtableSlot {
                                            trait_def,
                                            vtable_slot: *slot,
                                            slot: IndirectSlot::Ret,
                                        },
                                    );
                                    uf.add_flag(uf.val(res), |f| {
                                        f.has_w1_source = true;
                                        f.has_unsupported_w2_op = true;
                                    });
                                }
                            }
                        }
                        RCallee::Foreign { .. } | RCallee::Runtime { .. } => {
                            taint_call_opaque(uf, table, func, args, op.result, memo);
                        }
                        RCallee::Nop => {}
                    }
                }
                OpKind::Intrinsic {
                    name,
                    args,
                    fallback,
                    ..
                } => {
                    let iname = interns.str(*name).unwrap_or("");
                    match iname {
                        "arith_offset" | "offset" => {
                            if let (Some(&p), Some(res)) = (args.first(), op.result) {
                                uf.union(uf.val(p), uf.val(res));
                            }
                        }
                        "ptr_offset_from" | "ptr_offset_from_unsigned" => {
                            if let (Some(&a), Some(&b)) = (args.first(), args.get(1)) {
                                uf.union(uf.val(a), uf.val(b));
                            }
                        }
                        "ptr_mask" => {
                            if let (Some(&p), Some(res)) = (args.first(), op.result) {
                                uf.union(uf.val(p), uf.val(res));
                                uf.add_flag(uf.val(p), |f| f.has_w2_demand = true);
                            }
                        }
                        "read_via_copy" => {
                            if let (Some(&ptr), Some(res)) = (args.first(), op.result) {
                                let p = uf.val(ptr);
                                if let Some(rty) = func.ty(res) {
                                    if !ty_is_linear_storable_pointee(table, rty) {
                                        uf.add_flag(p, |f| f.has_non_linear_pointee = true);
                                    }
                                    if !ty_is_numeric_raw_u8_pointee(table, rty) {
                                        uf.add_flag(p, |f| f.has_non_numeric_raw_u8_pointee = true);
                                    }
                                    if is_byte_scalar_ty(table, rty) {
                                        uf.add_flag(p, |f| f.has_byte_deref = true);
                                    }
                                    if ty_is_thin_raw_ptr(table, rty) {
                                        stored_ptr_deps.push((p, uf.val(res)));
                                    }
                                    if ty_may_carry_ptr(table, rty, memo) {
                                        connect_deref_contents(
                                            uf,
                                            table,
                                            ptr,
                                            res,
                                            rty,
                                            &pointee_targets,
                                        );
                                    }
                                }
                            }
                        }
                        "write_via_move" => {
                            if let (Some(&ptr), Some(&val)) = (args.first(), args.get(1)) {
                                let p = uf.val(ptr);
                                if let Some(vty) = func.ty(val) {
                                    if !ty_is_linear_storable_pointee(table, vty) {
                                        uf.add_flag(p, |f| f.has_non_linear_pointee = true);
                                    }
                                    if !ty_is_numeric_raw_u8_pointee(table, vty) {
                                        uf.add_flag(p, |f| f.has_non_numeric_raw_u8_pointee = true);
                                    }
                                    if is_byte_scalar_ty(table, vty) {
                                        uf.add_flag(p, |f| f.has_byte_deref = true);
                                    }
                                    if ty_is_thin_raw_ptr(table, vty) {
                                        stored_ptr_deps.push((p, uf.val(val)));
                                    }
                                    if ty_may_carry_ptr(table, vty, memo) {
                                        connect_deref_contents(
                                            uf,
                                            table,
                                            ptr,
                                            val,
                                            vty,
                                            &pointee_targets,
                                        );
                                    }
                                }
                            }
                        }
                        "black_box" | "likely" | "unlikely" | "rustc_peek" => {
                            if let (Some(&src), Some(res)) = (args.first(), op.result) {
                                if func
                                    .ty(src)
                                    .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                                {
                                    uf.union(uf.val(src), uf.val(res));
                                }
                            }
                        }
                        "select_unpredictable" => {
                            if let (Some(&t_val), Some(&f_val), Some(res)) =
                                (args.get(1), args.get(2), op.result)
                            {
                                if func
                                    .ty(res)
                                    .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                                {
                                    uf.union(uf.val(t_val), uf.val(res));
                                    uf.union(uf.val(f_val), uf.val(res));
                                }
                            }
                        }
                        "forget"
                        | "assume"
                        | "cold_path"
                        | "prefetch_read_data"
                        | "prefetch_write_data"
                        | "prefetch_read_instruction"
                        | "prefetch_write_instruction" => {}
                        "copy" | "copy_nonoverlapping" => {
                            if let (Some(&src), Some(&dst)) = (args.first(), args.get(1)) {
                                uf.union(uf.val(src), uf.val(dst));
                                if let Some(sty) =
                                    func.ty(src).and_then(|t| value::pointee_of(table, t))
                                {
                                    if !ty_is_linear_storable_pointee(table, sty) {
                                        uf.add_flag(uf.val(src), |f| {
                                            f.has_non_linear_pointee = true;
                                        });
                                    }
                                    if !ty_is_numeric_raw_u8_pointee(table, sty) {
                                        uf.add_flag(uf.val(src), |f| {
                                            f.has_non_numeric_raw_u8_pointee = true;
                                        });
                                    }
                                    if ty_may_carry_ptr(table, sty, memo) {
                                        let mut fields = Vec::new();
                                        collect_contained_ptr_field_nodes(
                                            table,
                                            sty,
                                            memo,
                                            &mut fields,
                                        );
                                        for fnod in fields {
                                            uf.link_node(uf.val(src), fnod);
                                        }
                                        let fallback = PtrNode::IndirectPointee {
                                            pointee_hash: type_structural_hash(table, sty),
                                        };
                                        let s_id = match pointee_targets.get(&src).copied() {
                                            Some(pt) => pointee_target_uf_id(uf, pt),
                                            None => uf.canonical(fallback),
                                        };
                                        let d_id = match pointee_targets.get(&dst).copied() {
                                            Some(pt) => pointee_target_uf_id(uf, pt),
                                            None => uf.canonical(fallback),
                                        };
                                        uf.union(s_id, d_id);
                                    }
                                }
                            }
                        }
                        "typed_swap_nonoverlapping" => {
                            if let (Some(&src), Some(&dst)) = (args.first(), args.get(1)) {
                                uf.union(uf.val(src), uf.val(dst));
                                // Lowered via World-1 `deref_read`/`deref_write` in `lower/js/intrinsics/mem.rs`.
                                uf.add_flag(uf.val(src), |f| {
                                    f.has_unsupported_w2_op = true;
                                });
                                if let Some(sty) =
                                    func.ty(src).and_then(|t| value::pointee_of(table, t))
                                {
                                    if !ty_is_linear_storable_pointee(table, sty) {
                                        uf.add_flag(uf.val(src), |f| {
                                            f.has_non_linear_pointee = true;
                                        });
                                    }
                                    if !ty_is_numeric_raw_u8_pointee(table, sty) {
                                        uf.add_flag(uf.val(src), |f| {
                                            f.has_non_numeric_raw_u8_pointee = true;
                                        });
                                    }
                                    // Connect the swapped pointees directly without conflating
                                    // the outer `*mut T` with pointer fields stored inside `T`.
                                    if ty_may_carry_ptr(table, sty, memo) {
                                        let fallback = PtrNode::IndirectPointee {
                                            pointee_hash: type_structural_hash(table, sty),
                                        };
                                        let s_id = match pointee_targets.get(&src).copied() {
                                            Some(pt) => pointee_target_uf_id(uf, pt),
                                            None => uf.canonical(fallback),
                                        };
                                        let d_id = match pointee_targets.get(&dst).copied() {
                                            Some(pt) => pointee_target_uf_id(uf, pt),
                                            None => uf.canonical(fallback),
                                        };
                                        uf.union(s_id, d_id);
                                    }
                                }
                            }
                        }
                        "write_bytes" => {
                            if let Some(&dst) = args.first() {
                                if let Some(dty) =
                                    func.ty(dst).and_then(|t| value::pointee_of(table, t))
                                {
                                    if !ty_is_linear_storable_pointee(table, dty) {
                                        uf.add_flag(uf.val(dst), |f| {
                                            f.has_non_linear_pointee = true;
                                        });
                                    }
                                    if !ty_is_numeric_raw_u8_pointee(table, dty) {
                                        uf.add_flag(uf.val(dst), |f| {
                                            f.has_non_numeric_raw_u8_pointee = true;
                                        });
                                    }
                                }
                            }
                        }
                        "compare_bytes" => {
                            if let (Some(&a), Some(&b)) = (args.first(), args.get(1)) {
                                uf.union(uf.val(a), uf.val(b));
                            }
                        }
                        "transmute" | "transmute_unchecked" => {
                            if let (Some(&src), Some(res)) = (args.first(), op.result) {
                                if let (Some(from), Some(to)) = (func.ty(src), func.ty(res)) {
                                    let from_ptr = is_direct_ptr_or_ref(table, from);
                                    let to_ptr = is_direct_ptr_or_ref(table, to);
                                    let from_carries = ty_may_carry_ptr(table, from, memo);
                                    let to_carries = ty_may_carry_ptr(table, to, memo);
                                    if from_ptr && to_ptr {
                                        uf.union(uf.val(src), uf.val(res));
                                        classify_ptr_cast_hazards(table, from, to, uf, uf.val(res));
                                    } else if !from_carries && to_carries {
                                        uf.add_flag(uf.val(res), |f| {
                                            f.has_int_to_ptr = true;
                                            f.has_w2_demand = true;
                                            f.touches_raw_bytes = true;
                                            f.has_unsupported_w2_op = true;
                                        });
                                        let mut fields = Vec::new();
                                        collect_contained_ptr_field_nodes(
                                            table,
                                            to,
                                            memo,
                                            &mut fields,
                                        );
                                        for fnod in fields {
                                            uf.link_node(uf.val(res), fnod);
                                        }
                                    } else if from_carries && to_carries {
                                        uf.union(uf.val(src), uf.val(res));
                                        let mut fields = Vec::new();
                                        collect_contained_ptr_field_nodes(
                                            table,
                                            from,
                                            memo,
                                            &mut fields,
                                        );
                                        collect_contained_ptr_field_nodes(
                                            table,
                                            to,
                                            memo,
                                            &mut fields,
                                        );
                                        for fnod in fields {
                                            uf.link_node(uf.val(res), fnod);
                                        }
                                        if table.peeled(from) != table.peeled(to) {
                                            uf.add_flag(uf.val(res), |f| {
                                                f.has_unsupported_w2_op = true;
                                                f.has_non_numeric_raw_u8_pointee = true;
                                                f.byte_view = f
                                                    .byte_view
                                                    .join(ComponentByteView::RawByteDerefs);
                                                f.touches_raw_bytes = true;
                                            });
                                        }
                                    }
                                }
                            }
                        }
                        "aggregate_raw_ptr" => {
                            if let (Some(&data), Some(res)) = (args.first(), op.result) {
                                uf.union(uf.val(data), uf.val(res));
                                uf.add_flag(uf.val(res), |f| f.has_unsupported_w2_op = true);
                                if let Some(pt) =
                                    func.ty(res).and_then(|t| value::pointee_of(table, t))
                                {
                                    if !ty_is_numeric_raw_u8_pointee(table, pt) {
                                        uf.add_flag(uf.val(res), |f| {
                                            f.has_non_numeric_raw_u8_pointee = true;
                                        });
                                    }
                                }
                            }
                        }
                        "ptr_guaranteed_cmp" => {
                            for &a in args {
                                if func.ty(a).is_some_and(|t| ty_may_carry_ptr(table, t, memo)) {
                                    uf.add_flag(uf.val(a), |f| f.has_unsupported_w2_op = true);
                                }
                            }
                        }
                        "raw_eq"
                        | "volatile_load"
                        | "volatile_store"
                        | "unaligned_volatile_load"
                        | "unaligned_volatile_store" => {
                            for &a in args {
                                if let Some(aty) = func.ty(a) {
                                    if ty_may_carry_ptr(table, aty, memo) {
                                        uf.add_flag(uf.val(a), |f| f.has_unsupported_w2_op = true);
                                        if let Some(pt) = value::pointee_of(table, aty) {
                                            if !ty_is_numeric_raw_u8_pointee(table, pt) {
                                                uf.add_flag(uf.val(a), |f| {
                                                    f.has_non_numeric_raw_u8_pointee = true;
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        "catch_unwind" | "try" => {
                            taint_call_opaque(uf, table, func, args, op.result, memo);
                        }
                        _ => {
                            if let Some(fb) = fallback {
                                for (ai, &arg) in args.iter().enumerate() {
                                    if func
                                        .ty(arg)
                                        .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                                    {
                                        if let Ok(idx) = u16::try_from(ai) {
                                            uf.link_node(
                                                uf.val(arg),
                                                PtrNode::FnParam {
                                                    item: fb.item,
                                                    param_idx: idx,
                                                },
                                            );
                                        }
                                    }
                                }
                                if let Some(res) = op.result {
                                    if func
                                        .ty(res)
                                        .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                                    {
                                        uf.link_node(uf.val(res), PtrNode::FnRet { item: fb.item });
                                    }
                                }
                            } else {
                                // Pure arithmetic / math / atomic / metadata intrinsics that take
                                // pointers conservatively taint pointer operands if any.
                                for &a in args {
                                    if func.ty(a).is_some_and(|t| is_direct_ptr_or_ref(table, t)) {
                                        uf.add_flag(uf.val(a), |f| {
                                            f.has_unsupported_w2_op = true;
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::Host { args, .. } => {
                    taint_call_opaque(uf, table, func, args, op.result, memo);
                }
                OpKind::Drop { root, glue, .. } => {
                    if let DropGlue::Direct(target) = glue {
                        let callee_id = target.item;
                        match root {
                            Root::Value(v) => {
                                if func
                                    .ty(*v)
                                    .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                                {
                                    uf.link_node(
                                        uf.val(*v),
                                        PtrNode::ParamPointee {
                                            item: callee_id,
                                            param_idx: 0,
                                        },
                                    );
                                }
                            }
                            Root::Cell(c) => {
                                if func
                                    .cells
                                    .get(*c)
                                    .is_some_and(|cd| ty_may_carry_ptr(table, cd.ty, memo))
                                {
                                    uf.link_node(
                                        uf.cell(*c),
                                        PtrNode::ParamPointee {
                                            item: callee_id,
                                            param_idx: 0,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
                OpKind::NativeMap(_) => {
                    // NativeMap is a World-1 JS Map/Set or Tier-1 TypedArray table.
                    if let Some(res) = op.result {
                        if func
                            .ty(res)
                            .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                        {
                            uf.add_flag(uf.val(res), |f| f.has_w1_source = true);
                        }
                    }
                }
                OpKind::SpillRead(_) => {
                    if let Some(res) = op.result {
                        if func
                            .ty(res)
                            .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                        {
                            uf.link_node(uf.val(res), PtrNode::OpaqueExternal);
                        }
                    }
                }
                OpKind::SpillWrite { v, .. } => {
                    if func
                        .ty(*v)
                        .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                    {
                        uf.link_node(uf.val(*v), PtrNode::OpaqueExternal);
                    }
                }
                OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::Unary { .. }
                | OpKind::VtableEq { .. }
                | OpKind::Assert { .. } => {}
            }
        }

        // 3. Terminator phi edges and returns.
        match &block.term {
            RTerm::Return(Some(v)) => {
                if func
                    .ty(*v)
                    .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                {
                    uf.link_node(uf.val(*v), PtrNode::FnRet { item: item_id });
                    if let Some(&pt) = pointee_targets.get(v) {
                        let rnode = PtrNode::RetPointee { item: item_id };
                        link_pointee_target(uf, pt, rnode);
                    }
                }
            }
            RTerm::Throw(Some(v))
                if func
                    .ty(*v)
                    .is_some_and(|t| ty_may_carry_ptr(table, t, memo)) =>
            {
                uf.link_node(uf.val(*v), PtrNode::OpaqueExternal);
            }
            _ => {}
        }

        block.term.for_each_target(|target| {
            let Some(dst_block) = func.blocks.get(target.block) else {
                return;
            };
            for (&arg, &param) in target.args.iter().zip(dst_block.params.iter()) {
                if func
                    .ty(param)
                    .is_some_and(|t| ty_may_carry_ptr(table, t, memo))
                {
                    uf.union(uf.val(arg), uf.val(param));
                }
            }
        });
    }
}

fn connect_deref_contents(
    uf: &mut LocalUf,
    table: &TypeTable,
    ptr: ValueId,
    val: ValueId,
    val_ty: TypeId,
    pointee_targets: &BTreeMap<ValueId, PointeeTarget>,
) {
    if let Some(&target) = pointee_targets.get(&ptr) {
        match target {
            PointeeTarget::LocalCell(c) => {
                uf.union(uf.cell(c), uf.val(val));
            }
            PointeeTarget::LocalValue(v) => {
                uf.union(uf.val(v), uf.val(val));
            }
            PointeeTarget::Node(n) => {
                uf.link_node(uf.val(val), n);
            }
        }
    } else {
        let fallback = PtrNode::IndirectPointee {
            pointee_hash: type_structural_hash(table, val_ty),
        };
        uf.link_node(uf.val(val), fallback);
    }
}

fn classify_ptr_cast_hazards(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
    uf: &mut LocalUf,
    node: u32,
) {
    let (Some(from_pt), Some(to_pt)) =
        (value::pointee_of(table, from), value::pointee_of(table, to))
    else {
        return;
    };
    let fp = table.peeled(from_pt);
    let tp = table.peeled(to_pt);
    if !ty_is_numeric_raw_u8_pointee(table, fp) || !ty_is_numeric_raw_u8_pointee(table, tp) {
        uf.add_flag(node, |f| f.has_non_numeric_raw_u8_pointee = true);
    }
    if fp == tp {
        return;
    }
    let f_byte = is_byte_scalar_ty(table, fp);
    let t_byte = is_byte_scalar_ty(table, tp);
    let f_wide = is_wide_scalar_ty(table, fp);
    let t_wide = is_wide_scalar_ty(table, tp);
    let f_zst = table.is_zst(fp);
    let t_zst = table.is_zst(tp);
    // Casting from `*MaybeUninit<u8>` (transparent union over byte) lowers via `unscale_uninit`,
    // which expects a fresh retypable block rather than a fixed `es = 1` `alloc_raw_u8` Uint8Array.
    if f_byte && !t_byte && !t_zst && table.crosses_transparent_union(from_pt) {
        uf.add_flag(node, |f| f.has_non_numeric_raw_u8_pointee = true);
    }

    if f_byte && t_byte {
        // `*u8 <-> *i8` sign-view cast.
        uf.add_flag(node, |f| {
            f.byte_view = f.byte_view.join(ComponentByteView::RawByteDerefs);
            f.touches_raw_bytes = true;
        });
    } else if (f_wide && t_byte) || (f_byte && t_wide) {
        // Scalar <-> byte pointer cast (`scale_scalar` / `unscale_scalar`).
        // Only wide -> byte (`scale_scalar`) demands World-2 linear memory on its own; a one-way
        // `*mut u8 -> *mut T` cast is the standard fresh-block retype for every typed allocation
        // and keeps World-1 `undefined`-tracking for uninitialized cross-width retype guards.
        uf.add_flag(node, |f| {
            f.byte_view = f.byte_view.join(ComponentByteView::DirectInline);
            if f_wide && t_byte {
                f.has_w2_demand = true;
            }
            f.touches_raw_bytes = true;
        });
    } else if (f_byte && !t_zst) || (t_byte && !f_zst) {
        // Non-scalar <-> byte pointer cast (`scale` / `unscale` / `retype_rc` / `unscale_1_ind`),
        // or byte <-> thin-pointer cast (linear-storable in World-2 if stored pointer is W2).
        let both_linear =
            ty_is_linear_storable_pointee(table, fp) && ty_is_linear_storable_pointee(table, tp);
        uf.add_flag(node, |f| {
            f.byte_view = f.byte_view.join(ComponentByteView::RawByteDerefs);
            f.touches_raw_bytes = true;
            if both_linear {
                f.has_w2_demand = true;
            } else {
                f.has_non_linear_pointee = true;
            }
        });
    } else if (f_zst && !t_zst) || (t_zst && !f_zst) {
        // ZST erasure / un-erasure (`*const () <-> *const T`).
        if t_byte || f_byte {
            uf.add_flag(node, |f| {
                f.byte_view = f.byte_view.join(ComponentByteView::RawByteDerefs);
                f.touches_raw_bytes = true;
            });
        }
        if !ty_is_linear_storable_pointee(table, fp) || !ty_is_linear_storable_pointee(table, tp) {
            uf.add_flag(node, |f| f.has_non_linear_pointee = true);
        }
    } else if f_wide && t_wide {
        uf.add_flag(node, |f| {
            f.has_w2_demand = true;
            f.touches_raw_bytes = true;
            f.byte_view = f.byte_view.join(ComponentByteView::DirectInline);
        });
    } else {
        // Heterogeneous aggregate/unsized pointer coercion or cast.
        if matches!(
            table.get(tp).map(|d| &d.kind),
            Some(TypeKind::Dynamic { .. } | TypeKind::Slice(_) | TypeKind::Str)
        ) {
            uf.add_flag(node, |f| f.has_unsupported_w2_op = true);
        }
        if !ty_is_linear_storable_pointee(table, fp) || !ty_is_linear_storable_pointee(table, tp) {
            uf.add_flag(node, |f| f.has_non_linear_pointee = true);
        }
    }
}

fn taint_call_opaque(
    uf: &mut LocalUf,
    table: &TypeTable,
    func: &Func,
    args: &[ValueId],
    result: Option<ValueId>,
    memo: &mut BTreeMap<TypeId, bool>,
) {
    let mut fields = Vec::new();
    for &arg in args {
        if let Some(aty) = func.ty(arg) {
            if ty_may_carry_ptr(table, aty, memo) {
                uf.link_node(uf.val(arg), PtrNode::OpaqueExternal);
                fields.clear();
                collect_contained_ptr_field_nodes(table, aty, memo, &mut fields);
                for fnod in &fields {
                    uf.link_node(uf.val(arg), *fnod);
                }
            }
        }
    }
    if let Some(res) = result {
        if let Some(rty) = func.ty(res) {
            if ty_may_carry_ptr(table, rty, memo) {
                uf.link_node(uf.val(res), PtrNode::OpaqueExternal);
                fields.clear();
                collect_contained_ptr_field_nodes(table, rty, memo, &mut fields);
                for fnod in &fields {
                    uf.link_node(uf.val(res), *fnod);
                }
            }
        }
    }
}

fn connect_fn_sig_to_indirect_sig(
    fn_item: ItemId,
    target_table: &TypeTable,
    sig_args: &[TypeId],
    sig_ret: TypeId,
    uf: &mut LocalUf,
) {
    let mut target_memo = BTreeMap::new();
    let sh = sig_types_structural_hash(target_table, sig_args, sig_ret);
    for (pi, &arg_ty) in sig_args.iter().enumerate() {
        if ty_may_carry_ptr(target_table, arg_ty, &mut target_memo) {
            if let Ok(idx) = u16::try_from(pi) {
                let a = uf.canonical(PtrNode::FnParam {
                    item: fn_item,
                    param_idx: idx,
                });
                let b = uf.canonical(PtrNode::IndirectSig {
                    sig_hash: sh,
                    slot: IndirectSlot::Param(idx),
                });
                uf.union(a, b);
            }
        }
    }
    if ty_may_carry_ptr(target_table, sig_ret, &mut target_memo) {
        let a = uf.canonical(PtrNode::FnRet { item: fn_item });
        let b = uf.canonical(PtrNode::IndirectSig {
            sig_hash: sh,
            slot: IndirectSlot::Ret,
        });
        uf.union(a, b);
    }
}

fn connect_coerced_fn_to_indirect_sig<I: PtrItemLookup>(
    table: &TypeTable,
    from_ty: TypeId,
    items: &I,
    uf: &mut LocalUf,
) {
    match table.get(table.peeled(from_ty)).map(|d| &d.kind) {
        Some(TypeKind::FnDef {
            instance: Some(inst),
            ..
        })
        | Some(TypeKind::Closure {
            fn_pointer_shim: Some(inst),
            ..
        }) => {
            if let Some((target_table, sig_args, sig_ret)) = items.fn_sig_by_id(inst.item, table) {
                connect_fn_sig_to_indirect_sig(inst.item, target_table, sig_args, sig_ret, uf);
            }
        }
        _ => {}
    }
}

/// Extracts the canonical [`PtrWorldPartitionSummary`] contribution of one single item.
pub fn extract_single_item_ptr_world<F: Borrow<Func>>(
    name: &JsName,
    items: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    roots: &BTreeSet<JsName>,
    skip: &PtrSkipContext<'_>,
) -> PtrWorldPartitionSummary {
    let mut summary = PtrWorldPartitionSummary::default();
    extract_one_item_into(name, items, funcs, roots, skip, &mut summary);
    summary
}

/// Extracts the canonical, partition-local [`PtrWorldPartitionSummary`] for `reachable` items.
///
/// Used identically by both monolithic linking and ThinLTO Stage 1.
pub fn extract_partition_ptr_world<F: Borrow<Func>>(
    items: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    roots: &BTreeSet<JsName>,
    skip: &PtrSkipContext<'_>,
) -> PtrWorldPartitionSummary {
    let mut summary = PtrWorldPartitionSummary::default();
    for name in reachable {
        extract_one_item_into(name, items, funcs, roots, skip, &mut summary);
    }
    summary
}

fn extract_one_item_into<F: Borrow<Func>>(
    name: &JsName,
    items: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    roots: &BTreeSet<JsName>,
    skip: &PtrSkipContext<'_>,
    summary: &mut PtrWorldPartitionSummary,
) {
    let Some(item) = items.get(name) else {
        return;
    };
    if let Some(heap) = skip.heap {
        if heap.skips_hook(Some(item)) {
            return;
        }
    }
    match item.kind {
        ItemKind::Vtable => {
            if let Some(Body::Vtable(vt)) = item.jir.body() {
                if let Some(drop_ref) = vt.drop_in_place {
                    summary.add_edge(
                        PtrNode::FnParam {
                            item: drop_ref.item,
                            param_idx: 0,
                        },
                        PtrNode::DynVtableSlot {
                            trait_def: vt.trait_ref,
                            vtable_slot: 0,
                            slot: IndirectSlot::Param(0),
                        },
                    );
                }
                for (idx, method) in vt.methods.iter().enumerate() {
                    if let VtableMethod::Method(mref) = method {
                        let vslot = 3 + idx as u32;
                        summary
                            .vtable_methods
                            .insert((vt.trait_ref, vslot, mref.item));
                    }
                }
            }
        }
        ItemKind::Static => {
            let snode = PtrNode::Static {
                name_hash: static_name_hash(name.as_str()),
            };
            summary.add_flags(
                snode,
                ComponentFlags {
                    has_w1_source: true,
                    ..ComponentFlags::default()
                },
            );
            if let (Some(Body::Static(sb)), Some(interns)) = (item.jir.body(), item.jir.interns()) {
                let table = &interns.types;
                let mut sdefs = BTreeSet::new();
                collect_struct_defs_in_ty(table, sb.ty, &mut sdefs);
                for d in sdefs {
                    summary.record_struct_node(d, snode);
                }
                let _ = visit_const_tree_refs(&sb.init, &mut |cref| {
                    if let ConstTreeRef::Global(GlobalReference::Static(sref))
                    | ConstTreeRef::StaticAccess(sref) = cref
                    {
                        if let Some(sname) = interns.str(sref.link_name) {
                            summary.add_edge(
                                snode,
                                PtrNode::Static {
                                    name_hash: static_name_hash(sname),
                                },
                            );
                        }
                    }
                    ControlFlow::<()>::Continue(())
                });
            }
        }
        ItemKind::Fn => {
            let func_opt = funcs
                .get(name)
                .and_then(|r| r.as_ref().ok())
                .map(Borrow::borrow);
            let (Some(func), Some(interns)) = (func_opt, item.jir.interns()) else {
                // Non-JIR JS fallback body or declined function: mark opaque fallback if live.
                if !item.js.is_empty() || item.synthesized.is_some() {
                    if let (Some(item_id), Some(sig)) =
                        (item.jir.body_item_id(), item.jir.fn_signature())
                    {
                        summary.has_opaque_fallback = true;
                        for pi in 0..sig.arguments.len() {
                            if let Ok(idx) = u16::try_from(pi) {
                                summary.add_edge(
                                    PtrNode::FnParam {
                                        item: item_id,
                                        param_idx: idx,
                                    },
                                    PtrNode::OpaqueExternal,
                                );
                            }
                        }
                        summary.add_edge(PtrNode::FnRet { item: item_id }, PtrNode::OpaqueExternal);
                    }
                }
                return;
            };

            let table = &interns.types;
            let mut memo = BTreeMap::new();
            let item_id = func.item;
            let param_count = u16::try_from(func.params().len()).unwrap_or(u16::MAX);
            summary.record_item(item_id, param_count);

            let mut uf = LocalUf::new(func.values.len(), func.cells.len());
            let mut alloc_sites = Vec::new();
            let mut stored_ptr_deps = Vec::new();
            populate_local_uf(
                item_id,
                func,
                interns,
                items,
                skip,
                &mut memo,
                &mut uf,
                true,
                &mut alloc_sites,
                &mut stored_ptr_deps,
            );

            // Exported / root functions expose pointer-typed params and return to the host.
            let is_export_or_root = roots.contains(name)
                || matches!(
                    item.jir.semantic(),
                    Some(
                        BodySemantic::JsExport
                            | BodySemantic::JsExportUnchecked
                            | BodySemantic::JsExportOut
                            | BodySemantic::JsMarshalToJs
                            | BodySemantic::JsMarshalFromJs
                    )
                );
            if is_export_or_root {
                for (pi, &p) in func.params().iter().enumerate() {
                    if func
                        .ty(p)
                        .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
                    {
                        if let Ok(idx) = u16::try_from(pi) {
                            uf.link_node(
                                uf.val(p),
                                PtrNode::FnParam {
                                    item: item_id,
                                    param_idx: idx,
                                },
                            );
                            uf.link_node(uf.val(p), PtrNode::OpaqueExternal);
                        }
                    }
                }
                if ty_may_carry_ptr(table, func.sig.result, &mut memo) {
                    let ret_id = uf.canonical(PtrNode::FnRet { item: item_id });
                    let opq_id = uf.canonical(PtrNode::OpaqueExternal);
                    uf.union(ret_id, opq_id);
                }
            }

            // Emit canonical edges and flags from each local equivalence class.
            let mut dep_roots: BTreeSet<u32> = BTreeSet::new();
            for &(outer_id, inner_id) in &stored_ptr_deps {
                dep_roots.insert(uf.find(outer_id));
                dep_roots.insert(uf.find(inner_id));
            }
            let mut class_roots: BTreeSet<u32> = BTreeSet::new();
            for idx in 0..uf.parent.len() as u32 {
                class_roots.insert(uf.find(idx));
            }
            let mut next_local_id = 0u32;
            let mut root_to_rep: BTreeMap<u32, PtrNode> = BTreeMap::new();
            for root in class_roots {
                let flags = uf.flags[root as usize];
                let mut cnodes = std::mem::take(&mut uf.nodes[root as usize]);
                let structs = std::mem::take(&mut uf.structs[root as usize]);
                cnodes.sort();
                cnodes.dedup();
                let rep = if let Some(&first) = cnodes.first() {
                    for &other in &cnodes[1..] {
                        summary.add_edge(first, other);
                    }
                    first
                } else if !flags.is_empty() || !structs.is_empty() || dep_roots.contains(&root) {
                    let lid = next_local_id;
                    next_local_id += 1;
                    PtrNode::LocalClass {
                        item: item_id,
                        local_id: lid,
                    }
                } else {
                    continue;
                };
                root_to_rep.insert(root, rep);
                summary.add_flags(rep, flags);
                summary.record_item_node(item_id, param_count, rep);
                for def in structs {
                    summary.record_struct_node(def, rep);
                }
            }
            for &(outer_id, inner_id) in &stored_ptr_deps {
                let outer_r = uf.find(outer_id);
                let inner_r = uf.find(inner_id);
                if let (Some(&outer_rep), Some(&inner_rep)) =
                    (root_to_rep.get(&outer_r), root_to_rep.get(&inner_r))
                {
                    summary.add_stored_ptr_dep(outer_rep, inner_rep);
                }
            }
        }
        ItemKind::Alloc | ItemKind::Const | ItemKind::Import => {}
    }
}

/// Resolves per-`ValueId` and per-alloc-site summaries for `func` during Phase C lowering.
///
/// Works identically before or after Phase O (`inline`, `sroa`, `abi_flat`).
pub(super) fn resolve_func_ptr_world<I: PtrItemLookup>(
    plan: &PtrWorldPlan,
    item_id: ItemId,
    func: &Func,
    interns: &Interns,
    items: &I,
    heap: &HeapPlan,
) -> FnPtrWorld {
    let table = &interns.types;
    let mut memo = BTreeMap::new();
    let skip = PtrSkipContext::from_heap(heap);

    let known_item = plan.item_summaries.get(&item_id).copied();
    let param_nodes_aligned =
        known_item.is_some_and(|(pc, _)| usize::from(pc) == func.params().len());

    let mut uf = LocalUf::new(func.values.len(), func.cells.len());
    let mut alloc_sites = Vec::new();
    let mut stored_ptr_deps = Vec::new();
    populate_local_uf(
        item_id,
        func,
        interns,
        items,
        &skip,
        &mut memo,
        &mut uf,
        param_nodes_aligned,
        &mut alloc_sites,
        &mut stored_ptr_deps,
    );

    // Compute each local equivalence class's resolved `ComponentSummary` by joining all
    // whole-program `plan` summaries for its canonical `PtrNode`s (plus local fallback flags if
    // a purely local class was created post-Phase-O).
    let mut class_summary: BTreeMap<u32, ComponentSummary> = BTreeMap::new();
    let mut class_roots: BTreeSet<u32> = BTreeSet::new();
    for idx in 0..uf.parent.len() as u32 {
        class_roots.insert(uf.find(idx));
    }

    // If `abi_flat` changed parameter arity (or `item_id` is a synthetic clone), seed pointer
    // params with the item's pre-flattening join summary (or `opaque_summary` if unknown).
    let fallback_param_summary = known_item
        .map(|(_, s)| s)
        .unwrap_or_else(|| plan.opaque_summary());

    let mut unaligned_param_roots: BTreeSet<u32> = BTreeSet::new();
    if !param_nodes_aligned {
        for &p in func.params() {
            if func
                .ty(p)
                .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
            {
                unaligned_param_roots.insert(uf.find(uf.val(p)));
            }
        }
    }

    for root in class_roots {
        let flags = uf.flags[root as usize];
        let mut acc: Option<ComponentSummary> = None;
        let mut touched_opaque = false;
        for node in &uf.nodes[root as usize] {
            if matches!(node, PtrNode::OpaqueExternal) {
                touched_opaque = true;
            }
            if let Some(s) = plan.node_summary(node) {
                acc = Some(match acc {
                    Some(prev) => prev.join(s),
                    None => s,
                });
            }
        }
        if unaligned_param_roots.contains(&root) {
            acc = Some(match acc {
                Some(prev) => prev.join(fallback_param_summary),
                None => fallback_param_summary,
            });
        }
        let mut local_s = classify_flags(flags, touched_opaque, plan.config, false);
        let final_s = match acc {
            Some(prev) => {
                // A callee receiving a solved `World2Linear` or `scalar_only_raw_alloc` parameter
                // has no local raw-alloc site, so `local_s` classifies as `World1Managed`. Joining
                // `World2Linear` with `World1Managed` would spuriously downgrade it to
                // `MixedStraddling`. Only degrade when a disqualifying local flag appeared.
                let keep_w2 = prev.world.is_world2_linear()
                    && !touched_opaque
                    && !flags.has_w1_source
                    && !flags.has_non_linear_pointee
                    && !flags.has_unsupported_w2_op
                    && (!flags.has_byte_deref || plan.config.global_byte_view.raw_byte_derefs());
                let keep_raw_u8 = prev.scalar_only_raw_alloc
                    && !touched_opaque
                    && !flags.has_non_numeric_raw_u8_pointee;
                // Conversely, if the whole-program solver already downgraded `prev` out of
                // `World2Linear` (e.g. via cross-component `stored_ptr_deps` or cross-function
                // `has_w1_source`), a purely local `World2Linear` classification must not inject
                // `needs_w2_guard: true` into `prev` under `World2Mode::Off`.
                if !prev.world.is_world2_linear() && local_s.world.is_world2_linear() {
                    let mut downgraded = flags;
                    downgraded.has_unsupported_w2_op = true;
                    local_s = classify_flags(downgraded, touched_opaque, plan.config, false);
                }
                let mut merged = prev.join(local_s);
                if keep_w2 {
                    merged.world = PtrWorldKind::World2Linear;
                    merged.byte_view = ComponentByteView::ProxyFreeElideScalar;
                    merged.scalar_only_raw_alloc = false;
                } else if keep_raw_u8 {
                    merged.scalar_only_raw_alloc = true;
                }
                merged
            }
            None => local_s,
        };
        class_summary.insert(root, final_s);
    }

    if !stored_ptr_deps.is_empty() {
        let mut changed = true;
        while changed {
            changed = false;
            for &(outer_id, inner_id) in &stored_ptr_deps {
                let outer_r = uf.find(outer_id);
                let inner_r = uf.find(inner_id);
                let outer_is_w2 = class_summary
                    .get(&outer_r)
                    .is_some_and(|s| s.world.is_world2_linear());
                let inner_is_w2 = class_summary
                    .get(&inner_r)
                    .is_some_and(|s| s.world.is_world2_linear());
                if outer_is_w2 && !inner_is_w2 {
                    if let Some(s) = class_summary.get_mut(&outer_r) {
                        let mut downgraded_flags = uf.flags[outer_r as usize];
                        downgraded_flags.has_unsupported_w2_op = true;
                        downgraded_flags.may_be_raw_alloc |= s.may_be_raw_alloc;
                        downgraded_flags.has_int_to_ptr |= s.has_int_to_ptr;
                        downgraded_flags.touches_raw_bytes |= s.touches_raw_bytes;
                        let touched_opaque = uf.nodes[outer_r as usize]
                            .iter()
                            .any(|n| matches!(n, PtrNode::OpaqueExternal));
                        *s = classify_flags(downgraded_flags, touched_opaque, plan.config, false);
                        changed = true;
                    }
                }
            }
        }
    }

    let mut val_summaries = IndexVec::with_capacity(func.values.len());
    let mut func_join = ComponentSummary::pure_world1();
    for v_idx in 0..func.values.len() {
        let root = uf.find(v_idx as u32);
        let s = class_summary
            .get(&root)
            .copied()
            .unwrap_or_else(ComponentSummary::pure_world1);
        val_summaries.push(s);
        let vid = ValueId::new(v_idx);
        if func
            .ty(vid)
            .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
        {
            func_join = func_join.join(s);
        }
    }
    let mut cell_summaries = IndexVec::with_capacity(func.cells.len());
    for c_idx in 0..func.cells.len() {
        let cid = CellId::new(c_idx);
        let root = uf.find(uf.cell(cid));
        let s = class_summary
            .get(&root)
            .copied()
            .unwrap_or_else(ComponentSummary::pure_world1);
        cell_summaries.push(s);
        if ty_may_carry_ptr(table, func.cells[cid].ty, &mut memo) {
            func_join = func_join.join(s);
        }
    }
    if let Some((_, item_s)) = known_item {
        func_join = func_join.join(item_s);
    }

    let _ = alloc_sites;
    FnPtrWorld {
        val_summaries,
        cell_summaries,
        func_join,
        default_summary: func_join,
    }
}
