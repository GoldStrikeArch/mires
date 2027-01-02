//! Shared copy-elision analysis and read-only / same-block fresh-owned copy forwarding used by
//! both `opt::dce` and `opt::partial_escape`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use mires_jir_ssa::bitset::BitSet;
use mires_object::jir::interns::Interns;

use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Func, FuncMut, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root,
    ValueId,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldIdx, FieldKey, PinnedBoundary,
    PointerForm, RepresentationCandidate, SpecializedEnumRepr, TypeKind, VariantIdx,
};
use crate::jir::TypeTable;

use super::cfg::{Cfg, DefUse, UseLoc};
use super::dce::CfgCache;

/// Per-`partial_escape::run` memoization table for reference-reachability type queries, avoiding
/// repeated walks of huge recursive `'static` AST type graphs.
#[derive(Default)]
pub(crate) struct RefTypeCache {
    contains_ref: HashMap<TypeId, bool>,
}

impl RefTypeCache {
    /// Returns `true` if `ty` transitively contains any Rust reference or trait object (`dyn`).
    pub(crate) fn contains_reference(&mut self, table: &TypeTable, ty: TypeId) -> bool {
        if let Some(&cached) = self.contains_ref.get(&ty) {
            return cached;
        }
        let mut seen: HashSet<TypeId> = HashSet::new();
        let mut stack = vec![ty];
        let mut found = false;
        while let Some(current) = stack.pop() {
            if !seen.insert(current) {
                continue;
            }
            if let Some(&cached) = self.contains_ref.get(&current) {
                if cached {
                    found = true;
                    break;
                }
                continue;
            }
            let peeled = table.peeled(current);
            if let Some(desc) = table.get(peeled) {
                if matches!(
                    desc.kind,
                    TypeKind::Reference { .. } | TypeKind::Dynamic { .. }
                ) {
                    found = true;
                    break;
                }
            }
            let Some(descriptor) = table.get(current) else {
                continue;
            };
            match &descriptor.kind {
                TypeKind::Tuple(elements) => stack.extend(elements.iter().copied()),
                TypeKind::Array { element, .. }
                | TypeKind::Slice(element)
                | TypeKind::Pattern(element) => stack.push(*element),
                TypeKind::Reference { .. } | TypeKind::Dynamic { .. } => {
                    found = true;
                    break;
                }
                TypeKind::RawPointer { pointee, .. } => stack.push(*pointee),
                TypeKind::Adt { args, kind, .. } => {
                    match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            for field in fields {
                                stack.push(field.ty);
                            }
                        }
                        AdtKind::Enum { variants, .. } => {
                            for variant in variants {
                                for field in &variant.fields {
                                    stack.push(field.ty);
                                }
                            }
                        }
                        AdtKind::Opaque => {}
                    }
                    stack.extend(args.iter().copied());
                }
                TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                    stack.extend(upvars.iter().copied());
                }
                TypeKind::Coroutine(coro) => {
                    for saved in &coro.saved_locals {
                        stack.push(saved.ty);
                    }
                    stack.extend(coro.upvars.iter().copied());
                }
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::Opaque
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Foreign(_) => {}
            }
        }
        if !found {
            // Every node visited in a full traversal that found no reference also reaches no
            // reference, so cache all of them at once.
            for visited_ty in seen {
                self.contains_ref.insert(visited_ty, false);
            }
        } else {
            self.contains_ref.insert(ty, true);
        }
        found
    }
}

/// Whether `ty` (after transparent peeling) is a reference, raw pointer, or function pointer.
pub(crate) fn is_ptr_or_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. } | TypeKind::FnPtr { .. })
    )
}

/// Whether `op` performs no memory write, effect barrier, or mutable borrow.
pub(crate) fn is_pure_op_no_memory_write(op: &OpKind) -> bool {
    if op.effects().is_effect_barrier() {
        return false;
    }
    match op {
        OpKind::BorrowView { mutable: true, .. } | OpKind::RawView { mutable: true, .. } => false,
        OpKind::NativeMap(m) => !matches!(
            m.action,
            crate::jir::repr::NativeMapAction::SlotReadRef { mutable: true, .. }
        ),
        OpKind::NativeRc(rc) => !matches!(
            rc.action,
            mires_jir_ssa::repr::NativeRcAction::GetMutUnchecked { .. }
        ),
        OpKind::NativeVec(nv) => !matches!(
            nv.action,
            mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
        ),
        OpKind::SoaVec(soa) => !matches!(
            soa.action,
            mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                | mires_jir_ssa::repr::SoaVecAction::AsMutPtr { .. }
                | mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { .. }
        ),
        _ => true,
    }
}

/// Whether `ty` is not a union (directly or via transparent wrapper), so distinct fields do not
/// alias overlapping storage.
pub(crate) fn is_disjoint_field_aggregate_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    !table.crosses_transparent_union(ty)
        && !matches!(
            table.get(peeled).map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            })
        )
}

/// Quick scan for whether `func` contains any baseline `OpKind::Copy` of a `needs_clone` type.
pub(crate) fn has_any_clone_copy(func: &Func, table: &TypeTable) -> bool {
    func.blocks.iter().any(|b| {
        b.plain_ops.iter().any(|op| {
            matches!(op.kind, OpKind::Copy(_))
                && op.result.is_some_and(|r| {
                    func.values[r].carrier == Carrier::Baseline
                        && table.needs_clone(func.values[r].ty)
                })
        })
    })
}

const MAX_FRESH_OWNED_DEPTH: u8 = 16;

/// Intrinsic fresh-owned height of a `TypeId` independent of starting query depth.
///
/// `Fresh { max_subdepth }` means the type's entire reachable subgraph is acyclic and valid, with
/// maximum root-to-node path length `max_subdepth <= 16`; it is fresh at recursion depth `d` iff
/// `d + max_subdepth <= 16`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FreshHeight {
    NotFresh,
    Fresh { max_subdepth: u8 },
}

impl FreshHeight {
    const fn is_fresh_at_depth(self, depth: u8) -> bool {
        match self {
            Self::NotFresh => false,
            Self::Fresh { max_subdepth } => {
                depth.saturating_add(max_subdepth) <= MAX_FRESH_OWNED_DEPTH
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FreshCacheEntry {
    Visiting,
    Cached(FreshHeight),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ContainerCacheEntry {
    Visiting,
    Cached(bool),
}

enum ContainerFieldNode<'a> {
    Immediate(bool),
    Children(FreshChildCursor<'a>),
}

fn is_owned_global_container(desc: &mires_object::jir::types::TypeDescriptor) -> bool {
    (matches!(
        desc.candidate(),
        RepresentationCandidate::Vec
            | RepresentationCandidate::String
            | RepresentationCandidate::Box
            | RepresentationCandidate::Rc
            | RepresentationCandidate::Arc
            | RepresentationCandidate::BTreeMap
    ) && desc.allocator() == AllocatorIdentity::Global)
        || (desc.boundary() == PinnedBoundary::None
            && matches!(
                desc.boundary_kind(),
                BoundaryKind::StdHashMap
                    | BoundaryKind::StdHashSet
                    | BoundaryKind::BTreeMap
                    | BoundaryKind::BTreeSet
            ))
}

fn classify_container_field_node(table: &TypeTable, ty: TypeId) -> ContainerFieldNode<'_> {
    let Some(desc) = table.get(ty) else {
        return ContainerFieldNode::Immediate(false);
    };
    if !desc.layout.is_sized() || desc.js.crosses_transparent_union {
        return ContainerFieldNode::Immediate(false);
    }
    if desc.layout.is_zst() {
        return ContainerFieldNode::Immediate(true);
    }
    if desc.boundary() != PinnedBoundary::None {
        // Direct non-cloning host handles (`JsValue`, `HostHandle`, `HostBox`, `JsFn`) are
        // copied verbatim by `clone_value` and never own mutable Rust sub-aggregates.
        let direct_host_handle =
            desc.boundary() == PinnedBoundary::Host && !desc.js.is_indirect && !desc.js.needs_clone;
        return ContainerFieldNode::Immediate(direct_host_handle);
    }
    if is_owned_global_container(desc) {
        return ContainerFieldNode::Immediate(true);
    }
    if let Some(inner) = desc.js.transparent {
        // Reject interior-mutability wrappers (`UnsafeCell<Aggregate>`, etc., which have
        // `needs_clone == true` and `is_freeze == false`), while allowing scalar transparent
        // wrappers (`!needs_clone`) and `Freeze` link-time erased single-field structs (e.g.
        // `struct Block(Vec<Node>)`, `Ident(String)`, `ParseError(String)`).
        if desc.js.needs_clone && !desc.js.is_freeze {
            return ContainerFieldNode::Immediate(false);
        }
        return ContainerFieldNode::Children(FreshChildCursor::Single(Some(inner.ty)));
    }
    match &desc.kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. } => ContainerFieldNode::Immediate(true),
        // Immutable `&str` references (`TypeKind::Str` pointee) are guaranteed free of interior
        // mutability (`UnsafeCell`) and are never deep-cloned or mutated through `OpKind::Copy`.
        // Arbitrary `&T` fails closed because `T` may contain `UnsafeCell` or alias mutable state.
        TypeKind::Reference {
            pointee,
            mutable: false,
        } if !desc.js.needs_clone
            && matches!(
                table.get(table.peeled(*pointee)).map(|d| &d.kind),
                Some(TypeKind::Str)
            ) =>
        {
            ContainerFieldNode::Immediate(true)
        }
        TypeKind::Pattern(base) => {
            ContainerFieldNode::Children(FreshChildCursor::Single(Some(*base)))
        }
        TypeKind::Tuple(elems) => ContainerFieldNode::Children(FreshChildCursor::Slice(elems)),
        TypeKind::Array { element, .. } => {
            ContainerFieldNode::Children(FreshChildCursor::Single(Some(*element)))
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => ContainerFieldNode::Children(FreshChildCursor::StructFields(fields.as_slice())),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => ContainerFieldNode::Children(FreshChildCursor::EnumVariants {
            variants: variants.as_slice(),
            variant_idx: 0,
            field_idx: 0,
        }),
        TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Adt {
            kind: AdtKind::Union { .. } | AdtKind::Opaque,
            ..
        }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Opaque
        | TypeKind::Foreign(_)
        | TypeKind::Dynamic { .. }
        | TypeKind::Slice(_)
        | TypeKind::Str => ContainerFieldNode::Immediate(false),
    }
}

enum FreshChildCursor<'a> {
    Single(Option<TypeId>),
    Slice(&'a [TypeId]),
    StructFields(&'a [mires_object::jir::types::FieldDescriptor]),
    EnumVariants {
        variants: &'a [mires_object::jir::types::VariantDescriptor],
        variant_idx: usize,
        field_idx: usize,
    },
}

impl FreshChildCursor<'_> {
    fn next_child(&mut self) -> Option<TypeId> {
        match self {
            Self::Single(slot) => slot.take(),
            Self::Slice(slice) => {
                let (&first, rest) = slice.split_first()?;
                *slice = rest;
                Some(first)
            }
            Self::StructFields(fields) => {
                let (first, rest) = fields.split_first()?;
                *fields = rest;
                Some(first.ty)
            }
            Self::EnumVariants {
                variants,
                variant_idx,
                field_idx,
            } => {
                while let Some(variant) = variants.get(*variant_idx) {
                    if let Some(field) = variant.fields.as_slice().get(*field_idx) {
                        *field_idx += 1;
                        return Some(field.ty);
                    }
                    *variant_idx += 1;
                    *field_idx = 0;
                }
                None
            }
        }
    }
}

enum FreshNode<'a> {
    Immediate(FreshHeight),
    Children(FreshChildCursor<'a>),
}

fn classify_fresh_node(table: &TypeTable, ty: TypeId) -> FreshNode<'_> {
    let Some(desc) = table.get(ty) else {
        return FreshNode::Immediate(FreshHeight::NotFresh);
    };
    if !desc.layout.is_sized()
        || desc.boundary() != PinnedBoundary::None
        || desc.js.crosses_transparent_union
    {
        return FreshNode::Immediate(FreshHeight::NotFresh);
    }
    if desc.layout.is_zst() {
        return FreshNode::Immediate(FreshHeight::Fresh { max_subdepth: 0 });
    }
    if let Some(inner) = desc.js.transparent {
        // Reject interior-mutability wrappers (`UnsafeCell<Aggregate>`, etc., which have
        // `needs_clone == true` and `is_freeze == false`), while allowing scalar transparent
        // wrappers (`NonZeroU32`, `Wrapping<u32>`) and `Freeze` link-time erased single-field
        // structs to recurse into their inner field type.
        if desc.js.needs_clone && !desc.js.is_freeze {
            return FreshNode::Immediate(FreshHeight::NotFresh);
        }
        return FreshNode::Children(FreshChildCursor::Single(Some(inner.ty)));
    }
    match &desc.kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. } => FreshNode::Immediate(FreshHeight::Fresh { max_subdepth: 0 }),
        TypeKind::Pattern(base) => FreshNode::Children(FreshChildCursor::Single(Some(*base))),
        TypeKind::Tuple(elems) => FreshNode::Children(FreshChildCursor::Slice(elems)),
        TypeKind::Array { element, .. } => {
            FreshNode::Children(FreshChildCursor::Single(Some(*element)))
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => FreshNode::Children(FreshChildCursor::StructFields(fields.as_slice())),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => FreshNode::Children(FreshChildCursor::EnumVariants {
            variants: variants.as_slice(),
            variant_idx: 0,
            field_idx: 0,
        }),
        TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Adt {
            kind: AdtKind::Union { .. } | AdtKind::Opaque,
            ..
        }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Opaque
        | TypeKind::Foreign(_)
        | TypeKind::Dynamic { .. }
        | TypeKind::Slice(_)
        | TypeKind::Str => FreshNode::Immediate(FreshHeight::NotFresh),
    }
}

/// Exact `O(|V| + |E|)` memoization cache for fresh-owned call-result type queries.
///
/// Computes each `TypeId`'s intrinsic [`FreshHeight`] once using an iterative 3-state
/// (`Visiting` / `Cached`) postorder walk without backtracking.
#[derive(Default)]
pub(crate) struct FreshOwnedTypeCache {
    entries: HashMap<TypeId, FreshCacheEntry>,
    container_entries: HashMap<TypeId, ContainerCacheEntry>,
}

impl FreshOwnedTypeCache {
    fn height(&mut self, table: &TypeTable, root: TypeId) -> FreshHeight {
        if !self.entries.is_empty() {
            if let Some(entry) = self.entries.get(&root).copied() {
                return match entry {
                    FreshCacheEntry::Cached(h) => h,
                    FreshCacheEntry::Visiting => FreshHeight::NotFresh,
                };
            }
        }
        struct Frame<'a> {
            ty: TypeId,
            cursor: FreshChildCursor<'a>,
            max_subdepth: u8,
        }
        let cursor = match classify_fresh_node(table, root) {
            FreshNode::Immediate(h) => {
                return h;
            }
            FreshNode::Children(cursor) => cursor,
        };
        self.entries.insert(root, FreshCacheEntry::Visiting);
        let mut stack = vec![Frame {
            ty: root,
            cursor,
            max_subdepth: 0,
        }];

        while let Some(top) = stack.last_mut() {
            if let Some(child) = top.cursor.next_child() {
                match self.entries.get(&child).copied() {
                    Some(FreshCacheEntry::Cached(FreshHeight::Fresh { max_subdepth: ch }))
                        if ch < MAX_FRESH_OWNED_DEPTH =>
                    {
                        top.max_subdepth = top.max_subdepth.max(ch + 1);
                    }
                    Some(FreshCacheEntry::Cached(_)) | Some(FreshCacheEntry::Visiting) => {
                        // Any `NotFresh`, height-16 child, or active cycle disqualifies every
                        // conjunctive ancestor currently on the stack.
                        for frame in stack.drain(..) {
                            self.entries
                                .insert(frame.ty, FreshCacheEntry::Cached(FreshHeight::NotFresh));
                        }
                        return FreshHeight::NotFresh;
                    }
                    None => match classify_fresh_node(table, child) {
                        FreshNode::Immediate(FreshHeight::Fresh { max_subdepth: ch }) => {
                            self.entries.insert(
                                child,
                                FreshCacheEntry::Cached(FreshHeight::Fresh { max_subdepth: ch }),
                            );
                            if ch < MAX_FRESH_OWNED_DEPTH {
                                top.max_subdepth = top.max_subdepth.max(ch + 1);
                            } else {
                                for frame in stack.drain(..) {
                                    self.entries.insert(
                                        frame.ty,
                                        FreshCacheEntry::Cached(FreshHeight::NotFresh),
                                    );
                                }
                                return FreshHeight::NotFresh;
                            }
                        }
                        FreshNode::Immediate(FreshHeight::NotFresh) => {
                            self.entries
                                .insert(child, FreshCacheEntry::Cached(FreshHeight::NotFresh));
                            for frame in stack.drain(..) {
                                self.entries.insert(
                                    frame.ty,
                                    FreshCacheEntry::Cached(FreshHeight::NotFresh),
                                );
                            }
                            return FreshHeight::NotFresh;
                        }
                        FreshNode::Children(child_cursor) => {
                            self.entries.insert(child, FreshCacheEntry::Visiting);
                            stack.push(Frame {
                                ty: child,
                                cursor: child_cursor,
                                max_subdepth: 0,
                            });
                        }
                    },
                }
            } else {
                let done = stack.pop().expect("invariant: stack non-empty");
                let h = FreshHeight::Fresh {
                    max_subdepth: done.max_subdepth,
                };
                self.entries.insert(done.ty, FreshCacheEntry::Cached(h));
                if let Some(parent) = stack.last_mut() {
                    if done.max_subdepth < MAX_FRESH_OWNED_DEPTH {
                        parent.max_subdepth = parent.max_subdepth.max(done.max_subdepth + 1);
                    } else {
                        for frame in stack.drain(..) {
                            self.entries
                                .insert(frame.ty, FreshCacheEntry::Cached(FreshHeight::NotFresh));
                        }
                        return FreshHeight::NotFresh;
                    }
                } else {
                    return h;
                }
            }
        }
        FreshHeight::NotFresh
    }

    pub(crate) fn is_fresh_at_depth(&mut self, table: &TypeTable, ty: TypeId, depth: u8) -> bool {
        self.height(table, ty).is_fresh_at_depth(depth)
    }

    pub(crate) fn is_fresh_owned_call_result_ty(&mut self, table: &TypeTable, ty: TypeId) -> bool {
        self.is_fresh_at_depth(table, ty, 0)
    }

    /// Like [`Self::is_fresh_owned_call_result_ty`], additionally recognizing canonical global
    /// owned/ref-counted containers (`Vec<T, Global>`, `String`, `Box<T, Global>`, `Rc`, `Arc`),
    /// direct non-cloning host handles (`JsValue`/`HostHandle`), immutable non-cloning references
    /// (`&str`/`&T`), and non-union structs/tuples/arrays/enums composed of them.
    pub(crate) fn is_fresh_owned_or_container_ty(&mut self, table: &TypeTable, ty: TypeId) -> bool {
        let Some(desc) = table.get(ty) else {
            return false;
        };
        if !desc.layout.is_sized()
            || desc.boundary() != PinnedBoundary::None
            || desc.js.crosses_transparent_union
            || is_ptr_or_ref(table, ty)
        {
            return false;
        }
        if desc.layout.is_zst() || is_owned_global_container(desc) {
            return true;
        }
        if self.is_fresh_owned_call_result_ty(table, ty) {
            return true;
        }
        self.container_field_ok(table, ty)
    }

    fn container_field_ok(&mut self, table: &TypeTable, root: TypeId) -> bool {
        if let Some(entry) = self.container_entries.get(&root).copied() {
            return match entry {
                ContainerCacheEntry::Cached(ok) => ok,
                ContainerCacheEntry::Visiting => false,
            };
        }
        struct Frame<'a> {
            ty: TypeId,
            cursor: FreshChildCursor<'a>,
        }
        let cursor = match classify_container_field_node(table, root) {
            ContainerFieldNode::Immediate(ok) => {
                self.container_entries
                    .insert(root, ContainerCacheEntry::Cached(ok));
                return ok;
            }
            ContainerFieldNode::Children(cursor) => cursor,
        };
        self.container_entries
            .insert(root, ContainerCacheEntry::Visiting);
        let mut stack = vec![Frame { ty: root, cursor }];

        while let Some(top) = stack.last_mut() {
            if let Some(child) = top.cursor.next_child() {
                match self.container_entries.get(&child).copied() {
                    Some(ContainerCacheEntry::Cached(true)) => {}
                    Some(ContainerCacheEntry::Cached(false))
                    | Some(ContainerCacheEntry::Visiting) => {
                        for frame in stack.drain(..) {
                            self.container_entries
                                .insert(frame.ty, ContainerCacheEntry::Cached(false));
                        }
                        return false;
                    }
                    None => match classify_container_field_node(table, child) {
                        ContainerFieldNode::Immediate(true) => {
                            self.container_entries
                                .insert(child, ContainerCacheEntry::Cached(true));
                        }
                        ContainerFieldNode::Immediate(false) => {
                            self.container_entries
                                .insert(child, ContainerCacheEntry::Cached(false));
                            for frame in stack.drain(..) {
                                self.container_entries
                                    .insert(frame.ty, ContainerCacheEntry::Cached(false));
                            }
                            return false;
                        }
                        ContainerFieldNode::Children(child_cursor) => {
                            if stack.len() >= usize::from(MAX_FRESH_OWNED_DEPTH) {
                                for frame in stack.drain(..) {
                                    self.container_entries
                                        .insert(frame.ty, ContainerCacheEntry::Cached(false));
                                }
                                return false;
                            }
                            self.container_entries
                                .insert(child, ContainerCacheEntry::Visiting);
                            stack.push(Frame {
                                ty: child,
                                cursor: child_cursor,
                            });
                        }
                    },
                }
            } else {
                let done = stack.pop().expect("invariant: stack non-empty");
                self.container_entries
                    .insert(done.ty, ContainerCacheEntry::Cached(true));
                if stack.is_empty() {
                    return true;
                }
            }
        }
        false
    }

    fn is_fresh_owned_call_kind_with_containers(
        &mut self,
        kind: &OpKind,
        res_ty: TypeId,
        table: &TypeTable,
    ) -> bool {
        match kind {
            OpKind::Call {
                callee, semantic, ..
            } => {
                matches!(
                    callee,
                    RCallee::Direct { .. } | RCallee::Indirect { .. } | RCallee::Virtual { .. }
                ) && matches!(semantic, CallSemantic::Ordinary | CallSemantic::Standard(_))
                    && self.is_fresh_owned_or_container_ty(table, res_ty)
            }
            OpKind::NativeVec(nv)
                if !matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::FromRawParts { .. }
                ) =>
            {
                self.is_fresh_owned_or_container_ty(table, res_ty)
            }
            OpKind::SoaVec(_) => self.is_fresh_owned_or_container_ty(table, res_ty),
            _ => false,
        }
    }
}

/// Whether a by-value Rust call result of type `ty` is guaranteed to be a freshly owned value with
/// no interior references, raw pointers, unions, or transparent cloning wrappers (`UnsafeCell<T>`).
#[cfg(test)]
pub(crate) fn is_fresh_owned_call_result_ty(table: &TypeTable, ty: TypeId) -> bool {
    FreshOwnedTypeCache::default().is_fresh_owned_call_result_ty(table, ty)
}

/// Computes which values are ONLY observed by `Discriminant` and disjoint `Field` ops (never
/// duplicated on any cloning `(variant, field)` pair and never used in terminators/Invoke ops),
/// allowing disjoint cloning fields of a fresh-owned aggregate to stay fresh-owned.
pub(crate) fn compute_disjoint_field_ok(
    func: &Func,
    table: &TypeTable,
    total_uses: &[usize],
) -> Vec<bool> {
    let n_values = func.values.len();
    let mut plain_use_count = vec![0usize; n_values];
    let mut field_only_ok = vec![true; n_values];
    let mut seen_cloning_fields: Vec<Vec<(Option<u32>, u32)>> = vec![Vec::new(); n_values];
    for block in &func.blocks {
        for op in &block.plain_ops {
            let mut handled = false;
            match &op.kind {
                OpKind::Discriminant(base) => {
                    let bi = base.0 as usize;
                    if bi < n_values {
                        plain_use_count[bi] += 1;
                    }
                    handled = true;
                }
                OpKind::Drop {
                    root: Root::Value(base),
                    path,
                    glue: DropGlue::None,
                } if path.is_empty() => {
                    let bi = base.0 as usize;
                    if bi < n_values {
                        plain_use_count[bi] += 1;
                    }
                    handled = true;
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => {
                    let bi = base.0 as usize;
                    if bi < n_values {
                        plain_use_count[bi] += 1;
                        let needs_clone = op
                            .result
                            .is_some_and(|r| table.needs_clone(func.values[r].ty));
                        if needs_clone {
                            let key = (*variant, *field);
                            if seen_cloning_fields[bi].contains(&key) {
                                field_only_ok[bi] = false;
                            } else {
                                seen_cloning_fields[bi].push(key);
                            }
                        }
                    }
                    handled = true;
                }
                _ => {}
            }
            if !handled {
                op.kind.for_each_use(|v| {
                    let vi = v.0 as usize;
                    if vi < n_values {
                        field_only_ok[vi] = false;
                    }
                });
            }
        }
    }
    (0..n_values)
        .map(|i| {
            if !field_only_ok[i] || plain_use_count[i] == 0 || plain_use_count[i] != total_uses[i] {
                return false;
            }
            is_disjoint_field_aggregate_ty(table, func.values[ValueId(i as u32)].ty)
        })
        .collect()
}

/// Traces a value upward through `Move` and `Field` to its local ownership root, also recording
/// the outermost field index directly projected off `root` (if any) for disjoint-field checks.
pub(crate) fn trace_ownership_root(
    func: &Func,
    du: &DefUse,
    fresh: &[bool],
    v: ValueId,
) -> (ValueId, Option<(Option<u32>, u32)>) {
    let mut cur = v;
    let mut top_field: Option<(Option<u32>, u32)> = None;
    for _ in 0..16 {
        match du.def_kind(func, cur) {
            Some(OpKind::Move(src)) if fresh[src.0 as usize] => {
                cur = *src;
            }
            Some(OpKind::Field {
                base,
                variant,
                field,
            }) if fresh[base.0 as usize] => {
                top_field = Some((*variant, *field));
                cur = *base;
            }
            _ => break,
        }
    }
    (cur, top_field)
}

/// Collects all members of `root`'s `Move`/`Field` family, tagged with the outermost field
/// `(variant, field)` projected directly from `root` (`None` means the whole `root`).
pub(crate) fn collect_family(
    func: &Func,
    sites: &[Vec<UseLoc>],
    root: ValueId,
) -> BTreeMap<ValueId, Option<(Option<u32>, u32)>> {
    let mut family: BTreeMap<ValueId, Option<(Option<u32>, u32)>> = BTreeMap::new();
    let mut queue = VecDeque::new();
    family.insert(root, None);
    queue.push_back((root, None));

    while let Some((val, top_field)) = queue.pop_front() {
        for &loc in &sites[val.0 as usize] {
            let UseLoc::Op(bb, oi) = loc else {
                continue;
            };
            let Some(op) = func.blocks[bb].op(oi) else {
                continue;
            };
            let Some(res) = op.result else {
                continue;
            };
            let next_tag = match &op.kind {
                OpKind::Move(src) if *src == val => Some(top_field),
                OpKind::Field {
                    base,
                    variant,
                    field,
                } if *base == val => Some(top_field.or(Some((*variant, *field)))),
                _ => None,
            };
            if let Some(tag) = next_tag {
                if let std::collections::btree_map::Entry::Vacant(slot) = family.entry(res) {
                    slot.insert(tag);
                    queue.push_back((res, tag));
                }
            }
        }
    }
    family
}

/// Whether two top-level field tags on the same `root` could overlap.
pub(crate) fn field_tags_overlap(
    a: Option<(Option<u32>, u32)>,
    b: Option<(Option<u32>, u32)>,
) -> bool {
    match (a, b) {
        (Some(fa), Some(fb)) => fa == fb,
        _ => true,
    }
}

/// Whether `op` could mutate memory or move `src`, acting as a barrier against forwarding a
/// read-only/copy-only `Copy(src)` past `op`.
pub(crate) fn is_copy_forward_barrier(op: &Op, src: ValueId) -> bool {
    matches!(op.kind, OpKind::Move(v) if v == src) || op.kind.effects().may_mutate_memory()
}

/// Verifies that every CFG path from `(def_block, def_idx)` to every site in `barrier_sites` is
/// dominated by `def_block` and free of [`is_copy_forward_barrier`] ops for `src`.
///
/// Returns `Some(None)` on the same-block fast path, `Some(Some(reach_end))` on the cross-block
/// path (where `reach_end[b]` marks blocks whose end can reach at least one barrier site without
/// passing through `def_block`), or `None` if any path hits a barrier or fails dominance.
pub(crate) fn check_barrier_free_from(
    func: &Func,
    cfg: &Cfg,
    def_block: RBlockId,
    def_idx: usize,
    src: ValueId,
    barrier_sites: &[(RBlockId, usize)],
) -> Option<Option<Vec<bool>>> {
    let is_barrier = |op: &Op| is_copy_forward_barrier(op, src);

    if barrier_sites.iter().all(|&(ub, _)| ub == def_block) {
        let plain_len = func.blocks[def_block].plain_ops.len();
        let mut max_ui = def_idx;
        for &(_, ui) in barrier_sites {
            if ui <= def_idx || ui >= plain_len {
                return None;
            }
            max_ui = max_ui.max(ui);
        }
        if func.blocks[def_block].plain_ops[def_idx + 1..max_ui]
            .iter()
            .any(is_barrier)
        {
            return None;
        }
        return Some(None);
    }

    let doms = &cfg.doms;
    if !doms.is_reachable(def_block) {
        return None;
    }

    let n_blocks = func.blocks.len();
    let mut reach_end = vec![false; n_blocks];
    let mut reach_start = vec![false; n_blocks];
    let mut worklist: Vec<RBlockId> = Vec::new();

    for &(ub, ui) in barrier_sites {
        if !doms.is_reachable(ub) || ui >= func.blocks[ub].plain_ops.len() {
            return None;
        }
        if ub == def_block {
            if ui <= def_idx {
                return None;
            }
            if func.blocks[def_block].plain_ops[def_idx + 1..ui]
                .iter()
                .any(is_barrier)
            {
                return None;
            }
        } else {
            if !doms.dominates(def_block, ub) {
                return None;
            }
            if func.blocks[ub].plain_ops[..ui].iter().any(is_barrier) {
                return None;
            }
            if !reach_start[ub.0 as usize] {
                reach_start[ub.0 as usize] = true;
                worklist.push(ub);
            }
        }
    }

    while let Some(b) = worklist.pop() {
        for pred in cfg.reachable_preds(b) {
            let p_idx = pred.0 as usize;
            if reach_end[p_idx] {
                continue;
            }
            reach_end[p_idx] = true;
            if pred == def_block {
                if func.blocks[def_block]
                    .all_ops()
                    .skip(def_idx + 1)
                    .any(is_barrier)
                {
                    return None;
                }
            } else {
                if func.blocks[pred].all_ops().any(is_barrier) {
                    return None;
                }
                if !reach_start[p_idx] {
                    reach_start[p_idx] = true;
                    worklist.push(pred);
                }
            }
        }
    }

    Some(Some(reach_end))
}

/// Returns `true` iff `use_bb` cannot reach `use_bb` along CFG edges without passing through
/// `origin_bb`, proving that a `Move` in `use_bb` of a value defined in `origin_bb` executes at
/// most once per definition (satisfying `check_moves` and avoiding loop-aliasing).
pub(crate) fn single_exec_per_origin(cfg: &Cfg, origin_bb: RBlockId, use_bb: RBlockId) -> bool {
    if origin_bb == use_bb {
        return true;
    }
    let n_blocks = cfg.doms.rpo.len().max(cfg.doms.preds.len());
    let mut visited: BitSet<RBlockId> = BitSet::with_capacity(n_blocks);
    let mut stack: Vec<RBlockId> = Vec::new();
    for pred in cfg.reachable_preds(use_bb) {
        if pred == origin_bb {
            continue;
        }
        if pred == use_bb {
            return false;
        }
        if visited.insert(pred) {
            stack.push(pred);
        }
    }
    while let Some(b) = stack.pop() {
        for pred in cfg.reachable_preds(b) {
            if pred == origin_bb {
                continue;
            }
            if pred == use_bb {
                return false;
            }
            if visited.insert(pred) {
                stack.push(pred);
            }
        }
    }
    true
}

/// Whether `ty` peels to an immutable Rust reference (`&T`) whose pointee is not `dyn Trait`.
pub(crate) fn is_immutable_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    matches!(
        table.get(peeled).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if !matches!(
            table.get(table.peeled(*pointee)).map(|p| &p.kind),
            Some(TypeKind::Dynamic { .. })
        )
    )
}

#[inline]
fn path_uses_val(path: &[Proj], v: ValueId) -> bool {
    path.iter().any(|p| matches!(p, Proj::Index(i) if *i == v))
}

/// Verifies that every CFG path starting right after `(def_block, def_idx)` and ending at any
/// `(ub, ui)` in `barrier_sites` or at the terminator of any block in `edge_exits` is free of
/// [`is_copy_forward_barrier`] ops for `src` — even when `ub` is at or below a `Goto`/`Switch`
/// CFG merge not dominated by `def_block`.
///
/// Fails closed (`None`) if any barrier site is in `def_block` at or before `def_idx`, is out of
/// bounds, is unreachable from `(def_block, def_idx)`, or has any barrier along any reachable
/// path (including loop-back paths through `def_block`).
pub(crate) fn check_barrier_free_from_cfg(
    func: &Func,
    cfg: &Cfg,
    def_block: RBlockId,
    def_idx: usize,
    src: ValueId,
    barrier_sites: &[(RBlockId, usize)],
    edge_exits: &[RBlockId],
) -> Option<Option<Vec<bool>>> {
    if edge_exits.is_empty() {
        return check_barrier_free_from(func, cfg, def_block, def_idx, src, barrier_sites);
    }

    let is_barrier = |op: &Op| is_copy_forward_barrier(op, src);
    let doms = &cfg.doms;
    if !doms.is_reachable(def_block) {
        return None;
    }

    let n_blocks = func.blocks.len();
    // Forward reachability from `def_block`'s outgoing CFG edges (`fwd_entry[b]` means `b`'s block
    // entry is reachable by >= 1 CFG edge starting after `(def_block, def_idx)`).
    let mut fwd_entry = vec![false; n_blocks];
    let mut fwd_work: Vec<RBlockId> = Vec::new();
    func.blocks[def_block].term.for_each_succ(|succ| {
        let si = succ.0 as usize;
        if si < n_blocks && doms.is_reachable(succ) && !fwd_entry[si] {
            fwd_entry[si] = true;
            fwd_work.push(succ);
        }
    });
    while let Some(b) = fwd_work.pop() {
        func.blocks[b].term.for_each_succ(|succ| {
            let si = succ.0 as usize;
            if si < n_blocks && doms.is_reachable(succ) && !fwd_entry[si] {
                fwd_entry[si] = true;
                fwd_work.push(succ);
            }
        });
    }

    let def_in_cycle = fwd_entry[def_block.0 as usize];
    let mut reach_end = vec![false; n_blocks];
    let mut reach_start = vec![false; n_blocks];
    let mut worklist: Vec<RBlockId> = Vec::new();

    for &(ub, ui) in barrier_sites {
        let u_idx = ub.0 as usize;
        if u_idx >= n_blocks || !doms.is_reachable(ub) || ui >= func.blocks[ub].plain_ops.len() {
            return None;
        }
        if ub == def_block {
            if ui <= def_idx {
                return None;
            }
            if func.blocks[def_block].plain_ops[def_idx + 1..ui]
                .iter()
                .any(is_barrier)
            {
                return None;
            }
            if def_in_cycle {
                if func.blocks[def_block].plain_ops[..ui]
                    .iter()
                    .any(is_barrier)
                {
                    return None;
                }
                if !reach_start[u_idx] {
                    reach_start[u_idx] = true;
                    worklist.push(ub);
                }
            }
        } else {
            if !fwd_entry[u_idx] {
                return None;
            }
            if func.blocks[ub].plain_ops[..ui].iter().any(is_barrier) {
                return None;
            }
            if !reach_start[u_idx] {
                reach_start[u_idx] = true;
                worklist.push(ub);
            }
        }
    }

    for &eb in edge_exits {
        let e_idx = eb.0 as usize;
        if e_idx >= n_blocks || !doms.is_reachable(eb) {
            return None;
        }
        if eb == def_block {
            if func.blocks[def_block]
                .all_ops()
                .skip(def_idx + 1)
                .any(is_barrier)
            {
                return None;
            }
            reach_end[e_idx] = true;
            if def_in_cycle {
                if func.blocks[def_block].plain_ops[..def_idx]
                    .iter()
                    .any(is_barrier)
                {
                    return None;
                }
                if !reach_start[e_idx] {
                    reach_start[e_idx] = true;
                    worklist.push(eb);
                }
            }
        } else {
            if !fwd_entry[e_idx] {
                return None;
            }
            if func.blocks[eb].all_ops().any(is_barrier) {
                return None;
            }
            reach_end[e_idx] = true;
            if !reach_start[e_idx] {
                reach_start[e_idx] = true;
                worklist.push(eb);
            }
        }
    }

    while let Some(b) = worklist.pop() {
        for pred in cfg.reachable_preds(b) {
            let p_idx = pred.0 as usize;
            if pred != def_block && !fwd_entry[p_idx] {
                continue;
            }
            if reach_end[p_idx] {
                continue;
            }
            reach_end[p_idx] = true;
            if pred == def_block {
                if func.blocks[def_block]
                    .all_ops()
                    .skip(def_idx + 1)
                    .any(is_barrier)
                {
                    return None;
                }
                if def_in_cycle {
                    if func.blocks[def_block].plain_ops[..def_idx]
                        .iter()
                        .any(is_barrier)
                    {
                        return None;
                    }
                    if !reach_start[p_idx] {
                        reach_start[p_idx] = true;
                        worklist.push(pred);
                    }
                }
            } else {
                if func.blocks[pred].all_ops().any(is_barrier) {
                    return None;
                }
                if !reach_start[p_idx] {
                    reach_start[p_idx] = true;
                    worklist.push(pred);
                }
            }
        }
    }

    Some(Some(reach_end))
}

/// Returns `true` iff `tree` is a fieldless `none_variant` constant of a primitive-niche enum
/// (`NullNiche`, `SentinelNiche`, or `ZeroNicheU32`). Such constants lower to immutable JS
/// primitives (`null`, `$sn`, `0`) rather than hoisted mutable objects.
fn is_primitive_none_variant_const(table: &TypeTable, ty: TypeId, tree: &ConstTree) -> bool {
    let ConstTree::Variant { variant, fields } = tree else {
        return false;
    };
    if !fields.is_empty() {
        return false;
    }
    matches!(
        table.enum_repr(table.peeled(ty)),
        Some(EnumRepr::Specialized(
            SpecializedEnumRepr::NullNiche { none_variant, .. }
                | SpecializedEnumRepr::SentinelNiche { none_variant, .. }
                | SpecializedEnumRepr::ZeroNicheU32 { none_variant, .. }
        )) if *variant == none_variant
    )
}

fn is_pure_between_take_and_store(kind: &OpKind) -> bool {
    let fx = kind.effects();
    if fx.is_effect_barrier() || fx.reads_spill() {
        return false;
    }
    !matches!(
        kind,
        OpKind::Deref(_)
            | OpKind::CellLoad(_)
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
    )
}

fn peel_ptr_in_func(
    func: &Func,
    table: &TypeTable,
    def_site: &[Option<(RBlockId, usize)>],
    mut v: ValueId,
) -> ValueId {
    for _ in 0..8 {
        let Some((bb, oi)) = def_site.get(v.0 as usize).copied().flatten() else {
            break;
        };
        match &func.blocks[bb].plain_ops[oi].kind {
            OpKind::Copy(inner)
            | OpKind::Move(inner)
            | OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                v: inner,
                ..
            } => v = *inner,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: inner,
                from,
                to,
            } if table.pointee(*from).is_some()
                && table.pointee(*to).is_some()
                && table.peeled(table.pointee(*from).unwrap_or(*from))
                    == table.peeled(table.pointee(*to).unwrap_or(*to)) =>
            {
                v = *inner;
            }
            OpKind::BorrowView {
                root: Root::Value(inner),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(inner),
                path,
                ..
            } if matches!(path.as_slice(), [Proj::Deref]) => {
                v = *inner;
            }
            _ => break,
        }
    }
    v
}

fn same_ptr_in_func(
    func: &Func,
    table: &TypeTable,
    def_site: &[Option<(RBlockId, usize)>],
    a: ValueId,
    b: ValueId,
) -> bool {
    let pa = peel_ptr_in_func(func, table, def_site, a);
    let pb = peel_ptr_in_func(func, table, def_site, b);
    if pa == pb {
        return true;
    }
    let view_place = |v: ValueId| -> Option<(Root, &[Proj])> {
        let (bb, oi) = def_site.get(v.0 as usize).copied().flatten()?;
        match &func.blocks[bb].plain_ops[oi].kind {
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                Some((*root, path.as_slice()))
            }
            _ => None,
        }
    };
    matches!(
        (view_place(pa), view_place(pb)),
        (Some((ra, path_a)), Some((rb, path_b))) if ra == rb && path_a == path_b
    )
}

/// Elides same-block slot-take / field-replace / cell-take copies (`Option::take`, `mem::replace`):
/// - Form A: `old = Deref(ptr); cp = Copy(old); <pure non-mem>; StoreThrough { ptr: ptr2, v: repl }`
///   when `!table.is_indirect(ty)` and `ptr`/`ptr2` are `PointerForm::Slot` pointers to the same
///   slot (including `*const T` read + `*mut T` write from `mem::replace` / `Option::take` when
///   `ty` is move-only `needs_drop` or the peeled root is `&mut T`).
/// - Form B: `old = Field(base, v, f); cp = Copy(old); <pure non-mem>; SetField { base, v, f, v: repl }`
///   when `base` is a non-union aggregate, `(v, f)` is a non-transparent field, and either
///   `!table.is_indirect(ty)` or `ty` is move-only (`needs_drop`), with no sibling read of the
///   same `(base, v, f)` in `func`.
/// - Form C: `old = CellLoad(cell); cp = Copy(old); <pure non-mem>; CellStore { cell, v: repl }`
///   when `!table.is_indirect(ty)` and either `ty` is move-only (`needs_drop`) or `cell` is never
///   borrowed in `func`.
#[expect(
    clippy::too_many_lines,
    reason = "audits same-block slot, field, and cell take-and-replace patterns with fail-closed aliasing checks"
)]
fn elide_same_block_slot_take_copies(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &Cfg,
    real_uses: &[usize],
    moved_srcs: &mut BTreeSet<ValueId>,
) -> bool {
    let n_values = func.values.len();
    let mut def_site: Vec<Option<(RBlockId, usize)>> = vec![None; n_values];
    let mut cell_borrowed: Vec<bool> = vec![false; func.cells.len()];
    for (bb, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let Some(res) = op.result {
                if let Some(slot) = def_site.get_mut(res.0 as usize) {
                    *slot = Some((bb, oi));
                }
            }
            if let OpKind::BorrowView {
                root: Root::Cell(c),
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                ..
            } = op.kind
            {
                if let Some(slot) = cell_borrowed.get_mut(c.0 as usize) {
                    *slot = true;
                }
            }
        }
        if let Some(inv) = block.invoke_op() {
            if let OpKind::BorrowView {
                root: Root::Cell(c),
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                ..
            } = inv.kind
            {
                if let Some(slot) = cell_borrowed.get_mut(c.0 as usize) {
                    *slot = true;
                }
            }
        }
    }

    let mut rewrites: Vec<(RBlockId, usize, ValueId)> = Vec::new();
    for &bb in &cfg.doms.rpo {
        let ops = &func.blocks[bb].plain_ops;
        for (copy_idx, op) in ops.iter().enumerate() {
            let (Some(cp), OpKind::Copy(old_ref)) = (op.result, &op.kind) else {
                continue;
            };
            let old = *old_ref;
            let res_def = func.values[cp];
            let old_def = func.values[old];
            if res_def.carrier != Carrier::Baseline
                || old_def.carrier != Carrier::Baseline
                || res_def.ty != old_def.ty
                || !table.needs_clone(res_def.ty)
                || real_uses.get(old.0 as usize).copied() != Some(1)
            {
                continue;
            }
            let ty = res_def.ty;
            let Some(ty_desc) = table.get(ty) else {
                continue;
            };
            if !ty_desc.layout.is_sized()
                || ty_desc.layout.is_zst()
                || ty_desc.boundary() != PinnedBoundary::None
                || !is_disjoint_field_aggregate_ty(table, ty)
            {
                continue;
            }
            let Some((old_bb, old_idx)) = def_site.get(old.0 as usize).copied().flatten() else {
                continue;
            };
            if old_bb != bb || old_idx >= copy_idx {
                continue;
            }

            enum TakeTarget {
                SlotDeref(ValueId),
                FieldReplace {
                    base: ValueId,
                    variant: Option<u32>,
                    field: u32,
                },
                CellReplace(CellId),
            }

            let take_target = match &ops[old_idx].kind {
                OpKind::Deref(ptr) => {
                    if table.is_indirect(ty) {
                        continue;
                    }
                    let ptr_ty = table.peeled(func.values[*ptr].ty);
                    if table.pointer_form(ptr_ty) != Some(PointerForm::Slot) {
                        continue;
                    }
                    let peeled_root = peel_ptr_in_func(func.as_func(), table, &def_site, *ptr);
                    let root_is_mut_ref = matches!(
                        table.get(table.peeled(func.values[peeled_root].ty)).map(|d| &d.kind),
                        Some(TypeKind::Reference {
                            mutable: true,
                            pointee,
                        }) if table.peeled(*pointee) == table.peeled(ty)
                    );
                    let ptr_ok = match table.get(ptr_ty).map(|d| &d.kind) {
                        Some(TypeKind::Reference {
                            mutable: true,
                            pointee,
                        }) => table.peeled(*pointee) == table.peeled(ty),
                        Some(TypeKind::RawPointer { pointee, .. }) => {
                            (ty_desc.layout.needs_drop() || root_is_mut_ref)
                                && table.peeled(*pointee) == table.peeled(ty)
                        }
                        _ => false,
                    };
                    if !ptr_ok {
                        continue;
                    }
                    TakeTarget::SlotDeref(*ptr)
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => {
                    if table.is_indirect(ty) && !ty_desc.layout.needs_drop() {
                        continue;
                    }
                    let base_ty = func.values[*base].ty;
                    if !is_disjoint_field_aggregate_ty(table, base_ty)
                        || table.crosses_transparent_union(base_ty)
                    {
                        continue;
                    }
                    let Some(fd) = table.field(base_ty, variant.map(VariantIdx), FieldIdx(*field))
                    else {
                        continue;
                    };
                    if matches!(fd.key, FieldKey::Transparent)
                        || table.is_zst(fd.ty)
                        || table.crosses_transparent_union(fd.ty)
                        || table.peeled(fd.ty) != table.peeled(ty)
                    {
                        continue;
                    }
                    // Fail closed if another `Field` op reads the same `(base, variant, field)`.
                    let has_sibling_read = func.blocks.iter().any(|b| {
                        b.plain_ops.iter().any(|o| {
                            o.result != Some(old)
                                && matches!(
                                    o.kind,
                                    OpKind::Field {
                                        base: b2,
                                        variant: v2,
                                        field: f2,
                                    } if b2 == *base && v2 == *variant && f2 == *field
                                )
                        })
                    });
                    if has_sibling_read {
                        continue;
                    }
                    TakeTarget::FieldReplace {
                        base: *base,
                        variant: *variant,
                        field: *field,
                    }
                }
                OpKind::CellLoad(cell) => {
                    if table.is_indirect(ty) {
                        continue;
                    }
                    if !ty_desc.layout.needs_drop()
                        && cell_borrowed.get(cell.0 as usize).copied().unwrap_or(true)
                    {
                        continue;
                    }
                    TakeTarget::CellReplace(*cell)
                }
                _ => continue,
            };

            let op_touches_old_or_cp = |kind: &OpKind| -> bool {
                if matches!(
                    kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    return false;
                }
                let mut touches = false;
                kind.for_each_use(|u| {
                    if u == old || u == cp {
                        touches = true;
                    }
                });
                touches
            };

            // Verify `(old_idx + 1)..copy_idx` is strictly pure and never touches `old` or `cp`.
            let prefix_ok = ops[old_idx + 1..copy_idx].iter().all(|mid| {
                !op_touches_old_or_cp(&mid.kind) && is_pure_between_take_and_store(&mid.kind)
            });
            if !prefix_ok {
                continue;
            }

            // Scan forward from `copy_idx + 1` for the matching overwriting store before any
            // memory read, call, effect, or use of `old`/`cp`.
            let mut matched = false;
            for later in &ops[copy_idx + 1..] {
                match (&take_target, &later.kind) {
                    (TakeTarget::SlotDeref(ptr), OpKind::StoreThrough { ptr: ptr2, v: repl }) => {
                        let ptr2_ty = table.peeled(func.values[*ptr2].ty);
                        let ptr2_is_mut_slot = table.pointer_form(ptr2_ty)
                            == Some(PointerForm::Slot)
                            && matches!(
                                table.get(ptr2_ty).map(|d| &d.kind),
                                Some(
                                    TypeKind::Reference {
                                        mutable: true,
                                        pointee,
                                    } | TypeKind::RawPointer {
                                        mutable: true,
                                        pointee,
                                    }
                                ) if table.peeled(*pointee) == table.peeled(ty)
                            );
                        if *repl != old
                            && *repl != cp
                            && ptr2_is_mut_slot
                            && same_ptr_in_func(func.as_func(), table, &def_site, *ptr, *ptr2)
                        {
                            matched = true;
                        }
                        break;
                    }
                    (
                        TakeTarget::FieldReplace {
                            base,
                            variant,
                            field,
                        },
                        OpKind::SetField {
                            base: b2,
                            variant: v2,
                            field: f2,
                            v: repl,
                        },
                    ) => {
                        if *b2 == *base
                            && *v2 == *variant
                            && *f2 == *field
                            && *repl != old
                            && *repl != cp
                        {
                            matched = true;
                        }
                        break;
                    }
                    (TakeTarget::CellReplace(cell), OpKind::CellStore { cell: c2, v: repl }) => {
                        if *c2 == *cell && *repl != old && *repl != cp {
                            matched = true;
                        }
                        break;
                    }
                    _ => {}
                }
                if op_touches_old_or_cp(&later.kind) || !is_pure_between_take_and_store(&later.kind)
                {
                    break;
                }
            }

            if matched {
                rewrites.push((bb, copy_idx, old));
            }
        }
    }

    if rewrites.is_empty() {
        return false;
    }
    for (bb, copy_idx, old) in rewrites {
        func.plain_ops_mut(bb)[copy_idx].kind = OpKind::Move(old);
        moved_srcs.insert(old);
    }
    true
}

/// Variant of [`elide_same_block_fresh_and_readonly_copies`] reusing a caller-supplied
/// [`FreshOwnedTypeCache`] across optimizer rounds, tracking mutations through [`FuncMut`] so
/// read-only no-op runs never mark the function dirty.
#[cfg(test)]
pub(crate) fn elide_same_block_fresh_and_readonly_copies_with_cache(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &mut CfgCache,
    fresh_types: &mut FreshOwnedTypeCache,
) -> bool {
    elide_same_block_fresh_and_readonly_copies_with_cache_and_interns(
        func,
        table,
        None,
        cfg,
        fresh_types,
    )
}

/// Like [`elide_same_block_fresh_and_readonly_copies_with_cache`], additionally consulting
/// `interns` to audit local non-escaping pointer intrinsics (`copy`, `write_via_move`, `offset`).
#[expect(
    clippy::too_many_lines,
    reason = "same-block fresh-owned propagation plus deferred path-sensitive dead-source move pass"
)]
pub(crate) fn elide_same_block_fresh_and_readonly_copies_with_cache_and_interns(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &mut CfgCache,
    fresh_types: &mut FreshOwnedTypeCache,
) -> bool {
    if !has_any_clone_copy(func.as_func(), table) {
        return false;
    }

    let cfg_ref = cfg.get(func.as_func());
    let n_values = func.values.len();
    let n_blocks = func.blocks.len();
    let mut total_uses = vec![0usize; n_values];
    let mut noop_drop_uses = vec![0usize; n_values];
    for block in &func.blocks {
        for op in &block.plain_ops {
            if let OpKind::Drop {
                root: Root::Value(v),
                path,
                glue: DropGlue::None,
            } = &op.kind
            {
                if path.is_empty() {
                    if let Some(slot) = noop_drop_uses.get_mut(v.0 as usize) {
                        *slot += 1;
                    }
                }
            }
        }
        block.for_each_use(|v| {
            if let Some(slot) = total_uses.get_mut(v.0 as usize) {
                *slot += 1;
            }
        });
    }
    let real_uses: Vec<usize> = total_uses
        .iter()
        .zip(noop_drop_uses.iter())
        .map(|(&t, &d)| t.saturating_sub(d))
        .collect();

    let mut moved_srcs: BTreeSet<ValueId> = BTreeSet::new();
    let mut changed =
        elide_same_block_slot_take_copies(func, table, cfg_ref, &real_uses, &mut moved_srcs);
    changed |= forward_readonly_copies(func, table, cfg_ref, &mut total_uses);
    let real_uses: Vec<usize> = total_uses
        .iter()
        .zip(noop_drop_uses.iter())
        .map(|(&t, &d)| t.saturating_sub(d))
        .collect();

    // Precompute incoming `(pred_block, edge_args)` for reachable blocks so fresh-owned values can
    // propagate across non-loop block-parameter merges.
    let mut incoming_edges: Vec<Vec<(RBlockId, Vec<ValueId>)>> = vec![Vec::new(); n_blocks];
    for &bb in &cfg_ref.doms.rpo {
        for (target, args) in func.blocks[bb].term.edges() {
            let ti = target.0 as usize;
            if ti < n_blocks && !args.is_empty() {
                incoming_edges[ti].push((bb, args.to_vec()));
            }
        }
    }

    let disjoint_field_ok = compute_disjoint_field_ok(func.as_func(), table, &total_uses);

    let mut fresh_owned = vec![false; n_values];
    // Immutable primitive/niche-`None` constants (`null`/`$sn`/`0` or `!needs_clone`), safe to
    // embed in fresh `Aggregate`s or merge into non-loop `BlockParam`s without single-use checks.
    let mut prim_const = vec![false; n_values];
    // For every `fresh_owned[v]`, `origin_block[v] = Some(b_orig)` records the CFG block where `v`
    // is uniquely fresh-owned (same-block or single-use consumption).
    let mut origin_block: Vec<Option<RBlockId>> = vec![None; n_values];
    // Path-sensitive owned-source tracking (`owned_origin[v] = Some(b_orig)`): includes multi-use
    // uniquely owned values (e.g. a `needs_drop` entry parameter read via scalar `Field` in entry
    // and moved in mutually exclusive `Switch` arms, or a freshly constructed/copied aggregate
    // observed via pure nested scalar/discriminant reads or mutated in place via non-escaping
    // `SetField`/`BorrowView`) whose final `OpKind::Copy` on a CFG path can still be rewritten to
    // `OpKind::Move` once path-sensitive liveness proves zero subsequent uses.
    let mut owned_origin: Vec<Option<RBlockId>> = vec![None; n_values];
    let mut owned_link: Vec<Option<OwnedLink>> = vec![None; n_values];

    // Seed uniquely owned move-only (`needs_drop`) by-value function entry parameters (such as
    // `Payload` / `Issue` / `Vec` / `String` aggregates) when `ENTRY` has no incoming back-edge.
    // Move-only by-value parameters cannot alias sibling `&mut` parameters in sound Rust.
    if cfg_ref
        .doms
        .preds
        .get(RBlockId(0))
        .is_none_or(Vec::is_empty)
    {
        for &param in &func.blocks[RBlockId(0)].params {
            let pi = param.0 as usize;
            let p_def = func.values[param];
            if p_def.carrier != Carrier::Baseline || is_ptr_or_ref(table, p_def.ty) {
                continue;
            }
            if let Some(desc) = table.get(p_def.ty) {
                if desc.layout.is_sized()
                    && desc.layout.needs_drop()
                    && desc.boundary() == PinnedBoundary::None
                    && !desc.js.crosses_transparent_union
                    && fresh_types.is_fresh_owned_or_container_ty(table, p_def.ty)
                {
                    owned_origin[pi] = Some(RBlockId(0));
                    if real_uses.get(pi).copied() == Some(1)
                        || disjoint_field_ok.get(pi).copied().unwrap_or(false)
                    {
                        fresh_owned[pi] = true;
                        origin_block[pi] = Some(RBlockId(0));
                    }
                }
            }
        }
    }

    // Seed `RTerm::Invoke { op: Call(..), normal: (n_blk, _) }` results into `n_blk` when `n_blk`
    // is a private non-entry continuation (`preds == [b_id]` and `normal != unwind`), so a
    // single-use `Copy(call_res)` in the immediate normal continuation behaves like a same-block
    // `Call`.
    for (b_id, block) in func.blocks.iter_enumerated() {
        if let RTerm::Invoke { op, normal, unwind } = &block.term {
            let n_blk = normal.block;
            let u_blk = unwind.block;
            if n_blk.0 != 0
                && n_blk != b_id
                && n_blk != u_blk
                && cfg_ref.reachable_preds(n_blk).eq(std::iter::once(b_id))
            {
                if let Some(res) = op.result {
                    let ri = res.0 as usize;
                    let res_def = func.values[res];
                    if res_def.carrier == Carrier::Baseline
                        && fresh_types
                            .is_fresh_owned_call_kind_with_containers(&op.kind, res_def.ty, table)
                    {
                        owned_origin[ri] = Some(n_blk);
                        if real_uses.get(ri).copied() == Some(1)
                            || disjoint_field_ok.get(ri).copied().unwrap_or(false)
                        {
                            origin_block[ri] = Some(n_blk);
                            fresh_owned[ri] = true;
                        }
                    }
                }
            }
        }
    }

    let is_unique_fresh_at = |v: ValueId,
                              b_use: RBlockId,
                              real_uses: &[usize],
                              fresh_owned: &[bool],
                              origin_block: &[Option<RBlockId>]|
     -> bool {
        let vi = v.0 as usize;
        real_uses.get(vi).copied() == Some(1)
            && fresh_owned.get(vi).copied().unwrap_or(false)
            && origin_block.get(vi).copied().flatten().is_some_and(|orig| {
                cfg_ref.doms.dominates(orig, b_use) && single_exec_per_origin(cfg_ref, orig, b_use)
            })
    };

    // Candidates deferred to the path-sensitive dead-source move pass (non-elided `OpKind::Copy`
    // whose source is a multi-use uniquely owned value).
    let mut path_sensitive_candidates: Vec<(RBlockId, usize, ValueId, ValueId)> = Vec::new();

    for &bb in &cfg_ref.doms.rpo {
        let b_idx = bb.0 as usize;
        if b_idx > 0
            && !incoming_edges[b_idx].is_empty()
            && !incoming_edges[b_idx]
                .iter()
                .any(|(pred_bb, _)| cfg_ref.doms.dominates(bb, *pred_bb))
        {
            let params: Vec<ValueId> = func.blocks[bb].params.clone();
            for (pos, param) in params.into_iter().enumerate() {
                if func.values[param].carrier != Carrier::Baseline {
                    continue;
                }
                let all_incoming_fresh = incoming_edges[b_idx].iter().all(|(pred_bb, args)| {
                    let Some(&arg) = args.get(pos) else {
                        return false;
                    };
                    arg != param
                        && (prim_const.get(arg.0 as usize).copied().unwrap_or(false)
                            || is_unique_fresh_at(
                                arg,
                                *pred_bb,
                                &real_uses,
                                &fresh_owned,
                                &origin_block,
                            ))
                });
                if all_incoming_fresh {
                    fresh_owned[param.0 as usize] = true;
                    origin_block[param.0 as usize] = Some(bb);
                    owned_origin[param.0 as usize] = Some(bb);
                }
            }
        }
        let n_ops = func.blocks[bb].plain_ops.len();
        for op_idx in 0..n_ops {
            let Some(res) = func.blocks[bb].plain_ops[op_idx].result else {
                continue;
            };
            let res_def = func.values[res];
            if res_def.carrier != Carrier::Baseline {
                continue;
            }
            match &func.blocks[bb].plain_ops[op_idx].kind {
                OpKind::Const(tree) => {
                    if !table.needs_clone(res_def.ty)
                        || is_primitive_none_variant_const(table, res_def.ty, tree)
                    {
                        prim_const[res.0 as usize] = true;
                    }
                }
                OpKind::Copy(v1) => {
                    let v1_val = *v1;
                    let v1_def = func.values[v1_val];
                    let can_elide = table.needs_clone(res_def.ty)
                        && v1_def.ty == res_def.ty
                        && v1_def.carrier == Carrier::Baseline
                        && is_unique_fresh_at(v1_val, bb, &real_uses, &fresh_owned, &origin_block);
                    if can_elide {
                        func.plain_ops_mut(bb)[op_idx].kind = OpKind::Move(v1_val);
                        moved_srcs.insert(v1_val);
                        changed = true;
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = origin_block[v1_val.0 as usize];
                        owned_origin[res.0 as usize] = origin_block[v1_val.0 as usize];
                    } else {
                        // A non-elided cloning `Copy` still creates a fresh value in `bb`.
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = Some(bb);
                        owned_origin[res.0 as usize] = Some(bb);
                        if table.needs_clone(res_def.ty)
                            && v1_def.ty == res_def.ty
                            && v1_def.carrier == Carrier::Baseline
                            && owned_origin
                                .get(v1_val.0 as usize)
                                .copied()
                                .flatten()
                                .is_some()
                        {
                            path_sensitive_candidates.push((bb, op_idx, v1_val, res));
                        }
                    }
                }
                OpKind::Move(v1) => {
                    if is_unique_fresh_at(*v1, bb, &real_uses, &fresh_owned, &origin_block) {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = origin_block[v1.0 as usize];
                        owned_origin[res.0 as usize] = origin_block[v1.0 as usize];
                    } else if let Some(orig) = owned_origin.get(v1.0 as usize).copied().flatten() {
                        if cfg_ref.doms.dominates(orig, bb)
                            && single_exec_per_origin(cfg_ref, orig, bb)
                        {
                            owned_origin[res.0 as usize] = Some(orig);
                            owned_link[res.0 as usize] = Some(OwnedLink::Move(*v1));
                        }
                    }
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: v1,
                    ..
                } => {
                    if is_unique_fresh_at(*v1, bb, &real_uses, &fresh_owned, &origin_block) {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = origin_block[v1.0 as usize];
                        owned_origin[res.0 as usize] = origin_block[v1.0 as usize];
                    }
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => {
                    let bi = base.0 as usize;
                    if disjoint_field_ok.get(bi).copied().unwrap_or(false)
                        && fresh_owned.get(bi).copied().unwrap_or(false)
                        && origin_block.get(bi).copied().flatten().is_some_and(|orig| {
                            cfg_ref.doms.dominates(orig, bb)
                                && single_exec_per_origin(cfg_ref, orig, bb)
                        })
                    {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = origin_block[bi];
                        owned_origin[res.0 as usize] = origin_block[bi];
                    } else if let Some(orig) = owned_origin.get(bi).copied().flatten() {
                        if is_disjoint_field_aggregate_ty(table, func.values[*base].ty)
                            && cfg_ref.doms.dominates(orig, bb)
                            && single_exec_per_origin(cfg_ref, orig, bb)
                        {
                            owned_origin[res.0 as usize] = Some(orig);
                            owned_link[res.0 as usize] = Some(OwnedLink::Field {
                                base: *base,
                                variant: *variant,
                                field: *field,
                            });
                        }
                    }
                }
                OpKind::Repeat { v: elem, .. } => {
                    let elem_ty = func.values[*elem].ty;
                    if !table.needs_clone(elem_ty) || table.is_zst(elem_ty) {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = Some(bb);
                        owned_origin[res.0 as usize] = Some(bb);
                    }
                }
                OpKind::Aggregate {
                    active_field: None,
                    fields,
                    ..
                } => {
                    let all_fields_fresh = fields.iter().all(|f| {
                        let f_ty = func.values[*f].ty;
                        if !table.needs_clone(f_ty)
                            || table.is_zst(f_ty)
                            || prim_const.get(f.0 as usize).copied().unwrap_or(false)
                        {
                            return true;
                        }
                        func.values[*f].carrier == Carrier::Baseline
                            && is_unique_fresh_at(*f, bb, &real_uses, &fresh_owned, &origin_block)
                    });
                    if all_fields_fresh {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = Some(bb);
                        owned_origin[res.0 as usize] = Some(bb);
                    }
                }
                OpKind::CellLoad(cell) => {
                    let cell_id = *cell;
                    if let Some(cell_def) = func.cells.get(cell_id) {
                        if cell_def.ty == res_def.ty
                            && !is_ptr_or_ref(table, res_def.ty)
                            && table.get(res_def.ty).is_some_and(|d| {
                                d.layout.is_sized()
                                    && d.boundary() == PinnedBoundary::None
                                    && !d.js.crosses_transparent_union
                            })
                        {
                            owned_origin[res.0 as usize] = Some(bb);
                            owned_link[res.0 as usize] = Some(OwnedLink::CellLoad(cell_id));
                        }
                    }
                }
                kind @ OpKind::Call { .. }
                    if fresh_types
                        .is_fresh_owned_call_kind_with_containers(kind, res_def.ty, table) =>
                {
                    owned_origin[res.0 as usize] = Some(bb);
                    if real_uses.get(res.0 as usize).copied() == Some(1)
                        || disjoint_field_ok
                            .get(res.0 as usize)
                            .copied()
                            .unwrap_or(false)
                    {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = Some(bb);
                    }
                }
                OpKind::Intrinsic { name, .. }
                    if !is_ptr_or_ref(table, res_def.ty)
                        && matches!(
                            interns.and_then(|i| i.str(*name)),
                            Some(
                                "read"
                                    | "read_via_copy"
                                    | "volatile_load"
                                    | "unaligned_volatile_load"
                            )
                        ) =>
                {
                    owned_origin[res.0 as usize] = Some(bb);
                    if real_uses.get(res.0 as usize).copied() == Some(1)
                        || disjoint_field_ok
                            .get(res.0 as usize)
                            .copied()
                            .unwrap_or(false)
                    {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = Some(bb);
                    }
                }
                _ => {}
            }
        }
    }

    // Path-sensitive dead-source move pass: rewrites `res = OpKind::Copy(src)` to `OpKind::Move(src)`
    // when `src` is a uniquely owned source (including `Move`-chained or disjoint-field-projected
    // owned locals) that has zero uses after `(copy_bb, copy_idx)` on any reachable CFG path and
    // only pure non-aliasing scalar/tag observations (recursively up to depth 4) or non-escaping
    // in-place field mutations before `(copy_bb, copy_idx)`.
    if !path_sensitive_candidates.is_empty() {
        let use_idx = PathSensitiveUseIndex::build(func.as_func(), &incoming_edges);
        let mut ref_cache = RefTypeCache::default();
        let cell_ctx = CellOwnershipContext {
            fresh_owned: &fresh_owned,
            owned_origin: &owned_origin,
            owned_link: &owned_link,
        };
        for (copy_bb, copy_idx, src, _res) in path_sensitive_candidates {
            let Some(orig_bb) = owned_origin.get(src.0 as usize).copied().flatten() else {
                continue;
            };
            if can_elide_path_sensitive_dead_source_move(
                func.as_func(),
                table,
                interns,
                cfg_ref,
                &cell_ctx,
                &use_idx,
                &mut ref_cache,
                src,
                orig_bb,
                copy_bb,
                copy_idx,
            )
            .is_some()
            {
                func.plain_ops_mut(copy_bb)[copy_idx].kind = OpKind::Move(src);
                moved_srcs.insert(src);
                changed = true;
            }
        }
    }

    // Strip any empty-path no-op `DropGlue::None` on values we converted from `Copy` to `Move` so
    // the JIR move verifier never sees a dead `DropGlue::None` use after `OpKind::Move`.
    if !moved_srcs.is_empty() {
        let blocks_to_strip: Vec<RBlockId> = func
            .blocks
            .iter_enumerated()
            .filter_map(|(bb, block)| {
                block
                    .plain_ops
                    .iter()
                    .any(|op| {
                        matches!(
                            &op.kind,
                            OpKind::Drop {
                                root: Root::Value(r),
                                path,
                                glue: DropGlue::None,
                            } if path.is_empty() && moved_srcs.contains(r)
                        )
                    })
                    .then_some(bb)
            })
            .collect();
        for bb in blocks_to_strip {
            func.plain_ops_mut(bb).retain(|op| {
                !matches!(
                    &op.kind,
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if path.is_empty() && moved_srcs.contains(r)
                )
            });
        }
    }

    changed
}

#[derive(Clone, Copy)]
enum OwnedLink {
    Move(ValueId),
    Field {
        base: ValueId,
        variant: Option<u32>,
        field: u32,
    },
    CellLoad(CellId),
}

struct CellOwnershipContext<'a> {
    fresh_owned: &'a [bool],
    owned_origin: &'a [Option<RBlockId>],
    owned_link: &'a [Option<OwnedLink>],
}

struct PathSensitiveUseIndex<'a> {
    plain_uses: Vec<Vec<(RBlockId, usize)>>,
    edge_uses: Vec<Vec<EdgeUseSite>>,
    non_edge_term_or_invoke_uses: Vec<Vec<RBlockId>>,
    incoming_edges: &'a [Vec<(RBlockId, Vec<ValueId>)>],
    def_site: Vec<Option<(RBlockId, usize)>>,
}

impl<'a> PathSensitiveUseIndex<'a> {
    fn build(func: &Func, incoming_edges: &'a [Vec<(RBlockId, Vec<ValueId>)>]) -> Self {
        let n_values = func.values.len();
        let mut plain_uses = vec![Vec::new(); n_values];
        let mut edge_uses = vec![Vec::new(); n_values];
        let mut non_edge_term_or_invoke_uses = vec![Vec::new(); n_values];
        let mut def_site = vec![None; n_values];

        for (bb, block) in func.blocks.iter_enumerated() {
            for (oi, op) in block.plain_ops.iter().enumerate() {
                if let Some(res) = op.result {
                    if let Some(slot) = def_site.get_mut(res.0 as usize) {
                        *slot = Some((bb, oi));
                    }
                }
                op.kind.for_each_use(|v| {
                    if let Some(list) = plain_uses.get_mut(v.0 as usize) {
                        if list.last().copied() != Some((bb, oi)) {
                            list.push((bb, oi));
                        }
                    }
                });
            }
            if let Some(inv_op) = block.invoke_op() {
                inv_op.kind.for_each_use(|v| {
                    if let Some(list) = non_edge_term_or_invoke_uses.get_mut(v.0 as usize) {
                        if list.last().copied() != Some(bb) {
                            list.push(bb);
                        }
                    }
                });
            }
            match &block.term {
                RTerm::Goto(target) => {
                    for (arg_idx, &v) in target.args.iter().enumerate() {
                        if let Some(list) = edge_uses.get_mut(v.0 as usize) {
                            list.push(EdgeUseSite {
                                edge_bb: bb,
                                edge_idx: 0,
                                target_bb: target.block,
                                arg_idx,
                            });
                        }
                    }
                }
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    if let Some(list) = non_edge_term_or_invoke_uses.get_mut(scrut.0 as usize) {
                        if list.last().copied() != Some(bb) {
                            list.push(bb);
                        }
                    }
                    for (edge_idx, case) in cases.iter().enumerate() {
                        for (arg_idx, &v) in case.target.args.iter().enumerate() {
                            if let Some(list) = edge_uses.get_mut(v.0 as usize) {
                                list.push(EdgeUseSite {
                                    edge_bb: bb,
                                    edge_idx,
                                    target_bb: case.target.block,
                                    arg_idx,
                                });
                            }
                        }
                    }
                    let def_idx = cases.len();
                    for (arg_idx, &v) in default.args.iter().enumerate() {
                        if let Some(list) = edge_uses.get_mut(v.0 as usize) {
                            list.push(EdgeUseSite {
                                edge_bb: bb,
                                edge_idx: def_idx,
                                target_bb: default.block,
                                arg_idx,
                            });
                        }
                    }
                }
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                    if let Some(list) = non_edge_term_or_invoke_uses.get_mut(v.0 as usize) {
                        if list.last().copied() != Some(bb) {
                            list.push(bb);
                        }
                    }
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    for &v in normal.args.iter().chain(unwind.args.iter()) {
                        if let Some(list) = non_edge_term_or_invoke_uses.get_mut(v.0 as usize) {
                            if list.last().copied() != Some(bb) {
                                list.push(bb);
                            }
                        }
                    }
                }
                RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
            }
        }

        Self {
            plain_uses,
            edge_uses,
            non_edge_term_or_invoke_uses,
            incoming_edges,
            def_site,
        }
    }
}

const fn is_non_escaping_std_container_op(std_op: StandardOperation) -> bool {
    matches!(
        std_op,
        StandardOperation::VecPush
            | StandardOperation::VecPop
            | StandardOperation::VecInsert
            | StandardOperation::VecRemove
            | StandardOperation::VecSwapRemove
            | StandardOperation::VecClear
            | StandardOperation::VecReserve
            | StandardOperation::VecReserveExact
            | StandardOperation::VecShrinkToFit
            | StandardOperation::VecTruncate
            | StandardOperation::VecResize
            | StandardOperation::VecExtendFromSlice
            | StandardOperation::VecLen
            | StandardOperation::VecCapacity
            | StandardOperation::VecIsEmpty
            | StandardOperation::NativeVecPush
            | StandardOperation::NativeVecPop
            | StandardOperation::NativeVecGrowOne
            | StandardOperation::NativeVecReserve
            | StandardOperation::NativeVecReserveExact
            | StandardOperation::NativeVecTryReserve
            | StandardOperation::NativeVecTryReserveExact
            | StandardOperation::NativeVecShrinkTo
            | StandardOperation::NativeVecTryShrinkTo
            | StandardOperation::NativeVecCapacity
            | StandardOperation::StringPush
            | StandardOperation::StringPushStr
            | StandardOperation::StringClear
            | StandardOperation::StringLen
            | StandardOperation::StringCapacity
            | StandardOperation::NativeStrPush
            | StandardOperation::NativeStrPushStr
            | StandardOperation::NativeStrClear
            | StandardOperation::NativeStrTruncate
            | StandardOperation::NativeStrReserve
            | StandardOperation::NativeStrShrinkTo
            | StandardOperation::NativeStrReplaceSlice
            | StandardOperation::NativeStrExtendWithin
            | StandardOperation::NativeStrLen
            | StandardOperation::NativeStrCapacity
            | StandardOperation::SliceSwap
    )
}

const fn is_derived_slice_borrow_std_op(std_op: StandardOperation) -> bool {
    matches!(
        std_op,
        StandardOperation::VecAsSlice
            | StandardOperation::VecAsMutSlice
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::NativeVecAsMutSlice
            | StandardOperation::NativeVecAsPtr
            | StandardOperation::NativeVecAsMutPtr
            | StandardOperation::StringAsStr
            | StandardOperation::NativeStrAsStr
    )
}

enum LocalBorrowIntrinsic {
    DerivedPtr(ValueId),
    Copy {
        src: ValueId,
        dst: ValueId,
        elem_ty: Option<TypeId>,
    },
    Write(ValueId),
    Read(ValueId),
}

fn classify_local_borrow_intrinsic(
    interns: Option<&Interns>,
    name: mires_object::jir::interns::StrId,
    types: &[TypeId],
    args: &[ValueId],
    result: Option<ValueId>,
    cur: ValueId,
) -> Option<LocalBorrowIntrinsic> {
    let iname = interns.and_then(|i| i.str(name))?;
    match iname {
        "offset" | "arith_offset" if args.len() == 2 && args[0] == cur && args[1] != cur => {
            Some(LocalBorrowIntrinsic::DerivedPtr(result?))
        }
        "copy" | "copy_nonoverlapping"
            if args.len() == 3 && (args[0] == cur || args[1] == cur) && args[2] != cur =>
        {
            Some(LocalBorrowIntrinsic::Copy {
                src: args[0],
                dst: args[1],
                elem_ty: types.first().copied(),
            })
        }
        "write"
        | "write_via_move"
        | "volatile_store"
        | "unaligned_volatile_store"
        | "nontemporal_store"
            if args.len() == 2 && args[0] == cur && args[1] != cur =>
        {
            Some(LocalBorrowIntrinsic::Write(args[1]))
        }
        "read" | "read_via_copy" | "volatile_load" if args.len() == 1 && args[0] == cur => {
            Some(LocalBorrowIntrinsic::Read(result?))
        }
        _ => None,
    }
}

fn verify_local_borrow_pending_ops(
    table: &TypeTable,
    seen: &BTreeSet<ValueId>,
    owned_chain: Option<&BTreeSet<ValueId>>,
    pending_stored_vals: &[ValueId],
    pending_copies: &[(ValueId, ValueId, Option<TypeId>)],
) -> bool {
    if pending_stored_vals
        .iter()
        .any(|v| seen.contains(v) || owned_chain.is_some_and(|chain| chain.contains(v)))
    {
        return false;
    }
    pending_copies.iter().all(|&(src, dst, elem_ty)| {
        let both_local = seen.contains(&src) && seen.contains(&dst);
        let non_cloning_elem =
            elem_ty.is_some_and(|t| !table.needs_clone(t) && !is_ptr_or_ref(table, t));
        both_local || non_cloning_elem
    })
}

struct PathSensitiveWindow<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    cfg: &'a Cfg,
    use_idx: &'a PathSensitiveUseIndex<'a>,
    copy_bb: RBlockId,
    copy_idx: usize,
    reachable_after: &'a [bool],
    can_reach_copy: &'a [bool],
}

impl PathSensitiveWindow<'_> {
    #[inline]
    fn relevant(&self, bb: RBlockId) -> bool {
        let bi = bb.0 as usize;
        bb == self.copy_bb || self.reachable_after[bi] || self.can_reach_copy[bi]
    }

    #[inline]
    fn is_at_or_after_copy(&self, bb: RBlockId, oi: usize) -> bool {
        self.reachable_after[bb.0 as usize] || (bb == self.copy_bb && oi >= self.copy_idx)
    }

    /// Audits that `root_obs` (a `needs_clone` field/deref projection) feeds ONLY pure,
    /// non-escaping, non-mutating scalar/discriminant/tag observations (recursively up to depth
    /// `MAX_OBS_DEPTH = 4`) and is completely dead at and after `(copy_bb, copy_idx)`.
    fn is_pure_scalar_obs_tree(&self, root_obs: ValueId, initial_is_ro_ref: bool) -> bool {
        const MAX_OBS_DEPTH: u8 = 4;
        const MAX_OBS_NODES: usize = 24;
        let mut seen: BTreeMap<ValueId, bool> = BTreeMap::new();
        let mut queue: VecDeque<(ValueId, bool, u8)> = VecDeque::new();
        seen.insert(root_obs, initial_is_ro_ref);
        queue.push_back((root_obs, initial_is_ro_ref, 1));

        while let Some((cur, is_ro_ref, depth)) = queue.pop_front() {
            let ci = cur.0 as usize;
            if self.use_idx.non_edge_term_or_invoke_uses[ci]
                .iter()
                .any(|&bb| self.relevant(bb))
            {
                return false;
            }
            if self.use_idx.edge_uses[ci]
                .iter()
                .any(|e| self.relevant(e.edge_bb))
            {
                return false;
            }
            for &(u_bb, u_oi) in &self.use_idx.plain_uses[ci] {
                if !self.relevant(u_bb) {
                    continue;
                }
                let u_op = &self.func.blocks[u_bb].plain_ops[u_oi];
                if matches!(
                    &u_op.kind,
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == cur && path.is_empty()
                ) {
                    continue;
                }
                if self.is_at_or_after_copy(u_bb, u_oi) {
                    return false;
                }
                if is_ro_ref {
                    match &u_op.kind {
                        OpKind::Deref(p) if *p == cur => {
                            let Some(r) = u_op.result else {
                                return false;
                            };
                            if self.table.needs_clone(self.func.values[r].ty) {
                                if depth >= MAX_OBS_DEPTH || seen.len() >= MAX_OBS_NODES {
                                    return false;
                                }
                                if let Some(&prev) = seen.get(&r) {
                                    if prev {
                                        return false;
                                    }
                                } else {
                                    seen.insert(r, false);
                                    queue.push_back((r, false, depth + 1));
                                }
                            }
                        }
                        OpKind::Unary {
                            op: UnaryOp::PtrMetadata,
                            v,
                            ..
                        } if *v == cur => {}
                        OpKind::Copy(x)
                        | OpKind::Move(x)
                        | OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::Subtype,
                            v: x,
                            ..
                        } if *x == cur => {
                            let Some(r) = u_op.result else {
                                return false;
                            };
                            if !is_immutable_ref_ty(self.table, self.func.values[r].ty)
                                || depth >= MAX_OBS_DEPTH
                                || seen.len() >= MAX_OBS_NODES
                            {
                                return false;
                            }
                            if let Some(&prev) = seen.get(&r) {
                                if !prev {
                                    return false;
                                }
                            } else {
                                seen.insert(r, true);
                                queue.push_back((r, true, depth + 1));
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(x),
                            path,
                            mutable: false,
                        } if *x == cur && !path_uses_val(path, cur) => {
                            let Some(r) = u_op.result else {
                                return false;
                            };
                            if !is_immutable_ref_ty(self.table, self.func.values[r].ty)
                                || depth >= MAX_OBS_DEPTH
                                || seen.len() >= MAX_OBS_NODES
                            {
                                return false;
                            }
                            if let Some(&prev) = seen.get(&r) {
                                if !prev {
                                    return false;
                                }
                            } else {
                                seen.insert(r, true);
                                queue.push_back((r, true, depth + 1));
                            }
                        }
                        _ => return false,
                    }
                } else {
                    match &u_op.kind {
                        OpKind::Discriminant(b) if *b == cur => {}
                        OpKind::VtableEq { .. } => {}
                        OpKind::Field { base, .. } if *base == cur => {
                            let Some(r) = u_op.result else {
                                return false;
                            };
                            if self.table.needs_clone(self.func.values[r].ty) {
                                if depth >= MAX_OBS_DEPTH || seen.len() >= MAX_OBS_NODES {
                                    return false;
                                }
                                if let Some(&prev) = seen.get(&r) {
                                    if prev {
                                        return false;
                                    }
                                } else {
                                    seen.insert(r, false);
                                    queue.push_back((r, false, depth + 1));
                                }
                            }
                        }
                        OpKind::Copy(x) | OpKind::Move(x) if *x == cur => {
                            let Some(r) = u_op.result else {
                                return false;
                            };
                            if depth >= MAX_OBS_DEPTH || seen.len() >= MAX_OBS_NODES {
                                return false;
                            }
                            if let Some(&prev) = seen.get(&r) {
                                if prev {
                                    return false;
                                }
                            } else {
                                seen.insert(r, false);
                                queue.push_back((r, false, depth + 1));
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(x),
                            path,
                            mutable: false,
                        } if *x == cur && !path_uses_val(path, cur) => {
                            let Some(r) = u_op.result else {
                                return false;
                            };
                            if !is_immutable_ref_ty(self.table, self.func.values[r].ty)
                                || depth >= MAX_OBS_DEPTH
                                || seen.len() >= MAX_OBS_NODES
                            {
                                return false;
                            }
                            if let Some(&prev) = seen.get(&r) {
                                if !prev {
                                    return false;
                                }
                            } else {
                                seen.insert(r, true);
                                queue.push_back((r, true, depth + 1));
                            }
                        }
                        _ => return false,
                    }
                }
            }
        }
        true
    }

    /// Checks whether `arg` traces through pure `Copy`/`Move`/`Cast(PtrToPtr|Subtype)`/`BorrowView`
    /// steps back to a member of `owned_chain` (used to validate local borrow-merge `BlockParam`s
    /// such as `if path.is_none() { path = Some(Vec::new()); h = &mut path } else { h = &mut path }`).
    fn derives_only_from_chain(&self, mut arg: ValueId, owned_chain: &BTreeSet<ValueId>) -> bool {
        for _ in 0..6 {
            let Some((bb, oi)) = self.use_idx.def_site.get(arg.0 as usize).copied().flatten()
            else {
                return false;
            };
            if !self.relevant(bb) || self.is_at_or_after_copy(bb, oi) {
                return false;
            }
            match &self.func.blocks[bb].plain_ops[oi].kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype,
                    v: src,
                    ..
                } => {
                    arg = *src;
                }
                OpKind::BorrowView {
                    root: Root::Value(r),
                    ..
                } => {
                    if owned_chain.contains(r) {
                        return true;
                    }
                    arg = *r;
                }
                _ => return false,
            }
        }
        false
    }

    /// Checks that every non-edge terminator / `Invoke` use of `cur` in relevant blocks is a
    /// pre-copy `needs_drop`-safe `Invoke` call whose return value contains no Rust references.
    fn non_edge_uses_die_before_copy(
        &self,
        cur: ValueId,
        allow_needs_drop_calls: bool,
        ref_cache: &mut RefTypeCache,
    ) -> bool {
        for &t_bb in &self.use_idx.non_edge_term_or_invoke_uses[cur.0 as usize] {
            if !self.relevant(t_bb) {
                continue;
            }
            if t_bb == self.copy_bb || self.reachable_after[t_bb.0 as usize] {
                return false;
            }
            let invoke_ok = allow_needs_drop_calls
                && matches!(
                    &self.func.blocks[t_bb].term,
                    RTerm::Invoke { op, normal, unwind }
                        if !normal.args.contains(&cur)
                            && !unwind.args.contains(&cur)
                            && matches!(op.kind, OpKind::Call { .. })
                            && call_result_has_no_ref(self.func, self.table, ref_cache, op.result)
                );
            if !invoke_ok {
                return false;
            }
        }
        true
    }

    /// Audits that a local borrow `root_borrow` derived from `owned_chain` never escapes
    /// (no opaque `Call` unless `allow_needs_drop_calls`, no `Return`/`Throw`, no heap store of
    /// the ref, no escaping pointer `copy` of cloning elements, no escaping ref return) and is
    /// completely dead at and after `(copy_bb, copy_idx)`.
    #[expect(
        clippy::too_many_lines,
        reason = "local-borrow escape and liveness audit across all OpKind variants including NativeVec"
    )]
    fn is_dead_local_borrow_before(
        &self,
        root_borrow: ValueId,
        owned_chain: &BTreeSet<ValueId>,
        allow_needs_drop_calls: bool,
        ref_cache: &mut RefTypeCache,
    ) -> bool {
        const MAX_BORROW_DEPTH: u8 = 5;
        const MAX_BORROW_NODES: usize = 24;
        let mut seen: BTreeSet<ValueId> = BTreeSet::new();
        let mut queue: VecDeque<(ValueId, u8)> = VecDeque::new();
        let mut pending_copies: Vec<(ValueId, ValueId, Option<TypeId>)> = Vec::new();
        let mut pending_stored_vals: Vec<ValueId> = Vec::new();
        seen.insert(root_borrow);
        queue.push_back((root_borrow, 1));

        while let Some((cur, depth)) = queue.pop_front() {
            let ci = cur.0 as usize;
            if !self.non_edge_uses_die_before_copy(cur, allow_needs_drop_calls, ref_cache) {
                return false;
            }
            for &edge in &self.use_idx.edge_uses[ci] {
                if !self.relevant(edge.edge_bb) {
                    continue;
                }
                if self.reachable_after[edge.edge_bb.0 as usize]
                    || edge.edge_bb == self.copy_bb
                    || self.reachable_after[edge.target_bb.0 as usize]
                {
                    return false;
                }
                // Reject loop-header merges so a borrow cannot escape across loop iterations.
                let target_incoming = &self.use_idx.incoming_edges[edge.target_bb.0 as usize];
                if target_incoming
                    .iter()
                    .any(|(pred_bb, _)| self.cfg.doms.dominates(edge.target_bb, *pred_bb))
                {
                    return false;
                }
                let Some(&param) = self.func.blocks[edge.target_bb].params.get(edge.arg_idx) else {
                    return false;
                };
                if self.func.values[param].carrier != Carrier::Baseline {
                    return false;
                }
                let all_incoming_local = target_incoming.iter().all(|(_, args)| {
                    args.get(edge.arg_idx).is_some_and(|&a| {
                        seen.contains(&a) || self.derives_only_from_chain(a, owned_chain)
                    })
                });
                if !all_incoming_local
                    || depth >= MAX_BORROW_DEPTH
                    || seen.len() >= MAX_BORROW_NODES
                {
                    return false;
                }
                if seen.insert(param) {
                    queue.push_back((param, depth + 1));
                }
            }
            for &(u_bb, u_oi) in &self.use_idx.plain_uses[ci] {
                if !self.relevant(u_bb) {
                    continue;
                }
                let u_op = &self.func.blocks[u_bb].plain_ops[u_oi];
                if matches!(
                    &u_op.kind,
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == cur && path.is_empty()
                ) {
                    continue;
                }
                if self.is_at_or_after_copy(u_bb, u_oi) {
                    return false;
                }
                match &u_op.kind {
                    OpKind::Deref(p) if *p == cur => {
                        let Some(r) = u_op.result else {
                            return false;
                        };
                        if self.table.needs_clone(self.func.values[r].ty)
                            && !self.is_pure_scalar_obs_tree(r, false)
                        {
                            return false;
                        }
                    }
                    OpKind::StoreThrough { ptr, v }
                        if *ptr == cur && *v != cur && !owned_chain.contains(v) =>
                    {
                        pending_stored_vals.push(*v);
                    }
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v,
                        ..
                    } if *v == cur => {}
                    OpKind::Copy(x)
                    | OpKind::Move(x)
                    | OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::Subtype,
                        v: x,
                        ..
                    } if *x == cur => {
                        let Some(r) = u_op.result else {
                            return false;
                        };
                        if depth >= MAX_BORROW_DEPTH || seen.len() >= MAX_BORROW_NODES {
                            return false;
                        }
                        if seen.insert(r) {
                            queue.push_back((r, depth + 1));
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(x),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(x),
                        path,
                        ..
                    } if *x == cur && !path_uses_val(path, cur) => {
                        let Some(r) = u_op.result else {
                            return false;
                        };
                        if depth >= MAX_BORROW_DEPTH || seen.len() >= MAX_BORROW_NODES {
                            return false;
                        }
                        if seen.insert(r) {
                            queue.push_back((r, depth + 1));
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        r,
                        ..
                    } if *l == cur && *r != cur => {
                        let Some(res) = u_op.result else {
                            return false;
                        };
                        if depth >= MAX_BORROW_DEPTH || seen.len() >= MAX_BORROW_NODES {
                            return false;
                        }
                        if seen.insert(res) {
                            queue.push_back((res, depth + 1));
                        }
                    }
                    OpKind::Intrinsic {
                        name, types, args, ..
                    } => match classify_local_borrow_intrinsic(
                        self.interns,
                        *name,
                        types,
                        args,
                        u_op.result,
                        cur,
                    ) {
                        Some(LocalBorrowIntrinsic::DerivedPtr(res)) => {
                            if depth >= MAX_BORROW_DEPTH || seen.len() >= MAX_BORROW_NODES {
                                return false;
                            }
                            if seen.insert(res) {
                                queue.push_back((res, depth + 1));
                            }
                        }
                        Some(LocalBorrowIntrinsic::Copy { src, dst, elem_ty }) => {
                            pending_copies.push((src, dst, elem_ty));
                        }
                        Some(LocalBorrowIntrinsic::Write(val)) if !owned_chain.contains(&val) => {
                            pending_stored_vals.push(val);
                        }
                        Some(LocalBorrowIntrinsic::Read(r)) => {
                            if self.table.needs_clone(self.func.values[r].ty)
                                && !self.is_pure_scalar_obs_tree(r, false)
                            {
                                return false;
                            }
                        }
                        _ => return false,
                    },
                    OpKind::NativeVec(nv) => {
                        let mut buf = [ValueId(0); 3];
                        let args = nv.action.args_buf(&mut buf);
                        let std_op = nv.action.std_op();
                        if args.first() == Some(&cur) && !args[1..].contains(&cur) {
                            if is_non_escaping_std_container_op(std_op) {
                                if args[1..].iter().any(|a| owned_chain.contains(a)) {
                                    return false;
                                }
                                pending_stored_vals.extend_from_slice(&args[1..]);
                                if let Some(res) = u_op.result {
                                    let r_ty = self.func.values[res].ty;
                                    if self.table.needs_clone(r_ty)
                                        || is_ptr_or_ref(self.table, r_ty)
                                    {
                                        return false;
                                    }
                                }
                            } else if is_derived_slice_borrow_std_op(std_op) {
                                if let Some(res) = u_op.result {
                                    if depth >= MAX_BORROW_DEPTH || seen.len() >= MAX_BORROW_NODES {
                                        return false;
                                    }
                                    if seen.insert(res) {
                                        queue.push_back((res, depth + 1));
                                    }
                                }
                            } else if allow_needs_drop_calls {
                                if !call_result_has_no_ref(
                                    self.func,
                                    self.table,
                                    ref_cache,
                                    u_op.result,
                                ) {
                                    return false;
                                }
                            } else {
                                return false;
                            }
                        } else if allow_needs_drop_calls {
                            if !call_result_has_no_ref(
                                self.func,
                                self.table,
                                ref_cache,
                                u_op.result,
                            ) {
                                return false;
                            }
                        } else {
                            return false;
                        }
                    }
                    OpKind::SoaVec(soa) => {
                        if let mires_jir_ssa::repr::SoaVecAction::PtrCopy {
                            src,
                            dst,
                            count,
                            volatile: false,
                            ..
                        } = soa.action
                        {
                            if (src == cur || dst == cur) && count != cur {
                                pending_copies.push((src, dst, Some(soa.meta.elem_ty)));
                            } else {
                                return false;
                            }
                        } else if let Some(std_op) = soa.action.std_op() {
                            let mut buf = [ValueId(0); 3];
                            let args = soa.action.args_buf(&mut buf);
                            if args.first() == Some(&cur) && !args[1..].contains(&cur) {
                                if is_non_escaping_std_container_op(std_op) {
                                    if args[1..].iter().any(|a| owned_chain.contains(a)) {
                                        return false;
                                    }
                                    pending_stored_vals.extend_from_slice(&args[1..]);
                                    if let Some(res) = u_op.result {
                                        let r_ty = self.func.values[res].ty;
                                        if self.table.needs_clone(r_ty)
                                            || is_ptr_or_ref(self.table, r_ty)
                                        {
                                            return false;
                                        }
                                    }
                                } else if is_derived_slice_borrow_std_op(std_op) {
                                    if let Some(res) = u_op.result {
                                        if depth >= MAX_BORROW_DEPTH
                                            || seen.len() >= MAX_BORROW_NODES
                                        {
                                            return false;
                                        }
                                        if seen.insert(res) {
                                            queue.push_back((res, depth + 1));
                                        }
                                    }
                                } else if allow_needs_drop_calls {
                                    if !call_result_has_no_ref(
                                        self.func,
                                        self.table,
                                        ref_cache,
                                        u_op.result,
                                    ) {
                                        return false;
                                    }
                                } else {
                                    return false;
                                }
                            } else if allow_needs_drop_calls {
                                if !call_result_has_no_ref(
                                    self.func,
                                    self.table,
                                    ref_cache,
                                    u_op.result,
                                ) {
                                    return false;
                                }
                            } else {
                                return false;
                            }
                        } else {
                            return false;
                        }
                    }
                    OpKind::Call {
                        semantic: CallSemantic::Standard(std_op),
                        args,
                        ..
                    } if args.first() == Some(&cur) && !args[1..].contains(&cur) => {
                        if is_non_escaping_std_container_op(*std_op) {
                            if args[1..].iter().any(|a| owned_chain.contains(a)) {
                                return false;
                            }
                            pending_stored_vals.extend_from_slice(&args[1..]);
                            if let Some(res) = u_op.result {
                                let r_ty = self.func.values[res].ty;
                                if self.table.needs_clone(r_ty) || is_ptr_or_ref(self.table, r_ty) {
                                    return false;
                                }
                            }
                        } else if is_derived_slice_borrow_std_op(*std_op) {
                            if let Some(res) = u_op.result {
                                if depth >= MAX_BORROW_DEPTH || seen.len() >= MAX_BORROW_NODES {
                                    return false;
                                }
                                if seen.insert(res) {
                                    queue.push_back((res, depth + 1));
                                }
                            }
                        } else if allow_needs_drop_calls {
                            if !call_result_has_no_ref(
                                self.func,
                                self.table,
                                ref_cache,
                                u_op.result,
                            ) {
                                return false;
                            }
                        } else {
                            return false;
                        }
                    }
                    OpKind::Call { .. } if allow_needs_drop_calls => {
                        if !call_result_has_no_ref(self.func, self.table, ref_cache, u_op.result) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
        }
        verify_local_borrow_pending_ops(
            self.table,
            &seen,
            Some(owned_chain),
            &pending_stored_vals,
            &pending_copies,
        )
    }
}

/// Returns `Some(ownership_key)` iff `(copy_bb, copy_idx)` (`OpKind::Copy(src)`) executes at most
/// once per definition of `src`'s ownership root at `orig_bb`, has zero uses of `src` (or its
/// owning chain / overlapping field) after `(copy_bb, copy_idx)` on any reachable path, and every
/// use on any path reaching `(copy_bb, copy_idx)` is either a pure non-aliasing scalar/tag
/// observation tree (bounded depth <= 4) or (for whole-value moves) a non-escaping in-place field
/// mutation (`SetField`/`SetDiscriminant`/local non-escaping `BorrowView`).
type DeadSourceOwnershipKey = (ValueId, Option<(Option<u32>, u32)>);

#[expect(
    clippy::too_many_arguments,
    reason = "path-sensitive dead-source move audit needs CFG, ownership links, use index, and site"
)]
#[expect(
    clippy::too_many_lines,
    reason = "path-sensitive dead-source move auditor covering whole-value/field chains, recursive pure scalar obs, and local in-place mutations"
)]
fn can_elide_path_sensitive_dead_source_move(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
    cell_ctx: &CellOwnershipContext<'_>,
    use_idx: &PathSensitiveUseIndex<'_>,
    ref_cache: &mut RefTypeCache,
    src: ValueId,
    orig_bb: RBlockId,
    copy_bb: RBlockId,
    copy_idx: usize,
) -> Option<DeadSourceOwnershipKey> {
    if !cfg.doms.is_reachable(copy_bb)
        || !cfg.doms.dominates(orig_bb, copy_bb)
        || !single_exec_per_origin(cfg, orig_bb, copy_bb)
    {
        return None;
    }

    let owned_link = cell_ctx.owned_link;
    // Trace `Move* -> Field? -> Move* -> CellLoad?` ownership chain back to the uniquely owned root.
    let mut src_chain: BTreeSet<ValueId> = BTreeSet::new();
    let mut base_chain: BTreeSet<ValueId> = BTreeSet::new();
    let mut field_proj: Option<(ValueId, Option<u32>, u32)> = None;
    let mut cell_origin: Option<(ValueId, CellId)> = None;
    let mut cur = src;
    src_chain.insert(cur);
    for _ in 0..8 {
        match owned_link.get(cur.0 as usize).copied().flatten() {
            Some(OwnedLink::Move(prev)) => {
                if field_proj.is_none() {
                    if !src_chain.insert(prev) {
                        return None;
                    }
                } else if !base_chain.insert(prev) {
                    return None;
                }
                cur = prev;
            }
            Some(OwnedLink::Field {
                base,
                variant,
                field,
            }) => {
                if field_proj.is_some() {
                    return None;
                }
                field_proj = Some((cur, variant, field));
                if !base_chain.insert(base) {
                    return None;
                }
                cur = base;
            }
            Some(OwnedLink::CellLoad(cell_id)) => {
                cell_origin = Some((cur, cell_id));
                break;
            }
            None => break,
        }
    }
    let ownership_root = cur;
    let ownership_field = field_proj.map(|(_, v, f)| (v, f));

    let n_blocks = func.blocks.len();
    let mut reachable_after = vec![false; n_blocks];
    let mut work: Vec<RBlockId> = Vec::new();
    func.blocks[copy_bb].term.for_each_succ(|succ| {
        let si = succ.0 as usize;
        if succ != orig_bb && si < n_blocks && cfg.doms.is_reachable(succ) && !reachable_after[si] {
            reachable_after[si] = true;
            work.push(succ);
        }
    });
    while let Some(cur_bb) = work.pop() {
        func.blocks[cur_bb].term.for_each_succ(|succ| {
            let si = succ.0 as usize;
            if succ != orig_bb
                && si < n_blocks
                && cfg.doms.is_reachable(succ)
                && !reachable_after[si]
            {
                reachable_after[si] = true;
                work.push(succ);
            }
        });
    }
    if reachable_after[copy_bb.0 as usize] {
        return None;
    }

    let mut can_reach_copy = vec![false; n_blocks];
    if copy_bb != orig_bb {
        let mut back_work: Vec<RBlockId> = Vec::new();
        for pred in cfg.reachable_preds(copy_bb) {
            let pi = pred.0 as usize;
            if pi < n_blocks && !can_reach_copy[pi] {
                can_reach_copy[pi] = true;
                if pred != orig_bb {
                    back_work.push(pred);
                }
            }
        }
        while let Some(cur_bb) = back_work.pop() {
            for pred in cfg.reachable_preds(cur_bb) {
                let pi = pred.0 as usize;
                if pi < n_blocks && !can_reach_copy[pi] {
                    can_reach_copy[pi] = true;
                    if pred != orig_bb {
                        back_work.push(pred);
                    }
                }
            }
        }
    }

    let win = PathSensitiveWindow {
        func,
        table,
        interns,
        cfg,
        use_idx,
        copy_bb,
        copy_idx,
        reachable_after: &reachable_after,
        can_reach_copy: &can_reach_copy,
    };

    // 1. Audit every member of `src_chain` (`g`, and its `Move` ancestors `f`, ...).
    let allow_in_place_mut = field_proj.is_none();
    let src_needs_drop = table
        .get(func.values[src].ty)
        .is_some_and(|d| d.layout.needs_drop());
    for &member in &src_chain {
        let mi = member.0 as usize;
        if use_idx.non_edge_term_or_invoke_uses[mi]
            .iter()
            .any(|&bb| win.relevant(bb))
        {
            return None;
        }
        if use_idx.edge_uses[mi]
            .iter()
            .any(|e| win.relevant(e.edge_bb))
        {
            return None;
        }
        for &(bb, oi) in &use_idx.plain_uses[mi] {
            if !win.relevant(bb) {
                continue;
            }
            if bb == copy_bb && oi == copy_idx && member == src {
                continue;
            }
            let op = &func.blocks[bb].plain_ops[oi];
            if matches!(
                &op.kind,
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == member && path.is_empty()
            ) {
                continue;
            }
            if win.is_at_or_after_copy(bb, oi) {
                return None;
            }
            // Allow the internal `Move` step transferring ownership down `src_chain`.
            if let (Some(res), OpKind::Move(m_src)) = (op.result, &op.kind) {
                if *m_src == member && src_chain.contains(&res) {
                    continue;
                }
            }
            let allowed = match &op.kind {
                OpKind::Discriminant(base) if *base == member => true,
                OpKind::VtableEq { .. } => true,
                OpKind::Field { base, .. } if *base == member => op.result.is_some_and(|r| {
                    !table.needs_clone(func.values[r].ty) || win.is_pure_scalar_obs_tree(r, false)
                }),
                OpKind::SetField { base, v, .. }
                    if allow_in_place_mut && *base == member && !src_chain.contains(v) =>
                {
                    true
                }
                OpKind::SetDiscriminant { base, .. } if allow_in_place_mut && *base == member => {
                    true
                }
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    mutable: false,
                } if *r == member && !path_uses_val(path, member) => op.result.is_some_and(|br| {
                    is_immutable_ref_ty(table, func.values[br].ty)
                        && (win.is_pure_scalar_obs_tree(br, true)
                            || (src_needs_drop
                                && win
                                    .is_dead_local_borrow_before(br, &src_chain, true, ref_cache)))
                }),
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    mutable: true,
                } if allow_in_place_mut && *r == member && !path_uses_val(path, member) => {
                    op.result.is_some_and(|br| {
                        win.is_dead_local_borrow_before(br, &src_chain, false, ref_cache)
                    })
                }
                _ => false,
            };
            if !allowed {
                return None;
            }
        }
    }

    // 2. If `src` is a projected `Field(base, variant, field)`, audit `base_chain` so no
    //    overlapping use of `base` or `(variant, field)` aliases or survives past `(copy_bb, copy_idx)`.
    if let Some((proj_val, proj_var, proj_field)) = field_proj {
        let target_key = (proj_var, proj_field);
        for &member in &base_chain {
            let mi = member.0 as usize;
            if use_idx.non_edge_term_or_invoke_uses[mi]
                .iter()
                .any(|&bb| win.relevant(bb))
            {
                return None;
            }
            if use_idx.edge_uses[mi]
                .iter()
                .any(|e| win.relevant(e.edge_bb))
            {
                return None;
            }
            for &(bb, oi) in &use_idx.plain_uses[mi] {
                if !win.relevant(bb) {
                    continue;
                }
                let op = &func.blocks[bb].plain_ops[oi];
                if matches!(
                    &op.kind,
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == member && path.is_empty()
                ) {
                    continue;
                }
                // Disjoint sibling fields on a non-union aggregate do not overlap `target_key`.
                if let OpKind::Field {
                    base,
                    variant,
                    field,
                } = &op.kind
                {
                    if *base == member {
                        if op.result == Some(proj_val) {
                            if win.is_at_or_after_copy(bb, oi) {
                                return None;
                            }
                            continue;
                        }
                        if (*variant, *field) != target_key {
                            continue;
                        }
                        if win.is_at_or_after_copy(bb, oi) {
                            return None;
                        }
                        let ok = op.result.is_some_and(|r| {
                            !table.needs_clone(func.values[r].ty)
                                || win.is_pure_scalar_obs_tree(r, false)
                        });
                        if !ok {
                            return None;
                        }
                        continue;
                    }
                }
                if win.is_at_or_after_copy(bb, oi) {
                    return None;
                }
                if let (Some(res), OpKind::Move(m_src)) = (op.result, &op.kind) {
                    if *m_src == member && base_chain.contains(&res) {
                        continue;
                    }
                }
                let allowed = match &op.kind {
                    OpKind::Discriminant(base) if *base == member => true,
                    OpKind::VtableEq { .. } => true,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    } if *r == member && !path_uses_val(path, member) => {
                        op.result.is_some_and(|br| {
                            is_immutable_ref_ty(table, func.values[br].ty)
                                && win.is_pure_scalar_obs_tree(br, true)
                        })
                    }
                    _ => false,
                };
                if !allowed {
                    return None;
                }
            }
        }
    }

    // 3. If the ownership root is a `CellLoad(cell_id)`, audit that `cell_id` is a single-owner
    //    uniquely-owned local cell with zero `RawView`s, no live borrows surviving past
    //    `(copy_bb, copy_idx)`, and no subsequent read or live `Drop` of the old cell value before
    //    an unconditional `CellStore`/`CellAlloc` kill.
    if let Some((load_val, cell_id)) = cell_origin {
        if !audit_dead_single_owner_cell(
            func,
            table,
            cfg,
            cell_ctx,
            use_idx,
            ref_cache,
            &win,
            load_val,
            cell_id,
            src,
            ownership_field,
        ) {
            return None;
        }
    }

    Some((ownership_root, ownership_field))
}

/// Returns `true` iff a call's optional result contains no Rust references or pointers.
#[inline]
fn call_result_has_no_ref(
    func: &Func,
    table: &TypeTable,
    ref_cache: &mut RefTypeCache,
    result: Option<ValueId>,
) -> bool {
    result.is_none_or(|r| {
        let r_ty = func.values[r].ty;
        !is_ptr_or_ref(table, r_ty) && !ref_cache.contains_reference(table, r_ty)
    })
}

/// Checks whether `val` is used ONLY at `(allowed_bb, allowed_oi)` plus optional `DropGlue::None`
/// ops (and has zero edge, terminator, or invoke uses).
fn only_used_at_site_or_noop_drop(
    func: &Func,
    use_idx: &PathSensitiveUseIndex<'_>,
    val: ValueId,
    allowed_bb: RBlockId,
    allowed_oi: usize,
) -> bool {
    let vi = val.0 as usize;
    if !use_idx.non_edge_term_or_invoke_uses[vi].is_empty() || !use_idx.edge_uses[vi].is_empty() {
        return false;
    }
    let mut saw_allowed = false;
    for &(u_bb, u_oi) in &use_idx.plain_uses[vi] {
        if u_bb == allowed_bb && u_oi == allowed_oi {
            saw_allowed = true;
            continue;
        }
        let op = &func.blocks[u_bb].plain_ops[u_oi];
        if !matches!(
            &op.kind,
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue: DropGlue::None,
            } if *r == val && path.is_empty()
        ) {
            return false;
        }
    }
    saw_allowed
}

/// Checks whether `v` stored by `CellStore { cell, v }` at `(st_bb, st_oi)` transfers unique
/// ownership into `cell` with zero surviving external aliases.
fn is_uniquely_owned_cell_store_val(
    func: &Func,
    table: &TypeTable,
    cell_ctx: &CellOwnershipContext<'_>,
    use_idx: &PathSensitiveUseIndex<'_>,
    mut v: ValueId,
    mut use_bb: RBlockId,
    mut use_oi: usize,
) -> bool {
    for _ in 0..4 {
        if !only_used_at_site_or_noop_drop(func, use_idx, v, use_bb, use_oi) {
            return false;
        }
        let vi = v.0 as usize;
        if cell_ctx.fresh_owned.get(vi).copied().unwrap_or(false) {
            return true;
        }
        if cell_ctx.owned_origin.get(vi).copied().flatten().is_some()
            && cell_ctx.owned_link.get(vi).copied().flatten().is_none()
        {
            return true;
        }
        let Some((def_bb, def_oi)) = use_idx.def_site.get(vi).copied().flatten() else {
            return false;
        };
        match &func.blocks[def_bb].plain_ops[def_oi].kind {
            // Indirect `OpKind::Const` values can be hoisted into shared module-level singletons
            // by `hoist_consts`, so only direct/non-cloning constants or primitive niche-`None`
            // constants (`null`/`$sn`/`0`) are uniquely owned.
            OpKind::Const(tree) => {
                let ty = func.values[v].ty;
                return !table.needs_clone(ty) || is_primitive_none_variant_const(table, ty, tree);
            }
            OpKind::Move(prev) => {
                v = *prev;
                use_bb = def_bb;
                use_oi = def_oi;
            }
            _ => return false,
        }
    }
    false
}

/// Whether every JIR projection in `path` keeps the reference on the root cell itself (matching
/// `lower::js::emit::places::path_stays_on_root`): only `Downcast` and transparent/ZST `Field`
/// steps qualify.
fn path_stays_on_root_cell(table: &TypeTable, start_ty: TypeId, path: &[Proj]) -> bool {
    let mut ty = start_ty;
    let mut variant: Option<u32> = None;
    for step in path {
        match *step {
            Proj::Downcast { variant: v } => variant = Some(v),
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                let transparent = table
                    .field(ty, variant.map(VariantIdx), FieldIdx(field))
                    .is_some_and(|f| f.key == FieldKey::Transparent);
                if !transparent && table.transparent_field(ty).is_none() && !table.is_zst(ty) {
                    return false;
                }
                ty = field_ty;
                variant = None;
            }
            _ => return false,
        }
    }
    true
}

/// Audits that a `CellLoad(cell_id)` result `other_load` appearing AFTER `(copy_bb, copy_idx)`
/// only projects fields strictly disjoint from `target_key = (proj_var, proj_field)` (plus
/// optional `DropGlue::None`).
fn cell_load_only_reads_disjoint_fields(
    func: &Func,
    use_idx: &PathSensitiveUseIndex<'_>,
    other_load: ValueId,
    target_key: (Option<u32>, u32),
) -> bool {
    let li = other_load.0 as usize;
    if !use_idx.non_edge_term_or_invoke_uses[li].is_empty() || !use_idx.edge_uses[li].is_empty() {
        return false;
    }
    for &(u_bb, u_oi) in &use_idx.plain_uses[li] {
        let op = &func.blocks[u_bb].plain_ops[u_oi];
        match &op.kind {
            OpKind::Field {
                base,
                variant,
                field,
            } if *base == other_load && (*variant, *field) != target_key => {}
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue: DropGlue::None,
            } if *r == other_load && path.is_empty() => {}
            _ => return false,
        }
    }
    true
}

fn compute_reachable_after_excluding(
    func: &Func,
    cfg: &Cfg,
    start_bb: RBlockId,
    stop_bb: RBlockId,
) -> Vec<bool> {
    let n_blocks = func.blocks.len();
    let mut reach = vec![false; n_blocks];
    let mut work: Vec<RBlockId> = Vec::new();
    func.blocks[start_bb].term.for_each_succ(|succ| {
        let si = succ.0 as usize;
        if succ != stop_bb && si < n_blocks && cfg.doms.is_reachable(succ) && !reach[si] {
            reach[si] = true;
            work.push(succ);
        }
    });
    while let Some(cur_bb) = work.pop() {
        func.blocks[cur_bb].term.for_each_succ(|succ| {
            let si = succ.0 as usize;
            if succ != stop_bb && si < n_blocks && cfg.doms.is_reachable(succ) && !reach[si] {
                reach[si] = true;
                work.push(succ);
            }
        });
    }
    reach
}

fn is_dead_cell_borrow_read_ok(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    use_idx: &PathSensitiveUseIndex<'_>,
    win: &PathSensitiveWindow<'_>,
    r: ValueId,
) -> bool {
    if !table.needs_clone(func.values[r].ty) {
        return true;
    }
    let ri = r.0 as usize;
    let all_in_window = use_idx.plain_uses[ri]
        .iter()
        .all(|&(b, _)| !cfg.doms.is_reachable(b) || win.relevant(b))
        && use_idx.edge_uses[ri]
            .iter()
            .all(|e| !cfg.doms.is_reachable(e.edge_bb) || win.relevant(e.edge_bb))
        && use_idx.non_edge_term_or_invoke_uses[ri]
            .iter()
            .all(|&b| !cfg.doms.is_reachable(b) || win.relevant(b));
    all_in_window && win.is_pure_scalar_obs_tree(r, false)
}

/// Audits that a borrow `root_borrow` derived from `Root::Cell(cell_id)` at `(bv_bb, bv_oi)` never
/// escapes or survives to/past `(copy_bb, copy_idx)`.
///
/// When `allow_needs_drop_calls` is `true` (both the cell type and copied source type have
/// `layout.needs_drop()`, so Rust forbids `Copy` and requires every borrow to end before moving
/// out of `cell_id`), non-reference-returning `Call`/`Invoke` uses strictly before
/// `(copy_bb, copy_idx)` are permitted. For `!needs_drop` cells, only non-escaping local borrows
/// (`Deref`, `StoreThrough`, `PtrMetadata`, and known non-escaping std container ops) are allowed.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "cell borrow liveness audit needs CFG, use index, ref cache, copy site, borrow def site, and all OpKind variants"
)]
fn is_dead_cell_borrow_before_copy(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    use_idx: &PathSensitiveUseIndex<'_>,
    ref_cache: &mut RefTypeCache,
    win: &PathSensitiveWindow<'_>,
    root_borrow: ValueId,
    bv_bb: RBlockId,
    bv_oi: usize,
    allow_needs_drop_calls: bool,
) -> bool {
    const MAX_BORROW_DEPTH: u8 = 5;
    const MAX_BORROW_NODES: usize = 24;

    let copy_bb = win.copy_bb;
    let copy_idx = win.copy_idx;
    let reach_after_without_bv = compute_reachable_after_excluding(func, cfg, copy_bb, bv_bb);

    let is_live_at_or_after_copy = |u_bb: RBlockId, u_oi: usize| -> bool {
        reach_after_without_bv[u_bb.0 as usize]
            || (u_bb == copy_bb && u_oi >= copy_idx)
            || (u_bb == bv_bb && u_oi < bv_oi)
    };

    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    let mut queue: VecDeque<(ValueId, u8)> = VecDeque::new();
    let mut pending_copies: Vec<(ValueId, ValueId, Option<TypeId>)> = Vec::new();
    let mut pending_stored_vals: Vec<ValueId> = Vec::new();
    seen.insert(root_borrow);
    queue.push_back((root_borrow, 1));

    while let Some((cur, depth)) = queue.pop_front() {
        let ci = cur.0 as usize;
        for &t_bb in &use_idx.non_edge_term_or_invoke_uses[ci] {
            if !cfg.doms.is_reachable(t_bb) {
                continue;
            }
            if t_bb == copy_bb || reach_after_without_bv[t_bb.0 as usize] {
                return false;
            }
            let invoke_ok = allow_needs_drop_calls
                && matches!(
                    &func.blocks[t_bb].term,
                    RTerm::Invoke { op, normal, unwind }
                        if !normal.args.contains(&cur)
                            && !unwind.args.contains(&cur)
                            && matches!(op.kind, OpKind::Call { .. })
                            && op.result.is_none_or(|r| {
                                let r_ty = func.values[r].ty;
                                !is_ptr_or_ref(table, r_ty)
                                    && !ref_cache.contains_reference(table, r_ty)
                            })
                );
            if !invoke_ok {
                return false;
            }
        }
        // Fail closed on any block-parameter merge for a cell borrow so borrows cannot escape
        // across loop headers or untrusted merges.
        if use_idx.edge_uses[ci]
            .iter()
            .any(|e| cfg.doms.is_reachable(e.edge_bb))
        {
            return false;
        }
        for &(u_bb, u_oi) in &use_idx.plain_uses[ci] {
            if !cfg.doms.is_reachable(u_bb) {
                continue;
            }
            let u_op = &func.blocks[u_bb].plain_ops[u_oi];
            if matches!(
                &u_op.kind,
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == cur && path.is_empty()
            ) {
                continue;
            }
            if is_live_at_or_after_copy(u_bb, u_oi) {
                return false;
            }
            match &u_op.kind {
                OpKind::Deref(p) if *p == cur => {
                    let Some(r) = u_op.result else {
                        return false;
                    };
                    if !is_dead_cell_borrow_read_ok(func, table, cfg, use_idx, win, r) {
                        return false;
                    }
                }
                OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => {
                    pending_stored_vals.push(*v);
                }
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v,
                    ..
                } if *v == cur => {}
                OpKind::Copy(x)
                | OpKind::Move(x)
                | OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype,
                    v: x,
                    ..
                } if *x == cur => {
                    let Some(r) = u_op.result else {
                        return false;
                    };
                    if depth >= MAX_BORROW_DEPTH || seen.len() >= MAX_BORROW_NODES {
                        return false;
                    }
                    if seen.insert(r) {
                        queue.push_back((r, depth + 1));
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(x),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(x),
                    path,
                    ..
                } if *x == cur && !path_uses_val(path, cur) => {
                    let Some(r) = u_op.result else {
                        return false;
                    };
                    if depth >= MAX_BORROW_DEPTH || seen.len() >= MAX_BORROW_NODES {
                        return false;
                    }
                    if seen.insert(r) {
                        queue.push_back((r, depth + 1));
                    }
                }
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l,
                    r,
                    ..
                } if *l == cur && *r != cur => {
                    let Some(res) = u_op.result else {
                        return false;
                    };
                    if depth >= MAX_BORROW_DEPTH || seen.len() >= MAX_BORROW_NODES {
                        return false;
                    }
                    if seen.insert(res) {
                        queue.push_back((res, depth + 1));
                    }
                }
                OpKind::Intrinsic {
                    name, types, args, ..
                } => match classify_local_borrow_intrinsic(
                    win.interns,
                    *name,
                    types,
                    args,
                    u_op.result,
                    cur,
                ) {
                    Some(LocalBorrowIntrinsic::DerivedPtr(res)) => {
                        if depth >= MAX_BORROW_DEPTH || seen.len() >= MAX_BORROW_NODES {
                            return false;
                        }
                        if seen.insert(res) {
                            queue.push_back((res, depth + 1));
                        }
                    }
                    Some(LocalBorrowIntrinsic::Copy { src, dst, elem_ty }) => {
                        pending_copies.push((src, dst, elem_ty));
                    }
                    Some(LocalBorrowIntrinsic::Write(val)) => {
                        pending_stored_vals.push(val);
                    }
                    Some(LocalBorrowIntrinsic::Read(r)) => {
                        if !is_dead_cell_borrow_read_ok(func, table, cfg, use_idx, win, r) {
                            return false;
                        }
                    }
                    None => return false,
                },
                OpKind::NativeVec(nv) => {
                    let mut buf = [ValueId(0); 3];
                    let args = nv.action.args_buf(&mut buf);
                    let std_op = nv.action.std_op();
                    if args.first() == Some(&cur) && !args[1..].contains(&cur) {
                        if is_non_escaping_std_container_op(std_op) {
                            pending_stored_vals.extend_from_slice(&args[1..]);
                            if let Some(res) = u_op.result {
                                let r_ty = func.values[res].ty;
                                if table.needs_clone(r_ty) || is_ptr_or_ref(table, r_ty) {
                                    return false;
                                }
                            }
                        } else if is_derived_slice_borrow_std_op(std_op) {
                            if let Some(res) = u_op.result {
                                if depth >= MAX_BORROW_DEPTH || seen.len() >= MAX_BORROW_NODES {
                                    return false;
                                }
                                if seen.insert(res) {
                                    queue.push_back((res, depth + 1));
                                }
                            }
                        } else if allow_needs_drop_calls {
                            if let Some(res) = u_op.result {
                                let r_ty = func.values[res].ty;
                                if is_ptr_or_ref(table, r_ty)
                                    || ref_cache.contains_reference(table, r_ty)
                                {
                                    return false;
                                }
                            }
                        } else {
                            return false;
                        }
                    } else if allow_needs_drop_calls {
                        if let Some(res) = u_op.result {
                            let r_ty = func.values[res].ty;
                            if is_ptr_or_ref(table, r_ty)
                                || ref_cache.contains_reference(table, r_ty)
                            {
                                return false;
                            }
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::SoaVec(soa) => {
                    if let mires_jir_ssa::repr::SoaVecAction::PtrCopy {
                        src,
                        dst,
                        count,
                        volatile: false,
                        ..
                    } = soa.action
                    {
                        if (src == cur || dst == cur) && count != cur {
                            pending_copies.push((src, dst, Some(soa.meta.elem_ty)));
                        } else {
                            return false;
                        }
                    } else if let Some(std_op) = soa.action.std_op() {
                        let mut buf = [ValueId(0); 3];
                        let args = soa.action.args_buf(&mut buf);
                        if args.first() == Some(&cur) && !args[1..].contains(&cur) {
                            if is_non_escaping_std_container_op(std_op) {
                                pending_stored_vals.extend_from_slice(&args[1..]);
                                if let Some(res) = u_op.result {
                                    let r_ty = func.values[res].ty;
                                    if table.needs_clone(r_ty) || is_ptr_or_ref(table, r_ty) {
                                        return false;
                                    }
                                }
                            } else if is_derived_slice_borrow_std_op(std_op) {
                                if let Some(res) = u_op.result {
                                    if depth >= MAX_BORROW_DEPTH || seen.len() >= MAX_BORROW_NODES {
                                        return false;
                                    }
                                    if seen.insert(res) {
                                        queue.push_back((res, depth + 1));
                                    }
                                }
                            } else if allow_needs_drop_calls {
                                if let Some(res) = u_op.result {
                                    let r_ty = func.values[res].ty;
                                    if is_ptr_or_ref(table, r_ty)
                                        || ref_cache.contains_reference(table, r_ty)
                                    {
                                        return false;
                                    }
                                }
                            } else {
                                return false;
                            }
                        } else if allow_needs_drop_calls {
                            if let Some(res) = u_op.result {
                                let r_ty = func.values[res].ty;
                                if is_ptr_or_ref(table, r_ty)
                                    || ref_cache.contains_reference(table, r_ty)
                                {
                                    return false;
                                }
                            }
                        } else {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Call {
                    semantic: CallSemantic::Standard(std_op),
                    args,
                    ..
                } if args.first() == Some(&cur) && !args[1..].contains(&cur) => {
                    if is_non_escaping_std_container_op(*std_op) {
                        pending_stored_vals.extend_from_slice(&args[1..]);
                        if let Some(res) = u_op.result {
                            let r_ty = func.values[res].ty;
                            if table.needs_clone(r_ty) || is_ptr_or_ref(table, r_ty) {
                                return false;
                            }
                        }
                    } else if is_derived_slice_borrow_std_op(*std_op) {
                        if let Some(res) = u_op.result {
                            if depth >= MAX_BORROW_DEPTH || seen.len() >= MAX_BORROW_NODES {
                                return false;
                            }
                            if seen.insert(res) {
                                queue.push_back((res, depth + 1));
                            }
                        }
                    } else if allow_needs_drop_calls {
                        if let Some(res) = u_op.result {
                            let r_ty = func.values[res].ty;
                            if is_ptr_or_ref(table, r_ty)
                                || ref_cache.contains_reference(table, r_ty)
                            {
                                return false;
                            }
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Call { .. } if allow_needs_drop_calls => {
                    if let Some(res) = u_op.result {
                        let r_ty = func.values[res].ty;
                        if is_ptr_or_ref(table, r_ty) || ref_cache.contains_reference(table, r_ty) {
                            return false;
                        }
                    }
                }
                _ => return false,
            }
        }
    }
    verify_local_borrow_pending_ops(table, &seen, None, &pending_stored_vals, &pending_copies)
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-owner dead-cell audit inspects alloc/store/load/borrow/drop events across the CFG"
)]
#[expect(
    clippy::too_many_lines,
    reason = "fail-closed single-owner cell ownership, forward kill-aware deadness, and backward alias/borrow audit"
)]
fn audit_dead_single_owner_cell(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    cell_ctx: &CellOwnershipContext<'_>,
    use_idx: &PathSensitiveUseIndex<'_>,
    ref_cache: &mut RefTypeCache,
    win: &PathSensitiveWindow<'_>,
    load_val: ValueId,
    cell_id: CellId,
    src: ValueId,
    ownership_field: Option<(Option<u32>, u32)>,
) -> bool {
    let Some(cell_def) = func.cells.get(cell_id) else {
        return false;
    };
    if ownership_field.is_some() && !is_disjoint_field_aggregate_ty(table, cell_def.ty) {
        return false;
    }
    let Some((load_bb, load_oi)) = use_idx.def_site.get(load_val.0 as usize).copied().flatten()
    else {
        return false;
    };
    let copy_bb = win.copy_bb;
    let copy_idx = win.copy_idx;

    // 1. Scan all ops referencing `cell_id` across the entire function.
    let mut alloc_bb: Option<RBlockId> = None;
    let mut alloc_count = 0usize;
    let mut store_count = 0usize;
    let mut bare_borrowed = false;
    let mut borrows: Vec<(RBlockId, usize, ValueId)> = Vec::new();
    let mut other_loads: Vec<(RBlockId, usize, ValueId)> = Vec::new();

    for (bb, block) in func.blocks.iter_enumerated() {
        let reachable = cfg.doms.is_reachable(bb);
        if let Some(inv) = block.invoke_op() {
            let mentions_cell = matches!(
                inv.kind,
                OpKind::CellAlloc(c)
                    | OpKind::CellLoad(c)
                    | OpKind::CellStore { cell: c, .. }
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Cell(c),
                        ..
                    } if c == cell_id
            );
            if mentions_cell {
                return false;
            }
        }
        for (oi, op) in block.plain_ops.iter().enumerate() {
            match &op.kind {
                OpKind::CellAlloc(c) if *c == cell_id => {
                    if !reachable {
                        return false;
                    }
                    alloc_count += 1;
                    alloc_bb = Some(bb);
                }
                OpKind::CellStore { cell: c, v } if *c == cell_id => {
                    if !reachable {
                        return false;
                    }
                    store_count += 1;
                    if !is_uniquely_owned_cell_store_val(func, table, cell_ctx, use_idx, *v, bb, oi)
                    {
                        return false;
                    }
                }
                OpKind::CellLoad(c) if *c == cell_id => {
                    if !reachable {
                        return false;
                    }
                    let Some(res) = op.result else {
                        return false;
                    };
                    if res != load_val {
                        other_loads.push((bb, oi, res));
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                } if *c == cell_id => {
                    if !reachable {
                        return false;
                    }
                    let Some(res) = op.result else {
                        return false;
                    };
                    if path_stays_on_root_cell(table, cell_def.ty, path) {
                        bare_borrowed = true;
                    }
                    borrows.push((bb, oi, res));
                }
                OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } if *c == cell_id => {
                    return false;
                }
                OpKind::Drop {
                    root: Root::Cell(c),
                    glue,
                    ..
                } if *c == cell_id && *glue != DropGlue::None && !reachable => {
                    return false;
                }
                _ => {}
            }
        }
    }

    if alloc_count != 1 || store_count == 0 {
        return false;
    }
    let Some(alloc_bb) = alloc_bb else {
        return false;
    };
    if !cfg.doms.dominates(alloc_bb, load_bb) {
        return false;
    }

    // Whether `CellStore(cell_id, new_val)` cleanly rebinds `cell_id` to a fresh JS object rather
    // than overwriting the previous JS object or `Uint8Array` in place (`cell_preserves_identity`).
    // Any cell with `preserve_identity` (unboxed indirect aggregates or boxed `ByteLayoutUnion`s)
    // lowers `CellStore`s as in-place overwrites when `bare_borrowed`, so subsequent `CellStore`s
    // mutate in place rather than killing. `CellAlloc` emits nothing in JS and never kills a cell.
    let cell_rebinds_cleanly = !cell_def.preserve_identity || !bare_borrowed;

    // 2. Kill-aware forward reachability from right after `(copy_bb, copy_idx)`, stopping ONLY at
    //    a clean-rebinding `CellStore { cell: cell_id, .. }`. Any reachable read, borrow, in-place
    //    `CellStore`, or live `Drop` of `cell_id`'s old value fails closed (except a strictly
    //    disjoint-field-only `CellLoad` when moving a projected field of a non-union aggregate).
    let n_blocks = func.blocks.len();
    let mut killed_in_copy_bb = false;
    for op in &func.blocks[copy_bb].plain_ops[copy_idx + 1..] {
        match &op.kind {
            OpKind::CellStore { cell: c, .. } if *c == cell_id => {
                if cell_rebinds_cleanly {
                    killed_in_copy_bb = true;
                    break;
                }
                return false;
            }
            OpKind::CellLoad(c) if *c == cell_id => {
                let disjoint_ok = ownership_field.is_some_and(|target_key| {
                    op.result.is_some_and(|r| {
                        cell_load_only_reads_disjoint_fields(func, use_idx, r, target_key)
                    })
                });
                if !disjoint_ok {
                    return false;
                }
            }
            OpKind::BorrowView {
                root: Root::Cell(c),
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                ..
            } if *c == cell_id => return false,
            OpKind::Drop {
                root: Root::Cell(c),
                glue,
                ..
            } if *c == cell_id && *glue != DropGlue::None => return false,
            _ => {}
        }
    }

    let mut live_after_copy_entry = vec![false; n_blocks];
    if !killed_in_copy_bb {
        let mut work: Vec<RBlockId> = Vec::new();
        func.blocks[copy_bb].term.for_each_succ(|succ| {
            let si = succ.0 as usize;
            if si < n_blocks && cfg.doms.is_reachable(succ) && !live_after_copy_entry[si] {
                live_after_copy_entry[si] = true;
                work.push(succ);
            }
        });
        while let Some(bb) = work.pop() {
            let mut killed_here = false;
            for op in &func.blocks[bb].plain_ops {
                match &op.kind {
                    OpKind::CellStore { cell: c, .. } if *c == cell_id => {
                        if cell_rebinds_cleanly {
                            killed_here = true;
                            break;
                        }
                        return false;
                    }
                    OpKind::CellLoad(c) if *c == cell_id => {
                        let disjoint_ok = ownership_field.is_some_and(|target_key| {
                            op.result.is_some_and(|r| {
                                cell_load_only_reads_disjoint_fields(func, use_idx, r, target_key)
                            })
                        });
                        if !disjoint_ok {
                            return false;
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } if *c == cell_id => return false,
                    OpKind::Drop {
                        root: Root::Cell(c),
                        glue,
                        ..
                    } if *c == cell_id && *glue != DropGlue::None => return false,
                    _ => {}
                }
            }
            if !killed_here {
                func.blocks[bb].term.for_each_succ(|succ| {
                    let si = succ.0 as usize;
                    if si < n_blocks && cfg.doms.is_reachable(succ) && !live_after_copy_entry[si] {
                        live_after_copy_entry[si] = true;
                        work.push(succ);
                    }
                });
            }
        }
    }

    // 3. Backward reachability from `copy_bb` (all the way to ENTRY) to find every `BorrowView`
    //    of `cell_id` that can execute before `(copy_bb, copy_idx)`.
    let mut can_reach_copy_full = vec![false; n_blocks];
    can_reach_copy_full[copy_bb.0 as usize] = true;
    let mut back_work: Vec<RBlockId> = vec![copy_bb];
    while let Some(bb) = back_work.pop() {
        for pred in cfg.reachable_preds(bb) {
            let pi = pred.0 as usize;
            if pi < n_blocks && !can_reach_copy_full[pi] {
                can_reach_copy_full[pi] = true;
                back_work.push(pred);
            }
        }
    }

    // Audit every `BorrowView(Cell(cell_id), ...)` that can reach `(copy_bb, copy_idx)`.
    let allow_needs_drop_calls = table
        .get(cell_def.ty)
        .is_some_and(|d| d.layout.needs_drop())
        && table
            .get(func.values[src].ty)
            .is_some_and(|d| d.layout.needs_drop());
    for &(bv_bb, bv_oi, bv_val) in &borrows {
        if !can_reach_copy_full[bv_bb.0 as usize] {
            continue;
        }
        // A `BorrowView` in `copy_bb` strictly after `copy_idx` can only be reached here if a
        // `CellStore`/`CellAlloc` killed the old cell value between `copy_idx` and `bv_oi`
        // (otherwise Step 2 already rejected it), so it borrows a newer generation of `cell_id`.
        if bv_bb == copy_bb && bv_oi > copy_idx {
            continue;
        }
        if !is_dead_cell_borrow_before_copy(
            func,
            table,
            cfg,
            use_idx,
            ref_cache,
            win,
            bv_val,
            bv_bb,
            bv_oi,
            allow_needs_drop_calls,
        ) {
            return false;
        }
    }

    // 4. Backward same-generation reachability from `(load_bb, load_oi)` and `(copy_bb, copy_idx)`
    //    stopping at `CellStore`/`CellAlloc`: any other `CellLoad(cell_id)` reading the same
    //    generation of `cell_id` must be dead before `(copy_bb, copy_idx)` with only pure
    //    scalar/tag observations (or disjoint-field-only reads when moving a projected field).
    if !other_loads.is_empty() {
        let mut same_gen_exit = vec![false; n_blocks];
        let mut same_gen_work: Vec<RBlockId> = Vec::new();
        let mut same_gen_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();

        let mut scan_prefix_before = |bb: RBlockId, stop_oi: usize, work: &mut Vec<RBlockId>| {
            let mut hit_kill = false;
            for oi in (0..stop_oi).rev() {
                let op = &func.blocks[bb].plain_ops[oi];
                match &op.kind {
                    OpKind::CellStore { cell: c, .. } if *c == cell_id && cell_rebinds_cleanly => {
                        hit_kill = true;
                        break;
                    }
                    OpKind::CellLoad(c) if *c == cell_id => {
                        same_gen_ops.insert((bb, oi));
                    }
                    _ => {}
                }
            }
            if !hit_kill {
                for pred in cfg.reachable_preds(bb) {
                    let pi = pred.0 as usize;
                    if pi < n_blocks && !same_gen_exit[pi] {
                        same_gen_exit[pi] = true;
                        work.push(pred);
                    }
                }
            }
        };

        scan_prefix_before(copy_bb, copy_idx, &mut same_gen_work);
        if load_bb != copy_bb {
            scan_prefix_before(load_bb, load_oi, &mut same_gen_work);
        }
        while let Some(bb) = same_gen_work.pop() {
            let mut hit_kill = false;
            for (oi, op) in func.blocks[bb].plain_ops.iter().enumerate().rev() {
                match &op.kind {
                    OpKind::CellStore { cell: c, .. } if *c == cell_id && cell_rebinds_cleanly => {
                        hit_kill = true;
                        break;
                    }
                    OpKind::CellLoad(c) if *c == cell_id => {
                        same_gen_ops.insert((bb, oi));
                    }
                    _ => {}
                }
            }
            if !hit_kill {
                for pred in cfg.reachable_preds(bb) {
                    let pi = pred.0 as usize;
                    if pi < n_blocks && !same_gen_exit[pi] {
                        same_gen_exit[pi] = true;
                        same_gen_work.push(pred);
                    }
                }
            }
        }

        for &(o_bb, o_oi, o_val) in &other_loads {
            if !same_gen_ops.contains(&(o_bb, o_oi)) {
                continue;
            }
            let disjoint_ok = ownership_field.is_some_and(|target_key| {
                cell_load_only_reads_disjoint_fields(func, use_idx, o_val, target_key)
            });
            if !disjoint_ok {
                let oi = o_val.0 as usize;
                let all_in_window = use_idx.plain_uses[oi]
                    .iter()
                    .all(|&(b, _)| !cfg.doms.is_reachable(b) || win.relevant(b))
                    && use_idx.edge_uses[oi]
                        .iter()
                        .all(|e| !cfg.doms.is_reachable(e.edge_bb) || win.relevant(e.edge_bb))
                    && use_idx.non_edge_term_or_invoke_uses[oi]
                        .iter()
                        .all(|&b| !cfg.doms.is_reachable(b) || win.relevant(b));
                if !all_in_window || !win.is_pure_scalar_obs_tree(o_val, false) {
                    return false;
                }
            }
        }
    }

    true
}

#[derive(Clone, Copy)]
struct EdgeUseSite {
    edge_bb: RBlockId,
    /// `0` for `Goto(target)` or `Switch::cases[0]`; `cases.len()` for `Switch::default`.
    edge_idx: usize,
    target_bb: RBlockId,
    arg_idx: usize,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ReadonlyValKind {
    Value,
    ImmRef,
}

fn rewrite_branch_edge_arg(
    term: &mut RTerm,
    edge_idx: usize,
    arg_idx: usize,
    from: ValueId,
    to: ValueId,
) {
    let target: Option<&mut BlockTarget> = match term {
        RTerm::Goto(t) if edge_idx == 0 => Some(t),
        RTerm::Switch { cases, default, .. } => {
            if edge_idx < cases.len() {
                Some(&mut cases[edge_idx].target)
            } else if edge_idx == cases.len() {
                Some(default)
            } else {
                None
            }
        }
        _ => None,
    };
    if let Some(target) = target {
        if let Some(slot) = target.args.get_mut(arg_idx) {
            if *slot == from {
                *slot = to;
            }
        }
    }
}

/// Second pass of [`elide_same_block_fresh_and_readonly_copies`]: read-only & copy-forwarding
/// non-mutated `Copy(src)` forwarding across basic blocks, `Goto`/`Switch` CFG merges, and
/// read-only `BorrowView -> Deref` / `PtrMetadata` / `SliceView` chains.
fn forward_readonly_copies(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &Cfg,
    total_uses: &mut [usize],
) -> bool {
    let n_values = func.values.len();
    let n_blocks = func.blocks.len();
    let mut changed = false;

    // Collect exact plain-op use locations and `Goto`/`Switch` edge-argument use locations per
    // value; uses in `Return`/`Throw`/`Invoke`/`Switch::scrut` are excluded so
    // `plain_uses[v].len() + edge_uses[v].len() < total_uses[v]` immediately fails closed.
    // Because Pass 2 only mutates operands in place, all coordinates stay stable across rewrites.
    let mut plain_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); n_values];
    let mut edge_uses: Vec<Vec<EdgeUseSite>> = vec![Vec::new(); n_values];
    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            op.kind.for_each_use(|v| {
                if let Some(list) = plain_uses.get_mut(v.0 as usize) {
                    list.push((block_id, op_idx));
                }
            });
        }
        match &block.term {
            RTerm::Goto(target) => {
                for (arg_idx, &v) in target.args.iter().enumerate() {
                    if let Some(list) = edge_uses.get_mut(v.0 as usize) {
                        list.push(EdgeUseSite {
                            edge_bb: block_id,
                            edge_idx: 0,
                            target_bb: target.block,
                            arg_idx,
                        });
                    }
                }
            }
            RTerm::Switch { cases, default, .. } => {
                for (edge_idx, case) in cases.iter().enumerate() {
                    for (arg_idx, &v) in case.target.args.iter().enumerate() {
                        if let Some(list) = edge_uses.get_mut(v.0 as usize) {
                            list.push(EdgeUseSite {
                                edge_bb: block_id,
                                edge_idx,
                                target_bb: case.target.block,
                                arg_idx,
                            });
                        }
                    }
                }
                let def_edge_idx = cases.len();
                for (arg_idx, &v) in default.args.iter().enumerate() {
                    if let Some(list) = edge_uses.get_mut(v.0 as usize) {
                        list.push(EdgeUseSite {
                            edge_bb: block_id,
                            edge_idx: def_edge_idx,
                            target_bb: default.block,
                            arg_idx,
                        });
                    }
                }
            }
            RTerm::Return(_) | RTerm::Unreachable | RTerm::Throw(_) | RTerm::Invoke { .. } => {}
        }
    }

    for b_idx in 0..n_blocks {
        let def_block = RBlockId(b_idx as u32);
        let len = func.blocks[def_block].plain_ops.len();
        for def_idx in 0..len {
            let (res, src) = match (
                func.blocks[def_block].plain_ops[def_idx].result,
                &func.blocks[def_block].plain_ops[def_idx].kind,
            ) {
                (Some(res), OpKind::Copy(src)) => (res, *src),
                _ => continue,
            };
            let res_def = func.values[res];
            let src_def = func.values[src];
            if res_def.carrier != Carrier::Baseline
                || src_def.carrier != Carrier::Baseline
                || res_def.ty != src_def.ty
                || !table.needs_clone(res_def.ty)
            {
                continue;
            }
            let expected_uses = total_uses.get(res.0 as usize).copied().unwrap_or(0);
            if expected_uses == 0
                || plain_uses[res.0 as usize].len() + edge_uses[res.0 as usize].len()
                    != expected_uses
            {
                continue;
            }

            let Some(plan) = analyze_copy_forward(
                func.as_func(),
                table,
                cfg,
                CopyForwardSite {
                    def_block,
                    def_idx,
                    res,
                    src,
                },
                total_uses,
                &plain_uses,
                &edge_uses,
            ) else {
                continue;
            };

            let direct_plain = plain_uses[res.0 as usize].clone();
            for &(ub, ui) in &direct_plain {
                let will_rewrite = match &func.blocks[ub].plain_ops[ui].kind {
                    OpKind::Discriminant(v) | OpKind::Copy(v) => *v == res,
                    OpKind::Field { base, .. } => *base == res,
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        mutable: false,
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Value(v),
                        glue: DropGlue::None,
                        ..
                    } => *v == res,
                    OpKind::Move(v) => *v == res && plan.rewrite_move,
                    _ => false,
                };
                if !will_rewrite {
                    continue;
                }
                let op = &mut func.plain_ops_mut(ub)[ui];
                match &mut op.kind {
                    OpKind::Discriminant(v) if *v == res => *v = src,
                    OpKind::Field { base, .. } if *base == res => *base = src,
                    OpKind::Copy(v) if *v == res => *v = src,
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        mutable: false,
                        ..
                    } if *v == res => *v = src,
                    OpKind::Drop {
                        root: Root::Value(v),
                        glue: DropGlue::None,
                        ..
                    } if *v == res => *v = src,
                    OpKind::Move(v) if *v == res && plan.rewrite_move => {
                        op.kind = OpKind::Copy(src);
                    }
                    _ => {}
                }
            }
            let direct_edges = edge_uses[res.0 as usize].clone();
            for &edge in &direct_edges {
                let will_rewrite = match &func.blocks[edge.edge_bb].term {
                    RTerm::Goto(t) if edge.edge_idx == 0 => t.args.get(edge.arg_idx) == Some(&res),
                    RTerm::Switch { cases, default, .. } => {
                        let target = if edge.edge_idx < cases.len() {
                            Some(&cases[edge.edge_idx].target)
                        } else if edge.edge_idx == cases.len() {
                            Some(default)
                        } else {
                            None
                        };
                        target.is_some_and(|t| t.args.get(edge.arg_idx) == Some(&res))
                    }
                    _ => false,
                };
                if will_rewrite {
                    rewrite_branch_edge_arg(
                        func.term_mut(edge.edge_bb),
                        edge.edge_idx,
                        edge.arg_idx,
                        res,
                        src,
                    );
                }
            }
            plain_uses[res.0 as usize].clear();
            plain_uses[src.0 as usize].extend(direct_plain);
            edge_uses[res.0 as usize].clear();
            edge_uses[src.0 as usize].extend(direct_edges);
            total_uses[res.0 as usize] = 0;
            total_uses[src.0 as usize] = total_uses[src.0 as usize].saturating_add(expected_uses);
            changed = true;
        }
    }
    changed
}

struct CopyForwardPlan {
    rewrite_move: bool,
}

#[derive(Clone, Copy)]
struct CopyForwardSite {
    def_block: RBlockId,
    def_idx: usize,
    res: ValueId,
    src: ValueId,
}

fn analyze_copy_forward(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    site: CopyForwardSite,
    total_uses: &[usize],
    plain_uses: &[Vec<(RBlockId, usize)>],
    edge_uses: &[Vec<EdgeUseSite>],
) -> Option<CopyForwardPlan> {
    let CopyForwardSite {
        def_block,
        def_idx,
        res,
        src,
    } = site;
    let mut barrier_sites: Vec<(RBlockId, usize)> = Vec::new();
    let mut edge_exits: Vec<RBlockId> = Vec::new();
    let mut seen_vals: BTreeMap<ValueId, ReadonlyValKind> = BTreeMap::new();
    let mut worklist: VecDeque<(ValueId, ReadonlyValKind)> = VecDeque::new();
    let mut move_site: Option<(RBlockId, usize)> = None;
    let mut has_derived_or_edge = false;

    let enqueue = |v: ValueId,
                   kind: ReadonlyValKind,
                   seen_vals: &mut BTreeMap<ValueId, ReadonlyValKind>,
                   worklist: &mut VecDeque<(ValueId, ReadonlyValKind)>|
     -> bool {
        match seen_vals.get(&v) {
            Some(&prev) => prev == kind,
            None => {
                seen_vals.insert(v, kind);
                worklist.push_back((v, kind));
                true
            }
        }
    };

    seen_vals.insert(res, ReadonlyValKind::Value);
    worklist.push_back((res, ReadonlyValKind::Value));

    while let Some((cur, kind)) = worklist.pop_front() {
        let ci = cur.0 as usize;
        let expected = total_uses.get(ci).copied().unwrap_or(0);
        if plain_uses[ci].len() + edge_uses[ci].len() != expected {
            return None;
        }

        for &(ub, ui) in &plain_uses[ci] {
            let op = &func.blocks[ub].plain_ops[ui];
            match kind {
                ReadonlyValKind::Value => match &op.kind {
                    OpKind::Discriminant(v) if *v == cur => {
                        barrier_sites.push((ub, ui));
                    }
                    OpKind::Copy(v) if *v == cur => {
                        barrier_sites.push((ub, ui));
                    }
                    OpKind::Drop {
                        root: Root::Value(v),
                        path,
                        glue: DropGlue::None,
                    } if *v == cur && !path_uses_val(path, cur) => {
                        barrier_sites.push((ub, ui));
                    }
                    OpKind::Move(v) if *v == cur => {
                        if cur != res || move_site.is_some() {
                            return None;
                        }
                        move_site = Some((ub, ui));
                        barrier_sites.push((ub, ui));
                    }
                    OpKind::Field { base, .. } if *base == cur => {
                        barrier_sites.push((ub, ui));
                        let r = op.result?;
                        if table.needs_clone(func.values[r].ty) {
                            has_derived_or_edge = true;
                            if !enqueue(r, ReadonlyValKind::Value, &mut seen_vals, &mut worklist) {
                                return None;
                            }
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        mutable: false,
                    } if *v == cur && !path_uses_val(path, cur) => {
                        barrier_sites.push((ub, ui));
                        let bres = op.result?;
                        if func.values[bres].carrier != Carrier::Baseline
                            || !is_immutable_ref_ty(table, func.values[bres].ty)
                        {
                            return None;
                        }
                        has_derived_or_edge = true;
                        if !enqueue(bres, ReadonlyValKind::ImmRef, &mut seen_vals, &mut worklist) {
                            return None;
                        }
                    }
                    _ => return None,
                },
                ReadonlyValKind::ImmRef => match &op.kind {
                    OpKind::Deref(x) if *x == cur => {
                        barrier_sites.push((ub, ui));
                        let r = op.result?;
                        if table.needs_clone(func.values[r].ty)
                            && !enqueue(r, ReadonlyValKind::Value, &mut seen_vals, &mut worklist)
                        {
                            return None;
                        }
                    }
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v,
                        ..
                    } if *v == cur => {
                        barrier_sites.push((ub, ui));
                    }
                    OpKind::Drop {
                        root: Root::Value(v),
                        path,
                        glue: DropGlue::None,
                    } if *v == cur && !path_uses_val(path, cur) => {
                        barrier_sites.push((ub, ui));
                    }
                    OpKind::Copy(x) | OpKind::Move(x) if *x == cur => {
                        barrier_sites.push((ub, ui));
                        let r = op.result?;
                        if func.values[r].carrier != Carrier::Baseline
                            || !enqueue(r, ReadonlyValKind::ImmRef, &mut seen_vals, &mut worklist)
                        {
                            return None;
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        mutable: false,
                    } if *v == cur && !path_uses_val(path, cur) => {
                        barrier_sites.push((ub, ui));
                        let bres = op.result?;
                        if func.values[bres].carrier != Carrier::Baseline
                            || !is_immutable_ref_ty(table, func.values[bres].ty)
                            || !enqueue(
                                bres,
                                ReadonlyValKind::ImmRef,
                                &mut seen_vals,
                                &mut worklist,
                            )
                        {
                            return None;
                        }
                    }
                    OpKind::SliceView { ptr, len } if *ptr == cur && *len != cur => {
                        barrier_sites.push((ub, ui));
                        let sres = op.result?;
                        if func.values[sres].carrier != Carrier::Baseline
                            || !is_immutable_ref_ty(table, func.values[sres].ty)
                            || !enqueue(
                                sres,
                                ReadonlyValKind::ImmRef,
                                &mut seen_vals,
                                &mut worklist,
                            )
                        {
                            return None;
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion | CastKind::Subtype,
                        v,
                        to,
                        ..
                    } if *v == cur => {
                        barrier_sites.push((ub, ui));
                        let cres = op.result?;
                        if func.values[cres].carrier != Carrier::Baseline
                            || !is_immutable_ref_ty(table, *to)
                            || !enqueue(
                                cres,
                                ReadonlyValKind::ImmRef,
                                &mut seen_vals,
                                &mut worklist,
                            )
                        {
                            return None;
                        }
                    }
                    _ => return None,
                },
            }
        }

        for &edge in &edge_uses[ci] {
            if edge.target_bb == def_block {
                return None;
            }
            let param = *func.blocks[edge.target_bb].params.get(edge.arg_idx)?;
            if func.values[param].carrier != Carrier::Baseline {
                return None;
            }
            has_derived_or_edge = true;
            edge_exits.push(edge.edge_bb);
            if !enqueue(param, kind, &mut seen_vals, &mut worklist) {
                return None;
            }
        }
    }

    // Keep `Move(res) -> Copy(src)` mutually exclusive with derived fields/borrows/edge merges.
    if move_site.is_some() && has_derived_or_edge {
        return None;
    }

    let reach_end = check_barrier_free_from_cfg(
        func,
        cfg,
        def_block,
        def_idx,
        src,
        &barrier_sites,
        &edge_exits,
    )?;

    // Never sink `Move(res) -> Copy(src)` into a loop nested below `def_block`.
    if let (Some((move_block, _)), Some(reach_end)) = (move_site, reach_end) {
        if move_block != def_block && reach_end[move_block.0 as usize] {
            return None;
        }
    }

    Some(CopyForwardPlan {
        rewrite_move: move_site.is_some(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::num::NonZeroU64;

    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::StrId;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, StructMeta, TransparentField, TypeDescriptor, VariantDescriptor,
    };

    fn run_elide_same_block(
        func: &mut Func,
        table: &TypeTable,
        cfg: &mut CfgCache,
        cache: &mut FreshOwnedTypeCache,
    ) -> bool {
        let (changed, dirty) = FuncMut::track(func, |fm| {
            elide_same_block_fresh_and_readonly_copies_with_cache(fm, table, cfg, cache)
        });
        assert_eq!(
            dirty, changed,
            "FuncMut dirty flag must match changed (no spurious dirty marks on no-op)"
        );
        changed
    }

    fn run_elide_same_block_with_interns(
        func: &mut Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        cfg: &mut CfgCache,
        cache: &mut FreshOwnedTypeCache,
    ) -> bool {
        let (changed, dirty) = FuncMut::track(func, |fm| {
            elide_same_block_fresh_and_readonly_copies_with_cache_and_interns(
                fm, table, interns, cfg, cache,
            )
        });
        assert_eq!(
            dirty, changed,
            "FuncMut dirty flag must match changed (no spurious dirty marks on no-op)"
        );
        changed
    }

    fn ref_unmemoized_dfs(
        table: &TypeTable,
        ty: TypeId,
        depth: usize,
        seen: &mut BTreeSet<TypeId>,
    ) -> bool {
        if depth > 16 {
            return false;
        }
        let Some(desc) = table.get(ty) else {
            return false;
        };
        if !desc.layout.is_sized()
            || desc.boundary() != PinnedBoundary::None
            || desc.js.crosses_transparent_union
        {
            return false;
        }
        if desc.layout.is_zst() {
            return true;
        }
        if let Some(inner) = desc.js.transparent {
            if desc.js.needs_clone {
                return false;
            }
            return ref_unmemoized_dfs(table, inner.ty, depth + 1, seen);
        }
        if !seen.insert(ty) {
            return false;
        }
        let ok = match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. } => true,
            TypeKind::Pattern(base) => ref_unmemoized_dfs(table, *base, depth + 1, seen),
            TypeKind::Tuple(elems) => elems
                .iter()
                .all(|&e| ref_unmemoized_dfs(table, e, depth + 1, seen)),
            TypeKind::Array { element, .. } => ref_unmemoized_dfs(table, *element, depth + 1, seen),
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => fields
                .iter()
                .all(|f| ref_unmemoized_dfs(table, f.ty, depth + 1, seen)),
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => variants.iter().all(|v| {
                v.fields
                    .iter()
                    .all(|f| ref_unmemoized_dfs(table, f.ty, depth + 1, seen))
            }),
            _ => false,
        };
        seen.remove(&ty);
        ok
    }

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts::plain(id)
    }

    fn sized(bytes: u64) -> LayoutFacts {
        LayoutFacts::sized(bytes, NonZeroU64::MIN)
    }

    fn field(ty: TypeId) -> FieldDescriptor {
        FieldDescriptor {
            key: FieldKey::Index(0),
            ty,
            offset: 0,
        }
    }

    fn def_id(h: u64) -> DefinitionId {
        DefinitionId {
            crate_id: 0,
            local_hash: h,
        }
    }

    fn struct_desc(id: TypeId, fields: Vec<TypeId>, size: u64) -> TypeDescriptor {
        let mut js = base_js(id);
        js.needs_clone = size > 0;
        js.is_indirect = size > 0;
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(id.0 as u64),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: fields.into_iter().map(field).collect(),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(size),
            js,
        }
    }

    fn enum_desc(id: TypeId, variants: Vec<Vec<TypeId>>) -> TypeDescriptor {
        let mut js = base_js(id);
        js.needs_clone = true;
        js.is_indirect = true;
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(id.0 as u64),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: variants
                        .into_iter()
                        .enumerate()
                        .map(|(i, fs)| VariantDescriptor {
                            name: StrId(i as u32),
                            fields: fs.into_iter().map(field).collect(),
                            logical_discr: i as i128,
                        })
                        .collect(),
                    tag_layout: EnumTagLayout::default(),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: sized(8),
            js,
        }
    }

    #[test]
    fn fresh_owned_cache_matches_unmemoized_dfs_on_recursive_and_deep_enums() {
        let mut table = TypeTable::new();
        let mut all_ids = Vec::new();
        let mut add = |desc: TypeDescriptor| -> TypeId {
            let id = desc.id;
            table.insert(desc);
            all_ids.push(id);
            id
        };

        // 1. Primitives & ZST
        let u32_ty = add(TypeDescriptor {
            id: TypeId(1),
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4),
            js: base_js(TypeId(1)),
        });
        let ref_u32 = add(TypeDescriptor {
            id: TypeId(2),
            name: None,
            kind: TypeKind::Reference {
                pointee: u32_ty,
                mutable: false,
            },
            layout: sized(8),
            js: base_js(TypeId(2)),
        });
        let raw_u32 = add(TypeDescriptor {
            id: TypeId(3),
            name: None,
            kind: TypeKind::RawPointer {
                pointee: u32_ty,
                mutable: true,
            },
            layout: sized(8),
            js: base_js(TypeId(3)),
        });
        let zst_holding_ref = add(struct_desc(TypeId(4), vec![ref_u32], 0));

        // 2. Transparent wrappers: NonZeroU32 (fresh) vs UnsafeCell<Struct> (not fresh) vs transparent union
        let mut nz_js = base_js(TypeId(5));
        nz_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: u32_ty,
        });
        let nonzero_u32 = add(TypeDescriptor {
            id: TypeId(5),
            name: None,
            kind: TypeKind::Adt {
                def: def_id(5),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![field(u32_ty)]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(4),
            js: nz_js,
        });
        let pair_u32 = add(struct_desc(TypeId(6), vec![u32_ty, nonzero_u32], 8));
        let mut unsafe_cell_js = base_js(TypeId(7));
        unsafe_cell_js.needs_clone = true;
        unsafe_cell_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: pair_u32,
        });
        let unsafe_cell_pair = add(TypeDescriptor {
            id: TypeId(7),
            name: None,
            kind: TypeKind::Adt {
                def: def_id(7),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![field(pair_u32)]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8),
            js: unsafe_cell_js,
        });
        let union_ty = add(TypeDescriptor {
            id: TypeId(8),
            name: None,
            kind: TypeKind::Adt {
                def: def_id(8),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: StrId(0),
                    fields: IndexVec::from(vec![field(u32_ty)]),
                    opaque: false,
                },
            },
            layout: sized(4),
            js: base_js(TypeId(8)),
        });
        let mut cross_union_js = base_js(TypeId(9));
        cross_union_js.crosses_transparent_union = true;
        let cross_union_ty = add(TypeDescriptor {
            id: TypeId(9),
            name: None,
            kind: TypeKind::Tuple(vec![u32_ty]),
            layout: sized(4),
            js: cross_union_js,
        });
        let fieldless_enum = add(enum_desc(TypeId(10), vec![vec![], vec![]]));

        // 3. Deep nesting chain of length 19 (depths 15, 16, 17, 18, 19 from u32_ty).
        let mut chain = vec![u32_ty];
        for step in 1..=19u128 {
            let id = TypeId(100 + step);
            let prev = *chain.last().unwrap();
            let desc = if step % 3 == 0 {
                enum_desc(id, vec![vec![], vec![prev]])
            } else {
                struct_desc(id, vec![prev], 8)
            };
            chain.push(add(desc));
        }

        // 4. Diamond DAGs combining shallow + deep arms (`depth 15`, `depth 16`, `depth 17`).
        let diamond_15 = add(struct_desc(TypeId(200), vec![u32_ty, chain[14]], 16));
        let diamond_16 = add(struct_desc(TypeId(201), vec![u32_ty, chain[15]], 16));
        let diamond_17 = add(struct_desc(TypeId(202), vec![u32_ty, chain[16]], 16));

        // 5. Recursive / cyclic types:
        //    - Direct self-cycle `Node -> Node`
        //    - Mutual cycle `Expr -> Stmt -> Expr` (with fresh sibling arms)
        //    - Box/Vec-like enum holding a raw pointer alongside recursive enum
        //    - Transparent cycle `TransCycleA -> TransCycleB -> TransCycleA`
        let self_cycle = TypeId(300);
        add(enum_desc(self_cycle, vec![vec![u32_ty], vec![self_cycle]]));
        let expr_ty = TypeId(301);
        let stmt_ty = TypeId(302);
        add(enum_desc(
            expr_ty,
            vec![vec![u32_ty], vec![pair_u32, stmt_ty]],
        ));
        add(enum_desc(stmt_ty, vec![vec![nonzero_u32], vec![expr_ty]]));
        let box_vec_enum = add(enum_desc(
            TypeId(303),
            vec![vec![u32_ty], vec![raw_u32, u32_ty]],
        ));
        let trans_a = TypeId(304);
        let trans_b = TypeId(305);
        let mut trans_a_js = base_js(trans_a);
        trans_a_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: trans_b,
        });
        add(TypeDescriptor {
            id: trans_a,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(304),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![field(trans_b)]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(4),
            js: trans_a_js,
        });
        add(struct_desc(trans_b, vec![trans_a], 4));

        // Spot-check key semantic expectations directly.
        assert!(is_fresh_owned_call_result_ty(&table, zst_holding_ref));
        assert!(is_fresh_owned_call_result_ty(&table, nonzero_u32));
        assert!(is_fresh_owned_call_result_ty(&table, pair_u32));
        assert!(is_fresh_owned_call_result_ty(&table, fieldless_enum));
        assert!(!is_fresh_owned_call_result_ty(&table, unsafe_cell_pair));
        assert!(!is_fresh_owned_call_result_ty(&table, union_ty));
        assert!(!is_fresh_owned_call_result_ty(&table, cross_union_ty));
        assert!(is_fresh_owned_call_result_ty(&table, chain[15]));
        assert!(is_fresh_owned_call_result_ty(&table, chain[16]));
        assert!(!is_fresh_owned_call_result_ty(&table, chain[17]));
        assert!(is_fresh_owned_call_result_ty(&table, diamond_15));
        assert!(is_fresh_owned_call_result_ty(&table, diamond_16));
        assert!(!is_fresh_owned_call_result_ty(&table, diamond_17));
        assert!(!is_fresh_owned_call_result_ty(&table, self_cycle));
        assert!(!is_fresh_owned_call_result_ty(&table, expr_ty));
        assert!(!is_fresh_owned_call_result_ty(&table, stmt_ty));
        assert!(!is_fresh_owned_call_result_ty(&table, box_vec_enum));
        assert!(!is_fresh_owned_call_result_ty(&table, trans_a));
        assert!(!is_fresh_owned_call_result_ty(&table, trans_b));

        // Exhaustively compare warm cache (in BOTH forward and reverse TypeId orders) and cold
        // caches against the reference unmemoized DFS at every starting depth `0..=17`.
        let mut forward_cache = FreshOwnedTypeCache::default();
        let mut reverse_cache = FreshOwnedTypeCache::default();
        for &ty in &all_ids {
            for depth in 0..=17u8 {
                let expected =
                    ref_unmemoized_dfs(&table, ty, usize::from(depth), &mut BTreeSet::new());
                assert_eq!(
                    forward_cache.is_fresh_at_depth(&table, ty, depth),
                    expected,
                    "forward warm cache mismatch on {ty:?} at depth {depth}"
                );
                let mut cold_cache = FreshOwnedTypeCache::default();
                assert_eq!(
                    cold_cache.is_fresh_at_depth(&table, ty, depth),
                    expected,
                    "cold cache mismatch on {ty:?} at depth {depth}"
                );
            }
        }
        for &ty in all_ids.iter().rev() {
            for depth in 0..=17u8 {
                let expected =
                    ref_unmemoized_dfs(&table, ty, usize::from(depth), &mut BTreeSet::new());
                assert_eq!(
                    reverse_cache.is_fresh_at_depth(&table, ty, depth),
                    expected,
                    "reverse warm cache mismatch on {ty:?} at depth {depth}"
                );
            }
        }
    }

    #[test]
    fn check_barrier_free_from_rejects_out_of_bounds_plain_op_index_across_blocks() {
        use crate::jir::origin::OriginId;
        use crate::jir::repr::{BlockTarget, FuncBuilder};
        use crate::jir::semantic::{AbiSignature, ItemId, Signature};

        const O: OriginId = OriginId(0);
        const U32: TypeId = TypeId(1);
        const PAIR: TypeId = TypeId(2);

        let mut b = FuncBuilder::new(
            ItemId {
                definition: def_id(400),
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![PAIR],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let next = b.block();
        let src = b.param(PAIR, O);
        let _copy = b.op(entry, OpKind::Copy(src), PAIR, O);
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(next)));
        let f = b.op(
            next,
            OpKind::Field {
                base: src,
                variant: None,
                field: 0,
            },
            U32,
            O,
        );
        b.terminate(next, RTerm::Return(Some(f)));
        let func = b.finish();
        let cfg = Cfg::of(&func);

        // `ui == plain_ops.len()` (an Invoke/terminator slot, not a plain op) MUST be rejected.
        let invoke_slot = func.blocks[next].plain_ops.len();
        assert!(
            check_barrier_free_from(&func, &cfg, entry, 0, src, &[(next, invoke_slot)]).is_none(),
            "barrier site at ui == plain_ops.len() must fail closed"
        );
        // Valid in-range plain op index `0` in `next` succeeds.
        assert!(
            check_barrier_free_from(&func, &cfg, entry, 0, src, &[(next, 0)]).is_some(),
            "valid in-range barrier site must succeed"
        );
    }

    #[test]
    fn readonly_copy_forwarding_skips_scalar_fields_at_depth_one_and_depth_two() {
        use crate::jir::origin::OriginId;
        use crate::jir::repr::FuncBuilder;
        use crate::jir::semantic::{AbiSignature, ItemId, Signature};
        use mires_object::jir::types::IntFacts;

        const O: OriginId = OriginId(0);
        const U32: TypeId = TypeId(1);
        const INNER: TypeId = TypeId(2);
        const OUTER: TypeId = TypeId(3);

        let mut table = TypeTable::new();
        let mut u32_js = base_js(U32);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4),
            js: u32_js,
        });
        table.insert(struct_desc(INNER, vec![U32], 4));
        table.insert(struct_desc(OUTER, vec![INNER], 4));

        // 1. Depth-1 scalar field: `c = Copy(src_inner); x = Field(c, 0): u32; return x`.
        //    `needs_clone(U32) == false`, so `x` must NOT be added to `derived_fields` (whose
        //    terminator use in `Return(Some(x))` would reject copy forwarding!).
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(401),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![INNER],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let src = b.param(INNER, O);
            let copy = b.op(entry, OpKind::Copy(src), INNER, O);
            let x = b.op(
                entry,
                OpKind::Field {
                    base: copy,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(x)));
            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            let mut cache = FreshOwnedTypeCache::default();
            assert!(
                run_elide_same_block(&mut func, &table, &mut cfg, &mut cache),
                "readonly Copy with scalar Field(copy, 0) returned must forward to src"
            );
            assert!(
                func.blocks[entry].plain_ops.iter().any(|op| matches!(
                    op.kind,
                    OpKind::Field { base, field: 0, .. } if base == src
                )),
                "Field must read directly from src"
            );
        }

        // 2. Depth-2 scalar field via derived cloning field:
        //    `c = Copy(src_outer); inner = Field(c, 0): INNER; x = Field(inner, 0): u32; return x`.
        //    `inner` has `needs_clone == true` (tracked in `derived_fields`), while `x` has
        //    `needs_clone == false` and must NOT be tracked in `derived_fields`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(402),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![OUTER],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let src = b.param(OUTER, O);
            let copy = b.op(entry, OpKind::Copy(src), OUTER, O);
            let inner = b.op(
                entry,
                OpKind::Field {
                    base: copy,
                    variant: None,
                    field: 0,
                },
                INNER,
                O,
            );
            let x = b.op(
                entry,
                OpKind::Field {
                    base: inner,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(x)));
            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            let mut cache = FreshOwnedTypeCache::default();
            assert!(
                run_elide_same_block(&mut func, &table, &mut cfg, &mut cache),
                "readonly Copy with nested cloning Field -> scalar Field returned must forward"
            );
            assert!(
                func.blocks[entry].plain_ops.iter().any(|op| matches!(
                    op.kind,
                    OpKind::Field { base, field: 0, .. } if base == src
                )),
                "outer Field must read directly from src"
            );
        }
    }

    fn cross_cfg_copy_test_table() -> TypeTable {
        use mires_object::jir::types::{FloatWidth, IntFacts, PointerForm};

        const U32: TypeId = TypeId(1);
        const F64: TypeId = TypeId(2);
        const PAIR: TypeId = TypeId(3);
        const ARR2: TypeId = TypeId(4);
        const REF_F64: TypeId = TypeId(5);
        const MUT_REF_PAIR: TypeId = TypeId(6);

        let mut table = TypeTable::new();
        let mut u32_js = base_js(U32);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4),
            js: u32_js,
        });
        table.insert(TypeDescriptor {
            id: F64,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: sized(8),
            js: base_js(F64),
        });
        table.insert(struct_desc(PAIR, vec![U32, U32], 8));
        let mut arr_js = base_js(ARR2);
        arr_js.is_indirect = true;
        arr_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: ARR2,
            name: None,
            kind: TypeKind::Array {
                element: F64,
                length: 2,
            },
            layout: sized(16),
            js: arr_js,
        });
        let mut ref_f64_js = base_js(REF_F64);
        ref_f64_js.shape = JsShape::Pointer(PointerForm::Slot);
        table.insert(TypeDescriptor {
            id: REF_F64,
            name: None,
            kind: TypeKind::Reference {
                pointee: F64,
                mutable: false,
            },
            layout: sized(4),
            js: ref_f64_js,
        });
        let mut mut_ref_pair_js = base_js(MUT_REF_PAIR);
        mut_ref_pair_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: MUT_REF_PAIR,
            name: None,
            kind: TypeKind::Reference {
                pointee: PAIR,
                mutable: true,
            },
            layout: sized(4),
            js: mut_ref_pair_js,
        });
        table
    }

    #[test]
    fn cross_cfg_fresh_copy_elision_and_loop_guard() {
        use crate::jir::origin::OriginId;
        use crate::jir::repr::{BlockTarget, FuncBuilder, SwitchCase};
        use crate::jir::semantic::{AbiSignature, ItemId, Signature};

        const O: OriginId = OriginId(0);
        const U32: TypeId = TypeId(1);
        const PAIR: TypeId = TypeId(3);
        let table = cross_cfg_copy_test_table();

        // 1. Cross-block fresh `Copy -> Move` (entry -> next).
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(501),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32],
                    result: PAIR,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let next = b.block();
            let x = b.param(U32, O);
            let agg = b.op(
                entry,
                OpKind::Aggregate {
                    ty: PAIR,
                    variant: 0,
                    active_field: None,
                    fields: vec![x, x],
                },
                PAIR,
                O,
            );
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(next)));
            let c = b.op(next, OpKind::Copy(agg), PAIR, O);
            b.terminate(next, RTerm::Return(Some(c)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify");
            let mut cfg = CfgCache::new();
            let mut cache = FreshOwnedTypeCache::default();
            assert!(run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            func.verify(&table).expect("post verify");
            assert!(matches!(func.blocks[next].plain_ops[0].kind, OpKind::Move(v) if v == agg));
        }

        // 2. Negative loop test: fresh def outside loop MUST NOT turn `Copy` inside loop into `Move`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(502),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32],
                    result: PAIR,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let lp = b.block();
            let exit = b.block();
            let x = b.param(U32, O);
            let agg = b.op(
                entry,
                OpKind::Aggregate {
                    ty: PAIR,
                    variant: 0,
                    active_field: None,
                    fields: vec![x, x],
                },
                PAIR,
                O,
            );
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(lp)));
            let c = b.op(lp, OpKind::Copy(agg), PAIR, O);
            b.terminate(
                lp,
                RTerm::Switch {
                    scrut: x,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, lp)],
                    default: BlockTarget::new(exit, vec![c]),
                },
            );
            let out = b.block_param(exit, PAIR, O);
            b.terminate(exit, RTerm::Return(Some(out)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify");
            let mut cfg = CfgCache::new();
            let mut cache = FreshOwnedTypeCache::default();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            assert!(matches!(func.blocks[lp].plain_ops[0].kind, OpKind::Copy(v) if v == agg));
        }
    }

    #[test]
    fn cross_cfg_readonly_copy_merge_and_borrow_forwarding() {
        use crate::jir::origin::OriginId;
        use crate::jir::repr::{BlockTarget, FuncBuilder, SwitchCase};
        use crate::jir::semantic::{AbiSignature, ItemId, Signature};

        const O: OriginId = OriginId(0);
        const U32: TypeId = TypeId(1);
        const F64: TypeId = TypeId(2);
        const PAIR: TypeId = TypeId(3);
        const ARR2: TypeId = TypeId(4);
        const REF_F64: TypeId = TypeId(5);
        const MUT_REF_PAIR: TypeId = TypeId(6);
        let table = cross_cfg_copy_test_table();

        // 3. Diamond `Switch` -> `Goto merge(p)` positive read-only forwarding on both arms.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(503),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32, PAIR, PAIR],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let left = b.block();
            let right = b.block();
            let merge = b.block();
            let cond = b.param(U32, O);
            let s1 = b.param(PAIR, O);
            let s2 = b.param(PAIR, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, left)],
                    default: BlockTarget::bare(right),
                },
            );
            let c1 = b.op(left, OpKind::Copy(s1), PAIR, O);
            b.terminate(left, RTerm::Goto(BlockTarget::new(merge, vec![c1])));
            let c2 = b.op(right, OpKind::Copy(s2), PAIR, O);
            b.terminate(right, RTerm::Goto(BlockTarget::new(merge, vec![c2])));
            let p = b.block_param(merge, PAIR, O);
            let f = b.op(
                merge,
                OpKind::Field {
                    base: p,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            b.terminate(merge, RTerm::Return(Some(f)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify");
            let mut cfg = CfgCache::new();
            let mut cache = FreshOwnedTypeCache::default();
            assert!(run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            func.verify(&table).expect("post verify");
            assert_eq!(func.blocks[left].term.edges()[0].1, &[s1]);
            assert_eq!(func.blocks[right].term.edges()[0].1, &[s2]);
        }

        // 4. Negative diamond: intervening `StoreThrough` in `merge` before `Field(p, 0)` MUST
        //    block forwarding on both arms.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(504),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 4,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32, PAIR, PAIR, MUT_REF_PAIR],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let left = b.block();
            let right = b.block();
            let merge = b.block();
            let cond = b.param(U32, O);
            let s1 = b.param(PAIR, O);
            let s2 = b.param(PAIR, O);
            let mptr = b.param(MUT_REF_PAIR, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, left)],
                    default: BlockTarget::bare(right),
                },
            );
            let c1 = b.op(left, OpKind::Copy(s1), PAIR, O);
            b.terminate(left, RTerm::Goto(BlockTarget::new(merge, vec![c1])));
            let c2 = b.op(right, OpKind::Copy(s2), PAIR, O);
            b.terminate(right, RTerm::Goto(BlockTarget::new(merge, vec![c2])));
            let p = b.block_param(merge, PAIR, O);
            b.effect(merge, OpKind::StoreThrough { ptr: mptr, v: s2 }, O);
            let f = b.op(
                merge,
                OpKind::Field {
                    base: p,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            b.terminate(merge, RTerm::Return(Some(f)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify");
            let mut cfg = CfgCache::new();
            let mut cache = FreshOwnedTypeCache::default();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            assert_eq!(func.blocks[left].term.edges()[0].1, &[c1]);
            assert_eq!(func.blocks[right].term.edges()[0].1, &[c2]);
        }

        // 5. Negative loop-back mutation: `merge(p) -> Field(p) -> body(StoreThrough) -> merge(p)`
        //    MUST block forwarding `c1 = Copy(s1)`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(505),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32, PAIR, MUT_REF_PAIR],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let merge = b.block();
            let body = b.block();
            let exit = b.block();
            let cond = b.param(U32, O);
            let s1 = b.param(PAIR, O);
            let mptr = b.param(MUT_REF_PAIR, O);
            let c1 = b.op(entry, OpKind::Copy(s1), PAIR, O);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(merge, vec![c1])));
            let p = b.block_param(merge, PAIR, O);
            let f = b.op(
                merge,
                OpKind::Field {
                    base: p,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            b.terminate(
                merge,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, body)],
                    default: BlockTarget::new(exit, vec![f]),
                },
            );
            b.effect(body, OpKind::StoreThrough { ptr: mptr, v: s1 }, O);
            b.terminate(body, RTerm::Goto(BlockTarget::new(merge, vec![p])));
            let out = b.block_param(exit, U32, O);
            b.terminate(exit, RTerm::Return(Some(out)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify");
            let mut cfg = CfgCache::new();
            let mut cache = FreshOwnedTypeCache::default();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            assert_eq!(func.blocks[entry].term.edges()[0].1, &[c1]);
        }

        // 6. Read-only `[f64; 2]` `Copy` -> `BorrowView(Value(copy), [ConstantIndex(0)], false)` ->
        //    `Deref` forwards directly to `src`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(506),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ARR2],
                    result: F64,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let src = b.param(ARR2, O);
            let copy = b.op(entry, OpKind::Copy(src), ARR2, O);
            let elem_ref = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(copy),
                    path: vec![Proj::ConstantIndex {
                        offset: 0,
                        min_length: 2,
                        from_end: false,
                    }],
                    mutable: false,
                },
                REF_F64,
                O,
            );
            let val = b.op(entry, OpKind::Deref(elem_ref), F64, O);
            b.terminate(entry, RTerm::Return(Some(val)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify");
            let mut cfg = CfgCache::new();
            let mut cache = FreshOwnedTypeCache::default();
            assert!(run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            func.verify(&table).expect("post verify");
            assert!(matches!(
                func.blocks[entry].plain_ops[1].kind,
                OpKind::BorrowView {
                    root: Root::Value(r),
                    mutable: false,
                    ..
                } if r == src
            ));
        }
    }

    #[test]
    fn elides_single_use_needs_drop_entry_param_and_owned_user_enum_copies() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};

        const U32: TypeId = TypeId(1);
        const OWNED_VEC: TypeId = TypeId(2);
        const USER_ENUM: TypeId = TypeId(3);
        const UNIT: TypeId = TypeId(4);
        const O: OriginId = OriginId(0);

        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(UNIT),
        });
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(U32),
        });
        let mut vec_layout = LayoutFacts::sized(12, NonZeroU64::new(4).unwrap());
        vec_layout.drop = mires_object::jir::types::DropKind::Own;
        table.insert(TypeDescriptor {
            id: OWNED_VEC,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(700),
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(1),
                    fields: IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Vec(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: vec_layout,
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(OWNED_VEC)
            },
        });
        let mut enum_layout = LayoutFacts::sized(16, NonZeroU64::new(4).unwrap());
        enum_layout.drop = mires_object::jir::types::DropKind::Structural;
        table.insert(TypeDescriptor {
            id: USER_ENUM,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(701),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        mires_object::jir::types::VariantDescriptor {
                            name: StrId(2),
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        mires_object::jir::types::VariantDescriptor {
                            name: StrId(3),
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: OWNED_VEC,
                                offset: 4,
                            }]),
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta::default(),
                },
            },
            layout: enum_layout,
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(USER_ENUM)
            },
        });

        // 1. Positive: single-use move-only (`needs_drop`) entry param `Copy` -> `Move`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(710),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![USER_ENUM],
                    result: USER_ENUM,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(USER_ENUM, O);
            let c = b.op(e, OpKind::Copy(p), USER_ENUM, O);
            b.terminate(e, RTerm::Return(Some(c)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify");
            let mut cfg = CfgCache::new();
            let mut cache = FreshOwnedTypeCache::default();
            assert!(run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            func.verify(&table).expect("post verify");
            assert!(matches!(func.blocks[e].plain_ops[0].kind, OpKind::Move(v) if v == p));
        }

        // 2. Positive: fresh call returning a user enum containing `Vec` -> `Copy` elided to `Move`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(711),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: USER_ENUM,
                },
            );
            let e = FuncBuilder::ENTRY;
            let val = b.op(
                e,
                OpKind::Call {
                    callee: mires_jir_ssa::repr::RCallee::Direct {
                        item: ItemId {
                            definition: def_id(712),
                            instantiation: 0,
                        },
                        link_name: StrId(4),
                    },
                    args: Vec::new(),
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                    semantic: mires_object::jir::semantic::CallSemantic::Ordinary,
                },
                USER_ENUM,
                O,
            );
            let c = b.op(e, OpKind::Copy(val), USER_ENUM, O);
            b.terminate(e, RTerm::Return(Some(c)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify");
            let mut cfg = CfgCache::new();
            let mut cache = FreshOwnedTypeCache::default();
            assert!(run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            func.verify(&table).expect("post verify");
            assert!(matches!(func.blocks[e].plain_ops[1].kind, OpKind::Move(v) if v == val));
        }

        // 3. Negative: entry param used twice MUST stay `Copy`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(713),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![OWNED_VEC],
                    result: OWNED_VEC,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(OWNED_VEC, O);
            let c1 = b.op(e, OpKind::Copy(p), OWNED_VEC, O);
            let _c2 = b.op(e, OpKind::Copy(p), OWNED_VEC, O);
            b.terminate(e, RTerm::Return(Some(c1)));
            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            let mut cache = FreshOwnedTypeCache::default();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            assert!(matches!(func.blocks[e].plain_ops[0].kind, OpKind::Copy(v) if v == p));
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "constructs synthetic Payload/Issue/NodeKind type table and verifies positive + fail-closed switch cases"
    )]
    #[test]
    fn path_sensitive_elides_payload_multi_arm_switch_and_container_types_fail_closed() {
        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, SwitchCase};
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};

        const UNIT: TypeId = TypeId(1);
        const U32: TypeId = TypeId(2);
        const BOOL: TypeId = TypeId(3);
        const JS_VAL: TypeId = TypeId(4);
        const STR_TY: TypeId = TypeId(15);
        const IMM_STR_REF: TypeId = TypeId(5);
        const IMM_U32_REF: TypeId = TypeId(16);
        const MUT_U32_REF: TypeId = TypeId(6);
        const OWNED_VEC: TypeId = TypeId(7);
        const OWNED_RC: TypeId = TypeId(8);
        const OWNED_BOX: TypeId = TypeId(9);
        const PAYLOAD_TY: TypeId = TypeId(10);
        const ISSUE_TY: TypeId = TypeId(11);
        const NODE_KIND_TY: TypeId = TypeId(12);
        const COPY_STRUCT_TY: TypeId = TypeId(13);
        const MUT_REF_STRUCT_TY: TypeId = TypeId(14);
        const IMM_U32_REF_STRUCT_TY: TypeId = TypeId(17);
        const O: OriginId = OriginId(0);

        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(UNIT),
        });
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4),
            js: JsFacts::plain(U32),
        });
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: sized(1),
            js: JsFacts::plain(BOOL),
        });
        // Direct non-cloning `JsValue` (`PinnedBoundary::Host`, `!is_indirect && !needs_clone`).
        table.insert(TypeDescriptor {
            id: JS_VAL,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(800),
                args: Vec::new(),
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: StrId(1),
                    fields: IndexVec::from(vec![field(U32)]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(4),
            js: JsFacts::plain(JS_VAL),
        });
        // Unsized `str` and immutable non-cloning `&str` reference.
        table.insert(TypeDescriptor {
            id: STR_TY,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(STR_TY),
        });
        table.insert(TypeDescriptor {
            id: IMM_STR_REF,
            name: None,
            kind: TypeKind::Reference {
                pointee: STR_TY,
                mutable: false,
            },
            layout: sized(8),
            js: JsFacts::plain(IMM_STR_REF),
        });
        // Non-`str` immutable `&u32` reference (must fail closed in container walk).
        table.insert(TypeDescriptor {
            id: IMM_U32_REF,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            layout: sized(8),
            js: JsFacts::plain(IMM_U32_REF),
        });
        table.insert(TypeDescriptor {
            id: MUT_U32_REF,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: true,
            },
            layout: sized(8),
            js: JsFacts::plain(MUT_U32_REF),
        });
        let mk_container =
            |id: TypeId, hash: u64, cand: mires_object::jir::types::StructCandidate| {
                let mut layout = sized(12);
                layout.drop = mires_object::jir::types::DropKind::Own;
                TypeDescriptor {
                    id,
                    name: None,
                    kind: TypeKind::Adt {
                        def: def_id(hash),
                        args: vec![U32],
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: StrId(2),
                            fields: IndexVec::new(),
                            meta: StructMeta {
                                candidate: cand,
                                ..StructMeta::default()
                            },
                        },
                    },
                    layout,
                    js: JsFacts {
                        is_indirect: true,
                        needs_clone: true,
                        ..JsFacts::plain(id)
                    },
                }
            };
        table.insert(mk_container(
            OWNED_VEC,
            801,
            mires_object::jir::types::StructCandidate::Vec(
                mires_object::jir::types::HeapAllocator::Global,
            ),
        ));
        table.insert(mk_container(
            OWNED_RC,
            802,
            mires_object::jir::types::StructCandidate::Rc(
                mires_object::jir::types::HeapAllocator::Global,
            ),
        ));
        table.insert(mk_container(
            OWNED_BOX,
            803,
            mires_object::jir::types::StructCandidate::Box(
                mires_object::jir::types::HeapAllocator::Global,
            ),
        ));

        let mut payload_desc = struct_desc(PAYLOAD_TY, vec![JS_VAL, OWNED_VEC, BOOL, BOOL], 24);
        payload_desc.layout.drop = mires_object::jir::types::DropKind::Structural;
        table.insert(payload_desc);

        let mut issue_desc =
            struct_desc(ISSUE_TY, vec![IMM_STR_REF, JS_VAL, OWNED_VEC, OWNED_RC], 32);
        issue_desc.layout.drop = mires_object::jir::types::DropKind::Structural;
        table.insert(issue_desc);

        let mut node_kind_desc = enum_desc(
            NODE_KIND_TY,
            vec![vec![IMM_STR_REF], vec![OWNED_BOX, OWNED_VEC]],
        );
        node_kind_desc.layout.drop = mires_object::jir::types::DropKind::Structural;
        table.insert(node_kind_desc);

        // `!needs_drop` `Copy` struct (must NEVER be elided as an entry param).
        table.insert(struct_desc(COPY_STRUCT_TY, vec![JS_VAL, U32], 8));
        // Struct holding `&mut u32` or non-`str` `&u32` (must fail closed).
        let mut mut_ref_struct = struct_desc(MUT_REF_STRUCT_TY, vec![MUT_U32_REF, OWNED_VEC], 24);
        mut_ref_struct.layout.drop = mires_object::jir::types::DropKind::Structural;
        table.insert(mut_ref_struct);
        let mut imm_u32_ref_struct =
            struct_desc(IMM_U32_REF_STRUCT_TY, vec![IMM_U32_REF, OWNED_VEC], 24);
        imm_u32_ref_struct.layout.drop = mires_object::jir::types::DropKind::Structural;
        table.insert(imm_u32_ref_struct);

        let mut cache = FreshOwnedTypeCache::default();
        assert!(cache.is_fresh_owned_or_container_ty(&table, PAYLOAD_TY));
        assert!(cache.is_fresh_owned_or_container_ty(&table, ISSUE_TY));
        assert!(cache.is_fresh_owned_or_container_ty(&table, NODE_KIND_TY));
        assert!(!cache.is_fresh_owned_or_container_ty(&table, JS_VAL));
        assert!(!cache.is_fresh_owned_or_container_ty(&table, MUT_REF_STRUCT_TY));
        assert!(!cache.is_fresh_owned_or_container_ty(&table, IMM_U32_REF_STRUCT_TY));

        // 1. Positive: `Payload` (`needs_drop`) entry param read via scalar `Field(b, 0)` in entry
        //    and copied in two mutually exclusive `Switch` arms -> BOTH elide to `OpKind::Move`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(810),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32, PAYLOAD_TY],
                    result: PAYLOAD_TY,
                },
            );
            let e = FuncBuilder::ENTRY;
            let tag = b.param(U32, O);
            let payload = b.param(PAYLOAD_TY, O);
            let _js_val = b.op(
                e,
                OpKind::Field {
                    base: payload,
                    variant: None,
                    field: 0,
                },
                JS_VAL,
                O,
            );
            let arm0 = b.block();
            let arm1 = b.block();
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: tag,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, arm0)],
                    default: BlockTarget::bare(arm1),
                },
            );
            let c0 = b.op(arm0, OpKind::Copy(payload), PAYLOAD_TY, O);
            b.terminate(arm0, RTerm::Return(Some(c0)));
            let c1 = b.op(arm1, OpKind::Copy(payload), PAYLOAD_TY, O);
            b.terminate(arm1, RTerm::Return(Some(c1)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify");
            let mut cfg = CfgCache::new();
            assert!(run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            func.verify(&table).expect("post verify");
            assert!(matches!(
                func.blocks[arm0].plain_ops[0].kind,
                OpKind::Move(v) if v == payload
            ));
            assert!(matches!(
                func.blocks[arm1].plain_ops[0].kind,
                OpKind::Move(v) if v == payload
            ));
        }

        // 2. Negative: `!needs_drop` (`Copy`) entry param MUST NOT be elided even across switch arms.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(811),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32, COPY_STRUCT_TY],
                    result: COPY_STRUCT_TY,
                },
            );
            let e = FuncBuilder::ENTRY;
            let tag = b.param(U32, O);
            let p = b.param(COPY_STRUCT_TY, O);
            let arm0 = b.block();
            let arm1 = b.block();
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: tag,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, arm0)],
                    default: BlockTarget::bare(arm1),
                },
            );
            let c0 = b.op(arm0, OpKind::Copy(p), COPY_STRUCT_TY, O);
            b.terminate(arm0, RTerm::Return(Some(c0)));
            let c1 = b.op(arm1, OpKind::Copy(p), COPY_STRUCT_TY, O);
            b.terminate(arm1, RTerm::Return(Some(c1)));
            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            assert!(matches!(func.blocks[arm0].plain_ops[0].kind, OpKind::Copy(v) if v == p));
        }

        // 3. Negative: `Payload` used AFTER a `Copy` on a reachable successor MUST stay `Copy`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(812),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![PAYLOAD_TY],
                    result: PAYLOAD_TY,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(PAYLOAD_TY, O);
            let c = b.op(e, OpKind::Copy(p), PAYLOAD_TY, O);
            let after = b.block();
            b.terminate(e, RTerm::Goto(BlockTarget::bare(after)));
            let _read_after = b.op(
                after,
                OpKind::Field {
                    base: p,
                    variant: None,
                    field: 0,
                },
                JS_VAL,
                O,
            );
            b.terminate(after, RTerm::Return(Some(c)));
            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            assert!(matches!(func.blocks[e].plain_ops[0].kind, OpKind::Copy(v) if v == p));
        }
    }

    #[test]
    fn elides_dead_source_field_copy_after_recursive_needs_clone_scalar_obs_and_fails_closed() {
        use crate::jir::origin::{CallerLocation, OriginId};
        use crate::jir::repr::{BlockTarget, FuncBuilder, RCallee, RTerm};
        use crate::jir::semantic::{AbiSignature, CallSemantic, ItemId, Signature};
        use mires_object::jir::types::{DropKind, VariantDescriptor, WireEnumRepr};

        const O: OriginId = OriginId(0);
        const U32: TypeId = TypeId(1);
        const INNER_ENUM: TypeId = TypeId(2);
        const OUTER_ENUM: TypeId = TypeId(3);
        const NODE_TY: TypeId = TypeId(4);

        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4),
            js: base_js(U32),
        });
        let mk_clone_enum = |id: TypeId, hash: u64, payload_ty: TypeId| {
            let mut js = base_js(id);
            js.needs_clone = true;
            js.is_indirect = true;
            js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            let mut layout = sized(8);
            layout.drop = DropKind::Structural;
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: def_id(hash),
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: StrId(1),
                                fields: IndexVec::from(vec![field(payload_ty)]),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: StrId(2),
                                fields: IndexVec::new(),
                                logical_discr: 1,
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout,
                js,
            }
        };
        table.insert(mk_clone_enum(INNER_ENUM, 901, U32));
        table.insert(mk_clone_enum(OUTER_ENUM, 902, INNER_ENUM));
        let mut node_desc = struct_desc(NODE_TY, vec![OUTER_ENUM, U32], 12);
        node_desc.layout.drop = DropKind::Structural;
        table.insert(node_desc);

        let mut cache = FreshOwnedTypeCache::default();

        // 1. Positive: `v = Field(node, 0); Discriminant(v); sub = Field(v, Some(0), 0); Discriminant(sub);`
        //    followed by `k = Field(node, 0); out = Copy(k)` elides `Copy(k)` -> `Move(k)`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(910),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![NODE_TY],
                    result: OUTER_ENUM,
                },
            );
            let e = FuncBuilder::ENTRY;
            let node = b.param(NODE_TY, O);
            let v = b.op(
                e,
                OpKind::Field {
                    base: node,
                    variant: None,
                    field: 0,
                },
                OUTER_ENUM,
                O,
            );
            let _t1 = b.op(e, OpKind::Discriminant(v), U32, O);
            let sub = b.op(
                e,
                OpKind::Field {
                    base: v,
                    variant: Some(0),
                    field: 0,
                },
                INNER_ENUM,
                O,
            );
            let _t2 = b.op(e, OpKind::Discriminant(sub), U32, O);
            let k = b.op(
                e,
                OpKind::Field {
                    base: node,
                    variant: None,
                    field: 0,
                },
                OUTER_ENUM,
                O,
            );
            let out = b.op(e, OpKind::Copy(k), OUTER_ENUM, O);
            b.terminate(e, RTerm::Return(Some(out)));

            let mut func = b.finish();
            func.verify(&table).expect("pre verify");
            let mut cfg = CfgCache::new();
            assert!(
                run_elide_same_block(&mut func, &table, &mut cfg, &mut cache),
                "recursive pure scalar obs on needs_clone field must elide dead-source Copy(k)"
            );
            func.verify(&table).expect("post verify");
            assert!(matches!(
                func.blocks[e].plain_ops.last().unwrap().kind,
                OpKind::Move(src) if src == k
            ));
        }

        // 2. Negative: `v` escapes to an opaque `Call` before `Copy(k)` -> MUST stay `Copy(k)`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(911),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![NODE_TY],
                    result: OUTER_ENUM,
                },
            );
            let e = FuncBuilder::ENTRY;
            let node = b.param(NODE_TY, O);
            let v = b.op(
                e,
                OpKind::Field {
                    base: node,
                    variant: None,
                    field: 0,
                },
                OUTER_ENUM,
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(999),
                            instantiation: 0,
                        },
                        link_name: StrId(99),
                    },
                    args: vec![v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let k = b.op(
                e,
                OpKind::Field {
                    base: node,
                    variant: None,
                    field: 0,
                },
                OUTER_ENUM,
                O,
            );
            let out = b.op(e, OpKind::Copy(k), OUTER_ENUM, O);
            b.terminate(e, RTerm::Return(Some(out)));

            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            assert!(matches!(
                func.blocks[e].plain_ops.last().unwrap().kind,
                OpKind::Copy(src) if src == k
            ));
        }

        // 3. Negative: `v` observed AFTER `Copy(k)` (live past move!) -> MUST stay `Copy(k)`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(912),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![NODE_TY],
                    result: OUTER_ENUM,
                },
            );
            let e = FuncBuilder::ENTRY;
            let node = b.param(NODE_TY, O);
            let v = b.op(
                e,
                OpKind::Field {
                    base: node,
                    variant: None,
                    field: 0,
                },
                OUTER_ENUM,
                O,
            );
            let k = b.op(
                e,
                OpKind::Field {
                    base: node,
                    variant: None,
                    field: 0,
                },
                OUTER_ENUM,
                O,
            );
            let out = b.op(e, OpKind::Copy(k), OUTER_ENUM, O);
            let after = b.block();
            b.terminate(e, RTerm::Goto(BlockTarget::bare(after)));
            let _late_tag = b.op(after, OpKind::Discriminant(v), U32, O);
            b.terminate(after, RTerm::Return(Some(out)));

            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            assert!(matches!(
                func.blocks[e].plain_ops.last().unwrap().kind,
                OpKind::Copy(src) if src == k
            ));
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "bundled positive and fail-closed negative post-mutation dead-source move test cases sharing ADT setup"
    )]
    fn elides_dead_source_copy_after_in_place_field_mutation_and_local_vec_push_and_fails_closed() {
        use crate::jir::origin::{CallerLocation, OriginId};
        use crate::jir::repr::{BlockTarget, FuncBuilder, Proj, RCallee, RTerm, Root, SwitchCase};
        use crate::jir::semantic::{
            AbiSignature, CallSemantic, ItemId, Signature, StandardOperation,
        };
        use mires_object::jir::types::{DropKind, HeapAllocator, PointerForm, StructCandidate};

        const O: OriginId = OriginId(0);
        const U32: TypeId = TypeId(1);
        const VEC_U32: TypeId = TypeId(2);
        const MUT_REF_VEC: TypeId = TypeId(3);
        const ISSUE_TY: TypeId = TypeId(4);
        const RAW_ISSUE: TypeId = TypeId(5);

        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4),
            js: base_js(U32),
        });
        let mut vec_js = base_js(VEC_U32);
        vec_js.needs_clone = true;
        vec_js.is_indirect = true;
        let mut vec_layout = sized(16);
        vec_layout.drop = DropKind::Own;
        table.insert(TypeDescriptor {
            id: VEC_U32,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(920),
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(920),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: vec_layout,
            js: vec_js,
        });
        let mut mr_js = base_js(MUT_REF_VEC);
        mr_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: MUT_REF_VEC,
            name: None,
            kind: TypeKind::Reference {
                pointee: VEC_U32,
                mutable: true,
            },
            layout: sized(8),
            js: mr_js,
        });
        let mut issue_desc = struct_desc(ISSUE_TY, vec![U32, VEC_U32], 20);
        issue_desc.layout.drop = DropKind::Structural;
        table.insert(issue_desc);
        let mut raw_js = base_js(RAW_ISSUE);
        raw_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: RAW_ISSUE,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: ISSUE_TY,
                mutable: true,
            },
            layout: sized(8),
            js: raw_js,
        });

        let mut cache = FreshOwnedTypeCache::default();

        // 1. Positive: `f = Move(entry_issue); SetField(f, 0, x); br = phi(&mut f.path, &mut f.path);
        //    VecPush(br, x); g = Move(f); out = Copy(g)` elides `Copy(g)` -> `Move(g)`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(930),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ISSUE_TY, U32],
                    result: ISSUE_TY,
                },
            );
            let e = FuncBuilder::ENTRY;
            let issue = b.param(ISSUE_TY, O);
            let x = b.param(U32, O);
            let f = b.op(e, OpKind::Move(issue), ISSUE_TY, O);
            b.effect(
                e,
                OpKind::SetField {
                    base: f,
                    variant: None,
                    field: 0,
                    v: x,
                },
                O,
            );
            let arm0 = b.block();
            let arm1 = b.block();
            let merge = b.block();
            let br_phi = b.block_param(merge, MUT_REF_VEC, O);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: x,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, arm0)],
                    default: BlockTarget::bare(arm1),
                },
            );
            let br0 = b.op(
                arm0,
                OpKind::BorrowView {
                    root: Root::Value(f),
                    path: vec![Proj::Field {
                        field: 1,
                        ty: VEC_U32,
                    }],
                    mutable: true,
                },
                MUT_REF_VEC,
                O,
            );
            b.terminate(arm0, RTerm::Goto(BlockTarget::new(merge, vec![br0])));
            let br1 = b.op(
                arm1,
                OpKind::BorrowView {
                    root: Root::Value(f),
                    path: vec![Proj::Field {
                        field: 1,
                        ty: VEC_U32,
                    }],
                    mutable: true,
                },
                MUT_REF_VEC,
                O,
            );
            b.terminate(arm1, RTerm::Goto(BlockTarget::new(merge, vec![br1])));
            b.effect(
                merge,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(931),
                            instantiation: 0,
                        },
                        link_name: StrId(931),
                    },
                    args: vec![br_phi, x],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecPush),
                },
                O,
            );
            let g = b.op(merge, OpKind::Move(f), ISSUE_TY, O);
            let out = b.op(merge, OpKind::Copy(g), ISSUE_TY, O);
            b.terminate(merge, RTerm::Return(Some(out)));

            let mut func = b.finish();
            func.verify(&table).expect("pre verify post-mut");
            let mut cfg = CfgCache::new();
            assert!(
                run_elide_same_block(&mut func, &table, &mut cfg, &mut cache),
                "post-field-mutation dead-source Copy(g) must elide to Move(g)"
            );
            func.verify(&table).expect("post verify post-mut");
            assert!(matches!(
                func.blocks[merge].plain_ops.last().unwrap().kind,
                OpKind::Move(src) if src == g
            ));
        }

        // 2. Negative: `&mut f.path` passed to an opaque `Call` (could stash alias) -> MUST stay `Copy(g)`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(932),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ISSUE_TY, U32],
                    result: ISSUE_TY,
                },
            );
            let e = FuncBuilder::ENTRY;
            let issue = b.param(ISSUE_TY, O);
            let x = b.param(U32, O);
            let f = b.op(e, OpKind::Move(issue), ISSUE_TY, O);
            let br = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(f),
                    path: vec![Proj::Field {
                        field: 1,
                        ty: VEC_U32,
                    }],
                    mutable: true,
                },
                MUT_REF_VEC,
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(933),
                            instantiation: 0,
                        },
                        link_name: StrId(933),
                    },
                    args: vec![br, x],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let g = b.op(e, OpKind::Move(f), ISSUE_TY, O);
            let out = b.op(e, OpKind::Copy(g), ISSUE_TY, O);
            b.terminate(e, RTerm::Return(Some(out)));

            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            assert!(matches!(
                func.blocks[e].plain_ops.last().unwrap().kind,
                OpKind::Copy(src) if src == g
            ));
        }

        // 3. Negative: `RawView` taken on `f` -> MUST stay `Copy(g)`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(934),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ISSUE_TY],
                    result: ISSUE_TY,
                },
            );
            let e = FuncBuilder::ENTRY;
            let issue = b.param(ISSUE_TY, O);
            let f = b.op(e, OpKind::Move(issue), ISSUE_TY, O);
            let _rv = b.op(
                e,
                OpKind::RawView {
                    root: Root::Value(f),
                    path: Vec::new(),
                    mutable: true,
                },
                RAW_ISSUE,
                O,
            );
            let g = b.op(e, OpKind::Move(f), ISSUE_TY, O);
            let out = b.op(e, OpKind::Copy(g), ISSUE_TY, O);
            b.terminate(e, RTerm::Return(Some(out)));

            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            assert!(matches!(
                func.blocks[e].plain_ops.last().unwrap().kind,
                OpKind::Copy(src) if src == g
            ));
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "positive and fail-closed negative tests for single-owner dead CellLoad copy elision"
    )]
    fn elides_single_owner_dead_cell_load_copies_and_fails_closed() {
        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RCallee, SwitchCase};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, CallSemantic, DirectItemRef, ItemId, Signature,
        };

        const UNIT: TypeId = TypeId(1);
        const U32: TypeId = TypeId(2);
        const BOOL: TypeId = TypeId(3);
        const VEC_U32: TypeId = TypeId(4);
        const DETAILS: TypeId = TypeId(5);
        const ISSUE: TypeId = TypeId(6);
        const COPY_PAIR: TypeId = TypeId(7);
        const MUT_REF_VEC: TypeId = TypeId(8);
        const MUT_REF_ISSUE: TypeId = TypeId(9);
        const IMM_REF_ISSUE: TypeId = TypeId(10);
        const RAW_ISSUE: TypeId = TypeId(11);
        const IMM_REF_PAIR: TypeId = TypeId(12);
        const O: OriginId = OriginId(0);

        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(UNIT),
        });
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4),
            js: JsFacts::plain(U32),
        });
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: sized(1),
            js: JsFacts::plain(BOOL),
        });
        let mut vec_layout = sized(12);
        vec_layout.drop = mires_object::jir::types::DropKind::Own;
        let mut vec_js = JsFacts::plain(VEC_U32);
        vec_js.is_indirect = true;
        vec_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: VEC_U32,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(950),
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(950),
                    fields: IndexVec::from(vec![field(U32)]),
                    meta: StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Vec(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..StructMeta::default()
                    },
                },
            },
            layout: vec_layout,
            js: vec_js,
        });
        let mut details_layout = sized(16);
        details_layout.drop = mires_object::jir::types::DropKind::Structural;
        let mut details_js = JsFacts::plain(DETAILS);
        details_js.is_indirect = true;
        details_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: DETAILS,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(951),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(951),
                    fields: IndexVec::from(vec![field(VEC_U32)]),
                    meta: StructMeta::default(),
                },
            },
            layout: details_layout,
            js: details_js,
        });
        let mut issue_layout = sized(24);
        issue_layout.drop = mires_object::jir::types::DropKind::Structural;
        let mut issue_js = JsFacts::plain(ISSUE);
        issue_js.is_indirect = true;
        issue_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: ISSUE,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(952),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(952),
                    fields: IndexVec::from(vec![field(DETAILS), field(U32)]),
                    meta: StructMeta::default(),
                },
            },
            layout: issue_layout,
            js: issue_js,
        });
        let mut pair_js = JsFacts::plain(COPY_PAIR);
        pair_js.is_indirect = true;
        pair_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: COPY_PAIR,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(953),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(953),
                    fields: IndexVec::from(vec![field(U32), field(U32)]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8),
            js: pair_js,
        });
        for (id, pointee, mutable, is_raw) in [
            (MUT_REF_VEC, VEC_U32, true, false),
            (MUT_REF_ISSUE, ISSUE, true, false),
            (IMM_REF_ISSUE, ISSUE, false, false),
            (RAW_ISSUE, ISSUE, true, true),
            (IMM_REF_PAIR, COPY_PAIR, false, false),
        ] {
            table.insert(TypeDescriptor {
                id,
                name: None,
                kind: if is_raw {
                    TypeKind::RawPointer { pointee, mutable }
                } else {
                    TypeKind::Reference { pointee, mutable }
                },
                layout: sized(8),
                js: JsFacts::plain(id),
            });
        }

        let mut cache = FreshOwnedTypeCache::default();

        // 1. Positive: whole `CellLoad` after local `VecPush` borrow, dead cell -> `Move`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(960),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ISSUE, U32],
                    result: ISSUE,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_issue = b.param(ISSUE, O);
            let x = b.param(U32, O);
            let cell = b.cell(ISSUE, true, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            b.effect(e, OpKind::CellStore { cell, v: p_issue }, O);
            let br = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: vec![
                        Proj::Field {
                            field: 0,
                            ty: DETAILS,
                        },
                        Proj::Field {
                            field: 0,
                            ty: VEC_U32,
                        },
                    ],
                    mutable: true,
                },
                MUT_REF_VEC,
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(961),
                            instantiation: 0,
                        },
                        link_name: StrId(961),
                    },
                    args: vec![br, x],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecPush),
                },
                O,
            );
            let loaded = b.op(e, OpKind::CellLoad(cell), ISSUE, O);
            let copied = b.op(e, OpKind::Copy(loaded), ISSUE, O);
            b.terminate(e, RTerm::Return(Some(copied)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify cell whole");
            let mut cfg = CfgCache::new();
            assert!(run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            func.verify(&table).expect("post verify cell whole");
            assert!(matches!(
                func.blocks[e].plain_ops.last().unwrap().kind,
                OpKind::Move(v) if v == loaded
            ));
        }

        // 2. Positive (`zod` `issue::adopt` / `acorn` `NodeKind`): `needs_drop` cell borrowed by
        //    helper call returning `()`, then `CellLoad -> Field(details) -> Copy` followed by
        //    disjoint `CellLoad -> Field(code)` -> `Copy(details)` becomes `Move(details)`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(962),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ISSUE],
                    result: DETAILS,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_issue = b.param(ISSUE, O);
            let cell = b.cell(ISSUE, true, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            b.effect(e, OpKind::CellStore { cell, v: p_issue }, O);
            let br = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_REF_ISSUE,
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(963),
                            instantiation: 0,
                        },
                        link_name: StrId(963),
                    },
                    args: vec![br],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let loaded = b.op(e, OpKind::CellLoad(cell), ISSUE, O);
            let details = b.op(
                e,
                OpKind::Field {
                    base: loaded,
                    variant: None,
                    field: 0,
                },
                DETAILS,
                O,
            );
            let copied = b.op(e, OpKind::Copy(details), DETAILS, O);
            let loaded2 = b.op(e, OpKind::CellLoad(cell), ISSUE, O);
            let _code = b.op(
                e,
                OpKind::Field {
                    base: loaded2,
                    variant: None,
                    field: 1,
                },
                U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(copied)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify cell field");
            let mut cfg = CfgCache::new();
            assert!(run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            func.verify(&table).expect("post verify cell field");
            assert!(func.blocks[e]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(copied)
                    && matches!(op.kind, OpKind::Move(v) if v == details)));
        }

        // 3. Positive: loop-reused cell overwritten by `CellStore` before reload -> `Move`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(964),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![BOOL],
                    result: UNIT,
                },
            );
            let e = FuncBuilder::ENTRY;
            let flag = b.param(BOOL, O);
            let cell = b.cell(ISSUE, true, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            let hdr = b.block();
            let exit = b.block();
            b.terminate(e, RTerm::Goto(BlockTarget::bare(hdr)));
            let fresh_issue = b.op(
                hdr,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(965),
                            instantiation: 0,
                        },
                        link_name: StrId(965),
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                ISSUE,
                O,
            );
            b.effect(
                hdr,
                OpKind::CellStore {
                    cell,
                    v: fresh_issue,
                },
                O,
            );
            let loaded = b.op(hdr, OpKind::CellLoad(cell), ISSUE, O);
            let copied = b.op(hdr, OpKind::Copy(loaded), ISSUE, O);
            b.effect(
                hdr,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(966),
                            instantiation: 0,
                        },
                        link_name: StrId(966),
                    },
                    args: vec![copied],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, hdr)],
                    default: BlockTarget::bare(exit),
                },
            );
            let u = b.op(
                exit,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Unit),
                UNIT,
                O,
            );
            b.terminate(exit, RTerm::Return(Some(u)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify loop cell");
            let mut cfg = CfgCache::new();
            assert!(run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            func.verify(&table).expect("post verify loop cell");
            assert!(func.blocks[hdr]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(copied)
                    && matches!(op.kind, OpKind::Move(v) if v == loaded)));
        }

        // 4. Negative: subsequent whole `CellLoad` after `Copy` -> MUST stay `Copy`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(967),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ISSUE],
                    result: ISSUE,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_issue = b.param(ISSUE, O);
            let cell = b.cell(ISSUE, true, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            b.effect(e, OpKind::CellStore { cell, v: p_issue }, O);
            let loaded = b.op(e, OpKind::CellLoad(cell), ISSUE, O);
            let copied = b.op(e, OpKind::Copy(loaded), ISSUE, O);
            let reload = b.op(e, OpKind::CellLoad(cell), ISSUE, O);
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(968),
                            instantiation: 0,
                        },
                        link_name: StrId(968),
                    },
                    args: vec![reload],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(e, RTerm::Return(Some(copied)));
            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
        }

        // 5. Negative: live `BorrowView` surviving across `Copy` -> MUST stay `Copy`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(969),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ISSUE],
                    result: ISSUE,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_issue = b.param(ISSUE, O);
            let cell = b.cell(ISSUE, true, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            b.effect(e, OpKind::CellStore { cell, v: p_issue }, O);
            let br = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                IMM_REF_ISSUE,
                O,
            );
            let loaded = b.op(e, OpKind::CellLoad(cell), ISSUE, O);
            let copied = b.op(e, OpKind::Copy(loaded), ISSUE, O);
            let _after_deref = b.op(e, OpKind::Deref(br), ISSUE, O);
            b.terminate(e, RTerm::Return(Some(copied)));
            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
        }

        // 6. Negative: `RawView` taken on `cell` -> MUST stay `Copy`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(970),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ISSUE],
                    result: ISSUE,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_issue = b.param(ISSUE, O);
            let cell = b.cell(ISSUE, true, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            b.effect(e, OpKind::CellStore { cell, v: p_issue }, O);
            let _rv = b.op(
                e,
                OpKind::RawView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                RAW_ISSUE,
                O,
            );
            let loaded = b.op(e, OpKind::CellLoad(cell), ISSUE, O);
            let copied = b.op(e, OpKind::Copy(loaded), ISSUE, O);
            b.terminate(e, RTerm::Return(Some(copied)));
            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
        }

        // 7. Negative: live `DropGlue::Direct` on `cell` after `Copy` -> MUST stay `Copy`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(971),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ISSUE],
                    result: ISSUE,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_issue = b.param(ISSUE, O);
            let cell = b.cell(ISSUE, true, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            b.effect(e, OpKind::CellStore { cell, v: p_issue }, O);
            let loaded = b.op(e, OpKind::CellLoad(cell), ISSUE, O);
            let copied = b.op(e, OpKind::Copy(loaded), ISSUE, O);
            b.effect(
                e,
                OpKind::Drop {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: ItemId {
                            definition: def_id(972),
                            instantiation: 0,
                        },
                        link_name: StrId(972),
                    }),
                },
                O,
            );
            b.terminate(e, RTerm::Return(Some(copied)));
            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
        }

        // 8. Negative: `!needs_drop` (`Copy`) cell with opaque `Call(&pair)` before `Copy` -> MUST stay `Copy`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(973),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32, U32],
                    result: COPY_PAIR,
                },
            );
            let e = FuncBuilder::ENTRY;
            let a = b.param(U32, O);
            let b_val = b.param(U32, O);
            let agg = b.op(
                e,
                OpKind::Aggregate {
                    ty: COPY_PAIR,
                    variant: 0,
                    active_field: None,
                    fields: vec![a, b_val],
                },
                COPY_PAIR,
                O,
            );
            let cell = b.cell(COPY_PAIR, true, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            b.effect(e, OpKind::CellStore { cell, v: agg }, O);
            let br = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                IMM_REF_PAIR,
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(974),
                            instantiation: 0,
                        },
                        link_name: StrId(974),
                    },
                    args: vec![br],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let loaded = b.op(e, OpKind::CellLoad(cell), COPY_PAIR, O);
            let copied = b.op(e, OpKind::Copy(loaded), COPY_PAIR, O);
            b.terminate(e, RTerm::Return(Some(copied)));
            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
        }

        // 9. Negative: loop without `CellStore` overwrite before backedge reload -> MUST stay `Copy`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(975),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ISSUE, BOOL],
                    result: UNIT,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_issue = b.param(ISSUE, O);
            let flag = b.param(BOOL, O);
            let cell = b.cell(ISSUE, true, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            b.effect(e, OpKind::CellStore { cell, v: p_issue }, O);
            let hdr = b.block();
            let exit = b.block();
            b.terminate(e, RTerm::Goto(BlockTarget::bare(hdr)));
            let loaded = b.op(hdr, OpKind::CellLoad(cell), ISSUE, O);
            let copied = b.op(hdr, OpKind::Copy(loaded), ISSUE, O);
            b.effect(
                hdr,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(976),
                            instantiation: 0,
                        },
                        link_name: StrId(976),
                    },
                    args: vec![copied],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, hdr)],
                    default: BlockTarget::bare(exit),
                },
            );
            let u = b.op(
                exit,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Unit),
                UNIT,
                O,
            );
            b.terminate(exit, RTerm::Return(Some(u)));
            let mut func = b.finish();
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
        }

        // 10. Negative (Wave 4 regression): unboxed bare-borrowed cell (`!boxed && bare_borrowed`,
        //     i.e. `cell_preserves_identity`) overwritten by `CellStore` in a loop MUST NOT elide
        //     `Copy(CellLoad(cell))` to `Move(CellLoad(cell))` because `CellStore` lowers as
        //     in-place `overwrite_indirect` and would clobber the previously moved JS object.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(977),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![BOOL],
                    result: UNIT,
                },
            );
            let e = FuncBuilder::ENTRY;
            let flag = b.param(BOOL, O);
            let cell = b.cell_preserving_identity(ISSUE, false, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            let hdr = b.block();
            let exit = b.block();
            b.terminate(e, RTerm::Goto(BlockTarget::bare(hdr)));
            let fresh_issue = b.op(
                hdr,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(978),
                            instantiation: 0,
                        },
                        link_name: StrId(978),
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                ISSUE,
                O,
            );
            b.effect(
                hdr,
                OpKind::CellStore {
                    cell,
                    v: fresh_issue,
                },
                O,
            );
            let br = b.op(
                hdr,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_REF_ISSUE,
                O,
            );
            b.effect(
                hdr,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(979),
                            instantiation: 0,
                        },
                        link_name: StrId(979),
                    },
                    args: vec![br],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let loaded = b.op(hdr, OpKind::CellLoad(cell), ISSUE, O);
            let copied = b.op(hdr, OpKind::Copy(loaded), ISSUE, O);
            b.effect(
                hdr,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(980),
                            instantiation: 0,
                        },
                        link_name: StrId(980),
                    },
                    args: vec![copied],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, hdr)],
                    default: BlockTarget::bare(exit),
                },
            );
            let u = b.op(
                exit,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Unit),
                UNIT,
                O,
            );
            b.terminate(exit, RTerm::Return(Some(u)));
            let mut func = b.finish();
            func.verify(&table)
                .expect("pre verify unboxed bare-borrowed loop cell");
            let mut cfg = CfgCache::new();
            assert!(
                !run_elide_same_block(&mut func, &table, &mut cfg, &mut cache),
                "unboxed bare-borrowed cell overwritten in loop must keep Copy"
            );
            assert!(func.blocks[hdr]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(copied)
                    && matches!(op.kind, OpKind::Copy(v) if v == loaded)));
        }

        // 11. Negative (Wave 4 regression): an indirect `OpKind::Const` (`needs_clone = true`,
        //     hoistable to a shared module singleton) stored into a cell MUST NOT be treated as
        //     uniquely owned, so `Copy(CellLoad(cell))` MUST stay `Copy`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(981),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 0,
                        ..AbiSignature::default()
                    },
                    arguments: Vec::new(),
                    result: COPY_PAIR,
                },
            );
            let e = FuncBuilder::ENTRY;
            let const_pair = b.op(
                e,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Aggregate(vec![
                    mires_object::jir::semantic::ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    },
                    mires_object::jir::semantic::ConstTree::Scalar {
                        bits: 2,
                        width: IntWidth::W32,
                    },
                ])),
                COPY_PAIR,
                O,
            );
            let cell = b.cell(COPY_PAIR, true, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            b.effect(
                e,
                OpKind::CellStore {
                    cell,
                    v: const_pair,
                },
                O,
            );
            let loaded = b.op(e, OpKind::CellLoad(cell), COPY_PAIR, O);
            let copied = b.op(e, OpKind::Copy(loaded), COPY_PAIR, O);
            b.terminate(e, RTerm::Return(Some(copied)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify indirect const cell");
            let mut cfg = CfgCache::new();
            assert!(
                !run_elide_same_block(&mut func, &table, &mut cfg, &mut cache),
                "indirect OpKind::Const stored into a cell must not be treated as uniquely owned"
            );
            assert!(func.blocks[e]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(copied)
                    && matches!(op.kind, OpKind::Copy(v) if v == loaded)));
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "positive and fail-closed negative tests for slot-take, field-replace, and niche-None const cell elision"
    )]
    fn elides_slot_take_field_replace_and_null_niche_const_and_fails_closed() {
        use mires_jir_ssa::repr::{FuncBuilder, RCallee};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, CallSemantic, ConstTree, ItemId, Signature,
        };
        use mires_object::jir::types::{DropKind, WireEnumRepr};

        const UNIT: TypeId = TypeId(1);
        const U32: TypeId = TypeId(2);
        const BUF_LINE: TypeId = TypeId(3);
        const OPT_BUF: TypeId = TypeId(4);
        const MUT_REF_OPT_BUF: TypeId = TypeId(5);
        const MUT_REF_BUF: TypeId = TypeId(6);
        const NODE_KIND: TypeId = TypeId(7);
        const NODE: TypeId = TypeId(8);
        const TRANS_WRAP: TypeId = TypeId(9);
        const O: OriginId = OriginId(0);

        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(UNIT),
        });
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4),
            js: JsFacts::plain(U32),
        });
        let mut buf_layout = sized(16);
        buf_layout.drop = DropKind::Own;
        let mut buf_js = JsFacts::plain(BUF_LINE);
        buf_js.is_indirect = true;
        buf_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: BUF_LINE,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(1001),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(1),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: buf_layout,
            js: buf_js,
        });
        let mut opt_layout = sized(16);
        opt_layout.drop = DropKind::Own;
        let mut opt_js = JsFacts::plain(OPT_BUF);
        opt_js.is_indirect = false;
        opt_js.needs_clone = true;
        opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        table.insert(TypeDescriptor {
            id: OPT_BUF,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(1002),
                args: vec![BUF_LINE],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: StrId(2),
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: StrId(3),
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: BUF_LINE,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::default(),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: opt_layout,
            js: opt_js,
        });
        table.set_specialized_enum_repr(
            OPT_BUF,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        for (id, pointee) in [(MUT_REF_OPT_BUF, OPT_BUF), (MUT_REF_BUF, BUF_LINE)] {
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(PointerForm::Slot);
            table.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference {
                    pointee,
                    mutable: true,
                },
                layout: sized(8),
                js,
            });
        }
        let mut nk_layout = sized(16);
        nk_layout.drop = DropKind::Own;
        let mut nk_js = JsFacts::plain(NODE_KIND);
        nk_js.is_indirect = true;
        nk_js.needs_clone = true;
        nk_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        table.insert(TypeDescriptor {
            id: NODE_KIND,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(1003),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: StrId(4),
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: StrId(5),
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: BUF_LINE,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::default(),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: nk_layout,
            js: nk_js,
        });
        let mut node_layout = sized(24);
        node_layout.drop = DropKind::Own;
        let mut node_js = JsFacts::plain(NODE);
        node_js.is_indirect = true;
        node_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: NODE,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(1004),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(6),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: NODE_KIND,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: node_layout,
            js: node_js,
        });
        let mut tw_js = JsFacts::plain(TRANS_WRAP);
        tw_js.is_indirect = true;
        tw_js.needs_clone = true;
        tw_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: NODE_KIND,
        });
        table.insert(TypeDescriptor {
            id: TRANS_WRAP,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(1005),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(7),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: NODE_KIND,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: nk_layout,
            js: tw_js,
        });

        let mut cache = FreshOwnedTypeCache::default();

        // A1. Positive: `Option::take` on `!is_indirect` `NullNiche` slot elides `Copy` -> `Move`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(1010),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![MUT_REF_OPT_BUF],
                    result: OPT_BUF,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(MUT_REF_OPT_BUF, O);
            let old = b.op(e, OpKind::Deref(p), OPT_BUF, O);
            let cp = b.op(e, OpKind::Copy(old), OPT_BUF, O);
            let none = b.op(
                e,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                OPT_BUF,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: p, v: none }, O);
            b.terminate(e, RTerm::Return(Some(cp)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify A1");
            let mut cfg = CfgCache::new();
            assert!(run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            func.verify(&table).expect("post verify A1");
            assert!(func.blocks[e]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(cp) && matches!(op.kind, OpKind::Move(v) if v == old)));
        }

        // A2. Negative: `is_indirect = true` pointee MUST stay `Copy` (may lower to `overwrite_indirect`).
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(1011),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![MUT_REF_BUF, BUF_LINE],
                    result: BUF_LINE,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(MUT_REF_BUF, O);
            let repl = b.param(BUF_LINE, O);
            let old = b.op(e, OpKind::Deref(p), BUF_LINE, O);
            let cp = b.op(e, OpKind::Copy(old), BUF_LINE, O);
            b.effect(e, OpKind::StoreThrough { ptr: p, v: repl }, O);
            b.terminate(e, RTerm::Return(Some(cp)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify A2");
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
        }

        // A3. Negative: intervening `Call` between `Copy` and `StoreThrough` MUST fail closed.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(1012),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![MUT_REF_OPT_BUF],
                    result: OPT_BUF,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(MUT_REF_OPT_BUF, O);
            let old = b.op(e, OpKind::Deref(p), OPT_BUF, O);
            let cp = b.op(e, OpKind::Copy(old), OPT_BUF, O);
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(1099),
                            instantiation: 0,
                        },
                        link_name: StrId(99),
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let none = b.op(
                e,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                OPT_BUF,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: p, v: none }, O);
            b.terminate(e, RTerm::Return(Some(cp)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify A3");
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
        }

        // B1. Positive: `Field` + `Copy` + `SetField` on non-transparent `needs_drop` enum field.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(1013),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![NODE],
                    result: NODE_KIND,
                },
            );
            let e = FuncBuilder::ENTRY;
            let node = b.param(NODE, O);
            let old = b.op(
                e,
                OpKind::Field {
                    base: node,
                    variant: None,
                    field: 0,
                },
                NODE_KIND,
                O,
            );
            let cp = b.op(e, OpKind::Copy(old), NODE_KIND, O);
            let empty = b.op(
                e,
                OpKind::Aggregate {
                    ty: NODE_KIND,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                NODE_KIND,
                O,
            );
            b.effect(
                e,
                OpKind::SetField {
                    base: node,
                    variant: None,
                    field: 0,
                    v: empty,
                },
                O,
            );
            b.terminate(e, RTerm::Return(Some(cp)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify B1");
            let mut cfg = CfgCache::new();
            assert!(run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            func.verify(&table).expect("post verify B1");
            assert!(func.blocks[e]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(cp) && matches!(op.kind, OpKind::Move(v) if v == old)));
        }

        // B2. Negative: `FieldKey::Transparent` field replacement MUST fail closed.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(1014),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![TRANS_WRAP],
                    result: NODE_KIND,
                },
            );
            let e = FuncBuilder::ENTRY;
            let wrap = b.param(TRANS_WRAP, O);
            let old = b.op(
                e,
                OpKind::Field {
                    base: wrap,
                    variant: None,
                    field: 0,
                },
                NODE_KIND,
                O,
            );
            let cp = b.op(e, OpKind::Copy(old), NODE_KIND, O);
            let empty = b.op(
                e,
                OpKind::Aggregate {
                    ty: NODE_KIND,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                NODE_KIND,
                O,
            );
            b.effect(
                e,
                OpKind::SetField {
                    base: wrap,
                    variant: None,
                    field: 0,
                    v: empty,
                },
                O,
            );
            b.terminate(e, RTerm::Return(Some(cp)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify B2");
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
        }

        // C1. Positive: `NullNiche` `Const(None)` stored into a boxed cell is uniquely owned.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(1015),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 0,
                        ..AbiSignature::default()
                    },
                    arguments: Vec::new(),
                    result: OPT_BUF,
                },
            );
            let e = FuncBuilder::ENTRY;
            let none = b.op(
                e,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                OPT_BUF,
                O,
            );
            let cell = b.cell(OPT_BUF, true, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            b.effect(e, OpKind::CellStore { cell, v: none }, O);
            let loaded = b.op(e, OpKind::CellLoad(cell), OPT_BUF, O);
            let cp = b.op(e, OpKind::Copy(loaded), OPT_BUF, O);
            b.terminate(e, RTerm::Return(Some(cp)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify C1");
            let mut cfg = CfgCache::new();
            assert!(run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            func.verify(&table).expect("post verify C1");
            assert!(func.blocks[e].plain_ops.iter().any(
                |op| op.result == Some(cp) && matches!(op.kind, OpKind::Move(v) if v == loaded)
            ));
        }

        // C2. Negative: `WireEnumRepr::Tag` `Const(Variant(0))` stored into a boxed cell MUST NOT elide.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(1016),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 0,
                        ..AbiSignature::default()
                    },
                    arguments: Vec::new(),
                    result: NODE_KIND,
                },
            );
            let e = FuncBuilder::ENTRY;
            let tag0 = b.op(
                e,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                NODE_KIND,
                O,
            );
            let cell = b.cell(NODE_KIND, true, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            b.effect(e, OpKind::CellStore { cell, v: tag0 }, O);
            let loaded = b.op(e, OpKind::CellLoad(cell), NODE_KIND, O);
            let cp = b.op(e, OpKind::Copy(loaded), NODE_KIND, O);
            b.terminate(e, RTerm::Return(Some(cp)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify C2");
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "positive and fail-closed negative tests for local Vec::insert pointer intrinsics and merge-param no-op drop elision"
    )]
    fn elides_local_vec_insert_intrinsics_and_merge_param_with_noop_drop_and_fails_closed() {
        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RCallee, SwitchCase};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, CallSemantic, ConstTree, ItemId, Signature,
        };
        use mires_object::jir::types::{DropKind, HeapAllocator, StructCandidate, WireEnumRepr};

        const UNIT: TypeId = TypeId(1);
        const USIZE: TypeId = TypeId(2);
        const BOOL: TypeId = TypeId(3);
        const SEG: TypeId = TypeId(4);
        const VEC_SEG: TypeId = TypeId(5);
        const ISSUE: TypeId = TypeId(6);
        const MUT_REF_VEC: TypeId = TypeId(7);
        const RAW_SEG: TypeId = TypeId(8);
        const OPT_ISSUE: TypeId = TypeId(9);
        const O: OriginId = OriginId(0);

        let mut interns = Interns::new();
        let copy_str = interns.intern_str("copy");
        let write_str = interns.intern_str("write_via_move");

        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(UNIT),
        });
        table.insert(TypeDescriptor {
            id: USIZE,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4),
            js: JsFacts::plain(USIZE),
        });
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: sized(1),
            js: JsFacts::plain(BOOL),
        });
        let mut seg_layout = sized(8);
        seg_layout.drop = DropKind::Own;
        let mut seg_js = JsFacts::plain(SEG);
        seg_js.is_indirect = true;
        seg_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: SEG,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(1101),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(1),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: USIZE,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: seg_layout,
            js: seg_js,
        });
        let mut vec_layout = sized(24);
        vec_layout.drop = DropKind::Own;
        let mut vec_js = JsFacts::plain(VEC_SEG);
        vec_js.is_indirect = true;
        vec_js.needs_clone = true;
        let vec_meta = StructMeta {
            candidate: StructCandidate::Vec(HeapAllocator::Global),
            ..StructMeta::default()
        };
        table.insert(TypeDescriptor {
            id: VEC_SEG,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(1102),
                args: vec![SEG],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(2),
                    fields: IndexVec::new(),
                    meta: vec_meta,
                },
            },
            layout: vec_layout,
            js: vec_js,
        });
        let mut issue_layout = sized(24);
        issue_layout.drop = DropKind::Own;
        let mut issue_js = JsFacts::plain(ISSUE);
        issue_js.is_indirect = true;
        issue_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: ISSUE,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(1103),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(3),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: VEC_SEG,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: issue_layout,
            js: issue_js,
        });
        table.insert(TypeDescriptor {
            id: MUT_REF_VEC,
            name: None,
            kind: TypeKind::Reference {
                pointee: VEC_SEG,
                mutable: true,
            },
            layout: sized(8),
            js: JsFacts::plain(MUT_REF_VEC),
        });
        table.insert(TypeDescriptor {
            id: RAW_SEG,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: SEG,
                mutable: true,
            },
            layout: sized(8),
            js: JsFacts::plain(RAW_SEG),
        });
        let mut opt_layout = sized(24);
        opt_layout.drop = DropKind::Own;
        let mut opt_js = JsFacts::plain(OPT_ISSUE);
        opt_js.is_indirect = false;
        opt_js.needs_clone = true;
        opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        table.insert(TypeDescriptor {
            id: OPT_ISSUE,
            name: None,
            kind: TypeKind::Adt {
                def: def_id(1104),
                args: vec![ISSUE],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: StrId(4),
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: StrId(5),
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: ISSUE,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::default(),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: opt_layout,
            js: opt_js,
        });
        table.set_specialized_enum_repr(
            OPT_ISSUE,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );

        let mut cache = FreshOwnedTypeCache::default();

        // D1. Positive: inlined `Vec::insert(0, seg)` (`NativeVecGrowOne`, `NativeVecAsMutPtr`,
        //     `Offset`, local `Intrinsic("copy")`, `Intrinsic("write_via_move")`) on owned `issue`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(1110),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ISSUE, SEG],
                    result: ISSUE,
                },
            );
            let e = FuncBuilder::ENTRY;
            let issue = b.param(ISSUE, O);
            let seg = b.param(SEG, O);
            let br = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(issue),
                    path: vec![Proj::Field {
                        field: 0,
                        ty: VEC_SEG,
                    }],
                    mutable: true,
                },
                MUT_REF_VEC,
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(1190),
                            instantiation: 0,
                        },
                        link_name: StrId(10),
                    },
                    args: vec![br],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecGrowOne),
                },
                O,
            );
            let ptr = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(1191),
                            instantiation: 0,
                        },
                        link_name: StrId(11),
                    },
                    args: vec![br],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
                },
                RAW_SEG,
                O,
            );
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                USIZE,
                O,
            );
            let dst = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: ptr,
                    r: c1,
                    ty: RAW_SEG,
                },
                RAW_SEG,
                O,
            );
            b.effect(
                e,
                OpKind::Intrinsic {
                    name: copy_str,
                    types: vec![SEG],
                    args: vec![ptr, dst, c1],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                O,
            );
            b.effect(
                e,
                OpKind::Intrinsic {
                    name: write_str,
                    types: vec![SEG],
                    args: vec![ptr, seg],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                O,
            );
            let out = b.op(e, OpKind::Copy(issue), ISSUE, O);
            b.terminate(e, RTerm::Return(Some(out)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify D1");
            let mut cfg = CfgCache::new();
            assert!(run_elide_same_block_with_interns(
                &mut func,
                &table,
                Some(&interns),
                &mut cfg,
                &mut cache,
            ));
            func.verify(&table).expect("post verify D1");
            assert!(func.blocks[e].plain_ops.iter().any(
                |op| op.result == Some(out) && matches!(op.kind, OpKind::Move(v) if v == issue)
            ));
        }

        // D2. Negative: `Intrinsic("copy")` copying `needs_clone` elements to an EXTERNAL pointer
        //     escapes references from `issue` and MUST fail closed.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(1111),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ISSUE, RAW_SEG],
                    result: ISSUE,
                },
            );
            let e = FuncBuilder::ENTRY;
            let issue = b.param(ISSUE, O);
            let ext_dst = b.param(RAW_SEG, O);
            let br = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(issue),
                    path: vec![Proj::Field {
                        field: 0,
                        ty: VEC_SEG,
                    }],
                    mutable: true,
                },
                MUT_REF_VEC,
                O,
            );
            let ptr = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_id(1191),
                            instantiation: 0,
                        },
                        link_name: StrId(11),
                    },
                    args: vec![br],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
                },
                RAW_SEG,
                O,
            );
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                USIZE,
                O,
            );
            b.effect(
                e,
                OpKind::Intrinsic {
                    name: copy_str,
                    types: vec![SEG],
                    args: vec![ptr, ext_dst, c1],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                O,
            );
            let out = b.op(e, OpKind::Copy(issue), ISSUE, O);
            b.terminate(e, RTerm::Return(Some(out)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify D2");
            let mut cfg = CfgCache::new();
            assert!(!run_elide_same_block_with_interns(
                &mut func,
                &table,
                Some(&interns),
                &mut cfg,
                &mut cache,
            ));
        }

        // E1. Positive: non-loop merge param combining `NullNiche` `Const(None)` and fresh
        //     `Some(issue)` with a dead `DropGlue::None` elides `Copy(param)` -> `Move(param)`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(1112),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![BOOL, ISSUE],
                    result: OPT_ISSUE,
                },
            );
            let e = FuncBuilder::ENTRY;
            let cond = b.param(BOOL, O);
            let issue = b.param(ISSUE, O);
            let b_none = b.block();
            let b_some = b.block();
            let b_join = b.block();
            let merged = b.block_param(b_join, OPT_ISSUE, O);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, b_some)],
                    default: BlockTarget::bare(b_none),
                },
            );
            let none = b.op(
                b_none,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                OPT_ISSUE,
                O,
            );
            b.terminate(b_none, RTerm::Goto(BlockTarget::new(b_join, vec![none])));
            let some = b.op(
                b_some,
                OpKind::Aggregate {
                    ty: OPT_ISSUE,
                    variant: 1,
                    active_field: None,
                    fields: vec![issue],
                },
                OPT_ISSUE,
                O,
            );
            b.effect(
                b_some,
                OpKind::Drop {
                    root: Root::Value(issue),
                    path: Vec::new(),
                    glue: DropGlue::None,
                },
                O,
            );
            b.terminate(b_some, RTerm::Goto(BlockTarget::new(b_join, vec![some])));
            let out = b.op(b_join, OpKind::Copy(merged), OPT_ISSUE, O);
            b.terminate(b_join, RTerm::Return(Some(out)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify E1");
            let mut cfg = CfgCache::new();
            assert!(run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            func.verify(&table).expect("post verify E1");
            assert!(func.blocks[b_join]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(out)
                    && matches!(op.kind, OpKind::Move(v) if v == merged)));
        }

        // E2. Positive: indirect merge param with trailing `DropGlue::None` strips the dead
        //     no-op drop when converting `Copy(merged)` -> `Move(merged)` so `verify` stays clean.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_id(1113),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![BOOL, ISSUE, ISSUE],
                    result: ISSUE,
                },
            );
            let e = FuncBuilder::ENTRY;
            let cond = b.param(BOOL, O);
            let i0 = b.param(ISSUE, O);
            let i1 = b.param(ISSUE, O);
            let b_join = b.block();
            let merged = b.block_param(b_join, ISSUE, O);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::new(1, BlockTarget::new(b_join, vec![i1]))],
                    default: BlockTarget::new(b_join, vec![i0]),
                },
            );
            let out = b.op(b_join, OpKind::Copy(merged), ISSUE, O);
            b.effect(
                b_join,
                OpKind::Drop {
                    root: Root::Value(merged),
                    path: Vec::new(),
                    glue: DropGlue::None,
                },
                O,
            );
            b.terminate(b_join, RTerm::Return(Some(out)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify E2");
            let mut cfg = CfgCache::new();
            assert!(run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            func.verify(&table).expect("post verify E2");
            assert!(func.blocks[b_join]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(out)
                    && matches!(op.kind, OpKind::Move(v) if v == merged)));
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests Wave 6 Option::take raw-view/transmute, Form C CellLoad->CellStore, and fail-closed indirect/borrowed controls"
    )]
    fn wave6_option_take_raw_view_transmute_and_cell_replace_copy_elision() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
        use mires_object::jir::types::{DropKind, WireEnumRepr};
        const O: OriginId = OriginId(0);
        let mut table = TypeTable::new();
        const UNIT: TypeId = TypeId(1);
        const U32: TypeId = TypeId(2);
        const BUF_LINE: TypeId = TypeId(3);
        const OPT_BUF: TypeId = TypeId(4);
        const MUT_REF_OPT: TypeId = TypeId(5);
        const CONST_PTR_OPT: TypeId = TypeId(6);
        const MUT_PTR_OPT: TypeId = TypeId(7);
        const MUT_REF_BUF_THIN: TypeId = TypeId(8);
        const CONST_PTR_BUF_SLOT: TypeId = TypeId(9);
        const MUT_PTR_BUF_SLOT: TypeId = TypeId(10);
        const OPT_COPY_NON_DROP: TypeId = TypeId(11);
        const REF_OPT_COPY_NON_DROP: TypeId = TypeId(12);

        let a4 = NonZeroU64::new(4).unwrap();
        let a8 = NonZeroU64::new(8).unwrap();
        let def = |h| DefinitionId {
            crate_id: 9,
            local_hash: h,
        };
        let item = |h| ItemId {
            definition: def(h),
            instantiation: 0,
        };

        table.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(UNIT),
        });
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, a4),
            js: JsFacts::plain(U32),
        });
        // Indirect drop-carrying struct (`BufferLine` shape): `is_indirect = true, needs_clone = true`.
        let mut buf_layout = LayoutFacts::sized(8, a8);
        buf_layout.drop = DropKind::Own;
        table.insert(TypeDescriptor {
            id: BUF_LINE,
            name: Some(StrId(1)),
            kind: TypeKind::Adt {
                def: def(1),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(1),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: buf_layout,
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(BUF_LINE)
            },
        });
        // `Option<BufferLine>` (`NullNiche`, `!is_indirect`, `needs_clone = true`, `needs_drop = true`).
        let mk_opt_desc = |id: TypeId, h: u64, needs_drop: bool| {
            let mut l = LayoutFacts::sized(8, a8);
            if needs_drop {
                l.drop = DropKind::Own;
            }
            TypeDescriptor {
                id,
                name: Some(StrId(2)),
                kind: TypeKind::Adt {
                    def: def(h),
                    args: vec![BUF_LINE],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: StrId(3),
                                logical_discr: 0,
                                fields: IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: StrId(4),
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: BUF_LINE,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: l,
                js: JsFacts {
                    is_indirect: false,
                    needs_clone: true,
                    shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                    ..JsFacts::plain(id)
                },
            }
        };
        table.insert(mk_opt_desc(OPT_BUF, 2, true));
        table.set_specialized_enum_repr(
            OPT_BUF,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        table.insert(mk_opt_desc(OPT_COPY_NON_DROP, 3, false));
        table.set_specialized_enum_repr(
            OPT_COPY_NON_DROP,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        for (id, kind, form) in [
            (
                MUT_REF_OPT,
                TypeKind::Reference {
                    pointee: OPT_BUF,
                    mutable: true,
                },
                PointerForm::Slot,
            ),
            (
                CONST_PTR_OPT,
                TypeKind::RawPointer {
                    pointee: OPT_BUF,
                    mutable: false,
                },
                PointerForm::Slot,
            ),
            (
                MUT_PTR_OPT,
                TypeKind::RawPointer {
                    pointee: OPT_BUF,
                    mutable: true,
                },
                PointerForm::Slot,
            ),
            (
                MUT_REF_BUF_THIN,
                TypeKind::Reference {
                    pointee: BUF_LINE,
                    mutable: true,
                },
                PointerForm::Thin,
            ),
            (
                CONST_PTR_BUF_SLOT,
                TypeKind::RawPointer {
                    pointee: BUF_LINE,
                    mutable: false,
                },
                PointerForm::Slot,
            ),
            (
                MUT_PTR_BUF_SLOT,
                TypeKind::RawPointer {
                    pointee: BUF_LINE,
                    mutable: true,
                },
                PointerForm::Slot,
            ),
            (
                REF_OPT_COPY_NON_DROP,
                TypeKind::Reference {
                    pointee: OPT_COPY_NON_DROP,
                    mutable: false,
                },
                PointerForm::Slot,
            ),
        ] {
            table.insert(TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(8, a8),
                js: JsFacts {
                    shape: JsShape::Pointer(form),
                    ..JsFacts::plain(id)
                },
            });
        }

        let mut cache = FreshOwnedTypeCache::default();

        // 1. Positive (`xterm` `Option::take` / `mem::replace` shape):
        //    `*const` `RawView(dest, [Deref])` + `Transmute` -> `Deref` -> `Copy` -> `Drop(None)`
        //    -> `*mut` `RawView(dest, [Deref])` -> `StoreThrough(None)` converts `Copy` -> `Move`!
        {
            let mut b = FuncBuilder::new(
                item(1200),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![MUT_REF_OPT],
                    result: OPT_BUF,
                },
            );
            let e = FuncBuilder::ENTRY;
            let dest = b.param(MUT_REF_OPT, O);
            let p1 = b.op(
                e,
                OpKind::RawView {
                    root: Root::Value(dest),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                CONST_PTR_OPT,
                O,
            );
            let p1_t = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: p1,
                    from: CONST_PTR_OPT,
                    to: CONST_PTR_OPT,
                },
                CONST_PTR_OPT,
                O,
            );
            let old = b.op(e, OpKind::Deref(p1_t), OPT_BUF, O);
            let cp = b.op(e, OpKind::Copy(old), OPT_BUF, O);
            b.effect(
                e,
                OpKind::Drop {
                    root: Root::Value(dest),
                    path: vec![Proj::Deref],
                    glue: DropGlue::None,
                },
                O,
            );
            let p2 = b.op(
                e,
                OpKind::RawView {
                    root: Root::Value(dest),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                MUT_PTR_OPT,
                O,
            );
            let none = b.op(
                e,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                OPT_BUF,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: p2, v: none }, O);
            b.terminate(e, RTerm::Return(Some(cp)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify option take");
            let mut cfg = CfgCache::new();
            assert!(run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            func.verify(&table).expect("post verify option take");
            assert!(
                func.blocks[e]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(cp)
                        && matches!(op.kind, OpKind::Move(v) if v == old)),
                "Option::take Copy(Deref(*const)) before StoreThrough(*mut, None) must become Move"
            );
        }

        // 2. Positive (Form C): `CellLoad(c) -> Copy(old) -> CellStore(c, None)` on `!is_indirect`
        //    cell converts `Copy` -> `Move`!
        {
            let mut b = FuncBuilder::new(
                item(1201),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![OPT_BUF],
                    result: OPT_BUF,
                },
            );
            let e = FuncBuilder::ENTRY;
            let init = b.param(OPT_BUF, O);
            let c = b.cell(OPT_BUF, false, O);
            b.effect(e, OpKind::CellAlloc(c), O);
            b.effect(e, OpKind::CellStore { cell: c, v: init }, O);
            let old = b.op(e, OpKind::CellLoad(c), OPT_BUF, O);
            let cp = b.op(e, OpKind::Copy(old), OPT_BUF, O);
            let none = b.op(
                e,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                OPT_BUF,
                O,
            );
            b.effect(e, OpKind::CellStore { cell: c, v: none }, O);
            b.terminate(e, RTerm::Return(Some(cp)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify cell replace");
            let mut cfg = CfgCache::new();
            assert!(run_elide_same_block(
                &mut func, &table, &mut cfg, &mut cache
            ));
            func.verify(&table).expect("post verify cell replace");
            assert!(
                func.blocks[e]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(cp)
                        && matches!(op.kind, OpKind::Move(v) if v == old)),
                "Form C CellLoad -> Copy -> CellStore on !is_indirect cell must become Move"
            );
        }

        // 3. Negative (fail-closed, `xterm` `Group::copy` shape): `is_indirect(BUF_LINE) == true`
        //    behind `PointerForm::Slot` or `PointerForm::Thin` MUST stay `Copy` because
        //    `StoreThrough` overwrites the JS object in place!
        {
            let mut b = FuncBuilder::new(
                item(1202),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![CONST_PTR_BUF_SLOT, BUF_LINE],
                    result: BUF_LINE,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_const = b.param(CONST_PTR_BUF_SLOT, O);
            let repl = b.param(BUF_LINE, O);
            let old = b.op(e, OpKind::Deref(p_const), BUF_LINE, O);
            let cp = b.op(e, OpKind::Copy(old), BUF_LINE, O);
            let p_mut = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: p_const,
                    from: CONST_PTR_BUF_SLOT,
                    to: MUT_PTR_BUF_SLOT,
                },
                MUT_PTR_BUF_SLOT,
                O,
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: p_mut,
                    v: repl,
                },
                O,
            );
            b.terminate(e, RTerm::Return(Some(cp)));
            let mut func = b.finish();
            func.verify(&table)
                .expect("pre verify indirect fail closed");
            let mut cfg = CfgCache::new();
            let _ = run_elide_same_block(&mut func, &table, &mut cfg, &mut cache);
            assert!(
                func.blocks[e]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(cp)
                        && matches!(op.kind, OpKind::Copy(v) if v == old)),
                "SOUNDNESS: indirect BufferLine StoreThrough mutates in place and MUST keep Copy"
            );
            let _ = MUT_REF_BUF_THIN;
        }

        // 4. Negative (fail-closed): `!needs_drop` cell that IS borrowed (`BorrowView(Cell)`)
        //    MUST NOT elide `CellLoad -> Copy -> CellStore` (caller may hold alias to old value)!
        {
            let mut b = FuncBuilder::new(
                item(1203),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![OPT_COPY_NON_DROP],
                    result: OPT_COPY_NON_DROP,
                },
            );
            let e = FuncBuilder::ENTRY;
            let init = b.param(OPT_COPY_NON_DROP, O);
            let c = b.cell(OPT_COPY_NON_DROP, false, O);
            b.effect(e, OpKind::CellAlloc(c), O);
            b.effect(e, OpKind::CellStore { cell: c, v: init }, O);
            let bv = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_OPT_COPY_NON_DROP,
                O,
            );
            let old = b.op(e, OpKind::CellLoad(c), OPT_COPY_NON_DROP, O);
            let cp = b.op(e, OpKind::Copy(old), OPT_COPY_NON_DROP, O);
            let none = b.op(
                e,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                OPT_COPY_NON_DROP,
                O,
            );
            b.effect(e, OpKind::CellStore { cell: c, v: none }, O);
            let _alias_use = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(1204),
                        link_name: StrId(99),
                    },
                    args: vec![bv],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                UNIT,
                O,
            );
            b.terminate(e, RTerm::Return(Some(cp)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify borrowed cell neg");
            let mut cfg = CfgCache::new();
            let _ = run_elide_same_block(&mut func, &table, &mut cfg, &mut cache);
            assert!(
                func.blocks[e]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(cp)
                        && matches!(op.kind, OpKind::Copy(v) if v == old)),
                "SOUNDNESS: borrowed !needs_drop cell MUST fail closed and keep Copy"
            );
        }

        // 5. Negative (fail-closed): intervening `Call` between `Copy(old)` and `StoreThrough`
        //    MUST fail closed and keep `Copy`!
        {
            let mut b = FuncBuilder::new(
                item(1205),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![MUT_REF_OPT],
                    result: OPT_BUF,
                },
            );
            let e = FuncBuilder::ENTRY;
            let dest = b.param(MUT_REF_OPT, O);
            let p1 = b.op(
                e,
                OpKind::RawView {
                    root: Root::Value(dest),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                CONST_PTR_OPT,
                O,
            );
            let old = b.op(e, OpKind::Deref(p1), OPT_BUF, O);
            let cp = b.op(e, OpKind::Copy(old), OPT_BUF, O);
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(1206),
                        link_name: StrId(100),
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let p2 = b.op(
                e,
                OpKind::RawView {
                    root: Root::Value(dest),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                MUT_PTR_OPT,
                O,
            );
            let none = b.op(
                e,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                OPT_BUF,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: p2, v: none }, O);
            b.terminate(e, RTerm::Return(Some(cp)));
            let mut func = b.finish();
            func.verify(&table)
                .expect("pre verify intervening call neg");
            let mut cfg = CfgCache::new();
            let _ = run_elide_same_block(&mut func, &table, &mut cfg, &mut cache);
            assert!(
                func.blocks[e]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(cp)
                        && matches!(op.kind, OpKind::Copy(v) if v == old)),
                "SOUNDNESS: intervening Call before StoreThrough MUST fail closed and keep Copy"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end SSA fixture exercising Freeze erased newtype fresh-owned classification and needs_drop pre-move call elision"
    )]
    fn elides_needs_drop_ast_copy_with_erased_freeze_newtype_and_pre_move_method_call() {
        use crate::jir::origin::{CallerLocation, OriginId};
        use crate::jir::repr::FuncBuilder;
        use crate::jir::semantic::{AbiSignature, ItemId, Signature};
        use mires_object::jir::types::{DropKind, HeapAllocator, StructCandidate, WireEnumRepr};

        const UNIT: TypeId = TypeId(1);
        const U32: TypeId = TypeId(2);
        const STR_TY: TypeId = TypeId(3);
        const REF_STR: TypeId = TypeId(4);
        const VEC_U32: TypeId = TypeId(5);
        const BLOCK_WRAP: TypeId = TypeId(6);
        const UNSAFE_CELL_WRAP: TypeId = TypeId(7);
        const AST_ENUM: TypeId = TypeId(8);
        const BAD_ENUM: TypeId = TypeId(9);
        const REF_AST: TypeId = TypeId(10);
        const PARSER_TY: TypeId = TypeId(11);
        const MUT_PARSER: TypeId = TypeId(12);
        const COPY_STRUCT: TypeId = TypeId(13);
        const REF_COPY: TypeId = TypeId(14);

        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(UNIT),
        });
        let mut u32_js = JsFacts::plain(U32);
        u32_js.is_freeze = true;
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: u32_js,
        });
        table.insert(TypeDescriptor {
            id: STR_TY,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::MIN),
            js: JsFacts::plain(STR_TY),
        });
        let mut ref_str_js = JsFacts::plain(REF_STR);
        ref_str_js.shape = JsShape::Pointer(PointerForm::Str);
        ref_str_js.is_freeze = true;
        table.insert(TypeDescriptor {
            id: REF_STR,
            name: None,
            kind: TypeKind::Reference {
                pointee: STR_TY,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align4),
            js: ref_str_js,
        });
        let mut vec_js = JsFacts::plain(VEC_U32);
        vec_js.is_indirect = true;
        vec_js.needs_clone = true;
        vec_js.is_freeze = true;
        table.insert(TypeDescriptor {
            id: VEC_U32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 201,
                },
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(1),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, align4).with_drop(DropKind::Own),
            js: vec_js,
        });

        // Link-time erased 1-field Freeze struct `struct Block(Vec<u32>)` (`transparent = Some`,
        // `needs_clone = true`, `is_freeze = true`).
        let mut block_js = JsFacts::plain(BLOCK_WRAP);
        block_js.peeled = VEC_U32;
        block_js.is_indirect = true;
        block_js.needs_clone = true;
        block_js.is_freeze = true;
        block_js.transparent = Some(mires_object::jir::types::TransparentField {
            field: FieldIdx(0),
            ty: VEC_U32,
        });
        table.insert(TypeDescriptor {
            id: BLOCK_WRAP,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 202,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(2),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: VEC_U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, align4).with_drop(DropKind::Structural),
            js: block_js,
        });

        // Non-Freeze transparent wrapper `UnsafeCell<Vec<u32>>` (`is_freeze = false`).
        let mut uc_js = JsFacts::plain(UNSAFE_CELL_WRAP);
        uc_js.peeled = VEC_U32;
        uc_js.is_indirect = true;
        uc_js.needs_clone = true;
        uc_js.is_freeze = false;
        uc_js.transparent = Some(mires_object::jir::types::TransparentField {
            field: FieldIdx(0),
            ty: VEC_U32,
        });
        table.insert(TypeDescriptor {
            id: UNSAFE_CELL_WRAP,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 203,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(3),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: VEC_U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, align4).with_drop(DropKind::Structural),
            js: uc_js,
        });

        let mk_enum = |id: TypeId, hash: u64, payload_ty: TypeId, is_freeze: bool| {
            let mut js = JsFacts::plain(id);
            js.is_indirect = true;
            js.needs_clone = true;
            js.is_freeze = is_freeze;
            js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: StrId(10),
                                fields: IndexVec::new(),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: StrId(11),
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(StrId(12)),
                                    ty: payload_ty,
                                    offset: 4,
                                }]),
                                logical_discr: 1,
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(16, align4).with_drop(DropKind::Structural),
                js,
            }
        };
        table.insert(mk_enum(AST_ENUM, 204, BLOCK_WRAP, true));
        table.insert(mk_enum(BAD_ENUM, 205, UNSAFE_CELL_WRAP, false));

        let mut ref_ast_js = JsFacts::plain(REF_AST);
        ref_ast_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: REF_AST,
            name: None,
            kind: TypeKind::Reference {
                pointee: AST_ENUM,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_ast_js,
        });

        // `Parser<'a>` holding `&'a str` (contains a Rust reference!).
        let mut parser_js = JsFacts::plain(PARSER_TY);
        parser_js.is_indirect = true;
        parser_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: PARSER_TY,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 206,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(13),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(StrId(14)),
                        ty: REF_STR,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: parser_js,
        });
        let mut mut_parser_js = JsFacts::plain(MUT_PARSER);
        mut_parser_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: MUT_PARSER,
            name: None,
            kind: TypeKind::Reference {
                pointee: PARSER_TY,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: mut_parser_js,
        });

        // `!needs_drop` (`Copy`) struct for fail-closed negative control.
        let mut copy_js = JsFacts::plain(COPY_STRUCT);
        copy_js.is_indirect = true;
        copy_js.needs_clone = true;
        copy_js.is_freeze = true;
        table.insert(TypeDescriptor {
            id: COPY_STRUCT,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 207,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(15),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(StrId(16)),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: copy_js,
        });
        let mut ref_copy_js = JsFacts::plain(REF_COPY);
        ref_copy_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: REF_COPY,
            name: None,
            kind: TypeKind::Reference {
                pointee: COPY_STRUCT,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_copy_js,
        });

        // 1. FreshOwnedTypeCache accepts `AST_ENUM` (with erased Freeze `Block(Vec<u32>)`)
        //    and fails closed on `BAD_ENUM` (with non-Freeze `UnsafeCell<Vec<u32>>`).
        let mut cache = FreshOwnedTypeCache::default();
        assert!(
            cache.is_fresh_owned_or_container_ty(&table, AST_ENUM),
            "Freeze erased transparent newtype inside AST enum must be fresh-owned"
        );
        assert!(
            !cache.is_fresh_owned_or_container_ty(&table, BAD_ENUM),
            "SOUNDNESS: non-Freeze UnsafeCell transparent wrapper must fail closed"
        );

        let item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: 0,
        };
        const O: OriginId = OriginId(0);

        // 2. Positive: `node = parse(&mut parser); check_lval(&mut parser, &node); return Copy(node)`
        //    (`node` is `needs_drop`, `check_lval` returns `u32` — no ref): `Copy(node)` -> `Move(node)`!
        {
            let mut b = FuncBuilder::new(
                item(2001),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![MUT_PARSER],
                    result: AST_ENUM,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(MUT_PARSER, O);
            let node = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(2002),
                        link_name: StrId(20),
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                AST_ENUM,
                O,
            );
            let r_node = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(node),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_AST,
                O,
            );
            let _ = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(2003),
                        link_name: StrId(21),
                    },
                    args: vec![p, r_node],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            let cp = b.op(e, OpKind::Copy(node), AST_ENUM, O);
            b.terminate(e, RTerm::Return(Some(cp)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify ast pos");
            let mut cfg = CfgCache::new();
            let changed = run_elide_same_block(&mut func, &table, &mut cfg, &mut cache);
            func.verify(&table).expect("post verify ast pos");
            assert!(changed, "expected dead-source Copy(node) -> Move(node)");
            assert!(
                func.blocks[e]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(cp)
                        && matches!(op.kind, OpKind::Move(v) if v == node)),
                "expected Copy(node) rewritten to Move(node) after non-escaping check_lval(&node)"
            );
        }

        // 3. Negative (fail-closed): `!needs_drop` (`Copy`) value with opaque `Call(&mut parser, &val)`
        //    before `Copy(val)` MUST fail closed and keep `Copy`.
        {
            let mut b = FuncBuilder::new(
                item(2004),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![MUT_PARSER],
                    result: COPY_STRUCT,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(MUT_PARSER, O);
            let val = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(2005),
                        link_name: StrId(22),
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                COPY_STRUCT,
                O,
            );
            let r_val = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(val),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_COPY,
                O,
            );
            let _ = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(2006),
                        link_name: StrId(23),
                    },
                    args: vec![p, r_val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            let cp = b.op(e, OpKind::Copy(val), COPY_STRUCT, O);
            b.terminate(e, RTerm::Return(Some(cp)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify copy neg");
            let mut cfg = CfgCache::new();
            let changed = run_elide_same_block(&mut func, &table, &mut cfg, &mut cache);
            assert!(
                !changed,
                "SOUNDNESS: !needs_drop value passed by ref to Call MUST fail closed without mutating IR"
            );
            func.verify(&table).expect("post verify copy neg");
            assert!(
                func.blocks[e]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(cp)
                        && matches!(op.kind, OpKind::Copy(v) if v == val)),
                "SOUNDNESS: !needs_drop value passed by ref to Call MUST fail closed and keep Copy"
            );
        }
    }

    #[test]
    fn byte_layout_union_does_not_elide_same_block_take_copy() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
        const UNION_TY: TypeId = TypeId(9901);
        const PTR_UNION: TypeId = TypeId(9902);
        const U32_TY: TypeId = TypeId(9903);
        const O: OriginId = OriginId(0);
        let nz4 = NonZeroU64::new(4).unwrap();
        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: U32_TY,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(U32_TY),
        });
        table.insert(TypeDescriptor {
            id: UNION_TY,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 9901,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: StrId(1),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(2)),
                            ty: U32_TY,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(3)),
                            ty: U32_TY,
                            offset: 0,
                        },
                    ]),
                    opaque: false,
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: UNION_TY,
                byte_element: false,
                shape: JsShape::Plain,
                is_freeze: true,
            },
        });
        table.insert(TypeDescriptor {
            id: PTR_UNION,
            name: None,
            kind: TypeKind::Reference {
                mutable: true,
                pointee: UNION_TY,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(PTR_UNION),
        });

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 9910,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![PTR_UNION, UNION_TY],
                result: UNION_TY,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let p = b.param(PTR_UNION, O);
        let new_val = b.param(UNION_TY, O);
        let e = FuncBuilder::ENTRY;
        let old_val = b.op(e, OpKind::Deref(p), UNION_TY, O);
        let old_cp = b.op(e, OpKind::Copy(old_val), UNION_TY, O);
        b.effect(e, OpKind::StoreThrough { ptr: p, v: new_val }, O);
        b.terminate(e, RTerm::Return(Some(old_cp)));
        let mut func = b.finish();
        func.verify(&table).expect("pre verify union");
        let mut cfg = CfgCache::new();
        let mut cache = FreshOwnedTypeCache::default();
        let changed = run_elide_same_block(&mut func, &table, &mut cfg, &mut cache);
        assert!(
            !changed,
            "ByteLayoutUnion must NOT elide Copy before StoreThrough overwriting the same slot"
        );
        assert!(
            func.blocks[e]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(old_cp)
                    && matches!(op.kind, OpKind::Copy(v) if v == old_val)),
            "Copy of ByteLayoutUnion must remain intact"
        );
    }
}
