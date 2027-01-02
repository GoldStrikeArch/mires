//! An immutable slice can stay on its backing string only if all derived
//! pointers and subslices remain read-only and cannot escape.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_jir_ssa::repr::{
    Carrier, CellId, Dominators, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, StandardOperation, UnaryOp,
};
use mires_object::jir::types::{
    AdtKind, EnumRepr, JsShape, PointerForm, TypeId, TypeKind, TypeTable,
};

use super::value;
use crate::lower::plan::Plan;
use crate::plan::abi_flat::ByteStrParam;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ByteViewMode {
    /// `&[u8]` / `*const [u8]` / `*const str` holding the full JS string (`off == 0`,
    /// `len == base.length`) directly as a plain JS `string`.
    FullSlice,
    /// `&[u8]` / `*const [u8]` holding a `(buf, off, len)` subslice.
    VarSlice,
    /// Thin byte pointer (`*const u8` / `&u8` / `*const ()`), held as a plain JS `number`
    /// byte offset into its backing [`ThinPtrSource`].
    ThinPtr,
}

/// Dominating string value backing a byte view.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ByteViewBase {
    /// Single dominating `&str` (or `&String` when `is_string_obj`) in the connected component.
    pub value: ValueId,
    /// True if `value` is `StringBuilder` (`{ text, cap, len }`) rather than `&str` / `HostString`.
    pub is_string_obj: bool,
}

/// Guaranteed non-empty backing source for a [`ByteView::ThinPtr`].
///
/// Makes `(ThinPtr, base_str: None, borrow_slice: None)` unrepresentable by construction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ThinPtrSource {
    /// Backed by a unique dominating base string.
    Base(ByteViewBase),
    /// Backed by a dominating borrowed byte slice (multi-root component without a single base).
    BorrowSlice(ValueId),
    /// Backed by both a unique dominating base string and a specific borrowed slice.
    BaseAndSlice {
        base: ByteViewBase,
        borrow_slice: ValueId,
    },
}

impl ThinPtrSource {
    /// Dominating base string when present.
    #[must_use]
    pub const fn base(self) -> Option<ByteViewBase> {
        match self {
            Self::Base(base) | Self::BaseAndSlice { base, .. } => Some(base),
            Self::BorrowSlice(_) => None,
        }
    }

    /// Dominating borrowed byte slice when present.
    #[must_use]
    pub const fn borrow_slice(self) -> Option<ValueId> {
        match self {
            Self::BorrowSlice(slice)
            | Self::BaseAndSlice {
                borrow_slice: slice,
                ..
            } => Some(slice),
            Self::Base(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ByteView {
    FullSlice { base: Option<ByteViewBase> },
    VarSlice { base: Option<ByteViewBase> },
    ThinPtr { source: ThinPtrSource },
}

impl ByteView {
    /// Constructs a `FullSlice` byte view.
    #[must_use]
    pub const fn full_slice(base: Option<ByteViewBase>) -> Self {
        Self::FullSlice { base }
    }

    /// Constructs a `VarSlice` byte view.
    #[must_use]
    pub const fn var_slice(base: Option<ByteViewBase>) -> Self {
        Self::VarSlice { base }
    }

    /// Constructs a `ThinPtr` byte view backed by a guaranteed [`ThinPtrSource`].
    #[must_use]
    pub const fn thin_ptr(source: ThinPtrSource) -> Self {
        Self::ThinPtr { source }
    }

    /// Projects this view onto its coarse [`ByteViewMode`] tag.
    #[must_use]
    pub const fn mode(self) -> ByteViewMode {
        match self {
            Self::FullSlice { .. } => ByteViewMode::FullSlice,
            Self::VarSlice { .. } => ByteViewMode::VarSlice,
            Self::ThinPtr { .. } => ByteViewMode::ThinPtr,
        }
    }

    /// Returns the unique dominating [`ByteViewBase`], if one exists.
    #[must_use]
    pub const fn base(self) -> Option<ByteViewBase> {
        match self {
            Self::FullSlice { base } | Self::VarSlice { base } => base,
            Self::ThinPtr { source } => source.base(),
        }
    }

    /// Returns the unique dominating base string `ValueId`, if one exists.
    #[must_use]
    pub const fn base_str(self) -> Option<ValueId> {
        match self.base() {
            Some(base) => Some(base.value),
            None => None,
        }
    }

    /// Returns the borrowed slice `ValueId` for a `ThinPtr` view, if present.
    #[must_use]
    pub const fn borrow_slice(self) -> Option<ValueId> {
        match self {
            Self::ThinPtr { source } => source.borrow_slice(),
            Self::FullSlice { .. } | Self::VarSlice { .. } => None,
        }
    }

    /// Returns `true` iff this view is a thin byte pointer (`ThinPtr`).
    #[must_use]
    pub const fn is_thin_ptr(self) -> bool {
        matches!(self, Self::ThinPtr { .. })
    }

    /// Returns `true` iff this view is a slice (`FullSlice` or `VarSlice`).
    #[must_use]
    pub const fn is_slice(self) -> bool {
        matches!(self, Self::FullSlice { .. } | Self::VarSlice { .. })
    }
}

/// Strategy for lazily materializing a [`ByteView`] component into a `{ $b, $o, $l }` byte-slice
/// view at escaping ordinary call sites.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LazyMatStrategy {
    /// Single escaping call site that executes at most once per base definition: emit
    /// `str_to_bytes(base)` directly at the escaping site with no cache local.
    Direct,
    /// Acyclic base definition with multiple (or in-loop) escaping call sites: cache in one
    /// hoisted temp `($t || ($t = str_to_bytes(base)))` so all escaping sites share identical
    /// object/pointer identity and run `bstr_bytes` at most once.
    CachedOnce,
    /// Cyclic base definition with multiple (or inner-loop) escaping call sites: cache keyed by
    /// the immutable base string `($tk === s ? $tv : ($tk = s, $tv = str_to_bytes(s)))`.
    CachedByKey,
}

/// Per-escaping-value lazy materialization plan emitted when a `ByteView` component has both
/// read-only byte-view consumers and cold/partial escaping call sites.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LazyByteViewMat {
    /// Unique dominating immutable string backing the component.
    pub base: ByteViewBase,
    /// Materialization caching strategy preserving object identity across escaping uses.
    pub strategy: LazyMatStrategy,
}

/// Combined output of [`analyze_with_lazy`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ByteViewAnalysis {
    pub views: BTreeMap<ValueId, ByteView>,
    pub lazy_mats: BTreeMap<ValueId, LazyByteViewMat>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ByteKind {
    Slice,
    ThinPtr,
}

#[derive(Clone, Copy, Debug)]
struct ByteViewRoot {
    base: ValueId,
    is_str_obj: bool,
    seed_op: Option<ValueId>,
    kind: ByteKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OriginLattice {
    None,
    Single(usize),
    Conflict,
}

impl OriginLattice {
    fn single(self) -> Option<usize> {
        match self {
            Self::Single(orig) => Some(orig),
            Self::None | Self::Conflict => None,
        }
    }

    fn join_opt(&mut self, incoming: Option<usize>) -> bool {
        match (*self, incoming) {
            (Self::Conflict, _) => false,
            (Self::None, Some(orig)) => {
                *self = Self::Single(orig);
                true
            }
            (Self::None, None) => false,
            (Self::Single(prev), Some(orig)) if prev == orig => false,
            (Self::Single(_), _) => {
                *self = Self::Conflict;
                true
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BaseSliceState {
    Unvisited,
    Unique(ValueId),
    Conflict,
}

impl BaseSliceState {
    fn join_value(&mut self, value: ValueId) -> bool {
        match *self {
            Self::Unvisited => {
                *self = Self::Unique(value);
                true
            }
            Self::Unique(prev) if prev == value => false,
            Self::Unique(_) => {
                *self = Self::Conflict;
                true
            }
            Self::Conflict => false,
        }
    }

    fn join(&mut self, incoming: Self) -> bool {
        match incoming {
            Self::Unvisited => false,
            Self::Unique(v) => self.join_value(v),
            Self::Conflict => {
                if *self != Self::Conflict {
                    *self = Self::Conflict;
                    true
                } else {
                    false
                }
            }
        }
    }
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

pub(super) fn is_immutable_str_ref_pub(table: &TypeTable, ty: TypeId) -> bool {
    is_immutable_str_ref(table, ty)
}

fn is_immutable_str_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if matches!(value::kind(table, *pointee), Some(TypeKind::Str))
    )
}

fn is_const_str_raw(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer {
            pointee,
            mutable: false,
        }) if matches!(value::kind(table, *pointee), Some(TypeKind::Str))
    )
}

pub(crate) fn is_immutable_byte_slice_pub(table: &TypeTable, ty: TypeId) -> bool {
    is_immutable_byte_slice(table, ty)
}

fn is_immutable_byte_slice(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(
            TypeKind::Reference {
                pointee,
                mutable: false,
            } | TypeKind::RawPointer {
                pointee,
                mutable: false,
            }
        ) if matches!(
            value::kind(table, *pointee),
            Some(TypeKind::Slice(element)) if value::is_u8(table, *element)
        )
    )
}

fn is_mutable_byte_slice(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: true,
        }) if matches!(
            value::kind(table, *pointee),
            Some(TypeKind::Slice(element)) if value::is_u8(table, *element)
        )
    )
}

/// Whether `op` may be intercepted by `try_lower_special_call` before `lower_call_arguments`
/// (where `lazy_byte_view_mat` materializes escaping `ByteView` arguments) without handling
/// `ByteView` arguments natively.
fn std_op_may_intercept_before_call_args(op: StandardOperation) -> bool {
    op.is_typed_heap()
        || op.is_native_string()
        || op.is_native_vec()
        || op.is_fast_str_op()
        || op.is_str()
        || op.is_btree_map_op()
        || op.is_type_id_cmp()
        || matches!(
            op,
            StandardOperation::VecAsSlice
                | StandardOperation::VecResize
                | StandardOperation::VecLen
                | StandardOperation::VecIsEmpty
                | StandardOperation::VecShrinkToFit
                | StandardOperation::VecClear
                | StandardOperation::VecTruncate
                | StandardOperation::VecRemove
                | StandardOperation::VecSwapRemove
                | StandardOperation::VecInsert
                | StandardOperation::VecSplitOff
                | StandardOperation::VecClone
                | StandardOperation::VecFromElem
                | StandardOperation::VecAppend
                | StandardOperation::StringAsStr
                | StandardOperation::StringLen
                | StandardOperation::StrToLowercase
                | StandardOperation::StrToUppercase
                | StandardOperation::F64SpecToString
                | StandardOperation::IntToString
                | StandardOperation::BoolToString
                | StandardOperation::CharToString
                | StandardOperation::BoxDrop
                | StandardOperation::CellSwap
                | StandardOperation::SliceReverse
                | StandardOperation::SliceRevSwap
                | StandardOperation::PtrSwapNonOverlapping
                | StandardOperation::SliceStartsWithU16
                | StandardOperation::SliceEndsWithU16
                | StandardOperation::SliceEqU16
                | StandardOperation::SliceCmpU16
                | StandardOperation::StrFromUtf16
                | StandardOperation::StrFromUtf16Lossy
                | StandardOperation::StrEncodeUtf16
                | StandardOperation::EncodeUtf16Next
                | StandardOperation::EncodeUtf16SizeHint
                | StandardOperation::EncodeUtf16Count
                | StandardOperation::VecFromEncodeUtf16
                | StandardOperation::VecExtendEncodeUtf16
                | StandardOperation::StrReplace
                | StandardOperation::StrReplacen
                | StandardOperation::StrChars
                | StandardOperation::CharsNext
                | StandardOperation::CharsNextBack
                | StandardOperation::CharsCount
                | StandardOperation::CharsAsStr
                | StandardOperation::CharsSizeHint
                | StandardOperation::FormatArgsNew
                | StandardOperation::FormatArgumentNewDisplay
                | StandardOperation::FormatArgumentNewLowerHex
                | StandardOperation::FormatArgumentNewUpperHex
                | StandardOperation::FormatArgsToString
                | StandardOperation::StringFmtWriteFmt
                | StandardOperation::RcNew
                | StandardOperation::RcClone
                | StandardOperation::RcDeref
                | StandardOperation::RcDrop
                | StandardOperation::RcFromVec
                | StandardOperation::RcFromSliceCopy
                | StandardOperation::RcFromBox
                | StandardOperation::RcFromStr
                | StandardOperation::RcFromString
                | StandardOperation::RcSameAlloc
                | StandardOperation::RcPtrEq
                | StandardOperation::RcStrongCount
                | StandardOperation::RcGetMut
                | StandardOperation::RcMakeMut
                | StandardOperation::RcTryUnwrap
                | StandardOperation::RefCellNew
                | StandardOperation::RefCellBorrow
                | StandardOperation::RefCellBorrowMut
                | StandardOperation::RefCellIntoInner
                | StandardOperation::RefCellGetMut
                | StandardOperation::RefCellReplace
                | StandardOperation::RefCellRefDeref
                | StandardOperation::RefCellRefMutDeref
                | StandardOperation::RefCellRefMutDerefMut
                | StandardOperation::MutexNew
                | StandardOperation::MutexLock
                | StandardOperation::MutexTryLock
                | StandardOperation::MutexIntoInner
                | StandardOperation::MutexGetMut
                | StandardOperation::MutexIsPoisoned
                | StandardOperation::MutexClearPoison
                | StandardOperation::MutexGuardDeref
                | StandardOperation::MutexGuardDerefMut
                | StandardOperation::RwLockNew
                | StandardOperation::RwLockRead
                | StandardOperation::RwLockTryRead
                | StandardOperation::RwLockWrite
                | StandardOperation::RwLockTryWrite
                | StandardOperation::RwLockIntoInner
                | StandardOperation::RwLockGetMut
                | StandardOperation::RwLockIsPoisoned
                | StandardOperation::RwLockClearPoison
                | StandardOperation::RwLockReadGuardDeref
                | StandardOperation::RwLockWriteGuardDeref
                | StandardOperation::RwLockWriteGuardDerefMut
        )
}

fn is_readable_byte_slice(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(
            TypeKind::Reference {
                pointee,
                mutable: false,
            } | TypeKind::RawPointer { pointee, .. }
        ) if matches!(
            value::kind(table, *pointee),
            Some(TypeKind::Slice(element)) if value::is_u8(table, *element)
        )
    )
}

fn is_immutable_byte_ptr(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(
            TypeKind::Reference {
                pointee,
                mutable: false,
            } | TypeKind::RawPointer { pointee, .. }
        ) if value::is_u8(table, *pointee)
    )
}

pub(super) fn is_immutable_byte_slice_ref_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if is_immutable_byte_slice(table, *pointee)
    )
}

pub(super) fn is_byte_slice_array_eq_args(
    func: &Func,
    table: &TypeTable,
    args: &[ValueId],
) -> bool {
    let [a, b] = args else {
        return false;
    };
    let is_slice_side = |v: ValueId| {
        func.ty(v).is_some_and(|ty| {
            is_immutable_byte_slice(table, ty) || is_immutable_byte_slice_ref_ref(table, ty)
        })
    };
    let is_arr_side = |v: ValueId| {
        func.ty(v)
            .is_some_and(|ty| is_immutable_byte_array_ptr(table, ty).is_some())
    };
    (is_slice_side(*a) && is_arr_side(*b)) || (is_arr_side(*a) && is_slice_side(*b))
}

pub(super) fn is_immutable_byte_array_ptr(table: &TypeTable, ty: TypeId) -> Option<u64> {
    let pointee = match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(
            TypeKind::Reference {
                pointee,
                mutable: false,
            }
            | TypeKind::RawPointer {
                pointee,
                mutable: false,
            },
        ) => *pointee,
        _ => return None,
    };
    match value::kind(table, table.peeled(pointee)) {
        Some(TypeKind::Array { element, length }) if value::is_u8(table, *element) => Some(*length),
        _ => None,
    }
}

fn is_const_unit_ptr(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { pointee, .. }) if table.is_zst(*pointee)
    )
}

fn is_slice_ty(table: &TypeTable, ty: TypeId) -> bool {
    is_readable_byte_slice(table, ty) || is_const_str_raw(table, ty)
}

fn is_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    is_immutable_byte_ptr(table, ty)
        || is_const_unit_ptr(table, ty)
        || is_immutable_byte_array_ptr(table, ty).is_some()
}

fn is_mutable_raw_ptr(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { mutable: true, .. })
    )
}

fn is_strictly_immutable_slice_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    matches!(desc.js.shape, JsShape::Pointer(PointerForm::FatSlice))
        && (is_immutable_byte_slice(table, ty) || is_const_str_raw(table, ty))
}

fn is_strictly_immutable_thin_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    if !matches!(desc.js.shape, JsShape::Pointer(PointerForm::Slot)) {
        return false;
    }
    matches!(
        &desc.kind,
        TypeKind::Reference {
            pointee,
            mutable: false,
        } | TypeKind::RawPointer {
            pointee,
            mutable: false,
        } if value::is_u8(table, *pointee) || table.is_zst(*pointee)
    )
}

fn is_strictly_immutable_escape_arg(table: &TypeTable, ty: TypeId) -> bool {
    null_niche_byte_payload(table, ty).is_none()
        && (is_strictly_immutable_slice_ty(table, ty)
            || is_strictly_immutable_thin_ptr_ty(table, ty))
}

fn normal_cfg_succs(term: &RTerm) -> Vec<RBlockId> {
    match term {
        RTerm::Goto(t) => vec![t.block],
        RTerm::Switch { cases, default, .. } => {
            let mut out = Vec::with_capacity(cases.len() + 1);
            for case in cases {
                out.push(case.target.block);
            }
            out.push(default.block);
            out
        }
        RTerm::Invoke { normal, .. } => vec![normal.block],
        RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => Vec::new(),
    }
}

fn all_cfg_succs(func: &Func, block_idx: usize) -> Vec<usize> {
    let Some(block) = func.blocks.get(RBlockId(block_idx as u32)) else {
        return Vec::new();
    };
    block
        .term
        .edges()
        .into_iter()
        .map(|(t, _)| t.0 as usize)
        .collect()
}

/// Returns `true` iff there exists a normal (non-unwind) CFG path from `start` to a block ending
/// in `RTerm::Return(_)` that never enters any block in `blocked`.
fn has_escape_free_return_path(func: &Func, start: RBlockId, blocked: &BTreeSet<RBlockId>) -> bool {
    if blocked.contains(&start) {
        return false;
    }
    let mut visited = vec![false; func.blocks.len()];
    let mut queue = VecDeque::new();
    let s = start.0 as usize;
    if s >= visited.len() {
        return false;
    }
    visited[s] = true;
    queue.push_back(start);
    while let Some(b) = queue.pop_front() {
        let Some(blk) = func.blocks.get(b) else {
            continue;
        };
        if matches!(blk.term, RTerm::Return(_)) {
            return true;
        }
        for succ in normal_cfg_succs(&blk.term) {
            let si = succ.0 as usize;
            if si < visited.len() && !visited[si] && !blocked.contains(&succ) {
                visited[si] = true;
                queue.push_back(succ);
            }
        }
    }
    false
}

/// Returns `true` iff `target` is reachable from `start` via a non-empty path in the full CFG
/// without passing through `avoid` as an intermediate node (if `start == avoid`, returns `false`).
fn can_reach_without(func: &Func, start: RBlockId, target: RBlockId, avoid: RBlockId) -> bool {
    if start == avoid {
        return false;
    }
    let mut visited = vec![false; func.blocks.len()];
    let mut queue = VecDeque::new();
    for succ in all_cfg_succs(func, start.0 as usize) {
        let sb = RBlockId(succ as u32);
        if sb == target {
            return true;
        }
        if sb != avoid && succ < visited.len() && !visited[succ] {
            visited[succ] = true;
            queue.push_back(sb);
        }
    }
    while let Some(b) = queue.pop_front() {
        for succ in all_cfg_succs(func, b.0 as usize) {
            let sb = RBlockId(succ as u32);
            if sb == target {
                return true;
            }
            if sb != avoid && succ < visited.len() && !visited[succ] {
                visited[succ] = true;
                queue.push_back(sb);
            }
        }
    }
    false
}

fn null_niche_byte_payload_inner(
    table: &TypeTable,
    ty: TypeId,
) -> Option<(u32, u32, u32, TypeId, bool)> {
    let descriptor = table.get(ty)?;
    let EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::NullNiche {
        none_variant,
        some_variant,
    }) = table.enum_repr(ty)?
    else {
        return None;
    };
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &descriptor.kind
    else {
        return None;
    };
    let some = variants.get(some_variant)?;
    let mut live = some
        .fields
        .iter()
        .enumerate()
        .filter(|(_, f)| !table.is_zst(f.ty));
    let (fidx, field) = live.next()?;
    if live.next().is_some() {
        return None;
    }
    let is_slice = if is_slice_ty(table, field.ty) {
        true
    } else if is_ptr_ty(table, field.ty) {
        false
    } else {
        return None;
    };
    Some((
        none_variant.as_u32(),
        some_variant.as_u32(),
        fidx as u32,
        field.ty,
        is_slice,
    ))
}

/// Representation query: whether `ty` (after peeling transparent single-field wrappers) is a
/// `NullNiche` enum whose `Some` payload is a byte slice or thin byte pointer.
fn null_niche_byte_payload(table: &TypeTable, ty: TypeId) -> Option<(u32, u32, u32, TypeId, bool)> {
    null_niche_byte_payload_inner(table, table.peeled(ty))
}

/// Structural ADT query: whether `ty` *itself* (not a transparent wrapper around it) is a
/// `NullNiche` enum whose `Some` payload is a byte slice or thin byte pointer. Structural JIR ops
/// (`Aggregate`, `Field`, `Const(Variant)`, `Discriminant`) must check this instead of the peeled
/// representation query so a transparent struct `Aggregate { variant: 0 }` wrapping `Option<&[u8]>`
/// never falsely matches `Option::None` (`none_variant == 0`).
pub(super) fn direct_null_niche_byte_payload(
    table: &TypeTable,
    ty: TypeId,
) -> Option<(u32, u32, u32, TypeId, bool)> {
    if table.get(ty).and_then(|d| d.js.transparent).is_some() {
        return None;
    }
    null_niche_byte_payload_inner(table, ty)
}

fn classify_ty(table: &TypeTable, ty: TypeId) -> Option<ByteKind> {
    if is_slice_ty(table, ty) {
        Some(ByteKind::Slice)
    } else if is_ptr_ty(table, ty) {
        Some(ByteKind::ThinPtr)
    } else if let Some((_, _, _, _, is_slice)) = null_niche_byte_payload(table, ty) {
        Some(if is_slice {
            ByteKind::Slice
        } else {
            ByteKind::ThinPtr
        })
    } else {
        None
    }
}

fn is_u8_const_elems(elems: &[ConstTree]) -> bool {
    elems.iter().all(|elem| {
        matches!(
            elem,
            ConstTree::Scalar {
                bits,
                width: mires_object::jir::types::IntWidth::W8,
            } if *bits <= 255
        )
    })
}

fn is_const_u8_slice(tree: &ConstTree) -> bool {
    match tree {
        ConstTree::SliceAddress { length: 0, .. } => true,
        ConstTree::Reference(inner) => match inner.as_ref() {
            ConstTree::Aggregate(elems) | ConstTree::Slice(elems) => is_u8_const_elems(elems),
            ConstTree::SliceAddress { length: 0, .. } => true,
            _ => false,
        },
        _ => false,
    }
}

/// Returns `true` if `root` or any nested subtree satisfies [`is_const_u8_slice`] (or is a
/// [`ConstTree::Slice`] of `u8` scalars), so intra-procedural constant/PEA unpacking during
/// `optimize_for_probe` could expose a byte-slice or byte-array constant seed.
///
/// Uses an explicit iterative stack so deeply nested constants cannot overflow the call stack.
fn const_tree_may_contain_byte_view_seed(root: &ConstTree) -> bool {
    let mut stack = vec![root];
    while let Some(tree) = stack.pop() {
        if is_const_u8_slice(tree) {
            return true;
        }
        match tree {
            ConstTree::Slice(elems) if is_u8_const_elems(elems) => return true,
            ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
                stack.push(inner);
            }
            ConstTree::Aggregate(elems)
            | ConstTree::Variant { fields: elems, .. }
            | ConstTree::Slice(elems)
            | ConstTree::ConstSlot {
                elements: elems, ..
            } => {
                stack.extend(elems.iter());
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Global { .. }
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. } => {}
        }
    }
    false
}

pub(super) fn const_u8_slice_str(tree: &ConstTree) -> Option<String> {
    match tree {
        ConstTree::SliceAddress { length: 0, .. } => Some(String::new()),
        ConstTree::Reference(inner) => match inner.as_ref() {
            ConstTree::Aggregate(elems) | ConstTree::Slice(elems) => {
                let mut out = String::with_capacity(elems.len());
                for elem in elems {
                    let ConstTree::Scalar {
                        bits,
                        width: mires_object::jir::types::IntWidth::W8,
                    } = elem
                    else {
                        return None;
                    };
                    if *bits > 255 {
                        return None;
                    }
                    out.push(char::from(*bits as u8));
                }
                Some(out)
            }
            ConstTree::SliceAddress { length: 0, .. } => Some(String::new()),
            _ => None,
        },
        _ => None,
    }
}

fn is_byte_view_candidate(func: &Func, table: &TypeTable, v: ValueId) -> bool {
    func.ty(v).and_then(|ty| classify_ty(table, ty)).is_some()
}

fn transparent_aggregate_field(
    table: &TypeTable,
    ty: TypeId,
    active_field: Option<u32>,
    fields: &[ValueId],
) -> Option<ValueId> {
    let d = table.get(ty)?;
    let inner = d.js.transparent?;
    let is_union = matches!(
        d.kind,
        TypeKind::Adt {
            kind: AdtKind::Union { .. },
            ..
        }
    );
    if is_union && active_field.is_some_and(|a| a != inner.field.as_u32()) {
        return None;
    }
    let idx = if is_union { 0 } else { inner.field.as_usize() };
    fields.get(idx).copied()
}

fn is_reusable_base_str(func: &Func, plan: Option<&Plan>, mut base: ValueId) -> Option<ValueId> {
    let Some(plan) = plan else {
        return Some(base);
    };
    let mut seen = BTreeSet::new();
    while plan.inline.contains(&base) {
        if !seen.insert(base) {
            return None;
        }
        let mut next = None;
        for block in &func.blocks {
            for op in block.all_ops() {
                if op.result != Some(base) {
                    continue;
                }
                match &op.kind {
                    OpKind::Const(_) => return Some(base),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: src,
                        ..
                    } if func.blocks.iter().any(|b| {
                        b.all_ops().any(|o| {
                            o.result == Some(*src)
                                && matches!(&o.kind, OpKind::Const(t) if is_const_u8_slice(t))
                        })
                    }) =>
                    {
                        return Some(base);
                    }
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::StringAsStr | StandardOperation::NativeStrAsStr,
                            ),
                        args,
                        ..
                    } if args.len() == 1
                        && is_reusable_base_str(func, Some(plan), args[0]).is_some() =>
                    {
                        return Some(base);
                    }
                    OpKind::Move(src) | OpKind::Copy(src) => next = Some(*src),
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    }
                    | OpKind::RawView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    } if path.is_empty() => next = Some(*src),
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path,
                        mutable: false,
                    } if path.is_empty() => {
                        let single_write = func
                            .blocks
                            .iter()
                            .flat_map(|b| b.all_ops())
                            .filter(|o| match &o.kind {
                                OpKind::CellStore { cell: c, .. }
                                | OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    mutable: true,
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    mutable: true,
                                    ..
                                } => *c == *cell,
                                _ => false,
                            })
                            .count()
                            <= 1;
                        return single_write.then_some(base);
                    }
                    _ => return None,
                }
            }
        }
        match next {
            Some(src) => base = src,
            None => return Some(base),
        }
    }
    Some(base)
}

fn join_param_origin(
    slot: &mut Option<usize>,
    conflict: &mut bool,
    incoming: Option<usize>,
) -> bool {
    if let Some(orig) = incoming {
        match *slot {
            None => {
                *slot = Some(orig);
                true
            }
            Some(prev) if prev != orig => {
                *slot = None;
                *conflict = true;
                true
            }
            _ => false,
        }
    } else if slot.is_some() {
        *slot = None;
        *conflict = true;
        true
    } else {
        false
    }
}

#[cfg(test)]
pub(super) fn analyze(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    interns: &Interns,
) -> BTreeMap<ValueId, ByteView> {
    analyze_with(func, Some(plan), table, interns, &[], false, &|_, _| None)
}

pub(crate) fn func_may_have_byte_view_seed(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    param_roots: &[(usize, ByteStrParam)],
) -> bool {
    if !param_roots.is_empty()
        && param_roots.iter().any(|&(pos, _)| {
            func.params()
                .get(pos)
                .and_then(|p| func.ty(*p))
                .is_some_and(|ty| is_immutable_byte_slice(table, ty))
        })
    {
        return true;
    }
    let mut has_const_u8_arr = false;
    let mut has_byte_arr_to_slice_coercion = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            match &op.kind {
                OpKind::Const(tree) if is_const_u8_slice(tree) => {
                    if func
                        .ty(res)
                        .is_some_and(|ty| is_immutable_byte_slice(table, ty))
                    {
                        return true;
                    }
                    has_const_u8_arr = true;
                    if has_byte_arr_to_slice_coercion {
                        return true;
                    }
                }
                OpKind::Cast {
                    kind:
                        kind @ (CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerCoercion),
                    from,
                    to,
                    ..
                } => {
                    if is_immutable_str_ref(table, *from) && classify_ty(table, *to).is_some() {
                        return true;
                    }
                    if matches!(kind, CastKind::PointerCoercion)
                        && is_immutable_byte_array_ptr(table, *from).is_some()
                        && is_immutable_byte_slice(table, *to)
                    {
                        has_byte_arr_to_slice_coercion = true;
                        if has_const_u8_arr {
                            return true;
                        }
                    }
                }
                OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    mutable: false,
                } if path.as_slice() == [Proj::Deref]
                    && func
                        .ty(*src)
                        .is_some_and(|ty| is_immutable_str_ref(table, ty))
                    && func.ty(res).is_some_and(|ty| is_const_str_raw(table, ty)) =>
                {
                    return true;
                }
                OpKind::Intrinsic {
                    name, types, args, ..
                } if types.len() == 2
                    && args.len() == 1
                    && matches!(
                        interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    )
                    && is_immutable_str_ref(table, types[0])
                    && classify_ty(table, types[1]).is_some() =>
                {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

/// Conservative pre-`optimize_for_probe` filter for non-candidate callers (`param_roots == &[]`).
///
/// Returns `false` only when it is impossible for `optimize_for_probe` (or its `slice_iter`
/// fallback) followed by [`analyze_with`] with empty `param_roots` to produce any [`ByteView`]
/// root:
///
/// 1. Byte-slice / byte-array `OpKind::Const` seeds: intra-procedural probe passes only introduce
///    non-scalar `ConstTree`s by extracting subtrees of existing `OpKind::Const` ops
///    (`dce::const_fold`, `partial_escape::define`, `dce::cleanup`), so any post-probe
///    [`is_const_u8_slice`] constant must already appear recursively inside a pre-probe
///    `OpKind::Const`.
/// 2. `OpKind::Cast` (`Transmute` / `PtrToPtr` / `PointerCoercion`) from `&str` to a byte-view
///    type (`classify_ty`): no probe pass synthesizes pointer/transmute casts from `&str`.
/// 3. `OpKind::RawView { mutable: false, .. }` producing `*const str`: cell promotion or PEA can
///    rewrite `root`/`path` of an existing immutable `RawView` into
///    `RawView { root: Root::Value(&str), path: [Proj::Deref] }`, so any immutable `RawView`
///    producing `*const str` is conservatively accepted regardless of `root`/`path`.
/// 4. `OpKind::Intrinsic` (`"transmute"` / `"transmute_unchecked"`) from `&str` to `classify_ty`:
///    no probe pass synthesizes transmute intrinsics.
pub(crate) fn pre_probe_may_produce_byte_view_seed(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> bool {
    if func.values.is_empty() {
        return false;
    }
    let mut has_empty_ref_agg = false;
    let mut has_byte_arr_to_slice_coercion = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            match &op.kind {
                OpKind::Const(tree) => {
                    let is_empty_ref_agg = matches!(
                        tree,
                        ConstTree::Reference(inner)
                            if matches!(inner.as_ref(), ConstTree::Aggregate(elems) if elems.is_empty())
                    );
                    if is_empty_ref_agg {
                        if func.ty(res).is_some_and(|ty| {
                            is_immutable_byte_slice(table, ty)
                                || is_immutable_byte_array_ptr(table, ty).is_some()
                        }) {
                            return true;
                        }
                        has_empty_ref_agg = true;
                        if has_byte_arr_to_slice_coercion {
                            return true;
                        }
                    } else if const_tree_may_contain_byte_view_seed(tree) {
                        return true;
                    }
                }
                OpKind::Cast {
                    kind:
                        kind @ (CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerCoercion),
                    from,
                    to,
                    ..
                } => {
                    if is_immutable_str_ref(table, *from) && classify_ty(table, *to).is_some() {
                        return true;
                    }
                    if matches!(kind, CastKind::PointerCoercion)
                        && is_immutable_byte_array_ptr(table, *from).is_some()
                        && is_immutable_byte_slice(table, *to)
                    {
                        has_byte_arr_to_slice_coercion = true;
                        if has_empty_ref_agg {
                            return true;
                        }
                    }
                }
                OpKind::RawView { mutable: false, .. }
                    if func.ty(res).is_some_and(|ty| is_const_str_raw(table, ty)) =>
                {
                    return true;
                }
                OpKind::Intrinsic {
                    name, types, args, ..
                } if types.len() == 2
                    && args.len() == 1
                    && matches!(
                        interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    )
                    && is_immutable_str_ref(table, types[0])
                    && classify_ty(table, types[1]).is_some() =>
                {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

pub(crate) fn analyze_with(
    func: &Func,
    plan: Option<&Plan>,
    table: &TypeTable,
    interns: &Interns,
    param_roots: &[(usize, ByteStrParam)],
    treat_slice_phi_as_var_slice: bool,
    call_accepts: &dyn Fn(&Op, usize) -> Option<ByteStrParam>,
) -> BTreeMap<ValueId, ByteView> {
    if func.values.is_empty() || !func_may_have_byte_view_seed(func, table, interns, param_roots) {
        return BTreeMap::new();
    }
    ByteViewAnalyzer::new(
        func,
        plan,
        table,
        interns,
        treat_slice_phi_as_var_slice,
        false,
        call_accepts,
        &|_| false,
    )
    .run(param_roots)
    .views
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors analyze_with plus the lazy-escape special-call predicate without duplicating inputs"
)]
pub(crate) fn analyze_with_lazy(
    func: &Func,
    plan: Option<&Plan>,
    table: &TypeTable,
    interns: &Interns,
    param_roots: &[(usize, ByteStrParam)],
    treat_slice_phi_as_var_slice: bool,
    call_accepts: &dyn Fn(&Op, usize) -> Option<ByteStrParam>,
    call_is_special: &dyn Fn(&Op) -> bool,
) -> ByteViewAnalysis {
    if func.values.is_empty() || !func_may_have_byte_view_seed(func, table, interns, param_roots) {
        return ByteViewAnalysis::default();
    }
    ByteViewAnalyzer::new(
        func,
        plan,
        table,
        interns,
        treat_slice_phi_as_var_slice,
        true,
        call_accepts,
        call_is_special,
    )
    .run(param_roots)
}

struct ByteViewAnalyzer<'a> {
    func: &'a Func,
    plan: Option<&'a Plan>,
    table: &'a TypeTable,
    interns: &'a Interns,
    treat_slice_phi_as_var_slice: bool,
    allow_lazy_escape: bool,
    call_accepts: &'a dyn Fn(&Op, usize) -> Option<ByteStrParam>,
    call_is_special: &'a dyn Fn(&Op) -> bool,
    uf: UnionFind,
    slice_uf: UnionFind,
    roots: Vec<Option<ByteViewRoot>>,
    is_param_root: Vec<bool>,
    valid_op_def: Vec<bool>,
    poisoned: Vec<bool>,
    has_readonly_use: Vec<bool>,
    lazy_escape_sites: Vec<Vec<RBlockId>>,
    var_slice_seed: Vec<bool>,
    borrow_slice: Vec<Option<ValueId>>,
    def_block: Vec<Option<RBlockId>>,
    use_blocks: Vec<Vec<RBlockId>>,
    param_has_pred: Vec<bool>,
    is_block_param: Vec<bool>,
    const_u8_arr: Vec<bool>,
    cell_has_escaping_view: Vec<bool>,
    cell_has_store: Vec<bool>,
    cell_has_bad_store: Vec<bool>,
    cell_ok: Vec<bool>,
    cell_rep: Vec<Option<usize>>,
    ref_to_cell: Vec<Option<usize>>,
    agg_fields: Vec<Option<Vec<ValueId>>>,
    agg_origin: Vec<Option<usize>>,
    agg_ref: Vec<Option<usize>>,
    ref_to_val: Vec<Option<ValueId>>,
    agg_cell_origin: Vec<OriginLattice>,
    agg_param_conflict: Vec<bool>,
    agg_escaped: Vec<bool>,
    ref_to_val_escaped: Vec<bool>,
}

impl<'a> ByteViewAnalyzer<'a> {
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor forwarding analyze_with_lazy inputs"
    )]
    fn new(
        func: &'a Func,
        plan: Option<&'a Plan>,
        table: &'a TypeTable,
        interns: &'a Interns,
        treat_slice_phi_as_var_slice: bool,
        allow_lazy_escape: bool,
        call_accepts: &'a dyn Fn(&Op, usize) -> Option<ByteStrParam>,
        call_is_special: &'a dyn Fn(&Op) -> bool,
    ) -> Self {
        let n = func.values.len();
        let cells = func.cells.len();
        Self {
            func,
            plan,
            table,
            interns,
            treat_slice_phi_as_var_slice,
            allow_lazy_escape,
            call_accepts,
            call_is_special,
            uf: UnionFind::new(n),
            slice_uf: UnionFind::new(n),
            roots: vec![None; n],
            is_param_root: vec![false; n],
            valid_op_def: vec![false; n],
            poisoned: vec![false; n],
            has_readonly_use: vec![false; n],
            lazy_escape_sites: vec![Vec::new(); n],
            var_slice_seed: vec![false; n],
            borrow_slice: vec![None; n],
            def_block: vec![None; n],
            use_blocks: vec![Vec::new(); n],
            param_has_pred: vec![false; n],
            is_block_param: vec![false; n],
            const_u8_arr: vec![false; n],
            cell_has_escaping_view: vec![false; cells],
            cell_has_store: vec![false; cells],
            cell_has_bad_store: vec![false; cells],
            cell_ok: Vec::new(),
            cell_rep: vec![None; cells],
            ref_to_cell: vec![None; n],
            agg_fields: vec![None; n],
            agg_origin: vec![None; n],
            agg_ref: vec![None; n],
            ref_to_val: vec![None; n],
            agg_cell_origin: vec![OriginLattice::None; cells],
            agg_param_conflict: vec![false; n],
            agg_escaped: vec![false; n],
            ref_to_val_escaped: vec![false; n],
        }
    }

    fn run(mut self, param_roots: &[(usize, ByteStrParam)]) -> ByteViewAnalysis {
        self.scan_cells_and_consts();
        self.propagate_ref_to_cell();
        self.analyze_agg_containers();
        self.seed_params_and_roots(param_roots);
        self.union_byte_view_components();
        let comps = self.collect_components();
        if comps.is_empty() {
            return ByteViewAnalysis::default();
        }
        self.propagate_base_slices();
        self.materialize_byte_views(comps)
    }

    fn scan_cells_and_consts(&mut self) {
        for block in &self.func.blocks {
            for op in block.all_ops() {
                if let (Some(res), OpKind::Const(tree)) = (op.result, &op.kind) {
                    if is_const_u8_slice(tree) {
                        self.const_u8_arr[res.0 as usize] = true;
                    }
                }
                match &op.kind {
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        mutable: false,
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        path,
                        mutable: false,
                    } if path.is_empty() && op.result.is_some() => {
                        let ci = c.0 as usize;
                        if ci < self.func.cells.len() {
                            self.ref_to_cell[op.result.unwrap().0 as usize] = Some(ci);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    }
                    | OpKind::RawView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    } if path.is_empty()
                        && op.result.is_some_and(|res| {
                            self.func
                                .ty(*src)
                                .is_some_and(|ty| is_immutable_byte_slice(self.table, ty))
                                && self.func.ty(res).is_some_and(|ty| {
                                    is_immutable_byte_slice_ref_ref(self.table, ty)
                                })
                        }) =>
                    {
                        self.ref_to_val[op.result.unwrap().0 as usize] = Some(*src);
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => {
                        if let Some(slot) = self.cell_has_escaping_view.get_mut(c.0 as usize) {
                            *slot = true;
                        }
                    }
                    OpKind::Drop {
                        root: Root::Cell(c),
                        glue,
                        ..
                    } if !matches!(glue, DropGlue::None) => {
                        if let Some(slot) = self.cell_has_escaping_view.get_mut(c.0 as usize) {
                            *slot = true;
                        }
                    }
                    OpKind::CellStore { cell, v } => {
                        let ci = cell.0 as usize;
                        if let Some(c) = self.func.cells.get(*cell) {
                            self.cell_has_store[ci] = true;
                            let ck = classify_ty(self.table, c.ty);
                            let vk = self.func.ty(*v).and_then(|ty| classify_ty(self.table, ty));
                            if ck.is_none() || ck != vk {
                                self.cell_has_bad_store[ci] = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Seeds `ref_to_cell` copies before scanning aggregates that might capture `ref_to_cell`.
    fn propagate_ref_to_cell(&mut self) {
        loop {
            let mut changed = false;
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    if let (
                        Some(res),
                        OpKind::Copy(src)
                        | OpKind::Move(src)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: src,
                            ..
                        },
                    ) = (op.result, &op.kind)
                    {
                        if let Some(ci) = self.ref_to_cell[src.0 as usize] {
                            if self.ref_to_cell[res.0 as usize].is_none() {
                                self.ref_to_cell[res.0 as usize] = Some(ci);
                                changed = true;
                            }
                        }
                        if let Some(target_v) = self.ref_to_val[src.0 as usize] {
                            if self.ref_to_val[res.0 as usize].is_none() {
                                self.ref_to_val[res.0 as usize] = Some(target_v);
                                changed = true;
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Tracks non-escaping aggregate containers (closures, tuples, structs, including nested
    /// containers such as `Zip<Iter, Iter>`) holding ByteView fields or shared refs to ByteView
    /// cells, and computes final `cell_ok` eligibility.
    fn analyze_agg_containers(&mut self) {
        const MAX_AGG_NEST_DEPTH: usize = 8;
        for _ in 0..MAX_AGG_NEST_DEPTH {
            if !self.seed_agg_containers() {
                break;
            }
            self.propagate_agg_origins();
        }
        self.check_agg_escapes();
        self.check_ref_to_cell_escapes();
        self.cell_ok = self
            .func
            .cells
            .iter()
            .enumerate()
            .map(|(ci, c)| {
                !self.cell_has_escaping_view[ci]
                    && self.cell_has_store[ci]
                    && !self.cell_has_bad_store[ci]
                    && classify_ty(self.table, c.ty).is_some()
                    && null_niche_byte_payload(self.table, c.ty).is_none()
            })
            .collect();
    }

    fn seed_agg_containers(&mut self) -> bool {
        let mut seeded = false;
        for block in &self.func.blocks {
            for op in block.all_ops() {
                if let (
                    Some(res),
                    OpKind::Aggregate {
                        ty,
                        variant: 0,
                        active_field: None,
                        fields,
                    },
                ) = (op.result, &op.kind)
                {
                    let ri = res.0 as usize;
                    if self.agg_fields[ri].is_some() {
                        continue;
                    }
                    // Transparent wrappers around byte slices/pointers are already excluded by
                    // `classify_ty(self.table, *ty).is_none()`. Transparent single-field adapters
                    // around non-ByteView containers (e.g. `Copied<SliceIter>`) must still be
                    // tracked as aggregate containers so their inner `SliceIter` does not escape.
                    if classify_ty(self.table, *ty).is_none()
                        && !self.table.is_zst(*ty)
                        && fields.iter().any(|&f| {
                            is_byte_view_candidate(self.func, self.table, f)
                                || self.ref_to_cell[f.0 as usize].is_some()
                                || self.agg_origin[f.0 as usize].is_some()
                                || self.agg_ref[f.0 as usize].is_some()
                        })
                    {
                        self.agg_fields[ri] = Some(fields.clone());
                        self.agg_origin[ri] = Some(ri);
                        seeded = true;
                    }
                }
            }
        }
        seeded
    }

    fn propagate_agg_origins(&mut self) {
        loop {
            let mut changed = false;
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    changed |= self.propagate_agg_op(op);
                }
                for (target, args) in block.term.edges() {
                    changed |= self.propagate_agg_edge(target, args);
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn propagate_agg_op(&mut self, op: &Op) -> bool {
        let mut changed = false;
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } => {
                if let Some(res) = op.result {
                    let (si, ri) = (src.0 as usize, res.0 as usize);
                    if let Some(orig) = self.agg_origin[si] {
                        if self.agg_origin[ri].is_none() {
                            self.agg_origin[ri] = Some(orig);
                            changed = true;
                        }
                    }
                    if let Some(orig) = self.agg_ref[si] {
                        if self.agg_ref[ri].is_none() {
                            self.agg_ref[ri] = Some(orig);
                            changed = true;
                        }
                    }
                    if let Some(ci) = self.ref_to_cell[si] {
                        if self.ref_to_cell[ri].is_none() {
                            self.ref_to_cell[ri] = Some(ci);
                            changed = true;
                        }
                    }
                    if let Some(v) = self.ref_to_val[si] {
                        if self.ref_to_val[ri].is_none() {
                            self.ref_to_val[ri] = Some(v);
                            changed = true;
                        }
                    }
                }
            }
            OpKind::CellStore { cell, v } => {
                if let Some(slot) = self.agg_cell_origin.get_mut(cell.0 as usize) {
                    changed |= slot.join_opt(self.agg_origin[v.0 as usize]);
                }
            }
            OpKind::CellLoad(cell) => {
                if let Some(res) = op.result {
                    if let Some(orig) = self
                        .agg_cell_origin
                        .get(cell.0 as usize)
                        .and_then(|l| l.single())
                    {
                        if self.agg_origin[res.0 as usize].is_none() {
                            self.agg_origin[res.0 as usize] = Some(orig);
                            changed = true;
                        }
                    }
                }
            }
            OpKind::BorrowView {
                root,
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root,
                path,
                mutable: false,
            } => {
                if let Some(res) = op.result {
                    changed |= self.propagate_agg_view(res.0 as usize, root, path);
                }
            }
            OpKind::Deref(p) => {
                if let Some(res) = op.result {
                    if let Some(orig) = self.agg_ref[p.0 as usize] {
                        if self.agg_origin[res.0 as usize].is_none() {
                            self.agg_origin[res.0 as usize] = Some(orig);
                            changed = true;
                        }
                    }
                }
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                if let Some(res) = op.result {
                    let orig = self.agg_origin[base.0 as usize].or(self.agg_ref[base.0 as usize]);
                    if let Some(orig) = orig {
                        if let Some(&fv) = self.agg_fields[orig]
                            .as_ref()
                            .and_then(|fs| fs.get(*field as usize))
                        {
                            let (fi, ri) = (fv.0 as usize, res.0 as usize);
                            if let Some(ci) = self.ref_to_cell[fi] {
                                if self.ref_to_cell[ri].is_none() {
                                    self.ref_to_cell[ri] = Some(ci);
                                    changed = true;
                                }
                            }
                            if let Some(child_orig) = self.agg_origin[fi] {
                                if self.agg_origin[ri].is_none() {
                                    self.agg_origin[ri] = Some(child_orig);
                                    changed = true;
                                }
                            }
                            if let Some(child_ref) = self.agg_ref[fi] {
                                if self.agg_ref[ri].is_none() {
                                    self.agg_ref[ri] = Some(child_ref);
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        changed
    }

    fn propagate_agg_view(&mut self, ri: usize, root: &Root, path: &[Proj]) -> bool {
        match (root, path) {
            (Root::Value(src), []) => {
                if let Some(orig) = self.agg_origin[src.0 as usize] {
                    if self.agg_ref[ri].is_none() {
                        self.agg_ref[ri] = Some(orig);
                        return true;
                    }
                }
            }
            (Root::Cell(c), []) => {
                if let Some(orig) = self
                    .agg_cell_origin
                    .get(c.0 as usize)
                    .and_then(|l| l.single())
                {
                    if self.agg_ref[ri].is_none() {
                        self.agg_ref[ri] = Some(orig);
                        return true;
                    }
                }
            }
            (Root::Value(src), [Proj::Field { field: f, .. }]) => {
                if let Some(orig) = self.agg_origin[src.0 as usize] {
                    return self.record_agg_field_ref(ri, orig, *f);
                }
            }
            (Root::Value(src), [Proj::Deref, Proj::Field { field: f, .. }]) => {
                if let Some(orig) = self.agg_ref[src.0 as usize] {
                    return self.record_agg_field_ref(ri, orig, *f);
                }
            }
            (Root::Cell(c), [Proj::Field { field: f, .. }]) => {
                if let Some(orig) = self
                    .agg_cell_origin
                    .get(c.0 as usize)
                    .and_then(|l| l.single())
                {
                    return self.record_agg_field_ref(ri, orig, *f);
                }
            }
            _ => {}
        }
        false
    }

    fn record_agg_field_ref(&mut self, ri: usize, orig: usize, field: u32) -> bool {
        let Some(&fv) = self.agg_fields[orig]
            .as_ref()
            .and_then(|fs| fs.get(field as usize))
        else {
            return false;
        };
        if is_byte_view_candidate(self.func, self.table, fv) && self.ref_to_val[ri].is_none() {
            self.ref_to_val[ri] = Some(fv);
            return true;
        }
        if let Some(child_orig) = self.agg_origin[fv.0 as usize] {
            if self.agg_ref[ri].is_none() {
                self.agg_ref[ri] = Some(child_orig);
                return true;
            }
        }
        false
    }

    fn propagate_agg_edge(&mut self, target: RBlockId, args: &[ValueId]) -> bool {
        let Some(target_blk) = self.func.blocks.get(target) else {
            return false;
        };
        let mut changed = false;
        for (pos, &arg) in args.iter().enumerate() {
            let Some(&param) = target_blk.params.get(pos) else {
                continue;
            };
            let (ai, pi) = (arg.0 as usize, param.0 as usize);
            if self.agg_param_conflict[pi] {
                continue;
            }
            let src_orig = self.agg_origin[ai];
            changed |= join_param_origin(
                &mut self.agg_origin[pi],
                &mut self.agg_param_conflict[pi],
                src_orig,
            );
            let src_ref = self.agg_ref[ai];
            changed |= join_param_origin(
                &mut self.agg_ref[pi],
                &mut self.agg_param_conflict[pi],
                src_ref,
            );
        }
        changed
    }

    fn check_agg_escapes(&mut self) {
        for block in &self.func.blocks {
            for op in block.all_ops() {
                self.check_agg_op_escapes(op);
            }
            self.check_agg_term_escapes(&block.term);
            for op in block.all_ops() {
                self.check_agg_cell_escapes(op);
            }
        }
        // Monotone parent -> child propagation: if a tracked parent container escapes, every
        // nested tracked child aggregate stored in its fields escapes as well.
        loop {
            let mut changed = false;
            for parent in 0..self.agg_fields.len() {
                if !self.agg_escaped[parent] {
                    continue;
                }
                let Some(fields) = self.agg_fields[parent].as_ref() else {
                    continue;
                };
                for &f in fields {
                    let fi = f.0 as usize;
                    if let Some(child) = self.agg_origin[fi] {
                        if !self.agg_escaped[child] {
                            self.agg_escaped[child] = true;
                            changed = true;
                        }
                    }
                    if let Some(child) = self.agg_ref[fi] {
                        if !self.agg_escaped[child] {
                            self.agg_escaped[child] = true;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn check_agg_op_escapes(&mut self, op: &Op) {
        let is_agg_field_op = matches!(
            &op.kind,
            OpKind::Field { variant: None, .. }
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    ..
                }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
        );
        let is_safe_agg_container = matches!(
            &op.kind,
            OpKind::Aggregate { .. }
                if op.result.is_some_and(|r| self.agg_fields[r.0 as usize].is_some())
        );
        let is_safe_agg_borrow = matches!(
            &op.kind,
            OpKind::BorrowView {
                root: Root::Value(_),
                path,
                mutable: false,
            } | OpKind::RawView {
                root: Root::Value(_),
                path,
                mutable: false,
            } if path.is_empty()
                || matches!(
                    path.as_slice(),
                    [Proj::Field { .. }] | [Proj::Deref, Proj::Field { .. }]
                )
        );
        let is_safe_agg_store = matches!(
            &op.kind,
            OpKind::CellStore { cell, .. }
                if self
                    .agg_cell_origin
                    .get(cell.0 as usize)
                    .and_then(|l| l.single())
                    .is_some()
        );
        let is_safe_agg_deref =
            matches!(&op.kind, OpKind::Deref(p) if self.agg_ref[p.0 as usize].is_some());
        if !is_agg_field_op
            && !is_safe_agg_container
            && !is_safe_agg_borrow
            && !is_safe_agg_store
            && !is_safe_agg_deref
        {
            op.kind.for_each_use(|u| {
                if let Some(orig) = self.agg_origin[u.0 as usize].or(self.agg_ref[u.0 as usize]) {
                    self.agg_escaped[orig] = true;
                }
            });
        }
        let is_safe_slice_array_eq = matches!(
            &op.kind,
            OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::SliceStartsWithU8),
                args,
                ..
            } if is_byte_slice_array_eq_args(self.func, self.table, args)
        );
        if !is_safe_slice_array_eq
            && !matches!(
                &op.kind,
                OpKind::Deref(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        ..
                    }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
            )
        {
            op.kind.for_each_use(|u| {
                if self.ref_to_val[u.0 as usize].is_some() {
                    self.ref_to_val_escaped[u.0 as usize] = true;
                }
            });
        }
    }

    fn check_agg_term_escapes(&mut self, term: &RTerm) {
        for (target, args) in term.edges() {
            let target_blk = self.func.blocks.get(target);
            for (pos, &arg) in args.iter().enumerate() {
                let ai = arg.0 as usize;
                if self.ref_to_val[ai].is_some() {
                    self.ref_to_val_escaped[ai] = true;
                }
                if let Some(orig) = self.agg_origin[ai] {
                    let ok = target_blk
                        .and_then(|blk| blk.params.get(pos))
                        .is_some_and(|p| {
                            let pi = p.0 as usize;
                            !self.agg_param_conflict[pi] && self.agg_origin[pi] == Some(orig)
                        });
                    if !ok {
                        self.agg_escaped[orig] = true;
                    }
                }
                if let Some(orig) = self.agg_ref[ai] {
                    let ok = target_blk
                        .and_then(|blk| blk.params.get(pos))
                        .is_some_and(|p| {
                            let pi = p.0 as usize;
                            !self.agg_param_conflict[pi] && self.agg_ref[pi] == Some(orig)
                        });
                    if !ok {
                        self.agg_escaped[orig] = true;
                    }
                }
            }
        }
        match term {
            RTerm::Switch { scrut, .. } => {
                if let Some(orig) =
                    self.agg_origin[scrut.0 as usize].or(self.agg_ref[scrut.0 as usize])
                {
                    self.agg_escaped[orig] = true;
                }
                if self.ref_to_val[scrut.0 as usize].is_some() {
                    self.ref_to_val_escaped[scrut.0 as usize] = true;
                }
            }
            RTerm::Return(Some(u)) | RTerm::Throw(Some(u)) => {
                if let Some(orig) = self.agg_origin[u.0 as usize].or(self.agg_ref[u.0 as usize]) {
                    self.agg_escaped[orig] = true;
                }
                if self.ref_to_val[u.0 as usize].is_some() {
                    self.ref_to_val_escaped[u.0 as usize] = true;
                }
            }
            RTerm::Goto(..)
            | RTerm::Invoke { .. }
            | RTerm::Return(None)
            | RTerm::Throw(None)
            | RTerm::Unreachable => {}
        }
    }

    fn check_agg_cell_escapes(&mut self, op: &Op) {
        match &op.kind {
            OpKind::BorrowView {
                root: Root::Cell(c),
                path,
                mutable,
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                path,
                mutable,
            } => {
                if let Some(orig) = self
                    .agg_cell_origin
                    .get(c.0 as usize)
                    .and_then(|l| l.single())
                {
                    let ok_path = !*mutable
                        && (path.is_empty() || matches!(path.as_slice(), [Proj::Field { .. }]));
                    if !ok_path {
                        self.agg_escaped[orig] = true;
                    }
                }
            }
            OpKind::Drop {
                root: Root::Cell(c),
                glue,
                ..
            } if !matches!(glue, DropGlue::None) => {
                if let Some(orig) = self
                    .agg_cell_origin
                    .get(c.0 as usize)
                    .and_then(|l| l.single())
                {
                    self.agg_escaped[orig] = true;
                }
            }
            _ => {}
        }
    }

    /// Checks `ref_to_cell` escapes: allowed in `Deref`, `Copy`/`Move`, `DropGlue::None`, or
    /// captured inside a non-escaping `agg_fields[r]`.
    fn check_ref_to_cell_escapes(&mut self) {
        for block in &self.func.blocks {
            for op in block.all_ops() {
                let safe_ref_use = match &op.kind {
                    OpKind::Deref(p)
                    | OpKind::Copy(p)
                    | OpKind::Move(p)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: p,
                        ..
                    } if self.ref_to_cell[p.0 as usize].is_some() => true,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => true,
                    OpKind::Aggregate { .. }
                        if op.result.is_some_and(|r| {
                            self.agg_fields[r.0 as usize].is_some()
                                && !self.agg_escaped[r.0 as usize]
                        }) =>
                    {
                        true
                    }
                    OpKind::Call {
                        semantic: CallSemantic::Standard(StandardOperation::SliceStartsWithU8),
                        args,
                        ..
                    } if is_byte_slice_array_eq_args(self.func, self.table, args) => true,
                    _ => false,
                };
                if !safe_ref_use {
                    op.kind.for_each_use(|u| {
                        if let Some(ci) = self.ref_to_cell[u.0 as usize] {
                            self.cell_has_escaping_view[ci] = true;
                        }
                    });
                }
            }
            block.term.for_each_use(|u| {
                if let Some(ci) = self.ref_to_cell[u.0 as usize] {
                    self.cell_has_escaping_view[ci] = true;
                }
            });
        }
    }

    fn seed_params_and_roots(&mut self, param_roots: &[(usize, ByteStrParam)]) {
        for (block_id, block) in self.func.blocks.iter_enumerated() {
            for &param in &block.params {
                let idx = param.0 as usize;
                self.def_block[idx] = Some(block_id);
                if block_id.0 > 0 && is_byte_view_candidate(self.func, self.table, param) {
                    self.is_block_param[idx] = true;
                    if self.treat_slice_phi_as_var_slice
                        && self
                            .func
                            .ty(param)
                            .and_then(|ty| classify_ty(self.table, ty))
                            == Some(ByteKind::Slice)
                    {
                        self.var_slice_seed[idx] = true;
                    }
                }
            }
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    self.def_block[res.0 as usize] = Some(block_id);
                }
                op.kind.for_each_use(|u| {
                    self.use_blocks[u.0 as usize].push(block_id);
                });
            }
            block.term.for_each_use(|u| {
                self.use_blocks[u.0 as usize].push(block_id);
            });
        }

        for &(pos, bs_mode) in param_roots {
            if let Some(&param) = self.func.params().get(pos) {
                let idx = param.0 as usize;
                if self
                    .func
                    .ty(param)
                    .is_some_and(|ty| is_immutable_byte_slice(self.table, ty))
                {
                    self.roots[idx] = Some(ByteViewRoot {
                        base: param,
                        is_str_obj: false,
                        seed_op: None,
                        kind: ByteKind::Slice,
                    });
                    self.is_param_root[idx] = true;
                    self.valid_op_def[idx] = true;
                    if bs_mode == ByteStrParam::Sub {
                        self.var_slice_seed[idx] = true;
                    }
                }
            }
        }
    }

    fn union_byte_view_components(&mut self) {
        for (i, &escaped) in self.ref_to_val_escaped.iter().enumerate() {
            if escaped {
                if let Some(v) = self.ref_to_val[i] {
                    self.poisoned[v.0 as usize] = true;
                }
            }
        }
        for (block_id, block) in self.func.blocks.iter_enumerated() {
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    self.union_valued_op(block_id, op, res);
                } else {
                    self.union_void_op(block_id, op);
                }
            }
            self.union_term_edges(&block.term);
        }

        if let Some(plan) = self.plan {
            for v in &plan.physical_slices {
                if let Some(slot) = self.var_slice_seed.get_mut(v.0 as usize) {
                    *slot = true;
                }
            }
        }
    }

    fn can_lazy_escape_call(&self, op: &Op) -> bool {
        if !self.allow_lazy_escape {
            return false;
        }
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        match semantic {
            CallSemantic::Ordinary | CallSemantic::RawParts => {}
            CallSemantic::Standard(std_op) if !std_op_may_intercept_before_call_args(*std_op) => {}
            _ => return false,
        }
        if !matches!(
            callee,
            RCallee::Direct { .. } | RCallee::Indirect { .. } | RCallee::Virtual { .. }
        ) {
            return false;
        }
        if let RCallee::Direct { link_name, .. } = callee {
            if self
                .interns
                .str(*link_name)
                .is_some_and(|s| s.starts_with("mires."))
            {
                return false;
            }
        }
        if args.iter().any(|&a| {
            self.func
                .values
                .get(a)
                .is_none_or(|d| d.carrier != Carrier::Baseline)
        }) || op.result.is_some_and(|r| {
            self.func
                .values
                .get(r)
                .is_none_or(|d| d.carrier != Carrier::Baseline)
        }) {
            return false;
        }
        !(self.call_is_special)(op)
    }

    fn can_lazy_escape_arg(&self, callee: &RCallee, arg_idx: usize, arg: ValueId) -> bool {
        if matches!(callee, RCallee::Virtual { .. }) && arg_idx == 0 {
            return false;
        }
        self.func
            .ty(arg)
            .is_some_and(|ty| is_strictly_immutable_escape_arg(self.table, ty))
    }

    fn mark_readonly_target(&mut self, v: ValueId) {
        if is_byte_view_candidate(self.func, self.table, v) {
            self.has_readonly_use[v.0 as usize] = true;
        } else if let Some(inner) = self.ref_to_val[v.0 as usize] {
            self.has_readonly_use[inner.0 as usize] = true;
        } else if let Some(ci) = self.ref_to_cell[v.0 as usize] {
            if let Some(rep) = self.cell_rep[ci] {
                self.has_readonly_use[rep] = true;
            }
        }
    }

    fn union_same_kind(&mut self, a: usize, b: usize, kind: ByteKind) {
        self.uf.union(a, b);
        if kind == ByteKind::Slice {
            self.slice_uf.union(a, b);
        }
    }

    fn union_cell_value(&mut self, ci: usize, vi: usize, kind: ByteKind) {
        if let Some(rep) = self.cell_rep[ci] {
            self.union_same_kind(rep, vi, kind);
        } else {
            self.cell_rep[ci] = Some(vi);
        }
    }

    fn poison_candidate_uses(&mut self, op: &Op) {
        op.kind.for_each_use(|u| {
            if is_byte_view_candidate(self.func, self.table, u) {
                self.poisoned[u.0 as usize] = true;
            }
        });
    }

    fn union_void_op(&mut self, block_id: RBlockId, op: &Op) {
        if matches!(
            &op.kind,
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
        ) {
            return;
        }
        if let OpKind::CellStore { cell, v } = &op.kind {
            let ci = cell.0 as usize;
            if self.cell_ok.get(ci).copied().unwrap_or(false) {
                let ck = classify_ty(self.table, self.func.cells[*cell].ty).unwrap();
                self.union_cell_value(ci, v.0 as usize, ck);
                return;
            }
        }
        if let OpKind::Call {
            callee: RCallee::Direct { .. },
            semantic: CallSemantic::Standard(StandardOperation::SliceCopyFromSlice),
            args,
            track_caller,
        } = &op.kind
        {
            if !track_caller.is_tracked()
                && args.len() == 2
                && self
                    .func
                    .ty(args[0])
                    .is_some_and(|ty| is_mutable_byte_slice(self.table, ty))
                && self
                    .func
                    .ty(args[1])
                    .is_some_and(|ty| is_immutable_byte_slice(self.table, ty))
            {
                self.has_readonly_use[args[1].0 as usize] = true;
                if is_byte_view_candidate(self.func, self.table, args[0]) {
                    self.poisoned[args[0].0 as usize] = true;
                }
                return;
            }
        }
        if let OpKind::Call {
            callee,
            semantic,
            args,
            ..
        } = &op.kind
        {
            let allow_lazy = self.can_lazy_escape_call(op);
            if matches!(callee, RCallee::Direct { .. }) && !semantic.is_host() {
                for (arg_idx, &arg) in args.iter().enumerate() {
                    if is_byte_view_candidate(self.func, self.table, arg) {
                        let accepted = (self.call_accepts)(op, arg_idx).is_some()
                            && self
                                .func
                                .ty(arg)
                                .is_some_and(|ty| is_immutable_byte_slice(self.table, ty));
                        if accepted {
                            self.has_readonly_use[arg.0 as usize] = true;
                        } else if allow_lazy && self.can_lazy_escape_arg(callee, arg_idx, arg) {
                            self.lazy_escape_sites[arg.0 as usize].push(block_id);
                        } else {
                            self.poisoned[arg.0 as usize] = true;
                        }
                    }
                }
                return;
            }
            if allow_lazy {
                if let RCallee::Indirect { function, .. } = callee {
                    if is_byte_view_candidate(self.func, self.table, *function) {
                        self.poisoned[function.0 as usize] = true;
                    }
                }
                for (arg_idx, &arg) in args.iter().enumerate() {
                    if is_byte_view_candidate(self.func, self.table, arg) {
                        if self.can_lazy_escape_arg(callee, arg_idx, arg) {
                            self.lazy_escape_sites[arg.0 as usize].push(block_id);
                        } else {
                            self.poisoned[arg.0 as usize] = true;
                        }
                    }
                }
                return;
            }
        }
        if let OpKind::Intrinsic {
            name, types, args, ..
        } = &op.kind
        {
            if self
                .interns
                .str(*name)
                .is_some_and(|name_s| matches!(name_s, "copy_nonoverlapping" | "copy"))
                && args.len() == 3
                && types.first().is_none_or(|t| value::is_u8(self.table, *t))
                && self
                    .func
                    .ty(args[0])
                    .is_some_and(|lt| is_immutable_byte_ptr(self.table, lt))
            {
                self.has_readonly_use[args[0].0 as usize] = true;
                if is_byte_view_candidate(self.func, self.table, args[1]) {
                    self.poisoned[args[1].0 as usize] = true;
                }
                return;
            }
        }
        self.poison_candidate_uses(op);
    }

    fn union_valued_op(&mut self, block_id: RBlockId, op: &Op, res: ValueId) {
        let r = res.0 as usize;
        let res_kind = self.func.ty(res).and_then(|ty| classify_ty(self.table, ty));

        let handled = match &op.kind {
            OpKind::Cast { .. } => self.union_cast_op(op, res, res_kind),
            OpKind::BorrowView { .. } | OpKind::RawView { .. } => {
                self.union_view_op(op, res, res_kind)
            }
            OpKind::Move(src) | OpKind::Copy(src) => {
                let sk = self
                    .func
                    .ty(*src)
                    .and_then(|ty| classify_ty(self.table, ty));
                if let (Some(sk), Some(rk)) = (sk, res_kind) {
                    if sk == rk {
                        self.union_same_kind(src.0 as usize, r, sk);
                        self.valid_op_def[r] = true;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            OpKind::Aggregate { .. } => self.union_aggregate_op(op, r, res_kind),
            OpKind::Field { .. } => self.union_field_op(op, res, res_kind),
            OpKind::Const(tree)
                if is_const_u8_slice(tree)
                    && self
                        .func
                        .ty(res)
                        .is_some_and(|ty| is_immutable_byte_slice(self.table, ty)) =>
            {
                self.roots[r] = Some(ByteViewRoot {
                    base: res,
                    is_str_obj: false,
                    seed_op: None,
                    kind: ByteKind::Slice,
                });
                self.valid_op_def[r] = true;
                true
            }
            OpKind::Const(ConstTree::Variant { variant, .. })
                if self.func.ty(res).is_some_and(|ty| {
                    direct_null_niche_byte_payload(self.table, ty)
                        .is_some_and(|(none_v, _, _, _, _)| variant.as_u32() == none_v)
                }) =>
            {
                self.valid_op_def[r] = true;
                true
            }
            OpKind::CellLoad(cell) => self.union_cell_load(cell.0 as usize, r, res_kind),
            OpKind::Discriminant(base)
                if self
                    .func
                    .ty(*base)
                    .and_then(|ty| direct_null_niche_byte_payload(self.table, ty))
                    .is_some() =>
            {
                true
            }
            OpKind::SliceView { ptr, .. } => {
                let pk = self
                    .func
                    .ty(*ptr)
                    .filter(|ty| null_niche_byte_payload(self.table, *ty).is_none())
                    .and_then(|ty| classify_ty(self.table, ty));
                if pk.is_some()
                    && self
                        .func
                        .ty(res)
                        .is_some_and(|ty| is_slice_ty(self.table, ty))
                {
                    self.uf.union(ptr.0 as usize, r);
                    self.valid_op_def[r] = true;
                    self.var_slice_seed[r] = true;
                    true
                } else {
                    false
                }
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                ty,
                ..
            } => {
                if is_immutable_byte_ptr(self.table, *ty)
                    && self
                        .func
                        .ty(*l)
                        .is_some_and(|lt| is_immutable_byte_ptr(self.table, lt))
                    && self
                        .func
                        .ty(res)
                        .is_some_and(|rt| is_immutable_byte_ptr(self.table, rt))
                {
                    self.uf.union(l.0 as usize, r);
                    self.valid_op_def[r] = true;
                    true
                } else {
                    false
                }
            }
            OpKind::Binary {
                op:
                    BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge,
                l,
                r: rhs,
                ty,
            } => {
                if is_ptr_ty(self.table, *ty) {
                    self.uf.union(l.0 as usize, rhs.0 as usize);
                    self.has_readonly_use[l.0 as usize] = true;
                    self.has_readonly_use[rhs.0 as usize] = true;
                    true
                } else {
                    !is_slice_ty(self.table, *ty)
                        && !is_byte_view_candidate(self.func, self.table, *l)
                        && !is_byte_view_candidate(self.func, self.table, *rhs)
                }
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } => {
                if self
                    .func
                    .ty(*v)
                    .is_some_and(|ty| is_slice_ty(self.table, ty))
                {
                    self.has_readonly_use[v.0 as usize] = true;
                    true
                } else {
                    false
                }
            }
            OpKind::Deref(ptr) => self.union_deref_op(*ptr, r, res_kind),
            OpKind::Intrinsic { .. } => self.union_intrinsic_op(op, res, res_kind),
            OpKind::Call { .. } => self.union_call_op(block_id, op, r, res_kind),
            _ => false,
        };

        if !handled {
            self.poison_candidate_uses(op);
            if res_kind.is_some() {
                self.poisoned[r] = true;
            }
        }
    }

    fn union_cast_op(&mut self, op: &Op, res: ValueId, res_kind: Option<ByteKind>) -> bool {
        let OpKind::Cast {
            kind:
                kind @ (CastKind::Transmute
                | CastKind::PtrToPtr
                | CastKind::PointerCoercion
                | CastKind::Subtype),
            v: src,
            from,
            to,
        } = &op.kind
        else {
            return false;
        };
        let r = res.0 as usize;
        if matches!(kind, CastKind::Subtype) {
            if null_niche_byte_payload(self.table, *from).is_some()
                == null_niche_byte_payload(self.table, *to).is_some()
            {
                if let (Some(sk), Some(rk)) = (classify_ty(self.table, *from), res_kind) {
                    if sk == rk {
                        self.union_same_kind(src.0 as usize, r, sk);
                        self.valid_op_def[r] = true;
                        return true;
                    }
                }
            }
            return false;
        }
        if is_immutable_str_ref(self.table, *from) {
            if let Some(k) = classify_ty(self.table, *to) {
                self.roots[r] = Some(ByteViewRoot {
                    base: *src,
                    is_str_obj: false,
                    seed_op: None,
                    kind: k,
                });
                self.valid_op_def[r] = true;
                return true;
            }
        } else if is_slice_ty(self.table, *from) && is_immutable_str_ref(self.table, *to) {
            self.has_readonly_use[src.0 as usize] = true;
            return true;
        } else if matches!(kind, CastKind::PointerCoercion)
            && self.const_u8_arr[src.0 as usize]
            && is_immutable_byte_array_ptr(self.table, *from).is_some()
            && is_immutable_byte_slice(self.table, *to)
        {
            self.roots[r] = Some(ByteViewRoot {
                base: res,
                is_str_obj: false,
                seed_op: None,
                kind: ByteKind::Slice,
            });
            self.valid_op_def[r] = true;
            return true;
        } else if null_niche_byte_payload(self.table, *from).is_none()
            && null_niche_byte_payload(self.table, *to).is_none()
        {
            if let (Some(sk), Some(rk)) = (classify_ty(self.table, *from), res_kind) {
                if sk == ByteKind::Slice || rk == ByteKind::ThinPtr {
                    let s = src.0 as usize;
                    self.uf.union(s, r);
                    self.valid_op_def[r] = true;
                    if sk == ByteKind::Slice && rk == ByteKind::Slice {
                        self.slice_uf.union(s, r);
                    }
                    return true;
                }
            }
        }
        false
    }

    fn union_view_op(&mut self, op: &Op, res: ValueId, res_kind: Option<ByteKind>) -> bool {
        let r = res.0 as usize;
        if let OpKind::RawView {
            root: Root::Value(src),
            path,
            mutable: false,
        } = &op.kind
        {
            if path.as_slice() == [Proj::Deref]
                && self
                    .func
                    .ty(*src)
                    .is_some_and(|ty| is_immutable_str_ref(self.table, ty))
                && self
                    .func
                    .ty(res)
                    .is_some_and(|ty| is_const_str_raw(self.table, ty))
            {
                self.roots[r] = Some(ByteViewRoot {
                    base: *src,
                    is_str_obj: false,
                    seed_op: None,
                    kind: ByteKind::Slice,
                });
                self.valid_op_def[r] = true;
                return true;
            }
        }

        let (OpKind::BorrowView {
            root: Root::Value(src),
            path,
            mutable: false,
        }
        | OpKind::RawView {
            root: Root::Value(src),
            path,
            mutable: false,
        }) = &op.kind
        else {
            return false;
        };

        let src_not_niche = self
            .func
            .ty(*src)
            .is_some_and(|ty| null_niche_byte_payload(self.table, ty).is_none());
        let res_not_niche = self
            .func
            .ty(res)
            .is_some_and(|ty| null_niche_byte_payload(self.table, ty).is_none());
        if let (Some(sk), Some(rk)) = (
            src_not_niche
                .then(|| {
                    self.func
                        .ty(*src)
                        .and_then(|ty| classify_ty(self.table, ty))
                })
                .flatten(),
            res_not_niche.then_some(res_kind).flatten(),
        ) {
            let s = src.0 as usize;
            match path.as_slice() {
                [Proj::Deref] if sk == rk => {
                    self.union_same_kind(s, r, sk);
                    self.valid_op_def[r] = true;
                    return true;
                }
                [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }]
                    if (sk == ByteKind::Slice
                        || self.func.ty(*src).is_some_and(|ty| {
                            is_immutable_byte_array_ptr(self.table, ty).is_some()
                        }))
                        && self
                            .func
                            .ty(res)
                            .is_some_and(|ty| is_immutable_byte_ptr(self.table, ty)) =>
                {
                    self.uf.union(s, r);
                    self.valid_op_def[r] = true;
                    if sk == ByteKind::Slice {
                        self.borrow_slice[r] = Some(*src);
                    }
                    return true;
                }
                [Proj::Deref, Proj::Subslice { .. }]
                    if sk == ByteKind::Slice && rk == ByteKind::Slice =>
                {
                    self.uf.union(s, r);
                    self.valid_op_def[r] = true;
                    self.var_slice_seed[r] = true;
                    return true;
                }
                _ => {}
            }
        } else if path.is_empty() && self.ref_to_val[r] == Some(*src) && !self.ref_to_val_escaped[r]
        {
            return true;
        } else if matches!(&op.kind, OpKind::BorrowView { mutable: false, .. })
            && path.as_slice() == [Proj::Deref]
            && self
                .func
                .ty(*src)
                .is_some_and(|ty| is_slice_ty(self.table, ty))
            && self
                .func
                .ty(res)
                .is_some_and(|ty| is_immutable_str_ref(self.table, ty))
        {
            self.has_readonly_use[src.0 as usize] = true;
            return true;
        }
        false
    }

    fn union_aggregate_op(&mut self, op: &Op, r: usize, res_kind: Option<ByteKind>) -> bool {
        let OpKind::Aggregate {
            ty,
            variant,
            active_field,
            fields,
        } = &op.kind
        else {
            return false;
        };
        if self.agg_fields[r].is_some() && !self.agg_escaped[r] {
            return true;
        }
        if let Some((none_v, some_v, fidx, _, is_slice)) =
            direct_null_niche_byte_payload(self.table, *ty)
        {
            if *variant == none_v {
                self.valid_op_def[r] = true;
                return true;
            }
            if *variant == some_v {
                if let Some(&src) = fields.get(fidx as usize) {
                    let kind = if is_slice {
                        ByteKind::Slice
                    } else {
                        ByteKind::ThinPtr
                    };
                    self.union_same_kind(src.0 as usize, r, kind);
                    self.valid_op_def[r] = true;
                    return true;
                }
            }
            return false;
        }
        if fields.len() == 2
            && matches!(
                self.table.get(*ty).map(|d| &d.kind),
                Some(TypeKind::RawPointer { .. })
            )
            && res_kind == Some(ByteKind::Slice)
            && self
                .func
                .ty(fields[0])
                .and_then(|t| classify_ty(self.table, t))
                .is_some()
        {
            self.uf.union(fields[0].0 as usize, r);
            self.valid_op_def[r] = true;
            self.var_slice_seed[r] = true;
            return true;
        }
        if let Some(rk) = res_kind {
            if let Some(src) = transparent_aggregate_field(self.table, *ty, *active_field, fields) {
                if self.func.ty(src).and_then(|t| classify_ty(self.table, t)) == Some(rk) {
                    self.union_same_kind(src.0 as usize, r, rk);
                    self.valid_op_def[r] = true;
                    return true;
                }
            }
        }
        false
    }

    fn union_field_op(&mut self, op: &Op, res: ValueId, res_kind: Option<ByteKind>) -> bool {
        let OpKind::Field {
            base,
            variant,
            field,
        } = &op.kind
        else {
            return false;
        };
        let r = res.0 as usize;
        if variant.is_none() {
            if let Some(orig) = self.agg_origin[base.0 as usize].or(self.agg_ref[base.0 as usize]) {
                if !self.agg_escaped[orig] {
                    if let Some(&src) = self.agg_fields[orig]
                        .as_ref()
                        .and_then(|fs| fs.get(*field as usize))
                    {
                        let sk = self.func.ty(src).and_then(|ty| classify_ty(self.table, ty));
                        if let (Some(sk), Some(rk)) = (sk, res_kind) {
                            if sk == rk {
                                self.union_same_kind(src.0 as usize, r, sk);
                                self.valid_op_def[r] = true;
                                return true;
                            }
                        }
                    }
                    return false;
                }
            }
        }
        if let Some((_, some_v, fidx, _, is_slice)) = self
            .func
            .ty(*base)
            .and_then(|ty| direct_null_niche_byte_payload(self.table, ty))
        {
            if *variant == Some(some_v) && *field == fidx {
                let kind = if is_slice {
                    ByteKind::Slice
                } else {
                    ByteKind::ThinPtr
                };
                self.union_same_kind(base.0 as usize, r, kind);
                self.valid_op_def[r] = true;
                return true;
            }
            if self.func.ty(res).is_some_and(|ty| self.table.is_zst(ty)) {
                return true;
            }
            return false;
        }
        if let Some(rk) = res_kind {
            let transparent_ok = self.func.ty(*base).is_some_and(|bty| {
                self.table
                    .get(bty)
                    .and_then(|d| d.js.transparent)
                    .is_some_and(|inner| inner.field.as_u32() == *field)
                    && classify_ty(self.table, bty) == Some(rk)
            });
            if transparent_ok {
                self.union_same_kind(base.0 as usize, r, rk);
                self.valid_op_def[r] = true;
                return true;
            }
        }
        false
    }

    fn union_cell_load(&mut self, ci: usize, r: usize, res_kind: Option<ByteKind>) -> bool {
        if !self.cell_ok.get(ci).copied().unwrap_or(false) {
            return false;
        }
        let ck = classify_ty(self.table, self.func.cells[CellId(ci as u32)].ty).unwrap();
        if res_kind != Some(ck) {
            return false;
        }
        self.union_cell_value(ci, r, ck);
        self.valid_op_def[r] = true;
        true
    }

    fn union_deref_op(&mut self, ptr: ValueId, r: usize, res_kind: Option<ByteKind>) -> bool {
        if self
            .func
            .ty(ptr)
            .is_some_and(|ty| is_immutable_byte_ptr(self.table, ty))
        {
            self.has_readonly_use[ptr.0 as usize] = true;
            return true;
        }
        if let Some(ci) = self.ref_to_cell[ptr.0 as usize] {
            return self.union_cell_load(ci, r, res_kind);
        }
        if let Some(src) = self.ref_to_val[ptr.0 as usize] {
            if !self.ref_to_val_escaped[ptr.0 as usize] {
                let sk = self.func.ty(src).and_then(|ty| classify_ty(self.table, ty));
                if let (Some(sk), Some(rk)) = (sk, res_kind) {
                    if sk == rk {
                        self.union_same_kind(src.0 as usize, r, sk);
                        self.valid_op_def[r] = true;
                        return true;
                    }
                }
            }
        }
        false
    }

    fn union_intrinsic_op(&mut self, op: &Op, res: ValueId, res_kind: Option<ByteKind>) -> bool {
        let OpKind::Intrinsic {
            name, types, args, ..
        } = &op.kind
        else {
            return false;
        };
        let r = res.0 as usize;
        let Some(name_s) = self.interns.str(*name) else {
            return false;
        };
        match name_s {
            "transmute" | "transmute_unchecked" if types.len() == 2 && args.len() == 1 => {
                let (from, to, src) = (types[0], types[1], args[0]);
                if is_immutable_str_ref(self.table, from) {
                    if let Some(k) = classify_ty(self.table, to) {
                        self.roots[r] = Some(ByteViewRoot {
                            base: src,
                            is_str_obj: false,
                            seed_op: None,
                            kind: k,
                        });
                        self.valid_op_def[r] = true;
                        return true;
                    }
                } else if is_slice_ty(self.table, from) && is_immutable_str_ref(self.table, to) {
                    self.has_readonly_use[src.0 as usize] = true;
                    return true;
                } else if let (Some(sk), Some(rk)) = (classify_ty(self.table, from), res_kind) {
                    if sk == ByteKind::Slice || rk == ByteKind::ThinPtr {
                        let s = src.0 as usize;
                        self.uf.union(s, r);
                        self.valid_op_def[r] = true;
                        if sk == ByteKind::Slice && rk == ByteKind::Slice {
                            self.slice_uf.union(s, r);
                        }
                        return true;
                    }
                }
                false
            }
            "offset"
                if args.len() == 2
                    && types.first().is_none_or(|t| {
                        value::is_u8(self.table, *t) || is_immutable_byte_ptr(self.table, *t)
                    })
                    && self
                        .func
                        .ty(args[0])
                        .is_some_and(|lt| is_immutable_byte_ptr(self.table, lt))
                    && self
                        .func
                        .ty(res)
                        .is_some_and(|rt| is_immutable_byte_ptr(self.table, rt)) =>
            {
                self.uf.union(args[0].0 as usize, r);
                self.valid_op_def[r] = true;
                true
            }
            "arith_offset"
                if args.len() == 2
                    && types.first().is_some_and(|t| value::is_u8(self.table, *t))
                    && self
                        .func
                        .ty(args[0])
                        .is_some_and(|lt| is_immutable_byte_ptr(self.table, lt))
                    && self
                        .func
                        .ty(res)
                        .is_some_and(|rt| is_immutable_byte_ptr(self.table, rt)) =>
            {
                self.uf.union(args[0].0 as usize, r);
                self.valid_op_def[r] = true;
                true
            }
            "ptr_offset_from" | "ptr_offset_from_unsigned"
                if args.len() == 2
                    && types.first().is_some_and(|t| value::is_u8(self.table, *t))
                    && self
                        .func
                        .ty(args[0])
                        .is_some_and(|lt| is_immutable_byte_ptr(self.table, lt))
                    && self
                        .func
                        .ty(args[1])
                        .is_some_and(|rt| is_immutable_byte_ptr(self.table, rt)) =>
            {
                self.uf.union(args[0].0 as usize, args[1].0 as usize);
                self.has_readonly_use[args[0].0 as usize] = true;
                self.has_readonly_use[args[1].0 as usize] = true;
                true
            }
            "read_via_copy" | "volatile_load" | "unaligned_volatile_load"
                if args.len() == 1
                    && types.first().is_some_and(|t| value::is_u8(self.table, *t))
                    && self
                        .func
                        .ty(args[0])
                        .is_some_and(|lt| is_immutable_byte_ptr(self.table, lt)) =>
            {
                self.has_readonly_use[args[0].0 as usize] = true;
                true
            }
            "ptr_metadata"
                if args.len() == 1
                    && self
                        .func
                        .ty(args[0])
                        .is_some_and(|ty| is_slice_ty(self.table, ty)) =>
            {
                self.has_readonly_use[args[0].0 as usize] = true;
                true
            }
            "slice_get_unchecked"
                if args.len() == 2
                    && self
                        .func
                        .ty(args[0])
                        .is_some_and(|ty| is_immutable_byte_slice(self.table, ty))
                    && self
                        .func
                        .ty(res)
                        .is_some_and(|ty| is_immutable_byte_ptr(self.table, ty)) =>
            {
                self.uf.union(args[0].0 as usize, r);
                self.valid_op_def[r] = true;
                true
            }
            "compare_bytes" if args.len() == 3 => {
                let arg_ok = |arg| {
                    !is_byte_view_candidate(self.func, self.table, arg)
                        || self
                            .func
                            .ty(arg)
                            .is_some_and(|t| is_immutable_byte_ptr(self.table, t))
                };
                if arg_ok(args[0]) && arg_ok(args[1]) {
                    self.mark_readonly_target(args[0]);
                    self.mark_readonly_target(args[1]);
                    true
                } else {
                    false
                }
            }
            "raw_eq"
                if args.len() == 2
                    && types.first().is_some_and(|pointee| {
                        matches!(
                            value::kind(self.table, self.table.peeled(*pointee)),
                            Some(TypeKind::Array { element, .. })
                                if value::is_u8(self.table, *element)
                        )
                    }) =>
            {
                let arg_ok = |arg| {
                    !is_byte_view_candidate(self.func, self.table, arg)
                        || self
                            .func
                            .ty(arg)
                            .is_some_and(|t| is_immutable_byte_array_ptr(self.table, t).is_some())
                };
                if arg_ok(args[0]) && arg_ok(args[1]) {
                    self.mark_readonly_target(args[0]);
                    self.mark_readonly_target(args[1]);
                    true
                } else {
                    false
                }
            }
            "copy_nonoverlapping" | "copy"
                if args.len() == 3
                    && types.first().is_none_or(|t| value::is_u8(self.table, *t))
                    && self
                        .func
                        .ty(args[0])
                        .is_some_and(|lt| is_immutable_byte_ptr(self.table, lt)) =>
            {
                self.has_readonly_use[args[0].0 as usize] = true;
                if is_byte_view_candidate(self.func, self.table, args[1]) {
                    self.poisoned[args[1].0 as usize] = true;
                }
                true
            }
            _ => false,
        }
    }

    fn union_call_op(
        &mut self,
        block_id: RBlockId,
        op: &Op,
        r: usize,
        res_kind: Option<ByteKind>,
    ) -> bool {
        if let OpKind::Call {
            callee,
            semantic: CallSemantic::Standard(std_op),
            args,
            track_caller,
        } = &op.kind
        {
            match std_op {
                StandardOperation::SliceCopyFromSlice
                    if matches!(callee, RCallee::Direct { .. })
                        && !track_caller.is_tracked()
                        && args.len() == 2
                        && res_kind.is_none()
                        && op
                            .result
                            .and_then(|res| self.func.ty(res))
                            .is_some_and(|t| self.table.is_zst(t))
                        && self
                            .func
                            .ty(args[0])
                            .is_some_and(|ty| is_mutable_byte_slice(self.table, ty))
                        && self
                            .func
                            .ty(args[1])
                            .is_some_and(|ty| is_immutable_byte_slice(self.table, ty)) =>
                {
                    self.has_readonly_use[args[1].0 as usize] = true;
                    if is_byte_view_candidate(self.func, self.table, args[0]) {
                        self.poisoned[args[0].0 as usize] = true;
                    }
                    return true;
                }
                StandardOperation::SliceIsAscii
                    if args.len() == 1
                        && self
                            .func
                            .ty(args[0])
                            .is_some_and(|ty| is_immutable_byte_slice(self.table, ty)) =>
                {
                    self.has_readonly_use[args[0].0 as usize] = true;
                    return true;
                }
                StandardOperation::SliceContainsU8 if args.len() == 2 => {
                    let a0_slice = self
                        .func
                        .ty(args[0])
                        .is_some_and(|ty| is_immutable_byte_slice(self.table, ty));
                    let a1_slice = self
                        .func
                        .ty(args[1])
                        .is_some_and(|ty| is_immutable_byte_slice(self.table, ty));
                    let a0_byte_ref = self
                        .func
                        .ty(args[0])
                        .is_some_and(|ty| is_immutable_byte_ptr(self.table, ty));
                    let a1_byte_ref = self
                        .func
                        .ty(args[1])
                        .is_some_and(|ty| is_immutable_byte_ptr(self.table, ty));
                    let a0_u8 = self
                        .func
                        .ty(args[0])
                        .is_some_and(|ty| value::is_u8(self.table, ty));
                    if a0_slice {
                        self.has_readonly_use[args[0].0 as usize] = true;
                        if a1_byte_ref {
                            self.has_readonly_use[args[1].0 as usize] = true;
                        } else if is_byte_view_candidate(self.func, self.table, args[1]) {
                            self.poisoned[args[1].0 as usize] = true;
                        }
                        return true;
                    }
                    if a1_slice && (a0_byte_ref || a0_u8) {
                        self.has_readonly_use[args[1].0 as usize] = true;
                        if a0_byte_ref {
                            self.has_readonly_use[args[0].0 as usize] = true;
                        }
                        return true;
                    }
                }
                StandardOperation::SliceStartsWithU8
                    if is_byte_slice_array_eq_args(self.func, self.table, args) =>
                {
                    self.mark_readonly_target(args[0]);
                    self.mark_readonly_target(args[1]);
                    return true;
                }
                StandardOperation::SliceStartsWithU8 | StandardOperation::SliceEndsWithU8
                    if args.len() == 2
                        && self
                            .func
                            .ty(args[0])
                            .is_some_and(|ty| is_immutable_byte_slice(self.table, ty))
                        && self
                            .func
                            .ty(args[1])
                            .is_some_and(|ty| is_immutable_byte_slice(self.table, ty)) =>
                {
                    self.has_readonly_use[args[0].0 as usize] = true;
                    self.has_readonly_use[args[1].0 as usize] = true;
                    return true;
                }
                _ => {}
            }
        }
        let OpKind::Call {
            callee,
            semantic,
            args,
            ..
        } = &op.kind
        else {
            return false;
        };
        let allow_lazy = self.can_lazy_escape_call(op);
        if matches!(callee, RCallee::Direct { .. }) && !semantic.is_host() {
            let any_accepted = args.iter().enumerate().any(|(arg_idx, &arg)| {
                (self.call_accepts)(op, arg_idx).is_some()
                    && self
                        .func
                        .ty(arg)
                        .is_some_and(|ty| is_immutable_byte_slice(self.table, ty))
            });
            if !any_accepted && !allow_lazy {
                return false;
            }
            for (arg_idx, &arg) in args.iter().enumerate() {
                if is_byte_view_candidate(self.func, self.table, arg) {
                    let accepted = (self.call_accepts)(op, arg_idx).is_some()
                        && self
                            .func
                            .ty(arg)
                            .is_some_and(|ty| is_immutable_byte_slice(self.table, ty));
                    if accepted {
                        self.has_readonly_use[arg.0 as usize] = true;
                    } else if allow_lazy && self.can_lazy_escape_arg(callee, arg_idx, arg) {
                        self.lazy_escape_sites[arg.0 as usize].push(block_id);
                    } else {
                        self.poisoned[arg.0 as usize] = true;
                    }
                }
            }
            if res_kind.is_some() {
                self.poisoned[r] = true;
            }
            return true;
        }
        if allow_lazy {
            if let RCallee::Indirect { function, .. } = callee {
                if is_byte_view_candidate(self.func, self.table, *function) {
                    self.poisoned[function.0 as usize] = true;
                }
            }
            for (arg_idx, &arg) in args.iter().enumerate() {
                if is_byte_view_candidate(self.func, self.table, arg) {
                    if self.can_lazy_escape_arg(callee, arg_idx, arg) {
                        self.lazy_escape_sites[arg.0 as usize].push(block_id);
                    } else {
                        self.poisoned[arg.0 as usize] = true;
                    }
                }
            }
            if res_kind.is_some() {
                self.poisoned[r] = true;
            }
            return true;
        }
        false
    }

    fn union_term_edges(&mut self, term: &RTerm) {
        for (target, args) in term.edges() {
            let Some(target_blk) = self.func.blocks.get(target) else {
                for &arg in args {
                    if is_byte_view_candidate(self.func, self.table, arg) {
                        self.poisoned[arg.0 as usize] = true;
                    }
                }
                continue;
            };
            for (pos, &arg) in args.iter().enumerate() {
                let Some(&param) = target_blk.params.get(pos) else {
                    if is_byte_view_candidate(self.func, self.table, arg) {
                        self.poisoned[arg.0 as usize] = true;
                    }
                    continue;
                };
                self.connect_edge(arg, param);
            }
        }
        match term {
            RTerm::Switch { scrut, .. } => {
                if is_byte_view_candidate(self.func, self.table, *scrut) {
                    self.poisoned[scrut.0 as usize] = true;
                }
            }
            RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                if is_byte_view_candidate(self.func, self.table, *v) {
                    self.poisoned[v.0 as usize] = true;
                }
            }
            RTerm::Goto(..)
            | RTerm::Invoke { .. }
            | RTerm::Return(None)
            | RTerm::Throw(None)
            | RTerm::Unreachable => {}
        }
    }

    fn connect_edge(&mut self, arg: ValueId, param: ValueId) {
        let a = arg.0 as usize;
        let p = param.0 as usize;
        let ak = self.func.ty(arg).and_then(|ty| classify_ty(self.table, ty));
        let pk = self
            .func
            .ty(param)
            .and_then(|ty| classify_ty(self.table, ty));
        if ak.is_none() && pk.is_none() {
            return;
        }
        self.param_has_pred[p] = true;
        match (ak, pk) {
            (Some(ak), Some(pk)) if ak == pk => self.union_same_kind(a, p, ak),
            _ => {
                self.poisoned[a] = true;
                self.poisoned[p] = true;
            }
        }
    }

    fn collect_components(&mut self) -> BTreeMap<usize, Vec<usize>> {
        let mut comps: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, root) in self.roots.iter().enumerate() {
            if root.is_some() {
                comps.entry(self.uf.find(i)).or_default();
            }
        }
        if comps.is_empty() {
            return comps;
        }
        for i in 0..self.func.values.len() {
            let comp = self.uf.find(i);
            if let Some(members) = comps.get_mut(&comp) {
                members.push(i);
            }
        }
        comps
    }

    /// Propagates per-value base-slice provenance across both `Slice` and `ThinPtr` definitions
    /// so multi-root `VarSlice` components do not need a single component-wide base string when
    /// every `ThinPtr` traces back to a dominating non-inlined base slice or `&str`.
    fn propagate_base_slices(&mut self) {
        let n = self.func.values.len();
        let mut bs_state = vec![BaseSliceState::Unvisited; n];
        let orig_direct_bs = self.borrow_slice.clone();
        for block in &self.func.blocks {
            for &param in &block.params {
                if self
                    .func
                    .ty(param)
                    .and_then(|ty| classify_ty(self.table, ty))
                    == Some(ByteKind::Slice)
                {
                    bs_state[param.0 as usize] = BaseSliceState::Unique(param);
                }
            }
        }
        for (i, root) in self.roots.iter().enumerate() {
            match root {
                Some(ByteViewRoot {
                    base,
                    is_str_obj: false,
                    kind: ByteKind::Slice,
                    ..
                }) => {
                    let chosen = if *base == ValueId(i as u32)
                        || is_reusable_base_str(self.func, self.plan, *base).is_none()
                    {
                        ValueId(i as u32)
                    } else {
                        *base
                    };
                    bs_state[i] = BaseSliceState::Unique(chosen);
                }
                Some(_) => {
                    bs_state[i] = BaseSliceState::Unique(ValueId(i as u32));
                }
                None => {}
            }
        }

        let mut cell_bs = vec![BaseSliceState::Unvisited; self.func.cells.len()];
        loop {
            let mut changed = false;
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    changed |= self.propagate_base_slice_op(op, &mut bs_state, &mut cell_bs);
                }
                for (target, args) in block.term.edges() {
                    changed |= self.propagate_base_slice_edge(target, args, &mut bs_state);
                }
            }
            if !changed {
                break;
            }
        }

        for i in 0..n {
            if self
                .func
                .ty(ValueId(i as u32))
                .and_then(|ty| classify_ty(self.table, ty))
                != Some(ByteKind::ThinPtr)
            {
                continue;
            }
            // Preserve direct `BorrowView([Deref, Index])` slice when it is reusable, else
            // fall back to the peeled dominating ancestor slice `bs_state[i]`.
            let direct_ok = orig_direct_bs[i]
                .is_some_and(|bs| self.plan.is_none_or(|p| !p.inline.contains(&bs)));
            if !direct_ok {
                if let BaseSliceState::Unique(bs) = bs_state[i] {
                    self.borrow_slice[i] = Some(bs);
                }
            }
        }
    }

    fn propagate_base_slice_op(
        &self,
        op: &Op,
        bs_state: &mut [BaseSliceState],
        cell_bs: &mut [BaseSliceState],
    ) -> bool {
        if let OpKind::CellStore { cell, v } = &op.kind {
            let ci = cell.0 as usize;
            return self.cell_ok.get(ci).copied().unwrap_or(false)
                && cell_bs[ci].join(bs_state[v.0 as usize]);
        }
        let Some(res) = op.result else { return false };
        let r = res.0 as usize;
        let Some(rk) = self.func.ty(res).and_then(|ty| classify_ty(self.table, ty)) else {
            return false;
        };
        if self.roots[r].is_some() {
            return false;
        }
        match &op.kind {
            OpKind::Cast { v: src, from, .. } => {
                if is_immutable_str_ref(self.table, *from) {
                    bs_state[r].join_value(*src)
                } else if classify_ty(self.table, *from).is_some() {
                    let inc = bs_state[src.0 as usize];
                    bs_state[r].join(inc)
                } else {
                    false
                }
            }
            OpKind::CellLoad(cell) => {
                let ci = cell.0 as usize;
                self.cell_ok.get(ci).copied().unwrap_or(false) && bs_state[r].join(cell_bs[ci])
            }
            OpKind::Deref(ptr) => {
                if let Some(ci) = self.ref_to_cell[ptr.0 as usize] {
                    self.cell_ok.get(ci).copied().unwrap_or(false) && bs_state[r].join(cell_bs[ci])
                } else if let Some(src) = self.ref_to_val[ptr.0 as usize] {
                    if !self.ref_to_val_escaped[ptr.0 as usize] {
                        let inc = bs_state[src.0 as usize];
                        bs_state[r].join(inc)
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::SliceView { ptr: src, .. }
            | OpKind::Binary {
                op: BinaryOp::Offset,
                l: src,
                ..
            } => {
                let inc = bs_state[src.0 as usize];
                bs_state[r].join(inc)
            }
            OpKind::BorrowView {
                root: Root::Value(src),
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Value(src),
                path,
                mutable: false,
            } => {
                let valid_path = matches!(
                    path.as_slice(),
                    [Proj::Deref]
                        | [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }]
                        | [Proj::Deref, Proj::Subslice { .. }]
                );
                if valid_path
                    && self
                        .func
                        .ty(*src)
                        .and_then(|ty| classify_ty(self.table, ty))
                        .is_some()
                {
                    let inc = bs_state[src.0 as usize];
                    bs_state[r].join(inc)
                } else {
                    false
                }
            }
            OpKind::Intrinsic { name, args, .. }
                if matches!(
                    self.interns.str(*name),
                    Some(
                        "offset"
                            | "arith_offset"
                            | "slice_get_unchecked"
                            | "transmute"
                            | "transmute_unchecked"
                    )
                ) && !args.is_empty() =>
            {
                let src = args[0];
                if self
                    .func
                    .ty(src)
                    .and_then(|ty| classify_ty(self.table, ty))
                    .is_some()
                {
                    let inc = bs_state[src.0 as usize];
                    bs_state[r].join(inc)
                } else {
                    false
                }
            }
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } => {
                let src = if fields.len() == 2
                    && matches!(
                        self.table.get(*ty).map(|d| &d.kind),
                        Some(TypeKind::RawPointer { .. })
                    )
                    && rk == ByteKind::Slice
                {
                    Some(fields[0])
                } else if let Some((_, some_v, fidx, _, _)) =
                    direct_null_niche_byte_payload(self.table, *ty)
                {
                    (*variant == some_v)
                        .then(|| fields.get(fidx as usize).copied())
                        .flatten()
                } else {
                    transparent_aggregate_field(self.table, *ty, *active_field, fields)
                };
                if let Some(src) = src {
                    let inc = bs_state[src.0 as usize];
                    bs_state[r].join(inc)
                } else {
                    false
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let bty = self.func.ty(*base);
                let is_niche_ok = bty
                    .and_then(|t| direct_null_niche_byte_payload(self.table, t))
                    .is_some_and(|(_, some_v, fidx, _, _)| {
                        *variant == Some(some_v) && *field == fidx
                    });
                let is_trans_ok = bty
                    .and_then(|t| self.table.get(t))
                    .and_then(|d| d.js.transparent)
                    .is_some_and(|inner| inner.field.as_u32() == *field);
                if is_niche_ok || is_trans_ok {
                    let inc = bs_state[base.0 as usize];
                    return bs_state[r].join(inc);
                }
                if variant.is_none() {
                    if let Some(orig) =
                        self.agg_origin[base.0 as usize].or(self.agg_ref[base.0 as usize])
                    {
                        if !self.agg_escaped[orig] {
                            if let Some(&fval) = self.agg_fields[orig]
                                .as_ref()
                                .and_then(|fs| fs.get(*field as usize))
                            {
                                let inc = bs_state[fval.0 as usize];
                                return bs_state[r].join(inc);
                            }
                        }
                    }
                }
                false
            }
            _ => false,
        }
    }

    fn propagate_base_slice_edge(
        &self,
        target: RBlockId,
        args: &[ValueId],
        bs_state: &mut [BaseSliceState],
    ) -> bool {
        let Some(target_blk) = self.func.blocks.get(target) else {
            return false;
        };
        let mut changed = false;
        for (pos, &arg) in args.iter().enumerate() {
            let Some(&param) = target_blk.params.get(pos) else {
                continue;
            };
            let Some(pk) = self
                .func
                .ty(param)
                .and_then(|ty| classify_ty(self.table, ty))
            else {
                continue;
            };
            if pk == ByteKind::Slice {
                // A slice phi merging multiple roots is itself a dynamic VarSlice carrying
                // `{ buf, off, len }`, so downstream ThinPtrs can read `.buf` directly from
                // `param` (which is never in `plan.inline`).
                changed |= bs_state[param.0 as usize].join_value(param);
            } else {
                let inc = bs_state[arg.0 as usize];
                changed |= bs_state[param.0 as usize].join(inc);
            }
        }
        changed
    }

    fn materialize_byte_views(&mut self, comps: BTreeMap<usize, Vec<usize>>) -> ByteViewAnalysis {
        let mut var_slice_roots = BTreeSet::new();
        for (i, &is_seed) in self.var_slice_seed.iter().enumerate() {
            if is_seed {
                var_slice_roots.insert(self.slice_uf.find(i));
            }
        }

        let doms = Dominators::of(self.func);
        let mut cyclic_blocks: Option<Vec<bool>> = None;
        let mut out = BTreeMap::new();
        let mut lazy_mats = BTreeMap::new();

        for members in comps.into_values() {
            let mut disqualified = false;
            let mut comp_roots: BTreeMap<(ValueId, bool), Option<ValueId>> = BTreeMap::new();
            let mut root_blocks: Vec<RBlockId> = Vec::new();
            let mut needs_single_base = false;
            let mut has_var_slice = false;
            let mut has_param_root = false;
            let mut has_mut_raw = false;
            let mut has_readonly_use = false;
            let mut escape_sites: Vec<(RBlockId, ValueId)> = Vec::new();

            for &v in &members {
                if self.poisoned[v] {
                    disqualified = true;
                    break;
                }
                let ok_def =
                    self.valid_op_def[v] || (self.is_block_param[v] && self.param_has_pred[v]);
                if !ok_def {
                    disqualified = true;
                    break;
                }
                let Some(ty) = self.func.ty(ValueId(v as u32)) else {
                    disqualified = true;
                    break;
                };
                let Some(kind) = classify_ty(self.table, ty) else {
                    disqualified = true;
                    break;
                };
                if is_mutable_raw_ptr(self.table, ty) {
                    has_mut_raw = true;
                }
                if self.is_param_root[v] {
                    has_param_root = true;
                }
                if self.has_readonly_use[v] {
                    has_readonly_use = true;
                }
                for &esc_blk in &self.lazy_escape_sites[v] {
                    escape_sites.push((esc_blk, ValueId(v as u32)));
                }
                if let Some(root) = self.roots[v] {
                    if let Some(r_blk) = self.def_block[v] {
                        root_blocks.push(r_blk);
                    }
                    comp_roots
                        .entry((root.base, root.is_str_obj))
                        .and_modify(|prev| {
                            if *prev != root.seed_op {
                                *prev = None;
                            }
                        })
                        .or_insert(root.seed_op);
                }
                if kind == ByteKind::Slice && var_slice_roots.contains(&self.slice_uf.find(v)) {
                    has_var_slice = true;
                }
                if kind == ByteKind::ThinPtr && !self.thin_ptr_has_dominating_slice(&doms, v) {
                    needs_single_base = true;
                }
            }
            if disqualified {
                continue;
            }

            if has_var_slice && !needs_single_base {
                let all_roots_reusable = members.iter().all(|&v| {
                    let Some(root) = self.roots[v] else {
                        return true;
                    };
                    is_reusable_base_str(self.func, self.plan, root.base).is_some()
                        || (!root.is_str_obj
                            && root.kind == ByteKind::Slice
                            && is_reusable_base_str(self.func, self.plan, ValueId(v as u32))
                                .is_some())
                });
                if !all_roots_reusable {
                    continue;
                }
            }

            let single_base = self.find_single_base(&doms, &members, &comp_roots).map(
                |(value, is_string_obj)| ByteViewBase {
                    value,
                    is_string_obj,
                },
            );
            if needs_single_base && single_base.is_none() {
                continue;
            }

            let lazy_plan = if escape_sites.is_empty() {
                None
            } else {
                if has_param_root || has_mut_raw || !has_readonly_use || root_blocks.is_empty() {
                    continue;
                }
                let Some(base) = single_base
                    .filter(|b| !b.is_string_obj)
                    .or_else(|| self.find_lazy_root_base(&doms, &members, &comp_roots))
                else {
                    continue;
                };
                let Some(base_blk) = self.def_block[base.value.0 as usize] else {
                    continue;
                };
                let escaping_blocks: BTreeSet<RBlockId> =
                    escape_sites.iter().map(|&(b, _)| b).collect();
                if !root_blocks
                    .iter()
                    .all(|&r_blk| has_escape_free_return_path(self.func, r_blk, &escaping_blocks))
                {
                    continue;
                }
                let may_run_multiple_per_base_def = escape_sites.len() >= 2
                    || can_reach_without(self.func, escape_sites[0].0, escape_sites[0].0, base_blk);
                let strategy = if !may_run_multiple_per_base_def {
                    LazyMatStrategy::Direct
                } else {
                    let cyclic = cyclic_blocks.get_or_insert_with(|| {
                        crate::analysis::graph::cyclic_nodes(self.func.blocks.len(), |b| {
                            all_cfg_succs(self.func, b)
                        })
                    });
                    if cyclic.get(base_blk.0 as usize).copied().unwrap_or(true) {
                        LazyMatStrategy::CachedByKey
                    } else {
                        LazyMatStrategy::CachedOnce
                    }
                };
                Some(LazyByteViewMat { base, strategy })
            };

            for &v in &members {
                let kind = self
                    .func
                    .ty(ValueId(v as u32))
                    .and_then(|ty| classify_ty(self.table, ty))
                    .unwrap();
                let view = match kind {
                    ByteKind::Slice => {
                        if var_slice_roots.contains(&self.slice_uf.find(v)) {
                            ByteView::var_slice(single_base)
                        } else {
                            ByteView::full_slice(single_base)
                        }
                    }
                    ByteKind::ThinPtr => {
                        let source = match (single_base, self.borrow_slice[v]) {
                            (Some(base), Some(borrow_slice)) => {
                                ThinPtrSource::BaseAndSlice { base, borrow_slice }
                            }
                            (Some(base), None) => ThinPtrSource::Base(base),
                            (None, Some(borrow_slice)) => ThinPtrSource::BorrowSlice(borrow_slice),
                            (None, None) => unreachable!(
                                "ThinPtr without dominating slice requires single_base above"
                            ),
                        };
                        ByteView::thin_ptr(source)
                    }
                };
                out.insert(ValueId(v as u32), view);
            }

            if let Some(plan) = lazy_plan {
                for (_, esc_val) in escape_sites {
                    lazy_mats.insert(esc_val, plan);
                }
            }
        }

        ByteViewAnalysis {
            views: out,
            lazy_mats,
        }
    }

    fn thin_ptr_has_dominating_slice(&self, doms: &Dominators, v: usize) -> bool {
        self.borrow_slice[v].is_some_and(|bs| {
            is_reusable_base_str(self.func, self.plan, bs).is_some()
                && self.def_block[bs.0 as usize].is_some_and(|bs_blk| {
                    self.def_block[v].is_none_or(|d_blk| doms.dominates(bs_blk, d_blk))
                        && self.use_blocks[v]
                            .iter()
                            .all(|&u_blk| doms.dominates(bs_blk, u_blk))
                })
        })
    }

    fn find_single_base(
        &self,
        doms: &Dominators,
        members: &[usize],
        comp_roots: &BTreeMap<(ValueId, bool), Option<ValueId>>,
    ) -> Option<(ValueId, bool)> {
        if comp_roots.len() != 1 {
            return None;
        }
        let (&(raw_base, is_str_obj), _) = comp_roots.iter().next()?;
        let base = is_reusable_base_str(self.func, self.plan, raw_base)?;
        let base_blk = self.def_block[base.0 as usize]?;
        for &v in members {
            if let Some(d_blk) = self.def_block[v] {
                if !doms.dominates(base_blk, d_blk) {
                    return None;
                }
            }
            for &u_blk in &self.use_blocks[v] {
                if !doms.dominates(base_blk, u_blk) {
                    return None;
                }
            }
        }
        Some((base, is_str_obj))
    }

    /// Fallback dominating base for a lazily-escaped component whose raw `&str` producer (e.g. a
    /// `Call`) was inlined into a single non-inlined slice root `sole_root`: `sole_root` already
    /// holds the evaluated JS string (or `{ $b: s, $o, $l }` `VarSlice`) without re-running the
    /// inlined producer.
    fn find_lazy_root_base(
        &self,
        doms: &Dominators,
        members: &[usize],
        comp_roots: &BTreeMap<(ValueId, bool), Option<ValueId>>,
    ) -> Option<ByteViewBase> {
        if comp_roots.len() != 1 {
            return None;
        }
        let (&(_, is_str_obj), _) = comp_roots.iter().next()?;
        if is_str_obj {
            return None;
        }
        let mut root_iter = members.iter().filter_map(|&v| {
            self.roots[v]
                .filter(|r| !r.is_str_obj && r.kind == ByteKind::Slice)
                .map(|_| ValueId(v as u32))
        });
        let sole_root = root_iter.next()?;
        if root_iter.next().is_some() {
            return None;
        }
        if self.plan.is_some_and(|p| p.inline.contains(&sole_root)) {
            return None;
        }
        let base_blk = self.def_block[sole_root.0 as usize]?;
        for &v in members {
            if let Some(d_blk) = self.def_block[v] {
                if !doms.dominates(base_blk, d_blk) {
                    return None;
                }
            }
            for &u_blk in &self.use_blocks[v] {
                if !doms.dominates(base_blk, u_blk) {
                    return None;
                }
            }
        }
        Some(ByteViewBase {
            value: sole_root,
            is_string_obj: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::plan::NO_ORIGIN;
    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, OpKind, Proj, RTerm, Root, SwitchCase};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, ItemId, Signature,
        UnaryOp,
    };
    use mires_object::jir::types::{
        IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeId, TypeKind,
    };
    use mires_object::opts::Opts;

    const UNIT: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const U8: TypeId = TypeId(3);
    const USIZE: TypeId = TypeId(4);
    const ISIZE: TypeId = TypeId(5);
    const STR: TypeId = TypeId(6);
    const STR_REF: TypeId = TypeId(7);
    const SLICE_U8: TypeId = TypeId(8);
    const REF_SLICE_U8: TypeId = TypeId(9);
    const PTR_U8: TypeId = TypeId(10);
    const REF_U8: TypeId = TypeId(11);
    const PAIR: TypeId = TypeId(12);
    const I32: TypeId = TypeId(13);
    const PTR_I32: TypeId = TypeId(14);

    fn desc(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
        let sized = size > 0 || !matches!(kind, TypeKind::Str | TypeKind::Slice(_));
        let align = std::num::NonZeroU64::new(size.clamp(1, 4)).unwrap();
        let layout = if sized {
            LayoutFacts::sized(size, align)
        } else {
            LayoutFacts::unsized_layout(0, align)
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout,
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        }
    }

    fn int_desc(id: TypeId, signed: bool, bits: u32) -> TypeDescriptor {
        let width = mires_object::jir::types::IntWidth::from_bits(bits).unwrap();
        let mut d = desc(
            id,
            TypeKind::Integer { signed, width },
            u64::from(width.bytes()),
        );
        d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts { signed, width });
        d.js.byte_element = width == mires_object::jir::types::IntWidth::W8;
        d
    }

    fn ptr_desc(id: TypeId, pointee: TypeId, form: PointerForm, raw: bool) -> TypeDescriptor {
        let kind = if raw {
            TypeKind::RawPointer {
                pointee,
                mutable: false,
            }
        } else {
            TypeKind::Reference {
                pointee,
                mutable: false,
            }
        };
        let mut d = desc(id, kind, 4);
        d.js.shape = mires_object::jir::types::JsShape::Pointer(form);
        d
    }

    fn test_interns() -> Interns {
        let mut interns = Interns::new();
        interns.intern_type(desc(UNIT, TypeKind::Tuple(Vec::new()), 0));
        interns.intern_type(desc(BOOL, TypeKind::Bool, 1));
        interns.intern_type(int_desc(U8, false, 8));
        interns.intern_type(int_desc(USIZE, false, 32));
        interns.intern_type(int_desc(ISIZE, true, 32));
        interns.intern_type(int_desc(I32, true, 32));
        interns.intern_type(desc(STR, TypeKind::Str, 0));
        interns.intern_type(ptr_desc(STR_REF, STR, PointerForm::Str, false));
        interns.intern_type(desc(SLICE_U8, TypeKind::Slice(U8), 0));
        interns.intern_type(ptr_desc(
            REF_SLICE_U8,
            SLICE_U8,
            PointerForm::FatSlice,
            false,
        ));
        interns.intern_type(ptr_desc(PTR_U8, U8, PointerForm::Slot, true));
        interns.intern_type(ptr_desc(REF_U8, U8, PointerForm::Slot, false));
        interns.intern_type(ptr_desc(PTR_I32, I32, PointerForm::Slot, true));
        interns.intern_type(desc(PAIR, TypeKind::Tuple(vec![PTR_U8, USIZE]), 8));
        interns
    }

    fn sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                spread: None,
                caller_location: false,
                inline: mires_object::jir::semantic::InlineHint::None,
            },
            arguments,
            result,
        }
    }

    fn dummy_item(n: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: n,
            },
            instantiation: n as u128,
        }
    }

    fn run_analyze(interns: &Interns, func: &Func) -> BTreeMap<ValueId, ByteView> {
        let plan =
            crate::lower::fuse::plan_raw(func, None, &interns.types, interns, &Opts::default());
        analyze(func, &plan, &interns.types, interns)
    }

    #[test]
    fn byte_view_slice_across_goto_loop_and_subslice() {
        let interns = test_interns();
        let mut b = FuncBuilder::new(dummy_item(1), sig(vec![STR_REF, USIZE], U8));
        let s = b.param(STR_REF, NO_ORIGIN);
        let idx = b.param(USIZE, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;
        let bytes = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: s,
                from: STR_REF,
                to: REF_SLICE_U8,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        let sub = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(bytes),
                path: vec![
                    Proj::Deref,
                    Proj::Subslice {
                        from: 1,
                        to: 0,
                        from_end: true,
                    },
                ],
                mutable: false,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        let hdr = b.block();
        let lp = b.block_param(hdr, REF_SLICE_U8, NO_ORIGIN);
        b.terminate(e, RTerm::Goto(BlockTarget::new(hdr, vec![sub])));
        let elem_ref = b.op(
            hdr,
            OpKind::BorrowView {
                root: Root::Value(lp),
                path: vec![Proj::Deref, Proj::Index(idx)],
                mutable: false,
            },
            REF_U8,
            NO_ORIGIN,
        );
        let ch = b.op(hdr, OpKind::Deref(elem_ref), U8, NO_ORIGIN);
        b.terminate(hdr, RTerm::Return(Some(ch)));
        let func = b.finish();

        let map = run_analyze(&interns, &func);
        assert_eq!(map[&bytes].mode(), ByteViewMode::FullSlice);
        assert_eq!(map[&sub].mode(), ByteViewMode::VarSlice);
        assert_eq!(map[&lp].mode(), ByteViewMode::VarSlice);
        assert_eq!(map[&elem_ref].mode(), ByteViewMode::ThinPtr);
        assert_eq!(map[&elem_ref].borrow_slice(), Some(lp));
        assert_eq!(map[&bytes].base_str(), Some(s));

        // Merging full-slice and subslice into the same block param promotes all to VarSlice.
        let mut bm = FuncBuilder::new(dummy_item(10), sig(vec![STR_REF, BOOL, USIZE], U8));
        let sm = bm.param(STR_REF, NO_ORIGIN);
        let flag = bm.param(BOOL, NO_ORIGIN);
        let idxm = bm.param(USIZE, NO_ORIGIN);
        let em = FuncBuilder::ENTRY;
        let fullm = bm.op(
            em,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: sm,
                from: STR_REF,
                to: REF_SLICE_U8,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        let subm = bm.op(
            em,
            OpKind::BorrowView {
                root: Root::Value(fullm),
                path: vec![
                    Proj::Deref,
                    Proj::Subslice {
                        from: 1,
                        to: 0,
                        from_end: true,
                    },
                ],
                mutable: false,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        let hdrm = bm.block();
        let lpm = bm.block_param(hdrm, REF_SLICE_U8, NO_ORIGIN);
        bm.terminate(
            em,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(0, BlockTarget::new(hdrm, vec![fullm]))],
                default: BlockTarget::new(hdrm, vec![subm]),
            },
        );
        let eref = bm.op(
            hdrm,
            OpKind::BorrowView {
                root: Root::Value(lpm),
                path: vec![Proj::Deref, Proj::Index(idxm)],
                mutable: false,
            },
            REF_U8,
            NO_ORIGIN,
        );
        let chm = bm.op(hdrm, OpKind::Deref(eref), U8, NO_ORIGIN);
        bm.terminate(hdrm, RTerm::Return(Some(chm)));
        let mfunc = bm.finish();
        let mmap = run_analyze(&interns, &mfunc);
        assert_eq!(mmap[&fullm].mode(), ByteViewMode::VarSlice);
        assert_eq!(mmap[&subm].mode(), ByteViewMode::VarSlice);
        assert_eq!(mmap[&lpm].mode(), ByteViewMode::VarSlice);
    }

    #[test]
    fn byte_view_raw_pointer_loop_compare_and_diff() {
        let mut interns = test_interns();
        let ptr_offset_from = interns.intern_str("ptr_offset_from");
        let mut b = FuncBuilder::new(dummy_item(2), sig(vec![STR_REF], ISIZE));
        let s = b.param(STR_REF, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;
        let bytes = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: s,
                from: STR_REF,
                to: REF_SLICE_U8,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        let len = b.op(
            e,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: bytes,
                ty: REF_SLICE_U8,
            },
            USIZE,
            NO_ORIGIN,
        );
        let start = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: bytes,
                from: REF_SLICE_U8,
                to: PTR_U8,
            },
            PTR_U8,
            NO_ORIGIN,
        );
        let end = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: start,
                r: len,
                ty: PTR_U8,
            },
            PTR_U8,
            NO_ORIGIN,
        );
        let hdr = b.block();
        let cur = b.block_param(hdr, PTR_U8, NO_ORIGIN);
        b.terminate(e, RTerm::Goto(BlockTarget::new(hdr, vec![start])));
        let cond = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: cur,
                r: end,
                ty: PTR_U8,
            },
            BOOL,
            NO_ORIGIN,
        );
        let step_blk = b.block();
        let exit_blk = b.block();
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit_blk)],
                default: BlockTarget::bare(step_blk),
            },
        );
        let _val = b.op(step_blk, OpKind::Deref(cur), U8, NO_ORIGIN);
        let one = b.op(
            step_blk,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            ISIZE,
            NO_ORIGIN,
        );
        let next = b.op(
            step_blk,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: cur,
                r: one,
                ty: PTR_U8,
            },
            PTR_U8,
            NO_ORIGIN,
        );
        b.terminate(step_blk, RTerm::Goto(BlockTarget::new(hdr, vec![next])));
        let diff = b.op(
            exit_blk,
            OpKind::Intrinsic {
                name: ptr_offset_from,
                types: vec![U8],
                fallback: None,
                args: vec![cur, start],
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            ISIZE,
            NO_ORIGIN,
        );
        b.terminate(exit_blk, RTerm::Return(Some(diff)));
        let func = b.finish();

        let map = run_analyze(&interns, &func);
        for v in [bytes, start, end, cur, next] {
            assert_eq!(map[&v].base_str(), Some(s), "missing base_str for {v:?}");
        }
        assert_eq!(map[&bytes].mode(), ByteViewMode::FullSlice);
        assert_eq!(map[&cur].mode(), ByteViewMode::ThinPtr);
    }

    #[test]
    fn byte_view_fails_closed_on_escapes_and_mixed_bases() {
        let mut interns = test_interns();
        let cmp_bytes = interns.intern_str("compare_bytes");
        let unknown_fn = interns.intern_str("other_fn");

        // 1. Escape to call poisons the whole component.
        {
            let mut b = FuncBuilder::new(dummy_item(3), sig(vec![STR_REF], PTR_U8));
            let s = b.param(STR_REF, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let ptr = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: bytes,
                    from: REF_SLICE_U8,
                    to: PTR_U8,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let _ = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dummy_item(99),
                        link_name: unknown_fn,
                    },
                    args: vec![bytes],
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                UNIT,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(ptr)));
            let func = b.finish();
            assert!(run_analyze(&interns, &func).is_empty());
        }

        // 2. Expose provenance (`as usize`) poisons the whole component.
        {
            let mut b = FuncBuilder::new(dummy_item(4), sig(vec![STR_REF], USIZE));
            let s = b.param(STR_REF, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let ptr = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: bytes,
                    from: REF_SLICE_U8,
                    to: PTR_U8,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let addr = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ptr,
                    from: PTR_U8,
                    to: USIZE,
                },
                USIZE,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(addr)));
            let func = b.finish();
            assert!(run_analyze(&interns, &func).is_empty());
        }

        // 3. `compare_bytes` intrinsic on immutable byte-view pointers is admitted (lowers to
        // `bstr_cmp_range` / `bstr_cmp_ptr` / `ptr_cmp_bstr` without unioning operands).
        {
            let mut b = FuncBuilder::new(dummy_item(5), sig(vec![STR_REF], I32));
            let s = b.param(STR_REF, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let ptr = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: bytes,
                    from: REF_SLICE_U8,
                    to: PTR_U8,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let zero = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                USIZE,
                NO_ORIGIN,
            );
            let cmp = b.op(
                e,
                OpKind::Intrinsic {
                    name: cmp_bytes,
                    types: Vec::new(),
                    fallback: None,
                    args: vec![ptr, ptr, zero],
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                },
                I32,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(cmp)));
            let func = b.finish();
            let views = run_analyze(&interns, &func);
            assert_eq!(
                views.get(&bytes).map(|v| v.mode()),
                Some(ByteViewMode::FullSlice)
            );
            assert_eq!(
                views.get(&ptr).map(|v| v.mode()),
                Some(ByteViewMode::ThinPtr)
            );
        }

        // 4. Comparing thin pointers from different `base_str`s poisons both.
        {
            let mut b = FuncBuilder::new(dummy_item(6), sig(vec![STR_REF, STR_REF], BOOL));
            let s1 = b.param(STR_REF, NO_ORIGIN);
            let s2 = b.param(STR_REF, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let b1 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s1,
                    from: STR_REF,
                    to: PTR_U8,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let b2 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s2,
                    from: STR_REF,
                    to: PTR_U8,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let eq = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: b1,
                    r: b2,
                    ty: PTR_U8,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(eq)));
            let func = b.finish();
            assert!(run_analyze(&interns, &func).is_empty());
        }

        // 5. Casting `*const u8` -> `*const i32` and dereferencing poisons component.
        {
            let mut b = FuncBuilder::new(dummy_item(7), sig(vec![STR_REF], I32));
            let s = b.param(STR_REF, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let p_u8 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: STR_REF,
                    to: PTR_U8,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let p_i32 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: p_u8,
                    from: PTR_U8,
                    to: PTR_I32,
                },
                PTR_I32,
                NO_ORIGIN,
            );
            let val = b.op(e, OpKind::Deref(p_i32), I32, NO_ORIGIN);
            b.terminate(e, RTerm::Return(Some(val)));
            let func = b.finish();
            assert!(run_analyze(&interns, &func).is_empty());
        }
    }

    fn lower_test_func(interns: &Interns, name: &str, func: &Func, plan: &Plan) -> String {
        lower_test_func_with_repr(interns, name, func, plan, crate::lower::StrWireRepr::Bytes)
    }

    fn lower_test_func_with_repr(
        interns: &Interns,
        name: &str,
        func: &Func,
        plan: &Plan,
        str_repr: crate::lower::StrWireRepr,
    ) -> String {
        use mires_object::index_vec::IndexVec;
        use mires_object::item::JsName;
        use mires_object::jir::semantic::{Body, BodySemantic, FnBody};
        use mires_object::jir::summary::ItemSummary;

        let structured = crate::lower::structure::structure_raw(func, plan, &interns.types)
            .expect("structure test func");
        let opts = Opts::default();
        let js_name = JsName::new(name.to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), None);
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let _plans_1 = crate::lower::WholeProgramPlans {
            items: super::super::host::EMPTY_ITEMS,
            drop_glue: super::super::host::EMPTY_DROP_GLUE,
            vtables: &super::super::unsize::EMPTY_VTABLES,
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = crate::lower::LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr,
            origin_object: None,
            plans: &_plans_1,
            ascii: None,
        };
        let lowered = super::super::function::lower_raw(
            &input,
            func,
            plan,
            structured.region,
            crate::lower::LoweringPhase::SizeProbe,
        )
        .expect("lower test func");
        mires_jsast::jsast::stmt_to_string(&lowered.decl)
    }

    #[test]
    fn offset_intrinsic_with_ptr_type_arg_stays_in_byte_view() {
        const PTR_MUT_U8: TypeId = TypeId(15);

        let mut interns = test_interns();
        let mut ptr_mut_u8 = desc(
            PTR_MUT_U8,
            TypeKind::RawPointer {
                pointee: U8,
                mutable: true,
            },
            4,
        );
        ptr_mut_u8.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(ptr_mut_u8);
        let offset_sym = interns.intern_str("offset");
        let arith_offset_sym = interns.intern_str("arith_offset");

        // Rust 2024 `offset<*const u8, usize>` (+delta) followed by `offset<*mut u8, isize>` (-1).
        let mut b = FuncBuilder::new(dummy_item(101), sig(vec![STR_REF, USIZE], U8));
        let s = b.param(STR_REF, NO_ORIGIN);
        let delta = b.param(USIZE, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;
        let bytes = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: s,
                from: STR_REF,
                to: REF_SLICE_U8,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        let start = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: bytes,
                from: REF_SLICE_U8,
                to: PTR_U8,
            },
            PTR_U8,
            NO_ORIGIN,
        );
        let fwd = b.op(
            e,
            OpKind::Intrinsic {
                name: offset_sym,
                types: vec![PTR_U8, USIZE],
                fallback: None,
                args: vec![start, delta],
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            PTR_U8,
            NO_ORIGIN,
        );
        let neg_one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: u32::MAX as u128,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            ISIZE,
            NO_ORIGIN,
        );
        let back = b.op(
            e,
            OpKind::Intrinsic {
                name: offset_sym,
                types: vec![PTR_MUT_U8, ISIZE],
                fallback: None,
                args: vec![fwd, neg_one],
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            PTR_U8,
            NO_ORIGIN,
        );
        let byte = b.op(e, OpKind::Deref(back), U8, NO_ORIGIN);
        b.terminate(e, RTerm::Return(Some(byte)));
        let func = b.finish();

        let plan =
            crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
        let map = analyze(&func, &plan, &interns.types, &interns);
        for v in [bytes, start, fwd, back] {
            assert_eq!(map[&v].base_str(), Some(s), "missing base_str for {v:?}");
        }
        assert_eq!(map[&fwd].mode(), ByteViewMode::ThinPtr);
        assert_eq!(map[&back].mode(), ByteViewMode::ThinPtr);

        let js = lower_test_func(&interns, "offset_ptr_ty", &func, &plan);
        assert!(
            js.contains(".charCodeAt("),
            "expected charCodeAt in byte-view lowering:\n{js}"
        );
        assert!(
            !js.contains("bstr_bytes"),
            "byte-view offset must not materialize bstr_bytes:\n{js}"
        );

        let script = format!(
            "{js}\n\
             if (offset_ptr_ty('abcdef', 3) !== 'c'.charCodeAt(0)) throw new Error('bad byte');\n\
             if (offset_ptr_ty('abcdef', 1) !== 'a'.charCodeAt(0)) throw new Error('bad zero byte');\n\
             console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");

        // `arith_offset` still requires `types[0]` to be `u8` (rejects pointer type arg).
        let mut ba = FuncBuilder::new(dummy_item(102), sig(vec![STR_REF, ISIZE], U8));
        let sa = ba.param(STR_REF, NO_ORIGIN);
        let da = ba.param(ISIZE, NO_ORIGIN);
        let ea = FuncBuilder::ENTRY;
        let ba_bytes = ba.op(
            ea,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: sa,
                from: STR_REF,
                to: REF_SLICE_U8,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        let ba_ptr = ba.op(
            ea,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: ba_bytes,
                from: REF_SLICE_U8,
                to: PTR_U8,
            },
            PTR_U8,
            NO_ORIGIN,
        );
        let ba_off = ba.op(
            ea,
            OpKind::Intrinsic {
                name: arith_offset_sym,
                types: vec![PTR_U8],
                fallback: None,
                args: vec![ba_ptr, da],
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            PTR_U8,
            NO_ORIGIN,
        );
        let ba_ch = ba.op(ea, OpKind::Deref(ba_off), U8, NO_ORIGIN);
        ba.terminate(ea, RTerm::Return(Some(ba_ch)));
        let fa = ba.finish();
        assert!(
            run_analyze(&interns, &fa).is_empty(),
            "arith_offset<*const u8> must not match u8-only arith_offset arm"
        );
    }

    #[test]
    fn non_inlined_slice_root_over_inlined_deref_uses_borrow_slice() {
        const SLICE_STR_REF: TypeId = TypeId(16);
        const REF_SLICE_STR_REF: TypeId = TypeId(17);
        const REF_STR_REF: TypeId = TypeId(18);

        let mut interns = test_interns();
        interns.intern_type(desc(SLICE_STR_REF, TypeKind::Slice(STR_REF), 0));
        interns.intern_type(ptr_desc(
            REF_SLICE_STR_REF,
            SLICE_STR_REF,
            PointerForm::FatSlice,
            false,
        ));
        interns.intern_type(ptr_desc(REF_STR_REF, STR_REF, PointerForm::Slot, false));
        let offset_sym = interns.intern_str("offset");

        // 1. Materialized `f` (2 uses: `len` and `as_ptr`) over inlined `probe = Deref(D[u])`:
        //    succeeds with `FullSlice { base: None }` and `ThinPtrSource::BorrowSlice(f)`.
        {
            let mut b = FuncBuilder::new(dummy_item(201), sig(vec![REF_SLICE_STR_REF, USIZE], U8));
            let slices = b.param(REF_SLICE_STR_REF, NO_ORIGIN);
            let u = b.param(USIZE, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let elem_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(slices),
                    path: vec![Proj::Deref, Proj::Index(u)],
                    mutable: false,
                },
                REF_STR_REF,
                NO_ORIGIN,
            );
            let probe = b.op(e, OpKind::Deref(elem_ptr), STR_REF, NO_ORIGIN);
            let f = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: probe,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: f,
                    ty: REF_SLICE_U8,
                },
                USIZE,
                NO_ORIGIN,
            );
            let p0 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: f,
                    from: REF_SLICE_U8,
                    to: PTR_U8,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let hdr = b.block();
            let cur = b.block_param(hdr, PTR_U8, NO_ORIGIN);
            let acc = b.block_param(hdr, U8, NO_ORIGIN);
            let end = b.op(
                e,
                OpKind::Intrinsic {
                    name: offset_sym,
                    types: vec![PTR_U8, USIZE],
                    fallback: None,
                    args: vec![p0, len],
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let zero = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W8,
                }),
                U8,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Goto(BlockTarget::new(hdr, vec![p0, zero])));
            let cond = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: cur,
                    r: end,
                    ty: PTR_U8,
                },
                BOOL,
                NO_ORIGIN,
            );
            let step = b.block();
            let exit = b.block();
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(step),
                },
            );
            let ch = b.op(step, OpKind::Deref(cur), U8, NO_ORIGIN);
            let next_acc = b.op(
                step,
                OpKind::Binary {
                    op: BinaryOp::BitXor,
                    l: acc,
                    r: ch,
                    ty: U8,
                },
                U8,
                NO_ORIGIN,
            );
            let one = b.op(
                step,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                USIZE,
                NO_ORIGIN,
            );
            let next_cur = b.op(
                step,
                OpKind::Intrinsic {
                    name: offset_sym,
                    types: vec![PTR_U8, USIZE],
                    fallback: None,
                    args: vec![cur, one],
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            b.terminate(
                step,
                RTerm::Goto(BlockTarget::new(hdr, vec![next_cur, next_acc])),
            );
            b.terminate(exit, RTerm::Return(Some(acc)));
            let func = b.finish();

            let plan = crate::lower::fuse::plan_raw(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
            );
            assert!(
                plan.inline.contains(&probe),
                "expected probe Deref to be inlined"
            );
            assert!(
                !plan.inline.contains(&f),
                "expected multi-use byte slice root `f` to be materialized"
            );
            let map = analyze(&func, &plan, &interns.types, &interns);
            assert_eq!(map[&f], ByteView::full_slice(None));
            assert_eq!(map[&p0], ByteView::thin_ptr(ThinPtrSource::BorrowSlice(f)));
            assert_eq!(map[&cur], ByteView::thin_ptr(ThinPtrSource::BorrowSlice(f)));

            let js = lower_test_func(&interns, "xor_probe", &func, &plan);
            assert!(
                js.contains(".charCodeAt("),
                "expected charCodeAt over materialized slice root:\n{js}"
            );
            assert!(
                !js.contains("bstr_bytes"),
                "must not fall back to bstr_bytes:\n{js}"
            );
            assert_eq!(
                js.matches(".$b[").count(),
                1,
                "slice element load must execute once outside the loop:\n{js}"
            );
        }

        // 2. Single-use inlined `f` over inlined `probe`: fails closed without duplicating load.
        {
            let mut b = FuncBuilder::new(dummy_item(202), sig(vec![REF_SLICE_STR_REF, USIZE], U8));
            let slices = b.param(REF_SLICE_STR_REF, NO_ORIGIN);
            let u = b.param(USIZE, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let elem_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(slices),
                    path: vec![Proj::Deref, Proj::Index(u)],
                    mutable: false,
                },
                REF_STR_REF,
                NO_ORIGIN,
            );
            let probe = b.op(e, OpKind::Deref(elem_ptr), STR_REF, NO_ORIGIN);
            let f = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: probe,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let p0 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: f,
                    from: REF_SLICE_U8,
                    to: PTR_U8,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let ch = b.op(e, OpKind::Deref(p0), U8, NO_ORIGIN);
            b.terminate(e, RTerm::Return(Some(ch)));
            let func = b.finish();

            let plan = crate::lower::fuse::plan_raw(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
            );
            assert!(plan.inline.contains(&probe), "probe should be inlined");
            assert!(plan.inline.contains(&f), "1-use `f` should be inlined");
            assert!(
                analyze(&func, &plan, &interns.types, &interns).is_empty(),
                "1-use inlined `f` over inlined `probe` must fail closed"
            );
        }
    }

    #[test]
    fn materialized_var_slice_root_over_inlined_deref_binds_temp() {
        const SLICE_STR_REF: TypeId = TypeId(16);
        const REF_SLICE_STR_REF: TypeId = TypeId(17);
        const REF_STR_REF: TypeId = TypeId(18);

        let mut interns = test_interns();
        interns.intern_type(desc(SLICE_STR_REF, TypeKind::Slice(STR_REF), 0));
        interns.intern_type(ptr_desc(
            REF_SLICE_STR_REF,
            SLICE_STR_REF,
            PointerForm::FatSlice,
            false,
        ));
        interns.intern_type(ptr_desc(REF_STR_REF, STR_REF, PointerForm::Slot, false));

        // Materialized `VarSlice` root `f` over inlined `probe`: binds a temp so `D[u]`
        // is evaluated strictly once (never cloned for `.length`).
        let mut b = FuncBuilder::new(
            dummy_item(203),
            sig(vec![REF_SLICE_STR_REF, USIZE, BOOL], U8),
        );
        let slices = b.param(REF_SLICE_STR_REF, NO_ORIGIN);
        let u = b.param(USIZE, NO_ORIGIN);
        let flag = b.param(BOOL, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;
        let elem_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(slices),
                path: vec![Proj::Deref, Proj::Index(u)],
                mutable: false,
            },
            REF_STR_REF,
            NO_ORIGIN,
        );
        let probe = b.op(e, OpKind::Deref(elem_ptr), STR_REF, NO_ORIGIN);
        let f = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: probe,
                from: STR_REF,
                to: REF_SLICE_U8,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        let sub = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(f),
                path: vec![
                    Proj::Deref,
                    Proj::Subslice {
                        from: 1,
                        to: 0,
                        from_end: true,
                    },
                ],
                mutable: false,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        let join = b.block();
        let chosen = b.block_param(join, REF_SLICE_U8, NO_ORIGIN);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(0, BlockTarget::new(join, vec![f]))],
                default: BlockTarget::new(join, vec![sub]),
            },
        );
        let zero = b.op(
            join,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let elem = b.op(
            join,
            OpKind::BorrowView {
                root: Root::Value(chosen),
                path: vec![Proj::Deref, Proj::Index(zero)],
                mutable: false,
            },
            REF_U8,
            NO_ORIGIN,
        );
        let ch = b.op(join, OpKind::Deref(elem), U8, NO_ORIGIN);
        b.terminate(join, RTerm::Return(Some(ch)));
        let func = b.finish();

        let plan =
            crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
        assert!(plan.inline.contains(&probe), "probe should be inlined");
        assert!(
            !plan.inline.contains(&f),
            "multi-use `f` should be materialized"
        );
        let map = analyze(&func, &plan, &interns.types, &interns);
        assert_eq!(map[&f], ByteView::var_slice(None));
        assert_eq!(map[&chosen], ByteView::var_slice(None));
        assert_eq!(
            map[&elem],
            ByteView::thin_ptr(ThinPtrSource::BorrowSlice(chosen))
        );

        let js = lower_test_func(&interns, "varslice_probe", &func, &plan);
        assert!(
            js.contains(".charCodeAt("),
            "expected charCodeAt in VarSlice lowering:\n{js}"
        );
        assert!(
            !js.contains("bstr_bytes"),
            "VarSlice over materialized root must not emit bstr_bytes:\n{js}"
        );
        assert_eq!(
            js.matches(".$b[").count(),
            1,
            "VarSlice construction must evaluate non-duplicable probe once via temp:\n{js}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end nested Zip<Iter, Iter> byte-view fixture testing positive lowering, Node execution, and fail-closed escape"
    )]
    fn nested_zip_byte_iter_aggregates_stay_in_byte_view() {
        use mires_object::jir::types::{FieldDescriptor, FieldKey};

        const ITER_U8: TypeId = TypeId(20);
        const ZIP_ITER: TypeId = TypeId(21);

        let mut interns = test_interns();
        let f_ptr = interns.intern_str("ptr");
        let f_end = interns.intern_str("end");
        let f_a = interns.intern_str("a");
        let f_b = interns.intern_str("b");
        let f_index = interns.intern_str("index");
        let f_len = interns.intern_str("len");
        let s_iter = interns.intern_str("ByteIter");
        let s_zip = interns.intern_str("ZipByteIter");
        let offset_sym = interns.intern_str("offset");

        let iter_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(f_ptr),
                ty: PTR_U8,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_end),
                ty: PTR_U8,
                offset: 4,
            },
        ];
        let mut iter_desc = desc(
            ITER_U8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 20,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_iter,
                    fields: mires_object::index_vec::IndexVec::from(iter_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
        );
        iter_desc.js.is_indirect = true;
        interns.intern_type(iter_desc);

        let zip_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(f_a),
                ty: ITER_U8,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_b),
                ty: ITER_U8,
                offset: 8,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_index),
                ty: USIZE,
                offset: 16,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_len),
                ty: USIZE,
                offset: 20,
            },
        ];
        let mut zip_desc = desc(
            ZIP_ITER,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 21,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_zip,
                    fields: mires_object::index_vec::IndexVec::from(zip_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            24,
        );
        zip_desc.js.is_indirect = true;
        interns.intern_type(zip_desc);

        // 1. Positive: two `&str`s -> `ByteIter` aggregates -> outer `ZipByteIter` aggregate ->
        //    unpacked in loop reading both via `offset` + `Deref` (with `CastKind::Subtype` and
        //    `DropGlue::None`).
        {
            let mut b = FuncBuilder::new(dummy_item(210), sig(vec![STR_REF, STR_REF], U8));
            let s1 = b.param(STR_REF, NO_ORIGIN);
            let s2 = b.param(STR_REF, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;

            let b1_raw = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s1,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let b1 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: b1_raw,
                    from: REF_SLICE_U8,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let b2 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s2,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let len1 = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: b1,
                    ty: REF_SLICE_U8,
                },
                USIZE,
                NO_ORIGIN,
            );
            let len2 = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: b2,
                    ty: REF_SLICE_U8,
                },
                USIZE,
                NO_ORIGIN,
            );
            let p1 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: b1,
                    from: REF_SLICE_U8,
                    to: PTR_U8,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let p2 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: b2,
                    from: REF_SLICE_U8,
                    to: PTR_U8,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let e1 = b.op(
                e,
                OpKind::Intrinsic {
                    name: offset_sym,
                    types: vec![PTR_U8, USIZE],
                    fallback: None,
                    args: vec![p1, len1],
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let e2 = b.op(
                e,
                OpKind::Intrinsic {
                    name: offset_sym,
                    types: vec![PTR_U8, USIZE],
                    fallback: None,
                    args: vec![p2, len2],
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let iter_a = b.op(
                e,
                OpKind::Aggregate {
                    ty: ITER_U8,
                    variant: 0,
                    active_field: None,
                    fields: vec![p1, e1],
                },
                ITER_U8,
                NO_ORIGIN,
            );
            let iter_a_moved = b.op(e, OpKind::Move(iter_a), ITER_U8, NO_ORIGIN);
            let iter_b = b.op(
                e,
                OpKind::Aggregate {
                    ty: ITER_U8,
                    variant: 0,
                    active_field: None,
                    fields: vec![p2, e2],
                },
                ITER_U8,
                NO_ORIGIN,
            );
            let zero_u = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                USIZE,
                NO_ORIGIN,
            );
            let zip = b.op(
                e,
                OpKind::Aggregate {
                    ty: ZIP_ITER,
                    variant: 0,
                    active_field: None,
                    fields: vec![iter_a_moved, iter_b, zero_u, len1],
                },
                ZIP_ITER,
                NO_ORIGIN,
            );
            let za = b.op(
                e,
                OpKind::Field {
                    base: zip,
                    variant: None,
                    field: 0,
                },
                ITER_U8,
                NO_ORIGIN,
            );
            let zb = b.op(
                e,
                OpKind::Field {
                    base: zip,
                    variant: None,
                    field: 1,
                },
                ITER_U8,
                NO_ORIGIN,
            );
            let pa0 = b.op(
                e,
                OpKind::Field {
                    base: za,
                    variant: None,
                    field: 0,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let ea0 = b.op(
                e,
                OpKind::Field {
                    base: za,
                    variant: None,
                    field: 1,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let pb0 = b.op(
                e,
                OpKind::Field {
                    base: zb,
                    variant: None,
                    field: 0,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let eb0 = b.op(
                e,
                OpKind::Field {
                    base: zb,
                    variant: None,
                    field: 1,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            b.effect(
                e,
                OpKind::Drop {
                    root: Root::Value(b1),
                    path: Vec::new(),
                    glue: DropGlue::None,
                },
                NO_ORIGIN,
            );
            b.effect(
                e,
                OpKind::Drop {
                    root: Root::Value(zip),
                    path: Vec::new(),
                    glue: DropGlue::None,
                },
                NO_ORIGIN,
            );
            let zero_b = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W8,
                }),
                U8,
                NO_ORIGIN,
            );

            let hdr = b.block();
            let cur_a = b.block_param(hdr, PTR_U8, NO_ORIGIN);
            let cur_b = b.block_param(hdr, PTR_U8, NO_ORIGIN);
            let acc = b.block_param(hdr, U8, NO_ORIGIN);
            b.terminate(
                e,
                RTerm::Goto(BlockTarget::new(hdr, vec![pa0, pb0, zero_b])),
            );

            let cond_a = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: cur_a,
                    r: ea0,
                    ty: PTR_U8,
                },
                BOOL,
                NO_ORIGIN,
            );
            let chk_b = b.block();
            let step = b.block();
            let exit = b.block();
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond_a,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(chk_b),
                },
            );
            let cond_b = b.op(
                chk_b,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: cur_b,
                    r: eb0,
                    ty: PTR_U8,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                chk_b,
                RTerm::Switch {
                    scrut: cond_b,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(step),
                },
            );

            let ch_a = b.op(step, OpKind::Deref(cur_a), U8, NO_ORIGIN);
            let ch_b = b.op(step, OpKind::Deref(cur_b), U8, NO_ORIGIN);
            let diff = b.op(
                step,
                OpKind::Binary {
                    op: BinaryOp::BitXor,
                    l: ch_a,
                    r: ch_b,
                    ty: U8,
                },
                U8,
                NO_ORIGIN,
            );
            let next_acc = b.op(
                step,
                OpKind::Binary {
                    op: BinaryOp::BitOr,
                    l: acc,
                    r: diff,
                    ty: U8,
                },
                U8,
                NO_ORIGIN,
            );
            let one = b.op(
                step,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                USIZE,
                NO_ORIGIN,
            );
            let next_a = b.op(
                step,
                OpKind::Intrinsic {
                    name: offset_sym,
                    types: vec![PTR_U8, USIZE],
                    fallback: None,
                    args: vec![cur_a, one],
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let next_b = b.op(
                step,
                OpKind::Intrinsic {
                    name: offset_sym,
                    types: vec![PTR_U8, USIZE],
                    fallback: None,
                    args: vec![cur_b, one],
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            b.terminate(
                step,
                RTerm::Goto(BlockTarget::new(hdr, vec![next_a, next_b, next_acc])),
            );
            b.terminate(exit, RTerm::Return(Some(acc)));
            let func = b.finish();

            let plan = crate::lower::fuse::plan_raw(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
            );
            let map = analyze(&func, &plan, &interns.types, &interns);
            for v in [b1_raw, b1, p1, e1, pa0, ea0, cur_a, next_a] {
                assert_eq!(
                    map.get(&v).copied().and_then(ByteView::base_str),
                    Some(s1),
                    "expected first string byte-view provenance for {v:?}"
                );
            }
            for v in [b2, p2, e2, pb0, eb0, cur_b, next_b] {
                assert_eq!(
                    map.get(&v).copied().and_then(ByteView::base_str),
                    Some(s2),
                    "expected second string byte-view provenance for {v:?}"
                );
            }

            let js = lower_test_func(&interns, "zip_xor_eq", &func, &plan);
            assert!(
                js.contains(".charCodeAt("),
                "expected charCodeAt in nested Zip byte-view lowering:\n{js}"
            );
            assert!(
                !js.contains("bstr_bytes"),
                "nested Zip byte-iter must not materialize bstr_bytes:\n{js}"
            );

            let script = format!(
                "{js}\n\
                 if (zip_xor_eq('SELECT', 'SELECT') !== 0) throw new Error('equal mismatch');\n\
                 if (zip_xor_eq('SELECT', 'select') !== 32) throw new Error('case diff mismatch');\n\
                 console.log('OK');\n"
            );
            let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
            assert!(
                out.status.success(),
                "stderr: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
        }

        // 2. Negative: escaping outer `ZipByteIter` (returned from the function) must propagate
        //    escape down to BOTH child `ByteIter` aggregates and poison both `&str`s.
        {
            let mut b = FuncBuilder::new(dummy_item(211), sig(vec![STR_REF, STR_REF], ZIP_ITER));
            let s1 = b.param(STR_REF, NO_ORIGIN);
            let s2 = b.param(STR_REF, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;

            let b1 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s1,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let b2 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s2,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let p1 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: b1,
                    from: REF_SLICE_U8,
                    to: PTR_U8,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let p2 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: b2,
                    from: REF_SLICE_U8,
                    to: PTR_U8,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            let iter_a = b.op(
                e,
                OpKind::Aggregate {
                    ty: ITER_U8,
                    variant: 0,
                    active_field: None,
                    fields: vec![p1, p1],
                },
                ITER_U8,
                NO_ORIGIN,
            );
            let iter_b = b.op(
                e,
                OpKind::Aggregate {
                    ty: ITER_U8,
                    variant: 0,
                    active_field: None,
                    fields: vec![p2, p2],
                },
                ITER_U8,
                NO_ORIGIN,
            );
            let zero_u = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                USIZE,
                NO_ORIGIN,
            );
            let zip = b.op(
                e,
                OpKind::Aggregate {
                    ty: ZIP_ITER,
                    variant: 0,
                    active_field: None,
                    fields: vec![iter_a, iter_b, zero_u, zero_u],
                },
                ZIP_ITER,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(zip)));
            let func = b.finish();

            assert!(
                run_analyze(&interns, &func).is_empty(),
                "escaping outer Zip must fail closed and poison both child ByteIter aggregates"
            );
        }
    }

    #[test]
    fn copy_nonoverlapping_empty_types_and_slice_contains_stay_in_byte_view() {
        use mires_jir_ssa::repr::RCallee;
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::StandardOperation;
        use mires_object::jir::types::{
            EnumTagLayout, FieldDescriptor, FieldKey, VariantDescriptor, WireEnumRepr,
        };

        const PTR_MUT_U8: TypeId = TypeId(40);
        const OPT_USIZE: TypeId = TypeId(44);

        let mut interns = test_interns();
        let mut ptr_mut_u8 = desc(
            PTR_MUT_U8,
            TypeKind::RawPointer {
                pointee: U8,
                mutable: true,
            },
            4,
        );
        ptr_mut_u8.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(ptr_mut_u8);
        let none_sym = interns.intern_str("None");
        let some_sym = interns.intern_str("Some");
        let f0_sym = interns.intern_str("_0");
        let mut opt_usize = desc(
            OPT_USIZE,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 44,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(vec![
                        VariantDescriptor {
                            name: none_sym,
                            fields: mires_object::index_vec::IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: some_sym,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(f0_sym),
                                    ty: USIZE,
                                    offset: 4,
                                },
                            ]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(mires_object::jir::types::IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta::default(),
                },
            },
            8,
        );
        opt_usize.js.shape =
            mires_object::jir::types::JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(opt_usize);

        let copy_sym = interns.intern_str("copy_nonoverlapping");
        let call_name = interns.intern_str("core$slice_helper");

        // 1. `copy_nonoverlapping` with empty `types: []` (the MIR NonDivergingIntrinsic shape
        //    used by `alloc::slice::to_vec_in::ConvertVec::to_vec`) must keep `ByteView` intact.
        {
            let mut b =
                FuncBuilder::new(dummy_item(301), sig(vec![STR_REF, PTR_MUT_U8, USIZE], UNIT));
            let s = b.param(STR_REF, NO_ORIGIN);
            let dst = b.param(PTR_MUT_U8, NO_ORIGIN);
            let len = b.param(USIZE, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let src = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: bytes,
                    from: REF_SLICE_U8,
                    to: PTR_U8,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            b.effect(
                e,
                OpKind::Intrinsic {
                    name: copy_sym,
                    types: Vec::new(),
                    fallback: None,
                    args: vec![src, dst, len],
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(None));
            let func = b.finish();
            let map = run_analyze(&interns, &func);
            assert!(
                map.contains_key(&bytes) && map.contains_key(&src),
                "empty-types copy_nonoverlapping must not poison ByteView: {map:?}"
            );
        }

        // 2. `<u8 as SliceContains>::slice_contains(&u8, &[u8])` with a ByteView::ThinPtr needle
        //    AND `core::slice::memchr::memchr(u8, &[u8]) -> Option<usize>` both stay in ByteView.
        {
            let mut b = FuncBuilder::new(dummy_item(302), sig(vec![STR_REF, U8], OPT_USIZE));
            let s = b.param(STR_REF, NO_ORIGIN);
            let target = b.param(U8, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let first_ref = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(bytes),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 0,
                            min_length: 1,
                            from_end: false,
                        },
                    ],
                    mutable: false,
                },
                REF_U8,
                NO_ORIGIN,
            );
            let _has = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dummy_item(303),
                        link_name: call_name,
                    },
                    args: vec![first_ref, bytes],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceContainsU8),
                },
                BOOL,
                NO_ORIGIN,
            );
            let pos = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dummy_item(304),
                        link_name: call_name,
                    },
                    args: vec![target, bytes],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceContainsU8),
                },
                OPT_USIZE,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(pos)));
            let func = b.finish();
            let plan = crate::lower::fuse::plan_raw(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
            );
            let map = analyze(&func, &plan, &interns.types, &interns);
            assert!(
                map.contains_key(&bytes) && map.contains_key(&first_ref),
                "SliceContains & memchr must stay in ByteView: {map:?}"
            );
            let js = lower_test_func(&interns, "bv_contains_memchr", &func, &plan);
            assert!(
                js.contains(".indexOf(") && !js.contains("bstr_bytes"),
                "expected indexOf without bstr_bytes:\n{js}"
            );
        }
    }

    #[test]
    fn fixed_array_partial_eq_ref_ref_stays_in_byte_view_and_escape_poisons() {
        use mires_jir_ssa::repr::RCallee;
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::StandardOperation;

        const REF_REF_SLICE_U8: TypeId = TypeId(41);
        const ARR4_U8: TypeId = TypeId(42);
        const REF_ARR4_U8: TypeId = TypeId(43);

        let mut interns = test_interns();
        interns.intern_type(ptr_desc(
            REF_REF_SLICE_U8,
            REF_SLICE_U8,
            PointerForm::Slot,
            false,
        ));
        interns.intern_type(desc(
            ARR4_U8,
            TypeKind::Array {
                element: U8,
                length: 4,
            },
            4,
        ));
        interns.intern_type(ptr_desc(REF_ARR4_U8, ARR4_U8, PointerForm::Slot, false));
        let call_name = interns.intern_str("core$slice_helper");

        // `PartialEq<[u8; 4]> for &[u8]` (`&&[u8]` vs `&[u8; 4]`) keeps ByteView unpoisoned,
        // whereas escaping `&&[u8]` to an ordinary unknown call poisons it (fail-closed).
        for escape in [false, true] {
            let mut b = FuncBuilder::new(
                dummy_item(305 + u64::from(escape)),
                sig(vec![STR_REF], BOOL),
            );
            let s = b.param(STR_REF, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let ref_ref = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(bytes),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_REF_SLICE_U8,
                NO_ORIGIN,
            );
            let lit_arr = b.op(
                e,
                OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Aggregate(vec![
                    ConstTree::Scalar {
                        bits: u128::from(b'<'),
                        width: mires_object::jir::types::IntWidth::W8,
                    },
                    ConstTree::Scalar {
                        bits: u128::from(b'!'),
                        width: mires_object::jir::types::IntWidth::W8,
                    },
                    ConstTree::Scalar {
                        bits: u128::from(b'-'),
                        width: mires_object::jir::types::IntWidth::W8,
                    },
                    ConstTree::Scalar {
                        bits: u128::from(b'-'),
                        width: mires_object::jir::types::IntWidth::W8,
                    },
                ])))),
                REF_ARR4_U8,
                NO_ORIGIN,
            );
            let eq = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dummy_item(307),
                        link_name: call_name,
                    },
                    args: vec![ref_ref, lit_arr],
                    track_caller: CallerLocation::None,
                    semantic: if escape {
                        CallSemantic::Ordinary
                    } else {
                        CallSemantic::Standard(StandardOperation::SliceStartsWithU8)
                    },
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(eq)));
            let func = b.finish();
            let plan = crate::lower::fuse::plan_raw(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
            );
            let map = analyze(&func, &plan, &interns.types, &interns);
            if escape {
                assert!(
                    !map.contains_key(&bytes),
                    "escaping &&[u8] to ordinary call must poison ByteView: {map:?}"
                );
            } else {
                assert!(
                    map.contains_key(&bytes),
                    "fixed-array PartialEq on &&[u8] must stay in ByteView: {map:?}"
                );
                let js = lower_test_func(&interns, "bv_eq_arr4", &func, &plan);
                assert!(
                    js.contains("\"<!--\"") && !js.contains("bstr_bytes"),
                    "FullSlice fixed-array eq should lower to === \"<!--\" without bstr_bytes:\n{js}"
                );
            }
        }
    }

    fn run_analyze_lazy(interns: &Interns, func: &Func, plan: &Plan) -> ByteViewAnalysis {
        analyze_with_lazy(
            func,
            Some(plan),
            &interns.types,
            interns,
            &[],
            false,
            &|_, _| None,
            &|_| false,
        )
    }

    fn append_hot_byte_sum_loop(
        b: &mut FuncBuilder,
        bytes: ValueId,
        len: ValueId,
        hot_hdr: RBlockId,
    ) {
        let idx = b.block_param(hot_hdr, USIZE, NO_ORIGIN);
        let acc = b.block_param(hot_hdr, USIZE, NO_ORIGIN);
        let hot_body = b.block();
        let hot_ret = b.block();

        let cont = b.op(
            hot_hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx,
                r: len,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            hot_hdr,
            RTerm::Switch {
                scrut: cont,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: hot_body,
                        args: Vec::new(),
                    },
                }],
                default: BlockTarget {
                    block: hot_ret,
                    args: Vec::new(),
                },
            },
        );
        let elem_ref = b.op(
            hot_body,
            OpKind::BorrowView {
                root: Root::Value(bytes),
                path: vec![Proj::Deref, Proj::Index(idx)],
                mutable: false,
            },
            REF_U8,
            NO_ORIGIN,
        );
        let byte_u8 = b.op(hot_body, OpKind::Deref(elem_ref), U8, NO_ORIGIN);
        let byte_usize = b.op(
            hot_body,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: byte_u8,
                from: U8,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let next_acc = b.op(
            hot_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: byte_usize,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let one = b.op(
            hot_body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let next_idx = b.op(
            hot_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: idx,
                r: one,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(
            hot_body,
            RTerm::Goto(BlockTarget {
                block: hot_hdr,
                args: vec![next_idx, next_acc],
            }),
        );
        b.terminate(hot_ret, RTerm::Return(Some(acc)));
    }

    fn build_hot_loop_cold_subslice_func(
        interns: &mut Interns,
        item_id: u64,
        use_invoke: bool,
    ) -> (Func, ValueId, ValueId, ValueId, ValueId, ValueId, ValueId) {
        use mires_jir_ssa::repr::{InvokeOp, RCallee};
        use mires_object::jir::origin::CallerLocation;

        let cold_slice_sym = interns.intern_str("cold_slice_sink");
        let cold_full_sym = interns.intern_str("cold_full_sink");

        let mut b = FuncBuilder::new(dummy_item(item_id), sig(vec![STR_REF, USIZE], USIZE));
        let s = b.param(STR_REF, NO_ORIGIN);
        let split = b.param(USIZE, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;

        let bytes = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: s,
                from: STR_REF,
                to: REF_SLICE_U8,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        let len = b.op(
            e,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: bytes,
                ty: REF_SLICE_U8,
            },
            USIZE,
            NO_ORIGIN,
        );
        let thresh = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 16,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let is_hot = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: len,
                r: thresh,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );

        let hot_hdr = b.block();
        let cold = b.block();
        b.terminate(
            e,
            RTerm::Switch {
                scrut: is_hot,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: hot_hdr,
                        args: vec![zero, zero],
                    },
                }],
                default: BlockTarget {
                    block: cold,
                    args: Vec::new(),
                },
            },
        );
        append_hot_byte_sum_loop(&mut b, bytes, len, hot_hdr);

        // Cold branch: forms `sub1 = &[..split]` (`VarSlice`, off=0), `sub2 = &[split..]`
        // (`VarSlice`, off=split), and passes `sub1`, `sub2`, and `bytes` (`FullSlice`) to
        // ordinary escaping calls.
        let p0 = b.op(
            cold,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: bytes,
                from: REF_SLICE_U8,
                to: PTR_U8,
            },
            PTR_U8,
            NO_ORIGIN,
        );
        let sub1 = b.op(
            cold,
            OpKind::SliceView {
                ptr: p0,
                len: split,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        let p1 = b.op(
            cold,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: p0,
                r: split,
                ty: PTR_U8,
            },
            PTR_U8,
            NO_ORIGIN,
        );
        let rem = b.op(
            cold,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: len,
                r: split,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let sub2 = b.op(
            cold,
            OpKind::SliceView { ptr: p1, len: rem },
            REF_SLICE_U8,
            NO_ORIGIN,
        );

        let r1 = b.op(
            cold,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dummy_item(item_id + 1),
                    link_name: cold_slice_sym,
                },
                args: vec![sub1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            USIZE,
            NO_ORIGIN,
        );
        let r2 = b.op(
            cold,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dummy_item(item_id + 2),
                    link_name: cold_slice_sym,
                },
                args: vec![sub2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            USIZE,
            NO_ORIGIN,
        );
        let full_call_kind = OpKind::Call {
            callee: RCallee::Direct {
                item: dummy_item(item_id + 3),
                link_name: cold_full_sym,
            },
            args: vec![bytes],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        };
        let (ret_blk, r3) = if use_invoke {
            let cold_norm = b.block();
            let cold_unw = b.block();
            let call_res = b.value(USIZE, NO_ORIGIN);
            let invoke_op = InvokeOp::try_from_op(mires_jir_ssa::repr::Op {
                result: Some(call_res),
                kind: full_call_kind,
                origin: NO_ORIGIN,
            })
            .expect("call is invokable");
            b.terminate(
                cold,
                RTerm::Invoke {
                    op: Box::new(invoke_op),
                    normal: BlockTarget {
                        block: cold_norm,
                        args: Vec::new(),
                    },
                    unwind: BlockTarget {
                        block: cold_unw,
                        args: Vec::new(),
                    },
                },
            );
            b.terminate(cold_unw, RTerm::Throw(None));
            (cold_norm, call_res)
        } else {
            let call_res = b.op(cold, full_call_kind, USIZE, NO_ORIGIN);
            (cold, call_res)
        };
        let sum12 = b.op(
            ret_blk,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: r1,
                r: r2,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let sum_all = b.op(
            ret_blk,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: sum12,
                r: r3,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(ret_blk, RTerm::Return(Some(sum_all)));

        (b.finish(), s, bytes, p0, p1, sub1, sub2)
    }

    #[test]
    fn lazy_byte_view_hot_loop_and_cold_subslice_calls_execute_in_node() {
        let mut interns = test_interns();
        let (func, s, bytes, p0, p1, sub1, sub2) =
            build_hot_loop_cold_subslice_func(&mut interns, 400, false);
        let plan =
            crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
        let res = run_analyze_lazy(&interns, &func, &plan);
        assert_eq!(
            res.views.get(&bytes).map(|v| v.mode()),
            Some(ByteViewMode::FullSlice)
        );
        assert_eq!(
            res.views.get(&p0).map(|v| v.mode()),
            Some(ByteViewMode::ThinPtr)
        );
        assert_eq!(
            res.views.get(&p1).map(|v| v.mode()),
            Some(ByteViewMode::ThinPtr)
        );
        assert_eq!(
            res.views.get(&sub1).map(|v| v.mode()),
            Some(ByteViewMode::VarSlice)
        );
        assert_eq!(
            res.views.get(&sub2).map(|v| v.mode()),
            Some(ByteViewMode::VarSlice)
        );
        let expected_mat = LazyByteViewMat {
            base: ByteViewBase {
                value: s,
                is_string_obj: false,
            },
            strategy: LazyMatStrategy::CachedOnce,
        };
        assert_eq!(res.lazy_mats.get(&sub1), Some(&expected_mat));
        assert_eq!(res.lazy_mats.get(&sub2), Some(&expected_mat));
        assert_eq!(res.lazy_mats.get(&bytes), Some(&expected_mat));

        let js = lower_test_func(&interns, "write_var_str_model", &func, &plan);
        assert!(
            js.contains(".charCodeAt("),
            "hot path must index string via charCodeAt:\n{js}"
        );
        assert!(
            js.contains("|| ("),
            "multiple cold escaping calls must share ES2018 lazy cache guard:\n{js}"
        );
        // Verify `bstr_bytes` does NOT appear before the hot/cold branch (`< 16`).
        let branch_pos = js.find("< 16").expect("branch threshold in JS");
        let bstr_pos = js.find("__rt.bstr_bytes(").expect("cold bstr_bytes in JS");
        assert!(
            bstr_pos > branch_pos,
            "bstr_bytes must NOT run eagerly before hot/cold branch:\n{js}"
        );

        let shim = mires_runtime::runtime_shim::SHIM;
        let script = format!(
            "{shim}\n\
             let bstrBytesCalls = 0;\n\
             const origBstrBytes = globalThis.__rt.bstr_bytes;\n\
             globalThis.__rt.bstr_bytes = (s) => {{ bstrBytesCalls++; return origBstrBytes(s); }};\n\
             const seen = [];\n\
             function sliceText(sl) {{\n\
               let out = '';\n\
               for (let i = 0; i < sl.$l; i++) out += String.fromCharCode(sl.$b[sl.$o + i]);\n\
               return out;\n\
             }}\n\
             function cold_slice_sink(sl) {{\n\
               seen.push({{ kind: 'slice', buf: sl.$b, o: sl.$o, l: sl.$l, text: sliceText(sl) }});\n\
               // Evict runtime memo between cold calls to prove lazy local preserves identity.\n\
               globalThis.__rt._bstr_memo_clear();\n\
               return sl.$l;\n\
             }}\n\
             function cold_full_sink(sl) {{\n\
               seen.push({{ kind: 'full', buf: sl.$b, o: sl.$o, l: sl.$l, text: sliceText(sl) }});\n\
               return sl.$l;\n\
             }}\n\
             {js}\n\
             // 1. Hot path (< 16 bytes): ZERO bstr_bytes calls, exact sum of byte values.\n\
             bstrBytesCalls = 0;\n\
             const hotSum = write_var_str_model('hello!', 2);\n\
             const expSum = [...'hello!'].reduce((a, c) => a + c.charCodeAt(0), 0);\n\
             if (hotSum !== expSum) throw new Error('hot sum mismatch: ' + hotSum + ' vs ' + expSum);\n\
             if (bstrBytesCalls !== 0) throw new Error('hot path called bstr_bytes: ' + bstrBytesCalls);\n\
             // 2. Cold path (>= 16 bytes): ONE bstr_bytes call shared across all 3 escaping calls\n\
             //    with identical $b pointer identity even across _bstr_memo_clear.\n\
             seen.length = 0;\n\
             bstrBytesCalls = 0;\n\
             const longStr = 'abcdefghijklmnopqrstuvwxyz';\n\
             const coldRes = write_var_str_model(longStr, 10);\n\
             if (coldRes !== 10 + 16 + 26) throw new Error('cold sum mismatch: ' + coldRes);\n\
             if (bstrBytesCalls !== 1) throw new Error('expected 1 bstr_bytes call, got ' + bstrBytesCalls);\n\
             if (seen.length !== 3) throw new Error('expected 3 cold calls');\n\
             if (seen[0].text !== 'abcdefghij' || seen[1].text !== 'klmnopqrstuvwxyz' || seen[2].text !== longStr) {{\n\
               throw new Error('cold slice text mismatch: ' + JSON.stringify(seen));\n\
             }}\n\
             if (seen[0].buf !== seen[1].buf || seen[1].buf !== seen[2].buf) {{\n\
               throw new Error('cold calls must share exact same Uint8Array buffer identity');\n\
             }}\n\
             // 3. Cold path over a sliced >64B string cached in _bsub_* with NON-ZERO $o.\n\
             let parent = '';\n\
             for (let i = 0; i < 200; i++) parent += String.fromCharCode(65 + (i % 26));\n\
             const parentView = origBstrBytes(parent);\n\
             const subStr = globalThis.__rt.bstr_slice(parent, 50, 150);\n\
             seen.length = 0;\n\
             bstrBytesCalls = 0;\n\
             const subRes = write_var_str_model(subStr, 30);\n\
             if (subRes !== 30 + 70 + 100) throw new Error('subRes mismatch: ' + subRes);\n\
             if (bstrBytesCalls !== 1) throw new Error('expected 1 bstr_bytes for subStr, got ' + bstrBytesCalls);\n\
             if (seen[0].buf !== parentView.$b || seen[0].o !== 50 || seen[0].l !== 30) {{\n\
               throw new Error('non-zero $o sub1 mismatch: ' + JSON.stringify(seen[0]));\n\
             }}\n\
             if (seen[1].buf !== parentView.$b || seen[1].o !== 80 || seen[1].l !== 70) {{\n\
               throw new Error('non-zero $o sub2 mismatch: ' + JSON.stringify(seen[1]));\n\
             }}\n\
             if (seen[0].text !== parent.slice(50, 80) || seen[1].text !== parent.slice(80, 150)) {{\n\
               throw new Error('non-zero $o text mismatch');\n\
             }}\n\
             console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}\njs:\n{js}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn lazy_byte_view_invoke_cold_branch_under_unwind() {
        let mut interns = test_interns();
        let (func, s, bytes, _, _, sub1, sub2) =
            build_hot_loop_cold_subslice_func(&mut interns, 410, true);
        let plan =
            crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
        let res = run_analyze_lazy(&interns, &func, &plan);
        assert!(res.views.contains_key(&bytes));
        assert!(res.lazy_mats.contains_key(&sub1));
        assert!(res.lazy_mats.contains_key(&sub2));
        assert_eq!(res.lazy_mats[&bytes].base.value, s);
        assert_eq!(res.lazy_mats[&bytes].strategy, LazyMatStrategy::CachedOnce);

        let js = lower_test_func(&interns, "write_var_str_unwind", &func, &plan);
        assert!(
            js.contains(".charCodeAt(") && js.contains("|| ("),
            "unwind invoke cold path must still use lazy ByteView:\n{js}"
        );
    }

    #[test]
    fn lazy_byte_view_single_cold_use_direct_and_thin_ptr_raw_parts_in_node() {
        use mires_jir_ssa::repr::RCallee;
        use mires_object::jir::origin::CallerLocation;

        let mut interns = test_interns();
        let raw_sink_sym = interns.intern_str("raw_ptr_sink");
        let mut b = FuncBuilder::new(dummy_item(420), sig(vec![STR_REF, USIZE], USIZE));
        let s = b.param(STR_REF, NO_ORIGIN);
        let off = b.param(USIZE, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;

        let bytes = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: s,
                from: STR_REF,
                to: REF_SLICE_U8,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        let len = b.op(
            e,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: bytes,
                ty: REF_SLICE_U8,
            },
            USIZE,
            NO_ORIGIN,
        );
        let thresh = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 8,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let is_hot = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: len,
                r: thresh,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        let hot = b.block();
        let cold = b.block();
        b.terminate(
            e,
            RTerm::Switch {
                scrut: is_hot,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: hot,
                        args: Vec::new(),
                    },
                }],
                default: BlockTarget {
                    block: cold,
                    args: Vec::new(),
                },
            },
        );
        b.terminate(hot, RTerm::Return(Some(len)));

        let p0 = b.op(
            cold,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: bytes,
                from: REF_SLICE_U8,
                to: PTR_U8,
            },
            PTR_U8,
            NO_ORIGIN,
        );
        let p_off = b.op(
            cold,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: p0,
                r: off,
                ty: PTR_U8,
            },
            PTR_U8,
            NO_ORIGIN,
        );
        let out_val = b.op(
            cold,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dummy_item(421),
                    link_name: raw_sink_sym,
                },
                args: vec![p_off],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::RawParts,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(cold, RTerm::Return(Some(out_val)));

        let func = b.finish();
        let plan =
            crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
        let res = run_analyze_lazy(&interns, &func, &plan);
        assert_eq!(
            res.views.get(&p_off).map(|v| v.mode()),
            Some(ByteViewMode::ThinPtr)
        );
        assert_eq!(
            res.lazy_mats.get(&p_off),
            Some(&LazyByteViewMat {
                base: ByteViewBase {
                    value: s,
                    is_string_obj: false,
                },
                strategy: LazyMatStrategy::Direct,
            })
        );

        let js = lower_test_func(&interns, "single_cold_thin_ptr", &func, &plan);
        assert!(
            !js.contains("|| ("),
            "single non-loop cold escape must use Direct strategy without || guard:\n{js}"
        );

        let shim = mires_runtime::runtime_shim::SHIM;
        let script = format!(
            "{shim}\n\
             let calls = 0;\n\
             const orig = globalThis.__rt.bstr_bytes;\n\
             globalThis.__rt.bstr_bytes = (s) => {{ calls++; return orig(s); }};\n\
             function raw_ptr_sink(p) {{ return p.$b[p.$o]; }}\n\
             {js}\n\
             if (single_cold_thin_ptr('abc', 1) !== 3 || calls !== 0) throw new Error('hot fail');\n\
             const ch = single_cold_thin_ptr('0123456789', 7);\n\
             if (ch !== '7'.charCodeAt(0) || calls !== 1) throw new Error('cold fail: ' + ch + ' calls=' + calls);\n\
             console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}\njs:\n{js}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    fn build_cyclic_base_lazy_func(interns: &mut Interns) -> (Func, ValueId) {
        use mires_jir_ssa::repr::RCallee;
        use mires_object::jir::origin::CallerLocation;

        let next_str_sym = interns.intern_str("next_str");
        let cold_sink_sym = interns.intern_str("cold_sink");

        let mut b = FuncBuilder::new(dummy_item(430), sig(vec![USIZE], USIZE));
        let iters = b.param(USIZE, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );

        let loop_hdr = b.block();
        let i = b.block_param(loop_hdr, USIZE, NO_ORIGIN);
        let acc = b.block_param(loop_hdr, USIZE, NO_ORIGIN);
        let loop_body = b.block();
        let hot_arm = b.block();
        let cold_arm = b.block();
        let join = b.block();
        let step_acc = b.block_param(join, USIZE, NO_ORIGIN);
        let exit = b.block();

        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: loop_hdr,
                args: vec![zero, zero],
            }),
        );
        let cont = b.op(
            loop_hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: iters,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            loop_hdr,
            RTerm::Switch {
                scrut: cont,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: loop_body,
                        args: Vec::new(),
                    },
                }],
                default: BlockTarget {
                    block: exit,
                    args: Vec::new(),
                },
            },
        );
        let cur_s = b.op(
            loop_body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dummy_item(431),
                    link_name: next_str_sym,
                },
                args: vec![i],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            STR_REF,
            NO_ORIGIN,
        );
        let bytes = b.op(
            loop_body,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: cur_s,
                from: STR_REF,
                to: REF_SLICE_U8,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        let len = b.op(
            loop_body,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: bytes,
                ty: REF_SLICE_U8,
            },
            USIZE,
            NO_ORIGIN,
        );
        let thresh = b.op(
            loop_body,
            OpKind::Const(ConstTree::Scalar {
                bits: 5,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let is_hot = b.op(
            loop_body,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: len,
                r: thresh,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            loop_body,
            RTerm::Switch {
                scrut: is_hot,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: hot_arm,
                        args: Vec::new(),
                    },
                }],
                default: BlockTarget {
                    block: cold_arm,
                    args: Vec::new(),
                },
            },
        );
        let hot_sum = b.op(
            hot_arm,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: len,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(
            hot_arm,
            RTerm::Goto(BlockTarget {
                block: join,
                args: vec![hot_sum],
            }),
        );
        let c1 = b.op(
            cold_arm,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dummy_item(432),
                    link_name: cold_sink_sym,
                },
                args: vec![bytes],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            USIZE,
            NO_ORIGIN,
        );
        let c2 = b.op(
            cold_arm,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dummy_item(433),
                    link_name: cold_sink_sym,
                },
                args: vec![bytes],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            USIZE,
            NO_ORIGIN,
        );
        let csum = b.op(
            cold_arm,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: c1,
                r: c2,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let cold_sum = b.op(
            cold_arm,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: csum,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(
            cold_arm,
            RTerm::Goto(BlockTarget {
                block: join,
                args: vec![cold_sum],
            }),
        );
        let one = b.op(
            join,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let next_i = b.op(
            join,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(
            join,
            RTerm::Goto(BlockTarget {
                block: loop_hdr,
                args: vec![next_i, step_acc],
            }),
        );
        b.terminate(exit, RTerm::Return(Some(acc)));
        (b.finish(), bytes)
    }

    #[test]
    fn lazy_byte_view_cyclic_base_uses_cached_by_key_and_refreshes_in_node() {
        let mut interns = test_interns();
        let (func, bytes) = build_cyclic_base_lazy_func(&mut interns);
        let plan =
            crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
        let res = run_analyze_lazy(&interns, &func, &plan);
        assert_eq!(
            res.lazy_mats.get(&bytes),
            Some(&LazyByteViewMat {
                base: ByteViewBase {
                    value: bytes,
                    is_string_obj: false,
                },
                strategy: LazyMatStrategy::CachedByKey,
            })
        );

        let js = lower_test_func(&interns, "cyclic_base_lazy", &func, &plan);
        let shim = mires_runtime::runtime_shim::SHIM;
        let script = format!(
            "{shim}\n\
             let calls = 0;\n\
             const orig = globalThis.__rt.bstr_bytes;\n\
             globalThis.__rt.bstr_bytes = (s) => {{ calls++; return orig(s); }};\n\
             const inputs = ['hi', 'AAAAAA', 'BBBBBB'];\n\
             const bufs = [];\n\
             function next_str(k) {{ return inputs[k]; }}\n\
             function cold_sink(sl) {{ bufs.push(sl.$b); return sl.$b[sl.$o]; }}\n\
             {js}\n\
             const total = cyclic_base_lazy(3);\n\
             const exp = 2 + 2 * 65 + 2 * 66;\n\
             if (total !== exp) throw new Error('total mismatch: ' + total + ' vs ' + exp);\n\
             if (calls !== 2) throw new Error('expected 2 bstr_bytes calls (0 for hi, 1 for A, 1 for B), got ' + calls);\n\
             if (bufs[0] !== bufs[1] || bufs[2] !== bufs[3] || bufs[1] === bufs[2]) {{\n\
               throw new Error('keyed cache identity mismatch');\n\
             }}\n\
             console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}\njs:\n{js}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn lazy_byte_view_fails_closed_for_host_utf16_and_escape_only_or_unconditional() {
        use mires_jir_ssa::repr::RCallee;
        use mires_object::jir::origin::CallerLocation;

        // 1. HostUtf16 fail-closed: non-ASCII UTF-8 bytes must NOT use raw charCodeAt!
        {
            let mut interns = test_interns();
            let (func, _, _, _, _, _, _) =
                build_hot_loop_cold_subslice_func(&mut interns, 440, false);
            let plan = crate::lower::fuse::plan_raw(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
            );
            let js = lower_test_func_with_repr(
                &interns,
                "host_utf16_model",
                &func,
                &plan,
                crate::lower::StrWireRepr::HostUtf16,
            );
            assert!(
                !js.contains(".charCodeAt(") && js.contains("bstr_utf8_bytes"),
                "HostUtf16 must fail closed and encode UTF-8 via bstr_utf8_bytes:\n{js}"
            );
            let shim = mires_runtime::runtime_shim::SHIM;
            let script = format!(
                "{shim}\n\
                 function cold_slice_sink(sl) {{ return sl.$l; }}\n\
                 function cold_full_sink(sl) {{ return sl.$l; }}\n\
                 {js}\n\
                 // 'café🚀' is 6 UTF-16 code units, 9 UTF-8 bytes: [99,97,102,195,169,240,159,154,128]\n\
                 const got = host_utf16_model('café🚀', 3);\n\
                 const exp = 99 + 97 + 102 + 195 + 169 + 240 + 159 + 154 + 128;\n\
                 if (got !== exp) throw new Error('HostUtf16 UTF-8 byte sum mismatch: ' + got + ' vs ' + exp);\n\
                 console.log('OK');\n"
            );
            let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
            assert!(
                out.status.success(),
                "stderr: {}\njs:\n{js}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
        }

        // 2. Only escaping uses (even on a conditional branch, with ZERO read-only byte-view
        //    consumers) -> fails closed, no pointless lazy guard!
        {
            let mut interns = test_interns();
            let sink_sym = interns.intern_str("sink");
            let mut b = FuncBuilder::new(dummy_item(445), sig(vec![STR_REF, BOOL], UNIT));
            let s = b.param(STR_REF, NO_ORIGIN);
            let cond = b.param(BOOL, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let then_b = b.block();
            let done_b = b.block();
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget {
                            block: then_b,
                            args: Vec::new(),
                        },
                    }],
                    default: BlockTarget {
                        block: done_b,
                        args: Vec::new(),
                    },
                },
            );
            b.effect(
                then_b,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dummy_item(446),
                        link_name: sink_sym,
                    },
                    args: vec![bytes],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
            b.effect(
                then_b,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dummy_item(447),
                        link_name: sink_sym,
                    },
                    args: vec![bytes],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
            b.terminate(
                then_b,
                RTerm::Goto(BlockTarget {
                    block: done_b,
                    args: Vec::new(),
                }),
            );
            b.terminate(done_b, RTerm::Return(None));
            let func = b.finish();
            let plan = crate::lower::fuse::plan_raw(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
            );
            let res = run_analyze_lazy(&interns, &func, &plan);
            assert!(
                !res.views.contains_key(&bytes) && res.lazy_mats.is_empty(),
                "escaping-only bytes with zero read-only consumers must fail closed: {res:?}"
            );
        }

        // 3. Has read-only len, BUT escaping call runs unconditionally on EVERY path -> fails closed.
        {
            let mut interns = test_interns();
            let sink_sym = interns.intern_str("sink");
            let mut b = FuncBuilder::new(dummy_item(450), sig(vec![STR_REF], USIZE));
            let s = b.param(STR_REF, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: bytes,
                    ty: USIZE,
                },
                USIZE,
                NO_ORIGIN,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dummy_item(451),
                        link_name: sink_sym,
                    },
                    args: vec![bytes],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(len)));
            let func = b.finish();
            let plan = crate::lower::fuse::plan_raw(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
            );
            let res = run_analyze_lazy(&interns, &func, &plan);
            assert!(
                !res.views.contains_key(&bytes) && res.lazy_mats.is_empty(),
                "unconditional escaping call must fail closed: {res:?}"
            );
        }
    }

    #[test]
    fn lazy_byte_view_fails_closed_for_mut_raw_ptr_and_null_niche_option() {
        use mires_jir_ssa::repr::RCallee;
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, NominalAbi,
            PinnedBoundary, SpecializedEnumRepr, VariantDescriptor, VariantIdx, WireEnumRepr,
        };

        // 1. Component containing `*mut u8` -> fails closed so mutable raw casts keep `bstr_bytes_mut`.
        {
            const PTR_MUT_U8: TypeId = TypeId(45);
            let mut interns = test_interns();
            let mut mut_desc = desc(
                PTR_MUT_U8,
                TypeKind::RawPointer {
                    pointee: U8,
                    mutable: true,
                },
                4,
            );
            mut_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
            interns.intern_type(mut_desc);
            let sink_sym = interns.intern_str("sink");

            let mut b = FuncBuilder::new(dummy_item(455), sig(vec![STR_REF, BOOL], USIZE));
            let s = b.param(STR_REF, NO_ORIGIN);
            let cond = b.param(BOOL, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: bytes,
                    ty: USIZE,
                },
                USIZE,
                NO_ORIGIN,
            );
            let _mp = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: bytes,
                    from: REF_SLICE_U8,
                    to: PTR_MUT_U8,
                },
                PTR_MUT_U8,
                NO_ORIGIN,
            );
            let hot = b.block();
            let cold = b.block();
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget {
                            block: hot,
                            args: Vec::new(),
                        },
                    }],
                    default: BlockTarget {
                        block: cold,
                        args: Vec::new(),
                    },
                },
            );
            b.terminate(hot, RTerm::Return(Some(len)));
            b.effect(
                cold,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dummy_item(456),
                        link_name: sink_sym,
                    },
                    args: vec![bytes],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
            b.terminate(cold, RTerm::Return(Some(len)));
            let func = b.finish();
            let plan = crate::lower::fuse::plan_raw(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
            );
            let res = run_analyze_lazy(&interns, &func, &plan);
            assert!(
                !res.views.contains_key(&bytes) && res.lazy_mats.is_empty(),
                "component with *mut u8 must fail closed on lazy escape: {res:?}"
            );
        }

        // 5. `Option<&[u8]>` NullNiche escaping arg -> fails closed (cannot call bstr_bytes(null)).
        {
            const OPT_SLICE: TypeId = TypeId(46);
            let mut interns = test_interns();
            let none_name = interns.intern_str("None");
            let some_name = interns.intern_str("Some");
            let f0_name = interns.intern_str("_0");
            let mut opt_desc = desc(
                OPT_SLICE,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 46,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: mires_object::index_vec::IndexVec::from(vec![
                            VariantDescriptor {
                                name: none_name,
                                logical_discr: 0,
                                fields: mires_object::index_vec::IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: some_name,
                                logical_discr: 1,
                                fields: mires_object::index_vec::IndexVec::from(vec![
                                    FieldDescriptor {
                                        key: FieldKey::Name(f0_name),
                                        ty: REF_SLICE_U8,
                                        offset: 0,
                                    },
                                ]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(mires_object::jir::types::IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                8,
            );
            opt_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            interns.intern_type(opt_desc);
            interns.types.set_specialized_enum_repr(
                OPT_SLICE,
                SpecializedEnumRepr::NullNiche {
                    none_variant: VariantIdx(0),
                    some_variant: VariantIdx(1),
                },
            );
            let sink_sym = interns.intern_str("opt_sink");

            let mut b = FuncBuilder::new(dummy_item(460), sig(vec![STR_REF, BOOL], USIZE));
            let s = b.param(STR_REF, NO_ORIGIN);
            let cond = b.param(BOOL, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: bytes,
                    ty: USIZE,
                },
                USIZE,
                NO_ORIGIN,
            );
            let hot = b.block();
            let cold = b.block();
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget {
                            block: hot,
                            args: Vec::new(),
                        },
                    }],
                    default: BlockTarget {
                        block: cold,
                        args: Vec::new(),
                    },
                },
            );
            b.terminate(hot, RTerm::Return(Some(len)));
            let some_bytes = b.op(
                cold,
                OpKind::Aggregate {
                    ty: OPT_SLICE,
                    variant: 1,
                    active_field: None,
                    fields: vec![bytes],
                },
                OPT_SLICE,
                NO_ORIGIN,
            );
            b.effect(
                cold,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dummy_item(461),
                        link_name: sink_sym,
                    },
                    args: vec![some_bytes],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
            b.terminate(cold, RTerm::Return(Some(len)));
            let func = b.finish();
            let plan = crate::lower::fuse::plan_raw(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
            );
            let res = run_analyze_lazy(&interns, &func, &plan);
            assert!(
                !res.views.contains_key(&bytes) && res.lazy_mats.is_empty(),
                "NullNiche Option<&[u8]> escaping arg must fail closed: {res:?}"
            );
        }
    }

    #[test]
    fn slice_copy_from_slice_and_standard_lazy_escape_preserve_byte_view() {
        use mires_object::jir::origin::CallerLocation;
        let mut interns = test_interns();
        const MUT_SLICE_U8: TypeId = TypeId(90);
        let mut mut_slice_desc = desc(
            MUT_SLICE_U8,
            TypeKind::Reference {
                pointee: SLICE_U8,
                mutable: true,
            },
            8,
        );
        mut_slice_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(mut_slice_desc);
        let copy_sym = interns.intern_str("core_copy_from_slice");
        let cmp_sym = interns.intern_str("core_slice_cmp");
        let push_sym = interns.intern_str("native_vec_push");

        // 1. Direct untracked `SliceCopyFromSlice(dst: &mut [u8], src: &[u8])` keeps `src`
        //    in `ByteView` with ZERO lazy materialization.
        let mut b1 = FuncBuilder::new(dummy_item(470), sig(vec![STR_REF, MUT_SLICE_U8], UNIT));
        let s1 = b1.param(STR_REF, NO_ORIGIN);
        let dst1 = b1.param(MUT_SLICE_U8, NO_ORIGIN);
        let e1 = FuncBuilder::ENTRY;
        let bytes1 = b1.op(
            e1,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: s1,
                from: STR_REF,
                to: REF_SLICE_U8,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        b1.effect(
            e1,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dummy_item(471),
                    link_name: copy_sym,
                },
                args: vec![dst1, bytes1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::SliceCopyFromSlice),
            },
            NO_ORIGIN,
        );
        b1.terminate(e1, RTerm::Return(None));
        let func1 = b1.finish();
        let plan1 =
            crate::lower::fuse::plan_raw(&func1, None, &interns.types, &interns, &Opts::default());
        let res1 = run_analyze_lazy(&interns, &func1, &plan1);
        assert!(
            res1.views.contains_key(&bytes1) && res1.lazy_mats.is_empty(),
            "untracked SliceCopyFromSlice must consume ByteView read-only without materialization: {res1:?}"
        );

        // 2. Non-intercepted `CallSemantic::Standard(SliceCmp)` in a cold branch lazily
        //    escapes without poisoning the hot read-only ByteView loop, whereas an intercepted
        //    `StandardOperation::NativeVecPush` still fails closed.
        let build_cold_std =
            |std_op: StandardOperation, link_name: mires_object::jir::interns::StrId| {
                let mut b = FuncBuilder::new(dummy_item(472), sig(vec![STR_REF, BOOL], USIZE));
                let s = b.param(STR_REF, NO_ORIGIN);
                let cond = b.param(BOOL, NO_ORIGIN);
                let e = FuncBuilder::ENTRY;
                let bytes = b.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: s,
                        from: STR_REF,
                        to: REF_SLICE_U8,
                    },
                    REF_SLICE_U8,
                    NO_ORIGIN,
                );
                let len = b.op(
                    e,
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v: bytes,
                        ty: USIZE,
                    },
                    USIZE,
                    NO_ORIGIN,
                );
                let hot = b.block();
                let cold = b.block();
                b.terminate(
                    e,
                    RTerm::Switch {
                        scrut: cond,
                        scrut_ty: BOOL,
                        cases: vec![SwitchCase {
                            value: 1,
                            target: BlockTarget {
                                block: hot,
                                args: Vec::new(),
                            },
                        }],
                        default: BlockTarget {
                            block: cold,
                            args: Vec::new(),
                        },
                    },
                );
                b.terminate(hot, RTerm::Return(Some(len)));
                b.effect(
                    cold,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: dummy_item(473),
                            link_name,
                        },
                        args: vec![bytes, bytes],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(std_op),
                    },
                    NO_ORIGIN,
                );
                b.terminate(cold, RTerm::Return(Some(len)));
                let func = b.finish();
                let plan = crate::lower::fuse::plan_raw(
                    &func,
                    None,
                    &interns.types,
                    &interns,
                    &Opts::default(),
                );
                (bytes, run_analyze_lazy(&interns, &func, &plan))
            };
        let (bytes_cmp, res_cmp) = build_cold_std(StandardOperation::SliceCmp, cmp_sym);
        assert!(
            res_cmp.views.contains_key(&bytes_cmp)
                && res_cmp.lazy_mats.contains_key(&bytes_cmp),
            "cold CallSemantic::Standard(SliceCmp) must lazily escape without poisoning ByteView: {res_cmp:?}"
        );
        let (bytes_push, res_push) = build_cold_std(StandardOperation::NativeVecPush, push_sym);
        assert!(
            !res_push.views.contains_key(&bytes_push),
            "intercepted CallSemantic::Standard(NativeVecPush) must fail closed: {res_push:?}"
        );
    }

    #[test]
    fn pre_probe_seed_filter_skips_inert_callers_and_fails_closed_on_nested_consts_and_cell_raw_views(
    ) {
        const CONST_STR_RAW: TypeId = TypeId(40);
        const WRAPPER_TUPLE: TypeId = TypeId(41);
        const REF_UNIT: TypeId = TypeId(42);
        const LOC_TUPLE: TypeId = TypeId(43);
        const REF_LOC: TypeId = TypeId(44);

        let mut interns = test_interns();
        interns.intern_type(ptr_desc(CONST_STR_RAW, STR, PointerForm::Str, true));
        interns.intern_type(desc(
            WRAPPER_TUPLE,
            TypeKind::Tuple(vec![REF_SLICE_U8, USIZE]),
            12,
        ));
        interns.intern_type(ptr_desc(REF_UNIT, UNIT, PointerForm::Thin, false));
        interns.intern_type(desc(LOC_TUPLE, TypeKind::Tuple(vec![STR_REF, USIZE]), 12));
        interns.intern_type(ptr_desc(REF_LOC, LOC_TUPLE, PointerForm::Thin, false));
        let s_file = interns.intern_str("file.rs");
        let s_transmute = interns.intern_str("transmute");

        // 1. Inert caller with `&str` literal, `&Location`-like struct, and `&EmptyStruct`: false.
        let inert = {
            let mut b = FuncBuilder::new(dummy_item(901), sig(vec![REF_SLICE_U8], U8));
            let _arg = b.param(REF_SLICE_U8, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let _s = b.op(
                e,
                OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Str(s_file)))),
                STR_REF,
                NO_ORIGIN,
            );
            let _loc = b.op(
                e,
                OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Aggregate(vec![
                    ConstTree::Reference(Box::new(ConstTree::Str(s_file))),
                    ConstTree::Scalar {
                        bits: 42,
                        width: mires_object::jir::types::IntWidth::W32,
                    },
                ])))),
                REF_LOC,
                NO_ORIGIN,
            );
            let _empty = b.op(
                e,
                OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Aggregate(
                    Vec::new(),
                )))),
                REF_UNIT,
                NO_ORIGIN,
            );
            let z = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W8,
                }),
                U8,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(z)));
            b.finish()
        };
        assert!(!pre_probe_may_produce_byte_view_seed(
            &inert,
            &interns.types,
            &interns
        ));

        // 2. Direct `ConstTree::Reference(Slice([u8]))`: true.
        let direct_slice_const = {
            let mut b = FuncBuilder::new(dummy_item(902), sig(Vec::new(), REF_SLICE_U8));
            let e = FuncBuilder::ENTRY;
            let bs = b.op(
                e,
                OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Slice(vec![
                    ConstTree::Scalar {
                        bits: u128::from(b'x'),
                        width: mires_object::jir::types::IntWidth::W8,
                    },
                ])))),
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(bs)));
            b.finish()
        };
        assert!(pre_probe_may_produce_byte_view_seed(
            &direct_slice_const,
            &interns.types,
            &interns
        ));

        // 3. Nested `ConstTree::Aggregate([Reference(Slice([u8])), Scalar])` that PEA can unpack
        //    into a top-level `Const(Reference(Slice))` during `optimize_for_probe`: must fail
        //    closed (`true`) even though `func_may_have_byte_view_seed` is `false` pre-probe.
        let nested_slice_const = {
            let mut b = FuncBuilder::new(dummy_item(903), sig(Vec::new(), REF_SLICE_U8));
            let e = FuncBuilder::ENTRY;
            let agg = b.op(
                e,
                OpKind::Const(ConstTree::Aggregate(vec![
                    ConstTree::Reference(Box::new(ConstTree::Slice(vec![ConstTree::Scalar {
                        bits: u128::from(b'a'),
                        width: mires_object::jir::types::IntWidth::W8,
                    }]))),
                    ConstTree::Scalar {
                        bits: 1,
                        width: mires_object::jir::types::IntWidth::W32,
                    },
                ])),
                WRAPPER_TUPLE,
                NO_ORIGIN,
            );
            let bs = b.op(
                e,
                OpKind::Field {
                    base: agg,
                    variant: None,
                    field: 0,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(bs)));
            b.finish()
        };
        assert!(!func_may_have_byte_view_seed(
            &nested_slice_const,
            &interns.types,
            &interns,
            &[]
        ));
        assert!(pre_probe_may_produce_byte_view_seed(
            &nested_slice_const,
            &interns.types,
            &interns
        ));

        // 4. `RawView { root: Root::Cell(c), path: [Deref], mutable: false } -> *const str` that
        //    `promote_cell_borrows` can rewrite into `Root::Value(&str)`: must fail closed.
        let cell_raw_view = {
            let mut b = FuncBuilder::new(dummy_item(904), sig(vec![STR_REF], CONST_STR_RAW));
            let s = b.param(STR_REF, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let cell = b.cell(STR_REF, true, NO_ORIGIN);
            b.effect(e, OpKind::CellAlloc(cell), NO_ORIGIN);
            b.effect(e, OpKind::CellStore { cell, v: s }, NO_ORIGIN);
            let raw = b.op(
                e,
                OpKind::RawView {
                    root: Root::Cell(cell),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                CONST_STR_RAW,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(raw)));
            b.finish()
        };
        assert!(!func_may_have_byte_view_seed(
            &cell_raw_view,
            &interns.types,
            &interns,
            &[]
        ));
        assert!(pre_probe_may_produce_byte_view_seed(
            &cell_raw_view,
            &interns.types,
            &interns
        ));

        // 5. `Intrinsic("transmute", [&str, &[u8]])`: true.
        let intrinsic_transmute = {
            let mut b = FuncBuilder::new(dummy_item(905), sig(vec![STR_REF], REF_SLICE_U8));
            let s = b.param(STR_REF, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let bs = b.op(
                e,
                OpKind::Intrinsic {
                    name: s_transmute,
                    types: vec![STR_REF, REF_SLICE_U8],
                    fallback: None,
                    args: vec![s],
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(bs)));
            b.finish()
        };
        assert!(pre_probe_may_produce_byte_view_seed(
            &intrinsic_transmute,
            &interns.types,
            &interns
        ));
    }
}
