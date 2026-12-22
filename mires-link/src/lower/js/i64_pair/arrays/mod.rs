//! Fixed-size non-escaping `[u64; N]` / `[i64; N]` array scalarization analysis and
//! scalar-slot / paired-`Int32Array` lowering helpers.

mod emit;
mod flat_refs;
mod flat_slice;
mod transfer;
mod worklist;

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, Proj, RBlockId, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, ConstTree, DropGlue};
use mires_object::jir::types::{FieldKey, TypeId, TypeKind, TypeTable};

use crate::lower::plan::Plan;
use crate::plan::flat_i64_array::{FlatI64ArrayInfo, FlatI64ArrayPlan};

use super::super::value;
use super::analyze::FuncUseIndex;
use super::{i64_signedness, is_i64};

pub(in super::super) use emit::{
    emit_assign_interleaved_pair, emit_assign_typed_array_pair, emit_pack_elems_to_interleaved,
    emit_pack_repeat_to_interleaved, emit_pack_typed_arrays_to_interleaved,
    emit_parallel_scalar_assigns, emit_unpack_bigint_array_to_interleaved,
    emit_unpack_bigint_array_to_slots, emit_unpack_bigint_array_to_typed_arrays,
    emit_unpack_interleaved_to_slots, emit_unpack_interleaved_to_typed_arrays,
};
pub(super) use transfer::{analyze_pair_arrays, analyze_pair_arrays_with_flat};

// ---------------------------------------------------------------------------------------------
// Per-function typed SSA analyses for `i64`/`u64`:
//   1. Non-escaping `[u64; N]` / `[i64; N]` array `(lo, hi)` scalarization (`PairArrayAnalysis`)
//   2. BigInt-native passthrough `ValueId`s (`bigint_native`)
//   3. Same-block `Div` + `Rem` fusion (`fused_divrem`)
// ---------------------------------------------------------------------------------------------

/// Maximum array length eligible for per-slot `(arr$k$lo, arr$k$hi)` scalarization.
const MAX_SCALAR_ARRAY_LEN: usize = 32;

/// Maximum array length eligible for paired `Int32Array(N)` `(arr$lo, arr$hi)` lowering.
const MAX_PAIR_ARRAY_LEN: usize = 256;

/// Backing storage root of a scalarized non-escaping `[u64; N]` / `[i64; N]` array or
/// whole-program `FlatI64ArrayPlan` interleaved `Int32Array(2 * N)` buffer.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(in super::super) enum PairArrayRoot {
    /// An unboxed storage cell of type `[u64; N]` / `[i64; N]`.
    Cell(CellId),
    /// A non-parameter SSA value of type `[u64; N]` / `[i64; N]`.
    Value(ValueId),
    /// A safe `&[u64; N]` / `&mut [u64; N]`, owned `[u64; N]`, non-scalarized cell, or place
    /// prefix whose type is committed in [`FlatI64ArrayPlan`] (interleaved `Int32Array(2 * N)`).
    FlatRef(ValueId),
}

/// How an interleaved `Int32Array(2 * N)` root obtains its runtime array expression.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum FlatRefBacking {
    /// Existing SSA value already holding the `Int32Array(2 * N)` (`&[u64; N]`, `&mut [u64; N]`,
    /// or owned `[u64; N]`).
    Value(ValueId),
    /// Non-scalarized cell of type `[u64; N]` / `[i64; N]` whose storage holds `Int32Array(2 * N)`.
    Cell(CellId),
    /// Multi-step `BorrowView` (`view_val`) whose first `prefix_len` projections land on the
    /// `FlatI64Array` `Int32Array(2 * N)` (e.g. `s.state[i]`).
    PlacePrefix {
        view_val: ValueId,
        prefix_len: usize,
    },
}

/// Lowering metadata for one `FlatI64ArrayPlan`-backed interleaved `Int32Array(2 * N)` root.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) struct FlatRefInfo {
    pub len: usize,
    pub elem_ty: TypeId,
    pub backing: FlatRefBacking,
}

/// Physical JavaScript storage chosen for a locally scalarized `[u64; N]` / `[i64; N]` array.
#[derive(Clone, Debug)]
pub(in super::super) enum PairArrayStorage {
    /// Constant-indexed only (`1 <= len <= 32`): each accessed slot `k` lives in two signed-`Int32`
    /// JS locals `(arr$k$lo, arr$k$hi)`.
    ScalarSlots {
        slots: BTreeMap<usize, (String, String)>,
    },
    /// Dynamically indexed (or `32 < len <= 256`): lives in two `Int32Array(len)` JS locals
    /// `(arr$lo, arr$hi)`.
    TypedArrays { lo_arr: String, hi_arr: String },
    /// Dynamically indexed (or `32 < len <= 256`) and feeds a committed `FlatI64Array` pack
    /// transfer: lives directly in a single interleaved `Int32Array(2 * len)` JS local (`arr$i32`)
    /// so the outgoing transfer can zero-copy move (or `.slice()`) without any copy loop.
    InterleavedTypedArray { arr: String },
}

/// Lowering metadata for one locally scalarized non-escaping `[u64; N]` / `[i64; N]` array.
#[derive(Clone, Debug)]
pub(in super::super) struct PairArrayInfo {
    pub len: usize,
    pub elem_ty: TypeId,
    pub storage: PairArrayStorage,
    /// For `PairArrayRoot::Cell`, whether every `CellAlloc` is immediately followed in the same
    /// block by a `CellStore` before any other op on the cell (so `CellAlloc` can omit redundant
    /// `Int32Array` allocation).
    pub skip_alloc_init: bool,
    /// Whether this array's type is committed in [`FlatI64ArrayPlan`] (so external source
    /// expressions are already interleaved `Int32Array(2 * N)` rather than `BigInt[]`).
    pub src_is_flat_i64: bool,
}

/// Unified resolved metadata covering both newly-declared local pair arrays (`ScalarSlots` /
/// `TypedArrays`) and existing whole-program `InterleavedInt32` buffers.
#[derive(Clone, Debug)]
pub(in super::super) enum ResolvedPairArrayInfo {
    Local(PairArrayInfo),
    InterleavedInt32(FlatRefInfo),
}

impl ResolvedPairArrayInfo {
    pub(in super::super) fn len(&self) -> usize {
        match self {
            Self::Local(info) => info.len,
            Self::InterleavedInt32(info) => info.len,
        }
    }

    pub(in super::super) fn elem_ty(&self) -> TypeId {
        match self {
            Self::Local(info) => info.elem_ty,
            Self::InterleavedInt32(info) => info.elem_ty,
        }
    }
}

/// How an element pointer (`&u64` / `&mut u64` / `&i64` / `&mut i64`) indexes into its scalarized
/// array root.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum PairArrayElemIndex {
    /// Compile-time constant index `0 <= k < len`.
    Const(usize),
    /// Runtime `usize` index evaluated inline from `ValueId` at its single `Deref`/`StoreThrough`.
    InlineDynamic(ValueId),
    /// Runtime `usize` index captured into the JS local of `ValueId` at its definition site.
    CapturedDynamic(ValueId),
}

/// Scalarized element pointer descriptor keyed by the pointer's `ValueId`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) struct PairArrayElemPtr {
    pub root: PairArrayRoot,
    pub index: PairArrayElemIndex,
}

/// How a non-inline or materialized dynamic element pointer initializes its index at its def site.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum DynElemPtrInit {
    Const(usize),
    FromIndexValue(ValueId),
    FromCapturedPtr(ValueId),
    Offset {
        base: PairArrayElemIndex,
        delta: ValueId,
    },
    /// The defining op (live wrapper `Field`, `ElemPtrFieldRef` `Deref`/`read_via_copy`, cell
    /// load, or CFG block parameter) already produces the integer index when lowered normally.
    NormalOp,
}

/// Per-function analysis results for non-escaping `[u64; N]` / `[i64; N]` array scalarization.
#[derive(Clone, Debug, Default)]
pub(in super::super) struct PairArrayAnalysis {
    pub arrays: BTreeMap<PairArrayRoot, PairArrayInfo>,
    /// `Move` aliases of a `PairArrayRoot::Value` (emit nothing at definition).
    pub whole_val_aliases: BTreeMap<ValueId, PairArrayRoot>,
    /// Whole-array `&[u64; N]` / `&mut [u64; N]` pointers to a scalarized root.
    pub whole_ptrs: BTreeMap<ValueId, PairArrayRoot>,
    /// Element `&u64` / `&mut u64` / `&i64` / `&mut i64` pointers into a scalarized root.
    pub elem_ptrs: BTreeMap<ValueId, PairArrayElemPtr>,
    /// Initialization sources for materialized element pointers (`CapturedDynamic` and inline
    /// offsets / materialized inline pointers).
    pub dyn_ptr_inits: BTreeMap<ValueId, DynElemPtrInit>,
    /// Single-use whole-array initializers (`Repeat`/`Aggregate`/`Const`/inline `Copy`) consumed
    /// directly by a `CellStore`/`StoreThrough` into a scalarized root without allocating a JS array.
    pub virtual_inits: BTreeSet<ValueId>,
    /// Intermediate whole-array transfer values (`CellLoad`/`Deref`/`Copy`/`Move`/`Transmute`)
    /// whose transitive uses only feed another surviving `PairArray` root's init or whole-store.
    pub pair_array_transfers: BTreeMap<ValueId, PairArrayRoot>,
    /// Whole-array transfers from a locally scalarized `PairArray` into an escaping value whose
    /// type is committed in [`FlatI64ArrayPlan`], emitted directly as a zero-BigInt pack into
    /// `new Int32Array(2 * N)`.
    pub flat_pack_transfers: BTreeMap<ValueId, PairArrayRoot>,
    /// Subset of `flat_pack_transfers` backed by `PairArrayStorage::InterleavedTypedArray` whose
    /// source root is proven dead along every forward CFG path until its own fresh re-allocation,
    /// allowing zero-copy move (`arr`) instead of `arr.slice()`.
    pub flat_pack_move_ok: BTreeSet<ValueId>,
    /// Whole-program `FlatI64ArrayPlan` interleaved `Int32Array(2 * N)` roots.
    ///
    /// Kept separate from `arrays` so `function.rs` / `null_niche.rs` / `emit/ops.rs` never
    /// declare or initialize existing SSA values as new local variables.
    pub flat_refs: BTreeMap<ValueId, FlatRefInfo>,
    /// Existing `&[u64; N]` / `&mut [u64; N]` SSA values used for whole-array `Deref`/`StoreThrough`
    /// against an interleaved `Int32Array(2 * N)` (`ptr -> key in flat_refs`). Never skipped!
    pub flat_whole_ptrs: BTreeMap<ValueId, ValueId>,
    /// Skipped `PtrMetadata`-only or local read-only coerced slice values (`&[u64]`, `*const [u64]`,
    /// `NonNull<[u64]>`) over a `FlatRef` (`slice_val -> array length N`).
    pub flat_meta_slices: BTreeMap<ValueId, usize>,
    /// Same-slice `ptr_offset_from` / `ptr_offset_from_unsigned` results lowered directly on
    /// integer element indices: `res -> (lhs, rhs, is_unsigned)`.
    pub flat_ptr_diffs: BTreeMap<ValueId, (PairArrayElemIndex, PairArrayElemIndex, bool)>,
    /// Same-slice pointer comparisons (`Eq`/`Ne`/`Lt`/`Le`/`Gt`/`Ge`) lowered directly on integer
    /// element indices: `res -> (op, lhs, rhs)`.
    pub flat_ptr_cmps: BTreeMap<ValueId, (BinaryOp, PairArrayElemIndex, PairArrayElemIndex)>,
    /// Dead wrapper aggregates (such as `core::array::from_fn`'s drop guard) and dead slice-field
    /// references whose transitive uses are strictly skipped/no-op.
    pub dead_wrappers: BTreeSet<ValueId>,
}

impl PairArrayAnalysis {
    pub(in super::super) fn is_empty(&self) -> bool {
        self.arrays.is_empty()
            && self.flat_refs.is_empty()
            && self.flat_meta_slices.is_empty()
            && self.flat_ptr_diffs.is_empty()
            && self.flat_ptr_cmps.is_empty()
            && self.flat_pack_transfers.is_empty()
            && self.dead_wrappers.is_empty()
    }

    pub(in super::super) fn get(&self, root: PairArrayRoot) -> Option<&PairArrayInfo> {
        self.arrays.get(&root)
    }

    pub(in super::super) fn resolve(&self, root: PairArrayRoot) -> Option<ResolvedPairArrayInfo> {
        match root {
            PairArrayRoot::FlatRef(key) => self
                .flat_refs
                .get(&key)
                .copied()
                .map(ResolvedPairArrayInfo::InterleavedInt32),
            other => self
                .arrays
                .get(&other)
                .cloned()
                .map(ResolvedPairArrayInfo::Local),
        }
    }

    pub(in super::super) fn transfer_source(&self, v: ValueId) -> Option<PairArrayRoot> {
        self.pair_array_transfers
            .get(&v)
            .copied()
            .or_else(|| self.whole_val_aliases.get(&v).copied())
            .or_else(|| {
                self.arrays
                    .contains_key(&PairArrayRoot::Value(v))
                    .then_some(PairArrayRoot::Value(v))
            })
    }

    pub(in super::super) fn is_skipped_decl(&self, v: ValueId) -> bool {
        self.arrays.contains_key(&PairArrayRoot::Value(v))
            || self.whole_val_aliases.contains_key(&v)
            || self.whole_ptrs.contains_key(&v)
            || self.virtual_inits.contains(&v)
            || self.pair_array_transfers.contains_key(&v)
            || self.flat_meta_slices.contains_key(&v)
            || self.dead_wrappers.contains(&v)
            || self.elem_ptrs.get(&v).is_some_and(
                |ep| !matches!(ep.index, PairArrayElemIndex::CapturedDynamic(c) if c == v),
            )
    }
}

/// Returns `Some(signed)` if `elem` is a 64-bit integer (or exact 8-byte transparent union wrapper
/// such as `MaybeUninit<u64>` / `MaybeUninit<i64>`).
fn pair_array_elem_signedness(table: &TypeTable, elem: TypeId) -> Option<bool> {
    if table.crosses_transparent_union(elem)
        && (value::size_of(table, elem) != Some(8)
            || value::size_of(table, table.peeled(elem)) != Some(8))
    {
        return None;
    }
    i64_signedness(table, elem)
}

/// Returns `Some((signed, len, elem_ty))` if `ty` is a fixed-size `[u64; N]` / `[i64; N]` array
/// (including `[MaybeUninit<u64|i64>; N]` and exact-size transparent union wrappers thereof) with
/// `1 <= N <= MAX_PAIR_ARRAY_LEN`.
fn pair_array_ty_info(table: &TypeTable, ty: TypeId) -> Option<(bool, usize, TypeId)> {
    let peeled = table.peeled(ty);
    let TypeKind::Array { element, length } = &table.get(peeled)?.kind else {
        return None;
    };
    if *length == 0 || *length > MAX_PAIR_ARRAY_LEN as u64 {
        return None;
    }
    let expected_bytes = length.checked_mul(8)?;
    if table.crosses_transparent_union(ty)
        && (value::size_of(table, ty) != Some(expected_bytes)
            || value::size_of(table, peeled) != Some(expected_bytes))
    {
        return None;
    }
    let signed = pair_array_elem_signedness(table, *element)?;
    Some((signed, *length as usize, *element))
}

/// Resolves a compile-time `usize` constant value from a `ValueId` without length clamping.
fn const_usize_val(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    mut v: ValueId,
) -> Option<usize> {
    for _ in 0..8 {
        let (bi, oi) = defs.get(v).copied().flatten()?;
        let op = func.blocks.get(RBlockId(bi))?.op(oi as usize)?;
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, width }) => {
                let raw = width.truncate(*bits);
                return usize::try_from(raw).ok();
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return None,
        }
    }
    None
}

/// Resolves a compile-time signed/unsigned integer offset from a `ValueId` (sign-extending signed
/// `isize` constants such as `-1isize` so pointer subtraction folds accurately).
fn const_offset_i128(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    mut v: ValueId,
) -> Option<i128> {
    for _ in 0..8 {
        let (bi, oi) = defs.get(v).copied().flatten()?;
        let op = func.blocks.get(RBlockId(bi))?.op(oi as usize)?;
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, width }) => {
                let raw = width.truncate(*bits);
                let (signed, width_bits) = table
                    .int_info(func.values[v].ty)
                    .unwrap_or((false, width.bits()));
                return Some(value::resign(signed, width_bits, raw));
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return None,
        }
    }
    None
}

/// Resolves a compile-time `usize` / integer constant index `< len` from a `ValueId`.
fn const_usize_index(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    v: ValueId,
    len: usize,
) -> Option<usize> {
    const_usize_val(func, defs, v).filter(|&idx| idx < len)
}

/// Checks whether `tail` consists solely of transparent `Proj::Field` projections preserving an
/// `i64`/`u64` type.
fn trailing_transparent_i64_fields(table: &TypeTable, mut ty: TypeId, tail: &[Proj]) -> bool {
    for step in tail {
        let Proj::Field {
            field,
            ty: field_ty,
        } = *step
        else {
            return false;
        };
        let is_transparent = table
            .field(ty, None, mires_object::jir::types::FieldIdx(field))
            .is_some_and(|fd| fd.key == FieldKey::Transparent);
        if !is_transparent || !is_i64(table, field_ty) {
            return false;
        }
        ty = field_ty;
    }
    true
}

/// Classifies a single array indexing projection step (plus optional trailing transparent `i64`
/// fields) into either a compile-time slot `k < len` or a runtime index `ValueId`.
enum RawArrayStep {
    Const(usize),
    Dynamic(ValueId),
}

fn classify_array_elem_path(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    elem_ty: TypeId,
    len: usize,
    path: &[Proj],
) -> Option<RawArrayStep> {
    let (first, tail) = path.split_first()?;
    if !trailing_transparent_i64_fields(table, elem_ty, tail) {
        return None;
    }
    match *first {
        Proj::ConstantIndex {
            offset, from_end, ..
        } => {
            let idx = if from_end {
                (len as u64).checked_sub(offset)? as usize
            } else {
                usize::try_from(offset).ok()?
            };
            (idx < len).then_some(RawArrayStep::Const(idx))
        }
        Proj::Index(idx_val) => {
            if let Some(k) = const_usize_index(func, defs, idx_val, len) {
                Some(RawArrayStep::Const(k))
            } else {
                Some(RawArrayStep::Dynamic(idx_val))
            }
        }
        _ => None,
    }
}

#[derive(Clone, Copy)]
enum ElemPtrOrigin {
    Const(usize),
    DynamicDirect(ValueId),
    DynamicAlias(ValueId),
    Offset { base: ValueId, delta: ValueId },
    NormalOp,
}

#[derive(Clone, Copy)]
enum DirectTransferSink {
    Cell(CellId),
    WholePtr(ValueId),
}

struct PairArrayCandidate {
    len: usize,
    elem_ty: TypeId,
    skip_alloc_init: bool,
    whole_vals: BTreeSet<ValueId>,
    whole_ptrs: BTreeSet<ValueId>,
    dead_wrappers: BTreeSet<ValueId>,
    resolved_elem_ptrs: BTreeMap<ValueId, PairArrayElemIndex>,
    dyn_ptr_inits: BTreeMap<ValueId, DynElemPtrInit>,
    const_slots: BTreeSet<usize>,
    has_dynamic_index: bool,
    store_sources: Vec<(RBlockId, usize, ValueId)>,
    whole_reads: Vec<(RBlockId, usize, ValueId)>,
    direct_sinks: Vec<(RBlockId, usize, DirectTransferSink)>,
    write_sites: Vec<(RBlockId, usize)>,
}

struct PairArrayAnalyzeCx<'a> {
    func: &'a Func,
    plan: &'a Plan,
    table: &'a TypeTable,
    interns: &'a Interns,
    defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    uses: &'a FuncUseIndex,
    flat_i64_array: Option<&'a FlatI64ArrayPlan>,
}

fn flat_ref_ptr_info(
    flat_plan: Option<&FlatI64ArrayPlan>,
    table: &TypeTable,
    ty: TypeId,
) -> Option<FlatI64ArrayInfo> {
    let fp = flat_plan?;
    if fp.is_empty() {
        return None;
    }
    let peeled = table.peeled(ty);
    let TypeKind::Reference { pointee, .. } = table.get(peeled)?.kind else {
        return None;
    };
    fp.info(table, pointee)
}

fn is_const_pair_array_tree(tree: &ConstTree, len: usize) -> bool {
    match tree {
        ConstTree::Aggregate(elems) | ConstTree::Slice(elems) => elems.len() == len,
        ConstTree::Unit => true,
        _ => false,
    }
}

fn op_is_mem_write_free(op: &Op) -> bool {
    matches!(
        op.kind,
        OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::CellAlloc(_)
            | OpKind::BorrowView { .. }
            | OpKind::Unary { .. }
            | OpKind::Binary { .. }
            | OpKind::Cast { .. }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
    )
}
