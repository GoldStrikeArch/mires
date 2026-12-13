//! Fixed-size non-escaping `[u64; N]` / `[i64; N]` array scalarization analysis and
//! scalar-slot / paired-`Int32Array` lowering helpers.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use mires_jir_ssa::repr::{
    BlockTarget, Carrier, CellId, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId,
};
use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree, DropGlue, UnaryOp};
use mires_object::jir::types::{AdtKind, FieldKey, IntRepr, TypeId, TypeKind, TypeTable};

use crate::lower::plan::Plan;
use crate::plan::flat_i64_array::{FlatI64ArrayInfo, FlatI64ArrayPlan};

use super::super::{ast_util, value, JsCx};
use super::analyze::FuncUseIndex;
use super::carriers::{const_i32, discard_effect, materialize, BigIntExpr, I64PairExpr};
use super::{i64_signedness, is_i64};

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
            OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                let raw = if *bytes > 0 && *bytes < 16 {
                    *bits & ((1u128 << (u32::from(*bytes) * 8)) - 1)
                } else {
                    *bits
                };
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
            OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                let raw = if *bytes > 0 && *bytes < 16 {
                    *bits & ((1u128 << (u32::from(*bytes) * 8)) - 1)
                } else {
                    *bits
                };
                let (signed, width_bits) = table
                    .int_info(func.values[v].ty)
                    .unwrap_or((false, u32::from(*bytes) * 8));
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
            .field(ty, None, field)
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

struct PairArrayWorklist {
    len: usize,
    elem_ty: TypeId,
    whole_vals: BTreeSet<ValueId>,
    whole_ptrs: BTreeSet<ValueId>,
    dead_wrappers: BTreeSet<ValueId>,
    live_wrappers: BTreeMap<ValueId, BTreeSet<u32>>,
    live_wrapper_refs: BTreeMap<ValueId, BTreeSet<u32>>,
    live_wrapper_cells: BTreeMap<CellId, BTreeSet<u32>>,
    ptr_field_refs: BTreeSet<ValueId>,
    pending_guard_field_writes: Vec<(ValueId, u32, ValueId)>,
    pending_ptr_field_stores: Vec<(ValueId, ValueId)>,
    pending_guard_ref_stores: Vec<(ValueId, ValueId)>,
    pending_guard_cell_stores: Vec<(CellId, ValueId)>,
    elem_ptrs: BTreeMap<ValueId, ElemPtrOrigin>,
    const_slots: BTreeSet<usize>,
    has_dynamic_index: bool,
    has_elem_access: bool,
    skip_alloc_init: bool,
    store_sources: Vec<(RBlockId, usize, ValueId)>,
    whole_reads: Vec<(RBlockId, usize, ValueId)>,
    direct_sinks: Vec<(RBlockId, usize, DirectTransferSink)>,
    write_sites: Vec<(RBlockId, usize)>,
    q_vals: Vec<ValueId>,
    q_whole_ptrs: Vec<ValueId>,
    q_elem_ptrs: Vec<ValueId>,
    q_live_wrappers: Vec<ValueId>,
    q_live_wrapper_refs: Vec<ValueId>,
    q_live_wrapper_cells: Vec<CellId>,
    q_ptr_field_refs: Vec<ValueId>,
}

impl PairArrayWorklist {
    fn new(len: usize, elem_ty: TypeId) -> Self {
        Self {
            len,
            elem_ty,
            whole_vals: BTreeSet::new(),
            whole_ptrs: BTreeSet::new(),
            dead_wrappers: BTreeSet::new(),
            live_wrappers: BTreeMap::new(),
            live_wrapper_refs: BTreeMap::new(),
            live_wrapper_cells: BTreeMap::new(),
            ptr_field_refs: BTreeSet::new(),
            pending_guard_field_writes: Vec::new(),
            pending_ptr_field_stores: Vec::new(),
            pending_guard_ref_stores: Vec::new(),
            pending_guard_cell_stores: Vec::new(),
            elem_ptrs: BTreeMap::new(),
            const_slots: BTreeSet::new(),
            has_dynamic_index: false,
            has_elem_access: false,
            skip_alloc_init: false,
            store_sources: Vec::new(),
            whole_reads: Vec::new(),
            direct_sinks: Vec::new(),
            write_sites: Vec::new(),
            q_vals: Vec::new(),
            q_whole_ptrs: Vec::new(),
            q_elem_ptrs: Vec::new(),
            q_live_wrappers: Vec::new(),
            q_live_wrapper_refs: Vec::new(),
            q_live_wrapper_cells: Vec::new(),
            q_ptr_field_refs: Vec::new(),
        }
    }

    fn record_live_wrapper(&mut self, v: ValueId, fields: BTreeSet<u32>) {
        let entry = self.live_wrappers.entry(v).or_default();
        let before = entry.len();
        entry.extend(fields);
        if before == 0 || entry.len() > before {
            self.q_live_wrappers.push(v);
        }
    }

    fn record_live_wrapper_ref(&mut self, v: ValueId, fields: BTreeSet<u32>) {
        let entry = self.live_wrapper_refs.entry(v).or_default();
        let before = entry.len();
        entry.extend(fields);
        if before == 0 || entry.len() > before {
            self.q_live_wrapper_refs.push(v);
        }
    }

    fn record_live_wrapper_cell(&mut self, c: CellId, fields: BTreeSet<u32>) {
        let entry = self.live_wrapper_cells.entry(c).or_default();
        let before = entry.len();
        entry.extend(fields);
        if before == 0 || entry.len() > before {
            self.q_live_wrapper_cells.push(c);
        }
    }

    fn record_ptr_field_ref(&mut self, cx: &PairArrayAnalyzeCx<'_>, v: ValueId) -> Option<()> {
        if cx.uses.term_used[v.0 as usize] {
            return None;
        }
        if self.ptr_field_refs.insert(v) {
            self.q_ptr_field_refs.push(v);
        }
        Some(())
    }

    fn record_borrow(
        &mut self,
        cx: &PairArrayAnalyzeCx<'_>,
        res: ValueId,
        path: &[Proj],
    ) -> Option<()> {
        if cx.uses.term_used[res.0 as usize] {
            return None;
        }
        if path.is_empty() {
            if self.whole_ptrs.insert(res) {
                self.q_whole_ptrs.push(res);
            }
            return Some(());
        }
        let step =
            classify_array_elem_path(cx.func, cx.table, cx.defs, self.elem_ty, self.len, path)?;
        let origin = match step {
            RawArrayStep::Const(k) => {
                self.const_slots.insert(k);
                ElemPtrOrigin::Const(k)
            }
            RawArrayStep::Dynamic(idx_v) => {
                self.has_dynamic_index = true;
                ElemPtrOrigin::DynamicDirect(idx_v)
            }
        };
        if self.elem_ptrs.insert(res, origin).is_none() {
            self.q_elem_ptrs.push(res);
        }
        Some(())
    }

    fn seed(&mut self, cx: &PairArrayAnalyzeCx<'_>, root: PairArrayRoot) -> Option<()> {
        match root {
            PairArrayRoot::Value(v) => {
                self.whole_vals.insert(v);
                self.q_vals.push(v);
            }
            PairArrayRoot::FlatRef(_) => return None,
            PairArrayRoot::Cell(cell) => {
                let ops = &cx.uses.cell_ops[cell.0 as usize];
                let mut saw_alloc = false;
                let mut all_allocs_have_store = true;
                for (pos, &(bi, oi)) in ops.iter().enumerate() {
                    let op = cx.func.blocks[bi].op(oi)?;
                    match &op.kind {
                        OpKind::CellAlloc(c) if *c == cell => {
                            saw_alloc = true;
                            let next_is_same_block_store =
                                ops.get(pos + 1).is_some_and(|&(nbi, noi)| {
                                    nbi == bi
                                        && matches!(
                                            cx.func.blocks[nbi].op(noi).map(|o| &o.kind),
                                            Some(OpKind::CellStore { cell: sc, .. }) if *sc == cell
                                        )
                                });
                            if !next_is_same_block_store {
                                all_allocs_have_store = false;
                            }
                        }
                        OpKind::CellStore { cell: c, v } if *c == cell => {
                            self.store_sources.push((bi, oi, *v));
                            self.write_sites.push((bi, oi));
                        }
                        OpKind::CellLoad(c) if *c == cell => {
                            let res = op.result?;
                            let (_, res_len, _) =
                                pair_array_ty_info(cx.table, cx.func.values[res].ty)?;
                            if res_len != self.len {
                                return None;
                            }
                            self.whole_reads.push((bi, oi, res));
                        }
                        OpKind::Drop {
                            root: Root::Cell(c),
                            glue: DropGlue::None,
                            ..
                        } if *c == cell => {}
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(c),
                            path,
                            ..
                        } if *c == cell => {
                            self.record_borrow(cx, op.result?, path)?;
                        }
                        _ => return None,
                    }
                }
                self.skip_alloc_init = saw_alloc && all_allocs_have_store;
            }
        }
        Some(())
    }

    fn drain_vals(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(w) = self.q_vals.pop() {
            if cx.uses.term_used[w.0 as usize] {
                return None;
            }
            for &(bi, oi) in &cx.uses.val_uses[w.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::Move(src) if *src == w => {
                        let res = op.result?;
                        if self.whole_vals.insert(res) {
                            self.q_vals.push(res);
                        }
                    }
                    OpKind::Copy(src) if *src == w => {
                        let res = op.result?;
                        let (_, res_len, _) = pair_array_ty_info(cx.table, cx.func.values[res].ty)?;
                        if res_len != self.len {
                            return None;
                        }
                        self.whole_reads.push((bi, oi, res));
                    }
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: src,
                        to,
                        ..
                    } if *src == w => {
                        let res = op.result?;
                        let (_, to_len, _) = pair_array_ty_info(cx.table, *to)?;
                        if to_len != self.len {
                            return None;
                        }
                        self.whole_reads.push((bi, oi, res));
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.as_slice() == [w]
                            && matches!(
                                cx.interns.str(*name),
                                Some("transmute" | "transmute_unchecked")
                            ) =>
                    {
                        let res = op.result?;
                        let (_, res_len, _) = pair_array_ty_info(cx.table, cx.func.values[res].ty)?;
                        if res_len != self.len {
                            return None;
                        }
                        self.whole_reads.push((bi, oi, res));
                    }
                    OpKind::CellStore { cell, v } if *v == w => {
                        self.direct_sinks
                            .push((bi, oi, DirectTransferSink::Cell(*cell)));
                    }
                    OpKind::StoreThrough { ptr, v } if *v == w && *ptr != w => {
                        self.direct_sinks
                            .push((bi, oi, DirectTransferSink::WholePtr(*ptr)));
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == w && path.is_empty() => {}
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == w => {
                        self.record_borrow(cx, op.result?, path)?;
                    }
                    _ => return None,
                }
            }
        }
        Some(())
    }

    fn drain_whole_ptrs(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(p) = self.q_whole_ptrs.pop() {
            if cx.uses.term_used[p.0 as usize] {
                return None;
            }
            for &(bi, oi) in &cx.uses.val_uses[p.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == p => {
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        if self.whole_ptrs.insert(res) {
                            self.q_whole_ptrs.push(res);
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == p && path.is_empty() => {}
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v,
                        ..
                    } if *v == p => {
                        let res = op.result?;
                        let is_slice = value::pointee_of(cx.table, cx.func.values[p].ty)
                            .and_then(|pt| value::kind(cx.table, cx.table.peeled(pt)))
                            .is_some_and(|k| matches!(k, TypeKind::Slice(_)));
                        if !is_slice && !cx.table.is_zst(cx.func.values[res].ty) {
                            return None;
                        }
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.as_slice() == [p]
                            && cx.interns.str(*name) == Some("ptr_metadata") =>
                    {
                        let res = op.result?;
                        let is_slice = value::pointee_of(cx.table, cx.func.values[p].ty)
                            .and_then(|pt| value::kind(cx.table, cx.table.peeled(pt)))
                            .is_some_and(|k| matches!(k, TypeKind::Slice(_)));
                        if !is_slice && !cx.table.is_zst(cx.func.values[res].ty) {
                            return None;
                        }
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.len() == 2
                            && args[0] == p
                            && args[1] != p
                            && cx.interns.str(*name) == Some("slice_get_unchecked") =>
                    {
                        let idx_v = args[1];
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize]
                            || cx.table.int_repr(cx.func.values[idx_v].ty) != IntRepr::Number
                        {
                            return None;
                        }
                        let Some(TypeKind::Slice(slice_elem)) =
                            value::pointee_of(cx.table, cx.table.peeled(cx.func.values[p].ty))
                                .and_then(|pt| value::kind(cx.table, cx.table.peeled(pt)))
                        else {
                            return None;
                        };
                        pair_array_elem_signedness(cx.table, *slice_elem)?;
                        let res_pointee =
                            value::pointee_of(cx.table, cx.table.peeled(cx.func.values[res].ty))?;
                        pair_array_elem_signedness(cx.table, res_pointee)?;
                        let origin =
                            if let Some(k) = const_usize_index(cx.func, cx.defs, idx_v, self.len) {
                                self.const_slots.insert(k);
                                ElemPtrOrigin::Const(k)
                            } else {
                                self.has_dynamic_index = true;
                                ElemPtrOrigin::DynamicDirect(idx_v)
                            };
                        if self.elem_ptrs.insert(res, origin).is_none() {
                            self.q_elem_ptrs.push(res);
                        }
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field,
                        fields,
                    } if fields.contains(&p) => {
                        let res = op.result?;
                        if let Some(dead) = collect_dead_wrapper_chain(cx, res) {
                            self.dead_wrappers.extend(dead);
                        } else if *variant == 0
                            && active_field.is_none()
                            && flat_is_multi_field_wrapper_ty(cx.table, *ty)
                        {
                            if cx.uses.term_used[res.0 as usize] {
                                return None;
                            }
                            let ptr_fields: BTreeSet<u32> = fields
                                .iter()
                                .enumerate()
                                .filter_map(|(i, &f)| (f == p).then_some(i as u32))
                                .collect();
                            self.record_live_wrapper(res, ptr_fields);
                        } else {
                            return None;
                        }
                    }
                    OpKind::SetField {
                        base,
                        variant: None,
                        field,
                        v,
                    } if *v == p && *base != p => {
                        self.pending_guard_field_writes.push((*base, *field, p));
                    }
                    OpKind::SliceView { ptr, len } if *ptr == p && *len != p => {
                        if const_usize_val(cx.func, cx.defs, *len) != Some(self.len) {
                            return None;
                        }
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        let Some(TypeKind::Slice(elem)) =
                            value::pointee_of(cx.table, cx.table.peeled(cx.func.values[res].ty))
                                .and_then(|pt| value::kind(cx.table, cx.table.peeled(pt)))
                        else {
                            return None;
                        };
                        pair_array_elem_signedness(cx.table, *elem)?;
                        if self.whole_ptrs.insert(res) {
                            self.q_whole_ptrs.push(res);
                        }
                    }
                    OpKind::Deref(ptr) if *ptr == p => {
                        let res = op.result?;
                        let (_, res_len, _) = pair_array_ty_info(cx.table, cx.func.values[res].ty)?;
                        if res_len != self.len {
                            return None;
                        }
                        self.whole_reads.push((bi, oi, res));
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.as_slice() == [p]
                            && cx.interns.str(*name) == Some("read_via_copy") =>
                    {
                        let res = op.result?;
                        let (_, res_len, _) = pair_array_ty_info(cx.table, cx.func.values[res].ty)?;
                        if res_len != self.len {
                            return None;
                        }
                        self.whole_reads.push((bi, oi, res));
                    }
                    OpKind::StoreThrough { ptr, v } if *v == p && *ptr != p => {
                        self.pending_ptr_field_stores.push((*ptr, p));
                    }
                    OpKind::StoreThrough { ptr, v } if *ptr == p && *v != p => {
                        let pointee =
                            value::pointee_of(cx.table, cx.table.peeled(cx.func.values[p].ty))?;
                        let (_, p_len, _) = pair_array_ty_info(cx.table, cx.table.peeled(pointee))?;
                        if p_len != self.len {
                            return None;
                        }
                        self.store_sources.push((bi, oi, *v));
                        self.write_sites.push((bi, oi));
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == p => {
                        let (Proj::Deref, rest) = path.split_first()? else {
                            return None;
                        };
                        self.record_borrow(cx, op.result?, rest)?;
                    }
                    OpKind::Cast {
                        kind:
                            kind @ (CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype),
                        v: src,
                        to,
                        ..
                    } if *src == p => {
                        let raw_to_pointee = value::pointee_of(cx.table, cx.table.peeled(*to))?;
                        let to_pointee = cx.table.peeled(raw_to_pointee);
                        let preserves_whole = match pair_array_ty_info(cx.table, to_pointee) {
                            Some((_, to_len, _)) => to_len == self.len,
                            None => matches!(
                                cx.table.get(to_pointee).map(|d| &d.kind),
                                Some(TypeKind::Slice(elem))
                                    if pair_array_elem_signedness(cx.table, *elem).is_some()
                            ),
                        };
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        if preserves_whole {
                            if self.whole_ptrs.insert(res) {
                                self.q_whole_ptrs.push(res);
                            }
                        } else if matches!(kind, CastKind::PtrToPtr | CastKind::PointerCoercion)
                            && pair_array_elem_signedness(cx.table, raw_to_pointee).is_some()
                        {
                            if self
                                .elem_ptrs
                                .insert(res, ElemPtrOrigin::Const(0))
                                .is_none()
                            {
                                self.q_elem_ptrs.push(res);
                            }
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
        }
        Some(())
    }

    fn drain_elem_ptrs(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(ep) = self.q_elem_ptrs.pop() {
            if cx.uses.term_used[ep.0 as usize] {
                return None;
            }
            let origin = *self.elem_ptrs.get(&ep)?;
            if !cx.uses.val_uses[ep.0 as usize].is_empty()
                && !cx.plan.inline.contains(&ep)
                && !cx.plan.names.contains_key(&ep)
            {
                return None;
            }
            let next_origin = match origin {
                ElemPtrOrigin::Const(k) => ElemPtrOrigin::Const(k),
                ElemPtrOrigin::DynamicDirect(_) | ElemPtrOrigin::DynamicAlias(_) => {
                    ElemPtrOrigin::DynamicAlias(ep)
                }
                ElemPtrOrigin::Offset { .. } | ElemPtrOrigin::NormalOp => return None,
            };
            for &(bi, oi) in &cx.uses.val_uses[ep.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == ep => {
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        if self.elem_ptrs.insert(res, next_origin).is_none() {
                            self.q_elem_ptrs.push(res);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == ep => {
                        let (Proj::Deref, rest) = path.split_first()? else {
                            return None;
                        };
                        let pt = value::pointee_of(cx.table, cx.func.values[ep].ty)
                            .unwrap_or(self.elem_ty);
                        if !trailing_transparent_i64_fields(cx.table, pt, rest) {
                            return None;
                        }
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        if self.elem_ptrs.insert(res, next_origin).is_none() {
                            self.q_elem_ptrs.push(res);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                        v: src,
                        to,
                        ..
                    } if *src == ep => {
                        let to_pointee = value::pointee_of(cx.table, cx.table.peeled(*to))?;
                        pair_array_elem_signedness(cx.table, to_pointee)?;
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        if self.elem_ptrs.insert(res, next_origin).is_none() {
                            self.q_elem_ptrs.push(res);
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        r,
                        ..
                    } if *l == ep && *r != ep => {
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize]
                            || cx.table.int_repr(cx.func.values[*r].ty) != IntRepr::Number
                        {
                            return None;
                        }
                        let to_pointee =
                            value::pointee_of(cx.table, cx.table.peeled(cx.func.values[res].ty))?;
                        pair_array_elem_signedness(cx.table, to_pointee)?;
                        let offset_origin = match origin {
                            ElemPtrOrigin::Const(c) => {
                                if let Some(k) = const_usize_index(cx.func, cx.defs, *r, self.len) {
                                    let sum = c.checked_add(k).filter(|&s| s < self.len)?;
                                    ElemPtrOrigin::Const(sum)
                                } else if c == 0 {
                                    self.has_dynamic_index = true;
                                    ElemPtrOrigin::DynamicDirect(*r)
                                } else {
                                    return None;
                                }
                            }
                            ElemPtrOrigin::DynamicDirect(_)
                            | ElemPtrOrigin::DynamicAlias(_)
                            | ElemPtrOrigin::Offset { .. }
                            | ElemPtrOrigin::NormalOp => {
                                return None;
                            }
                        };
                        if self.elem_ptrs.insert(res, offset_origin).is_none() {
                            self.q_elem_ptrs.push(res);
                        }
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.len() == 2
                            && args[0] == ep
                            && args[1] != ep
                            && matches!(cx.interns.str(*name), Some("offset" | "arith_offset")) =>
                    {
                        let idx_v = args[1];
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize]
                            || cx.table.int_repr(cx.func.values[idx_v].ty) != IntRepr::Number
                        {
                            return None;
                        }
                        let to_pointee =
                            value::pointee_of(cx.table, cx.table.peeled(cx.func.values[res].ty))?;
                        pair_array_elem_signedness(cx.table, to_pointee)?;
                        let offset_origin = match origin {
                            ElemPtrOrigin::Const(c) => {
                                if let Some(k) =
                                    const_usize_index(cx.func, cx.defs, idx_v, self.len)
                                {
                                    let sum = c.checked_add(k).filter(|&s| s < self.len)?;
                                    ElemPtrOrigin::Const(sum)
                                } else if c == 0 {
                                    self.has_dynamic_index = true;
                                    ElemPtrOrigin::DynamicDirect(idx_v)
                                } else {
                                    return None;
                                }
                            }
                            ElemPtrOrigin::DynamicDirect(_)
                            | ElemPtrOrigin::DynamicAlias(_)
                            | ElemPtrOrigin::Offset { .. }
                            | ElemPtrOrigin::NormalOp => {
                                return None;
                            }
                        };
                        if self.elem_ptrs.insert(res, offset_origin).is_none() {
                            self.q_elem_ptrs.push(res);
                        }
                    }
                    OpKind::Deref(ptr) if *ptr == ep => {
                        pair_array_elem_signedness(cx.table, cx.func.values[op.result?].ty)?;
                        if let ElemPtrOrigin::Const(k) = origin {
                            self.const_slots.insert(k);
                        }
                        self.has_elem_access = true;
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.as_slice() == [ep]
                            && cx.interns.str(*name) == Some("read_via_copy") =>
                    {
                        pair_array_elem_signedness(cx.table, cx.func.values[op.result?].ty)?;
                        if let ElemPtrOrigin::Const(k) = origin {
                            self.const_slots.insert(k);
                        }
                        self.has_elem_access = true;
                    }
                    OpKind::StoreThrough { ptr, v } if *ptr == ep && *v != ep => {
                        pair_array_elem_signedness(cx.table, cx.func.values[*v].ty)?;
                        if let ElemPtrOrigin::Const(k) = origin {
                            self.const_slots.insert(k);
                        }
                        self.has_elem_access = true;
                        self.write_sites.push((bi, oi));
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.len() == 2
                            && args[0] == ep
                            && args[1] != ep
                            && cx.interns.str(*name) == Some("write_via_move") =>
                    {
                        pair_array_elem_signedness(cx.table, cx.func.values[args[1]].ty)?;
                        if op
                            .result
                            .is_some_and(|r| !cx.table.is_zst(cx.func.values[r].ty))
                        {
                            return None;
                        }
                        if let ElemPtrOrigin::Const(k) = origin {
                            self.const_slots.insert(k);
                        }
                        self.has_elem_access = true;
                        self.write_sites.push((bi, oi));
                    }
                    OpKind::SliceView { ptr, len }
                        if *ptr == ep
                            && *len != ep
                            && matches!(origin, ElemPtrOrigin::Const(0)) =>
                    {
                        if const_usize_val(cx.func, cx.defs, *len) != Some(self.len) {
                            return None;
                        }
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        let Some(TypeKind::Slice(elem)) =
                            value::pointee_of(cx.table, cx.table.peeled(cx.func.values[res].ty))
                                .and_then(|pt| value::kind(cx.table, cx.table.peeled(pt)))
                        else {
                            return None;
                        };
                        pair_array_elem_signedness(cx.table, *elem)?;
                        if self.whole_ptrs.insert(res) {
                            self.q_whole_ptrs.push(res);
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == ep && path.is_empty() => {}
                    _ => return None,
                }
            }
        }
        Some(())
    }

    fn step_guard_borrow(
        &mut self,
        cx: &PairArrayAnalyzeCx<'_>,
        root_v: Option<ValueId>,
        ptr_fields: &BTreeSet<u32>,
        is_ref: bool,
        path: &[Proj],
        op: &Op,
    ) -> Option<()> {
        let res = op.result?;
        let rest = if is_ref {
            let (Proj::Deref, tail) = path.split_first()? else {
                return None;
            };
            tail
        } else {
            path
        };
        if rest.is_empty() {
            if cx.uses.term_used[res.0 as usize] {
                return None;
            }
            self.record_live_wrapper_ref(res, ptr_fields.clone());
            return Some(());
        }
        let (Proj::Field { field, .. }, tail) = rest.split_first()? else {
            return None;
        };
        if !ptr_fields.contains(field) {
            if path
                .iter()
                .any(|p| matches!(p, Proj::Index(iv) if Some(*iv) == root_v))
            {
                return None;
            }
            return Some(());
        }
        if tail.is_empty() {
            return self.record_ptr_field_ref(cx, res);
        }
        let (Proj::Deref, after_deref) = tail.split_first()? else {
            return None;
        };
        self.record_borrow(cx, res, after_deref)
    }

    fn drain_live_wrappers(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(w) = self.q_live_wrappers.pop() {
            if cx.uses.term_used[w.0 as usize] {
                return None;
            }
            let ptr_fields = self.live_wrappers.get(&w)?.clone();
            for &(bi, oi) in &cx.uses.val_uses[w.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue: DropGlue::None,
                        ..
                    } if *r == w => {}
                    OpKind::Intrinsic { name, args, .. }
                        if args.as_slice() == [w]
                            && cx.interns.str(*name) == Some("forget")
                            && op
                                .result
                                .is_none_or(|r| cx.table.is_zst(cx.func.values[r].ty)) => {}
                    OpKind::Copy(src) | OpKind::Move(src) if *src == w => {
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        self.record_live_wrapper(res, ptr_fields.clone());
                    }
                    OpKind::CellStore { cell, v } if *v == w => {
                        self.record_live_wrapper_cell(*cell, ptr_fields.clone());
                        self.pending_guard_cell_stores.push((*cell, w));
                    }
                    OpKind::StoreThrough { ptr, v } if *v == w && *ptr != w => {
                        self.pending_guard_ref_stores.push((*ptr, w));
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } if *base == w => {
                        if ptr_fields.contains(field) {
                            let res = op.result?;
                            if cx.uses.term_used[res.0 as usize] {
                                return None;
                            }
                            if self.whole_ptrs.insert(res) {
                                self.q_whole_ptrs.push(res);
                            }
                        }
                    }
                    OpKind::SetField {
                        base,
                        variant: None,
                        field,
                        v: rhs,
                    } if *base == w && *rhs != w => {
                        if ptr_fields.contains(field) {
                            self.pending_guard_field_writes.push((w, *field, *rhs));
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == w => {
                        self.step_guard_borrow(cx, Some(w), &ptr_fields, false, path, op)?;
                    }
                    _ => return None,
                }
            }
        }
        Some(())
    }

    fn drain_live_wrapper_refs(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(r) = self.q_live_wrapper_refs.pop() {
            if cx.uses.term_used[r.0 as usize] {
                return None;
            }
            let ptr_fields = self.live_wrapper_refs.get(&r)?.clone();
            for &(bi, oi) in &cx.uses.val_uses[r.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::Drop {
                        root: Root::Value(rv),
                        path,
                        glue: DropGlue::None,
                    } if *rv == r && path.is_empty() => {}
                    OpKind::Copy(src) | OpKind::Move(src) if *src == r => {
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        self.record_live_wrapper_ref(res, ptr_fields.clone());
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype | CastKind::PointerCoercion,
                        v: src,
                        to,
                        ..
                    } if *src == r => {
                        let from_pt = flat_ptr_pointee_peeled(cx.table, cx.func.values[r].ty)?;
                        if flat_ptr_pointee_peeled(cx.table, *to) != Some(from_pt) {
                            return None;
                        }
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        self.record_live_wrapper_ref(res, ptr_fields.clone());
                    }
                    OpKind::Deref(ptr) if *ptr == r => {
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        self.record_live_wrapper(res, ptr_fields.clone());
                    }
                    OpKind::StoreThrough { ptr, v } if *ptr == r && *v != r => {
                        self.pending_guard_ref_stores.push((r, *v));
                    }
                    OpKind::BorrowView {
                        root: Root::Value(rv),
                        path,
                        ..
                    } if *rv == r => {
                        self.step_guard_borrow(cx, Some(r), &ptr_fields, true, path, op)?;
                    }
                    _ => return None,
                }
            }
        }
        Some(())
    }

    fn drain_live_wrapper_cells(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(cell) = self.q_live_wrapper_cells.pop() {
            let ptr_fields = self.live_wrapper_cells.get(&cell)?.clone();
            for &(bi, oi) in &cx.uses.cell_ops[cell.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::CellAlloc(c) if *c == cell => {}
                    // Soundness: a non-`None` drop (e.g. `Guard::drop` on an unwind path) must
                    // fail closed so the drop glue observes a real array rather than `undefined`.
                    OpKind::Drop {
                        root: Root::Cell(c),
                        glue: DropGlue::None,
                        ..
                    } if *c == cell => {}
                    OpKind::CellStore { cell: c, v } if *c == cell => {
                        self.pending_guard_cell_stores.push((cell, *v));
                    }
                    OpKind::CellLoad(c) if *c == cell => {
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        self.record_live_wrapper(res, ptr_fields.clone());
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        ..
                    } if *c == cell => {
                        self.step_guard_borrow(cx, None, &ptr_fields, false, path, op)?;
                    }
                    _ => return None,
                }
            }
        }
        Some(())
    }

    fn drain_ptr_field_refs(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(pfr) = self.q_ptr_field_refs.pop() {
            if cx.uses.term_used[pfr.0 as usize] {
                return None;
            }
            for &(bi, oi) in &cx.uses.val_uses[pfr.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == pfr && path.is_empty() => {}
                    OpKind::Copy(src) | OpKind::Move(src) if *src == pfr => {
                        self.record_ptr_field_ref(cx, op.result?)?;
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == pfr && path.as_slice() == [Proj::Deref] => {
                        self.record_ptr_field_ref(cx, op.result?)?;
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype | CastKind::PointerCoercion,
                        v: src,
                        to,
                        ..
                    } if *src == pfr => {
                        let from_pt = flat_ptr_pointee_peeled(cx.table, cx.func.values[pfr].ty)?;
                        if flat_ptr_pointee_peeled(cx.table, *to) != Some(from_pt) {
                            return None;
                        }
                        self.record_ptr_field_ref(cx, op.result?)?;
                    }
                    OpKind::Deref(ptr) if *ptr == pfr => {
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        if self.whole_ptrs.insert(res) {
                            self.q_whole_ptrs.push(res);
                        }
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.as_slice() == [pfr]
                            && cx.interns.str(*name) == Some("read_via_copy") =>
                    {
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        if self.whole_ptrs.insert(res) {
                            self.q_whole_ptrs.push(res);
                        }
                    }
                    OpKind::StoreThrough { ptr, v } if *ptr == pfr && *v != pfr => {
                        self.pending_ptr_field_stores.push((pfr, *v));
                    }
                    _ => return None,
                }
            }
        }
        Some(())
    }

    fn verify_live_wrappers(&self) -> Option<()> {
        for &(w, field, rhs) in &self.pending_guard_field_writes {
            let fields = self.live_wrappers.get(&w)?;
            if !fields.contains(&field) || !self.whole_ptrs.contains(&rhs) {
                return None;
            }
        }
        for &(pfr, rhs) in &self.pending_ptr_field_stores {
            if !self.ptr_field_refs.contains(&pfr) || !self.whole_ptrs.contains(&rhs) {
                return None;
            }
        }
        for &(wref, rhs) in &self.pending_guard_ref_stores {
            let ref_fields = self.live_wrapper_refs.get(&wref)?;
            let rhs_fields = self.live_wrappers.get(&rhs)?;
            if ref_fields != rhs_fields {
                return None;
            }
        }
        for &(cell, rhs) in &self.pending_guard_cell_stores {
            let cell_fields = self.live_wrapper_cells.get(&cell)?;
            let rhs_fields = self.live_wrappers.get(&rhs)?;
            if cell_fields != rhs_fields {
                return None;
            }
        }
        Some(())
    }
}

fn collect_dead_wrapper_chain(
    cx: &PairArrayAnalyzeCx<'_>,
    root: ValueId,
) -> Option<BTreeSet<ValueId>> {
    let mut visited = BTreeSet::new();
    let mut queue = vec![root];
    visited.insert(root);
    while let Some(w) = queue.pop() {
        if cx.uses.term_used[w.0 as usize] {
            return None;
        }
        for &(bi, oi) in &cx.uses.val_uses[w.0 as usize] {
            let op = cx.func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) if *src == w => {
                    let res = op.result?;
                    if visited.insert(res) {
                        queue.push(res);
                    }
                }
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == w && path.is_empty() => {}
                OpKind::Intrinsic { name, args, .. }
                    if args.as_slice() == [w] && cx.interns.str(*name) == Some("forget") =>
                {
                    if let Some(fres) = op.result {
                        if !cx.table.is_zst(cx.func.values[fres].ty) {
                            return None;
                        }
                    }
                }
                _ => return None,
            }
        }
    }
    Some(visited)
}

fn elem_index_to_dyn_init(idx: PairArrayElemIndex) -> DynElemPtrInit {
    match idx {
        PairArrayElemIndex::Const(k) => DynElemPtrInit::Const(k),
        PairArrayElemIndex::InlineDynamic(iv) => DynElemPtrInit::FromIndexValue(iv),
        PairArrayElemIndex::CapturedDynamic(cap) => DynElemPtrInit::FromCapturedPtr(cap),
    }
}

fn resolve_elem_ptrs_with_materialized(
    plan: &Plan,
    elem_ptrs: &BTreeMap<ValueId, ElemPtrOrigin>,
    must_materialize: &BTreeSet<ValueId>,
) -> Option<(
    BTreeMap<ValueId, PairArrayElemIndex>,
    BTreeMap<ValueId, DynElemPtrInit>,
)> {
    for &ep in must_materialize {
        if plan.physical_slots.contains(&ep) || plan.physical_slices.contains(&ep) {
            return None;
        }
        if !plan.inline.contains(&ep) && !plan.names.contains_key(&ep) {
            return None;
        }
    }
    let mut resolved: BTreeMap<ValueId, PairArrayElemIndex> = BTreeMap::new();
    let mut dyn_ptr_inits: BTreeMap<ValueId, DynElemPtrInit> = BTreeMap::new();
    for (&ep, &origin) in elem_ptrs {
        let needs_mat = must_materialize.contains(&ep);
        let is_inline = plan.inline.contains(&ep);
        let has_name = plan.names.contains_key(&ep);
        match origin {
            ElemPtrOrigin::Const(k) => {
                if needs_mat {
                    if is_inline {
                        resolved.insert(ep, PairArrayElemIndex::Const(k));
                        dyn_ptr_inits.insert(ep, DynElemPtrInit::Const(k));
                    } else {
                        resolved.insert(ep, PairArrayElemIndex::CapturedDynamic(ep));
                        dyn_ptr_inits.insert(ep, DynElemPtrInit::Const(k));
                    }
                } else {
                    resolved.insert(ep, PairArrayElemIndex::Const(k));
                }
            }
            ElemPtrOrigin::DynamicDirect(idx_v) => {
                if is_inline || (!needs_mat && !has_name) {
                    resolved.insert(ep, PairArrayElemIndex::InlineDynamic(idx_v));
                    if is_inline && needs_mat {
                        dyn_ptr_inits.insert(ep, DynElemPtrInit::FromIndexValue(idx_v));
                    }
                } else {
                    resolved.insert(ep, PairArrayElemIndex::CapturedDynamic(ep));
                    dyn_ptr_inits.insert(ep, DynElemPtrInit::FromIndexValue(idx_v));
                }
            }
            ElemPtrOrigin::NormalOp => {
                if is_inline || !has_name {
                    resolved.insert(ep, PairArrayElemIndex::InlineDynamic(ep));
                    dyn_ptr_inits.insert(ep, DynElemPtrInit::NormalOp);
                } else {
                    if plan.physical_slots.contains(&ep) || plan.physical_slices.contains(&ep) {
                        return None;
                    }
                    resolved.insert(ep, PairArrayElemIndex::CapturedDynamic(ep));
                    dyn_ptr_inits.insert(ep, DynElemPtrInit::NormalOp);
                }
            }
            ElemPtrOrigin::DynamicAlias(_) | ElemPtrOrigin::Offset { .. } => {}
        }
    }
    let mut progress = true;
    while progress && resolved.len() < elem_ptrs.len() {
        progress = false;
        for (&ep, &origin) in elem_ptrs {
            if resolved.contains_key(&ep) {
                continue;
            }
            let needs_mat = must_materialize.contains(&ep);
            let is_inline = plan.inline.contains(&ep);
            let has_name = plan.names.contains_key(&ep);
            match origin {
                ElemPtrOrigin::DynamicAlias(parent) => {
                    let Some(&parent_idx) = resolved.get(&parent) else {
                        continue;
                    };
                    if is_inline || (!needs_mat && !has_name) {
                        resolved.insert(ep, parent_idx);
                        if is_inline && needs_mat {
                            dyn_ptr_inits.insert(ep, elem_index_to_dyn_init(parent_idx));
                        }
                    } else {
                        resolved.insert(ep, PairArrayElemIndex::CapturedDynamic(ep));
                        dyn_ptr_inits.insert(ep, elem_index_to_dyn_init(parent_idx));
                    }
                    progress = true;
                }
                ElemPtrOrigin::Offset { base, delta } => {
                    let Some(&base_idx) = resolved.get(&base) else {
                        continue;
                    };
                    if is_inline {
                        resolved.insert(ep, PairArrayElemIndex::InlineDynamic(ep));
                        dyn_ptr_inits.insert(
                            ep,
                            DynElemPtrInit::Offset {
                                base: base_idx,
                                delta,
                            },
                        );
                    } else if has_name {
                        resolved.insert(ep, PairArrayElemIndex::CapturedDynamic(ep));
                        dyn_ptr_inits.insert(
                            ep,
                            DynElemPtrInit::Offset {
                                base: base_idx,
                                delta,
                            },
                        );
                    } else if !needs_mat {
                        resolved.insert(ep, PairArrayElemIndex::InlineDynamic(ep));
                    } else {
                        return None;
                    }
                    progress = true;
                }
                _ => {}
            }
        }
    }
    (resolved.len() == elem_ptrs.len()).then_some((resolved, dyn_ptr_inits))
}

fn resolve_elem_ptrs(
    plan: &Plan,
    elem_ptrs: &BTreeMap<ValueId, ElemPtrOrigin>,
) -> Option<(
    BTreeMap<ValueId, PairArrayElemIndex>,
    BTreeMap<ValueId, DynElemPtrInit>,
)> {
    resolve_elem_ptrs_with_materialized(plan, elem_ptrs, &BTreeSet::new())
}

fn analyze_one_pair_array(
    cx: &PairArrayAnalyzeCx<'_>,
    root: PairArrayRoot,
    len: usize,
    elem_ty: TypeId,
) -> Option<PairArrayCandidate> {
    let mut wl = PairArrayWorklist::new(len, elem_ty);
    wl.seed(cx, root)?;
    while !wl.q_vals.is_empty()
        || !wl.q_whole_ptrs.is_empty()
        || !wl.q_elem_ptrs.is_empty()
        || !wl.q_live_wrappers.is_empty()
        || !wl.q_live_wrapper_refs.is_empty()
        || !wl.q_live_wrapper_cells.is_empty()
        || !wl.q_ptr_field_refs.is_empty()
    {
        wl.drain_vals(cx)?;
        wl.drain_whole_ptrs(cx)?;
        wl.drain_elem_ptrs(cx)?;
        wl.drain_live_wrappers(cx)?;
        wl.drain_live_wrapper_refs(cx)?;
        wl.drain_live_wrapper_cells(cx)?;
        wl.drain_ptr_field_refs(cx)?;
    }
    wl.verify_live_wrappers()?;
    if !wl.has_elem_access {
        return None;
    }
    if wl.store_sources.iter().any(|(_, _, v)| {
        wl.whole_vals.contains(v)
            || wl.whole_ptrs.contains(v)
            || wl.elem_ptrs.contains_key(v)
            || wl.dead_wrappers.contains(v)
            || wl.ptr_field_refs.contains(v)
            || wl.live_wrappers.contains_key(v)
    }) {
        return None;
    }
    wl.dead_wrappers.extend(wl.ptr_field_refs);
    let (resolved_elem_ptrs, dyn_ptr_inits) = resolve_elem_ptrs(cx.plan, &wl.elem_ptrs)?;
    Some(PairArrayCandidate {
        len,
        elem_ty,
        skip_alloc_init: wl.skip_alloc_init,
        whole_vals: wl.whole_vals,
        whole_ptrs: wl.whole_ptrs,
        dead_wrappers: wl.dead_wrappers,
        resolved_elem_ptrs,
        dyn_ptr_inits,
        const_slots: wl.const_slots,
        has_dynamic_index: wl.has_dynamic_index,
        store_sources: wl.store_sources,
        whole_reads: wl.whole_reads,
        direct_sinks: wl.direct_sinks,
        write_sites: wl.write_sites,
    })
}

/// Returns `true` iff no write in `write_sites` can execute strictly between `(load_bi, load_oi)`
/// and `(dst_bi, dst_oi)` (and `load_bi` dominates `dst_bi` when they differ).
fn write_free_between(
    func: &Func,
    preds_cache: &mut Option<Vec<Vec<RBlockId>>>,
    write_sites: &[(RBlockId, usize)],
    (load_bi, load_oi): (RBlockId, usize),
    (dst_bi, dst_oi): (RBlockId, usize),
) -> bool {
    if load_bi == dst_bi {
        if load_oi > dst_oi {
            return false;
        }
        return !write_sites
            .iter()
            .any(|&(wb, wo)| wb == load_bi && wo > load_oi && wo < dst_oi);
    }
    if write_sites
        .iter()
        .any(|&(wb, wo)| (wb == load_bi && wo > load_oi) || (wb == dst_bi && wo < dst_oi))
    {
        return false;
    }
    let preds = preds_cache.get_or_insert_with(|| {
        let mut out = vec![Vec::new(); func.blocks.len()];
        for (bi, block) in func.blocks.iter_enumerated() {
            for (target, _) in block.term.edges() {
                if let Some(slot) = out.get_mut(target.0 as usize) {
                    if !slot.contains(&bi) {
                        slot.push(bi);
                    }
                }
            }
        }
        out
    });
    let mut visited = BTreeSet::new();
    let mut stack: Vec<RBlockId> = preds[dst_bi.0 as usize].clone();
    while let Some(b) = stack.pop() {
        if b == load_bi {
            continue;
        }
        if b.0 == 0 {
            return false;
        }
        if !visited.insert(b) {
            continue;
        }
        if b == dst_bi {
            if write_sites.iter().any(|&(wb, _)| wb == dst_bi) {
                return false;
            }
        } else if write_sites.iter().any(|&(wb, _)| wb == b) {
            return false;
        }
        for &p in &preds[b.0 as usize] {
            stack.push(p);
        }
    }
    true
}

/// Validates all outgoing whole-array reads and direct stores of `src_cand` against the currently
/// surviving `candidates`, returning `(intermediates, flat_packs)` on success.
fn validate_candidate_transfers(
    cx: &PairArrayAnalyzeCx<'_>,
    preds_cache: &mut Option<Vec<Vec<RBlockId>>>,
    candidates: &BTreeMap<PairArrayRoot, PairArrayCandidate>,
    whole_ptr_to_root: &BTreeMap<ValueId, PairArrayRoot>,
    src_cand: &PairArrayCandidate,
) -> Option<(BTreeSet<ValueId>, BTreeSet<ValueId>)> {
    for &(_bi, _oi, sink) in &src_cand.direct_sinks {
        let dst_len = match sink {
            DirectTransferSink::Cell(c) => candidates.get(&PairArrayRoot::Cell(c))?.len,
            DirectTransferSink::WholePtr(p) => {
                if let Some(&dst_root) = whole_ptr_to_root.get(&p) {
                    candidates.get(&dst_root)?.len
                } else {
                    flat_ref_ptr_info(cx.flat_i64_array, cx.table, cx.func.values[p].ty)?.len
                }
            }
        };
        if dst_len != src_cand.len {
            return None;
        }
    }
    let mut intermediates = BTreeSet::new();
    let mut flat_packs = BTreeSet::new();
    for &(load_bi, load_oi, read_v) in &src_cand.whole_reads {
        let mut queue = vec![read_v];
        let mut seen = BTreeSet::new();
        seen.insert(read_v);
        while let Some(tv) = queue.pop() {
            if let Some(dst_cand) = candidates.get(&PairArrayRoot::Value(tv)) {
                if dst_cand.len != src_cand.len {
                    return None;
                }
                let (def_bi, def_oi) = cx.defs.get(tv).copied().flatten()?;
                if !write_free_between(
                    cx.func,
                    preds_cache,
                    &src_cand.write_sites,
                    (load_bi, load_oi),
                    (RBlockId(def_bi), def_oi as usize),
                ) {
                    return None;
                }
                continue;
            }
            let mut next_children = Vec::new();
            let mut intermediate_ok = !cx.uses.term_used[tv.0 as usize];
            if intermediate_ok {
                for &(use_bi, use_oi) in &cx.uses.val_uses[tv.0 as usize] {
                    let Some(op) = cx.func.blocks[use_bi].op(use_oi) else {
                        intermediate_ok = false;
                        break;
                    };
                    match &op.kind {
                        OpKind::Drop {
                            root: Root::Value(r),
                            path,
                            glue: DropGlue::None,
                        } if *r == tv && path.is_empty() => {}
                        OpKind::CellStore { cell, v } if *v == tv => {
                            let ok = candidates
                                .get(&PairArrayRoot::Cell(*cell))
                                .is_some_and(|dst| dst.len == src_cand.len)
                                && write_free_between(
                                    cx.func,
                                    preds_cache,
                                    &src_cand.write_sites,
                                    (load_bi, load_oi),
                                    (use_bi, use_oi),
                                );
                            if !ok {
                                intermediate_ok = false;
                                break;
                            }
                        }
                        OpKind::StoreThrough { ptr, v } if *v == tv && *ptr != tv => {
                            let dst_len = if let Some(&dst_root) = whole_ptr_to_root.get(ptr) {
                                candidates.get(&dst_root).map(|c| c.len)
                            } else {
                                flat_ref_ptr_info(
                                    cx.flat_i64_array,
                                    cx.table,
                                    cx.func.values[*ptr].ty,
                                )
                                .map(|i| i.len)
                            };
                            let ok = dst_len == Some(src_cand.len)
                                && write_free_between(
                                    cx.func,
                                    preds_cache,
                                    &src_cand.write_sites,
                                    (load_bi, load_oi),
                                    (use_bi, use_oi),
                                );
                            if !ok {
                                intermediate_ok = false;
                                break;
                            }
                        }
                        OpKind::Copy(src) | OpKind::Move(src) if *src == tv => {
                            let ok = op.result.is_some_and(|res| {
                                pair_array_ty_info(cx.table, cx.func.values[res].ty)
                                    .is_some_and(|(_, res_len, _)| res_len == src_cand.len)
                                    && {
                                        next_children.push(res);
                                        true
                                    }
                            });
                            if !ok {
                                intermediate_ok = false;
                                break;
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: src,
                            to,
                            ..
                        } if *src == tv => {
                            let ok = op.result.is_some_and(|res| {
                                pair_array_ty_info(cx.table, *to)
                                    .is_some_and(|(_, to_len, _)| to_len == src_cand.len)
                                    && {
                                        next_children.push(res);
                                        true
                                    }
                            });
                            if !ok {
                                intermediate_ok = false;
                                break;
                            }
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if args.as_slice() == [tv]
                                && matches!(
                                    cx.interns.str(*name),
                                    Some("transmute" | "transmute_unchecked")
                                ) =>
                        {
                            let ok = op.result.is_some_and(|res| {
                                pair_array_ty_info(cx.table, cx.func.values[res].ty)
                                    .is_some_and(|(_, res_len, _)| res_len == src_cand.len)
                                    && {
                                        next_children.push(res);
                                        true
                                    }
                            });
                            if !ok {
                                intermediate_ok = false;
                                break;
                            }
                        }
                        _ => {
                            intermediate_ok = false;
                            break;
                        }
                    }
                }
            }
            if intermediate_ok {
                intermediates.insert(tv);
                for res in next_children {
                    if seen.insert(res) {
                        queue.push(res);
                    }
                }
                continue;
            }
            // Escaping transfer value whose type is committed in `FlatI64ArrayPlan`: materialize
            // directly into `new Int32Array(2 * N)` with zero BigInt marshaling!
            let flat_info = cx
                .flat_i64_array
                .and_then(|fp| fp.info(cx.table, cx.func.values[tv].ty))?;
            if flat_info.len != src_cand.len {
                return None;
            }
            let (def_bi, def_oi) = cx.defs.get(tv).copied().flatten()?;
            if !write_free_between(
                cx.func,
                preds_cache,
                &src_cand.write_sites,
                (load_bi, load_oi),
                (RBlockId(def_bi), def_oi as usize),
            ) {
                return None;
            }
            flat_packs.insert(tv);
        }
    }
    Some((intermediates, flat_packs))
}

enum PairBaseKind<'a> {
    ScalarSlots(&'a BTreeSet<usize>),
    TypedArrays,
    InterleavedTypedArray,
}

fn alloc_unique_pair_base(
    preferred: &str,
    reserved: &mut HashSet<String>,
    kind: PairBaseKind<'_>,
) -> String {
    let collides = |base: &str, reserved: &HashSet<String>| match kind {
        PairBaseKind::ScalarSlots(ks) => ks.iter().any(|k| {
            reserved.contains(&format!("{base}${k}$lo"))
                || reserved.contains(&format!("{base}${k}$hi"))
        }),
        PairBaseKind::TypedArrays => {
            reserved.contains(&format!("{base}$lo")) || reserved.contains(&format!("{base}$hi"))
        }
        PairBaseKind::InterleavedTypedArray => reserved.contains(&format!("{base}$i32")),
    };
    let mut base = preferred.to_owned();
    let mut suffix = 0u32;
    while collides(&base, reserved) {
        suffix += 1;
        base = format!("{preferred}$pa{suffix}");
    }
    match kind {
        PairBaseKind::ScalarSlots(ks) => {
            for k in ks {
                reserved.insert(format!("{base}${k}$lo"));
                reserved.insert(format!("{base}${k}$hi"));
            }
        }
        PairBaseKind::TypedArrays => {
            reserved.insert(format!("{base}$lo"));
            reserved.insert(format!("{base}$hi"));
        }
        PairBaseKind::InterleavedTypedArray => {
            reserved.insert(format!("{base}$i32"));
        }
    }
    base
}

fn is_const_pair_array_tree(tree: &ConstTree, len: usize) -> bool {
    match tree {
        ConstTree::Aggregate(elems) | ConstTree::Slice(elems) => elems.len() == len,
        ConstTree::Unit => true,
        _ => false,
    }
}

pub(super) fn analyze_pair_arrays(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    uses: &FuncUseIndex,
) -> PairArrayAnalysis {
    analyze_pair_arrays_with_flat(func, plan, table, interns, defs, uses, None)
}

pub(super) fn analyze_pair_arrays_with_flat(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    uses: &FuncUseIndex,
    flat_i64_array: Option<&FlatI64ArrayPlan>,
) -> PairArrayAnalysis {
    let flat_i64_array = flat_i64_array.filter(|fp| !fp.is_empty());
    let mut out = PairArrayAnalysis::default();

    let mut candidate_roots: Vec<(PairArrayRoot, usize, TypeId)> = Vec::new();
    for (ci, cell_def) in func.cells.iter().enumerate() {
        let cell = CellId(ci as u32);
        if cell_def.boxed || !plan.cell_names.contains_key(&cell) {
            continue;
        }
        if let Some((_, len, elem_ty)) = pair_array_ty_info(table, cell_def.ty) {
            candidate_roots.push((PairArrayRoot::Cell(cell), len, elem_ty));
        }
    }
    let param_set: BTreeSet<ValueId> = func.params().iter().copied().collect();
    for (vi, vdef) in func.values.iter().enumerate() {
        let v = ValueId(vi as u32);
        if param_set.contains(&v)
            || vdef.carrier != Carrier::Baseline
            || defs.get(v).copied().flatten().is_none()
        {
            continue;
        }
        if let Some((bi, oi)) = defs[v] {
            if let Some(Op {
                kind: OpKind::Move(src),
                ..
            }) = func.blocks[RBlockId(bi)].op(oi as usize)
            {
                if let Some((sbi, soi)) = defs.get(*src).copied().flatten() {
                    let src_is_read = matches!(
                        func.blocks[RBlockId(sbi)].op(soi as usize).map(|o| &o.kind),
                        Some(
                            OpKind::CellLoad(_)
                                | OpKind::Deref(_)
                                | OpKind::Cast {
                                    kind: CastKind::Transmute,
                                    ..
                                }
                                | OpKind::Intrinsic { .. }
                        )
                    );
                    if !src_is_read && pair_array_ty_info(table, func.values[*src].ty).is_some() {
                        continue;
                    }
                }
            }
        }
        if let Some((_, len, elem_ty)) = pair_array_ty_info(table, vdef.ty) {
            candidate_roots.push((PairArrayRoot::Value(v), len, elem_ty));
        }
    }

    let acx = PairArrayAnalyzeCx {
        func,
        plan,
        table,
        interns,
        defs,
        uses,
        flat_i64_array,
    };

    if !candidate_roots.is_empty() {
        let mut reserved: HashSet<String> = plan.globals.iter().cloned().collect();
        reserved.extend(plan.names.values().cloned());
        reserved.extend(plan.cell_names.values().cloned());
        reserved.extend(plan.copy_temps.iter().cloned());
        if let Some(invoke) = &plan.invoke {
            reserved.extend(invoke.all_names().map(str::to_owned));
        }

        // Pass 1: independently analyze every candidate root.
        let mut candidates: BTreeMap<PairArrayRoot, PairArrayCandidate> = BTreeMap::new();
        for (root, len, elem_ty) in candidate_roots {
            if let Some(cand) = analyze_one_pair_array(&acx, root, len, elem_ty) {
                candidates.insert(root, cand);
            }
        }
        // Drop `PairArrayRoot::Value` candidates already absorbed as `Move` aliases of another
        // surviving `PairArrayRoot::Value`.
        let absorbed_vals: BTreeSet<ValueId> = candidates
            .iter()
            .flat_map(|(&root, cand)| {
                cand.whole_vals
                    .iter()
                    .copied()
                    .filter(move |&w| root != PairArrayRoot::Value(w))
            })
            .collect();
        for v in absorbed_vals {
            candidates.remove(&PairArrayRoot::Value(v));
        }

        // Pass 2: greatest fixpoint validating whole-array transfers strictly between surviving
        // roots (and whole-program `FlatI64ArrayPlan` sinks / escaping `Int32Array(2 * N)` packs).
        let mut preds_cache: Option<Vec<Vec<RBlockId>>> = None;
        let mut verified_transfers: BTreeMap<
            PairArrayRoot,
            (BTreeSet<ValueId>, BTreeSet<ValueId>),
        > = BTreeMap::new();
        loop {
            let mut whole_ptr_to_root: BTreeMap<ValueId, PairArrayRoot> = BTreeMap::new();
            for (&root, cand) in &candidates {
                for &p in &cand.whole_ptrs {
                    whole_ptr_to_root.insert(p, root);
                }
            }
            verified_transfers.clear();
            let mut to_remove: Vec<PairArrayRoot> = Vec::new();
            for (&root, cand) in &candidates {
                match validate_candidate_transfers(
                    &acx,
                    &mut preds_cache,
                    &candidates,
                    &whole_ptr_to_root,
                    cand,
                ) {
                    Some(verified) => {
                        verified_transfers.insert(root, verified);
                    }
                    None => {
                        to_remove.push(root);
                    }
                }
            }
            if to_remove.is_empty() {
                break;
            }
            for root in to_remove {
                candidates.remove(&root);
            }
        }

        // Record verified transfers first so virtual-init adoption skips them.
        for (root, (intermediates, flat_packs)) in &verified_transfers {
            for &tv in intermediates {
                out.pair_array_transfers.insert(tv, *root);
            }
            for &pv in flat_packs {
                out.flat_pack_transfers.insert(pv, *root);
            }
        }
        let surviving_whole_ptrs: BTreeSet<ValueId> = candidates
            .values()
            .flat_map(|cand| cand.whole_ptrs.iter().copied())
            .collect();
        let roots_with_other_transfers =
            collect_roots_with_other_transfers(&acx, &candidates, &verified_transfers);

        // Pass 3: finalize storage, element pointers, aliases, and virtual initializers.
        finalize_pair_array_candidates(
            &acx,
            candidates,
            &verified_transfers,
            &surviving_whole_ptrs,
            &mut reserved,
            &mut out,
        );
        compute_flat_pack_move_ok(&acx, &roots_with_other_transfers, &mut out);
    }

    // Pass 4: register whole-program `FlatI64ArrayPlan` interleaved `Int32Array(2 * N)` roots,
    // element pointers, whole-array `Deref`/`StoreThrough` operations, and read-only coerced slices.
    if let Some(flat_plan) = flat_i64_array {
        collect_flat_i64_refs(&acx, flat_plan, &mut out);
    }
    out
}

fn finalize_pair_array_candidates(
    cx: &PairArrayAnalyzeCx<'_>,
    candidates: BTreeMap<PairArrayRoot, PairArrayCandidate>,
    verified_transfers: &BTreeMap<PairArrayRoot, (BTreeSet<ValueId>, BTreeSet<ValueId>)>,
    surviving_whole_ptrs: &BTreeSet<ValueId>,
    reserved: &mut HashSet<String>,
    out: &mut PairArrayAnalysis,
) {
    for (root, mut cand) in candidates {
        let has_outgoing_transfer = !cand.whole_reads.is_empty() || !cand.direct_sinks.is_empty();
        if has_outgoing_transfer && !cand.has_dynamic_index && cand.len <= MAX_SCALAR_ARRAY_LEN {
            for k in 0..cand.len {
                cand.const_slots.insert(k);
            }
        }
        let len = cand.len;
        let elem_ty = cand.elem_ty;
        let root_ty = match root {
            PairArrayRoot::Cell(c) => cx.func.cells[c].ty,
            PairArrayRoot::Value(v) | PairArrayRoot::FlatRef(v) => cx.func.values[v].ty,
        };
        let src_is_flat_i64 = cx
            .flat_i64_array
            .is_some_and(|fp| fp.contains(cx.table, root_ty));
        let preferred = match root {
            PairArrayRoot::Cell(c) => cx
                .plan
                .cell_names
                .get(&c)
                .cloned()
                .unwrap_or_else(|| format!("$pc{}", c.0)),
            PairArrayRoot::Value(v) | PairArrayRoot::FlatRef(v) => cx
                .plan
                .names
                .get(&v)
                .cloned()
                .unwrap_or_else(|| format!("$pa{}", v.0)),
        };
        let has_flat_pack = verified_transfers
            .get(&root)
            .is_some_and(|(_, flat_packs)| !flat_packs.is_empty());
        let storage = if !cand.has_dynamic_index && len <= MAX_SCALAR_ARRAY_LEN {
            let base = alloc_unique_pair_base(
                &preferred,
                reserved,
                PairBaseKind::ScalarSlots(&cand.const_slots),
            );
            let slots = cand
                .const_slots
                .iter()
                .map(|&k| (k, (format!("{base}${k}$lo"), format!("{base}${k}$hi"))))
                .collect();
            PairArrayStorage::ScalarSlots { slots }
        } else if has_flat_pack {
            let base =
                alloc_unique_pair_base(&preferred, reserved, PairBaseKind::InterleavedTypedArray);
            PairArrayStorage::InterleavedTypedArray {
                arr: format!("{base}$i32"),
            }
        } else {
            let base = alloc_unique_pair_base(&preferred, reserved, PairBaseKind::TypedArrays);
            PairArrayStorage::TypedArrays {
                lo_arr: format!("{base}$lo"),
                hi_arr: format!("{base}$hi"),
            }
        };

        // Adopt single-use `Deref(flat_ptr)` reads as zero-slice `FlatRef` transfers, and adopt
        // single-use pure array initializers consumed only by a whole-array store to `root`.
        adopt_pair_array_store_sources(cx, &cand, surviving_whole_ptrs, out);

        for w in cand.whole_vals {
            if root != PairArrayRoot::Value(w) {
                out.whole_val_aliases.insert(w, root);
            }
        }
        for p in cand.whole_ptrs {
            out.whole_ptrs.insert(p, root);
        }
        out.dead_wrappers.extend(cand.dead_wrappers);
        for (ep, index) in cand.resolved_elem_ptrs {
            out.elem_ptrs.insert(ep, PairArrayElemPtr { root, index });
        }
        for (ep, init) in cand.dyn_ptr_inits {
            out.dyn_ptr_inits.insert(ep, init);
        }
        out.arrays.insert(
            root,
            PairArrayInfo {
                len: cand.len,
                elem_ty,
                storage,
                skip_alloc_init: cand.skip_alloc_init,
                src_is_flat_i64,
            },
        );
    }
}

fn collect_roots_with_other_transfers(
    cx: &PairArrayAnalyzeCx<'_>,
    candidates: &BTreeMap<PairArrayRoot, PairArrayCandidate>,
    verified_transfers: &BTreeMap<PairArrayRoot, (BTreeSet<ValueId>, BTreeSet<ValueId>)>,
) -> BTreeSet<PairArrayRoot> {
    let mut blocked = BTreeSet::new();
    for (&root, (intermediates, flat_packs)) in verified_transfers {
        if flat_packs.is_empty() {
            continue;
        }
        let Some(cand) = candidates.get(&root) else {
            blocked.insert(root);
            continue;
        };
        let mut has_other = flat_packs.len() != 1
            || !cand.direct_sinks.is_empty()
            || cand
                .whole_reads
                .iter()
                .any(|&(_, _, rv)| candidates.contains_key(&PairArrayRoot::Value(rv)));
        if !has_other {
            'outer: for &tv in intermediates {
                if cx.uses.term_used[tv.0 as usize] {
                    has_other = true;
                    break;
                }
                for &(use_bi, use_oi) in &cx.uses.val_uses[tv.0 as usize] {
                    let Some(op) = cx.func.blocks[use_bi].op(use_oi) else {
                        has_other = true;
                        break 'outer;
                    };
                    let allowed_chain_op = match &op.kind {
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => true,
                        OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Cast {
                            kind: CastKind::Transmute,
                            ..
                        } => op
                            .result
                            .is_some_and(|r| !candidates.contains_key(&PairArrayRoot::Value(r))),
                        OpKind::Intrinsic { name, .. }
                            if matches!(
                                cx.interns.str(*name),
                                Some("transmute" | "transmute_unchecked")
                            ) =>
                        {
                            op.result
                                .is_some_and(|r| !candidates.contains_key(&PairArrayRoot::Value(r)))
                        }
                        _ => false,
                    };
                    if !allowed_chain_op {
                        has_other = true;
                        break 'outer;
                    }
                }
            }
        }
        if has_other {
            blocked.insert(root);
        }
    }
    blocked
}

struct FlatPackMoveQuery {
    root: PairArrayRoot,
    skip_alloc_init: bool,
    pv: ValueId,
    def_bi: RBlockId,
    def_oi: usize,
    pv_consumed_oi: Option<usize>,
}

fn compute_flat_pack_move_ok(
    cx: &PairArrayAnalyzeCx<'_>,
    roots_with_other_transfers: &BTreeSet<PairArrayRoot>,
    out: &mut PairArrayAnalysis,
) {
    let candidates: Vec<(ValueId, PairArrayRoot)> = out
        .flat_pack_transfers
        .iter()
        .map(|(&pv, &root)| (pv, root))
        .collect();
    for (pv, root) in candidates {
        let Some(info) = out.arrays.get(&root) else {
            continue;
        };
        if !matches!(info.storage, PairArrayStorage::InterleavedTypedArray { .. })
            || roots_with_other_transfers.contains(&root)
        {
            continue;
        }
        let Some((def_bi_u32, def_oi_u32)) = cx.defs.get(pv).copied().flatten() else {
            continue;
        };
        let def_bi = RBlockId(def_bi_u32);
        let def_oi = def_oi_u32 as usize;
        if cx.func.blocks.get(def_bi).is_none() {
            continue;
        }
        let pv_consumed_oi = if cx.plan.inline.contains(&pv) {
            let Some(c_oi) = resolve_inline_consumed_oi(cx, out, def_bi, def_oi, pv) else {
                continue;
            };
            Some(c_oi)
        } else {
            None
        };
        let root_vals = collect_move_root_vals(cx, out, root, pv);
        let query = FlatPackMoveQuery {
            root,
            skip_alloc_init: info.skip_alloc_init,
            pv,
            def_bi,
            def_oi,
            pv_consumed_oi,
        };
        if is_flat_pack_move_safe(cx, out, &query, &root_vals) {
            out.flat_pack_move_ok.insert(pv);
        }
    }
}

fn resolve_inline_consumed_oi(
    cx: &PairArrayAnalyzeCx<'_>,
    out: &PairArrayAnalysis,
    def_bi: RBlockId,
    def_oi: usize,
    pv: ValueId,
) -> Option<usize> {
    let def_block = cx.func.blocks.get(def_bi)?;
    let mut cur = pv;
    let mut cur_oi = def_oi;
    let mut seen = BTreeSet::new();
    seen.insert(cur);
    loop {
        if cx.uses.term_used[cur.0 as usize] {
            if !cx.uses.val_uses[cur.0 as usize].is_empty() {
                return None;
            }
            let mut in_def_term = false;
            def_block.term.for_each_use(|u| {
                if u == cur {
                    in_def_term = true;
                }
            });
            return in_def_term.then_some(def_block.op_count());
        }
        let [(use_bi, use_oi)] = cx.uses.val_uses[cur.0 as usize].as_slice() else {
            return None;
        };
        if *use_bi != def_bi || *use_oi <= cur_oi {
            return None;
        }
        let use_op = def_block.op(*use_oi)?;
        if let Some(next_res) = use_op.result {
            if cx.plan.inline.contains(&next_res) || out.virtual_inits.contains(&next_res) {
                if !seen.insert(next_res) {
                    return None;
                }
                cur = next_res;
                cur_oi = *use_oi;
                continue;
            }
        }
        return Some(*use_oi);
    }
}

fn collect_move_root_vals(
    cx: &PairArrayAnalyzeCx<'_>,
    out: &PairArrayAnalysis,
    root: PairArrayRoot,
    pv: ValueId,
) -> BTreeSet<ValueId> {
    let mut vals = BTreeSet::new();
    if let PairArrayRoot::Value(v) = root {
        if v != pv {
            vals.insert(v);
        }
    }
    for (&w, &r) in &out.whole_val_aliases {
        if r == root && w != pv {
            vals.insert(w);
        }
    }
    for (&p, &r) in &out.whole_ptrs {
        if r == root && p != pv {
            vals.insert(p);
        }
    }
    for (&ep, ep_info) in &out.elem_ptrs {
        if ep_info.root == root && ep != pv {
            vals.insert(ep);
        }
    }
    for (&tv, &r) in &out.pair_array_transfers {
        if r == root && tv != pv {
            vals.insert(tv);
        }
    }
    for (&pv2, &r) in &out.flat_pack_transfers {
        if r == root && pv2 != pv {
            vals.insert(pv2);
        }
    }
    // Include transitive `plan.inline` expressions reading `root` (e.g. lazy inlined `Deref(ep)`),
    // excluding `pv` itself so consumers of the moved array do not count as reads of `root`.
    let mut wl: Vec<ValueId> = vals.iter().copied().collect();
    if let PairArrayRoot::Cell(cell) = root {
        for &(bi, oi) in &cx.uses.cell_ops[cell.0 as usize] {
            if let Some(res) = cx.func.blocks[bi].op(oi).and_then(|o| o.result) {
                if res != pv && cx.plan.inline.contains(&res) && vals.insert(res) {
                    wl.push(res);
                }
            }
        }
    }
    while let Some(v) = wl.pop() {
        for &(ubi, uoi) in &cx.uses.val_uses[v.0 as usize] {
            if let Some(res) = cx.func.blocks[ubi].op(uoi).and_then(|o| o.result) {
                if res != pv && cx.plan.inline.contains(&res) && vals.insert(res) {
                    wl.push(res);
                }
            }
        }
    }
    vals
}

fn is_noop_for_move_check(cx: &PairArrayAnalyzeCx<'_>, out: &PairArrayAnalysis, op: &Op) -> bool {
    match &op.kind {
        OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => true,
        OpKind::Intrinsic { name, args, .. }
            if args.len() == 1
                && cx.interns.str(*name) == Some("forget")
                && out.dead_wrappers.contains(&args[0]) =>
        {
            true
        }
        _ => false,
    }
}

fn op_mentions_cell(kind: &OpKind, target: CellId) -> bool {
    matches!(
        kind,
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
            } if *c == target
    )
}

fn op_uses_any(kind: &OpKind, vals: &BTreeSet<ValueId>) -> bool {
    let mut hit = false;
    kind.for_each_use(|u| {
        if vals.contains(&u) {
            hit = true;
        }
    });
    hit
}

fn term_uses_any(term: &RTerm, vals: &BTreeSet<ValueId>) -> bool {
    let mut hit = false;
    term.for_each_use(|u| {
        if vals.contains(&u) {
            hit = true;
        }
    });
    hit
}

fn store_source_touches_root(
    cx: &PairArrayAnalyzeCx<'_>,
    out: &PairArrayAnalysis,
    src_v: ValueId,
    root: PairArrayRoot,
    root_vals: &BTreeSet<ValueId>,
) -> bool {
    let mut stack = vec![src_v];
    let mut seen = BTreeSet::new();
    seen.insert(src_v);
    while let Some(v) = stack.pop() {
        if root_vals.contains(&v) {
            return true;
        }
        if !out.virtual_inits.contains(&v) && !cx.plan.inline.contains(&v) {
            continue;
        }
        let Some((bi, oi)) = cx.defs.get(v).copied().flatten() else {
            return true;
        };
        let Some(op) = cx.func.blocks[RBlockId(bi)].op(oi as usize) else {
            return true;
        };
        if let PairArrayRoot::Cell(cell) = root {
            if op_mentions_cell(&op.kind, cell) {
                return true;
            }
        }
        let mut hit = false;
        op.kind.for_each_use(|u| {
            if root_vals.contains(&u) {
                hit = true;
            } else if seen.insert(u) {
                stack.push(u);
            }
        });
        if hit {
            return true;
        }
    }
    false
}

fn is_flat_pack_move_safe(
    cx: &PairArrayAnalyzeCx<'_>,
    out: &PairArrayAnalysis,
    q: &FlatPackMoveQuery,
    root_vals: &BTreeSet<ValueId>,
) -> bool {
    let mut worklist: Vec<(RBlockId, usize, bool)> = vec![(q.def_bi, q.def_oi + 1, true)];
    let mut visited_blocks: BTreeSet<RBlockId> = BTreeSet::new();
    while let Some((bi, start_oi, in_initial_suffix)) = worklist.pop() {
        let Some(block) = cx.func.blocks.get(bi) else {
            return false;
        };
        let mut stopped_at_realloc = false;
        let mut saw_skipped_alloc = false;
        for oi in start_oi..block.op_count() {
            let Some(op) = block.op(oi) else {
                return false;
            };
            if is_noop_for_move_check(cx, out, op) {
                continue;
            }
            let clobbers_inlined_pv =
                in_initial_suffix && q.pv_consumed_oi.is_some_and(|c_oi| oi <= c_oi);
            match q.root {
                PairArrayRoot::Cell(cell) if !q.skip_alloc_init => {
                    if matches!(op.kind, OpKind::CellAlloc(c) if c == cell) {
                        if clobbers_inlined_pv {
                            return false;
                        }
                        stopped_at_realloc = true;
                        break;
                    }
                }
                PairArrayRoot::Cell(cell) => {
                    if matches!(op.kind, OpKind::CellAlloc(c) if c == cell) {
                        saw_skipped_alloc = true;
                        continue;
                    }
                    if let OpKind::CellStore { cell: sc, v } = op.kind {
                        if sc == cell {
                            if !saw_skipped_alloc
                                || clobbers_inlined_pv
                                || store_source_touches_root(cx, out, v, q.root, root_vals)
                            {
                                return false;
                            }
                            stopped_at_realloc = true;
                            break;
                        }
                    }
                }
                PairArrayRoot::Value(v_root) => {
                    if op.result == Some(v_root) {
                        if clobbers_inlined_pv || op_uses_any(&op.kind, root_vals) {
                            return false;
                        }
                        stopped_at_realloc = true;
                        break;
                    }
                }
                PairArrayRoot::FlatRef(_) => return false,
            }
            if op.result == Some(q.pv)
                || op.result.is_some_and(|r| root_vals.contains(&r))
                || matches!(q.root, PairArrayRoot::Cell(cell) if op_mentions_cell(&op.kind, cell))
                || op_uses_any(&op.kind, root_vals)
            {
                return false;
            }
        }
        if stopped_at_realloc {
            continue;
        }
        if term_uses_any(&block.term, root_vals) {
            return false;
        }
        block.term.for_each_succ(|succ| {
            if visited_blocks.insert(succ) {
                worklist.push((succ, 0, false));
            }
        });
    }
    true
}

fn adopt_pair_array_store_sources(
    cx: &PairArrayAnalyzeCx<'_>,
    cand: &PairArrayCandidate,
    surviving_whole_ptrs: &BTreeSet<ValueId>,
    out: &mut PairArrayAnalysis,
) {
    let len = cand.len;
    for &(store_bi, store_oi, src_v) in &cand.store_sources {
        if out.pair_array_transfers.contains_key(&src_v)
            || out.flat_pack_transfers.contains_key(&src_v)
            || out.arrays.contains_key(&PairArrayRoot::Value(src_v))
            || out.whole_val_aliases.contains_key(&src_v)
        {
            continue;
        }
        if cx.uses.term_used[src_v.0 as usize] || cx.uses.val_uses[src_v.0 as usize].len() != 1 {
            continue;
        }
        let Some((def_bi, def_oi)) = cx.defs.get(src_v).copied().flatten() else {
            continue;
        };
        if RBlockId(def_bi) != store_bi || (def_oi as usize) >= store_oi {
            continue;
        }
        let Some(def_op) = cx.func.blocks[store_bi].op(def_oi as usize) else {
            continue;
        };
        let deref_or_rvc_ptr = match &def_op.kind {
            OpKind::Deref(flat_ptr) => Some(*flat_ptr),
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 1 && cx.interns.str(*name) == Some("read_via_copy") =>
            {
                Some(args[0])
            }
            _ => None,
        };
        if let Some(flat_ptr) = deref_or_rvc_ptr {
            if !surviving_whole_ptrs.contains(&flat_ptr) {
                if let Some(flat_info) =
                    flat_ref_ptr_info(cx.flat_i64_array, cx.table, cx.func.values[flat_ptr].ty)
                {
                    if flat_info.len == len
                        && ((def_oi as usize) + 1..store_oi).all(|mid| {
                            cx.func.blocks[store_bi]
                                .op(mid)
                                .is_some_and(op_is_mem_write_free)
                        })
                    {
                        out.flat_refs.entry(flat_ptr).or_insert(FlatRefInfo {
                            len: flat_info.len,
                            elem_ty: flat_info.elem_ty,
                            backing: FlatRefBacking::Value(flat_ptr),
                        });
                        out.flat_whole_ptrs.insert(flat_ptr, flat_ptr);
                        out.pair_array_transfers
                            .insert(src_v, PairArrayRoot::FlatRef(flat_ptr));
                        continue;
                    }
                }
            }
        }
        let eligible_init = match &def_op.kind {
            OpKind::Repeat { count, .. } => *count as usize == len,
            OpKind::Aggregate { ty, fields, .. } => {
                fields.len() == len
                    || cx.table.get(*ty).is_some_and(|d| {
                        d.js.transparent.is_some()
                            && matches!(
                                d.kind,
                                TypeKind::Adt {
                                    kind: AdtKind::Union { .. },
                                    ..
                                }
                            )
                    })
            }
            OpKind::Const(tree) => is_const_pair_array_tree(tree, len),
            OpKind::Copy(_) => cx.plan.inline.contains(&src_v),
            _ => false,
        };
        if !eligible_init {
            continue;
        }
        let order_safe = cx.plan.inline.contains(&src_v)
            || ((def_oi as usize) + 1..store_oi).all(|mid| {
                cx.func.blocks[store_bi]
                    .op(mid)
                    .is_some_and(|op| match op.result {
                        None => matches!(
                            op.kind,
                            OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            }
                        ),
                        Some(mid_res) => {
                            cx.plan.inline.contains(&mid_res)
                                || cand.whole_ptrs.contains(&mid_res)
                                || cand.whole_vals.contains(&mid_res)
                                || matches!(
                                    cand.resolved_elem_ptrs.get(&mid_res),
                                    Some(PairArrayElemIndex::Const(_))
                                )
                        }
                    })
            });
        if order_safe {
            out.virtual_inits.insert(src_v);
        }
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

fn flat_ref_def_is_pure(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    mut v: ValueId,
) -> bool {
    for _ in 0..8 {
        let Some((bi, oi)) = defs.get(v).copied().flatten() else {
            return true;
        };
        let Some(op) = func
            .blocks
            .get(RBlockId(bi))
            .and_then(|b| b.op(oi as usize))
        else {
            return false;
        };
        match &op.kind {
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Field { .. }
            | OpKind::BorrowView { .. }
            | OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PointerCoercion,
                ..
            } => return true,
            OpKind::Deref(inner) => v = *inner,
            _ => return false,
        }
    }
    false
}

fn collect_flat_elem_ptr_closure(
    cx: &PairArrayAnalyzeCx<'_>,
    ep: ValueId,
    initial_origin: ElemPtrOrigin,
    elem_ty: TypeId,
) -> Option<(BTreeMap<ValueId, ElemPtrOrigin>, usize)> {
    let peeled_elem = cx.table.peeled(elem_ty);
    let mut elem_ptrs = BTreeMap::new();
    let mut queue = vec![ep];
    elem_ptrs.insert(ep, initial_origin);
    let mut access_count = 0usize;

    while let Some(p) = queue.pop() {
        if cx.uses.term_used[p.0 as usize] {
            return None;
        }
        let origin = *elem_ptrs.get(&p)?;
        if !cx.uses.val_uses[p.0 as usize].is_empty()
            && !cx.plan.inline.contains(&p)
            && !cx.plan.names.contains_key(&p)
        {
            return None;
        }
        let next_origin = match origin {
            ElemPtrOrigin::Const(k) => ElemPtrOrigin::Const(k),
            ElemPtrOrigin::DynamicDirect(_) | ElemPtrOrigin::DynamicAlias(_) => {
                ElemPtrOrigin::DynamicAlias(p)
            }
            ElemPtrOrigin::Offset { .. } | ElemPtrOrigin::NormalOp => return None,
        };
        for &(bi, oi) in &cx.uses.val_uses[p.0 as usize] {
            let op = cx.func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } if *src == p => {
                    let res = op.result?;
                    if cx.uses.term_used[res.0 as usize] {
                        return None;
                    }
                    if elem_ptrs.insert(res, next_origin).is_none() {
                        queue.push(res);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: src,
                    to,
                    ..
                } if *src == p => {
                    if flat_ptr_pointee_peeled(cx.table, *to) != Some(peeled_elem) {
                        return None;
                    }
                    let res = op.result?;
                    if cx.uses.term_used[res.0 as usize] {
                        return None;
                    }
                    if elem_ptrs.insert(res, next_origin).is_none() {
                        queue.push(res);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    ..
                } if *r == p && path.as_slice() == [Proj::Deref] => {
                    let res = op.result?;
                    if cx.uses.term_used[res.0 as usize] {
                        return None;
                    }
                    if elem_ptrs.insert(res, next_origin).is_none() {
                        queue.push(res);
                    }
                }
                OpKind::Deref(ptr) if *ptr == p => {
                    if cx.table.peeled(cx.func.values[op.result?].ty) != peeled_elem {
                        return None;
                    }
                    access_count += 1;
                }
                OpKind::Intrinsic { name, args, .. }
                    if args.as_slice() == [p] && cx.interns.str(*name) == Some("read_via_copy") =>
                {
                    if cx.table.peeled(cx.func.values[op.result?].ty) != peeled_elem {
                        return None;
                    }
                    access_count += 1;
                }
                OpKind::StoreThrough { ptr, v } if *ptr == p && *v != p => {
                    if cx.table.peeled(cx.func.values[*v].ty) != peeled_elem {
                        return None;
                    }
                    access_count += 1;
                }
                OpKind::Intrinsic { name, args, .. }
                    if args.len() == 2
                        && args[0] == p
                        && args[1] != p
                        && cx.interns.str(*name) == Some("write_via_move") =>
                {
                    if cx.table.peeled(cx.func.values[args[1]].ty) != peeled_elem
                        || op
                            .result
                            .is_some_and(|r| !cx.table.is_zst(cx.func.values[r].ty))
                    {
                        return None;
                    }
                    access_count += 1;
                }
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == p && path.is_empty() => {}
                _ => return None,
            }
        }
    }
    Some((elem_ptrs, access_count))
}

fn collect_flat_meta_slice_closure(
    cx: &PairArrayAnalyzeCx<'_>,
    root: ValueId,
) -> Option<BTreeSet<ValueId>> {
    let mut visited = BTreeSet::new();
    let mut queue = vec![root];
    visited.insert(root);
    while let Some(v) = queue.pop() {
        if cx.uses.term_used[v.0 as usize] {
            return None;
        }
        for &(bi, oi) in &cx.uses.val_uses[v.0 as usize] {
            let op = cx.func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: uv,
                    ..
                } if *uv == v => {}
                OpKind::Intrinsic { name, args, .. }
                    if args.as_slice() == [v] && cx.interns.str(*name) == Some("ptr_metadata") => {}
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == v && path.is_empty() => {}
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } if *src == v => {
                    let res = op.result?;
                    if visited.insert(res) {
                        queue.push(res);
                    }
                }
                _ => return None,
            }
        }
    }
    Some(visited)
}

const MAX_FLAT_SLICE_WRAPPER_DEPTH: usize = 4;

#[derive(Clone, Debug, Eq, PartialEq)]
enum FlatReadOnlySliceRole {
    Slice,
    BaseElemPtr,
    OffsetElemPtr,
    Wrapper(BTreeMap<u32, FlatReadOnlySliceRole>),
    WrapperRef(BTreeMap<u32, FlatReadOnlySliceRole>),
    ElemPtrFieldRef,
    SliceFieldRef,
}

impl FlatReadOnlySliceRole {
    fn is_elem_ptr(&self) -> bool {
        matches!(self, Self::BaseElemPtr | Self::OffsetElemPtr)
    }

    fn wrapper_depth(&self) -> usize {
        match self {
            Self::Wrapper(fields) | Self::WrapperRef(fields) => {
                1 + fields.values().map(Self::wrapper_depth).max().unwrap_or(0)
            }
            _ => 0,
        }
    }

    fn promote_for_wrapper_or_phi(&self) -> Self {
        match self {
            Self::BaseElemPtr => Self::OffsetElemPtr,
            Self::Wrapper(fields) => Self::Wrapper(
                fields
                    .iter()
                    .map(|(&k, r)| (k, r.promote_for_wrapper_or_phi()))
                    .collect(),
            ),
            Self::WrapperRef(fields) => Self::WrapperRef(
                fields
                    .iter()
                    .map(|(&k, r)| (k, r.promote_for_wrapper_or_phi()))
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    fn merge(&self, incoming: &Self) -> Option<(Self, bool)> {
        if self == incoming {
            return Some((self.clone(), false));
        }
        match (self, incoming) {
            (Self::BaseElemPtr, Self::OffsetElemPtr) => Some((Self::OffsetElemPtr, true)),
            (Self::OffsetElemPtr, Self::BaseElemPtr) => Some((Self::OffsetElemPtr, false)),
            (Self::Wrapper(a), Self::Wrapper(b)) => {
                let (merged, changed) = merge_flat_role_maps(a, b)?;
                Some((Self::Wrapper(merged), changed))
            }
            (Self::WrapperRef(a), Self::WrapperRef(b)) => {
                let (merged, changed) = merge_flat_role_maps(a, b)?;
                Some((Self::WrapperRef(merged), changed))
            }
            _ => None,
        }
    }

    fn compatible_exact(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Slice, Self::Slice)
            | (Self::BaseElemPtr | Self::OffsetElemPtr, Self::BaseElemPtr | Self::OffsetElemPtr)
            | (Self::ElemPtrFieldRef, Self::ElemPtrFieldRef)
            | (Self::SliceFieldRef, Self::SliceFieldRef) => true,
            (Self::Wrapper(a), Self::Wrapper(b)) | (Self::WrapperRef(a), Self::WrapperRef(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .all(|(k, ra)| b.get(k).is_some_and(|rb| ra.compatible_exact(rb)))
            }
            _ => false,
        }
    }
}

fn merge_flat_role_maps(
    existing: &BTreeMap<u32, FlatReadOnlySliceRole>,
    incoming: &BTreeMap<u32, FlatReadOnlySliceRole>,
) -> Option<(BTreeMap<u32, FlatReadOnlySliceRole>, bool)> {
    let mut out = existing.clone();
    let mut changed = false;
    for (&k, inc) in incoming {
        match out.get(&k) {
            Some(cur) => {
                let (merged, c) = cur.merge(inc)?;
                if c {
                    out.insert(k, merged);
                    changed = true;
                }
            }
            None => {
                out.insert(k, inc.promote_for_wrapper_or_phi());
                changed = true;
            }
        }
    }
    Some((out, changed))
}

struct FlatReadOnlySliceClosure {
    slice_vals: BTreeSet<ValueId>,
    dead_field_refs: BTreeSet<ValueId>,
    elem_ptrs: BTreeMap<ValueId, ElemPtrOrigin>,
    must_materialize: BTreeSet<ValueId>,
    ptr_diffs: Vec<(ValueId, ValueId, ValueId, bool)>,
    ptr_cmps: Vec<(ValueId, BinaryOp, ValueId, ValueId)>,
    access_count: usize,
}

fn flat_is_mut_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { mutable: true, .. })
    )
}

fn flat_is_bool_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Bool)
    )
}

fn flat_is_multi_field_wrapper_ty(table: &TypeTable, ty: TypeId) -> bool {
    if table.crosses_transparent_union(ty) || table.transparent_field(ty).is_some() {
        return false;
    }
    let Some(desc) = table.get(table.peeled(ty)) else {
        return false;
    };
    desc.js.is_indirect
        && !desc.layout.is_zst()
        && matches!(
            desc.kind,
            TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            } | TypeKind::Tuple(_)
        )
}

fn flat_is_scalar_slot_field_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(table.peeled(ty)) else {
        return false;
    };
    let TypeKind::Reference { pointee, .. } = desc.kind else {
        return false;
    };
    if table.crosses_transparent_union(pointee) {
        return false;
    }
    let Some(pt_desc) = table.get(table.peeled(pointee)) else {
        return false;
    };
    !pt_desc.js.is_indirect && !pt_desc.js.needs_clone && !pt_desc.layout.is_zst()
}

fn flat_ptr_pointee_peeled(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let pointee = value::pointee_of(table, table.peeled(ty))?;
    if table.crosses_transparent_union(pointee) {
        return None;
    }
    Some(table.peeled(pointee))
}

fn flat_is_transparent_wrap(
    func: &Func,
    table: &TypeTable,
    ty: TypeId,
    fields: &[ValueId],
    v: ValueId,
) -> bool {
    if table.crosses_transparent_union(ty) {
        return false;
    }
    let Some(tf) = table.transparent_field(ty) else {
        return false;
    };
    let tf_idx = tf.field as usize;
    fields.get(tf_idx) == Some(&v)
        && fields
            .iter()
            .enumerate()
            .all(|(i, &f)| i == tf_idx || (f != v && table.is_zst(func.values[f].ty)))
}

fn flat_is_transparent_extract(
    func: &Func,
    table: &TypeTable,
    base: ValueId,
    variant: Option<u32>,
    field: u32,
) -> bool {
    if variant.is_some() {
        return false;
    }
    let base_ty = func.values[base].ty;
    !table.crosses_transparent_union(base_ty)
        && table
            .transparent_field(base_ty)
            .is_some_and(|tf| tf.field == field)
}

fn flat_is_transparent_field_on_ty(table: &TypeTable, ty: TypeId, field: u32) -> bool {
    !table.crosses_transparent_union(ty)
        && table
            .transparent_field(ty)
            .is_some_and(|tf| tf.field == field)
}

struct SliceCfgInfo {
    term_blocks: Vec<Vec<RBlockId>>,
    incoming_edges: Vec<Vec<RBlockId>>,
}

impl SliceCfgInfo {
    fn build(func: &Func) -> Self {
        let mut term_blocks: Vec<Vec<RBlockId>> = vec![Vec::new(); func.values.len()];
        let mut incoming_edges: Vec<Vec<RBlockId>> = vec![Vec::new(); func.blocks.len()];
        for (bi, block) in func.blocks.iter_enumerated() {
            block.term.for_each_use(|u| {
                if let Some(list) = term_blocks.get_mut(u.0 as usize) {
                    if list.last().copied() != Some(bi) {
                        list.push(bi);
                    }
                }
            });
            block.term.for_each_succ(|succ| {
                if let Some(preds) = incoming_edges.get_mut(succ.0 as usize) {
                    if !preds.contains(&bi) {
                        preds.push(bi);
                    }
                }
            });
        }
        Self {
            term_blocks,
            incoming_edges,
        }
    }
}

enum FlatSliceStep {
    Accepted,
    Unhandled,
    Rejected,
}

struct FlatReadOnlySliceCollector<'a> {
    cx: &'a PairArrayAnalyzeCx<'a>,
    flat_info: FlatI64ArrayInfo,
    peeled_elem: TypeId,
    cfg: Option<SliceCfgInfo>,
    roles: BTreeMap<ValueId, FlatReadOnlySliceRole>,
    cell_roles: BTreeMap<CellId, FlatReadOnlySliceRole>,
    slice_vals: BTreeSet<ValueId>,
    dead_field_refs: BTreeSet<ValueId>,
    elem_ptrs: BTreeMap<ValueId, ElemPtrOrigin>,
    must_materialize: BTreeSet<ValueId>,
    queue: Vec<ValueId>,
    cell_queue: Vec<CellId>,
    pending_ptr_diffs: Vec<(ValueId, ValueId, ValueId, bool)>,
    pending_ptr_cmps: Vec<(ValueId, BinaryOp, ValueId, ValueId)>,
    pending_field_writes: Vec<(ValueId, u32, ValueId)>,
    pending_store_through_writes: Vec<(ValueId, ValueId)>,
    pending_cell_stores: Vec<(CellId, ValueId)>,
    pending_phis: Vec<(RBlockId, usize, ValueId)>,
    access_count: usize,
}

impl<'a> FlatReadOnlySliceCollector<'a> {
    fn record_role(
        &mut self,
        res: ValueId,
        next_role: FlatReadOnlySliceRole,
        elem_origin: Option<ElemPtrOrigin>,
    ) -> Option<()> {
        match self.roles.get(&res) {
            Some(existing) => {
                let (merged, changed) = existing.merge(&next_role)?;
                if changed {
                    self.roles.insert(res, merged);
                    self.queue.push(res);
                }
                Some(())
            }
            None => {
                if matches!(next_role, FlatReadOnlySliceRole::Slice) {
                    self.slice_vals.insert(res);
                } else if matches!(next_role, FlatReadOnlySliceRole::SliceFieldRef) {
                    self.dead_field_refs.insert(res);
                } else if next_role.is_elem_ptr() {
                    self.elem_ptrs.insert(res, elem_origin?);
                }
                self.roles.insert(res, next_role);
                self.queue.push(res);
                Some(())
            }
        }
    }

    fn record_cell(&mut self, cell: CellId, next_role: FlatReadOnlySliceRole) -> Option<()> {
        let promoted = next_role.promote_for_wrapper_or_phi();
        match self.cell_roles.get(&cell) {
            Some(existing) => {
                let (merged, changed) = existing.merge(&promoted)?;
                if changed {
                    self.cell_roles.insert(cell, merged);
                    self.cell_queue.push(cell);
                }
                Some(())
            }
            None => {
                self.cell_roles.insert(cell, promoted);
                self.cell_queue.push(cell);
                Some(())
            }
        }
    }

    fn step_common(
        &mut self,
        v: ValueId,
        role: &FlatReadOnlySliceRole,
        next_elem_origin: Option<ElemPtrOrigin>,
        op: &Op,
    ) -> FlatSliceStep {
        match &op.kind {
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue: DropGlue::None,
            } if *r == v && path.is_empty() => FlatSliceStep::Accepted,
            OpKind::Copy(src) | OpKind::Move(src) if *src == v => match op.result {
                Some(res)
                    if self
                        .record_role(res, role.clone(), next_elem_origin)
                        .is_some() =>
                {
                    FlatSliceStep::Accepted
                }
                _ => FlatSliceStep::Rejected,
            },
            OpKind::Aggregate {
                ty,
                variant: 0,
                active_field: None,
                fields,
            } if fields.contains(&v) => {
                if flat_is_transparent_wrap(self.cx.func, self.cx.table, *ty, fields, v)
                    && !flat_is_mut_ref_ty(self.cx.table, *ty)
                {
                    return match op.result {
                        Some(res)
                            if self
                                .record_role(res, role.clone(), next_elem_origin)
                                .is_some() =>
                        {
                            FlatSliceStep::Accepted
                        }
                        _ => FlatSliceStep::Rejected,
                    };
                }
                if !matches!(
                    role,
                    FlatReadOnlySliceRole::ElemPtrFieldRef | FlatReadOnlySliceRole::SliceFieldRef
                ) && role.wrapper_depth() < MAX_FLAT_SLICE_WRAPPER_DEPTH
                    && flat_is_multi_field_wrapper_ty(self.cx.table, *ty)
                {
                    let Some(res) = op.result else {
                        return FlatSliceStep::Rejected;
                    };
                    if role.is_elem_ptr() {
                        self.must_materialize.insert(v);
                    }
                    let elem_role = role.promote_for_wrapper_or_phi();
                    let mut map = BTreeMap::new();
                    for (idx, &fv) in fields.iter().enumerate() {
                        if fv == v {
                            map.insert(idx as u32, elem_role.clone());
                        }
                    }
                    return if self
                        .record_role(res, FlatReadOnlySliceRole::Wrapper(map), None)
                        .is_some()
                    {
                        FlatSliceStep::Accepted
                    } else {
                        FlatSliceStep::Rejected
                    };
                }
                FlatSliceStep::Rejected
            }
            OpKind::Field {
                base,
                variant,
                field,
            } if *base == v
                && flat_is_transparent_extract(
                    self.cx.func,
                    self.cx.table,
                    *base,
                    *variant,
                    *field,
                ) =>
            {
                match op.result {
                    Some(res)
                        if (!matches!(
                            role,
                            FlatReadOnlySliceRole::Slice
                                | FlatReadOnlySliceRole::BaseElemPtr
                                | FlatReadOnlySliceRole::OffsetElemPtr
                        ) || !flat_is_mut_ref_ty(
                            self.cx.table,
                            self.cx.func.values[res].ty,
                        )) && self
                            .record_role(res, role.clone(), next_elem_origin)
                            .is_some() =>
                    {
                        FlatSliceStep::Accepted
                    }
                    _ => FlatSliceStep::Rejected,
                }
            }
            OpKind::CellStore { cell, v: src }
                if *src == v
                    && !matches!(
                        role,
                        FlatReadOnlySliceRole::ElemPtrFieldRef
                            | FlatReadOnlySliceRole::SliceFieldRef
                    ) =>
            {
                if role.is_elem_ptr() {
                    self.must_materialize.insert(v);
                }
                if self.record_cell(*cell, role.clone()).is_some() {
                    self.pending_cell_stores.push((*cell, v));
                    FlatSliceStep::Accepted
                } else {
                    FlatSliceStep::Rejected
                }
            }
            OpKind::SetField {
                base,
                variant: None,
                field,
                v: rhs,
            } if *rhs == v && *base != v => {
                if role.is_elem_ptr() {
                    self.must_materialize.insert(v);
                }
                self.pending_field_writes.push((*base, *field, v));
                FlatSliceStep::Accepted
            }
            OpKind::StoreThrough { ptr, v: rhs } if *rhs == v && *ptr != v => {
                if role.is_elem_ptr() {
                    self.must_materialize.insert(v);
                }
                self.pending_store_through_writes.push((*ptr, v));
                FlatSliceStep::Accepted
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && args[1] == v
                    && args[0] != v
                    && self.cx.interns.str(*name) == Some("write_via_move")
                    && op
                        .result
                        .is_none_or(|r| self.cx.table.is_zst(self.cx.func.values[r].ty)) =>
            {
                if role.is_elem_ptr() {
                    self.must_materialize.insert(v);
                }
                self.pending_store_through_writes.push((args[0], v));
                FlatSliceStep::Accepted
            }
            _ => FlatSliceStep::Unhandled,
        }
    }

    fn step_slice_cast_target(&mut self, to: TypeId, res: Option<ValueId>) -> Option<()> {
        let res = res?;
        if flat_is_mut_ref_ty(self.cx.table, to) {
            return None;
        }
        let to_pt = flat_ptr_pointee_peeled(self.cx.table, to)?;
        if matches!(
            self.cx.table.get(to_pt).map(|d| &d.kind),
            Some(TypeKind::Slice(el)) if self.cx.table.peeled(*el) == self.peeled_elem
        ) {
            self.record_role(res, FlatReadOnlySliceRole::Slice, None)
        } else if to_pt == self.peeled_elem {
            self.record_role(
                res,
                FlatReadOnlySliceRole::BaseElemPtr,
                Some(ElemPtrOrigin::Const(0)),
            )
        } else {
            None
        }
    }

    fn step_slice_borrow_path(
        &mut self,
        root_v: Option<ValueId>,
        path: &[Proj],
        op: &Op,
    ) -> Option<()> {
        let res = op.result?;
        let res_ty = self.cx.func.values[res].ty;
        if flat_is_mut_ref_ty(self.cx.table, res_ty) {
            return None;
        }
        let res_pt = flat_ptr_pointee_peeled(self.cx.table, res_ty)?;
        match path {
            [Proj::Deref] => {
                let is_slice = matches!(
                    self.cx.table.get(res_pt).map(|d| &d.kind),
                    Some(TypeKind::Slice(el)) if self.cx.table.peeled(*el) == self.peeled_elem
                );
                is_slice.then_some(())?;
                self.record_role(res, FlatReadOnlySliceRole::Slice, None)
            }
            [Proj::Deref, step] => {
                if res_pt != self.peeled_elem {
                    return None;
                }
                if let Proj::Index(idx_v) = *step {
                    if Some(idx_v) == root_v
                        || self.cx.table.int_repr(self.cx.func.values[idx_v].ty) != IntRepr::Number
                    {
                        return None;
                    }
                }
                let origin = match classify_array_elem_path(
                    self.cx.func,
                    self.cx.table,
                    self.cx.defs,
                    self.flat_info.elem_ty,
                    self.flat_info.len,
                    std::slice::from_ref(step),
                )? {
                    RawArrayStep::Const(k) => ElemPtrOrigin::Const(k),
                    RawArrayStep::Dynamic(idx_v) => ElemPtrOrigin::DynamicDirect(idx_v),
                };
                self.record_role(res, FlatReadOnlySliceRole::OffsetElemPtr, Some(origin))
            }
            _ => None,
        }
    }

    fn step_slice_use(&mut self, v: ValueId, op: &Op) -> Option<()> {
        match &op.kind {
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: uv,
                ..
            } if *uv == v => Some(()),
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v] && self.cx.interns.str(*name) == Some("ptr_metadata") =>
            {
                Some(())
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Value(r),
                path,
                mutable: false,
            } if *r == v => self.step_slice_borrow_path(Some(v), path, op),
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && args[0] == v
                    && args[1] != v
                    && self.cx.interns.str(*name) == Some("slice_get_unchecked") =>
            {
                let res = op.result?;
                let res_ty = self.cx.func.values[res].ty;
                if self.cx.table.int_repr(self.cx.func.values[args[1]].ty) != IntRepr::Number
                    || flat_is_mut_ref_ty(self.cx.table, res_ty)
                    || flat_ptr_pointee_peeled(self.cx.table, res_ty) != Some(self.peeled_elem)
                {
                    return None;
                }
                let origin = if let Some(k) =
                    const_usize_index(self.cx.func, self.cx.defs, args[1], self.flat_info.len)
                {
                    ElemPtrOrigin::Const(k)
                } else {
                    ElemPtrOrigin::DynamicDirect(args[1])
                };
                self.record_role(res, FlatReadOnlySliceRole::OffsetElemPtr, Some(origin))
            }
            OpKind::Cast {
                kind:
                    CastKind::Subtype
                    | CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Transmute,
                v: src,
                to,
                ..
            } if *src == v => self.step_slice_cast_target(*to, op.result),
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v]
                    && matches!(
                        self.cx.interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
            {
                let res = op.result?;
                self.step_slice_cast_target(self.cx.func.values[res].ty, Some(res))
            }
            _ => None,
        }
    }

    fn step_elem_offset(&mut self, base: ValueId, delta: ValueId, op: &Op) -> Option<()> {
        let res = op.result?;
        let res_ty = self.cx.func.values[res].ty;
        if self.cx.table.int_repr(self.cx.func.values[delta].ty) != IntRepr::Number
            || flat_is_mut_ref_ty(self.cx.table, res_ty)
            || flat_ptr_pointee_peeled(self.cx.table, res_ty) != Some(self.peeled_elem)
        {
            return None;
        }
        let origin = match self.elem_ptrs.get(&base).copied()? {
            ElemPtrOrigin::Const(c) => {
                if let Some(d) = const_offset_i128(self.cx.func, self.cx.table, self.cx.defs, delta)
                {
                    if let Ok(sum) = usize::try_from(c as i128 + d) {
                        if sum <= self.flat_info.len {
                            ElemPtrOrigin::Const(sum)
                        } else {
                            ElemPtrOrigin::Offset { base, delta }
                        }
                    } else {
                        ElemPtrOrigin::Offset { base, delta }
                    }
                } else if c == 0 {
                    ElemPtrOrigin::DynamicDirect(delta)
                } else {
                    ElemPtrOrigin::Offset { base, delta }
                }
            }
            _ => ElemPtrOrigin::Offset { base, delta },
        };
        self.record_role(res, FlatReadOnlySliceRole::OffsetElemPtr, Some(origin))
    }

    fn step_elem_use(
        &mut self,
        v: ValueId,
        role: &FlatReadOnlySliceRole,
        next_elem_origin: Option<ElemPtrOrigin>,
        op: &Op,
    ) -> Option<()> {
        match &op.kind {
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Value(r),
                path,
                mutable: false,
            } if *r == v && path.as_slice() == [Proj::Deref] => {
                let res = op.result?;
                let res_ty = self.cx.func.values[res].ty;
                if flat_is_mut_ref_ty(self.cx.table, res_ty)
                    || flat_ptr_pointee_peeled(self.cx.table, res_ty) != Some(self.peeled_elem)
                {
                    return None;
                }
                self.record_role(res, role.clone(), next_elem_origin)
            }
            OpKind::Cast {
                kind:
                    CastKind::Subtype
                    | CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Transmute,
                v: src,
                to,
                ..
            } if *src == v => {
                let res = op.result?;
                if flat_is_mut_ref_ty(self.cx.table, *to)
                    || flat_ptr_pointee_peeled(self.cx.table, *to) != Some(self.peeled_elem)
                {
                    return None;
                }
                self.record_role(res, role.clone(), next_elem_origin)
            }
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v]
                    && matches!(
                        self.cx.interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
            {
                let res = op.result?;
                let res_ty = self.cx.func.values[res].ty;
                if flat_is_mut_ref_ty(self.cx.table, res_ty)
                    || flat_ptr_pointee_peeled(self.cx.table, res_ty) != Some(self.peeled_elem)
                {
                    return None;
                }
                self.record_role(res, role.clone(), next_elem_origin)
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } if *l == v && *r != v => self.step_elem_offset(v, *r, op),
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && args[0] == v
                    && args[1] != v
                    && matches!(self.cx.interns.str(*name), Some("offset" | "arith_offset")) =>
            {
                self.step_elem_offset(v, args[1], op)
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && (args[0] == v || args[1] == v)
                    && matches!(
                        self.cx.interns.str(*name),
                        Some("ptr_offset_from" | "ptr_offset_from_unsigned")
                    ) =>
            {
                let res = op.result?;
                if self.cx.table.int_repr(self.cx.func.values[res].ty) != IntRepr::Number {
                    return None;
                }
                let is_unsigned = self.cx.interns.str(*name) == Some("ptr_offset_from_unsigned");
                self.pending_ptr_diffs
                    .push((res, args[0], args[1], is_unsigned));
                Some(())
            }
            OpKind::Binary {
                op:
                    bin @ (BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge),
                l,
                r,
                ..
            } if *l == v || *r == v => {
                let res = op.result?;
                if !flat_is_bool_ty(self.cx.table, self.cx.func.values[res].ty) {
                    return None;
                }
                self.pending_ptr_cmps.push((res, *bin, *l, *r));
                Some(())
            }
            OpKind::Deref(ptr) if *ptr == v => {
                if self.cx.table.peeled(self.cx.func.values[op.result?].ty) != self.peeled_elem {
                    return None;
                }
                if matches!(
                    self.elem_ptrs.get(&v),
                    Some(ElemPtrOrigin::Const(k)) if *k >= self.flat_info.len
                ) {
                    return None;
                }
                self.access_count += 1;
                Some(())
            }
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v]
                    && self.cx.interns.str(*name) == Some("read_via_copy") =>
            {
                if self.cx.table.peeled(self.cx.func.values[op.result?].ty) != self.peeled_elem {
                    return None;
                }
                if matches!(
                    self.elem_ptrs.get(&v),
                    Some(ElemPtrOrigin::Const(k)) if *k >= self.flat_info.len
                ) {
                    return None;
                }
                self.access_count += 1;
                Some(())
            }
            _ => None,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared projection walk mirroring plan::flat_i64_array::step_borrow_from_role"
    )]
    fn step_borrow_from_role(
        &mut self,
        root_v: Option<ValueId>,
        start_ty: TypeId,
        start_role: &FlatReadOnlySliceRole,
        is_ref: bool,
        path: &[Proj],
        mutable: bool,
        op: &Op,
    ) -> Option<()> {
        let res = op.result?;
        let res_ty = self.cx.func.values[res].ty;
        let (mut cur_ty, mut rest) = if is_ref {
            let (Proj::Deref, tail) = path.split_first()? else {
                return None;
            };
            let pt = flat_ptr_pointee_peeled(self.cx.table, start_ty)?;
            (pt, tail)
        } else {
            (start_ty, path)
        };
        let mut cur_role = start_role.clone();
        while let Some((step, tail)) = rest.split_first() {
            match &cur_role {
                FlatReadOnlySliceRole::Wrapper(fields) => {
                    let Proj::Field { field, ty } = *step else {
                        return None;
                    };
                    if let Some(next_role) = fields.get(&field) {
                        cur_role = next_role.clone();
                        cur_ty = ty;
                        rest = tail;
                    } else {
                        if path
                            .iter()
                            .any(|p| matches!(p, Proj::Index(iv) if Some(*iv) == root_v))
                        {
                            return None;
                        }
                        return Some(());
                    }
                }
                FlatReadOnlySliceRole::BaseElemPtr | FlatReadOnlySliceRole::OffsetElemPtr => {
                    if let Proj::Field { field, ty } = *step {
                        if flat_is_transparent_field_on_ty(self.cx.table, cur_ty, field) {
                            cur_ty = ty;
                            rest = tail;
                            continue;
                        }
                    }
                    return None;
                }
                FlatReadOnlySliceRole::Slice => {
                    if let Proj::Field { field, ty } = *step {
                        if flat_is_transparent_field_on_ty(self.cx.table, cur_ty, field) {
                            cur_ty = ty;
                            rest = tail;
                            continue;
                        }
                    }
                    if mutable {
                        return None;
                    }
                    return self.step_slice_borrow_path(root_v, rest, op);
                }
                _ => return None,
            }
        }
        match cur_role {
            FlatReadOnlySliceRole::Wrapper(fields) => {
                flat_is_multi_field_wrapper_ty(self.cx.table, cur_ty).then_some(())?;
                self.record_role(res, FlatReadOnlySliceRole::WrapperRef(fields), None)
            }
            FlatReadOnlySliceRole::BaseElemPtr | FlatReadOnlySliceRole::OffsetElemPtr => {
                flat_is_scalar_slot_field_ref_ty(self.cx.table, res_ty).then_some(())?;
                self.record_role(res, FlatReadOnlySliceRole::ElemPtrFieldRef, None)
            }
            FlatReadOnlySliceRole::Slice => {
                self.record_role(res, FlatReadOnlySliceRole::SliceFieldRef, None)
            }
            _ => None,
        }
    }

    fn step_wrapper_use(
        &mut self,
        v: ValueId,
        fields: &BTreeMap<u32, FlatReadOnlySliceRole>,
        op: &Op,
    ) -> Option<()> {
        match &op.kind {
            OpKind::Drop {
                root: Root::Value(r),
                glue: DropGlue::None,
                ..
            } if *r == v => Some(()),
            OpKind::Field {
                base,
                variant: None,
                field,
            } if *base == v => match fields.get(field) {
                Some(f_role) => {
                    let elem_origin = f_role.is_elem_ptr().then_some(ElemPtrOrigin::NormalOp);
                    self.record_role(op.result?, f_role.clone(), elem_origin)
                }
                None => Some(()),
            },
            OpKind::SetField {
                base,
                variant: None,
                field,
                v: rhs,
            } if *base == v && *rhs != v => {
                if fields.contains_key(field) {
                    self.pending_field_writes.push((v, *field, *rhs));
                }
                Some(())
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable,
            } if *r == v => self.step_borrow_from_role(
                Some(v),
                self.cx.func.values[v].ty,
                &FlatReadOnlySliceRole::Wrapper(fields.clone()),
                false,
                path,
                *mutable,
                op,
            ),
            _ => None,
        }
    }

    fn step_wrapper_ref_use(
        &mut self,
        v: ValueId,
        fields: &BTreeMap<u32, FlatReadOnlySliceRole>,
        op: &Op,
    ) -> Option<()> {
        match &op.kind {
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PointerCoercion,
                v: src,
                to,
                ..
            } if *src == v => {
                let from_pt = flat_ptr_pointee_peeled(self.cx.table, self.cx.func.values[v].ty)?;
                if flat_ptr_pointee_peeled(self.cx.table, *to) != Some(from_pt) {
                    return None;
                }
                self.record_role(
                    op.result?,
                    FlatReadOnlySliceRole::WrapperRef(fields.clone()),
                    None,
                )
            }
            OpKind::Deref(ptr) if *ptr == v => self.record_role(
                op.result?,
                FlatReadOnlySliceRole::Wrapper(fields.clone()),
                None,
            ),
            OpKind::StoreThrough { ptr, v: rhs } if *ptr == v && *rhs != v => {
                self.pending_store_through_writes.push((v, *rhs));
                Some(())
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable,
            } if *r == v => self.step_borrow_from_role(
                Some(v),
                self.cx.func.values[v].ty,
                &FlatReadOnlySliceRole::Wrapper(fields.clone()),
                true,
                path,
                *mutable,
                op,
            ),
            _ => None,
        }
    }

    fn step_field_ref_use(&mut self, v: ValueId, is_slice_ref: bool, op: &Op) -> Option<()> {
        let same_ref_role = if is_slice_ref {
            FlatReadOnlySliceRole::SliceFieldRef
        } else {
            FlatReadOnlySliceRole::ElemPtrFieldRef
        };
        let load_role = if is_slice_ref {
            FlatReadOnlySliceRole::Slice
        } else {
            FlatReadOnlySliceRole::OffsetElemPtr
        };
        let load_origin = (!is_slice_ref).then_some(ElemPtrOrigin::NormalOp);
        match &op.kind {
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                ..
            } if *r == v && path.as_slice() == [Proj::Deref] => {
                self.record_role(op.result?, same_ref_role, None)
            }
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PointerCoercion,
                v: src,
                to,
                ..
            } if *src == v => {
                let from_pt = flat_ptr_pointee_peeled(self.cx.table, self.cx.func.values[v].ty)?;
                if flat_ptr_pointee_peeled(self.cx.table, *to) != Some(from_pt) {
                    return None;
                }
                self.record_role(op.result?, same_ref_role, None)
            }
            OpKind::Deref(ptr) if *ptr == v => self.record_role(op.result?, load_role, load_origin),
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v]
                    && self.cx.interns.str(*name) == Some("read_via_copy") =>
            {
                self.record_role(op.result?, load_role, load_origin)
            }
            OpKind::StoreThrough { ptr, v: rhs } if *ptr == v && *rhs != v => {
                self.pending_store_through_writes.push((v, *rhs));
                Some(())
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && args[0] == v
                    && args[1] != v
                    && self.cx.interns.str(*name) == Some("write_via_move")
                    && op
                        .result
                        .is_none_or(|r| self.cx.table.is_zst(self.cx.func.values[r].ty)) =>
            {
                self.pending_store_through_writes.push((v, args[1]));
                Some(())
            }
            _ => None,
        }
    }

    fn step_cell(&mut self, cell: CellId) -> Option<()> {
        let role = self.cell_roles.get(&cell)?.clone();
        let cell_ty = self.cx.func.cells[cell].ty;
        for &(bi, oi) in &self.cx.uses.cell_ops[cell.0 as usize] {
            let op = self.cx.func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::CellAlloc(c) if *c == cell => {}
                OpKind::Drop {
                    root: Root::Cell(c),
                    glue: DropGlue::None,
                    ..
                } if *c == cell => {}
                OpKind::CellStore { cell: c, v } if *c == cell => {
                    self.pending_cell_stores.push((cell, *v));
                }
                OpKind::CellLoad(c) if *c == cell => {
                    let elem_origin = role.is_elem_ptr().then_some(ElemPtrOrigin::NormalOp);
                    self.record_role(op.result?, role.clone(), elem_origin)?;
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    mutable,
                } if *c == cell => {
                    self.step_borrow_from_role(None, cell_ty, &role, false, path, *mutable, op)?;
                }
                _ => return None,
            }
        }
        Some(())
    }

    fn step_term_uses(&mut self, v: ValueId, role: &FlatReadOnlySliceRole) -> Option<()> {
        if !self.cx.uses.term_used[v.0 as usize] {
            return Some(());
        }
        if matches!(
            role,
            FlatReadOnlySliceRole::Slice
                | FlatReadOnlySliceRole::SliceFieldRef
                | FlatReadOnlySliceRole::ElemPtrFieldRef
        ) {
            return None;
        }
        let func = self.cx.func;
        let cfg = self.cfg.get_or_insert_with(|| SliceCfgInfo::build(func));
        let blocks = cfg.term_blocks.get(v.0 as usize)?.clone();
        let promoted = role.promote_for_wrapper_or_phi();
        let param_origin = promoted.is_elem_ptr().then_some(ElemPtrOrigin::NormalOp);
        for bi in blocks {
            let block = func.blocks.get(bi)?;
            let mut visit_target = |target: &BlockTarget| -> Option<()> {
                let tblock = func.blocks.get(target.block)?;
                for (pos, &arg) in target.args.iter().enumerate() {
                    if arg == v {
                        let &param = tblock.params.get(pos)?;
                        if role.is_elem_ptr() {
                            self.must_materialize.insert(v);
                        }
                        self.record_role(param, promoted.clone(), param_origin)?;
                        self.pending_phis.push((target.block, pos, param));
                    }
                }
                Some(())
            };
            match &block.term {
                RTerm::Goto(target) => visit_target(target)?,
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    if *scrut == v {
                        return None;
                    }
                    for case in cases {
                        visit_target(&case.target)?;
                    }
                    visit_target(default)?;
                }
                _ => return None,
            }
        }
        Some(())
    }

    fn verify_pending(&mut self) -> Option<()> {
        for &(_, a, b, _) in &self.pending_ptr_diffs {
            if !self
                .roles
                .get(&a)
                .is_some_and(FlatReadOnlySliceRole::is_elem_ptr)
                || !self
                    .roles
                    .get(&b)
                    .is_some_and(FlatReadOnlySliceRole::is_elem_ptr)
            {
                return None;
            }
        }
        for &(_, _, l, r) in &self.pending_ptr_cmps {
            if !self
                .roles
                .get(&l)
                .is_some_and(FlatReadOnlySliceRole::is_elem_ptr)
                || !self
                    .roles
                    .get(&r)
                    .is_some_and(FlatReadOnlySliceRole::is_elem_ptr)
            {
                return None;
            }
        }
        for &(base, field, rhs) in &self.pending_field_writes {
            let Some(FlatReadOnlySliceRole::Wrapper(fields)) = self.roles.get(&base) else {
                return None;
            };
            let expected = fields.get(&field)?;
            let actual = self.roles.get(&rhs)?;
            if !expected.compatible_exact(actual) {
                return None;
            }
            if actual.is_elem_ptr() {
                self.must_materialize.insert(rhs);
            }
        }
        for &(ptr, rhs) in &self.pending_store_through_writes {
            let (ptr_role, rhs_role) = (self.roles.get(&ptr)?, self.roles.get(&rhs)?);
            let ok = match ptr_role {
                FlatReadOnlySliceRole::ElemPtrFieldRef => rhs_role.is_elem_ptr(),
                FlatReadOnlySliceRole::SliceFieldRef => {
                    matches!(rhs_role, FlatReadOnlySliceRole::Slice)
                }
                FlatReadOnlySliceRole::WrapperRef(fields) => {
                    FlatReadOnlySliceRole::Wrapper(fields.clone()).compatible_exact(rhs_role)
                }
                _ => false,
            };
            if !ok {
                return None;
            }
            if rhs_role.is_elem_ptr() {
                self.must_materialize.insert(rhs);
            }
        }
        for &(cell, rhs) in &self.pending_cell_stores {
            let (c_role, rhs_role) = (self.cell_roles.get(&cell)?, self.roles.get(&rhs)?);
            if !c_role.compatible_exact(rhs_role) {
                return None;
            }
            if rhs_role.is_elem_ptr() {
                self.must_materialize.insert(rhs);
            }
        }
        if !self.pending_phis.is_empty() {
            let func = self.cx.func;
            let cfg = self.cfg.get_or_insert_with(|| SliceCfgInfo::build(func));
            let incoming_edges = cfg.incoming_edges.clone();
            for &(target_block, pos, param) in &self.pending_phis {
                let param_role = self.roles.get(&param)?.clone();
                let preds = incoming_edges.get(target_block.0 as usize)?;
                if preds.is_empty() {
                    return None;
                }
                for &pred_bi in preds {
                    let pred_block = func.blocks.get(pred_bi)?;
                    let mut check_edge = |target: &BlockTarget| -> Option<()> {
                        if target.block != target_block {
                            return Some(());
                        }
                        let &arg = target.args.get(pos)?;
                        let arg_role = self.roles.get(&arg)?;
                        if !param_role.compatible_exact(arg_role) {
                            return None;
                        }
                        if arg_role.is_elem_ptr() {
                            self.must_materialize.insert(arg);
                        }
                        Some(())
                    };
                    match &pred_block.term {
                        RTerm::Goto(target) => check_edge(target)?,
                        RTerm::Switch { cases, default, .. } => {
                            for case in cases {
                                check_edge(&case.target)?;
                            }
                            check_edge(default)?;
                        }
                        _ => return None,
                    }
                }
            }
        }
        Some(())
    }

    fn run(mut self) -> Option<FlatReadOnlySliceClosure> {
        while !self.queue.is_empty() || !self.cell_queue.is_empty() {
            while let Some(v) = self.queue.pop() {
                let role = self.roles[&v].clone();
                self.step_term_uses(v, &role)?;
                if role.is_elem_ptr()
                    && !self.cx.uses.val_uses[v.0 as usize].is_empty()
                    && !self.cx.plan.inline.contains(&v)
                    && !self.cx.plan.names.contains_key(&v)
                {
                    return None;
                }
                let next_elem_origin = self.elem_ptrs.get(&v).copied().map(|origin| match origin {
                    ElemPtrOrigin::Const(k) => ElemPtrOrigin::Const(k),
                    ElemPtrOrigin::DynamicDirect(_)
                    | ElemPtrOrigin::DynamicAlias(_)
                    | ElemPtrOrigin::Offset { .. }
                    | ElemPtrOrigin::NormalOp => ElemPtrOrigin::DynamicAlias(v),
                });

                for &(bi, oi) in &self.cx.uses.val_uses[v.0 as usize] {
                    let op = self.cx.func.blocks[bi].op(oi)?;
                    match self.step_common(v, &role, next_elem_origin, op) {
                        FlatSliceStep::Accepted => continue,
                        FlatSliceStep::Rejected => return None,
                        FlatSliceStep::Unhandled => {}
                    }
                    match &role {
                        FlatReadOnlySliceRole::Slice => self.step_slice_use(v, op)?,
                        FlatReadOnlySliceRole::BaseElemPtr
                        | FlatReadOnlySliceRole::OffsetElemPtr => {
                            self.step_elem_use(v, &role, next_elem_origin, op)?;
                        }
                        FlatReadOnlySliceRole::Wrapper(fields) => {
                            self.step_wrapper_use(v, fields, op)?;
                        }
                        FlatReadOnlySliceRole::WrapperRef(fields) => {
                            self.step_wrapper_ref_use(v, fields, op)?;
                        }
                        FlatReadOnlySliceRole::ElemPtrFieldRef => {
                            self.step_field_ref_use(v, false, op)?;
                        }
                        FlatReadOnlySliceRole::SliceFieldRef => {
                            self.step_field_ref_use(v, true, op)?;
                        }
                    }
                }
            }
            while let Some(cell) = self.cell_queue.pop() {
                self.step_cell(cell)?;
            }
        }
        self.verify_pending()?;
        Some(FlatReadOnlySliceClosure {
            slice_vals: self.slice_vals,
            dead_field_refs: self.dead_field_refs,
            elem_ptrs: self.elem_ptrs,
            must_materialize: self.must_materialize,
            ptr_diffs: self.pending_ptr_diffs,
            ptr_cmps: self.pending_ptr_cmps,
            access_count: self.access_count,
        })
    }
}

/// Mirrors `plan::flat_i64_array::value_used_only_by_local_readonly_slice_ops` 1:1 so every
/// accepted immutable `&[u64; N] -> &[u64]` slice/iterator chain lowers directly to `Int32Array(2 * N)`.
fn collect_flat_readonly_slice_closure(
    cx: &PairArrayAnalyzeCx<'_>,
    root: ValueId,
    flat_info: FlatI64ArrayInfo,
) -> Option<FlatReadOnlySliceClosure> {
    let mut roles = BTreeMap::new();
    let mut slice_vals = BTreeSet::new();
    roles.insert(root, FlatReadOnlySliceRole::Slice);
    slice_vals.insert(root);
    FlatReadOnlySliceCollector {
        cx,
        flat_info,
        peeled_elem: cx.table.peeled(flat_info.elem_ty),
        cfg: None,
        roles,
        cell_roles: BTreeMap::new(),
        slice_vals,
        dead_field_refs: BTreeSet::new(),
        elem_ptrs: BTreeMap::new(),
        must_materialize: BTreeSet::new(),
        queue: vec![root],
        cell_queue: Vec::new(),
        pending_ptr_diffs: Vec::new(),
        pending_ptr_cmps: Vec::new(),
        pending_field_writes: Vec::new(),
        pending_store_through_writes: Vec::new(),
        pending_cell_stores: Vec::new(),
        pending_phis: Vec::new(),
        access_count: 0,
    }
    .run()
}

fn collect_flat_coerced_slice(
    cx: &PairArrayAnalyzeCx<'_>,
    flat_plan: &FlatI64ArrayPlan,
    out: &mut PairArrayAnalysis,
    src_v: ValueId,
    from: TypeId,
    to: TypeId,
    res: ValueId,
) {
    if out.whole_ptrs.contains_key(&res) || out.flat_meta_slices.contains_key(&res) {
        return;
    }
    let Some(flat_info) = flat_ref_ptr_info(Some(flat_plan), cx.table, from) else {
        return;
    };
    let is_elem_slice = value::pointee_of(cx.table, cx.table.peeled(to))
        .and_then(|pt| cx.table.get(cx.table.peeled(pt)))
        .is_some_and(|d| {
            matches!(
                d.kind,
                TypeKind::Slice(el) if cx.table.peeled(el) == flat_info.elem_ty
            )
        });
    if !is_elem_slice {
        return;
    }
    if flat_is_mut_ref_ty(cx.table, to) {
        if let Some(meta_vals) = collect_flat_meta_slice_closure(cx, res) {
            for mv in meta_vals {
                out.flat_meta_slices.insert(mv, flat_info.len);
            }
        }
        return;
    }
    let Some(closure) = collect_flat_readonly_slice_closure(cx, res, flat_info) else {
        return;
    };
    if closure.elem_ptrs.is_empty() {
        for mv in closure.slice_vals {
            out.flat_meta_slices.insert(mv, flat_info.len);
        }
        out.dead_wrappers.extend(closure.dead_field_refs);
        return;
    }
    if closure.access_count > 1
        && cx.plan.inline.contains(&src_v)
        && !flat_ref_def_is_pure(cx.func, cx.defs, src_v)
    {
        return;
    }
    let Some((resolved, dyn_inits)) =
        resolve_elem_ptrs_with_materialized(cx.plan, &closure.elem_ptrs, &closure.must_materialize)
    else {
        return;
    };
    if resolved.keys().any(|p| out.elem_ptrs.contains_key(p)) {
        return;
    }
    out.flat_refs.entry(src_v).or_insert(FlatRefInfo {
        len: flat_info.len,
        elem_ty: flat_info.elem_ty,
        backing: FlatRefBacking::Value(src_v),
    });
    for mv in closure.slice_vals {
        out.flat_meta_slices.insert(mv, flat_info.len);
    }
    out.dead_wrappers.extend(closure.dead_field_refs);
    for (diff_res, a, b, is_unsigned) in closure.ptr_diffs {
        if let (Some(&ia), Some(&ib)) = (resolved.get(&a), resolved.get(&b)) {
            out.flat_ptr_diffs.insert(diff_res, (ia, ib, is_unsigned));
        }
    }
    for (cmp_res, bin_op, l, r) in closure.ptr_cmps {
        if let (Some(&il), Some(&ir)) = (resolved.get(&l), resolved.get(&r)) {
            out.flat_ptr_cmps.insert(cmp_res, (bin_op, il, ir));
        }
    }
    let root_id = PairArrayRoot::FlatRef(src_v);
    for (p, index) in resolved {
        out.elem_ptrs.insert(
            p,
            PairArrayElemPtr {
                root: root_id,
                index,
            },
        );
    }
    for (p, init) in dyn_inits {
        out.dyn_ptr_inits.insert(p, init);
    }
}

fn find_flat_borrow_index_step(
    func: &Func,
    table: &TypeTable,
    flat_plan: &FlatI64ArrayPlan,
    root: Root,
    path: &[Proj],
) -> Option<(usize, FlatI64ArrayInfo)> {
    let mut cur_ty = func.root_ty(root)?;
    for (step_idx, step) in path.iter().enumerate() {
        let peeled = table.peeled(cur_ty);
        match *step {
            Proj::Deref => {
                let TypeKind::Reference { pointee, .. } = table.get(peeled)?.kind else {
                    return None;
                };
                cur_ty = pointee;
            }
            Proj::Field { ty, .. } => cur_ty = ty,
            Proj::Downcast { .. } => {}
            Proj::Subslice { .. } => return None,
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                if let Some(info) = flat_plan.info(table, cur_ty) {
                    return (step_idx + 1 == path.len()).then_some((step_idx, info));
                }
                let elem = match table.get(peeled)?.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => element,
                    _ => return None,
                };
                cur_ty = elem;
            }
        }
    }
    None
}

fn collect_flat_i64_refs(
    cx: &PairArrayAnalyzeCx<'_>,
    flat_plan: &FlatI64ArrayPlan,
    out: &mut PairArrayAnalysis,
) {
    for (bi, block) in cx.func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            match &op.kind {
                OpKind::BorrowView { root, path, .. } => {
                    let Some(ep) = op.result else { continue };
                    if out.elem_ptrs.contains_key(&ep) || out.whole_ptrs.contains_key(&ep) {
                        continue;
                    }
                    let Some((idx_step, flat_info)) =
                        find_flat_borrow_index_step(cx.func, cx.table, flat_plan, *root, path)
                    else {
                        continue;
                    };
                    let Some(step) = classify_array_elem_path(
                        cx.func,
                        cx.table,
                        cx.defs,
                        flat_info.elem_ty,
                        flat_info.len,
                        &path[idx_step..],
                    ) else {
                        continue;
                    };
                    let initial_origin = match step {
                        RawArrayStep::Const(k) => ElemPtrOrigin::Const(k),
                        RawArrayStep::Dynamic(idx_v) => ElemPtrOrigin::DynamicDirect(idx_v),
                    };
                    let Some((local_elem_ptrs, access_count)) =
                        collect_flat_elem_ptr_closure(cx, ep, initial_origin, flat_info.elem_ty)
                    else {
                        continue;
                    };
                    let (flat_key, backing) = match (*root, idx_step) {
                        (Root::Value(v), 0) => (v, FlatRefBacking::Value(v)),
                        (Root::Value(p), 1) if matches!(path.first(), Some(Proj::Deref)) => {
                            (p, FlatRefBacking::Value(p))
                        }
                        (Root::Cell(c), 0) => (ep, FlatRefBacking::Cell(c)),
                        (_, prefix_len) => (
                            ep,
                            FlatRefBacking::PlacePrefix {
                                view_val: ep,
                                prefix_len,
                            },
                        ),
                    };
                    match backing {
                        FlatRefBacking::Value(arr_v) => {
                            if access_count > 1
                                && cx.plan.inline.contains(&arr_v)
                                && !flat_ref_def_is_pure(cx.func, cx.defs, arr_v)
                            {
                                continue;
                            }
                        }
                        FlatRefBacking::PlacePrefix { .. } => {
                            if let Root::Value(root_v) = *root {
                                if access_count > 1
                                    && cx.plan.inline.contains(&root_v)
                                    && !flat_ref_def_is_pure(cx.func, cx.defs, root_v)
                                {
                                    continue;
                                }
                            }
                        }
                        FlatRefBacking::Cell(_) => {}
                    }
                    let Some((resolved, dyn_inits)) = resolve_elem_ptrs(cx.plan, &local_elem_ptrs)
                    else {
                        continue;
                    };
                    out.flat_refs.entry(flat_key).or_insert(FlatRefInfo {
                        len: flat_info.len,
                        elem_ty: flat_info.elem_ty,
                        backing,
                    });
                    let root_id = PairArrayRoot::FlatRef(flat_key);
                    for (p, index) in resolved {
                        out.elem_ptrs.insert(
                            p,
                            PairArrayElemPtr {
                                root: root_id,
                                index,
                            },
                        );
                    }
                    for (p, init) in dyn_inits {
                        out.dyn_ptr_inits.insert(p, init);
                    }
                }
                OpKind::StoreThrough { ptr, v } => {
                    if out.whole_ptrs.contains_key(ptr) || out.elem_ptrs.contains_key(ptr) {
                        continue;
                    }
                    let Some(flat_info) =
                        flat_ref_ptr_info(Some(flat_plan), cx.table, cx.func.values[*ptr].ty)
                    else {
                        continue;
                    };
                    out.flat_refs.entry(*ptr).or_insert(FlatRefInfo {
                        len: flat_info.len,
                        elem_ty: flat_info.elem_ty,
                        backing: FlatRefBacking::Value(*ptr),
                    });
                    out.flat_whole_ptrs.insert(*ptr, *ptr);

                    // Adopt single-use pure array initializers (`Repeat`/`Aggregate`/`Const`)
                    // feeding `*state = ...` directly so no intermediate `Int32Array` is allocated.
                    let src_v = *v;
                    if !out.pair_array_transfers.contains_key(&src_v)
                        && !out.flat_pack_transfers.contains_key(&src_v)
                        && !out.arrays.contains_key(&PairArrayRoot::Value(src_v))
                        && !out.whole_val_aliases.contains_key(&src_v)
                        && !out.flat_refs.contains_key(&src_v)
                        && !out.virtual_inits.contains(&src_v)
                        && !cx.uses.term_used[src_v.0 as usize]
                        && cx.uses.val_uses[src_v.0 as usize].len() == 1
                    {
                        if let Some((def_bi, def_oi)) = cx.defs.get(src_v).copied().flatten() {
                            if RBlockId(def_bi) == bi && (def_oi as usize) < oi {
                                if let Some(def_op) = block.op(def_oi as usize) {
                                    let eligible = match &def_op.kind {
                                        OpKind::Repeat { count, .. } => {
                                            *count as usize == flat_info.len
                                        }
                                        OpKind::Aggregate { fields, .. } => {
                                            fields.len() == flat_info.len
                                        }
                                        OpKind::Const(tree) => {
                                            is_const_pair_array_tree(tree, flat_info.len)
                                        }
                                        _ => false,
                                    };
                                    let order_safe = eligible
                                        && (cx.plan.inline.contains(&src_v)
                                            || ((def_oi as usize) + 1..oi).all(|mid| {
                                                block.op(mid).is_some_and(|mid_op| {
                                                    match mid_op.result {
                                                        None => matches!(
                                                            mid_op.kind,
                                                            OpKind::Drop {
                                                                glue: DropGlue::None,
                                                                ..
                                                            }
                                                        ),
                                                        Some(mid_res) => {
                                                            cx.plan.inline.contains(&mid_res)
                                                                || out.is_skipped_decl(mid_res)
                                                        }
                                                    }
                                                })
                                            }));
                                    if order_safe {
                                        out.virtual_inits.insert(src_v);
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::Deref(ptr) => {
                    let Some(res) = op.result else { continue };
                    if !out.arrays.contains_key(&PairArrayRoot::Value(res))
                        || out.whole_ptrs.contains_key(ptr)
                    {
                        continue;
                    }
                    let Some(flat_info) =
                        flat_ref_ptr_info(Some(flat_plan), cx.table, cx.func.values[*ptr].ty)
                    else {
                        continue;
                    };
                    out.flat_refs.entry(*ptr).or_insert(FlatRefInfo {
                        len: flat_info.len,
                        elem_ty: flat_info.elem_ty,
                        backing: FlatRefBacking::Value(*ptr),
                    });
                    out.flat_whole_ptrs.insert(*ptr, *ptr);
                }
                OpKind::Intrinsic { name, args, .. }
                    if args.len() == 1 && cx.interns.str(*name) == Some("read_via_copy") =>
                {
                    let Some(res) = op.result else { continue };
                    let ptr = args[0];
                    if !out.arrays.contains_key(&PairArrayRoot::Value(res))
                        || out.whole_ptrs.contains_key(&ptr)
                    {
                        continue;
                    }
                    let Some(flat_info) =
                        flat_ref_ptr_info(Some(flat_plan), cx.table, cx.func.values[ptr].ty)
                    else {
                        continue;
                    };
                    out.flat_refs.entry(ptr).or_insert(FlatRefInfo {
                        len: flat_info.len,
                        elem_ty: flat_info.elem_ty,
                        backing: FlatRefBacking::Value(ptr),
                    });
                    out.flat_whole_ptrs.insert(ptr, ptr);
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: src_v,
                    from,
                    to,
                } => {
                    if let Some(res) = op.result {
                        collect_flat_coerced_slice(cx, flat_plan, out, *src_v, *from, *to, res);
                    }
                }
                _ => {}
            }
        }
    }
}

/// Emits `(lo_arr[idx] = lo; hi_arr[idx] = hi;)` while snapshotting `hi` first if it reads
/// `lo_arr` (avoiding clobbering `lo_arr` before reading it on self-updates like `w[i] = w[j]`).
fn emit_assign_typed_array_pair_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    lo_arr: &str,
    hi_arr: &str,
    idx: Expr,
    pair: I64PairExpr,
) {
    let idx = materialize(cx, stmts, idx);
    let lo = pair.lo.into_expr();
    let hi_raw = pair.hi.into_expr();
    let hi = if ast_util::expr_mentions_ident(&hi_raw, lo_arr) {
        let (bind, tmp) = cx.temp(hi_raw);
        stmts.push(bind);
        tmp
    } else {
        hi_raw
    };
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::index(jsast::id(lo_arr), idx.clone()),
        lo,
    ));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::index(jsast::id(hi_arr), idx),
        hi,
    ));
}

/// Emits `(lo_arr[idx] = lo; hi_arr[idx] = hi;)` while snapshotting `hi` first if it reads
/// `lo_arr` (avoiding clobbering `lo_arr` before reading it on self-updates like `w[i] = w[j]`).
pub(in super::super) fn emit_assign_typed_array_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    lo_arr: &str,
    hi_arr: &str,
    idx: Expr,
    pair: (Expr, Expr),
) {
    emit_assign_typed_array_pair_typed(
        cx,
        stmts,
        lo_arr,
        hi_arr,
        idx,
        I64PairExpr::from_pair(pair),
    );
}

/// Emits parallel scalar-slot assignments `[(dst_name, src_expr), ...]` safely without clobbering
/// any slot read by a later assignment (e.g. `*state = [a1, a, b, c, e1, e, f, g]`).
pub(in super::super) fn emit_parallel_scalar_assigns(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    mut assigns: Vec<(String, Expr)>,
) {
    assigns.retain(|(dst, src)| !matches!(src, Expr::Ident(id) if id == dst));
    let mut pre: Vec<Stmt> = Vec::new();
    for j in 1..assigns.len() {
        if assigns[..j]
            .iter()
            .any(|(d, _)| ast_util::expr_mentions_ident(&assigns[j].1, d))
        {
            let tmp_name = cx.alloc_temp();
            let expr = std::mem::replace(&mut assigns[j].1, jsast::id(tmp_name.clone()));
            pre.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(tmp_name),
                expr,
            ));
        }
    }
    stmts.extend(pre);
    for (dst, src) in assigns {
        stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(dst), src));
    }
}

/// Unpacks a canonical `BigInt[]` expression into accessed `(arr$k$lo, arr$k$hi)` scalar slots.
pub(in super::super) fn emit_unpack_bigint_array_to_slots(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    len: usize,
    slots: &BTreeMap<usize, (String, String)>,
) {
    if slots.is_empty() {
        discard_effect(stmts, src);
        return;
    }
    if let Expr::Array(mut elems) = src {
        if elems.len() == len && !elems.iter().any(jsast::ArgOrElem::is_spread) {
            let elem_tmp = cx.alloc_temp();
            let elem_id = BigIntExpr::from_bigint(jsast::id(elem_tmp.clone()));
            for (k, elem) in elems.drain(..).enumerate() {
                let elem = elem.into_expr();
                let Some((lo_name, hi_name)) = slots.get(&k) else {
                    discard_effect(stmts, elem);
                    continue;
                };
                let elem = BigIntExpr::from_bigint(elem);
                let pair = if elem.is_trivial() {
                    elem.unpack_to_pair()
                } else {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(elem_tmp.clone()),
                        elem.into_expr(),
                    ));
                    elem_id.clone().unpack_to_pair()
                };
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(lo_name),
                    pair.lo.into_expr(),
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(hi_name),
                    pair.hi.into_expr(),
                ));
            }
            return;
        }
        // Fallback if length did not match `len`.
        let src = materialize(cx, stmts, Expr::Array(elems));
        emit_unpack_materialized_to_slots(cx, stmts, src, slots);
        return;
    }
    let src = materialize(cx, stmts, src);
    emit_unpack_materialized_to_slots(cx, stmts, src, slots);
}

fn emit_unpack_materialized_to_slots(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    slots: &BTreeMap<usize, (String, String)>,
) {
    let elem_name = cx.alloc_temp();
    let elem_tmp = BigIntExpr::from_bigint(jsast::id(elem_name.clone()));
    for (&k, (lo_name, hi_name)) in slots {
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(elem_name.clone()),
            jsast::index(src.clone(), jsast::num(k as f64)),
        ));
        let pair = elem_tmp.clone().unpack_to_pair();
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(lo_name),
            pair.lo.into_expr(),
        ));
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(hi_name),
            pair.hi.into_expr(),
        ));
    }
}

/// Unpacks a canonical `BigInt[]` expression into paired `Int32Array(len)` locals via a compact
/// `while` loop.
pub(in super::super) fn emit_unpack_bigint_array_to_typed_arrays(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    len: usize,
    lo_arr: &str,
    hi_arr: &str,
) {
    let src = materialize(cx, stmts, src);
    let alloc = || jsast::new(jsast::id("Int32Array"), vec![jsast::num(len as f64)]);
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(lo_arr),
        alloc(),
    ));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(hi_arr),
        alloc(),
    ));
    let idx_name = cx.alloc_temp();
    let idx = jsast::id(idx_name.clone());
    let elem_name = cx.alloc_temp();
    let elem = BigIntExpr::from_bigint(jsast::id(elem_name.clone()));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(idx_name.clone()),
        jsast::num(0.0),
    ));
    let pair = elem.unpack_to_pair();
    let body = vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident(elem_name),
            jsast::index(src, idx.clone()),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id(lo_arr), idx.clone()),
            pair.lo.into_expr(),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id(hi_arr), idx.clone()),
            pair.hi.into_expr(),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident(idx_name),
            jsast::i32_wrap(jsast::binary(JsBinOp::Add, idx.clone(), jsast::num(1.0))),
        ),
    ];
    stmts.push(jsast::while_(
        jsast::binary(JsBinOp::Lt, idx, jsast::num(len as f64)),
        body,
    ));
}

/// Unpacks a canonical `BigInt[]` expression into a fresh interleaved `Int32Array(2 * len)` local
/// via a compact `while` loop.
pub(in super::super) fn emit_unpack_bigint_array_to_interleaved(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    len: usize,
    arr: &str,
) {
    let src = materialize(cx, stmts, src);
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(arr),
        jsast::new(jsast::id("Int32Array"), vec![jsast::num((len * 2) as f64)]),
    ));
    let idx_name = cx.alloc_temp();
    let off_name = cx.alloc_temp();
    let idx = jsast::id(idx_name.clone());
    let off = jsast::id(off_name.clone());
    let elem_name = cx.alloc_temp();
    let elem = BigIntExpr::from_bigint(jsast::id(elem_name.clone()));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(idx_name.clone()),
        jsast::num(0.0),
    ));
    let pair = elem.unpack_to_pair();
    let body = vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident(elem_name),
            jsast::index(src, idx.clone()),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident(off_name),
            jsast::binary(JsBinOp::Shl, idx.clone(), jsast::num(1.0)),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id(arr), off.clone()),
            pair.lo.into_expr(),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::index(
                jsast::id(arr),
                jsast::binary(JsBinOp::BitOr, off, jsast::num(1.0)),
            ),
            pair.hi.into_expr(),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident(idx_name),
            jsast::i32_wrap(jsast::binary(JsBinOp::Add, idx.clone(), jsast::num(1.0))),
        ),
    ];
    stmts.push(jsast::while_(
        jsast::binary(JsBinOp::Lt, idx, jsast::num(len as f64)),
        body,
    ));
}

fn expr_may_read_heap_or_ident(expr: &Expr, target_ident: Option<&str>) -> bool {
    struct Visitor<'a> {
        target_ident: Option<&'a str>,
    }
    impl jsast::TryVisit for Visitor<'_> {
        type Break = ();
        fn visit_expr(&mut self, e: &Expr) -> std::ops::ControlFlow<()> {
            match e {
                Expr::Index(..) | Expr::Member(..) | Expr::Call(..) | Expr::New(..) => {
                    return std::ops::ControlFlow::Break(());
                }
                Expr::Ident(name) if self.target_ident == Some(name.as_str()) => {
                    return std::ops::ControlFlow::Break(());
                }
                _ => {}
            }
            jsast::try_walk_expr(self, e)
        }
    }
    jsast::TryVisit::visit_expr(&mut Visitor { target_ident }, expr).is_break()
}

/// Emits an interleaved `Int32Array(2 * N)` element store (`arr[2*k] = lo; arr[2*k+1] = hi;` for
/// constant `k`, or `let o = idx << 1; arr[o] = lo; arr[o | 1] = hi;` for dynamic `idx`),
/// snapshotting `hi` first whenever it could read `arr` (self-read safety).
pub(in super::super) fn emit_assign_interleaved_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    arr: Expr,
    const_idx: Option<usize>,
    dyn_idx: Option<Expr>,
    pair: (Expr, Expr),
) {
    let arr = materialize(cx, stmts, arr);
    let arr_ident = match &arr {
        Expr::Ident(id) => Some(id.as_str()),
        _ => None,
    };
    let (lo, hi_raw) = pair;
    let (lo_idx, hi_idx) = match const_idx {
        Some(k) => (jsast::num((2 * k) as f64), jsast::num((2 * k + 1) as f64)),
        None => {
            let idx = dyn_idx.expect("interleaved dynamic store requires index expression");
            let off_expr = jsast::binary(JsBinOp::Shl, idx, jsast::num(1.0));
            let (bind_off, off) = cx.temp(off_expr);
            stmts.push(bind_off);
            let hi_off = jsast::binary(JsBinOp::BitOr, off.clone(), jsast::num(1.0));
            (off, hi_off)
        }
    };
    let hi = if expr_may_read_heap_or_ident(&hi_raw, arr_ident) {
        let (bind, tmp) = cx.temp(hi_raw);
        stmts.push(bind);
        tmp
    } else {
        hi_raw
    };
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::index(arr.clone(), lo_idx),
        lo,
    ));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::index(arr, hi_idx),
        hi,
    ));
}

/// Unpacks an interleaved `Int32Array(2 * N)` directly into accessed `(d$k$lo, d$k$hi)` scalar
/// slots (`d$k$lo = src[2*k] | 0; d$k$hi = src[2*k + 1] | 0;`), with zero BigInt and zero `.slice()`.
pub(in super::super) fn emit_unpack_interleaved_to_slots(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    slots: &BTreeMap<usize, (String, String)>,
) {
    if slots.is_empty() {
        discard_effect(stmts, src);
        return;
    }
    let src = materialize(cx, stmts, src);
    let mut assigns = Vec::with_capacity(slots.len() * 2);
    for (&k, (lo_name, hi_name)) in slots {
        assigns.push((
            lo_name.clone(),
            jsast::i32_wrap(jsast::index(src.clone(), jsast::num((2 * k) as f64))),
        ));
        assigns.push((
            hi_name.clone(),
            jsast::i32_wrap(jsast::index(src.clone(), jsast::num((2 * k + 1) as f64))),
        ));
    }
    emit_parallel_scalar_assigns(cx, stmts, assigns);
}

/// Unpacks an interleaved `Int32Array(2 * N)` into paired `Int32Array(N)` locals `(lo_arr, hi_arr)`.
pub(in super::super) fn emit_unpack_interleaved_to_typed_arrays(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    len: usize,
    lo_arr: &str,
    hi_arr: &str,
) {
    let src = materialize(cx, stmts, src);
    let alloc = || jsast::new(jsast::id("Int32Array"), vec![jsast::num(len as f64)]);
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(lo_arr),
        alloc(),
    ));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(hi_arr),
        alloc(),
    ));
    if len <= 4 {
        for k in 0..len {
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id(lo_arr), jsast::num(k as f64)),
                jsast::index(src.clone(), jsast::num((2 * k) as f64)),
            ));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id(hi_arr), jsast::num(k as f64)),
                jsast::index(src.clone(), jsast::num((2 * k + 1) as f64)),
            ));
        }
        return;
    }
    let idx_name = cx.alloc_temp();
    let off_name = cx.alloc_temp();
    let idx = jsast::id(idx_name.clone());
    let off = jsast::id(off_name.clone());
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(idx_name.clone()),
        jsast::num(0.0),
    ));
    let body = vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident(off_name),
            jsast::binary(JsBinOp::Shl, idx.clone(), jsast::num(1.0)),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id(lo_arr), idx.clone()),
            jsast::index(src.clone(), off.clone()),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id(hi_arr), idx.clone()),
            jsast::index(src, jsast::binary(JsBinOp::BitOr, off, jsast::num(1.0))),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident(idx_name),
            jsast::i32_wrap(jsast::binary(JsBinOp::Add, idx.clone(), jsast::num(1.0))),
        ),
    ];
    stmts.push(jsast::while_(
        jsast::binary(JsBinOp::Lt, idx, jsast::num(len as f64)),
        body,
    ));
}

/// Writes `[(lo0, hi0), ...]` in-place into an existing interleaved `Int32Array(2 * N)`,
/// snapshotting any later lane expression that could read from `dst` before any mutation occurs.
pub(in super::super) fn emit_pack_elems_to_interleaved(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    dst: Expr,
    mut elem_pairs: Vec<(Expr, Expr)>,
) {
    let dst = materialize(cx, stmts, dst);
    let dst_ident = match &dst {
        Expr::Ident(id) => Some(id.as_str()),
        _ => None,
    };
    let mut pre = Vec::new();
    for (k, (lo, hi)) in elem_pairs.iter_mut().enumerate() {
        if k > 0 && expr_may_read_heap_or_ident(lo, dst_ident) {
            let tmp_name = cx.alloc_temp();
            let expr = std::mem::replace(lo, jsast::id(tmp_name.clone()));
            pre.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(tmp_name),
                expr,
            ));
        }
        if expr_may_read_heap_or_ident(hi, dst_ident) {
            let tmp_name = cx.alloc_temp();
            let expr = std::mem::replace(hi, jsast::id(tmp_name.clone()));
            pre.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(tmp_name),
                expr,
            ));
        }
    }
    stmts.extend(pre);
    for (k, (lo, hi)) in elem_pairs.into_iter().enumerate() {
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::index(dst.clone(), jsast::num((2 * k) as f64)),
            lo,
        ));
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::index(dst.clone(), jsast::num((2 * k + 1) as f64)),
            hi,
        ));
    }
}

/// Writes paired `Int32Array(N)` locals `(s_lo, s_hi)` in-place into an interleaved
/// `Int32Array(2 * N)`.
pub(in super::super) fn emit_pack_typed_arrays_to_interleaved(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    dst: Expr,
    len: usize,
    s_lo: &str,
    s_hi: &str,
) {
    let dst = materialize(cx, stmts, dst);
    if len <= 8 {
        for k in 0..len {
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(dst.clone(), jsast::num((2 * k) as f64)),
                jsast::index(jsast::id(s_lo), jsast::num(k as f64)),
            ));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(dst.clone(), jsast::num((2 * k + 1) as f64)),
                jsast::index(jsast::id(s_hi), jsast::num(k as f64)),
            ));
        }
        return;
    }
    let idx_name = cx.alloc_temp();
    let off_name = cx.alloc_temp();
    let idx = jsast::id(idx_name.clone());
    let off = jsast::id(off_name.clone());
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(idx_name.clone()),
        jsast::num(0.0),
    ));
    let body = vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident(off_name),
            jsast::binary(JsBinOp::Shl, idx.clone(), jsast::num(1.0)),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::index(dst.clone(), off.clone()),
            jsast::index(jsast::id(s_lo), idx.clone()),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::index(dst, jsast::binary(JsBinOp::BitOr, off, jsast::num(1.0))),
            jsast::index(jsast::id(s_hi), idx.clone()),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident(idx_name),
            jsast::i32_wrap(jsast::binary(JsBinOp::Add, idx.clone(), jsast::num(1.0))),
        ),
    ];
    stmts.push(jsast::while_(
        jsast::binary(JsBinOp::Lt, idx, jsast::num(len as f64)),
        body,
    ));
}

/// Fills an existing interleaved `Int32Array(2 * N)` in-place with repeated `(lo, hi)` lanes.
pub(in super::super) fn emit_pack_repeat_to_interleaved(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    dst: Expr,
    len: usize,
    mut lo: Expr,
    mut hi: Expr,
) {
    let dst = materialize(cx, stmts, dst);
    let dst_ident = match &dst {
        Expr::Ident(id) => Some(id.as_str()),
        _ => None,
    };
    if let (Some(cl), Some(ch)) = (const_i32(&lo), const_i32(&hi)) {
        if cl == ch && jsast::is_droppable(&lo) && jsast::is_droppable(&hi) {
            stmts.push(jsast::expr_stmt(jsast::method_call(
                dst,
                "fill",
                vec![jsast::num(f64::from(cl))],
            )));
            return;
        }
    }
    if expr_may_read_heap_or_ident(&lo, dst_ident) || (len > 1 && !ast_util::is_pure_atom(&lo)) {
        let (bind, tmp) = cx.temp(lo);
        stmts.push(bind);
        lo = tmp;
    }
    if expr_may_read_heap_or_ident(&hi, dst_ident) || (len > 1 && !ast_util::is_pure_atom(&hi)) {
        let (bind, tmp) = cx.temp(hi);
        stmts.push(bind);
        hi = tmp;
    }
    if len <= 8 {
        for k in 0..len {
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(dst.clone(), jsast::num((2 * k) as f64)),
                lo.clone(),
            ));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(dst.clone(), jsast::num((2 * k + 1) as f64)),
                hi.clone(),
            ));
        }
        return;
    }
    let idx_name = cx.alloc_temp();
    let idx = jsast::id(idx_name.clone());
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(idx_name.clone()),
        jsast::num(0.0),
    ));
    let body = vec![
        jsast::assign_stmt(jsast::AssignTarget::index(dst.clone(), idx.clone()), lo),
        jsast::assign_stmt(
            jsast::AssignTarget::index(
                dst,
                jsast::binary(JsBinOp::BitOr, idx.clone(), jsast::num(1.0)),
            ),
            hi,
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident(idx_name),
            jsast::i32_wrap(jsast::binary(JsBinOp::Add, idx.clone(), jsast::num(2.0))),
        ),
    ];
    stmts.push(jsast::while_(
        jsast::binary(JsBinOp::Lt, idx, jsast::num((len * 2) as f64)),
        body,
    ));
}
