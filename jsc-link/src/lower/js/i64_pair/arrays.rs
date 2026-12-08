//! Fixed-size non-escaping `[u64; N]` / `[i64; N]` array scalarization analysis and
//! scalar-slot / paired-`Int32Array` lowering helpers.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use mires_jir_ssa::repr::{Carrier, CellId, Func, Op, OpKind, Proj, RBlockId, Root, ValueId};
use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};
use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::jir::semantic::{CastKind, ConstTree, DropGlue};
use rcgjs_object::jir::types::{FieldKey, TypeId, TypeKind, TypeTable};

use crate::lower::plan::Plan;

use super::super::{ast_util, value, JsCx};
use super::analyze::FuncUseIndex;
use super::carriers::{discard_effect, materialize, BigIntExpr, I64PairExpr};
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

/// Backing storage root of a scalarized non-escaping `[u64; N]` / `[i64; N]` array.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(in super::super) enum PairArrayRoot {
    /// An unboxed storage cell of type `[u64; N]` / `[i64; N]`.
    Cell(CellId),
    /// A non-parameter SSA value of type `[u64; N]` / `[i64; N]`.
    Value(ValueId),
}

/// Physical JavaScript storage chosen for a scalarized `[u64; N]` / `[i64; N]` array.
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
}

/// Lowering metadata for one scalarized non-escaping `[u64; N]` / `[i64; N]` array.
#[derive(Clone, Debug)]
pub(in super::super) struct PairArrayInfo {
    pub len: usize,
    pub elem_ty: TypeId,
    pub storage: PairArrayStorage,
    /// For `PairArrayRoot::Cell`, whether every `CellAlloc` is immediately followed in the same
    /// block by a `CellStore` before any other op on the cell (so `CellAlloc` can omit redundant
    /// `Int32Array` allocation).
    pub skip_alloc_init: bool,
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

/// How a non-inline dynamic element pointer initializes its captured index local at its def site.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum DynElemPtrInit {
    FromIndexValue(ValueId),
    FromCapturedPtr(ValueId),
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
    /// Initialization sources for non-inline dynamic element pointers (`CapturedDynamic`).
    pub dyn_ptr_inits: BTreeMap<ValueId, DynElemPtrInit>,
    /// Single-use whole-array initializers (`Repeat`/`Aggregate`/`Const`/inline `Copy`) consumed
    /// directly by a `CellStore`/`StoreThrough` into a scalarized root without allocating a JS array.
    pub virtual_inits: BTreeSet<ValueId>,
}

impl PairArrayAnalysis {
    pub(in super::super) fn get(&self, root: PairArrayRoot) -> Option<&PairArrayInfo> {
        self.arrays.get(&root)
    }

    pub(in super::super) fn is_skipped_decl(&self, v: ValueId) -> bool {
        self.arrays.contains_key(&PairArrayRoot::Value(v))
            || self.whole_val_aliases.contains_key(&v)
            || self.whole_ptrs.contains_key(&v)
            || self.virtual_inits.contains(&v)
            || self.elem_ptrs.get(&v).is_some_and(
                |ep| !matches!(ep.index, PairArrayElemIndex::CapturedDynamic(c) if c == v),
            )
    }
}

/// Returns `Some((signed, len, elem_ty))` if `ty` is a fixed-size `[u64; N]` / `[i64; N]` array
/// with `1 <= N <= MAX_PAIR_ARRAY_LEN` whose elements are non-union 64-bit integers.
fn pair_array_ty_info(table: &TypeTable, ty: TypeId) -> Option<(bool, usize, TypeId)> {
    let TypeKind::Array { element, length } = &table.get(ty)?.kind else {
        return None;
    };
    if *length == 0 || *length > MAX_PAIR_ARRAY_LEN as u64 {
        return None;
    }
    if table.crosses_transparent_union(*element) {
        return None;
    }
    let signed = i64_signedness(table, *element)?;
    Some((signed, *length as usize, *element))
}

/// Resolves a compile-time `usize` / integer constant index from a `ValueId`.
fn const_usize_index(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    mut v: ValueId,
    len: usize,
) -> Option<usize> {
    for _ in 0..8 {
        let (bi, oi) = defs.get(v).copied().flatten()?;
        let op = func.blocks.get(RBlockId(bi))?.op(oi as usize)?;
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                let idx = usize::try_from(*bits).ok()?;
                return (idx < len).then_some(idx);
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return None,
        }
    }
    None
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
}

struct PairArrayCandidate {
    len: usize,
    skip_alloc_init: bool,
    whole_vals: BTreeSet<ValueId>,
    whole_ptrs: BTreeSet<ValueId>,
    elem_ptrs: BTreeMap<ValueId, ElemPtrOrigin>,
    const_slots: BTreeSet<usize>,
    has_dynamic_index: bool,
    store_sources: Vec<(RBlockId, usize, ValueId)>,
}

struct PairArrayAnalyzeCx<'a> {
    func: &'a Func,
    plan: &'a Plan,
    table: &'a TypeTable,
    defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    uses: &'a FuncUseIndex,
}

struct PairArrayWorklist {
    len: usize,
    elem_ty: TypeId,
    whole_vals: BTreeSet<ValueId>,
    whole_ptrs: BTreeSet<ValueId>,
    elem_ptrs: BTreeMap<ValueId, ElemPtrOrigin>,
    const_slots: BTreeSet<usize>,
    has_dynamic_index: bool,
    has_elem_access: bool,
    skip_alloc_init: bool,
    store_sources: Vec<(RBlockId, usize, ValueId)>,
    q_vals: Vec<ValueId>,
    q_whole_ptrs: Vec<ValueId>,
    q_elem_ptrs: Vec<ValueId>,
}

impl PairArrayWorklist {
    fn new(len: usize, elem_ty: TypeId) -> Self {
        Self {
            len,
            elem_ty,
            whole_vals: BTreeSet::new(),
            whole_ptrs: BTreeSet::new(),
            elem_ptrs: BTreeMap::new(),
            const_slots: BTreeSet::new(),
            has_dynamic_index: false,
            has_elem_access: false,
            skip_alloc_init: false,
            store_sources: Vec::new(),
            q_vals: Vec::new(),
            q_whole_ptrs: Vec::new(),
            q_elem_ptrs: Vec::new(),
        }
    }

    fn record_borrow(
        &mut self,
        cx: &PairArrayAnalyzeCx<'_>,
        res: ValueId,
        path: &[Proj],
    ) -> Option<()> {
        if cx.plan.physical_slots.contains(&res) || cx.plan.physical_slices.contains(&res) {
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
        self.elem_ptrs.insert(res, origin);
        self.q_elem_ptrs.push(res);
        Some(())
    }

    fn seed(&mut self, cx: &PairArrayAnalyzeCx<'_>, root: PairArrayRoot) -> Option<()> {
        match root {
            PairArrayRoot::Value(v) => {
                self.whole_vals.insert(v);
                self.q_vals.push(v);
            }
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
                        if cx.plan.physical_slots.contains(&res)
                            || cx.plan.physical_slices.contains(&res)
                        {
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
                    OpKind::StoreThrough { ptr, v } if *ptr == p && *v != p => {
                        let pointee =
                            value::pointee_of(cx.table, cx.table.peeled(cx.func.values[p].ty))?;
                        let (_, p_len, _) = pair_array_ty_info(cx.table, cx.table.peeled(pointee))?;
                        if p_len != self.len {
                            return None;
                        }
                        self.store_sources.push((bi, oi, *v));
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
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                        v: src,
                        to,
                        ..
                    } if *src == p => {
                        let to_pointee = cx
                            .table
                            .peeled(value::pointee_of(cx.table, cx.table.peeled(*to))?);
                        let preserves_whole = match pair_array_ty_info(cx.table, to_pointee) {
                            Some((_, to_len, _)) => to_len == self.len,
                            None => matches!(
                                cx.table.get(to_pointee).map(|d| &d.kind),
                                Some(TypeKind::Slice(elem))
                                    if !cx.table.crosses_transparent_union(*elem)
                                        && is_i64(cx.table, *elem)
                            ),
                        };
                        if !preserves_whole {
                            return None;
                        }
                        let res = op.result?;
                        if cx.plan.physical_slots.contains(&res)
                            || cx.plan.physical_slices.contains(&res)
                        {
                            return None;
                        }
                        if self.whole_ptrs.insert(res) {
                            self.q_whole_ptrs.push(res);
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
            };
            for &(bi, oi) in &cx.uses.val_uses[ep.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == ep => {
                        let res = op.result?;
                        if cx.plan.physical_slots.contains(&res)
                            || cx.plan.physical_slices.contains(&res)
                        {
                            return None;
                        }
                        self.elem_ptrs.insert(res, next_origin);
                        self.q_elem_ptrs.push(res);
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
                        if cx.plan.physical_slots.contains(&res)
                            || cx.plan.physical_slices.contains(&res)
                        {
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
                        if cx.table.crosses_transparent_union(to_pointee)
                            || !is_i64(cx.table, to_pointee)
                        {
                            return None;
                        }
                        let res = op.result?;
                        if cx.plan.physical_slots.contains(&res)
                            || cx.plan.physical_slices.contains(&res)
                        {
                            return None;
                        }
                        if self.elem_ptrs.insert(res, next_origin).is_none() {
                            self.q_elem_ptrs.push(res);
                        }
                    }
                    OpKind::Deref(ptr) if *ptr == ep => {
                        if !is_i64(cx.table, cx.func.values[op.result?].ty) {
                            return None;
                        }
                        self.has_elem_access = true;
                    }
                    OpKind::StoreThrough { ptr, v } if *ptr == ep && *v != ep => {
                        if !is_i64(cx.table, cx.func.values[*v].ty) {
                            return None;
                        }
                        self.has_elem_access = true;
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
}

fn analyze_one_pair_array(
    cx: &PairArrayAnalyzeCx<'_>,
    root: PairArrayRoot,
    len: usize,
    elem_ty: TypeId,
) -> Option<PairArrayCandidate> {
    let mut wl = PairArrayWorklist::new(len, elem_ty);
    wl.seed(cx, root)?;
    while !wl.q_vals.is_empty() || !wl.q_whole_ptrs.is_empty() || !wl.q_elem_ptrs.is_empty() {
        wl.drain_vals(cx)?;
        wl.drain_whole_ptrs(cx)?;
        wl.drain_elem_ptrs(cx)?;
    }
    if !wl.has_elem_access {
        return None;
    }
    if wl.store_sources.iter().any(|(_, _, v)| {
        wl.whole_vals.contains(v) || wl.whole_ptrs.contains(v) || wl.elem_ptrs.contains_key(v)
    }) {
        return None;
    }
    Some(PairArrayCandidate {
        len,
        skip_alloc_init: wl.skip_alloc_init,
        whole_vals: wl.whole_vals,
        whole_ptrs: wl.whole_ptrs,
        elem_ptrs: wl.elem_ptrs,
        const_slots: wl.const_slots,
        has_dynamic_index: wl.has_dynamic_index,
        store_sources: wl.store_sources,
    })
}

fn alloc_unique_pair_base(
    preferred: &str,
    reserved: &mut HashSet<String>,
    slots: Option<&BTreeSet<usize>>,
) -> String {
    let collides = |base: &str, reserved: &HashSet<String>| match slots {
        Some(ks) => ks.iter().any(|k| {
            reserved.contains(&format!("{base}${k}$lo"))
                || reserved.contains(&format!("{base}${k}$hi"))
        }),
        None => {
            reserved.contains(&format!("{base}$lo")) || reserved.contains(&format!("{base}$hi"))
        }
    };
    let mut base = preferred.to_owned();
    let mut suffix = 0u32;
    while collides(&base, reserved) {
        suffix += 1;
        base = format!("{preferred}$pa{suffix}");
    }
    match slots {
        Some(ks) => {
            for k in ks {
                reserved.insert(format!("{base}${k}$lo"));
                reserved.insert(format!("{base}${k}$hi"));
            }
        }
        None => {
            reserved.insert(format!("{base}$lo"));
            reserved.insert(format!("{base}$hi"));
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
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    uses: &FuncUseIndex,
) -> PairArrayAnalysis {
    let mut out = PairArrayAnalysis::default();
    let mut reserved: HashSet<String> = plan.globals.iter().cloned().collect();
    reserved.extend(plan.names.values().cloned());
    reserved.extend(plan.cell_names.values().cloned());
    reserved.extend(plan.copy_temps.iter().cloned());
    if let Some(invoke) = &plan.invoke {
        reserved.extend(invoke.all_names().map(str::to_owned));
    }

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
                if defs.get(*src).copied().flatten().is_some()
                    && pair_array_ty_info(table, func.values[*src].ty).is_some()
                {
                    continue;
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
        defs,
        uses,
    };
    for (root, len, elem_ty) in candidate_roots {
        if let PairArrayRoot::Value(v) = root {
            if out.whole_val_aliases.contains_key(&v) || out.virtual_inits.contains(&v) {
                continue;
            }
        }
        let Some(cand) = analyze_one_pair_array(&acx, root, len, elem_ty) else {
            continue;
        };
        let preferred = match root {
            PairArrayRoot::Cell(c) => plan
                .cell_names
                .get(&c)
                .cloned()
                .unwrap_or_else(|| format!("$pc{}", c.0)),
            PairArrayRoot::Value(v) => plan
                .names
                .get(&v)
                .cloned()
                .unwrap_or_else(|| format!("$pa{}", v.0)),
        };
        let storage = if !cand.has_dynamic_index && len <= MAX_SCALAR_ARRAY_LEN {
            let base = alloc_unique_pair_base(&preferred, &mut reserved, Some(&cand.const_slots));
            let slots = cand
                .const_slots
                .iter()
                .map(|&k| (k, (format!("{base}${k}$lo"), format!("{base}${k}$hi"))))
                .collect();
            PairArrayStorage::ScalarSlots { slots }
        } else {
            let base = alloc_unique_pair_base(&preferred, &mut reserved, None);
            PairArrayStorage::TypedArrays {
                lo_arr: format!("{base}$lo"),
                hi_arr: format!("{base}$hi"),
            }
        };

        // Resolve element pointer index modes (fixpoint over alias DAG).
        let mut resolved: BTreeMap<ValueId, PairArrayElemIndex> = BTreeMap::new();
        for (&ep, &origin) in &cand.elem_ptrs {
            match origin {
                ElemPtrOrigin::Const(k) => {
                    resolved.insert(ep, PairArrayElemIndex::Const(k));
                }
                ElemPtrOrigin::DynamicDirect(idx_v) => {
                    if plan.inline.contains(&ep) {
                        resolved.insert(ep, PairArrayElemIndex::InlineDynamic(idx_v));
                    } else {
                        resolved.insert(ep, PairArrayElemIndex::CapturedDynamic(ep));
                        out.dyn_ptr_inits
                            .insert(ep, DynElemPtrInit::FromIndexValue(idx_v));
                    }
                }
                ElemPtrOrigin::DynamicAlias(_) => {}
            }
        }
        let mut progress = true;
        while progress && resolved.len() < cand.elem_ptrs.len() {
            progress = false;
            for (&ep, &origin) in &cand.elem_ptrs {
                if resolved.contains_key(&ep) {
                    continue;
                }
                if let ElemPtrOrigin::DynamicAlias(parent) = origin {
                    let Some(&parent_idx) = resolved.get(&parent) else {
                        continue;
                    };
                    if plan.inline.contains(&ep) {
                        resolved.insert(ep, parent_idx);
                    } else {
                        resolved.insert(ep, PairArrayElemIndex::CapturedDynamic(ep));
                        match parent_idx {
                            PairArrayElemIndex::InlineDynamic(idx_v) => {
                                out.dyn_ptr_inits
                                    .insert(ep, DynElemPtrInit::FromIndexValue(idx_v));
                            }
                            PairArrayElemIndex::CapturedDynamic(cap_v) => {
                                out.dyn_ptr_inits
                                    .insert(ep, DynElemPtrInit::FromCapturedPtr(cap_v));
                            }
                            PairArrayElemIndex::Const(_) => {}
                        }
                    }
                    progress = true;
                }
            }
        }
        if resolved.len() != cand.elem_ptrs.len() {
            continue;
        }

        // Adopt single-use pure array initializers consumed only by a whole-array store to `root`.
        for (store_bi, store_oi, src_v) in cand.store_sources {
            if uses.term_used[src_v.0 as usize] || uses.val_uses[src_v.0 as usize].len() != 1 {
                continue;
            }
            let Some((def_bi, def_oi)) = defs.get(src_v).copied().flatten() else {
                continue;
            };
            if RBlockId(def_bi) != store_bi || (def_oi as usize) >= store_oi {
                continue;
            }
            let Some(def_op) = func.blocks[store_bi].op(def_oi as usize) else {
                continue;
            };
            let eligible_init = match &def_op.kind {
                OpKind::Repeat { count, .. } => *count as usize == len,
                OpKind::Aggregate { fields, .. } => fields.len() == len,
                OpKind::Const(tree) => is_const_pair_array_tree(tree, len),
                OpKind::Copy(_) => plan.inline.contains(&src_v),
                _ => false,
            };
            if !eligible_init {
                continue;
            }
            let order_safe = plan.inline.contains(&src_v)
                || ((def_oi as usize) + 1..store_oi).all(|mid| {
                    func.blocks[store_bi]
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
                                plan.inline.contains(&mid_res)
                                    || cand.whole_ptrs.contains(&mid_res)
                                    || cand.whole_vals.contains(&mid_res)
                                    || matches!(
                                        resolved.get(&mid_res),
                                        Some(PairArrayElemIndex::Const(_))
                                    )
                            }
                        })
                });
            if order_safe {
                out.virtual_inits.insert(src_v);
            }
        }

        for w in cand.whole_vals {
            if root != PairArrayRoot::Value(w) {
                out.whole_val_aliases.insert(w, root);
            }
        }
        for p in cand.whole_ptrs {
            out.whole_ptrs.insert(p, root);
        }
        for (ep, index) in resolved {
            out.elem_ptrs.insert(ep, PairArrayElemPtr { root, index });
        }
        out.arrays.insert(
            root,
            PairArrayInfo {
                len: cand.len,
                elem_ty,
                storage,
                skip_alloc_init: cand.skip_alloc_init,
            },
        );
    }
    out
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
