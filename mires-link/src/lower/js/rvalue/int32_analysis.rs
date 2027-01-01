//! Overflow-pair carrier, local `[u32; N]` TypedArray provenance, non-negative i31, and unified
//! `U32Repr` (`Uint32` / `SmiI31` / `Word32`) value analyses.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use mires_jsast::jsast::BinOp as JsBinOp;
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree, UnaryOp};
use mires_object::jir::types::{IntRepr, TypeId, TypeKind, TypeTable};

use super::super::i64_pair::FusedBeBytesRole;
use super::super::value;
use super::super::word32::U32Repr;

/// The JavaScript operator of an overflow-reporting operator, applied at full precision.
pub(super) fn overflow_operator(op: BinaryOp) -> Option<JsBinOp> {
    match op {
        BinaryOp::AddWithOverflow => Some(JsBinOp::Add),
        BinaryOp::SubWithOverflow => Some(JsBinOp::Sub),
        BinaryOp::MulWithOverflow => Some(JsBinOp::Mul),
        _ => None,
    }
}

/// Whether `op` at `ty` can carry its `(T, bool)` pair as the exact JavaScript result `x` alone:
/// the wrapped half is then `mask(x)` and the flag `mask(x) !== x`.
///
/// Every sum and difference can: two integers of at most 32 bits add exactly in a double, and a
/// `BigInt` result is exact by construction. So can a product of at most 16 bits (below 2^32) or
/// in `BigInt`. A 32 bit product cannot — the double rounds away the low bits a wrap keeps — so
/// it is carried only when one half is read ([`PairCarrier::Wrapped`], [`PairCarrier::Overflowed`])
/// and keeps the array form of [`JsCx::binary`] otherwise.
pub(super) fn exact_overflow(table: &TypeTable, op: BinaryOp, ty: TypeId) -> bool {
    let Some((_, bits)) = table.int_info(ty) else {
        return false;
    };
    let limit = if op == BinaryOp::MulWithOverflow {
        16
    } else {
        32
    };
    overflow_operator(op).is_some() && (table.int_repr(ty) == IntRepr::BigInt || bits <= limit)
}

/// Whether `op` at `ty` is the one overflow operator [`exact_overflow`] refuses: a product of 32
/// bit numbers.
pub(super) fn product_32(table: &TypeTable, op: BinaryOp, ty: TypeId) -> bool {
    op == BinaryOp::MulWithOverflow
        && table.int_repr(ty) == IntRepr::Number
        && table.int_info(ty).is_some_and(|(_, bits)| bits == 32)
}

/// How an overflow pair that is never built is spelled.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum PairCarrier {
    /// The exact `l op r` ([`exact_overflow`]): `.0` reads `mask(x)` and `.1` `mask(x) !== x`.
    Exact,
    /// A 32 bit product only `.0` of which is read: the wrapped `mask(Math.imul(l, r))` itself.
    Wrapped,
    /// A 32 bit product only `.1` of which is read: the flag `mask(Math.imul(l, r)) !== l * r`
    /// itself.
    Overflowed,
}

/// A value of a pair family that is never built: the result of the overflow op `root`, or a
/// `Move`/`Copy` of a member, all spelled by the same `carrier`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) struct CarriedPair {
    pub root: ValueId,
    pub carrier: PairCarrier,
}

/// The overflow pairs of `func` that are never built, by every value of their family.
pub(in super::super) fn carried_overflow_pairs(
    func: &Func,
    table: &TypeTable,
) -> BTreeMap<ValueId, CarriedPair> {
    let ops = || func.blocks.iter().flat_map(|block| block.all_ops());
    let roots: BTreeMap<ValueId, (BinaryOp, TypeId)> = ops()
        .filter_map(|op| match (op.result, &op.kind) {
            (Some(result), OpKind::Binary { op, ty, .. })
                if exact_overflow(table, *op, *ty) || product_32(table, *op, *ty) =>
            {
                Some((result, (*op, *ty)))
            }
            _ => None,
        })
        .collect();
    if roots.is_empty() {
        return BTreeMap::new();
    }
    let n = func.values.len();
    let mut root_of: IndexVec<ValueId, Option<ValueId>> = IndexVec::from_elem(None, n);
    for &root in roots.keys() {
        if let Some(slot) = root_of.get_mut(root) {
            *slot = Some(root);
        }
    }
    // Blocks are not in dominance order, so a copy of a copy may be seen before its source is.
    loop {
        let mut grew = false;
        for op in ops() {
            if let (Some(result), OpKind::Move(source) | OpKind::Copy(source)) =
                (op.result, &op.kind)
            {
                if let Some(root) = root_of.get(*source).copied().flatten() {
                    if let Some(slot) = root_of.get_mut(result) {
                        if slot.is_none() {
                            *slot = Some(root);
                            grew = true;
                        }
                    }
                }
            }
        }
        if !grew {
            break;
        }
    }
    let mut read: BTreeMap<ValueId, [bool; 2]> = BTreeMap::new();
    let mut escaped: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n);
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Field {
                    base,
                    variant: None,
                    field: field @ (0 | 1),
                } if root_of.get(*base).copied().flatten().is_some() => {
                    let root = root_of[*base].expect("checked Some above");
                    read.entry(root).or_default()[*field as usize] = true;
                }
                OpKind::Move(source) | OpKind::Copy(source)
                    if root_of.get(*source).copied().flatten().is_some() => {}
                kind => kind.for_each_use(|v| {
                    if let Some(root) = root_of.get(v).copied().flatten() {
                        escaped[root] = true;
                    }
                }),
            }
        }
        block.term.for_each_use(|v| {
            if let Some(root) = root_of.get(v).copied().flatten() {
                escaped[root] = true;
            }
        });
    }
    let carriers: BTreeMap<ValueId, PairCarrier> = roots
        .into_iter()
        .filter(|(root, _)| !escaped.get(*root).copied().unwrap_or(false))
        .filter_map(|(root, (op, ty))| {
            let carrier = if exact_overflow(table, op, ty) {
                PairCarrier::Exact
            } else {
                match read.get(&root).copied().unwrap_or_default() {
                    [true, true] => return None,
                    [false, true] => PairCarrier::Overflowed,
                    _ => PairCarrier::Wrapped,
                }
            };
            Some((root, carrier))
        })
        .collect();
    root_of
        .iter_enumerated()
        .filter_map(|(value, &root)| {
            let root = root?;
            let carrier = *carriers.get(&root)?;
            Some((value, CarriedPair { root, carrier }))
        })
        .collect()
}

/// Function-local `[u32; N]` (`N >= 8`) TypedArray provenance, non-escaping `Int32Array`
/// promotion results, and general modular-integer (`8`/`16`/`32`-bit) TypedArray write pointer
/// provenance.
#[derive(Default)]
pub(in super::super) struct LocalU32TypedArrays {
    /// Element pointers (`&mut u32`) into proven local `Uint32Array`/`Int32Array` storage.
    pub ta_write_ptrs: IndexVec<ValueId, bool>,
    /// Element pointers (`&mut T` / `*mut T`) into proven modular-integer TypedArray storage,
    /// encoded by element bit width (`0` = none/unverified/float, `8`, `16`, or `32`).
    pub ta_write_bits: IndexVec<ValueId, u8>,
    /// Strictly non-escaping local `[u32; N]` creation ops (`Repeat`, zero `Aggregate`, uninit
    /// `Const`) promoted from `Uint32Array` to signed `Int32Array`.
    pub i32_array_vals: IndexVec<ValueId, bool>,
    /// Element pointers (`&u32` / `&mut u32`) targeting a promoted local `Int32Array` `[u32; N]`.
    pub i32_elem_ptrs: IndexVec<ValueId, bool>,
}

/// Unified per-function `u32`/`usize` representation plan.
#[derive(Default)]
pub(in super::super) struct U32ReprAnalysis {
    pub reprs: IndexVec<ValueId, U32Repr>,
    pub local_ta: LocalU32TypedArrays,
}

/// Inputs to [`compute_u32_reprs`].
pub(in super::super) struct U32ReprInputs<'a> {
    pub func: &'a Func,
    pub table: &'a TypeTable,
    pub interns: &'a Interns,
    pub defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    pub carried_pairs: &'a BTreeMap<ValueId, CarriedPair>,
    pub smi_u32_fields: &'a BTreeSet<(TypeId, u32)>,
    pub range_smi_i31: &'a BTreeSet<ValueId>,
    pub i64_pair_values: &'a IndexVec<ValueId, bool>,
    pub i128_limb_values: &'a IndexVec<ValueId, bool>,
    pub fused_be_bytes: &'a BTreeMap<ValueId, FusedBeBytesRole>,
    pub native_vec_enabled: bool,
    pub smi_arr_vec_types: Option<&'a BTreeSet<TypeId>>,
    pub optimized: bool,
}

#[inline]
fn is_u32_num(table: &TypeTable, ty: TypeId) -> bool {
    table.int_repr(ty) == IntRepr::Number && table.int_info(ty) == Some((false, 32))
}

#[inline]
fn is_32_num(table: &TypeTable, ty: TypeId) -> bool {
    table.int_repr(ty) == IntRepr::Number && table.int_info(ty).is_some_and(|(_, bits)| bits == 32)
}

#[inline]
fn is_signed_int_le32(table: &TypeTable, ty: TypeId) -> bool {
    table.int_repr(ty) == IntRepr::Number
        && table
            .int_info(ty)
            .is_some_and(|(signed, bits)| signed && bits <= 32)
}

fn is_ta_u32_array(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    let TypeKind::Array { element, length } = desc.kind else {
        return false;
    };
    (8..=0x7fff_ffff).contains(&length)
        && !table.needs_clone(element)
        && super::typed_array_ctor(table, element) == Some(("Uint32Array", false))
}

fn seed_ta_u32_origins(
    func: &Func,
    table: &TypeTable,
) -> Option<(IndexVec<ValueId, bool>, IndexVec<ValueId, bool>)> {
    let n_vals = func.values.len();
    let mut const_zero = IndexVec::from_elem(false, n_vals);
    let mut ta_val = IndexVec::from_elem(false, n_vals);
    let mut ta_origin = IndexVec::from_elem(false, n_vals);
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            if matches!(op.kind, OpKind::Const(ConstTree::Scalar { bits: 0, .. })) {
                const_zero[res] = true;
            }
        }
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            let res_ty = func.values[res].ty;
            if !is_ta_u32_array(table, res_ty) {
                continue;
            }
            let is_ta = match &op.kind {
                OpKind::Repeat { .. } => true,
                OpKind::Aggregate { fields, .. } => {
                    !fields.is_empty() && fields.iter().all(|&f| const_zero[f])
                }
                OpKind::Const(ConstTree::Aggregate(fields)) => {
                    !fields.is_empty()
                        && fields.iter().all(|t| matches!(t, ConstTree::Unit))
                        && table
                            .get(table.peeled(res_ty))
                            .is_some_and(|d| match d.kind {
                                TypeKind::Array { element, .. } => {
                                    table.crosses_transparent_union(element)
                                }
                                _ => false,
                            })
                }
                _ => false,
            };
            if is_ta {
                ta_val[res] = true;
                ta_origin[res] = true;
            }
        }
    }
    ta_origin.iter().any(|&b| b).then_some((ta_val, ta_origin))
}

struct U32TaCellTaint {
    cell_stores: IndexVec<CellId, Vec<ValueId>>,
    cell_addr_tainted: IndexVec<CellId, bool>,
    ref_owner: IndexVec<ValueId, Option<CellId>>,
}

/// Collects per-cell stores and detects cells tainted by a `RawView` or an escaping mutable
/// whole-array borrow (for `ta_write_ptrs`).
fn collect_u32_ta_cell_taint(func: &Func) -> U32TaCellTaint {
    let n_vals = func.values.len();
    let n_cells = func.cells.len();
    let mut cell_stores: IndexVec<CellId, Vec<ValueId>> = IndexVec::from_elem(Vec::new(), n_cells);
    let mut cell_addr_tainted = IndexVec::from_elem(false, n_cells);
    let mut whole_cell_borrows: Vec<(ValueId, CellId)> = Vec::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::CellStore { cell, v } => {
                    cell_stores[*cell].push(*v);
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    mutable: true,
                } if path.is_empty() => {
                    if let Some(res) = op.result {
                        whole_cell_borrows.push((res, *cell));
                    } else {
                        cell_addr_tainted[*cell] = true;
                    }
                }
                OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    cell_addr_tainted[*cell] = true;
                }
                _ => {}
            }
        }
    }
    let mut ref_owner: IndexVec<ValueId, Option<CellId>> = IndexVec::from_elem(None, n_vals);
    if !whole_cell_borrows.is_empty() {
        for &(v, c) in &whole_cell_borrows {
            if !cell_addr_tainted[c] {
                ref_owner[v] = Some(c);
            }
        }
        loop {
            let mut grew = false;
            for block in &func.blocks {
                for op in block.all_ops() {
                    if let (Some(res), OpKind::Copy(src) | OpKind::Move(src)) =
                        (op.result, &op.kind)
                    {
                        if ref_owner[res].is_none() {
                            if let Some(c) = ref_owner[*src] {
                                ref_owner[res] = Some(c);
                                grew = true;
                            }
                        }
                    }
                }
            }
            if !grew {
                break;
            }
        }
        for block in &func.blocks {
            block.term.for_each_use(|u| {
                if let Some(c) = ref_owner[u] {
                    cell_addr_tainted[c] = true;
                }
            });
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) | OpKind::Deref(_) => {}
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        ..
                    } if ref_owner[*v].is_some()
                        && matches!(
                            path.as_slice(),
                            [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }]
                        ) => {}
                    other => {
                        other.for_each_use(|u| {
                            if let Some(c) = ref_owner[u] {
                                cell_addr_tainted[c] = true;
                            }
                        });
                    }
                }
            }
        }
    }
    U32TaCellTaint {
        cell_stores,
        cell_addr_tainted,
        ref_owner,
    }
}

fn propagate_ta_u32_provenance(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    cell_stores: &IndexVec<CellId, Vec<ValueId>>,
    cell_addr_tainted: &IndexVec<CellId, bool>,
    ta_val: &mut IndexVec<ValueId, bool>,
) -> IndexVec<CellId, bool> {
    let mut cell_ta = IndexVec::from_elem(false, func.cells.len());
    loop {
        let mut grew = false;
        for (c, stores) in cell_stores.iter_enumerated() {
            if !cell_ta[c]
                && !cell_addr_tainted[c]
                && !stores.is_empty()
                && stores
                    .iter()
                    .all(|&v| ta_val.get(v).copied().unwrap_or(false))
            {
                cell_ta[c] = true;
                grew = true;
            }
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if ta_val[res] || !is_ta_u32_array(table, func.values[res].ty) {
                    continue;
                }
                let src_ta = match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        ta_val.get(*src).copied().unwrap_or(false)
                    }
                    OpKind::CellLoad(cell) => cell_ta[*cell],
                    OpKind::Cast {
                        kind: CastKind::Transmute | CastKind::Subtype,
                        v,
                        ..
                    } => ta_val.get(*v).copied().unwrap_or(false),
                    OpKind::Intrinsic { name, args, .. }
                        if args.len() == 1
                            && matches!(
                                interns.str(*name),
                                Some("transmute" | "transmute_unchecked")
                            ) =>
                    {
                        ta_val.get(args[0]).copied().unwrap_or(false)
                    }
                    _ => false,
                };
                if src_ta {
                    ta_val[res] = true;
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    cell_ta
}

/// Collects mutable element pointers indexing local `[u32; N]` TypedArrays (both `Uint32Array` and
/// `Int32Array` writes only observe low 32 bits).
fn collect_ta_u32_write_ptrs(
    func: &Func,
    ta_val: &IndexVec<ValueId, bool>,
    cell_ta: &IndexVec<CellId, bool>,
    ref_owner: &IndexVec<ValueId, Option<CellId>>,
) -> IndexVec<ValueId, bool> {
    let n_vals = func.values.len();
    let mut ta_arr_ref = IndexVec::from_elem(false, n_vals);
    for (v, owner) in ref_owner.iter_enumerated() {
        if let Some(c) = *owner {
            if cell_ta[c] {
                ta_arr_ref[v] = true;
            }
        }
    }
    let mut ta_write_ptrs = IndexVec::from_elem(false, n_vals);
    let mut has_write_ptr = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            if let OpKind::BorrowView {
                root,
                path,
                mutable: true,
            } = &op.kind
            {
                let direct_elem = matches!(
                    path.as_slice(),
                    [Proj::Index(_) | Proj::ConstantIndex { .. }]
                ) && match *root {
                    Root::Value(v) => ta_val.get(v).copied().unwrap_or(false),
                    Root::Cell(c) => cell_ta[c],
                };
                let through_ref_elem = matches!(
                    path.as_slice(),
                    [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }]
                ) && matches!(*root, Root::Value(v) if ta_arr_ref.get(v).copied().unwrap_or(false));
                if direct_elem || through_ref_elem {
                    ta_write_ptrs[res] = true;
                    has_write_ptr = true;
                }
            }
        }
    }
    if has_write_ptr {
        loop {
            let mut grew = false;
            for block in &func.blocks {
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    if ta_write_ptrs[res] {
                        continue;
                    }
                    if let OpKind::Copy(src) | OpKind::Move(src) = &op.kind {
                        if ta_write_ptrs.get(*src).copied().unwrap_or(false) {
                            ta_write_ptrs[res] = true;
                            grew = true;
                        }
                    }
                }
            }
            if !grew {
                break;
            }
        }
    }
    ta_write_ptrs
}

/// Strictly function-local non-escaping `[u32; N]` promotion to `Int32Array`. Tracks every derived
/// whole-array reference (`&[u32; N]` / `&mut [u32; N]`) and element pointer (`&u32` / `&mut u32`),
/// then bidirectionally disqualifies any component that escapes or mixes with non-promoted storage.
struct LocalI32ArrayPromoter<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: &'a Interns,
    i32_val: IndexVec<ValueId, bool>,
    i32_cell: IndexVec<CellId, bool>,
    whole_ref: IndexVec<ValueId, bool>,
    elem_ptr: IndexVec<ValueId, bool>,
    bad_val: IndexVec<ValueId, bool>,
    bad_cell: IndexVec<CellId, bool>,
}

impl<'a> LocalI32ArrayPromoter<'a> {
    fn new(
        func: &'a Func,
        table: &'a TypeTable,
        interns: &'a Interns,
        i32_val: IndexVec<ValueId, bool>,
        i32_cell: IndexVec<CellId, bool>,
    ) -> Self {
        let n_vals = func.values.len();
        let n_cells = func.cells.len();
        let mut bad_cell = IndexVec::from_elem(false, n_cells);
        for (c, &ok) in i32_cell.iter_enumerated() {
            if !ok {
                bad_cell[c] = true;
            }
        }
        Self {
            func,
            table,
            interns,
            i32_val,
            i32_cell,
            whole_ref: IndexVec::from_elem(false, n_vals),
            elem_ptr: IndexVec::from_elem(false, n_vals),
            bad_val: IndexVec::from_elem(false, n_vals),
            bad_cell,
        }
    }

    fn is_tracked_val(&self, v: ValueId) -> bool {
        self.i32_val[v] || self.whole_ref[v] || self.elem_ptr[v]
    }

    fn run(
        mut self,
        ta_origin: &IndexVec<ValueId, bool>,
    ) -> (IndexVec<ValueId, bool>, IndexVec<ValueId, bool>) {
        self.collect_refs_and_ptrs();
        self.seed_disqualifications();
        self.propagate_disqualifications();
        self.finish(ta_origin)
    }

    /// Collects all candidate whole-array borrows and element pointers (both shared and mutable).
    fn collect_refs_and_ptrs(&mut self) {
        loop {
            let mut grew = false;
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    match &op.kind {
                        OpKind::BorrowView { root, path, .. } => {
                            let from_arr = match *root {
                                Root::Value(v) => self.i32_val[v],
                                Root::Cell(c) => self.i32_cell[c],
                            };
                            let from_whole = matches!(*root, Root::Value(v) if self.whole_ref[v]);
                            let from_elem = matches!(*root, Root::Value(v) if self.elem_ptr[v]);
                            if ((from_arr && path.is_empty())
                                || (from_whole && matches!(path.as_slice(), [Proj::Deref])))
                                && !self.whole_ref[res]
                            {
                                self.whole_ref[res] = true;
                                grew = true;
                            } else if ((from_arr
                                && matches!(
                                    path.as_slice(),
                                    [Proj::Index(_) | Proj::ConstantIndex { .. }]
                                ))
                                || (from_whole
                                    && matches!(
                                        path.as_slice(),
                                        [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }]
                                    ))
                                || (from_elem && matches!(path.as_slice(), [Proj::Deref])))
                                && !self.elem_ptr[res]
                            {
                                self.elem_ptr[res] = true;
                                grew = true;
                            }
                        }
                        OpKind::Copy(src) | OpKind::Move(src) => {
                            if self.whole_ref[*src] && !self.whole_ref[res] {
                                self.whole_ref[res] = true;
                                grew = true;
                            }
                            if self.elem_ptr[*src] && !self.elem_ptr[res] {
                                self.elem_ptr[res] = true;
                                grew = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !grew {
                break;
            }
        }
    }

    fn seed_disqualifications(&mut self) {
        for block in &self.func.blocks {
            // Any terminator use (Return, Throw, Switch, Branch edge args) disqualifies.
            block.term.for_each_use(|u| {
                if self.is_tracked_val(u) {
                    self.bad_val[u] = true;
                }
            });
            for op in block.all_ops() {
                self.disqualify_op(op);
            }
        }
    }

    fn disqualify_op(&mut self, op: &Op) {
        match &op.kind {
            OpKind::CellAlloc(_) => {}
            OpKind::CellStore { cell, v } => {
                if self.i32_val[*v] && !self.i32_cell[*cell] {
                    self.bad_val[*v] = true;
                }
                if self.i32_cell[*cell] && !self.i32_val[*v] {
                    self.bad_cell[*cell] = true;
                }
                if self.whole_ref[*v] || self.elem_ptr[*v] {
                    self.bad_val[*v] = true;
                }
            }
            OpKind::CellLoad(cell) => {
                if self.i32_cell[*cell] && !op.result.is_some_and(|r| self.i32_val[r]) {
                    self.bad_cell[*cell] = true;
                }
            }
            OpKind::Copy(src) | OpKind::Move(src) => {
                if self.i32_val[*src] && !op.result.is_some_and(|r| self.i32_val[r]) {
                    self.bad_val[*src] = true;
                }
                if self.whole_ref[*src] && !op.result.is_some_and(|r| self.whole_ref[r]) {
                    self.bad_val[*src] = true;
                }
                if self.elem_ptr[*src] && !op.result.is_some_and(|r| self.elem_ptr[r]) {
                    self.bad_val[*src] = true;
                }
            }
            OpKind::Cast {
                kind: CastKind::Transmute | CastKind::Subtype,
                v,
                ..
            } => {
                if self.i32_val[*v] && !op.result.is_some_and(|r| self.i32_val[r]) {
                    self.bad_val[*v] = true;
                }
                if self.whole_ref[*v] || self.elem_ptr[*v] {
                    self.bad_val[*v] = true;
                }
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 1
                    && matches!(
                        self.interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
            {
                let src = args[0];
                if self.i32_val[src] && !op.result.is_some_and(|r| self.i32_val[r]) {
                    self.bad_val[src] = true;
                }
                if self.whole_ref[src] || self.elem_ptr[src] {
                    self.bad_val[src] = true;
                }
            }
            OpKind::BorrowView { root, path, .. } => self.disqualify_borrow_view(op, *root, path),
            OpKind::Deref(ptr) => {
                if self.i32_val[*ptr] || self.whole_ref[*ptr] {
                    self.bad_val[*ptr] = true;
                }
                // `Deref(elem_ptr)` is allowed when reading a `u32`/`usize` element.
                if self.elem_ptr[*ptr]
                    && !op
                        .result
                        .is_some_and(|r| is_u32_num(self.table, self.func.values[r].ty))
                {
                    self.bad_val[*ptr] = true;
                }
            }
            OpKind::StoreThrough { ptr, v } => {
                if self.i32_val[*ptr] || self.whole_ref[*ptr] {
                    self.bad_val[*ptr] = true;
                }
                if self.is_tracked_val(*v) {
                    self.bad_val[*v] = true;
                }
                if self.elem_ptr[*ptr] && !is_u32_num(self.table, self.func.values[*v].ty) {
                    self.bad_val[*ptr] = true;
                }
            }
            OpKind::Drop { root, path, glue } => {
                for proj in path {
                    if let Proj::Index(idx) = proj {
                        if self.is_tracked_val(*idx) {
                            self.bad_val[*idx] = true;
                        }
                    }
                }
                if !matches!(glue, mires_object::jir::semantic::DropGlue::None) {
                    match *root {
                        Root::Cell(c) if self.i32_cell[c] => self.bad_cell[c] = true,
                        Root::Value(v) if self.is_tracked_val(v) => self.bad_val[v] = true,
                        _ => {}
                    }
                }
            }
            OpKind::RawView { root, .. } => match *root {
                Root::Cell(c) if self.i32_cell[c] => self.bad_cell[c] = true,
                Root::Value(v) if self.is_tracked_val(v) => self.bad_val[v] = true,
                _ => {}
            },
            other => {
                other.for_each_use(|u| {
                    if self.is_tracked_val(u) {
                        self.bad_val[u] = true;
                    }
                });
            }
        }
    }

    fn disqualify_borrow_view(&mut self, op: &Op, root: Root, path: &[Proj]) {
        // Index operands inside `path` are normal `usize` uses; check them separately.
        for proj in path {
            if let Proj::Index(idx) = proj {
                if self.is_tracked_val(*idx) {
                    self.bad_val[*idx] = true;
                }
            }
        }
        let res_ok = op.result.is_some();
        match root {
            Root::Cell(c) if self.i32_cell[c] => {
                let ok = res_ok
                    && ((path.is_empty() && op.result.is_some_and(|r| self.whole_ref[r]))
                        || (matches!(path, [Proj::Index(_) | Proj::ConstantIndex { .. }])
                            && op.result.is_some_and(|r| self.elem_ptr[r])));
                if !ok {
                    self.bad_cell[c] = true;
                }
            }
            Root::Value(v) if self.i32_val[v] => {
                let ok = res_ok
                    && ((path.is_empty() && op.result.is_some_and(|r| self.whole_ref[r]))
                        || (matches!(path, [Proj::Index(_) | Proj::ConstantIndex { .. }])
                            && op.result.is_some_and(|r| self.elem_ptr[r])));
                if !ok {
                    self.bad_val[v] = true;
                }
            }
            Root::Value(v) if self.whole_ref[v] => {
                let ok = res_ok
                    && ((matches!(path, [Proj::Deref])
                        && op.result.is_some_and(|r| self.whole_ref[r]))
                        || (matches!(
                            path,
                            [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }]
                        ) && op.result.is_some_and(|r| self.elem_ptr[r])));
                if !ok {
                    self.bad_val[v] = true;
                }
            }
            Root::Value(v) if self.elem_ptr[v] => {
                let ok = res_ok
                    && matches!(path, [Proj::Deref])
                    && op.result.is_some_and(|r| self.elem_ptr[r]);
                if !ok {
                    self.bad_val[v] = true;
                }
            }
            _ => {}
        }
    }

    /// Bidirectional propagation of `bad_val`/`bad_cell` across every tracked edge so no mixed
    /// `Uint32Array`/`Int32Array` component can survive.
    fn propagate_disqualifications(&mut self) {
        let mark_v = |bv: &mut IndexVec<ValueId, bool>, v: ValueId, g: &mut bool| {
            if !bv[v] {
                bv[v] = true;
                *g = true;
            }
        };
        let mark_c = |bc: &mut IndexVec<CellId, bool>, c: CellId, g: &mut bool| {
            if !bc[c] {
                bc[c] = true;
                *g = true;
            }
        };
        loop {
            let mut grew = false;
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::CellStore { cell, v } => {
                            if self.i32_cell[*cell] || self.i32_val[*v] {
                                if self.bad_cell[*cell] {
                                    mark_v(&mut self.bad_val, *v, &mut grew);
                                }
                                if self.bad_val[*v] {
                                    mark_c(&mut self.bad_cell, *cell, &mut grew);
                                }
                            }
                        }
                        OpKind::CellLoad(cell) => {
                            if let Some(res) = op.result {
                                if self.i32_cell[*cell] || self.i32_val[res] {
                                    if self.bad_cell[*cell] {
                                        mark_v(&mut self.bad_val, res, &mut grew);
                                    }
                                    if self.bad_val[res] {
                                        mark_c(&mut self.bad_cell, *cell, &mut grew);
                                    }
                                }
                            }
                        }
                        OpKind::Copy(src) | OpKind::Move(src) => {
                            if let Some(res) = op.result {
                                if self.is_tracked_val(*src) || self.is_tracked_val(res) {
                                    if self.bad_val[*src] {
                                        mark_v(&mut self.bad_val, res, &mut grew);
                                    }
                                    if self.bad_val[res] {
                                        mark_v(&mut self.bad_val, *src, &mut grew);
                                    }
                                }
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::Transmute | CastKind::Subtype,
                            v,
                            ..
                        } => {
                            if let Some(res) = op.result {
                                if self.i32_val[*v] || self.i32_val[res] {
                                    if self.bad_val[*v] {
                                        mark_v(&mut self.bad_val, res, &mut grew);
                                    }
                                    if self.bad_val[res] {
                                        mark_v(&mut self.bad_val, *v, &mut grew);
                                    }
                                }
                            }
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if args.len() == 1
                                && matches!(
                                    self.interns.str(*name),
                                    Some("transmute" | "transmute_unchecked")
                                ) =>
                        {
                            if let Some(res) = op.result {
                                let src = args[0];
                                if self.i32_val[src] || self.i32_val[res] {
                                    if self.bad_val[src] {
                                        mark_v(&mut self.bad_val, res, &mut grew);
                                    }
                                    if self.bad_val[res] {
                                        mark_v(&mut self.bad_val, src, &mut grew);
                                    }
                                }
                            }
                        }
                        OpKind::BorrowView { root, .. } => {
                            if let Some(res) = op.result {
                                if self.whole_ref[res] || self.elem_ptr[res] {
                                    match *root {
                                        Root::Cell(c) => {
                                            if self.bad_cell[c] {
                                                mark_v(&mut self.bad_val, res, &mut grew);
                                            }
                                            if self.bad_val[res] {
                                                mark_c(&mut self.bad_cell, c, &mut grew);
                                            }
                                        }
                                        Root::Value(v) => {
                                            if self.bad_val[v] {
                                                mark_v(&mut self.bad_val, res, &mut grew);
                                            }
                                            if self.bad_val[res] {
                                                mark_v(&mut self.bad_val, v, &mut grew);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !grew {
                break;
            }
        }
    }

    fn finish(
        self,
        ta_origin: &IndexVec<ValueId, bool>,
    ) -> (IndexVec<ValueId, bool>, IndexVec<ValueId, bool>) {
        // Require at least one `Deref(elem_ptr)` read on surviving `Int32Array` pointers;
        // otherwise keep `Uint32Array` so write-only/unused arrays don't change allocation type
        // needlessly.
        let mut has_i32_read = false;
        for block in &self.func.blocks {
            for op in block.all_ops() {
                if let OpKind::Deref(ptr) = &op.kind {
                    if self.elem_ptr[*ptr] && !self.bad_val[*ptr] {
                        has_i32_read = true;
                        break;
                    }
                }
            }
            if has_i32_read {
                break;
            }
        }

        let n_vals = self.func.values.len();
        let mut i32_array_vals = IndexVec::from_elem(false, n_vals);
        let mut i32_elem_ptrs = IndexVec::from_elem(false, n_vals);
        if has_i32_read {
            for (v, &ok) in self.i32_val.iter_enumerated() {
                if ok && !self.bad_val[v] && ta_origin[v] {
                    i32_array_vals[v] = true;
                }
            }
            for (v, &ok) in self.elem_ptr.iter_enumerated() {
                if ok && !self.bad_val[v] {
                    i32_elem_ptrs[v] = true;
                }
            }
        }
        (i32_array_vals, i32_elem_ptrs)
    }
}

/// Identifies element pointers (`&mut u32`) provably indexing a local `[u32; N]` (`N >= 8`)
/// allocated as a JS TypedArray, AND identifies strictly function-local non-escaping `[u32; N]`
/// arrays with at least one element read so they can be allocated as signed `Int32Array` instead
/// of `Uint32Array` (eliminating V8 HeapNumber boxing on loads).
fn collect_local_u32_typed_arrays(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> LocalU32TypedArrays {
    let Some((mut ta_val, ta_origin)) = seed_ta_u32_origins(func, table) else {
        return LocalU32TypedArrays::default();
    };
    let taint = collect_u32_ta_cell_taint(func);
    let cell_ta = propagate_ta_u32_provenance(
        func,
        table,
        interns,
        &taint.cell_stores,
        &taint.cell_addr_tainted,
        &mut ta_val,
    );
    let ta_write_ptrs = collect_ta_u32_write_ptrs(func, &ta_val, &cell_ta, &taint.ref_owner);
    let (i32_array_vals, i32_elem_ptrs) =
        LocalI32ArrayPromoter::new(func, table, interns, ta_val, cell_ta).run(&ta_origin);

    LocalU32TypedArrays {
        ta_write_ptrs,
        ta_write_bits: IndexVec::new(),
        i32_array_vals,
        i32_elem_ptrs,
    }
}

const TA_BITS_CONFLICT: u8 = u8::MAX;

#[inline]
const fn modular_ta_bits_from_raw_kind(kind: u8) -> u8 {
    match kind {
        0 | 1 => 8,
        2 | 3 => 16,
        4 | 5 => 32,
        _ => 0,
    }
}

#[inline]
fn modular_ta_bits_from_ctor(ctor: &str) -> u8 {
    match ctor {
        "Uint8Array" | "Int8Array" => 8,
        "Uint16Array" | "Int16Array" => 16,
        "Uint32Array" | "Int32Array" => 32,
        _ => 0,
    }
}

/// Returns the modular integer bit width (`8`, `16`, or `32`) if `ty` is a pointer/reference to a
/// scalar `IntRepr::Number` integer of that width. Never matches floats, `BigInt`, `bool`, or slices.
fn pointee_scalar_modular_bits(table: &TypeTable, ty: TypeId) -> u8 {
    let Some(pt) = table.pointee(ty) else {
        return 0;
    };
    if table.int_repr(pt) != IntRepr::Number {
        return 0;
    }
    match table.int_info(pt) {
        Some((_, b @ (8 | 16 | 32))) => b as u8,
        _ => 0,
    }
}

/// Returns the modular integer bit width (`8`, `16`, or `32`) if `ty` is a pointer/reference to
/// `[T]`, `[T; N]`, or scalar `T` where `T` is a modular `IntRepr::Number` integer.
fn pointee_container_modular_bits(table: &TypeTable, ty: TypeId) -> u8 {
    let Some(pt) = table.pointee(ty) else {
        return 0;
    };
    let elem = match table.get(table.peeled(pt)).map(|d| &d.kind) {
        Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
        _ => pt,
    };
    if table.int_repr(elem) != IntRepr::Number {
        return 0;
    }
    match table.int_info(elem) {
        Some((_, b @ (8 | 16 | 32))) => b as u8,
        _ => 0,
    }
}

/// Computes per-value proven modular-integer TypedArray write pointer widths (`8`, `16`, or `32`,
/// or `0` for unverified / float / BigInt / non-TypedArray pointers).
///
/// Seeds from ALL `NativeVecAsMutSlice` / `NativeVecAsMutPtr` (when `native_vec_enabled`) backed
/// by `U8|I8|U16|I16|U32|I32` TypedArrays AND local `[T; N]` (`8 <= N <= 0x7fff_ffff`) modular
/// integer TypedArrays, then propagates through `Copy`, `Move`, `SliceView`, reborrows, subslices,
/// element `BorrowView`, pointer `Offset`, same-width casts, and uniform-width non-entry
/// `BlockParam`s (entry parameters always remain `0`).
#[expect(
    clippy::too_many_lines,
    reason = "joint local-array, NativeVec slice, element-pointer, and uniform BlockParam TypedArray width provenance"
)]
fn collect_modular_ta_write_bits(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    native_vec_enabled: bool,
    smi_arr_vec_types: Option<&BTreeSet<TypeId>>,
) -> IndexVec<ValueId, u8> {
    use mires_object::item::StandardOperation;
    use mires_object::jir::semantic::CallSemantic;

    let n_vals = func.values.len();
    let n_cells = func.cells.len();
    let mut ptr_bits = IndexVec::from_elem(0u8, n_vals);
    if n_vals == 0 {
        return ptr_bits;
    }

    let local_ta_array_bits = |ty: TypeId| -> u8 {
        let peeled = table.peeled(ty);
        let Some(desc) = table.get(peeled) else {
            return 0;
        };
        let TypeKind::Array { element, length } = desc.kind else {
            return 0;
        };
        if !(8..=0x7fff_ffff).contains(&length) || table.needs_clone(element) {
            return 0;
        }
        super::typed_array_ctor(table, element)
            .map_or(0, |(ctor, _)| modular_ta_bits_from_ctor(ctor))
    };

    let mut const_zero = IndexVec::from_elem(false, n_vals);
    let mut arr_bits = IndexVec::from_elem(0u8, n_vals);
    let mut slice_bits = IndexVec::from_elem(0u8, n_vals);
    let mut any_seed = false;

    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            if matches!(op.kind, OpKind::Const(ConstTree::Scalar { bits: 0, .. })) {
                const_zero[res] = true;
            }
        }
    }

    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            let res_ty = func.values[res].ty;

            // Seed 1: Local `[T; N]` modular-integer TypedArray constructors.
            let ab = local_ta_array_bits(res_ty);
            if ab != 0 {
                let is_ta_ctor = match &op.kind {
                    OpKind::Repeat { .. } => true,
                    OpKind::Aggregate { fields, .. } => {
                        !fields.is_empty() && fields.iter().all(|&f| const_zero[f])
                    }
                    OpKind::Const(ConstTree::Aggregate(fields)) => {
                        !fields.is_empty()
                            && fields.iter().all(|t| matches!(t, ConstTree::Unit))
                            && table
                                .get(table.peeled(res_ty))
                                .is_some_and(|d| match d.kind {
                                    TypeKind::Array { element, .. } => {
                                        table.crosses_transparent_union(element)
                                    }
                                    _ => false,
                                })
                    }
                    _ => false,
                };
                if is_ta_ctor {
                    arr_bits[res] = ab;
                    any_seed = true;
                }
            }

            // Seed 2: `NativeVecAsMutSlice` / `NativeVecAsMutPtr` on modular-integer TypedArrays.
            if let OpKind::NativeVec(nv) = &op.kind {
                if matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                ) {
                    if let mires_jir_ssa::repr::NativeVecStorage::TypedArray(kind) = nv.meta.storage
                    {
                        let mb = modular_ta_bits_from_raw_kind(kind.raw_tag());
                        if mb != 0 {
                            slice_bits[res] = mb;
                            if matches!(
                                nv.action,
                                mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                            ) && pointee_scalar_modular_bits(table, res_ty) == mb
                            {
                                ptr_bits[res] = mb;
                            }
                            any_seed = true;
                        }
                    }
                }
            } else if native_vec_enabled {
                if let OpKind::Call {
                    args,
                    semantic:
                        CallSemantic::Standard(
                            sem @ (StandardOperation::NativeVecAsMutSlice
                            | StandardOperation::NativeVecAsMutPtr),
                        ),
                    ..
                } = &op.kind
                {
                    let is_smi_arr_vec = smi_arr_vec_types.is_some_and(|set| {
                        !set.is_empty()
                            && args
                                .first()
                                .and_then(|&a0| table.pointee(func.values[a0].ty))
                                .is_none_or(|vty| set.contains(&table.peeled(vty)))
                    });
                    if !is_smi_arr_vec {
                        if let Some(pointee) = table.pointee(res_ty) {
                            let elem = match table.get(table.peeled(pointee)).map(|d| &d.kind) {
                                Some(TypeKind::Slice(e)) => *e,
                                _ => pointee,
                            };
                            if let Some(raw_kind) =
                                crate::analysis::heap::native_vec_ta_kind(table, interns, elem)
                            {
                                let mb = modular_ta_bits_from_raw_kind(raw_kind);
                                if mb != 0 {
                                    slice_bits[res] = mb;
                                    if *sem == StandardOperation::NativeVecAsMutPtr
                                        && pointee_scalar_modular_bits(table, res_ty) == mb
                                    {
                                        ptr_bits[res] = mb;
                                    }
                                    any_seed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if !any_seed {
        return ptr_bits;
    }

    // Track local `[T; N]` cell provenance (rejecting cells with `RawView` or escaping mutable
    // whole-array borrows that could overwrite the cell with a non-TypedArray representation).
    let mut cell_stores: IndexVec<CellId, Vec<ValueId>> = IndexVec::from_elem(Vec::new(), n_cells);
    let mut cell_tainted = IndexVec::from_elem(false, n_cells);
    let mut whole_cell_borrows: Vec<(ValueId, CellId)> = Vec::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::CellStore { cell, v } => cell_stores[*cell].push(*v),
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    mutable: true,
                } if path.is_empty() => {
                    if let Some(res) = op.result {
                        whole_cell_borrows.push((res, *cell));
                    } else {
                        cell_tainted[*cell] = true;
                    }
                }
                OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    cell_tainted[*cell] = true;
                }
                _ => {}
            }
        }
    }
    let mut ref_owner: IndexVec<ValueId, Option<CellId>> = IndexVec::from_elem(None, n_vals);
    if !whole_cell_borrows.is_empty() {
        for &(v, c) in &whole_cell_borrows {
            if !cell_tainted[c] {
                ref_owner[v] = Some(c);
            }
        }
        loop {
            let mut grew = false;
            for block in &func.blocks {
                for op in block.all_ops() {
                    if let (Some(res), OpKind::Copy(src) | OpKind::Move(src)) =
                        (op.result, &op.kind)
                    {
                        if ref_owner[res].is_none() {
                            if let Some(c) = ref_owner[*src] {
                                ref_owner[res] = Some(c);
                                grew = true;
                            }
                        }
                    }
                }
            }
            if !grew {
                break;
            }
        }
        for block in &func.blocks {
            block.term.for_each_use(|u| {
                if let Some(c) = ref_owner[u] {
                    cell_tainted[c] = true;
                }
            });
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) | OpKind::Deref(_) => {}
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        ..
                    } if ref_owner[*v].is_some()
                        && matches!(
                            path.as_slice(),
                            [
                                Proj::Deref,
                                Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. }
                            ] | [Proj::Deref]
                        ) => {}
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v,
                        ..
                    } if ref_owner[*v].is_some() => {}
                    other => {
                        other.for_each_use(|u| {
                            if let Some(c) = ref_owner[u] {
                                cell_tainted[c] = true;
                            }
                        });
                    }
                }
            }
        }
    }

    // Joint fixpoint for `arr_bits` and `cell_arr_bits`.
    let mut cell_arr_bits = IndexVec::from_elem(0u8, n_cells);
    loop {
        let mut grew = false;
        for (c, stores) in cell_stores.iter_enumerated() {
            if cell_arr_bits[c] != 0 || cell_tainted[c] || stores.is_empty() {
                continue;
            }
            let first = arr_bits[stores[0]];
            if first != 0 && stores.iter().all(|&v| arr_bits[v] == first) {
                cell_arr_bits[c] = first;
                grew = true;
            }
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if arr_bits[res] != 0 {
                    continue;
                }
                let expected = local_ta_array_bits(func.values[res].ty);
                if expected == 0 {
                    continue;
                }
                let src_b = match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) => arr_bits[*src],
                    OpKind::CellLoad(cell) => cell_arr_bits[*cell],
                    OpKind::Cast {
                        kind: CastKind::Transmute | CastKind::Subtype,
                        v,
                        ..
                    } => arr_bits[*v],
                    OpKind::Intrinsic { name, args, .. }
                        if args.len() == 1
                            && matches!(
                                interns.str(*name),
                                Some("transmute" | "transmute_unchecked")
                            ) =>
                    {
                        arr_bits[args[0]]
                    }
                    _ => 0,
                };
                if src_b == expected {
                    arr_bits[res] = expected;
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }

    // Seed `slice_bits` from local untainted `[T; N]` mutable whole-array borrows.
    for (v, owner) in ref_owner.iter_enumerated() {
        if let Some(c) = *owner {
            let b = cell_arr_bits[c];
            if b != 0 && slice_bits[v] == 0 {
                slice_bits[v] = b;
            }
        }
    }

    // Pre-collect incoming block-param edges for uniform-width `BlockParam` propagation.
    let mut incoming: IndexVec<RBlockId, Vec<&[ValueId]>> =
        IndexVec::from_elem(Vec::new(), func.blocks.len());
    for block in &func.blocks {
        for (target, args) in block.term.edges() {
            if target.0 != 0 && !func.blocks[target].params.is_empty() {
                incoming[target].push(args);
            }
        }
    }

    let uniform_param_bits =
        |bits_map: &IndexVec<ValueId, u8>, target: RBlockId, pos: usize, param: ValueId| -> u8 {
            let edges = &incoming[target];
            if edges.is_empty() {
                return 0;
            }
            let mut common = 0u8;
            for args in edges {
                let Some(&arg) = args.get(pos) else {
                    return 0;
                };
                if arg == param {
                    continue;
                }
                let b = bits_map[arg];
                if !matches!(b, 8 | 16 | 32) {
                    return 0;
                }
                if common == 0 {
                    common = b;
                } else if common != b {
                    return TA_BITS_CONFLICT;
                }
            }
            common
        };

    // Propagate `slice_bits` and `ptr_bits` to fixpoint (including uniform-width non-entry
    // `BlockParam`s; entry params at `RBlockId(0)` are NEVER seeded).
    loop {
        let mut grew = false;
        for (bid, block) in func.blocks.iter_enumerated() {
            if bid.0 != 0 {
                for (pos, &param) in block.params.iter().enumerate() {
                    if slice_bits[param] == 0 {
                        let b = uniform_param_bits(&slice_bits, bid, pos, param);
                        if matches!(b, 8 | 16 | 32)
                            && pointee_container_modular_bits(table, func.values[param].ty) == b
                        {
                            slice_bits[param] = b;
                            grew = true;
                        }
                    }
                    if ptr_bits[param] == 0 {
                        let b = uniform_param_bits(&ptr_bits, bid, pos, param);
                        if matches!(b, 8 | 16 | 32)
                            && pointee_scalar_modular_bits(table, func.values[param].ty) == b
                        {
                            ptr_bits[param] = b;
                            grew = true;
                        }
                    }
                }
            }
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                let res_ty = func.values[res].ty;

                if slice_bits[res] == 0 {
                    let sb = match &op.kind {
                        OpKind::Copy(src) | OpKind::Move(src) => slice_bits[*src],
                        OpKind::SliceView { ptr, .. } => slice_bits[*ptr],
                        OpKind::BorrowView {
                            root: Root::Value(v),
                            path,
                            mutable: true,
                        } => match path.as_slice() {
                            [] if arr_bits[*v] != 0 => arr_bits[*v],
                            [Proj::Subslice { .. }] if arr_bits[*v] != 0 => arr_bits[*v],
                            [Proj::Deref] | [Proj::Deref, Proj::Subslice { .. }] => slice_bits[*v],
                            _ => 0,
                        },
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            path,
                            mutable: true,
                        } if matches!(path.as_slice(), [Proj::Subslice { .. }]) => {
                            cell_arr_bits[*c]
                        }
                        OpKind::RawView {
                            root: Root::Value(v),
                            path,
                            mutable: true,
                        } if matches!(
                            path.as_slice(),
                            [Proj::Deref] | [Proj::Deref, Proj::Subslice { .. }]
                        ) =>
                        {
                            slice_bits[*v]
                        }
                        OpKind::Cast {
                            kind:
                                CastKind::PointerCoercion
                                | CastKind::PtrToPtr
                                | CastKind::Subtype
                                | CastKind::Transmute,
                            v,
                            ..
                        } => slice_bits[*v],
                        _ => 0,
                    };
                    if matches!(sb, 8 | 16 | 32)
                        && pointee_container_modular_bits(table, res_ty) == sb
                    {
                        slice_bits[res] = sb;
                        grew = true;
                    }
                }

                if ptr_bits[res] == 0 {
                    let pb = match &op.kind {
                        OpKind::Copy(src) | OpKind::Move(src) => ptr_bits[*src],
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l,
                            ..
                        } => ptr_bits[*l],
                        OpKind::Intrinsic { name, args, .. }
                            if !args.is_empty()
                                && matches!(
                                    interns.str(*name),
                                    Some("offset" | "arith_offset")
                                ) =>
                        {
                            ptr_bits[args[0]]
                        }
                        OpKind::BorrowView {
                            root,
                            path,
                            mutable: true,
                        } => match (root, path.as_slice()) {
                            (Root::Value(v), [Proj::Index(_) | Proj::ConstantIndex { .. }]) => {
                                arr_bits[*v]
                            }
                            (Root::Cell(c), [Proj::Index(_) | Proj::ConstantIndex { .. }]) => {
                                cell_arr_bits[*c]
                            }
                            (
                                Root::Value(v),
                                [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }],
                            ) => slice_bits[*v],
                            (Root::Value(v), [Proj::Deref]) => ptr_bits[*v],
                            _ => 0,
                        },
                        OpKind::RawView {
                            root: Root::Value(v),
                            path,
                            mutable: true,
                        } => match path.as_slice() {
                            [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }] => {
                                slice_bits[*v]
                            }
                            [Proj::Deref] => ptr_bits[*v],
                            _ => 0,
                        },
                        OpKind::Cast {
                            kind:
                                CastKind::PointerCoercion
                                | CastKind::PtrToPtr
                                | CastKind::Subtype
                                | CastKind::Transmute,
                            v,
                            ..
                        } => {
                            if ptr_bits[*v] != 0 {
                                ptr_bits[*v]
                            } else {
                                slice_bits[*v]
                            }
                        }
                        _ => 0,
                    };
                    if matches!(pb, 8 | 16 | 32) && pointee_scalar_modular_bits(table, res_ty) == pb
                    {
                        ptr_bits[res] = pb;
                        grew = true;
                    }
                }
            }
        }
        if !grew {
            break;
        }
    }

    ptr_bits
}

/// Marks `&mut u32` element pointers derived from `NativeVec<u32>` (`NativeVecAsMutSlice` /
/// `NativeVecAsMutPtr` on `Uint32Array`-backed `Vec<T, Global>`) in `ta_write_ptrs`.
fn collect_native_vec_u32_write_ptrs(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    smi_arr_vec_types: Option<&BTreeSet<TypeId>>,
    ta_write_ptrs: &mut IndexVec<ValueId, bool>,
) {
    use mires_object::item::StandardOperation;
    use mires_object::jir::semantic::CallSemantic;

    let n = func.values.len();
    let mut nv_u32_slice = IndexVec::from_elem(false, n);
    let mut has_slice = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            if let OpKind::NativeVec(nv) = &op.kind {
                if matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                ) && matches!(
                    nv.meta.storage,
                    mires_jir_ssa::repr::NativeVecStorage::TypedArray(
                        mires_jir_ssa::repr::TypedArrayKind::U32
                    )
                ) {
                    nv_u32_slice[res] = true;
                    has_slice = true;
                }
                continue;
            }
            let OpKind::Call {
                args,
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::NativeVecAsMutSlice
                        | StandardOperation::NativeVecAsMutPtr,
                    ),
                ..
            } = &op.kind
            else {
                continue;
            };
            if smi_arr_vec_types.is_some_and(|set| {
                !set.is_empty()
                    && args
                        .first()
                        .and_then(|&a0| table.pointee(func.values[a0].ty))
                        .is_none_or(|vty| set.contains(&table.peeled(vty)))
            }) {
                continue;
            }
            let Some(pointee) = table.pointee(func.values[res].ty) else {
                continue;
            };
            let elem = match table.get(table.peeled(pointee)).map(|d| &d.kind) {
                Some(TypeKind::Slice(e)) => *e,
                _ => pointee,
            };
            if crate::analysis::heap::native_vec_ta_kind(table, interns, elem) == Some(4) {
                nv_u32_slice[res] = true;
                has_slice = true;
            }
        }
    }
    if !has_slice {
        return;
    }
    loop {
        let mut grew = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if nv_u32_slice[res] {
                    continue;
                }
                let src_ok = match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) => nv_u32_slice[*src],
                    OpKind::SliceView { ptr, .. } => nv_u32_slice[*ptr],
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        mutable: true,
                    } if matches!(path.as_slice(), [Proj::Deref]) => nv_u32_slice[*v],
                    _ => false,
                };
                if src_ok {
                    nv_u32_slice[res] = true;
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }

    if ta_write_ptrs.is_empty() {
        *ta_write_ptrs = IndexVec::from_elem(false, n);
    }
    let mut added = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            if ta_write_ptrs[res] {
                continue;
            }
            if let OpKind::BorrowView {
                root: Root::Value(v),
                path,
                mutable: true,
            } = &op.kind
            {
                if nv_u32_slice[*v]
                    && matches!(
                        path.as_slice(),
                        [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }]
                    )
                {
                    ta_write_ptrs[res] = true;
                    added = true;
                }
            }
        }
    }
    if added {
        loop {
            let mut grew = false;
            for block in &func.blocks {
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    if ta_write_ptrs[res] {
                        continue;
                    }
                    if let OpKind::Copy(src) | OpKind::Move(src) = &op.kind {
                        if ta_write_ptrs[*src] {
                            ta_write_ptrs[res] = true;
                            grew = true;
                        }
                    }
                }
            }
            if !grew {
                break;
            }
        }
    }
}

/// Computes `const_u32` (for `<= 32`-bit unsigned scalar constants) and `SmiI31` (values provably
/// in `[0, 0x7fff_ffff]`, initialized from `range_smi_i31` plus fast local forward propagation).
fn compute_smi_i31_and_consts(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    carried_pairs: &BTreeMap<ValueId, CarriedPair>,
    range_smi_i31: &BTreeSet<ValueId>,
) -> (IndexVec<ValueId, Option<u32>>, IndexVec<ValueId, bool>) {
    let n = func.values.len();
    let mut const_u32: IndexVec<ValueId, Option<u32>> = IndexVec::from_elem(None, n);
    let mut smi_i31: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n);

    for &v in range_smi_i31 {
        if let Some(slot) = smi_i31.get_mut(v) {
            if !carried_pairs.contains_key(&v) && is_u32_num(table, func.values[v].ty) {
                *slot = true;
            }
        }
    }

    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(result) = op.result else { continue };
            if let OpKind::Const(ConstTree::Scalar { bits, .. }) = &op.kind {
                let ty = func.values[result].ty;
                if table.int_repr(ty) == IntRepr::Number {
                    if let Some((false, width)) = table.int_info(ty) {
                        let v = if width < 32 {
                            (*bits as u32) & ((1u32 << width) - 1)
                        } else {
                            *bits as u32
                        };
                        const_u32[result] = Some(v);
                        if v <= 0x7fff_ffff {
                            smi_i31[result] = true;
                        }
                    }
                }
            }
        }
    }

    loop {
        let mut grew = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(result) = op.result else { continue };
                if smi_i31[result] || carried_pairs.contains_key(&result) {
                    continue;
                }
                let result_ty = func.values[result].ty;
                if !is_u32_num(table, result_ty) {
                    continue;
                }
                let is_i31 = match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        smi_i31.get(*src).copied().unwrap_or(false)
                    }
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: src,
                        from,
                        ..
                    } => {
                        value::is_bool(table, *from)
                            || (table.int_repr(*from) == IntRepr::Number
                                && table.int_info(*from).is_some_and(|(s, b)| !s && b < 32))
                            || (is_u32_num(table, *from)
                                && smi_i31.get(*src).copied().unwrap_or(false))
                    }
                    OpKind::Binary { op: bin, l, r, ty } if is_u32_num(table, *ty) => match bin {
                        BinaryOp::BitAnd => {
                            smi_i31.get(*l).copied().unwrap_or(false)
                                || smi_i31.get(*r).copied().unwrap_or(false)
                        }
                        BinaryOp::BitOr | BinaryOp::BitXor => {
                            smi_i31.get(*l).copied().unwrap_or(false)
                                && smi_i31.get(*r).copied().unwrap_or(false)
                        }
                        BinaryOp::Shr | BinaryOp::ShrUnchecked => const_u32
                            .get(*r)
                            .copied()
                            .flatten()
                            .is_some_and(|k| (k & 31) >= 1),
                        BinaryOp::Div => {
                            const_u32.get(*r).copied().flatten().is_some_and(|c| c >= 2)
                        }
                        BinaryOp::Rem => const_u32
                            .get(*r)
                            .copied()
                            .flatten()
                            .is_some_and(|c| (1..=0x8000_0000).contains(&c)),
                        _ => false,
                    },
                    OpKind::Intrinsic { name, .. } => interns.str(*name).is_some_and(|iname| {
                        matches!(
                            iname,
                            "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" | "ctpop"
                        )
                    }),
                    _ => false,
                };
                if is_i31 {
                    smi_i31[result] = true;
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }

    (const_u32, smi_i31)
}

/// Computes blocks that are targets of at least one CFG backedge using an explicit iterative DFS
/// (stack-safe on deeply nested CFGs).
fn compute_loop_headers(func: &Func) -> Vec<bool> {
    let nb = func.blocks.len();
    let mut headers = vec![false; nb];
    if nb == 0 {
        return headers;
    }
    let mut visited = vec![false; nb];
    let mut on_stack = vec![false; nb];
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(nb.min(64));
    visited[0] = true;
    on_stack[0] = true;
    stack.push((0, 0));

    while let Some((b, edge_idx)) = stack.last_mut() {
        let cur = *b;
        let edges = func.blocks[RBlockId(cur as u32)].term.edges();
        let next_target = edges.get(*edge_idx).map(|(t, _)| t.0 as usize);
        if let Some(t) = next_target {
            *edge_idx += 1;
            if t < nb {
                if on_stack[t] {
                    headers[t] = true;
                } else if !visited[t] {
                    visited[t] = true;
                    on_stack[t] = true;
                    stack.push((t, 0));
                }
            }
        } else {
            on_stack[cur] = false;
            stack.pop();
        }
    }
    headers
}

struct Word32Ctx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: &'a Interns,
    defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    smi_u32_fields: &'a BTreeSet<(TypeId, u32)>,
    smi_ptr_values: &'a IndexVec<ValueId, bool>,
    ta_write_ptrs: &'a IndexVec<ValueId, bool>,
    const_u32: &'a IndexVec<ValueId, Option<u32>>,
    smi_i31: &'a IndexVec<ValueId, bool>,
    i64_pair_values: &'a IndexVec<ValueId, bool>,
}

impl Word32Ctx<'_> {
    #[inline]
    fn is_pow2_ge2_const(&self, v: ValueId) -> bool {
        self.const_u32
            .get(v)
            .copied()
            .flatten()
            .is_some_and(|c| c >= 2 && c.is_power_of_two())
    }

    #[inline]
    fn is_const_u32(&self, v: ValueId) -> bool {
        self.const_u32.get(v).copied().flatten().is_some()
    }

    /// Returns `true` when `op`'s use of `u` operates soundly and with zero extra `>>> 0` / `| 0`
    /// coercion on a `Word32` (signed `Int32`) operand given the current `word32` membership set.
    fn op_use_is_word32_native(
        &self,
        op: &Op,
        u: ValueId,
        word32: &IndexVec<ValueId, bool>,
    ) -> bool {
        let table = self.table;
        let in_w32 = |v: ValueId| word32.get(v).copied().unwrap_or(false);
        let in_w32_or_i31 = |v: ValueId| in_w32(v) || self.smi_i31.get(v).copied().unwrap_or(false);
        match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => op.result.is_some_and(in_w32_or_i31),
            OpKind::Binary { op: bin, l, r, ty } => match bin {
                BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor
                | BinaryOp::Add
                | BinaryOp::AddUnchecked
                | BinaryOp::Sub
                | BinaryOp::SubUnchecked
                | BinaryOp::Mul
                | BinaryOp::MulUnchecked => is_32_num(table, *ty),
                BinaryOp::Shl | BinaryOp::ShlUnchecked | BinaryOp::Shr | BinaryOp::ShrUnchecked => {
                    (u != *l || is_32_num(table, *ty))
                        && (u != *r || table.int_repr(*ty) == IntRepr::Number)
                }
                BinaryOp::Div | BinaryOp::Rem => {
                    is_u32_num(table, *ty) && u == *l && u != *r && self.is_pow2_ge2_const(*r)
                }
                BinaryOp::Eq | BinaryOp::Ne => {
                    if !is_u32_num(table, *ty) {
                        return false;
                    }
                    let other = if u == *l { *r } else { *l };
                    in_w32_or_i31(other) || self.is_const_u32(other)
                }
                _ => false,
            },
            OpKind::Unary {
                op: UnaryOp::Not | UnaryOp::Neg,
                ty,
                ..
            } => is_32_num(table, *ty),
            OpKind::Cast {
                kind: CastKind::IntToInt,
                to,
                ..
            } => {
                if table.int_repr(*to) == IntRepr::Number {
                    if table
                        .int_info(*to)
                        .is_some_and(|(s, bits)| (s && bits <= 32) || (!s && bits < 32))
                    {
                        true
                    } else if table.int_info(*to) == Some((false, 32)) {
                        op.result.is_some_and(in_w32_or_i31)
                    } else {
                        false
                    }
                } else {
                    // Widening `u32 -> i64/u64` into an `i64_pair` uses `(lo | 0, 0)` directly.
                    op.result
                        .is_some_and(|res| self.i64_pair_values.get(res).copied().unwrap_or(false))
                }
            }
            OpKind::Aggregate {
                ty,
                variant: 0,
                active_field: None,
                fields,
            } => {
                let st = table.peeled(*ty);
                fields
                    .iter()
                    .enumerate()
                    .all(|(fi, f)| *f != u || self.smi_u32_fields.contains(&(st, fi as u32)))
            }
            OpKind::SetField {
                base,
                variant: None,
                field,
                v,
            } => {
                *v == u
                    && *base != u
                    && self
                        .smi_u32_fields
                        .contains(&(table.peeled(self.func.values[*base].ty), *field))
            }
            OpKind::StoreThrough { ptr, v } => {
                *v == u
                    && *ptr != u
                    && (self.smi_ptr_values.get(*ptr).copied().unwrap_or(false)
                        || self.ta_write_ptrs.get(*ptr).copied().unwrap_or(false))
            }
            OpKind::Intrinsic { name, args, .. } => self.interns.str(*name).is_some_and(|iname| {
                let arg0_ty = args.first().map(|a| self.func.values[*a].ty);
                match iname {
                    "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "unchecked_add"
                    | "unchecked_sub" | "unchecked_mul" | "disjoint_bitor" | "rotate_left"
                    | "rotate_right" | "bswap" | "bitreverse" | "ctlz" | "ctlz_nonzero"
                    | "cttz" | "cttz_nonzero" | "ctpop" => {
                        arg0_ty.is_some_and(|t| is_32_num(table, t))
                    }
                    "unchecked_shl" | "unchecked_shr" => {
                        let lhs_ok = args.first() != Some(&u)
                            || arg0_ty.is_some_and(|t| is_32_num(table, t));
                        let rhs_ok = args.get(1) != Some(&u)
                            || arg0_ty.is_some_and(|t| table.int_repr(t) == IntRepr::Number);
                        lhs_ok && rhs_ok
                    }
                    _ => false,
                }
            }),
            _ => false,
        }
    }

    /// Checks whether `v` is defined by `OpKind::Copy(src) | OpKind::Move(src)` or an identity
    /// `u32 <-> usize` `IntToInt` cast, returning its source `ValueId`.
    fn copy_like_source(&self, v: ValueId) -> Option<ValueId> {
        let (bi, oi) = self.defs.get(v).copied().flatten()?;
        let op = self.func.blocks[RBlockId(bi)].op(oi as usize)?;
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => Some(*src),
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: src,
                from,
                ..
            } if is_u32_num(self.table, *from) => Some(*src),
            _ => None,
        }
    }
}

/// Computes the unified per-value [`U32Repr`] (`Uint32` / `SmiI31` / `Word32`) and local
/// `[u32; N]` TypedArray provenance (`ta_write_ptrs` and non-escaping `Int32Array` promotion).
#[expect(
    clippy::too_many_lines,
    reason = "unified SmiI31 + Rule 1 zero-coercion Word32 + Rule 2 cost-aware Word32 fixpoints"
)]
pub(in super::super) fn compute_u32_reprs(inputs: &U32ReprInputs<'_>) -> U32ReprAnalysis {
    let func = inputs.func;
    let table = inputs.table;
    let interns = inputs.interns;
    let n = func.values.len();
    if n == 0 {
        return U32ReprAnalysis::default();
    }

    // 1. Local `[u32; N]` TypedArray provenance & non-escaping `Int32Array` promotion,
    //    plus `NativeVec<u32>` mutable slice element pointers (always backed by `Uint32Array`).
    let mut local_ta = if inputs.optimized {
        collect_local_u32_typed_arrays(func, table, interns)
    } else {
        LocalU32TypedArrays::default()
    };
    if inputs.optimized && inputs.native_vec_enabled {
        collect_native_vec_u32_write_ptrs(
            func,
            table,
            interns,
            inputs.smi_arr_vec_types,
            &mut local_ta.ta_write_ptrs,
        );
    }
    if inputs.optimized {
        let mut ta_write_bits = collect_modular_ta_write_bits(
            func,
            table,
            interns,
            inputs.native_vec_enabled,
            inputs.smi_arr_vec_types,
        );
        for (v, &is_u32_ta) in local_ta.ta_write_ptrs.iter_enumerated() {
            if is_u32_ta && ta_write_bits[v] == 0 {
                ta_write_bits[v] = 32;
            }
        }
        local_ta.ta_write_bits = ta_write_bits;
    }

    // 2. `smi_u32_fields` pointer tracking.
    let mut smi_ptr_values = IndexVec::from_elem(false, n);
    if !inputs.smi_u32_fields.is_empty() {
        for block in &func.blocks {
            for op in block.all_ops() {
                let (
                    Some(res),
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. },
                ) = (op.result, &op.kind)
                else {
                    continue;
                };
                if let Some(pair) =
                    crate::analysis::heap::view_final_struct_field(func, table, root, path)
                {
                    if inputs.smi_u32_fields.contains(&pair) {
                        smi_ptr_values[res] = true;
                    }
                }
            }
        }
    }

    // 3. `SmiI31` (`[0, 0x7fff_ffff]`) — highest priority: 0 `>>> 0` at def AND 0 `>>> 0` at all sinks.
    let (const_u32, smi_i31) = compute_smi_i31_and_consts(
        func,
        table,
        interns,
        inputs.carried_pairs,
        inputs.range_smi_i31,
    );

    // 4. Identify eligible `Word32` producers (all non-`SmiI31`, non-`Const`, non-`CarriedPair`
    //    `u32`/`usize` defs that can emit signed `Int32` directly).
    let mut eligible = IndexVec::from_elem(false, n);
    let mut signed_load_source = IndexVec::from_elem(false, n);
    let mut is_block_param = IndexVec::from_elem(false, n);
    let mut has_any_eligible = false;

    for (block_id, block) in func.blocks.iter_enumerated() {
        if block_id.0 > 0 {
            for &param in &block.params {
                if !smi_i31[param]
                    && !inputs.carried_pairs.contains_key(&param)
                    && is_u32_num(table, func.values[param].ty)
                {
                    eligible[param] = true;
                    is_block_param[param] = true;
                    has_any_eligible = true;
                }
            }
        }
        for op in block.all_ops() {
            let Some(result) = op.result else { continue };
            if smi_i31[result]
                || inputs.carried_pairs.contains_key(&result)
                || !is_u32_num(table, func.values[result].ty)
            {
                continue;
            }
            if matches!(
                inputs.fused_be_bytes.get(&result),
                Some(FusedBeBytesRole::FromBe32 { .. })
            ) {
                eligible[result] = true;
                signed_load_source[result] = true;
                has_any_eligible = true;
                continue;
            }
            let (ok, is_signed_load) = match &op.kind {
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    let base_ty = table.peeled(func.values[*base].ty);
                    let is_smi = inputs.smi_u32_fields.contains(&(base_ty, *field));
                    (is_smi, is_smi)
                }
                OpKind::Deref(ptr) => {
                    let is_smi = smi_ptr_values.get(*ptr).copied().unwrap_or(false)
                        || local_ta.i32_elem_ptrs.get(*ptr).copied().unwrap_or(false);
                    (is_smi, is_smi)
                }
                OpKind::Binary { op: bin, .. } => (
                    matches!(
                        bin,
                        BinaryOp::BitAnd
                            | BinaryOp::BitOr
                            | BinaryOp::BitXor
                            | BinaryOp::Shl
                            | BinaryOp::ShlUnchecked
                            | BinaryOp::Shr
                            | BinaryOp::ShrUnchecked
                            | BinaryOp::Add
                            | BinaryOp::AddUnchecked
                            | BinaryOp::Sub
                            | BinaryOp::SubUnchecked
                            | BinaryOp::Mul
                            | BinaryOp::MulUnchecked
                    ),
                    false,
                ),
                OpKind::Unary {
                    op: UnaryOp::Not | UnaryOp::Neg,
                    ..
                } => (true, false),
                OpKind::Intrinsic { name, .. } => (
                    interns.str(*name).is_some_and(|iname| {
                        matches!(
                            iname,
                            "wrapping_add"
                                | "wrapping_sub"
                                | "wrapping_mul"
                                | "unchecked_add"
                                | "unchecked_sub"
                                | "unchecked_mul"
                                | "unchecked_shl"
                                | "unchecked_shr"
                                | "disjoint_bitor"
                                | "rotate_left"
                                | "rotate_right"
                                | "bswap"
                                | "bitreverse"
                        )
                    }),
                    false,
                ),
                OpKind::Copy(_) | OpKind::Move(_) => (true, false),
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: src,
                    from,
                    ..
                } => {
                    let inherently_signed = is_signed_int_le32(table, *from)
                        || inputs.i64_pair_values.get(*src).copied().unwrap_or(false)
                        || inputs.i128_limb_values.get(*src).copied().unwrap_or(false);
                    (true, inherently_signed)
                }
                _ => (false, false),
            };
            if ok {
                eligible[result] = true;
                if is_signed_load {
                    signed_load_source[result] = true;
                }
                has_any_eligible = true;
            }
        }
    }

    let mut reprs = IndexVec::from_elem(U32Repr::Uint32, n);
    for (v, &is_i31) in smi_i31.iter_enumerated() {
        if is_i31 && is_u32_num(table, func.values[v].ty) {
            reprs[v] = U32Repr::SmiI31;
        }
    }
    if !has_any_eligible {
        return U32ReprAnalysis { reprs, local_ta };
    }

    let mut incoming: Vec<Vec<&[ValueId]>> = vec![Vec::new(); func.blocks.len()];
    for block in &func.blocks {
        for (target, args) in block.term.edges() {
            if let Some(slot) = incoming.get_mut(target.0 as usize) {
                slot.push(args);
            }
        }
    }

    let ctx = Word32Ctx {
        func,
        table,
        interns,
        defs: inputs.defs,
        smi_u32_fields: inputs.smi_u32_fields,
        smi_ptr_values: &smi_ptr_values,
        ta_write_ptrs: &local_ta.ta_write_ptrs,
        const_u32: &const_u32,
        smi_i31: &smi_i31,
        i64_pair_values: inputs.i64_pair_values,
    };

    // 5. Rule 1 — Greatest fixpoint for zero-coercion `Word32` values (every consumer is
    //    `Word32`-native, so staying `Word32` adds 0 `>>> 0` anywhere!).
    let mut rule1 = eligible.clone();
    for block in &func.blocks {
        match &block.term {
            RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                if let Some(slot) = rule1.get_mut(*v) {
                    *slot = false;
                }
            }
            RTerm::Switch { scrut, cases, .. } if cases.len() != 1 => {
                if let Some(slot) = rule1.get_mut(*scrut) {
                    *slot = false;
                }
            }
            _ => {}
        }
    }

    loop {
        let mut removed = false;
        // Producer constraints:
        // - Copy/Move/u32<->usize Cast stays `Word32` iff its source is `Word32`.
        // - Non-entry BlockParam stays `Word32` iff at least one incoming edge is `Word32` or a
        //   high-bit constant (avoiding pointless `| 0` conversions on `Uint32`-only diamond phis).
        for (block_id, block) in func.blocks.iter_enumerated() {
            if block_id.0 > 0 {
                let preds = &incoming[block_id.0 as usize];
                for (pos, &param) in block.params.iter().enumerate() {
                    if !rule1[param] {
                        continue;
                    }
                    let has_w32_in = preds.iter().any(|args| {
                        args.get(pos).is_some_and(|&arg| {
                            rule1.get(arg).copied().unwrap_or(false)
                                || const_u32
                                    .get(arg)
                                    .copied()
                                    .flatten()
                                    .is_some_and(|c| c >= 0x8000_0000)
                        })
                    });
                    if !has_w32_in {
                        rule1[param] = false;
                        removed = true;
                    }
                }
            }
            for op in block.all_ops() {
                let Some(result) = op.result else { continue };
                if !rule1[result] {
                    continue;
                }
                if let Some(src) = ctx.copy_like_source(result) {
                    if !rule1.get(src).copied().unwrap_or(false) {
                        rule1[result] = false;
                        removed = true;
                    }
                }
            }
        }
        // Consumer constraints:
        for block in &func.blocks {
            for (target, args) in block.term.edges() {
                let params = &func.blocks[target].params;
                for (pos, &arg) in args.iter().enumerate() {
                    if !rule1.get(arg).copied().unwrap_or(false) {
                        continue;
                    }
                    let param_ok = params.get(pos).is_some_and(|&p| {
                        rule1.get(p).copied().unwrap_or(false)
                            || smi_i31.get(p).copied().unwrap_or(false)
                    });
                    if !param_ok {
                        rule1[arg] = false;
                        removed = true;
                    }
                }
            }
            for op in block.all_ops() {
                op.kind.for_each_use(|u| {
                    if !rule1.get(u).copied().unwrap_or(false) {
                        return;
                    }
                    if !ctx.op_use_is_word32_native(op, u, &rule1) {
                        rule1[u] = false;
                        removed = true;
                    }
                });
            }
        }
        if !removed {
            break;
        }
    }

    let mut word32 = rule1;

    // 6. Rule 2 (optimized builds only) — Cost-aware promotion for loop-carried `BlockParam`s,
    //    inherently signed loads (`smi_u32_fields` / local `Int32Array` / `i32`/`i64` truncs),
    //    and multi-use `Word32` arithmetic ops that have an occasional unsigned comparison sink
    //    (e.g. `while (j >>> 0 < 15)`), while keeping Rule 3 straight-line single-sink ops
    //    (`c.max - c.position < 259`) as canonical `Uint32`.
    if inputs.optimized {
        let loop_headers = compute_loop_headers(func);
        let mut param_is_loop_header = IndexVec::from_elem(false, n);
        for (bi, block) in func.blocks.iter_enumerated() {
            if loop_headers[bi.0 as usize] {
                for &p in &block.params {
                    if is_block_param[p] {
                        param_is_loop_header[p] = true;
                    }
                }
            }
        }

        for _ in 0..8 {
            let mut w32_uses = IndexVec::from_elem(0u32, n);
            let mut u32_uses = IndexVec::from_elem(0u32, n);

            for block in &func.blocks {
                match &block.term {
                    RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                        if eligible[*v] {
                            u32_uses[*v] = u32_uses[*v].saturating_add(1);
                        }
                    }
                    RTerm::Switch { scrut, cases, .. } if eligible[*scrut] => {
                        if cases.len() == 1 {
                            w32_uses[*scrut] = w32_uses[*scrut].saturating_add(1);
                        } else {
                            u32_uses[*scrut] = u32_uses[*scrut].saturating_add(1);
                        }
                    }
                    _ => {}
                }
                for (target, args) in block.term.edges() {
                    let params = &func.blocks[target].params;
                    for (pos, &arg) in args.iter().enumerate() {
                        if !eligible[arg] {
                            continue;
                        }
                        let dst_is_w32 = params.get(pos).is_some_and(|&p| {
                            word32.get(p).copied().unwrap_or(false)
                                || smi_i31.get(p).copied().unwrap_or(false)
                        });
                        if dst_is_w32 {
                            w32_uses[arg] = w32_uses[arg].saturating_add(1);
                        } else {
                            u32_uses[arg] = u32_uses[arg].saturating_add(1);
                        }
                    }
                }
                for op in block.all_ops() {
                    op.kind.for_each_use(|u| {
                        if !eligible[u] {
                            return;
                        }
                        if ctx.op_use_is_word32_native(op, u, &word32) {
                            w32_uses[u] = w32_uses[u].saturating_add(1);
                        } else {
                            u32_uses[u] = u32_uses[u].saturating_add(1);
                        }
                    });
                }
            }

            let mut promoted = false;
            for v in (0..n).map(|i| ValueId(i as u32)) {
                if !eligible[v] || word32[v] {
                    continue;
                }
                let w = w32_uses[v];
                let u = u32_uses[v];
                if w == 0 {
                    // Rule 3: straight-line single-sink unsigned ops stay canonical `Uint32`.
                    continue;
                }
                if let Some(src) = ctx.copy_like_source(v) {
                    if word32.get(src).copied().unwrap_or(false) && u == 0 {
                        word32[v] = true;
                        promoted = true;
                    }
                    continue;
                }
                if is_block_param[v] {
                    if !param_is_loop_header[v] {
                        continue;
                    }
                    // Require at least one incoming edge from an eligible `Word32` producer (e.g.
                    // loop backedge) so we never convert read-only `Uint32` loop invariants.
                    let block_idx = func
                        .blocks
                        .iter_enumerated()
                        .find_map(|(bi, b)| b.params.contains(&v).then_some(bi.0 as usize));
                    let Some(bi) = block_idx else { continue };
                    let pos = func.blocks[RBlockId(bi as u32)]
                        .params
                        .iter()
                        .position(|&p| p == v)
                        .expect("param found above");
                    let has_eligible_in = incoming[bi].iter().any(|args| {
                        args.get(pos)
                            .is_some_and(|&arg| arg != v && (word32[arg] || eligible[arg]))
                    });
                    if has_eligible_in && (u <= 1 || w >= u.saturating_mul(2)) {
                        word32[v] = true;
                        promoted = true;
                    }
                    continue;
                }
                let benefit = if signed_load_source[v] {
                    // Load is already signed `Int32`: skipping `>>> 0` on load wins whenever
                    // `u <= 1` or `w >= 2 * u`.
                    u <= 1 || w >= u.saturating_mul(2)
                } else {
                    // Arithmetic/bitwise op: promote if all sinks are now `Word32`-native (`u == 0`,
                    // e.g. feeding a promoted loop header) or majority `Word32` (`w >= 2 * u`).
                    u == 0 || w >= u.saturating_mul(2)
                };
                if benefit {
                    word32[v] = true;
                    promoted = true;
                }
            }
            if !promoted {
                break;
            }
        }
    }

    for (v, &is_w32) in word32.iter_enumerated() {
        if is_w32 {
            reprs[v] = U32Repr::Word32;
        }
    }

    U32ReprAnalysis { reprs, local_ta }
}

/// Test-only helper mirroring the legacy `int32_only_values` signature against [`compute_u32_reprs`].
#[cfg(test)]
pub(in super::super) fn int32_only_values(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    carried_pairs: &BTreeMap<ValueId, CarriedPair>,
    optimized: bool,
) -> IndexVec<ValueId, bool> {
    let n = func.values.len();
    let mut defs = IndexVec::from_elem(None, n);
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            if let Some(res) = op.result {
                defs[res] = Some((bi.0, oi as u32));
            }
        }
    }
    let empty_smi = BTreeSet::new();
    let empty_range = BTreeSet::new();
    let empty_i64 = IndexVec::from_elem(false, n);
    let empty_i128 = IndexVec::from_elem(false, n);
    let empty_fused = BTreeMap::new();
    let analysis = compute_u32_reprs(&U32ReprInputs {
        func,
        table,
        interns,
        defs: &defs,
        carried_pairs,
        smi_u32_fields: &empty_smi,
        range_smi_i31: &empty_range,
        i64_pair_values: &empty_i64,
        i128_limb_values: &empty_i128,
        fused_be_bytes: &empty_fused,
        native_vec_enabled: false,
        smi_arr_vec_types: None,
        optimized,
    });
    analysis.reprs.iter().map(|r| r.uses_i32_wrap()).collect()
}
