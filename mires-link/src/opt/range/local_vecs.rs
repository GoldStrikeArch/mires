//! Element upper-bound inference for local non-escaping `Vec`s (`LocalBoundedVec`).

use std::collections::{BTreeMap, BTreeSet};

use crate::analysis::heap::global_vec_elem_ty;
use crate::jir::repr::{CellId, Func, OpKind, Proj, RAssertMessage, RBlockId, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::TypeTable;

use super::super::cfg::mask;
use super::super::witness::LocalVecRoot;
use super::{width_max, Analysis, Bound, LocalBoundedVecFact, LocalElemBound, Rel};

/// How a candidate local `Vec` root was initialized.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VecInit {
    /// Constructed empty (`Vec::new` / `with_capacity`), so no pre-existing zero elements exist.
    Empty,
    /// Constructed zero-filled (`vec![0; n]`) in `block`, requiring `len >= 1` for `< len`.
    ZeroedAt(RBlockId),
}

/// Lifecycle state of a tracked local `Vec` root.
enum VecRootState {
    /// Non-escaping candidate initialized via `init`, accumulating every observed element write.
    Tracked {
        init: VecInit,
        writes: Vec<LocalVecWrite>,
    },
    /// Disqualified from element-bound inference (escaped, non-unsigned, multi-stored, etc.).
    Disqualified,
}

/// Mutually exclusive provenance role of an SSA value derived from a tracked local `Vec` root.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VecValueRole {
    /// Direct borrow of the `Vec` (`&v` / `&mut v`).
    RootBorrow(LocalVecRoot),
    /// Slice view (`&[T]` / `&mut [T]`) derived from the `Vec`.
    Slice(LocalVecRoot),
    /// Element reference (`&T` / `&mut T`) indexed from the `Vec` or its slice.
    ElemRef(LocalVecRoot),
    /// Plain scalar element loaded via `Deref` of an [`Self::ElemRef`].
    LoadedElem(LocalVecRoot),
}

impl VecValueRole {
    /// Owning root if this value aliases the `Vec`'s storage (escaping it disqualifies the root);
    /// `None` for plain copied scalar [`Self::LoadedElem`] values.
    const fn aliasing_root(self) -> Option<LocalVecRoot> {
        match self {
            Self::RootBorrow(r) | Self::Slice(r) | Self::ElemRef(r) => Some(r),
            Self::LoadedElem(_) => None,
        }
    }
}

/// Tracks candidate local `Vec<u32|usize|u16|u8, Global>` roots and derived value roles.
#[derive(Default)]
struct LocalVecTracker {
    roots: BTreeMap<LocalVecRoot, VecRootState>,
    roles: BTreeMap<ValueId, VecValueRole>,
}

#[derive(Clone, Copy)]
struct LocalVecWrite {
    block: RBlockId,
    op_idx: usize,
    val: ValueId,
}

impl LocalVecTracker {
    fn is_disqualified(&self, root: LocalVecRoot) -> bool {
        matches!(self.roots.get(&root), Some(VecRootState::Disqualified))
    }

    fn is_tracked(&self, root: LocalVecRoot) -> bool {
        matches!(self.roots.get(&root), Some(VecRootState::Tracked { .. }))
    }

    fn track(&mut self, root: LocalVecRoot, init: VecInit) {
        self.roots.insert(
            root,
            VecRootState::Tracked {
                init,
                writes: Vec::new(),
            },
        );
    }

    fn disqualify(&mut self, root: LocalVecRoot) {
        self.roots.insert(root, VecRootState::Disqualified);
    }

    fn record_write(&mut self, root: LocalVecRoot, write: LocalVecWrite) {
        if let Some(VecRootState::Tracked { writes, .. }) = self.roots.get_mut(&root) {
            writes.push(write);
        }
    }

    fn role(&self, v: ValueId) -> Option<VecValueRole> {
        self.roles.get(&v).copied()
    }

    fn loaded_root(&self, v: ValueId) -> Option<LocalVecRoot> {
        match self.role(v) {
            Some(VecValueRole::LoadedElem(r)) => Some(r),
            _ => None,
        }
    }

    fn disqualify_value(&mut self, v: ValueId) {
        if self.is_tracked(LocalVecRoot::Value(v)) {
            self.disqualify(LocalVecRoot::Value(v));
        }
        if let Some(r) = self.role(v).and_then(VecValueRole::aliasing_root) {
            self.disqualify(r);
        }
    }
}

struct LocalVecProveCx<'a> {
    analysis: &'a Analysis,
    func: &'a Func,
    table: &'a TypeTable,
    tracker: &'a LocalVecTracker,
    proven: &'a BTreeMap<LocalVecRoot, (ValueId, LocalElemBound)>,
}

impl LocalVecProveCx<'_> {
    fn write_satisfies(
        &self,
        self_root: LocalVecRoot,
        write: LocalVecWrite,
        len_c: ValueId,
        bound: LocalElemBound,
    ) -> bool {
        let cv = self.analysis.canon(write.val);
        if self.value_satisfies(self_root, write.block, write.op_idx, cv, len_c, bound) {
            return true;
        }
        if let Some(OpKind::Cast {
            kind: CastKind::IntToInt,
            v: src,
            from,
            to,
        }) = self.analysis.def_kind(self.func, cv)
        {
            if matches!(
                (self.table.int_info(*from), self.table.int_info(*to)),
                (Some((false, _)), Some((false, _)))
            ) {
                return self.value_satisfies(
                    self_root,
                    write.block,
                    write.op_idx,
                    *src,
                    len_c,
                    bound,
                );
            }
        }
        false
    }

    fn value_satisfies(
        &self,
        self_root: LocalVecRoot,
        block: RBlockId,
        op_idx: usize,
        inner: ValueId,
        len_c: ValueId,
        bound: LocalElemBound,
    ) -> bool {
        let ic = self.analysis.canon(inner);
        // Co-inductive: copying from the same vec preserves its bound!
        if self.tracker.loaded_root(ic) == Some(self_root) {
            return true;
        }
        // Loaded from another already-proven vec with the same `len_c`!
        if let Some(other_r) = self.tracker.loaded_root(ic) {
            if let Some(&(ol, ob)) = self.proven.get(&other_r) {
                if ol == len_c
                    && matches!(
                        (ob, bound),
                        (LocalElemBound::Lt, _)
                            | (
                                LocalElemBound::Le,
                                LocalElemBound::Le | LocalElemBound::LePlusOne
                            )
                            | (LocalElemBound::LePlusOne, LocalElemBound::LePlusOne)
                    )
                {
                    return true;
                }
            }
        }
        let no_deleted = BTreeSet::new();
        let (active_facts, active_ne) = self.analysis.active_facts_at(block, op_idx, &no_deleted);

        // Constant check:
        if let Some(OpKind::Const(ConstTree::Scalar { bits, width })) =
            self.analysis.def_kind(self.func, ic)
        {
            let max = self.analysis.widths[ic].map_or(u128::MAX, width_max);
            let c = mask(*bits, width.bytes()).min(max);
            let len_lo = self
                .analysis
                .interval_under(len_c, &active_facts, &active_ne)
                .map_or(0, |iv| iv.lo());
            return match bound {
                LocalElemBound::Lt => c < len_lo,
                LocalElemBound::Le => c <= len_lo,
                LocalElemBound::LePlusOne => c <= len_lo.saturating_add(1),
            };
        }

        // Helper: is `x` proven `< len_c` at `(block, op_idx)`?
        let is_lt_len = |x: ValueId| -> bool {
            let xc = self.analysis.canon(x);
            if let (Some(xiv), Some(liv)) = (
                self.analysis.interval_under(xc, &active_facts, &active_ne),
                self.analysis
                    .interval_under(len_c, &active_facts, &active_ne),
            ) {
                if xiv.hi() < liv.lo() {
                    return true;
                }
            }
            if active_facts.iter().any(|&fi| {
                let f = &self.analysis.facts[fi];
                matches!((f.x, f.y), (Bound::Value(fx), Bound::Value(fy))
                    if self.analysis.canon(fx) == xc && self.analysis.canon(fy) == len_c && f.rel == Rel::Lt)
            }) {
                return true;
            }
            // Or `x` is `load - k` from an already-proven `LocalBoundedVec` (e.g. `su = slot - 2`)!
            if let Some(OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ty,
            }) = self.analysis.def_kind(self.func, xc)
            {
                if matches!(self.table.int_info(*ty), Some((false, _))) {
                    if let Some(OpKind::Const(ConstTree::Scalar { bits: kb, width })) =
                        self.analysis.def_kind(self.func, self.analysis.canon(*r))
                    {
                        let k = mask(*kb, width.bytes());
                        let lc = self.analysis.canon(*l);
                        if let Some(or) = self.tracker.loaded_root(lc) {
                            if let Some(&(ol, ob)) = self.proven.get(&or) {
                                if ol == len_c {
                                    let liv =
                                        self.analysis.interval_under(lc, &active_facts, &active_ne);
                                    if (ob == LocalElemBound::Le
                                        && k == 1
                                        && liv.is_some_and(|iv| iv.lo() >= 1))
                                        || (ob == LocalElemBound::LePlusOne
                                            && k == 2
                                            && liv.is_some_and(|iv| iv.lo() >= 2))
                                    {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Or `x` is directly loaded from an already-proven `Lt` vec!
            if let Some(or) = self.tracker.loaded_root(xc) {
                if self.proven.get(&or) == Some(&(len_c, LocalElemBound::Lt)) {
                    return true;
                }
            }
            false
        };

        let is_add_const_lt_len = |expected_k: u128| -> bool {
            let Some(OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l,
                r,
                ty,
            }) = self.analysis.def_kind(self.func, ic)
            else {
                return false;
            };
            if !matches!(self.table.int_info(*ty), Some((false, _))) {
                return false;
            }
            let is_k = |v: ValueId| {
                matches!(
                    self.analysis.def_kind(self.func, self.analysis.canon(v)),
                    Some(OpKind::Const(ConstTree::Scalar { bits, .. })) if *bits == expected_k
                )
            };
            (is_k(*r) && is_lt_len(*l)) || (is_k(*l) && is_lt_len(*r))
        };

        match bound {
            LocalElemBound::Lt => is_lt_len(ic),
            LocalElemBound::Le => is_lt_len(ic) || is_add_const_lt_len(1),
            LocalElemBound::LePlusOne => is_lt_len(ic) || is_add_const_lt_len(2),
        }
    }
}

impl Analysis {
    /// Computes sound element upper bounds (`< L`, `<= L`, or `<= L + 1`) for local non-escaping
    /// `Vec<u32|usize|u16|u8, Global>` roots — BOTH `CellId`s and PEA-unboxed SSA `ValueId`s
    /// (e.g. `earcut::refine::{ht_sl, he_sl, stack_sl}`, `fflate::h_tree::{node_left, node_right}`,
    /// `d3-hierarchy::circles::siblings::{next, prev}`, `minisearch::order`).
    pub(super) fn compute_local_bounded_vecs(
        &mut self,
        func: &Func,
        table: &TypeTable,
        has_vec: bool,
    ) {
        if !has_vec {
            return;
        }
        let mut tracker = self.discover_roots(func, table);
        if !tracker
            .roots
            .values()
            .any(|s| matches!(s, VecRootState::Tracked { .. }))
        {
            return;
        }
        self.collect_writes_and_escapes(func, &mut tracker);
        self.prove_element_bounds(func, table, &tracker);
    }

    /// First pass: collect unboxed SSA Vec roots, cell Vec roots, borrows, slices, element refs,
    /// and check direct escape via `RawView` / multi-store / `CellLoad`.
    fn discover_roots(&self, func: &Func, table: &TypeTable) -> LocalVecTracker {
        let mut tracker = LocalVecTracker::default();
        let mut cell_stores: BTreeMap<CellId, usize> = BTreeMap::new();

        let is_unsigned_vec = |ty: TypeId| {
            global_vec_elem_ty(table, ty)
                .and_then(|e| table.int_info(table.peeled(e)))
                .is_some_and(|(signed, _)| !signed)
        };
        let init_kind_of = |v: ValueId, block: RBlockId| -> Option<VecInit> {
            let cv = self.canon(v);
            match self.def_kind(func, cv) {
                Some(OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::VecNew
                            | StandardOperation::NativeVecNew
                            | StandardOperation::VecWithCapacity
                            | StandardOperation::NativeVecWithCapacity,
                        ),
                    ..
                }) => Some(VecInit::Empty),
                Some(OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecFromElemZeroed),
                    ..
                }) => Some(VecInit::ZeroedAt(block)),
                Some(OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::VecFromElem),
                    args,
                    ..
                }) if !args.is_empty()
                    && matches!(
                        self.def_kind(func, self.canon(args[0])),
                        Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
                    ) =>
                {
                    Some(VecInit::ZeroedAt(block))
                }
                Some(OpKind::NativeVec(nv)) => match nv.action {
                    mires_jir_ssa::repr::NativeVecAction::New
                    | mires_jir_ssa::repr::NativeVecAction::WithCapacity { .. } => {
                        Some(VecInit::Empty)
                    }
                    mires_jir_ssa::repr::NativeVecAction::FromElemZeroed { .. } => {
                        Some(VecInit::ZeroedAt(block))
                    }
                    mires_jir_ssa::repr::NativeVecAction::FromElem { elem, .. }
                        if matches!(
                            self.def_kind(func, self.canon(elem)),
                            Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
                        ) =>
                    {
                        Some(VecInit::ZeroedAt(block))
                    }
                    _ => None,
                },
                Some(OpKind::SoaVec(soa)) => match soa.action {
                    mires_jir_ssa::repr::SoaVecAction::New
                    | mires_jir_ssa::repr::SoaVecAction::WithCapacity { .. } => {
                        Some(VecInit::Empty)
                    }
                    mires_jir_ssa::repr::SoaVecAction::FromElemZeroed { .. } => {
                        Some(VecInit::ZeroedAt(block))
                    }
                    _ => None,
                },
                _ => None,
            }
        };

        for (cid, cell) in func.cells.iter_enumerated() {
            if !is_unsigned_vec(cell.ty) {
                tracker.disqualify(LocalVecRoot::Cell(cid));
            }
        }

        for &b in &self.doms.rpo {
            for op in func.blocks[b].all_ops() {
                if let Some(res) = op.result {
                    if is_unsigned_vec(func.values[res].ty) {
                        if let Some(init) = init_kind_of(res, b) {
                            tracker.track(LocalVecRoot::Value(res), init);
                        }
                    }
                }
                match &op.kind {
                    OpKind::RawView { root, .. } => match root {
                        Root::Cell(c) => tracker.disqualify(LocalVecRoot::Cell(*c)),
                        Root::Value(v) => {
                            tracker.disqualify(LocalVecRoot::Value(*v));
                            if let Some(r) = tracker.role(*v).and_then(VecValueRole::aliasing_root)
                            {
                                tracker.disqualify(r);
                            }
                        }
                    },
                    OpKind::CellStore { cell, v }
                        if !tracker.is_disqualified(LocalVecRoot::Cell(*cell)) =>
                    {
                        // Moving a freshly constructed SSA Vec into a cell transfers tracking to the cell.
                        tracker.disqualify(LocalVecRoot::Value(*v));
                        let cnt = cell_stores.entry(*cell).or_insert(0);
                        *cnt += 1;
                        if *cnt > 1 {
                            tracker.disqualify(LocalVecRoot::Cell(*cell));
                        } else if let Some(init) = init_kind_of(*v, b) {
                            tracker.track(LocalVecRoot::Cell(*cell), init);
                        } else {
                            tracker.disqualify(LocalVecRoot::Cell(*cell));
                        }
                    }
                    OpKind::CellLoad(c) if !tracker.is_disqualified(LocalVecRoot::Cell(*c)) => {
                        tracker.disqualify(LocalVecRoot::Cell(*c));
                    }
                    OpKind::BorrowView { root, path, .. } => {
                        if let Some(res) = op.result {
                            match (root, path.as_slice()) {
                                (Root::Cell(c), [])
                                    if !tracker.is_disqualified(LocalVecRoot::Cell(*c)) =>
                                {
                                    tracker.roles.insert(
                                        res,
                                        VecValueRole::RootBorrow(LocalVecRoot::Cell(*c)),
                                    );
                                }
                                (Root::Cell(c), _) => {
                                    tracker.disqualify(LocalVecRoot::Cell(*c));
                                }
                                (Root::Value(v), [])
                                    if tracker.is_tracked(LocalVecRoot::Value(*v)) =>
                                {
                                    tracker.roles.insert(
                                        res,
                                        VecValueRole::RootBorrow(LocalVecRoot::Value(*v)),
                                    );
                                }
                                (Root::Value(v), [] | [Proj::Deref]) => {
                                    if let Some(role) = tracker.role(*v) {
                                        if role.aliasing_root().is_some() {
                                            tracker.roles.insert(res, role);
                                        }
                                    }
                                }
                                (
                                    Root::Value(v),
                                    [Proj::Deref, Proj::Index(_)]
                                    | [Proj::Deref, Proj::ConstantIndex { .. }],
                                ) => {
                                    if let Some(VecValueRole::Slice(r)) = tracker.role(*v) {
                                        tracker.roles.insert(res, VecValueRole::ElemRef(r));
                                    }
                                }
                                (Root::Value(v), _) => {
                                    tracker.disqualify(LocalVecRoot::Value(*v));
                                    if let Some(r) =
                                        tracker.role(*v).and_then(VecValueRole::aliasing_root)
                                    {
                                        tracker.disqualify(r);
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Copy(s) | OpKind::Move(s) => {
                        if let Some(res) = op.result {
                            if let Some(role) = tracker.role(*s) {
                                if role.aliasing_root().is_some() {
                                    tracker.roles.insert(res, role);
                                }
                            }
                        }
                    }
                    OpKind::NativeVec(nv)
                        if matches!(
                            nv.action,
                            mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                                | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                        ) =>
                    {
                        if let (Some(res), Some(vec)) = (op.result, nv.action.vec_recv()) {
                            if let Some(VecValueRole::RootBorrow(r)) = tracker.role(vec) {
                                tracker.roles.insert(res, VecValueRole::Slice(r));
                            }
                        }
                    }
                    OpKind::SoaVec(soa)
                        if matches!(
                            soa.action,
                            mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                                | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                        ) =>
                    {
                        if let (Some(res), Some(vec)) = (op.result, soa.action.vec_recv()) {
                            if let Some(VecValueRole::RootBorrow(r)) = tracker.role(vec) {
                                tracker.roles.insert(res, VecValueRole::Slice(r));
                            }
                        }
                    }
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::VecAsSlice
                                | StandardOperation::NativeVecAsSlice
                                | StandardOperation::VecAsMutSlice
                                | StandardOperation::NativeVecAsMutSlice,
                            ),
                        args,
                        ..
                    } => {
                        if let (Some(res), Some(&a0)) = (op.result, args.first()) {
                            if let Some(VecValueRole::RootBorrow(r)) = tracker.role(a0) {
                                tracker.roles.insert(res, VecValueRole::Slice(r));
                            }
                        }
                    }
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::VecIndex | StandardOperation::VecIndexMut,
                            ),
                        args,
                        ..
                    } => {
                        if let (Some(res), Some(&a0)) = (op.result, args.first()) {
                            if let Some(VecValueRole::RootBorrow(r)) = tracker.role(a0) {
                                tracker.roles.insert(res, VecValueRole::ElemRef(r));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        tracker
    }

    /// Second pass: collect all writes/pushes and element loads, disqualifying roots escaping to
    /// unknown ops or terminators.
    fn collect_writes_and_escapes(&self, func: &Func, tracker: &mut LocalVecTracker) {
        for &b in &self.doms.rpo {
            let blk = &func.blocks[b];
            blk.term.for_each_use(|u| {
                tracker.disqualify_value(u);
            });
            for (oi, op) in blk.all_ops().enumerate() {
                match &op.kind {
                    OpKind::Deref(ptr) => {
                        if let (Some(res), Some(VecValueRole::ElemRef(r))) =
                            (op.result, tracker.role(*ptr))
                        {
                            tracker.roles.insert(res, VecValueRole::LoadedElem(r));
                            tracker
                                .roles
                                .insert(self.canon(res), VecValueRole::LoadedElem(r));
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => match tracker.role(*ptr) {
                        Some(VecValueRole::ElemRef(r)) => {
                            tracker.record_write(
                                r,
                                LocalVecWrite {
                                    block: b,
                                    op_idx: oi,
                                    val: *v,
                                },
                            );
                        }
                        Some(VecValueRole::RootBorrow(r) | VecValueRole::Slice(r)) => {
                            tracker.disqualify(r);
                        }
                        Some(VecValueRole::LoadedElem(_)) | None => {}
                    },
                    OpKind::NativeVec(nv) => {
                        use mires_jir_ssa::repr::NativeVecAction as A;
                        let mut buf = [ValueId(0); 3];
                        let args = nv.action.args_buf(&mut buf);
                        let first_root = args.first().and_then(|&a| match tracker.role(a) {
                            Some(VecValueRole::RootBorrow(r) | VecValueRole::Slice(r)) => Some(r),
                            _ => None,
                        });
                        let allowed_on_first = matches!(
                            nv.action,
                            A::AsSlice { .. }
                                | A::AsMutSlice { .. }
                                | A::Len { .. }
                                | A::IsEmpty { .. }
                                | A::Push { .. }
                                | A::Pop { .. }
                                | A::Clear { .. }
                                | A::Truncate { .. }
                                | A::Reserve { .. }
                                | A::ReserveExact { .. }
                        );
                        if let Some(r) = first_root {
                            if !allowed_on_first {
                                tracker.disqualify(r);
                            } else if let A::Push { elem, .. } = nv.action {
                                tracker.record_write(
                                    r,
                                    LocalVecWrite {
                                        block: b,
                                        op_idx: oi,
                                        val: elem,
                                    },
                                );
                            }
                        }
                        for (ai, &a) in args.iter().enumerate() {
                            if ai == 0 && first_root.is_some() {
                                continue;
                            }
                            tracker.disqualify_value(a);
                        }
                    }
                    OpKind::SoaVec(soa) => {
                        use mires_jir_ssa::repr::SoaVecAction as A;
                        let mut buf = [ValueId(0); 3];
                        let args = soa.action.args_buf(&mut buf);
                        let first_root = args.first().and_then(|&a| match tracker.role(a) {
                            Some(VecValueRole::RootBorrow(r) | VecValueRole::Slice(r)) => Some(r),
                            _ => None,
                        });
                        let allowed_on_first = matches!(
                            soa.action,
                            A::AsSlice { .. }
                                | A::AsMutSlice { .. }
                                | A::Push { .. }
                                | A::Pop { .. }
                                | A::Clear { .. }
                                | A::Truncate { .. }
                                | A::Reserve { .. }
                                | A::ReserveExact { .. }
                        );
                        if let Some(r) = first_root {
                            if !allowed_on_first {
                                tracker.disqualify(r);
                            } else if let A::Push { elem, .. } = soa.action {
                                tracker.record_write(
                                    r,
                                    LocalVecWrite {
                                        block: b,
                                        op_idx: oi,
                                        val: elem,
                                    },
                                );
                            }
                        }
                        for (ai, &a) in args.iter().enumerate() {
                            if ai == 0 && first_root.is_some() {
                                continue;
                            }
                            tracker.disqualify_value(a);
                        }
                    }
                    OpKind::Call { semantic, args, .. } => {
                        let first_root = args.first().and_then(|&a| match tracker.role(a) {
                            Some(VecValueRole::RootBorrow(r) | VecValueRole::Slice(r)) => Some(r),
                            _ => None,
                        });
                        let allowed_on_first = matches!(
                            semantic,
                            CallSemantic::Standard(
                                StandardOperation::VecAsSlice
                                    | StandardOperation::NativeVecAsSlice
                                    | StandardOperation::VecAsMutSlice
                                    | StandardOperation::NativeVecAsMutSlice
                                    | StandardOperation::VecLen
                                    | StandardOperation::VecIsEmpty
                                    | StandardOperation::VecIndex
                                    | StandardOperation::VecIndexMut
                                    | StandardOperation::VecPush
                                    | StandardOperation::NativeVecPush
                                    | StandardOperation::VecPop
                                    | StandardOperation::NativeVecPop
                                    | StandardOperation::VecClear
                                    | StandardOperation::VecTruncate
                                    | StandardOperation::VecReserve
                                    | StandardOperation::VecReserveExact
                                    | StandardOperation::NativeVecReserve
                                    | StandardOperation::NativeVecReserveExact
                                    | StandardOperation::SliceSwap
                                    | StandardOperation::SliceSort
                                    | StandardOperation::SliceSortCmp
                                    | StandardOperation::VecDrop
                            )
                        );
                        if let Some(r) = first_root {
                            if !allowed_on_first {
                                tracker.disqualify(r);
                            } else if matches!(
                                semantic,
                                CallSemantic::Standard(
                                    StandardOperation::VecPush | StandardOperation::NativeVecPush
                                )
                            ) && args.len() >= 2
                            {
                                tracker.record_write(
                                    r,
                                    LocalVecWrite {
                                        block: b,
                                        op_idx: oi,
                                        val: args[1],
                                    },
                                );
                            }
                        }
                        for (ai, &a) in args.iter().enumerate() {
                            if ai == 0 && first_root.is_some() {
                                continue;
                            }
                            tracker.disqualify_value(a);
                        }
                    }
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        ..
                    }
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::BorrowView { .. }
                    | OpKind::Drop { .. } => {}
                    _ => {
                        op.kind.for_each_use(|u| {
                            tracker.disqualify_value(u);
                        });
                    }
                }
            }
        }
    }

    /// Third pass: fixpoint over surviving non-escaping roots checking whether every write obeys a
    /// candidate `(len_canon, LocalElemBound)` against any bounds-check length in `func`.
    fn prove_element_bounds(&mut self, func: &Func, table: &TypeTable, tracker: &LocalVecTracker) {
        let surviving_roots: Vec<(LocalVecRoot, VecInit, &[LocalVecWrite])> = tracker
            .roots
            .iter()
            .filter_map(|(&root, state)| match state {
                VecRootState::Tracked { init, writes } if !writes.is_empty() => {
                    Some((root, *init, writes.as_slice()))
                }
                _ => None,
            })
            .collect();
        if surviving_roots.is_empty() {
            return;
        }

        // Collect candidate target lengths (all `PtrMetadata` / `VecLen` canonical values used in
        // BoundsCheck asserts in this function!).
        let mut target_lens: BTreeSet<ValueId> = BTreeSet::new();
        for b in &func.blocks {
            for op in b.all_ops() {
                if let OpKind::Assert {
                    expected: true,
                    msg: RAssertMessage::BoundsCheck { length, .. },
                    ..
                } = &op.kind
                {
                    target_lens.insert(self.canon(*length));
                }
            }
        }
        if target_lens.is_empty() {
            return;
        }

        // Fixpoint (up to 3 rounds so `ht_sl` -> `su < n` feeds into `he_sl` and `stack_sl`!).
        let mut proven: BTreeMap<LocalVecRoot, (ValueId, LocalElemBound)> = BTreeMap::new();
        for _round in 0..3 {
            let mut changed = false;
            for &(root, init, writes) in &surviving_roots {
                if proven.contains_key(&root) {
                    continue;
                }
                'len_loop: for &len_c in &target_lens {
                    for bound in [
                        LocalElemBound::Lt,
                        LocalElemBound::Le,
                        LocalElemBound::LePlusOne,
                    ] {
                        if let VecInit::ZeroedAt(init_b) = init {
                            if bound == LocalElemBound::Lt
                                && !self
                                    .interval_in(len_c, init_b)
                                    .is_some_and(|iv| iv.lo() >= 1)
                            {
                                continue;
                            }
                        }
                        let len_iv_max_ok = match bound {
                            LocalElemBound::Lt => true,
                            LocalElemBound::Le => {
                                let w = self.widths[len_c].unwrap_or(32);
                                self.interval(len_c)
                                    .is_some_and(|iv| iv.hi() < width_max(w))
                            }
                            LocalElemBound::LePlusOne => {
                                let w = self.widths[len_c].unwrap_or(32);
                                self.interval(len_c)
                                    .is_some_and(|iv| iv.hi() + 1 < width_max(w))
                            }
                        };
                        if !len_iv_max_ok {
                            continue;
                        }
                        let cx = LocalVecProveCx {
                            analysis: self,
                            func,
                            table,
                            tracker,
                            proven: &proven,
                        };
                        let all_writes_ok = writes
                            .iter()
                            .all(|&write| cx.write_satisfies(root, write, len_c, bound));
                        if all_writes_ok {
                            proven.insert(root, (len_c, bound));
                            changed = true;
                            break 'len_loop;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        for (vec_root, (len_canon, bound)) in proven {
            let idx = self.local_bounded_vecs.len();
            self.local_bounded_vecs.push(LocalBoundedVecFact {
                vec_root,
                len_canon,
                bound,
            });
            for (&lv, &role) in &tracker.roles {
                if role == VecValueRole::LoadedElem(vec_root) {
                    self.load_to_local_vec.insert(lv, idx);
                }
            }
        }
    }
}
