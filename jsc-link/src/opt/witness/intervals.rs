//! Independent conservative value-equivalence, guard-polarity, interval, and effect verifier
//! for [`super::Witness`] checks.
//!
//! Deliberately shares no analysis code with `opt/range` so a bug in range analysis cannot
//! validate its own witnesses.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::analysis::arena::{find_counted_push_loop_len, ProgramBoundsFacts, ReturnVecLen};
use crate::analysis::effects::{Purity as EffectsPurity, Summaries as EffectsSummaries};
use crate::analysis::heap::{is_direct_global_vec_ty, is_global_vec_ty, is_vec_len_field};
use crate::jir::interns::Interns;
use crate::jir::repr::{CellId, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, Callee, CastKind, ConstTree, DropGlue, GlobalReference,
    StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::TypeKind;
use crate::jir::TypeTable;
use crate::lower::fuse::{op_purity, Purity};

use super::super::cfg::{mask, Cfg, DefUse};

/// Inclusive unsigned integer interval `[lo, hi]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct WIv {
    pub lo: u128,
    pub hi: u128,
}

impl WIv {
    pub fn point(v: u128) -> Self {
        Self { lo: v, hi: v }
    }

    pub fn full(max: u128) -> Self {
        Self { lo: 0, hi: max }
    }

    pub fn join(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }
}

pub(super) fn width_max(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// Normalized comparison relation `x rel y`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum WRel {
    Lt,
    Le,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum WBound {
    Value(ValueId),
    Const(u128),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum WSite {
    Edge {
        target: RBlockId,
        cond: ValueId,
    },
    Assert {
        block: RBlockId,
        index: usize,
        cond: ValueId,
    },
}

impl WSite {
    pub fn block(self) -> RBlockId {
        match self {
            Self::Edge { target, .. } => target,
            Self::Assert { block, .. } => block,
        }
    }

    pub fn cond(self) -> ValueId {
        match self {
            Self::Edge { cond, .. } | Self::Assert { cond, .. } => cond,
        }
    }

    pub fn assert_pos(self) -> Option<usize> {
        match self {
            Self::Edge { .. } => None,
            Self::Assert { index, .. } => Some(index),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct WFact {
    pub x: WBound,
    pub rel: WRel,
    pub y: WBound,
    pub site: WSite,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct WNeFact {
    pub v: ValueId,
    pub c: u128,
    pub site: WSite,
}

#[derive(Clone, Ord, PartialOrd, Eq, PartialEq)]
enum WGvnKey {
    Scalar(u128, u8, TypeId),
    Binary(u8, ValueId, ValueId, TypeId),
    Unary(u8, ValueId, TypeId),
    Cast(u8, ValueId, TypeId, TypeId),
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum WVecRootKey {
    Cell(CellId),
    Value(ValueId),
    Param(usize),
    ParamField(usize, u32),
    CellField(CellId, u32),
}

/// Independent value-numbering, guard-fact, and interval state cached per checked `Func`.
pub(super) struct WitnessIntervals {
    pub canon: Vec<ValueId>,
    pub widths: Vec<Option<u32>>,
    intervals: Vec<Option<WIv>>,
    pub facts: Vec<WFact>,
    pub entry_facts: Vec<Vec<usize>>,
    pub ne_facts: Vec<WNeFact>,
    pub entry_ne_facts: Vec<Vec<usize>>,
    vec_const_len: BTreeMap<ValueId, u128>,
    vec_one_shl_len: BTreeMap<ValueId, (ValueId, u32)>,
}

struct VecMetaTracker {
    vec_dyn_len: BTreeMap<ValueId, ValueId>,
    vec_const_len: BTreeMap<ValueId, u128>,
    vec_one_shl_len: BTreeMap<ValueId, (ValueId, u32)>,
    cell_dyn_len: BTreeMap<CellId, ValueId>,
    cell_const_len: BTreeMap<CellId, u128>,
    cell_one_shl_len: BTreeMap<CellId, (ValueId, u32)>,
    cell_borrows: BTreeMap<ValueId, CellId>,
    cell_len_mutated: BTreeSet<CellId>,
    val_vec_root: BTreeMap<ValueId, WVecRootKey>,
    root_len_mutated: BTreeSet<WVecRootKey>,
    unmutated_root_len: BTreeMap<WVecRootKey, ValueId>,
    block_root_len: BTreeMap<WVecRootKey, ValueId>,
    param_eq_slice_len: BTreeMap<ValueId, ValueId>,
}

#[derive(Clone, Copy)]
struct BuildCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    arena_facts: Option<&'a ProgramBoundsFacts>,
    cfg: &'a Cfg,
    def_use: &'a DefUse,
}

impl WitnessIntervals {
    pub fn build(
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        arena_facts: Option<&ProgramBoundsFacts>,
        cfg: &Cfg,
        def_use: &DefUse,
    ) -> Self {
        let n = func.values.len();
        let widths: Vec<Option<u32>> = func
            .values
            .iter()
            .map(|def| match table.int_info(def.ty) {
                Some((false, bits)) => Some(bits),
                _ => None,
            })
            .collect();
        let mut this = Self {
            canon: (0..n as u32).map(ValueId).collect(),
            widths,
            intervals: vec![None; n],
            facts: Vec::new(),
            entry_facts: vec![Vec::new(); func.blocks.len()],
            ne_facts: Vec::new(),
            entry_ne_facts: vec![Vec::new(); func.blocks.len()],
            vec_const_len: BTreeMap::new(),
            vec_one_shl_len: BTreeMap::new(),
        };
        let cx = BuildCx {
            func,
            table,
            interns,
            arena_facts,
            cfg,
            def_use,
        };
        this.number_values(cx);
        this.collect_guards(cx);
        this.scope_guards(cx);
        this.solve_intervals(cx);
        this
    }

    pub fn canon(&self, v: ValueId) -> ValueId {
        self.canon.get(v.0 as usize).copied().unwrap_or(v)
    }

    pub fn same_term(&self, a: ValueId, b: ValueId) -> bool {
        self.canon(a) == self.canon(b)
    }

    pub fn base_interval(&self, v: ValueId) -> Option<WIv> {
        self.intervals.get(self.canon(v).0 as usize).copied()?
    }

    pub fn interval_at_entry(&self, v: ValueId, block: RBlockId) -> Option<WIv> {
        let b = block.0 as usize;
        self.interval_under(v, &self.entry_facts[b], &self.entry_ne_facts[b])
    }

    pub fn interval_at_term(&self, v: ValueId, block: RBlockId) -> Option<WIv> {
        let facts = self.term_facts(block);
        let ne = self.term_ne_facts(block);
        self.interval_under(v, &facts, &ne)
    }

    /// Interval of `v` at `block`, refined by entry facts plus surviving `Assert`s in `block`
    /// occurring strictly before `before_op` (or all surviving asserts in `block` before any
    /// effectful op if `before_op` is `None`).
    pub fn interval_at_site(
        &self,
        v: ValueId,
        block: RBlockId,
        before_op: Option<usize>,
    ) -> Option<WIv> {
        let b = block.0 as usize;
        let mut facts = self.entry_facts[b].clone();
        let mut ne = self.entry_ne_facts[b].clone();
        for (idx, f) in self.facts.iter().enumerate() {
            if let WSite::Assert {
                block: fb,
                index: fi,
                ..
            } = f.site
            {
                if fb == block && before_op.is_none_or(|limit| fi < limit) {
                    facts.push(idx);
                }
            }
        }
        for (idx, nf) in self.ne_facts.iter().enumerate() {
            if let WSite::Assert {
                block: fb,
                index: fi,
                ..
            } = nf.site
            {
                if fb == block && before_op.is_none_or(|limit| fi < limit) {
                    ne.push(idx);
                }
            }
        }
        self.interval_under(v, &facts, &ne)
    }

    pub fn term_facts(&self, block: RBlockId) -> Vec<usize> {
        let mut list = self.entry_facts[block.0 as usize].clone();
        for (index, fact) in self.facts.iter().enumerate() {
            if matches!(fact.site, WSite::Assert { block: b, .. } if b == block) {
                list.push(index);
            }
        }
        list
    }

    pub fn term_ne_facts(&self, block: RBlockId) -> Vec<usize> {
        let mut list = self.entry_ne_facts[block.0 as usize].clone();
        for (index, fact) in self.ne_facts.iter().enumerate() {
            if matches!(fact.site, WSite::Assert { block: b, .. } if b == block) {
                list.push(index);
            }
        }
        list
    }

    pub fn interval_under(&self, v: ValueId, facts: &[usize], ne_facts: &[usize]) -> Option<WIv> {
        let mut iv = self.base_interval(v)?;
        let canon = self.canon(v);
        for &index in facts {
            let fact = &self.facts[index];
            if matches!(fact.x, WBound::Value(x) if self.canon(x) == canon) {
                let bound_hi = match fact.y {
                    WBound::Value(y) => self.base_interval(y).map(|b| b.hi),
                    WBound::Const(c) => Some(c),
                };
                if let Some(bound_hi) = bound_hi {
                    if fact.rel == WRel::Lt && bound_hi == 0 {
                        continue;
                    }
                    let cap = match fact.rel {
                        WRel::Le => bound_hi,
                        WRel::Lt => bound_hi - 1,
                    };
                    if cap < iv.hi {
                        iv.hi = cap;
                        iv.lo = iv.lo.min(iv.hi);
                    }
                }
            }
            if matches!(fact.y, WBound::Value(y) if self.canon(y) == canon) {
                let bound_lo = match fact.x {
                    WBound::Value(x) => self.base_interval(x).map(|b| b.lo),
                    WBound::Const(c) => Some(c),
                };
                if let Some(bound_lo) = bound_lo {
                    let floor = match fact.rel {
                        WRel::Le => Some(bound_lo),
                        WRel::Lt => bound_lo.checked_add(1),
                    };
                    if let Some(floor) = floor {
                        if floor > iv.lo && floor <= iv.hi {
                            iv.lo = floor;
                        }
                    }
                }
            }
        }
        for _ in 0..4 {
            let mut tightened = false;
            for &ni in ne_facts {
                let nf = &self.ne_facts[ni];
                if self.canon(nf.v) != canon {
                    continue;
                }
                if iv.lo == nf.c && iv.lo < iv.hi {
                    iv.lo += 1;
                    tightened = true;
                }
                if iv.hi == nf.c && iv.lo < iv.hi {
                    iv.hi -= 1;
                    tightened = true;
                }
            }
            if !tightened {
                break;
            }
        }
        Some(iv)
    }

    /// Peels a chain of non-wrapping `+ k` / `- k` off `v` at `block` using independently verified
    /// intervals.
    pub fn peel_offset(
        &self,
        func: &Func,
        table: &TypeTable,
        def_use: &DefUse,
        block: RBlockId,
        v: ValueId,
    ) -> (ValueId, i128) {
        let mut at = self.canon(v);
        let mut offset = 0i128;
        for _ in 0..8 {
            let Some(OpKind::Binary { op, l, r, ty }) = def_use.def_kind(func, at) else {
                break;
            };
            let Some((false, bits)) = table.int_info(*ty) else {
                break;
            };
            let max = width_max(bits);
            let constant = |side: ValueId| match def_use.def_kind(func, self.canon(side)) {
                Some(OpKind::Const(ConstTree::Scalar { bits: value, bytes })) => {
                    Some(mask(*value, *bytes).min(max))
                }
                _ => None,
            };
            match op {
                BinaryOp::Add | BinaryOp::AddUnchecked => {
                    let (base, k) = match (constant(*l), constant(*r)) {
                        (None, Some(k)) => (*l, k),
                        (Some(k), None) => (*r, k),
                        _ => break,
                    };
                    let Some(iv) = self.interval_at_entry(self.canon(base), block) else {
                        break;
                    };
                    let Some(sum) = iv.hi.checked_add(k) else {
                        break;
                    };
                    if sum > max {
                        break;
                    }
                    let Ok(k_i) = i128::try_from(k) else { break };
                    let Some(total) = offset.checked_add(k_i) else {
                        break;
                    };
                    offset = total;
                    at = self.canon(base);
                }
                BinaryOp::Sub | BinaryOp::SubUnchecked => {
                    let Some(k) = constant(*r) else { break };
                    if constant(*l).is_some() {
                        break;
                    }
                    let Some(iv) = self.interval_at_entry(self.canon(*l), block) else {
                        break;
                    };
                    if iv.lo < k {
                        break;
                    }
                    let Ok(k_i) = i128::try_from(k) else { break };
                    let Some(total) = offset.checked_sub(k_i) else {
                        break;
                    };
                    offset = total;
                    at = self.canon(*l);
                }
                _ => break,
            }
        }
        (at, offset)
    }

    /// Returns every comparison fact established at `guard_block` via `cond`.
    pub fn facts_established_at(&self, guard_block: RBlockId, cond: ValueId) -> Vec<WFact> {
        self.facts
            .iter()
            .copied()
            .filter(|f| f.site.block() == guard_block && f.site.cond() == cond)
            .collect()
    }

    /// Returns every disequality fact established at `guard_block` via `cond`.
    pub fn ne_facts_established_at(&self, guard_block: RBlockId, cond: ValueId) -> Vec<WNeFact> {
        self.ne_facts
            .iter()
            .copied()
            .filter(|f| f.site.block() == guard_block && f.site.cond() == cond)
            .collect()
    }

    fn number_values(&mut self, cx: BuildCx<'_>) {
        let mut incoming: Vec<Vec<Vec<ValueId>>> = vec![Vec::new(); cx.func.blocks.len()];
        for block in &cx.func.blocks {
            for (target, args) in block.term.edges() {
                incoming[target.0 as usize].push(args.to_vec());
            }
        }
        let mut tracker = scan_vec_roots(cx);
        let mut classes: BTreeMap<WGvnKey, ValueId> = BTreeMap::new();
        let rdefs: Vec<Option<(RBlockId, usize)>> = cx.def_use.def_op.clone();

        for &block in &cx.cfg.doms.rpo {
            tracker.block_root_len.clear();
            if block.0 != 0 {
                for (pos, &param) in cx.func.blocks[block].params.iter().enumerate() {
                    let mut rep: Option<ValueId> = None;
                    let mut eq = true;
                    for args in &incoming[block.0 as usize] {
                        let Some(&arg) = args.get(pos) else {
                            eq = false;
                            break;
                        };
                        if arg == param {
                            continue;
                        }
                        let ca = self.canon(arg);
                        match rep {
                            None => rep = Some(ca),
                            Some(prev) if prev == ca => {}
                            Some(_) => {
                                eq = false;
                                break;
                            }
                        }
                    }
                    if eq {
                        if let Some(r) = rep {
                            self.canon[param.0 as usize] = r;
                        }
                    }
                }
            }
            for op in cx.func.blocks[block].all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        let cv = self.canon(*v);
                        tracker.store_to_cell(*cell, *v, cv);
                    }
                    OpKind::Call { semantic, .. } if !is_len_preserving_call(*semantic) => {
                        tracker.block_root_len.clear();
                    }
                    OpKind::SetField { base, .. }
                        if is_global_vec_ty(cx.table, cx.func.values[*base].ty) =>
                    {
                        tracker.block_root_len.clear();
                    }
                    OpKind::StoreThrough { ptr, .. }
                        if cx
                            .table
                            .pointee(cx.func.values[*ptr].ty)
                            .is_some_and(|pt| is_global_vec_ty(cx.table, pt)) =>
                    {
                        tracker.block_root_len.clear();
                    }
                    _ => {}
                }
                let Some(result) = op.result else {
                    continue;
                };
                let ty = cx.func.values[result].ty;
                let key = match &op.kind {
                    OpKind::Copy(v) | OpKind::Move(v) => {
                        let cv = self.canon(*v);
                        self.canon[result.0 as usize] = cv;
                        tracker.propagate_val(*v, cv, result);
                        continue;
                    }
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v,
                        from,
                        to,
                    } if matches!(
                        (cx.table.int_info(*from), cx.table.int_info(*to)),
                        (Some((false, fb)), Some((false, tb))) if fb == tb
                    ) =>
                    {
                        self.canon[result.0 as usize] = self.canon(*v);
                        continue;
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        ..
                    } => {
                        let cv = self.canon(*v);
                        if matches!(path.as_slice(), [Proj::Deref]) && is_slice_ptr(cx.table, ty) {
                            self.canon[result.0 as usize] = cv;
                            tracker.propagate_val(*v, cv, result);
                            continue;
                        }
                        if matches!(path.as_slice(), [] | [Proj::Deref])
                            && tracker
                                .val_vec_root
                                .get(v)
                                .is_some_and(|rk| !tracker.root_len_mutated.contains(rk))
                        {
                            tracker.propagate_val(*v, cv, result);
                        }
                        continue;
                    }
                    OpKind::CellLoad(c) if !tracker.cell_len_mutated.contains(c) => {
                        tracker.load_from_cell(*c, result);
                        continue;
                    }
                    OpKind::Field { base, field, .. }
                        if cx.interns.is_some_and(|i| {
                            let bty = cx.func.values[*base].ty;
                            is_direct_global_vec_ty(cx.table, bty)
                                && is_vec_len_field(cx.table, i, bty, *field)
                        }) =>
                    {
                        if let Some(lv) = tracker.resolve_vec_len(&self.canon, *base, result) {
                            self.canon[result.0 as usize] = lv;
                        }
                        continue;
                    }
                    OpKind::Deref(ptr) => {
                        if let Some(i) = cx.interns {
                            if let Some(OpKind::BorrowView { root, path, .. }) =
                                cx.def_use.def_kind(cx.func, self.canon(*ptr))
                            {
                                let rk = match (root, path.as_slice()) {
                                    (Root::Cell(c), [Proj::Field { field, .. }])
                                        if is_direct_global_vec_ty(
                                            cx.table,
                                            cx.func.cells[*c].ty,
                                        ) && is_vec_len_field(
                                            cx.table,
                                            i,
                                            cx.func.cells[*c].ty,
                                            *field,
                                        ) =>
                                    {
                                        Some(WVecRootKey::Cell(*c))
                                    }
                                    (Root::Value(v), [Proj::Deref, Proj::Field { field, .. }])
                                        if cx.table.pointee(cx.func.values[*v].ty).is_some_and(
                                            |pt| {
                                                is_direct_global_vec_ty(cx.table, pt)
                                                    && is_vec_len_field(cx.table, i, pt, *field)
                                            },
                                        ) =>
                                    {
                                        tracker.val_vec_root.get(v).copied()
                                    }
                                    _ => None,
                                };
                                if let Some(rk) = rk {
                                    if let Some(lv) =
                                        tracker.unify_root_len(&self.canon, rk, result)
                                    {
                                        self.canon[result.0 as usize] = lv;
                                        continue;
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    OpKind::Call { .. } => {
                        self.number_vec_call(cx, &mut tracker, result, &op.kind);
                        continue;
                    }
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v,
                        ty: op_ty,
                    } => {
                        let Some(base) =
                            self.number_ptr_metadata(cx, &mut tracker, &rdefs, result, *v)
                        else {
                            continue;
                        };
                        WGvnKey::Unary(UnaryOp::PtrMetadata as u8, base, *op_ty)
                    }
                    OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                        WGvnKey::Scalar(*bits, *bytes, ty)
                    }
                    OpKind::Binary {
                        op: bin,
                        l,
                        r,
                        ty: op_ty,
                    } if *bin != BinaryOp::Offset => {
                        WGvnKey::Binary(*bin as u8, self.canon(*l), self.canon(*r), *op_ty)
                    }
                    OpKind::Unary {
                        op: un,
                        v,
                        ty: op_ty,
                    } => WGvnKey::Unary(*un as u8, self.canon(*v), *op_ty),
                    OpKind::Cast {
                        kind:
                            kind @ (CastKind::IntToInt
                            | CastKind::FloatToFloat
                            | CastKind::IntToFloat
                            | CastKind::Subtype),
                        v,
                        from,
                        to,
                    } => {
                        let tag = match kind {
                            CastKind::IntToInt => 0,
                            CastKind::FloatToFloat => 1,
                            CastKind::IntToFloat => 2,
                            CastKind::Subtype => 3,
                            _ => unreachable!(),
                        };
                        WGvnKey::Cast(tag, self.canon(*v), *from, *to)
                    }
                    _ => continue,
                };
                let entry = classes.entry(key).or_insert(result);
                self.canon[result.0 as usize] = *entry;
            }
        }
        self.unify_lockstep_slice_params(cx, &incoming, &mut tracker);
        self.vec_const_len = tracker.vec_const_len;
        self.vec_one_shl_len = tracker.vec_one_shl_len;
    }

    fn number_vec_call(
        &mut self,
        cx: BuildCx<'_>,
        tracker: &mut VecMetaTracker,
        result: ValueId,
        kind: &OpKind,
    ) {
        let OpKind::Call {
            callee,
            semantic,
            args,
            ..
        } = kind
        else {
            return;
        };
        match semantic {
            CallSemantic::Standard(StandardOperation::NativeVecFromElemZeroed)
                if !args.is_empty() =>
            {
                tracker.vec_dyn_len.insert(result, self.canon(args[0]));
            }
            CallSemantic::Standard(StandardOperation::VecFromElem) if args.len() >= 2 => {
                tracker.vec_dyn_len.insert(result, self.canon(args[1]));
            }
            CallSemantic::Standard(
                StandardOperation::VecNew
                | StandardOperation::NativeVecNew
                | StandardOperation::VecWithCapacity
                | StandardOperation::NativeVecWithCapacity,
            ) => {
                tracker.vec_const_len.insert(result, 0);
            }
            CallSemantic::Standard(StandardOperation::NativeVecFromArray) if !args.is_empty() => {
                let aty = cx.table.peeled(cx.func.values[args[0]].ty);
                if let Some(TypeKind::Array { length, .. }) = cx.table.get(aty).map(|d| &d.kind) {
                    tracker.vec_const_len.insert(result, u128::from(*length));
                }
            }
            CallSemantic::Standard(StandardOperation::VecClone) if !args.is_empty() => {
                let a0 = args[0];
                if let Some(&dl) = tracker.vec_dyn_len.get(&a0) {
                    tracker.vec_dyn_len.insert(result, dl);
                } else if let Some(&WVecRootKey::Cell(c)) = tracker.val_vec_root.get(&a0) {
                    if !tracker.cell_len_mutated.contains(&c) {
                        if let Some(&dl) = tracker.cell_dyn_len.get(&c) {
                            tracker.vec_dyn_len.insert(result, dl);
                        }
                        if let Some(&cl) = tracker.cell_const_len.get(&c) {
                            tracker.vec_const_len.insert(result, cl);
                        }
                    } else if let Some(&rl) = tracker.block_root_len.get(&WVecRootKey::Cell(c)) {
                        tracker.vec_dyn_len.insert(result, rl);
                    }
                }
            }
            CallSemantic::Standard(StandardOperation::SliceToVec) if !args.is_empty() => {
                if let Ok(sl) = self.peel_slice_source(cx, args[0], None) {
                    tracker.vec_dyn_len.insert(result, sl);
                }
            }
            CallSemantic::Standard(StandardOperation::VecLen) if !args.is_empty() => {
                if let Some(lv) = tracker.resolve_vec_len(&self.canon, args[0], result) {
                    self.canon[result.0 as usize] = lv;
                }
            }
            CallSemantic::Standard(
                StandardOperation::VecAsSlice
                | StandardOperation::NativeVecAsSlice
                | StandardOperation::VecAsMutSlice
                | StandardOperation::NativeVecAsMutSlice,
            ) if !args.is_empty() => {
                let a0 = args[0];
                let ca0 = self.canon(a0);
                tracker.propagate_val(a0, ca0, result);
                if let Some(&rk) = tracker.val_vec_root.get(&a0) {
                    tracker.val_vec_root.insert(result, rk);
                    if let WVecRootKey::Cell(c) = rk {
                        if !tracker.cell_len_mutated.contains(&c) {
                            tracker.load_from_cell(c, result);
                        }
                    }
                    if let std::collections::btree_map::Entry::Vacant(e) =
                        tracker.vec_dyn_len.entry(result)
                    {
                        if let Some(&bl) = tracker.block_root_len.get(&rk) {
                            e.insert(self.canon(bl));
                        } else if !tracker.root_len_mutated.contains(&rk) {
                            if let Some(&ul) = tracker.unmutated_root_len.get(&rk) {
                                e.insert(self.canon(ul));
                            }
                        }
                    }
                }
            }
            CallSemantic::Ordinary => {
                if let Callee::Direct { item, .. } = callee {
                    if let Some(ret_len) = cx.arena_facts.and_then(|af| af.return_vec_len.get(item))
                    {
                        tracker.apply_return_vec_len(self, cx, result, args, ret_len);
                    }
                }
            }
            _ => {}
        }
    }

    fn number_ptr_metadata(
        &mut self,
        cx: BuildCx<'_>,
        tracker: &mut VecMetaTracker,
        rdefs: &[Option<(RBlockId, usize)>],
        result: ValueId,
        v: ValueId,
    ) -> Option<ValueId> {
        let meta_bits = self.widths[result.0 as usize];
        let cv = self.canon(v);
        if let Some(dl) = tracker.dyn_len(v, cv) {
            if meta_bits.is_none_or(|b| self.widths[dl.0 as usize] == Some(b)) {
                self.canon[result.0 as usize] = self.canon(dl);
                return None;
            }
        }
        if let Some(&cl) = tracker
            .vec_const_len
            .get(&v)
            .or_else(|| tracker.vec_const_len.get(&cv))
        {
            tracker.vec_const_len.insert(result, cl);
        }
        if let Some(&sl) = tracker
            .vec_one_shl_len
            .get(&v)
            .or_else(|| tracker.vec_one_shl_len.get(&cv))
        {
            tracker.vec_one_shl_len.insert(result, sl);
        }
        if let Some(&rk) = tracker
            .val_vec_root
            .get(&v)
            .or_else(|| tracker.val_vec_root.get(&cv))
        {
            if let WVecRootKey::Cell(c) = rk {
                if tracker.cell_len_mutated.contains(&c) {
                    if let Some(loop_n) = find_counted_push_loop_len(
                        cx.func,
                        cx.table,
                        &cx.cfg.doms,
                        rdefs,
                        &self.canon,
                        c,
                        &tracker.cell_borrows,
                    ) {
                        let ln = self.canon(loop_n);
                        if meta_bits.is_none_or(|b| self.widths[ln.0 as usize] == Some(b)) {
                            self.canon[result.0 as usize] = ln;
                            return None;
                        }
                    }
                }
            }
            if let Some(lv) = tracker.unify_root_len(&self.canon, rk, result) {
                if meta_bits.is_none_or(|b| self.widths[lv.0 as usize] == Some(b)) {
                    self.canon[result.0 as usize] = lv;
                    return None;
                }
            }
        }
        let mut base = match self.peel_slice_source(cx, v, meta_bits) {
            Ok(len) => {
                self.canon[result.0 as usize] = len;
                return None;
            }
            Err(root) => root,
        };
        if let Some(&eq_base) = tracker.param_eq_slice_len.get(&base) {
            base = self.canon(eq_base);
        }
        Some(base)
    }

    fn peel_slice_source(
        &self,
        cx: BuildCx<'_>,
        pointer: ValueId,
        expected_bits: Option<u32>,
    ) -> Result<ValueId, ValueId> {
        let mut pointer = self.canon(pointer);
        for _ in 0..8 {
            let ptr_ty = cx.func.values[pointer].ty;
            match cx.def_use.def_kind(cx.func, pointer) {
                Some(OpKind::SliceView { len, .. }) => return Ok(self.canon(*len)),
                Some(OpKind::Aggregate { ty, fields, .. })
                    if fields.len() == 2 && is_slice_ptr(cx.table, *ty) =>
                {
                    return Ok(self.canon(fields[1]));
                }
                Some(OpKind::Call {
                    callee:
                        Callee::Runtime {
                            member,
                            sysroot: true,
                        },
                    semantic: CallSemantic::RawParts,
                    args,
                    ..
                }) if args.len() == 2
                    && is_slice_ptr(cx.table, ptr_ty)
                    && expected_bits.is_none_or(|b| self.widths[args[1].0 as usize] == Some(b))
                    && self.widths[args[1].0 as usize].is_some()
                    && cx
                        .interns
                        .is_none_or(|i| i.str(*member) == Some("slice_from_parts")) =>
                {
                    return Ok(self.canon(args[1]));
                }
                Some(OpKind::Call {
                    callee:
                        Callee::Runtime {
                            member,
                            sysroot: true,
                        },
                    semantic: CallSemantic::Ordinary | CallSemantic::RawParts,
                    args,
                    ..
                }) if args.len() == 1
                    && same_slice_ptr(cx.table, ptr_ty, cx.func.values[args[0]].ty)
                    && cx
                        .interns
                        .is_none_or(|i| i.str(*member) == Some("byte_slice_ref")) =>
                {
                    pointer = self.canon(args[0]);
                }
                Some(
                    OpKind::BorrowView {
                        root: Root::Value(source),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(source),
                        path,
                        ..
                    },
                ) if path.as_slice() == [Proj::Deref]
                    && is_slice_ptr(cx.table, ptr_ty)
                    && is_slice_ptr(cx.table, cx.func.values[*source].ty) =>
                {
                    pointer = self.canon(*source);
                }
                Some(OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Subtype
                        | CastKind::Transmute,
                    v: source,
                    from,
                    to,
                }) if same_slice_or_str_ptr(cx.table, *to, *from) => {
                    pointer = self.canon(*source);
                }
                Some(OpKind::Copy(source) | OpKind::Move(source)) => {
                    pointer = self.canon(*source);
                }
                _ => break,
            }
        }
        Err(pointer)
    }

    fn unify_lockstep_slice_params(
        &mut self,
        cx: BuildCx<'_>,
        incoming: &[Vec<Vec<ValueId>>],
        tracker: &mut VecMetaTracker,
    ) {
        let mut changed = true;
        for _ in 0..3 {
            if !changed {
                break;
            }
            changed = false;
            for &block in &cx.cfg.doms.rpo {
                if block.0 == 0 {
                    continue;
                }
                let params = &cx.func.blocks[block].params;
                let edges = &incoming[block.0 as usize];
                if params.len() < 2 || edges.is_empty() {
                    continue;
                }
                for (sj, &p_slice) in params.iter().enumerate() {
                    if !is_slice_ptr(cx.table, cx.func.values[p_slice].ty)
                        || tracker.vec_dyn_len.contains_key(&p_slice)
                    {
                        continue;
                    }
                    let ps_c = self.canon(p_slice);
                    for (li, &p_len) in params.iter().enumerate() {
                        if li == sj || self.widths[p_len.0 as usize].is_none() {
                            continue;
                        }
                        let pl_c = self.canon(p_len);
                        let mut any_seed = false;
                        let mut all_ok = true;
                        for args in edges {
                            let (Some(&s_arg), Some(&l_arg)) = (args.get(sj), args.get(li)) else {
                                all_ok = false;
                                break;
                            };
                            let sa_c = self.canon(s_arg);
                            let la_c = self.canon(l_arg);
                            if sa_c == ps_c && la_c == pl_c {
                                continue;
                            }
                            let known_len = tracker.dyn_len(s_arg, sa_c).map(|v| self.canon(v));
                            if known_len == Some(la_c) {
                                any_seed = true;
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        if all_ok && any_seed {
                            tracker.vec_dyn_len.insert(p_slice, pl_c);
                            tracker.vec_dyn_len.insert(ps_c, pl_c);
                            changed = true;
                            break;
                        }
                    }
                }
            }
            if changed {
                for &block in &cx.cfg.doms.rpo {
                    for op in cx.func.blocks[block].all_ops() {
                        let Some(res) = op.result else { continue };
                        match &op.kind {
                            OpKind::Copy(v) | OpKind::Move(v) => {
                                let cv = self.canon(*v);
                                if let Some(dl) = tracker.dyn_len(*v, cv) {
                                    tracker.vec_dyn_len.insert(res, dl);
                                }
                            }
                            OpKind::BorrowView {
                                root: Root::Value(v),
                                path,
                                ..
                            } if matches!(path.as_slice(), [Proj::Deref])
                                && is_slice_ptr(cx.table, cx.func.values[res].ty) =>
                            {
                                let cv = self.canon(*v);
                                if let Some(dl) = tracker.dyn_len(*v, cv) {
                                    tracker.vec_dyn_len.insert(res, dl);
                                }
                            }
                            OpKind::Unary {
                                op: UnaryOp::PtrMetadata,
                                v,
                                ..
                            } => {
                                let cv = self.canon(*v);
                                if let Some(dl) = tracker.dyn_len(*v, cv) {
                                    let meta_bits = self.widths[res.0 as usize];
                                    if meta_bits
                                        .is_none_or(|b| self.widths[dl.0 as usize] == Some(b))
                                    {
                                        self.canon[res.0 as usize] = self.canon(dl);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    fn collect_guards(&mut self, cx: BuildCx<'_>) {
        let mut facts = Vec::new();
        let mut ne_facts = Vec::new();
        let const_val = |v: ValueId| -> Option<u128> {
            let cv = self.canon(v);
            let max = self.widths[cv.0 as usize].map_or(u128::MAX, width_max);
            match cx.def_use.def_kind(cx.func, cv) {
                Some(OpKind::Const(ConstTree::Scalar { bits, bytes })) => {
                    Some(mask(*bits, *bytes).min(max))
                }
                _ => None,
            }
        };
        let normalize = |cond: ValueId,
                         positive: bool,
                         site: WSite,
                         facts: &mut Vec<WFact>,
                         ne_facts: &mut Vec<WNeFact>| {
            let Some(OpKind::Binary { op, l, r, ty }) =
                cx.def_use.def_kind(cx.func, self.canon(cond))
            else {
                return;
            };
            if !matches!(cx.table.int_info(*ty), Some((false, _))) {
                return;
            }
            let mut push = |x: ValueId, rel: WRel, y: ValueId| {
                facts.push(WFact {
                    x: WBound::Value(x),
                    rel,
                    y: WBound::Value(y),
                    site,
                });
            };
            match (op, positive) {
                (BinaryOp::Lt, true) => push(*l, WRel::Lt, *r),
                (BinaryOp::Lt, false) => push(*r, WRel::Le, *l),
                (BinaryOp::Le, true) => push(*l, WRel::Le, *r),
                (BinaryOp::Le, false) => push(*r, WRel::Lt, *l),
                (BinaryOp::Gt, true) => push(*r, WRel::Lt, *l),
                (BinaryOp::Gt, false) => push(*l, WRel::Le, *r),
                (BinaryOp::Ge, true) => push(*r, WRel::Le, *l),
                (BinaryOp::Ge, false) => push(*l, WRel::Lt, *r),
                (BinaryOp::Eq, true) | (BinaryOp::Ne, false) => {
                    push(*l, WRel::Le, *r);
                    push(*r, WRel::Le, *l);
                }
                (BinaryOp::Ne, true) | (BinaryOp::Eq, false) => {
                    if let Some(c) = const_val(*r) {
                        ne_facts.push(WNeFact { v: *l, c, site });
                    } else if let Some(c) = const_val(*l) {
                        ne_facts.push(WNeFact { v: *r, c, site });
                    }
                }
                _ => {}
            }
        };

        for block in &cx.func.blocks {
            for (index, op) in block.all_ops().enumerate() {
                if let OpKind::Assert { cond, expected, .. } = &op.kind {
                    normalize(
                        *cond,
                        *expected,
                        WSite::Assert {
                            block: block.id,
                            index,
                            cond: *cond,
                        },
                        &mut facts,
                        &mut ne_facts,
                    );
                }
            }
        }

        for block in cx.func.blocks.iter().skip(1) {
            let [pred] = cx.cfg.preds[block.id.0 as usize].as_slice() else {
                continue;
            };
            let RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } = &cx.func.blocks[*pred].term
            else {
                continue;
            };
            let mut entering: Vec<Option<u128>> = cases
                .iter()
                .filter(|(_, target, _)| *target == block.id)
                .map(|(value, _, _)| Some(*value))
                .collect();
            if default.0 == block.id {
                entering.push(None);
            }
            let site = WSite::Edge {
                target: block.id,
                cond: *scrut,
            };
            let is_binary_scrut = matches!(
                cx.def_use.def_kind(cx.func, self.canon(*scrut)),
                Some(OpKind::Binary { .. })
            );
            if let [Some(c)] = entering.as_slice() {
                if !is_binary_scrut
                    && matches!(cx.table.int_info(*scrut_ty), Some((false, bits)) if *c <= width_max(bits))
                    && (*c > 1 || cases.iter().any(|(value, _, _)| *value > 1))
                {
                    facts.push(WFact {
                        x: WBound::Const(*c),
                        rel: WRel::Le,
                        y: WBound::Value(*scrut),
                        site,
                    });
                    facts.push(WFact {
                        x: WBound::Value(*scrut),
                        rel: WRel::Le,
                        y: WBound::Const(*c),
                        site,
                    });
                }
            }
            if let [None] = entering.as_slice() {
                if !is_binary_scrut {
                    if let Some((false, bits)) = cx.table.int_info(*scrut_ty) {
                        let max = width_max(bits);
                        for &(cv, _, _) in cases {
                            if cv <= max {
                                ne_facts.push(WNeFact {
                                    v: *scrut,
                                    c: cv,
                                    site,
                                });
                            }
                        }
                    }
                }
            }
            let positive = match entering.as_slice() {
                [Some(0)] => false,
                [Some(1)] => true,
                [None] if cases.iter().all(|(value, _, _)| *value == 0) => true,
                _ => continue,
            };
            normalize(*scrut, positive, site, &mut facts, &mut ne_facts);
        }

        self.facts = facts;
        self.ne_facts = ne_facts;
    }

    fn scope_guards(&mut self, cx: BuildCx<'_>) {
        let mut by_edge: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        let mut by_assert: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (i, f) in self.facts.iter().enumerate() {
            match f.site {
                WSite::Edge { target, .. } => by_edge.entry(target.0).or_default().push(i),
                WSite::Assert { block, .. } => by_assert.entry(block.0).or_default().push(i),
            }
        }
        let mut ne_by_edge: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        let mut ne_by_assert: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (i, f) in self.ne_facts.iter().enumerate() {
            match f.site {
                WSite::Edge { target, .. } => ne_by_edge.entry(target.0).or_default().push(i),
                WSite::Assert { block, .. } => ne_by_assert.entry(block.0).or_default().push(i),
            }
        }
        for &block in &cx.cfg.doms.rpo {
            let b = block.0 as usize;
            let mut list = match cx.cfg.doms.idom[b] {
                Some(idom) if idom != block => {
                    let mut inherited = self.entry_facts[idom.0 as usize].clone();
                    if let Some(asserts) = by_assert.get(&idom.0) {
                        inherited.extend_from_slice(asserts);
                    }
                    inherited
                }
                _ => Vec::new(),
            };
            if let Some(edges) = by_edge.get(&block.0) {
                list.extend_from_slice(edges);
            }
            self.entry_facts[b] = list;

            let mut ne_list = match cx.cfg.doms.idom[b] {
                Some(idom) if idom != block => {
                    let mut inherited = self.entry_ne_facts[idom.0 as usize].clone();
                    if let Some(asserts) = ne_by_assert.get(&idom.0) {
                        inherited.extend_from_slice(asserts);
                    }
                    inherited
                }
                _ => Vec::new(),
            };
            if let Some(edges) = ne_by_edge.get(&block.0) {
                ne_list.extend_from_slice(edges);
            }
            self.entry_ne_facts[b] = ne_list;
        }
    }

    fn solve_intervals(&mut self, cx: BuildCx<'_>) {
        const WIDEN: usize = 3;
        const CAP: usize = 24;

        for &param in &cx.func.blocks[RBlockId(0)].params {
            if let Some(bits) = self.widths[param.0 as usize] {
                self.intervals[param.0 as usize] = Some(WIv::full(width_max(bits)));
            }
        }
        let term_facts: Vec<Vec<usize>> = (0..cx.func.blocks.len())
            .map(|b| self.term_facts(RBlockId(b as u32)))
            .collect();
        let term_ne: Vec<Vec<usize>> = (0..cx.func.blocks.len())
            .map(|b| self.term_ne_facts(RBlockId(b as u32)))
            .collect();

        let mut stable = false;
        for round in 0..CAP {
            let mut changed = false;
            let mut pending: BTreeMap<ValueId, (WIv, Option<u128>)> = BTreeMap::new();
            for &block in &cx.cfg.doms.rpo {
                for (target, args) in cx.func.blocks[block].term.edges() {
                    if target.0 == 0 {
                        continue;
                    }
                    let params = &cx.func.blocks[target].params;
                    for (pos, &arg) in args.iter().enumerate() {
                        let Some(&param) = params.get(pos) else {
                            continue;
                        };
                        if self.widths[param.0 as usize].is_none() {
                            continue;
                        }
                        let Some((contrib, cap)) = self.refine_edge_arg(
                            cx,
                            arg,
                            &term_facts[block.0 as usize],
                            &term_ne[block.0 as usize],
                        ) else {
                            continue;
                        };
                        pending
                            .entry(param)
                            .and_modify(|(iv, caps)| {
                                *iv = iv.join(contrib);
                                *caps = (*caps).max(cap);
                            })
                            .or_insert((contrib, cap));
                    }
                }
            }
            for (param, (joined, cap)) in pending {
                let slot = &mut self.intervals[param.0 as usize];
                let mut next = match *slot {
                    Some(old) => old.join(joined),
                    None => joined,
                };
                if round >= WIDEN {
                    let bits = self.widths[param.0 as usize].expect("unsigned param");
                    if slot.is_some_and(|old| old.hi < next.hi) {
                        next.hi = cap.unwrap_or(width_max(bits)).max(next.hi);
                    }
                    if slot.is_some_and(|old| next.lo < old.lo) {
                        next.lo = 0;
                    }
                }
                if *slot != Some(next) {
                    *slot = Some(next);
                    changed = true;
                }
            }
            for &block in &cx.cfg.doms.rpo {
                for op in cx.func.blocks[block].all_ops() {
                    let Some(res) = op.result else { continue };
                    let Some(bits) = self.widths[res.0 as usize] else {
                        continue;
                    };
                    let next = self.transfer(cx, block, res, &op.kind, bits);
                    let slot = &mut self.intervals[res.0 as usize];
                    if *slot != next {
                        *slot = next;
                        changed = true;
                    }
                }
            }
            if !changed {
                stable = true;
                break;
            }
        }
        if !stable {
            for block in cx.func.blocks.iter().skip(1) {
                for &param in &block.params {
                    if let Some(bits) = self.widths[param.0 as usize] {
                        self.intervals[param.0 as usize] = Some(WIv::full(width_max(bits)));
                    }
                }
            }
            for &block in &cx.cfg.doms.rpo {
                for op in cx.func.blocks[block].all_ops() {
                    let Some(res) = op.result else { continue };
                    let Some(bits) = self.widths[res.0 as usize] else {
                        continue;
                    };
                    self.intervals[res.0 as usize] = self.transfer(cx, block, res, &op.kind, bits);
                }
            }
        }
    }

    fn refine_edge_arg(
        &self,
        cx: BuildCx<'_>,
        arg: ValueId,
        facts: &[usize],
        ne_facts: &[usize],
    ) -> Option<(WIv, Option<u128>)> {
        let mut iv = self.interval_under(arg, facts, ne_facts)?;
        let mut cap: Option<u128> = None;
        for &index in facts {
            let fact = &self.facts[index];
            let WBound::Value(x) = fact.x else { continue };
            if self.canon(x) != self.canon(arg) {
                continue;
            }
            let bound_hi = match fact.y {
                WBound::Value(y) => self.base_interval(y)?.hi,
                WBound::Const(c) => c,
            };
            if fact.rel == WRel::Lt && bound_hi == 0 {
                continue;
            }
            let b = match fact.rel {
                WRel::Le => bound_hi,
                WRel::Lt => bound_hi - 1,
            };
            cap = Some(cap.map_or(b, |c| c.min(b)));
        }
        if let Some(OpKind::Binary {
            op: BinaryOp::Add | BinaryOp::AddUnchecked,
            l,
            r,
            ty,
        }) = cx.def_use.def_kind(cx.func, self.canon(arg))
        {
            if let Some((false, bits)) = cx.table.int_info(*ty) {
                let max = width_max(bits);
                let const_of = |side: ValueId| match cx.def_use.def_kind(cx.func, self.canon(side))
                {
                    Some(OpKind::Const(ConstTree::Scalar { bits: v, bytes })) => {
                        Some(mask(*v, *bytes).min(max))
                    }
                    _ => None,
                };
                if let Some((base, k)) = match (const_of(*l), const_of(*r)) {
                    (None, Some(k)) => Some((*l, k)),
                    (Some(k), None) => Some((*r, k)),
                    _ => None,
                } {
                    let base_c = self.canon(base);
                    let mut base_cap: Option<u128> = None;
                    for &index in facts {
                        let fact = &self.facts[index];
                        let WBound::Value(x) = fact.x else { continue };
                        if self.canon(x) != base_c {
                            continue;
                        }
                        let Some(bound_hi) = (match fact.y {
                            WBound::Value(y) => self.base_interval(y).map(|b| b.hi),
                            WBound::Const(c) => Some(c),
                        }) else {
                            continue;
                        };
                        if fact.rel == WRel::Lt && bound_hi == 0 {
                            continue;
                        }
                        let b = match fact.rel {
                            WRel::Le => bound_hi,
                            WRel::Lt => bound_hi - 1,
                        };
                        base_cap = Some(base_cap.map_or(b, |c| c.min(b)));
                    }
                    if let Some(b_hi) = base_cap {
                        if let Some(stepped) = b_hi.checked_add(k).filter(|&s| s <= max) {
                            cap = Some(cap.map_or(stepped, |c| c.min(stepped)));
                        }
                    }
                    if let Some(base_iv) = self.interval_under(base, facts, ne_facts) {
                        if let Some(sum_hi) = base_iv.hi.checked_add(k).filter(|&s| s <= max) {
                            let sum_lo = base_iv.lo + k;
                            iv.hi = iv.hi.min(sum_hi);
                            iv.lo = iv.lo.max(sum_lo).min(iv.hi);
                        }
                    }
                }
            }
        }
        if let Some(OpKind::Binary {
            op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
            l: base,
            r: shift,
            ty,
        }) = cx.def_use.def_kind(cx.func, self.canon(arg))
        {
            if let Some((false, bits)) = cx.table.int_info(*ty) {
                let max = width_max(bits);
                if matches!(
                    cx.def_use.def_kind(cx.func, self.canon(*shift)),
                    Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
                ) {
                    if let Some(base_iv) = self.interval_under(*base, facts, ne_facts) {
                        if base_iv.hi <= (max >> 1) {
                            let doubled_hi = base_iv.hi << 1;
                            let doubled_lo = base_iv.lo << 1;
                            iv.hi = iv.hi.min(doubled_hi);
                            iv.lo = iv.lo.max(doubled_lo).min(iv.hi);
                            cap = Some(cap.map_or(doubled_hi, |c| c.min(doubled_hi)));
                        }
                    }
                }
            }
        }
        if let Some(cap) = cap {
            iv.hi = iv.hi.min(cap);
            iv.lo = iv.lo.min(iv.hi);
        }
        Some((iv, cap))
    }

    fn transfer(
        &self,
        cx: BuildCx<'_>,
        block: RBlockId,
        result: ValueId,
        kind: &OpKind,
        bits: u32,
    ) -> Option<WIv> {
        let max = width_max(bits);
        let top = Some(WIv::full(max));
        if let Some(&c) = self
            .vec_const_len
            .get(&result)
            .or_else(|| self.vec_const_len.get(&self.canon(result)))
        {
            return Some(WIv::point(c.min(max)));
        }
        if let Some(&(_, shl_bits)) = self
            .vec_one_shl_len
            .get(&result)
            .or_else(|| self.vec_one_shl_len.get(&self.canon(result)))
        {
            let hi = if shl_bits >= 2 && shl_bits <= bits {
                1u128 << (shl_bits - 1)
            } else {
                max
            };
            return Some(WIv { lo: 1, hi });
        }
        match kind {
            OpKind::Const(ConstTree::Scalar { bits: val, bytes }) => {
                Some(WIv::point(mask(*val, *bytes).min(max)))
            }
            OpKind::Copy(v) | OpKind::Move(v) => match self.widths[v.0 as usize] {
                Some(w) if w == bits => self.interval_at_entry(*v, block),
                _ => top,
            },
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } => Some(self.metadata_interval(cx, *v, bits)),
            OpKind::Binary { op, l, r, ty } => {
                if !matches!(cx.table.int_info(*ty), Some((false, w)) if w == bits) {
                    return top;
                }
                if *op == BinaryOp::BitAnd {
                    let l_iv = self
                        .interval_at_entry(*l, block)
                        .unwrap_or_else(|| WIv::full(max));
                    let r_iv = self
                        .interval_at_entry(*r, block)
                        .unwrap_or_else(|| WIv::full(max));
                    return Some(WIv {
                        lo: 0,
                        hi: l_iv.hi.min(r_iv.hi),
                    });
                }
                if matches!(op, BinaryOp::Shl | BinaryOp::ShlUnchecked) {
                    let l_is_one = matches!(
                        cx.def_use.def_kind(cx.func, self.canon(*l)),
                        Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
                    );
                    if let Some(OpKind::Const(ConstTree::Scalar {
                        bits: shift_raw,
                        bytes,
                    })) = cx.def_use.def_kind(cx.func, self.canon(*r))
                    {
                        let shift = (mask(*shift_raw, *bytes) as u32) & (bits - 1);
                        let l_iv = self.interval_at_entry(*l, block)?;
                        if l_iv.hi <= (max >> shift) {
                            return Some(WIv {
                                lo: l_iv.lo << shift,
                                hi: l_iv.hi << shift,
                            });
                        }
                    }
                    if l_is_one && bits >= 2 {
                        return Some(WIv {
                            lo: 1,
                            hi: 1u128 << (bits - 1),
                        });
                    }
                    return top;
                }
                if matches!(op, BinaryOp::Shr | BinaryOp::ShrUnchecked) {
                    if let Some(OpKind::Const(ConstTree::Scalar {
                        bits: shift_raw,
                        bytes,
                    })) = cx.def_use.def_kind(cx.func, self.canon(*r))
                    {
                        let shift = (mask(*shift_raw, *bytes) as u32) & (bits - 1);
                        let l_iv = self
                            .interval_at_entry(*l, block)
                            .unwrap_or_else(|| WIv::full(max));
                        return Some(WIv {
                            lo: l_iv.lo >> shift,
                            hi: l_iv.hi >> shift,
                        });
                    }
                }
                let l_iv = self.interval_at_entry(*l, block)?;
                let r_iv = self.interval_at_entry(*r, block)?;
                let mut out = binary_iv(*op, l_iv, r_iv, max);
                if *op == BinaryOp::Rem
                    && r_iv.lo == r_iv.hi
                    && r_iv.lo >= 2
                    && (r_iv.lo & 1) == 0
                    && self.is_even_unsigned(cx, *l, 0)
                {
                    out.hi = out.hi.min(r_iv.lo - 2);
                    out.lo = out.lo.min(out.hi);
                }
                Some(out)
            }
            OpKind::Deref(ptr) => self.const_array_elem_iv(cx, *ptr, max).or(top),
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v,
                from,
                ..
            } => match cx.table.int_info(*from) {
                Some((false, _)) => {
                    let iv = self.interval_at_entry(*v, block)?;
                    if iv.hi <= max {
                        Some(iv)
                    } else {
                        top
                    }
                }
                _ => top,
            },
            _ => top,
        }
    }

    fn is_even_unsigned(&self, cx: BuildCx<'_>, v: ValueId, depth: u8) -> bool {
        if depth >= 6 {
            return false;
        }
        match cx.def_use.def_kind(cx.func, self.canon(v)) {
            Some(OpKind::Const(ConstTree::Scalar { bits, bytes })) => {
                (mask(*bits, *bytes) & 1) == 0
            }
            Some(OpKind::Copy(s) | OpKind::Move(s)) => self.is_even_unsigned(cx, *s, depth + 1),
            Some(OpKind::Binary { op, l, r, ty }) if matches!(cx.table.int_info(*ty), Some((false, bits)) if bits >= 1) =>
            {
                let bits = cx.table.int_info(*ty).map_or(32, |(_, b)| b);
                match op {
                    BinaryOp::Add
                    | BinaryOp::AddUnchecked
                    | BinaryOp::Sub
                    | BinaryOp::SubUnchecked
                    | BinaryOp::Rem => {
                        self.is_even_unsigned(cx, *l, depth + 1)
                            && self.is_even_unsigned(cx, *r, depth + 1)
                    }
                    BinaryOp::Mul | BinaryOp::MulUnchecked => {
                        self.is_even_unsigned(cx, *l, depth + 1)
                            || self.is_even_unsigned(cx, *r, depth + 1)
                    }
                    BinaryOp::Shl | BinaryOp::ShlUnchecked => matches!(
                        cx.def_use.def_kind(cx.func, self.canon(*r)),
                        Some(OpKind::Const(ConstTree::Scalar { bits: s, bytes }))
                            if ((mask(*s, *bytes) as u32) & (bits - 1)) >= 1
                    ),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn const_array_elem_iv(&self, cx: BuildCx<'_>, ptr: ValueId, max: u128) -> Option<WIv> {
        let (root_val, path) = match cx.def_use.def_kind(cx.func, self.canon(ptr))? {
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            } => (*v, path),
            _ => return None,
        };
        if !matches!(
            path.as_slice(),
            [Proj::Index(_)] | [Proj::Deref, Proj::Index(_)]
        ) {
            return None;
        }
        let OpKind::Const(root_tree) = cx.def_use.def_kind(cx.func, self.canon(root_val))? else {
            return None;
        };
        let mut tree = root_tree;
        while let ConstTree::Reference(inner) = tree {
            tree = inner.as_ref();
        }
        if let Some(af) = cx.arena_facts {
            match tree {
                ConstTree::Global {
                    target: GlobalReference::Static { definition, .. },
                    offset: 0,
                }
                | ConstTree::StaticSlice {
                    target: GlobalReference::Static { definition, .. },
                    ..
                } => {
                    let is_root_slice = match tree {
                        ConstTree::StaticSlice { path, .. } => path.is_empty(),
                        _ => true,
                    };
                    if is_root_slice {
                        if let Some(&(lo, hi)) = af.static_array_bounds.get(definition) {
                            return Some(WIv {
                                lo: lo.min(max),
                                hi: hi.min(max),
                            });
                        }
                    }
                }
                _ => {}
            }
        }
        let items = match tree {
            ConstTree::Aggregate(items) | ConstTree::Slice(items) if !items.is_empty() => items,
            _ => return None,
        };
        let mut lo = u128::MAX;
        let mut hi = 0u128;
        for item in items {
            let ConstTree::Scalar { bits, bytes } = item else {
                return None;
            };
            let val = mask(*bits, *bytes).min(max);
            lo = lo.min(val);
            hi = hi.max(val);
        }
        Some(WIv { lo, hi })
    }

    fn metadata_bound(&self, cx: BuildCx<'_>, pointer: ValueId, bits: u32) -> WIv {
        let full = WIv::full(width_max(bits));
        let Some(pointee) = cx.table.pointee(cx.func.values[pointer].ty) else {
            return full;
        };
        let pointee = cx.table.peeled(pointee);
        let elem_size: Option<u64> = match cx.table.get(pointee).map(|d| &d.kind) {
            Some(TypeKind::Slice(element)) => {
                cx.table.get(cx.table.peeled(*element)).and_then(|d| {
                    if d.layout.zst {
                        None
                    } else {
                        Some(d.layout.size.unwrap_or(1).max(1))
                    }
                })
            }
            Some(TypeKind::Str) => Some(1),
            _ => None,
        };
        if let Some(es) = elem_size {
            if bits >= 2 {
                return WIv {
                    lo: 0,
                    hi: width_max(bits - 1) / u128::from(es),
                };
            }
        }
        full
    }

    fn metadata_interval(&self, cx: BuildCx<'_>, pointer: ValueId, bits: u32) -> WIv {
        self.metadata_interval_inner(cx, pointer, bits, 4)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "mirrors opt/range metadata_interval_at slice-length provenance cases"
    )]
    fn metadata_interval_inner(
        &self,
        cx: BuildCx<'_>,
        pointer: ValueId,
        bits: u32,
        depth: u8,
    ) -> WIv {
        let max = width_max(bits);
        let mut pointer = self.canon(pointer);
        let mut trim = 0u128;
        for _ in 0..8 {
            if let Some(&c) = self.vec_const_len.get(&pointer) {
                return WIv::point(c.saturating_sub(trim).min(max));
            }
            if let Some(&(_, shl_bits)) = self.vec_one_shl_len.get(&pointer) {
                let hi = if shl_bits >= 2 && shl_bits <= bits {
                    1u128 << (shl_bits - 1)
                } else {
                    max
                };
                return WIv {
                    lo: 1u128.saturating_sub(trim),
                    hi: hi.saturating_sub(trim),
                };
            }
            let ptr_ty = cx.func.values[pointer].ty;
            match cx.def_use.def_kind(cx.func, pointer) {
                Some(OpKind::Const(ConstTree::StaticSlice { length, .. })) => {
                    return WIv::point(u128::from(*length).saturating_sub(trim).min(max));
                }
                Some(OpKind::Const(ConstTree::Slice(items))) => {
                    return WIv::point((items.len() as u128).saturating_sub(trim).min(max));
                }
                Some(OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Static { definition, .. },
                    offset: 0,
                })) => {
                    if let Some(&len) = cx
                        .arena_facts
                        .and_then(|af| af.static_array_lens.get(definition))
                    {
                        return WIv::point(len.saturating_sub(trim).min(max));
                    }
                }
                Some(OpKind::SliceView { len, .. }) => {
                    let Some(mut iv) = self.base_interval(*len) else {
                        return self.metadata_bound(cx, pointer, bits);
                    };
                    iv.lo = iv.lo.saturating_sub(trim);
                    iv.hi = iv.hi.saturating_sub(trim);
                    return iv;
                }
                Some(OpKind::Aggregate { ty, fields, .. })
                    if fields.len() == 2 && is_slice_ptr(cx.table, *ty) =>
                {
                    let Some(mut iv) = self.base_interval(fields[1]) else {
                        return self.metadata_bound(cx, pointer, bits);
                    };
                    iv.lo = iv.lo.saturating_sub(trim);
                    iv.hi = iv.hi.saturating_sub(trim);
                    return iv;
                }
                Some(OpKind::Intrinsic { name, args, .. })
                    if args.len() == 2
                        && is_slice_ptr(cx.table, ptr_ty)
                        && self.widths[args[1].0 as usize] == Some(bits)
                        && cx
                            .interns
                            .is_some_and(|i| i.str(*name) == Some("aggregate_raw_ptr")) =>
                {
                    let Some(mut iv) = self.base_interval(args[1]) else {
                        return self.metadata_bound(cx, pointer, bits);
                    };
                    iv.lo = iv.lo.saturating_sub(trim);
                    iv.hi = iv.hi.saturating_sub(trim);
                    return iv;
                }
                Some(OpKind::Intrinsic { name, args, .. })
                    if args.len() == 1
                        && cx.interns.is_some_and(|i| {
                            matches!(i.str(*name), Some("transmute" | "transmute_unchecked"))
                        })
                        && same_slice_or_str_ptr(cx.table, ptr_ty, cx.func.values[args[0]].ty) =>
                {
                    pointer = self.canon(args[0]);
                }
                Some(OpKind::Field {
                    base,
                    variant,
                    field,
                }) if is_slice_ptr(cx.table, ptr_ty) => {
                    let b = self.canon(*base);
                    if let Some(OpKind::Aggregate {
                        variant: agg_v,
                        active_field: None,
                        fields,
                        ..
                    }) = cx.def_use.def_kind(cx.func, b)
                    {
                        if variant.unwrap_or(0) == *agg_v
                            && !self.aggregate_base_is_mutated(cx.func, b)
                        {
                            if let Some(&elem) = fields.get(*field as usize) {
                                if same_slice_or_str_ptr(cx.table, ptr_ty, cx.func.values[elem].ty)
                                {
                                    pointer = self.canon(elem);
                                    continue;
                                }
                            }
                        }
                    }
                    break;
                }
                Some(OpKind::Convert { v: source, .. })
                    if same_slice_or_str_ptr(cx.table, ptr_ty, cx.func.values[*source].ty) =>
                {
                    pointer = self.canon(*source);
                }
                Some(OpKind::Call {
                    callee:
                        Callee::Runtime {
                            member,
                            sysroot: true,
                        },
                    semantic: CallSemantic::RawParts,
                    args,
                    ..
                }) if args.len() == 2
                    && is_slice_ptr(cx.table, ptr_ty)
                    && self.widths[args[1].0 as usize] == Some(bits)
                    && cx
                        .interns
                        .is_none_or(|i| i.str(*member) == Some("slice_from_parts")) =>
                {
                    let Some(mut iv) = self.base_interval(args[1]) else {
                        return self.metadata_bound(cx, pointer, bits);
                    };
                    iv.lo = iv.lo.saturating_sub(trim);
                    iv.hi = iv.hi.saturating_sub(trim);
                    return iv;
                }
                Some(OpKind::Call {
                    callee:
                        Callee::Runtime {
                            member,
                            sysroot: true,
                        },
                    semantic: CallSemantic::Ordinary | CallSemantic::RawParts,
                    args,
                    ..
                }) if args.len() == 1
                    && same_slice_ptr(cx.table, ptr_ty, cx.func.values[args[0]].ty)
                    && cx
                        .interns
                        .is_none_or(|i| i.str(*member) == Some("byte_slice_ref")) =>
                {
                    pointer = self.canon(args[0]);
                }
                Some(
                    OpKind::BorrowView {
                        root: Root::Value(source),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(source),
                        path,
                        ..
                    },
                ) => match path.as_slice() {
                    [Proj::Deref] => pointer = self.canon(*source),
                    [Proj::Deref, Proj::Subslice {
                        from,
                        to,
                        from_end: false,
                    }] => {
                        return WIv::point(u128::from(to.saturating_sub(*from)).min(max));
                    }
                    [Proj::Deref, Proj::Subslice {
                        from,
                        to,
                        from_end: true,
                    }] => {
                        let Some(next) = trim.checked_add(u128::from(*from) + u128::from(*to))
                        else {
                            return WIv::full(max);
                        };
                        trim = next;
                        pointer = self.canon(*source);
                    }
                    _ => break,
                },
                Some(OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: source,
                    from,
                    to,
                }) if is_slice_ptr(cx.table, *to) => {
                    if let Some(arr_len) = array_pointer_length(cx.table, *from) {
                        return WIv::point(u128::from(arr_len).saturating_sub(trim).min(max));
                    }
                    if same_slice_or_str_ptr(cx.table, *to, *from) {
                        pointer = self.canon(*source);
                        continue;
                    }
                    break;
                }
                Some(OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::Transmute,
                    v: source,
                    from,
                    to,
                }) if same_slice_or_str_ptr(cx.table, *to, *from) => {
                    pointer = self.canon(*source);
                }
                Some(OpKind::Copy(source) | OpKind::Move(source)) => {
                    pointer = self.canon(*source);
                }
                None if depth > 0 => {
                    if let Some((blk, pos)) = cx.def_use.param_site(pointer) {
                        if blk.0 != 0 {
                            let preds = &cx.cfg.preds[blk.0 as usize];
                            if !preds.is_empty() {
                                let mut joined: Option<WIv> = None;
                                let mut complete = true;
                                for &pred in preds {
                                    let mut saw_edge = false;
                                    let mut visit_edge = |target: RBlockId, args: &[ValueId]| {
                                        if target != blk {
                                            return;
                                        }
                                        saw_edge = true;
                                        if let Some(&arg) = args.get(pos) {
                                            let iv = self.metadata_interval_inner(
                                                cx,
                                                arg,
                                                bits,
                                                depth - 1,
                                            );
                                            joined = Some(match joined {
                                                Some(acc) => acc.join(iv),
                                                None => iv,
                                            });
                                        } else {
                                            complete = false;
                                        }
                                    };
                                    match &cx.func.blocks[pred].term {
                                        RTerm::Goto(t, args) => visit_edge(*t, args),
                                        RTerm::Switch { cases, default, .. } => {
                                            for &(_, t, ref args) in cases {
                                                visit_edge(t, args);
                                            }
                                            visit_edge(default.0, &default.1);
                                        }
                                        RTerm::Invoke { normal, unwind, .. } => {
                                            visit_edge(normal.0, &normal.1);
                                            visit_edge(unwind.0, &unwind.1);
                                        }
                                        _ => {}
                                    }
                                    if !saw_edge {
                                        complete = false;
                                    }
                                }
                                if complete {
                                    if let Some(mut iv) = joined {
                                        iv.lo = iv.lo.saturating_sub(trim);
                                        iv.hi = iv.hi.saturating_sub(trim);
                                        return iv;
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
                _ => break,
            }
        }
        let mut iv = self.metadata_bound(cx, pointer, bits);
        iv.lo = iv.lo.saturating_sub(trim);
        iv.hi = iv.hi.saturating_sub(trim);
        iv
    }

    fn aggregate_base_is_mutated(&self, func: &Func, base_canon: ValueId) -> bool {
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::SetField { base, .. } if self.canon(*base) == base_canon => {
                        return true;
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        mutable: true,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(v),
                        ..
                    } if self.canon(*v) == base_canon => {
                        return true;
                    }
                    _ => {}
                }
            }
        }
        false
    }
}

/// Independent check for whether an observable or length-mutating effect sits between
/// `(guard_block, assert_pos)` and `(site_block, site_pos)` on any path avoiding `guard_block`.
#[allow(
    clippy::too_many_arguments,
    reason = "tracks guard block, assert position, site block/pos, and IR context for path effect search"
)]
pub(super) fn effect_between_site(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
    cfg: &Cfg,
    guard_block: RBlockId,
    assert_pos: Option<usize>,
    site_block: RBlockId,
    site_pos: usize,
) -> bool {
    let from = assert_pos.map_or(0, |i| i + 1);
    let effectful = |op: &Op| is_effectful_for_bounds(func, table, interns, effects, op);
    let start_blk = &func.blocks[guard_block];
    if guard_block == site_block {
        if site_pos <= from {
            return false;
        }
        return start_blk
            .all_ops()
            .skip(from)
            .take(site_pos - from)
            .any(effectful);
    }
    if start_blk.all_ops().skip(from).any(effectful) {
        return true;
    }
    let forward = flood_avoid(func, cfg, guard_block, guard_block, true);
    let backward = flood_avoid(func, cfg, guard_block, site_block, false);
    for &mid in forward.intersection(&backward) {
        if mid == site_block.0 {
            continue;
        }
        if func.blocks[RBlockId(mid)].all_ops().any(effectful) {
            return true;
        }
    }
    let assert_blk = &func.blocks[site_block];
    if assert_blk.all_ops().take(site_pos).any(effectful) {
        return true;
    }
    if flood_avoid(func, cfg, guard_block, site_block, true).contains(&site_block.0) {
        return assert_blk.all_ops().skip(site_pos).any(effectful);
    }
    false
}

pub(super) fn is_effectful_for_bounds(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
    op: &Op,
) -> bool {
    if op_purity(&op.kind) != Purity::Effect {
        return false;
    }
    let is_read_only_callee = |link_name| {
        interns
            .zip(effects)
            .and_then(|(i, e)| e.callee(i, link_name))
            .is_some_and(|summary| summary.purity <= EffectsPurity::Read)
    };
    let safe = match &op.kind {
        OpKind::Assert { .. }
        | OpKind::Drop {
            glue: DropGlue::None,
            ..
        }
        | OpKind::CellAlloc(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::Materialize(_)
        | OpKind::Convert { .. } => true,
        OpKind::Drop {
            glue: DropGlue::Direct { link_name, .. },
            ..
        } => is_read_only_callee(*link_name),
        OpKind::CellStore { cell, .. } => !is_global_vec_ty(table, func.cells[*cell].ty),
        OpKind::SetField { base, .. } => !is_global_vec_ty(table, func.values[*base].ty),
        OpKind::StoreThrough { ptr, .. } => table
            .pointee(func.values[*ptr].ty)
            .is_none_or(|pt| !is_global_vec_ty(table, pt)),
        OpKind::Call {
            callee, semantic, ..
        } => {
            is_len_preserving_call(*semantic)
                || (*semantic == CallSemantic::Ordinary
                    && matches!(
                        callee,
                        Callee::Direct { link_name, .. } if is_read_only_callee(*link_name)
                    ))
        }
        OpKind::Intrinsic { name, .. } => interns.and_then(|i| i.str(*name)).is_some_and(|n| {
            matches!(
                n,
                "rotate_left"
                    | "rotate_right"
                    | "wrapping_add"
                    | "wrapping_sub"
                    | "wrapping_mul"
                    | "saturating_add"
                    | "saturating_sub"
                    | "disjoint_bitor"
                    | "add_with_overflow"
                    | "sub_with_overflow"
                    | "mul_with_overflow"
                    | "ctlz"
                    | "cttz"
                    | "ctpop"
                    | "bswap"
                    | "bitreverse"
            )
        }),
        _ => false,
    };
    !safe
}

fn flood_avoid(
    func: &Func,
    cfg: &Cfg,
    avoid: RBlockId,
    from: RBlockId,
    forward: bool,
) -> BTreeSet<u32> {
    let mut seen: BTreeSet<u32> = BTreeSet::new();
    let mut queue: VecDeque<u32> = VecDeque::new();
    let push = |next: u32, seen: &mut BTreeSet<u32>, queue: &mut VecDeque<u32>| {
        if next != avoid.0 && seen.insert(next) {
            queue.push_back(next);
        }
    };
    if forward {
        for succ in func.blocks[from].term.successors() {
            push(succ.0, &mut seen, &mut queue);
        }
        while let Some(at) = queue.pop_front() {
            for succ in func.blocks[RBlockId(at)].term.successors() {
                push(succ.0, &mut seen, &mut queue);
            }
        }
    } else {
        if from != avoid {
            seen.insert(from.0);
            queue.push_back(from.0);
        }
        while let Some(at) = queue.pop_front() {
            for &pred in &cfg.preds[at as usize] {
                push(pred.0, &mut seen, &mut queue);
            }
        }
    }
    seen
}

fn binary_iv(op: BinaryOp, l: WIv, r: WIv, max: u128) -> WIv {
    let full = WIv::full(max);
    match op {
        BinaryOp::Add | BinaryOp::AddUnchecked => match l.hi.checked_add(r.hi) {
            Some(hi) if hi <= max => WIv {
                lo: l.lo + r.lo,
                hi,
            },
            _ => full,
        },
        BinaryOp::Sub | BinaryOp::SubUnchecked => {
            if l.lo >= r.hi {
                WIv {
                    lo: l.lo - r.hi,
                    hi: l.hi - r.lo,
                }
            } else {
                full
            }
        }
        BinaryOp::Mul | BinaryOp::MulUnchecked => match l.hi.checked_mul(r.hi) {
            Some(hi) if hi <= max => WIv {
                lo: l.lo.saturating_mul(r.lo),
                hi,
            },
            _ => full,
        },
        BinaryOp::Div => {
            if r.lo >= 1 {
                WIv {
                    lo: l.lo / r.hi,
                    hi: l.hi / r.lo,
                }
            } else {
                full
            }
        }
        BinaryOp::Rem => {
            if r.lo >= 1 {
                WIv {
                    lo: 0,
                    hi: (r.hi - 1).min(l.hi),
                }
            } else {
                full
            }
        }
        BinaryOp::BitAnd => WIv {
            lo: 0,
            hi: l.hi.min(r.hi),
        },
        BinaryOp::BitOr | BinaryOp::BitXor => {
            let cover = l.hi.max(r.hi);
            WIv {
                lo: 0,
                hi: if cover == 0 {
                    0
                } else {
                    u128::MAX >> cover.leading_zeros()
                },
            }
        }
        BinaryOp::Shr | BinaryOp::ShrUnchecked => {
            if r.lo == r.hi && r.lo < 128 {
                WIv {
                    lo: l.lo >> r.lo,
                    hi: l.hi >> r.lo,
                }
            } else {
                WIv { lo: 0, hi: l.hi }
            }
        }
        _ => full,
    }
}

fn is_immut_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { mutable: false, .. })
    )
}

fn is_len_preserving_call(semantic: CallSemantic) -> bool {
    matches!(
        semantic,
        CallSemantic::Standard(
            StandardOperation::VecLen
                | StandardOperation::VecIsEmpty
                | StandardOperation::VecCapacity
                | StandardOperation::NativeVecCapacity
                | StandardOperation::VecAsSlice
                | StandardOperation::NativeVecAsSlice
                | StandardOperation::VecAsMutSlice
                | StandardOperation::NativeVecAsMutSlice
                | StandardOperation::VecIndex
                | StandardOperation::VecIndexMut
                | StandardOperation::VecIter
                | StandardOperation::VecIterMut
                | StandardOperation::VecClone
                | StandardOperation::VecDrop
                | StandardOperation::VecReserve
                | StandardOperation::VecReserveExact
                | StandardOperation::NativeVecReserve
                | StandardOperation::NativeVecReserveExact
                | StandardOperation::NativeVecTryReserve
                | StandardOperation::NativeVecTryReserveExact
                | StandardOperation::VecShrinkToFit
                | StandardOperation::NativeVecShrinkTo
                | StandardOperation::NativeVecTryShrinkTo
                | StandardOperation::SliceSwap
                | StandardOperation::SliceSort
                | StandardOperation::SliceSortCmp
        )
    )
}

fn slice_elem(table: &TypeTable, ty: TypeId) -> Option<Option<TypeId>> {
    let pt = table.pointee(ty)?;
    match table.get(table.peeled(pt)).map(|d| &d.kind) {
        Some(TypeKind::Slice(e)) => Some(Some(*e)),
        Some(TypeKind::Str) => Some(None),
        _ => None,
    }
}

fn is_slice_ptr(table: &TypeTable, ty: TypeId) -> bool {
    slice_elem(table, ty).is_some()
}

fn array_pointer_length(table: &TypeTable, ty: TypeId) -> Option<u64> {
    let pointee = table.pointee(ty)?;
    match table.get(table.peeled(pointee)).map(|d| &d.kind) {
        Some(TypeKind::Array { length, .. }) => Some(*length),
        _ => None,
    }
}

fn same_slice_ptr(table: &TypeTable, a: TypeId, b: TypeId) -> bool {
    matches!(
        (slice_elem(table, a), slice_elem(table, b)),
        (Some(Some(ea)), Some(Some(eb))) if table.peeled(ea) == table.peeled(eb)
    )
}

fn same_slice_or_str_ptr(table: &TypeTable, a: TypeId, b: TypeId) -> bool {
    match (slice_elem(table, a), slice_elem(table, b)) {
        (Some(Some(ea)), Some(Some(eb))) => table.peeled(ea) == table.peeled(eb),
        (Some(None), Some(None)) => true,
        (Some(None), Some(Some(elem))) | (Some(Some(elem)), Some(None)) => {
            table.int_info(table.peeled(elem)) == Some((false, 8))
        }
        _ => false,
    }
}

fn scan_vec_roots(cx: BuildCx<'_>) -> VecMetaTracker {
    let func = cx.func;
    let table = cx.table;
    let interns = cx.interns;

    let mut cell_borrows: BTreeMap<ValueId, CellId> = BTreeMap::new();
    let mut cell_store_cnt: BTreeMap<CellId, usize> = BTreeMap::new();
    let mut cell_len_mutated: BTreeSet<CellId> = BTreeSet::new();

    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                } if is_global_vec_ty(table, func.cells[*c].ty) => {
                    if path.is_empty() {
                        if let Some(res) = op.result {
                            cell_borrows.insert(res, *c);
                        }
                    } else if !interns.is_some_and(|i| {
                        matches!(path.as_slice(), [Proj::Field { field, .. }] if is_vec_len_field(table, i, func.cells[*c].ty, *field))
                    }) {
                        cell_len_mutated.insert(*c);
                    }
                }
                OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } if is_global_vec_ty(table, func.cells[*c].ty) => {
                    cell_len_mutated.insert(*c);
                }
                OpKind::CellStore { cell, .. } if is_global_vec_ty(table, func.cells[*cell].ty) => {
                    let entry = cell_store_cnt.entry(*cell).or_insert(0);
                    *entry += 1;
                    if *entry > 1 {
                        cell_len_mutated.insert(*cell);
                    }
                }
                _ => {}
            }
        }
    }
    for &b in &cx.cfg.doms.rpo {
        for op in func.blocks[b].all_ops() {
            let Some(res) = op.result else { continue };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) => {
                    if let Some(&cid) = cell_borrows.get(s) {
                        cell_borrows.insert(res, cid);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    ..
                } if matches!(path.as_slice(), [] | [Proj::Deref]) => {
                    if let Some(&cid) = cell_borrows.get(s) {
                        cell_borrows.insert(res, cid);
                    }
                }
                _ => {}
            }
        }
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call { semantic, args, .. } => {
                    for &a in args {
                        if let Some(&cid) = cell_borrows.get(&a) {
                            if !is_len_preserving_call(*semantic)
                                && !is_immut_ref_ty(table, func.values[a].ty)
                            {
                                cell_len_mutated.insert(cid);
                            }
                        }
                    }
                }
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::BorrowView {
                    root: Root::Value(_),
                    path,
                    ..
                } if matches!(path.as_slice(), [] | [Proj::Deref]) => {}
                _ => {
                    op.kind.for_each_use(|u| {
                        if let Some(&cid) = cell_borrows.get(&u) {
                            cell_len_mutated.insert(cid);
                        }
                    });
                }
            }
        }
    }

    let mut val_vec_root: BTreeMap<ValueId, WVecRootKey> = BTreeMap::new();
    for (pi, &pv) in func.params.iter().enumerate() {
        let pty = func.values[pv].ty;
        if is_global_vec_ty(table, pty)
            || table
                .pointee(pty)
                .is_some_and(|pt| is_global_vec_ty(table, pt))
        {
            val_vec_root.insert(pv, WVecRootKey::Param(pi));
        }
    }
    for (&bv, &cid) in &cell_borrows {
        val_vec_root.insert(bv, WVecRootKey::Cell(cid));
    }
    for &b in &cx.cfg.doms.rpo {
        for &param in &func.blocks[b].params {
            if b.0 != 0 && is_global_vec_ty(table, func.values[param].ty) {
                val_vec_root.insert(param, WVecRootKey::Value(param));
            }
        }
        for op in func.blocks[b].all_ops() {
            let Some(res) = op.result else { continue };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) => {
                    if let Some(&rk) = val_vec_root.get(s) {
                        val_vec_root.insert(res, rk);
                    }
                }
                OpKind::CellLoad(c) if is_global_vec_ty(table, func.cells[*c].ty) => {
                    val_vec_root.insert(res, WVecRootKey::Cell(*c));
                }
                OpKind::Call { .. } if is_global_vec_ty(table, func.values[res].ty) => {
                    val_vec_root.insert(res, WVecRootKey::Value(res));
                }
                OpKind::BorrowView { root, path, .. } => match (root, path.as_slice()) {
                    (Root::Value(v), [Proj::Deref] | []) => {
                        if let Some(&rk) = val_vec_root.get(v) {
                            val_vec_root.insert(res, rk);
                        }
                    }
                    (
                        Root::Value(v),
                        [Proj::Deref, Proj::Field { field, ty }] | [Proj::Field { field, ty }],
                    ) if is_global_vec_ty(table, *ty) => {
                        if let Some(pi) = func.params.iter().position(|&p| p == *v) {
                            val_vec_root.insert(res, WVecRootKey::ParamField(pi, *field));
                        }
                    }
                    (Root::Cell(c), [Proj::Field { field, ty }])
                        if is_global_vec_ty(table, *ty) =>
                    {
                        val_vec_root.insert(res, WVecRootKey::CellField(*c, *field));
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    }

    let mut root_len_mutated: BTreeSet<WVecRootKey> = cell_len_mutated
        .iter()
        .copied()
        .map(WVecRootKey::Cell)
        .collect();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call { semantic, args, .. } => {
                    if !is_len_preserving_call(*semantic) {
                        for &a in args {
                            if let Some(&rk) = val_vec_root.get(&a) {
                                if !is_immut_ref_ty(table, func.values[a].ty) {
                                    root_len_mutated.insert(rk);
                                }
                            }
                        }
                        if !matches!(semantic, CallSemantic::Standard(_)) {
                            for &a in args {
                                let aty = func.values[a].ty;
                                if matches!(
                                    table.get(table.peeled(aty)).map(|d| &d.kind),
                                    Some(TypeKind::Reference { mutable: true, .. })
                                ) {
                                    if let Some(pi) = func.params.iter().position(|&p| p == a) {
                                        for rk in val_vec_root.values() {
                                            if matches!(rk, WVecRootKey::ParamField(p, _) if *p == pi)
                                            {
                                                root_len_mutated.insert(*rk);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::SetField { base, .. } => {
                    if let Some(&rk) = val_vec_root.get(base) {
                        root_len_mutated.insert(rk);
                    }
                }
                OpKind::StoreThrough { ptr, .. } => {
                    if let Some(&rk) = val_vec_root.get(ptr) {
                        root_len_mutated.insert(rk);
                    }
                }
                OpKind::RawView { root, .. } => match root {
                    Root::Cell(c) => {
                        root_len_mutated.insert(WVecRootKey::Cell(*c));
                    }
                    Root::Value(v) => {
                        if let Some(&rk) = val_vec_root.get(v) {
                            root_len_mutated.insert(rk);
                        }
                    }
                },
                _ => {}
            }
        }
    }

    let mut param_eq_slice_len: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    if let Some(af) = cx.arena_facts {
        if let Some(eqs) = af.param_slice_eq_len.get(&func.item) {
            for eq in eqs {
                if let (Some(&va), Some(&vb)) =
                    (func.params.get(eq.param_a), func.params.get(eq.param_b))
                {
                    param_eq_slice_len.insert(vb, va);
                }
            }
        }
    }

    VecMetaTracker {
        vec_dyn_len: BTreeMap::new(),
        vec_const_len: BTreeMap::new(),
        vec_one_shl_len: BTreeMap::new(),
        cell_dyn_len: BTreeMap::new(),
        cell_const_len: BTreeMap::new(),
        cell_one_shl_len: BTreeMap::new(),
        cell_borrows,
        cell_len_mutated,
        val_vec_root,
        root_len_mutated,
        unmutated_root_len: BTreeMap::new(),
        block_root_len: BTreeMap::new(),
        param_eq_slice_len,
    }
}

impl VecMetaTracker {
    fn dyn_len(&self, v: ValueId, cv: ValueId) -> Option<ValueId> {
        self.vec_dyn_len
            .get(&v)
            .or_else(|| self.vec_dyn_len.get(&cv))
            .copied()
    }

    fn propagate_val(&mut self, from: ValueId, canon_from: ValueId, to: ValueId) {
        if let Some(dl) = self.dyn_len(from, canon_from) {
            self.vec_dyn_len.insert(to, dl);
        }
        if let Some(&cl) = self
            .vec_const_len
            .get(&from)
            .or_else(|| self.vec_const_len.get(&canon_from))
        {
            self.vec_const_len.insert(to, cl);
        }
        if let Some(&sl) = self
            .vec_one_shl_len
            .get(&from)
            .or_else(|| self.vec_one_shl_len.get(&canon_from))
        {
            self.vec_one_shl_len.insert(to, sl);
        }
    }

    fn store_to_cell(&mut self, cell: CellId, v: ValueId, cv: ValueId) {
        if !self.cell_len_mutated.contains(&cell) {
            if let Some(dl) = self.dyn_len(v, cv) {
                self.cell_dyn_len.insert(cell, dl);
            }
            if let Some(&cl) = self
                .vec_const_len
                .get(&v)
                .or_else(|| self.vec_const_len.get(&cv))
            {
                self.cell_const_len.insert(cell, cl);
            }
            if let Some(&sl) = self
                .vec_one_shl_len
                .get(&v)
                .or_else(|| self.vec_one_shl_len.get(&cv))
            {
                self.cell_one_shl_len.insert(cell, sl);
            }
        } else {
            self.block_root_len.remove(&WVecRootKey::Cell(cell));
        }
    }

    fn load_from_cell(&mut self, cell: CellId, to: ValueId) {
        if let Some(&dl) = self.cell_dyn_len.get(&cell) {
            self.vec_dyn_len.insert(to, dl);
        }
        if let Some(&cl) = self.cell_const_len.get(&cell) {
            self.vec_const_len.insert(to, cl);
        }
        if let Some(&sl) = self.cell_one_shl_len.get(&cell) {
            self.vec_one_shl_len.insert(to, sl);
        }
    }

    fn resolve_vec_len(
        &mut self,
        canon: &[ValueId],
        vec_val: ValueId,
        result: ValueId,
    ) -> Option<ValueId> {
        let cv = canon[vec_val.0 as usize];
        if let Some(dl) = self.dyn_len(vec_val, cv) {
            return Some(canon[dl.0 as usize]);
        }
        if let Some(&cl) = self
            .vec_const_len
            .get(&vec_val)
            .or_else(|| self.vec_const_len.get(&cv))
        {
            self.vec_const_len.insert(result, cl);
        }
        if let Some(&sl) = self
            .vec_one_shl_len
            .get(&vec_val)
            .or_else(|| self.vec_one_shl_len.get(&cv))
        {
            self.vec_one_shl_len.insert(result, sl);
        }
        if let Some(&rk) = self
            .val_vec_root
            .get(&vec_val)
            .or_else(|| self.val_vec_root.get(&cv))
        {
            return self.unify_root_len(canon, rk, result);
        }
        None
    }

    fn unify_root_len(
        &mut self,
        canon: &[ValueId],
        rk: WVecRootKey,
        result: ValueId,
    ) -> Option<ValueId> {
        if !self.root_len_mutated.contains(&rk) {
            if let WVecRootKey::Cell(c) = rk {
                if let Some(&cl) = self.cell_const_len.get(&c) {
                    self.vec_const_len.insert(result, cl);
                }
                if let Some(&sl) = self.cell_one_shl_len.get(&c) {
                    self.vec_one_shl_len.insert(result, sl);
                }
                if let Some(&dl) = self.cell_dyn_len.get(&c) {
                    return Some(canon[dl.0 as usize]);
                }
            }
            let entry = *self.unmutated_root_len.entry(rk).or_insert(result);
            return Some(canon[entry.0 as usize]);
        }
        let entry = *self.block_root_len.entry(rk).or_insert(result);
        Some(canon[entry.0 as usize])
    }

    fn apply_return_vec_len(
        &mut self,
        iv: &WitnessIntervals,
        cx: BuildCx<'_>,
        result: ValueId,
        args: &[ValueId],
        summary: &ReturnVecLen,
    ) {
        match summary {
            ReturnVecLen::Const(c) => {
                self.vec_const_len.insert(result, *c);
            }
            ReturnVecLen::Param(k) => {
                if let Some(&ak) = args.get(*k) {
                    self.vec_dyn_len.insert(result, iv.canon(ak));
                }
            }
            ReturnVecLen::ParamSliceLen(k) => {
                if let Some(&ak) = args.get(*k) {
                    if let Some(&dl) = self.vec_dyn_len.get(&ak) {
                        self.vec_dyn_len.insert(result, dl);
                    }
                }
            }
            ReturnVecLen::OneShlParam { shift_param, bits } => {
                if let Some(&ak) = args.get(*shift_param) {
                    self.vec_one_shl_len.insert(result, (iv.canon(ak), *bits));
                }
            }
            ReturnVecLen::CondBoolParam {
                cond_param,
                when_true,
                when_false,
            } => {
                if let Some(&cv) = args.get(*cond_param) {
                    match cx.def_use.def_kind(cx.func, iv.canon(cv)) {
                        Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. })) => {
                            self.apply_return_vec_len(iv, cx, result, args, when_true);
                        }
                        Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. })) => {
                            self.apply_return_vec_len(iv, cx, result, args, when_false);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}
