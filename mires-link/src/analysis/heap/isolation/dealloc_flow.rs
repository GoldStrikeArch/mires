//! Bounded non-mutating dealloc/expose cast-flow verifier (`DeallocFlowWalker`) and structural
//! same-element cast predicate.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, RBlockId, RCallee, RTerm, Root, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CallSemantic, CastKind, DropGlue, StandardOperation};
use mires_object::jir::types::{AdtKind, TypeId, TypeKind, TypeTable};

use crate::analysis::reach::InterceptedOpPolicy;
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;

use super::dyn_bytes::is_raw_dealloc_shim;
use super::prov::{is_single_field_wrapper, ty_contains_adt_by_value, FnProvInfo};
use super::AdtTarget;
use crate::analysis::heap::boxes::target_is_dynamic;
use crate::analysis::heap::{item_std_op, peel_ptr_pointee};

/// Whether `start` (the result of casting `*mut T -> *mut u8` / `*mut ()`, or a callee
/// parameter receiving it) only flows into non-mutating dealloc / comparison sinks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NonMutatingCastFlow {
    /// Only reaches non-mutating dealloc / comparison sinks and never flows to `Return`.
    SinkOnly,
    /// Never dereferences, mutates, or escapes memory, but may flow to the function's `Return`.
    MayReturn,
    /// May read/write memory, escape to an unverified call/term, or exceed recursion depth.
    Escapes,
}

const MAX_DEALLOC_FLOW_DEPTH: u8 = 4;

pub(super) struct DeallocFlowCx<'a, F> {
    pub(super) link_table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub(super) prov_info_map: &'a BTreeMap<JsName, FnProvInfo>,
    pub(super) policy: InterceptedOpPolicy,
}

struct DeallocFlowWalker<'a, F> {
    cx: &'a DeallocFlowCx<'a, F>,
    func: &'a Func,
    reached: &'a [RBlockId],
    interns: &'a Interns,
    depth: u8,
    allow_expose: bool,
    cell_addr_taken: Vec<bool>,
    tracked: BTreeSet<ValueId>,
    queue: VecDeque<ValueId>,
    tracked_cells: BTreeSet<CellId>,
    may_return: bool,
}

impl<'a, F: std::borrow::Borrow<Func>> DeallocFlowWalker<'a, F> {
    fn classify(
        cx: &'a DeallocFlowCx<'a, F>,
        func: &'a Func,
        reached: &'a [RBlockId],
        interns: &'a Interns,
        start: ValueId,
        depth: u8,
        allow_expose: bool,
    ) -> NonMutatingCastFlow {
        if depth > MAX_DEALLOC_FLOW_DEPTH {
            return NonMutatingCastFlow::Escapes;
        }
        let cell_addr_taken = scan_cell_addr_taken(func, reached);
        let mut tracked = BTreeSet::new();
        let mut queue = VecDeque::new();
        tracked.insert(start);
        queue.push_back(start);
        let mut walker = Self {
            cx,
            func,
            reached,
            interns,
            depth,
            allow_expose,
            cell_addr_taken,
            tracked,
            queue,
            tracked_cells: BTreeSet::new(),
            may_return: false,
        };
        walker.run()
    }

    fn enqueue(&mut self, v: ValueId) {
        if self.tracked.insert(v) {
            self.queue.push_back(v);
        }
    }

    fn run(&mut self) -> NonMutatingCastFlow {
        while let Some(cur) = self.queue.pop_front() {
            for &b_id in self.reached {
                let Some(block) = self.func.blocks.get(b_id) else {
                    continue;
                };
                if !self.step_block_term(block, cur) {
                    return NonMutatingCastFlow::Escapes;
                }
                for op in block.all_ops() {
                    if !op.kind.uses().contains(&cur) {
                        continue;
                    }
                    if !self.step_op(op, cur) {
                        return NonMutatingCastFlow::Escapes;
                    }
                }
            }
        }
        if self.may_return {
            NonMutatingCastFlow::MayReturn
        } else {
            NonMutatingCastFlow::SinkOnly
        }
    }

    fn enqueue_edge_targets(&mut self, term: &RTerm, cur: ValueId) {
        for (target, edge_args) in term.edges() {
            if let Some(tblock) = self.func.blocks.get(target) {
                for (param, arg) in tblock.params.iter().zip(edge_args) {
                    if *arg == cur {
                        self.enqueue(*param);
                    }
                }
            }
        }
    }

    /// Follow SSA block-parameter edges (`Goto`/`Switch`/`Invoke` normal/unwind args); allow
    /// `Return` only for `depth > 0` (caller keeps tracking `call.result`), and reject `Throw`
    /// escapes or `Switch` scrutinee uses.
    fn step_block_term(&mut self, block: &mires_jir_ssa::repr::RBlock, cur: ValueId) -> bool {
        match &block.term {
            RTerm::Return(Some(v)) => {
                if *v == cur {
                    if self.depth == 0 {
                        return false;
                    }
                    self.may_return = true;
                }
                true
            }
            RTerm::Throw(Some(v)) => *v != cur,
            RTerm::Switch { scrut, .. } => {
                if *scrut == cur {
                    return false;
                }
                self.enqueue_edge_targets(&block.term, cur);
                true
            }
            RTerm::Goto(_) | RTerm::Invoke { .. } => {
                self.enqueue_edge_targets(&block.term, cur);
                true
            }
            RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => true,
        }
    }

    fn step_op(&mut self, op: &Op, cur: ValueId) -> bool {
        let table = &self.interns.types;
        match &op.kind {
            OpKind::CellStore { cell, v } => self.step_cell_store(*cell, *v, cur),
            OpKind::Copy(_) | OpKind::Move(_) => {
                if let Some(res) = op.result {
                    self.enqueue(res);
                }
                true
            }
            OpKind::Aggregate { ty, fields, .. } => {
                self.step_aggregate(op.result, *ty, fields, cur)
            }
            OpKind::Field { base, .. } => {
                if *base == cur
                    && self
                        .func
                        .ty(*base)
                        .is_some_and(|bt| is_single_field_wrapper(table, bt))
                {
                    if let Some(res) = op.result {
                        self.enqueue(res);
                    }
                    true
                } else {
                    false
                }
            }
            OpKind::Cast { kind, from, to, .. } => self.step_cast(op.result, kind, *from, *to),
            OpKind::Drop { glue, .. } => matches!(glue, DropGlue::None),
            OpKind::Binary { op: bop, .. } => matches!(
                bop,
                BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
                    | BinaryOp::Cmp
            ),
            OpKind::Intrinsic { name, .. } => {
                matches!(self.interns.str(*name), Some("ptr_guaranteed_cmp"))
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => self.step_call(op.result, callee, args, semantic, cur),
            // Fail closed: any other op using the cast pointer may read, write, or escape.
            OpKind::Const(_)
            | OpKind::Repeat { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Unary { .. }
            | OpKind::Host { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => false,
        }
    }

    fn step_cell_store(&mut self, cell: CellId, v: ValueId, cur: ValueId) -> bool {
        if v != cur || self.cell_addr_taken[cell.0 as usize] {
            return false;
        }
        if self.tracked_cells.insert(cell) {
            for &cb_id in self.reached {
                if let Some(cblock) = self.func.blocks.get(cb_id) {
                    for cop in cblock.all_ops() {
                        if let OpKind::CellLoad(c) = &cop.kind {
                            if *c == cell {
                                if let Some(res) = cop.result {
                                    self.enqueue(res);
                                }
                            }
                        }
                    }
                }
            }
        }
        true
    }

    fn step_aggregate(
        &mut self,
        result: Option<ValueId>,
        ty: TypeId,
        fields: &[ValueId],
        cur: ValueId,
    ) -> bool {
        let table = &self.interns.types;
        if is_single_field_wrapper(table, ty) {
            if let Some(res) = result {
                self.enqueue(res);
            }
            return true;
        }
        let Some(agg) = result else {
            return true;
        };
        // Allow packing into a local tuple/struct (e.g. `Weak::into_raw_with_allocator`'s
        // `(ptr, alloc)`) when the aggregate itself never escapes and is only projected via
        // `Field` or trivially dropped; propagate tracking only to fields holding `cur`.
        let Some(projected_uses) =
            collect_non_escaping_agg_field_projections(self.func, self.reached, agg, fields, cur)
        else {
            return false;
        };
        for fres in projected_uses {
            self.enqueue(fres);
        }
        true
    }

    fn step_cast(
        &mut self,
        result: Option<ValueId>,
        kind: &CastKind,
        from: TypeId,
        to: TypeId,
    ) -> bool {
        let table = &self.interns.types;
        match kind {
            CastKind::PointerExposeProvenance => self.allow_expose,
            CastKind::PtrToPtr
            | CastKind::PointerCoercion
            | CastKind::Transmute
            | CastKind::Subtype => {
                if peel_ptr_pointee(table, from)
                    .is_some_and(|fp| Some(fp) == peel_ptr_pointee(table, to))
                    || (self.allow_expose && value::pointee_of(table, to).is_some())
                {
                    if let Some(res) = result {
                        self.enqueue(res);
                    }
                    true
                } else {
                    false
                }
            }
            CastKind::PointerWithExposedProvenance
            | CastKind::IntToInt
            | CastKind::FloatToInt
            | CastKind::FloatToFloat
            | CastKind::IntToFloat
            | CastKind::FnPtrToPtr
            | CastKind::DynUpcast { .. } => false,
        }
    }

    fn step_call(
        &mut self,
        result: Option<ValueId>,
        callee: &RCallee,
        args: &[ValueId],
        semantic: &CallSemantic,
        cur: ValueId,
    ) -> bool {
        let std_op = if let CallSemantic::Standard(op) = semantic {
            Some(*op)
        } else if let RCallee::Direct { link_name, .. } = callee {
            item_std_op(
                self.interns
                    .str(*link_name)
                    .and_then(|s| self.cx.link_table.get(s)),
            )
        } else {
            None
        };
        let is_direct_dealloc = (self.cx.policy.typed_heap()
            && matches!(
                std_op,
                Some(StandardOperation::TypedDealloc | StandardOperation::TypedDeallocRaw)
            ))
            || match callee {
                RCallee::Direct { link_name, .. } => self
                    .interns
                    .str(*link_name)
                    .is_some_and(is_raw_dealloc_shim),
                RCallee::Foreign { symbol, .. } => {
                    self.interns.str(*symbol).is_some_and(is_raw_dealloc_shim)
                }
                RCallee::Indirect { .. }
                | RCallee::Virtual { .. }
                | RCallee::Runtime { .. }
                | RCallee::Nop => false,
            };
        if is_direct_dealloc {
            return true;
        }
        let RCallee::Direct { link_name, .. } = callee else {
            return false;
        };
        let Some(cname) = self.interns.str(*link_name) else {
            return false;
        };
        let (Some(Ok(callee_f)), Some(callee_interns), Some(callee_info)) = (
            self.cx.funcs.get(cname),
            self.cx.link_table.get(cname).and_then(|i| i.jir.interns()),
            self.cx.prov_info_map.get(cname),
        ) else {
            return false;
        };
        let callee_func: &Func = callee_f.borrow();
        let mut flows_to_ret = false;
        for (arg_idx, &arg) in args.iter().enumerate() {
            if arg != cur {
                continue;
            }
            let Some(&param) = callee_func.params().get(arg_idx) else {
                return false;
            };
            match DeallocFlowWalker::classify(
                self.cx,
                callee_func,
                &callee_info.rpo_blocks,
                callee_interns,
                param,
                self.depth + 1,
                self.allow_expose,
            ) {
                NonMutatingCastFlow::SinkOnly => {}
                NonMutatingCastFlow::MayReturn => flows_to_ret = true,
                NonMutatingCastFlow::Escapes => return false,
            }
        }
        if flows_to_ret {
            if let Some(res) = result {
                self.enqueue(res);
            }
        }
        true
    }
}

fn scan_cell_addr_taken(func: &Func, reached: &[RBlockId]) -> Vec<bool> {
    let mut cell_addr_taken = vec![false; func.cells.len()];
    for &b_id in reached {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            if let OpKind::BorrowView {
                root: Root::Cell(c),
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                ..
            } = &op.kind
            {
                cell_addr_taken[c.0 as usize] = true;
            } else if let OpKind::Drop {
                root: Root::Cell(c),
                glue,
                ..
            } = &op.kind
            {
                if !matches!(glue, DropGlue::None) {
                    cell_addr_taken[c.0 as usize] = true;
                }
            }
        }
    }
    cell_addr_taken
}

fn collect_non_escaping_agg_field_projections(
    func: &Func,
    reached: &[RBlockId],
    agg: ValueId,
    fields: &[ValueId],
    cur: ValueId,
) -> Option<Vec<ValueId>> {
    let mut projected_uses: Vec<ValueId> = Vec::new();
    for &ab_id in reached {
        let Some(ablock) = func.blocks.get(ab_id) else {
            continue;
        };
        match &ablock.term {
            RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                if *v == agg {
                    return None;
                }
            }
            RTerm::Switch { scrut, .. } => {
                if *scrut == agg
                    || ablock
                        .term
                        .edges()
                        .into_iter()
                        .any(|(_, eargs)| eargs.contains(&agg))
                {
                    return None;
                }
            }
            RTerm::Goto(_) | RTerm::Invoke { .. } => {
                if ablock
                    .term
                    .edges()
                    .into_iter()
                    .any(|(_, eargs)| eargs.contains(&agg))
                {
                    return None;
                }
            }
            RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
        }
        for aop in ablock.all_ops() {
            if !aop.kind.uses().contains(&agg) {
                continue;
            }
            match &aop.kind {
                OpKind::Drop { glue, .. } => {
                    if !matches!(glue, DropGlue::None) {
                        return None;
                    }
                }
                OpKind::Field { base, field, .. } => {
                    if *base != agg {
                        return None;
                    }
                    if fields.get(*field as usize) == Some(&cur) {
                        if let Some(fres) = aop.result {
                            projected_uses.push(fres);
                        }
                    }
                }
                // Any other use of the temporary aggregate escapes `cur`.
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => return None,
            }
        }
    }
    Some(projected_uses)
}

pub(super) fn cast_result_only_non_mutating_dealloc<F: std::borrow::Borrow<Func>>(
    cx: &DeallocFlowCx<'_, F>,
    func: &Func,
    reached: &[RBlockId],
    interns: &Interns,
    start: ValueId,
) -> bool {
    DeallocFlowWalker::classify(cx, func, reached, interns, start, 0, false)
        == NonMutatingCastFlow::SinkOnly
}

pub(super) fn cast_result_only_non_mutating_dealloc_or_expose<F: std::borrow::Borrow<Func>>(
    cx: &DeallocFlowCx<'_, F>,
    func: &Func,
    reached: &[RBlockId],
    interns: &Interns,
    start: ValueId,
) -> bool {
    DeallocFlowWalker::classify(cx, func, reached, interns, start, 0, true)
        == NonMutatingCastFlow::SinkOnly
}

pub(super) fn is_structural_same_element_cast(
    table: &TypeTable,
    from_pt: TypeId,
    to_pt: TypeId,
    to_ty: TypeId,
    def: AdtTarget,
) -> bool {
    let f = table.peeled(from_pt);
    let t = table.peeled(to_pt);
    if f == t || target_is_dynamic(table, to_ty) {
        return true;
    }
    let kf = value::kind(table, f);
    let kt = value::kind(table, t);
    if let (Some(TypeKind::Array { element: e1, .. }), Some(TypeKind::Slice(e2))) = (kf, kt) {
        if table.peeled(*e1) == table.peeled(*e2) {
            return true;
        }
    }
    if let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) = kf {
        if table.peeled(*element) == t {
            return true;
        }
    }
    if let Some(TypeKind::Array { element, .. }) = kt {
        if table.peeled(*element) == f {
            return true;
        }
    }
    // Same-ADT struct whose fields match 1:1 after peeling transparent wrappers
    // (e.g. `ArcInner<MaybeUninit<T>>` <-> `ArcInner<T>` in `Arc::new_cyclic_in`, or
    // `RcInner<MaybeUninit<T>>` <-> `RcInner<T>`).
    if let (
        Some(TypeKind::Adt {
            def: def_f,
            kind: AdtKind::Struct { fields: ff, .. },
            ..
        }),
        Some(TypeKind::Adt {
            def: def_t,
            kind: AdtKind::Struct { fields: ft, .. },
            ..
        }),
    ) = (kf, kt)
    {
        if def_f == def_t
            && ff.len() == ft.len()
            && ff.iter().zip(ft.iter()).all(|(a, b)| {
                a.key == b.key && a.offset == b.offset && table.peeled(a.ty) == table.peeled(b.ty)
            })
        {
            return true;
        }
    }
    // Offset-0 struct prefix (`InternalNode { data: LeafNode, .. } <-> LeafNode`).
    if let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = value::kind(table, f)
    {
        if fields
            .iter()
            .any(|fld| fld.offset == 0 && table.peeled(fld.ty) == t)
        {
            return true;
        }
    }
    if let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = value::kind(table, t)
    {
        let has_offset0 = fields
            .iter()
            .any(|fld| fld.offset == 0 && table.peeled(fld.ty) == f);
        if has_offset0
            && fields
                .iter()
                .filter(|fld| !(fld.offset == 0 && table.peeled(fld.ty) == f))
                .all(|fld| !ty_contains_adt_by_value(table, fld.ty, def))
        {
            return true;
        }
    }
    false
}
