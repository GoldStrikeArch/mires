//! Render-purity and clone-purity whole-program SSA classifiers.

#![deny(clippy::wildcard_enum_match_arm)]

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::JsOp;
use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};
use mires_object::index_vec::IndexVec;

use crate::analysis::callgraph;
use crate::analysis::heap::{is_global_vec_ty, is_vec_len_field, HeapPlan};
use crate::analysis::intrinsic::{IntrinsicId, IntrinsicTable};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    CellId, Func, Op, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, CastKind, ConstTree, DropGlue, GlobalReference,
    HostPayload, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::{AdtKind, RepresentationCandidate, TypeKind, TypeTable};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};
use crate::ptr_key::InternsKey;

use super::callbacks::{unique_block_param_arg, unique_cell_store_val};
use super::common::*;
use super::zero_copy::{
    extract_cell_aggregate_field_writes, match_inline_vec_clone_cell, CellAggregateFieldWrites,
};

pub(super) struct LocalPurityInfo {
    pub(super) callees: Vec<JsName>,
    pub(super) nontrivial: bool,
    pub(super) takes_mut_input: bool,
}

pub(super) fn is_mut_std_return(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::VecAsMutSlice
            | StandardOperation::NativeVecAsMutSlice
            | StandardOperation::NativeVecAsMutPtr
            | StandardOperation::VecIndexMut
            | StandardOperation::VecRangeIndexMut
            | StandardOperation::VecPushMut
            | StandardOperation::NativeVecPushMut
            | StandardOperation::VecIterMut
            | StandardOperation::BTreeMapGetMut
    )
}

/// Checks whether a single function body satisfies render-purity / arg-local-mutability locally
/// (no hooks, no static writes, no `HostBox` mutations, no writes outside frame-local storage or
/// the function's own `&mut`/`*mut` parameters, no mutating JS host ops on non-local objects).
///
/// Diverging cold paths (blocks that cannot reach any `RTerm::Return`, such as panic/expect/OOM
/// arms) are skipped: if a call diverges on invalid input it never caches a result, and on valid
/// inputs deterministic returning executions never enter those blocks.
pub(super) fn check_local_render_pure(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> Option<LocalPurityInfo> {
    check_local_render_pure_with(func, interns, None, items, funcs)
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ProvenanceMode {
    Render,
    Clone,
}

struct LocalProvenance {
    is_local_ptr: IndexVec<ValueId, bool>,
    is_local_obj: IndexVec<ValueId, bool>,
    is_owned_param: IndexVec<ValueId, bool>,
    is_mut_param_ptr: IndexVec<ValueId, bool>,
    is_static_ptr: IndexVec<ValueId, bool>,
    cell_local_ptr: IndexVec<CellId, bool>,
    cell_mut_param: IndexVec<CellId, bool>,
    cell_static: IndexVec<CellId, bool>,
}

impl LocalProvenance {
    fn compute(
        func: &Func,
        interns: &Interns,
        intrinsics: Option<&IntrinsicTable>,
        mode: ProvenanceMode,
    ) -> Self {
        let types = &interns.types;
        let n_vals = func.values.len();
        let n_cells = func.cells.len();
        let mut prov = Self {
            is_local_ptr: IndexVec::from_elem(false, n_vals),
            is_local_obj: IndexVec::from_elem(false, n_vals),
            is_owned_param: IndexVec::from_elem(false, n_vals),
            is_mut_param_ptr: IndexVec::from_elem(false, n_vals),
            is_static_ptr: IndexVec::from_elem(false, n_vals),
            cell_local_ptr: IndexVec::from_elem(false, n_cells),
            cell_mut_param: IndexVec::from_elem(false, n_cells),
            cell_static: IndexVec::from_elem(false, n_cells),
        };
        for &p in func.params() {
            let p_ty = func.values[p].ty;
            if contains_mut_ref_or_mut_ptr(types, p_ty, 3) {
                prov.is_mut_param_ptr[p] = true;
            } else if !is_any_ref_or_ptr(types, p_ty) && !is_host_handle_like(types, p_ty) {
                prov.is_owned_param[p] = true;
            }
        }
        for _ in 0..16 {
            let mut changed = false;
            for block in &func.blocks {
                for op in block.all_ops() {
                    prov.propagate_op(func, interns, intrinsics, mode, op, &mut changed);
                }
                prov.propagate_term_edges(func, &block.term, &mut changed);
            }
            if !changed {
                break;
            }
        }
        prov
    }

    fn set_val(flags: &mut IndexVec<ValueId, bool>, v: ValueId, changed: &mut bool) {
        if !flags[v] {
            flags[v] = true;
            *changed = true;
        }
    }

    fn set_cell(flags: &mut IndexVec<CellId, bool>, c: CellId, changed: &mut bool) {
        if !flags[c] {
            flags[c] = true;
            *changed = true;
        }
    }

    fn copy_ptr_flags(&mut self, src: ValueId, dst: ValueId, changed: &mut bool) {
        if self.is_static_ptr[src] {
            Self::set_val(&mut self.is_static_ptr, dst, changed);
        }
        if self.is_local_ptr[src] {
            Self::set_val(&mut self.is_local_ptr, dst, changed);
        }
        if self.is_mut_param_ptr[src] {
            Self::set_val(&mut self.is_mut_param_ptr, dst, changed);
        }
    }

    fn propagate_term_edges(&mut self, func: &Func, term: &RTerm, changed: &mut bool) {
        term.for_each_target(|target| {
            let target_params = &func.blocks[target.block].params;
            for (&arg, &param) in target.args.iter().zip(target_params.iter()) {
                self.copy_ptr_flags(arg, param, changed);
                if self.is_local_obj[arg] {
                    Self::set_val(&mut self.is_local_obj, param, changed);
                }
                if self.is_owned_param[arg] {
                    Self::set_val(&mut self.is_owned_param, param, changed);
                }
            }
        });
    }

    fn propagate_op(
        &mut self,
        func: &Func,
        interns: &Interns,
        intrinsics: Option<&IntrinsicTable>,
        mode: ProvenanceMode,
        op: &Op,
        changed: &mut bool,
    ) {
        let types = &interns.types;
        if let OpKind::CellStore { cell, v: value } = &op.kind {
            if self.is_local_ptr[*value] {
                Self::set_cell(&mut self.cell_local_ptr, *cell, changed);
            }
            if self.is_mut_param_ptr[*value] {
                Self::set_cell(&mut self.cell_mut_param, *cell, changed);
            }
            if self.is_static_ptr[*value] {
                Self::set_cell(&mut self.cell_static, *cell, changed);
            }
        }
        let Some(res) = op.result else { return };
        match &op.kind {
            OpKind::Const(tree) => match tree {
                ConstTree::Global {
                    target: GlobalReference::Static(_),
                    ..
                }
                | ConstTree::StaticField { .. }
                | ConstTree::StaticSlice { .. } => {
                    Self::set_val(&mut self.is_static_ptr, res, changed);
                }
                ConstTree::Unit
                | ConstTree::Scalar { .. }
                | ConstTree::Str(_)
                | ConstTree::Aggregate(_)
                | ConstTree::Variant { .. }
                | ConstTree::Reference(_)
                | ConstTree::Slice(_)
                | ConstTree::Global {
                    target: GlobalReference::Function(_) | GlobalReference::Type(_),
                    ..
                }
                | ConstTree::Address(_)
                | ConstTree::Dyn { .. }
                | ConstTree::SliceAddress { .. }
                | ConstTree::ConstSlot { .. } => {
                    Self::set_val(&mut self.is_local_obj, res, changed);
                }
            },
            OpKind::Aggregate { fields, .. } => {
                Self::set_val(&mut self.is_local_obj, res, changed);
                if fields.iter().any(|&f| self.is_mut_param_ptr[f]) {
                    Self::set_val(&mut self.is_mut_param_ptr, res, changed);
                }
                if fields.iter().any(|&f| self.is_static_ptr[f]) {
                    Self::set_val(&mut self.is_static_ptr, res, changed);
                }
                if fields.iter().any(|&f| self.is_local_ptr[f]) {
                    Self::set_val(&mut self.is_local_ptr, res, changed);
                }
            }
            OpKind::Repeat { .. } => {
                Self::set_val(&mut self.is_local_obj, res, changed);
            }
            OpKind::CellLoad(cell) => {
                if !is_any_ref_or_ptr(types, func.values[res].ty) {
                    Self::set_val(&mut self.is_local_obj, res, changed);
                }
                if self.cell_local_ptr[*cell] {
                    Self::set_val(&mut self.is_local_ptr, res, changed);
                }
                if self.cell_mut_param[*cell] {
                    Self::set_val(&mut self.is_mut_param_ptr, res, changed);
                }
                if self.cell_static[*cell] {
                    Self::set_val(&mut self.is_static_ptr, res, changed);
                }
            }
            OpKind::BorrowView {
                root: Root::Cell(_),
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(_),
                ..
            } => {
                Self::set_val(&mut self.is_local_ptr, res, changed);
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            } => {
                if self.is_static_ptr[*v] {
                    Self::set_val(&mut self.is_static_ptr, res, changed);
                }
                let owned_param_local =
                    self.is_owned_param[*v] && !path.iter().any(|p| matches!(p, Proj::Deref));
                if self.is_local_obj[*v] || self.is_local_ptr[*v] || owned_param_local {
                    Self::set_val(&mut self.is_local_ptr, res, changed);
                }
                if self.is_mut_param_ptr[*v] {
                    Self::set_val(&mut self.is_mut_param_ptr, res, changed);
                }
            }
            OpKind::Copy(s) | OpKind::Move(s) => {
                self.copy_ptr_flags(*s, res, changed);
                if self.is_local_obj[*s] {
                    Self::set_val(&mut self.is_local_obj, res, changed);
                }
                if self.is_owned_param[*s] {
                    Self::set_val(&mut self.is_owned_param, res, changed);
                }
            }
            OpKind::Cast { v: s, .. } => {
                self.copy_ptr_flags(*s, res, changed);
                if self.is_local_obj[*s] {
                    Self::set_val(&mut self.is_local_obj, res, changed);
                }
            }
            OpKind::Binary { op: bop, l: s, .. } => {
                if *bop == BinaryOp::Offset {
                    self.copy_ptr_flags(*s, res, changed);
                }
            }
            OpKind::SliceView { ptr: s, .. } => {
                self.copy_ptr_flags(*s, res, changed);
            }
            OpKind::Intrinsic { name, args, .. } => {
                if mode == ProvenanceMode::Render {
                    let intr = match intrinsics {
                        Some(table) => table.try_get(*name),
                        None => IntrinsicId::try_from_interns(interns, *name),
                    };
                    if intr.is_some_and(IntrinsicId::is_ptr_offset) {
                        if let Some(&s) = args.first() {
                            self.copy_ptr_flags(s, res, changed);
                        }
                    }
                }
            }
            OpKind::Field { .. } | OpKind::Deref(_) => {
                self.propagate_field_or_deref(func, types, mode, op, res, changed);
            }
            OpKind::Call { .. } => {
                self.propagate_call(func, interns, mode, op, res, changed);
            }
            // Pure scalar/predicate ops and effect-only/disqualified ops produce no
            // pointer/local-object provenance (disqualified ops are rejected in the audit).
            OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::Unary { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::VtableEq { .. } => {}
        }
    }

    fn propagate_field_or_deref(
        &mut self,
        func: &Func,
        types: &TypeTable,
        mode: ProvenanceMode,
        op: &Op,
        res: ValueId,
        changed: &mut bool,
    ) {
        let res_ty = func.values[res].ty;
        let (base, is_deref, plain_field) = match &op.kind {
            OpKind::Field {
                base,
                variant: None,
                field,
            } => (*base, false, Some(*field)),
            OpKind::Field { base, .. } => (*base, false, None),
            OpKind::Deref(base) => (*base, true, None),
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
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::VtableEq { .. } => return,
        };
        let single_field_match = plain_field.is_some_and(|field| {
            super::common::single_non_zst_field(types, func.values[base].ty).map(|(f, _)| f)
                == Some(field)
        });
        match mode {
            ProvenanceMode::Render => {
                let becomes_local_obj = if plain_field.is_some() {
                    (self.is_local_obj[base] || self.is_owned_param[base])
                        && !is_any_ref_or_ptr(types, func.values[base].ty)
                        && !is_any_ref_or_ptr(types, res_ty)
                        && (single_field_match || !is_host_handle_like(types, res_ty))
                } else {
                    !is_any_ref_or_ptr(types, res_ty)
                        && !is_host_handle_like(types, res_ty)
                        && ((is_deref && self.is_local_ptr[base])
                            || (!is_deref
                                && (self.is_local_obj[base] || self.is_owned_param[base])
                                && !is_any_ref_or_ptr(types, func.values[base].ty)))
                };
                if becomes_local_obj {
                    Self::set_val(&mut self.is_local_obj, res, changed);
                }
            }
            ProvenanceMode::Clone => {
                if plain_field.is_some()
                    && self.is_local_obj[base]
                    && !is_any_ref_or_ptr(types, res_ty)
                    && single_field_match
                {
                    Self::set_val(&mut self.is_local_obj, res, changed);
                }
            }
        }
        if self.is_static_ptr[base] && is_any_ref_or_ptr(types, res_ty) {
            Self::set_val(&mut self.is_static_ptr, res, changed);
        }
        let res_has_ptr =
            contains_mut_ref_or_mut_ptr(types, res_ty, 2) || is_any_ref_or_ptr(types, res_ty);
        if self.is_mut_param_ptr[base] && res_has_ptr {
            Self::set_val(&mut self.is_mut_param_ptr, res, changed);
        }
        let local_base = match mode {
            ProvenanceMode::Render => {
                self.is_local_obj[base] || self.is_local_ptr[base] || self.is_owned_param[base]
            }
            ProvenanceMode::Clone => self.is_local_obj[base] || self.is_local_ptr[base],
        };
        if local_base && res_has_ptr {
            Self::set_val(&mut self.is_local_ptr, res, changed);
        }
    }

    fn propagate_call(
        &mut self,
        func: &Func,
        interns: &Interns,
        mode: ProvenanceMode,
        op: &Op,
        res: ValueId,
        changed: &mut bool,
    ) {
        let OpKind::Call { args, semantic, .. } = &op.kind else {
            return;
        };
        let types = &interns.types;
        match mode {
            ProvenanceMode::Render => {
                if matches!(
                    call_host_intrinsic(op, interns),
                    Some(HostIntrinsic::ObjLit | HostIntrinsic::ArrLit)
                ) || !is_any_ref_or_ptr(types, func.values[res].ty)
                {
                    Self::set_val(&mut self.is_local_obj, res, changed);
                }
                if matches!(semantic, CallSemantic::GlobalAllocator) {
                    Self::set_val(&mut self.is_local_ptr, res, changed);
                }
            }
            ProvenanceMode::Clone => {
                if !is_any_ref_or_ptr(types, func.values[res].ty) {
                    Self::set_val(&mut self.is_local_obj, res, changed);
                }
                if matches!(
                    semantic,
                    CallSemantic::GlobalAllocator
                        | CallSemantic::Standard(
                            StandardOperation::TypedAlloc | StandardOperation::TypedRealloc
                        )
                ) {
                    Self::set_val(&mut self.is_local_ptr, res, changed);
                }
            }
        }
        if let CallSemantic::Standard(std_op) = semantic {
            if is_mut_std_return(*std_op) {
                if let Some(&recv) = args.first() {
                    let recv_local = match mode {
                        ProvenanceMode::Render => {
                            self.is_local_ptr[recv]
                                || self.is_local_obj[recv]
                                || self.is_owned_param[recv]
                        }
                        ProvenanceMode::Clone => self.is_local_ptr[recv],
                    };
                    if recv_local {
                        Self::set_val(&mut self.is_local_ptr, res, changed);
                    }
                    if self.is_mut_param_ptr[recv] {
                        Self::set_val(&mut self.is_mut_param_ptr, res, changed);
                    }
                    if self.is_static_ptr[recv] {
                        Self::set_val(&mut self.is_static_ptr, res, changed);
                    }
                }
            }
        }
    }

    fn is_allowed_write_dst(&self, v: ValueId) -> bool {
        !self.is_static_ptr[v] && (self.is_local_ptr[v] || self.is_mut_param_ptr[v])
    }

    fn drop_target_is_local(&self, root: &Root, path: &[Proj]) -> bool {
        let has_deref = path.iter().any(|p| matches!(p, Proj::Deref));
        match root {
            Root::Cell(c) => {
                if has_deref {
                    !self.cell_static[*c] && (self.cell_local_ptr[*c] || self.cell_mut_param[*c])
                } else {
                    true
                }
            }
            Root::Value(v) => {
                if has_deref {
                    self.is_allowed_write_dst(*v)
                } else {
                    !self.is_static_ptr[*v]
                        && (self.is_local_obj[*v]
                            || self.is_local_ptr[*v]
                            || self.is_owned_param[*v]
                            || self.is_mut_param_ptr[*v])
                }
            }
        }
    }

    fn audit_mut_args(&self, func: &Func, types: &TypeTable, args: &[ValueId]) -> bool {
        args.iter().all(|&arg| {
            !contains_mut_ref_or_mut_ptr(types, func.values[arg].ty, 3)
                || self.is_allowed_write_dst(arg)
        })
    }

    fn audit_intrinsic(&self, id: IntrinsicId, args: &[ValueId], mode: ProvenanceMode) -> bool {
        match id {
            // Fail closed on mutating atomics, volatile ops, non-temporal stores,
            // unwind/const-eval control intrinsics, and unrecognized intrinsics.
            IntrinsicId::AtomicStore
            | IntrinsicId::AtomicRmw(_)
            | IntrinsicId::AtomicCmpXchg { .. }
            | IntrinsicId::AtomicSingleThreadFence
            | IntrinsicId::AtomicOther
            | IntrinsicId::VolatileLoad
            | IntrinsicId::VolatileStore
            | IntrinsicId::VolatileMemOp
            | IntrinsicId::NontemporalStore
            | IntrinsicId::Breakpoint
            | IntrinsicId::CatchUnwind
            | IntrinsicId::ConstEvalSelect
            | IntrinsicId::Unknown => false,
            IntrinsicId::AtomicLoad => match mode {
                ProvenanceMode::Render => true,
                ProvenanceMode::Clone => false,
            },
            IntrinsicId::AtomicFence => match mode {
                ProvenanceMode::Render => !args.iter().any(|&a| self.is_static_ptr[a]),
                ProvenanceMode::Clone => false,
            },
            IntrinsicId::CopyNonOverlapping | IntrinsicId::Copy => {
                args.len() >= 3 && self.is_allowed_write_dst(args[1])
            }
            IntrinsicId::WriteBytes | IntrinsicId::WriteViaMove => {
                !args.is_empty() && self.is_allowed_write_dst(args[0])
            }
            IntrinsicId::TypedSwapNonOverlapping => {
                args.len() >= 2
                    && self.is_allowed_write_dst(args[0])
                    && self.is_allowed_write_dst(args[1])
            }
            // Pure / read-only / compiler-hint / arithmetic intrinsics: reject only
            // if given a static pointer operand.
            IntrinsicId::PtrOffsetFrom
            | IntrinsicId::PtrOffsetFromUnsigned
            | IntrinsicId::SubPtr
            | IntrinsicId::Transmute
            | IntrinsicId::TransmuteUnchecked
            | IntrinsicId::PtrGuaranteedCmp
            | IntrinsicId::PtrMetadata
            | IntrinsicId::PtrMask
            | IntrinsicId::AggregateRawPtr
            | IntrinsicId::SliceGetUnchecked
            | IntrinsicId::ReadViaCopy
            | IntrinsicId::CallerLocation
            | IntrinsicId::ColdPath
            | IntrinsicId::Prefetch
            | IntrinsicId::RustcPeek
            | IntrinsicId::AssertInhabited
            | IntrinsicId::AssertZeroValid
            | IntrinsicId::AssertMemUninitializedValid
            | IntrinsicId::Assume
            | IntrinsicId::Likely
            | IntrinsicId::Unlikely
            | IntrinsicId::BlackBox
            | IntrinsicId::Forget
            | IntrinsicId::SelectUnpredictable
            | IntrinsicId::IsValStaticallyKnown
            | IntrinsicId::UbChecks
            | IntrinsicId::ContractChecks
            | IntrinsicId::OverflowChecks
            | IntrinsicId::Abort
            | IntrinsicId::Unreachable
            | IntrinsicId::SizeOf
            | IntrinsicId::AlignOf
            | IntrinsicId::PrefAlignOf
            | IntrinsicId::SizeOfVal
            | IntrinsicId::AlignOfVal
            | IntrinsicId::MinAlignOfVal
            | IntrinsicId::VtableSize
            | IntrinsicId::VtableAlign
            | IntrinsicId::NeedsDrop
            | IntrinsicId::TypeId
            | IntrinsicId::TypeIdEq
            | IntrinsicId::TypeName
            | IntrinsicId::ArithOffset
            | IntrinsicId::Offset
            | IntrinsicId::ExactDiv
            | IntrinsicId::ThreeWayCompare
            | IntrinsicId::CarryingMulAdd
            | IntrinsicId::UncheckedArith(_)
            | IntrinsicId::WrappingArith(_)
            | IntrinsicId::SaturatingArith(_)
            | IntrinsicId::OverflowingArith(_)
            | IntrinsicId::BitOp(_)
            | IntrinsicId::FloatOp(_)
            | IntrinsicId::CompareBytes
            | IntrinsicId::RawEq
            | IntrinsicId::DiscriminantValue
            | IntrinsicId::VariantCount => !args.iter().any(|&a| self.is_static_ptr[a]),
        }
    }
}

struct RenderAuditCtx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    items: &'a ItemIndex,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    prov: &'a LocalProvenance,
    direct_callees: Vec<JsName>,
    nontrivial: bool,
}

/// Whether `std_op` is a strictly O(1), allocation-free property read returning a primitive
/// (`number` or JS `string`) that does not justify wrapping a tiny forwarding helper in a
/// memoization cache scope on its own.
fn is_trivial_std_accessor(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::VecLen
            | StandardOperation::VecCapacity
            | StandardOperation::NativeVecCapacity
            | StandardOperation::StringAsStr
            | StandardOperation::StringCapacity
            | StandardOperation::NativeStrAsStr
            | StandardOperation::NativeStrCapacity
            | StandardOperation::BTreeMapLen
    )
}

impl RenderAuditCtx<'_> {
    fn audit_host_intrinsic(&mut self, intrinsic: HostIntrinsic, args: &[ValueId]) -> bool {
        let types = &self.interns.types;
        match intrinsic {
            // Fail closed on async/task drivers, dynamic imports, HostBox mutations,
            // throws/aborts, dynamic JS invocation/construction, unaudited closure
            // invocation, slice writes, and mutating host Map operations.
            HostIntrinsic::Spawn
            | HostIntrinsic::FuturePromise
            | HostIntrinsic::Settled
            | HostIntrinsic::Task
            | HostIntrinsic::ImportChunk
            | HostIntrinsic::BoxMut
            | HostIntrinsic::BoxTake
            | HostIntrinsic::BoxDrop
            | HostIntrinsic::Throw
            | HostIntrinsic::Abort
            | HostIntrinsic::Invoke
            | HostIntrinsic::Construct
            | HostIntrinsic::Try
            | HostIntrinsic::CallbackScoped
            | HostIntrinsic::CallbackScopedMut
            | HostIntrinsic::CallbackScopedOnce
            | HostIntrinsic::Uint8ArrayIntoBytes
            | HostIntrinsic::Map(
                MapIntrinsic::Clear
                | MapIntrinsic::Set
                | MapIntrinsic::Del
                | MapIntrinsic::TryGetMut,
            ) => return false,
            HostIntrinsic::PropSet | HostIntrinsic::SlotSet => {
                if !args.first().is_some_and(|&a| self.prov.is_local_obj[a]) {
                    return false;
                }
            }
            HostIntrinsic::BoxNew
            | HostIntrinsic::Callback0
            | HostIntrinsic::Callback1
            | HostIntrinsic::Callback2
            | HostIntrinsic::Callback3
            | HostIntrinsic::Callback4
            | HostIntrinsic::CallbackMut
            | HostIntrinsic::CallbackOnce
            | HostIntrinsic::CallbackDisposable
            | HostIntrinsic::Map(MapIntrinsic::New | MapIntrinsic::Keys | MapIntrinsic::Values) => {
                self.nontrivial = true;
            }
            HostIntrinsic::BoxRef => {
                self.nontrivial = true;
                let Some(&clos_arg) = args.get(1) else {
                    return false;
                };
                if contains_mut_ref_or_mut_ptr(types, self.func.values[clos_arg].ty, 3)
                    && (self.prov.is_static_ptr[clos_arg]
                        || (!self.prov.is_local_ptr[clos_arg]
                            && !self.prov.is_mut_param_ptr[clos_arg]
                            && !self.prov.is_local_obj[clos_arg]))
                {
                    return false;
                }
                let Some(clos_fn) = resolve_closure_fn_name(
                    self.func.values[clos_arg].ty,
                    self.interns,
                    self.items,
                ) else {
                    return false;
                };
                self.direct_callees.push(clos_fn);
            }
            // Pure host value primitives, predicates, reads, local literals, and
            // hoisted module constants (`Init`/`Once` component references).
            HostIntrinsic::Undefined
            | HostIntrinsic::Null
            | HostIntrinsic::IsUndefined
            | HostIntrinsic::IsNull
            | HostIntrinsic::Truthy
            | HostIntrinsic::StrictEq
            | HostIntrinsic::Add
            | HostIntrinsic::IsBoolean
            | HostIntrinsic::IsNumber
            | HostIntrinsic::IsBigInt
            | HostIntrinsic::IsString
            | HostIntrinsic::IsFunction
            | HostIntrinsic::IsObject
            | HostIntrinsic::IsError
            | HostIntrinsic::IsInteger
            | HostIntrinsic::BigIntRange
            | HostIntrinsic::Erase
            | HostIntrinsic::Read
            | HostIntrinsic::BadRead
            | HostIntrinsic::Uint8ArrayFromBytes
            | HostIntrinsic::Uint8ArrayLength
            | HostIntrinsic::ObjLit
            | HostIntrinsic::ArrLit
            | HostIntrinsic::SlotGet
            | HostIntrinsic::PropGet
            | HostIntrinsic::VecArr
            | HostIntrinsic::BoxVal
            | HostIntrinsic::BoxAlive
            | HostIntrinsic::RawToJs
            | HostIntrinsic::RawFromJs
            | HostIntrinsic::Init
            | HostIntrinsic::Once
            | HostIntrinsic::Map(MapIntrinsic::Len | MapIntrinsic::Has | MapIntrinsic::TryGet) => {}
        }
        true
    }

    fn audit_call(&mut self, op: &Op) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return true;
        };
        let types = &self.interns.types;
        if let Some(intrinsic) = call_host_intrinsic(op, self.interns) {
            return self.audit_host_intrinsic(intrinsic, args);
        }
        if let Some(HostPayload::Extern(_)) = semantic.host_payload() {
            let Some(desc) = decode_extern_desc(op, self.interns) else {
                return false;
            };
            if is_direct_react_hook_call(op, self.interns)
                || is_memo_cache_alloc(op, self.interns).is_some()
                || matches!(desc.op, JsOp::Set { .. } | JsOp::IndexSet { .. })
            {
                return false;
            }
            self.nontrivial = true;
            return true;
        }
        if matches!(semantic.host_payload(), Some(HostPayload::Block(_))) {
            return false;
        }
        if matches!(semantic, CallSemantic::GlobalAllocator) {
            self.nontrivial = true;
            return true;
        }
        // Verify every `&mut`/`*mut` argument passed to any Rust or stdlib call is strictly
        // frame-local or derived from our own `&mut` parameter (never a static or unknown pointer).
        if !self.prov.audit_mut_args(self.func, types, args) {
            return false;
        }
        if let CallSemantic::Standard(std_op) = semantic {
            if !is_trivial_std_accessor(*std_op) {
                self.nontrivial = true;
            }
            // All `StandardOperation`s operate purely on their arguments / allocator (never
            // mutating statics or external JS state), except arbitrary formatting
            // (`FormatArgsToString`/`StringFmtWriteFmt`) which may invoke user `Display` impls.
            // When every `FormatArgumentNew*` in this function formats only primitives / `&str` /
            // `String`, no user `Display` impl can run.
            if !matches!(
                std_op,
                StandardOperation::FormatArgsToString | StandardOperation::StringFmtWriteFmt
            ) || func_only_formats_primitive_display(self.func, types)
            {
                return true;
            }
            if let RCallee::Direct { link_name, .. } = callee {
                if let Some(cname) = self.interns.str(*link_name) {
                    if self.funcs.contains_key(cname) {
                        self.direct_callees.push(JsName::new(cname.to_owned()));
                    }
                    return true;
                }
            }
            return true;
        }
        match callee {
            RCallee::Nop => true,
            RCallee::Direct { link_name, .. } => {
                let Some(cname) = self.interns.str(*link_name) else {
                    return false;
                };
                self.direct_callees.push(JsName::new(cname.to_owned()));
                true
            }
            RCallee::Indirect { .. }
            | RCallee::Virtual { .. }
            | RCallee::Foreign { .. }
            | RCallee::Runtime { .. } => false,
        }
    }
}

fn check_local_render_pure_with(
    func: &Func,
    interns: &Interns,
    intrinsics: Option<&IntrinsicTable>,
    items: &ItemIndex,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> Option<LocalPurityInfo> {
    let classify_intrinsic = |name| match intrinsics {
        Some(table) => table.try_get(name),
        None => IntrinsicId::try_from_interns(interns, name),
    };
    let reach_ret = can_reach_return(func);
    if !reach_ret[0] {
        return None;
    }

    let takes_mut_input = func
        .params()
        .iter()
        .any(|&p| contains_mut_ref_or_mut_ptr(&interns.types, func.values[p].ty, 3));
    let prov = LocalProvenance::compute(func, interns, intrinsics, ProvenanceMode::Render);
    let mut audit = RenderAuditCtx {
        func,
        interns,
        items,
        funcs,
        prov: &prov,
        direct_callees: Vec::new(),
        nontrivial: false,
    };
    let mut real_ops = 0usize;

    for (bi, block) in func.blocks.iter_enumerated() {
        if !reach_ret[bi.0 as usize] {
            continue;
        }
        if matches!(block.term, RTerm::Switch { .. }) {
            audit.nontrivial = true;
        }
        for op in block.all_ops() {
            if !matches!(
                op.kind,
                OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Cast { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Field { .. }
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
            ) {
                real_ops += 1;
                if real_ops >= 8 {
                    audit.nontrivial = true;
                }
            }
            match &op.kind {
                OpKind::StoreThrough { ptr, .. } => {
                    if !prov.is_allowed_write_dst(*ptr) {
                        return None;
                    }
                }
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    if !prov.is_local_obj[*base]
                        && !prov.is_mut_param_ptr[*base]
                        && !prov.is_owned_param[*base]
                    {
                        return None;
                    }
                }
                OpKind::Intrinsic { name, args, .. } => {
                    let id = classify_intrinsic(*name)?;
                    if !prov.audit_intrinsic(id, args, ProvenanceMode::Render) {
                        return None;
                    }
                }
                OpKind::Host { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_) => {
                    return None;
                }
                OpKind::Drop { root, path, glue } => match glue {
                    DropGlue::None => {}
                    DropGlue::Dynamic => return None,
                    DropGlue::Direct(target) => {
                        if !is_noop_drop_glue(glue, funcs, interns) {
                            if !prov.drop_target_is_local(root, path) {
                                return None;
                            }
                            let cname = interns.str(target.link_name)?;
                            audit.direct_callees.push(JsName::new(cname.to_owned()));
                        }
                    }
                },
                OpKind::Call { .. } => {
                    if !audit.audit_call(op) {
                        return None;
                    }
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::Discriminant(_)
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Assert { .. }
                | OpKind::VtableEq { .. } => {}
            }
        }
    }

    Some(LocalPurityInfo {
        callees: audit.direct_callees,
        nontrivial: audit.nontrivial,
        takes_mut_input,
    })
}

/// Returns `true` if every `FormatArgumentNew*` op in `func` formats only built-in primitive /
/// `&str` / `String` types (never an arbitrary user `Display` impl that could have side effects).
fn func_only_formats_primitive_display(func: &Func, types: &TypeTable) -> bool {
    let mut saw_fmt_arg = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                args,
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::FormatArgumentNewDisplay
                        | StandardOperation::FormatArgumentNewLowerHex
                        | StandardOperation::FormatArgumentNewUpperHex,
                    ),
                ..
            } = &op.kind
            {
                saw_fmt_arg = true;
                let Some(&arg0) = args.first() else {
                    return false;
                };
                if !is_builtin_display_ref(types, func.values[arg0].ty) {
                    return false;
                }
            }
        }
    }
    saw_fmt_arg
}

fn is_builtin_display_ref(types: &TypeTable, mut ty: TypeId) -> bool {
    for _ in 0..4 {
        let peeled = types.peeled(ty);
        let Some(desc) = types.get(peeled) else {
            return false;
        };
        if desc.candidate() == RepresentationCandidate::String {
            return true;
        }
        match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str => return true,
            TypeKind::Reference { pointee, .. } => {
                ty = *pointee;
            }
            TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::RawPointer { .. }
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => return false,
        }
    }
    false
}

/// Checks whether a function body is strictly clone-pure locally: no hooks, no extern/block JS
/// calls, no mutating/allocating host intrinsics, no static writes, no atomics/volatile stores,
/// no writes outside frame-local storage or `&mut` parameters, and no indirect/foreign calls.
/// Returns all direct callee names that must transitively satisfy clone-purity (including
/// `StandardOperation::VecClone` / `SliceToVec` / `BTreeMapClone` direct callees when present in
/// `funcs` so custom element `Clone` impls are always audited).
fn check_local_clone_pure_with(
    func: &Func,
    interns: &Interns,
    intrinsics: Option<&IntrinsicTable>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> Option<Vec<JsName>> {
    let classify_intrinsic = |name| match intrinsics {
        Some(table) => table.try_get(name),
        None => IntrinsicId::try_from_interns(interns, name),
    };
    let reach_ret = can_reach_return(func);
    if !reach_ret[0] {
        return None;
    }

    let prov = LocalProvenance::compute(func, interns, intrinsics, ProvenanceMode::Clone);
    let mut direct_callees: Vec<JsName> = Vec::new();
    for (bi, block) in func.blocks.iter_enumerated() {
        if !reach_ret[bi.0 as usize] {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::StoreThrough { ptr, .. } => {
                    if !prov.is_allowed_write_dst(*ptr) {
                        return None;
                    }
                }
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    if !prov.is_local_obj[*base]
                        && !prov.is_mut_param_ptr[*base]
                        && !prov.is_owned_param[*base]
                    {
                        return None;
                    }
                }
                OpKind::Intrinsic { name, args, .. } => {
                    let id = classify_intrinsic(*name)?;
                    if !prov.audit_intrinsic(id, args, ProvenanceMode::Clone) {
                        return None;
                    }
                }
                OpKind::Host { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_) => return None,
                OpKind::Drop { root, path, glue } => match glue {
                    DropGlue::None => {}
                    DropGlue::Dynamic => return None,
                    DropGlue::Direct(target) => {
                        if !is_noop_drop_glue(glue, funcs, interns) {
                            if !prov.drop_target_is_local(root, path) {
                                return None;
                            }
                            let cname = interns.str(target.link_name)?;
                            direct_callees.push(JsName::new(cname.to_owned()));
                        }
                    }
                },
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if !audit_clone_call(
                        func,
                        interns,
                        funcs,
                        &prov,
                        op,
                        (callee, args, semantic),
                        &mut direct_callees,
                    ) {
                        return None;
                    }
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::Discriminant(_)
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Assert { .. }
                | OpKind::VtableEq { .. } => {}
            }
        }
    }

    Some(direct_callees)
}

fn audit_clone_call(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    prov: &LocalProvenance,
    op: &Op,
    call: (&RCallee, &[ValueId], &CallSemantic),
    direct_callees: &mut Vec<JsName>,
) -> bool {
    let (callee, args, semantic) = call;
    if let Some(intr) = call_host_intrinsic(op, interns) {
        return matches!(
            intr,
            HostIntrinsic::Erase
                | HostIntrinsic::Read
                | HostIntrinsic::StrictEq
                | HostIntrinsic::IsUndefined
                | HostIntrinsic::IsNull
        );
    }
    if semantic.host_payload().is_some() {
        return false;
    }
    if matches!(semantic, CallSemantic::GlobalAllocator) {
        return true;
    }
    if !prov.audit_mut_args(func, &interns.types, args) {
        return false;
    }
    if let CallSemantic::Standard(std_op) = semantic {
        if matches!(
            std_op,
            StandardOperation::FormatArgsToString | StandardOperation::StringFmtWriteFmt
        ) {
            return false;
        }
        if matches!(
            std_op,
            StandardOperation::VecClone
                | StandardOperation::SliceToVec
                | StandardOperation::BTreeMapClone
        ) {
            if let RCallee::Direct { link_name, .. } = callee {
                if let Some(cname) = interns.str(*link_name) {
                    if funcs.contains_key(cname) {
                        direct_callees.push(JsName::new(cname.to_owned()));
                    }
                }
            }
        }
        return true;
    }
    match callee {
        RCallee::Nop => true,
        RCallee::Direct { link_name, .. } => {
            let Some(cname) = interns.str(*link_name) else {
                return false;
            };
            direct_callees.push(JsName::new(cname.to_owned()));
            true
        }
        RCallee::Indirect { .. }
        | RCallee::Virtual { .. }
        | RCallee::Foreign { .. }
        | RCallee::Runtime { .. } => false,
    }
}

struct VecStrTaint {
    ptr_from_src: IndexVec<ValueId, bool>,
    elem_tainted: IndexVec<ValueId, bool>,
    cell_ptr: IndexVec<CellId, bool>,
    cell_elem: IndexVec<CellId, bool>,
}

impl VecStrTaint {
    fn compute(func: &Func, interns: &Interns, src_ref: ValueId, ret_ty: TypeId) -> Self {
        let mut taint = Self {
            ptr_from_src: IndexVec::from_elem(false, func.values.len()),
            elem_tainted: IndexVec::from_elem(false, func.values.len()),
            cell_ptr: IndexVec::from_elem(false, func.cells.len()),
            cell_elem: IndexVec::from_elem(false, func.cells.len()),
        };
        taint.ptr_from_src[src_ref] = true;

        for _ in 0..16 {
            let mut changed = false;
            for blk in &func.blocks {
                for op in blk.all_ops() {
                    taint.propagate_op(func, interns, ret_ty, op, &mut changed);
                }
                blk.term.for_each_target(|t| {
                    let tparams = &func.blocks[t.block].params;
                    for (&arg, &param) in t.args.iter().zip(tparams.iter()) {
                        if taint.ptr_from_src[arg] && !taint.ptr_from_src[param] {
                            taint.ptr_from_src[param] = true;
                            changed = true;
                        }
                        if taint.elem_tainted[arg] && !taint.elem_tainted[param] {
                            taint.elem_tainted[param] = true;
                            changed = true;
                        }
                    }
                });
            }
            if !changed {
                break;
            }
        }
        taint
    }

    fn mark_ptr(&mut self, v: ValueId, changed: &mut bool) {
        if !self.ptr_from_src[v] {
            self.ptr_from_src[v] = true;
            *changed = true;
        }
    }

    fn mark_elem(&mut self, v: ValueId, changed: &mut bool) {
        if !self.elem_tainted[v] {
            self.elem_tainted[v] = true;
            *changed = true;
        }
    }

    fn propagate_op(
        &mut self,
        func: &Func,
        interns: &Interns,
        ret_ty: TypeId,
        op: &Op,
        changed: &mut bool,
    ) {
        let types = &interns.types;
        if let OpKind::CellStore { cell, v } = &op.kind {
            if self.ptr_from_src[*v] && !self.cell_ptr[*cell] {
                self.cell_ptr[*cell] = true;
                *changed = true;
            }
            if self.elem_tainted[*v] && !self.cell_elem[*cell] {
                self.cell_elem[*cell] = true;
                *changed = true;
            }
        }
        let Some(res) = op.result else { return };
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => {
                if self.ptr_from_src[*s] {
                    self.mark_ptr(res, changed);
                }
                if self.elem_tainted[*s] {
                    self.mark_elem(res, changed);
                }
            }
            OpKind::CellLoad(c)
            | OpKind::BorrowView {
                root: Root::Cell(c),
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                ..
            } => {
                if self.cell_ptr[*c] {
                    self.mark_ptr(res, changed);
                }
                if self.cell_elem[*c] {
                    self.mark_elem(res, changed);
                }
            }
            OpKind::Binary { op: bop, l, .. } => {
                if *bop == BinaryOp::Offset && self.ptr_from_src[*l] {
                    self.mark_ptr(res, changed);
                }
            }
            OpKind::SliceView { ptr: l, .. } => {
                if self.ptr_from_src[*l] {
                    self.mark_ptr(res, changed);
                }
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            } => {
                let projects_len = path.iter().any(|p| {
                    matches!(p, Proj::Field { field, .. }
                        if is_vec_len_field(types, interns, func.values[*v].ty, *field))
                });
                if !projects_len && self.ptr_from_src[*v] {
                    self.mark_ptr(res, changed);
                }
                if self.elem_tainted[*v] {
                    self.mark_elem(res, changed);
                }
            }
            OpKind::Field { base, field, .. } => {
                let base_ty = func.values[*base].ty;
                if self.ptr_from_src[*base] && !is_vec_len_field(types, interns, base_ty, *field) {
                    self.mark_ptr(res, changed);
                }
                if self.elem_tainted[*base] {
                    self.mark_elem(res, changed);
                }
            }
            OpKind::Deref(p) => {
                if self.elem_tainted[*p] {
                    self.mark_elem(res, changed);
                } else if self.ptr_from_src[*p] {
                    let res_ty = func.values[res].ty;
                    if res_ty == ret_ty
                        || types
                            .get(types.peeled(res_ty))
                            .is_some_and(|d| d.candidate() == RepresentationCandidate::Vec)
                    {
                        self.mark_ptr(res, changed);
                    } else {
                        self.mark_elem(res, changed);
                    }
                }
            }
            OpKind::Aggregate { fields, .. } => {
                if fields.iter().any(|&f| self.elem_tainted[f]) {
                    self.mark_elem(res, changed);
                }
            }
            OpKind::Intrinsic { name, args, .. } => {
                let id = IntrinsicId::from_interns(interns, *name);
                if id.is_ptr_offset() && args.first().is_some_and(|&a| self.ptr_from_src[a]) {
                    self.mark_ptr(res, changed);
                } else if id == IntrinsicId::ReadViaCopy
                    && args.first().is_some_and(|&a| self.ptr_from_src[a])
                {
                    self.mark_elem(res, changed);
                }
            }
            OpKind::Call { args, semantic, .. } => {
                if let CallSemantic::Standard(std_op) = semantic {
                    if matches!(
                        std_op,
                        StandardOperation::VecAsSlice
                            | StandardOperation::NativeVecAsSlice
                            | StandardOperation::NativeVecAsPtr
                            | StandardOperation::StringAsStr
                            | StandardOperation::NativeStrAsStr
                    ) && args.first().is_some_and(|&a| self.ptr_from_src[a])
                    {
                        self.mark_ptr(res, changed);
                    } else if matches!(
                        std_op,
                        StandardOperation::NativeStrFromStr
                            | StandardOperation::VecClone
                            | StandardOperation::SliceToVec
                    ) && args
                        .first()
                        .is_some_and(|&a| self.elem_tainted[a] || self.ptr_from_src[a])
                    {
                        self.mark_elem(res, changed);
                    }
                } else if args.iter().any(|&a| self.elem_tainted[a]) {
                    self.mark_elem(res, changed);
                }
            }
            // Constants, repeats, predicates, and effect-only/disqualified ops carry no
            // source-element pointer or element taint.
            OpKind::Const(_)
            | OpKind::Repeat { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::Unary { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::VtableEq { .. } => {}
        }
    }
}

/// Checks whether a `Vec` or `String` clone function (already proven `clone_pure`) never applies
/// value-mutating arithmetic (`Binary`/`Unary` other than pointer offsets/comparisons/metadata) to
/// elements loaded from `src_ref`, and never synthesizes constant non-ZST element fields.
pub(super) fn is_identity_vec_or_str_clone_body(
    func: &Func,
    interns: &Interns,
    src_ref: ValueId,
    ret_ty: TypeId,
) -> bool {
    let types = &interns.types;
    let elem_ty = types.get(types.peeled(ret_ty)).and_then(|d| {
        if let TypeKind::Adt { args, .. } = &d.kind {
            is_global_vec_ty(types, ret_ty)
                .then(|| args.first().copied())
                .flatten()
        } else {
            None
        }
    });
    let taint = VecStrTaint::compute(func, interns, src_ref, ret_ty);

    let reach_ret = can_reach_return(func);
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !reach_ret[bi.0 as usize] {
            continue;
        }
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::Binary { op: bop, l, r, .. } => {
                    if !matches!(
                        bop,
                        BinaryOp::Offset
                            | BinaryOp::Eq
                            | BinaryOp::Ne
                            | BinaryOp::Lt
                            | BinaryOp::Le
                            | BinaryOp::Gt
                            | BinaryOp::Ge
                    ) && (taint.elem_tainted[*l] || taint.elem_tainted[*r])
                    {
                        return false;
                    }
                }
                OpKind::Unary { op: uop, v, .. } => {
                    if !matches!(uop, UnaryOp::PtrMetadata) && taint.elem_tainted[*v] {
                        return false;
                    }
                }
                OpKind::Aggregate { ty, fields, .. } => {
                    if Some(*ty) == elem_ty
                        && fields
                            .iter()
                            .any(|&f| !types.is_zst(func.values[f].ty) && !taint.elem_tainted[f])
                    {
                        return false;
                    }
                }
                // Fail closed on stateful/lowering-only ops (already excluded by `clone_pure`).
                OpKind::Host { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_) => return false,
                // Structural copies, memory transfers, assertions, drops, and audited calls do
                // not apply value-mutating arithmetic to element values directly.
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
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
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    true
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct FieldStep {
    pub(super) variant: Option<u32>,
    pub(super) field: u32,
}

/// Checks whether `val` traces to a reference/pointer/value reading `root_ref` along exact
/// `expected_steps` (`Deref(root_ref).step0.step1...`).
pub(super) fn value_matches_root_path(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    mut v: ValueId,
    root_ref: ValueId,
    expected_steps: &[FieldStep],
    want_ref: bool,
) -> bool {
    let types = &interns.types;
    let mut collected: Vec<FieldStep> = Vec::new();
    let mut saw_deref = false;
    let mut current_is_ref = want_ref;

    for _ in 0..24 {
        if v == root_ref {
            collected.reverse();
            return (!want_ref || !saw_deref || current_is_ref)
                && collected.as_slice() == expected_steps;
        }
        let Some((bi, oi)) = du.defs[v] else {
            if let Some(arg) = unique_block_param_arg(func, v) {
                v = arg;
                continue;
            }
            return false;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::Cast { kind, v: s, .. } => {
                if matches!(
                    kind,
                    CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion
                ) {
                    v = *s;
                } else {
                    return false;
                }
            }
            OpKind::CellLoad(c) => {
                let Some(sv) = unique_cell_store_val(func, *c) else {
                    return false;
                };
                v = sv;
            }
            OpKind::Call { args, .. } => {
                if matches!(
                    call_host_intrinsic(op, interns),
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                ) && args.len() == 1
                {
                    v = args[0];
                } else {
                    return false;
                }
            }
            OpKind::Deref(p) => {
                saw_deref = true;
                current_is_ref = false;
                v = *p;
            }
            OpKind::Aggregate { fields, .. } => {
                let Some((sf, fty)) = single_non_zst_field(types, func.values[v].ty) else {
                    return false;
                };
                if !is_any_ref_or_ptr(types, fty) {
                    return false;
                }
                let Some(&inner) = fields.get(sf as usize) else {
                    return false;
                };
                v = inner;
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let unwrap_ref_tuple = single_non_zst_field(types, func.values[*base].ty)
                    .is_some_and(|(sf, fty)| {
                        sf == *field
                            && variant.is_none()
                            && (expected_steps.is_empty() || is_any_ref_or_ptr(types, fty))
                    });
                if unwrap_ref_tuple {
                    v = *base;
                } else {
                    collected.push(FieldStep {
                        variant: *variant,
                        field: *field,
                    });
                    v = *base;
                }
            }
            OpKind::BorrowView {
                root,
                path,
                mutable,
            }
            | OpKind::RawView {
                root,
                path,
                mutable,
            } => {
                if *mutable {
                    return false;
                }
                let mut cur_variant: Option<u32> = None;
                let mut step_buf: Vec<FieldStep> = Vec::new();
                for p in path {
                    match *p {
                        Proj::Deref => {
                            saw_deref = true;
                            cur_variant = None;
                        }
                        Proj::Downcast { variant } => cur_variant = Some(variant),
                        Proj::Field { field, .. } => {
                            step_buf.push(FieldStep {
                                variant: cur_variant.take(),
                                field,
                            });
                        }
                        Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                            return false;
                        }
                    }
                }
                for s in step_buf.into_iter().rev() {
                    collected.push(s);
                }
                match *root {
                    Root::Value(rv) => v = rv,
                    Root::Cell(c) => {
                        let Some(sv) = unique_cell_store_val(func, c) else {
                            return false;
                        };
                        v = sv;
                    }
                }
            }
            // Any other op breaks structural path provenance back to `root_ref` (fail closed).
            OpKind::Const(_)
            | OpKind::Repeat { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::SliceView { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::VtableEq { .. } => return false,
        }
    }
    false
}

/// Verifies that `expr` in a `clone_pure` function body constructs an exact structural identity
/// clone of `*root_ref` at `steps` (never fabricating non-ZST constants, doing arithmetic on
/// fields, or swapping fields/variants).
struct CloneRootCtx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    du: &'a DefsAndUses,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    heap: &'a HeapPlan,
    identity_clone_fns: &'a BTreeSet<JsName>,
    root_ref: ValueId,
    visiting: BTreeSet<ValueId>,
}

impl CloneRootCtx<'_> {
    fn check(
        &mut self,
        expr: ValueId,
        expected_ty: TypeId,
        steps: &[FieldStep],
        depth: u8,
    ) -> bool {
        if depth > 12 || !self.visiting.insert(expr) {
            return false;
        }
        let types = &self.interns.types;
        if types.is_zst(expected_ty) {
            self.visiting.remove(&expr);
            return true;
        }
        if value_matches_root_path(
            self.func,
            self.interns,
            self.du,
            expr,
            self.root_ref,
            steps,
            false,
        ) {
            self.visiting.remove(&expr);
            return true;
        }
        let res = if let Some((bi, oi)) = self.du.defs[expr] {
            self.func.blocks[bi]
                .op(oi)
                .is_some_and(|op| self.check_op(op, expected_ty, steps, depth))
        } else {
            self.check_block_param(expr, expected_ty, steps, depth)
        };
        self.visiting.remove(&expr);
        res
    }

    fn check_op(&mut self, op: &Op, expected_ty: TypeId, steps: &[FieldStep], depth: u8) -> bool {
        let types = &self.interns.types;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => self.check(*s, expected_ty, steps, depth + 1),
            OpKind::CellLoad(c) => self.check_cell_load(*c, expected_ty, steps, depth),
            OpKind::Aggregate {
                ty,
                variant,
                fields,
                ..
            } => {
                if *ty != expected_ty {
                    return false;
                }
                let is_enum = matches!(
                    types.get(types.peeled(*ty)).map(|d| &d.kind),
                    Some(TypeKind::Adt {
                        kind: AdtKind::Enum { .. },
                        ..
                    })
                );
                let var_opt = is_enum.then_some(*variant);
                fields.iter().enumerate().all(|(fi, &fv)| {
                    let fty = self.func.values[fv].ty;
                    if types.is_zst(fty) {
                        return true;
                    }
                    let mut next_steps = steps.to_vec();
                    next_steps.push(FieldStep {
                        variant: var_opt,
                        field: fi as u32,
                    });
                    self.check(fv, fty, &next_steps, depth + 1)
                })
            }
            OpKind::Call { .. } => self.check_call(op, expected_ty, steps, depth),
            // Any other expression cannot be proven to be a structural identity clone of
            // `*root_ref` at `steps` (fail closed).
            OpKind::Const(_)
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::VtableEq { .. } => false,
        }
    }

    fn check_cell_load(
        &mut self,
        cell: CellId,
        expected_ty: TypeId,
        steps: &[FieldStep],
        depth: u8,
    ) -> bool {
        if let Some((vec_src, _)) = match_inline_vec_clone_cell(
            self.func,
            self.interns,
            self.du,
            self.funcs,
            self.heap,
            cell,
            expected_ty,
        ) {
            value_matches_root_path(
                self.func,
                self.interns,
                self.du,
                vec_src,
                self.root_ref,
                steps,
                false,
            )
        } else if let Some(sv) = unique_cell_store_val(self.func, cell) {
            self.check(sv, expected_ty, steps, depth + 1)
        } else if let Some(CellAggregateFieldWrites {
            non_zst_fields: field_tys,
            field_writes,
            ..
        }) = extract_cell_aggregate_field_writes(
            self.func,
            self.interns,
            self.du,
            self.funcs,
            self.heap,
            cell,
            expected_ty,
        ) {
            field_tys.into_iter().all(|(fi, fty)| {
                let Some(&(stored, _)) = field_writes.get(&fi) else {
                    return false;
                };
                let mut next_steps = steps.to_vec();
                next_steps.push(FieldStep {
                    variant: None,
                    field: fi,
                });
                self.check(stored, fty, &next_steps, depth + 1)
            })
        } else {
            false
        }
    }

    fn check_call(&mut self, op: &Op, expected_ty: TypeId, steps: &[FieldStep], depth: u8) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        if matches!(
            call_host_intrinsic(op, self.interns),
            Some(HostIntrinsic::Erase | HostIntrinsic::Read)
        ) && args.len() == 1
        {
            return self.check(args[0], expected_ty, steps, depth + 1);
        }
        if args.len() != 1 {
            return false;
        }
        let is_ident_callee = match semantic {
            CallSemantic::Standard(std_op) => {
                if matches!(
                    std_op,
                    StandardOperation::NativeStrFromStr
                        | StandardOperation::VecClone
                        | StandardOperation::SliceToVec
                ) {
                    // Callee purity was already verified in `clone_pure`; for
                    // `VecClone`/`SliceToVec` with a body in `funcs`, also require
                    // it to be in `identity_clone_fns` if direct.
                    if let RCallee::Direct { link_name, .. } = callee {
                        self.interns.str(*link_name).is_some_and(|s| {
                            self.identity_clone_fns.contains(s)
                                || *std_op == StandardOperation::NativeStrFromStr
                        })
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            CallSemantic::Ordinary => {
                if let RCallee::Direct { link_name, .. } = callee {
                    self.interns
                        .str(*link_name)
                        .is_some_and(|s| self.identity_clone_fns.contains(s))
                } else {
                    false
                }
            }
            CallSemantic::GlobalAllocator | CallSemantic::RawParts | CallSemantic::Host(_) => false,
        };
        is_ident_callee
            && value_matches_root_path(
                self.func,
                self.interns,
                self.du,
                args[0],
                self.root_ref,
                steps,
                true,
            )
    }

    fn check_block_param(
        &mut self,
        expr: ValueId,
        expected_ty: TypeId,
        steps: &[FieldStep],
        depth: u8,
    ) -> bool {
        // Check if `expr` is a non-entry block parameter (e.g. enum variant merge or inline Vec
        // clone join).
        let mut found_bp = false;
        let mut all_edges_ok = true;
        for (bbi, bblk) in self.func.blocks.iter_enumerated() {
            if let Some(pos) = bblk.params.iter().position(|&p| p == expr) {
                found_bp = true;
                if bbi == RBlockId(0) {
                    all_edges_ok = false;
                    break;
                }
                let mut any_edge = false;
                for pblk in &self.func.blocks {
                    pblk.term.for_each_target(|t| {
                        if t.block == bbi {
                            if let Some(&arg) = t.args.get(pos) {
                                any_edge = true;
                                if !self.check(arg, expected_ty, steps, depth + 1) {
                                    all_edges_ok = false;
                                }
                            } else {
                                all_edges_ok = false;
                            }
                        }
                    });
                }
                all_edges_ok &= any_edge;
                break;
            }
        }
        found_bp && all_edges_ok
    }
}

/// Whether `ty` carries zero runtime data beyond ZSTs and references to ZSTs (e.g. a closure
/// capturing `&FnDef` for `HostBox::with_ref_fn(Clone::clone)`).
pub(super) fn is_zst_only_carrier_ty(types: &TypeTable, ty: TypeId, depth: u8) -> bool {
    if types.is_zst(ty) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let peeled = types.peeled(ty);
    if types.is_zst(peeled) {
        return true;
    }
    let Some(desc) = types.get(peeled) else {
        return false;
    };
    match &desc.kind {
        TypeKind::Reference { pointee, .. } => is_zst_only_carrier_ty(types, *pointee, depth - 1),
        TypeKind::Closure { upvars, .. } => upvars
            .iter()
            .all(|&u| is_zst_only_carrier_ty(types, u, depth - 1)),
        TypeKind::Tuple(elems) => elems
            .iter()
            .all(|&e| is_zst_only_carrier_ty(types, e, depth - 1)),
        TypeKind::Adt { kind, .. } => {
            if let AdtKind::Struct { fields, .. } = kind {
                fields
                    .iter()
                    .all(|f| is_zst_only_carrier_ty(types, f.ty, depth - 1))
            } else {
                false
            }
        }
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
        | TypeKind::RawPointer { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => false,
    }
}

/// Identifies the `&T` parameter of a `Clone::clone(&T) -> T` function or a 2-param `BoxRef`
/// clone closure `(env, &T) -> T` (where `env` is unused/ZST or a ZST-only carrier like `&FnDef`).
pub(super) fn clone_fn_ref_param(func: &Func, types: &TypeTable) -> Option<ValueId> {
    let ret_ty = func.sig.result;
    let params = func.params();
    let cand = match params {
        [p0] => *p0,
        [env, p1]
            if types.is_zst(func.values[*env].ty)
                || is_unused_param(func, *env)
                || is_zst_only_carrier_ty(types, func.values[*env].ty, 4) =>
        {
            *p1
        }
        _ => return None,
    };
    if let Some(TypeKind::Reference {
        pointee,
        mutable: false,
    }) = types
        .get(types.peeled(func.values[cand].ty))
        .map(|d| &d.kind)
    {
        (*pointee == ret_ty).then_some(cand)
    } else {
        None
    }
}

pub(super) fn is_unused_param(func: &Func, param: ValueId) -> bool {
    for blk in &func.blocks {
        for op in blk.all_ops() {
            let mut used = false;
            op.kind.for_each_use(|v| {
                if v == param {
                    used = true;
                }
            });
            if used
                && !matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                )
            {
                return false;
            }
        }
        let mut used = false;
        blk.term.for_each_use(|v| {
            if v == param {
                used = true;
            }
        });
        if used {
            return false;
        }
    }
    true
}

/// Computes whole-program `(render_pure, identity_clone_fns)` bottom-up over `graph.sccs`.
pub(super) fn compute_purity_sets(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    graph: &callgraph::Callgraph,
) -> (BTreeSet<JsName>, BTreeSet<JsName>) {
    let mut local_render: BTreeMap<JsName, LocalPurityInfo> = BTreeMap::new();
    let mut local_clone: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();
    let mut intrinsic_tables: BTreeMap<InternsKey<'_>, IntrinsicTable> = BTreeMap::new();
    for name in live {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        if !func_has_memo_cache(func, interns) {
            let intr_table = intrinsic_tables
                .entry(InternsKey::of(interns))
                .or_insert_with(|| IntrinsicTable::from_interns(interns));
            if let Some(info) =
                check_local_render_pure_with(func, interns, Some(intr_table), items, funcs)
            {
                local_render.insert(name.clone(), info);
            }
            if let Some(callees) =
                check_local_clone_pure_with(func, interns, Some(intr_table), funcs)
            {
                local_clone.insert(name.clone(), callees);
            }
        }
    }

    let mut arg_mut_pure: BTreeSet<JsName> = BTreeSet::new();
    let mut render_pure: BTreeSet<JsName> = BTreeSet::new();
    for _ in 0..16 {
        let mut progress = false;
        for scc in &graph.sccs {
            if scc.iter().all(|m| arg_mut_pure.contains(m)) {
                continue;
            }
            let scc_set: BTreeSet<&JsName> = scc.iter().collect();
            if !scc.iter().all(|m| local_render.contains_key(m)) {
                continue;
            }
            let all_ok = scc.iter().all(|m| {
                local_render[m]
                    .callees
                    .iter()
                    .all(|c| scc_set.contains(c) || arg_mut_pure.contains(c))
            });
            if all_ok {
                for m in scc {
                    if arg_mut_pure.insert(m.clone()) {
                        progress = true;
                    }
                    if !local_render[m].takes_mut_input {
                        render_pure.insert(m.clone());
                    }
                }
            }
        }
        if !progress {
            break;
        }
    }

    let mut clone_pure: BTreeSet<JsName> = BTreeSet::new();
    for _ in 0..16 {
        let mut progress = false;
        for scc in &graph.sccs {
            if scc.iter().all(|m| clone_pure.contains(m)) {
                continue;
            }
            let scc_set: BTreeSet<&JsName> = scc.iter().collect();
            if !scc.iter().all(|m| local_clone.contains_key(m)) {
                continue;
            }
            let all_ok = scc.iter().all(|m| {
                local_clone[m]
                    .iter()
                    .all(|c| scc_set.contains(c) || clone_pure.contains(c))
            });
            if all_ok {
                for m in scc {
                    if clone_pure.insert(m.clone()) {
                        progress = true;
                    }
                }
            }
        }
        if !progress {
            break;
        }
    }

    let mut identity_clone_fns: BTreeSet<JsName> = BTreeSet::new();
    let mut du_map: BTreeMap<JsName, DefsAndUses> = BTreeMap::new();
    for _ in 0..16 {
        let mut progress = false;
        for name in &clone_pure {
            if identity_clone_fns.contains(name) {
                continue;
            }
            let (Some(Ok(func)), Some(item)) = (funcs.get(name), table.get(name)) else {
                continue;
            };
            let Some(interns) = item.jir.interns() else {
                continue;
            };
            let Some(ref_param) = clone_fn_ref_param(func, &interns.types) else {
                continue;
            };
            let ret_ty = func.sig.result;
            let is_vec_or_str = matches!(
                item.jir.semantic(),
                Some(BodySemantic::Standard(
                    StandardOperation::VecClone
                        | StandardOperation::SliceToVec
                        | StandardOperation::NativeStrFromStr
                ))
            ) || interns.types.get(interns.types.peeled(ret_ty)).is_some_and(
                |d| {
                    d.candidate() == RepresentationCandidate::String
                        || is_global_vec_ty(&interns.types, ret_ty)
                },
            );

            let ok = if is_vec_or_str {
                // Any direct non-stdlib element-clone callee inside `Vec::clone` must itself be
                // an identity clone if it matches `&E -> E` signature, and no element arithmetic.
                let callees_ok = local_clone[name].iter().all(|c| {
                    let Some(Ok(cf)) = funcs.get(c) else {
                        return false;
                    };
                    let Some(ci) = table.get(c).and_then(|it| it.jir.interns()) else {
                        return false;
                    };
                    if clone_fn_ref_param(cf, &ci.types).is_some() {
                        identity_clone_fns.contains(c)
                    } else {
                        true
                    }
                });
                callees_ok && is_identity_vec_or_str_clone_body(func, interns, ref_param, ret_ty)
            } else {
                let du = du_map
                    .entry(name.clone())
                    .or_insert_with(|| build_defs_and_uses(func));
                let mut saw_ret = false;
                let mut all_ok = true;
                for blk in &func.blocks {
                    if let RTerm::Return(Some(rv)) = blk.term {
                        saw_ret = true;
                        let mut clone_ctx = CloneRootCtx {
                            func,
                            interns,
                            du,
                            funcs,
                            heap,
                            identity_clone_fns: &identity_clone_fns,
                            root_ref: ref_param,
                            visiting: BTreeSet::new(),
                        };
                        if !clone_ctx.check(rv, ret_ty, &[], 0) {
                            all_ok = false;
                            break;
                        }
                    }
                }
                saw_ret && all_ok
            };
            if ok && identity_clone_fns.insert(name.clone()) {
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }

    (render_pure, identity_clone_fns)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{
        FuncBuilder, NativeMapAction, NativeMapMeta, NativeMapOp, NativeMapStorage, SpillSlot,
    };
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, PointerForm, TypeDescriptor,
    };

    use super::*;

    const O: OriginId = OriginId(0);
    const U8: TypeId = TypeId(1);
    const U32: TypeId = TypeId(2);
    const CONST_PTR_U8: TypeId = TypeId(3);
    const MUT_PTR_U8: TypeId = TypeId(4);
    const MUT_PTR_U32: TypeId = TypeId(5);
    const USIZE: TypeId = TypeId(6);
    const MAP_TY: TypeId = TypeId(7);

    fn purity_interns() -> Interns {
        let mut interns = Interns::new();
        let plain_js = |id: TypeId, int: Option<IntFacts>| JsFacts {
            shape: int.map_or(JsShape::Plain, JsShape::Int),
            ..JsFacts::plain(id)
        };
        let int_desc = |id: TypeId, width: IntWidth, bytes: u64| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width,
            },
            layout: LayoutFacts::sized(bytes, NonZeroU64::new(bytes).unwrap()),
            js: plain_js(
                id,
                Some(IntFacts {
                    signed: false,
                    width,
                }),
            ),
        };
        interns.intern_type(int_desc(U8, IntWidth::W8, 1));
        interns.intern_type(int_desc(U32, IntWidth::W32, 4));
        interns.intern_type(int_desc(USIZE, IntWidth::W32, 4));
        interns.intern_type(TypeDescriptor {
            id: CONST_PTR_U8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..plain_js(CONST_PTR_U8, None)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: MUT_PTR_U8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U8,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..plain_js(MUT_PTR_U8, None)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: MUT_PTR_U32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..plain_js(MUT_PTR_U32, None)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: MAP_TY,
            name: None,
            kind: TypeKind::Opaque,
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: plain_js(MAP_TY, None),
        });
        interns
    }

    fn test_item(hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: hash,
            },
            instantiation: 0,
        }
    }

    fn make_sig(args: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: u16::try_from(args.len()).unwrap(),
                ..AbiSignature::default()
            },
            arguments: args,
            result,
        }
    }

    fn build_atomic_rmw_fn(interns: &mut Interns, iname: &str) -> Func {
        let s_intr = interns.intern_str(iname);
        let mut b = FuncBuilder::new(test_item(10), make_sig(vec![MUT_PTR_U32, U32], U32));
        let ptr = b.param(MUT_PTR_U32, O);
        let val = b.param(U32, O);
        let out = b.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: s_intr,
                types: vec![U32],
                fallback: None,
                args: vec![ptr, val],
                track_caller: CallerLocation::None,
            },
            U32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        b.finish()
    }

    #[test]
    fn rejects_atomic_nand_umax_umin_and_volatile_or_nontemporal_stores() {
        let items = ItemIndex::new();
        let funcs = BTreeMap::new();
        for iname in [
            "atomic_nand_seqcst",
            "atomic_umax_relaxed",
            "atomic_umin_acqrel",
            "volatile_store",
            "unaligned_volatile_store",
            "nontemporal_store",
        ] {
            let mut interns = purity_interns();
            let func = build_atomic_rmw_fn(&mut interns, iname);
            assert!(
                check_local_render_pure(&func, &interns, &items, &funcs).is_none(),
                "intrinsic `{iname}` must be rejected as impure"
            );
        }
    }

    #[test]
    fn permits_atomic_load_and_atomic_fence() {
        let items = ItemIndex::new();
        let funcs = BTreeMap::new();

        let mut interns = purity_interns();
        let s_load = interns.intern_str("atomic_load_relaxed");
        let s_fence = interns.intern_str("atomic_fence_seqcst");
        let mut b = FuncBuilder::new(test_item(11), make_sig(vec![CONST_PTR_U8], U8));
        let ptr = b.param(CONST_PTR_U8, O);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: s_fence,
                types: Vec::new(),
                fallback: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
            },
            O,
        );
        let out = b.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: s_load,
                types: vec![U8],
                fallback: None,
                args: vec![ptr],
                track_caller: CallerLocation::None,
            },
            U8,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        let func = b.finish();
        assert!(
            check_local_render_pure(&func, &interns, &items, &funcs).is_some(),
            "atomic_load and atomic_fence must remain render-pure"
        );
    }

    #[test]
    fn rejects_non_local_copy_nonoverlapping_and_write_bytes() {
        let items = ItemIndex::new();
        let funcs = BTreeMap::new();

        for iname in ["copy_nonoverlapping", "copy"] {
            let mut interns = purity_interns();
            let s_intr = interns.intern_str(iname);
            let mut b = FuncBuilder::new(
                test_item(20),
                make_sig(vec![CONST_PTR_U8, CONST_PTR_U8, USIZE], U8),
            );
            let src = b.param(CONST_PTR_U8, O);
            let dst_const = b.param(CONST_PTR_U8, O);
            let count = b.param(USIZE, O);
            let dst = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: dst_const,
                    from: CONST_PTR_U8,
                    to: MUT_PTR_U8,
                },
                MUT_PTR_U8,
                O,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_intr,
                    types: vec![U8],
                    fallback: None,
                    args: vec![src, dst, count],
                    track_caller: CallerLocation::None,
                },
                O,
            );
            let zero = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                U8,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(zero)));
            let func = b.finish();
            assert!(
                check_local_render_pure(&func, &interns, &items, &funcs).is_none(),
                "non-local `{iname}` must be rejected as impure"
            );
        }

        for (iname, three_args) in [("write_bytes", true), ("write_via_move", false)] {
            let mut interns = purity_interns();
            let s_intr = interns.intern_str(iname);
            let mut b =
                FuncBuilder::new(test_item(21), make_sig(vec![CONST_PTR_U8, U8, USIZE], U8));
            let dst_const = b.param(CONST_PTR_U8, O);
            let byte = b.param(U8, O);
            let count = b.param(USIZE, O);
            let dst = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: dst_const,
                    from: CONST_PTR_U8,
                    to: MUT_PTR_U8,
                },
                MUT_PTR_U8,
                O,
            );
            let args = if three_args {
                vec![dst, byte, count]
            } else {
                vec![dst, byte]
            };
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_intr,
                    types: vec![U8],
                    fallback: None,
                    args,
                    track_caller: CallerLocation::None,
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(byte)));
            let func = b.finish();
            assert!(
                check_local_render_pure(&func, &interns, &items, &funcs).is_none(),
                "non-local `{iname}` must be rejected as impure"
            );
        }
    }

    #[test]
    fn rejects_static_dst_copy_nonoverlapping_and_write_bytes() {
        let items = ItemIndex::new();
        let funcs = BTreeMap::new();

        for (iname, is_copy) in [("copy_nonoverlapping", true), ("write_bytes", false)] {
            let mut interns = purity_interns();
            let s_intr = interns.intern_str(iname);
            let s_stat = interns.intern_str("GLOBAL_BUF");
            let mut b =
                FuncBuilder::new(test_item(23), make_sig(vec![CONST_PTR_U8, U8, USIZE], U8));
            let src = b.param(CONST_PTR_U8, O);
            let byte = b.param(U8, O);
            let count = b.param(USIZE, O);
            let dst = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Static(mires_object::jir::semantic::StaticRef {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 99,
                        },
                        link_name: s_stat,
                    }),
                    offset: 0,
                }),
                MUT_PTR_U8,
                O,
            );
            let args = if is_copy {
                vec![src, dst, count]
            } else {
                vec![dst, byte, count]
            };
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_intr,
                    types: vec![U8],
                    fallback: None,
                    args,
                    track_caller: CallerLocation::None,
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(byte)));
            let func = b.finish();
            assert!(
                check_local_render_pure(&func, &interns, &items, &funcs).is_none(),
                "static-dst `{iname}` must be rejected as impure"
            );
        }
    }

    #[test]
    fn permits_frame_local_copy_nonoverlapping_and_write_bytes() {
        let items = ItemIndex::new();
        let funcs = BTreeMap::new();
        let mut interns = purity_interns();
        let s_copy = interns.intern_str("copy_nonoverlapping");
        let s_wb = interns.intern_str("write_bytes");
        let mut b = FuncBuilder::new(test_item(22), make_sig(vec![CONST_PTR_U8, U8, USIZE], U8));
        let src = b.param(CONST_PTR_U8, O);
        let byte = b.param(U8, O);
        let count = b.param(USIZE, O);
        let cell = b.cell(U8, false, O);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
        let dst = b.op(
            FuncBuilder::ENTRY,
            OpKind::RawView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            MUT_PTR_U8,
            O,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: s_copy,
                types: vec![U8],
                fallback: None,
                args: vec![src, dst, count],
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: s_wb,
                types: vec![U8],
                fallback: None,
                args: vec![dst, byte, count],
                track_caller: CallerLocation::None,
            },
            O,
        );
        let out = b.op(FuncBuilder::ENTRY, OpKind::CellLoad(cell), U8, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        let func = b.finish();
        assert!(
            check_local_render_pure(&func, &interns, &items, &funcs).is_some(),
            "frame-local copy_nonoverlapping and write_bytes must remain render-pure"
        );
    }

    #[test]
    fn rejects_stateful_and_unexpected_op_kinds_fail_closed() {
        let interns = purity_interns();
        let items = ItemIndex::new();
        let funcs = BTreeMap::new();

        // 1. `OpKind::NativeMap`
        {
            let mut b = FuncBuilder::new(test_item(30), make_sig(vec![MAP_TY], U8));
            let map = b.param(MAP_TY, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta: NativeMapMeta {
                        map_ty: MAP_TY,
                        key_ty: U32,
                        storage: NativeMapStorage::JsMap {
                            val_ty: U32,
                            unboxed_values: false,
                            preserve_key: false,
                            is_btree_str: false,
                        },
                        checks_hash_capacity: false,
                    },
                    action: NativeMapAction::Clear { map },
                })),
                O,
            );
            let zero = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                U8,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(zero)));
            let func = b.finish();
            assert!(check_local_render_pure(&func, &interns, &items, &funcs).is_none());
        }

        // 2. `OpKind::SpillWrite`
        {
            let mut b = FuncBuilder::new(test_item(31), make_sig(vec![U8], U8));
            let val = b.param(U8, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::SpillWrite {
                    index: SpillSlot::new(1).unwrap(),
                    v: val,
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(val)));
            let func = b.finish();
            assert!(check_local_render_pure(&func, &interns, &items, &funcs).is_none());
        }

        // 3. `OpKind::SpillRead`
        {
            let mut b = FuncBuilder::new(test_item(32), make_sig(Vec::new(), U8));
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::SpillRead(SpillSlot::new(1).unwrap()),
                U8,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            let func = b.finish();
            assert!(check_local_render_pure(&func, &interns, &items, &funcs).is_none());
        }

        // 4. `OpKind::Drop` with `DropGlue::Dynamic`
        {
            let mut b = FuncBuilder::new(test_item(33), make_sig(vec![U8], U8));
            let val = b.param(U8, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(val),
                    path: Vec::new(),
                    glue: DropGlue::Dynamic,
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(val)));
            let func = b.finish();
            assert!(check_local_render_pure(&func, &interns, &items, &funcs).is_none());
        }
    }

    #[test]
    fn allows_cold_path_hints_and_pure_comparison_intrinsics() {
        let mut interns = purity_interns();
        let s_cold_path = interns.intern_str("cold_path");
        let s_three_way = interns.intern_str("three_way_compare");
        let s_assert_inhabited = interns.intern_str("assert_inhabited");
        let items = ItemIndex::new();
        let funcs = BTreeMap::new();

        let mut b = FuncBuilder::new(test_item(34), make_sig(vec![U8, U8], U8));
        let a = b.param(U8, O);
        let c = b.param(U8, O);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: s_cold_path,
                types: Vec::new(),
                fallback: None,
                args: Vec::new(),
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: s_assert_inhabited,
                types: vec![U8],
                fallback: None,
                args: Vec::new(),
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        let ord = b.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: s_three_way,
                types: vec![U8],
                fallback: None,
                args: vec![a, c],
                track_caller: CallerLocation::NotTracked,
            },
            U8,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ord)));
        let func = b.finish();
        assert!(
            check_local_render_pure(&func, &interns, &items, &funcs).is_some(),
            "cold_path, assert_inhabited, and three_way_compare must remain render-pure"
        );
    }

    #[test]
    fn trivial_std_accessors_do_not_mark_wrapper_nontrivial() {
        let mut interns = purity_interns();
        let s_as_str = interns.intern_str("native_str_as_str");
        let s_repeat = interns.intern_str("native_str_repeat");
        let items = ItemIndex::new();
        let funcs = BTreeMap::new();

        let make_std_wrapper = |item_hash: u64, link_name, std_op| {
            let mut b = FuncBuilder::new(test_item(item_hash), make_sig(vec![U8], U8));
            let arg = b.param(U8, O);
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(item_hash + 100),
                        link_name,
                    },
                    args: vec![arg],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Standard(std_op),
                },
                U8,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };

        let trivial = make_std_wrapper(35, s_as_str, StandardOperation::NativeStrAsStr);
        let trivial_info = check_local_render_pure(&trivial, &interns, &items, &funcs)
            .expect("NativeStrAsStr wrapper must remain render-pure");
        assert!(
            !trivial_info.nontrivial,
            "O(1) NativeStrAsStr accessor wrapper must not be marked nontrivial"
        );

        let allocating = make_std_wrapper(36, s_repeat, StandardOperation::NativeStrRepeat);
        let allocating_info = check_local_render_pure(&allocating, &interns, &items, &funcs)
            .expect("NativeStrRepeat wrapper must remain render-pure");
        assert!(
            allocating_info.nontrivial,
            "allocating NativeStrRepeat must remain nontrivial"
        );
    }
}
