//! Interprocedural read-only GC aggregate and `VecArr` audits.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::JsOp;
use mires_marker_abi::host::HostIntrinsic;

use crate::analysis::heap::HeapPlan;
use crate::item::{ItemKind, JsName, LinkItem, Linkage};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    CellId, Func, Op, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, GlobalReference, StandardOperation,
    TypeId, UnaryOp,
};
use crate::jir::types::{TypeKind, TypeTable};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::call_host_intrinsic;

use super::analysis::ty_needs_effective_drop;
use super::callbacks::{
    is_direct_react_element_objlit, unique_block_param_arg, unique_cell_store_val,
};
use super::common::*;
use super::MAX_RO_AUDIT_STATES;

/// Program-level tables shared by [`is_read_only_vec_arr_js`].
#[derive(Clone, Copy)]
pub(super) struct VecArrAuditEnv<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    pub(super) live: &'a BTreeSet<JsName>,
    pub(super) items: &'a ItemIndex,
    pub(super) heap: Option<&'a HeapPlan>,
    pub(super) committed_rcfree: &'a BTreeSet<TypeId>,
}

/// Program-level tables shared by [`are_read_only_gc_values`].
#[derive(Clone, Copy)]
pub(super) struct ReadOnlyAuditEnv<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    pub(super) live: &'a BTreeSet<JsName>,
    pub(super) items: &'a ItemIndex,
    pub(super) render_pure: &'a BTreeSet<JsName>,
    pub(super) heap: Option<&'a HeapPlan>,
    pub(super) committed_rcfree: &'a BTreeSet<TypeId>,
}

impl<'a> ReadOnlyAuditEnv<'a> {
    fn vec_arr_env(self) -> VecArrAuditEnv<'a> {
        VecArrAuditEnv {
            table: self.table,
            funcs: self.funcs,
            live: self.live,
            items: self.items,
            heap: self.heap,
            committed_rcfree: self.committed_rcfree,
        }
    }
}

pub(super) fn is_read_only_std_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::VecLen
            | StandardOperation::VecCapacity
            | StandardOperation::VecIsEmpty
            | StandardOperation::VecAsSlice
            | StandardOperation::VecIndex
            | StandardOperation::VecRangeIndex
            | StandardOperation::VecIter
            | StandardOperation::VecClone
            | StandardOperation::SliceToVec
            | StandardOperation::NativeVecCapacity
            | StandardOperation::NativeVecAsPtr
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::StringLen
            | StandardOperation::StringCapacity
            | StandardOperation::StringAsStr
            | StandardOperation::NativeStrAsStr
            | StandardOperation::NativeStrLen
            | StandardOperation::NativeStrCapacity
            | StandardOperation::NativeStrFromStr
            | StandardOperation::NativeStrToAsciiLowercase
            | StandardOperation::NativeStrToAsciiUppercase
            | StandardOperation::NativeStrRepeat
            | StandardOperation::StrLen
            | StandardOperation::StrIsCharBoundary
            | StandardOperation::StrStartsWith
            | StandardOperation::StrEndsWith
            | StandardOperation::StrFind
            | StandardOperation::StrRFind
            | StandardOperation::StrContains
            | StandardOperation::StrIndex
            | StandardOperation::StrEq
            | StandardOperation::StrCmp
            | StandardOperation::StrStripPrefix
            | StandardOperation::StrStripSuffix
            | StandardOperation::StrTrim
            | StandardOperation::StrTrimStart
            | StandardOperation::StrTrimEnd
            | StandardOperation::StrGet
            | StandardOperation::StrPartialCmp
            | StandardOperation::StrIsAscii
            | StandardOperation::SliceIsAscii
            | StandardOperation::StrToLowercase
            | StandardOperation::StrToUppercase
            | StandardOperation::StrByteAt
            | StandardOperation::StrSliceUnchecked
            | StandardOperation::BstrEq
            | StandardOperation::BstrCmp
            | StandardOperation::BstrStartsWith
            | StandardOperation::BstrEndsWith
            | StandardOperation::BstrContains
            | StandardOperation::BstrFindChar
            | StandardOperation::BstrRfindChar
            | StandardOperation::BstrFindStr
            | StandardOperation::BstrRfindStr
            | StandardOperation::BTreeMapLen
            | StandardOperation::BTreeMapIsEmpty
            | StandardOperation::BTreeMapContainsKey
            | StandardOperation::BTreeMapGet
            | StandardOperation::BTreeMapIter
            | StandardOperation::BTreeMapKeys
            | StandardOperation::BTreeMapValues
            | StandardOperation::BTreeMapClone
            | StandardOperation::TypeIdEq
            | StandardOperation::TypeIdPartialEq
            | StandardOperation::TypeIdPartialNe
            | StandardOperation::FormatArgumentNewDisplay
            | StandardOperation::FormatArgumentNewLowerHex
            | StandardOperation::FormatArgumentNewUpperHex
            | StandardOperation::IntToString
            | StandardOperation::F64SpecToString
            | StandardOperation::BoolToString
            | StandardOperation::CharToString
            | StandardOperation::RcSameAlloc
            | StandardOperation::RcPtrEq
    )
}

pub(super) fn is_only_passed_to_noop_fn(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    du: &DefsAndUses,
    root: ValueId,
) -> bool {
    if du.term_uses[root] || du.uses[root].is_empty() {
        return false;
    }
    for &(bi, oi) in &du.uses[root] {
        let Some(op) = func.blocks[bi].op(oi) else {
            return false;
        };
        let OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
            ..
        } = &op.kind
        else {
            return false;
        };
        let Some(cname) = interns.str(*link_name) else {
            return false;
        };
        if !funcs
            .get(cname)
            .is_some_and(|r| r.as_ref().is_ok_and(|f| is_empty_noop_fn(f)))
        {
            return false;
        }
    }
    true
}

pub(super) fn place_ty_of(
    func: &Func,
    types: &TypeTable,
    root: Root,
    path: &[Proj],
) -> Option<TypeId> {
    let mut cur = func.root_ty(root)?;
    for step in path {
        match *step {
            Proj::Deref => cur = types.pointee(cur)?,
            Proj::Field { ty, .. } => cur = ty,
            Proj::Downcast { .. } | Proj::Subslice { .. } => {}
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                cur = match types.get(types.peeled(cur)).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
            }
        }
    }
    Some(cur)
}

pub(super) fn is_effectively_noop_drop(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    heap: Option<&HeapPlan>,
    root: Root,
    path: &[Proj],
    glue: &DropGlue,
) -> bool {
    let empty = BTreeSet::new();
    is_effectively_noop_drop_with_rcfree(func, interns, funcs, heap, &empty, root, path, glue)
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared drop-noop helper taking MIR context, heap/rcfree plans, and Drop op fields"
)]
pub(super) fn is_effectively_noop_drop_with_rcfree(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    heap: Option<&HeapPlan>,
    committed_rcfree: &BTreeSet<TypeId>,
    root: Root,
    path: &[Proj],
    glue: &DropGlue,
) -> bool {
    if is_noop_drop_glue(glue, funcs, interns) {
        return true;
    }
    let Some(h) = heap else {
        return false;
    };
    let Some(pty) = place_ty_of(func, &interns.types, root, path) else {
        return false;
    };
    !ty_needs_effective_drop(&interns.types, h, committed_rcfree, pty)
}

pub(super) fn traces_to_fresh_objlit(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    mut v: ValueId,
) -> Option<ValueId> {
    let types = &interns.types;
    for _ in 0..16 {
        let Some((bi, oi)) = du.defs[v] else {
            if let Some(arg) = unique_block_param_arg(func, v) {
                v = arg;
                continue;
            }
            return None;
        };
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => v = *s,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                v: s,
                ..
            } => v = *s,
            OpKind::CellLoad(c) => v = unique_cell_store_val(func, *c)?,
            OpKind::BorrowView {
                root: Root::Cell(c),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                path,
                ..
            } if is_single_field_proj_path(types, func.cells[*c].ty, path) => {
                v = unique_cell_store_val(func, *c)?;
            }
            OpKind::BorrowView {
                root: Root::Value(s),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(s),
                path,
                ..
            } if is_single_field_proj_path(types, func.values[*s].ty, path) => {
                v = *s;
            }
            OpKind::Aggregate { fields, .. } => {
                let (f, _) = single_non_zst_field(types, func.values[v].ty)?;
                v = *fields.get(f as usize)?;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(types, func.values[*base].ty)
                .is_some_and(|(f, _)| f == *field) =>
            {
                v = *base;
            }
            OpKind::Call { args, .. } => match call_host_intrinsic(op, interns) {
                Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.len() == 1 => {
                    v = args[0];
                }
                Some(HostIntrinsic::ObjLit) => return Some(v),
                _ => return None,
            },
            _ => return None,
        }
    }
    None
}

#[derive(Clone, Copy)]
struct OpSite<'a> {
    func: &'a Func,
    interns: &'a Interns,
    bi: RBlockId,
    oi: usize,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct VecArrState {
    fname: JsName,
    val: ValueId,
    path: SmallFieldPath,
    is_props_obj: bool,
    stack: u32,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct VecArrCellState {
    fname: JsName,
    cell: CellId,
    path: SmallFieldPath,
    is_props_obj: bool,
    stack: u32,
}

struct VecArrJsAnalyzer<'a> {
    env: VecArrAuditEnv<'a>,
    du_cache: &'a mut BTreeMap<JsName, DefsAndUses>,
    stacks: CallStackPool,
    visited: BTreeSet<VecArrState>,
    visited_cells: BTreeSet<VecArrCellState>,
    work: Vec<VecArrState>,
}

impl<'a> VecArrJsAnalyzer<'a> {
    const MAX_VEC_ARR_STATES: usize = 128;

    fn new(
        env: VecArrAuditEnv<'a>,
        du_cache: &'a mut BTreeMap<JsName, DefsAndUses>,
        start_fn: &JsName,
        start_val: ValueId,
    ) -> Self {
        let seed = VecArrState {
            fname: start_fn.clone(),
            val: start_val,
            path: SmallFieldPath::empty(),
            is_props_obj: false,
            stack: CallStackPool::EMPTY,
        };
        let mut visited = BTreeSet::new();
        visited.insert(seed.clone());
        Self {
            env,
            du_cache,
            stacks: CallStackPool::new(),
            visited,
            visited_cells: BTreeSet::new(),
            work: vec![seed],
        }
    }

    fn enqueue(&mut self, st: VecArrState) {
        if self.visited.insert(st.clone()) {
            self.work.push(st);
        }
    }

    fn enqueue_in_fn(
        &mut self,
        base: &VecArrState,
        val: ValueId,
        path: SmallFieldPath,
        is_props_obj: bool,
    ) {
        self.enqueue(VecArrState {
            fname: base.fname.clone(),
            val,
            path,
            is_props_obj,
            stack: base.stack,
        });
    }

    fn run(&mut self) -> bool {
        while let Some(st) = self.work.pop() {
            if self.visited.len() > Self::MAX_VEC_ARR_STATES {
                return false;
            }
            let (Some(Ok(func)), Some(interns)) = (
                self.env.funcs.get(&st.fname),
                self.env
                    .table
                    .get(&st.fname)
                    .and_then(|it| it.jir.interns()),
            ) else {
                return false;
            };
            let (term_used, uses_copy) = {
                let du = self
                    .du_cache
                    .entry(st.fname.clone())
                    .or_insert_with(|| build_defs_and_uses(func));
                (du.term_uses[st.val], du.uses[st.val].clone())
            };
            if term_used && !self.audit_terminator_uses(func, &st) {
                return false;
            }
            for (bi, oi) in uses_copy {
                let site = OpSite {
                    func,
                    interns,
                    bi,
                    oi,
                };
                if !self.audit_op_use(site, &st) {
                    return false;
                }
            }
        }
        true
    }

    fn audit_terminator_uses(&mut self, func: &Func, st: &VecArrState) -> bool {
        for block in &func.blocks {
            match &block.term {
                RTerm::Return(Some(rv)) if *rv == st.val => {
                    if let Some((frame, parent_stack)) = self.stacks.pop(st.stack) {
                        if let Some(call_res) = frame.call_res {
                            self.enqueue(VecArrState {
                                fname: frame.caller_fn.clone(),
                                val: call_res,
                                path: st.path,
                                is_props_obj: st.is_props_obj,
                                stack: parent_stack,
                            });
                        }
                        continue;
                    }
                    if !self.audit_internal_return_callers(st) {
                        return false;
                    }
                }
                RTerm::Throw(Some(rv)) if *rv == st.val => return false,
                _ => {}
            }
            let mut edge_ok = true;
            block.term.for_each_target(|target| {
                for (pos, &arg) in target.args.iter().enumerate() {
                    if arg == st.val {
                        if let Some(&param) = func.blocks[target.block].params.get(pos) {
                            self.enqueue_in_fn(st, param, st.path, st.is_props_obj);
                        } else {
                            edge_ok = false;
                        }
                    }
                }
            });
            if !edge_ok {
                return false;
            }
        }
        true
    }

    fn audit_internal_return_callers(&mut self, st: &VecArrState) -> bool {
        let Some(item) = self.env.table.get(&st.fname) else {
            return false;
        };
        if !matches!(item.linkage, Linkage::Internal) {
            return false;
        }
        for other_name in self.env.live {
            let Some(other_item) = self.env.table.get(other_name) else {
                continue;
            };
            if other_item.kind != ItemKind::Fn {
                if other_item.refs.contains(&st.fname) {
                    return false;
                }
                continue;
            }
            let (Some(Ok(other_fn)), Some(other_interns)) =
                (self.env.funcs.get(other_name), other_item.jir.interns())
            else {
                if other_item.refs.contains(&st.fname) {
                    return false;
                }
                continue;
            };
            for ob in &other_fn.blocks {
                for oop in ob.all_ops() {
                    if let OpKind::Const(ConstTree::Global {
                        target: GlobalReference::Function(f),
                        ..
                    }) = &oop.kind
                    {
                        if other_interns.str(f.link_name) == Some(st.fname.as_str()) {
                            return false;
                        }
                    }
                    if let OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        semantic,
                        ..
                    } = &oop.kind
                    {
                        if other_interns.str(*link_name) == Some(st.fname.as_str()) {
                            if !matches!(semantic, CallSemantic::Ordinary) {
                                return false;
                            }
                            if let Some(call_res) = oop.result {
                                self.enqueue(VecArrState {
                                    fname: other_name.clone(),
                                    val: call_res,
                                    path: st.path,
                                    is_props_obj: st.is_props_obj,
                                    stack: CallStackPool::EMPTY,
                                });
                            }
                        }
                    }
                }
            }
        }
        true
    }

    fn audit_op_use(&mut self, site: OpSite<'_>, st: &VecArrState) -> bool {
        let Some(op) = site.func.blocks[site.bi].op(site.oi) else {
            return false;
        };
        let types = &site.interns.types;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) if *s == st.val => {
                let Some(res) = op.result else { return false };
                self.enqueue_in_fn(st, res, st.path, st.is_props_obj);
                true
            }
            OpKind::CellStore { cell, v: value } if *value == st.val => {
                self.audit_cell_store(site, st, *cell)
            }
            OpKind::Aggregate { fields, .. } => {
                let Some(res) = op.result else { return false };
                let res_ty = site.func.values[res].ty;
                if let Some((f, _)) = single_non_zst_field(types, res_ty) {
                    if fields.get(f as usize) == Some(&st.val) {
                        self.enqueue_in_fn(st, res, st.path, st.is_props_obj);
                    }
                } else {
                    for (fi, &fv) in fields.iter().enumerate() {
                        if fv == st.val {
                            let Some(next_path) = st.path.push(fi as u32) else {
                                return false;
                            };
                            self.enqueue_in_fn(st, res, next_path, st.is_props_obj);
                        }
                    }
                }
                true
            }
            OpKind::Field { base, field, .. } if *base == st.val => {
                let Some(res) = op.result else { return false };
                if let Some((sf, _)) = single_non_zst_field(types, site.func.values[*base].ty) {
                    if sf == *field {
                        self.enqueue_in_fn(st, res, st.path, st.is_props_obj);
                    }
                    true
                } else if let Some((popped, expected)) = st.path.pop() {
                    if expected == *field {
                        self.enqueue_in_fn(st, res, popped, st.is_props_obj);
                    }
                    true
                } else {
                    false
                }
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path: proj,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path: proj,
                mutable: false,
            } if *v == st.val => {
                let Some(res) = op.result else { return false };
                self.audit_shared_view(types, site.func.values[*v].ty, proj, res, st)
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                v: s,
                to,
                ..
            } if *s == st.val && !is_mut_ref_or_mut_ptr(types, *to) => {
                let Some(res) = op.result else { return false };
                self.enqueue_in_fn(st, res, st.path, st.is_props_obj);
                true
            }
            OpKind::Drop {
                root,
                path: drop_path,
                glue,
            } => is_effectively_noop_drop_with_rcfree(
                site.func,
                site.interns,
                self.env.funcs,
                self.env.heap,
                self.env.committed_rcfree,
                *root,
                drop_path,
                glue,
            ),
            OpKind::Discriminant(_) if st.path.is_empty() => true,
            OpKind::Call { .. } => self.audit_call_op(site, st, op),
            _ => false,
        }
    }

    fn audit_shared_view(
        &mut self,
        types: &TypeTable,
        base_ty: TypeId,
        proj: &[Proj],
        res: ValueId,
        st: &VecArrState,
    ) -> bool {
        match step_field_path_proj(types, base_ty, proj, st.path) {
            ProjStepResult::Matched(next_path) => {
                self.enqueue_in_fn(st, res, next_path, st.is_props_obj);
                true
            }
            ProjStepResult::SiblingField => true,
            ProjStepResult::SubFieldOfTarget | ProjStepResult::Unsupported => false,
        }
    }

    fn audit_cell_store(&mut self, site: OpSite<'_>, st: &VecArrState, cell: CellId) -> bool {
        let cell_key = VecArrCellState {
            fname: st.fname.clone(),
            cell,
            path: st.path,
            is_props_obj: st.is_props_obj,
            stack: st.stack,
        };
        if !self.visited_cells.insert(cell_key) {
            return true;
        }
        let types = &site.interns.types;
        for cblk in &site.func.blocks {
            for cop in cblk.all_ops() {
                match &cop.kind {
                    OpKind::CellAlloc(c) if *c == cell => {}
                    OpKind::CellStore { cell: c, v: cv } if *c == cell => {
                        if *cv != st.val {
                            return false;
                        }
                    }
                    OpKind::CellLoad(c) if *c == cell => {
                        let Some(res) = cop.result else { return false };
                        self.enqueue_in_fn(st, res, st.path, st.is_props_obj);
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path: proj,
                        mutable: false,
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        path: proj,
                        mutable: false,
                    } if *c == cell => {
                        let Some(res) = cop.result else { return false };
                        if !self.audit_shared_view(types, site.func.cells[*c].ty, proj, res, st) {
                            return false;
                        }
                    }
                    OpKind::Drop {
                        root: Root::Cell(c),
                        path: drop_path,
                        glue,
                    } if *c == cell
                        && !is_effectively_noop_drop_with_rcfree(
                            site.func,
                            site.interns,
                            self.env.funcs,
                            self.env.heap,
                            self.env.committed_rcfree,
                            Root::Cell(*c),
                            drop_path,
                            glue,
                        ) =>
                    {
                        return false;
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        mutable: true,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        mutable: true,
                        ..
                    } if *c == cell => return false,
                    _ => {}
                }
            }
        }
        true
    }

    fn audit_call_op(&mut self, site: OpSite<'_>, st: &VecArrState, op: &Op) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        if let Some(intr) = call_host_intrinsic(op, site.interns) {
            return self.audit_host_intrinsic(site, st, op, intr);
        }
        if st.path.is_empty() && is_jsx_element_creation_call(op, site.interns) {
            // React JSX elements treat `props` and `children` arrays as read-only.
            return true;
        }
        if !matches!(semantic, CallSemantic::Ordinary) {
            return false;
        }
        let RCallee::Direct { link_name, .. } = callee else {
            return false;
        };
        let Some(callee_s) = site.interns.str(*link_name) else {
            return false;
        };
        let callee_name = JsName::new(callee_s.to_owned());
        let Some(Ok(callee_fn)) = self.env.funcs.get(&callee_name) else {
            return false;
        };
        if is_empty_noop_fn(callee_fn) {
            return true;
        }
        let Some(next_stack) = self.stacks.push(
            st.stack,
            CallFrame {
                caller_fn: st.fname.clone(),
                call_bi: site.bi,
                call_oi: site.oi,
                call_res: op.result,
            },
        ) else {
            return false;
        };
        for (pos, &arg) in args.iter().enumerate() {
            if arg == st.val {
                let Some(&param) = callee_fn.params().get(pos) else {
                    return false;
                };
                self.enqueue(VecArrState {
                    fname: callee_name.clone(),
                    val: param,
                    path: st.path,
                    is_props_obj: st.is_props_obj,
                    stack: next_stack,
                });
            }
        }
        true
    }

    fn audit_host_intrinsic(
        &mut self,
        site: OpSite<'_>,
        st: &VecArrState,
        op: &Op,
        intr: HostIntrinsic,
    ) -> bool {
        let OpKind::Call { args, .. } = &op.kind else {
            return false;
        };
        match intr {
            HostIntrinsic::Erase | HostIntrinsic::Read
                if st.path.is_empty() && args.as_slice() == [st.val] =>
            {
                let Some(res) = op.result else { return false };
                self.enqueue_in_fn(st, res, st.path, st.is_props_obj);
                true
            }
            HostIntrinsic::ObjLit if st.path.is_empty() => {
                let is_direct = {
                    let du = &self.du_cache[&st.fname];
                    is_direct_react_element_objlit(op, site.func, site.interns, &du.defs, st.val)
                };
                if is_direct {
                    return true;
                }
                let Some(res) = op.result else { return false };
                self.enqueue_in_fn(st, res, SmallFieldPath::empty(), true);
                true
            }
            HostIntrinsic::ArrLit if st.path.is_empty() => {
                let Some(res) = op.result else { return false };
                self.enqueue_in_fn(st, res, SmallFieldPath::empty(), true);
                true
            }
            HostIntrinsic::PropSet if st.path.is_empty() && args.len() == 3 => {
                if st.is_props_obj && args[0] == st.val && args[2] != st.val {
                    // Setting another property on our fresh JSX props object.
                    true
                } else if args[2] == st.val && args[0] != st.val {
                    let obj_root = {
                        let du = &self.du_cache[&st.fname];
                        traces_to_fresh_objlit(site.func, site.interns, du, args[0])
                    };
                    let Some(obj_root) = obj_root else {
                        return false;
                    };
                    self.enqueue_in_fn(st, obj_root, SmallFieldPath::empty(), true);
                    true
                } else {
                    false
                }
            }
            HostIntrinsic::BoxRef if args.len() == 2 && args[1] == st.val && args[0] != st.val => {
                let Some(clos_fn) = resolve_closure_fn_name(
                    site.func.values[st.val].ty,
                    site.interns,
                    self.env.items,
                ) else {
                    return false;
                };
                let Some(Ok(cf)) = self.env.funcs.get(&clos_fn) else {
                    return false;
                };
                let Some(&p0) = cf.params().first() else {
                    return false;
                };
                let Some(next_stack) = self.stacks.push(
                    st.stack,
                    CallFrame {
                        caller_fn: st.fname.clone(),
                        call_bi: site.bi,
                        call_oi: site.oi,
                        call_res: op.result,
                    },
                ) else {
                    return false;
                };
                self.enqueue(VecArrState {
                    fname: clos_fn,
                    val: p0,
                    path: st.path,
                    is_props_obj: st.is_props_obj,
                    stack: next_stack,
                });
                true
            }
            _ => false,
        }
    }
}

/// Fail-closed forward audit proving a `HostIntrinsic::VecArr` result (which aliases `v.buf`
/// zero-copy via `__rt.nv_to_arr(v)`) flows strictly into read-only React JSX element creation
/// (`ObjLit` / `ArrLit` / `PropSet` on fresh `ObjLit` -> `jsx`/`jsxs`/`jsxDEV`/`createElement`)
/// and never escapes to any mutating JS method, arbitrary extern call, or exported boundary.
pub(super) fn is_read_only_vec_arr_js(
    env: VecArrAuditEnv<'_>,
    du_cache: &mut BTreeMap<JsName, DefsAndUses>,
    start_fn: &JsName,
    start_val: ValueId,
) -> bool {
    VecArrJsAnalyzer::new(env, du_cache, start_fn, start_val).run()
}

/// Fail-closed interprocedural read-only & no-observable-drop audit proving a deeply-`Freeze` GC
/// aggregate/collection `out_val` (e.g., `Vec<Item>`) returned from a custom-hook memo site is
/// never mutably borrowed, never mutated, never dropped with observable glue, and never escapes
/// to an unanalyzed or exported boundary — making zero-copy `RawToJs`/`RawFromJs` caching sound.
pub(super) fn is_read_only_gc_result(
    env: ReadOnlyAuditEnv<'_>,
    hook_name: &JsName,
    out_val: ValueId,
) -> bool {
    let empty_ignored = BTreeSet::new();
    are_read_only_gc_values(env, &[(hook_name.clone(), out_val, false)], &empty_ignored)
}

/// Whether `Transmute` converts between raw pointer / transparent raw-pointer newtypes
/// (`*mut T`, `*const T`, `NonNull<T>`, `Unique<T>`) with the exact same pointee type `T`.
/// Returns `Some(to_is_mut)` so callers can drop `is_shared_ref` when producing `*mut T`.
pub(super) fn same_pointee_raw_ptr_transmute(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<bool> {
    let from_p = types.peeled(from);
    let to_p = types.peeled(to);
    match (
        types.get(from_p).map(|d| &d.kind),
        types.get(to_p).map(|d| &d.kind),
    ) {
        (
            Some(TypeKind::RawPointer { pointee: p1, .. }),
            Some(TypeKind::RawPointer {
                pointee: p2,
                mutable: m2,
            }),
        ) if p1 == p2 => Some(*m2),
        _ => None,
    }
}

/// Audits a local mutable borrow/raw-view (`res: &mut Vec<T>` / `*mut Vec<T>`) created from a
/// tracked read-only container value (e.g., `ManuallyDrop::new(vec)` inside `Vec::into_iter`),
/// verifying EVERY use of `res` is strictly read-only (`VecLen`/`VecCapacity`/`VecIsEmpty`/
/// `NativeVecAsMutPtr`/`NativeVecAsPtr`/`NativeVecAsSlice`/`VecAsSlice`/`NativeStrAsStr`/
/// `StringAsStr`/noop call) and returning every extracted buffer pointer/slice `(val, is_shared)`
/// so the caller audits all downstream pointer/element reads and rejects any mutation.
pub(super) fn audit_local_mut_container_borrow(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    du: &DefsAndUses,
    seed: ValueId,
) -> Option<Vec<(ValueId, bool)>> {
    let mut visited = BTreeSet::from([seed]);
    let mut work = vec![seed];
    let mut derived: Vec<(ValueId, bool)> = Vec::new();
    let mut saw_std_read_op = false;
    while let Some(v) = work.pop() {
        if visited.len() > 32 || du.term_uses[v] {
            return None;
        }
        for &(bi, oi) in &du.uses[v] {
            let op = func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                    let r = op.result?;
                    if visited.insert(r) {
                        work.push(r);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    ..
                } if *s == v => {
                    let r = op.result?;
                    if visited.insert(r) {
                        work.push(r);
                    }
                }
                OpKind::Drop { glue, .. } if is_noop_drop_glue(glue, funcs, interns) => {}
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => match semantic {
                    CallSemantic::Standard(
                        StandardOperation::VecLen
                        | StandardOperation::VecCapacity
                        | StandardOperation::VecIsEmpty
                        | StandardOperation::NativeVecCapacity
                        | StandardOperation::StringLen
                        | StandardOperation::StringCapacity
                        | StandardOperation::NativeStrLen
                        | StandardOperation::NativeStrCapacity,
                    ) if args.as_slice() == [v] => {
                        saw_std_read_op = true;
                    }
                    CallSemantic::Standard(
                        StandardOperation::NativeVecAsMutPtr | StandardOperation::NativeVecAsPtr,
                    ) if args.as_slice() == [v] => {
                        let r = op.result?;
                        saw_std_read_op = true;
                        derived.push((r, false));
                    }
                    CallSemantic::Standard(
                        StandardOperation::NativeVecAsSlice
                        | StandardOperation::VecAsSlice
                        | StandardOperation::NativeStrAsStr
                        | StandardOperation::StringAsStr,
                    ) if args.as_slice() == [v] => {
                        let r = op.result?;
                        saw_std_read_op = true;
                        derived.push((r, true));
                    }
                    CallSemantic::Ordinary => {
                        let RCallee::Direct { link_name, .. } = callee else {
                            return None;
                        };
                        let cname = interns.str(*link_name)?;
                        let Ok(cf) = funcs.get(cname)? else {
                            return None;
                        };
                        if !is_empty_noop_fn(cf) {
                            return None;
                        }
                    }
                    _ => return None,
                },
                OpKind::NativeVec(nv) => {
                    use mires_jir_ssa::repr::NativeVecAction as A;
                    match nv.action {
                        A::Len { vec } | A::Capacity { vec } | A::IsEmpty { vec } if vec == v => {
                            saw_std_read_op = true;
                        }
                        A::AsMutPtr { vec } | A::AsPtr { vec } if vec == v => {
                            let r = op.result?;
                            saw_std_read_op = true;
                            derived.push((r, false));
                        }
                        A::AsSlice { vec } if vec == v => {
                            let r = op.result?;
                            saw_std_read_op = true;
                            derived.push((r, true));
                        }
                        _ => return None,
                    }
                }
                OpKind::SoaVec(soa) => {
                    use mires_jir_ssa::repr::SoaVecAction as A;
                    match soa.action {
                        A::Capacity { vec } if vec == v => {
                            saw_std_read_op = true;
                        }
                        A::AsMutPtr { vec } | A::AsPtr { vec } if vec == v => {
                            let r = op.result?;
                            saw_std_read_op = true;
                            derived.push((r, false));
                        }
                        A::AsSlice { vec } if vec == v => {
                            let r = op.result?;
                            saw_std_read_op = true;
                            derived.push((r, true));
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
    }
    saw_std_read_op.then_some(derived)
}

/// Worklist state for [`ReadOnlyGcAnalyzer`].
///
/// `is_shared_ref == true` means the value at `path` has already crossed an immutable `&T`
/// borrow of the deeply-`Freeze` root value; mutating a *wrapper* around `&T` (such as
/// `Cell<Option<Closure(&T)>>::take` in `memo_eval_probe`) cannot mutate `*(&T)`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct GcAuditState {
    fname: JsName,
    val: ValueId,
    path: SmallFieldPath,
    is_shared_ref: bool,
    stack: u32,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct GcCellState {
    fname: JsName,
    cell: CellId,
    path: SmallFieldPath,
    is_shared_ref: bool,
    stack: u32,
}

struct ReadOnlyGcAnalyzer<'a> {
    env: ReadOnlyAuditEnv<'a>,
    ignored_ops: &'a BTreeSet<(JsName, RBlockId, usize)>,
    du_cache: BTreeMap<JsName, DefsAndUses>,
    stacks: CallStackPool,
    visited: BTreeSet<GcAuditState>,
    visited_cells: BTreeSet<GcCellState>,
    work: Vec<GcAuditState>,
}

impl<'a> ReadOnlyGcAnalyzer<'a> {
    fn new(
        env: ReadOnlyAuditEnv<'a>,
        seeds: &[(JsName, ValueId, bool)],
        ignored_ops: &'a BTreeSet<(JsName, RBlockId, usize)>,
    ) -> Self {
        let mut analyzer = Self {
            env,
            ignored_ops,
            du_cache: BTreeMap::new(),
            stacks: CallStackPool::new(),
            visited: BTreeSet::new(),
            visited_cells: BTreeSet::new(),
            work: Vec::new(),
        };
        for (fname, val, is_shared_ref) in seeds {
            analyzer.enqueue(GcAuditState {
                fname: fname.clone(),
                val: *val,
                path: SmallFieldPath::empty(),
                is_shared_ref: *is_shared_ref,
                stack: CallStackPool::EMPTY,
            });
        }
        analyzer
    }

    fn enqueue(&mut self, st: GcAuditState) {
        if self.visited.insert(st.clone()) {
            self.work.push(st);
        }
    }

    fn enqueue_in_fn(
        &mut self,
        base: &GcAuditState,
        val: ValueId,
        path: SmallFieldPath,
        is_shared_ref: bool,
    ) {
        self.enqueue(GcAuditState {
            fname: base.fname.clone(),
            val,
            path,
            is_shared_ref,
            stack: base.stack,
        });
    }

    fn run(&mut self) -> bool {
        while let Some(st) = self.work.pop() {
            if self.visited.len() > MAX_RO_AUDIT_STATES {
                return false;
            }
            let (Some(Ok(func)), Some(interns)) = (
                self.env.funcs.get(&st.fname),
                self.env
                    .table
                    .get(&st.fname)
                    .and_then(|it| it.jir.interns()),
            ) else {
                return false;
            };
            let (term_used, uses_copy) = {
                let du = self
                    .du_cache
                    .entry(st.fname.clone())
                    .or_insert_with(|| build_defs_and_uses(func));
                (du.term_uses[st.val], du.uses[st.val].clone())
            };
            if term_used && !self.audit_terminator_uses(func, &st) {
                return false;
            }
            for (bi, oi) in uses_copy {
                if self.ignored_ops.contains(&(st.fname.clone(), bi, oi)) {
                    continue;
                }
                let site = OpSite {
                    func,
                    interns,
                    bi,
                    oi,
                };
                if !self.audit_op_use(site, &st) {
                    return false;
                }
            }
        }
        true
    }

    fn audit_terminator_uses(&mut self, func: &Func, st: &GcAuditState) -> bool {
        for block in &func.blocks {
            match &block.term {
                RTerm::Return(Some(rv)) if *rv == st.val => {
                    if let Some((frame, parent_stack)) = self.stacks.pop(st.stack) {
                        if let Some(call_res) = frame.call_res {
                            self.enqueue(GcAuditState {
                                fname: frame.caller_fn.clone(),
                                val: call_res,
                                path: st.path,
                                is_shared_ref: st.is_shared_ref,
                                stack: parent_stack,
                            });
                        }
                        continue;
                    }
                    if !self.audit_internal_return_callers(st) {
                        return false;
                    }
                }
                RTerm::Throw(Some(rv)) if *rv == st.val => return false,
                _ => {}
            }
            let mut edge_ok = true;
            block.term.for_each_target(|target| {
                for (pos, &arg) in target.args.iter().enumerate() {
                    if arg == st.val {
                        if let Some(&param) = func.blocks[target.block].params.get(pos) {
                            self.enqueue_in_fn(st, param, st.path, st.is_shared_ref);
                        } else {
                            edge_ok = false;
                        }
                    }
                }
            });
            if !edge_ok {
                return false;
            }
        }
        true
    }

    fn audit_internal_return_callers(&mut self, st: &GcAuditState) -> bool {
        let Some(item) = self.env.table.get(&st.fname) else {
            return false;
        };
        if !matches!(item.linkage, Linkage::Internal) {
            return false;
        }
        for other_name in self.env.live {
            let Some(other_item) = self.env.table.get(other_name) else {
                continue;
            };
            if other_item.kind != ItemKind::Fn {
                if other_item.refs.contains(&st.fname) {
                    return false;
                }
                continue;
            }
            let (Some(Ok(other_fn)), Some(other_interns)) =
                (self.env.funcs.get(other_name), other_item.jir.interns())
            else {
                if other_item.refs.contains(&st.fname) {
                    return false;
                }
                continue;
            };
            for ob in &other_fn.blocks {
                for oop in ob.all_ops() {
                    if !self.audit_return_caller_op(other_name, other_fn, other_interns, oop, st) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn audit_return_caller_op(
        &mut self,
        other_name: &JsName,
        other_fn: &Func,
        other_interns: &Interns,
        oop: &Op,
        st: &GcAuditState,
    ) -> bool {
        if let OpKind::Const(ConstTree::Global {
            target: GlobalReference::Function(f),
            ..
        }) = &oop.kind
        {
            if other_interns.str(f.link_name) == Some(st.fname.as_str()) {
                return false;
            }
        }
        if let OpKind::Cast {
            kind: CastKind::PointerCoercion | CastKind::Transmute,
            from,
            ..
        } = &oop.kind
        {
            if resolve_closure_fn_name(*from, other_interns, self.env.items).as_ref()
                == Some(&st.fname)
            {
                return false;
            }
        }
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &oop.kind
        else {
            return true;
        };
        if let Some(intr) = call_host_intrinsic(oop, other_interns) {
            let specs = host_closure_arg_specs(intr, args.len());
            for (pos, &a) in args.iter().enumerate() {
                if resolve_closure_fn_name(other_fn.values[a].ty, other_interns, self.env.items)
                    .as_ref()
                    == Some(&st.fname)
                {
                    let Some(spec) = specs.iter().find(|s| s.arg_idx == pos) else {
                        return false;
                    };
                    match spec.ret_mode {
                        HostClosureReturn::EscapesToJs => return false,
                        HostClosureReturn::ToCallResult => {
                            if let Some(call_res) = oop.result {
                                self.enqueue(GcAuditState {
                                    fname: other_name.clone(),
                                    val: call_res,
                                    path: st.path,
                                    is_shared_ref: st.is_shared_ref,
                                    stack: CallStackPool::EMPTY,
                                });
                            }
                        }
                    }
                }
            }
        } else if !matches!(semantic, CallSemantic::Ordinary)
            && args.iter().any(|&a| {
                resolve_closure_fn_name(other_fn.values[a].ty, other_interns, self.env.items)
                    .as_ref()
                    == Some(&st.fname)
            })
        {
            return false;
        }
        if let RCallee::Direct { link_name, .. } = callee {
            if other_interns.str(*link_name) == Some(st.fname.as_str()) {
                if !matches!(semantic, CallSemantic::Ordinary) {
                    return false;
                }
                if let Some(call_res) = oop.result {
                    self.enqueue(GcAuditState {
                        fname: other_name.clone(),
                        val: call_res,
                        path: st.path,
                        is_shared_ref: st.is_shared_ref,
                        stack: CallStackPool::EMPTY,
                    });
                }
            }
        }
        true
    }

    fn audit_op_use(&mut self, site: OpSite<'_>, st: &GcAuditState) -> bool {
        let Some(op) = site.func.blocks[site.bi].op(site.oi) else {
            return false;
        };
        let types = &site.interns.types;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) if *s == st.val => {
                let Some(res) = op.result else { return false };
                self.enqueue_in_fn(st, res, st.path, st.is_shared_ref);
                true
            }
            OpKind::SliceView { ptr, len } => {
                if *ptr == st.val {
                    if !st.path.is_empty() {
                        return false;
                    }
                    let Some(res) = op.result else { return false };
                    if is_mut_ref_or_mut_ptr(types, site.func.values[res].ty) && !st.is_shared_ref {
                        return false;
                    }
                    self.enqueue_in_fn(st, res, SmallFieldPath::empty(), st.is_shared_ref);
                    true
                } else {
                    *len == st.val && st.path.is_empty()
                }
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } if *v == st.val && (st.path.is_empty() || st.is_shared_ref) => true,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                ..
            } if *l == st.val && st.path.is_empty() => {
                let Some(res) = op.result else { return false };
                self.enqueue_in_fn(st, res, st.path, st.is_shared_ref);
                true
            }
            OpKind::Binary {
                op:
                    BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge,
                ..
            } if st.path.is_empty() => true,
            OpKind::Intrinsic { .. } => self.audit_intrinsic_op(site, st, op),
            OpKind::StoreThrough { ptr, v }
                if st.is_shared_ref && !st.path.is_empty() && *ptr == st.val && *v != st.val =>
            {
                true
            }
            OpKind::CellStore { cell, v: value } if *value == st.val => {
                self.audit_cell_store(site, st, *cell)
            }
            OpKind::Aggregate { .. } | OpKind::Field { .. } => {
                self.audit_aggregate_or_field(site, st, op)
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path: proj,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path: proj,
                mutable: false,
            } if *v == st.val => {
                let Some(res) = op.result else { return false };
                self.audit_shared_view(types, site.func.values[*v].ty, proj, res, st)
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path: proj,
                mutable: true,
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path: proj,
                mutable: true,
            } if *v == st.val => {
                let Some(res) = op.result else { return false };
                self.audit_mut_view(site, site.func.values[*v].ty, proj, res, st)
            }
            OpKind::SetField {
                base,
                variant: None,
                field,
                v,
            } if *base == st.val
                && *v != st.val
                && st
                    .path
                    .pop()
                    .is_some_and(|(_, expected)| expected != *field) =>
            {
                true
            }
            OpKind::Deref(p) if *p == st.val => self.audit_deref(site, st, op),
            OpKind::Cast { .. } => self.audit_cast(site, st, op),
            OpKind::Drop {
                root,
                path: drop_path,
                glue,
            } => self.audit_drop_glue(site, *root, drop_path, glue, st),
            OpKind::Discriminant(_) => true,
            OpKind::Call { .. } => self.audit_call_op(site, st, op),
            OpKind::NativeVec(nv) => {
                st.path.is_empty()
                    && is_read_only_std_op(nv.action.std_op())
                    && !is_mut_ref_or_mut_ptr(types, site.func.values[st.val].ty)
            }
            OpKind::SoaVec(soa) => match soa.action {
                mires_jir_ssa::repr::SoaVecAction::PtrCopy {
                    src,
                    dst,
                    volatile: false,
                    ..
                } => src == st.val && dst != st.val && st.is_shared_ref && st.path.is_empty(),
                mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { slice, .. } => {
                    if slice == st.val
                        && st.path.is_empty()
                        && !is_mut_ref_or_mut_ptr(types, site.func.values[st.val].ty)
                    {
                        let Some(res) = op.result else {
                            return false;
                        };
                        self.enqueue_in_fn(st, res, st.path, st.is_shared_ref);
                        true
                    } else {
                        false
                    }
                }
                _ => {
                    st.path.is_empty()
                        && soa.action.std_op().is_some_and(is_read_only_std_op)
                        && !is_mut_ref_or_mut_ptr(types, site.func.values[st.val].ty)
                }
            },
            _ => false,
        }
    }

    fn audit_intrinsic_op(&mut self, site: OpSite<'_>, st: &GcAuditState, op: &Op) -> bool {
        let OpKind::Intrinsic { name, args, .. } = &op.kind else {
            return false;
        };
        let Some(iname) = site.interns.str(*name) else {
            return false;
        };
        let types = &site.interns.types;
        match iname {
            "copy_nonoverlapping" | "copy"
                if args.len() >= 3
                    && args[0] == st.val
                    && args[1] != st.val
                    && st.is_shared_ref
                    && st.path.is_empty() =>
            {
                true
            }
            "offset" | "arith_offset"
                if args.len() >= 2 && args[0] == st.val && st.path.is_empty() =>
            {
                let Some(res) = op.result else { return false };
                self.enqueue_in_fn(st, res, st.path, st.is_shared_ref);
                true
            }
            "compare_bytes" | "raw_eq" | "ptr_offset_from" | "ptr_offset_from_unsigned"
                if st.path.is_empty() =>
            {
                true
            }
            "assume"
            | "assert_inhabited"
            | "assert_zero_valid"
            | "assert_mem_uninitialized_valid" => true,
            "read_via_copy" if args.len() == 1 && args[0] == st.val && st.path.is_empty() => {
                let Some(res) = op.result else { return false };
                let res_ty = site.func.values[res].ty;
                if !types.is_zst(res_ty) && !is_strict_eq_dep_ty(types, res_ty) {
                    self.enqueue_in_fn(st, res, SmallFieldPath::empty(), false);
                }
                true
            }
            _ => false,
        }
    }

    fn audit_shared_view(
        &mut self,
        types: &TypeTable,
        base_ty: TypeId,
        proj: &[Proj],
        res: ValueId,
        st: &GcAuditState,
    ) -> bool {
        if st.path.is_empty() {
            self.enqueue_in_fn(st, res, SmallFieldPath::empty(), true);
            return true;
        }
        match step_field_path_proj(types, base_ty, proj, st.path) {
            ProjStepResult::Matched(next_path) => {
                let next_shared = st.is_shared_ref || next_path.is_empty();
                self.enqueue_in_fn(st, res, next_path, next_shared);
                true
            }
            ProjStepResult::SubFieldOfTarget => {
                self.enqueue_in_fn(st, res, SmallFieldPath::empty(), true);
                true
            }
            ProjStepResult::SiblingField => true,
            ProjStepResult::Unsupported => false,
        }
    }

    fn audit_mut_view(
        &mut self,
        site: OpSite<'_>,
        base_ty: TypeId,
        proj: &[Proj],
        res: ValueId,
        st: &GcAuditState,
    ) -> bool {
        let types = &site.interns.types;
        if !st.path.is_empty() {
            match step_field_path_proj(types, base_ty, proj, st.path) {
                ProjStepResult::Matched(next_path) if st.is_shared_ref || !next_path.is_empty() => {
                    self.enqueue_in_fn(st, res, next_path, st.is_shared_ref);
                    true
                }
                ProjStepResult::SiblingField => true,
                _ => {
                    let du = &self.du_cache[&st.fname];
                    is_only_passed_to_noop_fn(site.func, site.interns, self.env.funcs, du, res)
                }
            }
        } else {
            let derived = {
                let du = &self.du_cache[&st.fname];
                audit_local_mut_container_borrow(site.func, site.interns, self.env.funcs, du, res)
            };
            if let Some(derived) = derived {
                for (dv, dshared) in derived {
                    self.enqueue_in_fn(st, dv, SmallFieldPath::empty(), dshared);
                }
                true
            } else {
                let du = &self.du_cache[&st.fname];
                is_only_passed_to_noop_fn(site.func, site.interns, self.env.funcs, du, res)
            }
        }
    }

    fn audit_drop_glue(
        &mut self,
        site: OpSite<'_>,
        root: Root,
        drop_path: &[Proj],
        glue: &DropGlue,
        st: &GcAuditState,
    ) -> bool {
        if is_effectively_noop_drop_with_rcfree(
            site.func,
            site.interns,
            self.env.funcs,
            self.env.heap,
            self.env.committed_rcfree,
            root,
            drop_path,
            glue,
        ) {
            return true;
        }
        let next_path = if drop_path.is_empty() {
            st.path
        } else {
            let base_ty = match root {
                Root::Value(rv) => site.func.values[rv].ty,
                Root::Cell(rc) => site.func.cells[rc].ty,
            };
            match step_field_path_proj(&site.interns.types, base_ty, drop_path, st.path) {
                ProjStepResult::Matched(np) => np,
                ProjStepResult::SiblingField => return true,
                ProjStepResult::SubFieldOfTarget | ProjStepResult::Unsupported => return false,
            }
        };
        let DropGlue::Direct(target) = glue else {
            return false;
        };
        let Some(dname_s) = site.interns.str(target.link_name) else {
            return false;
        };
        let dname = JsName::new(dname_s.to_owned());
        let Some(Ok(df)) = self.env.funcs.get(&dname) else {
            return false;
        };
        let Some(&p0) = df.params().first() else {
            return false;
        };
        let Some(next_stack) = self.stacks.push(
            st.stack,
            CallFrame {
                caller_fn: st.fname.clone(),
                call_bi: site.bi,
                call_oi: site.oi,
                call_res: None,
            },
        ) else {
            return false;
        };
        self.enqueue(GcAuditState {
            fname: dname,
            val: p0,
            path: next_path,
            is_shared_ref: st.is_shared_ref,
            stack: next_stack,
        });
        true
    }

    fn audit_cell_store(&mut self, site: OpSite<'_>, st: &GcAuditState, cell: CellId) -> bool {
        let cell_key = GcCellState {
            fname: st.fname.clone(),
            cell,
            path: st.path,
            is_shared_ref: st.is_shared_ref,
            stack: st.stack,
        };
        if !self.visited_cells.insert(cell_key) {
            return true;
        }
        let types = &site.interns.types;
        for cblk in &site.func.blocks {
            for cop in cblk.all_ops() {
                match &cop.kind {
                    // Overwriting a local stack cell replaces its binding without mutating any
                    // payload previously stored in `c`; every load, borrow, and drop of `c` is
                    // audited below.
                    OpKind::CellAlloc(c) | OpKind::CellStore { cell: c, .. } if *c == cell => {}
                    OpKind::CellLoad(c) if *c == cell => {
                        let Some(res) = cop.result else { return false };
                        self.enqueue_in_fn(st, res, st.path, st.is_shared_ref);
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path: proj,
                        mutable: false,
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        path: proj,
                        mutable: false,
                    } if *c == cell => {
                        let Some(res) = cop.result else { return false };
                        if !self.audit_shared_view(types, site.func.cells[*c].ty, proj, res, st) {
                            return false;
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path: proj,
                        mutable: true,
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        path: proj,
                        mutable: true,
                    } if *c == cell => {
                        let Some(res) = cop.result else { return false };
                        if !self.audit_mut_view(site, site.func.cells[*c].ty, proj, res, st) {
                            return false;
                        }
                    }
                    OpKind::Drop {
                        root: Root::Cell(c),
                        path: drop_path,
                        glue,
                    } if *c == cell => {
                        if !self.audit_drop_glue(site, Root::Cell(*c), drop_path, glue, st) {
                            return false;
                        }
                    }
                    _ => {}
                }
            }
        }
        true
    }

    fn audit_aggregate_or_field(&mut self, site: OpSite<'_>, st: &GcAuditState, op: &Op) -> bool {
        let types = &site.interns.types;
        match &op.kind {
            OpKind::Aggregate { fields, .. } => {
                let Some(res) = op.result else { return false };
                let res_ty = site.func.values[res].ty;
                if let Some((f, _)) = single_non_zst_field(types, res_ty) {
                    if fields.get(f as usize) == Some(&st.val) {
                        self.enqueue_in_fn(st, res, st.path, st.is_shared_ref);
                    }
                } else {
                    for (fi, &fv) in fields.iter().enumerate() {
                        if fv == st.val {
                            let Some(next_path) = st.path.push(fi as u32) else {
                                return false;
                            };
                            self.enqueue_in_fn(st, res, next_path, st.is_shared_ref);
                        }
                    }
                }
                true
            }
            OpKind::Field { base, field, .. } if *base == st.val => {
                let Some(res) = op.result else { return false };
                let res_ty = site.func.values[res].ty;
                if types.is_zst(res_ty) {
                    return true;
                }
                if let Some((sf, _)) = single_non_zst_field(types, site.func.values[*base].ty) {
                    if sf == *field && (!st.path.is_empty() || !is_strict_eq_dep_ty(types, res_ty))
                    {
                        self.enqueue_in_fn(st, res, st.path, st.is_shared_ref);
                    }
                } else if let Some((popped, expected)) = st.path.pop() {
                    if expected == *field {
                        self.enqueue_in_fn(st, res, popped, st.is_shared_ref);
                    }
                } else if !is_strict_eq_dep_ty(types, res_ty) {
                    self.enqueue_in_fn(st, res, SmallFieldPath::empty(), st.is_shared_ref);
                }
                true
            }
            _ => false,
        }
    }

    fn audit_deref(&mut self, site: OpSite<'_>, st: &GcAuditState, op: &Op) -> bool {
        let Some(res) = op.result else { return false };
        let types = &site.interns.types;
        let res_ty = site.func.values[res].ty;
        if types.is_zst(res_ty) {
            return true;
        }
        if st.path.is_empty() {
            if !is_strict_eq_dep_ty(types, res_ty) {
                self.enqueue_in_fn(st, res, SmallFieldPath::empty(), st.is_shared_ref);
            }
        } else {
            self.enqueue_in_fn(st, res, st.path, st.is_shared_ref);
        }
        true
    }

    fn audit_cast(&mut self, site: OpSite<'_>, st: &GcAuditState, op: &Op) -> bool {
        let types = &site.interns.types;
        match &op.kind {
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                v: s,
                from,
                to,
                ..
            } if *s == st.val => {
                let from_is_raw_ptr = matches!(
                    types.get(types.peeled(*from)).map(|d| &d.kind),
                    Some(TypeKind::RawPointer { .. })
                );
                if is_mut_ref_or_mut_ptr(types, *to)
                    && !(st.is_shared_ref && !st.path.is_empty())
                    && !from_is_raw_ptr
                {
                    return false;
                }
                let Some(res) = op.result else { return false };
                self.enqueue_in_fn(st, res, st.path, st.is_shared_ref);
                true
            }
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: s,
                from,
                to,
                ..
            } if *s == st.val => {
                let Some(to_is_mut) = same_pointee_raw_ptr_transmute(types, *from, *to) else {
                    return false;
                };
                let Some(res) = op.result else { return false };
                self.enqueue_in_fn(st, res, st.path, st.is_shared_ref && !to_is_mut);
                true
            }
            _ => false,
        }
    }

    fn audit_call_op(&mut self, site: OpSite<'_>, st: &GcAuditState, op: &Op) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        let types = &site.interns.types;
        if let Some(intr) = call_host_intrinsic(op, site.interns) {
            return self.audit_call_host_intrinsic(site, st, op, intr);
        }
        if st.path.is_empty() && is_host_handle_like(types, site.func.values[st.val].ty) {
            if let Some(desc) = decode_extern_desc(op, site.interns) {
                if matches!(
                    desc.op,
                    JsOp::Get { .. } | JsOp::Index { .. } | JsOp::Has { .. }
                ) {
                    if let Some(res) = op.result {
                        if !is_strict_eq_dep_ty(types, site.func.values[res].ty) {
                            self.enqueue_in_fn(st, res, SmallFieldPath::empty(), false);
                        }
                    }
                    return true;
                }
            }
        }
        if let CallSemantic::Standard(std_op) = semantic {
            return self.audit_standard_call(site, st, callee, *std_op);
        }
        if !matches!(semantic, CallSemantic::Ordinary) {
            return false;
        }
        let RCallee::Direct { link_name, .. } = callee else {
            return false;
        };
        let Some(callee_s) = site.interns.str(*link_name) else {
            return false;
        };
        let callee_name = JsName::new(callee_s.to_owned());
        let (Some(Ok(callee_fn)), Some(callee_interns)) = (
            self.env.funcs.get(&callee_name),
            self.env
                .table
                .get(&callee_name)
                .and_then(|it| it.jir.interns()),
        ) else {
            return false;
        };
        if is_empty_noop_fn(callee_fn) {
            return true;
        }
        // Require `is_shared_ref` before shortcutting via `render_pure`: an owned `Vec<T>` passed
        // by value to a render-pure callee (`fn f(mut v: Vec<T>)`) may mutate its own parameter
        // buffer, so owned values must be audited inside the callee body.
        if st.is_shared_ref
            && st.path.is_empty()
            && self.env.render_pure.contains(&callee_name)
            && !contains_reference(&callee_interns.types, callee_fn.sig.result, 3)
            && args.iter().enumerate().all(|(pos, &a)| {
                a != st.val
                    || callee_fn.params().get(pos).is_some_and(|&p| {
                        !contains_mut_ref_or_mut_ptr(
                            &callee_interns.types,
                            callee_fn.values[p].ty,
                            3,
                        )
                    })
            })
        {
            return true;
        }
        let Some(next_stack) = self.stacks.push(
            st.stack,
            CallFrame {
                caller_fn: st.fname.clone(),
                call_bi: site.bi,
                call_oi: site.oi,
                call_res: op.result,
            },
        ) else {
            return false;
        };
        for (pos, &arg) in args.iter().enumerate() {
            if arg == st.val {
                let Some(&param) = callee_fn.params().get(pos) else {
                    return false;
                };
                self.enqueue(GcAuditState {
                    fname: callee_name.clone(),
                    val: param,
                    path: st.path,
                    is_shared_ref: st.is_shared_ref,
                    stack: next_stack,
                });
            }
        }
        true
    }

    fn audit_call_host_intrinsic(
        &mut self,
        site: OpSite<'_>,
        st: &GcAuditState,
        op: &Op,
        intr: HostIntrinsic,
    ) -> bool {
        let OpKind::Call { args, .. } = &op.kind else {
            return false;
        };
        let types = &site.interns.types;
        match intr {
            HostIntrinsic::BoxRef if args.len() == 2 && args[1] == st.val => {
                let Some(clos_fn) = resolve_closure_fn_name(
                    site.func.values[st.val].ty,
                    site.interns,
                    self.env.items,
                ) else {
                    return false;
                };
                let Some(Ok(cf)) = self.env.funcs.get(&clos_fn) else {
                    return false;
                };
                let Some(&p0) = cf.params().first() else {
                    return false;
                };
                let Some(next_stack) = self.stacks.push(
                    st.stack,
                    CallFrame {
                        caller_fn: st.fname.clone(),
                        call_bi: site.bi,
                        call_oi: site.oi,
                        call_res: op.result,
                    },
                ) else {
                    return false;
                };
                self.enqueue(GcAuditState {
                    fname: clos_fn,
                    val: p0,
                    path: st.path,
                    is_shared_ref: st.is_shared_ref,
                    stack: next_stack,
                });
                true
            }
            HostIntrinsic::VecArr if st.path.is_empty() && args.as_slice() == [st.val] => {
                let Some(res) = op.result else { return false };
                is_read_only_vec_arr_js(self.env.vec_arr_env(), &mut self.du_cache, &st.fname, res)
            }
            HostIntrinsic::PropGet
                if st.path.is_empty()
                    && args.len() == 2
                    && args[0] == st.val
                    && is_host_handle_like(types, site.func.values[st.val].ty) =>
            {
                if let Some(res) = op.result {
                    if !is_strict_eq_dep_ty(types, site.func.values[res].ty) {
                        self.enqueue_in_fn(st, res, SmallFieldPath::empty(), false);
                    }
                }
                true
            }
            _ => false,
        }
    }

    fn audit_standard_call(
        &self,
        site: OpSite<'_>,
        st: &GcAuditState,
        callee: &RCallee,
        std_op: StandardOperation,
    ) -> bool {
        let types = &site.interns.types;
        if st.path.is_empty()
            && is_read_only_std_op(std_op)
            && !is_mut_ref_or_mut_ptr(types, site.func.values[st.val].ty)
        {
            return true;
        }
        if matches!(
            std_op,
            StandardOperation::VecDrop
                | StandardOperation::StringDrop
                | StandardOperation::BTreeMapDrop
                | StandardOperation::BoxDrop
                | StandardOperation::RcDrop
        ) {
            if let RCallee::Direct { link_name, .. } = callee {
                if site
                    .interns
                    .str(*link_name)
                    .and_then(|s| self.env.funcs.get(s))
                    .is_some_and(|r| r.as_ref().is_ok_and(|f| is_empty_noop_fn(f)))
                {
                    return true;
                }
            }
            if let Some(h) = self.env.heap {
                let drop_target_ty = types
                    .pointee(site.func.values[st.val].ty)
                    .unwrap_or(site.func.values[st.val].ty);
                if !ty_needs_effective_drop(types, h, self.env.committed_rcfree, drop_target_ty) {
                    return true;
                }
            }
        }
        false
    }
}

pub(super) fn are_read_only_gc_values(
    env: ReadOnlyAuditEnv<'_>,
    seeds: &[(JsName, ValueId, bool)],
    ignored_ops: &BTreeSet<(JsName, RBlockId, usize)>,
) -> bool {
    ReadOnlyGcAnalyzer::new(env, seeds, ignored_ops).run()
}
