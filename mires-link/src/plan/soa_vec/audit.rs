//! Fail-closed intra-function and constant-tree SoA escape/operation auditor.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::analysis::reach::{self, InterceptedOpPolicy};
use crate::analysis::type_escape::body_mentioned_types;
use crate::item::{JsName, LinkItem};
use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{Carrier, Func, Op, OpKind, Proj, RBlockId, RCallee, Root, ValueId};
use crate::jir::semantic::{
    CallSemantic, CastKind, ConstTree, DropGlue, GlobalReference, StandardOperation,
};
use crate::jir::types::{
    AdtKind, AllocatorIdentity, FieldKey, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};
use crate::lower::js::value;

use super::discover::{
    call_vec_ty, collect_any_soa_mentions, collect_soa_container_or_ptr_mentions,
    for_each_func_referenced_type, is_soa_array, is_soa_array_ptr, is_soa_elem, is_soa_elem_ptr,
    is_soa_global_boxed_slice, is_soa_slice, is_soa_slice_ptr, is_soa_vec, place_final_ty,
};
use super::{soa_debug, CandidateShape, SoaChildKind};

/// Fail-closed intra-function SoA auditor for one JIR-R [`Func`].
pub(super) struct SoaFuncAuditor<'a> {
    pub(super) fn_name: &'a JsName,
    pub(super) func: &'a Func,
    pub(super) types: &'a TypeTable,
    pub(super) interns: &'a Interns,
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) direct_ok_fns: &'a HashSet<&'a str>,
    pub(super) op_policy: InterceptedOpPolicy,
    pub(super) candidates: &'a BTreeMap<TypeId, CandidateShape>,
    pub(super) touching_types: &'a HashSet<TypeId>,
}

/// One `BorrowView` / `RawView` operation site audited by [`SoaFuncAuditor::audit_place_view`].
#[derive(Clone, Copy)]
pub(super) struct PlaceViewAuditSite<'a> {
    pub(super) root: Root,
    pub(super) path: &'a [Proj],
    pub(super) result: Option<ValueId>,
}

struct FuncViewIndex<'a> {
    const_scalars: &'a [bool],
    soa_boxed_roots: &'a BTreeSet<(bool, u32)>,
    sub_views: &'a BTreeMap<ValueId, (TypeId, Vec<u32>)>,
}

impl SoaFuncAuditor<'_> {
    #[inline]
    fn collect_any_mentions(&self, ty: TypeId, out: &mut BTreeSet<TypeId>) {
        if self.touching_types.contains(&ty) {
            collect_any_soa_mentions(self.types, ty, self.candidates, out);
        }
    }

    #[inline]
    fn collect_container_or_ptr_mentions(&self, ty: TypeId, out: &mut BTreeSet<TypeId>) {
        if self.touching_types.contains(&ty) {
            collect_soa_container_or_ptr_mentions(self.types, ty, self.candidates, out);
        }
    }

    pub(super) fn audit(&self) -> BTreeSet<TypeId> {
        let mut to_disqualify: BTreeSet<TypeId> = BTreeSet::new();
        self.audit_forbidden_containers(&mut to_disqualify);
        if to_disqualify.len() == self.candidates.len() {
            return to_disqualify;
        }
        self.audit_non_baseline_carriers(&mut to_disqualify);
        if to_disqualify.len() == self.candidates.len() {
            return to_disqualify;
        }

        // Pre-index value uses and terminator uses in dense Vecs indexed by `ValueId.0`.
        let n_vals = self.func.values.len();
        let mut value_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); n_vals];
        let mut term_uses: Vec<bool> = vec![false; n_vals];
        let mut const_scalars: Vec<bool> = vec![false; n_vals];
        let mut soa_boxed_roots: BTreeSet<(bool, u32)> = BTreeSet::new();
        let root_key = |r: Root| match r {
            Root::Value(v) => (false, v.0),
            Root::Cell(c) => (true, c.0),
        };
        for (bi, block) in self.func.blocks.iter_enumerated() {
            block.term.for_each_use(|v| {
                if let Some(slot) = term_uses.get_mut(v.0 as usize) {
                    *slot = true;
                }
            });
            for (oi, op) in block.all_ops().enumerate() {
                if let (
                    Some(res),
                    OpKind::Const(ConstTree::Scalar { .. } | ConstTree::Address(_)),
                ) = (op.result, &op.kind)
                {
                    if let Some(slot) = const_scalars.get_mut(res.0 as usize) {
                        *slot = true;
                    }
                }
                if let OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } =
                    &op.kind
                {
                    if path.is_empty() {
                        if let Some(rty) = self.func.root_ty(*root) {
                            if is_soa_elem(self.types, rty, self.candidates).is_some() {
                                soa_boxed_roots.insert(root_key(*root));
                            }
                        }
                    }
                }
                op.kind.for_each_use(|u| {
                    if let Some(slot) = value_uses.get_mut(u.0 as usize) {
                        slot.push((bi, oi));
                    }
                });
            }
        }

        // 3a. Discover every local BorrowView/RawView landing on a nested flattened SoA
        //     sub-aggregate (e.g. `&tokens[i].span`), closing over chained projections.
        let sub_views = self.discover_sub_views(&value_uses, &soa_boxed_roots);

        // 3b. Audit every op in every block (fail-closed).
        let mut bool_views: Vec<(TypeId, Option<ValueId>)> = Vec::new();
        let debug = soa_debug();
        let views = FuncViewIndex {
            const_scalars: &const_scalars,
            soa_boxed_roots: &soa_boxed_roots,
            sub_views: &sub_views,
        };

        for block in &self.func.blocks {
            for op in block.all_ops() {
                if to_disqualify.len() == self.candidates.len() {
                    return to_disqualify;
                }
                let before_len = to_disqualify.len();
                self.audit_op(op, &views, &mut to_disqualify, &mut bool_views);
                if debug && to_disqualify.len() > before_len {
                    let extra = self.format_debug_op_extra(op);
                    eprintln!(
                        "[soa] op in {} flagged {:?}: {:?}{}",
                        self.fn_name, to_disqualify, op.kind, extra
                    );
                }
            }
        }

        // 4a. Validate every SoA `bool` field borrow.
        self.validate_bool_views(
            &bool_views,
            &value_uses,
            &term_uses,
            debug,
            &mut to_disqualify,
        );

        // 4b. Validate every nested flattened SoA sub-aggregate borrow (`&elem.sub` / `&mut elem.sub`).
        self.validate_sub_views(
            &sub_views,
            &value_uses,
            &term_uses,
            debug,
            &mut to_disqualify,
        );

        to_disqualify
    }

    fn audit_op(
        &self,
        op: &Op,
        views: &FuncViewIndex<'_>,
        to_disqualify: &mut BTreeSet<TypeId>,
        bool_views: &mut Vec<(TypeId, Option<ValueId>)>,
    ) {
        match &op.kind {
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                self.audit_place_view(
                    PlaceViewAuditSite {
                        root: *root,
                        path,
                        result: op.result,
                    },
                    views.soa_boxed_roots,
                    views.sub_views,
                    to_disqualify,
                    bool_views,
                );
            }
            OpKind::Field { base, field, .. } | OpKind::SetField { base, field, .. } => {
                if *field == 0 {
                    if let Some(base_def) = self.func.values.get(*base) {
                        if let Some(t) = is_soa_vec(self.types, base_def.ty, self.candidates) {
                            to_disqualify.insert(t);
                        }
                    }
                }
            }
            OpKind::Aggregate { ty, .. } => {
                if let Some(t) = is_soa_vec(self.types, *ty, self.candidates)
                    .or_else(|| is_soa_global_boxed_slice(self.types, *ty, self.candidates))
                {
                    to_disqualify.insert(t);
                }
            }
            OpKind::Const(tree) => {
                if let Some(res) = op.result {
                    if let Some(res_def) = self.func.values.get(res) {
                        self.audit_const_tree(tree, res_def.ty, 0, to_disqualify);
                    }
                }
            }
            OpKind::SliceView { ptr, .. } => {
                if let Some(res) = op.result {
                    if let Some(res_def) = self.func.values.get(res) {
                        if let Some(t) = is_soa_slice_ptr(self.types, res_def.ty, self.candidates) {
                            let ptr_ok =
                                self.func.values.get(*ptr).and_then(|d| {
                                    is_soa_elem_ptr(self.types, d.ty, self.candidates)
                                }) == Some(t);
                            if !ptr_ok {
                                to_disqualify.insert(t);
                            }
                        }
                    }
                }
            }
            OpKind::Cast { kind, v, from, to } => {
                self.audit_cast(*kind, *v, *from, *to, views.const_scalars, to_disqualify);
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                self.audit_call(op, callee, args, semantic, to_disqualify);
            }
            OpKind::Intrinsic {
                name,
                types: inst_tys,
                args,
                ..
            } => {
                self.audit_intrinsic(op, *name, inst_tys, args, to_disqualify);
            }
            OpKind::Host { args, .. } => {
                for &arg in args {
                    if let Some(d) = self.func.values.get(arg) {
                        self.collect_any_mentions(d.ty, to_disqualify);
                    }
                }
                if let Some(res) = op.result {
                    if let Some(d) = self.func.values.get(res) {
                        self.collect_any_mentions(d.ty, to_disqualify);
                    }
                }
            }
            OpKind::Drop {
                root,
                path,
                glue: DropGlue::Dynamic,
            } => {
                if let Some(final_ty) = place_final_ty(self.func, self.types, *root, path) {
                    self.collect_container_or_ptr_mentions(final_ty, to_disqualify);
                }
            }
            OpKind::Drop {
                glue: DropGlue::None | DropGlue::Direct(_),
                ..
            }
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Repeat { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::VtableEq { .. } => {}
        }
    }

    fn format_debug_op_extra(&self, op: &Op) -> String {
        if let OpKind::Cast { from, to, .. } = &op.kind {
            format!(
                " [from={:?}({:?}) -> to={:?}({:?})]",
                self.types
                    .get(*from)
                    .and_then(|d| d.name)
                    .and_then(|s| self.interns.str(s)),
                self.types.get(self.types.peeled(*from)).map(|d| &d.kind),
                self.types
                    .get(*to)
                    .and_then(|d| d.name)
                    .and_then(|s| self.interns.str(s)),
                self.types.get(self.types.peeled(*to)).map(|d| &d.kind),
            )
        } else if let OpKind::Intrinsic { name, .. } = &op.kind {
            format!(" [intrinsic={:?}]", self.interns.str(*name))
        } else {
            String::new()
        }
    }

    pub(super) fn validate_bool_views(
        &self,
        bool_views: &[(TypeId, Option<ValueId>)],
        value_uses: &[Vec<(RBlockId, usize)>],
        term_uses: &[bool],
        debug: bool,
        to_disqualify: &mut BTreeSet<TypeId>,
    ) {
        for &(elem_ty, view_opt) in bool_views {
            if to_disqualify.contains(&elem_ty) {
                continue;
            }
            let Some(view_v) = view_opt else {
                to_disqualify.insert(elem_ty);
                continue;
            };
            if term_uses.get(view_v.0 as usize).copied().unwrap_or(false) {
                to_disqualify.insert(elem_ty);
                continue;
            }
            let Some(uses) = value_uses.get(view_v.0 as usize) else {
                continue;
            };
            let all_direct = uses.iter().all(|&(bi, oi)| {
                let Some(use_op) = self.func.blocks[bi].op(oi) else {
                    return false;
                };
                match &use_op.kind {
                    OpKind::Deref(p) => *p == view_v,
                    OpKind::StoreThrough { ptr, v } => *ptr == view_v && *v != view_v,
                    OpKind::Drop { glue, .. } => matches!(glue, DropGlue::None),
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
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
                    | OpKind::VtableEq { .. } => false,
                }
            });
            if !all_direct {
                if debug {
                    eprintln!(
                        "[soa] bool field view escaped in {} for {:?}",
                        self.fn_name, elem_ty
                    );
                }
                to_disqualify.insert(elem_ty);
            }
        }
    }

    pub(super) fn validate_sub_views(
        &self,
        sub_views: &BTreeMap<ValueId, (TypeId, Vec<u32>)>,
        value_uses: &[Vec<(RBlockId, usize)>],
        term_uses: &[bool],
        debug: bool,
        to_disqualify: &mut BTreeSet<TypeId>,
    ) {
        for (&view_v, (elem_ty, _)) in sub_views {
            if to_disqualify.contains(elem_ty) {
                continue;
            }
            if term_uses.get(view_v.0 as usize).copied().unwrap_or(false) {
                to_disqualify.insert(*elem_ty);
                continue;
            }
            let Some(uses) = value_uses.get(view_v.0 as usize) else {
                continue;
            };
            let all_direct = uses.iter().all(|&(bi, oi)| {
                let Some(use_op) = self.func.blocks[bi].op(oi) else {
                    return false;
                };
                match &use_op.kind {
                    OpKind::Deref(p) => *p == view_v,
                    OpKind::StoreThrough { ptr, v } => *ptr == view_v && *v != view_v,
                    OpKind::Drop { glue, .. } => matches!(glue, DropGlue::None),
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                        matches!(root, Root::Value(r) if *r == view_v)
                            && matches!(path.first(), Some(Proj::Deref))
                            && !path
                                .iter()
                                .any(|p| matches!(p, Proj::Index(i) if *i == view_v))
                    }
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::SliceView { .. }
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
                    | OpKind::VtableEq { .. } => false,
                }
            });
            if !all_direct {
                if debug {
                    eprintln!(
                        "[soa] nested sub-aggregate view escaped in {} for {:?}",
                        self.fn_name, elem_ty
                    );
                }
                to_disqualify.insert(*elem_ty);
            }
        }
    }

    pub(super) fn audit_forbidden_containers(&self, to_disqualify: &mut BTreeSet<TypeId>) {
        let mut bad_types = BTreeSet::new();
        for_each_func_referenced_type(self.func, |ty| {
            if !self.touching_types.contains(&ty) {
                return;
            }
            let Some(desc) = self.types.get(ty) else {
                return;
            };
            if desc.candidate() == RepresentationCandidate::Vec
                && desc.allocator() != AllocatorIdentity::Global
            {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if let Some(&elem) = args.first() {
                        if let Some(t) = is_soa_elem(self.types, elem, self.candidates) {
                            bad_types.insert(t);
                        }
                    }
                }
            }
            if desc.candidate() == RepresentationCandidate::Box {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if let Some(&inner) = args.first() {
                        let global_boxed_slice = desc.allocator() == AllocatorIdentity::Global
                            && is_soa_slice(self.types, inner, self.candidates).is_some();
                        if !global_boxed_slice {
                            if let Some(t) = is_soa_elem(self.types, inner, self.candidates)
                                .or_else(|| is_soa_slice(self.types, inner, self.candidates))
                                .or_else(|| {
                                    is_soa_array(self.types, inner, self.candidates).map(|(t, _)| t)
                                })
                            {
                                bad_types.insert(t);
                            }
                        }
                    }
                }
            }
            if matches!(
                desc.candidate(),
                RepresentationCandidate::Rc | RepresentationCandidate::Arc
            ) {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if let Some(&inner) = args.first() {
                        if let Some(t) = is_soa_slice(self.types, inner, self.candidates) {
                            bad_types.insert(t);
                        }
                    }
                }
            }
            if let Some(tail) = desc.js.unsized_tail() {
                if let Some(t) = is_soa_slice(self.types, tail.ty, self.candidates) {
                    bad_types.insert(t);
                }
            }
        });
        for t in bad_types {
            if soa_debug() {
                eprintln!(
                    "[soa] disqualify {:?} (forbidden container in {})",
                    t, self.fn_name
                );
            }
            to_disqualify.insert(t);
        }
    }

    pub(super) fn audit_non_baseline_carriers(&self, to_disqualify: &mut BTreeSet<TypeId>) {
        let mut non_baseline = BTreeSet::new();
        for v in &self.func.values {
            if v.carrier != Carrier::Baseline {
                self.collect_container_or_ptr_mentions(v.ty, &mut non_baseline);
            }
        }
        for t in non_baseline {
            if soa_debug() {
                eprintln!(
                    "[soa] disqualify {:?} (non-baseline carrier in {})",
                    t, self.fn_name
                );
            }
            to_disqualify.insert(t);
        }
    }

    /// Computes every `BorrowView` / `RawView` result in `self.func` that lands on a flattened
    /// nested sub-aggregate of an SoA candidate via exact worklist propagation over `value_uses`.
    pub(super) fn discover_sub_views(
        &self,
        value_uses: &[Vec<(RBlockId, usize)>],
        soa_boxed_roots: &BTreeSet<(bool, u32)>,
    ) -> BTreeMap<ValueId, (TypeId, Vec<u32>)> {
        let mut sub_views: BTreeMap<ValueId, (TypeId, Vec<u32>)> = BTreeMap::new();
        let has_any_nested = self.candidates.values().any(|s| {
            s.root
                .children
                .iter()
                .any(|c| matches!(c.kind, SoaChildKind::Nested(_)))
        });
        if !has_any_nested {
            return sub_views;
        }
        let mut worklist: Vec<ValueId> = Vec::new();
        for block in &self.func.blocks {
            for op in block.all_ops() {
                let (OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }) =
                    &op.kind
                else {
                    continue;
                };
                let Some(res) = op.result else {
                    continue;
                };
                if let Some((elem_t, sub_path)) =
                    self.walk_view_sub_path(*root, path, soa_boxed_roots, &sub_views)
                {
                    if !sub_path.is_empty() && sub_views.insert(res, (elem_t, sub_path)).is_none() {
                        worklist.push(res);
                    }
                }
            }
        }
        while let Some(v) = worklist.pop() {
            let Some(uses) = value_uses.get(v.0 as usize) else {
                continue;
            };
            for &(bi, oi) in uses {
                let Some(op) = self.func.blocks[bi].op(oi) else {
                    continue;
                };
                let (OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }) =
                    &op.kind
                else {
                    continue;
                };
                let Some(res) = op.result else {
                    continue;
                };
                if sub_views.contains_key(&res) {
                    continue;
                }
                if let Some((elem_t, sub_path)) =
                    self.walk_view_sub_path(*root, path, soa_boxed_roots, &sub_views)
                {
                    if !sub_path.is_empty() {
                        sub_views.insert(res, (elem_t, sub_path));
                        worklist.push(res);
                    }
                }
            }
        }
        sub_views
    }

    pub(super) fn walk_view_sub_path(
        &self,
        root: Root,
        path: &[Proj],
        soa_boxed_roots: &BTreeSet<(bool, u32)>,
        sub_views: &BTreeMap<ValueId, (TypeId, Vec<u32>)>,
    ) -> Option<(TypeId, Vec<u32>)> {
        let mut cur_ty = self.func.root_ty(root)?;
        let root_key = match root {
            Root::Value(v) => (false, v.0),
            Root::Cell(c) => (true, c.0),
        };
        let mut from_soa_elem: Option<(TypeId, Vec<u32>)> = if soa_boxed_roots.contains(&root_key) {
            is_soa_elem(self.types, cur_ty, self.candidates).map(|t| (t, Vec::new()))
        } else {
            None
        };
        let mut step_iter = path.iter();
        if let Root::Value(r) = root {
            if let Some((elem_t, base_path)) = sub_views.get(&r) {
                if matches!(path.first(), Some(Proj::Deref)) {
                    cur_ty = value::pointee_of(self.types, cur_ty)?;
                    from_soa_elem = Some((*elem_t, base_path.clone()));
                    let _ = step_iter.next();
                }
            }
        }
        for step in step_iter {
            match step {
                Proj::Deref => {
                    let pointee = value::pointee_of(self.types, cur_ty)?;
                    if let Some(t) = is_soa_elem(self.types, pointee, self.candidates) {
                        from_soa_elem = Some((t, Vec::new()));
                    } else {
                        from_soa_elem = None;
                    }
                    cur_ty = pointee;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let raw_elem = match value::kind(self.types, self.types.peeled(cur_ty)) {
                        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                            Some(*element)
                        }
                        _ => None,
                    };
                    if let Some(t) =
                        is_soa_slice(self.types, cur_ty, self.candidates).or_else(|| {
                            is_soa_array(self.types, cur_ty, self.candidates).map(|(t, _)| t)
                        })
                    {
                        from_soa_elem = Some((t, Vec::new()));
                        cur_ty = raw_elem.unwrap_or(t);
                    } else {
                        from_soa_elem = None;
                        cur_ty = raw_elem?;
                    }
                }
                Proj::Subslice { .. } | Proj::Downcast { .. } => {}
                Proj::Field {
                    field,
                    ty: field_ty,
                } => {
                    if let Some((elem_t, mut sub_path)) = from_soa_elem.take() {
                        if !self.types.is_zst(*field_ty) {
                            if self
                                .types
                                .field(cur_ty, None, mires_object::jir::types::FieldIdx(*field))
                                .is_some_and(|fd| matches!(fd.key, FieldKey::Transparent))
                            {
                                from_soa_elem = Some((elem_t, sub_path));
                            } else if let Some(shape) = self.candidates.get(&elem_t) {
                                if let Some(child) = shape
                                    .root
                                    .aggregate_at(&sub_path)
                                    .and_then(|a| a.child(*field))
                                {
                                    if matches!(child.kind, SoaChildKind::Nested(_)) {
                                        sub_path.push(*field);
                                        from_soa_elem = Some((elem_t, sub_path));
                                    }
                                }
                            }
                        }
                    }
                    cur_ty = *field_ty;
                }
            }
        }
        from_soa_elem
    }

    pub(super) fn audit_place_view(
        &self,
        site: PlaceViewAuditSite<'_>,
        soa_boxed_roots: &BTreeSet<(bool, u32)>,
        sub_views: &BTreeMap<ValueId, (TypeId, Vec<u32>)>,
        to_disqualify: &mut BTreeSet<TypeId>,
        bool_views: &mut Vec<(TypeId, Option<ValueId>)>,
    ) {
        let PlaceViewAuditSite { root, path, result } = site;
        let Some(mut cur_ty) = self.func.root_ty(root) else {
            return;
        };
        let root_key = match root {
            Root::Value(v) => (false, v.0),
            Root::Cell(c) => (true, c.0),
        };
        let mut from_soa_elem: Option<(TypeId, Vec<u32>)> =
            if !path.is_empty() && soa_boxed_roots.contains(&root_key) {
                is_soa_elem(self.types, cur_ty, self.candidates).map(|t| (t, Vec::new()))
            } else {
                None
            };
        let mut from_soa_slice: Option<TypeId> = None;
        let mut step_iter = path.iter();
        if let Root::Value(r) = root {
            if let Some((elem_t, base_path)) = sub_views.get(&r) {
                if matches!(path.first(), Some(Proj::Deref)) {
                    let Some(pointee) = value::pointee_of(self.types, cur_ty) else {
                        return;
                    };
                    cur_ty = pointee;
                    from_soa_elem = Some((*elem_t, base_path.clone()));
                    let _ = step_iter.next();
                }
            }
        }

        for step in step_iter {
            match step {
                Proj::Deref => {
                    let Some(pointee) = value::pointee_of(self.types, cur_ty) else {
                        return;
                    };
                    if let Some(t) = is_soa_elem(self.types, pointee, self.candidates) {
                        from_soa_elem = Some((t, Vec::new()));
                        from_soa_slice = None;
                    } else if let Some(t) = is_soa_slice(self.types, pointee, self.candidates) {
                        from_soa_slice = Some(t);
                        from_soa_elem = None;
                    } else {
                        from_soa_elem = None;
                        from_soa_slice = None;
                    }
                    cur_ty = pointee;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let raw_elem = match value::kind(self.types, self.types.peeled(cur_ty)) {
                        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                            Some(*element)
                        }
                        _ => None,
                    };
                    if let Some(t) =
                        is_soa_slice(self.types, cur_ty, self.candidates).or_else(|| {
                            is_soa_array(self.types, cur_ty, self.candidates).map(|(t, _)| t)
                        })
                    {
                        from_soa_elem = Some((t, Vec::new()));
                        from_soa_slice = None;
                        cur_ty = raw_elem.unwrap_or(t);
                    } else {
                        from_soa_elem = None;
                        from_soa_slice = None;
                        let Some(elem) = raw_elem else {
                            return;
                        };
                        cur_ty = elem;
                    }
                }
                Proj::Subslice { from, to, from_end } => {
                    if let Some((t, len)) = is_soa_array(self.types, cur_ty, self.candidates) {
                        let end = if *from_end {
                            len.saturating_sub(*to)
                        } else {
                            *to
                        };
                        if *from > 0 || end < len {
                            to_disqualify.insert(t);
                        }
                    }
                }
                Proj::Downcast { .. } => {}
                Proj::Field {
                    field,
                    ty: field_ty,
                } => {
                    if *field == 0 {
                        if let Some(t) = is_soa_vec(self.types, cur_ty, self.candidates) {
                            to_disqualify.insert(t);
                        }
                    }
                    if let Some((elem_t, mut sub_path)) = from_soa_elem.take() {
                        if !self.types.is_zst(*field_ty) {
                            if self
                                .types
                                .field(cur_ty, None, mires_object::jir::types::FieldIdx(*field))
                                .is_some_and(|fd| matches!(fd.key, FieldKey::Transparent))
                            {
                                from_soa_elem = Some((elem_t, sub_path));
                            } else if let Some(shape) = self.candidates.get(&elem_t) {
                                match shape
                                    .root
                                    .aggregate_at(&sub_path)
                                    .and_then(|a| a.child(*field))
                                {
                                    Some(child) => match child.kind.leaf_col() {
                                        Some(col_idx) => {
                                            if shape.fields[col_idx].scalar.is_bool() {
                                                bool_views.push((elem_t, result));
                                            }
                                        }
                                        None => {
                                            sub_path.push(*field);
                                            from_soa_elem = Some((elem_t, sub_path));
                                        }
                                    },
                                    None => {
                                        to_disqualify.insert(elem_t);
                                    }
                                }
                            }
                        }
                    }
                    from_soa_slice = None;
                    cur_ty = *field_ty;
                }
            }
        }

        if let Some(t) = is_soa_elem(self.types, cur_ty, self.candidates) {
            let exact_root = matches!(&from_soa_elem, Some((et, p)) if *et == t && p.is_empty());
            if !exact_root && !path.is_empty() {
                to_disqualify.insert(t);
            }
        }
        if let Some(t) = is_soa_slice(self.types, cur_ty, self.candidates) {
            if from_soa_slice != Some(t) {
                to_disqualify.insert(t);
            }
        }
        if let Some((elem_t, sub_path)) = from_soa_elem {
            if !sub_path.is_empty() && result.is_none() {
                to_disqualify.insert(elem_t);
            }
        }
    }

    pub(super) fn audit_const_tree(
        &self,
        tree: &ConstTree,
        ty: TypeId,
        depth: u32,
        to_disqualify: &mut BTreeSet<TypeId>,
    ) {
        audit_const_tree_with(
            ConstTreeAuditCx {
                table: self.table,
                types: self.types,
                interns: self.interns,
                candidates: self.candidates,
                op_policy: self.op_policy,
                touching_types: Some(self.touching_types),
            },
            tree,
            ty,
            depth,
            to_disqualify,
        );
    }

    pub(super) fn audit_cast(
        &self,
        kind: CastKind,
        v: ValueId,
        from: TypeId,
        to: TypeId,
        const_scalars: &[bool],
        to_disqualify: &mut BTreeSet<TypeId>,
    ) {
        if !self.touching_types.contains(&from) && !self.touching_types.contains(&to) {
            return;
        }
        let mut from_m = BTreeSet::new();
        let mut to_m = BTreeSet::new();
        self.collect_container_or_ptr_mentions(from, &mut from_m);
        self.collect_container_or_ptr_mentions(to, &mut to_m);
        if from_m.is_empty() && to_m.is_empty() {
            return;
        }

        let same_peeled_pointee = matches!(
            (
                value::pointee_of(self.types, from),
                value::pointee_of(self.types, to),
            ),
            (Some(p1), Some(p2)) if self.types.peeled(p1) == self.types.peeled(p2)
        );
        match kind {
            CastKind::PointerCoercion => {
                if same_peeled_pointee {
                    return;
                }
                // `&[T; N] -> &[T]` and `&mut [T; N] -> &mut [T]` array-to-slice unsizing:
                // - `N == 0` lowers directly to `soa::empty_slice_expr(layout)`.
                // - `N > 0` lowers directly to `{ $b: arr, $o: 0, $l: N }` because `[T; N]` uses
                //   `SoaCols` storage (`{ f0: TA0(N), f1: TA1(N), ... }`).
                if let (
                    Some(TypeKind::Reference {
                        pointee: src_pt,
                        mutable: src_mut,
                    }),
                    Some(TypeKind::Reference {
                        pointee: dst_pt,
                        mutable: dst_mut,
                    }),
                ) = (
                    value::kind(self.types, self.types.peeled(from)),
                    value::kind(self.types, self.types.peeled(to)),
                ) {
                    if src_mut == dst_mut {
                        if let (
                            Some(TypeKind::Array {
                                element: src_el, ..
                            }),
                            Some(TypeKind::Slice(dst_el)),
                        ) = (
                            value::kind(self.types, self.types.peeled(*src_pt)),
                            value::kind(self.types, self.types.peeled(*dst_pt)),
                        ) {
                            if self.types.peeled(*src_el) == self.types.peeled(*dst_el)
                                && is_soa_elem(self.types, *src_el, self.candidates).is_some()
                            {
                                return;
                            }
                        }
                    }
                }
                // Unsizing an outer struct (e.g. `&Radix4<f64>`, `Box<Radix4<f64>>`,
                // `Arc<Radix4<f64>>`) that merely *contains* SoA fields to `dyn Trait` is sound
                // because `audit_vtable_items` verifies every live vtable's drop & methods are in
                // `direct_ok_fns`. Still reject direct unsizing of `T`, `[T]`, `Vec<T>`, `Box<[T]>`,
                // or raw pointers.
                if is_safe_outer_unsize_to_dyn(self.types, from, to, self.candidates) {
                    return;
                }
                to_disqualify.extend(from_m);
                to_disqualify.extend(to_m);
            }
            CastKind::PtrToPtr => {
                if same_peeled_pointee {
                    return;
                }
                // `*const/mut [E] -> *const/mut E` drops `.len` from a slice pointer without
                // inspecting `E` (covers both SoA slices `[T] -> T` and outer container slices
                // `[Outer] -> Outer` such as `Vec<Outer>::append_elements`).
                if let (Some(p1), Some(p2)) = (
                    value::pointee_of(self.types, from),
                    value::pointee_of(self.types, to),
                ) {
                    if let Some(TypeKind::Slice(elem)) =
                        value::kind(self.types, self.types.peeled(p1))
                    {
                        if self.types.peeled(*elem) == self.types.peeled(p2) {
                            return;
                        }
                    }
                }
                to_disqualify.extend(from_m);
                to_disqualify.extend(to_m);
            }
            CastKind::Transmute => {
                if same_peeled_pointee {
                    return;
                }
                // `NonNull::dangling()` inside std/alloc helpers transmutes a fieldless alignment
                // enum / integer scalar (`from_m.is_empty()`) into a raw pointer to an outer
                // struct that merely contains SoA fields (e.g. `ArcInner<Radix4<f64>>`), never
                // inspecting or aliasing any SoA element buffer.
                if from_m.is_empty() && value::is_raw(self.types, to) {
                    let from_is_scalar_or_fieldless_enum =
                        match value::kind(self.types, self.types.peeled(from)) {
                            Some(TypeKind::Integer { .. }) => true,
                            Some(TypeKind::Adt {
                                kind: AdtKind::Enum { variants, .. },
                                ..
                            }) => variants.iter().all(|v| v.fields.is_empty()),
                            _ => false,
                        };
                    let to_pointee_non_direct =
                        value::pointee_of(self.types, to).is_some_and(|pt| {
                            is_soa_elem(self.types, pt, self.candidates).is_none()
                                && is_soa_slice(self.types, pt, self.candidates).is_none()
                                && is_soa_array(self.types, pt, self.candidates).is_none()
                                && is_soa_vec(self.types, pt, self.candidates).is_none()
                                && is_soa_global_boxed_slice(self.types, pt, self.candidates)
                                    .is_none()
                        });
                    if from_is_scalar_or_fieldless_enum && to_pointee_non_direct {
                        return;
                    }
                }
                to_disqualify.extend(from_m);
                to_disqualify.extend(to_m);
            }
            CastKind::PointerWithExposedProvenance => {
                if from_m.is_empty()
                    && is_soa_elem_ptr(self.types, to, self.candidates).is_some()
                    && value::is_raw(self.types, to)
                    && const_scalars.get(v.0 as usize).copied().unwrap_or(false)
                {
                    return;
                }
                to_disqualify.extend(from_m);
                to_disqualify.extend(to_m);
            }
            CastKind::PointerExposeProvenance => {
                if to_m.is_empty() && is_soa_elem_ptr(self.types, from, self.candidates).is_some() {
                    return;
                }
                to_disqualify.extend(from_m);
                to_disqualify.extend(to_m);
            }
            CastKind::Subtype => {
                if self.types.peeled(from) == self.types.peeled(to) {
                    return;
                }
                to_disqualify.extend(from_m);
                to_disqualify.extend(to_m);
            }
            CastKind::IntToInt
            | CastKind::FloatToInt
            | CastKind::FloatToFloat
            | CastKind::IntToFloat
            | CastKind::FnPtrToPtr
            | CastKind::DynUpcast { .. } => {
                to_disqualify.extend(from_m);
                to_disqualify.extend(to_m);
            }
        }
    }

    pub(super) fn audit_call(
        &self,
        op: &Op,
        callee: &RCallee,
        args: &[ValueId],
        semantic: &CallSemantic,
        to_disqualify: &mut BTreeSet<TypeId>,
    ) {
        if semantic.is_host() {
            for &arg in args {
                if let Some(d) = self.func.values.get(arg) {
                    self.collect_any_mentions(d.ty, to_disqualify);
                }
            }
            if let Some(res) = op.result {
                if let Some(d) = self.func.values.get(res) {
                    self.collect_any_mentions(d.ty, to_disqualify);
                }
            }
            return;
        }

        if let CallSemantic::Standard(std_op) = semantic {
            match classify_audit_std_op(*std_op) {
                SoaStdOpAudit::NativeVecOrResize => {
                    if let Some(vt) = call_vec_ty(self.func, self.types, op, *std_op, args) {
                        if is_soa_vec(self.types, vt, self.candidates).is_some()
                            || crate::analysis::heap::is_direct_global_vec_ty(self.types, vt)
                        {
                            return;
                        }
                    }
                }
                SoaStdOpAudit::BoxNew => {
                    // `Box::new(val)` for an outer struct `Outer` that merely contains `Vec<T>`
                    // fields lowers inline via `typed_heap.rs` (`[val]` / `t_box_new_blk(val, ..)`)
                    // without touching `T`'s SoA layout. Only `Box<T>` / `Box<[T]>` (or any
                    // fallback when `typed_heap_enabled` is off / unsized) conflicts with SoA.
                    let direct_target_bad = args.len() != 1
                        || !self.op_policy.typed_heap()
                        || op
                            .result
                            .and_then(|r| self.func.values.get(r))
                            .and_then(|d| value::pointee_of(self.types, d.ty))
                            .is_none_or(|pt| {
                                let peeled = self.types.peeled(pt);
                                !self
                                    .types
                                    .get(peeled)
                                    .is_some_and(|d| d.layout.size().is_some())
                                    || is_soa_elem(self.types, pt, self.candidates).is_some()
                                    || is_soa_slice(self.types, pt, self.candidates).is_some()
                            });
                    if direct_target_bad {
                        for &arg in args {
                            if let Some(d) = self.func.values.get(arg) {
                                self.collect_any_mentions(d.ty, to_disqualify);
                            }
                        }
                        if let Some(res) = op.result {
                            if let Some(d) = self.func.values.get(res) {
                                self.collect_any_mentions(d.ty, to_disqualify);
                            }
                        }
                    }
                    return;
                }
                SoaStdOpAudit::RcFromBox => {
                    let direct_target_bad = args.len() != 1
                        || args
                            .first()
                            .and_then(|&a| self.func.values.get(a))
                            .and_then(|d| value::pointee_of(self.types, d.ty))
                            .is_none_or(|pt| {
                                is_soa_elem(self.types, pt, self.candidates).is_some()
                                    || is_soa_slice(self.types, pt, self.candidates).is_some()
                            });
                    if direct_target_bad {
                        for &arg in args {
                            if let Some(d) = self.func.values.get(arg) {
                                self.collect_any_mentions(d.ty, to_disqualify);
                            }
                        }
                        if let Some(res) = op.result {
                            if let Some(d) = self.func.values.get(res) {
                                self.collect_any_mentions(d.ty, to_disqualify);
                            }
                        }
                        return;
                    }
                }
                SoaStdOpAudit::AlwaysDisqualifyAnyMention => {
                    for &arg in args {
                        if let Some(d) = self.func.values.get(arg) {
                            self.collect_any_mentions(d.ty, to_disqualify);
                        }
                    }
                    if let Some(res) = op.result {
                        if let Some(d) = self.func.values.get(res) {
                            self.collect_any_mentions(d.ty, to_disqualify);
                        }
                    }
                    return;
                }
                SoaStdOpAudit::CheckPolicy => {
                    // Non-intercepted standard operations (`OpInterception::Ordinary`, e.g.
                    // un-inlined `VecWithCapacity`, `VecPush`, `VecRangeIndex`) lower as ordinary
                    // direct Rust calls to their JIR bodies; fall through to the `direct_ok_fns`
                    // + Phase 2 body-audit check below.
                    if self.op_policy.is_intercepted_call_site(*std_op) {
                        let mut touched = BTreeSet::new();
                        for &arg in args {
                            if let Some(d) = self.func.values.get(arg) {
                                self.collect_container_or_ptr_mentions(d.ty, &mut touched);
                            }
                        }
                        if let Some(res) = op.result {
                            if let Some(d) = self.func.values.get(res) {
                                self.collect_container_or_ptr_mentions(d.ty, &mut touched);
                            }
                        }
                        if !touched.is_empty() {
                            to_disqualify.extend(touched);
                            return;
                        }
                    }
                }
            }
        }

        let mut touched = BTreeSet::new();
        for &arg in args {
            if let Some(d) = self.func.values.get(arg) {
                self.collect_container_or_ptr_mentions(d.ty, &mut touched);
            }
        }
        if let Some(res) = op.result {
            if let Some(d) = self.func.values.get(res) {
                self.collect_container_or_ptr_mentions(d.ty, &mut touched);
            }
        }
        if touched.is_empty() {
            return;
        }

        match callee {
            RCallee::Direct { link_name, .. } => {
                let Some(name_str) = self.interns.str(*link_name) else {
                    to_disqualify.extend(touched);
                    return;
                };
                if !self.direct_ok_fns.contains(name_str) {
                    to_disqualify.extend(touched);
                }
            }
            RCallee::Nop | RCallee::Virtual { .. } => {}
            RCallee::Runtime { .. } | RCallee::Foreign { .. } | RCallee::Indirect { .. } => {
                to_disqualify.extend(touched);
            }
        }
    }

    pub(super) fn audit_intrinsic(
        &self,
        op: &Op,
        name: StrId,
        inst_tys: &[TypeId],
        args: &[ValueId],
        to_disqualify: &mut BTreeSet<TypeId>,
    ) {
        let mut touched = BTreeSet::new();
        for &arg in args {
            if let Some(d) = self.func.values.get(arg) {
                self.collect_container_or_ptr_mentions(d.ty, &mut touched);
            }
        }
        if let Some(res) = op.result {
            if let Some(d) = self.func.values.get(res) {
                self.collect_container_or_ptr_mentions(d.ty, &mut touched);
            }
        }
        for &ty in inst_tys {
            self.collect_container_or_ptr_mentions(ty, &mut touched);
            if let Some(t) = is_soa_elem(self.types, ty, self.candidates) {
                touched.insert(t);
            }
        }
        if touched.is_empty() {
            return;
        }

        let Some(iname) = self.interns.str(name) else {
            to_disqualify.extend(touched);
            return;
        };
        match iname {
            "typed_swap_nonoverlapping"
            | "copy"
            | "copy_nonoverlapping"
            | "volatile_copy_memory"
            | "volatile_copy_nonoverlapping_memory" => {
                // Element-level SoA pointer copy/swap handles `*mut T` (and `*const T`), not
                // direct array-typed `*mut [T; N]` bulk copies; fail closed on `[T; N]` here.
                for &ty in inst_tys {
                    if let Some((t, _)) = is_soa_array(self.types, ty, self.candidates) {
                        to_disqualify.insert(t);
                    }
                }
            }
            "slice_get_unchecked"
            | "read_via_copy"
            | "volatile_load"
            | "unaligned_volatile_load"
            | "write_via_move"
            | "volatile_store"
            | "unaligned_volatile_store"
            | "offset"
            | "arith_offset"
            | "ptr_offset_from"
            | "ptr_offset_from_unsigned"
            | "ptr_metadata"
            | "size_of"
            | "min_align_of"
            | "align_of"
            | "needs_drop"
            | "type_id"
            | "type_name"
            | "forget"
            | "assume"
            | "black_box"
            | "likely"
            | "unlikely"
            | "const_eval_select" => {}
            "size_of_val" | "align_of_val" => {
                // Sized types evaluate to a constant; `[T]` evaluates to `len * stride` / `align`,
                // which works identically on SoA `{ buf: SoaCols, off, len }` slices. Fail closed
                // on `dyn Trait` or unknown unsized tails.
                let ok = inst_tys.first().is_some_and(|&ty| {
                    let peeled = self.types.peeled(ty);
                    self.types.get(ty).is_some_and(|d| d.layout.is_sized())
                        || matches!(
                            value::kind(self.types, peeled),
                            Some(TypeKind::Slice(_) | TypeKind::Str)
                        )
                });
                if !ok {
                    to_disqualify.extend(touched);
                }
            }
            "aggregate_raw_ptr" => {
                if let Some(res) = op.result {
                    if let Some(res_def) = self.func.values.get(res) {
                        if let Some(t) = is_soa_slice_ptr(self.types, res_def.ty, self.candidates) {
                            let data_ok = args
                                .first()
                                .and_then(|a| self.func.values.get(*a))
                                .and_then(|d| is_soa_elem_ptr(self.types, d.ty, self.candidates))
                                == Some(t);
                            if !data_ok {
                                to_disqualify.insert(t);
                            }
                        }
                    }
                }
            }
            "transmute" | "transmute_unchecked" => {
                let from_ty = args
                    .first()
                    .and_then(|a| self.func.values.get(*a))
                    .map(|d| d.ty);
                let to_ty = op
                    .result
                    .and_then(|r| self.func.values.get(r))
                    .map(|d| d.ty);
                let allowed = match (from_ty, to_ty) {
                    (Some(f), Some(t)) => {
                        let same_elem_ptr = matches!(
                            (
                                is_soa_elem_ptr(self.types, f, self.candidates),
                                is_soa_elem_ptr(self.types, t, self.candidates),
                            ),
                            (Some(a), Some(b)) if a == b
                        );
                        let same_slice_ptr = matches!(
                            (
                                is_soa_slice_ptr(self.types, f, self.candidates),
                                is_soa_slice_ptr(self.types, t, self.candidates),
                            ),
                            (Some(a), Some(b)) if a == b
                        );
                        same_elem_ptr || same_slice_ptr
                    }
                    _ => false,
                };
                if !allowed {
                    to_disqualify.extend(touched);
                }
            }
            _ => {
                to_disqualify.extend(touched);
            }
        }
    }
}

/// Classification of [`StandardOperation`] call sites for [`SoaFuncAuditor::audit_call`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SoaStdOpAudit {
    NativeVecOrResize,
    BoxNew,
    RcFromBox,
    AlwaysDisqualifyAnyMention,
    CheckPolicy,
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive StandardOperation match required by wildcard_enum_match_arm"
)]
fn classify_audit_std_op(std_op: StandardOperation) -> SoaStdOpAudit {
    use StandardOperation as S;
    match std_op {
        S::NativeVecNew
        | S::NativeVecWithCapacity
        | S::NativeVecFromElemZeroed
        | S::NativeVecFromArray
        | S::NativeVecCapacity
        | S::NativeVecAsPtr
        | S::NativeVecAsMutPtr
        | S::NativeVecAsSlice
        | S::NativeVecAsMutSlice
        | S::NativeVecReserve
        | S::NativeVecReserveExact
        | S::NativeVecTryReserve
        | S::NativeVecTryReserveExact
        | S::NativeVecShrinkTo
        | S::NativeVecTryShrinkTo
        | S::NativeVecGrowOne
        | S::NativeVecPush
        | S::NativeVecPushMut
        | S::NativeVecPop
        | S::NativeVecIntoBoxedSlice
        | S::VecAsSlice
        | S::VecResize => SoaStdOpAudit::NativeVecOrResize,
        S::BoxNew => SoaStdOpAudit::BoxNew,
        S::RcFromBox => SoaStdOpAudit::RcFromBox,
        S::NativeVecFromRawParts
        | S::SliceSort
        | S::SliceSortCmp
        | S::TypedAlloc
        | S::TypedRealloc
        | S::TypedDealloc
        | S::TypedDeallocRaw
        | S::BoxDrop
        | S::RcAllocSlice
        | S::ArcAllocSlice
        | S::RcFromVec
        | S::RcFromSliceCopy => SoaStdOpAudit::AlwaysDisqualifyAnyMention,
        S::VecNew
        | S::VecWithCapacity
        | S::VecLen
        | S::VecCapacity
        | S::VecPush
        | S::VecClear
        | S::VecReserve
        | S::VecAsMutSlice
        | S::VecPop
        | S::VecIsEmpty
        | S::VecRemove
        | S::VecIndex
        | S::VecIndexMut
        | S::VecDrop
        | S::StringNew
        | S::StringWithCapacity
        | S::StringLen
        | S::StringCapacity
        | S::StringPush
        | S::StringPushStr
        | S::StringClear
        | S::StringAsStr
        | S::StringDrop
        | S::SliceSwap
        | S::StringFmtWriteStr
        | S::StringFmtWriteChar
        | S::StringFmtWriteFmt
        | S::F64SpecToString
        | S::IntToString
        | S::BoolToString
        | S::CharToString
        | S::FormatArgumentNewDisplay
        | S::FormatArgsNew
        | S::FormatArgsToString
        | S::StrLen
        | S::StrIsCharBoundary
        | S::StrStartsWith
        | S::StrEndsWith
        | S::StrFind
        | S::StrRFind
        | S::StrContains
        | S::StrIndex
        | S::StrEq
        | S::StrCmp
        | S::StrStripPrefix
        | S::StrStripSuffix
        | S::StrTrim
        | S::StrTrimStart
        | S::StrTrimEnd
        | S::StrGet
        | S::StrPartialCmp
        | S::StrIsAscii
        | S::SliceIsAscii
        | S::FormatArgumentNewLowerHex
        | S::FormatArgumentNewUpperHex
        | S::F64FromStr
        | S::F32FromStr
        | S::StrToLowercase
        | S::StrToUppercase
        | S::StrByteAt
        | S::StrSliceUnchecked
        | S::VecPushMut
        | S::VecReserveExact
        | S::VecShrinkToFit
        | S::VecTruncate
        | S::VecSwapRemove
        | S::VecFromElem
        | S::VecExtendFromSlice
        | S::VecClone
        | S::SliceToVec
        | S::VecRangeIndex
        | S::VecRangeIndexMut
        | S::VecFromBoxArray
        | S::VecIter
        | S::VecIterMut
        | S::VecReplace
        | S::VecMemSwap
        | S::BTreeMapNew
        | S::BTreeMapLen
        | S::BTreeMapIsEmpty
        | S::BTreeMapClear
        | S::BTreeMapContainsKey
        | S::BTreeMapGet
        | S::BTreeMapGetMut
        | S::BTreeMapInsert
        | S::BTreeMapRemove
        | S::BTreeMapDrop
        | S::NativeStrNew
        | S::NativeStrWithCapacity
        | S::NativeStrFromStr
        | S::NativeStrAsStr
        | S::NativeStrLen
        | S::NativeStrCapacity
        | S::NativeStrPushStr
        | S::NativeStrPush
        | S::NativeStrClear
        | S::NativeStrTruncate
        | S::NativeStrReserve
        | S::NativeStrShrinkTo
        | S::NativeStrFromVec
        | S::NativeStrIntoBytes
        | S::NativeStrReplaceSlice
        | S::NativeStrExtendWithin
        | S::NativeStrCloneFrom
        | S::NativeStrToAsciiLowercase
        | S::NativeStrToAsciiUppercase
        | S::NativeStrRepeat
        | S::BstrEq
        | S::BstrCmp
        | S::BstrStartsWith
        | S::BstrEndsWith
        | S::BstrContains
        | S::BstrFindChar
        | S::BstrRfindChar
        | S::BstrFindStr
        | S::BstrRfindStr
        | S::BTreeMapIter
        | S::BTreeMapIterNext
        | S::BTreeMapIterNextBack
        | S::BTreeMapIterSizeHint
        | S::BTreeMapIterLen
        | S::BTreeMapIterClone
        | S::BTreeMapIterDefault
        | S::BTreeMapKeys
        | S::BTreeMapKeysNext
        | S::BTreeMapKeysNextBack
        | S::BTreeMapKeysSizeHint
        | S::BTreeMapKeysLen
        | S::BTreeMapKeysClone
        | S::BTreeMapKeysDefault
        | S::BTreeMapValues
        | S::BTreeMapValuesNext
        | S::BTreeMapValuesNextBack
        | S::BTreeMapValuesSizeHint
        | S::BTreeMapValuesLen
        | S::BTreeMapValuesClone
        | S::BTreeMapValuesDefault
        | S::BTreeMapIntoIter
        | S::BTreeMapIntoIterNext
        | S::BTreeMapIntoIterNextBack
        | S::BTreeMapIntoIterSizeHint
        | S::BTreeMapIntoIterLen
        | S::BTreeMapIntoIterDrop
        | S::BTreeMapIntoIterDefault
        | S::BTreeMapClone
        | S::TypeIdEq
        | S::TypeIdPartialEq
        | S::TypeIdPartialNe
        | S::RcNew
        | S::RcClone
        | S::RcDeref
        | S::RcDrop
        | S::RefCellNew
        | S::RefCellBorrow
        | S::RefCellBorrowMut
        | S::RefCellIntoInner
        | S::RefCellGetMut
        | S::RefCellReplace
        | S::RefCellRefDeref
        | S::RefCellRefMutDeref
        | S::RefCellRefMutDerefMut
        | S::StrFromUtf16
        | S::StrEncodeUtf16
        | S::EncodeUtf16Next
        | S::EncodeUtf16SizeHint
        | S::EncodeUtf16Count
        | S::VecFromEncodeUtf16
        | S::VecExtendEncodeUtf16
        | S::MutexNew
        | S::MutexLock
        | S::MutexTryLock
        | S::MutexIntoInner
        | S::MutexGetMut
        | S::MutexIsPoisoned
        | S::MutexClearPoison
        | S::MutexGuardDeref
        | S::MutexGuardDerefMut
        | S::RwLockNew
        | S::RwLockRead
        | S::RwLockTryRead
        | S::RwLockWrite
        | S::RwLockTryWrite
        | S::RwLockIntoInner
        | S::RwLockGetMut
        | S::RwLockIsPoisoned
        | S::RwLockClearPoison
        | S::RwLockReadGuardDeref
        | S::RwLockWriteGuardDeref
        | S::RwLockWriteGuardDerefMut
        | S::StrFromUtf16Lossy
        | S::StrEqIgnoreAsciiCase
        | S::StrTrimAscii
        | S::StrTrimAsciiStart
        | S::StrTrimAsciiEnd
        | S::StrReplace
        | S::StrReplacen
        | S::StrSplitOnce
        | S::StrRsplitOnce
        | S::StrChars
        | S::CharsNext
        | S::CharsNextBack
        | S::CharsCount
        | S::CharsAsStr
        | S::CharsSizeHint
        | S::SliceContainsU8
        | S::SliceStartsWithU8
        | S::SliceEndsWithU8
        | S::RcFromStr
        | S::RcFromString
        | S::RcSameAlloc
        | S::NativeStrPop
        | S::SliceReverse
        | S::SliceStartsWithU16
        | S::SliceEndsWithU16
        | S::SliceEqU16
        | S::SliceCmpU16
        | S::VecExtendFromVec
        | S::PanicHasCustomHook
        | S::PanicHookInstall
        | S::SliceRevSwap
        | S::SliceAlignTo
        | S::SliceCmp
        | S::PtrSwapNonOverlapping
        | S::PartialOrdLt
        | S::ZipNew => SoaStdOpAudit::CheckPolicy,
    }
}

/// Returns `true` when `from -> to` is an unsizing coercion of an outer struct/smart-pointer
/// (`&Outer -> &dyn Trait`, `Box<Outer> -> Box<dyn Trait>`, `Rc<Outer> -> Rc<dyn Trait>`,
/// `Arc<Outer> -> Arc<dyn Trait>`) whose concrete target is NOT directly an SoA element, slice,
/// array, `Vec`, `Box<[T]>`, or pointer.
fn is_safe_outer_unsize_to_dyn(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> bool {
    let is_direct_soa_ty = |ty: TypeId| {
        is_soa_elem(types, ty, candidates).is_some()
            || is_soa_slice(types, ty, candidates).is_some()
            || is_soa_array(types, ty, candidates).is_some()
            || is_soa_vec(types, ty, candidates).is_some()
            || is_soa_global_boxed_slice(types, ty, candidates).is_some()
            || is_soa_elem_ptr(types, ty, candidates).is_some()
            || is_soa_slice_ptr(types, ty, candidates).is_some()
            || is_soa_array_ptr(types, ty, candidates).is_some()
    };
    let Some(src_pt) = value::pointee_of(types, from) else {
        return false;
    };
    let Some(dst_pt) = value::pointee_of(types, to) else {
        return false;
    };
    let dst_peeled = types.peeled(dst_pt);
    let dst_is_dyn = match types.get(dst_peeled) {
        Some(desc) if matches!(desc.kind, TypeKind::Dynamic { .. }) => true,
        Some(desc) => desc.js.unsized_tail().is_some_and(|tail| {
            matches!(
                value::kind(types, types.peeled(tail.ty)),
                Some(TypeKind::Dynamic { .. })
            )
        }),
        None => false,
    };
    if !dst_is_dyn || is_direct_soa_ty(src_pt) {
        return false;
    }
    // When unsizing through a smart-pointer inner struct (e.g. `ArcInner<Outer>` ->
    // `ArcInner<dyn Trait>`), also verify the inner tail field itself is not a direct SoA type.
    if let Some(desc) = types.get(types.peeled(src_pt)) {
        if let Some(last_field) = desc.aggregate_fields().last() {
            if types
                .get(dst_peeled)
                .is_some_and(|d| d.js.unsized_tail().is_some())
                && is_direct_soa_ty(last_field.ty)
            {
                return false;
            }
        }
    }
    true
}

#[derive(Clone, Copy)]
pub(super) struct ConstTreeAuditCx<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) types: &'a TypeTable,
    pub(super) interns: &'a Interns,
    pub(super) candidates: &'a BTreeMap<TypeId, CandidateShape>,
    pub(super) op_policy: InterceptedOpPolicy,
    pub(super) touching_types: Option<&'a HashSet<TypeId>>,
}

impl ConstTreeAuditCx<'_> {
    #[inline]
    fn collect_container_or_ptr_mentions(self, ty: TypeId, out: &mut BTreeSet<TypeId>) {
        if self.touching_types.is_none_or(|set| set.contains(&ty)) {
            collect_soa_container_or_ptr_mentions(self.types, ty, self.candidates, out);
        }
    }
}

pub(super) fn audit_const_tree_with(
    cx: ConstTreeAuditCx<'_>,
    tree: &ConstTree,
    ty: TypeId,
    depth: u32,
    to_disqualify: &mut BTreeSet<TypeId>,
) {
    let ConstTreeAuditCx {
        table,
        types,
        interns,
        candidates,
        op_policy,
        touching_types: _,
    } = cx;
    if depth > 64 {
        cx.collect_container_or_ptr_mentions(ty, to_disqualify);
        return;
    }
    if matches!(tree, ConstTree::Unit) && types.crosses_transparent_union(ty) {
        return;
    }
    let peeled = types.peeled(ty);

    if let Some(t) = is_soa_vec(types, peeled, candidates) {
        if depth > 0 {
            to_disqualify.insert(t);
        }
        return;
    }

    if let Some(t) = is_soa_slice_ptr(types, peeled, candidates) {
        let is_top_empty = depth == 0
            && match tree {
                ConstTree::Slice(elems) => elems.is_empty(),
                ConstTree::SliceAddress { length, .. } => *length == 0,
                ConstTree::Unit
                | ConstTree::Scalar { .. }
                | ConstTree::Str(_)
                | ConstTree::Aggregate(_)
                | ConstTree::Variant { .. }
                | ConstTree::Reference(_)
                | ConstTree::Global { .. }
                | ConstTree::Address(_)
                | ConstTree::Dyn { .. }
                | ConstTree::StaticField { .. }
                | ConstTree::StaticSlice { .. }
                | ConstTree::ConstSlot { .. } => false,
            };
        if !is_top_empty {
            to_disqualify.insert(t);
        }
        return;
    }

    if let Some(t) = is_soa_elem_ptr(types, peeled, candidates) {
        let is_dangling_raw = value::is_raw(types, ty)
            && matches!(tree, ConstTree::Address(_) | ConstTree::Scalar { .. });
        if !is_dangling_raw {
            to_disqualify.insert(t);
        }
        return;
    }

    let Some(desc) = types.get(peeled) else {
        return;
    };

    match tree {
        ConstTree::Aggregate(fields) => match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct {
                    fields: sfields, ..
                },
                ..
            } => {
                for (field, sub) in sfields.iter().zip(fields) {
                    audit_const_tree_with(cx, sub, field.ty, depth + 1, to_disqualify);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            } => {
                if !fields.is_empty() {
                    cx.collect_container_or_ptr_mentions(ty, to_disqualify);
                }
            }
            TypeKind::Tuple(elems) => {
                for (&elem, sub) in elems.iter().zip(fields) {
                    audit_const_tree_with(cx, sub, elem, depth + 1, to_disqualify);
                }
            }
            TypeKind::Array { element, length } => {
                if *length > 0 {
                    if let Some(t) = is_soa_elem(types, *element, candidates) {
                        if fields.len() as u64 != *length
                            || !fields.iter().all(|sub| {
                                const_tree_matches_soa_shape(
                                    types,
                                    sub,
                                    &candidates[&t].root,
                                    &candidates[&t],
                                )
                            })
                        {
                            to_disqualify.insert(t);
                            return;
                        }
                    }
                }
                for sub in fields {
                    audit_const_tree_with(cx, sub, *element, depth + 1, to_disqualify);
                }
            }
            TypeKind::Closure { upvars, .. } => {
                for (&upvar, sub) in upvars.iter().zip(fields) {
                    audit_const_tree_with(cx, sub, upvar, depth + 1, to_disqualify);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => {
                cx.collect_container_or_ptr_mentions(ty, to_disqualify);
            }
        },
        ConstTree::ConstSlot { elements, .. } => {
            if let Some(pointee) = value::pointee_of(types, peeled) {
                for sub in elements {
                    audit_const_tree_with(cx, sub, pointee, depth + 1, to_disqualify);
                }
            }
        }
        ConstTree::Variant { variant, fields } => {
            if let Some(vdesc) = types.variant(peeled, *variant) {
                for (field, sub) in vdesc.fields.iter().zip(fields) {
                    audit_const_tree_with(cx, sub, field.ty, depth + 1, to_disqualify);
                }
            }
        }
        ConstTree::Reference(inner) => {
            if let Some(pointee) = value::pointee_of(types, peeled) {
                audit_const_tree_with(cx, inner, pointee, depth + 1, to_disqualify);
            }
        }
        ConstTree::Slice(elems) => {
            if let Some(pointee) = value::pointee_of(types, peeled) {
                if let Some(TypeKind::Slice(elem)) = value::kind(types, types.peeled(pointee)) {
                    for sub in elems {
                        audit_const_tree_with(cx, sub, *elem, depth + 1, to_disqualify);
                    }
                }
            }
        }
        ConstTree::Global { target, .. } => {
            if let GlobalReference::Function(target) = target {
                if let Some(s) = interns.str(target.link_name) {
                    if let Some(ti) = table.get(s) {
                        if reach::item_standard_op(ti)
                            .is_some_and(|op| op_policy.is_intercepted_native_vec(op))
                        {
                            if let (Some(ti_body), Some(ti_interns)) =
                                (ti.jir.body(), ti.jir.interns())
                            {
                                for mty in body_mentioned_types(ti_body) {
                                    collect_any_soa_mentions(
                                        &ti_interns.types,
                                        mty,
                                        candidates,
                                        to_disqualify,
                                    );
                                }
                            } else {
                                to_disqualify.extend(candidates.keys().copied());
                            }
                        }
                    }
                }
            }
            cx.collect_container_or_ptr_mentions(ty, to_disqualify);
        }
        ConstTree::Dyn { concrete, .. } => {
            collect_any_soa_mentions(types, *concrete, candidates, to_disqualify);
            cx.collect_container_or_ptr_mentions(ty, to_disqualify);
        }
        ConstTree::StaticField { .. } | ConstTree::StaticSlice { .. } => {
            cx.collect_container_or_ptr_mentions(ty, to_disqualify);
        }
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => {}
    }
}

fn const_tree_matches_soa_shape(
    types: &TypeTable,
    tree: &ConstTree,
    agg: &super::SoaAggregate,
    shape: &CandidateShape,
) -> bool {
    let ConstTree::Aggregate(fields) = tree else {
        return false;
    };
    for child in &agg.children {
        let Some(sub) = fields.get(child.field_idx as usize) else {
            return false;
        };
        match &child.kind {
            super::SoaChildKind::Leaf { col_idx } => {
                let mut cur = sub;
                while let ConstTree::Aggregate(inner) = cur {
                    let mut found = None;
                    for item in inner {
                        if !matches!(item, ConstTree::Unit) {
                            if found.is_some() {
                                return false;
                            }
                            found = Some(item);
                        }
                    }
                    let Some(next) = found else {
                        return false;
                    };
                    cur = next;
                }
                if !matches!(cur, ConstTree::Scalar { .. }) {
                    let _ = (&shape.fields[*col_idx], types);
                    return false;
                }
            }
            super::SoaChildKind::Nested(nested) => {
                if !const_tree_matches_soa_shape(types, sub, nested, shape) {
                    return false;
                }
            }
        }
    }
    true
}
