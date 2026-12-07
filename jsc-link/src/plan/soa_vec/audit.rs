//! Fail-closed intra-function and constant-tree SoA escape/operation auditor.

use std::collections::{BTreeMap, BTreeSet};

use crate::analysis::reach::{self, InterceptedOpPolicy};
use crate::analysis::type_escape::{body_mentioned_types, func_referenced_types};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{Carrier, Func, Op, OpKind, Proj, RBlockId, RCallee, Root, ValueId};
use crate::jir::semantic::{
    CallSemantic, CastKind, ConstTree, DropGlue, GlobalReference, StandardOperation,
};
use crate::jir::types::{
    AdtKind, AllocatorIdentity, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};
use crate::lower::js::value;

use super::discover::{
    call_vec_ty, collect_any_soa_mentions, collect_soa_container_or_ptr_mentions, is_soa_elem,
    is_soa_elem_ptr, is_soa_slice, is_soa_slice_ptr, is_soa_vec, place_final_ty,
};
use super::{soa_debug, CandidateSet, CandidateShape, SoaChildKind};

/// Fail-closed intra-function SoA auditor for one JIR-R [`Func`].
pub(super) struct SoaFuncAuditor<'a, F, V> {
    pub(super) fn_name: &'a JsName,
    pub(super) func: &'a Func,
    pub(super) types: &'a TypeTable,
    pub(super) interns: &'a Interns,
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub(super) repr_bodies: &'a BTreeMap<JsName, V>,
    pub(super) op_policy: InterceptedOpPolicy,
    pub(super) state: &'a mut CandidateSet,
}

impl<F, V> SoaFuncAuditor<'_, F, V> {
    pub(super) fn audit(&mut self) {
        self.audit_forbidden_containers();
        if self.state.candidates.is_empty() {
            return;
        }
        self.audit_non_baseline_carriers();
        if self.state.candidates.is_empty() {
            return;
        }

        // Pre-index value uses and terminator uses in dense Vecs indexed by `ValueId.0`.
        let n_vals = self.func.values.len();
        let mut value_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); n_vals];
        let mut term_uses: Vec<bool> = vec![false; n_vals];
        let mut const_scalars: Vec<bool> = vec![false; n_vals];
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
                op.kind.for_each_use(|u| {
                    if let Some(slot) = value_uses.get_mut(u.0 as usize) {
                        slot.push((bi, oi));
                    }
                });
            }
        }

        // 3a. Discover every local BorrowView/RawView landing on a nested flattened SoA
        //     sub-aggregate (e.g. `&tokens[i].span`), closing over chained projections.
        let sub_views = self.discover_sub_views(&value_uses);

        // 3b. Audit every op in every block (fail-closed).
        let mut bool_views: Vec<(TypeId, Option<ValueId>)> = Vec::new();
        let mut to_disqualify: BTreeSet<TypeId> = BTreeSet::new();
        let debug = soa_debug();

        for block in &self.func.blocks {
            for op in block.all_ops() {
                if self.state.candidates.is_empty() {
                    return;
                }
                let before_len = to_disqualify.len();
                match &op.kind {
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                        self.audit_place_view(
                            *root,
                            path,
                            op.result,
                            &sub_views,
                            &mut to_disqualify,
                            &mut bool_views,
                        );
                    }
                    OpKind::Field { base, field, .. } | OpKind::SetField { base, field, .. } => {
                        if *field == 0 {
                            if let Some(base_def) = self.func.values.get(*base) {
                                if let Some(t) =
                                    is_soa_vec(self.types, base_def.ty, &self.state.candidates)
                                {
                                    to_disqualify.insert(t);
                                }
                            }
                        }
                    }
                    OpKind::Aggregate { ty, .. } => {
                        if let Some(t) = is_soa_vec(self.types, *ty, &self.state.candidates) {
                            to_disqualify.insert(t);
                        }
                    }
                    OpKind::Const(tree) => {
                        if let Some(res) = op.result {
                            if let Some(res_def) = self.func.values.get(res) {
                                self.audit_const_tree(tree, res_def.ty, 0, &mut to_disqualify);
                            }
                        }
                    }
                    OpKind::SliceView { ptr, .. } => {
                        if let Some(res) = op.result {
                            if let Some(res_def) = self.func.values.get(res) {
                                if let Some(t) =
                                    is_soa_slice_ptr(self.types, res_def.ty, &self.state.candidates)
                                {
                                    let ptr_ok = self.func.values.get(*ptr).and_then(|d| {
                                        is_soa_elem_ptr(self.types, d.ty, &self.state.candidates)
                                    }) == Some(t);
                                    if !ptr_ok {
                                        to_disqualify.insert(t);
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Cast { kind, v, from, to } => {
                        self.audit_cast(*kind, *v, *from, *to, &const_scalars, &mut to_disqualify);
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        self.audit_call(op, callee, args, semantic, &mut to_disqualify);
                    }
                    OpKind::Intrinsic {
                        name,
                        types: inst_tys,
                        args,
                        ..
                    } => {
                        self.audit_intrinsic(op, *name, inst_tys, args, &mut to_disqualify);
                    }
                    OpKind::Host { args, .. } => {
                        for &arg in args {
                            if let Some(d) = self.func.values.get(arg) {
                                collect_any_soa_mentions(
                                    self.types,
                                    d.ty,
                                    &self.state.candidates,
                                    &mut to_disqualify,
                                );
                            }
                        }
                        if let Some(res) = op.result {
                            if let Some(d) = self.func.values.get(res) {
                                collect_any_soa_mentions(
                                    self.types,
                                    d.ty,
                                    &self.state.candidates,
                                    &mut to_disqualify,
                                );
                            }
                        }
                    }
                    OpKind::Drop {
                        root,
                        path,
                        glue: DropGlue::Dynamic,
                    } => {
                        if let Some(final_ty) = place_final_ty(self.func, self.types, *root, path) {
                            collect_soa_container_or_ptr_mentions(
                                self.types,
                                final_ty,
                                &self.state.candidates,
                                &mut to_disqualify,
                            );
                        }
                    }
                    _ => {}
                }
                if debug && to_disqualify.len() > before_len {
                    let extra = match &op.kind {
                        OpKind::Cast { from, to, .. } => format!(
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
                        ),
                        OpKind::Intrinsic { name, .. } => {
                            format!(" [intrinsic={:?}]", self.interns.str(*name))
                        }
                        _ => String::new(),
                    };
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

        for t in to_disqualify {
            self.state.disqualify(t);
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
                    OpKind::Deref(p) if *p == view_v => true,
                    OpKind::StoreThrough { ptr, v } if *ptr == view_v && *v != view_v => true,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => true,
                    _ => false,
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
                    OpKind::Deref(p) if *p == view_v => true,
                    OpKind::StoreThrough { ptr, v } if *ptr == view_v && *v != view_v => true,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => true,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(r),
                        path,
                        ..
                    } => {
                        *r == view_v
                            && matches!(path.first(), Some(Proj::Deref))
                            && !path
                                .iter()
                                .any(|p| matches!(p, Proj::Index(i) if *i == view_v))
                    }
                    _ => false,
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

    pub(super) fn audit_forbidden_containers(&mut self) {
        let mut bad_types = BTreeSet::new();
        for ty in func_referenced_types(self.func) {
            let Some(desc) = self.types.get(ty) else {
                continue;
            };
            if desc.candidate() == RepresentationCandidate::Vec
                && desc.allocator() != AllocatorIdentity::Global
            {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if let Some(&elem) = args.first() {
                        if let Some(t) = is_soa_elem(self.types, elem, &self.state.candidates) {
                            bad_types.insert(t);
                        }
                    }
                }
            }
            if desc.candidate() == RepresentationCandidate::Box {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if let Some(&inner) = args.first() {
                        if let Some(t) = is_soa_elem(self.types, inner, &self.state.candidates)
                            .or_else(|| is_soa_slice(self.types, inner, &self.state.candidates))
                        {
                            bad_types.insert(t);
                        }
                    }
                }
            }
            if let Some(tail) = desc.js.unsized_tail {
                if let Some(t) = is_soa_slice(self.types, tail.ty, &self.state.candidates) {
                    bad_types.insert(t);
                }
            }
        }
        for t in bad_types {
            if soa_debug() {
                eprintln!(
                    "[soa] disqualify {:?} (forbidden container in {})",
                    t, self.fn_name
                );
            }
            self.state.disqualify(t);
        }
    }

    pub(super) fn audit_non_baseline_carriers(&mut self) {
        let mut non_baseline = BTreeSet::new();
        for v in &self.func.values {
            if v.carrier != Carrier::Baseline {
                collect_soa_container_or_ptr_mentions(
                    self.types,
                    v.ty,
                    &self.state.candidates,
                    &mut non_baseline,
                );
            }
        }
        for t in non_baseline {
            if soa_debug() {
                eprintln!(
                    "[soa] disqualify {:?} (non-baseline carrier in {})",
                    t, self.fn_name
                );
            }
            self.state.disqualify(t);
        }
    }

    /// Computes every `BorrowView` / `RawView` result in `self.func` that lands on a flattened
    /// nested sub-aggregate of an SoA candidate via exact worklist propagation over `value_uses`.
    pub(super) fn discover_sub_views(
        &self,
        value_uses: &[Vec<(RBlockId, usize)>],
    ) -> BTreeMap<ValueId, (TypeId, Vec<u32>)> {
        let mut sub_views: BTreeMap<ValueId, (TypeId, Vec<u32>)> = BTreeMap::new();
        let has_any_nested = self.state.candidates.values().any(|s| {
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
                if let Some((elem_t, sub_path)) = self.walk_view_sub_path(*root, path, &sub_views) {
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
                if let Some((elem_t, sub_path)) = self.walk_view_sub_path(*root, path, &sub_views) {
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
        sub_views: &BTreeMap<ValueId, (TypeId, Vec<u32>)>,
    ) -> Option<(TypeId, Vec<u32>)> {
        let mut cur_ty = self.func.root_ty(root)?;
        let mut from_soa_elem: Option<(TypeId, Vec<u32>)> = None;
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
                    if let Some(t) = is_soa_elem(self.types, pointee, &self.state.candidates) {
                        from_soa_elem = Some((t, Vec::new()));
                    } else {
                        from_soa_elem = None;
                    }
                    cur_ty = pointee;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    if let Some(t) = is_soa_slice(self.types, cur_ty, &self.state.candidates) {
                        from_soa_elem = Some((t, Vec::new()));
                        cur_ty = t;
                    } else {
                        from_soa_elem = None;
                        cur_ty = match value::kind(self.types, self.types.peeled(cur_ty)) {
                            Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                                *element
                            }
                            _ => return None,
                        };
                    }
                }
                Proj::Subslice { .. } | Proj::Downcast { .. } => {}
                Proj::Field {
                    field,
                    ty: field_ty,
                } => {
                    if let Some((elem_t, mut sub_path)) = from_soa_elem.take() {
                        if !self.types.is_zst(*field_ty) {
                            if let Some(shape) = self.state.candidates.get(&elem_t) {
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
        root: Root,
        path: &[Proj],
        result: Option<ValueId>,
        sub_views: &BTreeMap<ValueId, (TypeId, Vec<u32>)>,
        to_disqualify: &mut BTreeSet<TypeId>,
        bool_views: &mut Vec<(TypeId, Option<ValueId>)>,
    ) {
        let Some(mut cur_ty) = self.func.root_ty(root) else {
            return;
        };
        let mut from_soa_elem: Option<(TypeId, Vec<u32>)> = None;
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
                    if let Some(t) = is_soa_elem(self.types, pointee, &self.state.candidates) {
                        from_soa_elem = Some((t, Vec::new()));
                        from_soa_slice = None;
                    } else if let Some(t) =
                        is_soa_slice(self.types, pointee, &self.state.candidates)
                    {
                        from_soa_slice = Some(t);
                        from_soa_elem = None;
                    } else {
                        from_soa_elem = None;
                        from_soa_slice = None;
                    }
                    cur_ty = pointee;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    if let Some(t) = is_soa_slice(self.types, cur_ty, &self.state.candidates) {
                        from_soa_elem = Some((t, Vec::new()));
                        from_soa_slice = None;
                        cur_ty = t;
                    } else {
                        from_soa_elem = None;
                        from_soa_slice = None;
                        cur_ty = match value::kind(self.types, self.types.peeled(cur_ty)) {
                            Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                                *element
                            }
                            _ => return,
                        };
                    }
                }
                Proj::Subslice { .. } | Proj::Downcast { .. } => {}
                Proj::Field {
                    field,
                    ty: field_ty,
                } => {
                    if *field == 0 {
                        if let Some(t) = is_soa_vec(self.types, cur_ty, &self.state.candidates) {
                            to_disqualify.insert(t);
                        }
                    }
                    if let Some((elem_t, mut sub_path)) = from_soa_elem.take() {
                        if !self.types.is_zst(*field_ty) {
                            if let Some(shape) = self.state.candidates.get(&elem_t) {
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

        if let Some(t) = is_soa_elem(self.types, cur_ty, &self.state.candidates) {
            let exact_root = matches!(&from_soa_elem, Some((et, p)) if *et == t && p.is_empty());
            if !exact_root {
                to_disqualify.insert(t);
            }
        }
        if let Some(t) = is_soa_slice(self.types, cur_ty, &self.state.candidates) {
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
                candidates: &self.state.candidates,
                op_policy: self.op_policy,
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
        let mut from_m = BTreeSet::new();
        let mut to_m = BTreeSet::new();
        collect_soa_container_or_ptr_mentions(
            self.types,
            from,
            &self.state.candidates,
            &mut from_m,
        );
        collect_soa_container_or_ptr_mentions(self.types, to, &self.state.candidates, &mut to_m);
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
                // `&[T; 0] -> &[T]` zero-length array unsizing to an empty SoA slice (e.g.
                // `alloc::vec::Drain::drop`'s `[].iter()`), lowered directly to
                // `soa::empty_slice_expr(layout)` in `rvalue.rs::fatten`.
                if let (
                    Some(TypeKind::Reference {
                        pointee: src_pt,
                        mutable: false,
                    }),
                    Some(TypeKind::Reference {
                        pointee: dst_pt,
                        mutable: false,
                    }),
                ) = (
                    value::kind(self.types, self.types.peeled(from)),
                    value::kind(self.types, self.types.peeled(to)),
                ) {
                    if let (
                        Some(TypeKind::Array {
                            element: src_el,
                            length: 0,
                        }),
                        Some(TypeKind::Slice(dst_el)),
                    ) = (
                        value::kind(self.types, self.types.peeled(*src_pt)),
                        value::kind(self.types, self.types.peeled(*dst_pt)),
                    ) {
                        if self.types.peeled(*src_el) == self.types.peeled(*dst_el)
                            && is_soa_elem(self.types, *src_el, &self.state.candidates).is_some()
                        {
                            return;
                        }
                    }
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
                to_disqualify.extend(from_m);
                to_disqualify.extend(to_m);
            }
            CastKind::PointerWithExposedProvenance => {
                if from_m.is_empty()
                    && is_soa_elem_ptr(self.types, to, &self.state.candidates).is_some()
                    && value::is_raw(self.types, to)
                    && const_scalars.get(v.0 as usize).copied().unwrap_or(false)
                {
                    return;
                }
                to_disqualify.extend(from_m);
                to_disqualify.extend(to_m);
            }
            CastKind::PointerExposeProvenance => {
                if to_m.is_empty()
                    && is_soa_elem_ptr(self.types, from, &self.state.candidates).is_some()
                {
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
            _ => {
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
                    collect_any_soa_mentions(
                        self.types,
                        d.ty,
                        &self.state.candidates,
                        to_disqualify,
                    );
                }
            }
            if let Some(res) = op.result {
                if let Some(d) = self.func.values.get(res) {
                    collect_any_soa_mentions(
                        self.types,
                        d.ty,
                        &self.state.candidates,
                        to_disqualify,
                    );
                }
            }
            return;
        }

        if let CallSemantic::Standard(std_op) = semantic {
            match std_op {
                StandardOperation::NativeVecNew
                | StandardOperation::NativeVecWithCapacity
                | StandardOperation::NativeVecFromElemZeroed
                | StandardOperation::NativeVecFromArray
                | StandardOperation::NativeVecCapacity
                | StandardOperation::NativeVecAsPtr
                | StandardOperation::NativeVecAsMutPtr
                | StandardOperation::NativeVecAsSlice
                | StandardOperation::NativeVecAsMutSlice
                | StandardOperation::NativeVecReserve
                | StandardOperation::NativeVecReserveExact
                | StandardOperation::NativeVecTryReserve
                | StandardOperation::NativeVecTryReserveExact
                | StandardOperation::NativeVecShrinkTo
                | StandardOperation::NativeVecTryShrinkTo
                | StandardOperation::NativeVecGrowOne
                | StandardOperation::NativeVecPush
                | StandardOperation::NativeVecPushMut
                | StandardOperation::NativeVecPop
                | StandardOperation::VecAsSlice
                | StandardOperation::VecResize => {
                    if let Some(vt) = call_vec_ty(self.func, self.types, op, *std_op, args) {
                        if is_soa_vec(self.types, vt, &self.state.candidates).is_some() {
                            return;
                        }
                    }
                }
                StandardOperation::BoxNew => {
                    // `Box::new(val)` for an outer struct `Outer` that merely contains `Vec<T>`
                    // fields lowers inline via `typed_heap.rs` (`[val]` / `t_box_new_blk(val, ..)`)
                    // without touching `T`'s SoA layout. Only `Box<T>` / `Box<[T]>` (or any
                    // fallback when `typed_heap_enabled` is off / unsized) conflicts with SoA.
                    let direct_target_bad = args.len() != 1
                        || !self.op_policy.typed_heap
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
                                    || is_soa_elem(self.types, pt, &self.state.candidates).is_some()
                                    || is_soa_slice(self.types, pt, &self.state.candidates)
                                        .is_some()
                            });
                    if direct_target_bad {
                        for &arg in args {
                            if let Some(d) = self.func.values.get(arg) {
                                collect_any_soa_mentions(
                                    self.types,
                                    d.ty,
                                    &self.state.candidates,
                                    to_disqualify,
                                );
                            }
                        }
                        if let Some(res) = op.result {
                            if let Some(d) = self.func.values.get(res) {
                                collect_any_soa_mentions(
                                    self.types,
                                    d.ty,
                                    &self.state.candidates,
                                    to_disqualify,
                                );
                            }
                        }
                    }
                    return;
                }
                StandardOperation::NativeVecFromRawParts
                | StandardOperation::NativeVecIntoBoxedSlice
                | StandardOperation::SliceSort
                | StandardOperation::SliceSortCmp
                | StandardOperation::TypedAlloc
                | StandardOperation::TypedRealloc
                | StandardOperation::TypedDealloc
                | StandardOperation::TypedDeallocRaw
                | StandardOperation::BoxDrop
                | StandardOperation::RcAllocSlice
                | StandardOperation::ArcAllocSlice => {
                    for &arg in args {
                        if let Some(d) = self.func.values.get(arg) {
                            collect_any_soa_mentions(
                                self.types,
                                d.ty,
                                &self.state.candidates,
                                to_disqualify,
                            );
                        }
                    }
                    if let Some(res) = op.result {
                        if let Some(d) = self.func.values.get(res) {
                            collect_any_soa_mentions(
                                self.types,
                                d.ty,
                                &self.state.candidates,
                                to_disqualify,
                            );
                        }
                    }
                    return;
                }
                _ => {
                    let mut touched = BTreeSet::new();
                    for &arg in args {
                        if let Some(d) = self.func.values.get(arg) {
                            collect_soa_container_or_ptr_mentions(
                                self.types,
                                d.ty,
                                &self.state.candidates,
                                &mut touched,
                            );
                        }
                    }
                    if let Some(res) = op.result {
                        if let Some(d) = self.func.values.get(res) {
                            collect_soa_container_or_ptr_mentions(
                                self.types,
                                d.ty,
                                &self.state.candidates,
                                &mut touched,
                            );
                        }
                    }
                    if !touched.is_empty() {
                        to_disqualify.extend(touched);
                        return;
                    }
                }
            }
        }

        let mut touched = BTreeSet::new();
        for &arg in args {
            if let Some(d) = self.func.values.get(arg) {
                collect_soa_container_or_ptr_mentions(
                    self.types,
                    d.ty,
                    &self.state.candidates,
                    &mut touched,
                );
            }
        }
        if let Some(res) = op.result {
            if let Some(d) = self.func.values.get(res) {
                collect_soa_container_or_ptr_mentions(
                    self.types,
                    d.ty,
                    &self.state.candidates,
                    &mut touched,
                );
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
                if self.repr_bodies.contains_key(name_str)
                    || !self.table.contains_key(name_str)
                    || !matches!(self.funcs.get(name_str), Some(Ok(_)))
                {
                    to_disqualify.extend(touched);
                }
            }
            RCallee::Nop => {}
            RCallee::Runtime { .. }
            | RCallee::Foreign { .. }
            | RCallee::Indirect { .. }
            | RCallee::Virtual { .. } => {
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
                collect_soa_container_or_ptr_mentions(
                    self.types,
                    d.ty,
                    &self.state.candidates,
                    &mut touched,
                );
            }
        }
        if let Some(res) = op.result {
            if let Some(d) = self.func.values.get(res) {
                collect_soa_container_or_ptr_mentions(
                    self.types,
                    d.ty,
                    &self.state.candidates,
                    &mut touched,
                );
            }
        }
        for &ty in inst_tys {
            collect_soa_container_or_ptr_mentions(
                self.types,
                ty,
                &self.state.candidates,
                &mut touched,
            );
            if let Some(t) = is_soa_elem(self.types, ty, &self.state.candidates) {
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
            "slice_get_unchecked"
            | "typed_swap_nonoverlapping"
            | "copy"
            | "copy_nonoverlapping"
            | "volatile_copy_memory"
            | "volatile_copy_nonoverlapping_memory"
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
                        if let Some(t) =
                            is_soa_slice_ptr(self.types, res_def.ty, &self.state.candidates)
                        {
                            let data_ok = args
                                .first()
                                .and_then(|a| self.func.values.get(*a))
                                .and_then(|d| {
                                    is_soa_elem_ptr(self.types, d.ty, &self.state.candidates)
                                })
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
                                is_soa_elem_ptr(self.types, f, &self.state.candidates),
                                is_soa_elem_ptr(self.types, t, &self.state.candidates),
                            ),
                            (Some(a), Some(b)) if a == b
                        );
                        let same_slice_ptr = matches!(
                            (
                                is_soa_slice_ptr(self.types, f, &self.state.candidates),
                                is_soa_slice_ptr(self.types, t, &self.state.candidates),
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

#[derive(Clone, Copy)]
pub(super) struct ConstTreeAuditCx<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) types: &'a TypeTable,
    pub(super) interns: &'a Interns,
    pub(super) candidates: &'a BTreeMap<TypeId, CandidateShape>,
    pub(super) op_policy: InterceptedOpPolicy,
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
    } = cx;
    if depth > 64 {
        collect_soa_container_or_ptr_mentions(types, ty, candidates, to_disqualify);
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
                _ => false,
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
            } if fields.is_empty() => {}
            TypeKind::Tuple(elems) => {
                for (&elem, sub) in elems.iter().zip(fields) {
                    audit_const_tree_with(cx, sub, elem, depth + 1, to_disqualify);
                }
            }
            TypeKind::Array { element, .. } => {
                for sub in fields {
                    audit_const_tree_with(cx, sub, *element, depth + 1, to_disqualify);
                }
            }
            TypeKind::Closure { upvars, .. } => {
                for (&upvar, sub) in upvars.iter().zip(fields) {
                    audit_const_tree_with(cx, sub, upvar, depth + 1, to_disqualify);
                }
            }
            _ => {
                collect_soa_container_or_ptr_mentions(types, ty, candidates, to_disqualify);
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
            if let Some(vdesc) = types.variants(peeled).get(*variant as usize) {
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
            collect_soa_container_or_ptr_mentions(types, ty, candidates, to_disqualify);
        }
        ConstTree::StaticField { .. } | ConstTree::StaticSlice { .. } | ConstTree::Dyn { .. } => {
            collect_soa_container_or_ptr_mentions(types, ty, candidates, to_disqualify);
        }
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => {}
    }
}
