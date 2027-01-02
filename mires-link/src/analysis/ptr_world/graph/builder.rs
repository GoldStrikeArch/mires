//! Stateful per-function SSA walker ([`LocalUfBuilder`]) populating [`LocalUf`] with pointer
//! equivalence edges, local evidence flags, and stored-pointer dependencies.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use mires_object::index_vec::Idx;
use mires_object::jir::interns::{Interns, SigId, StrId};
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, GlobalReference, ItemId,
};
use mires_object::jir::types::{
    AdtKind, FieldIdx, SigDescriptor, TypeId, TypeKind, TypeTable, VariantIdx,
};

use crate::analysis::byte_views::reachable_blocks;
use crate::analysis::std_index::{visit_const_tree_refs, ConstTreeRef};
use crate::lower::js::value;

use super::super::{ComponentByteView, ComponentFlags, IndirectSlot, PtrNode};
use super::types::{
    collect_contained_ptr_field_nodes, collect_struct_defs_in_ty, const_slot_static_hash,
    const_tree_is_pure_scalar, deref_view_is_numeric_raw_u8_safe, field_node_for_type,
    is_byte_scalar_ty, is_direct_ptr_or_ref, is_u16_ptr_ty, is_w2_direct_scalar_ref,
    is_w2_metadata_or_addr_only_byte_slice_ref, is_wide_scalar_ty, sig_structural_hash,
    sig_types_structural_hash, single_ptr_field_enum, single_ptr_field_tuple, static_name_hash,
    static_path_w2_byte_offset, ty_is_linear_storable_pointee, ty_is_numeric_raw_u8_pointee,
    ty_is_packed_w2_pod, ty_is_thin_raw_ptr, ty_is_w2_byte_slice_raw_ptr, ty_is_w2_pod_aggregate,
    ty_may_carry_ptr, type_structural_hash, w2_deref_field_view_safe,
};
use super::uf::{LocalNodeId, LocalUf, PointeeTarget};
use super::{classify_raw_alloc_call, PtrItemLookup, PtrSkipContext, RawAllocOpKind};

/// Output of [`LocalUfBuilder::build`]: populated local union-find and directed stored-pointer
/// dependencies `(outer_ptr, inner_ptr)`.
pub(super) struct LocalUfOutput {
    pub(super) uf: LocalUf,
    pub(super) stored_ptr_deps: Vec<(LocalNodeId, LocalNodeId)>,
    pub(super) w2_const_slot_statics: BTreeSet<PtrNode>,
}

/// Single-pass exhaustive SSA pointer-equivalence extractor for one function.
pub(super) struct LocalUfBuilder<'a, I> {
    item_id: ItemId,
    func: &'a Func,
    interns: &'a Interns,
    items: &'a I,
    skip: &'a PtrSkipContext<'a>,
    memo: &'a mut BTreeMap<TypeId, bool>,
    param_nodes_aligned: bool,
    uf: LocalUf,
    stored_ptr_deps: Vec<(LocalNodeId, LocalNodeId)>,
    w2_const_slot_statics: BTreeSet<PtrNode>,
    pointee_targets: BTreeMap<ValueId, PointeeTarget>,
}

impl<'a, I: PtrItemLookup> LocalUfBuilder<'a, I> {
    pub(super) fn build(
        item_id: ItemId,
        func: &'a Func,
        interns: &'a Interns,
        items: &'a I,
        skip: &'a PtrSkipContext<'a>,
        memo: &'a mut BTreeMap<TypeId, bool>,
        param_nodes_aligned: bool,
    ) -> LocalUfOutput {
        let mut builder = Self {
            item_id,
            func,
            interns,
            items,
            skip,
            memo,
            param_nodes_aligned,
            uf: LocalUf::new(func.values.len(), func.cells.len()),
            stored_ptr_deps: Vec::new(),
            w2_const_slot_statics: BTreeSet::new(),
            pointee_targets: BTreeMap::new(),
        };
        builder.run();
        LocalUfOutput {
            uf: builder.uf,
            stored_ptr_deps: builder.stored_ptr_deps,
            w2_const_slot_statics: builder.w2_const_slot_statics,
        }
    }

    #[inline]
    fn table(&self) -> &'a TypeTable {
        &self.interns.types
    }

    fn value_carries_ptr(&mut self, v: ValueId) -> bool {
        let table = self.table();
        self.func
            .ty(v)
            .is_some_and(|t| ty_may_carry_ptr(table, t, self.memo))
    }

    fn record_structs_in_ty(&mut self, node: LocalNodeId, ty: TypeId) {
        let mut sdefs = BTreeSet::new();
        collect_struct_defs_in_ty(self.table(), ty, &mut sdefs);
        for d in sdefs {
            self.uf.add_struct(node, d);
        }
    }

    fn run(&mut self) {
        let reached = reachable_blocks(self.func, self.table());
        self.seed_params();
        self.propagate_pointee_targets(&reached);

        let func = self.func;
        for (bid, block) in func.blocks.iter_enumerated() {
            if !reached.contains(&bid) {
                continue;
            }
            for (op_idx, op) in block.all_ops().enumerate() {
                self.visit_op(bid, op_idx as u32, op);
            }
            self.visit_term(&block.term);
        }
    }

    /// 1. Parameters: connect each parameter to `FnParam` (when pre-abi_flat / aligned) and record
    ///    `ParamPointee` when the param points to a pointer-carrying type.
    fn seed_params(&mut self) {
        let table = self.table();
        let func = self.func;
        for (pi, &param) in func.params().iter().enumerate() {
            let Some(ty) = func.ty(param) else { continue };
            if !ty_may_carry_ptr(table, ty, self.memo) {
                continue;
            }
            if is_u16_ptr_ty(table, ty) {
                self.uf.add_flag(self.uf.val(param), |f| {
                    f.set(ComponentFlags::TOUCHES_U16_PTR)
                });
            }
            if !self.param_nodes_aligned {
                continue;
            }
            if let Ok(idx) = u16::try_from(pi) {
                self.uf.link_node(
                    self.uf.val(param),
                    PtrNode::FnParam {
                        item: self.item_id,
                        param_idx: idx,
                    },
                );
                if let Some(pt) = value::pointee_of(table, ty) {
                    if ty_may_carry_ptr(table, pt, self.memo) {
                        self.pointee_targets.insert(
                            param,
                            PointeeTarget::Node(PtrNode::ParamPointee {
                                item: self.item_id,
                                param_idx: idx,
                            }),
                        );
                    }
                    self.record_structs_in_ty(self.uf.val(param), pt);
                }
            }
        }
    }

    /// Tracks `pointee_targets` across `Call` (`RetPointee`), `BorrowView`/`RawView`, and
    /// `Copy`/`Move`/`Cast` to fixpoint (peeling single-pointer-field tuple field borrows).
    fn propagate_pointee_targets(&mut self, reached: &BTreeSet<RBlockId>) {
        let table = self.table();
        let func = self.func;
        for (bid, block) in func.blocks.iter_enumerated() {
            if !reached.contains(&bid) {
                continue;
            }
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                let OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } = &op.kind
                else {
                    continue;
                };
                let RCallee::Direct {
                    item: callee_id, ..
                } = callee
                else {
                    continue;
                };
                if !self
                    .skip
                    .call_is_intercepted(op, func, self.interns, self.items)
                    && classify_raw_alloc_call(callee, self.interns, args.len()).is_none()
                    && !matches!(semantic, CallSemantic::Host(_))
                {
                    if let Some(pt) = func.ty(res).and_then(|t| value::pointee_of(table, t)) {
                        if ty_may_carry_ptr(table, pt, self.memo) {
                            self.pointee_targets
                                .entry(res)
                                .or_insert(PointeeTarget::Node(PtrNode::RetPointee {
                                    item: *callee_id,
                                }));
                        }
                    }
                }
            }
        }

        let mut pt_changed = true;
        while pt_changed {
            pt_changed = false;
            for (bid, block) in func.blocks.iter_enumerated() {
                if !reached.contains(&bid) {
                    continue;
                }
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    if self.pointee_targets.contains_key(&res) {
                        continue;
                    }
                    let found = match &op.kind {
                        OpKind::BorrowView { root, path, .. }
                        | OpKind::RawView { root, path, .. } => resolve_borrow_pointee_target(
                            func,
                            table,
                            *root,
                            path,
                            &self.pointee_targets,
                            self.memo,
                        ),
                        OpKind::Copy(src) | OpKind::Move(src) => {
                            self.pointee_targets.get(src).copied()
                        }
                        OpKind::Cast { kind, v, from, to } => match kind {
                            CastKind::PtrToPtr
                            | CastKind::PointerCoercion
                            | CastKind::Subtype
                            | CastKind::DynUpcast { .. } => {
                                if is_direct_ptr_or_ref(table, *from)
                                    && is_direct_ptr_or_ref(table, *to)
                                {
                                    self.pointee_targets.get(v).copied()
                                } else {
                                    None
                                }
                            }
                            CastKind::PointerExposeProvenance
                            | CastKind::PointerWithExposedProvenance
                            | CastKind::IntToInt
                            | CastKind::FloatToInt
                            | CastKind::FloatToFloat
                            | CastKind::IntToFloat
                            | CastKind::FnPtrToPtr
                            | CastKind::Transmute => None,
                        },
                        OpKind::Const(_)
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
                        | OpKind::Deref(_)
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => None,
                    };
                    if let Some(pt) = found {
                        self.pointee_targets.insert(res, pt);
                        pt_changed = true;
                    }
                }
            }
        }
    }

    fn visit_op(&mut self, bid: RBlockId, op_idx: u32, op: &Op) {
        if let Some(res) = op.result {
            if let Some(rty) = self.func.ty(res) {
                if is_u16_ptr_ty(self.table(), rty) {
                    self.uf
                        .add_flag(self.uf.val(res), |f| f.set(ComponentFlags::TOUCHES_U16_PTR));
                }
                if let Some(pt) = value::pointee_of(self.table(), rty) {
                    self.record_structs_in_ty(self.uf.val(res), pt);
                }
            }
        }

        match &op.kind {
            OpKind::Const(tree) => self.visit_const(tree, op.result),
            OpKind::Copy(src) | OpKind::Move(src) => {
                if let Some(res) = op.result {
                    if self.value_carries_ptr(*src) {
                        self.uf.union(self.uf.val(*src), self.uf.val(res));
                    }
                    if let Some(&pt) = self.pointee_targets.get(src) {
                        self.pointee_targets.insert(res, pt);
                    }
                }
            }
            OpKind::Aggregate {
                ty,
                variant,
                fields,
                ..
            } => self.visit_aggregate(*ty, *variant, fields, op.result),
            OpKind::Repeat { v, .. } => {
                if let Some(res) = op.result {
                    if self.value_carries_ptr(*v) {
                        if let Some(rty) = self.func.ty(res) {
                            if let Some(fnode) = field_node_for_type(self.table(), rty, None, 0) {
                                self.uf.link_node(self.uf.val(*v), fnode);
                            }
                        }
                    }
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                if let Some(res) = op.result {
                    self.visit_field_access(*base, *variant, *field, res);
                }
            }
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => self.visit_field_access(*base, *variant, *field, *v),
            OpKind::CellLoad(cell) => {
                if let Some(res) = op.result {
                    if self.value_carries_ptr(res) {
                        self.uf.union(self.uf.cell(*cell), self.uf.val(res));
                    }
                }
            }
            OpKind::CellStore { cell, v } => {
                if self.value_carries_ptr(*v) {
                    self.uf.union(self.uf.cell(*cell), self.uf.val(*v));
                }
            }
            OpKind::BorrowView { root, path, .. } => self.visit_view(true, *root, path, op.result),
            OpKind::RawView { root, path, .. } => self.visit_view(false, *root, path, op.result),
            OpKind::SliceView { ptr, .. } => self.visit_slice_view(*ptr, op.result),
            OpKind::Deref(ptr) => {
                if let Some(res) = op.result {
                    self.visit_deref_or_store(*ptr, res);
                }
            }
            OpKind::StoreThrough { ptr, v } => self.visit_deref_or_store(*ptr, *v),
            OpKind::Binary { op: bop, l, r, .. } => self.visit_binary(*bop, *l, *r, op.result),
            OpKind::Cast { kind, v, from, to } => self.visit_cast(kind, *v, *from, *to, op.result),
            OpKind::Call { .. } => self.visit_call(bid, op_idx, op),
            OpKind::Intrinsic {
                name,
                args,
                fallback,
                ..
            } => self.visit_intrinsic(*name, args, fallback.map(|fb| fb.item), op.result),
            OpKind::Host { args, .. } => self.taint_call_opaque(args, op.result),
            OpKind::Drop { root, glue, .. } => self.visit_drop(*root, glue),
            OpKind::NativeMap(_) => {
                // NativeMap is a World-1 JS Map/Set or Tier-1 TypedArray table.
                if let Some(res) = op.result {
                    if self.value_carries_ptr(res) {
                        self.uf
                            .add_flag(self.uf.val(res), |f| f.set(ComponentFlags::HAS_W1_SOURCE));
                    }
                }
            }
            OpKind::NativeRc(rc) => {
                // NativeRc is a World-1 JS managed handle; fail closed on all pointer operands and
                // results so no World-2 linear-memory pointer can flow across it.
                let mut uses = Vec::new();
                rc.for_each_use(|u| uses.push(u));
                self.taint_call_opaque(&uses, op.result);
            }
            OpKind::NativeVec(nv) => {
                // NativeVec is a World-1 JS managed container; fail closed on all pointer operands
                // and results so no World-2 linear-memory pointer can flow across it.
                let mut buf = [ValueId(0); 3];
                let uses = nv.action.args_buf(&mut buf);
                self.taint_call_opaque(uses, op.result);
            }
            OpKind::SoaVec(soa) => {
                // SoaVec is a World-1 JS managed column container; fail closed on all pointer
                // operands and results so no World-2 linear-memory pointer can flow across it.
                let mut buf = [ValueId(0); 3];
                let uses = soa.action.args_buf(&mut buf);
                self.taint_call_opaque(uses, op.result);
            }
            OpKind::SpillRead(_) => {
                if let Some(res) = op.result {
                    if self.value_carries_ptr(res) {
                        self.uf.link_node(self.uf.val(res), PtrNode::OpaqueExternal);
                    }
                }
            }
            OpKind::SpillWrite { v, .. } => {
                if self.value_carries_ptr(*v) {
                    self.uf.link_node(self.uf.val(*v), PtrNode::OpaqueExternal);
                }
            }
            OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::Unary { .. }
            | OpKind::VtableEq { .. }
            | OpKind::Assert { .. } => {}
        }
    }

    fn wire_const_fn_ptrs(&mut self, tree: &ConstTree, root_ty: Option<TypeId>) {
        let table = self.table();
        let interns = self.interns;
        let items = self.items;
        let mut stack: Vec<(&ConstTree, Option<TypeId>, u8)> = vec![(tree, root_ty, 0)];
        while let Some((cur_tree, cur_ty_opt, depth)) = stack.pop() {
            if depth > 24 {
                let uf = &mut self.uf;
                let _ = visit_const_tree_refs(cur_tree, &mut |cref| {
                    if let ConstTreeRef::Global(GlobalReference::Function(fref)) = cref {
                        let own_sig = interns
                            .str(fref.link_name)
                            .and_then(|n| items.fn_sig_by_name(n, table))
                            .or_else(|| items.fn_sig_by_id(fref.item, table));
                        if let Some((ft, fa, fr)) = own_sig {
                            connect_fn_sig_to_indirect_sig(fref.item, ft, fa, fr, uf);
                            taint_fn_item_opaque(fref.item, ft, fa, fr, uf);
                        }
                    }
                    ControlFlow::<()>::Continue(())
                });
                continue;
            }
            match cur_tree {
                ConstTree::Global {
                    target: GlobalReference::Function(fref),
                    ..
                } => {
                    let own_sig = interns
                        .str(fref.link_name)
                        .and_then(|n| items.fn_sig_by_name(n, table))
                        .or_else(|| items.fn_sig_by_id(fref.item, table));
                    if let Some((ft, fa, fr)) = own_sig {
                        connect_fn_sig_to_indirect_sig(fref.item, ft, fa, fr, &mut self.uf);
                    }
                    if let Some(cur_ty) = cur_ty_opt {
                        let peeled = table.peeled(cur_ty);
                        if let Some(desc) = table.get(peeled) {
                            match &desc.kind {
                                TypeKind::FnPtr { sig } | TypeKind::FnDef { sig, .. } => {
                                    if let Some(call_sig) = interns.sig(*sig) {
                                        connect_fn_item_to_call_sig(
                                            fref.item,
                                            own_sig,
                                            table,
                                            call_sig,
                                            &mut self.uf,
                                            self.memo,
                                        );
                                    }
                                }
                                TypeKind::Bool
                                | TypeKind::Char
                                | TypeKind::Integer { .. }
                                | TypeKind::Float(_)
                                | TypeKind::Str
                                | TypeKind::Never
                                | TypeKind::Tuple(_)
                                | TypeKind::Array { .. }
                                | TypeKind::Slice(_)
                                | TypeKind::Reference { .. }
                                | TypeKind::RawPointer { .. }
                                | TypeKind::Adt { .. }
                                | TypeKind::Pattern(_)
                                | TypeKind::Opaque
                                | TypeKind::Dynamic { .. }
                                | TypeKind::Closure { .. }
                                | TypeKind::CoroutineClosure { .. }
                                | TypeKind::Coroutine(_)
                                | TypeKind::Foreign(_) => {
                                    if let Some((ft, fa, fr)) = own_sig {
                                        taint_fn_item_opaque(fref.item, ft, fa, fr, &mut self.uf);
                                    }
                                }
                            }
                        }
                    }
                }
                ConstTree::Aggregate(fields) => {
                    if let Some(cur_ty) = cur_ty_opt {
                        if let Some(desc) = table.get(cur_ty) {
                            if let Some(inner) = desc.js.transparent {
                                if let TypeKind::Adt {
                                    kind:
                                        AdtKind::Struct {
                                            fields: sfields, ..
                                        },
                                    ..
                                } = &desc.kind
                                {
                                    if fields.len() == sfields.len() {
                                        if let Some(sub) = fields.get(inner.field.as_usize()) {
                                            stack.push((sub, Some(inner.ty), depth + 1));
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                        let peeled = table.peeled(cur_ty);
                        if let Some(desc) = table.get(peeled) {
                            match &desc.kind {
                                TypeKind::Adt {
                                    kind:
                                        AdtKind::Struct {
                                            fields: sfields, ..
                                        },
                                    ..
                                } if fields.len() == sfields.len() => {
                                    for (ftree, sf) in fields.iter().zip(sfields) {
                                        stack.push((ftree, Some(sf.ty), depth + 1));
                                    }
                                    continue;
                                }
                                TypeKind::Tuple(elems) if fields.len() == elems.len() => {
                                    for (ftree, &fty) in fields.iter().zip(elems) {
                                        stack.push((ftree, Some(fty), depth + 1));
                                    }
                                    continue;
                                }
                                TypeKind::Array { element, .. } => {
                                    for ftree in fields {
                                        stack.push((ftree, Some(*element), depth + 1));
                                    }
                                    continue;
                                }
                                TypeKind::Closure { upvars, .. }
                                | TypeKind::CoroutineClosure { upvars, .. }
                                    if fields.len() == upvars.len() =>
                                {
                                    for (ftree, &uty) in fields.iter().zip(upvars) {
                                        stack.push((ftree, Some(uty), depth + 1));
                                    }
                                    continue;
                                }
                                TypeKind::Adt { .. }
                                | TypeKind::Tuple(_)
                                | TypeKind::Closure { .. }
                                | TypeKind::CoroutineClosure { .. }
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
                                | TypeKind::Foreign(_) => {}
                            }
                        }
                    }
                    for ftree in fields {
                        stack.push((ftree, None, depth + 1));
                    }
                }
                ConstTree::Variant { variant, fields } => {
                    if let Some(cur_ty) = cur_ty_opt {
                        let peeled = table.peeled(cur_ty);
                        if let Some(TypeKind::Adt {
                            kind: AdtKind::Enum { variants, .. },
                            ..
                        }) = table.get(peeled).map(|d| &d.kind)
                        {
                            if let Some(vdesc) = variants.get(*variant) {
                                if fields.len() == vdesc.fields.len() {
                                    for (ftree, sf) in fields.iter().zip(&vdesc.fields) {
                                        stack.push((ftree, Some(sf.ty), depth + 1));
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                    for ftree in fields {
                        stack.push((ftree, None, depth + 1));
                    }
                }
                ConstTree::Reference(inner) => {
                    let pt = cur_ty_opt.and_then(|ty| value::pointee_of(table, ty));
                    stack.push((inner, pt, depth + 1));
                }
                ConstTree::Slice(elems) => {
                    let el_ty = cur_ty_opt
                        .and_then(|ty| value::pointee_of(table, ty))
                        .and_then(|pt| {
                            if let Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) =
                                table.get(table.peeled(pt)).map(|d| &d.kind)
                            {
                                Some(*e)
                            } else {
                                None
                            }
                        });
                    for e in elems {
                        stack.push((e, el_ty, depth + 1));
                    }
                }
                ConstTree::ConstSlot { elements, .. } => {
                    let pt = cur_ty_opt.and_then(|ty| value::pointee_of(table, ty));
                    for e in elements {
                        stack.push((e, pt, depth + 1));
                    }
                }
                ConstTree::Dyn { data, concrete, .. } => {
                    stack.push((data, Some(*concrete), depth + 1));
                }
                ConstTree::Unit
                | ConstTree::Scalar { .. }
                | ConstTree::Str(_)
                | ConstTree::Address(_)
                | ConstTree::SliceAddress { .. }
                | ConstTree::StaticField { .. }
                | ConstTree::StaticSlice { .. }
                | ConstTree::Global {
                    target: GlobalReference::Static(_) | GlobalReference::Type(_),
                    ..
                } => {}
            }
        }
    }

    fn visit_const_slot(
        &mut self,
        cur_ty: TypeId,
        target: LocalNodeId,
        index: u32,
        elements: &[ConstTree],
    ) {
        let table = self.table();
        let slot_hash = if ty_is_thin_raw_ptr(table, cur_ty) {
            value::pointee_of(table, cur_ty).and_then(|pt| {
                let (h, _, _) = const_slot_static_hash(table, pt, elements)?;
                (usize::try_from(index).ok()? <= elements.len()).then_some(h)
            })
        } else {
            None
        };
        if let Some(slot_hash) = slot_hash {
            let snode = PtrNode::Static {
                name_hash: slot_hash,
            };
            self.uf.link_node(target, snode);
            self.w2_const_slot_statics.insert(snode);
        } else {
            self.uf
                .add_flag(target, |f| f.set(ComponentFlags::HAS_W1_SOURCE));
        }
    }

    fn visit_const(&mut self, tree: &ConstTree, result: Option<ValueId>) {
        let Some(res) = result else { return };
        let r = self.uf.val(res);
        let table = self.table();
        let interns = self.interns;

        // First wire any function-pointer `IndirectSig` edges anywhere in `tree`, preserving
        // transmuted `FnPtr` target signatures (e.g. `core::fmt::rt::Argument::new_display`).
        self.wire_const_fn_ptrs(tree, self.func.ty(res));

        if !self.value_carries_ptr(res) {
            return;
        }
        let Some(root_ty) = self.func.ty(res) else {
            self.uf
                .add_flag(r, |f| f.set(ComponentFlags::HAS_W1_SOURCE));
            return;
        };

        // Iteratively walk pointer-carrying leaves of `(tree, root_ty)`:
        // - Pure numeric scalar / unit / dangling constants (`< 0x8000_0000`): no W1 source.
        // - Immutable scalar `ConstTree::ConstSlot`: link to a content-addressed `PtrNode::Static`
        //   marked `W2_ELIGIBLE_STATIC` so pure World-2 components emit `__rt.w2_static` while any
        //   World-1 reader sharing the slot downgrades the whole component cleanly.
        // - `GlobalReference::Static` (offset 0) and locally-verifiable `StaticField` (single
        //   scalar `StaticStep::Index`): link to `PtrNode::Static`; `solve.rs` enforces that the
        //   static carries `W2_ELIGIBLE_STATIC` from `extract_static_into`.
        // - Nested `Aggregate` / `Variant` fields route to their per-field `AdtField` / `AnonField`
        //   (or straight to the parent node for single-ptr tuples / single-ptr enums).
        // - Every other pointer-carrying constant sets `HAS_W1_SOURCE` (fail closed).
        let mut stack: Vec<(&ConstTree, TypeId, LocalNodeId, u8)> = vec![(tree, root_ty, r, 0)];
        while let Some((cur_tree, cur_ty, target, depth)) = stack.pop() {
            if !ty_may_carry_ptr(table, cur_ty, self.memo) {
                continue;
            }
            if depth > 24 {
                self.uf
                    .add_flag(target, |f| f.set(ComponentFlags::HAS_W1_SOURCE));
                continue;
            }
            if const_tree_is_pure_scalar(cur_tree) {
                continue;
            }
            let peeled = table.peeled(cur_ty);
            match cur_tree {
                ConstTree::Unit | ConstTree::Scalar { .. } | ConstTree::Address(_) => {
                    self.uf
                        .add_flag(target, |f| f.set(ComponentFlags::HAS_W1_SOURCE));
                }
                ConstTree::ConstSlot { index, elements } => {
                    self.visit_const_slot(cur_ty, target, *index, elements);
                }
                ConstTree::Global {
                    target: GlobalReference::Static(sref),
                    offset,
                } => {
                    if let Some(sname) = interns.str(sref.link_name) {
                        let snode = PtrNode::Static {
                            name_hash: static_name_hash(sname),
                        };
                        self.uf.link_node(target, snode);
                        if *offset != 0 || !ty_is_thin_raw_ptr(table, cur_ty) {
                            self.uf
                                .add_flag(target, |f| f.set(ComponentFlags::HAS_W1_SOURCE));
                        }
                    } else {
                        self.uf
                            .add_flag(target, |f| f.set(ComponentFlags::HAS_W1_SOURCE));
                    }
                }
                ConstTree::StaticField { target: sref, path } => {
                    if let Some(sname) = interns.str(sref.link_name) {
                        let snode = PtrNode::Static {
                            name_hash: static_name_hash(sname),
                        };
                        self.uf.link_node(target, snode);
                        if static_path_w2_byte_offset(table, cur_ty, path).is_none() {
                            self.uf
                                .add_flag(target, |f| f.set(ComponentFlags::HAS_W1_SOURCE));
                        }
                    } else {
                        self.uf
                            .add_flag(target, |f| f.set(ComponentFlags::HAS_W1_SOURCE));
                    }
                }
                ConstTree::StaticSlice { target: sref, .. } => {
                    if let Some(sname) = interns.str(sref.link_name) {
                        self.uf.link_node(
                            target,
                            PtrNode::Static {
                                name_hash: static_name_hash(sname),
                            },
                        );
                    }
                    self.uf
                        .add_flag(target, |f| f.set(ComponentFlags::HAS_W1_SOURCE));
                }
                ConstTree::Aggregate(fields) => {
                    // Transparent single-field struct wrapping an aggregate constant.
                    if let Some(desc) = table.get(cur_ty) {
                        if let Some(inner) = desc.js.transparent {
                            if let TypeKind::Adt {
                                kind:
                                    AdtKind::Struct {
                                        fields: sfields, ..
                                    },
                                ..
                            } = &desc.kind
                            {
                                if fields.len() == sfields.len() {
                                    if let Some(sub) = fields.get(inner.field.as_usize()) {
                                        stack.push((sub, inner.ty, target, depth + 1));
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    if let Some(pf) = single_ptr_field_tuple(table, peeled, self.memo) {
                        if let Some(TypeKind::Tuple(elems)) = table.get(peeled).map(|d| &d.kind) {
                            if let (Some(ftree), Some(&fty)) =
                                (fields.get(pf as usize), elems.get(pf as usize))
                            {
                                stack.push((ftree, fty, target, depth + 1));
                                continue;
                            }
                        }
                    }
                    match table.get(peeled).map(|d| &d.kind) {
                        Some(TypeKind::Adt {
                            kind:
                                AdtKind::Struct {
                                    fields: sfields, ..
                                },
                            ..
                        }) if fields.len() == sfields.len() => {
                            for (fi, (ftree, sf)) in fields.iter().zip(sfields).enumerate() {
                                if !ty_may_carry_ptr(table, sf.ty, self.memo) {
                                    continue;
                                }
                                if let Some(fnode) =
                                    field_node_for_type(table, peeled, None, fi as u32)
                                {
                                    let ft = self.uf.canonical(fnode);
                                    stack.push((ftree, sf.ty, ft, depth + 1));
                                } else {
                                    stack.push((ftree, sf.ty, target, depth + 1));
                                }
                            }
                        }
                        Some(TypeKind::Tuple(elems)) if fields.len() == elems.len() => {
                            for (fi, (ftree, &fty)) in fields.iter().zip(elems).enumerate() {
                                if !ty_may_carry_ptr(table, fty, self.memo) {
                                    continue;
                                }
                                if let Some(fnode) =
                                    field_node_for_type(table, peeled, None, fi as u32)
                                {
                                    let ft = self.uf.canonical(fnode);
                                    stack.push((ftree, fty, ft, depth + 1));
                                } else {
                                    stack.push((ftree, fty, target, depth + 1));
                                }
                            }
                        }
                        Some(TypeKind::Array { element, .. }) => {
                            if ty_may_carry_ptr(table, *element, self.memo) {
                                let ft = field_node_for_type(table, peeled, None, 0)
                                    .map_or(target, |n| self.uf.canonical(n));
                                for ftree in fields {
                                    stack.push((ftree, *element, ft, depth + 1));
                                }
                            }
                        }
                        _ => {
                            self.uf
                                .add_flag(target, |f| f.set(ComponentFlags::HAS_W1_SOURCE));
                        }
                    }
                }
                ConstTree::Variant { variant, fields } => {
                    let var_idx = variant.as_u32();
                    if let Some(TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    }) = table.get(peeled).map(|d| &d.kind)
                    {
                        if let Some(vdesc) = variants.get(VariantIdx(var_idx)) {
                            if fields.len() == vdesc.fields.len() {
                                if let Some((pv, pf)) =
                                    single_ptr_field_enum(table, peeled, self.memo)
                                {
                                    if pv == var_idx {
                                        if let (Some(ftree), Some(sf)) = (
                                            fields.get(pf as usize),
                                            vdesc.fields.get(FieldIdx(pf)),
                                        ) {
                                            stack.push((ftree, sf.ty, target, depth + 1));
                                        }
                                    }
                                    continue;
                                }
                                for (fi, (ftree, sf)) in
                                    fields.iter().zip(&vdesc.fields).enumerate()
                                {
                                    if !ty_may_carry_ptr(table, sf.ty, self.memo) {
                                        continue;
                                    }
                                    if let Some(fnode) =
                                        field_node_for_type(table, peeled, Some(var_idx), fi as u32)
                                    {
                                        let ft = self.uf.canonical(fnode);
                                        stack.push((ftree, sf.ty, ft, depth + 1));
                                    } else {
                                        stack.push((ftree, sf.ty, target, depth + 1));
                                    }
                                }
                                continue;
                            }
                        }
                    }
                    self.uf
                        .add_flag(target, |f| f.set(ComponentFlags::HAS_W1_SOURCE));
                }
                ConstTree::Str(_)
                | ConstTree::Reference(_)
                | ConstTree::Slice(_)
                | ConstTree::SliceAddress { .. }
                | ConstTree::Dyn { .. }
                | ConstTree::Global {
                    target: GlobalReference::Function(_) | GlobalReference::Type(_),
                    ..
                } => {
                    // Preserve any nested static reference edges even on World-1 fallback.
                    let uf = &mut self.uf;
                    let _ = visit_const_tree_refs(cur_tree, &mut |cref| {
                        if let ConstTreeRef::Global(GlobalReference::Static(sref))
                        | ConstTreeRef::StaticAccess(sref) = cref
                        {
                            if let Some(sname) = interns.str(sref.link_name) {
                                uf.link_node(
                                    target,
                                    PtrNode::Static {
                                        name_hash: static_name_hash(sname),
                                    },
                                );
                            }
                        }
                        ControlFlow::<()>::Continue(())
                    });
                    self.uf
                        .add_flag(target, |f| f.set(ComponentFlags::HAS_W1_SOURCE));
                }
            }
        }
    }

    fn visit_aggregate(
        &mut self,
        ty: TypeId,
        variant: u32,
        fields: &[ValueId],
        result: Option<ValueId>,
    ) {
        let table = self.table();
        let peeled = table.peeled(ty);
        let is_ptr_or_ref_agg = matches!(
            table.get(peeled).map(|d| &d.kind),
            Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. })
        );
        if is_ptr_or_ref_agg {
            if let Some(res) = result {
                let mut linked = false;
                for &fv in fields {
                    if self.value_carries_ptr(fv) {
                        self.uf.union(self.uf.val(fv), self.uf.val(res));
                        linked = true;
                    }
                }
                if !linked {
                    if let Some(&first) = fields.first() {
                        self.uf.union(self.uf.val(first), self.uf.val(res));
                    }
                }
                if matches!(
                    table.get(peeled).map(|d| &d.kind),
                    Some(TypeKind::RawPointer { .. })
                ) {
                    if let Some(rty) = self.func.ty(res) {
                        if !ty_is_thin_raw_ptr(table, rty)
                            && !ty_is_w2_byte_slice_raw_ptr(table, rty)
                        {
                            self.uf.add_flag(self.uf.val(res), |f| {
                                f.set(ComponentFlags::HAS_UNSUPPORTED_W2_OP);
                            });
                        }
                        if let Some(pt) = value::pointee_of(table, rty) {
                            if !ty_is_numeric_raw_u8_pointee(table, pt) {
                                self.uf.add_flag(self.uf.val(res), |f| {
                                    f.set(ComponentFlags::HAS_NON_NUMERIC_RAW_U8_POINTEE);
                                });
                            }
                        }
                    }
                }
            }
            return;
        }

        if let Some(ptr_field) = single_ptr_field_tuple(table, peeled, self.memo) {
            if let (Some(&fv), Some(res)) = (fields.get(ptr_field as usize), result) {
                self.uf.union(self.uf.val(fv), self.uf.val(res));
            }
            return;
        }

        if let Some((ptr_var, ptr_field)) = single_ptr_field_enum(table, peeled, self.memo) {
            if variant == ptr_var {
                if let (Some(&fv), Some(res)) = (fields.get(ptr_field as usize), result) {
                    self.uf.union(self.uf.val(fv), self.uf.val(res));
                }
            }
            return;
        }

        let var_opt = match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            }) => Some(variant),
            _ => None,
        };
        let is_union = matches!(
            table.get(peeled).map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            })
        );
        for (fi, &fv) in fields.iter().enumerate() {
            if !self.value_carries_ptr(fv) {
                continue;
            }
            if let Some(fnode) = field_node_for_type(table, peeled, var_opt, fi as u32) {
                self.uf.link_node(self.uf.val(fv), fnode);
            }
            if is_union {
                if let Some(res) = result {
                    self.uf.union(self.uf.val(fv), self.uf.val(res));
                    self.uf.add_flag(self.uf.val(fv), |f| {
                        f.set(
                            ComponentFlags::HAS_UNSUPPORTED_W2_OP
                                | ComponentFlags::HAS_NON_NUMERIC_RAW_U8_POINTEE
                                | ComponentFlags::TOUCHES_RAW_BYTES,
                        );
                        f.join_byte_view(ComponentByteView::RawByteDerefs);
                    });
                }
            }
        }
    }

    fn visit_field_access(
        &mut self,
        base: ValueId,
        variant: Option<u32>,
        field: u32,
        val: ValueId,
    ) {
        if !self.value_carries_ptr(val) {
            return;
        }
        let Some(bty) = self.func.ty(base) else {
            return;
        };
        let table = self.table();
        let peeled_bty = table.peeled(bty);
        if matches!(
            table.get(peeled_bty).map(|d| &d.kind),
            Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. })
        ) || single_ptr_field_tuple(table, bty, self.memo) == Some(field)
        {
            self.uf.union(self.uf.val(base), self.uf.val(val));
        } else if let Some((pv, pf)) = single_ptr_field_enum(table, bty, self.memo) {
            if variant == Some(pv) && field == pf {
                self.uf.union(self.uf.val(base), self.uf.val(val));
            }
        } else if let Some(fnode) = field_node_for_type(table, bty, variant, field) {
            self.uf.link_node(self.uf.val(val), fnode);
        }
    }

    fn visit_view(&mut self, is_borrow: bool, root: Root, path: &[Proj], result: Option<ValueId>) {
        let Some(res) = result else { return };
        let r = self.uf.val(res);
        let has_deref = path.iter().any(|p| matches!(p, Proj::Deref));
        let w2_scalar_borrow = is_borrow
            && path == [Proj::Deref]
            && (self
                .func
                .ty(res)
                .is_some_and(|rty| is_w2_direct_scalar_ref(self.table(), rty))
                || is_w2_metadata_or_addr_only_byte_slice_ref(
                    self.func,
                    self.interns,
                    self.table(),
                    res,
                ));
        let root_ty = match root {
            Root::Value(v) => self.func.ty(v),
            Root::Cell(c) => self.func.cells.get(c).map(|cd| cd.ty),
        };
        let w2_field_view = root_ty.is_some_and(|rt| {
            w2_deref_field_view_safe(self.table(), rt, path, is_borrow, self.func.ty(res))
        });
        match root {
            Root::Value(v) => {
                if has_deref {
                    self.uf.union(self.uf.val(v), r);
                    if !w2_field_view && ((is_borrow && !w2_scalar_borrow) || path.len() > 1) {
                        self.uf
                            .add_flag(r, |f| f.set(ComponentFlags::HAS_UNSUPPORTED_W2_OP));
                    }
                    if path.len() > 1
                        && !self.func.ty(v).is_some_and(|rt| {
                            deref_view_is_numeric_raw_u8_safe(
                                self.table(),
                                rt,
                                path,
                                self.func.ty(res),
                            )
                        })
                    {
                        self.uf.add_flag(r, |f| {
                            f.set(ComponentFlags::HAS_NON_NUMERIC_RAW_U8_POINTEE);
                        });
                    }
                    if let Some(pt) = self
                        .func
                        .ty(v)
                        .and_then(|vty| value::pointee_of(self.table(), vty))
                    {
                        self.record_structs_in_ty(r, pt);
                    }
                } else {
                    // Taking the address of a stack aggregate value -> World 1.
                    self.uf
                        .add_flag(r, |f| f.set(ComponentFlags::HAS_W1_SOURCE));
                    if let Some(vty) = self.func.ty(v) {
                        self.record_structs_in_ty(r, vty);
                    }
                }
            }
            Root::Cell(c) => {
                if has_deref {
                    self.uf.union(self.uf.cell(c), r);
                    if !w2_field_view && ((is_borrow && !w2_scalar_borrow) || path.len() > 1) {
                        self.uf
                            .add_flag(r, |f| f.set(ComponentFlags::HAS_UNSUPPORTED_W2_OP));
                    }
                    if path.len() > 1
                        && !self.func.cells.get(c).is_some_and(|cd| {
                            deref_view_is_numeric_raw_u8_safe(
                                self.table(),
                                cd.ty,
                                path,
                                self.func.ty(res),
                            )
                        })
                    {
                        self.uf.add_flag(r, |f| {
                            f.set(ComponentFlags::HAS_NON_NUMERIC_RAW_U8_POINTEE);
                        });
                    }
                    if let Some(pt) = self
                        .func
                        .cells
                        .get(c)
                        .and_then(|cd| value::pointee_of(self.table(), cd.ty))
                    {
                        self.record_structs_in_ty(r, pt);
                    }
                } else {
                    self.uf
                        .add_flag(r, |f| f.set(ComponentFlags::HAS_W1_SOURCE));
                    if let Some(cty) = self.func.cells.get(c).map(|cd| cd.ty) {
                        self.record_structs_in_ty(r, cty);
                    }
                }
            }
        }
    }

    fn visit_slice_view(&mut self, ptr: ValueId, result: Option<ValueId>) {
        let Some(res) = result else { return };
        self.uf.union(self.uf.val(ptr), self.uf.val(res));
        // Constructing a raw byte slice (`*mut [u8]` / `*const [u8]` / `NonNull<[u8]>`) over
        // World-2 memory is supported (`slice_from_parts` wraps `{ $b: _w2_u8, $o, $l }`, and
        // `as_mut_ptr()` extracts the numeric address); non-byte slices and `&[u8]` references
        // stay fail-closed.
        let w2_byte_slice = self
            .func
            .ty(res)
            .is_some_and(|rty| ty_is_w2_byte_slice_raw_ptr(self.table(), rty));
        if !w2_byte_slice {
            self.uf.add_flag(self.uf.val(res), |f| {
                f.set(ComponentFlags::HAS_UNSUPPORTED_W2_OP)
            });
        }
        if let Some(pt) = self
            .func
            .ty(res)
            .and_then(|rty| value::pointee_of(self.table(), rty))
        {
            if !ty_is_numeric_raw_u8_pointee(self.table(), pt) {
                self.uf.add_flag(self.uf.val(res), |f| {
                    f.set(ComponentFlags::HAS_NON_NUMERIC_RAW_U8_POINTEE);
                });
            }
        }
    }

    fn visit_deref_or_store(&mut self, ptr: ValueId, val: ValueId) {
        let p = self.uf.val(ptr);
        let Some(vty) = self.func.ty(val) else { return };
        let table = self.table();
        if !ty_is_linear_storable_pointee(table, vty) {
            self.uf
                .add_flag(p, |f| f.set(ComponentFlags::HAS_NON_LINEAR_POINTEE));
        }
        if !ty_is_numeric_raw_u8_pointee(table, vty) {
            self.uf.add_flag(p, |f| {
                f.set(ComponentFlags::HAS_NON_NUMERIC_RAW_U8_POINTEE);
            });
        }
        if is_byte_scalar_ty(table, vty) {
            self.uf
                .add_flag(p, |f| f.set(ComponentFlags::HAS_BYTE_DEREF));
        }
        if ty_is_thin_raw_ptr(table, vty) {
            self.stored_ptr_deps.push((p, self.uf.val(val)));
        }
        if ty_may_carry_ptr(table, vty, self.memo) {
            self.connect_deref_contents(ptr, val, vty);
        }
    }

    fn visit_binary(&mut self, bop: BinaryOp, l: ValueId, r: ValueId, result: Option<ValueId>) {
        let Some(res) = result else { return };
        let table = self.table();
        match bop {
            BinaryOp::Offset => {
                self.uf.union(self.uf.val(l), self.uf.val(res));
            }
            BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
                // Bitwise masking on exposed pointer ints is handled via `IntToPtr`;
                // if a pointer itself appears in a binary op, preserve flow.
                if self
                    .func
                    .ty(l)
                    .is_some_and(|t| is_direct_ptr_or_ref(table, t))
                {
                    self.uf.union(self.uf.val(l), self.uf.val(res));
                    self.uf
                        .add_flag(self.uf.val(l), |f| f.set(ComponentFlags::HAS_W2_DEMAND));
                }
                if self
                    .func
                    .ty(r)
                    .is_some_and(|t| is_direct_ptr_or_ref(table, t))
                {
                    self.uf.union(self.uf.val(r), self.uf.val(res));
                    self.uf
                        .add_flag(self.uf.val(r), |f| f.set(ComponentFlags::HAS_W2_DEMAND));
                }
            }
            BinaryOp::Add
            | BinaryOp::AddUnchecked
            | BinaryOp::AddWithOverflow
            | BinaryOp::Sub
            | BinaryOp::SubUnchecked
            | BinaryOp::SubWithOverflow
            | BinaryOp::Mul
            | BinaryOp::MulUnchecked
            | BinaryOp::MulWithOverflow
            | BinaryOp::Div
            | BinaryOp::Rem
            | BinaryOp::Shl
            | BinaryOp::ShlUnchecked
            | BinaryOp::Shr
            | BinaryOp::ShrUnchecked
            | BinaryOp::Eq
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Ne
            | BinaryOp::Ge
            | BinaryOp::Gt
            | BinaryOp::Cmp => {}
        }
    }

    fn visit_cast(
        &mut self,
        kind: &CastKind,
        v: ValueId,
        from: TypeId,
        to: TypeId,
        result: Option<ValueId>,
    ) {
        let Some(res) = result else { return };
        let table = self.table();
        let from_ptr = is_direct_ptr_or_ref(table, from);
        let to_ptr = is_direct_ptr_or_ref(table, to);
        match kind {
            CastKind::PointerWithExposedProvenance => {
                self.uf.add_flag(self.uf.val(res), |f| {
                    f.set(
                        ComponentFlags::HAS_INT_TO_PTR
                            | ComponentFlags::HAS_W2_DEMAND
                            | ComponentFlags::TOUCHES_RAW_BYTES
                            | ComponentFlags::HAS_UNSUPPORTED_W2_OP,
                    );
                });
            }
            CastKind::PointerExposeProvenance => {
                if from_ptr {
                    self.uf
                        .add_flag(self.uf.val(v), |f| f.set(ComponentFlags::HAS_W2_DEMAND));
                }
            }
            CastKind::PtrToPtr
            | CastKind::PointerCoercion
            | CastKind::Subtype
            | CastKind::DynUpcast { .. } => {
                if from_ptr && to_ptr {
                    self.uf.union(self.uf.val(v), self.uf.val(res));
                    if let Some(&pt) = self.pointee_targets.get(&v) {
                        self.pointee_targets.insert(res, pt);
                    }
                    self.classify_ptr_cast_hazards(from, to, self.uf.val(res));
                } else if to_ptr && ty_may_carry_ptr(table, from, self.memo) {
                    self.uf.union(self.uf.val(v), self.uf.val(res));
                } else if matches!(kind, CastKind::PointerCoercion) {
                    // `ClosureFnPointer` / `ReifyFnPointer`: connect fn item to `IndirectSig`.
                    connect_coerced_fn_to_indirect_sig(
                        table,
                        from,
                        to,
                        self.interns,
                        self.items,
                        &mut self.uf,
                        self.memo,
                    );
                }
            }
            CastKind::FnPtrToPtr => {
                self.uf.add_flag(self.uf.val(res), |f| {
                    f.set(ComponentFlags::HAS_W1_SOURCE | ComponentFlags::HAS_UNSUPPORTED_W2_OP);
                });
            }
            CastKind::Transmute => self.visit_transmute(v, res, from, to),
            CastKind::IntToInt
            | CastKind::FloatToInt
            | CastKind::FloatToFloat
            | CastKind::IntToFloat => {}
        }
    }

    fn visit_transmute(&mut self, src: ValueId, res: ValueId, from: TypeId, to: TypeId) {
        let table = self.table();
        let from_ptr = is_direct_ptr_or_ref(table, from);
        let to_ptr = is_direct_ptr_or_ref(table, to);
        let from_carries = ty_may_carry_ptr(table, from, self.memo);
        let to_carries = ty_may_carry_ptr(table, to, self.memo);
        if from_ptr && to_ptr {
            self.uf.union(self.uf.val(src), self.uf.val(res));
            self.classify_ptr_cast_hazards(from, to, self.uf.val(res));
        } else if !from_carries && to_carries {
            // Integer / bit-pattern transmuted into a pointer!
            self.uf.add_flag(self.uf.val(res), |f| {
                f.set(
                    ComponentFlags::HAS_INT_TO_PTR
                        | ComponentFlags::HAS_W2_DEMAND
                        | ComponentFlags::TOUCHES_RAW_BYTES
                        | ComponentFlags::HAS_UNSUPPORTED_W2_OP,
                );
            });
            let mut fields = Vec::new();
            collect_contained_ptr_field_nodes(table, to, self.memo, &mut fields);
            for fnod in fields {
                self.uf.link_node(self.uf.val(res), fnod);
            }
        } else if from_carries && to_carries {
            self.uf.union(self.uf.val(src), self.uf.val(res));
            let mut fields = Vec::new();
            collect_contained_ptr_field_nodes(table, from, self.memo, &mut fields);
            collect_contained_ptr_field_nodes(table, to, self.memo, &mut fields);
            for fnod in fields {
                self.uf.link_node(self.uf.val(res), fnod);
            }
            if table.peeled(from) != table.peeled(to) {
                self.uf.add_flag(self.uf.val(res), |f| {
                    f.set(
                        ComponentFlags::HAS_UNSUPPORTED_W2_OP
                            | ComponentFlags::HAS_NON_NUMERIC_RAW_U8_POINTEE
                            | ComponentFlags::TOUCHES_RAW_BYTES,
                    );
                    f.join_byte_view(ComponentByteView::RawByteDerefs);
                });
            }
        }
        // Connect `FnPtr`/`FnDef` signatures across `transmute` (e.g. `core::fmt::rt::Argument`
        // transmuting `fn(&T, &mut Formatter) -> Result` to `fn(NonNull<()>, &mut Formatter) -> Result`)
        // so indirect callers and transmuted callees share one pointer-world component.
        if table.peeled(from) != table.peeled(to) {
            self.connect_transmuted_fn_sigs(from, to);
        }
    }

    fn connect_transmuted_fn_sigs(&mut self, from: TypeId, to: TypeId) {
        let table = self.table();
        let interns = self.interns;
        let mut from_fns = Vec::new();
        let mut to_fns = Vec::new();
        collect_fn_sigs_in_ty(table, from, &mut from_fns);
        collect_fn_sigs_in_ty(table, to, &mut to_fns);
        if from_fns.is_empty() && to_fns.is_empty() {
            return;
        }
        for &(item_opt, _) in &from_fns {
            if let Some(item) = item_opt {
                if let Some((ft, fa, fr)) = self.items.fn_sig_by_id(item, table) {
                    connect_fn_sig_to_indirect_sig(item, ft, fa, fr, &mut self.uf);
                }
            }
        }
        if from_fns.len() == 1 && to_fns.len() == 1 {
            let (from_item, s1) = from_fns[0];
            let (_, s2) = to_fns[0];
            if let (Some(sig1), Some(sig2)) = (interns.sig(s1), interns.sig(s2)) {
                connect_indirect_sigs(table, sig1, sig2, &mut self.uf, self.memo);
                if let Some(item) = from_item {
                    let own = self.items.fn_sig_by_id(item, table);
                    connect_fn_item_to_call_sig(item, own, table, sig2, &mut self.uf, self.memo);
                }
            }
            return;
        }
        for &(item_opt, sid) in from_fns.iter().chain(to_fns.iter()) {
            if let Some(sig) = interns.sig(sid) {
                taint_indirect_sig_opaque(table, sig, &mut self.uf, self.memo);
            }
            if let Some(item) = item_opt {
                if let Some((ft, fa, fr)) = self.items.fn_sig_by_id(item, table) {
                    taint_fn_item_opaque(item, ft, fa, fr, &mut self.uf);
                }
            }
        }
    }

    fn visit_call(&mut self, bid: RBlockId, op_idx: u32, op: &Op) {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return;
        };

        // 1. Intercepted Tier-A / native stdlib calls (Box, RawVec, Vec, String, Rc):
        //    modeled as pure World-1 managed sources without dragging in raw-alloc fallback bodies!
        if self
            .skip
            .call_is_intercepted(op, self.func, self.interns, self.items)
        {
            self.visit_intercepted_call(args, op.result);
            return;
        }

        // 2. Direct raw allocator calls (`__rust_alloc*`, `__rust_realloc`, `__rust_dealloc`).
        if let Some(alloc_kind) = classify_raw_alloc_call(callee, self.interns, args.len()) {
            let site_node = PtrNode::AllocSite {
                item: self.item_id,
                block: bid.index() as u32,
                op_idx,
            };
            self.visit_raw_alloc_call(site_node, alloc_kind, args, op.result);
            return;
        }

        // 3. `CallSemantic::RawParts`: non-standard calls whose Rust signature mentions raw
        //    pointers (`*const T` / `*mut T`). Keep the `args[0] <-> result` edge and numeric
        //    raw-u8 pointee guard required by `verify_call`, only allow `World2Linear` for direct
        //    calls whose return type carries no fat pointers/references/opaque types, and ALWAYS
        //    fall through to Step 5 so interprocedural `FnParam`/`FnRet` (or opaque/indirect)
        //    edges are wired.
        if matches!(semantic, CallSemantic::RawParts) {
            if let (Some(&a0), Some(res)) = (args.first(), op.result) {
                self.uf.union(self.uf.val(a0), self.uf.val(res));
                if let Some(pt) = self
                    .func
                    .ty(res)
                    .and_then(|t| value::pointee_of(self.table(), t))
                {
                    if !ty_is_numeric_raw_u8_pointee(self.table(), pt) {
                        self.uf.add_flag(self.uf.val(res), |f| {
                            f.set(ComponentFlags::HAS_NON_NUMERIC_RAW_U8_POINTEE);
                        });
                    }
                }
            }
            let w2_safe = matches!(callee, RCallee::Direct { .. })
                && op.result.is_none_or(|res| {
                    self.func
                        .ty(res)
                        .is_some_and(|rty| ty_is_w2_safe_raw_parts_result(self.table(), rty))
                });
            if !w2_safe {
                if let Some(res) = op.result {
                    self.uf.add_flag(self.uf.val(res), |f| {
                        f.set(ComponentFlags::HAS_UNSUPPORTED_W2_OP);
                    });
                } else {
                    for &arg in args {
                        if self.value_carries_ptr(arg) {
                            self.uf.add_flag(self.uf.val(arg), |f| {
                                f.set(ComponentFlags::HAS_UNSUPPORTED_W2_OP);
                            });
                        }
                    }
                }
            }
        }

        // 4. `CallSemantic::Host`: opaque JS interop boundary.
        if matches!(semantic, CallSemantic::Host(_)) {
            self.taint_call_opaque(args, op.result);
            return;
        }

        // 5. Ordinary calls by `RCallee`.
        match callee {
            RCallee::Direct {
                item: callee_id, ..
            } => self.visit_direct_call(*callee_id, args, op.result),
            RCallee::Indirect { signature, .. } => {
                self.visit_indirect_call(*signature, args, op.result);
            }
            RCallee::Virtual { slot, receiver } => {
                self.visit_virtual_call(*slot, *receiver, args, op.result);
            }
            RCallee::Foreign { .. } | RCallee::Runtime { .. } => {
                self.taint_call_opaque(args, op.result);
            }
            RCallee::Nop => {}
        }
    }

    fn visit_intercepted_call(&mut self, args: &[ValueId], result: Option<ValueId>) {
        let Some(res) = result else { return };
        if !self.value_carries_ptr(res) {
            return;
        }
        self.uf
            .add_flag(self.uf.val(res), |f| f.set(ComponentFlags::HAS_W1_SOURCE));
        // For slice/ptr-returning methods on a Vec/String/Box receiver,
        // tie the returned pointer to the receiver's field/value if ptr.
        if let Some(&a0) = args.first() {
            let table = self.table();
            if self
                .func
                .ty(a0)
                .is_some_and(|t| is_direct_ptr_or_ref(table, t))
                && self
                    .func
                    .ty(res)
                    .is_some_and(|t| is_direct_ptr_or_ref(table, t))
            {
                self.uf
                    .add_flag(self.uf.val(a0), |f| f.set(ComponentFlags::HAS_W1_SOURCE));
            }
        }
    }

    fn visit_raw_alloc_call(
        &mut self,
        site_node: PtrNode,
        alloc_kind: RawAllocOpKind,
        args: &[ValueId],
        result: Option<ValueId>,
    ) {
        let mark_raw_alloc = |uf: &mut LocalUf, target: LocalNodeId, over_aligned: bool| {
            uf.add_flag(target, |f| {
                f.set(
                    ComponentFlags::MAY_BE_RAW_ALLOC
                        | ComponentFlags::HAS_BLK_RAW_ALLOC
                        | ComponentFlags::TOUCHES_RAW_BYTES,
                );
                f.join_byte_view(ComponentByteView::RawByteDerefs);
                f.set_if(ComponentFlags::HAS_W2_DEMAND, over_aligned);
            });
        };
        match alloc_kind {
            RawAllocOpKind::Alloc | RawAllocOpKind::AllocZeroed => {
                if let Some(res) = result {
                    let r = self.uf.val(res);
                    self.uf.link_node(r, site_node);
                    let over_aligned = args
                        .get(1)
                        .and_then(|&a| const_u64(self.func, a))
                        .is_some_and(|align| align > 16);
                    mark_raw_alloc(&mut self.uf, r, over_aligned);
                }
            }
            RawAllocOpKind::Realloc => {
                if let Some(&p_arg) = args.first() {
                    let p = self.uf.val(p_arg);
                    self.uf.link_node(p, site_node);
                    if let Some(res) = result {
                        self.uf.union(p, self.uf.val(res));
                    }
                    let over_aligned = args
                        .get(2)
                        .and_then(|&a| const_u64(self.func, a))
                        .is_some_and(|align| align > 16);
                    mark_raw_alloc(&mut self.uf, p, over_aligned);
                }
            }
            RawAllocOpKind::Dealloc => {
                if let Some(&p_arg) = args.first() {
                    self.uf.link_node(self.uf.val(p_arg), site_node);
                }
            }
        }
    }

    fn visit_direct_call(&mut self, callee_id: ItemId, args: &[ValueId], result: Option<ValueId>) {
        for (ai, &arg) in args.iter().enumerate() {
            if !self.value_carries_ptr(arg) {
                continue;
            }
            if let Ok(idx) = u16::try_from(ai) {
                self.uf.link_node(
                    self.uf.val(arg),
                    PtrNode::FnParam {
                        item: callee_id,
                        param_idx: idx,
                    },
                );
                if let Some(&pt) = self.pointee_targets.get(&arg) {
                    let pnode = PtrNode::ParamPointee {
                        item: callee_id,
                        param_idx: idx,
                    };
                    pt.link_node(&mut self.uf, pnode);
                }
            }
        }
        if let Some(res) = result {
            if self.value_carries_ptr(res) {
                self.uf
                    .link_node(self.uf.val(res), PtrNode::FnRet { item: callee_id });
                if let Some(pt) = self
                    .func
                    .ty(res)
                    .and_then(|t| value::pointee_of(self.table(), t))
                {
                    if ty_may_carry_ptr(self.table(), pt, self.memo) {
                        self.pointee_targets.insert(
                            res,
                            PointeeTarget::Node(PtrNode::RetPointee { item: callee_id }),
                        );
                    }
                }
            }
        }
    }

    fn visit_indirect_call(
        &mut self,
        signature: TypeId,
        args: &[ValueId],
        result: Option<ValueId>,
    ) {
        let table = self.table();
        let sig_hash = match table.get(table.peeled(signature)).map(|d| &d.kind) {
            Some(TypeKind::FnPtr { sig } | TypeKind::FnDef { sig, .. }) => self
                .interns
                .sig(*sig)
                .map(|s| sig_structural_hash(table, s)),
            _ => None,
        };
        let Some(sh) = sig_hash else {
            self.taint_call_opaque(args, result);
            return;
        };
        for (ai, &arg) in args.iter().enumerate() {
            if !self.value_carries_ptr(arg) {
                continue;
            }
            if let Ok(idx) = u16::try_from(ai) {
                self.uf.link_node(
                    self.uf.val(arg),
                    PtrNode::IndirectSig {
                        sig_hash: sh,
                        slot: IndirectSlot::Param(idx),
                    },
                );
            }
            self.uf.add_flag(self.uf.val(arg), |f| {
                f.set(ComponentFlags::HAS_W1_SOURCE | ComponentFlags::HAS_UNSUPPORTED_W2_OP);
            });
        }
        if let Some(res) = result {
            if self.value_carries_ptr(res) {
                self.uf.link_node(
                    self.uf.val(res),
                    PtrNode::IndirectSig {
                        sig_hash: sh,
                        slot: IndirectSlot::Ret,
                    },
                );
                self.uf.add_flag(self.uf.val(res), |f| {
                    f.set(ComponentFlags::HAS_W1_SOURCE | ComponentFlags::HAS_UNSUPPORTED_W2_OP);
                });
            }
        }
    }

    fn visit_virtual_call(
        &mut self,
        slot: u32,
        receiver: TypeId,
        args: &[ValueId],
        result: Option<ValueId>,
    ) {
        let table = self.table();
        let trait_def = match table.get(table.peeled(receiver)).map(|d| &d.kind) {
            Some(TypeKind::Dynamic { principal, .. }) => {
                principal.map(mires_object::jir::semantic::TraitRefKey::def)
            }
            _ => None,
        };
        for (ai, &arg) in args.iter().enumerate() {
            if !self.value_carries_ptr(arg) {
                continue;
            }
            if let Ok(idx) = u16::try_from(ai) {
                self.uf.link_node(
                    self.uf.val(arg),
                    PtrNode::DynVtableSlot {
                        trait_def,
                        vtable_slot: slot,
                        slot: IndirectSlot::Param(idx),
                    },
                );
            }
            self.uf.add_flag(self.uf.val(arg), |f| {
                f.set(ComponentFlags::HAS_W1_SOURCE | ComponentFlags::HAS_UNSUPPORTED_W2_OP);
            });
        }
        if let Some(res) = result {
            if self.value_carries_ptr(res) {
                self.uf.link_node(
                    self.uf.val(res),
                    PtrNode::DynVtableSlot {
                        trait_def,
                        vtable_slot: slot,
                        slot: IndirectSlot::Ret,
                    },
                );
                self.uf.add_flag(self.uf.val(res), |f| {
                    f.set(ComponentFlags::HAS_W1_SOURCE | ComponentFlags::HAS_UNSUPPORTED_W2_OP);
                });
            }
        }
    }

    fn visit_intrinsic(
        &mut self,
        name: StrId,
        args: &[ValueId],
        fallback: Option<ItemId>,
        result: Option<ValueId>,
    ) {
        let iname = self.interns.str(name).unwrap_or("");
        match iname {
            "arith_offset" | "offset" => {
                if let (Some(&p), Some(res)) = (args.first(), result) {
                    self.uf.union(self.uf.val(p), self.uf.val(res));
                }
            }
            "ptr_offset_from" | "ptr_offset_from_unsigned" | "compare_bytes" => {
                if let (Some(&a), Some(&b)) = (args.first(), args.get(1)) {
                    self.uf.union(self.uf.val(a), self.uf.val(b));
                }
            }
            "ptr_mask" => {
                if let (Some(&p), Some(res)) = (args.first(), result) {
                    self.uf.union(self.uf.val(p), self.uf.val(res));
                    self.uf
                        .add_flag(self.uf.val(p), |f| f.set(ComponentFlags::HAS_W2_DEMAND));
                }
            }
            "read_via_copy" => {
                if let (Some(&ptr), Some(res)) = (args.first(), result) {
                    self.visit_deref_or_store(ptr, res);
                }
            }
            "write_via_move" => {
                if let (Some(&ptr), Some(&val)) = (args.first(), args.get(1)) {
                    self.visit_deref_or_store(ptr, val);
                }
            }
            "black_box" | "likely" | "unlikely" | "rustc_peek" => {
                if let (Some(&src), Some(res)) = (args.first(), result) {
                    if self.value_carries_ptr(src) {
                        self.uf.union(self.uf.val(src), self.uf.val(res));
                    }
                }
            }
            "select_unpredictable" => {
                if let (Some(&t_val), Some(&f_val), Some(res)) = (args.get(1), args.get(2), result)
                {
                    if self.value_carries_ptr(res) {
                        self.uf.union(self.uf.val(t_val), self.uf.val(res));
                        self.uf.union(self.uf.val(f_val), self.uf.val(res));
                    }
                }
            }
            "forget"
            | "assume"
            | "cold_path"
            | "prefetch_read_data"
            | "prefetch_write_data"
            | "prefetch_read_instruction"
            | "prefetch_write_instruction" => {}
            "copy" | "copy_nonoverlapping" => {
                if let (Some(&src), Some(&dst)) = (args.first(), args.get(1)) {
                    self.visit_copy_intrinsic(src, dst);
                }
            }
            "typed_swap_nonoverlapping" => {
                if let (Some(&src), Some(&dst)) = (args.first(), args.get(1)) {
                    self.visit_typed_swap_intrinsic(src, dst);
                }
            }
            "write_bytes" => {
                if let Some(&dst) = args.first() {
                    if let Some(dty) = self
                        .func
                        .ty(dst)
                        .and_then(|t| value::pointee_of(self.table(), t))
                    {
                        self.mark_pointee_type_hazards(self.uf.val(dst), dty);
                    }
                }
            }
            "transmute" | "transmute_unchecked" => {
                if let (Some(&src), Some(res)) = (args.first(), result) {
                    if let (Some(from), Some(to)) = (self.func.ty(src), self.func.ty(res)) {
                        self.visit_transmute(src, res, from, to);
                    }
                }
            }
            "ptr_metadata" | "size_of_val" | "align_of_val" | "min_align_of_val" => {
                if let Some(&p) = args.first() {
                    let w2_ok = self.func.ty(p).is_some_and(|pty| {
                        let tp = self.table().peeled(pty);
                        ty_is_thin_raw_ptr(self.table(), tp)
                            || ty_is_w2_byte_slice_raw_ptr(self.table(), tp)
                            || matches!(
                                self.table().get(tp).map(|d| &d.kind),
                                Some(TypeKind::Reference { pointee, .. })
                                    if matches!(
                                        self.table().get(self.table().peeled(*pointee)).map(|d| &d.kind),
                                        Some(TypeKind::Slice(elem)) if is_byte_scalar_ty(self.table(), *elem)
                                    )
                            )
                    });
                    if !w2_ok {
                        self.uf.add_flag(self.uf.val(p), |f| {
                            f.set(ComponentFlags::HAS_UNSUPPORTED_W2_OP);
                        });
                    }
                }
            }
            "aggregate_raw_ptr" => {
                if let (Some(&data), Some(res)) = (args.first(), result) {
                    self.uf.union(self.uf.val(data), self.uf.val(res));
                    let w2_ok = self.func.ty(res).is_some_and(|rty| {
                        ty_is_thin_raw_ptr(self.table(), rty)
                            || ty_is_w2_byte_slice_raw_ptr(self.table(), rty)
                    });
                    if !w2_ok {
                        self.uf.add_flag(self.uf.val(res), |f| {
                            f.set(ComponentFlags::HAS_UNSUPPORTED_W2_OP);
                        });
                    }
                    if let Some(pt) = self
                        .func
                        .ty(res)
                        .and_then(|t| value::pointee_of(self.table(), t))
                    {
                        if !ty_is_numeric_raw_u8_pointee(self.table(), pt) {
                            self.uf.add_flag(self.uf.val(res), |f| {
                                f.set(ComponentFlags::HAS_NON_NUMERIC_RAW_U8_POINTEE);
                            });
                        }
                    }
                }
            }
            "ptr_guaranteed_cmp" => {
                for &a in args {
                    if self.value_carries_ptr(a) {
                        self.uf.add_flag(self.uf.val(a), |f| {
                            f.set(ComponentFlags::HAS_UNSUPPORTED_W2_OP);
                        });
                    }
                }
            }
            "raw_eq"
            | "volatile_load"
            | "volatile_store"
            | "unaligned_volatile_load"
            | "unaligned_volatile_store" => {
                for &a in args {
                    if let Some(aty) = self.func.ty(a) {
                        if ty_may_carry_ptr(self.table(), aty, self.memo) {
                            self.uf.add_flag(self.uf.val(a), |f| {
                                f.set(ComponentFlags::HAS_UNSUPPORTED_W2_OP);
                            });
                            if let Some(pt) = value::pointee_of(self.table(), aty) {
                                if !ty_is_numeric_raw_u8_pointee(self.table(), pt) {
                                    self.uf.add_flag(self.uf.val(a), |f| {
                                        f.set(ComponentFlags::HAS_NON_NUMERIC_RAW_U8_POINTEE);
                                    });
                                }
                            }
                        }
                    }
                }
            }
            "catch_unwind" | "try" => self.taint_call_opaque(args, result),
            _ => self.visit_intrinsic_fallback(fallback, args, result),
        }
    }

    fn mark_pointee_type_hazards(&mut self, node: LocalNodeId, pointee_ty: TypeId) {
        let table = self.table();
        if !ty_is_linear_storable_pointee(table, pointee_ty) {
            self.uf
                .add_flag(node, |f| f.set(ComponentFlags::HAS_NON_LINEAR_POINTEE));
        }
        if !ty_is_numeric_raw_u8_pointee(table, pointee_ty) {
            self.uf.add_flag(node, |f| {
                f.set(ComponentFlags::HAS_NON_NUMERIC_RAW_U8_POINTEE);
            });
        }
    }

    fn connect_pointee_slots(&mut self, src: ValueId, dst: ValueId, pointee_ty: TypeId) {
        let fallback = PtrNode::IndirectPointee {
            pointee_hash: type_structural_hash(self.table(), pointee_ty),
        };
        let s_id = match self.pointee_targets.get(&src).copied() {
            Some(pt) => pt.uf_id(&mut self.uf),
            None => self.uf.canonical(fallback),
        };
        let d_id = match self.pointee_targets.get(&dst).copied() {
            Some(pt) => pt.uf_id(&mut self.uf),
            None => self.uf.canonical(fallback),
        };
        self.uf.union(s_id, d_id);
    }

    fn visit_copy_intrinsic(&mut self, src: ValueId, dst: ValueId) {
        let table = self.table();
        let sty = self.func.ty(src).and_then(|t| value::pointee_of(table, t));
        let linear_ptr_free = sty.is_some_and(|pt| {
            ty_is_linear_storable_pointee(table, pt) && !ty_may_carry_ptr(table, pt, self.memo)
        });
        if !linear_ptr_free {
            self.uf.union(self.uf.val(src), self.uf.val(dst));
        }
        let Some(sty) = sty else {
            return;
        };
        self.mark_pointee_type_hazards(self.uf.val(src), sty);
        self.mark_pointee_type_hazards(self.uf.val(dst), sty);
        if ty_is_w2_pod_aggregate(table, sty) {
            self.uf
                .add_flag(self.uf.val(src), |f| f.set(ComponentFlags::HAS_W2_DEMAND));
            self.uf
                .add_flag(self.uf.val(dst), |f| f.set(ComponentFlags::HAS_W2_DEMAND));
        }
        // Connect copied pointees without conflating the outer `*const T`/`*mut T` (e.g. a
        // `Vec<Map>` buffer pointer) with pointer fields stored inside `T` (e.g. `RawTableInner.ctrl`),
        // matching `visit_typed_swap_intrinsic`. If `sty` itself is linear-storable (a thin raw
        // pointer), record `stored_ptr_deps` so a World-2 outer buffer cannot store World-1 pointers.
        if ty_may_carry_ptr(self.table(), sty, self.memo) {
            self.connect_pointee_slots(src, dst, sty);
            if ty_is_linear_storable_pointee(self.table(), sty) {
                let pt_id = match self.pointee_targets.get(&src).copied() {
                    Some(pt) => pt.uf_id(&mut self.uf),
                    None => self.uf.canonical(PtrNode::IndirectPointee {
                        pointee_hash: type_structural_hash(self.table(), sty),
                    }),
                };
                self.stored_ptr_deps.push((self.uf.val(src), pt_id));
            }
        }
    }

    fn visit_typed_swap_intrinsic(&mut self, src: ValueId, dst: ValueId) {
        self.uf.union(self.uf.val(src), self.uf.val(dst));
        let Some(sty) = self
            .func
            .ty(src)
            .and_then(|t| value::pointee_of(self.table(), t))
        else {
            self.uf.add_flag(self.uf.val(src), |f| {
                f.set(ComponentFlags::HAS_UNSUPPORTED_W2_OP);
            });
            return;
        };
        self.mark_pointee_type_hazards(self.uf.val(src), sty);
        if !ty_is_linear_storable_pointee(self.table(), sty) {
            // Non-linear pointees lower via World-1 `deref_read`/`deref_write`.
            self.uf.add_flag(self.uf.val(src), |f| {
                f.set(ComponentFlags::HAS_UNSUPPORTED_W2_OP);
            });
        }
        // Connect the swapped pointees directly without conflating
        // the outer `*mut T` with pointer fields stored inside `T`.
        if ty_may_carry_ptr(self.table(), sty, self.memo) {
            self.connect_pointee_slots(src, dst, sty);
            if ty_is_linear_storable_pointee(self.table(), sty) {
                let pt_id = match self.pointee_targets.get(&src).copied() {
                    Some(pt) => pt.uf_id(&mut self.uf),
                    None => self.uf.canonical(PtrNode::IndirectPointee {
                        pointee_hash: type_structural_hash(self.table(), sty),
                    }),
                };
                self.stored_ptr_deps.push((self.uf.val(src), pt_id));
            }
        }
    }

    fn visit_intrinsic_fallback(
        &mut self,
        fallback: Option<ItemId>,
        args: &[ValueId],
        result: Option<ValueId>,
    ) {
        if let Some(fb_item) = fallback {
            for (ai, &arg) in args.iter().enumerate() {
                if self.value_carries_ptr(arg) {
                    if let Ok(idx) = u16::try_from(ai) {
                        self.uf.link_node(
                            self.uf.val(arg),
                            PtrNode::FnParam {
                                item: fb_item,
                                param_idx: idx,
                            },
                        );
                    }
                }
            }
            if let Some(res) = result {
                if self.value_carries_ptr(res) {
                    self.uf
                        .link_node(self.uf.val(res), PtrNode::FnRet { item: fb_item });
                }
            }
        } else {
            // Pure arithmetic / math / atomic / metadata intrinsics that take
            // pointers conservatively taint pointer operands if any.
            let table = self.table();
            for &a in args {
                if self
                    .func
                    .ty(a)
                    .is_some_and(|t| is_direct_ptr_or_ref(table, t))
                {
                    self.uf.add_flag(self.uf.val(a), |f| {
                        f.set(ComponentFlags::HAS_UNSUPPORTED_W2_OP);
                    });
                }
            }
        }
    }

    fn visit_drop(&mut self, root: Root, glue: &DropGlue) {
        let DropGlue::Direct(target) = glue else {
            return;
        };
        let callee_id = target.item;
        let param_node = PtrNode::ParamPointee {
            item: callee_id,
            param_idx: 0,
        };
        match root {
            Root::Value(v) => {
                if self.value_carries_ptr(v) {
                    self.uf.link_node(self.uf.val(v), param_node);
                }
            }
            Root::Cell(c) => {
                if self
                    .func
                    .cells
                    .get(c)
                    .is_some_and(|cd| ty_may_carry_ptr(self.table(), cd.ty, self.memo))
                {
                    self.uf.link_node(self.uf.cell(c), param_node);
                }
            }
        }
    }

    fn visit_term(&mut self, term: &RTerm) {
        match term {
            RTerm::Return(Some(v)) => {
                if self.value_carries_ptr(*v) {
                    self.uf
                        .link_node(self.uf.val(*v), PtrNode::FnRet { item: self.item_id });
                    if let Some(&pt) = self.pointee_targets.get(v) {
                        let rnode = PtrNode::RetPointee { item: self.item_id };
                        pt.link_node(&mut self.uf, rnode);
                    }
                }
            }
            RTerm::Throw(Some(v)) => {
                if self.value_carries_ptr(*v) {
                    self.uf.link_node(self.uf.val(*v), PtrNode::OpaqueExternal);
                }
            }
            RTerm::Return(None)
            | RTerm::Throw(None)
            | RTerm::Goto(_)
            | RTerm::Switch { .. }
            | RTerm::Unreachable
            | RTerm::Invoke { .. } => {}
        }

        let func = self.func;
        term.for_each_target(|target| {
            let Some(dst_block) = func.blocks.get(target.block) else {
                return;
            };
            for (&arg, &param) in target.args.iter().zip(dst_block.params.iter()) {
                if self.value_carries_ptr(param) {
                    self.uf.union(self.uf.val(arg), self.uf.val(param));
                }
            }
        });
    }

    fn connect_deref_contents(&mut self, ptr: ValueId, val: ValueId, val_ty: TypeId) {
        if let Some(&target) = self.pointee_targets.get(&ptr) {
            match target {
                PointeeTarget::LocalCell(c) => {
                    self.uf.union(self.uf.cell(c), self.uf.val(val));
                }
                PointeeTarget::LocalValue(v) => {
                    self.uf.union(self.uf.val(v), self.uf.val(val));
                }
                PointeeTarget::Node(n) => {
                    self.uf.link_node(self.uf.val(val), n);
                }
            }
        } else {
            let fallback = PtrNode::IndirectPointee {
                pointee_hash: type_structural_hash(self.table(), val_ty),
            };
            self.uf.link_node(self.uf.val(val), fallback);
        }
    }

    fn classify_ptr_cast_hazards(&mut self, from: TypeId, to: TypeId, node: LocalNodeId) {
        let table = self.table();
        let (Some(from_pt), Some(to_pt)) =
            (value::pointee_of(table, from), value::pointee_of(table, to))
        else {
            return;
        };
        let fp = table.peeled(from_pt);
        let tp = table.peeled(to_pt);
        if !ty_is_numeric_raw_u8_pointee(table, fp) || !ty_is_numeric_raw_u8_pointee(table, tp) {
            self.uf.add_flag(node, |f| {
                f.set(ComponentFlags::HAS_NON_NUMERIC_RAW_U8_POINTEE);
            });
        }
        if fp == tp {
            return;
        }
        let f_byte = is_byte_scalar_ty(table, fp);
        let t_byte = is_byte_scalar_ty(table, tp);
        let f_wide = is_wide_scalar_ty(table, fp);
        let t_wide = is_wide_scalar_ty(table, tp);
        let f_zst = table.is_zst(fp);
        let t_zst = table.is_zst(tp);
        let is_byte_seq = |ty: TypeId| match table.get(ty).map(|d| &d.kind) {
            Some(TypeKind::Slice(el)) | Some(TypeKind::Array { element: el, .. }) => {
                is_byte_scalar_ty(table, *el)
            }
            Some(TypeKind::Str) => true,
            _ => false,
        };
        let f_byte_seq = is_byte_seq(fp);
        let t_byte_seq = is_byte_seq(tp);
        if ty_is_w2_byte_slice_raw_ptr(table, from) {
            if ty_is_w2_byte_slice_raw_ptr(table, to) {
                return;
            }
            if ty_is_thin_raw_ptr(table, to) {
                self.uf.add_flag(node, |f| {
                    f.join_byte_view(ComponentByteView::RawByteDerefs);
                    f.set(ComponentFlags::TOUCHES_RAW_BYTES);
                    f.set_if(ComponentFlags::HAS_BYTE_TO_WIDE_CAST, t_wide);
                    f.set_if(
                        ComponentFlags::HAS_W2_DEMAND,
                        ty_is_packed_w2_pod(table, tp),
                    );
                    if !ty_is_linear_storable_pointee(table, tp) {
                        f.set(ComponentFlags::HAS_NON_LINEAR_POINTEE);
                    }
                });
                return;
            }
        }
        // Casting from `*MaybeUninit<u8>` (transparent union over byte) lowers via `unscale_uninit`,
        // which expects a fresh retypable block rather than a fixed `es = 1` `alloc_raw_u8` Uint8Array.
        if f_byte && !t_byte && !t_zst && table.crosses_transparent_union(from_pt) {
            self.uf.add_flag(node, |f| {
                f.set(ComponentFlags::HAS_NON_NUMERIC_RAW_U8_POINTEE);
            });
        }

        if f_byte && t_byte {
            // `*u8 <-> *i8` sign-view cast.
            self.uf.add_flag(node, |f| {
                f.join_byte_view(ComponentByteView::RawByteDerefs);
                f.set(ComponentFlags::TOUCHES_RAW_BYTES);
            });
        } else if (f_wide && t_byte) || (f_byte && t_wide) {
            // Scalar <-> byte pointer cast (`scale_scalar` / `unscale_scalar`).
            // Wide -> byte (`scale_scalar`) demands World-2 linear memory on its own.
            // Byte -> wide (`unscale_scalar`) sets `HAS_BYTE_TO_WIDE_CAST`, which promotes to
            // World-2 linear memory when the same component ALSO performs raw byte derefs
            // (`HAS_BYTE_DEREF`), while keeping pure one-way unzeroed `*mut u8 -> *mut T`
            // retypes in fresh World-1 so uninitialized cross-width retype guards stay active.
            self.uf.add_flag(node, |f| {
                f.join_byte_view(ComponentByteView::DirectInline);
                f.set_if(ComponentFlags::HAS_W2_DEMAND, f_wide && t_byte);
                f.set_if(ComponentFlags::HAS_BYTE_TO_WIDE_CAST, f_byte && t_wide);
                f.set(ComponentFlags::TOUCHES_RAW_BYTES);
            });
        } else if (f_byte && !t_zst) || (t_byte && !f_zst) {
            // Non-scalar <-> byte pointer cast (`scale` / `unscale` / `retype_rc` / `unscale_1_ind`),
            // or byte <-> thin-pointer / W2-POD aggregate cast.
            let f_w2_pod = ty_is_w2_pod_aggregate(table, fp);
            let t_w2_pod = ty_is_w2_pod_aggregate(table, tp);
            let both_linear = ty_is_linear_storable_pointee(table, fp)
                && ty_is_linear_storable_pointee(table, tp);
            self.uf.add_flag(node, |f| {
                f.join_byte_view(ComponentByteView::RawByteDerefs);
                f.set(ComponentFlags::TOUCHES_RAW_BYTES);
                if both_linear {
                    f.set_if(ComponentFlags::HAS_BYTE_TO_WIDE_CAST, f_byte && t_w2_pod);
                    let demands_w2 = if f_w2_pod || t_w2_pod {
                        (f_w2_pod && t_byte)
                            || ty_is_packed_w2_pod(table, fp)
                            || ty_is_packed_w2_pod(table, tp)
                    } else {
                        true
                    };
                    f.set_if(ComponentFlags::HAS_W2_DEMAND, demands_w2);
                } else {
                    f.set(ComponentFlags::HAS_NON_LINEAR_POINTEE);
                }
            });
        } else if (f_byte_seq && !t_byte_seq && !t_zst) || (t_byte_seq && !f_byte_seq && !f_zst) {
            // Byte-slice / byte-array / `str` pointer cast to or from a non-byte, non-ZST type
            // (e.g. collapsed `*mut [u8] -> *mut Struct` or `*mut [u8; N] -> *mut T`), which may
            // lower to `__rt.unscale` / `_unscale_refuse_view` or byte-view Proxies and must
            // never stay `ProxyFreeElideScalar`.
            let f_w2_pod = ty_is_w2_pod_aggregate(table, fp);
            let t_w2_pod = ty_is_w2_pod_aggregate(table, tp);
            let both_linear = ty_is_linear_storable_pointee(table, fp)
                && ty_is_linear_storable_pointee(table, tp);
            self.uf.add_flag(node, |f| {
                f.join_byte_view(ComponentByteView::RawByteDerefs);
                f.set(ComponentFlags::TOUCHES_RAW_BYTES);
                f.set_if(
                    ComponentFlags::HAS_BYTE_TO_WIDE_CAST,
                    f_byte_seq && (t_wide || t_w2_pod),
                );
                if both_linear {
                    let demands_w2 = if f_w2_pod || t_w2_pod {
                        (f_w2_pod && t_byte_seq)
                            || ty_is_packed_w2_pod(table, fp)
                            || ty_is_packed_w2_pod(table, tp)
                    } else {
                        t_byte_seq
                    };
                    f.set_if(ComponentFlags::HAS_W2_DEMAND, demands_w2);
                } else {
                    f.set(ComponentFlags::HAS_NON_LINEAR_POINTEE);
                }
            });
        } else if (f_zst && !t_zst) || (t_zst && !f_zst) {
            // ZST erasure / un-erasure (`*const () <-> *const T`).
            if t_byte || f_byte {
                self.uf.add_flag(node, |f| {
                    f.join_byte_view(ComponentByteView::RawByteDerefs);
                    f.set(ComponentFlags::TOUCHES_RAW_BYTES);
                });
            }
            if !ty_is_linear_storable_pointee(table, fp)
                || !ty_is_linear_storable_pointee(table, tp)
            {
                self.uf
                    .add_flag(node, |f| f.set(ComponentFlags::HAS_NON_LINEAR_POINTEE));
            }
        } else if f_wide && t_wide {
            self.uf.add_flag(node, |f| {
                f.set(ComponentFlags::HAS_W2_DEMAND | ComponentFlags::TOUCHES_RAW_BYTES);
                f.join_byte_view(ComponentByteView::DirectInline);
            });
        } else {
            // Pointer-to-fn-ptr cast (`*const fn(A) -> *const fn(B)`): connect indirect signatures.
            if let (Some(TypeKind::FnPtr { sig: s1 }), Some(TypeKind::FnPtr { sig: s2 })) = (
                table.get(fp).map(|d| &d.kind),
                table.get(tp).map(|d| &d.kind),
            ) {
                if let (Some(sig1), Some(sig2)) = (self.interns.sig(*s1), self.interns.sig(*s2)) {
                    connect_indirect_sigs(table, sig1, sig2, &mut self.uf, self.memo);
                }
            }
            // Heterogeneous aggregate/unsized pointer coercion or cast.
            if matches!(
                table.get(tp).map(|d| &d.kind),
                Some(TypeKind::Dynamic { .. } | TypeKind::Slice(_) | TypeKind::Str)
            ) {
                self.uf
                    .add_flag(node, |f| f.set(ComponentFlags::HAS_UNSUPPORTED_W2_OP));
            }
            if !ty_is_linear_storable_pointee(table, fp)
                || !ty_is_linear_storable_pointee(table, tp)
            {
                self.uf
                    .add_flag(node, |f| f.set(ComponentFlags::HAS_NON_LINEAR_POINTEE));
            }
        }
    }

    fn taint_call_opaque(&mut self, args: &[ValueId], result: Option<ValueId>) {
        let table = self.table();
        let mut fields = Vec::new();
        for &arg in args {
            if let Some(aty) = self.func.ty(arg) {
                if ty_may_carry_ptr(table, aty, self.memo) {
                    self.uf.link_node(self.uf.val(arg), PtrNode::OpaqueExternal);
                    fields.clear();
                    collect_contained_ptr_field_nodes(table, aty, self.memo, &mut fields);
                    for &fnod in &fields {
                        self.uf.link_node(self.uf.val(arg), fnod);
                    }
                }
            }
        }
        if let Some(res) = result {
            if let Some(rty) = self.func.ty(res) {
                if ty_may_carry_ptr(table, rty, self.memo) {
                    self.uf.link_node(self.uf.val(res), PtrNode::OpaqueExternal);
                    fields.clear();
                    collect_contained_ptr_field_nodes(table, rty, self.memo, &mut fields);
                    for &fnod in &fields {
                        self.uf.link_node(self.uf.val(res), fnod);
                    }
                }
            }
        }
    }
}

/// Iterative check whether a `CallSemantic::RawParts` direct-call return type carries only
/// `World2Linear`-representable values (non-pointer scalars or thin raw pointers; never fat
/// pointers, references, opaque/foreign/dynamic values, or unsized tails).
fn ty_is_w2_safe_raw_parts_result(table: &TypeTable, ty: TypeId) -> bool {
    let mut stack = vec![table.peeled(ty)];
    let mut visited = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        let p = table.peeled(cur);
        if !visited.insert(p) {
            continue;
        }
        match table.get(p).map(|d| &d.kind) {
            Some(
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Never
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. },
            ) => {}
            Some(TypeKind::RawPointer { .. }) => {
                if !ty_is_thin_raw_ptr(table, p) && !ty_is_w2_byte_slice_raw_ptr(table, p) {
                    return false;
                }
            }
            Some(TypeKind::Pattern(inner)) => stack.push(*inner),
            Some(TypeKind::Array { element, .. }) => stack.push(*element),
            Some(TypeKind::Tuple(elems)) => stack.extend(elems.iter().copied()),
            Some(TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. }) => {
                stack.extend(upvars.iter().copied());
            }
            Some(TypeKind::Coroutine(desc)) => {
                stack.extend(desc.upvars.iter().copied());
                for saved in &desc.saved_locals {
                    stack.push(saved.ty);
                }
            }
            Some(TypeKind::Adt { kind, .. }) => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    for f in fields {
                        stack.push(f.ty);
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        for f in &v.fields {
                            stack.push(f.ty);
                        }
                    }
                }
                AdtKind::Opaque => return false,
            },
            Some(
                TypeKind::Reference { .. }
                | TypeKind::Slice(_)
                | TypeKind::Str
                | TypeKind::Dynamic { .. }
                | TypeKind::Opaque
                | TypeKind::Foreign(_),
            )
            | None => return false,
        }
    }
    true
}

fn const_u64(func: &Func, v: ValueId) -> Option<u64> {
    for block in &func.blocks {
        for op in block.all_ops() {
            if op.result == Some(v) {
                if let OpKind::Const(ConstTree::Scalar { bits, .. }) = &op.kind {
                    return u64::try_from(*bits).ok();
                }
                return None;
            }
        }
    }
    None
}

/// Resolves the [`PointeeTarget`] of a `BorrowView`/`RawView`, peeling any trailing `Proj::Field`
/// projections through single-pointer-field tuples so `&mut t.0` / `&mut (*p).0` maps to the
/// enclosing tuple's slot instead of a type-global `AnonField`.
fn resolve_borrow_pointee_target(
    func: &Func,
    table: &TypeTable,
    root: Root,
    path: &[Proj],
    pointee_targets: &BTreeMap<ValueId, PointeeTarget>,
    memo: &mut BTreeMap<TypeId, bool>,
) -> Option<PointeeTarget> {
    let root_ty = match root {
        Root::Value(v) => func.ty(v)?,
        Root::Cell(c) => func.cells.get(c)?.ty,
    };
    let mut step_parents: Vec<(TypeId, Option<u32>, TypeId)> = Vec::with_capacity(path.len());
    let mut cur_ty = root_ty;
    let mut cur_variant: Option<u32> = None;
    for proj in path {
        let parent_ty = cur_ty;
        let parent_variant = cur_variant;
        match proj {
            Proj::Deref => {
                cur_ty = value::pointee_of(table, cur_ty)?;
                cur_variant = None;
            }
            Proj::Downcast { variant } => {
                cur_variant = Some(*variant);
            }
            Proj::Field { ty, .. } => {
                cur_ty = *ty;
                cur_variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let p = table.peeled(cur_ty);
                cur_ty = match table.get(p).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
                cur_variant = None;
            }
            Proj::Subslice { .. } => {
                cur_variant = None;
            }
        }
        step_parents.push((parent_ty, parent_variant, cur_ty));
    }

    let mut end = path.len();
    while end > 0 {
        if let Proj::Field { field, .. } = path[end - 1] {
            let (base_ty, variant, _) = step_parents[end - 1];
            if single_ptr_field_tuple(table, base_ty, memo) == Some(field) {
                end -= 1;
                continue;
            }
            if let Some((pv, pf)) = single_ptr_field_enum(table, base_ty, memo) {
                if variant == Some(pv) && field == pf {
                    end -= 1;
                    if end > 0
                        && matches!(path[end - 1], Proj::Downcast { variant: dv } if dv == pv)
                    {
                        end -= 1;
                    }
                    continue;
                }
            }
        }
        break;
    }

    if end == 0 {
        if !ty_may_carry_ptr(table, root_ty, memo) {
            return None;
        }
        return Some(match root {
            Root::Cell(c) => PointeeTarget::LocalCell(c),
            Root::Value(v) => PointeeTarget::LocalValue(v),
        });
    }

    let (base_ty, variant, after_ty) = step_parents[end - 1];
    match path[end - 1] {
        Proj::Field { field, .. } => {
            field_node_for_type(table, base_ty, variant, field).map(PointeeTarget::Node)
        }
        Proj::Deref => {
            if end == 1 {
                if let Root::Value(v) = root {
                    if let Some(&pt) = pointee_targets.get(&v) {
                        return Some(pt);
                    }
                }
            }
            if end < path.len() {
                return Some(PointeeTarget::Node(PtrNode::IndirectPointee {
                    pointee_hash: type_structural_hash(table, after_ty),
                }));
            }
            None
        }
        Proj::Index(_) | Proj::ConstantIndex { .. } => {
            if end < path.len() {
                field_node_for_type(table, base_ty, None, 0).map(PointeeTarget::Node)
            } else {
                None
            }
        }
        Proj::Subslice { .. } | Proj::Downcast { .. } => None,
    }
}

fn connect_fn_sig_to_indirect_sig(
    fn_item: ItemId,
    target_table: &TypeTable,
    sig_args: &[TypeId],
    sig_ret: TypeId,
    uf: &mut LocalUf,
) {
    let mut target_memo = BTreeMap::new();
    let sh = sig_types_structural_hash(target_table, sig_args, sig_ret);
    for (pi, &arg_ty) in sig_args.iter().enumerate() {
        if ty_may_carry_ptr(target_table, arg_ty, &mut target_memo) {
            if let Ok(idx) = u16::try_from(pi) {
                let a = uf.canonical(PtrNode::FnParam {
                    item: fn_item,
                    param_idx: idx,
                });
                let b = uf.canonical(PtrNode::IndirectSig {
                    sig_hash: sh,
                    slot: IndirectSlot::Param(idx),
                });
                uf.union(a, b);
            }
        }
    }
    if ty_may_carry_ptr(target_table, sig_ret, &mut target_memo) {
        let a = uf.canonical(PtrNode::FnRet { item: fn_item });
        let b = uf.canonical(PtrNode::IndirectSig {
            sig_hash: sh,
            slot: IndirectSlot::Ret,
        });
        uf.union(a, b);
    }
}

fn connect_fn_item_to_call_sig(
    fn_item: ItemId,
    own_sig: Option<(&TypeTable, &[TypeId], TypeId)>,
    call_table: &TypeTable,
    call_sig: &SigDescriptor,
    uf: &mut LocalUf,
    memo: &mut BTreeMap<TypeId, bool>,
) {
    let call_sh = sig_structural_hash(call_table, call_sig);
    let mut own_memo = BTreeMap::new();
    let max_params = own_sig
        .map_or(0, |(_, fa, _)| fa.len())
        .max(call_sig.inputs.len());
    for pi in 0..max_params {
        let Ok(idx) = u16::try_from(pi) else { break };
        let call_carries = call_sig
            .inputs
            .get(pi)
            .is_some_and(|&t| ty_may_carry_ptr(call_table, t, memo));
        match own_sig {
            Some((ft, fa, _)) => {
                let own_carries = fa
                    .get(pi)
                    .is_some_and(|&t| ty_may_carry_ptr(ft, t, &mut own_memo));
                match (own_carries, call_carries) {
                    (true, true) => {
                        let a = uf.canonical(PtrNode::FnParam {
                            item: fn_item,
                            param_idx: idx,
                        });
                        let b = uf.canonical(PtrNode::IndirectSig {
                            sig_hash: call_sh,
                            slot: IndirectSlot::Param(idx),
                        });
                        uf.union(a, b);
                    }
                    (true, false) => {
                        let a = uf.canonical(PtrNode::FnParam {
                            item: fn_item,
                            param_idx: idx,
                        });
                        uf.link_node(a, PtrNode::OpaqueExternal);
                    }
                    (false, true) => {
                        let b = uf.canonical(PtrNode::IndirectSig {
                            sig_hash: call_sh,
                            slot: IndirectSlot::Param(idx),
                        });
                        uf.link_node(b, PtrNode::OpaqueExternal);
                    }
                    (false, false) => {}
                }
            }
            None => {
                if call_carries {
                    let a = uf.canonical(PtrNode::FnParam {
                        item: fn_item,
                        param_idx: idx,
                    });
                    let b = uf.canonical(PtrNode::IndirectSig {
                        sig_hash: call_sh,
                        slot: IndirectSlot::Param(idx),
                    });
                    uf.union(a, b);
                }
            }
        }
    }
    let call_ret_carries = ty_may_carry_ptr(call_table, call_sig.output, memo);
    match own_sig {
        Some((ft, _, fr)) => {
            let own_ret_carries = ty_may_carry_ptr(ft, fr, &mut own_memo);
            match (own_ret_carries, call_ret_carries) {
                (true, true) => {
                    let a = uf.canonical(PtrNode::FnRet { item: fn_item });
                    let b = uf.canonical(PtrNode::IndirectSig {
                        sig_hash: call_sh,
                        slot: IndirectSlot::Ret,
                    });
                    uf.union(a, b);
                }
                (true, false) => {
                    let a = uf.canonical(PtrNode::FnRet { item: fn_item });
                    uf.link_node(a, PtrNode::OpaqueExternal);
                }
                (false, true) => {
                    let b = uf.canonical(PtrNode::IndirectSig {
                        sig_hash: call_sh,
                        slot: IndirectSlot::Ret,
                    });
                    uf.link_node(b, PtrNode::OpaqueExternal);
                }
                (false, false) => {}
            }
        }
        None => {
            if call_ret_carries {
                let a = uf.canonical(PtrNode::FnRet { item: fn_item });
                let b = uf.canonical(PtrNode::IndirectSig {
                    sig_hash: call_sh,
                    slot: IndirectSlot::Ret,
                });
                uf.union(a, b);
            }
        }
    }
}

fn connect_indirect_sigs(
    table: &TypeTable,
    sig1: &SigDescriptor,
    sig2: &SigDescriptor,
    uf: &mut LocalUf,
    memo: &mut BTreeMap<TypeId, bool>,
) {
    let sh1 = sig_structural_hash(table, sig1);
    let sh2 = sig_structural_hash(table, sig2);
    if sh1 == sh2 {
        return;
    }
    let max_params = sig1.inputs.len().max(sig2.inputs.len());
    for pi in 0..max_params {
        let Ok(idx) = u16::try_from(pi) else { break };
        let c1 = sig1
            .inputs
            .get(pi)
            .is_some_and(|&t| ty_may_carry_ptr(table, t, memo));
        let c2 = sig2
            .inputs
            .get(pi)
            .is_some_and(|&t| ty_may_carry_ptr(table, t, memo));
        match (c1, c2) {
            (true, true) => {
                let a = uf.canonical(PtrNode::IndirectSig {
                    sig_hash: sh1,
                    slot: IndirectSlot::Param(idx),
                });
                let b = uf.canonical(PtrNode::IndirectSig {
                    sig_hash: sh2,
                    slot: IndirectSlot::Param(idx),
                });
                uf.union(a, b);
            }
            (true, false) => {
                let a = uf.canonical(PtrNode::IndirectSig {
                    sig_hash: sh1,
                    slot: IndirectSlot::Param(idx),
                });
                uf.link_node(a, PtrNode::OpaqueExternal);
            }
            (false, true) => {
                let b = uf.canonical(PtrNode::IndirectSig {
                    sig_hash: sh2,
                    slot: IndirectSlot::Param(idx),
                });
                uf.link_node(b, PtrNode::OpaqueExternal);
            }
            (false, false) => {}
        }
    }
    let r1 = ty_may_carry_ptr(table, sig1.output, memo);
    let r2 = ty_may_carry_ptr(table, sig2.output, memo);
    match (r1, r2) {
        (true, true) => {
            let a = uf.canonical(PtrNode::IndirectSig {
                sig_hash: sh1,
                slot: IndirectSlot::Ret,
            });
            let b = uf.canonical(PtrNode::IndirectSig {
                sig_hash: sh2,
                slot: IndirectSlot::Ret,
            });
            uf.union(a, b);
        }
        (true, false) => {
            let a = uf.canonical(PtrNode::IndirectSig {
                sig_hash: sh1,
                slot: IndirectSlot::Ret,
            });
            uf.link_node(a, PtrNode::OpaqueExternal);
        }
        (false, true) => {
            let b = uf.canonical(PtrNode::IndirectSig {
                sig_hash: sh2,
                slot: IndirectSlot::Ret,
            });
            uf.link_node(b, PtrNode::OpaqueExternal);
        }
        (false, false) => {}
    }
}

fn taint_indirect_sig_opaque(
    table: &TypeTable,
    sig: &SigDescriptor,
    uf: &mut LocalUf,
    memo: &mut BTreeMap<TypeId, bool>,
) {
    let sh = sig_structural_hash(table, sig);
    for (pi, &arg_ty) in sig.inputs.iter().enumerate() {
        if ty_may_carry_ptr(table, arg_ty, memo) {
            if let Ok(idx) = u16::try_from(pi) {
                let a = uf.canonical(PtrNode::IndirectSig {
                    sig_hash: sh,
                    slot: IndirectSlot::Param(idx),
                });
                uf.link_node(a, PtrNode::OpaqueExternal);
            }
        }
    }
    if ty_may_carry_ptr(table, sig.output, memo) {
        let a = uf.canonical(PtrNode::IndirectSig {
            sig_hash: sh,
            slot: IndirectSlot::Ret,
        });
        uf.link_node(a, PtrNode::OpaqueExternal);
    }
}

fn taint_fn_item_opaque(
    fn_item: ItemId,
    target_table: &TypeTable,
    sig_args: &[TypeId],
    sig_ret: TypeId,
    uf: &mut LocalUf,
) {
    let mut target_memo = BTreeMap::new();
    for (pi, &arg_ty) in sig_args.iter().enumerate() {
        if ty_may_carry_ptr(target_table, arg_ty, &mut target_memo) {
            if let Ok(idx) = u16::try_from(pi) {
                let a = uf.canonical(PtrNode::FnParam {
                    item: fn_item,
                    param_idx: idx,
                });
                uf.link_node(a, PtrNode::OpaqueExternal);
            }
        }
    }
    if ty_may_carry_ptr(target_table, sig_ret, &mut target_memo) {
        let a = uf.canonical(PtrNode::FnRet { item: fn_item });
        uf.link_node(a, PtrNode::OpaqueExternal);
    }
}

fn collect_fn_sigs_in_ty(table: &TypeTable, ty: TypeId, out: &mut Vec<(Option<ItemId>, SigId)>) {
    let mut stack: Vec<(TypeId, u8)> = vec![(ty, 0)];
    let mut seen: BTreeSet<TypeId> = BTreeSet::new();
    while let Some((cur, depth)) = stack.pop() {
        if depth > 16 {
            continue;
        }
        let p = table.peeled(cur);
        if !seen.insert(p) {
            continue;
        }
        let Some(desc) = table.get(p) else {
            continue;
        };
        match &desc.kind {
            TypeKind::FnPtr { sig } => out.push((None, *sig)),
            TypeKind::FnDef { sig, instance, .. } => out.push((instance.map(|i| i.item), *sig)),
            TypeKind::Pattern(inner) => stack.push((*inner, depth + 1)),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                stack.push((*element, depth + 1));
            }
            TypeKind::Tuple(elems) => {
                for &e in elems {
                    stack.push((e, depth + 1));
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for &u in upvars {
                    stack.push((u, depth + 1));
                }
            }
            TypeKind::Coroutine(cd) => {
                for &u in &cd.upvars {
                    stack.push((u, depth + 1));
                }
                for s in &cd.saved_locals {
                    stack.push((s.ty, depth + 1));
                }
            }
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    for f in fields {
                        stack.push((f.ty, depth + 1));
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        for f in &v.fields {
                            stack.push((f.ty, depth + 1));
                        }
                    }
                }
                AdtKind::Opaque => {}
            },
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Opaque
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => {}
        }
    }
}

fn connect_coerced_fn_to_indirect_sig<I: PtrItemLookup>(
    table: &TypeTable,
    from_ty: TypeId,
    to_ty: TypeId,
    interns: &Interns,
    items: &I,
    uf: &mut LocalUf,
    memo: &mut BTreeMap<TypeId, bool>,
) {
    let inst = if let Some(
        TypeKind::FnDef {
            instance: Some(inst),
            ..
        }
        | TypeKind::Closure {
            fn_pointer_shim: Some(inst),
            ..
        },
    ) = table.get(table.peeled(from_ty)).map(|d| &d.kind)
    {
        Some(*inst)
    } else {
        None
    };
    let Some(inst) = inst else { return };
    let own_sig = items.fn_sig_by_id(inst.item, table);
    if let Some((target_table, sig_args, sig_ret)) = own_sig {
        connect_fn_sig_to_indirect_sig(inst.item, target_table, sig_args, sig_ret, uf);
    }
    if let Some(TypeKind::FnPtr { sig }) = table.get(table.peeled(to_ty)).map(|d| &d.kind) {
        if let Some(call_sig) = interns.sig(*sig) {
            connect_fn_item_to_call_sig(inst.item, own_sig, table, call_sig, uf, memo);
        }
    }
}
