//! Whole-program monotone-arena provenance propagation and cursor greatest-fixpoint solver.

use std::collections::{BTreeMap, BTreeSet};

use crate::analysis::arena::{ArenaFieldKind, ArenaHandle, ProgramBoundsFacts, ReturnVecElemBound};
use crate::analysis::heap::{global_vec_elem_ty, is_direct_global_vec_ty, is_vec_len_field};
use crate::jir::interns::Interns;
use crate::jir::repr::{CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, Root, ValueId};
use crate::jir::semantic::{
    CallSemantic, CastKind, ConstTree, DefinitionId, ItemId, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::TypeKind;
use crate::jir::TypeTable;

use super::super::cfg::{mask, Cfg};
use super::super::witness::ArenaIndexSource;
use super::{peeled_desc, width_max, Analysis, ArenaValOrigin};

struct ArenaPropCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    af: &'a ProgramBoundsFacts,
}

/// Unified provenance tag for SSA values referencing an arena, an element, a field, or an inner
/// `Vec` field slice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ArenaRef {
    /// A `Vec<Elem>` or slice/reference to the arena itself.
    Arena {
        elem_def: DefinitionId,
        handle: ArenaHandle,
    },
    /// A reference to (or loaded copy of) an arena element `Elem`.
    Elem {
        elem_def: DefinitionId,
        handle: ArenaHandle,
    },
    /// A reference to field `field` of an arena element (or an element of its `Vec` field).
    Field {
        elem_def: DefinitionId,
        field: u32,
        handle: ArenaHandle,
    },
    /// A slice derived from a `VecOfValidIndices` field of an arena element.
    InnerVecSlice {
        elem_def: DefinitionId,
        field: u32,
        handle: ArenaHandle,
    },
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum HolderRoot {
    Param(usize),
    Cell(CellId),
}

impl HolderRoot {
    fn arena_handle(self, field: u32) -> ArenaHandle {
        match self {
            Self::Param(pi) => ArenaHandle::ParamHolder(pi, field),
            Self::Cell(c) => ArenaHandle::HolderCell(c, field),
        }
    }
}

struct ArenaOriginState {
    arena_refs: BTreeMap<ValueId, ArenaRef>,
    local_vec_cells: BTreeMap<CellId, DefinitionId>,
    holder_ref: BTreeMap<ValueId, HolderRoot>,
    ret_vec_bound_val: BTreeMap<ValueId, (ValueId, ItemId)>,
    ret_vec_bound_cell: BTreeMap<CellId, (ValueId, ItemId)>,
    ret_vec_bound_elem_ref: BTreeMap<ValueId, (ValueId, ItemId)>,
}

fn adt_def(table: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    match peeled_desc(table, ty).map(|d| &d.kind) {
        Some(TypeKind::Adt { def, .. }) => Some(*def),
        _ => None,
    }
}

fn slice_def(table: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let pt = table.pointee(ty)?;
    match peeled_desc(table, pt).map(|d| &d.kind) {
        Some(TypeKind::Slice(e)) => adt_def(table, *e),
        _ => None,
    }
}

fn vec_def(table: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let e = global_vec_elem_ty(table, ty)?;
    adt_def(table, e)
}

fn vec_ref_def(table: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let pt = table.pointee(ty)?;
    vec_def(table, pt)
}

impl Analysis {
    /// Consumes whole-program [`ProgramBoundsFacts`] (`arenas`, `param_arena_indices`,
    /// `return_arena_index`, `return_vec_elem_bound`) to populate `arena_len_handle`,
    /// `arena_val_origin`, and `ret_vec_elem_len`.
    pub(super) fn compute_arena_origins(
        &mut self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        af: &ProgramBoundsFacts,
    ) {
        let has_prop_facts = !af.arenas.is_empty()
            || !af.return_arena_index.is_empty()
            || !af.return_vec_elem_bound.is_empty();
        if !has_prop_facts && af.param_arena_indices.is_empty() {
            return;
        }
        let mut state = self.seed_arena_roots(func, table, af);
        let has_non_entry_params =
            func.blocks.len() > 1 && func.blocks.iter().skip(1).any(|b| !b.params.is_empty());
        let incoming = if has_non_entry_params {
            Cfg::incoming_edges(func)
        } else {
            Vec::new()
        };
        if has_prop_facts {
            self.propagate_arena_refs(func, table, interns, af, &incoming, &mut state);
        }
        if !self.arena_val_origin.is_empty() && !incoming.is_empty() {
            self.solve_arena_cursor_fixpoint(func, &incoming);
        }
    }

    fn seed_arena_roots(
        &mut self,
        func: &Func,
        table: &TypeTable,
        af: &ProgramBoundsFacts,
    ) -> ArenaOriginState {
        let mut arena_refs: BTreeMap<ValueId, ArenaRef> = BTreeMap::new();
        let mut local_vec_cells: BTreeMap<CellId, DefinitionId> = BTreeMap::new();
        let mut holder_ref: BTreeMap<ValueId, HolderRoot> = BTreeMap::new();

        for (ci, cell) in func.cells.iter().enumerate() {
            let cid = CellId(ci as u32);
            if let Some(def) = vec_def(table, cell.ty) {
                if af.arenas.contains_key(&def) {
                    local_vec_cells.insert(cid, def);
                }
            }
        }
        for (pi, &pv) in func.params().iter().enumerate() {
            let pty = func.values[pv].ty;
            if let Some(def) = slice_def(table, pty)
                .or_else(|| vec_ref_def(table, pty))
                .or_else(|| vec_def(table, pty))
            {
                if af.arenas.contains_key(&def) {
                    arena_refs.insert(
                        pv,
                        ArenaRef::Arena {
                            elem_def: def,
                            handle: ArenaHandle::Param(pi),
                        },
                    );
                }
            }
            // Track holder struct references (`&Holder`, `&mut Holder`, `Holder`) through reborrows
            // & copies so inlined `&mut self` accesses like `(*reborrowed_self).nodes` resolve.
            let base = table.pointee(pty).unwrap_or(pty);
            if matches!(
                peeled_desc(table, base).map(|d| &d.kind),
                Some(TypeKind::Adt {
                    kind: mires_object::jir::types::AdtKind::Struct { .. },
                    ..
                })
            ) {
                holder_ref.insert(pv, HolderRoot::Param(pi));
            }
        }
        // Seed certified `ParamArenaIndex` entry params.
        if let Some(plist) = af.param_arena_indices.get(&func.item) {
            for p in plist {
                if let Some(&pv) = func.params().get(p.idx_param) {
                    let handle = match p.holder_field {
                        Some(hf) => ArenaHandle::ParamHolder(p.arena_param, hf),
                        None => ArenaHandle::Param(p.arena_param),
                    };
                    self.arena_val_origin.insert(
                        self.canon(pv),
                        ArenaValOrigin {
                            elem_def: p.elem_def,
                            handle,
                            sentinel: p.sentinel,
                            source: ArenaIndexSource::Param {
                                idx_param: p.idx_param,
                            },
                        },
                    );
                }
            }
        }

        ArenaOriginState {
            arena_refs,
            local_vec_cells,
            holder_ref,
            ret_vec_bound_val: BTreeMap::new(),
            ret_vec_bound_cell: BTreeMap::new(),
            ret_vec_bound_elem_ref: BTreeMap::new(),
        }
    }

    fn propagate_block_param_map<T: Copy + Eq>(
        &self,
        params: &[ValueId],
        edges: &[(RBlockId, &[ValueId])],
        map: &mut BTreeMap<ValueId, T>,
        allow: impl Fn(T) -> bool,
    ) {
        for (pos, &param) in params.iter().enumerate() {
            if map.contains_key(&param) {
                continue;
            }
            let pc = self.canon(param);
            let mut first: Option<T> = None;
            let mut ok = true;
            for (_, args) in edges {
                let Some(&arg) = args.get(pos) else {
                    ok = false;
                    break;
                };
                let ac = self.canon(arg);
                if ac == pc {
                    continue;
                }
                if let Some(&val) = map
                    .get(&arg)
                    .or_else(|| map.get(&ac))
                    .filter(|&&val| allow(val))
                {
                    match first {
                        None => first = Some(val),
                        Some(prev) if prev == val => {}
                        Some(_) => {
                            ok = false;
                            break;
                        }
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                if let Some(val) = first {
                    map.insert(param, val);
                    map.insert(pc, val);
                }
            }
        }
    }

    fn record_arena_len_handle(&mut self, len_c: ValueId, pair: (DefinitionId, ArenaHandle)) {
        let list = self.arena_len_handle.entry(len_c).or_default();
        if !list.contains(&pair) {
            list.push(pair);
        }
    }

    fn lookup_holder_ref_canon(&self, state: &ArenaOriginState, v: ValueId) -> Option<HolderRoot> {
        state
            .holder_ref
            .get(&v)
            .or_else(|| state.holder_ref.get(&self.canon(v)))
            .copied()
    }

    fn lookup_arena_ref_canon(&self, state: &ArenaOriginState, v: ValueId) -> Option<ArenaRef> {
        state
            .arena_refs
            .get(&v)
            .or_else(|| state.arena_refs.get(&self.canon(v)))
            .copied()
    }

    fn lookup_ret_vec_bound_canon(
        &self,
        state: &ArenaOriginState,
        v: ValueId,
    ) -> Option<(ValueId, ItemId)> {
        state
            .ret_vec_bound_val
            .get(&v)
            .or_else(|| state.ret_vec_bound_val.get(&self.canon(v)))
            .copied()
    }

    fn propagate_block_params(
        &self,
        func: &Func,
        b: RBlockId,
        incoming: &[Vec<(RBlockId, &[ValueId])>],
        state: &mut ArenaOriginState,
    ) {
        if b.0 == 0 || incoming.is_empty() {
            return;
        }
        let bi = b.0 as usize;
        let edges = &incoming[bi];
        if edges.is_empty() {
            return;
        }
        let params = &func.blocks[b].params;
        if params.is_empty() {
            return;
        }
        if !state.holder_ref.is_empty() {
            self.propagate_block_param_map(params, edges, &mut state.holder_ref, |_| true);
        }
        if !state.arena_refs.is_empty() {
            self.propagate_block_param_map(params, edges, &mut state.arena_refs, |r| {
                matches!(r, ArenaRef::Arena { .. })
            });
        }
    }

    fn propagate_arena_refs(
        &mut self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        af: &ProgramBoundsFacts,
        incoming: &[Vec<(RBlockId, &[ValueId])>],
        state: &mut ArenaOriginState,
    ) {
        // Propagate arena handles, holder refs, slice lengths, element/field refs, and
        // `ReturnVecElemBound` in RPO (including across block parameters!).
        let max_passes = if func.blocks.len() <= 1 { 1 } else { 3 };
        for pass in 0..max_passes {
            let before = (
                state.arena_refs.len(),
                state.holder_ref.len(),
                state.ret_vec_bound_val.len(),
                state.ret_vec_bound_cell.len(),
                state.ret_vec_bound_elem_ref.len(),
                self.arena_val_origin.len(),
                self.arena_len_handle.len(),
                self.ret_vec_elem_len.len(),
            );
            for rpo_idx in 0..self.doms.rpo.len() {
                let b = self.doms.rpo[rpo_idx];
                self.propagate_block_params(func, b, incoming, state);
                for op in func.blocks[b].all_ops() {
                    self.propagate_op_arena_ref(func, table, interns, af, op, state);
                }
            }
            let after = (
                state.arena_refs.len(),
                state.holder_ref.len(),
                state.ret_vec_bound_val.len(),
                state.ret_vec_bound_cell.len(),
                state.ret_vec_bound_elem_ref.len(),
                self.arena_val_origin.len(),
                self.arena_len_handle.len(),
                self.ret_vec_elem_len.len(),
            );
            if after == before
                && (pass > 0
                    || (state.arena_refs.is_empty()
                        && state.holder_ref.is_empty()
                        && state.ret_vec_bound_val.is_empty()
                        && state.ret_vec_bound_cell.is_empty()
                        && self.arena_val_origin.is_empty()))
            {
                break;
            }
        }
    }

    fn propagate_op_arena_ref(
        &mut self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        af: &ProgramBoundsFacts,
        op: &Op,
        state: &mut ArenaOriginState,
    ) {
        if let OpKind::CellStore { cell, v } = &op.kind {
            if let Some(rb) = self.lookup_ret_vec_bound_canon(state, *v) {
                state.ret_vec_bound_cell.insert(*cell, rb);
            }
        }
        let Some(res) = op.result else { return };
        let res_c = self.canon(res);
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => {
                if let Some(&hr) = state.holder_ref.get(s) {
                    state.holder_ref.insert(res, hr);
                }
                if let Some(&ar) = state.arena_refs.get(s) {
                    state.arena_refs.insert(res, ar);
                }
                if let Some(&rb) = state.ret_vec_bound_val.get(s) {
                    state.ret_vec_bound_val.insert(res, rb);
                }
                if let Some(&rb) = state.ret_vec_bound_elem_ref.get(s) {
                    state.ret_vec_bound_elem_ref.insert(res, rb);
                }
            }
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PointerCoercion,
                v,
                ..
            } => {
                if let Some(&hr) = state.holder_ref.get(v) {
                    state.holder_ref.insert(res, hr);
                }
                if let Some(&ar) = state
                    .arena_refs
                    .get(v)
                    .filter(|r| !matches!(r, ArenaRef::InnerVecSlice { .. }))
                {
                    state.arena_refs.insert(res, ar);
                }
                if let Some(&rb) = state.ret_vec_bound_val.get(v) {
                    state.ret_vec_bound_val.insert(res, rb);
                }
            }
            OpKind::CellLoad(c) => {
                if let Some(&def) = state.local_vec_cells.get(c) {
                    state.arena_refs.insert(
                        res,
                        ArenaRef::Arena {
                            elem_def: def,
                            handle: ArenaHandle::VecCell(*c),
                        },
                    );
                }
                if let Some(&rb) = state.ret_vec_bound_cell.get(c) {
                    state.ret_vec_bound_val.insert(res, rb);
                }
            }
            OpKind::BorrowView { root, path, .. } => {
                self.propagate_borrow_view_ref(table, af, res, root, path, state);
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } => {
                if let Some(ArenaRef::Arena { elem_def, handle }) =
                    self.lookup_arena_ref_canon(state, *v)
                {
                    self.record_arena_len_handle(res_c, (elem_def, handle));
                }
            }
            OpKind::Field { base, field, .. } => {
                let pcx = ArenaPropCx {
                    func,
                    table,
                    interns,
                    af,
                };
                self.propagate_field_arena_ref(&pcx, res_c, *base, *field, state);
            }
            OpKind::Deref(ptr) => {
                self.propagate_deref_arena_ref(af, res, res_c, *ptr, state);
            }
            OpKind::NativeVec(nv) => {
                use mires_jir_ssa::repr::NativeVecAction as A;
                match nv.action {
                    A::AsSlice { vec } | A::AsMutSlice { vec } => {
                        match state.arena_refs.get(&vec) {
                            Some(&ar @ ArenaRef::Arena { .. }) => {
                                state.arena_refs.insert(res, ar);
                            }
                            Some(&ArenaRef::Field {
                                elem_def,
                                field,
                                handle,
                            }) => {
                                state.arena_refs.insert(
                                    res,
                                    ArenaRef::InnerVecSlice {
                                        elem_def,
                                        field,
                                        handle,
                                    },
                                );
                            }
                            _ => {
                                if let Some(&rb) = state.ret_vec_bound_val.get(&vec) {
                                    state.ret_vec_bound_val.insert(res, rb);
                                }
                            }
                        }
                    }
                    A::Len { vec } => {
                        if let Some(&ArenaRef::Arena { elem_def, handle }) =
                            state.arena_refs.get(&vec)
                        {
                            self.record_arena_len_handle(res_c, (elem_def, handle));
                        }
                    }
                    _ => {}
                }
            }
            OpKind::SoaVec(soa) => {
                use mires_jir_ssa::repr::SoaVecAction as A;
                if let A::AsSlice { vec } | A::AsMutSlice { vec } = soa.action {
                    match state.arena_refs.get(&vec) {
                        Some(&ar @ ArenaRef::Arena { .. }) => {
                            state.arena_refs.insert(res, ar);
                        }
                        Some(&ArenaRef::Field {
                            elem_def,
                            field,
                            handle,
                        }) => {
                            state.arena_refs.insert(
                                res,
                                ArenaRef::InnerVecSlice {
                                    elem_def,
                                    field,
                                    handle,
                                },
                            );
                        }
                        _ => {
                            if let Some(&rb) = state.ret_vec_bound_val.get(&vec) {
                                state.ret_vec_bound_val.insert(res, rb);
                            }
                        }
                    }
                }
            }
            OpKind::Call {
                callee,
                semantic,
                args,
                ..
            } => {
                let pcx = ArenaPropCx {
                    func,
                    table,
                    interns,
                    af,
                };
                self.propagate_call_arena_ref(&pcx, res, callee, semantic, args, state);
            }
            _ => {}
        }
    }

    fn propagate_borrow_view_ref(
        &self,
        table: &TypeTable,
        af: &ProgramBoundsFacts,
        res: ValueId,
        root: &Root,
        path: &[Proj],
        state: &mut ArenaOriginState,
    ) {
        match (root, path) {
            (Root::Cell(c), []) => {
                state.holder_ref.insert(res, HolderRoot::Cell(*c));
                if let Some(&def) = state.local_vec_cells.get(c) {
                    state.arena_refs.insert(
                        res,
                        ArenaRef::Arena {
                            elem_def: def,
                            handle: ArenaHandle::VecCell(*c),
                        },
                    );
                }
                if let Some(&rb) = state.ret_vec_bound_cell.get(c) {
                    state.ret_vec_bound_val.insert(res, rb);
                }
            }
            (Root::Cell(c), [Proj::Field { field, ty }]) => {
                if let Some(def) = vec_def(table, *ty) {
                    if af.arenas.contains_key(&def) {
                        state.arena_refs.insert(
                            res,
                            ArenaRef::Arena {
                                elem_def: def,
                                handle: ArenaHandle::HolderCell(*c, *field),
                            },
                        );
                    }
                }
            }
            (Root::Value(v), [] | [Proj::Deref]) => {
                if let Some(hr) = self.lookup_holder_ref_canon(state, *v) {
                    state.holder_ref.insert(res, hr);
                }
                if let Some(ar) = self.lookup_arena_ref_canon(state, *v) {
                    state.arena_refs.insert(res, ar);
                } else if let Some(rb) = self.lookup_ret_vec_bound_canon(state, *v) {
                    state.ret_vec_bound_val.insert(res, rb);
                }
            }
            (
                Root::Value(v),
                [Proj::Deref, Proj::Field { field, ty }] | [Proj::Field { field, ty }],
            ) => {
                if let Some(def) = vec_def(table, *ty) {
                    if af.arenas.contains_key(&def) {
                        if let Some(hr) = self.lookup_holder_ref_canon(state, *v) {
                            state.arena_refs.insert(
                                res,
                                ArenaRef::Arena {
                                    elem_def: def,
                                    handle: hr.arena_handle(*field),
                                },
                            );
                        }
                    }
                }
                if let Some(ArenaRef::Elem { elem_def, handle }) =
                    self.lookup_arena_ref_canon(state, *v)
                {
                    state.arena_refs.insert(
                        res,
                        ArenaRef::Field {
                            elem_def,
                            field: *field,
                            handle,
                        },
                    );
                }
            }
            (
                Root::Value(v),
                [Proj::Deref, Proj::Index(_)] | [Proj::Deref, Proj::ConstantIndex { .. }],
            ) => match self.lookup_arena_ref_canon(state, *v) {
                Some(ArenaRef::Arena { elem_def, handle }) => {
                    state
                        .arena_refs
                        .insert(res, ArenaRef::Elem { elem_def, handle });
                }
                Some(ArenaRef::InnerVecSlice {
                    elem_def,
                    field,
                    handle,
                }) => {
                    state.arena_refs.insert(
                        res,
                        ArenaRef::Field {
                            elem_def,
                            field,
                            handle,
                        },
                    );
                }
                _ => {
                    if let Some(rb) = self.lookup_ret_vec_bound_canon(state, *v) {
                        state.ret_vec_bound_elem_ref.insert(res, rb);
                    }
                }
            },
            (
                Root::Value(v),
                [Proj::Deref, Proj::Index(_), Proj::Field { field, .. }]
                | [Proj::Deref, Proj::ConstantIndex { .. }, Proj::Field { field, .. }],
            ) => {
                if let Some(ArenaRef::Arena { elem_def, handle }) =
                    self.lookup_arena_ref_canon(state, *v)
                {
                    state.arena_refs.insert(
                        res,
                        ArenaRef::Field {
                            elem_def,
                            field: *field,
                            handle,
                        },
                    );
                }
            }
            _ => {}
        }
    }

    fn propagate_field_arena_ref(
        &mut self,
        pcx: &ArenaPropCx<'_>,
        res_c: ValueId,
        base: ValueId,
        field: u32,
        state: &ArenaOriginState,
    ) {
        let bty = pcx.func.values[base].ty;
        if pcx.interns.is_some_and(|i| {
            is_direct_global_vec_ty(pcx.table, bty) && is_vec_len_field(pcx.table, i, bty, field)
        }) {
            if let Some(&ArenaRef::Arena { elem_def, handle }) = state.arena_refs.get(&base) {
                self.record_arena_len_handle(res_c, (elem_def, handle));
            }
        } else if let Some(&ArenaRef::Elem { elem_def, handle }) = state.arena_refs.get(&base) {
            if let Some(inv) = pcx.af.arenas.get(&elem_def) {
                if let Some(&fk) = inv.fields.get(&field) {
                    match fk {
                        ArenaFieldKind::AlwaysValid => {
                            self.arena_val_origin.insert(
                                res_c,
                                ArenaValOrigin {
                                    elem_def,
                                    handle,
                                    sentinel: None,
                                    source: ArenaIndexSource::Field(field),
                                },
                            );
                        }
                        ArenaFieldKind::ValidOrSentinel { sentinel } => {
                            self.arena_val_origin.insert(
                                res_c,
                                ArenaValOrigin {
                                    elem_def,
                                    handle,
                                    sentinel: Some(sentinel),
                                    source: ArenaIndexSource::Field(field),
                                },
                            );
                        }
                        ArenaFieldKind::VecOfValidIndices => {}
                    }
                }
            }
        }
    }

    fn propagate_deref_arena_ref(
        &mut self,
        af: &ProgramBoundsFacts,
        res: ValueId,
        res_c: ValueId,
        ptr: ValueId,
        state: &mut ArenaOriginState,
    ) {
        match state.arena_refs.get(&ptr) {
            Some(&ar @ ArenaRef::Elem { .. }) => {
                state.arena_refs.insert(res, ar);
            }
            Some(&ArenaRef::Field {
                elem_def,
                field,
                handle,
            }) => {
                if let Some(inv) = af.arenas.get(&elem_def) {
                    if let Some(&fk) = inv.fields.get(&field) {
                        let (sentinel, source) = match fk {
                            ArenaFieldKind::AlwaysValid => (None, ArenaIndexSource::Field(field)),
                            ArenaFieldKind::ValidOrSentinel { sentinel } => {
                                (Some(sentinel), ArenaIndexSource::Field(field))
                            }
                            ArenaFieldKind::VecOfValidIndices => {
                                (None, ArenaIndexSource::VecField(field))
                            }
                        };
                        self.arena_val_origin.insert(
                            res_c,
                            ArenaValOrigin {
                                elem_def,
                                handle,
                                sentinel,
                                source,
                            },
                        );
                    }
                }
            }
            _ => {
                if let Some(&(len_c, callee)) = state.ret_vec_bound_elem_ref.get(&ptr) {
                    self.ret_vec_elem_len.insert(res_c, (len_c, callee));
                }
            }
        }
    }

    fn propagate_call_arena_ref(
        &mut self,
        pcx: &ArenaPropCx<'_>,
        res: ValueId,
        callee: &RCallee,
        semantic: &CallSemantic,
        args: &[ValueId],
        state: &mut ArenaOriginState,
    ) {
        let res_c = self.canon(res);
        match semantic {
            CallSemantic::Standard(
                StandardOperation::VecAsSlice
                | StandardOperation::NativeVecAsSlice
                | StandardOperation::VecAsMutSlice
                | StandardOperation::NativeVecAsMutSlice,
            ) if !args.is_empty() => match state.arena_refs.get(&args[0]) {
                Some(&ar @ ArenaRef::Arena { .. }) => {
                    state.arena_refs.insert(res, ar);
                }
                Some(&ArenaRef::Field {
                    elem_def,
                    field,
                    handle,
                }) => {
                    state.arena_refs.insert(
                        res,
                        ArenaRef::InnerVecSlice {
                            elem_def,
                            field,
                            handle,
                        },
                    );
                }
                _ => {
                    if let Some(&rb) = state.ret_vec_bound_val.get(&args[0]) {
                        state.ret_vec_bound_val.insert(res, rb);
                    }
                }
            },
            CallSemantic::Standard(StandardOperation::VecLen) if !args.is_empty() => {
                if let Some(&ArenaRef::Arena { elem_def, handle }) = state.arena_refs.get(&args[0])
                {
                    self.record_arena_len_handle(res_c, (elem_def, handle));
                }
            }
            CallSemantic::Standard(
                StandardOperation::VecIndex | StandardOperation::VecIndexMut,
            ) if !args.is_empty() => match state.arena_refs.get(&args[0]) {
                Some(&ArenaRef::Arena { elem_def, handle }) => {
                    state
                        .arena_refs
                        .insert(res, ArenaRef::Elem { elem_def, handle });
                }
                Some(&ar @ ArenaRef::Field { .. }) => {
                    state.arena_refs.insert(res, ar);
                }
                _ => {
                    if let Some(&rb) = state.ret_vec_bound_val.get(&args[0]) {
                        state.ret_vec_bound_elem_ref.insert(res, rb);
                    }
                }
            },
            CallSemantic::Ordinary => {
                if let RCallee::Direct { item, .. } = callee {
                    self.propagate_ordinary_call_arena_ref(pcx, res, res_c, *item, args, state);
                }
            }
            _ => {}
        }
    }

    fn propagate_ordinary_call_arena_ref(
        &mut self,
        pcx: &ArenaPropCx<'_>,
        res: ValueId,
        res_c: ValueId,
        item: ItemId,
        args: &[ValueId],
        state: &mut ArenaOriginState,
    ) {
        let func = pcx.func;
        let af = pcx.af;
        if let Some(ret_idx) = af.return_arena_index.get(&item) {
            if let Some(&arg_a) = args.get(ret_idx.arena_param) {
                let matched_handle = match ret_idx.holder_field {
                    None => match state.arena_refs.get(&arg_a) {
                        Some(&ArenaRef::Arena { elem_def, handle })
                            if elem_def == ret_idx.elem_def =>
                        {
                            Some(handle)
                        }
                        _ => None,
                    },
                    Some(hf) => self
                        .lookup_holder_ref_canon(state, arg_a)
                        .map(|hr| hr.arena_handle(hf)),
                };
                if let Some(handle) = matched_handle {
                    self.arena_val_origin.insert(
                        res_c,
                        ArenaValOrigin {
                            elem_def: ret_idx.elem_def,
                            handle,
                            sentinel: ret_idx.sentinel,
                            source: ArenaIndexSource::CallReturn { callee: item },
                        },
                    );
                }
            }
        }
        if let Some(ret_eb) = af.return_vec_elem_bound.get(&item) {
            let ReturnVecElemBound::LtParamSliceLen { slice_param } = *ret_eb;
            if let Some(&sa) = args.get(slice_param) {
                let sa_c = self.canon(sa);
                if let Some(len_c) = self.find_slice_len_canon(func, sa_c) {
                    state.ret_vec_bound_val.insert(res, (len_c, item));
                    if let Some(&ArenaRef::Arena { elem_def, handle }) = state.arena_refs.get(&sa) {
                        self.record_arena_len_handle(len_c, (elem_def, handle));
                    }
                }
            }
        }
    }

    /// Propagates `arena_val_origin` across block parameters via a sound greatest fixpoint!
    /// Handles arbitrary loop-carried `if/else` merge cursors (e.g. `earcut_linked`,
    /// `eliminate_hole`, `split_earcut`, `filter_points_indexed`) where mutual cycles between
    /// header params and merge-block params would deadlock a naive least fixpoint.
    fn solve_arena_cursor_fixpoint(
        &mut self,
        func: &Func,
        incoming: &[Vec<(RBlockId, &[ValueId])>],
    ) {
        let term_ne: Vec<Vec<usize>> = (0..func.blocks.len())
            .map(|b| self.term_ne_facts(RBlockId(b as u32)))
            .collect();
        // Step A: Collect all distinct `(elem_def, handle)` pairs active in this function.
        let mut active_arenas: Vec<(DefinitionId, ArenaHandle)> = Vec::new();
        for orig in self.arena_val_origin.values() {
            let pair = (orig.elem_def, orig.handle);
            if !active_arenas.contains(&pair) {
                active_arenas.push(pair);
            }
        }
        // Step B: For each active `(elem_def, handle)`, run a greatest fixpoint over all unsigned
        // non-entry block parameters not already in `arena_val_origin`!
        let base_origins = self.arena_val_origin.clone();
        for (target_def, target_handle) in active_arenas {
            self.solve_arena_cursor_for_target(
                func,
                incoming,
                &term_ne,
                &base_origins,
                target_def,
                target_handle,
            );
        }
    }

    fn solve_arena_cursor_for_target(
        &mut self,
        func: &Func,
        incoming: &[Vec<(RBlockId, &[ValueId])>],
        term_ne: &[Vec<usize>],
        base_origins: &BTreeMap<ValueId, ArenaValOrigin>,
        target_def: DefinitionId,
        target_handle: ArenaHandle,
    ) {
        // Seed every unsigned non-entry block param not in `base_origins` optimistically as
        // `AlwaysValid` (`sentinel = None`), then iteratively weaken/remove any param whose
        // incoming edges aren't ALL valid for `(target_def, target_handle)`.
        let mut param_state: BTreeMap<ValueId, Option<u128>> = BTreeMap::new();
        let mut param_loc: Vec<(RBlockId, usize, ValueId, ValueId)> = Vec::new();
        for &b in &self.doms.rpo {
            if b.0 == 0 || incoming[b.0 as usize].is_empty() {
                continue;
            }
            for (pos, &param) in func.blocks[b].params.iter().enumerate() {
                if self.widths[param].is_none() {
                    continue;
                }
                let pc = self.canon(param);
                // Only true independent block-parameter representatives may enter the optimistic
                // greatest fixpoint. If `range/gvn` canonicalized `param` to a non-param value
                // (e.g. a `Const(c)` passed on every incoming edge), inserting `pc` here would
                // skip all incoming edges via `ac == pc` and poison `Const(c)` as `AlwaysValid`!
                if pc != param
                    || base_origins.contains_key(&pc)
                    || self.arena_val_origin.contains_key(&pc)
                {
                    continue;
                }
                param_state.insert(pc, None);
                param_loc.push((b, pos, param, pc));
            }
        }
        if param_state.is_empty() {
            return;
        }
        loop {
            let mut changed = false;
            for &(b, pos, _param, pc) in &param_loc {
                let Some(&cur_sent) = param_state.get(&pc) else {
                    continue;
                };
                let mut merged_sent = cur_sent;
                let mut ok = true;
                let mut saw_non_self = false;
                for (pred, args) in &incoming[b.0 as usize] {
                    let Some(&arg) = args.get(pos) else {
                        ok = false;
                        break;
                    };
                    let ac = self.canon(arg);
                    if ac == pc {
                        continue;
                    }
                    saw_non_self = true;
                    let edge_sent = if let Some(&orig) = base_origins.get(&ac) {
                        if orig.elem_def != target_def || orig.handle != target_handle {
                            ok = false;
                            break;
                        }
                        orig.sentinel.filter(|&s| {
                            !term_ne[pred.0 as usize].iter().any(|&ni| {
                                self.canon(self.ne_facts[ni].v) == ac && self.ne_facts[ni].c == s
                            })
                        })
                    } else if let Some(&ps) = param_state.get(&ac) {
                        ps.filter(|&s| {
                            !term_ne[pred.0 as usize].iter().any(|&ni| {
                                self.canon(self.ne_facts[ni].v) == ac && self.ne_facts[ni].c == s
                            })
                        })
                    } else if let Some(OpKind::Const(ConstTree::Scalar { bits, width })) =
                        self.def_kind(func, ac)
                    {
                        let max = self.widths[ac].map_or(u128::MAX, width_max);
                        Some(mask(*bits, width.bytes()).min(max))
                    } else {
                        ok = false;
                        break;
                    };
                    match (merged_sent, edge_sent) {
                        (_, None) => {}
                        (None, Some(s)) => merged_sent = Some(s),
                        (Some(x), Some(y)) if x == y => {}
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok || !saw_non_self {
                    param_state.remove(&pc);
                    changed = true;
                } else if merged_sent != cur_sent {
                    param_state.insert(pc, merged_sent);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // Also verify every surviving param is actually grounded (reachable from at least one
        // `base_origins` value — prevents pure constant cycles with no real arena origin!).
        let mut grounded: BTreeSet<ValueId> = base_origins
            .iter()
            .filter(|(_, o)| o.elem_def == target_def && o.handle == target_handle)
            .map(|(&k, _)| k)
            .collect();
        loop {
            let mut g_changed = false;
            for &(b, pos, _, pc) in &param_loc {
                if !param_state.contains_key(&pc) || grounded.contains(&pc) {
                    continue;
                }
                let has_grounded = incoming[b.0 as usize].iter().any(|(_, args)| {
                    args.get(pos)
                        .is_some_and(|&a| grounded.contains(&self.canon(a)))
                });
                if has_grounded && grounded.insert(pc) {
                    g_changed = true;
                }
            }
            if !g_changed {
                break;
            }
        }
        for &(_, _, param, pc) in &param_loc {
            if grounded.contains(&pc) {
                if let Some(&sent) = param_state.get(&pc) {
                    self.arena_val_origin.insert(
                        pc,
                        ArenaValOrigin {
                            elem_def: target_def,
                            handle: target_handle,
                            sentinel: sent,
                            source: ArenaIndexSource::BlockParam { param },
                        },
                    );
                }
            }
        }
    }

    fn find_slice_len_canon(&self, func: &Func, slice_canon: ValueId) -> Option<ValueId> {
        for b in &func.blocks {
            for op in b.all_ops() {
                let Some(res) = op.result else { continue };
                if let OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v,
                    ..
                } = op.kind
                {
                    if self.canon(v) == slice_canon {
                        return Some(self.canon(res));
                    }
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;

    use crate::analysis::arena::{
        ArenaFieldKind, ArenaInvariant, ParamArenaIndex, ReturnArenaIndex, ReturnVecElemBound,
    };
    use crate::jir::origin::{CallerLocation, OriginId};
    use crate::jir::repr::{BlockTarget, FuncBuilder, RAssertMessage, RTerm, SwitchCase};
    use crate::jir::semantic::{AbiSignature, BinaryOp, InlineHint, Signature};
    use crate::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta,
        TypeDescriptor,
    };
    use crate::opt::witness;
    use mires_object::index_vec::IndexVec;

    const O: OriginId = OriginId(0);
    const U32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const NODE: TypeId = TypeId(10);
    const OTHER_NODE: TypeId = TypeId(11);
    const VEC_U32: TypeId = TypeId(12);
    const REF_VEC_U32: TypeId = TypeId(13);
    const SLICE_U32: TypeId = TypeId(14);
    const REF_SLICE_U32: TypeId = TypeId(15);
    const REF_U32: TypeId = TypeId(16);
    const VEC_NODE: TypeId = TypeId(20);
    const REF_VEC_NODE: TypeId = TypeId(21);
    const SLICE_NODE: TypeId = TypeId(22);
    const REF_SLICE_NODE: TypeId = TypeId(23);
    const REF_NODE: TypeId = TypeId(24);
    const HOLDER: TypeId = TypeId(25);
    const REF_HOLDER: TypeId = TypeId(26);
    const VEC_OTHER: TypeId = TypeId(27);
    const REF_VEC_OTHER: TypeId = TypeId(28);

    const NODE_DEF: DefinitionId = DefinitionId {
        crate_id: 7,
        local_hash: 100,
    };
    const OTHER_DEF: DefinitionId = DefinitionId {
        crate_id: 7,
        local_hash: 101,
    };
    const HOLDER_DEF: DefinitionId = DefinitionId {
        crate_id: 7,
        local_hash: 102,
    };
    const VEC_DEF: DefinitionId = DefinitionId {
        crate_id: 1,
        local_hash: 200,
    };

    fn item_id(hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: hash,
            },
            instantiation: 0,
        }
    }

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts::plain(id)
    }

    fn arena_interns() -> Interns {
        let mut interns = Interns::new();
        let align4 = NonZeroU64::new(4).unwrap();
        let align8 = NonZeroU64::new(8).unwrap();
        let s_len = interns.intern_str("len");
        let s_buf = interns.intern_str("buf");
        let s_prev = interns.intern_str("prev");
        let s_next = interns.intern_str("next");
        let s_children = interns.intern_str("children");
        let s_nodes = interns.intern_str("nodes");
        let s_vec = interns.intern_str("Vec");
        let s_node = interns.intern_str("Node");
        let s_other = interns.intern_str("OtherNode");
        let s_holder = interns.intern_str("Holder");

        let mut u32_js = base_js(U32);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: u32_js,
        });
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: base_js(BOOL),
        });

        let make_vec = |id: TypeId, elem: TypeId| {
            let fields = vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_buf),
                    ty: U32,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_len),
                    ty: U32,
                    offset: 4,
                },
            ];
            let mut js = base_js(id);
            js.is_indirect = true;
            js.needs_clone = true;
            let meta = StructMeta {
                candidate: StructCandidate::Vec(HeapAllocator::Global),
                ..StructMeta::default()
            };
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: VEC_DEF,
                    args: vec![elem],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_vec,
                        fields: IndexVec::from(fields),
                        meta,
                    },
                },
                layout: LayoutFacts::sized(8, align4),
                js,
            }
        };
        interns.intern_type(make_vec(VEC_U32, U32));

        let node_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(s_prev),
                ty: U32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_next),
                ty: U32,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_children),
                ty: VEC_U32,
                offset: 8,
            },
        ];
        let mut node_js = base_js(NODE);
        node_js.is_indirect = true;
        node_js.needs_clone = true;
        interns.intern_type(TypeDescriptor {
            id: NODE,
            name: None,
            kind: TypeKind::Adt {
                def: NODE_DEF,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(node_fields),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align4),
            js: node_js,
        });

        let other_fields = vec![FieldDescriptor {
            key: FieldKey::Name(s_prev),
            ty: U32,
            offset: 0,
        }];
        let mut other_js = base_js(OTHER_NODE);
        other_js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id: OTHER_NODE,
            name: None,
            kind: TypeKind::Adt {
                def: OTHER_DEF,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_other,
                    fields: IndexVec::from(other_fields),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: other_js,
        });

        interns.intern_type(make_vec(VEC_NODE, NODE));
        interns.intern_type(make_vec(VEC_OTHER, OTHER_NODE));

        let holder_fields = vec![FieldDescriptor {
            key: FieldKey::Name(s_nodes),
            ty: VEC_NODE,
            offset: 0,
        }];
        let mut holder_js = base_js(HOLDER);
        holder_js.is_indirect = true;
        holder_js.needs_clone = true;
        interns.intern_type(TypeDescriptor {
            id: HOLDER,
            name: None,
            kind: TypeKind::Adt {
                def: HOLDER_DEF,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_holder,
                    fields: IndexVec::from(holder_fields),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: holder_js,
        });

        for (id, elem) in [(SLICE_U32, U32), (SLICE_NODE, NODE)] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Slice(elem),
                layout: LayoutFacts::default(),
                js: base_js(id),
            });
        }

        for (id, pointee, form) in [
            (REF_VEC_U32, VEC_U32, PointerForm::Thin),
            (REF_SLICE_U32, SLICE_U32, PointerForm::FatSlice),
            (REF_U32, U32, PointerForm::Slot),
            (REF_VEC_NODE, VEC_NODE, PointerForm::Thin),
            (REF_SLICE_NODE, SLICE_NODE, PointerForm::FatSlice),
            (REF_NODE, NODE, PointerForm::Thin),
            (REF_HOLDER, HOLDER, PointerForm::Thin),
            (REF_VEC_OTHER, VEC_OTHER, PointerForm::Thin),
        ] {
            let mut js = base_js(id);
            js.shape = JsShape::Pointer(form);
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference {
                    pointee,
                    mutable: false,
                },
                layout: LayoutFacts::sized(
                    if form == PointerForm::FatSlice { 16 } else { 8 },
                    align8,
                ),
                js,
            });
        }
        interns
    }

    fn base_arena_facts() -> ProgramBoundsFacts {
        let mut facts = ProgramBoundsFacts::default();
        let mut fields = BTreeMap::new();
        fields.insert(0, ArenaFieldKind::AlwaysValid);
        fields.insert(
            1,
            ArenaFieldKind::ValidOrSentinel {
                sentinel: u32::MAX as u128,
            },
        );
        fields.insert(2, ArenaFieldKind::VecOfValidIndices);
        facts.arenas.insert(
            NODE_DEF,
            ArenaInvariant {
                elem_def: NODE_DEF,
                fields,
                holder_fields: BTreeSet::from([(HOLDER_DEF, 0)]),
            },
        );
        facts
    }

    fn mk_builder(id: ItemId, args: Vec<TypeId>, result: TypeId) -> FuncBuilder {
        FuncBuilder::new(
            id,
            Signature {
                abi: AbiSignature {
                    parameters: args.len() as u16,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: args,
                result,
            },
        )
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds end-to-end JIR fixture exercising holder, local Vec, inner Vec, and call-return origins"
    )]
    fn arena_origins_propagates_holder_local_vec_inner_vec_and_call_returns() {
        let mut interns = arena_interns();
        let s_as_slice = interns.intern_str("vec_as_slice");
        let s_vec_len = interns.intern_str("vec_len");
        let s_vec_index = interns.intern_str("vec_index");
        let s_create_direct = interns.intern_str("create_node_direct");
        let s_create_holder = interns.intern_str("create_node_holder");
        let s_create_mismatch = interns.intern_str("create_node_mismatch");

        let fn_item = item_id(1);
        let id_create_direct = item_id(2);
        let id_create_holder = item_id(3);
        let id_create_mismatch = item_id(4);

        let mut facts = base_arena_facts();
        facts.param_arena_indices.insert(
            fn_item,
            vec![
                ParamArenaIndex {
                    idx_param: 2,
                    arena_param: 0,
                    holder_field: None,
                    elem_def: NODE_DEF,
                    sentinel: None,
                },
                ParamArenaIndex {
                    idx_param: 3,
                    arena_param: 1,
                    holder_field: Some(0),
                    elem_def: NODE_DEF,
                    sentinel: Some(u32::MAX as u128),
                },
            ],
        );
        facts.return_arena_index.insert(
            id_create_direct,
            ReturnArenaIndex {
                arena_param: 0,
                holder_field: None,
                elem_def: NODE_DEF,
                sentinel: None,
            },
        );
        facts.return_arena_index.insert(
            id_create_holder,
            ReturnArenaIndex {
                arena_param: 0,
                holder_field: Some(0),
                elem_def: NODE_DEF,
                sentinel: Some(u32::MAX as u128),
            },
        );
        facts.return_arena_index.insert(
            id_create_mismatch,
            ReturnArenaIndex {
                arena_param: 0,
                holder_field: None,
                elem_def: OTHER_DEF,
                sentinel: None,
            },
        );

        let mut b = mk_builder(
            fn_item,
            vec![REF_VEC_NODE, REF_HOLDER, U32, U32, REF_VEC_OTHER],
            U32,
        );
        let entry = FuncBuilder::ENTRY;
        let vec_param = b.param(REF_VEC_NODE, O);
        let holder_param = b.param(REF_HOLDER, O);
        let idx_direct = b.param(U32, O);
        let idx_holder = b.param(U32, O);
        let other_vec = b.param(REF_VEC_OTHER, O);

        // Local Vec<Node> cell & local Holder cell.
        let local_vec_cell = b.cell(VEC_NODE, false, O);
        let local_holder_cell = b.cell(HOLDER, false, O);

        // 1. Local Vec cell: CellLoad + Field(len) + BorrowView(Cell, []) + VecLen + VecAsSlice.
        let loaded_vec = b.op(entry, OpKind::CellLoad(local_vec_cell), VEC_NODE, O);
        let field_len = b.op(
            entry,
            OpKind::Field {
                base: loaded_vec,
                variant: None,
                field: 1,
            },
            U32,
            O,
        );
        let ref_local_vec = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(local_vec_cell),
                path: Vec::new(),
                mutable: false,
            },
            REF_VEC_NODE,
            O,
        );
        let local_vec_len = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(50),
                    link_name: s_vec_len,
                },
                args: vec![ref_local_vec],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );

        // 2. Local Holder cell: direct `[Proj::Field]` AND `BorrowView(Cell, [])` -> `Copy` ->
        //    `Cast(Subtype)` -> `BorrowView(val, [Deref, Field])`.
        let holder_cell_nodes = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(local_holder_cell),
                path: vec![Proj::Field {
                    field: 0,
                    ty: VEC_NODE,
                }],
                mutable: false,
            },
            REF_VEC_NODE,
            O,
        );
        let holder_cell_len = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(51),
                    link_name: s_vec_len,
                },
                args: vec![holder_cell_nodes],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );
        let holder_cell_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(local_holder_cell),
                path: Vec::new(),
                mutable: false,
            },
            REF_HOLDER,
            O,
        );
        let holder_cell_copy = b.op(entry, OpKind::Copy(holder_cell_ref), REF_HOLDER, O);
        let holder_cell_cast = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: holder_cell_copy,
                from: REF_HOLDER,
                to: REF_HOLDER,
            },
            REF_HOLDER,
            O,
        );
        let holder_cell_ret_idx = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_create_holder,
                    link_name: s_create_holder,
                },
                args: vec![holder_cell_cast],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );

        // 3. Param holder -> reborrow -> field -> VecAsSlice -> PtrMetadata -> VecIndex ->
        //    Deref(Elem) -> Field(0: AlwaysValid, 1: ValidOrSentinel, 2: VecOfValidIndices) AND
        //    BorrowView(Elem, [Deref, Field(2)]) -> VecAsSlice (InnerVecSlice) ->
        //    BorrowView(InnerVecSlice, [Deref, Index]) -> Deref -> VecField origin!
        let holder_reborrow = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(holder_param),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_HOLDER,
            O,
        );
        let param_holder_nodes = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(holder_reborrow),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: VEC_NODE,
                    },
                ],
                mutable: false,
            },
            REF_VEC_NODE,
            O,
        );
        let param_holder_slice = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(52),
                    link_name: s_as_slice,
                },
                args: vec![param_holder_nodes],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Standard(StandardOperation::VecAsSlice),
            },
            REF_SLICE_NODE,
            O,
        );
        let slice_len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: param_holder_slice,
                ty: REF_SLICE_NODE,
            },
            U32,
            O,
        );
        let elem_ref = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(53),
                    link_name: s_vec_index,
                },
                args: vec![param_holder_nodes, idx_holder],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Standard(StandardOperation::VecIndex),
            },
            REF_NODE,
            O,
        );
        let elem_val = b.op(entry, OpKind::Deref(elem_ref), NODE, O);
        let f_prev = b.op(
            entry,
            OpKind::Field {
                base: elem_val,
                variant: None,
                field: 0,
            },
            U32,
            O,
        );
        let f_next = b.op(
            entry,
            OpKind::Field {
                base: elem_val,
                variant: None,
                field: 1,
            },
            U32,
            O,
        );
        let _f_children_direct = b.op(
            entry,
            OpKind::Field {
                base: elem_val,
                variant: None,
                field: 2,
            },
            VEC_U32,
            O,
        );
        let children_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(elem_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 2,
                        ty: VEC_U32,
                    },
                ],
                mutable: false,
            },
            REF_VEC_U32,
            O,
        );
        let children_slice = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(54),
                    link_name: s_as_slice,
                },
                args: vec![children_ref],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Standard(StandardOperation::VecAsSlice),
            },
            REF_SLICE_U32,
            O,
        );
        // Cast(Subtype) on InnerVecSlice must NOT propagate InnerVecSlice.
        let _children_slice_cast = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: children_slice,
                from: REF_SLICE_U32,
                to: REF_SLICE_U32,
            },
            REF_SLICE_U32,
            O,
        );
        let child_idx_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(children_slice),
                path: vec![Proj::Deref, Proj::Index(idx_direct)],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let child_idx_val = b.op(entry, OpKind::Deref(child_idx_ref), U32, O);
        // Also VecIndex directly on `children_ref` (ArenaRef::Field -> ArenaRef::Field) + Deref.
        let child_via_vec_index = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(55),
                    link_name: s_vec_index,
                },
                args: vec![children_ref, idx_direct],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Standard(StandardOperation::VecIndex),
            },
            REF_U32,
            O,
        );
        let child_idx_val2 = b.op(entry, OpKind::Deref(child_via_vec_index), U32, O);

        // 4. Direct slice indexing `[Deref, Index, Field]` and `[Deref, ConstantIndex]` + Deref.
        let direct_slice = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(56),
                    link_name: s_as_slice,
                },
                args: vec![vec_param],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Standard(StandardOperation::VecAsSlice),
            },
            REF_SLICE_NODE,
            O,
        );
        let direct_prev_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(direct_slice),
                path: vec![
                    Proj::Deref,
                    Proj::Index(idx_direct),
                    Proj::Field { field: 0, ty: U32 },
                ],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let direct_prev = b.op(entry, OpKind::Deref(direct_prev_ref), U32, O);
        let direct_const_elem = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(direct_slice),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 1,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_NODE,
            O,
        );
        let direct_next_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(direct_const_elem),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let direct_next = b.op(entry, OpKind::Deref(direct_next_ref), U32, O);

        // 5. ReturnArenaIndex calls: valid direct vs mismatched elem_def (fail closed).
        let ret_direct = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_create_direct,
                    link_name: s_create_direct,
                },
                args: vec![vec_param],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );
        let ret_mismatch = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_create_mismatch,
                    link_name: s_create_mismatch,
                },
                args: vec![vec_param],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );
        let _other_unused = other_vec;

        let sum = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: child_idx_val,
                r: child_idx_val2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));
        let func = b.finish();

        // Empty facts fast-exits cleanly.
        let empty = ProgramBoundsFacts::default();
        let a_empty = Analysis::of(
            &func,
            &interns.types,
            Some(&interns),
            Some(&empty),
            None,
            true,
        );
        assert!(a_empty.arena_val_origin.is_empty());
        assert!(a_empty.arena_len_handle.is_empty());

        let analysis = Analysis::of(
            &func,
            &interns.types,
            Some(&interns),
            Some(&facts),
            None,
            true,
        );
        // Check recorded lengths for local Vec cell, local Holder cell, and ParamHolder slice.
        assert!(analysis.arena_len_handle[&analysis.canon(field_len)]
            .contains(&(NODE_DEF, ArenaHandle::VecCell(local_vec_cell))));
        assert!(analysis.arena_len_handle[&analysis.canon(local_vec_len)]
            .contains(&(NODE_DEF, ArenaHandle::VecCell(local_vec_cell))));
        assert!(analysis.arena_len_handle[&analysis.canon(holder_cell_len)]
            .contains(&(NODE_DEF, ArenaHandle::HolderCell(local_holder_cell, 0))));
        assert!(analysis.arena_len_handle[&analysis.canon(slice_len)]
            .contains(&(NODE_DEF, ArenaHandle::ParamHolder(1, 0))));

        // Check ParamArenaIndex seeds.
        assert_eq!(
            analysis.arena_val_origin[&analysis.canon(idx_direct)].handle,
            ArenaHandle::Param(0)
        );
        assert_eq!(
            analysis.arena_val_origin[&analysis.canon(idx_holder)].handle,
            ArenaHandle::ParamHolder(1, 0)
        );
        assert_eq!(
            analysis.arena_val_origin[&analysis.canon(idx_holder)].sentinel,
            Some(u32::MAX as u128)
        );

        // Check Field / Deref / VecField origins.
        assert_eq!(
            analysis.arena_val_origin[&analysis.canon(f_prev)].sentinel,
            None
        );
        assert_eq!(
            analysis.arena_val_origin[&analysis.canon(f_next)].sentinel,
            Some(u32::MAX as u128)
        );
        assert_eq!(
            analysis.arena_val_origin[&analysis.canon(child_idx_val)].source,
            ArenaIndexSource::VecField(2)
        );
        assert_eq!(
            analysis.arena_val_origin[&analysis.canon(child_idx_val2)].source,
            ArenaIndexSource::VecField(2)
        );
        assert_eq!(
            analysis.arena_val_origin[&analysis.canon(direct_prev)].handle,
            ArenaHandle::Param(0)
        );
        assert_eq!(
            analysis.arena_val_origin[&analysis.canon(direct_next)].sentinel,
            Some(u32::MAX as u128)
        );

        // Check ReturnArenaIndex: direct & holder succeed; mismatched elem_def fails closed.
        assert_eq!(
            analysis.arena_val_origin[&analysis.canon(ret_direct)].source,
            ArenaIndexSource::CallReturn {
                callee: id_create_direct
            }
        );
        assert_eq!(
            analysis.arena_val_origin[&analysis.canon(holder_cell_ret_idx)].handle,
            ArenaHandle::HolderCell(local_holder_cell, 0)
        );
        assert!(
            !analysis
                .arena_val_origin
                .contains_key(&analysis.canon(ret_mismatch)),
            "mismatched ReturnArenaIndex elem_def must fail closed"
        );
    }

    #[test]
    fn return_vec_elem_bound_propagates_through_cell_casts_slice_and_index() {
        let mut interns = arena_interns();
        let s_walk = interns.intern_str("walk_indices");
        let s_as_slice = interns.intern_str("vec_as_slice");
        let s_vec_index = interns.intern_str("vec_index");
        let walk_item = item_id(60);

        let mut facts = base_arena_facts();
        facts.return_vec_elem_bound.insert(
            walk_item,
            ReturnVecElemBound::LtParamSliceLen { slice_param: 0 },
        );

        let mut b = mk_builder(item_id(61), vec![REF_SLICE_NODE, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let slice = b.param(REF_SLICE_NODE, O);
        let idx = b.param(U32, O);
        let slice_len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE_NODE,
            },
            U32,
            O,
        );
        let vec_val = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: walk_item,
                    link_name: s_walk,
                },
                args: vec![slice],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Ordinary,
            },
            VEC_U32,
            O,
        );
        let vec_copy = b.op(entry, OpKind::Copy(vec_val), VEC_U32, O);
        let vec_cast = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: vec_copy,
                from: VEC_U32,
                to: VEC_U32,
            },
            VEC_U32,
            O,
        );
        let c = b.cell(VEC_U32, false, O);
        b.effect(entry, OpKind::CellAlloc(c), O);
        b.effect(
            entry,
            OpKind::CellStore {
                cell: c,
                v: vec_cast,
            },
            O,
        );

        // Path A: CellLoad -> BorrowView(Value, []) -> VecIndex -> Copy -> Deref.
        let loaded = b.op(entry, OpKind::CellLoad(c), VEC_U32, O);
        let loaded_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(loaded),
                path: Vec::new(),
                mutable: false,
            },
            REF_VEC_U32,
            O,
        );
        let elem_ref_a = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(62),
                    link_name: s_vec_index,
                },
                args: vec![loaded_ref, idx],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Standard(StandardOperation::VecIndex),
            },
            REF_U32,
            O,
        );
        let elem_ref_a_copy = b.op(entry, OpKind::Copy(elem_ref_a), REF_U32, O);
        let val_a = b.op(entry, OpKind::Deref(elem_ref_a_copy), U32, O);

        // Path B: BorrowView(Cell, []) -> VecAsSlice -> BorrowView(slice, [Deref, Index]) -> Deref.
        let cell_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(c),
                path: Vec::new(),
                mutable: false,
            },
            REF_VEC_U32,
            O,
        );
        let elem_slice = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(63),
                    link_name: s_as_slice,
                },
                args: vec![cell_ref],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Standard(StandardOperation::VecAsSlice),
            },
            REF_SLICE_U32,
            O,
        );
        let elem_ref_b = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(elem_slice),
                path: vec![Proj::Deref, Proj::Index(idx)],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let val_b = b.op(entry, OpKind::Deref(elem_ref_b), U32, O);

        let sum = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: val_a,
                r: val_b,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));
        let func = b.finish();

        let analysis = Analysis::of(
            &func,
            &interns.types,
            Some(&interns),
            Some(&facts),
            None,
            true,
        );
        let len_c = analysis.canon(slice_len);
        assert_eq!(
            analysis.ret_vec_elem_len.get(&analysis.canon(val_a)),
            Some(&(len_c, walk_item))
        );
        assert_eq!(
            analysis.ret_vec_elem_len.get(&analysis.canon(val_b)),
            Some(&(len_c, walk_item))
        );
        assert!(analysis.arena_len_handle[&len_c].contains(&(NODE_DEF, ArenaHandle::Param(0))));
    }

    #[test]
    fn arena_cursor_fixpoint_solves_mutually_recursive_loop_and_fails_closed_on_conflicts() {
        let interns = arena_interns();
        let fn_item = item_id(70);
        let mut facts = base_arena_facts();
        facts.param_arena_indices.insert(
            fn_item,
            vec![ParamArenaIndex {
                idx_param: 2,
                arena_param: 0,
                holder_field: None,
                elem_def: NODE_DEF,
                sentinel: Some(u32::MAX as u128),
            }],
        );

        // CFG with:
        // - `header(cur, arena_phi, const_cycle, conflict_phi, unknown_phi)`:
        //   * `cur` starts from `init_cur` (sentinel = u32::MAX), checks `cur != u32::MAX`,
        //     reads `slice[cur].prev` (AlwaysValid) in `then_bb` and `slice[cur].next`
        //     (ValidOrSentinel u32::MAX) or const `u32::MAX` in `else_bb`, merges into
        //     `merge(next_cur)`, and loops back to `header`.
        //   * `arena_phi` propagates `ArenaRef::Arena` across a block param + backedge.
        //   * `const_cycle` is a pure constant `0` cycle (ungrounded -> must fail closed).
        //   * `conflict_phi` mixes `init_cur` (sentinel u32::MAX) with const `0` (different sentinel -> fail closed).
        //   * `unknown_phi` mixes `init_cur` with uncertified `raw_u` (fail closed).
        let mut b = mk_builder(fn_item, vec![REF_SLICE_NODE, BOOL, U32, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let slice = b.param(REF_SLICE_NODE, O);
        let flag = b.param(BOOL, O);
        let init_cur = b.param(U32, O);
        let raw_u = b.param(U32, O);

        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE_NODE,
            },
            U32,
            O,
        );
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let sent_max = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: u32::MAX as u128,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );

        let header = b.block();
        let body = b.block();
        let then_bb = b.block();
        let else_bb = b.block();
        let merge = b.block();
        let exit = b.block();

        let cur = b.block_param(header, U32, O);
        let arena_phi = b.block_param(header, REF_SLICE_NODE, O);
        let const_cycle = b.block_param(header, U32, O);
        let conflict_phi = b.block_param(header, U32, O);
        let unknown_phi = b.block_param(header, U32, O);

        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(
                header,
                vec![init_cur, slice, zero, init_cur, init_cur],
            )),
        );

        let is_valid = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Ne,
                l: cur,
                r: sent_max,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: is_valid,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );

        // Bounds check on `cur < len` inside `body` (proven by MonotoneArena + sentinel guard!).
        let cur_lt_len = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: cur,
                r: len,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.effect(
            body,
            OpKind::Assert {
                cond: cur_lt_len,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    index: cur,
                    length: len,
                },
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        b.terminate(
            body,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, then_bb)],
                default: BlockTarget::bare(else_bb),
            },
        );

        // `then_bb`: loads `arena_phi[cur].prev` (AlwaysValid).
        let prev_ref = b.op(
            then_bb,
            OpKind::BorrowView {
                root: Root::Value(arena_phi),
                path: vec![
                    Proj::Deref,
                    Proj::Index(cur),
                    Proj::Field { field: 0, ty: U32 },
                ],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let prev_val = b.op(then_bb, OpKind::Deref(prev_ref), U32, O);
        b.terminate(
            then_bb,
            RTerm::Goto(BlockTarget::new(merge, vec![prev_val])),
        );

        // `else_bb`: passes constant sentinel `u32::MAX` (matching sentinel).
        b.terminate(
            else_bb,
            RTerm::Goto(BlockTarget::new(merge, vec![sent_max])),
        );

        let next_cur = b.block_param(merge, U32, O);
        b.terminate(
            merge,
            RTerm::Goto(BlockTarget::new(
                header,
                vec![next_cur, arena_phi, zero, zero, raw_u],
            )),
        );
        b.terminate(exit, RTerm::Return(Some(cur)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-range verifies");

        let analysis = Analysis::of(
            &func,
            &interns.types,
            Some(&interns),
            Some(&facts),
            None,
            true,
        );
        // `cur` and `next_cur` solve to `BlockParam` origins with sentinel `u32::MAX`.
        assert_eq!(
            analysis
                .arena_val_origin
                .get(&analysis.canon(cur))
                .map(|o| (o.sentinel, o.source)),
            Some((
                Some(u32::MAX as u128),
                ArenaIndexSource::BlockParam { param: cur }
            ))
        );
        assert_eq!(
            analysis
                .arena_val_origin
                .get(&analysis.canon(next_cur))
                .map(|o| (o.sentinel, o.source)),
            Some((
                Some(u32::MAX as u128),
                ArenaIndexSource::BlockParam { param: next_cur }
            ))
        );
        // Fail-closed checks: ungrounded constant cycle, conflicting sentinels, and unknown arg.
        assert!(!analysis
            .arena_val_origin
            .contains_key(&analysis.canon(const_cycle)));
        assert_eq!(
            analysis
                .arena_val_origin
                .get(&analysis.canon(conflict_phi))
                .map(|o| (o.sentinel, o.source)),
            None,
            "conflicting sentinel phi (u32::MAX vs 0) must fail closed"
        );
        assert!(!analysis
            .arena_val_origin
            .contains_key(&analysis.canon(unknown_phi)));

        // End-to-end range pass eliminates the bounds check and produces valid witnesses.
        let mut witnesses = witness::WitnessBatch::new();
        let stats = super::super::run_with_interns_and_facts(
            &mut func,
            &interns.types,
            &interns,
            Some(&facts),
            &mut witnesses,
        );
        assert_eq!(
            stats.asserts_removed, 1,
            "MonotoneArena cursor bounds check must be eliminated"
        );
        witnesses
            .check_with_interns(&func, &interns.types, Some(&interns), Some(&facts))
            .expect("MonotoneArena cursor witnesses must verify");
    }

    #[test]
    fn holder_and_arena_block_param_merges_reject_conflicting_roots() {
        let interns = arena_interns();
        let facts = base_arena_facts();
        let mut b = mk_builder(
            item_id(80),
            vec![BOOL, REF_HOLDER, REF_HOLDER, REF_SLICE_NODE, REF_SLICE_NODE],
            U32,
        );
        let entry = FuncBuilder::ENTRY;
        let flag = b.param(BOOL, O);
        let h0 = b.param(REF_HOLDER, O);
        let h1 = b.param(REF_HOLDER, O);
        let s0 = b.param(REF_SLICE_NODE, O);
        let s1 = b.param(REF_SLICE_NODE, O);

        let left = b.block();
        let right = b.block();
        let join = b.block();
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, left)],
                default: BlockTarget::bare(right),
            },
        );
        b.terminate(
            left,
            RTerm::Goto(BlockTarget::new(join, vec![h0, h0, s0, s0])),
        );
        b.terminate(
            right,
            RTerm::Goto(BlockTarget::new(join, vec![h0, h1, s0, s1])),
        );

        let h_same = b.block_param(join, REF_HOLDER, O);
        let h_diff = b.block_param(join, REF_HOLDER, O);
        let s_same = b.block_param(join, REF_SLICE_NODE, O);
        let s_diff = b.block_param(join, REF_SLICE_NODE, O);

        let len_same = b.op(
            join,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s_same,
                ty: REF_SLICE_NODE,
            },
            U32,
            O,
        );
        let len_diff = b.op(
            join,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s_diff,
                ty: REF_SLICE_NODE,
            },
            U32,
            O,
        );
        let h_same_nodes = b.op(
            join,
            OpKind::BorrowView {
                root: Root::Value(h_same),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: VEC_NODE,
                    },
                ],
                mutable: false,
            },
            REF_VEC_NODE,
            O,
        );
        let h_diff_nodes = b.op(
            join,
            OpKind::BorrowView {
                root: Root::Value(h_diff),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: VEC_NODE,
                    },
                ],
                mutable: false,
            },
            REF_VEC_NODE,
            O,
        );
        let h_same_len = b.op(
            join,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![h_same_nodes],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );
        let h_diff_len = b.op(
            join,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![h_diff_nodes],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );
        let sum = b.op(
            join,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: len_same,
                r: len_diff,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(join, RTerm::Return(Some(sum)));
        let func = b.finish();

        let analysis = Analysis::of(
            &func,
            &interns.types,
            Some(&interns),
            Some(&facts),
            None,
            true,
        );
        // Same-handle merges succeed; conflicting-handle merges fail closed!
        assert!(analysis
            .arena_len_handle
            .contains_key(&analysis.canon(len_same)));
        assert!(!analysis
            .arena_len_handle
            .contains_key(&analysis.canon(len_diff)));
        assert!(analysis
            .arena_len_handle
            .contains_key(&analysis.canon(h_same_len)));
        assert!(!analysis
            .arena_len_handle
            .contains_key(&analysis.canon(h_diff_len)));
    }

    #[test]
    fn constant_canonicalized_block_param_does_not_poison_const_as_always_valid_arena_index() {
        // Soundness regression: if a loop block param `k` receives `Const(9999)` on every edge,
        // `range/gvn` canonicalizes `k` to `Const(9999)`. `solve_arena_cursor_for_target` must
        // NEVER seed `Const(9999)` into `param_state` as `AlwaysValid`, or a sibling cursor
        // merging `init_cur` (AlwaysValid) with `Const(9999)` would elide `assert!(idx < len)`!
        let interns = arena_interns();
        let fn_item = item_id(81);
        let mut facts = base_arena_facts();
        facts.param_arena_indices.insert(
            fn_item,
            vec![ParamArenaIndex {
                idx_param: 1,
                arena_param: 0,
                holder_field: None,
                elem_def: NODE_DEF,
                sentinel: None,
            }],
        );

        let mut b = mk_builder(fn_item, vec![REF_SLICE_NODE, U32, BOOL], U32);
        let entry = FuncBuilder::ENTRY;
        let slice = b.param(REF_SLICE_NODE, O);
        let init_idx = b.param(U32, O);
        let flag = b.param(BOOL, O);
        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE_NODE,
            },
            U32,
            O,
        );
        let oob_const = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 9999,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );

        let header = b.block();
        let exit = b.block();
        let const_phi = b.block_param(header, U32, O);
        let mixed_idx = b.block_param(header, U32, O);
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(header, vec![oob_const, init_idx])),
        );

        let lt = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: mixed_idx,
                r: len,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.effect(
            header,
            OpKind::Assert {
                cond: lt,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    index: mixed_idx,
                    length: len,
                },
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(
                    1,
                    BlockTarget::new(header, vec![oob_const, oob_const]),
                )],
                default: BlockTarget::bare(exit),
            },
        );
        b.terminate(exit, RTerm::Return(Some(const_phi)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-range verifies");

        let mut witnesses = witness::WitnessBatch::new();
        let stats = super::super::run_with_interns_and_facts(
            &mut func,
            &interns.types,
            &interns,
            Some(&facts),
            &mut witnesses,
        );
        assert_eq!(
            stats.asserts_removed, 0,
            "bounds check on mixed_idx (init_idx | 9999) MUST NOT be elided without a != 9999 guard"
        );
    }
}
