//! Stateful three-state SSA worklist collector (`AddrFreeDepCollector`) and
//! `core::fmt::rt::ArgumentType::Placeholder` formatter-sink verifier.

use std::collections::BTreeSet;

use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, Proj, RCallee, Root, ValueId};
use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, DropGlue, HostPayload, UnaryOp,
};
use mires_object::jir::types::{TypeId, TypeKind, TypeTable};

use crate::item::JsName;
use crate::lower::js::value;

use super::std_op::{
    host_intrinsic_addr_free_arg_mode, is_ever_intercepted_std_op, std_op_addr_free_arg_mode,
    std_op_deep_param0_addr_mode,
};
use super::types::{
    aggregate_track_state, collect_wrapper_peel_uses, is_addr_free_intrinsic,
    is_addr_free_same_raw_ptr_cast, is_array_to_slice_coercion, is_core_fmt_placeholder,
    is_raw_ptr_or_non_null, is_ref_or_raw_ptr, is_select_unpredictable_branch,
    is_shared_dyn_ref_ty, projected_place_ty, resolve_formatter_fn_name, same_repr_pointee,
    shared_dyn_unsize_target, single_field_ref_to_raw_wrapper, ty_may_contain_ptr, AddrTrackState,
    CellDropRef, FuncAddrAux,
};
use super::{AddrFreeUnsizeDep, StdOpArgAddrMode, DEEP_PARAM0_SLOT};
use crate::analysis::heap::boxes::{
    canonicalize_field_ref_deps, path_uses_value, target_is_dynamic, FieldRefCallDep, FieldRefUse,
    FnRefUses,
};

const MAX_SPECULATIVE_CALL_DEPTH: u8 = 4;

/// Shared per-function immutable context for address-free dependency collection.
#[derive(Clone, Copy)]
pub(super) struct AddrFreeEnv<'a> {
    pub(super) uses: &'a FnRefUses<'a>,
    pub(super) aux: &'a FuncAddrAux<'a>,
    pub(super) func: &'a Func,
    pub(super) table: &'a TypeTable,
    pub(super) interns: &'a Interns,
    pub(super) std_crate_ids: &'a BTreeSet<u64>,
}

/// Public entry point for `ptr_to_int.rs::view_may_observe_addr` to verify that an erased
/// pointer `start` flows solely into `core::fmt::rt::ArgumentType::Placeholder` with concrete
/// formatter functions, returning all formatter link names on success.
pub(crate) fn collect_fmt_placeholder_formatters_for_val(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    std_crate_ids: &BTreeSet<u64>,
    start: ValueId,
    out_callees: &mut Vec<JsName>,
) -> bool {
    if std_crate_ids.is_empty() {
        return false;
    }
    let uses = FnRefUses::build(func);
    let aux = FuncAddrAux::build(func, table);
    let env = AddrFreeEnv {
        uses: &uses,
        aux: &aux,
        func,
        table,
        interns,
        std_crate_ids,
    };
    env.collect_fmt_placeholder_formatters(start, out_callees)
}

impl<'a> AddrFreeEnv<'a> {
    /// Verifies `start` (an erased raw pointer / `NonNull<Opaque>` derived from `&T`) flows solely
    /// into `core::fmt::rt::ArgumentType::Placeholder { value, formatter }` with concrete `FnDef`
    /// formatters, collecting all formatter link names into `out_callees`.
    fn collect_fmt_placeholder_formatters(
        &self,
        start: ValueId,
        out_callees: &mut Vec<JsName>,
    ) -> bool {
        if self.std_crate_ids.is_empty() {
            return false;
        }
        let table = self.table;
        let func = self.func;
        let interns = self.interns;
        let mut stack = vec![start];
        let mut seen = BTreeSet::new();
        let mut seen_cells = BTreeSet::new();
        let mut saw_placeholder = false;
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            let Some(v_uses) = self.uses.val_uses.get(v.0 as usize) else {
                return false;
            };
            for &site in v_uses {
                match site {
                    FieldRefUse::EdgeArg(param) => stack.push(param),
                    FieldRefUse::Return | FieldRefUse::Escape => return false,
                    FieldRefUse::Op(op) => match &op.kind {
                        OpKind::Copy(u) | OpKind::Move(u) if *u == v => {
                            let Some(r) = op.result else { return false };
                            stack.push(r);
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr
                                | CastKind::PointerCoercion
                                | CastKind::Subtype
                                | CastKind::Transmute,
                            v: u,
                            to,
                            ..
                        } if *u == v
                            && !target_is_dynamic(table, *to)
                            && is_raw_ptr_or_non_null(table, *to) =>
                        {
                            let Some(r) = op.result else { return false };
                            stack.push(r);
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if args.len() == 1
                                && args[0] == v
                                && matches!(
                                    interns.str(*name),
                                    Some("transmute" | "transmute_unchecked")
                                )
                                && op
                                    .result
                                    .and_then(|r| func.ty(r))
                                    .is_some_and(|t| is_raw_ptr_or_non_null(table, t)) =>
                        {
                            let Some(r) = op.result else { return false };
                            stack.push(r);
                        }
                        OpKind::Field { base, .. }
                            if *base == v
                                && func.ty(v).is_some_and(|t| is_raw_ptr_or_non_null(table, t))
                                && op
                                    .result
                                    .and_then(|r| func.ty(r))
                                    .is_some_and(|t| is_raw_ptr_or_non_null(table, t)) =>
                        {
                            let Some(r) = op.result else { return false };
                            stack.push(r);
                        }
                        OpKind::Aggregate { ty, .. } if is_raw_ptr_or_non_null(table, *ty) => {
                            let Some(r) = op.result else { return false };
                            stack.push(r);
                        }
                        OpKind::CellStore { cell, v: val } if *val == v => {
                            let Some(cu) = self.aux.cell_uses.get(cell.0 as usize) else {
                                return false;
                            };
                            if !cu.views.is_empty() || !cu.drops.is_empty() {
                                return false;
                            }
                            if seen_cells.insert(*cell) {
                                stack.extend(cu.loads.iter().copied());
                            }
                        }
                        OpKind::Aggregate {
                            ty,
                            variant,
                            fields,
                            ..
                        } => {
                            let Some((value_idx, formatter_idx)) = is_core_fmt_placeholder(
                                table,
                                interns,
                                self.std_crate_ids,
                                *ty,
                                *variant,
                            ) else {
                                return false;
                            };
                            if fields.get(value_idx) != Some(&v)
                                || fields.get(formatter_idx) == Some(&v)
                                || fields
                                    .iter()
                                    .enumerate()
                                    .any(|(i, &f)| i != value_idx && f == v)
                            {
                                return false;
                            }
                            let Some(fmt_name) = resolve_formatter_fn_name(
                                self.aux,
                                func,
                                table,
                                interns,
                                fields[formatter_idx],
                            ) else {
                                return false;
                            };
                            out_callees.push(fmt_name);
                            saw_placeholder = true;
                        }
                        _ => return false,
                    },
                }
            }
        }
        saw_placeholder
    }

    pub(super) fn extract_ref_deps(
        &self,
        seed: ValueId,
        seed_state: AddrTrackState,
        allow_return: bool,
    ) -> Option<(Vec<FieldRefCallDep>, Vec<AddrFreeUnsizeDep>)> {
        let (deps, unsize_deps) =
            AddrFreeDepCollector::collect(*self, seed, seed_state, allow_return, 0)?;
        Some((
            canonicalize_field_ref_deps(deps),
            unsize_deps.into_iter().collect(),
        ))
    }
}

/// Three-state SSA worklist walker collecting direct-call and unsize-vtable address-free
/// dependencies for a single seed value/state.
struct AddrFreeDepCollector<'a> {
    env: AddrFreeEnv<'a>,
    allow_return: bool,
    depth: u8,
    seen: Vec<u8>,
    seen_cells_direct: BTreeSet<CellId>,
    seen_cells_wrapped: BTreeSet<CellId>,
    seen_cells_ref_wrapped: BTreeSet<CellId>,
    queue: Vec<(ValueId, AddrTrackState)>,
    deps: BTreeSet<FieldRefCallDep>,
    unsize_deps: BTreeSet<AddrFreeUnsizeDep>,
}

impl<'a> AddrFreeDepCollector<'a> {
    fn collect(
        env: AddrFreeEnv<'a>,
        seed: ValueId,
        seed_state: AddrTrackState,
        allow_return: bool,
        depth: u8,
    ) -> Option<(BTreeSet<FieldRefCallDep>, BTreeSet<AddrFreeUnsizeDep>)> {
        let mut collector = Self {
            env,
            allow_return,
            depth,
            seen: vec![0; env.func.values.len()],
            seen_cells_direct: BTreeSet::new(),
            seen_cells_wrapped: BTreeSet::new(),
            seen_cells_ref_wrapped: BTreeSet::new(),
            queue: vec![(seed, seed_state)],
            deps: BTreeSet::new(),
            unsize_deps: BTreeSet::new(),
        };
        collector
            .run()
            .then_some((collector.deps, collector.unsize_deps))
    }

    fn run(&mut self) -> bool {
        while let Some((v, state)) = self.queue.pop() {
            let Some(slot) = self.seen.get_mut(v.0 as usize) else {
                return false;
            };
            let mask = state.bit();
            if (*slot & mask) != 0 {
                continue;
            }
            *slot |= mask;

            let Some(v_uses) = self.env.uses.val_uses.get(v.0 as usize) else {
                return false;
            };
            for &use_site in v_uses {
                if !self.step_use_site(v, state, use_site) {
                    return false;
                }
            }
        }
        true
    }

    fn step_use_site(&mut self, v: ValueId, state: AddrTrackState, site: FieldRefUse<'_>) -> bool {
        match site {
            FieldRefUse::EdgeArg(param) => {
                self.queue.push((param, state));
                true
            }
            FieldRefUse::Return => self.allow_return && state != AddrTrackState::RefToWrappedAgg,
            FieldRefUse::Escape => false,
            FieldRefUse::Op(op) => match state {
                AddrTrackState::WrappedInAgg => self.step_wrapped_in_agg(v, op),
                AddrTrackState::DirectRef => self.step_direct_ref(v, op),
                AddrTrackState::RefToWrappedAgg => self.step_ref_to_wrapped_agg(v, op),
            },
        }
    }

    fn push_loaded_ty_state(&mut self, r: ValueId) -> bool {
        let Some(r_ty) = self.env.func.ty(r) else {
            return false;
        };
        if is_ref_or_raw_ptr(self.env.table, r_ty) {
            self.queue.push((r, AddrTrackState::DirectRef));
        } else if ty_may_contain_ptr(self.env.table, r_ty) {
            self.queue.push((r, AddrTrackState::WrappedInAgg));
        }
        true
    }

    fn insert_drop_dep(&mut self, link_name: StrId, arg_idx: u8) -> bool {
        let Some(callee_str) = self.env.interns.str(link_name) else {
            return false;
        };
        self.deps.insert(FieldRefCallDep {
            callee: JsName::new(callee_str.to_owned()),
            arg_idx,
            needs_no_ret: false,
        });
        true
    }

    fn step_direct_or_wrapped_drop(&mut self, root: Root, path: &[Proj], link_name: StrId) -> bool {
        let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
        if derefs >= 2 {
            // Drops an inner loaded pointer target (separate allocation).
            true
        } else if derefs == 1 {
            self.insert_drop_dep(link_name, 0)
        } else {
            let need_deep = match projected_place_ty(self.env.func, self.env.table, root, path) {
                Some(dt) => ty_may_contain_ptr(self.env.table, dt),
                None => true,
            };
            if need_deep {
                self.insert_drop_dep(link_name, DEEP_PARAM0_SLOT as u8)
            } else {
                true
            }
        }
    }

    fn step_direct_or_wrapped_view(&mut self, op: &Op, path: &[Proj]) -> bool {
        let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
        if derefs >= 2 {
            // Dereferences an inner loaded pointer (separate allocation).
            true
        } else if derefs == 1 {
            if let Some(r) = op.result {
                self.queue.push((r, AddrTrackState::DirectRef));
            }
            true
        } else if let Some(r) = op.result {
            let Some(r_ty) = self.env.func.ty(r) else {
                return false;
            };
            let table = self.env.table;
            let needs_track = value::pointee_of(table, table.peeled(r_ty))
                .is_none_or(|pt| ty_may_contain_ptr(table, pt));
            if needs_track {
                self.queue.push((r, AddrTrackState::RefToWrappedAgg));
            }
            true
        } else {
            true
        }
    }

    fn step_cell_store_direct_or_wrapped(
        &mut self,
        cell: CellId,
        load_state: AddrTrackState,
    ) -> bool {
        let Some(cu) = self.env.aux.cell_uses.get(cell.0 as usize) else {
            return false;
        };
        let inserted = match load_state {
            AddrTrackState::DirectRef => self.seen_cells_direct.insert(cell),
            AddrTrackState::WrappedInAgg => self.seen_cells_wrapped.insert(cell),
            AddrTrackState::RefToWrappedAgg => return false,
        };
        if !inserted {
            return true;
        }
        self.queue.extend(cu.loads.iter().map(|&l| (l, load_state)));
        for &(res, derefs, needs_track) in &cu.views {
            if derefs == 0 {
                if needs_track {
                    self.queue.push((res, AddrTrackState::RefToWrappedAgg));
                }
            } else if derefs == 1 {
                self.queue.push((res, AddrTrackState::DirectRef));
            }
        }
        for &drop_ref in &cu.drops {
            match drop_ref {
                CellDropRef::Indirect => return false,
                CellDropRef::Direct {
                    link_name,
                    derefs,
                    need_deep,
                } => {
                    if derefs == 1 {
                        if !self.insert_drop_dep(link_name, 0) {
                            return false;
                        }
                    } else if derefs == 0
                        && need_deep
                        && !self.insert_drop_dep(link_name, DEEP_PARAM0_SLOT as u8)
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn record_fmt_placeholder_sinks(&mut self, op: &Op, arg_idx: u8) -> bool {
        let Some(r) = op.result else {
            return false;
        };
        let mut fmts = Vec::new();
        if !self.env.collect_fmt_placeholder_formatters(r, &mut fmts) {
            return false;
        }
        for callee in fmts {
            self.deps.insert(FieldRefCallDep {
                callee,
                arg_idx,
                needs_no_ret: true,
            });
        }
        true
    }

    fn step_wrapped_in_agg(&mut self, v: ValueId, op: &Op) -> bool {
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) if *u == v => {
                if let Some(r) = op.result {
                    self.queue.push((r, AddrTrackState::WrappedInAgg));
                }
                true
            }
            OpKind::Discriminant(base) if *base == v => true,
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            OpKind::Drop {
                root: root @ Root::Value(rv),
                path,
                glue: DropGlue::Direct(drop_ref),
            } if *rv == v && !path_uses_value(path, v) => {
                self.step_direct_or_wrapped_drop(*root, path, drop_ref.link_name)
            }
            OpKind::BorrowView {
                root: Root::Value(rv),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(rv),
                path,
                ..
            } if *rv == v && !path_uses_value(path, v) => {
                self.step_direct_or_wrapped_view(op, path)
            }
            OpKind::CellStore { cell, v: val } if *val == v => {
                self.step_cell_store_direct_or_wrapped(*cell, AddrTrackState::WrappedInAgg)
            }
            OpKind::Aggregate { ty, .. } => {
                let Some(next) =
                    aggregate_track_state(self.env.table, *ty, AddrTrackState::WrappedInAgg)
                else {
                    return false;
                };
                if let Some(r) = op.result {
                    self.queue.push((r, next));
                }
                true
            }
            OpKind::Intrinsic { name, args, .. }
                if is_select_unpredictable_branch(self.env.interns, *name, args, v) =>
            {
                if let Some(r) = op.result {
                    self.queue.push((r, AddrTrackState::WrappedInAgg));
                }
                true
            }
            OpKind::Field { base, .. } if *base == v => {
                op.result.is_none_or(|r| self.push_loaded_ty_state(r))
            }
            OpKind::Call { .. } => self.handle_call_dep(op, v, AddrTrackState::WrappedInAgg),
            _ => false,
        }
    }

    fn step_direct_ref(&mut self, v: ValueId, op: &Op) -> bool {
        let table = self.env.table;
        let func = self.env.func;
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) if *u == v => {
                if let Some(r) = op.result {
                    self.queue.push((r, AddrTrackState::DirectRef));
                }
                true
            }
            OpKind::Deref(ptr) if *ptr == v => true,
            OpKind::StoreThrough { ptr, v: val } if *ptr == v && *val != v => true,
            OpKind::Discriminant(base) | OpKind::SetDiscriminant { base, .. } if *base == v => true,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: u,
                ..
            } if *u == v => true,
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            OpKind::Drop {
                root: root @ Root::Value(rv),
                path,
                glue: DropGlue::Direct(drop_ref),
            } if *rv == v && !path_uses_value(path, v) => {
                self.step_direct_or_wrapped_drop(*root, path, drop_ref.link_name)
            }
            OpKind::BorrowView {
                root: Root::Value(rv),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(rv),
                path,
                ..
            } if *rv == v && !path_uses_value(path, v) => {
                self.step_direct_or_wrapped_view(op, path)
            }
            OpKind::CellStore { cell, v: val } if *val == v => {
                self.step_cell_store_direct_or_wrapped(*cell, AddrTrackState::DirectRef)
            }
            OpKind::Field { base, .. }
                if *base == v
                    && matches!(
                        func.ty(v).and_then(|t| table.get(t)).map(|d| &d.kind),
                        Some(TypeKind::Adt { .. })
                    ) =>
            {
                op.result.is_none_or(|r| self.push_loaded_ty_state(r))
            }
            OpKind::Aggregate { ty, .. } => {
                let Some(next) = aggregate_track_state(table, *ty, AddrTrackState::DirectRef)
                else {
                    return false;
                };
                if let Some(r) = op.result {
                    self.queue.push((r, next));
                }
                true
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r: rhs,
                ..
            } if *l == v && *rhs != v && func.ty(v).is_some_and(|ty| value::is_raw(table, ty)) => {
                if let Some(r) = op.result {
                    self.queue.push((r, AddrTrackState::DirectRef));
                }
                true
            }
            OpKind::SliceView { ptr, len }
                if *ptr == v
                    && *len != v
                    && func.ty(v).is_some_and(|ty| value::is_raw(table, ty)) =>
            {
                if let Some(r) = op.result {
                    self.queue.push((r, AddrTrackState::DirectRef));
                }
                true
            }
            OpKind::Cast {
                kind,
                v: u,
                from,
                to,
            } if *u == v => self.step_direct_ref_cast(op, *kind, *from, *to),
            OpKind::Intrinsic { name, args, .. }
                if is_select_unpredictable_branch(self.env.interns, *name, args, v) =>
            {
                if let Some(r) = op.result {
                    self.queue.push((r, AddrTrackState::DirectRef));
                }
                true
            }
            OpKind::Intrinsic { name, args, .. }
                if is_addr_free_intrinsic(self.env.interns, *name, args, v) =>
            {
                true
            }
            OpKind::Call { .. } => self.handle_call_dep(op, v, AddrTrackState::DirectRef),
            _ => false,
        }
    }

    fn step_direct_ref_cast(&mut self, op: &Op, kind: CastKind, from: TypeId, to: TypeId) -> bool {
        let table = self.env.table;
        if kind == CastKind::Subtype {
            if let Some(r) = op.result {
                self.queue.push((r, AddrTrackState::DirectRef));
            }
            return true;
        }
        if kind == CastKind::PointerCoercion
            && !target_is_dynamic(table, to)
            && (is_addr_free_same_raw_ptr_cast(table, from, to)
                || (value::is_raw(table, from) == value::is_raw(table, to)
                    && is_array_to_slice_coercion(table, from, to)))
        {
            if let Some(r) = op.result {
                self.queue.push((r, AddrTrackState::DirectRef));
            }
            return true;
        }
        if matches!(kind, CastKind::PtrToPtr | CastKind::PointerCoercion) {
            if let Some(wrapper_ty) = single_field_ref_to_raw_wrapper(table, from, to) {
                let Some(r) = op.result else {
                    return false;
                };
                let Some(peeled_uses) =
                    collect_wrapper_peel_uses(self.env.uses, table, r, wrapper_ty)
                else {
                    return false;
                };
                for pr in peeled_uses {
                    self.queue.push((pr, AddrTrackState::DirectRef));
                }
                return true;
            }
        }
        if kind == CastKind::PointerCoercion {
            if let Some((concrete, peeled, principal)) = shared_dyn_unsize_target(table, from, to) {
                self.unsize_deps.insert(AddrFreeUnsizeDep {
                    concrete,
                    peeled,
                    principal,
                    is_deep: false,
                });
                if let Some(r) = op.result {
                    self.queue.push((r, AddrTrackState::DirectRef));
                }
                return true;
            }
        }
        if matches!(kind, CastKind::PtrToPtr | CastKind::Transmute)
            && is_addr_free_same_raw_ptr_cast(table, from, to)
        {
            if let Some(r) = op.result {
                self.queue.push((r, AddrTrackState::DirectRef));
            }
            return true;
        }
        if matches!(
            kind,
            CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute
        ) && !target_is_dynamic(table, to)
            && is_raw_ptr_or_non_null(table, to)
        {
            return self.record_fmt_placeholder_sinks(op, 0);
        }
        false
    }

    fn step_ref_to_wrapped_agg(&mut self, v: ValueId, op: &Op) -> bool {
        let table = self.env.table;
        let interns = self.env.interns;
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) if *u == v => {
                if let Some(r) = op.result {
                    self.queue.push((r, AddrTrackState::RefToWrappedAgg));
                }
                true
            }
            OpKind::Deref(ptr) if *ptr == v => {
                op.result.is_none_or(|r| self.push_loaded_ty_state(r))
            }
            OpKind::StoreThrough { ptr, v: val } if *ptr == v && *val != v => true,
            OpKind::Discriminant(base) | OpKind::SetDiscriminant { base, .. } if *base == v => true,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: u,
                ..
            } if *u == v => true,
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            OpKind::Drop {
                root: root @ Root::Value(rv),
                path,
                glue: DropGlue::Direct(drop_ref),
            } if *rv == v && !path_uses_value(path, v) => {
                let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                if derefs == 0 || derefs >= 3 {
                    // 0 derefs drops the reference itself (no-op); >= 3 drops a separate
                    // allocation loaded through the tracked reference.
                    true
                } else if derefs == 2 {
                    self.insert_drop_dep(drop_ref.link_name, 0)
                } else {
                    let need_deep = match projected_place_ty(self.env.func, table, *root, path) {
                        Some(dt) => ty_may_contain_ptr(table, dt),
                        None => true,
                    };
                    if need_deep {
                        self.insert_drop_dep(drop_ref.link_name, DEEP_PARAM0_SLOT as u8)
                    } else {
                        true
                    }
                }
            }
            OpKind::CellStore { cell, v: val } if *val == v => {
                let Some(Some(reads)) = self.env.uses.cell_safe_direct_reads.get(cell.0 as usize)
                else {
                    return false;
                };
                if self.seen_cells_ref_wrapped.insert(*cell) {
                    self.queue
                        .extend(reads.iter().map(|&l| (l, AddrTrackState::RefToWrappedAgg)));
                }
                true
            }
            OpKind::BorrowView {
                root: Root::Value(rv),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(rv),
                path,
                ..
            } if *rv == v && path.first() == Some(&Proj::Deref) && !path_uses_value(path, v) => {
                let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                if derefs >= 3 {
                    // Dereferences a separate allocation beyond the tracked ref.
                    true
                } else if derefs == 2 {
                    if let Some(r) = op.result {
                        self.queue.push((r, AddrTrackState::DirectRef));
                    }
                    true
                } else if let Some(r) = op.result {
                    let Some(r_ty) = self.env.func.ty(r) else {
                        return false;
                    };
                    let needs_track = value::pointee_of(table, table.peeled(r_ty))
                        .is_none_or(|pt| ty_may_contain_ptr(table, pt));
                    if needs_track {
                        self.queue.push((r, AddrTrackState::RefToWrappedAgg));
                    }
                    true
                } else {
                    true
                }
            }
            OpKind::Cast {
                kind,
                v: u,
                from,
                to,
            } if *u == v => self.step_ref_wrapped_cast(op, *kind, *from, *to),
            OpKind::Aggregate { ty, .. } if is_raw_ptr_or_non_null(table, *ty) => {
                self.record_fmt_placeholder_sinks(op, DEEP_PARAM0_SLOT as u8)
            }
            OpKind::Intrinsic { name, args, .. }
                if is_select_unpredictable_branch(interns, *name, args, v) =>
            {
                if let Some(r) = op.result {
                    self.queue.push((r, AddrTrackState::RefToWrappedAgg));
                }
                true
            }
            OpKind::Intrinsic { name, args, .. }
                if matches!(
                    interns.str(*name),
                    Some("read_via_copy" | "volatile_load" | "unaligned_volatile_load")
                ) && args.len() == 1
                    && args[0] == v =>
            {
                op.result.is_none_or(|r| self.push_loaded_ty_state(r))
            }
            OpKind::Intrinsic { name, .. }
                if matches!(
                    interns.str(*name),
                    Some(
                        "forget"
                            | "needs_drop"
                            | "discriminant_value"
                            | "size_of_val"
                            | "align_of_val"
                    )
                ) =>
            {
                true
            }
            OpKind::Call { .. } => self.handle_call_dep(op, v, AddrTrackState::RefToWrappedAgg),
            _ => false,
        }
    }

    fn step_ref_wrapped_cast(&mut self, op: &Op, kind: CastKind, from: TypeId, to: TypeId) -> bool {
        let table = self.env.table;
        if kind == CastKind::Subtype {
            if let Some(r) = op.result {
                self.queue.push((r, AddrTrackState::RefToWrappedAgg));
            }
            return true;
        }
        if kind == CastKind::PointerCoercion {
            if let Some((concrete, peeled, principal)) = shared_dyn_unsize_target(table, from, to) {
                self.unsize_deps.insert(AddrFreeUnsizeDep {
                    concrete,
                    peeled,
                    principal,
                    is_deep: true,
                });
                if let Some(r) = op.result {
                    self.queue.push((r, AddrTrackState::DirectRef));
                }
                return true;
            }
        }
        if matches!(
            kind,
            CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Transmute
        ) && !target_is_dynamic(table, to)
            && is_ref_or_raw_ptr(table, from)
            && is_ref_or_raw_ptr(table, to)
            && value::pointee_of(table, table.peeled(from))
                .zip(value::pointee_of(table, table.peeled(to)))
                .is_some_and(|(fp, tp)| same_repr_pointee(table, fp, tp))
        {
            if let Some(r) = op.result {
                self.queue.push((r, AddrTrackState::RefToWrappedAgg));
            }
            return true;
        }
        if matches!(
            kind,
            CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Transmute
        ) && !target_is_dynamic(table, to)
            && is_raw_ptr_or_non_null(table, to)
        {
            return self.record_fmt_placeholder_sinks(op, DEEP_PARAM0_SLOT as u8);
        }
        false
    }

    fn handle_call_dep(&mut self, op: &Op, v: ValueId, input_state: AddrTrackState) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        if matches!(callee, RCallee::Indirect { function, .. } if *function == v) {
            return false;
        }
        let table = self.env.table;
        let func = self.env.func;
        let result_state = match op.result {
            None => None,
            Some(r) => {
                let Some(r_ty) = func.ty(r) else {
                    return false;
                };
                if is_ref_or_raw_ptr(table, r_ty) {
                    Some((r, AddrTrackState::DirectRef))
                } else if ty_may_contain_ptr(table, r_ty) {
                    Some((r, AddrTrackState::WrappedInAgg))
                } else {
                    None
                }
            }
        };

        // `&dyn Trait` / `&mut dyn Trait` virtual dispatch on a `DirectRef` receiver: every
        // creation site (`Cast(PointerCoercion, &T -> &dyn Trait | &mut T -> &mut dyn Trait)`)
        // proves all concrete vtable methods are `NoAddrNoRet` on `param 0`, so dispatching on
        // the receiver cannot observe its address or return it.
        if matches!(callee, RCallee::Virtual { .. })
            && matches!(semantic, CallSemantic::Ordinary)
            && input_state == AddrTrackState::DirectRef
            && args.first() == Some(&v)
            && !args[1..].contains(&v)
            && func.ty(v).is_some_and(|t| is_shared_dyn_ref_ty(table, t))
        {
            return true;
        }

        let mut std_may_ret = false;
        let mut direct_arg_indices: Vec<u8> = Vec::new();
        let mut matched_arg = false;
        for (arg_idx, &arg) in args.iter().enumerate() {
            if arg != v {
                continue;
            }
            matched_arg = true;
            match semantic {
                CallSemantic::Standard(std_op) => {
                    let mode = match input_state {
                        AddrTrackState::DirectRef => std_op_addr_free_arg_mode(*std_op, arg_idx),
                        AddrTrackState::RefToWrappedAgg if arg_idx == 0 => {
                            std_op_deep_param0_addr_mode(*std_op)
                        }
                        AddrTrackState::WrappedInAgg | AddrTrackState::RefToWrappedAgg => {
                            StdOpArgAddrMode::MayObserveOrEscape
                        }
                    };
                    match mode {
                        StdOpArgAddrMode::NoAddrNoRet => {}
                        StdOpArgAddrMode::NoAddrMayRet => {
                            std_may_ret = true;
                        }
                        StdOpArgAddrMode::MayObserveOrEscape => {
                            if is_ever_intercepted_std_op(*std_op) {
                                return false;
                            }
                            let Some(slot) = direct_call_arg_slot(input_state, arg_idx) else {
                                return false;
                            };
                            direct_arg_indices.push(slot);
                        }
                    }
                }
                CallSemantic::Ordinary => {
                    let Some(slot) = direct_call_arg_slot(input_state, arg_idx) else {
                        return false;
                    };
                    direct_arg_indices.push(slot);
                }
                CallSemantic::Host(payload) => {
                    let intrinsic = match (input_state, payload) {
                        (AddrTrackState::DirectRef, HostPayload::Marker { section, .. }) => self
                            .env
                            .interns
                            .str(*section)
                            .and_then(HostIntrinsic::from_section),
                        (AddrTrackState::DirectRef, HostPayload::Map { marker }) => self
                            .env
                            .interns
                            .str(*marker)
                            .and_then(MapIntrinsic::from_marker)
                            .map(HostIntrinsic::Map),
                        (
                            AddrTrackState::DirectRef,
                            HostPayload::Block(_) | HostPayload::Extern(_),
                        )
                        | (AddrTrackState::WrappedInAgg | AddrTrackState::RefToWrappedAgg, _) => {
                            None
                        }
                    };
                    let mode = intrinsic.map_or(StdOpArgAddrMode::MayObserveOrEscape, |h| {
                        host_intrinsic_addr_free_arg_mode(h, arg_idx)
                    });
                    match mode {
                        StdOpArgAddrMode::NoAddrNoRet => {}
                        StdOpArgAddrMode::NoAddrMayRet => {
                            std_may_ret = true;
                        }
                        StdOpArgAddrMode::MayObserveOrEscape => return false,
                    }
                }
                CallSemantic::GlobalAllocator | CallSemantic::RawParts => {
                    return false;
                }
            }
        }
        if !matched_arg {
            return false;
        }

        if std_may_ret {
            if let Some((r, st)) = result_state {
                self.queue.push((r, st));
            }
        }

        if direct_arg_indices.is_empty() {
            return true;
        }

        let RCallee::Direct { link_name, .. } = callee else {
            return false;
        };
        let Some(callee_str) = self.env.interns.str(*link_name) else {
            return false;
        };

        let needs_no_ret = match result_state {
            None => false,
            Some((r, st)) => {
                if self.depth < MAX_SPECULATIVE_CALL_DEPTH {
                    if let Some((sub_deps, sub_unsize_deps)) =
                        Self::collect(self.env, r, st, self.allow_return, self.depth + 1)
                    {
                        self.deps.extend(sub_deps);
                        self.unsize_deps.extend(sub_unsize_deps);
                        false
                    } else {
                        true
                    }
                } else {
                    true
                }
            }
        };

        for arg_idx in direct_arg_indices {
            self.deps.insert(FieldRefCallDep {
                callee: JsName::new(callee_str.to_owned()),
                arg_idx,
                needs_no_ret,
            });
        }
        true
    }
}

fn direct_call_arg_slot(input_state: AddrTrackState, arg_idx: usize) -> Option<u8> {
    if input_state == AddrTrackState::RefToWrappedAgg {
        (arg_idx == 0).then_some(DEEP_PARAM0_SLOT as u8)
    } else {
        (arg_idx < DEEP_PARAM0_SLOT).then_some(arg_idx as u8)
    }
}
