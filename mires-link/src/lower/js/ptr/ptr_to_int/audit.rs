//! Per-function address-observation audit (`AddrObserveAudit`) over [`PtrUseIndex`].

use std::collections::BTreeSet;

use mires_jir_ssa::repr::{CellId, Op, OpKind, Proj, RCallee, Root, ValueId};
use mires_object::jir::interns::StrId;
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, DirectItemRef, DropGlue, ItemId, UnaryOp,
};
use mires_object::jir::types::{TypeId, TypeKind};

use crate::analysis::heap::addr_free::{
    aggregate_track_state, collect_fmt_placeholder_formatters_for_val, is_addr_free_intrinsic,
    is_addr_free_same_raw_ptr_cast, is_array_to_slice_coercion, is_ever_intercepted_std_op,
    is_raw_ptr_or_non_null, is_ref_or_raw_ptr, is_select_unpredictable_branch,
    is_shared_dyn_ref_ty, path_uses_value, peel_single_field_struct, projected_place_ty,
    same_repr_pointee, shared_dyn_unsize_target, single_field_ref_to_raw_wrapper,
    std_op_addr_free_arg_mode, std_op_deep_param0_addr_mode, target_is_dynamic, ty_may_contain_ptr,
    AddrTrackState, StdOpArgAddrMode, DEEP_PARAM0_SLOT,
};

use super::super::super::{value, JsCx, LowerEnv};
use super::super::use_index::{PtrUseIndex, PtrUseSite};

struct AddrObserveAudit<'env, 'a> {
    env: &'env LowerEnv<'a>,
    idx: &'env PtrUseIndex,
    worklist: Vec<(ValueId, AddrTrackState)>,
    seen: Vec<u8>,
    seen_cells_direct: BTreeSet<CellId>,
    seen_cells_wrapped: BTreeSet<CellId>,
    seen_cells_ref_wrapped: BTreeSet<CellId>,
    verified_dyn_vals: BTreeSet<ValueId>,
}

impl<'env, 'a> AddrObserveAudit<'env, 'a> {
    fn new(env: &'env LowerEnv<'a>, idx: &'env PtrUseIndex, seeds: &[ValueId]) -> Self {
        let mut worklist = Vec::with_capacity(seeds.len());
        for &seed in seeds {
            worklist.push((seed, AddrTrackState::DirectRef));
        }
        Self {
            env,
            idx,
            worklist,
            seen: vec![0; env.func.values.len()],
            seen_cells_direct: BTreeSet::new(),
            seen_cells_wrapped: BTreeSet::new(),
            seen_cells_ref_wrapped: BTreeSet::new(),
            verified_dyn_vals: BTreeSet::new(),
        }
    }

    /// Returns `true` if any seed may reach an address-observing or escaping operation.
    fn run(mut self) -> bool {
        while let Some((cur, state)) = self.worklist.pop() {
            let Some(slot) = self.seen.get_mut(cur.0 as usize) else {
                return true;
            };
            let mask = state.bit();
            if (*slot & mask) != 0 {
                continue;
            }
            *slot |= mask;
            for site in self.idx.uses_of(self.env.func, cur) {
                if !self.visit_site(cur, state, site) {
                    return true;
                }
            }
        }
        false
    }

    fn lookup_addr_free(
        &self,
        item: ItemId,
        link_name: StrId,
        slot_idx: usize,
    ) -> StdOpArgAddrMode {
        let primary = match self.env.call_retargets.get(&item) {
            Some(r) => r.as_str(),
            None => match self.env.interns.str(link_name) {
                Some(s) => s,
                None => return StdOpArgAddrMode::MayObserveOrEscape,
            },
        };
        let mode = self
            .env
            .heap()
            .addr_free_ref_params()
            .lookup(primary, slot_idx);
        if !matches!(mode, StdOpArgAddrMode::MayObserveOrEscape) {
            return mode;
        }
        // `abi_flat` retargets internal calls to private `$f$abiN` clones whose semantic bodies
        // preserve their source function's pre-ABI parameter address behavior;
        // `addr_free_ref_params` is keyed by the pre-ABI source name.
        if let Some(retarget) = self.env.call_retargets.get(&item) {
            if let Some(source) = self
                .env
                .abi_plan()
                .and_then(|abi| abi.clones().get(retarget))
            {
                return self
                    .env
                    .heap()
                    .addr_free_ref_params()
                    .lookup(source.as_str(), slot_idx);
            }
        }
        StdOpArgAddrMode::MayObserveOrEscape
    }

    fn check_drop_arg0(&self, drop_ref: &DirectItemRef, deep: bool) -> bool {
        let pre_idx = match self
            .env
            .abi_plan()
            .and_then(|abi| abi.call_signature(drop_ref.item))
        {
            Some(sig) => match sig.pre_abi_param_index(0) {
                Some(i) => i,
                None => return false,
            },
            None => 0,
        };
        let slot_idx = if deep {
            if pre_idx != 0 {
                return false;
            }
            DEEP_PARAM0_SLOT
        } else {
            if pre_idx >= DEEP_PARAM0_SLOT {
                return false;
            }
            pre_idx
        };
        !matches!(
            self.lookup_addr_free(drop_ref.item, drop_ref.link_name, slot_idx),
            StdOpArgAddrMode::MayObserveOrEscape
        )
    }

    fn check_direct_drop(&self, root: Root, path: &[Proj], drop_ref: &DirectItemRef) -> bool {
        let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
        if derefs >= 2 {
            // Drops an inner loaded pointer target (separate allocation).
            true
        } else if derefs == 1 {
            self.check_drop_arg0(drop_ref, false)
        } else {
            let need_deep = match projected_place_ty(self.env.func, self.env.table, root, path) {
                Some(dt) => ty_may_contain_ptr(self.env.table, dt),
                None => true,
            };
            !need_deep || self.check_drop_arg0(drop_ref, true)
        }
    }

    fn push_loaded_or_field_result(&mut self, res: ValueId) -> bool {
        let Some(res_ty) = self.env.func.ty(res) else {
            return false;
        };
        if is_ref_or_raw_ptr(self.env.table, res_ty) {
            self.worklist.push((res, AddrTrackState::DirectRef));
        } else if ty_may_contain_ptr(self.env.table, res_ty) {
            self.worklist.push((res, AddrTrackState::WrappedInAgg));
        }
        true
    }

    fn check_view_deref0_or_1(&mut self, op: &Op, path: &[Proj]) -> bool {
        let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
        if derefs >= 2 {
            // Dereferences an inner loaded pointer (separate allocation).
            return true;
        }
        if derefs == 1 {
            if let Some(res) = op.result {
                self.worklist.push((res, AddrTrackState::DirectRef));
            }
            return true;
        }
        if let Some(res) = op.result {
            let Some(res_ty) = self.env.func.ty(res) else {
                return false;
            };
            let table = self.env.table;
            let needs_track = value::pointee_of(table, table.peeled(res_ty))
                .is_none_or(|pt| ty_may_contain_ptr(table, pt));
            if needs_track {
                self.worklist.push((res, AddrTrackState::RefToWrappedAgg));
            }
        }
        true
    }

    fn check_call(&mut self, op: &Op, cur: ValueId, input_state: AddrTrackState) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        if matches!(callee, RCallee::Indirect { function, .. } if *function == cur) {
            return false;
        }
        if matches!(callee, RCallee::Virtual { .. })
            && matches!(semantic, CallSemantic::Ordinary)
            && input_state == AddrTrackState::DirectRef
            && args.first() == Some(&cur)
            && !args[1..].contains(&cur)
            && self.verified_dyn_vals.contains(&cur)
            && self
                .env
                .func
                .ty(cur)
                .is_some_and(|t| is_shared_dyn_ref_ty(self.env.table, t))
        {
            return true;
        }
        let mut may_ret = false;
        let mut matched_arg = false;
        for (arg_idx, &arg) in args.iter().enumerate() {
            if arg != cur {
                continue;
            }
            matched_arg = true;
            let mode = match semantic {
                CallSemantic::Standard(std_op) => {
                    let pre_idx = match callee {
                        RCallee::Direct { item, .. } => {
                            match self
                                .env
                                .abi_plan()
                                .and_then(|abi| abi.call_signature(*item))
                            {
                                Some(sig) => sig.pre_abi_param_index(arg_idx),
                                None => Some(arg_idx),
                            }
                        }
                        _ => Some(arg_idx),
                    };
                    let Some(pre_idx) = pre_idx else {
                        return false;
                    };
                    let std_mode = match input_state {
                        AddrTrackState::DirectRef => std_op_addr_free_arg_mode(*std_op, pre_idx),
                        AddrTrackState::RefToWrappedAgg if pre_idx == 0 => {
                            std_op_deep_param0_addr_mode(*std_op)
                        }
                        AddrTrackState::WrappedInAgg | AddrTrackState::RefToWrappedAgg => {
                            StdOpArgAddrMode::MayObserveOrEscape
                        }
                    };
                    match std_mode {
                        StdOpArgAddrMode::MayObserveOrEscape
                            if !is_ever_intercepted_std_op(*std_op) =>
                        {
                            let RCallee::Direct { item, link_name } = callee else {
                                return false;
                            };
                            let Some(slot_idx) = Self::call_slot_idx(input_state, pre_idx) else {
                                return false;
                            };
                            self.lookup_addr_free(*item, *link_name, slot_idx)
                        }
                        other => other,
                    }
                }
                CallSemantic::Ordinary => {
                    let RCallee::Direct { item, link_name } = callee else {
                        return false;
                    };
                    let pre_idx = match self
                        .env
                        .abi_plan()
                        .and_then(|abi| abi.call_signature(*item))
                    {
                        Some(sig) => match sig.pre_abi_param_index(arg_idx) {
                            Some(i) => i,
                            None => return false,
                        },
                        None => arg_idx,
                    };
                    let Some(slot_idx) = Self::call_slot_idx(input_state, pre_idx) else {
                        return false;
                    };
                    self.lookup_addr_free(*item, *link_name, slot_idx)
                }
                CallSemantic::GlobalAllocator | CallSemantic::RawParts | CallSemantic::Host(_) => {
                    StdOpArgAddrMode::MayObserveOrEscape
                }
            };
            match mode {
                StdOpArgAddrMode::NoAddrNoRet => {}
                StdOpArgAddrMode::NoAddrMayRet => may_ret = true,
                StdOpArgAddrMode::MayObserveOrEscape => return false,
            }
        }
        if !matched_arg {
            return false;
        }
        if may_ret {
            if let Some(res) = op.result {
                if !self.push_loaded_or_field_result(res) {
                    return false;
                }
            }
        }
        true
    }

    fn call_slot_idx(input_state: AddrTrackState, pre_idx: usize) -> Option<usize> {
        if input_state == AddrTrackState::RefToWrappedAgg {
            (pre_idx == 0).then_some(DEEP_PARAM0_SLOT)
        } else {
            (pre_idx < DEEP_PARAM0_SLOT).then_some(pre_idx)
        }
    }

    fn trace_cell_store(&mut self, cell: CellId, stored_state: AddrTrackState) -> bool {
        for block in &self.env.func.blocks {
            for cop in block.all_ops() {
                match &cop.kind {
                    OpKind::CellLoad(c) if *c == cell => {
                        if let Some(res) = cop.result {
                            self.worklist.push((res, stored_state));
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        path,
                        ..
                    } if *c == cell => {
                        if !self.check_view_deref0_or_1(cop, path) {
                            return false;
                        }
                    }
                    OpKind::Drop {
                        root: root @ Root::Cell(c),
                        path,
                        glue,
                    } if *c == cell => match glue {
                        DropGlue::None => {}
                        DropGlue::Direct(drop_ref) => {
                            if !self.check_direct_drop(*root, path, drop_ref) {
                                return false;
                            }
                        }
                        DropGlue::Dynamic => return false,
                    },
                    _ => {}
                }
            }
        }
        true
    }

    fn visit_site(&mut self, cur: ValueId, state: AddrTrackState, site: PtrUseSite<'_>) -> bool {
        match site {
            PtrUseSite::EdgeArg(param) => {
                if state == AddrTrackState::DirectRef && self.verified_dyn_vals.contains(&cur) {
                    self.verified_dyn_vals.insert(param);
                }
                self.worklist.push((param, state));
                true
            }
            PtrUseSite::Escape => false,
            PtrUseSite::Op(op) => match state {
                AddrTrackState::WrappedInAgg => self.visit_wrapped_op(cur, op),
                AddrTrackState::DirectRef => self.visit_direct_ref_op(cur, op),
                AddrTrackState::RefToWrappedAgg => self.visit_ref_to_wrapped_op(cur, op),
            },
        }
    }

    fn visit_wrapped_op(&mut self, cur: ValueId, op: &Op) -> bool {
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) if *u == cur => {
                if let Some(res) = op.result {
                    self.worklist.push((res, AddrTrackState::WrappedInAgg));
                }
                true
            }
            OpKind::Discriminant(base) if *base == cur => true,
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            OpKind::Drop {
                root: root @ Root::Value(u),
                path,
                glue: DropGlue::Direct(drop_ref),
            } if *u == cur && !path_uses_value(path, cur) => {
                self.check_direct_drop(*root, path, drop_ref)
            }
            OpKind::BorrowView {
                root: Root::Value(u),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(u),
                path,
                ..
            } if *u == cur && !path_uses_value(path, cur) => self.check_view_deref0_or_1(op, path),
            OpKind::CellStore { cell, v } if *v == cur => {
                if self.seen_cells_wrapped.insert(*cell) {
                    if let Some(loads) = self.idx.safe_cell_loads(*cell) {
                        self.worklist
                            .extend(loads.iter().map(|&l| (l, AddrTrackState::WrappedInAgg)));
                    } else if !self.trace_cell_store(*cell, AddrTrackState::WrappedInAgg) {
                        return false;
                    }
                }
                true
            }
            OpKind::Aggregate { ty, .. } => {
                let Some(next) =
                    aggregate_track_state(self.env.table, *ty, AddrTrackState::WrappedInAgg)
                else {
                    return false;
                };
                if let Some(res) = op.result {
                    self.worklist.push((res, next));
                }
                true
            }
            OpKind::Intrinsic { name, args, .. }
                if is_select_unpredictable_branch(self.env.interns, *name, args, cur) =>
            {
                if let Some(res) = op.result {
                    self.worklist.push((res, AddrTrackState::WrappedInAgg));
                }
                true
            }
            OpKind::Field { base, .. } if *base == cur => match op.result {
                Some(res) => self.push_loaded_or_field_result(res),
                None => true,
            },
            OpKind::Call { .. } => self.check_call(op, cur, AddrTrackState::WrappedInAgg),
            _ => false,
        }
    }

    fn visit_direct_ref_op(&mut self, cur: ValueId, op: &Op) -> bool {
        let table = self.env.table;
        let func = self.env.func;
        let interns = self.env.interns;
        match &op.kind {
            OpKind::Deref(ptr) if *ptr == cur => true,
            OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => true,
            OpKind::Discriminant(base) | OpKind::SetDiscriminant { base, .. } if *base == cur => {
                true
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } if *v == cur => true,
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            OpKind::Drop {
                root: root @ Root::Value(u),
                path,
                glue: DropGlue::Direct(drop_ref),
            } if *u == cur && !path_uses_value(path, cur) => {
                self.check_direct_drop(*root, path, drop_ref)
            }
            OpKind::BorrowView {
                root: Root::Value(u),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(u),
                path,
                ..
            } if *u == cur && !path_uses_value(path, cur) => self.check_view_deref0_or_1(op, path),
            OpKind::CellStore { cell, v } if *v == cur => {
                if self.seen_cells_direct.insert(*cell) {
                    if let Some(reads) = self.idx.safe_cell_direct_reads(*cell) {
                        self.worklist
                            .extend(reads.iter().map(|&l| (l, AddrTrackState::DirectRef)));
                    } else if !self.trace_cell_store(*cell, AddrTrackState::DirectRef) {
                        return false;
                    }
                }
                true
            }
            OpKind::Copy(u) | OpKind::Move(u) if *u == cur => {
                if let Some(res) = op.result {
                    if self.verified_dyn_vals.contains(&cur) {
                        self.verified_dyn_vals.insert(res);
                    }
                    self.worklist.push((res, AddrTrackState::DirectRef));
                }
                true
            }
            OpKind::Field { base, .. }
                if *base == cur
                    && matches!(
                        func.ty(cur).and_then(|t| table.get(t)).map(|d| &d.kind),
                        Some(TypeKind::Adt { .. })
                    ) =>
            {
                match op.result {
                    Some(res) => self.push_loaded_or_field_result(res),
                    None => true,
                }
            }
            OpKind::Aggregate { ty, .. } => {
                let Some(next) = aggregate_track_state(table, *ty, AddrTrackState::DirectRef)
                else {
                    return false;
                };
                if let Some(res) = op.result {
                    self.worklist.push((res, next));
                }
                true
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r: rhs,
                ..
            } if *l == cur
                && *rhs != cur
                && func.ty(cur).is_some_and(|ty| value::is_raw(table, ty)) =>
            {
                if let Some(res) = op.result {
                    self.worklist.push((res, AddrTrackState::DirectRef));
                }
                true
            }
            OpKind::SliceView { ptr, len }
                if *ptr == cur
                    && *len != cur
                    && func.ty(cur).is_some_and(|ty| value::is_raw(table, ty)) =>
            {
                if let Some(res) = op.result {
                    self.worklist.push((res, AddrTrackState::DirectRef));
                }
                true
            }
            OpKind::Cast { .. } => self.visit_direct_ref_cast(cur, op),
            OpKind::Intrinsic { name, args, .. }
                if is_select_unpredictable_branch(interns, *name, args, cur) =>
            {
                if let Some(res) = op.result {
                    if self.verified_dyn_vals.contains(&cur) {
                        self.verified_dyn_vals.insert(res);
                    }
                    self.worklist.push((res, AddrTrackState::DirectRef));
                }
                true
            }
            OpKind::Intrinsic { name, args, .. }
                if is_addr_free_intrinsic(interns, *name, args, cur) =>
            {
                true
            }
            OpKind::Call { .. } => self.check_call(op, cur, AddrTrackState::DirectRef),
            _ => false,
        }
    }

    fn visit_direct_ref_cast(&mut self, cur: ValueId, op: &Op) -> bool {
        let table = self.env.table;
        match &op.kind {
            OpKind::Cast {
                kind: CastKind::Subtype,
                v,
                ..
            } if *v == cur => {
                if let Some(res) = op.result {
                    if self.verified_dyn_vals.contains(&cur) {
                        self.verified_dyn_vals.insert(res);
                    }
                    self.worklist.push((res, AddrTrackState::DirectRef));
                }
                true
            }
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v,
                from,
                to,
            } if *v == cur
                && !target_is_dynamic(table, *to)
                && (is_addr_free_same_raw_ptr_cast(table, *from, *to)
                    || (value::is_raw(table, *from) == value::is_raw(table, *to)
                        && is_array_to_slice_coercion(table, *from, *to))) =>
            {
                if let Some(res) = op.result {
                    self.worklist.push((res, AddrTrackState::DirectRef));
                }
                true
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                v,
                from,
                to,
            } if *v == cur && single_field_ref_to_raw_wrapper(table, *from, *to).is_some() => {
                let Some(wrapper_ty) = single_field_ref_to_raw_wrapper(table, *from, *to) else {
                    return false;
                };
                self.peel_single_field_raw_wrapper(op, wrapper_ty)
            }
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v,
                from,
                to,
            } if *v == cur && shared_dyn_unsize_target(table, *from, *to).is_some() => {
                let Some((concrete, peeled, principal)) =
                    shared_dyn_unsize_target(table, *from, *to)
                else {
                    return false;
                };
                if !self
                    .env
                    .heap()
                    .lookup_unsize(concrete, peeled, principal, false)
                {
                    return false;
                }
                if let Some(res) = op.result {
                    self.verified_dyn_vals.insert(res);
                    self.worklist.push((res, AddrTrackState::DirectRef));
                }
                true
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Transmute,
                v,
                from,
                to,
            } if *v == cur && is_addr_free_same_raw_ptr_cast(table, *from, *to) => {
                if let Some(res) = op.result {
                    self.worklist.push((res, AddrTrackState::DirectRef));
                }
                true
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                v,
                to,
                ..
            } if *v == cur
                && !target_is_dynamic(table, *to)
                && is_raw_ptr_or_non_null(table, *to) =>
            {
                self.check_fmt_placeholder_cast(op, 0)
            }
            _ => false,
        }
    }

    fn peel_single_field_raw_wrapper(&mut self, op: &Op, wrapper_ty: TypeId) -> bool {
        let Some(res) = op.result else {
            return false;
        };
        let table = self.env.table;
        let func = self.env.func;
        let peeled_inner = peel_single_field_struct(table, wrapper_ty);
        let mut peel_stack = vec![res];
        let mut peel_seen = BTreeSet::new();
        while let Some(pv) = peel_stack.pop() {
            if !peel_seen.insert(pv) {
                continue;
            }
            for psite in self.idx.uses_of(func, pv) {
                let PtrUseSite::Op(pop) = psite else {
                    return false;
                };
                match &pop.kind {
                    OpKind::Copy(u) | OpKind::Move(u) if *u == pv => {
                        let Some(pr) = pop.result else {
                            return false;
                        };
                        peel_stack.push(pr);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: u,
                        ..
                    } if *u == pv => {
                        let Some(pr) = pop.result else {
                            return false;
                        };
                        peel_stack.push(pr);
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                        v: u,
                        from: pf,
                        to: pt,
                    } if *u == pv
                        && !target_is_dynamic(table, *pt)
                        && value::is_raw(table, *pf)
                        && value::is_raw(table, *pt) =>
                    {
                        let Some(tp_raw) = value::pointee_of(table, table.peeled(*pt)) else {
                            return false;
                        };
                        let tp = table.peeled(tp_raw);
                        let Some(pr) = pop.result else {
                            return false;
                        };
                        if tp == wrapper_ty {
                            peel_stack.push(pr);
                        } else if peel_single_field_struct(table, tp) == peeled_inner {
                            self.worklist.push((pr, AddrTrackState::DirectRef));
                        } else {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
        }
        true
    }

    fn check_fmt_placeholder_cast(&self, op: &Op, slot_idx: usize) -> bool {
        let Some(res) = op.result else {
            return false;
        };
        let mut fmts = Vec::new();
        if !collect_fmt_placeholder_formatters_for_val(
            self.env.func,
            self.env.table,
            self.env.interns,
            self.env.heap().std_crate_ids(),
            res,
            &mut fmts,
        ) {
            return false;
        }
        !fmts.iter().any(|callee| {
            self.env
                .heap()
                .addr_free_ref_params()
                .lookup(callee.as_str(), slot_idx)
                != StdOpArgAddrMode::NoAddrNoRet
        })
    }

    fn visit_ref_to_wrapped_op(&mut self, cur: ValueId, op: &Op) -> bool {
        let table = self.env.table;
        let func = self.env.func;
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) if *u == cur => {
                if let Some(res) = op.result {
                    self.worklist.push((res, AddrTrackState::RefToWrappedAgg));
                }
                true
            }
            OpKind::Deref(ptr) if *ptr == cur => match op.result {
                Some(res) => self.push_loaded_or_field_result(res),
                None => true,
            },
            OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => true,
            OpKind::Discriminant(base) | OpKind::SetDiscriminant { base, .. } if *base == cur => {
                true
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } if *v == cur => true,
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            OpKind::Drop {
                root: root @ Root::Value(u),
                path,
                glue: DropGlue::Direct(drop_ref),
            } if *u == cur && !path_uses_value(path, cur) => {
                let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                if derefs == 0 || derefs >= 3 {
                    // 0 derefs drops the reference itself; >= 3 drops a separate allocation
                    // loaded through the tracked reference.
                    true
                } else if derefs == 2 {
                    self.check_drop_arg0(drop_ref, false)
                } else {
                    let need_deep = match projected_place_ty(func, table, *root, path) {
                        Some(dt) => ty_may_contain_ptr(table, dt),
                        None => true,
                    };
                    !need_deep || self.check_drop_arg0(drop_ref, true)
                }
            }
            OpKind::CellStore { cell, v } if *v == cur => {
                let Some(reads) = self.idx.safe_cell_direct_reads(*cell) else {
                    return false;
                };
                if self.seen_cells_ref_wrapped.insert(*cell) {
                    self.worklist
                        .extend(reads.iter().map(|&l| (l, AddrTrackState::RefToWrappedAgg)));
                }
                true
            }
            OpKind::BorrowView {
                root: Root::Value(u),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(u),
                path,
                ..
            } if *u == cur && path.first() == Some(&Proj::Deref) && !path_uses_value(path, cur) => {
                let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                if derefs >= 3 {
                    // Dereferences a separate allocation beyond the tracked ref.
                    return true;
                }
                if derefs == 2 {
                    if let Some(res) = op.result {
                        self.worklist.push((res, AddrTrackState::DirectRef));
                    }
                    return true;
                }
                if let Some(res) = op.result {
                    let Some(res_ty) = func.ty(res) else {
                        return false;
                    };
                    let needs_track = value::pointee_of(table, table.peeled(res_ty))
                        .is_none_or(|pt| ty_may_contain_ptr(table, pt));
                    if needs_track {
                        self.worklist.push((res, AddrTrackState::RefToWrappedAgg));
                    }
                }
                true
            }
            OpKind::Cast { .. } => self.visit_ref_to_wrapped_cast(cur, op),
            OpKind::Intrinsic { .. } => self.visit_ref_to_wrapped_intrinsic(cur, op),
            OpKind::Call { .. } => self.check_call(op, cur, AddrTrackState::RefToWrappedAgg),
            _ => false,
        }
    }

    fn visit_ref_to_wrapped_cast(&mut self, cur: ValueId, op: &Op) -> bool {
        let table = self.env.table;
        match &op.kind {
            OpKind::Cast {
                kind: CastKind::Subtype,
                v,
                ..
            } if *v == cur => {
                if let Some(res) = op.result {
                    self.worklist.push((res, AddrTrackState::RefToWrappedAgg));
                }
                true
            }
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v,
                from,
                to,
            } if *v == cur && shared_dyn_unsize_target(table, *from, *to).is_some() => {
                let Some((concrete, peeled, principal)) =
                    shared_dyn_unsize_target(table, *from, *to)
                else {
                    return false;
                };
                if !self
                    .env
                    .heap()
                    .lookup_unsize(concrete, peeled, principal, true)
                {
                    return false;
                }
                if let Some(res) = op.result {
                    self.verified_dyn_vals.insert(res);
                    self.worklist.push((res, AddrTrackState::DirectRef));
                }
                true
            }
            OpKind::Cast {
                kind: CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Transmute,
                v,
                from,
                to,
            } if *v == cur
                && !target_is_dynamic(table, *to)
                && is_ref_or_raw_ptr(table, *from)
                && is_ref_or_raw_ptr(table, *to)
                && value::pointee_of(table, table.peeled(*from))
                    .zip(value::pointee_of(table, table.peeled(*to)))
                    .is_some_and(|(fp, tp)| same_repr_pointee(table, fp, tp)) =>
            {
                if let Some(res) = op.result {
                    self.worklist.push((res, AddrTrackState::RefToWrappedAgg));
                }
                true
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                v,
                to,
                ..
            } if *v == cur
                && !target_is_dynamic(table, *to)
                && is_raw_ptr_or_non_null(table, *to) =>
            {
                self.check_fmt_placeholder_cast(op, DEEP_PARAM0_SLOT)
            }
            _ => false,
        }
    }

    fn visit_ref_to_wrapped_intrinsic(&mut self, cur: ValueId, op: &Op) -> bool {
        let interns = self.env.interns;
        match &op.kind {
            OpKind::Intrinsic { name, args, .. }
                if is_select_unpredictable_branch(interns, *name, args, cur) =>
            {
                if let Some(res) = op.result {
                    self.worklist.push((res, AddrTrackState::RefToWrappedAgg));
                }
                true
            }
            OpKind::Intrinsic { name, args, .. }
                if matches!(
                    interns.str(*name),
                    Some("read_via_copy" | "volatile_load" | "unaligned_volatile_load")
                ) && args.len() == 1
                    && args[0] == cur =>
            {
                match op.result {
                    Some(res) => self.push_loaded_or_field_result(res),
                    None => true,
                }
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
            _ => false,
        }
    }
}

impl<'a> JsCx<'a> {
    /// Whether any `BorrowView` / `RawView` result in `seeds` may reach an address-observing
    /// operation (`PtrToInt`, `Transmute`, pointer comparison, offset/slice construction, raw
    /// boxing cast, or escaping into an unverified call/return/store) rather than being consumed
    /// only by local reads/writes, metadata queries, no-op drops, safe intrinsics, or direct calls
    /// proven address-free by [`crate::analysis::heap::AddrFreeRefParams`].
    pub(in super::super::super) fn view_may_observe_addr(&mut self, seeds: &[ValueId]) -> bool {
        if seeds.is_empty() {
            return false;
        }
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        AddrObserveAudit::new(env, idx, seeds).run()
    }

    pub(in super::super::super) fn borrow_view_may_observe_addr(
        &mut self,
        root: &Root,
        path: &[Proj],
        mutable: bool,
    ) -> bool {
        if path.is_empty() {
            return false;
        }
        let mut seeds = Vec::new();
        for block in &self.env.func.blocks {
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    if matches!(
                        &op.kind,
                        OpKind::BorrowView {
                            root: r,
                            path: p,
                            mutable: m,
                        } if r == root && p.as_slice() == path && *m == mutable
                    ) {
                        seeds.push(res);
                    }
                }
            }
        }
        self.view_may_observe_addr(&seeds)
    }
}
