//! Stateful field-sensitive SSA worklist collector (`AddrFreeDepCollector`), intra-procedural
//! local verifier (`local_view_is_addr_free`), and `core::fmt::rt::ArgumentType::Placeholder`
//! formatter-sink verifier.

use std::collections::BTreeSet;

use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, Proj, RCallee, Root, ValueId};
use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, DefinitionId, DirectItemRef, DropGlue, HostPayload, ItemId,
    UnaryOp,
};
use mires_object::jir::types::{TypeId, TypeKind, TypeTable};

use crate::item::JsName;
use crate::lower::js::value;

use super::std_op::{
    host_intrinsic_addr_free_arg_mode_for_ty, is_ever_intercepted_std_op,
    is_value_copied_host_arg_ty, std_op_addr_free_arg_mode, std_op_deep_param0_addr_mode,
};
use super::types::{
    aggregate_track_state, collect_wrapper_peel_uses, is_addr_free_intrinsic,
    is_addr_free_same_raw_ptr_cast, is_array_to_slice_coercion, is_core_fmt_placeholder,
    is_owned_box_ty, is_raw_ptr_or_non_null, is_ref_or_raw_ptr, is_select_unpredictable_branch,
    is_shared_dyn_ref_ty, product_field_bit, projected_place_ty, resolve_formatter_fn_name,
    same_repr_pointee, shared_dyn_unsize_target, single_field_ref_to_raw_wrapper,
    ty_may_contain_tracked_ref, AddrTrackState, CellDropRef, FuncAddrAux,
};
use super::{AddrFreeUnsizeDep, StdOpArgAddrMode, DEEP_PARAM0_SLOT};
use crate::analysis::heap::boxes::{
    canonicalize_field_ref_deps, path_uses_value, target_is_dynamic, FieldRefCallDep, FieldRefUse,
    FnRefUses,
};

const MAX_SPECULATIVE_CALL_DEPTH: u8 = 4;
const ALL_FIELDS: u64 = u64::MAX;

/// Post-ABI call/vtable/carrier oracle passed by `lower/js/place/borrow.rs` into
/// [`local_view_is_addr_free`] so `analysis::heap::addr_free` stays independent of `lower::js`
/// and `plan::abi_flat` internals.
pub(crate) trait LocalAddrFreeOracle {
    /// Maps a post-ABI direct call argument index to its pre-ABI parameter index.
    fn pre_abi_arg_index(&self, item: ItemId, arg_idx: usize) -> Option<usize>;
    /// Queries whole-program `addr_free` mode for a direct callee at pre-ABI `slot_idx`.
    fn lookup_direct(&self, item: ItemId, link_name: StrId, slot_idx: usize) -> StdOpArgAddrMode;
    /// Queries whole-program `addr_free` mode for a formatter callee by link name.
    fn lookup_name(&self, name: &str, slot_idx: usize) -> StdOpArgAddrMode;
    /// Queries whether concrete `&T -> &dyn Trait` unsize vtable methods are all `NoAddrNoRet`.
    fn lookup_unsize(
        &self,
        concrete: TypeId,
        peeled: TypeId,
        principal: DefinitionId,
        is_deep: bool,
    ) -> bool;
    /// Returns `true` iff `op` is a committed (`Carrier != Baseline`) `fmt_kernel`
    /// `FormatArgumentNew*` call consuming only `cur`.
    fn is_committed_fmt_kernel_arg_call(&self, op: &Op, cur: ValueId) -> bool;
    /// Queries whole-program `addr_free` mode for the environment parameter (`param 0`) of a
    /// non-dropping `HostBox::with_ref` / `with_mut` closure (`TypeKind::Closure`).
    fn lookup_box_borrow_closure(&self, _closure_ty: TypeId) -> StdOpArgAddrMode {
        StdOpArgAddrMode::MayObserveOrEscape
    }
}

/// Internal field-sensitive tracking state for [`AddrFreeDepCollector`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum TrackState {
    /// Value is directly a reference/pointer into the tracked place (or an inline sub-place).
    DirectRef,
    /// Value is a by-value aggregate carrying a tracked ref/agg in the fields indicated by the
    /// bitmask (`ALL_FIELDS` means any/all fields, e.g. for enums, unions, or fields >= 64).
    WrappedInAgg(u64),
    /// Value is a reference/pointer whose pointee is a `WrappedInAgg(mask)` (e.g. `&mut Guard`,
    /// `&Closure`, `&&T`); loading through `*v` recovers the inner tracked value.
    RefToWrappedAgg(u64),
    /// Value is a by-value product aggregate (e.g. a `FnOnce` closure in `DebugStruct::field`)
    /// carrying a `RefToWrappedAgg` in the fields indicated by the bitmask.
    WrappedRefToAgg(u64),
}

impl TrackState {
    #[inline]
    const fn from_public(state: AddrTrackState) -> Self {
        match state {
            AddrTrackState::DirectRef => Self::DirectRef,
            AddrTrackState::WrappedInAgg => Self::WrappedInAgg(ALL_FIELDS),
            AddrTrackState::RefToWrappedAgg => Self::RefToWrappedAgg(ALL_FIELDS),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct SeenMasks {
    direct: bool,
    wrapped: u64,
    ref_wrapped: u64,
    wrapped_ref: u64,
}

/// Shared per-function immutable context for address-free dependency collection.
#[derive(Clone, Copy)]
pub(super) struct AddrFreeEnv<'a> {
    pub(super) uses: &'a FnRefUses<'a>,
    pub(super) aux: &'a FuncAddrAux<'a>,
    pub(super) func: &'a Func,
    pub(super) table: &'a TypeTable,
    pub(super) interns: &'a Interns,
    pub(super) std_crate_ids: &'a BTreeSet<u64>,
    pub(super) oracle: Option<&'a dyn LocalAddrFreeOracle>,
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
        oracle: None,
    };
    env.collect_fmt_placeholder_formatters(start, out_callees)
}

/// Intra-procedural field-sensitive address-free verifier for a single local borrow/view `seed`,
/// sharing the exact field-sensitive `TrackState`, `ty_may_contain_tracked_ref` heap-boundary
/// cuts, `core::fmt::rt::ArgumentType::Placeholder` sinks, `HostIntrinsic` dispatch, and
/// `unsize_vtables` verification with the whole-program `addr_free` summary collector.
///
/// Fails closed (`false`) if `seed` returns from the function, escapes, or depends on any callee
/// or vtable not proven address-free via `oracle`.
pub(crate) fn local_view_is_addr_free(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    std_crate_ids: &BTreeSet<u64>,
    oracle: &dyn LocalAddrFreeOracle,
    seed: ValueId,
) -> bool {
    let uses = FnRefUses::build(func);
    let aux = FuncAddrAux::build(func, table);
    let env = AddrFreeEnv {
        uses: &uses,
        aux: &aux,
        func,
        table,
        interns,
        std_crate_ids,
        oracle: Some(oracle),
    };
    AddrFreeDepCollector::collect(env, seed, TrackState::DirectRef, false, 0).is_some()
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
        let (deps, unsize_deps) = AddrFreeDepCollector::collect(
            *self,
            seed,
            TrackState::from_public(seed_state),
            allow_return,
            0,
        )?;
        Some((
            canonicalize_field_ref_deps(deps),
            unsize_deps.into_iter().collect(),
        ))
    }
}

/// Field-sensitive SSA worklist walker collecting direct-call and unsize-vtable address-free
/// dependencies (or checking them directly against [`LocalAddrFreeOracle`]) for a single seed.
struct AddrFreeDepCollector<'a> {
    env: AddrFreeEnv<'a>,
    allow_return: bool,
    depth: u8,
    seen: Vec<SeenMasks>,
    seen_cells_direct: BTreeSet<CellId>,
    seen_cells_wrapped: Vec<u64>,
    seen_cells_ref_wrapped: Vec<u64>,
    seen_cells_wrapped_ref: Vec<u64>,
    verified_dyn_vals: BTreeSet<ValueId>,
    queue: Vec<(ValueId, TrackState)>,
    deps: BTreeSet<FieldRefCallDep>,
    unsize_deps: BTreeSet<AddrFreeUnsizeDep>,
}

impl<'a> AddrFreeDepCollector<'a> {
    fn collect(
        env: AddrFreeEnv<'a>,
        seed: ValueId,
        seed_state: TrackState,
        allow_return: bool,
        depth: u8,
    ) -> Option<(BTreeSet<FieldRefCallDep>, BTreeSet<AddrFreeUnsizeDep>)> {
        let n_cells = env.func.cells.len();
        let mut collector = Self {
            env,
            allow_return,
            depth,
            seen: vec![SeenMasks::default(); env.func.values.len()],
            seen_cells_direct: BTreeSet::new(),
            seen_cells_wrapped: vec![0; n_cells],
            seen_cells_ref_wrapped: vec![0; n_cells],
            seen_cells_wrapped_ref: vec![0; n_cells],
            verified_dyn_vals: BTreeSet::new(),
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
            let effective_state = match state {
                TrackState::DirectRef => {
                    if slot.direct {
                        continue;
                    }
                    slot.direct = true;
                    TrackState::DirectRef
                }
                TrackState::WrappedInAgg(mask) => {
                    let new_mask = mask & !slot.wrapped;
                    if new_mask == 0 {
                        continue;
                    }
                    slot.wrapped |= new_mask;
                    TrackState::WrappedInAgg(new_mask)
                }
                TrackState::RefToWrappedAgg(mask) => {
                    let new_mask = mask & !slot.ref_wrapped;
                    if new_mask == 0 {
                        continue;
                    }
                    slot.ref_wrapped |= new_mask;
                    TrackState::RefToWrappedAgg(new_mask)
                }
                TrackState::WrappedRefToAgg(mask) => {
                    let new_mask = mask & !slot.wrapped_ref;
                    if new_mask == 0 {
                        continue;
                    }
                    slot.wrapped_ref |= new_mask;
                    TrackState::WrappedRefToAgg(new_mask)
                }
            };

            let Some(v_uses) = self.env.uses.val_uses.get(v.0 as usize) else {
                return false;
            };
            for &use_site in v_uses {
                if !self.step_use_site(v, effective_state, use_site) {
                    return false;
                }
            }
        }
        true
    }

    fn step_use_site(&mut self, v: ValueId, state: TrackState, site: FieldRefUse<'_>) -> bool {
        match site {
            FieldRefUse::EdgeArg(param) => {
                if state == TrackState::DirectRef && self.verified_dyn_vals.contains(&v) {
                    self.verified_dyn_vals.insert(param);
                }
                self.queue.push((param, state));
                true
            }
            FieldRefUse::Return => {
                self.allow_return
                    && !matches!(
                        state,
                        TrackState::RefToWrappedAgg(_) | TrackState::WrappedRefToAgg(_)
                    )
            }
            FieldRefUse::Escape => false,
            FieldRefUse::Op(op) => match state {
                TrackState::WrappedInAgg(mask) => self.step_wrapped_in_agg(v, mask, op),
                TrackState::DirectRef => self.step_direct_ref(v, op),
                TrackState::RefToWrappedAgg(mask) => self.step_ref_to_wrapped_agg(v, mask, op),
                TrackState::WrappedRefToAgg(mask) => self.step_wrapped_ref_to_agg(v, mask, op),
            },
        }
    }

    fn push_loaded_ty_state(&mut self, r: ValueId) -> bool {
        let Some(r_ty) = self.env.func.ty(r) else {
            return false;
        };
        let table = self.env.table;
        if is_owned_box_ty(table, r_ty) {
            if ty_may_contain_tracked_ref(table, r_ty) {
                self.queue
                    .push((r, TrackState::RefToWrappedAgg(ALL_FIELDS)));
            }
        } else if is_ref_or_raw_ptr(table, r_ty) {
            self.queue.push((r, TrackState::DirectRef));
        } else if ty_may_contain_tracked_ref(table, r_ty) {
            self.queue.push((r, TrackState::WrappedInAgg(ALL_FIELDS)));
        }
        true
    }

    fn classify_result_state(&self, r: ValueId) -> Result<Option<(ValueId, TrackState)>, ()> {
        let Some(r_ty) = self.env.func.ty(r) else {
            return Err(());
        };
        let table = self.env.table;
        if is_owned_box_ty(table, r_ty) {
            if ty_may_contain_tracked_ref(table, r_ty) {
                Ok(Some((r, TrackState::RefToWrappedAgg(ALL_FIELDS))))
            } else {
                Ok(None)
            }
        } else if is_ref_or_raw_ptr(table, r_ty) {
            Ok(Some((r, TrackState::DirectRef)))
        } else if ty_may_contain_tracked_ref(table, r_ty) {
            Ok(Some((r, TrackState::WrappedInAgg(ALL_FIELDS))))
        } else {
            Ok(None)
        }
    }

    fn record_drop_dep(&mut self, drop_ref: DirectItemRef, deep: bool) -> bool {
        if let Some(oracle) = self.env.oracle {
            let Some(pre_idx) = oracle.pre_abi_arg_index(drop_ref.item, 0) else {
                return false;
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
            return !matches!(
                oracle.lookup_direct(drop_ref.item, drop_ref.link_name, slot_idx),
                StdOpArgAddrMode::MayObserveOrEscape
            );
        }
        let Some(callee_str) = self.env.interns.str(drop_ref.link_name) else {
            return false;
        };
        self.deps.insert(FieldRefCallDep {
            callee: JsName::new(callee_str.to_owned()),
            arg_idx: if deep { DEEP_PARAM0_SLOT as u8 } else { 0 },
            needs_no_ret: false,
        });
        true
    }

    fn record_formatter_dep(&mut self, callee: JsName, slot_idx: usize) -> bool {
        if let Some(oracle) = self.env.oracle {
            return oracle.lookup_name(callee.as_str(), slot_idx) == StdOpArgAddrMode::NoAddrNoRet;
        }
        self.deps.insert(FieldRefCallDep {
            callee,
            arg_idx: slot_idx as u8,
            needs_no_ret: true,
        });
        true
    }

    fn record_unsize_dep(
        &mut self,
        concrete: TypeId,
        peeled: TypeId,
        principal: DefinitionId,
        is_deep: bool,
    ) -> bool {
        if let Some(oracle) = self.env.oracle {
            return oracle.lookup_unsize(concrete, peeled, principal, is_deep);
        }
        self.unsize_deps.insert(AddrFreeUnsizeDep {
            concrete,
            peeled,
            principal,
            is_deep,
        });
        true
    }

    fn step_direct_or_wrapped_drop(
        &mut self,
        root: Root,
        path: &[Proj],
        drop_ref: DirectItemRef,
    ) -> bool {
        let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
        if derefs >= 2 {
            // Drops an inner loaded pointer target (separate allocation).
            true
        } else if derefs == 1 {
            self.record_drop_dep(drop_ref, false)
        } else {
            let need_deep = match projected_place_ty(self.env.func, self.env.table, root, path) {
                Some(dt) => ty_may_contain_tracked_ref(self.env.table, dt),
                None => true,
            };
            if need_deep {
                self.record_drop_dep(drop_ref, true)
            } else {
                true
            }
        }
    }

    fn step_direct_or_wrapped_view(
        &mut self,
        op: &Op,
        path: &[Proj],
        preserve_mask: Option<u64>,
    ) -> bool {
        let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
        if derefs >= 2 {
            // Dereferences an inner loaded pointer (separate allocation).
            true
        } else if derefs == 1 {
            if let Some(r) = op.result {
                self.queue.push((r, TrackState::DirectRef));
            }
            true
        } else if let Some(r) = op.result {
            let Some(r_ty) = self.env.func.ty(r) else {
                return false;
            };
            let table = self.env.table;
            let needs_track = value::pointee_of(table, table.peeled(r_ty))
                .is_none_or(|pt| ty_may_contain_tracked_ref(table, pt));
            if needs_track {
                let next_mask = if path.is_empty() {
                    preserve_mask.unwrap_or(ALL_FIELDS)
                } else {
                    ALL_FIELDS
                };
                self.queue.push((r, TrackState::RefToWrappedAgg(next_mask)));
            }
            true
        } else {
            true
        }
    }

    fn step_cell_store_direct(&mut self, cell: CellId) -> bool {
        let Some(cu) = self.env.aux.cell_uses.get(cell.0 as usize) else {
            return false;
        };
        if !self.seen_cells_direct.insert(cell) {
            return true;
        }
        self.queue
            .extend(cu.loads.iter().map(|&l| (l, TrackState::DirectRef)));
        for &(res, derefs, needs_track, _) in &cu.views {
            if derefs == 0 {
                if needs_track {
                    self.queue
                        .push((res, TrackState::RefToWrappedAgg(ALL_FIELDS)));
                }
            } else if derefs == 1 {
                self.queue.push((res, TrackState::DirectRef));
            }
        }
        for &drop_entry in &cu.drops {
            match drop_entry {
                CellDropRef::Indirect => return false,
                CellDropRef::Direct {
                    drop_ref,
                    derefs,
                    need_deep,
                    ..
                } => {
                    if derefs == 1 {
                        if !self.record_drop_dep(drop_ref, false) {
                            return false;
                        }
                    } else if derefs == 0 && need_deep && !self.record_drop_dep(drop_ref, true) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn step_cell_store_wrapped(&mut self, cell: CellId, mask: u64) -> bool {
        let Some(cu) = self.env.aux.cell_uses.get(cell.0 as usize) else {
            return false;
        };
        let Some(seen_slot) = self.seen_cells_wrapped.get_mut(cell.0 as usize) else {
            return false;
        };
        let new_mask = mask & !*seen_slot;
        if new_mask == 0 {
            return true;
        }
        *seen_slot |= new_mask;
        self.queue.extend(
            cu.loads
                .iter()
                .map(|&l| (l, TrackState::WrappedInAgg(new_mask))),
        );
        for &(res, derefs, needs_track, first_field_bit) in &cu.views {
            if let Some(bit) = first_field_bit {
                if (bit & new_mask) == 0 {
                    continue;
                }
            }
            if derefs == 0 {
                if needs_track {
                    let next_mask = if first_field_bit.is_some() {
                        ALL_FIELDS
                    } else {
                        new_mask
                    };
                    self.queue
                        .push((res, TrackState::RefToWrappedAgg(next_mask)));
                }
            } else if derefs == 1 {
                self.queue.push((res, TrackState::DirectRef));
            }
        }
        for &drop_entry in &cu.drops {
            match drop_entry {
                CellDropRef::Indirect => return false,
                CellDropRef::Direct {
                    drop_ref,
                    derefs,
                    need_deep,
                    first_field_bit,
                } => {
                    if let Some(bit) = first_field_bit {
                        if (bit & new_mask) == 0 {
                            continue;
                        }
                    }
                    if derefs == 1 {
                        if !self.record_drop_dep(drop_ref, false) {
                            return false;
                        }
                    } else if derefs == 0 && need_deep && !self.record_drop_dep(drop_ref, true) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn step_cell_store_wrapped_ref(&mut self, cell: CellId, mask: u64) -> bool {
        let Some(cu) = self.env.aux.cell_uses.get(cell.0 as usize) else {
            return false;
        };
        let Some(seen_slot) = self.seen_cells_wrapped_ref.get_mut(cell.0 as usize) else {
            return false;
        };
        let new_mask = mask & !*seen_slot;
        if new_mask == 0 {
            return true;
        }
        *seen_slot |= new_mask;
        self.queue.extend(
            cu.loads
                .iter()
                .map(|&l| (l, TrackState::WrappedRefToAgg(new_mask))),
        );
        for &(res, derefs, needs_track, first_field_bit) in &cu.views {
            if let Some(bit) = first_field_bit {
                if (bit & new_mask) == 0 {
                    continue;
                }
            }
            if derefs >= 3 {
                continue;
            }
            if first_field_bit.is_some() && derefs == 2 {
                self.queue.push((res, TrackState::DirectRef));
            } else if first_field_bit.is_some() && derefs == 1 {
                if needs_track {
                    self.queue
                        .push((res, TrackState::RefToWrappedAgg(ALL_FIELDS)));
                }
            } else {
                return false;
            }
        }
        for &drop_entry in &cu.drops {
            match drop_entry {
                CellDropRef::Indirect => return false,
                CellDropRef::Direct {
                    first_field_bit: Some(bit),
                    ..
                } if (bit & new_mask) == 0 => {}
                CellDropRef::Direct { .. } => return false,
            }
        }
        true
    }

    fn record_fmt_placeholder_sinks(&mut self, op: &Op, slot_idx: usize) -> bool {
        let Some(r) = op.result else {
            return false;
        };
        let mut fmts = Vec::new();
        if !self.env.collect_fmt_placeholder_formatters(r, &mut fmts) {
            return false;
        }
        for callee in fmts {
            if !self.record_formatter_dep(callee, slot_idx) {
                return false;
            }
        }
        true
    }

    fn try_direct_fmt_placeholder_aggregate(
        &mut self,
        v: ValueId,
        ty: TypeId,
        variant: u32,
        fields: &[ValueId],
        slot_idx: usize,
    ) -> Option<bool> {
        let (value_idx, formatter_idx) = is_core_fmt_placeholder(
            self.env.table,
            self.env.interns,
            self.env.std_crate_ids,
            ty,
            variant,
        )?;
        if fields.get(value_idx) != Some(&v)
            || fields.get(formatter_idx) == Some(&v)
            || fields
                .iter()
                .enumerate()
                .any(|(i, &f)| i != value_idx && f == v)
        {
            return Some(false);
        }
        let Some(fmt_name) = resolve_formatter_fn_name(
            self.env.aux,
            self.env.func,
            self.env.table,
            self.env.interns,
            fields[formatter_idx],
        ) else {
            return Some(false);
        };
        Some(self.record_formatter_dep(fmt_name, slot_idx))
    }

    fn step_wrapped_in_agg(&mut self, v: ValueId, mask: u64, op: &Op) -> bool {
        let table = self.env.table;
        let func = self.env.func;
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) if *u == v => {
                if let Some(r) = op.result {
                    self.queue.push((r, TrackState::WrappedInAgg(mask)));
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
                if let Some(Proj::Field { field, .. }) = path.first() {
                    if let Some(bit) = func
                        .ty(v)
                        .and_then(|ty| product_field_bit(table, ty, *field))
                    {
                        if (mask & bit) == 0 {
                            return true;
                        }
                    }
                }
                self.step_direct_or_wrapped_drop(*root, path, *drop_ref)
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
                if let Some(Proj::Field { field, .. }) = path.first() {
                    if let Some(bit) = func
                        .ty(v)
                        .and_then(|ty| product_field_bit(table, ty, *field))
                    {
                        if (mask & bit) == 0 {
                            return true;
                        }
                    }
                }
                self.step_direct_or_wrapped_view(op, path, Some(mask))
            }
            OpKind::CellStore { cell, v: val } if *val == v => {
                self.step_cell_store_wrapped(*cell, mask)
            }
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } => {
                let Some(_) = aggregate_track_state(table, *ty, AddrTrackState::WrappedInAgg)
                else {
                    return false;
                };
                if let Some(r) = op.result {
                    let next_mask =
                        aggregate_field_mask(table, *ty, *variant, *active_field, fields, v);
                    self.queue.push((r, TrackState::WrappedInAgg(next_mask)));
                }
                true
            }
            OpKind::Intrinsic { name, args, .. }
                if is_select_unpredictable_branch(self.env.interns, *name, args, v) =>
            {
                if let Some(r) = op.result {
                    self.queue.push((r, TrackState::WrappedInAgg(mask)));
                }
                true
            }
            OpKind::Intrinsic { name, .. }
                if matches!(
                    self.env.interns.str(*name),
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
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: u,
                ..
            } if *u == v => {
                if let Some(r) = op.result {
                    self.queue.push((r, TrackState::WrappedInAgg(mask)));
                }
                true
            }
            OpKind::Field {
                base,
                variant,
                field,
            } if *base == v => {
                if variant.is_none() {
                    if let Some(bit) = func
                        .ty(v)
                        .and_then(|ty| product_field_bit(table, ty, *field))
                    {
                        if (mask & bit) == 0 {
                            return true;
                        }
                    }
                }
                op.result.is_none_or(|r| self.push_loaded_ty_state(r))
            }
            OpKind::Call { .. } => self.handle_call_dep(op, v, TrackState::WrappedInAgg(mask)),
            OpKind::Host { payload, args } => {
                self.handle_host_dep(op, payload, args, None, v, TrackState::WrappedInAgg(mask))
            }
            _ => false,
        }
    }

    fn step_wrapped_ref_to_agg(&mut self, v: ValueId, mask: u64, op: &Op) -> bool {
        let table = self.env.table;
        let func = self.env.func;
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) if *u == v => {
                if let Some(r) = op.result {
                    self.queue.push((r, TrackState::WrappedRefToAgg(mask)));
                }
                true
            }
            OpKind::Discriminant(base) if *base == v => true,
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            OpKind::Drop {
                root: Root::Value(rv),
                path,
                ..
            } if *rv == v && !path_uses_value(path, v) => {
                if let Some(Proj::Field { field, .. }) = path.first() {
                    if let Some(bit) = func
                        .ty(v)
                        .and_then(|ty| product_field_bit(table, ty, *field))
                    {
                        if (mask & bit) == 0 {
                            return true;
                        }
                    }
                }
                false
            }
            OpKind::Field {
                base,
                variant,
                field,
            } if *base == v => {
                if variant.is_none() {
                    if let Some(bit) = func
                        .ty(v)
                        .and_then(|ty| product_field_bit(table, ty, *field))
                    {
                        if (mask & bit) == 0 {
                            return true;
                        }
                    }
                }
                let Some(r) = op.result else {
                    return true;
                };
                let Some(r_ty) = func.ty(r) else {
                    return false;
                };
                if is_owned_box_ty(table, r_ty) {
                    !ty_may_contain_tracked_ref(table, r_ty)
                } else if is_ref_or_raw_ptr(table, r_ty) {
                    self.queue
                        .push((r, TrackState::RefToWrappedAgg(ALL_FIELDS)));
                    true
                } else if ty_may_contain_tracked_ref(table, r_ty) {
                    self.queue
                        .push((r, TrackState::WrappedRefToAgg(ALL_FIELDS)));
                    true
                } else {
                    true
                }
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
                let Some(Proj::Field { field, .. }) = path.first() else {
                    return false;
                };
                if let Some(bit) = func
                    .ty(v)
                    .and_then(|ty| product_field_bit(table, ty, *field))
                {
                    if (mask & bit) == 0 {
                        return true;
                    }
                }
                let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                if derefs >= 3 {
                    true
                } else if derefs == 2 {
                    if let Some(r) = op.result {
                        self.queue.push((r, TrackState::DirectRef));
                    }
                    true
                } else if derefs == 1 {
                    if let Some(r) = op.result {
                        let Some(r_ty) = func.ty(r) else {
                            return false;
                        };
                        let needs_track = value::pointee_of(table, table.peeled(r_ty))
                            .is_none_or(|pt| ty_may_contain_tracked_ref(table, pt));
                        if needs_track {
                            self.queue
                                .push((r, TrackState::RefToWrappedAgg(ALL_FIELDS)));
                        }
                    }
                    true
                } else {
                    false
                }
            }
            OpKind::CellStore { cell, v: val } if *val == v => {
                self.step_cell_store_wrapped_ref(*cell, mask)
            }
            OpKind::Intrinsic { name, args, .. }
                if is_select_unpredictable_branch(self.env.interns, *name, args, v) =>
            {
                if let Some(r) = op.result {
                    self.queue.push((r, TrackState::WrappedRefToAgg(mask)));
                }
                true
            }
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: u,
                ..
            } if *u == v => {
                if let Some(r) = op.result {
                    self.queue.push((r, TrackState::WrappedRefToAgg(mask)));
                }
                true
            }
            _ => false,
        }
    }

    fn step_direct_ref(&mut self, v: ValueId, op: &Op) -> bool {
        let table = self.env.table;
        let func = self.env.func;
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) if *u == v => {
                if let Some(r) = op.result {
                    if self.verified_dyn_vals.contains(&v) {
                        self.verified_dyn_vals.insert(r);
                    }
                    self.queue.push((r, TrackState::DirectRef));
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
                self.step_direct_or_wrapped_drop(*root, path, *drop_ref)
            }
            OpKind::BorrowView {
                root: Root::Value(rv),
                path,
                mutable,
            } if *rv == v && !path_uses_value(path, v) => {
                if !*mutable
                    && path.as_slice() == [Proj::Deref]
                    && self.verified_dyn_vals.contains(&v)
                {
                    if let Some(r) = op.result {
                        self.verified_dyn_vals.insert(r);
                    }
                }
                self.step_direct_or_wrapped_view(op, path, None)
            }
            OpKind::RawView {
                root: Root::Value(rv),
                path,
                ..
            } if *rv == v && !path_uses_value(path, v) => {
                self.step_direct_or_wrapped_view(op, path, None)
            }
            OpKind::CellStore { cell, v: val } if *val == v => self.step_cell_store_direct(*cell),
            OpKind::Field { base, .. }
                if *base == v
                    && matches!(
                        func.ty(v).and_then(|t| table.get(t)).map(|d| &d.kind),
                        Some(TypeKind::Adt { .. })
                    ) =>
            {
                op.result.is_none_or(|r| self.push_loaded_ty_state(r))
            }
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } => {
                if let Some(ok) =
                    self.try_direct_fmt_placeholder_aggregate(v, *ty, *variant, fields, 0)
                {
                    return ok;
                }
                let Some(next) = aggregate_track_state(table, *ty, AddrTrackState::DirectRef)
                else {
                    return false;
                };
                if let Some(r) = op.result {
                    let state = match next {
                        AddrTrackState::DirectRef => TrackState::DirectRef,
                        AddrTrackState::WrappedInAgg => {
                            let mask = aggregate_field_mask(
                                table,
                                *ty,
                                *variant,
                                *active_field,
                                fields,
                                v,
                            );
                            TrackState::WrappedInAgg(mask)
                        }
                        AddrTrackState::RefToWrappedAgg => TrackState::RefToWrappedAgg(ALL_FIELDS),
                    };
                    self.queue.push((r, state));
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
                    self.queue.push((r, TrackState::DirectRef));
                }
                true
            }
            OpKind::SliceView { ptr, len }
                if *ptr == v
                    && *len != v
                    && func.ty(v).is_some_and(|ty| value::is_raw(table, ty)) =>
            {
                if let Some(r) = op.result {
                    self.queue.push((r, TrackState::DirectRef));
                }
                true
            }
            OpKind::Cast {
                kind,
                v: u,
                from,
                to,
            } if *u == v => self.step_direct_ref_cast(op, *kind, *from, *to, v),
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 1
                    && args[0] == v
                    && matches!(
                        self.env.interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
            {
                let (Some(from), Some(to)) = (func.ty(v), op.result.and_then(|r| func.ty(r)))
                else {
                    return false;
                };
                self.step_direct_ref_cast(op, CastKind::Transmute, from, to, v)
            }
            OpKind::Intrinsic { name, args, .. }
                if is_select_unpredictable_branch(self.env.interns, *name, args, v) =>
            {
                if let Some(r) = op.result {
                    if self.verified_dyn_vals.contains(&v) {
                        self.verified_dyn_vals.insert(r);
                    }
                    self.queue.push((r, TrackState::DirectRef));
                }
                true
            }
            OpKind::Intrinsic { name, args, .. }
                if is_addr_free_intrinsic(self.env.interns, *name, args, v) =>
            {
                true
            }
            OpKind::Call { .. } => self.handle_call_dep(op, v, TrackState::DirectRef),
            OpKind::Host { payload, args } => {
                self.handle_host_dep(op, payload, args, None, v, TrackState::DirectRef)
            }
            _ => false,
        }
    }

    fn step_direct_ref_cast(
        &mut self,
        op: &Op,
        kind: CastKind,
        from: TypeId,
        to: TypeId,
        src: ValueId,
    ) -> bool {
        let table = self.env.table;
        if kind == CastKind::Subtype {
            if let Some(r) = op.result {
                if self.verified_dyn_vals.contains(&src) {
                    self.verified_dyn_vals.insert(r);
                }
                self.queue.push((r, TrackState::DirectRef));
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
                self.queue.push((r, TrackState::DirectRef));
            }
            return true;
        }
        if matches!(kind, CastKind::PtrToPtr | CastKind::PointerCoercion) {
            if let Some(wrapper_ty) = single_field_ref_to_raw_wrapper(table, from, to) {
                if let Some(r) = op.result {
                    if let Some(peeled_uses) =
                        collect_wrapper_peel_uses(self.env.uses, table, r, wrapper_ty)
                    {
                        for pr in peeled_uses {
                            self.queue.push((pr, TrackState::DirectRef));
                        }
                        return true;
                    }
                }
            }
        }
        if kind == CastKind::PointerCoercion {
            if let Some((concrete, peeled, principal)) = shared_dyn_unsize_target(table, from, to) {
                if !self.record_unsize_dep(concrete, peeled, principal, false) {
                    return false;
                }
                if let Some(r) = op.result {
                    self.verified_dyn_vals.insert(r);
                    self.queue.push((r, TrackState::DirectRef));
                }
                return true;
            }
        }
        if matches!(kind, CastKind::PtrToPtr | CastKind::Transmute)
            && is_addr_free_same_raw_ptr_cast(table, from, to)
        {
            if let Some(r) = op.result {
                self.queue.push((r, TrackState::DirectRef));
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

    fn step_ref_to_wrapped_agg(&mut self, v: ValueId, mask: u64, op: &Op) -> bool {
        let table = self.env.table;
        let func = self.env.func;
        let interns = self.env.interns;
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) if *u == v => {
                if let Some(r) = op.result {
                    self.queue.push((r, TrackState::RefToWrappedAgg(mask)));
                }
                true
            }
            OpKind::Deref(ptr) if *ptr == v => {
                let Some(r) = op.result else {
                    return true;
                };
                if mask != ALL_FIELDS {
                    let Some(r_ty) = func.ty(r) else {
                        return false;
                    };
                    if !is_ref_or_raw_ptr(table, r_ty)
                        && product_field_bit(table, r_ty, 0).is_some()
                    {
                        self.queue.push((r, TrackState::WrappedInAgg(mask)));
                        return true;
                    }
                }
                self.push_loaded_ty_state(r)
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
                if path.first() == Some(&Proj::Deref) {
                    if let Some(Proj::Field { field, .. }) = path.get(1) {
                        if let Some(bit) = func
                            .ty(v)
                            .and_then(|ty| value::pointee_of(table, table.peeled(ty)))
                            .and_then(|pt| product_field_bit(table, pt, *field))
                        {
                            if (mask & bit) == 0 {
                                return true;
                            }
                        }
                    }
                }
                let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                if derefs == 0 || derefs >= 3 {
                    // 0 derefs drops the reference itself (no-op); >= 3 drops a separate
                    // allocation loaded through the tracked reference.
                    true
                } else if derefs == 2 {
                    self.record_drop_dep(*drop_ref, false)
                } else {
                    let need_deep = match projected_place_ty(func, table, *root, path) {
                        Some(dt) => ty_may_contain_tracked_ref(table, dt),
                        None => true,
                    };
                    if need_deep {
                        self.record_drop_dep(*drop_ref, true)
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
                let Some(seen_slot) = self.seen_cells_ref_wrapped.get_mut(cell.0 as usize) else {
                    return false;
                };
                let new_mask = mask & !*seen_slot;
                if new_mask != 0 {
                    *seen_slot |= new_mask;
                    self.queue.extend(
                        reads
                            .iter()
                            .map(|&l| (l, TrackState::RefToWrappedAgg(new_mask))),
                    );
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
                if let Some(Proj::Field { field, .. }) = path.get(1) {
                    if let Some(bit) = func
                        .ty(v)
                        .and_then(|ty| value::pointee_of(table, table.peeled(ty)))
                        .and_then(|pt| product_field_bit(table, pt, *field))
                    {
                        if (mask & bit) == 0 {
                            return true;
                        }
                    }
                }
                let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                if derefs >= 3 {
                    // Dereferences a separate allocation beyond the tracked ref.
                    true
                } else if derefs == 2 {
                    if let Some(r) = op.result {
                        self.queue.push((r, TrackState::DirectRef));
                    }
                    true
                } else if let Some(r) = op.result {
                    let Some(r_ty) = func.ty(r) else {
                        return false;
                    };
                    let needs_track = value::pointee_of(table, table.peeled(r_ty))
                        .is_none_or(|pt| ty_may_contain_tracked_ref(table, pt));
                    if needs_track {
                        let next_mask = if path.as_slice() == [Proj::Deref] {
                            mask
                        } else {
                            ALL_FIELDS
                        };
                        self.queue.push((r, TrackState::RefToWrappedAgg(next_mask)));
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
            } if *u == v => self.step_ref_wrapped_cast(op, *kind, *from, *to, mask),
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 1
                    && args[0] == v
                    && matches!(
                        interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
            {
                let (Some(from), Some(to)) = (func.ty(v), op.result.and_then(|r| func.ty(r)))
                else {
                    return false;
                };
                self.step_ref_wrapped_cast(op, CastKind::Transmute, from, to, mask)
            }
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } => {
                if let Some(ok) = self.try_direct_fmt_placeholder_aggregate(
                    v,
                    *ty,
                    *variant,
                    fields,
                    DEEP_PARAM0_SLOT,
                ) {
                    return ok;
                }
                if is_raw_ptr_or_non_null(table, *ty) {
                    return self.record_fmt_placeholder_sinks(op, DEEP_PARAM0_SLOT);
                }
                if *variant == 0
                    && active_field.is_none()
                    && product_field_bit(table, *ty, 0).is_some()
                {
                    if let Some(r) = op.result {
                        let next_mask =
                            aggregate_field_mask(table, *ty, *variant, *active_field, fields, v);
                        self.queue.push((r, TrackState::WrappedRefToAgg(next_mask)));
                    }
                    return true;
                }
                false
            }
            OpKind::Intrinsic { name, args, .. }
                if is_select_unpredictable_branch(interns, *name, args, v) =>
            {
                if let Some(r) = op.result {
                    self.queue.push((r, TrackState::RefToWrappedAgg(mask)));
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
            OpKind::Call { .. } => self.handle_call_dep(op, v, TrackState::RefToWrappedAgg(mask)),
            _ => false,
        }
    }

    fn step_ref_wrapped_cast(
        &mut self,
        op: &Op,
        kind: CastKind,
        from: TypeId,
        to: TypeId,
        mask: u64,
    ) -> bool {
        let table = self.env.table;
        if kind == CastKind::Subtype {
            if let Some(r) = op.result {
                self.queue.push((r, TrackState::RefToWrappedAgg(mask)));
            }
            return true;
        }
        if kind == CastKind::PointerCoercion {
            if let Some((concrete, peeled, principal)) = shared_dyn_unsize_target(table, from, to) {
                if !self.record_unsize_dep(concrete, peeled, principal, true) {
                    return false;
                }
                if let Some(r) = op.result {
                    self.verified_dyn_vals.insert(r);
                    self.queue.push((r, TrackState::DirectRef));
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
                let next_mask = if value::pointee_of(table, table.peeled(from))
                    == value::pointee_of(table, table.peeled(to))
                {
                    mask
                } else {
                    ALL_FIELDS
                };
                self.queue.push((r, TrackState::RefToWrappedAgg(next_mask)));
            }
            return true;
        }
        if matches!(
            kind,
            CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Transmute
        ) && !target_is_dynamic(table, to)
            && is_raw_ptr_or_non_null(table, to)
        {
            return self.record_fmt_placeholder_sinks(op, DEEP_PARAM0_SLOT);
        }
        false
    }

    fn handle_call_dep(&mut self, op: &Op, v: ValueId, input_state: TrackState) -> bool {
        if matches!(input_state, TrackState::WrappedRefToAgg(_)) {
            return false;
        }
        if let Some(oracle) = self.env.oracle {
            if input_state == TrackState::DirectRef
                && oracle.is_committed_fmt_kernel_arg_call(op, v)
            {
                return true;
            }
        }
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
            Some(r) => match self.classify_result_state(r) {
                Ok(st) => st,
                Err(()) => return false,
            },
        };

        // `&dyn Trait` / `&mut dyn Trait` virtual dispatch on a `DirectRef` receiver: in summary
        // extraction mode every creation site proves all concrete vtable methods are `NoAddrNoRet`
        // on `param 0`; in local oracle mode we require `v` itself to originate from a verified
        // `shared_dyn_unsize_target` inside this function.
        if matches!(callee, RCallee::Virtual { .. })
            && matches!(semantic, CallSemantic::Ordinary)
            && input_state == TrackState::DirectRef
            && args.first() == Some(&v)
            && !args[1..].contains(&v)
            && (self.env.oracle.is_none() || self.verified_dyn_vals.contains(&v))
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
            let pre_idx = match (self.env.oracle, callee) {
                (Some(oracle), RCallee::Direct { item, .. }) => {
                    let Some(pi) = oracle.pre_abi_arg_index(*item, arg_idx) else {
                        return false;
                    };
                    pi
                }
                _ => arg_idx,
            };
            match semantic {
                CallSemantic::Standard(std_op) => {
                    let mode = match input_state {
                        TrackState::DirectRef => std_op_addr_free_arg_mode(*std_op, pre_idx),
                        TrackState::RefToWrappedAgg(_) if pre_idx == 0 => {
                            std_op_deep_param0_addr_mode(*std_op)
                        }
                        TrackState::WrappedInAgg(_)
                        | TrackState::RefToWrappedAgg(_)
                        | TrackState::WrappedRefToAgg(_) => StdOpArgAddrMode::MayObserveOrEscape,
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
                            let Some(slot) = direct_call_arg_slot(input_state, pre_idx) else {
                                return false;
                            };
                            if let Some(oracle) = self.env.oracle {
                                let RCallee::Direct { item, link_name } = callee else {
                                    return false;
                                };
                                match oracle.lookup_direct(*item, *link_name, usize::from(slot)) {
                                    StdOpArgAddrMode::NoAddrNoRet => {}
                                    StdOpArgAddrMode::NoAddrMayRet => std_may_ret = true,
                                    StdOpArgAddrMode::MayObserveOrEscape => return false,
                                }
                            } else {
                                direct_arg_indices.push(slot);
                            }
                        }
                    }
                }
                CallSemantic::Ordinary => {
                    let Some(slot) = direct_call_arg_slot(input_state, pre_idx) else {
                        return false;
                    };
                    if let Some(oracle) = self.env.oracle {
                        let RCallee::Direct { item, link_name } = callee else {
                            return false;
                        };
                        match oracle.lookup_direct(*item, *link_name, usize::from(slot)) {
                            StdOpArgAddrMode::NoAddrNoRet => {}
                            StdOpArgAddrMode::NoAddrMayRet => std_may_ret = true,
                            StdOpArgAddrMode::MayObserveOrEscape => return false,
                        }
                    } else {
                        direct_arg_indices.push(slot);
                    }
                }
                CallSemantic::Host(payload) => {
                    let callee_item = match callee {
                        RCallee::Direct { item, .. } => Some(*item),
                        _ => None,
                    };
                    return self.handle_host_dep(op, payload, args, callee_item, v, input_state);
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

    fn handle_host_dep(
        &mut self,
        op: &Op,
        payload: &HostPayload,
        args: &[ValueId],
        callee_item: Option<ItemId>,
        v: ValueId,
        input_state: TrackState,
    ) -> bool {
        let intrinsic = match payload {
            HostPayload::Marker { section, .. } => self
                .env
                .interns
                .str(*section)
                .and_then(HostIntrinsic::from_section),
            HostPayload::Map { marker } => self
                .env
                .interns
                .str(*marker)
                .and_then(MapIntrinsic::from_marker)
                .map(HostIntrinsic::Map),
            HostPayload::Extern(_) => {
                // `#[js_extern]` marshals every argument through `host_argument`: immutable `&str`
                // and scalar primitives are value-copied to detached JS primitives without
                // observing `_boxes` or returning the Rust pointer/slice carrier.
                if !matches!(input_state, TrackState::DirectRef) {
                    return false;
                }
                let mut matched = false;
                for &arg in args {
                    if arg != v {
                        continue;
                    }
                    matched = true;
                    if !self
                        .env
                        .func
                        .ty(arg)
                        .is_some_and(|ty| is_value_copied_host_arg_ty(self.env.table, ty))
                    {
                        return false;
                    }
                }
                return matched;
            }
            HostPayload::Block(_) => None,
        };
        let Some(intrinsic) = intrinsic else {
            return false;
        };
        let result_state = match op.result {
            None => None,
            Some(r) => match self.classify_result_state(r) {
                Ok(st) => st,
                Err(()) => return false,
            },
        };
        match input_state {
            TrackState::DirectRef => {
                let mut matched = false;
                let mut may_ret = false;
                for (arg_idx, &arg) in args.iter().enumerate() {
                    if arg != v {
                        continue;
                    }
                    matched = true;
                    let pre_idx = match (self.env.oracle, callee_item) {
                        (Some(oracle), Some(item)) => {
                            let Some(pi) = oracle.pre_abi_arg_index(item, arg_idx) else {
                                return false;
                            };
                            pi
                        }
                        _ => arg_idx,
                    };
                    match host_intrinsic_addr_free_arg_mode_for_ty(
                        self.env.table,
                        intrinsic,
                        pre_idx,
                        self.env.func.ty(arg),
                    ) {
                        StdOpArgAddrMode::NoAddrNoRet => {}
                        StdOpArgAddrMode::NoAddrMayRet => may_ret = true,
                        StdOpArgAddrMode::MayObserveOrEscape => return false,
                    }
                }
                if !matched {
                    return false;
                }
                if may_ret {
                    if let Some((r, st)) = result_state {
                        self.queue.push((r, st));
                    }
                }
                true
            }
            TrackState::WrappedInAgg(_) => {
                if !matches!(intrinsic, HostIntrinsic::BoxRef | HostIntrinsic::BoxMut)
                    || args.len() != 2
                    || args[1] != v
                    || args[0] == v
                {
                    return false;
                }
                let Some(oracle) = self.env.oracle else {
                    return false;
                };
                let Some(closure_ty) = self.env.func.ty(v) else {
                    return false;
                };
                let peeled = self.env.table.peeled(closure_ty);
                let Some(desc) = self.env.table.get(peeled) else {
                    return false;
                };
                if desc.layout.needs_drop() || !matches!(desc.kind, TypeKind::Closure { .. }) {
                    return false;
                }
                match oracle.lookup_box_borrow_closure(closure_ty) {
                    StdOpArgAddrMode::NoAddrNoRet => true,
                    StdOpArgAddrMode::NoAddrMayRet => {
                        if let Some((r, st)) = result_state {
                            self.queue.push((r, st));
                        }
                        true
                    }
                    StdOpArgAddrMode::MayObserveOrEscape => false,
                }
            }
            TrackState::RefToWrappedAgg(_) | TrackState::WrappedRefToAgg(_) => false,
        }
    }
}

fn aggregate_field_mask(
    table: &TypeTable,
    ty: TypeId,
    variant: u32,
    active_field: Option<u32>,
    fields: &[ValueId],
    v: ValueId,
) -> u64 {
    if variant != 0 || active_field.is_some() || product_field_bit(table, ty, 0).is_none() {
        return ALL_FIELDS;
    }
    let mut mask = 0u64;
    for (idx, &f) in fields.iter().enumerate() {
        if f != v {
            continue;
        }
        if idx >= 64 {
            return ALL_FIELDS;
        }
        mask |= 1u64 << idx;
    }
    if mask == 0 {
        ALL_FIELDS
    } else {
        mask
    }
}

fn direct_call_arg_slot(input_state: TrackState, arg_idx: usize) -> Option<u8> {
    match input_state {
        TrackState::RefToWrappedAgg(_) => (arg_idx == 0).then_some(DEEP_PARAM0_SLOT as u8),
        TrackState::DirectRef | TrackState::WrappedInAgg(_) => {
            (arg_idx < DEEP_PARAM0_SLOT).then_some(arg_idx as u8)
        }
        TrackState::WrappedRefToAgg(_) => None,
    }
}
