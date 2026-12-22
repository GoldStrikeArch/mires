//! Private `c(N)`-owned keyed cache container discovery and fail-closed non-escape analysis.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::HostIntrinsic;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    CellId, Func, Op, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{CallSemantic, CastKind, DropGlue, TypeId};
use crate::jir::types::TypeTable;
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::call_host_intrinsic;

use super::super::common::*;
use super::super::MAX_INTERPROC_CALLBACK_STATES;
use super::helpers::{
    collect_cache_obj_prop_schema, forward_trivial_alias_result, is_js_arg_prop_get,
    is_pure_cache_init_val, is_purely_returned_in_fn, js_arg_method_name, static_str_of,
    unique_block_param_arg, unwrap_trivial_value, CacheInitPropKind,
};

#[derive(Default)]
pub(in super::super) struct PrivateCacheIndex {
    pub(in super::super) array_stores: BTreeMap<(JsName, ValueId), BTreeSet<(usize, u32)>>,
    pub(in super::super) map_stores: BTreeMap<(JsName, ValueId), BTreeSet<(usize, u32)>>,
    pub(in super::super) boxed_entry_stores: BTreeMap<(JsName, ValueId), BTreeSet<(usize, u32)>>,
    pub(in super::super) retrieved_entries: BTreeMap<(usize, u32), BTreeSet<(JsName, ValueId)>>,
    pub(in super::super) call_site_kc_slots: BTreeMap<(JsName, RBlockId, usize), BTreeSet<usize>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum CacheObjRole {
    /// The cache object itself (possibly packed inside a Rust wrapper struct at `path`).
    Obj(SmallFieldPath),
    /// An array property `prop_id` extracted from the cache object, possibly packed at `path`.
    ArrProp(u32, SmallFieldPath),
    /// A JS `Map` property `prop_id` extracted from the cache object (or fresh `new Map()` stored
    /// into it), possibly packed at `path`.
    MapProp(u32, SmallFieldPath),
    /// A `[gen, entry]` wrapper returned by `Map.get(map, key)` on `prop_id`.
    MapBoxed(u32, SmallFieldPath),
}

impl CacheObjRole {
    fn push_field(self, f: u32) -> Option<Self> {
        match self {
            Self::Obj(p) => p.push(f).map(Self::Obj),
            Self::ArrProp(pid, p) => p.push(f).map(|np| Self::ArrProp(pid, np)),
            Self::MapProp(pid, p) => p.push(f).map(|np| Self::MapProp(pid, np)),
            Self::MapBoxed(pid, p) => p.push(f).map(|np| Self::MapBoxed(pid, np)),
        }
    }

    fn pop_field(self, f: u32) -> Option<Option<Self>> {
        match self {
            Self::Obj(p) if !p.is_empty() => {
                let (popped, exp) = p.pop()?;
                Some((exp == f).then_some(Self::Obj(popped)))
            }
            Self::ArrProp(pid, p) if !p.is_empty() => {
                let (popped, exp) = p.pop()?;
                Some((exp == f).then_some(Self::ArrProp(pid, popped)))
            }
            Self::MapProp(pid, p) if !p.is_empty() => {
                let (popped, exp) = p.pop()?;
                Some((exp == f).then_some(Self::MapProp(pid, popped)))
            }
            Self::MapBoxed(pid, p) if !p.is_empty() => {
                let (popped, exp) = p.pop()?;
                Some((exp == f).then_some(Self::MapBoxed(pid, popped)))
            }
            _ => None,
        }
    }

    const fn path(self) -> SmallFieldPath {
        match self {
            Self::Obj(p) | Self::ArrProp(_, p) | Self::MapProp(_, p) | Self::MapBoxed(_, p) => p,
        }
    }

    const fn with_path(self, p: SmallFieldPath) -> Self {
        match self {
            Self::Obj(_) => Self::Obj(p),
            Self::ArrProp(pid, _) => Self::ArrProp(pid, p),
            Self::MapProp(pid, _) => Self::MapProp(pid, p),
            Self::MapBoxed(pid, _) => Self::MapBoxed(pid, p),
        }
    }

    const fn is_direct(self) -> bool {
        self.path().is_empty()
    }
}

/// Program-level context and owner `c(N)` cache identity shared by private-cache seed audits.
pub(in super::super) struct PrivateCacheOwnerCtx<'a> {
    pub(in super::super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(in super::super) funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    pub(in super::super) items: &'a ItemIndex,
    pub(in super::super) owner_fn: &'a JsName,
    pub(in super::super) owner_cache_aliases: &'a BTreeSet<ValueId>,
}

/// Per-slot schema, seed values, and allowed indirect `SlotSet` sites for a private cache audit.
struct PrivateCacheSeedSpec<'a> {
    kc_slot: usize,
    schema: BTreeMap<String, CacheInitPropKind>,
    seeds: &'a [(JsName, ValueId)],
    allowed_indirect_slot_sets: &'a BTreeSet<(JsName, RBlockId, usize)>,
}

/// Audits a `c(N)` cache slot storing a fresh `ObjLit` container (such as a parent-owned
/// `KeyedCache`), proving fail-closed that the container, its array properties, and its `Map`
/// properties never escape `owner.owner_fn` (or its verified direct helpers), and collecting all
/// storage sites and all retrieved entry values per `(kc_slot, prop_id)`.
pub(in super::super) fn analyze_private_cache_slot(
    owner: &PrivateCacheOwnerCtx<'_>,
    kc_slot: usize,
    writes: &[(RBlockId, usize, ValueId)],
    reads: &[ValueId],
    index: &mut PrivateCacheIndex,
) {
    let (Some(Ok(owner_f)), Some(owner_interns)) = (
        owner.funcs.get(owner.owner_fn),
        owner
            .table
            .get(owner.owner_fn)
            .and_then(|it| it.jir.interns()),
    ) else {
        return;
    };
    let owner_du = build_defs_and_uses(owner_f);
    let mut schema: Option<BTreeMap<String, CacheInitPropKind>> = None;
    for &(_, _, wv) in writes {
        let Some(s) = collect_cache_obj_prop_schema(
            owner.table,
            owner.funcs,
            owner_f,
            owner_interns,
            &owner_du.defs,
            wv,
            true,
        ) else {
            return;
        };
        if let Some(prev) = &schema {
            if prev != &s {
                return;
            }
        } else {
            schema = Some(s);
        }
    }
    let Some(schema) = schema else {
        return;
    };
    let mut seeds: Vec<(JsName, ValueId)> = Vec::with_capacity(writes.len() + reads.len());
    for &(_, _, wv) in writes {
        seeds.push((owner.owner_fn.clone(), wv));
    }
    for &rv in reads {
        seeds.push((owner.owner_fn.clone(), rv));
    }
    let empty_indirect = BTreeSet::new();
    let spec = PrivateCacheSeedSpec {
        kc_slot,
        schema,
        seeds: &seeds,
        allowed_indirect_slot_sets: &empty_indirect,
    };
    analyze_private_cache_seeds(owner, spec, index);
}

fn analyze_private_cache_seeds(
    owner: &PrivateCacheOwnerCtx<'_>,
    spec: PrivateCacheSeedSpec<'_>,
    index: &mut PrivateCacheIndex,
) {
    if !spec
        .schema
        .values()
        .any(|k| matches!(k, CacheInitPropKind::Arr))
        || spec.seeds.is_empty()
    {
        return;
    }
    let mut analyzer = PrivateCacheSeedAnalyzer::new(owner, spec);
    if analyzer.run() && analyzer.verify_pending() {
        analyzer.commit_into(index);
    }
}

struct ActiveState<'a> {
    fname: &'a JsName,
    func: &'a Func,
    interns: &'a Interns,
    val: ValueId,
    role: CacheObjRole,
    stack: u32,
}

struct PrivateCacheSeedAnalyzer<'a> {
    owner: &'a PrivateCacheOwnerCtx<'a>,
    kc_slot: usize,
    schema: BTreeMap<String, CacheInitPropKind>,
    prop_ids: BTreeMap<String, u32>,
    allowed_indirect_slot_sets: &'a BTreeSet<(JsName, RBlockId, usize)>,
    du_cache: BTreeMap<JsName, DefsAndUses>,
    stacks: CallStackPool,
    visited: BTreeSet<(JsName, ValueId, CacheObjRole, u32)>,
    visited_roles: BTreeSet<(JsName, ValueId, CacheObjRole)>,
    visited_cells: BTreeSet<(JsName, CellId, CacheObjRole, u32)>,
    work: Vec<(JsName, ValueId, CacheObjRole, u32)>,
    /// Tracks scoped-callback `scope` parameter values (`CallbackScoped` arg 1's first JS param)
    /// whose callback body has already been audited with `MapBoxed(pid)` on its first JS argument.
    verified_scoped_cbs: BTreeSet<(JsName, ValueId)>,
    local_arr_stores: Vec<(JsName, ValueId, u32)>,
    local_map_stores: Vec<(JsName, ValueId, u32)>,
    local_boxed_stores: Vec<(JsName, ValueId, u32)>,
    local_retrieved: Vec<(u32, JsName, ValueId)>,
    local_call_sites: BTreeSet<(JsName, RBlockId, usize)>,
    pending_map_prop_sets: Vec<(JsName, ValueId)>,
    pending_map_cell_ptrs: Vec<(JsName, ValueId, u32)>,
    pending_map_cell_vals: Vec<(JsName, ValueId, u32)>,
}

impl<'a> PrivateCacheSeedAnalyzer<'a> {
    fn new(owner: &'a PrivateCacheOwnerCtx<'a>, spec: PrivateCacheSeedSpec<'a>) -> Self {
        let prop_ids: BTreeMap<String, u32> = spec
            .schema
            .keys()
            .enumerate()
            .map(|(i, k)| (k.clone(), i as u32))
            .collect();
        let mut this = Self {
            owner,
            kc_slot: spec.kc_slot,
            schema: spec.schema,
            prop_ids,
            allowed_indirect_slot_sets: spec.allowed_indirect_slot_sets,
            du_cache: BTreeMap::new(),
            stacks: CallStackPool::new(),
            visited: BTreeSet::new(),
            visited_roles: BTreeSet::new(),
            visited_cells: BTreeSet::new(),
            work: Vec::new(),
            verified_scoped_cbs: BTreeSet::new(),
            local_arr_stores: Vec::new(),
            local_map_stores: Vec::new(),
            local_boxed_stores: Vec::new(),
            local_retrieved: Vec::new(),
            local_call_sites: BTreeSet::new(),
            pending_map_prop_sets: Vec::new(),
            pending_map_cell_ptrs: Vec::new(),
            pending_map_cell_vals: Vec::new(),
        };
        for (seed_fn, seed_v) in spec.seeds {
            this.push_state(
                seed_fn.clone(),
                *seed_v,
                CacheObjRole::Obj(SmallFieldPath::empty()),
                CallStackPool::EMPTY,
            );
        }
        this
    }

    fn push_state(&mut self, fname: JsName, v: ValueId, role: CacheObjRole, stack: u32) {
        self.visited_roles.insert((fname.clone(), v, role));
        let st = (fname, v, role, stack);
        if self.visited.insert(st.clone()) {
            self.work.push(st);
        }
    }

    fn run(&mut self) -> bool {
        while let Some((fname, val, role, stack)) = self.work.pop() {
            if self.visited.len() > MAX_INTERPROC_CALLBACK_STATES * 2 {
                return false;
            }
            let (Some(Ok(func)), Some(interns)) = (
                self.owner.funcs.get(&fname),
                self.owner.table.get(&fname).and_then(|it| it.jir.interns()),
            ) else {
                return false;
            };
            if !self.du_cache.contains_key(&fname) {
                self.du_cache
                    .insert(fname.clone(), build_defs_and_uses(func));
            }
            let uses_copy: Vec<(RBlockId, usize)> = self.du_cache[&fname].uses[val].clone();
            let has_term_use = self.du_cache[&fname].term_uses[val];

            match role {
                CacheObjRole::ArrProp(pid, p) if p.is_empty() => {
                    self.local_arr_stores.push((fname.clone(), val, pid));
                }
                CacheObjRole::MapProp(pid, p) if p.is_empty() => {
                    self.local_map_stores.push((fname.clone(), val, pid));
                }
                CacheObjRole::MapBoxed(pid, p) if p.is_empty() => {
                    self.local_boxed_stores.push((fname.clone(), val, pid));
                }
                _ => {}
            }

            let st = ActiveState {
                fname: &fname,
                func,
                interns,
                val,
                role,
                stack,
            };
            if has_term_use && !self.step_term_uses(&st) {
                return false;
            }
            for (bi, oi) in uses_copy {
                let Some(op) = func.blocks[bi].op(oi) else {
                    return false;
                };
                if !self.step_op(&st, bi, oi, op) {
                    return false;
                }
            }
        }
        true
    }

    fn step_term_uses(&mut self, st: &ActiveState<'_>) -> bool {
        for block in &st.func.blocks {
            match &block.term {
                RTerm::Return(Some(rv)) if *rv == st.val => {
                    let Some((frame, parent_stack)) = self.stacks.pop(st.stack) else {
                        return false;
                    };
                    let caller_fn = frame.caller_fn.clone();
                    if let Some(res) = frame.call_res {
                        self.push_state(caller_fn, res, st.role, parent_stack);
                    }
                }
                RTerm::Throw(Some(rv)) if *rv == st.val => return false,
                RTerm::Switch { scrut, .. } if *scrut == st.val => return false,
                _ => {}
            }
            let mut edge_ok = true;
            let mut next_params = Vec::new();
            block.term.for_each_target(|target| {
                for (pos, &arg) in target.args.iter().enumerate() {
                    if arg == st.val {
                        if let Some(&param) = st.func.blocks[target.block].params.get(pos) {
                            next_params.push(param);
                        } else {
                            edge_ok = false;
                        }
                    }
                }
            });
            if !edge_ok {
                return false;
            }
            for param in next_params {
                self.push_state(st.fname.clone(), param, st.role, st.stack);
            }
        }
        true
    }

    fn step_proj_view(
        &mut self,
        st: &ActiveState<'_>,
        res: ValueId,
        root_ty: TypeId,
        proj: &[Proj],
    ) -> bool {
        if proj.is_empty() {
            self.push_state(st.fname.clone(), res, st.role, st.stack);
            return true;
        }
        let cur_p = st.role.path();
        match step_field_path_proj(&st.interns.types, root_ty, proj, cur_p) {
            ProjStepResult::Matched(next_p) => {
                self.push_state(st.fname.clone(), res, st.role.with_path(next_p), st.stack);
                true
            }
            ProjStepResult::SiblingField => true,
            ProjStepResult::SubFieldOfTarget | ProjStepResult::Unsupported => false,
        }
    }

    fn step_drop_glue(
        &mut self,
        st: &ActiveState<'_>,
        bi: RBlockId,
        oi: usize,
        glue: &DropGlue,
    ) -> bool {
        match glue {
            DropGlue::None => true,
            DropGlue::Direct(r) => {
                let Some(ds) = st.interns.str(r.link_name) else {
                    return false;
                };
                let dname = JsName::new(ds.to_owned());
                let Some(Ok(df)) = self.owner.funcs.get(&dname) else {
                    return false;
                };
                if is_empty_noop_fn(df) {
                    return true;
                }
                let Some(&p0) = df.params().first() else {
                    return false;
                };
                let Some(next_stack) = self.stacks.push(
                    st.stack,
                    CallFrame {
                        caller_fn: st.fname.clone(),
                        call_bi: bi,
                        call_oi: oi,
                        call_res: None,
                    },
                ) else {
                    return false;
                };
                self.push_state(dname, p0, st.role, next_stack);
                true
            }
            DropGlue::Dynamic => false,
        }
    }

    fn step_cell_store(
        &mut self,
        st: &ActiveState<'_>,
        bi: RBlockId,
        oi: usize,
        cell: CellId,
    ) -> bool {
        if !self
            .visited_cells
            .insert((st.fname.clone(), cell, st.role, st.stack))
        {
            return true;
        }
        for cblk in &st.func.blocks {
            for cop in cblk.all_ops() {
                match &cop.kind {
                    OpKind::CellAlloc(c) | OpKind::CellStore { cell: c, .. } if *c == cell => {}
                    OpKind::CellLoad(c) if *c == cell => {
                        let Some(res) = cop.result else { return false };
                        self.push_state(st.fname.clone(), res, st.role, st.stack);
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path: proj,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        path: proj,
                        ..
                    } if *c == cell => {
                        let Some(res) = cop.result else { return false };
                        if !self.step_proj_view(st, res, st.func.cells[*c].ty, proj) {
                            return false;
                        }
                    }
                    OpKind::Drop {
                        root: Root::Cell(c),
                        glue,
                        ..
                    } if *c == cell => {
                        if !self.step_drop_glue(st, bi, oi, glue) {
                            return false;
                        }
                    }
                    _ => {}
                }
            }
        }
        true
    }

    fn step_op(&mut self, st: &ActiveState<'_>, bi: RBlockId, oi: usize, op: &Op) -> bool {
        let types = &st.interns.types;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) if *s == st.val => {
                let Some(res) = op.result else { return false };
                self.push_state(st.fname.clone(), res, st.role, st.stack);
                true
            }
            OpKind::Cast {
                kind:
                    CastKind::PtrToPtr
                    | CastKind::Subtype
                    | CastKind::PointerCoercion
                    | CastKind::Transmute,
                v: s,
                ..
            } if *s == st.val => {
                let Some(res) = op.result else { return false };
                self.push_state(st.fname.clone(), res, st.role, st.stack);
                true
            }
            OpKind::Discriminant(_) if !st.role.is_direct() => true,
            OpKind::SetDiscriminant { base, .. } if *base == st.val && !st.role.is_direct() => true,
            OpKind::SetField { base, v, .. }
                if *base == st.val && *v != st.val && !st.role.is_direct() =>
            {
                true
            }
            OpKind::StoreThrough { ptr, v } => self.step_store_through(st, *ptr, *v),
            OpKind::CellStore { cell, v: value } if *value == st.val => {
                self.step_cell_store(st, bi, oi, *cell)
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path: proj,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path: proj,
                ..
            } if *v == st.val => {
                let Some(res) = op.result else { return false };
                self.step_proj_view(st, res, st.func.values[*v].ty, proj)
            }
            OpKind::Drop { glue, .. } => self.step_drop_glue(st, bi, oi, glue),
            OpKind::Field { base, field, .. } if *base == st.val => {
                let Some(res) = op.result else { return false };
                if let Some((sf, _)) = single_non_zst_field(types, st.func.values[*base].ty) {
                    if sf == *field {
                        self.push_state(st.fname.clone(), res, st.role, st.stack);
                    }
                    true
                } else if let Some(maybe_next) = st.role.pop_field(*field) {
                    if let Some(next_role) = maybe_next {
                        self.push_state(st.fname.clone(), res, next_role, st.stack);
                    }
                    true
                } else {
                    false
                }
            }
            OpKind::Aggregate { fields, .. } => {
                let Some(res) = op.result else { return false };
                if let Some((f, _)) = single_non_zst_field(types, st.func.values[res].ty) {
                    if fields.get(f as usize) == Some(&st.val) {
                        self.push_state(st.fname.clone(), res, st.role, st.stack);
                    }
                    return true;
                }
                for (fi, &fv) in fields.iter().enumerate() {
                    if fv == st.val {
                        let Some(next_role) = st.role.push_field(fi as u32) else {
                            return false;
                        };
                        self.push_state(st.fname.clone(), res, next_role, st.stack);
                    }
                }
                true
            }
            OpKind::Call { .. } => self.step_call(st, bi, oi, op),
            _ => false,
        }
    }

    fn step_store_through(&mut self, st: &ActiveState<'_>, ptr: ValueId, v: ValueId) -> bool {
        match st.role {
            CacheObjRole::MapProp(pid, p) if p.is_empty() => {
                if ptr == st.val {
                    let defs_ref = &self.du_cache[st.fname].defs;
                    if is_pure_cache_init_val(st.func, st.interns, defs_ref, v)
                        == Some(CacheInitPropKind::NullableMap)
                    {
                        self.push_state(
                            st.fname.clone(),
                            v,
                            CacheObjRole::MapProp(pid, SmallFieldPath::empty()),
                            st.stack,
                        );
                    } else {
                        self.pending_map_cell_vals.push((st.fname.clone(), v, pid));
                    }
                    true
                } else if v == st.val {
                    self.pending_map_cell_ptrs
                        .push((st.fname.clone(), ptr, pid));
                    true
                } else {
                    false
                }
            }
            _ if !st.role.is_direct() && ptr == st.val && v != st.val => true,
            _ => false,
        }
    }

    fn record_retrieved_entry(&mut self, st: &ActiveState<'_>, pid: u32, res: ValueId) {
        let du_ref = &self.du_cache[st.fname];
        if let Some(frame) = self
            .stacks
            .top(st.stack)
            .filter(|_| is_purely_returned_in_fn(st.func, st.interns, du_ref, res))
        {
            if let Some(cres) = frame.call_res {
                self.local_retrieved
                    .push((pid, frame.caller_fn.clone(), cres));
            }
        } else {
            self.local_retrieved.push((pid, st.fname.clone(), res));
        }
    }

    fn step_call(&mut self, st: &ActiveState<'_>, bi: RBlockId, oi: usize, op: &Op) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        if let Some(intrinsic) = call_host_intrinsic(op, st.interns) {
            return self.step_intrinsic(st, bi, oi, op, intrinsic, args);
        }
        if semantic.is_host() {
            return self.step_host_call(st, op, args);
        }
        self.step_direct_call(st, bi, oi, op, callee, args)
    }

    fn step_intrinsic(
        &mut self,
        st: &ActiveState<'_>,
        bi: RBlockId,
        oi: usize,
        op: &Op,
        intrinsic: HostIntrinsic,
        args: &[ValueId],
    ) -> bool {
        let types = &st.interns.types;
        match intrinsic {
            HostIntrinsic::Erase | HostIntrinsic::Read
                if args == [st.val] && st.role.is_direct() =>
            {
                let Some(res) = op.result else { return false };
                self.push_state(st.fname.clone(), res, st.role, st.stack);
                true
            }
            HostIntrinsic::StrictEq | HostIntrinsic::IsUndefined | HostIntrinsic::IsNull
                if st.role.is_direct() =>
            {
                true
            }
            HostIntrinsic::SlotSet if args.len() == 3 => self.step_slot_set(st, bi, oi, args),
            HostIntrinsic::SlotGet if args.len() == 2 && args[0] == st.val => {
                self.step_slot_get(st, op.result, args)
            }
            HostIntrinsic::PropGet if args.len() == 2 && args[0] == st.val => {
                self.step_prop_get(st, op.result, args)
            }
            HostIntrinsic::PropSet if args.len() == 3 => self.step_prop_set(st, args),
            HostIntrinsic::BoxRef if args.len() == 2 && args[1] == st.val && args[0] != st.val => {
                let Some(clos_fn) = resolve_closure_fn_name(
                    st.func.values[st.val].ty,
                    st.interns,
                    self.owner.items,
                ) else {
                    return false;
                };
                let Some(Ok(cf)) = self.owner.funcs.get(&clos_fn) else {
                    return false;
                };
                let Some(&p0) = cf.params().first() else {
                    return false;
                };
                let Some(next_stack) = self.stacks.push(
                    st.stack,
                    CallFrame {
                        caller_fn: st.fname.clone(),
                        call_bi: bi,
                        call_oi: oi,
                        call_res: op.result,
                    },
                ) else {
                    return false;
                };
                self.push_state(clos_fn, p0, st.role, next_stack);
                true
            }
            HostIntrinsic::CallbackScoped
            | HostIntrinsic::CallbackScopedMut
            | HostIntrinsic::CallbackScopedOnce
                if args.len() == 2 =>
            {
                self.step_callback_scoped(st, bi, oi, op.result, args, types)
            }
            _ => false,
        }
    }

    fn step_slot_set(
        &mut self,
        st: &ActiveState<'_>,
        bi: RBlockId,
        oi: usize,
        args: &[ValueId],
    ) -> bool {
        let defs_ref = &self.du_cache[st.fname].defs;
        let types = &st.interns.types;
        match st.role {
            CacheObjRole::Obj(p) if p.is_empty() && args[2] == st.val => {
                let is_owner = st.fname == self.owner.owner_fn;
                (is_owner
                    && self.owner.owner_cache_aliases.contains(&args[0])
                    && const_u32_val(st.func, types, defs_ref, args[1]) == Some(self.kc_slot))
                    || self
                        .allowed_indirect_slot_sets
                        .contains(&(st.fname.clone(), bi, oi))
            }
            CacheObjRole::ArrProp(_, p) if p.is_empty() && args[0] == st.val => true,
            CacheObjRole::MapBoxed(_, p) if p.is_empty() && args[0] == st.val => matches!(
                const_u32_val(st.func, types, defs_ref, args[1]),
                Some(0 | 1)
            ),
            _ => false,
        }
    }

    fn step_slot_get(
        &mut self,
        st: &ActiveState<'_>,
        res: Option<ValueId>,
        args: &[ValueId],
    ) -> bool {
        match st.role {
            CacheObjRole::ArrProp(pid, p) if p.is_empty() => {
                if let Some(res) = res {
                    self.record_retrieved_entry(st, pid, res);
                }
                true
            }
            CacheObjRole::MapBoxed(pid, p) if p.is_empty() => {
                let defs_ref = &self.du_cache[st.fname].defs;
                match const_u32_val(st.func, &st.interns.types, defs_ref, args[1]) {
                    Some(0) => true,
                    Some(1) => {
                        if let Some(res) = res {
                            self.record_retrieved_entry(st, pid, res);
                        }
                        true
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn step_prop_get(
        &mut self,
        st: &ActiveState<'_>,
        res: Option<ValueId>,
        args: &[ValueId],
    ) -> bool {
        let defs_ref = &self.du_cache[st.fname].defs;
        let Some(key) = static_str_of(st.func, st.interns, defs_ref, args[1]) else {
            return false;
        };
        match st.role {
            CacheObjRole::Obj(p) if p.is_empty() => {
                let Some(&kind) = self.schema.get(&key) else {
                    return false;
                };
                let Some(&pid) = self.prop_ids.get(&key) else {
                    return false;
                };
                match kind {
                    CacheInitPropKind::Scalar => true,
                    CacheInitPropKind::Arr => {
                        let Some(res) = res else { return false };
                        self.push_state(
                            st.fname.clone(),
                            res,
                            CacheObjRole::ArrProp(pid, SmallFieldPath::empty()),
                            st.stack,
                        );
                        true
                    }
                    CacheInitPropKind::NullableMap => {
                        let Some(res) = res else { return false };
                        self.push_state(
                            st.fname.clone(),
                            res,
                            CacheObjRole::MapProp(pid, SmallFieldPath::empty()),
                            st.stack,
                        );
                        true
                    }
                }
            }
            CacheObjRole::ArrProp(_, p) if p.is_empty() && key == "length" => true,
            _ => false,
        }
    }

    fn step_prop_set(&mut self, st: &ActiveState<'_>, args: &[ValueId]) -> bool {
        let defs_ref = &self.du_cache[st.fname].defs;
        match st.role {
            CacheObjRole::Obj(p) if p.is_empty() && args[0] == st.val => {
                let Some(key) = static_str_of(st.func, st.interns, defs_ref, args[1]) else {
                    return false;
                };
                let Some(&kind) = self.schema.get(&key) else {
                    return false;
                };
                let Some(&pid) = self.prop_ids.get(&key) else {
                    return false;
                };
                match kind {
                    CacheInitPropKind::Scalar => true,
                    CacheInitPropKind::Arr => {
                        is_pure_cache_init_val(st.func, st.interns, defs_ref, args[2])
                            == Some(CacheInitPropKind::Arr)
                    }
                    CacheInitPropKind::NullableMap => {
                        if is_pure_cache_init_val(st.func, st.interns, defs_ref, args[2])
                            != Some(CacheInitPropKind::NullableMap)
                        {
                            return false;
                        }
                        self.push_state(
                            st.fname.clone(),
                            args[2],
                            CacheObjRole::MapProp(pid, SmallFieldPath::empty()),
                            st.stack,
                        );
                        true
                    }
                }
            }
            CacheObjRole::MapProp(_, p) if p.is_empty() && args[2] == st.val => {
                // Defer verifying `args[0]` is a tracked `Obj([])` alias until the fixpoint
                // finishes (eliminating LIFO visit-order bias).
                self.pending_map_prop_sets.push((st.fname.clone(), args[0]));
                true
            }
            CacheObjRole::ArrProp(_, p)
                if p.is_empty()
                    && args[0] == st.val
                    && static_str_of(st.func, st.interns, defs_ref, args[1]).as_deref()
                        == Some("length") =>
            {
                true
            }
            _ => false,
        }
    }

    fn step_callback_scoped(
        &mut self,
        st: &ActiveState<'_>,
        bi: RBlockId,
        oi: usize,
        res: Option<ValueId>,
        args: &[ValueId],
        types: &TypeTable,
    ) -> bool {
        let Some(f_fn) =
            resolve_closure_fn_name(st.func.values[args[0]].ty, st.interns, self.owner.items)
        else {
            return false;
        };
        let Some(s_fn) =
            resolve_closure_fn_name(st.func.values[args[1]].ty, st.interns, self.owner.items)
        else {
            return false;
        };
        let (Some(Ok(ff)), Some(Ok(sf))) =
            (self.owner.funcs.get(&f_fn), self.owner.funcs.get(&s_fn))
        else {
            return false;
        };
        let Some(next_stack) = self.stacks.push(
            st.stack,
            CallFrame {
                caller_fn: st.fname.clone(),
                call_bi: bi,
                call_oi: oi,
                call_res: res,
            },
        ) else {
            return false;
        };
        let f_a0_idx = usize::from(!types.is_zst(st.func.values[args[0]].ty));
        let s_a0_idx = usize::from(!types.is_zst(st.func.values[args[1]].ty));
        if args[0] == st.val {
            let Some(&fp0) = ff.params().first() else {
                return false;
            };
            self.push_state(f_fn.clone(), fp0, st.role, next_stack);
        }
        if args[1] == st.val {
            let Some(&sp0) = sf.params().first() else {
                return false;
            };
            self.push_state(s_fn.clone(), sp0, st.role, next_stack);
            if let CacheObjRole::MapProp(pid, _) = st.role {
                if let Some(&fp1) = ff.params().get(f_a0_idx) {
                    self.push_state(
                        f_fn,
                        fp1,
                        CacheObjRole::MapBoxed(pid, SmallFieldPath::empty()),
                        next_stack,
                    );
                }
            }
            if let Some(&sp1) = sf.params().get(s_a0_idx) {
                self.verified_scoped_cbs.insert((s_fn, sp1));
            }
        }
        true
    }

    fn step_host_call(&mut self, st: &ActiveState<'_>, op: &Op, args: &[ValueId]) -> bool {
        match st.role {
            CacheObjRole::ArrProp(_, p)
                if p.is_empty()
                    && args == [st.val]
                    && is_js_arg_prop_get(op, st.interns, "length") =>
            {
                true
            }
            CacheObjRole::MapProp(pid, p) if p.is_empty() && args.first() == Some(&st.val) => {
                if is_js_arg_prop_get(op, st.interns, "size") {
                    return true;
                }
                let Some(mname) = js_arg_method_name(op, st.interns) else {
                    return false;
                };
                match mname.as_str() {
                    "clear" | "delete" | "has" | "set" => true,
                    "get" => {
                        if let Some(res) = op.result {
                            self.push_state(
                                st.fname.clone(),
                                res,
                                CacheObjRole::MapBoxed(pid, SmallFieldPath::empty()),
                                st.stack,
                            );
                        }
                        true
                    }
                    "forEach" if args.len() == 2 => {
                        let defs_ref = &self.du_cache[st.fname].defs;
                        let cb_v =
                            unwrap_trivial_value(st.func, st.interns, defs_ref, args[1], |u| {
                                self.verified_scoped_cbs.contains(&(st.fname.clone(), u))
                            });
                        self.verified_scoped_cbs.contains(&(st.fname.clone(), cb_v))
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn step_direct_call(
        &mut self,
        st: &ActiveState<'_>,
        bi: RBlockId,
        oi: usize,
        op: &Op,
        callee: &RCallee,
        args: &[ValueId],
    ) -> bool {
        let RCallee::Direct { link_name, .. } = callee else {
            return false;
        };
        let Some(cs) = st.interns.str(*link_name) else {
            return false;
        };
        let cname = JsName::new(cs.to_owned());
        let Some(Ok(cf)) = self.owner.funcs.get(&cname) else {
            return false;
        };
        if is_empty_noop_fn(cf) {
            return true;
        }
        let Some(next_stack) = self.stacks.push(
            st.stack,
            CallFrame {
                caller_fn: st.fname.clone(),
                call_bi: bi,
                call_oi: oi,
                call_res: op.result,
            },
        ) else {
            return false;
        };
        self.local_call_sites.insert((st.fname.clone(), bi, oi));
        for (pos, &arg) in args.iter().enumerate() {
            if arg == st.val {
                let Some(&param) = cf.params().get(pos) else {
                    return false;
                };
                self.push_state(cname.clone(), param, st.role, next_stack);
            }
        }
        // Propagate `verified_scoped_cbs` through direct calls (e.g., `scope_slot` adapter
        // wrapping `raw` in `JsFn(raw)` before calling `scope`).
        let defs_ref = &self.du_cache[st.fname].defs;
        let mut propagated_params = Vec::new();
        for (pos, &arg) in args.iter().enumerate() {
            let unwrapped = unwrap_trivial_value(st.func, st.interns, defs_ref, arg, |u| {
                self.verified_scoped_cbs.contains(&(st.fname.clone(), u))
            });
            if self
                .verified_scoped_cbs
                .contains(&(st.fname.clone(), unwrapped))
            {
                if let Some(&param) = cf.params().get(pos) {
                    propagated_params.push(param);
                }
            }
        }
        for param in propagated_params {
            self.verified_scoped_cbs.insert((cname.clone(), param));
        }
        true
    }

    fn verify_pending(&self) -> bool {
        for (f, obj_v) in &self.pending_map_prop_sets {
            if !self.visited_roles.contains(&(
                f.clone(),
                *obj_v,
                CacheObjRole::Obj(SmallFieldPath::empty()),
            )) {
                return false;
            }
        }
        for (f, ptr_v, pid) in &self.pending_map_cell_ptrs {
            if !self.visited_roles.contains(&(
                f.clone(),
                *ptr_v,
                CacheObjRole::MapProp(*pid, SmallFieldPath::empty()),
            )) {
                return false;
            }
        }
        for (f, val_v, pid) in &self.pending_map_cell_vals {
            if !self.visited_roles.contains(&(
                f.clone(),
                *val_v,
                CacheObjRole::MapProp(*pid, SmallFieldPath::empty()),
            )) {
                return false;
            }
        }
        true
    }

    fn commit_into(self, index: &mut PrivateCacheIndex) {
        for (f, v, pid) in self.local_arr_stores {
            index
                .array_stores
                .entry((f, v))
                .or_default()
                .insert((self.kc_slot, pid));
        }
        for (f, v, pid) in self.local_map_stores {
            index
                .map_stores
                .entry((f, v))
                .or_default()
                .insert((self.kc_slot, pid));
        }
        for (f, v, pid) in self.local_boxed_stores {
            index
                .boxed_entry_stores
                .entry((f, v))
                .or_default()
                .insert((self.kc_slot, pid));
        }
        for (pid, rf, rv) in self.local_retrieved {
            index
                .retrieved_entries
                .entry((self.kc_slot, pid))
                .or_default()
                .insert((rf, rv));
        }
        for site in self.local_call_sites {
            index
                .call_site_kc_slots
                .entry(site)
                .or_default()
                .insert(self.kc_slot);
        }
    }
}

fn collect_bounded_param_aliases(
    cf: &Func,
    ci: &Interns,
    du: &DefsAndUses,
    seed: ValueId,
) -> BTreeSet<ValueId> {
    let mut set = BTreeSet::from([seed]);
    let mut q = vec![seed];
    while let Some(v) = q.pop() {
        if set.len() > 32 {
            break;
        }
        for &(bi, oi) in &du.uses[v] {
            let Some(op) = cf.blocks[bi].op(oi) else {
                continue;
            };
            if let Some(res) = forward_trivial_alias_result(cf, ci, op, v) {
                if set.insert(res) {
                    q.push(res);
                }
            }
        }
    }
    set
}

fn seed_back_trivial_wrappers(
    cf: &Func,
    ci: &Interns,
    du: &DefsAndUses,
    start: ValueId,
    obj_vals: &mut BTreeSet<ValueId>,
    obj_q: &mut Vec<ValueId>,
) {
    let types = &ci.types;
    let mut back = start;
    for _ in 0..12 {
        let Some((dbi, doi)) = du.defs[back] else {
            let Some(arg) = unique_block_param_arg(cf, back) else {
                break;
            };
            if obj_vals.insert(arg) {
                obj_q.push(arg);
            }
            back = arg;
            continue;
        };
        let Some(dop) = cf.blocks[dbi].op(doi) else {
            break;
        };
        let prev = match &dop.kind {
            OpKind::Copy(s) | OpKind::Move(s) => Some(*s),
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(types, cf.values[*base].ty)
                .is_some_and(|(f, _)| f == *field) =>
            {
                Some(*base)
            }
            OpKind::Aggregate { fields, .. } => single_non_zst_field(types, cf.values[back].ty)
                .and_then(|(f, _)| fields.get(f as usize).copied()),
            OpKind::Call { args: cargs, .. }
                if matches!(
                    call_host_intrinsic(dop, ci),
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                ) && cargs.len() == 1 =>
            {
                Some(cargs[0])
            }
            _ => None,
        };
        let Some(p) = prev else { break };
        if obj_vals.insert(p) {
            obj_q.push(p);
        }
        back = p;
    }
}

struct FromSlotAuditCtx<'a> {
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    cf: &'a Func,
    ci: &'a Interns,
    du: &'a DefsAndUses,
    cache_aliases: &'a BTreeSet<ValueId>,
    slot_aliases: &'a BTreeSet<ValueId>,
}

fn audit_from_slot_obj_vals(
    ctx: &FromSlotAuditCtx<'_>,
    obj_vals: &mut BTreeSet<ValueId>,
    obj_q: &mut Vec<ValueId>,
) -> bool {
    let cf = ctx.cf;
    let ci = ctx.ci;
    let du = ctx.du;
    let funcs = ctx.funcs;
    let cache_aliases = ctx.cache_aliases;
    let slot_aliases = ctx.slot_aliases;
    let types = &ci.types;
    while let Some(v) = obj_q.pop() {
        if obj_vals.len() > 64 {
            return false;
        }
        if du.term_uses[v] {
            for blk in &cf.blocks {
                match &blk.term {
                    RTerm::Return(Some(_)) => {}
                    RTerm::Throw(Some(rv)) if *rv == v => return false,
                    RTerm::Switch { scrut, .. } if *scrut == v => return false,
                    _ => {}
                }
                let mut ok = true;
                blk.term.for_each_target(|t| {
                    for (pos, &arg) in t.args.iter().enumerate() {
                        if arg == v {
                            if let Some(&param) = cf.blocks[t.block].params.get(pos) {
                                if obj_vals.insert(param) {
                                    obj_q.push(param);
                                }
                            } else {
                                ok = false;
                            }
                        }
                    }
                });
                if !ok {
                    return false;
                }
            }
        }
        for &(bi, oi) in &du.uses[v] {
            let Some(op) = cf.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                    let Some(res) = op.result else { return false };
                    if obj_vals.insert(res) {
                        obj_q.push(res);
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { return false };
                    if single_non_zst_field(types, cf.values[res].ty)
                        .is_some_and(|(f, _)| fields.get(f as usize) == Some(&v))
                    {
                        if obj_vals.insert(res) {
                            obj_q.push(res);
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v => {
                    let Some(res) = op.result else { return false };
                    if single_non_zst_field(types, cf.values[*base].ty)
                        .is_some_and(|(f, _)| f == *field)
                    {
                        if obj_vals.insert(res) {
                            obj_q.push(res);
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Drop { glue, .. } if is_noop_drop_glue(glue, funcs, ci) => {}
                OpKind::Call { args, .. } => match call_host_intrinsic(op, ci) {
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.as_slice() == [v] => {
                        let Some(res) = op.result else { return false };
                        if obj_vals.insert(res) {
                            obj_q.push(res);
                        }
                    }
                    Some(
                        HostIntrinsic::StrictEq
                        | HostIntrinsic::IsUndefined
                        | HostIntrinsic::IsNull,
                    ) => {}
                    Some(HostIntrinsic::SlotSet)
                        if args.len() == 3
                            && cache_aliases.contains(&args[0])
                            && slot_aliases.contains(&args[1])
                            && args[2] == v => {}
                    _ => return false,
                },
                _ => return false,
            }
        }
    }
    true
}

/// Recognizes a lazy-init `KeyedCache::from_slot(cache, slot) -> KeyedCache` helper that reads
/// `cache[slot]`, lazily initializes it with a fresh `ObjLit` cache container on sentinel, and
/// returns the container without escaping `cache` or the container.
fn detect_private_cache_from_slot(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    cf: &Func,
    ci: &Interns,
) -> Option<BTreeMap<String, CacheInitPropKind>> {
    if cf.params().len() != 2 {
        return None;
    }
    let du = build_defs_and_uses(cf);
    let cache_aliases = collect_bounded_param_aliases(cf, ci, &du, cf.params()[0]);
    let slot_aliases = collect_bounded_param_aliases(cf, ci, &du, cf.params()[1]);
    let mut schema: Option<BTreeMap<String, CacheInitPropKind>> = None;
    let mut obj_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut obj_q: Vec<ValueId> = Vec::new();

    for &ca in &cache_aliases {
        if du.term_uses[ca] {
            return None;
        }
        for &(bi, oi) in &du.uses[ca] {
            let op = cf.blocks[bi].op(oi)?;
            if op.result.is_some_and(|r| cache_aliases.contains(&r)) {
                continue;
            }
            match &op.kind {
                OpKind::Drop { glue, .. } if is_noop_drop_glue(glue, funcs, ci) => {}
                OpKind::Call { args, .. } => match call_host_intrinsic(op, ci) {
                    Some(HostIntrinsic::SlotGet)
                        if args.len() == 2 && args[0] == ca && slot_aliases.contains(&args[1]) =>
                    {
                        let res = op.result?;
                        if obj_vals.insert(res) {
                            obj_q.push(res);
                        }
                    }
                    Some(HostIntrinsic::SlotSet)
                        if args.len() == 3
                            && args[0] == ca
                            && slot_aliases.contains(&args[1])
                            && args[2] != ca =>
                    {
                        let s = collect_cache_obj_prop_schema(
                            table, funcs, cf, ci, &du.defs, args[2], true,
                        )?;
                        if !s.values().any(|k| matches!(k, CacheInitPropKind::Arr)) {
                            return None;
                        }
                        if let Some(prev) = &schema {
                            if prev != &s {
                                return None;
                            }
                        } else {
                            schema = Some(s);
                        }
                        if obj_vals.insert(args[2]) {
                            obj_q.push(args[2]);
                        }
                        // Also seed the pre-projection wrapper (e.g., `fresh: KeyedCache` whose
                        // `.0` field was passed to `SlotSet`, and which `from_slot` returns).
                        seed_back_trivial_wrappers(cf, ci, &du, args[2], &mut obj_vals, &mut obj_q);
                    }
                    _ => return None,
                },
                _ => return None,
            }
        }
    }
    let schema = schema?;

    let from_slot_ctx = FromSlotAuditCtx {
        funcs,
        cf,
        ci,
        du: &du,
        cache_aliases: &cache_aliases,
        slot_aliases: &slot_aliases,
    };
    if !audit_from_slot_obj_vals(&from_slot_ctx, &mut obj_vals, &mut obj_q) {
        return None;
    }

    let mut saw_ret = false;
    for blk in &cf.blocks {
        if let RTerm::Return(Some(rv)) = blk.term {
            saw_ret = true;
            if !obj_vals.contains(&rv) {
                return None;
            }
        }
    }
    saw_ret.then_some(schema)
}

type CacheObjSchema = BTreeMap<String, CacheInitPropKind>;
type IndirectSlotSets = BTreeMap<usize, BTreeSet<(JsName, RBlockId, usize)>>;

struct IndirectStep<'a> {
    fname: &'a JsName,
    func: &'a Func,
    interns: &'a Interns,
    val: ValueId,
    path: SmallFieldPath,
}

struct IndirectCacheDiscoverer<'a> {
    owner: PrivateCacheOwnerCtx<'a>,
    direct_kc_slots: &'a BTreeSet<usize>,
    du_cache: BTreeMap<JsName, DefsAndUses>,
    visited: BTreeSet<(JsName, ValueId, SmallFieldPath)>,
    visited_cells: BTreeSet<(JsName, CellId, SmallFieldPath)>,
    work: Vec<(JsName, ValueId, SmallFieldPath)>,
    found: BTreeMap<usize, (CacheObjSchema, Vec<(JsName, ValueId)>)>,
    indirect_slot_sets: IndirectSlotSets,
    indirect_slot_gets: BTreeMap<usize, Vec<(JsName, ValueId)>>,
    invalid_slots: BTreeSet<usize>,
}

impl<'a> IndirectCacheDiscoverer<'a> {
    fn new(owner: PrivateCacheOwnerCtx<'a>, direct_kc_slots: &'a BTreeSet<usize>) -> Self {
        let mut this = Self {
            owner,
            direct_kc_slots,
            du_cache: BTreeMap::new(),
            visited: BTreeSet::new(),
            visited_cells: BTreeSet::new(),
            work: Vec::new(),
            found: BTreeMap::new(),
            indirect_slot_sets: BTreeMap::new(),
            indirect_slot_gets: BTreeMap::new(),
            invalid_slots: BTreeSet::new(),
        };
        for &av in this.owner.owner_cache_aliases {
            this.push(this.owner.owner_fn.clone(), av, SmallFieldPath::empty());
        }
        this
    }

    fn push(&mut self, f: JsName, v: ValueId, p: SmallFieldPath) {
        let st = (f, v, p);
        if self.visited.insert(st.clone()) {
            self.work.push(st);
        }
    }

    fn record_found_slot(
        &mut self,
        kc_slot: usize,
        schema: CacheObjSchema,
        seed: (JsName, ValueId),
    ) {
        match self.found.get_mut(&kc_slot) {
            Some((prev_s, seeds)) => {
                if prev_s != &schema {
                    self.invalid_slots.insert(kc_slot);
                } else {
                    seeds.push(seed);
                }
            }
            None => {
                self.found.insert(kc_slot, (schema, vec![seed]));
            }
        }
    }

    fn run(mut self, private_caches: &mut PrivateCacheIndex) {
        while let Some((fname, val, path)) = self.work.pop() {
            if self.visited.len() > MAX_INTERPROC_CALLBACK_STATES {
                break;
            }
            let (Some(Ok(func)), Some(interns)) = (
                self.owner.funcs.get(&fname),
                self.owner.table.get(&fname).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            if !self.du_cache.contains_key(&fname) {
                self.du_cache
                    .insert(fname.clone(), build_defs_and_uses(func));
            }
            let uses_copy = self.du_cache[&fname].uses[val].clone();
            let has_term_use = self.du_cache[&fname].term_uses[val];

            if has_term_use {
                let mut params = Vec::new();
                for blk in &func.blocks {
                    blk.term.for_each_target(|t| {
                        for (pos, &arg) in t.args.iter().enumerate() {
                            if arg == val {
                                if let Some(&param) = func.blocks[t.block].params.get(pos) {
                                    params.push(param);
                                }
                            }
                        }
                    });
                }
                for param in params {
                    self.push(fname.clone(), param, path);
                }
            }

            let cur = IndirectStep {
                fname: &fname,
                func,
                interns,
                val,
                path,
            };
            for (bi, oi) in uses_copy {
                let Some(op) = func.blocks[bi].op(oi) else {
                    continue;
                };
                self.step_op(&cur, bi, oi, op);
            }
        }

        let empty_sets = BTreeSet::new();
        for (kc_slot, (schema, mut seeds)) in self.found {
            if self.invalid_slots.contains(&kc_slot) {
                continue;
            }
            if let Some(gets) = self.indirect_slot_gets.remove(&kc_slot) {
                seeds.extend(gets);
            }
            let allowed_sets = self.indirect_slot_sets.get(&kc_slot).unwrap_or(&empty_sets);
            let spec = PrivateCacheSeedSpec {
                kc_slot,
                schema,
                seeds: &seeds,
                allowed_indirect_slot_sets: allowed_sets,
            };
            analyze_private_cache_seeds(&self.owner, spec, private_caches);
        }
    }

    fn step_op(&mut self, cur: &IndirectStep<'_>, bi: RBlockId, oi: usize, op: &Op) {
        let types = &cur.interns.types;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) if *s == cur.val => {
                if let Some(res) = op.result {
                    self.push(cur.fname.clone(), res, cur.path);
                }
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                v: s,
                ..
            } if *s == cur.val => {
                if let Some(res) = op.result {
                    self.push(cur.fname.clone(), res, cur.path);
                }
            }
            OpKind::CellStore { cell, v: value } if *value == cur.val => {
                self.step_cell_store(cur.fname, cur.func, types, *cell, cur.path);
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path: proj,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path: proj,
                ..
            } if *v == cur.val => {
                let Some(res) = op.result else { return };
                if proj.is_empty() {
                    self.push(cur.fname.clone(), res, cur.path);
                } else if let ProjStepResult::Matched(np) =
                    step_field_path_proj(types, cur.func.values[*v].ty, proj, cur.path)
                {
                    self.push(cur.fname.clone(), res, np);
                }
            }
            OpKind::Field { base, field, .. } if *base == cur.val => {
                let Some(res) = op.result else { return };
                if let Some((sf, _)) = single_non_zst_field(types, cur.func.values[*base].ty) {
                    if sf == *field {
                        self.push(cur.fname.clone(), res, cur.path);
                    }
                } else if let Some((popped, exp)) = cur.path.pop() {
                    if exp == *field {
                        self.push(cur.fname.clone(), res, popped);
                    }
                }
            }
            OpKind::Aggregate { fields, .. } => {
                let Some(res) = op.result else { return };
                if let Some((f, _)) = single_non_zst_field(types, cur.func.values[res].ty) {
                    if fields.get(f as usize) == Some(&cur.val) {
                        self.push(cur.fname.clone(), res, cur.path);
                    }
                } else {
                    for (fi, &fv) in fields.iter().enumerate() {
                        if fv == cur.val {
                            if let Some(np) = cur.path.push(fi as u32) {
                                self.push(cur.fname.clone(), res, np);
                            }
                        }
                    }
                }
            }
            OpKind::Call { .. } => self.step_call(cur, bi, oi, op),
            _ => {}
        }
    }

    fn step_cell_store(
        &mut self,
        fname: &JsName,
        func: &Func,
        types: &TypeTable,
        cell: CellId,
        path: SmallFieldPath,
    ) {
        if !self.visited_cells.insert((fname.clone(), cell, path)) {
            return;
        }
        for cblk in &func.blocks {
            for cop in cblk.all_ops() {
                match &cop.kind {
                    OpKind::CellLoad(c) if *c == cell => {
                        if let Some(res) = cop.result {
                            self.push(fname.clone(), res, path);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path: proj,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        path: proj,
                        ..
                    } if *c == cell => {
                        let Some(res) = cop.result else { continue };
                        if proj.is_empty() {
                            self.push(fname.clone(), res, path);
                        } else if let ProjStepResult::Matched(np) =
                            step_field_path_proj(types, func.cells[*c].ty, proj, path)
                        {
                            self.push(fname.clone(), res, np);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn step_call(&mut self, cur: &IndirectStep<'_>, bi: RBlockId, oi: usize, op: &Op) {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return;
        };
        let types = &cur.interns.types;
        if let Some(intr) = call_host_intrinsic(op, cur.interns) {
            match intr {
                HostIntrinsic::Erase | HostIntrinsic::Read
                    if cur.path.is_empty() && args.as_slice() == [cur.val] =>
                {
                    if let Some(res) = op.result {
                        self.push(cur.fname.clone(), res, cur.path);
                    }
                }
                HostIntrinsic::BoxRef
                    if args.len() == 2
                        && args[1] == cur.val
                        && args[0] != cur.val
                        && !cur.path.is_empty() =>
                {
                    if let Some(clos_fn) = resolve_closure_fn_name(
                        cur.func.values[cur.val].ty,
                        cur.interns,
                        self.owner.items,
                    ) {
                        if let Some(Ok(cf)) = self.owner.funcs.get(&clos_fn) {
                            if let Some(&p0) = cf.params().first() {
                                self.push(clos_fn, p0, cur.path);
                            }
                        }
                    }
                }
                HostIntrinsic::SlotSet
                    if cur.path.is_empty()
                        && cur.fname != self.owner.owner_fn
                        && args.len() == 3
                        && args[0] == cur.val
                        && args[2] != cur.val =>
                {
                    let defs_ref = &self.du_cache[cur.fname].defs;
                    if let Some(kc_slot) = const_u32_val(cur.func, types, defs_ref, args[1]) {
                        if !self.direct_kc_slots.contains(&kc_slot) {
                            if let Some(s) = collect_cache_obj_prop_schema(
                                self.owner.table,
                                self.owner.funcs,
                                cur.func,
                                cur.interns,
                                defs_ref,
                                args[2],
                                true,
                            ) {
                                self.indirect_slot_sets.entry(kc_slot).or_default().insert((
                                    cur.fname.clone(),
                                    bi,
                                    oi,
                                ));
                                self.record_found_slot(kc_slot, s, (cur.fname.clone(), args[2]));
                            } else {
                                self.invalid_slots.insert(kc_slot);
                            }
                        }
                    }
                }
                HostIntrinsic::SlotGet
                    if cur.path.is_empty() && args.len() == 2 && args[0] == cur.val =>
                {
                    let defs_ref = &self.du_cache[cur.fname].defs;
                    if let (Some(kc_slot), Some(res)) =
                        (const_u32_val(cur.func, types, defs_ref, args[1]), op.result)
                    {
                        if !self.direct_kc_slots.contains(&kc_slot) {
                            self.indirect_slot_gets
                                .entry(kc_slot)
                                .or_default()
                                .push((cur.fname.clone(), res));
                        }
                    }
                }
                _ => {}
            }
            return;
        }
        if !matches!(semantic, CallSemantic::Ordinary) {
            return;
        }
        let RCallee::Direct { link_name, .. } = callee else {
            return;
        };
        let Some(cs) = cur.interns.str(*link_name) else {
            return;
        };
        let cname = JsName::new(cs.to_owned());
        let (Some(Ok(cf)), Some(ci)) = (
            self.owner.funcs.get(&cname),
            self.owner.table.get(&cname).and_then(|it| it.jir.interns()),
        ) else {
            return;
        };
        if cur.path.is_empty() && args.len() == 2 && args[0] == cur.val {
            let defs_ref = &self.du_cache[cur.fname].defs;
            if let Some(kc_slot) = const_u32_val(cur.func, types, defs_ref, args[1]) {
                if !self.direct_kc_slots.contains(&kc_slot) {
                    if let (Some(res), Some(s)) = (
                        op.result,
                        detect_private_cache_from_slot(self.owner.table, self.owner.funcs, cf, ci),
                    ) {
                        self.record_found_slot(kc_slot, s, (cur.fname.clone(), res));
                        return;
                    }
                }
            }
        }
        for (pos, &arg) in args.iter().enumerate() {
            if arg == cur.val {
                if let Some(&param) = cf.params().get(pos) {
                    self.push(cname.clone(), param, cur.path);
                }
            }
        }
    }
}

/// Discovers `KeyedCache` slots belonging to `owner_fn`'s `c(N)` that are lazily initialized via
/// a nested closure or helper (e.g. `KeyedCache::from_slot(&__mires_cache, slot)` inside
/// `items.with(|list| ...)`), and indexes them into `private_caches` using the same fail-closed
/// `analyze_private_cache_seeds` audit.
pub(in super::super) fn discover_indirect_private_caches(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    owner_fn: &JsName,
    owner_cache_aliases: &BTreeSet<ValueId>,
    direct_kc_slots: &BTreeSet<usize>,
    private_caches: &mut PrivateCacheIndex,
) {
    let owner = PrivateCacheOwnerCtx {
        table,
        funcs,
        items,
        owner_fn,
        owner_cache_aliases,
    };
    IndirectCacheDiscoverer::new(owner, direct_kc_slots).run(private_caches);
}
