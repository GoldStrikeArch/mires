//! Per-key backward slicing, dependency extraction, integer key unstringification, diamond
//! arm-tag narrowing, guarded loop sinking, and soundness verification (`KeyedSitePlanner`).

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::TypeId;

use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::repr::{CellId, Func, Op, OpKind, RBlockId, RTerm, Root, ValueId};
use crate::opt::cfg::Cfg;

use super::super::analysis::eq_class_of_with_rcfree;
use super::super::common::{build_defs_and_uses, can_reach_return, DefsAndUses};
use super::super::mutable_box::BoxReadCheckCtx;
use super::super::read_only::is_effectively_noop_drop_with_rcfree;
use super::discover::{build_func_mut_info, op_direct_or_boxref_callee};
use super::slice::{
    add_value_or_ref_dep, find_innermost_loop_containing, find_unstringified_small_int_key,
    is_dep_leaf_projection, is_static_str_erase, is_valid_map_key_ty, is_zero_cost_leaf_val,
    op_is_keyed_absorbable, peel_pure_switch_diamond, try_absorb_fresh_objlit_with_propsets,
    try_plan_sunk_guarded_region, DiamondPeelResult, SliceFuncCtx, SliceWindowChecks,
    SunkGuardedRegionInput,
};
use super::{
    FuncMutInfo, KeyedDep, KeyedProgramEnv, KeyedSiteKind, KeyedWrapperInfo, PlannedDiamondArmTag,
    PlannedKeyedSite, RawKeyedSite, SunkGuardedRegion, MAX_KEYED_DEPS,
};

pub(super) struct SitePlanInputs<'a> {
    pub(super) keyed_wrappers: &'a BTreeMap<JsName, KeyedWrapperInfo>,
    pub(super) callee_slot_box_len: &'a BTreeMap<JsName, u32>,
    pub(super) reaches_keyed_site: &'a BTreeSet<JsName>,
    pub(super) claimed: &'a BTreeSet<(RBlockId, usize)>,
    pub(super) claimed_sunk_blocks: &'a BTreeSet<RBlockId>,
}

pub(super) fn plan_keyed_site(
    env: &KeyedProgramEnv<'_>,
    func: &Func,
    interns: &Interns,
    inputs: &SitePlanInputs<'_>,
    site: RawKeyedSite,
) -> Result<PlannedKeyedSite, &'static str> {
    let cfg = Cfg::of(func);
    let in_loop = cfg.looping_blocks();
    let du = build_defs_and_uses(func);
    let mut_info = build_func_mut_info(env, func, interns, &cfg.doms);
    let can_reach_ret = can_reach_return(func);

    let bi = site.block;
    let anchor_oi = site.op_idx;
    if inputs.claimed.contains(&(bi, anchor_oi)) {
        return Err("already-claimed");
    }

    // Verify key can be converted to a primitive JS `Map` key.
    if !is_valid_map_key_ty(interns, env.heap, func.values[site.key_val].ty) {
        return Err("key-not-primitive-compatible");
    }

    // Restrict slicing to the same loop nesting level as `bi` (if `bi` is in a loop, stay inside
    // the innermost natural loop containing `bi` so loop-invariant definitions outside the loop
    // are never sunk inside the loop!).
    let enclosing_loop = if in_loop[bi.0 as usize] {
        find_innermost_loop_containing(&cfg, bi)
    } else {
        None
    };

    KeyedSitePlanner {
        env: *env,
        func,
        interns,
        inputs,
        cfg: &cfg,
        in_loop: &in_loop,
        du: &du,
        mut_info: &mut_info,
        can_reach_ret: &can_reach_ret,
        enclosing_loop,
        site,
        key_protected: BTreeSet::new(),
        slice_set: BTreeSet::from([(bi, anchor_oi)]),
        local_cells_in_slice: BTreeSet::new(),
        dep_set: BTreeSet::new(),
        diamond_arm_tags: Vec::new(),
        diamond_tag_index: BTreeMap::new(),
        sunk_regions: Vec::new(),
        worklist: Vec::new(),
        visited_vals: BTreeSet::new(),
        deferred_multi_use: BTreeSet::new(),
        finalized_external: BTreeSet::new(),
    }
    .plan()
}

struct KeyedSitePlanner<'a> {
    env: KeyedProgramEnv<'a>,
    func: &'a Func,
    interns: &'a Interns,
    inputs: &'a SitePlanInputs<'a>,
    cfg: &'a Cfg,
    in_loop: &'a [bool],
    du: &'a DefsAndUses,
    mut_info: &'a FuncMutInfo,
    can_reach_ret: &'a [bool],
    enclosing_loop: Option<(RBlockId, BTreeSet<RBlockId>)>,
    site: RawKeyedSite,
    key_protected: BTreeSet<(RBlockId, usize)>,
    slice_set: BTreeSet<(RBlockId, usize)>,
    local_cells_in_slice: BTreeSet<CellId>,
    dep_set: BTreeSet<KeyedDep>,
    diamond_arm_tags: Vec<PlannedDiamondArmTag>,
    diamond_tag_index: BTreeMap<(RBlockId, usize), usize>,
    sunk_regions: Vec<SunkGuardedRegion>,
    worklist: Vec<ValueId>,
    visited_vals: BTreeSet<ValueId>,
    deferred_multi_use: BTreeSet<ValueId>,
    finalized_external: BTreeSet<ValueId>,
}

impl<'a> KeyedSitePlanner<'a> {
    fn slice_ctx(&self) -> SliceFuncCtx<'a> {
        SliceFuncCtx {
            func: self.func,
            interns: self.interns,
            items: self.env.items,
            du: self.du,
            mut_info: self.mut_info,
            doms: &self.cfg.doms,
            heap: self.env.heap,
            facts: self.env.facts,
        }
    }

    fn is_in_slice_window(&self, b: RBlockId, o: usize) -> bool {
        let doms = &self.cfg.doms;
        let bi = self.site.block;
        let anchor_oi = self.site.op_idx;
        if !doms.is_reachable(b) || !doms.dominates(b, bi) {
            return false;
        }
        match &self.enclosing_loop {
            Some((_hdr, lset)) => {
                if !lset.contains(&b) {
                    return false;
                }
            }
            None => {
                if self.in_loop[b.0 as usize] {
                    return false;
                }
            }
        }
        if b == bi {
            o < anchor_oi
        } else {
            o < self.func.blocks[b].plain_ops.len()
                || (o == self.func.blocks[b].plain_ops.len()
                    && self.func.blocks[b].invoke_op().is_some())
        }
    }

    fn is_noop_drop_loc(&self, ub: RBlockId, uo: usize) -> bool {
        let blk = &self.func.blocks[ub];
        let Some(op) = blk.op(uo) else {
            return false;
        };
        if uo == blk.plain_ops.len()
            && !matches!(&blk.term, RTerm::Invoke { normal, .. } if normal.args.is_empty())
        {
            return false;
        }
        matches!(
            &op.kind,
            OpKind::Drop { root, path, glue }
                if is_effectively_noop_drop_with_rcfree(
                    self.func,
                    self.interns,
                    self.env.funcs,
                    Some(self.env.heap),
                    &self.env.facts.committed_rcfree,
                    *root,
                    path,
                    glue,
                )
        )
    }

    fn plan(mut self) -> Result<PlannedKeyedSite, &'static str> {
        // Task A2: If `site.key_val` is defined by stringifying a small integer scalar
        // (`i8 | u8 | i16 | u16 | i32 | u32`) via `"" + raw_int` / `IntToString`, protect `raw_int`
        // instead of `site.key_val` so the stringification ops absorb into `miss_bb` and `Map`
        // hashes directly on the SMI integer!
        let unstringified_int_key = find_unstringified_small_int_key(
            &self.env,
            &self.slice_ctx(),
            &|b, o| self.is_in_slice_window(b, o),
            self.inputs.claimed,
            (self.site.block, self.site.op_idx),
            self.site.key_val,
        );
        let protected_key_root = unstringified_int_key.unwrap_or(self.site.key_val);
        self.collect_key_protected(protected_key_root);
        self.seed_anchor(unstringified_int_key)?;
        self.build_slice_fixpoint(protected_key_root)?;

        if self.dep_set.len() > MAX_KEYED_DEPS {
            return Err("too-many-deps");
        }

        // Determine final `map_key_val`: use `unstringified_int_key` only if `site.key_val`'s
        // stringification op was actually absorbed into `slice_set` (i.e. no external uses!).
        let map_key_val = match unstringified_int_key {
            Some(raw_int)
                if self.du.defs[self.site.key_val]
                    .is_some_and(|loc| self.slice_set.contains(&loc)) =>
            {
                raw_int
            }
            _ => self.site.key_val,
        };

        let noop_drops_to_erase = self.verify_safety(map_key_val)?;

        // Sort `slice_ops` in topological (RPO block rank, op index) order.
        let mut rpo_rank: IndexVec<RBlockId, usize> =
            IndexVec::from_elem(usize::MAX, self.func.blocks.len());
        for (rank, &b_id) in self.cfg.doms.rpo.iter().enumerate() {
            rpo_rank[b_id] = rank;
        }
        let mut slice_ops: Vec<(RBlockId, usize)> = self.slice_set.iter().copied().collect();
        slice_ops.sort_by_key(|&(b, o)| (rpo_rank[b], o));

        let slot_box_len = self.compute_slot_box_len(&slice_ops);
        let clear_kc0_on_miss = self.compute_clear_kc0_on_miss(&slice_ops, slot_box_len);

        Ok(PlannedKeyedSite {
            anchor_block: self.site.block,
            anchor_oi: self.site.op_idx,
            anchor_is_invoke: self.site.is_invoke,
            kind: self.site.kind,
            out_val: self.site.out_val,
            out_ty: self.site.out_ty,
            map_key_val,
            slice_ops,
            noop_drops_to_erase: noop_drops_to_erase.into_iter().collect(),
            deps: self.dep_set.into_iter().collect(),
            diamond_arm_tags: self.diamond_arm_tags,
            sunk_regions: self.sunk_regions,
            slot_box_len,
            clear_kc0_on_miss,
            site_id: 0,
        })
    }

    fn collect_key_protected(&mut self, protected_key_root: ValueId) {
        let mut kw = vec![protected_key_root];
        let mut kseen = BTreeSet::new();
        while let Some(kv) = kw.pop() {
            if !kseen.insert(kv) {
                continue;
            }
            if let Some((kb, ko)) = self.du.defs[kv] {
                self.key_protected.insert((kb, ko));
                if let Some(kop) = self.func.blocks[kb].op(ko) {
                    kop.kind.for_each_use(|u| kw.push(u));
                }
            }
        }
    }

    fn seed_anchor(&mut self, unstringified_int_key: Option<ValueId>) -> Result<(), &'static str> {
        let anchor_op = self.func.blocks[self.site.block]
            .op(self.site.op_idx)
            .ok_or("no-anchor-op")?;
        let check_ctx = BoxReadCheckCtx {
            func: self.func,
            interns: self.interns,
            items: self.env.items,
            mb_facts: &self.env.facts.mutable_box,
            du: self.du,
            stable_values: None,
        };
        if self
            .mut_info
            .mutable_box
            .op_reads_mutable_host_box(anchor_op, &check_ctx)
        {
            return Err("anchor-reads-mutable-host-box");
        }
        if let KeyedSiteKind::InlinePropSet { el_val } = self.site.kind {
            self.seed_inline_propset(anchor_op, el_val, unstringified_int_key)
        } else {
            anchor_op.kind.for_each_use(|u| self.worklist.push(u));
            Ok(())
        }
    }

    fn seed_inline_propset(
        &mut self,
        anchor_op: &Op,
        el_val: ValueId,
        unstringified_int_key: Option<ValueId>,
    ) -> Result<(), &'static str> {
        let types = &self.interns.types;
        let doms = &self.cfg.doms;
        let bi = self.site.block;
        let anchor_oi = self.site.op_idx;

        let (eb, eo) = self.du.defs[el_val].ok_or("inline-propset-el-param")?;
        if !self.is_in_slice_window(eb, eo)
            || self.inputs.claimed.contains(&(eb, eo))
            || self.key_protected.contains(&(eb, eo))
        {
            return Err("inline-propset-el-outside-window");
        }
        let sctx = self.slice_ctx();
        let el_op = self.func.blocks[eb]
            .op(eo)
            .ok_or("inline-propset-el-missing")?;
        if !op_is_keyed_absorbable(el_op, &sctx) {
            return Err("inline-propset-el-impure");
        }
        self.slice_set.insert((eb, eo));
        if let OpKind::Call { args, .. } = &anchor_op.kind {
            if let Some(&recv) = args.first() {
                let mut cur = recv;
                for _ in 0..16 {
                    if cur == el_val {
                        break;
                    }
                    let Some((cb, co)) = self.du.defs[cur] else {
                        break;
                    };
                    if !self.is_in_slice_window(cb, co)
                        || self.inputs.claimed.contains(&(cb, co))
                        || self.key_protected.contains(&(cb, co))
                    {
                        return Err("inline-propset-chain-outside-window");
                    }
                    let Some(cop) = self.func.blocks[cb].op(co) else {
                        break;
                    };
                    if !op_is_keyed_absorbable(cop, &sctx) {
                        return Err("inline-propset-chain-impure");
                    }
                    self.slice_set.insert((cb, co));
                    let next = match &cop.kind {
                        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => Some(*s),
                        OpKind::Field { base, .. } => Some(*base),
                        OpKind::Aggregate { fields, .. } => fields
                            .iter()
                            .copied()
                            .find(|&f| !types.is_zst(self.func.values[f].ty)),
                        OpKind::Call { args: cargs, .. } if cargs.len() == 1 => Some(cargs[0]),
                        _ => None,
                    };
                    let Some(n) = next else {
                        break;
                    };
                    cur = n;
                }
            }
        }
        // Verify `el_val` has NO reachable uses before `(bi, anchor_oi)` outside `slice_set`
        // (post-anchor uses are rewritten to `join_param`!).
        let has_pre_anchor_use = self.du.uses[el_val].iter().any(|&(ub, uo)| {
            if !doms.is_reachable(ub) || self.slice_set.contains(&(ub, uo)) {
                return false;
            }
            !(doms.dominates(bi, ub) && (ub != bi || uo > anchor_oi))
        }) || (self.du.term_uses[el_val]
            && self.func.blocks.iter_enumerated().any(|(tb, tblk)| {
                if !doms.is_reachable(tb) || doms.dominates(bi, tb) {
                    return false;
                }
                let mut uses = false;
                tblk.term.for_each_use(|u| {
                    if u == el_val {
                        uses = true;
                    }
                });
                uses
            }));
        if has_pre_anchor_use {
            return Err("inline-propset-el-pre-use");
        }
        el_op.kind.for_each_use(|u| self.worklist.push(u));
        if unstringified_int_key.is_some() {
            self.worklist.push(self.site.key_val);
        }
        Ok(())
    }

    fn build_slice_fixpoint(&mut self, protected_key_root: ValueId) -> Result<(), &'static str> {
        loop {
            while let Some(v) = self.worklist.pop() {
                self.process_value(v, protected_key_root)?;
            }
            if !self.drain_deferred_multi_use() {
                break;
            }
        }
        Ok(())
    }

    fn process_value(
        &mut self,
        v: ValueId,
        protected_key_root: ValueId,
    ) -> Result<(), &'static str> {
        if !self.visited_vals.insert(v) {
            return Ok(());
        }
        let v_ty = self.func.values[v].ty;
        if self.interns.types.is_zst(v_ty)
            || is_zero_cost_leaf_val(self.func, self.interns, self.du, v)
        {
            return Ok(());
        }

        let sctx = self.slice_ctx();
        let anchor = (self.site.block, self.site.op_idx);

        // Never absorb `protected_key_root` or its defining ops into `miss_bb`.
        if v == protected_key_root {
            return add_value_or_ref_dep(&sctx, v, anchor, &mut self.dep_set, &mut self.worklist);
        }

        // Task B3: Condition-narrowed guarded SESE loop sinking for local empty containers.
        if self.try_sink_guarded_container(v)? {
            return Ok(());
        }

        // Absorb a fresh `ObjLit` together with its in-window `PropSet` initializers.
        if !self.mut_info.val_mut_locs[v].is_empty() && self.try_absorb_objlit(v) {
            return Ok(());
        }

        if self.try_absorb_def(v, v_ty)? {
            return Ok(());
        }

        // External dependency: try pure Switch diamond peeling (with constant-leaf arm-tag
        // narrowing!) for non-entry block params first, then comparable / `&T` / closure peel.
        if self.try_peel_diamond(v, v_ty) {
            return Ok(());
        }

        add_value_or_ref_dep(&sctx, v, anchor, &mut self.dep_set, &mut self.worklist)
    }

    fn try_sink_guarded_container(&mut self, v: ValueId) -> Result<bool, &'static str> {
        if self.mut_info.val_mut_locs[v].is_empty()
            || self.mut_info.val_mut_locs[v]
                .iter()
                .all(|loc| self.slice_set.contains(loc))
        {
            return Ok(false);
        }
        let Some((_lhdr, ref loop_blocks)) = self.enclosing_loop else {
            return Ok(false);
        };
        let sctx = self.slice_ctx();
        let is_in_win = |b, o| self.is_in_slice_window(b, o);
        let Some((region, ext_vals, ext_cells)) =
            try_plan_sunk_guarded_region(SunkGuardedRegionInput {
                env: self.env,
                ctx: sctx,
                cfg: self.cfg,
                can_reach_ret: self.can_reach_ret,
                loop_blocks,
                is_in_slice_window: &is_in_win,
                claimed: self.inputs.claimed,
                claimed_sunk_blocks: self.inputs.claimed_sunk_blocks,
                key_protected: &self.key_protected,
                slice_set: &self.slice_set,
                existing_sunk: &self.sunk_regions,
                anchor_bb: self.site.block,
                container_val: v,
            })
        else {
            return Ok(false);
        };
        let r_idx = self.sunk_regions.len();
        self.sunk_regions.push(region);
        self.dep_set.insert(KeyedDep::GuardedCond(r_idx));
        for u in ext_vals {
            self.worklist.push(u);
        }
        for c in ext_cells {
            let cty = self.func.cells[c].ty;
            if eq_class_of_with_rcfree(
                self.interns,
                self.env.heap,
                &self.env.facts.committed_rcfree,
                cty,
            )
            .is_comparable()
            {
                self.dep_set.insert(KeyedDep::CellLoad(c, cty));
            } else if let Some(&(_, _, sv)) = self.mut_info.cell_stores[c].first() {
                self.worklist.push(sv);
            } else {
                return Err("sunk-region-ext-cell-unbacked");
            }
        }
        Ok(true)
    }

    fn try_absorb_objlit(&mut self, v: ValueId) -> bool {
        let sctx = self.slice_ctx();
        let func = self.func;
        let interns = self.interns;
        let doms = &self.cfg.doms;
        let bi = self.site.block;
        let anchor_oi = self.site.op_idx;
        let in_loop = self.in_loop;
        let enclosing_loop = &self.enclosing_loop;
        let funcs = self.env.funcs;
        let heap = self.env.heap;

        let is_in_win = |b: RBlockId, o: usize| -> bool {
            if !doms.is_reachable(b) || !doms.dominates(b, bi) {
                return false;
            }
            match enclosing_loop {
                Some((_, lset)) => {
                    if !lset.contains(&b) {
                        return false;
                    }
                }
                None => {
                    if in_loop[b.0 as usize] {
                        return false;
                    }
                }
            }
            if b == bi {
                o < anchor_oi
            } else {
                o < func.blocks[b].plain_ops.len()
                    || (o == func.blocks[b].plain_ops.len() && func.blocks[b].invoke_op().is_some())
            }
        };
        let is_noop = |ub: RBlockId, uo: usize| -> bool {
            let blk = &func.blocks[ub];
            let Some(op) = blk.op(uo) else {
                return false;
            };
            if uo == blk.plain_ops.len()
                && !matches!(&blk.term, RTerm::Invoke { normal, .. } if normal.args.is_empty())
            {
                return false;
            }
            matches!(
                &op.kind,
                OpKind::Drop { root, path, glue }
                    if is_effectively_noop_drop_with_rcfree(
                        func,
                        interns,
                        funcs,
                        Some(heap),
                        &self.env.facts.committed_rcfree,
                        *root,
                        path,
                        glue,
                    )
            )
        };
        let checks = SliceWindowChecks {
            is_in_window: &is_in_win,
            is_noop_drop_loc: &is_noop,
            claimed: self.inputs.claimed,
            key_protected: &self.key_protected,
        };
        try_absorb_fresh_objlit_with_propsets(
            &sctx,
            &checks,
            v,
            &mut self.slice_set,
            &mut self.worklist,
        )
    }

    fn try_absorb_def(&mut self, v: ValueId, v_ty: TypeId) -> Result<bool, &'static str> {
        if !self.mut_info.val_mut_locs[v]
            .iter()
            .all(|loc| self.slice_set.contains(loc))
        {
            return Ok(false);
        }
        let Some((def_bi, def_oi)) = self.du.defs[v] else {
            return Ok(false);
        };
        if !self.is_in_slice_window(def_bi, def_oi)
            || self.inputs.claimed.contains(&(def_bi, def_oi))
            || self.key_protected.contains(&(def_bi, def_oi))
        {
            return Ok(false);
        }
        let def_is_invoke = def_oi == self.func.blocks[def_bi].plain_ops.len();
        let invoke_edges_bare = !def_is_invoke
            || matches!(
                &self.func.blocks[def_bi].term,
                RTerm::Invoke { normal, unwind, .. }
                    if normal.args.is_empty() && unwind.args.is_empty()
            );
        if !invoke_edges_bare {
            return Ok(false);
        }
        let Some(def_op) = self.func.blocks[def_bi].op(def_oi) else {
            return Ok(false);
        };
        let single_scope_use = !self.du.term_uses[v]
            && self.du.uses[v]
                .iter()
                .filter(|&&(ub, _)| self.cfg.doms.is_reachable(ub))
                .all(|&(ub, uo)| {
                    self.slice_set.contains(&(ub, uo)) || self.is_noop_drop_loc(ub, uo)
                });
        let sctx = self.slice_ctx();
        let stop_at_dep_leaf = is_static_str_erase(&sctx, def_op)
            || is_dep_leaf_projection(&sctx, &|b, o| self.is_in_slice_window(b, o), v_ty, def_op);
        let absorbable_candidate = !stop_at_dep_leaf && op_is_keyed_absorbable(def_op, &sctx);
        if absorbable_candidate && !single_scope_use && !self.finalized_external.contains(&v) {
            self.deferred_multi_use.insert(v);
            return Ok(true);
        }
        if !(single_scope_use && absorbable_candidate) {
            return Ok(false);
        }

        match &def_op.kind {
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path,
                mutable,
            }
            | OpKind::RawView {
                root: Root::Cell(cell),
                path,
                mutable,
            } => {
                self.absorb_cell_view((def_bi, def_oi), *cell, path.is_empty(), *mutable)?;
                Ok(true)
            }
            OpKind::BorrowView {
                root: Root::Value(base),
                path,
                mutable: true,
            }
            | OpKind::RawView {
                root: Root::Value(base),
                path,
                mutable: true,
            } => {
                self.absorb_mut_value_view((def_bi, def_oi), *base, path.is_empty())?;
                Ok(true)
            }
            OpKind::CellLoad(cell) => {
                self.absorb_cell_load((def_bi, def_oi), *cell)?;
                Ok(true)
            }
            _ => {
                self.slice_set.insert((def_bi, def_oi));
                def_op.kind.for_each_use(|u| self.worklist.push(u));
                Ok(true)
            }
        }
    }

    fn absorb_cell_view(
        &mut self,
        def_loc: (RBlockId, usize),
        cell: CellId,
        empty_path: bool,
        mutable: bool,
    ) -> Result<(), &'static str> {
        if !empty_path {
            return Err("borrow-cell-nonempty-path");
        }
        let stores = &self.mut_info.cell_stores[cell];
        if stores.len() != 1 {
            return Err("borrow-cell-multi-store");
        }
        let (sbi, soi, stored_v) = stores[0];
        if mutable {
            if !self.is_in_slice_window(sbi, soi)
                || self.inputs.claimed.contains(&(sbi, soi))
                || self.mut_info.cell_has_real_drop[cell]
            {
                return Err("mut-cell-unsafe");
            }
            let exclusive = self.mut_info.cell_uses[cell]
                .iter()
                .all(|loc| *loc == def_loc || *loc == (sbi, soi) || self.slice_set.contains(loc));
            if !exclusive {
                return Err("mut-cell-not-exclusive");
            }
            self.slice_set.insert(def_loc);
            self.slice_set.insert((sbi, soi));
            self.local_cells_in_slice.insert(cell);
            self.worklist.push(stored_v);
            return Ok(());
        }
        if !self.mut_info.cell_mutated_in_place[cell]
            && self.cfg.doms.dominates(sbi, self.site.block)
            && (sbi != self.site.block || soi < self.site.op_idx)
        {
            self.absorb_immutable_single_store_cell(def_loc, cell, (sbi, soi), stored_v);
            return Ok(());
        }
        Err("borrow-cell-multi-store")
    }

    fn absorb_mut_value_view(
        &mut self,
        def_loc: (RBlockId, usize),
        base: ValueId,
        empty_path: bool,
    ) -> Result<(), &'static str> {
        if !empty_path {
            return Err("mut-val-nonempty-path");
        }
        let exclusive_base = !self.du.term_uses[base]
            && self.du.uses[base]
                .iter()
                .all(|loc| *loc == def_loc || self.slice_set.contains(loc));
        if !exclusive_base {
            return Err("mut-val-not-exclusive");
        }
        self.slice_set.insert(def_loc);
        self.worklist.push(base);
        Ok(())
    }

    fn absorb_cell_load(
        &mut self,
        def_loc: (RBlockId, usize),
        cell: CellId,
    ) -> Result<(), &'static str> {
        if self.mut_info.cell_mutated_in_place[cell] {
            return Err("cell-load-mutated-in-place");
        }
        let stores = &self.mut_info.cell_stores[cell];
        if stores.len() == 1 {
            let (sbi, soi, stored_v) = stores[0];
            if self.cfg.doms.dominates(sbi, self.site.block)
                && (sbi != self.site.block || soi < self.site.op_idx)
            {
                self.absorb_immutable_single_store_cell(def_loc, cell, (sbi, soi), stored_v);
                return Ok(());
            }
        }
        Err("cell-load-multi-store")
    }

    fn absorb_immutable_single_store_cell(
        &mut self,
        def_loc: (RBlockId, usize),
        cell: CellId,
        store_loc: (RBlockId, usize),
        stored_v: ValueId,
    ) {
        let cell_exclusive = self.is_in_slice_window(store_loc.0, store_loc.1)
            && !self.inputs.claimed.contains(&store_loc)
            && !self.key_protected.contains(&store_loc)
            && !self.mut_info.cell_has_real_drop[cell]
            && self.mut_info.cell_uses[cell]
                .iter()
                .all(|loc| *loc == def_loc || *loc == store_loc || self.slice_set.contains(loc));
        if cell_exclusive {
            self.slice_set.insert(def_loc);
            self.slice_set.insert(store_loc);
            self.local_cells_in_slice.insert(cell);
            self.worklist.push(stored_v);
            return;
        }
        let cell_ty = self.func.cells[cell].ty;
        if eq_class_of_with_rcfree(
            self.interns,
            self.env.heap,
            &self.env.facts.committed_rcfree,
            cell_ty,
        )
        .is_comparable()
        {
            self.dep_set.insert(KeyedDep::CellLoad(cell, cell_ty));
        } else {
            self.worklist.push(stored_v);
        }
        self.slice_set.insert(def_loc);
    }

    fn try_peel_diamond(&mut self, v: ValueId, v_ty: TypeId) -> bool {
        let Some(&(pbi, ppos)) = self.mut_info.param_block.get(&v) else {
            return false;
        };
        if pbi == RBlockId(0) {
            return false;
        }
        let eq = eq_class_of_with_rcfree(
            self.interns,
            self.env.heap,
            &self.env.facts.committed_rcfree,
            v_ty,
        );
        let is_str_eq = matches!(eq, super::super::analysis::EqClass::StrStrictEq);
        if eq.is_comparable() && !is_str_eq {
            return false;
        }
        let Some(peeled) =
            peel_pure_switch_diamond(&self.slice_ctx(), self.in_loop, self.site.block, pbi, ppos)
        else {
            return false;
        };
        match peeled {
            DiamondPeelResult::SingleConst => {}
            DiamondPeelResult::ArmTag(tag_plan) => {
                let idx = *self
                    .diamond_tag_index
                    .entry((tag_plan.join_bb, tag_plan.param_pos))
                    .or_insert_with(|| {
                        let i = self.diamond_arm_tags.len();
                        self.diamond_arm_tags.push(tag_plan);
                        i
                    });
                self.dep_set.insert(KeyedDep::DiamondArmTag(idx));
            }
            DiamondPeelResult::FreeDeps(diamond_deps) => {
                // Dynamic `&str` diamonds are directly comparable in O(1) via `StrStrictEq`
                // without exploding into the scrutinee and every arm's free inputs.
                if is_str_eq {
                    return false;
                }
                self.worklist.extend(diamond_deps);
            }
        }
        true
    }

    fn drain_deferred_multi_use(&mut self) -> bool {
        let ready: Vec<ValueId> = self
            .deferred_multi_use
            .iter()
            .copied()
            .filter(|&dv| {
                !self.du.term_uses[dv]
                    && self.du.uses[dv]
                        .iter()
                        .filter(|&&(ub, _)| self.cfg.doms.is_reachable(ub))
                        .all(|&(ub, uo)| {
                            self.slice_set.contains(&(ub, uo)) || self.is_noop_drop_loc(ub, uo)
                        })
            })
            .collect();
        if !ready.is_empty() {
            for dv in ready {
                self.deferred_multi_use.remove(&dv);
                self.visited_vals.remove(&dv);
                self.worklist.push(dv);
            }
            return true;
        }
        if self.deferred_multi_use.is_empty() {
            return false;
        }
        let remaining: Vec<ValueId> = core::mem::take(&mut self.deferred_multi_use)
            .into_iter()
            .collect();
        for dv in remaining {
            self.finalized_external.insert(dv);
            self.visited_vals.remove(&dv);
            self.worklist.push(dv);
        }
        true
    }

    fn verify_safety(
        &self,
        map_key_val: ValueId,
    ) -> Result<BTreeSet<(RBlockId, usize)>, &'static str> {
        let mut noop_drops = self.verify_slice_uses_and_collect_noop_drops()?;
        self.verify_sunk_container_uses(&mut noop_drops)?;
        self.verify_no_move_past()?;
        self.verify_dominance(map_key_val)?;
        Ok(noop_drops)
    }

    fn verify_slice_uses_and_collect_noop_drops(
        &self,
    ) -> Result<BTreeSet<(RBlockId, usize)>, &'static str> {
        let doms = &self.cfg.doms;
        let bi = self.site.block;
        let anchor_oi = self.site.op_idx;
        let mut noop_drops_to_erase: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
        let inline_el_def = match self.site.kind {
            KeyedSiteKind::InlinePropSet { el_val } => self.du.defs[el_val],
            _ => None,
        };
        for &(sb, so) in &self.slice_set {
            if (sb, so) == (bi, anchor_oi) || Some((sb, so)) == inline_el_def {
                continue;
            }
            if let Some(res) = self.func.blocks[sb].op(so).and_then(|o| o.result) {
                if self.du.term_uses[res] {
                    return Err("safety-use-outside-slice");
                }
                for &(ub, uo) in &self.du.uses[res] {
                    if !doms.is_reachable(ub) || self.slice_set.contains(&(ub, uo)) {
                        continue;
                    }
                    if self.is_noop_drop_loc(ub, uo) {
                        noop_drops_to_erase.insert((ub, uo));
                    } else {
                        return Err("safety-use-outside-slice");
                    }
                }
            }
        }
        Ok(noop_drops_to_erase)
    }

    fn verify_sunk_container_uses(
        &self,
        noop_drops_to_erase: &mut BTreeSet<(RBlockId, usize)>,
    ) -> Result<(), &'static str> {
        let doms = &self.cfg.doms;
        for sr in &self.sunk_regions {
            if self.du.term_uses[sr.container_val] {
                let outside_term = self.func.blocks.iter_enumerated().any(|(tb, tblk)| {
                    doms.is_reachable(tb) && !sr.body_blocks.contains(&tb) && {
                        let mut used = false;
                        tblk.term.for_each_use(|u| {
                            if u == sr.container_val {
                                used = true;
                            }
                        });
                        used
                    }
                });
                if outside_term {
                    return Err("safety-sunk-container-term-use");
                }
            }
            for &(ub, uo) in &self.du.uses[sr.container_val] {
                if !doms.is_reachable(ub)
                    || self.slice_set.contains(&(ub, uo))
                    || sr.body_blocks.contains(&ub)
                {
                    continue;
                }
                if self.is_noop_drop_loc(ub, uo) {
                    noop_drops_to_erase.insert((ub, uo));
                } else {
                    return Err("safety-sunk-container-use-outside");
                }
            }
        }
        Ok(())
    }

    fn verify_no_move_past(&self) -> Result<(), &'static str> {
        let doms = &self.cfg.doms;
        let bi = self.site.block;
        let anchor_oi = self.site.op_idx;
        let mut all_sunk = self.slice_set.clone();
        for sr in &self.sunk_regions {
            for &bb in &sr.body_blocks {
                let blk = &self.func.blocks[bb];
                let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
                for oi in 0..max_oi {
                    all_sunk.insert((bb, oi));
                }
            }
        }
        for &(sb, so) in &all_sunk {
            if (sb, so) == (bi, anchor_oi) {
                continue;
            }
            if super::super::common::op_sinks_past_move_or_mut(
                self.func,
                doms,
                self.du,
                &all_sunk,
                &self.local_cells_in_slice,
                (sb, so),
                (bi, anchor_oi),
                &self.mut_info.move_locs,
                &self.mut_info.val_mut_locs,
                &self.mut_info.cell_stores,
                &self.mut_info.cell_mut_locs,
            ) {
                return Err("safety-sunk-past-move");
            }
        }
        Ok(())
    }

    fn verify_dominance(&self, map_key_val: ValueId) -> Result<(), &'static str> {
        let doms = &self.cfg.doms;
        let bi = self.site.block;
        let anchor_oi = self.site.op_idx;
        for cell in &self.local_cells_in_slice {
            if self.mut_info.cell_stores[*cell]
                .iter()
                .any(|&(sb, so, _)| !self.slice_set.contains(&(sb, so)))
            {
                return Err("safety-local-cell-external-store");
            }
        }
        let check_dom_outside = |v: ValueId| -> Result<(), &'static str> {
            if let Some((db, do_)) = self.du.defs[v] {
                if self.slice_set.contains(&(db, do_))
                    || self.sunk_regions.iter().any(|sr| sr.alloc_op == (db, do_))
                {
                    return Err("safety-dep-inside-slice");
                }
                if !doms.dominates(db, bi) || (db == bi && do_ >= anchor_oi) {
                    return Err("safety-dep-no-dom");
                }
            } else if let Some(&(pb, _)) = self.mut_info.param_block.get(&v) {
                if !doms.dominates(pb, bi) {
                    return Err("safety-dep-param-no-dom");
                }
            } else {
                return Err("safety-dep-undef");
            }
            Ok(())
        };
        check_dom_outside(map_key_val)?;
        for dep in &self.dep_set {
            match *dep {
                KeyedDep::Val(v, _)
                | KeyedDep::RefDeref(v, _)
                | KeyedDep::ClosureUpvar { base: v, .. } => check_dom_outside(v)?,
                KeyedDep::CellLoad(_, _)
                | KeyedDep::DiamondArmTag(_)
                | KeyedDep::GuardedCond(_) => {}
            }
        }
        Ok(())
    }

    fn compute_slot_box_len(&self, slice_ops: &[(RBlockId, usize)]) -> u32 {
        let mut slot_box_len = match &self.site.kind {
            KeyedSiteKind::WrapperCall(wname) => self
                .inputs
                .keyed_wrappers
                .get(wname)
                .map_or(0, |w| w.slot_box_len),
            _ => 0,
        };
        if !self.inputs.callee_slot_box_len.is_empty() {
            for &(sb, so) in slice_ops {
                if let Some(op) = self.func.blocks[sb].op(so) {
                    if let Some(cname) =
                        op_direct_or_boxref_callee(op, self.func, self.interns, self.env.items)
                    {
                        if let Some(&len) = self.inputs.callee_slot_box_len.get(&cname) {
                            slot_box_len = slot_box_len.max(len);
                        }
                    }
                }
            }
            for sr in &self.sunk_regions {
                for &b in &sr.body_blocks {
                    for op in self.func.blocks[b].all_ops() {
                        if let Some(cname) =
                            op_direct_or_boxref_callee(op, self.func, self.interns, self.env.items)
                        {
                            if let Some(&len) = self.inputs.callee_slot_box_len.get(&cname) {
                                slot_box_len = slot_box_len.max(len);
                            }
                        }
                    }
                }
            }
        }
        slot_box_len
    }

    fn compute_clear_kc0_on_miss(
        &self,
        slice_ops: &[(RBlockId, usize)],
        slot_box_len: u32,
    ) -> bool {
        if slot_box_len > 0 || self.inputs.reaches_keyed_site.is_empty() {
            return false;
        }
        if let KeyedSiteKind::WrapperCall(wname) = &self.site.kind {
            if self.inputs.reaches_keyed_site.contains(wname) {
                return true;
            }
        }
        for &(sb, so) in slice_ops {
            if let Some(op) = self.func.blocks[sb].op(so) {
                if let Some(cname) =
                    op_direct_or_boxref_callee(op, self.func, self.interns, self.env.items)
                {
                    if self.inputs.reaches_keyed_site.contains(&cname) {
                        return true;
                    }
                }
            }
        }
        for sr in &self.sunk_regions {
            for &b in &sr.body_blocks {
                for op in self.func.blocks[b].all_ops() {
                    if let Some(cname) =
                        op_direct_or_boxref_callee(op, self.func, self.interns, self.env.items)
                    {
                        if self.inputs.reaches_keyed_site.contains(&cname) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
}
