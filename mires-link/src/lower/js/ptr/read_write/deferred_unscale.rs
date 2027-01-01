//! Deferred `unscale_scalar` closure analysis (`DeferredUnscaleClosure`) and canonical
//! byte-pointer origin resolution for safe `ptr_offset_from`.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CastKind, DropGlue};
use mires_object::jir::types::{
    AdtKind, FieldIdx, FieldKey, IntWidth, TypeId, TypeKind, TypeTable, VariantIdx,
};

use super::super::super::{value, JsCx, LowerEnv};
use super::super::use_index::{PtrUseIndex, PtrUseSite};
use super::le_bytes::scalar_int_le_spec;

/// Whole-closure pointer-world and scale-elision flags shared across deferred unscale analyses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct DeferredUnscaleFlags {
    pub(super) may_raw_alloc: bool,
    pub(super) elide_scale: bool,
    pub(super) needs_w2_guard: bool,
}

pub(super) struct DeferredUnscaleScalarSet {
    pub(super) vals: BTreeSet<ValueId>,
    pub(super) offset_vals: BTreeSet<ValueId>,
    pub(super) flags: DeferredUnscaleFlags,
}

pub(super) struct DeferredUnscaleScalarInfo {
    pub(super) to_pointee: TypeId,
    pub(super) to_peeled: TypeId,
    pub(super) signed: bool,
    pub(super) bits: u32,
    pub(super) width: u64,
    pub(super) has_offset: bool,
    pub(super) flags: DeferredUnscaleFlags,
}

impl<'a> JsCx<'a> {
    /// True iff `self.func` contains at least one `*const/mut u8|i8 -> *const/mut Int` cast
    /// matching `(from_peeled, to_peeled)` and EVERY such cast stays inside World-1, uses only
    /// non-wrapping `PtrOffset` chains (`BinaryOp::Offset` / `Intrinsic("offset")`), closed PHIs,
    /// same-origin `ptr_offset_from`, and non-escaping local struct field slots, and flows
    /// exclusively through at least one non-inline SSA local into terminal scalar reads/writes.
    ///
    /// When true, `cast_byte_ptr_to_aggregate` emits the zero-shim deferred carrier
    /// `{ $b: byte_ptr, $o: 0 }`: `offset.rs::ptr_add` accumulates element deltas in `$o` while
    /// preserving `byte_ptr` in `$b`, `read_write` fuses the terminal read/write into inline
    /// bitwise LE byte loads/stores (with lazy `__rt.unscale_scalar` fallback), and `jsast::sroa`
    /// scalarizes `{ $b, $o }` with zero object allocation.
    pub(in super::super) fn all_deferred_unscale_scalar_casts(
        &mut self,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> bool {
        self.compute_deferred_unscale_scalar_set(from_peeled, to_peeled)
            .is_some()
    }

    fn collect_deferred_unscale_candidates(
        &self,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> Option<Vec<(ValueId, ValueId)>> {
        let table = self.table;
        let mut out = Vec::new();
        for block in &self.func.blocks {
            for op in block.all_ops() {
                let OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                    v,
                    from,
                    to,
                } = &op.kind
                else {
                    continue;
                };
                let Some(fp) = value::pointee_of(table, table.peeled(*from)) else {
                    continue;
                };
                let Some(tp) = value::pointee_of(table, table.peeled(*to)) else {
                    continue;
                };
                if table.peeled(fp) != from_peeled || table.peeled(tp) != to_peeled {
                    continue;
                }
                if table.crosses_transparent_union(fp) {
                    return None;
                }
                let res = op.result?;
                out.push((res, *v));
            }
        }
        (!out.is_empty()).then_some(out)
    }

    fn compute_deferred_unscale_scalar_set(
        &mut self,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> Option<DeferredUnscaleScalarSet> {
        if !self.opts.is_optimized()
            || scalar_int_le_spec(self.table, to_peeled).is_none()
            || !matches!(
                value::kind(self.table, from_peeled),
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                })
            )
            || self.all_unscale_scalar_casts_are_intrinsic_access(from_peeled, to_peeled)
        {
            return None;
        }

        let candidates = self.collect_deferred_unscale_candidates(from_peeled, to_peeled)?;

        // Pre-check `is_direct_ref_copy_cast` while `self.state.ptr_use_index` is not borrowed.
        for &(cand, _) in &candidates {
            if self.is_direct_ref_copy_cast(cand) {
                return None;
            }
        }

        let env = &self.env;
        let mut flags = DeferredUnscaleFlags {
            may_raw_alloc: false,
            elide_scale: true,
            needs_w2_guard: false,
        };
        for &(_, src) in &candidates {
            let summary = env.ptr_summary_of_val(Some(src));
            flags.may_raw_alloc |= summary.may_be_raw_alloc;
            flags.elide_scale &= summary.byte_view.elide_scale_scalar();
            flags.needs_w2_guard |= summary.world.needs_w2_guard();
        }
        let _ = self.state.ptr_use_index(env.func, env.table, env.interns);
        let direct_ref_copy_set = self.state.direct_ref_copy_casts.as_ref();
        let idx = self
            .state
            .ptr_use_index
            .as_ref()
            .expect("invariant: ptr_use_index populated above");

        DeferredUnscaleClosure::new(env, idx, direct_ref_copy_set, to_peeled, candidates, flags)
            .run()
    }

    pub(in super::super) fn is_deferred_unscale_scalar(&mut self, start: ValueId) -> bool {
        self.deferred_unscale_scalar_info(start).is_some()
    }

    pub(super) fn deferred_unscale_scalar_info(
        &mut self,
        start: ValueId,
    ) -> Option<DeferredUnscaleScalarInfo> {
        if !self.opts.is_optimized() {
            return None;
        }
        let table = self.table;
        let start_ty = self.ty_of(start).ok()?;
        let tp = value::pointee_of(table, table.peeled(start_ty))?;
        let tp_peeled = table.peeled(tp);
        let (signed, bits) = scalar_int_le_spec(table, tp_peeled)?;

        let mut byte_sources: Vec<TypeId> = Vec::new();
        for block in &self.func.blocks {
            for op in block.all_ops() {
                let OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                    from,
                    to,
                    ..
                } = &op.kind
                else {
                    continue;
                };
                let Some(fp) = value::pointee_of(table, table.peeled(*from)) else {
                    continue;
                };
                let Some(ct) = value::pointee_of(table, table.peeled(*to)) else {
                    continue;
                };
                let fp_peeled = table.peeled(fp);
                if table.peeled(ct) == tp_peeled
                    && matches!(
                        value::kind(table, fp_peeled),
                        Some(TypeKind::Integer {
                            width: IntWidth::W8,
                            ..
                        })
                    )
                    && !byte_sources.contains(&fp_peeled)
                {
                    byte_sources.push(fp_peeled);
                }
            }
        }
        for fp_peeled in byte_sources {
            if let Some(set) = self.compute_deferred_unscale_scalar_set(fp_peeled, tp_peeled) {
                if set.vals.contains(&start) {
                    return Some(DeferredUnscaleScalarInfo {
                        to_pointee: tp,
                        to_peeled: tp_peeled,
                        signed,
                        bits,
                        width: u64::from(bits / 8),
                        has_offset: set.offset_vals.contains(&start),
                        flags: set.flags,
                    });
                }
            }
        }
        None
    }
}

/// Worklist state for [`DeferredUnscaleClosure`]:
/// - `Ptr`: SSA value holding a deferred `{ $b: byte_ptr, $o: elem_delta }` pointer.
/// - `Agg`: non-escaping local struct value holding a deferred pointer at nested `path`.
/// - `AggRef`: reference (`&` / `&mut`) to a non-escaping local struct with field `suffix`.
/// - `FieldRef`: reference (`&` / `&mut`) directly to the tracked pointer field slot.
#[derive(Clone, Eq, Ord, PartialEq, PartialOrd)]
enum DeferredUnscaleWorkItem {
    Ptr {
        val: ValueId,
        seen_non_inline: bool,
        has_offset: bool,
        src_val: ValueId,
    },
    Agg {
        val: ValueId,
        path: Vec<u32>,
        src_val: ValueId,
    },
    AggRef {
        val: ValueId,
        suffix: Vec<u32>,
        src_val: ValueId,
    },
    FieldRef {
        val: ValueId,
        src_val: ValueId,
    },
}

struct DeferredUnscaleClosure<'env, 'a> {
    env: &'env LowerEnv<'a>,
    idx: &'env PtrUseIndex,
    direct_ref_copy_set: Option<&'env BTreeSet<ValueId>>,
    to_peeled: TypeId,
    flags: DeferredUnscaleFlags,
    seen: BTreeSet<DeferredUnscaleWorkItem>,
    queue: Vec<DeferredUnscaleWorkItem>,
    deferred_vals: BTreeSet<ValueId>,
    offset_vals: BTreeSet<ValueId>,
    origin_srcs: BTreeMap<ValueId, BTreeSet<ValueId>>,
    container_origin_srcs: BTreeMap<(ValueId, Vec<u32>), BTreeSet<ValueId>>,
    phi_params: BTreeSet<ValueId>,
    required_deferred_values: Vec<ValueId>,
    required_field_ref_ptrs: Vec<ValueId>,
    required_agg_values: Vec<(ValueId, Vec<u32>)>,
    required_agg_ref_ptrs: Vec<(ValueId, Vec<u32>)>,
    container_write_edges: Vec<(ValueId, Vec<u32>, ValueId, Vec<u32>)>,
    offset_from_sites: Vec<(ValueId, ValueId)>,
    saw_terminal_access: bool,
}

impl<'env, 'a> DeferredUnscaleClosure<'env, 'a> {
    fn new(
        env: &'env LowerEnv<'a>,
        idx: &'env PtrUseIndex,
        direct_ref_copy_set: Option<&'env BTreeSet<ValueId>>,
        to_peeled: TypeId,
        candidates: Vec<(ValueId, ValueId)>,
        flags: DeferredUnscaleFlags,
    ) -> Self {
        let queue = candidates
            .into_iter()
            .map(|(res, src)| DeferredUnscaleWorkItem::Ptr {
                val: res,
                seen_non_inline: false,
                has_offset: false,
                src_val: src,
            })
            .collect();
        Self {
            env,
            idx,
            direct_ref_copy_set,
            to_peeled,
            flags,
            seen: BTreeSet::new(),
            queue,
            deferred_vals: BTreeSet::new(),
            offset_vals: BTreeSet::new(),
            origin_srcs: BTreeMap::new(),
            container_origin_srcs: BTreeMap::new(),
            phi_params: BTreeSet::new(),
            required_deferred_values: Vec::new(),
            required_field_ref_ptrs: Vec::new(),
            required_agg_values: Vec::new(),
            required_agg_ref_ptrs: Vec::new(),
            container_write_edges: Vec::new(),
            offset_from_sites: Vec::new(),
            saw_terminal_access: false,
        }
    }

    fn run(mut self) -> Option<DeferredUnscaleScalarSet> {
        while let Some(item) = self.queue.pop() {
            if !self.seen.insert(item.clone()) {
                continue;
            }
            match item {
                DeferredUnscaleWorkItem::Ptr {
                    val,
                    seen_non_inline,
                    has_offset,
                    src_val,
                } => self.visit_ptr(val, seen_non_inline, has_offset, src_val)?,
                DeferredUnscaleWorkItem::Agg { val, path, src_val } => {
                    self.visit_agg(val, &path, src_val)?;
                }
                DeferredUnscaleWorkItem::AggRef {
                    val,
                    suffix,
                    src_val,
                } => self.visit_agg_ref(val, &suffix, src_val)?,
                DeferredUnscaleWorkItem::FieldRef { val, src_val } => {
                    self.visit_field_ref(val, src_val)?;
                }
            }
        }
        self.finalize()
    }

    fn visit_ptr(
        &mut self,
        cur: ValueId,
        seen_non_inline: bool,
        has_offset: bool,
        src_val: ValueId,
    ) -> Option<()> {
        let env = self.env;
        let table = env.table;
        let has_non_inline = seen_non_inline || !env.is_inline(cur);
        self.deferred_vals.insert(cur);
        if has_offset {
            self.offset_vals.insert(cur);
        }
        self.origin_srcs.entry(cur).or_default().insert(src_val);
        let cur_world = env.ptr_world_of_val(Some(cur));
        if env.byte_view(cur).is_some()
            || cur_world.is_world2_linear()
            || env.is_split_i64_ptr(cur)
            || self
                .direct_ref_copy_set
                .is_some_and(|set| set.contains(&cur))
        {
            return None;
        }
        self.flags.needs_w2_guard |= cur_world.needs_w2_guard();
        if !env.is_inline(cur) {
            let cur_name = env.plan.names.get(&cur)?;
            if env.plan.names.values().filter(|n| *n == cur_name).count() != 1 {
                return None;
            }
        }
        let cur_ty = env.ty_of(cur).ok()?;
        let cur_peeled = table.peeled(cur_ty);
        for site in self.idx.uses_of(env.func, cur) {
            match site {
                PtrUseSite::EdgeArg(phi_param) => {
                    let phi_ty = env.ty_of(phi_param).ok()?;
                    let phi_pt = value::pointee_of(table, table.peeled(phi_ty))?;
                    if table.peeled(phi_pt) != self.to_peeled || env.is_inline(phi_param) {
                        return None;
                    }
                    self.phi_params.insert(phi_param);
                    self.queue.push(DeferredUnscaleWorkItem::Ptr {
                        val: phi_param,
                        seen_non_inline: true,
                        has_offset: true,
                        src_val,
                    });
                }
                PtrUseSite::Escape => return None,
                PtrUseSite::Op(op) => {
                    self.visit_ptr_op(cur, cur_peeled, has_non_inline, has_offset, src_val, op)?;
                }
            }
        }
        Some(())
    }

    fn visit_ptr_op(
        &mut self,
        cur: ValueId,
        cur_peeled: TypeId,
        has_non_inline: bool,
        has_offset: bool,
        src_val: ValueId,
        op: &Op,
    ) -> Option<()> {
        let env = self.env;
        let table = env.table;
        match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                let r = op.result?;
                self.queue.push(DeferredUnscaleWorkItem::Ptr {
                    val: r,
                    seen_non_inline: has_non_inline,
                    has_offset,
                    src_val,
                });
            }
            OpKind::Aggregate {
                variant: 0,
                active_field: None,
                fields,
                ..
            } => {
                let r = op.result?;
                let r_ty = env.ty_of(r).ok()?;
                if fields.len() == 1 && table.peeled(r_ty) == cur_peeled {
                    self.queue.push(DeferredUnscaleWorkItem::Ptr {
                        val: r,
                        seen_non_inline: has_non_inline,
                        has_offset,
                        src_val,
                    });
                } else {
                    let mut matched = false;
                    for (f_idx, &fv) in fields.iter().enumerate() {
                        if fv == cur {
                            matched = true;
                            self.queue.push(DeferredUnscaleWorkItem::Agg {
                                val: r,
                                path: vec![f_idx as u32],
                                src_val,
                            });
                        }
                    }
                    if !matched {
                        return None;
                    }
                }
            }
            OpKind::Field { base, field: 0, .. } if *base == cur => {
                let r = op.result?;
                let r_ty = env.ty_of(r).ok()?;
                if table.peeled(r_ty) != cur_peeled {
                    return None;
                }
                self.queue.push(DeferredUnscaleWorkItem::Ptr {
                    val: r,
                    seen_non_inline: has_non_inline,
                    has_offset,
                    src_val,
                });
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
            } if *rv == cur && path.as_slice() == [Proj::Deref] => {
                self.push_ptr_if_same_pointee(op.result?, has_non_inline, has_offset, src_val)?;
            }
            OpKind::Cast {
                kind: CastKind::Subtype,
                v,
                ..
            } if *v == cur => {
                let r = op.result?;
                self.queue.push(DeferredUnscaleWorkItem::Ptr {
                    val: r,
                    seen_non_inline: has_non_inline,
                    has_offset,
                    src_val,
                });
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                v,
                from,
                to,
            } if *v == cur => {
                let r = op.result?;
                let fp = value::pointee_of(table, table.peeled(*from))?;
                let tp = value::pointee_of(table, table.peeled(*to))?;
                if table.peeled(fp) != self.to_peeled || table.peeled(tp) != self.to_peeled {
                    return None;
                }
                self.queue.push(DeferredUnscaleWorkItem::Ptr {
                    val: r,
                    seen_non_inline: has_non_inline,
                    has_offset,
                    src_val,
                });
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } if *l == cur && *r != cur => {
                self.push_ptr_if_same_pointee(op.result?, has_non_inline, true, src_val)?;
            }
            OpKind::Intrinsic { .. } => {
                self.visit_ptr_intrinsic(cur, has_non_inline, src_val, op)?;
            }
            OpKind::Deref(p) if *p == cur => {
                if !has_non_inline {
                    return None;
                }
                self.saw_terminal_access = true;
            }
            OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => {
                if !has_non_inline {
                    return None;
                }
                self.saw_terminal_access = true;
            }
            OpKind::StoreThrough { ptr, v } if *v == cur && *ptr != cur => {
                // Storing a deferred pointer into a tracked local struct field slot is validated
                // after closure; any other store fails closed.
                self.required_field_ref_ptrs.push(*ptr);
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => {}
            _ => return None,
        }
        Some(())
    }

    fn visit_ptr_intrinsic(
        &mut self,
        cur: ValueId,
        has_non_inline: bool,
        src_val: ValueId,
        op: &Op,
    ) -> Option<()> {
        let env = self.env;
        let table = env.table;
        let interns = env.interns;
        match &op.kind {
            OpKind::Intrinsic { name, args, .. }
                if interns.str(*name) == Some("offset")
                    && args.first() == Some(&cur)
                    && args.get(1) != Some(&cur) =>
            {
                self.push_ptr_if_same_pointee(op.result?, has_non_inline, true, src_val)?;
            }
            OpKind::Intrinsic { name, args, .. }
                if matches!(
                    interns.str(*name),
                    Some("ptr_offset_from" | "ptr_offset_from_unsigned")
                ) && args.len() == 2
                    && (args[0] == cur || args[1] == cur) =>
            {
                self.offset_from_sites.push((args[0], args[1]));
            }
            OpKind::Intrinsic {
                name, types, args, ..
            } if matches!(
                interns.str(*name),
                Some(
                    "read_via_copy"
                        | "volatile_load"
                        | "unaligned_volatile_load"
                        | "write_via_move"
                        | "volatile_store"
                        | "unaligned_volatile_store"
                        | "nontemporal_store"
                )
            ) && types
                .first()
                .is_some_and(|t| table.peeled(*t) == self.to_peeled)
                && args.first() == Some(&cur)
                && args.get(1) != Some(&cur) =>
            {
                if !has_non_inline {
                    return None;
                }
                self.saw_terminal_access = true;
            }
            _ => return None,
        }
        Some(())
    }

    fn push_ptr_if_same_pointee(
        &mut self,
        res: ValueId,
        seen_non_inline: bool,
        has_offset: bool,
        src_val: ValueId,
    ) -> Option<()> {
        let table = self.env.table;
        let res_ty = self.env.ty_of(res).ok()?;
        let res_pt = value::pointee_of(table, table.peeled(res_ty))?;
        if table.peeled(res_pt) != self.to_peeled {
            return None;
        }
        self.queue.push(DeferredUnscaleWorkItem::Ptr {
            val: res,
            seen_non_inline,
            has_offset,
            src_val,
        });
        Some(())
    }

    fn visit_agg(&mut self, agg: ValueId, path: &[u32], src_val: ValueId) -> Option<()> {
        self.container_origin_srcs
            .entry((agg, path.to_vec()))
            .or_default()
            .insert(src_val);
        for site in self.idx.uses_of(self.env.func, agg) {
            let PtrUseSite::Op(op) = site else {
                return None;
            };
            match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) => {
                    let r = op.result?;
                    self.queue.push(DeferredUnscaleWorkItem::Agg {
                        val: r,
                        path: path.to_vec(),
                        src_val,
                    });
                }
                OpKind::Aggregate {
                    variant: 0,
                    active_field: None,
                    fields,
                    ..
                } => {
                    let r = op.result?;
                    let mut matched = false;
                    for (f_idx, &fv) in fields.iter().enumerate() {
                        if fv == agg {
                            matched = true;
                            let mut next_path = Vec::with_capacity(path.len() + 1);
                            next_path.push(f_idx as u32);
                            next_path.extend_from_slice(path);
                            self.queue.push(DeferredUnscaleWorkItem::Agg {
                                val: r,
                                path: next_path,
                                src_val,
                            });
                        }
                    }
                    if !matched {
                        return None;
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == agg => {
                    if *field != path[0] {
                        continue;
                    }
                    let r = op.result?;
                    if path.len() == 1 {
                        self.queue.push(DeferredUnscaleWorkItem::Ptr {
                            val: r,
                            seen_non_inline: false,
                            has_offset: true,
                            src_val,
                        });
                    } else {
                        self.queue.push(DeferredUnscaleWorkItem::Agg {
                            val: r,
                            path: path[1..].to_vec(),
                            src_val,
                        });
                    }
                }
                OpKind::SetField {
                    base,
                    variant: None,
                    field,
                    v,
                } if *base == agg && *v != agg => {
                    if *field != path[0] {
                        continue;
                    }
                    if path.len() == 1 {
                        self.required_deferred_values.push(*v);
                        self.container_write_edges
                            .push((agg, path.to_vec(), *v, Vec::new()));
                    } else {
                        let sub_path = path[1..].to_vec();
                        self.required_agg_values.push((*v, sub_path.clone()));
                        self.container_write_edges
                            .push((agg, path.to_vec(), *v, sub_path));
                    }
                }
                OpKind::StoreThrough { ptr, v } if *v == agg && *ptr != agg => {
                    self.required_agg_ref_ptrs.push((*ptr, path.to_vec()));
                }
                OpKind::BorrowView {
                    root: Root::Value(rv),
                    path: bv_path,
                    ..
                } if *rv == agg => {
                    self.push_field_borrow_target(op, bv_path, path, src_val)?;
                }
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                _ => return None,
            }
        }
        Some(())
    }

    fn visit_agg_ref(&mut self, aref: ValueId, suffix: &[u32], src_val: ValueId) -> Option<()> {
        self.container_origin_srcs
            .entry((aref, suffix.to_vec()))
            .or_default()
            .insert(src_val);
        for site in self.idx.uses_of(self.env.func, aref) {
            let PtrUseSite::Op(op) = site else {
                return None;
            };
            match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) => {
                    let r = op.result?;
                    self.queue.push(DeferredUnscaleWorkItem::AggRef {
                        val: r,
                        suffix: suffix.to_vec(),
                        src_val,
                    });
                }
                OpKind::Deref(p) if *p == aref => {
                    let r = op.result?;
                    self.queue.push(DeferredUnscaleWorkItem::Agg {
                        val: r,
                        path: suffix.to_vec(),
                        src_val,
                    });
                }
                OpKind::StoreThrough { ptr, v } if *ptr == aref && *v != aref => {
                    self.required_agg_values.push((*v, suffix.to_vec()));
                    self.container_write_edges
                        .push((aref, suffix.to_vec(), *v, suffix.to_vec()));
                }
                OpKind::BorrowView {
                    root: Root::Value(rv),
                    path: bv_path,
                    ..
                } if *rv == aref => {
                    let Some((Proj::Deref, rest)) = bv_path.split_first() else {
                        return None;
                    };
                    self.push_field_borrow_target(op, rest, suffix, src_val)?;
                }
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                _ => return None,
            }
        }
        Some(())
    }

    fn visit_field_ref(&mut self, fref: ValueId, src_val: ValueId) -> Option<()> {
        self.container_origin_srcs
            .entry((fref, Vec::new()))
            .or_default()
            .insert(src_val);
        for site in self.idx.uses_of(self.env.func, fref) {
            let PtrUseSite::Op(op) = site else {
                return None;
            };
            match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) => {
                    let r = op.result?;
                    self.queue
                        .push(DeferredUnscaleWorkItem::FieldRef { val: r, src_val });
                }
                OpKind::Deref(p) if *p == fref => {
                    let r = op.result?;
                    self.queue.push(DeferredUnscaleWorkItem::Ptr {
                        val: r,
                        seen_non_inline: false,
                        has_offset: true,
                        src_val,
                    });
                }
                OpKind::StoreThrough { ptr, v } if *ptr == fref && *v != fref => {
                    self.required_deferred_values.push(*v);
                    self.container_write_edges
                        .push((fref, Vec::new(), *v, Vec::new()));
                }
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                _ => return None,
            }
        }
        Some(())
    }

    fn push_field_borrow_target(
        &mut self,
        op: &Op,
        field_projs: &[Proj],
        tracked_path: &[u32],
        src_val: ValueId,
    ) -> Option<()> {
        let mut p_fields = Vec::with_capacity(field_projs.len());
        for proj in field_projs {
            let Proj::Field { field, .. } = *proj else {
                return None;
            };
            p_fields.push(field);
        }
        let common = p_fields.len().min(tracked_path.len());
        if p_fields[..common] != tracked_path[..common] {
            return Some(());
        }
        let r = op.result?;
        if p_fields.len() < tracked_path.len() {
            self.queue.push(DeferredUnscaleWorkItem::AggRef {
                val: r,
                suffix: tracked_path[p_fields.len()..].to_vec(),
                src_val,
            });
            Some(())
        } else if p_fields.len() == tracked_path.len() {
            self.queue
                .push(DeferredUnscaleWorkItem::FieldRef { val: r, src_val });
            Some(())
        } else {
            None
        }
    }

    fn finalize(self) -> Option<DeferredUnscaleScalarSet> {
        if !self.saw_terminal_access {
            return None;
        }
        let tracked_field_refs: BTreeSet<ValueId> = self
            .seen
            .iter()
            .filter_map(|item| match *item {
                DeferredUnscaleWorkItem::FieldRef { val, .. } => Some(val),
                _ => None,
            })
            .collect();
        let tracked_aggs: BTreeSet<(ValueId, Vec<u32>)> = self
            .seen
            .iter()
            .filter_map(|item| match item {
                DeferredUnscaleWorkItem::Agg { val, path, .. } => Some((*val, path.clone())),
                _ => None,
            })
            .collect();
        let tracked_agg_refs: BTreeSet<(ValueId, Vec<u32>)> = self
            .seen
            .iter()
            .filter_map(|item| match item {
                DeferredUnscaleWorkItem::AggRef { val, suffix, .. } => Some((*val, suffix.clone())),
                _ => None,
            })
            .collect();
        if self
            .required_deferred_values
            .iter()
            .any(|v| !self.deferred_vals.contains(v))
            || self
                .required_field_ref_ptrs
                .iter()
                .any(|p| !tracked_field_refs.contains(p))
            || self
                .required_agg_values
                .iter()
                .any(|k| !tracked_aggs.contains(k))
            || self
                .required_agg_ref_ptrs
                .iter()
                .any(|k| !tracked_agg_refs.contains(k))
        {
            return None;
        }
        if !self.verify_closure() {
            return None;
        }
        Some(DeferredUnscaleScalarSet {
            vals: self.deferred_vals,
            offset_vals: self.offset_vals,
            flags: self.flags,
        })
    }

    /// Validates closed-PHI and same-origin `ptr_offset_from` invariants for deferred unscale casts.
    fn verify_closure(&self) -> bool {
        let func = self.env.func;
        let table = self.env.table;
        let interns = self.env.interns;
        if !self.phi_params.is_empty() {
            let incoming = collect_block_param_incoming(func, &self.phi_params);
            for &phi in &self.phi_params {
                let Some(args) = incoming.get(&phi) else {
                    return false;
                };
                if args.is_empty() || args.iter().any(|inc| !self.deferred_vals.contains(inc)) {
                    return false;
                }
            }
        }
        if !self.offset_from_sites.is_empty() {
            // When any `ptr_offset_from` consumes deferred pointers, every write back into a local
            // struct container field must preserve the destination slot's byte-pointer origin so
            // reads out of the container cannot silently carry an untracked `$b` origin.
            for (dst_val, dst_path, written_val, written_path) in &self.container_write_edges {
                let Some(dst_srcs) = self
                    .container_origin_srcs
                    .get(&(*dst_val, dst_path.clone()))
                else {
                    return false;
                };
                let written_srcs = if written_path.is_empty() {
                    self.origin_srcs.get(written_val)
                } else {
                    self.container_origin_srcs
                        .get(&(*written_val, written_path.clone()))
                };
                let Some(written_srcs) = written_srcs else {
                    return false;
                };
                if dst_srcs.is_empty() || written_srcs.is_empty() {
                    return false;
                }
                for &sw in written_srcs {
                    for &sd in dst_srcs {
                        if !same_js_byte_ptr_origin(func, table, interns, sw, sd) {
                            return false;
                        }
                    }
                }
            }
        }
        for &(lhs, rhs) in &self.offset_from_sites {
            if !self.deferred_vals.contains(&lhs) || !self.deferred_vals.contains(&rhs) {
                return false;
            }
            let (Some(lhs_srcs), Some(rhs_srcs)) =
                (self.origin_srcs.get(&lhs), self.origin_srcs.get(&rhs))
            else {
                return false;
            };
            if lhs_srcs.is_empty() || rhs_srcs.is_empty() {
                return false;
            }
            for &sa in lhs_srcs {
                for &sb in rhs_srcs {
                    if !same_js_byte_ptr_origin(func, table, interns, sa, sb) {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Collects every incoming edge argument supplying each block parameter in `wanted`.
fn collect_block_param_incoming(
    func: &Func,
    wanted: &BTreeSet<ValueId>,
) -> BTreeMap<ValueId, Vec<ValueId>> {
    let mut out: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
    let mut record = |target: &mires_jir_ssa::repr::BlockTarget| {
        let params = &func.blocks[target.block].params;
        for (&param, &arg) in params.iter().zip(target.args.iter()) {
            if wanted.contains(&param) {
                out.entry(param).or_default().push(arg);
            }
        }
    };
    for block in &func.blocks {
        match &block.term {
            RTerm::Goto(target) => record(target),
            RTerm::Switch { cases, default, .. } => {
                for case in cases {
                    record(&case.target);
                }
                record(default);
            }
            RTerm::Invoke { normal, unwind, .. } => {
                record(normal);
                record(unwind);
            }
            RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
        }
    }
    out
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BytePtrPathStep {
    Deref,
    Field { variant: Option<u32>, field: u32 },
}

fn find_def_op(func: &Func, v: ValueId) -> Option<&Op> {
    for block in &func.blocks {
        for op in block.all_ops() {
            if op.result == Some(v) {
                return Some(op);
            }
        }
    }
    None
}

fn peel_identity_byte_ptr(func: &Func, table: &TypeTable, mut v: ValueId) -> ValueId {
    let mut seen = BTreeSet::new();
    while seen.insert(v) {
        let Some(op) = find_def_op(func, v) else {
            break;
        };
        let cur_ty = func.values[v].ty;
        match &op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => v = *inner,
            OpKind::Aggregate { fields, .. } if fields.len() == 1 => {
                if table.peeled(cur_ty) == table.peeled(func.values[fields[0]].ty) {
                    v = fields[0];
                } else {
                    break;
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let base_ty = func.values[*base].ty;
                let transparent = table
                    .field(base_ty, variant.map(VariantIdx), FieldIdx(*field))
                    .is_some_and(|fd| fd.key == FieldKey::Transparent);
                if transparent {
                    v = *base;
                } else {
                    break;
                }
            }
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: inner,
                ..
            } => v = *inner,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                v: inner,
                from,
                to,
            } => {
                let fp = table.peeled(*from);
                let tp = table.peeled(*to);
                let same_raw = value::is_raw(table, fp)
                    && value::is_raw(table, tp)
                    && value::pointee_of(table, fp)
                        .zip(value::pointee_of(table, tp))
                        .is_some_and(|(a, b)| table.peeled(a) == table.peeled(b));
                if fp == tp || same_raw {
                    v = *inner;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    v
}

/// Resolves `val` to a canonical `(entry_shared_ref_param, steps)` path whose leaf value is
/// provably immutable throughout `func` (shared `&T` parameter, no `UnsafeCell` or union along
/// the path, and no mutating op directly rooted at the parameter).
fn canonical_immutable_shared_field_path(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    val: ValueId,
) -> Option<(ValueId, Vec<BytePtrPathStep>)> {
    let mut rev_steps = Vec::new();
    let mut cur = peel_identity_byte_ptr(func, table, val);
    let mut seen = BTreeSet::new();
    while seen.insert(cur) {
        let Some(op) = find_def_op(func, cur) else {
            break;
        };
        match &op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => {
                cur = peel_identity_byte_ptr(func, table, *inner);
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let base_ty = func.values[*base].ty;
                let transparent = table
                    .field(base_ty, variant.map(VariantIdx), FieldIdx(*field))
                    .is_some_and(|fd| fd.key == FieldKey::Transparent);
                if !transparent {
                    rev_steps.push(BytePtrPathStep::Field {
                        variant: *variant,
                        field: *field,
                    });
                }
                cur = peel_identity_byte_ptr(func, table, *base);
            }
            OpKind::Deref(ptr) => {
                let ptr_root = peel_identity_byte_ptr(func, table, *ptr);
                if let Some(view_op) = find_def_op(func, ptr_root) {
                    if let OpKind::BorrowView {
                        root: Root::Value(rv),
                        path,
                        mutable: false,
                    }
                    | OpKind::RawView {
                        root: Root::Value(rv),
                        path,
                        mutable: false,
                    } = &view_op.kind
                    {
                        let mut view_steps = Vec::new();
                        let mut walk_ty = func.values[*rv].ty;
                        let mut active_variant: Option<u32> = None;
                        for proj in path {
                            match *proj {
                                Proj::Deref => {
                                    walk_ty = value::pointee_of(table, table.peeled(walk_ty))?;
                                    active_variant = None;
                                    view_steps.push(BytePtrPathStep::Deref);
                                }
                                Proj::Downcast { variant: v_idx } => {
                                    active_variant = Some(v_idx);
                                }
                                Proj::Field { field: f_idx, .. } => {
                                    let fd = table.field(
                                        walk_ty,
                                        active_variant.map(VariantIdx),
                                        FieldIdx(f_idx),
                                    )?;
                                    if fd.key != FieldKey::Transparent {
                                        view_steps.push(BytePtrPathStep::Field {
                                            variant: active_variant,
                                            field: f_idx,
                                        });
                                    }
                                    walk_ty = fd.ty;
                                    active_variant = None;
                                }
                                Proj::Index(_)
                                | Proj::ConstantIndex { .. }
                                | Proj::Subslice { .. } => {
                                    return None;
                                }
                            }
                        }
                        for step in view_steps.into_iter().rev() {
                            rev_steps.push(step);
                        }
                        cur = peel_identity_byte_ptr(func, table, *rv);
                        continue;
                    }
                }
                rev_steps.push(BytePtrPathStep::Deref);
                cur = ptr_root;
            }
            _ => return None,
        }
    }
    if rev_steps.is_empty() || !func.blocks[RBlockId(0)].params.contains(&cur) {
        return None;
    }
    rev_steps.reverse();
    let steps = rev_steps;
    if !matches!(steps.first(), Some(BytePtrPathStep::Deref)) {
        return None;
    }
    // Verify forward along `steps`: every deref is through a shared immutable `&T` reference and
    // no type along the path is an `UnsafeCell` or union.
    let mut ty = func.values[cur].ty;
    let ty_is_clean = |t: TypeId| -> bool {
        if table.crosses_transparent_union(t) {
            return false;
        }
        for cand in [t, table.peeled(t)] {
            if let Some(desc) = table.get(cand) {
                if crate::analysis::heap::is_unsafe_cell_descriptor(desc, interns)
                    || matches!(
                        desc.kind,
                        TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        }
                    )
                {
                    return false;
                }
            }
        }
        true
    };
    if !ty_is_clean(ty) {
        return None;
    }
    for step in &steps {
        match *step {
            BytePtrPathStep::Deref => {
                let Some(TypeKind::Reference {
                    mutable: false,
                    pointee,
                }) = value::kind(table, table.peeled(ty))
                else {
                    return None;
                };
                ty = *pointee;
            }
            BytePtrPathStep::Field { variant, field } => {
                // Skip through transparent newtype wrappers when locating the recorded field.
                let mut field_ty = None;
                let mut probe = ty;
                for _ in 0..8 {
                    if !ty_is_clean(probe) {
                        return None;
                    }
                    if let Some(fd) = table.field(probe, variant.map(VariantIdx), FieldIdx(field)) {
                        if fd.key != FieldKey::Transparent {
                            field_ty = Some(fd.ty);
                            break;
                        }
                    }
                    let peeled = table.peeled(probe);
                    if peeled == probe {
                        break;
                    }
                    probe = peeled;
                }
                ty = field_ty?;
            }
        }
        if !ty_is_clean(ty) {
            return None;
        }
    }
    // Belt-and-suspenders: ensure no direct mutating op in `func` targets `cur` or a deref of it.
    let mut root_aliases = BTreeSet::from([cur]);
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Copy(u) | OpKind::Move(u) | OpKind::Deref(u)
                    if root_aliases.contains(u) =>
                {
                    if let Some(r) = op.result {
                        root_aliases.insert(r);
                    }
                }
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. }
                    if root_aliases.contains(base) =>
                {
                    return None;
                }
                OpKind::StoreThrough { ptr, .. } if root_aliases.contains(ptr) => return None,
                OpKind::BorrowView {
                    root: Root::Value(rv),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(rv),
                    mutable: true,
                    ..
                } if root_aliases.contains(rv) => return None,
                _ => {}
            }
        }
    }
    Some((cur, steps))
}

/// True iff byte-pointer SSA values `a` and `b` are provably identical JS values (`===`) at
/// runtime (same SSA origin after identity peels, or identical non-`UnsafeCell` field loads from
/// the same shared `&T` entry parameter).
fn same_js_byte_ptr_origin(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    a: ValueId,
    b: ValueId,
) -> bool {
    if peel_identity_byte_ptr(func, table, a) == peel_identity_byte_ptr(func, table, b) {
        return true;
    }
    match (
        canonical_immutable_shared_field_path(func, table, interns, a),
        canonical_immutable_shared_field_path(func, table, interns, b),
    ) {
        (Some(pa), Some(pb)) => pa == pb,
        _ => false,
    }
}
