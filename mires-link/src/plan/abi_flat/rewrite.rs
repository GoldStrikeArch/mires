//! JIR-R callee and caller rewriting for the flat direct-call ABI.

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::interns::Interns;
use crate::jir::origin::OriginId;
use crate::jir::repr::{
    BlockTarget, Carrier, CellDef, CellId, Func, Op, OpKind, Proj, RBlock, RBlockId, RCallee,
    RTerm, Root, SpillSlot, SwitchCase, ThrowingOpMut, ValueDef, ValueId,
};
use crate::jir::semantic::{CastKind, ConstTree, TypeId};
use crate::jir::types::TypeTable;
use crate::opt::dynamic_witness::{
    self, ActualSource, ClonedHelper, EmitReadSpec, ShadowCheckSite, WitnessPass,
};

use super::plan::AbiPlan;
use super::shapes::{
    default_const_tree, find_direct_rc_ty, is_direct_rc_ty, is_flattenable_scalar,
    is_thin_indirect_ref_ty, mut_enum_shape, store_view_ty, ClosureNode, FlatParamKind,
    FlatResultKind, FlatReturnModeRef, FlatSig, MutEnumShape, OptDirectRefShape, ParamAccess,
    ScalarRefAccess,
};

struct MutEnumEntry {
    orig_param: ValueId,
    shape: MutEnumShape,
    tag_param: ValueId,
    payload_params: Vec<ValueId>,
}

struct CalleeParamState {
    aggregates: BTreeMap<usize, ValueId>,
    scalar_cells: BTreeMap<usize, CellId>,
    mut_enum_entries: Vec<MutEnumEntry>,
    opt_direct_refs: Vec<(ValueId, OptDirectRefShape)>,
    orig_params_by_pos: BTreeMap<usize, ValueId>,
    scalar_read_only: Vec<(ValueId, CellId, TypeId, OriginId)>,
    unwritten_agg_fields: Vec<(ValueId, u32, ValueId, TypeId, OriginId)>,
    readonly_mut_enums: Vec<(ValueId, ValueId, TypeId, TypeId, OriginId)>,
}

impl CalleeParamState {
    fn has_return_shadow_checks(&self) -> bool {
        !self.scalar_read_only.is_empty()
            || !self.unwritten_agg_fields.is_empty()
            || !self.readonly_mut_enums.is_empty()
    }
}

/// Rewrites one callee to take its flat parameters' fields, in place.
#[cfg(test)]
pub fn rewrite_callee(func: &mut Func, sig: &FlatSig) {
    rewrite_callee_with_dynamic_witness(func, sig, None, None, false);
}

#[cfg(test)]
pub(super) fn rewrite_callee_with(func: &mut Func, sig: &FlatSig, types: Option<&TypeTable>) {
    rewrite_callee_with_dynamic_witness(func, sig, types, None, false);
}

pub(crate) fn rewrite_callee_with_dynamic_witness(
    func: &mut Func,
    sig: &FlatSig,
    types: Option<&TypeTable>,
    interns: Option<&Interns>,
    emit_dynamic_witness: bool,
) {
    let (entry_ops, params, state) = rewrite_callee_params(func, sig, types);
    *func.params_mut() = params;
    let orig_ops = std::mem::take(&mut func.blocks[RBlockId(0)].plain_ops);
    if state.mut_enum_entries.is_empty() {
        func.blocks[RBlockId(0)].plain_ops = entry_ops.into_iter().chain(orig_ops).collect();
    } else {
        emit_mut_enum_entry_rebuilds(
            func,
            types,
            interns,
            emit_dynamic_witness,
            entry_ops,
            orig_ops,
            &state.mut_enum_entries,
        );
    }

    if !state.opt_direct_refs.is_empty() {
        rewrite_opt_direct_ref_callee_uses(func, &state.opt_direct_refs);
    }

    let outs = sig.out_fields();
    if sig.result.is_some()
        || !outs.is_empty()
        || (emit_dynamic_witness && types.is_some() && state.has_return_shadow_checks())
    {
        rewrite_callee_returns(
            func,
            sig,
            types,
            interns,
            emit_dynamic_witness,
            &outs,
            &state,
        );
    }

    func.sig.abi.parameters = func.params().len() as u16;
    func.sig.arguments = func
        .params()
        .iter()
        .map(|param| func.values[*param].ty)
        .collect();
}

fn rewrite_callee_params(
    func: &mut Func,
    sig: &FlatSig,
    types: Option<&TypeTable>,
) -> (Vec<Op>, Vec<ValueId>, CalleeParamState) {
    let mut entry_ops = Vec::new();
    let mut params = Vec::new();
    let mut state = CalleeParamState {
        aggregates: BTreeMap::new(),
        scalar_cells: BTreeMap::new(),
        mut_enum_entries: Vec::new(),
        opt_direct_refs: Vec::new(),
        orig_params_by_pos: BTreeMap::new(),
        scalar_read_only: Vec::new(),
        unwritten_agg_fields: Vec::new(),
        readonly_mut_enums: Vec::new(),
    };

    for (position, param) in func.params().to_vec().iter().enumerate() {
        state.orig_params_by_pos.insert(position, *param);
        let Some(flat) = sig.params.get(position).and_then(Option::as_ref) else {
            params.push(*param);
            continue;
        };
        let origin = func.values[*param].origin;
        match &flat.kind {
            FlatParamKind::Slice { .. }
            | FlatParamKind::ByteStr { .. }
            | FlatParamKind::I64Pair
            | FlatParamKind::Tagged(_)
            | FlatParamKind::Recursive(_) => {
                // Physical-only parameters remain one semantic JIR parameter; Phase C expands them.
                params.push(*param);
            }
            FlatParamKind::DirectRef { mutable } => {
                let v_in = define(func, flat.ty, origin);
                params.push(v_in);
                let cell = func.cells.push(CellDef {
                    ty: flat.ty,
                    boxed: true,
                    preserve_identity: false,
                    origin,
                });
                entry_ops.push(Op {
                    result: None,
                    origin,
                    kind: OpKind::CellAlloc(cell),
                });
                entry_ops.push(Op {
                    result: None,
                    origin,
                    kind: OpKind::CellStore { cell, v: v_in },
                });
                entry_ops.push(Op {
                    result: Some(*param),
                    origin,
                    kind: OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path: Vec::new(),
                        mutable: *mutable,
                    },
                });
                state.scalar_cells.insert(position, cell);
            }
            FlatParamKind::OptDirectRef(shape) => {
                params.push(*param);
                state.opt_direct_refs.push((*param, shape.clone()));
            }
            FlatParamKind::ScalarRef { access } => {
                let v_in = define(func, flat.ty, origin);
                params.push(v_in);
                let cell = func.cells.push(CellDef {
                    ty: flat.ty,
                    boxed: true,
                    preserve_identity: false,
                    origin,
                });
                entry_ops.push(Op {
                    result: None,
                    origin,
                    kind: OpKind::CellAlloc(cell),
                });
                entry_ops.push(Op {
                    result: None,
                    origin,
                    kind: OpKind::CellStore { cell, v: v_in },
                });
                entry_ops.push(Op {
                    result: Some(*param),
                    origin,
                    kind: OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path: Vec::new(),
                        mutable: access.is_mutable(),
                    },
                });
                state.scalar_cells.insert(position, cell);
                if matches!(
                    access,
                    ScalarRefAccess::Shared | ScalarRefAccess::MutReadOnly
                ) {
                    state.scalar_read_only.push((v_in, cell, flat.ty, origin));
                }
            }
            FlatParamKind::MutEnum {
                field_tys, written, ..
            } => {
                let shape = types
                    .and_then(|types| mut_enum_shape(None, types, flat.ty, Some(field_tys)))
                    .expect("mut_enum parameter shape validated before rewrite");
                let tag_param = define(func, shape.discr_ty, origin);
                params.push(tag_param);
                let payload_params: Vec<ValueId> = shape
                    .payload_tys
                    .iter()
                    .map(|ty| {
                        let value = define(func, *ty, origin);
                        params.push(value);
                        value
                    })
                    .collect();
                if !written {
                    state.readonly_mut_enums.push((
                        *param,
                        tag_param,
                        shape.ty,
                        shape.discr_ty,
                        origin,
                    ));
                }
                state.mut_enum_entries.push(MutEnumEntry {
                    orig_param: *param,
                    shape,
                    tag_param,
                    payload_params,
                });
            }
            FlatParamKind::Aggregate {
                field_tys,
                passed,
                access,
            } => {
                let mut passed_vals: Vec<(u32, ValueId, TypeId)> = Vec::new();
                let fields: Vec<ValueId> = field_tys
                    .iter()
                    .enumerate()
                    .map(|(field, ty)| {
                        let value = define(func, *ty, origin);
                        if passed.contains(&(field as u32)) {
                            params.push(value);
                            passed_vals.push((field as u32, value, *ty));
                        } else {
                            entry_ops.push(Op {
                                result: Some(value),
                                origin,
                                kind: OpKind::Const(ConstTree::Unit),
                            });
                        }
                        value
                    })
                    .collect();
                let by_ref = !matches!(access, ParamAccess::ByValue);
                let aggregate = if by_ref {
                    define(func, flat.ty, origin)
                } else {
                    *param
                };
                entry_ops.push(Op {
                    result: Some(aggregate),
                    origin,
                    kind: OpKind::Aggregate {
                        ty: flat.ty,
                        variant: 0,
                        active_field: None,
                        fields,
                    },
                });
                if by_ref {
                    entry_ops.push(Op {
                        result: Some(*param),
                        origin,
                        kind: OpKind::BorrowView {
                            root: Root::Value(aggregate),
                            path: Vec::new(),
                            mutable: matches!(access, ParamAccess::MutRef { .. }),
                        },
                    });
                    for (field, init_val, field_ty) in passed_vals {
                        let is_unwritten = match access {
                            ParamAccess::SharedRef => true,
                            ParamAccess::MutRef { written_mask } => {
                                field >= 16 || (*written_mask & (1u16 << field)) == 0
                            }
                            ParamAccess::ByValue => false,
                        };
                        if is_unwritten {
                            state
                                .unwritten_agg_fields
                                .push((aggregate, field, init_val, field_ty, origin));
                        }
                    }
                }
                state.aggregates.insert(position, aggregate);
            }
            FlatParamKind::ClosureFlat { node, .. } => {
                rebuild_closure_node_param(
                    func,
                    node,
                    Some(*param),
                    origin,
                    &mut params,
                    &mut entry_ops,
                );
            }
        }
    }

    (entry_ops, params, state)
}

fn rebuild_closure_node_param(
    func: &mut Func,
    node: &ClosureNode,
    target_val: Option<ValueId>,
    origin: OriginId,
    params: &mut Vec<ValueId>,
    entry_ops: &mut Vec<Op>,
) -> ValueId {
    match node {
        ClosureNode::Zst { ty } => {
            let v = target_val.unwrap_or_else(|| define(func, *ty, origin));
            entry_ops.push(Op {
                result: Some(v),
                origin,
                kind: OpKind::Const(ConstTree::Unit),
            });
            v
        }
        ClosureNode::Value { ty } => {
            let p = target_val.unwrap_or_else(|| define(func, *ty, origin));
            params.push(p);
            p
        }
        ClosureNode::ScalarRef { ref_ty, pointee_ty } => {
            let v_in = define(func, *pointee_ty, origin);
            params.push(v_in);
            let cell = func.cells.push(CellDef {
                ty: *pointee_ty,
                boxed: true,
                preserve_identity: false,
                origin,
            });
            entry_ops.push(Op {
                result: None,
                origin,
                kind: OpKind::CellAlloc(cell),
            });
            entry_ops.push(Op {
                result: None,
                origin,
                kind: OpKind::CellStore { cell, v: v_in },
            });
            let r = target_val.unwrap_or_else(|| define(func, *ref_ty, origin));
            entry_ops.push(Op {
                result: Some(r),
                origin,
                kind: OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
            });
            r
        }
        ClosureNode::Closure { ty, by_ref, upvars } => {
            let fields: Vec<ValueId> = upvars
                .iter()
                .map(|child| {
                    rebuild_closure_node_param(func, child, None, origin, params, entry_ops)
                })
                .collect();
            let agg = if by_ref.is_some() {
                define(func, *ty, origin)
            } else {
                target_val.unwrap_or_else(|| define(func, *ty, origin))
            };
            entry_ops.push(Op {
                result: Some(agg),
                origin,
                kind: OpKind::Aggregate {
                    ty: *ty,
                    variant: 0,
                    active_field: None,
                    fields,
                },
            });
            if let Some((ref_ty, mutable)) = *by_ref {
                let r = target_val.unwrap_or_else(|| define(func, ref_ty, origin));
                entry_ops.push(Op {
                    result: Some(r),
                    origin,
                    kind: OpKind::BorrowView {
                        root: Root::Value(agg),
                        path: Vec::new(),
                        mutable,
                    },
                });
                r
            } else {
                agg
            }
        }
    }
}

/// Retypes each `OptDirectRef` parameter (`Option<&T>`) and its `Copy`/`Move` aliases in place to
/// `shape.opt_owned_ty` (`Option<T>`), replacing each `Field(some_variant, some_field)` projection
/// with `rc = Field(owned_some_variant, owned_some_field); CellStore(cell, rc); BorrowView(cell)`
/// backed by a `bb0`-allocated `CellDef` that `unbox_scalar_ref_cells` / `DirectRcPlan` elides.
fn rewrite_opt_direct_ref_callee_uses(
    func: &mut Func,
    opt_direct_refs: &[(ValueId, OptDirectRefShape)],
) {
    let mut alias_to_idx: BTreeMap<ValueId, usize> = BTreeMap::new();
    for (idx, &(param, _)) in opt_direct_refs.iter().enumerate() {
        alias_to_idx.insert(param, idx);
    }
    loop {
        let before = alias_to_idx.len();
        for block in &func.blocks {
            for op in &block.plain_ops {
                let Some(res) = op.result else { continue };
                if alias_to_idx.contains_key(&res) {
                    continue;
                }
                if let OpKind::Copy(src) | OpKind::Move(src) = op.kind {
                    if let Some(&idx) = alias_to_idx.get(&src) {
                        alias_to_idx.insert(res, idx);
                    }
                }
            }
        }
        if alias_to_idx.len() == before {
            break;
        }
    }
    for (&val, &idx) in &alias_to_idx {
        func.values[val].ty = opt_direct_refs[idx].1.opt_owned_ty;
    }

    let mut alloc_ops: Vec<Op> = Vec::new();
    let block_ids: Vec<RBlockId> = func.blocks.indices().collect();
    for bi in block_ids {
        let old_ops = std::mem::take(&mut func.blocks[bi].plain_ops);
        let mut new_ops = Vec::with_capacity(old_ops.len());
        for mut op in old_ops {
            let matched = match &op.kind {
                OpKind::Field {
                    base,
                    variant: Some(variant),
                    field,
                } => alias_to_idx.get(base).and_then(|&idx| {
                    let shape = &opt_direct_refs[idx].1;
                    (*variant == shape.some_variant && *field == shape.some_field)
                        .then_some((*base, idx))
                }),
                _ => None,
            };
            let Some((base, idx)) = matched else {
                new_ops.push(op);
                continue;
            };
            let shape = &opt_direct_refs[idx].1;
            let origin = op.origin;
            if let Some(orig_res) = op.result {
                let cell = func.cells.push(CellDef {
                    ty: shape.pointee_ty,
                    boxed: true,
                    preserve_identity: false,
                    origin,
                });
                alloc_ops.push(Op {
                    result: None,
                    origin,
                    kind: OpKind::CellAlloc(cell),
                });
                let rc_val = define(func, shape.pointee_ty, origin);
                new_ops.push(Op {
                    result: Some(rc_val),
                    origin,
                    kind: OpKind::Field {
                        base,
                        variant: Some(shape.owned_some_variant),
                        field: shape.owned_some_field,
                    },
                });
                new_ops.push(Op {
                    result: None,
                    origin,
                    kind: OpKind::CellStore { cell, v: rc_val },
                });
                new_ops.push(Op {
                    result: Some(orig_res),
                    origin,
                    kind: OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path: Vec::new(),
                        mutable: false,
                    },
                });
            } else {
                op.kind = OpKind::Field {
                    base,
                    variant: Some(shape.owned_some_variant),
                    field: shape.owned_some_field,
                };
                new_ops.push(op);
            }
        }
        func.blocks[bi].plain_ops = new_ops;
    }

    if !alloc_ops.is_empty() {
        let orig_entry = std::mem::take(&mut func.blocks[RBlockId(0)].plain_ops);
        func.blocks[RBlockId(0)].plain_ops = alloc_ops.into_iter().chain(orig_entry).collect();
    }
}

fn emit_mut_enum_entry_rebuilds(
    func: &mut Func,
    types: Option<&TypeTable>,
    interns: Option<&Interns>,
    emit_dynamic_witness: bool,
    entry_ops: Vec<Op>,
    orig_ops: Vec<Op>,
    entries: &[MutEnumEntry],
) {
    let orig_term = std::mem::replace(&mut func.blocks[RBlockId(0)].term, RTerm::Unreachable);
    func.blocks[RBlockId(0)].plain_ops = entry_ops;
    let mut cur_block = RBlockId(0);
    for (idx, entry) in entries.iter().enumerate() {
        let origin = func.values[entry.orig_param].origin;
        let (join, agg_init) = emit_mut_enum_rebuild_switch(
            func,
            MutEnumRebuildSite {
                types,
                interns,
                emit_dynamic_witness,
                site_id: idx as u32,
                shape: &entry.shape,
                switch_block: cur_block,
                tag_val: entry.tag_param,
                payload_vals: &entry.payload_params,
                origin,
            },
        );
        func.blocks[join].plain_ops.push(Op {
            result: Some(entry.orig_param),
            origin,
            kind: OpKind::BorrowView {
                root: Root::Value(agg_init),
                path: Vec::new(),
                mutable: true,
            },
        });
        cur_block = join;
    }
    func.blocks[cur_block].plain_ops.extend(orig_ops);
    func.blocks[cur_block].term = orig_term;
}

#[expect(
    clippy::too_many_lines,
    reason = "handles every FlatResultKind return rewrite (Lanes, Sentinel, NicheProduct, ByValueRef, ByValueOptRef) in one pass"
)]
fn rewrite_callee_returns(
    func: &mut Func,
    sig: &FlatSig,
    types: Option<&TypeTable>,
    interns: Option<&Interns>,
    emit_dynamic_witness: bool,
    outs: &[(usize, u32)],
    state: &CalleeParamState,
) {
    let orig_blocks: Vec<RBlockId> = func.blocks.indices().collect();
    let mut shadow_site_id = 0u32;
    for block in orig_blocks {
        let returned = match &func.blocks[block].term {
            RTerm::Return(value) => *value,
            _ => continue,
        };
        let origin = func.blocks[block]
            .plain_ops
            .last()
            .map(|op| op.origin)
            .unwrap_or(OriginId(0));
        let result_reads: Vec<ValueId> = match sig.return_mode() {
            FlatReturnModeRef::Direct(result) => match &result.kind {
                FlatResultKind::Aggregate { field_tys, passed } => {
                    let base = returned.expect("a flat aggregate result returns a value");
                    passed
                        .iter()
                        .map(|field| {
                            let value = define(func, field_tys[field as usize], origin);
                            func.blocks[block].plain_ops.push(Op {
                                result: Some(value),
                                origin,
                                kind: OpKind::Field {
                                    base,
                                    variant: None,
                                    field,
                                },
                            });
                            value
                        })
                        .collect()
                }
                FlatResultKind::ByValueRef { pointee } => {
                    let base = returned.expect("a flat by-value ref result returns a value");
                    let derefed = define(func, *pointee, origin);
                    func.blocks[block].plain_ops.push(Op {
                        result: Some(derefed),
                        origin,
                        kind: OpKind::Deref(base),
                    });
                    vec![derefed]
                }
                FlatResultKind::I64Pair
                | FlatResultKind::Tagged(_)
                | FlatResultKind::Recursive(_)
                | FlatResultKind::Sentinel(_)
                | FlatResultKind::NicheProduct(_)
                | FlatResultKind::Slice { .. }
                | FlatResultKind::ByValueOptRef(_) => Vec::new(),
            },
            FlatReturnModeRef::Canonical | FlatReturnModeRef::OutFieldPrimary => Vec::new(),
        };

        let mut cur_block = block;
        let mut out_reads: Vec<ValueId> = Vec::with_capacity(outs.len());
        for (position, param_opt) in sig.params.iter().enumerate() {
            let Some(param) = param_opt else { continue };
            match &param.kind {
                FlatParamKind::ScalarRef {
                    access: ScalarRefAccess::MutWritten,
                } => {
                    let value = define(func, param.ty, origin);
                    func.blocks[cur_block].plain_ops.push(Op {
                        result: Some(value),
                        origin,
                        kind: OpKind::CellLoad(state.scalar_cells[&position]),
                    });
                    out_reads.push(value);
                }
                FlatParamKind::MutEnum {
                    field_tys,
                    written: true,
                    ..
                } => {
                    let types = types.expect("mut_enum requires TypeTable");
                    let shape = mut_enum_shape(None, types, param.ty, Some(field_tys))
                        .expect("validated mut_enum shape");
                    let cur = define(func, shape.ty, origin);
                    func.blocks[cur_block].plain_ops.push(Op {
                        result: Some(cur),
                        origin,
                        kind: OpKind::Deref(state.orig_params_by_pos[&position]),
                    });
                    let discr = define(func, shape.discr_ty, origin);
                    func.blocks[cur_block].plain_ops.push(Op {
                        result: Some(discr),
                        origin,
                        kind: OpKind::Discriminant(cur),
                    });
                    let join = push_block(func);
                    let extracted = MutEnumEmit {
                        func,
                        types,
                        interns,
                        emit_dynamic_witness,
                        site_id: shadow_site_id,
                        shape: &shape,
                        origin,
                    }
                    .emit_extract(cur_block, cur, discr, join);
                    shadow_site_id = shadow_site_id.wrapping_add(1);
                    cur_block = join;
                    out_reads.extend(extracted);
                }
                FlatParamKind::Aggregate {
                    field_tys,
                    passed,
                    access: ParamAccess::MutRef { written_mask },
                } if *written_mask != 0 => {
                    let base = state.aggregates[&position];
                    for &field in passed {
                        if field >= 16 || (*written_mask & (1u16 << field)) == 0 {
                            continue;
                        }
                        let value = define(func, field_tys[field as usize], origin);
                        func.blocks[cur_block].plain_ops.push(Op {
                            result: Some(value),
                            origin,
                            kind: OpKind::Field {
                                base,
                                variant: None,
                                field,
                            },
                        });
                        out_reads.push(value);
                    }
                }
                _ => {}
            }
        }

        if emit_dynamic_witness {
            if let Some(table) = types {
                for &(v_in, cell, ty, p_origin) in &state.scalar_read_only {
                    let split_idx = func.blocks[cur_block].plain_ops.len();
                    if let Some((cont_bb, _)) = dynamic_witness::emit_scalar_eq_shadow_check(
                        func,
                        table,
                        interns,
                        ShadowCheckSite {
                            block: cur_block,
                            split_idx,
                            pass: WitnessPass::AbiFlat,
                            detail: None,
                            site_id: shadow_site_id,
                            origin: p_origin,
                        },
                        ActualSource::EmitRead(Box::new(EmitReadSpec {
                            helper: None,
                            read_kind: OpKind::CellLoad(cell),
                        })),
                        v_in,
                        ty,
                    ) {
                        cur_block = cont_bb;
                        shadow_site_id = shadow_site_id.wrapping_add(1);
                    }
                }
                for &(aggregate, field, init_val, field_ty, p_origin) in &state.unwritten_agg_fields
                {
                    let split_idx = func.blocks[cur_block].plain_ops.len();
                    if let Some((cont_bb, _)) = dynamic_witness::emit_scalar_eq_shadow_check(
                        func,
                        table,
                        interns,
                        ShadowCheckSite {
                            block: cur_block,
                            split_idx,
                            pass: WitnessPass::AbiFlat,
                            detail: None,
                            site_id: shadow_site_id,
                            origin: p_origin,
                        },
                        ActualSource::EmitRead(Box::new(EmitReadSpec {
                            helper: None,
                            read_kind: OpKind::Field {
                                base: aggregate,
                                variant: None,
                                field,
                            },
                        })),
                        init_val,
                        field_ty,
                    ) {
                        cur_block = cont_bb;
                        shadow_site_id = shadow_site_id.wrapping_add(1);
                    }
                }
                for &(orig_param, tag_param, enum_ty, discr_ty, p_origin) in
                    &state.readonly_mut_enums
                {
                    let split_idx = func.blocks[cur_block].plain_ops.len();
                    if let Some((cont_bb, _)) = dynamic_witness::emit_scalar_eq_shadow_check(
                        func,
                        table,
                        interns,
                        ShadowCheckSite {
                            block: cur_block,
                            split_idx,
                            pass: WitnessPass::AbiFlat,
                            detail: None,
                            site_id: shadow_site_id,
                            origin: p_origin,
                        },
                        ActualSource::EmitRead(Box::new(EmitReadSpec {
                            helper: Some(ClonedHelper {
                                orig_val: orig_param,
                                kind: OpKind::Deref(orig_param),
                                ty: enum_ty,
                                origin: p_origin,
                            }),
                            read_kind: OpKind::Discriminant(orig_param),
                        })),
                        tag_param,
                        discr_ty,
                    ) {
                        cur_block = cont_bb;
                        shadow_site_id = shadow_site_id.wrapping_add(1);
                    }
                }
            }
        }

        let returns_out_field = matches!(sig.return_mode(), FlatReturnModeRef::OutFieldPrimary);
        let mut spilled: Vec<ValueId> = result_reads.iter().skip(1).copied().collect();
        spilled.extend(out_reads.iter().skip(usize::from(returns_out_field)));
        let result_offset = match sig.return_mode() {
            FlatReturnModeRef::Direct(result) if !result.is_aggregate() => sig.result_spills(),
            _ => 0,
        };
        for (index, value) in spilled.into_iter().enumerate() {
            func.blocks[cur_block].plain_ops.push(Op {
                result: None,
                origin,
                kind: OpKind::SpillWrite {
                    index: SpillSlot::from_zero_based(result_offset + index as u32),
                    v: value,
                },
            });
        }
        if let Some(primary) = result_reads
            .first()
            .or_else(|| returns_out_field.then(|| &out_reads[0]))
        {
            func.blocks[cur_block].term = RTerm::Return(Some(*primary));
        } else if cur_block != block {
            func.blocks[cur_block].term = RTerm::Return(returned);
        }
    }

    match sig.return_mode() {
        FlatReturnModeRef::Direct(result) => match &result.kind {
            FlatResultKind::Aggregate { field_tys, passed } => {
                func.sig.result = field_tys[passed.first() as usize];
            }
            FlatResultKind::ByValueRef { pointee } => {
                func.sig.result = *pointee;
            }
            _ => {}
        },
        FlatReturnModeRef::OutFieldPrimary => {
            func.sig.result = sig.out_ty(outs[0]);
        }
        FlatReturnModeRef::Canonical => {}
    }
}

struct MutEnumEmit<'a> {
    func: &'a mut Func,
    types: &'a TypeTable,
    interns: Option<&'a Interns>,
    emit_dynamic_witness: bool,
    site_id: u32,
    shape: &'a MutEnumShape,
    origin: OriginId,
}

impl MutEnumEmit<'_> {
    /// Emits the switch + arms extracting `(tag, payload_lanes...)` from `enum_val` into `join`
    /// block parameters, returning `join`'s parameter `ValueId`s.
    fn emit_extract(
        self,
        switch_block: RBlockId,
        enum_val: ValueId,
        discr: ValueId,
        join: RBlockId,
    ) -> Vec<ValueId> {
        let k = self.shape.variants.len();
        let mut arms = Vec::with_capacity(k);
        for (variant_index, variant) in self.shape.variants.iter().enumerate() {
            let arm = push_block(self.func);
            let tag_val = define(self.func, self.shape.discr_ty, self.origin);
            self.func.blocks[arm].plain_ops.push(Op {
                result: Some(tag_val),
                origin: self.origin,
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: self
                        .shape
                        .discr_width
                        .truncate(variant.logical_discr as u128),
                    width: self.shape.discr_width,
                }),
            });
            let mut edge_args = Vec::with_capacity(1 + self.shape.payload_tys.len());
            edge_args.push(tag_val);
            for (w_index, w_variant) in self.shape.variants.iter().enumerate() {
                for (field_index, &field_ty) in w_variant.field_tys.iter().enumerate() {
                    if self.types.is_zst(field_ty) {
                        continue;
                    }
                    let val = define(self.func, field_ty, self.origin);
                    if w_index == variant_index {
                        self.func.blocks[arm].plain_ops.push(Op {
                            result: Some(val),
                            origin: self.origin,
                            kind: OpKind::Field {
                                base: enum_val,
                                variant: (variant_index != 0).then_some(variant_index as u32),
                                field: field_index as u32,
                            },
                        });
                    } else {
                        let dummy = default_const_tree(self.types, field_ty)
                            .expect("validated mut_enum field");
                        self.func.blocks[arm].plain_ops.push(Op {
                            result: Some(val),
                            origin: self.origin,
                            kind: OpKind::Const(dummy),
                        });
                    }
                    edge_args.push(val);
                }
            }
            self.func.blocks[arm].term = RTerm::Goto(BlockTarget::new(join, edge_args));
            arms.push(arm);
        }
        let (cases, default_block) = if self.emit_dynamic_witness {
            let cases = self
                .shape
                .variants
                .iter()
                .enumerate()
                .map(|(variant_index, variant)| {
                    SwitchCase::bare(
                        self.shape
                            .discr_width
                            .truncate(variant.logical_discr as u128),
                        arms[variant_index],
                    )
                })
                .collect();
            let trap = dynamic_witness::build_trap_block(
                self.func,
                self.types,
                self.interns,
                WitnessPass::AbiFlat,
                None,
                self.site_id,
                self.origin,
            );
            let trap_bb = self.func.blocks.push(trap);
            (cases, trap_bb)
        } else {
            let cases = self.shape.variants[..k - 1]
                .iter()
                .enumerate()
                .map(|(variant_index, variant)| {
                    SwitchCase::bare(
                        self.shape
                            .discr_width
                            .truncate(variant.logical_discr as u128),
                        arms[variant_index],
                    )
                })
                .collect();
            (cases, arms[k - 1])
        };
        self.func.blocks[switch_block].term = RTerm::Switch {
            scrut: discr,
            scrut_ty: self.shape.discr_ty,
            cases,
            default: BlockTarget::bare(default_block),
        };
        let mut join_params = Vec::with_capacity(1 + self.shape.payload_tys.len());
        join_params.push(define(self.func, self.shape.discr_ty, self.origin));
        for &ty in &self.shape.payload_tys {
            join_params.push(define(self.func, ty, self.origin));
        }
        self.func.blocks[join].params = join_params.clone();
        join_params
    }
}

struct MutEnumRebuildSite<'a> {
    types: Option<&'a TypeTable>,
    interns: Option<&'a Interns>,
    emit_dynamic_witness: bool,
    site_id: u32,
    shape: &'a MutEnumShape,
    switch_block: RBlockId,
    tag_val: ValueId,
    payload_vals: &'a [ValueId],
    origin: OriginId,
}

/// Emits a switch rebuilding an enum aggregate from `(tag_val, payload_vals)` into a fresh `join`
/// block, returning `(join_block, rebuilt_enum_value)`.
fn emit_mut_enum_rebuild_switch(
    func: &mut Func,
    site: MutEnumRebuildSite<'_>,
) -> (RBlockId, ValueId) {
    let MutEnumRebuildSite {
        types,
        interns,
        emit_dynamic_witness,
        site_id,
        shape,
        switch_block,
        tag_val,
        payload_vals,
        origin,
    } = site;
    let k = shape.variants.len();
    let join = push_block(func);
    let mut arms = Vec::with_capacity(k);
    let mut payload_cursor = 0usize;
    for (variant_index, variant) in shape.variants.iter().enumerate() {
        let arm = push_block(func);
        let mut fields = Vec::with_capacity(variant.field_tys.len());
        for &field_ty in &variant.field_tys {
            if types.is_some_and(|types| types.is_zst(field_ty)) {
                let unit = define(func, field_ty, origin);
                func.blocks[arm].plain_ops.push(Op {
                    result: Some(unit),
                    origin,
                    kind: OpKind::Const(ConstTree::Unit),
                });
                fields.push(unit);
            } else {
                fields.push(payload_vals[payload_cursor]);
                payload_cursor += 1;
            }
        }
        let agg_v = define(func, shape.ty, origin);
        func.blocks[arm].plain_ops.push(Op {
            result: Some(agg_v),
            origin,
            kind: OpKind::Aggregate {
                ty: shape.ty,
                variant: variant_index as u32,
                active_field: None,
                fields,
            },
        });
        func.blocks[arm].term = RTerm::Goto(BlockTarget::new(join, vec![agg_v]));
        arms.push(arm);
    }
    let (cases, default_block) = if emit_dynamic_witness {
        if let Some(table) = types {
            let cases = shape
                .variants
                .iter()
                .enumerate()
                .map(|(variant_index, variant)| {
                    SwitchCase::bare(
                        shape.discr_width.truncate(variant.logical_discr as u128),
                        arms[variant_index],
                    )
                })
                .collect();
            let trap = dynamic_witness::build_trap_block(
                func,
                table,
                interns,
                WitnessPass::AbiFlat,
                None,
                site_id,
                origin,
            );
            let trap_bb = func.blocks.push(trap);
            (cases, trap_bb)
        } else {
            let cases = shape.variants[..k - 1]
                .iter()
                .enumerate()
                .map(|(variant_index, variant)| {
                    SwitchCase::bare(
                        shape.discr_width.truncate(variant.logical_discr as u128),
                        arms[variant_index],
                    )
                })
                .collect();
            (cases, arms[k - 1])
        }
    } else {
        let cases = shape.variants[..k - 1]
            .iter()
            .enumerate()
            .map(|(variant_index, variant)| {
                SwitchCase::bare(
                    shape.discr_width.truncate(variant.logical_discr as u128),
                    arms[variant_index],
                )
            })
            .collect();
        (cases, arms[k - 1])
    };
    func.blocks[switch_block].term = RTerm::Switch {
        scrut: tag_val,
        scrut_ty: shape.discr_ty,
        cases,
        default: BlockTarget::bare(default_block),
    };
    let rebuilt = define(func, shape.ty, origin);
    func.blocks[join].params.push(rebuilt);
    (join, rebuilt)
}

fn push_block(func: &mut Func) -> RBlockId {
    func.blocks.push(RBlock {
        params: Vec::new(),
        plain_ops: Vec::new(),
        term: RTerm::Unreachable,
    })
}

struct InvokePost {
    normal: RBlockId,
    sig: FlatSig,
    outs: Vec<(usize, u32)>,
    aggregate_result: Option<ValueId>,
    flat_primary: Option<ValueId>,
    primary: Option<ValueId>,
    pointers: BTreeMap<usize, ValueId>,
    origin: OriginId,
}

fn rewrite_call_result(
    func: &mut Func,
    op_result: &mut Option<ValueId>,
    sig: &FlatSig,
    outs: &[(usize, u32)],
    origin: OriginId,
) -> Option<ValueId> {
    let aggregate_result = *op_result;
    match (sig.return_mode(), aggregate_result) {
        (FlatReturnModeRef::Direct(result), Some(_)) => match &result.kind {
            FlatResultKind::Aggregate { field_tys, passed } => {
                let value = define(func, field_tys[passed.first() as usize], origin);
                *op_result = Some(value);
                Some(value)
            }
            FlatResultKind::ByValueRef { pointee } => {
                if let Some(orig_ref) = *op_result {
                    func.values[orig_ref].ty = *pointee;
                }
                None
            }
            _ => None,
        },
        (FlatReturnModeRef::Direct(result), None) if result.is_aggregate() => {
            *op_result = None;
            None
        }
        (FlatReturnModeRef::OutFieldPrimary, _) => {
            *op_result = Some(define(func, sig.out_ty(outs[0]), origin));
            None
        }
        _ => None,
    }
}

/// Rewrites every call `func` makes to a flat callee, in place.
///
/// `table` is the *caller's* type table, which is what the copy-back's views are typed out of.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "default-shadow call rewriter retained for flat-ABI tests"
    )
)]
pub fn rewrite_calls(func: &mut Func, plan: &AbiPlan, table: Option<&TypeTable>) {
    rewrite_calls_with_dynamic_witness(func, plan, table, None, false);
}

pub(crate) fn rewrite_calls_with_dynamic_witness(
    func: &mut Func,
    plan: &AbiPlan,
    table: Option<&TypeTable>,
    interns: Option<&Interns>,
    emit_dynamic_witness: bool,
) {
    let orig_blocks: Vec<RBlockId> = func.blocks.indices().collect();
    let mut invoke_posts: Vec<InvokePost> = Vec::new();
    let mut by_value_ref_rewrites: Vec<(ValueId, TypeId)> = Vec::new();
    let mut shadow_site_id = 0u32;
    for block in orig_blocks {
        let ops = std::mem::take(&mut func.blocks[block].plain_ops);
        let orig_term = std::mem::replace(&mut func.blocks[block].term, RTerm::Unreachable);
        let mut cur_block = block;
        for mut op in ops {
            let (sig, stripped_loc) = match &op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { item, .. },
                    semantic,
                    ..
                } if !semantic.is_host() => (
                    plan.call_signature(*item).cloned(),
                    plan.is_stripped_caller_loc(*item),
                ),
                _ => (None, false),
            };
            let (Some(sig), OpKind::Call { args, .. }) = (sig, &op.kind) else {
                func.blocks[cur_block].plain_ops.push(op);
                continue;
            };
            let origin = op.origin;
            let orig_args = args.clone();
            let (flat_args, pointers) = rewrite_call_args(
                CallRewriteCx {
                    func,
                    cur_block: &mut cur_block,
                    table,
                    interns,
                    emit_dynamic_witness,
                    shadow_site_id: &mut shadow_site_id,
                    origin,
                },
                &sig,
                &orig_args,
            );

            let outs = sig.out_fields();
            let aggregate_result = op.result;
            let flat_primary = rewrite_call_result(func, &mut op.result, &sig, &outs, origin);
            let primary = op.result;
            if let Some(FlatResultKind::ByValueRef { pointee }) =
                sig.result.as_ref().map(|r| &r.kind)
            {
                if let Some(orig_ref) = aggregate_result {
                    by_value_ref_rewrites.push((orig_ref, *pointee));
                }
            }
            if let OpKind::Call {
                args, track_caller, ..
            } = &mut op.kind
            {
                *args = flat_args;
                if stripped_loc {
                    *track_caller = mires_object::jir::origin::CallerLocation::NotTracked;
                }
            }
            func.blocks[cur_block].plain_ops.push(op);

            if let (Some(result), Some(aggregate), Some(first)) =
                (&sig.result, aggregate_result, flat_primary)
            {
                emit_aggregate_result_rebuild(func, cur_block, result, aggregate, first, origin);
            }

            if !outs.is_empty() {
                let mut copy_back = CallRewriteCx {
                    func,
                    cur_block: &mut cur_block,
                    table,
                    interns,
                    emit_dynamic_witness,
                    shadow_site_id: &mut shadow_site_id,
                    origin,
                };
                copy_back.emit_copy_back(&sig, &outs, primary, &pointers);
            }
        }
        match orig_term {
            RTerm::Invoke {
                mut op,
                normal,
                unwind,
            } => {
                let (sig, stripped_loc) = match &op.kind {
                    OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        semantic,
                        ..
                    } if !semantic.is_host() => (
                        plan.call_signature(*item).cloned(),
                        plan.is_stripped_caller_loc(*item),
                    ),
                    _ => (None, false),
                };
                if let (Some(sig), OpKind::Call { args, .. }) = (sig, &op.kind) {
                    let origin = op.origin;
                    let orig_args = args.clone();
                    let (flat_args, pointers) = rewrite_call_args(
                        CallRewriteCx {
                            func,
                            cur_block: &mut cur_block,
                            table,
                            interns,
                            emit_dynamic_witness,
                            shadow_site_id: &mut shadow_site_id,
                            origin,
                        },
                        &sig,
                        &orig_args,
                    );

                    let outs = sig.out_fields();
                    let aggregate_result = op.result;
                    let op_result = op
                        .call_like_result_mut()
                        .expect("invoke call has result slot");
                    let flat_primary = rewrite_call_result(func, op_result, &sig, &outs, origin);
                    let primary = op.result;
                    if let Some(FlatResultKind::ByValueRef { pointee }) =
                        sig.result.as_ref().map(|r| &r.kind)
                    {
                        if let Some(orig_ref) = aggregate_result {
                            by_value_ref_rewrites.push((orig_ref, *pointee));
                        }
                    }
                    if let ThrowingOpMut::Call {
                        args, track_caller, ..
                    } = op.as_throwing_mut()
                    {
                        *args = flat_args;
                        if stripped_loc {
                            *track_caller = mires_object::jir::origin::CallerLocation::NotTracked;
                        }
                    }
                    let needs_rebuild = matches!(
                        (&sig.result, aggregate_result, flat_primary),
                        (Some(_), Some(_), Some(_))
                    );
                    if needs_rebuild || !outs.is_empty() {
                        invoke_posts.push(InvokePost {
                            normal: normal.block,
                            sig,
                            outs,
                            aggregate_result,
                            flat_primary,
                            primary,
                            pointers,
                            origin,
                        });
                    }
                }
                func.blocks[cur_block].term = RTerm::Invoke { op, normal, unwind };
            }
            other => {
                func.blocks[cur_block].term = other;
            }
        }
    }

    for post in invoke_posts {
        let orig_normal_ops = std::mem::take(&mut func.blocks[post.normal].plain_ops);
        let orig_normal_term =
            std::mem::replace(&mut func.blocks[post.normal].term, RTerm::Unreachable);
        let mut cur_block = post.normal;
        if let (Some(result), Some(aggregate), Some(first)) =
            (&post.sig.result, post.aggregate_result, post.flat_primary)
        {
            emit_aggregate_result_rebuild(func, cur_block, result, aggregate, first, post.origin);
        }
        if !post.outs.is_empty() {
            let mut copy_back = CallRewriteCx {
                func,
                cur_block: &mut cur_block,
                table,
                interns,
                emit_dynamic_witness,
                shadow_site_id: &mut shadow_site_id,
                origin: post.origin,
            };
            copy_back.emit_copy_back(&post.sig, &post.outs, post.primary, &post.pointers);
        }
        func.blocks[cur_block].plain_ops.extend(orig_normal_ops);
        func.blocks[cur_block].term = orig_normal_term;
    }

    if !by_value_ref_rewrites.is_empty() {
        rewrite_by_value_ref_uses(func, &by_value_ref_rewrites);
    }
}

/// Rewrites every identity-free use of a `ByValueRef` call result (`orig_ref: &T`, whose type
/// has already been updated in place to `pointee: T`): every `Copy`/`Move`/reborrow alias gets
/// type `pointee` and `OpKind::Copy(orig_ref)`, every `Deref(alias)` becomes `OpKind::Copy(orig_ref)`,
/// and no-op `Drop(None)` ops on the alias chain are removed without orphaning any `ValueId`.
fn rewrite_by_value_ref_uses(func: &mut Func, rewrites: &[(ValueId, TypeId)]) {
    let mut alias_info: BTreeMap<ValueId, (ValueId, TypeId)> = rewrites
        .iter()
        .map(|&(orig_ref, pointee)| (orig_ref, (orig_ref, pointee)))
        .collect();
    loop {
        let before = alias_info.len();
        for block in &func.blocks {
            for op in &block.plain_ops {
                let Some(res) = op.result else { continue };
                if alias_info.contains_key(&res) {
                    continue;
                }
                let src = match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => Some(*s),
                    OpKind::BorrowView {
                        root: Root::Value(s),
                        path,
                        mutable: false,
                    } if path.as_slice() == [Proj::Deref] => Some(*s),
                    _ => None,
                };
                if let Some(&info) = src.and_then(|s| alias_info.get(&s)) {
                    alias_info.insert(res, info);
                }
            }
        }
        if alias_info.len() == before {
            break;
        }
    }

    for (&alias, &(_, pointee)) in &alias_info {
        func.values[alias].ty = pointee;
    }

    for block in &mut func.blocks {
        let old_ops = std::mem::take(&mut block.plain_ops);
        block.plain_ops.reserve(old_ops.len());
        for mut op in old_ops {
            if matches!(
                &op.kind,
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: mires_object::jir::semantic::DropGlue::None,
                } if path.is_empty() && alias_info.contains_key(r)
            ) {
                continue;
            }
            if let Some((root_val, _)) = op.result.and_then(|r| alias_info.get(&r)).copied() {
                if matches!(
                    op.kind,
                    OpKind::Copy(_) | OpKind::Move(_) | OpKind::BorrowView { .. }
                ) {
                    op.kind = OpKind::Copy(root_val);
                }
            } else if let OpKind::Deref(ptr) = op.kind {
                if let Some(&(root_val, _)) = alias_info.get(&ptr) {
                    op.kind = OpKind::Copy(root_val);
                }
            }
            block.plain_ops.push(op);
        }
    }
}

fn rewrite_call_args(
    cx: CallRewriteCx<'_>,
    sig: &FlatSig,
    args: &[ValueId],
) -> (Vec<ValueId>, BTreeMap<usize, ValueId>) {
    let CallRewriteCx {
        func,
        cur_block,
        table,
        interns,
        emit_dynamic_witness,
        shadow_site_id,
        origin,
    } = cx;
    let mut flat_args: Vec<ValueId> = Vec::new();
    let mut pointers: BTreeMap<usize, ValueId> = BTreeMap::new();
    for (position, arg) in args.iter().enumerate() {
        let Some(flat) = sig.params.get(position).and_then(Option::as_ref) else {
            flat_args.push(*arg);
            continue;
        };
        match &flat.kind {
            FlatParamKind::Slice { .. }
            | FlatParamKind::ByteStr { .. }
            | FlatParamKind::I64Pair
            | FlatParamKind::Tagged(_)
            | FlatParamKind::Recursive(_) => {
                flat_args.push(*arg);
            }
            FlatParamKind::ScalarRef { .. } | FlatParamKind::DirectRef { .. } => {
                let val = define(func, flat.ty, origin);
                func.blocks[*cur_block].plain_ops.push(Op {
                    result: Some(val),
                    origin,
                    kind: OpKind::Deref(*arg),
                });
                flat_args.push(val);
                pointers.insert(position, *arg);
            }
            FlatParamKind::OptDirectRef(shape) => {
                if func.values[*arg].ty == shape.opt_owned_ty {
                    flat_args.push(*arg);
                } else {
                    let discr = define(func, shape.discr_ty, origin);
                    func.blocks[*cur_block].plain_ops.push(Op {
                        result: Some(discr),
                        origin,
                        kind: OpKind::Discriminant(*arg),
                    });
                    let none_bb = push_block(func);
                    let some_bb = push_block(func);
                    let join = push_block(func);

                    let v_none = define(func, shape.opt_owned_ty, origin);
                    func.blocks[none_bb].plain_ops.push(Op {
                        result: Some(v_none),
                        origin,
                        kind: OpKind::Aggregate {
                            ty: shape.opt_owned_ty,
                            variant: shape.owned_none_variant,
                            active_field: None,
                            fields: Vec::new(),
                        },
                    });
                    func.blocks[none_bb].term = RTerm::Goto(BlockTarget::new(join, vec![v_none]));

                    let v_ref = define(func, shape.ref_ty, origin);
                    func.blocks[some_bb].plain_ops.push(Op {
                        result: Some(v_ref),
                        origin,
                        kind: OpKind::Field {
                            base: *arg,
                            variant: Some(shape.some_variant),
                            field: shape.some_field,
                        },
                    });
                    let v_rc = define(func, shape.pointee_ty, origin);
                    func.blocks[some_bb].plain_ops.push(Op {
                        result: Some(v_rc),
                        origin,
                        kind: OpKind::Deref(v_ref),
                    });
                    let v_some = define(func, shape.opt_owned_ty, origin);
                    func.blocks[some_bb].plain_ops.push(Op {
                        result: Some(v_some),
                        origin,
                        kind: OpKind::Aggregate {
                            ty: shape.opt_owned_ty,
                            variant: shape.owned_some_variant,
                            active_field: None,
                            fields: vec![v_rc],
                        },
                    });
                    func.blocks[some_bb].term = RTerm::Goto(BlockTarget::new(join, vec![v_some]));

                    func.blocks[*cur_block].term = RTerm::Switch {
                        scrut: discr,
                        scrut_ty: shape.discr_ty,
                        cases: vec![SwitchCase::bare(shape.none_discr, none_bb)],
                        default: BlockTarget::bare(some_bb),
                    };
                    let v_opt = define(func, shape.opt_owned_ty, origin);
                    func.blocks[join].params.push(v_opt);
                    *cur_block = join;
                    flat_args.push(v_opt);
                }
            }
            FlatParamKind::MutEnum { field_tys, .. } => {
                let types = table.expect("mut_enum requires TypeTable");
                let shape = mut_enum_shape(None, types, flat.ty, Some(field_tys))
                    .expect("validated mut_enum shape");
                let cur = define(func, shape.ty, origin);
                func.blocks[*cur_block].plain_ops.push(Op {
                    result: Some(cur),
                    origin,
                    kind: OpKind::Deref(*arg),
                });
                let discr = define(func, shape.discr_ty, origin);
                func.blocks[*cur_block].plain_ops.push(Op {
                    result: Some(discr),
                    origin,
                    kind: OpKind::Discriminant(cur),
                });
                let join = push_block(func);
                let extracted = MutEnumEmit {
                    func,
                    types,
                    interns,
                    emit_dynamic_witness,
                    site_id: *shadow_site_id,
                    shape: &shape,
                    origin,
                }
                .emit_extract(*cur_block, cur, discr, join);
                *shadow_site_id = shadow_site_id.wrapping_add(1);
                *cur_block = join;
                flat_args.extend(extracted);
                pointers.insert(position, *arg);
            }
            FlatParamKind::Aggregate {
                field_tys,
                passed,
                access,
            } => {
                let base = if matches!(access, ParamAccess::ByValue) {
                    *arg
                } else {
                    let base = define(func, flat.ty, origin);
                    func.blocks[*cur_block].plain_ops.push(Op {
                        result: Some(base),
                        origin,
                        kind: OpKind::Deref(*arg),
                    });
                    base
                };
                for &field in passed {
                    let ty = field_tys[field as usize];
                    let value = define(func, ty, origin);
                    func.blocks[*cur_block].plain_ops.push(Op {
                        result: Some(value),
                        origin,
                        kind: OpKind::Field {
                            base,
                            variant: None,
                            field,
                        },
                    });
                    flat_args.push(value);
                }
                pointers.insert(position, *arg);
            }
            FlatParamKind::ClosureFlat { node, .. } => {
                extract_closure_node_args(func, *cur_block, node, *arg, origin, &mut flat_args);
            }
        }
    }
    (flat_args, pointers)
}

fn extract_closure_node_args(
    func: &mut Func,
    cur_block: RBlockId,
    node: &ClosureNode,
    val: ValueId,
    origin: OriginId,
    flat_args: &mut Vec<ValueId>,
) {
    match node {
        ClosureNode::Zst { .. } => {}
        ClosureNode::Value { .. } => {
            flat_args.push(val);
        }
        ClosureNode::ScalarRef { pointee_ty, .. } => {
            let loaded = define(func, *pointee_ty, origin);
            func.blocks[cur_block].plain_ops.push(Op {
                result: Some(loaded),
                origin,
                kind: OpKind::Deref(val),
            });
            flat_args.push(loaded);
        }
        ClosureNode::Closure { ty, by_ref, upvars } => {
            let base = if by_ref.is_some() {
                let loaded = define(func, *ty, origin);
                func.blocks[cur_block].plain_ops.push(Op {
                    result: Some(loaded),
                    origin,
                    kind: OpKind::Deref(val),
                });
                loaded
            } else {
                val
            };
            for (i, child) in upvars.iter().enumerate() {
                if matches!(child, ClosureNode::Zst { .. }) {
                    continue;
                }
                let child_ty = child.outer_ty();
                let field_val = define(func, child_ty, origin);
                func.blocks[cur_block].plain_ops.push(Op {
                    result: Some(field_val),
                    origin,
                    kind: OpKind::Field {
                        base,
                        variant: None,
                        field: i as u32,
                    },
                });
                extract_closure_node_args(func, cur_block, child, field_val, origin, flat_args);
            }
        }
    }
}

fn emit_aggregate_result_rebuild(
    func: &mut Func,
    cur_block: RBlockId,
    result: &super::shapes::FlatResult,
    aggregate: ValueId,
    first: ValueId,
    origin: OriginId,
) {
    let FlatResultKind::Aggregate { field_tys, passed } = &result.kind else {
        unreachable!("aggregate result rebuild called for non-aggregate result");
    };
    let mut lane = 0_u32;
    let mut fields = Vec::with_capacity(field_tys.len());
    for (field, &ty) in field_tys.iter().enumerate() {
        let field = field as u32;
        let value = if passed.contains(field) {
            let value = if lane == 0 {
                first
            } else {
                let value = define(func, ty, origin);
                func.blocks[cur_block].plain_ops.push(Op {
                    result: Some(value),
                    origin,
                    kind: OpKind::SpillRead(
                        SpillSlot::new(lane).expect("non-zero aggregate spill lane"),
                    ),
                });
                value
            };
            lane += 1;
            value
        } else {
            let value = define(func, ty, origin);
            func.blocks[cur_block].plain_ops.push(Op {
                result: Some(value),
                origin,
                kind: OpKind::Const(ConstTree::Unit),
            });
            value
        };
        fields.push(value);
    }
    func.blocks[cur_block].plain_ops.push(Op {
        result: Some(aggregate),
        origin,
        kind: OpKind::Aggregate {
            ty: result.ty,
            variant: 0,
            active_field: None,
            fields,
        },
    });
}

struct CallRewriteCx<'a> {
    func: &'a mut Func,
    cur_block: &'a mut RBlockId,
    table: Option<&'a TypeTable>,
    interns: Option<&'a Interns>,
    emit_dynamic_witness: bool,
    shadow_site_id: &'a mut u32,
    origin: OriginId,
}

impl CallRewriteCx<'_> {
    fn emit_copy_back(
        &mut self,
        sig: &FlatSig,
        outs: &[(usize, u32)],
        primary: Option<ValueId>,
        pointers: &BTreeMap<usize, ValueId>,
    ) {
        let origin = self.origin;
        let returns_out_field = matches!(sig.return_mode(), FlatReturnModeRef::OutFieldPrimary);
        // Read every out-field from primary / SpillRead immediately after the Call so later
        // control flow cannot clobber spill registers, then store back per parameter.
        let out_values: Vec<ValueId> = outs
            .iter()
            .enumerate()
            .map(|(index, out_field)| match (index, returns_out_field) {
                (0, true) => primary.expect("a flat return defines a value"),
                _ => {
                    let register = SpillSlot::new(
                        sig.result_spills() + index as u32 + 1 - u32::from(returns_out_field),
                    )
                    .expect("non-zero copy-back spill register");
                    let value = define(self.func, sig.out_ty(*out_field), origin);
                    self.func.blocks[*self.cur_block].plain_ops.push(Op {
                        result: Some(value),
                        origin,
                        kind: OpKind::SpillRead(register),
                    });
                    value
                }
            })
            .collect();

        let mut out_cursor = 0usize;
        for (position, param_opt) in sig.params.iter().enumerate() {
            let Some(param) = param_opt else { continue };
            match &param.kind {
                FlatParamKind::ScalarRef {
                    access: ScalarRefAccess::MutWritten,
                } => {
                    let value = out_values[out_cursor];
                    out_cursor += 1;
                    self.func.blocks[*self.cur_block].plain_ops.push(Op {
                        result: None,
                        origin,
                        kind: OpKind::StoreThrough {
                            ptr: pointers[&position],
                            v: value,
                        },
                    });
                }
                FlatParamKind::MutEnum {
                    field_tys,
                    written: true,
                    ..
                } => {
                    let types = self.table.expect("mut_enum requires TypeTable");
                    let shape = mut_enum_shape(None, types, param.ty, Some(field_tys))
                        .expect("validated mut_enum shape");
                    let out_tag = out_values[out_cursor];
                    let out_payloads =
                        &out_values[out_cursor + 1..out_cursor + 1 + shape.payload_tys.len()];
                    out_cursor += 1 + shape.payload_tys.len();
                    let (join, rebuilt) = emit_mut_enum_rebuild_switch(
                        self.func,
                        MutEnumRebuildSite {
                            types: Some(types),
                            interns: self.interns,
                            emit_dynamic_witness: self.emit_dynamic_witness,
                            site_id: *self.shadow_site_id,
                            shape: &shape,
                            switch_block: *self.cur_block,
                            tag_val: out_tag,
                            payload_vals: out_payloads,
                            origin,
                        },
                    );
                    *self.shadow_site_id = self.shadow_site_id.wrapping_add(1);
                    self.func.blocks[join].plain_ops.push(Op {
                        result: None,
                        origin,
                        kind: OpKind::StoreThrough {
                            ptr: pointers[&position],
                            v: rebuilt,
                        },
                    });
                    *self.cur_block = join;
                }
                FlatParamKind::Aggregate {
                    field_tys,
                    passed,
                    access: ParamAccess::MutRef { written_mask },
                } if *written_mask != 0 => {
                    for &field in passed {
                        if field >= 16 || (*written_mask & (1u16 << field)) == 0 {
                            continue;
                        }
                        let field_ty = field_tys[field as usize];
                        let value = out_values[out_cursor];
                        out_cursor += 1;
                        let view_ty = self
                            .table
                            .and_then(|table| store_view_ty(table, field_ty))
                            .unwrap_or(field_ty);
                        let view = define(self.func, view_ty, origin);
                        self.func.blocks[*self.cur_block].plain_ops.push(Op {
                            result: Some(view),
                            origin,
                            kind: OpKind::BorrowView {
                                root: Root::Value(pointers[&position]),
                                path: vec![
                                    Proj::Deref,
                                    Proj::Field {
                                        field,
                                        ty: field_ty,
                                    },
                                ],
                                mutable: true,
                            },
                        });
                        self.func.blocks[*self.cur_block].plain_ops.push(Op {
                            result: None,
                            origin,
                            kind: OpKind::StoreThrough {
                                ptr: view,
                                v: value,
                            },
                        });
                    }
                }
                _ => {}
            }
        }
    }
}

/// Unboxes boxed scalar cells whose entire address-taken use closure has been reduced to direct
/// `Deref`/`StoreThrough` operations after `rewrite_callee`/`rewrite_calls`.
pub(super) fn unbox_scalar_ref_cells(func: &mut Func, types: &TypeTable) {
    let mut dead_views: BTreeSet<ValueId> = BTreeSet::new();
    let cell_ids: Vec<CellId> = func.cells.indices().collect();
    for cell_id in cell_ids {
        try_unbox_scalar_ref_cell(func, types, cell_id, &mut dead_views);
    }

    fold_pure_reborrow_derefs(func, types, &mut dead_views);
    crate::lower::ssa::compact_values(func, &dead_views);
}

fn try_unbox_scalar_ref_cell(
    func: &mut Func,
    types: &TypeTable,
    cell_id: CellId,
    dead_views: &mut BTreeSet<ValueId>,
) {
    let cell = func.cells[cell_id];
    if !cell.boxed
        || !(is_flattenable_scalar(types, cell.ty)
            || is_thin_indirect_ref_ty(types, cell.ty)
            || is_direct_rc_ty(types, cell.ty)
            || super::plan::is_direct_host_handle_ty(types, None, cell.ty))
    {
        return;
    }
    let transparent_rc_field: Option<(u32, TypeId)> = find_direct_rc_ty(types, cell.ty)
        .filter(|&rc_ty| rc_ty != cell.ty)
        .and_then(|rc_ty| {
            let tf = types.transparent_field(cell.ty)?;
            (find_direct_rc_ty(types, tf.ty) == Some(rc_ty)).then_some((tf.field.0, tf.ty))
        });
    let Some((views, rc_field_views)) =
        collect_scalar_ref_cell_views(func, cell_id, transparent_rc_field)
    else {
        return;
    };
    if !scalar_ref_cell_uses_ok(func, &views, &rc_field_views, transparent_rc_field) {
        return;
    }

    func.cells[cell_id].boxed = false;
    for block in &mut func.blocks {
        let mut new_ops = Vec::with_capacity(block.plain_ops.len());
        for mut op in std::mem::take(&mut block.plain_ops) {
            if let Some(r) = op
                .result
                .filter(|r| views.contains(r) || rc_field_views.contains(r))
            {
                dead_views.insert(r);
                continue;
            }
            if matches!(
                &op.kind,
                OpKind::Drop {
                    root: Root::Value(ptr),
                    path,
                    glue: crate::jir::semantic::DropGlue::None,
                } if (views.contains(ptr) || rc_field_views.contains(ptr)) && path.is_empty()
            ) {
                continue;
            }
            match &op.kind {
                OpKind::Deref(ptr) if views.contains(ptr) => {
                    op.kind = OpKind::CellLoad(cell_id);
                }
                OpKind::Deref(ptr) if rc_field_views.contains(ptr) => {
                    let (f_idx, _) = transparent_rc_field
                        .expect("rc_field_views only populated when transparent_rc_field is Some");
                    let tmp = func.values.push(ValueDef {
                        ty: cell.ty,
                        carrier: Carrier::Baseline,
                        origin: op.origin,
                    });
                    new_ops.push(Op {
                        result: Some(tmp),
                        origin: op.origin,
                        kind: OpKind::CellLoad(cell_id),
                    });
                    op.kind = OpKind::Field {
                        base: tmp,
                        variant: None,
                        field: f_idx,
                    };
                }
                OpKind::StoreThrough { ptr, v } if views.contains(ptr) => {
                    op.kind = OpKind::CellStore {
                        cell: cell_id,
                        v: *v,
                    };
                }
                _ => {}
            }
            new_ops.push(op);
        }
        block.plain_ops = new_ops;
    }
}

fn collect_scalar_ref_cell_views(
    func: &Func,
    cell_id: CellId,
    transparent_rc_field: Option<(u32, TypeId)>,
) -> Option<(BTreeSet<ValueId>, BTreeSet<ValueId>)> {
    let mut views = BTreeSet::new();
    let mut rc_field_views = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    mutable,
                } if *c == cell_id => {
                    if path.is_empty() {
                        views.insert(op.result?);
                    } else if !*mutable
                        && transparent_rc_field.is_some_and(|(f_idx, f_ty)| {
                            matches!(
                                path.as_slice(),
                                [Proj::Field { field, ty }] if *field == f_idx && *ty == f_ty
                            )
                        })
                    {
                        rc_field_views.insert(op.result?);
                    } else {
                        return None;
                    }
                }
                OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::Drop {
                    root: Root::Cell(c),
                    ..
                } if *c == cell_id => {
                    return None;
                }
                _ => {}
            }
        }
    }
    if views.is_empty() && rc_field_views.is_empty() {
        return None;
    }
    loop {
        let before = views.len() + rc_field_views.len();
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if views.contains(src) => {
                        if let Some(result) = op.result {
                            views.insert(result);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } if views.contains(src) => {
                        if let Some(result) = op.result {
                            views.insert(result);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable,
                    } if views.contains(src) => {
                        if path.as_slice() == [Proj::Deref] {
                            if let Some(result) = op.result {
                                views.insert(result);
                            }
                        } else if !*mutable
                            && transparent_rc_field.is_some_and(|(f_idx, f_ty)| {
                                matches!(
                                    path.as_slice(),
                                    [Proj::Deref, Proj::Field { field, ty }]
                                        if *field == f_idx && *ty == f_ty
                                )
                            })
                        {
                            if let Some(result) = op.result {
                                rc_field_views.insert(result);
                            }
                        }
                    }
                    OpKind::Copy(src) | OpKind::Move(src) if rc_field_views.contains(src) => {
                        if let Some(result) = op.result {
                            rc_field_views.insert(result);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } if rc_field_views.contains(src) => {
                        if let Some(result) = op.result {
                            rc_field_views.insert(result);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    } if rc_field_views.contains(src) && path.as_slice() == [Proj::Deref] => {
                        if let Some(result) = op.result {
                            rc_field_views.insert(result);
                        }
                    }
                    _ => {}
                }
            }
        }
        if views.len() + rc_field_views.len() == before {
            break;
        }
    }
    if views.iter().any(|v| rc_field_views.contains(v)) {
        return None;
    }
    Some((views, rc_field_views))
}

fn scalar_ref_cell_uses_ok(
    func: &Func,
    views: &BTreeSet<ValueId>,
    rc_field_views: &BTreeSet<ValueId>,
    transparent_rc_field: Option<(u32, TypeId)>,
) -> bool {
    for block in &func.blocks {
        if block
            .term
            .uses()
            .iter()
            .any(|u| views.contains(u) || rc_field_views.contains(u))
        {
            return false;
        }
        for op in block.all_ops() {
            let uses_view = op
                .kind
                .uses()
                .iter()
                .any(|u| views.contains(u) || rc_field_views.contains(u));
            if !uses_view {
                continue;
            }
            let allowed = match &op.kind {
                OpKind::Deref(ptr) if views.contains(ptr) => true,
                OpKind::Deref(ptr) if rc_field_views.contains(ptr) => transparent_rc_field
                    .is_some_and(|(_, f_ty)| {
                        op.result.is_some_and(|res| {
                            func.values[res].ty == f_ty
                                && func.values[res].carrier == Carrier::Baseline
                        })
                    }),
                OpKind::StoreThrough { ptr, v }
                    if views.contains(ptr) && !views.contains(v) && !rc_field_views.contains(v) =>
                {
                    true
                }
                OpKind::Copy(src) | OpKind::Move(src)
                    if (views.contains(src) || rc_field_views.contains(src))
                        && op.result.is_some() =>
                {
                    true
                }
                OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } if (views.contains(src) || rc_field_views.contains(src))
                    && op.result.is_some() =>
                {
                    true
                }
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    mutable,
                } if views.contains(src) && op.result.is_some() => {
                    path.as_slice() == [Proj::Deref]
                        || (!*mutable
                            && transparent_rc_field.is_some_and(|(f_idx, f_ty)| {
                                matches!(
                                    path.as_slice(),
                                    [Proj::Deref, Proj::Field { field, ty }]
                                        if *field == f_idx && *ty == f_ty
                                )
                            }))
                }
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    mutable: false,
                } if rc_field_views.contains(src)
                    && path.as_slice() == [Proj::Deref]
                    && op.result.is_some() =>
                {
                    true
                }
                OpKind::Drop {
                    root: Root::Value(ptr),
                    path,
                    glue: crate::jir::semantic::DropGlue::None,
                } if (views.contains(ptr) || rc_field_views.contains(ptr)) && path.is_empty() => {
                    true
                }
                _ => false,
            };
            if !allowed {
                return false;
            }
        }
    }
    true
}

/// Folds `Deref(v)` over pure reborrows (`v = BorrowView { root: Root::Value(p), path: [Proj::Deref], .. }`)
/// with matching pointee type and `Carrier::Baseline` directly to `Deref(p)`, deleting `v`
/// whenever zero remaining uses exist.
fn fold_pure_reborrow_derefs(
    func: &mut Func,
    types: &TypeTable,
    dead_views: &mut BTreeSet<ValueId>,
) {
    let mut reborrows: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for block in &func.blocks {
        for op in &block.plain_ops {
            let Some(res) = op.result else {
                continue;
            };
            if let OpKind::BorrowView {
                root: Root::Value(p),
                path,
                ..
            } = &op.kind
            {
                if path.as_slice() == [Proj::Deref]
                    && func.values[res].carrier == Carrier::Baseline
                    && func.values[*p].carrier == Carrier::Baseline
                {
                    let res_pointee = types.pointee(func.values[res].ty);
                    let p_pointee = types.pointee(func.values[*p].ty);
                    if res_pointee.is_some() && res_pointee == p_pointee {
                        reborrows.insert(res, *p);
                    }
                }
            }
        }
    }
    if reborrows.is_empty() {
        return;
    }
    let mut rewrote = false;
    for block in &mut func.blocks {
        for op in &mut block.plain_ops {
            if let OpKind::Deref(ptr) = &mut op.kind {
                let mut cur = *ptr;
                for _ in 0..8 {
                    let Some(&next) = reborrows.get(&cur) else {
                        break;
                    };
                    if next == cur {
                        break;
                    }
                    cur = next;
                }
                if cur != *ptr {
                    *ptr = cur;
                    rewrote = true;
                }
            }
        }
    }
    if !rewrote {
        return;
    }
    let mut used: BTreeSet<ValueId> = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            op.kind.for_each_use(|u| {
                if reborrows.contains_key(&u) {
                    used.insert(u);
                }
            });
        }
        block.term.for_each_use(|u| {
            if reborrows.contains_key(&u) {
                used.insert(u);
            }
        });
    }
    for block in &mut func.blocks {
        block.plain_ops.retain(|op| {
            if let Some(res) = op.result {
                if reborrows.contains_key(&res) && !used.contains(&res) {
                    dead_views.insert(res);
                    return false;
                }
            }
            true
        });
    }
}

/// Defines a fresh SSA value of type `ty`. The caller owes it exactly one definition site.
fn define(func: &mut Func, ty: TypeId, origin: OriginId) -> ValueId {
    func.values.push(ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin,
    })
}
