//! IR body splicing: replaces a call site with a remapped callee [`Func`] body.

use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Func, InvokeOp, Op, OpKind, RBlock, RBlockId, RTerm, ValueId,
};
use crate::jir::semantic::{CastKind, TypeId};
use crate::jir::types::{TypeKind, TypeTable};

/// Whether a baseline `TypeKind::Dynamic` data pointer extracted by CHA/PIC (`OpKind::Deref(fat)`)
/// can be bridged directly via zero-cost `CastKind::Subtype` into a concrete callee's sized
/// non-ZST reference/raw-pointer receiver parameter.
fn dyn_receiver_bridge_compatible(table: &TypeTable, arg_ty: TypeId, param_ty: TypeId) -> bool {
    let arg_peeled = table.peeled(arg_ty);
    if !matches!(
        table.get(arg_peeled).map(|d| &d.kind),
        Some(TypeKind::Dynamic { .. })
    ) {
        return false;
    }
    let param_peeled = table.peeled(param_ty);
    match table.get(param_peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => table
            .get(table.peeled(*pointee))
            .is_some_and(|d| d.layout.is_sized() && !d.layout.is_zst()),
        _ => false,
    }
}

/// Checks the caller/callee boundary invariants that [`splice_owned`] introduces:
/// argument/parameter count, types, and carriers on the entry edge, and return value presence,
/// types, and carriers on every callee `Return` edge into the continuation block.
pub(super) fn splice_boundary_compatible(
    caller: &Func,
    block_id: RBlockId,
    at: usize,
    callee: &Func,
    table: &TypeTable,
) -> bool {
    if callee.blocks.is_empty() {
        return false;
    }
    let Some(block) = caller.blocks.get(block_id) else {
        return false;
    };
    let Some(call_op) = block.op(at) else {
        return false;
    };
    let OpKind::Call { args, .. } = &call_op.kind else {
        return false;
    };
    let params = callee.params();
    if args.len() != params.len() {
        return false;
    }
    for (idx, (&arg, &param)) in args.iter().zip(params.iter()).enumerate() {
        let (Some(arg_def), Some(param_def)) = (caller.values.get(arg), callee.values.get(param))
        else {
            return false;
        };
        if arg_def.carrier != param_def.carrier {
            return false;
        }
        if arg_def.ty != param_def.ty {
            let bridged = idx == 0
                && arg_def.carrier == Carrier::Baseline
                && dyn_receiver_bridge_compatible(table, arg_def.ty, param_def.ty);
            if !bridged {
                return false;
            }
        }
    }
    if let Some(call_res) = call_op.result {
        let Some(res_def) = caller.values.get(call_res) else {
            return false;
        };
        for callee_block in &callee.blocks {
            if let RTerm::Return(ret_opt) = callee_block.term {
                let Some(ret_v) = ret_opt else {
                    return false;
                };
                let Some(ret_def) = callee.values.get(ret_v) else {
                    return false;
                };
                if ret_def.ty != res_def.ty || ret_def.carrier != res_def.carrier {
                    return false;
                }
            }
        }
    }
    true
}

/// Splices a borrowed `callee` body over the call at logical op index `at` of
/// `func.blocks[block_id]`.
pub(super) fn splice(func: &mut Func, block_id: RBlockId, at: usize, callee: &Func) {
    splice_owned(func, block_id, at, callee.clone());
}

/// Splices an owned `callee` body over the call at logical op index `at` of
/// `func.blocks[block_id]`, remapping callee blocks, ops, and operands in place without cloning.
///
/// The call's block keeps the ops before the call and jumps into the mapped callee entry with
/// the call's arguments; the ops after the call and the old terminator move to a fresh
/// continuation block, whose parameter is the call's result value; every callee `Return`
/// becomes an edge into it. Callee values, cells and blocks are appended with their ids offset;
/// spliced definitions retain the provider origins imported into the caller's metadata.
pub(super) fn splice_owned(func: &mut Func, block_id: RBlockId, at: usize, callee: Func) {
    let value_offset = func.values.len() as u32;
    let cell_offset = func.cells.len() as u32;
    let block_offset = func.blocks.len() as u32;
    let continuation = RBlockId(block_offset + callee.blocks.len() as u32);

    let is_invoke_site = func.blocks[block_id].is_invoke_op(at);
    let call_op_ref = func.blocks[block_id]
        .op(at)
        .expect("splice is only called on a valid collected call site");
    let call_result = call_op_ref.result;
    let call_origin = call_op_ref.origin;
    let returns_value = call_result.is_some();
    let callee_param0_ty = callee
        .params()
        .first()
        .and_then(|p| callee.values.get(*p))
        .map(|d| d.ty);

    func.values.reserve(callee.values.len());
    for def in &callee.values {
        func.values.push(*def);
    }
    func.cells.reserve(callee.cells.len());
    for cell in &callee.cells {
        func.cells.push(*cell);
    }

    let map_value = |v: ValueId| ValueId(v.0 + value_offset);
    let map_cell = |c: CellId| CellId(c.0 + cell_offset);
    let map_block = |b: RBlockId| RBlockId(b.0 + block_offset);
    let remap_cells = cell_offset != 0 && !callee.cells.is_empty();
    let mut needs_invoke_redirect = false;

    // The callee's blocks, remapped in place, with every `Return` turned into the continuation edge.
    func.blocks.reserve(callee.blocks.len() + 1);
    for mut source in callee.blocks.into_iter() {
        for p in &mut source.params {
            *p = map_value(*p);
        }
        for op in &mut source.plain_ops {
            if let Some(res) = &mut op.result {
                *res = map_value(*res);
            }
            op.kind.visit_values_mut(|v| *v = map_value(*v));
            if remap_cells {
                op.kind.visit_cells_mut(|c| *c = map_cell(*c));
            }
            if is_invoke_site
                && !needs_invoke_redirect
                && matches!(
                    op.kind,
                    OpKind::Call { .. }
                        | OpKind::Drop {
                            glue: crate::jir::semantic::DropGlue::Direct(_)
                                | crate::jir::semantic::DropGlue::Dynamic,
                            ..
                        }
                        | OpKind::Host { .. }
                        | OpKind::Intrinsic { .. }
                )
            {
                needs_invoke_redirect = true;
            }
        }
        source.term = match source.term {
            RTerm::Return(v) => {
                let args = match (returns_value, v) {
                    (true, Some(v)) => vec![map_value(v)],
                    // An unused result: the callee's value is dropped on the edge.
                    _ => Vec::new(),
                };
                RTerm::Goto(BlockTarget::new(continuation, args))
            }
            RTerm::Invoke {
                mut op,
                mut normal,
                mut unwind,
            } => {
                if let Some(res) = op.result_mut() {
                    *res = map_value(*res);
                }
                op.visit_values_mut(|v| *v = map_value(*v));
                if remap_cells {
                    op.visit_cells_mut(|c| *c = map_cell(*c));
                }
                normal.block = map_block(normal.block);
                for a in &mut normal.args {
                    *a = map_value(*a);
                }
                if is_invoke_site {
                    needs_invoke_redirect = true;
                    unwind.block = map_block(unwind.block);
                    for a in &mut unwind.args {
                        *a = map_value(*a);
                    }
                    RTerm::Invoke { op, normal, unwind }
                } else {
                    // Non-Invoke call site: any no-op `Invoke` admitted under speed mode unwinds
                    // straight out of the caller, so move its protected op into `plain_ops` and
                    // lower to `Goto(normal)`.
                    source.plain_ops.push(op.into_op());
                    RTerm::Goto(normal)
                }
            }
            mut other => {
                if is_invoke_site && matches!(other, RTerm::Throw(None)) {
                    needs_invoke_redirect = true;
                }
                other.visit_values_mut(|v| *v = map_value(*v));
                other.targets_mut(|b| *b = map_block(*b));
                other
            }
        };
        func.blocks.push(source);
    }

    // The continuation: the rest of the split block, parameterized on the call's result.
    let (rest, cont_term, invoke_unwind) = if is_invoke_site {
        let old_term = std::mem::replace(&mut func.blocks[block_id].term, RTerm::Unreachable);
        let RTerm::Invoke { op, normal, unwind } = old_term else {
            unreachable!("is_invoke_site requires RTerm::Invoke");
        };
        let OpKind::Call { mut args, .. } = op.into_op().kind else {
            unreachable!("splice is only called on a collected call site");
        };
        if let (Some(&arg0), Some(param0_ty)) = (args.first(), callee_param0_ty) {
            let arg0_ty = func.values[arg0].ty;
            if arg0_ty != param0_ty {
                let bridged = func.push_value(param0_ty, Carrier::Baseline, call_origin);
                func.blocks[block_id].plain_ops.push(Op {
                    result: Some(bridged),
                    origin: call_origin,
                    kind: OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: arg0,
                        from: arg0_ty,
                        to: param0_ty,
                    },
                });
                args[0] = bridged;
            }
        }
        func.blocks[block_id].term = RTerm::Goto(BlockTarget::new(map_block(RBlockId(0)), args));
        (Vec::new(), RTerm::Goto(normal), Some(unwind))
    } else {
        let rest = func.blocks[block_id].plain_ops.split_off(at + 1);
        let call_op = func.blocks[block_id]
            .plain_ops
            .pop()
            .expect("splice is only called on a valid collected call site");
        let OpKind::Call { mut args, .. } = call_op.kind else {
            unreachable!("splice is only called on a collected call site");
        };
        if let (Some(&arg0), Some(param0_ty)) = (args.first(), callee_param0_ty) {
            let arg0_ty = func.values[arg0].ty;
            if arg0_ty != param0_ty {
                let bridged = func.push_value(param0_ty, Carrier::Baseline, call_origin);
                func.blocks[block_id].plain_ops.push(Op {
                    result: Some(bridged),
                    origin: call_origin,
                    kind: OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: arg0,
                        from: arg0_ty,
                        to: param0_ty,
                    },
                });
                args[0] = bridged;
            }
        }
        let old_term = std::mem::replace(
            &mut func.blocks[block_id].term,
            RTerm::Goto(BlockTarget::new(map_block(RBlockId(0)), args)),
        );
        (rest, old_term, None)
    };
    func.blocks.push(RBlock {
        params: call_result.into_iter().collect(),
        plain_ops: rest,
        term: cont_term,
    });
    // When splicing a callee at an `RTerm::Invoke` site, redirect any potentially-throwing op
    // inside the spliced callee blocks to the caller's original `unwind` cleanup edge.
    if let Some(unwind) = invoke_unwind {
        if !needs_invoke_redirect {
            return;
        }
        let mut idx = block_offset as usize;
        while idx < func.blocks.len() {
            let cur_id = RBlockId(idx as u32);
            if cur_id == continuation {
                idx += 1;
                continue;
            }
            let throwing_pos = func.blocks[cur_id].plain_ops.iter().position(|op| {
                matches!(
                    op.kind,
                    OpKind::Call { .. }
                        | OpKind::Drop {
                            glue: crate::jir::semantic::DropGlue::Direct(_)
                                | crate::jir::semantic::DropGlue::Dynamic,
                            ..
                        }
                        | OpKind::Host { .. }
                        | OpKind::Intrinsic { .. }
                )
            });
            if let Some(pos) = throwing_pos {
                let fresh_next = func.blocks.next_idx();
                let cur_block = &mut func.blocks[cur_id];
                let tail_ops = cur_block.plain_ops.split_off(pos + 1);
                let throwing_op = cur_block
                    .plain_ops
                    .pop()
                    .expect("throwing_pos is inside plain_ops");
                let invoke_op =
                    InvokeOp::try_from_op(throwing_op).expect("throwing_pos matched a throwing op");
                let tail_term = std::mem::replace(
                    &mut cur_block.term,
                    RTerm::Invoke {
                        op: Box::new(invoke_op),
                        normal: BlockTarget::bare(fresh_next),
                        unwind: unwind.clone(),
                    },
                );
                func.blocks.push(RBlock {
                    params: Vec::new(),
                    plain_ops: tail_ops,
                    term: tail_term,
                });
                idx += 1;
                continue;
            }
            match &mut func.blocks[cur_id].term {
                RTerm::Invoke {
                    unwind: inner_unwind,
                    ..
                } => {
                    *inner_unwind = unwind.clone();
                }
                RTerm::Throw(None) => {
                    func.blocks[cur_id].term = RTerm::Goto(unwind.clone());
                }
                _ => {}
            }
            idx += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::origin::{CallerLocation, OriginId};
    use crate::jir::repr::{Carrier, FuncBuilder, RCallee};
    use crate::jir::semantic::{
        AbiSignature, CallSemantic, DefinitionId, InlineHint, ItemId, Signature, TypeId,
    };

    fn test_item(local_hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash,
            },
            instantiation: 0,
        }
    }

    fn test_sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments,
            result,
        }
    }

    fn caller_calling(
        arg_ty: TypeId,
        arg_carrier: Carrier,
        res_ty: Option<(TypeId, Carrier)>,
    ) -> Func {
        let out_ty = res_ty.map_or(TypeId(99), |(ty, _)| ty);
        let mut b = FuncBuilder::new(test_item(1), test_sig(vec![arg_ty], out_ty));
        let p = b.param(arg_ty, OriginId(0));
        let call_kind = OpKind::Call {
            callee: RCallee::Nop,
            args: vec![p],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        };
        if let Some((ty, _)) = res_ty {
            let r = b.op(FuncBuilder::ENTRY, call_kind, ty, OriginId(0));
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        } else {
            b.effect(FuncBuilder::ENTRY, call_kind, OriginId(0));
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        }
        let mut func = b.finish();
        func.values[p].carrier = arg_carrier;
        if let Some((_, c)) = res_ty {
            let res_v = func.blocks[FuncBuilder::ENTRY].plain_ops[0]
                .result
                .expect("call has result");
            func.values[res_v].carrier = c;
        }
        func
    }

    fn callee_returning(
        param_tys: &[(TypeId, Carrier)],
        ret_ty: Option<(TypeId, Carrier)>,
    ) -> Func {
        let out_ty = ret_ty.map_or(TypeId(99), |(ty, _)| ty);
        let mut b = FuncBuilder::new(
            test_item(2),
            test_sig(param_tys.iter().map(|&(ty, _)| ty).collect(), out_ty),
        );
        let mut params = Vec::new();
        for &(ty, _) in param_tys {
            params.push(b.param(ty, OriginId(0)));
        }
        let ret_val = ret_ty.map(|(ty, _)| {
            if let Some(&p0) = params.first() {
                b.op(FuncBuilder::ENTRY, OpKind::Copy(p0), ty, OriginId(0))
            } else {
                b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(crate::jir::semantic::ConstTree::Unit),
                    ty,
                    OriginId(0),
                )
            }
        });
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(ret_val));
        let mut func = b.finish();
        for (&p, &(_, c)) in params.iter().zip(param_tys.iter()) {
            func.values[p].carrier = c;
        }
        if let (Some(rv), Some((_, c))) = (ret_val, ret_ty) {
            func.values[rv].carrier = c;
        }
        func
    }

    #[test]
    fn boundary_check_rejects_arity_type_carrier_and_return_mismatches() {
        let empty = TypeTable::new();
        let t1 = TypeId(1);
        let t2 = TypeId(2);
        let caller = caller_calling(t1, Carrier::Baseline, Some((t1, Carrier::Baseline)));
        let good = callee_returning(&[(t1, Carrier::Baseline)], Some((t1, Carrier::Baseline)));
        assert!(splice_boundary_compatible(
            &caller,
            FuncBuilder::ENTRY,
            0,
            &good,
            &empty
        ));

        // Argument count mismatch.
        let wrong_arity = callee_returning(&[], Some((t1, Carrier::Baseline)));
        assert!(!splice_boundary_compatible(
            &caller,
            FuncBuilder::ENTRY,
            0,
            &wrong_arity,
            &empty
        ));

        // Argument type mismatch.
        let wrong_arg_ty =
            callee_returning(&[(t2, Carrier::Baseline)], Some((t1, Carrier::Baseline)));
        assert!(!splice_boundary_compatible(
            &caller,
            FuncBuilder::ENTRY,
            0,
            &wrong_arg_ty,
            &empty
        ));

        // Argument carrier mismatch.
        let wrong_arg_carrier =
            callee_returning(&[(t1, Carrier::FmtKernel)], Some((t1, Carrier::Baseline)));
        assert!(!splice_boundary_compatible(
            &caller,
            FuncBuilder::ENTRY,
            0,
            &wrong_arg_carrier,
            &empty
        ));

        // Missing callee return value when caller expects a result.
        let missing_ret = callee_returning(&[(t1, Carrier::Baseline)], None);
        assert!(!splice_boundary_compatible(
            &caller,
            FuncBuilder::ENTRY,
            0,
            &missing_ret,
            &empty
        ));

        // Return type mismatch.
        let wrong_ret_ty =
            callee_returning(&[(t1, Carrier::Baseline)], Some((t2, Carrier::Baseline)));
        assert!(!splice_boundary_compatible(
            &caller,
            FuncBuilder::ENTRY,
            0,
            &wrong_ret_ty,
            &empty
        ));

        // Return carrier mismatch.
        let wrong_ret_carrier =
            callee_returning(&[(t1, Carrier::Baseline)], Some((t1, Carrier::FmtKernel)));
        assert!(!splice_boundary_compatible(
            &caller,
            FuncBuilder::ENTRY,
            0,
            &wrong_ret_carrier,
            &empty
        ));

        // Void call discarding callee's return value is valid.
        let void_caller = caller_calling(t1, Carrier::Baseline, None);
        assert!(splice_boundary_compatible(
            &void_caller,
            FuncBuilder::ENTRY,
            0,
            &good,
            &empty
        ));
    }
}
