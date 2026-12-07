//! IR body splicing: replaces a call site with a remapped callee [`Func`] body.

use crate::jir::repr::{
    BlockTarget, CellId, Func, InvokeOp, Op, OpKind, RBlock, RBlockId, RTerm, ValueId,
};

/// Splices `callee`'s body over the call at logical op index `at` of `func.blocks[block]`.
///
/// The call's block keeps the ops before the call and jumps into the mapped callee entry with
/// the call's arguments; the ops after the call and the old terminator move to a fresh
/// continuation block, whose parameter is the call's result value; every callee `Return`
/// becomes an edge into it. Callee values, cells and blocks are appended with their ids offset;
/// spliced definitions retain the provider origins imported into the caller's metadata.
pub(super) fn splice(func: &mut Func, block_id: RBlockId, at: usize, callee: &Func) {
    let value_offset = func.values.len() as u32;
    let cell_offset = func.cells.len() as u32;
    let block_offset = func.blocks.len() as u32;
    let continuation = RBlockId(block_offset + callee.blocks.len() as u32);

    let is_invoke_site = func.blocks[block_id].is_invoke_op(at);
    let call = func.blocks[block_id]
        .op(at)
        .expect("splice is only called on a valid collected call site")
        .clone();
    let OpKind::Call { args, .. } = &call.kind else {
        unreachable!("splice is only called on a collected call site");
    };
    let call_args = args.clone();
    for def in &callee.values {
        func.values.push(*def);
    }
    for cell in &callee.cells {
        func.cells.push(*cell);
    }

    let map_value = |v: ValueId| ValueId(v.0 + value_offset);
    let map_cell = |c: CellId| CellId(c.0 + cell_offset);
    let map_block = |b: RBlockId| RBlockId(b.0 + block_offset);
    let remap_op = |op: &Op| -> Op {
        let mut kind = op.kind.clone();
        kind.visit_values_mut(|v| *v = map_value(*v));
        kind.visit_cells_mut(|c| *c = map_cell(*c));
        Op {
            result: op.result.map(map_value),
            origin: op.origin,
            kind,
        }
    };

    let remap_invoke = |op: &InvokeOp| -> InvokeOp {
        let mut cloned = op.clone();
        if let Some(res) = cloned.result_mut() {
            *res = map_value(*res);
        }
        cloned.visit_values_mut(|v| *v = map_value(*v));
        cloned.visit_cells_mut(|c| *c = map_cell(*c));
        cloned
    };

    // The callee's blocks, remapped, with every `Return` turned into the continuation edge.
    let returns_value = call.result.is_some();
    for source in &callee.blocks {
        let plain_ops: Vec<Op> = source.plain_ops.iter().map(remap_op).collect();
        let term = match &source.term {
            RTerm::Return(v) => {
                let args = match (returns_value, v) {
                    (true, Some(v)) => vec![map_value(*v)],
                    // An unused result: the callee's value is dropped on the edge.
                    _ => Vec::new(),
                };
                RTerm::Goto(BlockTarget::new(continuation, args))
            }
            RTerm::Invoke { op, normal, unwind } => RTerm::Invoke {
                op: Box::new(remap_invoke(op)),
                normal: BlockTarget::new(
                    map_block(normal.block),
                    normal.args.iter().copied().map(map_value).collect(),
                ),
                unwind: BlockTarget::new(
                    map_block(unwind.block),
                    unwind.args.iter().copied().map(map_value).collect(),
                ),
            },
            other => {
                let mut term = other.clone();
                term.visit_values_mut(|v| *v = map_value(*v));
                term.targets_mut(|b| *b = map_block(*b));
                term
            }
        };
        func.blocks.push(RBlock {
            params: source.params.iter().copied().map(map_value).collect(),
            plain_ops,
            term,
        });
    }

    // The continuation: the rest of the split block, parameterized on the call's result.
    let (rest, cont_term, invoke_unwind) = if is_invoke_site {
        let old_term = std::mem::replace(
            &mut func.blocks[block_id].term,
            RTerm::Goto(BlockTarget::new(map_block(RBlockId(0)), call_args)),
        );
        let RTerm::Invoke { normal, unwind, .. } = old_term else {
            unreachable!("is_invoke_site requires RTerm::Invoke");
        };
        (Vec::new(), RTerm::Goto(normal), Some(unwind))
    } else {
        let rest = func.blocks[block_id].plain_ops.split_off(at + 1);
        func.blocks[block_id].plain_ops.pop();
        let old_term = std::mem::replace(
            &mut func.blocks[block_id].term,
            RTerm::Goto(BlockTarget::new(map_block(RBlockId(0)), call_args)),
        );
        (rest, old_term, None)
    };
    func.blocks.push(RBlock {
        params: call.result.into_iter().collect(),
        plain_ops: rest,
        term: cont_term,
    });
    // When splicing a callee at an `RTerm::Invoke` site, redirect any potentially-throwing op
    // inside the spliced callee blocks to the caller's original `unwind` cleanup edge.
    if let Some(unwind) = invoke_unwind {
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
    } else {
        // Non-Invoke call site: any no-op `Invoke` admitted under speed mode unwinds straight out
        // of the caller, so move its protected op into `plain_ops` and lower to `Goto(normal)`.
        for idx in (block_offset as usize)..func.blocks.len() {
            let cur_id = RBlockId(idx as u32);
            if cur_id == continuation {
                continue;
            }
            let cur_block = &mut func.blocks[cur_id];
            if matches!(cur_block.term, RTerm::Invoke { .. }) {
                let RTerm::Invoke { op, normal, .. } =
                    std::mem::replace(&mut cur_block.term, RTerm::Unreachable)
                else {
                    unreachable!("checked Invoke above");
                };
                cur_block.plain_ops.push(op.into_op());
                cur_block.term = RTerm::Goto(normal);
            }
        }
    }
}
