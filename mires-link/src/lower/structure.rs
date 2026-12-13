//! The JIR-R function as a control flow graph the structurizer can read.
//!
//! Every block of the function contributes one structurizer block whose payload lists its ops
//! and whose terminator is the JIR-R one: a `Goto`, a `Cond` for a switch on `bool` (MIR lists
//! the `false` arm as value 0 and JavaScript's `switch` would compare it with `===`), a `Switch`
//! with sign-biased case values (`plan::encode`), a `Return`, an `Unreachable`, or a `Throw`.
//! Blocks the entry does not reach (cleanup blocks among them) are dropped by the structurizer.
//!
//! # Edge copies
//!
//! A block argument list is a run of assignments (`Plan::copies`) that has to run on its edge.
//! A `Goto` block carries its own edge, so its copies run at the end of its payload. A switch
//! edge with copies gets a block of its own — no ops, the edge, a `Goto` to the target — which
//! is exactly the critical-edge split out-of-SSA needs, done in the structurizer's graph rather
//! than the function's.
//!
//! # Fallback
//!
//! `structurizer::structure` handles deep nesting internally by falling back to a flat dispatch
//! loop without rebuilding the CFG; any remaining error is a `Decline` (never a panic).

#![allow(
    dead_code,
    reason = "structure module exposes diagnostic helpers consumed by unit tests"
)]

use std::collections::BTreeMap;

use structurizer::{Block, BlockId, Cfg, Options, Term};

use crate::jir::decline::{Decline, LowerDecline, OpClass};
use crate::jir::repr::{Func, RBlockId, RTerm};
use crate::jir::types::{TypeKind, TypeTable};

use super::plan::{encode, BlockPayload, Plan, RScrut, Structured};

/// Structures `func` under `plan` using default structurizer options.
pub fn structure(func: &Func, plan: &Plan, table: &TypeTable) -> Result<Structured, Decline> {
    structure_with_options(func, plan, table, &Options::default())
}

#[cfg(test)]
pub fn structure_with_dispatch(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    force_dispatch: bool,
) -> Result<Structured, Decline> {
    let options = Options {
        force_dispatch,
        ..Options::default()
    };
    structure_with_options(func, plan, table, &options)
}

fn structure_with_options(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    options: &Options,
) -> Result<Structured, Decline> {
    let cfg = build_cfg(func, plan, table)?;
    structurizer::structure(cfg, options)
        .map(|structured| Structured {
            region: structured.region,
            stats: structured.stats,
        })
        .map_err(|err| decline(format!("structurizer: {err}")))
}

fn decline(detail: String) -> Decline {
    Decline::Lower(LowerDecline::Other {
        op: OpClass::Region,
        detail,
    })
}

/// The structurizer's graph: the function's blocks by number, then one split block per switch
/// edge that carries copies.
fn build_cfg(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
) -> Result<Cfg<BlockPayload, RScrut>, Decline> {
    let n = func.blocks.len();
    if n == 0 {
        return Err(decline("function has no blocks".to_owned()));
    }
    let mut blocks: Vec<Block<BlockPayload, RScrut>> = Vec::with_capacity(n);
    let mut splits: Vec<Block<BlockPayload, RScrut>> = Vec::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        let has_copies = |target: RBlockId| {
            plan.copies
                .get(&(block_id, target))
                .is_some_and(|copies| !copies.is_empty())
        };
        let (trailing_edge, term) = match &block.term {
            RTerm::Goto(target) => (
                has_copies(target.block).then_some(target.block),
                Term::Goto(BlockId(target.block.0)),
            ),
            RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } => {
                let scrutinee = plan
                    .scrutinees
                    .get(&block_id)
                    .copied()
                    .unwrap_or(RScrut::Value {
                        value: *scrut,
                        ty: *scrut_ty,
                        tag_enum: None,
                    });
                // A switch edge with copies goes through a split block; the same target from
                // several cases shares one.
                let mut split_of: BTreeMap<RBlockId, BlockId> = BTreeMap::new();
                let mut edge_block =
                    |target: RBlockId, splits: &mut Vec<Block<BlockPayload, RScrut>>| -> BlockId {
                        if !has_copies(target) {
                            return BlockId(target.0);
                        }
                        if let Some(&split) = split_of.get(&target) {
                            return split;
                        }
                        let id = BlockId((n + splits.len()) as u32);
                        splits.push(Block {
                            stmts: BlockPayload::EdgeSplit {
                                from: block_id,
                                to: target,
                            },
                            term: Term::Goto(BlockId(target.0)),
                        });
                        split_of.insert(target, id);
                        id
                    };
                let is_bool = table
                    .get(*scrut_ty)
                    .is_some_and(|descriptor| matches!(descriptor.kind, TypeKind::Bool));
                if is_bool {
                    let target_for = |wanted: u128| {
                        cases
                            .iter()
                            .find(|case| case.value == wanted)
                            .map_or(default.block, |case| case.target.block)
                    };
                    let then_ = edge_block(target_for(1), &mut splits);
                    let else_ = edge_block(target_for(0), &mut splits);
                    (
                        None,
                        Term::Cond {
                            on: scrutinee,
                            then_,
                            else_,
                        },
                    )
                } else {
                    let mut encoded = Vec::with_capacity(cases.len());
                    for case in cases {
                        let id = edge_block(case.target.block, &mut splits);
                        encoded.push((encode(table, *scrut_ty, case.value), id));
                    }
                    let default = edge_block(default.block, &mut splits);
                    (
                        None,
                        Term::Switch {
                            on: scrutinee,
                            cases: encoded,
                            default,
                        },
                    )
                }
            }
            RTerm::Invoke { normal, unwind, .. } => {
                let mut targets = Vec::with_capacity(2);
                for edge in [normal, unwind] {
                    if has_copies(edge.block) {
                        let id = BlockId((n + splits.len()) as u32);
                        splits.push(Block {
                            stmts: BlockPayload::EdgeSplit {
                                from: block_id,
                                to: edge.block,
                            },
                            term: Term::Goto(BlockId(edge.block.0)),
                        });
                        targets.push(id);
                    } else {
                        targets.push(BlockId(edge.block.0));
                    }
                }
                (
                    None,
                    Term::Cond {
                        on: RScrut::Invoke(block_id),
                        then_: targets[0],
                        else_: targets[1],
                    },
                )
            }
            RTerm::Return(_) => (None, Term::Return),
            RTerm::Unreachable => (None, Term::Unreachable),
            RTerm::Throw(_) => (None, Term::Throw),
        };
        blocks.push(Block {
            stmts: BlockPayload::Block {
                id: block_id,
                op_count: block.op_count() as u32,
                trailing_edge,
            },
            term,
        });
    }
    blocks.extend(splits);
    Ok(Cfg {
        blocks,
        entry: BlockId(0),
    })
}
