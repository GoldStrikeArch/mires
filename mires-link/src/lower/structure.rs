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
use crate::jir::repr::{BlockTarget, Func, FuncStage, RBlockId, RTerm, ValueId, VerifiedFunc};
use crate::jir::types::{TypeKind, TypeTable};

use super::plan::{encode, BlockPayload, EdgeKey, Plan, RScrut, Structured};

/// Structures a verified function under `plan` using default structurizer options.
pub fn structure<S: FuncStage>(
    func: &VerifiedFunc<S>,
    plan: &Plan,
    table: &TypeTable,
) -> Result<Structured, Decline> {
    structure_with_options(func.as_func(), plan, table, &Options::default())
}

/// Structures a raw unverified [`Func`] under `plan` (scratch/test fixtures only).
pub fn structure_raw(func: &Func, plan: &Plan, table: &TypeTable) -> Result<Structured, Decline> {
    structure_with_options(func, plan, table, &Options::default())
}

#[cfg(test)]
pub fn structure_raw_with_dispatch(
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

#[track_caller]
fn decline(detail: String) -> Decline {
    Decline::Lower(LowerDecline::other(OpClass::Region, detail))
}

/// The structurizer's graph: the function's blocks by number, then one split block per switch
/// edge that carries copies.
fn build_cfg<'a>(
    func: &'a Func,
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
        let has_copies = |edge: EdgeKey| {
            plan.copies
                .get(&edge)
                .is_some_and(|copies| !copies.is_empty())
        };
        let (trailing_edge, term) = match &block.term {
            RTerm::Goto(target) => {
                let edge = EdgeKey::goto(block_id);
                (
                    has_copies(edge).then_some(edge),
                    Term::Goto(BlockId(target.block.0)),
                )
            }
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
                // A switch edge with copies goes through a split block. Cases with identical
                // `(target.block, target.args)` share one split block, while parallel edges to
                // the same block with different arguments MUST get distinct split blocks.
                let mut split_of: BTreeMap<(RBlockId, &'a [ValueId]), BlockId> = BTreeMap::new();
                let mut edge_block = |edge_idx: u32,
                                      target: &'a BlockTarget,
                                      splits: &mut Vec<Block<BlockPayload, RScrut>>|
                 -> BlockId {
                    let edge_key = EdgeKey::new(block_id, edge_idx);
                    if !has_copies(edge_key) {
                        return BlockId(target.block.0);
                    }
                    let split_key = (target.block, target.args.as_slice());
                    if let Some(&split) = split_of.get(&split_key) {
                        return split;
                    }
                    let id = BlockId((n + splits.len()) as u32);
                    splits.push(Block {
                        stmts: BlockPayload::EdgeSplit(edge_key),
                        term: Term::Goto(BlockId(target.block.0)),
                    });
                    split_of.insert(split_key, id);
                    id
                };
                let is_bool = table
                    .get(*scrut_ty)
                    .is_some_and(|descriptor| matches!(descriptor.kind, TypeKind::Bool));
                if is_bool {
                    let edge_for = |wanted: u128| -> (u32, &'a BlockTarget) {
                        cases
                            .iter()
                            .enumerate()
                            .find(|(_, case)| case.value == wanted)
                            .map_or((cases.len() as u32, default), |(i, case)| {
                                (i as u32, &case.target)
                            })
                    };
                    let (then_edge, then_target) = edge_for(1);
                    let (else_edge, else_target) = edge_for(0);
                    let then_ = edge_block(then_edge, then_target, &mut splits);
                    let else_ = edge_block(else_edge, else_target, &mut splits);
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
                    for (i, case) in cases.iter().enumerate() {
                        let id = edge_block(i as u32, &case.target, &mut splits);
                        encoded.push((encode(table, *scrut_ty, case.value), id));
                    }
                    let default = edge_block(cases.len() as u32, default, &mut splits);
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
                for (edge_idx, edge) in [normal, unwind].into_iter().enumerate() {
                    let edge_key = EdgeKey::new(block_id, edge_idx as u32);
                    if has_copies(edge_key) {
                        let id = BlockId((n + splits.len()) as u32);
                        splits.push(Block {
                            stmts: BlockPayload::EdgeSplit(edge_key),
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
