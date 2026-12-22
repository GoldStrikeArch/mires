//! Iterative CFG reachability and Tarjan SCC cycle detection for [`super::ThinSummary`].

use crate::jir::semantic::{BlockId, FnBody, Terminator, Unwind};

pub(super) struct CfgReach {
    pub(super) reachable: Vec<BlockId>,
    pub(super) in_loop: Vec<bool>,
}

enum SmallSuccs {
    Inline { buf: [BlockId; 3], len: u8 },
    Heap(Vec<BlockId>),
}

impl SmallSuccs {
    fn of(terminator: &Terminator) -> Self {
        let mut buf = [BlockId(0); 3];
        let mut len = 0usize;
        let mut push = |block: BlockId| {
            buf[len] = block;
            len += 1;
        };
        match terminator {
            Terminator::Goto(target)
            | Terminator::FalseEdge { real: target, .. }
            | Terminator::FalseUnwind { real: target, .. } => push(*target),
            Terminator::Switch {
                targets, otherwise, ..
            } => {
                if targets.len() <= 2 {
                    for &(_, target) in targets {
                        push(target);
                    }
                    push(*otherwise);
                } else {
                    let mut out = Vec::with_capacity(targets.len() + 1);
                    out.extend(targets.iter().map(|&(_, target)| target));
                    out.push(*otherwise);
                    return Self::Heap(out);
                }
            }
            Terminator::Call(call) => {
                if let Some(target) = call.target {
                    push(target);
                }
                if let Unwind::Cleanup(block) = call.unwind {
                    push(block);
                }
            }
            Terminator::Drop {
                target,
                unwind,
                async_drop,
                ..
            } => {
                push(*target);
                if let Some(block) = *async_drop {
                    push(block);
                }
                if let Unwind::Cleanup(block) = *unwind {
                    push(block);
                }
            }
            Terminator::Assert { target, unwind, .. } => {
                push(*target);
                if let Unwind::Cleanup(block) = *unwind {
                    push(block);
                }
            }
            Terminator::Return
            | Terminator::Unreachable
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_) => {}
        }
        Self::Inline {
            buf,
            len: len as u8,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[BlockId] {
        match self {
            Self::Inline { buf, len } => &buf[..usize::from(*len)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

/// Iterative Tarjan SCC over real runtime CFG edges from `BlockId(0)`.
///
/// Discovers all reachable blocks and marks every block on any natural loop or irreducible cycle
/// in O(|V| + |E|) without recursion, invariant under block renumbering and dead blocks.
pub(super) fn analyze_cfg(func: &FnBody) -> CfgReach {
    let n = func.blocks.len();
    if n == 0 {
        return CfgReach {
            reachable: Vec::new(),
            in_loop: Vec::new(),
        };
    }
    if n == 1 {
        let succs = SmallSuccs::of(&func.blocks[BlockId(0)].terminator);
        let self_loop = succs.as_slice().contains(&BlockId(0));
        return CfgReach {
            reachable: vec![BlockId(0)],
            in_loop: vec![self_loop],
        };
    }

    let mut index = vec![0u32; n];
    let mut lowlink = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut in_loop = vec![false; n];
    let mut tarjan_stack: Vec<u32> = Vec::with_capacity(n.min(64));
    let mut dfs_stack: Vec<(u32, SmallSuccs, usize)> = Vec::with_capacity(n.min(64));
    let mut reachable = Vec::with_capacity(n);
    let mut next_index = 1u32;

    index[0] = next_index;
    lowlink[0] = next_index;
    next_index += 1;
    tarjan_stack.push(0);
    on_stack[0] = true;
    reachable.push(BlockId(0));
    dfs_stack.push((0, SmallSuccs::of(&func.blocks[BlockId(0)].terminator), 0));

    while let Some((v_ref, succs, edge_idx)) = dfs_stack.last_mut() {
        let v = *v_ref;
        let slice = succs.as_slice();
        if *edge_idx < slice.len() {
            let w_block = slice[*edge_idx];
            *edge_idx += 1;
            let w = w_block.0 as usize;
            if w >= n {
                continue;
            }
            if w == v as usize {
                in_loop[w] = true;
            }
            if index[w] == 0 {
                index[w] = next_index;
                lowlink[w] = next_index;
                next_index += 1;
                tarjan_stack.push(w as u32);
                on_stack[w] = true;
                reachable.push(w_block);
                dfs_stack.push((
                    w as u32,
                    SmallSuccs::of(&func.blocks[w_block].terminator),
                    0,
                ));
            } else if on_stack[w] {
                let target_idx = index[w];
                let slot = &mut lowlink[v as usize];
                if target_idx < *slot {
                    *slot = target_idx;
                }
            }
        } else {
            dfs_stack.pop();
            if lowlink[v as usize] == index[v as usize] {
                let pos = tarjan_stack
                    .iter()
                    .rposition(|&node| node == v)
                    .expect("invariant: Tarjan SCC root must be present on stack");
                let multi = tarjan_stack.len() - pos > 1;
                for node in tarjan_stack.drain(pos..) {
                    on_stack[node as usize] = false;
                    if multi {
                        in_loop[node as usize] = true;
                    }
                }
            }
            if let Some(&(parent, _, _)) = dfs_stack.last() {
                let child_low = lowlink[v as usize];
                let parent_low = &mut lowlink[parent as usize];
                if child_low < *parent_low {
                    *parent_low = child_low;
                }
            }
        }
    }

    CfgReach { reachable, in_loop }
}
