//! [`FuncBuilder`] construction helper and RPO [`Dominators`] analysis over JIR-R CFGs.

use mires_object::index_vec::{Idx, IndexVec};
use mires_object::jir::origin::OriginId;
use mires_object::jir::semantic::{ItemId, Signature, TypeId};

use super::{
    BlockTarget, CallLikeThrowingOpKind, Carrier, CellDef, CellId, Func, InvokeOp, Op, OpKind,
    RBlock, RBlockId, RTerm, ThrowingOpKind, ValueId,
};

/// Builds a [`Func`] without hand-rolled ids.
///
/// `new` creates block 0; `param` adds an entry parameter; `block` adds a block; `op` pushes an
/// op that defines a value and returns its id; `effect` pushes one that does not; `terminate`
/// sets a terminator; `finish` returns the `Func`. Nothing here verifies: call [`Func::verify`]
/// on the result.
#[derive(Clone, Debug)]
pub struct FuncBuilder {
    func: Func,
}

impl FuncBuilder {
    /// A function with an empty entry block.
    pub fn new(item: ItemId, sig: Signature) -> Self {
        Self {
            func: Func {
                item,
                sig,
                values: IndexVec::new(),
                cells: IndexVec::new(),
                blocks: IndexVec::from(vec![RBlock {
                    params: Vec::new(),
                    plain_ops: Vec::new(),
                    term: RTerm::Unreachable,
                }]),
            },
        }
    }

    /// The entry block.
    pub const ENTRY: RBlockId = RBlockId(0);

    /// The function built so far, for inspection.
    pub fn func(&self) -> &Func {
        &self.func
    }

    /// Defines a value; the caller is responsible for an op or block parameter binding it.
    pub fn value(&mut self, ty: TypeId, origin: OriginId) -> ValueId {
        self.func.push_value(ty, Carrier::Baseline, origin)
    }

    /// Adds an entry parameter (a block 0 parameter returned by [`Func::params`]).
    pub fn param(&mut self, ty: TypeId, origin: OriginId) -> ValueId {
        let id = self.value(ty, origin);
        self.func.blocks[Self::ENTRY].params.push(id);
        id
    }

    /// Declares a cell.
    pub fn cell(&mut self, ty: TypeId, boxed: bool, origin: OriginId) -> CellId {
        self.func.cells.push(CellDef {
            ty,
            boxed,
            preserve_identity: false,
            origin,
        })
    }

    /// Declares a cell whose backing object or `Uint8Array` identity must be preserved across
    /// `CellStore`s (every `Move` out of this cell is cloned by SSA construction).
    pub fn cell_preserving_identity(
        &mut self,
        ty: TypeId,
        boxed: bool,
        origin: OriginId,
    ) -> CellId {
        self.func.cells.push(CellDef {
            ty,
            boxed,
            preserve_identity: true,
            origin,
        })
    }

    /// Adds an empty block terminated by `Unreachable` until `terminate` replaces that.
    pub fn block(&mut self) -> RBlockId {
        self.func.blocks.push(RBlock {
            params: Vec::new(),
            plain_ops: Vec::new(),
            term: RTerm::Unreachable,
        })
    }

    /// Adds a parameter to `block` (not the entry: use `param` for that).
    pub fn block_param(&mut self, block: RBlockId, ty: TypeId, origin: OriginId) -> ValueId {
        let id = self.value(ty, origin);
        self.func.blocks[block].params.push(id);
        id
    }

    /// Pushes an op that defines a value of type `ty` and returns the value.
    pub fn op(&mut self, block: RBlockId, kind: OpKind, ty: TypeId, origin: OriginId) -> ValueId {
        self.op_with_carrier(block, kind, ty, Carrier::Baseline, origin)
    }

    /// Pushes an op that defines a value of type `ty` with an explicit [`Carrier`].
    pub fn op_with_carrier(
        &mut self,
        block: RBlockId,
        kind: OpKind,
        ty: TypeId,
        carrier: Carrier,
        origin: OriginId,
    ) -> ValueId {
        let result = self.func.push_value(ty, carrier, origin);
        self.func.blocks[block].plain_ops.push(Op {
            result: Some(result),
            origin,
            kind,
        });
        result
    }

    /// Pushes an op that defines no value.
    pub fn effect(&mut self, block: RBlockId, kind: OpKind, origin: OriginId) {
        self.func.blocks[block].plain_ops.push(Op {
            result: None,
            origin,
            kind,
        });
    }

    /// Terminates `block` with an [`RTerm::Invoke`] whose protected call-like op defines a value
    /// of type `ty`.
    ///
    /// Effect-only throwing ops (`Drop`, `Assert`) cannot be passed here; use
    /// [`Self::invoke_effect`] instead:
    ///
    /// ```compile_fail,E0308
    /// use mires_jir_ssa::repr::{
    ///     BlockTarget, FuncBuilder, RAssertMessage, RBlockId, ThrowingOpKind, ValueId,
    /// };
    /// use mires_object::jir::origin::{CallerLocation, OriginId};
    /// use mires_object::jir::semantic::TypeId;
    ///
    /// fn bad(b: &mut FuncBuilder) {
    ///     let _ = b.invoke_op(
    ///         FuncBuilder::ENTRY,
    ///         ThrowingOpKind::Assert {
    ///             cond: ValueId(0),
    ///             expected: true,
    ///             msg: RAssertMessage::NullPointer,
    ///             track_caller: CallerLocation::None,
    ///         },
    ///         TypeId(1),
    ///         OriginId(0),
    ///         BlockTarget::bare(RBlockId(1)),
    ///         BlockTarget::bare(RBlockId(2)),
    ///     );
    /// }
    /// ```
    pub fn invoke_op(
        &mut self,
        block: RBlockId,
        kind: CallLikeThrowingOpKind,
        ty: TypeId,
        origin: OriginId,
        normal: BlockTarget,
        unwind: BlockTarget,
    ) -> ValueId {
        let result = self.value(ty, origin);
        self.terminate(
            block,
            RTerm::Invoke {
                op: Box::new(InvokeOp::call_like(Some(result), origin, kind)),
                normal,
                unwind,
            },
        );
        result
    }

    /// Terminates `block` with an [`RTerm::Invoke`] whose protected op defines no value.
    pub fn invoke_effect(
        &mut self,
        block: RBlockId,
        kind: ThrowingOpKind,
        origin: OriginId,
        normal: BlockTarget,
        unwind: BlockTarget,
    ) {
        self.terminate(
            block,
            RTerm::Invoke {
                op: Box::new(InvokeOp::effect(origin, kind)),
                normal,
                unwind,
            },
        );
    }

    pub fn terminate(&mut self, block: RBlockId, term: RTerm) {
        self.func.blocks[block].term = term;
    }

    pub fn finish(self) -> Func {
        self.func
    }
}

/// Reverse postorder, adjacency lists, and immediate dominators of a [`Func`]'s CFG from block 0.
///
/// Blocks the entry does not reach are absent from `rpo` and have no dominator; `preds` and
/// `succs` are populated for every block `0..func.blocks.len()`.
#[derive(Clone, Debug)]
pub struct Dominators {
    /// Reachable blocks in reverse postorder.
    pub rpo: Vec<RBlockId>,
    /// Immediate dominator of each block by [`RBlockId`]; `None` for the entry and unreachable blocks.
    pub idom: IndexVec<RBlockId, Option<RBlockId>>,
    /// Position of each block in `rpo`; `None` for unreachable blocks.
    pub order: IndexVec<RBlockId, Option<u32>>,
    /// Deduplicated predecessor blocks for each block, in ascending block-id order.
    pub preds: IndexVec<RBlockId, Vec<RBlockId>>,
    /// Deduplicated in-range successor blocks for each block, in terminator order.
    pub succs: IndexVec<RBlockId, Vec<RBlockId>>,
}

impl Dominators {
    /// Bound on the number of dominator-tree passes. A run needs one pass per nesting level of
    /// irreducible loops, so this is never hit on valid CFGs; it keeps a corrupt graph from
    /// spinning forever.
    const MAX_PASSES: usize = 1000;

    /// Cooper, Harvey and Kennedy's iterative algorithm over reverse postorder.
    pub fn of(func: &Func) -> Self {
        let n = func.blocks.len();
        if n == 0 {
            return Self {
                rpo: Vec::new(),
                idom: IndexVec::new(),
                order: IndexVec::new(),
                preds: IndexVec::new(),
                succs: IndexVec::new(),
            };
        }
        if n == 1 {
            let mut has_self_loop = false;
            func.blocks[FuncBuilder::ENTRY]
                .term
                .for_each_succ(|target| {
                    if target == FuncBuilder::ENTRY {
                        has_self_loop = true;
                    }
                });
            let edge = if has_self_loop {
                vec![FuncBuilder::ENTRY]
            } else {
                Vec::new()
            };
            return Self {
                rpo: vec![FuncBuilder::ENTRY],
                idom: IndexVec::from(vec![None]),
                order: IndexVec::from(vec![Some(0)]),
                preds: IndexVec::from(vec![edge.clone()]),
                succs: IndexVec::from(vec![edge]),
            };
        }

        let mut succs: IndexVec<RBlockId, Vec<RBlockId>> = IndexVec::from_elem(Vec::new(), n);
        let mut preds: IndexVec<RBlockId, Vec<RBlockId>> = IndexVec::from_elem(Vec::new(), n);
        for (from, block) in func.blocks.iter_enumerated() {
            block.term.for_each_succ(|target| {
                if target.index() < n && !succs[from].contains(&target) {
                    succs[from].push(target);
                    preds[target].push(from);
                }
            });
        }

        let mut order: IndexVec<RBlockId, Option<u32>> = IndexVec::from_elem(None, n);
        let mut rpo = Vec::with_capacity(n);
        // Iterative postorder walk over the prebuilt successor lists (zero per-frame allocs).
        let mut visited: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, n);
        let mut stack: Vec<(RBlockId, usize)> = Vec::with_capacity(n.min(64));
        visited[FuncBuilder::ENTRY] = true;
        stack.push((FuncBuilder::ENTRY, 0));
        while let Some((block, next)) = stack.last_mut() {
            let b = *block;
            if *next < succs[b].len() {
                let successor = succs[b][*next];
                *next += 1;
                if !visited[successor] {
                    visited[successor] = true;
                    stack.push((successor, 0));
                }
            } else {
                rpo.push(b);
                stack.pop();
            }
        }
        rpo.reverse();
        for (position, &block) in rpo.iter().enumerate() {
            order[block] = Some(position as u32);
        }

        // idom in rpo-position space (`u32::MAX` = undefined).
        const UNDEF: u32 = u32::MAX;
        let mut idom: Vec<u32> = vec![UNDEF; rpo.len()];
        idom[0] = 0;
        let mut passes = 0usize;
        loop {
            let mut changed = false;
            for (position, &block) in rpo.iter().enumerate().skip(1) {
                let mut new_idom = UNDEF;
                for &predecessor in &preds[block] {
                    let Some(p) = order[predecessor] else {
                        continue;
                    };
                    if idom[p as usize] == UNDEF {
                        continue;
                    }
                    new_idom = if new_idom == UNDEF {
                        p
                    } else {
                        Self::intersect_raw(&idom, p, new_idom)
                    };
                }
                if new_idom != UNDEF && idom[position] != new_idom {
                    idom[position] = new_idom;
                    changed = true;
                }
            }
            passes += 1;
            if !changed || passes >= Self::MAX_PASSES {
                break;
            }
        }
        let mut by_block: IndexVec<RBlockId, Option<RBlockId>> = IndexVec::from_elem(None, n);
        for (position, &block) in rpo.iter().enumerate().skip(1) {
            let p = idom[position];
            if p != UNDEF {
                by_block[block] = Some(rpo[p as usize]);
            }
        }
        Self {
            rpo,
            idom: by_block,
            order,
            preds,
            succs,
        }
    }

    #[inline]
    fn intersect_raw(idom: &[u32], mut a: u32, mut b: u32) -> u32 {
        let max_steps = 4 * idom.len() + 8;
        let mut steps = 0usize;
        while a != b {
            if steps >= max_steps {
                return 0;
            }
            steps += 1;
            if a > b {
                let next = idom[a as usize];
                a = if next == u32::MAX { 0 } else { next };
            } else {
                let next = idom[b as usize];
                b = if next == u32::MAX { 0 } else { next };
            }
        }
        a
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "retained for unit tests exercising corrupt idom guard"
        )
    )]
    pub(super) fn intersect(idom: &[Option<u32>], mut a: u32, mut b: u32) -> u32 {
        let max_steps = 4 * idom.len() + 8;
        let mut steps = 0usize;
        while a != b {
            if steps >= max_steps {
                return 0;
            }
            steps += 1;
            if a > b {
                a = idom[a as usize].unwrap_or(0);
            } else {
                b = idom[b as usize].unwrap_or(0);
            }
        }
        a
    }

    /// Whether `a` dominates `b` (reflexively). Unreachable blocks dominate nothing and are
    /// dominated by nothing.
    #[inline]
    pub fn dominates(&self, a: RBlockId, b: RBlockId) -> bool {
        let (Some(oa), Some(mut ob)) = (
            self.order.get(a).copied().flatten(),
            self.order.get(b).copied().flatten(),
        ) else {
            return false;
        };
        if oa == ob || oa == 0 {
            return true;
        }
        let mut current = b;
        // Immediate dominators always strictly precede their children in RPO.
        while ob > oa {
            match self.idom.get(current).copied().flatten() {
                Some(next) if next != current => match self.order.get(next).copied().flatten() {
                    Some(onext) if onext < ob => {
                        current = next;
                        ob = onext;
                    }
                    _ => return false,
                },
                _ => return false,
            }
        }
        current == a
    }

    #[inline]
    pub fn is_reachable(&self, block: RBlockId) -> bool {
        self.order.get(block).copied().flatten().is_some()
    }
}
