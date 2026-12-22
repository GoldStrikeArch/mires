//! Type-safe callee-to-caller ID remapping and block grafting for SSA inlining passes.
//!
//! Callee IDs are wrapped in [`Callee<I>`] so callee [`ValueId`], [`CellId`], and [`RBlockId`]
//! indices can never be mixed with caller IDs at compile time. Every lookup goes through a checked
//! [`CalleeMap<I>`] returning [`Result<I, UnmappedCalleeId>`] rather than defaulting to `0` (e.g.
//! `vec![ValueId(0); n]`), ensuring unmapped callee IDs fail loudly instead of silently aliasing
//! caller `v0`/`c0`/`bb0`.

use std::fmt;

use mires_jir_ssa::repr::{
    BlockTarget, CellId, Func, InvokeOp, Op, OpKind, RBlock, RBlockId, RTerm, ValueId,
};
use mires_object::index_vec::{Idx, IndexVec};

/// Phantom-tagged index belonging to a callee [`Func`] rather than the caller [`Func`].
///
/// Implementing [`Idx`] lets [`IndexVec<Callee<I>, _>`] reject un-wrapped caller indices at
/// compile time.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct Callee<I>(pub(crate) I);

impl<I: Idx> Idx for Callee<I> {
    #[inline]
    fn new(idx: usize) -> Self {
        Self(I::new(idx))
    }

    #[inline]
    fn index(self) -> usize {
        self.0.index()
    }
}

/// Which ID namespace failed to resolve in a [`CalleeMap`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CalleeIdKind {
    Value,
    Cell,
    Block,
}

impl fmt::Display for CalleeIdKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Value => f.write_str("ValueId"),
            Self::Cell => f.write_str("CellId"),
            Self::Block => f.write_str("RBlockId"),
        }
    }
}

/// Sealed helper trait associating each JIR-R index type with its [`CalleeIdKind`].
pub(crate) trait CalleeIdx: Idx {
    const KIND: CalleeIdKind;
}

impl CalleeIdx for ValueId {
    const KIND: CalleeIdKind = CalleeIdKind::Value;
}

impl CalleeIdx for CellId {
    const KIND: CalleeIdKind = CalleeIdKind::Cell;
}

impl CalleeIdx for RBlockId {
    const KIND: CalleeIdKind = CalleeIdKind::Block;
}

/// Error returned when a callee ID has no mapping in a [`CalleeMap`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct UnmappedCalleeId {
    pub(crate) kind: CalleeIdKind,
    pub(crate) index: usize,
}

impl fmt::Display for UnmappedCalleeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unmapped callee {}({})", self.kind, self.index)
    }
}

impl std::error::Error for UnmappedCalleeId {}

#[derive(Clone, Debug, Eq, PartialEq)]
enum CalleeMapRepr<I: Idx> {
    /// Sparse/custom per-index map initialized to `None` so unmapped entries never alias index `0`.
    Table(IndexVec<Callee<I>, Option<I>>),
    /// Zero-allocation contiguous offset map (`callee[0..len]` -> `caller[base..base + len]`),
    /// still bounds-checked against `len`.
    Contiguous { len: usize, base: usize },
}

/// Checked map from callee IDs (`Callee<I>`) to caller IDs (`I`).
///
/// Unmapped or out-of-range callee indices always return `None` from [`Self::get`] and
/// `Err(UnmappedCalleeId)` from [`Self::require`], never silently resolving to caller index `0`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CalleeMap<I: Idx> {
    repr: CalleeMapRepr<I>,
}

impl<I: Idx> CalleeMap<I> {
    /// Creates an empty map for `len` callee IDs where every slot starts unmapped (`None`).
    pub(crate) fn empty(len: usize) -> Self {
        Self {
            repr: CalleeMapRepr::Table(IndexVec::from_elem(None, len)),
        }
    }

    /// Creates a bounds-checked contiguous offset map mapping `Callee(I::new(i))` for `i < len`
    /// to `I::new(caller_base + i)`.
    #[inline]
    pub(crate) const fn contiguous(len: usize, caller_base: usize) -> Self {
        Self {
            repr: CalleeMapRepr::Contiguous {
                len,
                base: caller_base,
            },
        }
    }

    /// Binds `callee` to `caller`, returning any previous binding.
    ///
    /// Materializes a [`CalleeMapRepr::Table`] if the map was contiguous. Panics if `callee` is
    /// out of bounds for this map's length.
    pub(crate) fn insert(&mut self, callee: Callee<I>, caller: I) -> Option<I> {
        let slots = match &mut self.repr {
            CalleeMapRepr::Table(slots) => slots,
            &mut CalleeMapRepr::Contiguous { len, base } => {
                let table = IndexVec::from_fn(len, |c: Callee<I>| Some(I::new(base + c.index())));
                self.repr = CalleeMapRepr::Table(table);
                match &mut self.repr {
                    CalleeMapRepr::Table(slots) => slots,
                    CalleeMapRepr::Contiguous { .. } => unreachable!(),
                }
            }
        };
        slots[callee].replace(caller)
    }

    /// Looks up the caller ID corresponding to `callee`, returning `None` if unmapped or out of
    /// bounds.
    #[inline]
    pub(crate) fn get(&self, callee: Callee<I>) -> Option<I> {
        match &self.repr {
            CalleeMapRepr::Table(slots) => slots.get(callee).copied().flatten(),
            &CalleeMapRepr::Contiguous { len, base } => {
                let idx = callee.index();
                (idx < len).then(|| I::new(base + idx))
            }
        }
    }
}

impl<I: CalleeIdx> CalleeMap<I> {
    /// Resolves `callee` to its mapped caller ID or fails loudly with [`UnmappedCalleeId`].
    #[inline]
    pub(crate) fn require(&self, callee: Callee<I>) -> Result<I, UnmappedCalleeId> {
        self.get(callee).ok_or(UnmappedCalleeId {
            kind: I::KIND,
            index: callee.index(),
        })
    }

    /// Remaps an in-place callee ID into caller space or returns [`UnmappedCalleeId`].
    #[inline]
    pub(crate) fn try_remap(&self, id: &mut I) -> Result<(), UnmappedCalleeId> {
        *id = self.require(Callee(*id))?;
        Ok(())
    }

    /// Remaps every callee ID in `ids` in place, failing on the first unmapped ID.
    pub(crate) fn try_remap_slice(&self, ids: &mut [I]) -> Result<(), UnmappedCalleeId> {
        for id in ids {
            self.try_remap(id)?;
        }
        Ok(())
    }
}

/// Bundled checked maps for values, cells, and blocks when grafting a callee into a caller.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct GraftMaps {
    pub(crate) values: CalleeMap<ValueId>,
    pub(crate) cells: CalleeMap<CellId>,
    pub(crate) blocks: CalleeMap<RBlockId>,
}

/// Appends every [`ValueDef`](mires_jir_ssa::repr::ValueDef) from `callee` to `caller`, returning
/// a checked [`CalleeMap<ValueId>`] covering `0..callee.values.len()`.
pub(crate) fn append_callee_values(caller: &mut Func, callee: &Func) -> CalleeMap<ValueId> {
    let base = caller.values.len();
    caller.values.reserve(callee.values.len());
    for def in &callee.values {
        caller.values.push(*def);
    }
    CalleeMap::contiguous(callee.values.len(), base)
}

/// Appends every [`CellDef`](mires_jir_ssa::repr::CellDef) from `callee` to `caller`, returning a
/// checked [`CalleeMap<CellId>`] covering `0..callee.cells.len()`.
pub(crate) fn append_callee_cells(caller: &mut Func, callee: &Func) -> CalleeMap<CellId> {
    let base = caller.cells.len();
    caller.cells.reserve(callee.cells.len());
    for cell in &callee.cells {
        caller.cells.push(*cell);
    }
    CalleeMap::contiguous(callee.cells.len(), base)
}

/// Remaps every [`ValueId`] operand read by `kind` through `values`, failing loudly on the first
/// unmapped callee value.
pub(crate) fn remap_op_kind_values(
    kind: &mut OpKind,
    values: &CalleeMap<ValueId>,
) -> Result<(), UnmappedCalleeId> {
    let mut err: Option<UnmappedCalleeId> = None;
    kind.visit_values_mut(|v| {
        if err.is_none() {
            match values.require(Callee(*v)) {
                Ok(mapped) => *v = mapped,
                Err(e) => err = Some(e),
            }
        }
    });
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Remaps every [`CellId`] referenced by `kind` through `cells`, failing loudly on the first
/// unmapped callee cell.
pub(crate) fn remap_op_kind_cells(
    kind: &mut OpKind,
    cells: &CalleeMap<CellId>,
) -> Result<(), UnmappedCalleeId> {
    let mut err: Option<UnmappedCalleeId> = None;
    kind.visit_cells_mut(|c| {
        if err.is_none() {
            match cells.require(Callee(*c)) {
                Ok(mapped) => *c = mapped,
                Err(e) => err = Some(e),
            }
        }
    });
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Remaps `op.result`, all value operands in `op.kind`, and all cell operands in `op.kind`.
pub(crate) fn remap_op_values(
    op: &mut Op,
    values: &CalleeMap<ValueId>,
    cells: &CalleeMap<CellId>,
) -> Result<(), UnmappedCalleeId> {
    if let Some(res) = &mut op.result {
        values.try_remap(res)?;
    }
    remap_op_kind_values(&mut op.kind, values)?;
    remap_op_kind_cells(&mut op.kind, cells)?;
    Ok(())
}

/// Remaps `op`'s result, value operands, and cell operands for an embedded [`InvokeOp`].
pub(crate) fn remap_invoke_op(
    op: &mut InvokeOp,
    values: &CalleeMap<ValueId>,
    cells: &CalleeMap<CellId>,
) -> Result<(), UnmappedCalleeId> {
    if let Some(res) = op.result_mut() {
        values.try_remap(res)?;
    }
    let mut val_err: Option<UnmappedCalleeId> = None;
    op.visit_values_mut(|v| {
        if val_err.is_none() {
            match values.require(Callee(*v)) {
                Ok(mapped) => *v = mapped,
                Err(e) => val_err = Some(e),
            }
        }
    });
    if let Some(e) = val_err {
        return Err(e);
    }
    let mut cell_err: Option<UnmappedCalleeId> = None;
    op.visit_cells_mut(|c| {
        if cell_err.is_none() {
            match cells.require(Callee(*c)) {
                Ok(mapped) => *c = mapped,
                Err(e) => cell_err = Some(e),
            }
        }
    });
    match cell_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Remaps a callee [`BlockTarget`]'s destination block and edge arguments into caller space.
pub(crate) fn remap_block_target(
    target: &mut BlockTarget,
    values: &CalleeMap<ValueId>,
    blocks: &CalleeMap<RBlockId>,
) -> Result<(), UnmappedCalleeId> {
    blocks.try_remap(&mut target.block)?;
    values.try_remap_slice(&mut target.args)
}

/// How [`remap_term`] and [`graft_callee_blocks`] translate callee [`RTerm::Invoke`] terminators.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CalleeInvokePolicy {
    /// Keep callee `RTerm::Invoke` intact, remapping both `normal` and `unwind` edges.
    KeepUnwind,
    /// Move the protected op into `plain_ops` and lower the terminator to `RTerm::Goto(normal)`.
    FlattenToPlainGoto,
}

/// Configuration for [`graft_callee_blocks`] and [`remap_term`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct GraftConfig {
    /// Continuation block in the caller that every callee `RTerm::Return` jumps to.
    pub(crate) continuation: RBlockId,
    /// Whether `RTerm::Return(Some(v))` passes the mapped return value to `continuation`.
    pub(crate) pass_return_value: bool,
    /// Policy for callee `RTerm::Invoke` terminators.
    pub(crate) invoke_policy: CalleeInvokePolicy,
}

/// Result of [`graft_callee_blocks`].
#[derive(Clone, Debug)]
pub(crate) struct GraftedBlocks {
    /// Caller [`RBlockId`] of the grafted callee's entry block (`Callee(RBlockId(0))`).
    pub(crate) entry: RBlockId,
    /// Whether any grafted plain op satisfied `may_throw` or any grafted terminator was
    /// `RTerm::Invoke` (kept) or `RTerm::Throw(None)`.
    pub(crate) has_throwing_ops: bool,
}

/// Remaps a callee [`RTerm`] into caller space, turning `RTerm::Return` into a jump to
/// `config.continuation` and handling `RTerm::Invoke` according to `config.invoke_policy`.
///
/// Returns `(remapped_term, is_throwing_term)` where `is_throwing_term` is `true` for kept
/// `RTerm::Invoke` and `RTerm::Throw(None)`.
pub(crate) fn remap_term(
    term: RTerm,
    plain_ops: &mut Vec<Op>,
    maps: &GraftMaps,
    config: GraftConfig,
) -> Result<(RTerm, bool), UnmappedCalleeId> {
    match term {
        RTerm::Return(v) => {
            let args = match (config.pass_return_value, v) {
                (true, Some(ret_v)) => vec![maps.values.require(Callee(ret_v))?],
                _ => Vec::new(),
            };
            Ok((
                RTerm::Goto(BlockTarget::new(config.continuation, args)),
                false,
            ))
        }
        RTerm::Invoke {
            mut op,
            mut normal,
            mut unwind,
        } => {
            remap_invoke_op(&mut op, &maps.values, &maps.cells)?;
            remap_block_target(&mut normal, &maps.values, &maps.blocks)?;
            match config.invoke_policy {
                CalleeInvokePolicy::KeepUnwind => {
                    remap_block_target(&mut unwind, &maps.values, &maps.blocks)?;
                    Ok((RTerm::Invoke { op, normal, unwind }, true))
                }
                CalleeInvokePolicy::FlattenToPlainGoto => {
                    plain_ops.push(op.into_op());
                    Ok((RTerm::Goto(normal), false))
                }
            }
        }
        mut other => {
            let is_rethrow = matches!(other, RTerm::Throw(None));
            let mut val_err: Option<UnmappedCalleeId> = None;
            other.visit_values_mut(|v| {
                if val_err.is_none() {
                    match maps.values.require(Callee(*v)) {
                        Ok(mapped) => *v = mapped,
                        Err(e) => val_err = Some(e),
                    }
                }
            });
            if let Some(e) = val_err {
                return Err(e);
            }
            let mut blk_err: Option<UnmappedCalleeId> = None;
            other.targets_mut(|b| {
                if blk_err.is_none() {
                    match maps.blocks.require(Callee(*b)) {
                        Ok(mapped) => *b = mapped,
                        Err(e) => blk_err = Some(e),
                    }
                }
            });
            if let Some(e) = blk_err {
                return Err(e);
            }
            Ok((other, is_rethrow))
        }
    }
}

/// Appends `callee`'s values, cells, and blocks into `caller` with full checked callee-to-caller
/// remapping, rolling back all appended entries atomically if any callee ID is unmapped.
pub(crate) fn graft_callee_blocks(
    caller: &mut Func,
    callee: Func,
    config: GraftConfig,
    may_throw: impl Fn(&OpKind) -> bool,
) -> Result<GraftedBlocks, UnmappedCalleeId> {
    let orig_values = caller.values.len();
    let orig_cells = caller.cells.len();
    let orig_blocks = caller.blocks.len();

    let values = append_callee_values(caller, &callee);
    let cells = append_callee_cells(caller, &callee);
    let blocks = CalleeMap::contiguous(callee.blocks.len(), orig_blocks);
    let maps = GraftMaps {
        values,
        cells,
        blocks,
    };

    let result: Result<(RBlockId, bool), UnmappedCalleeId> = (|| {
        let entry = maps.blocks.require(Callee(RBlockId(0)))?;
        let mut has_throwing_ops = false;
        caller.blocks.reserve(callee.blocks.len() + 1);
        for mut source in callee.blocks {
            maps.values.try_remap_slice(&mut source.params)?;
            for op in &mut source.plain_ops {
                remap_op_values(op, &maps.values, &maps.cells)?;
                if !has_throwing_ops && may_throw(&op.kind) {
                    has_throwing_ops = true;
                }
            }
            let (new_term, term_throws) =
                remap_term(source.term, &mut source.plain_ops, &maps, config)?;
            source.term = new_term;
            has_throwing_ops |= term_throws;
            caller.blocks.push(source);
        }
        Ok((entry, has_throwing_ops))
    })();

    match result {
        Ok((entry, has_throwing_ops)) => Ok(GraftedBlocks {
            entry,
            has_throwing_ops,
        }),
        Err(err) => {
            caller.values.truncate(orig_values);
            caller.cells.truncate(orig_cells);
            caller.blocks.truncate(orig_blocks);
            Err(err)
        }
    }
}

/// How [`redirect_grafted_throws_to_unwind`] updates existing `RTerm::Invoke` terminators inside
/// the grafted callee blocks.
pub(crate) enum InnerInvokeUnwind<'a> {
    /// Replace every grafted `RTerm::Invoke`'s unwind target with caller's `unwind`.
    ReplaceAll,
    /// Preserve every grafted `RTerm::Invoke`'s internal unwind handler.
    PreserveAll,
    /// Replace only the specific grafted blocks whose original unwind was a no-op rethrow.
    ReplaceSelected(&'a [RBlockId]),
}

/// Redirects potentially-throwing plain ops and `RTerm::Throw(None)` exits inside grafted callee
/// blocks (`graft_start..`, excluding `continuation`) to the caller's `unwind` cleanup edge.
pub(crate) fn redirect_grafted_throws_to_unwind(
    func: &mut Func,
    graft_start: RBlockId,
    continuation: RBlockId,
    unwind: &BlockTarget,
    inner_invoke: InnerInvokeUnwind<'_>,
    may_throw: impl Fn(&OpKind) -> bool,
) {
    if let InnerInvokeUnwind::ReplaceSelected(selected) = inner_invoke {
        for &bid in selected {
            if let Some(RTerm::Invoke {
                unwind: inner_unwind,
                ..
            }) = func.blocks.get_mut(bid).map(|b| &mut b.term)
            {
                *inner_unwind = unwind.clone();
            }
        }
    }

    let replace_all_invokes = matches!(inner_invoke, InnerInvokeUnwind::ReplaceAll);
    let mut idx = graft_start.index();
    while idx < func.blocks.len() {
        let cur_id = RBlockId::new(idx);
        if cur_id == continuation {
            idx += 1;
            continue;
        }
        let throwing_pos = func.blocks[cur_id]
            .plain_ops
            .iter()
            .position(|op| may_throw(&op.kind) && op.kind.as_throwing().is_some());
        if let Some(pos) = throwing_pos {
            let fresh_next = func.blocks.next_idx();
            let cur_block = &mut func.blocks[cur_id];
            let tail_ops = cur_block.plain_ops.split_off(pos + 1);
            if let Some(throwing_op) = cur_block.plain_ops.pop() {
                match InvokeOp::try_from_op(throwing_op) {
                    Ok(invoke_op) => {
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
                    Err(orig_op) => {
                        cur_block.plain_ops.push(orig_op);
                        cur_block.plain_ops.extend(tail_ops);
                    }
                }
            } else {
                cur_block.plain_ops.extend(tail_ops);
            }
        }
        match &mut func.blocks[cur_id].term {
            RTerm::Invoke {
                unwind: inner_unwind,
                ..
            } if replace_all_invokes => {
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

#[cfg(test)]
mod tests {
    use super::*;
    use mires_jir_ssa::repr::{Carrier, FuncBuilder, RCallee, Root, SwitchCase};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, ConstTree, DefinitionId, InlineHint, ItemId, Signature, TypeId,
    };

    const I32: TypeId = TypeId(1);
    const O: OriginId = OriginId(0);

    fn test_item(hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            instantiation: 0,
        }
    }

    fn test_sig(params: usize) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: params as u16,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![I32; params],
            result: I32,
        }
    }

    fn simple_caller() -> Func {
        let mut b = FuncBuilder::new(test_item(1), test_sig(1));
        let p0 = b.param(I32, O);
        let c = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            I32,
            O,
        );
        let _ = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
        b.finish()
    }

    #[test]
    fn unmapped_callee_id_fails_loudly_instead_of_aliasing_zero() {
        let mut val_map = CalleeMap::<ValueId>::empty(4);
        val_map.insert(Callee(ValueId(0)), ValueId(42));
        val_map.insert(Callee(ValueId(2)), ValueId(99));

        assert_eq!(val_map.get(Callee(ValueId(0))), Some(ValueId(42)));
        assert_eq!(val_map.require(Callee(ValueId(2))), Ok(ValueId(99)));

        // Unmapped in-range slot must fail loudly — NEVER return ValueId(0)!
        assert_eq!(val_map.get(Callee(ValueId(1))), None);
        assert_eq!(
            val_map.require(Callee(ValueId(1))),
            Err(UnmappedCalleeId {
                kind: CalleeIdKind::Value,
                index: 1,
            })
        );

        // Out-of-bounds slot must also fail loudly.
        assert_eq!(
            val_map.require(Callee(ValueId(7))),
            Err(UnmappedCalleeId {
                kind: CalleeIdKind::Value,
                index: 7,
            })
        );

        // Contiguous map bounds-checks callee length as well.
        let blk_map = CalleeMap::<RBlockId>::contiguous(2, 10);
        assert_eq!(blk_map.require(Callee(RBlockId(0))), Ok(RBlockId(10)));
        assert_eq!(blk_map.require(Callee(RBlockId(1))), Ok(RBlockId(11)));
        assert_eq!(
            blk_map.require(Callee(RBlockId(2))),
            Err(UnmappedCalleeId {
                kind: CalleeIdKind::Block,
                index: 2,
            })
        );

        let cell_map = CalleeMap::<CellId>::empty(1);
        assert_eq!(
            cell_map.require(Callee(CellId(0))),
            Err(UnmappedCalleeId {
                kind: CalleeIdKind::Cell,
                index: 0,
            })
        );
    }

    #[test]
    fn remap_op_and_term_reject_unmapped_value_cell_and_block_ids() {
        let mut val_map = CalleeMap::<ValueId>::empty(3);
        val_map.insert(Callee(ValueId(0)), ValueId(5));
        let cell_map = CalleeMap::<CellId>::empty(2);
        let blk_map = CalleeMap::<RBlockId>::empty(2);

        // Unmapped operand ValueId(1) must fail rather than aliasing ValueId(0).
        let mut op = Op::value(ValueId(0), O, OpKind::Copy(ValueId(1)));
        assert_eq!(
            remap_op_values(&mut op, &val_map, &cell_map),
            Err(UnmappedCalleeId {
                kind: CalleeIdKind::Value,
                index: 1,
            })
        );

        // Unmapped result ValueId(2) must fail.
        let mut op_res = Op::value(ValueId(2), O, OpKind::Copy(ValueId(0)));
        assert_eq!(
            remap_op_values(&mut op_res, &val_map, &cell_map),
            Err(UnmappedCalleeId {
                kind: CalleeIdKind::Value,
                index: 2,
            })
        );

        // Unmapped CellId(0) must fail.
        let mut cell_op = Op::value(
            ValueId(0),
            O,
            OpKind::BorrowView {
                root: Root::Cell(CellId(0)),
                path: Vec::new(),
                mutable: false,
            },
        );
        assert_eq!(
            remap_op_values(&mut cell_op, &val_map, &cell_map),
            Err(UnmappedCalleeId {
                kind: CalleeIdKind::Cell,
                index: 0,
            })
        );

        // Unmapped switch target RBlockId(1) must fail.
        let maps = GraftMaps {
            values: val_map,
            cells: cell_map,
            blocks: blk_map,
        };
        let term = RTerm::Switch {
            scrut: ValueId(0),
            scrut_ty: I32,
            cases: vec![SwitchCase {
                value: 1,
                target: BlockTarget::bare(RBlockId(1)),
            }],
            default: BlockTarget::bare(RBlockId(0)),
        };
        let mut plain = Vec::new();
        assert_eq!(
            remap_term(
                term,
                &mut plain,
                &maps,
                GraftConfig {
                    continuation: RBlockId(9),
                    pass_return_value: false,
                    invoke_policy: CalleeInvokePolicy::KeepUnwind,
                },
            ),
            Err(UnmappedCalleeId {
                kind: CalleeIdKind::Block,
                index: 1,
            })
        );
    }

    #[test]
    fn graft_callee_blocks_rolls_back_atomically_on_unmapped_id() {
        let mut caller = simple_caller();
        let orig_vals = caller.values.len();
        let orig_cells = caller.cells.len();
        let orig_blocks = caller.blocks.len();

        // Construct a corrupt callee referencing an out-of-bounds ValueId(99).
        let mut b = FuncBuilder::new(test_item(2), test_sig(1));
        let p = b.param(I32, O);
        let _ = b.cell(I32, false, O);
        let _ = b.op(FuncBuilder::ENTRY, OpKind::Copy(p), I32, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ValueId(99))));
        let callee = b.finish();
        assert_eq!(callee.values[p].carrier, Carrier::Baseline);

        let err = graft_callee_blocks(
            &mut caller,
            callee,
            GraftConfig {
                continuation: RBlockId(orig_blocks as u32 + 1),
                pass_return_value: true,
                invoke_policy: CalleeInvokePolicy::FlattenToPlainGoto,
            },
            |_| false,
        )
        .expect_err("corrupt callee referencing ValueId(99) must fail loudly");

        assert_eq!(
            err,
            UnmappedCalleeId {
                kind: CalleeIdKind::Value,
                index: 99,
            }
        );
        // Caller state must be rolled back completely.
        assert_eq!(caller.values.len(), orig_vals);
        assert_eq!(caller.cells.len(), orig_cells);
        assert_eq!(caller.blocks.len(), orig_blocks);
    }
}
