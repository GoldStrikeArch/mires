//! JIR-R basic blocks, op iterators/cursors, and control-flow terminators.

use std::ops::Deref;

use mires_object::jir::origin::OriginId;
use mires_object::jir::semantic::TypeId;

use super::{
    CallLikeThrowingOpKind, CellId, InvokeOp, Op, OpKind, OpLoc, OpSlot, OpSlotKind, RBlockId,
    ThrowingOpKind, ThrowingOpMut, ThrowingOpRef, ValueId,
};

/// One block: parameters, straight-line plain ops, and one terminator.
///
/// The block's [`RBlockId`] is its index inside [`super::Func::blocks`] (no duplicate `id` field).
/// Any unwind-protected operation lives inside [`RTerm::Invoke::op`] rather than in `plain_ops`,
/// so appending to or retaining `plain_ops` can never displace or delete a protected op.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RBlock {
    /// The values bound on entry from the incoming edge's arguments.
    pub params: Vec<ValueId>,
    /// Non-protected operations executed before [`Self::term`].
    pub plain_ops: Vec<Op>,
    pub term: RTerm,
}

/// Iterator over every [`Op`] in an [`RBlock`] in execution order (`plain_ops`, followed by the
/// embedded [`RTerm::Invoke::op`] if present).
#[derive(Clone, Debug)]
pub struct BlockOps<'a> {
    plain: std::slice::Iter<'a, Op>,
    invoke: Option<&'a Op>,
}

impl<'a> Iterator for BlockOps<'a> {
    type Item = &'a Op;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.plain.next().or_else(|| self.invoke.take())
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.len();
        (len, Some(len))
    }
}

impl DoubleEndedIterator for BlockOps<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.invoke.take().or_else(|| self.plain.next_back())
    }
}

impl ExactSizeIterator for BlockOps<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.plain.len() + usize::from(self.invoke.is_some())
    }
}

impl std::iter::FusedIterator for BlockOps<'_> {}

/// Read-only handle to an operation in an [`RBlock`], distinguishing plain ops in
/// [`RBlock::plain_ops`] from an unwind-protected [`InvokeOp`] in [`RTerm::Invoke`].
///
/// Implements [`Deref<Target = Op>`] so callers inspecting plain and invoke ops uniformly can
/// access `result`, `origin`, and `kind` directly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OpRef<'a> {
    Plain(&'a Op),
    Invoke(&'a InvokeOp),
}

impl<'a> OpRef<'a> {
    /// Zero-cost read-only view of the underlying [`Op`].
    #[inline]
    pub fn as_op(self) -> &'a Op {
        match self {
            Self::Plain(op) => op,
            Self::Invoke(invoke) => invoke.as_op(),
        }
    }

    /// The defined SSA value, if any.
    #[inline]
    pub fn result(self) -> Option<ValueId> {
        self.as_op().result
    }

    /// The diagnostic origin of this operation.
    #[inline]
    pub fn origin(self) -> OriginId {
        self.as_op().origin
    }

    /// The kind of this operation.
    #[inline]
    pub fn kind(self) -> &'a OpKind {
        &self.as_op().kind
    }

    /// Borrows this operation as a throwing op if its kind is one of the 5 throwing kinds.
    #[inline]
    pub fn as_throwing(self) -> Option<ThrowingOpRef<'a>> {
        match self {
            Self::Plain(op) => op.kind.as_throwing(),
            Self::Invoke(invoke) => Some(invoke.as_throwing()),
        }
    }

    /// Whether this handle refers to an [`RTerm::Invoke`] op.
    #[inline]
    pub const fn is_invoke(self) -> bool {
        matches!(self, Self::Invoke(_))
    }

    /// Returns the plain [`Op`] reference if this handle refers to a plain op.
    #[inline]
    pub const fn as_plain(self) -> Option<&'a Op> {
        match self {
            Self::Plain(op) => Some(op),
            Self::Invoke(_) => None,
        }
    }

    /// Returns the [`InvokeOp`] reference if this handle refers to an invoke op.
    #[inline]
    pub const fn as_invoke(self) -> Option<&'a InvokeOp> {
        match self {
            Self::Plain(_) => None,
            Self::Invoke(invoke) => Some(invoke),
        }
    }
}

impl Deref for OpRef<'_> {
    type Target = Op;

    #[inline]
    fn deref(&self) -> &Op {
        self.as_op()
    }
}

impl AsRef<Op> for OpRef<'_> {
    #[inline]
    fn as_ref(&self) -> &Op {
        self.as_op()
    }
}

#[derive(Clone, Debug)]
struct BlockOpsWithLoc<'a> {
    block: RBlockId,
    plain: std::iter::Enumerate<std::slice::Iter<'a, Op>>,
    invoke: Option<&'a InvokeOp>,
}

impl<'a> Iterator for BlockOpsWithLoc<'a> {
    type Item = (OpLoc, OpRef<'a>);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.plain
            .next()
            .map(|(idx, op)| (OpLoc::plain(self.block, idx), OpRef::Plain(op)))
            .or_else(|| {
                self.invoke
                    .take()
                    .map(|op| (OpLoc::invoke(self.block), OpRef::Invoke(op)))
            })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.len();
        (len, Some(len))
    }
}

impl DoubleEndedIterator for BlockOpsWithLoc<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.invoke
            .take()
            .map(|op| (OpLoc::invoke(self.block), OpRef::Invoke(op)))
            .or_else(|| {
                self.plain
                    .next_back()
                    .map(|(idx, op)| (OpLoc::plain(self.block, idx), OpRef::Plain(op)))
            })
    }
}

impl ExactSizeIterator for BlockOpsWithLoc<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.plain.len() + usize::from(self.invoke.is_some())
    }
}

impl std::iter::FusedIterator for BlockOpsWithLoc<'_> {}

/// Mutable handle to an operation in an [`RBlock`], preserving the invariant that an
/// [`RTerm::Invoke`] op can only be mutated through [`InvokeOp`]'s throwing-only API.
#[derive(Debug)]
pub enum OpMut<'a> {
    Plain(&'a mut Op),
    Invoke(&'a mut InvokeOp),
}

impl<'a> OpMut<'a> {
    /// Read-only view of the underlying [`Op`].
    #[inline]
    pub fn as_op(&self) -> &Op {
        match self {
            Self::Plain(op) => op,
            Self::Invoke(invoke) => invoke.as_op(),
        }
    }

    /// The defined SSA value, if any.
    #[inline]
    pub fn result(&self) -> Option<ValueId> {
        self.as_op().result
    }

    /// Mutable reference to the defined SSA value, if one is present (for SSA renumbering).
    #[inline]
    pub fn result_mut(&mut self) -> Option<&mut ValueId> {
        match self {
            Self::Plain(op) => op.result.as_mut(),
            Self::Invoke(invoke) => invoke.result_mut(),
        }
    }

    /// Mutable access to `result: Option<ValueId>` when this op is call-like (`Call`, `Intrinsic`,
    /// or `Host`), returning `None` for non-call-like ops.
    #[inline]
    pub fn call_like_result_mut(&mut self) -> Option<&mut Option<ValueId>> {
        match self {
            Self::Plain(op) => op.kind.is_call_like_throwing().then_some(&mut op.result),
            Self::Invoke(invoke) => invoke.call_like_result_mut(),
        }
    }

    /// The diagnostic origin of this operation.
    #[inline]
    pub fn origin(&self) -> OriginId {
        self.as_op().origin
    }

    /// Mutable reference to the diagnostic origin of this operation.
    #[inline]
    pub fn origin_mut(&mut self) -> &mut OriginId {
        match self {
            Self::Plain(op) => &mut op.origin,
            Self::Invoke(invoke) => invoke.origin_mut(),
        }
    }

    /// Borrows this operation as a throwing op if its kind is one of the 5 throwing kinds.
    #[inline]
    pub fn as_throwing(&self) -> Option<ThrowingOpRef<'_>> {
        match self {
            Self::Plain(op) => op.kind.as_throwing(),
            Self::Invoke(invoke) => Some(invoke.as_throwing()),
        }
    }

    /// Mutably borrows this operation's payload if its kind is one of the 5 throwing kinds.
    #[inline]
    pub fn as_throwing_mut(&mut self) -> Option<ThrowingOpMut<'_>> {
        match self {
            Self::Plain(op) => op.kind.as_throwing_mut(),
            Self::Invoke(invoke) => Some(invoke.as_throwing_mut()),
        }
    }

    /// Replaces the kind of this operation with a [`CallLikeThrowingOpKind`] (`Call`, `Intrinsic`,
    /// or `Host`), preserving any existing `result` on both plain and invoke ops.
    #[inline]
    pub fn set_call_like_kind(&mut self, kind: CallLikeThrowingOpKind) {
        match self {
            Self::Plain(op) => op.kind = kind.into(),
            Self::Invoke(invoke) => invoke.set_call_like_kind(kind),
        }
    }

    /// Replaces the kind of this operation with any [`ThrowingOpKind`] and clears `result` to
    /// `None`, preserving the invariant that `Drop` and `Assert` never carry a result.
    #[inline]
    pub fn set_effect_kind(&mut self, kind: ThrowingOpKind) {
        match self {
            Self::Plain(op) => {
                op.result = None;
                op.kind = kind.into();
            }
            Self::Invoke(invoke) => invoke.set_effect_kind(kind),
        }
    }

    /// Mutably visits every [`ValueId`] operand read by this op, in operand order.
    #[inline]
    pub fn visit_values_mut(&mut self, f: impl FnMut(&mut ValueId)) {
        match self {
            Self::Plain(op) => op.kind.visit_values_mut(f),
            Self::Invoke(invoke) => invoke.visit_values_mut(f),
        }
    }

    /// Mutably visits every [`CellId`] referenced by this op.
    #[inline]
    pub fn visit_cells_mut(&mut self, f: impl FnMut(&mut CellId)) {
        match self {
            Self::Plain(op) => op.kind.visit_cells_mut(f),
            Self::Invoke(invoke) => invoke.visit_cells_mut(f),
        }
    }

    /// Unwraps the mutable plain [`Op`] reference if this handle refers to a plain op.
    #[inline]
    pub fn into_plain(self) -> Option<&'a mut Op> {
        match self {
            Self::Plain(op) => Some(op),
            Self::Invoke(_) => None,
        }
    }

    /// Unwraps the mutable [`InvokeOp`] reference if this handle refers to an invoke op.
    #[inline]
    pub fn into_invoke(self) -> Option<&'a mut InvokeOp> {
        match self {
            Self::Plain(_) => None,
            Self::Invoke(invoke) => Some(invoke),
        }
    }
}

impl Deref for OpMut<'_> {
    type Target = Op;

    #[inline]
    fn deref(&self) -> &Op {
        self.as_op()
    }
}

impl AsRef<Op> for OpMut<'_> {
    #[inline]
    fn as_ref(&self) -> &Op {
        self.as_op()
    }
}

/// Mutable iterator over every op in an [`RBlock`] in execution order (`plain_ops`, followed by
/// the embedded [`RTerm::Invoke::op`] if present).
#[derive(Debug)]
pub struct BlockOpsMut<'a> {
    plain: std::slice::IterMut<'a, Op>,
    invoke: Option<&'a mut InvokeOp>,
}

impl<'a> Iterator for BlockOpsMut<'a> {
    type Item = OpMut<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.plain
            .next()
            .map(OpMut::Plain)
            .or_else(|| self.invoke.take().map(OpMut::Invoke))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.len();
        (len, Some(len))
    }
}

impl DoubleEndedIterator for BlockOpsMut<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.invoke
            .take()
            .map(OpMut::Invoke)
            .or_else(|| self.plain.next_back().map(OpMut::Plain))
    }
}

impl ExactSizeIterator for BlockOpsMut<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.plain.len() + usize::from(self.invoke.is_some())
    }
}

impl std::iter::FusedIterator for BlockOpsMut<'_> {}

impl RBlock {
    /// The operation protected by [`RTerm::Invoke`], if this block terminates with `Invoke`.
    #[inline]
    pub fn invoke_op(&self) -> Option<&InvokeOp> {
        self.term.invoke_op()
    }

    /// Mutable access to the operation protected by [`RTerm::Invoke`], if any.
    #[inline]
    pub fn invoke_op_mut(&mut self) -> Option<&mut InvokeOp> {
        self.term.invoke_op_mut()
    }

    /// Iterates over every op executed by this block (`plain_ops`, then `invoke_op` if any).
    #[inline]
    pub fn all_ops(&self) -> BlockOps<'_> {
        BlockOps {
            plain: self.plain_ops.iter(),
            invoke: self.term.invoke_op().map(InvokeOp::as_op),
        }
    }

    /// Mutably iterates over every op executed by this block (`plain_ops`, then `invoke_op` if
    /// any).
    #[inline]
    pub fn all_ops_mut(&mut self) -> BlockOpsMut<'_> {
        BlockOpsMut {
            plain: self.plain_ops.iter_mut(),
            invoke: self.term.invoke_op_mut(),
        }
    }

    /// Iterates over every op executed by this block together with its typed [`OpLoc`]
    /// (`plain_ops`, then `invoke_op` if any).
    #[inline]
    pub fn ops_with_loc(
        &self,
        block: RBlockId,
    ) -> impl DoubleEndedIterator<Item = (OpLoc, OpRef<'_>)> + ExactSizeIterator + '_ {
        BlockOpsWithLoc {
            block,
            plain: self.plain_ops.iter().enumerate(),
            invoke: self.term.invoke_op(),
        }
    }

    /// Returns the operation at typed slot `slot`, or `None` if out of range or if `slot` is
    /// [`OpSlot::invoke`] on a non-`Invoke` block.
    #[inline]
    pub fn op_at(&self, slot: OpSlot) -> Option<OpRef<'_>> {
        match slot.kind() {
            OpSlotKind::Plain(idx) => self.plain_ops.get(idx).map(OpRef::Plain),
            OpSlotKind::Invoke => self.term.invoke_op().map(OpRef::Invoke),
        }
    }

    /// Returns a mutable handle to the operation at typed slot `slot`, or `None` if out of range
    /// or if `slot` is [`OpSlot::invoke`] on a non-`Invoke` block.
    #[inline]
    pub fn op_at_mut(&mut self, slot: OpSlot) -> Option<OpMut<'_>> {
        match slot.kind() {
            OpSlotKind::Plain(idx) => self.plain_ops.get_mut(idx).map(OpMut::Plain),
            OpSlotKind::Invoke => self.term.invoke_op_mut().map(OpMut::Invoke),
        }
    }

    /// Returns the plain operation at `slot`, or `None` for an invoke slot or out-of-range index.
    #[inline]
    pub fn plain_op(&self, slot: OpSlot) -> Option<&Op> {
        slot.plain_index().and_then(|idx| self.plain_ops.get(idx))
    }

    /// Total number of ops in this block (`plain_ops.len()` plus 1 if terminated by `Invoke`).
    #[inline]
    pub fn op_count(&self) -> usize {
        self.plain_ops.len() + usize::from(self.term.invoke_op().is_some())
    }

    /// Returns the op at logical index `idx` (`0..plain_ops.len()` for plain ops, `plain_ops.len()`
    /// for the embedded `Invoke` op).
    #[inline]
    pub fn op(&self, idx: usize) -> Option<&Op> {
        if idx < self.plain_ops.len() {
            Some(&self.plain_ops[idx])
        } else if idx == self.plain_ops.len() {
            self.term.invoke_op().map(InvokeOp::as_op)
        } else {
            None
        }
    }

    /// Returns a mutable handle to the op at logical index `idx`.
    #[inline]
    pub fn op_mut(&mut self, idx: usize) -> Option<OpMut<'_>> {
        if idx < self.plain_ops.len() {
            Some(OpMut::Plain(&mut self.plain_ops[idx]))
        } else if idx == self.plain_ops.len() {
            self.term.invoke_op_mut().map(OpMut::Invoke)
        } else {
            None
        }
    }

    /// Whether logical index `idx` refers to the embedded [`RTerm::Invoke::op`].
    #[inline]
    pub fn is_invoke_op(&self, idx: usize) -> bool {
        self.term.invoke_op().is_some() && idx == self.plain_ops.len()
    }

    /// Visits every [`ValueId`] read by this block (all ops in order, then terminator uses).
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        for op in self.all_ops() {
            op.kind.for_each_use(&mut f);
        }
        self.term.for_each_use(f);
    }

    /// Mutably visits every [`ValueId`] read by this block (all ops in order, then terminator
    /// uses).
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        for mut op in self.all_ops_mut() {
            op.visit_values_mut(&mut f);
        }
        self.term.visit_values_mut(f);
    }
}

/// A CFG branch edge target: destination block and arguments passed to its block parameters.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BlockTarget {
    pub block: RBlockId,
    pub args: Vec<ValueId>,
}

impl BlockTarget {
    /// Creates a branch target passing `args` to `block`.
    #[inline]
    pub const fn new(block: RBlockId, args: Vec<ValueId>) -> Self {
        Self { block, args }
    }

    /// Creates a branch target passing no block arguments to `block`.
    #[inline]
    pub const fn bare(block: RBlockId) -> Self {
        Self {
            block,
            args: Vec::new(),
        }
    }
}

/// One discriminant arm of an [`RTerm::Switch`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SwitchCase {
    pub value: u128,
    pub target: BlockTarget,
}

impl SwitchCase {
    /// Creates a switch arm matching `value` and branching to `target`.
    #[inline]
    pub const fn new(value: u128, target: BlockTarget) -> Self {
        Self { value, target }
    }

    /// Creates a switch arm matching `value` and branching to `block` with no arguments.
    #[inline]
    pub const fn bare(value: u128, block: RBlockId) -> Self {
        Self {
            value,
            target: BlockTarget::bare(block),
        }
    }
}

/// A block terminator.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RTerm {
    Goto(BlockTarget),
    /// A multi-way branch on the raw unsigned bits of `scrut` (of type `scrut_ty`: an integer,
    /// `bool`, or `char`), as MIR's `SwitchInt` carries them.
    Switch {
        scrut: ValueId,
        scrut_ty: TypeId,
        cases: Vec<SwitchCase>,
        default: BlockTarget,
    },
    /// Returns `Some(v)` or, for a `()`-returning function, `None`.
    Return(Option<ValueId>),
    Unreachable,
    /// Throws `Some(v)` or rethrows the exception in flight (`UnwindResume`).
    Throw(Option<ValueId>),
    /// Protects `op` (a call, intrinsic, host op, drop, or assert) with an unwind handler.
    /// `op.result` is defined at the private `normal` successor, never on the `unwind` edge.
    /// Operations in [`RBlock::plain_ops`] execute outside the protected region.
    Invoke {
        op: Box<InvokeOp>,
        normal: BlockTarget,
        unwind: BlockTarget,
    },
}

impl RTerm {
    /// Returns the protected operation if this terminator is [`Self::Invoke`].
    #[inline]
    pub fn invoke_op(&self) -> Option<&InvokeOp> {
        match self {
            Self::Invoke { op, .. } => Some(op),
            _ => None,
        }
    }

    /// Returns a mutable reference to the protected operation if this terminator is
    /// [`Self::Invoke`].
    #[inline]
    pub fn invoke_op_mut(&mut self) -> Option<&mut InvokeOp> {
        match self {
            Self::Invoke { op, .. } => Some(op),
            _ => None,
        }
    }

    /// Invokes `f` with every outgoing [`BlockTarget`] in terminator order without allocating.
    #[inline]
    pub fn for_each_target<'a>(&'a self, mut f: impl FnMut(&'a BlockTarget)) {
        match self {
            Self::Goto(target) => f(target),
            Self::Switch { cases, default, .. } => {
                for case in cases {
                    f(&case.target);
                }
                f(default);
            }
            Self::Invoke { normal, unwind, .. } => {
                f(normal);
                f(unwind);
            }
            Self::Return(_) | Self::Unreachable | Self::Throw(_) => {}
        }
    }

    /// Mutably visits every outgoing [`BlockTarget`] in terminator order.
    #[inline]
    pub fn for_each_target_mut(&mut self, mut f: impl FnMut(&mut BlockTarget)) {
        match self {
            Self::Goto(target) => f(target),
            Self::Switch { cases, default, .. } => {
                for case in cases {
                    f(&mut case.target);
                }
                f(default);
            }
            Self::Invoke { normal, unwind, .. } => {
                f(normal);
                f(unwind);
            }
            Self::Return(_) | Self::Unreachable | Self::Throw(_) => {}
        }
    }

    /// The successor blocks with the arguments passed on each edge, in order.
    pub fn edges(&self) -> Vec<(RBlockId, &[ValueId])> {
        match self {
            Self::Goto(target) => vec![(target.block, target.args.as_slice())],
            Self::Switch { cases, default, .. } => cases
                .iter()
                .map(|case| (case.target.block, case.target.args.as_slice()))
                .chain(std::iter::once((default.block, default.args.as_slice())))
                .collect(),
            Self::Invoke { normal, unwind, .. } => vec![
                (normal.block, normal.args.as_slice()),
                (unwind.block, unwind.args.as_slice()),
            ],
            Self::Return(_) | Self::Unreachable | Self::Throw(_) => Vec::new(),
        }
    }

    /// Invokes `f` with every successor block target in terminator order without allocating.
    #[inline]
    pub fn for_each_succ(&self, mut f: impl FnMut(RBlockId)) {
        self.for_each_target(|target| f(target.block));
    }

    /// The successor blocks, in order, without their arguments.
    pub fn successors(&self) -> Vec<RBlockId> {
        let mut succs = Vec::new();
        self.for_each_succ(|block| succs.push(block));
        succs
    }

    /// Mutably visits every outgoing `(target, edge_args)` pair in order.
    pub fn edges_mut(&mut self, mut f: impl FnMut(&mut RBlockId, &mut Vec<ValueId>)) {
        self.for_each_target_mut(|target| f(&mut target.block, &mut target.args));
    }

    /// Mutably visits every successor block target in order.
    pub fn targets_mut(&mut self, mut f: impl FnMut(&mut RBlockId)) {
        self.for_each_target_mut(|target| f(&mut target.block));
    }

    /// Invokes `f` with every [`ValueId`] read by this terminator itself (scrutinee,
    /// returned/thrown value, and edge arguments), excluding any embedded [`Self::Invoke::op`]
    /// (which [`RBlock::all_ops`] visits).
    #[inline]
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Self::Goto(target) => target.args.iter().copied().for_each(f),
            Self::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                f(*scrut);
                for case in cases {
                    case.target.args.iter().copied().for_each(&mut f);
                }
                default.args.iter().copied().for_each(f);
            }
            Self::Invoke { normal, unwind, .. } => {
                normal.args.iter().copied().for_each(&mut f);
                unwind.args.iter().copied().for_each(f);
            }
            Self::Return(v) | Self::Throw(v) => {
                if let Some(v) = v {
                    f(*v);
                }
            }
            Self::Unreachable => {}
        }
    }

    /// Mutably visits every [`ValueId`] read by this terminator itself (scrutinee,
    /// returned/thrown value, and edge arguments), excluding any embedded [`Self::Invoke::op`]
    /// (which [`RBlock::all_ops_mut`] visits).
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            Self::Goto(target) => {
                for v in &mut target.args {
                    f(v);
                }
            }
            Self::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                f(scrut);
                for case in cases {
                    for v in &mut case.target.args {
                        f(v);
                    }
                }
                for v in &mut default.args {
                    f(v);
                }
            }
            Self::Invoke { normal, unwind, .. } => {
                for v in &mut normal.args {
                    f(v);
                }
                for v in &mut unwind.args {
                    f(v);
                }
            }
            Self::Return(v) | Self::Throw(v) => {
                if let Some(v) = v {
                    f(v);
                }
            }
            Self::Unreachable => {}
        }
    }

    /// Every value the terminator itself reads (the scrutinee, the returned or thrown value, and
    /// every edge argument).
    pub fn uses(&self) -> Vec<ValueId> {
        let mut uses = Vec::new();
        self.for_each_use(|v| uses.push(v));
        uses
    }
}
