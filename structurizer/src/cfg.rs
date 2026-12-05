//! The input control flow graph.

/// Index of a block in [`Cfg::blocks`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct BlockId(pub u32);

impl BlockId {
    /// The index into [`Cfg::blocks`].
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// A basic block: a straight line run of statements ended by a terminator.
///
/// `S` is the statement payload and `C` the condition payload. Neither is
/// inspected beyond [`crate::Payload::cost`]; both are moved into the result.
#[derive(Debug)]
pub struct Block<S, C> {
    /// Everything that runs before the terminator.
    pub stmts: S,
    /// How the block leaves.
    pub term: Term<C>,
}

/// How a block transfers control.
#[derive(Debug)]
pub enum Term<C> {
    /// Unconditional branch.
    Goto(BlockId),
    /// Branch on a truth value.
    Cond {
        on: C,
        then_: BlockId,
        else_: BlockId,
    },
    /// Branch on an integer value, `default` taking every unlisted value.
    Switch {
        on: C,
        cases: Vec<(u128, BlockId)>,
        default: BlockId,
    },
    /// Leave the function normally.
    Return,
    /// Control never gets here.
    Unreachable,
    /// Leave the function by throwing.
    Throw,
}

impl<C> Term<C> {
    /// Calls `f` for each block this terminator can transfer to, in no
    /// particular order and possibly with repeats.
    pub fn for_each_successor(&self, mut f: impl FnMut(BlockId)) {
        match self {
            Term::Goto(b) => f(*b),
            Term::Cond { then_, else_, .. } => {
                f(*then_);
                f(*else_);
            }
            Term::Switch { cases, default, .. } => {
                for &(_, b) in cases {
                    f(b);
                }
                f(*default);
            }
            Term::Return | Term::Unreachable | Term::Throw => {}
        }
    }

    /// The blocks this terminator can transfer to, in no particular order and
    /// possibly with repeats.
    pub fn successors(&self) -> Vec<BlockId> {
        let cap = match self {
            Term::Goto(_) => 1,
            Term::Cond { .. } => 2,
            Term::Switch { cases, .. } => cases.len() + 1,
            Term::Return | Term::Unreachable | Term::Throw => 0,
        };
        let mut v = Vec::with_capacity(cap);
        self.for_each_successor(|b| v.push(b));
        v
    }

    /// The condition payload, for terminators that branch on a value.
    pub fn into_condition(self) -> Option<C> {
        match self {
            Term::Cond { on, .. } | Term::Switch { on, .. } => Some(on),
            _ => None,
        }
    }
}

/// A function body as a graph of blocks.
#[derive(Debug)]
pub struct Cfg<S, C> {
    /// All blocks, indexed by [`BlockId`]. Blocks not reachable from `entry`
    /// are dropped by [`crate::structure`].
    pub blocks: Vec<Block<S, C>>,
    /// Where the function starts.
    pub entry: BlockId,
}
