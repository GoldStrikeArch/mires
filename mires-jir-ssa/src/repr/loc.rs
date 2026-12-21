//! Compact typed operation locations ([`OpSlot`], [`OpLoc`]) and SSA definition-site maps
//! ([`DefSite`], [`Defs`]).

use std::fmt;

use mires_object::index_vec::IndexVec;

use super::{Func, RBlockId, ValueId};

/// Exhaustive view of an [`OpSlot`] within an [`super::RBlock`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum OpSlotKind {
    /// Index into [`super::RBlock::plain_ops`].
    Plain(usize),
    /// The unwind-protected operation embedded in [`super::RTerm::Invoke`].
    Invoke,
}

/// Compact 4-byte position of an operation within an [`super::RBlock`].
///
/// Wraps a private `u32` where `0..u32::MAX` addresses [`super::RBlock::plain_ops`] and `u32::MAX`
/// addresses [`super::RTerm::Invoke::op`]. Natural integer ordering matches execution order inside
/// a block (`Plain(0) < Plain(1) < ... < Invoke`).
///
/// # Compile-time invariants
///
/// External code cannot forge the internal sentinel directly:
///
/// ```compile_fail,E0423
/// use mires_jir_ssa::repr::OpSlot;
///
/// let _ = OpSlot(u32::MAX);
/// ```
#[derive(Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct OpSlot(u32);

impl OpSlot {
    const INVOKE: u32 = u32::MAX;

    /// Checked constructor for a plain-op slot in `0..u32::MAX`, returning `None` if `index`
    /// overflows `u32` or collides with the `Invoke` sentinel (`u32::MAX`).
    #[inline]
    pub fn try_plain(index: usize) -> Option<Self> {
        let raw = u32::try_from(index).ok()?;
        (raw != Self::INVOKE).then_some(Self(raw))
    }

    /// Creates a plain-op slot for [`super::RBlock::plain_ops`]`[index]`.
    ///
    /// # Panics
    /// Panics if `index` does not fit in `0..u32::MAX` (`u32::MAX` is reserved for
    /// [`Self::invoke`]).
    #[inline]
    pub fn plain(index: usize) -> Self {
        Self::try_plain(index)
            .expect("OpSlot plain index must fit in 0..u32::MAX (u32::MAX is reserved for Invoke)")
    }

    /// Returns the slot representing a block's [`super::RTerm::Invoke`] operation.
    #[inline]
    pub const fn invoke() -> Self {
        Self(Self::INVOKE)
    }

    /// Exhaustive decoded view of this slot.
    #[inline]
    pub const fn kind(self) -> OpSlotKind {
        if self.0 == Self::INVOKE {
            OpSlotKind::Invoke
        } else {
            OpSlotKind::Plain(self.0 as usize)
        }
    }

    /// Whether this slot refers to a block's [`super::RTerm::Invoke`] operation.
    #[inline]
    pub const fn is_invoke(self) -> bool {
        self.0 == Self::INVOKE
    }

    /// Returns the [`super::RBlock::plain_ops`] index, or `None` for [`Self::invoke`].
    #[inline]
    pub const fn plain_index(self) -> Option<usize> {
        if self.0 == Self::INVOKE {
            None
        } else {
            Some(self.0 as usize)
        }
    }
}

impl fmt::Debug for OpSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind() {
            OpSlotKind::Plain(idx) => f.debug_tuple("OpSlot::Plain").field(&idx).finish(),
            OpSlotKind::Invoke => f.write_str("OpSlot::Invoke"),
        }
    }
}

/// Compact 8-byte typed location of one operation inside a [`Func`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct OpLoc {
    pub block: RBlockId,
    pub slot: OpSlot,
}

impl OpLoc {
    /// Creates the location of `func.blocks[block].plain_ops[index]`.
    ///
    /// # Panics
    /// Panics if `index` does not fit in `0..u32::MAX`.
    #[inline]
    pub fn plain(block: RBlockId, index: usize) -> Self {
        Self {
            block,
            slot: OpSlot::plain(index),
        }
    }

    /// Creates the location of `func.blocks[block].term`'s [`super::RTerm::Invoke`] operation.
    #[inline]
    pub const fn invoke(block: RBlockId) -> Self {
        Self {
            block,
            slot: OpSlot::invoke(),
        }
    }

    /// Whether this location refers to a block's [`super::RTerm::Invoke`] operation.
    #[inline]
    pub const fn is_invoke(self) -> bool {
        self.slot.is_invoke()
    }

    /// Returns the plain-op index if this location refers to [`super::RBlock::plain_ops`].
    #[inline]
    pub const fn plain_index(self) -> Option<usize> {
        self.slot.plain_index()
    }
}

const _: () = {
    assert!(std::mem::size_of::<OpSlot>() == 4);
    assert!(std::mem::size_of::<OpLoc>() == 8);
};

/// The single defining site of an SSA [`ValueId`] inside a [`Func`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum DefSite {
    /// Block parameter `func.blocks[block].params[index]`.
    Param { block: RBlockId, index: u32 },
    /// Plain or [`super::RTerm::Invoke`] operation at `OpLoc`.
    Op(OpLoc),
}

impl DefSite {
    /// The block owning this definition site.
    ///
    /// For an [`super::RTerm::Invoke`] result this is the block containing the `Invoke`
    /// terminator (its value becomes live on the `normal` successor edge).
    #[inline]
    pub const fn block(self) -> RBlockId {
        match self {
            Self::Param { block, .. } => block,
            Self::Op(loc) => loc.block,
        }
    }

    /// Returns the defining [`OpLoc`] if this value is defined by an operation.
    #[inline]
    pub const fn op_loc(self) -> Option<OpLoc> {
        match self {
            Self::Param { .. } => None,
            Self::Op(loc) => Some(loc),
        }
    }

    /// Returns `(block, param_index)` if this value is a block parameter.
    #[inline]
    pub const fn as_param(self) -> Option<(RBlockId, usize)> {
        match self {
            Self::Param { block, index } => Some((block, index as usize)),
            Self::Op(_) => None,
        }
    }

    /// Whether this definition site is a block parameter.
    #[inline]
    pub const fn is_param(self) -> bool {
        matches!(self, Self::Param { .. })
    }
}

/// Precomputed mapping from every [`ValueId`] in a [`Func`] to its [`DefSite`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Defs(IndexVec<ValueId, Option<DefSite>>);

impl Defs {
    /// Computes the defining site of every SSA value in `func`.
    ///
    /// Records all block parameters as [`DefSite::Param`], plain ops with `result: Some(v)` as
    /// [`DefSite::Op`] with [`OpLoc::plain`], and [`super::RTerm::Invoke`] ops with
    /// `result: Some(v)` as [`DefSite::Op`] with [`OpLoc::invoke`].
    pub fn compute(func: &Func) -> Self {
        let mut defs: IndexVec<ValueId, Option<DefSite>> =
            IndexVec::from_elem(None, func.values.len());
        for (block_id, block) in func.blocks.iter_enumerated() {
            for (index, &param) in block.params.iter().enumerate() {
                let index = u32::try_from(index).expect("block param index overflows u32");
                if let Some(slot) = defs.get_mut(param) {
                    *slot = Some(DefSite::Param {
                        block: block_id,
                        index,
                    });
                }
            }
            for (loc, op) in block.ops_with_loc(block_id) {
                if let Some(v) = op.result() {
                    if let Some(slot) = defs.get_mut(v) {
                        *slot = Some(DefSite::Op(loc));
                    }
                }
            }
        }
        Self(defs)
    }

    /// Returns the defining site of `v`, or `None` if `v` is out of range or undefined.
    #[inline]
    pub fn get(&self, v: ValueId) -> Option<DefSite> {
        self.0.get(v).copied().flatten()
    }

    /// Returns the defining [`OpLoc`] of `v`, or `None` if `v` is a block parameter or undefined.
    #[inline]
    pub fn op_loc(&self, v: ValueId) -> Option<OpLoc> {
        self.get(v).and_then(DefSite::op_loc)
    }

    /// Returns the block owning `v`'s definition site, or `None` if `v` is undefined.
    #[inline]
    pub fn block(&self, v: ValueId) -> Option<RBlockId> {
        self.get(v).map(DefSite::block)
    }

    /// Whether `v` is defined by a block parameter.
    #[inline]
    pub fn is_param(&self, v: ValueId) -> bool {
        self.get(v).is_some_and(DefSite::is_param)
    }

    /// Borrows the underlying value-indexed definition table as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[Option<DefSite>] {
        self.0.as_slice()
    }

    /// Number of value slots tracked by this table (`func.values.len()`).
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether this table tracks zero values.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
