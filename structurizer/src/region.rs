//! The output region tree.

use std::num::{NonZeroU128, NonZeroUsize};

/// A label on a [`Region::Labeled`], [`Region::Loop`], [`Region::Switch`] or
/// [`Region::Dispatch`].
///
/// Labels are only ever attached to a construct some jump names, so a backend
/// can print every one it sees.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Label(pub u32);

/// A compiler introduced temporary holding a bound scrutinee value
/// ([`Region::LetTmp`]).
///
/// Distinct from [`SelId`] so scrutinee temporaries and dispatch selectors
/// cannot be mixed up. [`crate::structure`] allocates [`TmpId`] and [`SelId`]
/// from one monotonic counter, so their numeric indices never collide within a
/// structured region even when a backend formats both with the same prefix.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct TmpId(pub u32);

/// A compiler introduced selector variable driving a [`Region::Dispatch`] loop.
///
/// Distinct from [`TmpId`] so dispatch selectors and scrutinee temporaries
/// cannot be confused. [`crate::structure`] allocates [`TmpId`] and [`SelId`]
/// from one monotonic counter, so their numeric indices never collide within a
/// structured region even when a backend formats both with the same prefix.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SelId(pub u32);

/// Identifies a case within a [`Region::Dispatch`] switch.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct CaseId(pub u32);

impl CaseId {
    /// The entry case of every [`Region::Dispatch`] emitted by [`crate::structure`].
    pub const ENTRY: CaseId = CaseId(0);
}

/// A non-empty contiguous range of `u128` values `[lo, lo + len - 1]`.
///
/// Guarantees `len >= 1` and `lo + (len - 1) <= u128::MAX` so computing
/// [`Self::hi_inclusive`] never overflows.
///
/// Fields are private so an empty or overflowing range cannot be forged via a
/// struct literal:
///
/// ```compile_fail,E0451
/// use std::num::NonZeroU128;
/// use structurizer::NonEmptyRange;
///
/// let _ = NonEmptyRange {
///     lo: 0,
///     len: NonZeroU128::new(1).unwrap(),
/// };
/// ```
///
/// ```compile_fail,E0308
/// use structurizer::NonEmptyRange;
///
/// let _ = NonEmptyRange { lo: 0, len: 0 };
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct NonEmptyRange {
    lo: u128,
    len: NonZeroU128,
}

impl NonEmptyRange {
    /// Constructs a range of `len` consecutive values starting at `lo`.
    ///
    /// Returns `None` if `lo + (len - 1)` would overflow `u128`.
    pub const fn try_new(lo: u128, len: NonZeroU128) -> Option<Self> {
        if lo.checked_add(len.get() - 1).is_some() {
            Some(Self { lo, len })
        } else {
            None
        }
    }

    /// Constructs a range covering the inclusive interval `lo..=hi`.
    ///
    /// Returns `None` if `lo > hi` or for the full `u128` domain `0..=u128::MAX`
    /// (whose length `2^128` does not fit in `NonZeroU128`).
    pub const fn from_inclusive(lo: u128, hi: u128) -> Option<Self> {
        let Some(diff) = hi.checked_sub(lo) else {
            return None;
        };
        let Some(len) = diff.checked_add(1) else {
            return None;
        };
        match NonZeroU128::new(len) {
            Some(len) => Some(Self { lo, len }),
            None => None,
        }
    }

    /// The inclusive lower bound.
    pub const fn lo(self) -> u128 {
        self.lo
    }

    /// The number of values in the range (always at least one).
    pub const fn len(self) -> NonZeroU128 {
        self.len
    }

    /// The inclusive upper bound `lo + len - 1` (guaranteed not to overflow).
    pub const fn hi_inclusive(self) -> u128 {
        self.lo + (self.len.get() - 1)
    }

    /// Whether `value` falls inside `[self.lo(), self.hi_inclusive()]`.
    pub const fn contains(self, value: u128) -> bool {
        value >= self.lo && value - self.lo < self.len.get()
    }
}

/// A non-empty list of integer case values on a [`SwitchArm`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaseValues {
    /// The first case value of the arm.
    pub first: u128,
    /// Any additional case values of the arm, in order.
    pub rest: Vec<u128>,
}

impl CaseValues {
    /// Creates a case list containing a single value.
    pub const fn single(first: u128) -> Self {
        Self {
            first,
            rest: Vec::new(),
        }
    }

    /// Creates a case list from a first value and any remaining values.
    pub const fn new(first: u128, rest: Vec<u128>) -> Self {
        Self { first, rest }
    }

    /// Builds a non-empty case list from an iterator, returning `None` if empty.
    pub fn from_iter_nonempty(iter: impl IntoIterator<Item = u128>) -> Option<Self> {
        let mut iter = iter.into_iter();
        let first = iter.next()?;
        Some(Self {
            first,
            rest: iter.collect(),
        })
    }

    /// Number of case values (always at least one).
    pub fn len(&self) -> NonZeroUsize {
        NonZeroUsize::new(self.rest.len() + 1).expect("1 + len is non-zero")
    }

    /// Iterates over all case values in order (`first`, then `rest`).
    pub fn iter(&self) -> impl Iterator<Item = u128> + '_ {
        std::iter::once(self.first).chain(self.rest.iter().copied())
    }

    /// Whether `value` is listed in this arm.
    pub fn contains(&self, value: u128) -> bool {
        self.first == value || self.rest.contains(&value)
    }
}

impl IntoIterator for CaseValues {
    type Item = u128;
    type IntoIter = std::iter::Chain<std::iter::Once<u128>, std::vec::IntoIter<u128>>;

    fn into_iter(self) -> Self::IntoIter {
        std::iter::once(self.first).chain(self.rest)
    }
}

impl<'a> IntoIterator for &'a CaseValues {
    type Item = u128;
    type IntoIter =
        std::iter::Chain<std::iter::Once<u128>, std::iter::Copied<std::slice::Iter<'a, u128>>>;

    fn into_iter(self) -> Self::IntoIter {
        std::iter::once(self.first).chain(self.rest.iter().copied())
    }
}

/// One non-default arm of a [`Region::Switch`], guaranteed to carry at least
/// one integer case value.
#[derive(Debug)]
pub struct SwitchArm<S, C> {
    /// The case values that select this arm (non-empty by type).
    pub values: CaseValues,
    /// The region executed when one of `values` matches.
    pub body: Region<S, C>,
}

/// The value an [`Region::If`] or [`Region::Switch`] branches on.
#[derive(Debug)]
pub enum Scrut<C> {
    /// The condition payload itself, evaluated in place. Used when the value
    /// is needed exactly once.
    Payload(C),
    /// A temporary bound by an enclosing [`Region::LetTmp`], read as many
    /// times as the tests need.
    Tmp(TmpId),
}

/// The comparison an [`Region::If`] applies to its scrutinee.
///
/// The structurizer picks the shape, the backend picks the spelling. Every
/// test is exact: the `else_` arm gets precisely the values the test rejects.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Test {
    /// The scrutinee is true. Only produced for [`crate::Term::Cond`].
    IsTrue,
    /// The scrutinee equals the given value.
    Eq(u128),
    /// The given value is strictly less than the scrutinee.
    Lt(u128),
    /// The given value is less than or equal to the scrutinee.
    Le(u128),
    /// The scrutinee falls inside the validated non-empty contiguous range.
    InRange(NonEmptyRange),
}

/// A structured region of a function body.
///
/// The tree maps one to one onto JavaScript statements. Control leaves a
/// region either by falling off its end or through a [`Region::Break`],
/// [`Region::Continue`], [`Region::Return`] or [`Region::Throw`].
#[derive(Debug)]
pub enum Region<S, C> {
    /// Regions run one after another.
    Seq(Vec<Region<S, C>>),
    /// The statements of one input block.
    Block(S),
    /// A labeled block. `Break(Some(label))` from inside jumps past it.
    Labeled {
        label: Label,
        body: Box<Region<S, C>>,
    },
    /// An endless loop, left by a break or a jump out of the function.
    Loop {
        label: Option<Label>,
        body: Box<Region<S, C>>,
    },
    /// Binds a condition payload to a temporary.
    ///
    /// A temporary that no later region reads still evaluates its payload; the
    /// backend may drop the binding when the payload is pure.
    LetTmp { tmp: TmpId, value: C },
    /// A two way branch.
    If {
        scrut: Scrut<C>,
        test: Test,
        then_: Box<Region<S, C>>,
        else_: Box<Region<S, C>>,
    },
    /// A multi way branch on an integer.
    ///
    /// Arms run in order and fall through into each other exactly as in
    /// JavaScript: an arm that can reach its end is terminated by an explicit
    /// `Break(None)`, and `default` is the last arm textually.
    Switch {
        scrut: Scrut<C>,
        arms: Vec<SwitchArm<S, C>>,
        default: Box<Region<S, C>>,
        label: Option<Label>,
    },
    /// A selector driven loop, standing in for a tower of labeled blocks that
    /// would nest too deep or for a loop with more than one entry.
    ///
    /// Renders as `for (;;) { switch (sel) { case k: ... } [break;] }`. Cases
    /// fall through into each other, `trailing_break` says whether the break
    /// after the switch is reachable and has to be emitted. A last case that
    /// can reach its end is terminated by an explicit `Break(None)`, so a
    /// backend may print a `default` guard after it: no case falls into it,
    /// and only a selector naming no case reaches it.
    Dispatch {
        sel: SelId,
        label: Option<Label>,
        cases: Vec<(CaseId, Region<S, C>)>,
        trailing_break: bool,
    },
    /// Assigns a dispatch selector. The assignment that immediately precedes
    /// a [`Region::Dispatch`] is that selector's declaration site.
    SetSel { sel: SelId, case: CaseId },
    /// Leaves the named construct, or the innermost enclosing loop or switch.
    Break(Option<Label>),
    /// Restarts the named loop, or the innermost enclosing loop.
    Continue(Option<Label>),
    /// Leaves the function normally.
    Return,
    /// Control never gets here.
    Unreachable,
    /// Leaves the function by throwing.
    Throw,
}

impl<S, C> Region<S, C> {
    /// Wraps a list of regions, collapsing the single element case.
    pub(crate) fn seq(mut v: Vec<Region<S, C>>) -> Region<S, C> {
        if v.len() == 1 {
            v.pop().unwrap_or(Region::Seq(Vec::new()))
        } else {
            Region::Seq(v)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_empty_range_validates_overflow_and_bounds() {
        let one = NonZeroU128::MIN;
        let two = NonZeroU128::new(2).unwrap();
        let three = NonZeroU128::new(3).unwrap();

        let r = NonEmptyRange::try_new(5, three).unwrap();
        assert_eq!(r.lo(), 5);
        assert_eq!(r.len(), three);
        assert_eq!(r.hi_inclusive(), 7);
        assert!(!r.contains(4));
        assert!(r.contains(5));
        assert!(r.contains(7));
        assert!(!r.contains(8));

        let top = NonEmptyRange::try_new(u128::MAX, one).unwrap();
        assert_eq!(top.hi_inclusive(), u128::MAX);
        assert!(top.contains(u128::MAX));
        assert!(!top.contains(u128::MAX - 1));

        assert_eq!(NonEmptyRange::try_new(u128::MAX, two), None);
        assert_eq!(NonEmptyRange::try_new(2, NonZeroU128::MAX), None);
        assert!(NonEmptyRange::try_new(1, NonZeroU128::MAX).is_some());

        assert_eq!(NonEmptyRange::from_inclusive(5, 4), None);
        assert_eq!(NonEmptyRange::from_inclusive(0, u128::MAX), None);
        assert_eq!(NonEmptyRange::from_inclusive(5, 7), Some(r));
    }

    #[test]
    fn case_values_preserve_order_and_non_emptiness() {
        assert_eq!(CaseValues::from_iter_nonempty(std::iter::empty()), None);
        let vals = CaseValues::from_iter_nonempty([10, 20, 30]).unwrap();
        assert_eq!(vals.len().get(), 3);
        assert_eq!(vals.iter().collect::<Vec<_>>(), vec![10, 20, 30]);
        assert!(vals.contains(10));
        assert!(vals.contains(30));
        assert!(!vals.contains(15));
        assert_eq!(vals.into_iter().collect::<Vec<_>>(), vec![10, 20, 30]);
    }
}
