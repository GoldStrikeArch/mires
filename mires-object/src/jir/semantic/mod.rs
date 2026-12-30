//! JIR-S bodies use object-local intern IDs. Derived [`Eq`] compares the stored
//! IDs. For comparisons across codegen units use [`super::summary::NormalizedBody`],
//! which resolves interned values in their respective tables.

mod body;
mod const_tree;
mod ops;
mod standard;

pub use body::{
    AbiSignature, BasicBlock, Body, BodySemantic, DropGlueLoop, FnBody, InlineHint, Signature,
    SpreadArgument, StaticBody, VtableBody, VtableMethod,
};
pub use const_tree::{ConstTree, Constant, GlobalReference, StaticStep};
pub use ops::{
    AggregateKind, AssertMessage, BinaryOp, BorrowKind, Call, CallSemantic, Callee, CastKind,
    CoroutineDesugaring, CoroutineKind, CoroutineSource, DropGlue, HostPayload, Operand,
    OperandKind, Place, Projection, RawPointerKind, Rvalue, Statement, StatementKind,
    TerminateReason, Terminator, UnaryOp, Unwind,
};
pub use standard::{intrinsic_never_uses_fallback, StandardOperation};

use serde::{Deserialize, Serialize};

use crate::index_vec::IndexVec;

use super::interns::StrId;
pub use super::types::TypeId;

/// Stable identity of a monomorphic Rust item.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct ItemId {
    pub definition: DefinitionId,
    /// Stable hash of the monomorphic item type, including generic arguments.
    pub instantiation: u128,
}

/// Stable identity of a Rust definition across crate and compilation-session boundaries
/// (`DefPathHash`).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct DefinitionId {
    pub crate_id: u64,
    pub local_hash: u64,
}

/// Stable identity of an existential principal trait reference (`dyn Trait<Args>`), pairing the
/// trait's [`DefinitionId`] with a 128-bit hash of its normalized, region-erased generic
/// arguments (`0` when the trait has no non-region generic arguments).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct TraitRefKey {
    pub def: DefinitionId,
    pub args_hash: u128,
}

impl TraitRefKey {
    /// Constructs a principal trait key with the given generic-argument hash.
    #[inline]
    pub const fn new(def: DefinitionId, args_hash: u128) -> Self {
        Self { def, args_hash }
    }

    /// Constructs a principal trait key for a trait with no non-region generic arguments.
    #[inline]
    pub const fn non_generic(def: DefinitionId) -> Self {
        Self { def, args_hash: 0 }
    }

    /// Returns the principal trait's [`DefinitionId`].
    #[inline]
    pub const fn def(self) -> DefinitionId {
        self.def
    }
}

/// An exact direct Rust item together with the JavaScript identifier emitted for it.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct DirectItemRef {
    pub item: ItemId,
    pub link_name: StrId,
}

/// An exact Rust `static` item together with the JavaScript identifier emitted for it.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct StaticRef {
    pub definition: DefinitionId,
    pub link_name: StrId,
}

/// A sequence statically guaranteed to hold at least one element (`first`, followed by `rest`).
///
/// Replaces `Vec<T>` wherever an empty path or list would be an illegal state (such as
/// [`ConstTree::StaticField::path`]).
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct NonEmpty<T> {
    pub first: T,
    pub rest: Vec<T>,
}

impl<T> NonEmpty<T> {
    /// Creates a single-element non-empty sequence.
    #[inline]
    pub const fn single(first: T) -> Self {
        Self {
            first,
            rest: Vec::new(),
        }
    }

    /// Creates a non-empty sequence from its first element and trailing elements.
    #[inline]
    pub const fn new(first: T, rest: Vec<T>) -> Self {
        Self { first, rest }
    }

    /// Converts a `Vec<T>` into `Some(NonEmpty<T>)` when non-empty, or `None` when empty.
    #[inline]
    pub fn from_vec(vec: Vec<T>) -> Option<Self> {
        let mut iter = vec.into_iter();
        let first = iter.next()?;
        Some(Self {
            first,
            rest: iter.collect(),
        })
    }

    /// Total number of elements (always `>= 1`).
    #[inline]
    pub fn len(&self) -> usize {
        1 + self.rest.len()
    }

    /// Always `false`; provided for symmetry with slice/vector APIs.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Returns the last element together with an iterator over all preceding elements.
    #[inline]
    pub fn split_last(&self) -> (&T, impl Iterator<Item = &T> + '_) {
        let last = self.rest.last().unwrap_or(&self.first);
        let has_rest = !self.rest.is_empty();
        let prefix = std::iter::once(&self.first)
            .take(usize::from(has_rest))
            .chain(self.rest[..self.rest.len().saturating_sub(1)].iter());
        (last, prefix)
    }

    /// Iterates over every element in order (`first`, then `rest`).
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &T> + '_ {
        std::iter::once(&self.first).chain(self.rest.iter())
    }

    /// Mutably iterates over every element in order (`first`, then `rest`).
    #[inline]
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut T> + '_ {
        std::iter::once(&mut self.first).chain(self.rest.iter_mut())
    }

    /// Maps every element through `f`, preserving non-emptiness.
    #[inline]
    pub fn map_ref<U>(&self, mut f: impl FnMut(&T) -> U) -> NonEmpty<U> {
        NonEmpty {
            first: f(&self.first),
            rest: self.rest.iter().map(f).collect(),
        }
    }

    /// Tries to map every element through `f`, preserving non-emptiness.
    #[inline]
    pub fn try_map_ref<U, E>(
        &self,
        mut f: impl FnMut(&T) -> Result<U, E>,
    ) -> Result<NonEmpty<U>, E> {
        let first = f(&self.first)?;
        let mut rest = Vec::with_capacity(self.rest.len());
        for item in &self.rest {
            rest.push(f(item)?);
        }
        Ok(NonEmpty { first, rest })
    }
}

impl<T> IntoIterator for NonEmpty<T> {
    type Item = T;
    type IntoIter = std::iter::Chain<std::iter::Once<T>, std::vec::IntoIter<T>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        std::iter::once(self.first).chain(self.rest)
    }
}

impl<'a, T> IntoIterator for &'a NonEmpty<T> {
    type Item = &'a T;
    type IntoIter = std::iter::Chain<std::iter::Once<&'a T>, std::slice::Iter<'a, T>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        std::iter::once(&self.first).chain(self.rest.iter())
    }
}

impl<'a, T> IntoIterator for &'a mut NonEmpty<T> {
    type Item = &'a mut T;
    type IntoIter = std::iter::Chain<std::iter::Once<&'a mut T>, std::slice::IterMut<'a, T>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        std::iter::once(&mut self.first).chain(self.rest.iter_mut())
    }
}

/// Non-empty projection path from a `static` binding down to a nested field or element.
pub type StaticPath = NonEmpty<StaticStep>;

/// Dense table of JIR-S locals indexed by [`LocalId`].
pub type LocalTable = IndexVec<LocalId, Local>;

/// Dense table of JIR-S basic blocks indexed by [`BlockId`].
pub type BlockTable = IndexVec<BlockId, BasicBlock>;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct LocalId(pub u32);

impl crate::index_vec::Idx for LocalId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("LocalId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// One MIR local stored at its [`LocalId`] position inside [`FnBody::locals`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Local {
    pub role: LocalRole,
    pub ty: TypeId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum LocalRole {
    /// Append-only: postcard serializes this enum by index.
    Return,
    Argument,
    Temporary,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct BlockId(pub u32);

impl crate::index_vec::Idx for BlockId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("BlockId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}
