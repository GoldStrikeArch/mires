//! Origins: where each part of a body came from.
//!
//! Origins are **diagnostic**: they feed source maps, warnings, reports, and the debugger; they
//! never influence lowering, and they take **no part in semantic equality or hashing**. Two bodies
//! from two crates that describe one monomorphic item through different paths are equal bodies
//! with two origin tables; the linker merges the tables and keeps one body. That is why the
//! [`OriginTable`] is a separate value beside the [`super::semantic::Body`] (object section S5)
//! and not a field of it.
//!
//! An origin table is positional: `statements[i]` is the origin of the `i`-th statement of the
//! body in block-major order (block 0's statements, then block 1's, ...), `terminators[b]` the
//! origin of block `b`'s terminator, `locals[l]` the origin of local `l`. `Body::verify_origins`
//! checks the lengths.

use serde::{Deserialize, Serialize};

use crate::index_vec::{Idx, IndexVec};

use super::interns::StrId;
use super::semantic::{BlockId, LocalId};

/// An index into [`OriginTable::origins`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct OriginId(pub u32);

impl Idx for OriginId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("OriginId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// An index into [`super::interns::Interns::source_facts`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct SourceFactId(pub u32);

impl Idx for SourceFactId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("SourceFactId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// How a call, intrinsic, or assert supplies a `#[track_caller]` `Location`.
#[derive(
    Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize,
)]
pub enum CallerLocation {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// No explicit caller-location override recorded (non-`#[track_caller]` call/assert, or
    /// synthetic/legacy body whose forwarding is inferred from `AbiSignature::caller_location`).
    #[default]
    None,
    /// Callee is `#[track_caller]` and receives this concrete call-site source fact.
    Site(SourceFactId),
    /// Callee is `#[track_caller]` and the enclosing `#[track_caller]` body forwards its incoming
    /// `$loc` parameter directly.
    Forward,
    /// Encoder proved the callee is NOT `#[track_caller]`, so even inside a `#[track_caller]`
    /// body no trailing `$loc` argument is passed and link-time lowering never needs to inspect
    /// `ItemIndex` for the callee's ABI.
    NotTracked,
}

impl CallerLocation {
    /// Returns the concrete [`SourceFactId`] if this is [`Self::Site`].
    pub const fn site(self) -> Option<SourceFactId> {
        match self {
            Self::Site(id) => Some(id),
            Self::None | Self::Forward | Self::NotTracked => None,
        }
    }

    /// Whether no caller-location override is recorded.
    pub const fn is_none(self) -> bool {
        matches!(self, Self::None)
    }

    /// Whether this explicitly forwards the enclosing body's incoming `$loc`.
    pub const fn is_forward(self) -> bool {
        matches!(self, Self::Forward)
    }

    /// Whether the encoder proved the callee does not take a caller location.
    pub const fn is_not_tracked(self) -> bool {
        matches!(self, Self::NotTracked)
    }

    /// Whether this carries an explicit tracked-caller location (`Site` or `Forward`).
    pub const fn is_tracked(self) -> bool {
        matches!(self, Self::Site(_) | Self::Forward)
    }

    /// Maps a [`Self::Site`] fact id, leaving other variants unchanged.
    pub fn map_site(self, f: impl FnOnce(SourceFactId) -> SourceFactId) -> Self {
        match self {
            Self::Site(id) => Self::Site(f(id)),
            other => other,
        }
    }

    /// Fallibly maps a [`Self::Site`] fact id, leaving other variants unchanged.
    pub fn try_map_site<E>(
        self,
        f: impl FnOnce(SourceFactId) -> Result<SourceFactId, E>,
    ) -> Result<Self, E> {
        match self {
            Self::Site(id) => Ok(Self::Site(f(id)?)),
            other => Ok(other),
        }
    }
}

/// One source position, already rendered: the file as rustc names it, 1-based line, 0-based
/// column (as `SourceMap::lookup_char_pos` reports).
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct SourceFact {
    pub file: StrId,
    pub line: u32,
    pub col: u32,
}

/// The origin of one statement, terminator, or local.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct Origin {
    pub kind: OriginKind,
    /// The span's position, when it has one that maps to a real file.
    pub source: Option<SourceFactId>,
    /// The user's name for a local (`local_decls[l]` debug info), for readable output and the
    /// debugger's variable mapping. `None` for compiler temporaries.
    pub local_name: Option<StrId>,
    /// The chain of inlining that placed this element here, innermost first: the origin of each
    /// call site MIR inlining replaced (`SourceScope::inlined`). Empty when not inlined.
    pub inline_stack: Vec<OriginId>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum OriginKind {
    /// Append-only: postcard serializes this enum by index.
    Statement,
    Terminator,
    Local,
    /// A local that is a function argument.
    Argument,
    /// A promoted or anonymous constant.
    Constant,
    /// Something the compiler produced with no user source (drop glue, shims, adapters); the
    /// string says what.
    Generated(StrId),
}

/// The origins of one body.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct OriginTable {
    /// The origin values `statements`/`terminators`/`locals`/`inline_stack` index into.
    pub origins: IndexVec<OriginId, Origin>,
    /// One per statement, block-major.
    pub statements: Vec<OriginId>,
    /// One per block.
    pub terminators: IndexVec<BlockId, OriginId>,
    /// One per local.
    pub locals: IndexVec<LocalId, OriginId>,
    /// The item's path as rustc prints it (`def_path_str` with no trimmed paths).
    pub item_path: StrId,
    /// The item's own definition span.
    pub root: Option<SourceFactId>,
}

impl OriginTable {
    /// Creates an empty [`OriginTable`] carrying only `item_path` (useful for synthetic items and
    /// tests).
    pub fn empty(item_path: StrId) -> Self {
        Self {
            origins: IndexVec::new(),
            statements: Vec::new(),
            terminators: IndexVec::new(),
            locals: IndexVec::new(),
            item_path,
            root: None,
        }
    }

    pub fn origin(&self, id: OriginId) -> Option<&Origin> {
        self.origins.get(id)
    }

    /// The origin of the `index`-th statement in block-major order.
    pub fn statement(&self, index: usize) -> Option<&Origin> {
        self.statements.get(index).and_then(|id| self.origin(*id))
    }

    pub fn terminator(&self, block: BlockId) -> Option<&Origin> {
        self.terminators.get(block).and_then(|id| self.origin(*id))
    }

    pub fn local(&self, local: LocalId) -> Option<&Origin> {
        self.locals.get(local).and_then(|id| self.origin(*id))
    }
}
