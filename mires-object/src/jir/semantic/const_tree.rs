//! JIR-S constants, decoded immutable constant trees, and global references.

use serde::{Deserialize, Serialize};

use super::super::interns::StrId;
use super::super::types::{IntWidth, VariantIdx};
use super::{DirectItemRef, StaticPath, StaticRef, TypeId};

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Constant {
    /// Append-only: postcard serializes this enum by index.
    ZeroSized,
    Scalar {
        bits: u128,
        width: IntWidth,
    },
    String(StrId),
    Pointer {
        target: GlobalReference,
        offset: u64,
    },
    Memory(ConstTree),
}

/// One constant value decoded out of anonymous immutable memory.
///
/// The tree mirrors the printed JavaScript value model: a struct, tuple, or array is its field
/// values in declaration order, a transparent wrapper is its one non-zero-sized field, an enum is
/// a variant index with that variant's field values, and a reference into anonymous memory is the
/// decoded pointee value. Scalar bits are interpreted through the Rust type at each position.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ConstTree {
    /// Append-only: postcard serializes this enum by index.
    Unit,
    Scalar {
        bits: u128,
        width: IntWidth,
    },
    Str(StrId),
    Aggregate(Vec<ConstTree>),
    Variant {
        variant: VariantIdx,
        fields: Vec<ConstTree>,
    },
    Reference(Box<ConstTree>),
    Slice(Vec<ConstTree>),
    Global {
        target: GlobalReference,
        offset: u64,
    },
    Address(u64),
    /// A fat trait-object pointer (`&dyn Trait` / `*const dyn Trait`): its data pointer decoded at
    /// `concrete` paired with the link name of the interned vtable item.
    Dyn {
        data: Box<ConstTree>,
        concrete: TypeId,
        vtable: StrId,
    },
    /// A provenance-free wide slice pointer (`*const [T]` / `*mut [T]` / `&[T]` / `&mut [T]` /
    /// `NonNull<[T]>` / `Box<[T]>`): a bare address paired with its element-count metadata.
    SliceAddress {
        address: u64,
        length: u64,
    },
    /// A pointer into a field or element of a `static` binding (`target`), walked step-by-step
    /// from the static root along a statically non-empty [`StaticPath`].
    ///
    /// Whole-static pointers keep [`ConstTree::Global`] unchanged.
    StaticField {
        target: StaticRef,
        path: StaticPath,
    },
    /// A wide slice pointer (`&[T]` / `*const [T]`) into a `static` array (or a nested array
    /// field/element along `path`), starting at element `start` with `length` elements.
    StaticSlice {
        target: StaticRef,
        path: Vec<StaticStep>,
        start: u32,
        length: u64,
    },
    /// A thin pointer (`&T` / `*const T` / `*mut T`) into a multi-element anonymous immutable
    /// constant array, preserving the full backing element array and zero-based element `index`
    /// (including interior and one-past-the-end pointers).
    ConstSlot {
        index: u32,
        elements: Vec<ConstTree>,
    },
}

/// One JavaScript projection step from a `static` binding down to a nested field or element.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum StaticStep {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// An object property (`base.name` / `{ buf: base, off: "name" }`), already escaped by
    /// `Namer::field_name` (named structs and tuple structs `_0`, `_1`, ...).
    Field(StrId),
    /// A JS array element (`base[index]` / `{ buf: base, off: index }`), for tuples and arrays.
    Index(u32),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum GlobalReference {
    /// Append-only: postcard serializes this enum by index.
    Function(DirectItemRef),
    /// A `static`, identified by its definition and emitted JavaScript name.
    Static(StaticRef),
    Type(TypeId),
}

impl GlobalReference {
    /// Returns the interned JavaScript link name of a function or static reference, or `None`
    /// for [`Self::Type`].
    #[inline]
    #[must_use]
    pub const fn link_name(self) -> Option<StrId> {
        match self {
            Self::Function(target) => Some(target.link_name),
            Self::Static(target) => Some(target.link_name),
            Self::Type(_) => None,
        }
    }
}
