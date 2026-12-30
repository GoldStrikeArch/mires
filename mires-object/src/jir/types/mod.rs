//! Type descriptors: every `tcx`-derived fact the JavaScript lowering asks of a type, computed
//! once by the producer and queried here via [`TypeTable`] helpers without a `TyCtxt`.
//!
//! The table is crate-scope (one per object, section S1) and serialized sorted by [`TypeId`],
//! which is the stable `type_id_hash` rustc assigns a monomorphic type. Every `TypeId` a body
//! mentions must resolve in the table; [`TypeTable::verify`] checks the table's own references and
//! `Body::verify` the body's.

mod adt;
mod js;
mod table;
mod verify;

#[cfg(test)]
mod tests;

pub use adt::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumBoundaryKind, EnumMeta, EnumTagLayout,
    ExportFieldDefault, ExportFieldPolicy, ExportSchema, HeapAllocator, IteratorIdentity, Niche,
    NominalAbi, PinnedBoundary, RepresentationCandidate, StructBoundaryKind, StructCandidate,
    StructMeta, VariantDescriptor, WellKnownAdt,
};
pub use js::{
    EnumRepr, IntFacts, IntRepr, JsFacts, JsShape, PointerForm, SpecializedEnumRepr,
    TaggedIntPayloadKind, TaggedIntRepr, TaggedIntVariant, TransparentField, TypeofTag,
    TypeofUnionRepr, TypeofVariant, WireEnumRepr, MAX_TAGGED_INT_VARIANTS,
    MAX_TYPEOF_UNION_VARIANTS,
};
pub use table::{TypeTable, TypeTableIter, TypeWalk};

use std::fmt;
use std::num::NonZeroU64;

use serde::{Deserialize, Serialize};

use crate::index_vec::{Idx, IndexVec};

use super::interns::{InternPool, InternPoolIter, SigId, StrId};
use super::semantic::DefinitionId;

/// Stable identity of a monomorphic Rust type: rustc's `type_id_hash`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct TypeId(pub u128);

/// Dense index of a variant in an [`AdtKind::Enum`] or state in a [`CoroutineDesc`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct VariantIdx(pub u32);

impl VariantIdx {
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl Idx for VariantIdx {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("VariantIdx overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for VariantIdx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Dense index of a field in a struct, union, enum variant, tuple, closure, or coroutine.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct FieldIdx(pub u32);

impl FieldIdx {
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl Idx for FieldIdx {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("FieldIdx overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for FieldIdx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// One type: its structure, its layout, and the JavaScript representation facts the lowering keys
/// on. Nominal ADT metadata lives strictly inside [`TypeKind::Adt`] / [`AdtKind`] so primitives,
/// slices, arrays, pointers, tuples, closures, and coroutines never carry dead ADT-only metadata.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TypeDescriptor {
    pub id: TypeId,
    /// The type's printed Rust path, as `core::any::type_name` reports it
    /// (`with_no_trimmed_paths!(format!("{ty}"))`). `None` when the producer recorded none.
    ///
    /// A name is not a representation fact and nothing else in the lowering reads one; it is
    /// here because `type_name` is an intrinsic whose *value* is that string, and a link-time
    /// lowering has no `TyCtxt` to ask.
    pub name: Option<StrId>,
    pub kind: TypeKind,
    pub layout: LayoutFacts,
    pub js: JsFacts,
}

impl TypeDescriptor {
    /// Struct-specific metadata when this descriptor is an [`AdtKind::Struct`].
    #[must_use]
    pub const fn struct_meta(&self) -> Option<&StructMeta> {
        match &self.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { meta, .. },
                ..
            } => Some(meta),
            _ => None,
        }
    }

    /// Mutable struct-specific metadata when this descriptor is an [`AdtKind::Struct`].
    pub fn struct_meta_mut(&mut self) -> Option<&mut StructMeta> {
        match &mut self.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { meta, .. },
                ..
            } => Some(meta),
            _ => None,
        }
    }

    /// Enum-specific metadata when this descriptor is an [`AdtKind::Enum`].
    #[must_use]
    pub const fn enum_meta(&self) -> Option<&EnumMeta> {
        match &self.kind {
            TypeKind::Adt {
                kind: AdtKind::Enum { meta, .. },
                ..
            } => Some(meta),
            _ => None,
        }
    }

    /// Mutable enum-specific metadata when this descriptor is an [`AdtKind::Enum`].
    pub fn enum_meta_mut(&mut self) -> Option<&mut EnumMeta> {
        match &mut self.kind {
            TypeKind::Adt {
                kind: AdtKind::Enum { meta, .. },
                ..
            } => Some(meta),
            _ => None,
        }
    }

    /// The representation candidate tag (`None` for non-ADT types and unions/opaque ADTs).
    #[must_use]
    pub const fn candidate(&self) -> RepresentationCandidate {
        match &self.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { meta, .. },
                ..
            } => meta.candidate.into_candidate(),
            TypeKind::Adt {
                kind: AdtKind::Enum { meta, .. },
                ..
            } => {
                if meta.structural_eq {
                    RepresentationCandidate::StructuralEqEnum
                } else {
                    RepresentationCandidate::None
                }
            }
            _ => RepresentationCandidate::None,
        }
    }

    /// The nominal ABI (`NominalAbi::Rust` for non-ADT types).
    #[must_use]
    pub const fn abi(&self) -> NominalAbi {
        match &self.kind {
            TypeKind::Adt { abi, .. } => *abi,
            _ => NominalAbi::Rust,
        }
    }

    /// The pinned host boundary classification (`PinnedBoundary::None` for non-ADT types).
    #[must_use]
    pub const fn boundary(&self) -> PinnedBoundary {
        match &self.kind {
            TypeKind::Adt { boundary, .. } => *boundary,
            _ => PinnedBoundary::None,
        }
    }

    /// The allocator identity (`AllocatorIdentity::NotApplicable` for non-heap-owning types).
    #[must_use]
    pub const fn allocator(&self) -> AllocatorIdentity {
        match &self.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { meta, .. },
                ..
            } => meta.allocator(),
            _ => AllocatorIdentity::NotApplicable,
        }
    }

    /// The standard iterator identity (`IteratorIdentity::None` for non-struct types).
    #[must_use]
    pub const fn iterator(&self) -> IteratorIdentity {
        match &self.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { meta, .. },
                ..
            } => meta.iterator,
            _ => IteratorIdentity::None,
        }
    }

    /// The canonical JS↔Rust boundary kind (`BoundaryKind::None` for non-ADT types).
    #[must_use]
    pub const fn boundary_kind(&self) -> BoundaryKind {
        match &self.kind {
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { meta, .. } => meta.boundary_kind.into_boundary_kind(),
                AdtKind::Enum { meta, .. } => meta.boundary_kind.into_boundary_kind(),
                AdtKind::Union { opaque: true, .. } => BoundaryKind::Opaque,
                AdtKind::Union { opaque: false, .. } | AdtKind::Opaque => BoundaryKind::None,
            },
            _ => BoundaryKind::None,
        }
    }

    /// Well-known standard-library struct identity (`PanicInfo` or `TwoWaySearcher`), if any.
    #[must_use]
    pub const fn well_known(&self) -> Option<WellKnownAdt> {
        match &self.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { meta, .. },
                ..
            } => meta.well_known,
            _ => None,
        }
    }

    /// Optional custom JavaScript discriminant property name for tagged enums
    /// (`#[js_export(tag = "kind")]` / `EXPORT_TAG_CONST_NAME`). Always `None` for non-enums.
    #[must_use]
    pub const fn tag_key(&self) -> Option<StrId> {
        match &self.kind {
            TypeKind::Adt {
                kind: AdtKind::Enum { tag_key, .. },
                ..
            } => *tag_key,
            _ => None,
        }
    }

    /// The short Rust name of a struct or union ADT, if this descriptor is one.
    #[must_use]
    pub const fn adt_name(&self) -> Option<StrId> {
        match &self.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { name, .. } | AdtKind::Union { name, .. },
                ..
            } => Some(*name),
            _ => None,
        }
    }

    /// Declared fields of a struct ADT, if this descriptor is one.
    #[must_use]
    pub fn struct_fields(&self) -> Option<&[FieldDescriptor]> {
        match &self.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => Some(fields.as_slice()),
            _ => None,
        }
    }

    /// Declared fields of a struct or union ADT, if this descriptor is one.
    #[must_use]
    pub fn adt_fields(&self) -> Option<&[FieldDescriptor]> {
        match &self.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
                ..
            } => Some(fields.as_slice()),
            _ => None,
        }
    }

    /// Single-source aggregate fields for structs/unions (`AdtKind::{Struct, Union}::fields`),
    /// tuples/arrays/closures (`JsShape::PositionalFields`), and coroutine upvars
    /// (`JsShape::Coroutine::upvar_fields`). Empty for enums and non-aggregates.
    #[must_use]
    pub fn aggregate_fields(&self) -> &[FieldDescriptor] {
        match &self.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
                ..
            } => fields.as_slice(),
            TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Coroutine(_) => self.js.positional_fields(),
            _ => &[],
        }
    }

    /// Mutable access to the single-source aggregate fields of a struct, union, tuple, array,
    /// closure, or coroutine upvar prefix.
    pub fn aggregate_fields_mut(&mut self) -> Option<&mut IndexVec<FieldIdx, FieldDescriptor>> {
        match &mut self.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
                ..
            } => Some(fields),
            TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Coroutine(_) => self.js.positional_fields_mut(),
            _ => None,
        }
    }

    /// Enum variants if this descriptor is an [`AdtKind::Enum`].
    #[must_use]
    pub fn enum_variants(&self) -> Option<&[VariantDescriptor]> {
        match &self.kind {
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => Some(variants.as_slice()),
            _ => None,
        }
    }

    /// Physical tag layout if this descriptor is an [`AdtKind::Enum`].
    #[must_use]
    pub const fn enum_tag_layout(&self) -> Option<&EnumTagLayout> {
        match &self.kind {
            TypeKind::Adt {
                kind: AdtKind::Enum { tag_layout, .. },
                ..
            } => Some(tag_layout),
            _ => None,
        }
    }

    /// Index of the canonical `Result::Ok` lang-item variant if this descriptor is `Result`.
    #[must_use]
    pub const fn result_ok_variant(&self) -> Option<VariantIdx> {
        match &self.kind {
            TypeKind::Adt {
                kind: AdtKind::Enum {
                    result_ok_variant, ..
                },
                ..
            } => *result_ok_variant,
            _ => None,
        }
    }
}

/// Width of a Rust integer type or direct physical enum tag.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum IntWidth {
    /// Append-only: postcard serializes this enum by index.
    W8,
    W16,
    W32,
    W64,
    W128,
}

impl IntWidth {
    /// Converts a bit width (`8`, `16`, `32`, `64`, or `128`) into an [`IntWidth`].
    #[must_use]
    pub const fn from_bits(bits: u32) -> Option<Self> {
        match bits {
            8 => Some(Self::W8),
            16 => Some(Self::W16),
            32 => Some(Self::W32),
            64 => Some(Self::W64),
            128 => Some(Self::W128),
            _ => None,
        }
    }

    /// Converts a byte width (`1`, `2`, `4`, `8`, or `16`) into an [`IntWidth`].
    #[must_use]
    pub const fn from_bytes(bytes: u8) -> Option<Self> {
        match bytes {
            1 => Some(Self::W8),
            2 => Some(Self::W16),
            4 => Some(Self::W32),
            8 => Some(Self::W64),
            16 => Some(Self::W128),
            _ => None,
        }
    }

    /// Bit width (`8`, `16`, `32`, `64`, or `128`).
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self {
            Self::W8 => 8,
            Self::W16 => 16,
            Self::W32 => 32,
            Self::W64 => 64,
            Self::W128 => 128,
        }
    }

    /// Byte width (`1`, `2`, `4`, `8`, or `16`).
    #[must_use]
    pub const fn bytes(self) -> u8 {
        match self {
            Self::W8 => 1,
            Self::W16 => 2,
            Self::W32 => 4,
            Self::W64 => 8,
            Self::W128 => 16,
        }
    }

    /// JavaScript representation of integers of this width: [`IntRepr::Number`] for `<= 32` bits
    /// and [`IntRepr::BigInt`] for `64`/`128` bits.
    #[must_use]
    pub const fn int_repr(self) -> IntRepr {
        match self {
            Self::W8 | Self::W16 | Self::W32 => IntRepr::Number,
            Self::W64 | Self::W128 => IntRepr::BigInt,
        }
    }

    /// Truncates `raw` to the low `self.bits()` bits.
    #[must_use]
    pub const fn truncate(self, raw: u128) -> u128 {
        match self {
            Self::W8 => raw & 0xff,
            Self::W16 => raw & 0xffff,
            Self::W32 => raw & 0xffff_ffff,
            Self::W64 => raw & 0xffff_ffff_ffff_ffff,
            Self::W128 => raw,
        }
    }

    /// Wraps `value` into the signed or unsigned range of `self`.
    #[must_use]
    pub const fn normalize(self, value: i128, signed: bool) -> i128 {
        if matches!(self, Self::W128) {
            return value;
        }
        let bits = self.bits();
        let truncated = self.truncate(value as u128);
        if signed && truncated & (1_u128 << (bits - 1)) != 0 {
            (truncated | !((1_u128 << bits) - 1)) as i128
        } else {
            truncated as i128
        }
    }

    /// Exact inclusive range of an integer of width `self` and signedness `signed`.
    #[must_use]
    pub const fn range(self, signed: bool) -> IntRange {
        match (signed, self) {
            (true, Self::W8) => IntRange::Signed(i8::MIN as i128, i8::MAX as i128),
            (true, Self::W16) => IntRange::Signed(i16::MIN as i128, i16::MAX as i128),
            (true, Self::W32) => IntRange::Signed(i32::MIN as i128, i32::MAX as i128),
            (true, Self::W64) => IntRange::Signed(i64::MIN as i128, i64::MAX as i128),
            (true, Self::W128) => IntRange::Signed(i128::MIN, i128::MAX),
            (false, Self::W8) => IntRange::Unsigned(0, u8::MAX as u128),
            (false, Self::W16) => IntRange::Unsigned(0, u16::MAX as u128),
            (false, Self::W32) => IntRange::Unsigned(0, u32::MAX as u128),
            (false, Self::W64) => IntRange::Unsigned(0, u64::MAX as u128),
            (false, Self::W128) => IntRange::Unsigned(0, u128::MAX),
        }
    }
}

/// Exact inclusive value range of a fixed-width Rust integer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IntRange {
    Signed(i128, i128),
    Unsigned(u128, u128),
}

/// Width of a Rust floating-point type.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum FloatWidth {
    /// Append-only: postcard serializes this enum by index.
    F16,
    F32,
    F64,
    F128,
}

impl FloatWidth {
    /// Converts a bit width (`16`, `32`, `64`, or `128`) into a [`FloatWidth`].
    #[must_use]
    pub const fn from_bits(bits: u32) -> Option<Self> {
        match bits {
            16 => Some(Self::F16),
            32 => Some(Self::F32),
            64 => Some(Self::F64),
            128 => Some(Self::F128),
            _ => None,
        }
    }

    /// Bit width (`16`, `32`, `64`, or `128`).
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self {
            Self::F16 => 16,
            Self::F32 => 32,
            Self::F64 => 64,
            Self::F128 => 128,
        }
    }

    /// Byte width (`2`, `4`, `8`, or `16`).
    #[must_use]
    pub const fn bytes(self) -> u8 {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
            Self::F64 => 8,
            Self::F128 => 16,
        }
    }
}

/// The structure of a type. Mirrors `ty::TyKind` after monomorphization and normalization.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum TypeKind {
    /// Append-only: postcard serializes this enum by index.
    Bool,
    Char,
    Integer {
        signed: bool,
        /// `isize`/`usize` report the target's pointer width ([`IntWidth::W32`] on
        /// `wasm32-unknown-unknown`).
        width: IntWidth,
    },
    Float(FloatWidth),
    Str,
    Never,
    Tuple(Vec<TypeId>),
    Array {
        element: TypeId,
        length: u64,
    },
    Slice(TypeId),
    Reference {
        pointee: TypeId,
        mutable: bool,
    },
    RawPointer {
        pointee: TypeId,
        mutable: bool,
    },
    /// A struct, enum, union, or opaque nominal ADT.
    Adt {
        def: DefinitionId,
        /// Type arguments only, in declaration order (lifetimes and consts are dropped).
        args: Vec<TypeId>,
        abi: NominalAbi,
        boundary: PinnedBoundary,
        kind: AdtKind,
    },
    /// The pattern is representationally its base type (`value::peel_pattern`).
    Pattern(TypeId),
    /// A type this schema does not describe further (bound variables, placeholders, aliases that
    /// survived normalization). Never has fields the lowering can name.
    Opaque,
    /// The zero-sized type of one function item. `sig` is the monomorphic signature.
    ///
    /// `instance` is the item the type **resolves to**, with the JavaScript name emitted for it.
    /// It is what a `ReifyFnPointer` coercion and `const_eval_select` name, and it is not
    /// recoverable from `def`: `def` may be a *trait* method, which resolves to the impl's body
    /// only through rustc's `Instance::resolve`. `None` when the type does not resolve to one
    /// monomorphic item.
    FnDef {
        def: DefinitionId,
        sig: SigId,
        instance: Option<super::semantic::DirectItemRef>,
    },
    FnPtr {
        sig: SigId,
    },
    /// `dyn Principal<Args> + Auto..`. `principal` is `None` for `dyn Send`-shaped objects, whose
    /// vtable is the three common header entries only.
    Dynamic {
        principal: Option<super::semantic::TraitRefKey>,
        auto: Vec<DefinitionId>,
    },
    /// A closure environment: a JavaScript array of the captured values, in capture order.
    ///
    /// `fn_pointer_shim` is the `FnOnce::call_once` shim a `ClosureFnPointer` coercion names
    /// (`Instance::resolve_closure(.., ClosureKind::FnOnce)`), with the JavaScript name emitted
    /// for it. Only rustc can resolve it — the shim's definition is the trait method's, not the
    /// closure's — so the producer records it. `None` when the closure does not coerce.
    Closure {
        def: DefinitionId,
        upvars: Vec<TypeId>,
        fn_pointer_shim: Option<super::semantic::DirectItemRef>,
    },
    /// A coroutine after `StateTransform`, which is an enum in everything but `TyKind`: its
    /// states are variants and its saved locals are per-variant fields ([`WireEnumRepr::State`]).
    Coroutine(CoroutineDesc),
    CoroutineClosure {
        def: DefinitionId,
        upvars: Vec<TypeId>,
    },
    /// An `extern type`.
    Foreign(DefinitionId),
}

/// Dense index into [`CoroutineDesc::saved_locals`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct SavedLocalId(pub u32);

impl Idx for SavedLocalId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("SavedLocalId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// One saved local slot shared across states of a [`CoroutineDesc`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SavedLocal {
    /// Interned JavaScript property key (`"$s{id}"`) under which this saved local is stored on
    /// the coroutine object, stored once per saved local so projections never format keys at
    /// lowering time.
    pub key: StrId,
    /// Monomorphic Rust type of the saved local.
    pub ty: TypeId,
}

/// Single-source descriptor of a coroutine after `StateTransform`.
///
/// Replaces the 4 redundant parallel arrays (`saved_locals`, `states`, `variants`,
/// `saved_local_keys`), making state/variant/field-type disagreement unrepresentable by
/// construction.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CoroutineDesc {
    pub def: DefinitionId,
    /// The layout prefix: captured values, exactly a closure's, keyed by index.
    pub upvars: Vec<TypeId>,
    /// Every `CoroutineSavedLocal` the layout names, indexed by [`SavedLocalId`]. Storage of a
    /// saved local is SHARED between the states that hold it, so its identity is this index and
    /// never a per-state field position.
    pub saved_locals: IndexVec<SavedLocalId, SavedLocal>,
    /// Per state (variant), the saved locals it holds in state field order. `states.len()` is the
    /// number of states; the three fixed states (unresumed, returned, poisoned) are included.
    pub states: Vec<Vec<SavedLocalId>>,
}

/// One field of a struct, union, enum variant, tuple, array, or closure environment.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FieldDescriptor {
    pub key: FieldKey,
    pub ty: TypeId,
    /// The layout offset in bytes; `0` when the containing type has no computable layout
    /// (`LayoutFacts::size` is `None`).
    pub offset: u64,
}

/// How a field of an aggregate is reached in JavaScript.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum FieldKey {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// An object property, `base.name`. The name is `names.rs::field_name`'s: a numeric field
    /// name is prefixed `_` (`_0`), a field literally called `TAG` becomes `TAG_`, anything else
    /// is sanitized to an identifier.
    Name(StrId),
    /// An array element, `base[i]` (tuples, closure upvars, coroutine upvars).
    Index(u32),
    /// The field *is* the aggregate: the one field of a transparent wrapper, reached by doing
    /// nothing at all. Reading `mu.value` is reading `mu`, and writing it is writing `mu` —
    /// including a union's zero sized arm, whose value is `undefined`, which is exactly what
    /// `MaybeUninit::uninit()` owes. Every field of a zero-sized aggregate is also this key.
    Transparent,
}

/// Sizedness, byte size/prefix, and non-zero alignment from `tcx.layout_of`.
///
/// Makes contradictory combinations (`Sized` + `Unsized`, `align: 0`, `zst && size != 0`,
/// `one_zst && align != 1`) unrepresentable at compile time.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum LayoutShape {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// A sized type with a computable layout. Zero-sized iff `size == 0`; 1-ZST iff
    /// `size == 0 && align.get() == 1`.
    Sized { size: u64, align: NonZeroU64 },
    /// An unsized type with a computable layout. `prefix_size` is the unpadded byte offset where
    /// the unsized tail begins (`0` for slices, `str`, and `dyn Trait`; the tail field's offset
    /// for a struct with an unsized tail).
    Unsized { prefix_size: u64, align: NonZeroU64 },
    /// A type whose layout could not be computed (`tcx.layout_of` failed), preserving whether
    /// `ty.is_sized` reported it as sized.
    Unknown { sized: bool },
}

impl Default for LayoutShape {
    fn default() -> Self {
        Self::Unknown { sized: false }
    }
}

/// Destructor requirements for a type, making `has_own_drop && !needs_drop` unrepresentable.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum DropKind {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// Dropping values of this type is a no-op.
    #[default]
    None,
    /// No `Drop`/`AsyncDrop` impl on this type itself, but at least one field/element needs drop.
    Structural,
    /// This ADT directly defines a synchronous or asynchronous destructor (`has_dtor` /
    /// `async_destructor`), which implies [`Self::needs_drop`] is `true`.
    Own,
}

impl DropKind {
    /// Whether dropping a value runs any destructor, its own or inherited through fields.
    #[must_use]
    pub const fn needs_drop(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Whether this ADT directly defines a synchronous or asynchronous destructor.
    #[must_use]
    pub const fn has_own_drop(self) -> bool {
        matches!(self, Self::Own)
    }
}

/// Layout facts, from `tcx.layout_of` where a layout exists.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct LayoutFacts {
    pub shape: LayoutShape,
    pub drop: DropKind,
}

impl LayoutFacts {
    /// Constructs sized layout facts with `size`, `align`, and [`DropKind::None`].
    #[must_use]
    pub const fn sized(size: u64, align: NonZeroU64) -> Self {
        Self {
            shape: LayoutShape::Sized { size, align },
            drop: DropKind::None,
        }
    }

    /// Constructs 1-aligned zero-sized layout facts (`size = 0, align = 1`, [`DropKind::None`]).
    #[must_use]
    pub const fn zst() -> Self {
        Self::sized(0, NonZeroU64::MIN)
    }

    /// Constructs unsized layout facts with `prefix_size`, `align`, and [`DropKind::None`].
    #[must_use]
    pub const fn unsized_layout(prefix_size: u64, align: NonZeroU64) -> Self {
        Self {
            shape: LayoutShape::Unsized { prefix_size, align },
            drop: DropKind::None,
        }
    }

    /// Constructs unknown-layout facts preserving whether the type is sized.
    #[must_use]
    pub const fn unknown(sized: bool) -> Self {
        Self {
            shape: LayoutShape::Unknown { sized },
            drop: DropKind::None,
        }
    }

    /// Returns a copy with `drop` set to the given [`DropKind`].
    #[must_use]
    pub const fn with_drop(mut self, drop: DropKind) -> Self {
        self.drop = drop;
        self
    }

    /// Size in bytes for a sized type with a computable layout.
    #[must_use]
    pub const fn size(&self) -> Option<u64> {
        match self.shape {
            LayoutShape::Sized { size, .. } => Some(size),
            LayoutShape::Unsized { .. } | LayoutShape::Unknown { .. } => None,
        }
    }

    /// Sized-prefix byte offset for an unsized type with a computable layout.
    #[must_use]
    pub const fn unsized_prefix(&self) -> Option<u64> {
        match self.shape {
            LayoutShape::Unsized { prefix_size, .. } => Some(prefix_size),
            LayoutShape::Sized { .. } | LayoutShape::Unknown { .. } => None,
        }
    }

    /// ABI alignment in bytes when a layout exists (always `>= 1`).
    #[must_use]
    pub const fn align(&self) -> Option<u64> {
        match self.shape {
            LayoutShape::Sized { align, .. } | LayoutShape::Unsized { align, .. } => {
                Some(align.get())
            }
            LayoutShape::Unknown { .. } => None,
        }
    }

    /// Non-zero ABI alignment when a layout exists.
    #[must_use]
    pub const fn align_nz(&self) -> Option<NonZeroU64> {
        match self.shape {
            LayoutShape::Sized { align, .. } | LayoutShape::Unsized { align, .. } => Some(align),
            LayoutShape::Unknown { .. } => None,
        }
    }

    /// Whether the type is statically sized.
    #[must_use]
    pub const fn is_sized(&self) -> bool {
        match self.shape {
            LayoutShape::Sized { .. } => true,
            LayoutShape::Unsized { .. } => false,
            LayoutShape::Unknown { sized } => sized,
        }
    }

    /// Whether values of the type occupy no space, and so are `undefined` in JavaScript.
    #[must_use]
    pub const fn is_zst(&self) -> bool {
        matches!(self.shape, LayoutShape::Sized { size: 0, .. })
    }

    /// Whether the type is a 1-ZST (zero size, alignment 1).
    #[must_use]
    pub const fn is_1zst(&self) -> bool {
        matches!(self.shape, LayoutShape::Sized { size: 0, align } if align.get() == 1)
    }

    /// Whether dropping a value runs any destructor, its own or inherited through fields.
    #[must_use]
    pub const fn needs_drop(&self) -> bool {
        self.drop.needs_drop()
    }

    /// Whether this ADT directly defines a synchronous or asynchronous destructor.
    #[must_use]
    pub const fn has_own_drop(&self) -> bool {
        self.drop.has_own_drop()
    }
}

/// A function signature: what `fn_sig` said after monomorphization.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct SigDescriptor {
    pub inputs: Vec<TypeId>,
    pub output: TypeId,
    pub abi: SigAbi,
    /// Whether the callee takes a trailing caller `Location` parameter.
    pub track_caller: bool,
    /// Whether the signature may unwind (`fn` and not `-C panic=abort`-declared nounwind).
    pub unwind: bool,
}

impl SigDescriptor {
    /// For `extern "rust-call"`, the arity of the tuple the trailing input spreads into. Always
    /// `None` for non-`RustCall` signatures.
    #[must_use]
    pub const fn spread_arity(&self) -> Option<u16> {
        self.abi.spread_arity()
    }
}

/// Calling convention of a [`SigDescriptor`].
///
/// `spread_arity` is carried exclusively on [`Self::RustCall`] so non-`rust-call` signatures can
/// never attach tuple-spread metadata.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum SigAbi {
    /// Append-only: postcard serializes this enum by index.
    Rust,
    /// `extern "rust-call"`: `spread_arity` is the arity of the trailing tuple input spread into
    /// individual arguments (`None` when the trailing input is not a tuple).
    RustCall {
        spread_arity: Option<u16>,
    },
    C,
    Other(StrId),
}

impl SigAbi {
    /// For `extern "rust-call"`, the arity of the trailing tuple input spread into arguments.
    #[must_use]
    pub const fn spread_arity(self) -> Option<u16> {
        match self {
            Self::RustCall { spread_arity } => spread_arity,
            Self::Rust | Self::C | Self::Other(_) => None,
        }
    }
}

/// The signature table, indexed by [`SigId`].
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct SigTable {
    pub descriptors: InternPool<SigId, SigDescriptor>,
}

impl SigTable {
    #[inline]
    pub fn get(&self, id: SigId) -> Option<&SigDescriptor> {
        self.descriptors.get_id(id)
    }

    /// Interns `sig`, returning its existing [`SigId`] if already present.
    pub fn intern(&mut self, sig: SigDescriptor) -> SigId {
        self.descriptors.intern(sig)
    }

    /// Number of interned signatures.
    pub fn len(&self) -> usize {
        self.descriptors.len()
    }

    /// Whether the signature table is empty.
    pub fn is_empty(&self) -> bool {
        self.descriptors.is_empty()
    }

    pub fn iter(&self) -> InternPoolIter<'_, SigDescriptor> {
        self.descriptors.iter()
    }

    pub fn iter_from(&self, start: usize) -> InternPoolIter<'_, SigDescriptor> {
        self.descriptors.iter_from(start)
    }

    /// Truncates the signature table to `len` entries, keeping its lookup index in sync.
    pub fn truncate(&mut self, len: usize) {
        self.descriptors.truncate(len);
    }
}
