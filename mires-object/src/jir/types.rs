//! Type descriptors: every `tcx`-derived fact the JavaScript lowering asks of a type, computed
//! once by the producer and queried here via [`TypeTable`] helpers without a `TyCtxt`.
//!
//! The table is crate-scope (one per object, section S1) and serialized sorted by [`TypeId`],
//! which is the stable `type_id_hash` rustc assigns a monomorphic type. Every `TypeId` a body
//! mentions must resolve in the table; [`TypeTable::verify`] checks the table's own references and
//! `Body::verify` the body's.

use std::collections::BTreeSet;
use std::hash::{BuildHasher, Hasher};
use std::num::NonZeroU64;
use std::sync::Arc;

use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::index_vec::{Idx, IndexVec};

use super::interns::{InternPool, InternPoolIter, SigId, StrId};
use super::semantic::DefinitionId;
use super::verify::VerifyError;

/// Stable identity of a monomorphic Rust type: rustc's `type_id_hash`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct TypeId(pub u128);

/// One type: its structure, its layout, and the JavaScript representation facts the lowering keys
/// on. Nominal ADT metadata lives strictly inside [`TypeKind::Adt`] so primitives, slices, arrays,
/// pointers, tuples, closures, and coroutines never carry dead ADT-only metadata.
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
    /// Nominal ADT metadata when this descriptor is a [`TypeKind::Adt`].
    #[must_use]
    pub const fn adt_meta(&self) -> Option<&AdtMeta> {
        match &self.kind {
            TypeKind::Adt { meta, .. } => Some(meta),
            _ => None,
        }
    }

    /// Mutable nominal ADT metadata when this descriptor is a [`TypeKind::Adt`].
    pub fn adt_meta_mut(&mut self) -> Option<&mut AdtMeta> {
        match &mut self.kind {
            TypeKind::Adt { meta, .. } => Some(meta),
            _ => None,
        }
    }

    /// The representation candidate tag (`None` for non-ADT types).
    #[must_use]
    pub const fn candidate(&self) -> RepresentationCandidate {
        match self.adt_meta() {
            Some(meta) => meta.candidate,
            None => RepresentationCandidate::None,
        }
    }

    /// The nominal ABI (`NominalAbi::Rust` for non-ADT types).
    #[must_use]
    pub const fn abi(&self) -> NominalAbi {
        match self.adt_meta() {
            Some(meta) => meta.abi,
            None => NominalAbi::Rust,
        }
    }

    /// The pinned host boundary classification (`PinnedBoundary::None` for non-ADT types).
    #[must_use]
    pub const fn boundary(&self) -> PinnedBoundary {
        match self.adt_meta() {
            Some(meta) => meta.boundary,
            None => PinnedBoundary::None,
        }
    }

    /// The allocator identity (`AllocatorIdentity::NotApplicable` for non-ADT types).
    #[must_use]
    pub const fn allocator(&self) -> AllocatorIdentity {
        match self.adt_meta() {
            Some(meta) => meta.allocator,
            None => AllocatorIdentity::NotApplicable,
        }
    }

    /// The standard iterator identity (`IteratorIdentity::None` for non-ADT types).
    #[must_use]
    pub const fn iterator(&self) -> IteratorIdentity {
        match self.adt_meta() {
            Some(meta) => meta.iterator,
            None => IteratorIdentity::None,
        }
    }

    /// The canonical JS↔Rust boundary kind (`BoundaryKind::None` for non-ADT types).
    #[must_use]
    pub const fn boundary_kind(&self) -> BoundaryKind {
        match self.adt_meta() {
            Some(meta) => meta.boundary_kind,
            None => BoundaryKind::None,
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
            } => Some(fields),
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
            } => Some(fields),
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
            } => Some(variants),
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
    pub const fn result_ok_variant(&self) -> Option<u32> {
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
        kind: AdtKind,
        meta: AdtMeta,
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
    /// `dyn Principal + Auto..`. `principal` is `None` for `dyn Send`-shaped objects, whose vtable
    /// is the three common header entries only.
    Dynamic {
        principal: Option<DefinitionId>,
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

/// The Rust nominal structure of a [`TypeKind::Adt`].
///
/// Separates struct, union, enum, and opaque ADTs at the type level so enum-only metadata
/// (`variants`, `tag_layout`, `result_ok_variant`, `tag_key`) can never attach to a struct/union
/// and structs/unions can never hold multiple variants.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum AdtKind {
    /// Append-only: postcard serializes this enum by index.
    Struct {
        /// The struct's short Rust name (what rustc names its single variant).
        name: StrId,
        /// Fields in declaration order, each with the key the JavaScript object holds it under.
        fields: Vec<FieldDescriptor>,
    },
    Union {
        /// The union's short Rust name.
        name: StrId,
        /// Fields in declaration order, each with the key the JavaScript object holds it under.
        fields: Vec<FieldDescriptor>,
    },
    Enum {
        /// Variants in declaration order.
        variants: Vec<VariantDescriptor>,
        /// Physical tag encoding in Rust memory layout (`None`, `Direct`, or `Niche`).
        tag_layout: EnumTagLayout,
        /// Index of the canonical `Result::Ok` lang-item variant, if this enum is `Result`.
        result_ok_variant: Option<u32>,
        /// Optional custom JavaScript discriminant property name for tagged enums
        /// (`#[js_export(tag = "kind")]` / `EXPORT_TAG_CONST_NAME`). `None` uses the default
        /// `"TAG"`.
        tag_key: Option<StrId>,
    },
    /// An opaque nominal ADT whose fields/variants are not described further.
    Opaque,
}

/// Physical tag layout of an [`AdtKind::Enum`] from `tcx.layout_of`.
///
/// Makes mixed physical direct-tag facts across variants, out-of-range tag byte widths, and
/// simultaneous direct + niche tags unrepresentable at compile time.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum EnumTagLayout {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// Single-variant, uninhabited, or no computable layout: no physical tag is stored.
    #[default]
    None,
    /// Direct physical tag of uniform width stored in memory. Each variant's physical tag bits
    /// are `width.truncate(variant.logical_discr as u128)`.
    Direct(IntWidth),
    /// Niche tag encoding inside an untagged variant's scalar field.
    Niche(Niche),
}

impl EnumTagLayout {
    /// Returns the uniform direct tag width, if this enum uses a direct physical tag.
    #[must_use]
    pub const fn direct_width(&self) -> Option<IntWidth> {
        match self {
            Self::Direct(width) => Some(*width),
            Self::None | Self::Niche(_) => None,
        }
    }

    /// Returns the truncated physical direct-tag bit pattern for a variant with `logical_discr`,
    /// or `None` for untagged/niche layouts.
    #[must_use]
    pub const fn direct_bits(&self, logical_discr: i128) -> Option<u128> {
        match self {
            Self::Direct(width) => Some(width.truncate(logical_discr as u128)),
            Self::None | Self::Niche(_) => None,
        }
    }

    /// Returns the niche facts when this enum uses a niche encoding.
    #[must_use]
    pub const fn niche(&self) -> Option<&Niche> {
        match self {
            Self::Niche(niche) => Some(niche),
            Self::None | Self::Direct(_) => None,
        }
    }

    /// Whether this enum has neither a physical direct tag nor a niche encoding (`Variants::Single`,
    /// uninhabited, or no layout).
    #[must_use]
    pub const fn is_untagged(&self) -> bool {
        matches!(self, Self::None)
    }
}

/// One variant of an [`AdtKind::Enum`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct VariantDescriptor {
    /// The variant's Rust name; the JavaScript tag literal of a tagged enum.
    pub name: StrId,
    /// Fields in declaration order, each with the key the JavaScript object holds it under.
    pub fields: Vec<FieldDescriptor>,
    /// The discriminant `discriminant_for_variant` reports, re-signed through the enum's repr
    /// type: what `E::A as i32` and `mem::discriminant` observe.
    pub logical_discr: i128,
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

/// A niche tag encoding: `untagged_variant` is the variant whose payload occupies the niche
/// field, every other variant is spelled as an invalid bit pattern of that field.
///
/// The JavaScript value model never uses a niche (a niche enum is still `{ TAG, .. }`), but the
/// facts are needed to read a niche enum out of constant memory and to reason about
/// `Option<&T>`/`Option<NonZero>` candidates.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Niche {
    pub untagged_variant: u32,
    /// The path of field indices from the enum down to the scalar holding the niche.
    pub niche_field: Vec<u32>,
    /// The bit pattern of the first niche variant (`niche_variants.start()` maps to it).
    pub niche_start: u128,
    /// The valid range of the niche scalar for the untagged variant, `(start, end)` inclusive
    /// and possibly wrapping.
    pub valid_range: (u128, u128),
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

/// Nominal metadata attached strictly to [`TypeKind::Adt`] descriptors: representation candidate,
/// nominal ABI, host boundary pinning, allocator identity, standard iterator identity, and
/// canonical JS↔Rust boundary classification.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AdtMeta {
    pub candidate: RepresentationCandidate,
    pub abi: NominalAbi,
    pub boundary: PinnedBoundary,
    pub allocator: AllocatorIdentity,
    pub iterator: IteratorIdentity,
    pub boundary_kind: BoundaryKind,
}

impl Default for AdtMeta {
    fn default() -> Self {
        Self {
            candidate: RepresentationCandidate::None,
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            allocator: AllocatorIdentity::NotApplicable,
            iterator: IteratorIdentity::None,
            boundary_kind: BoundaryKind::None,
        }
    }
}

/// Canonical JS↔Rust FFI boundary classification computed once from `rustc` (`TyCtxt`)
/// and shared by `.d.mts` synthesis (`backend/src/dts.rs`) and link-time boundary marshaling
/// (`mires-link/src/lower/js/export_boundary.rs`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum BoundaryKind {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// Ordinary Rust type with no special boundary container or host handle identity.
    #[default]
    None,
    /// `alloc::string::String` (`std::string::String`).
    String,
    /// `alloc::vec::Vec<T, A>` (`std::vec::Vec`).
    Vec,
    /// `core::option::Option<T>` (`std::option::Option`).
    Option,
    /// `core::result::Result<T, E>` (`std::result::Result`).
    Result,
    /// `alloc::boxed::Box<T, A>` (`std::boxed::Box`).
    Box,
    /// `std::collections::HashMap<K, V, S>` or `mires_std::collections::HashMap<K, V, S>`.
    StdHashMap,
    /// `mires_js::collections::HashMap<K, V>` (host `Map`-backed map).
    HostHashMap,
    /// `alloc::collections::BTreeMap<K, V, A>` (`std::collections::BTreeMap`).
    BTreeMap,
    /// `std::collections::HashSet<T, S>` or `mires_std::collections::HashSet<T, S>`.
    StdHashSet,
    /// `mires_js::collections::HashSet<T>` (host `Map`-backed set).
    HostHashSet,
    /// `alloc::collections::BTreeSet<T, A>` (`std::collections::BTreeSet`).
    BTreeSet,
    /// `mires_js::JsMapEntries<K, V>` transparent adapter (`Vec<(K, V)>`).
    JsMapEntries,
    /// `mires_js::JsBTreeMapEntries<K, V>` transparent adapter (`Vec<(K, V)>`).
    JsBTreeMapEntries,
    /// `mires_js::JsSetEntries<T>` transparent adapter (`Vec<T>`).
    JsSetEntries,
    /// `mires_js::JsBTreeSetEntries<T>` transparent adapter (`Vec<T>`).
    JsBTreeSetEntries,
    /// `mires_js::JsValue` or `mires_js::HostHandle` (TS `unknown`, runtime identity).
    HostAny,
    /// `mires_js::JsString` (TS `string`, runtime identity).
    JsString,
    /// `mires_js::JsArray<T>` (TS `T[]`, runtime identity).
    JsArray,
    /// `mires_js::JsUint8Array` (TS `Uint8Array`, runtime identity).
    JsUint8Array,
    /// `mires_js::JsFn<Args, Ret>` (TS `(...args) => Ret`, runtime identity).
    JsFn,
    /// `mires_js::Promise` (TS `Promise<unknown>`, runtime identity).
    Promise,
    /// `mires_js::TypedPromise<R>` (TS `Promise<R>`, runtime identity).
    TypedPromise,
    /// User/framework `#[js_opaque]` or `#[js_opaque(ts = "...")]` handle (runtime identity).
    Opaque,
    /// `mires_js::JsObject` (TS `Record<string, unknown>`, runtime identity).
    JsObject,
    /// `mires_js::HostBox<T>` (GC-owned Rust value handle, runtime identity).
    HostBox,
    /// `mires::DisposableCallback<Args, Ret>` (disposable JS function handle, runtime identity).
    DisposableCallback,
    /// `mires::JsCallback<Args, Ret>` (boundary-marshaled JS function handle, runtime identity).
    JsCallback,
}

/// Default-value fallback policy for an included wire field (`#[js(default)]`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum ExportFieldDefault {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// Required on JS input (no fallback).
    #[default]
    Required,
    /// `#[js(default)]`: construct via the resolved monomorphic `<FieldTy as Default>::default`
    /// item when absent/`undefined`/`null` on JS input (`None` if `Default` could not be resolved).
    Default(Option<super::semantic::DirectItemRef>),
}

/// Per-field export/codec policy stored in [`ExportSchema::fields`] for ADTs carrying
/// `#[js(...)]` / `#[js_export(...)]` field directives.
///
/// Makes contradictory combinations (`skip && skip_if_none`, `skip && rename`, and an orphan
/// `default_fn` without `Omit` or `Default`) unrepresentable at compile time.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ExportFieldPolicy {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// `#[js(skip)]`: omit from JS output and construct via `default_fn` on JS input.
    Omit {
        default_fn: Option<super::semantic::DirectItemRef>,
    },
    /// Present on the JS wire with optional rename, `#[js(default)]` fallback, and
    /// `#[js(skip_serializing_if_none)]` omission.
    Wire {
        /// Explicit JavaScript wire property name override when it differs from the internal JS
        /// object property key (for example `kebab-case` `"user-name"` or `"TAG"`).
        rename: Option<StrId>,
        /// Optional `#[js(default)]` input fallback.
        default: ExportFieldDefault,
        /// `#[js(skip_serializing_if_none)]`: omit property on JS output when value is
        /// `Option::None`.
        skip_if_none: bool,
    },
}

impl Default for ExportFieldPolicy {
    fn default() -> Self {
        Self::Wire {
            rename: None,
            default: ExportFieldDefault::Required,
            skip_if_none: false,
        }
    }
}

impl ExportFieldPolicy {
    /// Whether this policy carries no overrides at all (included, unrenamed, required, never
    /// omitted on `None`).
    #[must_use]
    pub const fn is_default_policy(&self) -> bool {
        matches!(
            self,
            Self::Wire {
                rename: None,
                default: ExportFieldDefault::Required,
                skip_if_none: false,
            }
        )
    }

    /// Whether this field is omitted from JS output (`#[js(skip)]`).
    #[must_use]
    pub const fn is_omit(&self) -> bool {
        matches!(self, Self::Omit { .. })
    }

    /// Explicit JS wire property name override, if included and renamed.
    #[must_use]
    pub const fn rename(&self) -> Option<StrId> {
        match self {
            Self::Wire { rename, .. } => *rename,
            Self::Omit { .. } => None,
        }
    }

    /// Whether this wire field falls back to `Default::default` when absent/nullish on JS input.
    #[must_use]
    pub const fn is_default(&self) -> bool {
        matches!(
            self,
            Self::Wire {
                default: ExportFieldDefault::Default(_),
                ..
            }
        )
    }

    /// Whether this wire field is omitted from JS output when its value is `Option::None`.
    #[must_use]
    pub const fn skip_if_none(&self) -> bool {
        matches!(
            self,
            Self::Wire {
                skip_if_none: true,
                ..
            }
        )
    }

    /// Resolved monomorphic `<FieldTy as Default>::default` item reference, if present.
    #[must_use]
    pub const fn default_fn(&self) -> Option<super::semantic::DirectItemRef> {
        match self {
            Self::Omit { default_fn }
            | Self::Wire {
                default: ExportFieldDefault::Default(default_fn),
                ..
            } => *default_fn,
            Self::Wire {
                default: ExportFieldDefault::Required,
                ..
            } => None,
        }
    }
}

/// Per-ADT export/codec metadata stored out-of-line in
/// [`super::interns::Interns::export_schemas`] beside [`TypeTable`].
///
/// Preserves declaration order for JS/TS emission while rejecting duplicate variant indices,
/// duplicate `(variant, field)` entries, and duplicate wire property renames within a variant.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExportSchema {
    /// Per-variant JavaScript tag name overrides keyed by variant index (`0..variants.len()`).
    /// Variants absent from this list use `VariantDescriptor::name`.
    pub variant_names: Vec<(u32, StrId)>,
    /// Per-field policy overrides keyed by `(variant_index, field_index)` (structs use `0`),
    /// preserving declaration order.
    pub fields: Vec<(u32, u32, ExportFieldPolicy)>,
}

impl ExportSchema {
    /// Constructs an [`ExportSchema`] preserving declaration order after verifying that all
    /// variant indices, `(variant, field)` keys, and per-variant wire renames are unique.
    pub fn try_new(
        variant_names: Vec<(u32, StrId)>,
        fields: Vec<(u32, u32, ExportFieldPolicy)>,
    ) -> Result<Self, VerifyError> {
        let schema = Self {
            variant_names,
            fields,
        };
        schema.verify_keys()?;
        Ok(schema)
    }

    /// Verifies that no variant index, `(variant, field)` key, or per-variant wire property
    /// rename is duplicated.
    pub fn verify_keys(&self) -> Result<(), VerifyError> {
        let mut seen_variants = BTreeSet::new();
        for &(v_idx, _) in &self.variant_names {
            if !seen_variants.insert(v_idx) {
                return Err(VerifyError::new(format!(
                    "late-IR export schema has duplicate variant rename for variant {v_idx}"
                )));
            }
        }
        let mut seen_fields = BTreeSet::new();
        let mut seen_renames = BTreeSet::new();
        for &(v_idx, f_idx, policy) in &self.fields {
            if !seen_fields.insert((v_idx, f_idx)) {
                return Err(VerifyError::new(format!(
                    "late-IR export schema has duplicate field policy for ({v_idx}, {f_idx})"
                )));
            }
            if let Some(rename) = policy.rename() {
                if !seen_renames.insert((v_idx, rename)) {
                    return Err(VerifyError::new(format!(
                        "late-IR export schema has duplicate wire rename string {} in variant {v_idx}",
                        rename.0
                    )));
                }
            }
        }
        Ok(())
    }

    /// Whether this schema has no variant renames or field overrides.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.variant_names.is_empty() && self.fields.is_empty()
    }

    /// Returns the JavaScript tag name override for `variant`, if any.
    #[must_use]
    pub fn variant_name(&self, variant: u32) -> Option<StrId> {
        self.variant_names
            .iter()
            .find_map(|&(idx, name)| (idx == variant).then_some(name))
    }

    /// Returns the field policy override for `(variant, field)`, if any.
    #[must_use]
    pub fn field(&self, variant: u32, field: u32) -> Option<&ExportFieldPolicy> {
        self.fields
            .iter()
            .find_map(|(v, f, policy)| (*v == variant && *f == field).then_some(policy))
    }
}

/// Exact standard-library iterator identity supplied by rustc diagnostic items.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum IteratorIdentity {
    /// Append-only: postcard serializes this enum by index.
    None,
    Slice,
    Enumerate,
    Take,
    Skip,
    SliceMut,
}

/// The allocator carried by a heap-owning standard-library type.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum AllocatorIdentity {
    /// Append-only: postcard serializes this enum by index.
    NotApplicable,
    Global,
    Custom,
    Unknown,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum RepresentationCandidate {
    /// Append-only: postcard serializes this enum by index.
    None,
    Box,
    Vec,
    String,
    BTreeMap,
    /// ADT enum whose `PartialEq`, `Eq`, and `Hash` impls are `#[automatically_derived]` and
    /// recursively pure structural over all variant fields.
    StructuralEqEnum,
    /// `alloc::rc::Rc<T, Global>` candidate for whole-program zero-refcount GC lowering (`rcfree`).
    Rc,
    /// `alloc::sync::Arc<T, Global>` candidate for single-threaded zero-refcount GC lowering (`rcfree`).
    Arc,
    /// `core::cell::RefCell<T>` candidate for non-reentrant borrow-flag elision (`cell_form`).
    RefCell,
    /// `core::cell::Ref<'_, T>` shared borrow guard paired with [`Self::RefCell`].
    RefCellRef,
    /// `core::cell::RefMut<'_, T>` exclusive borrow guard paired with [`Self::RefCell`].
    RefCellRefMut,
    /// `std::sync::Mutex<T>` candidate for single-threaded non-reentrant lock elision (`cell_form`).
    Mutex,
    /// `std::sync::MutexGuard<'_, T>` exclusive lock guard paired with [`Self::Mutex`].
    MutexGuard,
    /// `std::sync::RwLock<T>` candidate for single-threaded non-reentrant lock elision (`cell_form`).
    RwLock,
    /// `std::sync::RwLockReadGuard<'_, T>` shared lock guard paired with [`Self::RwLock`].
    RwLockReadGuard,
    /// `std::sync::RwLockWriteGuard<'_, T>` exclusive lock guard paired with [`Self::RwLock`].
    RwLockWriteGuard,
}

impl RepresentationCandidate {
    /// Whether this tag marks a container/wrapper whose JS carrier may be replaced by a
    /// non-canonical native representation (`Box`, `Vec`, `String`, `BTreeMap`). Pure semantic
    /// tags (`StructuralEqEnum`) and opportunistic Phase-B1 candidates (`Rc`/`Arc`/`RefCell`
    /// family, which keep ordinary layout, newtype erasure, and ABI flattening unless committed
    /// by `plan::rc_cell`) return `false`.
    pub const fn is_special_repr(self) -> bool {
        matches!(self, Self::Box | Self::Vec | Self::String | Self::BTreeMap)
    }

    /// Whether this tag belongs to the `rcfree`/`cell_form` candidate family.
    pub const fn is_rc_cell(self) -> bool {
        matches!(
            self,
            Self::Rc
                | Self::Arc
                | Self::RefCell
                | Self::RefCellRef
                | Self::RefCellRefMut
                | Self::Mutex
                | Self::MutexGuard
                | Self::RwLock
                | Self::RwLockReadGuard
                | Self::RwLockWriteGuard
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum NominalAbi {
    /// Append-only: postcard serializes this enum by index.
    Rust,
    C,
    Transparent,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum PinnedBoundary {
    /// Append-only: postcard serializes this enum by index.
    None,
    Host,
}

/// JavaScript representation facts precomputed from `tcx` (see each field). Every fact describes
/// the type's runtime JS representation: a transparent wrapper carries the facts of the type it
/// peels to.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct JsFacts {
    /// `Some` for an integer type (after peeling patterns and transparent wrappers).
    pub int: Option<IntFacts>,
    /// Whether a reference to a place of this type is the place's own JS value (and `Deref` a
    /// no-op).
    ///
    /// Everything except the JS primitives is indirect. A pointer — a reference or a raw one — is
    /// **direct**, and deliberately so: a `{ buf, off }` slot record is an object, but an
    /// immutable one with no identity worth preserving. Treating it as indirect is what used to
    /// make `*p = q` on a `&mut &mut T` overwrite the *pointee* of `*p` instead of re-pointing
    /// `*p`. A **transparent union is direct**, whatever its field is: `MaybeUninit::uninit()` is
    /// `undefined`, so a value of one may be *nothing at all*, and a reference that is "the object
    /// itself" has nowhere to point when there is no object. An enum whose every variant is
    /// fieldless is a number or a string ([`EnumRepr`]) and so is **direct** for the same reason a
    /// `bool` is; a reference to a local of one therefore needs the local boxed.
    pub is_indirect: bool,
    /// Whether `Operand::Copy` of this type has to clone the JS object rather than alias it.
    ///
    /// True for structs, unions, tuples with fields, arrays, closure environments, and enums with
    /// an object form. References are deliberately excluded: copying a `&mut T` must keep
    /// aliasing the same slot. So is a `Box`, which is an owning handle to one allocation rather
    /// than a value to duplicate. So is a primitive enum: a number or a string has nothing to
    /// share, and rebuilding one as an object would be a wrong answer rather than a wasteful one.
    /// Zero-sized types never need a clone. Asked after peeling transparent wrappers.
    pub needs_clone: bool,
    /// Whether a **union** is among the transparent wrappers this type peels through, so its
    /// value may be `undefined` (`MaybeUninit::uninit()`). A clone of such a value must test for
    /// `undefined` first, and the type is direct regardless of its field.
    pub crosses_transparent_union: bool,
    /// The one field a transparent aggregate is represented as: a union with exactly one
    /// non-zero-sized field, a `repr(transparent)` struct, a `Box<T, A>` with a zero-sized
    /// allocator, or a packed newtype whose size and field offset match its field's. `None` for
    /// an ordinary type.
    pub transparent: Option<TransparentField>,
    /// The type with every transparent wrapper (and pattern) peeled off: the type whose JavaScript
    /// representation a value of this type actually has. Equal to the type's own id when there is
    /// nothing to peel. Bounded at 16 levels.
    pub peeled: TypeId,
    /// The unsized tail of a struct that has one, with the index of the field holding it. A
    /// pointer to such a struct is a `{ ptr, meta }` fat pointer of its own
    /// ([`PointerForm::FatTail`]). `None` for sized types, slices, `str`, `dyn`, and enums.
    pub unsized_tail: Option<TransparentField>,
    /// Baseline wire-encoded enum representation (`Number`, `Tag`, or `State`), or `None` for a
    /// non-enum. Link-time specializations ([`SpecializedEnumRepr`]) live in [`TypeTable`]'s
    /// non-serialized overlay and are queried through [`TypeTable::enum_repr`].
    pub enum_repr: Option<WireEnumRepr>,
    /// The JavaScript shape of a pointer type (`Reference`, `RawPointer`, `FnPtr` are `None`;
    /// only reference/raw-pointer types carry one).
    pub pointer_form: Option<PointerForm>,
    /// Whether the type is a one-byte element (`u8`, `i8`, or a fieldless enum with a one-byte
    /// integer `repr`), so a buffer of them is a buffer of bytes and `len` in elements is `len`
    /// in bytes.
    pub byte_element: bool,
    /// The fields of a struct/union, tuple, array (one entry, the element, keyed `Index(0)`),
    /// closure or coroutine upvars — in field order with their JavaScript keys. Empty for enums
    /// (whose fields are per variant) and for non-aggregates.
    pub fields: Vec<FieldDescriptor>,
}

/// One field of a type that is the type's representation (transparent peel or unsized tail).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TransparentField {
    pub field: u32,
    pub ty: TypeId,
}

/// The signedness and width of an integer type. Its [`IntRepr`] is derived from [`Self::width`]
/// so width and representation can never contradict each other.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct IntFacts {
    pub signed: bool,
    pub width: IntWidth,
}

impl IntFacts {
    /// Bit width (`8`, `16`, `32`, `64`, or `128`).
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.width.bits()
    }

    /// Byte width (`1`, `2`, `4`, `8`, or `16`).
    #[must_use]
    pub const fn bytes(self) -> u8 {
        self.width.bytes()
    }

    /// JavaScript representation of this integer type (`Number` for `<= 32` bits, `BigInt` for
    /// `64`/`128` bits).
    #[must_use]
    pub const fn repr(self) -> IntRepr {
        self.width.int_repr()
    }
}

/// Which JavaScript numeric type holds a Rust integer.
///
/// A JS number is an `f64`, so it represents every integer up to 2^53 exactly and none above it.
/// That covers everything up to 32 bits, which is why `i32`/`u32` arithmetic is done in doubles
/// and truncated with `| 0` / `>>> 0`. 64 and 128 bit integers are `BigInt`s end to end.
/// `isize`/`usize` are *not* wide: the target is `wasm32-unknown-unknown`, so they are 32 bits.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum IntRepr {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// A JS number, truncated with the bitwise operators.
    Number,
    /// A JS `BigInt`, truncated with `BigInt.asIntN`/`BigInt.asUintN`.
    BigInt,
}

/// Wire-encoded enum representation emitted by `backend` and serialized in `.o` object files.
///
/// Link-time specializations ([`SpecializedEnumRepr`]) live exclusively outside the wire schema in
/// [`TypeTable`]'s non-serialized overlay, so `backend` can never construct or emit link-only
/// representations.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum WireEnumRepr {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// **The discriminant, as a plain JavaScript number.** A fieldless enum with an integer
    /// `repr` whose layout stores the discriminant directly (a niche is excluded).
    Number {
        /// The width of the discriminant's repr type.
        width: IntWidth,
        signed: bool,
    },
    /// **The variant's name, as a JavaScript string.** `fieldless` says where that string sits:
    /// a bare string when every variant is fieldless, or an object `{ TAG, .. }` when any variant
    /// carries fields.
    Tag {
        /// Whether every variant of the enum carries no fields.
        fieldless: bool,
    },
    /// **The state's index, as a plain JavaScript number under `TAG`.** Used for coroutines after
    /// `StateTransform`.
    State,
}

impl WireEnumRepr {
    /// Whether values with this baseline wire representation are JS primitives (number or string)
    /// when non-ZST.
    #[must_use]
    pub const fn is_primitive(self) -> bool {
        matches!(self, Self::Number { .. } | Self::Tag { fieldless: true })
    }
}

/// Link-time specialized enum representations installed by `mires-link`'s `enum_repr` pass.
///
/// Deliberately does NOT implement [`Serialize`] or [`Deserialize`] so link-only specializations
/// can never enter the `.o` wire schema:
///
/// ```compile_fail
/// fn assert_serializable<T: serde::Serialize>() {}
/// assert_serializable::<mires_object::jir::types::SpecializedEnumRepr>();
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpecializedEnumRepr {
    /// 2-variant null-niche representation: `none_variant` lowers directly to JS `null` and
    /// `some_variant` lowers directly to its single non-ZST payload value whenever `null` is not
    /// a valid inhabitant of that payload.
    NullNiche {
        none_variant: u32,
        some_variant: u32,
    },
    /// Dense integer discriminant representation: variant `i` uses integer `i` (`0, 1, 2, ...`)
    /// directly when `fieldless` is true or under `TAG` when `fieldless` is false.
    IntTag { fieldless: bool },
    /// 2-variant private-sentinel-niche representation: `none_variant` lowers directly to a
    /// private module-scope sentinel object (`const $sn = {};`) and `some_variant` lowers
    /// directly to its single non-ZST payload field (`some_field`).
    SentinelNiche {
        none_variant: u32,
        some_variant: u32,
        some_field: u32,
    },
    /// 2-variant unboxed-Ok / boxed-Err representation: `ok_variant` lowers directly to its
    /// single non-ZST payload field (`ok_field`), while `err_variant` wraps its single non-ZST
    /// payload (`err_field`, key `_0`) in `new $er(e)` discriminated via `v instanceof $er`.
    ErrBox {
        ok_variant: u32,
        ok_field: u32,
        err_variant: u32,
        err_field: u32,
    },
}

impl SpecializedEnumRepr {
    /// Returns `(none_variant, some_variant, some_field)` for a 2-variant niche encoding.
    #[must_use]
    pub const fn niche_variants(self) -> Option<(u32, u32, u32)> {
        match self {
            Self::NullNiche {
                none_variant,
                some_variant,
            } => Some((none_variant, some_variant, 0)),
            Self::SentinelNiche {
                none_variant,
                some_variant,
                some_field,
            } => Some((none_variant, some_variant, some_field)),
            Self::IntTag { .. } | Self::ErrBox { .. } => None,
        }
    }

    /// Returns `(ok_variant, ok_field, err_variant, err_field)` for an [`Self::ErrBox`] encoding.
    #[must_use]
    pub const fn err_box_variants(self) -> Option<(u32, u32, u32, u32)> {
        match self {
            Self::ErrBox {
                ok_variant,
                ok_field,
                err_variant,
                err_field,
            } => Some((ok_variant, ok_field, err_variant, err_field)),
            Self::NullNiche { .. } | Self::IntTag { .. } | Self::SentinelNiche { .. } => None,
        }
    }
}

/// Effective link-time enum representation observed by `mires-link` and `mires-interp`: either a
/// baseline [`WireEnumRepr`] or a link-time [`SpecializedEnumRepr`].
///
/// Deliberately does NOT implement [`Serialize`] or [`Deserialize`] so link-only variants can
/// never be serialized into `.o` object files:
///
/// ```compile_fail
/// fn assert_serializable<T: serde::Serialize>() {}
/// assert_serializable::<mires_object::jir::types::EnumRepr>();
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EnumRepr {
    /// **The discriminant, as a plain JavaScript number.**
    Number {
        /// The width of the discriminant's repr type.
        width: IntWidth,
        signed: bool,
    },
    /// **The variant's name, as a JavaScript string.**
    Tag {
        /// Whether every variant of the enum carries no fields.
        fieldless: bool,
    },
    /// **The state's index, as a plain JavaScript number under `TAG`.**
    State,
    /// Link-time specialized 2-variant null-niche representation.
    NullNiche {
        none_variant: u32,
        some_variant: u32,
    },
    /// Link-time specialized dense integer discriminant representation.
    IntTag { fieldless: bool },
    /// Link-time specialized 2-variant private-sentinel-niche representation.
    SentinelNiche {
        none_variant: u32,
        some_variant: u32,
        some_field: u32,
    },
    /// Link-time specialized 2-variant unboxed-Ok / boxed-Err (`new $er(e)`) representation.
    ErrBox {
        ok_variant: u32,
        ok_field: u32,
        err_variant: u32,
        err_field: u32,
    },
}

impl From<WireEnumRepr> for EnumRepr {
    fn from(wire: WireEnumRepr) -> Self {
        match wire {
            WireEnumRepr::Number { width, signed } => Self::Number { width, signed },
            WireEnumRepr::Tag { fieldless } => Self::Tag { fieldless },
            WireEnumRepr::State => Self::State,
        }
    }
}

impl From<SpecializedEnumRepr> for EnumRepr {
    fn from(spec: SpecializedEnumRepr) -> Self {
        match spec {
            SpecializedEnumRepr::NullNiche {
                none_variant,
                some_variant,
            } => Self::NullNiche {
                none_variant,
                some_variant,
            },
            SpecializedEnumRepr::IntTag { fieldless } => Self::IntTag { fieldless },
            SpecializedEnumRepr::SentinelNiche {
                none_variant,
                some_variant,
                some_field,
            } => Self::SentinelNiche {
                none_variant,
                some_variant,
                some_field,
            },
            SpecializedEnumRepr::ErrBox {
                ok_variant,
                ok_field,
                err_variant,
                err_field,
            } => Self::ErrBox {
                ok_variant,
                ok_field,
                err_variant,
                err_field,
            },
        }
    }
}

impl EnumRepr {
    /// Returns `(none_variant, some_variant, some_field)` for a 2-variant niche encoding
    /// (`NullNiche` or `SentinelNiche`).
    #[must_use]
    pub const fn niche_variants(self) -> Option<(u32, u32, u32)> {
        match self {
            Self::NullNiche {
                none_variant,
                some_variant,
            } => Some((none_variant, some_variant, 0)),
            Self::SentinelNiche {
                none_variant,
                some_variant,
                some_field,
            } => Some((none_variant, some_variant, some_field)),
            Self::Number { .. }
            | Self::Tag { .. }
            | Self::State
            | Self::IntTag { .. }
            | Self::ErrBox { .. } => None,
        }
    }

    /// Returns `(ok_variant, ok_field, err_variant, err_field)` for an [`Self::ErrBox`] encoding.
    #[must_use]
    pub const fn err_box_variants(self) -> Option<(u32, u32, u32, u32)> {
        match self {
            Self::ErrBox {
                ok_variant,
                ok_field,
                err_variant,
                err_field,
            } => Some((ok_variant, ok_field, err_variant, err_field)),
            Self::Number { .. }
            | Self::Tag { .. }
            | Self::State
            | Self::NullNiche { .. }
            | Self::IntTag { .. }
            | Self::SentinelNiche { .. } => None,
        }
    }

    /// Whether this enum uses a 2-variant niche encoding (`NullNiche` or `SentinelNiche`).
    #[must_use]
    pub const fn is_null_or_sentinel_niche(self) -> bool {
        self.niche_variants().is_some()
    }

    /// Whether a non-ZST enum with this representation lowers to a JS primitive (number or
    /// string) with no object identity.
    #[must_use]
    pub const fn is_primitive(self) -> bool {
        matches!(
            self,
            Self::Number { .. } | Self::Tag { fieldless: true } | Self::IntTag { fieldless: true }
        )
    }
}

/// The JavaScript shape of a reference or raw pointer, decided by its pointee (`ptr.rs`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum PointerForm {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// A reference to an indirect pointee: the pointee's own JS value, `Deref` is the identity.
    Thin,
    /// `{ buf, off }`: a pointer to one place, dereferenced as `p.buf[p.off]`. Every pointer to a
    /// direct pointee, and every raw pointer to an aggregate (through `__rt.box`).
    Slot,
    /// `{ buf, off, len }`: `&[T]`, `*const [T]`.
    FatSlice,
    /// `{ ptr, meta }`: `&dyn Trait`, where `meta` is the vtable array.
    FatDyn,
    /// `{ ptr, meta }`: a pointer to a struct with an unsized tail (`unsized_tail` is `Some` on
    /// the pointee), `meta` being the tail's metadata.
    FatTail,
    /// A JS string: `&str`.
    Str,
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

/// Zero-cost `BuildHasher` for pre-hashed [`TypeId`] (`u128`) keys and dense `usize` indices.
#[derive(Clone, Copy, Debug, Default)]
struct BuildIdentityHasher;

#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut acc = self.0;
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            acc ^= u64::from_le_bytes(buf);
        }
        self.0 = acc;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 ^= i;
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.0 ^= (i as u64) ^ ((i >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        // Mix dense base indices so SwissTable's top-7-bit h2 tag stays distributed.
        self.0 ^= (i as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl BuildHasher for BuildIdentityHasher {
    type Hasher = IdentityHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        IdentityHasher(0)
    }
}

#[expect(
    clippy::disallowed_types,
    reason = "private O(1) TypeId lookup/overlay map inside TypeTable; never serialized or iterated for emission"
)]
type TypeIdMap<V> = std::collections::HashMap<TypeId, V, BuildIdentityHasher>;

#[expect(
    clippy::disallowed_types,
    reason = "private O(1) base-index override map inside TypeTable; never serialized or iterated for emission"
)]
type OverrideMap = std::collections::HashMap<usize, TypeDescriptor, BuildIdentityHasher>;

#[expect(clippy::disallowed_types, reason = "constructs private O(1) TypeIdMap")]
#[inline]
fn new_type_id_map<V>() -> TypeIdMap<V> {
    std::collections::HashMap::with_hasher(BuildIdentityHasher)
}

#[expect(
    clippy::disallowed_types,
    reason = "constructs private O(1) TypeIdMap with capacity"
)]
#[inline]
fn type_id_map_with_capacity<V>(capacity: usize) -> TypeIdMap<V> {
    std::collections::HashMap::with_capacity_and_hasher(capacity, BuildIdentityHasher)
}

#[expect(
    clippy::disallowed_types,
    reason = "constructs private O(1) OverrideMap"
)]
#[inline]
fn new_override_map() -> OverrideMap {
    std::collections::HashMap::with_hasher(BuildIdentityHasher)
}

fn remove_specialized_enum_repr(
    slot: &mut Option<Arc<TypeIdMap<SpecializedEnumRepr>>>,
    id: TypeId,
) {
    if let Some(specs) = slot.as_mut() {
        if specs.contains_key(&id) {
            let map = Arc::make_mut(specs);
            map.remove(&id);
            if map.is_empty() {
                *slot = None;
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
struct TypeTableBase {
    entries: Vec<TypeDescriptor>,
    by_id: TypeIdMap<usize>,
}

/// Deterministic insertion-order iterator over a [`TypeTable`]'s base (with sparse overrides
/// applied) and appended delta entries.
#[derive(Clone, Debug)]
pub struct TypeTableIter<'a> {
    base: &'a [TypeDescriptor],
    base_front: usize,
    base_back: usize,
    extra: std::slice::Iter<'a, TypeDescriptor>,
    override_bits: &'a [u64],
    overrides: Option<&'a OverrideMap>,
}

impl<'a> Iterator for TypeTableIter<'a> {
    type Item = &'a TypeDescriptor;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.base_front < self.base_back {
            let idx = self.base_front;
            self.base_front += 1;
            if !self.override_bits.is_empty()
                && (self.override_bits[idx >> 6] & (1u64 << (idx & 63))) != 0
            {
                if let Some(overridden) = self.overrides.and_then(|map| map.get(&idx)) {
                    return Some(overridden);
                }
            }
            return Some(&self.base[idx]);
        }
        self.extra.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = (self.base_back - self.base_front) + self.extra.len();
        (len, Some(len))
    }
}

impl<'a> DoubleEndedIterator for TypeTableIter<'a> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if let Some(desc) = self.extra.next_back() {
            return Some(desc);
        }
        if self.base_front < self.base_back {
            self.base_back -= 1;
            let idx = self.base_back;
            if !self.override_bits.is_empty()
                && (self.override_bits[idx >> 6] & (1u64 << (idx & 63))) != 0
            {
                if let Some(overridden) = self.overrides.and_then(|map| map.get(&idx)) {
                    return Some(overridden);
                }
            }
            return Some(&self.base[idx]);
        }
        None
    }
}

impl ExactSizeIterator for TypeTableIter<'_> {
    #[inline]
    fn len(&self) -> usize {
        (self.base_back - self.base_front) + self.extra.len()
    }
}

impl std::iter::FusedIterator for TypeTableIter<'_> {}

/// The type table: every descriptor of one object, keyed by [`TypeId`].
///
/// Entries live in a shared [`Arc`] base with O(1) lookup (`by_id`) and are sorted by [`TypeId`] on
/// serialization so object files remain canonical. Cloning shares the base and overlays in O(1);
/// mutations on a shared clone record appended types in `extra` and mutated base descriptors in
/// `overrides` (guarded by `override_bits`) without copying the base table.
///
/// Link-time enum representation specializations (`specialized_enum_reprs` and `sentinel_none`)
/// live in non-serialized overlay fields populated by `mires-link`'s `enum_repr` pass.
#[derive(Debug)]
pub struct TypeTable {
    base: Arc<TypeTableBase>,
    extra: Vec<TypeDescriptor>,
    extra_by_id: TypeIdMap<usize>,
    /// Dense bitset (1 bit per `base.entries` index) flagging overridden base entries.
    /// Empty iff `overrides` is `None`; `base.entries` never grows while non-empty.
    override_bits: Vec<u64>,
    /// Sparse overrides for `get_mut`/`replace` on base entries when `base` is shared,
    /// keyed by `base.entries` index and wrapped in `Arc` for O(1) cloning.
    overrides: Option<Arc<OverrideMap>>,
    /// Link-time specialized enum representations (`NullNiche`, `IntTag`, `SentinelNiche`),
    /// never serialized in `.o` files; wrapped in `Arc` for O(1) cloning.
    specialized_enum_reprs: Option<Arc<TypeIdMap<SpecializedEnumRepr>>>,
    /// Link-time private module-scope sentinel binding (`const $sn = {};`) used by
    /// [`SpecializedEnumRepr::SentinelNiche`], never serialized in `.o` files.
    sentinel_none: Option<String>,
    /// Link-time private module-scope constructor (`function $er(e){this._0=e}`) used by
    /// [`SpecializedEnumRepr::ErrBox`], never serialized in `.o` files.
    err_box_ctor: Option<String>,
}

impl Default for TypeTable {
    fn default() -> Self {
        Self {
            base: Arc::new(TypeTableBase::default()),
            extra: Vec::new(),
            extra_by_id: new_type_id_map(),
            override_bits: Vec::new(),
            overrides: None,
            specialized_enum_reprs: None,
            sentinel_none: None,
            err_box_ctor: None,
        }
    }
}

impl Clone for TypeTable {
    fn clone(&self) -> Self {
        let (extra, extra_by_id) = if self.extra.is_empty() {
            (Vec::new(), new_type_id_map())
        } else {
            (self.extra.clone(), self.extra_by_id.clone())
        };
        Self {
            base: Arc::clone(&self.base),
            extra,
            extra_by_id,
            override_bits: self.override_bits.clone(),
            overrides: self.overrides.clone(),
            specialized_enum_reprs: self.specialized_enum_reprs.clone(),
            sentinel_none: self.sentinel_none.clone(),
            err_box_ctor: self.err_box_ctor.clone(),
        }
    }
}

impl PartialEq for TypeTable {
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len()
            || !self.specialized_enum_reprs_eq(other)
            || self.sentinel_none != other.sentinel_none
            || self.err_box_ctor != other.err_box_ctor
        {
            return false;
        }
        let same_overrides = match (&self.overrides, &other.overrides) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        if Arc::ptr_eq(&self.base, &other.base)
            && self.extra.is_empty()
            && other.extra.is_empty()
            && same_overrides
        {
            return true;
        }
        self.iter().all(|desc| other.get(desc.id) == Some(desc))
    }
}

impl Eq for TypeTable {}

impl Serialize for TypeTable {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut refs: Vec<&TypeDescriptor> = self.iter().collect();
        refs.sort_by_key(|descriptor| descriptor.id);
        let mut seq = serializer.serialize_seq(Some(refs.len()))?;
        for descriptor in refs {
            seq.serialize_element(descriptor)?;
        }
        seq.end()
    }
}

impl<'de> Deserialize<'de> for TypeTable {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Vec::<TypeDescriptor>::deserialize(deserializer).map(Self::from_vec)
    }
}

impl From<Vec<TypeDescriptor>> for TypeTable {
    /// Builds a table in O(N), deduplicating by id (first occurrence wins).
    fn from(descriptors: Vec<TypeDescriptor>) -> Self {
        Self::from_vec(descriptors)
    }
}

impl From<TypeTable> for Vec<TypeDescriptor> {
    fn from(mut table: TypeTable) -> Self {
        table.materialize_unique();
        let mut entries = Arc::try_unwrap(table.base)
            .expect("invariant: materialize_unique leaves base uniquely owned")
            .entries;
        entries.sort_by_key(|descriptor| descriptor.id);
        entries
    }
}

/// How deeply [`TypeTable::visit_types`] descends through a type graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TypeWalk {
    /// Structural by-value containment only (stops at references/raw pointers and skips `Adt::args`).
    ByValue,
    /// Descends through references and raw pointers, but skips unstored `Adt::args`.
    ThroughPointers,
    /// Descends through references, raw pointers, and `Adt::args` (e.g. `PhantomData<T>`).
    WithAdtArgs,
}

impl TypeTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a table from `entries` in O(N), keeping the first occurrence of each [`TypeId`].
    ///
    /// Preserves the input order of unique entries, so deserializing a canonically sorted table
    /// keeps its sorted order without re-sorting.
    pub fn from_vec(mut entries: Vec<TypeDescriptor>) -> Self {
        let mut by_id = type_id_map_with_capacity(entries.len());
        let mut write = 0usize;
        for read in 0..entries.len() {
            let id = entries[read].id;
            if let std::collections::hash_map::Entry::Vacant(slot) = by_id.entry(id) {
                slot.insert(write);
                if write != read {
                    entries.swap(write, read);
                }
                write += 1;
            }
        }
        entries.truncate(write);
        Self {
            base: Arc::new(TypeTableBase { entries, by_id }),
            extra: Vec::new(),
            extra_by_id: new_type_id_map(),
            override_bits: Vec::new(),
            overrides: None,
            specialized_enum_reprs: None,
            sentinel_none: None,
            err_box_ctor: None,
        }
    }

    fn specialized_enum_reprs_eq(&self, other: &Self) -> bool {
        match (&self.specialized_enum_reprs, &other.specialized_enum_reprs) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
            _ => false,
        }
    }

    #[inline]
    fn has_override(&self, base_idx: usize) -> bool {
        !self.override_bits.is_empty()
            && (self.override_bits[base_idx >> 6] & (1u64 << (base_idx & 63))) != 0
    }

    fn set_override(&mut self, base_idx: usize, descriptor: TypeDescriptor) -> &mut TypeDescriptor {
        if self.override_bits.is_empty() {
            self.override_bits
                .resize(self.base.entries.len().div_ceil(64), 0);
        }
        self.override_bits[base_idx >> 6] |= 1u64 << (base_idx & 63);
        let overrides = Arc::make_mut(
            self.overrides
                .get_or_insert_with(|| Arc::new(new_override_map())),
        );
        overrides.insert(base_idx, descriptor);
        overrides
            .get_mut(&base_idx)
            .expect("invariant: override just inserted")
    }

    fn materialize_unique(&mut self) {
        let base = Arc::make_mut(&mut self.base);
        if let Some(overrides_arc) = self.overrides.take() {
            match Arc::try_unwrap(overrides_arc) {
                Ok(overrides) => {
                    for (idx, desc) in overrides {
                        if let Some(slot) = base.entries.get_mut(idx) {
                            *slot = desc;
                        }
                    }
                }
                Err(shared) => {
                    for (&idx, desc) in shared.iter() {
                        if let Some(slot) = base.entries.get_mut(idx) {
                            *slot = desc.clone();
                        }
                    }
                }
            }
        }
        self.override_bits = Vec::new();
        if !self.extra.is_empty() {
            let extra = std::mem::take(&mut self.extra);
            base.entries.reserve(extra.len());
            base.by_id.reserve(extra.len());
            for desc in extra {
                let idx = base.entries.len();
                base.by_id.insert(desc.id, idx);
                base.entries.push(desc);
            }
            self.extra_by_id = new_type_id_map();
        }
    }

    /// Merges any pending overrides and delta entries into `base` so subsequent lookups hit a
    /// single table with zero overlay overhead. No-op when no overlay entries exist.
    pub fn compact_base(&mut self) {
        if self.overrides.is_some() || !self.extra.is_empty() {
            self.materialize_unique();
        }
    }

    /// Inserts `descriptor` unless its id is present. Returns whether it was inserted.
    pub fn insert(&mut self, descriptor: TypeDescriptor) -> bool {
        let id = descriptor.id;
        if self.contains(id) {
            return false;
        }
        if self.extra.is_empty() && self.overrides.is_none() {
            if let Some(base) = Arc::get_mut(&mut self.base) {
                let index = base.entries.len();
                base.entries.push(descriptor);
                base.by_id.insert(id, index);
                return true;
            }
        }
        let index = self.extra.len();
        self.extra.push(descriptor);
        self.extra_by_id.insert(id, index);
        true
    }

    /// Replaces the descriptor stored under `descriptor.id`, or inserts it.
    ///
    /// The encoder inserts an opaque placeholder before walking a recursive type and replaces it
    /// with the finished descriptor afterwards.
    pub fn replace(&mut self, descriptor: TypeDescriptor) {
        let id = descriptor.id;
        if let Some(&base_idx) = self.base.by_id.get(&id) {
            if !self.has_override(base_idx) {
                if let Some(base) = Arc::get_mut(&mut self.base) {
                    base.entries[base_idx] = descriptor;
                    return;
                }
            }
            self.set_override(base_idx, descriptor);
            return;
        }
        if !self.extra_by_id.is_empty() {
            if let Some(&index) = self.extra_by_id.get(&id) {
                self.extra[index] = descriptor;
                return;
            }
        }
        let inserted = self.insert(descriptor);
        debug_assert!(inserted);
    }

    /// Removes the descriptor stored under `id`. Returns whether one was there.
    ///
    /// The encoder rolls back the descriptors one failed item inserted, so a placeholder it left
    /// behind never masquerades as a finished descriptor for the next item.
    pub fn remove(&mut self, id: TypeId) -> bool {
        if !self.contains(id) {
            return false;
        }
        self.materialize_unique();
        let base = Arc::get_mut(&mut self.base)
            .expect("invariant: materialize_unique leaves base uniquely owned");
        let Some(index) = base.by_id.remove(&id) else {
            return false;
        };
        base.entries.swap_remove(index);
        if let Some(moved) = base.entries.get(index) {
            base.by_id.insert(moved.id, index);
        }
        remove_specialized_enum_repr(&mut self.specialized_enum_reprs, id);
        true
    }

    /// Truncates the type table to `len` entries, removing popped descriptors from the lookup
    /// index and `specialized_enum_reprs` overlay, and clearing `sentinel_none` when
    /// `clear_sentinel` is set.
    pub fn truncate(&mut self, len: usize, clear_sentinel: bool) {
        self.truncate_with_err_box(len, clear_sentinel, false);
    }

    pub fn truncate_with_err_box(&mut self, len: usize, clear_sentinel: bool, clear_err_box: bool) {
        let base_len = self.base.entries.len();
        if len >= base_len {
            let new_extra_len = len - base_len;
            if new_extra_len < self.extra.len() {
                for descriptor in self.extra.drain(new_extra_len..) {
                    self.extra_by_id.remove(&descriptor.id);
                    remove_specialized_enum_repr(&mut self.specialized_enum_reprs, descriptor.id);
                }
            }
        } else {
            self.materialize_unique();
            let base = Arc::get_mut(&mut self.base)
                .expect("invariant: materialize_unique leaves base uniquely owned");
            for descriptor in base.entries.drain(len..) {
                base.by_id.remove(&descriptor.id);
                remove_specialized_enum_repr(&mut self.specialized_enum_reprs, descriptor.id);
            }
        }
        if clear_sentinel {
            self.sentinel_none = None;
        }
        if clear_err_box {
            self.err_box_ctor = None;
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.base.entries.len() + self.extra.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.base.entries.is_empty() && self.extra.is_empty()
    }

    /// Iterates over all stored descriptors in deterministic insertion order (with any sparse
    /// overrides applied).
    pub fn iter(&self) -> TypeTableIter<'_> {
        TypeTableIter {
            base: &self.base.entries,
            base_front: 0,
            base_back: self.base.entries.len(),
            extra: self.extra.iter(),
            override_bits: &self.override_bits,
            overrides: self.overrides.as_deref(),
        }
    }

    /// Iterates over stored descriptors starting from position `start`.
    pub fn iter_from(&self, start: usize) -> TypeTableIter<'_> {
        let base_len = self.base.entries.len();
        if start <= base_len {
            TypeTableIter {
                base: &self.base.entries,
                base_front: start,
                base_back: base_len,
                extra: self.extra.iter(),
                override_bits: &self.override_bits,
                overrides: self.overrides.as_deref(),
            }
        } else {
            let extra_start = (start - base_len).min(self.extra.len());
            TypeTableIter {
                base: &[],
                base_front: 0,
                base_back: 0,
                extra: self.extra[extra_start..].iter(),
                override_bits: &[],
                overrides: None,
            }
        }
    }

    /// Returns the descriptor at insertion position `index`, if in bounds.
    #[inline]
    pub fn get_at(&self, index: usize) -> Option<&TypeDescriptor> {
        let base_len = self.base.entries.len();
        if index < base_len {
            if self.has_override(index) {
                if let Some(overridden) = self.overrides.as_deref().and_then(|map| map.get(&index))
                {
                    return Some(overridden);
                }
            }
            Some(&self.base.entries[index])
        } else {
            self.extra.get(index - base_len)
        }
    }

    /// Mutable access to descriptors for link-time representation specialization.
    pub fn descriptors_mut(&mut self) -> &mut [TypeDescriptor] {
        self.materialize_unique();
        &mut Arc::get_mut(&mut self.base)
            .expect("invariant: materialize_unique leaves base uniquely owned")
            .entries
    }

    pub fn ids(&self) -> impl DoubleEndedIterator<Item = TypeId> + ExactSizeIterator + '_ {
        self.iter().map(|descriptor| descriptor.id)
    }

    #[inline]
    pub fn contains(&self, id: TypeId) -> bool {
        self.base.by_id.contains_key(&id)
            || (!self.extra_by_id.is_empty() && self.extra_by_id.contains_key(&id))
    }

    #[inline]
    pub fn get(&self, id: TypeId) -> Option<&TypeDescriptor> {
        if let Some(&idx) = self.base.by_id.get(&id) {
            if !self.override_bits.is_empty()
                && (self.override_bits[idx >> 6] & (1u64 << (idx & 63))) != 0
            {
                return self.overrides.as_deref().and_then(|map| map.get(&idx));
            }
            return Some(&self.base.entries[idx]);
        }
        if !self.extra_by_id.is_empty() {
            return self.extra_by_id.get(&id).map(|&i| &self.extra[i]);
        }
        None
    }

    /// Mutable lookup by type id for link-time representation specialization.
    pub fn get_mut(&mut self, id: TypeId) -> Option<&mut TypeDescriptor> {
        if let Some(&base_idx) = self.base.by_id.get(&id) {
            if self.has_override(base_idx) {
                let overrides = Arc::make_mut(
                    self.overrides
                        .as_mut()
                        .expect("invariant: override bit set implies overrides map exists"),
                );
                return overrides.get_mut(&base_idx);
            }
            if Arc::get_mut(&mut self.base).is_some() {
                let base = Arc::get_mut(&mut self.base)
                    .expect("invariant: base just verified uniquely owned");
                return Some(&mut base.entries[base_idx]);
            }
            let cloned = self.base.entries[base_idx].clone();
            return Some(self.set_override(base_idx, cloned));
        }
        if !self.extra_by_id.is_empty() {
            if let Some(&index) = self.extra_by_id.get(&id) {
                return Some(&mut self.extra[index]);
            }
        }
        None
    }

    /// The descriptor of `id`, or a verify error naming `context`.
    #[inline]
    pub fn require(&self, id: TypeId, context: &str) -> Result<&TypeDescriptor, VerifyError> {
        self.get(id)
            .ok_or_else(|| VerifyError::missing_type(id, context))
    }

    // Query helpers answered from stored facts. Each returns a conservative default for an
    // unknown id (not indirect, no clone, no enum, no int) so lowering stays total; `verify`
    // rejects unknown ids before lowering ever runs.

    /// Whether a reference to a place of this type is the place's own JS value. See
    /// [`JsFacts::is_indirect`].
    #[inline]
    pub fn is_indirect(&self, id: TypeId) -> bool {
        self.get(id)
            .is_some_and(|descriptor| descriptor.js.is_indirect)
    }

    /// Whether `Operand::Copy` has to clone. See [`JsFacts::needs_clone`].
    #[inline]
    pub fn needs_clone(&self, id: TypeId) -> bool {
        self.get(id)
            .is_some_and(|descriptor| descriptor.js.needs_clone)
    }

    /// Whether the type occupies no space (`undefined` in JavaScript).
    #[inline]
    pub fn is_zst(&self, id: TypeId) -> bool {
        self.get(id)
            .is_some_and(|descriptor| descriptor.layout.is_zst())
    }

    /// The type with every transparent wrapper peeled off. See [`JsFacts::peeled`].
    #[inline]
    pub fn peeled(&self, id: TypeId) -> TypeId {
        self.get(id).map_or(id, |descriptor| descriptor.js.peeled)
    }

    /// The transparent field of the type, if it has one.
    #[inline]
    pub fn transparent_field(&self, id: TypeId) -> Option<TransparentField> {
        self.get(id)
            .and_then(|descriptor| descriptor.js.transparent)
    }

    /// Whether a union is among the transparent wrappers of the type.
    #[inline]
    pub fn crosses_transparent_union(&self, id: TypeId) -> bool {
        self.get(id)
            .is_some_and(|descriptor| descriptor.js.crosses_transparent_union)
    }

    /// Effective link-time enum representation for `id` (checking the link-time specialization
    /// overlay first, then falling back to the wire representation), or `None` for a non-enum.
    #[inline]
    pub fn enum_repr(&self, id: TypeId) -> Option<EnumRepr> {
        if let Some(specs) = self.specialized_enum_reprs.as_deref() {
            if let Some(&spec) = specs.get(&id) {
                return Some(spec.into());
            }
        }
        self.get(id)
            .and_then(|descriptor| descriptor.js.enum_repr)
            .map(Into::into)
    }

    /// Returns the link-time specialized enum representation installed for `id`, if any.
    #[inline]
    pub fn specialized_enum_repr(&self, id: TypeId) -> Option<SpecializedEnumRepr> {
        self.specialized_enum_reprs
            .as_deref()
            .and_then(|specs| specs.get(&id).copied())
    }

    /// Installs a link-time specialized enum representation for `id` in the non-serialized
    /// overlay.
    pub fn set_specialized_enum_repr(&mut self, id: TypeId, repr: SpecializedEnumRepr) {
        if let Some(specs) = self.specialized_enum_reprs.as_deref() {
            if specs.get(&id) == Some(&repr) {
                return;
            }
        }
        Arc::make_mut(
            self.specialized_enum_reprs
                .get_or_insert_with(|| Arc::new(new_type_id_map())),
        )
        .insert(id, repr);
    }

    /// Clears any link-time specialized enum representation for `id`.
    pub fn clear_specialized_enum_repr(&mut self, id: TypeId) {
        remove_specialized_enum_repr(&mut self.specialized_enum_reprs, id);
    }

    /// Link-time module-scope sentinel identifier for [`SpecializedEnumRepr::SentinelNiche`], if
    /// active.
    pub fn sentinel_none(&self) -> Option<&str> {
        self.sentinel_none.as_deref()
    }

    /// Sets the link-time module-scope sentinel identifier for
    /// [`SpecializedEnumRepr::SentinelNiche`].
    pub fn set_sentinel_none(&mut self, name: Option<String>) {
        self.sentinel_none = name;
    }

    /// Link-time module-scope constructor identifier for [`SpecializedEnumRepr::ErrBox`], if
    /// active.
    pub fn err_box_ctor(&self) -> Option<&str> {
        self.err_box_ctor.as_deref()
    }

    /// Sets the link-time module-scope constructor identifier for [`SpecializedEnumRepr::ErrBox`].
    pub fn set_err_box_ctor(&mut self, name: Option<String>) {
        self.err_box_ctor = name;
    }

    /// Whether the type is an enum whose JavaScript value is a primitive (a number or a string),
    /// derived from [`Self::enum_repr`] and `!layout.is_zst()`.
    #[inline]
    pub fn is_primitive_enum(&self, id: TypeId) -> bool {
        let Some(descriptor) = self.get(id) else {
            return false;
        };
        if descriptor.layout.is_zst() {
            return false;
        }
        let repr = self
            .specialized_enum_reprs
            .as_deref()
            .and_then(|specs| specs.get(&id).copied().map(EnumRepr::from))
            .or_else(|| descriptor.js.enum_repr.map(EnumRepr::from));
        repr.is_some_and(EnumRepr::is_primitive)
    }

    /// The integer facts (`signed`, `width`) of an integer type, or `None`.
    #[inline]
    pub fn int_facts(&self, id: TypeId) -> Option<IntFacts> {
        self.get(id).and_then(|descriptor| descriptor.js.int)
    }

    /// The signedness and bit width of an integer type (`(signed, bits)`), or `None`.
    #[inline]
    pub fn int_info(&self, id: TypeId) -> Option<(bool, u32)> {
        self.int_facts(id).map(|int| (int.signed, int.bits()))
    }

    /// The JavaScript representation of an integer type. Non-integers report
    /// [`IntRepr::Number`], which is what `bool`, `char` and the floats all are.
    #[inline]
    pub fn int_repr(&self, id: TypeId) -> IntRepr {
        self.int_facts(id).map_or(IntRepr::Number, IntFacts::repr)
    }

    /// The unsized tail of a struct that has one.
    #[inline]
    pub fn unsized_tail(&self, id: TypeId) -> Option<TransparentField> {
        self.get(id)
            .and_then(|descriptor| descriptor.js.unsized_tail)
    }

    /// Whether the type is a one-byte element.
    #[inline]
    pub fn byte_element(&self, id: TypeId) -> bool {
        self.get(id)
            .is_some_and(|descriptor| descriptor.js.byte_element)
    }

    /// The JavaScript shape of a pointer type.
    #[inline]
    pub fn pointer_form(&self, id: TypeId) -> Option<PointerForm> {
        self.get(id)
            .and_then(|descriptor| descriptor.js.pointer_form)
    }

    /// For a reference or raw pointer type (after peeling transparent wrappers), returns
    /// `(pointee, mutable, is_raw)`.
    pub fn ptr_info(&self, ty: TypeId) -> Option<(TypeId, bool, bool)> {
        let peeled = self.peeled(ty);
        match self.get(peeled)?.kind {
            TypeKind::Reference { pointee, mutable } => Some((pointee, mutable, false)),
            TypeKind::RawPointer { pointee, mutable } => Some((pointee, mutable, true)),
            _ => None,
        }
    }

    /// The pointee type of a reference or raw pointer type, after peeling transparent wrappers.
    pub fn pointee(&self, ty: TypeId) -> Option<TypeId> {
        self.ptr_info(ty).map(|(pointee, _, _)| pointee)
    }

    /// Visits `ty` and every transitively reachable type in DFS pre-order according to `walk`,
    /// guarding against recursive type cycles.
    pub fn visit_types(&self, ty: TypeId, walk: TypeWalk, f: &mut impl FnMut(TypeId)) {
        let follow_ptrs = matches!(walk, TypeWalk::ThroughPointers | TypeWalk::WithAdtArgs);
        let follow_adt_args = matches!(walk, TypeWalk::WithAdtArgs);
        let mut seen = BTreeSet::new();
        let mut stack = vec![ty];
        while let Some(current) = stack.pop() {
            if !seen.insert(current) {
                continue;
            }
            f(current);
            let Some(descriptor) = self.get(current) else {
                continue;
            };
            match &descriptor.kind {
                TypeKind::Tuple(elements) => {
                    for &elem in elements.iter().rev() {
                        stack.push(elem);
                    }
                }
                TypeKind::Array { element, .. }
                | TypeKind::Slice(element)
                | TypeKind::Pattern(element) => stack.push(*element),
                TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                    if follow_ptrs {
                        stack.push(*pointee);
                    }
                }
                TypeKind::Adt { args, kind, .. } => {
                    match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            for field in fields.iter().rev() {
                                stack.push(field.ty);
                            }
                        }
                        AdtKind::Enum { variants, .. } => {
                            for variant in variants.iter().rev() {
                                for field in variant.fields.iter().rev() {
                                    stack.push(field.ty);
                                }
                            }
                        }
                        AdtKind::Opaque => {}
                    }
                    if follow_adt_args {
                        for &arg in args.iter().rev() {
                            stack.push(arg);
                        }
                    }
                }
                TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                    for &upvar in upvars.iter().rev() {
                        stack.push(upvar);
                    }
                }
                TypeKind::Coroutine(coro) => {
                    for saved in coro.saved_locals.iter().rev() {
                        stack.push(saved.ty);
                    }
                    for &upvar in coro.upvars.iter().rev() {
                        stack.push(upvar);
                    }
                }
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::Opaque
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Foreign(_) => {}
            }
        }
    }

    /// The variants of an [`AdtKind::Enum`]; empty for structs, unions, coroutines, and
    /// non-ADTs.
    pub fn variants(&self, id: TypeId) -> &[VariantDescriptor] {
        match self.get(id).map(|descriptor| &descriptor.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }) => variants,
            _ => &[],
        }
    }

    /// Number of variants of an enum or states of a coroutine (`0` for non-sum types).
    pub fn variant_count(&self, id: TypeId) -> usize {
        match self.get(id).map(|descriptor| &descriptor.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }) => variants.len(),
            Some(TypeKind::Coroutine(coro)) => coro.states.len(),
            _ => 0,
        }
    }

    /// Logical discriminant of `variant` on an enum or coroutine state (`state as i128`).
    pub fn logical_discriminant(&self, id: TypeId, variant: u32) -> Option<i128> {
        match self.get(id).map(|descriptor| &descriptor.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }) => variants.get(variant as usize).map(|v| v.logical_discr),
            Some(TypeKind::Coroutine(coro)) => {
                ((variant as usize) < coro.states.len()).then_some(i128::from(variant))
            }
            _ => None,
        }
    }

    /// Declared fields of a struct ADT, if `id` is one.
    pub fn struct_fields(&self, id: TypeId) -> Option<&[FieldDescriptor]> {
        self.get(id).and_then(TypeDescriptor::struct_fields)
    }

    /// Declared fields of a struct or union ADT, if `id` is one.
    pub fn adt_fields(&self, id: TypeId) -> Option<&[FieldDescriptor]> {
        self.get(id).and_then(TypeDescriptor::adt_fields)
    }

    /// Where to find field `field` of a place of type `id`, downcast to `variant` when given.
    ///
    /// The zero-sized and transparent cases answer [`FieldKey::Transparent`] whichever field is
    /// named: a field projection of an all-ZST aggregate must keep `undefined`, and a transparent
    /// wrapper is its field. An enum without a downcast reads its first variant. A coroutine
    /// without a downcast reads an upvar by index; with one, a saved local under its `$s{n}` key.
    pub fn field(&self, id: TypeId, variant: Option<u32>, field: u32) -> Option<FieldDescriptor> {
        let descriptor = self.get(id)?;
        let transparent = |ty: TypeId| {
            Some(FieldDescriptor {
                key: FieldKey::Transparent,
                ty,
                offset: 0,
            })
        };
        if descriptor.layout.is_zst() {
            let ty = Self::declared_field_type(descriptor, variant, field).unwrap_or(id);
            return transparent(ty);
        }
        if let Some(inner) = descriptor.js.transparent {
            let ty = Self::declared_field_type(descriptor, variant, field).unwrap_or(inner.ty);
            return transparent(ty);
        }
        match &descriptor.kind {
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    fields.get(field as usize).cloned()
                }
                AdtKind::Enum { variants, .. } => {
                    let index = variant.unwrap_or(0);
                    if let Some(spec) = self.specialized_enum_repr(id) {
                        if let Some((_, some_variant, some_field)) = spec.niche_variants() {
                            if index == some_variant && field == some_field {
                                let ty =
                                    variants.get(index as usize)?.fields.get(field as usize)?.ty;
                                return transparent(ty);
                            }
                        }
                        if let Some((ok_variant, ok_field, _, _)) = spec.err_box_variants() {
                            if index == ok_variant && field == ok_field {
                                let ty =
                                    variants.get(index as usize)?.fields.get(field as usize)?.ty;
                                return transparent(ty);
                            }
                        }
                    }
                    variants
                        .get(index as usize)?
                        .fields
                        .get(field as usize)
                        .cloned()
                }
                AdtKind::Opaque => None,
            },
            TypeKind::Coroutine(coro) => match variant {
                None => descriptor.js.fields.get(field as usize).cloned(),
                Some(state) => {
                    let saved_id = *coro.states.get(state as usize)?.get(field as usize)?;
                    let saved = coro.saved_locals.get(saved_id)?;
                    Some(FieldDescriptor {
                        key: FieldKey::Name(saved.key),
                        ty: saved.ty,
                        offset: 0,
                    })
                }
            },
            TypeKind::Tuple(_)
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Array { .. } => descriptor.js.fields.get(field as usize).cloned(),
            _ => None,
        }
    }

    /// The declared type of a field, ignoring representation (for the transparent answers).
    fn declared_field_type(
        descriptor: &TypeDescriptor,
        variant: Option<u32>,
        field: u32,
    ) -> Option<TypeId> {
        match &descriptor.kind {
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    fields.get(field as usize).map(|field| field.ty)
                }
                AdtKind::Enum { variants, .. } => {
                    let index = variant.unwrap_or(0);
                    variants
                        .get(index as usize)?
                        .fields
                        .get(field as usize)
                        .map(|field| field.ty)
                }
                AdtKind::Opaque => None,
            },
            TypeKind::Coroutine(coro) => match variant {
                None => descriptor
                    .js
                    .fields
                    .get(field as usize)
                    .map(|field| field.ty),
                Some(state) => {
                    let saved_id = *coro.states.get(state as usize)?.get(field as usize)?;
                    coro.saved_locals.get(saved_id).map(|saved| saved.ty)
                }
            },
            _ => descriptor
                .js
                .fields
                .get(field as usize)
                .map(|field| field.ty),
        }
    }

    /// The variant of `id` whose logical discriminant is `discriminant` (as the raw unsigned bit
    /// pattern MIR's `SwitchInt` carries), if any.
    ///
    /// A `SwitchInt` over a discriminant carries the discriminant *values*, and a tagged enum
    /// switches over names, so every case value has to be looked back up here. The comparison
    /// re-signs the raw bits through the discriminant width so `-1i8` (`255`) matches.
    pub fn variant_with_discriminant(&self, id: TypeId, discriminant: u128) -> Option<u32> {
        let descriptor = self.get(id)?;
        let peeled = self.get(descriptor.js.peeled).unwrap_or(descriptor);
        let TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &peeled.kind
        else {
            return None;
        };
        variants
            .iter()
            .position(|variant| {
                variant.logical_discr == discriminant as i128
                    || variant.logical_discr as u128 == discriminant
            })
            .map(|position| position as u32)
    }

    /// Checks the table's own invariants: unique ids consistent with the lookup index, every
    /// referenced type present, coroutine state saved-local indices in range, and ADT metadata
    /// matching struct vs enum kind.
    pub fn verify(&self) -> Result<(), VerifyError> {
        if self.base.by_id.len() != self.base.entries.len()
            || self.extra_by_id.len() != self.extra.len()
        {
            return Err(VerifyError::new(
                "type table index length does not match descriptor count",
            ));
        }
        let overrides = self.overrides.as_deref();
        match overrides {
            None => {
                if !self.override_bits.is_empty() {
                    return Err(VerifyError::new(
                        "type table override bitset is non-empty without overrides map",
                    ));
                }
            }
            Some(map) => {
                if map.is_empty() {
                    return Err(VerifyError::new(
                        "type table overrides map is empty but still allocated",
                    ));
                }
                if self.override_bits.len() != self.base.entries.len().div_ceil(64) {
                    return Err(VerifyError::new(
                        "type table override bitset length does not match base size",
                    ));
                }
            }
        }
        for (position, descriptor) in self.base.entries.iter().enumerate() {
            if self.base.by_id.get(&descriptor.id) != Some(&position) {
                return Err(VerifyError::new(format!(
                    "type table index for {:032x} does not match its position",
                    descriptor.id.0
                )));
            }
            if self.extra_by_id.contains_key(&descriptor.id) {
                return Err(VerifyError::new(format!(
                    "type table id {:032x} appears in both base and delta",
                    descriptor.id.0
                )));
            }
            let bit_set = self.has_override(position);
            let override_entry = overrides.and_then(|map| map.get(&position));
            if bit_set != override_entry.is_some() {
                return Err(VerifyError::new(format!(
                    "type table override bitset disagrees with overrides map at position {position}"
                )));
            }
            let effective = override_entry.unwrap_or(descriptor);
            if effective.id != descriptor.id {
                return Err(VerifyError::new(format!(
                    "type table override for {:032x} carries mismatched id {:032x}",
                    descriptor.id.0, effective.id.0
                )));
            }
            self.verify_descriptor(effective)?;
        }
        for (position, descriptor) in self.extra.iter().enumerate() {
            if self.extra_by_id.get(&descriptor.id) != Some(&position) {
                return Err(VerifyError::new(format!(
                    "type table delta index for {:032x} does not match its position",
                    descriptor.id.0
                )));
            }
            if self.base.by_id.contains_key(&descriptor.id) {
                return Err(VerifyError::new(format!(
                    "type table id {:032x} appears in both base and delta",
                    descriptor.id.0
                )));
            }
            self.verify_descriptor(descriptor)?;
        }
        if let Some(map) = overrides {
            if let Some(idx) = map
                .keys()
                .copied()
                .filter(|&idx| idx >= self.base.entries.len())
                .min()
            {
                return Err(VerifyError::new(format!(
                    "type table override index {idx} is out of range"
                )));
            }
        }
        if let Some(specs) = self.specialized_enum_reprs.as_deref() {
            if let Some(id) = specs.keys().copied().filter(|id| !self.contains(*id)).min() {
                return Err(VerifyError::missing_type(
                    id,
                    "specialized enum representation",
                ));
            }
        }
        Ok(())
    }

    fn verify_descriptor(&self, descriptor: &TypeDescriptor) -> Result<(), VerifyError> {
        let check = |id: TypeId| self.require(id, "type definition").map(|_| ());
        let check_fields =
            |fields: &[FieldDescriptor]| fields.iter().try_for_each(|field| check(field.ty));
        let check_unique_field_names =
            |fields: &[FieldDescriptor], context: &str| -> Result<(), VerifyError> {
                if fields.len() <= 1 {
                    return Ok(());
                }
                if fields.len() <= 16 {
                    for (i, field) in fields.iter().enumerate() {
                        let FieldKey::Name(name) = field.key else {
                            continue;
                        };
                        if fields[i + 1..]
                            .iter()
                            .any(|other| other.key == FieldKey::Name(name))
                        {
                            return Err(VerifyError::new(format!(
                                "late-IR {context} has duplicate field name StrId({})",
                                name.0
                            )));
                        }
                    }
                    return Ok(());
                }
                let mut seen = BTreeSet::new();
                for field in fields {
                    if let FieldKey::Name(name) = field.key {
                        if !seen.insert(name) {
                            return Err(VerifyError::new(format!(
                                "late-IR {context} has duplicate field name StrId({})",
                                name.0
                            )));
                        }
                    }
                }
                Ok(())
            };
        match &descriptor.kind {
            TypeKind::Tuple(elements) => elements.iter().try_for_each(|id| check(*id))?,
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Reference {
                pointee: element, ..
            }
            | TypeKind::RawPointer {
                pointee: element, ..
            }
            | TypeKind::Pattern(element) => check(*element)?,
            TypeKind::Adt {
                args, kind, meta, ..
            } => {
                args.iter().try_for_each(|id| check(*id))?;
                match kind {
                    AdtKind::Struct { fields, .. } => {
                        check_fields(fields)?;
                        check_unique_field_names(fields, "struct")?;
                    }
                    AdtKind::Union { fields, .. } => {
                        check_fields(fields)?;
                    }
                    AdtKind::Enum {
                        variants,
                        tag_layout,
                        result_ok_variant,
                        ..
                    } => {
                        for variant in variants {
                            check_fields(&variant.fields)?;
                            check_unique_field_names(&variant.fields, "enum variant")?;
                        }
                        if let Some(ok_idx) = *result_ok_variant {
                            if (ok_idx as usize) >= variants.len() {
                                return Err(VerifyError::new(
                                    "late-IR enum Result::Ok variant index is out of range",
                                ));
                            }
                        }
                        if let EnumTagLayout::Niche(niche) = tag_layout {
                            if (niche.untagged_variant as usize) >= variants.len() {
                                return Err(VerifyError::new(
                                    "late-IR enum niche untagged_variant index is out of range",
                                ));
                            }
                        }
                    }
                    AdtKind::Opaque => {}
                }
                match meta.boundary_kind {
                    BoundaryKind::None
                    | BoundaryKind::HostAny
                    | BoundaryKind::JsString
                    | BoundaryKind::JsArray
                    | BoundaryKind::JsUint8Array
                    | BoundaryKind::JsFn
                    | BoundaryKind::Promise
                    | BoundaryKind::TypedPromise
                    | BoundaryKind::Opaque
                    | BoundaryKind::JsObject
                    | BoundaryKind::HostBox
                    | BoundaryKind::DisposableCallback
                    | BoundaryKind::JsCallback => {}
                    BoundaryKind::Option | BoundaryKind::Result => {
                        if !matches!(kind, AdtKind::Enum { .. }) {
                            return Err(VerifyError::new(
                                "late-IR enum boundary kind attached to a non-enum type",
                            ));
                        }
                    }
                    BoundaryKind::String
                    | BoundaryKind::Vec
                    | BoundaryKind::Box
                    | BoundaryKind::StdHashMap
                    | BoundaryKind::HostHashMap
                    | BoundaryKind::BTreeMap
                    | BoundaryKind::StdHashSet
                    | BoundaryKind::HostHashSet
                    | BoundaryKind::BTreeSet
                    | BoundaryKind::JsMapEntries
                    | BoundaryKind::JsBTreeMapEntries
                    | BoundaryKind::JsSetEntries
                    | BoundaryKind::JsBTreeSetEntries => {
                        if !matches!(kind, AdtKind::Struct { .. }) {
                            return Err(VerifyError::new(
                                "late-IR struct boundary kind attached to a non-struct type",
                            ));
                        }
                    }
                }
                match meta.candidate {
                    RepresentationCandidate::None => {}
                    RepresentationCandidate::Box
                    | RepresentationCandidate::Vec
                    | RepresentationCandidate::String
                    | RepresentationCandidate::BTreeMap
                    | RepresentationCandidate::Rc
                    | RepresentationCandidate::Arc
                    | RepresentationCandidate::RefCell
                    | RepresentationCandidate::RefCellRef
                    | RepresentationCandidate::RefCellRefMut
                    | RepresentationCandidate::Mutex
                    | RepresentationCandidate::MutexGuard
                    | RepresentationCandidate::RwLock
                    | RepresentationCandidate::RwLockReadGuard
                    | RepresentationCandidate::RwLockWriteGuard => {
                        if !matches!(kind, AdtKind::Struct { .. }) {
                            return Err(VerifyError::new(
                                "late-IR struct representation candidate attached to a non-struct type",
                            ));
                        }
                    }
                    RepresentationCandidate::StructuralEqEnum => {
                        if !matches!(kind, AdtKind::Enum { .. }) {
                            return Err(VerifyError::new(
                                "late-IR StructuralEqEnum candidate attached to a non-enum type",
                            ));
                        }
                    }
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                upvars.iter().try_for_each(|id| check(*id))?;
            }
            TypeKind::Coroutine(coro) => {
                coro.upvars.iter().try_for_each(|id| check(*id))?;
                coro.saved_locals
                    .iter()
                    .try_for_each(|saved| check(saved.ty))?;
                for state in &coro.states {
                    for &saved_id in state {
                        if coro.saved_locals.get(saved_id).is_none() {
                            return Err(VerifyError::new(
                                "late-IR coroutine state names a missing saved local",
                            ));
                        }
                    }
                }
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => {}
        }
        check(descriptor.js.peeled)?;
        if let Some(inner) = descriptor.js.transparent {
            check(inner.ty)?;
        }
        if let Some(tail) = descriptor.js.unsized_tail {
            check(tail.ty)?;
        }
        check_fields(&descriptor.js.fields)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::interns::StrId;
    use crate::jir::semantic::{DirectItemRef, ItemId};

    fn descriptor(id: u128, kind: TypeKind, peeled: u128) -> TypeDescriptor {
        TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind,
            layout: LayoutFacts::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(peeled),
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    #[test]
    fn ptr_info_pointee_and_visit_types_handle_wrappers_and_cycles() {
        let mut table = TypeTable::new();
        // TypeId(1): i32
        table.insert(descriptor(
            1,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            1,
        ));
        // TypeId(2): &mut i32
        table.insert(descriptor(
            2,
            TypeKind::Reference {
                pointee: TypeId(1),
                mutable: true,
            },
            2,
        ));
        // TypeId(3): transparent wrapper peeling to *const Node (TypeId(4))
        table.insert(descriptor(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: vec![TypeId(5)],
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: TypeId(4),
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            4,
        ));
        // TypeId(4): *const Node (TypeId(5))
        table.insert(descriptor(
            4,
            TypeKind::RawPointer {
                pointee: TypeId(5),
                mutable: false,
            },
            4,
        ));
        // TypeId(5): recursive struct Node { val: i32, next: *const Node }
        table.insert(descriptor(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: StrId(1),
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(2)),
                            ty: TypeId(1),
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(3)),
                            ty: TypeId(4),
                            offset: 4,
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            5,
        ));

        assert_eq!(table.ptr_info(TypeId(1)), None);
        assert_eq!(table.ptr_info(TypeId(2)), Some((TypeId(1), true, false)));
        assert_eq!(table.pointee(TypeId(2)), Some(TypeId(1)));
        assert_eq!(table.ptr_info(TypeId(3)), Some((TypeId(5), false, true)));
        assert_eq!(table.pointee(TypeId(3)), Some(TypeId(5)));

        let mut without_ptrs = Vec::new();
        table.visit_types(TypeId(5), TypeWalk::ByValue, &mut |id| {
            without_ptrs.push(id)
        });
        assert_eq!(without_ptrs, vec![TypeId(5), TypeId(1), TypeId(4)]);

        let mut through_ptrs = Vec::new();
        table.visit_types(TypeId(3), TypeWalk::ThroughPointers, &mut |id| {
            through_ptrs.push(id)
        });
        assert_eq!(
            through_ptrs,
            vec![TypeId(3), TypeId(4), TypeId(5), TypeId(1)]
        );

        let mut with_args_3 = Vec::new();
        table.visit_types(TypeId(3), TypeWalk::WithAdtArgs, &mut |id| {
            with_args_3.push(id)
        });
        assert_eq!(
            with_args_3,
            vec![TypeId(3), TypeId(5), TypeId(1), TypeId(4)]
        );

        // An ADT with an unstored generic argument: `ThroughPointers` skips `args`, `WithAdtArgs` visits it.
        table.insert(descriptor(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 6,
                },
                args: vec![TypeId(2)],
                kind: AdtKind::Struct {
                    name: StrId(4),
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            6,
        ));
        let mut skip_args = Vec::new();
        table.visit_types(TypeId(6), TypeWalk::ThroughPointers, &mut |id| {
            skip_args.push(id)
        });
        assert_eq!(skip_args, vec![TypeId(6)]);

        let mut with_args = Vec::new();
        table.visit_types(TypeId(6), TypeWalk::WithAdtArgs, &mut |id| {
            with_args.push(id)
        });
        assert_eq!(with_args, vec![TypeId(6), TypeId(2), TypeId(1)]);
    }

    #[test]
    fn type_table_insert_remove_replace_and_canonical_wire_bytes() {
        let d1 = descriptor(1, TypeKind::Bool, 1);
        let d2 = descriptor(2, TypeKind::Char, 2);
        let d3 = descriptor(3, TypeKind::Never, 3);
        let d4 = descriptor(4, TypeKind::Str, 4);

        let mut forward = TypeTable::new();
        for d in [&d1, &d2, &d3, &d4] {
            assert!(forward.insert(d.clone()));
        }
        assert!(!forward.insert(d2.clone()));

        let mut reversed = TypeTable::new();
        for d in [&d4, &d3, &d2, &d1] {
            assert!(reversed.insert(d.clone()));
        }
        assert_eq!(forward, reversed);
        forward.verify().expect("forward verifies");
        reversed.verify().expect("reversed verifies");

        // Serialization produces identical sorted wire bytes regardless of insertion order.
        let bytes_fwd = postcard::to_allocvec(&forward).expect("serialize forward");
        let bytes_rev = postcard::to_allocvec(&reversed).expect("serialize reversed");
        assert_eq!(bytes_fwd, bytes_rev);

        let decoded: TypeTable = postcard::from_bytes(&bytes_rev).expect("deserialize");
        assert_eq!(decoded, forward);
        assert_eq!(
            decoded.ids().collect::<Vec<_>>(),
            vec![TypeId(1), TypeId(2), TypeId(3), TypeId(4)]
        );

        // Removing first, middle, last, and absent ids keeps index & entries consistent.
        assert!(!reversed.remove(TypeId(99)));
        assert!(reversed.remove(TypeId(4))); // index 0 -> swaps with last
        assert!(reversed.remove(TypeId(2))); // middle
        assert!(reversed.remove(TypeId(1))); // last
        assert_eq!(reversed.len(), 1);
        assert_eq!(reversed.get(TypeId(3)), Some(&d3));
        assert_eq!(reversed.get(TypeId(4)), None);
        reversed.verify().expect("after removes");

        // Replace updates existing or inserts missing.
        let mut d3_updated = d3.clone();
        d3_updated.kind = TypeKind::Opaque;
        reversed.replace(d3_updated.clone());
        assert_eq!(reversed.get(TypeId(3)), Some(&d3_updated));
        reversed.replace(d1.clone());
        assert_eq!(reversed.len(), 2);
        assert_eq!(reversed.get(TypeId(1)), Some(&d1));
        reversed.verify().expect("after replace");

        // `from_vec` deduplicates keeping first occurrence.
        let deduped = TypeTable::from_vec(vec![d3.clone(), d1.clone(), d3_updated]);
        assert_eq!(deduped.len(), 2);
        assert_eq!(deduped.get(TypeId(3)), Some(&d3));
        assert_eq!(deduped.get(TypeId(1)), Some(&d1));
        deduped.verify().expect("deduped verifies");
    }

    #[test]
    fn layout_shape_and_drop_kind_derive_queries_consistently() {
        let zst = LayoutFacts::zst();
        assert_eq!(zst.size(), Some(0));
        assert_eq!(zst.unsized_prefix(), None);
        assert_eq!(zst.align(), Some(1));
        assert!(zst.is_sized());
        assert!(zst.is_zst());
        assert!(zst.is_1zst());
        assert!(!zst.needs_drop());
        assert!(!zst.has_own_drop());

        let aligned_zst = LayoutFacts::sized(0, NonZeroU64::new(8).unwrap());
        assert!(aligned_zst.is_zst());
        assert!(!aligned_zst.is_1zst());

        let unsized_tail =
            LayoutFacts::unsized_layout(12, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own);
        assert_eq!(unsized_tail.size(), None);
        assert_eq!(unsized_tail.unsized_prefix(), Some(12));
        assert_eq!(unsized_tail.align(), Some(4));
        assert!(!unsized_tail.is_sized());
        assert!(!unsized_tail.is_zst());
        assert!(unsized_tail.needs_drop());
        assert!(unsized_tail.has_own_drop());

        let unknown_sized = LayoutFacts::unknown(true).with_drop(DropKind::Structural);
        assert_eq!(unknown_sized.size(), None);
        assert_eq!(unknown_sized.align(), None);
        assert!(unknown_sized.is_sized());
        assert!(!unknown_sized.is_zst());
        assert!(unknown_sized.needs_drop());
        assert!(!unknown_sized.has_own_drop());
    }

    #[test]
    fn specialized_enum_repr_overlay_never_serializes_and_derives_primitive_enum() {
        let mut table = TypeTable::new();
        let mut opt = descriptor(
            1,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: StrId(0),
                            fields: Vec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: StrId(1),
                            fields: Vec::new(),
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            1,
        );
        opt.layout = LayoutFacts::sized(1, NonZeroU64::MIN);
        opt.js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
        table.insert(opt);

        assert_eq!(
            table.enum_repr(TypeId(1)),
            Some(EnumRepr::Tag { fieldless: false })
        );
        assert!(!table.is_primitive_enum(TypeId(1)));

        // Install link-time specialization in the non-serialized overlay.
        table.set_specialized_enum_repr(TypeId(1), SpecializedEnumRepr::IntTag { fieldless: true });
        table.set_sentinel_none(Some("$sn".to_owned()));
        assert_eq!(
            table.enum_repr(TypeId(1)),
            Some(EnumRepr::IntTag { fieldless: true })
        );
        assert!(table.is_primitive_enum(TypeId(1)));

        // Round-tripping through postcard strips the link-time overlay cleanly.
        let bytes = postcard::to_allocvec(&table).expect("serialize type table");
        let decoded: TypeTable = postcard::from_bytes(&bytes).expect("deserialize type table");
        assert_eq!(
            decoded.enum_repr(TypeId(1)),
            Some(EnumRepr::Tag { fieldless: false })
        );
        assert!(!decoded.is_primitive_enum(TypeId(1)));
        assert_eq!(decoded.sentinel_none(), None);
        assert_eq!(decoded.specialized_enum_repr(TypeId(1)), None);
    }

    #[test]
    fn export_schema_rejects_duplicate_keys_and_preserves_order() {
        let def_ref = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            link_name: StrId(9),
        };
        let schema = ExportSchema::try_new(
            vec![(1, StrId(10)), (0, StrId(11))],
            vec![
                (
                    0,
                    0,
                    ExportFieldPolicy::Wire {
                        rename: Some(StrId(2)),
                        default: ExportFieldDefault::Default(Some(def_ref)),
                        skip_if_none: true,
                    },
                ),
                (
                    0,
                    1,
                    ExportFieldPolicy::Omit {
                        default_fn: Some(def_ref),
                    },
                ),
            ],
        )
        .expect("unique keys verify");
        assert_eq!(schema.variant_names, vec![(1, StrId(10)), (0, StrId(11))]);
        assert_eq!(
            schema.field(0, 0).and_then(ExportFieldPolicy::rename),
            Some(StrId(2))
        );
        assert!(schema.field(0, 1).is_some_and(ExportFieldPolicy::is_omit));

        // Duplicate variant rename fails.
        assert!(ExportSchema::try_new(vec![(0, StrId(1)), (0, StrId(2))], Vec::new()).is_err());
        // Duplicate (variant, field) entry fails.
        assert!(ExportSchema::try_new(
            Vec::new(),
            vec![
                (0, 0, ExportFieldPolicy::Omit { default_fn: None }),
                (0, 0, ExportFieldPolicy::Omit { default_fn: None }),
            ],
        )
        .is_err());
        // Duplicate wire rename within the same variant fails.
        assert!(ExportSchema::try_new(
            Vec::new(),
            vec![
                (
                    0,
                    0,
                    ExportFieldPolicy::Wire {
                        rename: Some(StrId(5)),
                        default: ExportFieldDefault::Required,
                        skip_if_none: false,
                    },
                ),
                (
                    0,
                    1,
                    ExportFieldPolicy::Wire {
                        rename: Some(StrId(5)),
                        default: ExportFieldDefault::Required,
                        skip_if_none: false,
                    },
                ),
            ],
        )
        .is_err());
    }

    #[test]
    fn sig_abi_rust_call_carries_spread_arity() {
        let rust_sig = SigDescriptor {
            inputs: vec![TypeId(1)],
            output: TypeId(2),
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: true,
        };
        assert_eq!(rust_sig.spread_arity(), None);

        let call_sig = SigDescriptor {
            inputs: vec![TypeId(1), TypeId(2)],
            output: TypeId(3),
            abi: SigAbi::RustCall {
                spread_arity: Some(2),
            },
            track_caller: false,
            unwind: true,
        };
        assert_eq!(call_sig.spread_arity(), Some(2));
        let encoded = postcard::to_allocvec(&call_sig).expect("encode sig");
        let decoded: SigDescriptor = postcard::from_bytes(&encoded).expect("decode sig");
        assert_eq!(decoded, call_sig);
    }

    #[test]
    fn type_table_truncate_restores_entries_index_overlays_and_sentinel() {
        let mut table = TypeTable::new();
        table.insert(descriptor(1, TypeKind::Bool, 1));
        table.insert(descriptor(2, TypeKind::Char, 2));
        table.set_specialized_enum_repr(TypeId(2), SpecializedEnumRepr::IntTag { fieldless: true });

        let expected = table.clone();
        let mark = table.len();

        table.insert(descriptor(3, TypeKind::Never, 3));
        table.insert(descriptor(4, TypeKind::Str, 4));
        table.set_specialized_enum_repr(
            TypeId(4),
            SpecializedEnumRepr::SentinelNiche {
                none_variant: 0,
                some_variant: 1,
                some_field: 0,
            },
        );
        table.set_sentinel_none(Some("$sn".to_owned()));
        assert_eq!(table.len(), 4);
        assert_eq!(table.sentinel_none(), Some("$sn"));

        table.truncate(mark, true);
        assert_eq!(table, expected);
        assert_eq!(table.len(), 2);
        assert_eq!(table.get(TypeId(3)), None);
        assert_eq!(table.get(TypeId(4)), None);
        assert_eq!(table.specialized_enum_repr(TypeId(4)), None);
        assert_eq!(
            table.specialized_enum_repr(TypeId(2)),
            Some(SpecializedEnumRepr::IntTag { fieldless: true })
        );
        assert_eq!(table.sentinel_none(), None);
        table.verify().expect("truncated type table verifies");

        // When sentinel_none was already set before the checkpoint, `clear_sentinel = false` preserves it.
        table.set_sentinel_none(Some("$existing".to_owned()));
        let expected_with_sentinel = table.clone();
        table.insert(descriptor(5, TypeKind::Opaque, 5));
        table.truncate(mark, false);
        assert_eq!(table, expected_with_sentinel);
        assert_eq!(table.sentinel_none(), Some("$existing"));
        table
            .verify()
            .expect("truncated type table with preserved sentinel verifies");
    }

    #[test]
    fn type_table_cow_clone_overrides_and_delta_truncate() {
        let mut base = TypeTable::new();
        base.insert(descriptor(1, TypeKind::Bool, 1));
        base.insert(descriptor(2, TypeKind::Char, 2));
        base.insert(descriptor(3, TypeKind::Never, 3));

        // Cloning shares the same Arc<TypeTableBase> in O(1).
        let mut overlay = base.clone();
        assert!(Arc::ptr_eq(&base.base, &overlay.base));
        assert!(overlay.extra.is_empty());
        assert!(overlay.overrides.is_none());
        assert!(overlay.override_bits.is_empty());

        // Inserting into a shared clone appends to `extra` without detaching `base`.
        assert!(!overlay.insert(descriptor(2, TypeKind::Str, 2)));
        assert!(overlay.insert(descriptor(4, TypeKind::Str, 4)));
        assert!(Arc::ptr_eq(&base.base, &overlay.base));
        assert_eq!(base.len(), 3);
        assert_eq!(base.get(TypeId(4)), None);
        assert_eq!(overlay.len(), 4);
        assert_eq!(overlay.extra.len(), 1);
        assert_eq!(
            overlay.iter_from(2).map(|d| d.id).collect::<Vec<_>>(),
            vec![TypeId(3), TypeId(4)]
        );
        assert_eq!(
            overlay.iter_from(3).map(|d| d.id).collect::<Vec<_>>(),
            vec![TypeId(4)]
        );

        // Mutating a shared base entry via `get_mut` writes into `overrides` without touching `base`.
        let d2 = overlay.get_mut(TypeId(2)).expect("base entry exists");
        d2.js.is_indirect = true;
        assert!(Arc::ptr_eq(&base.base, &overlay.base));
        assert!(!base.get(TypeId(2)).unwrap().js.is_indirect);
        assert!(overlay.get(TypeId(2)).unwrap().js.is_indirect);
        assert_eq!(overlay.overrides.as_ref().map(|m| m.len()), Some(1));
        assert!(overlay.has_override(1));
        assert!(!overlay.has_override(0));

        // `iter()` and `get_at()` yield overridden descriptors at their deterministic base positions.
        let iterated: Vec<(TypeId, bool)> =
            overlay.iter().map(|d| (d.id, d.js.is_indirect)).collect();
        assert_eq!(
            iterated,
            vec![
                (TypeId(1), false),
                (TypeId(2), true),
                (TypeId(3), false),
                (TypeId(4), false),
            ]
        );
        let reversed_iter: Vec<(TypeId, bool)> = overlay
            .iter()
            .rev()
            .map(|d| (d.id, d.js.is_indirect))
            .collect();
        assert_eq!(
            reversed_iter,
            vec![
                (TypeId(4), false),
                (TypeId(3), false),
                (TypeId(2), true),
                (TypeId(1), false),
            ]
        );
        assert!(overlay.get_at(1).unwrap().js.is_indirect);
        assert_eq!(overlay.get_at(3).unwrap().id, TypeId(4));
        overlay
            .verify()
            .expect("overlay with overrides and extra verifies");

        // Postcard Serialize/Deserialize roundtrips identically and flattens overrides + extra.
        let wire = postcard::to_allocvec(&overlay).expect("serialize overlay TypeTable");
        let decoded: TypeTable =
            postcard::from_bytes(&wire).expect("deserialize overlay TypeTable");
        assert_eq!(decoded, overlay);
        assert!(decoded.get(TypeId(2)).unwrap().js.is_indirect);
        assert_eq!(decoded.len(), 4);
        assert!(decoded.overrides.is_none());
        assert!(decoded.override_bits.is_empty());
        assert!(decoded.extra.is_empty());
        decoded.verify().expect("decoded verifies");

        // Delta truncation drops only `extra` without detaching `base` or disturbing `overrides`.
        overlay
            .set_specialized_enum_repr(TypeId(4), SpecializedEnumRepr::IntTag { fieldless: true });
        overlay.truncate(3, false);
        assert!(Arc::ptr_eq(&base.base, &overlay.base));
        assert!(overlay.extra.is_empty());
        assert_eq!(overlay.len(), 3);
        assert_eq!(overlay.get(TypeId(4)), None);
        assert_eq!(overlay.specialized_enum_repr(TypeId(4)), None);
        assert!(overlay.get(TypeId(2)).unwrap().js.is_indirect);
        assert!(!base.get(TypeId(2)).unwrap().js.is_indirect);
        overlay
            .verify()
            .expect("overlay after delta truncate verifies");
    }

    #[test]
    fn type_table_override_bits_multilimb_compact_base_and_o1_arc_cloning() {
        let mut base = TypeTable::new();
        // > 128 entries to exercise 3 64-bit bitset words (indices 0, 63, 64, 129).
        for i in 1u128..=135 {
            let high_entropy = (i.wrapping_mul(0x9e37_79b9_7f4a_7c15_u128) << 64) ^ i;
            assert!(base.insert(descriptor(high_entropy, TypeKind::Bool, high_entropy)));
        }
        let id_at = |idx: usize| base.get_at(idx).expect("in bounds").id;

        // Clean compact_base on shared table is a no-op (keeps Arc shared).
        let mut overlay = base.clone();
        overlay.compact_base();
        assert!(Arc::ptr_eq(&base.base, &overlay.base));

        // Override entries spanning word boundaries (0, 63, 64, 129) via get_mut & replace.
        let mutated_indices = [0usize, 63, 64, 129];
        overlay.get_mut(id_at(0)).unwrap().js.is_indirect = true;
        overlay.get_mut(id_at(63)).unwrap().js.is_indirect = true;
        let mut replaced_64 = overlay.get(id_at(64)).unwrap().clone();
        replaced_64.js.is_indirect = true;
        overlay.replace(replaced_64);
        overlay.get_mut(id_at(129)).unwrap().js.is_indirect = true;
        assert_eq!(overlay.override_bits.len(), 135usize.div_ceil(64));
        assert!(Arc::ptr_eq(&base.base, &overlay.base));

        // Also append extra entries and attach specialized enum repr + sentinel.
        let extra_id = TypeId(0xdead_beef_cafe_babe_1234_5678_9abc_def0);
        assert!(overlay.insert(descriptor(extra_id.0, TypeKind::Char, extra_id.0)));
        overlay
            .set_specialized_enum_repr(id_at(64), SpecializedEnumRepr::IntTag { fieldless: true });
        overlay.set_sentinel_none(Some("$sn".to_owned()));

        // Cloning shares base, overrides, and specialized_enum_reprs Arcs in O(1).
        let shared_clone = overlay.clone();
        assert!(Arc::ptr_eq(&overlay.base, &shared_clone.base));
        assert!(Arc::ptr_eq(
            overlay.overrides.as_ref().unwrap(),
            shared_clone.overrides.as_ref().unwrap()
        ));
        assert!(Arc::ptr_eq(
            overlay.specialized_enum_reprs.as_ref().unwrap(),
            shared_clone.specialized_enum_reprs.as_ref().unwrap()
        ));
        assert_eq!(overlay, shared_clone);

        // Verify override_bits hit/miss on get(), get_at(), iter(), iter().rev(), and iter_from().
        for idx in 0..135 {
            let expected = mutated_indices.contains(&idx);
            let id = id_at(idx);
            assert_eq!(overlay.get(id).unwrap().js.is_indirect, expected);
            assert_eq!(overlay.get_at(idx).unwrap().js.is_indirect, expected);
            assert!(!base.get(id).unwrap().js.is_indirect);
        }
        assert_eq!(overlay.get(extra_id).unwrap().kind, TypeKind::Char);
        assert_eq!(
            overlay.iter().map(|d| d.js.is_indirect).collect::<Vec<_>>(),
            overlay
                .iter()
                .rev()
                .map(|d| d.js.is_indirect)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
        );
        assert!(overlay.iter_from(63).next().unwrap().js.is_indirect);
        assert!(overlay.iter_from(64).next().unwrap().js.is_indirect);
        assert!(!overlay.iter_from(65).next().unwrap().js.is_indirect);
        overlay.verify().expect("multi-limb overlay verifies");

        // compact_base flattens overrides + extra into a fresh clean base while preserving
        // specialized_enum_reprs, sentinel_none, and leaving both `base` and `shared_clone` intact.
        overlay.compact_base();
        assert!(!Arc::ptr_eq(&base.base, &overlay.base));
        assert!(overlay.overrides.is_none());
        assert!(overlay.override_bits.is_empty());
        assert!(overlay.extra.is_empty());
        assert!(overlay.extra_by_id.is_empty());
        assert_eq!(overlay.len(), 136);
        assert_eq!(overlay, shared_clone);
        assert_eq!(
            overlay.specialized_enum_repr(id_at(64)),
            Some(SpecializedEnumRepr::IntTag { fieldless: true })
        );
        assert_eq!(overlay.sentinel_none(), Some("$sn"));
        for idx in 0..135 {
            let expected = mutated_indices.contains(&idx);
            assert_eq!(overlay.get(id_at(idx)).unwrap().js.is_indirect, expected);
            assert!(!base.get(id_at(idx)).unwrap().js.is_indirect);
        }
        assert_eq!(overlay.get(extra_id).unwrap().kind, TypeKind::Char);
        overlay.verify().expect("compacted table verifies");
        shared_clone.verify().expect("shared clone still verifies");
    }

    #[test]
    fn is_primitive_enum_handles_baseline_zst_and_specialized_reprs_in_one_lookup() {
        let mut table = TypeTable::new();
        let make_enum = |id: u128, layout: LayoutFacts, repr: Option<WireEnumRepr>| {
            let mut d = descriptor(id, TypeKind::Opaque, id);
            d.layout = layout;
            d.js.enum_repr = repr;
            d
        };
        let sized = LayoutFacts::sized(1, NonZeroU64::MIN);
        table.insert(make_enum(
            1,
            sized,
            Some(WireEnumRepr::Number {
                width: IntWidth::W8,
                signed: false,
            }),
        ));
        table.insert(make_enum(
            2,
            sized,
            Some(WireEnumRepr::Tag { fieldless: true }),
        ));
        table.insert(make_enum(
            3,
            sized,
            Some(WireEnumRepr::Tag { fieldless: false }),
        ));
        table.insert(make_enum(
            4,
            LayoutFacts::zst(),
            Some(WireEnumRepr::Tag { fieldless: true }),
        ));
        table.insert(make_enum(5, sized, None));

        assert!(table.is_primitive_enum(TypeId(1)));
        assert!(table.is_primitive_enum(TypeId(2)));
        assert!(!table.is_primitive_enum(TypeId(3)));
        assert!(!table.is_primitive_enum(TypeId(4)));
        assert!(!table.is_primitive_enum(TypeId(5)));
        assert!(!table.is_primitive_enum(TypeId(999)));

        // Specializing a non-primitive enum to fieldless IntTag flips it to primitive;
        // specializing a primitive enum to NullNiche flips it to non-primitive; ZST stays false.
        table.set_specialized_enum_repr(TypeId(3), SpecializedEnumRepr::IntTag { fieldless: true });
        table.set_specialized_enum_repr(
            TypeId(2),
            SpecializedEnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            },
        );
        table.set_specialized_enum_repr(TypeId(4), SpecializedEnumRepr::IntTag { fieldless: true });

        assert!(table.is_primitive_enum(TypeId(1)));
        assert!(!table.is_primitive_enum(TypeId(2)));
        assert!(table.is_primitive_enum(TypeId(3)));
        assert!(!table.is_primitive_enum(TypeId(4)));
        assert!(!table.is_primitive_enum(TypeId(5)));

        // Clearing specialization restores baseline behavior and frees the overlay map when empty.
        table.clear_specialized_enum_repr(TypeId(3));
        table.clear_specialized_enum_repr(TypeId(2));
        table.clear_specialized_enum_repr(TypeId(4));
        assert!(table.specialized_enum_reprs.is_none());
        assert!(table.is_primitive_enum(TypeId(2)));
        assert!(!table.is_primitive_enum(TypeId(3)));
    }

    #[test]
    fn verify_descriptor_rejects_duplicate_named_field_keys_in_struct_and_enum_variant() {
        let def = DefinitionId {
            crate_id: 1,
            local_hash: 42,
        };
        let make_field = |key: FieldKey, offset: u64| FieldDescriptor {
            key,
            ty: TypeId(1),
            offset,
        };

        // Struct with distinct names and transparent fields verifies.
        let mut ok_struct = TypeTable::new();
        ok_struct.insert(descriptor(1, TypeKind::Bool, 1));
        ok_struct.insert(descriptor(
            2,
            TypeKind::Adt {
                def,
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: vec![
                        make_field(FieldKey::Name(StrId(1)), 0),
                        make_field(FieldKey::Name(StrId(2)), 1),
                        make_field(FieldKey::Transparent, 2),
                        make_field(FieldKey::Transparent, 2),
                    ],
                },
                meta: AdtMeta::default(),
            },
            2,
        ));
        ok_struct.verify().expect("unique struct field keys verify");

        // Struct with duplicate `FieldKey::Name` is rejected (both small <=16 and large >16 paths).
        for count in [2usize, 20usize] {
            let mut dup_struct = TypeTable::new();
            dup_struct.insert(descriptor(1, TypeKind::Bool, 1));
            let mut fields: Vec<FieldDescriptor> = (0..count - 1)
                .map(|i| make_field(FieldKey::Name(StrId(i as u32 + 1)), i as u64))
                .collect();
            fields.push(make_field(FieldKey::Name(StrId(1)), count as u64));
            dup_struct.insert(descriptor(
                2,
                TypeKind::Adt {
                    def,
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: StrId(0),
                        fields,
                    },
                    meta: AdtMeta::default(),
                },
                2,
            ));
            let err = dup_struct
                .verify()
                .expect_err("duplicate struct field name must fail verify");
            assert!(err.to_string().contains("duplicate field name"), "{err}");
        }

        // Enum sharing field names across DIFFERENT variants verifies; duplicate within ONE fails.
        let mut ok_enum = TypeTable::new();
        ok_enum.insert(descriptor(1, TypeKind::Bool, 1));
        ok_enum.insert(descriptor(
            2,
            TypeKind::Adt {
                def,
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: StrId(10),
                            fields: vec![make_field(FieldKey::Name(StrId(1)), 0)],
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: StrId(11),
                            fields: vec![make_field(FieldKey::Name(StrId(1)), 0)],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            2,
        ));
        ok_enum
            .verify()
            .expect("shared field names across distinct enum variants verify");

        let mut dup_enum = TypeTable::new();
        dup_enum.insert(descriptor(1, TypeKind::Bool, 1));
        dup_enum.insert(descriptor(
            2,
            TypeKind::Adt {
                def,
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants: vec![VariantDescriptor {
                        name: StrId(10),
                        fields: vec![
                            make_field(FieldKey::Name(StrId(7)), 0),
                            make_field(FieldKey::Name(StrId(7)), 1),
                        ],
                        logical_discr: 0,
                    }],
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            2,
        ));
        let err = dup_enum
            .verify()
            .expect_err("duplicate enum variant field name must fail verify");
        assert!(err.to_string().contains("duplicate field name"), "{err}");
    }
}
