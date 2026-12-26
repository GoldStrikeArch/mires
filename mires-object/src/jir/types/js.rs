//! JavaScript representation facts, type shapes, and wire vs link-time enum representations.

use serde::{Deserialize, Serialize};

use crate::index_vec::IndexVec;

use super::{FieldDescriptor, FieldIdx, IntWidth, TypeId, VariantIdx};

/// JavaScript representation facts precomputed from `tcx`. Every fact describes the type's
/// runtime JS representation: a transparent wrapper carries the facts of the type it peels to.
#[expect(
    clippy::struct_excessive_bools,
    reason = "postcard wire schema recording orthogonal JS representation facts"
)]
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct JsFacts {
    /// Whether a reference to a place of this type is the place's own JS value (and `Deref` a
    /// no-op).
    ///
    /// Everything except the JS primitives is indirect. A pointer — a reference or a raw one — is
    /// **direct**, and deliberately so: a `{ buf, off }` slot record is an object, but an
    /// immutable one with no identity worth preserving. A **transparent union is direct**,
    /// whatever its field is: `MaybeUninit::uninit()` is `undefined`. An enum whose every variant
    /// is fieldless is a number or a string ([`EnumRepr`]) and so is **direct** for the same
    /// reason a `bool` is.
    pub is_indirect: bool,
    /// Whether `Operand::Copy` of this type has to clone the JS object rather than alias it.
    pub needs_clone: bool,
    /// Whether a **union** is among the transparent wrappers this type peels through, so its
    /// value may be `undefined` (`MaybeUninit::uninit()`).
    pub crosses_transparent_union: bool,
    /// The one field a transparent aggregate is represented as (`repr(transparent)` struct,
    /// single-non-ZST union, `Box<T, A>` with ZST allocator, or packed newtype). `None` for an
    /// ordinary type.
    pub transparent: Option<TransparentField>,
    /// The type with every transparent wrapper (and pattern) peeled off: the type whose JavaScript
    /// representation a value of this type actually has. Equal to the type's own id when there is
    /// nothing to peel. Bounded at 16 levels.
    pub peeled: TypeId,
    /// Whether the type is a one-byte element (`u8`, `i8`, or a fieldless enum with a one-byte
    /// integer `repr`), so a buffer of them is a buffer of bytes and `len` in elements is `len`
    /// in bytes.
    pub byte_element: bool,
    /// Mutually exclusive representation shape (`Int`, `Pointer`, `Enum`, `UnsizedTail`,
    /// `PositionalFields`, `Coroutine`, or `Plain`).
    pub shape: JsShape,
    /// Whether this Rust type satisfies `core::marker::Freeze` (contains no `UnsafeCell` outside
    /// indirection), as reported by `Ty::is_freeze(tcx, typing_env())`. Defaults to `false`
    /// (fail-closed: assumes interior mutability unless proven `Freeze`).
    pub is_freeze: bool,
}

impl JsFacts {
    /// Constructs plain (direct, non-cloning, unpeeled) [`JsFacts`] for `peeled`.
    #[must_use]
    pub const fn plain(peeled: TypeId) -> Self {
        Self {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled,
            byte_element: false,
            shape: JsShape::Plain,
            is_freeze: false,
        }
    }

    /// Integer facts if this type is an integer (after peeling patterns and transparent wrappers).
    #[must_use]
    pub const fn int(&self) -> Option<IntFacts> {
        match self.shape {
            JsShape::Int(int) => Some(int),
            _ => None,
        }
    }

    /// JavaScript shape of a reference or raw pointer type.
    #[must_use]
    pub const fn pointer_form(&self) -> Option<PointerForm> {
        match self.shape {
            JsShape::Pointer(form) => Some(form),
            _ => None,
        }
    }

    /// Baseline wire-encoded enum representation (`Number`, `Tag`, or `State`), or `None` for a
    /// non-enum. [`JsShape::Coroutine`] implicitly reports [`WireEnumRepr::State`].
    #[must_use]
    pub const fn enum_repr(&self) -> Option<WireEnumRepr> {
        match self.shape {
            JsShape::Enum(repr) => Some(repr),
            JsShape::Coroutine { .. } => Some(WireEnumRepr::State),
            _ => None,
        }
    }

    /// Unsized tail field of a struct that has one (`PointerForm::FatTail`).
    #[must_use]
    pub const fn unsized_tail(&self) -> Option<TransparentField> {
        match self.shape {
            JsShape::UnsizedTail(tail) => Some(tail),
            _ => None,
        }
    }

    /// Positional fields for tuples, arrays (single element), closures, coroutine closures, and
    /// coroutine upvars. Empty for structs/unions (whose fields live on
    /// [`super::AdtKind`]), enums, and non-aggregates.
    #[must_use]
    pub fn positional_fields(&self) -> &[FieldDescriptor] {
        match &self.shape {
            JsShape::PositionalFields(fields)
            | JsShape::Coroutine {
                upvar_fields: fields,
            } => fields.as_slice(),
            _ => &[],
        }
    }

    /// Mutable access to positional fields for tuples, arrays, closures, or coroutine upvars.
    pub fn positional_fields_mut(&mut self) -> Option<&mut IndexVec<FieldIdx, FieldDescriptor>> {
        match &mut self.shape {
            JsShape::PositionalFields(fields)
            | JsShape::Coroutine {
                upvar_fields: fields,
            } => Some(fields),
            _ => None,
        }
    }
}

/// Mutually exclusive JavaScript representation shape carried by [`JsFacts`].
///
/// Eliminates double-serialized struct/union fields and makes contradictory combinations (such as
/// `int` + `pointer_form` or `enum_repr` + `unsized_tail`) unrepresentable at compile time.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum JsShape {
    /// Append-only: postcard serializes this enum by index.
    #[default]
    Plain,
    Int(IntFacts),
    Pointer(PointerForm),
    Enum(WireEnumRepr),
    UnsizedTail(TransparentField),
    /// Positional fields for Tuple, Array (single element), Closure, or CoroutineClosure.
    /// Struct and Union fields live strictly on `AdtKind::{Struct, Union}::fields` (never duplicated).
    PositionalFields(IndexVec<FieldIdx, FieldDescriptor>),
    /// Coroutine after `StateTransform`: implicitly [`WireEnumRepr::State`] plus positional upvar
    /// fields.
    Coroutine {
        upvar_fields: IndexVec<FieldIdx, FieldDescriptor>,
    },
}

/// One field of a type that is the type's representation (transparent peel or unsized tail).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TransparentField {
    pub field: FieldIdx,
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
/// [`super::TypeTable`]'s non-serialized overlay, so `backend` can never construct or emit link-only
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

/// Maximum number of variants supported by [`SpecializedEnumRepr::TypeofUnion`], bounded by the
/// five mutually disjoint JS runtime `typeof` / `=== null` value domains.
pub const MAX_TYPEOF_UNION_VARIANTS: usize = 5;

/// Disjoint JavaScript runtime `typeof` / `=== null` category for one variant of a
/// [`SpecializedEnumRepr::TypeofUnion`] enum.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TypeofTag {
    /// All-ZST variant lowered directly to JS `null` (`v === null`).
    Null,
    /// Single `bool` payload lowered directly to JS `boolean` (`typeof v === "boolean"`).
    Boolean,
    /// Single JS-number payload (`f32`/`f64`/`<=32`-bit int/`char`/fieldless numeric enum)
    /// lowered directly to JS `number` (`typeof v === "number"`).
    Number,
    /// Single provably bare JS string payload (e.g. fieldless `WireEnumRepr::Tag`) lowered
    /// directly to JS `string` (`typeof v === "string"`).
    String,
    /// Single provably non-null JS object payload (`typeof v === "object" && v !== null`).
    Object,
    /// Single payload whose runtime JS value is provably either bare `string` or non-null
    /// `object` (e.g. `&str`, `Rc<str>`, `Arc<str>`, `&[u16]`, `Box<[u16]>`, `Rc<[u16]>`,
    /// `Arc<[u16]>`, whose final carrier depends on downstream `fat_str` / `rc_cell` /
    /// `utf16_str`).
    StringOrObject,
}

impl TypeofTag {
    /// Bitmask of atomic JS runtime domains (`null`, `boolean`, `number`, `string`, non-null
    /// `object`) this tag may inhabit. Two tags are mutually disjoint iff their masks do not
    /// intersect.
    #[must_use]
    pub const fn domain_mask(self) -> u8 {
        match self {
            Self::Null => 1 << 0,
            Self::Boolean => 1 << 1,
            Self::Number => 1 << 2,
            Self::String => 1 << 3,
            Self::Object => 1 << 4,
            Self::StringOrObject => (1 << 3) | (1 << 4),
        }
    }

    /// Stable discriminant byte for deterministic partition cache hashing.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Null => 0,
            Self::Boolean => 1,
            Self::Number => 2,
            Self::String => 3,
            Self::Object => 4,
            Self::StringOrObject => 5,
        }
    }

    /// Relative priority for choosing the catch-all (`else`) variant in a discriminant or switch
    /// chain: higher values are more expensive to test positively and therefore preferred last.
    #[must_use]
    const fn catch_all_priority(self) -> u8 {
        match self {
            Self::StringOrObject => 5,
            Self::Object => 4,
            Self::String => 3,
            Self::Boolean => 2,
            Self::Number => 1,
            Self::Null => 0,
        }
    }
}

/// Tag and sole non-ZST payload field index for one variant of a [`TypeofUnionRepr`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TypeofVariant {
    pub tag: TypeofTag,
    /// Index of the sole non-ZST payload field for non-`Null` variants (`0` for `Null`).
    field: u16,
}

impl TypeofVariant {
    /// Constructs a [`TypeofTag::Null`] (all-ZST) variant entry.
    #[must_use]
    pub const fn null() -> Self {
        Self {
            tag: TypeofTag::Null,
            field: 0,
        }
    }

    /// Constructs a non-`Null` single-payload variant entry, returning `None` if `tag` is
    /// [`TypeofTag::Null`] or `field` exceeds `u16::MAX`.
    #[must_use]
    pub const fn payload(tag: TypeofTag, field: FieldIdx) -> Option<Self> {
        if matches!(tag, TypeofTag::Null) || field.0 > u16::MAX as u32 {
            return None;
        }
        Some(Self {
            tag,
            field: field.0 as u16,
        })
    }

    /// Returns the sole non-ZST payload field index for non-`Null` variants, or `None` for
    /// [`TypeofTag::Null`].
    #[must_use]
    pub const fn field_idx(self) -> Option<FieldIdx> {
        match self.tag {
            TypeofTag::Null => None,
            TypeofTag::Boolean
            | TypeofTag::Number
            | TypeofTag::String
            | TypeofTag::Object
            | TypeofTag::StringOrObject => Some(FieldIdx(self.field as u32)),
        }
    }

    /// Raw stored field index (`0` for [`TypeofTag::Null`]) for deterministic hashing.
    #[must_use]
    pub const fn raw_field(self) -> u16 {
        self.field
    }
}

/// Compact `Copy` representation descriptor for [`SpecializedEnumRepr::TypeofUnion`].
///
/// Checked construction ([`Self::try_new`]) guarantees `2 <= len <= MAX_TYPEOF_UNION_VARIANTS`,
/// pairwise disjoint JS runtime domains across all active variants, and canonically zeroed
/// trailing slots.
///
/// Deliberately does NOT implement [`Serialize`] or [`Deserialize`]:
///
/// ```compile_fail
/// fn assert_serializable<T: serde::Serialize>() {}
/// assert_serializable::<mires_object::jir::types::TypeofUnionRepr>();
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TypeofUnionRepr {
    len: u8,
    variants: [TypeofVariant; MAX_TYPEOF_UNION_VARIANTS],
}

impl TypeofUnionRepr {
    /// Builds a [`TypeofUnionRepr`] if `entries` has `2..=MAX_TYPEOF_UNION_VARIANTS` variants
    /// whose [`TypeofTag`] runtime domains are pairwise disjoint.
    #[must_use]
    pub const fn try_new(entries: &[TypeofVariant]) -> Option<Self> {
        let len = entries.len();
        if len < 2 || len > MAX_TYPEOF_UNION_VARIANTS {
            return None;
        }
        let mut variants = [TypeofVariant::null(); MAX_TYPEOF_UNION_VARIANTS];
        let mut used_mask = 0u8;
        let mut i = 0;
        while i < len {
            let entry = entries[i];
            let mask = entry.tag.domain_mask();
            if (used_mask & mask) != 0 {
                return None;
            }
            used_mask |= mask;
            variants[i] = entry;
            i += 1;
        }
        Some(Self {
            len: len as u8,
            variants,
        })
    }

    /// Number of variants (`2..=MAX_TYPEOF_UNION_VARIANTS`).
    #[must_use]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    /// Always `false` because checked construction requires at least 2 variants.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// Active variant entries in `VariantIdx` order.
    #[must_use]
    pub fn variants(&self) -> &[TypeofVariant] {
        &self.variants[..self.len as usize]
    }

    /// Returns the entry for `idx` if in bounds.
    #[must_use]
    pub const fn variant(self, idx: VariantIdx) -> Option<TypeofVariant> {
        let i = idx.as_usize();
        if i < self.len as usize {
            Some(self.variants[i])
        } else {
            None
        }
    }

    /// Returns the [`VariantIdx`] of the [`TypeofTag::Null`] variant, if present.
    #[must_use]
    pub const fn null_variant(self) -> Option<VariantIdx> {
        let mut i = 0;
        while i < self.len as usize {
            if matches!(self.variants[i].tag, TypeofTag::Null) {
                return Some(VariantIdx(i as u32));
            }
            i += 1;
        }
        None
    }

    /// Whether any variant uses [`TypeofTag::Null`] (meaning JS `null` is a valid inhabitant).
    #[must_use]
    pub const fn has_null(self) -> bool {
        self.null_variant().is_some()
    }

    /// Returns `(variant_idx, field_idx)` for the [`TypeofTag::Object`] variant, if present.
    #[must_use]
    pub const fn object_variant(self) -> Option<(VariantIdx, FieldIdx)> {
        let mut i = 0;
        while i < self.len as usize {
            if matches!(self.variants[i].tag, TypeofTag::Object) {
                if let Some(field) = self.variants[i].field_idx() {
                    return Some((VariantIdx(i as u32), field));
                }
            }
            i += 1;
        }
        None
    }

    /// Chooses the catch-all (`else`) variant for discriminant ternaries: prefers compound
    /// `StringOrObject`/`Object` variants so they fall into the final branch without explicit
    /// tests.
    #[must_use]
    pub const fn catch_all_variant(self) -> VariantIdx {
        let mut best_idx = 0usize;
        let mut best_prio = self.variants[0].tag.catch_all_priority();
        let mut i = 1;
        while i < self.len as usize {
            let prio = self.variants[i].tag.catch_all_priority();
            if prio > best_prio {
                best_prio = prio;
                best_idx = i;
            }
            i += 1;
        }
        VariantIdx(best_idx as u32)
    }
}

/// Maximum number of variants supported by [`SpecializedEnumRepr::TaggedInt`].
pub const MAX_TAGGED_INT_VARIANTS: usize = 16;

/// Integer payload category for one variant of a [`TaggedIntRepr`] enum.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TaggedIntPayloadKind {
    /// All-ZST (unit) variant: encoded directly as its dense runtime tag `t`.
    Unit,
    /// `bool`: encoded as `t` (`false`) or `stride + t` (`true`), decoded via `(v >>> shift) !== 0`.
    Bool,
    /// Unsigned 8-bit integer (`u8`, `NonZeroU8`, or unsigned 8-bit fieldless enum).
    U8,
    /// Signed 8-bit integer (`i8`, `NonZeroI8`, or signed 8-bit fieldless enum).
    I8,
    /// Unsigned 16-bit integer (`u16`, `NonZeroU16`, or unsigned 16-bit fieldless enum).
    U16,
    /// Signed 16-bit integer (`i16`, `NonZeroI16`, or signed 16-bit fieldless enum).
    I16,
    /// Unicode scalar value (`char`, 21 bits `0..=0x10_FFFF`).
    Char,
    /// Unsigned 32-bit integer (`u32`, `usize`, `NonZeroU32`, `ZeroNicheU32`, or unsigned 32-bit
    /// fieldless enum).
    U32,
    /// Signed 32-bit integer (`i32`, `isize`, `NonZeroI32`, or signed 32-bit fieldless enum).
    I32,
}

impl TaggedIntPayloadKind {
    /// Stable discriminant byte for deterministic partition cache hashing.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Unit => 0,
            Self::Bool => 1,
            Self::U8 => 2,
            Self::I8 => 3,
            Self::U16 => 4,
            Self::I16 => 5,
            Self::Char => 6,
            Self::U32 => 7,
            Self::I32 => 8,
        }
    }

    /// Whether this payload needs 32-bit arithmetic encoding (`p * stride + t` / `Math.floor`),
    /// as opposed to pure 31-bit Smi bit-shifting (`(p << shift) | t`).
    #[must_use]
    pub const fn is_wide32(self) -> bool {
        matches!(self, Self::U32 | Self::I32)
    }

    /// Whether this variant carries no non-ZST payload.
    #[must_use]
    pub const fn is_unit(self) -> bool {
        matches!(self, Self::Unit)
    }
}

/// Payload kind and sole non-ZST field index for one variant of a [`TaggedIntRepr`].
///
/// Direct struct-literal construction is rejected so `Unit` variants always carry canonical
/// `field == 0` and payload variants never carry `TaggedIntPayloadKind::Unit`:
///
/// ```compile_fail
/// use mires_object::jir::types::{TaggedIntPayloadKind, TaggedIntVariant};
/// let _ = TaggedIntVariant { kind: TaggedIntPayloadKind::U32, field: 0 };
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TaggedIntVariant {
    pub kind: TaggedIntPayloadKind,
    /// Index of the sole non-ZST payload field for non-`Unit` variants (`0` for `Unit`).
    field: u16,
}

impl TaggedIntVariant {
    /// Constructs a [`TaggedIntPayloadKind::Unit`] (all-ZST) variant entry.
    #[must_use]
    pub const fn unit() -> Self {
        Self {
            kind: TaggedIntPayloadKind::Unit,
            field: 0,
        }
    }

    /// Constructs a single-payload variant entry, returning `None` if `kind` is
    /// [`TaggedIntPayloadKind::Unit`] or `field` exceeds `u16::MAX`.
    #[must_use]
    pub const fn payload(kind: TaggedIntPayloadKind, field: FieldIdx) -> Option<Self> {
        if kind.is_unit() || field.0 > u16::MAX as u32 {
            return None;
        }
        Some(Self {
            kind,
            field: field.0 as u16,
        })
    }

    /// Whether this variant carries no non-ZST payload.
    #[must_use]
    pub const fn is_unit(self) -> bool {
        self.kind.is_unit()
    }

    /// Returns the sole non-ZST payload field index for payload variants, or `None` for `Unit`.
    #[must_use]
    pub const fn field_idx(self) -> Option<FieldIdx> {
        if self.kind.is_unit() {
            None
        } else {
            Some(FieldIdx(self.field as u32))
        }
    }

    /// Raw stored field index (`0` for [`TaggedIntPayloadKind::Unit`]) for deterministic hashing.
    #[must_use]
    pub const fn raw_field(self) -> u16 {
        self.field
    }
}

/// Compact `Copy` representation descriptor for [`SpecializedEnumRepr::TaggedInt`].
///
/// Checked construction ([`Self::try_new`]) guarantees `2 <= len <= MAX_TAGGED_INT_VARIANTS`,
/// at least one non-`Unit` payload variant, valid power-of-two `stride` (`2`, `4`, `8`, or `16`),
/// consistent `wide32` classification, and canonically zeroed trailing slots.
///
/// Deliberately does NOT implement [`Serialize`] or [`Deserialize`], and keeps its fields private:
///
/// ```compile_fail
/// fn assert_serializable<T: serde::Serialize>() {}
/// assert_serializable::<mires_object::jir::types::TaggedIntRepr>();
/// ```
///
/// ```compile_fail
/// use mires_object::jir::types::{TaggedIntRepr, TaggedIntVariant, MAX_TAGGED_INT_VARIANTS};
/// let _ = TaggedIntRepr {
///     len: 2,
///     shift: 1,
///     wide32: false,
///     variants: [TaggedIntVariant::unit(); MAX_TAGGED_INT_VARIANTS],
/// };
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TaggedIntRepr {
    len: u8,
    shift: u8,
    wide32: bool,
    variants: [TaggedIntVariant; MAX_TAGGED_INT_VARIANTS],
}

impl TaggedIntRepr {
    /// Builds a [`TaggedIntRepr`] if `entries` has `2..=MAX_TAGGED_INT_VARIANTS` variants and at
    /// least one non-`Unit` payload variant.
    #[must_use]
    pub const fn try_new(entries: &[TaggedIntVariant]) -> Option<Self> {
        let len = entries.len();
        if len < 2 || len > MAX_TAGGED_INT_VARIANTS {
            return None;
        }
        let mut variants = [TaggedIntVariant::unit(); MAX_TAGGED_INT_VARIANTS];
        let mut has_payload = false;
        let mut wide32 = false;
        let mut i = 0;
        while i < len {
            let entry = entries[i];
            if !entry.is_unit() {
                has_payload = true;
            }
            if entry.kind.is_wide32() {
                wide32 = true;
            }
            variants[i] = entry;
            i += 1;
        }
        if !has_payload {
            return None;
        }
        let stride = (len as u32).next_power_of_two();
        let shift = stride.trailing_zeros() as u8;
        Some(Self {
            len: len as u8,
            shift,
            wide32,
            variants,
        })
    }

    /// Number of variants (`2..=MAX_TAGGED_INT_VARIANTS`).
    #[must_use]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    /// Always `false` because checked construction requires at least 2 variants.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// Bit shift (`1..=4`) equal to `log2(stride)`.
    #[must_use]
    pub const fn shift(self) -> u32 {
        self.shift as u32
    }

    /// Power-of-two tag stride (`2`, `4`, `8`, or `16`).
    #[must_use]
    pub const fn stride(self) -> u32 {
        1u32 << self.shift
    }

    /// Bitmask (`stride - 1`, i.e. `1`, `3`, `7`, or `15`) extracting the dense runtime tag.
    #[must_use]
    pub const fn mask(self) -> u32 {
        self.stride() - 1
    }

    /// Whether any variant carries a 32-bit payload (`U32`/`I32`) requiring exact IEEE-754
    /// `p * stride + t` / `Math.floor(v * (1 / stride))` encoding instead of pure 31-bit Smi
    /// shifts.
    #[must_use]
    pub const fn is_wide32(self) -> bool {
        self.wide32
    }

    /// Active variant entries in `VariantIdx` order.
    #[must_use]
    pub fn variants(&self) -> &[TaggedIntVariant] {
        &self.variants[..self.len as usize]
    }

    /// Returns the entry for `idx` if in bounds.
    #[must_use]
    pub const fn variant(self, idx: VariantIdx) -> Option<TaggedIntVariant> {
        let i = idx.as_usize();
        if i < self.len as usize {
            Some(self.variants[i])
        } else {
            None
        }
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
        none_variant: VariantIdx,
        some_variant: VariantIdx,
    },
    /// 2-variant raw-zero niche representation for 4-byte `u32` niche enums (`niche_start == 0`,
    /// e.g. `Option<NonZeroU32>` or `Option<NodeId>`): `none_variant` lowers directly to JS `0`
    /// and `some_variant` lowers directly to its non-zero unsigned `u32` payload (`1..=u32::MAX`).
    /// Never inhabits JS `null` or `undefined`.
    ZeroNicheU32 {
        none_variant: VariantIdx,
        some_variant: VariantIdx,
        some_field: FieldIdx,
    },
    /// Dense integer discriminant representation: variant `i` uses integer `i` (`0, 1, 2, ...`)
    /// directly when `fieldless` is true or under `TAG` when `fieldless` is false.
    IntTag { fieldless: bool },
    /// 2-variant private-sentinel-niche representation: `none_variant` lowers directly to a
    /// private module-scope sentinel object (`const $sn = {};`) and `some_variant` lowers
    /// directly to its single non-ZST payload field (`some_field`).
    SentinelNiche {
        none_variant: VariantIdx,
        some_variant: VariantIdx,
        some_field: FieldIdx,
    },
    /// 2-variant unboxed-Ok / boxed-Err representation: `ok_variant` lowers directly to its
    /// single non-ZST payload field (`ok_field`), while `err_variant` wraps its single non-ZST
    /// payload (`err_field`, key `_0`) in `new $er(e)` discriminated via `v instanceof $er`.
    ErrBox {
        ok_variant: VariantIdx,
        ok_field: FieldIdx,
        err_variant: VariantIdx,
        err_field: FieldIdx,
    },
    /// Multi-variant (`2..=5`) unboxed union discriminated solely by disjoint JS runtime
    /// `typeof` / `=== null` checks with zero wrapper object allocation.
    TypeofUnion(TypeofUnionRepr),
    /// Multi-variant (`2..=16`) bit-packed integer representation for `Copy` enums whose variants
    /// carry 0 or 1 integer/bool/char/fieldless-numeric-enum payload (`<= 32` bits), stored as a
    /// single unboxed JS number `payload * stride + tag` (or `(payload << shift) | tag`).
    TaggedInt(TaggedIntRepr),
}

impl SpecializedEnumRepr {
    /// Returns `(none_variant, some_variant, some_field)` for a 2-variant niche encoding
    /// (`NullNiche`, `ZeroNicheU32`, or `SentinelNiche`).
    #[must_use]
    pub const fn niche_variants(self) -> Option<(VariantIdx, VariantIdx, FieldIdx)> {
        match self {
            Self::NullNiche {
                none_variant,
                some_variant,
            } => Some((none_variant, some_variant, FieldIdx(0))),
            Self::ZeroNicheU32 {
                none_variant,
                some_variant,
                some_field,
            }
            | Self::SentinelNiche {
                none_variant,
                some_variant,
                some_field,
            } => Some((none_variant, some_variant, some_field)),
            Self::IntTag { .. }
            | Self::ErrBox { .. }
            | Self::TypeofUnion(_)
            | Self::TaggedInt(_) => None,
        }
    }

    /// Whether this enum uses [`Self::ZeroNicheU32`] (raw unsigned `u32`, `0` = None).
    #[must_use]
    pub const fn is_zero_niche_u32(self) -> bool {
        matches!(self, Self::ZeroNicheU32 { .. })
    }

    /// Returns `(ok_variant, ok_field, err_variant, err_field)` for an [`Self::ErrBox`] encoding.
    #[must_use]
    pub const fn err_box_variants(self) -> Option<(VariantIdx, FieldIdx, VariantIdx, FieldIdx)> {
        match self {
            Self::ErrBox {
                ok_variant,
                ok_field,
                err_variant,
                err_field,
            } => Some((ok_variant, ok_field, err_variant, err_field)),
            Self::NullNiche { .. }
            | Self::ZeroNicheU32 { .. }
            | Self::IntTag { .. }
            | Self::SentinelNiche { .. }
            | Self::TypeofUnion(_)
            | Self::TaggedInt(_) => None,
        }
    }

    /// Returns the [`TypeofUnionRepr`] descriptor for a [`Self::TypeofUnion`] encoding.
    #[must_use]
    pub const fn typeof_union(self) -> Option<TypeofUnionRepr> {
        match self {
            Self::TypeofUnion(repr) => Some(repr),
            Self::NullNiche { .. }
            | Self::ZeroNicheU32 { .. }
            | Self::IntTag { .. }
            | Self::SentinelNiche { .. }
            | Self::ErrBox { .. }
            | Self::TaggedInt(_) => None,
        }
    }

    /// Returns the [`TaggedIntRepr`] descriptor for a [`Self::TaggedInt`] encoding.
    #[must_use]
    pub const fn tagged_int(self) -> Option<TaggedIntRepr> {
        match self {
            Self::TaggedInt(repr) => Some(repr),
            Self::NullNiche { .. }
            | Self::ZeroNicheU32 { .. }
            | Self::IntTag { .. }
            | Self::SentinelNiche { .. }
            | Self::ErrBox { .. }
            | Self::TypeofUnion(_) => None,
        }
    }

    /// Whether a non-ZST enum with this specialized representation lowers to a fieldless JS
    /// primitive.
    #[must_use]
    pub const fn is_primitive(self) -> bool {
        matches!(self, Self::IntTag { fieldless: true })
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
    /// Baseline representation carried in `.o` wire descriptors.
    Wire(WireEnumRepr),
    /// Link-time specialized representation installed by `mires-link`'s `enum_repr` pass.
    Specialized(SpecializedEnumRepr),
}

impl From<WireEnumRepr> for EnumRepr {
    fn from(wire: WireEnumRepr) -> Self {
        Self::Wire(wire)
    }
}

impl From<SpecializedEnumRepr> for EnumRepr {
    fn from(spec: SpecializedEnumRepr) -> Self {
        Self::Specialized(spec)
    }
}

impl EnumRepr {
    /// Returns the baseline [`WireEnumRepr`] if this enum uses its wire representation.
    #[must_use]
    pub const fn as_wire(self) -> Option<WireEnumRepr> {
        match self {
            Self::Wire(wire) => Some(wire),
            Self::Specialized(_) => None,
        }
    }

    /// Returns the link-time [`SpecializedEnumRepr`] if this enum was specialized.
    #[must_use]
    pub const fn as_specialized(self) -> Option<SpecializedEnumRepr> {
        match self {
            Self::Specialized(spec) => Some(spec),
            Self::Wire(_) => None,
        }
    }

    /// Returns `(none_variant, some_variant, some_field)` for a 2-variant niche encoding
    /// (`NullNiche`, `ZeroNicheU32`, or `SentinelNiche`).
    #[must_use]
    pub const fn niche_variants(self) -> Option<(VariantIdx, VariantIdx, FieldIdx)> {
        match self {
            Self::Specialized(spec) => spec.niche_variants(),
            Self::Wire(_) => None,
        }
    }

    /// Whether this enum uses [`SpecializedEnumRepr::ZeroNicheU32`].
    #[must_use]
    pub const fn is_zero_niche_u32(self) -> bool {
        match self {
            Self::Specialized(spec) => spec.is_zero_niche_u32(),
            Self::Wire(_) => false,
        }
    }

    /// Returns `(ok_variant, ok_field, err_variant, err_field)` for an
    /// [`SpecializedEnumRepr::ErrBox`] encoding.
    #[must_use]
    pub const fn err_box_variants(self) -> Option<(VariantIdx, FieldIdx, VariantIdx, FieldIdx)> {
        match self {
            Self::Specialized(spec) => spec.err_box_variants(),
            Self::Wire(_) => None,
        }
    }

    /// Returns the [`TypeofUnionRepr`] descriptor for a [`SpecializedEnumRepr::TypeofUnion`]
    /// encoding.
    #[must_use]
    pub const fn typeof_union(self) -> Option<TypeofUnionRepr> {
        match self {
            Self::Specialized(spec) => spec.typeof_union(),
            Self::Wire(_) => None,
        }
    }

    /// Returns the [`TaggedIntRepr`] descriptor for a [`SpecializedEnumRepr::TaggedInt`]
    /// encoding.
    #[must_use]
    pub const fn tagged_int(self) -> Option<TaggedIntRepr> {
        match self {
            Self::Specialized(spec) => spec.tagged_int(),
            Self::Wire(_) => None,
        }
    }

    /// Whether this enum uses a 2-variant niche encoding (`NullNiche`, `ZeroNicheU32`, or
    /// `SentinelNiche`).
    #[must_use]
    pub const fn is_null_or_sentinel_niche(self) -> bool {
        self.niche_variants().is_some()
    }

    /// Whether a non-ZST enum with this representation lowers to a JS primitive (number or
    /// string) with no object identity.
    #[must_use]
    pub const fn is_primitive(self) -> bool {
        match self {
            Self::Wire(wire) => wire.is_primitive(),
            Self::Specialized(spec) => spec.is_primitive(),
        }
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
