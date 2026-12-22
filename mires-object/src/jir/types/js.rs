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
}

impl SpecializedEnumRepr {
    /// Returns `(none_variant, some_variant, some_field)` for a 2-variant niche encoding.
    #[must_use]
    pub const fn niche_variants(self) -> Option<(VariantIdx, VariantIdx, FieldIdx)> {
        match self {
            Self::NullNiche {
                none_variant,
                some_variant,
            } => Some((none_variant, some_variant, FieldIdx(0))),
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
    pub const fn err_box_variants(self) -> Option<(VariantIdx, FieldIdx, VariantIdx, FieldIdx)> {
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

    /// Whether a non-ZST enum with this specialized representation lowers to a JS primitive.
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
    /// (`NullNiche` or `SentinelNiche`).
    #[must_use]
    pub const fn niche_variants(self) -> Option<(VariantIdx, VariantIdx, FieldIdx)> {
        match self {
            Self::Specialized(spec) => spec.niche_variants(),
            Self::Wire(_) => None,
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

    /// Whether this enum uses a 2-variant niche encoding (`NullNiche` or `SentinelNiche`).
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
