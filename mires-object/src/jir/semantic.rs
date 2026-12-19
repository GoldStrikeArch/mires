//! JIR-S: the semantic, MIR-shaped, representation-neutral body.
//!
//! The executable body carries stable semantic identities and no source paths, spans, or text:
//! strings are [`StrId`]s into the crate-scope [`super::interns::Interns`], types are [`TypeId`]s
//! into the crate-scope [`super::types::TypeTable`], and everything positional (source facts,
//! local names, inline stacks) lives in the separate [`super::origin::OriginTable`]. Two crates
//! that describe one monomorphic item through different paths therefore produce **equal** bodies,
//! and `Body`'s derived `PartialEq`/`Eq` is semantic equality.
//!
//! Every enum is **append-only**: postcard serializes a variant by index, so a variant may be added
//! at the end and never reordered, renamed in place, or removed. A change to a variant's payload is
//! a schema bump ([`super::JIR_SCHEMA`]).

use std::num::NonZeroU64;

use serde::{Deserialize, Serialize};

use crate::index_vec::IndexVec;

use super::interns::{BytesId, StrId};
use super::origin::CallerLocation;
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

/// An executable function CFG, a typed `static` with its initializer, or a vtable.
///
/// Semantic content only. `Statement` indices, source facts, and names live in the origin table.
/// Separating [`FnBody`], [`StaticBody`], and [`VtableBody`] into distinct variants makes
/// function-only metadata (`signature`, `semantic`, `locals`, `blocks`) unrepresentable on
/// statics and vtables:
///
/// ```compile_fail,E0560
/// use mires_object::jir::semantic::{
///     BodySemantic, ConstTree, DefinitionId, ItemId, StaticBody, TypeId,
/// };
///
/// let _ = StaticBody {
///     item: ItemId {
///         definition: DefinitionId { crate_id: 0, local_hash: 0 },
///         instantiation: 0,
///     },
///     ty: TypeId(1),
///     init: ConstTree::Unit,
///     mutable: false,
///     semantic: BodySemantic::Ordinary,
/// };
/// ```
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Body {
    /// Append-only: postcard serializes this enum by index.
    Function(FnBody),
    Static(StaticBody),
    Vtable(VtableBody),
}

/// An executable function body: identity, semantic classification, signature, locals, and CFG.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FnBody {
    pub item: ItemId,
    pub semantic: BodySemantic,
    pub signature: Signature,
    /// Indexed by [`LocalId`].
    pub locals: LocalTable,
    /// Indexed by [`BlockId`].
    pub blocks: BlockTable,
}

/// A `static` with its evaluated initializer decoded into a constant tree.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StaticBody {
    pub item: ItemId,
    /// The static's monomorphic Rust type.
    pub ty: TypeId,
    pub init: ConstTree,
    pub mutable: bool,
}

/// The vtable of `concrete as dyn trait_ref`: a structured 3-slot header (`drop_in_place`,
/// `size`, `align`) followed by trailing method / vacant / supertrait-vptr slots in rustc's
/// `tcx.vtable_entries` order (slots `3..`).
///
/// `trait_ref` is `None` for a `dyn Send`-shaped object, whose vtable has only the three header
/// slots (`methods` is empty). Keeping the 3-slot header in typed fields makes omitting/reordering
/// the header or encoding a zero alignment unrepresentable at compile time.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct VtableBody {
    pub item: ItemId,
    pub concrete: TypeId,
    pub trait_ref: Option<DefinitionId>,
    /// Slot 0: the drop glue of the concrete type, or `None` (`null`) when it needs none or its
    /// glue is empty (empty glue is not emitted as an item, so naming it would dangle).
    pub drop_in_place: Option<DirectItemRef>,
    /// Slot 1: the concrete type's size in bytes.
    pub size: u64,
    /// Slot 2: the concrete type's ABI alignment in bytes (always non-zero).
    pub align: NonZeroU64,
    /// Slots `3..`: method pointers, vacant slots, and supertrait vtable pointers in rustc's own
    /// order after the 3-slot header.
    pub methods: Vec<VtableMethod>,
}

impl VtableBody {
    /// Number of fixed header slots preceding [`Self::methods`] (`drop_in_place`, `size`, `align`).
    pub const HEADER_SLOTS: u32 = 3;

    /// Returns the trailing slot entry at absolute vtable slot `slot` (`slot >= 3`).
    #[must_use]
    pub fn method_at_slot(&self, slot: u32) -> Option<&VtableMethod> {
        let index = slot.checked_sub(Self::HEADER_SLOTS)?;
        self.methods.get(index as usize)
    }

    /// Iterates over `(absolute_slot, &VtableMethod)` for slots `3..`.
    pub fn enumerated_methods(&self) -> impl Iterator<Item = (u32, &VtableMethod)> + '_ {
        self.methods
            .iter()
            .enumerate()
            .map(|(index, entry)| (Self::HEADER_SLOTS + index as u32, entry))
    }
}

/// One trailing slot of a vtable array after the 3-slot header (slots `3..`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum VtableMethod {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// An already resolved method instance (a default method reached through `dyn` is the
    /// trait's own body with `Self = dyn Trait`; never re-resolve it).
    Method(DirectItemRef),
    /// A method the trait object cannot dispatch; the slot only keeps the numbering right.
    Vacant,
    /// A supertrait vtable for upcasting: the link name of that vtable item.
    TraitVPtr(StrId),
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Signature {
    pub arguments: Vec<TypeId>,
    pub result: TypeId,
    pub abi: AbiSignature,
}

/// Rust `#[inline(...)]` attribute carried on a function's [`AbiSignature`].
#[derive(
    Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize,
)]
pub enum InlineHint {
    /// Append-only: postcard serializes this enum by index.
    #[default]
    None,
    /// `#[inline(never)]`.
    Never,
    /// `#[inline]`.
    Hint,
    /// `#[inline(always)]` or `#[rustc_force_inline]`.
    Always,
}

impl InlineHint {
    pub const fn is_never(self) -> bool {
        matches!(self, Self::Never)
    }

    pub const fn is_hint(self) -> bool {
        matches!(self, Self::Hint)
    }

    pub const fn is_always(self) -> bool {
        matches!(self, Self::Always)
    }

    pub const fn wants_inline(self) -> bool {
        matches!(self, Self::Hint | Self::Always)
    }
}

/// The JavaScript parameter shape MIR lowering gives this Rust body.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct AbiSignature {
    /// The JavaScript parameter count: MIR arguments, with a spread tuple counted as its arity
    /// and the caller `Location` counted when `caller_location` is set.
    pub parameters: u16,
    pub spread: Option<SpreadArgument>,
    /// Whether the body takes a trailing caller `Location` (`#[track_caller]`).
    pub caller_location: bool,
    /// Rust `#[inline(...)]` hint on this item.
    pub inline: InlineHint,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpreadArgument {
    pub local: LocalId,
    pub arity: u16,
}

/// Whether a compiler-generated `DropGlue` targets a standard bounded container iterator/guard
/// whose drop loop is statically known to terminate (`alloc::vec::into_iter::{IntoIter, DropGuard}`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum DropGlueLoop {
    /// Append-only: postcard serializes this enum by index.
    #[default]
    General,
    /// Bounded standard-library iterator/guard drop glue (`alloc::vec::into_iter::{IntoIter, DropGuard}`).
    BoundedStd,
}

/// A body identity established from rustc definitions rather than paths or JavaScript names.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum BodySemantic {
    /// Append-only: postcard serializes this enum by index.
    Ordinary,
    Standard(StandardOperation),
    DropGlue {
        ty: TypeId,
        loop_bound: DropGlueLoop,
    },
    /// The crate graph's `#[panic_handler]` (`LangItem::PanicImpl`).
    PanicImpl,
    /// A function exported with `#[js_export]` (`link_section = "mires.export.v1"`), eligible for
    /// automatic JS↔Rust boundary marshaling.
    JsExport,
    /// An internal return-marshaling helper emitted for `#[js_export] async fn`
    /// (`link_section = "mires.export.out.v1"`), lowered directly to Rust→JS value conversion.
    JsExportOut,
    /// Compiler-driven `Rust -> JsValue` marshaling intrinsic
    /// (`link_section = "mires.export.tojs.v1"`), lowered through `MarshalPool` without
    /// unwrapping `Result<T, E>` to a JS throw.
    JsMarshalToJs,
    /// Compiler-driven `JsValue -> Rust` marshaling intrinsic
    /// (`link_section = "mires.export.fromjs.v1"`), lowered through `MarshalPool`.
    JsMarshalFromJs,
    /// Compiler-driven `#[derive(ToJs)]` codec intrinsic (`link_section = "mires.codec.tojs.v1"`),
    /// lowered through `MarshalPool` using JSON/serde-compatible wire conventions.
    JsCodecToJs,
    /// Compiler-driven `#[derive(FromJs)]` codec intrinsic (`link_section = "mires.codec.fromjs.v1"`),
    /// lowered through `MarshalPool` using JSON/serde-compatible wire conventions.
    JsCodecFromJs,
    /// A standard-library `Drop::drop` implementation inside `alloc::vec` or `alloc::raw_vec`
    /// (`RawVec::drop`, `vec::into_iter::{IntoIter, DropGuard}::drop`, etc.), established from
    /// rustc's `LangItem::Drop` + `alloc` crate/module identity rather than symbol substrings.
    StdContainerDrop,
    /// A function exported with `#[js_export(unchecked)]`
    /// (`link_section = "mires.export.unchecked.v1"`), marshaled across the JS↔Rust boundary
    /// without emitting runtime JS input type-validation guards.
    JsExportUnchecked,
}

impl BodySemantic {
    /// Whether this body is a marshaled `#[js_export]` function (checked or unchecked).
    #[inline]
    #[must_use]
    pub const fn is_js_export(self) -> bool {
        matches!(self, Self::JsExport | Self::JsExportUnchecked)
    }

    /// Whether this body is an explicitly unchecked `#[js_export(unchecked)]` function.
    #[inline]
    #[must_use]
    pub const fn is_js_export_unchecked(self) -> bool {
        matches!(self, Self::JsExportUnchecked)
    }
    /// Constructs an ordinary [`Self::DropGlue`] for `ty`.
    #[inline]
    #[must_use]
    pub const fn drop_glue(ty: TypeId) -> Self {
        Self::DropGlue {
            ty,
            loop_bound: DropGlueLoop::General,
        }
    }

    /// Returns the dropped [`TypeId`] if this body is a compiler-generated `DropGlue`.
    #[inline]
    #[must_use]
    pub const fn drop_glue_ty(self) -> Option<TypeId> {
        match self {
            Self::DropGlue { ty, .. } => Some(ty),
            _ => None,
        }
    }

    /// Whether this body is a bounded standard-library iterator/guard `DropGlue`.
    #[inline]
    #[must_use]
    pub const fn is_bounded_drop_glue(self) -> bool {
        matches!(
            self,
            Self::DropGlue {
                loop_bound: DropGlueLoop::BoundedStd,
                ..
            }
        )
    }
}

/// Standard-library operation families eligible for native representation analysis.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum StandardOperation {
    /// Append-only: postcard serializes this enum by index.
    VecNew,
    VecWithCapacity,
    VecLen,
    VecCapacity,
    VecPush,
    VecClear,
    VecReserve,
    VecAsSlice,
    VecAsMutSlice,
    VecPop,
    VecIsEmpty,
    VecRemove,
    VecIndex,
    VecIndexMut,
    VecDrop,
    StringNew,
    StringWithCapacity,
    StringLen,
    StringCapacity,
    StringPush,
    StringPushStr,
    StringClear,
    StringAsStr,
    StringDrop,
    SliceSwap,
    StringFmtWriteStr,
    StringFmtWriteChar,
    StringFmtWriteFmt,
    F64SpecToString,
    IntToString,
    BoolToString,
    CharToString,
    /// `Argument::new_display` for a proven default-Display primitive, `&str`, `String`, or `f64`.
    FormatArgumentNewDisplay,
    /// `Arguments::new` for a compiler-generated `format_args!` template.
    FormatArgsNew,
    /// The exact `fn(Arguments) -> String` that owns a formatted result.
    FormatArgsToString,
    /// Compiler-generated drop glue for a default-allocator `Box<T>`.
    BoxDrop,
    // `str` call-site identities tagged by the producer for direct ByteStr lowering.
    /// `str::len`.
    StrLen,
    /// `str::is_char_boundary`.
    StrIsCharBoundary,
    /// `str::starts_with` with a `&str` or `char` pattern.
    StrStartsWith,
    /// `str::ends_with` with a `&str` or `char` pattern.
    StrEndsWith,
    /// `str::find` with a `&str` or `char` pattern.
    StrFind,
    /// `str::rfind` with a `&str` or `char` pattern.
    StrRFind,
    /// `str::contains` with a `&str` or `char` pattern.
    StrContains,
    /// `<str as Index<I>>::index` for `I` one of `Range`, `RangeFrom`, `RangeTo`, `RangeFull`
    /// of `usize`.
    StrIndex,
    /// `<str as PartialEq>::eq`.
    StrEq,
    /// `<str as Ord>::cmp`.
    StrCmp,
    /// `str::strip_prefix` with a `&str` or `char` pattern.
    StrStripPrefix,
    /// `str::strip_suffix` with a `&str` or `char` pattern.
    StrStripSuffix,
    /// `str::trim`.
    StrTrim,
    /// `str::trim_start`.
    StrTrimStart,
    /// `str::trim_end`.
    StrTrimEnd,
    /// `str::get` with `Range`, `RangeFrom`, `RangeTo`, or `RangeFull` of `usize`.
    StrGet,
    /// `<str as PartialOrd>::partial_cmp`.
    StrPartialCmp,
    /// `str::is_ascii`.
    StrIsAscii,
    /// `<[u8]>::is_ascii`, the byte-slice method `str::is_ascii` is written with. It is a `str`
    /// call-site identity for the one reason the others are: only `js-str=bytes` lowers it.
    SliceIsAscii,
    /// `Argument::new_lower_hex` for a proven integer type.
    FormatArgumentNewLowerHex,
    /// `Argument::new_upper_hex` for a proven integer type.
    FormatArgumentNewUpperHex,
    /// `<f64 as core::str::FromStr>::from_str`.
    F64FromStr,
    /// `<f32 as core::str::FromStr>::from_str`.
    F32FromStr,
    /// `core::slice::sort::{stable,unstable}::sort` (`mires_slice_{stable,unstable}_sort`).
    SliceSort,
    /// `core::slice::sort::shared::mires_sort_cmp` (`mires_slice_sort_cmp`).
    SliceSortCmp,
    /// `alloc::str::to_lowercase` (`mires_str_to_lowercase`).
    StrToLowercase,
    /// `alloc::str::to_uppercase` (`mires_str_to_uppercase`).
    StrToUppercase,
    /// `core::str::iter::mires_str_byte_at` (`js-str=bytes` direct `charCodeAt` read).
    StrByteAt,
    /// `core::str::iter::mires_str_slice_unchecked` (`js-str=bytes` direct `slice` subslice).
    StrSliceUnchecked,
    /// `Vec::push_mut(&mut self, value: T) -> &mut T`.
    VecPushMut,
    /// `Vec::reserve_exact(&mut self, additional: usize)`.
    VecReserveExact,
    /// `Vec::shrink_to_fit(&mut self)`.
    VecShrinkToFit,
    /// `Vec::truncate(&mut self, len: usize)`.
    VecTruncate,
    /// `Vec::resize(&mut self, new_len: usize, value: T)`.
    VecResize,
    /// `Vec::swap_remove(&mut self, index: usize) -> T`.
    VecSwapRemove,
    /// `alloc::vec::from_elem(elem: T, n: usize) -> Vec<T>`.
    VecFromElem,
    /// `Vec::extend_from_slice(&mut self, other: &[T])`.
    VecExtendFromSlice,
    /// `<Vec<T> as Clone>::clone(&self) -> Vec<T>`.
    VecClone,
    /// `<[T]>::to_vec(&self) -> Vec<T>`.
    SliceToVec,
    /// `<Vec<T> as Index<R>>::index(&self, range: R) -> &[T]` for `Range`/`RangeFrom`/`RangeTo`/`RangeFull` of `usize`.
    VecRangeIndex,
    /// `<Vec<T> as IndexMut<R>>::index_mut(&mut self, range: R) -> &mut [T]` for `Range`/`RangeFrom`/`RangeTo`/`RangeFull` of `usize`.
    VecRangeIndexMut,
    /// `alloc::boxed::box_assume_init_into_vec_unsafe(b: Box<MaybeUninit<[T; N]>>) -> Vec<T>`.
    VecFromBoxArray,
    /// `<&Vec<T> as IntoIterator>::into_iter(&self) -> core::slice::Iter<T>`.
    VecIter,
    /// `<&mut Vec<T> as IntoIterator>::into_iter(&mut self) -> core::slice::IterMut<T>`.
    VecIterMut,
    /// `core::mem::replace(&mut Vec<T>, Vec<T>) -> Vec<T>`.
    VecReplace,
    /// `core::mem::swap(&mut Vec<T>, &mut Vec<T>)`.
    VecMemSwap,
    /// `BTreeMap::new() -> BTreeMap<K, V>` / `<BTreeMap<K, V> as Default>::default()`.
    BTreeMapNew,
    /// `BTreeMap::len(&self) -> usize`.
    BTreeMapLen,
    /// `BTreeMap::is_empty(&self) -> bool`.
    BTreeMapIsEmpty,
    /// `BTreeMap::clear(&mut self)`.
    BTreeMapClear,
    /// `BTreeMap::contains_key<Q>(&self, key: &Q) -> bool`.
    BTreeMapContainsKey,
    /// `BTreeMap::get<Q>(&self, key: &Q) -> Option<&V>`.
    BTreeMapGet,
    /// `BTreeMap::get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>`.
    BTreeMapGetMut,
    /// `BTreeMap::insert(&mut self, key: K, value: V) -> Option<V>`.
    BTreeMapInsert,
    /// `BTreeMap::remove<Q>(&mut self, key: &Q) -> Option<V>`.
    BTreeMapRemove,
    /// `<BTreeMap<K, V> as Drop>::drop(&mut self)`.
    BTreeMapDrop,
    /// `alloc::alloc::mires_typed_alloc<T>(cap: usize, zeroed: bool) -> *mut T`.
    TypedAlloc,
    /// `alloc::alloc::mires_typed_realloc<T>(ptr: *mut T, old_cap: usize, new_cap: usize) -> *mut T`.
    TypedRealloc,
    /// `alloc::alloc::mires_typed_dealloc<T>(ptr: *mut T, cap: usize)`.
    TypedDealloc,
    /// `alloc::alloc::mires_box_new<T>(x: T) -> *mut T`.
    BoxNew,
    /// `alloc::alloc::mires_typed_dealloc_raw(ptr: *mut u8, layout: Layout)`.
    TypedDeallocRaw,
    /// `alloc::string::mires_str_new() -> String`.
    NativeStrNew,
    /// `alloc::string::mires_str_with_capacity(cap: usize) -> String`.
    NativeStrWithCapacity,
    /// `alloc::string::mires_str_from_str(s: &str) -> String`.
    NativeStrFromStr,
    /// `alloc::string::mires_str_as_str(s: &String) -> &str`.
    NativeStrAsStr,
    /// `alloc::string::mires_str_len(s: &String) -> usize`.
    NativeStrLen,
    /// `alloc::string::mires_str_capacity(s: &String) -> usize`.
    NativeStrCapacity,
    /// `alloc::string::mires_str_push_str(s: &mut String, rhs: &str)`.
    NativeStrPushStr,
    /// `alloc::string::mires_str_push(s: &mut String, ch: char)`.
    NativeStrPush,
    /// `alloc::string::mires_str_clear(s: &mut String)`.
    NativeStrClear,
    /// `alloc::string::mires_str_truncate_unchecked(s: &mut String, new_len: usize)`.
    NativeStrTruncate,
    /// `alloc::string::mires_str_reserve(s: &mut String, additional: usize)`.
    NativeStrReserve,
    /// `alloc::string::mires_str_shrink_to(s: &mut String, min_capacity: usize)`.
    NativeStrShrinkTo,
    /// `alloc::string::mires_str_from_vec_unchecked(bytes: Vec<u8>) -> String`.
    NativeStrFromVec,
    /// `alloc::string::mires_str_into_bytes(s: String) -> Vec<u8>`.
    NativeStrIntoBytes,
    /// `alloc::string::mires_str_replace_slice(s: &mut String, start: usize, end: usize, rep: &str)`.
    NativeStrReplaceSlice,
    /// `alloc::string::mires_str_extend_within(s: &mut String, start: usize, end: usize)`.
    NativeStrExtendWithin,
    /// `alloc::string::mires_str_clone_from(dst: &mut String, src: &String)`.
    NativeStrCloneFrom,
    /// `alloc::string::mires_str_to_ascii_lowercase(s: &str) -> String`.
    NativeStrToAsciiLowercase,
    /// `alloc::string::mires_str_to_ascii_uppercase(s: &str) -> String`.
    NativeStrToAsciiUppercase,
    /// `alloc::string::mires_str_repeat(s: &str, n: usize) -> String`.
    NativeStrRepeat,
    /// `core::str::traits::mires_str_eq(a: &str, b: &str) -> bool`.
    BstrEq,
    /// `core::str::traits::mires_str_cmp(a: &str, b: &str) -> Ordering`.
    BstrCmp,
    /// `core::str::pattern::mires_str_starts_with(haystack: &str, needle: &str) -> bool`.
    BstrStartsWith,
    /// `core::str::pattern::mires_str_ends_with(haystack: &str, needle: &str) -> bool`.
    BstrEndsWith,
    /// `core::str::pattern::mires_str_contains(haystack: &str, needle: &str) -> bool`.
    BstrContains,
    /// `core::str::pattern::mires_str_find_char(haystack: &str, start: usize, end: usize, needle: char) -> usize`.
    BstrFindChar,
    /// `core::str::pattern::mires_str_rfind_char(haystack: &str, start: usize, end: usize, needle: char) -> usize`.
    BstrRfindChar,
    /// `core::str::pattern::mires_str_find_str(haystack: &str, start: usize, end: usize, needle: &str) -> usize`.
    BstrFindStr,
    /// `core::str::pattern::mires_str_rfind_str(haystack: &str, start: usize, end: usize, needle: &str) -> usize`.
    BstrRfindStr,
    /// `alloc::rc::mires_rc_alloc_slice<T>(len: usize) -> *mut RcInner<[T]>`.
    RcAllocSlice,
    /// `alloc::sync::mires_arc_alloc_slice<T>(len: usize) -> *mut ArcInner<[T]>`.
    ArcAllocSlice,
    /// `alloc::vec::mires_vec_new<T>() -> Vec<T>`.
    NativeVecNew,
    /// `alloc::vec::mires_vec_with_capacity<T>(cap: usize) -> Vec<T>`.
    NativeVecWithCapacity,
    /// `alloc::vec::mires_vec_from_elem_zeroed<T>(n: usize) -> Vec<T>`.
    NativeVecFromElemZeroed,
    /// `alloc::vec::mires_vec_from_array<T, const N: usize>(arr: [T; N]) -> Vec<T>`.
    NativeVecFromArray,
    /// `alloc::vec::mires_vec_from_raw_parts<T>(ptr: *mut T, len: usize, cap: usize) -> Vec<T>`.
    NativeVecFromRawParts,
    /// `alloc::vec::mires_vec_capacity<T>(v: &Vec<T>) -> usize`.
    NativeVecCapacity,
    /// `alloc::vec::mires_vec_as_ptr<T>(v: &Vec<T>) -> *const T`.
    NativeVecAsPtr,
    /// `alloc::vec::mires_vec_as_mut_ptr<T>(v: &mut Vec<T>) -> *mut T`.
    NativeVecAsMutPtr,
    /// `alloc::vec::mires_vec_as_slice<T>(v: &Vec<T>) -> &[T]`.
    NativeVecAsSlice,
    /// `alloc::vec::mires_vec_as_mut_slice<T>(v: &mut Vec<T>) -> &mut [T]`.
    NativeVecAsMutSlice,
    /// `alloc::vec::mires_vec_reserve<T>(v: &mut Vec<T>, used_len: usize, add: usize)`.
    NativeVecReserve,
    /// `alloc::vec::mires_vec_reserve_exact<T>(v: &mut Vec<T>, used_len: usize, add: usize)`.
    NativeVecReserveExact,
    /// `alloc::vec::mires_vec_try_reserve<T>(v: &mut Vec<T>, used_len: usize, add: usize) -> bool`.
    NativeVecTryReserve,
    /// `alloc::vec::mires_vec_try_reserve_exact<T>(v: &mut Vec<T>, used_len: usize, add: usize) -> bool`.
    NativeVecTryReserveExact,
    /// `alloc::vec::mires_vec_shrink_to<T>(v: &mut Vec<T>, target_cap: usize)`.
    NativeVecShrinkTo,
    /// `alloc::vec::mires_vec_try_shrink_to<T>(v: &mut Vec<T>, target_cap: usize) -> bool`.
    NativeVecTryShrinkTo,
    /// `alloc::vec::mires_vec_grow_one<T>(v: &mut Vec<T>)`.
    NativeVecGrowOne,
    /// `alloc::vec::mires_vec_push<T>(v: &mut Vec<T>, val: T)`.
    NativeVecPush,
    /// `alloc::vec::mires_vec_push_mut<T>(v: &mut Vec<T>, val: T) -> &mut T`.
    NativeVecPushMut,
    /// `alloc::vec::mires_vec_pop<T>(v: &mut Vec<T>) -> Option<T>`.
    NativeVecPop,
    /// `alloc::vec::mires_vec_into_boxed_slice<T>(v: Vec<T>) -> Box<[T]>`.
    NativeVecIntoBoxedSlice,
    /// `BTreeMap::iter(&self) -> btree_map::Iter<'_, K, V>` or
    /// `<&BTreeMap<K, V, A> as IntoIterator>::into_iter(&self) -> btree_map::Iter<'_, K, V>`.
    BTreeMapIter,
    /// `<btree_map::Iter<'_, K, V> as Iterator>::next(&mut self) -> Option<(&K, &V)>`.
    BTreeMapIterNext,
    /// `<btree_map::Iter<'_, K, V> as DoubleEndedIterator>::next_back(&mut self) -> Option<(&K, &V)>`.
    BTreeMapIterNextBack,
    /// `<btree_map::Iter<'_, K, V> as Iterator>::size_hint(&self) -> (usize, Option<usize>)`.
    BTreeMapIterSizeHint,
    /// `<btree_map::Iter<'_, K, V> as ExactSizeIterator>::len(&self) -> usize`.
    BTreeMapIterLen,
    /// `<btree_map::Iter<'_, K, V> as Clone>::clone(&self) -> btree_map::Iter<'_, K, V>`.
    BTreeMapIterClone,
    /// `<btree_map::Iter<'_, K, V> as Default>::default() -> btree_map::Iter<'_, K, V>`.
    BTreeMapIterDefault,
    /// `BTreeMap::keys(&self) -> btree_map::Keys<'_, K, V>`.
    BTreeMapKeys,
    /// `<btree_map::Keys<'_, K, V> as Iterator>::next(&mut self) -> Option<&K>`.
    BTreeMapKeysNext,
    /// `<btree_map::Keys<'_, K, V> as DoubleEndedIterator>::next_back(&mut self) -> Option<&K>`.
    BTreeMapKeysNextBack,
    /// `<btree_map::Keys<'_, K, V> as Iterator>::size_hint(&self) -> (usize, Option<usize>)`.
    BTreeMapKeysSizeHint,
    /// `<btree_map::Keys<'_, K, V> as ExactSizeIterator>::len(&self) -> usize`.
    BTreeMapKeysLen,
    /// `<btree_map::Keys<'_, K, V> as Clone>::clone(&self) -> btree_map::Keys<'_, K, V>`.
    BTreeMapKeysClone,
    /// `<btree_map::Keys<'_, K, V> as Default>::default() -> btree_map::Keys<'_, K, V>`.
    BTreeMapKeysDefault,
    /// `BTreeMap::values(&self) -> btree_map::Values<'_, K, V>`.
    BTreeMapValues,
    /// `<btree_map::Values<'_, K, V> as Iterator>::next(&mut self) -> Option<&V>`.
    BTreeMapValuesNext,
    /// `<btree_map::Values<'_, K, V> as DoubleEndedIterator>::next_back(&mut self) -> Option<&V>`.
    BTreeMapValuesNextBack,
    /// `<btree_map::Values<'_, K, V> as Iterator>::size_hint(&self) -> (usize, Option<usize>)`.
    BTreeMapValuesSizeHint,
    /// `<btree_map::Values<'_, K, V> as ExactSizeIterator>::len(&self) -> usize`.
    BTreeMapValuesLen,
    /// `<btree_map::Values<'_, K, V> as Clone>::clone(&self) -> btree_map::Values<'_, K, V>`.
    BTreeMapValuesClone,
    /// `<btree_map::Values<'_, K, V> as Default>::default() -> btree_map::Values<'_, K, V>`.
    BTreeMapValuesDefault,
    /// `<BTreeMap<K, V, A> as IntoIterator>::into_iter(self) -> btree_map::IntoIter<K, V, A>`.
    BTreeMapIntoIter,
    /// `<btree_map::IntoIter<K, V, A> as Iterator>::next(&mut self) -> Option<(K, V)>`.
    BTreeMapIntoIterNext,
    /// `<btree_map::IntoIter<K, V, A> as DoubleEndedIterator>::next_back(&mut self) -> Option<(K, V)>`.
    BTreeMapIntoIterNextBack,
    /// `<btree_map::IntoIter<K, V, A> as Iterator>::size_hint(&self) -> (usize, Option<usize>)`.
    BTreeMapIntoIterSizeHint,
    /// `<btree_map::IntoIter<K, V, A> as ExactSizeIterator>::len(&self) -> usize`.
    BTreeMapIntoIterLen,
    /// `<btree_map::IntoIter<K, V, A> as Drop>::drop(&mut self)`.
    BTreeMapIntoIterDrop,
    /// `<btree_map::IntoIter<K, V, A> as Default>::default() -> btree_map::IntoIter<K, V, A>`.
    BTreeMapIntoIterDefault,
    /// `<BTreeMap<K, V, A> as Clone>::clone(&self) -> BTreeMap<K, V, A>`.
    BTreeMapClone,
    /// `core::intrinsics::type_id_eq(a: TypeId, b: TypeId) -> bool`.
    TypeIdEq,
    /// `<core::any::TypeId as core::cmp::PartialEq>::eq(&self, &other) -> bool`.
    TypeIdPartialEq,
    /// `<core::any::TypeId as core::cmp::PartialEq>::ne(&self, &other) -> bool`.
    TypeIdPartialNe,
    /// `Rc::new(val) -> Rc<T, Global>` or `Arc::new(val) -> Arc<T, Global>`.
    RcNew,
    /// `<Rc<T, Global> as Clone>::clone` or `<Arc<T, Global> as Clone>::clone`.
    RcClone,
    /// `<Rc<T, Global> as Deref>::deref` / `AsRef::as_ref` / `Borrow::borrow` (and `Arc` equivalents).
    RcDeref,
    /// `<Rc<T, Global> as Drop>::drop` or `<Arc<T, Global> as Drop>::drop`.
    RcDrop,
    /// `RefCell::new(val) -> RefCell<T>`.
    RefCellNew,
    /// `RefCell::borrow(&self) -> Ref<'_, T>`.
    RefCellBorrow,
    /// `RefCell::borrow_mut(&self) -> RefMut<'_, T>`.
    RefCellBorrowMut,
    /// `RefCell::into_inner(self) -> T`.
    RefCellIntoInner,
    /// `RefCell::get_mut(&mut self) -> &mut T`.
    RefCellGetMut,
    /// `RefCell::replace(&self, t: T) -> T`.
    RefCellReplace,
    /// `<Ref<'_, T> as Deref>::deref(&self) -> &T`.
    RefCellRefDeref,
    /// `<RefMut<'_, T> as Deref>::deref(&self) -> &T`.
    RefCellRefMutDeref,
    /// `<RefMut<'_, T> as DerefMut>::deref_mut(&mut self) -> &mut T`.
    RefCellRefMutDerefMut,
    /// `alloc::string::String::from_utf16(v: &[u16]) -> Result<String, FromUtf16Error>`.
    StrFromUtf16,
    /// `core::str::<impl str>::encode_utf16(&self) -> core::str::EncodeUtf16<'_>`.
    StrEncodeUtf16,
    /// `<core::str::EncodeUtf16<'_> as Iterator>::next(&mut self) -> Option<u16>`.
    EncodeUtf16Next,
    /// `<core::str::EncodeUtf16<'_> as Iterator>::size_hint(&self) -> (usize, Option<usize>)`.
    EncodeUtf16SizeHint,
    /// `<core::str::EncodeUtf16<'_> as Iterator>::count(self) -> usize`.
    EncodeUtf16Count,
    /// `<alloc::vec::Vec<u16> as FromIterator<u16>>::from_iter(iter: EncodeUtf16<'_>) -> Vec<u16>`.
    VecFromEncodeUtf16,
    /// `<alloc::vec::Vec<u16> as Extend<u16>>::extend(&mut self, iter: EncodeUtf16<'_>)`.
    VecExtendEncodeUtf16,
    /// `Mutex::new(val) -> Mutex<T>`.
    MutexNew,
    /// `Mutex::lock(&self) -> LockResult<MutexGuard<'_, T>>`.
    MutexLock,
    /// `Mutex::try_lock(&self) -> TryLockResult<MutexGuard<'_, T>>`.
    MutexTryLock,
    /// `Mutex::into_inner(self) -> LockResult<T>`.
    MutexIntoInner,
    /// `Mutex::get_mut(&mut self) -> LockResult<&mut T>`.
    MutexGetMut,
    /// `Mutex::is_poisoned(&self) -> bool`.
    MutexIsPoisoned,
    /// `Mutex::clear_poison(&self)`.
    MutexClearPoison,
    /// `<MutexGuard<'_, T> as Deref>::deref(&self) -> &T`.
    MutexGuardDeref,
    /// `<MutexGuard<'_, T> as DerefMut>::deref_mut(&mut self) -> &mut T`.
    MutexGuardDerefMut,
    /// `RwLock::new(val) -> RwLock<T>`.
    RwLockNew,
    /// `RwLock::read(&self) -> LockResult<RwLockReadGuard<'_, T>>`.
    RwLockRead,
    /// `RwLock::try_read(&self) -> TryLockResult<RwLockReadGuard<'_, T>>`.
    RwLockTryRead,
    /// `RwLock::write(&self) -> LockResult<RwLockWriteGuard<'_, T>>`.
    RwLockWrite,
    /// `RwLock::try_write(&self) -> TryLockResult<RwLockWriteGuard<'_, T>>`.
    RwLockTryWrite,
    /// `RwLock::into_inner(self) -> LockResult<T>`.
    RwLockIntoInner,
    /// `RwLock::get_mut(&mut self) -> LockResult<&mut T>`.
    RwLockGetMut,
    /// `RwLock::is_poisoned(&self) -> bool`.
    RwLockIsPoisoned,
    /// `RwLock::clear_poison(&self)`.
    RwLockClearPoison,
    /// `<RwLockReadGuard<'_, T> as Deref>::deref(&self) -> &T`.
    RwLockReadGuardDeref,
    /// `<RwLockWriteGuard<'_, T> as Deref>::deref(&self) -> &T`.
    RwLockWriteGuardDeref,
    /// `<RwLockWriteGuard<'_, T> as DerefMut>::deref_mut(&mut self) -> &mut T`.
    RwLockWriteGuardDerefMut,
    /// `alloc::string::String::from_utf16_lossy(v: &[u16]) -> String`.
    StrFromUtf16Lossy,
    /// `core::str::<impl str>::eq_ignore_ascii_case(&self, other: &str) -> bool`.
    StrEqIgnoreAsciiCase,
    /// `core::str::<impl str>::trim_ascii(&self) -> &str`.
    StrTrimAscii,
    /// `core::str::<impl str>::trim_ascii_start(&self) -> &str`.
    StrTrimAsciiStart,
    /// `core::str::<impl str>::trim_ascii_end(&self) -> &str`.
    StrTrimAsciiEnd,
    /// `alloc::str::<impl str>::replace(&self, from: &str | char, to: &str) -> String`.
    StrReplace,
    /// `alloc::str::<impl str>::replacen(&self, from: &str | char, to: &str, count: usize) -> String`.
    StrReplacen,
    /// `core::str::<impl str>::split_once(&self, pat: &str | char) -> Option<(&str, &str)>`.
    StrSplitOnce,
    /// `core::str::<impl str>::rsplit_once(&self, pat: &str | char) -> Option<(&str, &str)>`.
    StrRsplitOnce,
    /// `core::str::<impl str>::chars(&self) -> core::str::Chars<'_>`.
    StrChars,
    /// `<core::str::Chars<'_> as Iterator>::next(&mut self) -> Option<char>`.
    CharsNext,
    /// `<core::str::Chars<'_> as DoubleEndedIterator>::next_back(&mut self) -> Option<char>`.
    CharsNextBack,
    /// `<core::str::Chars<'_> as Iterator>::count(self) -> usize`.
    CharsCount,
    /// `core::str::Chars<'_>::as_str(&self) -> &str`.
    CharsAsStr,
    /// `<core::str::Chars<'_> as Iterator>::size_hint(&self) -> (usize, Option<usize>)`.
    CharsSizeHint,
    /// `core::slice::<impl [u8]>::contains(&self, x: &u8) -> bool`.
    SliceContainsU8,
    /// `core::slice::<impl [u8]>::starts_with(&self, needle: &[u8]) -> bool`.
    SliceStartsWithU8,
    /// `core::slice::<impl [u8]>::ends_with(&self, needle: &[u8]) -> bool`.
    SliceEndsWithU8,
    /// `<Rc<[T], Global> as From<Vec<T, Global>>>::from` (and `Arc` equivalent).
    RcFromVec,
    /// `Rc::copy_from_slice(&[T]) -> Rc<[T]>` (and `Arc` equivalent, `T: TrivialClone`).
    RcFromSliceCopy,
    /// `<Rc<T, Global> as From<Box<T, Global>>>::from` (and `Arc` equivalent; sized, `[U]`, or `str`).
    RcFromBox,
    /// `<Rc<str> as From<&str>>::from` (and `Arc` equivalent).
    RcFromStr,
    /// `<Rc<str> as From<String>>::from` (and `Arc` equivalent).
    RcFromString,
    /// Internal `mires_rc_same_alloc` / `mires_arc_same_alloc` reflexive equality fast-path seam.
    RcSameAlloc,
    /// `alloc::string::String::pop(&mut self) -> Option<char>`.
    NativeStrPop,
    /// `core::slice::<impl [T]>::reverse(&mut self)`.
    SliceReverse,
    /// `core::slice::<impl [u16]>::starts_with(&self, needle: &[u16]) -> bool`.
    SliceStartsWithU16,
    /// `core::slice::<impl [u16]>::ends_with(&self, needle: &[u16]) -> bool`.
    SliceEndsWithU16,
    /// `<[u16] as core::cmp::PartialEq<[u16]>>::eq(&self, other: &[u16]) -> bool`.
    SliceEqU16,
    /// `<[u16] as core::cmp::Ord>::cmp(&self, other: &[u16]) -> core::cmp::Ordering`.
    SliceCmpU16,
    /// `<alloc::vec::Vec<u16, Global> as core::iter::Extend<u16>>::extend(&mut self, other: Vec<u16, Global>)`.
    VecExtendFromVec,
}

/// Intrinsics lowered natively by `mires-link` in every profile without ever calling their
/// libcore MIR fallback body. Shared between `backend/` (to omit dead fallback references from
/// object dependency edges) and `mires-link/` reachability analyses.
pub fn intrinsic_never_uses_fallback(name: &str) -> bool {
    matches!(
        name,
        "typed_swap_nonoverlapping"
            | "read_via_copy"
            | "volatile_load"
            | "unaligned_volatile_load"
            | "write_via_move"
            | "volatile_store"
            | "unaligned_volatile_store"
            | "nontemporal_store"
            | "copy"
            | "copy_nonoverlapping"
            | "volatile_copy_memory"
            | "volatile_copy_nonoverlapping_memory"
            | "write_bytes"
            | "volatile_set_memory"
            | "compare_bytes"
            | "raw_eq"
            | "offset"
            | "arith_offset"
            | "ptr_offset_from"
            | "ptr_offset_from_unsigned"
            | "ptr_metadata"
            | "aggregate_raw_ptr"
            | "slice_get_unchecked"
            | "transmute"
            | "transmute_unchecked"
    )
}

impl StandardOperation {
    /// Returns every registered [`StandardOperation`] variant in canonical wire-tag order.
    pub fn iter_all() -> impl Iterator<Item = Self> {
        (0u32..).map_while(|tag| {
            let mut buf = [0u8; 5];
            let encoded = postcard::to_slice(&tag, &mut buf).ok()?;
            postcard::from_bytes::<Self>(encoded).ok()
        })
    }

    /// Whether this is one of the typed-heap `Global` allocation/deallocation hooks.
    pub fn is_typed_heap(self) -> bool {
        matches!(
            self,
            Self::TypedAlloc
                | Self::TypedRealloc
                | Self::TypedDealloc
                | Self::BoxNew
                | Self::TypedDeallocRaw
                | Self::RcAllocSlice
                | Self::ArcAllocSlice
        )
    }

    /// Whether this is one of the native `{ s, cap }` `String` hooks.
    pub fn is_native_string(self) -> bool {
        matches!(
            self,
            Self::NativeStrNew
                | Self::NativeStrWithCapacity
                | Self::NativeStrFromStr
                | Self::NativeStrAsStr
                | Self::NativeStrLen
                | Self::NativeStrCapacity
                | Self::NativeStrPushStr
                | Self::NativeStrPush
                | Self::NativeStrClear
                | Self::NativeStrTruncate
                | Self::NativeStrReserve
                | Self::NativeStrShrinkTo
                | Self::NativeStrFromVec
                | Self::NativeStrIntoBytes
                | Self::NativeStrReplaceSlice
                | Self::NativeStrExtendWithin
                | Self::NativeStrCloneFrom
                | Self::NativeStrToAsciiLowercase
                | Self::NativeStrToAsciiUppercase
                | Self::NativeStrRepeat
                | Self::NativeStrPop
        )
    }

    /// Whether this is one of the universal flat `Vec<T, Global>` hooks.
    pub fn is_native_vec(self) -> bool {
        matches!(
            self,
            Self::NativeVecNew
                | Self::NativeVecWithCapacity
                | Self::NativeVecFromElemZeroed
                | Self::NativeVecFromArray
                | Self::NativeVecFromRawParts
                | Self::NativeVecCapacity
                | Self::NativeVecAsPtr
                | Self::NativeVecAsMutPtr
                | Self::NativeVecAsSlice
                | Self::NativeVecAsMutSlice
                | Self::NativeVecReserve
                | Self::NativeVecReserveExact
                | Self::NativeVecTryReserve
                | Self::NativeVecTryReserveExact
                | Self::NativeVecShrinkTo
                | Self::NativeVecTryShrinkTo
                | Self::NativeVecGrowOne
                | Self::NativeVecPush
                | Self::NativeVecPushMut
                | Self::NativeVecPop
                | Self::NativeVecIntoBoxedSlice
        )
    }

    /// Whether this is one of the `core::str` host-delegated comparison/search hooks.
    pub fn is_fast_str_op(self) -> bool {
        matches!(
            self,
            Self::BstrEq
                | Self::BstrCmp
                | Self::BstrStartsWith
                | Self::BstrEndsWith
                | Self::BstrContains
                | Self::BstrFindChar
                | Self::BstrRfindChar
                | Self::BstrFindStr
                | Self::BstrRfindStr
        )
    }

    /// Whether this is one of the `str` call-site identities (with `<[u8]>::is_ascii`).
    pub fn is_str(self) -> bool {
        matches!(
            self,
            Self::StrLen
                | Self::StrIsCharBoundary
                | Self::StrStartsWith
                | Self::StrEndsWith
                | Self::StrFind
                | Self::StrRFind
                | Self::StrContains
                | Self::StrIndex
                | Self::StrEq
                | Self::StrCmp
                | Self::StrStripPrefix
                | Self::StrStripSuffix
                | Self::StrTrim
                | Self::StrTrimStart
                | Self::StrTrimEnd
                | Self::StrGet
                | Self::StrPartialCmp
                | Self::StrIsAscii
                | Self::SliceIsAscii
                | Self::StrByteAt
                | Self::StrSliceUnchecked
                | Self::StrEqIgnoreAsciiCase
                | Self::StrTrimAscii
                | Self::StrTrimAsciiStart
                | Self::StrTrimAsciiEnd
                | Self::StrSplitOnce
                | Self::StrRsplitOnce
                | Self::SliceContainsU8
                | Self::SliceStartsWithU8
                | Self::SliceEndsWithU8
        )
    }

    /// Whether this is a direct `BTreeMap<K, V, A>` method/constructor/drop/clone operation.
    pub fn is_btree_map_direct_op(self) -> bool {
        matches!(
            self,
            Self::BTreeMapNew
                | Self::BTreeMapLen
                | Self::BTreeMapIsEmpty
                | Self::BTreeMapClear
                | Self::BTreeMapContainsKey
                | Self::BTreeMapGet
                | Self::BTreeMapGetMut
                | Self::BTreeMapInsert
                | Self::BTreeMapRemove
                | Self::BTreeMapDrop
                | Self::BTreeMapIter
                | Self::BTreeMapKeys
                | Self::BTreeMapValues
                | Self::BTreeMapIntoIter
                | Self::BTreeMapClone
        )
    }

    /// Whether this `BTreeMap` operation produces one of the supported iterator types
    /// (`Iter`, `Keys`, `Values`, `IntoIter`).
    pub fn is_btree_map_iter_producer(self) -> bool {
        matches!(
            self,
            Self::BTreeMapIter | Self::BTreeMapKeys | Self::BTreeMapValues | Self::BTreeMapIntoIter
        )
    }

    /// Whether this is a method/constructor/drop on `btree_map::{Iter, Keys, Values, IntoIter}`.
    pub fn is_btree_map_iter_method(self) -> bool {
        matches!(
            self,
            Self::BTreeMapIterNext
                | Self::BTreeMapIterNextBack
                | Self::BTreeMapIterSizeHint
                | Self::BTreeMapIterLen
                | Self::BTreeMapIterClone
                | Self::BTreeMapIterDefault
                | Self::BTreeMapKeysNext
                | Self::BTreeMapKeysNextBack
                | Self::BTreeMapKeysSizeHint
                | Self::BTreeMapKeysLen
                | Self::BTreeMapKeysClone
                | Self::BTreeMapKeysDefault
                | Self::BTreeMapValuesNext
                | Self::BTreeMapValuesNextBack
                | Self::BTreeMapValuesSizeHint
                | Self::BTreeMapValuesLen
                | Self::BTreeMapValuesClone
                | Self::BTreeMapValuesDefault
                | Self::BTreeMapIntoIterNext
                | Self::BTreeMapIntoIterNextBack
                | Self::BTreeMapIntoIterSizeHint
                | Self::BTreeMapIntoIterLen
                | Self::BTreeMapIntoIterDrop
                | Self::BTreeMapIntoIterDefault
        )
    }

    /// Whether this operation belongs to the native `BTreeMap` family (map or iterator).
    pub fn is_btree_map_op(self) -> bool {
        self.is_btree_map_direct_op() || self.is_btree_map_iter_method()
    }

    /// Whether this operation is one of `core`'s `TypeId` equality helpers (`type_id_eq`,
    /// `<TypeId as PartialEq>::eq`, or `<TypeId as PartialEq>::ne`).
    #[must_use]
    pub const fn is_type_id_cmp(self) -> bool {
        matches!(
            self,
            Self::TypeIdEq | Self::TypeIdPartialEq | Self::TypeIdPartialNe
        )
    }
}

impl Body {
    /// Stable monomorphic [`ItemId`] of this function, static, or vtable body.
    #[inline]
    #[must_use]
    pub const fn item(&self) -> ItemId {
        match self {
            Self::Function(body) => body.item,
            Self::Static(body) => body.item,
            Self::Vtable(body) => body.item,
        }
    }

    /// Mutable access to this body's [`ItemId`].
    #[inline]
    pub fn item_mut(&mut self) -> &mut ItemId {
        match self {
            Self::Function(body) => &mut body.item,
            Self::Static(body) => &mut body.item,
            Self::Vtable(body) => &mut body.item,
        }
    }

    /// Human-readable kind tag (`"function"`, `"static"`, or `"vtable"`).
    #[inline]
    #[must_use]
    pub const fn kind_str(&self) -> &'static str {
        match self {
            Self::Function(_) => "function",
            Self::Static(_) => "static",
            Self::Vtable(_) => "vtable",
        }
    }

    /// Whether this body is an executable function.
    #[inline]
    #[must_use]
    pub const fn is_function(&self) -> bool {
        matches!(self, Self::Function(_))
    }

    /// Whether this body is a `static`.
    #[inline]
    #[must_use]
    pub const fn is_static(&self) -> bool {
        matches!(self, Self::Static(_))
    }

    /// Whether this body is a vtable.
    #[inline]
    #[must_use]
    pub const fn is_vtable(&self) -> bool {
        matches!(self, Self::Vtable(_))
    }

    /// Borrows the [`FnBody`] when this body is a function.
    #[inline]
    #[must_use]
    pub const fn as_fn(&self) -> Option<&FnBody> {
        match self {
            Self::Function(body) => Some(body),
            Self::Static(_) | Self::Vtable(_) => None,
        }
    }

    /// Mutably borrows the [`FnBody`] when this body is a function.
    #[inline]
    pub fn as_fn_mut(&mut self) -> Option<&mut FnBody> {
        match self {
            Self::Function(body) => Some(body),
            Self::Static(_) | Self::Vtable(_) => None,
        }
    }

    /// Borrows the [`StaticBody`] when this body is a `static`.
    #[inline]
    #[must_use]
    pub const fn as_static(&self) -> Option<&StaticBody> {
        match self {
            Self::Static(body) => Some(body),
            Self::Function(_) | Self::Vtable(_) => None,
        }
    }

    /// Mutably borrows the [`StaticBody`] when this body is a `static`.
    #[inline]
    pub fn as_static_mut(&mut self) -> Option<&mut StaticBody> {
        match self {
            Self::Static(body) => Some(body),
            Self::Function(_) | Self::Vtable(_) => None,
        }
    }

    /// Borrows the [`VtableBody`] when this body is a vtable.
    #[inline]
    #[must_use]
    pub const fn as_vtable(&self) -> Option<&VtableBody> {
        match self {
            Self::Vtable(body) => Some(body),
            Self::Function(_) | Self::Static(_) => None,
        }
    }

    /// Mutably borrows the [`VtableBody`] when this body is a vtable.
    #[inline]
    pub fn as_vtable_mut(&mut self) -> Option<&mut VtableBody> {
        match self {
            Self::Vtable(body) => Some(body),
            Self::Function(_) | Self::Static(_) => None,
        }
    }

    /// Returns the function's semantic classification, or `None` for statics and vtables.
    #[inline]
    #[must_use]
    pub const fn semantic(&self) -> Option<BodySemantic> {
        match self {
            Self::Function(body) => Some(body.semantic),
            Self::Static(_) | Self::Vtable(_) => None,
        }
    }

    /// Returns the function's locals slice, or an empty slice for statics/vtables.
    pub fn function_locals(&self) -> &[Local] {
        match self {
            Self::Function(body) => body.locals.as_slice(),
            Self::Static(_) | Self::Vtable(_) => &[],
        }
    }

    /// Returns the function's basic blocks slice, or an empty slice for statics/vtables.
    pub fn function_blocks(&self) -> &[BasicBlock] {
        match self {
            Self::Function(body) => body.blocks.as_slice(),
            Self::Static(_) | Self::Vtable(_) => &[],
        }
    }

    /// Returns a mutable reference to the function's basic blocks, if this body is a function.
    pub fn function_blocks_mut(&mut self) -> Option<&mut BlockTable> {
        match self {
            Self::Function(body) => Some(&mut body.blocks),
            Self::Static(_) | Self::Vtable(_) => None,
        }
    }
}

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

/// One MIR basic block stored at its [`BlockId`] position inside [`FnBody::blocks`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BasicBlock {
    pub cleanup: bool,
    pub statements: Vec<Statement>,
    pub terminator: Terminator,
}

/// One statement. Its original MIR index is `OriginTable::statements`; nops are kept so the
/// positions stay stable.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Statement {
    pub kind: StatementKind,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum StatementKind {
    /// Append-only: postcard serializes this enum by index.
    Assign {
        destination: Place,
        value: Rvalue,
    },
    SetDiscriminant {
        place: Place,
        variant: u32,
    },
    StorageLive(LocalId),
    StorageDead(LocalId),
    Assume(Operand),
    CopyNonOverlapping {
        source: Operand,
        destination: Operand,
        count: Operand,
    },
    Nop,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Rvalue {
    /// Append-only: postcard serializes this enum by index.
    Use(Operand),
    Repeat {
        value: Operand,
        count: u64,
    },
    Reference {
        kind: BorrowKind,
        place: Place,
    },
    RawPointer {
        kind: RawPointerKind,
        place: Place,
    },
    Cast {
        kind: CastKind,
        value: Operand,
        result: TypeId,
    },
    Binary {
        op: BinaryOp,
        left: Operand,
        right: Operand,
    },
    Unary {
        op: UnaryOp,
        value: Operand,
    },
    Discriminant(Place),
    Aggregate {
        kind: AggregateKind,
        result: TypeId,
        operands: Vec<Operand>,
    },
    CopyForDeref(Place),
    WrapUnsafeBinder(Operand),
    Reborrow {
        mutable: bool,
        place: Place,
    },
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum AggregateKind {
    /// Append-only: postcard serializes this enum by index.
    Array(TypeId),
    Tuple,
    Adt {
        definition: DefinitionId,
        variant: u32,
        active_field: Option<u32>,
    },
    Closure(DefinitionId),
    Coroutine(DefinitionId),
    CoroutineClosure(DefinitionId),
    RawPointer {
        pointee: TypeId,
        mutable: bool,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum BorrowKind {
    /// Append-only: postcard serializes this enum by index.
    Shared,
    FakeShallow,
    FakeDeep,
    Mutable,
    TwoPhase,
    ClosureCapture,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum RawPointerKind {
    /// Append-only: postcard serializes this enum by index.
    Const,
    Mutable,
    FakeForMetadata,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CastKind {
    /// Append-only: postcard serializes this enum by index.
    PointerExposeProvenance,
    PointerWithExposedProvenance,
    PointerCoercion,
    IntToInt,
    FloatToInt,
    FloatToFloat,
    IntToFloat,
    PtrToPtr,
    FnPtrToPtr,
    Transmute,
    Subtype,
    /// Trait-object supertrait upcast (`&dyn Sub -> &dyn Super`, `Box<dyn Sub> -> Box<dyn Super>`,
    /// `Rc<dyn Sub> -> Rc<dyn Super>`, etc.): `slot = Some(i)` selects `meta[i]` in the vtable
    /// array for a non-primary supertrait; `slot = None` is a primary-supertrait or
    /// auto-trait-only upcast whose vtable prefix already matches (identity at runtime).
    DynUpcast {
        slot: Option<u32>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum UnaryOp {
    /// Append-only: postcard serializes this enum by index.
    Not,
    Neg,
    PtrMetadata,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum BinaryOp {
    /// Append-only: postcard serializes this enum by index.
    Add,
    AddUnchecked,
    AddWithOverflow,
    Sub,
    SubUnchecked,
    SubWithOverflow,
    Mul,
    MulUnchecked,
    MulWithOverflow,
    Div,
    Rem,
    BitXor,
    BitAnd,
    BitOr,
    Shl,
    ShlUnchecked,
    Shr,
    ShrUnchecked,
    Eq,
    Lt,
    Le,
    Ne,
    Ge,
    Gt,
    Cmp,
    Offset,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Operand {
    pub ty: TypeId,
    pub kind: OperandKind,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum OperandKind {
    /// Append-only: postcard serializes this enum by index.
    Copy(Place),
    Move(Place),
    Constant(Constant),
    /// A `cfg!(debug_assertions)`/`ub_checks`-style constant the backend decides: the value it
    /// evaluates to.
    RuntimeCheck(bool),
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Constant {
    /// Append-only: postcard serializes this enum by index.
    ZeroSized,
    Scalar {
        bits: u128,
        bytes: u8,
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
        bytes: u8,
    },
    Str(StrId),
    Aggregate(Vec<ConstTree>),
    Variant {
        variant: u32,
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

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Place {
    pub local: LocalId,
    pub projection: Vec<Projection>,
    /// The type of the fully projected place.
    pub ty: TypeId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Projection {
    /// Append-only: postcard serializes this enum by index.
    Deref,
    Field {
        field: u32,
        ty: TypeId,
    },
    Index(LocalId),
    ConstantIndex {
        offset: u64,
        min_length: u64,
        from_end: bool,
    },
    Subslice {
        from: u64,
        to: u64,
        from_end: bool,
    },
    Downcast {
        variant: u32,
    },
    OpaqueCast(TypeId),
    UnwrapUnsafeBinder(TypeId),
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Terminator {
    /// Append-only: postcard serializes this enum by index.
    Goto(BlockId),
    Switch {
        discriminant: Operand,
        /// `(raw unsigned bit pattern, target)`, as MIR carries them.
        targets: Vec<(u128, BlockId)>,
        otherwise: BlockId,
    },
    Return,
    Unreachable,
    Call(Call),
    Drop {
        place: Place,
        target: BlockId,
        unwind: Unwind,
        replace: bool,
        async_drop: Option<BlockId>,
        glue: DropGlue,
    },
    Assert {
        condition: Operand,
        expected: bool,
        message: AssertMessage,
        target: BlockId,
        unwind: Unwind,
        /// Resolved caller location when this assert came from a MIR-inlined `#[track_caller]`
        /// body or sits inside a non-`#[track_caller]` body.
        track_caller: CallerLocation,
    },
    UnwindResume,
    UnwindTerminate(TerminateReason),
    FalseEdge {
        real: BlockId,
        imaginary: BlockId,
    },
    FalseUnwind {
        real: BlockId,
        unwind: Unwind,
    },
}

/// A call terminator in JIR-S.
///
/// The callee function-pointer operand lives strictly inside [`Callee::Indirect`], and any
/// host-side payload lives strictly inside [`CallSemantic::Host`], making non-indirect calls with
/// function operands and payload-less/mismatched host calls unrepresentable at compile time:
///
/// ```compile_fail,E0560
/// use mires_object::jir::origin::CallerLocation;
/// use mires_object::jir::semantic::{
///     Call, CallSemantic, Callee, LocalId, Place, TypeId, Unwind,
/// };
///
/// let _ = Call {
///     callee: Callee::Nop,
///     semantic: CallSemantic::Ordinary,
///     arguments: Vec::new(),
///     destination: Place { local: LocalId(0), projection: Vec::new(), ty: TypeId(1) },
///     target: None,
///     unwind: Unwind::Continue,
///     track_caller: CallerLocation::None,
///     host: None,
/// };
/// ```
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Call {
    pub callee: Callee,
    pub semantic: CallSemantic,
    pub arguments: Vec<Operand>,
    pub destination: Place,
    pub target: Option<BlockId>,
    pub unwind: Unwind,
    /// How this call supplies a `#[track_caller]` caller `Location` as its trailing argument.
    ///
    /// [`CallerLocation::Site`] carries the concrete call-site fact (outermost macro expansion of
    /// the call's `fn_span`, with `col` the 0-based display column: `Location.col` is `col + 1`,
    /// `line` is the fact's line, `file` is the fact's file). [`CallerLocation::Forward`] forwards
    /// an enclosing `#[track_caller]` body's incoming `$loc`. [`CallerLocation::NotTracked`]
    /// certifies the callee does not take a caller location. The encoder describes the
    /// `panic_location` lang item's reference type in the type table whenever it records a
    /// [`CallerLocation::Site`], so the consumer can spell the value's field keys.
    pub track_caller: CallerLocation,
}

/// A compiler-recognized call boundary or operation family.
///
/// Folding [`HostPayload`] directly into [`Self::Host`] eliminates the separate
/// `host: Option<HostPayload>` field on [`Call`] and JIR-R `OpKind::Call`, making payload-less
/// host calls and non-host calls carrying a host payload unrepresentable at compile time.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CallSemantic {
    /// Append-only: postcard serializes this enum by index.
    Ordinary,
    GlobalAllocator,
    RawParts,
    /// A host-intercepted call carrying its decoded marker/extern/block payload (`#[js_extern]`,
    /// `js!{}`, `mires.host.*`, `mires.map.*`).
    Host(HostPayload),
    Standard(StandardOperation),
}

impl CallSemantic {
    /// Whether this call is a host-intercepted call carrying a [`HostPayload`].
    #[inline]
    #[must_use]
    pub const fn is_host(&self) -> bool {
        matches!(self, Self::Host(_))
    }

    /// Borrows the [`HostPayload`] if this is [`Self::Host`].
    #[inline]
    #[must_use]
    pub const fn host_payload(&self) -> Option<&HostPayload> {
        match self {
            Self::Host(payload) => Some(payload),
            _ => None,
        }
    }

    /// Mutably borrows the [`HostPayload`] if this is [`Self::Host`].
    #[inline]
    pub fn host_payload_mut(&mut self) -> Option<&mut HostPayload> {
        match self {
            Self::Host(payload) => Some(payload),
            _ => None,
        }
    }

    /// Whether this call is an inline `js!{}` raw JavaScript block (`HostPayload::Block`).
    #[inline]
    #[must_use]
    pub const fn is_raw_js(&self) -> bool {
        matches!(self, Self::Host(HostPayload::Block(_)))
    }

    /// Returns the [`StandardOperation`] if this is [`Self::Standard`].
    #[inline]
    #[must_use]
    pub const fn standard(&self) -> Option<StandardOperation> {
        match self {
            Self::Standard(op) => Some(*op),
            _ => None,
        }
    }
}

/// What a call the lowering intercepts carries, decoded from the marker's `link_section` at
/// encode time so the consumer never needs rustc attributes.
///
/// The encoder maps `#[js_extern]` declarations to `Extern` (the descriptor bytes after the
/// macro's `PREFIX`), `js!{}` markers to `Block`, `mires.map.*` markers to `Map { marker }`, and
/// `mires.host.*` markers to `Marker { section: "mires.host.<name>", .. }` (including async
/// markers `spawn`/`futurepromise`/`futurenativepromise`, whose interception is decided at link
/// time). The `callee` of such a call is still the resolved marker instance.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum HostPayload {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// A `#[js_extern]` declaration: the descriptor bytes (`js-extern-macro` `Descriptor`,
    /// after its `PREFIX`).
    Extern(BytesId),
    /// A `js!{}` block: the block section bytes (`js-macro` `Block`, after its `PREFIX`).
    Block(BytesId),
    /// A `link_section` marker function: `section` is the full section name (`mires.host.*`),
    /// `def` the marker's definition, and `helpers` the marker's sibling instances (see
    /// [`HostPayload::helpers`]).
    Marker {
        section: StrId,
        def: DefinitionId,
        helpers: Vec<(StrId, DirectItemRef)>,
    },
    /// A `mires-js` collection marker by its short name (the part after `mires.map.`).
    Map { marker: StrId },
}

impl HostPayload {
    /// The **sibling instances** a marker's lowering calls, by the helper's Rust name.
    ///
    /// A marker declares its helpers beside itself in `mires-js` and the lowering resolves one of
    /// them at the marker's own generic argument: `mires.host.spawn` calls `poll_once::<F>` and
    /// `mires.host.futurepromise` calls `poll_result::<F>`. Only rustc can resolve those, so the
    /// producer records them.
    pub fn helpers(&self) -> &[(StrId, DirectItemRef)] {
        match self {
            Self::Marker { helpers, .. } => helpers,
            _ => &[],
        }
    }

    /// The sibling instance named `name`.
    pub fn helper(&self, interns: &super::interns::Interns, name: &str) -> Option<DirectItemRef> {
        self.helpers()
            .iter()
            .find(|(key, _)| interns.str(*key) == Some(name))
            .map(|(_, item)| *item)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Callee {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// A resolved monomorphic instance with a body of its own.
    Direct(DirectItemRef),
    /// A foreign (`extern` block) item with the **Rust** ABI and a plain-identifier symbol: a
    /// Rust symbol some other crate in the program defines (`core`'s `panic_impl`), called
    /// directly by that symbol. Every other foreign item is [`Callee::Runtime`], the `__rt`
    /// print shim member of the same name (`abi.rs`).
    Foreign {
        definition: DefinitionId,
        symbol: StrId,
    },
    /// A call through a function pointer or an unresolvable `FnDef`; `function` is the callee
    /// operand and `signature` is its callable Rust type.
    Indirect {
        function: Box<Operand>,
        signature: TypeId,
    },
    /// A compiler intrinsic by name, with the generic type arguments the intrinsic is
    /// instantiated with (in order) and, when the intrinsic has a MIR body the mono collector
    /// emitted, that body as the fallback the lowering calls when it has no native form.
    Intrinsic {
        name: StrId,
        types: Vec<TypeId>,
        fallback: Option<DirectItemRef>,
    },
    /// A virtual call: `slot` is the **absolute** vtable slot (`first_method_vtable_slot` counts
    /// the three header entries), `receiver` the `dyn` type dispatched on.
    Virtual { slot: u32, receiver: TypeId },
    /// A call the lowering emits as `__rt.<member>(...)` with the arguments passed through.
    /// `sysroot` is `true` only when rustc provenance places the foreign item in a sysroot crate.
    Runtime { member: StrId, sysroot: bool },
    /// A call that lowers to nothing at all: `drop_in_place::<T>` for a `T` whose drop glue is
    /// empty (`ShimKind::DropGlue(_, None)`), which is never emitted as an item, so naming it
    /// would dangle. The arguments are still evaluated for their side effects, of which a place
    /// operand has none.
    Nop,
}

impl Callee {
    /// Borrows the indirect callee operand when this is [`Self::Indirect`].
    #[inline]
    #[must_use]
    pub fn indirect_function(&self) -> Option<&Operand> {
        match self {
            Self::Indirect { function, .. } => Some(function),
            _ => None,
        }
    }

    /// Mutably borrows the indirect callee operand when this is [`Self::Indirect`].
    #[inline]
    pub fn indirect_function_mut(&mut self) -> Option<&mut Operand> {
        match self {
            Self::Indirect { function, .. } => Some(function),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum DropGlue {
    /// Append-only: postcard serializes this enum by index.
    None,
    Direct(DirectItemRef),
    Dynamic,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Unwind {
    /// Append-only: postcard serializes this enum by index.
    Continue,
    Unreachable,
    Terminate(TerminateReason),
    Cleanup(BlockId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum TerminateReason {
    /// Append-only: postcard serializes this enum by index.
    Abi,
    InCleanup,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum AssertMessage<V = Operand> {
    /// Append-only: postcard serializes this enum by index.
    BoundsCheck {
        length: V,
        index: V,
    },
    Overflow {
        op: BinaryOp,
        left: V,
        right: V,
    },
    OverflowNeg(V),
    DivisionByZero(V),
    RemainderByZero(V),
    ResumedAfterReturn(CoroutineKind),
    ResumedAfterPanic(CoroutineKind),
    ResumedAfterDrop(CoroutineKind),
    MisalignedPointer {
        required: V,
        found: V,
    },
    NullPointer,
    NullReference,
    InvalidEnum(V),
}

impl<V> AssertMessage<V> {
    /// Invokes `f` with a shared reference to every operand read by this assertion message.
    pub fn for_each_operand(&self, mut f: impl FnMut(&V)) {
        match self {
            Self::BoundsCheck {
                length: a,
                index: b,
            }
            | Self::Overflow {
                left: a, right: b, ..
            }
            | Self::MisalignedPointer {
                required: a,
                found: b,
            } => {
                f(a);
                f(b);
            }
            Self::OverflowNeg(v)
            | Self::DivisionByZero(v)
            | Self::RemainderByZero(v)
            | Self::InvalidEnum(v) => f(v),
            Self::ResumedAfterReturn(_)
            | Self::ResumedAfterPanic(_)
            | Self::ResumedAfterDrop(_)
            | Self::NullPointer
            | Self::NullReference => {}
        }
    }

    /// Invokes `f` with a copy of every operand read by this assertion message.
    pub fn for_each_use(&self, mut f: impl FnMut(V))
    where
        V: Copy,
    {
        self.for_each_operand(|v| f(*v));
    }

    /// Mutably visits every operand read by this assertion message.
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut V)) {
        match self {
            Self::BoundsCheck {
                length: a,
                index: b,
            }
            | Self::Overflow {
                left: a, right: b, ..
            }
            | Self::MisalignedPointer {
                required: a,
                found: b,
            } => {
                f(a);
                f(b);
            }
            Self::OverflowNeg(v)
            | Self::DivisionByZero(v)
            | Self::RemainderByZero(v)
            | Self::InvalidEnum(v) => f(v),
            Self::ResumedAfterReturn(_)
            | Self::ResumedAfterPanic(_)
            | Self::ResumedAfterDrop(_)
            | Self::NullPointer
            | Self::NullReference => {}
        }
    }

    /// Maps every operand using `f`.
    pub fn map_operands<U>(self, mut f: impl FnMut(V) -> U) -> AssertMessage<U> {
        match self {
            Self::BoundsCheck { length, index } => AssertMessage::BoundsCheck {
                length: f(length),
                index: f(index),
            },
            Self::Overflow { op, left, right } => AssertMessage::Overflow {
                op,
                left: f(left),
                right: f(right),
            },
            Self::OverflowNeg(v) => AssertMessage::OverflowNeg(f(v)),
            Self::DivisionByZero(v) => AssertMessage::DivisionByZero(f(v)),
            Self::RemainderByZero(v) => AssertMessage::RemainderByZero(f(v)),
            Self::ResumedAfterReturn(k) => AssertMessage::ResumedAfterReturn(k),
            Self::ResumedAfterPanic(k) => AssertMessage::ResumedAfterPanic(k),
            Self::ResumedAfterDrop(k) => AssertMessage::ResumedAfterDrop(k),
            Self::MisalignedPointer { required, found } => AssertMessage::MisalignedPointer {
                required: f(required),
                found: f(found),
            },
            Self::NullPointer => AssertMessage::NullPointer,
            Self::NullReference => AssertMessage::NullReference,
            Self::InvalidEnum(v) => AssertMessage::InvalidEnum(f(v)),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CoroutineKind {
    /// Append-only: postcard serializes this enum by index.
    Desugared {
        kind: CoroutineDesugaring,
        source: CoroutineSource,
    },
    Coroutine {
        movable: bool,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CoroutineDesugaring {
    /// Append-only: postcard serializes this enum by index.
    Async,
    Gen,
    AsyncGen,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CoroutineSource {
    /// Append-only: postcard serializes this enum by index.
    Block,
    Closure,
    Function,
}

impl Body {
    /// Every statement in block-major order, the order `OriginTable::statements` uses.
    pub fn statements(&self) -> impl Iterator<Item = (BlockId, usize, &Statement)> + '_ {
        self.as_fn().into_iter().flat_map(|func| {
            func.blocks.iter_enumerated().flat_map(|(block_id, block)| {
                block
                    .statements
                    .iter()
                    .enumerate()
                    .map(move |(index, statement)| (block_id, index, statement))
            })
        })
    }

    /// The number of statements across all blocks.
    pub fn statement_count(&self) -> usize {
        self.function_blocks()
            .iter()
            .map(|block| block.statements.len())
            .sum()
    }
}
