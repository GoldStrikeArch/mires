//! Nominal ADT structure, per-kind struct/enum metadata, allocator identities, and export schemas.

use std::collections::BTreeSet;

use serde::{Deserialize, Deserializer, Serialize};

use crate::index_vec::IndexVec;

use super::super::interns::StrId;
use super::super::semantic::DirectItemRef;
use super::super::verify::VerifyError;
use super::{FieldDescriptor, FieldIdx, IntWidth, VariantIdx};

/// The Rust nominal structure of a [`super::TypeKind::Adt`].
///
/// Separates struct, union, enum, and opaque ADTs at the type level so struct-only candidates,
/// boundaries, iterators, and well-known identities can never attach to an enum, and enum-only
/// metadata (`variants`, `tag_layout`, `result_ok_variant`, `tag_key`, `EnumMeta`) can never
/// attach to a struct or union:
///
/// ```compile_fail
/// use mires_object::index_vec::IndexVec;
/// use mires_object::jir::types::{AdtKind, EnumTagLayout, StructMeta};
///
/// let _ = AdtKind::Enum {
///     variants: IndexVec::new(),
///     tag_layout: EnumTagLayout::None,
///     result_ok_variant: None,
///     tag_key: None,
///     meta: StructMeta::default(),
/// };
/// ```
///
/// ```compile_fail
/// use mires_object::index_vec::IndexVec;
/// use mires_object::jir::interns::StrId;
/// use mires_object::jir::types::{AdtKind, EnumMeta};
///
/// let _ = AdtKind::Struct {
///     name: StrId(0),
///     fields: IndexVec::new(),
///     meta: EnumMeta::default(),
/// };
/// ```
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum AdtKind {
    /// Append-only: postcard serializes this enum by index.
    Struct {
        /// The struct's short Rust name (what rustc names its single variant).
        name: StrId,
        /// Fields in declaration order, each with the key the JavaScript object holds it under.
        fields: IndexVec<FieldIdx, FieldDescriptor>,
        /// Struct-specific representation, iterator, boundary, and well-known metadata.
        meta: StructMeta,
    },
    Union {
        /// The union's short Rust name.
        name: StrId,
        /// Fields in declaration order, each with the key the JavaScript object holds it under.
        fields: IndexVec<FieldIdx, FieldDescriptor>,
        /// Whether this union carries `#[js_opaque]` (`BoundaryKind::Opaque`).
        opaque: bool,
    },
    Enum {
        /// Variants in declaration order.
        variants: IndexVec<VariantIdx, VariantDescriptor>,
        /// Physical tag encoding in Rust memory layout (`None`, `Direct`, or `Niche`).
        tag_layout: EnumTagLayout,
        /// Index of the canonical `Result::Ok` lang-item variant, if this enum is `Result`.
        result_ok_variant: Option<VariantIdx>,
        /// Optional custom JavaScript discriminant property name for tagged enums
        /// (`#[js_export(tag = "kind")]` / `EXPORT_TAG_CONST_NAME`). `None` uses the default
        /// `"TAG"`.
        tag_key: Option<StrId>,
        /// Enum-specific structural-equality and boundary metadata.
        meta: EnumMeta,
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
    pub fields: IndexVec<FieldIdx, FieldDescriptor>,
    /// The discriminant `discriminant_for_variant` reports, re-signed through the enum's repr
    /// type: what `E::A as i32` and `mem::discriminant` observe.
    pub logical_discr: i128,
}

/// A niche tag encoding: `untagged_variant` is the variant whose payload occupies the niche
/// field, every other variant is spelled as an invalid bit pattern of that field.
///
/// The JavaScript value model never uses a niche (a niche enum is still `{ TAG, .. }`), but the
/// facts are needed to read a niche enum out of constant memory and to reason about
/// `Option<&T>`/`Option<NonZero>` candidates.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Niche {
    pub untagged_variant: VariantIdx,
    /// The path of field indices from the enum down to the scalar holding the niche.
    pub niche_field: Vec<FieldIdx>,
    /// The bit pattern of the first niche variant (`niche_variants.start()` maps to it).
    pub niche_start: u128,
    /// The valid range of the niche scalar for the untagged variant, `(start, end)` inclusive
    /// and possibly wrapping.
    pub valid_range: (u128, u128),
}

/// The allocator carried by a heap-owning standard-library struct (`Box`, `Vec`, `BTreeMap`,
/// `Rc`, `Arc`).
///
/// Attached directly to allocator-bearing [`StructCandidate`] and [`StructBoundaryKind`]
/// variants so [`AllocatorIdentity::NotApplicable`] is unrepresentable on them.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum HeapAllocator {
    /// Append-only: postcard serializes this enum by index.
    Global,
    Custom,
    Unknown,
}

impl HeapAllocator {
    #[must_use]
    pub const fn into_identity(self) -> AllocatorIdentity {
        match self {
            Self::Global => AllocatorIdentity::Global,
            Self::Custom => AllocatorIdentity::Custom,
            Self::Unknown => AllocatorIdentity::Unknown,
        }
    }
}

impl From<HeapAllocator> for AllocatorIdentity {
    fn from(alloc: HeapAllocator) -> Self {
        alloc.into_identity()
    }
}

/// Derived read-only allocator identity returned by [`super::TypeDescriptor::allocator`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum AllocatorIdentity {
    /// Append-only: postcard serializes this enum by index.
    NotApplicable,
    Global,
    Custom,
    Unknown,
}

/// Well-known standard-library struct ADTs recognized directly from rustc definitions rather than
/// symbol substrings.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum WellKnownAdt {
    /// Append-only: postcard serializes this enum by index.
    PanicInfo,
    TwoWaySearcher,
    RawVec,
    /// `alloc::raw_vec::{RawVecInner, Cap}` internal backing-buffer metadata structs.
    RawVecInner,
}

/// Representation candidate tags valid exclusively on [`AdtKind::Struct`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum StructCandidate {
    /// Append-only: postcard serializes this enum by index.
    #[default]
    None,
    Box(HeapAllocator),
    Vec(HeapAllocator),
    String,
    BTreeMap(HeapAllocator),
    Rc(HeapAllocator),
    Arc(HeapAllocator),
    RefCell,
    RefCellRef,
    RefCellRefMut,
    Mutex,
    MutexGuard,
    RwLock,
    RwLockReadGuard,
    RwLockWriteGuard,
}

impl StructCandidate {
    #[must_use]
    pub const fn into_candidate(self) -> RepresentationCandidate {
        match self {
            Self::None => RepresentationCandidate::None,
            Self::Box(_) => RepresentationCandidate::Box,
            Self::Vec(_) => RepresentationCandidate::Vec,
            Self::String => RepresentationCandidate::String,
            Self::BTreeMap(_) => RepresentationCandidate::BTreeMap,
            Self::Rc(_) => RepresentationCandidate::Rc,
            Self::Arc(_) => RepresentationCandidate::Arc,
            Self::RefCell => RepresentationCandidate::RefCell,
            Self::RefCellRef => RepresentationCandidate::RefCellRef,
            Self::RefCellRefMut => RepresentationCandidate::RefCellRefMut,
            Self::Mutex => RepresentationCandidate::Mutex,
            Self::MutexGuard => RepresentationCandidate::MutexGuard,
            Self::RwLock => RepresentationCandidate::RwLock,
            Self::RwLockReadGuard => RepresentationCandidate::RwLockReadGuard,
            Self::RwLockWriteGuard => RepresentationCandidate::RwLockWriteGuard,
        }
    }

    /// Returns the heap allocator carried by this candidate (`Some(HeapAllocator::Global)` for
    /// `String`, the attached allocator for `Box`/`Vec`/`BTreeMap`/`Rc`/`Arc`, and `None`
    /// otherwise).
    #[must_use]
    pub const fn heap_allocator(self) -> Option<HeapAllocator> {
        match self {
            Self::Box(a) | Self::Vec(a) | Self::BTreeMap(a) | Self::Rc(a) | Self::Arc(a) => Some(a),
            Self::String => Some(HeapAllocator::Global),
            Self::None
            | Self::RefCell
            | Self::RefCellRef
            | Self::RefCellRefMut
            | Self::Mutex
            | Self::MutexGuard
            | Self::RwLock
            | Self::RwLockReadGuard
            | Self::RwLockWriteGuard => None,
        }
    }

    #[must_use]
    pub const fn allocator_identity(self) -> AllocatorIdentity {
        match self.heap_allocator() {
            Some(alloc) => alloc.into_identity(),
            None => AllocatorIdentity::NotApplicable,
        }
    }
}

impl From<StructCandidate> for RepresentationCandidate {
    fn from(candidate: StructCandidate) -> Self {
        candidate.into_candidate()
    }
}

/// Canonical JS↔Rust boundary classifications valid exclusively on [`AdtKind::Struct`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum StructBoundaryKind {
    /// Append-only: postcard serializes this enum by index.
    #[default]
    None,
    String,
    Vec(HeapAllocator),
    Box(HeapAllocator),
    StdHashMap,
    HostHashMap,
    BTreeMap(HeapAllocator),
    StdHashSet,
    HostHashSet,
    BTreeSet,
    JsMapEntries,
    JsBTreeMapEntries,
    JsSetEntries,
    JsBTreeSetEntries,
    HostAny,
    JsString,
    JsArray,
    JsUint8Array,
    JsFn,
    Promise,
    TypedPromise,
    Opaque,
    JsObject,
    HostBox,
    DisposableCallback,
    JsCallback,
}

impl StructBoundaryKind {
    #[must_use]
    pub const fn into_boundary_kind(self) -> BoundaryKind {
        match self {
            Self::None => BoundaryKind::None,
            Self::String => BoundaryKind::String,
            Self::Vec(_) => BoundaryKind::Vec,
            Self::Box(_) => BoundaryKind::Box,
            Self::StdHashMap => BoundaryKind::StdHashMap,
            Self::HostHashMap => BoundaryKind::HostHashMap,
            Self::BTreeMap(_) => BoundaryKind::BTreeMap,
            Self::StdHashSet => BoundaryKind::StdHashSet,
            Self::HostHashSet => BoundaryKind::HostHashSet,
            Self::BTreeSet => BoundaryKind::BTreeSet,
            Self::JsMapEntries => BoundaryKind::JsMapEntries,
            Self::JsBTreeMapEntries => BoundaryKind::JsBTreeMapEntries,
            Self::JsSetEntries => BoundaryKind::JsSetEntries,
            Self::JsBTreeSetEntries => BoundaryKind::JsBTreeSetEntries,
            Self::HostAny => BoundaryKind::HostAny,
            Self::JsString => BoundaryKind::JsString,
            Self::JsArray => BoundaryKind::JsArray,
            Self::JsUint8Array => BoundaryKind::JsUint8Array,
            Self::JsFn => BoundaryKind::JsFn,
            Self::Promise => BoundaryKind::Promise,
            Self::TypedPromise => BoundaryKind::TypedPromise,
            Self::Opaque => BoundaryKind::Opaque,
            Self::JsObject => BoundaryKind::JsObject,
            Self::HostBox => BoundaryKind::HostBox,
            Self::DisposableCallback => BoundaryKind::DisposableCallback,
            Self::JsCallback => BoundaryKind::JsCallback,
        }
    }

    #[must_use]
    pub const fn heap_allocator(self) -> Option<HeapAllocator> {
        match self {
            Self::Vec(a) | Self::Box(a) | Self::BTreeMap(a) => Some(a),
            Self::String => Some(HeapAllocator::Global),
            _ => None,
        }
    }

    #[must_use]
    pub const fn allocator_identity(self) -> AllocatorIdentity {
        match self.heap_allocator() {
            Some(alloc) => alloc.into_identity(),
            None => AllocatorIdentity::NotApplicable,
        }
    }
}

impl From<StructBoundaryKind> for BoundaryKind {
    fn from(kind: StructBoundaryKind) -> Self {
        kind.into_boundary_kind()
    }
}

/// Metadata attached strictly to [`AdtKind::Struct`] descriptors.
///
/// Enum-only boundary kinds (`Option`, `Result`) cannot be assigned to a struct:
///
/// ```compile_fail
/// use mires_object::jir::types::{EnumBoundaryKind, StructMeta};
/// let _ = StructMeta {
///     boundary_kind: EnumBoundaryKind::Option,
///     ..StructMeta::default()
/// };
/// ```
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct StructMeta {
    pub candidate: StructCandidate,
    pub iterator: IteratorIdentity,
    pub boundary_kind: StructBoundaryKind,
    pub well_known: Option<WellKnownAdt>,
}

impl StructMeta {
    /// Derived allocator identity from [`Self::candidate`] (falling back to
    /// [`Self::boundary_kind`] when only a boundary classification is present).
    #[must_use]
    pub const fn allocator(&self) -> AllocatorIdentity {
        match self.candidate.heap_allocator() {
            Some(alloc) => alloc.into_identity(),
            None => self.boundary_kind.allocator_identity(),
        }
    }
}

/// Canonical JS↔Rust boundary classifications valid exclusively on [`AdtKind::Enum`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum EnumBoundaryKind {
    /// Append-only: postcard serializes this enum by index.
    #[default]
    None,
    Option,
    Result,
    Opaque,
}

impl EnumBoundaryKind {
    #[must_use]
    pub const fn into_boundary_kind(self) -> BoundaryKind {
        match self {
            Self::None => BoundaryKind::None,
            Self::Option => BoundaryKind::Option,
            Self::Result => BoundaryKind::Result,
            Self::Opaque => BoundaryKind::Opaque,
        }
    }
}

impl From<EnumBoundaryKind> for BoundaryKind {
    fn from(kind: EnumBoundaryKind) -> Self {
        kind.into_boundary_kind()
    }
}

/// Metadata attached strictly to [`AdtKind::Enum`] descriptors.
///
/// Struct-only boundary kinds and candidates cannot be assigned to an enum:
///
/// ```compile_fail
/// use mires_object::jir::types::{EnumMeta, StructBoundaryKind};
/// let _ = EnumMeta {
///     structural_eq: false,
///     boundary_kind: StructBoundaryKind::String,
/// };
/// ```
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct EnumMeta {
    /// Whether this enum's `PartialEq`, `Eq`, and `Hash` impls are `#[automatically_derived]` and
    /// recursively pure structural over all variant fields.
    pub structural_eq: bool,
    pub boundary_kind: EnumBoundaryKind,
}

/// Derived read-only JS↔Rust boundary kind returned by [`super::TypeDescriptor::boundary_kind`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum BoundaryKind {
    #[default]
    None,
    String,
    Vec,
    Option,
    Result,
    Box,
    StdHashMap,
    HostHashMap,
    BTreeMap,
    StdHashSet,
    HostHashSet,
    BTreeSet,
    JsMapEntries,
    JsBTreeMapEntries,
    JsSetEntries,
    JsBTreeSetEntries,
    /// An untyped host value or handle.
    HostAny,
    JsString,
    JsArray,
    JsUint8Array,
    JsFn,
    Promise,
    TypedPromise,
    /// A user-defined `#[js_opaque]` handle.
    Opaque,
    JsObject,
    HostBox,
    DisposableCallback,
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
    Default(Option<DirectItemRef>),
}

/// Per-field export/codec policy stored in [`ExportSchema`] for ADTs carrying
/// `#[js(...)]` / `#[js_export(...)]` field directives.
///
/// Makes contradictory combinations (`skip && skip_if_none`, `skip && rename`, and an orphan
/// `default_fn` without `Omit` or `Default`) unrepresentable at compile time.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ExportFieldPolicy {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// `#[js(skip)]`: omit from JS output and construct via `default_fn` on JS input.
    Omit { default_fn: Option<DirectItemRef> },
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
    pub const fn default_fn(&self) -> Option<DirectItemRef> {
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
/// [`super::super::interns::Interns::export_schemas`] beside [`super::TypeTable`].
///
/// Fields are private so duplicate variant indices, duplicate `(variant, field)` entries, and
/// duplicate per-variant wire property renames can never be introduced by mutation or
/// deserialization:
///
/// ```compile_fail
/// use mires_object::jir::types::ExportSchema;
/// let _ = ExportSchema {
///     variant_names: Vec::new(),
///     fields: Vec::new(),
/// };
/// ```
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize)]
pub struct ExportSchema {
    /// Per-variant JavaScript tag name overrides keyed by [`VariantIdx`] (`0..variants.len()`).
    /// Variants absent from this list use `VariantDescriptor::name`.
    variant_names: Vec<(VariantIdx, StrId)>,
    /// Per-field policy overrides keyed by `(VariantIdx, FieldIdx)` (structs use `VariantIdx(0)`),
    /// preserving declaration order.
    fields: Vec<(VariantIdx, FieldIdx, ExportFieldPolicy)>,
}

impl ExportSchema {
    /// Constructs an empty [`ExportSchema`].
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            variant_names: Vec::new(),
            fields: Vec::new(),
        }
    }

    /// Constructs an [`ExportSchema`] preserving declaration order after verifying that all
    /// variant indices, `(variant, field)` keys, and per-variant wire renames are unique.
    pub fn try_new(
        variant_names: Vec<(VariantIdx, StrId)>,
        fields: Vec<(VariantIdx, FieldIdx, ExportFieldPolicy)>,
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

    /// Per-variant JavaScript tag name overrides in declaration order.
    #[must_use]
    pub fn variant_names(&self) -> &[(VariantIdx, StrId)] {
        self.variant_names.as_slice()
    }

    /// Per-field export policy overrides in declaration order.
    #[must_use]
    pub fn fields(&self) -> &[(VariantIdx, FieldIdx, ExportFieldPolicy)] {
        self.fields.as_slice()
    }

    /// Whether this schema has no variant renames or field overrides.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.variant_names.is_empty() && self.fields.is_empty()
    }

    /// Returns the JavaScript tag name override for `variant`, if any.
    #[must_use]
    pub fn variant_name(&self, variant: VariantIdx) -> Option<StrId> {
        self.variant_names
            .iter()
            .find_map(|&(idx, name)| (idx == variant).then_some(name))
    }

    /// Returns the field policy override for `(variant, field)`, if any.
    #[must_use]
    pub fn field(&self, variant: VariantIdx, field: FieldIdx) -> Option<&ExportFieldPolicy> {
        self.fields
            .iter()
            .find_map(|(v, f, policy)| (*v == variant && *f == field).then_some(policy))
    }
}

impl<'de> Deserialize<'de> for ExportSchema {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct RawExportSchema {
            variant_names: Vec<(VariantIdx, StrId)>,
            fields: Vec<(VariantIdx, FieldIdx, ExportFieldPolicy)>,
        }
        let raw = RawExportSchema::deserialize(deserializer)?;
        Self::try_new(raw.variant_names, raw.fields).map_err(serde::de::Error::custom)
    }
}

/// Exact standard-library iterator identity supplied by rustc diagnostic items.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum IteratorIdentity {
    /// Append-only: postcard serializes this enum by index.
    #[default]
    None,
    Slice,
    Enumerate,
    Take,
    Skip,
    SliceMut,
}

/// Derived read-only representation candidate tag returned by [`super::TypeDescriptor::candidate`].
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

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum NominalAbi {
    /// Append-only: postcard serializes this enum by index.
    #[default]
    Rust,
    C,
    Transparent,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum PinnedBoundary {
    /// Append-only: postcard serializes this enum by index.
    #[default]
    None,
    Host,
}
