//! Type descriptors: every tcx-derived fact the JavaScript lowering asks of a type, computed once
//! by the producer and answered here without a `TyCtxt`.
//!
//! v1 answered these questions on demand from rustc (`value.rs`, `ptr.rs`, `names.rs`,
//! `vtable.rs`, `coroutine_layout`, `fn_sig`). A link-time lowerer has no rustc, so the producer
//! evaluates each query for every type a body mentions and stores the answers. The queries are
//! kept as helpers on [`TypeTable`] so consumer code reads like v1's.
//!
//! The table is crate-scope (one per object, section S1) and serialized sorted by [`TypeId`],
//! which is the stable `type_id_hash` rustc assigns a monomorphic type. Every `TypeId` a body
//! mentions must resolve in the table; [`TypeTable::verify`] checks the table's own references and
//! `Body::verify` the body's.

use std::collections::{BTreeSet, HashMap};

use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::interns::{SigId, StrId};
use super::semantic::DefinitionId;
use super::verify::VerifyError;

/// Stable identity of a monomorphic Rust type: rustc's `type_id_hash`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct TypeId(pub u128);

/// One type: its structure, its layout, the facts the v1 optimizer keyed on, and the JavaScript
/// representation facts the lowering keys on.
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
    pub meta: TypeMeta,
    pub js: JsFacts,
}

/// The structure of a type. Mirrors `ty::TyKind` after monomorphization and normalization.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum TypeKind {
    /// Append-only: postcard serializes this enum by index.
    Bool,
    Char,
    Integer {
        signed: bool,
        /// `isize`/`usize` report the target's pointer width (32 on `wasm32-unknown-unknown`).
        bits: u32,
    },
    Float {
        bits: u32,
    },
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
    /// A struct, enum, or union. Replaces v1's `Nominal { kind: Adt, .. }`.
    Adt {
        def: DefinitionId,
        /// Type arguments only, in declaration order (lifetimes and consts are dropped).
        args: Vec<TypeId>,
        form: NominalForm,
        /// One per variant in declaration order; exactly one for a struct or union.
        variants: Vec<VariantDescriptor>,
        /// The niche encoding of an enum whose layout has one; `None` for direct-tag,
        /// single-variant, uninhabited, and non-enum layouts.
        niche: Option<Niche>,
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
    /// through a query only rustc can answer (v1 `rvalue.rs` asked `Instance::resolve` at the
    /// cast). `None` when the type does not resolve to one monomorphic item.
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
    /// states are variants and its saved locals are per-variant fields (`EnumRepr::State`).
    Coroutine {
        def: DefinitionId,
        /// The layout prefix: captured values, exactly a closure's, keyed by index.
        upvars: Vec<TypeId>,
        /// Every `CoroutineSavedLocal` the layout names, `(saved local index, type)`, sorted by
        /// index. Storage of a saved local is SHARED between the states that hold it, so its
        /// identity is this index and never a per-state field position.
        saved_locals: Vec<(u32, TypeId)>,
        /// Per state (variant), the saved locals it holds, by index into `saved_locals`, in the
        /// state's field order. `states.len()` is the number of variants; the three fixed states
        /// (unresumed, returned, poisoned) are included.
        states: Vec<Vec<u32>>,
        /// The same states as variant descriptors, one per entry of `states`, with each field
        /// keyed `$s{saved local index}` (`FieldKey::Name`) and `saved_local_keys` holding those
        /// keys. Redundant with `states` by construction (verified) and kept so a field
        /// projection resolves without formatting a key at lowering time.
        variants: Vec<VariantDescriptor>,
    },
    CoroutineClosure {
        def: DefinitionId,
        upvars: Vec<TypeId>,
    },
    /// An `extern type`.
    Foreign(DefinitionId),
}

/// The Rust nominal form of an [`TypeKind::Adt`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum NominalForm {
    /// Append-only: postcard serializes this enum by index.
    Opaque,
    Struct,
    Enum,
    Union,
}

/// One variant of an ADT, or one state of a coroutine.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct VariantDescriptor {
    /// The variant's Rust name; the JavaScript tag literal of an [`EnumRepr::Tag`] enum. For a
    /// struct or union's one variant it is what rustc names that variant (the type's own name);
    /// empty for a coroutine state (states have no names).
    pub name: StrId,
    /// Fields in declaration order, each with the key the JavaScript object holds it under.
    pub fields: Vec<FieldDescriptor>,
    /// The discriminant `discriminant_for_variant` reports, re-signed through the enum's repr
    /// type: what `E::A as i32` and `mem::discriminant` observe. `0` for non-enums.
    pub logical_discr: i128,
    /// The exact bit pattern in this variant's physical direct tag, when the layout stores one.
    ///
    /// All variants are `None` for niche, single-variant, and uninhabited layouts.
    pub physical_tag: Option<NominalDiscriminant>,
    /// Whether rustc identifies this variant as the canonical `Result::Ok` language item.
    pub result_ok: bool,
    /// For a coroutine state, the `$s{n}` key of each field, in field order; empty otherwise.
    pub saved_local_keys: Vec<StrId>,
}

/// One field of a variant, tuple, array, or closure environment.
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

/// The exact bits of a physical direct tag.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NominalDiscriminant {
    pub bits: u128,
    pub bytes: u8,
}

impl NominalDiscriminant {
    /// Whether the bits fit the tag's width.
    pub fn is_valid(self) -> bool {
        match self.bytes {
            1..=15 => self.bits < (1_u128 << (u32::from(self.bytes) * 8)),
            16 => true,
            _ => false,
        }
    }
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

/// Layout facts, from `tcx.layout_of` where a layout exists.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct LayoutFacts {
    /// `None` when the type is unsized or has no computable layout.
    pub size: Option<u64>,
    /// The size in bytes `tcx.layout_of` reports for an **unsized** type: where its tail begins,
    /// which is the sized prefix's size. `None` for a sized type ([`LayoutFacts::size`] answers
    /// for those) and for a type with no computable layout.
    ///
    /// `size_of_val` of a struct with a slice tail is this plus the tail the metadata measures
    /// (v1 `intrinsics.rs::size_of_tail`), and nothing else reads it.
    pub unsized_prefix: Option<u64>,
    pub align: Option<u64>,
    pub sized: bool,
    /// Whether values of the type occupy no space, and so are `undefined` in JavaScript.
    pub zst: bool,
    /// Whether the type is a 1-ZST (zero size, alignment 1): the fields a `repr(transparent)`
    /// wrapper is allowed to carry beside its one real field.
    pub one_zst: bool,
    /// Whether dropping a value runs any destructor, its own or one inherited through fields.
    pub needs_drop: bool,
    /// Whether this ADT directly defines a synchronous or asynchronous destructor.
    ///
    /// Together with `needs_drop` this distinguishes compiler structural drop from an own
    /// destructor without naming source items.
    pub has_own_drop: bool,
}

/// The facts v1's `representation_plan.rs` keyed native representation analysis on
/// (`TypeMetadata` in schema 11), plus canonical JS↔Rust boundary classification (schema 26).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TypeMeta {
    pub candidate: RepresentationCandidate,
    pub abi: NominalAbi,
    pub boundary: PinnedBoundary,
    pub allocator: AllocatorIdentity,
    pub iterator: IteratorIdentity,
    pub boundary_kind: BoundaryKind,
    /// Optional custom JavaScript discriminant property name for tagged enums
    /// (`#[js_export(tag = "kind")]` / `EXPORT_TAG_CONST_NAME`). `None` uses the default `"TAG"`.
    pub tag_key: Option<StrId>,
}

impl Default for TypeMeta {
    fn default() -> Self {
        Self {
            candidate: RepresentationCandidate::None,
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            allocator: AllocatorIdentity::NotApplicable,
            iterator: IteratorIdentity::None,
            boundary_kind: BoundaryKind::None,
            tag_key: None,
        }
    }
}

/// Canonical JS↔Rust FFI boundary classification computed once from `rustc` (`TyCtxt`)
/// and shared by `.d.mts` synthesis (`backend/src/dts.rs`) and link-time boundary marshaling
/// (`jsc-link/src/lower/js/export_boundary.rs`).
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
    /// `mires_js::DisposableCallback<Args, Ret>` (disposable JS function handle, runtime identity).
    DisposableCallback,
}

/// Per-field export/codec metadata stored in [`super::interns::Interns::export_schemas`] for ADTs
/// carrying `#[js(...)]` / `#[js_export(...)]` field directives.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExportFieldSchema {
    /// Explicit JavaScript wire property name override when it differs from the internal JS object
    /// property key (for example `kebab-case` `"user-name"` or `"TAG"`).
    pub js_name: Option<StrId>,
    /// `#[js(skip)]`: omit from JS output and construct via `default_fn` on JS input.
    pub skip: bool,
    /// `#[js(default)]`: construct via `default_fn` when absent/`undefined`/`null` on JS input.
    pub default: bool,
    /// `#[js(skip_serializing_if_none)]`: omit property on JS output when value is `Option::None`.
    pub skip_if_none: bool,
    /// Resolved monomorphic `<FieldTy as core::default::Default>::default` item for `skip` or
    /// `default` fields, when `Default` is implemented for the monomorphic field type.
    pub default_fn: Option<super::semantic::DirectItemRef>,
}

impl ExportFieldSchema {
    /// Whether this entry carries no overrides at all.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.js_name.is_none()
            && !self.skip
            && !self.default
            && !self.skip_if_none
            && self.default_fn.is_none()
    }
}

/// Per-ADT export/codec metadata stored out-of-line in
/// [`super::interns::Interns::export_schemas`] beside [`TypeTable`].
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExportSchema {
    /// Per-variant JavaScript tag name overrides keyed by variant index (`0..variants.len()`).
    /// Variants absent from this list use `VariantDescriptor::name`.
    pub variant_names: Vec<(u32, StrId)>,
    /// Per-field schema overrides keyed by `(variant_index, field_index)` (structs use `0`).
    pub fields: Vec<(u32, u32, ExportFieldSchema)>,
}

impl ExportSchema {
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

    /// Returns the field schema override for `(variant, field)`, if any.
    #[must_use]
    pub fn field(&self, variant: u32, field: u32) -> Option<&ExportFieldSchema> {
        self.fields
            .iter()
            .find_map(|(v, f, schema)| (*v == variant && *f == field).then_some(schema))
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
    /// `hashlink::linked_hash_map::LinkedHashMap<K, V, S>`.
    /// `AllocatorIdentity::Global` records that `S` is `hashlink::DefaultHashBuilder`.
    LinkedHashMap,
    /// `indexmap::map::IndexMap<K, V, S>`.
    /// `AllocatorIdentity::Global` records that `S` is `std`/`mires_std` `RandomState`.
    IndexMap,
    /// `indexmap::set::IndexSet<T, S>`.
    /// `AllocatorIdentity::Global` records that `S` is `std`/`mires_std` `RandomState`.
    IndexSet,
    /// Iterator struct belonging to a candidate `LinkedHashMap`, `IndexMap`, or `IndexSet`
    /// (`Iter`, `Keys`, `Values`, `IntoIter`).
    MapIter,
    /// ADT enum whose `PartialEq`, `Eq`, and `Hash` impls are `#[automatically_derived]` and
    /// recursively pure structural over all variant fields (e.g. `yaml_rust2::Yaml`).
    StructuralEqEnum,
}

impl RepresentationCandidate {
    /// Whether this tag marks a container/wrapper whose JS carrier may be replaced by a
    /// non-canonical native representation. Pure semantic property tags like `StructuralEqEnum`
    /// preserve ordinary Rust enum layout and return `false`.
    pub const fn is_special_repr(self) -> bool {
        !matches!(self, Self::None | Self::StructuralEqEnum)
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

/// The JavaScript representation facts, exactly the answers v1's `value.rs`/`ptr.rs` computed
/// from `tcx` (see each field). Every fact is asked of the type in the shape its JavaScript value
/// has: a transparent wrapper answers the way the type it peels to does.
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
    /// How the variants are told apart, or `None` for a non-enum.
    pub enum_repr: Option<EnumRepr>,
    /// Whether the value is an enum whose JavaScript value is a **primitive** (a number or a
    /// string): `enum_repr` is `Number` or `Tag { fieldless: true }` and the type is not
    /// zero-sized.
    pub is_primitive_enum: bool,
    /// The JavaScript shape of a pointer type (`Reference`, `RawPointer`, `FnPtr` are `None`;
    /// only reference/raw-pointer types carry one).
    pub pointer_form: Option<PointerForm>,
    /// Whether the type is a one-byte element (`u8`, `i8`, or a fieldless enum with a one-byte
    /// integer `repr`), so a buffer of them is a buffer of bytes and `len` in elements is `len`
    /// in bytes.
    pub byte_element: bool,
    /// The fields of a struct/union (its one variant's, also listed under `variants[0]`), tuple,
    /// array (one entry, the element, keyed `Index(0)`), closure or coroutine upvars — in field
    /// order with their JavaScript keys. Empty for enums (whose fields are per variant) and for
    /// non-aggregates.
    pub fields: Vec<FieldDescriptor>,
}

/// One field of a type that is the type's representation (transparent peel or unsized tail).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TransparentField {
    pub field: u32,
    pub ty: TypeId,
}

/// The signedness, width, and JavaScript representation of an integer type.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct IntFacts {
    pub signed: bool,
    pub bits: u32,
    pub repr: IntRepr,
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

/// How the variants of an enum are told apart in JavaScript.
///
/// The shape follows from the enum's own declaration, never from how a value of it is used, so
/// every part of the lowering can ask this question of a type and get the same answer.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum EnumRepr {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// **The discriminant, as a plain JavaScript number.** A fieldless enum with an integer
    /// `repr` whose layout stores the discriminant directly (a niche is excluded: the number
    /// standing for a variant is then not the discriminant) is nothing but its discriminant. That
    /// is what makes a `transmute` between such an enum and that integer a move with no shape
    /// change, and what lets a buffer of one-byte ones be read as text. `Ordering`, `AsciiChar`
    /// and the enum inside `mem::Alignment` are all this shape.
    Number {
        /// The width of the discriminant's repr type.
        bits: u32,
        signed: bool,
    },
    /// **The variant's name, as a JavaScript string.** `fieldless` says where that string sits:
    /// a value of an enum whose every variant carries nothing *is* the string, and a value of one
    /// with a payload-carrying variant is an object holding it under `TAG`, beside the fields of
    /// the active variant.
    ///
    /// A mixed enum keeps the object form for its *fieldless* variants too, and deliberately:
    /// `Option<T>` is `{ TAG: "None" }` rather than `"None"`. An enum with a payload is indirect,
    /// so a reference to one is the object itself and `*p = v` overwrites that object in place; a
    /// bare string has no identity to overwrite, and `Option::take` — every `&mut Option<T>` in
    /// `core` — writes exactly that value through exactly such a reference. The encoding stays
    /// **total** either way: the empty variant is a value, never an absent one.
    Tag {
        /// Whether every variant of the enum carries no fields.
        fieldless: bool,
    },
    /// **The state's index, as a plain JavaScript number under `TAG`.** A coroutine after
    /// `StateTransform` is an enum in everything but `TyKind`: its layout is `Variants::Multiple`,
    /// its states are variants and its saved locals are per-variant fields. What it does not have
    /// is variant *names*, so its tag is the state's index.
    ///
    /// Always an object, never the bare number: a coroutine holds its upvars beside the tag from
    /// the moment it is built, and it is only ever reached through a `&mut` (`Future::poll` takes
    /// `Pin<&mut Self>`), so a value with no identity to write through would be wrong.
    State,
    /// Link-time specialized 2-variant null-niche representation (append-only, never serialized by
    /// the backend): `none_variant` lowers directly to JS `null` and `some_variant` lowers
    /// directly to its single non-ZST payload value whenever `null` is not a valid inhabitant of
    /// that payload.
    NullNiche {
        none_variant: u32,
        some_variant: u32,
    },
    /// Link-time specialized dense integer discriminant representation (append-only, never
    /// serialized by the backend): variant `i` uses integer `i` (`0, 1, 2, ...`) directly when
    /// `fieldless` is true or under `TAG` when `fieldless` is false.
    IntTag { fieldless: bool },
    /// Link-time specialized 2-variant private-sentinel-niche representation (append-only, never
    /// serialized by the backend): `none_variant` lowers directly to a private module-scope
    /// sentinel object (`const $sn = {};`) and `some_variant` lowers directly to its single
    /// non-ZST payload field (`some_field`) whenever the payload may inhabit `null` (such as
    /// `Option<JsValue>` or `Option<Option<T>>`) but cannot inhabit the private sentinel.
    SentinelNiche {
        none_variant: u32,
        some_variant: u32,
        some_field: u32,
    },
}

impl EnumRepr {
    /// Returns `(none_variant, some_variant, some_field)` for a 2-variant niche encoding
    /// (`NullNiche` or `SentinelNiche`).
    pub const fn niche_variants(self) -> Option<(u32, u32, u32)> {
        match self {
            EnumRepr::NullNiche {
                none_variant,
                some_variant,
            } => Some((none_variant, some_variant, 0)),
            EnumRepr::SentinelNiche {
                none_variant,
                some_variant,
                some_field,
            } => Some((none_variant, some_variant, some_field)),
            _ => None,
        }
    }

    /// Whether this enum uses a 2-variant niche encoding (`NullNiche` or `SentinelNiche`).
    pub const fn is_null_or_sentinel_niche(self) -> bool {
        self.niche_variants().is_some()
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
    /// For `extern "rust-call"`: the arity of the tuple the last input is spread into.
    pub spread_arity: Option<u16>,
    /// Whether the callee takes a trailing caller `Location` parameter.
    pub track_caller: bool,
    /// Whether the signature may unwind (`fn` and not `-C panic=abort`-declared nounwind).
    pub unwind: bool,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum SigAbi {
    /// Append-only: postcard serializes this enum by index.
    Rust,
    RustCall,
    C,
    Other(StrId),
}

/// The signature table, indexed by [`SigId`].
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct SigTable {
    pub descriptors: Vec<SigDescriptor>,
}

impl SigTable {
    pub fn get(&self, id: SigId) -> Option<&SigDescriptor> {
        self.descriptors.get(id.0 as usize)
    }
}

/// The type table: every descriptor of one object, keyed by [`TypeId`].
///
/// Entries are stored append-only in memory with an O(1) hash lookup (`by_id`) and sorted by
/// [`TypeId`] on serialization so object files remain canonical without paying O(N) shifts per
/// insert/remove or cloning descriptors during serialization.
#[derive(Clone, Debug, Default)]
pub struct TypeTable {
    entries: Vec<TypeDescriptor>,
    by_id: HashMap<TypeId, usize>,
    /// Link-time private module-scope sentinel binding (`const $sn = {};`) used by
    /// [`EnumRepr::SentinelNiche`], never serialized in `.o` files.
    sentinel_none: Option<String>,
}

impl PartialEq for TypeTable {
    fn eq(&self, other: &Self) -> bool {
        self.entries.len() == other.entries.len()
            && self.by_id.len() == other.by_id.len()
            && self.sentinel_none == other.sentinel_none
            && self
                .by_id
                .iter()
                .all(|(id, &idx)| other.get(*id) == Some(&self.entries[idx]))
    }
}

impl Eq for TypeTable {}

impl Serialize for TypeTable {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut refs: Vec<&TypeDescriptor> = self.entries.iter().collect();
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
        table.entries.sort_by_key(|descriptor| descriptor.id);
        table.entries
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
        let mut by_id = HashMap::with_capacity(entries.len());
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
            entries,
            by_id,
            sentinel_none: None,
        }
    }

    /// Inserts `descriptor` unless its id is present. Returns whether it was inserted.
    pub fn insert(&mut self, descriptor: TypeDescriptor) -> bool {
        let std::collections::hash_map::Entry::Vacant(slot) = self.by_id.entry(descriptor.id)
        else {
            return false;
        };
        let index = self.entries.len();
        self.entries.push(descriptor);
        slot.insert(index);
        true
    }

    /// Replaces the descriptor stored under `descriptor.id`, or inserts it.
    ///
    /// The encoder inserts an opaque placeholder before walking a recursive type and replaces it
    /// with the finished descriptor afterwards.
    pub fn replace(&mut self, descriptor: TypeDescriptor) {
        match self.by_id.get(&descriptor.id) {
            Some(&index) => self.entries[index] = descriptor,
            None => {
                let index = self.entries.len();
                self.by_id.insert(descriptor.id, index);
                self.entries.push(descriptor);
            }
        }
    }

    /// Removes the descriptor stored under `id`. Returns whether one was there.
    ///
    /// The encoder rolls back the descriptors one failed item inserted, so a placeholder it left
    /// behind never masquerades as a finished descriptor for the next item.
    pub fn remove(&mut self, id: TypeId) -> bool {
        let Some(index) = self.by_id.remove(&id) else {
            return false;
        };
        self.entries.swap_remove(index);
        if let Some(moved) = self.entries.get(index) {
            self.by_id.insert(moved.id, index);
        }
        true
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The stored descriptors (sorted by id when read back from a serialized object).
    pub fn descriptors(&self) -> &[TypeDescriptor] {
        &self.entries
    }

    /// Mutable access to descriptors for link-time representation specialization.
    pub fn descriptors_mut(&mut self) -> &mut [TypeDescriptor] {
        &mut self.entries
    }

    pub fn ids(&self) -> impl Iterator<Item = TypeId> + '_ {
        self.entries.iter().map(|descriptor| descriptor.id)
    }

    pub fn contains(&self, id: TypeId) -> bool {
        self.by_id.contains_key(&id)
    }

    pub fn get(&self, id: TypeId) -> Option<&TypeDescriptor> {
        self.by_id.get(&id).map(|&index| &self.entries[index])
    }

    /// Mutable lookup by type id for link-time representation specialization.
    pub fn get_mut(&mut self, id: TypeId) -> Option<&mut TypeDescriptor> {
        let index = *self.by_id.get(&id)?;
        Some(&mut self.entries[index])
    }

    /// The descriptor of `id`, or a verify error naming `context`.
    pub fn require(&self, id: TypeId, context: &str) -> Result<&TypeDescriptor, VerifyError> {
        self.get(id)
            .ok_or_else(|| VerifyError::missing_type(id, context))
    }

    // Query helpers: the v1 `value.rs`/`ptr.rs` questions, answered from stored facts. Each
    // returns a conservative default for an unknown id (the same default an unresolvable type got
    // in v1: not indirect, no clone, no enum, no int), so lowering code stays total; `verify`
    // rejects a body that names an unknown id before lowering ever sees it.

    /// Whether a reference to a place of this type is the place's own JS value. See
    /// [`JsFacts::is_indirect`].
    pub fn is_indirect(&self, id: TypeId) -> bool {
        self.get(id)
            .is_some_and(|descriptor| descriptor.js.is_indirect)
    }

    /// Whether `Operand::Copy` has to clone. See [`JsFacts::needs_clone`].
    pub fn needs_clone(&self, id: TypeId) -> bool {
        self.get(id)
            .is_some_and(|descriptor| descriptor.js.needs_clone)
    }

    /// Whether the type occupies no space (`undefined` in JavaScript).
    pub fn is_zst(&self, id: TypeId) -> bool {
        self.get(id).is_some_and(|descriptor| descriptor.layout.zst)
    }

    /// The type with every transparent wrapper peeled off. See [`JsFacts::peeled`].
    pub fn peeled(&self, id: TypeId) -> TypeId {
        self.get(id).map_or(id, |descriptor| descriptor.js.peeled)
    }

    /// The transparent field of the type, if it has one.
    pub fn transparent_field(&self, id: TypeId) -> Option<TransparentField> {
        self.get(id)
            .and_then(|descriptor| descriptor.js.transparent)
    }

    /// Whether a union is among the transparent wrappers of the type.
    pub fn crosses_transparent_union(&self, id: TypeId) -> bool {
        self.get(id)
            .is_some_and(|descriptor| descriptor.js.crosses_transparent_union)
    }

    /// How the type's variants are told apart, or `None` for a non-enum.
    pub fn enum_repr(&self, id: TypeId) -> Option<EnumRepr> {
        self.get(id).and_then(|descriptor| descriptor.js.enum_repr)
    }

    /// Link-time module-scope sentinel identifier for [`EnumRepr::SentinelNiche`], if active.
    pub fn sentinel_none(&self) -> Option<&str> {
        self.sentinel_none.as_deref()
    }

    /// Sets the link-time module-scope sentinel identifier for [`EnumRepr::SentinelNiche`].
    pub fn set_sentinel_none(&mut self, name: Option<String>) {
        self.sentinel_none = name;
    }

    /// Whether the type is an enum whose JavaScript value is a primitive.
    pub fn is_primitive_enum(&self, id: TypeId) -> bool {
        self.get(id)
            .is_some_and(|descriptor| descriptor.js.is_primitive_enum)
    }

    /// The signedness and width of an integer type (`(signed, bits)`), or `None`.
    pub fn int_info(&self, id: TypeId) -> Option<(bool, u32)> {
        self.get(id)
            .and_then(|descriptor| descriptor.js.int)
            .map(|int| (int.signed, int.bits))
    }

    /// The JavaScript representation of an integer type. Non-integers report
    /// [`IntRepr::Number`], which is what `bool`, `char` and the floats all are.
    pub fn int_repr(&self, id: TypeId) -> IntRepr {
        self.get(id)
            .and_then(|descriptor| descriptor.js.int)
            .map_or(IntRepr::Number, |int| int.repr)
    }

    /// The unsized tail of a struct that has one.
    pub fn unsized_tail(&self, id: TypeId) -> Option<TransparentField> {
        self.get(id)
            .and_then(|descriptor| descriptor.js.unsized_tail)
    }

    /// Whether the type is a one-byte element.
    pub fn byte_element(&self, id: TypeId) -> bool {
        self.get(id)
            .is_some_and(|descriptor| descriptor.js.byte_element)
    }

    /// The JavaScript shape of a pointer type.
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
                TypeKind::Adt { args, variants, .. } => {
                    for variant in variants.iter().rev() {
                        for field in variant.fields.iter().rev() {
                            stack.push(field.ty);
                        }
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
                TypeKind::Coroutine {
                    upvars,
                    saved_locals,
                    variants,
                    ..
                } => {
                    for variant in variants.iter().rev() {
                        for field in variant.fields.iter().rev() {
                            stack.push(field.ty);
                        }
                    }
                    for &(_, saved) in saved_locals.iter().rev() {
                        stack.push(saved);
                    }
                    for &upvar in upvars.iter().rev() {
                        stack.push(upvar);
                    }
                }
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float { .. }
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

    /// The variants of an ADT or the states of a coroutine; empty for anything else.
    pub fn variants(&self, id: TypeId) -> &[VariantDescriptor] {
        match self.get(id).map(|descriptor| &descriptor.kind) {
            Some(TypeKind::Adt { variants, .. }) | Some(TypeKind::Coroutine { variants, .. }) => {
                variants
            }
            _ => &[],
        }
    }

    /// Where to find field `field` of a place of type `id`, downcast to `variant` when given.
    ///
    /// The zero-sized and transparent cases answer [`FieldKey::Transparent`] whichever field is
    /// named, exactly as v1's `field_key` did: a field projection of an all-ZST aggregate must
    /// keep `undefined`, and a transparent wrapper is its field. An enum without a downcast reads
    /// its first variant. A coroutine without a downcast reads an upvar by index; with one, a
    /// saved local under its `$s{n}` key.
    pub fn field(&self, id: TypeId, variant: Option<u32>, field: u32) -> Option<FieldDescriptor> {
        let descriptor = self.get(id)?;
        let transparent = |ty: TypeId| {
            Some(FieldDescriptor {
                key: FieldKey::Transparent,
                ty,
                offset: 0,
            })
        };
        if descriptor.layout.zst {
            let ty = Self::declared_field_type(descriptor, variant, field).unwrap_or(id);
            return transparent(ty);
        }
        if let Some(inner) = descriptor.js.transparent {
            let ty = Self::declared_field_type(descriptor, variant, field).unwrap_or(inner.ty);
            return transparent(ty);
        }
        match &descriptor.kind {
            TypeKind::Adt { variants, form, .. } => {
                let index = if *form == NominalForm::Enum {
                    variant.unwrap_or(0)
                } else {
                    0
                };
                if *form == NominalForm::Enum {
                    if let Some((_, some_variant, some_field)) =
                        descriptor.js.enum_repr.and_then(EnumRepr::niche_variants)
                    {
                        if index == some_variant && field == some_field {
                            let ty = variants.get(index as usize)?.fields.get(field as usize)?.ty;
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
            TypeKind::Coroutine { variants, .. } => match variant {
                None => descriptor.js.fields.get(field as usize).cloned(),
                Some(state) => variants
                    .get(state as usize)?
                    .fields
                    .get(field as usize)
                    .cloned(),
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
            TypeKind::Adt { variants, form, .. } => {
                let index = if *form == NominalForm::Enum {
                    variant.unwrap_or(0)
                } else {
                    0
                };
                variants
                    .get(index as usize)?
                    .fields
                    .get(field as usize)
                    .map(|field| field.ty)
            }
            TypeKind::Coroutine { variants, .. } => match variant {
                None => descriptor
                    .js
                    .fields
                    .get(field as usize)
                    .map(|field| field.ty),
                Some(state) => variants
                    .get(state as usize)?
                    .fields
                    .get(field as usize)
                    .map(|field| field.ty),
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
        let TypeKind::Adt { variants, .. } = &peeled.kind else {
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
    /// referenced type present, coroutine `states`/`variants` agreement, and enum tag consistency.
    pub fn verify(&self) -> Result<(), VerifyError> {
        if self.by_id.len() != self.entries.len() {
            return Err(VerifyError::new(
                "type table index length does not match descriptor count",
            ));
        }
        for (position, descriptor) in self.entries.iter().enumerate() {
            if self.by_id.get(&descriptor.id) != Some(&position) {
                return Err(VerifyError::new(format!(
                    "type table index for {:032x} does not match its position",
                    descriptor.id.0
                )));
            }
            self.verify_descriptor(descriptor)?;
        }
        Ok(())
    }

    fn verify_descriptor(&self, descriptor: &TypeDescriptor) -> Result<(), VerifyError> {
        let check = |id: TypeId| self.require(id, "type definition").map(|_| ());
        let check_fields =
            |fields: &[FieldDescriptor]| fields.iter().try_for_each(|field| check(field.ty));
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
                args,
                form,
                variants,
                ..
            } => {
                args.iter().try_for_each(|id| check(*id))?;
                for variant in variants {
                    check_fields(&variant.fields)?;
                }
                let tagged = variants
                    .iter()
                    .filter(|variant| variant.physical_tag.is_some())
                    .count();
                let result_ok = variants.iter().filter(|variant| variant.result_ok).count();
                if *form == NominalForm::Enum {
                    if tagged != 0 && tagged != variants.len() {
                        return Err(VerifyError::new(
                            "late-IR enum variants have mixed physical direct-tag facts",
                        ));
                    }
                    if variants
                        .iter()
                        .filter_map(|variant| variant.physical_tag)
                        .any(|discriminant| !discriminant.is_valid())
                    {
                        return Err(VerifyError::new(
                            "late-IR enum variant has an invalid physical direct tag",
                        ));
                    }
                    if result_ok > 1 {
                        return Err(VerifyError::new(
                            "late-IR enum has more than one canonical Result::Ok variant",
                        ));
                    }
                } else {
                    if tagged != 0 || result_ok != 0 {
                        return Err(VerifyError::new(
                            "late-IR non-enum variant has enum-only semantic metadata",
                        ));
                    }
                    if variants.len() > 1 {
                        return Err(VerifyError::new(
                            "late-IR struct or union has more than one variant",
                        ));
                    }
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                upvars.iter().try_for_each(|id| check(*id))?;
            }
            TypeKind::Coroutine {
                upvars,
                saved_locals,
                states,
                variants,
                ..
            } => {
                upvars.iter().try_for_each(|id| check(*id))?;
                saved_locals.iter().try_for_each(|(_, id)| check(*id))?;
                if states.len() != variants.len() {
                    return Err(VerifyError::new(
                        "late-IR coroutine states and variants disagree in count",
                    ));
                }
                for (state, variant) in states.iter().zip(variants) {
                    if state.len() != variant.fields.len()
                        || variant.saved_local_keys.len() != variant.fields.len()
                    {
                        return Err(VerifyError::new(
                            "late-IR coroutine state fields and saved locals disagree in count",
                        ));
                    }
                    for (saved, field) in state.iter().zip(&variant.fields) {
                        let Some((_, ty)) = saved_locals.get(*saved as usize) else {
                            return Err(VerifyError::new(
                                "late-IR coroutine state names a missing saved local",
                            ));
                        };
                        if *ty != field.ty {
                            return Err(VerifyError::new(
                                "late-IR coroutine state field type differs from its saved local",
                            ));
                        }
                    }
                }
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float { .. }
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
        if descriptor.js.is_primitive_enum
            && !matches!(
                descriptor.js.enum_repr,
                Some(
                    EnumRepr::Number { .. }
                        | EnumRepr::Tag { fieldless: true }
                        | EnumRepr::IntTag { fieldless: true }
                )
            )
        {
            return Err(VerifyError::new(
                "late-IR primitive enum fact contradicts its enum representation",
            ));
        }
        match descriptor.meta.boundary_kind {
            BoundaryKind::None => {}
            BoundaryKind::Option | BoundaryKind::Result => {
                if !matches!(
                    descriptor.kind,
                    TypeKind::Adt {
                        form: NominalForm::Enum,
                        ..
                    }
                ) {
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
                if !matches!(
                    descriptor.kind,
                    TypeKind::Adt {
                        form: NominalForm::Struct,
                        ..
                    }
                ) {
                    return Err(VerifyError::new(
                        "late-IR struct boundary kind attached to a non-struct type",
                    ));
                }
            }
            BoundaryKind::HostAny
            | BoundaryKind::JsString
            | BoundaryKind::JsArray
            | BoundaryKind::JsUint8Array
            | BoundaryKind::JsFn
            | BoundaryKind::Promise
            | BoundaryKind::TypedPromise
            | BoundaryKind::Opaque
            | BoundaryKind::JsObject
            | BoundaryKind::HostBox
            | BoundaryKind::DisposableCallback => {
                if !matches!(descriptor.kind, TypeKind::Adt { .. }) {
                    return Err(VerifyError::new(
                        "late-IR host/opaque boundary kind attached to a non-ADT type",
                    ));
                }
            }
        }
        match descriptor.meta.candidate {
            RepresentationCandidate::None
            | RepresentationCandidate::Box
            | RepresentationCandidate::Vec
            | RepresentationCandidate::String
            | RepresentationCandidate::BTreeMap => {}
            RepresentationCandidate::LinkedHashMap
            | RepresentationCandidate::IndexMap
            | RepresentationCandidate::IndexSet
            | RepresentationCandidate::MapIter => {
                if !matches!(
                    descriptor.kind,
                    TypeKind::Adt {
                        form: NominalForm::Struct,
                        ..
                    }
                ) {
                    return Err(VerifyError::new(
                        "late-IR map/iterator representation candidate attached to a non-struct type",
                    ));
                }
            }
            RepresentationCandidate::StructuralEqEnum => {
                if !matches!(
                    descriptor.kind,
                    TypeKind::Adt {
                        form: NominalForm::Enum,
                        ..
                    }
                ) {
                    return Err(VerifyError::new(
                        "late-IR StructuralEqEnum candidate attached to a non-enum type",
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::interns::StrId;

    fn descriptor(id: u128, kind: TypeKind, peeled: u128) -> TypeDescriptor {
        TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind,
            layout: LayoutFacts::default(),
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(peeled),
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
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
                bits: 32,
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
                form: NominalForm::Struct,
                variants: vec![VariantDescriptor {
                    name: StrId(0),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: TypeId(4),
                        offset: 0,
                    }],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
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
                form: NominalForm::Struct,
                variants: vec![VariantDescriptor {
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
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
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
                form: NominalForm::Struct,
                args: vec![TypeId(2)],
                variants: Vec::new(),
                niche: None,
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
}
