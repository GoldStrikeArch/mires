//! Mutable or identity-observable borrows need a stable slot. Storing a value
//! directly also requires ruling out JS `undefined`, which signals a missing key.
//!
//! Replacing an equal key in a Rust `BTreeMap` retains the original key. Keep
//! the owned key alongside the value when iteration can expose it.

mod btree;
mod classify;
mod collection;
mod key_layout;
mod ssa;
#[cfg(test)]
mod tests;
mod tier1;

use std::collections::BTreeSet;

use mires_runtime::rt_helper::ShimHelper;

use crate::item::JsName;
use crate::jir::types::TypeId;
use crate::jsast::{self, Expr, Stmt};
use crate::ptr;

pub(crate) use mires_jir_ssa::repr::{Tier1KeyKind, Tier1Layout, Tier1ValKind, TypedArrayKind};

use super::{slot_type, LowerCx, SemanticDecline, SignatureSlot};

pub(super) use btree::{
    btree_map_clear, btree_map_contains_key, btree_map_get, btree_map_insert, btree_map_is_empty,
    btree_map_len, btree_map_new, btree_map_remove, legality_contains_key, legality_default,
    legality_get, legality_get_mut, legality_insert, legality_is_empty, legality_len, legality_new,
    legality_remove, legality_unit, legality_with_config, lower_default, lower_with_value_mode,
};
#[cfg(test)]
pub(crate) use classify::{classify_entry_meta, classify_tier1_layout};
pub(crate) use classify::{
    classify_entry_meta_with_proofs, classify_newtype_key_shape, classify_shallow_copy_plan,
    classify_tier1_i64_layout, classify_tier1_layout_with_proofs, collection_kind_of,
    collection_value_ty, deref_collection_kind, drop_glue_collection_kind_of,
    entry_unboxed_scalarization_supported, get_mut_unboxed_ssa_supported, is_default_random_state,
    is_fieldless_structural_eq_enum, is_str_pair_key_map, is_u16_ty, is_u8_ty,
    key_ty_is_adaptive_str, native_vec_string_field, native_vec_string_field_with_ty,
    required_value_drop_ty_with_rcfree, ty_is_obj_id_raw_ptr_eligible,
    ty_is_simple_tagged_enum_key, val_ty_supports_unboxed_mut_ref,
    value_is_provably_non_undefined_with_indirect, BaselineStringLayout, PackedTupleSpec,
};
pub(crate) use collection::{
    emit_adaptive_promote_stmts, rewrite_collection_with_proofs, rewrite_hash_aux_with_proofs,
};
#[cfg(test)]
pub(crate) use collection::{rewrite_collection, rewrite_collection_with_config, rewrite_hash_aux};
pub(crate) use key_layout::{emit_pack_tuple, emit_unpack_tuple, emit_unwrap_slot_to_obj};
pub(crate) use ssa::{try_build_ssa_op, try_build_ssa_op_with_proofs};

/// Structural layout for a single-non-ZST-field newtype struct key `K` whose `PartialEq` and
/// `Hash` impls have been proven pure exact-forwarding to its inner supported leaf key.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct NewtypeKeyLayout {
    /// Unpeeled newtype struct `TypeId`.
    pub outer_ty: TypeId,
    /// Inner leaf key `TypeId` (`bool`/`char`/`u8..u64`/`i8..i64`/`String`/`&str`).
    pub inner_ty: TypeId,
    /// `None` when `outer_ty` is transparent-erased (`js.transparent.is_some()`), so its JS
    /// value IS the inner leaf value directly; `Some(prop)` when `outer_ty` is a non-transparent
    /// indirect JS object `{ [prop]: inner_val }`.
    pub wrapper_prop: Option<String>,
}

/// Structural plan for cloning a pure drop-free, `Freeze`, `Copy` indirect value `V` without
/// calling `<V as Clone>::clone` (only installed after `plan::native_types` proves `Map::clone`'s
/// MIR performs a bitwise copy of `V`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ShallowCopyPlan {
    /// Immutable direct JS primitive leaf (inside a composite struct/tuple).
    Leaf,
    /// Named JS object struct `{ f0: clone(v.f0), ... }` (all keys non-`__proto__`, no 64-bit
    /// fields that `smi_fields` could split).
    Struct(Vec<(ShallowFieldKey, ShallowCopyPlan)>),
    /// Flat JS object struct whose own enumerable properties are all immutable JS primitives
    /// (including `i64`/`u64` that `smi_fields` may split into `f$lo`/`f$hi`), zero nested
    /// indirect aggregates, zero `__proto__` keys -> `Object.assign({}, v)`.
    FlatObjectAssign,
    /// Fixed array `[T; N]` or positional tuple whose elements are all immutable JS primitives
    /// (identical across plain `Array`, `TypedArray`, and `i64_pair` flat `Int32Array`) ->
    /// `v.slice()`.
    ArraySlice,
    /// Positional JS array tuple `[clone(v[0]), clone(v[1]), ...]` with at least one nested
    /// indirect `Copy` element.
    Tuple(Vec<ShallowCopyPlan>),
    /// `NullNiche` 2-variant enum (`null` or indirect `Copy` payload) -> `v === null ? null : clone(v)`.
    NullNiche(Box<ShallowCopyPlan>),
}

/// Property key for one field of [`ShallowCopyPlan::Struct`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ShallowFieldKey {
    Name(String),
    Index(u32),
}

/// How `MapOp::Clone` clones values `V` when `classify_clone_val`'s built-in `Zst` / `DirectCopy`
/// / `NativeString` fast paths do not apply.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ValueClonePlan {
    /// Direct call to resolved live `<V as Clone>::clone(&V) -> V` (never a pruned native hook).
    CallFn {
        fn_name: JsName,
        val_is_indirect: bool,
    },
    /// Inline universal `NativeRc` (`Rc<T>` / `Arc<T>`) refcount increment when rustc inlined
    /// `Rc::clone` down to `mires_rc_clone` inside `Map::clone`.
    NativeRc {
        val_is_indirect: bool,
        ptr_field: String,
        is_fat: bool,
    },
    /// Inline `rcfree` zero-refcount clone installed after `plan::rc_cell` commits `V`.
    RcFree { rc_direct: bool },
    /// Inline `rc_counted` refcount increment installed after `plan::rc_cell` commits `V`.
    RcCounted { rc_direct: bool },
    /// Inline pure structural shallow copy for a proven bitwise-`Copy` indirect value `V`
    /// (zero drop, `Freeze`, zero custom `Clone`, zero `UnsafeCell`).
    ShallowCopy(ShallowCopyPlan),
}

/// Provenance-backed canonical JS object-identity key mode for `StdHashMap<*const T, V>` /
/// `StdHashSet<*const T>` (and `*mut T`) when `T` is a sized, non-ZST, indirect JS object.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ObjIdRawPtrMode {
    /// Every key originates strictly from `NativeRc::as_ptr` (`cell.$v` bare JS object): key JS
    /// `Map`/`Set` directly on `p` with zero `__rt.addr` and zero branch.
    DirectObj,
    /// Keys originate from `NativeRc::as_ptr` and/or immutable `std::ptr::from_ref(&T)` on
    /// slot-stable `T`: unwrap `{ $b, $o }` slots via own-property `$b` check to the canonical
    /// JS object with zero `__rt.addr` and zero `FinalizationRegistry`.
    UnwrapSlotToObj,
}

/// Entry-count threshold at which [`MapStorage::AdaptiveStrMap`] promotes from JS `Map`/`Set`
/// (`size < 32`) to a pre-dictionary-mode null-prototype object (`Object.create(null)`).
pub(crate) const ADAPTIVE_STR_PROMOTE_THRESHOLD: f64 = 32.0;

/// Single source of truth determining whether a typed SSA [`mires_jir_ssa::repr::NativeMapMeta`]
/// uses [`MapStorage::AdaptiveStrMap`] (`{ m, d, size }`) rather than bare JS `Map`.
///
/// String-keyed `StdHashSet` stays on pure JS `Set` (never promoted to `Object.create(null)`
/// dict mode): `Set.prototype.has` hashes V8 `SlicedString`s directly without forcing
/// `String::Internalize` into V8's global string table.
#[inline]
pub(crate) fn is_adaptive_str_map_meta(
    table: &crate::jir::types::TypeTable,
    interns: &crate::jir::interns::Interns,
    meta: mires_jir_ssa::repr::NativeMapMeta,
) -> bool {
    if !matches!(
        classify::collection_kind_of(table, meta.map_ty),
        Some((NativeCollectionKind::StdHashMap, _))
    ) || !matches!(
        meta.storage,
        mires_jir_ssa::repr::NativeMapStorage::JsMap {
            is_btree_str: false,
            ..
        }
    ) {
        return false;
    }
    if meta.preserve_key()
        && table.get(table.peeled(meta.key_ty)).is_some_and(|d| {
            matches!(
                d.candidate(),
                crate::jir::types::RepresentationCandidate::Rc
                    | crate::jir::types::RepresentationCandidate::Arc
            )
        })
    {
        return false;
    }
    key_ty_is_adaptive_str(table, interns, meta.key_ty)
}

/// Whole-program proofs computed by `plan::native_types::audit` that unlock pure custom
/// `BuildHasher`s, derived-`Eq`/`Hash` newtype keys, non-trivial `V: Clone`, and object-identity
/// raw-pointer keys without weakening `classify.rs`'s fail-closed defaults.
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent orthogonal proof facts audited by plan::native_types::audit"
)]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct MapProofs {
    /// `true` when `plan::native_types::audit` proved that a custom non-`RandomState` hasher `S`
    /// is `!needs_drop()`, deeply immutable, never observed via `map.hasher()`, and every
    /// reachable `BuildHasher`/`Hasher`/`Default`/`Clone` call for this map is pure,
    /// non-panicking, and terminating.
    pub pure_custom_hasher: bool,
    /// Present when `plan::native_types::audit` proved that a newtype struct key `K` has pure
    /// exact-forwarding `PartialEq`/`Hash` (and `Borrow` when `Q != K`) to its inner leaf key.
    pub newtype_key: Option<NewtypeKeyLayout>,
    /// Present when `plan::native_types` resolved how to clone non-trivial `V: Clone` values for
    /// `MapOp::Clone` (e.g. `Rc<Element>`, `Vec<T>`, structs).
    pub value_clone: Option<ValueClonePlan>,
    /// Present when `plan::native_types::audit` proved that every key passed to a thin
    /// raw-pointer-keyed `StdHashMap`/`StdHashSet` has canonical JS object identity.
    pub obj_id_raw_ptr: Option<ObjIdRawPtrMode>,
    /// `true` when `OwnedString` keys stored in a `NativeString` `StdHashSet` (JS `Set<string>`)
    /// have unobserved `String::capacity` (and unobserved `&String` pointer identity when `SetIter`
    /// is live), allowing `SetIntoIter`/`SetIter` to decode JS strings directly as `{ s: k, cap: k.length }`.
    pub string_key_cap_unobserved: bool,
    /// `true` when every reachable `BTreeMap::Values::{next, next_back}` result for this map is
    /// proven to be dereferenced immediately before any call/effect or loop back-edge (and the
    /// iterator is never aliased or exported), allowing a single reusable per-iterator `$s` slot
    /// object for direct values instead of allocating `{ $b, $o }` on every `.next()` step.
    pub btree_values_reuse_slot: bool,
    /// `true` when every reachable Tier-2 `HashMap`/`HostHashMap` `Values::next` call site uses an
    /// unaliased local iterator cell whose yielded `&V` is proven identity-free and never read
    /// after any subsequent `.next()` or store to that iterator cell, allowing a single reusable
    /// per-iterator `$s` slot object for direct non-ZST values (zero `{ $b, $o }` / `[v]` per step).
    pub tier2_values_reuse_slot: bool,
}

/// Whole-map lowering options chosen by `plan/native_types.rs` for one committed
/// `BTreeMap<K, V, Global>` / `HashMap` / `HashSet` family.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MapLowerConfig {
    /// Wire representation of `&str` / string keys (`StrWireRepr::Bytes` preserves UTF-8 byte
    /// ordering for ordered `BTreeMap` string iteration; `FatSlice` and `HostUtf16` do not).
    pub str_repr: crate::lower::StrWireRepr,
    /// Whether `OwnedString` keys are stored alongside values as `[v, orig_k]` so `iter`,
    /// `keys`, `into_iter`, and overwrite semantics preserve the original `String` object.
    pub preserve_key: bool,
}

/// Upper bound on 32-bit `HashMap` / `HashSet` item counts whose table capacity (`items * 4 / 3 + 1`
/// rounded up to a power of two) fits within `isize::MAX`.
pub(super) const HASH_MAX_ITEMS_32: f64 = 0x2fff_ffffu32 as f64;

/// Which standard or host collection family a committed native representation targets.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum NativeCollectionKind {
    /// `alloc::collections::BTreeMap<K, V, Global>` -> JS `Map`.
    BTreeMap,
    /// `std::collections::HashMap<K, V, RandomState>` -> JS `Map`.
    StdHashMap,
    /// `std::collections::HashSet<T, RandomState>` -> JS `Set`.
    StdHashSet,
    /// Host map with direct values instead of `MapEntry<V>` wrappers.
    HostHashMap,
}

/// Canonical collection operations lowered to native JS `Map` / `Set` or Tier-1 TypedArray table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MapOp {
    New,
    WithCapacity,
    WithHasher,
    WithCapacityAndHasher,
    FromIter,
    Clone,
    Len,
    IsEmpty,
    Clear,
    ContainsKey,
    Get,
    GetKeyValue,
    GetMut,
    Insert,
    Remove,
    RemoveEntry,
    Entry,
    Iter,
    IterMut,
    Keys,
    Values,
    ValuesMut,
    IntoIter,
    IntoKeys,
    IntoValues,
    Reserve,
    ShrinkToFit,
    ShrinkTo,
    Drop,
}

/// Which iterator family an auxiliary hash/host iterator belongs to.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum HashIterFamily {
    MapIter,
    MapIterMut,
    MapKeys,
    MapValues,
    MapValuesMut,
    MapIntoIter,
    MapIntoKeys,
    MapIntoValues,
    SetIter,
    SetIntoIter,
    HostIter,
    HostIterMut,
    HostKeys,
}

impl HashIterFamily {
    pub(crate) const ALL_MASK: u16 = (1u16 << 13) - 1;

    #[inline]
    pub(crate) const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    #[inline]
    pub(crate) const fn for_map_op(kind: NativeCollectionKind, op: MapOp) -> Option<Self> {
        match (kind, op) {
            (NativeCollectionKind::StdHashMap, MapOp::Iter) => Some(Self::MapIter),
            (NativeCollectionKind::StdHashMap, MapOp::IterMut) => Some(Self::MapIterMut),
            (NativeCollectionKind::StdHashMap, MapOp::Keys) => Some(Self::MapKeys),
            (NativeCollectionKind::StdHashMap, MapOp::Values) => Some(Self::MapValues),
            (NativeCollectionKind::StdHashMap, MapOp::ValuesMut) => Some(Self::MapValuesMut),
            (NativeCollectionKind::StdHashMap, MapOp::IntoIter) => Some(Self::MapIntoIter),
            (NativeCollectionKind::StdHashMap, MapOp::IntoKeys) => Some(Self::MapIntoKeys),
            (NativeCollectionKind::StdHashMap, MapOp::IntoValues) => Some(Self::MapIntoValues),
            (NativeCollectionKind::StdHashSet, MapOp::Iter) => Some(Self::SetIter),
            (NativeCollectionKind::StdHashSet, MapOp::IntoIter) => Some(Self::SetIntoIter),
            (NativeCollectionKind::HostHashMap, MapOp::Iter) => Some(Self::HostIter),
            (NativeCollectionKind::HostHashMap, MapOp::IterMut) => Some(Self::HostIterMut),
            (NativeCollectionKind::HostHashMap, MapOp::Keys) => Some(Self::HostKeys),
            (NativeCollectionKind::HostHashMap, MapOp::Values) => Some(Self::MapValues),
            (NativeCollectionKind::HostHashMap, MapOp::ValuesMut) => Some(Self::MapValuesMut),
            (NativeCollectionKind::HostHashMap, MapOp::IntoIter) => Some(Self::MapIntoIter),
            _ => None,
        }
    }
}

/// Operations on auxiliary `HashMap` / `HashSet` / `HostHashMap` `Entry` and iterator types.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HashAuxOp {
    OccupiedKey,
    OccupiedGet,
    OccupiedGetMut,
    OccupiedIntoMut,
    OccupiedInsert,
    OccupiedRemove,
    OccupiedRemoveEntry,
    VacantKey,
    VacantIntoKey,
    VacantInsert,
    VacantInsertEntry,
    VacantDrop,
    IterNext(HashIterFamily),
    IterSizeHint(HashIterFamily),
    IterLen(HashIterFamily),
    IterClone(HashIterFamily),
    IterDefault(HashIterFamily),
    IterDrop(HashIterFamily),
}

/// Returns the Tier-1 flat-table lookup runtime helper for `key`.
#[inline]
pub(crate) const fn tier1_find_helper(key: Tier1KeyKind) -> ShimHelper {
    match key {
        Tier1KeyKind::U32 => ShimHelper::T1FindU32,
        Tier1KeyKind::I32 => ShimHelper::T1FindI32,
        Tier1KeyKind::F64 => ShimHelper::T1FindF64,
    }
}

/// Returns the Tier-1 flat-table insert runtime helper for `key`.
#[inline]
pub(crate) const fn tier1_put_helper(key: Tier1KeyKind) -> ShimHelper {
    match key {
        Tier1KeyKind::U32 => ShimHelper::T1PutU32,
        Tier1KeyKind::I32 => ShimHelper::T1PutI32,
        Tier1KeyKind::F64 => ShimHelper::T1PutF64,
    }
}

/// Returns the Tier-1 flat-table delete runtime helper for `key`.
#[inline]
pub(crate) const fn tier1_del_helper(key: Tier1KeyKind) -> ShimHelper {
    match key {
        Tier1KeyKind::U32 => ShimHelper::T1DelU32,
        Tier1KeyKind::I32 => ShimHelper::T1DelI32,
        Tier1KeyKind::F64 => ShimHelper::T1DelF64,
    }
}

/// Extension helpers mapping [`Tier1KeyKind`] to its `runtime/shim.js` probe/put/del helpers.
pub(crate) trait Tier1KeyHelpers {
    fn find_helper(self) -> ShimHelper;
    fn put_helper(self) -> ShimHelper;
    fn del_helper(self) -> ShimHelper;
}

impl Tier1KeyHelpers for Tier1KeyKind {
    #[inline]
    fn find_helper(self) -> ShimHelper {
        tier1_find_helper(self)
    }

    #[inline]
    fn put_helper(self) -> ShimHelper {
        tier1_put_helper(self)
    }

    #[inline]
    fn del_helper(self) -> ShimHelper {
        tier1_del_helper(self)
    }
}

/// Key-encoding strategy for Phase C scalarized non-escaping `HashMap::entry` calls.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum EntryKeyEncoding {
    /// Direct primitive integer, `char`, `bool`, or non-fat `&str`.
    Direct { is_bool: bool },
    /// Bijectively packed 2-tuple of scalar integers/`char`/`bool` (`<= 52` bits).
    PackedTuple(PackedTupleSpec),
    /// Native `{ s, cap }` `String`.
    NativeString,
    /// Native `{ buf, len }` `Vec<u16>` backed by `Uint16Array`.
    NativeVecU16,
    /// Native `{ buf, len }` `Vec<u16>` backed by a JS string (`Utf16StrPlan`).
    NativeUtf16StrVec,
    /// Native `{ buf, len }` `Vec<u8>`.
    NativeVecU8,
    /// Borrowed `&[u16]` fat slice.
    U16SliceRef,
    /// Borrowed `&[u8]` fat slice.
    U8SliceRef,
    /// Proven canonical JS object-identity thin raw pointer that may arrive as a `{ $b, $o }` slot.
    ObjIdUnwrapSlot,
}

/// Representation of a map value stored in a scalarized `StdHashMap::entry` slot.
///
/// Replaces `(val_is_indirect, val_is_zst, val_align)` so ZST values cannot simultaneously be
/// marked indirect and alignment is carried only when needed for dangling ZST references.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum EntryValLayout {
    Zst {
        align: u64,
    },
    /// Direct value stored inside a 1-element `[v]` mutable box in Tier-2 JS `Map`/`AdaptiveStrMap`
    /// or inside a flat TypedArray/JS array slot in Tier-1.
    Direct,
    /// Direct non-`undefined` value stored unboxed (no `[v]` wrapper) in Tier-2 JS `Map` or
    /// `AdaptiveStrMap`. Phase C scalarizes reads/writes directly through the local `$esN` scalar
    /// and `$emN` map writeback without ever creating an `Object.defineProperty` accessor object.
    UnboxedDirect,
    Indirect,
}

impl EntryValLayout {
    #[inline]
    pub(crate) const fn is_zst(self) -> bool {
        matches!(self, Self::Zst { .. })
    }

    #[inline]
    pub(crate) const fn is_indirect(self) -> bool {
        matches!(self, Self::Indirect)
    }

    #[inline]
    pub(crate) const fn is_unboxed_direct(self) -> bool {
        matches!(self, Self::UnboxedDirect)
    }
}

/// Static lowering metadata for a committed `StdHashMap::entry` item used by Phase C
/// non-escaping `entry()` scalarization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct MapEntryMeta {
    pub map_ty: TypeId,
    pub occ_variant: u32,
    pub vac_variant: u32,
    pub key_is_indirect: bool,
    pub val_layout: EntryValLayout,
    pub preserve_key: bool,
    pub key_encoding: EntryKeyEncoding,
    pub tier1: Option<Tier1Layout>,
    pub adaptive_str: bool,
}

/// Metadata for a committed Tier-1 `HashMap`/`HashSet` iterator `Iterator::next` method eligible
/// for zero-allocation non-escaping scalarization in Phase C (`lower/js/map_entry.rs`).
///
/// Only constructed for direct, non-ZST, non-bool-coerced scalar values (bool keys use
/// `layout.key_is_bool`, while bool values are stored natively as JS booleans in `Tier1ValKind::JsArray`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Tier1IterNextMeta {
    pub map_ty: TypeId,
    pub family: HashIterFamily,
    pub layout: Tier1Layout,
}

/// Call-site lowering metadata registered in `ReprOutcome::map_inline_ops` for committed
/// `HashMap::entry` / `OccupiedEntry` / `VacantEntry` methods, non-escaping Tier-1 iterator
/// `next()` calls, and verified pure fieldwise transparent-newtype `Clone::clone` wrappers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MapInlineOp {
    Entry(MapEntryMeta),
    EntryAux { map_ty: TypeId, op: HashAuxOp },
    Tier1IterNext(Tier1IterNextMeta),
    PureTransparentClone { outer_ty: TypeId, inner_ty: TypeId },
}

/// Value boxing mode for a Tier-2 native JS `Map` (`new Map()`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum JsMapValueMode {
    /// Store direct values in `[v]` slot arrays so `&mut V`, `entry`, `undefined`-like values,
    /// reference identity, and `preserve_key` remain sound.
    #[default]
    BoxedSlot,
    /// Store direct non-`undefined` values unboxed in JS `Map` without `[v]` wrapper arrays.
    /// Caller must prove `get_mut`/`entry`/`iter_mut`/`values_mut` are unreachable and `get`
    /// reference identity is unobserved.
    UnboxedDirect,
}

impl JsMapValueMode {
    #[inline]
    pub const fn is_unboxed(self) -> bool {
        matches!(self, Self::UnboxedDirect)
    }
}

/// Iterator cursor strategy for a Tier-2 native JS `Map`/`Set`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum JsMapIterMode {
    /// Zero-snapshot live JS iterator (`{ it: m.entries(), n: m.size }`) for every iterator family.
    #[default]
    Live,
    /// Snapshot entries (`Array.from`) for every iterator family so `Iter::clone` is O(1).
    Snapshot,
    /// Per-[`HashIterFamily`] bitmask of families that require snapshot `{ a, i }` arrays; all
    /// other iterator families on the same map remain live zero-`Array.from` cursors.
    PerFamily(u16),
}

impl JsMapIterMode {
    #[inline]
    pub const fn is_snapshot(self) -> bool {
        !matches!(self, Self::Live)
    }

    #[inline]
    pub const fn snapshot_mask(self) -> u16 {
        match self {
            Self::Live => 0,
            Self::Snapshot => HashIterFamily::ALL_MASK,
            Self::PerFamily(mask) => mask & HashIterFamily::ALL_MASK,
        }
    }

    #[inline]
    pub(crate) const fn is_snapshot_for(self, family: HashIterFamily) -> bool {
        (self.snapshot_mask() & family.bit()) != 0
    }

    #[inline]
    pub(crate) const fn is_snapshot_for_op(self, kind: NativeCollectionKind, op: MapOp) -> bool {
        match HashIterFamily::for_map_op(kind, op) {
            Some(family) => self.is_snapshot_for(family),
            None => self.is_snapshot(),
        }
    }

    #[inline]
    pub const fn requires_more_snapshots_than(self, prev: Self) -> bool {
        (self.snapshot_mask() & !prev.snapshot_mask()) != 0
    }
}

/// Physical backing storage chosen by `plan::native_types` for one committed native collection.
///
/// Encodes valid storage combinations exhaustively so impossible states (such as Tier-1 with
/// unboxed JS-Map values or snapshot JS-Map iterators) are unrepresentable at compile time.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MapStorage {
    /// Tier-2 native JS `Map` / `Set`.
    JsMap {
        values: JsMapValueMode,
        iter: JsMapIterMode,
    },
    /// Tier-1 flat TypedArray open-addressed hash table (`{ c, k, v, m, size, tomb, s }`).
    Tier1(Tier1Layout),
    /// Tier-1 flat split `(lo, hi)` `Uint32Array`×2 open-addressed hash table for `u64`/`i64` keys
    /// (`{ c, kl, kh, v, m, size, tomb, s }`, never `BigUint64Array`).
    Tier1I64 { val: Tier1ValKind, signed: bool },
    /// 2-level nested JS `Map<string, Map<string, V>>` (or `Map<string, Set<string>>` for sets)
    /// for `(String, String)` / `(&str, &str)` tuple keys (`{ m: new Map(), size: 0 }`).
    NestedStrMap {
        values: JsMapValueMode,
        iter: JsMapIterMode,
    },
    /// Adaptive string-keyed `StdHashMap` / `StdHashSet`: `{ m: new Map()/Set(), d: null, size: 0 }`
    /// below [`ADAPTIVE_STR_PROMOTE_THRESHOLD`] entries, promoting to a pre-dictionary-mode
    /// `Object.create(null)` (`d._ = 1; delete d._`) at `size >= 32`.
    AdaptiveStrMap {
        values: JsMapValueMode,
        iter: JsMapIterMode,
    },
}

impl Default for MapStorage {
    fn default() -> Self {
        Self::JsMap {
            values: JsMapValueMode::BoxedSlot,
            iter: JsMapIterMode::Live,
        }
    }
}

impl MapStorage {
    #[inline]
    pub(crate) const fn tier1_layout(self) -> Option<Tier1Layout> {
        match self {
            Self::Tier1(layout) => Some(layout),
            Self::JsMap { .. }
            | Self::Tier1I64 { .. }
            | Self::NestedStrMap { .. }
            | Self::AdaptiveStrMap { .. } => None,
        }
    }

    #[inline]
    pub(crate) const fn js_map_value_mode(self) -> JsMapValueMode {
        match self {
            Self::JsMap { values, .. }
            | Self::NestedStrMap { values, .. }
            | Self::AdaptiveStrMap { values, .. } => values,
            Self::Tier1(_) | Self::Tier1I64 { .. } => JsMapValueMode::BoxedSlot,
        }
    }

    #[inline]
    pub(crate) const fn is_unboxed_js_map(self) -> bool {
        matches!(
            self,
            Self::JsMap {
                values: JsMapValueMode::UnboxedDirect,
                ..
            } | Self::NestedStrMap {
                values: JsMapValueMode::UnboxedDirect,
                ..
            } | Self::AdaptiveStrMap {
                values: JsMapValueMode::UnboxedDirect,
                ..
            }
        )
    }

    #[inline]
    pub(crate) const fn is_adaptive_str(self) -> bool {
        matches!(self, Self::AdaptiveStrMap { .. })
    }
}

/// Replacement body produced for a native JS `Map` / `Set` method.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CollectionRewrite {
    pub parameters: Vec<String>,
    pub statements: Vec<Stmt>,
    pub runtime_helpers: BTreeSet<ShimHelper>,
    pub item_references: BTreeSet<JsName>,
}

pub(super) fn emit_rt_call(
    helpers: &mut BTreeSet<ShimHelper>,
    helper: ShimHelper,
    args: Vec<Expr>,
) -> Expr {
    helpers.insert(helper);
    jsast::rt_call(helper.name(), args)
}

pub(super) fn receiver() -> Expr {
    jsast::id("$native0")
}

/// The boolean is true when the receiver is already a plain identifier.
pub(super) fn receiver_access(cx: &LowerCx<'_>) -> Result<(Expr, bool), SemanticDecline> {
    let arg0_ty = slot_type(cx.sig, SignatureSlot::Argument(0))?;
    if crate::lower::js::value::is_slot(cx.table, arg0_ty) {
        Ok((ptr::slot_element(jsast::id("$native0")), false))
    } else {
        Ok((receiver(), true))
    }
}
