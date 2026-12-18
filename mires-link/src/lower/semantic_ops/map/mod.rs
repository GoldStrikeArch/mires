//! Native JS `Map` / `Set` collection emitters for `BTreeMap<K, V, Global>` (including ordered
//! `iter`, `keys`, `values`, `into_iter`, their iterator trait methods, and `clone`),
//! `std::collections::HashMap<K, V, RandomState>`, `std::collections::HashSet<T, RandomState>`,
//! and `mires_js::collections::HashMap<K, V>`.
//!
//! Direct (non-indirect) values `V` are stored inside a 1-element slot array `[v]` when `get_mut`
//! or `&V`-yielding iterators (`iter`/`values`) are reachable or `get` reference identity may be
//! observed, so `get` / `get_mut` / `iter` / `values` can return `{ $b: box, $o: 0 }` with stable
//! address identity and in-place mutability. When `get_mut` and `&V`-yielding iterators are
//! unreachable, `preserve_key` is inactive, `get` reference identity is unobserved, and `V` is
//! provably never JS `undefined`, `V` is stored directly (unboxed) in the JS `Map` with zero `[v]`
//! array allocations.
//!
//! Ordered iteration on `BTreeMap` with `&str`/`String` keys is admitted only under `js-str=bytes`
//! (`bstr && !fat_str`), where JS string code units are raw UTF-8 bytes so JS `<` matches
//! bit-exact UTF-8 lexicographical `Ord`. When `preserve_key` is active (for `OwnedString` keys
//! whose map observes keys via `iter`/`keys`/`into_iter`), every entry stores `[v, orig_k]` so key
//! identity, capacity, and overwrite key-preservation semantics match Rust `BTreeMap` exactly.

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
use crate::lower::js::ast_util::TypedArrayKind;
use crate::ptr;

use super::{slot_type, LowerCx, SemanticDecline, SignatureSlot};

pub(super) use btree::{
    btree_map_clear, btree_map_contains_key, btree_map_get, btree_map_insert, btree_map_is_empty,
    btree_map_len, btree_map_new, btree_map_remove, legality_contains_key, legality_default,
    legality_get, legality_get_mut, legality_insert, legality_is_empty, legality_len, legality_new,
    legality_remove, legality_unit, legality_with_config, lower_default, lower_with_opts,
};
pub(crate) use classify::{
    classify_entry_meta, classify_tier1_layout, collection_kind_of, collection_value_ty,
    deref_collection_kind, is_default_random_state, is_u16_ty, is_u8_ty, native_vec_string_field,
    required_value_drop_ty, required_value_drop_ty_with_rcfree, value_is_provably_non_undefined,
    BaselineStringLayout, PackedTupleSpec,
};
#[cfg(test)]
pub(crate) use collection::rewrite_collection;
pub(crate) use collection::{
    rewrite_collection_with_config, rewrite_collection_with_config_and_rcfree, rewrite_hash_aux,
    rewrite_hash_aux_with_rcfree,
};
pub(crate) use key_layout::{emit_pack_tuple, emit_unpack_tuple};
pub(crate) use ssa::try_build_ssa_op;

/// Whole-map lowering options chosen by `plan/native_types.rs` for one committed
/// `BTreeMap<K, V, Global>` family.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MapLowerConfig {
    /// Whether `js-str=bytes` (`StrRepr::Bytes`) is active, so JS `<` on strings matches
    /// bit-exact UTF-8 lexicographical `Ord`.
    pub bstr: bool,
    /// Whether `OwnedString` keys are stored alongside values as `[v, orig_k]` so `iter`,
    /// `keys`, `into_iter`, and overwrite semantics preserve the original `String` object.
    pub preserve_key: bool,
}

/// Upper bound on 32-bit `HashMap` / `HashSet` item counts whose table capacity (`items * 4 / 3 + 1`
/// rounded up to a power of two) fits within `isize::MAX`.
pub(super) const HASH_MAX_ITEMS_32: f64 = 0x2fff_ffffu32 as f64;

/// Which standard or host collection family a native JS `Map`/`Set` lowering targets.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum NativeCollectionKind {
    /// `alloc::collections::BTreeMap<K, V, Global>` -> JS `Map`.
    BTreeMap,
    /// `std::collections::HashMap<K, V, RandomState>` -> JS `Map`.
    StdHashMap,
    /// `std::collections::HashSet<T, RandomState>` -> JS `Set`.
    StdHashSet,
    /// `mires_js::collections::HashMap<K, V>` -> JS `Map` (without `MapEntry<V>` boxing).
    HostHashMap,
}

/// Canonical collection operations lowered to native JS `Map` / `Set` or Tier-1 TypedArray table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MapOp {
    New,
    WithCapacity,
    WithHasher,
    WithCapacityAndHasher,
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

/// Backing TypedArray kind for keys of a Tier-1 flat open-addressed hash table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Tier1KeyKind {
    /// `Uint32Array` (`u8`, `u16`, `u32`, `usize`, `char`, `bool`, packed integer tuple <= 32 bits).
    U32,
    /// `Int32Array` (`i8`, `i16`, `i32`, `isize`).
    I32,
    /// `Float64Array` (packed 2-tuple of integers with 33..=52 total bits, e.g. `(usize, u16)`).
    F64,
}

impl Tier1KeyKind {
    #[inline]
    pub(crate) const fn code(self) -> u8 {
        match self {
            Self::U32 => 0,
            Self::I32 => 1,
            Self::F64 => 2,
        }
    }

    #[inline]
    pub(crate) const fn find_helper(self) -> ShimHelper {
        match self {
            Self::U32 => ShimHelper::T1FindU32,
            Self::I32 => ShimHelper::T1FindI32,
            Self::F64 => ShimHelper::T1FindF64,
        }
    }

    #[inline]
    pub(crate) const fn put_helper(self) -> ShimHelper {
        match self {
            Self::U32 => ShimHelper::T1PutU32,
            Self::I32 => ShimHelper::T1PutI32,
            Self::F64 => ShimHelper::T1PutF64,
        }
    }

    #[inline]
    pub(crate) const fn del_helper(self) -> ShimHelper {
        match self {
            Self::U32 => ShimHelper::T1DelU32,
            Self::I32 => ShimHelper::T1DelI32,
            Self::F64 => ShimHelper::T1DelF64,
        }
    }
}

/// Backing value storage for a Tier-1 flat open-addressed hash table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Tier1ValKind {
    /// No value column (`HashSet` or ZST value `()`).
    None,
    /// Monomorphic numeric TypedArray column (`Uint32Array`, `Int32Array`, `Float64Array`, ...).
    Typed(TypedArrayKind),
    /// Plain JS `Array` column (for `bool`, `String`, structs, enums, `Vec`, etc.).
    JsArray,
}

impl Tier1ValKind {
    #[inline]
    pub(crate) const fn code(self) -> i8 {
        match self {
            Self::None => -1,
            Self::Typed(ta) => ta.raw_tag() as i8,
            Self::JsArray => 8,
        }
    }

    #[inline]
    pub(crate) const fn is_js_array(self) -> bool {
        matches!(self, Self::JsArray)
    }
}

/// Physical layout chosen for a Tier-1 flat TypedArray open-addressed hash table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Tier1Layout {
    pub(crate) key: Tier1KeyKind,
    pub(crate) val: Tier1ValKind,
    /// True when Rust key type is `bool` (stored as 0/1 in `Uint32Array`).
    pub(crate) key_is_bool: bool,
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
}

/// Static lowering metadata for a committed `StdHashMap::entry` item used by Phase C
/// non-escaping `entry()` scalarization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct MapEntryMeta {
    pub map_ty: TypeId,
    pub occ_variant: u32,
    pub vac_variant: u32,
    pub key_is_indirect: bool,
    pub val_is_indirect: bool,
    pub val_is_zst: bool,
    pub val_align: u64,
    pub preserve_key: bool,
    pub key_encoding: EntryKeyEncoding,
    pub tier1: Option<Tier1Layout>,
}

/// Call-site lowering metadata registered in `ReprOutcome::map_inline_ops` for committed
/// `HashMap::entry` and its `OccupiedEntry` / `VacantEntry` leaf methods.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MapInlineOp {
    Entry(MapEntryMeta),
    EntryAux { map_ty: TypeId, op: HashAuxOp },
}

/// Per-collection lowering policy selected by `plan::native_types`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct MapRewriteOpts {
    /// Store direct non-`undefined` values unboxed in JS `Map` instead of `[v]` slot arrays.
    /// Caller must prove `get_mut`/`entry`/`iter_mut`/`values_mut` are unreachable and `get`
    /// reference identity is unobserved.
    pub unboxed_values: bool,
    /// When `Some`, lower to a Tier-1 flat TypedArray open-addressed hash table instead of JS `Map`/`Set`.
    pub tier1: Option<Tier1Layout>,
    /// When `true` on Tier-2 JS `Map`/`Set`, snapshot iterators (`Array.from`) so `Iter::clone` is O(1).
    /// When `false`, use a zero-snapshot live JS iterator (`{ it: m.entries(), n: m.size }`).
    pub iter_snapshot: bool,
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

/// Extracts the JS `Map` / `Set` receiver expression and reports whether it is already a plain
/// identifier (`$native0`) or requires a slot dereference (`$native0.$b[$native0.$o]`, e.g. for
/// `&mires_js::HashMap` which is direct/transparent).
pub(super) fn receiver_access(cx: &LowerCx<'_>) -> Result<(Expr, bool), SemanticDecline> {
    let arg0_ty = slot_type(cx.sig, SignatureSlot::Argument(0))?;
    if crate::lower::js::value::is_slot(cx.table, arg0_ty) {
        Ok((ptr::slot_element(jsast::id("$native0")), false))
    } else {
        Ok((receiver(), true))
    }
}
