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
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;

use mires_runtime::rt_helper::ShimHelper;

use crate::item::JsName;
use crate::jsast::{self, Expr, Stmt};
use crate::ptr;

use super::{slot_type, LowerCx, SemanticDecline, SignatureSlot};

pub(super) use btree::{
    btree_map_clear, btree_map_contains_key, btree_map_get, btree_map_insert, btree_map_is_empty,
    btree_map_len, btree_map_new, btree_map_remove, legality_contains_key, legality_default,
    legality_get, legality_get_mut, legality_insert, legality_is_empty, legality_len, legality_new,
    legality_remove, legality_unit, legality_with_config, lower_default, lower_with_opts,
};
pub(crate) use classify::{
    collection_kind_of, collection_value_ty, deref_collection_kind, is_default_random_state,
    required_value_drop_ty, value_is_provably_non_undefined,
};
pub(crate) use collection::rewrite_collection;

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

/// Canonical collection operations lowered to JS `Map` / `Set`.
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
    GetMut,
    Insert,
    Remove,
    Reserve,
    ShrinkToFit,
    ShrinkTo,
    Drop,
}

/// Per-collection lowering policy selected by `plan::native_types`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct MapRewriteOpts {
    /// Store direct non-`undefined` values unboxed in JS `Map` instead of `[v]` slot arrays.
    /// Caller must prove `get_mut` is unreachable and `get` reference identity is unobserved.
    pub unboxed_values: bool,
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
