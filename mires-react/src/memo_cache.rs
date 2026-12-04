//! React 19 `react/compiler-runtime` (`c(N)` / `useMemoCache`) runtime support with
//! autoref-dispatched dependency key extraction ([`MemoDep`] / [`MemoDepProbe`]) and cached slot
//! storage ([`MemoSlot`] / [`MemoSlotProbe`] / [`MemoEvalProbe`]).

use alloc::string::String;
use core::marker::PhantomData;

use mires::{js_bindings, HostBox, HostHandle, JsObject, JsString, JsValue};

use crate::element::{Component, Element, ReactNode};
use crate::events::Callback;
use crate::hooks::{Context, Memo, NodeRef, Ref, State, StateSetter};

js_bindings! {
    module = "react/compiler-runtime";

    #[js(call = "c")]
    fn raw_use_memo_cache(size: u32) -> JsValue;
}

js_bindings! {
    #[js(call = "Symbol.for", global)]
    fn symbol_for(key: &str) -> JsValue;

    #[js(new = "Map", global)]
    fn js_map_new() -> JsValue;

    #[js(get = "size")]
    fn js_map_size(map: JsValue) -> u32;

    #[js(method = "get")]
    fn js_map_get(map: JsValue, key: JsValue) -> JsValue;

    #[js(method = "set")]
    fn js_map_set(map: JsValue, key: JsValue, val: JsValue) -> JsValue;

    #[js(method = "clear")]
    fn js_map_clear(map: JsValue);
}

/// Returns React 19's `Symbol.for("react.memo_cache_sentinel")`, cached once per module via
/// `mires::js_once` without `Expr::Raw`.
#[inline(always)]
#[must_use]
pub fn memo_sentinel() -> JsValue {
    mires::js_once(|| symbol_for("react.memo_cache_sentinel"))
}

/// Wrapper around the slot array returned by `react/compiler-runtime`'s `c(size)` (`useMemoCache`).
#[derive(Clone, Copy)]
pub struct MemoCache(JsValue);

impl MemoCache {
    /// Allocates or retrieves the `size`-slot React memo cache array for the current component.
    #[inline(always)]
    #[must_use]
    pub fn new(size: u32) -> Self {
        Self(raw_use_memo_cache(size))
    }

    /// Reads `$[slot]`.
    #[inline(always)]
    #[must_use]
    pub fn get(&self, slot: u32) -> JsValue {
        mires::js_slot_get(self.0, slot)
    }

    /// Writes `$[slot] = val`.
    #[inline(always)]
    pub fn set(&self, slot: u32, val: JsValue) {
        mires::js_slot_set(self.0, slot, val);
    }

    /// Returns `true` when `$[slot] === Symbol.for("react.memo_cache_sentinel")`.
    #[inline(always)]
    #[must_use]
    pub fn is_sentinel(&self, slot: u32) -> bool {
        self.get(slot).strictly_equals(memo_sentinel())
    }

    /// Returns `true` when `$[slot] !== next`.
    #[inline(always)]
    #[must_use]
    pub fn dep_changed(&self, slot: u32, next: JsValue) -> bool {
        !self.get(slot).strictly_equals(next)
    }

    /// Returns `true` when `next` is `None` (untracked type) or `$[slot] !== next`.
    #[inline(always)]
    #[must_use]
    pub fn dep_key_changed(&self, slot: u32, next: Option<JsValue>) -> bool {
        match next {
            Some(val) => self.dep_changed(slot, val),
            None => true,
        }
    }

    /// Writes `$[slot] = val` when `next` is `Some(val)`.
    #[inline(always)]
    pub fn set_dep_key(&self, slot: u32, next: Option<JsValue>) {
        if let Some(val) = next {
            self.set(slot, val);
        }
    }

    /// Reads a cached [`Element`] directly from `$[slot]` without `HostBox` boxing.
    #[inline(always)]
    #[must_use]
    pub fn get_element(&self, slot: u32) -> Element {
        Element::from_value_unchecked(self.get(slot))
    }

    /// Stores an [`Element`] directly into `$[slot]` without `HostBox` boxing.
    #[inline(always)]
    pub fn set_element(&self, slot: u32, el: Element) {
        self.set(slot, el.as_value());
    }

    /// Reads a cached [`Callback<T>`] directly from `$[slot]` without double boxing.
    #[inline(always)]
    #[must_use]
    pub fn get_callback<T: 'static>(&self, slot: u32) -> Callback<T> {
        Callback::from_raw_value(self.get(slot))
    }

    /// Stores a [`Callback<T>`] handle directly into `$[slot]` without double boxing.
    #[inline(always)]
    pub fn set_callback<T: 'static>(&self, slot: u32, cb: &Callback<T>) {
        self.set(slot, cb.dep_value());
    }

    /// Returns the raw underlying JS slot array value.
    #[inline(always)]
    #[must_use]
    pub fn as_value(&self) -> JsValue {
        self.0
    }
}

/// Parent-owned double-buffered keyed element cache (`{ p: Map, n: Map }`) stored in a single
/// [`MemoCache`] slot for flattened pure hook-free components rendered in keyed lists.
///
/// Swapping `p` and `n` after each render automatically evicts unmounted keys on the next render
/// (preventing unbounded memory growth) while preserving O(1) hits across re-sorts and cursor
/// moves and short-circuiting initial mounts via `p.size === 0`.
#[derive(Clone, Copy)]
pub struct KeyedCache(JsValue);

impl KeyedCache {
    /// Loads (or lazily allocates) the `KeyedCache` stored at `$[slot]`.
    #[inline(always)]
    #[must_use]
    pub fn from_slot(cache: MemoCache, slot: u32) -> Self {
        let raw = cache.get(slot);
        if raw.strictly_equals(memo_sentinel()) {
            let fresh = Self::new_detached();
            cache.set(slot, fresh.0);
            fresh
        } else {
            Self(raw)
        }
    }

    /// Allocates a standalone double-buffered `KeyedCache` (used for nested child caches inside a
    /// flattened component's cache entry).
    #[inline(always)]
    #[must_use]
    pub fn new_detached() -> Self {
        Self(mires::js_obj2("p", js_map_new(), "n", js_map_new()).as_value())
    }

    /// Ensures the staging `next` map is empty before iterating a keyed list.
    #[inline(always)]
    pub fn begin_list(&self) {
        let next = mires::js_prop_get(self.0, "n");
        if js_map_size(next) != 0 {
            js_map_clear(next);
        }
    }

    /// Promotes `next` to `prev` and clears the old `prev` map so unmounted keys are reclaimed.
    #[inline(always)]
    pub fn finish_list(&self) {
        let old_prev = mires::js_prop_get(self.0, "p");
        let next = mires::js_prop_get(self.0, "n");
        mires::js_prop_set(self.0, "p", next);
        if js_map_size(old_prev) != 0 {
            js_map_clear(old_prev);
        }
        mires::js_prop_set(self.0, "n", old_prev);
    }

    /// Looks up the previous render's cached entry for `key`, returning `undefined` immediately on
    /// initial mount (`p.size === 0`).
    #[inline(always)]
    #[must_use]
    pub fn get_prev(&self, key: JsValue) -> JsValue {
        let prev = mires::js_prop_get(self.0, "p");
        if js_map_size(prev) == 0 {
            JsValue::undefined()
        } else {
            js_map_get(prev, key)
        }
    }

    /// Stores `entry` in the active render's `next` map under `key`.
    #[inline(always)]
    pub fn put_next(&self, key: JsValue, entry: JsValue) {
        let next = mires::js_prop_get(self.0, "n");
        let _ = js_map_set(next, key, entry);
    }

    /// Extracts the cached [`Element`] at slot `0` of a cache entry array.
    #[inline(always)]
    #[must_use]
    pub fn entry_element(entry: JsValue) -> Element {
        Element::from_value_unchecked(mires::js_slot_get(entry, 0))
    }

    /// Checks whether `entry[slot] === next_dep`, returning `false` when `next_dep` is `None`.
    #[inline(always)]
    #[must_use]
    pub fn entry_dep_eq(entry: JsValue, slot: u32, next_dep: Option<JsValue>) -> bool {
        match next_dep {
            Some(val) => mires::js_slot_get(entry, slot).strictly_equals(val),
            None => false,
        }
    }

    /// Reuses an existing child [`KeyedCache`] stored in `prev_entry[1][sub_idx]` (when present),
    /// or allocates a fresh detached [`KeyedCache`].
    #[inline(always)]
    #[must_use]
    pub fn entry_child_cache(prev_entry: JsValue, sub_idx: u32) -> Self {
        if !prev_entry.is_undefined() {
            let subs = mires::js_slot_get(prev_entry, 1);
            if !subs.is_undefined() {
                let existing = mires::js_slot_get(subs, sub_idx);
                if !existing.is_undefined() {
                    return Self(existing);
                }
            }
        }
        Self::new_detached()
    }

    /// Returns the raw underlying JS `{ p, n }` object value.
    #[inline(always)]
    #[must_use]
    pub fn as_value(&self) -> JsValue {
        self.0
    }
}

// ---------------------------------------------------------------------------------------------
// Autoref-dispatched MemoDep + MemoDepProbe
// ---------------------------------------------------------------------------------------------

/// Extracts an O(1) JavaScript identity/value key from a dependency for `$[slot] !== dep` checks.
pub trait MemoDep {
    /// Converts `&self` into the JS value stored in a `MemoCache` dependency slot.
    fn to_memo_dep(&self) -> JsValue;
}

#[cfg(not(mires))]
#[inline(always)]
fn host_stub_value() -> JsValue {
    HostHandle::__host_stub(0).as_value()
}

macro_rules! impl_memo_dep_erase {
    ($($ty:ty),* $(,)?) => {
        $(
            impl MemoDep for $ty {
                #[inline(always)]
                fn to_memo_dep(&self) -> JsValue {
                    #[cfg(mires)]
                    {
                        JsValue::erase(*self)
                    }
                    #[cfg(not(mires))]
                    {
                        host_stub_value()
                    }
                }
            }
        )*
    };
}

impl_memo_dep_erase!(bool, i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, f32, f64, char);

macro_rules! impl_memo_dep_scalar_array {
    ($($ty:ty),* $(,)?) => {
        $(
            impl<const N: usize> MemoDep for [$ty; N] {
                #[inline(always)]
                fn to_memo_dep(&self) -> JsValue {
                    #[cfg(mires)]
                    {
                        let mut acc = JsValue::erase("");
                        let sep = JsValue::erase(",");
                        for &item in self {
                            acc = acc + sep + JsValue::erase(item);
                        }
                        acc
                    }
                    #[cfg(not(mires))]
                    {
                        host_stub_value()
                    }
                }
            }
        )*
    };
}

impl_memo_dep_scalar_array!(bool, i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);

impl MemoDep for str {
    #[inline(always)]
    fn to_memo_dep(&self) -> JsValue {
        #[cfg(mires)]
        {
            JsValue::erase(self)
        }
        #[cfg(not(mires))]
        {
            host_stub_value()
        }
    }
}

impl MemoDep for String {
    #[inline(always)]
    fn to_memo_dep(&self) -> JsValue {
        #[cfg(mires)]
        {
            JsValue::erase(self.as_str())
        }
        #[cfg(not(mires))]
        {
            host_stub_value()
        }
    }
}

macro_rules! impl_memo_dep_as_value {
    ($($ty:ty),* $(,)?) => {
        $(
            impl MemoDep for $ty {
                #[inline(always)]
                fn to_memo_dep(&self) -> JsValue {
                    #[cfg(mires)]
                    {
                        self.as_value()
                    }
                    #[cfg(not(mires))]
                    {
                        host_stub_value()
                    }
                }
            }
        )*
    };
}

impl_memo_dep_as_value!(JsString, JsObject, Element, ReactNode, NodeRef, HostHandle);

impl MemoDep for JsValue {
    #[inline(always)]
    fn to_memo_dep(&self) -> JsValue {
        *self
    }
}

impl<T> MemoDep for State<T> {
    #[inline(always)]
    fn to_memo_dep(&self) -> JsValue {
        self.dep_value()
    }
}

impl<T> MemoDep for Memo<T> {
    #[inline(always)]
    fn to_memo_dep(&self) -> JsValue {
        self.dep_value()
    }
}

impl<T> MemoDep for Ref<T> {
    #[inline(always)]
    fn to_memo_dep(&self) -> JsValue {
        self.dep_value()
    }
}

impl<T> MemoDep for StateSetter<T> {
    #[inline(always)]
    fn to_memo_dep(&self) -> JsValue {
        self.dep_value()
    }
}

impl<T> MemoDep for Context<T> {
    #[inline(always)]
    fn to_memo_dep(&self) -> JsValue {
        #[cfg(mires)]
        {
            self.as_value()
        }
        #[cfg(not(mires))]
        {
            host_stub_value()
        }
    }
}

impl<P> MemoDep for Component<P> {
    #[inline(always)]
    fn to_memo_dep(&self) -> JsValue {
        #[cfg(mires)]
        {
            self.as_value()
        }
        #[cfg(not(mires))]
        {
            host_stub_value()
        }
    }
}

impl<T> MemoDep for Callback<T> {
    #[inline(always)]
    fn to_memo_dep(&self) -> JsValue {
        self.dep_value()
    }
}

impl<T: MemoDep> MemoDep for Option<T> {
    #[inline(always)]
    fn to_memo_dep(&self) -> JsValue {
        match self {
            Some(v) => v.to_memo_dep(),
            None => {
                #[cfg(mires)]
                {
                    JsValue::undefined()
                }
                #[cfg(not(mires))]
                {
                    host_stub_value()
                }
            }
        }
    }
}

impl<T: MemoDep + ?Sized> MemoDep for &T {
    #[inline(always)]
    fn to_memo_dep(&self) -> JsValue {
        (**self).to_memo_dep()
    }
}

/// Autoref probe for extracting an optional JS dependency key from ANY Rust value.
///
/// Types implementing [`MemoDep`] resolve to the inherent [`Self::__mires_dep_key`] method
/// (returning `Some(JsValue)`); all other types fall back cleanly to [`MemoDepFallback`]
/// (returning `None`) with zero compile errors.
pub struct MemoDepProbe<'a, T: ?Sized>(pub &'a T);

impl<T: MemoDep + ?Sized> MemoDepProbe<'_, T> {
    /// Priority-1 inherent dispatch for types implementing [`MemoDep`].
    #[inline(always)]
    #[must_use]
    pub fn __mires_dep_key(&self) -> Option<JsValue> {
        Some(self.0.to_memo_dep())
    }
}

/// Priority-2 autoref fallback for [`MemoDepProbe`] when `T` does not implement [`MemoDep`].
pub trait MemoDepFallback {
    /// Returns `None`, signalling that `T` cannot be compared directly by JS `===`.
    fn __mires_dep_key(&self) -> Option<JsValue>;
}

impl<T: ?Sized> MemoDepFallback for MemoDepProbe<'_, T> {
    #[inline(always)]
    fn __mires_dep_key(&self) -> Option<JsValue> {
        None
    }
}

// ---------------------------------------------------------------------------------------------
// Autoref-dispatched MemoSlot + MemoSlotProbe + MemoEvalProbe
// ---------------------------------------------------------------------------------------------

/// Direct JS-value storage for cached memo outputs stored in `MemoCache` slots without `HostBox`.
pub trait MemoSlot: Sized {
    /// Encodes `&self` directly as a [`JsValue`] for `$[slot] = val`.
    fn to_memo_slot(&self) -> JsValue;

    /// Decodes a previously stored [`JsValue`] from `$[slot]` back into `Self`.
    fn from_memo_slot(raw: JsValue) -> Self;
}

impl MemoSlot for Element {
    #[inline(always)]
    fn to_memo_slot(&self) -> JsValue {
        self.as_value()
    }

    #[inline(always)]
    fn from_memo_slot(raw: JsValue) -> Self {
        Self::from_value_unchecked(raw)
    }
}

impl MemoSlot for ReactNode {
    #[inline(always)]
    fn to_memo_slot(&self) -> JsValue {
        self.as_value()
    }

    #[inline(always)]
    fn from_memo_slot(raw: JsValue) -> Self {
        Self::from_value(raw)
    }
}

impl MemoSlot for JsValue {
    #[inline(always)]
    fn to_memo_slot(&self) -> JsValue {
        *self
    }

    #[inline(always)]
    fn from_memo_slot(raw: JsValue) -> Self {
        raw
    }
}

impl MemoSlot for JsString {
    #[inline(always)]
    fn to_memo_slot(&self) -> JsValue {
        self.as_value()
    }

    #[inline(always)]
    fn from_memo_slot(raw: JsValue) -> Self {
        raw.read()
    }
}

macro_rules! impl_memo_slot_primitive {
    ($($ty:ty),* $(,)?) => {
        $(
            impl MemoSlot for $ty {
                #[inline(always)]
                fn to_memo_slot(&self) -> JsValue {
                    JsValue::erase(*self)
                }

                #[inline(always)]
                fn from_memo_slot(raw: JsValue) -> Self {
                    raw.read()
                }
            }
        )*
    };
}

impl_memo_slot_primitive!(bool, i8, i16, i32, i64, u8, u16, u32, u64, isize, usize, f32, f64, char);

impl MemoSlot for &'static str {
    #[inline(always)]
    fn to_memo_slot(&self) -> JsValue {
        JsValue::erase(*self)
    }

    #[inline(always)]
    fn from_memo_slot(raw: JsValue) -> Self {
        raw.read()
    }
}

impl MemoSlot for String {
    #[inline(always)]
    fn to_memo_slot(&self) -> JsValue {
        JsValue::erase(self.as_str())
    }

    #[inline(always)]
    fn from_memo_slot(raw: JsValue) -> Self {
        Self::from(raw.read::<&str>())
    }
}

impl MemoSlot for Option<Element> {
    #[inline(always)]
    fn to_memo_slot(&self) -> JsValue {
        match self {
            Some(el) => el.as_value(),
            None => JsValue::undefined(),
        }
    }

    #[inline(always)]
    fn from_memo_slot(raw: JsValue) -> Self {
        if raw.is_undefined() {
            None
        } else {
            Some(Element::from_value_unchecked(raw))
        }
    }
}

impl MemoSlot for Option<ReactNode> {
    #[inline(always)]
    fn to_memo_slot(&self) -> JsValue {
        match self {
            Some(node) => node.as_value(),
            None => JsValue::undefined(),
        }
    }

    #[inline(always)]
    fn from_memo_slot(raw: JsValue) -> Self {
        if raw.is_undefined() {
            None
        } else {
            Some(ReactNode::from_value(raw))
        }
    }
}

impl<T: 'static> MemoSlot for Callback<T> {
    #[inline(always)]
    fn to_memo_slot(&self) -> JsValue {
        self.dep_value()
    }

    #[inline(always)]
    fn from_memo_slot(raw: JsValue) -> Self {
        Self::from_raw_value(raw)
    }
}

macro_rules! impl_memo_slot_tuple {
    ($arr:ident, $(($idx:tt, $ty:ident)),+ $(,)?) => {
        impl<$($ty: MemoSlot),+> MemoSlot for ($($ty,)+) {
            #[inline(always)]
            fn to_memo_slot(&self) -> JsValue {
                mires::$arr($(self.$idx.to_memo_slot()),+)
            }

            #[inline(always)]
            fn from_memo_slot(raw: JsValue) -> Self {
                ($($ty::from_memo_slot(mires::js_slot_get(raw, $idx)),)+)
            }
        }
    };
}

impl_memo_slot_tuple!(js_arr2, (0, A), (1, B));
impl_memo_slot_tuple!(js_arr3, (0, A), (1, B), (2, C));
impl_memo_slot_tuple!(js_arr4, (0, A), (1, B), (2, C), (3, D));
impl_memo_slot_tuple!(js_arr5, (0, A), (1, B), (2, C), (3, D), (4, E));

/// Zero-sized autoref probe for storing and loading cached outputs of type `T` in a [`MemoCache`].
///
/// Types implementing [`MemoSlot`] hit the inherent priority-1 methods (direct JS value, zero
/// `HostBox`). Any other `T: Clone + 'static` falls back cleanly to [`MemoSlotBoxed`] (`HostBox`).
pub struct MemoSlotProbe<T>(PhantomData<fn() -> T>);

impl<T> Clone for MemoSlotProbe<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for MemoSlotProbe<T> {}

impl<T> Default for MemoSlotProbe<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> MemoSlotProbe<T> {
    /// Creates a zero-sized probe for slot value type `T`.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Creates a zero-sized probe whose type parameter `T` is inferred from `_val`.
    #[inline(always)]
    #[must_use]
    pub const fn for_val(_val: &T) -> Self {
        Self(PhantomData)
    }
}

impl<T: MemoSlot> MemoSlotProbe<T> {
    /// Priority-1 direct JS slot write (`$[slot] = val.to_memo_slot()`).
    #[inline(always)]
    pub fn store_slot(&self, cache: MemoCache, slot: u32, val: &T) {
        cache.set(slot, val.to_memo_slot());
    }

    /// Priority-1 direct JS slot read (`T::from_memo_slot($[slot])`).
    #[inline(always)]
    #[must_use]
    pub fn load_slot(&self, cache: MemoCache, slot: u32) -> T {
        T::from_memo_slot(cache.get(slot))
    }

    /// Priority-1 direct conversion to a slot [`JsValue`].
    #[inline(always)]
    #[must_use]
    pub fn encode_slot(&self, val: &T) -> JsValue {
        val.to_memo_slot()
    }

    /// Priority-1 direct conversion from a slot [`JsValue`].
    #[inline(always)]
    #[must_use]
    pub fn decode_slot(&self, raw: JsValue) -> T {
        T::from_memo_slot(raw)
    }

    /// Reports whether autoref dispatch selected the direct JS-value [`MemoSlot`] path.
    #[inline(always)]
    #[must_use]
    pub const fn is_direct_slot(&self) -> bool {
        true
    }
}

/// Priority-2 autoref fallback for [`MemoSlotProbe<T>`] boxing arbitrary `T: Clone + 'static` in a
/// [`HostBox`].
pub trait MemoSlotBoxed<T> {
    /// Boxes `val.clone()` into a [`HostBox`] and writes it to `$[slot]`.
    fn store_slot(&self, cache: MemoCache, slot: u32, val: &T);

    /// Loads and clones `T` from the [`HostBox`] stored at `$[slot]`.
    fn load_slot(&self, cache: MemoCache, slot: u32) -> T;

    /// Encodes `val.clone()` into a [`HostBox`] [`JsValue`].
    fn encode_slot(&self, val: &T) -> JsValue;

    /// Decodes a [`HostBox`] [`JsValue`] back into a cloned `T`.
    fn decode_slot(&self, raw: JsValue) -> T;

    /// Reports `false` (boxed fallback path).
    fn is_direct_slot(&self) -> bool;
}

impl<T: Clone + 'static> MemoSlotBoxed<T> for MemoSlotProbe<T> {
    #[inline(always)]
    fn store_slot(&self, cache: MemoCache, slot: u32, val: &T) {
        cache.set(slot, HostBox::new(val.clone()).as_value());
    }

    #[inline(always)]
    fn load_slot(&self, cache: MemoCache, slot: u32) -> T {
        HostBox::<T>::from_value_unchecked(cache.get(slot)).get_cloned()
    }

    #[inline(always)]
    fn encode_slot(&self, val: &T) -> JsValue {
        HostBox::new(val.clone()).as_value()
    }

    #[inline(always)]
    fn decode_slot(&self, raw: JsValue) -> T {
        HostBox::<T>::from_value_unchecked(raw).get_cloned()
    }

    #[inline(always)]
    fn is_direct_slot(&self) -> bool {
        false
    }
}

/// Autoref probe wrapping a lazy computation `F: FnOnce() -> T` so macro expansions can evaluate
/// and cache expressions of inferred type `T` without writing explicit type annotations.
pub struct MemoEvalProbe<F, T>(F, PhantomData<fn() -> T>);

/// Wraps a lazy computation `f` into a [`MemoEvalProbe`] whose return type `T` is inferred from `f`.
#[inline(always)]
#[must_use]
pub fn memo_eval_probe<T, F: FnOnce() -> T>(f: F) -> MemoEvalProbe<F, T> {
    MemoEvalProbe(f, PhantomData)
}

impl<F: FnOnce() -> T, T: MemoSlot> MemoEvalProbe<F, T> {
    /// Priority-1 direct JS slot evaluation: recomputes and caches when `dirty`, otherwise loads
    /// directly from `$[slot]` without `HostBox`.
    #[inline(always)]
    #[must_use]
    pub fn eval_slot(self, cache: MemoCache, slot: u32, dirty: bool) -> T {
        if dirty {
            let val = (self.0)();
            cache.set(slot, val.to_memo_slot());
            val
        } else {
            T::from_memo_slot(cache.get(slot))
        }
    }

    /// Reports `true` (direct JS-value [`MemoSlot`] path).
    #[inline(always)]
    #[must_use]
    pub const fn is_direct_eval(&self) -> bool {
        true
    }
}

/// Priority-2 autoref fallback for [`MemoEvalProbe`] when `T` does not implement [`MemoSlot`].
pub trait MemoEvalBoxed<T> {
    /// Recomputes and stores `HostBox::new(val.clone())` when `dirty`, otherwise clones from the
    /// boxed slot.
    fn eval_slot(self, cache: MemoCache, slot: u32, dirty: bool) -> T;

    /// Reports `false` (boxed fallback path).
    fn is_direct_eval(&self) -> bool;
}

impl<F: FnOnce() -> T, T: Clone + 'static> MemoEvalBoxed<T> for MemoEvalProbe<F, T> {
    #[inline(always)]
    fn eval_slot(self, cache: MemoCache, slot: u32, dirty: bool) -> T {
        if dirty {
            let val = (self.0)();
            cache.set(slot, HostBox::new(val.clone()).as_value());
            val
        } else {
            HostBox::<T>::from_value_unchecked(cache.get(slot)).get_cloned()
        }
    }

    #[inline(always)]
    fn is_direct_eval(&self) -> bool {
        false
    }
}
