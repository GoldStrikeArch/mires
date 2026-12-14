//! React 19 `react/compiler-runtime` (`c(N)` / `useMemoCache`) runtime support with
//! Deref-chain dependency comparison ([`MemoEqProbe`] / [`MemoDep`]), cached slot evaluation
//! ([`MemoEvalProbe`] / [`MemoSlot`]), and generation-tagged keyed list caching ([`KeyedCache`]).

use alloc::string::String;
use alloc::vec::Vec;
use core::cell::Cell;
use core::fmt;
use core::marker::PhantomData;
use core::ops::Deref;

use mires::{js_bindings, HostBox, HostHandle, JsArray, JsObject, JsString, JsValue};

use crate::__private::symbol_for;
#[cfg(mires)]
use crate::__private::{
    js_map_clear, js_map_delete, js_map_for_each, js_map_get, js_map_new, js_map_set, js_map_size,
};
use crate::element::{Component, Element, ReactNode};
use crate::events::Callback;
use crate::hooks::{Context, Dispatch, Memo, NodeRef, Ref, State, StateSetter, TransitionStarter};
use crate::style::Style;

js_bindings! {
    module = "react/compiler-runtime";

    #[js(call = "c")]
    fn raw_use_memo_cache(size: u32) -> JsValue;
}

#[cfg(mires)]
js_bindings! {
    #[js(new = "Array", global)]
    fn js_array_new_len(len: u32) -> JsValue;

    #[js(method = "fill")]
    fn js_array_fill(arr: JsValue, val: JsValue) -> JsValue;

    #[js(call = "Number.isInteger", global)]
    fn js_is_integer(val: JsValue) -> bool;
}

/// Returns React 19's `Symbol.for("react.memo_cache_sentinel")`, hoisted once at module load via
/// `mires::js_init` without `Expr::Raw`.
#[inline(always)]
#[must_use]
pub fn memo_sentinel() -> JsValue {
    mires::js_init(|| symbol_for("react.memo_cache_sentinel"))
}

/// Zero-cost typed index identifying a dependency slot inside a [`MemoCache`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepSlot(u32);

impl DepSlot {
    /// Creates a typed dependency slot token for `index`.
    #[inline(always)]
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw zero-based slot index.
    #[inline(always)]
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// Zero-cost typed index identifying a cached output slot of type `T` inside a [`MemoCache`].
#[repr(transparent)]
pub struct ValueSlot<T>(u32, PhantomData<fn() -> T>);

impl<T> Clone for ValueSlot<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for ValueSlot<T> {}

impl<T> PartialEq for ValueSlot<T> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<T> Eq for ValueSlot<T> {}

impl<T> fmt::Debug for ValueSlot<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ValueSlot").field(&self.0).finish()
    }
}

impl<T> ValueSlot<T> {
    /// Creates a typed value slot token for `index`.
    #[inline(always)]
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index, PhantomData)
    }

    /// Returns the raw zero-based slot index.
    #[inline(always)]
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// Zero-cost typed index identifying a [`KeyedCache`] slot inside a [`MemoCache`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyedSlot(u32);

impl KeyedSlot {
    /// Creates a typed keyed-cache slot token for `index`.
    #[inline(always)]
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw zero-based slot index.
    #[inline(always)]
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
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

    /// Allocates a standalone `size`-slot cache array filled with `memo_sentinel()` (used for
    /// per-key inner caches of flattened components).
    #[inline(always)]
    #[must_use]
    pub fn new_detached(size: u32) -> Self {
        #[cfg(mires)]
        {
            Self(js_array_fill(js_array_new_len(size), memo_sentinel()))
        }
        #[cfg(not(mires))]
        {
            let _ = size;
            Self(host_stub_value())
        }
    }

    /// Re-wraps a raw JS slot array value as a [`MemoCache`].
    #[inline(always)]
    #[must_use]
    pub fn from_raw(raw: JsValue) -> Self {
        Self(raw)
    }

    /// Reads `$[slot]`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn get_raw(&self, slot: u32) -> JsValue {
        mires::js_slot_get(self.0, slot)
    }

    /// Reads raw `$[slot]` for O(1) producer-slot identity checks.
    #[inline(always)]
    #[must_use]
    pub fn get_slot_raw(&self, slot: u32) -> JsValue {
        self.get_raw(slot)
    }

    /// Writes `$[slot] = val`.
    #[inline(always)]
    pub(crate) fn set_raw(&self, slot: u32, val: JsValue) {
        mires::js_slot_set(self.0, slot, val);
    }

    /// Returns `true` when value `$[slot] === Symbol.for("react.memo_cache_sentinel")`.
    #[inline(always)]
    #[must_use]
    pub fn is_sentinel<T>(&self, slot: ValueSlot<T>) -> bool {
        self.get_raw(slot.index()).strictly_equals(memo_sentinel())
    }

    /// Returns `true` when dependency `$[slot] === Symbol.for("react.memo_cache_sentinel")`.
    #[inline(always)]
    #[must_use]
    pub fn is_dep_sentinel(&self, slot: DepSlot) -> bool {
        self.get_raw(slot.index()).strictly_equals(memo_sentinel())
    }

    /// Returns `true` when dependency `$[slot] !== next`.
    #[inline(always)]
    #[must_use]
    pub fn dep_changed(&self, slot: DepSlot, next: JsValue) -> bool {
        !self.get_raw(slot.index()).strictly_equals(next)
    }

    /// Returns `true` when `next` is `None` (untracked type) or `$[slot] !== next`.
    #[inline(always)]
    #[must_use]
    pub fn dep_key_changed(&self, slot: DepSlot, next: Option<JsValue>) -> bool {
        match next {
            Some(val) => self.dep_changed(slot, val),
            None => true,
        }
    }

    /// Writes dependency `$[slot] = val`.
    #[inline(always)]
    pub fn set_dep(&self, slot: DepSlot, val: JsValue) {
        self.set_raw(slot.index(), val);
    }

    /// Writes dependency `$[slot] = val` when `next` is `Some(val)`.
    #[inline(always)]
    pub fn set_dep_key(&self, slot: DepSlot, next: Option<JsValue>) {
        if let Some(val) = next {
            self.set_dep(slot, val);
        }
    }

    /// Reads a cached raw [`JsValue`] from a [`ValueSlot<JsValue>`].
    #[inline(always)]
    #[must_use]
    pub fn get_value(&self, slot: ValueSlot<JsValue>) -> JsValue {
        self.get_raw(slot.index())
    }

    /// Writes a cached raw [`JsValue`] into a [`ValueSlot<JsValue>`].
    #[inline(always)]
    pub fn set_value(&self, slot: ValueSlot<JsValue>, val: JsValue) {
        self.set_raw(slot.index(), val);
    }

    /// Reads a cached [`Element`] directly from `$[slot]` without `HostBox` boxing.
    #[inline(always)]
    #[must_use]
    pub fn get_element(&self, slot: ValueSlot<Element>) -> Element {
        Element::from_value_unchecked(self.get_raw(slot.index()))
    }

    /// Stores an [`Element`] directly into `$[slot]` without `HostBox` boxing.
    #[inline(always)]
    pub fn set_element(&self, slot: ValueSlot<Element>, el: Element) {
        self.set_raw(slot.index(), el.as_value());
    }

    /// Reads a cached [`Callback<T>`] directly from `$[slot]` without double boxing.
    #[inline(always)]
    #[must_use]
    pub fn get_callback<T: 'static>(&self, slot: ValueSlot<Callback<T>>) -> Callback<T> {
        Callback::from_raw_value(self.get_raw(slot.index()))
    }

    /// Stores a [`Callback<T>`] handle directly into `$[slot]` without double boxing.
    #[inline(always)]
    pub fn set_callback<T: 'static>(&self, slot: ValueSlot<Callback<T>>, cb: &Callback<T>) {
        self.set_raw(slot.index(), cb.dep_value());
    }

    /// Evaluates and caches a [`Callback<T>`] in `$[slot]`, allocating a fresh handle when `dirty`.
    #[inline(always)]
    #[must_use]
    pub fn eval_callback<T: 'static, F: Fn(T) + 'static>(
        &self,
        slot: ValueSlot<Callback<T>>,
        dirty: bool,
        f: impl FnOnce() -> F,
    ) -> Callback<T> {
        if dirty {
            let cb = Callback::new(f());
            self.set_callback(slot, &cb);
            cb
        } else {
            self.get_callback(slot)
        }
    }

    /// Evaluates an event [`Callback<T>`] in `$[slot]`, updating its closure in place on re-renders
    /// so the handle's JS `===` identity remains stable across state changes.
    #[inline(always)]
    #[must_use]
    pub fn eval_event_callback<T: 'static, F: Fn(T) + 'static>(
        &self,
        slot: ValueSlot<Callback<T>>,
        dirty: bool,
        f: impl FnOnce() -> F,
    ) -> Callback<T> {
        if dirty {
            if self.is_sentinel(slot) {
                let cb = Callback::new(f());
                self.set_callback(slot, &cb);
                cb
            } else {
                let cb = self.get_callback(slot);
                cb.update_in_place(f());
                cb
            }
        } else {
            self.get_callback(slot)
        }
    }

    /// Returns the raw underlying JS slot array value.
    #[inline(always)]
    #[must_use]
    pub fn as_value(&self) -> JsValue {
        self.0
    }
}

#[cfg(mires)]
const DENSE_KEY_LIMIT: u32 = 4096;

#[cfg(mires)]
const _: () = assert!(DENSE_KEY_LIMIT.is_power_of_two());

#[cfg(mires)]
#[inline(always)]
fn dense_key_index(key: JsValue) -> Option<u32> {
    if !key.is_number() {
        return None;
    }
    let n = core::mem::ManuallyDrop::into_inner(mires::raw_from_js::<f64>(key));
    if n >= 0.0 && n < (DENSE_KEY_LIMIT as f64) && js_is_integer(key) {
        return Some(
            core::mem::ManuallyDrop::into_inner(mires::raw_from_js::<u32>(key))
                & (DENSE_KEY_LIMIT - 1),
        );
    }
    None
}

/// Parent-owned generation-tagged keyed element cache (`{ g, a, ag, dc, m }`) stored in a
/// single [`MemoCache`] [`KeyedSlot`] for keyed lists.
///
/// Dense integer keys `0..4096` bypass `Map` completely via parallel arrays `a` (entries) and `ag`
/// (generation tags); all other keys lazily allocate `m: Map<key, [gen, entry]>`. `dc` tracks the
/// exact count of occupied slots in `ag`, so steady-state renders finish in O(1) when `ds == dc`
/// and `ms == m.size`, while [`ActiveKeyedList::drop`] sweeps unmounted keys even on early return
/// or unwind.
#[derive(Clone, Copy)]
pub struct KeyedCache(JsValue);

impl KeyedCache {
    /// Loads (or lazily allocates) the `KeyedCache` stored at `$[slot]`.
    #[inline(always)]
    #[must_use]
    pub fn from_slot(cache: MemoCache, slot: KeyedSlot) -> Self {
        let raw = cache.get_raw(slot.index());
        if raw.strictly_equals(memo_sentinel()) {
            let fresh = Self::new_detached();
            cache.set_raw(slot.index(), fresh.0);
            fresh
        } else {
            Self(raw)
        }
    }

    /// Allocates a standalone generation-tagged `KeyedCache` (used for nested child caches inside a
    /// flattened component's cache entry).
    #[inline(never)]
    #[must_use]
    pub fn new_detached() -> Self {
        #[cfg(mires)]
        {
            Self(
                mires::js_obj5(
                    "g",
                    JsValue::erase(0_u32),
                    "a",
                    mires::js_arr0(),
                    "ag",
                    mires::js_arr0(),
                    "dc",
                    JsValue::erase(0_u32),
                    "m",
                    JsValue::null(),
                )
                .as_value(),
            )
        }
        #[cfg(not(mires))]
        {
            Self(host_stub_value())
        }
    }

    /// Advances the active generation and returns an RAII [`ActiveKeyedList`] guard that evicts
    /// unvisited keys automatically when dropped.
    #[inline(never)]
    pub fn begin_list(&self) -> ActiveKeyedList<'_> {
        #[cfg(mires)]
        {
            let mut next_g = core::mem::ManuallyDrop::into_inner(mires::raw_from_js::<u32>(
                mires::js_prop_get(self.0, "g"),
            ))
            .wrapping_add(1);
            if next_g == 0 {
                next_g = 1;
                mires::js_prop_set(self.0, "a", mires::js_arr0());
                mires::js_prop_set(self.0, "ag", mires::js_arr0());
                mires::js_prop_set(self.0, "dc", JsValue::erase(0_u32));
                mires::js_prop_set(self.0, "m", JsValue::null());
            }
            mires::js_prop_set(self.0, "g", JsValue::erase(next_g));
            let arr = mires::js_prop_get(self.0, "a");
            let ages = mires::js_prop_get(self.0, "ag");
            let map = mires::js_prop_get(self.0, "m");
            let dc = core::mem::ManuallyDrop::into_inner(mires::raw_from_js::<u32>(
                mires::js_prop_get(self.0, "dc"),
            ));
            ActiveKeyedList {
                cache: self,
                gen: next_g,
                arr,
                ages,
                map: Cell::new(map),
                orig_dc: dc,
                dc: Cell::new(dc),
                ds: Cell::new(0),
                ms: Cell::new(0),
            }
        }
        #[cfg(not(mires))]
        {
            ActiveKeyedList { cache: self }
        }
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
        #[cfg(mires)]
        {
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
        #[cfg(not(mires))]
        {
            let _ = (prev_entry, sub_idx);
            Self::new_detached()
        }
    }

    /// Reuses an existing per-key inner [`MemoCache`] stored in `prev_entry[1][sub_idx]` (when
    /// present), or allocates a fresh detached `size`-slot [`MemoCache`].
    #[inline(always)]
    #[must_use]
    pub fn entry_inner_cache(prev_entry: JsValue, sub_idx: u32, size: u32) -> MemoCache {
        #[cfg(mires)]
        {
            if !prev_entry.is_undefined() {
                let subs = mires::js_slot_get(prev_entry, 1);
                if !subs.is_undefined() {
                    let existing = mires::js_slot_get(subs, sub_idx);
                    if !existing.is_undefined() {
                        return MemoCache(existing);
                    }
                }
            }
            MemoCache::new_detached(size)
        }
        #[cfg(not(mires))]
        {
            let _ = (prev_entry, sub_idx);
            MemoCache::new_detached(size)
        }
    }

    /// Returns the raw underlying JS cache object value.
    #[inline(always)]
    #[must_use]
    pub fn as_value(&self) -> JsValue {
        self.0
    }
}

/// RAII guard for an active keyed-list pass over a [`KeyedCache`].
///
/// Created by [`KeyedCache::begin_list`]. Automatically sweeps unmounted keys when dropped so
/// early returns or panics never leak stale entries or nested child caches.
#[must_use = "ActiveKeyedList sweeps evicted keyed cache entries on drop; keep it alive for the list pass"]
pub struct ActiveKeyedList<'a> {
    cache: &'a KeyedCache,
    #[cfg(mires)]
    gen: u32,
    #[cfg(mires)]
    arr: JsValue,
    #[cfg(mires)]
    ages: JsValue,
    #[cfg(mires)]
    map: Cell<JsValue>,
    #[cfg(mires)]
    orig_dc: u32,
    #[cfg(mires)]
    dc: Cell<u32>,
    #[cfg(mires)]
    ds: Cell<u32>,
    #[cfg(mires)]
    ms: Cell<u32>,
}

impl ActiveKeyedList<'_> {
    /// Looks up the previous render's cached entry for `key`, returning `undefined` on initial
    /// mount, unmounted keys, or duplicate keys already claimed in the current generation.
    #[inline(never)]
    #[must_use]
    pub fn get_prev(&self, key: JsValue) -> JsValue {
        #[cfg(mires)]
        {
            if let Some(idx) = dense_key_index(key) {
                let tag = mires::js_slot_get(self.ages, idx);
                if tag.is_undefined() || tag.strictly_equals(JsValue::erase(self.gen)) {
                    return JsValue::undefined();
                }
                return mires::js_slot_get(self.arr, idx);
            }
            let map = self.map.get();
            if map.is_null() {
                return JsValue::undefined();
            }
            let boxed = js_map_get(map, key);
            if boxed.is_undefined()
                || mires::js_slot_get(boxed, 0).strictly_equals(JsValue::erase(self.gen))
            {
                return JsValue::undefined();
            }
            mires::js_slot_get(boxed, 1)
        }
        #[cfg(not(mires))]
        {
            let _ = key;
            host_stub_value()
        }
    }

    /// Marks an unchanged cached `key` alive in the current generation without rewriting its entry.
    #[inline(never)]
    pub fn touch_hit(&self, key: JsValue) {
        #[cfg(mires)]
        {
            let cur_g = JsValue::erase(self.gen);
            if let Some(idx) = dense_key_index(key) {
                let prev_tag = mires::js_slot_get(self.ages, idx);
                if !prev_tag.strictly_equals(cur_g) {
                    if prev_tag.is_undefined() {
                        self.dc.set(self.dc.get() + 1);
                    }
                    mires::js_slot_set(self.ages, idx, cur_g);
                    self.ds.set(self.ds.get() + 1);
                }
                return;
            }
            let map = self.map.get();
            if !map.is_null() {
                let boxed = js_map_get(map, key);
                if !boxed.is_undefined() && !mires::js_slot_get(boxed, 0).strictly_equals(cur_g) {
                    mires::js_slot_set(boxed, 0, cur_g);
                    self.ms.set(self.ms.get() + 1);
                }
            }
        }
        #[cfg(not(mires))]
        {
            let _ = key;
        }
    }

    /// Stores `entry` under `key` and marks it alive in the current generation.
    #[inline(never)]
    pub fn put_next(&self, key: JsValue, entry: JsValue) {
        #[cfg(mires)]
        {
            let cur_g = JsValue::erase(self.gen);
            if let Some(idx) = dense_key_index(key) {
                let prev_tag = mires::js_slot_get(self.ages, idx);
                if !prev_tag.strictly_equals(cur_g) {
                    if prev_tag.is_undefined() {
                        self.dc.set(self.dc.get() + 1);
                    }
                    mires::js_slot_set(self.ages, idx, cur_g);
                    self.ds.set(self.ds.get() + 1);
                }
                mires::js_slot_set(self.arr, idx, entry);
                return;
            }
            let mut map = self.map.get();
            if map.is_null() {
                map = js_map_new();
                self.map.set(map);
                mires::js_prop_set(self.cache.0, "m", map);
            }
            let existing = js_map_get(map, key);
            if existing.is_undefined() {
                let _ = js_map_set(map, key, mires::js_arr2(cur_g, entry));
                self.ms.set(self.ms.get() + 1);
            } else {
                if !mires::js_slot_get(existing, 0).strictly_equals(cur_g) {
                    mires::js_slot_set(existing, 0, cur_g);
                    self.ms.set(self.ms.get() + 1);
                }
                mires::js_slot_set(existing, 1, entry);
            }
        }
        #[cfg(not(mires))]
        {
            let _ = (key, entry);
        }
    }

    #[inline(never)]
    fn finish_list(&self) {
        #[cfg(mires)]
        {
            let ds = self.ds.get();
            let dc = self.dc.get();
            if ds < dc {
                let len = JsArray::<JsValue>::from_value_unchecked(self.ages).len() as u32;
                let cur_g = JsValue::erase(self.gen);
                let undef = JsValue::undefined();
                let mut last_live = 0_u32;
                for i in 0..len {
                    let tag = mires::js_slot_get(self.ages, i);
                    if tag.strictly_equals(cur_g) {
                        last_live = i + 1;
                    } else if !tag.is_undefined() {
                        mires::js_slot_set(self.ages, i, undef);
                        mires::js_slot_set(self.arr, i, undef);
                    }
                }
                if last_live < len {
                    let next_len = JsValue::erase(last_live);
                    mires::js_prop_set(self.ages, "length", next_len);
                    mires::js_prop_set(self.arr, "length", next_len);
                }
            }
            if ds != self.orig_dc {
                mires::js_prop_set(self.cache.0, "dc", JsValue::erase(ds));
            }

            let ms = self.ms.get();
            let map = self.map.get();
            if !map.is_null() {
                let map_len = js_map_size(map);
                if ms == 0 {
                    if map_len != 0 {
                        js_map_clear(map);
                    }
                } else if ms < map_len {
                    let cur_g = JsValue::erase(self.gen);
                    mires::with_scoped_fn(
                        |boxed: JsValue, k: JsValue| {
                            if !mires::js_slot_get(boxed, 0).strictly_equals(cur_g) {
                                let _ = js_map_delete(map, k);
                            }
                        },
                        |cb: mires::JsFn<(JsValue, JsValue), ()>| {
                            js_map_for_each(map, cb.as_value());
                        },
                    );
                }
            }
        }
        #[cfg(not(mires))]
        {
            let _ = self.cache;
        }
    }
}

impl Drop for ActiveKeyedList<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.finish_list();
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

impl_memo_dep_as_value!(JsString, JsObject, Element, ReactNode, HostHandle);

impl<T> MemoDep for JsArray<T> {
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

impl MemoDep for () {
    #[inline(always)]
    fn to_memo_dep(&self) -> JsValue {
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

impl<T> MemoDep for NodeRef<T> {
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

impl<A> MemoDep for Dispatch<A> {
    #[inline(always)]
    fn to_memo_dep(&self) -> JsValue {
        self.dep_value()
    }
}

impl MemoDep for TransitionStarter {
    #[inline(always)]
    fn to_memo_dep(&self) -> JsValue {
        self.dep_value()
    }
}

impl MemoDep for Style {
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
// 8-tier Deref-chain MemoEqProbe (`memo_eq_probe`) + zero-tag check carriers
// ---------------------------------------------------------------------------------------------

/// Zero-tag dependency check carrier for Tier 1 (`MemoDep` direct JS `===`).
#[derive(Clone, Copy)]
pub struct DirectCheck {
    key: JsValue,
    changed: bool,
}

impl DirectCheck {
    #[inline(always)]
    #[must_use]
    pub const fn is_dirty(self) -> bool {
        self.changed
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_untracked(self) -> bool {
        false
    }
}

/// Zero-tag dependency check carrier for value-equality tiers (`Vec<Element>` / `PartialEq`).
#[derive(Clone, Copy)]
pub struct ByValueCheck {
    changed: bool,
}

impl ByValueCheck {
    #[inline(always)]
    #[must_use]
    pub const fn is_dirty(self) -> bool {
        self.changed
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_untracked(self) -> bool {
        false
    }
}

/// Zero-sized check carrier for untracked fallback tiers (`is_untracked() == true` folds statically).
#[derive(Clone, Copy)]
pub struct UntrackedCheck;

impl UntrackedCheck {
    #[inline(always)]
    #[must_use]
    pub const fn is_dirty(self) -> bool {
        true
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_untracked(self) -> bool {
        true
    }
}

#[inline(always)]
fn untracked_entry_val() -> JsValue {
    #[cfg(mires)]
    {
        JsValue::undefined()
    }
    #[cfg(not(mires))]
    {
        host_stub_value()
    }
}

#[cfg(mires)]
trait NodeHandle {
    fn node_js_val(&self) -> JsValue;
}

#[cfg(mires)]
impl NodeHandle for Element {
    #[inline(always)]
    fn node_js_val(&self) -> JsValue {
        self.as_value()
    }
}

#[cfg(mires)]
impl NodeHandle for ReactNode {
    #[inline(always)]
    fn node_js_val(&self) -> JsValue {
        self.as_value()
    }
}

#[cfg(mires)]
#[inline]
fn vec_nodes_changed<T: NodeHandle>(prev: JsValue, slice: &[T]) -> bool {
    if prev.strictly_equals(memo_sentinel()) || prev.is_undefined() {
        return true;
    }
    let arr = JsArray::<JsValue>::from_value_unchecked(prev);
    if arr.len() != slice.len() {
        return true;
    }
    for (i, item) in slice.iter().enumerate() {
        if !mires::js_slot_get(prev, i as u32).strictly_equals(item.node_js_val()) {
            return true;
        }
    }
    false
}

#[cfg(mires)]
#[inline]
fn vec_nodes_to_js<T: NodeHandle>(slice: &[T]) -> JsValue {
    let arr = mires::js_arr0();
    for (i, item) in slice.iter().enumerate() {
        mires::js_slot_set(arr, i as u32, item.node_js_val());
    }
    arr
}

#[cfg(mires)]
#[inline]
fn by_value_changed<T: PartialEq + 'static>(prev: JsValue, val: &T) -> bool {
    if prev.strictly_equals(memo_sentinel()) || prev.is_undefined() {
        return true;
    }
    !HostBox::<T>::from_value_unchecked(prev).with_ref_fn(|p| *p == *val)
}

#[doc(hidden)]
#[repr(transparent)]
pub struct MemoEqFallback<'a, T: ?Sized>(&'a T);

#[doc(hidden)]
#[repr(transparent)]
pub struct MemoEqByValue<'a, T: ?Sized>(MemoEqFallback<'a, T>);

#[doc(hidden)]
#[repr(transparent)]
pub struct MemoEqOptRefBypass<'a, T: ?Sized>(MemoEqByValue<'a, T>);

#[doc(hidden)]
#[repr(transparent)]
pub struct MemoEqRefBypass<'a, T: ?Sized>(MemoEqOptRefBypass<'a, T>);

#[doc(hidden)]
#[repr(transparent)]
pub struct MemoEqRefByValue<'a, T: ?Sized>(MemoEqRefBypass<'a, T>);

#[doc(hidden)]
#[repr(transparent)]
pub struct MemoEqDoubleRefBypass<'a, T: ?Sized>(MemoEqRefByValue<'a, T>);

#[doc(hidden)]
#[repr(transparent)]
pub struct MemoEqVecNode<'a, T: ?Sized>(MemoEqDoubleRefBypass<'a, T>);

/// 8-tier Deref-chain dependency comparison probe avoiding `&&` autoref borrows and non-`'static`
/// lifetime probe failures.
#[repr(transparent)]
pub struct MemoEqProbe<'a, T: ?Sized>(MemoEqVecNode<'a, T>);

impl<'a, T: ?Sized> Deref for MemoEqProbe<'a, T> {
    type Target = MemoEqVecNode<'a, T>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'a, T: ?Sized> Deref for MemoEqVecNode<'a, T> {
    type Target = MemoEqDoubleRefBypass<'a, T>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'a, T: ?Sized> Deref for MemoEqDoubleRefBypass<'a, T> {
    type Target = MemoEqRefByValue<'a, T>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'a, T: ?Sized> Deref for MemoEqRefByValue<'a, T> {
    type Target = MemoEqRefBypass<'a, T>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'a, T: ?Sized> Deref for MemoEqRefBypass<'a, T> {
    type Target = MemoEqOptRefBypass<'a, T>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'a, T: ?Sized> Deref for MemoEqOptRefBypass<'a, T> {
    type Target = MemoEqByValue<'a, T>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'a, T: ?Sized> Deref for MemoEqByValue<'a, T> {
    type Target = MemoEqFallback<'a, T>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Wraps `&T` in an 8-tier [`MemoEqProbe`] Deref chain for zero-annotation dependency tracking.
#[inline(always)]
#[must_use]
pub const fn memo_eq_probe<T: ?Sized>(val: &T) -> MemoEqProbe<'_, T> {
    MemoEqProbe(MemoEqVecNode(MemoEqDoubleRefBypass(MemoEqRefByValue(
        MemoEqRefBypass(MemoEqOptRefBypass(MemoEqByValue(MemoEqFallback(val)))),
    ))))
}

impl<'a, T: ?Sized> MemoEqFallback<'a, T> {
    #[inline(always)]
    const fn inner(&self) -> &'a T {
        self.0
    }
}

// Tier 1: Direct O(1) JS `===` via `MemoDep`.
impl<T: MemoDep + ?Sized> MemoEqProbe<'_, T> {
    #[inline(always)]
    #[must_use]
    pub fn check_dep(&self, cache: MemoCache, slot: DepSlot) -> DirectCheck {
        let key = self.inner().to_memo_dep();
        let changed = cache.dep_changed(slot, key);
        DirectCheck { key, changed }
    }

    #[inline(always)]
    pub fn store_dep(&self, cache: MemoCache, slot: DepSlot, check: DirectCheck) {
        if check.changed {
            cache.set_dep(slot, check.key);
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn check_entry(&self, prev_entry: JsValue, slot: u32) -> DirectCheck {
        let key = self.inner().to_memo_dep();
        let changed =
            prev_entry.is_undefined() || !mires::js_slot_get(prev_entry, slot).strictly_equals(key);
        DirectCheck { key, changed }
    }

    #[inline(always)]
    #[must_use]
    pub fn encode_entry(&self, _prev_entry: JsValue, _slot: u32, check: DirectCheck) -> JsValue {
        check.key
    }

    #[inline(always)]
    #[must_use]
    pub const fn eq_tier(&self) -> u8 {
        1
    }
}

// Tier 2: Element-by-element JS `===` on `Vec<Element>` / `Vec<ReactNode>` (owned or borrowed).
macro_rules! impl_memo_eq_vec_node {
    ($ty:ty) => {
        impl MemoEqVecNode<'_, $ty> {
            #[inline(always)]
            #[must_use]
            pub fn check_dep(&self, cache: MemoCache, slot: DepSlot) -> ByValueCheck {
                #[cfg(mires)]
                {
                    let slice = self.inner().as_slice();
                    ByValueCheck {
                        changed: vec_nodes_changed(cache.get_raw(slot.index()), slice),
                    }
                }
                #[cfg(not(mires))]
                {
                    let _ = (cache, slot);
                    ByValueCheck { changed: true }
                }
            }

            #[inline(always)]
            pub fn store_dep(&self, cache: MemoCache, slot: DepSlot, check: ByValueCheck) {
                #[cfg(mires)]
                {
                    if check.changed {
                        let slice = self.inner().as_slice();
                        cache.set_raw(slot.index(), vec_nodes_to_js(slice));
                    }
                }
                #[cfg(not(mires))]
                {
                    let _ = (cache, slot, check);
                }
            }

            #[inline(always)]
            #[must_use]
            pub fn check_entry(&self, prev_entry: JsValue, slot: u32) -> ByValueCheck {
                #[cfg(mires)]
                {
                    let changed = if prev_entry.is_undefined() {
                        true
                    } else {
                        let slice = self.inner().as_slice();
                        vec_nodes_changed(mires::js_slot_get(prev_entry, slot), slice)
                    };
                    ByValueCheck { changed }
                }
                #[cfg(not(mires))]
                {
                    let _ = (prev_entry, slot);
                    ByValueCheck { changed: true }
                }
            }

            #[inline(always)]
            #[must_use]
            pub fn encode_entry(
                &self,
                prev_entry: JsValue,
                slot: u32,
                check: ByValueCheck,
            ) -> JsValue {
                #[cfg(mires)]
                {
                    if !check.changed && !prev_entry.is_undefined() {
                        mires::js_slot_get(prev_entry, slot)
                    } else {
                        let slice = self.inner().as_slice();
                        vec_nodes_to_js(slice)
                    }
                }
                #[cfg(not(mires))]
                {
                    let _ = (prev_entry, slot, check);
                    host_stub_value()
                }
            }

            #[inline(always)]
            #[must_use]
            pub const fn eq_tier(&self) -> u8 {
                2
            }
        }
    };
}

impl_memo_eq_vec_node!(Vec<Element>);
impl_memo_eq_vec_node!(&Vec<Element>);
impl_memo_eq_vec_node!(Vec<ReactNode>);
impl_memo_eq_vec_node!(&Vec<ReactNode>);

macro_rules! impl_memo_eq_untracked {
    ($tier:literal, $struct:ident, $ty:ty) => {
        impl<U: ?Sized> $struct<'_, $ty> {
            #[inline(always)]
            #[must_use]
            pub fn check_dep(&self, _cache: MemoCache, _slot: DepSlot) -> UntrackedCheck {
                UntrackedCheck
            }

            #[inline(always)]
            pub fn store_dep(&self, _cache: MemoCache, _slot: DepSlot, _check: UntrackedCheck) {}

            #[inline(always)]
            #[must_use]
            pub fn check_entry(&self, _prev_entry: JsValue, _slot: u32) -> UntrackedCheck {
                UntrackedCheck
            }

            #[inline(always)]
            #[must_use]
            pub fn encode_entry(
                &self,
                _prev_entry: JsValue,
                _slot: u32,
                _check: UntrackedCheck,
            ) -> JsValue {
                untracked_entry_val()
            }

            #[inline(always)]
            #[must_use]
            pub const fn eq_tier(&self) -> u8 {
                $tier
            }
        }
    };
}

// Tier 3: Double-reference, `&Option<&U>`, and `&Vec<&U>` bypass before Tier 4's `'static` bound.
impl_memo_eq_untracked!(3, MemoEqDoubleRefBypass, &&U);
impl_memo_eq_untracked!(3, MemoEqDoubleRefBypass, &Option<&U>);
impl_memo_eq_untracked!(3, MemoEqDoubleRefBypass, &Vec<&U>);

// Tier 4: Borrowed `&U` where `U: PartialEq + Clone + 'static` (zero-clone hit via `HostBox`).
impl<U: PartialEq + Clone + 'static> MemoEqRefByValue<'_, &U> {
    #[inline(always)]
    #[must_use]
    pub fn check_dep(&self, cache: MemoCache, slot: DepSlot) -> ByValueCheck {
        #[cfg(mires)]
        {
            let val: &U = *self.inner();
            ByValueCheck {
                changed: by_value_changed(cache.get_raw(slot.index()), val),
            }
        }
        #[cfg(not(mires))]
        {
            let _ = (cache, slot);
            ByValueCheck { changed: true }
        }
    }

    #[inline(always)]
    pub fn store_dep(&self, cache: MemoCache, slot: DepSlot, check: ByValueCheck) {
        #[cfg(mires)]
        {
            if check.changed {
                let val: &U = *self.inner();
                cache.set_raw(slot.index(), HostBox::new(val.clone()).as_value());
            }
        }
        #[cfg(not(mires))]
        {
            let _ = (cache, slot, check);
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn check_entry(&self, prev_entry: JsValue, slot: u32) -> ByValueCheck {
        #[cfg(mires)]
        {
            let changed = if prev_entry.is_undefined() {
                true
            } else {
                let val: &U = *self.inner();
                by_value_changed(mires::js_slot_get(prev_entry, slot), val)
            };
            ByValueCheck { changed }
        }
        #[cfg(not(mires))]
        {
            let _ = (prev_entry, slot);
            ByValueCheck { changed: true }
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn encode_entry(&self, prev_entry: JsValue, slot: u32, check: ByValueCheck) -> JsValue {
        #[cfg(mires)]
        {
            if !check.changed && !prev_entry.is_undefined() {
                mires::js_slot_get(prev_entry, slot)
            } else {
                let val: &U = *self.inner();
                HostBox::new(val.clone()).as_value()
            }
        }
        #[cfg(not(mires))]
        {
            let _ = (prev_entry, slot, check);
            host_stub_value()
        }
    }

    #[inline(always)]
    #[must_use]
    pub const fn eq_tier(&self) -> u8 {
        4
    }
}

// Tier 5: Catch-all single reference bypass (`&[T]`, `&NonEq`, etc.).
impl_memo_eq_untracked!(5, MemoEqRefBypass, &U);

// Tier 6: `Option<&'local U>` and `Vec<&'local U>` bypass before Tier 7's `'static` bound.
impl_memo_eq_untracked!(6, MemoEqOptRefBypass, Option<&U>);
impl_memo_eq_untracked!(6, MemoEqOptRefBypass, Vec<&U>);

// Tier 7: Owned `T: PartialEq + Clone + 'static` (zero-clone hit via `HostBox`).
impl<T: PartialEq + Clone + 'static> MemoEqByValue<'_, T> {
    #[inline(always)]
    #[must_use]
    pub fn check_dep(&self, cache: MemoCache, slot: DepSlot) -> ByValueCheck {
        #[cfg(mires)]
        {
            ByValueCheck {
                changed: by_value_changed(cache.get_raw(slot.index()), self.inner()),
            }
        }
        #[cfg(not(mires))]
        {
            let _ = (cache, slot);
            ByValueCheck { changed: true }
        }
    }

    #[inline(always)]
    pub fn store_dep(&self, cache: MemoCache, slot: DepSlot, check: ByValueCheck) {
        #[cfg(mires)]
        {
            if check.changed {
                cache.set_raw(slot.index(), HostBox::new(self.inner().clone()).as_value());
            }
        }
        #[cfg(not(mires))]
        {
            let _ = (cache, slot, check);
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn check_entry(&self, prev_entry: JsValue, slot: u32) -> ByValueCheck {
        #[cfg(mires)]
        {
            let changed = if prev_entry.is_undefined() {
                true
            } else {
                by_value_changed(mires::js_slot_get(prev_entry, slot), self.inner())
            };
            ByValueCheck { changed }
        }
        #[cfg(not(mires))]
        {
            let _ = (prev_entry, slot);
            ByValueCheck { changed: true }
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn encode_entry(&self, prev_entry: JsValue, slot: u32, check: ByValueCheck) -> JsValue {
        #[cfg(mires)]
        {
            if !check.changed && !prev_entry.is_undefined() {
                mires::js_slot_get(prev_entry, slot)
            } else {
                HostBox::new(self.inner().clone()).as_value()
            }
        }
        #[cfg(not(mires))]
        {
            let _ = (prev_entry, slot, check);
            host_stub_value()
        }
    }

    #[inline(always)]
    #[must_use]
    pub const fn eq_tier(&self) -> u8 {
        7
    }
}

// Tier 8: Final fallback for all other types (`!PartialEq`, `!Clone`, unsized).
impl_memo_eq_untracked!(8, MemoEqFallback, U);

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
        #[cfg(mires)]
        {
            core::mem::ManuallyDrop::into_inner(mires::raw_from_js::<Self>(raw))
        }
        #[cfg(not(mires))]
        {
            raw.read()
        }
    }
}

macro_rules! impl_memo_slot_raw_primitive {
    ($($ty:ty),* $(,)?) => {
        $(
            impl MemoSlot for $ty {
                #[inline(always)]
                fn to_memo_slot(&self) -> JsValue {
                    #[cfg(mires)]
                    {
                        mires::raw_into_js(*self)
                    }
                    #[cfg(not(mires))]
                    {
                        JsValue::erase(*self)
                    }
                }

                #[inline(always)]
                fn from_memo_slot(raw: JsValue) -> Self {
                    #[cfg(mires)]
                    {
                        core::mem::ManuallyDrop::into_inner(mires::raw_from_js::<Self>(raw))
                    }
                    #[cfg(not(mires))]
                    {
                        raw.read()
                    }
                }
            }
        )*
    };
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

impl_memo_slot_raw_primitive!(bool, i8, i16, i32, u8, u16, u32, isize, usize, f32, f64);
impl_memo_slot_primitive!(i64, u64, char);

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

impl<T> MemoSlot for JsArray<T> {
    #[inline(always)]
    fn to_memo_slot(&self) -> JsValue {
        self.as_value()
    }

    #[inline(always)]
    fn from_memo_slot(raw: JsValue) -> Self {
        Self::from_value_unchecked(raw)
    }
}

impl MemoSlot for JsObject {
    #[inline(always)]
    fn to_memo_slot(&self) -> JsValue {
        self.as_value()
    }

    #[inline(always)]
    fn from_memo_slot(raw: JsValue) -> Self {
        Self::from_value_unchecked(raw)
    }
}

impl MemoSlot for HostHandle {
    #[inline(always)]
    fn to_memo_slot(&self) -> JsValue {
        self.as_value()
    }

    #[inline(always)]
    fn from_memo_slot(raw: JsValue) -> Self {
        Self::from_value(raw)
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
    pub fn store_slot(&self, cache: MemoCache, slot: ValueSlot<T>, val: &T) {
        cache.set_raw(slot.index(), val.to_memo_slot());
    }

    /// Priority-1 direct JS slot read (`T::from_memo_slot($[slot])`).
    #[inline(always)]
    #[must_use]
    pub fn load_slot(&self, cache: MemoCache, slot: ValueSlot<T>) -> T {
        T::from_memo_slot(cache.get_raw(slot.index()))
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
    fn store_slot(&self, cache: MemoCache, slot: ValueSlot<T>, val: &T);

    /// Loads and clones `T` from the [`HostBox`] stored at `$[slot]`.
    fn load_slot(&self, cache: MemoCache, slot: ValueSlot<T>) -> T;

    /// Encodes `val.clone()` into a [`HostBox`] [`JsValue`].
    fn encode_slot(&self, val: &T) -> JsValue;

    /// Decodes a [`HostBox`] [`JsValue`] back into a cloned `T`.
    fn decode_slot(&self, raw: JsValue) -> T;

    /// Reports `false` (boxed fallback path).
    fn is_direct_slot(&self) -> bool;
}

impl<T: Clone + 'static> MemoSlotBoxed<T> for MemoSlotProbe<T> {
    #[inline(always)]
    fn store_slot(&self, cache: MemoCache, slot: ValueSlot<T>, val: &T) {
        cache.set_raw(slot.index(), HostBox::new(val.clone()).as_value());
    }

    #[inline(always)]
    fn load_slot(&self, cache: MemoCache, slot: ValueSlot<T>) -> T {
        HostBox::<T>::from_value_unchecked(cache.get_raw(slot.index())).get_cloned()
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

// ---------------------------------------------------------------------------------------------
// 5-tier Deref-chain MemoEvalProbe (`memo_eval_probe`) with PartialEq HostBox retention
// ---------------------------------------------------------------------------------------------

#[doc(hidden)]
#[repr(transparent)]
pub struct MemoEvalFallback<F, T>(Cell<Option<F>>, PhantomData<fn() -> T>);

#[doc(hidden)]
#[repr(transparent)]
pub struct MemoEvalBoxedInner<F, T>(MemoEvalFallback<F, T>);

#[doc(hidden)]
#[repr(transparent)]
pub struct MemoEvalPartialEq<F, T>(MemoEvalBoxedInner<F, T>);

#[doc(hidden)]
#[repr(transparent)]
pub struct MemoEvalDirect<F, T>(MemoEvalPartialEq<F, T>);

/// 5-tier Deref-chain probe wrapping a lazy computation `F: FnOnce() -> T` so macro expansions
/// evaluate and cache expressions of inferred type `T` without type annotations or borrowck issues.
#[repr(transparent)]
pub struct MemoEvalProbe<F, T>(MemoEvalDirect<F, T>);

impl<F, T> Deref for MemoEvalProbe<F, T> {
    type Target = MemoEvalDirect<F, T>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<F, T> Deref for MemoEvalDirect<F, T> {
    type Target = MemoEvalPartialEq<F, T>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<F, T> Deref for MemoEvalPartialEq<F, T> {
    type Target = MemoEvalBoxedInner<F, T>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<F, T> Deref for MemoEvalBoxedInner<F, T> {
    type Target = MemoEvalFallback<F, T>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Wraps a lazy computation `f` into a [`MemoEvalProbe`] whose return type `T` is inferred from `f`.
#[inline(always)]
#[must_use]
pub fn memo_eval_probe<T, F: FnOnce() -> T>(f: F) -> MemoEvalProbe<F, T> {
    MemoEvalProbe(MemoEvalDirect(MemoEvalPartialEq(MemoEvalBoxedInner(
        MemoEvalFallback(Cell::new(Some(f)), PhantomData),
    ))))
}

// Tier 1: Borrowed `&U` and `Option<&U>` bypass — never demands `'static` or touches the cache.
impl<'a, F: FnOnce() -> &'a U, U: ?Sized> MemoEvalProbe<F, &'a U> {
    #[inline(always)]
    #[must_use]
    pub fn eval_slot(&self, _cache: MemoCache, _slot: ValueSlot<&'a U>, _dirty: bool) -> &'a U {
        self.call()
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_direct_eval(&self) -> bool {
        false
    }
}

impl<'a, F: FnOnce() -> Option<&'a U>, U: ?Sized> MemoEvalProbe<F, Option<&'a U>> {
    #[inline(always)]
    #[must_use]
    pub fn eval_slot(
        &self,
        _cache: MemoCache,
        _slot: ValueSlot<Option<&'a U>>,
        _dirty: bool,
    ) -> Option<&'a U> {
        self.call()
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_direct_eval(&self) -> bool {
        false
    }
}

impl<'a, F: FnOnce() -> Vec<&'a U>, U: ?Sized> MemoEvalProbe<F, Vec<&'a U>> {
    #[inline(always)]
    #[must_use]
    pub fn eval_slot(
        &self,
        _cache: MemoCache,
        _slot: ValueSlot<Vec<&'a U>>,
        _dirty: bool,
    ) -> Vec<&'a U> {
        self.call()
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_direct_eval(&self) -> bool {
        false
    }
}

// Tier 2: Direct JS slot storage (`MemoSlot`), zero `HostBox` overhead.
impl<F: FnOnce() -> T, T: MemoSlot> MemoEvalDirect<F, T> {
    #[inline(always)]
    #[must_use]
    pub fn eval_slot(&self, cache: MemoCache, slot: ValueSlot<T>, dirty: bool) -> T {
        if dirty {
            let val = self.call();
            #[cfg(mires)]
            cache.set_raw(slot.index(), val.to_memo_slot());
            #[cfg(not(mires))]
            let _ = (cache, slot);
            val
        } else {
            #[cfg(mires)]
            {
                T::from_memo_slot(cache.get_raw(slot.index()))
            }
            #[cfg(not(mires))]
            {
                let _ = (cache, slot);
                self.call()
            }
        }
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_direct_eval(&self) -> bool {
        true
    }
}

// Tier 3: `PartialEq + Clone + 'static` with `HostBox` identity retention when recomputed value
// equals the previously cached value (skips clone+alloc and preserves `$[slot]` JS `===`).
impl<F: FnOnce() -> T, T: PartialEq + Clone + 'static> MemoEvalPartialEq<F, T> {
    #[inline(always)]
    #[must_use]
    pub fn eval_slot(&self, cache: MemoCache, slot: ValueSlot<T>, dirty: bool) -> T {
        if dirty {
            let val = self.call();
            #[cfg(mires)]
            {
                let prev_raw = cache.get_raw(slot.index());
                let keep_prev = !prev_raw.strictly_equals(memo_sentinel())
                    && HostBox::<T>::from_value_unchecked(prev_raw).with_ref_fn(|p| *p == val);
                if !keep_prev {
                    cache.set_raw(slot.index(), HostBox::new(val.clone()).as_value());
                }
            }
            #[cfg(not(mires))]
            let _ = (cache, slot);
            val
        } else {
            #[cfg(mires)]
            {
                HostBox::<T>::from_value_unchecked(cache.get_raw(slot.index())).get_cloned()
            }
            #[cfg(not(mires))]
            {
                let _ = (cache, slot);
                self.call()
            }
        }
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_direct_eval(&self) -> bool {
        false
    }
}

// Tier 4: `Clone + 'static` boxed storage without `PartialEq`.
impl<F: FnOnce() -> T, T: Clone + 'static> MemoEvalBoxedInner<F, T> {
    #[inline(always)]
    #[must_use]
    pub fn eval_slot(&self, cache: MemoCache, slot: ValueSlot<T>, dirty: bool) -> T {
        if dirty {
            let val = self.call();
            #[cfg(mires)]
            cache.set_raw(slot.index(), HostBox::new(val.clone()).as_value());
            #[cfg(not(mires))]
            let _ = (cache, slot);
            val
        } else {
            #[cfg(mires)]
            {
                HostBox::<T>::from_value_unchecked(cache.get_raw(slot.index())).get_cloned()
            }
            #[cfg(not(mires))]
            {
                let _ = (cache, slot);
                self.call()
            }
        }
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_direct_eval(&self) -> bool {
        false
    }
}

// Tier 5: Catch-all fallback for `!Clone` owned values — evaluates directly without caching.
impl<F: FnOnce() -> T, T> MemoEvalFallback<F, T> {
    #[inline(always)]
    fn call(&self) -> T {
        let f = self
            .0
            .take()
            .expect("invariant: MemoEvalProbe evaluated more than once");
        f()
    }

    #[inline(always)]
    #[must_use]
    pub fn eval_slot(&self, _cache: MemoCache, _slot: ValueSlot<T>, _dirty: bool) -> T {
        self.call()
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_direct_eval(&self) -> bool {
        false
    }
}

/// Marker trait retained for backwards compatibility with macro prologues importing
/// `MemoEvalBoxed as _`; [`MemoEvalProbe`] now dispatches through its 5-tier `Deref` chain.
pub trait MemoEvalBoxed<T> {}

// ---------------------------------------------------------------------------------------------
// Zero-sized 5-tier Deref-chain MemoEvalProbeFor (`memo_eval_probe_for`) — zero Cell/Option/panic
// ---------------------------------------------------------------------------------------------

#[doc(hidden)]
#[repr(transparent)]
pub struct MemoEvalForFallback<T>(PhantomData<fn() -> T>);

#[doc(hidden)]
#[repr(transparent)]
pub struct MemoEvalForBoxed<T>(MemoEvalForFallback<T>);

#[doc(hidden)]
#[repr(transparent)]
pub struct MemoEvalForPartialEq<T>(MemoEvalForBoxed<T>);

#[doc(hidden)]
#[repr(transparent)]
pub struct MemoEvalForDirect<T>(MemoEvalForPartialEq<T>);

/// Zero-sized 5-tier Deref-chain probe for evaluating and caching a closure `f: FnOnce() -> T`
/// passed by value to [`eval_slot`](Self::eval_slot), avoiding `Cell<Option<F>>` boxing and panic
/// branches.
#[repr(transparent)]
pub struct MemoEvalProbeFor<T>(MemoEvalForDirect<T>);

impl<T> Deref for MemoEvalProbeFor<T> {
    type Target = MemoEvalForDirect<T>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> Deref for MemoEvalForDirect<T> {
    type Target = MemoEvalForPartialEq<T>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> Deref for MemoEvalForPartialEq<T> {
    type Target = MemoEvalForBoxed<T>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> Deref for MemoEvalForBoxed<T> {
    type Target = MemoEvalForFallback<T>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Returns a zero-sized [`MemoEvalProbeFor<T>`] whose return type `T` is inferred from `_f`.
#[inline(always)]
#[must_use]
pub const fn memo_eval_probe_for<T, F: FnOnce() -> T>(_f: &F) -> MemoEvalProbeFor<T> {
    MemoEvalProbeFor(MemoEvalForDirect(MemoEvalForPartialEq(MemoEvalForBoxed(
        MemoEvalForFallback(PhantomData),
    ))))
}

impl<'a, U: ?Sized> MemoEvalProbeFor<&'a U> {
    #[inline(always)]
    #[must_use]
    pub fn eval_slot<F: FnOnce() -> &'a U>(
        &self,
        _cache: MemoCache,
        _slot: ValueSlot<&'a U>,
        _dirty: bool,
        f: F,
    ) -> &'a U {
        f()
    }
}

impl<'a, U: ?Sized> MemoEvalProbeFor<Option<&'a U>> {
    #[inline(always)]
    #[must_use]
    pub fn eval_slot<F: FnOnce() -> Option<&'a U>>(
        &self,
        _cache: MemoCache,
        _slot: ValueSlot<Option<&'a U>>,
        _dirty: bool,
        f: F,
    ) -> Option<&'a U> {
        f()
    }
}

impl<'a, U: ?Sized> MemoEvalProbeFor<Vec<&'a U>> {
    #[inline(always)]
    #[must_use]
    pub fn eval_slot<F: FnOnce() -> Vec<&'a U>>(
        &self,
        _cache: MemoCache,
        _slot: ValueSlot<Vec<&'a U>>,
        _dirty: bool,
        f: F,
    ) -> Vec<&'a U> {
        f()
    }
}

impl<T: MemoSlot> MemoEvalForDirect<T> {
    #[inline(always)]
    #[must_use]
    pub fn eval_slot<F: FnOnce() -> T>(
        &self,
        cache: MemoCache,
        slot: ValueSlot<T>,
        dirty: bool,
        f: F,
    ) -> T {
        if dirty {
            let val = f();
            #[cfg(mires)]
            cache.set_raw(slot.index(), val.to_memo_slot());
            #[cfg(not(mires))]
            let _ = (cache, slot);
            val
        } else {
            #[cfg(mires)]
            {
                T::from_memo_slot(cache.get_raw(slot.index()))
            }
            #[cfg(not(mires))]
            {
                let _ = (cache, slot);
                f()
            }
        }
    }
}

impl<T: PartialEq + Clone + 'static> MemoEvalForPartialEq<T> {
    #[inline(always)]
    #[must_use]
    pub fn eval_slot<F: FnOnce() -> T>(
        &self,
        cache: MemoCache,
        slot: ValueSlot<T>,
        dirty: bool,
        f: F,
    ) -> T {
        if dirty {
            let val = f();
            #[cfg(mires)]
            {
                let prev_raw = cache.get_raw(slot.index());
                let keep_prev = !prev_raw.strictly_equals(memo_sentinel())
                    && HostBox::<T>::from_value_unchecked(prev_raw).with_ref_fn(|p| *p == val);
                if !keep_prev {
                    cache.set_raw(slot.index(), HostBox::new(val.clone()).as_value());
                }
            }
            #[cfg(not(mires))]
            let _ = (cache, slot);
            val
        } else {
            #[cfg(mires)]
            {
                HostBox::<T>::from_value_unchecked(cache.get_raw(slot.index())).get_cloned()
            }
            #[cfg(not(mires))]
            {
                let _ = (cache, slot);
                f()
            }
        }
    }
}

impl<T: Clone + 'static> MemoEvalForBoxed<T> {
    #[inline(always)]
    #[must_use]
    pub fn eval_slot<F: FnOnce() -> T>(
        &self,
        cache: MemoCache,
        slot: ValueSlot<T>,
        dirty: bool,
        f: F,
    ) -> T {
        if dirty {
            let val = f();
            #[cfg(mires)]
            cache.set_raw(slot.index(), HostBox::new(val.clone()).as_value());
            #[cfg(not(mires))]
            let _ = (cache, slot);
            val
        } else {
            #[cfg(mires)]
            {
                HostBox::<T>::from_value_unchecked(cache.get_raw(slot.index())).get_cloned()
            }
            #[cfg(not(mires))]
            {
                let _ = (cache, slot);
                f()
            }
        }
    }
}

impl<T> MemoEvalForFallback<T> {
    #[inline(always)]
    #[must_use]
    pub fn eval_slot<F: FnOnce() -> T>(
        &self,
        _cache: MemoCache,
        _slot: ValueSlot<T>,
        _dirty: bool,
        f: F,
    ) -> T {
        f()
    }
}
