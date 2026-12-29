//! Typed React 19 hooks (`use_state`, `use_effect`, `use_layout_effect`, `use_memo`,
//! `use_callback`, `use_reducer`, `use_transition`, `use_deferred_value`,
//! `use_sync_external_store`, `use_promise`, `use_context_value`, `use_ref`, `use_dom_ref`,
//! `use_id`, and `Context` / `create_context` / `use_context`).

use alloc::boxed::Box;
#[cfg(not(mires))]
use alloc::rc::Rc;
use alloc::string::String;
use core::marker::PhantomData;

use mires::{
    js_bindings, js_opaque, HostBox, HostHandle, HostValue, JsArray, JsFn, JsString, JsValue,
    TypedPromise,
};

use crate::element::{Element, IntoPropValue, IntoReactNode};
use crate::events::Callback;
use crate::style::Style;

/// Copyable read handle for a value stored in React state via [`use_state`], [`use_reducer`],
/// [`use_sync_external_store`], or read via [`use_context`].
///
/// Implements [`Copy`] unconditionally regardless of `T`, so it can be captured freely by multiple
/// closures and event handlers without `.clone()`.
#[cfg(mires)]
pub struct State<T>(HostHandle, PhantomData<fn() -> T>);

/// Copyable read handle for a value stored in React state via [`use_state`], [`use_reducer`],
/// [`use_sync_external_store`], or read via [`use_context`].
#[cfg(not(mires))]
pub struct State<T>(crate::native_arena::ArenaKey, PhantomData<fn() -> T>);

impl<T> Clone for State<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for State<T> {}

impl<T: 'static> State<T> {
    /// Borrows the state value immutably for the duration of `f`.
    #[inline(always)]
    pub fn with<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        #[cfg(mires)]
        {
            HostBox::<T>::from_value_unchecked(self.0.as_value()).with_ref(f)
        }
        #[cfg(not(mires))]
        {
            let boxed: HostBox<T> = crate::native_arena::get_cloned(self.0);
            boxed.with_ref(f)
        }
    }

    /// Clones and returns the current state value.
    #[inline(always)]
    #[must_use]
    pub fn get(&self) -> T
    where
        T: Clone,
    {
        #[cfg(mires)]
        {
            HostBox::<T>::from_value_unchecked(self.0.as_value()).get_cloned()
        }
        #[cfg(not(mires))]
        {
            let boxed: HostBox<T> = crate::native_arena::get_cloned(self.0);
            boxed.get_cloned()
        }
    }

    #[inline(always)]
    pub(crate) fn from_box_inner(boxed: HostBox<T>) -> Self {
        #[cfg(mires)]
        {
            Self(HostHandle::from_value(boxed.as_value()), PhantomData)
        }
        #[cfg(not(mires))]
        {
            Self(crate::native_arena::insert(boxed), PhantomData)
        }
    }

    #[cfg(all(mires, feature = "ssr"))]
    #[inline(always)]
    pub(crate) fn from_raw_box(boxed: HostBox<T>) -> Self {
        Self::from_box_inner(boxed)
    }

    #[cfg(mires)]
    #[inline(always)]
    pub(crate) fn from_raw_value(raw: JsValue) -> Self {
        Self(HostHandle::from_value(raw), PhantomData)
    }

    #[cfg(test)]
    pub(crate) fn from_box(boxed: HostBox<T>) -> Self {
        Self::from_box_inner(boxed)
    }
}

impl<T> State<T> {
    #[inline(always)]
    pub(crate) fn dep_value(&self) -> JsValue {
        #[cfg(mires)]
        {
            self.0.as_value()
        }
        #[cfg(not(mires))]
        {
            HostHandle::__host_stub(0).as_value()
        }
    }
}

/// Copyable React state setter returned by [`use_state`].
///
/// Implements `Copy` unconditionally regardless of `T`, so it can be captured freely by multiple
/// event handlers without `.clone()`.
#[cfg(mires)]
pub struct StateSetter<T>(JsFn<(JsValue,), ()>, PhantomData<fn(T)>);

/// Copyable React state setter returned by [`use_state`].
#[cfg(not(mires))]
pub struct StateSetter<T>(Option<JsFn<(JsValue,), ()>>, PhantomData<fn(T)>);

impl<T> Clone for StateSetter<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for StateSetter<T> {}

/// Classifies known Rust scalar / `String` / `Option<scalar|String>` state types that release
/// `unbox_scalar` unboxes so `dev` builds can perform type-safe React state bailout WITHOUT
/// duck-typing arbitrary `JsValue` objects (`{ TAG }`, `{ s, cap }`) and WITHOUT suppressing
/// re-renders for `()` (`StateSetter<()>::set(())`).
#[cfg(any(test, all(mires, debug_assertions)))]
#[inline(always)]
fn dev_state_eq_mode<T: 'static>() -> u8 {
    use core::any::TypeId;
    let tid = TypeId::of::<T>();
    if tid == TypeId::of::<bool>()
        || tid == TypeId::of::<char>()
        || tid == TypeId::of::<i8>()
        || tid == TypeId::of::<i16>()
        || tid == TypeId::of::<i32>()
        || tid == TypeId::of::<u8>()
        || tid == TypeId::of::<u16>()
        || tid == TypeId::of::<u32>()
        || tid == TypeId::of::<isize>()
        || tid == TypeId::of::<usize>()
        || tid == TypeId::of::<i64>()
        || tid == TypeId::of::<u64>()
        || tid == TypeId::of::<f32>()
        || tid == TypeId::of::<f64>()
        || tid == TypeId::of::<&'static str>()
    {
        1
    } else if tid == TypeId::of::<alloc::string::String>() {
        2
    } else if tid == TypeId::of::<Option<bool>>()
        || tid == TypeId::of::<Option<char>>()
        || tid == TypeId::of::<Option<i8>>()
        || tid == TypeId::of::<Option<i16>>()
        || tid == TypeId::of::<Option<i32>>()
        || tid == TypeId::of::<Option<u8>>()
        || tid == TypeId::of::<Option<u16>>()
        || tid == TypeId::of::<Option<u32>>()
        || tid == TypeId::of::<Option<isize>>()
        || tid == TypeId::of::<Option<usize>>()
        || tid == TypeId::of::<Option<i64>>()
        || tid == TypeId::of::<Option<u64>>()
        || tid == TypeId::of::<Option<f32>>()
        || tid == TypeId::of::<Option<f64>>()
        || tid == TypeId::of::<Option<&'static str>>()
    {
        3
    } else if tid == TypeId::of::<Option<alloc::string::String>>() {
        4
    } else {
        0
    }
}

#[cfg(all(mires, debug_assertions))]
#[inline(always)]
fn dev_box_val_eq_fn() -> JsFn<(JsValue, JsValue, u8), bool> {
    mires::js_once(|| {
        mires::js!(
            r#"(() => {
  const H = Object.prototype.hasOwnProperty;
  const sameNativeStr = (a, b) =>
    a !== null && b !== null && typeof a === "object" && typeof b === "object"
      && H.call(a, "s") && H.call(a, "cap") && H.call(b, "s") && H.call(b, "cap")
      && typeof a.s === "string" && typeof b.s === "string"
      && typeof a.cap === "number" && typeof b.cap === "number"
      && a.s === b.s && a.cap === b.cap;
  const sameTagged = (a, b, isStr) => {
    if (Object.is(a, b)) return true;
    if (a === null || b === null || typeof a !== "object" || typeof b !== "object") return false;
    if (!H.call(a, "TAG") || !H.call(b, "TAG") || a.TAG !== b.TAG) return false;
    const hasA = H.call(a, "_0");
    const hasB = H.call(b, "_0");
    if (hasA !== hasB) return false;
    if (!hasA) return true;
    return isStr ? sameNativeStr(a._0, b._0) : Object.is(a._0, b._0);
  };
  return (prevBox, nextBox, mode) => {
    if (Object.is(prevBox, nextBox)) return true;
    if (!prevBox || !nextBox || typeof prevBox.$b !== "number" || typeof nextBox.$b !== "number") {
      return false;
    }
    if (prevBox.$b === -2 || nextBox.$b === -2) return false;
    const a = prevBox.$v;
    const b = nextBox.$v;
    if (mode === 1) return Object.is(a, b);
    if (mode === 2) return sameNativeStr(a, b);
    if (mode === 3) return sameTagged(a, b, false);
    if (mode === 4) return sameTagged(a, b, true);
    return false;
  };
})()"#
        )
        .read()
    })
}

#[cfg(all(mires, debug_assertions))]
#[inline(always)]
fn same_dev_box_val<T: 'static>(prev_box: JsValue, next_box: JsValue) -> bool {
    let mode = dev_state_eq_mode::<T>();
    if mode == 0 {
        return false;
    }
    dev_box_val_eq_fn().call3(prev_box, next_box, mode)
}

#[cfg(all(mires, debug_assertions))]
#[inline(always)]
fn make_dev_set_bailout_updater(next_box: JsValue, mode: u8) -> JsValue {
    let factory: JsFn<(JsValue, JsValue, u8), JsValue> = mires::js_once(|| {
        mires::js!(
            r#"(eq, nextBox, mode) => (prevBox) => eq(prevBox, nextBox, mode) ? prevBox : nextBox"#
        )
        .read()
    });
    factory.call3(dev_box_val_eq_fn().as_value(), next_box, mode)
}

impl<T: 'static> StateSetter<T> {
    /// Schedules a React state update replacing the state with `next`.
    #[inline(always)]
    pub fn set(&self, next: T) {
        #[cfg(all(mires, debug_assertions))]
        {
            let next_box = HostBox::new(next).as_value();
            let mode = dev_state_eq_mode::<T>();
            if mode == 0 {
                self.0.call1(next_box);
            } else {
                self.0.call1(make_dev_set_bailout_updater(next_box, mode));
            }
        }
        #[cfg(all(mires, not(debug_assertions)))]
        {
            self.0.call1(HostBox::new(next).as_value());
        }
        #[cfg(not(mires))]
        {
            if let Some(f) = self.0 {
                f.call1(HostBox::new(next).as_value());
            }
        }
    }

    /// Schedules a functional React state update computing the next state from the latest value.
    ///
    /// Because `f` borrows the previous value immutably (`&T`), updates remain immune to stale
    /// closures and React StrictMode double-invocation.
    #[inline(always)]
    pub fn update(&self, f: impl Fn(&T) -> T + 'static) {
        #[cfg(all(mires, debug_assertions))]
        {
            let updater: JsFn<(JsValue,), JsValue> = JsFn::new(move |prev: JsValue| {
                let next = HostBox::<T>::from_value_unchecked(prev).with_ref_fn(&f);
                let next_box = HostBox::new(next).as_value();
                if same_dev_box_val::<T>(prev, next_box) {
                    prev
                } else {
                    next_box
                }
            });
            self.0.call1(updater.into());
        }
        #[cfg(all(mires, not(debug_assertions)))]
        {
            let updater: JsFn<(JsValue,), JsValue> = JsFn::new(move |prev: JsValue| {
                let next = HostBox::<T>::from_value_unchecked(prev).with_ref_fn(&f);
                HostBox::new(next).as_value()
            });
            self.0.call1(updater.into());
        }
        #[cfg(not(mires))]
        {
            if let Some(setter) = self.0 {
                let updater: JsFn<(JsValue,), JsValue> = JsFn::new(move |prev: JsValue| {
                    let next = HostBox::<T>::from_value_unchecked(prev).with_ref_fn(&f);
                    HostBox::new(next).as_value()
                });
                setter.call1(updater.into());
            }
        }
    }
}

impl<T> StateSetter<T> {
    #[inline(always)]
    #[must_use]
    pub(crate) fn from_raw_fn(f: JsFn<(JsValue,), ()>) -> Self {
        #[cfg(mires)]
        {
            Self(f, PhantomData)
        }
        #[cfg(not(mires))]
        {
            Self(Some(f), PhantomData)
        }
    }

    #[cfg(not(mires))]
    #[inline(always)]
    #[must_use]
    pub(crate) fn noop_host() -> Self {
        Self(None, PhantomData)
    }

    #[inline(always)]
    pub(crate) fn dep_value(&self) -> JsValue {
        #[cfg(mires)]
        {
            self.0.as_value()
        }
        #[cfg(not(mires))]
        {
            HostHandle::__host_stub(0).as_value()
        }
    }
}

/// Typed, `Copy` zero-cost carrier over a module-cached `React.useState` lazy initializer thunk
/// (`JsFn<(), JsValue>`), preserving `T` through `mires::js_once` for full bidirectional Rust type
/// inference.
#[doc(hidden)]
#[cfg(mires)]
#[repr(transparent)]
pub struct StateInitThunk<T>(JsFn<(), JsValue>, PhantomData<fn() -> T>);

/// Typed, `Copy` carrier over a `React.useState` lazy initializer thunk on native host targets.
#[doc(hidden)]
#[cfg(not(mires))]
pub struct StateInitThunk<T>(crate::native_arena::ArenaKey, PhantomData<fn() -> T>);

impl<T> Clone for StateInitThunk<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for StateInitThunk<T> {}

/// Wraps a zero-capture `use_state` initializer into a cacheable [`StateInitThunk<T>`] suitable
/// for hoisting inside `mires::js_once`.
#[doc(hidden)]
#[inline(always)]
#[must_use]
pub fn make_state_init_thunk<T: 'static>(init: impl Fn() -> T + 'static) -> StateInitThunk<T> {
    #[cfg(mires)]
    {
        StateInitThunk(
            JsFn::new(move || HostBox::new(init()).as_value()),
            PhantomData,
        )
    }
    #[cfg(not(mires))]
    {
        let f: Rc<dyn Fn() -> T> = Rc::new(init);
        StateInitThunk(crate::native_arena::insert(f), PhantomData)
    }
}

#[cfg(mires)]
#[inline(never)]
fn react_use_state_or_ssr(lazy_init: JsFn<(), JsValue>) -> JsValue {
    #[cfg(feature = "ssr")]
    if crate::ssr::is_ssr_active() {
        return mires::js_arr2(lazy_init.call0(), crate::ssr::noop_setter_fn().as_value());
    }
    react_use_state(lazy_init)
}

/// Declares a piece of React component state using a pre-allocated (typically `mires::js_once`-cached)
/// [`StateInitThunk<T>`], allocating zero JS closures on re-renders.
#[doc(hidden)]
#[inline(always)]
#[must_use]
pub fn use_state_with_thunk<T: 'static>(
    lazy_init: StateInitThunk<T>,
) -> (State<T>, StateSetter<T>) {
    #[cfg(mires)]
    {
        let pair = react_use_state_or_ssr(lazy_init.0);
        let raw_box = mires::js_slot_get(pair, 0);
        let raw_setter = mires::js_slot_get(pair, 1);
        (
            State::from_raw_value(raw_box),
            StateSetter::from_raw_fn(raw_setter.read()),
        )
    }
    #[cfg(not(mires))]
    {
        let f: Rc<dyn Fn() -> T> = crate::native_arena::get_cloned(lazy_init.0);
        (
            State::from_box_inner(HostBox::new(f())),
            StateSetter::noop_host(),
        )
    }
}

#[inline(always)]
pub(crate) const fn init_needs_drop<F>() -> bool {
    core::mem::needs_drop::<F>()
}

#[inline(always)]
fn call_react_use_state<T: 'static, F: Fn() -> T + 'static>(init: F) -> JsValue {
    if const { !init_needs_drop::<F>() } {
        // Non-Drop `'static` initializers carry no drop glue or `FinalizationRegistry` entry, so
        // passing a direct `JsFn::new` avoids `with_scoped` wrapper overhead and keeps the direct
        // `react_use_state` call visible to hook-stability analysis.
        let lazy_init = JsFn::new(move || HostBox::new(init()).as_value());
        react_use_state(lazy_init)
    } else {
        JsFn::<(), JsValue>::with_scoped(|| HostBox::new(init()).as_value(), react_use_state)
    }
}

/// Declares a piece of React component state initialized lazily by `init` (`React.useState`).
#[must_use]
pub fn use_state<T: 'static>(init: impl Fn() -> T + 'static) -> (State<T>, StateSetter<T>) {
    #[cfg(all(mires, feature = "ssr"))]
    if crate::ssr::is_ssr_active() {
        return (
            State::from_box_inner(HostBox::new(init())),
            StateSetter::from_raw_fn(crate::ssr::noop_setter_fn()),
        );
    }
    let pair = call_react_use_state(init);
    let raw_box = mires::js_slot_get(pair, 0);
    let raw_setter = mires::js_slot_get(pair, 1);
    (
        State::from_box_inner(HostBox::<T>::from_value_unchecked(raw_box)),
        StateSetter::from_raw_fn(raw_setter.read()),
    )
}

/// Copyable React reducer dispatch handle returned by [`use_reducer`].
pub struct Dispatch<A>(JsFn<(JsValue,), ()>, PhantomData<fn(A)>);

impl<A> Clone for Dispatch<A> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<A> Copy for Dispatch<A> {}

impl<A: 'static> Dispatch<A> {
    /// Dispatches `action` to the reducer registered via [`use_reducer`].
    pub fn dispatch(&self, action: A) {
        self.0.call1(HostBox::new(action).as_value());
    }
}

impl<A> Dispatch<A> {
    #[inline(always)]
    pub(crate) fn dep_value(&self) -> JsValue {
        #[cfg(mires)]
        {
            self.0.as_value()
        }
        #[cfg(not(mires))]
        {
            HostHandle::__host_stub(0).as_value()
        }
    }
}

#[inline(always)]
fn call_react_use_reducer<S: 'static, F: Fn() -> S + 'static>(
    reducer_js: JsFn<(JsValue, JsValue), JsValue>,
    init: F,
) -> JsValue {
    if const { !init_needs_drop::<F>() } {
        let init_js = JsFn::new(move |_: JsValue| HostBox::new(init()).as_value());
        react_use_reducer(reducer_js, JsValue::null(), init_js)
    } else {
        JsFn::<(JsValue,), JsValue>::with_scoped(
            |_: JsValue| HostBox::new(init()).as_value(),
            |init_js| react_use_reducer(reducer_js, JsValue::null(), init_js),
        )
    }
}

/// Declares state managed by a pure reducer function (`React.useReducer`).
///
/// Both state `&S` and action `&A` are borrowed immutably so the reducer stays safe under React
/// StrictMode double-invocation without requiring `Clone`.
#[must_use]
pub fn use_reducer<S: 'static, A: 'static>(
    reducer: impl Fn(&S, &A) -> S + 'static,
    init: impl Fn() -> S + 'static,
) -> (State<S>, Dispatch<A>) {
    #[cfg(all(mires, feature = "ssr"))]
    if crate::ssr::is_ssr_active() {
        return (
            State::from_box_inner(HostBox::new(init())),
            Dispatch(crate::ssr::noop_setter_fn(), PhantomData),
        );
    }
    let reducer_js = JsFn::new(move |prev_box: JsValue, action_box: JsValue| {
        let next = HostBox::<S>::from_value_unchecked(prev_box).with_ref(|s| {
            HostBox::<A>::from_value_unchecked(action_box).with_ref(|a| reducer(s, a))
        });
        HostBox::new(next).as_value()
    });
    let pair = call_react_use_reducer(reducer_js, init);
    let raw_state = mires::js_slot_get(pair, 0);
    let raw_dispatch = mires::js_slot_get(pair, 1);
    (
        State::from_box_inner(HostBox::<S>::from_value_unchecked(raw_state)),
        Dispatch(raw_dispatch.read(), PhantomData),
    )
}

/// Copyable handle returned by [`use_transition`] that schedules non-blocking state updates.
#[derive(Clone, Copy)]
pub struct TransitionStarter(JsFn<(JsValue,), ()>);

impl TransitionStarter {
    /// Marks state updates performed inside `f` as a non-urgent React transition.
    pub fn start(&self, f: impl FnOnce() + 'static) {
        let cb: JsFn<(), ()> = JsFn::new_once(f);
        self.0.call1(cb.into());
    }

    #[inline(always)]
    pub(crate) fn dep_value(&self) -> JsValue {
        #[cfg(mires)]
        {
            self.0.as_value()
        }
        #[cfg(not(mires))]
        {
            HostHandle::__host_stub(0).as_value()
        }
    }
}

/// Returns `(is_pending, start_transition)` for non-blocking React 19 UI updates
/// (`React.useTransition`).
#[must_use]
pub fn use_transition() -> (bool, TransitionStarter) {
    #[cfg(all(mires, feature = "ssr"))]
    if crate::ssr::is_ssr_active() {
        return (false, TransitionStarter(crate::ssr::noop_setter_fn()));
    }
    let pair = react_use_transition();
    let is_pending = mires::js_slot_get(pair, 0).is_truthy();
    let raw_start = mires::js_slot_get(pair, 1);
    (is_pending, TransitionStarter(raw_start.read()))
}

/// Values whose React identity can be deferred across renders via [`use_deferred_value`].
pub trait Deferrable: Sized {
    #[doc(hidden)]
    fn defer(self) -> Self;
}

impl<T: 'static> Deferrable for State<T> {
    fn defer(self) -> Self {
        #[cfg(mires)]
        {
            let raw = react_use_deferred_value(self.dep_value());
            State::from_raw_value(raw)
        }
        #[cfg(not(mires))]
        {
            let _ = react_use_deferred_value(self.dep_value());
            self
        }
    }
}

impl<T: 'static> Deferrable for Memo<T> {
    fn defer(self) -> Self {
        #[cfg(mires)]
        {
            let raw = react_use_deferred_value(self.dep_value());
            Memo::from_raw_value(raw)
        }
        #[cfg(not(mires))]
        {
            let _ = react_use_deferred_value(self.dep_value());
            self
        }
    }
}

impl Deferrable for String {
    fn defer(self) -> Self {
        let raw = react_use_deferred_value(JsValue::erase(self.as_str()));
        raw.read::<JsString>().to_rust_string()
    }
}

impl Deferrable for JsString {
    fn defer(self) -> Self {
        react_use_deferred_value(self.as_value()).read()
    }
}

impl Deferrable for JsValue {
    fn defer(self) -> Self {
        react_use_deferred_value(self)
    }
}

macro_rules! impl_deferrable_primitive {
    ($($ty:ty),* $(,)?) => {
        $(
            impl Deferrable for $ty {
                fn defer(self) -> Self {
                    react_use_deferred_value(JsValue::erase(self)).read()
                }
            }
        )*
    };
}

impl_deferrable_primitive!(bool, i8, i16, i32, isize, u8, u16, u32, usize, f32, f64);

/// Defers updating a part of the UI until higher-priority renders finish
/// (`React.useDeferredValue`).
#[must_use]
pub fn use_deferred_value<T: Deferrable>(value: T) -> T {
    #[cfg(feature = "ssr")]
    if crate::ssr::is_ssr_active() {
        return value;
    }
    value.defer()
}

#[inline(always)]
fn use_latest_ref<T: 'static>(value: T) -> Ref<T> {
    let mut slot = Some(value);
    let r = use_ref(|| {
        slot.take()
            .expect("use_ref initializer runs at most once on mount")
    });
    if let Some(latest) = slot {
        r.set(latest);
    }
    r
}

#[inline(always)]
fn use_stable_js_fn<A, R>(init: impl FnOnce() -> JsFn<A, R>) -> JsValue {
    let ref_obj = react_use_ref(JsValue::null());
    let current = mires::js_prop_get(ref_obj, "current");
    if current.is_null() || current.is_undefined() {
        let val = init().as_value();
        mires::js_prop_set(ref_obj, "current", val);
        val
    } else {
        current
    }
}

#[inline(always)]
fn use_cached_snapshot_fn<T: PartialEq + 'static>(
    get_snapshot: impl Fn() -> T + 'static,
) -> JsValue {
    let cached: Ref<Option<State<T>>> = use_ref(|| None);
    let snapshot_ref = use_latest_ref(get_snapshot);
    use_stable_js_fn(|| {
        JsFn::new(move || -> JsValue {
            let next = snapshot_ref.with_ref(|f| f());
            if let Some(prev) = cached.with_ref(|slot| *slot) {
                if prev.with(|p| *p == next) {
                    return prev.dep_value();
                }
            }
            let fresh = State::from_box_inner(HostBox::new(next));
            cached.set(Some(fresh));
            fresh.dep_value()
        })
    })
}

#[inline(always)]
pub(crate) const fn subscriber_is_stateless<Sub>() -> bool {
    core::mem::size_of::<Sub>() == 0
}

#[inline(always)]
fn wrap_subscribe_result(unsub: Option<Box<dyn FnOnce()>>) -> JsValue {
    match unsub {
        Some(unsub) => JsFn::<(), ()>::new_once(unsub).as_value(),
        None => JsValue::undefined(),
    }
}

#[inline(always)]
fn make_subscribe_js_fn<Sub: Fn(Callback<()>) -> Option<Box<dyn FnOnce()>> + 'static>(
    subscribe: Sub,
) -> JsFn<(JsValue,), JsValue> {
    JsFn::new(move |on_store_change: JsValue| -> JsValue {
        let notify = Callback::new(move |()| {
            let _ = mires::invoke(on_store_change, JsValue::undefined(), &[]);
        });
        wrap_subscribe_result(subscribe(notify))
    })
}

#[cfg(mires)]
#[inline(always)]
fn same_boxed_subscriber_val(prev_box: JsValue, next_val: JsValue) -> bool {
    let cmp: JsFn<(JsValue, JsValue), bool> = mires::js_once(|| {
        mires::js!(
            r#"(() => {
  const H = Object.prototype.hasOwnProperty;
  const P = Object.prototype;
  const isPlain = (x) =>
    x !== null && typeof x === "object" && Object.getPrototypeOf(x) === P;
  const samePtrSlot = (a, b) => {
    if (!H.call(a, "$b") || !H.call(a, "$o") || !H.call(b, "$b") || !H.call(b, "$o")) {
      return false;
    }
    const ka = Object.keys(a);
    const kb = Object.keys(b);
    if (ka.length !== kb.length) return false;
    for (let i = 0; i < ka.length; i++) {
      const k = ka[i];
      if (!H.call(b, k) || !Object.is(a[k], b[k])) return false;
    }
    return true;
  };
  const samePtrChain = (a, b, depth) => {
    // Only treat a `{ ptr }` / `{ pointer }` chain as identical when it terminates in a genuine
    // Mires pointer slot (`{ $b, $o }`), never on arbitrary JS objects such as `{ ptr: 1 }` or
    // distinct host objects sharing an inner reference.
    if (depth <= 0 || !isPlain(a) || !isPlain(b)) return false;
    if (samePtrSlot(a, b)) return true;
    const ka = Object.keys(a);
    const kb = Object.keys(b);
    if (ka.length !== kb.length) return false;
    let ptrKey = null;
    for (let i = 0; i < ka.length; i++) {
      const k = ka[i];
      if (!H.call(b, k)) return false;
      if (k === "ptr" || k === "pointer") {
        if (ptrKey !== null) return false;
        ptrKey = k;
      } else if (a[k] !== undefined || b[k] !== undefined) {
        return false;
      }
    }
    return ptrKey !== null && samePtrChain(a[ptrKey], b[ptrKey], depth - 1);
  };
  const sameUpvar = (a, b) => {
    if (Object.is(a, b)) return true;
    if (!isPlain(a) || !isPlain(b)) return false;
    return samePtrChain(a, b, 3);
  };
  return (prevBox, nextVal) => {
    if (!prevBox || typeof prevBox.$b !== "number" || prevBox.$b === -2) {
      return false;
    }
    const a = prevBox.$v;
    if (Object.is(a, nextVal)) return true;
    if (Array.isArray(a) && Array.isArray(nextVal)) {
      const n = a.length;
      if (n !== nextVal.length) return false;
      for (let i = 0; i < n; i++) {
        if (!sameUpvar(a[i], nextVal[i])) return false;
      }
      return true;
    }
    return sameUpvar(a, nextVal);
  };
})()"#
        )
        .read()
    });
    cmp.call2(prev_box, next_val)
}

#[cfg(mires)]
#[inline(always)]
fn use_cached_capturing_subscribe_js<
    Sub: Fn(Callback<()>) -> Option<Box<dyn FnOnce()>> + 'static,
>(
    subscribe: Sub,
) -> JsValue {
    let ref_obj = react_use_ref(JsValue::null());
    let prev = mires::js_prop_get(ref_obj, "current");
    let raw_next = mires::opaque_into_js(subscribe);
    if !prev.is_null() && !prev.is_undefined() {
        let prev_box_val = mires::js_slot_get(prev, 0);
        if same_boxed_subscriber_val(prev_box_val, raw_next) {
            drop(core::mem::ManuallyDrop::into_inner(
                mires::opaque_from_js::<Sub>(raw_next),
            ));
            return mires::js_slot_get(prev, 1);
        }
    }
    let subscribe: Sub =
        core::mem::ManuallyDrop::into_inner(mires::opaque_from_js::<Sub>(raw_next));
    let next_box = HostBox::new(subscribe);
    let sub_box = next_box.clone();
    let js_fn = JsFn::new(move |on_store_change: JsValue| -> JsValue {
        sub_box.with_ref(|sub| {
            let notify = Callback::new(move |()| {
                let _ = mires::invoke(on_store_change, JsValue::undefined(), &[]);
            });
            wrap_subscribe_result(sub(notify))
        })
    })
    .as_value();
    mires::js_prop_set(
        ref_obj,
        "current",
        mires::js_arr2(next_box.as_value(), js_fn),
    );
    js_fn
}

#[inline(always)]
fn use_subscribe_js<Sub: Fn(Callback<()>) -> Option<Box<dyn FnOnce()>> + 'static>(
    subscribe: Sub,
) -> JsValue {
    if const { subscriber_is_stateless::<Sub>() } {
        // Zero-sized subscribers (non-capturing closures or `fn` items) cannot capture props or
        // state, so pinning one JS wrapper in a ref avoids unsubscribe/resubscribe churn on global
        // stores. Because `size_of::<Sub>() == 0` is constant per monomorphization, hook call
        // order stays static.
        use_stable_js_fn(move || make_subscribe_js_fn(subscribe))
    } else {
        // Capturing closures (and `fn` pointers) reuse their cached JS subscriber wrapper while
        // every captured upvar remains shallowly identical (e.g. the same `Rc<Store>` handle or
        // unchanged prop/key), and allocate a fresh JS wrapper whenever any captured value changes
        // so React unsubscribes and re-subscribes cleanly.
        #[cfg(mires)]
        {
            use_cached_capturing_subscribe_js(subscribe)
        }
        #[cfg(not(mires))]
        {
            make_subscribe_js_fn(subscribe).as_value()
        }
    }
}

/// Subscribes to an external mutable store (`React.useSyncExternalStore`).
///
/// Non-capturing `subscribe` closures and function items (`size_of::<Sub>() == 0`) reuse a single
/// ref-cached JS wrapper across renders to avoid unsubscribe/resubscribe churn on global stores.
/// Capturing `subscribe` closures (and function pointers) compare captured upvars shallowly in
/// `O(1)` (`Object.is`, pointer/Rc identity, and native strings) against the previous render,
/// reusing the cached JS wrapper when captures are unchanged (e.g. a stable `Rc<Store>` handle)
/// and allocating a fresh JS wrapper whenever any capture changes (e.g. a switched room or key)
/// so React unsubscribes and re-subscribes cleanly.
///
/// Snapshot getters update synchronously during render before React reads the snapshot; returned
/// values are compared by `PartialEq` and cached by handle identity so React's `Object.is` check
/// never enters an infinite re-render loop when the store's value has not changed.
#[must_use]
pub fn use_sync_external_store<T: PartialEq + 'static>(
    subscribe: impl Fn(Callback<()>) -> Option<Box<dyn FnOnce()>> + 'static,
    get_snapshot: impl Fn() -> T + 'static,
    get_server_snapshot: Option<impl Fn() -> T + 'static>,
) -> State<T> {
    #[cfg(feature = "ssr")]
    if crate::ssr::is_ssr_active() {
        match get_server_snapshot {
            Some(server_fn) => return State::from_box_inner(HostBox::new(server_fn())),
            None => crate::ssr::bailout_to_react_ssr(),
        }
    }

    let subscribe_js = use_subscribe_js(subscribe);
    let get_snapshot_js = use_cached_snapshot_fn(get_snapshot);

    let raw = match get_server_snapshot {
        Some(server_fn) => {
            let get_server_js = use_cached_snapshot_fn(server_fn);
            react_use_sync_external_store_with_server(subscribe_js, get_snapshot_js, get_server_js)
        }
        None => react_use_sync_external_store(subscribe_js, get_snapshot_js),
    };
    State::from_box_inner(HostBox::<T>::from_value_unchecked(raw))
}

/// Reads the resolved value of a [`TypedPromise<T>`] using React 19's `React.use(promise)` API,
/// suspending the enclosing `<Suspense>` boundary until the promise settles.
#[must_use]
pub fn use_promise<T: 'static>(promise: &TypedPromise<T>) -> T {
    #[cfg(feature = "ssr")]
    if crate::ssr::is_ssr_active() {
        crate::ssr::bailout_to_react_ssr();
    }
    let raw = react_use(promise.as_value());
    mires::marshal_from_js_unchecked(raw)
}

/// Reads a React [`Context<T>`] via React 19's `React.use(context)` API, which may be called
/// conditionally inside branches or loops.
#[cfg_attr(not(feature = "ssr"), inline(always))]
#[must_use]
pub fn use_context_value<T: 'static>(ctx: &Context<T>) -> State<T> {
    #[cfg(all(mires, feature = "ssr"))]
    if crate::ssr::is_ssr_active() {
        return crate::ssr::ssr_read_context(ctx);
    }
    let raw = react_use(ctx.as_value());
    State::from_box_inner(HostBox::<T>::from_value_unchecked(raw))
}

/// Unwraps any JavaScript React 19 usable (Promise or Context) via `React.use(usable)`.
#[must_use]
pub fn use_js(usable: JsValue) -> JsValue {
    #[cfg(feature = "ssr")]
    if crate::ssr::is_ssr_active() {
        crate::ssr::bailout_to_react_ssr();
    }
    react_use(usable)
}

/// Marker passed to [`use_effect`], [`use_layout_effect`], [`use_memo`], or [`use_callback`] to
/// run after every render (equivalent to omitting the dependency array in JavaScript).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EveryRender;

/// Converts a single Rust value into a JavaScript element for a React hook dependency array.
pub trait DepValue {
    /// Converts `self` into a JavaScript value compared by React via `Object.is`.
    fn into_dep_value(self) -> JsValue;
}

macro_rules! impl_dep_value_erase {
    ($($ty:ty),* $(,)?) => {
        $(
            impl DepValue for $ty {
                fn into_dep_value(self) -> JsValue {
                    JsValue::erase(self)
                }
            }
        )*
    };
}

impl_dep_value_erase!(bool, i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, f32, f64, &str);

impl DepValue for String {
    fn into_dep_value(self) -> JsValue {
        JsValue::erase(self.as_str())
    }
}

impl DepValue for &String {
    fn into_dep_value(self) -> JsValue {
        JsValue::erase(self.as_str())
    }
}

impl DepValue for JsString {
    fn into_dep_value(self) -> JsValue {
        self.as_value()
    }
}

impl DepValue for JsValue {
    fn into_dep_value(self) -> JsValue {
        self
    }
}

impl DepValue for Style {
    fn into_dep_value(self) -> JsValue {
        self.as_value()
    }
}

impl DepValue for crate::element::RestProps {
    fn into_dep_value(self) -> JsValue {
        self.as_value()
    }
}

impl DepValue for &crate::element::RestProps {
    fn into_dep_value(self) -> JsValue {
        (*self).as_value()
    }
}

impl<T> DepValue for State<T> {
    fn into_dep_value(self) -> JsValue {
        self.dep_value()
    }
}

impl<T> DepValue for &State<T> {
    fn into_dep_value(self) -> JsValue {
        self.dep_value()
    }
}

impl<T> DepValue for Memo<T> {
    fn into_dep_value(self) -> JsValue {
        self.dep_value()
    }
}

impl<T> DepValue for &Memo<T> {
    fn into_dep_value(self) -> JsValue {
        self.dep_value()
    }
}

impl<T> DepValue for Ref<T> {
    fn into_dep_value(self) -> JsValue {
        self.dep_value()
    }
}

impl<T> DepValue for &Ref<T> {
    fn into_dep_value(self) -> JsValue {
        self.dep_value()
    }
}

impl<T> DepValue for Callback<T> {
    fn into_dep_value(self) -> JsValue {
        self.dep_value()
    }
}

impl<T> DepValue for &Callback<T> {
    fn into_dep_value(self) -> JsValue {
        self.dep_value()
    }
}

impl<T> DepValue for StateSetter<T> {
    fn into_dep_value(self) -> JsValue {
        self.dep_value()
    }
}

impl<A> DepValue for Dispatch<A> {
    fn into_dep_value(self) -> JsValue {
        self.dep_value()
    }
}

impl DepValue for TransitionStarter {
    fn into_dep_value(self) -> JsValue {
        self.dep_value()
    }
}

impl<T> DepValue for NodeRef<T> {
    fn into_dep_value(self) -> JsValue {
        self.as_value()
    }
}

impl<T: DepValue> DepValue for Option<T> {
    fn into_dep_value(self) -> JsValue {
        match self {
            Some(value) => value.into_dep_value(),
            None => JsValue::undefined(),
        }
    }
}

/// Converts a dependency specification into the `deps` argument passed to React hooks such as
/// [`use_effect`], [`use_layout_effect`], [`use_memo`], and [`use_callback`].
///
/// - `()` produces an empty JS array `[]` (run once on mount).
/// - [`EveryRender`] produces `undefined` (run on every render).
/// - Single primitives / strings / [`JsValue`] / handles produce a 1-element JS array.
/// - Tuples of 1 to 12 [`DepValue`] elements and fixed arrays `[T; N]` produce a JS array.
pub trait IntoDeps {
    /// Converts `self` into a JavaScript dependency array (or `undefined` for [`EveryRender`]).
    fn into_deps(self) -> JsValue;
}

impl IntoDeps for () {
    fn into_deps(self) -> JsValue {
        mires::js_arr0()
    }
}

impl IntoDeps for EveryRender {
    fn into_deps(self) -> JsValue {
        JsValue::undefined()
    }
}

impl IntoDeps for JsArray<JsValue> {
    fn into_deps(self) -> JsValue {
        self.as_value()
    }
}

macro_rules! impl_single_into_deps {
    ($($ty:ty),* $(,)?) => {
        $(
            impl IntoDeps for $ty {
                fn into_deps(self) -> JsValue {
                    mires::js_arr1(self.into_dep_value())
                }
            }
        )*
    };
}

impl_single_into_deps!(
    bool,
    i8,
    i16,
    i32,
    i64,
    isize,
    u8,
    u16,
    u32,
    u64,
    usize,
    f32,
    f64,
    &str,
    String,
    &String,
    JsString,
    JsValue,
    Style,
    crate::element::RestProps,
    &crate::element::RestProps,
    TransitionStarter
);

impl<T> IntoDeps for State<T> {
    fn into_deps(self) -> JsValue {
        mires::js_arr1(self.into_dep_value())
    }
}

impl<T> IntoDeps for &State<T> {
    fn into_deps(self) -> JsValue {
        mires::js_arr1(self.into_dep_value())
    }
}

impl<T> IntoDeps for Memo<T> {
    fn into_deps(self) -> JsValue {
        mires::js_arr1(self.into_dep_value())
    }
}

impl<T> IntoDeps for &Memo<T> {
    fn into_deps(self) -> JsValue {
        mires::js_arr1(self.into_dep_value())
    }
}

impl<T> IntoDeps for Ref<T> {
    fn into_deps(self) -> JsValue {
        mires::js_arr1(self.into_dep_value())
    }
}

impl<T> IntoDeps for &Ref<T> {
    fn into_deps(self) -> JsValue {
        mires::js_arr1(self.into_dep_value())
    }
}

impl<T> IntoDeps for Callback<T> {
    fn into_deps(self) -> JsValue {
        mires::js_arr1(self.into_dep_value())
    }
}

impl<T> IntoDeps for &Callback<T> {
    fn into_deps(self) -> JsValue {
        mires::js_arr1(self.into_dep_value())
    }
}

impl<T> IntoDeps for StateSetter<T> {
    fn into_deps(self) -> JsValue {
        mires::js_arr1(self.into_dep_value())
    }
}

impl<A> IntoDeps for Dispatch<A> {
    fn into_deps(self) -> JsValue {
        mires::js_arr1(self.into_dep_value())
    }
}

impl<T> IntoDeps for NodeRef<T> {
    fn into_deps(self) -> JsValue {
        mires::js_arr1(self.into_dep_value())
    }
}

impl<T: DepValue> IntoDeps for Option<T> {
    fn into_deps(self) -> JsValue {
        mires::js_arr1(self.into_dep_value())
    }
}

impl<T: DepValue, const N: usize> IntoDeps for [T; N] {
    fn into_deps(self) -> JsValue {
        let mut arr = JsArray::<JsValue>::new();
        for dep in self {
            arr.push(dep.into_dep_value());
        }
        arr.as_value()
    }
}

macro_rules! impl_tuple_into_deps {
    ($arr_fn:ident; $($idx:tt: $ty:ident),+ $(,)?) => {
        impl<$($ty: DepValue),+> IntoDeps for ($($ty,)+) {
            fn into_deps(self) -> JsValue {
                mires::$arr_fn($(self.$idx.into_dep_value()),+)
            }
        }
    };
}

impl_tuple_into_deps!(js_arr1; 0: A0);
impl_tuple_into_deps!(js_arr2; 0: A0, 1: A1);
impl_tuple_into_deps!(js_arr3; 0: A0, 1: A1, 2: A2);
impl_tuple_into_deps!(js_arr4; 0: A0, 1: A1, 2: A2, 3: A3);
impl_tuple_into_deps!(js_arr5; 0: A0, 1: A1, 2: A2, 3: A3, 4: A4);
impl_tuple_into_deps!(js_arr6; 0: A0, 1: A1, 2: A2, 3: A3, 4: A4, 5: A5);
impl_tuple_into_deps!(js_arr7; 0: A0, 1: A1, 2: A2, 3: A3, 4: A4, 5: A5, 6: A6);
impl_tuple_into_deps!(js_arr8; 0: A0, 1: A1, 2: A2, 3: A3, 4: A4, 5: A5, 6: A6, 7: A7);
impl_tuple_into_deps!(js_arr9; 0: A0, 1: A1, 2: A2, 3: A3, 4: A4, 5: A5, 6: A6, 7: A7, 8: A8);
impl_tuple_into_deps!(js_arr10; 0: A0, 1: A1, 2: A2, 3: A3, 4: A4, 5: A5, 6: A6, 7: A7, 8: A8, 9: A9);
impl_tuple_into_deps!(js_arr11; 0: A0, 1: A1, 2: A2, 3: A3, 4: A4, 5: A5, 6: A6, 7: A7, 8: A8, 9: A9, 10: A10);
impl_tuple_into_deps!(js_arr12; 0: A0, 1: A1, 2: A2, 3: A3, 4: A4, 5: A5, 6: A6, 7: A7, 8: A8, 9: A9, 10: A10, 11: A11);

/// Runs a side effect after React commits changes matching `deps` (`React.useEffect`).
pub fn use_effect(effect: impl Fn() + 'static, deps: impl IntoDeps) {
    #[cfg(feature = "ssr")]
    if crate::ssr::is_ssr_active() {
        return;
    }
    let cb = JsFn::new(move || {
        effect();
        JsValue::undefined()
    });
    react_use_effect(cb, deps.into_deps());
}

/// Runs a side effect that may return an optional cleanup closure (`React.useEffect`).
///
/// When `effect` returns `Some(cleanup)`, React invokes `cleanup` once before re-running the
/// effect or when the component unmounts.
#[inline]
pub fn use_effect_with_cleanup<C: FnOnce() + 'static>(
    effect: impl Fn() -> Option<C> + 'static,
    deps: impl IntoDeps,
) {
    #[cfg(feature = "ssr")]
    if crate::ssr::is_ssr_active() {
        return;
    }
    let cb = JsFn::new(move || match effect() {
        Some(cleanup) => JsFn::<(), ()>::new_once(cleanup).as_value(),
        None => JsValue::undefined(),
    });
    react_use_effect(cb, deps.into_deps());
}

/// Runs a synchronous DOM layout effect before browser paint (`React.useLayoutEffect`).
pub fn use_layout_effect(effect: impl Fn() + 'static, deps: impl IntoDeps) {
    #[cfg(feature = "ssr")]
    if crate::ssr::is_ssr_active() {
        return;
    }
    let cb = JsFn::new(move || {
        effect();
        JsValue::undefined()
    });
    react_use_layout_effect(cb, deps.into_deps());
}

/// Runs a synchronous DOM layout effect that may return an optional cleanup closure
/// (`React.useLayoutEffect`).
#[inline]
pub fn use_layout_effect_with_cleanup<C: FnOnce() + 'static>(
    effect: impl Fn() -> Option<C> + 'static,
    deps: impl IntoDeps,
) {
    #[cfg(feature = "ssr")]
    if crate::ssr::is_ssr_active() {
        return;
    }
    let cb = JsFn::new(move || match effect() {
        Some(cleanup) => JsFn::<(), ()>::new_once(cleanup).as_value(),
        None => JsValue::undefined(),
    });
    react_use_layout_effect(cb, deps.into_deps());
}

/// Memoizes a [`Callback<T>`] handle across renders while `deps` remain unchanged
/// (`React.useCallback` semantics preserving `Object.is` handle identity).
#[must_use]
pub fn use_callback<T: 'static>(
    callback: impl Fn(T) + 'static,
    deps: impl IntoDeps,
) -> Callback<T> {
    #[cfg(mires)]
    {
        #[cfg(feature = "ssr")]
        if crate::ssr::is_ssr_active() {
            return Callback::new(callback);
        }
        let deps_val = deps.into_deps();
        let mut callback_slot = Some(callback);
        let mut created: Option<JsValue> = None;
        let cached = JsFn::<(), JsValue>::with_scoped_mut(
            || {
                if let Some(val) = created {
                    return val;
                }
                let Some(cb_fn) = callback_slot.take() else {
                    mires::abort("use_callback factory initialized once per render");
                };
                let cb = Callback::new(cb_fn);
                let val = cb.dep_value();
                created = Some(val);
                val
            },
            |factory| react_use_memo(factory, deps_val),
        );
        Callback::from_raw_value(cached)
    }
    #[cfg(not(mires))]
    {
        let _ = deps;
        Callback::new(callback)
    }
}

/// Copyable memoized value handle returned by [`use_memo`].
///
/// Implements [`Copy`] unconditionally regardless of `T`.
#[cfg(mires)]
pub struct Memo<T>(HostHandle, PhantomData<fn() -> T>);

/// Copyable memoized value handle returned by [`use_memo`].
#[cfg(not(mires))]
pub struct Memo<T>(crate::native_arena::ArenaKey, PhantomData<fn() -> T>);

impl<T> Clone for Memo<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Memo<T> {}

impl<T: 'static> Memo<T> {
    /// Borrows the memoized value immutably for the duration of `f`.
    #[inline(always)]
    pub fn with<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        #[cfg(mires)]
        {
            HostBox::<T>::from_value_unchecked(self.0.as_value()).with_ref(f)
        }
        #[cfg(not(mires))]
        {
            let boxed: HostBox<T> = crate::native_arena::get_cloned(self.0);
            boxed.with_ref(f)
        }
    }

    /// Clones and returns the memoized value.
    #[inline(always)]
    #[must_use]
    pub fn get(&self) -> T
    where
        T: Clone,
    {
        #[cfg(mires)]
        {
            HostBox::<T>::from_value_unchecked(self.0.as_value()).get_cloned()
        }
        #[cfg(not(mires))]
        {
            let boxed: HostBox<T> = crate::native_arena::get_cloned(self.0);
            boxed.get_cloned()
        }
    }

    #[inline(always)]
    fn from_box_inner(boxed: HostBox<T>) -> Self {
        #[cfg(mires)]
        {
            Self(HostHandle::from_value(boxed.as_value()), PhantomData)
        }
        #[cfg(not(mires))]
        {
            Self(crate::native_arena::insert(boxed), PhantomData)
        }
    }

    #[cfg(mires)]
    #[inline(always)]
    pub(crate) fn from_raw_value(raw: JsValue) -> Self {
        Self(HostHandle::from_value(raw), PhantomData)
    }

    #[cfg(test)]
    pub(crate) fn from_box(boxed: HostBox<T>) -> Self {
        Self::from_box_inner(boxed)
    }
}

impl<T> Memo<T> {
    #[inline(always)]
    pub(crate) fn dep_value(&self) -> JsValue {
        #[cfg(mires)]
        {
            self.0.as_value()
        }
        #[cfg(not(mires))]
        {
            HostHandle::__host_stub(0).as_value()
        }
    }
}

#[inline(always)]
fn call_react_use_memo<T: 'static, F: Fn() -> T + 'static>(
    compute: F,
    deps_val: JsValue,
) -> JsValue {
    if const { !init_needs_drop::<F>() } {
        let factory = JsFn::new(move || HostBox::new(compute()).as_value());
        react_use_memo(factory, deps_val)
    } else {
        JsFn::<(), JsValue>::with_scoped(
            || HostBox::new(compute()).as_value(),
            |factory| react_use_memo(factory, deps_val),
        )
    }
}

/// Caches the result of `compute` between re-renders until `deps` change (`React.useMemo`).
#[must_use]
pub fn use_memo<T: 'static>(compute: impl Fn() -> T + 'static, deps: impl IntoDeps) -> Memo<T> {
    #[cfg(feature = "ssr")]
    if crate::ssr::is_ssr_active() {
        return Memo::from_box_inner(HostBox::new(compute()));
    }
    let deps_val = deps.into_deps();
    let raw = call_react_use_memo(compute, deps_val);
    Memo::from_box_inner(HostBox::<T>::from_value_unchecked(raw))
}

/// Copyable mutable React ref handle holding a Rust value `T` across renders without triggering
/// re-renders.
///
/// Implements [`Copy`] unconditionally regardless of `T`.
#[cfg(mires)]
pub struct Ref<T>(HostHandle, PhantomData<fn() -> T>);

/// Copyable mutable React ref handle holding a Rust value `T` across renders without triggering
/// re-renders.
#[cfg(not(mires))]
pub struct Ref<T>(crate::native_arena::ArenaKey, PhantomData<fn() -> T>);

impl<T> Clone for Ref<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Ref<T> {}

impl<T: 'static> Ref<T> {
    /// Borrows the stored value immutably for the duration of `f`.
    pub fn with_ref<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        #[cfg(mires)]
        {
            HostBox::<T>::from_value_unchecked(self.0.as_value()).with_ref(f)
        }
        #[cfg(not(mires))]
        {
            let boxed: HostBox<T> = crate::native_arena::get_cloned(self.0);
            boxed.with_ref(f)
        }
    }

    /// Borrows the stored value mutably for the duration of `f`.
    pub fn with_mut<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        #[cfg(mires)]
        {
            HostBox::<T>::from_value_unchecked(self.0.as_value()).with_mut(f)
        }
        #[cfg(not(mires))]
        {
            let boxed: HostBox<T> = crate::native_arena::get_cloned(self.0);
            boxed.with_mut(f)
        }
    }

    /// Clones and returns the stored value.
    #[must_use]
    pub fn get(&self) -> T
    where
        T: Clone,
    {
        #[cfg(mires)]
        {
            HostBox::<T>::from_value_unchecked(self.0.as_value()).get_cloned()
        }
        #[cfg(not(mires))]
        {
            let boxed: HostBox<T> = crate::native_arena::get_cloned(self.0);
            boxed.get_cloned()
        }
    }

    /// Replaces the stored value with `next`.
    pub fn set(&self, next: T) {
        let _ = self.replace(next);
    }

    /// Replaces the stored value with `next` and returns the previous value.
    pub fn replace(&self, next: T) -> T {
        #[cfg(mires)]
        {
            HostBox::<T>::from_value_unchecked(self.0.as_value()).set(next)
        }
        #[cfg(not(mires))]
        {
            let boxed: HostBox<T> = crate::native_arena::get_cloned(self.0);
            boxed.set(next)
        }
    }

    #[inline(always)]
    fn from_box_inner(boxed: HostBox<T>) -> Self {
        #[cfg(mires)]
        {
            Self(HostHandle::from_value(boxed.as_value()), PhantomData)
        }
        #[cfg(not(mires))]
        {
            Self(crate::native_arena::insert(boxed), PhantomData)
        }
    }

    #[cfg(test)]
    pub(crate) fn from_box(boxed: HostBox<T>) -> Self {
        Self::from_box_inner(boxed)
    }
}

impl<T> Ref<T> {
    #[inline(always)]
    pub(crate) fn dep_value(&self) -> JsValue {
        #[cfg(mires)]
        {
            self.0.as_value()
        }
        #[cfg(not(mires))]
        {
            HostHandle::__host_stub(0).as_value()
        }
    }
}

#[cfg(mires)]
#[inline(always)]
fn uninit_ref_sentinel() -> JsValue {
    mires::js_once(|| crate::__private::symbol_for("mires.ref.uninit"))
}

/// Creates a mutable ref initialized lazily once on mount (`React.useRef`), performing zero
/// extra allocations on subsequent re-renders.
#[must_use]
pub fn use_ref<T: 'static>(init: impl FnOnce() -> T) -> Ref<T> {
    #[cfg(feature = "ssr")]
    if crate::ssr::is_ssr_active() {
        return Ref::from_box_inner(HostBox::new(init()));
    }
    #[cfg(mires)]
    {
        let uninit = uninit_ref_sentinel();
        let ref_obj = react_use_ref(uninit);
        let current = mires::js_prop_get(ref_obj, "current");
        let boxed = if current.strictly_equals(uninit) {
            let boxed = HostBox::new(init());
            let val = boxed.as_value();
            mires::js_prop_set(ref_obj, "current", val);
            boxed
        } else {
            HostBox::<T>::from_value_unchecked(current)
        };
        Ref::from_box_inner(boxed)
    }
    #[cfg(not(mires))]
    {
        let ref_obj = react_use_ref(JsValue::null());
        let current = mires::js_prop_get(ref_obj, "current");
        let boxed = if current.is_null() || current.is_undefined() {
            let boxed = HostBox::new(init());
            let val = boxed.as_value();
            mires::js_prop_set(ref_obj, "current", val);
            boxed
        } else {
            HostBox::<T>::from_value_unchecked(current)
        };
        Ref::from_box_inner(boxed)
    }
}

/// A typed React DOM ref object (`{ current: T | null }`) created by [`use_dom_ref`] or
/// [`use_typed_dom_ref`].
///
/// Defaults to `NodeRef<JsValue>` so untyped `NodeRef` code stays source-compatible while
/// allowing typed DOM handles such as `NodeRef<mires_web::HtmlInputElement>`.
#[js_opaque(
    ts = "React.RefObject<T | null>",
    ts_import = "* as React from \"react\""
)]
pub struct NodeRef<T = JsValue>(HostHandle, PhantomData<fn() -> T>);

impl<T> Clone for NodeRef<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for NodeRef<T> {}

impl<T: HostValue> NodeRef<T> {
    /// Returns the currently attached DOM node (`ref.current`), or `None` when detached.
    #[must_use]
    pub fn current(&self) -> Option<T> {
        let raw = mires::js_prop_get(self.as_value(), "current");
        if raw.is_null() || raw.is_undefined() {
            None
        } else {
            Some(raw.read())
        }
    }
}

impl<T> NodeRef<T> {
    /// Returns the currently attached DOM node (`ref.current`) as an untyped [`JsValue`], or
    /// `None` when detached.
    #[must_use]
    pub fn current_raw(&self) -> Option<JsValue> {
        let raw = mires::js_prop_get(self.as_value(), "current");
        if raw.is_null() || raw.is_undefined() {
            None
        } else {
            Some(raw)
        }
    }
}

impl<T> IntoPropValue for NodeRef<T> {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

/// Creates a React DOM ref object initialized to `null` (`React.useRef(null)`).
#[cfg_attr(not(feature = "ssr"), inline(always))]
#[must_use]
pub fn use_dom_ref() -> NodeRef {
    use_typed_dom_ref::<JsValue>()
}

/// Creates a typed React DOM ref object (`NodeRef<T>`) initialized to `null`
/// (`React.useRef(null)`).
#[cfg_attr(not(feature = "ssr"), inline(always))]
#[must_use]
pub fn use_typed_dom_ref<T: HostValue>() -> NodeRef<T> {
    #[cfg(feature = "ssr")]
    if crate::ssr::is_ssr_active() {
        return NodeRef::from_value_unchecked(
            mires::js_obj1("current", JsValue::null()).as_value(),
        );
    }
    NodeRef::from_value_unchecked(react_use_ref(JsValue::null()))
}

/// Generates a unique, SSR-stable React ID string (`React.useId()`).
#[must_use]
pub fn use_id() -> String {
    #[cfg(feature = "ssr")]
    if crate::ssr::is_ssr_active() {
        crate::ssr::bailout_to_react_ssr();
    }
    react_use_id().to_rust_string()
}

/// A typed React Context handle created by [`create_context`].
///
/// The inner handle is private so callers cannot forge a `Context<T>` from another opaque handle:
///
/// ```compile_fail
/// use core::marker::PhantomData;
/// use mires_react::{Context, Element};
///
/// fn cannot_forge_context(el: Element) -> Context<String> {
///     Context(el.0, PhantomData)
/// }
/// ```
#[js_opaque(ts = "React.Context<any>", ts_import = "* as React from \"react\"")]
pub struct Context<T>(HostHandle, PhantomData<fn() -> T>);

impl<T> Clone for Context<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Context<T> {}

impl<T: 'static> Context<T> {
    /// Internal encoder used by `#[component]` auto-memoization to box a context value before
    /// storing it in `MemoCache`.
    #[doc(hidden)]
    #[inline(always)]
    #[must_use]
    pub fn __mires_encode_provider_val(&self, value: T) -> JsValue {
        HostBox::new(value).as_value()
    }

    /// Internal provider entry point accepting a pre-boxed `HostBox<T>` [`JsValue`] so
    /// `#[component]` auto-memoization can preserve `Object.is` Context identity across renders.
    #[doc(hidden)]
    #[inline(always)]
    #[must_use]
    pub fn __mires_provider_boxed(
        &self,
        boxed_val: JsValue,
        children: impl IntoReactNode,
    ) -> Element {
        let ctx = self.as_value();
        let provider = mires::js_prop_get(ctx, "Provider");
        let provider_type = if provider.is_null() || provider.is_undefined() {
            ctx
        } else {
            provider
        };
        let props = mires::js_obj2(
            "value",
            boxed_val,
            "children",
            children.into_react_node().as_value(),
        );
        crate::__private::jsx_type_unkeyed(provider_type, props)
    }

    /// Renders a React context provider supplying `value` to `children`.
    ///
    /// Resolves `ctx.Provider || ctx` so the provider works seamlessly on both React 18 and
    /// React 19.
    #[inline(always)]
    #[must_use]
    pub fn provider(&self, value: T, children: impl IntoReactNode) -> Element {
        self.__mires_provider_boxed(self.__mires_encode_provider_val(value), children)
    }
}

/// Creates a new React Context holding a default value `default` (`React.createContext`).
#[must_use]
pub fn create_context<T: 'static>(default: T) -> Context<T> {
    let default_box = HostBox::new(default).as_value();
    let raw = react_create_context(default_box);
    #[cfg(all(mires, feature = "ssr"))]
    mires::js_prop_set(raw, "__miresDefault", default_box);
    Context::from_value_unchecked(raw)
}

/// Subscribes to the nearest enclosing provider for `ctx` (`React.useContext`).
#[cfg_attr(not(feature = "ssr"), inline(always))]
#[must_use]
pub fn use_context<T: 'static>(ctx: &Context<T>) -> State<T> {
    #[cfg(all(mires, feature = "ssr"))]
    if crate::ssr::is_ssr_active() {
        return crate::ssr::ssr_read_context(ctx);
    }
    let raw = react_use_context(ctx.as_value());
    State::from_box_inner(HostBox::<T>::from_value_unchecked(raw))
}

/// A React Context handle whose values are plain marshaled JavaScript values (`React.Context<T>`),
/// enabling bidirectional context sharing between TypeScript/JSX and Rust components.
#[js_opaque(ts = "React.Context<T>", ts_import = "* as React from \"react\"")]
pub struct JsContext<T>(HostHandle, PhantomData<fn() -> T>);

impl<T> Clone for JsContext<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for JsContext<T> {}

impl<T> JsContext<T> {
    /// Wraps an existing JavaScript `React.Context` handle (e.g. imported from TSX or an npm
    /// package via `js_bindings!`) as a typed [`JsContext<T>`].
    #[must_use]
    pub fn from_raw(raw: JsValue) -> Self {
        Self::from_value_unchecked(raw)
    }

    /// Internal encoder used by `#[component]` auto-memoization to marshal a context value to JS
    /// before caching it in `MemoCache`.
    #[doc(hidden)]
    #[inline(always)]
    #[must_use]
    pub fn __mires_encode_provider_val(&self, value: T) -> JsValue {
        mires::marshal_to_js(&value)
    }

    /// Internal provider entry point accepting a pre-marshaled JavaScript [`JsValue`].
    #[doc(hidden)]
    #[inline(always)]
    #[must_use]
    pub fn __mires_provider_boxed(&self, js_val: JsValue, children: impl IntoReactNode) -> Element {
        let ctx = self.as_value();
        let provider = mires::js_prop_get(ctx, "Provider");
        let provider_type = if provider.is_null() || provider.is_undefined() {
            ctx
        } else {
            provider
        };
        let props = mires::js_obj2(
            "value",
            js_val,
            "children",
            children.into_react_node().as_value(),
        );
        crate::__private::jsx_type_unkeyed(provider_type, props)
    }

    /// Renders a React context provider supplying a marshaled JavaScript `value` to `children`.
    ///
    /// Resolves `ctx.Provider || ctx` so the provider works on both React 18 and React 19.
    #[inline(always)]
    #[must_use]
    pub fn provider(&self, value: T, children: impl IntoReactNode) -> Element {
        self.__mires_provider_boxed(self.__mires_encode_provider_val(value), children)
    }
}

/// Creates a JS-interoperable React Context (`React.createContext`) initialized with a marshaled
/// JavaScript default value.
#[must_use]
pub fn create_js_context<T>(default: T) -> JsContext<T> {
    let default_js = mires::marshal_to_js(&default);
    let raw = react_create_context(default_js);
    #[cfg(all(mires, feature = "ssr"))]
    mires::js_prop_set(raw, "__miresJsDefault", default_js);
    JsContext::from_value_unchecked(raw)
}

/// Subscribes to the nearest enclosing provider for a JS-interoperable [`JsContext<T>`]
/// (`React.useContext`) and unmarshals the value into `T`.
#[cfg_attr(not(feature = "ssr"), inline(always))]
#[must_use]
pub fn use_js_context<T>(ctx: &JsContext<T>) -> T {
    #[cfg(all(mires, feature = "ssr"))]
    if crate::ssr::is_ssr_active() {
        return crate::ssr::ssr_read_js_context(ctx);
    }
    let raw = react_use_context(ctx.as_value());
    mires::marshal_from_js_unchecked(raw)
}

/// Like [`use_js_context`], returning `Err(JsDecodeError)` instead of throwing if the JS provider
/// supplied an unexpected value shape.
pub fn try_use_js_context<T>(ctx: &JsContext<T>) -> Result<T, mires::JsDecodeError> {
    #[cfg(all(mires, feature = "ssr"))]
    if crate::ssr::is_ssr_active() {
        let raw = crate::ssr::ssr_read_js_context_raw(ctx);
        return mires::marshal_from_js(raw);
    }
    let raw = react_use_context(ctx.as_value());
    mires::marshal_from_js(raw)
}

js_bindings! {
    module = "react";

    #[js(call = "useState")]
    fn react_use_state(init: JsFn<(), JsValue>) -> JsValue;

    #[js(call = "useReducer")]
    fn react_use_reducer(
        reducer: JsFn<(JsValue, JsValue), JsValue>,
        initial_arg: JsValue,
        init: JsFn<(JsValue,), JsValue>,
    ) -> JsValue;

    #[js(call = "useEffect")]
    fn react_use_effect(effect: JsFn<(), JsValue>, deps: JsValue);

    #[js(call = "useLayoutEffect")]
    pub(crate) fn react_use_layout_effect(effect: JsFn<(), JsValue>, deps: JsValue);

    #[js(call = "useMemo")]
    fn react_use_memo(compute: JsFn<(), JsValue>, deps: JsValue) -> JsValue;

    #[js(call = "useRef")]
    pub(crate) fn react_use_ref(initial: JsValue) -> JsValue;

    #[js(call = "useTransition")]
    fn react_use_transition() -> JsValue;

    #[js(call = "useDeferredValue")]
    fn react_use_deferred_value(value: JsValue) -> JsValue;

    #[js(call = "useSyncExternalStore")]
    fn react_use_sync_external_store(subscribe: JsValue, get_snapshot: JsValue) -> JsValue;

    #[js(call = "useSyncExternalStore")]
    fn react_use_sync_external_store_with_server(
        subscribe: JsValue,
        get_snapshot: JsValue,
        get_server_snapshot: JsValue,
    ) -> JsValue;

    #[js(call = "use")]
    fn react_use(usable: JsValue) -> JsValue;

    #[js(call = "useId")]
    fn react_use_id() -> JsString;

    #[js(call = "createContext")]
    fn react_create_context(default_value: JsValue) -> JsValue;

    #[js(call = "useContext")]
    fn react_use_context(context: JsValue) -> JsValue;
}

#[cfg(all(not(mires), test))]
mod tests {
    use alloc::boxed::Box;
    use alloc::rc::Rc;
    use alloc::string::String;
    use alloc::vec::Vec;
    use core::cell::{Cell, RefCell};

    use mires::HostBox;

    use super::{
        create_context, init_needs_drop, subscriber_is_stateless, use_context, use_memo,
        use_reducer, use_state, use_sync_external_store, Context, Dispatch, Element, Memo, State,
        StateSetter,
    };
    use crate::events::Callback;

    struct NonPartialEqRegistry {
        items: RefCell<Vec<i32>>,
    }

    #[derive(Default)]
    struct ExternalStore {
        value: Cell<i32>,
        listeners: RefCell<Vec<Callback<()>>>,
    }

    #[test]
    fn state_and_context_preserve_non_partial_eq_types_and_host_reads() {
        let opt_state = State::from_box(HostBox::new(None::<i32>));
        assert_eq!(opt_state.get(), None);

        let str_state = State::from_box(HostBox::new(String::from("alpha")));
        assert_eq!(str_state.with(|s| s.len()), 5);
        assert_eq!(str_state.get(), "alpha");

        let reg = Rc::new(NonPartialEqRegistry {
            items: RefCell::new(alloc::vec![1, 2]),
        });
        let rc_state = State::from_box(HostBox::new(Rc::clone(&reg)));
        assert_eq!(rc_state.with(|r| r.items.borrow().len()), 2);

        // Compile-time contract: `!PartialEq` types remain accepted by `use_state`, `StateSetter`,
        // `create_context`, `Context::provider`, and `use_context`.
        fn check_non_partial_eq_hooks(
            ctx: &Context<Rc<NonPartialEqRegistry>>,
            child: Element,
        ) -> Element {
            let (state, setter) = use_state(|| {
                Rc::new(NonPartialEqRegistry {
                    items: RefCell::new(Vec::new()),
                })
            });
            setter.set(state.with(Rc::clone));
            setter.update(Rc::clone);
            let read = use_context(ctx);
            let _ = read.with(|r| r.items.borrow().len());
            ctx.provider(state.with(Rc::clone), child)
        }
        let _keep: fn(&Context<Rc<NonPartialEqRegistry>>, Element) -> Element =
            check_non_partial_eq_hooks;
        let _keep_create: fn(NonPartialEqRegistry) -> Context<NonPartialEqRegistry> =
            create_context;
    }

    #[test]
    fn use_sync_external_store_accepts_rc_store_and_prop_capturing_subscribers() {
        fn check_store_and_room(
            store: Rc<ExternalStore>,
            room: String,
        ) -> (State<i32>, State<i32>) {
            let sub_store = Rc::clone(&store);
            let snap_store = Rc::clone(&store);
            let s1 = use_sync_external_store(
                move |cb: Callback<()>| {
                    sub_store.listeners.borrow_mut().push(cb);
                    let drop_store = Rc::clone(&sub_store);
                    Some(Box::new(move || {
                        drop_store.listeners.borrow_mut().pop();
                    }) as Box<dyn FnOnce()>)
                },
                move || snap_store.value.get(),
                None::<fn() -> i32>,
            );
            let sub_room = room.clone();
            let s2 = use_sync_external_store(
                move |_cb: Callback<()>| {
                    let _ = sub_room.as_str();
                    None
                },
                move || i32::try_from(room.len()).unwrap_or(0),
                None::<fn() -> i32>,
            );
            (s1, s2)
        }
        type StoreRoomCheck = fn(Rc<ExternalStore>, String) -> (State<i32>, State<i32>);
        let _keep: StoreRoomCheck = check_store_and_room;

        let store = Rc::new(ExternalStore::default());
        let cap_store = move |_cb: Callback<()>| {
            let _ = store.value.get();
            None::<Box<dyn FnOnce()>>
        };
        assert!(!subscriber_is_stateless_of(&cap_store));

        fn subscriber_is_stateless_of<
            F: Fn(Callback<()>) -> Option<Box<dyn FnOnce()>> + 'static,
        >(
            _: &F,
        ) -> bool {
            subscriber_is_stateless::<F>()
        }
    }

    #[test]
    fn lazy_hook_initializers_dispatch_on_needs_drop_and_accept_both_kinds() {
        fn init_needs_drop_of<T, F: Fn() -> T + 'static>(_: &F) -> bool {
            init_needs_drop::<F>()
        }

        let seed = 42_i32;
        let stateless = || 0_i32;
        let copy_cap = move || seed + 1;
        let owned = String::from("owned");
        let drop_cap = move || owned.len();

        assert!(!init_needs_drop_of(&stateless));
        assert!(!init_needs_drop_of(&copy_cap));
        assert!(init_needs_drop_of(&drop_cap));

        #[expect(
            dead_code,
            reason = "compile-time check verifying both hook initializer paths"
        )]
        struct BothPathsResult {
            s_copy: (State<i32>, StateSetter<i32>),
            s_drop: (State<usize>, StateSetter<usize>),
            r_copy: (State<i32>, Dispatch<i32>),
            r_drop: (State<usize>, Dispatch<usize>),
            m_copy: Memo<i32>,
            m_drop: Memo<usize>,
        }

        fn check_both_paths(seed: i32, label: String) -> BothPathsResult {
            let label_for_state = label.clone();
            let label_for_reducer = label.clone();
            let s_copy = use_state(move || seed);
            let s_drop = use_state(move || label_for_state.len());
            let r_copy = use_reducer(|s: &i32, a: &i32| *s + *a, move || seed);
            let r_drop = use_reducer(
                |s: &usize, a: &usize| *s + *a,
                move || label_for_reducer.len(),
            );
            let m_copy = use_memo(move || seed * 2, seed);
            let m_drop = use_memo(move || label.len(), ());
            BothPathsResult {
                s_copy,
                s_drop,
                r_copy,
                r_drop,
                m_copy,
                m_drop,
            }
        }
        let _keep: fn(i32, String) -> BothPathsResult = check_both_paths;
    }

    #[test]
    fn dev_state_eq_mode_disables_unit_and_js_value_and_enables_known_unboxed_types() {
        use super::dev_state_eq_mode;
        use mires::JsValue;

        // Review A (distinct JS objects must never be duck-typed equal) + Review B (`set(())`
        // must re-render in dev rather than bailing out).
        assert_eq!(dev_state_eq_mode::<()>(), 0);
        assert_eq!(dev_state_eq_mode::<JsValue>(), 0);
        assert_eq!(dev_state_eq_mode::<Option<()>>(), 0);
        assert_eq!(dev_state_eq_mode::<Option<JsValue>>(), 0);
        assert_eq!(dev_state_eq_mode::<alloc::vec::Vec<i32>>(), 0);

        assert_eq!(dev_state_eq_mode::<bool>(), 1);
        assert_eq!(dev_state_eq_mode::<i32>(), 1);
        assert_eq!(dev_state_eq_mode::<f64>(), 1);
        assert_eq!(dev_state_eq_mode::<&'static str>(), 1);
        assert_eq!(dev_state_eq_mode::<String>(), 2);
        assert_eq!(dev_state_eq_mode::<Option<i32>>(), 3);
        assert_eq!(dev_state_eq_mode::<Option<bool>>(), 3);
        assert_eq!(dev_state_eq_mode::<Option<String>>(), 4);
    }
}
