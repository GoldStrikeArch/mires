//! Typed React 19 hooks (`use_state`, `use_effect`, `use_memo`, `use_ref`, `use_dom_ref`,
//! `use_id`, and `Context` / `create_context` / `use_context`).

use alloc::boxed::Box;
use alloc::string::String;
use core::cell::RefCell;
use core::marker::PhantomData;

use mires::{
    js_bindings, js_opaque, HostBox, HostHandle, HostValue, JsArray, JsFn, JsString, JsValue,
};

use crate::element::{Element, IntoPropValue, IntoReactNode};

/// Read handle for a value stored in React state via [`use_state`] or read via [`use_context`].
///
/// Cloning a `State<T>` clones only the lightweight [`HostBox`] handle, without cloning `T`.
pub struct State<T>(HostBox<T>);

impl<T> Clone for State<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> State<T> {
    /// Borrows the state value immutably for the duration of `f`.
    pub fn with<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        self.0.with_ref(f)
    }

    /// Clones and returns the current state value.
    #[must_use]
    pub fn get(&self) -> T
    where
        T: Clone,
    {
        self.0.get_cloned()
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

    #[cfg(mires)]
    #[inline(always)]
    pub(crate) fn from_raw_box(boxed: HostBox<T>) -> Self {
        Self(boxed)
    }

    #[cfg(test)]
    pub(crate) fn from_box(boxed: HostBox<T>) -> Self {
        Self(boxed)
    }
}

/// Copyable React state setter returned by [`use_state`].
///
/// Implements `Copy` unconditionally regardless of `T`, so it can be captured freely by multiple
/// event handlers without `.clone()`.
pub struct StateSetter<T>(JsFn<(JsValue,), ()>, PhantomData<fn(T)>);

impl<T> Clone for StateSetter<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for StateSetter<T> {}

impl<T: 'static> StateSetter<T> {
    /// Schedules a React state update replacing the state with `next`.
    pub fn set(&self, next: T) {
        self.0.call1(HostBox::new(next).as_value());
    }

    /// Schedules a functional React state update computing the next state from the latest value.
    ///
    /// Because `f` borrows the previous value immutably (`&T`), updates remain immune to stale
    /// closures and React StrictMode double-invocation.
    pub fn update(&self, f: impl Fn(&T) -> T + 'static) {
        let updater: JsFn<(JsValue,), JsValue> = JsFn::new(move |prev: JsValue| {
            let next = HostBox::<T>::from_value_unchecked(prev).with_ref_fn(&f);
            HostBox::new(next).as_value()
        });
        self.0.call1(updater.into());
    }
}

impl<T> StateSetter<T> {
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

/// Declares a piece of React component state initialized lazily by `init` (`React.useState`).
#[must_use]
pub fn use_state<T: 'static>(init: impl Fn() -> T + 'static) -> (State<T>, StateSetter<T>) {
    #[cfg(mires)]
    if crate::ssr::is_ssr_active() {
        return (
            State(HostBox::new(init())),
            StateSetter(crate::ssr::noop_setter_fn(), PhantomData),
        );
    }
    let lazy_init = JsFn::new(move || HostBox::new(init()).as_value());
    let pair = react_use_state(lazy_init);
    let raw_box = mires::js_slot_get(pair, 0);
    let raw_setter = mires::js_slot_get(pair, 1);
    (
        State(HostBox::<T>::from_value_unchecked(raw_box)),
        StateSetter(raw_setter.read(), PhantomData),
    )
}

/// Marker passed to [`use_effect`] or [`use_memo`] to run after every render (equivalent to
/// omitting the dependency array in JavaScript).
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

impl<T> DepValue for State<T> {
    fn into_dep_value(self) -> JsValue {
        self.0.as_value()
    }
}

impl<T> DepValue for &State<T> {
    fn into_dep_value(self) -> JsValue {
        self.0.as_value()
    }
}

impl<T> DepValue for Memo<T> {
    fn into_dep_value(self) -> JsValue {
        self.0.as_value()
    }
}

impl<T> DepValue for &Memo<T> {
    fn into_dep_value(self) -> JsValue {
        self.0.as_value()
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
/// [`use_effect`] and [`use_memo`].
///
/// - `()` produces an empty JS array `[]` (run once on mount).
/// - [`EveryRender`] produces `undefined` (run on every render).
/// - Single primitives / strings / [`JsValue`] / [`State`] / [`Memo`] produce a 1-element JS array.
/// - Tuples `(A,)`, `(A, B)`, `(A, B, C)`, `(A, B, C, D)` and fixed arrays `[T; N]` produce a
///   JS array containing each dependency.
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
    bool, i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, f32, f64, &str, String, &String,
    JsString, JsValue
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

impl<A: DepValue> IntoDeps for (A,) {
    fn into_deps(self) -> JsValue {
        mires::js_arr1(self.0.into_dep_value())
    }
}

impl<A: DepValue, B: DepValue> IntoDeps for (A, B) {
    fn into_deps(self) -> JsValue {
        mires::js_arr2(self.0.into_dep_value(), self.1.into_dep_value())
    }
}

impl<A: DepValue, B: DepValue, C: DepValue> IntoDeps for (A, B, C) {
    fn into_deps(self) -> JsValue {
        mires::js_arr3(
            self.0.into_dep_value(),
            self.1.into_dep_value(),
            self.2.into_dep_value(),
        )
    }
}

impl<A: DepValue, B: DepValue, C: DepValue, D: DepValue> IntoDeps for (A, B, C, D) {
    fn into_deps(self) -> JsValue {
        mires::js_arr4(
            self.0.into_dep_value(),
            self.1.into_dep_value(),
            self.2.into_dep_value(),
            self.3.into_dep_value(),
        )
    }
}

/// Runs a side effect after React commits changes matching `deps` (`React.useEffect`).
pub fn use_effect(effect: impl Fn() + 'static, deps: impl IntoDeps) {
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
pub fn use_effect_with_cleanup(
    effect: impl Fn() -> Option<Box<dyn FnOnce()>> + 'static,
    deps: impl IntoDeps,
) {
    if crate::ssr::is_ssr_active() {
        return;
    }
    let cb = JsFn::new(move || match effect() {
        Some(cleanup) => {
            let slot = RefCell::new(Some(cleanup));
            let cleanup_fn: JsFn<(), ()> = JsFn::new(move || {
                if let Some(run) = slot.borrow_mut().take() {
                    run();
                }
            });
            cleanup_fn.as_value()
        }
        None => JsValue::undefined(),
    });
    react_use_effect(cb, deps.into_deps());
}

/// Memoized value handle returned by [`use_memo`].
///
/// Cloning a `Memo<T>` clones only the underlying [`HostBox`] handle, without cloning `T`.
pub struct Memo<T>(HostBox<T>);

impl<T> Clone for Memo<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> Memo<T> {
    /// Borrows the memoized value immutably for the duration of `f`.
    pub fn with<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        self.0.with_ref(f)
    }

    /// Clones and returns the memoized value.
    #[must_use]
    pub fn get(&self) -> T
    where
        T: Clone,
    {
        self.0.get_cloned()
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

    #[cfg(test)]
    pub(crate) fn from_box(boxed: HostBox<T>) -> Self {
        Self(boxed)
    }
}

/// Caches the result of `compute` between re-renders until `deps` change (`React.useMemo`).
#[must_use]
pub fn use_memo<T: 'static>(compute: impl Fn() -> T + 'static, deps: impl IntoDeps) -> Memo<T> {
    if crate::ssr::is_ssr_active() {
        return Memo(HostBox::new(compute()));
    }
    let factory = JsFn::new(move || HostBox::new(compute()).as_value());
    let raw = react_use_memo(factory, deps.into_deps());
    Memo(HostBox::<T>::from_value_unchecked(raw))
}

/// Mutable React ref handle holding a Rust value `T` across renders without triggering re-renders.
///
/// Cloning a `Ref<T>` clones only the lightweight [`HostBox`] handle, without cloning `T`.
pub struct Ref<T>(HostBox<T>);

impl<T> Clone for Ref<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> Ref<T> {
    /// Borrows the stored value immutably for the duration of `f`.
    pub fn with_ref<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        self.0.with_ref(f)
    }

    /// Borrows the stored value mutably for the duration of `f`.
    pub fn with_mut<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        self.0.with_mut(f)
    }

    /// Clones and returns the stored value.
    #[must_use]
    pub fn get(&self) -> T
    where
        T: Clone,
    {
        self.0.get_cloned()
    }

    /// Replaces the stored value with `next`.
    pub fn set(&self, next: T) {
        let _ = self.0.set(next);
    }

    /// Replaces the stored value with `next` and returns the previous value.
    pub fn replace(&self, next: T) -> T {
        self.0.set(next)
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

    #[cfg(test)]
    pub(crate) fn from_box(boxed: HostBox<T>) -> Self {
        Self(boxed)
    }
}

/// Creates a mutable ref initialized lazily once on mount (`React.useRef`), performing zero
/// extra allocations on subsequent re-renders.
#[must_use]
pub fn use_ref<T: 'static>(init: impl FnOnce() -> T) -> Ref<T> {
    if crate::ssr::is_ssr_active() {
        return Ref(HostBox::new(init()));
    }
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
    Ref(boxed)
}

/// A typed React DOM ref object (`{ current: T | null }`) created by [`use_dom_ref`] or
/// [`use_typed_dom_ref`].
///
/// Defaults to `NodeRef<JsValue>` so untyped `NodeRef` code stays source-compatible while
/// allowing typed DOM handles such as `NodeRef<mires_web::HtmlInputElement>`.
#[js_opaque(ts = "React.RefObject<any>")]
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
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

/// Creates a React DOM ref object initialized to `null` (`React.useRef(null)`).
#[must_use]
pub fn use_dom_ref() -> NodeRef {
    use_typed_dom_ref::<JsValue>()
}

/// Creates a typed React DOM ref object (`NodeRef<T>`) initialized to `null`
/// (`React.useRef(null)`).
#[must_use]
pub fn use_typed_dom_ref<T: HostValue>() -> NodeRef<T> {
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
#[js_opaque(ts = "React.Context<any>")]
pub struct Context<T>(HostHandle, PhantomData<fn() -> T>);

impl<T> Clone for Context<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Context<T> {}

impl<T: 'static> Context<T> {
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
    #[must_use]
    pub fn provider(&self, value: T, children: impl IntoReactNode) -> Element {
        self.__mires_provider_boxed(HostBox::new(value).as_value(), children)
    }
}

/// Creates a new React Context holding a default value `default` (`React.createContext`).
#[must_use]
pub fn create_context<T: 'static>(default: T) -> Context<T> {
    let default_box = HostBox::new(default).as_value();
    let raw = react_create_context(default_box);
    #[cfg(mires)]
    mires::js_prop_set(raw, "__miresDefault", default_box);
    Context::from_value_unchecked(raw)
}

/// Subscribes to the nearest enclosing provider for `ctx` (`React.useContext`).
#[must_use]
pub fn use_context<T: 'static>(ctx: &Context<T>) -> State<T> {
    #[cfg(mires)]
    if crate::ssr::is_ssr_active() {
        return crate::ssr::ssr_read_context(ctx);
    }
    let raw = react_use_context(ctx.as_value());
    State(HostBox::<T>::from_value_unchecked(raw))
}

js_bindings! {
    module = "react";

    #[js(call = "useState")]
    fn react_use_state(init: JsFn<(), JsValue>) -> JsValue;

    #[js(call = "useEffect")]
    fn react_use_effect(effect: JsFn<(), JsValue>, deps: JsValue);

    #[js(call = "useMemo")]
    fn react_use_memo(compute: JsFn<(), JsValue>, deps: JsValue) -> JsValue;

    #[js(call = "useRef")]
    fn react_use_ref(initial: JsValue) -> JsValue;

    #[js(call = "useId")]
    fn react_use_id() -> JsString;

    #[js(call = "createContext")]
    fn react_create_context(default_value: JsValue) -> JsValue;

    #[js(call = "useContext")]
    fn react_use_context(context: JsValue) -> JsValue;
}
