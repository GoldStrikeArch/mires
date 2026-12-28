//! Typed React 19 synthetic events, reusable [`Callback`] handles, and [`IntoEventHandler`].

#[cfg(not(mires))]
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use core::fmt;
use core::marker::PhantomData;

use mires::{js_bindings, js_opaque, HostHandle, HostValue, JsCallback, JsFn, JsValue};

/// Whether `T` is passed straight through as a raw JS argument without boundary marshaling
/// (`()`, `JsValue`, `HostHandle`, or any React synthetic event handle).
///
/// For these types, `Callback<T>::new`'s underlying JS function already accepts raw JS values
/// directly (`opaque_from_js` is identity, and `()` ignores its argument), so `to_js_fn_value`
/// and `IntoEventHandler::into_event_handler` return `self.0.as_value()` directly with zero
/// wrapper allocation and zero hidden-class-transitioning property writes on the JS `Function`.
#[cfg(any(mires, test))]
#[inline(always)]
pub(crate) fn is_passthrough_js_callback_arg<T: 'static>() -> bool {
    let id = core::any::TypeId::of::<T>();
    id == core::any::TypeId::of::<()>()
        || id == core::any::TypeId::of::<JsValue>()
        || id == core::any::TypeId::of::<HostHandle>()
        || id == core::any::TypeId::of::<SyntheticEvent>()
        || id == core::any::TypeId::of::<MouseEvent>()
        || id == core::any::TypeId::of::<ChangeEvent>()
        || id == core::any::TypeId::of::<TextAreaChangeEvent>()
        || id == core::any::TypeId::of::<SelectChangeEvent>()
        || id == core::any::TypeId::of::<FormEvent>()
        || id == core::any::TypeId::of::<KeyboardEvent>()
        || id == core::any::TypeId::of::<FocusEvent>()
}

#[cfg(mires)]
js_bindings! {
    #[js(new = "WeakMap", global)]
    fn cb_weakmap_new() -> JsValue;

    #[js(method = "get")]
    fn cb_weakmap_get(map: JsValue, key: JsValue) -> JsValue;

    #[js(method = "set")]
    fn cb_weakmap_set(map: JsValue, key: JsValue, val: JsValue) -> JsValue;
}

#[cfg(mires)]
#[inline(always)]
fn js_fn_wrapper_cache() -> JsValue {
    mires::js_once(cb_weakmap_new)
}

#[cfg(mires)]
#[inline(always)]
fn event_handler_wrapper_cache() -> JsValue {
    mires::js_once(cb_weakmap_new)
}

/// Base React synthetic event handle (`React.SyntheticEvent`).
#[js_opaque(ts = "React.SyntheticEvent", ts_import = "* as React from \"react\"")]
#[derive(Clone, Copy)]
pub struct SyntheticEvent(HostHandle);

/// React mouse event handle (`React.MouseEvent`).
#[js_opaque(
    ts = "React.MouseEvent",
    ts_import = "* as React from \"react\"",
    extends = SyntheticEvent
)]
#[derive(Clone, Copy)]
pub struct MouseEvent(HostHandle);

/// React `<input>` change event handle (`React.ChangeEvent<HTMLInputElement>`).
///
/// `<input>` rejects textarea/select change handlers at compile time:
///
/// ```compile_fail
/// use mires_react::prelude::*;
///
/// fn rejects_textarea_change_on_input(on_change: Callback<TextAreaChangeEvent>) -> Element {
///     rsx! { <input on_change={on_change} /> }
/// }
/// ```
#[js_opaque(
    ts = "React.ChangeEvent<HTMLInputElement>",
    ts_import = "* as React from \"react\"",
    extends = SyntheticEvent
)]
#[derive(Clone, Copy)]
pub struct ChangeEvent(HostHandle);

/// React `<textarea>` change event handle (`React.ChangeEvent<HTMLTextAreaElement>`).
///
/// `<textarea>` rejects input-only [`ChangeEvent`] handlers at compile time:
///
/// ```compile_fail
/// use mires_react::prelude::*;
///
/// fn rejects_input_change_on_textarea(on_change: Callback<ChangeEvent>) -> Element {
///     rsx! { <textarea on_change={on_change} /> }
/// }
/// ```
#[js_opaque(
    ts = "React.ChangeEvent<HTMLTextAreaElement>",
    ts_import = "* as React from \"react\"",
    extends = SyntheticEvent
)]
#[derive(Clone, Copy)]
pub struct TextAreaChangeEvent(HostHandle);

/// React `<select>` change event handle (`React.ChangeEvent<HTMLSelectElement>`).
///
/// `<select>` rejects input-only [`ChangeEvent`] handlers at compile time:
///
/// ```compile_fail
/// use mires_react::prelude::*;
///
/// fn rejects_input_change_on_select(on_change: Callback<ChangeEvent>) -> Element {
///     rsx! { <select on_change={on_change} /> }
/// }
/// ```
#[js_opaque(
    ts = "React.ChangeEvent<HTMLSelectElement>",
    ts_import = "* as React from \"react\"",
    extends = SyntheticEvent
)]
#[derive(Clone, Copy)]
pub struct SelectChangeEvent(HostHandle);

/// React form submission/reset event handle (`React.FormEvent`).
#[js_opaque(
    ts = "React.FormEvent",
    ts_import = "* as React from \"react\"",
    extends = SyntheticEvent
)]
#[derive(Clone, Copy)]
pub struct FormEvent(HostHandle);

/// React keyboard event handle (`React.KeyboardEvent`).
#[js_opaque(
    ts = "React.KeyboardEvent",
    ts_import = "* as React from \"react\"",
    extends = SyntheticEvent
)]
#[derive(Clone, Copy)]
pub struct KeyboardEvent(HostHandle);

/// React focus/blur event handle (`React.FocusEvent`).
#[js_opaque(
    ts = "React.FocusEvent",
    ts_import = "* as React from \"react\"",
    extends = SyntheticEvent
)]
#[derive(Clone, Copy)]
pub struct FocusEvent(HostHandle);

mod sealed {
    pub trait Sealed {}
}

/// Sealed marker trait implemented by all React synthetic event handles in `mires-react`.
///
/// Allows [`IntoEventHandler`] and [`IntoCallback`] to accept untyped JavaScript event callbacks
/// such as `JsFn<(JsValue,), Ret>` (for example `react-hook-form`'s `form.handle_submit(...)`)
/// for any typed React event without overlapping `E = JsValue`.
pub trait ReactEvent: sealed::Sealed + HostValue + Copy + 'static {}

macro_rules! impl_synthetic_event_methods {
    ($($ty:ty),* $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}
            impl ReactEvent for $ty {}

            impl $ty {
                /// Calls `event.preventDefault()`.
                pub fn prevent_default(&self) {
                    ev_prevent_default(self.as_value());
                }

                /// Calls `event.stopPropagation()`.
                pub fn stop_propagation(&self) {
                    ev_stop_propagation(self.as_value());
                }

                /// Reads `event.target` as an opaque [`JsValue`].
                #[must_use]
                pub fn target(&self) -> JsValue {
                    ev_target(self.as_value())
                }

                /// Reads `event.currentTarget` as an opaque [`JsValue`].
                #[must_use]
                pub fn current_target(&self) -> JsValue {
                    ev_current_target(self.as_value())
                }
            }
        )*
    };
}

impl_synthetic_event_methods!(
    SyntheticEvent,
    MouseEvent,
    ChangeEvent,
    TextAreaChangeEvent,
    SelectChangeEvent,
    FormEvent,
    KeyboardEvent,
    FocusEvent,
);

impl ChangeEvent {
    /// Views this event as a base [`SyntheticEvent`].
    #[must_use]
    pub fn as_synthetic(self) -> SyntheticEvent {
        SyntheticEvent(self.0)
    }

    /// Reads `event.target.value`, returning an empty string if absent.
    #[must_use]
    pub fn target_value(&self) -> String {
        ev_target_value(self.as_value())
            .unwrap_or_default()
            .to_string()
    }

    /// Reads `event.target.checked`, returning `false` if absent.
    #[must_use]
    pub fn target_checked(&self) -> bool {
        ev_target_checked(self.as_value()).unwrap_or(false)
    }
}

impl TextAreaChangeEvent {
    /// Views this event as a base [`SyntheticEvent`].
    #[must_use]
    pub fn as_synthetic(self) -> SyntheticEvent {
        SyntheticEvent(self.0)
    }

    /// Reads `event.target.value`, returning an empty string if absent.
    #[must_use]
    pub fn target_value(&self) -> String {
        ev_target_value(self.as_value())
            .unwrap_or_default()
            .to_string()
    }
}

impl SelectChangeEvent {
    /// Views this event as a base [`SyntheticEvent`].
    #[must_use]
    pub fn as_synthetic(self) -> SyntheticEvent {
        SyntheticEvent(self.0)
    }

    /// Reads `event.target.value`, returning an empty string if absent.
    #[must_use]
    pub fn target_value(&self) -> String {
        ev_target_value(self.as_value())
            .unwrap_or_default()
            .to_string()
    }
}

impl FormEvent {
    /// Views this event as a base [`SyntheticEvent`].
    #[must_use]
    pub fn as_synthetic(self) -> SyntheticEvent {
        SyntheticEvent(self.0)
    }
}

impl FocusEvent {
    /// Views this event as a base [`SyntheticEvent`].
    #[must_use]
    pub fn as_synthetic(self) -> SyntheticEvent {
        SyntheticEvent(self.0)
    }
}

impl KeyboardEvent {
    /// Views this event as a base [`SyntheticEvent`].
    #[must_use]
    pub fn as_synthetic(self) -> SyntheticEvent {
        SyntheticEvent(self.0)
    }

    /// Reads `event.key`, returning an empty string if absent.
    #[must_use]
    pub fn key(&self) -> String {
        ev_key(self.as_value()).unwrap_or_default().to_string()
    }

    /// Reads `event.code`, returning an empty string if absent.
    #[must_use]
    pub fn code(&self) -> String {
        ev_code(self.as_value()).unwrap_or_default().to_string()
    }

    /// Reads `event.altKey`.
    #[must_use]
    pub fn alt_key(&self) -> bool {
        ev_alt_key(self.as_value())
    }

    /// Reads `event.ctrlKey`.
    #[must_use]
    pub fn ctrl_key(&self) -> bool {
        ev_ctrl_key(self.as_value())
    }

    /// Reads `event.metaKey`.
    #[must_use]
    pub fn meta_key(&self) -> bool {
        ev_meta_key(self.as_value())
    }

    /// Reads `event.shiftKey`.
    #[must_use]
    pub fn shift_key(&self) -> bool {
        ev_shift_key(self.as_value())
    }
}

impl MouseEvent {
    /// Views this event as a base [`SyntheticEvent`].
    #[must_use]
    pub fn as_synthetic(self) -> SyntheticEvent {
        SyntheticEvent(self.0)
    }

    /// Reads `event.button` (`0` = primary/left, `1` = middle, `2` = secondary/right).
    #[must_use]
    pub fn button(&self) -> i32 {
        ev_button(self.as_value())
    }

    /// Reads `event.clientX`.
    #[must_use]
    pub fn client_x(&self) -> f64 {
        ev_client_x(self.as_value())
    }

    /// Reads `event.clientY`.
    #[must_use]
    pub fn client_y(&self) -> f64 {
        ev_client_y(self.as_value())
    }

    /// Reads `event.altKey`.
    #[must_use]
    pub fn alt_key(&self) -> bool {
        ev_alt_key(self.as_value())
    }

    /// Reads `event.ctrlKey`.
    #[must_use]
    pub fn ctrl_key(&self) -> bool {
        ev_ctrl_key(self.as_value())
    }

    /// Reads `event.metaKey`.
    #[must_use]
    pub fn meta_key(&self) -> bool {
        ev_meta_key(self.as_value())
    }

    /// Reads `event.shiftKey`.
    #[must_use]
    pub fn shift_key(&self) -> bool {
        ev_shift_key(self.as_value())
    }
}

/// A copyable Rust callback handle suitable for passing across `#[component]` props and capturing
/// inside multiple closures without `.clone()`.
///
/// On the `mires` JS target (`cfg(mires)`), `Callback<T>` is a single GC-managed 1-word handle so
/// copying is free regardless of whether `T` implements `Copy`.
#[cfg(mires)]
pub struct Callback<T = ()>(HostHandle, PhantomData<fn(T)>);

/// A copyable Rust callback handle suitable for passing across `#[component]` props and capturing
/// inside multiple closures without `.clone()`.
#[cfg(not(mires))]
pub struct Callback<T = ()>(crate::native_arena::ArenaKey, PhantomData<fn(T)>);

impl<T> Clone for Callback<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Callback<T> {}

impl<T: 'static> Default for Callback<T> {
    fn default() -> Self {
        Self::noop()
    }
}

impl<T> fmt::Debug for Callback<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Callback").field(&"..").finish()
    }
}

impl<T: 'static> Callback<T> {
    /// Creates a new [`Callback`] wrapping a `'static` closure.
    ///
    /// On the `mires` JS target (`cfg(mires)`), wraps the concrete closure `F` directly via
    /// [`mires::callback`] instead of erasing into `HostBox<Box<dyn Fn(T)>>`, so closures without
    /// observable `Drop` emit a bare JS arrow with zero `FinalizationRegistry` registration while
    /// droppable closures retain automatic `FinalizationRegistry` cleanup.
    #[inline(always)]
    #[must_use]
    pub fn new(f: impl Fn(T) + 'static) -> Self {
        #[cfg(mires)]
        {
            let fn_val = mires::callback(move |raw: JsValue| {
                let value: T = core::mem::ManuallyDrop::into_inner(mires::opaque_from_js::<T>(raw));
                f(value);
            });
            Self(HostHandle::from_value(fn_val), PhantomData)
        }
        #[cfg(not(mires))]
        {
            let rc: Rc<dyn Fn(T)> = Rc::new(f);
            Self(crate::native_arena::insert(rc), PhantomData)
        }
    }

    /// Invokes this callback with `value`.
    #[inline(always)]
    pub fn emit(&self, value: T) {
        #[cfg(mires)]
        {
            let raw = mires::opaque_into_js(value);
            let _ = mires::invoke(self.0.as_value(), JsValue::undefined(), &[raw]);
        }
        #[cfg(not(mires))]
        {
            let rc: Rc<dyn Fn(T)> = crate::native_arena::get_cloned(self.0);
            rc(value);
        }
    }

    /// Returns a no-op callback that ignores its argument.
    #[must_use]
    pub fn noop() -> Self {
        Self::new(|_| {})
    }

    /// Bridges a 1-argument boundary-marshaled [`JsCallback`] into a [`Callback<T>`].
    #[must_use]
    pub fn from_js_callback(cb: JsCallback<(T,), ()>) -> Self {
        Self::new(move |value: T| cb.call1(value))
    }

    /// Converts this [`Callback<T>`] into a 1-argument boundary-marshaled [`JsCallback`].
    #[must_use]
    pub fn into_js_callback(self) -> JsCallback<(T,), ()> {
        JsCallback::new(move |value: T| self.emit(value))
    }

    /// Converts this [`Callback<T>`] into a JavaScript function [`JsValue`] accepting 0 or 1
    /// marshaled argument (`()` works cleanly with 0-arg JS calls).
    #[must_use]
    pub fn to_js_fn_value(self) -> JsValue {
        #[cfg(mires)]
        {
            let raw = self.0.as_value();
            if is_passthrough_js_callback_arg::<T>() {
                return raw;
            }
            let cache = js_fn_wrapper_cache();
            let cached = cb_weakmap_get(cache, raw);
            if !cached.is_undefined() {
                return cached;
            }
            let fn_val = JsFn::new(move |arg: JsValue| {
                let value: T = mires::marshal_from_js_unchecked(arg);
                self.emit(value);
            })
            .as_value();
            let _ = cb_weakmap_set(cache, raw, fn_val);
            fn_val
        }
        #[cfg(not(mires))]
        {
            panic!("Callback::to_js_fn_value is only available on the mires JS target")
        }
    }

    /// Restores a [`Callback<T>`] handle from a raw JS handle value (used by `hooks::use_callback`).
    #[cfg(mires)]
    #[inline(always)]
    pub(crate) fn from_raw_value(raw: JsValue) -> Self {
        Self(HostHandle::from_value(raw), PhantomData)
    }

    pub(crate) fn from_raw_js_fn_1(raw_fn: JsValue) -> Self
    where
        T: HostValue + Copy + 'static,
    {
        #[cfg(mires)]
        {
            if !is_passthrough_js_callback_arg::<T>() {
                let _ = cb_weakmap_set(js_fn_wrapper_cache(), raw_fn, raw_fn);
                let _ = cb_weakmap_set(event_handler_wrapper_cache(), raw_fn, raw_fn);
            }
            Self::from_raw_value(raw_fn)
        }
        #[cfg(not(mires))]
        {
            Self::new(move |value: T| {
                let _ = mires::invoke(raw_fn, JsValue::undefined(), &[JsValue::erase(value)]);
            })
        }
    }

    pub(crate) fn from_raw_js_fn_0(raw_fn: JsValue) -> Self {
        #[cfg(mires)]
        {
            if !is_passthrough_js_callback_arg::<T>() {
                let _ = cb_weakmap_set(js_fn_wrapper_cache(), raw_fn, raw_fn);
                let _ = cb_weakmap_set(event_handler_wrapper_cache(), raw_fn, raw_fn);
            }
            Self::from_raw_value(raw_fn)
        }
        #[cfg(not(mires))]
        {
            Self::new(move |_: T| {
                let _ = mires::invoke(raw_fn, JsValue::undefined(), &[]);
            })
        }
    }
}

impl Callback<()> {
    /// Bridges a 0-argument boundary-marshaled [`JsCallback<(), ()>`] into a [`Callback<()>`].
    #[must_use]
    pub fn from_js_callback0(cb: JsCallback<(), ()>) -> Self {
        Self::new(move |()| cb.call0())
    }

    /// Converts this [`Callback<()>`] into a 0-argument boundary-marshaled [`JsCallback<(), ()>`].
    #[must_use]
    pub fn into_js_callback0(self) -> JsCallback<(), ()> {
        JsCallback::new(move || self.emit(()))
    }
}

impl<T> Callback<T> {
    /// Hidden marker read by `backend/src/dts.rs` (`EXPORT_AS_CALLBACK_CONST_NAME`) so exported
    /// props typed as `Callback`, `Callback<T>`, `Option<Callback<T>>`, or type aliases thereof
    /// synthesize TypeScript function signatures without syntactic name matching.
    #[doc(hidden)]
    pub const __MIRES_EXPORT_AS_CALLBACK: &'static str = "1";

    /// Returns the underlying JS handle identity for O(1) memoization dependency comparison.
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

impl<T: 'static, F: Fn(T) + 'static> From<F> for Callback<T> {
    fn from(f: F) -> Self {
        Self::new(f)
    }
}

impl<T: 'static> From<JsCallback<(T,), ()>> for Callback<T> {
    fn from(cb: JsCallback<(T,), ()>) -> Self {
        Self::from_js_callback(cb)
    }
}

impl From<JsCallback<(), ()>> for Callback<()> {
    fn from(cb: JsCallback<(), ()>) -> Self {
        Self::from_js_callback0(cb)
    }
}

impl<T: 'static> From<Callback<T>> for JsValue {
    #[inline(always)]
    fn from(cb: Callback<T>) -> Self {
        cb.to_js_fn_value()
    }
}

impl<T: 'static> From<&Callback<T>> for JsValue {
    #[inline(always)]
    fn from(cb: &Callback<T>) -> Self {
        (*cb).to_js_fn_value()
    }
}

impl<T: 'static> crate::element::IntoPropValue for Callback<T> {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        self.to_js_fn_value()
    }
}

impl<T: 'static> crate::element::IntoPropValue for &Callback<T> {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        (*self).to_js_fn_value()
    }
}

#[doc(hidden)]
pub struct CbInto;

#[doc(hidden)]
pub struct CbFn0;

#[doc(hidden)]
pub struct CbJsFn;

#[doc(hidden)]
pub struct CbJsFnAny;

#[doc(hidden)]
pub struct CbJsFn0;

/// Converts a closure, [`Callback<T>`], [`JsCallback`], or [`JsFn`] into a [`Callback<T>`] prop.
///
/// For `Callback<()>`, both 0-argument closures (`move || ...`) and 1-argument closures
/// (`move |_| ...`) are accepted. For typed [`ReactEvent`] callbacks (such as
/// `Callback<FormEvent>`), `JsFn<(JsValue,), Ret>`, `JsFn<(E,), Ret>`, and `JsFn<(), Ret>`
/// forward the underlying JS function directly without adding a JS wrapper.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be passed as a `{Cb}` prop",
    label = "expected a closure or `{Cb}`",
    note = "ensure the closure parameter type matches `{Cb}` (e.g. `move |v| ...`, `move || ...` for `Callback<()>`, or `Callback::new(...)`)"
)]
pub trait IntoCallback<Cb, M> {
    /// Converts `self` into `Cb`.
    fn into_callback(self) -> Cb;
}

impl<T, V: Into<Callback<T>>> IntoCallback<Callback<T>, CbInto> for V {
    #[inline(always)]
    fn into_callback(self) -> Callback<T> {
        self.into()
    }
}

impl<F: Fn() + 'static> IntoCallback<Callback<()>, CbFn0> for F {
    #[inline(always)]
    fn into_callback(self) -> Callback<()> {
        Callback::new(move |()| self())
    }
}

impl<T: HostValue + Copy + 'static, Ret> IntoCallback<Callback<T>, CbJsFn> for JsFn<(T,), Ret> {
    #[inline(always)]
    fn into_callback(self) -> Callback<T> {
        Callback::from_raw_js_fn_1(self.as_value())
    }
}

impl<E: ReactEvent, Ret> IntoCallback<Callback<E>, CbJsFnAny> for JsFn<(JsValue,), Ret> {
    #[inline(always)]
    fn into_callback(self) -> Callback<E> {
        Callback::from_raw_js_fn_1(self.as_value())
    }
}

impl<T: 'static, Ret> IntoCallback<Callback<T>, CbJsFn0> for JsFn<(), Ret> {
    #[inline(always)]
    fn into_callback(self) -> Callback<T> {
        Callback::from_raw_js_fn_0(self.as_value())
    }
}

#[doc(hidden)]
pub struct OptCbSome<M = CbInto>(PhantomData<M>);

#[doc(hidden)]
pub struct OptCbOption;

/// Converts a closure, [`Callback<T>`], or `Option<Callback<T>>` into an optional callback prop.
///
/// For `Option<Callback<()>>`, both 0-argument closures (`move || ...`) and 1-argument closures
/// (`move |_| ...`) are accepted alongside `Callback<()>`, `Some(cb)`, and `None`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be passed as an optional callback prop (`Option<{Cb}>`)",
    label = "expected a closure, `{Cb}`, `Option<{Cb}>`, or `None`",
    note = "ensure the closure parameter type matches `{Cb}` (e.g. `move |ev| ...`, `move || ...` for `Callback<()>`, or `Callback::new(...)`)"
)]
pub trait IntoOptionalCallback<Cb, M> {
    /// Converts `self` into `Option<Cb>`.
    fn into_optional_callback(self) -> Option<Cb>;
}

impl<T, M, V: IntoCallback<Callback<T>, M>> IntoOptionalCallback<Callback<T>, OptCbSome<M>> for V {
    #[inline(always)]
    fn into_optional_callback(self) -> Option<Callback<T>> {
        Some(self.into_callback())
    }
}

impl<T> IntoOptionalCallback<Callback<T>, OptCbOption> for Option<Callback<T>> {
    #[inline(always)]
    fn into_optional_callback(self) -> Option<Callback<T>> {
        self
    }
}

/// Converts a closure, [`Callback`], optional [`Callback`], or typed [`JsFn`] into a React event
/// handler prop value.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a valid React event handler for `{E}`",
    label = "expected a closure `move |ev: {E}| ...`, `Callback<{E}>`, `Option<Callback<{E}>>`, or `JsFn<({E},), Ret>` / `JsFn<(JsValue,), Ret>`",
    note = "captured `State<T>`, `Ref<T>`, `Memo<T>`, and `Callback<T>` handles are `Copy`; clone owned values before moving them into the closure"
)]
pub trait IntoEventHandler<E> {
    /// Converts `self` into a JavaScript event handler function value.
    fn into_event_handler(self) -> JsValue;
}

impl<E: HostValue + Copy + 'static, F: Fn(E) + 'static> IntoEventHandler<E> for F {
    fn into_event_handler(self) -> JsValue {
        JsFn::new(self).into()
    }
}

impl<E: HostValue + Copy + 'static> IntoEventHandler<E> for Callback<E> {
    #[inline(always)]
    fn into_event_handler(self) -> JsValue {
        #[cfg(mires)]
        {
            let raw = self.0.as_value();
            if is_passthrough_js_callback_arg::<E>() {
                return raw;
            }
            let cache = event_handler_wrapper_cache();
            let cached = cb_weakmap_get(cache, raw);
            if !cached.is_undefined() {
                return cached;
            }
            let cb = self;
            let fn_val: JsValue = JsFn::new(move |e: E| cb.emit(e)).into();
            let _ = cb_weakmap_set(cache, raw, fn_val);
            fn_val
        }
        #[cfg(not(mires))]
        {
            let cb = self;
            JsFn::new(move |e: E| cb.emit(e)).into()
        }
    }
}

impl<E: HostValue + Copy + 'static> IntoEventHandler<E> for &Callback<E> {
    fn into_event_handler(self) -> JsValue {
        (*self).into_event_handler()
    }
}

impl<E: HostValue + Copy + 'static> IntoEventHandler<E> for Option<Callback<E>> {
    #[inline(always)]
    fn into_event_handler(self) -> JsValue {
        match self {
            Some(cb) => cb.into_event_handler(),
            None => JsValue::undefined(),
        }
    }
}

impl<E: HostValue + Copy + 'static> IntoEventHandler<E> for Option<&Callback<E>> {
    #[inline(always)]
    fn into_event_handler(self) -> JsValue {
        match self {
            Some(cb) => cb.into_event_handler(),
            None => JsValue::undefined(),
        }
    }
}

impl<E: HostValue + Copy + 'static, Ret> IntoEventHandler<E> for JsFn<(E,), Ret> {
    #[inline(always)]
    fn into_event_handler(self) -> JsValue {
        self.as_value()
    }
}

impl<E: HostValue + Copy + 'static, Ret> IntoEventHandler<E> for Option<JsFn<(E,), Ret>> {
    #[inline(always)]
    fn into_event_handler(self) -> JsValue {
        match self {
            Some(f) => f.as_value(),
            None => JsValue::undefined(),
        }
    }
}

impl<E: ReactEvent, Ret> IntoEventHandler<E> for JsFn<(JsValue,), Ret> {
    #[inline(always)]
    fn into_event_handler(self) -> JsValue {
        self.as_value()
    }
}

impl<E: ReactEvent, Ret> IntoEventHandler<E> for Option<JsFn<(JsValue,), Ret>> {
    #[inline(always)]
    fn into_event_handler(self) -> JsValue {
        match self {
            Some(f) => f.as_value(),
            None => JsValue::undefined(),
        }
    }
}

impl<E: HostValue + Copy + 'static, Ret> IntoEventHandler<E> for JsFn<(), Ret> {
    #[inline(always)]
    fn into_event_handler(self) -> JsValue {
        self.as_value()
    }
}

impl<E: HostValue + Copy + 'static, Ret> IntoEventHandler<E> for Option<JsFn<(), Ret>> {
    #[inline(always)]
    fn into_event_handler(self) -> JsValue {
        match self {
            Some(f) => f.as_value(),
            None => JsValue::undefined(),
        }
    }
}

js_bindings! {
    #[js(method = "preventDefault")]
    fn ev_prevent_default(ev: JsValue);

    #[js(method = "stopPropagation")]
    fn ev_stop_propagation(ev: JsValue);

    #[js(get = "target")]
    fn ev_target(ev: JsValue) -> JsValue;

    #[js(get = "currentTarget")]
    fn ev_current_target(ev: JsValue) -> JsValue;

    #[js(get = "target.value", nullable)]
    fn ev_target_value(ev: JsValue) -> Option<&'static str>;

    #[js(get = "target.checked", nullable)]
    fn ev_target_checked(ev: JsValue) -> Option<bool>;

    #[js(get = "key", nullable)]
    fn ev_key(ev: JsValue) -> Option<&'static str>;

    #[js(get = "code", nullable)]
    fn ev_code(ev: JsValue) -> Option<&'static str>;

    #[js(get = "button")]
    fn ev_button(ev: JsValue) -> i32;

    #[js(get = "clientX")]
    fn ev_client_x(ev: JsValue) -> f64;

    #[js(get = "clientY")]
    fn ev_client_y(ev: JsValue) -> f64;

    #[js(get = "altKey")]
    fn ev_alt_key(ev: JsValue) -> bool;

    #[js(get = "ctrlKey")]
    fn ev_ctrl_key(ev: JsValue) -> bool;

    #[js(get = "metaKey")]
    fn ev_meta_key(ev: JsValue) -> bool;

    #[js(get = "shiftKey")]
    fn ev_shift_key(ev: JsValue) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passthrough_js_callback_args_cover_events_and_reject_marshaled_types() {
        assert!(is_passthrough_js_callback_arg::<()>());
        assert!(is_passthrough_js_callback_arg::<JsValue>());
        assert!(is_passthrough_js_callback_arg::<HostHandle>());
        assert!(is_passthrough_js_callback_arg::<SyntheticEvent>());
        assert!(is_passthrough_js_callback_arg::<MouseEvent>());
        assert!(is_passthrough_js_callback_arg::<ChangeEvent>());
        assert!(is_passthrough_js_callback_arg::<TextAreaChangeEvent>());
        assert!(is_passthrough_js_callback_arg::<SelectChangeEvent>());
        assert!(is_passthrough_js_callback_arg::<FormEvent>());
        assert!(is_passthrough_js_callback_arg::<KeyboardEvent>());
        assert!(is_passthrough_js_callback_arg::<FocusEvent>());

        // Non-transparent Rust types require boundary unmarshaling and must NOT pass through.
        assert!(!is_passthrough_js_callback_arg::<String>());
        assert!(!is_passthrough_js_callback_arg::<i32>());
        assert!(!is_passthrough_js_callback_arg::<bool>());
        assert!(!is_passthrough_js_callback_arg::<Option<String>>());
    }
}
