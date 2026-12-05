//! Typed React 19 synthetic events, reusable [`Callback`] handles, and [`IntoEventHandler`].

#[cfg(mires)]
use alloc::boxed::Box;
#[cfg(not(mires))]
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use core::fmt;

#[cfg(mires)]
use mires::HostBox;
use mires::{js_bindings, js_opaque, HostHandle, HostValue, JsFn, JsValue};

/// Base React synthetic event handle (`React.SyntheticEvent`).
#[js_opaque(ts = "React.SyntheticEvent")]
#[derive(Clone, Copy)]
pub struct SyntheticEvent(pub HostHandle);

/// React mouse event handle (`React.MouseEvent`).
#[js_opaque(ts = "React.MouseEvent", extends = SyntheticEvent)]
#[derive(Clone, Copy)]
pub struct MouseEvent(pub HostHandle);

/// React form input change event handle (`React.ChangeEvent<HTMLInputElement>`).
#[js_opaque(ts = "React.ChangeEvent<HTMLInputElement>", extends = SyntheticEvent)]
#[derive(Clone, Copy)]
pub struct ChangeEvent(pub HostHandle);

/// React form submission/reset event handle (`React.FormEvent`).
#[js_opaque(ts = "React.FormEvent", extends = SyntheticEvent)]
#[derive(Clone, Copy)]
pub struct FormEvent(pub HostHandle);

/// React keyboard event handle (`React.KeyboardEvent`).
#[js_opaque(ts = "React.KeyboardEvent", extends = SyntheticEvent)]
#[derive(Clone, Copy)]
pub struct KeyboardEvent(pub HostHandle);

/// React focus/blur event handle (`React.FocusEvent`).
#[js_opaque(ts = "React.FocusEvent", extends = SyntheticEvent)]
#[derive(Clone, Copy)]
pub struct FocusEvent(pub HostHandle);

macro_rules! impl_synthetic_event_methods {
    ($($ty:ty),* $(,)?) => {
        $(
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

/// A cheaply cloneable Rust callback handle suitable for passing across `#[component]` props.
///
/// On the `mires` JS target (`cfg(mires)`), `Callback<T>` stores a single GC-managed JS
/// [`HostBox`] handle so `Clone` is a 1-word reference copy with zero `Rc` refcounting overhead.
#[cfg(mires)]
pub struct Callback<T = ()>(HostBox<Box<dyn Fn(T)>>);

/// A cheaply cloneable Rust callback handle suitable for passing across `#[component]` props.
#[cfg(not(mires))]
pub struct Callback<T = ()>(Rc<dyn Fn(T)>);

impl<T> Clone for Callback<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        #[cfg(mires)]
        {
            Self(self.0.clone())
        }
        #[cfg(not(mires))]
        {
            Self(Rc::clone(&self.0))
        }
    }
}

impl<T> Default for Callback<T> {
    fn default() -> Self {
        Self::noop()
    }
}

impl<T> fmt::Debug for Callback<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Callback").field(&"..").finish()
    }
}

impl<T> Callback<T> {
    /// Creates a new [`Callback`] wrapping a `'static` closure.
    #[must_use]
    pub fn new(f: impl Fn(T) + 'static) -> Self {
        #[cfg(mires)]
        {
            Self(HostBox::new(Box::new(f)))
        }
        #[cfg(not(mires))]
        {
            Self(Rc::new(f))
        }
    }

    /// Invokes this callback with `value`.
    pub fn emit(&self, value: T) {
        #[cfg(mires)]
        {
            self.0.with_ref(|f| f(value));
        }
        #[cfg(not(mires))]
        {
            (self.0)(value);
        }
    }

    /// Returns a no-op callback that ignores its argument.
    #[must_use]
    pub fn noop() -> Self {
        #[cfg(mires)]
        {
            Self(HostBox::new(Box::new(|_| {})))
        }
        #[cfg(not(mires))]
        {
            Self(Rc::new(|_| {}))
        }
    }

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

    /// Restores a [`Callback<T>`] handle previously stored in a `MemoCache` slot.
    #[inline(always)]
    pub(crate) fn from_raw_value(raw: JsValue) -> Self {
        #[cfg(mires)]
        {
            Self(HostBox::<Box<dyn Fn(T)>>::from_value_unchecked(raw))
        }
        #[cfg(not(mires))]
        {
            let _ = raw;
            panic!("Callback::from_raw_value is only available on the mires JS target")
        }
    }
}

impl<T, F: Fn(T) + 'static> From<F> for Callback<T> {
    fn from(f: F) -> Self {
        Self::new(f)
    }
}

/// Converts a closure, [`Callback`], or typed [`JsFn`] into a React event handler prop value.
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
    fn into_event_handler(self) -> JsValue {
        let cb = self;
        JsFn::new(move |e: E| cb.emit(e)).into()
    }
}

impl<E: HostValue + Copy + 'static> IntoEventHandler<E> for &Callback<E> {
    fn into_event_handler(self) -> JsValue {
        self.clone().into_event_handler()
    }
}

impl<E: HostValue + Copy + 'static> IntoEventHandler<E> for JsFn<(E,), ()> {
    fn into_event_handler(self) -> JsValue {
        self.into()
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
