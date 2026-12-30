//! `useState` for values that React compares.
//!
//! `mires_react::use_state` puts every new state in a new box, so that React renders again even when
//! the state is the one it has. Here a flag, a number or a text goes to React as it is and a record as
//! its own object, and setting an equal flag or the same record does nothing, as in the original.
//! Store snapshots have the same form.

use std::marker::PhantomData;

use mires::{js_bindings, JsArray, JsFn, JsString, JsValue};

use crate::shared::Shared;

js_bindings! {
    module = "react";

    #[js(call = "useState")]
    fn react_use_state(initial: JsFn<(), JsValue>) -> JsArray<JsValue>;
}

pub trait StateValue: 'static {
    fn into_js(self) -> JsValue;
    fn from_js(value: JsValue) -> Self;
}

macro_rules! impl_state_value {
    ($($ty:ty),*) => {
        $(
            impl StateValue for $ty {
                fn into_js(self) -> JsValue {
                    JsValue::erase(self)
                }

                fn from_js(value: JsValue) -> Self {
                    value.read()
                }
            }
        )*
    };
}

impl_state_value!(bool, i32, usize);

impl StateValue for String {
    fn into_js(self) -> JsValue {
        JsString::new(&self).as_value()
    }

    fn from_js(value: JsValue) -> Self {
        value.read::<JsString>().to_rust_string()
    }
}

impl<T: 'static> StateValue for Shared<T> {
    fn into_js(self) -> JsValue {
        self.object()
    }

    fn from_js(value: JsValue) -> Self {
        Self::from_object(value)
    }
}

impl<S: StateValue> StateValue for Option<S> {
    fn into_js(self) -> JsValue {
        self.map_or_else(JsValue::undefined, S::into_js)
    }

    fn from_js(value: JsValue) -> Self {
        (!value.is_undefined()).then(|| S::from_js(value))
    }
}

pub struct SetState<S>(JsFn<(JsValue,), ()>, PhantomData<fn(S)>);

impl<S> Clone for SetState<S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> Copy for SetState<S> {}

impl<S: StateValue> SetState<S> {
    pub fn set(self, next: S) {
        self.0.call1(next.into_js());
    }

    pub fn update(self, next: impl Fn(S) -> S + 'static) {
        let updater: JsFn<(JsValue,), JsValue> =
            JsFn::new(move |previous: JsValue| next(S::from_js(previous)).into_js());
        self.0.call1(updater.as_value());
    }
}

pub fn use_state<S: StateValue>(initial: impl Fn() -> S + 'static) -> (S, SetState<S>) {
    let state = react_use_state(JsFn::new(move || initial().into_js()));
    (
        S::from_js(state.get(0)),
        SetState(state.get(1).read(), PhantomData),
    )
}
