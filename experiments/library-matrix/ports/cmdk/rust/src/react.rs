//! The parts of React and its Radix helpers that `mires-react` has no binding for.

use mires::{js_bindings, JsFn, JsValue};
use mires_react::prelude::*;

use mires_web::dom::Element as DomElement;

use crate::state::StateValue;

pub type Listener = JsFn<(), ()>;
pub type Subscribe = JsFn<(Listener,), Listener>;
type GetSnapshot = JsFn<(), JsValue>;

js_bindings! {
    module = "react";

    #[js(call = "useSyncExternalStore")]
    fn react_use_sync_external_store(
        subscribe: Subscribe,
        get_snapshot: GetSnapshot,
        get_server_snapshot: GetSnapshot,
    ) -> JsValue;
}

js_bindings! {
    #[js(set = "current")]
    pub fn set_ref(target: NodeRef<DomElement>, element: JsValue);
}

js_bindings! {
    module = "react-dom";

    #[js(call = "flushSync")]
    fn react_flush_sync(callback: JsFn<(), ()>);
}

/// `useSyncExternalStore` with a stable subscribe function. The one of `mires-react` subscribes
/// again in every render.
pub fn use_store_snapshot<S: StateValue>(
    subscribe: Subscribe,
    snapshot: impl Fn() -> S + 'static,
) -> S {
    let get_snapshot = JsFn::new(move || snapshot().into_js());
    S::from_js(react_use_sync_external_store(
        subscribe,
        get_snapshot,
        get_snapshot,
    ))
}

pub fn flush_sync(callback: impl FnOnce()) {
    JsFn::with_scoped_once(callback, react_flush_sync);
}

/// @radix-ui/react-id
pub fn use_radix_id() -> String {
    format!("radix-{}", use_id())
}

/// Keeps the value of the latest committed render.
pub fn use_as_ref<T: Clone + 'static>(value: T) -> Ref<T> {
    let latest = use_ref(|| value.clone());
    use_layout_effect(move || latest.set(value.clone()), EveryRender);
    latest
}

/// One prop. `rsx!` knows the usual HTML props of a component; attributes such as `cmdk-item`,
/// `autoCorrect` and pointer events come from a spread.
pub fn prop(name: &str, value: impl IntoPropValue) -> RestProps {
    RestProps::new().with(name, value)
}

/// An attribute without a value.
pub fn marker(name: &str) -> RestProps {
    prop(name, "")
}

// @radix-ui/react-primitive

#[component(render = "react", no_memo)]
pub fn PrimitiveDiv(#[props(html = "div")] rest: RestProps) -> Element {
    rsx! { <div {...rest} /> }
}

#[component(render = "react", no_memo)]
pub fn PrimitiveInput(#[props(html = "input")] rest: RestProps) -> Element {
    rsx! { <input {...rest} /> }
}
