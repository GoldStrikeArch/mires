//! The browser API that mires-web does not bind, or binds without the options upstream passes.

use mires::{js_bindings, JsFn, JsValue};
use mires_web::dom::Element;

js_bindings! {
    pub type Window;

    #[js(js_name = "ResizeObserver")]
    pub type ResizeObserver;

    impl ResizeObserver {
        #[js(constructor)]
        pub fn new(callback: JsFn<(), ()>) -> Self;

        pub fn observe(self, target: Element, options: JsValue);
        pub fn unobserve(self, target: Element);
    }

    #[js(get = "ownerDocument")]
    pub fn owner_document(element: Element) -> JsValue;

    #[js(get = "defaultView")]
    pub fn default_view(document: JsValue) -> Window;

    #[js(method = "scrollTo")]
    pub fn scroll_to(element: Element, options: JsValue);

    #[js(method = "setTimeout")]
    pub fn set_timeout(window: Window, callback: JsFn<(), ()>, delay: i32) -> i32;

    #[js(method = "clearTimeout")]
    pub fn clear_timeout(window: Window, timer: JsValue);

    #[js(method = "addEventListener")]
    pub fn add_event_listener(element: Element, kind: &str, listener: JsFn<(), ()>, options: JsValue);

    #[js(method = "removeEventListener")]
    pub fn remove_event_listener(element: Element, kind: &str, listener: JsFn<(), ()>);

    #[js(method = "removeEventListener")]
    pub fn remove_event_listener_with(element: Element, kind: &str, listener: JsFn<(), ()>, options: JsValue);
}
