//! The parts of the DOM that `mires-web` has no binding for.

use mires::{js_bindings, JsString, JsValue};
use mires_react::KeyboardEvent;
use mires_web::dom::{CssStyleDeclaration, Element};
use mires_web::events::Event;

js_bindings! {
    /// A mouse or keyboard event: the browser's, or React's own with the same properties.
    pub type PageEvent;

    #[js(rename_all = "camelCase")]
    impl PageEvent {
        #[js(getter)]
        pub fn button(self) -> i32;

        #[js(getter)]
        pub fn client_x(self) -> f64;

        #[js(getter)]
        pub fn client_y(self) -> f64;

        #[js(getter)]
        pub fn ctrl_key(self) -> bool;

        #[js(getter)]
        pub fn meta_key(self) -> bool;

        #[js(getter)]
        pub fn alt_key(self) -> bool;

        #[js(getter)]
        pub fn default_prevented(self) -> bool;

        #[js(getter = "key")]
        fn raw_key(self) -> JsString;

        #[js(getter = "type")]
        fn raw_type(self) -> JsString;

        #[js(getter)]
        pub fn target(self) -> Element;

        #[js(getter)]
        pub fn current_target(self) -> Element;

        #[js(getter)]
        fn native_event(self) -> JsValue;

        pub fn prevent_default(self);

        pub fn stop_propagation(self);
    }

    #[js(get = "offsetParent", nullable)]
    pub fn offset_parent(element: Element) -> Option<Element>;

    #[js(get = "clientLeft")]
    pub fn client_left(element: Element) -> f64;

    #[js(get = "clientTop")]
    pub fn client_top(element: Element) -> f64;

    #[js(get = "cssText")]
    pub fn css_text(style: CssStyleDeclaration) -> JsString;

    #[js(global, new = "MouseEvent")]
    pub fn new_mouse_event(kind: &str, init: JsValue) -> Event;

    #[js(global, new = "KeyboardEvent")]
    pub fn new_keyboard_event(kind: &str, init: JsValue) -> Event;
}

impl PageEvent {
    pub fn key(self) -> String {
        self.raw_key().to_rust_string()
    }

    pub fn is_key_press(self) -> bool {
        self.raw_type().to_rust_string() == "keydown"
    }

    /// The browser's event.
    pub fn native(self) -> Self {
        let native = self.native_event();
        if native.is_undefined() {
            self
        } else {
            Self::from_value_unchecked(native)
        }
    }
}

pub fn is_same_element(a: Element, b: Element) -> bool {
    a.as_value().strictly_equals(b.as_value())
}

impl From<KeyboardEvent> for PageEvent {
    fn from(event: KeyboardEvent) -> Self {
        Self::from_value_unchecked(event.as_value())
    }
}

impl From<Event> for PageEvent {
    fn from(event: Event) -> Self {
        Self::from_value_unchecked(event.as_value())
    }
}
