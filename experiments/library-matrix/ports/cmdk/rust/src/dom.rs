//! The parts of the DOM that `mires-web` has no binding for.

use mires::{js_bindings, JsString, JsValue};
use mires_react::prelude::*;
use mires_web::dom::{Element, HtmlInputElement, NodeList};
use mires_web::events::Event;

js_bindings! {
    #[js(get = "nextElementSibling", nullable)]
    pub fn next_element_sibling(element: Element) -> Option<Element>;

    #[js(get = "previousElementSibling", nullable)]
    pub fn previous_element_sibling(element: Element) -> Option<Element>;

    #[js(get = "offsetHeight")]
    pub fn offset_height(element: Element) -> i32;

    #[js(method = "scrollIntoView")]
    fn scroll_into_view_with(element: Element, options: RestProps);

    #[js(method = "setRangeText")]
    fn raw_set_range_text(input: HtmlInputElement, text: &str, start: usize, end: usize, mode: &str);

    #[js(global, call = "encodeURIComponent")]
    fn raw_encode_uri_component(text: &str) -> JsString;

    #[js(global, new = "Event")]
    fn raw_event(kind: &str, init: RestProps) -> Event;

    #[js(global, new = "MouseEvent")]
    fn raw_mouse_event(kind: &str, init: RestProps) -> Event;

    #[js(global, new = "PointerEvent")]
    fn raw_pointer_event(kind: &str, init: RestProps) -> Event;

    #[js(global, new = "KeyboardEvent")]
    fn raw_keyboard_event(kind: &str, init: RestProps) -> Event;

    #[js(get = "nativeEvent")]
    fn native_event(event: JsValue) -> JsValue;

    #[js(get = "isComposing")]
    fn raw_is_composing(event: JsValue) -> bool;

    #[js(get = "keyCode")]
    fn raw_key_code(event: JsValue) -> i32;

    #[js(get = "defaultPrevented")]
    fn raw_default_prevented(event: JsValue) -> bool;
}

pub fn elements(nodes: NodeList) -> Vec<Element> {
    (0..nodes.len())
        .filter_map(|index| nodes.get(index))
        .collect()
}

pub fn parent_of(element: Element) -> Option<Element> {
    element.as_node().parent_element()
}

pub fn is_same_element(a: Element, b: Element) -> bool {
    a.as_value().strictly_equals(b.as_value())
}

pub fn scroll_to_nearest(element: Element) {
    scroll_into_view_with(element, RestProps::new().with("block", "nearest"));
}

/// Replaces the text from `start` to the end and puts the caret behind it.
pub fn replace_end(input: HtmlInputElement, start: usize, end: usize, text: &str) {
    raw_set_range_text(input, text, start, end, "end");
}

pub fn encode_uri_component(text: &str) -> String {
    raw_encode_uri_component(text).to_rust_string()
}

pub fn select_event() -> Event {
    raw_event("cmdk-item-select", RestProps::new())
}

fn bubbling() -> RestProps {
    RestProps::new().with("bubbles", true)
}

pub fn input_event() -> Event {
    raw_event("input", bubbling())
}

pub fn click_event() -> Event {
    raw_mouse_event("click", bubbling().with("cancelable", true))
}

pub fn pointer_move_event() -> Event {
    raw_pointer_event("pointermove", bubbling())
}

/// A press of `key` with a flag such as `ctrlKey` set.
pub fn key_event(key: &str, flag: Option<&str>) -> Event {
    let init = bubbling().with("cancelable", true).with("key", key);
    raw_keyboard_event("keydown", flag.map_or(init, |flag| init.with(flag, true)))
}

/// Whether the key belongs to an input method that is still composing.
pub fn is_composing(event: KeyboardEvent) -> bool {
    raw_is_composing(native_event(event.as_value())) || raw_key_code(event.as_value()) == 229
}

pub fn is_default_prevented(event: KeyboardEvent) -> bool {
    raw_default_prevented(event.as_value())
}
