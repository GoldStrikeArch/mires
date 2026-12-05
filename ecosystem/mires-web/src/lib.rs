//! Curated, zero-`unsafe` browser Web API bindings for `mires`.
//!
//! Covers the core browser surfaces needed by frameworks and interactive web apps:
//! - [`dom`] — `Document`, `Node`, `Text`, `Comment`, `Element`, form controls, `classList`, `style`, `DOMRect`
//! - [`events`] — `Event`, `MouseEvent`, `PointerEvent`, `KeyboardEvent`, `InputEvent`, removable [`EventListener`]
//! - [`fetch`](mod@fetch) — `fetch`, `fetch_with`, `RequestInit`, `Response`, `Headers`, plus zero-`serde` `get_json` / `post_json` / `put_json` / `delete_json`
//! - [`storage`] — `localStorage` and `sessionStorage` with typed zero-`serde` JSON helpers
//! - [`timers`] — `set_timeout`, `set_interval`, `request_animation_frame`, `sleep`, `queue_microtask`, `performance_now`
//! - [`history`](mod@history) — `History`, `push_state_typed`, `replace_state_typed`, `state_as`, `on_popstate`
//! - [`canvas`] — `HtmlCanvasElement`, `CanvasRenderingContext2D`, `ImageData`
//! - [`window`](mod@window) — `Window`, `Location`, viewport & scroll helpers
//! - [`console`] — `log`, `info`, `warn`, `error`, `debug`
//!
//! Because every binding is an independent `js_bindings!` marker function, `jsc-link`
//! dead-code-eliminates every API your app does not call: depending on `mires-web` adds **zero**
//! bytes to your JS bundle for unused modules.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod canvas;
pub mod console;
pub mod dom;
pub mod events;
pub mod fetch;
pub mod history;
pub mod storage;
pub mod timers;
pub mod window;

pub use canvas::{CanvasRenderingContext2D, HtmlCanvasElement, ImageData};
pub use dom::{
    create_element, create_text_node, document, Comment, CssStyleDeclaration, Document, DomRect,
    DomTokenList, Element, HtmlCollection, HtmlFormElement, HtmlInputElement, HtmlSelectElement,
    HtmlTextAreaElement, Node, NodeList, Text,
};
pub use events::{Event, EventListener, InputEvent, KeyboardEvent, MouseEvent, PointerEvent};
pub use fetch::{
    delete_json, fetch, fetch_with, get_json, post_json, put_json, Headers, Method, RequestInit,
    Response,
};
pub use history::{history, on_popstate, History};
pub use storage::{local_storage, session_storage, Storage};
pub use timers::{
    performance_now, queue_microtask, request_animation_frame, request_animation_frame_mut,
    set_interval, set_timeout, sleep, AnimationFrameHandle, IntervalHandle, TimeoutHandle,
};
pub use window::{window, Location, Window};

/// Common browser imports for `mires-web` applications and UI frameworks.
pub mod prelude {
    pub use crate::canvas::{CanvasRenderingContext2D, HtmlCanvasElement, ImageData};
    pub use crate::console;
    pub use crate::dom::{
        create_element, create_text_node, document, Comment, CssStyleDeclaration, Document,
        DomRect, DomTokenList, Element, HtmlCollection, HtmlFormElement, HtmlInputElement,
        HtmlSelectElement, HtmlTextAreaElement, Node, NodeList, Text,
    };
    pub use crate::events::{
        Event, EventListener, InputEvent, KeyboardEvent, MouseEvent, PointerEvent,
    };
    pub use crate::fetch::{
        delete_json, fetch, fetch_with, get_json, post_json, put_json, Headers, Method,
        RequestInit, Response,
    };
    pub use crate::history::{history, on_popstate, History};
    pub use crate::storage::{local_storage, session_storage, Storage};
    pub use crate::timers::{
        performance_now, queue_microtask, request_animation_frame, request_animation_frame_mut,
        set_interval, set_timeout, sleep, AnimationFrameHandle, IntervalHandle, TimeoutHandle,
    };
    pub use crate::window::{window, Location, Window};
}

/// Converts a caught JavaScript exception into a [`mires::JsError`], falling back to `fallback`
/// when the exception carries no message.
pub(crate) fn js_err(fallback: &str, err: mires::JsValue) -> mires::JsError {
    let detail = mires::js_exception_message(err);
    if detail.is_empty() {
        mires::JsError::new(fallback)
    } else {
        mires::JsError::new(detail)
    }
}

/// Converts a caught JavaScript exception into a [`mires::JsError`] prefixed with `context`.
pub(crate) fn js_err_with_context(context: &str, err: mires::JsValue) -> mires::JsError {
    let detail = mires::js_exception_message(err);
    if detail.is_empty() {
        return mires::JsError::new(context);
    }
    let mut out = alloc::string::String::with_capacity(context.len() + 2 + detail.len());
    out.push_str(context);
    out.push_str(": ");
    out.push_str(&detail);
    mires::JsError::new(out)
}

#[cfg(test)]
mod tests {
    use core::mem::size_of;

    use mires::{HostHandle, JsValue};

    use crate::prelude::*;

    #[test]
    fn opaque_web_handles_are_single_transparent_host_words_with_ts_types() {
        assert_eq!(size_of::<Window>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Location>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Document>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Node>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Text>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Comment>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Element>(), size_of::<HostHandle>());
        assert_eq!(size_of::<HtmlInputElement>(), size_of::<HostHandle>());
        assert_eq!(size_of::<HtmlTextAreaElement>(), size_of::<HostHandle>());
        assert_eq!(size_of::<HtmlSelectElement>(), size_of::<HostHandle>());
        assert_eq!(size_of::<HtmlFormElement>(), size_of::<HostHandle>());
        assert_eq!(size_of::<DomTokenList>(), size_of::<HostHandle>());
        assert_eq!(size_of::<CssStyleDeclaration>(), size_of::<HostHandle>());
        assert_eq!(size_of::<DomRect>(), size_of::<HostHandle>());
        assert_eq!(size_of::<NodeList>(), size_of::<HostHandle>());
        assert_eq!(size_of::<HtmlCollection>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Event>(), size_of::<HostHandle>());
        assert_eq!(size_of::<MouseEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<PointerEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<KeyboardEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<InputEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<HtmlCanvasElement>(), size_of::<HostHandle>());
        assert_eq!(
            size_of::<CanvasRenderingContext2D>(),
            size_of::<HostHandle>()
        );
        assert_eq!(size_of::<ImageData>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Headers>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Response>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Storage>(), size_of::<HostHandle>());
        assert_eq!(size_of::<History>(), size_of::<HostHandle>());

        assert_eq!(Window::__MIRES_TS_TYPE, "Window");
        assert_eq!(Location::__MIRES_TS_TYPE, "Location");
        assert_eq!(Document::__MIRES_TS_TYPE, "Document");
        assert_eq!(Node::__MIRES_TS_TYPE, "Node");
        assert_eq!(Text::__MIRES_TS_TYPE, "Text");
        assert_eq!(Comment::__MIRES_TS_TYPE, "Comment");
        assert_eq!(Element::__MIRES_TS_TYPE, "HTMLElement");
        assert_eq!(HtmlInputElement::__MIRES_TS_TYPE, "HTMLInputElement");
        assert_eq!(HtmlTextAreaElement::__MIRES_TS_TYPE, "HTMLTextAreaElement");
        assert_eq!(HtmlSelectElement::__MIRES_TS_TYPE, "HTMLSelectElement");
        assert_eq!(HtmlFormElement::__MIRES_TS_TYPE, "HTMLFormElement");
        assert_eq!(DomTokenList::__MIRES_TS_TYPE, "DOMTokenList");
        assert_eq!(CssStyleDeclaration::__MIRES_TS_TYPE, "CSSStyleDeclaration");
        assert_eq!(DomRect::__MIRES_TS_TYPE, "DOMRect");
        assert_eq!(NodeList::__MIRES_TS_TYPE, "NodeListOf<HTMLElement>");
        assert_eq!(HtmlCollection::__MIRES_TS_TYPE, "HTMLCollection");
        assert_eq!(Event::__MIRES_TS_TYPE, "Event");
        assert_eq!(MouseEvent::__MIRES_TS_TYPE, "MouseEvent");
        assert_eq!(PointerEvent::__MIRES_TS_TYPE, "PointerEvent");
        assert_eq!(KeyboardEvent::__MIRES_TS_TYPE, "KeyboardEvent");
        assert_eq!(InputEvent::__MIRES_TS_TYPE, "InputEvent");
        assert_eq!(HtmlCanvasElement::__MIRES_TS_TYPE, "HTMLCanvasElement");
        assert_eq!(
            CanvasRenderingContext2D::__MIRES_TS_TYPE,
            "CanvasRenderingContext2D"
        );
        assert_eq!(ImageData::__MIRES_TS_TYPE, "ImageData");
        assert_eq!(Headers::__MIRES_TS_TYPE, "Headers");
        assert_eq!(Response::__MIRES_TS_TYPE, "Response");
        assert_eq!(Storage::__MIRES_TS_TYPE, "Storage");
        assert_eq!(History::__MIRES_TS_TYPE, "History");
    }

    #[test]
    fn extends_subtype_hierarchies_convert_without_unsafe() {
        let raw: JsValue = HostHandle::__host_stub(42).as_value();

        // DOM hierarchy: Document / Text / Comment / Element -> Node
        let doc = Document::from_value_unchecked(raw);
        let _: Node = doc.into();
        let _: Node = doc.as_node();

        let text = Text::from_value_unchecked(raw);
        let _: Node = text.into();
        let _: Node = text.as_node();

        let comment = Comment::from_value_unchecked(raw);
        let _: Node = comment.into();
        let _: Node = comment.as_node();

        let el = Element::from_value_unchecked(raw);
        let _: Node = el.into();
        let _: Node = el.as_node();

        // HTML element subtypes -> Element and Node
        let input = HtmlInputElement::from_value_unchecked(raw);
        let _: Element = input.into();
        let _: Node = input.into();
        let _: Element = input.as_element();

        let textarea = HtmlTextAreaElement::from_value_unchecked(raw);
        let _: Element = textarea.into();
        let _: Node = textarea.into();
        let _: Element = textarea.as_element();

        let select = HtmlSelectElement::from_value_unchecked(raw);
        let _: Element = select.into();
        let _: Node = select.into();
        let _: Element = select.as_element();

        let form = HtmlFormElement::from_value_unchecked(raw);
        let _: Element = form.into();
        let _: Node = form.into();
        let _: Element = form.as_element();

        let canvas = HtmlCanvasElement::from_value_unchecked(raw);
        let _: Element = canvas.into();
        let _: Node = canvas.into();
        let _: Element = canvas.as_element();

        // Event hierarchy: PointerEvent -> MouseEvent -> Event, KeyboardEvent / InputEvent -> Event
        let mouse = MouseEvent::from_value_unchecked(raw);
        let _: Event = mouse.into();
        let _: Event = mouse.as_event();

        let pointer = PointerEvent::from_value_unchecked(raw);
        let _: MouseEvent = pointer.into();
        let _: Event = pointer.into();
        let _: MouseEvent = pointer.as_mouse();
        let _: Event = pointer.as_event();

        let keyboard = KeyboardEvent::from_value_unchecked(raw);
        let _: Event = keyboard.into();
        let _: Event = keyboard.as_event();

        let input_ev = InputEvent::from_value_unchecked(raw);
        let _: Event = input_ev.into();
        let _: Event = input_ev.as_event();

        // Checked downcasts compile cleanly under `#![forbid(unsafe_code)]`.
        fn check_downcasts(node: Node, el: Element, ev: Event) {
            let _: Option<Element> = node.as_element();
            let _: Option<Text> = node.as_text();
            let _: Option<Comment> = node.as_comment();
            let _: Option<HtmlInputElement> = el.try_as_input();
            let _: Option<HtmlTextAreaElement> = el.try_as_textarea();
            let _: Option<HtmlSelectElement> = el.try_as_select();
            let _: Option<HtmlFormElement> = el.try_as_form();
            let _: Option<HtmlCanvasElement> = el.try_as_canvas();
            let _: Option<MouseEvent> = ev.as_mouse();
            let _: Option<PointerEvent> = ev.as_pointer();
            let _: Option<KeyboardEvent> = ev.as_keyboard();
            let _: Option<InputEvent> = ev.as_input();
        }
        let _keep: fn(Node, Element, Event) = check_downcasts;
    }

    #[test]
    fn request_init_and_method_builders_work_on_host() {
        assert_eq!(Method::Get.as_str(), "GET");
        assert_eq!(Method::Post.as_str(), "POST");
        assert_eq!(Method::Put.as_str(), "PUT");
        assert_eq!(Method::Patch.as_str(), "PATCH");
        assert_eq!(Method::Delete.as_str(), "DELETE");
        assert_eq!(Method::Head.as_str(), "HEAD");
        assert_eq!(Method::Options.as_str(), "OPTIONS");
        assert_eq!(Method::Custom("PURGE").as_str(), "PURGE");

        let _init = RequestInit::new()
            .method(Method::Post)
            .header("x-test", "1")
            .body_str("hello")
            .credentials("same-origin")
            .mode("cors")
            .cache("no-store");
    }
}
