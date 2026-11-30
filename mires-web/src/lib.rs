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

#[cfg(test)]
mod tests {
    use core::mem::size_of;

    use mires::HostHandle;

    use crate::prelude::*;

    #[test]
    fn opaque_web_handles_are_single_transparent_host_words_with_ts_types() {
        assert_eq!(size_of::<Window>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Document>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Element>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Node>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Text>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Event>(), size_of::<HostHandle>());
        assert_eq!(size_of::<HtmlCanvasElement>(), size_of::<HostHandle>());
        assert_eq!(
            size_of::<CanvasRenderingContext2D>(),
            size_of::<HostHandle>()
        );
        assert_eq!(size_of::<Storage>(), size_of::<HostHandle>());
        assert_eq!(size_of::<History>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Response>(), size_of::<HostHandle>());

        assert_eq!(Window::__MIRES_TS_TYPE, "Window");
        assert_eq!(Document::__MIRES_TS_TYPE, "Document");
        assert_eq!(Element::__MIRES_TS_TYPE, "HTMLElement");
        assert_eq!(HtmlCanvasElement::__MIRES_TS_TYPE, "HTMLCanvasElement");
        assert_eq!(
            CanvasRenderingContext2D::__MIRES_TS_TYPE,
            "CanvasRenderingContext2D"
        );
        assert_eq!(Storage::__MIRES_TS_TYPE, "Storage");
        assert_eq!(History::__MIRES_TS_TYPE, "History");
        assert_eq!(Response::__MIRES_TS_TYPE, "Response");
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
