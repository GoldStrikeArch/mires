//! Curated, zero-`unsafe` browser Web API bindings for `mires`.
//!
//! Covers the core browser surfaces needed by frameworks and interactive web apps:
//! - [`abort`] — `AbortController`, `AbortSignal`
//! - [`blob`] — `Blob`, `File`, `FileList`, `FormData`
//! - [`canvas`] — `HtmlCanvasElement`, `CanvasRenderingContext2D`, `CanvasGradient`, `CanvasRect`, `ImageData`
//! - [`console`] — `log`, `info`, `warn`, `error`, `debug`, `log_value`
//! - [`dom`] — `Document`, `Node`, `Text`, `Comment`, `Element`, `SvgElement`, form controls, `classList`, `style`, `DOMRect`, iterable `NodeList`/`HtmlCollection`
//! - [`events`] — `Event`, `MouseEvent`, `PointerEvent`, `KeyboardEvent`, `InputEvent`, `FocusEvent`, `WheelEvent`, `DragEvent`, `TouchEvent`, `CustomEvent`, `EventListenerOptions`, `dispatch_event`, RAII [`EventListener`]
//! - [`fetch`](mod@fetch) — `fetch`, `fetch_with`, `RequestInit`, `Response`, `Headers`, plus zero-derive `get_json` / `post_json` / `put_json` / `delete_json`
//! - [`history`](mod@history) — `History`, `push_state_typed`, `replace_state_typed`, `state_as`, `on_popstate`
//! - [`navigator`](mod@navigator) — `Navigator`, `Clipboard`, `MediaQueryList`
//! - [`observers`] — RAII `ResizeObserver`, `IntersectionObserver`, `MutationObserver`
//! - [`storage`] — `localStorage` and `sessionStorage` with zero-derive typed JSON helpers
//! - [`timers`] — RAII `set_timeout`, `set_interval`, `request_animation_frame`, `sleep`, `queue_microtask`, `performance_now`
//! - [`url`] — `Url`, `UrlSearchParams`, object URLs
//! - [`websocket`] — `WebSocket`, `ReadyState`, `MessageEvent`
//! - [`window`](mod@window) — `Window`, `Location`, viewport, media queries, computed styles, & scroll helpers
//!
//! Because every binding is an independent `js_bindings!` marker function, `mires-link`
//! dead-code-eliminates every API your app does not call: depending on `mires-web` adds **zero**
//! bytes to your JS bundle for unused modules.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod abort;
pub mod blob;
pub mod canvas;
pub mod console;
pub mod dom;
pub mod events;
pub mod fetch;
pub mod history;
pub mod navigator;
pub mod observers;
pub mod storage;
pub mod timers;
pub mod url;
pub mod websocket;
pub mod window;

pub use abort::{AbortController, AbortSignal};
pub use blob::{Blob, File, FileList, FileListIter, FormData};
pub use canvas::{
    CanvasGradient, CanvasRect, CanvasRenderingContext2D, HtmlCanvasElement, ImageData, LineCap,
    LineJoin, TextAlign, TextBaseline,
};
pub use dom::{
    create_element, create_text_node, document, Comment, CssStyleDeclaration, Document, DomRect,
    DomTokenList, Element, HtmlCollection, HtmlCollectionIter, HtmlFormElement, HtmlInputElement,
    HtmlSelectElement, HtmlTextAreaElement, InsertPosition, Node, NodeKind, NodeList, NodeListIter,
    SvgElement, Text,
};
pub use events::{
    dispatch_event, on_scoped, on_with_options, CustomEvent, CustomEventInit, DragEvent, Event,
    EventListener, EventListenerOptions, EventTarget, FocusEvent, InputEvent, KeyboardEvent,
    MouseEvent, PointerEvent, Touch, TouchEvent, TouchList, TouchListIter, WheelEvent,
};
pub use fetch::{
    delete_json, delete_json_codec, fetch, fetch_with, get_json, get_json_codec, post_json,
    post_json_codec, put_json, put_json_codec, BodyMethod, CacheMode, Credentials,
    CustomBodyMethod, Headers, InvalidBodyMethod, Method, NoBody, RequestInit, RequestMode,
    Response, WithBody,
};
pub use history::{history, on_popstate, History};
pub use navigator::{navigator, Clipboard, MediaQueryList, Navigator};
pub use observers::{
    IntersectionObserver, IntersectionObserverEntry, IntersectionObserverInit, MutationObserver,
    MutationObserverInit, MutationRecord, ResizeObserver, ResizeObserverEntry,
};
pub use storage::{local_storage, session_storage, Storage};
pub use timers::{
    performance_now, queue_microtask, request_animation_frame, request_animation_frame_mut,
    schedule_interval, set_interval, set_timeout, sleep, AnimationFrameHandle, IntervalHandle,
    ScheduledInterval, TimeoutHandle,
};
pub use url::{Url, UrlSearchParams};
pub use websocket::{MessageEvent, ReadyState, WebSocket};
pub use window::{window, Location, Window};

/// Disambiguated alias for DOM [`Element`] (matching [`prelude::DomElement`], avoiding collisions
/// with `mires_react::Element`).
pub type DomElement = Element;
/// Disambiguated alias for DOM [`MouseEvent`] (matching [`prelude::DomMouseEvent`]).
pub type DomMouseEvent = MouseEvent;
/// Disambiguated alias for DOM [`KeyboardEvent`] (matching [`prelude::DomKeyboardEvent`]).
pub type DomKeyboardEvent = KeyboardEvent;
/// Disambiguated alias for DOM [`FocusEvent`] (matching [`prelude::DomFocusEvent`]).
pub type DomFocusEvent = FocusEvent;

/// Common browser imports for `mires-web` applications and UI frameworks.
///
/// DOM types whose names overlap with `mires-react` (`Element`, `MouseEvent`, `KeyboardEvent`,
/// `FocusEvent`, `create_element`) are exported under `Dom*` / `create_dom_element` aliases so
/// `use mires_react::prelude::*; use mires_web::prelude::*;` compiles with zero ambiguity.
pub mod prelude {
    pub use crate::abort::{AbortController, AbortSignal};
    pub use crate::blob::{Blob, File, FileList, FileListIter, FormData};
    pub use crate::canvas::{
        CanvasGradient, CanvasRect, CanvasRenderingContext2D, HtmlCanvasElement, ImageData,
        LineCap, LineJoin, TextAlign, TextBaseline,
    };
    pub use crate::console;
    pub use crate::dom::{
        create_element as create_dom_element, create_text_node, document, Comment,
        CssStyleDeclaration, Document, DomRect, DomTokenList, Element as DomElement,
        HtmlCollection, HtmlCollectionIter, HtmlFormElement, HtmlInputElement, HtmlSelectElement,
        HtmlTextAreaElement, InsertPosition, Node, NodeKind, NodeList, NodeListIter, SvgElement,
        Text,
    };
    pub use crate::events::{
        dispatch_event, on_scoped, on_with_options, CustomEvent, CustomEventInit, DragEvent, Event,
        EventListener, EventListenerOptions, EventTarget, FocusEvent as DomFocusEvent, InputEvent,
        KeyboardEvent as DomKeyboardEvent, MouseEvent as DomMouseEvent, PointerEvent, Touch,
        TouchEvent, TouchList, TouchListIter, WheelEvent,
    };
    pub use crate::fetch::{
        delete_json, delete_json_codec, fetch, fetch_with, get_json, get_json_codec, post_json,
        post_json_codec, put_json, put_json_codec, BodyMethod, CacheMode, Credentials,
        CustomBodyMethod, Headers, InvalidBodyMethod, Method, NoBody, RequestInit, RequestMode,
        Response, WithBody,
    };
    pub use crate::history::{history, on_popstate, History};
    pub use crate::navigator::{navigator, Clipboard, MediaQueryList, Navigator};
    pub use crate::observers::{
        IntersectionObserver, IntersectionObserverEntry, IntersectionObserverInit,
        MutationObserver, MutationObserverInit, MutationRecord, ResizeObserver,
        ResizeObserverEntry,
    };
    pub use crate::storage::{local_storage, session_storage, Storage};
    pub use crate::timers::{
        performance_now, queue_microtask, request_animation_frame, request_animation_frame_mut,
        schedule_interval, set_interval, set_timeout, sleep, AnimationFrameHandle, IntervalHandle,
        ScheduledInterval, TimeoutHandle,
    };
    pub use crate::url::{Url, UrlSearchParams};
    pub use crate::websocket::{MessageEvent, ReadyState, WebSocket};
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
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::mem::size_of;

    use mires::{HostHandle, JsError, JsValue};

    use crate::prelude::*;

    #[test]
    fn opaque_web_handles_are_single_transparent_host_words_with_ts_types() {
        assert_eq!(size_of::<Window>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Location>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Document>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Node>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Text>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Comment>(), size_of::<HostHandle>());
        assert_eq!(size_of::<DomElement>(), size_of::<HostHandle>());
        assert_eq!(size_of::<SvgElement>(), size_of::<HostHandle>());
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
        assert_eq!(size_of::<DomMouseEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<PointerEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<DomKeyboardEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<InputEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<DomFocusEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<WheelEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<DragEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Touch>(), size_of::<HostHandle>());
        assert_eq!(size_of::<TouchList>(), size_of::<HostHandle>());
        assert_eq!(size_of::<TouchEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<CustomEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<HtmlCanvasElement>(), size_of::<HostHandle>());
        assert_eq!(
            size_of::<CanvasRenderingContext2D>(),
            size_of::<HostHandle>()
        );
        assert_eq!(size_of::<CanvasGradient>(), size_of::<HostHandle>());
        assert_eq!(size_of::<ImageData>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Headers>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Response>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Storage>(), size_of::<HostHandle>());
        assert_eq!(size_of::<History>(), size_of::<HostHandle>());
        assert_eq!(size_of::<AbortController>(), size_of::<HostHandle>());
        assert_eq!(size_of::<AbortSignal>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Url>(), size_of::<HostHandle>());
        assert_eq!(size_of::<UrlSearchParams>(), size_of::<HostHandle>());
        assert_eq!(size_of::<WebSocket>(), size_of::<HostHandle>());
        assert_eq!(size_of::<MessageEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Blob>(), size_of::<HostHandle>());
        assert_eq!(size_of::<File>(), size_of::<HostHandle>());
        assert_eq!(size_of::<FileList>(), size_of::<HostHandle>());
        assert_eq!(size_of::<FormData>(), size_of::<HostHandle>());
        assert_eq!(size_of::<ResizeObserverEntry>(), size_of::<HostHandle>());
        assert_eq!(
            size_of::<IntersectionObserverEntry>(),
            size_of::<HostHandle>()
        );
        assert_eq!(size_of::<MutationRecord>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Navigator>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Clipboard>(), size_of::<HostHandle>());
        assert_eq!(size_of::<MediaQueryList>(), size_of::<HostHandle>());

        assert_eq!(Window::__MIRES_TS_TYPE, "Window");
        assert_eq!(Location::__MIRES_TS_TYPE, "Location");
        assert_eq!(Document::__MIRES_TS_TYPE, "Document");
        assert_eq!(Node::__MIRES_TS_TYPE, "Node");
        assert_eq!(Text::__MIRES_TS_TYPE, "Text");
        assert_eq!(Comment::__MIRES_TS_TYPE, "Comment");
        assert_eq!(DomElement::__MIRES_TS_TYPE, "HTMLElement");
        assert_eq!(SvgElement::__MIRES_TS_TYPE, "SVGElement");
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
        assert_eq!(DomMouseEvent::__MIRES_TS_TYPE, "MouseEvent");
        assert_eq!(PointerEvent::__MIRES_TS_TYPE, "PointerEvent");
        assert_eq!(DomKeyboardEvent::__MIRES_TS_TYPE, "KeyboardEvent");
        assert_eq!(InputEvent::__MIRES_TS_TYPE, "InputEvent");
        assert_eq!(DomFocusEvent::__MIRES_TS_TYPE, "FocusEvent");
        assert_eq!(WheelEvent::__MIRES_TS_TYPE, "WheelEvent");
        assert_eq!(DragEvent::__MIRES_TS_TYPE, "DragEvent");
        assert_eq!(Touch::__MIRES_TS_TYPE, "Touch");
        assert_eq!(TouchList::__MIRES_TS_TYPE, "TouchList");
        assert_eq!(TouchEvent::__MIRES_TS_TYPE, "TouchEvent");
        assert_eq!(CustomEvent::__MIRES_TS_TYPE, "CustomEvent");
        assert_eq!(HtmlCanvasElement::__MIRES_TS_TYPE, "HTMLCanvasElement");
        assert_eq!(
            CanvasRenderingContext2D::__MIRES_TS_TYPE,
            "CanvasRenderingContext2D"
        );
        assert_eq!(CanvasGradient::__MIRES_TS_TYPE, "CanvasGradient");
        assert_eq!(ImageData::__MIRES_TS_TYPE, "ImageData");
        assert_eq!(Headers::__MIRES_TS_TYPE, "Headers");
        assert_eq!(Response::__MIRES_TS_TYPE, "Response");
        assert_eq!(Storage::__MIRES_TS_TYPE, "Storage");
        assert_eq!(History::__MIRES_TS_TYPE, "History");
        assert_eq!(AbortController::__MIRES_TS_TYPE, "AbortController");
        assert_eq!(AbortSignal::__MIRES_TS_TYPE, "AbortSignal");
        assert_eq!(Url::__MIRES_TS_TYPE, "URL");
        assert_eq!(UrlSearchParams::__MIRES_TS_TYPE, "URLSearchParams");
        assert_eq!(WebSocket::__MIRES_TS_TYPE, "WebSocket");
        assert_eq!(MessageEvent::__MIRES_TS_TYPE, "MessageEvent");
        assert_eq!(Blob::__MIRES_TS_TYPE, "Blob");
        assert_eq!(File::__MIRES_TS_TYPE, "File");
        assert_eq!(FileList::__MIRES_TS_TYPE, "FileList");
        assert_eq!(FormData::__MIRES_TS_TYPE, "FormData");
        assert_eq!(ResizeObserverEntry::__MIRES_TS_TYPE, "ResizeObserverEntry");
        assert_eq!(
            IntersectionObserverEntry::__MIRES_TS_TYPE,
            "IntersectionObserverEntry"
        );
        assert_eq!(MutationRecord::__MIRES_TS_TYPE, "MutationRecord");
        assert_eq!(Navigator::__MIRES_TS_TYPE, "Navigator");
        assert_eq!(Clipboard::__MIRES_TS_TYPE, "Clipboard");
        assert_eq!(MediaQueryList::__MIRES_TS_TYPE, "MediaQueryList");
    }

    #[test]
    fn prelude_aliases_and_root_backcompat_exports_do_not_collide() {
        // Simulate a fake React prelude defining overlapping names alongside `mires_web::prelude`.
        mod fake_react_prelude {
            #[derive(Debug, PartialEq, Eq)]
            pub struct Element;
            #[derive(Debug, PartialEq, Eq)]
            pub struct MouseEvent;
            #[derive(Debug, PartialEq, Eq)]
            pub struct KeyboardEvent;
            #[derive(Debug, PartialEq, Eq)]
            pub struct FocusEvent;
            pub fn create_element() -> Element {
                Element
            }
        }

        use crate::prelude::*;
        use fake_react_prelude::*;

        assert_eq!(create_element(), Element);
        let _ = (MouseEvent, KeyboardEvent, FocusEvent);

        // Disambiguated DOM aliases come from `mires_web::prelude` and equal root exports.
        let raw = HostHandle::__host_stub(1).as_value();
        let dom_el: DomElement = crate::Element::from_value_unchecked(raw);
        let _: crate::DomElement = dom_el;
        let dom_mouse: DomMouseEvent = crate::MouseEvent::from_value_unchecked(raw);
        let _: crate::DomMouseEvent = dom_mouse;
        let dom_key: DomKeyboardEvent = crate::KeyboardEvent::from_value_unchecked(raw);
        let _: crate::DomKeyboardEvent = dom_key;
        let dom_focus: DomFocusEvent = crate::FocusEvent::from_value_unchecked(raw);
        let _: crate::DomFocusEvent = dom_focus;
        let _fn_ptr: fn(&str) -> DomElement = create_dom_element;
    }

    #[test]
    fn extends_subtype_hierarchies_convert_without_unsafe() {
        let raw: JsValue = HostHandle::__host_stub(42).as_value();

        // DOM hierarchy: Document / Text / Comment / Element / SvgElement -> Node
        let doc = Document::from_value_unchecked(raw);
        let _: Node = doc.into();
        let _: Node = doc.as_node();

        let text = Text::from_value_unchecked(raw);
        let _: Node = text.into();
        let _: Node = text.as_node();

        let comment = Comment::from_value_unchecked(raw);
        let _: Node = comment.into();
        let _: Node = comment.as_node();

        let el = DomElement::from_value_unchecked(raw);
        let _: Node = el.into();
        let _: Node = el.as_node();

        let svg = SvgElement::from_value_unchecked(raw);
        let _: Node = svg.into();
        let _: Node = svg.as_node();

        // HTML element subtypes -> Element and Node
        let input = HtmlInputElement::from_value_unchecked(raw);
        let _: DomElement = input.into();
        let _: Node = input.into();
        let _: DomElement = input.as_element();

        let textarea = HtmlTextAreaElement::from_value_unchecked(raw);
        let _: DomElement = textarea.into();
        let _: Node = textarea.into();
        let _: DomElement = textarea.as_element();

        let select = HtmlSelectElement::from_value_unchecked(raw);
        let _: DomElement = select.into();
        let _: Node = select.into();
        let _: DomElement = select.as_element();

        let form = HtmlFormElement::from_value_unchecked(raw);
        let _: DomElement = form.into();
        let _: Node = form.into();
        let _: DomElement = form.as_element();

        let canvas = HtmlCanvasElement::from_value_unchecked(raw);
        let _: DomElement = canvas.into();
        let _: Node = canvas.into();
        let _: DomElement = canvas.as_element();

        // File -> Blob
        let file = File::from_value_unchecked(raw);
        let _: Blob = file.into();
        let _: Blob = file.as_blob();

        // Event hierarchy
        let mouse = DomMouseEvent::from_value_unchecked(raw);
        let _: Event = mouse.into();
        let _: Event = mouse.as_event();

        let pointer = PointerEvent::from_value_unchecked(raw);
        let _: DomMouseEvent = pointer.into();
        let _: Event = pointer.into();
        let _: DomMouseEvent = pointer.as_mouse();
        let _: Event = pointer.as_event();

        let wheel = WheelEvent::from_value_unchecked(raw);
        let _: DomMouseEvent = wheel.into();
        let _: Event = wheel.into();
        let _: DomMouseEvent = wheel.as_mouse();
        let _: Event = wheel.as_event();

        let drag = DragEvent::from_value_unchecked(raw);
        let _: DomMouseEvent = drag.into();
        let _: Event = drag.into();
        let _: DomMouseEvent = drag.as_mouse();
        let _: Event = drag.as_event();

        let keyboard = DomKeyboardEvent::from_value_unchecked(raw);
        let _: Event = keyboard.into();
        let _: Event = keyboard.as_event();

        let input_ev = InputEvent::from_value_unchecked(raw);
        let _: Event = input_ev.into();
        let _: Event = input_ev.as_event();

        let focus_ev = DomFocusEvent::from_value_unchecked(raw);
        let _: Event = focus_ev.into();
        let _: Event = focus_ev.as_event();

        let touch_ev = TouchEvent::from_value_unchecked(raw);
        let _: Event = touch_ev.into();
        let _: Event = touch_ev.as_event();

        let custom_ev = CustomEvent::from_value_unchecked(raw);
        let _: Event = custom_ev.into();
        let _: Event = custom_ev.as_event();

        let msg_ev = MessageEvent::from_value_unchecked(raw);
        let _: Event = msg_ev.into();
        let _: Event = msg_ev.as_event();

        // Checked downcasts compile cleanly under `#![forbid(unsafe_code)]`.
        fn check_downcasts(node: Node, el: DomElement, ev: Event) {
            let _: Option<DomElement> = node.as_element();
            let _: Option<SvgElement> = node.as_svg_element();
            let _: Option<Text> = node.as_text();
            let _: Option<Comment> = node.as_comment();
            let _: Option<HtmlInputElement> = el.try_as_input();
            let _: Option<HtmlTextAreaElement> = el.try_as_textarea();
            let _: Option<HtmlSelectElement> = el.try_as_select();
            let _: Option<HtmlFormElement> = el.try_as_form();
            let _: Option<HtmlCanvasElement> = el.try_as_canvas();
            let _: Option<SvgElement> = el.try_as_svg();
            let _: Option<JsValue> = ev.target_raw();
            let _: Option<JsValue> = ev.current_target_raw();
            let _: Option<DomElement> = ev.target();
            let _: Option<DomElement> = ev.current_target();
            let _: Option<DomMouseEvent> = ev.as_mouse();
            let _: Option<PointerEvent> = ev.as_pointer();
            let _: Option<DomKeyboardEvent> = ev.as_keyboard();
            let _: Option<InputEvent> = ev.as_input();
            let _: Option<DomFocusEvent> = ev.as_focus();
            let _: Option<WheelEvent> = ev.as_wheel();
            let _: Option<DragEvent> = ev.as_drag();
            let _: Option<TouchEvent> = ev.as_touch();
            let _: Option<CustomEvent> = ev.as_custom();
            let _: Option<MessageEvent> = ev.as_message();
        }
        let _keep: fn(Node, DomElement, Event) = check_downcasts;
    }

    #[test]
    fn request_init_duplicate_headers_transitions_and_typed_enums_work_on_host() {
        assert_eq!(Method::Get.as_str(), "GET");
        assert_eq!(Method::Post.as_str(), "POST");
        assert_eq!(Method::Put.as_str(), "PUT");
        assert_eq!(Method::Patch.as_str(), "PATCH");
        assert_eq!(Method::Delete.as_str(), "DELETE");
        assert_eq!(Method::Head.as_str(), "HEAD");
        assert_eq!(Method::Options.as_str(), "OPTIONS");
        assert_eq!(Method::Custom("PURGE").as_str(), "PURGE");

        assert_eq!(Credentials::Omit.as_str(), "omit");
        assert_eq!(Credentials::SameOrigin.as_str(), "same-origin");
        assert_eq!(Credentials::Include.as_str(), "include");

        assert_eq!(RequestMode::Cors.as_str(), "cors");
        assert_eq!(RequestMode::NoCors.as_str(), "no-cors");
        assert_eq!(RequestMode::SameOrigin.as_str(), "same-origin");

        assert_eq!(CacheMode::Default.as_str(), "default");
        assert_eq!(CacheMode::NoStore.as_str(), "no-store");
        assert_eq!(CacheMode::Reload.as_str(), "reload");
        assert_eq!(CacheMode::NoCache.as_str(), "no-cache");
        assert_eq!(CacheMode::ForceCache.as_str(), "force-cache");
        assert_eq!(CacheMode::OnlyIfCached.as_str(), "only-if-cached");

        assert_eq!(ReadyState::from_raw(0), ReadyState::Connecting);
        assert_eq!(ReadyState::from_raw(1), ReadyState::Open);
        assert_eq!(ReadyState::from_raw(2), ReadyState::Closing);
        assert_eq!(ReadyState::from_raw(3), ReadyState::Closed);
        assert_eq!(ReadyState::from_raw(99), ReadyState::Closed);
        assert_eq!(ReadyState::Connecting.as_u16(), 0);
        assert_eq!(ReadyState::Open.as_u16(), 1);
        assert_eq!(ReadyState::Closing.as_u16(), 2);
        assert_eq!(ReadyState::Closed.as_u16(), 3);

        assert_eq!(LineCap::Butt.as_str(), "butt");
        assert_eq!(LineCap::Round.as_str(), "round");
        assert_eq!(LineCap::Square.as_str(), "square");

        assert_eq!(LineJoin::Bevel.as_str(), "bevel");
        assert_eq!(LineJoin::Round.as_str(), "round");
        assert_eq!(LineJoin::Miter.as_str(), "miter");

        assert_eq!(TextAlign::Left.as_str(), "left");
        assert_eq!(TextAlign::Right.as_str(), "right");
        assert_eq!(TextAlign::Center.as_str(), "center");
        assert_eq!(TextAlign::Start.as_str(), "start");
        assert_eq!(TextAlign::End.as_str(), "end");

        assert_eq!(TextBaseline::Top.as_str(), "top");
        assert_eq!(TextBaseline::Hanging.as_str(), "hanging");
        assert_eq!(TextBaseline::Middle.as_str(), "middle");
        assert_eq!(TextBaseline::Alphabetic.as_str(), "alphabetic");
        assert_eq!(TextBaseline::Ideographic.as_str(), "ideographic");
        assert_eq!(TextBaseline::Bottom.as_str(), "bottom");

        assert_eq!(InsertPosition::BeforeBegin.as_str(), "beforebegin");
        assert_eq!(InsertPosition::AfterBegin.as_str(), "afterbegin");
        assert_eq!(InsertPosition::BeforeEnd.as_str(), "beforeend");
        assert_eq!(InsertPosition::AfterEnd.as_str(), "afterend");

        assert_eq!(NodeKind::from_node_type(1), NodeKind::Element);
        assert_eq!(NodeKind::from_node_type(3), NodeKind::Text);
        assert_eq!(NodeKind::from_node_type(4), NodeKind::CdataSection);
        assert_eq!(NodeKind::from_node_type(7), NodeKind::ProcessingInstruction);
        assert_eq!(NodeKind::from_node_type(8), NodeKind::Comment);
        assert_eq!(NodeKind::from_node_type(9), NodeKind::Document);
        assert_eq!(NodeKind::from_node_type(10), NodeKind::DocumentType);
        assert_eq!(NodeKind::from_node_type(11), NodeKind::DocumentFragment);
        assert_eq!(NodeKind::from_node_type(99), NodeKind::Other(99));
        assert_eq!(NodeKind::Element.as_node_type(), Node::ELEMENT_NODE);
        assert_eq!(NodeKind::Text.as_node_type(), Node::TEXT_NODE);
        assert_eq!(NodeKind::Comment.as_node_type(), Node::COMMENT_NODE);

        let raw = HostHandle::__host_stub(9).as_value();
        let sig = AbortSignal::from_value_unchecked(raw);
        let blob = Blob::from_value_unchecked(raw);
        let form_data = FormData::from_value_unchecked(raw);

        // Duplicate headers are preserved in order rather than overwritten.
        let get_init: RequestInit<NoBody> = RequestInit::get()
            .header("x-tag", "alpha")
            .header("x-tag", "beta")
            .signal(&sig)
            .credentials(Credentials::SameOrigin)
            .mode(RequestMode::Cors)
            .cache(CacheMode::NoCache);
        assert_eq!(
            get_init.headers_list(),
            &[
                (String::from("x-tag"), String::from("alpha")),
                (String::from("x-tag"), String::from("beta")),
            ]
        );

        // Transition NoBody -> WithBody preserves headers and enables body builders.
        let transitioned: RequestInit<WithBody> = get_init
            .method_with_body(BodyMethod::Post)
            .body_bytes(&[1, 2, 3, 4]);
        assert_eq!(transitioned.headers_list().len(), 2);

        let _head_init: RequestInit<NoBody> = RequestInit::head();
        let _bodyless_custom: RequestInit<NoBody> =
            RequestInit::new().method(Method::Custom("PURGE"));
        let _blob_init: RequestInit<WithBody> = RequestInit::put().body_blob(&blob);
        let _form_init: RequestInit<WithBody> = RequestInit::post().body_form_data(&form_data);
        let _post_init: RequestInit<WithBody> = RequestInit::post()
            .header("x-test", "1")
            .body_str("hello")
            .credentials(Credentials::SameOrigin)
            .mode(RequestMode::Cors)
            .cache(CacheMode::NoStore);
    }

    #[test]
    fn image_data_and_observer_builders_validate_on_host() {
        assert!(ImageData::new(0, 10).is_err());
        assert!(ImageData::new(10, 0).is_err());
        assert!(ImageData::from_bytes(&[0, 1, 2], 1, 1).is_err());
        assert!(ImageData::from_bytes(&[], 0, 0).is_err());

        let io_init = IntersectionObserverInit::new()
            .root_margin("10px")
            .threshold(0.25)
            .threshold(0.75);
        assert_eq!(io_init.root_margin_str(), Some("10px"));
        assert_eq!(io_init.threshold_values(), &[0.25, 0.75]);

        let mo_init = MutationObserverInit::new()
            .child_list(true)
            .attributes(true)
            .subtree(true)
            .attribute_old_value(true)
            .attribute_filter(vec![String::from("class"), String::from("data-state")]);
        assert!(mo_init.is_child_list());
        assert!(mo_init.is_attributes());
        assert!(!mo_init.is_character_data());
        assert!(mo_init.is_subtree());
    }

    #[test]
    fn zero_derive_marshal_pool_and_expanded_web_apis_compile_cleanly() {
        // Deliberately NO `#[derive(ToJs, FromJs)]` on this type!
        #[expect(
            dead_code,
            reason = "compile-time type-check fixture for zero-derive APIs"
        )]
        struct PlainUser {
            id: u32,
            name: String,
        }

        async fn check_async_surfaces(
            resp: Response,
            blob: Blob,
            file: File,
            clipboard: Clipboard,
        ) -> Result<(), JsError> {
            let user = PlainUser {
                id: 1,
                name: String::from("Ada"),
            };
            let _init = RequestInit::post().body_json(&user)?;
            let _u1: PlainUser = get_json("/api/user").await?;
            let _u2: PlainUser = post_json("/api/user", &user).await?;
            let _u3: PlainUser = put_json("/api/user/1", &user).await?;
            let _u4: PlainUser = delete_json("/api/user/1").await?;
            let _: PlainUser = resp.json().await?;
            let _ = (blob.text().await?, blob.bytes().await?);
            let _ = (file.text().await?, file.bytes().await?);
            clipboard.write_text("hi").await?;
            let _ = clipboard.read_text().await?;
            Ok(())
        }

        fn check_canvas_and_storage(
            ctx: CanvasRenderingContext2D,
            canvas: HtmlCanvasElement,
            img: ImageData,
            storage: Storage,
            hist: History,
        ) {
            let user = PlainUser {
                id: 7,
                name: String::from("Grace"),
            };
            let _ = storage.set_json("user", &user);
            let _: Result<Option<PlainUser>, JsError> = storage.get_json("user");
            let _ = hist.push_state_typed(&user, "/users/7");
            let _ = hist.replace_state_typed(&user, "/users/7");
            let _: Result<Option<PlainUser>, JsError> = hist.state_as();

            ctx.with_saved(|c| {
                c.set_line_cap(LineCap::Round);
                c.set_line_join(LineJoin::Bevel);
                c.set_line_dash(&[4.0, 2.0]);
                c.set_line_dash_offset(1.0);
                let _ = c.line_dash_offset();
                c.set_shadow_blur(8.0);
                c.set_shadow_color("rgba(0,0,0,0.2)");
                c.set_shadow_offset_x(2.0);
                c.set_shadow_offset_y(4.0);
                let _ = (
                    c.shadow_blur(),
                    c.shadow_color(),
                    c.shadow_offset_x(),
                    c.shadow_offset_y(),
                );
                let grad = c.create_linear_gradient(0.0, 0.0, 100.0, 0.0);
                grad.add_color_stop(0.0, "#fff");
                c.set_fill_style_gradient(grad);
                let rad = c.create_radial_gradient(10.0, 10.0, 1.0, 10.0, 10.0, 20.0);
                c.set_stroke_style_gradient(rad);
                c.arc_to(10.0, 10.0, 20.0, 20.0, 5.0);
                c.ellipse(50.0, 50.0, 20.0, 10.0, 0.0, 0.0, core::f64::consts::TAU);
                c.round_rect(0.0, 0.0, 40.0, 20.0, 4.0);
                c.draw_image(canvas, 0.0, 0.0);
                c.draw_image_region(
                    canvas,
                    CanvasRect::new(0.0, 0.0, 10.0, 10.0),
                    CanvasRect::new(5.0, 5.0, 20.0, 20.0),
                );
                c.set_text_align(TextAlign::Center);
                c.set_text_baseline(TextBaseline::Middle);
            });
            let _ = canvas.to_data_url("image/png");
            let _ = img.data_raw();
            let _: Vec<u8> = img.data_bytes();
            img.set_data_bytes(&[255, 0, 0, 255]);
            let _: Option<[u8; 4]> = img.get_pixel(0, 0);
            img.set_pixel(0, 0, [0, 255, 0, 255]);
        }

        fn check_dom_and_forms(
            el: DomElement,
            input: HtmlInputElement,
            textarea: HtmlTextAreaElement,
            node: Node,
            list: NodeList,
            coll: HtmlCollection,
        ) {
            fn assert_iter<I>(_: I)
            where
                I: Iterator<Item = DomElement>
                    + DoubleEndedIterator
                    + ExactSizeIterator
                    + core::iter::FusedIterator,
            {
            }
            assert_iter(list.iter());
            assert_iter(coll.iter());

            for child in list {
                let _ = (
                    child.js_id(),
                    child.js_class_name(),
                    child.js_text_content(),
                    child.js_value(),
                    child.js_get_attribute("href"),
                );
            }
            for child in coll {
                child.dataset_set("active", "true");
                let _ = child.dataset_get("active");
                child.scroll_by(0.0, 12.0);
            }
            el.append(node);
            el.prepend(node);
            el.before(node);
            el.after(node);
            el.insert_adjacent_html(InsertPosition::BeforeEnd, "<span>ok</span>");
            let _ = (el.matches(".item"), el.closest("ul"));
            let _ = (
                input.input_type(),
                input.placeholder(),
                input.name(),
                input.min(),
                input.max(),
                input.step(),
                input.required(),
                input.disabled(),
                input.files(),
                input.selection_start(),
                input.selection_end(),
            );
            input.set_input_type("email");
            input.set_placeholder("a@b.c");
            input.set_name("email");
            input.set_required(true);
            input.set_disabled(false);
            input.focus();
            input.blur();
            input.select();

            let _ = (
                textarea.placeholder(),
                textarea.name(),
                textarea.rows(),
                textarea.cols(),
                textarea.disabled(),
                textarea.read_only(),
            );
            textarea.focus();
        }

        fn check_web_apis(
            el: DomElement,
            node: Node,
            headers: Headers,
            win: Window,
            nav: Navigator,
            mql: MediaQueryList,
            ctrl: AbortController,
        ) {
            let _: Vec<(String, String)> = headers.entries();
            headers.for_each(|_k, _v| {});
            let sig = ctrl.signal();
            let _l_abort = sig.on_abort(|_| {});
            ctrl.abort();
            ctrl.abort_with_reason("cancelled");
            let _ = (sig.aborted(), sig.reason(), AbortSignal::timeout(500));

            let _ = Url::parse("https://example.com/?a=1");
            let _ = Url::parse_with_base("/docs", "https://example.com");
            let params = UrlSearchParams::from_str("a=1&a=2");
            let _ = (
                params.get("a"),
                params.get_all("a"),
                params.has("a"),
                params.entries(),
                params.to_string(),
            );
            let blob = Blob::from_str("hello", "text/plain");
            let url = Url::create_object_url(&blob);
            Url::revoke_object_url(&url);
            let fd = FormData::new();
            fd.append_str("k", "v");
            fd.append_blob("f", &blob);
            let _ = (fd.get("k"), fd.has("k"));
            fd.delete("k");

            if let Ok(ws) = WebSocket::connect("wss://example.com/ws") {
                let _ = (
                    ws.ready_state(),
                    ws.send_str("ping"),
                    ws.send_bytes(&[1, 2]),
                    ws.close_with_code(1000, "bye"),
                );
                let _l1 = ws.on_open(|_| {});
                let _l2 = ws.on_message(|msg| {
                    let _ = (msg.data_str(), msg.data_bytes());
                });
                let _l3 = ws.on_error(|_| {});
                let _l4 = ws.on_close(|_| {});
                ws.close();
            }

            let ro = ResizeObserver::new(|entries| {
                for entry in entries {
                    let _ = (entry.target(), entry.content_rect());
                }
            });
            ro.observe(el);
            ro.unobserve(el);
            ro.disconnect();

            let io = IntersectionObserver::new(|entries| {
                for entry in entries {
                    let _ = (entry.is_intersecting(), entry.intersection_ratio());
                }
            });
            io.observe(el);
            io.forget();

            let mo = MutationObserver::new(|records| {
                for rec in records {
                    let _ = (rec.record_type(), rec.target(), rec.attribute_name());
                }
            });
            let _ = mo.observe(node, &MutationObserverInit::new().child_list(true));

            let _ = (
                win.navigator(),
                win.match_media("(prefers-color-scheme: dark)"),
                win.get_computed_style(el),
                nav.user_agent(),
                nav.language(),
                nav.on_line(),
                nav.clipboard(),
                mql.matches(),
                mql.media(),
            );
            let _l_mql = mql.on_change(|_| {});
        }

        let _keep_async = check_async_surfaces;
        let _keep_canvas = check_canvas_and_storage;
        let _keep_dom = check_dom_and_forms;
        let _keep_web = check_web_apis;
    }
}
