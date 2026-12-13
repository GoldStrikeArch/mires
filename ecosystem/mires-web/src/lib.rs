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
//! Because every binding is an independent `js_bindings!` marker function, `mires-link`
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

pub use canvas::{
    CanvasRenderingContext2D, HtmlCanvasElement, ImageData, LineCap, LineJoin, TextAlign,
    TextBaseline,
};
pub use dom::{
    create_element, create_text_node, document, Comment, CssStyleDeclaration, Document, DomRect,
    DomTokenList, Element, HtmlCollection, HtmlFormElement, HtmlInputElement, HtmlSelectElement,
    HtmlTextAreaElement, InsertPosition, Node, NodeKind, NodeList, Text,
};
pub use events::{
    Event, EventListener, EventTarget, InputEvent, KeyboardEvent, MouseEvent, PointerEvent,
};
pub use fetch::{
    delete_json, fetch, fetch_with, get_json, post_json, put_json, CacheMode, Credentials, Headers,
    Method, NoBody, RequestInit, RequestMode, Response, WithBody,
};
pub use history::{history, on_popstate, History};
pub use storage::{local_storage, session_storage, Storage};
pub use timers::{
    performance_now, queue_microtask, request_animation_frame, request_animation_frame_mut,
    schedule_interval, set_interval, set_timeout, sleep, AnimationFrameHandle, IntervalHandle,
    ScheduledInterval, TimeoutHandle,
};
pub use window::{window, Location, Window};

/// Common browser imports for `mires-web` applications and UI frameworks.
pub mod prelude {
    pub use crate::canvas::{
        CanvasRenderingContext2D, HtmlCanvasElement, ImageData, LineCap, LineJoin, TextAlign,
        TextBaseline,
    };
    pub use crate::console;
    pub use crate::dom::{
        create_element, create_text_node, document, Comment, CssStyleDeclaration, Document,
        DomRect, DomTokenList, Element, HtmlCollection, HtmlFormElement, HtmlInputElement,
        HtmlSelectElement, HtmlTextAreaElement, InsertPosition, Node, NodeKind, NodeList, Text,
    };
    pub use crate::events::{
        Event, EventListener, EventTarget, InputEvent, KeyboardEvent, MouseEvent, PointerEvent,
    };
    pub use crate::fetch::{
        delete_json, fetch, fetch_with, get_json, post_json, put_json, CacheMode, Credentials,
        Headers, Method, NoBody, RequestInit, RequestMode, Response, WithBody,
    };
    pub use crate::history::{history, on_popstate, History};
    pub use crate::storage::{local_storage, session_storage, Storage};
    pub use crate::timers::{
        performance_now, queue_microtask, request_animation_frame, request_animation_frame_mut,
        schedule_interval, set_interval, set_timeout, sleep, AnimationFrameHandle, IntervalHandle,
        ScheduledInterval, TimeoutHandle,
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
    fn request_init_and_typed_web_enums_work_on_host() {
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

        let _get_init: RequestInit<NoBody> = RequestInit::get()
            .header("accept", "application/json")
            .credentials(Credentials::SameOrigin)
            .mode(RequestMode::Cors)
            .cache(CacheMode::NoCache);
        let _head_init: RequestInit<NoBody> = RequestInit::head();
        let _bodyless_custom: RequestInit<NoBody> =
            RequestInit::new().method(Method::Custom("PURGE"));

        let _post_init: RequestInit<WithBody> = RequestInit::post()
            .header("x-test", "1")
            .body_str("hello")
            .credentials(Credentials::SameOrigin)
            .mode(RequestMode::Cors)
            .cache(CacheMode::NoStore);

        fn check_canvas_and_dom_surface(
            ctx: CanvasRenderingContext2D,
            el: Element,
            node: Node,
            resp: Response,
        ) {
            ctx.with_saved(|c| {
                c.set_line_cap(LineCap::Round);
                c.set_line_join(LineJoin::Bevel);
                c.set_text_align(TextAlign::Center);
                c.set_text_baseline(TextBaseline::Middle);
            });
            el.insert_adjacent_html(InsertPosition::BeforeEnd, "<span>ok</span>");
            let _: NodeKind = node.kind();
            let _ = (resp.ok(), resp.status(), resp.redirected(), resp.headers());
            let _cloned: Response = resp.clone_response();
        }
        let _keep: fn(CanvasRenderingContext2D, Element, Node, Response) =
            check_canvas_and_dom_surface;
    }
}
