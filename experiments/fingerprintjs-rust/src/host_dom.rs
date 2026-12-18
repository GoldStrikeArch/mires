//! The DOM operations shared by layout-based entropy sources.

use alloc::string::String;
use alloc::{format, rc::Rc};
use core::cell::Cell;

use mires::{await_promise, callback, invoke, try_host, JsArray, JsValue, Promise};
use mires_web::{CssStyleDeclaration, Document, Element};

use crate::{document, get, has, number_value, promise, set, string_value, wait};

/// Returns whether a host value is either `null` or `undefined`.
pub fn is_nullish(value: JsValue) -> bool {
    value.is_null() || value.is_undefined()
}

/// Converts a host value using JavaScript's `String` constructor.
pub fn host_string(value: JsValue) -> &'static str {
    string_value(value).read()
}

pub(crate) async fn wait_dom(milliseconds: f64) -> Result<(), JsValue> {
    wait(milliseconds).await.map(|_| ())
}

pub(crate) async fn wait_for_body(document: Document, interval: f64) -> Result<Element, JsValue> {
    loop {
        if let Some(body) = document.body() {
            return Ok(body);
        }
        wait_dom(interval).await?;
    }
}

mires::js_bindings! {
    #[js(method = "setProperty")]
    pub fn set_style_property(style: CssStyleDeclaration, name: &str, value: &str, priority: &str);
}

/// Adds declarations from the limited style strings used by blocker selectors.
pub fn add_style_string(style: CssStyleDeclaration, source: &str) {
    for declaration in source.split(';') {
        let Some((name, raw_value)) = declaration.split_once(':') else {
            continue;
        };
        let name = name.trim();
        if name.is_empty()
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            continue;
        }
        let raw_value = raw_value.trim();
        if raw_value.is_empty() {
            continue;
        }
        let (value, priority) = raw_value
            .strip_suffix("!important")
            .map_or((raw_value, ""), |value| (value.trim_end(), "important"));
        set_style_property(style, name, value, priority);
    }
}

/// Invokes an arbitrary host action inside a temporary hidden iframe.
pub fn with_iframe(action: JsValue, initial_html: JsValue, poll_interval: JsValue) -> JsValue {
    Promise::from_future(async move {
        let milliseconds = if poll_interval.is_undefined() {
            50.0
        } else {
            number_value(poll_interval)
        };
        with_iframe_async(action, initial_html, milliseconds).await
    })
    .as_value()
}

/// Implements the asynchronous iframe lifetime for Rust-created and arbitrary actions.
pub async fn with_iframe_async(
    action: JsValue,
    initial_html: JsValue,
    poll_interval: f64,
) -> Result<JsValue, JsValue> {
    let outer_document = mires_web::document();
    let body = wait_for_body(outer_document, poll_interval).await?;
    let frame = outer_document.create_element("iframe");
    let _cleanup = TemporaryElement(frame);
    iframe_load_promise(frame, body, initial_html).await?;
    let iframe = frame.as_value();

    let iframe_window = loop {
        let value = get(iframe, "contentWindow");
        if !is_nullish(value) {
            let iframe_document = get(value, "document");
            if !is_nullish(iframe_document) && !is_nullish(get(iframe_document, "body")) {
                break value;
            }
        }
        wait_dom(poll_interval).await?;
    };

    let result = try_host(move || invoke(action, JsValue::undefined(), &[iframe, iframe_window]))?;
    await_promise(result).await
}

pub(crate) struct TemporaryElement(pub Element);

impl Drop for TemporaryElement {
    fn drop(&mut self) {
        self.0.remove();
    }
}

fn iframe_load_promise(frame: Element, body: Element, initial_html: JsValue) -> Promise {
    let iframe = frame.as_value();
    promise(move |resolve, reject| {
        let complete = Rc::new(Cell::new(false));
        let resolve_complete = Rc::clone(&complete);
        let resolve_once = callback(move || {
            if !resolve_complete.replace(true) {
                let _ = invoke(resolve, JsValue::undefined(), &[JsValue::undefined()]);
            }
            JsValue::undefined()
        });
        let reject_complete = Rc::clone(&complete);
        let reject_once = callback(move |error: mires::JsValue| {
            if !reject_complete.replace(true) {
                let _ = invoke(reject, JsValue::undefined(), &[error]);
            }
            JsValue::undefined()
        });

        let setup = try_host(move || {
            set(iframe, "onload", resolve_once);
            set(iframe, "onerror", reject_once);
            let style = frame.style();
            set_style_property(style, "display", "block", "important");
            style.set_property("position", "absolute");
            style.set_property("top", "0");
            style.set_property("left", "0");
            style.set_property("visibility", "hidden");
            if initial_html.is_truthy() && has(iframe, "srcdoc") {
                set(iframe, "srcdoc", initial_html);
            } else {
                set(iframe, "src", JsValue::erase("about:blank"));
            }
            body.append_child(frame.as_node());
            check_iframe_ready(iframe, Rc::clone(&complete), resolve_once);
            JsValue::undefined()
        });
        if let Err(error) = setup {
            let _ = invoke(reject_once, JsValue::undefined(), &[error]);
        }
    })
}

fn check_iframe_ready(iframe: JsValue, complete: Rc<Cell<bool>>, resolve: JsValue) {
    if complete.get() {
        return;
    }
    let iframe_window = get(iframe, "contentWindow");
    if !is_nullish(iframe_window) {
        let iframe_document = get(iframe_window, "document");
        if !is_nullish(iframe_document)
            && host_string(get(iframe_document, "readyState")) == "complete"
        {
            let _ = invoke(resolve, JsValue::undefined(), &[]);
            return;
        }
    }
    let _poll =
        mires_web::timers::set_timeout(10, move || check_iframe_ready(iframe, complete, resolve));
}

/// Returns the current fullscreen element using every upstream vendor fallback.
pub fn fullscreen_element() -> JsValue {
    let host_document = document();
    for name in [
        "fullscreenElement",
        "msFullscreenElement",
        "mozFullScreenElement",
        "webkitFullscreenElement",
    ] {
        let value = get(host_document, name);
        if value.is_truthy() {
            return value;
        }
    }
    JsValue::null()
}

/// Exits fullscreen with the owning document as `this`.
pub(crate) fn exit_fullscreen_dom() -> Result<JsValue, JsValue> {
    let host_document = document();
    let mut function = JsValue::undefined();
    for name in [
        "exitFullscreen",
        "msExitFullscreen",
        "mozCancelFullScreen",
        "webkitExitFullscreen",
    ] {
        let candidate = get(host_document, name);
        if candidate.is_truthy() {
            function = candidate;
            break;
        }
    }
    try_host(move || invoke(function, host_document, &[]))
}

/// Builds the repeated words used to expose natural font sizing.
pub fn natural_font_text(container_width: usize) -> String {
    let count = container_width / 20;
    let mut output = String::new();
    for index in 0..count {
        if index > 0 {
            output.push(' ');
        }
        output.push_str("word");
    }
    output
}

/// Returns a native array containing four optional frame sides.
pub fn frame_array(frame: [Option<f64>; 4]) -> JsValue {
    let mut output = JsArray::new();
    for value in frame {
        output.push(value.map_or_else(JsValue::null, JsValue::erase));
    }
    output.as_value()
}

/// Formats an integer CSS pixel width.
pub fn pixel_width(value: usize) -> String {
    format!("{value}px")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_natural_font_filler_exactly() {
        let text = natural_font_text(4_000);
        assert_eq!(text.split(' ').count(), 200);
        assert_eq!(text.len(), 999);
        assert!(text.starts_with("word word"));
        assert!(text.ends_with("word"));
    }
}
