//! Layout-based FingerprintJS v5.2.0 entropy sources.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::ToString;
use alloc::vec::Vec;
use core::cell::RefCell;

use mires::{await_promise, callback, invoke, JsArray, JsValue, Promise};
use mires_web::{Document, Element, Window};

use crate::blocker_data::BLOCKER_FILTERS;
use crate::host_dom::{
    add_style_string, exit_fullscreen_dom, frame_array, fullscreen_element, is_nullish,
    natural_font_text, set_style_property, wait_for_body, with_iframe, TemporaryElement,
};
use crate::{
    call, get, is_android, is_chromium, is_chromium_128_or_newer, is_gecko, is_gecko_143_or_newer,
    is_safari_webkit, is_webkit, is_webkit_616_or_newer, new_error, number_value, object,
    parse_float, round, screen, set, set_index, sort,
};

mires::js_bindings! {
    #[js(get = "offsetWidth")]
    fn offset_width(span: Element) -> f64;
    #[js(get = "offsetHeight")]
    fn offset_height(span: Element) -> f64;
    #[js(method = "append")]
    fn append_pair(parent: Element, first: Element, second: Element);
    #[js(call = "Math.floor")]
    fn floor(value: f64) -> f64;
}

const TEST_STRING: &str = "mmMwWLliI0O&1";
const TEXT_SIZE: &str = "48px";
const BASE_FONTS: [&str; 3] = ["monospace", "sans-serif", "serif"];
const FONT_LIST: [&str; 52] = [
    "sans-serif-thin",
    "ARNO PRO",
    "Agency FB",
    "Arabic Typesetting",
    "Arial Unicode MS",
    "AvantGarde Bk BT",
    "BankGothic Md BT",
    "Batang",
    "Bitstream Vera Sans Mono",
    "Calibri",
    "Century",
    "Century Gothic",
    "Clarendon",
    "EUROSTILE",
    "Franklin Gothic",
    "Futura Bk BT",
    "Futura Md BT",
    "GOTHAM",
    "Gill Sans",
    "HELV",
    "Haettenschweiler",
    "Helvetica Neue",
    "Humanst521 BT",
    "Leelawadee",
    "Letter Gothic",
    "Levenim MT",
    "Lucida Bright",
    "Lucida Sans",
    "Menlo",
    "MS Mincho",
    "MS Outlook",
    "MS Reference Specialty",
    "MS UI Gothic",
    "MT Extra",
    "MYRIAD PRO",
    "Marlett",
    "Meiryo UI",
    "Microsoft Uighur",
    "Minion Pro",
    "Monotype Corsiva",
    "PMingLiU",
    "Pristina",
    "SCRIPTINA",
    "Segoe UI Light",
    "Serifa",
    "SimHei",
    "Small Fonts",
    "Staccato222 BT",
    "TRAJAN PRO",
    "Univers CE 55 Medium",
    "Vrinda",
    "ZWAdobeF",
];

const FONT_PREFERENCE_TEXT: &str = "mmMwWLliI0fiflO&1";
const FONT_PREFERENCES: [(&str, &str, &str); 7] = [
    ("default", "", ""),
    ("apple", "font", "-apple-system-body"),
    ("serif", "fontFamily", "serif"),
    ("sans", "fontFamily", "sans-serif"),
    ("mono", "fontFamily", "monospace"),
    ("min", "fontSize", "1px"),
    ("system", "fontFamily", "system-ui"),
];

const SCREEN_FRAME_CHECK_INTERVAL: f64 = 2_500.0;
const SCREEN_FRAME_ROUNDING: f64 = 10.0;

/// Loads the v5.2.0 font availability source.
pub fn source_fonts(_options: JsValue) -> JsValue {
    let action = callback(|_iframe: mires::JsValue, iframe_window: Window| {
        Promise::from_future(async move { collect_fonts(iframe_window).await })
    });
    with_iframe(action, JsValue::undefined(), JsValue::erase(50.0_f64))
}

async fn collect_fonts(iframe_window: Window) -> Result<JsValue, JsValue> {
    let iframe_document = iframe_window.document();
    let holder = frame_body(iframe_document)?;
    holder.style().set_property("font-size", TEXT_SIZE);
    let container = iframe_document.create_element("div");
    set_style_property(container.style(), "visibility", "hidden", "important");

    let base_spans = BASE_FONTS.map(|family| create_font_span(iframe_document, container, family));
    let mut font_spans = JsArray::new();
    let mut last_release = crate::date_now();
    for (font_index, font) in FONT_LIST.iter().enumerate() {
        for base in BASE_FONTS {
            let family = format!("'{font}',{base}");
            font_spans.push(create_font_span(iframe_document, container, &family));
        }
        if font_index % 16 == 15 {
            crate::source_checkpoint(&mut last_release).await;
        }
    }

    holder.append_child(container.as_node());
    let defaults = base_spans.map(|span| (offset_width(span), offset_height(span)));

    let mut available = JsArray::new();
    for (font_index, font) in FONT_LIST.iter().enumerate() {
        let found = defaults
            .iter()
            .enumerate()
            .any(|(index, &(width, height))| {
                let span = font_spans.get(font_index * BASE_FONTS.len() + index);
                offset_width(span) != width || offset_height(span) != height
            });
        if found {
            available.push(JsValue::erase(*font));
        }
        if font_index % 16 == 15 {
            crate::source_checkpoint(&mut last_release).await;
        }
    }
    Ok(available.as_value())
}

fn frame_body(document: Document) -> Result<Element, JsValue> {
    document
        .body()
        .ok_or_else(|| new_error("Error", "Missing iframe body"))
}

fn create_font_span(document: Document, container: Element, family: &str) -> Element {
    let span = document.create_element("span");
    let style = span.style();
    style.set_property("position", "absolute");
    style.set_property("top", "0");
    style.set_property("left", "0");
    style.set_property("font-family", family);
    span.set_text_content(TEST_STRING);
    container.append_child(span.as_node());
    span
}

/// Loads the v5.2.0 DOM blocker source.
pub fn source_dom_blockers(options: JsValue) -> JsValue {
    let debug = !is_nullish(options) && get(options, "debug").is_truthy();
    Promise::from_future(async move { collect_dom_blockers(debug).await }).as_value()
}

async fn collect_dom_blockers(debug: bool) -> Result<JsValue, JsValue> {
    if !dom_blockers_applicable() {
        return Ok(JsValue::undefined());
    }

    let blocked = get_blocked_selectors().await?;
    if debug {
        print_blocker_debug(blocked);
    }

    let mut active = JsArray::new();
    for (name, selectors) in BLOCKER_FILTERS {
        let blocked_count = selectors
            .iter()
            .filter(|selector| get(blocked, selector).is_truthy())
            .count();
        if (blocked_count as f64) > (selectors.len() as f64) * 0.6 {
            active.push(JsValue::erase(*name));
        }
    }
    sort(active);
    Ok(active.as_value())
}

/// Applies the source's exact WebKit-or-Android applicability rule.
pub fn dom_blockers_applicable() -> bool {
    is_webkit() || is_android()
}

async fn get_blocked_selectors() -> Result<JsValue, JsValue> {
    let host_document = mires_web::document();
    let mut last_release = crate::date_now();
    let root = host_document.create_element("div");
    let mut elements = JsArray::new();
    let blocked = object();
    force_show(root);

    let mut selector_index = 0;
    for (_, selectors) in BLOCKER_FILTERS {
        for selector in *selectors {
            let element = selector_to_element(host_document, selector)?;
            if element.tag_name() == "DIALOG" {
                let _ = call(element.as_value(), "show", &[]);
            }
            let holder = host_document.create_element("div");
            force_show(holder);
            holder.append_child(element.as_node());
            root.append_child(holder.as_node());
            elements.push(element);
            selector_index += 1;
            if selector_index % 32 == 0 {
                crate::source_checkpoint(&mut last_release).await;
            }
        }
    }

    let body = wait_for_body(host_document, 50.0).await?;
    body.append_child(root.as_node());
    let _cleanup = TemporaryElement(root);

    selector_index = 0;
    for (_, selectors) in BLOCKER_FILTERS {
        for selector in *selectors {
            if !get(elements.get(selector_index).as_value(), "offsetParent").is_truthy() {
                set(blocked, selector, JsValue::erase(true));
            }
            selector_index += 1;
            if selector_index % 32 == 0 {
                crate::source_checkpoint(&mut last_release).await;
            }
        }
    }
    Ok(blocked)
}

fn selector_to_element(host_document: Document, selector: &str) -> Result<Element, JsValue> {
    let parsed = parse_blocker_selector(selector)
        .ok_or_else(|| new_error("Error", &format!("Unexpected syntax '{selector}'")))?;
    let element = host_document.create_element(parsed.tag.unwrap_or("div"));
    for (name, values) in &parsed.attributes {
        let value = values.join(" ");
        if *name == "style" {
            add_style_string(element.style(), &value);
        } else {
            element.set_attribute(name, &value);
        }
    }
    Ok(element)
}

struct BlockerSelector<'a> {
    tag: Option<&'a str>,
    attributes: Vec<(&'a str, Vec<&'a str>)>,
}

fn parse_blocker_selector(selector: &str) -> Option<BlockerSelector<'_>> {
    let trimmed = selector.trim_start();
    let tag_end = trimmed
        .bytes()
        .position(|byte| !byte.is_ascii_alphabetic() && byte != b'-')
        .unwrap_or(trimmed.len());
    let tag = (tag_end > 0).then_some(&trimmed[..tag_end]);
    let rest = &trimmed[tag_end..];
    let bytes = rest.as_bytes();
    let mut attributes = Vec::<(&str, Vec<&str>)>::new();
    let mut index = 0;

    while index < bytes.len() {
        match bytes[index] {
            prefix @ (b'.' | b':' | b'#')
                if bytes
                    .get(index + 1)
                    .is_some_and(|byte| is_selector_word(*byte)) =>
            {
                let start = index + 1;
                index = start;
                while index < bytes.len() && is_selector_word(bytes[index]) {
                    index += 1;
                }
                let name = match prefix {
                    b'.' => "class",
                    b'#' => "id",
                    _ => return None,
                };
                add_selector_attribute(&mut attributes, name, &rest[start..index]);
            }
            b'[' => {
                let mut end = index + 1;
                while end < bytes.len() && bytes[end] != b']' {
                    end += 1;
                }
                if end == bytes.len() {
                    index += 1;
                    continue;
                }
                let (name, value) = parse_blocker_attribute(&rest[index + 1..end])?;
                add_selector_attribute(&mut attributes, name, value);
                index = end + 1;
            }
            _ => index += 1,
        }
    }

    Some(BlockerSelector { tag, attributes })
}

fn add_selector_attribute<'a>(
    attributes: &mut Vec<(&'a str, Vec<&'a str>)>,
    name: &'a str,
    value: &'a str,
) {
    if let Some((_, values)) = attributes
        .iter_mut()
        .find(|(attribute_name, _)| *attribute_name == name)
    {
        values.push(value);
    } else {
        attributes.push((name, alloc::vec![value]));
    }
}

fn parse_blocker_attribute(attribute: &str) -> Option<(&str, &str)> {
    let bytes = attribute.as_bytes();
    let mut index = 0;
    while index < bytes.len() && is_selector_word(bytes[index]) {
        index += 1;
    }
    if index == 0 {
        return None;
    }
    let name = &attribute[..index];
    let mut value = "";

    if index < bytes.len() && !bytes[index].is_ascii_whitespace() {
        if matches!(bytes[index], b'~' | b'|' | b'^' | b'$' | b'*') {
            index += 1;
        }
        if index == bytes.len() || bytes[index] != b'=' {
            return None;
        }
        index += 1;
        if index < bytes.len() && bytes[index] == b'"' {
            index += 1;
            let start = index;
            while index < bytes.len() && bytes[index] != b'"' {
                index += 1;
            }
            if index == bytes.len() {
                return None;
            }
            value = &attribute[start..index];
            index += 1;
        } else {
            let start = index;
            while index < bytes.len() && is_selector_word(bytes[index]) {
                index += 1;
            }
            if index == start {
                return None;
            }
            value = &attribute[start..index];
        }
    }

    if index < bytes.len() {
        if !bytes[index].is_ascii_whitespace() {
            return None;
        }
        while index < bytes.len() && bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        if index == bytes.len() || !matches!(bytes[index], b'i' | b's') {
            return None;
        }
        index += 1;
    }
    (index == bytes.len()).then_some((name, value))
}

fn is_selector_word(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')
}

fn force_show(element: Element) {
    let style = element.style();
    set_style_property(style, "visibility", "hidden", "important");
    set_style_property(style, "display", "block", "important");
}

fn print_blocker_debug(blocked: JsValue) {
    let mut message = "DOM blockers debug:\n```".to_string();
    for (name, selectors) in BLOCKER_FILTERS {
        message.push('\n');
        message.push_str(name);
        message.push(':');
        for selector in *selectors {
            message.push_str("\n  ");
            message.push_str(if get(blocked, selector).is_truthy() {
                "\u{1f6ab}"
            } else {
                "\u{27a1}\u{fe0f}"
            });
            message.push(' ');
            message.push_str(selector);
        }
    }
    message.push_str("\n```");
    mires_web::console::log(&message);
}

/// Loads the v5.2.0 font preference source.
pub fn source_font_preferences(_options: JsValue) -> JsValue {
    let action = callback(|_iframe: mires::JsValue, iframe_window: Window| {
        Promise::from_future(async move {
            let document = iframe_window.document();
            let body = frame_body(document)?;
            let ratio = iframe_window.device_pixel_ratio();
            prepare_natural_fonts(document, body, ratio, 4_000);
            Ok(collect_font_preferences(document, body, ratio))
        })
    });
    with_iframe(
        action,
        JsValue::erase(
            "<!doctype html><html><head><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">",
        ),
        JsValue::erase(50.0_f64),
    )
}

fn prepare_natural_fonts(
    iframe_document: Document,
    body: Element,
    ratio: f64,
    container_width: usize,
) {
    let body_style = body.style().as_value();
    let width = format!("{container_width}px");
    set(body_style, "width", JsValue::erase(width.as_str()));
    set(body_style, "webkitTextSizeAdjust", JsValue::erase("none"));
    set(body_style, "textSizeAdjust", JsValue::erase("none"));
    if is_chromium() {
        let zoom = (1.0 / ratio).to_string();
        set(body_style, "zoom", JsValue::erase(zoom.as_str()));
    } else if is_webkit() {
        set(body_style, "zoom", JsValue::erase("reset"));
    }

    let lines = iframe_document.create_element("div");
    lines.set_text_content(&natural_font_text(container_width));
    body.append_child(lines.as_node());
}

fn collect_font_preferences(document: Document, container: Element, ratio: f64) -> JsValue {
    let elements = FONT_PREFERENCES.map(|(_, property, value)| {
        let element = document.create_element("span");
        element.set_text_content(FONT_PREFERENCE_TEXT);
        let style = element.style();
        style.set_property("white-space", "nowrap");
        if !property.is_empty() {
            set(style.as_value(), property, value.into());
        }
        append_pair(container, document.create_element("br"), element);
        element
    });

    let normalize = is_chromium() && is_chromium_128_or_newer();
    let sizes = object();
    for (index, (name, _, _)) in FONT_PREFERENCES.iter().enumerate() {
        let raw_width = elements[index].bounding_client_rect().width();
        let width = if normalize {
            normalize_font_measurement(raw_width * ratio)
        } else {
            raw_width
        };
        set(sizes, name, JsValue::erase(width));
    }
    sizes
}

fn normalize_font_measurement(value: f64) -> f64 {
    let power = if is_android() { 1.0 } else { 1_000.0 };
    floor(value * power) / power
}

/// Module-lifetime state required by the screen-frame source.
#[derive(Clone, Default)]
pub struct ScreenFrameState(Rc<RefCell<ScreenFrameInner>>);

#[derive(Default)]
struct ScreenFrameInner {
    backup: Option<[Option<f64>; 4]>,
    timeout: Option<f64>,
}

impl ScreenFrameState {
    /// Creates isolated state. The package facade should retain one instance for the module.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears the watch and cached value. This matches upstream's test-only reset.
    pub fn reset(&self) {
        let timeout = self.0.borrow_mut().timeout.take();
        if let Some(timeout) = timeout {
            crate::clear_timeout(timeout);
        }
        self.0.borrow_mut().backup = None;
    }
}

/// Loads stabilized screen-frame collection with caller-retained module state.
pub fn source_screen_frame_with_state(_options: JsValue, state: ScreenFrameState) -> JsValue {
    if (is_webkit() && is_webkit_616_or_newer() && is_safari_webkit())
        || (is_gecko() && is_gecko_143_or_newer())
    {
        return callback(|| Promise::resolve(JsValue::undefined()));
    }
    let unstable = unstable_screen_frame_with_state(state);
    callback(move || {
        Promise::from_future(async move {
            let frame = await_promise(invoke(unstable, JsValue::undefined(), &[])).await?;
            for index in 0..4 {
                let value = crate::index(frame, index);
                if !value.is_null() {
                    set_index(
                        frame,
                        index,
                        JsValue::erase(round(number_value(value), SCREEN_FRAME_ROUNDING)),
                    );
                }
            }
            Ok(frame)
        })
    })
}

/// Loads screen-frame collection with isolated state for integration fallback.
pub fn source_screen_frame(options: JsValue) -> JsValue {
    source_screen_frame_with_state(options, ScreenFrameState::new())
}

/// Returns the unstable screen-frame getter with caller-retained module state.
pub fn unstable_screen_frame_with_state(state: ScreenFrameState) -> JsValue {
    watch_screen_frame(&state);
    callback(move || {
        let state = state.clone();
        Promise::from_future(async move {
            let mut frame = current_screen_frame();
            if frame_is_null(frame) {
                if let Some(backup) = state.0.borrow().backup {
                    return Ok(frame_array(backup));
                }
                if fullscreen_element().is_truthy() {
                    let promise = exit_fullscreen_dom()?;
                    let _ = await_promise(promise).await?;
                    frame = current_screen_frame();
                }
            }
            if !frame_is_null(frame) {
                state.0.borrow_mut().backup = Some(frame);
            }
            Ok(frame_array(frame))
        })
    })
}

/// Returns the unstable screen-frame getter with isolated state.
pub fn get_unstable_screen_frame() -> JsValue {
    unstable_screen_frame_with_state(ScreenFrameState::new())
}

fn watch_screen_frame(state: &ScreenFrameState) {
    if state.0.borrow().timeout.is_some() {
        return;
    }
    check_screen_frame(state);
}

fn check_screen_frame(state: &ScreenFrameState) {
    let frame = current_screen_frame();
    if frame_is_null(frame) {
        let callback_state = state.clone();
        let callback = callback(move || {
            callback_state.0.borrow_mut().timeout = None;
            check_screen_frame(&callback_state);
            JsValue::undefined()
        });
        let timeout = crate::set_timeout(callback, SCREEN_FRAME_CHECK_INTERVAL);
        state.0.borrow_mut().timeout = Some(timeout);
    } else {
        let mut state = state.0.borrow_mut();
        state.backup = Some(frame);
        state.timeout = None;
    }
}

fn current_screen_frame() -> [Option<f64>; 4] {
    let host_screen = screen();
    let top = finite(parse_float(get(host_screen, "availTop")));
    let left = finite(parse_float(get(host_screen, "availLeft")));
    let width = parse_float(get(host_screen, "width"))
        - parse_float(get(host_screen, "availWidth"))
        - left.unwrap_or(0.0);
    let height = parse_float(get(host_screen, "height"))
        - parse_float(get(host_screen, "availHeight"))
        - top.unwrap_or(0.0);
    [top, finite(width), finite(height), left]
}

fn finite(value: f64) -> Option<f64> {
    (!value.is_nan()).then_some(value)
}

fn frame_is_null(frame: [Option<f64>; 4]) -> bool {
    let empty = |value: Option<f64>| value.is_none_or(|value| value == 0.0);
    empty(frame[0]) && empty(frame[1]) && empty(frame[2]) && empty(frame[3])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_the_oracle_inventory() {
        assert_eq!(FONT_LIST.len(), 52);
        assert_eq!(BLOCKER_FILTERS.len(), 45);
        assert_eq!(
            BLOCKER_FILTERS
                .iter()
                .map(|(_, selectors)| selectors.len())
                .sum::<usize>(),
            205
        );
        assert_eq!(FONT_PREFERENCES.len(), 7);
    }

    #[test]
    fn frame_null_check_uses_javascript_truthiness_for_numbers() {
        assert!(frame_is_null([None, Some(0.0), Some(-0.0), None]));
        assert!(!frame_is_null([None, Some(1.0), None, None]));
        assert!(!frame_is_null([None, Some(-1.0), None, None]));
    }

    #[test]
    fn parses_every_pinned_blocker_selector_without_btree_map() {
        for (_, selectors) in BLOCKER_FILTERS {
            for selector in *selectors {
                assert!(parse_blocker_selector(selector).is_some(), "{selector}");
            }
        }
        let parsed = parse_blocker_selector("#id.a.b[title=word i]").unwrap();
        assert_eq!(parsed.tag, None);
        assert_eq!(parsed.attributes[0], ("id", alloc::vec!["id"]));
        assert_eq!(parsed.attributes[1], ("class", alloc::vec!["a", "b"]));
        assert_eq!(parsed.attributes[2], ("title", alloc::vec!["word"]));
        assert!(parse_blocker_selector(":unsupported").is_none());
    }
}
