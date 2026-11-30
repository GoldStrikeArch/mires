//! Core DOM node, document, element, form control, classList, and style bindings.

use alloc::string::{String, ToString};
use mires::{js_bindings, js_opaque, HostHandle, JsFn, JsString, JsValue};

use crate::canvas::HtmlCanvasElement;
use crate::events::{Event, EventListener};

/// An opaque browser `Document` handle.
#[js_opaque(ts = "Document")]
#[derive(Clone, Copy)]
pub struct Document(pub HostHandle);

/// An opaque browser DOM `Node` handle (element, text, comment, or fragment).
#[js_opaque(ts = "Node")]
#[derive(Clone, Copy)]
pub struct Node(pub HostHandle);

/// An opaque browser DOM `Text` node handle.
#[js_opaque(ts = "Text")]
#[derive(Clone, Copy)]
pub struct Text(pub HostHandle);

/// An opaque browser DOM `Comment` node handle.
#[js_opaque(ts = "Comment")]
#[derive(Clone, Copy)]
pub struct Comment(pub HostHandle);

/// An opaque browser `HTMLElement` handle.
#[js_opaque(ts = "HTMLElement")]
#[derive(Clone, Copy)]
pub struct Element(pub HostHandle);

/// An opaque browser `HTMLInputElement` handle.
#[js_opaque(ts = "HTMLInputElement")]
#[derive(Clone, Copy)]
pub struct HtmlInputElement(pub HostHandle);

/// An opaque browser `HTMLTextAreaElement` handle.
#[js_opaque(ts = "HTMLTextAreaElement")]
#[derive(Clone, Copy)]
pub struct HtmlTextAreaElement(pub HostHandle);

/// An opaque browser `HTMLSelectElement` handle.
#[js_opaque(ts = "HTMLSelectElement")]
#[derive(Clone, Copy)]
pub struct HtmlSelectElement(pub HostHandle);

/// An opaque browser `HTMLFormElement` handle.
#[js_opaque(ts = "HTMLFormElement")]
#[derive(Clone, Copy)]
pub struct HtmlFormElement(pub HostHandle);

/// An opaque browser `DOMTokenList` (`element.classList`) handle.
#[js_opaque(ts = "DOMTokenList")]
#[derive(Clone, Copy)]
pub struct DomTokenList(pub HostHandle);

/// An opaque browser `CSSStyleDeclaration` (`element.style`) handle.
#[js_opaque(ts = "CSSStyleDeclaration")]
#[derive(Clone, Copy)]
pub struct CssStyleDeclaration(pub HostHandle);

/// An opaque browser `DOMRect` (`element.getBoundingClientRect()`) handle.
#[js_opaque(ts = "DOMRect")]
#[derive(Clone, Copy)]
pub struct DomRect(pub HostHandle);

/// An opaque browser `NodeListOf<HTMLElement>` handle.
#[js_opaque(ts = "NodeListOf<HTMLElement>")]
#[derive(Clone, Copy)]
pub struct NodeList(pub HostHandle);

/// An opaque browser `HTMLCollection` handle.
#[js_opaque(ts = "HTMLCollection")]
#[derive(Clone, Copy)]
pub struct HtmlCollection(pub HostHandle);

/// Returns the browser `document` global object.
#[must_use]
pub fn document() -> Document {
    js_document()
}

/// Shorthand for `document().create_element(tag)`.
#[must_use]
pub fn create_element(tag: &str) -> Element {
    document().create_element(tag)
}

/// Shorthand for `document().create_text_node(text)`.
#[must_use]
pub fn create_text_node(text: &str) -> Text {
    document().create_text_node(text)
}

impl Document {
    /// Views this document as a generic DOM [`Node`].
    #[must_use]
    pub fn as_node(self) -> Node {
        Node(self.0)
    }

    /// Returns `document.body`, if present.
    #[must_use]
    pub fn body(self) -> Option<Element> {
        doc_body(self)
    }

    /// Returns `document.head`, if present.
    #[must_use]
    pub fn head(self) -> Option<Element> {
        doc_head(self)
    }

    /// Returns `document.documentElement` (`<html>`), if present.
    #[must_use]
    pub fn document_element(self) -> Option<Element> {
        doc_element(self)
    }

    /// Returns `document.activeElement`, if any.
    #[must_use]
    pub fn active_element(self) -> Option<Element> {
        doc_active_element(self)
    }

    /// Reads `document.title`.
    #[must_use]
    pub fn title(self) -> String {
        doc_get_title(self).to_string()
    }

    /// Sets `document.title`.
    pub fn set_title(self, title: &str) {
        doc_set_title(self, title);
    }

    /// Looks up an element by ID (`document.getElementById(id)`).
    #[must_use]
    pub fn get_element_by_id(self, id: &str) -> Option<Element> {
        doc_get_element_by_id(self, id)
    }

    /// Finds the first element matching a CSS selector (`document.querySelector(selector)`).
    #[must_use]
    pub fn query_selector(self, selector: &str) -> Option<Element> {
        doc_query_selector(self, selector)
    }

    /// Finds all elements matching a CSS selector (`document.querySelectorAll(selector)`).
    #[must_use]
    pub fn query_selector_all(self, selector: &str) -> NodeList {
        doc_query_selector_all(self, selector)
    }

    /// Creates a new HTML element (`document.createElement(tag)`).
    #[must_use]
    pub fn create_element(self, tag: &str) -> Element {
        doc_create_element(self, tag)
    }

    /// Creates a namespaced element (`document.createElementNS(namespace, tag)`), e.g. SVG.
    #[must_use]
    pub fn create_element_ns(self, namespace: &str, tag: &str) -> Element {
        doc_create_element_ns(self, namespace, tag)
    }

    /// Creates a new DOM `Text` node (`document.createTextNode(text)`).
    #[must_use]
    pub fn create_text_node(self, text: &str) -> Text {
        doc_create_text_node(self, text)
    }

    /// Creates a new DOM `Comment` node (`document.createComment(data)`).
    #[must_use]
    pub fn create_comment(self, data: &str) -> Comment {
        doc_create_comment(self, data)
    }

    /// Creates a lightweight `DocumentFragment` (`document.createDocumentFragment()`).
    #[must_use]
    pub fn create_document_fragment(self) -> Node {
        doc_create_fragment(self)
    }

    /// Attaches an event listener on `document`.
    pub fn on(self, event_type: &str, handler: impl FnMut(Event) + 'static) -> EventListener {
        self.on_fn(event_type, JsFn::new_mut(handler))
    }

    /// Attaches a typed [`JsFn`] event listener on `document`.
    pub fn on_fn(self, event_type: &str, listener: JsFn<(Event,), ()>) -> EventListener {
        EventListener::attach(self.as_value(), event_type, listener)
    }
}

impl Node {
    /// `Node.ELEMENT_NODE` constant (`1`).
    pub const ELEMENT_NODE: u32 = 1;
    /// `Node.TEXT_NODE` constant (`3`).
    pub const TEXT_NODE: u32 = 3;
    /// `Node.COMMENT_NODE` constant (`8`).
    pub const COMMENT_NODE: u32 = 8;

    /// Returns `node.nodeType`.
    #[must_use]
    pub fn node_type(self) -> u32 {
        node_type(self)
    }

    /// Returns `node.nodeName`.
    #[must_use]
    pub fn node_name(self) -> String {
        node_name(self).to_string()
    }

    /// Returns `node.firstChild`, if any.
    #[must_use]
    pub fn first_child(self) -> Option<Self> {
        node_first_child(self)
    }

    /// Returns `node.lastChild`, if any.
    #[must_use]
    pub fn last_child(self) -> Option<Self> {
        node_last_child(self)
    }

    /// Returns `node.nextSibling`, if any.
    #[must_use]
    pub fn next_sibling(self) -> Option<Self> {
        node_next_sibling(self)
    }

    /// Returns `node.previousSibling`, if any.
    #[must_use]
    pub fn previous_sibling(self) -> Option<Self> {
        node_previous_sibling(self)
    }

    /// Returns `node.parentNode`, if any.
    #[must_use]
    pub fn parent_node(self) -> Option<Self> {
        node_parent_node(self)
    }

    /// Returns `node.parentElement`, if any.
    #[must_use]
    pub fn parent_element(self) -> Option<Element> {
        node_parent_element(self)
    }

    /// Reads `node.textContent`.
    #[must_use]
    pub fn text_content(self) -> String {
        node_get_text(self).unwrap_or_default().to_string()
    }

    /// Sets `node.textContent`.
    pub fn set_text_content(self, text: &str) {
        node_set_text(self, text);
    }

    /// Reads `node.data` (for `Text` and `Comment` nodes).
    #[must_use]
    pub fn data(self) -> String {
        node_get_data(self).unwrap_or_default().to_string()
    }

    /// Sets `node.data` (for `Text` and `Comment` nodes).
    pub fn set_data(self, data: &str) {
        node_set_data(self, data);
    }

    /// Appends `child` as the last child (`node.appendChild(child)`).
    pub fn append_child(self, child: Self) -> Self {
        node_append_child(self, child)
    }

    /// Inserts `new_node` before `reference` (`node.insertBefore(new_node, reference)`).
    pub fn insert_before(self, new_node: Self, reference: Option<Self>) -> Self {
        let ref_val = reference.map_or_else(JsValue::null, Node::as_value);
        node_insert_before(self, new_node, ref_val)
    }

    /// Removes `child` from this node (`node.removeChild(child)`).
    pub fn remove_child(self, child: Self) -> Self {
        node_remove_child(self, child)
    }

    /// Replaces `old_child` with `new_child` (`node.replaceChild(new_child, old_child)`).
    pub fn replace_child(self, new_child: Self, old_child: Self) -> Self {
        node_replace_child(self, new_child, old_child)
    }

    /// Clones this node (`node.cloneNode(deep)`).
    #[must_use]
    pub fn clone_node(self, deep: bool) -> Self {
        node_clone(self, deep)
    }

    /// Returns whether `other` is a descendant of `self` (`node.contains(other)`).
    #[must_use]
    pub fn contains(self, other: Self) -> bool {
        node_contains(self, other)
    }

    /// Reinterprets this node as an [`Element`] when `node_type() == ELEMENT_NODE`.
    #[must_use]
    pub fn as_element(self) -> Option<Element> {
        (self.node_type() == Self::ELEMENT_NODE).then_some(Element(self.0))
    }

    /// Reinterprets this node as a [`Text`] node when `node_type() == TEXT_NODE`.
    #[must_use]
    pub fn as_text(self) -> Option<Text> {
        (self.node_type() == Self::TEXT_NODE).then_some(Text(self.0))
    }

    /// Reinterprets this node as a [`Comment`] node when `node_type() == COMMENT_NODE`.
    #[must_use]
    pub fn as_comment(self) -> Option<Comment> {
        (self.node_type() == Self::COMMENT_NODE).then_some(Comment(self.0))
    }
}

impl Text {
    /// Views this text node as a generic DOM [`Node`].
    #[must_use]
    pub fn as_node(self) -> Node {
        Node(self.0)
    }

    /// Reads `textNode.data`.
    #[must_use]
    pub fn data(self) -> String {
        text_get_data(self).to_string()
    }

    /// Sets `textNode.data` from a Rust `&str`.
    pub fn set_data(self, data: &str) {
        text_set_data(self, data);
    }

    /// Sets `textNode.data` directly from a native [`JsString`] without UTF-8 re-encoding.
    pub fn set_js_data(self, data: JsString) {
        text_set_js_data(self, data);
    }
}

impl Comment {
    /// Views this comment node as a generic DOM [`Node`].
    #[must_use]
    pub fn as_node(self) -> Node {
        Node(self.0)
    }

    /// Reads `comment.data`.
    #[must_use]
    pub fn data(self) -> String {
        comment_get_data(self).to_string()
    }

    /// Sets `comment.data`.
    pub fn set_data(self, data: &str) {
        comment_set_data(self, data);
    }
}

impl Element {
    /// Views this element as a generic DOM [`Node`].
    #[must_use]
    pub fn as_node(self) -> Node {
        Node(self.0)
    }

    /// Views this element as an [`HtmlInputElement`].
    #[must_use]
    pub fn as_input(self) -> HtmlInputElement {
        HtmlInputElement(self.0)
    }

    /// Views this element as an [`HtmlTextAreaElement`].
    #[must_use]
    pub fn as_textarea(self) -> HtmlTextAreaElement {
        HtmlTextAreaElement(self.0)
    }

    /// Views this element as an [`HtmlSelectElement`].
    #[must_use]
    pub fn as_select(self) -> HtmlSelectElement {
        HtmlSelectElement(self.0)
    }

    /// Views this element as an [`HtmlFormElement`].
    #[must_use]
    pub fn as_form(self) -> HtmlFormElement {
        HtmlFormElement(self.0)
    }

    /// Views this element as an [`HtmlCanvasElement`].
    #[must_use]
    pub fn as_canvas(self) -> HtmlCanvasElement {
        HtmlCanvasElement(self.0)
    }

    /// Finds the first descendant matching a CSS selector (`element.querySelector`).
    #[must_use]
    pub fn query_selector(self, selector: &str) -> Option<Self> {
        el_query_selector(self, selector)
    }

    /// Finds all descendants matching a CSS selector (`element.querySelectorAll`).
    #[must_use]
    pub fn query_selector_all(self, selector: &str) -> NodeList {
        el_query_selector_all(self, selector)
    }

    /// Finds the nearest ancestor (including self) matching a CSS selector (`element.closest`).
    #[must_use]
    pub fn closest(self, selector: &str) -> Option<Self> {
        el_closest(self, selector)
    }

    /// Returns whether this element matches a CSS selector (`element.matches`).
    #[must_use]
    pub fn matches(self, selector: &str) -> bool {
        el_matches(self, selector)
    }

    /// Returns the live child elements (`element.children`).
    #[must_use]
    pub fn children(self) -> HtmlCollection {
        el_children(self)
    }

    /// Appends a child [`Node`] (`element.appendChild`).
    pub fn append_child(self, child: Node) -> Node {
        node_append_child(self.as_node(), child)
    }

    /// Appends a child [`Element`] (`element.appendChild`).
    pub fn append_element(self, child: Self) {
        let _ = el_append_child(self, child);
    }

    /// Inserts parsed HTML relative to this element (`"beforebegin"`, `"afterbegin"`,
    /// `"beforeend"`, `"afterend"`).
    pub fn insert_adjacent_html(self, position: &str, html: &str) {
        el_insert_adjacent_html(self, position, html);
    }

    /// Removes this element from its parent (`element.remove()`).
    pub fn remove(self) {
        el_remove(self);
    }

    /// Removes all children from this element (`element.replaceChildren()`).
    pub fn clear_children(self) {
        el_replace_children_empty(self);
    }

    /// Returns `element.tagName` (uppercase for HTML elements, e.g. `"DIV"`).
    #[must_use]
    pub fn tag_name(self) -> String {
        el_tag_name(self).to_string()
    }

    /// Reads `element.id`.
    #[must_use]
    pub fn id(self) -> String {
        el_get_id(self).to_string()
    }

    /// Sets `element.id`.
    pub fn set_id(self, id: &str) {
        el_set_id(self, id);
    }

    /// Reads `element.className`.
    #[must_use]
    pub fn class_name(self) -> String {
        el_get_class_name(self).to_string()
    }

    /// Sets `element.className`.
    pub fn set_class_name(self, class_name: &str) {
        el_set_class_name(self, class_name);
    }

    /// Reads `element.textContent`.
    #[must_use]
    pub fn text_content(self) -> String {
        el_get_text(self).unwrap_or_default().to_string()
    }

    /// Sets `element.textContent`.
    pub fn set_text_content(self, text: &str) {
        el_set_text(self, text);
    }

    /// Sets `element.textContent` from a native [`JsString`].
    pub fn set_js_text_content(self, text: JsString) {
        el_set_js_text(self, text);
    }

    /// Reads `element.innerHTML`.
    #[must_use]
    pub fn inner_html(self) -> String {
        el_get_inner_html(self).to_string()
    }

    /// Sets `element.innerHTML`.
    pub fn set_inner_html(self, html: &str) {
        el_set_inner_html(self, html);
    }

    /// Reads `element.outerHTML`.
    #[must_use]
    pub fn outer_html(self) -> String {
        el_get_outer_html(self).to_string()
    }

    /// Reads an HTML attribute (`element.getAttribute(name)`).
    #[must_use]
    pub fn get_attribute(self, name: &str) -> Option<String> {
        el_get_attr(self, name).map(str::to_string)
    }

    /// Sets an HTML attribute (`element.setAttribute(name, value)`).
    pub fn set_attribute(self, name: &str, value: &str) {
        el_set_attr(self, name, value);
    }

    /// Sets an HTML attribute from a native [`JsString`].
    pub fn set_js_attribute(self, name: &str, value: JsString) {
        el_set_js_attr(self, name, value);
    }

    /// Removes an HTML attribute (`element.removeAttribute(name)`).
    pub fn remove_attribute(self, name: &str) {
        el_remove_attr(self, name);
    }

    /// Returns whether an HTML attribute is present (`element.hasAttribute(name)`).
    #[must_use]
    pub fn has_attribute(self, name: &str) -> bool {
        el_has_attr(self, name)
    }

    /// Reads `element.hidden`.
    #[must_use]
    pub fn hidden(self) -> bool {
        el_get_hidden(self)
    }

    /// Sets `element.hidden`.
    pub fn set_hidden(self, hidden: bool) {
        el_set_hidden(self, hidden);
    }

    /// Sets `element.disabled` (buttons / form controls).
    pub fn set_disabled(self, disabled: bool) {
        el_set_disabled(self, disabled);
    }

    /// Sets `element.value` (form controls).
    pub fn set_value(self, value: &str) {
        el_set_value(self, value);
    }

    /// Sets `element.value` from a native [`JsString`].
    pub fn set_js_value(self, value: JsString) {
        el_set_js_value(self, value);
    }

    /// Focuses this element (`element.focus()`).
    pub fn focus(self) {
        el_focus(self);
    }

    /// Removes focus from this element (`element.blur()`).
    pub fn blur(self) {
        el_blur(self);
    }

    /// Programmatically clicks this element (`element.click()`).
    pub fn click(self) {
        el_click(self);
    }

    /// Scrolls this element into view (`element.scrollIntoView()`).
    pub fn scroll_into_view(self) {
        el_scroll_into_view(self);
    }

    /// Returns `element.clientWidth` in CSS pixels.
    #[must_use]
    pub fn client_width(self) -> f64 {
        el_client_width(self)
    }

    /// Returns `element.clientHeight` in CSS pixels.
    #[must_use]
    pub fn client_height(self) -> f64 {
        el_client_height(self)
    }

    /// Returns `element.scrollWidth`.
    #[must_use]
    pub fn scroll_width(self) -> f64 {
        el_scroll_width(self)
    }

    /// Returns `element.scrollHeight`.
    #[must_use]
    pub fn scroll_height(self) -> f64 {
        el_scroll_height(self)
    }

    /// Returns `element.scrollTop`.
    #[must_use]
    pub fn scroll_top(self) -> f64 {
        el_get_scroll_top(self)
    }

    /// Sets `element.scrollTop`.
    pub fn set_scroll_top(self, value: f64) {
        el_set_scroll_top(self, value);
    }

    /// Returns `element.scrollLeft`.
    #[must_use]
    pub fn scroll_left(self) -> f64 {
        el_get_scroll_left(self)
    }

    /// Sets `element.scrollLeft`.
    pub fn set_scroll_left(self, value: f64) {
        el_set_scroll_left(self, value);
    }

    /// Returns `element.getBoundingClientRect()`.
    #[must_use]
    pub fn bounding_client_rect(self) -> DomRect {
        el_bounding_rect(self)
    }

    /// Returns `element.classList`.
    #[must_use]
    pub fn class_list(self) -> DomTokenList {
        el_class_list(self)
    }

    /// Returns `element.style`.
    #[must_use]
    pub fn style(self) -> CssStyleDeclaration {
        el_style(self)
    }

    /// Attaches a DOM event listener (`element.addEventListener`) and returns a removable handle.
    pub fn on(self, event_type: &str, handler: impl FnMut(Event) + 'static) -> EventListener {
        self.on_fn(event_type, JsFn::new_mut(handler))
    }

    /// Attaches a typed [`JsFn`] DOM event listener and returns a removable handle.
    pub fn on_fn(self, event_type: &str, listener: JsFn<(Event,), ()>) -> EventListener {
        EventListener::attach(self.as_value(), event_type, listener)
    }
}

impl DomTokenList {
    /// Adds a CSS class token (`classList.add(token)`).
    pub fn add(self, token: &str) {
        class_list_add(self, token);
    }

    /// Removes a CSS class token (`classList.remove(token)`).
    pub fn remove(self, token: &str) {
        class_list_remove(self, token);
    }

    /// Returns whether `token` is present (`classList.contains(token)`).
    #[must_use]
    pub fn contains(self, token: &str) -> bool {
        class_list_contains(self, token)
    }

    /// Toggles `token` and returns whether it is now present (`classList.toggle(token)`).
    pub fn toggle(self, token: &str) -> bool {
        class_list_toggle(self, token)
    }

    /// Forces `token` on (`true`) or off (`false`) (`classList.toggle(token, force)`).
    pub fn toggle_force(self, token: &str, force: bool) -> bool {
        class_list_toggle_force(self, token, force)
    }

    /// Replaces `old_token` with `new_token` (`classList.replace`).
    pub fn replace(self, old_token: &str, new_token: &str) -> bool {
        class_list_replace(self, old_token, new_token)
    }

    /// Returns the number of tokens (`classList.length`).
    #[must_use]
    pub fn len(self) -> usize {
        class_list_len(self)
    }

    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }
}

impl CssStyleDeclaration {
    /// Reads an inline CSS property (`style.getPropertyValue(name)`).
    #[must_use]
    pub fn get_property(self, name: &str) -> String {
        style_get_property(self, name).to_string()
    }

    /// Sets an inline CSS property (`style.setProperty(name, value)`).
    pub fn set_property(self, name: &str, value: &str) {
        style_set_property(self, name, value);
    }

    /// Sets an inline CSS property from a native [`JsString`].
    pub fn set_js_property(self, name: &str, value: JsString) {
        style_set_js_property(self, name, value);
    }

    /// Removes an inline CSS property (`style.removeProperty(name)`).
    pub fn remove_property(self, name: &str) {
        let _ = style_remove_property(self, name);
    }

    /// Reads `style.cssText`.
    #[must_use]
    pub fn css_text(self) -> String {
        style_get_css_text(self).to_string()
    }

    /// Sets `style.cssText`.
    pub fn set_css_text(self, css: &str) {
        style_set_css_text(self, css);
    }
}

impl DomRect {
    #[must_use]
    pub fn x(self) -> f64 {
        rect_x(self)
    }
    #[must_use]
    pub fn y(self) -> f64 {
        rect_y(self)
    }
    #[must_use]
    pub fn width(self) -> f64 {
        rect_width(self)
    }
    #[must_use]
    pub fn height(self) -> f64 {
        rect_height(self)
    }
    #[must_use]
    pub fn top(self) -> f64 {
        rect_top(self)
    }
    #[must_use]
    pub fn right(self) -> f64 {
        rect_right(self)
    }
    #[must_use]
    pub fn bottom(self) -> f64 {
        rect_bottom(self)
    }
    #[must_use]
    pub fn left(self) -> f64 {
        rect_left(self)
    }
}

impl NodeList {
    /// Returns the number of matched nodes (`nodeList.length`).
    #[must_use]
    pub fn len(self) -> usize {
        nodelist_len(self)
    }

    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Returns the element at `index`, if in bounds (`nodeList.item(index)`).
    #[must_use]
    pub fn get(self, index: usize) -> Option<Element> {
        nodelist_item(self, index)
    }

    /// Invokes `f(index, element)` for every element in document order.
    pub fn for_each(self, mut f: impl FnMut(usize, Element)) {
        let len = self.len();
        for index in 0..len {
            if let Some(el) = self.get(index) {
                f(index, el);
            }
        }
    }
}

impl HtmlCollection {
    /// Returns the number of child elements (`collection.length`).
    #[must_use]
    pub fn len(self) -> usize {
        collection_len(self)
    }

    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Returns the element at `index`, if in bounds (`collection.item(index)`).
    #[must_use]
    pub fn get(self, index: usize) -> Option<Element> {
        collection_item(self, index)
    }

    /// Invokes `f(index, element)` for every element in order.
    pub fn for_each(self, mut f: impl FnMut(usize, Element)) {
        let len = self.len();
        for index in 0..len {
            if let Some(el) = self.get(index) {
                f(index, el);
            }
        }
    }
}

impl HtmlInputElement {
    /// Views this input as a generic [`Element`].
    #[must_use]
    pub fn as_element(self) -> Element {
        Element(self.0)
    }

    /// Reads `input.value`.
    #[must_use]
    pub fn value(self) -> String {
        input_get_value(self).to_string()
    }

    /// Sets `input.value`.
    pub fn set_value(self, value: &str) {
        input_set_value(self, value);
    }

    /// Sets `input.value` from a native [`JsString`].
    pub fn set_js_value(self, value: JsString) {
        input_set_js_value(self, value);
    }

    /// Reads `input.valueAsNumber` (for numeric/range/date inputs).
    #[must_use]
    pub fn value_as_number(self) -> f64 {
        input_value_as_number(self)
    }

    /// Reads `input.checked`.
    #[must_use]
    pub fn checked(self) -> bool {
        input_get_checked(self)
    }

    /// Sets `input.checked`.
    pub fn set_checked(self, checked: bool) {
        input_set_checked(self, checked);
    }

    /// Reads `input.disabled`.
    #[must_use]
    pub fn disabled(self) -> bool {
        input_get_disabled(self)
    }

    /// Sets `input.disabled`.
    pub fn set_disabled(self, disabled: bool) {
        input_set_disabled(self, disabled);
    }

    /// Selects the text inside the input (`input.select()`).
    pub fn select(self) {
        input_select(self);
    }

    /// Attaches a DOM event listener on this input element.
    pub fn on(self, event_type: &str, handler: impl FnMut(Event) + 'static) -> EventListener {
        self.as_element().on(event_type, handler)
    }
}

impl HtmlTextAreaElement {
    /// Views this textarea as a generic [`Element`].
    #[must_use]
    pub fn as_element(self) -> Element {
        Element(self.0)
    }

    /// Reads `textarea.value`.
    #[must_use]
    pub fn value(self) -> String {
        textarea_get_value(self).to_string()
    }

    /// Sets `textarea.value`.
    pub fn set_value(self, value: &str) {
        textarea_set_value(self, value);
    }

    /// Attaches a DOM event listener on this textarea element.
    pub fn on(self, event_type: &str, handler: impl FnMut(Event) + 'static) -> EventListener {
        self.as_element().on(event_type, handler)
    }
}

impl HtmlSelectElement {
    /// Views this select element as a generic [`Element`].
    #[must_use]
    pub fn as_element(self) -> Element {
        Element(self.0)
    }

    /// Reads `select.value`.
    #[must_use]
    pub fn value(self) -> String {
        select_get_value(self).to_string()
    }

    /// Sets `select.value`.
    pub fn set_value(self, value: &str) {
        select_set_value(self, value);
    }

    /// Reads `select.selectedIndex`.
    #[must_use]
    pub fn selected_index(self) -> i32 {
        select_get_index(self)
    }

    /// Sets `select.selectedIndex`.
    pub fn set_selected_index(self, index: i32) {
        select_set_index(self, index);
    }

    /// Attaches a DOM event listener on this select element.
    pub fn on(self, event_type: &str, handler: impl FnMut(Event) + 'static) -> EventListener {
        self.as_element().on(event_type, handler)
    }
}

impl HtmlFormElement {
    /// Views this form as a generic [`Element`].
    #[must_use]
    pub fn as_element(self) -> Element {
        Element(self.0)
    }

    /// Resets all controls in this form (`form.reset()`).
    pub fn reset(self) {
        form_reset(self);
    }

    /// Submits this form (`form.submit()`).
    pub fn submit(self) {
        form_submit(self);
    }

    /// Checks constraint validity without showing UI (`form.checkValidity()`).
    #[must_use]
    pub fn check_validity(self) -> bool {
        form_check_validity(self)
    }

    /// Checks constraint validity and displays browser validation UI (`form.reportValidity()`).
    #[must_use]
    pub fn report_validity(self) -> bool {
        form_report_validity(self)
    }

    /// Attaches a DOM event listener on this form element.
    pub fn on(self, event_type: &str, handler: impl FnMut(Event) + 'static) -> EventListener {
        self.as_element().on(event_type, handler)
    }
}

js_bindings! {
    #[js(global, get = "document")]
    fn js_document() -> Document;

    #[js(get = "body", nullable)]
    fn doc_body(doc: Document) -> Option<Element>;

    #[js(get = "head", nullable)]
    fn doc_head(doc: Document) -> Option<Element>;

    #[js(get = "documentElement", nullable)]
    fn doc_element(doc: Document) -> Option<Element>;

    #[js(get = "activeElement", nullable)]
    fn doc_active_element(doc: Document) -> Option<Element>;

    #[js(get = "title")]
    fn doc_get_title(doc: Document) -> &'static str;

    #[js(set = "title")]
    fn doc_set_title(doc: Document, title: &str);

    #[js(method = "getElementById", nullable)]
    fn doc_get_element_by_id(doc: Document, id: &str) -> Option<Element>;

    #[js(method = "querySelector", nullable)]
    fn doc_query_selector(doc: Document, selector: &str) -> Option<Element>;

    #[js(method = "querySelectorAll")]
    fn doc_query_selector_all(doc: Document, selector: &str) -> NodeList;

    #[js(method = "createElement")]
    fn doc_create_element(doc: Document, tag: &str) -> Element;

    #[js(method = "createElementNS")]
    fn doc_create_element_ns(doc: Document, ns: &str, tag: &str) -> Element;

    #[js(method = "createTextNode")]
    fn doc_create_text_node(doc: Document, text: &str) -> Text;

    #[js(method = "createComment")]
    fn doc_create_comment(doc: Document, data: &str) -> Comment;

    #[js(method = "createDocumentFragment")]
    fn doc_create_fragment(doc: Document) -> Node;

    #[js(get = "nodeType")]
    fn node_type(node: Node) -> u32;

    #[js(get = "nodeName")]
    fn node_name(node: Node) -> &'static str;

    #[js(get = "firstChild", nullable)]
    fn node_first_child(node: Node) -> Option<Node>;

    #[js(get = "lastChild", nullable)]
    fn node_last_child(node: Node) -> Option<Node>;

    #[js(get = "nextSibling", nullable)]
    fn node_next_sibling(node: Node) -> Option<Node>;

    #[js(get = "previousSibling", nullable)]
    fn node_previous_sibling(node: Node) -> Option<Node>;

    #[js(get = "parentNode", nullable)]
    fn node_parent_node(node: Node) -> Option<Node>;

    #[js(get = "parentElement", nullable)]
    fn node_parent_element(node: Node) -> Option<Element>;

    #[js(get = "textContent", nullable)]
    fn node_get_text(node: Node) -> Option<&'static str>;

    #[js(set = "textContent")]
    fn node_set_text(node: Node, text: &str);

    #[js(get = "data", nullable)]
    fn node_get_data(node: Node) -> Option<&'static str>;

    #[js(set = "data")]
    fn node_set_data(node: Node, data: &str);

    #[js(method = "appendChild")]
    fn node_append_child(parent: Node, child: Node) -> Node;

    #[js(method = "insertBefore")]
    fn node_insert_before(parent: Node, new_node: Node, reference: JsValue) -> Node;

    #[js(method = "removeChild")]
    fn node_remove_child(parent: Node, child: Node) -> Node;

    #[js(method = "replaceChild")]
    fn node_replace_child(parent: Node, new_child: Node, old_child: Node) -> Node;

    #[js(method = "cloneNode")]
    fn node_clone(node: Node, deep: bool) -> Node;

    #[js(method = "contains")]
    fn node_contains(node: Node, other: Node) -> bool;

    #[js(get = "data")]
    fn text_get_data(node: Text) -> &'static str;

    #[js(set = "data")]
    fn text_set_data(node: Text, data: &str);

    #[js(set = "data")]
    fn text_set_js_data(node: Text, data: JsString);

    #[js(get = "data")]
    fn comment_get_data(node: Comment) -> &'static str;

    #[js(set = "data")]
    fn comment_set_data(node: Comment, data: &str);

    #[js(method = "querySelector", nullable)]
    fn el_query_selector(el: Element, selector: &str) -> Option<Element>;

    #[js(method = "querySelectorAll")]
    fn el_query_selector_all(el: Element, selector: &str) -> NodeList;

    #[js(method = "closest", nullable)]
    fn el_closest(el: Element, selector: &str) -> Option<Element>;

    #[js(method = "matches")]
    fn el_matches(el: Element, selector: &str) -> bool;

    #[js(get = "children")]
    fn el_children(el: Element) -> HtmlCollection;

    #[js(method = "appendChild")]
    fn el_append_child(parent: Element, child: Element) -> Element;

    #[js(method = "insertAdjacentHTML")]
    fn el_insert_adjacent_html(el: Element, position: &str, html: &str);

    #[js(method = "remove")]
    fn el_remove(el: Element);

    #[js(method = "replaceChildren")]
    fn el_replace_children_empty(el: Element);

    #[js(get = "tagName")]
    fn el_tag_name(el: Element) -> &'static str;

    #[js(get = "id")]
    fn el_get_id(el: Element) -> &'static str;

    #[js(set = "id")]
    fn el_set_id(el: Element, id: &str);

    #[js(get = "className")]
    fn el_get_class_name(el: Element) -> &'static str;

    #[js(set = "className")]
    fn el_set_class_name(el: Element, class_name: &str);

    #[js(get = "textContent", nullable)]
    fn el_get_text(el: Element) -> Option<&'static str>;

    #[js(set = "textContent")]
    fn el_set_text(el: Element, text: &str);

    #[js(set = "textContent")]
    fn el_set_js_text(el: Element, text: JsString);

    #[js(get = "innerHTML")]
    fn el_get_inner_html(el: Element) -> &'static str;

    #[js(set = "innerHTML")]
    fn el_set_inner_html(el: Element, html: &str);

    #[js(get = "outerHTML")]
    fn el_get_outer_html(el: Element) -> &'static str;

    #[js(method = "getAttribute", nullable)]
    fn el_get_attr(el: Element, name: &str) -> Option<&'static str>;

    #[js(method = "setAttribute")]
    fn el_set_attr(el: Element, name: &str, value: &str);

    #[js(method = "setAttribute")]
    fn el_set_js_attr(el: Element, name: &str, value: JsString);

    #[js(method = "removeAttribute")]
    fn el_remove_attr(el: Element, name: &str);

    #[js(method = "hasAttribute")]
    fn el_has_attr(el: Element, name: &str) -> bool;

    #[js(get = "hidden")]
    fn el_get_hidden(el: Element) -> bool;

    #[js(set = "hidden")]
    fn el_set_hidden(el: Element, hidden: bool);

    #[js(set = "disabled")]
    fn el_set_disabled(el: Element, disabled: bool);

    #[js(set = "value")]
    fn el_set_value(el: Element, value: &str);

    #[js(set = "value")]
    fn el_set_js_value(el: Element, value: JsString);

    #[js(method = "focus")]
    fn el_focus(el: Element);

    #[js(method = "blur")]
    fn el_blur(el: Element);

    #[js(method = "click")]
    fn el_click(el: Element);

    #[js(method = "scrollIntoView")]
    fn el_scroll_into_view(el: Element);

    #[js(get = "clientWidth")]
    fn el_client_width(el: Element) -> f64;

    #[js(get = "clientHeight")]
    fn el_client_height(el: Element) -> f64;

    #[js(get = "scrollWidth")]
    fn el_scroll_width(el: Element) -> f64;

    #[js(get = "scrollHeight")]
    fn el_scroll_height(el: Element) -> f64;

    #[js(get = "scrollTop")]
    fn el_get_scroll_top(el: Element) -> f64;

    #[js(set = "scrollTop")]
    fn el_set_scroll_top(el: Element, value: f64);

    #[js(get = "scrollLeft")]
    fn el_get_scroll_left(el: Element) -> f64;

    #[js(set = "scrollLeft")]
    fn el_set_scroll_left(el: Element, value: f64);

    #[js(method = "getBoundingClientRect")]
    fn el_bounding_rect(el: Element) -> DomRect;

    #[js(get = "classList")]
    fn el_class_list(el: Element) -> DomTokenList;

    #[js(get = "style")]
    fn el_style(el: Element) -> CssStyleDeclaration;

    #[js(method = "add")]
    fn class_list_add(list: DomTokenList, token: &str);

    #[js(method = "remove")]
    fn class_list_remove(list: DomTokenList, token: &str);

    #[js(method = "contains")]
    fn class_list_contains(list: DomTokenList, token: &str) -> bool;

    #[js(method = "toggle")]
    fn class_list_toggle(list: DomTokenList, token: &str) -> bool;

    #[js(method = "toggle")]
    fn class_list_toggle_force(list: DomTokenList, token: &str, force: bool) -> bool;

    #[js(method = "replace")]
    fn class_list_replace(list: DomTokenList, old_token: &str, new_token: &str) -> bool;

    #[js(get = "length")]
    fn class_list_len(list: DomTokenList) -> usize;

    #[js(method = "getPropertyValue")]
    fn style_get_property(style: CssStyleDeclaration, name: &str) -> &'static str;

    #[js(method = "setProperty")]
    fn style_set_property(style: CssStyleDeclaration, name: &str, value: &str);

    #[js(method = "setProperty")]
    fn style_set_js_property(style: CssStyleDeclaration, name: &str, value: JsString);

    #[js(method = "removeProperty")]
    fn style_remove_property(style: CssStyleDeclaration, name: &str) -> &'static str;

    #[js(get = "cssText")]
    fn style_get_css_text(style: CssStyleDeclaration) -> &'static str;

    #[js(set = "cssText")]
    fn style_set_css_text(style: CssStyleDeclaration, css: &str);

    #[js(get = "x")]
    fn rect_x(rect: DomRect) -> f64;

    #[js(get = "y")]
    fn rect_y(rect: DomRect) -> f64;

    #[js(get = "width")]
    fn rect_width(rect: DomRect) -> f64;

    #[js(get = "height")]
    fn rect_height(rect: DomRect) -> f64;

    #[js(get = "top")]
    fn rect_top(rect: DomRect) -> f64;

    #[js(get = "right")]
    fn rect_right(rect: DomRect) -> f64;

    #[js(get = "bottom")]
    fn rect_bottom(rect: DomRect) -> f64;

    #[js(get = "left")]
    fn rect_left(rect: DomRect) -> f64;

    #[js(get = "length")]
    fn nodelist_len(list: NodeList) -> usize;

    #[js(method = "item", nullable)]
    fn nodelist_item(list: NodeList, index: usize) -> Option<Element>;

    #[js(get = "length")]
    fn collection_len(list: HtmlCollection) -> usize;

    #[js(method = "item", nullable)]
    fn collection_item(list: HtmlCollection, index: usize) -> Option<Element>;

    #[js(get = "value")]
    fn input_get_value(el: HtmlInputElement) -> &'static str;

    #[js(set = "value")]
    fn input_set_value(el: HtmlInputElement, value: &str);

    #[js(set = "value")]
    fn input_set_js_value(el: HtmlInputElement, value: JsString);

    #[js(get = "valueAsNumber")]
    fn input_value_as_number(el: HtmlInputElement) -> f64;

    #[js(get = "checked")]
    fn input_get_checked(el: HtmlInputElement) -> bool;

    #[js(set = "checked")]
    fn input_set_checked(el: HtmlInputElement, checked: bool);

    #[js(get = "disabled")]
    fn input_get_disabled(el: HtmlInputElement) -> bool;

    #[js(set = "disabled")]
    fn input_set_disabled(el: HtmlInputElement, disabled: bool);

    #[js(method = "select")]
    fn input_select(el: HtmlInputElement);

    #[js(get = "value")]
    fn textarea_get_value(el: HtmlTextAreaElement) -> &'static str;

    #[js(set = "value")]
    fn textarea_set_value(el: HtmlTextAreaElement, value: &str);

    #[js(get = "value")]
    fn select_get_value(el: HtmlSelectElement) -> &'static str;

    #[js(set = "value")]
    fn select_set_value(el: HtmlSelectElement, value: &str);

    #[js(get = "selectedIndex")]
    fn select_get_index(el: HtmlSelectElement) -> i32;

    #[js(set = "selectedIndex")]
    fn select_set_index(el: HtmlSelectElement, index: i32);

    #[js(method = "reset")]
    fn form_reset(el: HtmlFormElement);

    #[js(method = "submit")]
    fn form_submit(el: HtmlFormElement);

    #[js(method = "checkValidity")]
    fn form_check_validity(el: HtmlFormElement) -> bool;

    #[js(method = "reportValidity")]
    fn form_report_validity(el: HtmlFormElement) -> bool;
}
