//! Core DOM node, document, element, form control, classList, and style bindings.

use alloc::string::{String, ToString};
use mires::{js_bindings, JsFn, JsString, JsValue};

use crate::canvas::HtmlCanvasElement;
use crate::events::{Event, EventListener};

js_bindings! {
    /// An opaque browser `Document` handle.
    #[js(extends = Node)]
    pub type Document;

    /// An opaque browser DOM `Node` handle (element, text, comment, or fragment).
    pub type Node;

    /// An opaque browser DOM `Text` node handle.
    #[js(extends = Node)]
    pub type Text;

    /// An opaque browser DOM `Comment` node handle.
    #[js(extends = Node)]
    pub type Comment;

    /// An opaque browser `HTMLElement` handle.
    #[js(ts = "HTMLElement", extends = Node)]
    pub type Element;

    /// An opaque browser `HTMLInputElement` handle.
    #[js(ts = "HTMLInputElement", extends(Element, Node))]
    pub type HtmlInputElement;

    /// An opaque browser `HTMLTextAreaElement` handle.
    #[js(ts = "HTMLTextAreaElement", extends(Element, Node))]
    pub type HtmlTextAreaElement;

    /// An opaque browser `HTMLSelectElement` handle.
    #[js(ts = "HTMLSelectElement", extends(Element, Node))]
    pub type HtmlSelectElement;

    /// An opaque browser `HTMLFormElement` handle.
    #[js(ts = "HTMLFormElement", extends(Element, Node))]
    pub type HtmlFormElement;

    /// An opaque browser `DOMTokenList` (`element.classList`) handle.
    #[js(ts = "DOMTokenList")]
    pub type DomTokenList;

    /// An opaque browser `CSSStyleDeclaration` (`element.style`) handle.
    #[js(ts = "CSSStyleDeclaration")]
    pub type CssStyleDeclaration;

    /// An opaque browser `DOMRect` (`element.getBoundingClientRect()`) handle.
    #[js(ts = "DOMRect")]
    pub type DomRect;

    /// An opaque browser `NodeListOf<HTMLElement>` handle.
    #[js(ts = "NodeListOf<HTMLElement>")]
    pub type NodeList;

    /// An opaque browser `HTMLCollection` handle.
    #[js(ts = "HTMLCollection")]
    pub type HtmlCollection;

    /// Returns the browser `document` global object.
    #[must_use]
    #[js(global, get = "document")]
    pub fn document() -> Document;

    #[js(rename_all = "camelCase")]
    impl Document {
        /// Returns `document.body`, if present.
        #[must_use]
        #[js(getter, nullable)]
        pub fn body(self) -> Option<Element>;

        /// Returns `document.head`, if present.
        #[must_use]
        #[js(getter, nullable)]
        pub fn head(self) -> Option<Element>;

        /// Returns `document.documentElement` (`<html>`), if present.
        #[must_use]
        #[js(getter, nullable)]
        pub fn document_element(self) -> Option<Element>;

        /// Returns `document.activeElement`, if any.
        #[must_use]
        #[js(getter, nullable)]
        pub fn active_element(self) -> Option<Element>;

        #[js(getter = "title")]
        fn raw_title(self) -> &'static str;

        /// Sets `document.title`.
        #[js(setter)]
        pub fn set_title(self, title: &str);

        /// Looks up an element by ID (`document.getElementById(id)`).
        #[must_use]
        #[js(method, nullable)]
        pub fn get_element_by_id(self, id: &str) -> Option<Element>;

        /// Finds the first element matching a CSS selector (`document.querySelector(selector)`).
        #[must_use]
        #[js(method, nullable)]
        pub fn query_selector(self, selector: &str) -> Option<Element>;

        /// Finds all elements matching a CSS selector (`document.querySelectorAll(selector)`).
        #[must_use]
        pub fn query_selector_all(self, selector: &str) -> NodeList;

        /// Creates a new HTML element (`document.createElement(tag)`).
        #[must_use]
        pub fn create_element(self, tag: &str) -> Element;

        /// Creates a namespaced element (`document.createElementNS(namespace, tag)`), e.g. SVG.
        #[must_use]
        #[js(method = "createElementNS")]
        pub fn create_element_ns(self, namespace: &str, tag: &str) -> Element;

        /// Creates a new DOM `Text` node (`document.createTextNode(text)`).
        #[must_use]
        pub fn create_text_node(self, text: &str) -> Text;

        /// Creates a new DOM `Comment` node (`document.createComment(data)`).
        #[must_use]
        pub fn create_comment(self, data: &str) -> Comment;

        /// Creates a lightweight `DocumentFragment` (`document.createDocumentFragment()`).
        #[must_use]
        pub fn create_document_fragment(self) -> Node;
    }

    #[js(rename_all = "camelCase")]
    impl Node {
        /// Returns `node.nodeType`.
        #[must_use]
        #[js(getter)]
        pub fn node_type(self) -> u32;

        #[js(getter = "nodeName")]
        fn raw_node_name(self) -> &'static str;

        /// Returns `node.firstChild`, if any.
        #[must_use]
        #[js(getter, nullable)]
        pub fn first_child(self) -> Option<Self>;

        /// Returns `node.lastChild`, if any.
        #[must_use]
        #[js(getter, nullable)]
        pub fn last_child(self) -> Option<Self>;

        /// Returns `node.nextSibling`, if any.
        #[must_use]
        #[js(getter, nullable)]
        pub fn next_sibling(self) -> Option<Self>;

        /// Returns `node.previousSibling`, if any.
        #[must_use]
        #[js(getter, nullable)]
        pub fn previous_sibling(self) -> Option<Self>;

        /// Returns `node.parentNode`, if any.
        #[must_use]
        #[js(getter, nullable)]
        pub fn parent_node(self) -> Option<Self>;

        /// Returns `node.parentElement`, if any.
        #[must_use]
        #[js(getter, nullable)]
        pub fn parent_element(self) -> Option<Element>;

        #[js(getter = "textContent", nullable)]
        fn raw_text_content(self) -> Option<&'static str>;

        /// Sets `node.textContent`.
        #[js(setter)]
        pub fn set_text_content(self, text: &str);

        #[js(getter = "data", nullable)]
        fn raw_data(self) -> Option<&'static str>;

        /// Sets `node.data` (for `Text` and `Comment` nodes).
        #[js(setter)]
        pub fn set_data(self, data: &str);

        /// Appends `child` as the last child (`node.appendChild(child)`).
        pub fn append_child(self, child: Self) -> Self;

        #[js(method = "insertBefore")]
        fn raw_insert_before(self, new_node: Self, reference: JsValue) -> Self;

        /// Removes `child` from this node (`node.removeChild(child)`).
        pub fn remove_child(self, child: Self) -> Self;

        /// Replaces `old_child` with `new_child` (`node.replaceChild(new_child, old_child)`).
        pub fn replace_child(self, new_child: Self, old_child: Self) -> Self;

        /// Clones this node (`node.cloneNode(deep)`).
        #[must_use]
        pub fn clone_node(self, deep: bool) -> Self;

        /// Returns whether `other` is a descendant of `self` (`node.contains(other)`).
        #[must_use]
        pub fn contains(self, other: Self) -> bool;
    }

    impl Text {
        #[js(getter = "data")]
        fn raw_data(self) -> &'static str;

        /// Sets `textNode.data` directly from a native [`JsString`] without UTF-8 re-encoding.
        #[js(setter = "data")]
        pub fn set_js_data(self, data: JsString);
    }

    impl Comment {
        #[js(getter = "data")]
        fn raw_data(self) -> &'static str;
    }

    #[js(rename_all = "camelCase")]
    impl Element {
        /// Finds the first descendant matching a CSS selector (`element.querySelector`).
        #[must_use]
        #[js(method, nullable)]
        pub fn query_selector(self, selector: &str) -> Option<Self>;

        /// Finds all descendants matching a CSS selector (`element.querySelectorAll`).
        #[must_use]
        pub fn query_selector_all(self, selector: &str) -> NodeList;

        /// Finds the nearest ancestor (including self) matching a CSS selector (`element.closest`).
        #[must_use]
        #[js(method, nullable)]
        pub fn closest(self, selector: &str) -> Option<Self>;

        /// Returns whether this element matches a CSS selector (`element.matches`).
        #[must_use]
        pub fn matches(self, selector: &str) -> bool;

        /// Returns the live child elements (`element.children`).
        #[must_use]
        #[js(getter)]
        pub fn children(self) -> HtmlCollection;

        /// Appends a child [`Element`] (`element.appendChild`).
        #[js(method = "appendChild")]
        pub fn append_element(self, child: Self);

        #[js(method = "insertAdjacentHTML")]
        fn raw_insert_adjacent_html(self, position: &str, html: &str);

        /// Removes this element from its parent (`element.remove()`).
        pub fn remove(self);

        /// Removes all children from this element (`element.replaceChildren()`).
        #[js(method = "replaceChildren")]
        pub fn clear_children(self);

        #[js(getter = "tagName")]
        fn raw_tag_name(self) -> &'static str;

        #[js(getter = "id")]
        fn raw_id(self) -> &'static str;

        /// Sets `element.id`.
        #[js(setter)]
        pub fn set_id(self, id: &str);

        #[js(getter = "className")]
        fn raw_class_name(self) -> &'static str;

        /// Sets `element.className`.
        #[js(setter)]
        pub fn set_class_name(self, class_name: &str);

        /// Sets `element.textContent` from a native [`JsString`].
        #[js(setter = "textContent")]
        pub fn set_js_text_content(self, text: JsString);

        #[js(getter = "innerHTML")]
        fn raw_inner_html(self) -> &'static str;

        /// Sets `element.innerHTML`.
        #[js(setter = "innerHTML")]
        pub fn set_inner_html(self, html: &str);

        #[js(getter = "outerHTML")]
        fn raw_outer_html(self) -> &'static str;

        #[js(method = "getAttribute", nullable)]
        fn raw_get_attribute(self, name: &str) -> Option<&'static str>;

        /// Sets an HTML attribute (`element.setAttribute(name, value)`).
        pub fn set_attribute(self, name: &str, value: &str);

        /// Sets an HTML attribute from a native [`JsString`].
        #[js(method = "setAttribute")]
        pub fn set_js_attribute(self, name: &str, value: JsString);

        /// Removes an HTML attribute (`element.removeAttribute(name)`).
        pub fn remove_attribute(self, name: &str);

        /// Returns whether an HTML attribute is present (`element.hasAttribute(name)`).
        #[must_use]
        pub fn has_attribute(self, name: &str) -> bool;

        /// Reads `element.hidden`.
        #[must_use]
        #[js(getter)]
        pub fn hidden(self) -> bool;

        /// Sets `element.hidden`.
        #[js(setter)]
        pub fn set_hidden(self, hidden: bool);

        /// Sets `element.disabled` (buttons / form controls).
        #[js(setter)]
        pub fn set_disabled(self, disabled: bool);

        #[js(getter = "value")]
        fn raw_value(self) -> &'static str;

        /// Sets `element.value` (form controls).
        #[js(setter)]
        pub fn set_value(self, value: &str);

        /// Sets `element.value` from a native [`JsString`].
        #[js(setter = "value")]
        pub fn set_js_value(self, value: JsString);

        /// Focuses this element (`element.focus()`).
        pub fn focus(self);

        /// Removes focus from this element (`element.blur()`).
        pub fn blur(self);

        /// Programmatically clicks this element (`element.click()`).
        pub fn click(self);

        /// Scrolls this element into view (`element.scrollIntoView()`).
        pub fn scroll_into_view(self);

        /// Returns `element.clientWidth` in CSS pixels.
        #[must_use]
        #[js(getter)]
        pub fn client_width(self) -> f64;

        /// Returns `element.clientHeight` in CSS pixels.
        #[must_use]
        #[js(getter)]
        pub fn client_height(self) -> f64;

        /// Returns `element.scrollWidth`.
        #[must_use]
        #[js(getter)]
        pub fn scroll_width(self) -> f64;

        /// Returns `element.scrollHeight`.
        #[must_use]
        #[js(getter)]
        pub fn scroll_height(self) -> f64;

        /// Returns `element.scrollTop`.
        #[must_use]
        #[js(getter)]
        pub fn scroll_top(self) -> f64;

        /// Sets `element.scrollTop`.
        #[js(setter)]
        pub fn set_scroll_top(self, value: f64);

        /// Returns `element.scrollLeft`.
        #[must_use]
        #[js(getter)]
        pub fn scroll_left(self) -> f64;

        /// Sets `element.scrollLeft`.
        #[js(setter)]
        pub fn set_scroll_left(self, value: f64);

        /// Returns `element.getBoundingClientRect()`.
        #[must_use]
        #[js(method = "getBoundingClientRect")]
        pub fn bounding_client_rect(self) -> DomRect;

        /// Returns `element.classList`.
        #[must_use]
        #[js(getter)]
        pub fn class_list(self) -> DomTokenList;

        /// Returns `element.style`.
        #[must_use]
        #[js(getter)]
        pub fn style(self) -> CssStyleDeclaration;
    }

    impl DomTokenList {
        /// Adds a CSS class token (`classList.add(token)`).
        pub fn add(self, token: &str);

        /// Removes a CSS class token (`classList.remove(token)`).
        pub fn remove(self, token: &str);

        /// Returns whether `token` is present (`classList.contains(token)`).
        #[must_use]
        pub fn contains(self, token: &str) -> bool;

        /// Toggles `token` and returns whether it is now present (`classList.toggle(token)`).
        pub fn toggle(self, token: &str) -> bool;

        /// Forces `token` on (`true`) or off (`false`) (`classList.toggle(token, force)`).
        #[js(method = "toggle")]
        pub fn toggle_force(self, token: &str, force: bool) -> bool;

        /// Replaces `old_token` with `new_token` (`classList.replace`).
        pub fn replace(self, old_token: &str, new_token: &str) -> bool;

        /// Returns the number of tokens (`classList.length`).
        #[must_use]
        #[js(getter = "length")]
        pub fn len(self) -> usize;
    }

    #[js(rename_all = "camelCase")]
    impl CssStyleDeclaration {
        #[js(method = "getPropertyValue")]
        fn raw_get_property(self, name: &str) -> &'static str;

        /// Sets an inline CSS property (`style.setProperty(name, value)`).
        pub fn set_property(self, name: &str, value: &str);

        /// Sets an inline CSS property from a native [`JsString`].
        #[js(method = "setProperty")]
        pub fn set_js_property(self, name: &str, value: JsString);

        /// Removes an inline CSS property (`style.removeProperty(name)`).
        pub fn remove_property(self, name: &str);

        #[js(getter = "cssText")]
        fn raw_css_text(self) -> &'static str;

        /// Sets `style.cssText`.
        #[js(setter)]
        pub fn set_css_text(self, css: &str);
    }

    impl DomRect {
        #[must_use]
        #[js(getter)]
        pub fn x(self) -> f64;
        #[must_use]
        #[js(getter)]
        pub fn y(self) -> f64;
        #[must_use]
        #[js(getter)]
        pub fn width(self) -> f64;
        #[must_use]
        #[js(getter)]
        pub fn height(self) -> f64;
        #[must_use]
        #[js(getter)]
        pub fn top(self) -> f64;
        #[must_use]
        #[js(getter)]
        pub fn right(self) -> f64;
        #[must_use]
        #[js(getter)]
        pub fn bottom(self) -> f64;
        #[must_use]
        #[js(getter)]
        pub fn left(self) -> f64;
    }

    impl NodeList {
        /// Returns the number of matched nodes (`nodeList.length`).
        #[must_use]
        #[js(getter = "length")]
        pub fn len(self) -> usize;

        /// Returns the element at `index`, if in bounds (`nodeList.item(index)`).
        #[must_use]
        #[js(method = "item", nullable)]
        pub fn get(self, index: usize) -> Option<Element>;
    }

    impl HtmlCollection {
        /// Returns the number of child elements (`collection.length`).
        #[must_use]
        #[js(getter = "length")]
        pub fn len(self) -> usize;

        /// Returns the element at `index`, if in bounds (`collection.item(index)`).
        #[must_use]
        #[js(method = "item", nullable)]
        pub fn get(self, index: usize) -> Option<Element>;
    }

    #[js(rename_all = "camelCase")]
    impl HtmlInputElement {
        /// Reads `input.valueAsNumber` (for numeric/range/date inputs).
        #[must_use]
        #[js(getter)]
        pub fn value_as_number(self) -> f64;

        /// Reads `input.checked`.
        #[must_use]
        #[js(getter)]
        pub fn checked(self) -> bool;

        /// Sets `input.checked`.
        #[js(setter)]
        pub fn set_checked(self, checked: bool);

        /// Reads `input.disabled`.
        #[must_use]
        #[js(getter)]
        pub fn disabled(self) -> bool;

        /// Selects the text inside the input (`input.select()`).
        pub fn select(self);
    }

    #[js(rename_all = "camelCase")]
    impl HtmlSelectElement {
        /// Reads `select.selectedIndex`.
        #[must_use]
        #[js(getter)]
        pub fn selected_index(self) -> i32;

        /// Sets `select.selectedIndex`.
        #[js(setter)]
        pub fn set_selected_index(self, index: i32);
    }

    #[js(rename_all = "camelCase")]
    impl HtmlFormElement {
        /// Resets all controls in this form (`form.reset()`).
        pub fn reset(self);

        /// Submits this form (`form.submit()`).
        pub fn submit(self);

        /// Checks constraint validity without showing UI (`form.checkValidity()`).
        #[must_use]
        pub fn check_validity(self) -> bool;

        /// Checks constraint validity and displays browser validation UI (`form.reportValidity()`).
        #[must_use]
        pub fn report_validity(self) -> bool;
    }
}

/// Position argument for [`Element::insert_adjacent_html`] (`element.insertAdjacentHTML`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InsertPosition {
    /// Before the element itself (`"beforebegin"`).
    BeforeBegin,
    /// Just inside the element, before its first child (`"afterbegin"`).
    AfterBegin,
    /// Just inside the element, after its last child (`"beforeend"`).
    BeforeEnd,
    /// After the element itself (`"afterend"`).
    AfterEnd,
}

impl InsertPosition {
    /// Returns the standard DOM `insertAdjacentHTML` position string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BeforeBegin => "beforebegin",
            Self::AfterBegin => "afterbegin",
            Self::BeforeEnd => "beforeend",
            Self::AfterEnd => "afterend",
        }
    }
}

/// Typed classification of a DOM [`Node::node_type`] (`node.nodeType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeKind {
    /// `Node.ELEMENT_NODE` (`1`).
    Element,
    /// `Node.TEXT_NODE` (`3`).
    Text,
    /// `Node.CDATA_SECTION_NODE` (`4`).
    CdataSection,
    /// `Node.PROCESSING_INSTRUCTION_NODE` (`7`).
    ProcessingInstruction,
    /// `Node.COMMENT_NODE` (`8`).
    Comment,
    /// `Node.DOCUMENT_NODE` (`9`).
    Document,
    /// `Node.DOCUMENT_TYPE_NODE` (`10`).
    DocumentType,
    /// `Node.DOCUMENT_FRAGMENT_NODE` (`11`).
    DocumentFragment,
    /// Any other or legacy numeric `nodeType` code.
    Other(u32),
}

impl NodeKind {
    /// Converts a raw DOM `node.nodeType` integer into a typed [`NodeKind`].
    #[must_use]
    pub const fn from_node_type(node_type: u32) -> Self {
        match node_type {
            1 => Self::Element,
            3 => Self::Text,
            4 => Self::CdataSection,
            7 => Self::ProcessingInstruction,
            8 => Self::Comment,
            9 => Self::Document,
            10 => Self::DocumentType,
            11 => Self::DocumentFragment,
            other => Self::Other(other),
        }
    }

    /// Returns the numeric DOM `nodeType` code.
    #[must_use]
    pub const fn as_node_type(self) -> u32 {
        match self {
            Self::Element => 1,
            Self::Text => 3,
            Self::CdataSection => 4,
            Self::ProcessingInstruction => 7,
            Self::Comment => 8,
            Self::Document => 9,
            Self::DocumentType => 10,
            Self::DocumentFragment => 11,
            Self::Other(code) => code,
        }
    }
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
        self.into()
    }

    /// Reads `document.title`.
    #[must_use]
    pub fn title(self) -> String {
        self.raw_title().to_string()
    }

    /// Attaches a disposable event listener on `document` that removes itself and frees its
    /// Rust closure captures when [`EventListener::remove`] is called or the handle is dropped.
    pub fn on(self, event_type: &str, handler: impl FnMut(Event) + 'static) -> EventListener {
        EventListener::attach_disposable(self, event_type, handler)
    }

    /// Attaches a typed [`JsFn`] event listener on `document`.
    pub fn on_fn(self, event_type: &str, listener: JsFn<(Event,), ()>) -> EventListener {
        EventListener::attach(self, event_type, listener)
    }
}

impl Node {
    /// `Node.ELEMENT_NODE` constant (`1`).
    pub const ELEMENT_NODE: u32 = NodeKind::Element.as_node_type();
    /// `Node.TEXT_NODE` constant (`3`).
    pub const TEXT_NODE: u32 = NodeKind::Text.as_node_type();
    /// `Node.COMMENT_NODE` constant (`8`).
    pub const COMMENT_NODE: u32 = NodeKind::Comment.as_node_type();

    /// Returns the typed [`NodeKind`] classification of `node.nodeType`.
    #[must_use]
    pub fn kind(self) -> NodeKind {
        NodeKind::from_node_type(self.node_type())
    }

    /// Returns `node.nodeName`.
    #[must_use]
    pub fn node_name(self) -> String {
        self.raw_node_name().to_string()
    }

    /// Reads `node.textContent`.
    #[must_use]
    pub fn text_content(self) -> String {
        self.raw_text_content().unwrap_or_default().to_string()
    }

    /// Reads `node.data` (for `Text` and `Comment` nodes).
    #[must_use]
    pub fn data(self) -> String {
        self.raw_data().unwrap_or_default().to_string()
    }

    /// Inserts `new_node` before `reference` (`node.insertBefore(new_node, reference)`).
    pub fn insert_before(self, new_node: Self, reference: Option<Self>) -> Self {
        let ref_val = reference.map_or_else(JsValue::null, Node::as_value);
        self.raw_insert_before(new_node, ref_val)
    }

    /// Reinterprets this node as an [`Element`] when [`kind`](Self::kind) is [`NodeKind::Element`].
    #[must_use]
    pub fn as_element(self) -> Option<Element> {
        (self.kind() == NodeKind::Element).then(|| Element::from_value_unchecked(self.as_value()))
    }

    /// Reinterprets this node as a [`Text`] node when [`kind`](Self::kind) is [`NodeKind::Text`].
    #[must_use]
    pub fn as_text(self) -> Option<Text> {
        (self.kind() == NodeKind::Text).then(|| Text::from_value_unchecked(self.as_value()))
    }

    /// Reinterprets this node as a [`Comment`] node when [`kind`](Self::kind) is
    /// [`NodeKind::Comment`].
    #[must_use]
    pub fn as_comment(self) -> Option<Comment> {
        (self.kind() == NodeKind::Comment).then(|| Comment::from_value_unchecked(self.as_value()))
    }
}

impl Text {
    /// Views this text node as a generic DOM [`Node`].
    #[must_use]
    pub fn as_node(self) -> Node {
        self.into()
    }

    /// Reads `textNode.data`.
    #[must_use]
    pub fn data(self) -> String {
        self.raw_data().to_string()
    }

    /// Sets `textNode.data` from a Rust `&str`.
    pub fn set_data(self, data: &str) {
        self.as_node().set_data(data);
    }
}

impl Comment {
    /// Views this comment node as a generic DOM [`Node`].
    #[must_use]
    pub fn as_node(self) -> Node {
        self.into()
    }

    /// Reads `comment.data`.
    #[must_use]
    pub fn data(self) -> String {
        self.raw_data().to_string()
    }

    /// Sets `comment.data`.
    pub fn set_data(self, data: &str) {
        self.as_node().set_data(data);
    }
}

macro_rules! impl_element_downcasts {
    ($(($as_fn:ident, $try_fn:ident, $target:ident, $tag:literal)),* $(,)?) => {
        impl Element {
            $(
                #[doc = concat!(
                    "Views this element as an [`", stringify!($target), "`] without checking `tagName`.\n\n",
                    "Prefer [`", stringify!($try_fn), "`](Self::", stringify!($try_fn),
                    ") when the element's tag is not statically known."
                )]
                #[must_use]
                pub fn $as_fn(self) -> $target {
                    $target::from_value_unchecked(self.as_value())
                }

                #[doc = concat!(
                    "Downcasts this element to an [`", stringify!($target),
                    "`] when `tagName` is `\"", $tag, "\"`."
                )]
                #[must_use]
                pub fn $try_fn(self) -> Option<$target> {
                    self.raw_tag_name()
                        .eq_ignore_ascii_case($tag)
                        .then(|| $target::from_value_unchecked(self.as_value()))
                }
            )*
        }
    };
}

impl_element_downcasts!(
    (as_input, try_as_input, HtmlInputElement, "INPUT"),
    (
        as_textarea,
        try_as_textarea,
        HtmlTextAreaElement,
        "TEXTAREA"
    ),
    (as_select, try_as_select, HtmlSelectElement, "SELECT"),
    (as_form, try_as_form, HtmlFormElement, "FORM"),
    (as_canvas, try_as_canvas, HtmlCanvasElement, "CANVAS"),
);

impl Element {
    /// Views this element as a generic DOM [`Node`].
    #[must_use]
    pub fn as_node(self) -> Node {
        self.into()
    }

    /// Appends a child [`Node`] (`element.appendChild`).
    pub fn append_child(self, child: Node) -> Node {
        self.as_node().append_child(child)
    }

    /// Returns `element.tagName` (uppercase for HTML elements, e.g. `"DIV"`).
    #[must_use]
    pub fn tag_name(self) -> String {
        self.raw_tag_name().to_string()
    }

    /// Reads `element.id`.
    #[must_use]
    pub fn id(self) -> String {
        self.raw_id().to_string()
    }

    /// Reads `element.className`.
    #[must_use]
    pub fn class_name(self) -> String {
        self.raw_class_name().to_string()
    }

    /// Reads `element.textContent`.
    #[must_use]
    pub fn text_content(self) -> String {
        self.as_node().text_content()
    }

    /// Sets `element.textContent`.
    pub fn set_text_content(self, text: &str) {
        self.as_node().set_text_content(text);
    }

    /// Reads `element.innerHTML`.
    #[must_use]
    pub fn inner_html(self) -> String {
        self.raw_inner_html().to_string()
    }

    /// Reads `element.outerHTML`.
    #[must_use]
    pub fn outer_html(self) -> String {
        self.raw_outer_html().to_string()
    }

    /// Reads an HTML attribute (`element.getAttribute(name)`).
    #[must_use]
    pub fn get_attribute(self, name: &str) -> Option<String> {
        self.raw_get_attribute(name).map(str::to_string)
    }

    /// Inserts parsed HTML relative to this element (`element.insertAdjacentHTML`).
    pub fn insert_adjacent_html(self, position: InsertPosition, html: &str) {
        self.raw_insert_adjacent_html(position.as_str(), html);
    }

    /// Attaches a disposable DOM event listener (`element.addEventListener`) that removes itself
    /// and frees its Rust closure captures when [`EventListener::remove`] is called or the handle
    /// is dropped.
    pub fn on(self, event_type: &str, handler: impl FnMut(Event) + 'static) -> EventListener {
        EventListener::attach_disposable(self, event_type, handler)
    }

    /// Attaches a typed [`JsFn`] DOM event listener and returns a removable handle.
    pub fn on_fn(self, event_type: &str, listener: JsFn<(Event,), ()>) -> EventListener {
        EventListener::attach(self, event_type, listener)
    }
}

impl DomTokenList {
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
        self.raw_get_property(name).to_string()
    }

    /// Reads `style.cssText`.
    #[must_use]
    pub fn css_text(self) -> String {
        self.raw_css_text().to_string()
    }
}

macro_rules! impl_dom_collection {
    ($ty:ident, $order_doc:literal) => {
        impl $ty {
            /// Returns `true` when empty.
            #[must_use]
            pub fn is_empty(self) -> bool {
                self.len() == 0
            }

            #[doc = concat!("Invokes `f(index, element)` for every element in ", $order_doc, ".")]
            pub fn for_each(self, mut f: impl FnMut(usize, Element)) {
                for index in 0..self.len() {
                    if let Some(el) = self.get(index) {
                        f(index, el);
                    }
                }
            }
        }
    };
}

impl_dom_collection!(NodeList, "document order");
impl_dom_collection!(HtmlCollection, "order");

macro_rules! impl_html_element_common {
    ($($ty:ident),* $(,)?) => {
        $(
            impl $ty {
                /// Views this element as a generic [`Element`].
                #[must_use]
                pub fn as_element(self) -> Element {
                    self.into()
                }

                /// Attaches a DOM event listener on this element.
                pub fn on(
                    self,
                    event_type: &str,
                    handler: impl FnMut(Event) + 'static,
                ) -> EventListener {
                    self.as_element().on(event_type, handler)
                }
            }
        )*
    };
}

impl_html_element_common!(
    HtmlInputElement,
    HtmlTextAreaElement,
    HtmlSelectElement,
    HtmlFormElement,
);

macro_rules! impl_value_control {
    ($($ty:ident),* $(,)?) => {
        $(
            impl $ty {
                /// Reads `.value`.
                #[must_use]
                pub fn value(self) -> String {
                    self.as_element().raw_value().to_string()
                }

                /// Sets `.value`.
                pub fn set_value(self, value: &str) {
                    self.as_element().set_value(value);
                }
            }
        )*
    };
}

impl_value_control!(HtmlInputElement, HtmlTextAreaElement, HtmlSelectElement);

impl HtmlInputElement {
    /// Sets `input.value` from a native [`JsString`].
    pub fn set_js_value(self, value: JsString) {
        self.as_element().set_js_value(value);
    }

    /// Sets `input.disabled`.
    pub fn set_disabled(self, disabled: bool) {
        self.as_element().set_disabled(disabled);
    }
}
