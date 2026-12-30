//! The renderer's view of the DOM: `mires-web` handles, the calls it does not offer, and the state
//! Preact keeps on its elements.

use mires::{js_bindings, try_host, HostBox, JsFn, JsString, JsValue};
use mires_web::{document, CssStyleDeclaration, Document, Event, Node};

use crate::props::Listeners;
use crate::vnode::{Attachment, Value};

js_bindings! {
    #[js(get = "ownerDocument", nullable)]
    fn owner_document(node: Node) -> Option<Document>;

    #[js(method = "createElementNS")]
    fn create_element_in(document: Document, namespace: &str, tag: &str, options: Node) -> Node;

    #[js(get = "namespaceURI")]
    fn namespace_uri(node: Node) -> JsString;

    #[js(get = "data")]
    fn node_data(node: Node) -> JsString;

    #[js(method = "remove")]
    fn remove_node(node: Node);

    #[js(get = "moveBefore")]
    fn move_before_method(node: Node) -> JsValue;

    #[js(method = "moveBefore")]
    fn move_before(parent: Node, node: Node, before: JsValue);

    #[js(has)]
    fn has_property(node: Node, name: &str) -> bool;

    #[js(index_set)]
    fn assign_property(node: Node, name: &str, value: JsValue);

    #[js(index_set)]
    fn assign_style(style: CssStyleDeclaration, name: &str, value: &str);

    #[js(get = "style")]
    fn node_style(node: Node) -> CssStyleDeclaration;

    #[js(get = "value")]
    fn node_value(node: Node) -> JsString;

    #[js(get = "checked")]
    fn node_checked(node: Node) -> bool;

    #[js(method = "setAttribute")]
    fn set_attribute(node: Node, name: &str, value: JsValue);

    #[js(method = "removeAttribute")]
    fn remove_attribute(node: Node, name: &str);

    #[js(method = "addEventListener")]
    fn add_event_listener(node: Node, event: &str, listener: JsFn<(Event,), ()>, capture: bool);

    #[js(method = "removeEventListener")]
    fn remove_event_listener(node: Node, event: &str, listener: JsFn<(Event,), ()>, capture: bool);

    #[js(get = "_preact")]
    fn element_state(node: JsValue) -> JsValue;

    #[js(set = "_preact")]
    fn set_element_state(node: JsValue, state: JsValue);

    #[js(get = "_dispatched", nullable)]
    fn dispatched(event: Event) -> Option<u32>;

    #[js(set = "_dispatched")]
    fn set_dispatched(event: Event, time: u32);
}

/// What Preact stores in the `_listeners`, `_attached` and `_refCleanup` fields of an element.
#[derive(Default)]
pub struct ElementState {
    pub listeners: Listeners,
    pub attachment: Option<Attachment>,
}

/// A DOM node with the identity comparison that `mires_web::Node` lacks.
#[derive(Clone, Copy)]
pub struct Dom(pub Node);

impl PartialEq for Dom {
    fn eq(&self, other: &Self) -> bool {
        self.0.as_value().strictly_equals(other.0.as_value())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Namespace {
    Html,
    Svg,
}

impl Namespace {
    const fn uri(self) -> &'static str {
        match self {
            Self::Html => "http://www.w3.org/1999/xhtml",
            Self::Svg => "http://www.w3.org/2000/svg",
        }
    }
}

fn erase(node: Option<Dom>) -> JsValue {
    node.map_or_else(JsValue::null, |Dom(node)| node.as_value())
}

impl Dom {
    fn document(self) -> Document {
        owner_document(self.0).unwrap_or_else(document)
    }

    /// Creates a node for a child of `self`, which doubles as the creation options, as in Preact.
    pub fn create_element(self, namespace: Namespace, tag: &str) -> Self {
        Self(create_element_in(
            self.document(),
            namespace.uri(),
            tag,
            self.0,
        ))
    }

    pub fn create_text(self, text: &str) -> Self {
        Self(self.document().create_text_node(text).into())
    }

    pub fn namespace(self) -> Namespace {
        if namespace_uri(self.0).to_rust_string() == Namespace::Svg.uri() {
            Namespace::Svg
        } else {
            Namespace::Html
        }
    }

    pub fn parent(self) -> Option<Self> {
        self.0.parent_node().map(Self)
    }

    pub fn next_sibling(self) -> Option<Self> {
        self.0.next_sibling().map(Self)
    }

    pub fn first_child(self) -> Option<Self> {
        self.0.first_child().map(Self)
    }

    pub fn is_comment(self) -> bool {
        self.0.node_type() == 8
    }

    pub fn data(self) -> String {
        node_data(self.0).to_rust_string()
    }

    pub fn set_data(self, text: &str) {
        self.0.set_data(text);
    }

    pub fn remove(self) {
        remove_node(self.0);
    }

    pub fn can_move(self) -> bool {
        move_before_method(self.0).is_truthy()
    }

    pub fn move_before(self, node: Self, before: Option<Self>) {
        move_before(self.0, node.0, erase(before));
    }

    pub fn insert_before(self, node: Self, before: Option<Self>) {
        self.0.insert_before(node.0, before.map(|Self(node)| node));
    }

    pub fn has_property(self, name: &str) -> bool {
        has_property(self.0, name)
    }

    /// `dom[name] = value`; false when the setter threw.
    pub fn assign(self, name: &str, value: &Value) -> bool {
        let value = value.to_js();
        try_host(|| {
            assign_property(self.0, name, value);
            JsValue::undefined()
        })
        .is_ok()
    }

    pub fn has_value(self, value: &Value) -> bool {
        value.to_js().strictly_equals(node_value(self.0).as_value())
    }

    pub fn is_checked(self) -> bool {
        node_checked(self.0)
    }

    pub fn set_attribute(self, name: &str, value: &Value) {
        set_attribute(self.0, name, value.to_js());
    }

    pub fn remove_attribute(self, name: &str) {
        remove_attribute(self.0, name);
    }

    pub fn set_css_text(self, css: &str) {
        node_style(self.0).set_css_text(css);
    }

    pub fn set_style(self, name: &str, value: &str) {
        let style = node_style(self.0);
        if name.starts_with('-') {
            style.set_property(name, value);
        } else {
            assign_style(style, name, value);
        }
    }

    pub fn listen(self, event: &str, listener: JsFn<(Event,), ()>, capture: bool) {
        add_event_listener(self.0, event, listener, capture);
    }

    pub fn unlisten(self, event: &str, listener: JsFn<(Event,), ()>, capture: bool) {
        remove_event_listener(self.0, event, listener, capture);
    }

    pub fn state(self) -> Option<HostBox<ElementState>> {
        state_of(self.0.as_value())
    }

    /// The element's state, created by the first listener or callback ref.
    pub fn state_or_default(self) -> HostBox<ElementState> {
        self.state().unwrap_or_else(|| {
            let state = HostBox::new(ElementState::default());
            set_element_state(self.0.as_value(), state.as_value());
            state
        })
    }
}

pub fn state_of(target: JsValue) -> Option<HostBox<ElementState>> {
    let state = element_state(target);
    state
        .is_truthy()
        .then(|| HostBox::from_value_unchecked(state))
}

/// The logical time at which an event was first seen by any listener.
pub fn event_time(event: Event) -> Option<u32> {
    dispatched(event)
}

pub fn set_event_time(event: Event, time: u32) {
    set_dispatched(event, time);
}
