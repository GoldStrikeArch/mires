//! Core React 19 element, node, component, prop, key, and `react/jsx-runtime` bindings.

use alloc::string::String;
use alloc::vec::Vec;
use core::marker::PhantomData;

use mires::{js_bindings, js_opaque, HostHandle, JsArray, JsFn, JsObject, JsString, JsValue};

/// An opaque React 19 element handle (`React.ReactElement`).
#[js_opaque(ts = "React.ReactElement", ts_import = "* as React from \"react\"")]
#[derive(Clone, Copy)]
pub struct Element(HostHandle);

impl Element {
    /// Views this element as a [`ReactNode`].
    #[must_use]
    pub fn as_node(self) -> ReactNode {
        ReactNode(self.0)
    }

    /// Consumes this element handle and returns it as an opaque [`JsValue`].
    #[must_use]
    pub fn into_value(self) -> JsValue {
        self.as_value()
    }
}

impl From<Element> for ReactNode {
    fn from(element: Element) -> Self {
        element.as_node()
    }
}

/// An opaque React 19 renderable child value (`React.ReactNode`).
///
/// Represents any value React can render: an [`Element`], text, numbers, booleans, `null`, or a
/// JS array of nodes.
#[js_opaque(ts = "React.ReactNode", ts_import = "* as React from \"react\"")]
#[derive(Clone, Copy)]
pub struct ReactNode(HostHandle);

impl ReactNode {
    /// Returns an empty React node (`null`), which renders nothing.
    #[must_use]
    pub fn empty() -> Self {
        Self::from_value(JsValue::null())
    }

    /// Wraps a Rust string slice as a React text node.
    #[must_use]
    pub fn text(text: &str) -> Self {
        if crate::ssr::is_ssr_active() {
            return Self::from_value(crate::ssr::escape_html_str(text));
        }
        Self::from_value(JsValue::erase(text))
    }

    /// Wraps an arbitrary [`JsValue`] as a [`ReactNode`].
    #[must_use]
    pub fn from_value(value: JsValue) -> Self {
        Self::from_value_unchecked(value)
    }

    /// Collects an iterator of [`IntoReactNode`] items into a JavaScript array node.
    #[must_use]
    #[expect(
        clippy::should_implement_trait,
        reason = "inherent convenience constructor mirroring ReactNode::from_iter alongside FromIterator"
    )]
    pub fn from_iter<I, T>(iter: I) -> Self
    where
        I: IntoIterator<Item = T>,
        T: IntoReactNode,
    {
        let mut arr = JsArray::<JsValue>::new();
        for item in iter {
            arr.push(item.into_react_node().as_value());
        }
        Self::from_value(arr.as_value())
    }
}

impl<T: IntoReactNode> core::iter::FromIterator<T> for ReactNode {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Self::from_iter(iter)
    }
}

/// A typed handle to a React function component accepting props `P` (`React.ComponentType<any>`).
///
/// Copying a `Component<P>` copies the underlying JS function reference regardless of whether `P`
/// implements `Copy`.
#[js_opaque(
    ts = "React.ComponentType<any>",
    ts_import = "* as React from \"react\""
)]
pub struct Component<P = ()>(HostHandle, PhantomData<fn(P) -> Element>);

impl<P> Clone for Component<P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P> Copy for Component<P> {}

impl<P> Component<P> {
    /// Wraps a JavaScript component value as a typed [`Component<P>`].
    #[must_use]
    pub fn from_value(value: JsValue) -> Self {
        Self::from_value_unchecked(value)
    }

    /// Renders this component with an explicit JavaScript props object (`jsx(comp, props)`).
    #[inline(always)]
    #[must_use]
    pub fn render(self, props: JsObject) -> Element {
        create_element(self, props)
    }

    /// Renders this component with an explicit JavaScript props object and React reconciliation
    /// `key`.
    #[inline(always)]
    #[must_use]
    pub fn render_keyed(self, props: JsObject, key: impl IntoKey) -> Element {
        create_element_keyed(self, props, key)
    }

    /// Renders this component with `props` and `children` attached (`props.children = children`).
    #[inline(always)]
    #[must_use]
    pub fn render_with_children(self, props: JsObject, children: impl IntoReactNode) -> Element {
        mires::js_prop_set(
            props.as_value(),
            "children",
            children.into_react_node().as_value(),
        );
        create_element(self, props)
    }

    /// Renders this component with an empty props object (`{}`).
    #[inline(always)]
    #[must_use]
    pub fn render_empty(self) -> Element {
        create_element(self, mires::js_obj0())
    }
}

/// Creates a React [`Element`] for a typed [`Component`] with raw JavaScript `props`.
///
/// Escape hatch for rendering external npm React components dynamically without declaring an
/// `extern_components!` wrapper.
#[inline(always)]
#[must_use]
pub fn create_element<P>(component: Component<P>, props: JsObject) -> Element {
    crate::__private::jsx_component_unkeyed(component, props)
}

/// Creates a keyed React [`Element`] for a typed [`Component`] with raw JavaScript `props`.
#[inline(always)]
#[must_use]
pub fn create_element_keyed<P>(
    component: Component<P>,
    props: JsObject,
    key: impl IntoKey,
) -> Element {
    crate::__private::jsx_component_keyed(component, props, key.into_key())
}

/// Creates a React [`Element`] from an arbitrary dynamic element type (`string` tag, JS function
/// component, class component, `Symbol`, or exotic React component) and raw `props`.
#[inline(always)]
#[must_use]
pub fn create_element_raw(element_type: impl Into<JsValue>, props: JsObject) -> Element {
    crate::__private::jsx_type_unkeyed(element_type.into(), props)
}

/// Creates a keyed React [`Element`] from an arbitrary dynamic element type and raw `props`.
#[inline(always)]
#[must_use]
pub fn create_element_raw_keyed(
    element_type: impl Into<JsValue>,
    props: JsObject,
    key: impl IntoKey,
) -> Element {
    crate::__private::jsx_type_keyed(element_type.into(), props, key.into_key())
}

/// Converts a Rust value into a renderable [`ReactNode`].
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be rendered as a React child (`IntoReactNode`)",
    label = "`{Self}` does not implement `IntoReactNode`",
    note = "renderable React children include `Element`, `ReactNode`, strings (`&str`/`String`), numbers, `Option<T>`, `Vec<T>`, or `.to_string()`"
)]
pub trait IntoReactNode: Sized {
    /// Converts `self` into a [`ReactNode`].
    fn into_react_node(self) -> ReactNode;

    /// Converts an owned `Vec<Self>` into a [`ReactNode`] JS array.
    #[doc(hidden)]
    #[inline]
    fn __mires_vec_into_react_node(vec: Vec<Self>) -> ReactNode {
        ReactNode::from_iter(vec)
    }
}

impl IntoReactNode for ReactNode {
    fn into_react_node(self) -> ReactNode {
        self
    }

    #[inline(always)]
    fn __mires_vec_into_react_node(vec: Vec<Self>) -> ReactNode {
        ReactNode::from_value(mires::vec_into_js_array(vec))
    }
}

impl IntoReactNode for Element {
    fn into_react_node(self) -> ReactNode {
        self.as_node()
    }

    #[inline(always)]
    fn __mires_vec_into_react_node(vec: Vec<Self>) -> ReactNode {
        ReactNode::from_value(mires::vec_into_js_array(vec))
    }
}

impl IntoReactNode for () {
    fn into_react_node(self) -> ReactNode {
        ReactNode::empty()
    }
}

impl IntoReactNode for bool {
    fn into_react_node(self) -> ReactNode {
        ReactNode::from_value(JsValue::erase(self))
    }
}

impl IntoReactNode for &str {
    fn into_react_node(self) -> ReactNode {
        ReactNode::text(self)
    }
}

impl IntoReactNode for String {
    fn into_react_node(self) -> ReactNode {
        ReactNode::text(&self)
    }
}

impl IntoReactNode for &String {
    fn into_react_node(self) -> ReactNode {
        ReactNode::text(self.as_str())
    }
}

impl IntoReactNode for JsString {
    fn into_react_node(self) -> ReactNode {
        ReactNode::from_value(self.as_value())
    }
}

impl IntoReactNode for JsValue {
    fn into_react_node(self) -> ReactNode {
        ReactNode::from_value(self)
    }
}

macro_rules! impl_into_react_node_number {
    ($($ty:ty),* $(,)?) => {
        $(
            impl IntoReactNode for $ty {
                fn into_react_node(self) -> ReactNode {
                    ReactNode::from_value(JsValue::erase(self))
                }
            }
        )*
    };
}

impl_into_react_node_number!(i8, i16, i32, isize, u8, u16, u32, usize, f32, f64);

macro_rules! impl_into_react_node_bigint {
    ($($ty:ty),* $(,)?) => {
        $(
            impl IntoReactNode for $ty {
                fn into_react_node(self) -> ReactNode {
                    ReactNode::from_value(JsString::from_host(self).as_value())
                }
            }
        )*
    };
}

impl_into_react_node_bigint!(i64, u64);

impl<T: IntoReactNode> IntoReactNode for Option<T> {
    fn into_react_node(self) -> ReactNode {
        match self {
            Some(node) => node.into_react_node(),
            None => ReactNode::empty(),
        }
    }
}

impl<T: IntoReactNode> IntoReactNode for Vec<T> {
    #[inline(always)]
    fn into_react_node(self) -> ReactNode {
        T::__mires_vec_into_react_node(self)
    }
}

impl<T: Clone + IntoReactNode> IntoReactNode for &[T] {
    fn into_react_node(self) -> ReactNode {
        ReactNode::from_iter(self.iter().cloned())
    }
}

/// Converts a Rust value into a JavaScript property value for an intrinsic HTML/SVG element.
pub trait IntoPropValue {
    /// Converts `self` into a [`JsValue`] suitable for assigning onto a React props object.
    fn into_prop_value(self) -> JsValue;
}

macro_rules! impl_into_prop_value_erase {
    ($($ty:ty),* $(,)?) => {
        $(
            impl IntoPropValue for $ty {
                fn into_prop_value(self) -> JsValue {
                    JsValue::erase(self)
                }
            }
        )*
    };
}

impl_into_prop_value_erase!(
    bool, i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, f32, f64, &str
);

impl IntoPropValue for String {
    fn into_prop_value(self) -> JsValue {
        JsValue::erase(self.as_str())
    }
}

impl IntoPropValue for &String {
    fn into_prop_value(self) -> JsValue {
        JsValue::erase(self.as_str())
    }
}

impl IntoPropValue for JsString {
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl IntoPropValue for JsValue {
    fn into_prop_value(self) -> JsValue {
        self
    }
}

impl IntoPropValue for JsObject {
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl<T> IntoPropValue for JsArray<T> {
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl IntoPropValue for Element {
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl IntoPropValue for ReactNode {
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl IntoPropValue for HostHandle {
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl<P> IntoPropValue for Component<P> {
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl<A, R> IntoPropValue for JsFn<A, R> {
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl<T: IntoPropValue> IntoPropValue for Option<T> {
    fn into_prop_value(self) -> JsValue {
        match self {
            Some(value) => value.into_prop_value(),
            None => JsValue::undefined(),
        }
    }
}

#[doc(hidden)]
pub struct OptStrSome;

#[doc(hidden)]
pub struct OptStrOption;

/// Converts `&str`, `String`, `Option<&str>`, or `Option<String>` into an optional JS string prop
/// for `extern_components!` builders.
pub trait IntoOptionalString<M> {
    /// Returns the JS string value when present, or `None` when omitted.
    fn into_optional_string(self) -> Option<JsValue>;
}

impl IntoOptionalString<OptStrSome> for &str {
    #[inline(always)]
    fn into_optional_string(self) -> Option<JsValue> {
        Some(JsValue::erase(self))
    }
}

impl IntoOptionalString<OptStrSome> for String {
    #[inline(always)]
    fn into_optional_string(self) -> Option<JsValue> {
        Some(JsValue::erase(self.as_str()))
    }
}

impl IntoOptionalString<OptStrSome> for &String {
    #[inline(always)]
    fn into_optional_string(self) -> Option<JsValue> {
        Some(JsValue::erase(self.as_str()))
    }
}

impl IntoOptionalString<OptStrOption> for Option<String> {
    #[inline(always)]
    fn into_optional_string(self) -> Option<JsValue> {
        self.map(|s| JsValue::erase(s.as_str()))
    }
}

impl IntoOptionalString<OptStrOption> for Option<&str> {
    #[inline(always)]
    fn into_optional_string(self) -> Option<JsValue> {
        self.map(JsValue::erase)
    }
}

impl IntoOptionalString<OptStrOption> for Option<&String> {
    #[inline(always)]
    fn into_optional_string(self) -> Option<JsValue> {
        self.map(|s| JsValue::erase(s.as_str()))
    }
}

/// Converts a Rust value into a React reconciliation `key` argument.
pub trait IntoKey {
    /// Converts `self` into a JavaScript value accepted as React's `key` argument.
    fn into_key(self) -> JsValue;
}

impl IntoKey for &str {
    fn into_key(self) -> JsValue {
        JsValue::erase(self)
    }
}

impl IntoKey for String {
    fn into_key(self) -> JsValue {
        JsValue::erase(self.as_str())
    }
}

impl IntoKey for &String {
    fn into_key(self) -> JsValue {
        JsValue::erase(self.as_str())
    }
}

impl IntoKey for JsString {
    fn into_key(self) -> JsValue {
        self.as_value()
    }
}

impl IntoKey for JsValue {
    fn into_key(self) -> JsValue {
        self
    }
}

macro_rules! impl_into_key_number {
    ($($ty:ty),* $(,)?) => {
        $(
            impl IntoKey for $ty {
                fn into_key(self) -> JsValue {
                    JsValue::erase(self)
                }
            }
        )*
    };
}

impl_into_key_number!(i8, i16, i32, isize, u8, u16, u32, usize);

macro_rules! impl_into_key_bigint {
    ($($ty:ty),* $(,)?) => {
        $(
            impl IntoKey for $ty {
                fn into_key(self) -> JsValue {
                    JsString::from_host(self).as_value()
                }
            }
        )*
    };
}

impl_into_key_bigint!(i64, u64);

js_bindings! {
    module = "react/jsx-runtime";

    #[js(call = "jsx")]
    pub(crate) fn raw_jsx_tag(tag: &str, props: JsObject) -> Element;

    #[js(call = "jsx")]
    pub(crate) fn raw_jsx_tag_keyed(tag: &str, props: JsObject, key: JsValue) -> Element;

    #[js(call = "jsxs")]
    pub(crate) fn raw_jsxs_tag(tag: &str, props: JsObject) -> Element;

    #[js(call = "jsxs")]
    pub(crate) fn raw_jsxs_tag_keyed(tag: &str, props: JsObject, key: JsValue) -> Element;

    #[js(call = "jsx")]
    pub(crate) fn raw_jsx_type(element_type: JsValue, props: JsObject) -> Element;

    #[js(call = "jsx")]
    pub(crate) fn raw_jsx_type_keyed(
        element_type: JsValue,
        props: JsObject,
        key: JsValue,
    ) -> Element;

    #[js(call = "jsxs")]
    pub(crate) fn raw_jsxs_type(element_type: JsValue, props: JsObject) -> Element;

    #[js(call = "jsxs")]
    pub(crate) fn raw_jsxs_type_keyed(
        element_type: JsValue,
        props: JsObject,
        key: JsValue,
    ) -> Element;

    #[js(get = "Fragment")]
    pub(crate) fn raw_fragment() -> JsValue;
}
