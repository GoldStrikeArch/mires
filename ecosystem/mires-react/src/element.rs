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
    #[inline(always)]
    #[must_use]
    pub fn as_node(self) -> ReactNode {
        ReactNode(self.0)
    }

    /// Consumes this element handle and returns it as an opaque [`JsValue`].
    #[inline(always)]
    #[must_use]
    pub fn into_value(self) -> JsValue {
        self.as_value()
    }
}

impl From<Element> for ReactNode {
    #[inline(always)]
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
    #[inline(always)]
    #[must_use]
    pub fn empty() -> Self {
        Self::from_value(JsValue::null())
    }

    /// Wraps a Rust string slice as a React text node.
    #[inline(always)]
    #[must_use]
    pub fn text(text: &str) -> Self {
        #[cfg(feature = "ssr")]
        if crate::ssr::is_ssr_active() {
            return Self::from_value(crate::ssr::escape_html_str(text).as_value());
        }
        Self::from_value(JsValue::erase(text))
    }

    /// Wraps an arbitrary [`JsValue`] as a [`ReactNode`].
    #[inline(always)]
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
    #[inline(always)]
    fn into_react_node(self) -> ReactNode {
        self
    }

    #[inline(always)]
    fn __mires_vec_into_react_node(vec: Vec<Self>) -> ReactNode {
        ReactNode::from_value(mires::vec_into_js_array(vec))
    }
}

impl IntoReactNode for Element {
    #[inline(always)]
    fn into_react_node(self) -> ReactNode {
        self.as_node()
    }

    #[inline(always)]
    fn __mires_vec_into_react_node(vec: Vec<Self>) -> ReactNode {
        ReactNode::from_value(mires::vec_into_js_array(vec))
    }
}

impl IntoReactNode for () {
    #[inline(always)]
    fn into_react_node(self) -> ReactNode {
        ReactNode::empty()
    }
}

impl IntoReactNode for bool {
    #[inline(always)]
    fn into_react_node(self) -> ReactNode {
        ReactNode::from_value(JsValue::erase(self))
    }
}

impl IntoReactNode for &str {
    #[inline(always)]
    fn into_react_node(self) -> ReactNode {
        ReactNode::text(self)
    }
}

impl IntoReactNode for String {
    #[inline(always)]
    fn into_react_node(self) -> ReactNode {
        ReactNode::text(&self)
    }
}

impl IntoReactNode for &String {
    #[inline(always)]
    fn into_react_node(self) -> ReactNode {
        ReactNode::text(self.as_str())
    }
}

impl IntoReactNode for JsString {
    #[inline(always)]
    fn into_react_node(self) -> ReactNode {
        ReactNode::from_value(self.as_value())
    }
}

impl IntoReactNode for JsValue {
    #[inline(always)]
    fn into_react_node(self) -> ReactNode {
        ReactNode::from_value(self)
    }
}

macro_rules! impl_into_react_node_number {
    ($($ty:ty),* $(,)?) => {
        $(
            impl IntoReactNode for $ty {
                #[inline(always)]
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
                #[inline(always)]
                fn into_react_node(self) -> ReactNode {
                    ReactNode::from_value(JsString::from_host(self).as_value())
                }
            }
        )*
    };
}

impl_into_react_node_bigint!(i64, u64);

impl<T: IntoReactNode> IntoReactNode for Option<T> {
    #[inline(always)]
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
                #[inline(always)]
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
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        JsValue::erase(self.as_str())
    }
}

impl IntoPropValue for &String {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        JsValue::erase(self.as_str())
    }
}

impl IntoPropValue for JsString {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl IntoPropValue for JsValue {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        self
    }
}

impl IntoPropValue for JsObject {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl<T> IntoPropValue for JsArray<T> {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl IntoPropValue for Element {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl IntoPropValue for ReactNode {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl IntoPropValue for HostHandle {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl<P> IntoPropValue for Component<P> {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl<A, R> IntoPropValue for JsFn<A, R> {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl<T: IntoPropValue> IntoPropValue for Option<T> {
    #[inline(always)]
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

impl IntoOptionalString<OptStrSome> for JsString {
    #[inline(always)]
    fn into_optional_string(self) -> Option<JsValue> {
        Some(self.as_value())
    }
}

impl IntoOptionalString<OptStrOption> for Option<JsString> {
    #[inline(always)]
    fn into_optional_string(self) -> Option<JsValue> {
        self.map(JsString::as_value)
    }
}

/// Ergonomic React prop type representing TypeScript's `number | string` union (such as `size`,
/// `width`, `height`, or `strokeWidth` on Lucide, Recharts, and MUI components).
#[js_opaque(ts = "number | string")]
#[derive(Clone, Copy)]
pub struct NumOrStr(HostHandle);

impl From<&str> for NumOrStr {
    #[inline(always)]
    fn from(value: &str) -> Self {
        Self::from_value_unchecked(JsValue::erase(value))
    }
}

impl From<String> for NumOrStr {
    #[inline(always)]
    fn from(value: String) -> Self {
        Self::from_value_unchecked(JsValue::erase(value.as_str()))
    }
}

impl From<&String> for NumOrStr {
    #[inline(always)]
    fn from(value: &String) -> Self {
        Self::from_value_unchecked(JsValue::erase(value.as_str()))
    }
}

impl From<JsString> for NumOrStr {
    #[inline(always)]
    fn from(value: JsString) -> Self {
        Self::from_value_unchecked(value.as_value())
    }
}

macro_rules! impl_num_or_str_from_number {
    ($($ty:ty),* $(,)?) => {
        $(
            impl From<$ty> for NumOrStr {
                #[inline(always)]
                fn from(value: $ty) -> Self {
                    Self::from_value_unchecked(JsValue::erase(value as f64))
                }
            }
        )*
    };
}

impl_num_or_str_from_number!(i8, i16, i32, isize, u8, u16, u32, usize, f32, f64);

impl IntoPropValue for NumOrStr {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

impl IntoReactNode for NumOrStr {
    #[inline(always)]
    fn into_react_node(self) -> ReactNode {
        ReactNode::from_value(self.as_value())
    }
}

/// Pass-through JavaScript props bag captured by `#[prop(rest)]` or `#[props(...)]` parameters on
/// `#[component]` functions.
///
/// Spread directly onto intrinsic HTML/SVG elements (`<button {...rest}>`), external components
/// (`<ExternalButton {...rest}>`), or other rest-enabled Rust components.
///
/// ```
/// use mires_react::RestProps;
///
/// let rest = RestProps::new()
///     .with("aria-label", "Submit")
///     .with("disabled", true);
/// let _copy = rest;
/// ```
#[js_opaque(ts = "Record<string, unknown>")]
#[derive(Clone, Copy)]
pub struct RestProps(HostHandle);

impl RestProps {
    /// Creates a fresh empty pass-through props object (`{}`).
    #[inline(always)]
    #[must_use]
    pub fn new() -> Self {
        #[cfg(mires)]
        {
            Self::from_value_unchecked(mires::js_obj0().as_value())
        }
        #[cfg(not(mires))]
        {
            Self(HostHandle::__host_stub(0))
        }
    }

    /// Wraps an existing [`JsObject`] as a [`RestProps`] bag.
    #[inline(always)]
    #[must_use]
    pub fn from_object(obj: JsObject) -> Self {
        Self::from_value_unchecked(obj.as_value())
    }

    /// Views this pass-through props bag as a [`JsObject`].
    #[inline(always)]
    #[must_use]
    pub fn as_object(self) -> JsObject {
        JsObject::from_value_unchecked(self.as_value())
    }

    /// Consumes this pass-through props bag and returns the underlying [`JsObject`].
    #[inline(always)]
    #[must_use]
    pub fn into_object(self) -> JsObject {
        self.as_object()
    }

    /// Reads property `key`, returning `undefined` when absent.
    #[inline(always)]
    #[must_use]
    pub fn get(&self, key: &str) -> JsValue {
        #[cfg(mires)]
        {
            mires::js_prop_get(self.as_value(), key)
        }
        #[cfg(not(mires))]
        {
            let _ = key;
            HostHandle::__host_stub(0).as_value()
        }
    }

    /// Assigns property `key` to `value` on this props object.
    #[inline(always)]
    pub fn set(&self, key: &str, value: impl Into<JsValue>) {
        #[cfg(mires)]
        {
            mires::js_prop_set(self.as_value(), key, value.into());
        }
        #[cfg(not(mires))]
        {
            let _ = (key, value);
        }
    }

    /// Sets a typed React prop `key` to `value` and returns `self` for fluent chaining.
    #[inline(always)]
    #[must_use]
    pub fn with(self, key: &str, value: impl IntoPropValue) -> Self {
        #[cfg(mires)]
        {
            mires::js_prop_set(self.as_value(), key, value.into_prop_value());
        }
        #[cfg(not(mires))]
        {
            let _ = (key, value);
        }
        self
    }

    /// Returns whether `key` is an own property on this props object.
    #[inline(always)]
    #[must_use]
    pub fn has(&self, key: &str) -> bool {
        #[cfg(mires)]
        {
            self.as_object().has_own(key)
        }
        #[cfg(not(mires))]
        {
            let _ = key;
            false
        }
    }

    /// Deletes property `key` from this props object, returning whether deletion succeeded.
    #[inline(always)]
    pub fn delete(&self, key: &str) -> bool {
        #[cfg(mires)]
        {
            self.as_object().delete(key)
        }
        #[cfg(not(mires))]
        {
            let _ = key;
            false
        }
    }

    /// Shallow-merges all own enumerable properties of `source` onto this props object.
    #[inline(always)]
    pub fn assign(&self, source: impl Into<JsValue>) {
        #[cfg(mires)]
        {
            crate::__private::props_assign(&self.as_object(), source);
        }
        #[cfg(not(mires))]
        {
            let _ = source;
        }
    }
}

impl Default for RestProps {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl core::fmt::Debug for RestProps {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("RestProps").field(&"..").finish()
    }
}

impl From<JsObject> for RestProps {
    #[inline(always)]
    fn from(obj: JsObject) -> Self {
        Self::from_object(obj)
    }
}

impl From<RestProps> for JsObject {
    #[inline(always)]
    fn from(props: RestProps) -> Self {
        props.into_object()
    }
}

impl From<&RestProps> for JsValue {
    #[inline(always)]
    fn from(props: &RestProps) -> Self {
        (*props).as_value()
    }
}

impl IntoPropValue for RestProps {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

/// Converts Rust integer or floating-point values into JS `number` (`f64`) for numeric
/// `extern_components!` props so integer literals like `size={16}` compile without `.0`.
pub trait IntoJsNum {
    fn into_js_num(self) -> f64;
}

macro_rules! impl_into_js_num {
    ($($ty:ty),* $(,)?) => {
        $(
            impl IntoJsNum for $ty {
                #[inline(always)]
                fn into_js_num(self) -> f64 {
                    self as f64
                }
            }
        )*
    };
}

impl_into_js_num!(i8, i16, i32, isize, u8, u16, u32, usize, f32, f64);

#[doc(hidden)]
pub struct OptNumSome;

#[doc(hidden)]
pub struct OptNumOption;

/// Converts numeric primitives (`16`, `16.5`, `usize`, etc.) or `Option<f64>` into an optional JS
/// `number` prop for `extern_components!` builders.
pub trait IntoOptionalJsNum<M> {
    fn into_optional_js_num(self) -> Option<f64>;
}

impl<T: IntoJsNum> IntoOptionalJsNum<OptNumSome> for T {
    #[inline(always)]
    fn into_optional_js_num(self) -> Option<f64> {
        Some(self.into_js_num())
    }
}

impl IntoOptionalJsNum<OptNumOption> for Option<f64> {
    #[inline(always)]
    fn into_optional_js_num(self) -> Option<f64> {
        self
    }
}

#[doc(hidden)]
pub struct OptNumOrStrSome;

#[doc(hidden)]
pub struct OptNumOrStrOption;

/// Converts strings, numeric primitives, [`NumOrStr`], or `Option<NumOrStr>` into an optional
/// `number | string` JS prop for `extern_components!` builders.
pub trait IntoOptionalNumOrStr<M> {
    fn into_optional_num_or_str(self) -> Option<JsValue>;
}

impl<T: Into<NumOrStr>> IntoOptionalNumOrStr<OptNumOrStrSome> for T {
    #[inline(always)]
    fn into_optional_num_or_str(self) -> Option<JsValue> {
        Some(self.into().as_value())
    }
}

impl IntoOptionalNumOrStr<OptNumOrStrOption> for Option<NumOrStr> {
    #[inline(always)]
    fn into_optional_num_or_str(self) -> Option<JsValue> {
        self.map(|v| v.as_value())
    }
}

#[doc(hidden)]
pub struct OptPropIntoSome;

#[doc(hidden)]
pub struct OptPropIntoOption;

/// Converts `U: Into<T>` or `Option<T>` into `Option<T>` for `#[prop(into)]` optional props on
/// `#[component]`.
pub trait IntoOptionalPropInto<T, M> {
    fn into_optional_prop_into(self) -> Option<T>;
}

impl<T, U: Into<T>> IntoOptionalPropInto<T, OptPropIntoSome> for U {
    #[inline(always)]
    fn into_optional_prop_into(self) -> Option<T> {
        Some(self.into())
    }
}

impl<T> IntoOptionalPropInto<T, OptPropIntoOption> for Option<T> {
    #[inline(always)]
    fn into_optional_prop_into(self) -> Option<T> {
        self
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

/// Converts a borrowed value into a single JS string or escaped SSR text fragment for `rsx!`
/// string interpolation (`"Count: {count}"`) without pulling in `core::fmt`.
pub trait IntoTextPart {
    /// Converts `&self` into a JavaScript string [`JsValue`] for React VDOM text nodes.
    fn to_text_js(&self) -> JsValue;

    /// Converts `&self` into an HTML-escaped [`crate::SsrHtml`] fragment for compiled SSR.
    #[cfg(feature = "ssr")]
    fn to_text_ssr(&self) -> crate::ssr::SsrHtml;
}

impl<T: IntoTextPart + ?Sized> IntoTextPart for &T {
    #[inline(always)]
    fn to_text_js(&self) -> JsValue {
        (**self).to_text_js()
    }

    #[cfg(feature = "ssr")]
    #[inline(always)]
    fn to_text_ssr(&self) -> crate::ssr::SsrHtml {
        (**self).to_text_ssr()
    }
}

impl<T: IntoTextPart + ?Sized> IntoTextPart for &mut T {
    #[inline(always)]
    fn to_text_js(&self) -> JsValue {
        (**self).to_text_js()
    }

    #[cfg(feature = "ssr")]
    #[inline(always)]
    fn to_text_ssr(&self) -> crate::ssr::SsrHtml {
        (**self).to_text_ssr()
    }
}

impl IntoTextPart for str {
    #[inline(always)]
    fn to_text_js(&self) -> JsValue {
        JsValue::erase(self)
    }

    #[cfg(feature = "ssr")]
    #[inline(always)]
    fn to_text_ssr(&self) -> crate::ssr::SsrHtml {
        crate::ssr::ssr_child(self)
    }
}

impl IntoTextPart for String {
    #[inline(always)]
    fn to_text_js(&self) -> JsValue {
        JsValue::erase(self.as_str())
    }

    #[cfg(feature = "ssr")]
    #[inline(always)]
    fn to_text_ssr(&self) -> crate::ssr::SsrHtml {
        crate::ssr::ssr_child(self.as_str())
    }
}

impl IntoTextPart for JsString {
    #[inline(always)]
    fn to_text_js(&self) -> JsValue {
        self.as_value()
    }

    #[cfg(feature = "ssr")]
    #[inline(always)]
    fn to_text_ssr(&self) -> crate::ssr::SsrHtml {
        crate::ssr::ssr_child(*self)
    }
}

impl IntoTextPart for NumOrStr {
    #[inline(always)]
    fn to_text_js(&self) -> JsValue {
        JsValue::erase("") + self.as_value()
    }

    #[cfg(feature = "ssr")]
    #[inline(always)]
    fn to_text_ssr(&self) -> crate::ssr::SsrHtml {
        crate::ssr::ssr_child(*self)
    }
}

impl IntoTextPart for bool {
    #[inline(always)]
    fn to_text_js(&self) -> JsValue {
        JsValue::erase(if *self { "true" } else { "false" })
    }

    #[cfg(feature = "ssr")]
    #[inline(always)]
    fn to_text_ssr(&self) -> crate::ssr::SsrHtml {
        crate::ssr::ssr_html_from_str(if *self { "true" } else { "false" })
    }
}

impl IntoTextPart for char {
    #[inline(always)]
    fn to_text_js(&self) -> JsValue {
        let mut buf = [0_u8; 4];
        JsValue::erase(self.encode_utf8(&mut buf) as &str)
    }

    #[cfg(feature = "ssr")]
    #[inline(always)]
    fn to_text_ssr(&self) -> crate::ssr::SsrHtml {
        let mut buf = [0_u8; 4];
        crate::ssr::ssr_child(self.encode_utf8(&mut buf) as &str)
    }
}

macro_rules! impl_into_text_part_number {
    ($($ty:ty),* $(,)?) => {
        $(
            impl IntoTextPart for $ty {
                #[inline(always)]
                fn to_text_js(&self) -> JsValue {
                    JsValue::erase("") + JsValue::erase(*self)
                }

                #[cfg(feature = "ssr")]
                #[inline(always)]
                fn to_text_ssr(&self) -> crate::ssr::SsrHtml {
                    crate::ssr::ssr_child(*self)
                }
            }
        )*
    };
}

impl_into_text_part_number!(i8, i16, i32, isize, u8, u16, u32, usize, f32, f64);

macro_rules! impl_into_text_part_bigint {
    ($($ty:ty),* $(,)?) => {
        $(
            impl IntoTextPart for $ty {
                #[inline(always)]
                fn to_text_js(&self) -> JsValue {
                    JsString::from_host(*self).as_value()
                }

                #[cfg(feature = "ssr")]
                #[inline(always)]
                fn to_text_ssr(&self) -> crate::ssr::SsrHtml {
                    crate::ssr::ssr_child(*self)
                }
            }
        )*
    };
}

impl_into_text_part_bigint!(i64, u64);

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
