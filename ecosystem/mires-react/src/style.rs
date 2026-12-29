//! Type-safe inline CSS [`Style`] builder (`React.CSSProperties`) and [`IntoStyle`] enforcement
//! for `rsx!` `style=...` attributes.
//!
//! Because [`IntoStyle`] is implemented only for [`Style`], [`JsObject`], and `Option` wrappers
//! around them, passing a raw CSS string (`style="color: red"`) fails at compile time instead of
//! triggering a React runtime invariant violation:
//!
//! ```compile_fail
//! use mires_react::prelude::*;
//!
//! fn bad_style() -> Element {
//!     rsx! { <div style="color: red">"oops"</div> }
//! }
//! ```

use alloc::string::String;
use mires::{js_opaque, HostHandle, JsObject, JsValue};

use crate::element::{IntoOptionalString, IntoPropValue, OptStrOption, OptStrSome};

/// Type-safe inline CSS style object (`React.CSSProperties`).
///
/// ```
/// use mires_react::Style;
///
/// let _style = Style::new()
///     .display("flex")
///     .gap("8px")
///     .color("#1e293b")
///     .set("--accent", "#2563eb");
/// ```
#[js_opaque(ts = "React.CSSProperties", ts_import = "* as React from \"react\"")]
#[derive(Clone, Copy)]
pub struct Style(HostHandle);

macro_rules! style_setters {
    ($($method:ident => $css_prop:literal),* $(,)?) => {
        impl Style {
            $(
                #[doc = concat!("Sets the CSS `", $css_prop, "` property.")]
                #[inline(always)]
                #[must_use]
                pub fn $method(self, value: impl IntoPropValue) -> Self {
                    self.set($css_prop, value)
                }
            )*
        }
    };
}

impl Style {
    /// Creates a fresh empty inline style object (`{}`).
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

    /// Wraps an existing [`JsObject`] as a typed [`Style`].
    #[inline(always)]
    #[must_use]
    pub fn from_object(obj: JsObject) -> Self {
        Self::from_value_unchecked(obj.as_value())
    }

    /// Views this style handle as an untyped [`JsObject`].
    #[inline(always)]
    #[must_use]
    pub fn as_object(self) -> JsObject {
        JsObject::from_value_unchecked(self.as_value())
    }

    /// Sets any camelCase React CSS property or CSS custom property (`"--name"`).
    #[inline(always)]
    #[must_use]
    pub fn set(self, prop: &str, value: impl IntoPropValue) -> Self {
        #[cfg(mires)]
        {
            mires::js_prop_set(self.as_value(), prop, value.into_prop_value());
        }
        #[cfg(not(mires))]
        {
            let _ = (prop, value);
        }
        self
    }

    /// Conditionally sets `prop` when `condition` is `true`.
    #[inline(always)]
    #[must_use]
    pub fn set_if(self, condition: bool, prop: &str, value: impl IntoPropValue) -> Self {
        if condition {
            self.set(prop, value)
        } else {
            self
        }
    }
}

impl Default for Style {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl From<JsObject> for Style {
    #[inline(always)]
    fn from(obj: JsObject) -> Self {
        Self::from_object(obj)
    }
}

impl From<&Style> for JsValue {
    #[inline(always)]
    fn from(style: &Style) -> Self {
        (*style).as_value()
    }
}

impl IntoPropValue for Style {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        self.as_value()
    }
}

style_setters!(
    display => "display",
    position => "position",
    top => "top",
    right => "right",
    bottom => "bottom",
    left => "left",
    z_index => "zIndex",
    flex => "flex",
    flex_direction => "flexDirection",
    flex_wrap => "flexWrap",
    flex_grow => "flexGrow",
    flex_shrink => "flexShrink",
    justify_content => "justifyContent",
    align_items => "alignItems",
    align_self => "alignSelf",
    gap => "gap",
    row_gap => "rowGap",
    column_gap => "columnGap",
    grid_template_columns => "gridTemplateColumns",
    grid_template_rows => "gridTemplateRows",
    overflow => "overflow",
    overflow_x => "overflowX",
    overflow_y => "overflowY",
    box_sizing => "boxSizing",
    visibility => "visibility",
    width => "width",
    height => "height",
    min_width => "minWidth",
    max_width => "maxWidth",
    min_height => "minHeight",
    max_height => "maxHeight",
    margin => "margin",
    margin_top => "marginTop",
    margin_right => "marginRight",
    margin_bottom => "marginBottom",
    margin_left => "marginLeft",
    padding => "padding",
    padding_top => "paddingTop",
    padding_right => "paddingRight",
    padding_bottom => "paddingBottom",
    padding_left => "paddingLeft",
    color => "color",
    background => "background",
    background_color => "backgroundColor",
    border => "border",
    border_top => "borderTop",
    border_right => "borderRight",
    border_bottom => "borderBottom",
    border_left => "borderLeft",
    border_radius => "borderRadius",
    outline => "outline",
    box_shadow => "boxShadow",
    opacity => "opacity",
    cursor => "cursor",
    pointer_events => "pointerEvents",
    user_select => "userSelect",
    transition => "transition",
    transform => "transform",
    font_family => "fontFamily",
    font_size => "fontSize",
    font_weight => "fontWeight",
    line_height => "lineHeight",
    letter_spacing => "letterSpacing",
    text_align => "textAlign",
    text_decoration => "textDecoration",
    white_space => "whiteSpace",
);

/// Sealed conversion trait enforcing that HTML `style=...` props receive a [`Style`] or
/// [`JsObject`] (never a raw CSS string).
#[diagnostic::on_unimplemented(
    message = "React `style` props require a `Style` builder or `JsObject`, not `{Self}`",
    label = "cannot pass `{Self}` as a React `style` prop",
    note = "React rejects raw CSS strings at runtime; use `Style::new().color(\"red\").set(\"padding\", \"8px\")` instead"
)]
pub trait IntoStyle {
    /// Converts `self` into a React `style` prop value (`CSSProperties` or `undefined`).
    fn into_style(self) -> JsValue;
}

impl IntoStyle for Style {
    #[inline(always)]
    fn into_style(self) -> JsValue {
        self.as_value()
    }
}

impl IntoStyle for JsObject {
    #[inline(always)]
    fn into_style(self) -> JsValue {
        self.as_value()
    }
}

impl IntoStyle for Option<Style> {
    #[inline(always)]
    fn into_style(self) -> JsValue {
        match self {
            Some(style) => style.as_value(),
            None => JsValue::undefined(),
        }
    }
}

impl IntoStyle for Option<JsObject> {
    #[inline(always)]
    fn into_style(self) -> JsValue {
        match self {
            Some(obj) => obj.as_value(),
            None => JsValue::undefined(),
        }
    }
}

/// Composable CSS class list builder backing [`crate::classes!`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Classes {
    buf: String,
}

impl Classes {
    /// Creates an empty class list.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { buf: String::new() }
    }

    /// Appends one class part (ignoring empty strings, `None`, and `(false, _)`).
    #[inline]
    pub fn push(&mut self, part: impl IntoClassPart) -> &mut Self {
        part.push_classes(&mut self.buf);
        self
    }

    /// Appends `part` only when `condition` is `true`.
    #[inline]
    pub fn push_if(&mut self, condition: bool, part: impl IntoClassPart) -> &mut Self {
        if condition {
            part.push_classes(&mut self.buf);
        }
        self
    }

    /// Consumes the builder and returns the space-joined class string.
    #[inline]
    #[must_use]
    pub fn finish(self) -> String {
        self.buf
    }

    /// Returns the assembled class list as a string slice.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.buf.as_str()
    }
}

#[cold]
#[inline(never)]
fn trim_class_fallback(class: &str) -> &str {
    class.trim()
}

#[inline]
fn push_non_empty_class(buf: &mut String, class: &str) {
    let bytes = class.as_bytes();
    if bytes.is_empty() {
        return;
    }
    // Fast path: non-empty ASCII class names with printable non-space boundary bytes (`0x21..=0x7F`)
    // cannot have leading or trailing Unicode whitespace, avoiding `str::trim()`'s `CharIndices`
    // searcher on static/common class tokens.
    let first = bytes[0];
    let last = bytes[bytes.len() - 1];
    let trimmed = if first > b' ' && first < 0x80 && last > b' ' && last < 0x80 {
        class
    } else {
        let t = trim_class_fallback(class);
        if t.is_empty() {
            return;
        }
        t
    };
    if !buf.is_empty() {
        buf.push(' ');
    }
    buf.push_str(trimmed);
}

/// Converts a value into zero or more space-separated CSS classes for [`Classes`] / [`crate::classes!`].
pub trait IntoClassPart {
    /// Appends any active classes from `self` into `buf`.
    fn push_classes(self, buf: &mut String);
}

impl IntoClassPart for &str {
    #[inline]
    fn push_classes(self, buf: &mut String) {
        push_non_empty_class(buf, self);
    }
}

impl IntoClassPart for String {
    #[inline]
    fn push_classes(self, buf: &mut String) {
        push_non_empty_class(buf, &self);
    }
}

impl IntoClassPart for &String {
    #[inline]
    fn push_classes(self, buf: &mut String) {
        push_non_empty_class(buf, self.as_str());
    }
}

impl IntoClassPart for Classes {
    #[inline]
    fn push_classes(self, buf: &mut String) {
        push_non_empty_class(buf, self.as_str());
    }
}

impl IntoClassPart for &Classes {
    #[inline]
    fn push_classes(self, buf: &mut String) {
        push_non_empty_class(buf, self.as_str());
    }
}

impl<T: IntoClassPart> IntoClassPart for Option<T> {
    #[inline]
    fn push_classes(self, buf: &mut String) {
        if let Some(part) = self {
            part.push_classes(buf);
        }
    }
}

impl<T: IntoClassPart> IntoClassPart for (bool, T) {
    #[inline]
    fn push_classes(self, buf: &mut String) {
        if self.0 {
            self.1.push_classes(buf);
        }
    }
}

impl IntoClassPart for &[&str] {
    #[inline]
    fn push_classes(self, buf: &mut String) {
        for item in self {
            push_non_empty_class(buf, item);
        }
    }
}

impl From<Classes> for String {
    #[inline]
    fn from(classes: Classes) -> Self {
        classes.finish()
    }
}

impl From<Classes> for JsValue {
    #[inline(always)]
    fn from(classes: Classes) -> Self {
        Self::erase(classes.as_str())
    }
}

impl From<&Classes> for JsValue {
    #[inline(always)]
    fn from(classes: &Classes) -> Self {
        Self::erase(classes.as_str())
    }
}

impl IntoPropValue for Classes {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        JsValue::erase(self.as_str())
    }
}

impl IntoPropValue for &Classes {
    #[inline(always)]
    fn into_prop_value(self) -> JsValue {
        JsValue::erase(self.as_str())
    }
}

impl IntoOptionalString<OptStrSome> for Classes {
    #[inline(always)]
    fn into_optional_string(self) -> Option<JsValue> {
        Some(JsValue::erase(self.as_str()))
    }
}

impl IntoOptionalString<OptStrSome> for &Classes {
    #[inline(always)]
    fn into_optional_string(self) -> Option<JsValue> {
        Some(JsValue::erase(self.as_str()))
    }
}

impl IntoOptionalString<OptStrOption> for Option<Classes> {
    #[inline(always)]
    fn into_optional_string(self) -> Option<JsValue> {
        self.map(|c| JsValue::erase(c.as_str()))
    }
}

#[doc(hidden)]
#[macro_export]
macro_rules! __classes_push {
    ($cls:ident;) => {};
    ($cls:ident; , $($rest:tt)*) => {
        $crate::__classes_push!($cls; $($rest)*);
    };
    ($cls:ident; $cond:expr => $part:expr $(, $($rest:tt)*)?) => {
        if $cond {
            $cls.push($part);
        }
        $($crate::__classes_push!($cls; $($rest)*);)?
    };
    ($cls:ident; $part:expr $(, $($rest:tt)*)?) => {
        $cls.push($part);
        $($crate::__classes_push!($cls; $($rest)*);)?
    };
}

/// Composes conditional and unconditional CSS/Tailwind classes into a space-joined `String`.
///
/// Supports string slices, owned `String`s, `Option<T>`, `(bool, T)` tuples, and conditional
/// `condition => class` entries:
///
/// ```
/// use mires_react::classes;
///
/// let active = true;
/// let disabled = false;
/// let cls = classes!(
///     "btn",
///     active.then_some("is-active"),
///     disabled => "is-disabled",
///     active => "ring-2",
/// );
/// assert_eq!(cls, "btn is-active ring-2");
/// ```
#[macro_export]
macro_rules! classes {
    () => {
        $crate::__private::Classes::new().finish()
    };
    ($($tt:tt)+) => {{
        let mut __mires_cls = $crate::__private::Classes::new();
        $crate::__classes_push!(__mires_cls; $($tt)+);
        __mires_cls.finish()
    }};
}

#[cfg(test)]
mod tests {
    use alloc::string::String;

    use super::Classes;

    #[test]
    fn classes_macro_joins_unconditional_optional_and_conditional_parts() {
        assert_eq!(classes!(), "");
        assert_eq!(classes!("btn"), "btn");
        assert_eq!(classes!("btn", "", "  ", "p-4"), "btn p-4");

        let active = true;
        let done = false;
        let opt_some: Option<&str> = Some("rounded");
        let opt_none: Option<String> = None;
        let owned = String::from("font-bold");
        assert_eq!(
            classes![
                "btn",
                active.then_some("is-active"),
                done => "is-done",
                active => "is-live",
                opt_some,
                opt_none,
                &owned,
                (active, "shadow"),
                (done, "hidden"),
            ],
            "btn is-active is-live rounded font-bold shadow"
        );

        let mut builder = Classes::new();
        builder
            .push("card")
            .push_if(true, "open")
            .push_if(false, "closed");
        assert_eq!(builder.finish(), "card open");

        // ASCII whitespace, non-ASCII Unicode whitespace, and non-ASCII class tokens.
        assert_eq!(
            classes!(
                "  leading",
                "trailing\t\n",
                "\u{00A0}\u{3000}",
                "\u{00A0}nbsp-trimmed\u{2000}",
                "café",
                "a",
                "\x0b\x0c",
            ),
            "leading trailing nbsp-trimmed café a"
        );
    }
}
