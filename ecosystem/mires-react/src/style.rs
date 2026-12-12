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

use mires::{js_opaque, HostHandle, JsObject, JsValue};

use crate::element::IntoPropValue;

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
