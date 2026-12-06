//! `react-dom/server` bindings for server-side rendering (SSR) of React 19 elements.

use alloc::string::String;

use mires::{js_bindings, JsString};

use crate::element::Element;
pub use crate::ssr::SsrHtml;

js_bindings! {
    module = "react-dom/server";

    #[js(call = "renderToString")]
    fn raw_render_to_string(element: Element) -> JsString;

    #[js(call = "renderToStaticMarkup")]
    fn raw_render_to_static_markup(element: Element) -> JsString;
}

/// Renders a React [`Element`] tree to an HTML string with React hydration markers
/// (`renderToString(element)`).
#[must_use]
pub fn render_to_string(element: Element) -> String {
    #[cfg(mires)]
    if let Some(html) = crate::ssr::try_compiled_ssr(element) {
        return html.to_rust_string();
    }
    raw_render_to_string(element).to_rust_string()
}

/// Renders a React [`Element`] tree to static HTML without React hydration markers
/// (`renderToStaticMarkup(element)`).
#[must_use]
pub fn render_to_static_markup(element: Element) -> String {
    #[cfg(mires)]
    if let Some(html) = crate::ssr::try_compiled_ssr(element) {
        return html.to_rust_string();
    }
    raw_render_to_static_markup(element).to_rust_string()
}
