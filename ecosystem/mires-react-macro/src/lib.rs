//! Procedural macros (`rsx!` and `#[component]`) for building React 19 applications in Rust
//! with `mires-react`.

mod component;
mod extern_components;
mod props_common;
mod rsx;
#[cfg(feature = "ssr")]
mod ssr;

use proc_macro::TokenStream;

/// Compiles a JSX-like React 19 element tree into `mires-react` runtime calls.
///
/// Supports HTML/SVG elements (`<div>...</div>`, `<input type="text" disabled />`), fragments
/// (`<>...</>`), custom Rust components (`<Counter />`, `<crate::Card title="Hi">...</crate::Card>`),
/// React attribute normalization (`class` -> `className`, `for` -> `htmlFor`, `data-*`, `aria-*`,
/// `on_click` -> typed `onClick` handler), `key` extraction, and static `jsx`/`jsxs` child dispatch.
#[proc_macro]
pub fn rsx(input: TokenStream) -> TokenStream {
    match rsx::expand_rsx(input.into()) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

/// Declares a React 19 function component usable inside `rsx!` and optionally exported to JS.
///
/// Supported forms:
/// - `#[component]` — internal or `pub` Rust component
/// - `#[component(export)]` — exports under the function's name via `#[mires::js_export]`
/// - `#[component(export = "CustomName")]` — exports under `"CustomName"`
/// - `#[component(export_default)]` — exports as the module's default export
/// - `rename_props = "camelCase" | "snake_case" | "none"` — JS props key casing when exporting
///   (defaults to `"camelCase"`)
/// - `chunk = "..."` — forwarded to `#[mires::js_export]` when exporting
/// - `island` / `render = "island"` / `render = "auto"` — opts an exported component into
///   release Direct-DOM island reconciliation (also enabled crate-wide via the `direct-dom` or
///   `browser-dom-only` feature on `mires-react`)
/// - `render = "react"` — standard React VDOM rendering with full linker SSA auto-memoization
///   (the default when `direct-dom` is not enabled, or an explicit per-component opt-out when
///   `direct-dom` is enabled)
/// - `no_memo` — opts out of compile-time `c(N)` (`useMemoCache`) auto-memoization
/// - Parameter attributes: `#[prop(into)]`, `#[prop(default)]` / `#[prop(default = expr)]`,
///   and opt-in pass-through rest props via `#[prop(rest)]`, `#[props(html)]`,
///   `#[props(html = "button")]`, or `#[props(svg)]` on a `RestProps` parameter
#[proc_macro_attribute]
pub fn component(attr: TokenStream, item: TokenStream) -> TokenStream {
    match component::expand_component(attr.into(), item.into()) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

/// Declares typed external JavaScript/npm React components usable directly inside `rsx!`.
///
/// ```ignore
/// mires_react::extern_components! {
///     module = "@mui/material";
///
///     #[js(name = "Button")]
///     pub fn MuiButton(
///         variant: Option<&str>,
///         disabled: Option<bool>,
///         on_click: Option<mires_react::Callback<mires_react::MouseEvent>>,
///         children: mires_react::ReactNode,
///     );
/// }
/// ```
#[proc_macro]
pub fn extern_components(input: TokenStream) -> TokenStream {
    match extern_components::expand_extern_components(input.into()) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}
