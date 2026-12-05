//! Procedural macros (`rsx!` and `#[component]`) for building React 19 applications in Rust
//! with `mires-react`.

mod component;
mod memo;
mod rsx;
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
/// - `chunk = "..."` / `role = "..."` — forwarded to `#[mires::js_export]` when exporting
/// - `no_memo` — opts out of compile-time `c(N)` (`useMemoCache`) auto-memoization
#[proc_macro_attribute]
pub fn component(attr: TokenStream, item: TokenStream) -> TokenStream {
    match component::expand_component(attr.into(), item.into()) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}
