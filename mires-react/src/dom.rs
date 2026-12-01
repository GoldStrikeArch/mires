//! `react-dom/client` bindings for mounting and hydrating React 19 roots in the browser.

use mires::{js_bindings, JsValue};

use crate::element::Element;

js_bindings! {
    module = "react-dom/client";

    /// A React 19 client root handle returned by [`create_root`] or [`hydrate_root`].
    #[js(ts = "ReactDOM.Root")]
    pub type Root;

    impl Root {
        /// Renders `element` into this React root (`root.render(element)`).
        pub fn render(&self, element: Element);

        /// Unmounts the React tree mounted in this root (`root.unmount()`).
        pub fn unmount(&self);
    }

    #[js(call = "createRoot")]
    fn raw_create_root(container: JsValue) -> Root;

    #[js(call = "hydrateRoot")]
    fn raw_hydrate_root(container: JsValue, element: Element) -> Root;
}

/// Creates a React 19 client root attached to `container` (`createRoot(container)`).
#[must_use]
pub fn create_root(container: impl Into<JsValue>) -> Root {
    raw_create_root(container.into())
}

/// Hydrates server-rendered markup inside `container` with `element`
/// (`hydrateRoot(container, element)`).
#[must_use]
pub fn hydrate_root(container: impl Into<JsValue>, element: Element) -> Root {
    raw_hydrate_root(container.into(), element)
}
