//! `react-dom/client` bindings for mounting and hydrating React 19 roots in the browser.

use mires::{js_bindings, js_opaque, HostHandle, JsValue};

use crate::element::Element;

struct AffineRoot;

/// A React 19 client root handle returned by [`create_root`] or [`hydrate_root`].
///
/// `Root` is an affine handle (neither `Copy` nor `Clone`): [`render`](Self::render) borrows
/// `&self` for repeated updates, while [`unmount`](Self::unmount) consumes `self` so
/// use-after-unmount is a compile-time error:
///
/// ```compile_fail
/// use mires::JsValue;
/// use mires_react::{create_root, Element};
///
/// fn invalid_use_after_unmount(container: JsValue, el: Element) {
///     let root = create_root(container);
///     root.unmount();
///     root.render(el);
/// }
/// ```
#[js_opaque(ts = "ReactDOM.Root")]
pub struct Root(HostHandle, AffineRoot);

impl Root {
    /// Renders `element` into this React root (`root.render(element)`).
    pub fn render(&self, element: Element) {
        raw_root_render(self.0.as_value(), element);
    }

    /// Unmounts the React tree mounted in this root (`root.unmount()`), consuming this handle so
    /// it cannot be rendered or unmounted again.
    pub fn unmount(self) {
        raw_root_unmount(self.0.as_value());
    }
}

js_bindings! {
    #[js(method = "render")]
    fn raw_root_render(root: JsValue, element: Element);

    #[js(method = "unmount")]
    fn raw_root_unmount(root: JsValue);
}

js_bindings! {
    module = "react-dom/client";

    #[js(call = "createRoot")]
    fn raw_create_root(container: JsValue) -> JsValue;

    #[js(call = "hydrateRoot")]
    fn raw_hydrate_root(container: JsValue, element: Element) -> JsValue;
}

/// Creates a React 19 client root attached to `container` (`createRoot(container)`).
#[must_use]
pub fn create_root(container: impl Into<JsValue>) -> Root {
    Root(
        HostHandle::from_value(raw_create_root(container.into())),
        AffineRoot,
    )
}

/// Hydrates server-rendered markup inside `container` with `element`
/// (`hydrateRoot(container, element)`).
#[must_use]
pub fn hydrate_root(container: impl Into<JsValue>, element: Element) -> Root {
    Root(
        HostHandle::from_value(raw_hydrate_root(container.into(), element)),
        AffineRoot,
    )
}
