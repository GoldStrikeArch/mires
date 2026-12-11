//! `react-dom/client` bindings for mounting and hydrating React 19 roots in the browser.

use mires::{js_bindings, js_opaque, HostHandle, JsValue};

use crate::element::{Element, IntoKey, IntoReactNode, ReactNode};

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
#[js_opaque(
    ts = "ReactDOM.Root",
    ts_import = "* as ReactDOM from \"react-dom/client\""
)]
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

js_bindings! {
    module = "react-dom";

    #[js(call = "createPortal")]
    fn raw_create_portal(children: ReactNode, container: JsValue) -> Element;

    #[js(call = "createPortal")]
    fn raw_create_portal_keyed(children: ReactNode, container: JsValue, key: JsValue) -> Element;
}

/// Renders `children` into a different DOM subtree `container` (`ReactDOM.createPortal`).
#[must_use]
pub fn create_portal(children: impl IntoReactNode, container: impl Into<JsValue>) -> Element {
    raw_create_portal(children.into_react_node(), container.into())
}

/// Renders `children` into a different DOM subtree `container` with an explicit reconciliation
/// `key` (`ReactDOM.createPortal(children, container, key)`).
#[must_use]
pub fn create_portal_keyed(
    children: impl IntoReactNode,
    container: impl Into<JsValue>,
    key: impl IntoKey,
) -> Element {
    raw_create_portal_keyed(children.into_react_node(), container.into(), key.into_key())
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
