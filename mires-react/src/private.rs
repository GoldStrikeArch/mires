//! Internal runtime support consumed by `rsx!` and `#[component]` macro expansions.
//!
//! Not part of the stable public API.

pub use mires;

pub use crate::events::{
    ChangeEvent, FocusEvent, FormEvent, KeyboardEvent, MouseEvent, SyntheticEvent,
};
pub use crate::{
    Component, Element, IntoEventHandler, IntoKey, IntoPropValue, IntoReactNode, ReactNode,
};

use crate::element::{
    raw_fragment, raw_jsx_tag, raw_jsx_tag_keyed, raw_jsx_type, raw_jsx_type_keyed, raw_jsxs_tag,
    raw_jsxs_tag_keyed, raw_jsxs_type, raw_jsxs_type_keyed,
};

/// Allocates a fresh empty JavaScript props object (`{}`).
#[must_use]
pub fn props_new() -> mires::JsObject {
    mires::JsObject::new()
}

/// Assigns a typed prop value onto `props` under `name`.
pub fn props_set<V: IntoPropValue>(props: &mires::JsObject, name: &str, value: V) {
    let _ = props.set(name, value.into_prop_value());
}

/// Assigns a typed event handler onto `props` under `name`.
pub fn props_set_event<E: mires::HostValue + Copy + 'static, H: IntoEventHandler<E>>(
    props: &mires::JsObject,
    name: &str,
    handler: H,
) {
    let _ = props.set(name, handler.into_event_handler());
}

/// Assigns a typed event handler closure onto `props` under `name`, guiding Rust closure
/// parameter inference directly to the event type `E`.
pub fn props_set_event_closure<E: mires::HostValue + Copy + 'static, F: Fn(E) + 'static>(
    props: &mires::JsObject,
    name: &str,
    handler: F,
) {
    props_set_event::<E, F>(props, name, handler);
}

/// Assigns a single `children` node onto `props`.
pub fn props_set_children(props: &mires::JsObject, children: ReactNode) {
    let _ = props.set("children", children.as_value());
}

/// Builds a JS array from `children` and assigns it to `props.children`.
pub fn props_set_children_slice(props: &mires::JsObject, children: &[ReactNode]) {
    let mut arr = mires::JsArray::<mires::JsValue>::new();
    for child in children {
        arr.push(child.as_value());
    }
    let _ = props.set("children", arr.as_value());
}

/// Converts any [`IntoReactNode`] value into a [`ReactNode`].
#[must_use]
pub fn into_react_node<N: IntoReactNode>(node: N) -> ReactNode {
    node.into_react_node()
}

/// Converts any [`IntoKey`] value into a [`mires::JsValue`] key.
#[must_use]
pub fn into_key<K: IntoKey>(key: K) -> mires::JsValue {
    key.into_key()
}

/// Packs a slice of child nodes into a single [`ReactNode`]: empty -> `null`, single -> item,
/// 2+ -> JS array.
#[must_use]
pub fn children_from_slice(children: &[ReactNode]) -> ReactNode {
    match children {
        [] => ReactNode::empty(),
        [only] => *only,
        many => {
            let mut arr = mires::JsArray::<mires::JsValue>::new();
            for child in many {
                arr.push(child.as_value());
            }
            ReactNode::from_value(arr.as_value())
        }
    }
}

/// Creates a React element for an intrinsic tag via `react/jsx-runtime`'s `jsx`.
#[must_use]
pub fn jsx_tag(tag: &str, props: mires::JsObject, key: Option<mires::JsValue>) -> Element {
    match key {
        Some(k) => raw_jsx_tag_keyed(tag, props, k),
        None => raw_jsx_tag(tag, props),
    }
}

/// Creates a multi-child React element for an intrinsic tag via `react/jsx-runtime`'s `jsxs`.
#[must_use]
pub fn jsxs_tag(tag: &str, props: mires::JsObject, key: Option<mires::JsValue>) -> Element {
    match key {
        Some(k) => raw_jsxs_tag_keyed(tag, props, k),
        None => raw_jsxs_tag(tag, props),
    }
}

/// Creates a React element for a typed [`Component`] via `react/jsx-runtime`'s `jsx`.
#[must_use]
pub fn jsx_component<P>(
    comp: Component<P>,
    props: mires::JsObject,
    key: Option<mires::JsValue>,
) -> Element {
    match key {
        Some(k) => raw_jsx_type_keyed(comp.as_value(), props, k),
        None => raw_jsx_type(comp.as_value(), props),
    }
}

/// Creates a multi-child React element for a typed [`Component`] via `react/jsx-runtime`'s `jsxs`.
#[must_use]
pub fn jsxs_component<P>(
    comp: Component<P>,
    props: mires::JsObject,
    key: Option<mires::JsValue>,
) -> Element {
    match key {
        Some(k) => raw_jsxs_type_keyed(comp.as_value(), props, k),
        None => raw_jsxs_type(comp.as_value(), props),
    }
}

/// Creates a React `Fragment` element via `react/jsx-runtime`'s `jsx`.
#[must_use]
pub fn jsx_fragment(props: mires::JsObject, key: Option<mires::JsValue>) -> Element {
    let frag = raw_fragment();
    match key {
        Some(k) => raw_jsx_type_keyed(frag, props, k),
        None => raw_jsx_type(frag, props),
    }
}

/// Creates a multi-child React `Fragment` element via `react/jsx-runtime`'s `jsxs`.
#[must_use]
pub fn jsxs_fragment(props: mires::JsObject, key: Option<mires::JsValue>) -> Element {
    let frag = raw_fragment();
    match key {
        Some(k) => raw_jsxs_type_keyed(frag, props, k),
        None => raw_jsxs_type(frag, props),
    }
}

/// Packs Rust component props into a JavaScript object `{ __p: HostBox::new(props) }`.
#[must_use]
pub fn pack_rust_props<P: 'static>(props: P) -> mires::JsObject {
    let boxed = mires::HostBox::new(props);
    mires::JsObject::from_value_unchecked(mires::js!(({ __p: #{boxed} })))
}

/// Unpacks Rust component props from a JavaScript props object `{ __p: HostBox<P> }` and borrows
/// them immutably for the duration of `f`.
pub fn unpack_rust_props<P: 'static, R>(raw: mires::JsValue, f: impl FnOnce(&P) -> R) -> R {
    let boxed_val = mires::js!((#{raw}).__p);
    mires::HostBox::<P>::from_value_unchecked(boxed_val).with_ref(f)
}

/// Attaches `displayName` and registers a React component function with React Fast Refresh when
/// a Fast Refresh hook is present on `globalThis`.
#[must_use]
pub fn register_component<P>(
    func: mires::JsFn<(mires::JsValue,), Element>,
    name: &str,
    refresh_id: &str,
) -> Component<P> {
    let registered = mires::js!(
        r#"((fn, name, id) => {
  fn.displayName = name;
  if (typeof globalThis.__miresRefreshRegister === "function") {
    globalThis.__miresRefreshRegister(fn, id);
  } else if (typeof globalThis.$RefreshReg$ === "function") {
    globalThis.$RefreshReg$(fn, id);
  }
  return fn;
})(#{func}, #{name}, #{refresh_id})"#
    );
    Component::<P>::from_value(registered)
}
