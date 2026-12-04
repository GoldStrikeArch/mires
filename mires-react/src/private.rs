//! Internal runtime support consumed by `rsx!` and `#[component]` macro expansions.
//!
//! Not part of the stable public API.

pub use mires;
pub use mires::{
    js_arr0 as arr0, js_arr1 as arr1, js_arr10 as arr10, js_arr11 as arr11, js_arr12 as arr12,
    js_arr13 as arr13, js_arr14 as arr14, js_arr15 as arr15, js_arr16 as arr16, js_arr2 as arr2,
    js_arr3 as arr3, js_arr4 as arr4, js_arr5 as arr5, js_arr6 as arr6, js_arr7 as arr7,
    js_arr8 as arr8, js_arr9 as arr9, js_obj0 as obj0, js_obj1 as obj1, js_obj10 as obj10,
    js_obj11 as obj11, js_obj12 as obj12, js_obj2 as obj2, js_obj3 as obj3, js_obj4 as obj4,
    js_obj5 as obj5, js_obj6 as obj6, js_obj7 as obj7, js_obj8 as obj8, js_obj9 as obj9,
};

pub use crate::events::{
    ChangeEvent, FocusEvent, FormEvent, KeyboardEvent, MouseEvent, SyntheticEvent,
};
pub use crate::memo_cache::{
    memo_eval_probe, memo_sentinel, MemoCache, MemoDep, MemoDepFallback, MemoDepProbe,
    MemoEvalBoxed, MemoEvalProbe, MemoSlot, MemoSlotBoxed, MemoSlotProbe,
};
pub use crate::{
    Component, Element, IntoEventHandler, IntoKey, IntoPropValue, IntoReactNode, ReactNode,
};

use crate::element::{
    raw_fragment, raw_jsx_tag, raw_jsx_tag_keyed, raw_jsx_type, raw_jsx_type_keyed, raw_jsxs_tag,
    raw_jsxs_tag_keyed, raw_jsxs_type, raw_jsxs_type_keyed,
};

/// Allocates a fresh empty JavaScript props object (`{}`).
#[inline(always)]
#[must_use]
pub fn props_new() -> mires::JsObject {
    mires::js_obj0()
}

/// Assigns a pre-erased prop [`mires::JsValue`] onto `props` via direct property assignment
/// (`props.name = value` / `props[name] = value`). Used as the overflow fallback for elements
/// with more than 12 props.
#[inline(always)]
pub fn prop_set(props: &mires::JsObject, name: &str, value: mires::JsValue) {
    mires::js_prop_set(props.as_value(), name, value);
}

/// Converts any [`IntoPropValue`] into a raw [`mires::JsValue`] for direct `objN` literal args.
#[inline(always)]
#[must_use]
pub fn prop_val<V: IntoPropValue>(value: V) -> mires::JsValue {
    value.into_prop_value()
}

/// Converts any [`IntoEventHandler<E>`] into a raw [`mires::JsValue`] for direct `objN` args.
#[inline(always)]
#[must_use]
pub fn event_val<E: mires::HostValue + Copy + 'static, H: IntoEventHandler<E>>(
    handler: H,
) -> mires::JsValue {
    handler.into_event_handler()
}

/// Converts an event closure into a raw [`mires::JsValue`], guiding closure parameter inference
/// directly to `E`.
#[inline(always)]
#[must_use]
pub fn event_closure_val<E: mires::HostValue + Copy + 'static, F: Fn(E) + 'static>(
    handler: F,
) -> mires::JsValue {
    handler.into_event_handler()
}

/// Converts any [`IntoReactNode`] into a raw [`mires::JsValue`] for direct `objN` / `arrN` args.
#[inline(always)]
#[must_use]
pub fn node_val<N: IntoReactNode>(node: N) -> mires::JsValue {
    node.into_react_node().as_value()
}

/// Assigns a typed prop value onto `props` under `name`.
#[inline(always)]
pub fn props_set<V: IntoPropValue>(props: &mires::JsObject, name: &str, value: V) {
    mires::js_prop_set(props.as_value(), name, value.into_prop_value());
}

/// Assigns a typed event handler onto `props` under `name`.
#[inline(always)]
pub fn props_set_event<E: mires::HostValue + Copy + 'static, H: IntoEventHandler<E>>(
    props: &mires::JsObject,
    name: &str,
    handler: H,
) {
    mires::js_prop_set(props.as_value(), name, handler.into_event_handler());
}

/// Assigns a typed event handler closure onto `props` under `name`, guiding Rust closure
/// parameter inference directly to the event type `E`.
#[inline(always)]
pub fn props_set_event_closure<E: mires::HostValue + Copy + 'static, F: Fn(E) + 'static>(
    props: &mires::JsObject,
    name: &str,
    handler: F,
) {
    props_set_event::<E, F>(props, name, handler);
}

/// Assigns a single `children` node onto `props`.
#[inline(always)]
pub fn props_set_children(props: &mires::JsObject, children: ReactNode) {
    mires::js_prop_set(props.as_value(), "children", children.as_value());
}

/// Builds a JS array from `children` and assigns it to `props.children`.
pub fn props_set_children_slice(props: &mires::JsObject, children: &[ReactNode]) {
    let mut arr = mires::JsArray::<mires::JsValue>::new();
    for child in children {
        arr.push(child.as_value());
    }
    mires::js_prop_set(props.as_value(), "children", arr.as_value());
}

/// Converts any [`IntoReactNode`] value into a [`ReactNode`].
#[inline(always)]
#[must_use]
pub fn into_react_node<N: IntoReactNode>(node: N) -> ReactNode {
    node.into_react_node()
}

/// Converts any [`IntoKey`] value into a [`mires::JsValue`] key.
#[inline(always)]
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

/// Creates an unkeyed React element for an intrinsic tag via `react/jsx-runtime`'s `jsx`.
#[inline(always)]
#[must_use]
pub fn jsx_tag_unkeyed(tag: &str, props: mires::JsObject) -> Element {
    raw_jsx_tag(tag, props)
}

/// Creates a keyed React element for an intrinsic tag via `react/jsx-runtime`'s `jsx`.
#[inline(always)]
#[must_use]
pub fn jsx_tag_keyed(tag: &str, props: mires::JsObject, key: mires::JsValue) -> Element {
    raw_jsx_tag_keyed(tag, props, key)
}

/// Creates an unkeyed multi-child React element for an intrinsic tag via `react/jsx-runtime`'s `jsxs`.
#[inline(always)]
#[must_use]
pub fn jsxs_tag_unkeyed(tag: &str, props: mires::JsObject) -> Element {
    raw_jsxs_tag(tag, props)
}

/// Creates a keyed multi-child React element for an intrinsic tag via `react/jsx-runtime`'s `jsxs`.
#[inline(always)]
#[must_use]
pub fn jsxs_tag_keyed(tag: &str, props: mires::JsObject, key: mires::JsValue) -> Element {
    raw_jsxs_tag_keyed(tag, props, key)
}

/// Creates an unkeyed React `Fragment` element via `react/jsx-runtime`'s `jsx`.
#[inline(always)]
#[must_use]
pub fn jsx_fragment_unkeyed(props: mires::JsObject) -> Element {
    raw_jsx_type(raw_fragment(), props)
}

/// Creates a keyed React `Fragment` element via `react/jsx-runtime`'s `jsx`.
#[inline(always)]
#[must_use]
pub fn jsx_fragment_keyed(props: mires::JsObject, key: mires::JsValue) -> Element {
    raw_jsx_type_keyed(raw_fragment(), props, key)
}

/// Creates an unkeyed multi-child React `Fragment` element via `react/jsx-runtime`'s `jsxs`.
#[inline(always)]
#[must_use]
pub fn jsxs_fragment_unkeyed(props: mires::JsObject) -> Element {
    raw_jsxs_type(raw_fragment(), props)
}

/// Creates a keyed multi-child React `Fragment` element via `react/jsx-runtime`'s `jsxs`.
#[inline(always)]
#[must_use]
pub fn jsxs_fragment_keyed(props: mires::JsObject, key: mires::JsValue) -> Element {
    raw_jsxs_type_keyed(raw_fragment(), props, key)
}

/// Creates an unkeyed React element for a typed [`Component`] via `react/jsx-runtime`'s `jsx`.
#[inline(always)]
#[must_use]
pub fn jsx_component_unkeyed<P>(comp: Component<P>, props: mires::JsObject) -> Element {
    raw_jsx_type(comp.as_value(), props)
}

/// Creates a keyed React element for a typed [`Component`] via `react/jsx-runtime`'s `jsx`.
#[inline(always)]
#[must_use]
pub fn jsx_component_keyed<P>(
    comp: Component<P>,
    props: mires::JsObject,
    key: mires::JsValue,
) -> Element {
    raw_jsx_type_keyed(comp.as_value(), props, key)
}

/// Creates an unkeyed multi-child React element for a typed [`Component`] via `jsxs`.
#[inline(always)]
#[must_use]
pub fn jsxs_component_unkeyed<P>(comp: Component<P>, props: mires::JsObject) -> Element {
    raw_jsxs_type(comp.as_value(), props)
}

/// Creates a keyed multi-child React element for a typed [`Component`] via `jsxs`.
#[inline(always)]
#[must_use]
pub fn jsxs_component_keyed<P>(
    comp: Component<P>,
    props: mires::JsObject,
    key: mires::JsValue,
) -> Element {
    raw_jsxs_type_keyed(comp.as_value(), props, key)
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

/// Packs Rust component props directly into `{ __p: props }` (or `{}` for ZST) without `HostBox`
/// or `Expr::Raw`.
#[inline(always)]
#[must_use]
pub fn pack_rust_props<P: 'static>(props: P) -> mires::JsObject {
    mires::raw_pack_props(props)
}

/// Unpacks Rust component props from `{ __p: props }` and borrows them immutably for the duration
/// of `f` via a direct call without `HostBox` or `Expr::Raw`.
#[inline(always)]
pub fn unpack_rust_props<P: 'static, R>(raw: mires::JsValue, f: impl FnMut(&P) -> R) -> R {
    mires::raw_unpack_props(raw, f)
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
