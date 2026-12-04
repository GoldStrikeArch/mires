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
    memo_eval_probe, memo_sentinel, KeyedCache, MemoCache, MemoDep, MemoDepFallback, MemoDepProbe,
    MemoEvalBoxed, MemoEvalProbe, MemoSlot, MemoSlotBoxed, MemoSlotProbe,
};
pub use crate::ssr::{
    escape_html_str, ssr_add, ssr_attr_bool, ssr_attr_data_aria, ssr_attr_normal, ssr_child,
    ssr_html_element, ssr_html_node, ssr_with_context, SsrAttrVal, SsrChild,
};

/// Immediately aborts an active compiled SSR pass and falls back to `react-dom/server`.
#[inline(always)]
pub fn ssr_bailout() -> ! {
    crate::ssr::bailout_to_react_ssr()
}
pub use crate::{
    Component, Element, IntoEventHandler, IntoKey, IntoPropValue, IntoReactNode, ReactNode,
};

use crate::element::{
    raw_fragment, raw_jsx_tag, raw_jsx_tag_keyed, raw_jsx_type, raw_jsx_type_keyed, raw_jsxs_tag,
    raw_jsxs_tag_keyed, raw_jsxs_type, raw_jsxs_type_keyed,
};

#[cfg(all(mires, not(debug_assertions)))]
mires::js_bindings! {
    #[js(call = "Symbol.for", global)]
    fn symbol_for(key: &str) -> mires::JsValue;
}

#[cfg(all(mires, not(debug_assertions)))]
#[inline(always)]
fn react_element_type() -> mires::JsValue {
    mires::js_once(|| symbol_for("react.transitional.element"))
}

#[cfg(all(mires, not(debug_assertions)))]
#[inline(always)]
fn react_fragment_type() -> mires::JsValue {
    mires::js_once(raw_fragment)
}

#[inline(always)]
fn coerce_element_key(key: mires::JsValue) -> mires::JsValue {
    if key.is_undefined() || key.is_null() {
        mires::JsValue::null()
    } else {
        mires::JsValue::erase("") + key
    }
}

#[cfg(all(mires, not(debug_assertions)))]
#[inline(always)]
fn direct_element_unkeyed(el_type: mires::JsValue, props: mires::JsObject) -> Element {
    Element::from_value_unchecked(
        mires::js_obj5(
            "$$typeof",
            react_element_type(),
            "type",
            el_type,
            "key",
            mires::JsValue::null(),
            "ref",
            mires::JsValue::null(),
            "props",
            props.as_value(),
        )
        .as_value(),
    )
}

#[cfg(all(mires, not(debug_assertions)))]
#[inline(always)]
fn direct_element_keyed(
    el_type: mires::JsValue,
    props: mires::JsObject,
    key: mires::JsValue,
) -> Element {
    Element::from_value_unchecked(
        mires::js_obj5(
            "$$typeof",
            react_element_type(),
            "type",
            el_type,
            "key",
            coerce_element_key(key),
            "ref",
            mires::JsValue::null(),
            "props",
            props.as_value(),
        )
        .as_value(),
    )
}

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

/// Creates an unkeyed React element for an intrinsic tag (direct React 19 literal in release
/// `mires` builds, `react/jsx-runtime`'s `jsx` in debug/native builds).
#[inline(always)]
#[must_use]
pub fn jsx_tag_unkeyed(tag: &str, props: mires::JsObject) -> Element {
    #[cfg(all(mires, not(debug_assertions)))]
    {
        direct_element_unkeyed(mires::JsValue::erase(tag), props)
    }
    #[cfg(not(all(mires, not(debug_assertions))))]
    {
        raw_jsx_tag(tag, props)
    }
}

/// Creates a keyed React element for an intrinsic tag.
#[inline(always)]
#[must_use]
pub fn jsx_tag_keyed(tag: &str, props: mires::JsObject, key: mires::JsValue) -> Element {
    #[cfg(all(mires, not(debug_assertions)))]
    {
        direct_element_keyed(mires::JsValue::erase(tag), props, key)
    }
    #[cfg(not(all(mires, not(debug_assertions))))]
    {
        raw_jsx_tag_keyed(tag, props, key)
    }
}

/// Creates an unkeyed multi-child React element for an intrinsic tag.
#[inline(always)]
#[must_use]
pub fn jsxs_tag_unkeyed(tag: &str, props: mires::JsObject) -> Element {
    #[cfg(all(mires, not(debug_assertions)))]
    {
        direct_element_unkeyed(mires::JsValue::erase(tag), props)
    }
    #[cfg(not(all(mires, not(debug_assertions))))]
    {
        raw_jsxs_tag(tag, props)
    }
}

/// Creates a keyed multi-child React element for an intrinsic tag.
#[inline(always)]
#[must_use]
pub fn jsxs_tag_keyed(tag: &str, props: mires::JsObject, key: mires::JsValue) -> Element {
    #[cfg(all(mires, not(debug_assertions)))]
    {
        direct_element_keyed(mires::JsValue::erase(tag), props, key)
    }
    #[cfg(not(all(mires, not(debug_assertions))))]
    {
        raw_jsxs_tag_keyed(tag, props, key)
    }
}

/// Creates an unkeyed ref-bearing intrinsic element via `react/jsx-runtime`'s `jsx` so `element.ref`
/// is populated identically to React's JSX runtime.
#[inline(always)]
#[must_use]
pub fn jsx_tag_with_ref_unkeyed(tag: &str, props: mires::JsObject) -> Element {
    raw_jsx_tag(tag, props)
}

/// Creates a keyed ref-bearing intrinsic element via `react/jsx-runtime`'s `jsx`.
#[inline(always)]
#[must_use]
pub fn jsx_tag_with_ref_keyed(tag: &str, props: mires::JsObject, key: mires::JsValue) -> Element {
    raw_jsx_tag_keyed(tag, props, key)
}

/// Creates an unkeyed multi-child ref-bearing intrinsic element via `react/jsx-runtime`'s `jsxs`.
#[inline(always)]
#[must_use]
pub fn jsxs_tag_with_ref_unkeyed(tag: &str, props: mires::JsObject) -> Element {
    raw_jsxs_tag(tag, props)
}

/// Creates a keyed multi-child ref-bearing intrinsic element via `react/jsx-runtime`'s `jsxs`.
#[inline(always)]
#[must_use]
pub fn jsxs_tag_with_ref_keyed(tag: &str, props: mires::JsObject, key: mires::JsValue) -> Element {
    raw_jsxs_tag_keyed(tag, props, key)
}

/// Creates an unkeyed React element for an arbitrary dynamic element type (e.g. Context provider).
#[inline(always)]
#[must_use]
pub fn jsx_type_unkeyed(element_type: mires::JsValue, props: mires::JsObject) -> Element {
    #[cfg(all(mires, not(debug_assertions)))]
    {
        direct_element_unkeyed(element_type, props)
    }
    #[cfg(not(all(mires, not(debug_assertions))))]
    {
        raw_jsx_type(element_type, props)
    }
}

/// Creates an unkeyed React `Fragment` element.
#[inline(always)]
#[must_use]
pub fn jsx_fragment_unkeyed(props: mires::JsObject) -> Element {
    #[cfg(all(mires, not(debug_assertions)))]
    {
        direct_element_unkeyed(react_fragment_type(), props)
    }
    #[cfg(not(all(mires, not(debug_assertions))))]
    {
        raw_jsx_type(raw_fragment(), props)
    }
}

/// Creates a keyed React `Fragment` element.
#[inline(always)]
#[must_use]
pub fn jsx_fragment_keyed(props: mires::JsObject, key: mires::JsValue) -> Element {
    #[cfg(all(mires, not(debug_assertions)))]
    {
        direct_element_keyed(react_fragment_type(), props, key)
    }
    #[cfg(not(all(mires, not(debug_assertions))))]
    {
        raw_jsx_type_keyed(raw_fragment(), props, key)
    }
}

/// Creates an unkeyed multi-child React `Fragment` element.
#[inline(always)]
#[must_use]
pub fn jsxs_fragment_unkeyed(props: mires::JsObject) -> Element {
    #[cfg(all(mires, not(debug_assertions)))]
    {
        direct_element_unkeyed(react_fragment_type(), props)
    }
    #[cfg(not(all(mires, not(debug_assertions))))]
    {
        raw_jsxs_type(raw_fragment(), props)
    }
}

/// Creates a keyed multi-child React `Fragment` element.
#[inline(always)]
#[must_use]
pub fn jsxs_fragment_keyed(props: mires::JsObject, key: mires::JsValue) -> Element {
    #[cfg(all(mires, not(debug_assertions)))]
    {
        direct_element_keyed(react_fragment_type(), props, key)
    }
    #[cfg(not(all(mires, not(debug_assertions))))]
    {
        raw_jsxs_type_keyed(raw_fragment(), props, key)
    }
}

/// Creates an unkeyed React element for a typed [`Component`].
#[inline(always)]
#[must_use]
pub fn jsx_component_unkeyed<P>(comp: Component<P>, props: mires::JsObject) -> Element {
    #[cfg(all(mires, not(debug_assertions)))]
    {
        direct_element_unkeyed(comp.as_value(), props)
    }
    #[cfg(not(all(mires, not(debug_assertions))))]
    {
        raw_jsx_type(comp.as_value(), props)
    }
}

/// Creates a keyed React element for a typed [`Component`].
#[inline(always)]
#[must_use]
pub fn jsx_component_keyed<P>(
    comp: Component<P>,
    props: mires::JsObject,
    key: mires::JsValue,
) -> Element {
    #[cfg(all(mires, not(debug_assertions)))]
    {
        direct_element_keyed(comp.as_value(), props, key)
    }
    #[cfg(not(all(mires, not(debug_assertions))))]
    {
        raw_jsx_type_keyed(comp.as_value(), props, key)
    }
}

/// Creates an unkeyed multi-child React element for a typed [`Component`].
#[inline(always)]
#[must_use]
pub fn jsxs_component_unkeyed<P>(comp: Component<P>, props: mires::JsObject) -> Element {
    #[cfg(all(mires, not(debug_assertions)))]
    {
        direct_element_unkeyed(comp.as_value(), props)
    }
    #[cfg(not(all(mires, not(debug_assertions))))]
    {
        raw_jsxs_type(comp.as_value(), props)
    }
}

/// Creates a keyed multi-child React element for a typed [`Component`].
#[inline(always)]
#[must_use]
pub fn jsxs_component_keyed<P>(
    comp: Component<P>,
    props: mires::JsObject,
    key: mires::JsValue,
) -> Element {
    #[cfg(all(mires, not(debug_assertions)))]
    {
        direct_element_keyed(comp.as_value(), props, key)
    }
    #[cfg(not(all(mires, not(debug_assertions))))]
    {
        raw_jsxs_type_keyed(comp.as_value(), props, key)
    }
}

/// Assigns React's coerced `key` directly onto a freshly constructed element (zero extra object
/// allocation, preserving the monomorphic React element hidden class).
#[inline(always)]
#[must_use]
pub fn set_fresh_element_key(el: Element, key: mires::JsValue) -> Element {
    mires::js_prop_set(el.as_value(), "key", coerce_element_key(key));
    el
}

/// Returns a shallow clone of `el` with `key` replaced (used when a flattened component might
/// return a shared/cached element that must not be mutated in place).
#[inline(always)]
#[must_use]
pub fn clone_element_with_key(el: Element, key: mires::JsValue) -> Element {
    let raw = el.as_value();
    let k = coerce_element_key(key);
    if mires::js_prop_get(raw, "key").strictly_equals(k) {
        return el;
    }
    Element::from_value_unchecked(
        mires::js_obj5(
            "$$typeof",
            mires::js_prop_get(raw, "$$typeof"),
            "type",
            mires::js_prop_get(raw, "type"),
            "key",
            k,
            "ref",
            mires::js_prop_get(raw, "ref"),
            "props",
            mires::js_prop_get(raw, "props"),
        )
        .as_value(),
    )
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

/// Like [`register_component`], also attaching the compiled direct-to-HTML SSR renderer
/// (`fn.__miresSsr`) invoked automatically by `mires_react::server::render_to_string`.
#[must_use]
pub fn register_component_with_ssr<P>(
    func: mires::JsFn<(mires::JsValue,), Element>,
    ssr_func: mires::JsFn<(mires::JsValue,), Element>,
    name: &str,
    refresh_id: &str,
) -> Component<P> {
    let registered = mires::js!(
        r#"((fn, ssr, name, id) => {
  fn.displayName = name;
  fn.__miresSsr = ssr;
  if (typeof globalThis.__miresRefreshRegister === "function") {
    globalThis.__miresRefreshRegister(fn, id);
  } else if (typeof globalThis.$RefreshReg$ === "function") {
    globalThis.$RefreshReg$(fn, id);
  }
  return fn;
})(#{func}, #{ssr_func}, #{name}, #{refresh_id})"#
    );
    Component::<P>::from_value(registered)
}
