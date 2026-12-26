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

pub use crate::dom_island::{
    dom_island_available, dom_island_dispatch, dom_island_rt, dom_island_run_hybrid,
    dom_island_run_pure,
};
pub use crate::events::{
    Callback, ChangeEvent, FocusEvent, FormEvent, IntoCallback, IntoOptionalCallback,
    KeyboardEvent, MouseEvent, SelectChangeEvent, SyntheticEvent, TextAreaChangeEvent,
};
pub use crate::hooks::{make_state_init_thunk, use_state_with_thunk, StateInitThunk};
pub use crate::memo_cache::{mark_no_memo, memo_sentinel, MemoCache};
#[cfg(feature = "ssr")]
pub use crate::ssr::{
    escape_html_str, ssr_add, ssr_attr_bool, ssr_attr_data_aria, ssr_attr_normal, ssr_attr_style,
    ssr_child, ssr_html_element, ssr_html_from_str, ssr_html_node, ssr_join_child,
    ssr_with_context, ssr_with_context_probe, SsrAttrVal, SsrCarrier, SsrChild, SsrContext,
    SsrContextCaptured, SsrContextDone, SsrContextHandle, SsrContextHtmlDone, SsrHtml,
    SsrNonContext, SsrNonContextDone, SsrNonContextHtmlDone, SsrProviderFallback, SsrProviderProbe,
};
pub use crate::style::{IntoStyle, Style};

/// Immediately aborts an active compiled SSR pass and falls back to `react-dom/server`.
#[cfg(feature = "ssr")]
#[inline(always)]
pub fn ssr_bailout() -> ! {
    crate::ssr::bailout_to_react_ssr()
}
pub use crate::element::{
    IntoExternJsProp, IntoExternOptionalProp, IntoJsNum, IntoOptionalExternJsProp,
    IntoOptionalJsNum, IntoOptionalNumOrStr, IntoOptionalPropInto, IntoOptionalString, NumOrStr,
    RestProps,
};
pub use crate::{
    Component, Element, IntoEventHandler, IntoKey, IntoPropValue, IntoReactNode, ReactNode,
};

use crate::element::{raw_jsx_tag, raw_jsx_tag_keyed, raw_jsxs_tag, raw_jsxs_tag_keyed};

mires::js_bindings! {
    #[js(call = "Symbol.for", global)]
    pub(crate) fn symbol_for(key: &str) -> mires::JsValue;

    #[js(call = "Object.assign", global)]
    fn js_object_assign(target: mires::JsValue, source: mires::JsValue);
}

#[cfg(all(mires, debug_assertions))]
mires::js_bindings! {
    #[js(method = "call")]
    fn js_call2_str(
        func: mires::JsValue,
        this_arg: mires::JsValue,
        a0: mires::JsValue,
        a1: &str,
    );
}

#[cfg(all(mires, feature = "ssr"))]
mires::js_bindings! {
    #[js(new = "Map", global)]
    pub(crate) fn js_map_new() -> mires::JsValue;

    #[js(get = "size")]
    pub(crate) fn js_map_size(map: mires::JsValue) -> u32;

    #[js(method = "get")]
    pub(crate) fn js_map_get(map: mires::JsValue, key: mires::JsValue) -> mires::JsValue;

    #[js(method = "set")]
    pub(crate) fn js_map_set(
        map: mires::JsValue,
        key: mires::JsValue,
        val: mires::JsValue,
    ) -> mires::JsValue;

    #[js(method = "clear")]
    pub(crate) fn js_map_clear(map: mires::JsValue);

    #[js(method = "has")]
    pub(crate) fn js_map_has(map: mires::JsValue, key: mires::JsValue) -> bool;

    #[js(method = "delete")]
    pub(crate) fn js_map_delete(map: mires::JsValue, key: mires::JsValue) -> bool;

    #[js(method = "forEach")]
    pub(crate) fn js_map_for_each(map: mires::JsValue, cb: mires::JsValue);

    #[js(new = "WeakMap", global)]
    pub(crate) fn js_weakmap_new() -> mires::JsValue;

    #[js(method = "get")]
    pub(crate) fn js_weakmap_get(map: mires::JsValue, key: mires::JsValue) -> mires::JsValue;

    #[js(method = "set")]
    pub(crate) fn js_weakmap_set(
        map: mires::JsValue,
        key: mires::JsValue,
        val: mires::JsValue,
    ) -> mires::JsValue;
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
mod jsx_impl {
    use super::{coerce_element_key, has_own_prop, symbol_for, Element};
    use crate::element::raw_fragment;

    #[inline(always)]
    fn react_element_type() -> mires::JsValue {
        mires::js_init(|| symbol_for("react.transitional.element"))
    }

    #[inline(always)]
    pub(super) fn fragment_type() -> mires::JsValue {
        mires::js_once(raw_fragment)
    }

    #[inline(always)]
    fn direct_element_with_ref(
        el_type: mires::JsValue,
        props: mires::JsObject,
        key: mires::JsValue,
        el_ref: mires::JsValue,
    ) -> Element {
        Element::from_value_unchecked(
            mires::js_obj5(
                "$$typeof",
                react_element_type(),
                "type",
                el_type,
                "key",
                key,
                "ref",
                el_ref,
                "props",
                props.as_value(),
            )
            .as_value(),
        )
    }

    #[inline(always)]
    fn direct_element(
        el_type: mires::JsValue,
        props: mires::JsObject,
        key: mires::JsValue,
    ) -> Element {
        direct_element_with_ref(el_type, props, key, mires::JsValue::null())
    }

    #[inline(always)]
    pub(super) fn jsx_type(el_type: mires::JsValue, props: mires::JsObject) -> Element {
        direct_element(el_type, props, mires::JsValue::null())
    }

    #[inline(always)]
    pub(super) fn jsx_type_keyed(
        el_type: mires::JsValue,
        props: mires::JsObject,
        key: mires::JsValue,
    ) -> Element {
        direct_element(el_type, props, coerce_element_key(key))
    }

    #[inline(always)]
    fn extract_own_ref(props: mires::JsObject) -> mires::JsValue {
        let props_val = props.as_value();
        if has_own_prop(props_val, "ref") {
            let prop_ref = mires::js_prop_get(props_val, "ref");
            if !prop_ref.is_undefined() {
                return prop_ref;
            }
        }
        mires::JsValue::null()
    }

    #[inline(always)]
    pub(super) fn jsx_type_with_ref(el_type: mires::JsValue, props: mires::JsObject) -> Element {
        let el_ref = extract_own_ref(props);
        direct_element_with_ref(el_type, props, mires::JsValue::null(), el_ref)
    }

    #[inline(always)]
    pub(super) fn jsx_type_with_ref_keyed(
        el_type: mires::JsValue,
        props: mires::JsObject,
        key: mires::JsValue,
    ) -> Element {
        let el_ref = extract_own_ref(props);
        direct_element_with_ref(el_type, props, coerce_element_key(key), el_ref)
    }

    #[inline(always)]
    pub(super) fn jsx_tag(tag: &str, props: mires::JsObject) -> Element {
        jsx_type(mires::JsValue::erase(tag), props)
    }

    #[inline(always)]
    pub(super) fn jsx_tag_keyed(tag: &str, props: mires::JsObject, key: mires::JsValue) -> Element {
        jsx_type_keyed(mires::JsValue::erase(tag), props, key)
    }

    #[inline(always)]
    pub(super) fn jsx_tag_with_ref_direct(
        tag: &str,
        props: mires::JsObject,
        el_ref: mires::JsValue,
    ) -> Element {
        direct_element_with_ref(
            mires::JsValue::erase(tag),
            props,
            mires::JsValue::null(),
            el_ref,
        )
    }

    #[inline(always)]
    pub(super) fn jsx_tag_with_ref_direct_keyed(
        tag: &str,
        props: mires::JsObject,
        key: mires::JsValue,
        el_ref: mires::JsValue,
    ) -> Element {
        direct_element_with_ref(
            mires::JsValue::erase(tag),
            props,
            coerce_element_key(key),
            el_ref,
        )
    }

    pub(super) use jsx_tag as jsxs_tag;
    pub(super) use jsx_tag_keyed as jsxs_tag_keyed;
    pub(super) use jsx_tag_with_ref_direct as jsxs_tag_with_ref_direct;
    pub(super) use jsx_tag_with_ref_direct_keyed as jsxs_tag_with_ref_direct_keyed;
    pub(super) use jsx_type as jsxs_type;
    pub(super) use jsx_type_keyed as jsxs_type_keyed;
}

#[cfg(not(all(mires, not(debug_assertions))))]
mod jsx_impl {
    use super::Element;
    pub(super) use crate::element::{
        raw_fragment as fragment_type, raw_jsx_tag as jsx_tag, raw_jsx_tag_keyed as jsx_tag_keyed,
        raw_jsx_type as jsx_type, raw_jsx_type as jsx_type_with_ref,
        raw_jsx_type_keyed as jsx_type_keyed, raw_jsx_type_keyed as jsx_type_with_ref_keyed,
        raw_jsxs_tag as jsxs_tag, raw_jsxs_tag_keyed as jsxs_tag_keyed, raw_jsxs_type as jsxs_type,
        raw_jsxs_type_keyed as jsxs_type_keyed,
    };

    #[inline(always)]
    pub(super) fn jsx_tag_with_ref_direct(
        tag: &str,
        props: mires::JsObject,
        _el_ref: mires::JsValue,
    ) -> Element {
        jsx_tag(tag, props)
    }

    #[inline(always)]
    pub(super) fn jsx_tag_with_ref_direct_keyed(
        tag: &str,
        props: mires::JsObject,
        key: mires::JsValue,
        _el_ref: mires::JsValue,
    ) -> Element {
        jsx_tag_keyed(tag, props, key)
    }

    #[inline(always)]
    pub(super) fn jsxs_tag_with_ref_direct(
        tag: &str,
        props: mires::JsObject,
        _el_ref: mires::JsValue,
    ) -> Element {
        jsxs_tag(tag, props)
    }

    #[inline(always)]
    pub(super) fn jsxs_tag_with_ref_direct_keyed(
        tag: &str,
        props: mires::JsObject,
        key: mires::JsValue,
        _el_ref: mires::JsValue,
    ) -> Element {
        jsxs_tag_keyed(tag, props, key)
    }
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

/// Converts any [`IntoStyle`] value into a raw [`mires::JsValue`] for HTML `style=...` props.
#[inline(always)]
#[must_use]
pub fn style_val<S: IntoStyle>(value: S) -> mires::JsValue {
    value.into_style()
}

pub use crate::element::IntoTextPart;
pub use crate::style::Classes;

/// Wraps a static text segment for `rsx!` string interpolation.
#[inline(always)]
#[must_use]
pub fn text_static(s: &str) -> mires::JsValue {
    mires::JsValue::erase(s)
}

/// Converts a borrowed interpolated expression into a JS string for `rsx!` text literals.
#[inline(always)]
#[must_use]
pub fn text_part_js<T: IntoTextPart + ?Sized>(value: &T) -> mires::JsValue {
    value.to_text_js()
}

/// Converts a borrowed interpolated expression into an escaped SSR fragment for `rsx!` text literals.
#[cfg(feature = "ssr")]
#[inline(always)]
#[must_use]
pub fn text_part_ssr<T: IntoTextPart + ?Sized>(value: &T) -> SsrHtml {
    value.to_text_ssr()
}

/// Concatenates two JS string text segments for `rsx!` text interpolation.
#[inline(always)]
#[must_use]
pub fn text_add(a: mires::JsValue, b: mires::JsValue) -> mires::JsValue {
    a + b
}

/// Assigns a typed style value onto `props` under `"style"`.
#[inline(always)]
pub fn props_set_style<S: IntoStyle>(props: &mires::JsObject, value: S) {
    mires::js_prop_set(props.as_value(), "style", value.into_style());
}

/// Merges all own enumerable properties of `source` onto `target` (`Object.assign(target, source)`).
///
/// Used by `{...spread}` attributes in `rsx!` and `extern_components!`. Ignores `null`/`undefined`.
#[inline(always)]
pub fn props_assign(target: &mires::JsObject, source: impl Into<mires::JsValue>) {
    let src = source.into();
    if !src.is_null() && !src.is_undefined() {
        js_object_assign(target.as_value(), src);
    }
}

#[cfg(mires)]
#[inline(always)]
fn set_event_composed_fn() -> mires::JsValue {
    mires::js_once(|| {
        mires::js!(
            r#"(() => {
  const hasOwn = Object.prototype.hasOwnProperty;
  return (target, name, ours) => {
    const existing = hasOwn.call(target, name) ? target[name] : undefined;
    if (typeof ours === "function") {
      if (typeof existing === "function") {
        target[name] = function(...args) {
          const ev = args[0];
          ours.apply(this, args);
          if (!(ev && ev.defaultPrevented)) {
            return existing.apply(this, args);
          }
        };
      } else {
        target[name] = ours;
      }
    } else if (typeof existing !== "function") {
      target[name] = ours;
    }
  };
})()"#
        )
    })
}

#[cfg(mires)]
#[inline(always)]
fn assign_compose_events_fn() -> mires::JsValue {
    mires::js_once(|| {
        mires::js!(
            r#"(() => {
  const hasOwn = Object.prototype.hasOwnProperty;
  return (target, source) => {
    for (const k in source) {
      if (!hasOwn.call(source, k) || k === "__proto__") continue;
      const next = source[k];
      if (
        k.length >= 3 &&
        k.charCodeAt(0) === 111 &&
        k.charCodeAt(1) === 110 &&
        hasOwn.call(target, k) &&
        typeof target[k] === "function"
      ) {
        if (typeof next === "function") {
          const first = target[k];
          target[k] = function(...args) {
            const ev = args[0];
            first.apply(this, args);
            if (!(ev && ev.defaultPrevented)) {
              return next.apply(this, args);
            }
          };
        }
        continue;
      }
      target[k] = next;
    }
  };
})()"#
        )
    })
}

/// Assigns an explicit RSX `on_*` event handler onto `props` after one or more `{...spread}`
/// attributes, composing `handler` BEFORE any existing function handler from the spread (e.g.
/// Radix `Slot` `onClick`) unless `event.defaultPrevented` is set, and preserving the spread's
/// handler when `handler` is `undefined` (such as `Option::<Callback<_>>::None`).
#[inline(always)]
pub fn prop_set_event_composed(props: &mires::JsObject, name: &str, handler: mires::JsValue) {
    #[cfg(mires)]
    {
        js_call3_str_val(
            set_event_composed_fn(),
            mires::JsValue::undefined(),
            props.as_value(),
            name,
            handler,
        );
    }
    #[cfg(not(mires))]
    {
        let _ = (props, name, handler);
    }
}

/// Merges all own enumerable properties of `source` onto `target` when one or more explicit `on_*`
/// handlers were already assigned onto `target`, composing any colliding `"on*"` function handler
/// so `target`'s explicit handler runs first and `source`'s spread/slot handler runs second unless
/// `event.defaultPrevented` is set.
#[inline(always)]
pub fn props_assign_compose_events(target: &mires::JsObject, source: impl Into<mires::JsValue>) {
    #[cfg(mires)]
    {
        let src = source.into();
        if !src.is_null() && !src.is_undefined() && src.is_object() {
            js_call2_val(
                assign_compose_events_fn(),
                mires::JsValue::undefined(),
                target.as_value(),
                src,
            );
        }
    }
    #[cfg(not(mires))]
    {
        let _ = (target, source.into());
    }
}

/// Converts a [`Callback<T>`] into a JavaScript function value for `extern_components!` props.
#[inline(always)]
#[must_use]
pub fn callback_to_js<T: 'static>(cb: Callback<T>) -> mires::JsValue {
    cb.to_js_fn_value()
}

/// Bridges a boundary-marshaled 1-arg [`mires::JsCallback`] into a [`Callback<T>`].
#[inline(always)]
#[must_use]
pub fn js_callback_to_callback<T: 'static>(cb: mires::JsCallback<(T,), ()>) -> Callback<T> {
    Callback::from_js_callback(cb)
}

/// Bridges a boundary-marshaled 0-arg [`mires::JsCallback`] into a [`Callback<()>`].
#[inline(always)]
#[must_use]
pub fn js_callback0_to_callback(cb: mires::JsCallback<(), ()>) -> Callback<()> {
    Callback::from_js_callback0(cb)
}

/// Marshals any Rust prop value into a JavaScript [`mires::JsValue`] for `extern_components!`.
#[inline(always)]
#[must_use]
pub fn marshal_prop_val<T: ?Sized>(value: &T) -> mires::JsValue {
    mires::marshal_to_js(value)
}

/// Zero-copy opaque wrapper carrying a JS props object typed as `T` in TypeScript `.d.ts` output
/// without eagerly unmarshaling every field on entry.
///
/// Implements `Copy` unconditionally so `!Clone` exported prop structs still satisfy `HostValue`.
#[mires::js_opaque(ts = "T")]
pub struct RawExportProps<T>(mires::HostHandle, core::marker::PhantomData<fn(T)>);

impl<T> Clone for RawExportProps<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for RawExportProps<T> {}

/// Zero-copy opaque wrapper carrying a JS props object typed as `T` intersected with pass-through
/// attributes `E` (`T&Omit<E, keyof T>`) in TypeScript `.d.mts` output.
///
/// `backend/src/dts.rs` recognizes this structural-extension template and hoists `T`'s exported
/// `*Props` alias directly as `{ ...ownFields } & Omit<E, "k1" | "k2">` (or `E` for zero-field
/// rest-only carriers) so callers importing `export type FooProps` receive the complete component
/// props without leaking an internal helper alias.
#[mires::js_opaque(ts = "T&Omit<E, keyof T>")]
pub struct RawExportPropsWithExt<T, E>(mires::HostHandle, core::marker::PhantomData<fn(T, E)>);

impl<T, E> Clone for RawExportPropsWithExt<T, E> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, E> Copy for RawExportPropsWithExt<T, E> {}

/// Zero-copy opaque wrapper carrying a JS props object typed directly as `E` in TypeScript
/// `.d.mts` output (used by exported components with only a rest parameter and zero declared props).
#[mires::js_opaque(ts = "E")]
pub struct RawExportPropsOnlyExt<E>(mires::HostHandle, core::marker::PhantomData<fn(E)>);

impl<E> Clone for RawExportPropsOnlyExt<E> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<E> Copy for RawExportPropsOnlyExt<E> {}

/// Type-level marker for untyped `#[prop(rest)]` pass-through props (`Record<string, unknown>`).
#[mires::js_opaque(ts = "Record<string, unknown>")]
#[derive(Clone, Copy)]
pub struct RestAnyAttrs(mires::HostHandle);

/// Type-level marker for `#[props(html)]` pass-through props.
#[mires::js_opaque(
    ts = "React.HTMLAttributes<HTMLElement>&React.RefAttributes<HTMLElement>",
    ts_import = "* as React from \"react\""
)]
#[derive(Clone, Copy)]
pub struct RestHtmlAttrs(mires::HostHandle);

/// Type-level marker for `#[props(html = "button")]` pass-through props.
#[mires::js_opaque(
    ts = "React.ButtonHTMLAttributes<HTMLButtonElement>&React.RefAttributes<HTMLButtonElement>",
    ts_import = "* as React from \"react\""
)]
#[derive(Clone, Copy)]
pub struct RestButtonAttrs(mires::HostHandle);

/// Type-level marker for `#[props(html = "input")]` pass-through props.
#[mires::js_opaque(
    ts = "React.InputHTMLAttributes<HTMLInputElement>&React.RefAttributes<HTMLInputElement>",
    ts_import = "* as React from \"react\""
)]
#[derive(Clone, Copy)]
pub struct RestInputAttrs(mires::HostHandle);

/// Type-level marker for `#[props(html = "a")]` pass-through props.
#[mires::js_opaque(
    ts = "React.AnchorHTMLAttributes<HTMLAnchorElement>&React.RefAttributes<HTMLAnchorElement>",
    ts_import = "* as React from \"react\""
)]
#[derive(Clone, Copy)]
pub struct RestAnchorAttrs(mires::HostHandle);

/// Type-level marker for `#[props(html = "textarea")]` pass-through props.
#[mires::js_opaque(
    ts = "React.TextareaHTMLAttributes<HTMLTextAreaElement>&React.RefAttributes<HTMLTextAreaElement>",
    ts_import = "* as React from \"react\""
)]
#[derive(Clone, Copy)]
pub struct RestTextareaAttrs(mires::HostHandle);

/// Type-level marker for `#[props(html = "select")]` pass-through props.
#[mires::js_opaque(
    ts = "React.SelectHTMLAttributes<HTMLSelectElement>&React.RefAttributes<HTMLSelectElement>",
    ts_import = "* as React from \"react\""
)]
#[derive(Clone, Copy)]
pub struct RestSelectAttrs(mires::HostHandle);

/// Type-level marker for `#[props(html = "form")]` pass-through props.
#[mires::js_opaque(
    ts = "React.FormHTMLAttributes<HTMLFormElement>&React.RefAttributes<HTMLFormElement>",
    ts_import = "* as React from \"react\""
)]
#[derive(Clone, Copy)]
pub struct RestFormAttrs(mires::HostHandle);

/// Type-level marker for `#[props(html = "label")]` pass-through props.
#[mires::js_opaque(
    ts = "React.LabelHTMLAttributes<HTMLLabelElement>&React.RefAttributes<HTMLLabelElement>",
    ts_import = "* as React from \"react\""
)]
#[derive(Clone, Copy)]
pub struct RestLabelAttrs(mires::HostHandle);

/// Type-level marker for `#[props(html = "img")]` pass-through props.
#[mires::js_opaque(
    ts = "React.ImgHTMLAttributes<HTMLImageElement>&React.RefAttributes<HTMLImageElement>",
    ts_import = "* as React from \"react\""
)]
#[derive(Clone, Copy)]
pub struct RestImgAttrs(mires::HostHandle);

/// Type-level marker for `#[props(svg)]` pass-through props.
#[mires::js_opaque(
    ts = "React.SVGProps<SVGSVGElement>",
    ts_import = "* as React from \"react\""
)]
#[derive(Clone, Copy)]
pub struct RestSvgAttrs(mires::HostHandle);

#[cfg(mires)]
mires::js_bindings! {
    #[js(call = "Array.isArray", global)]
    fn js_is_array(value: mires::JsValue) -> bool;

    #[js(call = "Object.freeze", global)]
    fn js_object_freeze(value: mires::JsValue) -> mires::JsValue;

    #[js(new = "TypeError", global)]
    fn js_new_type_error(msg: &str) -> mires::JsValue;

    #[js(new = "TypeError", global)]
    fn js_new_type_error_val(msg: mires::JsValue) -> mires::JsValue;

    #[js(global, get = "TypeError.prototype")]
    fn js_type_error_prototype() -> mires::JsValue;

    #[js(method = "isPrototypeOf")]
    fn js_is_prototype_of(proto: mires::JsValue, value: mires::JsValue) -> bool;

    #[js(call = "Reflect.get", global)]
    fn js_reflect_get_val(target: mires::JsValue, key: mires::JsValue) -> mires::JsValue;

    #[js(call = "Reflect.set", global)]
    fn js_reflect_set_val(target: mires::JsValue, key: mires::JsValue, value: mires::JsValue);

    #[js(call = "Object.prototype.hasOwnProperty.call", global)]
    fn js_has_own_prop(target: mires::JsValue, key: &str) -> bool;

    #[js(method = "call")]
    fn js_call1_val_ret(
        func: mires::JsValue,
        this_arg: mires::JsValue,
        a0: mires::JsValue,
    ) -> mires::JsValue;

    #[js(method = "call")]
    fn js_call2_val(
        func: mires::JsValue,
        this_arg: mires::JsValue,
        a0: mires::JsValue,
        a1: mires::JsValue,
    );

    #[js(method = "call")]
    fn js_call2_val_ret(
        func: mires::JsValue,
        this_arg: mires::JsValue,
        a0: mires::JsValue,
        a1: mires::JsValue,
    ) -> mires::JsValue;

    #[js(method = "call")]
    fn js_call2_val_str_ret(
        func: mires::JsValue,
        this_arg: mires::JsValue,
        a0: mires::JsValue,
        a1: &str,
    ) -> mires::JsValue;

    #[js(method = "call")]
    fn js_call3_val(
        func: mires::JsValue,
        this_arg: mires::JsValue,
        a0: mires::JsValue,
        a1: mires::JsValue,
        a2: mires::JsValue,
    );

    #[js(method = "call")]
    fn js_call3_str_val(
        func: mires::JsValue,
        this_arg: mires::JsValue,
        a0: mires::JsValue,
        a1: &str,
        a2: mires::JsValue,
    );
}

/// Returns whether `key` is an own property on `obj` (`Object.prototype.hasOwnProperty.call`,
/// ES3+/ES2018-safe), returning `false` when `obj` is `null` or `undefined`.
#[cfg(mires)]
#[inline(always)]
pub(crate) fn has_own_prop(obj: mires::JsValue, key: &str) -> bool {
    !obj.is_null() && !obj.is_undefined() && js_has_own_prop(obj, key)
}

#[cfg(mires)]
#[inline(always)]
fn copy_own_props_fn() -> mires::JsValue {
    mires::js_once(|| {
        mires::js!(
            r#"(() => {
  const hasOwn = Object.prototype.hasOwnProperty;
  return (target, source) => {
    for (const k in source) {
      if (hasOwn.call(source, k) && k !== "__proto__") {
        target[k] = source[k];
      }
    }
  };
})()"#
        )
    })
}

#[cfg(mires)]
#[inline(always)]
fn copy_own_props_skip_p_fn() -> mires::JsValue {
    mires::js_once(|| {
        mires::js!(
            r#"(() => {
  const hasOwn = Object.prototype.hasOwnProperty;
  return (target, source) => {
    for (const k in source) {
      if (hasOwn.call(source, k) && k !== "__proto__" && k !== "__p") {
        target[k] = source[k];
      }
    }
  };
})()"#
        )
    })
}

/// Copies all own enumerable string properties of `source` onto `target` in a single pass without
/// allocating an intermediate key array and skipping `"__proto__"` to prevent prototype mutation.
#[cfg(mires)]
#[inline(always)]
pub(crate) fn copy_own_props_safe(target: &mires::JsObject, source: mires::JsValue) {
    if !source.is_null() && !source.is_undefined() && source.is_object() {
        js_call2_val(
            copy_own_props_fn(),
            mires::JsValue::undefined(),
            target.as_value(),
            source,
        );
    }
}

#[cfg(mires)]
#[inline(always)]
fn empty_rest_obj() -> mires::JsValue {
    mires::js_once(|| mires::js!("Object.freeze({})"))
}

#[cfg(mires)]
#[inline(always)]
fn extract_rest_skip_p_fn() -> mires::JsValue {
    mires::js_once(|| {
        let empty = empty_rest_obj();
        mires::js!(
            r#"((EMPTY) => {
  const hasOwn = Object.prototype.hasOwnProperty;
  const cache = new WeakMap();
  return (raw) => {
    const cached = cache.get(raw);
    if (cached !== undefined) return cached;
    let out = null;
    for (const k in raw) {
      if (hasOwn.call(raw, k) && k !== "__proto__" && k !== "__p") {
        if (out === null) out = {};
        out[k] = raw[k];
      }
    }
    const res = out === null ? EMPTY : Object.freeze(out);
    cache.set(raw, res);
    return res;
  };
})(#{empty})"#
        )
    })
}

#[cfg(mires)]
#[inline(always)]
fn extract_rest_skip0_fn() -> mires::JsValue {
    mires::js_once(|| {
        let empty = empty_rest_obj();
        mires::js!(
            r#"((EMPTY) => {
  const hasOwn = Object.prototype.hasOwnProperty;
  const cache = new WeakMap();
  return (raw) => {
    const cached = cache.get(raw);
    if (cached !== undefined) return cached;
    let out = null;
    for (const k in raw) {
      if (hasOwn.call(raw, k) && k !== "__proto__") {
        if (out === null) out = {};
        out[k] = raw[k];
      }
    }
    const res = out === null ? EMPTY : Object.freeze(out);
    cache.set(raw, res);
    return res;
  };
})(#{empty})"#
        )
    })
}

#[cfg(mires)]
#[inline(always)]
fn extract_rest_skip1_fn() -> mires::JsValue {
    mires::js_once(|| {
        let empty = empty_rest_obj();
        mires::js!(
            r#"((EMPTY) => {
  const hasOwn = Object.prototype.hasOwnProperty;
  const cache = new WeakMap();
  return (raw, ex) => {
    let entry = cache.get(raw);
    if (entry !== undefined) {
      if (entry instanceof Map) {
        const hit = entry.get(ex);
        if (hit !== undefined) return hit;
      } else if (entry.k === ex) {
        return entry.v;
      }
    }
    let out = null;
    for (const k in raw) {
      if (hasOwn.call(raw, k) && k !== "__proto__" && k !== ex) {
        if (out === null) out = {};
        out[k] = raw[k];
      }
    }
    const res = out === null ? EMPTY : Object.freeze(out);
    if (entry === undefined) {
      cache.set(raw, { k: ex, v: res });
    } else if (entry instanceof Map) {
      entry.set(ex, res);
    } else {
      const m = new Map();
      m.set(entry.k, entry.v);
      m.set(ex, res);
      cache.set(raw, m);
    }
    return res;
  };
})(#{empty})"#
        )
    })
}

#[cfg(mires)]
#[inline(always)]
fn rest_custom_cache_ops() -> mires::JsValue {
    mires::js_once(|| {
        mires::js!(
            r#"(() => {
  const cache = new WeakMap();
  return {
    get(raw, key) {
      const entry = cache.get(raw);
      if (entry === undefined) return undefined;
      if (entry instanceof Map) return entry.get(key);
      return entry.k === key ? entry.v : undefined;
    },
    set(raw, key, val) {
      const entry = cache.get(raw);
      if (entry === undefined) {
        cache.set(raw, { k: key, v: val });
      } else if (entry instanceof Map) {
        entry.set(key, val);
      } else if (entry.k === key) {
        entry.v = val;
      } else {
        const m = new Map();
        m.set(entry.k, entry.v);
        m.set(key, val);
        cache.set(raw, m);
      }
    },
  };
})()"#
        )
    })
}

/// Returns a shared frozen empty [`RestProps`] with stable JS object identity across renders.
#[inline(always)]
#[must_use]
pub fn empty_rest_props() -> RestProps {
    #[cfg(mires)]
    {
        RestProps::from_value_unchecked(empty_rest_obj())
    }
    #[cfg(not(mires))]
    {
        RestProps::new()
    }
}

/// Extracts all own enumerable string properties from `raw` except those listed in `excluded`
/// (and `"__proto__"`) into a frozen [`RestProps`] object cached by `raw` identity in a JS
/// `WeakMap`.
///
/// Repeated calls with the same `raw` JS object reference (such as self-re-renders in React)
/// return the exact same JS reference (`Object.is`-equal), preventing infinite `use_effect` loops
/// and preserving downstream memoization. Returns a shared frozen empty object when `raw` is
/// `null`, `undefined`, not an object, or has zero remaining keys. Kept `#[inline(never)]` so the
/// enclosing React component body stays straight-line for SSA memoization.
#[inline(never)]
#[must_use]
pub fn extract_rest_props(raw: mires::JsValue, excluded: &[&str]) -> RestProps {
    #[cfg(mires)]
    {
        if raw.is_null() || raw.is_undefined() || !raw.is_object() {
            return RestProps::from_value_unchecked(empty_rest_obj());
        }
        if excluded.is_empty() {
            return RestProps::from_value_unchecked(js_call1_val_ret(
                extract_rest_skip0_fn(),
                mires::JsValue::undefined(),
                raw,
            ));
        }
        if excluded.len() == 1 {
            if excluded[0] == "__p" {
                return RestProps::from_value_unchecked(js_call1_val_ret(
                    extract_rest_skip_p_fn(),
                    mires::JsValue::undefined(),
                    raw,
                ));
            }
            return RestProps::from_value_unchecked(js_call2_val_str_ret(
                extract_rest_skip1_fn(),
                mires::JsValue::undefined(),
                raw,
                excluded[0],
            ));
        }

        let mut cache_key = mires::JsValue::erase(excluded[0]);
        let sep = mires::JsValue::erase("\0");
        for &ex in &excluded[1..] {
            cache_key = cache_key + sep + mires::JsValue::erase(ex);
        }
        let ops = rest_custom_cache_ops();
        let get_fn = mires::js_prop_get(ops, "get");
        let cached = js_call2_val_ret(get_fn, ops, raw, cache_key);
        if !cached.is_undefined() {
            return RestProps::from_value_unchecked(cached);
        }

        let keys = mires::JsObject::from_value_unchecked(raw).keys();
        let len = keys.len();
        let mut out: Option<mires::JsObject> = None;
        let proto_key = mires::JsValue::erase("__proto__");
        let mut i = 0;
        while i < len {
            let key = keys.get(i);
            if !key.strictly_equals(proto_key) {
                let mut skip = false;
                for &ex in excluded {
                    if key.strictly_equals(mires::JsValue::erase(ex)) {
                        skip = true;
                        break;
                    }
                }
                if !skip {
                    let obj = match out {
                        Some(existing) => existing,
                        None => {
                            let fresh = mires::js_obj0();
                            out = Some(fresh);
                            fresh
                        }
                    };
                    let val = js_reflect_get_val(raw, key);
                    js_reflect_set_val(obj.as_value(), key, val);
                }
            }
            i += 1;
        }
        let res = match out {
            Some(obj) => js_object_freeze(obj.as_value()),
            None => empty_rest_obj(),
        };
        let set_fn = mires::js_prop_get(ops, "set");
        js_call3_val(set_fn, ops, raw, cache_key, res);
        RestProps::from_value_unchecked(res)
    }
    #[cfg(not(mires))]
    {
        let _ = (raw, excluded);
        RestProps::new()
    }
}

/// Validates fail-closed that `raw` is a non-null, non-array JS object (throwing a standard
/// `TypeError` otherwise).
#[inline(always)]
pub fn assert_props_object(raw: mires::JsValue) {
    #[cfg(mires)]
    {
        if !raw.is_object() || raw.is_null() || js_is_array(raw) {
            mires::throw_value(js_new_type_error("React component props must be an object"));
        }
    }
    #[cfg(not(mires))]
    {
        let _ = raw;
    }
}

/// Validates fail-closed that `raw` is a non-null, non-array JS object, throwing
/// `TypeError: <component>: React component props must be an object` otherwise.
#[inline(always)]
pub fn assert_props_object_named(raw: mires::JsValue, component: &str) {
    #[cfg(mires)]
    {
        if !raw.is_object() || raw.is_null() || js_is_array(raw) {
            let msg = mires::JsValue::erase(component)
                + mires::JsValue::erase(": React component props must be an object");
            mires::throw_value(js_new_type_error_val(msg));
        }
    }
    #[cfg(not(mires))]
    {
        let _ = (raw, component);
    }
}

/// Decodes a single JS prop value into `T` via compiler-driven marshaling.
#[inline(always)]
#[must_use]
pub fn export_decode_prop<T>(raw: mires::JsValue) -> T {
    mires::marshal_from_js_unchecked(raw)
}

#[cfg(mires)]
#[cold]
#[inline(never)]
fn rethrow_prop_decode_error(component: &str, prop: &str, err: mires::JsValue) -> ! {
    if js_is_prototype_of(js_type_error_prototype(), err) {
        let msg = mires::js_prop_get(err, "message");
        if msg.is_string() {
            let prefixed = mires::JsValue::erase(component)
                + mires::JsValue::erase(".")
                + mires::JsValue::erase(prop)
                + mires::JsValue::erase(": ")
                + msg;
            mires::js_prop_set(err, "message", prefixed);
        }
    }
    mires::throw_value(err)
}

/// Decodes a single JS prop value into `T` via compiler-driven marshaling, prepending
/// `"{component}.{prop}: "` to any thrown `TypeError` message for diagnostics.
///
/// Kept `#[inline(never)]` so the enclosing React component body stays straight-line for SSA
/// memoization (`react_memo`) and Direct-DOM island lowering while remaining `render_pure`.
#[inline(never)]
#[must_use]
pub fn export_decode_prop_named<T>(raw: mires::JsValue, component: &str, prop: &str) -> T {
    #[cfg(mires)]
    {
        let out: core::cell::Cell<Option<T>> = core::cell::Cell::new(None);
        match mires::try_host(|| {
            out.set(Some(mires::marshal_from_js_unchecked::<T>(raw)));
            mires::JsValue::undefined()
        }) {
            Ok(_) => match out.into_inner() {
                Some(val) => val,
                None => mires::abort("export_decode_prop_named produced no value"),
            },
            Err(err) => rethrow_prop_decode_error(component, prop, err),
        }
    }
    #[cfg(not(mires))]
    {
        let _ = (component, prop);
        mires::marshal_from_js_unchecked(raw)
    }
}

#[doc(hidden)]
#[repr(transparent)]
pub struct ExternPropFallback<T>(core::marker::PhantomData<fn() -> T>);

/// 2-tier Deref-chain probe for `extern_components!` prop lowering: uses direct zero-copy
/// `IntoPropValue` when available, falling back to `mires::marshal_to_js` for arbitrary Rust
/// structs and collections.
#[repr(transparent)]
pub struct ExternPropProbe<T>(ExternPropFallback<T>);

impl<T> core::ops::Deref for ExternPropProbe<T> {
    type Target = ExternPropFallback<T>;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[inline(always)]
#[must_use]
pub fn extern_prop_probe<T>(_: &T) -> ExternPropProbe<T> {
    ExternPropProbe(ExternPropFallback(core::marker::PhantomData))
}

impl<T: IntoPropValue> ExternPropProbe<T> {
    #[inline(always)]
    #[must_use]
    pub fn into_extern_prop(&self, val: T) -> mires::JsValue {
        val.into_prop_value()
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_direct_prop(&self) -> bool {
        true
    }
}

impl<T> ExternPropFallback<T> {
    #[inline(always)]
    #[must_use]
    pub fn into_extern_prop(&self, val: T) -> mires::JsValue {
        mires::marshal_to_js(&val)
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_direct_prop(&self) -> bool {
        false
    }
}

/// Helper trait allowing `Option<T>` props in `extern_components!` to accept either `T` or
/// `Option<T>` at `rsx!` call sites.
pub trait IntoOptionalProp<T> {
    fn into_optional_prop(self) -> Option<T>;
}

impl<T> IntoOptionalProp<T> for T {
    #[inline(always)]
    fn into_optional_prop(self) -> Option<T> {
        Some(self)
    }
}

impl<T> IntoOptionalProp<T> for Option<T> {
    #[inline(always)]
    fn into_optional_prop(self) -> Option<T> {
        self
    }
}

/// Fallback tier for `rsx!` direct `ref` lowering: converts any [`IntoPropValue`] to
/// `(props.ref, element.ref)` matching React 19's `ref !== undefined ? ref : null` rule.
#[repr(transparent)]
pub struct RefPropFallback<T>(core::marker::PhantomData<fn() -> T>);

/// 2-tier Deref-chain probe for `rsx!` single-`ref` intrinsic elements: [`crate::hooks::NodeRef`]
/// is always a React ref object (`{ current: ... }`, never `undefined`) so `(raw, raw)` stays
/// branchless and render-invariant, while general `IntoPropValue` (including `Option<NodeRef>` and
/// `JsValue`) falls back to checking `is_undefined()`.
#[repr(transparent)]
pub struct RefPropProbe<T>(RefPropFallback<T>);

impl<T> core::ops::Deref for RefPropProbe<T> {
    type Target = RefPropFallback<T>;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[inline(always)]
#[must_use]
pub fn ref_prop_probe<T>(_: &T) -> RefPropProbe<T> {
    RefPropProbe(RefPropFallback(core::marker::PhantomData))
}

impl<T> RefPropProbe<crate::hooks::NodeRef<T>> {
    #[inline(always)]
    #[must_use]
    pub fn into_ref_pair(&self, val: crate::hooks::NodeRef<T>) -> (mires::JsValue, mires::JsValue) {
        let raw = val.as_value();
        (raw, raw)
    }
}

impl<T: IntoPropValue> RefPropFallback<T> {
    #[inline(always)]
    #[must_use]
    pub fn into_ref_pair(&self, val: T) -> (mires::JsValue, mires::JsValue) {
        let raw = val.into_prop_value();
        let el_ref = if raw.is_undefined() {
            mires::JsValue::null()
        } else {
            raw
        };
        (raw, el_ref)
    }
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
    jsx_impl::jsx_tag(tag, props)
}

/// Creates a keyed React element for an intrinsic tag.
#[inline(always)]
#[must_use]
pub fn jsx_tag_keyed(tag: &str, props: mires::JsObject, key: mires::JsValue) -> Element {
    jsx_impl::jsx_tag_keyed(tag, props, key)
}

/// Creates an unkeyed multi-child React element for an intrinsic tag.
#[inline(always)]
#[must_use]
pub fn jsxs_tag_unkeyed(tag: &str, props: mires::JsObject) -> Element {
    jsx_impl::jsxs_tag(tag, props)
}

/// Creates a keyed multi-child React element for an intrinsic tag.
#[inline(always)]
#[must_use]
pub fn jsxs_tag_keyed(tag: &str, props: mires::JsObject, key: mires::JsValue) -> Element {
    jsx_impl::jsxs_tag_keyed(tag, props, key)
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

/// Creates an unkeyed single-ref non-spread intrinsic element (direct React 19 literal in release
/// `mires` builds, `react/jsx-runtime`'s `jsx` in debug/native builds).
#[inline(always)]
#[must_use]
pub fn jsx_tag_with_ref_direct_unkeyed(
    tag: &str,
    props: mires::JsObject,
    el_ref: mires::JsValue,
) -> Element {
    jsx_impl::jsx_tag_with_ref_direct(tag, props, el_ref)
}

/// Creates a keyed single-ref non-spread intrinsic element (direct React 19 literal in release
/// `mires` builds, `react/jsx-runtime`'s `jsx` in debug/native builds).
#[inline(always)]
#[must_use]
pub fn jsx_tag_with_ref_direct_keyed(
    tag: &str,
    props: mires::JsObject,
    key: mires::JsValue,
    el_ref: mires::JsValue,
) -> Element {
    jsx_impl::jsx_tag_with_ref_direct_keyed(tag, props, key, el_ref)
}

/// Creates an unkeyed multi-child single-ref non-spread intrinsic element.
#[inline(always)]
#[must_use]
pub fn jsxs_tag_with_ref_direct_unkeyed(
    tag: &str,
    props: mires::JsObject,
    el_ref: mires::JsValue,
) -> Element {
    jsx_impl::jsxs_tag_with_ref_direct(tag, props, el_ref)
}

/// Creates a keyed multi-child single-ref non-spread intrinsic element.
#[inline(always)]
#[must_use]
pub fn jsxs_tag_with_ref_direct_keyed(
    tag: &str,
    props: mires::JsObject,
    key: mires::JsValue,
    el_ref: mires::JsValue,
) -> Element {
    jsx_impl::jsxs_tag_with_ref_direct_keyed(tag, props, key, el_ref)
}

/// Creates an unkeyed React element for an arbitrary dynamic element type (e.g. Context provider).
#[inline(always)]
#[must_use]
pub fn jsx_type_unkeyed(element_type: mires::JsValue, props: mires::JsObject) -> Element {
    jsx_impl::jsx_type(element_type, props)
}

/// Creates a keyed React element for an arbitrary dynamic element type.
#[inline(always)]
#[must_use]
pub fn jsx_type_keyed(
    element_type: mires::JsValue,
    props: mires::JsObject,
    key: mires::JsValue,
) -> Element {
    jsx_impl::jsx_type_keyed(element_type, props, key)
}

/// Creates an unkeyed React element for an arbitrary dynamic element type while preserving
/// `props.ref` onto `element.ref` in release builds for React 18 / 19 compatibility.
#[inline(always)]
#[must_use]
pub fn jsx_type_with_ref_unkeyed(element_type: mires::JsValue, props: mires::JsObject) -> Element {
    jsx_impl::jsx_type_with_ref(element_type, props)
}

/// Creates a keyed React element for an arbitrary dynamic element type while preserving
/// `props.ref` onto `element.ref` in release builds for React 18 / 19 compatibility.
#[inline(always)]
#[must_use]
pub fn jsx_type_with_ref_keyed(
    element_type: mires::JsValue,
    props: mires::JsObject,
    key: mires::JsValue,
) -> Element {
    jsx_impl::jsx_type_with_ref_keyed(element_type, props, key)
}

/// Creates an unkeyed multi-child React element for an arbitrary dynamic element type (`jsxs`),
/// marking static sibling children as validated in React dev mode.
#[inline(always)]
#[must_use]
pub fn jsxs_type_unkeyed(element_type: mires::JsValue, props: mires::JsObject) -> Element {
    jsx_impl::jsxs_type(element_type, props)
}

/// Creates a keyed multi-child React element for an arbitrary dynamic element type (`jsxs`).
#[inline(always)]
#[must_use]
pub fn jsxs_type_keyed(
    element_type: mires::JsValue,
    props: mires::JsObject,
    key: mires::JsValue,
) -> Element {
    jsx_impl::jsxs_type_keyed(element_type, props, key)
}

/// Creates an unkeyed React `Fragment` element.
#[inline(always)]
#[must_use]
pub fn jsx_fragment_unkeyed(props: mires::JsObject) -> Element {
    jsx_impl::jsx_type(jsx_impl::fragment_type(), props)
}

/// Creates a keyed React `Fragment` element.
#[inline(always)]
#[must_use]
pub fn jsx_fragment_keyed(props: mires::JsObject, key: mires::JsValue) -> Element {
    jsx_impl::jsx_type_keyed(jsx_impl::fragment_type(), props, key)
}

/// Creates an unkeyed multi-child React `Fragment` element.
#[inline(always)]
#[must_use]
pub fn jsxs_fragment_unkeyed(props: mires::JsObject) -> Element {
    jsx_impl::jsxs_type(jsx_impl::fragment_type(), props)
}

/// Creates a keyed multi-child React `Fragment` element.
#[inline(always)]
#[must_use]
pub fn jsxs_fragment_keyed(props: mires::JsObject, key: mires::JsValue) -> Element {
    jsx_impl::jsxs_type_keyed(jsx_impl::fragment_type(), props, key)
}

/// Creates an unkeyed React element for a typed [`Component`].
#[inline(always)]
#[must_use]
pub fn jsx_component_unkeyed<P>(comp: Component<P>, props: mires::JsObject) -> Element {
    jsx_impl::jsx_type(comp.as_value(), props)
}

/// Creates a keyed React element for a typed [`Component`].
#[inline(always)]
#[must_use]
pub fn jsx_component_keyed<P>(
    comp: Component<P>,
    props: mires::JsObject,
    key: mires::JsValue,
) -> Element {
    jsx_impl::jsx_type_keyed(comp.as_value(), props, key)
}

/// Creates an unkeyed React element for a typed [`Component`] with hoisted [`RestProps`],
/// preserving `props.ref` onto `element.ref` in release builds for React 18 / 19 compatibility.
#[inline(always)]
#[must_use]
pub fn jsx_component_with_ref_unkeyed<P>(comp: Component<P>, props: mires::JsObject) -> Element {
    jsx_impl::jsx_type_with_ref(comp.as_value(), props)
}

/// Creates a keyed React element for a typed [`Component`] with hoisted [`RestProps`],
/// preserving `props.ref` onto `element.ref` in release builds for React 18 / 19 compatibility.
#[inline(always)]
#[must_use]
pub fn jsx_component_with_ref_keyed<P>(
    comp: Component<P>,
    props: mires::JsObject,
    key: mires::JsValue,
) -> Element {
    jsx_impl::jsx_type_with_ref_keyed(comp.as_value(), props, key)
}

/// Creates an unkeyed multi-child React element for a typed [`Component`].
#[inline(always)]
#[must_use]
pub fn jsxs_component_unkeyed<P>(comp: Component<P>, props: mires::JsObject) -> Element {
    jsx_impl::jsxs_type(comp.as_value(), props)
}

/// Creates a keyed multi-child React element for a typed [`Component`].
#[inline(always)]
#[must_use]
pub fn jsxs_component_keyed<P>(
    comp: Component<P>,
    props: mires::JsObject,
    key: mires::JsValue,
) -> Element {
    jsx_impl::jsxs_type_keyed(comp.as_value(), props, key)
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

/// Packs Rust component props directly into `{ __p: props }` (or `{}` for ZST) without `HostBox`
/// or `Expr::Raw`.
#[inline(always)]
#[must_use]
pub fn pack_rust_props<P: 'static>(props: P) -> mires::JsObject {
    if core::mem::size_of::<P>() == 0 {
        core::mem::forget(props);
        mires::js_obj0()
    } else {
        mires::js_obj1("__p", mires::opaque_into_js(props))
    }
}

/// Companion builder conversion used by `rsx!` for string-literal component attributes (`prop="..."`)
/// so real prop names appear directly in rustc diagnostics instead of internal `__mires_lit_*`
/// helper names.
#[doc(hidden)]
pub trait IntoLitBuilder: Sized {
    type LitBuilder;
    fn into_lit_builder(self) -> Self::LitBuilder;
}

/// Wraps a component props builder in its string-literal setter view.
#[doc(hidden)]
#[inline(always)]
#[must_use]
pub fn into_lit_builder<B: IntoLitBuilder>(builder: B) -> B::LitBuilder {
    builder.into_lit_builder()
}

/// Companion builder conversion used by `rsx!` for 1-argument closure component attributes
/// (`prop={move |x| ...}`) so Rust infers closure parameter types directly from `Fn(T) + 'static`
/// without requiring type annotations.
#[doc(hidden)]
pub trait IntoClosureBuilder: Sized {
    type ClosureBuilder;
    fn into_closure_builder(self) -> Self::ClosureBuilder;
}

/// Wraps a component props builder in its 1-argument closure setter view.
#[doc(hidden)]
#[inline(always)]
#[must_use]
pub fn into_closure_builder<B: IntoClosureBuilder>(builder: B) -> B::ClosureBuilder {
    builder.into_closure_builder()
}

/// Fallback tier (Tier 2) for static string-literal `children` conversion: converts `&'static str`
/// directly via `From<&'static str>` (e.g. `Cow<'static, str>`, `JsString`, `Box<str>`, `Arc<str>`,
/// `String`, `&'static str`), passing the raw unescaped literal in compiled SSR so string-typed
/// children are never double-escaped.
#[repr(transparent)]
pub struct LitChildStrFallback<T>(core::marker::PhantomData<fn() -> T>);

impl<T> LitChildStrFallback<T> {
    /// Zero-sized probe value.
    pub const NEW: Self = Self(core::marker::PhantomData);
}

/// 2-tier Deref-chain probe for static string-literal `children` conversion on `#[component]`
/// `#[prop(into)] children: T` and [`ReactNode`] builders:
///
/// - **Tier 1** (inherent on `LitChildProbe<T>`): `T: From<ReactNode>` — wraps via
///   [`ReactNode::text`] in VDOM and compile-time HTML-escaped `ssr_html_node(ssr_html_from_str)`
///   in compiled SSR.
/// - **Tier 2** (`Deref` to [`LitChildStrFallback<T>`]): `T: From<&'static str>` — converts the
///   raw unescaped literal via `T::from(raw)` in both VDOM and compiled SSR.
///
/// Types implementing both `From<ReactNode>` and `From<&'static str>` (such as [`ReactNode`]
/// itself) deterministically resolve to Tier 1 so compiled SSR keeps compile-time HTML escaping.
///
/// Types implementing neither `From<ReactNode>` nor `From<&'static str>` fail closed at compile
/// time when given a string-literal child:
///
/// ```compile_fail
/// use mires_react::prelude::*;
///
/// #[derive(Clone)]
/// struct IntOnly(i32);
///
/// impl From<i32> for IntOnly {
///     fn from(n: i32) -> Self {
///         Self(n)
///     }
/// }
///
/// #[component]
/// fn IntOnlyWrap(#[prop(into)] children: IntOnly) -> Element {
///     rsx! { <span>{children.0}</span> }
/// }
///
/// fn bad() -> Element {
///     rsx! { <IntOnlyWrap>"not an int"</IntOnlyWrap> }
/// }
/// ```
#[repr(transparent)]
pub struct LitChildProbe<T>(LitChildStrFallback<T>);

impl<T> LitChildProbe<T> {
    /// Zero-sized probe value.
    pub const NEW: Self = Self(LitChildStrFallback::NEW);
}

impl<T> core::ops::Deref for LitChildProbe<T> {
    type Target = LitChildStrFallback<T>;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T: From<ReactNode>> LitChildProbe<T> {
    #[inline(always)]
    #[must_use]
    pub fn into_lit_child(&self, raw: &'static str) -> T {
        T::from(ReactNode::text(raw))
    }

    #[cfg(feature = "ssr")]
    #[inline(always)]
    #[must_use]
    pub fn into_ssr_lit_child(&self, _raw: &'static str, escaped_html: &'static str) -> T {
        T::from(crate::ssr::ssr_html_node(crate::ssr::ssr_html_from_str(
            escaped_html,
        )))
    }

    #[inline(always)]
    #[must_use]
    pub const fn uses_react_node_tier(&self) -> bool {
        true
    }
}

impl<T: From<&'static str>> LitChildStrFallback<T> {
    #[inline(always)]
    #[must_use]
    pub fn into_lit_child(&self, raw: &'static str) -> T {
        T::from(raw)
    }

    #[cfg(feature = "ssr")]
    #[inline(always)]
    #[must_use]
    pub fn into_ssr_lit_child(&self, raw: &'static str, _escaped_html: &'static str) -> T {
        T::from(raw)
    }

    #[inline(always)]
    #[must_use]
    pub const fn uses_react_node_tier(&self) -> bool {
        false
    }
}

/// Packs declared Rust component props alongside hoisted [`RestProps`] onto the top-level React
/// element props object so Radix `Slot` (`asChild`) and `React.cloneElement` can inspect and merge
/// caller HTML/event/ref props natively while preserving `__p`.
///
/// - Fast path when `rest` is `None`: allocates `{ __p: props }` (or `{}` for ZST).
/// - When `rest` is `Some`: allocates `{ __p: props }` (or `{}` for ZST) once and copies own
///   enumerable properties in a single pass without allocating a key array, skipping `"__proto__"`
///   and `"__p"`.
#[inline(always)]
#[must_use]
pub fn pack_rust_props_with_rest<P: 'static>(props: P, rest: Option<RestProps>) -> mires::JsObject {
    match rest {
        None => pack_rust_props(props),
        Some(rest) => pack_rust_props_with_rest_some(props, rest),
    }
}

/// Packs declared Rust component props alongside a present [`RestProps`] bag in a single pass
/// (1 object allocation, 0 array allocations, skipping `"__proto__"` and `"__p"`).
#[inline]
#[must_use]
pub fn pack_rust_props_with_rest_some<P: 'static>(props: P, rest: RestProps) -> mires::JsObject {
    let out = pack_rust_props(props);
    #[cfg(mires)]
    {
        let raw = rest.as_value();
        if !raw.is_null() && !raw.is_undefined() && raw.is_object() {
            js_call2_val(
                copy_own_props_skip_p_fn(),
                mires::JsValue::undefined(),
                out.as_value(),
                raw,
            );
        }
    }
    #[cfg(not(mires))]
    {
        let _ = rest;
    }
    out
}

#[cfg(all(mires, debug_assertions))]
#[cold]
#[inline(never)]
fn warn_dropped_props_dev_impl(raw: mires::JsValue, component: &'static str) {
    if raw.is_null() || raw.is_undefined() || !raw.is_object() {
        return;
    }
    let warn_fn = mires::js_once(|| {
        mires::js!(
            r#"(() => {
  const seen = new Set();
  return (raw, name) => {
    const keys = Object.keys(raw);
    if (keys.length === 0 || (keys.length === 1 && keys[0] === "__p")) return;
    const extra = [];
    for (let i = 0; i < keys.length; i++) {
      if (keys[i] !== "__p") extra.push(keys[i]);
    }
    if (extra.length === 0) return;
    extra.sort();
    const joined = extra.join(", ");
    const dedupeKey = name + "\0" + joined;
    if (seen.has(dedupeKey)) return;
    seen.add(dedupeKey);
    if (typeof console !== "undefined" && typeof console.warn === "function") {
      console.warn(
        "[mires-react] Component <" + name + " /> received unexpected props (" + joined + ") that will be dropped (for example from Radix `asChild` or `React.cloneElement`). Add a `#[props(html)] rest: RestProps` or `#[prop(rest)] rest: RestProps` parameter and spread `{...rest}` onto the inner element to forward them."
      );
    }
  };
})()"#
        )
    });
    js_call2_str(warn_fn, mires::JsValue::undefined(), raw, component);
}

/// Dev-mode guard for non-[`RestProps`] components: warns once per `(component, dropped_keys)`
/// when `raw` carries own enumerable properties other than `"__p"` (e.g. props injected by Radix
/// `asChild` or `React.cloneElement` that would otherwise be silently dropped).
///
/// Compiles to a zero-cost no-op outside `#[cfg(all(mires, debug_assertions))]`.
#[inline(always)]
pub fn warn_dropped_props_dev(raw: mires::JsValue, component: &'static str) {
    #[cfg(all(mires, debug_assertions))]
    warn_dropped_props_dev_impl(raw, component);
    #[cfg(not(all(mires, debug_assertions)))]
    let _ = (raw, component);
}

/// Unpacks declared Rust component props from `{ __p: props }` without checking for extra keys on
/// `raw` (used by [`RestProps`] components where top-level keys are forwarded via
/// [`extract_rest_props`]).
#[inline(always)]
pub fn unpack_rust_props_declared<P: 'static, R>(
    raw: mires::JsValue,
    f: impl FnOnce(&P) -> R,
) -> R {
    let val: core::mem::ManuallyDrop<P> = if core::mem::size_of::<P>() == 0 {
        mires::opaque_from_js(mires::JsValue::undefined())
    } else {
        mires::opaque_from_js(mires::js_prop_get(raw, "__p"))
    };
    f(&val)
}

/// Unpacks Rust component props from `{ __p: props }` and borrows them immutably for the duration
/// of `f` without `HostBox` or `Expr::Raw`, warning in debug `mires` builds if unexpected extra
/// props are present on `raw`.
#[inline(always)]
pub fn unpack_rust_props<P: 'static, R>(
    raw: mires::JsValue,
    component: &'static str,
    f: impl FnOnce(&P) -> R,
) -> R {
    warn_dropped_props_dev(raw, component);
    unpack_rust_props_declared(raw, f)
}

/// Attaches `displayName` and registers a React component function with React Fast Refresh when
/// a Fast Refresh hook is present on `globalThis`.
///
/// `_dom_eligible` is a compile-time linker marker (`true` for default auto components, `false`
/// for `#[component(render = "react")]` opt-outs).
#[must_use]
#[inline(never)]
fn register_component_raw(
    func: mires::JsValue,
    name: &str,
    refresh_id: &str,
    _dom_eligible: bool,
) -> mires::JsValue {
    mires::js!(
        r#"((fn, name, id) => {
  fn.displayName = name;
  if (typeof globalThis.__miresRefreshRegister === "function") {
    globalThis.__miresRefreshRegister(fn, id);
  } else if (typeof globalThis.$RefreshReg$ === "function") {
    globalThis.$RefreshReg$(fn, id);
  }
  return fn;
})(#{func}, #{name}, #{refresh_id})"#
    )
}

#[must_use]
pub fn register_component<P>(
    func: mires::JsFn<(mires::JsValue,), Element>,
    name: &str,
    refresh_id: &str,
) -> Component<P> {
    Component::<P>::from_value(register_component_raw(
        func.as_value(),
        name,
        refresh_id,
        true,
    ))
}

/// Like [`register_component`], opting the component out of Direct-DOM child reconciliation
/// (`#[component(render = "react")]`) while keeping full linker SSA memoization.
#[must_use]
pub fn register_component_react<P>(
    func: mires::JsFn<(mires::JsValue,), Element>,
    name: &str,
    refresh_id: &str,
) -> Component<P> {
    Component::<P>::from_value(register_component_raw(
        func.as_value(),
        name,
        refresh_id,
        false,
    ))
}

/// Like [`register_component`], also registering the compiled direct-to-HTML SSR renderer in
/// the module `WeakMap` registry invoked by `mires_react::server::render_to_string`.
#[cfg(feature = "ssr")]
#[must_use]
pub fn register_component_with_ssr<P>(
    func: mires::JsFn<(mires::JsValue,), Element>,
    ssr_func: mires::JsFn<(mires::JsValue,), mires::JsValue>,
    name: &str,
    refresh_id: &str,
) -> Component<P> {
    let comp = register_component(func, name, refresh_id);
    crate::ssr::register_ssr_renderer(comp.as_value(), ssr_func.as_value());
    comp
}

/// Like [`register_component_with_ssr`], opting the component out of Direct-DOM child
/// reconciliation (`#[component(render = "react")]`).
#[cfg(feature = "ssr")]
#[must_use]
pub fn register_component_react_with_ssr<P>(
    func: mires::JsFn<(mires::JsValue,), Element>,
    ssr_func: mires::JsFn<(mires::JsValue,), mires::JsValue>,
    name: &str,
    refresh_id: &str,
) -> Component<P> {
    let comp = register_component_react(func, name, refresh_id);
    crate::ssr::register_ssr_renderer(comp.as_value(), ssr_func.as_value());
    comp
}

/// Registers a React Fast Refresh hook signature on a component handle during debug builds so
/// hook edits reset component state cleanly instead of crashing with a hook-order mismatch.
#[inline(always)]
#[must_use]
pub fn register_component_sig<P>(comp: Component<P>, sig: &str) -> Component<P> {
    #[cfg(all(mires, debug_assertions))]
    {
        let func = comp.as_value();
        mires::js!(
            r#"((fn, sig) => {
  if (sig && typeof globalThis.__miresRefreshSig === "function") {
    globalThis.__miresRefreshSig(fn, sig);
  }
})(#{func}, #{sig})"#
        );
    }
    #[cfg(not(all(mires, debug_assertions)))]
    {
        let _ = sig;
    }
    comp
}

/// Retains a static hook-signature marker string in debug ESM output so `unplugin-mires`'s Fast
/// Refresh wrapper can attach `$RefreshSig$` to exported Rust components at module eval time.
#[inline(always)]
pub fn mark_hook_sig(marker: &str) {
    #[cfg(all(mires, debug_assertions))]
    {
        let _ = mires::js!(r#"(void #{marker})"#);
    }
    #[cfg(not(all(mires, debug_assertions)))]
    {
        let _ = marker;
    }
}

#[cfg(all(not(mires), test))]
mod tests {
    use super::*;

    #[test]
    fn named_export_prop_helpers_type_check_on_host() {
        fn check_types(raw: mires::JsValue, comp: Component<i32>) {
            assert_props_object_named(raw, "GreetingCard");
            let _: i32 = export_decode_prop_named::<i32>(raw, "GreetingCard", "count");
            warn_dropped_props_dev(raw, "GreetingCard");
            let packed = pack_rust_props_with_rest(1_i32, Some(RestProps::new()));
            let packed_some = pack_rust_props_with_rest_some(1_i32, RestProps::new());
            let _ = jsx_component_with_ref_unkeyed(comp, packed);
            let _ = jsx_component_with_ref_keyed(comp, packed_some, raw);
            let _ = jsx_type_with_ref_unkeyed(raw, packed);
            let _ = jsx_type_with_ref_keyed(raw, packed, raw);
            let _: i32 = unpack_rust_props_declared::<i32, i32>(raw, |v| *v);
            let _: i32 = unpack_rust_props::<i32, i32>(raw, "GreetingCard", |v| *v);
        }
        let _keep: fn(mires::JsValue, Component<i32>) = check_types;
        warn_dropped_props_dev(mires::HostHandle::__host_stub(0).as_value(), "GreetingCard");
    }
}
