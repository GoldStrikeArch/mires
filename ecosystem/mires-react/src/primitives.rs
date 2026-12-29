//! Built-in React 19 boundary components ([`Suspense`] and [`ErrorBoundary`]) directly usable
//! inside `rsx!` as `<Suspense fallback={...}>...</Suspense>` and
//! `<ErrorBoundary fallback={...}>...</ErrorBoundary>`.

use mires::{js_bindings, JsFn, JsValue};

use crate::element::{Element, IntoReactNode, ReactNode};
use crate::events::Callback;

js_bindings! {
    module = "react";

    #[js(get = "Suspense")]
    fn raw_suspense() -> JsValue;

    #[js(get = "Component")]
    fn raw_react_component_base() -> JsValue;
}

/// Renders a React 19 `<Suspense>` boundary functionally.
#[must_use]
pub fn suspense(fallback: impl IntoReactNode, children: impl IntoReactNode) -> Element {
    let props = mires::js_obj2(
        "fallback",
        fallback.into_react_node().as_value(),
        "children",
        children.into_react_node().as_value(),
    );
    crate::__private::jsx_type_unkeyed(raw_suspense(), props)
}

/// Built-in React 19 `<Suspense>` component usable directly inside `rsx!`:
///
/// ```no_run
/// use mires_react::prelude::*;
///
/// fn page(child: Element) -> Element {
///     rsx! {
///         <Suspense fallback={rsx! { <p>"Loading..."</p> }}>
///             {child}
///         </Suspense>
///     }
/// }
/// ```
pub struct Suspense;

#[doc(hidden)]
pub struct SuspensePropsBuilder {
    fallback: Option<ReactNode>,
    children: Option<ReactNode>,
}

impl SuspensePropsBuilder {
    #[must_use]
    pub fn fallback(mut self, value: impl IntoReactNode) -> Self {
        self.fallback = Some(value.into_react_node());
        self
    }

    #[must_use]
    pub fn children(mut self, value: impl IntoReactNode) -> Self {
        self.children = Some(value.into_react_node());
        self
    }

    #[doc(hidden)]
    #[inline(always)]
    #[must_use]
    pub fn __mires_lit_children_probe(&self) -> crate::__private::LitChildProbe<ReactNode> {
        crate::__private::LitChildProbe::NEW
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_lit_children(self, value: ReactNode) -> Self {
        self.children(value)
    }

    #[must_use]
    pub fn build(self) -> (ReactNode, ReactNode) {
        (
            self.fallback.unwrap_or_else(ReactNode::empty),
            self.children.unwrap_or_else(ReactNode::empty),
        )
    }
}

#[doc(hidden)]
#[repr(transparent)]
pub struct SuspensePropsLitBuilder(SuspensePropsBuilder);

impl crate::__private::IntoLitBuilder for SuspensePropsBuilder {
    type LitBuilder = SuspensePropsLitBuilder;

    #[inline(always)]
    fn into_lit_builder(self) -> Self::LitBuilder {
        SuspensePropsLitBuilder(self)
    }
}

impl SuspensePropsLitBuilder {
    #[inline(always)]
    #[must_use]
    pub fn fallback(self, value: impl IntoReactNode) -> SuspensePropsBuilder {
        self.0.fallback(value)
    }

    #[inline(always)]
    #[must_use]
    pub fn children(self, value: impl IntoReactNode) -> SuspensePropsBuilder {
        self.0.children(value)
    }
}

#[doc(hidden)]
#[repr(transparent)]
pub struct SuspensePropsClosureBuilder(SuspensePropsBuilder);

impl crate::__private::IntoClosureBuilder for SuspensePropsBuilder {
    type ClosureBuilder = SuspensePropsClosureBuilder;

    #[inline(always)]
    fn into_closure_builder(self) -> Self::ClosureBuilder {
        SuspensePropsClosureBuilder(self)
    }
}

impl SuspensePropsClosureBuilder {
    #[inline(always)]
    #[must_use]
    pub fn fallback(self, value: impl IntoReactNode) -> SuspensePropsBuilder {
        self.0.fallback(value)
    }

    #[inline(always)]
    #[must_use]
    pub fn children(self, value: impl IntoReactNode) -> SuspensePropsBuilder {
        self.0.children(value)
    }
}

#[doc(hidden)]
#[repr(transparent)]
pub struct SuspensePropsClosure0Builder(SuspensePropsBuilder);

impl crate::__private::IntoClosure0Builder for SuspensePropsBuilder {
    type Closure0Builder = SuspensePropsClosure0Builder;

    #[inline(always)]
    fn into_closure0_builder(self) -> Self::Closure0Builder {
        SuspensePropsClosure0Builder(self)
    }
}

impl SuspensePropsClosure0Builder {
    #[inline(always)]
    #[must_use]
    pub fn fallback(self, value: impl IntoReactNode) -> SuspensePropsBuilder {
        self.0.fallback(value)
    }

    #[inline(always)]
    #[must_use]
    pub fn children(self, value: impl IntoReactNode) -> SuspensePropsBuilder {
        self.0.children(value)
    }
}

impl Suspense {
    #[doc(hidden)]
    #[must_use]
    pub fn __mires_props_builder() -> SuspensePropsBuilder {
        SuspensePropsBuilder {
            fallback: None,
            children: None,
        }
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render_unkeyed((fallback, children): (ReactNode, ReactNode)) -> Element {
        let props = mires::js_obj2(
            "fallback",
            fallback.as_value(),
            "children",
            children.as_value(),
        );
        crate::__private::jsx_type_unkeyed(raw_suspense(), props)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render_keyed(
        (fallback, children): (ReactNode, ReactNode),
        key: JsValue,
    ) -> Element {
        let props = mires::js_obj2(
            "fallback",
            fallback.as_value(),
            "children",
            children.as_value(),
        );
        crate::__private::jsx_type_keyed(raw_suspense(), props, key)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render_boundary_unkeyed(props: (ReactNode, ReactNode)) -> Element {
        Self::__mires_render_unkeyed(props)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render_boundary_keyed(props: (ReactNode, ReactNode), key: JsValue) -> Element {
        Self::__mires_render_keyed(props, key)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render_many_unkeyed((fallback, children): (ReactNode, ReactNode)) -> Element {
        let props = mires::js_obj2(
            "fallback",
            fallback.as_value(),
            "children",
            children.as_value(),
        );
        crate::__private::jsxs_type_unkeyed(raw_suspense(), props)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render_many_keyed(
        (fallback, children): (ReactNode, ReactNode),
        key: JsValue,
    ) -> Element {
        let props = mires::js_obj2(
            "fallback",
            fallback.as_value(),
            "children",
            children.as_value(),
        );
        crate::__private::jsxs_type_keyed(raw_suspense(), props, key)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render_boundary_many_unkeyed(props: (ReactNode, ReactNode)) -> Element {
        Self::__mires_render_many_unkeyed(props)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render_boundary_many_keyed(
        props: (ReactNode, ReactNode),
        key: JsValue,
    ) -> Element {
        Self::__mires_render_many_keyed(props, key)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render(props: (ReactNode, ReactNode), key: Option<JsValue>) -> Element {
        match key {
            Some(k) => Self::__mires_render_keyed(props, k),
            None => Self::__mires_render_unkeyed(props),
        }
    }

    #[cfg(feature = "ssr")]
    #[doc(hidden)]
    pub fn __mires_ssr_render(_props: (ReactNode, ReactNode)) -> crate::__private::SsrHtml {
        crate::__private::ssr_bailout()
    }
}

/// Converts a static fallback [`Element`]/[`ReactNode`] or an error-receiving closure
/// `Fn(JsValue) -> Element` into the `fallback` prop accepted by [`ErrorBoundary`].
pub trait IntoErrorFallback {
    #[doc(hidden)]
    fn into_error_fallback(self) -> JsValue;
}

impl IntoErrorFallback for Element {
    fn into_error_fallback(self) -> JsValue {
        self.as_value()
    }
}

impl IntoErrorFallback for ReactNode {
    fn into_error_fallback(self) -> JsValue {
        self.as_value()
    }
}

impl<F: Fn(JsValue) -> Element + 'static> IntoErrorFallback for F {
    fn into_error_fallback(self) -> JsValue {
        JsFn::new(move |err: JsValue| self(err).as_value()).as_value()
    }
}

fn error_boundary_class() -> JsValue {
    mires::js_once(|| {
        let base = raw_react_component_base();
        mires::js!(
            r#"((Base) => {
  class MiresErrorBoundary extends Base {
    constructor(props) {
      super(props);
      this.state = { hasError: false, error: null, prevResetKey: props.resetKey };
    }
    static getDerivedStateFromError(error) {
      return { hasError: true, error };
    }
    static getDerivedStateFromProps(props, state) {
      if (state.hasError && !Object.is(props.resetKey, state.prevResetKey)) {
        return { hasError: false, error: null, prevResetKey: props.resetKey };
      }
      if (!Object.is(props.resetKey, state.prevResetKey)) {
        return { prevResetKey: props.resetKey };
      }
      return null;
    }
    componentDidCatch(error, info) {
      if (typeof this.props.onError === "function") {
        this.props.onError(error, info);
      }
    }
    render() {
      if (this.state.hasError) {
        const fb = this.props.fallback;
        return typeof fb === "function" ? fb(this.state.error) : (fb ?? null);
      }
      return this.props.children ?? null;
    }
  }
  return MiresErrorBoundary;
})(#{base})"#
        )
    })
}

/// Built-in React error boundary component usable directly inside `rsx!`:
///
/// ```no_run
/// use mires_react::prelude::*;
///
/// fn guarded(child: Element) -> Element {
///     rsx! {
///         <ErrorBoundary fallback={rsx! { <p>"Something went wrong."</p> }}>
///             {child}
///         </ErrorBoundary>
///     }
/// }
/// ```
pub struct ErrorBoundary;

#[doc(hidden)]
pub struct ErrorBoundaryProps {
    fallback: JsValue,
    on_error: Option<Callback<JsValue>>,
    reset_key: JsValue,
    children: ReactNode,
}

#[doc(hidden)]
pub struct ErrorBoundaryPropsBuilder {
    fallback: Option<JsValue>,
    on_error: Option<Callback<JsValue>>,
    reset_key: Option<JsValue>,
    children: Option<ReactNode>,
}

impl ErrorBoundaryPropsBuilder {
    #[must_use]
    pub fn fallback(mut self, value: impl IntoErrorFallback) -> Self {
        self.fallback = Some(value.into_error_fallback());
        self
    }

    #[must_use]
    pub fn on_error<M>(
        mut self,
        value: impl crate::events::IntoOptionalCallback<Callback<JsValue>, M>,
    ) -> Self {
        self.on_error = value.into_optional_callback();
        self
    }

    #[must_use]
    pub fn reset_key(mut self, value: impl crate::element::IntoPropValue) -> Self {
        self.reset_key = Some(value.into_prop_value());
        self
    }

    #[must_use]
    pub fn children(mut self, value: impl IntoReactNode) -> Self {
        self.children = Some(value.into_react_node());
        self
    }

    #[doc(hidden)]
    #[inline(always)]
    #[must_use]
    pub fn __mires_lit_children_probe(&self) -> crate::__private::LitChildProbe<ReactNode> {
        crate::__private::LitChildProbe::NEW
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_lit_children(self, value: ReactNode) -> Self {
        self.children(value)
    }

    #[must_use]
    pub fn build(self) -> ErrorBoundaryProps {
        ErrorBoundaryProps {
            fallback: self.fallback.unwrap_or_else(JsValue::null),
            on_error: self.on_error,
            reset_key: self.reset_key.unwrap_or_else(JsValue::undefined),
            children: self.children.unwrap_or_else(ReactNode::empty),
        }
    }
}

#[doc(hidden)]
#[repr(transparent)]
pub struct ErrorBoundaryPropsLitBuilder(ErrorBoundaryPropsBuilder);

impl crate::__private::IntoLitBuilder for ErrorBoundaryPropsBuilder {
    type LitBuilder = ErrorBoundaryPropsLitBuilder;

    #[inline(always)]
    fn into_lit_builder(self) -> Self::LitBuilder {
        ErrorBoundaryPropsLitBuilder(self)
    }
}

impl ErrorBoundaryPropsLitBuilder {
    #[inline(always)]
    #[must_use]
    pub fn fallback(self, value: impl IntoErrorFallback) -> ErrorBoundaryPropsBuilder {
        self.0.fallback(value)
    }

    #[inline(always)]
    #[must_use]
    pub fn on_error<M>(
        self,
        value: impl crate::events::IntoOptionalCallback<Callback<JsValue>, M>,
    ) -> ErrorBoundaryPropsBuilder {
        self.0.on_error(value)
    }

    #[inline(always)]
    #[must_use]
    pub fn reset_key(self, value: impl crate::element::IntoPropValue) -> ErrorBoundaryPropsBuilder {
        self.0.reset_key(value)
    }

    #[inline(always)]
    #[must_use]
    pub fn children(self, value: impl IntoReactNode) -> ErrorBoundaryPropsBuilder {
        self.0.children(value)
    }
}

#[doc(hidden)]
#[repr(transparent)]
pub struct ErrorBoundaryPropsClosureBuilder(ErrorBoundaryPropsBuilder);

impl crate::__private::IntoClosureBuilder for ErrorBoundaryPropsBuilder {
    type ClosureBuilder = ErrorBoundaryPropsClosureBuilder;

    #[inline(always)]
    fn into_closure_builder(self) -> Self::ClosureBuilder {
        ErrorBoundaryPropsClosureBuilder(self)
    }
}

impl ErrorBoundaryPropsClosureBuilder {
    #[inline(always)]
    #[must_use]
    pub fn fallback<F: Fn(JsValue) -> Element + 'static>(
        self,
        value: F,
    ) -> ErrorBoundaryPropsBuilder {
        self.0.fallback(value)
    }

    #[inline(always)]
    #[must_use]
    pub fn on_error<F: Fn(JsValue) + 'static>(self, value: F) -> ErrorBoundaryPropsBuilder {
        self.0.on_error(Callback::new(value))
    }

    #[inline(always)]
    #[must_use]
    pub fn reset_key(self, value: impl crate::element::IntoPropValue) -> ErrorBoundaryPropsBuilder {
        self.0.reset_key(value)
    }

    #[inline(always)]
    #[must_use]
    pub fn children(self, value: impl IntoReactNode) -> ErrorBoundaryPropsBuilder {
        self.0.children(value)
    }
}

#[doc(hidden)]
#[repr(transparent)]
pub struct ErrorBoundaryPropsClosure0Builder(ErrorBoundaryPropsBuilder);

impl crate::__private::IntoClosure0Builder for ErrorBoundaryPropsBuilder {
    type Closure0Builder = ErrorBoundaryPropsClosure0Builder;

    #[inline(always)]
    fn into_closure0_builder(self) -> Self::Closure0Builder {
        ErrorBoundaryPropsClosure0Builder(self)
    }
}

impl ErrorBoundaryPropsClosure0Builder {
    #[inline(always)]
    #[must_use]
    pub fn fallback(self, value: impl IntoErrorFallback) -> ErrorBoundaryPropsBuilder {
        self.0.fallback(value)
    }

    #[inline(always)]
    #[must_use]
    pub fn on_error<M>(
        self,
        value: impl crate::events::IntoOptionalCallback<Callback<JsValue>, M>,
    ) -> ErrorBoundaryPropsBuilder {
        self.0.on_error(value)
    }

    #[inline(always)]
    #[must_use]
    pub fn reset_key(self, value: impl crate::element::IntoPropValue) -> ErrorBoundaryPropsBuilder {
        self.0.reset_key(value)
    }

    #[inline(always)]
    #[must_use]
    pub fn children(self, value: impl IntoReactNode) -> ErrorBoundaryPropsBuilder {
        self.0.children(value)
    }
}

impl ErrorBoundary {
    #[doc(hidden)]
    #[must_use]
    pub fn __mires_props_builder() -> ErrorBoundaryPropsBuilder {
        ErrorBoundaryPropsBuilder {
            fallback: None,
            on_error: None,
            reset_key: None,
            children: None,
        }
    }

    fn into_js_props(props: ErrorBoundaryProps) -> mires::JsObject {
        let on_error_val = match props.on_error {
            Some(cb) => JsFn::new(move |err: JsValue| cb.emit(err)).as_value(),
            None => JsValue::undefined(),
        };
        mires::js_obj4(
            "fallback",
            props.fallback,
            "onError",
            on_error_val,
            "resetKey",
            props.reset_key,
            "children",
            props.children.as_value(),
        )
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render_unkeyed(props: ErrorBoundaryProps) -> Element {
        crate::__private::jsx_type_unkeyed(error_boundary_class(), Self::into_js_props(props))
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render_keyed(props: ErrorBoundaryProps, key: JsValue) -> Element {
        crate::__private::jsx_type_keyed(error_boundary_class(), Self::into_js_props(props), key)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render_boundary_unkeyed(props: ErrorBoundaryProps) -> Element {
        Self::__mires_render_unkeyed(props)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render_boundary_keyed(props: ErrorBoundaryProps, key: JsValue) -> Element {
        Self::__mires_render_keyed(props, key)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render_many_unkeyed(props: ErrorBoundaryProps) -> Element {
        crate::__private::jsxs_type_unkeyed(error_boundary_class(), Self::into_js_props(props))
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render_many_keyed(props: ErrorBoundaryProps, key: JsValue) -> Element {
        crate::__private::jsxs_type_keyed(error_boundary_class(), Self::into_js_props(props), key)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render_boundary_many_unkeyed(props: ErrorBoundaryProps) -> Element {
        Self::__mires_render_many_unkeyed(props)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render_boundary_many_keyed(props: ErrorBoundaryProps, key: JsValue) -> Element {
        Self::__mires_render_many_keyed(props, key)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __mires_render(props: ErrorBoundaryProps, key: Option<JsValue>) -> Element {
        match key {
            Some(k) => Self::__mires_render_keyed(props, k),
            None => Self::__mires_render_unkeyed(props),
        }
    }

    #[cfg(feature = "ssr")]
    #[doc(hidden)]
    pub fn __mires_ssr_render(_props: ErrorBoundaryProps) -> crate::__private::SsrHtml {
        crate::__private::ssr_bailout()
    }
}
