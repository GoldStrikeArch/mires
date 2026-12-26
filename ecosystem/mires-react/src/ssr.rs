//! Compiled direct-to-HTML SSR runtime support for `mires-react`.
//!
//! When `mires_react::server::render_to_string` receives an [`Element`] whose component function
//! is registered with a compiled SSR renderer, it renders directly to an HTML string without
//! allocating React VDOM objects or entering React's fiber/stream SSR engine. Any unsupported
//! dynamic construct (such as `use_id()` or a foreign JS component) throws an internal bailout
//! sentinel that cleanly falls back to `react-dom/server`'s `renderToString`.

use alloc::string::String;
use alloc::vec::Vec;
#[cfg(mires)]
use core::sync::atomic::{AtomicBool, Ordering};

#[cfg(mires)]
use mires::HostBox;
use mires::{js_bindings, HostHandle, JsArray, JsFn, JsObject, JsString, JsValue};

#[cfg(mires)]
use crate::__private::{
    js_map_delete, js_map_get, js_map_has, js_map_new, js_map_set, js_weakmap_get, js_weakmap_new,
    js_weakmap_set, symbol_for,
};
use crate::element::{Component, Element, NumOrStr, ReactNode};
#[cfg(mires)]
use crate::hooks::State;
use crate::hooks::{Context, JsContext, NodeRef};

js_bindings! {
    #[js(call = "Array.isArray", global)]
    fn js_is_array(val: JsValue) -> bool;

    #[js(method = "join")]
    fn js_arr_join(arr: JsValue, sep: &str) -> JsValue;

    #[js(method = "call")]
    fn js_fn_call1(func: JsValue, this_arg: JsValue, arg0: JsValue) -> JsValue;

    #[js(method = "call")]
    fn js_fn_call2(func: JsValue, this_arg: JsValue, arg0: JsValue, arg1: JsValue) -> JsValue;
}

#[cfg(mires)]
static SSR_ACTIVE: AtomicBool = AtomicBool::new(false);

#[cfg(mires)]
#[inline(always)]
fn ssr_ctx_map() -> JsValue {
    mires::js_once(js_map_new)
}

#[cfg(mires)]
#[inline(always)]
fn ssr_registry() -> JsValue {
    mires::js_once(js_weakmap_new)
}

#[inline(always)]
pub(crate) fn register_ssr_renderer(comp: JsValue, ssr: JsValue) {
    #[cfg(mires)]
    {
        let _ = js_weakmap_set(ssr_registry(), comp, ssr);
    }
    #[cfg(not(mires))]
    {
        let _ = (comp, ssr);
    }
}

#[cfg(mires)]
#[inline(always)]
fn ssr_bailout_sentinel() -> JsValue {
    mires::js_once(|| symbol_for("mires.ssr_bailout"))
}

/// Returns `true` while executing inside a compiled direct-to-HTML SSR pass.
///
/// Under the opt-in `browser-dom-only` feature in release `mires` builds, this folds to `false`
/// at compile time so `mires-link` dead-code-eliminates all SSR branches in hook implementations.
#[inline(always)]
#[must_use]
pub(crate) fn is_ssr_active() -> bool {
    #[cfg(all(mires, not(debug_assertions), feature = "browser-dom-only"))]
    {
        false
    }
    #[cfg(all(mires, any(debug_assertions, not(feature = "browser-dom-only"))))]
    {
        SSR_ACTIVE.load(Ordering::Relaxed)
    }
    #[cfg(not(mires))]
    {
        false
    }
}

/// Immediately aborts the active compiled SSR pass and falls back to `react-dom/server`.
#[inline(never)]
pub(crate) fn bailout_to_react_ssr() -> ! {
    #[cfg(mires)]
    {
        mires::throw_value(ssr_bailout_sentinel())
    }
    #[cfg(not(mires))]
    {
        panic!("mires-react compiled SSR bailout is only available on the mires JS target")
    }
}

/// Cached no-op React state setter returned by `use_state` during compiled SSR.
#[cfg(mires)]
#[inline(always)]
#[must_use]
pub(crate) fn noop_setter_fn() -> JsFn<(JsValue,), ()> {
    mires::js_once(|| JsFn::new(|_: JsValue| {}))
}

#[cfg(mires)]
#[inline(always)]
fn html_escape_fn() -> JsValue {
    mires::js_once(|| {
        mires::js!(
            r#"(() => {
  const re = /[&<>"']/;
  return (s) => {
    const str = typeof s === "string" ? s : "" + s;
    const m = re.exec(str);
    if (m === null) return str;
    let out = "";
    let last = 0;
    for (let i = m.index, n = str.length; i < n; i++) {
      let esc;
      switch (str.charCodeAt(i)) {
        case 34: esc = "&quot;"; break;
        case 38: esc = "&amp;"; break;
        case 39: esc = "&#x27;"; break;
        case 60: esc = "&lt;"; break;
        case 62: esc = "&gt;"; break;
        default: continue;
      }
      if (last !== i) out += str.slice(last, i);
      out += esc;
      last = i + 1;
    }
    return last !== str.length ? out + str.slice(last) : out;
  };
})()"#
        )
    })
}

/// Escapes HTML special characters (`&`, `<`, `>`, `"`, `'`) on a JS string value matching
/// React 19 `renderToString`.
#[inline]
#[must_use]
fn escape_html_js(val: JsValue) -> JsString {
    #[cfg(mires)]
    {
        js_fn_call1(html_escape_fn(), JsValue::undefined(), val).read()
    }
    #[cfg(not(mires))]
    {
        let _ = val;
        panic!("mires_react::ssr::escape_html_str is only available on the mires JS target")
    }
}

/// Escapes HTML special characters (`&`, `<`, `>`, `"`, `'`) into a JS string.
#[inline(never)]
#[must_use]
pub fn escape_html_str(text: &str) -> JsString {
    #[cfg(mires)]
    {
        escape_html_js(JsValue::erase(text))
    }
    #[cfg(not(mires))]
    {
        let _ = text;
        panic!("mires_react::ssr::escape_html_str is only available on the mires JS target")
    }
}

/// Escaped HTML fragment produced by compiled direct-to-HTML SSR renderers.
///
/// Zero-cost transparent wrapper around a JavaScript string [`JsValue`], keeping compiled HTML
/// fragment composition distinct from React VDOM [`Element`] handles and arbitrary unescaped
/// JavaScript values:
///
/// ```compile_fail
/// use mires_react::{Element, SsrHtml};
///
/// fn ssr_html_is_not_an_element(html: SsrHtml) -> Element {
///     html
/// }
/// ```
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct SsrHtml(JsValue);

impl SsrHtml {
    /// Returns an empty HTML fragment (`""`).
    #[inline(always)]
    #[must_use]
    pub fn empty() -> Self {
        Self(JsValue::erase(""))
    }

    /// Returns the underlying JavaScript HTML string value.
    #[inline(always)]
    #[must_use]
    pub fn as_value(self) -> JsValue {
        self.0
    }

    /// Wraps this compiled HTML fragment into an [`Element`] carrier for user-annotated
    /// `Vec<Element>` / `Option<Element>` slots inside SSR companion functions.
    #[inline(always)]
    #[must_use]
    pub fn into_element(self) -> Element {
        Element::from_value_unchecked(self.0)
    }

    /// Wraps this compiled HTML fragment into a [`ReactNode`] carrier for component `children`
    /// props during compiled SSR.
    #[inline(always)]
    #[must_use]
    pub fn into_react_node(self) -> ReactNode {
        ReactNode::from_value(self.0)
    }
}

/// Joins an owned `Vec<T>` of pre-rendered SSR HTML string handles via zero-copy
/// `vec_into_js_array` + `Array.prototype.join("")`.
#[inline(always)]
#[must_use]
fn join_html_vec<T: mires::HostValue + Copy>(vec: Vec<T>) -> SsrHtml {
    if vec.is_empty() {
        return SsrHtml::empty();
    }
    SsrHtml(js_arr_join(mires::vec_into_js_array(vec), ""))
}

#[cfg(all(not(mires), test))]
std::thread_local! {
    static TEST_SSR_STATIC_FRAGMENTS: core::cell::RefCell<Vec<String>> =
        const { core::cell::RefCell::new(Vec::new()) };
}

#[cfg(all(not(mires), test))]
pub(crate) fn take_test_ssr_static_fragments() -> Vec<String> {
    TEST_SSR_STATIC_FRAGMENTS.with(|log| core::mem::take(&mut *log.borrow_mut()))
}

#[cfg(all(not(mires), test))]
pub(crate) fn last_test_ssr_static_fragment() -> Option<String> {
    TEST_SSR_STATIC_FRAGMENTS.with(|log| log.borrow().last().cloned())
}

/// Wraps a compile-time static HTML literal fragment as [`SsrHtml`].
#[inline(always)]
#[must_use]
pub fn ssr_html_from_str(static_html: &str) -> SsrHtml {
    #[cfg(all(not(mires), test))]
    {
        TEST_SSR_STATIC_FRAGMENTS.with(|log| {
            log.borrow_mut().push(String::from(static_html));
        });
        SsrHtml(HostHandle::__host_stub(0).as_value())
    }
    #[cfg(not(all(not(mires), test)))]
    {
        SsrHtml(JsValue::erase(static_html))
    }
}

/// Concatenates two [`SsrHtml`] fragments via pure JS `+` (`mires.host.add`).
#[inline(always)]
#[must_use]
pub fn ssr_add(a: SsrHtml, b: SsrHtml) -> SsrHtml {
    SsrHtml(a.0 + b.0)
}

#[cfg(mires)]
#[inline(always)]
fn join_ssr_child_fn() -> JsValue {
    mires::js_once(|| {
        mires::js!(
            r#"((a, b) => {
  if (!a) return b;
  if (!b) return a;
  return a.charCodeAt(a.length - 1) !== 62 && b.charCodeAt(0) !== 60
    ? a + "<!-- -->" + b
    : a + b;
})"#
        )
    })
}

/// Concatenates two adjacent sibling [`SsrHtml`] child fragments, inserting React's `<!-- -->`
/// text-node hydration comment whenever both fragments are non-empty and meet on bare escaped text
/// (neither separated by an HTML tag `>` / `<`).
#[inline(always)]
#[must_use]
pub fn ssr_join_child(a: SsrHtml, b: SsrHtml) -> SsrHtml {
    #[cfg(mires)]
    {
        SsrHtml(js_fn_call2(
            join_ssr_child_fn(),
            JsValue::undefined(),
            a.0,
            b.0,
        ))
    }
    #[cfg(not(mires))]
    {
        ssr_add(a, b)
    }
}

/// Wraps a rendered [`SsrHtml`] fragment into an [`Element`] carrier.
#[inline(always)]
#[must_use]
pub fn ssr_html_element(html: SsrHtml) -> Element {
    html.into_element()
}

/// Wraps a rendered [`SsrHtml`] fragment into a [`ReactNode`] carrier.
#[inline(always)]
#[must_use]
pub fn ssr_html_node(html: SsrHtml) -> ReactNode {
    html.into_react_node()
}

/// Return carrier supported by [`ssr_with_context`] (either [`SsrHtml`] or [`Element`]).
pub trait SsrCarrier: Sized {
    /// Erases this SSR carrier to a [`JsValue`] across `try_host`.
    fn into_ssr_js(self) -> JsValue;

    /// Reconstructs this SSR carrier from a [`JsValue`] returned by `try_host`.
    fn from_ssr_js(val: JsValue) -> Self;
}

impl SsrCarrier for SsrHtml {
    #[inline(always)]
    fn into_ssr_js(self) -> JsValue {
        self.0
    }

    #[inline(always)]
    fn from_ssr_js(val: JsValue) -> Self {
        Self(val)
    }
}

impl SsrCarrier for Element {
    #[inline(always)]
    fn into_ssr_js(self) -> JsValue {
        self.as_value()
    }

    #[inline(always)]
    fn from_ssr_js(val: JsValue) -> Self {
        Self::from_value_unchecked(val)
    }
}

/// Context handle supported by [`ssr_with_context`] (both [`Context<T>`] and [`JsContext<T>`],
/// as well as references to them such as `&Context<T>` from `LocalKey::with`).
pub trait SsrContext<T> {
    #[cfg(mires)]
    fn ssr_context_key(&self) -> JsValue;

    #[cfg(mires)]
    fn ssr_encode_value(&self, value: T) -> JsValue;
}

impl<T: 'static> SsrContext<T> for Context<T> {
    #[cfg(mires)]
    #[inline(always)]
    fn ssr_context_key(&self) -> JsValue {
        self.as_value()
    }

    #[cfg(mires)]
    #[inline(always)]
    fn ssr_encode_value(&self, value: T) -> JsValue {
        HostBox::new(value).as_value()
    }
}

impl<T> SsrContext<T> for JsContext<T> {
    #[cfg(mires)]
    #[inline(always)]
    fn ssr_context_key(&self) -> JsValue {
        self.as_value()
    }

    #[cfg(mires)]
    #[inline(always)]
    fn ssr_encode_value(&self, value: T) -> JsValue {
        mires::marshal_to_js(&value)
    }
}

impl<T, C: SsrContext<T> + ?Sized> SsrContext<T> for &C {
    #[cfg(mires)]
    #[inline(always)]
    fn ssr_context_key(&self) -> JsValue {
        (**self).ssr_context_key()
    }

    #[cfg(mires)]
    #[inline(always)]
    fn ssr_encode_value(&self, value: T) -> JsValue {
        (**self).ssr_encode_value(value)
    }
}

impl<T, C: SsrContext<T> + ?Sized> SsrContext<T> for &mut C {
    #[cfg(mires)]
    #[inline(always)]
    fn ssr_context_key(&self) -> JsValue {
        (**self).ssr_context_key()
    }

    #[cfg(mires)]
    #[inline(always)]
    fn ssr_encode_value(&self, value: T) -> JsValue {
        (**self).ssr_encode_value(value)
    }
}

/// Runs `body` with `ctx` bound to `value` on the active SSR context stack, restoring the previous
/// binding even if `body` throws or bails out.
#[must_use]
pub fn ssr_with_context<T, C: SsrContext<T> + ?Sized, R: SsrCarrier>(
    ctx: &C,
    value: T,
    body: impl FnOnce() -> R,
) -> R {
    crate::__private::mark_no_memo();
    #[cfg(mires)]
    {
        let map = ssr_ctx_map();
        let key = ctx.ssr_context_key();
        let had = js_map_has(map, key);
        let prev = if had {
            js_map_get(map, key)
        } else {
            JsValue::undefined()
        };
        js_map_set(map, key, ctx.ssr_encode_value(value));
        let body_slot = core::cell::RefCell::new(Some(body));
        let res = mires::try_host(|| {
            crate::__private::mark_no_memo();
            let f = body_slot
                .borrow_mut()
                .take()
                .expect("ssr_with_context body called once");
            f().into_ssr_js()
        });
        if had {
            js_map_set(map, key, prev);
        } else {
            let _ = js_map_delete(map, key);
        }
        match res {
            Ok(raw) => R::from_ssr_js(raw),
            Err(err) => mires::throw_value(err),
        }
    }
    #[cfg(not(mires))]
    {
        let _ = (ctx, value);
        body()
    }
}

/// Extracts a `Copy` [`SsrContext`] handle from a `.provider(...)` receiver without retaining a
/// borrow on the receiver expression.
///
/// Used by the 2-tier `Deref` probe [`SsrProviderProbe`] so `#[component]` SSR codegen pushes
/// context values for [`Context<T>`], [`JsContext<T>`], and references to them while passing
/// unrelated user `.provider(a, b)` methods through unchanged.
#[doc(hidden)]
pub trait SsrContextHandle {
    /// Context payload type accepted as the first argument to `.provider(value, children)`.
    type Value;
    /// Owned `Copy` context handle passed to [`ssr_with_context`].
    type Handle: SsrContext<Self::Value> + Copy;

    /// Copies the underlying context handle out of `self`.
    fn ssr_context_handle(&self) -> Self::Handle;
}

impl<T: 'static> SsrContextHandle for Context<T> {
    type Value = T;
    type Handle = Context<T>;

    #[inline(always)]
    fn ssr_context_handle(&self) -> Self::Handle {
        *self
    }
}

impl<T> SsrContextHandle for JsContext<T> {
    type Value = T;
    type Handle = JsContext<T>;

    #[inline(always)]
    fn ssr_context_handle(&self) -> Self::Handle {
        *self
    }
}

impl<C: SsrContextHandle + ?Sized> SsrContextHandle for &C {
    type Value = C::Value;
    type Handle = C::Handle;

    #[inline(always)]
    fn ssr_context_handle(&self) -> Self::Handle {
        (**self).ssr_context_handle()
    }
}

impl<C: SsrContextHandle + ?Sized> SsrContextHandle for &mut C {
    type Value = C::Value;
    type Handle = C::Handle;

    #[inline(always)]
    fn ssr_context_handle(&self) -> Self::Handle {
        (**self).ssr_context_handle()
    }
}

/// Fallback tier for [`SsrProviderProbe`]: selected whenever a `.provider(a, b)` receiver is not a
/// React [`Context<T>`] or [`JsContext<T>`] handle.
#[doc(hidden)]
#[repr(transparent)]
pub struct SsrProviderFallback<R: ?Sized>(core::marker::PhantomData<fn(&R)>);

/// 2-tier `Deref`-chain probe for `#[component]` SSR `.provider(val, body)` dispatch.
///
/// Inherent [`SsrProviderProbe::capture`] matches [`Context<T>`], [`JsContext<T>`], and arbitrary
/// `&` / `&mut` references to them, returning a borrow-free [`SsrContextCaptured`]. Any other type
/// derefs to [`SsrProviderFallback::capture`], returning a zero-sized [`SsrNonContext`] so the
/// subsequent `.eval(...)` + `.finish(...)` invokes the receiver's real `.provider(a, b)` method
/// (preserving `&self`, `&mut self`, and by-value `self` receivers and two-phase borrows).
#[doc(hidden)]
pub struct SsrProviderProbe<'a, R: ?Sized>(&'a R, SsrProviderFallback<R>);

impl<R: ?Sized> core::ops::Deref for SsrProviderProbe<'_, R> {
    type Target = SsrProviderFallback<R>;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.1
    }
}

/// Creates a 2-tier `Deref` probe over `recv` to dispatch `.provider(val, body)` during SSR.
#[doc(hidden)]
#[inline(always)]
#[must_use]
pub fn ssr_with_context_probe<R: ?Sized>(recv: &R) -> SsrProviderProbe<'_, R> {
    SsrProviderProbe(recv, SsrProviderFallback(core::marker::PhantomData))
}

/// Captured `Copy` SSR context handle returned by [`SsrProviderProbe::capture`].
#[doc(hidden)]
#[repr(transparent)]
pub struct SsrContextCaptured<H>(H);

/// Zero-sized marker returned by [`SsrProviderFallback::capture`] for non-context receivers.
#[doc(hidden)]
pub struct SsrNonContext;

/// Completed SSR context evaluation in expression position, awaiting a dead-code fallback closure
/// whose signature preserves type inference on the original `.provider(...)` call.
#[doc(hidden)]
pub struct SsrContextDone<V, B>(Element, core::marker::PhantomData<fn(V, B)>);

/// Completed argument evaluation for a non-context `.provider(val, body)` expression.
#[doc(hidden)]
pub struct SsrNonContextDone<V, B>(V, B);

/// Completed direct-to-[`SsrHtml`] context evaluation in component tail position.
#[doc(hidden)]
pub struct SsrContextHtmlDone<V>(SsrHtml, core::marker::PhantomData<fn(V)>);

/// Completed direct-to-[`SsrHtml`] argument evaluation for a non-context tail `.provider(...)`.
#[doc(hidden)]
pub struct SsrNonContextHtmlDone<V>(V, SsrHtml);

impl<C: SsrContextHandle + ?Sized> SsrProviderProbe<'_, C> {
    /// Captures the `Copy` context handle and ends the temporary shared borrow on the receiver.
    #[inline(always)]
    #[must_use]
    pub fn capture(&self) -> SsrContextCaptured<C::Handle> {
        SsrContextCaptured(self.0.ssr_context_handle())
    }
}

impl<R: ?Sized> SsrProviderFallback<R> {
    /// Ends the temporary shared borrow and routes `.provider(val, body)` to the real method.
    #[inline(always)]
    #[must_use]
    pub const fn capture(&self) -> SsrNonContext {
        SsrNonContext
    }
}

impl<H: SsrContextHandle + SsrContext<H::Value>> SsrContextCaptured<H> {
    /// Evaluates `body` with `val` pushed onto the active SSR context stack, restoring the stack
    /// even if `body` throws or bails out.
    #[inline(always)]
    #[must_use]
    pub fn eval<B: SsrChild>(
        self,
        val: H::Value,
        body: impl FnOnce() -> B,
    ) -> SsrContextDone<H::Value, B> {
        #[cfg(mires)]
        let el = ssr_with_context(&self.0, val, || ssr_child(body())).into_element();
        #[cfg(not(mires))]
        let el = ssr_with_context(&self.0, val, || {
            let _ = body();
            Element::from_value_unchecked(HostHandle::__host_stub(0).as_value())
        });
        SsrContextDone(el, core::marker::PhantomData)
    }

    /// Evaluates a direct-to-[`SsrHtml`] tail `body` with `val` pushed onto the active SSR context
    /// stack, restoring the stack even if `body` throws or bails out.
    #[inline(always)]
    #[must_use]
    pub fn eval_html(
        self,
        val: H::Value,
        body: impl FnOnce() -> SsrHtml,
    ) -> SsrContextHtmlDone<H::Value> {
        SsrContextHtmlDone(
            ssr_with_context(&self.0, val, body),
            core::marker::PhantomData,
        )
    }
}

impl<V, B> SsrContextDone<V, B> {
    /// Returns the SSR-rendered [`Element`] without invoking the VDOM fallback closure.
    #[inline(always)]
    #[must_use]
    pub fn finish(self, _fallback: impl FnOnce(V, B) -> Element) -> Element {
        self.0
    }
}

impl<V> SsrContextHtmlDone<V> {
    /// Returns the SSR-rendered [`SsrHtml`] without invoking the VDOM fallback closure.
    #[inline(always)]
    #[must_use]
    pub fn finish_html(self, _fallback: impl FnOnce(V, SsrHtml) -> SsrHtml) -> SsrHtml {
        self.0
    }
}

impl SsrNonContext {
    /// Evaluates `body` eagerly so any borrows held by `body` end before `finish` calls
    /// `recv.provider(...)`.
    #[inline(always)]
    #[must_use]
    pub fn eval<V, B>(self, val: V, body: impl FnOnce() -> B) -> SsrNonContextDone<V, B> {
        SsrNonContextDone(val, body())
    }

    /// Evaluates a direct-to-[`SsrHtml`] `body` eagerly before `finish_html` invokes the user's
    /// `.provider(val, Element)` method.
    #[inline(always)]
    #[must_use]
    pub fn eval_html<V>(self, val: V, body: impl FnOnce() -> SsrHtml) -> SsrNonContextHtmlDone<V> {
        SsrNonContextHtmlDone(val, body())
    }
}

impl<V, B> SsrNonContextDone<V, B> {
    /// Invokes the receiver's real `.provider(val, body)` method.
    #[inline(always)]
    pub fn finish<Out>(self, fallback: impl FnOnce(V, B) -> Out) -> Out {
        fallback(self.0, self.1)
    }
}

impl<V> SsrNonContextHtmlDone<V> {
    /// Invokes the receiver's real `.provider(val, Element)` method and converts its result into
    /// [`SsrHtml`].
    #[inline(always)]
    #[must_use]
    pub fn finish_html(self, fallback: impl FnOnce(V, SsrHtml) -> SsrHtml) -> SsrHtml {
        fallback(self.0, self.1)
    }
}

/// Reads the active SSR context value for `ctx`, falling back to the context's default value.
#[cfg(mires)]
#[must_use]
pub(crate) fn ssr_read_context<T: 'static>(ctx: &Context<T>) -> State<T> {
    let map = ssr_ctx_map();
    let key = ctx.as_value();
    let raw = if js_map_has(map, key) {
        js_map_get(map, key)
    } else {
        let def = mires::js_prop_get(key, "__miresDefault");
        if def.is_undefined() {
            bailout_to_react_ssr();
        }
        def
    };
    State::from_raw_box(HostBox::<T>::from_value_unchecked(raw))
}

#[cfg(mires)]
#[must_use]
pub(crate) fn ssr_read_js_context_raw<T>(ctx: &JsContext<T>) -> JsValue {
    let map = ssr_ctx_map();
    let key = ctx.as_value();
    if js_map_has(map, key) {
        js_map_get(map, key)
    } else {
        let def = mires::js_prop_get(key, "__miresJsDefault");
        if def.is_undefined() {
            bailout_to_react_ssr();
        }
        def
    }
}

#[cfg(mires)]
#[must_use]
pub(crate) fn ssr_read_js_context<T>(ctx: &JsContext<T>) -> T {
    mires::marshal_from_js_unchecked(ssr_read_js_context_raw(ctx))
}

/// Attempts to render `element` using its registered compiled SSR function.
///
/// Returns `Some(html)` on direct SSR success, `None` when `element` does not have a registered
/// compiled SSR entry point or bailed out (e.g. `use_id()` or foreign JS component), and rethrows
/// any real application exception.
#[cfg(mires)]
#[must_use]
pub(crate) fn try_compiled_ssr(element: Element) -> Option<JsString> {
    crate::__private::mark_no_memo();
    let el_val = element.as_value();
    if !el_val.is_object() {
        return None;
    }
    let el_type = mires::js_prop_get(el_val, "type");
    if !el_type.is_function() {
        return None;
    }
    let ssr_fn = js_weakmap_get(ssr_registry(), el_type);
    if !ssr_fn.is_function() {
        return None;
    }
    let props = mires::js_prop_get(el_val, "props");
    let prev_active = SSR_ACTIVE.swap(true, Ordering::Relaxed);
    let res = mires::try_host(move || {
        crate::__private::mark_no_memo();
        js_fn_call1(ssr_fn, JsValue::undefined(), props)
    });
    SSR_ACTIVE.store(prev_active, Ordering::Relaxed);
    match res {
        Ok(html) if html.is_string() => Some(html.read::<JsString>()),
        Ok(_) => None,
        Err(err) if err.strictly_equals(ssr_bailout_sentinel()) => None,
        Err(err) => mires::throw_value(err),
    }
}

// ---------------------------------------------------------------------------------------------
// Typed SSR child serialization (`SsrChild`)
// ---------------------------------------------------------------------------------------------

/// Renders a Rust child expression directly into an [`SsrHtml`] fragment for compiled SSR.
pub trait SsrChild: Sized {
    /// Converts `self` into an escaped/pre-rendered [`SsrHtml`] fragment.
    fn into_ssr_html(self) -> SsrHtml;

    /// Specialized `Vec<Self>` -> HTML string join (zero-copy `vec_into_js_array` + `.join("")`
    /// for `Vec<Element>` / `Vec<ReactNode>`).
    #[doc(hidden)]
    #[inline]
    fn __mires_vec_into_ssr_html(vec: Vec<Self>) -> SsrHtml {
        let mut out = SsrHtml::empty();
        for item in vec {
            out = ssr_join_child(out, item.into_ssr_html());
        }
        out
    }
}

/// Converts any [`SsrChild`] into its [`SsrHtml`] fragment representation.
#[inline(always)]
#[must_use]
pub fn ssr_child<C: SsrChild>(child: C) -> SsrHtml {
    child.into_ssr_html()
}

impl SsrChild for SsrHtml {
    #[inline(always)]
    fn into_ssr_html(self) -> SsrHtml {
        self
    }
}

impl SsrChild for Element {
    #[inline(always)]
    fn into_ssr_html(self) -> SsrHtml {
        let v = self.as_value();
        if v.is_string() {
            SsrHtml(v)
        } else {
            bailout_to_react_ssr()
        }
    }

    #[inline(always)]
    fn __mires_vec_into_ssr_html(vec: Vec<Self>) -> SsrHtml {
        join_html_vec(vec)
    }
}

impl SsrChild for ReactNode {
    #[inline(always)]
    fn into_ssr_html(self) -> SsrHtml {
        let v = self.as_value();
        if v.is_string() {
            SsrHtml(v)
        } else if v.is_null() || v.is_undefined() || v.is_boolean() {
            SsrHtml::empty()
        } else if v.is_number() {
            SsrHtml(JsValue::erase("") + v)
        } else if js_is_array(v) {
            SsrHtml(js_arr_join(v, ""))
        } else {
            bailout_to_react_ssr()
        }
    }

    #[inline(always)]
    fn __mires_vec_into_ssr_html(vec: Vec<Self>) -> SsrHtml {
        join_html_vec(vec)
    }
}

impl SsrChild for () {
    #[inline(always)]
    fn into_ssr_html(self) -> SsrHtml {
        SsrHtml::empty()
    }
}

impl SsrChild for bool {
    #[inline(always)]
    fn into_ssr_html(self) -> SsrHtml {
        SsrHtml::empty()
    }
}

impl SsrChild for &str {
    #[inline(always)]
    fn into_ssr_html(self) -> SsrHtml {
        SsrHtml(escape_html_str(self).as_value())
    }
}

impl SsrChild for String {
    #[inline(always)]
    fn into_ssr_html(self) -> SsrHtml {
        SsrHtml(escape_html_str(self.as_str()).as_value())
    }
}

impl SsrChild for &String {
    #[inline(always)]
    fn into_ssr_html(self) -> SsrHtml {
        SsrHtml(escape_html_str(self.as_str()).as_value())
    }
}

impl SsrChild for JsString {
    #[inline(always)]
    fn into_ssr_html(self) -> SsrHtml {
        SsrHtml(escape_html_js(self.as_value()).as_value())
    }
}

impl SsrChild for JsValue {
    #[inline(always)]
    fn into_ssr_html(self) -> SsrHtml {
        ReactNode::from_value(self).into_ssr_html()
    }
}

impl SsrChild for NumOrStr {
    #[inline(always)]
    fn into_ssr_html(self) -> SsrHtml {
        let v = self.as_value();
        if v.is_number() {
            SsrHtml(JsValue::erase("") + v)
        } else {
            SsrHtml(escape_html_js(v).as_value())
        }
    }
}

macro_rules! impl_ssr_child_number {
    ($($ty:ty),* $(,)?) => {
        $(
            impl SsrChild for $ty {
                #[inline(always)]
                fn into_ssr_html(self) -> SsrHtml {
                    SsrHtml(JsValue::erase("") + JsValue::erase(self))
                }
            }
        )*
    };
}

impl_ssr_child_number!(i8, i16, i32, isize, u8, u16, u32, usize, f32, f64);

macro_rules! impl_ssr_child_bigint {
    ($($ty:ty),* $(,)?) => {
        $(
            impl SsrChild for $ty {
                #[inline(always)]
                fn into_ssr_html(self) -> SsrHtml {
                    SsrHtml(JsString::from_host(self).as_value())
                }
            }
        )*
    };
}

impl_ssr_child_bigint!(i64, u64);

impl<T: SsrChild> SsrChild for Option<T> {
    #[inline(always)]
    fn into_ssr_html(self) -> SsrHtml {
        match self {
            Some(node) => node.into_ssr_html(),
            None => SsrHtml::empty(),
        }
    }
}

impl<T: SsrChild> SsrChild for Vec<T> {
    #[inline(always)]
    fn into_ssr_html(self) -> SsrHtml {
        T::__mires_vec_into_ssr_html(self)
    }
}

impl<T: Clone + SsrChild> SsrChild for &[T] {
    #[inline(always)]
    fn into_ssr_html(self) -> SsrHtml {
        let mut out = SsrHtml::empty();
        for item in self {
            out = ssr_join_child(out, item.clone().into_ssr_html());
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// Typed SSR HTML attribute serialization (`SsrAttrVal`)
// ---------------------------------------------------------------------------------------------

/// Renders a dynamic HTML attribute value directly into an [`SsrHtml`] chunk for compiled SSR.
pub trait SsrAttrVal: Sized {
    /// Renders a normal attribute whose pre-formatted prefix is `" name=\""`.
    fn render_ssr_normal(self, prefix: &str) -> SsrHtml;

    /// Renders a boolean HTML attribute whose static output when true is `" name=\"\""`.
    fn render_ssr_bool(self, static_attr: &str) -> SsrHtml;

    /// Renders an `aria-*` or `data-*` attribute whose pre-formatted prefix is `" name=\""`.
    fn render_ssr_data_aria(self, prefix: &str) -> SsrHtml;
}

/// Renders a dynamic normal HTML attribute (`prefix` is `" name=\""`).
#[inline(always)]
#[must_use]
pub fn ssr_attr_normal<V: SsrAttrVal>(prefix: &str, value: V) -> SsrHtml {
    value.render_ssr_normal(prefix)
}

/// Renders a dynamic boolean HTML attribute (`static_attr` is `" name=\"\""`).
#[inline(always)]
#[must_use]
pub fn ssr_attr_bool<V: SsrAttrVal>(static_attr: &str, value: V) -> SsrHtml {
    value.render_ssr_bool(static_attr)
}

/// Renders a dynamic `aria-*` or `data-*` attribute (`prefix` is `" name=\""`).
#[inline(always)]
#[must_use]
pub fn ssr_attr_data_aria<V: SsrAttrVal>(prefix: &str, value: V) -> SsrHtml {
    value.render_ssr_data_aria(prefix)
}

#[cfg(mires)]
#[inline(always)]
fn style_to_css_fn() -> JsValue {
    mires::js_once(|| {
        mires::js!(
            r#"((esc) => (obj) => {
  if (obj === null || obj === undefined || typeof obj !== "object") return "";
  let css = "";
  for (const k in obj) {
    if (!Object.prototype.hasOwnProperty.call(obj, k)) continue;
    const v = obj[k];
    if (v === null || v === undefined || typeof v === "boolean" || v === "") continue;
    const name = k.startsWith("--") ? k : k.replace(/[A-Z]/g, (m) => "-" + m.toLowerCase());
    if (css.length > 0) css += ";";
    css += name + ":" + String(v);
  }
  return css.length > 0 ? ' style="' + esc(css) + '"' : "";
})(#{html_escape_fn()})"#
        )
    })
}

/// Renders a typed inline `style` object (`Style` / `JsObject` / `Option<...>`) into a CSS
/// ` style="..."` HTML attribute during compiled SSR.
#[inline(always)]
#[must_use]
pub fn ssr_attr_style<S: crate::style::IntoStyle>(value: S) -> SsrHtml {
    #[cfg(mires)]
    {
        let raw = value.into_style();
        if raw.is_null() || raw.is_undefined() {
            return SsrHtml::empty();
        }
        SsrHtml(js_fn_call1(style_to_css_fn(), JsValue::undefined(), raw))
    }
    #[cfg(not(mires))]
    {
        let _ = value;
        SsrHtml::empty()
    }
}

impl SsrAttrVal for bool {
    #[inline(always)]
    fn render_ssr_normal(self, _prefix: &str) -> SsrHtml {
        SsrHtml::empty()
    }

    #[inline(always)]
    fn render_ssr_bool(self, static_attr: &str) -> SsrHtml {
        if self {
            ssr_html_from_str(static_attr)
        } else {
            SsrHtml::empty()
        }
    }

    #[inline(always)]
    fn render_ssr_data_aria(self, prefix: &str) -> SsrHtml {
        SsrHtml(JsValue::erase(prefix) + JsValue::erase(if self { "true\"" } else { "false\"" }))
    }
}

impl SsrAttrVal for &str {
    #[inline(always)]
    fn render_ssr_normal(self, prefix: &str) -> SsrHtml {
        SsrHtml(JsValue::erase(prefix) + escape_html_str(self).as_value() + JsValue::erase("\""))
    }

    #[inline(always)]
    fn render_ssr_bool(self, static_attr: &str) -> SsrHtml {
        if self.is_empty() {
            SsrHtml::empty()
        } else {
            ssr_html_from_str(static_attr)
        }
    }

    #[inline(always)]
    fn render_ssr_data_aria(self, prefix: &str) -> SsrHtml {
        self.render_ssr_normal(prefix)
    }
}

impl SsrAttrVal for String {
    #[inline(always)]
    fn render_ssr_normal(self, prefix: &str) -> SsrHtml {
        self.as_str().render_ssr_normal(prefix)
    }

    #[inline(always)]
    fn render_ssr_bool(self, static_attr: &str) -> SsrHtml {
        self.as_str().render_ssr_bool(static_attr)
    }

    #[inline(always)]
    fn render_ssr_data_aria(self, prefix: &str) -> SsrHtml {
        self.as_str().render_ssr_data_aria(prefix)
    }
}

impl SsrAttrVal for &String {
    #[inline(always)]
    fn render_ssr_normal(self, prefix: &str) -> SsrHtml {
        self.as_str().render_ssr_normal(prefix)
    }

    #[inline(always)]
    fn render_ssr_bool(self, static_attr: &str) -> SsrHtml {
        self.as_str().render_ssr_bool(static_attr)
    }

    #[inline(always)]
    fn render_ssr_data_aria(self, prefix: &str) -> SsrHtml {
        self.as_str().render_ssr_data_aria(prefix)
    }
}

impl SsrAttrVal for JsString {
    #[inline(always)]
    fn render_ssr_normal(self, prefix: &str) -> SsrHtml {
        SsrHtml(
            JsValue::erase(prefix)
                + escape_html_js(self.as_value()).as_value()
                + JsValue::erase("\""),
        )
    }

    #[inline(always)]
    fn render_ssr_bool(self, static_attr: &str) -> SsrHtml {
        if self.as_value().is_truthy() {
            ssr_html_from_str(static_attr)
        } else {
            SsrHtml::empty()
        }
    }

    #[inline(always)]
    fn render_ssr_data_aria(self, prefix: &str) -> SsrHtml {
        self.render_ssr_normal(prefix)
    }
}

macro_rules! impl_ssr_attr_number {
    ($($ty:ty),* $(,)?) => {
        $(
            impl SsrAttrVal for $ty {
                #[inline(always)]
                fn render_ssr_normal(self, prefix: &str) -> SsrHtml {
                    SsrHtml(JsValue::erase(prefix) + JsValue::erase(self) + JsValue::erase("\""))
                }

                #[inline(always)]
                fn render_ssr_bool(self, static_attr: &str) -> SsrHtml {
                    if JsValue::erase(self).is_truthy() {
                        ssr_html_from_str(static_attr)
                    } else {
                        SsrHtml::empty()
                    }
                }

                #[inline(always)]
                fn render_ssr_data_aria(self, prefix: &str) -> SsrHtml {
                    self.render_ssr_normal(prefix)
                }
            }
        )*
    };
}

impl_ssr_attr_number!(i8, i16, i32, isize, u8, u16, u32, usize, f32, f64);

macro_rules! impl_ssr_attr_bigint {
    ($($ty:ty),* $(,)?) => {
        $(
            impl SsrAttrVal for $ty {
                #[inline(always)]
                fn render_ssr_normal(self, prefix: &str) -> SsrHtml {
                    SsrHtml(JsValue::erase(prefix) + JsString::from_host(self).as_value() + JsValue::erase("\""))
                }

                #[inline(always)]
                fn render_ssr_bool(self, static_attr: &str) -> SsrHtml {
                    if self != 0 {
                        ssr_html_from_str(static_attr)
                    } else {
                        SsrHtml::empty()
                    }
                }

                #[inline(always)]
                fn render_ssr_data_aria(self, prefix: &str) -> SsrHtml {
                    self.render_ssr_normal(prefix)
                }
            }
        )*
    };
}

impl_ssr_attr_bigint!(i64, u64);

impl SsrAttrVal for JsValue {
    #[inline(always)]
    fn render_ssr_normal(self, prefix: &str) -> SsrHtml {
        if self.is_null() || self.is_undefined() || self.is_boolean() {
            SsrHtml::empty()
        } else if self.is_number() {
            SsrHtml(JsValue::erase(prefix) + self + JsValue::erase("\""))
        } else if self.is_string() {
            SsrHtml(JsValue::erase(prefix) + escape_html_js(self).as_value() + JsValue::erase("\""))
        } else {
            bailout_to_react_ssr()
        }
    }

    #[inline(always)]
    fn render_ssr_bool(self, static_attr: &str) -> SsrHtml {
        if self.is_truthy() {
            ssr_html_from_str(static_attr)
        } else {
            SsrHtml::empty()
        }
    }

    #[inline(always)]
    fn render_ssr_data_aria(self, prefix: &str) -> SsrHtml {
        if self.is_null() || self.is_undefined() {
            SsrHtml::empty()
        } else if self.is_boolean() {
            self.is_truthy().render_ssr_data_aria(prefix)
        } else {
            self.render_ssr_normal(prefix)
        }
    }
}

impl SsrAttrVal for NumOrStr {
    #[inline(always)]
    fn render_ssr_normal(self, prefix: &str) -> SsrHtml {
        self.as_value().render_ssr_normal(prefix)
    }

    #[inline(always)]
    fn render_ssr_bool(self, static_attr: &str) -> SsrHtml {
        self.as_value().render_ssr_bool(static_attr)
    }

    #[inline(always)]
    fn render_ssr_data_aria(self, prefix: &str) -> SsrHtml {
        self.as_value().render_ssr_data_aria(prefix)
    }
}

impl<T: SsrAttrVal> SsrAttrVal for Option<T> {
    #[inline(always)]
    fn render_ssr_normal(self, prefix: &str) -> SsrHtml {
        match self {
            Some(v) => v.render_ssr_normal(prefix),
            None => SsrHtml::empty(),
        }
    }

    #[inline(always)]
    fn render_ssr_bool(self, static_attr: &str) -> SsrHtml {
        match self {
            Some(v) => v.render_ssr_bool(static_attr),
            None => SsrHtml::empty(),
        }
    }

    #[inline(always)]
    fn render_ssr_data_aria(self, prefix: &str) -> SsrHtml {
        match self {
            Some(v) => v.render_ssr_data_aria(prefix),
            None => SsrHtml::empty(),
        }
    }
}

macro_rules! impl_ssr_attr_bailout {
    ($($ty:ty),* $(,)?) => {
        $(
            impl SsrAttrVal for $ty {
                #[inline(always)]
                fn render_ssr_normal(self, _prefix: &str) -> SsrHtml {
                    bailout_to_react_ssr()
                }

                #[inline(always)]
                fn render_ssr_bool(self, _static_attr: &str) -> SsrHtml {
                    bailout_to_react_ssr()
                }

                #[inline(always)]
                fn render_ssr_data_aria(self, _prefix: &str) -> SsrHtml {
                    bailout_to_react_ssr()
                }
            }
        )*
    };
}

impl_ssr_attr_bailout!(JsObject, Element, ReactNode, HostHandle);

impl<T> SsrAttrVal for NodeRef<T> {
    #[inline(always)]
    fn render_ssr_normal(self, _prefix: &str) -> SsrHtml {
        bailout_to_react_ssr()
    }

    #[inline(always)]
    fn render_ssr_bool(self, _static_attr: &str) -> SsrHtml {
        bailout_to_react_ssr()
    }

    #[inline(always)]
    fn render_ssr_data_aria(self, _prefix: &str) -> SsrHtml {
        bailout_to_react_ssr()
    }
}

impl<T> SsrAttrVal for JsArray<T> {
    #[inline(always)]
    fn render_ssr_normal(self, _prefix: &str) -> SsrHtml {
        bailout_to_react_ssr()
    }

    #[inline(always)]
    fn render_ssr_bool(self, _static_attr: &str) -> SsrHtml {
        bailout_to_react_ssr()
    }

    #[inline(always)]
    fn render_ssr_data_aria(self, _prefix: &str) -> SsrHtml {
        bailout_to_react_ssr()
    }
}

impl<P> SsrAttrVal for Component<P> {
    #[inline(always)]
    fn render_ssr_normal(self, _prefix: &str) -> SsrHtml {
        bailout_to_react_ssr()
    }

    #[inline(always)]
    fn render_ssr_bool(self, _static_attr: &str) -> SsrHtml {
        bailout_to_react_ssr()
    }

    #[inline(always)]
    fn render_ssr_data_aria(self, _prefix: &str) -> SsrHtml {
        bailout_to_react_ssr()
    }
}

impl<A, R> SsrAttrVal for JsFn<A, R> {
    #[inline(always)]
    fn render_ssr_normal(self, _prefix: &str) -> SsrHtml {
        bailout_to_react_ssr()
    }

    #[inline(always)]
    fn render_ssr_bool(self, _static_attr: &str) -> SsrHtml {
        bailout_to_react_ssr()
    }

    #[inline(always)]
    fn render_ssr_data_aria(self, _prefix: &str) -> SsrHtml {
        bailout_to_react_ssr()
    }
}
