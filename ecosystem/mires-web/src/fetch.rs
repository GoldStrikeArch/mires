//! Typed async Fetch API bindings with compiler-driven zero-derive JSON helpers (plus optional
//! [`ToJs`]/[`FromJs`] codec variants).

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::marker::PhantomData;
use mires::{
    js_bindings, js_opaque, marshal_from_js_json, marshal_to_json_js, to_json_js, FromJs,
    HostHandle, JsError, JsFn, JsObject, JsString, JsUint8Array, JsValue, Promise, ToJs,
};

use crate::abort::AbortSignal;
use crate::blob::{Blob, FormData};

struct AffineResponse;

/// An opaque browser Fetch `Response` handle.
///
/// `Response` is affine (neither `Copy` nor `Clone`): metadata accessors borrow `&self`, while
/// body readers ([`text`](Self::text), [`js_text`](Self::js_text), [`bytes`](Self::bytes),
/// [`blob`](Self::blob), [`json_value`](Self::json_value), [`json`](Self::json),
/// [`json_codec`](Self::json_codec)) consume `self` so double-reading a body stream is a
/// compile-time error. Use [`clone_response`](Self::clone_response) when you need to read the body
/// more than once.
///
/// ```compile_fail
/// use mires_web::Response;
///
/// async fn cannot_double_read_body(resp: Response) {
///     let _first = resp.text().await;
///     let _second = resp.text().await;
/// }
/// ```
#[js_opaque(ts = "Response")]
pub struct Response(HostHandle, AffineResponse);

js_bindings! {
    /// An opaque browser `Headers` handle.
    #[js(ts = "Headers")]
    pub type Headers;

    impl Headers {
        /// Allocates an empty `Headers` object (`new Headers()`).
        #[must_use]
        #[js(constructor)]
        pub fn new() -> Self;

        /// Appends a header value (`headers.append(name, value)`).
        pub fn append(self, name: &str, value: &str);

        /// Sets or replaces a header value (`headers.set(name, value)`).
        pub fn set(self, name: &str, value: &str);

        #[js(method = "get", nullable)]
        fn raw_get(self, name: &str) -> Option<&'static str>;

        /// Checks whether a header is present (`headers.has(name)`).
        #[must_use]
        pub fn has(self, name: &str) -> bool;

        /// Removes a header (`headers.delete(name)`).
        pub fn delete(self, name: &str);

        #[js(method = "forEach")]
        fn raw_for_each(self, cb: JsFn<(JsString, JsString), ()>);
    }

    #[js(get = "ok")]
    fn resp_ok(resp: JsValue) -> bool;

    #[js(get = "status")]
    fn resp_status(resp: JsValue) -> u16;

    #[js(get = "statusText", nullable)]
    fn resp_status_text(resp: JsValue) -> Option<&'static str>;

    #[js(get = "url", nullable)]
    fn resp_url(resp: JsValue) -> Option<&'static str>;

    #[js(get = "redirected")]
    fn resp_redirected(resp: JsValue) -> bool;

    #[js(get = "headers")]
    fn resp_headers(resp: JsValue) -> Headers;

    #[js(method = "clone")]
    fn resp_clone(resp: JsValue) -> JsValue;

    #[js(method = "text")]
    fn resp_text(resp: JsValue) -> Promise;

    #[js(method = "json")]
    fn resp_json(resp: JsValue) -> Promise;

    #[js(method = "arrayBuffer")]
    fn resp_array_buffer(resp: JsValue) -> Promise;

    #[js(method = "blob")]
    fn resp_blob(resp: JsValue) -> Promise;

    #[js(global, call = "fetch")]
    fn js_fetch_url(url: &str) -> Promise;

    #[js(global, call = "fetch")]
    fn js_fetch_with(url: &str, init: JsValue) -> Promise;

    #[js(new = "Uint8Array")]
    fn uint8_array_from_buffer(buffer: JsValue) -> JsUint8Array;
}

const fn is_forbidden_body_method_str(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    let mut start = 0;
    let mut end = bytes.len();
    while start < end && bytes[start].is_ascii_whitespace() {
        start += 1;
    }
    while end > start && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    let len = end - start;
    if len == 0 {
        return true;
    }
    if len == 3 {
        bytes[start].eq_ignore_ascii_case(&b'G')
            && bytes[start + 1].eq_ignore_ascii_case(&b'E')
            && bytes[start + 2].eq_ignore_ascii_case(&b'T')
    } else if len == 4 {
        bytes[start].eq_ignore_ascii_case(&b'H')
            && bytes[start + 1].eq_ignore_ascii_case(&b'E')
            && bytes[start + 2].eq_ignore_ascii_case(&b'A')
            && bytes[start + 3].eq_ignore_ascii_case(&b'D')
    } else {
        false
    }
}

/// HTTP request method accepted by [`RequestInit::method`] and [`RequestInit::try_method_with_body`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Get,
    Post,
    Put,
    Patch,
    Delete,
    Head,
    Options,
    Custom(&'static str),
}

impl Method {
    /// Returns the uppercase HTTP method token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
            Self::Put => "PUT",
            Self::Patch => "PATCH",
            Self::Delete => "DELETE",
            Self::Head => "HEAD",
            Self::Options => "OPTIONS",
            Self::Custom(raw) => raw,
        }
    }

    /// Returns `true` if the Fetch API permits attaching a request body with this method
    /// (every non-empty HTTP method other than `GET` and `HEAD`, matched ASCII
    /// case-insensitively).
    #[must_use]
    pub const fn allows_body(self) -> bool {
        match self {
            Self::Get | Self::Head => false,
            Self::Post | Self::Put | Self::Patch | Self::Delete | Self::Options => true,
            Self::Custom(raw) => !is_forbidden_body_method_str(raw),
        }
    }
}

/// Error returned when attempting to construct a body-capable [`RequestInit<WithBody>`] with an
/// HTTP method that forbids request bodies (`GET`, `HEAD`, or an empty method token).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidBodyMethod {
    method: &'static str,
}

impl InvalidBodyMethod {
    /// Returns the rejected HTTP method token.
    #[must_use]
    pub const fn method(self) -> &'static str {
        self.method
    }
}

impl core::fmt::Display for InvalidBodyMethod {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.method.trim().is_empty() {
            f.write_str("HTTP request method cannot be empty when attaching a request body")
        } else {
            write!(
                f,
                "HTTP method `{}` cannot carry a request body",
                self.method
            )
        }
    }
}

impl core::error::Error for InvalidBodyMethod {}

impl From<InvalidBodyMethod> for JsError {
    fn from(err: InvalidBodyMethod) -> Self {
        JsError::new(err.to_string())
    }
}

/// A validated custom HTTP method token guaranteed to be non-empty and neither `GET` nor `HEAD`
/// (ASCII case-insensitively).
///
/// Construct via [`CustomBodyMethod::new`] or [`BodyMethod::try_custom`]. Because the inner token
/// is private, invalid tokens such as `"GET"` or `"head"` cannot be forged:
///
/// ```compile_fail
/// use mires_web::CustomBodyMethod;
///
/// let _forged = CustomBodyMethod("GET");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CustomBodyMethod(&'static str);

impl CustomBodyMethod {
    /// Validates `method` as a custom HTTP method permitted to carry a request body.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidBodyMethod`] if `method` is empty/whitespace or matches `GET` or `HEAD`
    /// ASCII case-insensitively.
    pub const fn new(method: &'static str) -> Result<Self, InvalidBodyMethod> {
        if is_forbidden_body_method_str(method) {
            Err(InvalidBodyMethod { method })
        } else {
            Ok(Self(method))
        }
    }

    /// Returns the validated HTTP method token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

/// HTTP request method permitted to carry a request body by [`RequestInit::method_with_body`].
///
/// Unlike [`Method`], `BodyMethod` has no `Get` or `Head` variants, and custom tokens must be
/// validated through [`CustomBodyMethod::new`] or [`BodyMethod::try_custom`], closing the Fetch
/// invariant that `GET`/`HEAD` requests cannot attach a body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyMethod {
    Post,
    Put,
    Patch,
    Delete,
    Options,
    Custom(CustomBodyMethod),
}

impl BodyMethod {
    /// Validates `method` as a custom HTTP method permitted to carry a request body.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidBodyMethod`] if `method` is empty/whitespace or matches `GET` or `HEAD`
    /// ASCII case-insensitively.
    pub const fn try_custom(method: &'static str) -> Result<Self, InvalidBodyMethod> {
        match CustomBodyMethod::new(method) {
            Ok(validated) => Ok(Self::Custom(validated)),
            Err(err) => Err(err),
        }
    }

    /// Returns the HTTP method token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Post => "POST",
            Self::Put => "PUT",
            Self::Patch => "PATCH",
            Self::Delete => "DELETE",
            Self::Options => "OPTIONS",
            Self::Custom(raw) => raw.as_str(),
        }
    }

    /// Converts this body-capable method into a general [`Method`].
    #[must_use]
    pub const fn into_method(self) -> Method {
        match self {
            Self::Post => Method::Post,
            Self::Put => Method::Put,
            Self::Patch => Method::Patch,
            Self::Delete => Method::Delete,
            Self::Options => Method::Options,
            Self::Custom(raw) => Method::Custom(raw.as_str()),
        }
    }
}

impl From<BodyMethod> for Method {
    fn from(method: BodyMethod) -> Self {
        method.into_method()
    }
}

impl TryFrom<Method> for BodyMethod {
    type Error = InvalidBodyMethod;

    fn try_from(method: Method) -> Result<Self, Self::Error> {
        match method {
            Method::Get | Method::Head => Err(InvalidBodyMethod {
                method: method.as_str(),
            }),
            Method::Post => Ok(Self::Post),
            Method::Put => Ok(Self::Put),
            Method::Patch => Ok(Self::Patch),
            Method::Delete => Ok(Self::Delete),
            Method::Options => Ok(Self::Options),
            Method::Custom(raw) => Self::try_custom(raw),
        }
    }
}

/// Fetch credentials policy (`RequestInit.credentials`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Credentials {
    /// Never send or receive cookies (`"omit"`).
    Omit,
    /// Send credentials for same-origin requests only (`"same-origin"`).
    SameOrigin,
    /// Always send credentials, including cross-origin requests (`"include"`).
    Include,
}

impl Credentials {
    /// Returns the standard Fetch API credentials string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Omit => "omit",
            Self::SameOrigin => "same-origin",
            Self::Include => "include",
        }
    }
}

/// Fetch request mode (`RequestInit.mode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestMode {
    /// Cross-Origin Resource Sharing request (`"cors"`).
    Cors,
    /// Restricted request without CORS headers (`"no-cors"`).
    NoCors,
    /// Only allow requests to the same origin (`"same-origin"`).
    SameOrigin,
}

impl RequestMode {
    /// Returns the standard Fetch API request mode string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cors => "cors",
            Self::NoCors => "no-cors",
            Self::SameOrigin => "same-origin",
        }
    }
}

/// Fetch HTTP cache mode (`RequestInit.cache`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheMode {
    /// Standard HTTP cache lookup (`"default"`).
    Default,
    /// Bypass cache completely on both lookup and store (`"no-store"`).
    NoStore,
    /// Fetch from network without reading cache, then update cache (`"reload"`).
    Reload,
    /// Revalidate cached responses with the server before use (`"no-cache"`).
    NoCache,
    /// Serve cached responses even if stale (`"force-cache"`).
    ForceCache,
    /// Serve from cache only; fail if absent (`"only-if-cached"`).
    OnlyIfCached,
}

impl CacheMode {
    /// Returns the standard Fetch API cache mode string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::NoStore => "no-store",
            Self::Reload => "reload",
            Self::NoCache => "no-cache",
            Self::ForceCache => "force-cache",
            Self::OnlyIfCached => "only-if-cached",
        }
    }
}

impl Headers {
    /// Reads a header value (`headers.get(name)`).
    #[must_use]
    pub fn get(self, name: &str) -> Option<String> {
        self.raw_get(name).map(str::to_string)
    }

    /// Invokes `f(name, value)` for every header entry (`headers.forEach`).
    pub fn for_each(self, mut f: impl FnMut(&str, &str)) {
        // JS `Headers.prototype.forEach` invokes `(value, key)` — swap to `(name, value)`.
        JsFn::<(JsString, JsString), ()>::with_scoped_mut(
            |value: JsString, name: JsString| {
                let k = name.to_rust_string();
                let v = value.to_rust_string();
                f(&k, &v);
            },
            |cb| self.raw_for_each(cb),
        );
    }

    /// Collects all `(name, value)` pairs into a [`Vec`].
    #[must_use]
    pub fn entries(self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        JsFn::<(JsString, JsString), ()>::with_scoped_mut(
            |value: JsString, name: JsString| {
                out.push((name.to_rust_string(), value.to_rust_string()));
            },
            |cb| self.raw_for_each(cb),
        );
        out
    }
}

impl Default for Headers {
    fn default() -> Self {
        Self::new()
    }
}

/// Typestate marker for a [`RequestInit`] whose HTTP method cannot carry a request body
/// (such as `GET` or `HEAD`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoBody;

/// Typestate marker for a [`RequestInit`] whose HTTP method permits attaching a request body
/// (such as `POST`, `PUT`, `PATCH`, `DELETE`, or `OPTIONS`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WithBody;

/// Typestate builder for the options object passed to [`fetch_with`].
///
/// `GET` and `HEAD` builders carry typestate [`NoBody`] and do not expose body-attaching methods,
/// catching browser `TypeError: Request with GET/HEAD method cannot have body` errors at compile
/// time:
///
/// ```compile_fail
/// use mires_web::RequestInit;
///
/// let _bad = RequestInit::get().body_str("invalid");
/// ```
///
/// ```compile_fail
/// use mires_web::RequestInit;
///
/// let _bad = RequestInit::head().body_str("invalid");
/// ```
#[derive(Clone)]
pub struct RequestInit<B = NoBody> {
    method: Option<Method>,
    headers: Vec<(String, String)>,
    body: Option<RequestBody>,
    credentials: Option<Credentials>,
    mode: Option<RequestMode>,
    cache: Option<CacheMode>,
    signal: Option<AbortSignal>,
    _body_state: PhantomData<B>,
}

#[derive(Clone)]
enum RequestBody {
    Str(String),
    Bytes(Vec<u8>),
    Js(JsValue),
}

impl Default for RequestInit<NoBody> {
    fn default() -> Self {
        Self::new()
    }
}

impl RequestInit<NoBody> {
    /// Creates an empty `RequestInit` builder (defaults to `GET` with no body).
    #[must_use]
    pub fn new() -> Self {
        Self::with_method(None)
    }

    /// Creates a `GET` request builder (forbids attaching a request body).
    #[must_use]
    pub fn get() -> Self {
        Self::with_method(Some(Method::Get))
    }

    /// Creates a `HEAD` request builder (forbids attaching a request body).
    #[must_use]
    pub fn head() -> Self {
        Self::with_method(Some(Method::Head))
    }

    /// Sets the HTTP request method for a bodyless request.
    ///
    /// To attach a request body, call [`method_with_body`](Self::method_with_body),
    /// [`try_method_with_body`](Self::try_method_with_body), or start with
    /// [`RequestInit::post`], [`RequestInit::put`], [`RequestInit::patch`],
    /// [`RequestInit::delete`], [`RequestInit::options`], [`RequestInit::custom`], or
    /// [`RequestInit::try_custom`].
    #[must_use]
    pub fn method(mut self, method: Method) -> Self {
        self.method = Some(method);
        self
    }

    /// Transitions this builder into [`WithBody`] using a body-capable [`BodyMethod`], preserving
    /// all headers, signal, credentials, mode, and cache settings already configured.
    ///
    /// Passing a general [`Method`] (such as `Method::Get` or `Method::Head`) is rejected at
    /// compile time; use [`try_method_with_body`](Self::try_method_with_body) when converting a
    /// dynamic [`Method`]:
    ///
    /// ```compile_fail
    /// use mires_web::{Method, RequestInit};
    ///
    /// let _bad = RequestInit::get().method_with_body(Method::Get).body_str("invalid");
    /// ```
    #[must_use]
    pub fn method_with_body(self, method: BodyMethod) -> RequestInit<WithBody> {
        RequestInit {
            method: Some(method.into_method()),
            headers: self.headers,
            body: None,
            credentials: self.credentials,
            mode: self.mode,
            cache: self.cache,
            signal: self.signal,
            _body_state: PhantomData,
        }
    }

    /// Checked transition into [`WithBody`] from a dynamic [`Method`], preserving all headers,
    /// signal, credentials, mode, and cache settings already configured.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidBodyMethod`] if `method` is `GET`, `HEAD` (including case-insensitive
    /// `Method::Custom("get")` / `Method::Custom("head")`), or an empty custom method.
    pub fn try_method_with_body(
        self,
        method: Method,
    ) -> Result<RequestInit<WithBody>, InvalidBodyMethod> {
        let body_method = BodyMethod::try_from(method)?;
        Ok(self.method_with_body(body_method))
    }
}

impl RequestInit<WithBody> {
    /// Creates a `POST` request builder that accepts a request body.
    #[must_use]
    pub fn post() -> Self {
        Self::with_method(Some(Method::Post))
    }

    /// Creates a `PUT` request builder that accepts a request body.
    #[must_use]
    pub fn put() -> Self {
        Self::with_method(Some(Method::Put))
    }

    /// Creates a `PATCH` request builder that accepts a request body.
    #[must_use]
    pub fn patch() -> Self {
        Self::with_method(Some(Method::Patch))
    }

    /// Creates a `DELETE` request builder that accepts an optional request body.
    #[must_use]
    pub fn delete() -> Self {
        Self::with_method(Some(Method::Delete))
    }

    /// Creates an `OPTIONS` request builder that accepts an optional request body.
    #[must_use]
    pub fn options() -> Self {
        Self::with_method(Some(Method::Options))
    }

    /// Creates a custom-method request builder that accepts a request body from a validated
    /// [`CustomBodyMethod`].
    ///
    /// Raw string tokens cannot bypass `GET`/`HEAD` validation:
    ///
    /// ```compile_fail
    /// use mires_web::RequestInit;
    ///
    /// let _bad = RequestInit::custom("GET").body_str("invalid");
    /// ```
    #[must_use]
    pub fn custom(method: CustomBodyMethod) -> Self {
        Self::with_method(Some(Method::Custom(method.as_str())))
    }

    /// Creates a custom-method request builder that accepts a request body after validating that
    /// `method` is neither empty nor `GET`/`HEAD` (ASCII case-insensitively).
    ///
    /// # Errors
    ///
    /// Returns [`InvalidBodyMethod`] if `method` is empty/whitespace or matches `GET` or `HEAD`
    /// ASCII case-insensitively.
    pub fn try_custom(method: &'static str) -> Result<Self, InvalidBodyMethod> {
        Ok(Self::custom(CustomBodyMethod::new(method)?))
    }

    /// Sets a UTF-8 string request body.
    #[must_use]
    pub fn body_str(mut self, body: impl Into<String>) -> Self {
        self.body = Some(RequestBody::Str(body.into()));
        self
    }

    /// Sets a raw binary request body (transmitted as a `Uint8Array`).
    #[must_use]
    pub fn body_bytes(mut self, bytes: &[u8]) -> Self {
        self.body = Some(RequestBody::Bytes(bytes.to_vec()));
        self
    }

    /// Sets a [`Blob`] request body.
    #[must_use]
    pub fn body_blob(mut self, blob: &Blob) -> Self {
        self.body = Some(RequestBody::Js(blob.as_value()));
        self
    }

    /// Sets a [`FormData`] multipart/form-data request body.
    #[must_use]
    pub fn body_form_data(mut self, form_data: &FormData) -> Self {
        self.body = Some(RequestBody::Js(form_data.as_value()));
        self
    }

    /// Sets a raw JavaScript request body (`JsString`, `JsUint8Array`, `FormData`, etc.).
    #[must_use]
    pub fn body_js(mut self, body: impl Into<JsValue>) -> Self {
        self.body = Some(RequestBody::Js(body.into()));
        self
    }

    fn ensure_json_content_type(&mut self) {
        if !self
            .headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        {
            self.headers
                .push(("content-type".to_string(), "application/json".to_string()));
        }
    }

    /// Serializes `body` via compiler-driven [`marshal_to_json_js`] (no `#[derive]` required)
    /// and sets `content-type: application/json` if no `content-type` header is already set.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if `JSON.stringify` fails.
    pub fn body_json<T: ?Sized>(mut self, body: &T) -> Result<Self, JsError> {
        let encoded = marshal_to_json_js(body)?;
        self.ensure_json_content_type();
        self.body = Some(RequestBody::Js(encoded.as_value()));
        Ok(self)
    }

    /// Alias for [`body_json`](Self::body_json).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if `JSON.stringify` fails.
    pub fn json<T: ?Sized>(self, payload: &T) -> Result<Self, JsError> {
        self.body_json(payload)
    }

    /// Serializes `body` via [`ToJs`] + `JSON.stringify` and sets `content-type: application/json`
    /// if no `content-type` header is already set.
    ///
    /// Use this variant when you want custom wire shapes controlled by `#[derive(ToJs)]`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if `JSON.stringify` fails.
    pub fn body_json_codec<T: ToJs + ?Sized>(mut self, body: &T) -> Result<Self, JsError> {
        let encoded = to_json_js(body)?;
        self.ensure_json_content_type();
        self.body = Some(RequestBody::Js(encoded.as_value()));
        Ok(self)
    }
}

impl<B> RequestInit<B> {
    fn with_method(method: Option<Method>) -> Self {
        Self {
            method,
            headers: Vec::new(),
            body: None,
            credentials: None,
            mode: None,
            cache: None,
            signal: None,
            _body_state: PhantomData,
        }
    }

    /// Appends a request header (`name: value`).
    ///
    /// Repeated calls with the same header name are preserved via `Headers.prototype.append`.
    #[must_use]
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Returns the queued request headers in insertion order.
    #[must_use]
    pub fn headers_list(&self) -> &[(String, String)] {
        &self.headers
    }

    /// Sets the Fetch credentials policy.
    #[must_use]
    pub fn credentials(mut self, policy: Credentials) -> Self {
        self.credentials = Some(policy);
        self
    }

    /// Sets the Fetch request mode.
    #[must_use]
    pub fn mode(mut self, mode: RequestMode) -> Self {
        self.mode = Some(mode);
        self
    }

    /// Sets the Fetch cache mode.
    #[must_use]
    pub fn cache(mut self, cache: CacheMode) -> Self {
        self.cache = Some(cache);
        self
    }

    /// Associates an [`AbortSignal`] so this request can be cancelled (`init.signal`).
    #[must_use]
    pub fn signal(mut self, signal: &AbortSignal) -> Self {
        self.signal = Some(*signal);
        self
    }

    fn into_js_object(self) -> JsValue {
        let init = JsObject::new();
        for (key, value) in [
            ("method", self.method.map(Method::as_str)),
            ("credentials", self.credentials.map(Credentials::as_str)),
            ("mode", self.mode.map(RequestMode::as_str)),
            ("cache", self.cache.map(CacheMode::as_str)),
        ] {
            if let Some(val) = value {
                let _ = init.set(key, JsValue::erase(val));
            }
        }
        if !self.headers.is_empty() {
            let hdrs = Headers::new();
            for (k, v) in &self.headers {
                hdrs.append(k, v);
            }
            let _ = init.set("headers", hdrs);
        }
        if let Some(signal) = self.signal {
            let _ = init.set("signal", signal);
        }
        if let Some(body) = self.body {
            let val = match body {
                RequestBody::Str(s) => JsValue::erase(s.as_str()),
                RequestBody::Bytes(bytes) => JsUint8Array::from_slice(&bytes).as_value(),
                RequestBody::Js(v) => v,
            };
            let _ = init.set("body", val);
        }
        init.as_value()
    }
}

impl Response {
    fn from_raw(val: JsValue) -> Self {
        Self(HostHandle::from_value(val), AffineResponse)
    }

    /// Returns `true` if the HTTP status is in `200..=299` (`response.ok`).
    #[must_use]
    pub fn ok(&self) -> bool {
        resp_ok(self.0.as_value())
    }

    /// Returns the numeric HTTP status code (`response.status`).
    #[must_use]
    pub fn status(&self) -> u16 {
        resp_status(self.0.as_value())
    }

    /// Returns the HTTP status reason text (`response.statusText`).
    #[must_use]
    pub fn status_text(&self) -> String {
        resp_status_text(self.0.as_value())
            .unwrap_or_default()
            .to_string()
    }

    /// Returns the final response URL (`response.url`).
    #[must_use]
    pub fn url(&self) -> String {
        resp_url(self.0.as_value()).unwrap_or_default().to_string()
    }

    /// Returns whether the response followed a redirect (`response.redirected`).
    #[must_use]
    pub fn redirected(&self) -> bool {
        resp_redirected(self.0.as_value())
    }

    /// Returns the response [`Headers`] object (`response.headers`).
    #[must_use]
    pub fn headers(&self) -> Headers {
        resp_headers(self.0.as_value())
    }

    /// Clones this response handle and its unread body stream via JavaScript `response.clone()`.
    #[must_use]
    pub fn clone_response(&self) -> Self {
        Self::from_raw(resp_clone(self.0.as_value()))
    }

    /// Reads the response body as a native [`JsString`] (`response.text()`), consuming `self`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the body stream fails to read.
    pub async fn js_text(self) -> Result<JsString, JsError> {
        let val = resp_text(self.0.as_value())
            .await
            .map_err(|err| crate::js_err_with_context("failed reading response text", err))?;
        val.try_read::<JsString>()
            .map_err(|_| JsError::new("response.text() did not resolve to a string"))
    }

    /// Reads the response body as a UTF-8 Rust [`String`] (`response.text()`), consuming `self`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the body stream fails to read.
    pub async fn text(self) -> Result<String, JsError> {
        self.js_text().await.map(JsString::to_rust_string)
    }

    /// Reads the response body as raw bytes (`response.arrayBuffer()`), consuming `self`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the body stream fails to read.
    pub async fn bytes(self) -> Result<Vec<u8>, JsError> {
        let buf = resp_array_buffer(self.0.as_value())
            .await
            .map_err(|err| crate::js_err_with_context("failed reading response bytes", err))?;
        Ok(uint8_array_from_buffer(buf).to_vec())
    }

    /// Reads the response body as a [`Blob`] (`response.blob()`), consuming `self`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the body stream fails to read.
    pub async fn blob(self) -> Result<Blob, JsError> {
        let val = resp_blob(self.0.as_value())
            .await
            .map_err(|err| crate::js_err_with_context("failed reading response blob", err))?;
        Ok(Blob::from_value_unchecked(val))
    }

    /// Parses the response body as a raw JSON [`JsValue`] (`response.json()`), consuming `self`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if reading or JSON parsing fails.
    pub async fn json_value(self) -> Result<JsValue, JsError> {
        resp_json(self.0.as_value())
            .await
            .map_err(|err| crate::js_err_with_context("failed parsing JSON response", err))
    }

    /// Parses the response body as JSON and unmarshals `T` via compiler-driven
    /// [`marshal_from_js_json`] (no `#[derive]` required, matching [`RequestInit::body_json`]'s
    /// JSON wire format), consuming `self`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if reading, JSON parsing, or unmarshaling fails.
    pub async fn json<T>(self) -> Result<T, JsError> {
        let value = self.json_value().await?;
        marshal_from_js_json(value)
    }

    /// Parses the response body as JSON and decodes `T` via [`FromJs`], consuming `self`.
    ///
    /// Use this variant when you want custom wire shapes controlled by `#[derive(FromJs)]`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if reading, JSON parsing, or [`FromJs`] decoding fails.
    pub async fn json_codec<T: FromJs>(self) -> Result<T, JsError> {
        let value = self.json_value().await?;
        T::from_js(value)
    }

    /// Fails with a descriptive [`JsError`] including status code and body text if `!self.ok()`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] when `self.status()` is outside `200..=299`.
    pub async fn error_for_status(self) -> Result<Self, JsError> {
        if self.ok() {
            return Ok(self);
        }
        let status = self.status();
        let body = self.text().await.unwrap_or_default();
        Err(http_status_error(status, &body))
    }
}

/// Sends an HTTP `GET` request via the browser `fetch(url)` API.
///
/// # Errors
///
/// Returns [`JsError`] on network failure or aborted request.
pub async fn fetch(url: &str) -> Result<Response, JsError> {
    let val = js_fetch_url(url)
        .await
        .map_err(|err| crate::js_err_with_context("fetch failed", err))?;
    Ok(Response::from_raw(val))
}

/// Sends an HTTP request via `fetch(url, init)`.
///
/// # Errors
///
/// Returns [`JsError`] on network failure or aborted request.
pub async fn fetch_with<B>(url: &str, init: RequestInit<B>) -> Result<Response, JsError> {
    let init_obj = init.into_js_object();
    let val = js_fetch_with(url, init_obj)
        .await
        .map_err(|err| crate::js_err_with_context("fetch failed", err))?;
    Ok(Response::from_raw(val))
}

async fn fetch_json_with<B, Resp>(url: &str, init: RequestInit<B>) -> Result<Resp, JsError> {
    fetch_with(url, init)
        .await?
        .error_for_status()
        .await?
        .json::<Resp>()
        .await
}

async fn fetch_json_with_codec<B, Resp: FromJs>(
    url: &str,
    init: RequestInit<B>,
) -> Result<Resp, JsError> {
    fetch_with(url, init)
        .await?
        .error_for_status()
        .await?
        .json_codec::<Resp>()
        .await
}

/// Performs an HTTP `GET`, verifies a 2xx status, and decodes the JSON response via
/// compiler-driven [`marshal_from_js_json`] (no `#[derive]` required).
///
/// # Errors
///
/// Returns [`JsError`] on network failure, non-2xx HTTP status, or JSON decoding failure.
pub async fn get_json<T>(url: &str) -> Result<T, JsError> {
    fetch(url)
        .await?
        .error_for_status()
        .await?
        .json::<T>()
        .await
}

/// Performs an HTTP `GET`, verifies a 2xx status, and decodes the JSON response via [`FromJs`].
///
/// # Errors
///
/// Returns [`JsError`] on network failure, non-2xx HTTP status, or JSON decoding failure.
pub async fn get_json_codec<T: FromJs>(url: &str) -> Result<T, JsError> {
    fetch(url)
        .await?
        .error_for_status()
        .await?
        .json_codec::<T>()
        .await
}

/// Performs an HTTP `POST` with a JSON body marshaled via compiler-driven [`marshal_to_json_js`],
/// verifies a 2xx status, and decodes `R` via [`marshal_from_js_json`] (no `#[derive]` required).
///
/// # Errors
///
/// Returns [`JsError`] on serialization failure, network error, non-2xx status, or decode failure.
pub async fn post_json<B: ?Sized, R>(url: &str, body: &B) -> Result<R, JsError> {
    let init = RequestInit::post().body_json(body)?;
    fetch_json_with(url, init).await
}

/// Performs an HTTP `POST` with a [`ToJs`] JSON body, verifies a 2xx status, and decodes `R`
/// via [`FromJs`].
///
/// # Errors
///
/// Returns [`JsError`] on serialization failure, network error, non-2xx status, or decode failure.
pub async fn post_json_codec<B: ToJs + ?Sized, R: FromJs>(
    url: &str,
    body: &B,
) -> Result<R, JsError> {
    let init = RequestInit::post().body_json_codec(body)?;
    fetch_json_with_codec(url, init).await
}

/// Performs an HTTP `PUT` with a JSON body marshaled via compiler-driven [`marshal_to_json_js`],
/// verifies a 2xx status, and decodes `R` via [`marshal_from_js_json`] (no `#[derive]` required).
///
/// # Errors
///
/// Returns [`JsError`] on serialization failure, network error, non-2xx status, or decode failure.
pub async fn put_json<B: ?Sized, R>(url: &str, body: &B) -> Result<R, JsError> {
    let init = RequestInit::put().body_json(body)?;
    fetch_json_with(url, init).await
}

/// Performs an HTTP `PUT` with a [`ToJs`] JSON body, verifies a 2xx status, and decodes `R`
/// via [`FromJs`].
///
/// # Errors
///
/// Returns [`JsError`] on serialization failure, network error, non-2xx status, or decode failure.
pub async fn put_json_codec<B: ToJs + ?Sized, R: FromJs>(
    url: &str,
    body: &B,
) -> Result<R, JsError> {
    let init = RequestInit::put().body_json_codec(body)?;
    fetch_json_with_codec(url, init).await
}

/// Performs an HTTP `DELETE`, verifies a 2xx status, and decodes `R` via compiler-driven
/// [`marshal_from_js_json`] (no `#[derive]` required).
///
/// # Errors
///
/// Returns [`JsError`] on network error, non-2xx status, or decode failure.
pub async fn delete_json<R>(url: &str) -> Result<R, JsError> {
    fetch_json_with(url, RequestInit::delete()).await
}

/// Performs an HTTP `DELETE`, verifies a 2xx status, and decodes `R` via [`FromJs`].
///
/// # Errors
///
/// Returns [`JsError`] on network error, non-2xx status, or decode failure.
pub async fn delete_json_codec<R: FromJs>(url: &str) -> Result<R, JsError> {
    fetch_json_with_codec(url, RequestInit::delete()).await
}

fn http_status_error(status: u16, body: &str) -> JsError {
    let mut out = String::with_capacity(16 + body.len());
    out.push_str("HTTP ");
    let mut n = status;
    let mut digits = [0u8; 5];
    let mut len = 0usize;
    loop {
        digits[len] = b'0' + (n % 10) as u8;
        len += 1;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    while len > 0 {
        len -= 1;
        out.push(digits[len] as char);
    }
    if !body.is_empty() {
        out.push_str(": ");
        out.push_str(body);
    }
    JsError::new(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn body_method_rejects_get_head_and_empty_case_insensitively() {
        for forbidden in [
            Method::Get,
            Method::Head,
            Method::Custom("GET"),
            Method::Custom("get"),
            Method::Custom("GeT"),
            Method::Custom(" get "),
            Method::Custom("HEAD"),
            Method::Custom("head"),
            Method::Custom("HeAd"),
            Method::Custom(" HEAD\t"),
            Method::Custom(""),
            Method::Custom("   "),
        ] {
            assert!(
                !forbidden.allows_body(),
                "method `{}` must not allow body",
                forbidden.as_str()
            );
            assert!(
                BodyMethod::try_from(forbidden).is_err(),
                "TryFrom<Method> must reject `{}`",
                forbidden.as_str()
            );
            assert!(
                RequestInit::get().try_method_with_body(forbidden).is_err(),
                "try_method_with_body must reject `{}`",
                forbidden.as_str()
            );
        }

        for forbidden_raw in ["GET", "get", "Get", "HEAD", "head", "Head", "", "  "] {
            let err = CustomBodyMethod::new(forbidden_raw).unwrap_err();
            assert_eq!(err.method(), forbidden_raw);
            assert!(BodyMethod::try_custom(forbidden_raw).is_err());
            assert!(RequestInit::try_custom(forbidden_raw).is_err());
        }
    }

    #[test]
    fn body_method_accepts_valid_methods_and_preserves_builder_state() {
        for allowed in [
            Method::Post,
            Method::Put,
            Method::Patch,
            Method::Delete,
            Method::Options,
            Method::Custom("PURGE"),
            Method::Custom("PROPFIND"),
            Method::Custom("GETTER"),
            Method::Custom("HEADER"),
        ] {
            assert!(allowed.allows_body());
            let bm = BodyMethod::try_from(allowed).expect("valid body method");
            assert_eq!(Method::from(bm), allowed);
            assert_eq!(bm.as_str(), allowed.as_str());
        }

        let init = RequestInit::get()
            .header("x-req", "1")
            .try_method_with_body(Method::Custom("REPORT"))
            .expect("REPORT may carry a body")
            .body_str("query");
        assert_eq!(init.method, Some(Method::Custom("REPORT")));
        assert_eq!(
            init.headers_list(),
            &[(String::from("x-req"), String::from("1"))]
        );

        let custom = RequestInit::try_custom("SEARCH")
            .expect("SEARCH may carry a body")
            .body_str("term");
        assert_eq!(custom.method, Some(Method::Custom("SEARCH")));

        let custom_method = CustomBodyMethod::new("PROPFIND").unwrap();
        let via_custom = RequestInit::custom(custom_method).body_str("<xml/>");
        assert_eq!(via_custom.method, Some(Method::Custom("PROPFIND")));
    }
}
