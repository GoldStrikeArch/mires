//! Typed async Fetch API bindings with zero-`serde` [`ToJs`]/[`FromJs`] JSON helpers.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use mires::{
    js_bindings, js_exception_message, js_opaque, to_json_js, FromJs, HostHandle, JsError,
    JsObject, JsString, JsUint8Array, JsValue, Promise, ToJs,
};

/// HTTP request method accepted by [`RequestInit::method`].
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
}

/// An opaque browser `Headers` handle.
#[js_opaque(ts = "Headers")]
#[derive(Clone, Copy)]
pub struct Headers(pub HostHandle);

impl Headers {
    /// Allocates an empty `Headers` object (`new Headers()`).
    #[must_use]
    pub fn new() -> Self {
        headers_new()
    }

    /// Appends a header value (`headers.append(name, value)`).
    pub fn append(self, name: &str, value: &str) {
        headers_append(self, name, value);
    }

    /// Sets or replaces a header value (`headers.set(name, value)`).
    pub fn set(self, name: &str, value: &str) {
        headers_set(self, name, value);
    }

    /// Reads a header value (`headers.get(name)`).
    #[must_use]
    pub fn get(self, name: &str) -> Option<String> {
        headers_get(self, name).map(str::to_string)
    }

    /// Checks whether a header is present (`headers.has(name)`).
    #[must_use]
    pub fn has(self, name: &str) -> bool {
        headers_has(self, name)
    }

    /// Removes a header (`headers.delete(name)`).
    pub fn delete(self, name: &str) {
        headers_delete(self, name);
    }
}

impl Default for Headers {
    fn default() -> Self {
        Self::new()
    }
}

/// Builder for the options object passed to [`fetch_with`].
#[derive(Clone, Default)]
pub struct RequestInit {
    method: Option<Method>,
    headers: Vec<(String, String)>,
    body: Option<RequestBody>,
    credentials: Option<&'static str>,
    mode: Option<&'static str>,
    cache: Option<&'static str>,
}

#[derive(Clone)]
enum RequestBody {
    Str(String),
    Js(JsValue),
}

impl RequestInit {
    /// Creates an empty `RequestInit` builder (defaults to `GET` with no body).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the HTTP request method.
    #[must_use]
    pub fn method(mut self, method: Method) -> Self {
        self.method = Some(method);
        self
    }

    /// Adds a request header (`name: value`).
    #[must_use]
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Sets a UTF-8 string request body.
    #[must_use]
    pub fn body_str(mut self, body: impl Into<String>) -> Self {
        self.body = Some(RequestBody::Str(body.into()));
        self
    }

    /// Sets a raw JavaScript request body (`JsString`, `JsUint8Array`, `FormData`, etc.).
    #[must_use]
    pub fn body_js(mut self, body: impl Into<JsValue>) -> Self {
        self.body = Some(RequestBody::Js(body.into()));
        self
    }

    /// Serializes `payload` via [`ToJs`] + `JSON.stringify` and sets `content-type: application/json`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if `JSON.stringify` fails.
    pub fn json<T: ToJs + ?Sized>(mut self, payload: &T) -> Result<Self, JsError> {
        let encoded = to_json_js(payload)?;
        self.headers
            .push(("content-type".to_string(), "application/json".to_string()));
        self.body = Some(RequestBody::Js(encoded.as_value()));
        Ok(self)
    }

    /// Sets the Fetch credentials policy (`"omit"`, `"same-origin"`, or `"include"`).
    #[must_use]
    pub fn credentials(mut self, policy: &'static str) -> Self {
        self.credentials = Some(policy);
        self
    }

    /// Sets the Fetch request mode (`"cors"`, `"no-cors"`, `"same-origin"`).
    #[must_use]
    pub fn mode(mut self, mode: &'static str) -> Self {
        self.mode = Some(mode);
        self
    }

    /// Sets the Fetch cache mode (`"default"`, `"no-store"`, `"reload"`, `"no-cache"`, etc.).
    #[must_use]
    pub fn cache(mut self, cache: &'static str) -> Self {
        self.cache = Some(cache);
        self
    }

    fn into_js_object(self) -> JsValue {
        let init = JsObject::new();
        if let Some(method) = self.method {
            let _ = init.set("method", JsValue::erase(method.as_str()));
        }
        if !self.headers.is_empty() {
            let hdrs = JsObject::new();
            for (k, v) in &self.headers {
                let _ = hdrs.set(k, JsValue::erase(v.as_str()));
            }
            let _ = init.set("headers", hdrs);
        }
        if let Some(body) = self.body {
            match body {
                RequestBody::Str(s) => {
                    let _ = init.set("body", JsValue::erase(s.as_str()));
                }
                RequestBody::Js(val) => {
                    let _ = init.set("body", val);
                }
            }
        }
        if let Some(credentials) = self.credentials {
            let _ = init.set("credentials", JsValue::erase(credentials));
        }
        if let Some(mode) = self.mode {
            let _ = init.set("mode", JsValue::erase(mode));
        }
        if let Some(cache) = self.cache {
            let _ = init.set("cache", JsValue::erase(cache));
        }
        init.as_value()
    }
}

/// An opaque browser Fetch `Response` handle.
#[js_opaque(ts = "Response")]
#[derive(Clone, Copy)]
pub struct Response(pub HostHandle);

impl Response {
    /// Returns `true` if the HTTP status is in `200..=299` (`response.ok`).
    #[must_use]
    pub fn ok(self) -> bool {
        resp_ok(self)
    }

    /// Returns the numeric HTTP status code (`response.status`).
    #[must_use]
    pub fn status(self) -> u16 {
        resp_status(self)
    }

    /// Returns the HTTP status reason text (`response.statusText`).
    #[must_use]
    pub fn status_text(self) -> String {
        resp_status_text(self).unwrap_or_default().to_string()
    }

    /// Returns the final response URL (`response.url`).
    #[must_use]
    pub fn url(self) -> String {
        resp_url(self).unwrap_or_default().to_string()
    }

    /// Returns whether the response followed a redirect (`response.redirected`).
    #[must_use]
    pub fn redirected(self) -> bool {
        resp_redirected(self)
    }

    /// Returns the response [`Headers`] object (`response.headers`).
    #[must_use]
    pub fn headers(self) -> Headers {
        resp_headers(self)
    }

    /// Reads the response body as a native [`JsString`] (`response.text()`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the body stream fails to read.
    pub async fn js_text(self) -> Result<JsString, JsError> {
        let val = resp_text(self)
            .await
            .map_err(|err| fetch_err("failed reading response text", err))?;
        val.try_read::<JsString>()
            .map_err(|_| JsError::new("response.text() did not resolve to a string"))
    }

    /// Reads the response body as a UTF-8 Rust [`String`] (`response.text()`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the body stream fails to read.
    pub async fn text(self) -> Result<String, JsError> {
        self.js_text().await.map(JsString::to_rust_string)
    }

    /// Reads the response body as raw bytes (`response.arrayBuffer()`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the body stream fails to read.
    pub async fn bytes(self) -> Result<Vec<u8>, JsError> {
        let buf = resp_array_buffer(self)
            .await
            .map_err(|err| fetch_err("failed reading response bytes", err))?;
        Ok(uint8_array_from_buffer(buf).to_vec())
    }

    /// Parses the response body as a raw JSON [`JsValue`] (`response.json()`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if reading or JSON parsing fails.
    pub async fn json_value(self) -> Result<JsValue, JsError> {
        resp_json(self)
            .await
            .map_err(|err| fetch_err("failed parsing JSON response", err))
    }

    /// Parses the response body as JSON and decodes `T` via [`FromJs`] (zero `serde`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if reading, JSON parsing, or [`FromJs`] decoding fails.
    pub async fn json<T: FromJs>(self) -> Result<T, JsError> {
        let value = self.json_value().await?;
        T::from_js(value).map_err(JsError::from)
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
        .map_err(|err| fetch_err("fetch failed", err))?;
    Ok(Response::from_value_unchecked(val))
}

/// Sends an HTTP request via `fetch(url, init)`.
///
/// # Errors
///
/// Returns [`JsError`] on network failure or aborted request.
pub async fn fetch_with(url: &str, init: RequestInit) -> Result<Response, JsError> {
    let init_obj = init.into_js_object();
    let val = js_fetch_with(url, init_obj)
        .await
        .map_err(|err| fetch_err("fetch failed", err))?;
    Ok(Response::from_value_unchecked(val))
}

/// Performs an HTTP `GET`, verifies a 2xx status, and decodes the JSON response via [`FromJs`].
///
/// # Errors
///
/// Returns [`JsError`] on network failure, non-2xx HTTP status, or JSON decoding failure.
pub async fn get_json<T: FromJs>(url: &str) -> Result<T, JsError> {
    let resp = fetch(url).await?.error_for_status().await?;
    resp.json::<T>().await
}

/// Performs an HTTP `POST` with a [`ToJs`] JSON body, verifies a 2xx status, and decodes `Resp`
/// via [`FromJs`].
///
/// # Errors
///
/// Returns [`JsError`] on serialization failure, network error, non-2xx status, or decode failure.
pub async fn post_json<Req: ToJs + ?Sized, Resp: FromJs>(
    url: &str,
    body: &Req,
) -> Result<Resp, JsError> {
    let init = RequestInit::new().method(Method::Post).json(body)?;
    let resp = fetch_with(url, init).await?.error_for_status().await?;
    resp.json::<Resp>().await
}

/// Performs an HTTP `PUT` with a [`ToJs`] JSON body, verifies a 2xx status, and decodes `Resp`
/// via [`FromJs`].
///
/// # Errors
///
/// Returns [`JsError`] on serialization failure, network error, non-2xx status, or decode failure.
pub async fn put_json<Req: ToJs + ?Sized, Resp: FromJs>(
    url: &str,
    body: &Req,
) -> Result<Resp, JsError> {
    let init = RequestInit::new().method(Method::Put).json(body)?;
    let resp = fetch_with(url, init).await?.error_for_status().await?;
    resp.json::<Resp>().await
}

/// Performs an HTTP `DELETE`, verifies a 2xx status, and decodes `Resp` via [`FromJs`].
///
/// # Errors
///
/// Returns [`JsError`] on network error, non-2xx status, or decode failure.
pub async fn delete_json<Resp: FromJs>(url: &str) -> Result<Resp, JsError> {
    let init = RequestInit::new().method(Method::Delete);
    let resp = fetch_with(url, init).await?.error_for_status().await?;
    resp.json::<Resp>().await
}

fn fetch_err(prefix: &str, err: JsValue) -> JsError {
    let detail = js_exception_message(err);
    if detail.is_empty() {
        return JsError::new(prefix);
    }
    let mut out = String::with_capacity(prefix.len() + 2 + detail.len());
    out.push_str(prefix);
    out.push_str(": ");
    out.push_str(&detail);
    JsError::new(out)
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

js_bindings! {
    #[js(new = "Headers")]
    fn headers_new() -> Headers;

    #[js(method = "append")]
    fn headers_append(h: Headers, name: &str, value: &str);

    #[js(method = "set")]
    fn headers_set(h: Headers, name: &str, value: &str);

    #[js(method = "get", nullable)]
    fn headers_get(h: Headers, name: &str) -> Option<&'static str>;

    #[js(method = "has")]
    fn headers_has(h: Headers, name: &str) -> bool;

    #[js(method = "delete")]
    fn headers_delete(h: Headers, name: &str);

    #[js(global, call = "fetch")]
    fn js_fetch_url(url: &str) -> Promise;

    #[js(global, call = "fetch")]
    fn js_fetch_with(url: &str, init: JsValue) -> Promise;

    #[js(get = "ok")]
    fn resp_ok(resp: Response) -> bool;

    #[js(get = "status")]
    fn resp_status(resp: Response) -> u16;

    #[js(get = "statusText", nullable)]
    fn resp_status_text(resp: Response) -> Option<&'static str>;

    #[js(get = "url", nullable)]
    fn resp_url(resp: Response) -> Option<&'static str>;

    #[js(get = "redirected")]
    fn resp_redirected(resp: Response) -> bool;

    #[js(get = "headers")]
    fn resp_headers(resp: Response) -> Headers;

    #[js(method = "text")]
    fn resp_text(resp: Response) -> Promise;

    #[js(method = "json")]
    fn resp_json(resp: Response) -> Promise;

    #[js(method = "arrayBuffer")]
    fn resp_array_buffer(resp: Response) -> Promise;

    #[js(new = "Uint8Array")]
    fn uint8_array_from_buffer(buffer: JsValue) -> JsUint8Array;
}
