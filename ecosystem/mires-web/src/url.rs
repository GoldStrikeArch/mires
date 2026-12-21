//! Browser `URL` and `URLSearchParams` bindings.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use mires::{js_bindings, JsArray, JsError, JsFn, JsString, JsValue};

use crate::blob::Blob;

js_bindings! {
    /// An opaque browser `URL` handle.
    #[js(ts = "URL", js_name = "URL")]
    pub type Url;

    /// An opaque browser `URLSearchParams` handle.
    #[js(ts = "URLSearchParams", js_name = "URLSearchParams")]
    pub type UrlSearchParams;

    #[js(rename_all = "camelCase")]
    impl Url {
        #[js(constructor, fallible)]
        fn raw_parse(input: &str) -> Result<Self, JsValue>;

        #[js(constructor, fallible)]
        fn raw_parse_with_base(input: &str, base: &str) -> Result<Self, JsValue>;

        #[js(getter = "href")]
        fn raw_href(self) -> &'static str;

        /// Sets `url.href`.
        #[js(setter)]
        pub fn set_href(self, href: &str);

        #[js(getter = "origin")]
        fn raw_origin(self) -> &'static str;

        #[js(getter = "protocol")]
        fn raw_protocol(self) -> &'static str;

        /// Sets `url.protocol`.
        #[js(setter)]
        pub fn set_protocol(self, protocol: &str);

        #[js(getter = "host")]
        fn raw_host(self) -> &'static str;

        /// Sets `url.host`.
        #[js(setter)]
        pub fn set_host(self, host: &str);

        #[js(getter = "hostname")]
        fn raw_hostname(self) -> &'static str;

        /// Sets `url.hostname`.
        #[js(setter)]
        pub fn set_hostname(self, hostname: &str);

        #[js(getter = "port")]
        fn raw_port(self) -> &'static str;

        /// Sets `url.port`.
        #[js(setter)]
        pub fn set_port(self, port: &str);

        #[js(getter = "pathname")]
        fn raw_pathname(self) -> &'static str;

        /// Sets `url.pathname`.
        #[js(setter)]
        pub fn set_pathname(self, pathname: &str);

        #[js(getter = "search")]
        fn raw_search(self) -> &'static str;

        /// Sets `url.search`.
        #[js(setter)]
        pub fn set_search(self, search: &str);

        #[js(getter = "hash")]
        fn raw_hash(self) -> &'static str;

        /// Sets `url.hash`.
        #[js(setter)]
        pub fn set_hash(self, hash: &str);

        /// Returns the live [`UrlSearchParams`] for this URL (`url.searchParams`).
        #[must_use]
        #[js(getter)]
        pub fn search_params(self) -> UrlSearchParams;

        #[js(static_method = "createObjectURL")]
        fn raw_create_object_url(blob: Blob) -> &'static str;

        /// Releases an object URL previously created by [`create_object_url`](Self::create_object_url)
        /// (`URL.revokeObjectURL(url)`).
        #[js(static_method = "revokeObjectURL")]
        pub fn revoke_object_url(url: &str);
    }

    #[js(rename_all = "camelCase")]
    impl UrlSearchParams {
        /// Creates an empty `URLSearchParams` (`new URLSearchParams()`).
        #[must_use]
        #[js(constructor)]
        pub fn new() -> Self;

        /// Parses a query string (with or without leading `?`) (`new URLSearchParams(query)`).
        #[must_use]
        #[js(constructor)]
        pub fn from_str(query: &str) -> Self;

        #[js(method = "get", nullable)]
        fn raw_get(self, name: &str) -> Option<&'static str>;

        #[js(method = "getAll")]
        fn raw_get_all(self, name: &str) -> JsArray<JsValue>;

        /// Sets the value associated with `name`, replacing any existing values (`params.set`).
        pub fn set(self, name: &str, value: &str);

        /// Appends a new `(name, value)` pair (`params.append`).
        pub fn append(self, name: &str, value: &str);

        /// Deletes all entries matching `name` (`params.delete`).
        pub fn delete(self, name: &str);

        /// Returns whether `name` is present (`params.has`).
        #[must_use]
        pub fn has(self, name: &str) -> bool;

        #[js(method = "forEach")]
        fn raw_for_each(self, cb: JsFn<(JsString, JsString), ()>);

        #[js(method = "toString")]
        fn raw_to_string(self) -> &'static str;
    }
}

impl Url {
    /// Parses an absolute URL string (`new URL(input)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if `input` is not a valid URL.
    pub fn parse(input: &str) -> Result<Self, JsError> {
        Self::raw_parse(input).map_err(|err| crate::js_err("invalid URL", err))
    }

    /// Parses a relative or absolute URL against `base` (`new URL(input, base)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if `input` or `base` is not a valid URL.
    pub fn parse_with_base(input: &str, base: &str) -> Result<Self, JsError> {
        Self::raw_parse_with_base(input, base).map_err(|err| crate::js_err("invalid URL", err))
    }

    /// Creates a `blob:` object URL backed by `blob` (`URL.createObjectURL(blob)`).
    #[must_use]
    pub fn create_object_url(blob: &Blob) -> String {
        Self::raw_create_object_url(*blob).to_string()
    }

    /// Returns the full serialized URL (`url.href`).
    #[must_use]
    pub fn href(self) -> String {
        self.raw_href().to_string()
    }

    /// Returns the serialized origin (`url.origin`).
    #[must_use]
    pub fn origin(self) -> String {
        self.raw_origin().to_string()
    }

    /// Returns the scheme with trailing colon (`url.protocol`, e.g. `"https:"`).
    #[must_use]
    pub fn protocol(self) -> String {
        self.raw_protocol().to_string()
    }

    /// Returns `hostname` plus `:port` when present (`url.host`).
    #[must_use]
    pub fn host(self) -> String {
        self.raw_host().to_string()
    }

    /// Returns the host without port (`url.hostname`).
    #[must_use]
    pub fn hostname(self) -> String {
        self.raw_hostname().to_string()
    }

    /// Returns the port string, or empty if default (`url.port`).
    #[must_use]
    pub fn port(self) -> String {
        self.raw_port().to_string()
    }

    /// Returns the path segment (`url.pathname`).
    #[must_use]
    pub fn pathname(self) -> String {
        self.raw_pathname().to_string()
    }

    /// Returns the query string including leading `?` if non-empty (`url.search`).
    #[must_use]
    pub fn search(self) -> String {
        self.raw_search().to_string()
    }

    /// Returns the fragment including leading `#` if non-empty (`url.hash`).
    #[must_use]
    pub fn hash(self) -> String {
        self.raw_hash().to_string()
    }
}

impl Default for UrlSearchParams {
    fn default() -> Self {
        Self::new()
    }
}

impl UrlSearchParams {
    /// Returns the first value associated with `name` (`params.get(name)`).
    #[must_use]
    pub fn get(self, name: &str) -> Option<String> {
        self.raw_get(name).map(str::to_string)
    }

    /// Returns all values associated with `name` (`params.getAll(name)`).
    #[must_use]
    pub fn get_all(self, name: &str) -> Vec<String> {
        let arr = self.raw_get_all(name);
        let len = arr.len();
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            if let Ok(s) = arr.get(i).try_read::<JsString>() {
                out.push(s.to_rust_string());
            }
        }
        out
    }

    /// Invokes `f(name, value)` for each entry in order (`params.forEach`).
    pub fn for_each(self, mut f: impl FnMut(&str, &str)) {
        // JS `URLSearchParams.prototype.forEach` passes `(value, key)` — swap to `(name, value)`.
        JsFn::<(JsString, JsString), ()>::with_scoped_mut(
            |value: JsString, name: JsString| {
                let k = name.to_rust_string();
                let v = value.to_rust_string();
                f(&k, &v);
            },
            |cb| self.raw_for_each(cb),
        );
    }

    /// Collects all `(name, value)` pairs in order.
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

    /// Serializes these parameters as an `application/x-www-form-urlencoded` query string
    /// (`params.toString()`).
    #[must_use]
    #[expect(
        clippy::inherent_to_string,
        reason = "inherent to_string works in no_std without importing ToString or pulling core::fmt into JS bundles"
    )]
    pub fn to_string(self) -> String {
        self.raw_to_string().to_string()
    }
}
