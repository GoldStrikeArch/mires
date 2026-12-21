//! Browser `Navigator`, async `Clipboard`, and `MediaQueryList` bindings.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use mires::{js_bindings, JsArray, JsError, JsString, JsValue, Promise};

use crate::events::{Event, EventListener, EventTarget};

js_bindings! {
    /// An opaque browser `Navigator` handle (`window.navigator`).
    #[js(ts = "Navigator")]
    pub type Navigator;

    /// An opaque browser async `Clipboard` handle (`navigator.clipboard`).
    #[js(ts = "Clipboard")]
    pub type Clipboard;

    /// An opaque browser `MediaQueryList` handle (`window.matchMedia(query)`).
    #[js(ts = "MediaQueryList")]
    pub type MediaQueryList;

    /// Returns the browser `navigator` global object.
    #[must_use]
    #[js(global, get = "navigator")]
    pub fn navigator() -> Navigator;

    #[js(rename_all = "camelCase")]
    impl Navigator {
        #[js(getter = "userAgent")]
        fn raw_user_agent(self) -> &'static str;

        #[js(getter = "language", nullable)]
        fn raw_language(self) -> Option<&'static str>;

        #[js(getter = "languages", nullable)]
        fn raw_languages(self) -> Option<JsArray<JsValue>>;

        /// Returns whether the browser reports network connectivity (`navigator.onLine`).
        #[must_use]
        #[js(getter)]
        pub fn on_line(self) -> bool;

        /// Returns the number of logical processor cores (`navigator.hardwareConcurrency`).
        #[must_use]
        #[js(getter)]
        pub fn hardware_concurrency(self) -> u32;

        /// Returns the async [`Clipboard`] API handle (`navigator.clipboard`), or `None` in
        /// insecure contexts where the browser hides clipboard access.
        #[must_use]
        #[js(getter, nullable)]
        pub fn clipboard(self) -> Option<Clipboard>;
    }

    #[js(rename_all = "camelCase")]
    impl Clipboard {
        #[js(method = "writeText")]
        fn raw_write_text(self, text: &str) -> Promise;

        #[js(method = "readText")]
        fn raw_read_text(self) -> Promise;
    }

    #[js(rename_all = "camelCase")]
    impl MediaQueryList {
        /// Returns `true` when the document currently matches the media query (`mql.matches`).
        #[must_use]
        #[js(getter)]
        pub fn matches(self) -> bool;

        #[js(getter = "media")]
        fn raw_media(self) -> &'static str;
    }
}

impl Navigator {
    /// Returns the browser user-agent string (`navigator.userAgent`).
    #[must_use]
    pub fn user_agent(self) -> String {
        self.raw_user_agent().to_string()
    }

    /// Returns the preferred UI language tag (`navigator.language`, e.g. `"en-US"`).
    #[must_use]
    pub fn language(self) -> String {
        self.raw_language().unwrap_or_default().to_string()
    }

    /// Returns the ordered list of preferred languages (`navigator.languages`).
    #[must_use]
    pub fn languages(self) -> Vec<String> {
        let Some(arr) = self.raw_languages() else {
            return Vec::new();
        };
        let len = arr.len();
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            if let Ok(s) = arr.get(i).try_read::<JsString>() {
                out.push(s.to_rust_string());
            }
        }
        out
    }
}

impl Clipboard {
    /// Writes UTF-8 `text` to the system clipboard (`navigator.clipboard.writeText(text)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if clipboard write permission is denied or the document lacks focus.
    pub async fn write_text(self, text: &str) -> Result<(), JsError> {
        self.raw_write_text(text)
            .await
            .map(|_| ())
            .map_err(|err| crate::js_err_with_context("clipboard write failed", err))
    }

    /// Reads UTF-8 text from the system clipboard (`navigator.clipboard.readText()`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if clipboard read permission is denied or the result is not a string.
    pub async fn read_text(self) -> Result<String, JsError> {
        let val = self
            .raw_read_text()
            .await
            .map_err(|err| crate::js_err_with_context("clipboard read failed", err))?;
        val.try_read::<JsString>()
            .map(JsString::to_rust_string)
            .map_err(|_| JsError::new("clipboard.readText() did not resolve to a string"))
    }
}

impl EventTarget for MediaQueryList {
    #[inline]
    fn as_event_target(self) -> JsValue {
        self.as_value()
    }
}

impl MediaQueryList {
    /// Returns the serialized media query string (`mql.media`).
    #[must_use]
    pub fn media(self) -> String {
        self.raw_media().to_string()
    }

    /// Subscribes to media-query `"change"` events, returning an RAII [`EventListener`].
    pub fn on_change(self, handler: impl FnMut(Event) + 'static) -> EventListener {
        EventListener::attach_disposable(self, "change", handler)
    }
}
