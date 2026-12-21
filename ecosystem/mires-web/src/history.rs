//! Browser History API (`window.history`) with compiler-driven typed state helpers and `popstate`
//! subscriptions.

use mires::{js_bindings, marshal_from_js, marshal_to_js, FromJs, JsError, JsValue, ToJs};

use crate::events::{Event, EventListener};
use crate::window::window;

js_bindings! {
    /// An opaque browser `History` handle (`window.history`).
    #[js(ts = "History")]
    pub type History;

    /// Returns `window.history`.
    #[must_use]
    #[js(global, get = "history")]
    pub fn history() -> History;

    impl History {
        /// Returns the number of entries in the session history (`history.length`).
        #[must_use]
        #[js(getter = "length")]
        pub fn len(self) -> usize;

        /// Returns the raw current history state (`history.state`).
        #[must_use]
        #[js(getter)]
        pub fn state(self) -> JsValue;

        /// Navigates back one entry (`history.back()`).
        pub fn back(self);

        /// Navigates forward one entry (`history.forward()`).
        pub fn forward(self);

        /// Navigates by `delta` entries (`history.go(delta)`).
        pub fn go(self, delta: i32);

        #[js(method = "pushState", fallible)]
        fn raw_push_state(self, state: JsValue, unused: &str, url: &str) -> Result<(), JsValue>;

        #[js(method = "replaceState", fallible)]
        fn raw_replace_state(self, state: JsValue, unused: &str, url: &str) -> Result<(), JsValue>;
    }
}

/// Subscribes to `window` `"popstate"` navigation events.
pub fn on_popstate(handler: impl FnMut(Event) + 'static) -> EventListener {
    window().on("popstate", handler)
}

impl History {
    /// Returns `true` when `history.length == 0`.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Decodes `history.state` via compiler-driven [`marshal_from_js`] (no `#[derive]` required),
    /// returning `Ok(None)` when `null` or `undefined`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the non-null state does not match `T`.
    pub fn state_as<T>(self) -> Result<Option<T>, JsError> {
        let raw = self.state();
        if raw.is_null() || raw.is_undefined() {
            return Ok(None);
        }
        marshal_from_js(raw).map(Some)
    }

    /// Decodes `history.state` via [`FromJs`], returning `Ok(None)` when `null` or `undefined`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the non-null state does not match `T`.
    pub fn state_as_codec<T: FromJs>(self) -> Result<Option<T>, JsError> {
        let raw = self.state();
        if raw.is_null() || raw.is_undefined() {
            return Ok(None);
        }
        T::from_js(raw).map(Some)
    }

    /// Pushes a new history entry (`history.pushState(state, "", url)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the browser rejects the URL (for example cross-origin `SecurityError`).
    pub fn push_state(self, state: JsValue, url: &str) -> Result<(), JsError> {
        self.raw_push_state(state, "", url)
            .map_err(|err| crate::js_err("history operation failed", err))
    }

    /// Marshals `state` via compiler-driven [`marshal_to_js`] (no `#[derive]` required) and calls
    /// `history.pushState(state, "", url)`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the browser rejects the operation.
    pub fn push_state_typed<T: ?Sized>(self, state: &T, url: &str) -> Result<(), JsError> {
        self.push_state(marshal_to_js(state), url)
    }

    /// Encodes `state` via [`ToJs`] and calls `history.pushState(state, "", url)`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the browser rejects the operation.
    pub fn push_state_codec<T: ToJs + ?Sized>(self, state: &T, url: &str) -> Result<(), JsError> {
        self.push_state(state.to_js(), url)
    }

    /// Replaces the current history entry (`history.replaceState(state, "", url)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the browser rejects the URL.
    pub fn replace_state(self, state: JsValue, url: &str) -> Result<(), JsError> {
        self.raw_replace_state(state, "", url)
            .map_err(|err| crate::js_err("history operation failed", err))
    }

    /// Marshals `state` via compiler-driven [`marshal_to_js`] (no `#[derive]` required) and calls
    /// `history.replaceState(state, "", url)`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the browser rejects the operation.
    pub fn replace_state_typed<T: ?Sized>(self, state: &T, url: &str) -> Result<(), JsError> {
        self.replace_state(marshal_to_js(state), url)
    }

    /// Encodes `state` via [`ToJs`] and calls `history.replaceState(state, "", url)`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the browser rejects the operation.
    pub fn replace_state_codec<T: ToJs + ?Sized>(
        self,
        state: &T,
        url: &str,
    ) -> Result<(), JsError> {
        self.replace_state(state.to_js(), url)
    }
}
