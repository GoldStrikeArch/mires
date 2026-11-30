//! Browser History API (`window.history`) with typed state helpers and `popstate` subscriptions.

use mires::{
    js_bindings, js_exception_message, js_opaque, FromJs, HostHandle, JsError, JsValue, ToJs,
};

use crate::events::{Event, EventListener};
use crate::window::window;

/// An opaque browser `History` handle (`window.history`).
#[js_opaque(ts = "History")]
#[derive(Clone, Copy)]
pub struct History(pub HostHandle);

/// Returns `window.history`.
#[must_use]
pub fn history() -> History {
    js_history()
}

/// Subscribes to `window` `"popstate"` navigation events.
pub fn on_popstate(handler: impl FnMut(Event) + 'static) -> EventListener {
    window().on("popstate", handler)
}

impl History {
    /// Returns the number of entries in the session history (`history.length`).
    #[must_use]
    pub fn len(self) -> usize {
        history_len(self)
    }

    /// Returns `true` when `history.length == 0`.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Returns the raw current history state (`history.state`).
    #[must_use]
    pub fn state(self) -> JsValue {
        history_state(self)
    }

    /// Decodes `history.state` via [`FromJs`], returning `Ok(None)` when `null` or `undefined`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the non-null state does not match `T`.
    pub fn state_as<T: FromJs>(self) -> Result<Option<T>, JsError> {
        let raw = self.state();
        if raw.is_null() || raw.is_undefined() {
            return Ok(None);
        }
        T::from_js(raw).map(Some).map_err(JsError::from)
    }

    /// Navigates back one entry (`history.back()`).
    pub fn back(self) {
        history_back(self);
    }

    /// Navigates forward one entry (`history.forward()`).
    pub fn forward(self) {
        history_forward(self);
    }

    /// Navigates by `delta` entries (`history.go(delta)`).
    pub fn go(self, delta: i32) {
        history_go(self, delta);
    }

    /// Pushes a new history entry (`history.pushState(state, "", url)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the browser rejects the URL (for example cross-origin `SecurityError`).
    pub fn push_state(self, state: JsValue, url: &str) -> Result<(), JsError> {
        history_push_state(self, state, "", url).map_err(history_err)
    }

    /// Encodes `state` via [`ToJs`] and calls `history.pushState(state, "", url)`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the browser rejects the operation.
    pub fn push_state_typed<T: ToJs + ?Sized>(self, state: &T, url: &str) -> Result<(), JsError> {
        self.push_state(state.to_js(), url)
    }

    /// Replaces the current history entry (`history.replaceState(state, "", url)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the browser rejects the URL.
    pub fn replace_state(self, state: JsValue, url: &str) -> Result<(), JsError> {
        history_replace_state(self, state, "", url).map_err(history_err)
    }

    /// Encodes `state` via [`ToJs`] and calls `history.replaceState(state, "", url)`.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the browser rejects the operation.
    pub fn replace_state_typed<T: ToJs + ?Sized>(
        self,
        state: &T,
        url: &str,
    ) -> Result<(), JsError> {
        self.replace_state(state.to_js(), url)
    }
}

fn history_err(err: JsValue) -> JsError {
    let detail = js_exception_message(err);
    if detail.is_empty() {
        JsError::new("history operation failed")
    } else {
        JsError::new(detail)
    }
}

js_bindings! {
    #[js(global, get = "history")]
    fn js_history() -> History;

    #[js(get = "length")]
    fn history_len(h: History) -> usize;

    #[js(get = "state")]
    fn history_state(h: History) -> JsValue;

    #[js(method = "back")]
    fn history_back(h: History);

    #[js(method = "forward")]
    fn history_forward(h: History);

    #[js(method = "go")]
    fn history_go(h: History, delta: i32);

    #[js(method = "pushState", fallible)]
    fn history_push_state(h: History, state: JsValue, unused: &str, url: &str) -> Result<(), JsValue>;

    #[js(method = "replaceState", fallible)]
    fn history_replace_state(h: History, state: JsValue, unused: &str, url: &str) -> Result<(), JsValue>;
}
