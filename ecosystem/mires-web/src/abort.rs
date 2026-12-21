//! `AbortController` and `AbortSignal` bindings for cancelling fetches, listeners, and async work.

use mires::{js_bindings, JsValue};

use crate::events::{Event, EventListener, EventTarget};

js_bindings! {
    /// An opaque browser `AbortController` handle.
    #[js(ts = "AbortController")]
    pub type AbortController;

    /// An opaque browser `AbortSignal` handle (`controller.signal`).
    #[js(ts = "AbortSignal")]
    pub type AbortSignal;

    impl AbortController {
        /// Creates a new `AbortController` (`new AbortController()`).
        #[must_use]
        #[js(constructor)]
        pub fn new() -> Self;

        /// Returns the associated [`AbortSignal`] (`controller.signal`).
        #[must_use]
        #[js(getter)]
        pub fn signal(self) -> AbortSignal;

        /// Signals cancellation with a default `AbortError` reason (`controller.abort()`).
        pub fn abort(self);

        #[js(method = "abort")]
        fn raw_abort_with_reason(self, reason: JsValue);
    }

    #[js(rename_all = "camelCase")]
    impl AbortSignal {
        /// Returns `true` once the signal has been aborted (`signal.aborted`).
        #[must_use]
        #[js(getter)]
        pub fn aborted(self) -> bool;

        /// Returns the abort reason (`signal.reason`), or `undefined` while not aborted.
        #[must_use]
        #[js(getter)]
        pub fn reason(self) -> JsValue;

        /// Returns an [`AbortSignal`] that automatically aborts after `ms` milliseconds
        /// (`AbortSignal.timeout(ms)`).
        #[must_use]
        #[js(static_method)]
        pub fn timeout(ms: u32) -> Self;

        /// Returns an already-aborted [`AbortSignal`] (`AbortSignal.abort()`).
        #[must_use]
        #[js(static_method = "abort")]
        pub fn aborted_signal() -> Self;
    }
}

impl Default for AbortController {
    fn default() -> Self {
        Self::new()
    }
}

impl AbortController {
    /// Signals cancellation with an explicit JavaScript `reason` (`controller.abort(reason)`).
    pub fn abort_with_reason(self, reason: impl Into<JsValue>) {
        self.raw_abort_with_reason(reason.into());
    }
}

impl EventTarget for AbortSignal {
    #[inline]
    fn as_event_target(self) -> JsValue {
        self.as_value()
    }
}

impl AbortSignal {
    /// Subscribes to this signal's `"abort"` event, returning an RAII [`EventListener`].
    pub fn on_abort(self, handler: impl FnMut(Event) + 'static) -> EventListener {
        EventListener::attach_disposable(self, "abort", handler)
    }
}
