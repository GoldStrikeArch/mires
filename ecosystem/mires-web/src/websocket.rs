//! Browser `WebSocket` client bindings with typed [`ReadyState`], [`MessageEvent`], and RAII
//! event listeners.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use mires::{js_bindings, JsArray, JsError, JsString, JsUint8Array, JsValue};

use crate::events::{is_instance_of, Event, EventListener, EventTarget};

/// Connection lifecycle state of a [`WebSocket`] (`ws.readyState`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadyState {
    /// Socket has been created; the connection is not yet open (`0`).
    Connecting,
    /// The connection is open and ready to communicate (`1`).
    Open,
    /// The connection is in the process of closing (`2`).
    Closing,
    /// The connection is closed or could not be opened (`3`).
    Closed,
}

impl ReadyState {
    /// Converts a raw browser `WebSocket.readyState` numeric constant into [`ReadyState`].
    #[must_use]
    pub const fn from_raw(code: u16) -> Self {
        match code {
            0 => Self::Connecting,
            1 => Self::Open,
            2 => Self::Closing,
            _ => Self::Closed,
        }
    }

    /// Returns the numeric WebSocket `readyState` constant (`0..=3`).
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        match self {
            Self::Connecting => 0,
            Self::Open => 1,
            Self::Closing => 2,
            Self::Closed => 3,
        }
    }
}

js_bindings! {
    /// An opaque browser `WebSocket` handle.
    #[js(ts = "WebSocket")]
    pub type WebSocket;

    /// An opaque browser `MessageEvent` handle (subtype of [`Event`]).
    #[js(ts = "MessageEvent", extends = Event)]
    pub type MessageEvent;

    #[js(rename_all = "camelCase")]
    impl WebSocket {
        #[js(constructor, fallible)]
        fn raw_connect(url: &str) -> Result<Self, JsValue>;

        #[js(constructor, fallible)]
        fn raw_connect_with_protocols(url: &str, protocols: JsArray<JsValue>) -> Result<Self, JsValue>;

        #[js(getter = "readyState")]
        fn raw_ready_state(self) -> u16;

        #[js(getter = "url")]
        fn raw_url(self) -> &'static str;

        #[js(getter = "protocol")]
        fn raw_protocol(self) -> &'static str;

        /// Returns the number of queued outgoing bytes (`ws.bufferedAmount`).
        #[must_use]
        #[js(getter)]
        pub fn buffered_amount(self) -> usize;

        #[js(getter = "binaryType")]
        fn raw_binary_type(self) -> &'static str;

        /// Sets `ws.binaryType` (`"blob"` or `"arraybuffer"`).
        #[js(setter)]
        pub fn set_binary_type(self, binary_type: &str);

        #[js(method = "send", fallible)]
        fn raw_send_str(self, data: &str) -> Result<(), JsValue>;

        #[js(method = "send", fallible)]
        fn raw_send_bytes(self, data: JsUint8Array) -> Result<(), JsValue>;

        /// Initiates a normal WebSocket close handshake (`ws.close()`).
        pub fn close(self);

        #[js(method = "close", fallible)]
        fn raw_close_with_code(self, code: u16, reason: &str) -> Result<(), JsValue>;
    }

    #[js(rename_all = "camelCase")]
    impl MessageEvent {
        /// Returns the raw message payload (`event.data`).
        #[must_use]
        #[js(getter)]
        pub fn data(self) -> JsValue;

        #[js(getter = "origin", nullable)]
        fn raw_origin(self) -> Option<&'static str>;

        #[js(getter = "lastEventId", nullable)]
        fn raw_last_event_id(self) -> Option<&'static str>;
    }

    #[js(new = "Uint8Array")]
    fn uint8_array_from_buffer(buffer: JsValue) -> JsUint8Array;
}

impl EventTarget for WebSocket {
    #[inline]
    fn as_event_target(self) -> JsValue {
        self.as_value()
    }
}

impl WebSocket {
    /// Opens a WebSocket connection to `url` (`new WebSocket(url)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if `url` is malformed or blocked by browser security policy.
    pub fn connect(url: &str) -> Result<Self, JsError> {
        Self::raw_connect(url).map_err(|err| crate::js_err("WebSocket connection failed", err))
    }

    /// Opens a WebSocket connection negotiating subprotocols (`new WebSocket(url, protocols)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if `url` or `protocols` are invalid or blocked by security policy.
    pub fn connect_with_protocols(url: &str, protocols: &[&str]) -> Result<Self, JsError> {
        let mut arr = JsArray::<JsValue>::new();
        for protocol in protocols {
            arr.push(JsValue::erase(*protocol));
        }
        Self::raw_connect_with_protocols(url, arr)
            .map_err(|err| crate::js_err("WebSocket connection failed", err))
    }

    /// Returns the typed [`ReadyState`] (`ws.readyState`).
    #[must_use]
    pub fn ready_state(self) -> ReadyState {
        ReadyState::from_raw(self.raw_ready_state())
    }

    /// Returns the resolved WebSocket URL (`ws.url`).
    #[must_use]
    pub fn url(self) -> String {
        self.raw_url().to_string()
    }

    /// Returns the negotiated subprotocol name (`ws.protocol`), or empty if none.
    #[must_use]
    pub fn protocol(self) -> String {
        self.raw_protocol().to_string()
    }

    /// Returns the current binary payload mode (`ws.binaryType`, `"blob"` or `"arraybuffer"`).
    #[must_use]
    pub fn binary_type(self) -> String {
        self.raw_binary_type().to_string()
    }

    /// Sends a UTF-8 text frame (`ws.send(data)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the socket is still connecting (`InvalidStateError`).
    pub fn send_str(self, data: &str) -> Result<(), JsError> {
        self.raw_send_str(data)
            .map_err(|err| crate::js_err("WebSocket send failed", err))
    }

    /// Sends a binary frame (`ws.send(new Uint8Array(data))`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the socket is still connecting (`InvalidStateError`).
    pub fn send_bytes(self, data: &[u8]) -> Result<(), JsError> {
        self.raw_send_bytes(JsUint8Array::from_slice(data))
            .map_err(|err| crate::js_err("WebSocket send failed", err))
    }

    /// Initiates a close handshake with status `code` and UTF-8 `reason` (`ws.close(code, reason)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if `code` is invalid or `reason` exceeds 123 UTF-8 bytes.
    pub fn close_with_code(self, code: u16, reason: &str) -> Result<(), JsError> {
        self.raw_close_with_code(code, reason)
            .map_err(|err| crate::js_err("WebSocket close failed", err))
    }

    /// Subscribes to `"open"` events, returning an RAII [`EventListener`].
    pub fn on_open(self, handler: impl FnMut(Event) + 'static) -> EventListener {
        EventListener::attach_disposable(self, "open", handler)
    }

    /// Subscribes to `"message"` events with typed [`MessageEvent`], returning an RAII
    /// [`EventListener`].
    pub fn on_message(self, mut handler: impl FnMut(MessageEvent) + 'static) -> EventListener {
        EventListener::attach_disposable(self, "message", move |ev: Event| {
            handler(MessageEvent::from_value_unchecked(ev.as_value()));
        })
    }

    /// Subscribes to `"error"` events, returning an RAII [`EventListener`].
    pub fn on_error(self, handler: impl FnMut(Event) + 'static) -> EventListener {
        EventListener::attach_disposable(self, "error", handler)
    }

    /// Subscribes to `"close"` events, returning an RAII [`EventListener`].
    pub fn on_close(self, handler: impl FnMut(Event) + 'static) -> EventListener {
        EventListener::attach_disposable(self, "close", handler)
    }
}

impl MessageEvent {
    /// Views this message event as a base [`Event`].
    #[must_use]
    pub fn as_event(self) -> Event {
        self.into()
    }

    /// Returns `event.data` as a native [`JsString`] when the payload is a string.
    #[must_use]
    pub fn data_js_str(self) -> Option<JsString> {
        self.data().try_read::<JsString>().ok()
    }

    /// Returns `event.data` as a UTF-8 [`String`] when the payload is a text message.
    #[must_use]
    pub fn data_str(self) -> Option<String> {
        self.data_js_str().map(JsString::to_rust_string)
    }

    /// Returns `event.data` as bytes when the payload is a `Uint8Array` or `ArrayBuffer`
    /// (for example after setting `ws.set_binary_type("arraybuffer")`).
    #[must_use]
    pub fn data_bytes(self) -> Option<Vec<u8>> {
        let raw = self.data();
        if let Ok(arr) = raw.try_read::<JsUint8Array>() {
            return Some(arr.to_vec());
        }
        if is_instance_of(raw, "ArrayBuffer") {
            return Some(uint8_array_from_buffer(raw).to_vec());
        }
        None
    }

    /// Returns `event.origin`, or an empty string if absent.
    #[must_use]
    pub fn origin(self) -> String {
        self.raw_origin().unwrap_or_default().to_string()
    }

    /// Returns `event.lastEventId`, or an empty string if absent.
    #[must_use]
    pub fn last_event_id(self) -> String {
        self.raw_last_event_id().unwrap_or_default().to_string()
    }
}
