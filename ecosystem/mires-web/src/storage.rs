//! Web Storage (`localStorage` and `sessionStorage`) with zero-`serde` typed JSON helpers.

use alloc::string::{String, ToString};
use mires::{from_json_str, js_bindings, to_json_js, FromJs, JsError, JsString, JsValue, ToJs};

js_bindings! {
    /// An opaque browser `Storage` handle (`localStorage` or `sessionStorage`).
    pub type Storage;

    impl Storage {
        /// Returns the number of stored entries (`storage.length`).
        #[must_use]
        #[js(getter = "length")]
        pub fn len(self) -> usize;

        #[js(method = "key", nullable)]
        fn raw_key(self, index: usize) -> Option<&'static str>;

        #[js(method = "getItem", nullable)]
        fn raw_get_item(self, key: &str) -> Option<&'static str>;

        #[js(method = "setItem", fallible)]
        fn raw_set_item(self, key: &str, value: &str) -> Result<(), JsValue>;

        #[js(method = "setItem", fallible)]
        fn raw_set_js_item(self, key: &str, value: JsString) -> Result<(), JsValue>;

        /// Removes `key` (`storage.removeItem(key)`).
        #[js(method = "removeItem")]
        pub fn remove(self, key: &str);

        /// Removes all entries (`storage.clear()`).
        pub fn clear(self);
    }

    #[js(global, get = "localStorage", fallible)]
    fn js_local_storage() -> Result<JsValue, JsValue>;

    #[js(global, get = "sessionStorage", fallible)]
    fn js_session_storage() -> Result<JsValue, JsValue>;
}

fn storage_from_js(res: Result<JsValue, JsValue>) -> Option<Storage> {
    let val = res.ok()?;
    (!(val.is_null() || val.is_undefined())).then(|| Storage::from_value_unchecked(val))
}

/// Returns `window.localStorage`, or `None` if unavailable or blocked by browser storage policy.
#[must_use]
pub fn local_storage() -> Option<Storage> {
    storage_from_js(js_local_storage())
}

/// Returns `window.sessionStorage`, or `None` if unavailable or blocked by browser storage policy.
#[must_use]
pub fn session_storage() -> Option<Storage> {
    storage_from_js(js_session_storage())
}

impl Storage {
    /// Returns `true` when this storage contains no entries.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Returns the key name at `index`, if in bounds (`storage.key(index)`).
    #[must_use]
    pub fn key(self, index: usize) -> Option<String> {
        self.raw_key(index).map(str::to_string)
    }

    /// Reads the raw string value stored under `key` (`storage.getItem(key)`).
    #[must_use]
    pub fn get(self, key: &str) -> Option<String> {
        self.raw_get_item(key).map(str::to_string)
    }

    /// Stores `value` under `key` (`storage.setItem(key, value)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the browser refuses the write (for example `QuotaExceededError`).
    pub fn set(self, key: &str, value: &str) -> Result<(), JsError> {
        self.raw_set_item(key, value)
            .map_err(|err| crate::js_err("storage operation failed", err))
    }

    /// Stores a native [`JsString`] under `key` (`storage.setItem(key, value)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the browser refuses the write.
    pub fn set_js(self, key: &str, value: JsString) -> Result<(), JsError> {
        self.raw_set_js_item(key, value)
            .map_err(|err| crate::js_err("storage operation failed", err))
    }

    /// Encodes `value` via [`ToJs`] + `JSON.stringify` and saves it under `key` (zero `serde`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if serialization or `setItem` fails.
    pub fn set_json<T: ToJs + ?Sized>(self, key: &str, value: &T) -> Result<(), JsError> {
        let json = to_json_js(value)?;
        self.set_js(key, json)
    }

    /// Reads `key` and decodes it via `JSON.parse` + [`FromJs`] (zero `serde`).
    ///
    /// Returns `Ok(None)` when `key` is absent.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] when the stored value is invalid JSON or does not match `T`.
    pub fn get_json<T: FromJs>(self, key: &str) -> Result<Option<T>, JsError> {
        match self.get(key) {
            None => Ok(None),
            Some(raw) => from_json_str(&raw).map(Some).map_err(JsError::from),
        }
    }
}
