//! Web Storage (`localStorage` and `sessionStorage`) with zero-`serde` typed JSON helpers.

use alloc::string::{String, ToString};
use mires::{
    from_json_str, js_bindings, js_exception_message, js_opaque, to_json_js, FromJs, HostHandle,
    JsError, JsString, JsValue, ToJs,
};

/// An opaque browser `Storage` handle (`localStorage` or `sessionStorage`).
#[js_opaque(ts = "Storage")]
#[derive(Clone, Copy)]
pub struct Storage(pub HostHandle);

/// Returns `window.localStorage`, or `None` if unavailable or blocked by browser storage policy.
#[must_use]
pub fn local_storage() -> Option<Storage> {
    let val = js_local_storage().ok()?;
    if val.is_null() || val.is_undefined() {
        None
    } else {
        Some(Storage::from_value_unchecked(val))
    }
}

/// Returns `window.sessionStorage`, or `None` if unavailable or blocked by browser storage policy.
#[must_use]
pub fn session_storage() -> Option<Storage> {
    let val = js_session_storage().ok()?;
    if val.is_null() || val.is_undefined() {
        None
    } else {
        Some(Storage::from_value_unchecked(val))
    }
}

impl Storage {
    /// Returns the number of stored entries (`storage.length`).
    #[must_use]
    pub fn len(self) -> usize {
        storage_len(self)
    }

    /// Returns `true` when this storage contains no entries.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Returns the key name at `index`, if in bounds (`storage.key(index)`).
    #[must_use]
    pub fn key(self, index: usize) -> Option<String> {
        storage_key(self, index).map(str::to_string)
    }

    /// Reads the raw string value stored under `key` (`storage.getItem(key)`).
    #[must_use]
    pub fn get(self, key: &str) -> Option<String> {
        storage_get_item(self, key).map(str::to_string)
    }

    /// Stores `value` under `key` (`storage.setItem(key, value)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the browser refuses the write (for example `QuotaExceededError`).
    pub fn set(self, key: &str, value: &str) -> Result<(), JsError> {
        storage_set_item(self, key, value).map_err(storage_err)
    }

    /// Stores a native [`JsString`] under `key` (`storage.setItem(key, value)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the browser refuses the write.
    pub fn set_js(self, key: &str, value: JsString) -> Result<(), JsError> {
        storage_set_js_item(self, key, value).map_err(storage_err)
    }

    /// Removes `key` (`storage.removeItem(key)`).
    pub fn remove(self, key: &str) {
        storage_remove_item(self, key);
    }

    /// Removes all entries (`storage.clear()`).
    pub fn clear(self) {
        storage_clear(self);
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

fn storage_err(err: JsValue) -> JsError {
    let detail = js_exception_message(err);
    if detail.is_empty() {
        JsError::new("storage operation failed")
    } else {
        JsError::new(detail)
    }
}

js_bindings! {
    #[js(global, get = "localStorage", fallible)]
    fn js_local_storage() -> Result<JsValue, JsValue>;

    #[js(global, get = "sessionStorage", fallible)]
    fn js_session_storage() -> Result<JsValue, JsValue>;

    #[js(get = "length")]
    fn storage_len(storage: Storage) -> usize;

    #[js(method = "key", nullable)]
    fn storage_key(storage: Storage, index: usize) -> Option<&'static str>;

    #[js(method = "getItem", nullable)]
    fn storage_get_item(storage: Storage, key: &str) -> Option<&'static str>;

    #[js(method = "setItem", fallible)]
    fn storage_set_item(storage: Storage, key: &str, value: &str) -> Result<(), JsValue>;

    #[js(method = "setItem", fallible)]
    fn storage_set_js_item(storage: Storage, key: &str, value: JsString) -> Result<(), JsValue>;

    #[js(method = "removeItem")]
    fn storage_remove_item(storage: Storage, key: &str);

    #[js(method = "clear")]
    fn storage_clear(storage: Storage);
}
