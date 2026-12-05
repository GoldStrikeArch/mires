//! Browser `console` logging helpers.

use mires::{js_bindings, JsValue};

js_bindings! {
    /// Logs a UTF-8 message via `console.log`.
    #[js(global, call = "console.log")]
    pub fn log(message: &str);

    #[js(global, call = "console.log")]
    fn js_console_log_val(val: JsValue);

    /// Logs an informational message via `console.info`.
    #[js(global, call = "console.info")]
    pub fn info(message: &str);

    /// Logs a warning message via `console.warn`.
    #[js(global, call = "console.warn")]
    pub fn warn(message: &str);

    /// Logs an error message via `console.error`.
    #[js(global, call = "console.error")]
    pub fn error(message: &str);

    /// Logs a debug message via `console.debug`.
    #[js(global, call = "console.debug")]
    pub fn debug(message: &str);
}

/// Logs an arbitrary JavaScript value via `console.log`.
pub fn log_value(value: impl Into<JsValue>) {
    js_console_log_val(value.into());
}
