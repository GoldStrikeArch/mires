//! Browser `console` logging helpers.

use mires::{js_bindings, JsValue};

/// Logs a UTF-8 message via `console.log`.
pub fn log(message: &str) {
    js_console_log(message);
}

/// Logs an arbitrary JavaScript value via `console.log`.
pub fn log_value(value: impl Into<JsValue>) {
    js_console_log_val(value.into());
}

/// Logs an informational message via `console.info`.
pub fn info(message: &str) {
    js_console_info(message);
}

/// Logs a warning message via `console.warn`.
pub fn warn(message: &str) {
    js_console_warn(message);
}

/// Logs an error message via `console.error`.
pub fn error(message: &str) {
    js_console_error(message);
}

/// Logs a debug message via `console.debug`.
pub fn debug(message: &str) {
    js_console_debug(message);
}

js_bindings! {
    #[js(global, call = "console.log")]
    fn js_console_log(msg: &str);

    #[js(global, call = "console.log")]
    fn js_console_log_val(val: JsValue);

    #[js(global, call = "console.info")]
    fn js_console_info(msg: &str);

    #[js(global, call = "console.warn")]
    fn js_console_warn(msg: &str);

    #[js(global, call = "console.error")]
    fn js_console_error(msg: &str);

    #[js(global, call = "console.debug")]
    fn js_console_debug(msg: &str);
}
