//! Both sides of the `f64` differential test compile this module. Keep tabs and
//! newlines out of its output because the oracle writes one TSV row per value.

use alloc::string::{String, ToString};

const VERSION: &str = "5.2.0";

/// `api::print_debug`'s shape in the idiomatic FingerprintJS port: a default template over a
/// constant `&str`, a host `&str` and the `f64`.
pub fn debug_line(name: &str, value: f64) -> String {
    alloc::format!("version: {} name: {} value: {} end", VERSION, name, value)
}

/// `f64::to_string`.
pub fn text(value: f64) -> String {
    value.to_string()
}

/// `sources_dom::prepare_natural_fonts`'s shape: the reciprocal's `to_string`.
pub fn reciprocal_text(ratio: f64) -> String {
    (1.0 / ratio).to_string()
}
