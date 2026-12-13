//! Shared JavaScript identifier, source-location, and string-escaping helpers.
//!
//! Kept in the slim wire crate so the rustc producer (`rustc_codegen_mires`), `mires-jir-ssa`,
//! `mires-jsast`, and `mires-link` share one canonical definition of identifier validation,
//! deterministic FNV-1a naming, source locations, and string literal escaping.

use std::fmt::{self, Write as _};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// A JavaScript identifier the backend owns: the name of a top-level item.
///
/// Distinct from a plain `String` so that reachability, linkage, and summaries cannot confuse an
/// item symbol with a local identifier or diagnostic path.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct JsName(String);

impl JsName {
    pub fn new(name: String) -> JsName {
        JsName(name)
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn into_string(self) -> String {
        self.0
    }
}

impl std::borrow::Borrow<str> for JsName {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for JsName {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl PartialEq<str> for JsName {
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

impl PartialEq<&str> for JsName {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

impl From<String> for JsName {
    fn from(name: String) -> Self {
        Self(name)
    }
}

impl From<&str> for JsName {
    fn from(name: &str) -> Self {
        Self(name.to_owned())
    }
}

impl fmt::Display for JsName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A position in a Rust source file: where a run of generated JavaScript came from.
///
/// The file is spelled as rustc spells it in a diagnostic, so `--remap-path-prefix` applies and a
/// map does not depend on where the checkout lives. `line` is 1 based and `col` is 0 based, which
/// is how a source map's decoded form reads; the encoder makes the line 0 based.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Loc {
    pub file: Arc<str>,
    pub line: u32,
    pub col: u32,
}

/// Whether `name` is a JavaScript reserved word.
pub fn is_reserved(name: &str) -> bool {
    mires_marker_abi::export::is_js_reserved_word(name)
}

/// Whether `name` can be written without quotes as a member name or an object key.
///
/// Reserved words are rejected even though modern JavaScript allows them in both positions,
/// so that the output stays valid under any parser.
pub fn is_plain_ident(name: &str) -> bool {
    let mut chars = name.chars();
    let valid = match chars.next() {
        Some(c) => c.is_ascii_alphabetic() || c == '_' || c == '$',
        None => false,
    };
    valid && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$') && !is_reserved(name)
}

/// Turns an arbitrary name into a usable JavaScript identifier.
///
/// Characters outside `[A-Za-z0-9_$]` become `_`, so a Rust path separator `::` turns into
/// `__`. A name that starts with a digit or that collides with a reserved word is prefixed
/// with `_`. The mapping is not injective: append a hash when uniqueness matters.
pub fn sanitize_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 1);
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '$' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.starts_with(|c: char| c.is_ascii_digit()) || is_reserved(&out) {
        out.insert(0, '_');
    }
    out
}

/// The separator a `::` becomes in a readable identifier.
///
/// `$` cannot appear in a Rust identifier, so `a$b` is unambiguous, and reading `foo$bar$baz` as
/// `foo::bar::baz` takes no effort.
const PATH_SEP: char = '$';

/// The marker introducing the hash suffix of a readable identifier.
const HASH_SEP: &str = "$h";

/// The number of hex digits [`readable_ident`] appends after [`HASH_SEP`].
const HASH_DIGITS: usize = 16;

/// Appends a separator, collapsing a run of them into one and never leading with one.
fn push_sep(out: &mut String, sep: char) {
    if out.is_empty() || out.ends_with('_') || out.ends_with(PATH_SEP) {
        return;
    }
    out.push(sep);
}

/// FNV-1a, 64 bit.
///
/// Hand rolled rather than borrowed from `std`, because the value has to stay the same across
/// compiler versions: it ends up in emitted identifiers, and the backend producer and `mires-link`
/// consumer must agree on the exact spelling of shared items.
pub fn fnv1a64(bytes: &str) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET;
    for byte in bytes.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// Sanitizes a Rust path into a link-safe JavaScript identifier and appends a 64-bit FNV-1a hash
/// of `key`.
///
/// `::` becomes `$`; everything outside `[A-Za-z0-9_]` becomes `_`, with runs collapsed.
/// Guarantees that the returned identifier is a valid JavaScript identifier that never starts with
/// `$` (compiler temporaries), never matches `^_[0-9]` (MIR locals), and is never `bb`.
pub fn readable_ident(path: &str, key: &str) -> String {
    let mut out = String::with_capacity(path.len() + HASH_SEP.len() + HASH_DIGITS);
    let mut chars = path.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == ':' && chars.peek() == Some(&':') {
            chars.next();
            push_sep(&mut out, PATH_SEP);
        } else if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            push_sep(&mut out, '_');
        }
    }
    while out.ends_with('_') || out.ends_with(PATH_SEP) {
        out.pop();
    }

    // Guards, in order: an empty stem, a leading `$` (reserved for temporaries), a leading digit,
    // and the `_0` shape of a MIR local. `x` is a boring, always-legal prefix.
    if out.is_empty() {
        out.push_str("item");
    }
    let head: Vec<char> = out.chars().take(2).collect();
    let needs_prefix = head[0] == PATH_SEP
        || head[0].is_ascii_digit()
        || (head[0] == '_' && head.get(1).is_some_and(|c| c.is_ascii_digit()));
    if needs_prefix {
        out.insert(0, 'x');
    }

    out.push_str(HASH_SEP);
    let _ = write!(out, "{:0width$x}", fnv1a64(key), width = HASH_DIGITS);

    debug_assert!(
        is_plain_ident(&out),
        "`{out}` is not a JavaScript identifier"
    );
    debug_assert!(
        !out.starts_with(PATH_SEP),
        "`{out}` invades the temporary namespace"
    );
    debug_assert!(
        out != "bb",
        "`{out}` collides with the trampoline block variable"
    );
    debug_assert!(
        !(out.starts_with('_') && out[1..].starts_with(|c: char| c.is_ascii_digit())),
        "`{out}` looks like a MIR local"
    );
    out
}

/// The local a `#[js_extern]` module import binds, stable across crates and unique per
/// `(module, name)`.
///
/// The module specifier is part of the hashed key, so two modules exporting the same name bind two
/// different locals, while the producer (`backend`) and consumer (`mires-link`) arrive at the exact
/// same identifier.
pub fn extern_import_name(module: &str, name: &str) -> String {
    // A NUL cannot appear in either half, so the key is unambiguous however they are spelled.
    readable_ident(&format!("ext::{name}"), &format!("{module}\u{0}{name}"))
}

/// Appends a quoted JavaScript string literal for `s` to `out`.
///
/// Escapes non-ASCII Latin-1 code units (`0x80..0x100`) as `\xNN` so byte-string literals stay
/// pure ASCII in emitted JavaScript while preserving identical runtime UTF-16 code units.
pub fn write_js_string(out: &mut String, s: &str) {
    write_js_string_inner(out, s, true);
}

/// Appends a quoted JavaScript host UTF-16 string literal for `s` to `out`.
///
/// Leaves non-ASCII characters unescaped (except JS line separators `\u2028`/`\u2029`) for host
/// string literals such as object keys, variant tags, and host error text.
pub fn write_utf16_js_string(out: &mut String, s: &str) {
    write_js_string_inner(out, s, false);
}

fn write_js_string_inner(out: &mut String, s: &str, escape_latin1: bool) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\u{b}' => out.push_str("\\v"),
            // Line separators terminate a string literal in older parsers.
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if (c as u32) < 0x20
                || c as u32 == 0x7f
                || (escape_latin1 && (0x80..0x100).contains(&(c as u32))) =>
            {
                out.push_str("\\x");
                out.push(hex_digit((c as u32) >> 4));
                out.push(hex_digit(c as u32 & 0xf));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn hex_digit(value: u32) -> char {
    char::from_digit(value, 16).unwrap_or('0')
}

/// Appends a quoted JSON string literal for `value` to `out`.
///
/// Control characters are escaped the short way where JSON has one and as `\u00XX` otherwise;
/// everything else, non-ASCII included, is written through as UTF-8.
///
/// Shared across `lane_report`, `conflict`, `sourcemap`, and `mires-link` so every hand-written
/// JSON document escapes strings identically.
pub fn push_json_string(out: &mut String, value: &str) {
    out.push('"');
    for character in value.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            control if control < ' ' => {
                let _ = write!(out, "\\u{:04x}", control as u32);
            }
            other => out.push(other),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ident_helpers_validate_and_sanitize() {
        assert!(is_plain_ident("foo"));
        assert!(is_plain_ident("_$bar9"));
        assert!(!is_plain_ident(""));
        assert!(!is_plain_ident("9abc"));
        assert!(!is_plain_ident("class"));
        assert!(!is_plain_ident("a-b"));

        assert_eq!(sanitize_ident("my_crate::foo::bar"), "my_crate__foo__bar");
        assert_eq!(sanitize_ident("class"), "_class");
        assert_eq!(sanitize_ident("123"), "_123");
        assert_eq!(sanitize_ident(""), "_");
    }

    #[test]
    fn readable_ident_and_extern_import_name_are_stable() {
        assert_eq!(
            readable_ident("a::b", "k"),
            format!("a$b$h{:016x}", fnv1a64("k"))
        );
        assert_ne!(
            extern_import_name("mod_a", "foo"),
            extern_import_name("mod_b", "foo")
        );
        assert!(is_plain_ident(&extern_import_name("./dom.js", "insert")));
    }

    #[test]
    fn js_and_json_string_escaping() {
        let mut js = String::new();
        write_js_string(&mut js, "a\"b\\c\n\u{2028}caf\u{e9}");
        assert_eq!(js, "\"a\\\"b\\\\c\\n\\u2028caf\\xe9\"");

        let mut js_utf16 = String::new();
        write_utf16_js_string(&mut js_utf16, "caf\u{e9}");
        assert_eq!(js_utf16, "\"caf\u{e9}\"");

        let mut json = String::new();
        push_json_string(&mut json, "a\"b\\c\nd\u{1}e");
        assert_eq!(json, "\"a\\\"b\\\\c\\nd\\u0001e\"");
    }
}
