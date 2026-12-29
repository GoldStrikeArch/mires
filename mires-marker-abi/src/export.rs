//! Shared `#[js_export]` and `#[js_opaque]` wire formats between proc macros, `rustc_codegen_mires`,
//! and `mires-link`.

use std::fmt;

/// Default `link_section` emitted by `#[js_export]` to request automatic JS↔Rust boundary marshaling.
pub const EXPORT_MARSHAL_SECTION: &str = "mires.export.v1";

/// `link_section` emitted by `#[js_export(unchecked)]` to request JS↔Rust marshaling without
/// runtime input boundary validation checks.
pub const EXPORT_UNCHECKED_SECTION: &str = "mires.export.unchecked.v1";

/// Prefix for marshaled `#[js_export]` items that also declare an automatic code-split chunk.
pub const EXPORT_CHUNK_PREFIX: &str = "mires.export.v1.chunk.";

/// Prefix for `#[js_export(unchecked, chunk = "...")]` items that opt out of boundary checks
/// while declaring an automatic code-split chunk.
pub const EXPORT_UNCHECKED_CHUNK_PREFIX: &str = "mires.export.unchecked.v1.chunk.";

/// Prefix for raw (`#[js_export(raw)]`) items that declare an automatic code-split chunk.
pub const RAW_CHUNK_PREFIX: &str = "mires.chunk.v1.";

/// `link_section` emitted by `#[js_export(raw, client)]` when no explicit chunk is set.
pub const RAW_CLIENT_SECTION: &str = "mires.client.v1";

/// Trailing suffix appended to `#[js_export]` `link_section` literals to mark an export as
/// client-only (`#[js_export(client)]`) for automatic RSC client/server boundary splitting.
///
/// Unambiguous with every valid [`ChunkName`] because `.` is forbidden inside chunk names.
pub const EXPORT_CLIENT_SUFFIX: &str = ".client";

/// Marker stored inside `mires_object::Linkage::Exported { chunk }` to carry `#[js_export(client)]`
/// without altering the object wire format.
///
/// Either stored verbatim (`".client"`) when no explicit chunk is declared, or appended as a
/// suffix (`"<chunk>.client"`) when combined with `#[js_export(chunk = "...")]`.
pub const LINKAGE_CLIENT_MARKER: &str = ".client";

/// Internal `link_section` emitted for the return-marshaling helper of `#[js_export] async fn`.
pub const EXPORT_OUT_SECTION: &str = "mires.export.out.v1";

/// Internal `link_section` emitted for compiler-driven `mires::marshal_to_js` (`Rust -> JsValue`)
/// helpers lowered directly through `MarshalPool`.
pub const EXPORT_TO_JS_SECTION: &str = "mires.export.tojs.v1";

/// Internal `link_section` emitted for compiler-driven `mires::marshal_from_js` (`JsValue -> Rust`)
/// helpers lowered directly through `MarshalPool`.
pub const EXPORT_FROM_JS_SECTION: &str = "mires.export.fromjs.v1";

/// Hidden associated constant name emitted by `#[js_opaque]` to convey a TypeScript type spelling
/// across crate boundaries to `backend/src/dts.rs`.
pub const OPAQUE_TS_CONST_NAME: &str = "__MIRES_TS_TYPE";

/// Hidden associated constant name emitted by `#[js_opaque(ts_import = "...")]` to convey a
/// TypeScript `import type ...;` clause (without leading `import type ` or trailing `;`) across
/// crate boundaries to `backend/src/dts.rs`.
pub const OPAQUE_TS_IMPORT_CONST_NAME: &str = "__MIRES_TS_IMPORT";

/// Hidden associated constant name marking a 1-parameter generic callback wrapper struct (e.g.
/// `mires_react::Callback<T>`) so `backend/src/dts.rs` emits a TypeScript function signature
/// `(arg: T) => void` (or `() => void` when `T = ()`, or spread tuple parameters when paired
/// with explicit `args(...)` names) without matching crate or type names syntactically.
pub const EXPORT_AS_CALLBACK_CONST_NAME: &str = "__MIRES_EXPORT_AS_CALLBACK";

/// Hidden associated constant name emitted by `#[js_export]` on structs and enums carrying the
/// unified JS marshaling schema (tag key, variant renames, field renames, and field flags).
pub const EXPORT_SCHEMA_CONST_NAME: &str = "__MIRES_EXPORT_SCHEMA";

/// Hidden associated constant name emitted by `#[derive(ToJs)]` carrying the unified JS schema.
///
/// Always emitted by `#[derive(ToJs)]` (even when empty) so `rustc_codegen_mires` can distinguish
/// derived `ToJs` types from custom hand-written `impl ToJs` types.
pub const TO_JS_SCHEMA_CONST_NAME: &str = "__MIRES_TO_JS_SCHEMA";

/// Hidden associated constant name emitted by `#[derive(FromJs)]` carrying the unified JS schema.
///
/// Always emitted by `#[derive(FromJs)]` (even when empty) so `rustc_codegen_mires` can distinguish
/// derived `FromJs` types from custom hand-written `impl FromJs` types.
pub const FROM_JS_SCHEMA_CONST_NAME: &str = "__MIRES_FROM_JS_SCHEMA";

/// Prefix on exported symbol names synthesized by `#[js_export] impl ClassName`.
pub const CLASS_EXPORT_PREFIX: &str = "__mires_cls$";

/// Prefix on exported symbol names that should be emitted as the ES module `default` export.
///
/// Free functions encode as `__mires_default$<local_name>`. Default-exported classes
/// (`#[js_export(default)] impl ClassName`) pass `try_encode_default_export(class_name)` into
/// [`try_encode_class_export`], producing `__mires_cls$<len>$__mires_default$<ClassName>$<op>`,
/// which [`parse_class_export`] round-trips unchanged via its length-prefixed `$` encoding.
pub const DEFAULT_EXPORT_PREFIX: &str = "__mires_default$";

/// ECMAScript strict-mode reserved words (sorted for binary search).
///
/// Shared across `js-extern-macro`, `js-macro`, and `mires-object` so export validation,
/// inline `js!{}` lexing, and JS AST identifier sanitization always agree on reserved keywords.
pub const JS_RESERVED_WORDS: &[&str] = &[
    "await",
    "break",
    "case",
    "catch",
    "class",
    "const",
    "continue",
    "debugger",
    "default",
    "delete",
    "do",
    "else",
    "enum",
    "export",
    "extends",
    "false",
    "finally",
    "for",
    "function",
    "if",
    "implements",
    "import",
    "in",
    "instanceof",
    "interface",
    "let",
    "new",
    "null",
    "package",
    "private",
    "protected",
    "public",
    "return",
    "static",
    "super",
    "switch",
    "this",
    "throw",
    "true",
    "try",
    "typeof",
    "var",
    "void",
    "while",
    "with",
    "yield",
];

/// Returns `true` if `ident` is an ECMAScript strict-mode reserved word.
#[must_use]
pub fn is_js_reserved_word(ident: &str) -> bool {
    JS_RESERVED_WORDS.binary_search(&ident).is_ok()
}

/// Returns `true` if `ident` cannot be used as a strict-mode JavaScript function parameter name
/// (all [`JS_RESERVED_WORDS`] plus strict-mode restricted bindings `arguments` and `eval`).
#[must_use]
pub fn is_js_param_reserved_word(ident: &str) -> bool {
    is_js_reserved_word(ident) || matches!(ident, "arguments" | "eval")
}

/// Returns `true` if `name` is a valid non-reserved JavaScript/TypeScript callback parameter
/// identifier (`[A-Za-z_$][A-Za-z0-9_$]*` and not rejected by [`is_js_param_reserved_word`]).
#[must_use]
pub fn is_valid_js_param_ident(name: &str) -> bool {
    let mut chars = name.chars();
    let syntax_ok = chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_' || first == '$')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$');
    syntax_ok && !is_js_param_reserved_word(name)
}

/// Returns `true` if `ident` is reserved as an auto-derived TypeScript callback parameter name
/// (all strict JS parameter reserved words plus contextual/TS keywords `async`, `type`, and
/// `undefined`).
#[must_use]
pub fn is_ts_default_param_reserved_word(ident: &str) -> bool {
    is_js_param_reserved_word(ident) || matches!(ident, "async" | "type" | "undefined")
}

/// Converts a named Rust ADT type identifier (e.g. `User`, `MouseEvent`, `ClickPayload`) into a
/// `lowerCamelCase` TypeScript callback parameter name, falling back to `"value"` when the
/// result would be empty, non-identifier, or a JS/TS reserved word.
#[must_use]
pub fn default_callback_param_name_from_type_name(type_name: &str) -> String {
    let clean = type_name.strip_prefix("r#").unwrap_or(type_name);
    let words = split_ident_words(clean);
    if words.is_empty() {
        return "value".to_owned();
    }
    let mut out = String::with_capacity(clean.len());
    for (idx, word) in words.iter().enumerate() {
        if idx == 0 {
            out.push_str(&word.to_ascii_lowercase());
        } else {
            push_title_word(&mut out, word);
        }
    }
    if is_valid_js_param_ident(&out) && !is_ts_default_param_reserved_word(&out) {
        out
    } else {
        "value".to_owned()
    }
}

/// Kind of exported helper symbol belonging to a `#[js_export] impl ClassName` block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClassExportOp<'a> {
    /// Destructor freeing a class handle (`__drop`).
    Drop,
    /// Primary constructor (`new`).
    Ctor,
    /// `&self` / `&mut self` instance method.
    Method(&'a str),
    /// Consuming `self` instance method (`__take$<method>`).
    ConsumingMethod(&'a str),
    /// Static method returning a new class instance (`__static_ctor$<method>`).
    StaticCtor(&'a str),
    /// Static method returning an optional new class instance (`__static_opt_ctor$<method>`).
    StaticOptCtor(&'a str),
    /// Async static method returning a `Promise` of a new class instance (`__async_ctor$<method>`).
    AsyncStaticCtor(&'a str),
    /// Async static method returning a `Promise` of an optional new class instance
    /// (`__async_opt_ctor$<method>`).
    AsyncStaticOptCtor(&'a str),
    /// Plain static method (`__static$<method>`).
    StaticMethod(&'a str),
    /// Instance property getter (`__get$<prop>`).
    Getter(&'a str),
    /// Instance property setter (`__set$<prop>`).
    Setter(&'a str),
}

/// Error returned when encoding an invalid class or default export wire symbol.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExportSymbolError {
    /// Class name was empty.
    EmptyClassName,
    /// Class name started with an ASCII digit (ambiguous with length-prefixed wire format).
    LeadingDigitClassName(String),
    /// Method, getter, or setter member name was empty.
    EmptyMemberName,
    /// Default-exported local identifier was empty.
    EmptyDefaultName,
}

impl fmt::Display for ExportSymbolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyClassName => f.write_str("invalid empty JS class name"),
            Self::LeadingDigitClassName(name) => {
                write!(f, "invalid JS class name `{name}` starting with a digit")
            }
            Self::EmptyMemberName => f.write_str("invalid empty JS class member name"),
            Self::EmptyDefaultName => f.write_str("invalid empty JS default export name"),
        }
    }
}

impl std::error::Error for ExportSymbolError {}

fn needs_method_escape(method: &str) -> bool {
    method == "__drop"
        || method.starts_with("__drop$")
        || method == "new"
        || method.starts_with("__take$")
        || method.starts_with("__static_ctor$")
        || method.starts_with("__static_opt_ctor$")
        || method.starts_with("__async_ctor$")
        || method.starts_with("__async_opt_ctor$")
        || method.starts_with("__static$")
        || method.starts_with("__get$")
        || method.starts_with("__set$")
        || method.starts_with("__m$")
}

/// Encodes a disambiguated class destructor symbol (`__mires_cls$<ClassName>$__drop$<suffix>`)
/// so multiple `#[js_export] impl Foo` blocks in the same crate never collide on `export_name`.
///
/// # Errors
///
/// Returns [`ExportSymbolError`] if `class_name` is invalid or `suffix` is empty.
pub fn try_encode_class_drop_with_suffix(
    class_name: &str,
    suffix: &str,
) -> Result<String, ExportSymbolError> {
    if suffix.is_empty()
        || !suffix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(ExportSymbolError::EmptyMemberName);
    }
    let mut base = try_encode_class_export(class_name, ClassExportOp::Drop)?;
    base.push('$');
    base.push_str(suffix);
    Ok(base)
}

/// Encodes a `(class_name, op)` pair into a synthesized export symbol name without panicking.
///
/// Class names without `$` use the compact form `__mires_cls$<ClassName>$<op>`. Class names
/// containing `$` use a length prefix `__mires_cls$<len>$<ClassName>$<op>`: valid JavaScript
/// identifiers never begin with an ASCII digit, so [`parse_class_export`] unambiguously
/// distinguishes both forms while keeping all emitted characters valid JS identifier characters.
///
/// # Errors
///
/// Returns [`ExportSymbolError`] if `class_name` is empty or starts with an ASCII digit, or if an
/// operation carries an empty member name.
pub fn try_encode_class_export(
    class_name: &str,
    op: ClassExportOp<'_>,
) -> Result<String, ExportSymbolError> {
    let Some(&first) = class_name.as_bytes().first() else {
        return Err(ExportSymbolError::EmptyClassName);
    };
    if first.is_ascii_digit() {
        return Err(ExportSymbolError::LeadingDigitClassName(
            class_name.to_owned(),
        ));
    }
    let mut out = String::from(CLASS_EXPORT_PREFIX);
    if class_name.contains('$') {
        use std::fmt::Write as _;
        let _ = write!(out, "{}$", class_name.len());
    }
    out.push_str(class_name);
    out.push('$');
    match op {
        ClassExportOp::Drop => out.push_str("__drop"),
        ClassExportOp::Ctor => out.push_str("new"),
        ClassExportOp::Method(method) => {
            if method.is_empty() {
                return Err(ExportSymbolError::EmptyMemberName);
            }
            if needs_method_escape(method) {
                out.push_str("__m$");
            }
            out.push_str(method);
        }
        ClassExportOp::ConsumingMethod(method) => {
            if method.is_empty() {
                return Err(ExportSymbolError::EmptyMemberName);
            }
            out.push_str("__take$");
            out.push_str(method);
        }
        ClassExportOp::StaticCtor(method) => {
            if method.is_empty() {
                return Err(ExportSymbolError::EmptyMemberName);
            }
            out.push_str("__static_ctor$");
            out.push_str(method);
        }
        ClassExportOp::StaticOptCtor(method) => {
            if method.is_empty() {
                return Err(ExportSymbolError::EmptyMemberName);
            }
            out.push_str("__static_opt_ctor$");
            out.push_str(method);
        }
        ClassExportOp::AsyncStaticCtor(method) => {
            if method.is_empty() {
                return Err(ExportSymbolError::EmptyMemberName);
            }
            out.push_str("__async_ctor$");
            out.push_str(method);
        }
        ClassExportOp::AsyncStaticOptCtor(method) => {
            if method.is_empty() {
                return Err(ExportSymbolError::EmptyMemberName);
            }
            out.push_str("__async_opt_ctor$");
            out.push_str(method);
        }
        ClassExportOp::StaticMethod(method) => {
            if method.is_empty() {
                return Err(ExportSymbolError::EmptyMemberName);
            }
            out.push_str("__static$");
            out.push_str(method);
        }
        ClassExportOp::Getter(prop) => {
            if prop.is_empty() {
                return Err(ExportSymbolError::EmptyMemberName);
            }
            out.push_str("__get$");
            out.push_str(prop);
        }
        ClassExportOp::Setter(prop) => {
            if prop.is_empty() {
                return Err(ExportSymbolError::EmptyMemberName);
            }
            out.push_str("__set$");
            out.push_str(prop);
        }
    }
    Ok(out)
}

/// Parses a synthesized class export symbol into `(class_name, op)`.
///
/// Accepts both the length-prefixed form `__mires_cls$<len>$<ClassName>$<op>` (required whenever
/// `<ClassName>` contains `$`, valid for any class name) and the compact form
/// `__mires_cls$<ClassName>$<op>` (when `<ClassName>` contains no `$`).
#[must_use]
pub fn parse_class_export(name: &str) -> Option<(&str, ClassExportOp<'_>)> {
    let rest = name.strip_prefix(CLASS_EXPORT_PREFIX)?;
    let (first, tail) = rest.split_once('$')?;
    if first.is_empty() || tail.is_empty() {
        return None;
    }
    let (class_name, op) = if first.as_bytes()[0].is_ascii_digit() {
        if !first.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let len: usize = first.parse().ok()?;
        if len == 0 || tail.len() <= len || !tail.is_char_boundary(len) {
            return None;
        }
        if tail.as_bytes()[len] != b'$' {
            return None;
        }
        let class_name = &tail[..len];
        if class_name.as_bytes()[0].is_ascii_digit() {
            return None;
        }
        (class_name, &tail[len + 1..])
    } else {
        (first, tail)
    };
    if op.is_empty() {
        return None;
    }
    let kind = if op == "__drop" {
        ClassExportOp::Drop
    } else if let Some(suffix) = op.strip_prefix("__drop$") {
        if suffix.is_empty()
            || !suffix
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return None;
        }
        ClassExportOp::Drop
    } else if op == "new" {
        ClassExportOp::Ctor
    } else if let Some(method) = op.strip_prefix("__take$") {
        if method.is_empty() {
            return None;
        }
        ClassExportOp::ConsumingMethod(method)
    } else if let Some(method) = op.strip_prefix("__static_ctor$") {
        if method.is_empty() {
            return None;
        }
        ClassExportOp::StaticCtor(method)
    } else if let Some(method) = op.strip_prefix("__static_opt_ctor$") {
        if method.is_empty() {
            return None;
        }
        ClassExportOp::StaticOptCtor(method)
    } else if let Some(method) = op.strip_prefix("__async_ctor$") {
        if method.is_empty() {
            return None;
        }
        ClassExportOp::AsyncStaticCtor(method)
    } else if let Some(method) = op.strip_prefix("__async_opt_ctor$") {
        if method.is_empty() {
            return None;
        }
        ClassExportOp::AsyncStaticOptCtor(method)
    } else if let Some(method) = op.strip_prefix("__static$") {
        if method.is_empty() {
            return None;
        }
        ClassExportOp::StaticMethod(method)
    } else if let Some(prop) = op.strip_prefix("__get$") {
        if prop.is_empty() {
            return None;
        }
        ClassExportOp::Getter(prop)
    } else if let Some(prop) = op.strip_prefix("__set$") {
        if prop.is_empty() {
            return None;
        }
        ClassExportOp::Setter(prop)
    } else if let Some(method) = op.strip_prefix("__m$") {
        if method.is_empty() {
            return None;
        }
        ClassExportOp::Method(method)
    } else {
        ClassExportOp::Method(op)
    };
    Some((class_name, kind))
}

/// Shared casing convention accepted by both `#[js_export(rename_all = "..")]` and
/// `#[derive(ToJs, FromJs)] #[js(rename_all = "..")]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RenameRule {
    None,
    CamelCase,
    SnakeCase,
    PascalCase,
    KebabCase,
    ScreamingSnakeCase,
}

impl RenameRule {
    /// Parses a casing rule from its attribute string spelling.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "none" => Some(Self::None),
            "camelCase" => Some(Self::CamelCase),
            "snake_case" => Some(Self::SnakeCase),
            "PascalCase" => Some(Self::PascalCase),
            "kebab-case" => Some(Self::KebabCase),
            "SCREAMING_SNAKE_CASE" => Some(Self::ScreamingSnakeCase),
            _ => None,
        }
    }

    /// Canonical attribute string spelling of this casing rule.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::CamelCase => "camelCase",
            Self::SnakeCase => "snake_case",
            Self::PascalCase => "PascalCase",
            Self::KebabCase => "kebab-case",
            Self::ScreamingSnakeCase => "SCREAMING_SNAKE_CASE",
        }
    }

    /// Converts a Rust identifier (snake_case or PascalCase, stripping any leading `r#`) into
    /// this casing convention.
    #[must_use]
    pub fn apply(self, ident: &str) -> String {
        let clean = ident.strip_prefix("r#").unwrap_or(ident);
        if self == Self::None {
            return clean.to_owned();
        }
        if self == Self::CamelCase && clean.contains('_') {
            return snake_to_camel_preserving_edges(clean);
        }
        let words = split_ident_words(clean);
        if words.is_empty() {
            return clean.to_owned();
        }
        match self {
            Self::None => clean.to_owned(),
            Self::CamelCase => {
                let mut out = String::new();
                for (idx, word) in words.iter().enumerate() {
                    if idx == 0 {
                        out.push_str(&word.to_ascii_lowercase());
                    } else {
                        push_title_word(&mut out, word);
                    }
                }
                out
            }
            Self::PascalCase => {
                let mut out = String::new();
                for word in &words {
                    push_title_word(&mut out, word);
                }
                out
            }
            Self::SnakeCase => words
                .iter()
                .map(|w| w.to_ascii_lowercase())
                .collect::<Vec<_>>()
                .join("_"),
            Self::KebabCase => words
                .iter()
                .map(|w| w.to_ascii_lowercase())
                .collect::<Vec<_>>()
                .join("-"),
            Self::ScreamingSnakeCase => words
                .iter()
                .map(|w| w.to_ascii_uppercase())
                .collect::<Vec<_>>()
                .join("_"),
        }
    }
}

fn snake_to_camel_preserving_edges(stripped: &str) -> String {
    let leading = stripped.bytes().take_while(|&b| b == b'_').count();
    let rest = &stripped[leading..];
    if rest.is_empty() {
        return stripped.to_owned();
    }
    let trailing = rest.bytes().rev().take_while(|&b| b == b'_').count();
    let core = &rest[..rest.len() - trailing];

    let mut out = String::with_capacity(stripped.len());
    out.push_str(&stripped[..leading]);
    let mut first_segment = true;
    for part in core.split('_') {
        if part.is_empty() {
            continue;
        }
        if first_segment {
            out.push_str(part);
            first_segment = false;
        } else {
            let mut chars = part.chars();
            if let Some(first) = chars.next() {
                out.push(first.to_ascii_uppercase());
                out.push_str(chars.as_str());
            }
        }
    }
    out.push_str(&rest[rest.len() - trailing..]);
    out
}

fn split_ident_words(ident: &str) -> Vec<&str> {
    let mut words = Vec::new();
    for segment in ident.split(['_', '-']) {
        if segment.is_empty() {
            continue;
        }
        let bytes = segment.as_bytes();
        let mut start = 0usize;
        for i in 1..bytes.len() {
            let prev = bytes[i - 1];
            let curr = bytes[i];
            let next_lower = bytes.get(i + 1).is_some_and(u8::is_ascii_lowercase);
            let split = (prev.is_ascii_lowercase() && curr.is_ascii_uppercase())
                || (prev.is_ascii_digit() && curr.is_ascii_uppercase())
                || (prev.is_ascii_uppercase() && curr.is_ascii_uppercase() && next_lower);
            if split {
                words.push(&segment[start..i]);
                start = i;
            }
        }
        words.push(&segment[start..]);
    }
    words
}

fn push_title_word(out: &mut String, word: &str) {
    let mut chars = word.chars();
    if let Some(first) = chars.next() {
        out.push(first.to_ascii_uppercase());
        out.push_str(&chars.as_str().to_ascii_lowercase());
    }
}

/// Encodes a JavaScript local identifier as a default-export wire symbol without panicking.
///
/// # Errors
///
/// Returns [`ExportSymbolError::EmptyDefaultName`] if `local_name` is empty.
pub fn try_encode_default_export(local_name: &str) -> Result<String, ExportSymbolError> {
    if local_name.is_empty() {
        return Err(ExportSymbolError::EmptyDefaultName);
    }
    Ok(format!("{DEFAULT_EXPORT_PREFIX}{local_name}"))
}

/// Parses a default-export wire symbol produced by [`try_encode_default_export`], returning the
/// underlying JavaScript local identifier.
#[must_use]
pub fn parse_default_export(name: &str) -> Option<&str> {
    name.strip_prefix(DEFAULT_EXPORT_PREFIX)
        .filter(|s| !s.is_empty())
}

/// Error returned when parsing an invalid [`ChunkName`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ChunkNameError {
    /// The chunk name was empty.
    Empty,
    /// The chunk name contained a character outside `[A-Za-z0-9_$-]`.
    InvalidChar(char),
}

impl fmt::Display for ChunkNameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("chunk name must not be empty"),
            Self::InvalidChar(ch) => write!(
                f,
                "invalid character `{ch}` in chunk name: only ASCII alphanumerics, `_`, `-`, or \
                 `$` are allowed"
            ),
        }
    }
}

impl std::error::Error for ChunkNameError {}

/// Validated non-empty chunk identifier safe as both a wire token and emitted JS filename stem.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ChunkName(String);

impl ChunkName {
    /// Parses and validates `name`, rejecting empty strings and characters outside
    /// `[A-Za-z0-9_$-]`.
    ///
    /// # Errors
    ///
    /// Returns [`ChunkNameError`] if `name` is empty or contains a disallowed character.
    pub fn parse(name: &str) -> Result<Self, ChunkNameError> {
        if name.is_empty() {
            return Err(ChunkNameError::Empty);
        }
        if let Some(bad) = name
            .chars()
            .find(|c| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '$')))
        {
            return Err(ChunkNameError::InvalidChar(bad));
        }
        Ok(Self(name.to_owned()))
    }

    /// Borrows the validated chunk name string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consumes this wrapper and returns the inner `String`.
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }
}

impl AsRef<str> for ChunkName {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ChunkName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Decoded meaning of a `#[js_export]` `link_section`.
///
/// Every variant is encodable: a raw non-client export with no chunk emits no `link_section`, so
/// the unencodable `{ marshal: false, client: false, chunk: None }` state is unrepresentable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExportSection {
    /// Marshaled export with no code-split chunk (`mires.export.v1`).
    MarshalOnly,
    /// Marshaled export with boundary validation explicitly disabled (`mires.export.unchecked.v1`).
    MarshalUnchecked,
    /// Marshaled client-pinned export with no code-split chunk (`mires.export.v1.client`).
    MarshalClient,
    /// Marshaled client-pinned export with boundary validation explicitly disabled
    /// (`mires.export.unchecked.v1.client`).
    MarshalUncheckedClient,
    /// Raw client-pinned export with no code-split chunk (`mires.client.v1`).
    RawClient,
    /// Code-split chunk entry, optionally wrapped with JS↔Rust boundary marshaling.
    Chunk {
        /// Validated chunk name.
        name: ChunkName,
        /// Whether JS↔Rust boundary marshaling wraps this export.
        marshal: bool,
    },
    /// Code-split marshaled chunk entry with boundary validation explicitly disabled.
    ChunkUnchecked {
        /// Validated chunk name.
        name: ChunkName,
    },
    /// Code-split client-pinned chunk entry, optionally wrapped with JS↔Rust boundary marshaling.
    ChunkClient {
        /// Validated chunk name.
        name: ChunkName,
        /// Whether JS↔Rust boundary marshaling wraps this export.
        marshal: bool,
    },
    /// Code-split client-pinned marshaled chunk entry with boundary validation explicitly disabled.
    ChunkUncheckedClient {
        /// Validated chunk name.
        name: ChunkName,
    },
}

impl ExportSection {
    /// Builds an [`ExportSection`] if a `link_section` is required (`None` for raw exports with
    /// no chunk).
    #[must_use]
    pub fn from_parts(marshal: bool, chunk: Option<ChunkName>) -> Option<Self> {
        Self::from_parts_with_client(marshal, false, false, chunk)
    }

    /// Builds an [`ExportSection`] taking an explicit `unchecked` opt-out flag (`None` for raw
    /// exports with no chunk).
    #[must_use]
    pub fn from_parts_checked(
        marshal: bool,
        unchecked: bool,
        chunk: Option<ChunkName>,
    ) -> Option<Self> {
        Self::from_parts_with_client(marshal, unchecked, false, chunk)
    }

    /// Builds an [`ExportSection`] taking explicit `unchecked` and `client` flags (`None` for raw
    /// non-client exports with no chunk).
    #[must_use]
    pub fn from_parts_with_client(
        marshal: bool,
        unchecked: bool,
        client: bool,
        chunk: Option<ChunkName>,
    ) -> Option<Self> {
        match (marshal, unchecked, client, chunk) {
            (true, false, false, None) => Some(Self::MarshalOnly),
            (true, true, false, None) => Some(Self::MarshalUnchecked),
            (true, false, true, None) => Some(Self::MarshalClient),
            (true, true, true, None) => Some(Self::MarshalUncheckedClient),
            (false, _, true, None) => Some(Self::RawClient),
            (true, true, false, Some(name)) => Some(Self::ChunkUnchecked { name }),
            (true, true, true, Some(name)) => Some(Self::ChunkUncheckedClient { name }),
            (marshal, _, false, Some(name)) => Some(Self::Chunk { name, marshal }),
            (marshal, _, true, Some(name)) => Some(Self::ChunkClient { name, marshal }),
            (false, _, false, None) => None,
        }
    }

    /// Whether JS↔Rust boundary marshaling should wrap this export.
    #[must_use]
    pub const fn is_marshaled(&self) -> bool {
        match self {
            Self::MarshalOnly
            | Self::MarshalUnchecked
            | Self::MarshalClient
            | Self::MarshalUncheckedClient
            | Self::ChunkUnchecked { .. }
            | Self::ChunkUncheckedClient { .. } => true,
            Self::RawClient => false,
            Self::Chunk { marshal, .. } | Self::ChunkClient { marshal, .. } => *marshal,
        }
    }

    /// Whether this export explicitly opted out of runtime boundary input checks
    /// (`#[js_export(unchecked)]`).
    #[must_use]
    pub const fn is_unchecked(&self) -> bool {
        matches!(
            self,
            Self::MarshalUnchecked
                | Self::MarshalUncheckedClient
                | Self::ChunkUnchecked { .. }
                | Self::ChunkUncheckedClient { .. }
        )
    }

    /// Whether this export is explicitly pinned as a React Client Component boundary export
    /// (`#[js_export(client)]`).
    #[must_use]
    pub const fn is_client(&self) -> bool {
        matches!(
            self,
            Self::MarshalClient
                | Self::MarshalUncheckedClient
                | Self::RawClient
                | Self::ChunkClient { .. }
                | Self::ChunkUncheckedClient { .. }
        )
    }

    /// Borrows the declared chunk name, if any.
    #[must_use]
    pub const fn chunk(&self) -> Option<&ChunkName> {
        match self {
            Self::MarshalOnly
            | Self::MarshalUnchecked
            | Self::MarshalClient
            | Self::MarshalUncheckedClient
            | Self::RawClient => None,
            Self::Chunk { name, .. }
            | Self::ChunkUnchecked { name }
            | Self::ChunkClient { name, .. }
            | Self::ChunkUncheckedClient { name } => Some(name),
        }
    }

    /// Consumes this section and returns its chunk name, if any.
    #[must_use]
    pub fn into_chunk(self) -> Option<ChunkName> {
        match self {
            Self::MarshalOnly
            | Self::MarshalUnchecked
            | Self::MarshalClient
            | Self::MarshalUncheckedClient
            | Self::RawClient => None,
            Self::Chunk { name, .. }
            | Self::ChunkUnchecked { name }
            | Self::ChunkClient { name, .. }
            | Self::ChunkUncheckedClient { name } => Some(name),
        }
    }

    /// Encodes the chunk and client boundary target for `mires_object::Linkage::Exported`.
    #[must_use]
    pub fn encode_linkage_target(&self) -> Option<String> {
        encode_linkage_chunk_meta(self.chunk(), self.is_client())
    }

    /// Encodes this section into its canonical `link_section` wire literal.
    #[must_use]
    pub fn encode(&self) -> String {
        match self {
            Self::MarshalOnly => EXPORT_MARSHAL_SECTION.to_owned(),
            Self::MarshalUnchecked => EXPORT_UNCHECKED_SECTION.to_owned(),
            Self::MarshalClient => format!("{EXPORT_MARSHAL_SECTION}{EXPORT_CLIENT_SUFFIX}"),
            Self::MarshalUncheckedClient => {
                format!("{EXPORT_UNCHECKED_SECTION}{EXPORT_CLIENT_SUFFIX}")
            }
            Self::RawClient => RAW_CLIENT_SECTION.to_owned(),
            Self::Chunk {
                name,
                marshal: true,
            } => format!("{EXPORT_CHUNK_PREFIX}{name}"),
            Self::Chunk {
                name,
                marshal: false,
            } => format!("{RAW_CHUNK_PREFIX}{name}"),
            Self::ChunkUnchecked { name } => format!("{EXPORT_UNCHECKED_CHUNK_PREFIX}{name}"),
            Self::ChunkClient {
                name,
                marshal: true,
            } => format!("{EXPORT_CHUNK_PREFIX}{name}{EXPORT_CLIENT_SUFFIX}"),
            Self::ChunkClient {
                name,
                marshal: false,
            } => format!("{RAW_CHUNK_PREFIX}{name}{EXPORT_CLIENT_SUFFIX}"),
            Self::ChunkUncheckedClient { name } => {
                format!("{EXPORT_UNCHECKED_CHUNK_PREFIX}{name}{EXPORT_CLIENT_SUFFIX}")
            }
        }
    }
}

/// Decoded chunk name and `#[js_export(client)]` flag carried in `Linkage::Exported { chunk }`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LinkageChunkMeta<'a> {
    /// Declared manual code-split chunk name, if any.
    pub chunk: Option<&'a str>,
    /// Whether the export carried `#[js_export(client)]`.
    pub is_client: bool,
}

/// Encodes an optional chunk name and `is_client` flag into the wire string stored in
/// `Linkage::Exported { chunk }`.
#[must_use]
pub fn encode_linkage_chunk_meta(chunk: Option<&ChunkName>, is_client: bool) -> Option<String> {
    match (chunk, is_client) {
        (None, false) => None,
        (Some(name), false) => Some(name.as_str().to_owned()),
        (None, true) => Some(LINKAGE_CLIENT_MARKER.to_owned()),
        (Some(name), true) => Some(format!("{name}{LINKAGE_CLIENT_MARKER}")),
    }
}

/// Decodes the raw `Linkage::Exported { chunk }` string into its typed chunk name and
/// `#[js_export(client)]` flag.
#[must_use]
pub fn decode_linkage_chunk_meta(raw: Option<&str>) -> LinkageChunkMeta<'_> {
    let Some(raw) = raw else {
        return LinkageChunkMeta::default();
    };
    if raw == LINKAGE_CLIENT_MARKER {
        return LinkageChunkMeta {
            chunk: None,
            is_client: true,
        };
    }
    if let Some(chunk) = raw.strip_suffix(LINKAGE_CLIENT_MARKER) {
        return LinkageChunkMeta {
            chunk: (!chunk.is_empty()).then_some(chunk),
            is_client: true,
        };
    }
    LinkageChunkMeta {
        chunk: (!raw.is_empty()).then_some(raw),
        is_client: false,
    }
}

/// Whether `name` is valid as both a chunk identifier and an emitted JS filename stem.
#[must_use]
pub fn is_valid_chunk_name(name: &str) -> bool {
    ChunkName::parse(name).is_ok()
}

/// Encodes an [`ExportSection`] into its `link_section` wire literal.
#[must_use]
pub fn encode_export_section(section: &ExportSection) -> String {
    section.encode()
}

/// Decodes a `#[js_export]` `link_section` emitted by [`encode_export_section`].
#[must_use]
pub fn parse_export_section(section: &str) -> Option<ExportSection> {
    if section == RAW_CLIENT_SECTION {
        return Some(ExportSection::RawClient);
    }
    let (base, is_client) = match section.strip_suffix(EXPORT_CLIENT_SUFFIX) {
        Some(base) => (base, true),
        None => (section, false),
    };
    if base == EXPORT_MARSHAL_SECTION {
        return Some(if is_client {
            ExportSection::MarshalClient
        } else {
            ExportSection::MarshalOnly
        });
    }
    if base == EXPORT_UNCHECKED_SECTION {
        return Some(if is_client {
            ExportSection::MarshalUncheckedClient
        } else {
            ExportSection::MarshalUnchecked
        });
    }
    if let Some(rest) = base.strip_prefix(EXPORT_UNCHECKED_CHUNK_PREFIX) {
        let name = ChunkName::parse(rest).ok()?;
        return Some(if is_client {
            ExportSection::ChunkUncheckedClient { name }
        } else {
            ExportSection::ChunkUnchecked { name }
        });
    }
    if let Some(rest) = base.strip_prefix(EXPORT_CHUNK_PREFIX) {
        let name = ChunkName::parse(rest).ok()?;
        return Some(if is_client {
            ExportSection::ChunkClient {
                name,
                marshal: true,
            }
        } else {
            ExportSection::Chunk {
                name,
                marshal: true,
            }
        });
    }
    if let Some(rest) = base.strip_prefix(RAW_CHUNK_PREFIX) {
        let name = ChunkName::parse(rest).ok()?;
        return Some(if is_client {
            ExportSection::ChunkClient {
                name,
                marshal: false,
            }
        } else {
            ExportSection::Chunk {
                name,
                marshal: false,
            }
        });
    }
    None
}

/// Per-field behavioral flags carried in a unified export/codec schema (`#[js(skip)]`,
/// `#[js(default)]`, `#[js(skip_serializing_if_none)]`).
///
/// `Skip` is mutually exclusive with `skip_if_none` (and implies `Default::default()` on JS
/// input), making `skip && skip_if_none` unrepresentable.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ExportFieldFlags {
    /// `#[js(skip)]`: omit from JS output and construct via `Default::default()` on JS input.
    Skip,
    /// Field is serialized/deserialized with optional fallback and `Option::None` omission.
    Include {
        /// `#[js(default)]`: construct via `Default::default()` when absent/`undefined`/`null` on
        /// JS input.
        default: bool,
        /// `#[js(skip_serializing_if_none)]`: omit property on JS output when value is
        /// `Option::None`.
        skip_if_none: bool,
    },
}

impl Default for ExportFieldFlags {
    fn default() -> Self {
        Self::NONE
    }
}

impl ExportFieldFlags {
    /// Ordinary included field with no behavioral flags set.
    pub const NONE: Self = Self::Include {
        default: false,
        skip_if_none: false,
    };

    /// Whether no behavioral flags are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        matches!(
            self,
            Self::Include {
                default: false,
                skip_if_none: false,
            }
        )
    }

    /// Whether the field is skipped (`#[js(skip)]`).
    #[must_use]
    pub const fn is_skip(self) -> bool {
        matches!(self, Self::Skip)
    }

    /// Whether the field carries `#[js(default)]`.
    #[must_use]
    pub const fn is_default(self) -> bool {
        matches!(self, Self::Include { default: true, .. })
    }

    /// Whether the field carries `#[js(skip_serializing_if_none)]`.
    #[must_use]
    pub const fn skip_if_none(self) -> bool {
        matches!(
            self,
            Self::Include {
                skip_if_none: true,
                ..
            }
        )
    }

    /// Whether JS→Rust decoding needs `Default::default()` (`skip` or `default`).
    #[must_use]
    pub const fn needs_default(self) -> bool {
        matches!(self, Self::Skip | Self::Include { default: true, .. })
    }
}

/// One variant tag rename entry inside an enum [`ExportSchemaWire`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExportVariantWire {
    /// Rust variant identifier (with any leading `r#` stripped).
    pub rust_variant: String,
    /// JavaScript variant tag spelling.
    pub js_name: String,
}

/// One field override entry (common payload for struct and enum-variant fields).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExportFieldWire {
    /// Rust field identifier (with any leading `r#` stripped, or `"0"`, `"1"`, ... for tuple fields).
    pub rust_field: String,
    /// Explicit JavaScript property name override, if different from `rust_field`.
    pub js_name: Option<String>,
    /// Behavioral flags (`Skip`, or `Include { default, skip_if_none }`).
    pub flags: ExportFieldFlags,
}

/// One enum-variant field override entry inside [`ExportSchemaWire::Enum`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExportVariantFieldWire {
    /// Rust variant identifier (with any leading `r#` stripped).
    pub variant: String,
    /// Field rename and behavioral flags.
    pub field: ExportFieldWire,
}

/// Explicit JavaScript/TypeScript callback parameter names for one struct field inside
/// [`ExportSchemaWire::Struct`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExportFieldArgNamesWire {
    /// Rust field identifier (with any leading `r#` stripped, or `"0"`, `"1"`, ... for tuple fields).
    pub rust_field: String,
    /// Explicit JS/TS callback parameter names in positional order.
    pub arg_names: Vec<String>,
}

/// Explicit JavaScript/TypeScript callback parameter names for one enum-variant field inside
/// [`ExportSchemaWire::Enum`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExportVariantFieldArgNamesWire {
    /// Rust variant identifier (with any leading `r#` stripped).
    pub variant: String,
    /// Field callback parameter names.
    pub field: ExportFieldArgNamesWire,
}

/// Unified struct/enum JS marshaling schema carried across crate boundaries via
/// [`EXPORT_SCHEMA_CONST_NAME`], [`TO_JS_SCHEMA_CONST_NAME`], or [`FROM_JS_SCHEMA_CONST_NAME`].
///
/// Splitting `Empty`, `Struct`, and `Enum` prevents mixed struct/enum schemas: structs cannot
/// carry enum tags, variant renames, or variant-scoped fields, and enums cannot carry variant-less
/// struct fields.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum ExportSchemaWire {
    /// No schema overrides (`""` on the wire).
    #[default]
    Empty,
    /// Struct type rename, field overrides, and explicit callback parameter names.
    Struct {
        /// Optional custom TypeScript/JS type name (`#[js_export(name = "..")]`).
        js_name: Option<String>,
        /// Per-field JavaScript property renames and behavioral flags.
        fields: Vec<ExportFieldWire>,
        /// Per-field explicit callback parameter names (`#[js(arg = "..")]` / `#[js(args(..))]`).
        field_arg_names: Vec<ExportFieldArgNamesWire>,
    },
    /// Enum type rename, discriminant tag, variant renames, variant-scoped field overrides, and
    /// explicit callback parameter names.
    Enum {
        /// Optional custom TypeScript/JS type name (`#[js_export(name = "..")]`).
        js_name: Option<String>,
        /// Optional custom enum discriminant property name (`#[js(tag = "..")]` / `#[js_export(tag = "..")]`).
        tag: Option<String>,
        /// Per-variant JavaScript tag name overrides.
        variants: Vec<ExportVariantWire>,
        /// Per-variant-field JavaScript property renames and behavioral flags.
        fields: Vec<ExportVariantFieldWire>,
        /// Per-variant-field explicit callback parameter names (`#[js(arg = "..")]` / `#[js(args(..))]`).
        field_arg_names: Vec<ExportVariantFieldArgNamesWire>,
    },
}

impl ExportSchemaWire {
    /// Builds a normalized struct schema (`Empty` when `fields` has no effective entries).
    #[must_use]
    pub fn for_struct(fields: Vec<ExportFieldWire>) -> Self {
        Self::for_struct_with_arg_names(None, fields, Vec::new())
    }

    /// Builds a normalized struct schema with an optional custom JS/TS type name.
    #[must_use]
    pub fn for_struct_named(js_name: Option<String>, fields: Vec<ExportFieldWire>) -> Self {
        Self::for_struct_with_arg_names(js_name, fields, Vec::new())
    }

    /// Builds a normalized struct schema with optional custom JS/TS type name, field overrides,
    /// and explicit callback parameter names.
    #[must_use]
    pub fn for_struct_with_arg_names(
        js_name: Option<String>,
        fields: Vec<ExportFieldWire>,
        field_arg_names: Vec<ExportFieldArgNamesWire>,
    ) -> Self {
        let fields: Vec<ExportFieldWire> = fields
            .into_iter()
            .filter(|f| f.js_name.is_some() || !f.flags.is_empty())
            .collect();
        let field_arg_names: Vec<ExportFieldArgNamesWire> = field_arg_names
            .into_iter()
            .filter(|f| !f.arg_names.is_empty())
            .collect();
        if js_name.is_none() && fields.is_empty() && field_arg_names.is_empty() {
            Self::Empty
        } else {
            Self::Struct {
                js_name,
                fields,
                field_arg_names,
            }
        }
    }

    /// Builds a normalized enum schema (`Empty` when `tag`, `variants`, and `fields` are all empty).
    #[must_use]
    pub fn for_enum(
        tag: Option<String>,
        variants: Vec<ExportVariantWire>,
        fields: Vec<ExportVariantFieldWire>,
    ) -> Self {
        Self::for_enum_with_arg_names(None, tag, variants, fields, Vec::new())
    }

    /// Builds a normalized enum schema with an optional custom JS/TS type name.
    #[must_use]
    pub fn for_enum_named(
        js_name: Option<String>,
        tag: Option<String>,
        variants: Vec<ExportVariantWire>,
        fields: Vec<ExportVariantFieldWire>,
    ) -> Self {
        Self::for_enum_with_arg_names(js_name, tag, variants, fields, Vec::new())
    }

    /// Builds a normalized enum schema with optional custom JS/TS type name, tag, variant renames,
    /// variant-scoped field overrides, and explicit callback parameter names.
    #[must_use]
    pub fn for_enum_with_arg_names(
        js_name: Option<String>,
        tag: Option<String>,
        variants: Vec<ExportVariantWire>,
        fields: Vec<ExportVariantFieldWire>,
        field_arg_names: Vec<ExportVariantFieldArgNamesWire>,
    ) -> Self {
        let fields: Vec<ExportVariantFieldWire> = fields
            .into_iter()
            .filter(|f| f.field.js_name.is_some() || !f.field.flags.is_empty())
            .collect();
        let field_arg_names: Vec<ExportVariantFieldArgNamesWire> = field_arg_names
            .into_iter()
            .filter(|f| !f.field.arg_names.is_empty())
            .collect();
        if js_name.is_none()
            && tag.is_none()
            && variants.is_empty()
            && fields.is_empty()
            && field_arg_names.is_empty()
        {
            Self::Empty
        } else {
            Self::Enum {
                js_name,
                tag,
                variants,
                fields,
                field_arg_names,
            }
        }
    }

    /// Whether this schema has no type rename, tag, variant renames, field overrides, or callback
    /// parameter names.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::Struct {
                js_name,
                fields,
                field_arg_names,
            } => js_name.is_none() && fields.is_empty() && field_arg_names.is_empty(),
            Self::Enum {
                js_name,
                tag,
                variants,
                fields,
                field_arg_names,
            } => {
                js_name.is_none()
                    && tag.is_none()
                    && variants.is_empty()
                    && fields.is_empty()
                    && field_arg_names.is_empty()
            }
        }
    }

    /// Returns the custom TypeScript/JS type name (`#[js_export(name = "..")]`), if present.
    #[must_use]
    pub fn js_name(&self) -> Option<&str> {
        match self {
            Self::Struct { js_name, .. } | Self::Enum { js_name, .. } => js_name.as_deref(),
            Self::Empty => None,
        }
    }

    /// Returns the custom enum discriminant tag name, if present.
    #[must_use]
    pub fn tag(&self) -> Option<&str> {
        match self {
            Self::Enum { tag, .. } => tag.as_deref(),
            Self::Empty | Self::Struct { .. } => None,
        }
    }

    /// Looks up a JavaScript variant tag rename for `rust_variant`.
    #[must_use]
    pub fn variant_js_name(&self, rust_variant: &str) -> Option<&str> {
        match self {
            Self::Enum { variants, .. } => variants
                .iter()
                .find(|v| v.rust_variant == rust_variant)
                .map(|v| v.js_name.as_str()),
            Self::Empty | Self::Struct { .. } => None,
        }
    }

    /// Looks up the field override entry for `(variant, rust_field)`.
    #[must_use]
    pub fn field(&self, variant: Option<&str>, rust_field: &str) -> Option<&ExportFieldWire> {
        match (self, variant) {
            (Self::Struct { fields, .. }, None) => {
                fields.iter().find(|f| f.rust_field == rust_field)
            }
            (Self::Enum { fields, .. }, Some(var)) => fields
                .iter()
                .find(|f| f.variant == var && f.field.rust_field == rust_field)
                .map(|f| &f.field),
            _ => None,
        }
    }

    /// Looks up an explicit JavaScript property rename for `(variant, rust_field)`.
    #[must_use]
    pub fn field_js_name(&self, variant: Option<&str>, rust_field: &str) -> Option<&str> {
        self.field(variant, rust_field)
            .and_then(|f| f.js_name.as_deref())
    }

    /// Looks up behavioral flags for `(variant, rust_field)`.
    #[must_use]
    pub fn field_flags(&self, variant: Option<&str>, rust_field: &str) -> ExportFieldFlags {
        self.field(variant, rust_field)
            .map_or(ExportFieldFlags::NONE, |f| f.flags)
    }

    /// Looks up explicit JavaScript/TypeScript callback parameter names for `(variant, rust_field)`.
    #[must_use]
    pub fn field_arg_names(&self, variant: Option<&str>, rust_field: &str) -> Option<&[String]> {
        match (self, variant) {
            (
                Self::Struct {
                    field_arg_names, ..
                },
                None,
            ) => field_arg_names
                .iter()
                .find(|f| f.rust_field == rust_field)
                .filter(|f| !f.arg_names.is_empty())
                .map(|f| f.arg_names.as_slice()),
            (
                Self::Enum {
                    field_arg_names, ..
                },
                Some(var),
            ) => field_arg_names
                .iter()
                .find(|f| f.variant == var && f.field.rust_field == rust_field)
                .filter(|f| !f.field.arg_names.is_empty())
                .map(|f| f.field.arg_names.as_slice()),
            _ => None,
        }
    }
}

fn escape_schema_token(raw: &str, out: &mut String) {
    for ch in raw.chars() {
        match ch {
            '%' => out.push_str("%25"),
            '\t' => out.push_str("%09"),
            '\n' => out.push_str("%0A"),
            '\r' => out.push_str("%0D"),
            other => out.push(other),
        }
    }
}

fn unescape_schema_token(raw: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = hex_nibble(bytes[i + 1])?;
            let lo = hex_nibble(bytes[i + 2])?;
            out.push(((hi << 4) | lo) as char);
            i += 3;
        } else {
            let rest = &raw[i..];
            let ch = rest.chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn write_field_line(out: &mut String, variant: Option<&str>, f: &ExportFieldWire) {
    if f.js_name.is_none() && f.flags.is_empty() {
        return;
    }
    if !out.is_empty() {
        out.push('\n');
    }
    out.push_str("f\t");
    if let Some(var) = variant {
        escape_schema_token(var, out);
    }
    out.push('\t');
    escape_schema_token(&f.rust_field, out);
    out.push('\t');
    if let Some(js_name) = &f.js_name {
        escape_schema_token(js_name, out);
    }
    out.push('\t');
    match f.flags {
        ExportFieldFlags::Skip => out.push('s'),
        ExportFieldFlags::Include {
            default,
            skip_if_none,
        } => {
            if default {
                out.push('d');
            }
            if skip_if_none {
                out.push('n');
            }
        }
    }
}

fn write_arg_names_line(out: &mut String, variant: Option<&str>, f: &ExportFieldArgNamesWire) {
    if f.arg_names.is_empty() {
        return;
    }
    if !out.is_empty() {
        out.push('\n');
    }
    out.push_str("a\t");
    if let Some(var) = variant {
        escape_schema_token(var, out);
    }
    out.push('\t');
    escape_schema_token(&f.rust_field, out);
    for arg in &f.arg_names {
        out.push('\t');
        escape_schema_token(arg, out);
    }
}

/// Encodes an [`ExportSchemaWire`] into a lossless, deterministic, line-oriented string constant.
#[must_use]
pub fn encode_export_schema(schema: &ExportSchemaWire) -> String {
    let mut out = String::new();
    match schema {
        ExportSchemaWire::Empty => {}
        ExportSchemaWire::Struct {
            js_name,
            fields,
            field_arg_names,
        } => {
            if let Some(name) = js_name {
                out.push_str("ns\t");
                escape_schema_token(name, &mut out);
            }
            for f in fields {
                write_field_line(&mut out, None, f);
            }
            for a in field_arg_names {
                write_arg_names_line(&mut out, None, a);
            }
        }
        ExportSchemaWire::Enum {
            js_name,
            tag,
            variants,
            fields,
            field_arg_names,
        } => {
            if let Some(name) = js_name {
                out.push_str("ne\t");
                escape_schema_token(name, &mut out);
            }
            if let Some(tag) = tag {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str("t\t");
                escape_schema_token(tag, &mut out);
            }
            for v in variants {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str("v\t");
                escape_schema_token(&v.rust_variant, &mut out);
                out.push('\t');
                escape_schema_token(&v.js_name, &mut out);
            }
            for f in fields {
                write_field_line(&mut out, Some(&f.variant), &f.field);
            }
            for a in field_arg_names {
                write_arg_names_line(&mut out, Some(&a.variant), &a.field);
            }
        }
    }
    out
}

fn parse_field_flags(raw_flags: &str) -> Option<ExportFieldFlags> {
    let mut skip = false;
    let mut default = false;
    let mut skip_if_none = false;
    for ch in raw_flags.chars() {
        match ch {
            's' => {
                if skip {
                    return None;
                }
                skip = true;
            }
            'd' => {
                if default {
                    return None;
                }
                default = true;
            }
            'n' => {
                if skip_if_none {
                    return None;
                }
                skip_if_none = true;
            }
            _ => return None,
        }
    }
    if skip {
        if default || skip_if_none {
            return None;
        }
        Some(ExportFieldFlags::Skip)
    } else {
        Some(ExportFieldFlags::Include {
            default,
            skip_if_none,
        })
    }
}

/// Parses an [`ExportSchemaWire`] encoded by [`encode_export_schema`].
///
/// Rejects malformed lines, invalid/conflicting field flags (such as `skip` combined with
/// `skip_if_none` or `default`), duplicate `t` tag lines, and schemas that mix struct and enum
/// entries.
#[must_use]
pub fn parse_export_schema(encoded: &str) -> Option<ExportSchemaWire> {
    if encoded.is_empty() {
        return Some(ExportSchemaWire::Empty);
    }

    let mut schema = ExportSchemaWire::Empty;
    for line in encoded.split('\n') {
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        match parts.as_slice() {
            ["ns", raw_name] => {
                let name_val = unescape_schema_token(raw_name)?;
                match &mut schema {
                    ExportSchemaWire::Empty => {
                        schema = ExportSchemaWire::Struct {
                            js_name: Some(name_val),
                            fields: Vec::new(),
                            field_arg_names: Vec::new(),
                        };
                    }
                    ExportSchemaWire::Struct { js_name, .. } => {
                        if js_name.is_some() {
                            return None;
                        }
                        *js_name = Some(name_val);
                    }
                    ExportSchemaWire::Enum { .. } => return None,
                }
            }
            ["ne", raw_name] => {
                let name_val = unescape_schema_token(raw_name)?;
                match &mut schema {
                    ExportSchemaWire::Empty => {
                        schema = ExportSchemaWire::Enum {
                            js_name: Some(name_val),
                            tag: None,
                            variants: Vec::new(),
                            fields: Vec::new(),
                            field_arg_names: Vec::new(),
                        };
                    }
                    ExportSchemaWire::Enum { js_name, .. } => {
                        if js_name.is_some() {
                            return None;
                        }
                        *js_name = Some(name_val);
                    }
                    ExportSchemaWire::Struct { .. } => return None,
                }
            }
            ["t", raw_tag] => {
                let tag_val = unescape_schema_token(raw_tag)?;
                match &mut schema {
                    ExportSchemaWire::Empty => {
                        schema = ExportSchemaWire::Enum {
                            js_name: None,
                            tag: Some(tag_val),
                            variants: Vec::new(),
                            fields: Vec::new(),
                            field_arg_names: Vec::new(),
                        };
                    }
                    ExportSchemaWire::Enum { tag, .. } => {
                        if tag.is_some() {
                            return None;
                        }
                        *tag = Some(tag_val);
                    }
                    ExportSchemaWire::Struct { .. } => return None,
                }
            }
            ["v", raw_rust, raw_js] => {
                let entry = ExportVariantWire {
                    rust_variant: unescape_schema_token(raw_rust)?,
                    js_name: unescape_schema_token(raw_js)?,
                };
                match &mut schema {
                    ExportSchemaWire::Empty => {
                        schema = ExportSchemaWire::Enum {
                            js_name: None,
                            tag: None,
                            variants: vec![entry],
                            fields: Vec::new(),
                            field_arg_names: Vec::new(),
                        };
                    }
                    ExportSchemaWire::Enum { variants, .. } => variants.push(entry),
                    ExportSchemaWire::Struct { .. } => return None,
                }
            }
            ["f", raw_var, raw_field, raw_js, raw_flags] => {
                let rust_field = unescape_schema_token(raw_field)?;
                let js_name = if raw_js.is_empty() {
                    None
                } else {
                    Some(unescape_schema_token(raw_js)?)
                };
                let flags = parse_field_flags(raw_flags)?;
                let field = ExportFieldWire {
                    rust_field,
                    js_name,
                    flags,
                };
                if raw_var.is_empty() {
                    match &mut schema {
                        ExportSchemaWire::Empty => {
                            schema = ExportSchemaWire::Struct {
                                js_name: None,
                                fields: vec![field],
                                field_arg_names: Vec::new(),
                            };
                        }
                        ExportSchemaWire::Struct { fields, .. } => fields.push(field),
                        ExportSchemaWire::Enum { .. } => return None,
                    }
                } else {
                    let variant = unescape_schema_token(raw_var)?;
                    let vfield = ExportVariantFieldWire { variant, field };
                    match &mut schema {
                        ExportSchemaWire::Empty => {
                            schema = ExportSchemaWire::Enum {
                                js_name: None,
                                tag: None,
                                variants: Vec::new(),
                                fields: vec![vfield],
                                field_arg_names: Vec::new(),
                            };
                        }
                        ExportSchemaWire::Enum { fields, .. } => fields.push(vfield),
                        ExportSchemaWire::Struct { .. } => return None,
                    }
                }
            }
            ["a", raw_var, raw_field, raw_args @ ..] if !raw_args.is_empty() => {
                if raw_field.is_empty() {
                    return None;
                }
                let rust_field = unescape_schema_token(raw_field)?;
                if rust_field.is_empty() {
                    return None;
                }
                let mut arg_names = Vec::with_capacity(raw_args.len());
                for raw_arg in raw_args {
                    if raw_arg.is_empty() {
                        return None;
                    }
                    let arg = unescape_schema_token(raw_arg)?;
                    if arg.is_empty() {
                        return None;
                    }
                    arg_names.push(arg);
                }
                let entry = ExportFieldArgNamesWire {
                    rust_field,
                    arg_names,
                };
                if raw_var.is_empty() {
                    match &mut schema {
                        ExportSchemaWire::Empty => {
                            schema = ExportSchemaWire::Struct {
                                js_name: None,
                                fields: Vec::new(),
                                field_arg_names: vec![entry],
                            };
                        }
                        ExportSchemaWire::Struct {
                            field_arg_names, ..
                        } => {
                            if field_arg_names
                                .iter()
                                .any(|existing| existing.rust_field == entry.rust_field)
                            {
                                return None;
                            }
                            field_arg_names.push(entry);
                        }
                        ExportSchemaWire::Enum { .. } => return None,
                    }
                } else {
                    let variant = unescape_schema_token(raw_var)?;
                    let ventry = ExportVariantFieldArgNamesWire {
                        variant,
                        field: entry,
                    };
                    match &mut schema {
                        ExportSchemaWire::Empty => {
                            schema = ExportSchemaWire::Enum {
                                js_name: None,
                                tag: None,
                                variants: Vec::new(),
                                fields: Vec::new(),
                                field_arg_names: vec![ventry],
                            };
                        }
                        ExportSchemaWire::Enum {
                            field_arg_names, ..
                        } => {
                            if field_arg_names.iter().any(|existing| {
                                existing.variant == ventry.variant
                                    && existing.field.rust_field == ventry.field.rust_field
                            }) {
                                return None;
                            }
                            field_arg_names.push(ventry);
                        }
                        ExportSchemaWire::Struct { .. } => return None,
                    }
                }
            }
            _ => return None,
        }
    }
    Some(schema)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_all_export_section_shapes() {
        assert_eq!(ExportSection::from_parts(false, None), None);
        assert_eq!(
            ExportSection::from_parts(true, None).map(|s| s.encode()),
            Some(EXPORT_MARSHAL_SECTION.to_owned())
        );
        assert_eq!(
            parse_export_section(EXPORT_MARSHAL_SECTION),
            Some(ExportSection::MarshalOnly)
        );
        assert!(ExportSection::MarshalOnly.is_marshaled());
        assert!(!ExportSection::MarshalOnly.is_unchecked());
        assert_eq!(ExportSection::MarshalOnly.chunk(), None);

        assert_eq!(
            ExportSection::from_parts_checked(true, true, None),
            Some(ExportSection::MarshalUnchecked)
        );
        assert_eq!(
            parse_export_section(EXPORT_UNCHECKED_SECTION),
            Some(ExportSection::MarshalUnchecked)
        );
        assert!(ExportSection::MarshalUnchecked.is_marshaled());
        assert!(ExportSection::MarshalUnchecked.is_unchecked());

        let chunk_name = ChunkName::parse("counter-1").expect("valid chunk name");
        let unchecked_chunk = ExportSection::ChunkUnchecked {
            name: chunk_name.clone(),
        };
        let encoded_unchecked = encode_export_section(&unchecked_chunk);
        assert_eq!(
            parse_export_section(&encoded_unchecked),
            Some(unchecked_chunk.clone())
        );
        assert!(unchecked_chunk.is_marshaled());
        assert!(unchecked_chunk.is_unchecked());
        assert_eq!(
            unchecked_chunk.chunk().map(ChunkName::as_str),
            Some("counter-1")
        );

        let drop_suffixed = try_encode_class_drop_with_suffix("Counter", "a1b2c3d4").unwrap();
        assert_eq!(
            parse_class_export(&drop_suffixed),
            Some(("Counter", ClassExportOp::Drop))
        );
        assert_eq!(RenameRule::parse("none"), Some(RenameRule::None));
        assert_eq!(RenameRule::None.apply("user_name"), "user_name");
        assert_eq!(RenameRule::None.apply("r#type"), "type");
        for marshal in [true, false] {
            let section = ExportSection::Chunk {
                name: chunk_name.clone(),
                marshal,
            };
            let encoded = encode_export_section(&section);
            assert_eq!(parse_export_section(&encoded), Some(section.clone()));
            assert_eq!(section.is_marshaled(), marshal);
            assert!(!section.is_client());
            assert_eq!(section.chunk().map(ChunkName::as_str), Some("counter-1"));
        }

        // Client-pinned export sections and linkage target encoding round-trip cleanly.
        for (marshal, unchecked, client, chunk) in [
            (true, false, true, None),
            (true, true, true, None),
            (false, false, true, None),
            (true, false, true, Some(chunk_name.clone())),
            (true, true, true, Some(chunk_name.clone())),
            (false, false, true, Some(chunk_name)),
        ] {
            let section =
                ExportSection::from_parts_with_client(marshal, unchecked, client, chunk.clone())
                    .expect("client export section");
            let encoded = section.encode();
            assert_eq!(parse_export_section(&encoded), Some(section.clone()));
            assert_eq!(section.is_marshaled(), marshal);
            assert_eq!(section.is_unchecked(), unchecked);
            assert!(section.is_client());
            assert_eq!(section.chunk(), chunk.as_ref());

            let linkage_target = section.encode_linkage_target();
            let decoded = decode_linkage_chunk_meta(linkage_target.as_deref());
            assert_eq!(
                decoded,
                LinkageChunkMeta {
                    chunk: chunk.as_ref().map(ChunkName::as_str),
                    is_client: true,
                }
            );
        }
        assert_eq!(
            decode_linkage_chunk_meta(Some("modal")),
            LinkageChunkMeta {
                chunk: Some("modal"),
                is_client: false,
            }
        );
        assert_eq!(
            decode_linkage_chunk_meta(None),
            LinkageChunkMeta {
                chunk: None,
                is_client: false,
            }
        );
    }

    #[test]
    fn rejects_malformed_chunk_sections_and_names() {
        assert_eq!(ChunkName::parse(""), Err(ChunkNameError::Empty));
        assert_eq!(
            ChunkName::parse("a/b"),
            Err(ChunkNameError::InvalidChar('/'))
        );
        assert_eq!(
            ChunkName::parse("a:b"),
            Err(ChunkNameError::InvalidChar(':'))
        );
        assert_eq!(
            ChunkName::parse("a.b"),
            Err(ChunkNameError::InvalidChar('.'))
        );
        assert_eq!(
            ChunkName::parse("a b"),
            Err(ChunkNameError::InvalidChar(' '))
        );
        assert!(is_valid_chunk_name("counter_1-a$b"));

        assert_eq!(parse_export_section("mires.export.v1.chunk."), None);
        assert_eq!(parse_export_section("mires.export.v1.chunk.a.b"), None);
        assert_eq!(parse_export_section("mires.export.v1.chunk..client"), None);
        assert_eq!(
            parse_export_section("mires.export.v1.chunk.a.b.client"),
            None
        );
        assert_eq!(parse_export_section("mires.chunk.v1."), None);
        assert_eq!(parse_export_section("mires.chunk.v1.shared.foo"), None);
        assert_eq!(parse_export_section("mires.export.out.v1"), None);
        assert_eq!(parse_export_section("mires.export.out.v1.client"), None);
    }

    #[test]
    fn try_encode_symbol_apis_reject_invalid_names_without_panicking() {
        assert_eq!(
            try_encode_class_export("", ClassExportOp::Ctor),
            Err(ExportSymbolError::EmptyClassName)
        );
        assert_eq!(
            try_encode_class_export("1Widget", ClassExportOp::Ctor),
            Err(ExportSymbolError::LeadingDigitClassName(
                "1Widget".to_owned()
            ))
        );
        for empty_op in [
            ClassExportOp::Method(""),
            ClassExportOp::ConsumingMethod(""),
            ClassExportOp::StaticCtor(""),
            ClassExportOp::StaticMethod(""),
            ClassExportOp::Getter(""),
            ClassExportOp::Setter(""),
        ] {
            assert_eq!(
                try_encode_class_export("Widget", empty_op),
                Err(ExportSymbolError::EmptyMemberName)
            );
        }
        assert_eq!(
            try_encode_default_export(""),
            Err(ExportSymbolError::EmptyDefaultName)
        );
    }

    #[test]
    fn round_trips_class_exports_including_dollar_names_and_reserved_method_prefixes() {
        for class_name in ["Counter", "Foo$Bar", "$Widget", "$", "A$$B$"] {
            for op in [
                ClassExportOp::Drop,
                ClassExportOp::Ctor,
                ClassExportOp::Method("increment"),
                ClassExportOp::Method("$get"),
                ClassExportOp::Method("my$method"),
                ClassExportOp::Method("$"),
                ClassExportOp::Method("new"),
                ClassExportOp::Method("__drop"),
                ClassExportOp::Method("__take$sneaky"),
                ClassExportOp::Method("__static$sneaky"),
                ClassExportOp::Method("__static_ctor$sneaky"),
                ClassExportOp::Method("__m$nested"),
                ClassExportOp::ConsumingMethod("intoValue"),
                ClassExportOp::ConsumingMethod("$take"),
                ClassExportOp::ConsumingMethod("take$all"),
                ClassExportOp::StaticCtor("fromZero"),
                ClassExportOp::StaticCtor("$create"),
                ClassExportOp::StaticMethod("version"),
                ClassExportOp::StaticMethod("$ver"),
            ] {
                let encoded = try_encode_class_export(class_name, op).expect("valid export");
                assert!(
                    encoded.starts_with(CLASS_EXPORT_PREFIX),
                    "missing prefix: {encoded}"
                );
                assert!(
                    encoded
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$')),
                    "emitted symbol must remain a valid JS identifier: {encoded}"
                );
                assert_eq!(
                    parse_class_export(&encoded),
                    Some((class_name, op)),
                    "failed round-trip for class `{class_name}` op `{op:?}` -> `{encoded}`"
                );
            }
        }
    }

    #[test]
    fn parses_legacy_and_explicitly_length_prefixed_class_exports() {
        assert_eq!(
            parse_class_export("__mires_cls$Counter$__drop"),
            Some(("Counter", ClassExportOp::Drop))
        );
        assert_eq!(
            parse_class_export("__mires_cls$Counter$new"),
            Some(("Counter", ClassExportOp::Ctor))
        );
        assert_eq!(
            parse_class_export("__mires_cls$Counter$increment"),
            Some(("Counter", ClassExportOp::Method("increment")))
        );
        assert_eq!(
            parse_class_export("__mires_cls$Counter$__take$intoValue"),
            Some(("Counter", ClassExportOp::ConsumingMethod("intoValue")))
        );
        assert_eq!(
            parse_class_export("__mires_cls$Counter$__static_ctor$fromZero"),
            Some(("Counter", ClassExportOp::StaticCtor("fromZero")))
        );
        assert_eq!(
            parse_class_export("__mires_cls$Counter$__static$version"),
            Some(("Counter", ClassExportOp::StaticMethod("version")))
        );
        assert_eq!(
            parse_class_export("__mires_cls$7$Counter$new"),
            Some(("Counter", ClassExportOp::Ctor))
        );
        assert_eq!(
            try_encode_class_export("Foo$Bar", ClassExportOp::ConsumingMethod("$take")).unwrap(),
            "__mires_cls$7$Foo$Bar$__take$$take"
        );
        assert_eq!(
            try_encode_class_export("$Widget", ClassExportOp::Method("$get")).unwrap(),
            "__mires_cls$7$$Widget$$get"
        );
    }

    #[test]
    fn rejects_malformed_class_exports() {
        for bad in [
            "",
            "Counter",
            "__mires_cls$",
            "__mires_cls$$new",
            "__mires_cls$Counter$",
            "__mires_cls$0$$new",
            "__mires_cls$99$Foo$new",
            "__mires_cls$3$FooBar$new",
            "__mires_cls$3a$Foo$new",
            "__mires_cls$3$123$new",
            "__mires_cls$2$a🦀$new",
            "__mires_cls$Counter$__take$",
            "__mires_cls$Counter$__static$",
            "__mires_cls$Counter$__static_ctor$",
            "__mires_cls$Counter$__m$",
        ] {
            assert_eq!(
                parse_class_export(bad),
                None,
                "malformed class export `{bad}` must be rejected"
            );
        }
    }

    #[test]
    fn js_reserved_words_are_sorted_and_lookup_matches() {
        assert!(
            JS_RESERVED_WORDS.windows(2).all(|pair| pair[0] < pair[1]),
            "JS_RESERVED_WORDS must remain strictly sorted for binary_search"
        );
        for &word in JS_RESERVED_WORDS {
            assert!(
                is_js_reserved_word(word),
                "expected `{word}` to be reserved"
            );
        }
        for non_reserved in [
            "",
            "foo",
            "async",
            "of",
            "get",
            "set",
            "globalThis",
            "undefined",
        ] {
            assert!(
                !is_js_reserved_word(non_reserved),
                "expected `{non_reserved}` not to be reserved"
            );
        }
    }

    #[test]
    fn round_trips_default_exports_and_rejects_empty_or_unprefixed() {
        for local_name in ["app", "renderMarkdown", "App", "Foo$Bar", "$Widget"] {
            let encoded = try_encode_default_export(local_name).expect("valid default export");
            assert!(
                encoded.starts_with(DEFAULT_EXPORT_PREFIX),
                "missing default prefix: {encoded}"
            );
            assert!(
                encoded
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$')),
                "default export symbol must remain a valid JS identifier: {encoded}"
            );
            assert_eq!(parse_default_export(&encoded), Some(local_name));
        }

        for non_default in [
            "",
            "app",
            "default",
            "__mires_default$",
            "__mires_cls$App$new",
        ] {
            assert_eq!(
                parse_default_export(non_default),
                None,
                "`{non_default}` must not parse as a default export"
            );
        }
    }

    #[test]
    fn round_trips_default_exported_classes_for_all_ops() {
        for class_name in ["App", "Foo$Bar", "$Widget"] {
            let wire_class = try_encode_default_export(class_name).expect("valid default");
            for op in [
                ClassExportOp::Drop,
                ClassExportOp::Ctor,
                ClassExportOp::Method("render"),
                ClassExportOp::Method("$get"),
                ClassExportOp::Method("new"),
                ClassExportOp::Method("__drop"),
                ClassExportOp::ConsumingMethod("intoHtml"),
                ClassExportOp::StaticCtor("fromSeed"),
                ClassExportOp::StaticMethod("version"),
                ClassExportOp::Getter("count"),
                ClassExportOp::Setter("count"),
            ] {
                let encoded = try_encode_class_export(&wire_class, op).expect("valid class export");
                assert!(
                    encoded
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$')),
                    "default class symbol must remain a valid JS identifier: {encoded}"
                );
                let (raw_class, parsed_op) =
                    parse_class_export(&encoded).expect("default class symbol parses");
                assert_eq!(parsed_op, op);
                assert_eq!(parse_default_export(raw_class), Some(class_name));
            }
        }
    }

    #[test]
    fn round_trips_getter_setter_and_reserved_accessor_prefixes() {
        for class_name in ["Counter", "Foo$Bar"] {
            for op in [
                ClassExportOp::Getter("value"),
                ClassExportOp::Setter("value"),
                ClassExportOp::Getter("$count"),
                ClassExportOp::Setter("$count"),
                ClassExportOp::Method("__get$sneaky"),
                ClassExportOp::Method("__set$sneaky"),
            ] {
                let encoded = try_encode_class_export(class_name, op).expect("valid export");
                assert_eq!(parse_class_export(&encoded), Some((class_name, op)));
            }
        }
        assert_eq!(parse_class_export("__mires_cls$Counter$__get$"), None);
        assert_eq!(parse_class_export("__mires_cls$Counter$__set$"), None);
    }

    #[test]
    fn rename_rule_supports_all_five_casing_conventions() {
        for (raw, expected) in [
            ("camelCase", RenameRule::CamelCase),
            ("snake_case", RenameRule::SnakeCase),
            ("PascalCase", RenameRule::PascalCase),
            ("kebab-case", RenameRule::KebabCase),
            ("SCREAMING_SNAKE_CASE", RenameRule::ScreamingSnakeCase),
        ] {
            assert_eq!(RenameRule::parse(raw), Some(expected));
            assert_eq!(expected.as_str(), raw);
        }
        assert_eq!(RenameRule::parse("unknown"), None);

        assert_eq!(RenameRule::CamelCase.apply("user_id"), "userId");
        assert_eq!(RenameRule::CamelCase.apply("OrderCreated"), "orderCreated");
        assert_eq!(
            RenameRule::CamelCase.apply("_leading_name_"),
            "_leadingName_"
        );
        assert_eq!(RenameRule::SnakeCase.apply("OrderCreated"), "order_created");
        assert_eq!(RenameRule::SnakeCase.apply("HTTPResponse"), "http_response");
        assert_eq!(RenameRule::PascalCase.apply("user_name"), "UserName");
        assert_eq!(RenameRule::KebabCase.apply("OrderCreated"), "order-created");
        assert_eq!(RenameRule::KebabCase.apply("user_name"), "user-name");
        assert_eq!(
            RenameRule::ScreamingSnakeCase.apply("order_created"),
            "ORDER_CREATED"
        );
        assert_eq!(
            RenameRule::ScreamingSnakeCase.apply("OrderCreated"),
            "ORDER_CREATED"
        );
        assert_eq!(RenameRule::CamelCase.apply("r#type_id"), "typeId");
    }

    #[test]
    fn round_trips_struct_and_enum_schemas_and_rejects_mixed_or_conflicting_flags() {
        let empty = ExportSchemaWire::Empty;
        assert_eq!(encode_export_schema(&empty), "");
        assert_eq!(parse_export_schema(""), Some(empty));

        let struct_schema = ExportSchemaWire::for_struct(vec![
            ExportFieldWire {
                rust_field: "user_name".to_owned(),
                js_name: Some("userName".to_owned()),
                flags: ExportFieldFlags::Include {
                    default: true,
                    skip_if_none: false,
                },
            },
            ExportFieldWire {
                rust_field: "secret".to_owned(),
                js_name: None,
                flags: ExportFieldFlags::Skip,
            },
        ]);
        let encoded_struct = encode_export_schema(&struct_schema);
        let decoded_struct = parse_export_schema(&encoded_struct).expect("struct schema parses");
        assert_eq!(decoded_struct, struct_schema);
        assert_eq!(
            decoded_struct.field_js_name(None, "user_name"),
            Some("userName")
        );
        assert!(decoded_struct.field_flags(None, "secret").is_skip());
        assert!(decoded_struct.field_flags(None, "user_name").is_default());
        assert_eq!(decoded_struct.tag(), None);

        let enum_schema = ExportSchemaWire::for_enum(
            Some("event-type".to_owned()),
            vec![
                ExportVariantWire {
                    rust_variant: "ResizeView".to_owned(),
                    js_name: "resize-view".to_owned(),
                },
                ExportVariantWire {
                    rust_variant: "Ping".to_owned(),
                    js_name: "ping%pong\t1\n2".to_owned(),
                },
            ],
            vec![
                ExportVariantFieldWire {
                    variant: "ResizeView".to_owned(),
                    field: ExportFieldWire {
                        rust_field: "internal_cache".to_owned(),
                        js_name: None,
                        flags: ExportFieldFlags::Skip,
                    },
                },
                ExportVariantFieldWire {
                    variant: "ResizeView".to_owned(),
                    field: ExportFieldWire {
                        rust_field: "label".to_owned(),
                        js_name: Some("view-label=1".to_owned()),
                        flags: ExportFieldFlags::Include {
                            default: true,
                            skip_if_none: true,
                        },
                    },
                },
            ],
        );
        let encoded_enum = encode_export_schema(&enum_schema);
        let decoded_enum = parse_export_schema(&encoded_enum).expect("enum schema parses");
        assert_eq!(decoded_enum, enum_schema);
        assert_eq!(decoded_enum.tag(), Some("event-type"));
        assert_eq!(
            decoded_enum.variant_js_name("ResizeView"),
            Some("resize-view")
        );
        assert!(decoded_enum
            .field_flags(Some("ResizeView"), "internal_cache")
            .is_skip());
        assert!(decoded_enum
            .field_flags(Some("ResizeView"), "label")
            .skip_if_none());
        assert!(decoded_enum
            .field_flags(Some("ResizeView"), "label")
            .is_default());

        // Malformed lines, conflicting flags (`sn`, `sd`, duplicate), and mixed struct/enum schemas are rejected.
        for bad in [
            "bogus\tline",
            "f\t\tx\t\tz",
            "f\t\tx\t\tsn",
            "f\t\tx\t\tsd",
            "f\t\tx\t\tss",
            "f\t\tx\t\tdd",
            "f\t\tx\t\tnn",
            "t\ta\nt\tb",
            "t\tkind\nf\t\tx\tX\t",
            "f\t\tx\tX\t\nt\tkind",
            "f\t\tx\tX\t\nv\tA\ta",
            "f\t\tx\tX\t\nf\tA\ty\tY\t",
            "f\tA\ty\tY\t\nf\t\tx\tX\t",
            "a\t\ton_click",
            "a\t\t\tnext",
            "a\t\ton_click\t",
            "a\t\ton_click\ta\t",
            "a\t\ton_click\ta\na\t\ton_click\tb",
            "a\tClick\ton_click\ta\na\tClick\ton_click\tb",
            "a\t\ton_click\ta\nt\tkind",
            "t\tkind\na\t\ton_click\ta",
            "f\t\tx\tX\t\na\tClick\ton_click\ta",
        ] {
            assert_eq!(
                parse_export_schema(bad),
                None,
                "invalid schema `{bad}` must be rejected"
            );
        }
    }

    #[test]
    fn round_trips_callback_arg_names_and_validates_default_param_names() {
        let struct_schema = ExportSchemaWire::for_struct_with_arg_names(
            None,
            vec![ExportFieldWire {
                rust_field: "on_change".to_owned(),
                js_name: Some("onChange".to_owned()),
                flags: ExportFieldFlags::NONE,
            }],
            vec![
                ExportFieldArgNamesWire {
                    rust_field: "on_change".to_owned(),
                    arg_names: vec!["nextCount".to_owned()],
                },
                ExportFieldArgNamesWire {
                    rust_field: "on_range".to_owned(),
                    arg_names: vec!["min".to_owned(), "max".to_owned()],
                },
            ],
        );
        let encoded = encode_export_schema(&struct_schema);
        let decoded = parse_export_schema(&encoded).expect("struct callback args parse");
        assert_eq!(decoded, struct_schema);
        assert_eq!(
            decoded.field_arg_names(None, "on_change"),
            Some(&["nextCount".to_owned()][..])
        );
        assert_eq!(
            decoded.field_arg_names(None, "on_range"),
            Some(&["min".to_owned(), "max".to_owned()][..])
        );
        assert_eq!(decoded.field_arg_names(None, "missing"), None);

        let enum_schema = ExportSchemaWire::for_enum_with_arg_names(
            None,
            Some("kind".to_owned()),
            Vec::new(),
            Vec::new(),
            vec![ExportVariantFieldArgNamesWire {
                variant: "Move".to_owned(),
                field: ExportFieldArgNamesWire {
                    rust_field: "handler".to_owned(),
                    arg_names: vec!["x".to_owned(), "y".to_owned()],
                },
            }],
        );
        let encoded_enum = encode_export_schema(&enum_schema);
        let decoded_enum = parse_export_schema(&encoded_enum).expect("enum callback args parse");
        assert_eq!(decoded_enum, enum_schema);
        assert_eq!(
            decoded_enum.field_arg_names(Some("Move"), "handler"),
            Some(&["x".to_owned(), "y".to_owned()][..])
        );
        assert_eq!(decoded_enum.field_arg_names(Some("Other"), "handler"), None);

        assert!(is_valid_js_param_ident("nextCount"));
        assert!(is_valid_js_param_ident("$val_0"));
        assert!(!is_valid_js_param_ident(""));
        assert!(!is_valid_js_param_ident("1abc"));
        assert!(!is_valid_js_param_ident("a-b"));
        assert!(!is_valid_js_param_ident("class"));
        assert!(!is_valid_js_param_ident("default"));
        assert!(!is_valid_js_param_ident("return"));
        assert!(!is_valid_js_param_ident("arguments"));
        assert!(!is_valid_js_param_ident("eval"));

        assert_eq!(default_callback_param_name_from_type_name("User"), "user");
        assert_eq!(
            default_callback_param_name_from_type_name("MouseEvent"),
            "mouseEvent"
        );
        assert_eq!(
            default_callback_param_name_from_type_name("ClickPayload"),
            "clickPayload"
        );
        assert_eq!(
            default_callback_param_name_from_type_name("HTMLElement"),
            "htmlElement"
        );
        assert_eq!(default_callback_param_name_from_type_name("Class"), "value");
        assert_eq!(
            default_callback_param_name_from_type_name("Default"),
            "value"
        );
        assert_eq!(default_callback_param_name_from_type_name("Type"), "value");
        assert_eq!(default_callback_param_name_from_type_name("Async"), "value");
        assert_eq!(
            default_callback_param_name_from_type_name("Arguments"),
            "value"
        );
        assert_eq!(default_callback_param_name_from_type_name("Eval"), "value");
        assert_eq!(
            default_callback_param_name_from_type_name("Undefined"),
            "value"
        );
        assert_eq!(default_callback_param_name_from_type_name("___"), "value");
    }
}
