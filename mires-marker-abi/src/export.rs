//! Shared `#[js_export]` and `#[js_opaque]` wire formats between proc macros, `rustc_codegen_mires`,
//! and `jsc-link`.

/// Default `link_section` emitted by `#[js_export]` to request automatic JS↔Rust boundary marshaling.
pub const EXPORT_MARSHAL_SECTION: &str = "rcgjs.export.v1";

/// Prefix for marshaled `#[js_export]` items that also declare an automatic code-split chunk.
pub const EXPORT_CHUNK_PREFIX: &str = "rcgjs.export.v1.chunk.";

/// Prefix for raw (`#[js_export(raw)]`) items that declare an automatic code-split chunk.
pub const RAW_CHUNK_PREFIX: &str = "rcgjs.chunk.v1.";

/// Internal `link_section` emitted for the return-marshaling helper of `#[js_export] async fn`.
pub const EXPORT_OUT_SECTION: &str = "rcgjs.export.out.v1";

/// Internal `link_section` emitted for compiler-driven `mires::marshal_to_js` (`Rust -> JsValue`)
/// helpers lowered directly through `MarshalPool`.
pub const EXPORT_TO_JS_SECTION: &str = "rcgjs.export.tojs.v1";

/// Internal `link_section` emitted for compiler-driven `mires::marshal_from_js` (`JsValue -> Rust`)
/// helpers lowered directly through `MarshalPool`.
pub const EXPORT_FROM_JS_SECTION: &str = "rcgjs.export.fromjs.v1";

/// Internal `link_section` emitted for `#[derive(ToJs)]` compiler-driven codec lowering
/// (`WireStyle::JsonCodec`).
pub const CODEC_TO_JS_SECTION: &str = "rcgjs.codec.tojs.v1";

/// Internal `link_section` emitted for `#[derive(FromJs)]` compiler-driven codec lowering
/// (`WireStyle::JsonCodec`).
pub const CODEC_FROM_JS_SECTION: &str = "rcgjs.codec.fromjs.v1";

/// Hidden associated constant name emitted by `#[js_opaque]` to convey a TypeScript type spelling
/// across crate boundaries to `backend/src/dts.rs`.
pub const OPAQUE_TS_CONST_NAME: &str = "__MIRES_TS_TYPE";

/// Hidden associated constant name emitted by `#[js_export(rename_all = "..")]` / field-level
/// `#[js_export(rename = "..")]` on structs and enums to convey JavaScript property names across
/// crate boundaries to `backend/src/{naming,value,const_raw,dts}.rs`.
pub const EXPORT_FIELDS_CONST_NAME: &str = "__MIRES_EXPORT_FIELDS";

/// Hidden associated constant name emitted by `#[js_export(tag = "..")]` on enums to convey a
/// custom JavaScript discriminant property name across crate boundaries to
/// `backend/src/{naming,dts,jir/classify}.rs` and `jsc-link` boundary marshaling.
pub const EXPORT_TAG_CONST_NAME: &str = "__MIRES_EXPORT_TAG";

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
/// (`#[js_export(default)] impl ClassName`) pass `encode_default_export(class_name)` into
/// [`encode_class_export`], producing `__mires_cls$<len>$__mires_default$<ClassName>$<op>`, which
/// [`parse_class_export`] round-trips unchanged via its length-prefixed `$` encoding.
pub const DEFAULT_EXPORT_PREFIX: &str = "__mires_default$";

/// ECMAScript strict-mode reserved words (sorted for binary search).
///
/// Shared across `js-extern-macro`, `js-macro`, and `rcgjs-object` so export validation,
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
    /// Plain static method (`__static$<method>`).
    StaticMethod(&'a str),
    /// Instance property getter (`__get$<prop>`).
    Getter(&'a str),
    /// Instance property setter (`__set$<prop>`).
    Setter(&'a str),
}

fn needs_method_escape(method: &str) -> bool {
    method == "__drop"
        || method == "new"
        || method.starts_with("__take$")
        || method.starts_with("__static_ctor$")
        || method.starts_with("__static$")
        || method.starts_with("__get$")
        || method.starts_with("__set$")
        || method.starts_with("__m$")
}

/// Encodes a `(class_name, op)` pair into a synthesized export symbol name.
///
/// Class names without `$` use the compact form `__mires_cls$<ClassName>$<op>`. Class names
/// containing `$` use a length prefix `__mires_cls$<len>$<ClassName>$<op>`: valid JavaScript
/// identifiers never begin with an ASCII digit, so [`parse_class_export`] unambiguously
/// distinguishes both forms while keeping all emitted characters valid JS identifier characters.
///
/// # Panics
///
/// Panics if `class_name` is empty or starts with an ASCII digit, or if an operation carries an
/// empty method name.
#[must_use]
pub fn encode_class_export(class_name: &str, op: ClassExportOp<'_>) -> String {
    assert!(
        !class_name.is_empty() && !class_name.as_bytes()[0].is_ascii_digit(),
        "invalid JS class name `{class_name}`"
    );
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
            assert!(!method.is_empty(), "invalid empty JS method name");
            if needs_method_escape(method) {
                out.push_str("__m$");
            }
            out.push_str(method);
        }
        ClassExportOp::ConsumingMethod(method) => {
            assert!(!method.is_empty(), "invalid empty JS method name");
            out.push_str("__take$");
            out.push_str(method);
        }
        ClassExportOp::StaticCtor(method) => {
            assert!(!method.is_empty(), "invalid empty JS method name");
            out.push_str("__static_ctor$");
            out.push_str(method);
        }
        ClassExportOp::StaticMethod(method) => {
            assert!(!method.is_empty(), "invalid empty JS method name");
            out.push_str("__static$");
            out.push_str(method);
        }
        ClassExportOp::Getter(prop) => {
            assert!(!prop.is_empty(), "invalid empty JS getter name");
            out.push_str("__get$");
            out.push_str(prop);
        }
        ClassExportOp::Setter(prop) => {
            assert!(!prop.is_empty(), "invalid empty JS setter name");
            out.push_str("__set$");
            out.push_str(prop);
        }
    }
    out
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
        if self == Self::CamelCase && clean.contains('_') {
            return snake_to_camel_preserving_edges(clean);
        }
        let words = split_ident_words(clean);
        if words.is_empty() {
            return clean.to_owned();
        }
        match self {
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

/// Encodes a JavaScript local identifier as a default-export wire symbol.
///
/// # Panics
///
/// Panics if `local_name` is empty.
#[must_use]
pub fn encode_default_export(local_name: &str) -> String {
    assert!(
        !local_name.is_empty(),
        "invalid empty JS default export name"
    );
    format!("{DEFAULT_EXPORT_PREFIX}{local_name}")
}

/// Parses a default-export wire symbol produced by [`encode_default_export`], returning the
/// underlying JavaScript local identifier.
#[must_use]
pub fn parse_default_export(name: &str) -> Option<&str> {
    name.strip_prefix(DEFAULT_EXPORT_PREFIX)
        .filter(|s| !s.is_empty())
}

/// Deployment role declared on an attribute-discovered chunk entry point.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub enum ChunkRole {
    #[default]
    Main,
    Island,
    Worker,
    Procedure,
}

impl ChunkRole {
    /// Canonical lowercase wire spelling matching `rcgjs_object::artifact::EntryRole`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Main => "main",
            Self::Island => "island",
            Self::Worker => "worker",
            Self::Procedure => "procedure",
        }
    }

    /// Parses a chunk role from its wire or attribute spelling.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "main" => Some(Self::Main),
            "island" => Some(Self::Island),
            "worker" => Some(Self::Worker),
            "procedure" => Some(Self::Procedure),
            _ => None,
        }
    }
}

/// Chunk metadata carried in a `#[js_export]` `link_section`.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ChunkSpec {
    pub name: String,
    pub role: ChunkRole,
}

/// Decoded meaning of a `#[js_export]` `link_section`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExportSection {
    /// Whether JS↔Rust boundary marshaling should wrap this export.
    pub marshal: bool,
    /// Optional attribute-declared code-split chunk entry.
    pub chunk: Option<ChunkSpec>,
}

/// Whether `name` is valid as both a chunk identifier and an emitted JS filename stem.
#[must_use]
pub fn is_valid_chunk_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '$'))
}

/// Encodes export marshaling and optional chunk metadata into a single `link_section` literal.
///
/// Returns `None` only when `marshal` is `false` and `chunk` is `None` (no `link_section` needed).
#[must_use]
pub fn encode_export_section(marshal: bool, chunk: Option<(&str, ChunkRole)>) -> Option<String> {
    match (marshal, chunk) {
        (true, None) => Some(EXPORT_MARSHAL_SECTION.to_owned()),
        (true, Some((name, role))) => {
            debug_assert!(is_valid_chunk_name(name), "invalid chunk name `{name}`");
            Some(format!("{EXPORT_CHUNK_PREFIX}{}.{name}", role.as_str()))
        }
        (false, Some((name, role))) => {
            debug_assert!(is_valid_chunk_name(name), "invalid chunk name `{name}`");
            Some(format!("{RAW_CHUNK_PREFIX}{}.{name}", role.as_str()))
        }
        (false, None) => None,
    }
}

/// Decodes a `#[js_export]` `link_section` emitted by [`encode_export_section`].
#[must_use]
pub fn parse_export_section(section: &str) -> Option<ExportSection> {
    if section == EXPORT_MARSHAL_SECTION {
        return Some(ExportSection {
            marshal: true,
            chunk: None,
        });
    }
    if let Some(rest) = section.strip_prefix(EXPORT_CHUNK_PREFIX) {
        let chunk = parse_role_and_name(rest)?;
        return Some(ExportSection {
            marshal: true,
            chunk: Some(chunk),
        });
    }
    if let Some(rest) = section.strip_prefix(RAW_CHUNK_PREFIX) {
        let chunk = parse_role_and_name(rest)?;
        return Some(ExportSection {
            marshal: false,
            chunk: Some(chunk),
        });
    }
    None
}

fn parse_role_and_name(rest: &str) -> Option<ChunkSpec> {
    let (role_raw, name) = rest.split_once('.')?;
    let role = ChunkRole::parse(role_raw)?;
    if !is_valid_chunk_name(name) {
        return None;
    }
    Some(ChunkSpec {
        name: name.to_owned(),
        role,
    })
}

fn is_valid_export_field_token(token: &str) -> bool {
    !token.is_empty() && !token.contains(['=', '\n', '\r'])
}

/// Fallibly encodes `(key, js_name)` field-rename pairs for [`EXPORT_FIELDS_CONST_NAME`].
///
/// Returns `None` if any key or `js_name` is empty or contains `'='`, `'\n'`, or `'\r'`, which
/// would corrupt the line-delimited `key=value` wire table.
#[must_use]
pub fn try_encode_export_fields(entries: &[(&str, &str)]) -> Option<String> {
    let mut out = String::new();
    for (idx, (key, js_name)) in entries.iter().enumerate() {
        if !is_valid_export_field_token(key) || !is_valid_export_field_token(js_name) {
            return None;
        }
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(key);
        out.push('=');
        out.push_str(js_name);
    }
    Some(out)
}

/// Encodes `(key, js_name)` field-rename pairs for [`EXPORT_FIELDS_CONST_NAME`].
///
/// Struct entries use `key = rust_field`; enum struct-variant entries use
/// `key = "{VariantName}.{rust_field}"`.
///
/// # Panics
///
/// Panics if any key or `js_name` is empty or contains `'='`, `'\n'`, or `'\r'`.
#[must_use]
pub fn encode_export_fields(entries: &[(&str, &str)]) -> String {
    try_encode_export_fields(entries).expect(
        "export field rename entries must be non-empty and must not contain '=', '\\n', or '\\r'",
    )
}

/// Looks up the JavaScript property name for `rust_field` inside an [`EXPORT_FIELDS_CONST_NAME`]
/// table encoded by [`encode_export_fields`].
///
/// Pass `variant = None` for structs and `variant = Some(variant_name)` for enum struct variants.
#[must_use]
pub fn lookup_export_field<'a>(
    encoded: &'a str,
    variant: Option<&str>,
    rust_field: &str,
) -> Option<&'a str> {
    for line in encoded.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.is_empty() || value.is_empty() || value.contains('=') {
            continue;
        }
        let matched = match variant {
            Some(v) => key
                .split_once('.')
                .is_some_and(|(lhs, rhs)| lhs == v && rhs == rust_field),
            None => key == rust_field,
        };
        if matched {
            return Some(value);
        }
    }
    None
}

/// Per-field behavioral flags carried in a unified export/codec schema (`#[js(skip)]`,
/// `#[js(default)]`, `#[js(skip_serializing_if_none)]`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ExportFieldFlags {
    /// `#[js(skip)]`: omit from JS output and construct via `Default::default()` on JS input.
    pub skip: bool,
    /// `#[js(default)]`: construct via `Default::default()` when absent/`undefined`/`null` on JS input.
    pub default: bool,
    /// `#[js(skip_serializing_if_none)]`: omit property on JS output when value is `Option::None`.
    pub skip_if_none: bool,
}

impl ExportFieldFlags {
    /// Whether no behavioral flags are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        !self.skip && !self.default && !self.skip_if_none
    }
}

/// One variant tag rename entry inside an [`ExportSchemaWire`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExportVariantWire {
    /// Rust variant identifier (with any leading `r#` stripped).
    pub rust_variant: String,
    /// JavaScript variant tag spelling.
    pub js_name: String,
}

/// One field override entry inside an [`ExportSchemaWire`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExportFieldWire {
    /// `None` for struct fields; `Some(rust_variant)` for enum variant fields.
    pub variant: Option<String>,
    /// Rust field identifier (with any leading `r#` stripped, or `"0"`, `"1"`, ... for tuple fields).
    pub rust_field: String,
    /// Explicit JavaScript property name override, if different from `rust_field`.
    pub js_name: Option<String>,
    /// Behavioral flags (`skip`, `default`, `skip_if_none`).
    pub flags: ExportFieldFlags,
}

/// Unified struct/enum JS marshaling schema carried across crate boundaries via
/// [`EXPORT_SCHEMA_CONST_NAME`], [`TO_JS_SCHEMA_CONST_NAME`], or [`FROM_JS_SCHEMA_CONST_NAME`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ExportSchemaWire {
    /// Optional custom enum discriminant property name (`#[js(tag = "..")]` / `#[js_export(tag = "..")]`).
    pub tag: Option<String>,
    /// Per-variant JavaScript tag name overrides.
    pub variants: Vec<ExportVariantWire>,
    /// Per-field JavaScript property renames and behavioral flags.
    pub fields: Vec<ExportFieldWire>,
}

impl ExportSchemaWire {
    /// Whether this schema has no tag, variant renames, or field overrides.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tag.is_none() && self.variants.is_empty() && self.fields.is_empty()
    }

    /// Looks up a JavaScript variant tag rename for `rust_variant`.
    #[must_use]
    pub fn variant_js_name(&self, rust_variant: &str) -> Option<&str> {
        self.variants
            .iter()
            .find(|v| v.rust_variant == rust_variant)
            .map(|v| v.js_name.as_str())
    }

    /// Looks up the field override entry for `(variant, rust_field)`.
    #[must_use]
    pub fn field(&self, variant: Option<&str>, rust_field: &str) -> Option<&ExportFieldWire> {
        self.fields
            .iter()
            .find(|f| f.variant.as_deref() == variant && f.rust_field == rust_field)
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
            .map_or(ExportFieldFlags::default(), |f| f.flags)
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

/// Encodes an [`ExportSchemaWire`] into a lossless, deterministic, line-oriented string constant.
#[must_use]
pub fn encode_export_schema(schema: &ExportSchemaWire) -> String {
    let mut out = String::new();
    let push_nl = |out: &mut String| {
        if !out.is_empty() {
            out.push('\n');
        }
    };
    if let Some(tag) = &schema.tag {
        push_nl(&mut out);
        out.push_str("t\t");
        escape_schema_token(tag, &mut out);
    }
    for v in &schema.variants {
        push_nl(&mut out);
        out.push_str("v\t");
        escape_schema_token(&v.rust_variant, &mut out);
        out.push('\t');
        escape_schema_token(&v.js_name, &mut out);
    }
    for f in &schema.fields {
        if f.js_name.is_none() && f.flags.is_empty() {
            continue;
        }
        push_nl(&mut out);
        out.push_str("f\t");
        if let Some(var) = &f.variant {
            escape_schema_token(var, &mut out);
        }
        out.push('\t');
        escape_schema_token(&f.rust_field, &mut out);
        out.push('\t');
        if let Some(js_name) = &f.js_name {
            escape_schema_token(js_name, &mut out);
        }
        out.push('\t');
        if f.flags.skip {
            out.push('s');
        }
        if f.flags.default {
            out.push('d');
        }
        if f.flags.skip_if_none {
            out.push('n');
        }
    }
    out
}

/// Parses an [`ExportSchemaWire`] encoded by [`encode_export_schema`].
#[must_use]
pub fn parse_export_schema(encoded: &str) -> Option<ExportSchemaWire> {
    let mut schema = ExportSchemaWire::default();
    if encoded.is_empty() {
        return Some(schema);
    }
    for line in encoded.split('\n') {
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        match parts.as_slice() {
            ["t", raw_tag] => {
                schema.tag = Some(unescape_schema_token(raw_tag)?);
            }
            ["v", raw_rust, raw_js] => {
                schema.variants.push(ExportVariantWire {
                    rust_variant: unescape_schema_token(raw_rust)?,
                    js_name: unescape_schema_token(raw_js)?,
                });
            }
            ["f", raw_var, raw_field, raw_js, raw_flags] => {
                let variant = if raw_var.is_empty() {
                    None
                } else {
                    Some(unescape_schema_token(raw_var)?)
                };
                let rust_field = unescape_schema_token(raw_field)?;
                let js_name = if raw_js.is_empty() {
                    None
                } else {
                    Some(unescape_schema_token(raw_js)?)
                };
                let mut flags = ExportFieldFlags::default();
                for ch in raw_flags.chars() {
                    match ch {
                        's' => flags.skip = true,
                        'd' => flags.default = true,
                        'n' => flags.skip_if_none = true,
                        _ => return None,
                    }
                }
                schema.fields.push(ExportFieldWire {
                    variant,
                    rust_field,
                    js_name,
                    flags,
                });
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
    fn round_trips_export_fields_for_structs_and_enums() {
        let struct_enc =
            encode_export_fields(&[("initial_count", "initialCount"), ("on_click", "onClick")]);
        assert_eq!(
            lookup_export_field(&struct_enc, None, "initial_count"),
            Some("initialCount")
        );
        assert_eq!(
            lookup_export_field(&struct_enc, None, "on_click"),
            Some("onClick")
        );
        assert_eq!(lookup_export_field(&struct_enc, None, "missing"), None);
        assert_eq!(
            lookup_export_field(&struct_enc, Some("Variant"), "initial_count"),
            None
        );

        let enum_enc = encode_export_fields(&[
            ("Click.client_x", "clientX"),
            ("Click.client_y", "clientY"),
            ("Input.new_value", "value"),
        ]);
        assert_eq!(
            lookup_export_field(&enum_enc, Some("Click"), "client_x"),
            Some("clientX")
        );
        assert_eq!(
            lookup_export_field(&enum_enc, Some("Input"), "new_value"),
            Some("value")
        );
        assert_eq!(
            lookup_export_field(&enum_enc, Some("Click"), "new_value"),
            None
        );
        assert_eq!(lookup_export_field(&enum_enc, None, "client_x"), None);
    }

    #[test]
    fn round_trips_all_export_section_shapes() {
        assert_eq!(encode_export_section(false, None), None);
        assert_eq!(
            encode_export_section(true, None).as_deref(),
            Some(EXPORT_MARSHAL_SECTION)
        );
        assert_eq!(
            parse_export_section(EXPORT_MARSHAL_SECTION),
            Some(ExportSection {
                marshal: true,
                chunk: None,
            })
        );

        for role in [
            ChunkRole::Main,
            ChunkRole::Island,
            ChunkRole::Worker,
            ChunkRole::Procedure,
        ] {
            for marshal in [true, false] {
                let encoded = encode_export_section(marshal, Some(("counter-1", role)))
                    .expect("chunked export encodes");
                assert_eq!(
                    parse_export_section(&encoded),
                    Some(ExportSection {
                        marshal,
                        chunk: Some(ChunkSpec {
                            name: "counter-1".to_owned(),
                            role,
                        }),
                    })
                );
            }
        }
    }

    #[test]
    fn rejects_malformed_chunk_sections_and_names() {
        assert!(!is_valid_chunk_name(""));
        assert!(!is_valid_chunk_name("a/b"));
        assert!(!is_valid_chunk_name("a:b"));
        assert!(!is_valid_chunk_name("a.b"));
        assert!(!is_valid_chunk_name("a b"));
        assert!(is_valid_chunk_name("counter_1-a$b"));

        assert_eq!(
            parse_export_section("rcgjs.export.v1.chunk.bogus.foo"),
            None
        );
        assert_eq!(parse_export_section("rcgjs.export.v1.chunk.island."), None);
        assert_eq!(
            parse_export_section("rcgjs.export.v1.chunk.island.a.b"),
            None
        );
        assert_eq!(parse_export_section("rcgjs.chunk.v1.shared.foo"), None);
        assert_eq!(parse_export_section("rcgjs.export.out.v1"), None);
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
                let encoded = encode_class_export(class_name, op);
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
        // Length-prefixed form works even for class names without `$`.
        assert_eq!(
            parse_class_export("__mires_cls$7$Counter$new"),
            Some(("Counter", ClassExportOp::Ctor))
        );
        // Dollar class names encode with length prefix and parse cleanly.
        assert_eq!(
            encode_class_export("Foo$Bar", ClassExportOp::ConsumingMethod("$take")),
            "__mires_cls$7$Foo$Bar$__take$$take"
        );
        assert_eq!(
            encode_class_export("$Widget", ClassExportOp::Method("$get")),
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
    fn rejects_malformed_export_field_entries() {
        assert_eq!(try_encode_export_fields(&[("", "a")]), None);
        assert_eq!(try_encode_export_fields(&[("a", "")]), None);
        assert_eq!(try_encode_export_fields(&[("a=b", "c")]), None);
        assert_eq!(try_encode_export_fields(&[("a", "b=c")]), None);
        assert_eq!(try_encode_export_fields(&[("a\nb", "c")]), None);
        assert_eq!(try_encode_export_fields(&[("a", "b\nc")]), None);
        assert_eq!(try_encode_export_fields(&[("a\rb", "c")]), None);
        assert_eq!(try_encode_export_fields(&[("a", "b\rc")]), None);

        // Decoder also ignores malformed lines containing extra `=` or empty keys.
        let corrupted = "=emptyKey\nbad=a=b\ngood_field=goodField\n";
        assert_eq!(lookup_export_field(corrupted, None, "bad"), None);
        assert_eq!(
            lookup_export_field(corrupted, None, "good_field"),
            Some("goodField")
        );
    }

    #[test]
    #[should_panic(expected = "export field rename entries")]
    fn encode_export_fields_panics_on_delimiter_injection() {
        let _ = encode_export_fields(&[("foo", "bar\nbaz=qux")]);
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
            let encoded = encode_default_export(local_name);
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
            let wire_class = encode_default_export(class_name);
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
                let encoded = encode_class_export(&wire_class, op);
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
                let encoded = encode_class_export(class_name, op);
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
    fn round_trips_unified_export_schema_including_escaped_keys_and_flags() {
        let empty = ExportSchemaWire::default();
        assert_eq!(encode_export_schema(&empty), "");
        assert_eq!(parse_export_schema(""), Some(empty));

        let schema = ExportSchemaWire {
            tag: Some("event-type".to_owned()),
            variants: vec![
                ExportVariantWire {
                    rust_variant: "ResizeView".to_owned(),
                    js_name: "resize-view".to_owned(),
                },
                ExportVariantWire {
                    rust_variant: "Ping".to_owned(),
                    js_name: "ping%pong\t1\n2".to_owned(),
                },
            ],
            fields: vec![
                ExportFieldWire {
                    variant: None,
                    rust_field: "user_name".to_owned(),
                    js_name: Some("userName".to_owned()),
                    flags: ExportFieldFlags {
                        skip: false,
                        default: true,
                        skip_if_none: false,
                    },
                },
                ExportFieldWire {
                    variant: Some("ResizeView".to_owned()),
                    rust_field: "internal_cache".to_owned(),
                    js_name: None,
                    flags: ExportFieldFlags {
                        skip: true,
                        default: false,
                        skip_if_none: false,
                    },
                },
                ExportFieldWire {
                    variant: Some("ResizeView".to_owned()),
                    rust_field: "label".to_owned(),
                    js_name: Some("view-label=1".to_owned()),
                    flags: ExportFieldFlags {
                        skip: false,
                        default: true,
                        skip_if_none: true,
                    },
                },
            ],
        };
        let encoded = encode_export_schema(&schema);
        let decoded = parse_export_schema(&encoded).expect("schema round-trips");
        assert_eq!(decoded, schema);
        assert_eq!(decoded.variant_js_name("ResizeView"), Some("resize-view"));
        assert_eq!(decoded.field_js_name(None, "user_name"), Some("userName"));
        assert!(
            decoded
                .field_flags(Some("ResizeView"), "internal_cache")
                .skip
        );
        assert!(
            decoded
                .field_flags(Some("ResizeView"), "label")
                .skip_if_none
        );
        assert!(decoded.field_flags(Some("ResizeView"), "label").default);
        assert_eq!(parse_export_schema("bogus\tline"), None);
        assert_eq!(parse_export_schema("f\t\tx\t\tz"), None);
    }
}
