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

/// Hidden associated constant name emitted by `#[js_opaque]` to convey a TypeScript type spelling
/// across crate boundaries to `backend/src/dts.rs`.
pub const OPAQUE_TS_CONST_NAME: &str = "__MIRES_TS_TYPE";

/// Hidden associated constant name emitted by `#[js_export(rename_all = "..")]` / field-level
/// `#[js_export(rename = "..")]` on structs and enums to convey JavaScript property names across
/// crate boundaries to `backend/src/{naming,value,const_raw,dts}.rs`.
pub const EXPORT_FIELDS_CONST_NAME: &str = "__MIRES_EXPORT_FIELDS";

/// Prefix on exported symbol names synthesized by `#[js_export] impl ClassName`.
pub const CLASS_EXPORT_PREFIX: &str = "__mires_cls$";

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
}

fn needs_method_escape(method: &str) -> bool {
    method == "__drop"
        || method == "new"
        || method.starts_with("__take$")
        || method.starts_with("__static_ctor$")
        || method.starts_with("__static$")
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
}
