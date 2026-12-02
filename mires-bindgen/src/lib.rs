//! Pure-Rust TypeScript `.d.ts` to `mires` `js_bindings!` / `#[js_interface]` generator.
//!
//! Zero external runtime dependencies, `#![forbid(unsafe_code)]`, producing idiomatic
//! type-attached `js_bindings!` and zero-allocation `#[js_interface]` Rust bindings.

#![forbid(unsafe_code)]

mod ast;
mod emit;
mod lexer;
mod parser;

use std::fmt;
use std::path::{Component, Path, PathBuf};

use crate::lexer::LexError;
use crate::parser::ParseError;

/// Configuration for `.d.ts` binding generation.
#[derive(Clone, Debug, Default)]
pub struct BindgenOptions {
    /// ES module specifier (e.g. `"chart.js"`). `None` emits global bindings (browser/host globals).
    pub module: Option<String>,
    /// Optional allowlist of exported item names; transitively keeps referenced interfaces/classes/types.
    pub include: Vec<String>,
    /// Map standard DOM/Web types (`HTMLElement`, `Document`, `Window`, `MouseEvent`, `Response`, ...)
    /// to `mires_web::*` instead of `JsValue` / opaque stubs.
    pub use_mires_web: bool,
    /// Emit top-level `//!` banner, `#![allow(...)]`, and `use mires::prelude::*;` header.
    pub emit_header: bool,
    /// Optional source file label for generated doc banner comments.
    pub source_name: Option<String>,
}

/// Generated Rust source, non-fatal warnings, and item counts.
#[derive(Clone, Debug)]
pub struct BindgenOutput {
    pub code: String,
    pub warnings: Vec<String>,
    pub stats: BindgenStats,
}

/// Summary counts of emitted TypeScript declarations.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BindgenStats {
    pub functions: usize,
    pub constants: usize,
    pub classes: usize,
    pub interfaces: usize,
    pub type_aliases: usize,
    pub enums: usize,
}

/// Error returned when reading, lexing, or parsing a `.d.ts` file fails.
#[derive(Debug)]
pub enum BindgenError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Lex {
        message: String,
        line: usize,
        column: usize,
    },
    Parse {
        message: String,
        line: usize,
        column: usize,
    },
}

impl fmt::Display for BindgenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(f, "failed to read `{}`: {source}", path.display())
            }
            Self::Lex {
                message,
                line,
                column,
            } => write!(f, "lex error at {line}:{column}: {message}"),
            Self::Parse {
                message,
                line,
                column,
            } => write!(f, "parse error at {line}:{column}: {message}"),
        }
    }
}

impl std::error::Error for BindgenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Lex { .. } | Self::Parse { .. } => None,
        }
    }
}

impl From<LexError> for BindgenError {
    fn from(err: LexError) -> Self {
        Self::Lex {
            message: err.message,
            line: err.span.line,
            column: err.span.column,
        }
    }
}

impl From<ParseError> for BindgenError {
    fn from(err: ParseError) -> Self {
        Self::Parse {
            message: err.message,
            line: err.span.line,
            column: err.span.column,
        }
    }
}

/// Generates `mires` Rust bindings from a TypeScript `.d.ts` source string.
pub fn generate_from_dts(
    dts_source: &str,
    options: &BindgenOptions,
) -> Result<BindgenOutput, BindgenError> {
    let tokens = lexer::lex(dts_source)?;
    let parsed = parser::parse(tokens)?;
    Ok(emit::emit_file(&parsed, options))
}

/// Reads a `.d.ts` file from disk and generates `mires` Rust bindings.
pub fn generate_from_file(
    path: &Path,
    options: &BindgenOptions,
) -> Result<BindgenOutput, BindgenError> {
    let source = std::fs::read_to_string(path).map_err(|source| BindgenError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if options.source_name.is_some() {
        generate_from_dts(&source, options)
    } else {
        let mut with_source = options.clone();
        with_source.source_name = Some(path.display().to_string());
        generate_from_dts(&source, &with_source)
    }
}

/// Infers an ES module specifier from a `.d.ts` file path.
///
/// Resolution order:
/// 1. Innermost `node_modules/@scope/pkg/...` → `"@scope/pkg"` (translating DefinitelyTyped
///    `@types/<pkg>` → `"<pkg>"` and `@types/<scope>__<pkg>` → `"@<scope>/<pkg>"`)
/// 2. Innermost `node_modules/pkg/...` → `"pkg"`
/// 3. Nearest ancestor `package.json` top-level `"name": "..."` parsed purely in Rust without serde.
#[must_use]
pub fn infer_module_specifier(dts_path: &Path) -> Option<String> {
    if let Some(from_nm) = infer_from_node_modules(dts_path) {
        return Some(from_nm);
    }

    let start_dir = if dts_path.is_dir() {
        dts_path
    } else {
        dts_path.parent()?
    };
    for ancestor in start_dir.ancestors() {
        let pkg_json = ancestor.join("package.json");
        if let Ok(contents) = std::fs::read_to_string(&pkg_json) {
            if let Some(name) = extract_top_level_json_string(&contents, "name") {
                return Some(normalize_types_package_name(&name));
            }
        }
    }
    None
}

fn infer_from_node_modules(dts_path: &Path) -> Option<String> {
    let parts: Vec<String> = dts_path
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => s.to_str().map(str::to_owned),
            _ => None,
        })
        .collect();

    let nm_pos = parts.iter().rposition(|seg| seg == "node_modules")?;
    let after = parts.get(nm_pos + 1..)?;
    let first = after.first()?;
    if first.starts_with('.') {
        return None;
    }

    if first.starts_with('@') {
        let second = after.get(1)?;
        if first == "@types" {
            return Some(translate_definitely_typed(second));
        }
        return Some(format!("{first}/{second}"));
    }

    // Require at least one segment after `pkg` (e.g. `node_modules/pkg/index.d.ts`) or a non-.d.ts
    // directory component so `node_modules/foo.d.ts` isn't mistaken for package `foo.d.ts`.
    if after.len() >= 2 || !first.ends_with(".d.ts") {
        Some(first.clone())
    } else {
        None
    }
}

fn normalize_types_package_name(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("@types/") {
        translate_definitely_typed(rest)
    } else {
        name.to_owned()
    }
}

fn translate_definitely_typed(dt_pkg: &str) -> String {
    if let Some((scope, pkg)) = dt_pkg.split_once("__") {
        if !scope.is_empty() && !pkg.is_empty() {
            return format!("@{scope}/{pkg}");
        }
    }
    dt_pkg.to_owned()
}

/// Pure-Rust minimal JSON top-level string-field extractor (no `serde` dependency).
///
/// Tracks `{`/`}` and `[`/`]` nesting depth so nested objects like `"author": { "name": "..." }`
/// are ignored and only top-level `"<target_key>": "<value>"` matches.
fn extract_top_level_json_string(json: &str, target_key: &str) -> Option<String> {
    let bytes = json.as_bytes();
    let mut pos = skip_json_ws(bytes, 0);
    if bytes.get(pos) != Some(&b'{') {
        return None;
    }
    pos += 1;

    loop {
        pos = skip_json_ws(bytes, pos);
        match bytes.get(pos) {
            Some(&b'}') | None => return None,
            Some(&b',') => {
                pos += 1;
                continue;
            }
            Some(&b'"') => {}
            _ => return None,
        }

        let (key, next_pos) = parse_json_string(json, pos)?;
        pos = skip_json_ws(bytes, next_pos);
        if bytes.get(pos) != Some(&b':') {
            return None;
        }
        pos = skip_json_ws(bytes, pos + 1);

        if key == target_key && bytes.get(pos) == Some(&b'"') {
            let (val, _) = parse_json_string(json, pos)?;
            if !val.trim().is_empty() {
                return Some(val);
            }
            return None;
        }
        pos = skip_json_value(json, pos)?;
    }
}

fn skip_json_ws(bytes: &[u8], mut pos: usize) -> usize {
    while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t' | b'\r' | b'\n') {
        pos += 1;
    }
    pos
}

fn parse_json_string(src: &str, start: usize) -> Option<(String, usize)> {
    let bytes = src.as_bytes();
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let mut pos = start + 1;
    let mut out = String::new();
    while pos < bytes.len() {
        let ch = src[pos..].chars().next()?;
        pos += ch.len_utf8();
        match ch {
            '"' => return Some((out, pos)),
            '\\' => {
                let esc = src[pos..].chars().next()?;
                pos += esc.len_utf8();
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let hex = src.get(pos..pos + 4)?;
                        pos += 4;
                        if let Ok(code) = u32::from_str_radix(hex, 16) {
                            if let Some(decoded) = char::from_u32(code) {
                                out.push(decoded);
                            }
                        }
                    }
                    other => out.push(other),
                }
            }
            other => out.push(other),
        }
    }
    None
}

fn skip_json_value(src: &str, start: usize) -> Option<usize> {
    let bytes = src.as_bytes();
    let mut pos = skip_json_ws(bytes, start);
    match *bytes.get(pos)? {
        b'"' => parse_json_string(src, pos).map(|(_, next)| next),
        b'{' | b'[' => {
            let mut depth = 0usize;
            while pos < bytes.len() {
                match bytes[pos] {
                    b'"' => {
                        let (_, next) = parse_json_string(src, pos)?;
                        pos = next;
                        continue;
                    }
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth = depth.saturating_sub(1);
                        pos += 1;
                        if depth == 0 {
                            return Some(pos);
                        }
                        continue;
                    }
                    _ => {}
                }
                pos += 1;
            }
            None
        }
        _ => {
            while pos < bytes.len()
                && !matches!(
                    bytes[pos],
                    b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n'
                )
            {
                pos += 1;
            }
            Some(pos)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parses the full generated Rust file with `syn::parse_file` AND recursively parses the
    /// contents of every `js_bindings! { ... }` block using the exact `js_bindings!` grammar so
    /// tests guarantee 100% valid Rust and macro syntax.
    fn assert_valid_generated_rust(code: &str) {
        let file = syn::parse_file(code).unwrap_or_else(|err| {
            panic!("generated Rust failed `syn::parse_file`: {err}\n\n{code}")
        });
        validate_items(&file.items, code);
    }

    fn validate_items(items: &[syn::Item], full_code: &str) {
        for item in items {
            match item {
                syn::Item::Macro(item_macro) if item_macro.mac.path.is_ident("js_bindings") => {
                    syn::parse2::<BindingsSyntaxCheck>(item_macro.mac.tokens.clone())
                        .unwrap_or_else(|err| {
                            panic!("invalid `js_bindings!` inner syntax: {err}\n\n{full_code}")
                        });
                }
                syn::Item::Mod(item_mod) => {
                    if let Some((_, inner)) = &item_mod.content {
                        validate_items(inner, full_code);
                    }
                }
                syn::Item::Struct(item_struct) => {
                    let has_js_iface = item_struct
                        .attrs
                        .iter()
                        .any(|a| a.path().is_ident("js_interface"));
                    if has_js_iface {
                        assert!(
                            matches!(item_struct.fields, syn::Fields::Named(_)),
                            "#[js_interface] struct `{}` must have named fields\n\n{full_code}",
                            item_struct.ident
                        );
                    }
                }
                _ => {}
            }
        }
    }

    /// Minimal `syn::parse::Parse` mirror of `js-extern-macro`'s `js_bindings!` block grammar.
    struct BindingsSyntaxCheck;

    impl syn::parse::Parse for BindingsSyntaxCheck {
        fn parse(input: syn::parse::ParseStream<'_>) -> syn::Result<Self> {
            while (input.peek(syn::Ident) || input.peek(syn::Token![crate]))
                && input.peek2(syn::Token![=])
            {
                if input.peek(syn::Token![crate]) {
                    let _ = input.parse::<syn::Token![crate]>()?;
                    let _ = input.parse::<syn::Token![=]>()?;
                    let _ = input.parse::<syn::Path>()?;
                    let _ = input.parse::<syn::Token![;]>()?;
                } else {
                    let key: syn::Ident = input.parse()?;
                    if key != "module" {
                        return Err(syn::Error::new(key.span(), "expected `module = \"..\";`"));
                    }
                    let _ = input.parse::<syn::Token![=]>()?;
                    let _ = input.parse::<syn::LitStr>()?;
                    let _ = input.parse::<syn::Token![;]>()?;
                }
            }

            while !input.is_empty() {
                let _attrs = input.call(syn::Attribute::parse_outer)?;
                if input.peek(syn::Token![impl]) {
                    let _ = input.parse::<syn::Token![impl]>()?;
                    let mut generics: syn::Generics = input.parse()?;
                    let _self_ty: syn::Type = input.parse()?;
                    generics.where_clause = input.parse()?;
                    let content;
                    syn::braced!(content in input);
                    while !content.is_empty() {
                        let _mattrs = content.call(syn::Attribute::parse_outer)?;
                        let _mvis: syn::Visibility = content.parse()?;
                        let _msig: syn::Signature = content.parse()?;
                        let _ = content.parse::<syn::Token![;]>()?;
                    }
                    continue;
                }
                let _vis: syn::Visibility = input.parse()?;
                if input.peek(syn::Token![type]) {
                    let _ = input.parse::<syn::Token![type]>()?;
                    let _ident: syn::Ident = input.parse()?;
                    let mut generics: syn::Generics = input.parse()?;
                    generics.where_clause = input.parse()?;
                    let _ = input.parse::<syn::Token![;]>()?;
                } else {
                    let _sig: syn::Signature = input.parse()?;
                    let _ = input.parse::<syn::Token![;]>()?;
                }
            }
            Ok(Self)
        }
    }

    #[test]
    fn chart_js_style_classes_generics_extends_and_interfaces() {
        let dts = r#"
            /** Library version string. */
            export const VERSION: string;

            /** Registers built-in chart controllers and plugins. */
            export function registerAll(items: unknown): void;

            export type ChartType = "bar" | "line" | "doughnut";

            export interface BaseConfig {
                readonly id: string;
                responsive?: boolean;
            }

            /** Chart configuration object. */
            export interface ChartConfig extends BaseConfig {
                type: ChartType;
                maintainAspectRatio?: boolean;
                "data-theme"?: string;
                onResize?(width: number, height: number): void;
            }

            export class BaseWidget {
                destroy(): void;
            }

            /** Primary Chart.js widget handle. */
            export class Chart<TType = string, TData = number[]> extends BaseWidget {
                private _internalState: unknown;
                protected _ctx: unknown;
                #secret: number;

                constructor(canvas: HTMLCanvasElement, config: ChartConfig);

                /** Unique chart ID. */
                readonly id: string;

                get isActive(): boolean;
                set isActive(value: boolean);

                update(mode?: string): void;
                getElement(id: string): unknown | null;
                pushItems(...items: TData[]): void;

                static getChart(id: string): Chart<TType, TData> | null;
                static readonly defaults: Record<string, unknown>;

                [key: string]: unknown;
            }
        "#;

        let out = generate_from_dts(
            dts,
            &BindgenOptions {
                module: Some("chart.js".to_owned()),
                include: Vec::new(),
                use_mires_web: true,
                emit_header: true,
                source_name: Some("chart.js/dist/types/index.d.ts".to_owned()),
            },
        )
        .expect("chart.js bindgen succeeds");

        assert_valid_generated_rust(&out.code);
        assert!(out.code.contains("use mires::prelude::*;"), "{}", out.code);
        assert!(out.code.contains(r#"module = "chart.js";"#), "{}", out.code);
        assert!(
            out.code.contains(r#"#[js(get = "VERSION")]"#)
                && out.code.contains("pub fn version() -> JsString;"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains(r#"#[js(call = "registerAll")]"#)
                && out.code.contains("pub fn register_all(items: JsValue);"),
            "{}",
            out.code
        );
        assert!(
            out.code
                .contains(r#"#[js_interface(rename_all = "camelCase", extends = BaseConfig)]"#),
            "{}",
            out.code
        );
        assert!(out.code.contains("pub r#type: ChartType,"), "{}", out.code);
        assert!(
            out.code
                .contains(r#"#[js(rename = "data-theme", mutable)]"#)
                && out.code.contains("pub data_theme: Option<JsString>,"),
            "{}",
            out.code
        );
        assert!(
            out.code
                .contains("pub on_resize: Option<JsFn<(f64, f64), ()>>,"),
            "{}",
            out.code
        );
        assert!(
            out.code
                .contains("#[js(extends = BaseWidget)]\n    pub type Chart<TType, TData>;"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains(
                "pub fn new(canvas: mires_web::HtmlCanvasElement, config: ChartConfig) -> Self;"
            ),
            "{}",
            out.code
        );
        assert!(
            out.code
                .contains("#[js(getter)]\n        pub fn id(&self) -> JsString;"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains(r#"#[js(getter = "isActive")]"#)
                && out.code.contains("pub fn is_active(&self) -> bool;"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains(r#"#[js(setter = "isActive")]"#)
                && out
                    .code
                    .contains("pub fn set_is_active(&self, value: bool);"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains(r#"#[js(method = "update")]"#)
                && out
                    .code
                    .contains("pub fn update(&self, mode: Option<&str>);"),
            "{}",
            out.code
        );
        assert!(
            out.code
                .contains(r#"#[js(nullable, method = "getElement")]"#)
                && out
                    .code
                    .contains("pub fn get_element(&self, id: &str) -> Option<JsValue>;"),
            "{}",
            out.code
        );
        assert!(
            out.code
                .contains(r#"#[js(variadic, method = "pushItems")]"#)
                && out
                    .code
                    .contains("pub fn push_items(&self, items: &[TData]);"),
            "{}",
            out.code
        );
        assert!(
            out.code
                .contains(r#"#[js(nullable, static_method = "getChart")]"#)
                && out
                    .code
                    .contains("pub fn get_chart(id: &str) -> Option<Chart<TType, TData>>;"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains("#[js(index)]") && out.code.contains("#[js(index_set)]"),
            "{}",
            out.code
        );
        // Private / protected / ES #private fields must be skipped cleanly.
        assert!(!out.code.contains("internal_state"), "{}", out.code);
        assert!(!out.code.contains("_ctx"), "{}", out.code);
        assert!(!out.code.contains("secret"), "{}", out.code);
        // JSDoc preserved.
        assert!(
            out.code.contains("/// Primary Chart.js widget handle."),
            "{}",
            out.code
        );
        assert_eq!(
            out.stats,
            BindgenStats {
                functions: 1,
                constants: 1,
                classes: 2,
                interfaces: 2,
                type_aliases: 1,
                enums: 0,
            }
        );
    }

    #[test]
    fn marked_style_overloads_nullable_variadic_promises_and_bytes() {
        let dts = r#"
            export interface BaseToken {
                raw: string;
            }

            export type HeadingToken = BaseToken & {
                depth: number;
                text: string;
            };

            export interface MarkedOptions {
                async?: boolean;
                gfm?: boolean;
                breaks?: boolean;
                headers?: Record<string, string>;
                tags?: ReadonlyArray<string>;
            }

            export interface Renderer {
                heading(text: string, level: number): string;
                paragraph(text: string): string;
            }

            export function parse(src: string): string;
            export function parse(src: string, options: MarkedOptions): Promise<string>;
            export function parse(src: string, options: MarkedOptions | null, raw: Uint8Array): string | null;
            export function flush(): Promise<void>;
            export function use(...extensions: MarkedOptions[]): void;
        "#;

        let out = generate_from_dts(
            dts,
            &BindgenOptions {
                module: Some("marked".to_owned()),
                emit_header: true,
                ..BindgenOptions::default()
            },
        )
        .expect("marked bindgen succeeds");

        assert_valid_generated_rust(&out.code);
        // `Uint8Array` should trigger `use mires::JsUint8Array;` in the header!
        assert!(
            out.code.contains("use mires::JsUint8Array;"),
            "{}",
            out.code
        );
        assert!(
            out.code
                .contains("#[js_interface(extends = BaseToken)]\npub struct HeadingToken"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains("pub tags: Option<JsArray<JsString>>,"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains("pub headers: Option<JsObject>,"),
            "{}",
            out.code
        );
        // Overloads deduplicated cleanly while preserving JS target `"parse"`.
        assert!(
            out.code.contains("pub fn parse(src: &str) -> JsString;"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains(
                "pub fn parse_2(src: &str, options: MarkedOptions) -> TypedPromise<JsString>;"
            ),
            "{}",
            out.code
        );
        assert!(
            out.code.contains(r#"#[js(nullable, call = "parse")]"#)
                && out.code.contains(
                    "pub fn parse_3(src: &str, options: Option<MarkedOptions>, raw: JsUint8Array) -> Option<JsString>;"
                ),
            "{}",
            out.code
        );
        assert!(
            out.code.contains("pub fn flush() -> Promise;"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains(r#"#[js(variadic, call = "use")]"#)
                && out
                    .code
                    .contains("pub fn r#use(extensions: &[MarkedOptions]);"),
            "{}",
            out.code
        );
        // Required interface methods emit attached `impl Renderer` inside `js_bindings!`.
        assert!(
            out.code.contains("impl Renderer")
                && out
                    .code
                    .contains("pub fn heading(&self, text: &str, level: f64) -> JsString;"),
            "{}",
            out.code
        );
    }

    #[test]
    fn solid_js_style_generics_callbacks_and_method_generic_shadowing() {
        let dts = r#"
            export function createSignal<T>(value: T): [get: () => T, set: (v: T) => void];
            export function createEffect(fn: () => void): void;
            export function createMemo<T>(fn: (prev: T) => T, initial: T): () => T;
            export function batch<T>(fn: (a: string, b: number, c: boolean, d: bigint) => T): T;
            export function manyArgs(cb: (a: number, b: number, c: number, d: number, e: number) => void): void;
            export function onClick(this: HTMLElement, ev: MouseEvent): void;

            export class SignalBox<T> {
                map<T>(transform: (value: T) => T): SignalBox<T>;
            }
        "#;

        let out = generate_from_dts(
            dts,
            &BindgenOptions {
                module: Some("solid-js".to_owned()),
                use_mires_web: true,
                ..BindgenOptions::default()
            },
        )
        .expect("solid-js bindgen succeeds");

        assert_valid_generated_rust(&out.code);
        assert!(
            out.code
                .contains("pub fn create_effect(r#fn: JsFn<(), ()>);"),
            "{}",
            out.code
        );
        assert!(
            out.code
                .contains("pub fn create_memo<T>(r#fn: JsFn<(T,), T>, initial: T) -> JsFn<(), T>;"),
            "{}",
            out.code
        );
        assert!(
            out.code
                .contains("pub fn batch<T>(r#fn: JsFn<(JsString, f64, bool, i64), T>) -> T;"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains("pub fn many_args(cb: JsValue);"),
            "{}",
            out.code
        );
        assert!(
            out.warnings.iter().any(|w| w.contains("arity 0..=4")),
            "expected warning for 5-arg callback: {:?}",
            out.warnings
        );
        // Fake `this: HTMLElement` parameter stripped cleanly.
        assert!(
            out.code
                .contains("pub fn on_click(ev: mires_web::MouseEvent);"),
            "{}",
            out.code
        );
        // Method shadowing class generic `T` renamed to `T2` so `js_bindings!` stays valid.
        assert!(
            out.code
                .contains("pub fn map<T2>(&self, transform: JsFn<(T2,), T2>) -> SignalBox<T2>;"),
            "{}",
            out.code
        );
    }

    #[test]
    fn global_bindings_emit_global_flag_on_free_getters_and_setters() {
        let dts = r#"
            declare const APP_VERSION: string;
            declare let debugMode: boolean;
            declare function fetchJson(url: string): Promise<Record<string, unknown>>;
            declare class HostURL {
                constructor(input: string);
                readonly href: string;
                static canParse(input: string): boolean;
            }
        "#;

        let out = generate_from_dts(
            dts,
            &BindgenOptions {
                module: None,
                emit_header: true,
                ..BindgenOptions::default()
            },
        )
        .expect("global bindgen succeeds");

        assert_valid_generated_rust(&out.code);
        assert!(!out.code.contains("module = "), "{}", out.code);
        assert!(
            out.code.contains(r#"#[js(global, get = "APP_VERSION")]"#),
            "{}",
            out.code
        );
        assert!(
            out.code.contains(r#"#[js(global, get = "debugMode")]"#)
                && out.code.contains(r#"#[js(global, set = "debugMode")]"#),
            "{}",
            out.code
        );
        assert!(
            out.code.contains(r#"#[js(call = "fetchJson")]"#),
            "{}",
            out.code
        );
    }

    #[test]
    fn declare_module_inheritance_and_namespaces() {
        let dts = r#"
            declare module "acme-charts" {
                export namespace Palette {
                    export interface ColorSet {
                        primaryColor: string;
                        accentColor?: string;
                    }
                    export function defaultColors(): ColorSet;
                    export class Builder {
                        constructor();
                        build(): ColorSet;
                    }
                }

                export function applyPalette(colors: Palette.ColorSet): void;
            }
        "#;

        let out = generate_from_dts(
            dts,
            &BindgenOptions {
                module: None,
                emit_header: true,
                ..BindgenOptions::default()
            },
        )
        .expect("declare module bindgen succeeds");

        assert_valid_generated_rust(&out.code);
        assert!(
            out.code.contains(r#"module = "acme-charts";"#),
            "{}",
            out.code
        );
        assert!(
            out.code
                .contains("pub fn apply_palette(colors: palette::ColorSet);"),
            "{}",
            out.code
        );
        assert!(out.code.contains("pub mod palette {"), "{}", out.code);
        assert!(
            out.code
                .contains(r#"#[js(call = "Palette.defaultColors")]"#)
                && out.code.contains("pub fn default_colors() -> ColorSet;"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains(r#"#[js(js_name = "Palette.Builder")]"#)
                && out.code.contains("pub type Builder;"),
            "{}",
            out.code
        );
    }

    #[test]
    fn use_mires_web_maps_all_standard_dom_types_and_extends() {
        let dts = r#"
            export class FancyCanvas extends HTMLCanvasElement {
                getContext2d(): CanvasRenderingContext2D | null;
            }

            export function mount(
                win: Window,
                doc: Document,
                root: HTMLElement,
                input: HTMLInputElement,
                form: HTMLFormElement,
                ev: PointerEvent,
                kb: KeyboardEvent,
                resp: Response,
                headers: Headers,
                storage: Storage,
                hist: History,
                loc: Location,
                rect: DOMRect,
                img: ImageData
            ): Node;
        "#;

        let with_web = generate_from_dts(
            dts,
            &BindgenOptions {
                module: Some("ui-kit".to_owned()),
                use_mires_web: true,
                ..BindgenOptions::default()
            },
        )
        .expect("with_web succeeds");
        assert_valid_generated_rust(&with_web.code);
        for expected in [
            "#[js(extends = mires_web::HtmlCanvasElement)]",
            "mires_web::CanvasRenderingContext2D",
            "mires_web::Window",
            "mires_web::Document",
            "mires_web::Element",
            "mires_web::HtmlInputElement",
            "mires_web::HtmlFormElement",
            "mires_web::PointerEvent",
            "mires_web::KeyboardEvent",
            "mires_web::Response",
            "mires_web::Headers",
            "mires_web::Storage",
            "mires_web::History",
            "mires_web::Location",
            "mires_web::DomRect",
            "mires_web::ImageData",
            "-> mires_web::Node;",
        ] {
            assert!(
                with_web.code.contains(expected),
                "missing `{expected}` in:\n{}",
                with_web.code
            );
        }

        let without_web = generate_from_dts(
            dts,
            &BindgenOptions {
                module: Some("ui-kit".to_owned()),
                use_mires_web: false,
                ..BindgenOptions::default()
            },
        )
        .expect("without_web succeeds");
        assert_valid_generated_rust(&without_web.code);
        assert!(
            !without_web.code.contains("mires_web::"),
            "{}",
            without_web.code
        );
    }

    #[test]
    fn include_filter_keeps_transitive_dependency_closure() {
        let dts = r#"
            export interface Point { x: number; y: number; }
            export interface Dataset<T> { points: T[]; }
            export interface ChartConfig { data: Dataset<Point>; }
            export class BaseWidget { destroy(): void; }
            export class Chart extends BaseWidget {
                constructor(cfg: ChartConfig);
            }
            export function createChart(cfg: ChartConfig): Chart;

            export interface UnusedConfig { flag: boolean; }
            export class UnusedHelper { run(): void; }
            export function unusedFn(c: UnusedConfig): UnusedHelper;
        "#;

        let out = generate_from_dts(
            dts,
            &BindgenOptions {
                module: Some("charts".to_owned()),
                include: vec!["createChart".to_owned(), "NonExistentItem".to_owned()],
                ..BindgenOptions::default()
            },
        )
        .expect("include closure succeeds");

        assert_valid_generated_rust(&out.code);
        for kept in [
            "pub struct Point",
            "pub struct Dataset<T>",
            "pub struct ChartConfig",
            "pub type BaseWidget;",
            "pub type Chart;",
            "pub fn create_chart",
        ] {
            assert!(
                out.code.contains(kept),
                "expected `{kept}` in:\n{}",
                out.code
            );
        }
        for dropped in ["UnusedConfig", "UnusedHelper", "unused_fn"] {
            assert!(
                !out.code.contains(dropped),
                "unexpected `{dropped}` in:\n{}",
                out.code
            );
        }
        assert!(
            out.warnings.iter().any(|w| w.contains("NonExistentItem")),
            "expected missing include warning: {:?}",
            out.warnings
        );
    }

    #[test]
    fn keyword_escaping_enums_merging_and_setter_collision_hygiene() {
        let dts = r#"
            export enum Direction {
                Up = "up",
                Down = "down"
            }

            export const enum Priority {
                Low = -1,
                Normal,
                High = 0x10
            }

            export interface KeywordBag {
                type: string;
                match: number;
                self: boolean;
                super: string;
                crate: number;
                async: boolean;
                in: string;
                ref: string;
            }

            export class Widget {
                title: string;
                setTitle(next: string): void;
                loop(move: string, fn: number): this;
            }

            export interface Widget {
                readonly extraTag: string;
            }
        "#;

        let out = generate_from_dts(
            dts,
            &BindgenOptions {
                module: Some("widgets".to_owned()),
                ..BindgenOptions::default()
            },
        )
        .expect("keyword/enum bindgen succeeds");

        assert_valid_generated_rust(&out.code);
        assert!(
            out.code.contains("pub type Direction = JsString;"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains(r#"pub const UP: &str = "up";"#),
            "{}",
            out.code
        );
        assert!(
            out.code.contains("pub type Priority = f64;"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains("pub const LOW: f64 = -1.0;")
                && out.code.contains("pub const NORMAL: f64 = 0.0;")
                && out.code.contains("pub const HIGH: f64 = 16.0;"),
            "{}",
            out.code
        );
        for kw_field in [
            "pub r#type: JsString,",
            "pub r#match: f64,",
            "pub self_: bool,",
            "pub super_: JsString,",
            "pub crate_: f64,",
            "pub r#async: bool,",
            "pub r#in: JsString,",
            "pub r#ref: JsString,",
        ] {
            assert!(
                out.code.contains(kw_field),
                "missing `{kw_field}` in:\n{}",
                out.code
            );
        }
        // `Widget` class + interface merged into one `pub type Widget;` (no duplicate struct!).
        assert!(!out.code.contains("pub struct Widget"), "{}", out.code);
        assert!(
            out.code.contains("pub fn extra_tag(&self) -> JsString;"),
            "{}",
            out.code
        );
        // `title` setter and explicit `setTitle` method do not collide.
        assert!(
            out.code.contains("pub fn set_title(&self, value: &str);")
                && out.code.contains("pub fn set_title_2(&self, next: &str);"),
            "{}",
            out.code
        );
        // `this` return type maps to `Self`.
        assert!(
            out.code
                .contains("pub fn r#loop(&self, r#move: &str, r#fn: f64) -> Self;"),
            "{}",
            out.code
        );
    }

    #[test]
    fn exotic_ts_syntax_degrades_gracefully_with_warnings() {
        let dts = r#"
            import type { External } from "./external";
            import * as ns from "other";
            export { External } from "./external";
            export * from "./reexport";
            export type { External as Ext };
            export as namespace ExoticLib;

            export type Cond<T> = T extends string ? number : boolean;
            export type Mapped<T> = { readonly [K in keyof T]?: T[K] };
            export type Unpacked<T> = T extends Array<infer U> ? U : T;
            export type EventKey = `on${string}`;
            export type LeadingPipe =
                | "alpha"
                | "beta";

            export interface Sample {
                [Symbol.iterator](): Iterator<string>;
                mode: LeadingPipe;
                key: keyof Sample;
                refVal: typeof ns.foo;
                indexed: Sample["mode"];
            }

            export function isSample(v: unknown): v is Sample;
            export function healthy(x: string): number;
        "#;

        let out = generate_from_dts(
            dts,
            &BindgenOptions {
                module: Some("exotic".to_owned()),
                ..BindgenOptions::default()
            },
        )
        .expect("exotic dts should degrade rather than fail");

        assert_valid_generated_rust(&out.code);
        assert!(
            out.warnings.len() >= 5,
            "expected warnings for degraded exotic TS features: {:?}",
            out.warnings
        );
        assert!(
            out.code.contains("pub fn is_sample(v: JsValue) -> bool;"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains("pub fn healthy(x: &str) -> f64;"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains("pub type EventKey = JsString;"),
            "{}",
            out.code
        );
    }

    #[test]
    fn infer_module_specifier_and_generate_from_file() {
        assert_eq!(
            infer_module_specifier(Path::new("/repo/node_modules/@scope/pkg/dist/index.d.ts")),
            Some("@scope/pkg".to_owned())
        );
        assert_eq!(
            infer_module_specifier(Path::new(
                "/repo/node_modules/chart.js/dist/types/index.d.ts"
            )),
            Some("chart.js".to_owned())
        );
        assert_eq!(
            infer_module_specifier(Path::new(
                "/repo/node_modules/outer/node_modules/inner/index.d.ts"
            )),
            Some("inner".to_owned())
        );
        assert_eq!(
            infer_module_specifier(Path::new("/repo/node_modules/@types/marked/index.d.ts")),
            Some("marked".to_owned())
        );
        assert_eq!(
            infer_module_specifier(Path::new(
                "/repo/node_modules/@types/babel__core/index.d.ts"
            )),
            Some("@babel/core".to_owned())
        );

        // Create an isolated temp directory with a `package.json` where a nested object's `"name"`
        // precedes the top-level `"name"` field, ensuring our pure-Rust JSON scanner reads only
        // the top-level `"name"`.
        let unique = format!(
            "mires-bindgen-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let dir = std::env::temp_dir().join(unique);
        let types_dir = dir.join("dist").join("types");
        std::fs::create_dir_all(&types_dir).expect("create temp dirs");
        std::fs::write(
            dir.join("package.json"),
            r#"{
                "author": { "name": "Nested Author", "email": "a@example.com" },
                "contributors": [{ "name": "Another Nested" }],
                "name": "@acme/cool-lib",
                "version": "1.0.0"
            }"#,
        )
        .expect("write package.json");
        let dts_path = types_dir.join("index.d.ts");
        std::fs::write(&dts_path, "export function greet(name: string): string;\n")
            .expect("write index.d.ts");

        assert_eq!(
            infer_module_specifier(&dts_path),
            Some("@acme/cool-lib".to_owned())
        );

        let file_out = generate_from_file(
            &dts_path,
            &BindgenOptions {
                module: infer_module_specifier(&dts_path),
                emit_header: true,
                ..BindgenOptions::default()
            },
        )
        .expect("generate_from_file succeeds");
        assert_valid_generated_rust(&file_out.code);
        assert!(
            file_out.code.contains(r#"module = "@acme/cool-lib";"#),
            "{}",
            file_out.code
        );

        let missing_err =
            generate_from_file(&dir.join("does-not-exist.d.ts"), &BindgenOptions::default())
                .unwrap_err();
        assert!(matches!(missing_err, BindgenError::Io { .. }));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nullable_aliases_container_inlining_default_class_and_multi_module() {
        let dts = r#"
            declare module "pkg-a" {
                export type MaybeString = string | null;
                export type Tags = string[];

                export interface Post {
                    title?: MaybeString;
                    tags?: Tags;
                    new?: boolean;
                }

                export class Store<T = string, U = number> {
                    get(): T;
                }

                export function lookup(id: string): MaybeString;
                export function defaultStore(): Store;
                export function partialStore(): Store<boolean>;
                export default class {
                    constructor();
                }
            }

            declare module "pkg-b" {
                export function lookup(key: number): number;
            }

            declare global {
                const GLOBAL_FLAG: boolean;
            }
        "#;

        let out = generate_from_dts(
            dts,
            &BindgenOptions {
                module: None,
                emit_header: true,
                ..BindgenOptions::default()
            },
        )
        .expect("multi-module bindgen succeeds");

        assert_valid_generated_rust(&out.code);
        // Both module blocks and global block emitted cleanly without fn name collision!
        assert!(out.code.contains(r#"module = "pkg-a";"#), "{}", out.code);
        assert!(out.code.contains(r#"module = "pkg-b";"#), "{}", out.code);
        assert!(
            out.code.contains(r#"#[js(global, get = "GLOBAL_FLAG")]"#),
            "{}",
            out.code
        );
        // Nullable alias attaches `#[js(nullable, ...)]` and never double-wraps `Option<Option<...>>`.
        assert!(
            out.code.contains(r#"#[js(nullable, call = "lookup")]"#)
                && out.code.contains("pub fn lookup(id: &str) -> MaybeString;"),
            "{}",
            out.code
        );
        assert!(
            out.code.contains("pub title: Option<JsString>,"),
            "{}",
            out.code
        );
        // `Tags` (`string[]`) inlined to `Option<JsArray<JsString>>` inside `#[js_interface]`.
        assert!(
            out.code.contains("pub tags: Option<JsArray<JsString>>,"),
            "{}",
            out.code
        );
        // Reserved builder method name `new` renamed to `new_prop` with `#[js(rename = "new", ...)]`.
        assert!(
            out.code.contains(r#"#[js(rename = "new", mutable)]"#)
                && out.code.contains("pub new_prop: Option<bool>,"),
            "{}",
            out.code
        );
        // Missing generic arguments padded with `JsValue`.
        assert!(
            out.code
                .contains("pub fn default_store() -> Store<JsValue, JsValue>;")
                && out
                    .code
                    .contains("pub fn partial_store() -> Store<bool, JsValue>;"),
            "{}",
            out.code
        );
        // Anonymous `export default class` gets idiomatic `DefaultExport` with `js_name = "default"`.
        assert!(
            out.code.contains(r#"#[js(js_name = "default")]"#)
                && out.code.contains("pub type DefaultExport;"),
            "{}",
            out.code
        );
        // Secondary `declare module "pkg-b"` deduplicates colliding `lookup` -> `lookup_2`.
        assert!(
            out.code.contains("pub fn lookup_2(key: f64) -> f64;"),
            "{}",
            out.code
        );
    }
}
